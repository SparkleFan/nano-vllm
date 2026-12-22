# nano-vllm

基于 [GeeeekExplorer/nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)（`bb823b3`）二次开发的推理引擎实验仓库。

所有改动都围绕一个很具体的硬件前提展开：**4 × NVIDIA A800 80GB PCIe（无 NVLink，`nvidia-smi topo` 全 `SYS`，`P2P=NS`）+ 单路 Xeon w9-3475X + 503 GiB Host DRAM（`/dev/shm` 252 GiB）**，主力测试模型为 **Qwen3-14B BF16**（40 层，8 KV heads，160 KiB/tok，40 MiB/block）。

目前已完成基线摸底（M0）、多级零拷贝 KV Cache（M1）和跨进程 `xPyD` PD 分离（M2），完整实验记录和原始数据索引见 [experiments/README.md](experiments/README.md)：

- [M0 基线评估、PCIe DMA 微基准与 Nsight Systems 瓶颈拆解](experiments/M0_baseline_report.md)
- [M1 L1 HBM + L2 `/dev/shm` 多级零拷贝 KV Cache 与双流异步卸载](experiments/M1_l2_kvcache_report.md)
- [M2 无 NVLink 4×A800 跨进程零拷贝 `xPyD` PD 分离与 Copy Engine 调优](experiments/M2_pd_disagg_report.md)

---

## 为什么要改：M0 基线测出来的几个硬伤

在不改原版引擎代码的前提下，先跑了端到端压测、PCIe DMA 微基准和 `nsys` 算子拆解，在这台机器上看到四件事：

| 瓶颈 | 实测现象（Qwen3-14B BF16） | 根因 | 对应处理 |
|---|---|---|---|
| **PCIe TP 通信墙** | `TP=4` 在 BS=64 时总吞吐仅单卡 `1.27×`（1,857 vs 1,466 tok/s）；`TP=2` 单步触发 82 次同步 NCCL，大 Prefill 通信占 `52.4%` GPU 时间 | 无 NVLink 下每层两次 `all_reduce` 都要绕经 PCIe 和 Host SHM | M2（14B 单卡放得下，改独立 `TP=1` 拆 `xPyD`） |
| **PD 混跑队头阻塞** | 16 路稳态 Decode 混入 4 条 3840-tok 长 Prefill 后，ITL P99 从 `20.43 ms` 涨到 `557.44 ms`（27.3×），Decode 吞吐掉 41.7% | 调度器纯 Prefill-First 独占，单卡无物理隔离 | M2（P/D 物理分卡） |
| **HBM 前缀缓存颠簸** | `gpu_memory_utilization=0.50`（233 块），25 Session × 3584-tok 前缀工作集（1.5× HBM）第二轮回访命中率 `0.0%` | 只有单级 HBM + FIFO 驱逐，没有 Host DRAM 卸载 | M1（L1 HBM + L2 `/dev/shm`） |
| **小 Batch 显存带宽墙** | BS=1 Decode `18.81 ms` 中 GEMM 读 ~28 GB 权重占 `90.8%`（~81% A800 HBM 带宽） | BF16 权重访存受限 | 留作后续 M3（W4A16 / 自定义算子） |

同时用 `benchmarks/pcie_dma_bench.py` 测了主机内存通路：`/dev/shm` 映射后配合 `cudaHostRegister(PORTABLE)`，单卡 H2D/D2H 稳定在 **`25.1 / 25.9 GB/s`**（相比未锁页 `mmap` H2D 提速 2.32×）；4 卡同时跑 `1P3D` / `2P2D` 聚合带宽达 **`103.7–107.7 GB/s`**，基本没有通道争抢。而单卡 Qwen3-14B Prefill（~8,200 tok/s）产出 KV 的速率只有 `1.34 GB/s`，PCIe 带宽裕度接近 20×。这直接定了 M1 和 M2 的共同数据面：**Block-First 显存布局 + POSIX `/dev/shm` 锁页共享池**。

---

## M1：多级零拷贝 KV Cache（HBM L1 + `/dev/shm` L2）

### 改动点

1. **Block-First 布局与 `int64` 寻址**：原版 KV Cache 排布是 `[2, L, N, 256, 8, 128]`，单个 block 的 40 层 K/V 散在 80 处，回迁 14 个 block 需要 1,120 次 0.5 MiB 碎拷贝。改成 **`[N, L, 2, 256, 8, 128]`** 后，单块 40 MiB、单层单块 1 MiB 物理连续，14 块变成 14 次整块 DMA。由于 `stride(0) = 20.97M` 元素，942 块时最大偏移到 `9.19× INT32_MAX`，同步把 Triton `store_kvcache_kernel` 的 slot 偏移改成了 `tl.int64`（实测 0 误差，BS=1 Decode `18.74 ms` 无退化）。
2. **`/dev/shm` 锁页池与 O(1) LRU**：`ShmPinnedKVPool` 用 `/dev/shm` + `libcudart.so` `cudaHostRegister(PORTABLE)` 分配 `bfloat16` 槽位（不走 `cudaHostAlloc`，方便 M2 跨进程直接 `create=False` 挂载）；`L2KVManager` 维护 `OrderedDict` LRU、`token_ids` 碰撞校验和 `pin_count` 引用计数。
3. **两阶段分配**：`BlockManager` 联合查 L1/L2 前缀时，先认领同批全部 L1 命中再给 L2 命中分配 HBM 块，防止同批后续请求把刚命中的块踢掉。
4. **双流逐层异步 Write-Through**：Prefill 每层 `store_kvcache` 后在 `compute_stream` 记录预分配的 `layer_events[l]`，独立 `copy_stream` 立刻启动本层 1 MiB D2H，与本层 FlashAttn / MLP 并行。用 `Block.offload_event` 防 HBM WAR 覆写，用 `copy_stream` FIFO + `in_use_event` 防 L2 RAW 和 LRU 误踢。Decode 路径不挂回调，CUDA Graph 零修改。

![M1 架构对比](experiments/figures/m1_architecture_iclr_zh.svg)

### 实测结果（Qwen3-14B，三路控温消融）

负载对齐 M0 Suite 3（HBM 233 块，L2 20 GiB / 512 块，25 Session × 3584-tok 前缀 + 64-tok 后缀，三路分别调度到凉爽的 GPU 1/2/3 避免被动散热降频）：

| 指标 | L2 OFF（基线） | M1 V1 Sync | M1 V2 Async（双流逐层） |
|---|---:|---:|---:|
| Round 1 冷启动 TTFT P50 | 1797.93 ms | 1898.68 ms (`+100.8 ms`) | **1776.04 ms**（D2H 隐藏） |
| Round 1 整轮 Wall Time | 13.41 s | 14.04 s (`+0.63 s`) | **13.28 s** |
| Round 2 前缀命中率 | 0.0% (0/350) | 100.0% (350/350) | **100.0%** (350/350) |
| Round 2 TTFT P50 / P99 | 1810.93 / 1814.23 ms | 130.96 / 145.73 ms | **131.11 / 145.63 ms**（13.81×↓） |
| Round 2 整轮 Wall Time | 13.43 s | 2.95 s | **2.94 s**（4.57×↓） |

`nsys` 抓 4×3648 冷启动 Prefill（2,240 MiB / 56 块 D2H）：V1 Sync 的 Compute ∩ D2H 硬件重叠率为 `0.0%`，Compute Stream 内部断层 `89.58 ms`；V2 Async 在独立拷贝流发出的 2,240 次逐层拷贝实现 **`100.0%` 硬件重叠**，计算流断层降到 **`0.72 ms`**，尾部暴露 D2H 为 `0.00 ms`。刷空全部 233 块 L1 后从 L2 回迁续写 32 token，输出与 L1 原生命中 32/32 逐位一致。

![M1 实测对比](experiments/figures/m1_before_after_comparison_zh.svg)

---

## M2：无 NVLink 多卡跨进程零拷贝 `xPyD` PD 分离

14B 模型单卡装得下（权重 ~29.5 GB + ~37 GiB KV）。在没有 NVLink 的机器上，`TP=4` 被通信拖死，`DP=4` 在线混跑长 Prefill 时单卡 Decode 照样抖 27 倍。把 4 张卡拆成独立 `TP=1` 的 Prefill / Decode 进程，按负载比例配置成 `1P1D`、`1P3D`、`2P2D` 或 `3P1D`，就能同时去掉全部 NCCL 通信并把 P/D 物理隔开。

### 架构与机制

- **数据面**：每个 P-Worker 独占 1 个 `/dev/shm` 锁页池（默认 10–12 GiB，单进程锁页即使在 `3P1D` 下也只有 30 GiB，远低于本机 `ulimit -l = 62.9 GiB`），无锁 `PDTransferSlotAllocator` 管槽位。P 端复用 M1 逐层异步 D2H，完成后 `d2h_event.synchronize()` 保证跨进程 DRAM 可见，马上释放 P 卡 HBM，通过 `mp.Queue` 发 ~1 KB `PDKVMeta`（不完整尾块也整块导出，D 端零重算）。
- **准入与背压**：D-Worker 启动时 `create=False` 零拷贝挂全部 P 池，按在途请求的 `max_tokens` 计算 Worst-Case KV Headroom 做准入，保证 D 卡 0 抢占、不会退化成 Prefill。H2D 完成后回发 `SlotFreeAck` 归还 P 槽位，池满自然背压。退出走“停 P → 等全部 D `cudaHostUnregister` 并退出 → P `unlink`”三阶段，防悬空映射。
- **路由**：`DisaggregatedPDEngine` 按 Least-Pending-Tokens 选 P，按 Least-Active-Reqs 选 D。跨卡 `1P1D` 在 300 / 512 / 2048 边界上与单卡基线 32/32 tokens 逐位一致。

![M2 架构图](experiments/figures/m2_pd_disagg_iclr_zh.svg)

### 实测结果（4×A800 PCIe，Qwen3-14B）

**1. 在线 PD 混跑干扰**（16 路稳态 Decode `256/160` + 4 条 `3840/32` 定时注入）：

| 配置 | Victim All ITL P50 | Victim All ITL P99 | Steady ITL Max | TPOT Mean | KV Handoff P50 |
|---|---:|---:|---:|---:|---:|
| M0 Colocated (`TP=1`) | 24.45 ms | 557.44 ms | 557.97 ms | 36.78 ms | - |
| M2 `1P1D` (2 卡) | 23.93 ms | 26.20 ms | 26.20 ms | 23.05 ms | 33.2 ms |
| **M2 `1P3D` (4 卡)** | **19.32 ms** | **20.99 ms (-96.2%)** | **21.27 ms** | **19.70 ms** | 48.0 ms |

**2. 4 卡高并发吞吐对照**（`in=512, out=256`，热感知绑定 `2P2D: P=[0,2], D=[1,3]`）：

| 并发 | 指标 | Colocated `TP=4` | `1P3D` | `2P2D` | `2P2D` vs `TP=4` |
|---:|---|---:|---:|---:|---|
| BS=64 | Gen 吞吐 / TTFT P50 / ITL Max | 1,844 tok/s / 2,655 ms / 1,736 ms | 1,766 / 2,193 / **22.9 ms** | **2,079 / 1,138 ms / 44.5 ms** | +12.7% / 2.33× / 39×↓ |
| BS=128 | Gen 吞吐 / TTFT P50 / ITL Max | 2,170 tok/s / 4,350 ms / 5,311 ms | 2,453 / 4,163 / **24.4 ms** | **3,110 / 2,051 ms / 28.4 ms** | +43.3% / 2.12× / 187×↓ |
| BS=256 | Gen 吞吐 / TTFT P50 / ITL Max | 2,545 tok/s / 7,768 ms / 11,959 ms | 3,062 / 8,160 / **26.7 ms** | **4,285 / 4,046 ms / 36.2 ms** | **+68.4%** / 1.92× / **331×↓** |

**3. `xPyD` 配比消融**（4 卡固定，三种输入/输出比负载）：

| 负载 | 指标 | `1P3D` | `2P2D` | `3P1D` |
|---|---|---:|---:|---:|
| `gen_heavy` (`192× 256/512`) | Gen 吞吐 / Steady ITL P99 | 5,081 tok/s / **28.36 ms** | **5,288 tok/s** / 33.26 ms | 3,874 tok/s / 50.35 ms |
| `balanced` (`160× 768/256`) | Gen 吞吐 / TTFT P50 / Steady P99 | 1,952 / 7,891 ms / 23.85 ms | **2,849 / 3,942 ms / 32.05 ms** | 2,601 / 2,873 ms / 50.35 ms |
| `prefill_heavy` (`48× 3584/64`) | Prompt 吞吐 (扩展比) / TTFT P50 | 6,890 (1.00×) / 11.84 s | 13,410 (1.95×) / 6.00 s | **18,944 (2.75×) / 4.01 s** |

**4. 跨卡 `nsys` 硬件验证**（`1P1D`，GPU 1 = P，GPU 3 = D，16 路 Decode + 2 条 3.8K Prefill）：

- 双卡 `NCCL = 0`（M0 `TP=2` 同类窗口为 1,312 次）；P 卡 `Decode = 0`，D 卡 `Prefill = 0`。
- P 端逐层 D2H 重叠率 **`99.6%`**（1,840 MiB @ 23.43 GB/s），D 端 3.8K H2D 重叠率 **`99.9%`**（1,840 MiB @ 26.08 GB/s）。
- P 跑两条 3.8K 长 Prefill 期间（473 ms / 479 ms），D 卡 GPU 活跃率保持 **`96.6%` / `96.7%`**。

![M2 实测对比](experiments/figures/m2_results_comparison_zh.svg)

---

## 调优中抓到的三个真坑

1. **GPU H2D Copy Engine FIFO 队头阻塞（D 端重叠率 `0.0% → 99.9%`）**：初版 `1P1D` 抓完 `nsys` 发现 P 端 D2H 重叠有 99.4%，但 D 端接收 3.8K 请求（15 块 = 600 MiB = `24.1 ms`）的重叠率居然是 `0.0%`，Steady ITL Max 冒出 `44.03 ms` 毛刺。翻 `CUPTI_ACTIVITY_KIND_MEMCPY` 时间戳才定位到原因：`copy_stream` 在 step 开始前一口气塞进 15 个 40 MiB 大包占满了硬件 H2D Copy Engine FIFO，把 `compute_stream` 上 `prepare_decode()` 仅 256 字节的元数据 H2D（`context_lens` / `block_tables` / `temperatures`）堵死了 `24.1 ms`，连带把后面的 `graph.replay()` 卡住。改成 **Post-Graph-Launch Paced H2D**——等 `prepare_decode` + `graph.replay()` + `sampler()` 发射完、`.tolist()` 同步前，每步最多向 `copy_stream` 派发 `<= 8 blocks`（约 `12.8 ms < 18.8 ms` 最小 Decode 步长）——重抓 `nsys` 后重叠率涨到 `99.9%`，ITL Max 降回 `25.13 ms`。
2. **被动散热风道温漂**：第一次跑 `2P2D (P=[0,1], D=[2,3])` 出现 `ITL P99 = 72–80 ms` 的双峰长尾，吞吐还不如单 D 卡的 `3P1D`。查 `nvidia-smi` 才发现机箱里 GPU 0/2 在热区（余温 68–74°C）、GPU 1/3 在冷区（24–29°C），持续高载 Decode 绑在 GPU 2 上会撞 >83°C 降频。把负载改成 `P=[0,2], D=[1,3]` 后四卡稳锁 1410 MHz，`BS=256` 从 3,750 拉到 4,285 tok/s，`balanced` 从 1,632 拉到 2,849 tok/s。
3. **`@torch.compile` 冷编译污染**：`layernorm` / `activation` / `rotary_embedding` 和 `sampler` 带 `@torch.compile`，只做 1-token warmup 或漏预热 Sampler 会给首轮请求带来 `230 ms – 1.5 s` 的 JIT 毛刺。现在在 P/D 初始化和所有压测前都补齐了目标 shape 预热。

---

## 核心改动文件

```text
nanovllm/
  config.py                 # M1 L2 KV Cache 与 M2 xPyD 配置项
  layers/attention.py       # Block-First 布局下的 int64 Triton store_kvcache 与逐层异步 offload 回调
  utils/context.py          # Context 增加 layer_offload_cb 透传
  engine/
    kv_offload.py           # ShmPinnedKVPool (/dev/shm + cudaHostRegister) 与 O(1) L2KVManager LRU
    pd_transfer.py          # PDKVMeta / SlotFreeAck / PendingIngest 与无锁 PDTransferSlotAllocator
    block_manager.py        # L1+L2 两阶段分配、offload_event WAR 保护、D 端 allocate_raw
    scheduler.py            # KVTransferPlan 透传与 Decode 预填序列直接调度
    model_runner.py         # Block-First 显存分配、双流异步 D2H/H2D、Post-Graph Paced H2D
    llm_engine.py           # prefill_and_export_batch / start_decode_ingest / promote_ready_ingest
    pd_engine.py            # 多进程 DisaggregatedPDEngine (1P1D / 1P3D / 2P2D / 3P1D)
tests/                      # 布局 int64、锁页池 LRU、M1 消融、M2 逐位对齐与 4 卡集成测试
benchmarks/                 # 基线压测、PCIe DMA 微基准、M2 全量压测、nsys 采集与 SQLite 分析脚本
experiments/                # M0/M1/M2 实验报告与 SVG 图表
```

---

## 使用与复现

### 环境要求

Python 3.10–3.12，PyTorch 2.4+（实测 2.6.0+cu124），Triton 3.0+，FlashAttention 2，Linux（需要 `/dev/shm` 与足够的 `ulimit -l` 锁页配额）。

```bash
pip install -e .
```

### 启用 M1 多级 KV Cache

```python
from nanovllm import LLM, SamplingParams

llm = LLM(
    "/path/to/Qwen3-14B",
    tensor_parallel_size=1,
    max_model_len=4096,
    gpu_memory_utilization=0.50,
    enable_l2_kvcache=True,
    l2_kvcache_size_gb=16.0,
    l2_async_offload=True,
)
outputs = llm.generate(["Hello, nano-vllm."], SamplingParams(temperature=0.6, max_tokens=128))
llm.exit()
```

### 启动 M2 `xPyD` PD 分离引擎

```python
from transformers import AutoTokenizer
from nanovllm.engine.pd_engine import DisaggregatedPDEngine, summarize_pd_results
from nanovllm.sampling_params import SamplingParams

model_path = "/path/to/Qwen3-14B"
tok = AutoTokenizer.from_pretrained(model_path)
sp = SamplingParams(temperature=0.6, max_tokens=128)

reqs = [
    (0.0, tok.encode(f"Explain PagedAttention in detail. Request #{i}"), sp, f"req_{i}")
    for i in range(16)
]

with DisaggregatedPDEngine(
    model_path,
    prefill_gpus=[0, 2],
    decode_gpus=[1, 3],
    max_model_len=4096,
    gpu_memory_utilization=0.85,
    transfer_gb_per_p=10.0,
) as engine:
    results, wall_s = engine.run_workload(reqs)

print(summarize_pd_results(results, wall_s))
```

### 测试与压测复现命令

```bash
# 单元测试（布局 int64 溢出校验、/dev/shm 锁页池、M2 跨进程逐位对齐、4 卡集成）
python tests/test_kv_layout.py
python tests/test_kv_offload.py
python tests/test_m2_pd_primitives.py
python tests/test_m2_xpyd_engine.py

# M0 PCIe DMA 微基准 & 基线压测
python benchmarks/pcie_dma_bench.py
python benchmarks/baseline_eval.py --model ~/huggingface/Qwen3-14B

# M1 正确性压测 + 三路控温消融（L2 OFF / V1 Sync / V2 Async 分别跑在 GPU 1/2/3）
python tests/test_m1_async_ablation.py --mode all --gpus 1,2,3 --model ~/huggingface/Qwen3-14B

# M2 全量 4 卡压测（混跑干扰、BS=64/128/256 对照 TP=4、1P3D/2P2D/3P1D 配比消融）
python benchmarks/bench_m2_pd.py --model ~/huggingface/Qwen3-14B

# Nsight Systems 采集与 SQLite 重叠率分析（M1 / M2）
nsys profile -o benchmarks/results/nsys_m1_v2_async --stats=true --trace=cuda,nvtx \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  python benchmarks/nsys_profile_m1.py --mode v2_async
python benchmarks/analyze_m1_overlap.py benchmarks/results/nsys_m1_v2_async.sqlite

nsys profile -o benchmarks/results/nsys_m2_1p1d --stats=true --trace=cuda,nvtx --cuda-graph-trace=node \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  python benchmarks/nsys_profile_m2.py
python benchmarks/analyze_m2_nsys.py benchmarks/results/nsys_m2_1p1d.sqlite
```

---

## 当前局限与后续计划

- **单机范围**：目前数据面依赖单机 `/dev/shm`，跨机需要把 `ShmPinnedKVPool` 替换成 RDMA GPUDirect（如 UCX / NIXL / Mooncake Transfer Engine）；Block-First 内存布局和 `PDKVMeta` / `SlotFreeAck` 控制面可直接沿用。
- **锁页上限**：`cudaHostRegister` 受 `ulimit -l` 限制（本机约 62.9 GiB），配置 L2 大小或多 P 池叠加时要给单进程留出余量。
- **静态拓扑**：`xPyD` 配比目前在引擎启动时固定，未实现在线动态扩缩容或 P/D 角色热切换。
- **下一步（M3）**：针对 M0 定位的第四个瓶颈（BS=1 Decode `18.81 ms` 中 BF16 GEMM 读权重占 90.8%），计划补 W4A16 权重量化与自定义 Triton/CUDA 算子，并配合 `ncu` 做 Roofline 和算子级分析。

---

## 致谢与协议

上游推理引擎基础来自 [GeeeekExplorer/nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)，延续 [MIT License](LICENSE)。
