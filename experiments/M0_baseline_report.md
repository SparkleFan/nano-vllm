# M0 实验报告：Qwen3-14B 推理基线评估、硬件画像与 Nsight Systems 瓶颈拆解

- **实验日期**：2026-12-09 ~ 2026-12-13
- **目标模型**：Qwen3-14B（BF16，未量化，原版 `nano-vllm` commit `bb823b3`）
- **核心目标**：在不修改 `nano-vllm` 核心引擎代码的前提下，建立一套可复现的端到端性能基线 + 硬件通信/DMA 画像 + GPU 算子级 Profiling 证据链，精准定位 4×A800 PCIe 平台上的真实系统瓶颈，为 M1~M3 改造提供定量输入。

---

## 1. M0 做了什么（实验资产与复现入口）

| 序号 | 实验模块 | 脚本路径 | 原始数据 / 产物 | 核心目的 |
|---|---|---|---|---|
| 1 | **端到端基线压测** | `benchmarks/baseline_eval.py` | `benchmarks/results/baseline_qwen3_14b.json` | 测量 TP1/2/4 扩展效率、单卡 Decode BS Sweep、PD 混合干扰、多轮 Prefix Cache 驱逐下的精确 TTFT / ITL(P50/P95/P99/Max) / TPOT / 吞吐 |
| 2 | **PCIe DMA 硬件微基准** | `benchmarks/pcie_dma_bench.py` | `benchmarks/results/pcie_dma_results.txt` | 摸底 Pageable vs Pinned vs `/dev/shm + cudaHostRegister` 零拷贝带宽、不同 KV 块粒度效率、4 卡并发（1P3D/2P2D）聚合带宽、双流 Compute-DMA 重叠隐藏率 |
| 3 | **Nsight Systems Profiling** | `benchmarks/nsys_profile_baseline.py`<br>`benchmarks/analyze_nsys.py` | `benchmarks/results/nsys_tp1_pd.nsys-rep`<br>`benchmarks/results/nsys_tp1_summary.txt`<br>`benchmarks/results/nsys_tp2_comm.nsys-rep`<br>`benchmarks/results/nsys_tp2_summary.txt` | 通过 `--capture-range=cudaProfilerApi` + `--cuda-graph-trace=node` + NVTX 标注，跳过初始化与编译噪声，精确拆解单步 Prefill/Decode 的 GPU 活跃率、各算子耗时占比与 NCCL 通信开销 |

### 关键物理参数手算基准（Qwen3-14B on A800 PCIe）
- **权重访存**：
  - 40 层线性层（QKV/O/MLP）≈ 13.21B 参数（BF16 **26.42 GB**）
  - `lm_head`（151936 × 5120）≈ 0.78B 参数（BF16 **1.56 GB**）
  - `embed_tokens` ≈ 0.78B 参数（BF16 1.56 GB，BS=1 Decode 仅查 1 行约 10 KB）
  - 总模型权重 **~29.54 GB**，单步 Decode 实际从 HBM 读取权重 **~28.0 GB**
  - A800 PCIe HBM2e 峰值带宽 **1935 GB/s** → 单步 BS=1 读权重物理下限：`28.0 GB / 1935 GB/s ≈ 14.5 ms`（按 29.5 GB 粗估约 `15.2 ms`）
- **KV Cache 体积**：
  - 每 token（BF16）：`2 (K,V) × 40 层 × 8 KV头 × 128 维 × 2 字节 = 160 KiB/token`
  - 1 个 Block（`block_size=256`）：**40 MiB**（1 层 × 1 Block = **1 MiB**）
  - 1 条 4096-token Prompt（16 Blocks）：**640 MiB**（≈ 0.671 GB）
- **A800 BF16 Roofline 拐点**：`312 TFLOPS / 1.935 TB/s ≈ 161 FLOPs/Byte`（约 BS ≈ 160 时从 Memory-Bound 过渡到 Compute-Bound）。

---

## 2. 端到端基线压测结果（`baseline_qwen3_14b.json`）

### 2.1 Suite 1：多卡 TP 扩展性（TP=1 vs TP=2 vs TP=4）

| Case | 指标 | TP=1 | TP=2（相对 TP=1） | TP=4（相对 TP=1） | 理想 4× 线性 |
|---|---|---:|---:|---:|---:|
| **Init** | 启动初始化耗时 | 16.47 s | 26.17 s | 27.09 s | - |
| **BS=1** (`in512/out128`) | ITL P50 | 18.65 ms | 13.08 ms (**1.43×**) | 9.14 ms (**2.04×**) | 4.66 ms |
| **BS=8** (`in512/out128`) | TTFT P50 | 612.92 ms | 532.63 ms (1.15×) | 496.56 ms (1.23×) | 153 ms |
| **BS=8** (`in512/out128`) | ITL P50 | 19.60 ms | 16.03 ms (1.22×) | 11.45 ms (1.71×) | 4.90 ms |
| **BS=8** (`in512/out128`) | 总吞吐 | 329.83 tok/s | 401.10 tok/s (1.22×) | 521.34 tok/s (1.58×) | 1319 tok/s |
| **BS=32** (`in512/out128`) | TTFT P50 | **2026.65 ms** | **2045.00 ms (0.99× 倒退!)** | 1770.43 ms (**1.14×**) | 506 ms |
| **BS=32** (`in512/out128`) | ITL P50 | 23.05 ms | 20.83 ms (1.11×) | 19.82 ms (1.16×) | 5.76 ms |
| **BS=32** (`in512/out128`) | 总吞吐 | 826.50 tok/s | 874.35 tok/s (1.06×) | 954.61 tok/s (1.16×) | 3306 tok/s |
| **BS=64** (`in512/out256`) | TTFT P50 / P99 | 3046.7 / 4060.8 ms | 2908.2 / 3865.5 ms | 2610.9 / 3486.9 ms | - |
| **BS=64** (`in512/out256`) | ITL P50 / **Max** | 28.05 / **2056.93 ms** | 23.65 / **1938.69 ms** | 20.76 / **1773.66 ms** | - |
| **BS=64** (`in512/out256`) | **总吞吐** | **1465.66 tok/s** | 1656.23 tok/s (**1.13×**) | **1857.45 tok/s (1.27×)** | 5862 tok/s |

> 注：Suite 1 中 `bs1` 的原始 TTFT（1172 / 1475 / 1567 ms）受到 `@torch.compile` 冷编译污染，详见第 5 节“数据异常与避坑记录”；热态真实 512-tok TTFT 为 TP=1 `71.9~73.9 ms`、TP=2 `82.5 ms`。

### 2.2 Suite 4：单卡 Decode Batch Size Sweep（TP=1，`in512/out128`）

| BS | TTFT P50 | ITL P50 | 单流速度 | 总吞吐 | 估算有效权重带宽（按 29.5 GB） |
|---:|---:|---:|---:|---:|---:|
| 1 | 73.88 ms | **18.81 ms** | 53.16 tok/s | 51.93 tok/s | **1568.3 GB/s**（~81% 峰值） |
| 4 | 330.33 ms | 19.37 ms | 51.63 tok/s | 183.34 tok/s | 1523.0 GB/s |
| 8 | 509.59 ms | 19.85 ms | 50.38 tok/s | 337.47 tok/s | 1486.1 GB/s |
| 16 | 1006.94 ms | **20.42 ms** | 48.97 tok/s | **568.60 tok/s** | 1444.7 GB/s |
| 32 | 2018.41 ms | 23.48 ms | 42.59 tok/s | 818.87 tok/s | 1256.4 GB/s |

### 2.3 Suite 2：Prefill-Decode 混合干扰（TP=1，16 条稳态 Decode + 4 条 3840-tok 长 Prefill）

| 负载场景 | ITL P50 | ITL P95 | **ITL P99** | **ITL Max** | TPOT Mean | Decode 吞吐 |
|---|---:|---:|---:|---:|---:|---:|
| Clean Decode Only (16 reqs) | 20.09 ms | 20.37 ms | **20.43 ms** | **20.61 ms** | 20.13 ms | 690.46 tok/s |
| Mixed Victims (+4×3840 Prefill) | 24.45 ms | 25.43 ms | **557.44 ms (27.3×)** | **557.97 ms (27.1×)** | **36.78 ms (+82.7%)** | **402.67 tok/s (-41.7%)** |

*(被注入的 4 条 3840-tok 长 Prefill 的 TTFT P50 = `526.99 ms`，Max = `529.20 ms`。)*

### 2.4 Suite 3：多轮共享前缀驱逐（TP=1，`gpu_memory_utilization=0.50`）
- **配置**：HBM KV 预算 **233 blocks（59,648 tokens，~9.3 GiB）**；模拟 **25 个 Session × 3584-tok 共享前缀**（总前缀工作集 **89,600 tokens = 1.50× HBM 容量**）。
- **结果**：
  - **Round 1（冷启动）**：TTFT P50 = `1996.59 ms`，P99 = `2613.82 ms`，Wall = `15.96 s`，ITL P50 = `20.18 ms`。
  - **Round 2（原班 25 个 Session 二次回访相同前缀）**：**L1 Prefix Hit Rate = `0.0%`**（零命中，全员重算！），TTFT P50 = `3388.08 ms`，Wall = `24.45 s`。

---

## 3. PCIe DMA 硬件微基准结果（`pcie_dma_results.txt`）

### 3.1 Exp A：单卡不同 Host 内存类型带宽（GPU 0，256 MB）

| Host 内存类型 | H2D 带宽 (ms) | D2H 带宽 (ms) | 结论 |
|---|---:|---:|---|
| Pageable (`malloc`) | 11.58 GB/s (23.19 ms) | 19.13 GB/s (14.03 ms) | 经 CPU 中转拷贝，H2D 带宽腰斩 |
| PyTorch Pinned (`cudaHostAlloc`) | 25.09 GB/s (10.70 ms) | 25.93 GB/s (10.35 ms) | 跑满 PCIe Gen4 x16 线速 |
| `/dev/shm` mmap（未锁页） | 10.85 GB/s (24.74 ms) | 19.19 GB/s (13.99 ms) | 与普通 pageable 相同 |
| **`/dev/shm + cudaHostRegister`** | **25.13 GB/s (10.68 ms)** | **25.90 GB/s (10.36 ms)** | **较未锁页 H2D 提速 2.32×，零拷贝跨进程满速！** |

### 3.2 Exp B：传输粒度扫描（`/dev/shm + cudaHostRegister`，对齐 Qwen3-14B KV 尺寸）

| 传输大小 | 业务含义 | H2D 带宽 (ms) | D2H 带宽 (ms) |
|---:|---|---:|---:|
| **1 MB** | 1 层 × 1 Block (256 tok) | **23.28 GB/s (0.045 ms)** | **22.48 GB/s (0.047 ms)** |
| **4 MB** | 4 层 × 1 Block | 24.42 GB/s (0.172 ms) | 25.67 GB/s (0.163 ms) |
| **40 MB** | 40 层 × 1 Block (完整 Block) | 25.10 GB/s (1.671 ms) | 25.88 GB/s (1.621 ms) |
| **160 MB** | 40 层 × 4 Blocks (1K Prompt) | 25.12 GB/s (6.678 ms) | 25.91 GB/s (6.476 ms) |
| **640 MB** | 40 层 × 16 Blocks (4K Prompt) | **25.13 GB/s (26.704 ms)** | **25.92 GB/s (25.892 ms)** |

> **关键对比**：H2D 回迁一条 4K Prompt 的完整 KV Cache 仅需 **26.70 ms**，对比 `nsys` 实测重算 3840-tok Prefill 的 **491.44 ms**，理论提速高达 **18.4×**！且细粒度到 **1 MB（单层单块）** 依然维持 92% 满带宽，完美支持 Layer-wise 异步传输。

### 3.3 Exp C：4 卡并发 PCIe 聚合带宽（256 MB/GPU，`/dev/shm` Pinned）

| 并发模式 | 单卡平均带宽 | 4 卡聚合带宽 | 单次耗时 |
|---|---:|---:|---:|
| 1 GPU D2H / 4 GPUs D2H | 26.97 / **26.92 GB/s** | 26.97 / **107.66 GB/s** | 9.95 / 9.97 ms |
| 1 GPU H2D / 4 GPUs H2D | 26.16 / **25.98 GB/s** | 26.16 / **103.90 GB/s** | 10.26 / 10.33 ms |
| **1P3D (GPU0 D2H + GPU1-3 H2D)** | **25.95 GB/s** | **103.79 GB/s** | 10.35 ms |
| **2P2D (GPU0-1 D2H + GPU2-3 H2D)** | **25.91 GB/s** | **103.66 GB/s** | 10.36 ms |

> **硬件红利确认**：Xeon w9-3475X 的 PCIe 通道与 8 通道 DDR5 内存带宽完全撑起 4 卡同时满速读写 `/dev/shm`（聚合 **104–108 GB/s，几乎 0 争抢衰减**）。

### 3.4 Exp D：Layer-wise 双流 Compute-DMA 重叠（模拟 40 层 2K-tok Prefill + 320 MB D2H）
- Compute Only：`60.22 ms` ｜ DMA Only（320 MB D2H）：`15.48 ms`（20.68 GB/s）
- Serial（同流串行）：`74.70 ms`（额外开销 `+14.49 ms`）
- **Layer-wise Overlap（双流 + Event 同步）**：**`61.21 ms`**（额外开销仅 **`+0.99 ms`**，**DMA 隐藏率 93.6%**！）

---

## 4. Nsight Systems 算子与通信级拆解（`nsys_tp1_summary.txt` & `nsys_tp2_summary.txt`）

### 4.1 TP=1 单卡单步拆解（GPU 0）

| 阶段 | Wall | GPU 活跃 (占比) | Bubble | GEMM_Linear | FlashAttention | RMSNorm / RoPE / SiLU / StoreKV / Sampler |
|---|---:|---:|---:|---:|---:|---:|
| **BS=1 Prefill (512 tok)** | 71.89 ms | 67.65 ms (94.1%) | 4.24 ms | **62.19 ms (91.9%)** | 1.76 ms (2.6%) | 3.70 ms (5.5%) |
| **BS=1 Decode (avg)** | **19.06 ms** | **18.45 ms (96.8%)** | **0.61 ms** | **16.75 ms (90.8%)** | 0.69 ms (3.7%) | 1.01 ms (5.5%) |
| **BS=16 Prefill (16×256)** | 477.60 ms | 475.98 ms (99.7%) | 1.62 ms | **444.41 ms (93.4%)** | **6.38 ms (1.3%)** | 25.19 ms (5.3%) |
| **长 Prefill (1×3840)** | **491.44 ms** | 489.91 ms (99.7%) | 1.53 ms | 428.00 ms (87.4%) | **38.11 ms (7.8%!)** | 23.80 ms (4.8%) |
| **BS=16 Decode (avg)** | 21.19 ms | 20.45 ms (96.5%) | 0.74 ms | **17.68 ms (86.4%)** | 1.45 ms (7.1%) | 1.32 ms (6.5%) |

- **关键观察**：
  1. CUDA Graph 非常干净，BS=1 Decode 的 CPU/Sync Bubble 仅 `0.61 ms`，GPU 活跃率高达 `96.8%`。
  2. BS=1 Decode 中 **GEMM 线性层独占 90.8%（16.75 ms）**，其余所有算子（Attention/Norm/RoPE/SiLU/StoreKV/Sampler）合计仅 `1.70 ms`。
  3. **直观验证 `O(L^2)` Attention**：总 token 更少的 `1×3840` Prefill，其 FlashAttention 耗时（`38.11 ms`）反而是 `16×256`（`6.38 ms`）的 **6 倍**！

### 4.2 TP=2 双卡单步拆解（GPU 0/1 同步采集，每步触发精确 **82 次 NCCL**）

> 82 次来源：40 层 × 2 次 `RowParallelLinear` AllReduce + 1 次 `VocabParallelEmbedding` AllReduce + 1 次 `ParallelLMHead` Gather (`SendRecv`)。全 Trace 第一大热点 Kernel 为 `ncclDevKernel_AllReduce_Sum_bf16_RING_LL`，独占总 GPU 时间的 **42.3%**。

| 阶段 | TP=1 Wall | TP=2 Wall | TP=2 GEMM | **TP=2 NCCL 通信** | Bubble | 对比结论 |
|---|---:|---:|---:|---:|---:|---|
| **BS=1 Prefill (512 tok)** | **71.89 ms** | **82.50 ms (-15%)** | 30.51 ms (43.2%) | **36.18 ms (51.2%)** | 11.86 ms | 双卡反比单卡慢 |
| **BS=16 Prefill (8192 tok)** | ~950 ms | **928.52 ms** | 388.76 ms (43.1%) | **472.48 ms (52.4%)** | 26.75 ms | 通信比计算还贵 |
| **BS=1 Decode (avg)** | 19.06 ms | **14.03 ms (1.36×)** | 8.85 ms (70.7%) | **1.91 ms (15.2%, 23.3 us/次)** | 1.50 ms | 82 次小包延迟 + 跨进程 shm/pickle 同步抵消一半加速 |
| **BS=16 Decode (avg)** | 21.19 ms | **18.61 ms (1.14×)** | 9.89 ms (57.4%) | **4.81 ms (27.9%, 58.6 us/次)** | 1.38 ms | 吞吐仅微涨 14% |

---

## 5. 四大核心系统瓶颈与源码根因汇总

1. **瓶颈 1：无 NVLink 拓扑下的 TP 通信墙**
   - **现象**：TP=4 吞吐仅单卡 **1.27×**（单卡利用率 31.7%）；TP=2 大 Prefill 中 NCCL 通信占 **52.4%** GPU 时间。
   - **根因**：`nanovllm/layers/linear.py` 中每层 2 次同步 `dist.all_reduce`，无 NVLink 下必须绕经 `GPU → PCIe → Host SHM → PCIe → GPU`。
   - **解法**：对单卡装得下的 14B 模型避开 TP，改为 **1P3D / 2P2D 跨卡 PD 分离**（依托 104 GB/s 零衰减 `/dev/shm` 并发池）。
2. **瓶颈 2：Prefill-Decode 严重互相干扰（Head-of-Line Blocking）**
   - **现象**：穿插 3.8K 长 Prefill 后，在线 Decode **ITL P99 从 20.4 ms 暴涨 27.3× 至 557.4 ms**，Decode 吞吐下跌 41.7%；BS=64 双步 Prefill 甚至引发 `2056.9 ms` 单步卡顿。
   - **根因**：`nanovllm/engine/scheduler.py` 第 54–55 行采用纯 Prefill-First 独占调度（`if scheduled_seqs: return scheduled_seqs, True`），无 P/D 混批且无物理隔离。
   - **解法**：**M2 跨卡 PD 分离**（物理根治，ITL P99 回归 ~20 ms）及/或 **Chunked Prefill 混批**。
3. **瓶颈 3：有限 HBM 下的 Prefix Cache 循环颠簸（Thrashing）**
   - **现象**：多租户前缀工作集（1.5× HBM）下，第 2 轮原班回访 **L1 命中率跌至 0.0%**，TTFT 全额重算。
   - **根因**：`nanovllm/engine/block_manager.py` 仅有单级 HBM + `deque` FIFO 驱逐，无 L2 Host DRAM Offload；且 `model_runner.py` 第 115 行 `kv_cache` 布局为 `[2, num_layers, num_blocks, ...]`（单块跨层不连续，搬运设计需重点优化）。
   - **解法**：**M1 L1 HBM + L2 `/dev/shm` Pinned DRAM 多级 KV Cache + Layer-wise 异步双流 Offload**（4K 命中回迁 26.7 ms vs 重算 491 ms，且 93.6% D2H 隐藏于计算中）。
4. **瓶颈 4：单卡小 Batch Decode 撞上 HBM 显存带宽墙**
   - **现象**：BS=1 Decode `19.06 ms` 中 GEMM 读 28 GB BF16 权重占 **90.8%（16.75 ms）**，带宽已吃到 ~81% 物理极限。
   - **解法**：**M3 权重量化（W4A16/W8A16）+ 自定义 Triton/CUDA 算子**（按 Amdahl 定律定量预测：Qwen3-14B W4A16 读权重由 28.0 GB 降至 ~8.5 GB，叠加 ~3.5–4.0 ms 固定非权重开销，BS=1 ITL 预计由 18.8 ms 降至 ~9.0–9.5 ms，提速约 2×；在 Qwen3-32B 单卡上更能释放 ~48 GB HBM 避免跨卡 TP）。

---

## 6. 实验方法论与避坑记录（面试加分细节）

1. **`@torch.compile` 冷编译污染**：`layernorm.py` / `activation.py` / `rotary_embedding.py` 使用 `@torch.compile`。原 `baseline_eval.py` 仅用 1 token (`"Hello"`) Warmup，导致 Suite 1 的 `bs1`（512 tok）首步触发 ~1.1~1.5s Inductor JIT 编译（造成 `bs1 TTFT > bs8 TTFT` 的假象）。在 `nsys_profile_baseline.py` 中对目标 Shape 充分 Warmup 后，TP=1 512-tok TTFT 恢复真实的 `71.89 ms`。**后续所有 A/B 压测必须按目标 Shape 预热后再计时。**
2. **`prefix` Round 2 异常变慢待控温**：Suite 3 中 Round 2 与 Round 1 均为 0% 命中、token 数相同，但 Round 2 TTFT P50（3388 ms）显著慢于 Round 1（1997 ms），疑似连续满载 Prefill 触发温度/功耗降频或瞬时同机干扰。**后续 M1 对比实验前需同步采集 `nvidia-smi` 温度/频率/进程快照，确保 A/B 严格公平。**
3. **模型选择策略确认**：日常开发与 M0→M3 全套对照坚持使用 **Qwen3-14B**（迭代快、1P3D 显存裕度好）；简历定稿前可用 **Qwen3-32B**（BF16 65.5 GB，单卡 `util=0.90` 天然仅剩 ~3–5 GB KV）补做 M1（自然溢出）与 M3（单卡免 TP）的高压验收。
