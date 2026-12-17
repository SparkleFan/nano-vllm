# M1 实验报告：多级零拷贝 KV Cache 存储系统（HBM L1 + `/dev/shm` Pinned DRAM L2 + 双流 Layer-wise 异步重叠）

- **实验日期**：2026-12-17
- **开发分支**：`feat/m1-l2-kvcache`（4 个原子提交演进：Step 1 布局 → Step 2 锁页 L2 池 → Step 3 V1 同步版 → Step 4 V2 双流异步版）
- **主力模型**：Qwen3-14B（BF16，40 层，KV = 160 KiB/tok = 40 MiB/block）
- **核心目标**：解决 M0 暴露的 **瓶颈 3（有限 HBM 下的 Prefix Cache 循环颠簸，第 2 轮命中率 0.0%）**，充分利用宿主机 **503 GiB CPU 内存（`/dev/shm` 252 GiB）**，并为 M2（跨进程 1P3D PD 分离）打下零拷贝跨进程 KV 共享底座。

---

## 1. 架构演进与可视化配图

- **改造前后全景对比（含一维物理地址对比）**：[m1_architecture_iclr_zh.svg](./figures/m1_architecture_iclr_zh.svg)（英文版：[m1_architecture_iclr.svg](./figures/m1_architecture_iclr.svg)）
- **V1 同步版端到端执行闭环与时间线拆解**：[m1_step3_sync_flow_zh.svg](./figures/m1_step3_sync_flow_zh.svg)
- **有多级 vs 无多级 KV Cache 全维度实测对比（四联图）**：[m1_before_after_comparison_zh.svg](./figures/m1_before_after_comparison_zh.svg)

### 四步原子化工程落地

| 阶段 | Git Commit / 核心文件 | 解决的物理/系统问题 |
|---|---|---|
| **Step 1：Block-First 显存布局** | `c7f0888`<br>`model_runner.py`, `attention.py`, `tests/test_kv_layout.py` | 将 HBM KV Cache 由 `[2, L, N, 256, 8, 128]` 重构为 **`[N, L, 2, 256, 8, 128]`**，使单块 40 MiB、单层单块 1 MiB 物理连续（回迁 14 块从 **1,120 次碎 DMA 降至 14 次整块 DMA**）；修改 Triton `store_kvcache_kernel` 支持 **`tl.int64` 跨步寻址**（验证至 `9.19× INT32_MAX`，`0.000000` 误差，BS=1 ITL `18.74 ms` 零退化）。 |
| **Step 2：`/dev/shm` 锁页池 & O(1) LRU** | `1cddaf5`<br>`nanovllm/engine/kv_offload.py`, `tests/test_kv_offload.py` | 基于 POSIX `/dev/shm` + `libcudart.so` `cudaHostRegister(PORTABLE)` 构建零拷贝 `bfloat16` 锁页池 `ShmPinnedKVPool`（40 MiB 块实测 **D2H 26.18 / H2D 25.00 GB/s**，支持 `create=False` 跨进程挂载直通 M2）；构建 `L2KVManager`（`OrderedDict` O(1) LRU、`token_ids` 碰撞校验、`pin_count` 防在途块被误踢、安全 `close()` 零泄漏）。 |
| **Step 3：V1 同步版接入引擎** | `06ba3b0`<br>`config.py`, `block_manager.py`, `scheduler.py`, `model_runner.py`, `llm_engine.py`, `tests/test_m1_sync_e2e.py` | 在 `BlockManager` 实现 L1+L2 联合前缀扫描与**两阶段安全分配**（先认领所有 L1 命中防误踢，再为 L2 命中分配 HBM 块并支持同批复用）；通过 `KVTransferPlan` 透传 `h2d_ops / d2h_ops`，推理前整块 H2D 回迁、跳过已缓存前缀计算、推理后同步 D2H 备份。 |
| **Step 4：V2 双流异步重叠 & Event 保护** | *(本次提交)*<br>`context.py`, `attention.py`, `block_manager.py`, `scheduler.py`, `model_runner.py`, `tests/test_m1_async_ablation.py`, `benchmarks/nsys_profile_m1.py`, `benchmarks/analyze_m1_overlap.py` | 引入独立 `copy_stream` 与 40 个预分配 `layer_events`：Prefill 每层 `store_kvcache` 后立刻通过回调触发 1 MiB 逐层异步 D2H，与本层 FlashAttn + MLP 完全并行（Decode CUDA Graph 路径零侵入）；用 `block.offload_event`（防 HBM WAR 覆写）、`copy_stream` FIFO + `in_use_event`（防 L2 RAW / LRU 误踢）、`exit()` 预同步保障并发 100% 安全。 |

---

## 2. 端到端三路控温消融实验（Qwen3-14B）

- **原始数据**：`benchmarks/results/m1_ablation_prefix.json`
- **负载设置**（严格对齐 M0 Suite 3）：`gpu_memory_utilization=0.50`（HBM L1 预算 **233 块 = 59,648 tokens**），Host L2 预算 **20 GiB（512 块 = 131,072 tokens）**；25 个 Session × 3584-tok 共享前缀 + 64-tok 新后缀（每批 4 请求，前缀总工作集 350 块 = 1.50× HBM 容量）；三路实验按相同 Shape 充分预热，并依次调度至凉爽的 **GPU 1 / 2 / 3（25–37°C）** 顺序运行，彻底消除被动散热 A800 的高温降频干扰。

| 指标 | L2 OFF（原版基线） | M1 V1 Sync（Step 3 同步版） | **M1 V2 Async（Step 4 双流异步）** | 相对基线提升 |
|---|---:|---:|---:|---|
| **Round 1 冷启动 TTFT P50** | 1797.93 ms | 1898.68 ms (`+100.8 ms`) | **1776.04 ms** (`-21.9 ms`) | **D2H 阻塞 100% 隐藏（零开销）** |
| **Round 1 冷启动 TTFT P99** | 1802.94 ms | 1909.12 ms (`+106.2 ms`) | **1786.38 ms** | **零尾延迟抖动** |
| **Round 1 整轮 Wall Time** | 13.41 s | 14.04 s (`+0.63 s`) | **13.28 s** | **冷启动零吞吐损失** |
| **Round 2 有效缓存命中率** | **0.0%** (0/350 块) | **100.0%** (L2=350/350) | **100.0%** (L2=350/350) | **彻底消灭 Belady 颠簸** |
| **Round 2 TTFT P50** | **1810.93 ms** | 130.96 ms | **131.11 ms** | **13.81× 加速（延迟降 -92.8%！）** |
| **Round 2 TTFT P99** | **1814.23 ms** | 145.73 ms | **145.63 ms** | **12.46× 加速** |
| **Round 2 整轮 Wall Time** | **13.43 s** | 2.95 s | **2.94 s** | **4.57× 加速** |

> **物理账精确对齐**：Round 2 每批 4 请求 × 14 块 = 56 块（2.35 GB）经 25.0 GB/s PCIe H2D 回迁 ≈ **94 ms** + 仅计算 4×64=256 个新后缀 token ≈ **37 ms** → **`94 + 37 = 131 ms`**，与实测 **`131.11 ms`** 分毫不差。

---

## 3. Nsight Systems 硬件级 Compute-DMA 重叠实证

- **原始数据**：`benchmarks/results/nsys_m1_overlap_summary.txt`（原始 Trace：`nsys_m1_v1_sync.nsys-rep` / `nsys_m1_v2_async.nsys-rep`）
- **测试场景**：4 × 3648-token 冷启动 Prefill（新建 56 块 = 2,240 MiB D2H 落盘至 `/dev/shm` L2），通过 `benchmarks/analyze_m1_overlap.py` 对 `CUPTI_ACTIVITY_KIND_KERNEL` 与 `CUPTI_ACTIVITY_KIND_MEMCPY` 的硬件纳秒区间求精确交集：

| `nsys` 硬件实测维度 | M1 V1 Sync（单流串行） | **M1 V2 Async（双流逐层重叠）** | 变化 |
|---|---:|---:|---|
| **Prefill Wall Time** | 1991.55 ms | **1886.00 ms** | **-105.55 ms** |
| **Compute Stream 活跃 / 内部断层** | 1893.60 ms / **89.58 ms** (Stream 7) | 1879.88 ms / **0.72 ms** (Stream 7) | **计算断层消除 99.2%** |
| **KV D2H Memcpy 总时长 & 流号** | 88.64 ms（56 ops @ 26.50 GB/s, Stream 7） | 107.89 ms（2240 ops @ 21.77 GB/s, **Stream 20**） | 独立拷贝流完全解耦 |
| **硬件真实 Compute ∩ D2H 重叠率** | **0.00 ms（0.0%）** | **107.89 ms（100.0%！）** | **全 40 层 100% 并行重叠** |
| **计算结束后暴露的尾部 D2H** | 0.00 ms（卡在 `sampler` 前） | **0.00 ms** | **连第 39 层尾拷贝也藏在 MLP+LMHead 后** |

---

## 4. 正确性与并发压力验收

- **L1 命中 vs V2 异步 L2 回迁逐位一致性**：强制刷空全部 233 块 HBM L1 后（`probe=(L1=0, L2=8)`），从 `/dev/shm` L2 经 `copy_stream` 回迁 8 个块续写 32 个 token，输出与 L1 原生命中 **32/32 tokens 100% 逐位一致**。
- **高频写覆盖（WAR / RAW）压力测试**：连续注入 `max_tokens=1`（刚发起异步 D2H 即释放并覆写 HBM 块）的高频驱逐批次并回访校验，**0 精度损坏、0 `pin_count` 泄漏、退出后 `/dev/shm` 零文件残留**。
- **工程实验排雷收获（被动散热温漂定位）**：首次在单张 GPU 0 上连续跑 4 轮重 Prefill 消融时，GPU 0 温度从 59°C 飙升至 75°C+ 导致 `v2_async` 出现 2478 ms 降频尾延迟；改用凉爽的 GPU 1/2/3 顺序控温运行后，尾延迟完全消失（P99=1786 ms），顺便彻底验证了 M0 Suite 3 Round 2 异常变慢的根因。

---

## 5. 面试高频深挖 Q&A 与简历 STAR 写法

### 面试官必问的 5 个深挖问题
1. **为什么要把 KV Cache 从 `[2, L, N, ...]` 改成 `[N, L, 2, ...]`？有什么隐藏风险？**
   - 答：PCIe DMA 要求内存连续。原版 1 个 Block 的 40 层 K/V 散落在 80 处，回迁 14 块要发 1,120 次 0.5 MiB 碎拷贝；改成 Block-First 后单块 40 MiB 连续（14 次满速 DMA）、单层单块 1 MiB 连续（适配逐层重叠）。最大隐藏风险是跨步 `stride(0) = 20.97M` 元素，942 块时最大偏移达 `197.3 亿`（`9.19× INT32_MAX`），必须在 Triton `store_kvcache_kernel` 里把 `slot` 强转 `tl.int64` 并实测验证 `flash_attn` 2.x 兼容且 Decode 零退化（18.74 ms vs 18.81 ms）。
2. **为什么用 POSIX `/dev/shm + cudaHostRegister` 而不是 `torch.empty(..., pin_memory=True)`？**
   - 答：两者单卡 PCIe 带宽一致（25.1 / 25.9 GB/s），但 `cudaHostAlloc` 仅限本进程可见；`/dev/shm + cudaHostRegister(PORTABLE)` 既跑满线速，又支持其他进程以 `create=False` 零拷贝直接挂载同一物理页，直接复用给 M2（1P3D 跨进程 PD 分离）。同时需注意受限于 `ulimit -l`（本机 ~62.9 GiB），释放时需先清 Tensor 引用再 `cudaHostUnregister` + `shm.unlink()` 防 `BufferError` 与泄漏。
3. **双流异步 D2H 如何防止数据竞争（WAR / RAW / LRU 误踢）？**
   - 答：三层防线——① **Compute→Copy RAW**：每层 `store_kvcache` 后在 `compute_stream` 记录 `layer_events[l]`，`copy_stream.wait_event()` 保证写完才读；② **HBM 覆写 WAR**：Step 末在 `copy_stream` 记录 `d2h_done` 挂到 `Block.offload_event`，`_allocate_block()` 覆写前检查 `query()`，未完则同步等待；③ **L2 读写 RAW & LRU 保护**：H2D 与 D2H 共用 `copy_stream` 天然 FIFO 保序，`compute_stream.wait_event(h2d_done)` 避免 CPU 阻塞；L2 槽位传输期间 `pin_count > 0` 防 LRU 误踢，解 pin 后挂 `in_use_event` 供淘汰前二次校验。
4. **为什么选择 Prefill 主动逐层 Write-Through，而不是等 HBM 驱逐时才被动 Offload？**
   - 答：被动驱逐发生在 HBM 已满、新请求急等分配的 TTFT 关键路径上，无法与计算重叠；主动逐层 Write-Through 借助独立 `copy_stream`，在 `store_kvcache` 后立刻启动本层 1 MiB D2H，与本层 FlashAttn + MLP（~35 ms vs DMA 2.2 ms）100% 重叠（`nsys` 实证硬件重叠率 100.0%、暴露尾延迟 0.00 ms），后续 L1 驱逐耗时直接为 0 ms。
5. **Decode 阶段为什么零性能退化？**
   - 答：Decode 路径保持 `context.layer_offload_cb = None`，完全不触发回调，CUDA Graph 录制与回放零修改、零 Python 开销。

### 对应简历 STAR Bullet（可直接复制）
> **多级零拷贝 KV Cache 存储系统与计算-DMA 异步重叠（`nano-vllm` / Qwen3-14B / 4×A800 PCIe）**
> - **背景与定位**：针对多租户长上下文场景下有限 HBM 触发的 Prefix Cache 循环颠簸（25 Session×3.6K 工作集下 Round 2 L1 命中率跌至 0%），充分利用宿主机 503 GiB DRAM 构建 L1 HBM + L2 Host DRAM 多级存储。
> - **核心设计**：① 重构 KV 显存为 Block-First `[N, L, 2, B, H, D]` 并改造 Triton `store_kvcache` 支持 `tl.int64` 跨步寻址（验证至 9.19× `INT32_MAX`、Decode 零退化），将 4K 前缀回迁从 1,120 次碎拷贝降至 14 次连续 40 MiB DMA；② 基于 `/dev/shm + cudaHostRegister` 实现跨进程零拷贝锁页内存池（25.0/26.2 GB/s）与 O(1) LRU 管理器；③ 设计 `compute_stream / copy_stream` 逐层异步 Write-Through 流水线及 `cudaEvent` WAR/RAW 并发状态机。
> - **量化结果**：L1 命中与 L2 回迁输出 100% 逐 token 一致；控温三路消融下 Round 2 命中率由 **0.0% 提升至 100.0%**，TTFT P50 由 **1810.9 ms 降至 131.1 ms（13.81× 加速）**、整轮 Wall Time 提速 **4.57×**；经 Nsight Systems 实证 2,240 次逐层 D2H（2.24 GiB）实现 **100.0% 硬件计算-DMA 并行重叠**，计算流断层由 **89.58 ms 压降至 0.72 ms**，冷启动零额外延迟开销。
