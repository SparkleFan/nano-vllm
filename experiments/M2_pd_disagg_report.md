# M2 实验报告：无 NVLink 多卡平台上的跨进程零拷贝 PD 分离（xPyD）引擎

- **实验日期**：2026-12-21 ~ 2026-12-22
- **目标模型**：Qwen3-14B（BF16，40 层，KV = `160 KiB/tok` = `40 MiB/block`，`block_size=256`）
- **算力平台**：4 × NVIDIA A800 80GB PCIe（全 `SYS` / 无 NVLink / `P2P=NS`）+ 单路 Xeon w9-3475X（`NUMA 0`）+ 503 GiB Host DRAM / 252 GiB `/dev/shm`
- **开发分支**：`feat/m2-pd-disagg`（基于 M1 合并后的 `main` 推进，共 4 个原子化 Commit）
- **核心目标**：根治 M0 暴露的**两大系统级瓶颈**——（1）无 NVLink PCIe 拓扑下 `TP=4` 每步 82 次 Ring AllReduce 通信墙（吞吐仅单卡 1.27×）；（2）Prefill-Decode 同卡混跑引发的 Head-of-Line 阻塞（混入 3.8K 长 Prefill 后 Decode ITL P99 暴涨 27.3× 至 `557.44 ms`）。

---

## 1. 核心结论速览（TL;DR）

| 评估维度 | M0 基线（Colocated / `TP=4`） | M2 `xPyD` PD 分离（零 NCCL） | 实测收益 |
|---|---:|---:|---|
| **在线 PD 混跑尾延迟**<br>(`16 Decode + 4×3.8K Prefill`) | ITL P99 **`557.44 ms`**<br>ITL Max `557.97 ms` ｜ TPOT `36.78 ms` | `1P1D`：`26.20 ms`（Max `26.20 ms`）<br>**`1P3D`：`20.99 ms`**（Max `21.27 ms` ｜ TPOT `19.70 ms`） | **ITL P99 降低 96.2%（26.6×↓）**<br>**TPOT 提速 1.87×**，零抢占零毛刺 |
| **4×A800 高并发吞吐**<br>(`BS=256, in=512, out=256`) | `TP=4` Gen **`2,544.5 tok/s`**<br>Total `7,633.6` ｜ TTFT `7.77 s`<br>ITL Max **`11,958.6 ms`** | **`2P2D` Gen `4,284.8 tok/s`**<br>**Total `12,854.5`** ｜ TTFT **`4.05 s`**<br>Steady ITL Max **`36.15 ms`** | **同并发吞吐 +68.4%（较 M0 BS=64 为 2.31×）**<br>**TTFT 提速 1.92×** ｜ **Max 停顿降 331×** |
| **长上下文 Prefill 扩展**<br>(`48× in=3584, out=64`) | `1P3D` (1 P)：`6,890 prompt tok/s`<br>TTFT P50 `11.84 s`（M0 `TP=4` 仅 1.14×） | `2P2D`：`13,410` (**1.95×**)<br>**`3P1D`：`18,944 prompt tok/s` (2.75×)** ｜ TTFT `4.01 s` | **3 卡 Prefill 近线性 2.75× 扩展**<br>**TTFT 提速 2.96×**，摆脱 PCIe TP 通信墙 |
| **Nsight Systems 硬件验证**<br>(`1P1D`, `16 Decode + 2×3.8K`) | M0 `TP=2`：`1,312` 次 NCCL（占 Prefill 52.4%）；同卡混跑卡死 Decode 491 ms | 双卡 **`NCCL = 0`**；P 端 `Decode=0` / D 端 `Prefill=0`<br>P 端 D2H 重叠 **`99.6%`** ｜ **D 端 Paced H2D 重叠 `99.9%`** | **双端 Compute-DMA 近似 100% 隐藏**<br>P 跑 3.8K 时 D 端 GPU 满载 **`96.7%`** |

---

## 2. 系统架构与核心工程设计

![M2 跨进程零拷贝 PD 分离（xPyD）架构图](./figures/m2_pd_disagg_iclr_zh.svg)

### 2.1 为什么基于 `/dev/shm + cudaHostRegister` 而非 `cudaIpcMemHandle` 或 NCCL？
- **硬件物理约束**：`nvidia-smi topo -m` 确认本机 4×A800 之间全为 `SYS`（无 NVLink、`P2P=NS`），GPU 间不支持直接 PCIe P2P DMA；同时单卡装得下 14B 模型（BF16 ~29.5 GB + ~37 GiB KV Cache），因此将每个 Worker 独立设为 **`TP=1`** 即可彻底消除每步 82 次同步 NCCL AllReduce。
- **零拷贝传输面**：直接复用 M1 的 **Block-First `[N, L, 2, B, H, D]`** 显存布局与 `ShmPinnedKVPool`（POSIX `/dev/shm` + `cudaHostRegister(PORTABLE)`）。M0 微基准实测 4 卡并发 `1P3D` / `2P2D` 聚合带宽高达 **`103.7–107.7 GB/s`**（单卡 `26 GB/s` 零衰减），而单卡 Qwen3-14B Prefill（~8,200 tok/s）产出 KV 速率仅 **`1.34 GB/s`**——PCIe 传输带宽拥有 **~20× 裕度**，完全不构成瓶颈。
- **锁页预算控制（`ulimit -l = 62.9 GiB`）**：每个 P-Worker 独占 1 个 `10 GiB`（256 blocks）传出池并采用无锁单所有者槽位分配器 `PDTransferSlotAllocator`；即使在 `3P1D` 下单个 D-Worker 零拷贝挂载 3 个 P 池，单进程锁页总量也仅 `30 GiB`，安全裕度超过一倍。

### 2.2 五大关键机制与代码资产

| 模块 | 文件路径 | 核心职责与设计亮点 |
|---|---|---|
| **控制面原语** | `nanovllm/engine/pd_transfer.py` | 定义 ~1 KB `PDKVMeta` / `SlotFreeAck` / `PendingIngest` 与 O(1) 无锁 `PDTransferSlotAllocator` |
| **双端 DMA 与 Paced H2D** | `nanovllm/engine/model_runner.py` | P 端跳过 CUDA Graph 捕获、复用 M1 40 层逐层异步 D2H；D 端新增 `attach_pd_remote_pools` 与 **Post-Graph-Launch Paced H2D**（根治 Copy Engine FIFO 队头阻塞） |
| **引擎导出/注入原语** | `nanovllm/engine/llm_engine.py`<br>`nanovllm/engine/block_manager.py` | `prefill_and_export_batch`（导出全量块含不完整尾块并立刻释放 P 卡 HBM）；`can_allocate_raw / allocate_raw` + `start_decode_ingest / promote_ready_ingest`（绕过 Prefill 直接注入 `scheduler.running`） |
| **可配 `xPyD` 编排器** | `nanovllm/engine/pd_engine.py` | 支持任意 `1P1D / 1P3D / 2P2D / 3P1D`；Least-Pending-Tokens (P) + Least-Active-Reqs (D) 路由；**Worst-Case KV Headroom 准入控制**（数学保证 D 节点 0 抢占、永不退化 Prefill）；`SlotFreeAck` 背压；P/D 双端 `Sampler` 预热；**三阶段防悬空优雅退出** |
| **验证与评测体系** | `tests/test_m2_pd_primitives.py`<br>`tests/test_m2_xpyd_engine.py`<br>`benchmarks/bench_m2_pd.py`<br>`benchmarks/nsys_profile_m2.py`<br>`benchmarks/analyze_m2_nsys.py` | 跨进程 32/32 Bitwise 精度对齐（300/512/2048 边界）；4 卡 `1P3D/2P2D` 集成测试；三组全量压测；跨卡 `nsys` 硬件级时间线分析 |

---

## 3. 全量实测结果与分析

![M2 跨进程零拷贝 PD 分离全维度实测对比](./figures/m2_results_comparison_zh.svg)

*(原始数据详见 `benchmarks/results/m2_pd_results.json` 与 `benchmarks/results/nsys_m2_1p1d_summary.txt`。)*

### 3.1 实验一：PD 混跑干扰消除（对齐 M0 Suite 2）
- **负载**：16 路稳态 Decode（`in=256, out=160`）在 `t=0` 启动，4 条 `3840`-tok 长 Prefill（`out=32`）于 `t = 0.7, 1.3, 1.9, 2.5 s` 精准注入稳态 Decode 窗口中央。

| 架构配置 | Victim All ITL P50 | **Victim All ITL P99** | **Steady ITL P99 / Max** | Victim TPOT Mean | 4×3.8K TTFT P50 | KV Handoff P50 |
|---|---:|---:|---:|---:|---:|---:|
| **M0 Colocated (`TP=1`)** | 24.45 ms | **557.44 ms** | 557.44 / **557.97 ms** | 36.78 ms | 526.99 ms | - |
| **`1P1D` (2×A800)** | 23.93 ms | **26.20 ms (-95.3%, 21.3×↓)** | 26.17 / **26.20 ms** | 23.05 ms | **481.1 ms** | 33.2 ms |
| **`1P3D` (4×A800)** | **19.32 ms** | **20.99 ms (-96.2%, 26.6×↓)** | **20.62 / 21.27 ms** | **19.70 ms (1.87×↑)** | **486.6 ms** | 48.0 ms |

- **关键结论**：4 条 3.8K 长 Prefill 窗口 `[0.701–1.186], [1.301–1.787], [1.900–2.388], [2.501–2.988] s` 100% 落入 16 路 Victim Decode 窗口 `[0.308, 3.667] s` 内，在物理隔离下在线 Decode 彻底告别 Prefill 抢占，单用户吐字速度恢复接近纯净 Decode 上限（`19.70 ms/tok ≈ 50.8 tok/s`）。

### 3.2 实验二：4×A800 高并发吞吐与尾停顿（`in=512, out=256`，同台 `TP=4` 对照）

| 并发 (BS) | 指标 | Colocated `TP=4` | `1P3D` | **`2P2D` (热感知 `P=[0,2] D=[1,3]`)** | **`2P2D` vs 同并发 `TP=4`** |
|---:|---|---:|---:|---:|---|
| **BS=64** | Gen / Total 吞吐 | 1,844.4 / 5,533 tok/s | 1,766.4 / 5,299 tok/s | **2,078.5 / 6,236 tok/s** | **+12.7%** |
| **BS=64** | TTFT P50 ｜ ITL Max | 2,655 ms ｜ 1,736 ms | 2,193 ms ｜ **22.9 ms** | **1,138 ms** ｜ 44.5 ms | TTFT **2.33×** ｜ Max **39×↓** |
| **BS=128** | Gen / Total 吞吐 | 2,169.7 / 6,509 tok/s | 2,452.8 / 7,359 tok/s | **3,110.0 / 9,330 tok/s** | **+43.3%** |
| **BS=128** | TTFT P50 ｜ Steady P99 / Max | 4,350 ms ｜ 32.6 / **5,311 ms** | 4,163 ms ｜ **23.9 / 24.4 ms** | **2,051 ms** ｜ **28.1 / 28.4 ms** | TTFT **2.12×** ｜ Max **187×↓** |
| **BS=256** | **Gen / Total 吞吐** | 2,544.5 / 7,634 tok/s | 3,062.4 / 9,187 tok/s | **4,284.8 / 12,855 tok/s** | **+68.4% (vs M0 BS=64 为 2.31×!)** |
| **BS=256** | TTFT P50 / P99 | 7,768 / 13,642 ms | 8,160 / 15,833 ms | **4,046 / 7,989 ms** | TTFT **1.92×** 加速 |
| **BS=256** | ITL P50 / P99 / **Max** | 46.35 / 55.55 / **11,959 ms** | **23.29 / 26.00 / 26.70 ms** | **31.90 / 34.66 / 36.15 ms** | P99 降 **37.6%** ｜ Max 降 **331×** |

### 3.3 实验三：`xPyD` 自适应配比消融（`1P3D` vs `2P2D` vs `3P1D`）

依据算力配比公式 $N_P / N_D \approx (L_{\text{in}} / L_{\text{out}}) \cdot (C_D / C_P)$（单卡 $C_P \approx 8,200\text{ tok/s}$，$C_D \approx 2,500\text{--}3,200\text{ tok/s}$），三类典型业务场景实测完美呈现**三方帕累托最优**：

| 业务负载场景 | 指标 | `1P3D` | `2P2D` | `3P1D` | 胜出拓扑与 Goodput 洞察 |
|---|---|---:|---:|---:|---|
| **生成重型 `gen_heavy`**<br>(`192× 256/512`, `0.5:1`) | Gen 吞吐 / Wall<br>TTFT P50<br>**Steady ITL P50 / P99** | `5,080.8 tok/s` / 19.35s<br>3,217 ms<br>**26.65 / 28.36 ms** | **5,288.1 tok/s** / 18.59s<br>1,544 ms<br>30.91 / 33.26 ms | 3,874.2 tok/s / 25.37s<br>1,339 ms<br>45.73 / 50.35 ms | **`1P3D` 胜出（严格 SLA / 稳态 Goodput）**：唯一满足 `ITL P99 < 30 ms`，且 3D 稳态 Decode 上限 `~7,204 tok/s` 最高（`2P2D` 仅因单波突发排空快 3s 略赢离线墙钟 0.76s） |
| **均衡对话 `balanced`**<br>(`160× 768/256`, `3.0:1`) | **Gen / Total 吞吐**<br>Wall / TTFT P50<br>Steady ITL P50 / P99 | 1,951.5 / 7,806<br>20.99s / 7,891 ms<br>22.56 / 23.85 ms | **2,849.0 / 11,396**<br>**14.38s** / 3,942 ms<br>**28.15 / 32.05 ms** | 2,601.2 / 10,405<br>15.75s / 2,873 ms<br>48.18 / 50.35 ms | **`2P2D` 全面胜出**：P/D 算力完美平衡，吞吐较 `1P3D` 高 **+46.0%**、较 `3P1D` 高 **+9.5%** 且 ITL 低 42% |
| **长文 RAG `prefill_heavy`**<br>(`48× 3584/64`, `56:1`) | **Prompt 吞吐 (扩展比)**<br>Wall / **TTFT P50**<br>Steady ITL P50 / P99 | 6,890 (1.00×)<br>24.97s / 11,841 ms<br>19.00 / 35.36 ms | 13,410 (**1.95×**)<br>12.83s / 6,002 ms<br>19.66 / 20.94 ms | **18,944 (2.75×!)**<br>**9.08s / 4,007 ms**<br>**22.26 / 24.11 ms** | **`3P1D` 压倒性胜出**：3 卡无通信近线性 **2.75×** 扩展，TTFT 提速 **2.96×** |

### 3.4 架构横评：`TP=4` vs `DP=4` vs `xPyD` PD 分离

| 维度 | `TP=4`（Colocated） | `DP=4`（4×独立 `TP=1` 副本） | **M2 `xPyD`（PD 分离）** |
|---|---|---|---|
| **PCIe 跨卡 NCCL 通信** | 每步 82 次同步 AllReduce（通信占 52%） | 无 | **无**（单向异步 `/dev/shm` KV 传输，~20× 带宽裕度） |
| **单卡装不下大模型（如 70B）** | 必需（拆权重） | 不可行 | 需 P/D 内部各自做 TP |
| **离线批吞吐（无 SLA 约束）** | 低（受制于 PCIe 通信墙） | 高（4 卡满算力） | 高（`2P2D` / `1P3D` / `3P1D` 按比匹配） |
| **在线服务 SLA（长 Prefill 混跑 ITL P99）** | 极差（单步卡顿 5–12 秒） | **极差（单卡混跑 ITL P99 仍暴涨 27× 至 557 ms！）** | **极优（物理隔离，ITL P99 稳定 21 ms，降 96.2%）** |
| **P/D 异构与动态配比弹性** | 不支持 | 不支持 | **原生支持 `1P3D / 2P2D / 3P1D` 独立扩缩容** |

---

## 4. Nsight Systems 硬件实锤与三大深度排障实录

### 4.1 跨卡 `nsys` 硬件级时间线证明（`1P1D`, `nsys_m2_1p1d_summary.txt`）

在 `2.24 s` 采集窗口内执行 16 路稳态 Decode + 2 条 `3840`-tok 突发长 Prefill（GPU 1 = P，GPU 3 = D），从 CUPTI 原始 SQLite 统计得到：

| 硬件验证项 | P-Worker (GPU 1, PID 149008) | D-Worker (GPU 3, PID 149638) | 工程含义 |
|---|---:|---:|---|
| **Prefill FlashAttention Kernel 数** | `120`（3 批 × 40 层） | **`0`** | D 卡 100% 杜绝退化 Prefill |
| **Decode Split-KV FA / CUDA Graph 数** | **`0`** / **`0`** | **`5,360`** / **`48,722`** | P 卡 100% 专注 Prefill |
| **NCCL 通信 Kernel 数** | **`0`** | **`0`** | 对比 M0 `TP=2` 的 `1,312` 次直接归零 |
| **KV Cache DMA 传输量与带宽** | `1,840.0 MiB` D2H（1,840 次，Stream 13，`23.43 GB/s`） | `1,840.0 MiB` H2D（46 次，Stream 17，`26.08 GB/s`） | 跑满 PCIe Gen4 x16 线速 |
| **Compute-DMA 双流硬件重叠率** | **P 端逐层 D2H：`99.6%`** (`82.01 / 82.35 ms`) | **D 端 3.8K H2D：`99.9%`** (`48.18 / 48.25 ms`) | 双端搬运几乎 100% 隐藏于计算中 |
| **P 跑 3.8K 长 Prefill 时 D 卡利用率** | Burst #1 `473.1 ms` ｜ Burst #2 `479.1 ms` | **`96.6%` (`457.1 ms`)** ｜ **`96.7%` (`463.5 ms`)** | 跨卡完全并行，与纯净 Decode 利用率一致 |

### 4.2 深度排障 #1（核心亮点）：从 `nsys` 揪出 GPU H2D Copy Engine FIFO 队头阻塞（`0.0% → 99.9%`）
- **现象**：初版 `1P1D` 抓取 `nsys` 后发现，虽然 P 端 D2H 重叠率高达 `99.4%`，但 D 端接收两条 3.8K 长请求（各 15 块 = 600 MiB = `24.1 ms`）的 H2D 竟然显示 **`0.0%` 与 Decode 重叠**，且 Victim Steady ITL Max 出现精确的 `44.03 ms ≈ 20 ms + 24 ms` 毛刺。
- **微秒级根因定位**：查询 SQLite `CUPTI_ACTIVITY_KIND_MEMCPY` 发现，`stream 17` 在 `1188.53..1212.65 ms` 连续占满 GPU 硬件 H2D Copy Engine FIFO 传输 15 个 40 MiB KV 块；而 `compute_stream (stream 7)` 上 `prepare_decode()` 提交的 3 个极小元数据 H2D（`context_lens 64B`、`block_tables 128B`、`temperatures 64B`）直到 **`1212.66 ms`（落后第 15 块仅 0.01 ms！）** 才获得 Copy Engine 执行权，进而将同流后续的 `graph.replay()` 死锁 24.1 ms！
- **解法（Post-Graph-Launch Paced H2D Dispatch）**：改造 `model_runner.py` / `llm_engine.py` / `pd_engine.py`——当 D 卡处于活跃 Decode 状态时，不再于 `llm.step()` 之前塞入 600 MiB，而是等到 `prepare_decode()`（小包走空闲 Copy Engine）+ `graph.replay()` + `sampler()` 全部发射完、CPU 调用 `.tolist()` 同步之前，按单步预算 **`<= 8 blocks`（320 MiB ≈ `12.8 ms < 18.8 ms` 最小 Decode 步长）** 向 `copy_stream` 节流派发。
- **验证**：重抓 `nsys` 后，D 端 3.8K H2D 硬件重叠率从 **`0.0%` 飙升至 `99.9%`**，Victim Steady ITL Max 从 `44.03 ms` 骤降至 **`25.13 ms` (-42.9%)**，连 Handoff P50 都从 `57.5 ms` 降至 **`51.3 ms`**。

### 4.3 深度排障 #2：被动散热 PCIe 机箱热感知拓扑（Thermal-Aware Placement）
- **现象**：首次跑 `2P2D (P=[0,1], D=[2,3])` 时 `balanced` 与 `gen_heavy` 出现反常双峰长尾（`ITL P50=33 ms` vs `P99=72–80 ms`），墙钟时间反而慢于单 D 卡的 `3P1D`。
- **根因**：`nvidia-smi` 遥测发现机箱风道严重不对称——GPU 1/3 处于冷区（`24–29 °C`），GPU 0/2 处于热区（余温高达 `68–74 °C`），持久高载 Decode 压在热区 GPU 2 上触发了 `>83 °C` 降频。
- **解法与收益**：在 `2P2D` 中将短脉冲型 Prefill 放热区、持续高载 Decode 绑定至冷区（**`P=[0,2], D=[1,3]`**），4 卡全程稳定锁频 `1410 MHz`：`BS=256` 吞吐由 `3,750` 跃升至 **`4,285 tok/s` (+14.3%)**，`balanced` 由 `1,632` 跃升至 **`2,849 tok/s` (+74.6%)**。

### 4.4 深度排障 #3：`@torch.compile` Sampler 冷编译毛刺根治
- D-Worker 初始化仅通过 `capture_cudagraph` 预热了主干模型，未预热带 `@torch.compile` 的 `Sampler`，导致首轮真实请求触发 `~230 ms` Inductor JIT 编译毛刺。在 P/D 双端启动阶段补齐 `(bs=1, bs=16)` 动态 Shape 预热后彻底根治。

---

## 5. 大厂 AI Infra 面试高频连环追问（5 题标准答案）

1. **Q1：14B 模型单卡就能装下，为什么不直接做 `DP=4`（起 4 个独立 `TP=1` 副本），而要费劲做 `xPyD` PD 分离？**
   - **答**：`DP=4` 确实能避开无 NVLink 下的 `TP=4` 通信墙、跑出高离线批吞吐，但它在**在线服务 SLA** 上彻底失败——因为每张卡仍是 Prefill-Decode 混跑，只要任一副本进入 1 条 3.8K 长 Prefill，该卡所有在途用户的 Decode ITL P99 仍会从 `20.4 ms` 暴涨 **27.3×** 至 `557.4 ms`（类似 OSDI'24 DistServe 指出的 Goodput 塌缩）。PD 分离同时拿到了**零 TP 通信 + 物理隔离 SLA（`ITL P99 = 21 ms`）+ P/D 独立按负载比扩缩容（`1P3D / 2P2D / 3P1D`）**三重收益。
2. **Q2：你们在无 NVLink 机器上跨进程传 KV Cache，为什么用 `/dev/shm + cudaHostRegister` 而不是 `cudaIpcMemHandle` 或 NCCL？带宽会不会成为瓶颈？**
   - **答**：`nvidia-smi topo` 显示 4 卡间全 `SYS` 且 `P2P=NS`，硬件不支持 PCIe P2P，`cudaIpcMemHandle` 无法直连；而 NCCL 强耦合通信组且容易引入集体同步开销。借助 M1 的 **Block-First** 布局，我们将 POSIX `/dev/shm` 通过 `cudaHostRegister(PORTABLE)` 注册为跨进程零拷贝锁页内存池：实测 4 卡并发 `1P3D/2P2D` 聚合带宽 **`103.7 GB/s`**（单卡 `26 GB/s`），而单卡 Qwen3-14B Prefill（8,200 tok/s）产出 KV 速率仅 **`1.34 GB/s`**，传输带宽有近 **20× 裕度**，叠加双端异步流后硬件隐藏率达 **99.6% / 99.9%**。
3. **Q3：怎么保证跨进程 KV Cache 的内存一致性、零抢占和 `/dev/shm` 不泄漏？**
   - **答**：四层闭环保障：（1）**跨进程可见性**：P 端逐层 D2H 在 `copy_stream` 完成后执行 `d2h_event.synchronize()` 保证所有 40 层数据落入 Host DRAM 后才发送 `PDKVMeta`（不完整尾块也整块传输，D 端零重算）；（2）**无锁回收与背压**：每个 P 独占 1 个池，`PDTransferSlotAllocator` 单进程 O(1) 分配，待 D 端 H2D 完毕回发 `SlotFreeAck` 才归还，池满自然背压；（3）**零抢占准入**：D 端按所有在途请求的 `max_tokens` 计算最坏 KV 块需求（Worst-Case Headroom），数学上保证 0 抢占、永不退化 Prefill；（4）**三阶段优雅退出**：停 P 接单 → 等全部 D `cudaHostUnregister` 并退出 → 发 `Event` 通知 P `shm.unlink()`，杜绝悬空映射。
4. **Q4：你在做 D 端异步 H2D 重叠时遇到过最难缠的底层坑是什么？怎么解决的？**
   - **答**：*(亮出王炸案例)* 用 `nsys` 验收时发现 D 端接 3.8K 请求（600 MiB）竟然出现 `0.0%` 重叠和 `24.1 ms` ITL 毛刺。钻进 SQLite 查微秒级时间戳定位到 **GPU H2D Copy Engine FIFO 队头阻塞**——`copy_stream` 提前塞入 15 个 40 MiB 大包占满硬件 DMA 队列，把 `compute_stream` 上 `prepare_decode()` 仅 256 字节的元数据（`context_lens / block_tables / temperatures`）堵死 24.1 ms，卡死了后面的 CUDA Graph！通过实现 **Post-Graph-Launch Paced H2D**（在 `graph.replay()` 发射后、`.tolist()` 同步前按 `<=8 blocks ≈ 12.8 ms < 18.8 ms` 节流派发），将 D 端 H2D 重叠率从 **`0.0%` 拉升至 `99.9%`**，ITL Max 从 `44.0 ms` 压回 `25.1 ms`。
5. **Q5：这套单机 `/dev/shm` PD 分离如果要扩展到多机千卡集群（类似 Mooncake / DeepSeek / SGLang），架构上怎么演进？**
   - **答**：控制面（`PDKVMeta` / `SlotFreeAck` / Worst-Case Headroom / 路由配比）完全保留，只需把数据面的 `ShmPinnedKVPool` 抽象替换为 **RDMA GPUDirect（UCX / Mooncake Transfer Engine / NIXL）**：利用我们已改好的 **Block-First** 物理连续布局注册 MR（Memory Region），P 端逐层用单边 `RDMA Write` 直写 D 端预分配 HBM 块（无需目标 CPU 介入），最后通过小包控制面通知 `Ready`，并结合全局 L2 DRAM/NVMe KV 池实现“以 KV Cache 为中心”的 Disaggregated Serving。

---

## 6. 简历 STAR 写法（直接可用）

### 精简版（适合 1 条高密度 Bullet）
- **跨进程零拷贝 PD 分离引擎（`xPyD`）与硬件级 DMA 调优**：针对无 NVLink PCIe 多卡平台 `TP=4` 通信墙（吞吐仅单卡 1.27×）与 PD 混跑尾延迟抖动（ITL P99 飙升 27.3× 至 557 ms）问题，设计并实现了可动态配置 `1P3D / 2P2D / 3P1D` 的多进程 PD 分离引擎；基于 Block-First 布局与 `/dev/shm + cudaHostRegister` 零拷贝池消除全部 NCCL 通信，结合 Worst-Case KV 准入控制实现 D 端零抢占，并通过 `nsys` 定位并根治 GPU H2D Copy Engine FIFO 队头阻塞（实现 Post-Graph-Launch Paced H2D，将 D 端 H2D-Compute 重叠率由 **0.0% 提升至 99.9%**，P 端逐层 D2H 重叠 **99.6%**）。在 4×A800（Qwen3-14B）上，在线混跑 **ITL P99 由 557.4 ms 降至 21.0 ms（-96.2%，26.6×↓）**，高并发吞吐达 **4,285 tok/s（较同并发 `TP=4` 提升 +68.4%，较 M0 基线提升 2.31×，Max 停顿降 331×）**，长上下文 3P1D 实现 **2.75× 近线性扩展**。
