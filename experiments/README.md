# `nano-vllm` AI Infra 性能优化实验档案

本目录集中记录基于 `nano-vllm`（主力模型：**Qwen3-14B BF16**，辅以 **Qwen3-32B** 高压验收）在 **4 × NVIDIA A800 80GB PCIe（无 NVLink / 全 `SYS` 拓扑）+ 503 GiB Host DRAM** 平台上的全阶段实验报告、Profiling 证据链与优化前后对照分析。

> 原始压测脚本与原始产物（`.json` / `.txt` / `.nsys-rep` / `.sqlite`）统一保存在 `../benchmarks/` 与 `../benchmarks/results/`。

---

## 硬件与软件基线环境

| 维度 | 配置详情 |
|---|---|
| **GPU** | 4 × NVIDIA A800 80GB PCIe（Ampere SM80，HBM2e 1935 GB/s，BF16 312 TFLOPS，300W TDP） |
| **多卡互联** | PCIe Gen4 x16，`nvidia-smi topo` 全 `SYS`、无 NVLink、`P2P=NS` |
| **CPU & 内存** | 单路 Intel Xeon w9-3475X（36C/72T，1 Socket / NUMA 0），Host DRAM **503 GiB**，`/dev/shm` **252 GiB**（`ulimit -l` ~62.9 GiB） |
| **软件栈** | Driver `550.54.15`，CUDA `12.4`，PyTorch `2.6.0+cu124`，Conda 环境 `nanovllm`，Nsight Systems `2023.4.4`，Nsight Compute `2024.1.1` |
| **主力模型** | Qwen3-14B（BF16，40 层，hidden=5120，intermediate=17408，40 Q heads / 8 KV heads / head_dim=128，vocab=151936 untied；总权重 ~29.5 GB，Decode 实际读权重 ~28.0 GB，KV = 160 KiB/tok = 40 MiB/block） |

---

## 实验里程碑索引

| 里程碑 | 主题 | 状态 | 对应报告 |
|---|---|---|---|
| **M0** | 工业级基线压测 + PCIe DMA 硬件画像 + `nsys` 算子/通信拆解 | ✅ 已完成 | [M0_baseline_report.md](./M0_baseline_report.md) |
| **M1** | L1 HBM + L2 `/dev/shm` Pinned DRAM 多级 KV Cache + 异步 Layer-wise Offload | ✅ 已完成 | [M1_l2_kvcache_report.md](./M1_l2_kvcache_report.md) |
| **M2** | 基于 `/dev/shm` 零拷贝池的 `xPyD`（`1P1D / 1P3D / 2P2D / 3P1D`）跨卡 PD 分离 + Post-Graph Paced H2D + 跨卡 `nsys` 实锤 | ✅ 已完成 | [M2_pd_disagg_report.md](./M2_pd_disagg_report.md) |
| **M3** | Triton / CUDA 底层算子优化（W4A16/量化 GEMV 或融合算子）+ `ncu` 算子级 Profiling | ⏳ 待规划 | *(待生成：`M3_kernel_opt_report.md`)* |
