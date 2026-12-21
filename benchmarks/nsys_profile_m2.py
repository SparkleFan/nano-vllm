"""
Lightweight Cross-GPU Nsight Systems (nsys) Profiling Driver for M2 1P1D Disaggregation.

Uses NVTX capture range (`m2_pd_window`) so `nsys profile --trace=cuda,nvtx
--cuda-graph-trace=node --capture-range=nvtx --nvtx-capture=m2_pd_window
--capture-range-end=stop` captures ONLY the warm ~2.3s concurrent P+D execution window
across both P-Worker (GPU 1) and D-Worker (GPU 3) processes (zero init/warmup noise).

Workload inside `m2_pd_window`:
  - 16 steady Decode victims (in=256, out=80) starting at t=0.0s
  - 2 injected 3840-tok long Prefills (out=16) arriving at t=0.70s and t=1.35s
    right inside the steady Decode window -> proves in hardware CUPTI timestamps:
      1. P-GPU runs pure Prefill + Layer-wise Async D2H (0 Decode, 0 NCCL)
      2. D-GPU runs pure Decode CUDA Graph + concurrent background H2D (0 Prefill, 0 NCCL)
      3. P-GPU's 3840-tok Prefills overlap ~100% in wall-clock time with D-GPU's Decode
"""

from __future__ import annotations

import os
import random
import time

import torch

from nanovllm.engine.pd_engine import DisaggregatedPDEngine, summarize_pd_results
from nanovllm.sampling_params import SamplingParams

DEFAULT_MODEL = os.path.expanduser("~/huggingface/Qwen3-14B")


def make_prompt(rng: random.Random, length: int) -> list[int]:
    return [rng.randint(100, 50000) for _ in range(length)]


def main():
    print("[nsys m2_1p1d] Launching 1P1D (P=[1], D=[3]) ...")
    with DisaggregatedPDEngine(
        DEFAULT_MODEL,
        prefill_gpus=[1],
        decode_gpus=[3],
        max_model_len=4096,
        max_prefill_batched_tokens=4096,
        max_decode_seqs=64,
        gpu_memory_utilization=0.80,
        transfer_gb_per_p=8.0,
        base_dist_port=2510,
    ) as eng:
        p_pid = eng.p_procs[0].pid
        d_pid = eng.d_procs[0].pid
        print(f"[nsys m2_1p1d] Ready in {eng.init_time_s:.2f}s | P_PID={p_pid} (GPU 1), D_PID={d_pid} (GPU 3)")

        # Thorough warmup OUTSIDE NVTX capture window
        rng_w = random.Random(7)
        sp_w = SamplingParams(temperature=0.6, max_tokens=4, ignore_eos=True)
        warm_reqs = [(0.0, make_prompt(rng_w, 256), sp_w, f"w_s_{i}") for i in range(16)]
        eng.run_workload(warm_reqs)
        eng.run_workload([(0.0, make_prompt(rng_w, 3840), sp_w, "w_long")])
        time.sleep(0.1)

        # Build captured workload: 16 steady decode victims + 2 injected 3840-tok long prefills
        rng = random.Random(2026)
        sp_vic = SamplingParams(temperature=0.6, max_tokens=80, ignore_eos=True)
        sp_long = SamplingParams(temperature=0.6, max_tokens=16, ignore_eos=True)
        reqs = [(0.0, make_prompt(rng, 256), sp_vic, "decode_victim") for _ in range(16)]
        reqs.append((0.70, make_prompt(rng, 3840), sp_long, "long_prefill_0"))
        reqs.append((1.35, make_prompt(rng, 3840), sp_long, "long_prefill_1"))

        # Initialize tiny CUDA context on idle GPU 0 in parent solely to fire cudaProfilerStart/Stop
        # across the entire nsys process tree (proven in M0 TP=2 capture).
        _trigger = torch.zeros(1, device="cuda:0")
        torch.cuda.synchronize(0)

        print("[nsys m2_1p1d] >>> Starting CUDA Profiler Capture (m2_pd_window) <<<")
        torch.cuda.profiler.start()
        torch.cuda.nvtx.range_push("m2_pd_window")
        results, wall_s = eng.run_workload(reqs)
        torch.cuda.nvtx.range_pop()
        torch.cuda.profiler.stop()
        print("[nsys m2_1p1d] >>> Stopped CUDA Profiler Capture <<<")
        del _trigger

        victims = [r for r in results if r.tag == "decode_victim"]
        longs = [r for r in results if r.tag.startswith("long_prefill")]
        sv = summarize_pd_results(victims, wall_s)
        sl = summarize_pd_results(longs, wall_s)
        print(
            f"[nsys m2_1p1d] Wall={wall_s:.3f}s | Victims Steady ITL P50={sv['steady_itl_p50_ms']:.2f}ms "
            f"P99={sv['steady_itl_p99_ms']:.2f}ms Max={sv['steady_itl_max_ms']:.2f}ms | "
            f"2x3.8K Long TTFT P50={sl['ttft_p50_ms']:.1f}ms Handoff P50={sl['handoff_p50_ms']:.1f}ms"
        )


if __name__ == "__main__":
    main()
