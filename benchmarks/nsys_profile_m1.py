"""
Lightweight Nsight Systems Profiler for M1: V1 Sync vs V2 Dual-Stream Layer-wise Async Overlap.

Captures a clean window containing:
  1. Cold Prefill of 4 x 3648 tokens (56 blocks = 2.35 GB D2H offload to /dev/shm L2)
  2. Immediate 4 Decode steps
so `nsys` SQLite analysis directly measures:
  - Total Prefill wall time (V1 Sync vs V2 Async)
  - Total D2H Memcpy GPU time vs Overlap percentage with Compute kernels on GPU 0!
"""

import argparse
import os
import random
import time

import torch

from nanovllm import LLM, SamplingParams

DEFAULT_MODEL = os.path.expanduser("~/huggingface/Qwen3-14B")


def make_random_prompt(rng: random.Random, length: int) -> list[int]:
    return [rng.randint(100, 50000) for _ in range(length)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["v1_sync", "v2_async"], required=True)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    args = parser.parse_args()

    async_flag = args.mode == "v2_async"
    print(f"[nsys_m1] Initializing Qwen3-14B (mode={args.mode}, async={async_flag})...")
    llm = LLM(
        args.model,
        tensor_parallel_size=1,
        enforce_eager=False,
        max_model_len=4096,
        gpu_memory_utilization=0.50,
        enable_l2_kvcache=True,
        l2_kvcache_size_gb=16.0,
        l2_async_offload=async_flag,
    )
    rng = random.Random(777)

    # Warmup exact shape (4 x 3648) so @torch.compile / FlashAttn are 100% warm
    print("[nsys_m1] Warming up 4 x 3648...")
    warm_prompts = [make_random_prompt(rng, 3648) for _ in range(4)]
    llm.generate(warm_prompts, SamplingParams(temperature=0.6, max_tokens=4, ignore_eos=True), use_tqdm=False)
    torch.cuda.synchronize()

    # Prepare 4 brand-new cold prompts (56 new full blocks = 2.35 GB D2H offload)
    cold_prompts = [make_random_prompt(rng, 3648) for _ in range(4)]

    print(f"[nsys_m1] >>> Starting CUDA Profiler Capture ({args.mode}) <<<")
    torch.cuda.profiler.start()

    torch.cuda.nvtx.range_push(f"{args.mode}_cold_batch4")
    for p in cold_prompts:
        llm.add_request(p, SamplingParams(temperature=0.6, max_tokens=5, ignore_eos=True))

    step_idx = 0
    while not llm.is_finished():
        tag = f"{args.mode}:prefill" if step_idx == 0 else f"{args.mode}:decode_{step_idx}"
        torch.cuda.nvtx.range_push(tag)
        t0 = time.perf_counter()
        _, ntok = llm.step()
        dt_ms = (time.perf_counter() - t0) * 1e3
        torch.cuda.nvtx.range_pop()
        print(f"  step {step_idx} ({'prefill' if ntok > 0 else 'decode'}, ntok={ntok}): {dt_ms:.2f} ms")
        step_idx += 1

    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()
    torch.cuda.profiler.stop()
    print(f"[nsys_m1] >>> Stopped CUDA Profiler Capture ({args.mode}) <<<")
    llm.exit()


if __name__ == "__main__":
    main()
