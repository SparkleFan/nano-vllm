"""
Lightweight Nsight Systems (nsys) Baseline Profiling Driver for nano-vllm (Qwen3-14B).

Uses torch.cuda.profiler.start()/stop() with NVTX annotations so `nsys profile
--capture-range=cudaProfilerApi` captures ONLY warm inference steps (zero weight
loading, zero CUDA Graph capture, zero @torch.compile JIT noise).

Modes:
  - tp1_pd   : Single-GPU (TP=1) BS=1 Decode + BS=16 Decode with injected 3840-tok Prefill
  - tp2_comm : Dual-GPU   (TP=2) BS=1 & BS=16 Prefill+Decode to inspect PCIe NCCL AllReduce
"""

import argparse
import os
import random
import time

import torch

from nanovllm import LLM, SamplingParams

DEFAULT_MODEL = os.path.expanduser("~/huggingface/Qwen3-14B")


def make_random_prompt(rng: random.Random, length: int, offset: int = 100) -> list[int]:
    return [rng.randint(offset, 50000) for _ in range(length)]


def run_steps_with_nvtx(engine, scheduled_arrivals: list[tuple[int, list[int], int]], phase_name: str):
    """Drive engine.step() with per-step NVTX ranges."""
    pending = list(scheduled_arrivals)
    step_idx = 0
    prefill_times_ms = []
    decode_times_ms = []

    def inject_due(cur_step: int):
        while pending and pending[0][0] <= cur_step:
            _, prompt_ids, max_toks = pending.pop(0)
            sp = SamplingParams(temperature=0.6, max_tokens=max_toks, ignore_eos=True)
            engine.add_request(prompt_ids, sp)

    torch.cuda.nvtx.range_push(phase_name)
    inject_due(0)
    while pending or not engine.is_finished():
        if engine.is_finished():
            step_idx = pending[0][0]
            inject_due(step_idx)
            continue

        is_prefill_expected = len(engine.scheduler.waiting) > 0
        tag = f"{phase_name}:prefill_step{step_idx}" if is_prefill_expected else f"{phase_name}:decode_step{step_idx}"
        torch.cuda.nvtx.range_push(tag)
        t0 = time.perf_counter()
        _, num_tokens = engine.step()
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1e3
        torch.cuda.nvtx.range_pop()

        if num_tokens > 0:
            prefill_times_ms.append((step_idx, num_tokens, round(dt_ms, 2)))
        else:
            decode_times_ms.append((step_idx, -num_tokens, round(dt_ms, 2)))

        step_idx += 1
        inject_due(step_idx)
    torch.cuda.nvtx.range_pop()
    return prefill_times_ms, decode_times_ms


def profile_tp1_pd(model: str):
    print(f"[nsys tp1_pd] Initializing Qwen3-14B TP=1 ...")
    llm = LLM(
        model,
        tensor_parallel_size=1,
        enforce_eager=False,
        max_model_len=4096,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.85,
    )
    rng = random.Random(42)

    # Thorough warmup across shapes so @torch.compile / cuBLAS / FlashAttn are completely warm
    print("[nsys tp1_pd] Warming up shapes (512, 4096, 3840)...")
    for prompt_len, bs in [(512, 1), (256, 16), (3840, 1)]:
        prompts = [make_random_prompt(rng, prompt_len) for _ in range(bs)]
        llm.generate(prompts, SamplingParams(temperature=0.6, max_tokens=4, ignore_eos=True), use_tqdm=False)
    torch.cuda.synchronize()

    print("[nsys tp1_pd] >>> Starting CUDA Profiler Capture <<<")
    torch.cuda.profiler.start()

    # Phase A: Clean BS=1 (in=512, out=16)
    p_a, d_a = run_steps_with_nvtx(
        llm,
        [(0, make_random_prompt(rng, 512), 16)],
        phase_name="phaseA_bs1_in512_out16",
    )

    # Phase B: BS=16 steady Decode (in=256, out=24) + 1 injected 3840-tok long Prefill at step 10
    arrivals_b = [(0, make_random_prompt(rng, 256), 24) for _ in range(16)]
    arrivals_b.append((10, make_random_prompt(rng, 3840), 4))
    arrivals_b.sort(key=lambda x: x[0])
    p_b, d_b = run_steps_with_nvtx(
        llm,
        arrivals_b,
        phase_name="phaseB_pd_interference_bs16_plus_3840",
    )

    torch.cuda.synchronize()
    torch.cuda.profiler.stop()
    print("[nsys tp1_pd] >>> Stopped CUDA Profiler Capture <<<")
    print(f"  Phase A prefill steps (step, toks, ms): {p_a}")
    print(f"  Phase A decode  steps (first 5):        {d_a[:5]} (mean={sum(x[2] for x in d_a)/len(d_a):.2f} ms)")
    print(f"  Phase B prefill steps (step, toks, ms): {p_b}")
    print(f"  Phase B decode  steps (first 5):        {d_b[:5]} (mean={sum(x[2] for x in d_b)/len(d_b):.2f} ms)")


def profile_tp2_comm(model: str):
    print(f"[nsys tp2_comm] Initializing Qwen3-14B TP=2 ...")
    llm = LLM(
        model,
        tensor_parallel_size=2,
        enforce_eager=False,
        max_model_len=4096,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.85,
    )
    rng = random.Random(123)

    print("[nsys tp2_comm] Warming up shapes (512x1, 512x16)...")
    for prompt_len, bs in [(512, 1), (512, 16)]:
        prompts = [make_random_prompt(rng, prompt_len) for _ in range(bs)]
        llm.generate(prompts, SamplingParams(temperature=0.6, max_tokens=4, ignore_eos=True), use_tqdm=False)
    torch.cuda.synchronize()

    print("[nsys tp2_comm] >>> Starting CUDA Profiler Capture <<<")
    torch.cuda.profiler.start()

    # Phase A: TP=2 BS=1 (small-message PCIe AllReduce latency)
    p_a, d_a = run_steps_with_nvtx(
        llm,
        [(0, make_random_prompt(rng, 512), 16)],
        phase_name="phaseA_tp2_bs1_in512_out16",
    )

    # Phase B: TP=2 BS=16 (8192-tok Prefill large-message PCIe AllReduce + BS=16 Decode)
    arrivals_b = [(0, make_random_prompt(rng, 512), 16) for _ in range(16)]
    p_b, d_b = run_steps_with_nvtx(
        llm,
        arrivals_b,
        phase_name="phaseB_tp2_bs16_in512_out16",
    )

    torch.cuda.synchronize()
    torch.cuda.profiler.stop()
    print("[nsys tp2_comm] >>> Stopped CUDA Profiler Capture <<<")
    print(f"  Phase A prefill steps (step, toks, ms): {p_a}")
    print(f"  Phase A decode  steps (first 5):        {d_a[:5]} (mean={sum(x[2] for x in d_a)/len(d_a):.2f} ms)")
    print(f"  Phase B prefill steps (step, toks, ms): {p_b}")
    print(f"  Phase B decode  steps (first 5):        {d_b[:5]} (mean={sum(x[2] for x in d_b)/len(d_b):.2f} ms)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["tp1_pd", "tp2_comm"], required=True)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    args = parser.parse_args()
    if args.mode == "tp1_pd":
        profile_tp1_pd(args.model)
    else:
        profile_tp2_comm(args.model)


if __name__ == "__main__":
    main()
