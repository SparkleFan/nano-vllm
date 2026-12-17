"""
M0 Industrial-Grade Baseline Evaluation Suite for nano-vllm (Qwen3-14B).

Measures exact per-request TTFT, per-token ITL (P50/P95/P99/Max), TPOT, and Throughput
without modifying nano-vllm core code, by driving LLMEngine.step() and tracking each
Sequence's token generation timestamps.

Suites:
  1. tp_scaling     : TP=1 vs TP=2 vs TP=4 (Decode BS=1, BS=8, BS=32 & Batch64 throughput)
  2. pd_interference: Steady Decode stream injected with periodic 4K-token long Prefills
  3. prefix_eviction: Multi-session 4K shared prefixes exceeding HBM capacity (Round 1 -> Round 2)
  4. decode_sweep   : Single-GPU BS=1, 4, 8, 16, 32 Decode TPOT & effective HBM bandwidth
"""

import argparse
import json
import os
import random
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch


DEFAULT_MODEL = os.path.expanduser("~/huggingface/Qwen3-14B")
RESULTS_DIR = Path(__file__).resolve().parent / "results"


@dataclass
class ReqTrace:
    seq_id: int
    tag: str
    prompt_len: int
    arrival_t: float
    first_token_t: float | None = None
    last_token_t: float | None = None
    finish_t: float | None = None
    generated_tokens: int = 0
    itls_ms: list[float] = field(default_factory=list)


def pct(vals: list[float], p: float) -> float:
    return float(np.percentile(vals, p)) if vals else 0.0


def summarize_traces(traces: list[ReqTrace], total_time_s: float) -> dict:
    ttfts = [(r.first_token_t - r.arrival_t) * 1e3 for r in traces if r.first_token_t is not None]
    all_itls = [x for r in traces for x in r.itls_ms]
    tpots = [
        ((r.finish_t - r.first_token_t) * 1e3) / max(1, r.generated_tokens - 1)
        for r in traces
        if r.first_token_t is not None and r.finish_t is not None and r.generated_tokens > 1
    ]
    total_gen_tokens = sum(r.generated_tokens for r in traces)
    total_prompt_tokens = sum(r.prompt_len for r in traces)
    return {
        "num_reqs": len(traces),
        "total_prompt_tokens": total_prompt_tokens,
        "total_gen_tokens": total_gen_tokens,
        "wall_time_s": round(total_time_s, 3),
        "gen_throughput_tok_s": round(total_gen_tokens / max(total_time_s, 1e-6), 2),
        "ttft_p50_ms": round(pct(ttfts, 50), 2),
        "ttft_p95_ms": round(pct(ttfts, 95), 2),
        "ttft_p99_ms": round(pct(ttfts, 99), 2),
        "ttft_max_ms": round(max(ttfts), 2) if ttfts else 0.0,
        "itl_p50_ms": round(pct(all_itls, 50), 2),
        "itl_p95_ms": round(pct(all_itls, 95), 2),
        "itl_p99_ms": round(pct(all_itls, 99), 2),
        "itl_max_ms": round(max(all_itls), 2) if all_itls else 0.0,
        "tpot_mean_ms": round(float(np.mean(tpots)), 2) if tpots else 0.0,
    }


def drive_requests(engine, scheduled_arrivals: list[tuple[int, list[int], int, str]]):
    """
    Drive LLMEngine step-by-step.
    scheduled_arrivals: list of (inject_at_step, prompt_token_ids, max_tokens, tag), sorted by inject_at_step.
    Returns (traces, total_wall_time_s, step_stats).
    """
    from nanovllm.sampling_params import SamplingParams

    pending = list(scheduled_arrivals)
    traces: dict[int, ReqTrace] = {}
    tracked_seqs = {}  # seq_id -> Sequence object
    step_idx = 0
    prefill_steps = 0
    decode_steps = 0
    preemptions = 0

    def inject_due(cur_step: int, now: float):
        while pending and pending[0][0] <= cur_step:
            _, prompt_ids, max_toks, tag = pending.pop(0)
            sp = SamplingParams(temperature=0.6, max_tokens=max_toks, ignore_eos=True)
            engine.add_request(prompt_ids, sp)
            seq = engine.scheduler.waiting[-1]
            tracked_seqs[seq.seq_id] = seq
            traces[seq.seq_id] = ReqTrace(
                seq_id=seq.seq_id,
                tag=tag,
                prompt_len=len(prompt_ids),
                arrival_t=now,
            )

    t_start = time.perf_counter()
    inject_due(0, t_start)

    while pending or not engine.is_finished():
        if engine.is_finished():
            # Fast-forward step index to next pending arrival
            step_idx = pending[0][0]
            inject_due(step_idx, time.perf_counter())
            continue

        waiting_before = len(engine.scheduler.waiting)
        outputs, num_tokens = engine.step()
        now = time.perf_counter()

        if num_tokens > 0:
            prefill_steps += 1
        else:
            decode_steps += 1
            if len(engine.scheduler.waiting) > waiting_before:
                preemptions += len(engine.scheduler.waiting) - waiting_before

        # Update per-sequence token timestamps
        for sid, seq in list(tracked_seqs.items()):
            tr = traces[sid]
            cur_gen = seq.num_completion_tokens
            if cur_gen > tr.generated_tokens:
                if tr.first_token_t is None:
                    tr.first_token_t = now
                else:
                    tr.itls_ms.append((now - tr.last_token_t) * 1e3)
                tr.last_token_t = now
                tr.generated_tokens = cur_gen
            if seq.is_finished:
                tr.finish_t = now
                del tracked_seqs[sid]

        step_idx += 1
        inject_due(step_idx, now)

    total_wall = time.perf_counter() - t_start
    return list(traces.values()), total_wall, {
        "prefill_steps": prefill_steps,
        "decode_steps": decode_steps,
        "preemptions": preemptions,
    }


def make_random_prompt(rng: random.Random, length: int, offset: int = 100) -> list[int]:
    return [rng.randint(offset, 50000) for _ in range(length)]


def run_suite_tp(model: str, tp_size: int, gpu_util: float = 0.85) -> dict:
    from nanovllm import LLM, SamplingParams

    print(f"\n>>> Running Suite 1 (TP={tp_size}) on model={model}")
    t_init = time.perf_counter()
    llm = LLM(
        model,
        tensor_parallel_size=tp_size,
        enforce_eager=False,
        max_model_len=4096,
        gpu_memory_utilization=gpu_util,
    )
    init_s = time.perf_counter() - t_init
    # Warmup
    llm.generate(["Hello"], SamplingParams(temperature=0.6, max_tokens=8, ignore_eos=True), use_tqdm=False)

    rng = random.Random(42)
    results = {"tp_size": tp_size, "init_time_s": round(init_s, 2), "cases": {}}

    for bs, in_len, out_len in [(1, 512, 128), (8, 512, 128), (32, 512, 128), (64, 512, 256)]:
        arrivals = [(0, make_random_prompt(rng, in_len), out_len, f"bs{bs}") for _ in range(bs)]
        traces, wall, stats = drive_requests(llm, arrivals)
        summary = summarize_traces(traces, wall)
        summary.update(stats)
        results["cases"][f"bs{bs}_in{in_len}_out{out_len}"] = summary
        print(
            f"  [TP={tp_size} BS={bs:>2}] Throughput={summary['gen_throughput_tok_s']:7.1f} tok/s | "
            f"TTFT P50={summary['ttft_p50_ms']:6.1f}ms | ITL P50={summary['itl_p50_ms']:5.2f}ms "
            f"P99={summary['itl_p99_ms']:5.2f}ms | Wall={summary['wall_time_s']:5.2f}s"
        )

    return results


def run_suite_single_gpu_diagnostics(model: str) -> dict:
    """Runs Suite 2 (PD Interference) + Suite 4 (Decode BS Sweep) on GPU 0."""
    from nanovllm import LLM, SamplingParams

    print(f"\n>>> Running Suite 2 (PD Interference) & Suite 4 (Decode Sweep) on GPU 0, model={model}")
    llm = LLM(
        model,
        tensor_parallel_size=1,
        enforce_eager=False,
        max_model_len=4096,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.85,
    )
    llm.generate(["Warmup"], SamplingParams(temperature=0.6, max_tokens=8, ignore_eos=True), use_tqdm=False)

    out = {"decode_sweep": {}, "pd_interference": {}}

    # --- Suite 4: Decode BS sweep (1, 4, 8, 16, 32) ---
    rng = random.Random(100)
    print("\n--- [Suite 4] Single-GPU Decode Bandwidth Wall (Qwen3-14B BF16, ~29.5 GB weights) ---")
    for bs in [1, 4, 8, 16, 32]:
        arrivals = [(0, make_random_prompt(rng, 512), 128, f"bs{bs}") for _ in range(bs)]
        traces, wall, stats = drive_requests(llm, arrivals)
        s = summarize_traces(traces, wall)
        # Approximate effective weight-read bandwidth per decode step (29.5 GB / ITL_P50)
        eff_bw_gbs = 29.5 / (s["itl_p50_ms"] / 1e3) if s["itl_p50_ms"] > 0 else 0.0
        s["single_stream_tok_s"] = round(1000.0 / s["itl_p50_ms"], 2) if s["itl_p50_ms"] > 0 else 0.0
        s["est_weight_bw_gbs"] = round(eff_bw_gbs, 1)
        out["decode_sweep"][f"bs{bs}"] = s
        print(
            f"  [BS={bs:>2}] ITL P50={s['itl_p50_ms']:5.2f}ms ({s['single_stream_tok_s']:5.1f} tok/s/req) | "
            f"Total={s['gen_throughput_tok_s']:6.1f} tok/s | Est Weight BW={eff_bw_gbs:6.1f} GB/s"
        )

    # --- Suite 2: PD Interference (16 steady decode reqs + 4 injected 3840-tok long prefills) ---
    rng = random.Random(200)
    print("\n--- [Suite 2] Prefill-Decode Interference (16 Decode reqs + 4 injected 3840-tok Prefills) ---")
    # 2a. Clean Decode baseline (no injected long prefills)
    clean_arrivals = [(0, make_random_prompt(rng, 256), 160, "decode_victim") for _ in range(16)]
    traces_clean, wall_clean, stats_clean = drive_requests(llm, clean_arrivals)
    s_clean = summarize_traces(traces_clean, wall_clean)
    s_clean.update(stats_clean)
    out["pd_interference"]["clean_decode_only"] = s_clean
    print(
        f"  [Clean Decode Only] ITL P50={s_clean['itl_p50_ms']:5.2f}ms | "
        f"P95={s_clean['itl_p95_ms']:5.2f}ms | P99={s_clean['itl_p99_ms']:5.2f}ms | "
        f"Max={s_clean['itl_max_ms']:6.2f}ms"
    )

    # 2b. Mixed workload: 16 decode victims start at step 0; 4 long 3840-tok prompts arrive at steps 25, 55, 85, 115
    rng = random.Random(200)
    mixed_arrivals = [(0, make_random_prompt(rng, 256), 160, "decode_victim") for _ in range(16)]
    for idx, step_t in enumerate([25, 55, 85, 115]):
        mixed_arrivals.append((step_t, make_random_prompt(rng, 3840), 32, f"long_prefill_{idx}"))
    mixed_arrivals.sort(key=lambda x: x[0])

    traces_mix, wall_mix, stats_mix = drive_requests(llm, mixed_arrivals)
    victims = [t for t in traces_mix if t.tag == "decode_victim"]
    longs = [t for t in traces_mix if t.tag.startswith("long_prefill")]
    s_victims = summarize_traces(victims, wall_mix)
    s_longs = summarize_traces(longs, wall_mix)
    out["pd_interference"]["mixed_decode_victims"] = s_victims
    out["pd_interference"]["mixed_long_prefills"] = s_longs
    out["pd_interference"]["mixed_stats"] = stats_mix
    print(
        f"  [Mixed Victims    ] ITL P50={s_victims['itl_p50_ms']:5.2f}ms | "
        f"P95={s_victims['itl_p95_ms']:5.2f}ms | P99={s_victims['itl_p99_ms']:6.2f}ms | "
        f"Max={s_victims['itl_max_ms']:6.2f}ms  <-- Prefill Stall Spike!"
    )
    print(
        f"  [Mixed Long 3.8K  ] TTFT P50={s_longs['ttft_p50_ms']:6.1f}ms | Max={s_longs['ttft_max_ms']:6.1f}ms"
    )

    return out


def run_suite_prefix_eviction(model: str) -> dict:
    """
    Suite 3: Multi-turn / Multi-session Shared Prefix Cache Eviction on single A800.
    Uses gpu_memory_utilization=0.50 (~10 GB KV cache budget ≈ 250 blocks of 256 tok = 64K tokens)
    so 24 sessions x 3584-token shared prefix (86K tokens > 64K HBM budget) triggers realistic
    HBM LRU/FIFO eviction between Round 1 and Round 2, demonstrating the exact pain point M1 solves.
    """
    from nanovllm import LLM, SamplingParams

    print(f"\n>>> Running Suite 3 (Multi-Session Prefix Cache Eviction) on GPU 0, model={model}")
    llm = LLM(
        model,
        tensor_parallel_size=1,
        enforce_eager=False,
        max_model_len=4096,
        gpu_memory_utilization=0.50,
    )
    num_blocks = llm.scheduler.block_manager.blocks.__len__()
    kv_cap_tokens = num_blocks * llm.scheduler.block_size
    print(f"  HBM KV Cache Budget: {num_blocks} blocks ({kv_cap_tokens} tokens, ~{num_blocks * 40 / 1024:.2f} GB)")
    llm.generate(["Warmup"], SamplingParams(temperature=0.6, max_tokens=4, ignore_eos=True), use_tqdm=False)

    rng = random.Random(300)
    prefix_len = 3584  # 14 full blocks of 256 tokens
    # Choose num_sessions so total unique prefix tokens ≈ 1.4x HBM KV capacity (realistic multi-tenant pressure)
    num_sessions = max(12, int((kv_cap_tokens * 1.4) // prefix_len) + 2)
    num_sessions = min(num_sessions, 36)
    session_prefixes = [make_random_prompt(rng, prefix_len) for _ in range(num_sessions)]
    print(
        f"  Simulating {num_sessions} sessions x {prefix_len}-tok shared prefix "
        f"(Total working set = {num_sessions * prefix_len} tok vs HBM cap = {kv_cap_tokens} tok)"
    )

    # Round 1: cold start for all sessions (sequential or small batches of 4 to measure clean TTFT)
    r1_traces = []
    t0 = time.perf_counter()
    for i in range(0, num_sessions, 4):
        batch = [
            (0, session_prefixes[j] + make_random_prompt(rng, 64), 16, f"r1_s{j}")
            for j in range(i, min(i + 4, num_sessions))
        ]
        tr, _, _ = drive_requests(llm, batch)
        r1_traces.extend(tr)
    r1_wall = time.perf_counter() - t0
    s_r1 = summarize_traces(r1_traces, r1_wall)

    # Round 2: same sessions come back with Turn-2 user query (same 3584-tok prefix + new 64-tok suffix)
    r2_traces = []
    r2_cached_hits = 0
    t0 = time.perf_counter()
    for i in range(0, num_sessions, 4):
        batch_prompts = [session_prefixes[j] + make_random_prompt(rng, 64) for j in range(i, min(i + 4, num_sessions))]
        # Peek L1 hit count before running
        for p in batch_prompts:
            from nanovllm.engine.sequence import Sequence
            tmp_seq = Sequence(p)
            hits = llm.scheduler.block_manager.can_allocate(tmp_seq)
            if hits > 0:
                r2_cached_hits += hits
        batch = [(0, p, 16, f"r2_s{i+k}") for k, p in enumerate(batch_prompts)]
        tr, _, _ = drive_requests(llm, batch)
        r2_traces.extend(tr)
    r2_wall = time.perf_counter() - t0
    s_r2 = summarize_traces(r2_traces, r2_wall)

    total_prefix_blocks = num_sessions * (prefix_len // 256)
    hit_rate = r2_cached_hits / max(1, total_prefix_blocks) * 100.0
    print(
        f"  [Round 1 Cold   ] TTFT P50={s_r1['ttft_p50_ms']:6.1f}ms | P99={s_r1['ttft_p99_ms']:6.1f}ms | Wall={s_r1['wall_time_s']:.2f}s"
    )
    print(
        f"  [Round 2 Revisit] TTFT P50={s_r2['ttft_p50_ms']:6.1f}ms | P99={s_r2['ttft_p99_ms']:6.1f}ms | "
        f"L1 Prefix Hit={hit_rate:5.1f}% ({r2_cached_hits}/{total_prefix_blocks} blocks) | Wall={s_r2['wall_time_s']:.2f}s"
    )

    return {
        "hbm_kv_blocks": num_blocks,
        "hbm_kv_tokens": kv_cap_tokens,
        "num_sessions": num_sessions,
        "prefix_len": prefix_len,
        "working_set_tokens": num_sessions * prefix_len,
        "round1_cold": s_r1,
        "round2_revisit": s_r2,
        "round2_l1_hit_rate_pct": round(hit_rate, 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument(
        "--suite",
        type=str,
        choices=["all", "tp1", "tp2", "tp4", "diag", "prefix"],
        default="all",
    )
    parser.add_argument("--out", type=str, default=str(RESULTS_DIR / "baseline_qwen3_14b.json"))
    args = parser.parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.suite == "all":
        # Run each suite in a fresh subprocess to guarantee clean GPU memory & NCCL teardown
        all_results = {"model": args.model, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
        for sub, env_gpus in [
            ("tp1", "0"),
            ("tp2", "0,1"),
            ("tp4", "0,1,2,3"),
            ("diag", "0"),
            ("prefix", "0"),
        ]:
            tmp_out = RESULTS_DIR / f"_tmp_{sub}.json"
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = env_gpus
            cmd = [sys.executable, __file__, "--model", args.model, "--suite", sub, "--out", str(tmp_out)]
            print(f"\n================ Launching sub-suite: {sub} (GPUs={env_gpus}) ================")
            subprocess.check_call(cmd, env=env)
            with open(tmp_out) as f:
                all_results[sub] = json.load(f)
            tmp_out.unlink(missing_ok=True)
            time.sleep(2)

        with open(args.out, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\n=== All M0 baseline results saved to {args.out} ===")
        return

    if args.suite == "tp1":
        res = run_suite_tp(args.model, tp_size=1)
    elif args.suite == "tp2":
        res = run_suite_tp(args.model, tp_size=2)
    elif args.suite == "tp4":
        res = run_suite_tp(args.model, tp_size=4)
    elif args.suite == "diag":
        res = run_suite_single_gpu_diagnostics(args.model)
    elif args.suite == "prefix":
        res = run_suite_prefix_eviction(args.model)

    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
