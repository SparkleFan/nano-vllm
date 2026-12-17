"""
Step 3 E2E Verification & A/B Benchmark for M1 V1 Synchronous Multi-Tier KV Cache.

Sub-modes:
  1. correctness:
     Proves that after completely evicting a 2048-tok prefix from HBM L1, reloading it
     from /dev/shm Pinned L2 produces 100% bitwise-identical token_ids to an L1 hit.
  2. prefix_ab:
     Runs M0 Suite 3 (25 sessions x 3584-tok shared prefix, util=0.50 -> ~233 HBM blocks)
     with proper warmup under two clean subprocesses:
       - L2 OFF (baseline)
       - L2 ON  (V1 Sync, 20 GiB /dev/shm pinned pool)
     Saves full A/B comparison to benchmarks/results/m1_v1_sync_prefix.json.
"""

import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmarks.baseline_eval import drive_requests, make_random_prompt, summarize_traces

DEFAULT_MODEL = os.path.expanduser("~/huggingface/Qwen3-14B")
OUT_JSON = ROOT / "benchmarks" / "results" / "m1_v1_sync_prefix.json"


def run_correctness_test(model_path: str):
    from nanovllm import LLM, SamplingParams
    from nanovllm.engine.sequence import Sequence

    print("\n=== [Step 3 Test 1] Bitwise L1-Hit vs L2-Reload Consistency (Qwen3-14B) ===")
    llm = LLM(
        model_path,
        tensor_parallel_size=1,
        enforce_eager=False,
        max_model_len=4096,
        gpu_memory_utilization=0.50,
        enable_l2_kvcache=True,
        l2_kvcache_size_gb=16.0,
    )
    bm = llm.scheduler.block_manager
    num_hbm = len(bm.blocks)
    num_l2 = bm.l2_manager.num_slots
    shm_name = llm.model_runner.l2_pool.shm_name
    print(f"  HBM L1 blocks = {num_hbm}, /dev/shm Pinned L2 slots = {num_l2} ({shm_name})")

    prefix_text = (
        "You are an expert AI infrastructure engineer working on multi-tier KV cache offloading "
        "using PagedAttention, Block-First tensor layouts, and POSIX shared memory pinned via cudaHostRegister. "
    ) * 60
    prefix_ids = llm.tokenizer.encode(prefix_text)[:2048]  # 8 full blocks of 256 tokens
    suffix_ids = llm.tokenizer.encode(" In one clear sentence, explain why pinned memory accelerates PCIe DMA:")
    full_prompt = prefix_ids + suffix_ids
    sp = SamplingParams(temperature=1e-5, max_tokens=32, ignore_eos=True)

    # 1. Cold run: populates L1 and synchronously offloads 8 blocks to L2
    torch.manual_seed(0)
    out_cold = llm.generate([full_prompt], sp, use_tqdm=False)[0]
    l1_after_cold, l2_after_cold = bm.match_prefix(Sequence(full_prompt))
    print(f"  After Cold run: probe=(L1={l1_after_cold}, L2={l2_after_cold}), L2 stores={bm.l2_manager.stores}")
    assert l1_after_cold == 8 and bm.l2_manager.stores >= 8

    # 2. L1 Hit run (same suffix length M -> exact reference for L2 reload!)
    torch.manual_seed(0)
    out_l1 = llm.generate([full_prompt], sp, use_tqdm=False)[0]
    print(f"  [L1 Hit   ] {out_l1['text']!r}")

    # 3. Flush L1 HBM completely using random filler prompts (> num_hbm blocks) so our 8 blocks are evicted from L1
    rng = random.Random(99)
    filler_batches = (num_hbm // 32) + 3  # each batch of 4 x 2048 tok uses 32 blocks
    for _ in range(filler_batches):
        fillers = [make_random_prompt(rng, 2048) for _ in range(4)]
        llm.generate(fillers, SamplingParams(temperature=0.6, max_tokens=2, ignore_eos=True), use_tqdm=False)

    l1_after_flush, l2_after_flush = bm.match_prefix(Sequence(full_prompt))
    print(f"  After L1 flush: probe=(L1={l1_after_flush}, L2={l2_after_flush})")
    assert l1_after_flush == 0, f"Expected 0 L1 hits after flush, got {l1_after_flush}"
    assert l2_after_flush == 8, f"Expected 8 L2 hits after flush, got {l2_after_flush}"

    # 4. L2 Reload run: misses L1, reloads all 8 blocks from /dev/shm L2 via H2D DMA
    l2_hits_before = bm.l2_hits
    torch.manual_seed(0)
    out_l2 = llm.generate([full_prompt], sp, use_tqdm=False)[0]
    l2_hits_delta = bm.l2_hits - l2_hits_before
    print(f"  [L2 Reload] {out_l2['text']!r} (l2_hits_delta={l2_hits_delta})")

    assert l2_hits_delta == 8, f"Expected 8 L2 reloads, got {l2_hits_delta}"
    assert out_l1["token_ids"] == out_l2["token_ids"], (
        f"BITWISE MISMATCH between L1 Hit and L2 Reload!\nL1: {out_l1['token_ids']}\nL2: {out_l2['token_ids']}"
    )
    assert bm.l2_manager.stats()["pinned_blocks"] == 0, "Pin leak detected after L2 reload!"
    print("  [PASS] L1 Hit == L2 Reload: 100% bitwise-identical across all 32 tokens! Zero pin leaks!")

    llm.exit()
    assert not os.path.exists(f"/dev/shm/{shm_name}"), f"/dev/shm leak: {shm_name}"
    print("  [PASS] Clean exit with zero /dev/shm leak!")


def run_prefix_suite_single(model_path: str, enable_l2: bool, l2_gb: float = 20.0) -> dict:
    from nanovllm import LLM, SamplingParams
    from nanovllm.engine.sequence import Sequence

    label = "L2_ON_V1_SYNC" if enable_l2 else "L2_OFF_BASELINE"
    print(f"\n=== [Step 3 Test 2: {label}] Multi-Session Prefix Eviction (util=0.50) ===")

    # Record GPU temp/clock snapshot before starting
    gpu_snap = subprocess.check_output(
        ["nvidia-smi", "--id=0", "--query-gpu=temperature.gpu,clocks.sm,power.draw", "--format=csv,noheader"],
        text=True,
    ).strip()
    print(f"  GPU 0 Pre-run snapshot (temp, sm_clk, power): {gpu_snap}")

    llm = LLM(
        model_path,
        tensor_parallel_size=1,
        enforce_eager=False,
        max_model_len=4096,
        gpu_memory_utilization=0.50,
        enable_l2_kvcache=enable_l2,
        l2_kvcache_size_gb=l2_gb,
    )
    bm = llm.scheduler.block_manager
    num_blocks = len(bm.blocks)
    kv_cap_tokens = num_blocks * llm.scheduler.block_size
    l2_blocks = bm.l2_manager.num_slots if bm.l2_manager is not None else 0
    print(f"  HBM L1: {num_blocks} blocks ({kv_cap_tokens} tok) | Host L2: {l2_blocks} blocks ({l2_blocks * 256} tok)")

    # Proper shape warmup BEFORE timing (fixes M0 cold @torch.compile bias!)
    rng_warm = random.Random(999)
    for plen, bs in [(3648, 4), (64, 4)]:
        llm.generate(
            [make_random_prompt(rng_warm, plen) for _ in range(bs)],
            SamplingParams(temperature=0.6, max_tokens=4, ignore_eos=True),
            use_tqdm=False,
        )
    torch.cuda.synchronize()
    # Reset telemetry after warmup & flush warmup prefixes from L1/L2 by using distinct seed 300 below
    bm.l1_hits = 0
    bm.l2_hits = 0
    if bm.l2_manager is not None:
        bm.l2_manager.hits = 0
        bm.l2_manager.misses = 0

    rng = random.Random(300)
    prefix_len = 3584  # 14 full blocks
    num_sessions = max(12, int((kv_cap_tokens * 1.4) // prefix_len) + 2)
    num_sessions = min(num_sessions, 36)
    session_prefixes = [make_random_prompt(rng, prefix_len) for _ in range(num_sessions)]
    print(f"  Workload: {num_sessions} sessions x {prefix_len}-tok prefix = {num_sessions * prefix_len} tok vs HBM {kv_cap_tokens} tok")

    # Round 1: Cold start (4 requests per batch)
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

    # Round 2: Revisit all sessions with same 3584-tok prefix + new 64-tok suffix
    r2_traces = []
    r2_l1_before = bm.l1_hits
    r2_l2_before = bm.l2_hits
    t0 = time.perf_counter()
    for i in range(0, num_sessions, 4):
        batch_prompts = [
            session_prefixes[j] + make_random_prompt(rng, 64)
            for j in range(i, min(i + 4, num_sessions))
        ]
        batch = [(0, p, 16, f"r2_s{i + k}") for k, p in enumerate(batch_prompts)]
        tr, _, _ = drive_requests(llm, batch)
        r2_traces.extend(tr)
    r2_wall = time.perf_counter() - t0
    s_r2 = summarize_traces(r2_traces, r2_wall)

    total_prefix_blocks = num_sessions * (prefix_len // 256)
    r2_l1_hits = bm.l1_hits - r2_l1_before
    r2_l2_hits = bm.l2_hits - r2_l2_before
    r2_total_hits = r2_l1_hits + r2_l2_hits
    l1_pct = r2_l1_hits / max(1, total_prefix_blocks) * 100.0
    l2_pct = r2_l2_hits / max(1, total_prefix_blocks) * 100.0
    tot_pct = r2_total_hits / max(1, total_prefix_blocks) * 100.0

    print(
        f"  [Round 1 Cold   ] TTFT P50={s_r1['ttft_p50_ms']:7.2f} ms | P99={s_r1['ttft_p99_ms']:7.2f} ms | Wall={s_r1['wall_time_s']:.2f} s"
    )
    print(
        f"  [Round 2 Revisit] TTFT P50={s_r2['ttft_p50_ms']:7.2f} ms | P99={s_r2['ttft_p99_ms']:7.2f} ms | Wall={s_r2['wall_time_s']:.2f} s"
    )
    print(
        f"  [Round 2 Hits   ] Total={tot_pct:5.1f}% (L1={l1_pct:5.1f}% [{r2_l1_hits}], L2={l2_pct:5.1f}% [{r2_l2_hits}] / {total_prefix_blocks} blocks)"
    )

    l2_stats = bm.l2_manager.stats() if bm.l2_manager is not None else None
    llm.exit()
    return {
        "label": label,
        "enable_l2": enable_l2,
        "gpu_pre_snapshot": gpu_snap,
        "hbm_kv_blocks": num_blocks,
        "l2_kv_blocks": l2_blocks,
        "num_sessions": num_sessions,
        "prefix_len": prefix_len,
        "total_prefix_blocks": total_prefix_blocks,
        "round1_cold": s_r1,
        "round2_revisit": s_r2,
        "round2_l1_hit_blocks": r2_l1_hits,
        "round2_l2_hit_blocks": r2_l2_hits,
        "round2_l1_hit_pct": round(l1_pct, 2),
        "round2_l2_hit_pct": round(l2_pct, 2),
        "round2_total_hit_pct": round(tot_pct, 2),
        "l2_manager_stats": l2_stats,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["all", "correctness", "prefix_off", "prefix_on"], default="all")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--out", type=str, default=str(OUT_JSON))
    args = parser.parse_args()

    if args.mode == "correctness":
        run_correctness_test(args.model)
        return
    if args.mode == "prefix_off":
        res = run_prefix_suite_single(args.model, enable_l2=False)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)
        return
    if args.mode == "prefix_on":
        res = run_prefix_suite_single(args.model, enable_l2=True, l2_gb=20.0)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)
        return

    # mode == "all": run each stage in an isolated subprocess for spotless GPU & /dev/shm hygiene
    subprocess.check_call([sys.executable, __file__, "--mode", "correctness", "--model", args.model])
    time.sleep(2)

    results = {"model": args.model, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
    for sub in ["prefix_off", "prefix_on"]:
        tmp = ROOT / "benchmarks" / "results" / f"_tmp_{sub}.json"
        subprocess.check_call([sys.executable, __file__, "--mode", sub, "--model", args.model, "--out", str(tmp)])
        with open(tmp) as f:
            results[sub] = json.load(f)
        tmp.unlink(missing_ok=True)
        time.sleep(2)

    # Print side-by-side summary
    off_r1 = results["prefix_off"]["round1_cold"]
    on_r1 = results["prefix_on"]["round1_cold"]
    off_r2 = results["prefix_off"]["round2_revisit"]
    on_r2 = results["prefix_on"]["round2_revisit"]
    r2_ttft_speedup = off_r2["ttft_p50_ms"] / max(on_r2["ttft_p50_ms"], 1e-6)
    r2_wall_speedup = off_r2["wall_time_s"] / max(on_r2["wall_time_s"], 1e-6)
    r1_overhead_ms = on_r1["ttft_p50_ms"] - off_r1["ttft_p50_ms"]
    r1_overhead_pct = r1_overhead_ms / max(off_r1["ttft_p50_ms"], 1e-6) * 100.0

    results["summary"] = {
        "round1_sync_d2h_ttft_overhead_ms": round(r1_overhead_ms, 2),
        "round1_sync_d2h_ttft_overhead_pct": round(r1_overhead_pct, 2),
        "round2_hit_rate_off_pct": results["prefix_off"]["round2_total_hit_pct"],
        "round2_hit_rate_on_pct": results["prefix_on"]["round2_total_hit_pct"],
        "round2_ttft_p50_speedup": round(r2_ttft_speedup, 2),
        "round2_wall_speedup": round(r2_wall_speedup, 2),
    }

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)

    print("\n================ Step 3 (M1 V1 Sync) A/B Summary ================")
    print(f"Round 1 Cold TTFT P50 : L2 OFF = {off_r1['ttft_p50_ms']:7.2f} ms | L2 ON (V1 Sync) = {on_r1['ttft_p50_ms']:7.2f} ms ({r1_overhead_ms:+.2f} ms / {r1_overhead_pct:+.1f}%)")
    print(f"Round 2 Hit Rate      : L2 OFF = {results['prefix_off']['round2_total_hit_pct']:5.1f}%     | L2 ON (V1 Sync) = {results['prefix_on']['round2_total_hit_pct']:5.1f}% (L2={results['prefix_on']['round2_l2_hit_pct']:.1f}%)")
    print(f"Round 2 TTFT P50      : L2 OFF = {off_r2['ttft_p50_ms']:7.2f} ms | L2 ON (V1 Sync) = {on_r2['ttft_p50_ms']:7.2f} ms ({r2_ttft_speedup:.2f}x faster!)")
    print(f"Round 2 Wall Time     : L2 OFF = {off_r2['wall_time_s']:7.2f} s  | L2 ON (V1 Sync) = {on_r2['wall_time_s']:7.2f} s  ({r2_wall_speedup:.2f}x faster!)")
    print(f"Saved full A/B JSON to: {args.out}")


if __name__ == "__main__":
    main()
