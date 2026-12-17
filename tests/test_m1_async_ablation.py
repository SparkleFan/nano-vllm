"""
Step 4 Verification & 3-Way Controlled Ablation for M1 Multi-Tier KV Cache.

Sub-modes:
  1. stress_correctness:
     - Verifies V2 Layer-wise Async D2H -> L1 Flush -> Copy-Stream H2D Reload produces
       100% bitwise-identical token_ids to an L1 hit on Qwen3-14B.
     - Runs rapid-fire max_tokens=1 churn batches to hammer HBM WAR (`offload_event`)
       and L2 RAW/LRU (`in_use_event` / `pin_count`) guards.
  2. ablation (all):
     Runs 3 isolated subprocesses under identical Qwen3-14B util=0.50 (25 sessions x 3584 tok):
       - l2_off   : Baseline (L2 disabled)
       - v1_sync  : M1 V1 Synchronous post-forward D2H (Step 3)
       - v2_async : M1 V2 Dual-Stream Layer-wise Async D2H + Events (Step 4)
     Saves complete results to benchmarks/results/m1_ablation_prefix.json.
"""

import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmarks.baseline_eval import drive_requests, make_random_prompt, summarize_traces

DEFAULT_MODEL = os.path.expanduser("~/huggingface/Qwen3-14B")
OUT_JSON = ROOT / "benchmarks" / "results" / "m1_ablation_prefix.json"


def run_stress_correctness(model_path: str):
    from nanovllm import LLM, SamplingParams
    from nanovllm.engine.sequence import Sequence

    print("\n=== [Step 4 Test 1] V2 Async Bitwise Consistency & WAR/RAW Churn Stress ===")
    llm = LLM(
        model_path,
        tensor_parallel_size=1,
        enforce_eager=False,
        max_model_len=4096,
        gpu_memory_utilization=0.50,
        enable_l2_kvcache=True,
        l2_kvcache_size_gb=16.0,
        l2_async_offload=True,
    )
    bm = llm.scheduler.block_manager
    num_hbm = len(bm.blocks)
    shm_name = llm.model_runner.l2_pool.shm_name
    print(f"  HBM L1={num_hbm} blks | L2={bm.l2_manager.num_slots} slots (async=True, {shm_name})")

    prefix_text = (
        "You are an expert AI infrastructure engineer optimizing LLM serving systems "
        "with CUDA streams, cudaEvent synchronization, PagedAttention, and zero-copy /dev/shm pools. "
    ) * 120
    prefix_ids = llm.tokenizer.encode(prefix_text)[:2048]  # 8 full blocks
    assert len(prefix_ids) == 2048
    suffix_ids = llm.tokenizer.encode(" Briefly explain how cudaEvent prevents WAR races between compute and copy streams:")
    full_prompt = prefix_ids + suffix_ids
    sp = SamplingParams(temperature=1e-5, max_tokens=32, ignore_eos=True)

    # 1. Cold run with V2 Layer-wise Async D2H
    torch.manual_seed(0)
    llm.generate([full_prompt], sp, use_tqdm=False)
    l1_c, l2_c = bm.match_prefix(Sequence(full_prompt))
    print(f"  After Async Cold run: probe=(L1={l1_c}, L2={l2_c}), L2 stores={bm.l2_manager.stores}")
    assert l1_c == 8 and bm.l2_manager.stores >= 8

    # 2. L1 reference run
    torch.manual_seed(0)
    out_l1 = llm.generate([full_prompt], sp, use_tqdm=False)[0]
    print(f"  [L1 Hit        ] {out_l1['text']!r}")

    # 3. Rapid-fire max_tokens=1 churn (immediately frees & overwrites HBM blocks right after async D2H!)
    rng = random.Random(2026)
    filler_batches = (num_hbm // 32) + 4
    for _ in range(filler_batches):
        fillers = [make_random_prompt(rng, 2048) for _ in range(4)]
        llm.generate(fillers, SamplingParams(temperature=0.6, max_tokens=1, ignore_eos=True), use_tqdm=False)

    l1_f, l2_f = bm.match_prefix(Sequence(full_prompt))
    print(f"  After rapid max_tokens=1 flush: probe=(L1={l1_f}, L2={l2_f})")
    assert l1_f == 0 and l2_f == 8

    # 4. Reload from L2 via copy_stream H2D + compute_stream.wait_event
    torch.manual_seed(0)
    out_l2 = llm.generate([full_prompt], sp, use_tqdm=False)[0]
    print(f"  [V2 Async L2   ] {out_l2['text']!r}")
    assert out_l1["token_ids"] == out_l2["token_ids"], (
        f"V2 Async L2 mismatch!\nL1: {out_l1['token_ids']}\nL2: {out_l2['token_ids']}"
    )
    assert bm.l2_manager.stats()["pinned_blocks"] == 0

    # 5. Immediate back-to-back revisit of freshly async-offloaded prompt (tests L2 RAW ordering!)
    p2_ids = llm.tokenizer.encode("Distributed LLM inference relies heavily on PCIe DMA and shared memory pools. " * 260)[:2048]
    assert len(p2_ids) == 2048
    p2_full = p2_ids + llm.tokenizer.encode(" State one advantage of 1P3D disaggregation:")
    # Write with max_tokens=1 (returns immediately while Layer 39 D2H is in flight), flush L1, then reload!
    llm.generate([p2_full], SamplingParams(temperature=1e-5, max_tokens=1, ignore_eos=True), use_tqdm=False)
    torch.manual_seed(0)
    p2_l1 = llm.generate([p2_full], sp, use_tqdm=False)[0]
    for _ in range(filler_batches):
        fillers = [make_random_prompt(rng, 2048) for _ in range(4)]
        llm.generate(fillers, SamplingParams(temperature=0.6, max_tokens=1, ignore_eos=True), use_tqdm=False)
    torch.manual_seed(0)
    p2_l2 = llm.generate([p2_full], sp, use_tqdm=False)[0]
    assert p2_l1["token_ids"] == p2_l2["token_ids"], "Immediate max_tokens=1 async offload RAW/WAR corruption!"
    print("  [PASS] V2 Async L1 == L2 bitwise exact (32/32 tok) + rapid WAR/RAW churn stress passed!")

    llm.exit()
    assert not os.path.exists(f"/dev/shm/{shm_name}"), f"/dev/shm leak: {shm_name}"
    print("  [PASS] Clean exit with zero /dev/shm leak and zero atexit errors!")


def run_prefix_mode(model_path: str, mode_name: str, enable_l2: bool, async_offload: bool, l2_gb: float = 20.0) -> dict:
    from nanovllm import LLM, SamplingParams

    print(f"\n=== [Step 4 Ablation: {mode_name}] enable_l2={enable_l2}, async_offload={async_offload} ===")
    gpu_snap = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,temperature.gpu,clocks.sm,power.draw", "--format=csv,noheader"],
        text=True,
    ).strip().splitlines()[0]
    print(f"  Visible GPU 0 Pre-run snapshot: {gpu_snap}")

    llm = LLM(
        model_path,
        tensor_parallel_size=1,
        enforce_eager=False,
        max_model_len=4096,
        gpu_memory_utilization=0.50,
        enable_l2_kvcache=enable_l2,
        l2_kvcache_size_gb=l2_gb,
        l2_async_offload=async_offload,
    )
    bm = llm.scheduler.block_manager
    num_blocks = len(bm.blocks)
    kv_cap_tokens = num_blocks * llm.scheduler.block_size
    l2_blocks = bm.l2_manager.num_slots if bm.l2_manager is not None else 0

    # Thorough shape warmup before timing
    rng_warm = random.Random(999)
    for plen, bs in [(3648, 4), (64, 4)]:
        llm.generate(
            [make_random_prompt(rng_warm, plen) for _ in range(bs)],
            SamplingParams(temperature=0.6, max_tokens=4, ignore_eos=True),
            use_tqdm=False,
        )
    torch.cuda.synchronize()
    bm.l1_hits = 0
    bm.l2_hits = 0
    if bm.l2_manager is not None:
        bm.l2_manager.hits = 0
        bm.l2_manager.misses = 0

    rng = random.Random(300)
    prefix_len = 3584
    num_sessions = max(12, int((kv_cap_tokens * 1.4) // prefix_len) + 2)
    num_sessions = min(num_sessions, 36)
    session_prefixes = [make_random_prompt(rng, prefix_len) for _ in range(num_sessions)]

    # Round 1: Cold Start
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

    # Round 2: Revisit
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

    print(f"  [Round 1 Cold   ] TTFT P50={s_r1['ttft_p50_ms']:7.2f} ms | P99={s_r1['ttft_p99_ms']:7.2f} ms | Wall={s_r1['wall_time_s']:.2f} s")
    print(f"  [Round 2 Revisit] TTFT P50={s_r2['ttft_p50_ms']:7.2f} ms | P99={s_r2['ttft_p99_ms']:7.2f} ms | Wall={s_r2['wall_time_s']:.2f} s")
    print(f"  [Round 2 Hits   ] Total={tot_pct:5.1f}% (L1={l1_pct:5.1f}%, L2={l2_pct:5.1f}%)")

    l2_stats = bm.l2_manager.stats() if bm.l2_manager is not None else None
    llm.exit()
    return {
        "mode": mode_name,
        "enable_l2": enable_l2,
        "async_offload": async_offload,
        "gpu_pre_snapshot": gpu_snap,
        "hbm_kv_blocks": num_blocks,
        "l2_kv_blocks": l2_blocks,
        "num_sessions": num_sessions,
        "prefix_len": prefix_len,
        "total_prefix_blocks": total_prefix_blocks,
        "round1_cold": s_r1,
        "round2_revisit": s_r2,
        "round2_l1_hit_pct": round(l1_pct, 2),
        "round2_l2_hit_pct": round(l2_pct, 2),
        "round2_total_hit_pct": round(tot_pct, 2),
        "l2_manager_stats": l2_stats,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["all", "ablation_only", "stress", "l2_off", "v1_sync", "v2_async"], default="all")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--gpus", type=str, default="0,0,0", help="Comma-separated GPU IDs for l2_off,v1_sync,v2_async")
    parser.add_argument("--out", type=str, default=str(OUT_JSON))
    args = parser.parse_args()

    if args.mode == "stress":
        run_stress_correctness(args.model)
        return
    if args.mode in ("l2_off", "v1_sync", "v2_async"):
        cfg = {
            "l2_off": (False, False),
            "v1_sync": (True, False),
            "v2_async": (True, True),
        }[args.mode]
        res = run_prefix_mode(args.model, args.mode, enable_l2=cfg[0], async_offload=cfg[1])
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)
        return

    # Full run: optional stress correctness + 3-way controlled ablation
    if args.mode == "all":
        subprocess.check_call([sys.executable, __file__, "--mode", "stress", "--model", args.model])
        time.sleep(3)

    gpu_ids = [g.strip() for g in args.gpus.split(",")]
    assert len(gpu_ids) == 3, "--gpus must specify 3 GPU IDs (l2_off,v1_sync,v2_async)"
    results = {"model": args.model, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
    for sub, gid in zip(["l2_off", "v1_sync", "v2_async"], gpu_ids):
        tmp = ROOT / "benchmarks" / "results" / f"_tmp_m1_{sub}.json"
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gid
        subprocess.check_call(
            [sys.executable, __file__, "--mode", sub, "--model", args.model, "--out", str(tmp)],
            env=env,
        )
        with open(tmp) as f:
            results[sub] = json.load(f)
        tmp.unlink(missing_ok=True)
        time.sleep(2)

    r1_off = results["l2_off"]["round1_cold"]["ttft_p50_ms"]
    r1_v1 = results["v1_sync"]["round1_cold"]["ttft_p50_ms"]
    r1_v2 = results["v2_async"]["round1_cold"]["ttft_p50_ms"]
    v1_ovh = r1_v1 - r1_off
    v2_ovh = r1_v2 - r1_off
    hidden_pct = (1.0 - max(0.0, v2_ovh) / max(v1_ovh, 1e-6)) * 100.0 if v1_ovh > 0 else 0.0

    r2_off = results["l2_off"]["round2_revisit"]["ttft_p50_ms"]
    r2_v1 = results["v1_sync"]["round2_revisit"]["ttft_p50_ms"]
    r2_v2 = results["v2_async"]["round2_revisit"]["ttft_p50_ms"]

    w2_off = results["l2_off"]["round2_revisit"]["wall_time_s"]
    w2_v1 = results["v1_sync"]["round2_revisit"]["wall_time_s"]
    w2_v2 = results["v2_async"]["round2_revisit"]["wall_time_s"]

    results["ablation_summary"] = {
        "r1_ttft_p50_l2_off_ms": r1_off,
        "r1_ttft_p50_v1_sync_ms": r1_v1,
        "r1_ttft_p50_v2_async_ms": r1_v2,
        "r1_v1_d2h_overhead_ms": round(v1_ovh, 2),
        "r1_v2_d2h_overhead_ms": round(v2_ovh, 2),
        "r1_d2h_overhead_hidden_pct": round(hidden_pct, 1),
        "r2_ttft_p50_l2_off_ms": r2_off,
        "r2_ttft_p50_v1_sync_ms": r2_v1,
        "r2_ttft_p50_v2_async_ms": r2_v2,
        "r2_v2_ttft_speedup": round(r2_off / max(r2_v2, 1e-6), 2),
        "r2_v2_wall_speedup": round(w2_off / max(w2_v2, 1e-6), 2),
    }
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)

    print("\n================ M1 3-Way Ablation Summary (Qwen3-14B) ================")
    print(f"Round 1 Cold TTFT P50 : L2 OFF={r1_off:7.2f}ms | V1 Sync={r1_v1:7.2f}ms ({v1_ovh:+.1f}ms) | V2 Async={r1_v2:7.2f}ms ({v2_ovh:+.1f}ms, D2H hidden {hidden_pct:.1f}%!)")
    print(f"Round 2 Hit Rate      : L2 OFF={results['l2_off']['round2_total_hit_pct']:5.1f}%   | V1 Sync={results['v1_sync']['round2_total_hit_pct']:5.1f}%          | V2 Async={results['v2_async']['round2_total_hit_pct']:5.1f}%")
    print(f"Round 2 TTFT P50      : L2 OFF={r2_off:7.2f}ms | V1 Sync={r2_v1:7.2f}ms          | V2 Async={r2_v2:7.2f}ms ({r2_off/max(r2_v2,1e-6):.2f}x faster!)")
    print(f"Round 2 Wall Time     : L2 OFF={w2_off:6.2f} s  | V1 Sync={w2_v1:6.2f} s           | V2 Async={w2_v2:6.2f} s  ({w2_off/max(w2_v2,1e-6):.2f}x faster!)")
    print(f"Saved ablation JSON to: {args.out}")


if __name__ == "__main__":
    main()
