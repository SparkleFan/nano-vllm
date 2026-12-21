"""
M2 Step 3 Full Disaggregated Prefill-Decode (xPyD) Benchmark Suite on 4x A800 PCIe (Qwen3-14B).

Three apples-to-apples experiments aligned with M0 baseline_eval.py:
  1. exp1_pd_interference:
       16 steady Decode victims (in=256, out=160) + 4 timed 3840-tok long Prefills (out=32)
       on 1P1D (2 GPUs) and 1P3D (4 GPUs), directly vs M0 Colocated (ITL P99 = 557.44 ms).
  2. exp2_tp4_vs_pd_throughput:
       4-GPU throughput & tail latency at in=512, out=256 across bs=64, 128, 256:
       Colocated TP=4 (fresh properly-warmed subprocess) vs 1P3D vs 2P2D.
  3. exp3_xpyd_ratio_ablation:
       4-GPU adaptive topology comparison (1P3D vs 2P2D vs 3P1D) across 3 workload regimes:
         - gen_heavy     : in=256,  out=512 (ratio 0.50, 192 reqs) -> 1P3D optimal
         - balanced      : in=768,  out=256 (ratio 3.00, 160 reqs) -> 2P2D optimal
         - prefill_heavy : in=3584, out=64  (ratio 56.0,  48 reqs) -> 3P1D optimal

All results (including GPU temperature snapshots & P/D routing balance) are persisted to
benchmarks/results/m2_pd_results.json.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from nanovllm.engine.pd_engine import DisaggregatedPDEngine, summarize_pd_results
from nanovllm.sampling_params import SamplingParams

DEFAULT_MODEL = os.path.expanduser("~/huggingface/Qwen3-14B")
RESULTS_DIR = Path(__file__).resolve().parent / "results"
DEFAULT_OUT = RESULTS_DIR / "m2_pd_results.json"


def make_prompt(rng: random.Random, length: int, offset: int = 100) -> list[int]:
    return [rng.randint(offset, 50000) for _ in range(length)]


def get_gpu_telemetry() -> list[dict]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,temperature.gpu,clocks.current.sm,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        )
        rows = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4:
                rows.append(
                    {
                        "gpu": int(parts[0]),
                        "temp_c": int(float(parts[1])),
                        "sm_mhz": int(float(parts[2])),
                        "power_w": round(float(parts[3]), 1),
                    }
                )
        return rows
    except Exception:
        return []


def cooldown_gpus(max_temp_c: int = 68, max_wait_s: float = 30.0):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < max_wait_s:
        tel = get_gpu_telemetry()
        if not tel or max(r["temp_c"] for r in tel) <= max_temp_c:
            return
        time.sleep(2.0)


def warmup_engine(engine: DisaggregatedPDEngine):
    """Run a tiny end-to-end warmup batch so all workers (incl. Sampler/FlashAttn/IPC) are 100% warm."""
    rng = random.Random(1)
    sp = SamplingParams(temperature=0.6, max_tokens=4, ignore_eos=True)
    n = max(4, engine.num_p * 2, engine.num_d * 2)
    reqs = [(0.0, make_prompt(rng, 256), sp, f"warm_{i}") for i in range(n)]
    engine.run_workload(reqs)


def enrich_pd_summary(results, wall_s: float) -> dict:
    s = summarize_pd_results(results, wall_s)
    total_prompt = s["total_prompt_tokens"]
    total_gen = s["total_gen_tokens"]
    s["prompt_throughput_tok_s"] = round(total_prompt / max(wall_s, 1e-6), 2)
    s["total_throughput_tok_s"] = round((total_prompt + total_gen) / max(wall_s, 1e-6), 2)
    s["p_dist"] = dict(Counter(r.p_worker_id for r in results))
    s["d_dist"] = dict(Counter(r.d_worker_id for r in results))
    return s


def run_exp1_on_engine(engine: DisaggregatedPDEngine, label: str) -> dict:
    """
    Exp 1: 16 steady Decode victims (in=256, out=160) + 4 timed 3840-tok long Prefills (out=32).
    Matches M0 baseline_eval.py Suite 2 exact request shapes.
    """
    print(f"\n--- [Exp 1: PD Interference | {label}] ---")
    sp_victim = SamplingParams(temperature=0.6, max_tokens=160, ignore_eos=True)
    sp_long = SamplingParams(temperature=0.6, max_tokens=32, ignore_eos=True)

    # 1a. Clean Decode Only (16 victims)
    rng = random.Random(200)
    clean_reqs = [(0.0, make_prompt(rng, 256), sp_victim, "decode_victim") for _ in range(16)]
    res_clean, wall_clean = engine.run_workload(clean_reqs)
    s_clean = enrich_pd_summary(res_clean, wall_clean)
    print(
        f"  [{label} Clean Decode ] All ITL P50={s_clean['itl_p50_ms']:5.2f}ms P99={s_clean['itl_p99_ms']:5.2f}ms | "
        f"Steady P50={s_clean['steady_itl_p50_ms']:5.2f}ms P99={s_clean['steady_itl_p99_ms']:5.2f}ms "
        f"Max={s_clean['steady_itl_max_ms']:5.2f}ms | TPOT={s_clean['tpot_mean_ms']:5.2f}ms | "
        f"Gen={s_clean['gen_throughput_tok_s']:6.1f} tok/s"
    )

    # 1b. Mixed Workload: 16 victims at t=0 + 4 long 3840-tok prefills at t = 0.7, 1.3, 1.9, 2.5s
    rng = random.Random(200)
    mixed_reqs = [(0.0, make_prompt(rng, 256), sp_victim, "decode_victim") for _ in range(16)]
    inject_delays = [0.7, 1.3, 1.9, 2.5]
    for idx, delay_s in enumerate(inject_delays):
        mixed_reqs.append((delay_s, make_prompt(rng, 3840), sp_long, f"long_prefill_{idx}"))

    res_mix, wall_mix = engine.run_workload(mixed_reqs)
    victims = [r for r in res_mix if r.tag == "decode_victim"]
    longs = [r for r in res_mix if r.tag.startswith("long_prefill")]
    s_victims = enrich_pd_summary(victims, wall_mix)
    s_longs = enrich_pd_summary(longs, wall_mix)

    # Verify true wall-clock overlap between long prefills and victim decoding
    t_base = min(r.arrival_t for r in res_mix)
    victim_decode_window = [
        round(min(r.first_token_t - t_base for r in victims), 3),
        round(max(r.finish_t - t_base for r in victims), 3),
    ]
    long_prefill_windows = [
        [round(r.arrival_t - t_base, 3), round(r.first_token_t - t_base, 3)]
        for r in sorted(longs, key=lambda x: x.arrival_t)
    ]

    print(
        f"  [{label} Mixed Victims] All ITL P50={s_victims['itl_p50_ms']:5.2f}ms P99={s_victims['itl_p99_ms']:5.2f}ms | "
        f"Steady P50={s_victims['steady_itl_p50_ms']:5.2f}ms P99={s_victims['steady_itl_p99_ms']:5.2f}ms "
        f"Max={s_victims['steady_itl_max_ms']:5.2f}ms | TPOT={s_victims['tpot_mean_ms']:5.2f}ms"
    )
    print(
        f"  [{label} Mixed 4x3.8K ] TTFT P50={s_longs['ttft_p50_ms']:6.1f}ms Max={s_longs['ttft_max_ms']:6.1f}ms | "
        f"Handoff P50={s_longs['handoff_p50_ms']:5.1f}ms | VictimDecode={victim_decode_window}s vs LongPrefills={long_prefill_windows}s"
    )

    return {
        "clean_decode_only": s_clean,
        "mixed_decode_victims": s_victims,
        "mixed_long_prefills": s_longs,
        "overlap_proof": {
            "victim_decode_window_s": victim_decode_window,
            "long_prefill_windows_s": long_prefill_windows,
        },
    }


def run_exp2_on_engine(engine: DisaggregatedPDEngine, label: str) -> dict:
    """Exp 2: High-concurrency throughput (in=512, out=256) at bs=64, 128, 256."""
    print(f"\n--- [Exp 2: 4-GPU Throughput (in=512, out=256) | {label}] ---")
    out = {}
    sp = SamplingParams(temperature=0.6, max_tokens=256, ignore_eos=True)
    for bs in (64, 128, 256):
        rng = random.Random(42 + bs)
        reqs = [(0.0, make_prompt(rng, 512), sp, f"bs{bs}_{i}") for i in range(bs)]
        res, wall_s = engine.run_workload(reqs)
        s = enrich_pd_summary(res, wall_s)
        out[f"bs{bs}_in512_out256"] = s
        print(
            f"  [{label} BS={bs:>3}] Gen={s['gen_throughput_tok_s']:7.1f} tok/s | "
            f"Total={s['total_throughput_tok_s']:7.1f} tok/s | Wall={s['wall_time_s']:5.2f}s | "
            f"TTFT P50={s['ttft_p50_ms']:6.1f}ms P99={s['ttft_p99_ms']:6.1f}ms | "
            f"Steady ITL P50={s['steady_itl_p50_ms']:5.2f}ms P99={s['steady_itl_p99_ms']:5.2f}ms "
            f"Max={s['steady_itl_max_ms']:5.2f}ms | Handoff P50={s['handoff_p50_ms']:5.1f}ms"
        )
    return out


EXP3_WORKLOADS = [
    ("gen_heavy", 256, 512, 192),      # ratio = 0.50 -> 1P3D optimal
    ("balanced", 768, 256, 160),       # ratio = 3.00 -> 2P2D optimal
    ("prefill_heavy", 3584, 64, 48),   # ratio = 56.0 -> 3P1D optimal
]


def run_exp3_on_engine(engine: DisaggregatedPDEngine, label: str) -> dict:
    """Exp 3: Adaptive xPyD Ratio Ablation across 3 prompt/output ratio regimes."""
    print(f"\n--- [Exp 3: xPyD Ratio Ablation | {label}] ---")
    out = {}
    for name, in_len, out_len, n_reqs in EXP3_WORKLOADS:
        rng = random.Random(1000 + in_len + out_len)
        sp = SamplingParams(temperature=0.6, max_tokens=out_len, ignore_eos=True)
        reqs = [(0.0, make_prompt(rng, in_len), sp, f"{name}_{i}") for i in range(n_reqs)]
        res, wall_s = engine.run_workload(reqs)
        s = enrich_pd_summary(res, wall_s)
        s["workload_spec"] = {
            "in_len": in_len,
            "out_len": out_len,
            "ratio_in_out": round(in_len / out_len, 2),
            "num_reqs": n_reqs,
        }
        out[name] = s
        print(
            f"  [{label} {name:>13} ({n_reqs}x {in_len}/{out_len})] "
            f"Gen={s['gen_throughput_tok_s']:7.1f} | Prompt={s['prompt_throughput_tok_s']:7.1f} | "
            f"Wall={s['wall_time_s']:5.2f}s | TTFT P50={s['ttft_p50_ms']:7.1f}ms | "
            f"Steady ITL P50={s['steady_itl_p50_ms']:5.2f}ms P99={s['steady_itl_p99_ms']:5.2f}ms"
        )
    return out


def run_tp4_baseline_worker(model: str, out_path: str):
    """Subprocess entry point for apples-to-apples TP=4 Exp 2 baseline (bs=64, 128, 256)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from baseline_eval import drive_requests, summarize_traces
    from nanovllm import LLM

    print("\n=== [Exp 2 Baseline: Colocated TP=4 (GPUs 0,1,2,3)] ===")
    t_init = time.perf_counter()
    llm = LLM(
        model,
        tensor_parallel_size=4,
        enforce_eager=False,
        max_model_len=4096,
        max_num_batched_tokens=16384,
        max_num_seqs=512,
        gpu_memory_utilization=0.85,
    )
    init_s = time.perf_counter() - t_init

    # Proper shape warmup to eliminate @torch.compile cold JIT bias
    rng_w = random.Random(7)
    for w_len in (256, 512):
        drive_requests(llm, [(0, make_prompt(rng_w, w_len), 8, "warmup")])

    cases = {}
    for bs in (64, 128, 256):
        rng = random.Random(42 + bs)
        arrivals = [(0, make_prompt(rng, 512), 256, f"bs{bs}_{i}") for i in range(bs)]
        traces, wall_s, stats = drive_requests(llm, arrivals)
        s = summarize_traces(traces, wall_s)
        s.update(stats)
        s["prompt_throughput_tok_s"] = round(s["total_prompt_tokens"] / max(wall_s, 1e-6), 2)
        s["total_throughput_tok_s"] = round(
            (s["total_prompt_tokens"] + s["total_gen_tokens"]) / max(wall_s, 1e-6), 2
        )
        cases[f"bs{bs}_in512_out256"] = s
        print(
            f"  [TP=4 BS={bs:>3}] Gen={s['gen_throughput_tok_s']:7.1f} tok/s | "
            f"Total={s['total_throughput_tok_s']:7.1f} tok/s | Wall={s['wall_time_s']:5.2f}s | "
            f"TTFT P50={s['ttft_p50_ms']:7.1f}ms P99={s['ttft_p99_ms']:7.1f}ms | "
            f"ITL P50={s['itl_p50_ms']:5.2f}ms P99={s['itl_p99_ms']:6.2f}ms Max={s['itl_max_ms']:8.2f}ms"
        )

    llm.exit()
    payload = {"init_time_s": round(init_s, 2), "cases": cases}
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)


def save_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUT))
    parser.add_argument("--resume", action="store_true", help="Reuse already-saved TP4_colocated results if present")
    parser.add_argument(
        "--only",
        type=str,
        choices=["all", "2P2D"],
        default="all",
        help="Run all suites or refresh only 2P2D (merging into existing JSON)",
    )
    parser.add_argument("--tp4-worker-out", type=str, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.tp4_worker_out:
        run_tp4_baseline_worker(args.model, args.tp4_worker_out)
        return

    out_path = Path(args.out)
    existing = {}
    if (args.resume or args.only != "all") and out_path.exists():
        with open(out_path) as f:
            existing = json.load(f)

    if args.only == "2P2D":
        results = existing
        results["timestamp_2p2d_refresh"] = time.strftime("%Y-%m-%d %H:%M:%S")
        cooldown_gpus(max_temp_c=65, max_wait_s=30.0)
        print("\n================ Refreshing 2P2D Thermal-Aware (P=[0,2], D=[1,3]) ================")
        with DisaggregatedPDEngine(
            args.model,
            prefill_gpus=[0, 2],
            decode_gpus=[1, 3],
            max_model_len=4096,
            max_prefill_batched_tokens=4096,
            max_decode_seqs=256,
            gpu_memory_utilization=0.85,
            transfer_gb_per_p=10.0,
            base_dist_port=2480,
        ) as eng:
            print(f"  2P2D ready in {eng.init_time_s:.2f}s | D HBM blocks={eng.d_hbm_blocks}")
            warmup_engine(eng)
            results["exp2_tp4_vs_pd_throughput"]["2P2D"] = {
                "init_time_s": round(eng.init_time_s, 2),
                "gpu_placement": {"prefill_gpus": [0, 2], "decode_gpus": [1, 3]},
                "cases": run_exp2_on_engine(eng, "2P2D"),
                "telemetry_after": get_gpu_telemetry(),
            }
            cooldown_gpus(max_temp_c=65, max_wait_s=20.0)
            results["exp3_xpyd_ratio_ablation"]["2P2D"] = run_exp3_on_engine(eng, "2P2D")
            results["telemetry_after_2p2d_exp3"] = get_gpu_telemetry()
        save_json(out_path, results)
        print(f"\n=== 2P2D REFRESH COMPLETED! Updated {out_path} ===")
        return

    results = {
        "model": args.model,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hardware": "4x NVIDIA A800 80GB PCIe (SYS / No NVLink)",
        "config": {
            "max_model_len": 4096,
            "max_prefill_batched_tokens": 4096,
            "max_decode_seqs": 256,
            "gpu_memory_utilization": 0.85,
            "transfer_gb_per_p": 10.0,
        },
        "telemetry_start": get_gpu_telemetry(),
        "exp1_pd_interference": {},
        "exp2_tp4_vs_pd_throughput": {},
        "exp3_xpyd_ratio_ablation": {},
    }
    if "TP4_colocated" in existing.get("exp2_tp4_vs_pd_throughput", {}):
        results["exp2_tp4_vs_pd_throughput"]["TP4_colocated"] = existing["exp2_tp4_vs_pd_throughput"]["TP4_colocated"]

    # --- 1. Exp 1 on 1P1D (2 GPUs: P=[1], D=[2]) ---
    cooldown_gpus()
    print("\n================ Launching 1P1D (P=[1], D=[2]) ================")
    with DisaggregatedPDEngine(
        args.model,
        prefill_gpus=[1],
        decode_gpus=[2],
        max_model_len=4096,
        max_prefill_batched_tokens=4096,
        max_decode_seqs=256,
        gpu_memory_utilization=0.85,
        transfer_gb_per_p=10.0,
        base_dist_port=2460,
    ) as eng:
        print(f"  1P1D ready in {eng.init_time_s:.2f}s | D HBM blocks={eng.d_hbm_blocks}")
        results["exp1_pd_interference"]["1P1D"] = run_exp1_on_engine(eng, "1P1D")
        results["exp1_pd_interference"]["1P1D"]["init_time_s"] = round(eng.init_time_s, 2)
    save_json(out_path, results)

    # --- 2. Exp 2 Colocated TP=4 Baseline (fresh subprocess, GPUs 0,1,2,3) ---
    if "TP4_colocated" not in results["exp2_tp4_vs_pd_throughput"]:
        cooldown_gpus()
        tmp_tp4 = RESULTS_DIR / "_tmp_m2_tp4.json"
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
        subprocess.check_call(
            [sys.executable, __file__, "--model", args.model, "--tp4-worker-out", str(tmp_tp4)],
            env=env,
        )
        with open(tmp_tp4) as f:
            results["exp2_tp4_vs_pd_throughput"]["TP4_colocated"] = json.load(f)
        tmp_tp4.unlink(missing_ok=True)
        save_json(out_path, results)
    else:
        print("\n=== [Reusing saved TP4_colocated baseline from previous run] ===")

    # --- 3. 1P3D (P=[0], D=[1,2,3]): Exp 1 + Exp 2 + Exp 3 ---
    cooldown_gpus()
    print("\n================ Launching 1P3D (P=[0], D=[1,2,3]) ================")
    with DisaggregatedPDEngine(
        args.model,
        prefill_gpus=[0],
        decode_gpus=[1, 2, 3],
        max_model_len=4096,
        max_prefill_batched_tokens=4096,
        max_decode_seqs=256,
        gpu_memory_utilization=0.85,
        transfer_gb_per_p=10.0,
        base_dist_port=2470,
    ) as eng:
        print(f"  1P3D ready in {eng.init_time_s:.2f}s | D HBM blocks={eng.d_hbm_blocks}")
        results["exp1_pd_interference"]["1P3D"] = run_exp1_on_engine(eng, "1P3D")
        results["exp2_tp4_vs_pd_throughput"]["1P3D"] = {
            "init_time_s": round(eng.init_time_s, 2),
            "cases": run_exp2_on_engine(eng, "1P3D"),
        }
        results["exp3_xpyd_ratio_ablation"]["1P3D"] = run_exp3_on_engine(eng, "1P3D")
    save_json(out_path, results)

    # --- 4. 2P2D (Thermal-aware: P=[0,2], D=[1,3] so sustained Decode runs on cool GPUs): Exp 2 + Exp 3 ---
    cooldown_gpus(max_temp_c=65, max_wait_s=30.0)
    print("\n================ Launching 2P2D (P=[0,2], D=[1,3]) ================")
    with DisaggregatedPDEngine(
        args.model,
        prefill_gpus=[0, 2],
        decode_gpus=[1, 3],
        max_model_len=4096,
        max_prefill_batched_tokens=4096,
        max_decode_seqs=256,
        gpu_memory_utilization=0.85,
        transfer_gb_per_p=10.0,
        base_dist_port=2480,
    ) as eng:
        print(f"  2P2D ready in {eng.init_time_s:.2f}s | D HBM blocks={eng.d_hbm_blocks}")
        warmup_engine(eng)
        results["exp2_tp4_vs_pd_throughput"]["2P2D"] = {
            "init_time_s": round(eng.init_time_s, 2),
            "gpu_placement": {"prefill_gpus": [0, 2], "decode_gpus": [1, 3]},
            "cases": run_exp2_on_engine(eng, "2P2D"),
            "telemetry_after": get_gpu_telemetry(),
        }
        cooldown_gpus(max_temp_c=65, max_wait_s=20.0)
        results["exp3_xpyd_ratio_ablation"]["2P2D"] = run_exp3_on_engine(eng, "2P2D")
        results["telemetry_after_2p2d_exp3"] = get_gpu_telemetry()
    save_json(out_path, results)

    # --- 5. 3P1D (P=[0,1,2], D=[3]): Exp 3 ---
    cooldown_gpus()
    print("\n================ Launching 3P1D (P=[0,1,2], D=[3]) ================")
    with DisaggregatedPDEngine(
        args.model,
        prefill_gpus=[0, 1, 2],
        decode_gpus=[3],
        max_model_len=4096,
        max_prefill_batched_tokens=4096,
        max_decode_seqs=256,
        gpu_memory_utilization=0.85,
        transfer_gb_per_p=10.0,
        base_dist_port=2490,
    ) as eng:
        print(f"  3P1D ready in {eng.init_time_s:.2f}s | D HBM blocks={eng.d_hbm_blocks}")
        results["exp3_xpyd_ratio_ablation"]["3P1D"] = run_exp3_on_engine(eng, "3P1D")
    results["telemetry_end"] = get_gpu_telemetry()
    save_json(out_path, results)

    print(f"\n=== ALL M2 STEP 3 BENCHMARKS COMPLETED! Saved to {out_path} ===")


if __name__ == "__main__":
    main()
