"""
Analyze Nsight Systems (.sqlite) traces captured by nsys_profile_baseline.py.

Breaks down each NVTX-annotated Prefill / Decode step into:
  - Wall time (ms) vs Active GPU time (merged intervals on GPU 0) vs CPU/Bubble overhead (ms)
  - Exact kernel time breakdown: GEMM/Linear, FlashAttention, NCCL Comm, RMSNorm, SiLU, RoPE,
    store_kvcache, Sampler, Other.
"""

from __future__ import annotations

import argparse
import sqlite3
from collections import defaultdict


def classify_kernel(name: str) -> str:
    n = name.lower()
    if "nccl" in n:
        return "NCCL_Comm"
    if "gemm" in n or "cutlass" in n or "splitkreduce" in n or "gemv" in n:
        return "GEMM_Linear"
    if "flash" in n:
        return "FlashAttention"
    if "store_kvcache" in n:
        return "Store_KVCache"
    if "rsqrt" in n or "rms" in n:
        return "RMSNorm"
    if "silu" in n:
        return "SiLU_Mul"
    if "cat_0" in n or "cat_1" in n or "rotary" in n or "rope" in n:
        return "RoPE"
    if "softmax" in n or "argmax" in n or "exponential" in n:
        return "Sampler"
    return "Other"


def merge_intervals_ns(intervals: list[tuple[int, int]]) -> int:
    if not intervals:
        return 0
    intervals.sort()
    total = 0
    cur_s, cur_e = intervals[0]
    for s, e in intervals[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return total


def analyze_sqlite(path: str, device_id: int = 0) -> str:
    conn = sqlite3.connect(path)
    cur = conn.cursor()

    devices = [r[0] for r in cur.execute("SELECT DISTINCT deviceId FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY deviceId")]
    lines = []
    lines.append(f"=== Nsight Systems Trace Analysis: {path} ===")
    lines.append(f"Devices captured in kernel table: {devices} (reporting deviceId={device_id})")

    # Load all kernels on target device
    kernels = cur.execute(
        """
        SELECT k.start, k.end, s.value
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON k.shortName = s.id
        WHERE k.deviceId = ?
        ORDER BY k.start
        """,
        (device_id,),
    ).fetchall()

    # Load NVTX PushPop ranges (start, end, text)
    nvtx_rows = cur.execute(
        """
        SELECT start, end, COALESCE(text, (SELECT value FROM StringIds WHERE id = NVTX_EVENTS.textId))
        FROM NVTX_EVENTS
        WHERE end IS NOT NULL AND end > start
        ORDER BY start
        """
    ).fetchall()

    # Separate top-level phases and per-step tags
    step_ranges = [(s, e, t) for s, e, t in nvtx_rows if t and ":" in t]
    phase_ranges = [(s, e, t) for s, e, t in nvtx_rows if t and ":" not in t and t.startswith("phase")]

    def summarize_window(s: int, e: int):
        # Kernels overlapping [s, e]
        cats = defaultdict(int)
        counts = defaultdict(int)
        intervals = []
        for ks, ke, kname in kernels:
            if ke <= s:
                continue
            if ks >= e:
                break
            cs, ce = max(ks, s), min(ke, e)
            dur = ce - cs
            if dur <= 0:
                continue
            cat = classify_kernel(kname)
            cats[cat] += dur
            counts[cat] += 1
            intervals.append((cs, ce))
        gpu_busy_ns = merge_intervals_ns(intervals)
        return (e - s), gpu_busy_ns, cats, counts

    cat_order = [
        "GEMM_Linear",
        "NCCL_Comm",
        "FlashAttention",
        "RMSNorm",
        "SiLU_Mul",
        "RoPE",
        "Store_KVCache",
        "Sampler",
        "Other",
    ]

    lines.append("\n--- [1] Phase Summary (GPU 0) ---")
    for ps, pe, pname in phase_ranges:
        wall_ns, busy_ns, cats, counts = summarize_window(ps, pe)
        wall_ms = wall_ns / 1e6
        busy_ms = busy_ns / 1e6
        bubble_ms = max(0.0, wall_ms - busy_ms)
        total_k_ns = sum(cats.values()) or 1
        lines.append(
            f"\nPhase: {pname}\n"
            f"  Wall={wall_ms:7.2f} ms | GPU_Active={busy_ms:7.2f} ms ({busy_ms/wall_ms*100:5.1f}%) | "
            f"CPU/Sync_Bubble={bubble_ms:6.2f} ms ({bubble_ms/wall_ms*100:4.1f}%)"
        )
        for c in cat_order:
            if cats[c] > 0:
                lines.append(
                    f"    {c:<16}: {cats[c]/1e6:7.2f} ms ({cats[c]/total_k_ns*100:5.1f}% of kernel time, {counts[c]:5d} launches)"
                )

    lines.append("\n--- [2] Representative Per-Step Breakdown (Prefill vs Steady Decode) ---")
    # Group steps by (phase, kind)
    grouped = defaultdict(list)
    for ss, se, tag in step_ranges:
        phase, step_label = tag.split(":", 1)
        kind = "prefill" if step_label.startswith("prefill") else "decode"
        grouped[(phase, kind)].append((ss, se, step_label))

    for (phase, kind), items in grouped.items():
        if kind == "prefill":
            # Show every prefill step individually
            for ss, se, label in items:
                wall_ns, busy_ns, cats, counts = summarize_window(ss, se)
                wall_ms, busy_ms = wall_ns / 1e6, busy_ns / 1e6
                bubble_ms = max(0.0, wall_ms - busy_ms)
                total_k_ns = sum(cats.values()) or 1
                parts = ", ".join(
                    f"{c}={cats[c]/1e6:.2f}ms({cats[c]/total_k_ns*100:.1f}%)"
                    for c in cat_order
                    if cats[c] > 0
                )
                lines.append(
                    f"  [{phase} | {label:<16}] Wall={wall_ms:6.2f}ms | GPU={busy_ms:6.2f}ms ({busy_ms/wall_ms*100:4.1f}%) | "
                    f"Bubble={bubble_ms:5.2f}ms | {parts}"
                )
        else:
            # Average across steady decode steps (skip very first decode step if >3 steps)
            sample = items[2:] if len(items) > 3 else items
            n = len(sample)
            sum_wall = 0
            sum_busy = 0
            sum_cats = defaultdict(int)
            sum_counts = defaultdict(int)
            for ss, se, _ in sample:
                w, b, cats, counts = summarize_window(ss, se)
                sum_wall += w
                sum_busy += b
                for k, v in cats.items():
                    sum_cats[k] += v
                for k, v in counts.items():
                    sum_counts[k] += v
            wall_ms = (sum_wall / n) / 1e6
            busy_ms = (sum_busy / n) / 1e6
            bubble_ms = max(0.0, wall_ms - busy_ms)
            total_k_ns = sum(sum_cats.values()) or 1
            parts = ", ".join(
                f"{c}={sum_cats[c]/n/1e6:.2f}ms({sum_cats[c]/total_k_ns*100:.1f}%)"
                for c in cat_order
                if sum_cats[c] > 0
            )
            lines.append(
                f"  [{phase} | decode avg(n={n:>2})] Wall={wall_ms:6.2f}ms | GPU={busy_ms:6.2f}ms ({busy_ms/wall_ms*100:4.1f}%) | "
                f"Bubble={bubble_ms:5.2f}ms | {parts}"
            )
            # Also report average kernel launches per decode step
            nccl_cnt = sum_counts["NCCL_Comm"] / n
            if nccl_cnt > 0:
                lines.append(f"      -> Avg NCCL launches per decode step: {nccl_cnt:.1f} (avg {sum_cats['NCCL_Comm']/sum_counts['NCCL_Comm']/1e3:.1f} us/launch)")

    conn.close()
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sqlite_path", type=str)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()
    report = analyze_sqlite(args.sqlite_path, device_id=args.device)
    print(report)
    if args.out:
        with open(args.out, "w") as f:
            f.write(report + "\n")


if __name__ == "__main__":
    main()
