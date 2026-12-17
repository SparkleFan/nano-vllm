"""
Compute exact hardware Compute-DMA Overlap from Nsight Systems (.sqlite) traces.

Intersects CUPTI_ACTIVITY_KIND_KERNEL intervals with CUPTI_ACTIVITY_KIND_MEMCPY (D2H)
intervals inside the Prefill NVTX window to report:
  - Prefill Wall time, Total Compute GPU time, Total D2H DMA time
  - Exact Hardware Overlapped DMA time (ms & % of D2H)
  - Exposed non-overlapped D2H time (ms) & Stream IDs used
"""

from __future__ import annotations

import argparse
import sqlite3


def merge_intervals(ivs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not ivs:
        return []
    ivs = sorted(ivs)
    out = [ivs[0]]
    for s, e in ivs[1:]:
        ps, pe = out[-1]
        if s <= pe:
            if e > pe:
                out[-1] = (ps, e)
        else:
            out.append((s, e))
    return out


def total_len(ivs: list[tuple[int, int]]) -> int:
    return sum(e - s for s, e in ivs)


def intersect_len(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> int:
    i = j = 0
    acc = 0
    while i < len(a) and j < len(b):
        s = max(a[i][0], b[j][0])
        e = min(a[i][1], b[j][1])
        if e > s:
            acc += e - s
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return acc


def analyze_overlap(sqlite_path: str) -> str:
    conn = sqlite3.connect(sqlite_path)
    cur = conn.cursor()

    # Find prefill NVTX range
    nvtx = cur.execute(
        """
        SELECT start, end, COALESCE(text, (SELECT value FROM StringIds WHERE id = NVTX_EVENTS.textId))
        FROM NVTX_EVENTS
        WHERE end IS NOT NULL AND end > start
        ORDER BY start
        """
    ).fetchall()
    pf = [r for r in nvtx if r[2] and r[2].endswith(":prefill")]
    assert pf, f"No *:prefill NVTX range found in {sqlite_path}"
    ps, pe, pname = pf[0]

    # Collect GPU compute kernel intervals inside [ps, pe]
    k_rows = cur.execute(
        """
        SELECT start, end, streamId
        FROM CUPTI_ACTIVITY_KIND_KERNEL
        WHERE end > ? AND start < ?
        ORDER BY start
        """,
        (ps, pe),
    ).fetchall()
    k_streams = sorted({r[2] for r in k_rows})
    k_ivs = merge_intervals([(max(r[0], ps), min(r[1], pe)) for r in k_rows])

    # Collect D2H memcpy intervals (copyKind == 2 is Device-to-Host in CUPTI; bytes >= 100 KB filters out tiny sampler .tolist())
    m_rows = cur.execute(
        """
        SELECT start, end, bytes, streamId, copyKind
        FROM CUPTI_ACTIVITY_KIND_MEMCPY
        WHERE copyKind = 2 AND bytes >= 100000 AND end > ? AND start < ?
        ORDER BY start
        """,
        (ps, pe + 500_000_000),  # include any tail D2H slightly past prefill nvtx pop
    ).fetchall()
    m_streams = sorted({r[3] for r in m_rows})
    m_total_bytes = sum(r[2] for r in m_rows)
    m_raw_ivs = [(r[0], r[1]) for r in m_rows]
    m_ivs = merge_intervals(m_raw_ivs)

    # Also compute overlap strictly inside [ps, pe] and tail after last compute kernel
    last_k_end = k_ivs[-1][1] if k_ivs else ps
    k_busy_ns = total_len(k_ivs)
    m_busy_ns = total_len(m_ivs)
    ovlp_ns = intersect_len(k_ivs, m_ivs)
    ovlp_pct = (ovlp_ns / m_busy_ns * 100.0) if m_busy_ns > 0 else 0.0
    tail_after_compute_ns = sum(max(0, e - max(s, last_k_end)) for s, e in m_ivs)
    wall_ms = (pe - ps) / 1e6
    eff_bw = (m_total_bytes / 1e9) / (m_busy_ns / 1e9) if m_busy_ns > 0 else 0.0

    # Also measure total gap/bubble in compute_stream during prefill
    compute_span_ms = (k_ivs[-1][1] - k_ivs[0][0]) / 1e6 if k_ivs else 0.0
    compute_bubble_ms = max(0.0, compute_span_ms - k_busy_ns / 1e6)

    conn.close()
    lines = [
        f"=== M1 Compute-DMA Overlap Analysis: {pname} ({sqlite_path}) ===",
        f"  Prefill Wall Time          : {wall_ms:7.2f} ms",
        f"  Compute Kernels Active     : {k_busy_ns/1e6:7.2f} ms (streams={k_streams}, internal gap={compute_bubble_ms:.2f} ms)",
        f"  KV D2H Memcpy Active       : {m_busy_ns/1e6:7.2f} ms ({len(m_rows)} ops, {m_total_bytes/1024**2:.1f} MiB, {eff_bw:.2f} GB/s, streams={m_streams})",
        f"  Hardware Overlapped D2H    : {ovlp_ns/1e6:7.2f} ms ({ovlp_pct:5.1f}% of D2H runs IN PARALLEL with Compute!)",
        f"  Exposed Tail D2H (>Compute): {tail_after_compute_ns/1e6:7.2f} ms",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sqlite_paths", nargs="+")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()
    reports = [analyze_overlap(p) for p in args.sqlite_paths]
    text = "\n\n".join(reports)
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
