"""
M2 Step 2 4-GPU Integration Test for DisaggregatedPDEngine (1P3D and 2P2D on 4x A800 PCIe).

Verifies:
  1. 1P3D (GPU 0 Prefill -> GPUs 1,2,3 Decode): 48 concurrent requests (in=512, out=128)
     complete cleanly, load balances across all 3 D-Workers, zero /dev/shm leaks.
  2. 2P2D (GPUs 0,1 Prefill -> GPUs 2,3 Decode): 64 concurrent requests (in=512, out=128)
     complete cleanly, load balances across both P-Workers and both D-Workers, zero /dev/shm leaks.
"""

import os
import random
from collections import Counter

from nanovllm.engine.pd_engine import DisaggregatedPDEngine, summarize_pd_results
from nanovllm.sampling_params import SamplingParams

DEFAULT_MODEL = os.path.expanduser("~/huggingface/Qwen3-14B")


def make_prompt(rng: random.Random, length: int) -> list[int]:
    return [rng.randint(100, 50000) for _ in range(length)]


def run_config_test(label: str, prefill_gpus: list[int], decode_gpus: list[int], num_reqs: int):
    print(f"\n=== [M2 Step 2 Integration Test: {label}] P={prefill_gpus}, D={decode_gpus}, reqs={num_reqs} ===")
    rng = random.Random(42)
    sp = SamplingParams(temperature=0.6, max_tokens=128, ignore_eos=True)
    reqs = [(0.0, make_prompt(rng, 512), sp, f"{label}_{i}") for i in range(num_reqs)]

    shm_names = []
    with DisaggregatedPDEngine(
        DEFAULT_MODEL,
        prefill_gpus=prefill_gpus,
        decode_gpus=decode_gpus,
        max_model_len=4096,
        max_prefill_batched_tokens=8192,
        gpu_memory_utilization=0.80,
        transfer_gb_per_p=8.0,
    ) as engine:
        shm_names = list(engine.shm_names)
        print(f"  Engine ready in {engine.init_time_s:.2f}s | D HBM blocks={engine.d_hbm_blocks}")
        results, wall_s = engine.run_workload(reqs)

    assert len(results) == num_reqs, f"Expected {num_reqs} results, got {len(results)}"
    for r in results:
        assert len(r.completion_token_ids) == 128, f"Expected 128 tokens, got {len(r.completion_token_ids)}"

    p_dist = Counter(r.p_worker_id for r in results)
    d_dist = Counter(r.d_worker_id for r in results)
    summary = summarize_pd_results(results, wall_s)
    print(f"  P distribution: {dict(p_dist)} | D distribution: {dict(d_dist)}")
    print(
        f"  Throughput={summary['gen_throughput_tok_s']:7.1f} tok/s | Wall={summary['wall_time_s']:.2f}s | "
        f"TTFT P50={summary['ttft_p50_ms']:6.1f}ms | Handoff P50={summary['handoff_p50_ms']:5.1f}ms | "
        f"Steady ITL P50={summary['steady_itl_p50_ms']:5.2f}ms P99={summary['steady_itl_p99_ms']:5.2f}ms"
    )
    assert len(p_dist) == len(prefill_gpus), f"Not all P-Workers used: {p_dist}"
    assert len(d_dist) == len(decode_gpus), f"Not all D-Workers used: {d_dist}"

    # Verify clean /dev/shm teardown
    for sname in shm_names:
        assert not os.path.exists(f"/dev/shm/{sname}"), f"/dev/shm leak: {sname} still exists!"
    print(f"  [PASS] {label} completed with balanced P/D routing & zero /dev/shm leaks!")


def main():
    run_config_test("1P3D", prefill_gpus=[0], decode_gpus=[1, 2, 3], num_reqs=48)
    run_config_test("2P2D", prefill_gpus=[0, 1], decode_gpus=[2, 3], num_reqs=64)
    print("\nALL M2 STEP 2 4-GPU INTEGRATION TESTS PASSED!")


if __name__ == "__main__":
    main()
