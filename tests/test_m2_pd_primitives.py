"""
M2 Step 1 Cross-Process 2-GPU (1P1D) Bitwise Verification Test on Qwen3-14B.

Tests real multi-GPU cross-process disaggregation:
  - Process P (GPU 0, pd_role="prefill") -> /dev/shm Pinned Pool -> Process D (GPU 1, pd_role="decode")
  - Compares generated token_ids against Single-GPU Colocated Qwen3-14B reference across 3 boundary cases:
      1. Non-block-aligned prompt (L_in = 300 tokens -> tests partial tail block export!)
      2. Exact block-aligned prompt (L_in = 512 tokens -> tests L_in % 256 == 0 boundary & may_append!)
      3. Long multi-block prompt (L_in = 2048 tokens -> 8 blocks = 320 MiB cross-GPU transfer!)
  - Verifies 100% bitwise-identical 32/32 generated tokens, immediate P-HBM release,
    SlotFreeAck slot recycling, and zero /dev/shm leaks on teardown.
"""

import multiprocessing as mp
import os
import time

import torch

from nanovllm.sampling_params import SamplingParams

DEFAULT_MODEL = os.path.expanduser("~/huggingface/Qwen3-14B")


def build_test_prompts(model_path: str) -> list[tuple[str, list[int]]]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    base_text = (
        "Disaggregated prefill and decode inference separates compute-bound prompt processing "
        "from memory-bandwidth-bound token generation across independent GPU pools connected by PCIe DMA. "
    ) * 160
    base_ids = tok.encode(base_text)
    q1 = tok.encode(" Summarize the main benefit of PD disaggregation in one sentence:")
    q2 = tok.encode(" Explain why zero-copy shared memory matters without NVLink:")
    q3 = tok.encode(" List two advantages of asynchronous H2D KV transfer:")

    p_300 = base_ids[: 300 - len(q1)] + q1
    p_512 = base_ids[: 512 - len(q2)] + q2
    p_2048 = base_ids[: 2048 - len(q3)] + q3
    assert len(p_300) == 300 and len(p_512) == 512 and len(p_2048) == 2048
    return [("len300_partial_tail", p_300), ("len512_exact_aligned", p_512), ("len2048_8blocks", p_2048)]


def run_colocated_reference(model_path: str, prompts: list[tuple[str, list[int]]], out_q):
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    from nanovllm import LLM

    llm = LLM(model_path, tensor_parallel_size=1, enforce_eager=False, max_model_len=4096, gpu_memory_utilization=0.75, dist_port=2410)
    sp = SamplingParams(temperature=1e-5, max_tokens=32, ignore_eos=True)
    refs = {}
    for name, pids in prompts:
        torch.manual_seed(0)
        res = llm.generate([pids], sp, use_tqdm=False)[0]
        refs[name] = res
    llm.exit()
    out_q.put(refs)


def p_worker_proc(model_path: str, prompts: list[tuple[str, list[int]]], ready_q, meta_q, ack_q, done_ev):
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    from nanovllm import LLM
    from nanovllm.engine.pd_transfer import PDTransferSlotAllocator

    shm_name = f"nanovllm_m2_step1_p0_{os.getpid()}"
    llm = LLM(
        model_path,
        tensor_parallel_size=1,
        enforce_eager=False,
        max_model_len=4096,
        gpu_memory_utilization=0.75,
        pd_role="prefill",
        pd_shm_name=shm_name,
        pd_transfer_gb=4.0,
        dist_port=2411,
    )
    num_slots = llm.config.pd_num_transfer_blocks
    allocator = PDTransferSlotAllocator(num_slots)
    hbm_free_init = len(llm.scheduler.block_manager.free_block_ids)
    ready_q.put((shm_name, num_slots))

    sp = SamplingParams(temperature=1e-5, max_tokens=32, ignore_eos=True)
    for req_id, (name, pids) in enumerate(prompts):
        torch.manual_seed(0)
        exported = llm.prefill_and_export_batch(
            [(req_id, pids, sp, time.perf_counter(), name)],
            p_worker_id=0,
            slot_allocator=allocator,
        )
        # Verify P-Worker immediately freed ALL HBM blocks!
        assert len(llm.scheduler.block_manager.free_block_ids) == hbm_free_init, "P-Worker leaked HBM blocks!"
        meta, finished_on_p = exported[0]
        assert not finished_on_p
        meta_q.put(meta)

        # Wait for D-Worker's SlotFreeAck and recycle slots
        ack = ack_q.get(timeout=60)
        allocator.free(ack.shm_slot_ids)
        assert allocator.in_flight == 0 and allocator.num_free == num_slots

    meta_q.put(None)  # sentinel
    done_ev.wait(timeout=60)
    llm.exit()


def d_worker_proc(model_path: str, shm_name: str, num_slots: int, meta_q, ack_q, result_q, done_ev):
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    from nanovllm import LLM
    from nanovllm.engine.pd_transfer import SlotFreeAck

    llm = LLM(
        model_path,
        tensor_parallel_size=1,
        enforce_eager=False,
        max_model_len=4096,
        gpu_memory_utilization=0.75,
        pd_role="decode",
        pd_remote_shms={0: (shm_name, num_slots)},
        dist_port=2412,
    )
    hbm_free_init = len(llm.scheduler.block_manager.free_block_ids)
    outputs = {}

    while True:
        meta = meta_q.get(timeout=120)
        if meta is None:
            break
        pending = llm.start_decode_ingest(meta)
        assert pending is not None, "D-Worker failed to allocate HBM for ingest!"
        seq = llm.promote_ready_ingest(pending, block_wait=True)
        assert seq is not None
        # Immediately ACK P-Worker so /dev/shm slots are recycled
        ack_q.put(SlotFreeAck(p_worker_id=meta.p_worker_id, shm_slot_ids=meta.shm_slot_ids))

        # Align D-Worker CUDA RNG state with Colocated Reference right after step-0 Prefill sampling
        vocab_size = llm.config.hf_config.vocab_size
        torch.manual_seed(0)
        torch.empty((1, vocab_size), dtype=torch.float32, device="cuda").exponential_(1)

        # Run pure Decode steps
        decode_steps = 0
        while not llm.is_finished():
            out, ntok = llm.step()
            assert ntok < 0, f"D-Worker must NEVER run Prefill, got ntok={ntok}!"
            decode_steps += 1
            for _, comp_ids in out:
                outputs[meta.tag] = {
                    "token_ids": comp_ids,
                    "text": llm.tokenizer.decode(comp_ids),
                    "decode_steps": decode_steps,
                }
        assert len(llm.scheduler.block_manager.free_block_ids) == hbm_free_init, "D-Worker leaked HBM blocks!"

    llm.exit()
    result_q.put(outputs)
    done_ev.set()


def main():
    mp.set_start_method("spawn", force=True)
    prompts = build_test_prompts(DEFAULT_MODEL)

    print("=== [1/2] Running Single-GPU Colocated Reference (GPU 0) ===")
    ref_q = mp.Queue()
    p_ref = mp.Process(target=run_colocated_reference, args=(DEFAULT_MODEL, prompts, ref_q))
    p_ref.start()
    refs = ref_q.get(timeout=120)
    p_ref.join()
    assert p_ref.exitcode == 0

    print("\n=== [2/2] Running Cross-Process 1P1D Disaggregated (GPU 0 Prefill -> /dev/shm -> GPU 1 Decode) ===")
    ready_q = mp.Queue()
    meta_q = mp.Queue()
    ack_q = mp.Queue()
    result_q = mp.Queue()
    done_ev = mp.Event()

    p_proc = mp.Process(target=p_worker_proc, args=(DEFAULT_MODEL, prompts, ready_q, meta_q, ack_q, done_ev))
    p_proc.start()
    shm_name, num_slots = ready_q.get(timeout=120)
    print(f"  P-Worker (GPU 0) ready: shm={shm_name} ({num_slots} slots)")

    d_proc = mp.Process(target=d_worker_proc, args=(DEFAULT_MODEL, shm_name, num_slots, meta_q, ack_q, result_q, done_ev))
    d_proc.start()

    disagg = result_q.get(timeout=180)
    d_proc.join()
    p_proc.join()
    assert p_proc.exitcode == 0 and d_proc.exitcode == 0

    print("\n=== Comparing Single-GPU Reference vs 1P1D Cross-Process Disaggregated ===")
    for name, _ in prompts:
        r_toks = refs[name]["token_ids"]
        d_toks = disagg[name]["token_ids"]
        print(f"  [{name:<20}] Ref   : {refs[name]['text']!r}")
        print(f"  [{name:<20}] 1P1D  : {disagg[name]['text']!r} (D steps={disagg[name]['decode_steps']})")
        assert r_toks == d_toks, f"MISMATCH on {name}!\nRef : {r_toks}\n1P1D: {d_toks}"
        print(f"  [{name:<20}] [PASS] 32/32 tokens 100% BITWISE IDENTICAL!")

    assert not os.path.exists(f"/dev/shm/{shm_name}"), f"/dev/shm leak: {shm_name} still exists!"
    print("\nALL M2 STEP 1 CROSS-GPU 1P1D TESTS PASSED! ZERO /dev/shm LEAKS!")


if __name__ == "__main__":
    main()
