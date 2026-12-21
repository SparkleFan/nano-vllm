"""
M2 Configurable Multiprocess xPyD Disaggregated Prefill-Decode Engine for nano-vllm.

Architecture (designed for multi-GPU PCIe servers without NVLink, e.g. 4x A800 PCIe):
  - P independent Prefill Worker processes (each TP=1 on a dedicated GPU):
      * Owns 1 POSIX /dev/shm pinned transfer pool (cudaHostRegister, Block-First layout).
      * Dynamically batches waiting prompts, runs Prefill + 100%-overlapped Layer-wise Async D2H.
      * Syncs d2h_event for cross-process DRAM visibility, immediately frees P-GPU HBM,
        and sends tiny PDKVMeta (~1 KB) directly to the target D-Worker via mp.Queue.
      * Applies natural backpressure if outgoing /dev/shm slots are temporarily full until
        SlotFreeAck arrives from D-Workers.
  - D independent Decode Worker processes (each TP=1 on a dedicated GPU):
      * Zero-copy attaches (create=False, cudaHostRegister) to all P-Workers' /dev/shm pools.
      * Uses worst-case KV headroom admission control -> mathematically guarantees 0 preemptions
        and 0 fallback Prefills on D-GPUs.
      * Pulls incoming KV blocks via dedicated `copy_stream` H2D DMA in the background while
        `compute_stream` continuously replays pure Decode CUDA Graphs (no Head-of-Line stalls!).
      * Sends SlotFreeAck back to P-Worker as soon as H2D finishes, promotes Sequence straight
        into `scheduler.running`, and records exact per-token ITL timestamps.
  - PDCoordinator:
      * Supports arbitrary xPyD topology (`prefill_gpus`, `decode_gpus`, e.g. 1P1D/1P3D/2P2D/3P1D).
      * Routes to P (least pending prompt tokens) and D (least active requests).
      * Supports both immediate batch submissions and timed arrival streams (e.g. PD interference).
"""

from __future__ import annotations

import multiprocessing as mp
import os
import queue
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from nanovllm.engine.pd_transfer import PDKVMeta, PDTransferSlotAllocator, PendingIngest, SlotFreeAck
from nanovllm.sampling_params import SamplingParams


@dataclass(slots=True)
class PDSubmitItem:
    req_id: int
    prompt_token_ids: list[int]
    sampling_params: SamplingParams
    arrival_t: float
    target_d_id: int
    tag: str = ""


@dataclass(slots=True)
class PDRequestResult:
    req_id: int
    tag: str
    prompt_len: int
    completion_token_ids: list[int]
    arrival_t: float
    first_token_t: float
    finish_t: float
    itls_ms: list[float]
    p_worker_id: int
    d_worker_id: int
    handoff_ms: float = 0.0   # Time from P first_token_t to D H2D promotion (includes IPC + H2D)


@dataclass(slots=True)
class _ActiveDecodeTrace:
    req_id: int
    tag: str
    p_worker_id: int
    prompt_len: int
    arrival_t: float
    first_token_t: float
    last_token_t: float
    handoff_ms: float
    max_total_blocks: int
    generated_tokens: int = 1
    itls_ms: list[float] = field(default_factory=list)


def summarize_pd_results(results: list[PDRequestResult], wall_time_s: float) -> dict:
    def pct(vals: list[float], p: float) -> float:
        return float(np.percentile(vals, p)) if vals else 0.0

    ttfts = [(r.first_token_t - r.arrival_t) * 1e3 for r in results]
    all_itls = [x for r in results for x in r.itls_ms]
    # Steady ITLs exclude token #2's first-decode handoff gap so both total & steady decode ITL are visible
    steady_itls = [x for r in results for x in r.itls_ms[1:]]
    handoffs = [r.handoff_ms for r in results if len(r.completion_token_ids) > 1]
    tpots = [
        ((r.finish_t - r.first_token_t) * 1e3) / max(1, len(r.completion_token_ids) - 1)
        for r in results
        if len(r.completion_token_ids) > 1
    ]
    total_prompt = sum(r.prompt_len for r in results)
    total_gen = sum(len(r.completion_token_ids) for r in results)
    return {
        "num_reqs": len(results),
        "total_prompt_tokens": total_prompt,
        "total_gen_tokens": total_gen,
        "wall_time_s": round(wall_time_s, 3),
        "gen_throughput_tok_s": round(total_gen / max(wall_time_s, 1e-6), 2),
        "ttft_p50_ms": round(pct(ttfts, 50), 2),
        "ttft_p95_ms": round(pct(ttfts, 95), 2),
        "ttft_p99_ms": round(pct(ttfts, 99), 2),
        "ttft_max_ms": round(max(ttfts), 2) if ttfts else 0.0,
        "itl_p50_ms": round(pct(all_itls, 50), 2),
        "itl_p95_ms": round(pct(all_itls, 95), 2),
        "itl_p99_ms": round(pct(all_itls, 99), 2),
        "itl_max_ms": round(max(all_itls), 2) if all_itls else 0.0,
        "steady_itl_p50_ms": round(pct(steady_itls, 50), 2),
        "steady_itl_p99_ms": round(pct(steady_itls, 99), 2),
        "steady_itl_max_ms": round(max(steady_itls), 2) if steady_itls else 0.0,
        "handoff_p50_ms": round(pct(handoffs, 50), 2),
        "handoff_p99_ms": round(pct(handoffs, 99), 2),
        "tpot_mean_ms": round(float(np.mean(tpots)), 2) if tpots else 0.0,
    }


def _prefill_worker_main(
    p_id: int,
    gpu_id: int,
    model_path: str,
    shm_name: str,
    transfer_gb: float,
    max_model_len: int,
    max_num_batched_tokens: int,
    gpu_memory_utilization: float,
    dist_port: int,
    ready_q: mp.Queue,
    req_q: mp.Queue,
    d_meta_qs: list[mp.Queue],
    ack_q: mp.Queue,
    result_q: mp.Queue,
    p_done_q: mp.Queue,
    d_closed_ev,
):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    import torch
    from nanovllm import LLM

    llm = LLM(
        model_path,
        tensor_parallel_size=1,
        enforce_eager=False,
        max_model_len=max_model_len,
        max_num_batched_tokens=max_num_batched_tokens,
        gpu_memory_utilization=gpu_memory_utilization,
        pd_role="prefill",
        pd_shm_name=shm_name,
        pd_transfer_gb=transfer_gb,
        dist_port=dist_port,
    )
    num_slots = llm.config.pd_num_transfer_blocks
    block_size = llm.scheduler.block_size
    bm = llm.scheduler.block_manager
    allocator = PDTransferSlotAllocator(num_slots)

    # Warm up common prefill shapes + Sampler dynamic shapes so @torch.compile / FlashAttn are hot
    vocab_size = llm.config.hf_config.vocab_size
    with torch.inference_mode():
        for w_bs in (1, 16):
            _ = llm.model_runner.sampler(
                torch.zeros((w_bs, vocab_size), device="cuda", dtype=torch.bfloat16),
                torch.full((w_bs,), 0.6, device="cuda", dtype=torch.float32),
            )
    for warm_len in (256, 512, 2048):
        if warm_len <= max_model_len:
            warm_item = (
                -1,
                [100 + (i % 1000) for i in range(warm_len)],
                SamplingParams(temperature=0.6, max_tokens=1, ignore_eos=True),
                time.perf_counter(),
                "warmup",
            )
            llm.prefill_and_export_batch([warm_item], p_worker_id=p_id, slot_allocator=allocator)
    torch.cuda.synchronize()
    ready_q.put(("p", p_id, shm_name, num_slots))

    waiting: deque[PDSubmitItem] = deque()
    shutting_down = False
    prefill_steps = 0

    def drain_acks(block_timeout: float = 0.0):
        if block_timeout > 0.0:
            try:
                ack: SlotFreeAck = ack_q.get(timeout=block_timeout)
                allocator.free(ack.shm_slot_ids)
            except queue.Empty:
                return
        while True:
            try:
                ack = ack_q.get_nowait()
                allocator.free(ack.shm_slot_ids)
            except queue.Empty:
                break

    while True:
        drain_acks()

        # Pull newly arrived requests
        if not waiting and not shutting_down:
            try:
                item = req_q.get(timeout=0.01)
                if item is None:
                    shutting_down = True
                else:
                    waiting.append(item)
            except queue.Empty:
                continue

        while not shutting_down and len(waiting) < 128:
            try:
                item = req_q.get_nowait()
                if item is None:
                    shutting_down = True
                    break
                waiting.append(item)
            except queue.Empty:
                break

        if not waiting:
            if shutting_down:
                break
            continue

        # Dynamically form a Prefill batch obeying token, HBM, and /dev/shm transfer slot budgets
        batch_items: list[PDSubmitItem] = []
        batched_tokens = 0
        batched_hbm_blocks = 0
        batched_shm_slots = 0
        max_hbm_free = len(bm.free_block_ids)

        while waiting:
            cand = waiting[0]
            plen = len(cand.prompt_token_ids)
            nblks = (plen + block_size - 1) // block_size
            need_shm = nblks if cand.sampling_params.max_tokens > 1 else 0

            if batch_items and (batched_tokens + plen > max_num_batched_tokens):
                break
            if batched_hbm_blocks + nblks > max_hbm_free:
                break
            if batched_shm_slots + need_shm > allocator.num_free:
                break

            waiting.popleft()
            batch_items.append(cand)
            batched_tokens += plen
            batched_hbm_blocks += nblks
            batched_shm_slots += need_shm

        if not batch_items:
            # Natural backpressure: wait briefly for D-Workers to return SlotFreeAck
            drain_acks(block_timeout=0.005)
            continue

        engine_inputs = [
            (it.req_id, it.prompt_token_ids, it.sampling_params, it.arrival_t, it.tag)
            for it in batch_items
        ]
        exported = llm.prefill_and_export_batch(engine_inputs, p_worker_id=p_id, slot_allocator=allocator)
        prefill_steps += 1

        # Notify coordinator that these prompt tokens have completed prefill
        p_done_q.put((p_id, batched_tokens))

        for it, (meta, finished_on_p) in zip(batch_items, exported):
            if finished_on_p:
                result_q.put(
                    PDRequestResult(
                        req_id=meta.req_id,
                        tag=meta.tag,
                        prompt_len=len(meta.prompt_token_ids),
                        completion_token_ids=[meta.first_token_id],
                        arrival_t=meta.arrival_t,
                        first_token_t=meta.first_token_t,
                        finish_t=meta.first_token_t,
                        itls_ms=[],
                        p_worker_id=p_id,
                        d_worker_id=-1,
                        handoff_ms=0.0,
                    )
                )
            else:
                d_meta_qs[it.target_d_id].put(meta)

    # Wait for all D-Workers to finish reading & detach /dev/shm BEFORE unlinking
    t_wait = time.perf_counter()
    while allocator.in_flight > 0 and (time.perf_counter() - t_wait) < 30.0:
        drain_acks(block_timeout=0.02)
    d_closed_ev.wait(timeout=60.0)
    llm.exit()


def _decode_worker_main(
    d_id: int,
    gpu_id: int,
    model_path: str,
    remote_shms: dict[int, tuple[str, int]],
    max_model_len: int,
    max_num_seqs: int,
    gpu_memory_utilization: float,
    dist_port: int,
    ready_q: mp.Queue,
    meta_q: mp.Queue,
    p_ack_qs: list[mp.Queue],
    result_q: mp.Queue,
):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    import torch
    from nanovllm import LLM

    llm = LLM(
        model_path,
        tensor_parallel_size=1,
        enforce_eager=False,
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        gpu_memory_utilization=gpu_memory_utilization,
        pd_role="decode",
        pd_remote_shms=remote_shms,
        dist_port=dist_port,
    )
    block_size = llm.scheduler.block_size
    bm = llm.scheduler.block_manager

    # Warm up @torch.compile Sampler dynamic shapes (CUDA Graphs for model bs=1..max_num_seqs are already captured)
    vocab_size = llm.config.hf_config.vocab_size
    with torch.inference_mode():
        for w_bs in (1, 16):
            _ = llm.model_runner.sampler(
                torch.zeros((w_bs, vocab_size), device="cuda", dtype=torch.bfloat16),
                torch.full((w_bs,), 0.6, device="cuda", dtype=torch.float32),
            )
    torch.cuda.synchronize()
    ready_q.put(("d", d_id, len(bm.blocks)))

    waiting_metas: deque[PDKVMeta] = deque()
    in_flight_ingests: deque[PendingIngest] = deque()
    active_seqs: dict[int, object] = {}        # seq_id -> Sequence
    active_traces: dict[int, _ActiveDecodeTrace] = {}  # seq_id -> _ActiveDecodeTrace
    shutting_down = False
    decode_steps = 0

    def reserved_future_blocks() -> int:
        """Worst-case additional blocks still needed by currently running + in-flight Decode seqs."""
        extra = 0
        for sid, seq in active_seqs.items():
            tr = active_traces[sid]
            extra += max(0, tr.max_total_blocks - len(seq.block_table))
        for pend in in_flight_ingests:
            max_len = len(pend.meta.prompt_token_ids) + pend.meta.sampling_params.max_tokens
            max_blks = (max_len + block_size - 1) // block_size
            extra += max(0, max_blks - len(pend.hbm_block_ids))
        return extra

    while True:
        # 1. Pull incoming KVMeta from P-Workers
        is_idle = (not llm.scheduler.running) and (not in_flight_ingests) and (not waiting_metas)
        if is_idle and not shutting_down:
            try:
                m = meta_q.get(timeout=0.005)
                if m is None:
                    shutting_down = True
                else:
                    waiting_metas.append(m)
            except queue.Empty:
                continue

        while not shutting_down:
            try:
                m = meta_q.get_nowait()
                if m is None:
                    shutting_down = True
                    break
                waiting_metas.append(m)
            except queue.Empty:
                break

        if shutting_down and (not llm.scheduler.running) and (not in_flight_ingests) and (not waiting_metas):
            break

        # 2. Kick off non-blocking background H2D on copy_stream (respecting worst-case KV headroom -> 0 preemptions!)
        if waiting_metas:
            future_res = reserved_future_blocks()
            while waiting_metas and (len(llm.scheduler.running) + len(in_flight_ingests) < max_num_seqs):
                cand = waiting_metas[0]
                max_len = len(cand.prompt_token_ids) + cand.sampling_params.max_tokens
                max_blks = (max_len + block_size - 1) // block_size
                if len(bm.free_block_ids) < future_res + max_blks:
                    break  # Backpressure: wait for active Decode seqs to finish & free HBM
                # When Decode is actively running, pace H2D inside ModelRunner.run() AFTER graph.replay()
                # so compute_stream's tiny prepare_decode() metadata H2Ds never suffer Copy Engine HoL blocking!
                pending = llm.start_decode_ingest(cand, paced=bool(llm.scheduler.running))
                if pending is None:
                    break
                waiting_metas.popleft()
                in_flight_ingests.append(pending)
                future_res += max(0, max_blks - len(pending.hbm_block_ids))

        # 3. Promote completed H2D ingests into scheduler.running (zero stall when active Decode exists!)
        if in_flight_ingests:
            has_running = bool(llm.scheduler.running)
            still_pending: deque[PendingIngest] = deque()
            promoted_any = False
            while in_flight_ingests:
                pend = in_flight_ingests.popleft()
                # If nothing is running yet and we haven't promoted anything, block-wait on the first ingest
                block_wait = (not has_running) and (not promoted_any)
                seq = llm.promote_ready_ingest(pend, block_wait=block_wait)
                if seq is None:
                    still_pending.append(pend)
                else:
                    promoted_any = True
                    now_ready = time.perf_counter()
                    # Immediately return /dev/shm slots to owning P-Worker!
                    p_ack_qs[pend.meta.p_worker_id].put(
                        SlotFreeAck(p_worker_id=pend.meta.p_worker_id, shm_slot_ids=pend.meta.shm_slot_ids)
                    )
                    max_len = len(pend.meta.prompt_token_ids) + pend.meta.sampling_params.max_tokens
                    max_blks = (max_len + block_size - 1) // block_size
                    active_seqs[seq.seq_id] = seq
                    active_traces[seq.seq_id] = _ActiveDecodeTrace(
                        req_id=pend.meta.req_id,
                        tag=pend.meta.tag,
                        p_worker_id=pend.meta.p_worker_id,
                        prompt_len=len(pend.meta.prompt_token_ids),
                        arrival_t=pend.meta.arrival_t,
                        first_token_t=pend.meta.first_token_t,
                        last_token_t=pend.meta.first_token_t,
                        handoff_ms=(now_ready - pend.meta.first_token_t) * 1e3,
                        max_total_blocks=max_blks,
                        generated_tokens=1,
                    )
            in_flight_ingests = still_pending

        # 4. Run 1 Pure Decode step (CUDA Graph, NEVER runs Prefill!)
        if llm.scheduler.running:
            _, ntok = llm.step()
            now = time.perf_counter()
            assert ntok < 0, f"D-Worker {d_id} must NEVER run Prefill (got ntok={ntok})!"
            decode_steps += 1

            for sid in list(active_seqs.keys()):
                seq = active_seqs[sid]
                tr = active_traces[sid]
                cur_gen = seq.num_completion_tokens
                if cur_gen > tr.generated_tokens:
                    tr.itls_ms.append((now - tr.last_token_t) * 1e3)
                    tr.last_token_t = now
                    tr.generated_tokens = cur_gen
                if seq.is_finished:
                    result_q.put(
                        PDRequestResult(
                            req_id=tr.req_id,
                            tag=tr.tag,
                            prompt_len=tr.prompt_len,
                            completion_token_ids=list(seq.completion_token_ids),
                            arrival_t=tr.arrival_t,
                            first_token_t=tr.first_token_t,
                            finish_t=now,
                            itls_ms=tr.itls_ms,
                            p_worker_id=tr.p_worker_id,
                            d_worker_id=d_id,
                            handoff_ms=round(tr.handoff_ms, 2),
                        )
                    )
                    del active_seqs[sid]
                    del active_traces[sid]

    llm.exit()


class DisaggregatedPDEngine:
    """
    Configurable xPyD Multiprocess Inference Coordinator.

    Example:
        with DisaggregatedPDEngine(model_path, prefill_gpus=[0], decode_gpus=[1, 2, 3]) as pd:
            results, wall_s = pd.run_workload([(0.0, prompt_ids, sp, "req0"), ...])
    """

    def __init__(
        self,
        model_path: str,
        prefill_gpus: list[int],
        decode_gpus: list[int],
        max_model_len: int = 4096,
        max_prefill_batched_tokens: int = 8192,
        max_decode_seqs: int = 256,
        gpu_memory_utilization: float = 0.85,
        transfer_gb_per_p: float = 12.0,
        base_dist_port: int = 2450,
    ):
        assert prefill_gpus and decode_gpus
        assert set(prefill_gpus).isdisjoint(set(decode_gpus)), "Prefill and Decode GPUs must be disjoint!"
        self.model_path = model_path
        self.prefill_gpus = list(prefill_gpus)
        self.decode_gpus = list(decode_gpus)
        self.num_p = len(prefill_gpus)
        self.num_d = len(decode_gpus)
        self._closed = False

        ctx = mp.get_context("spawn")
        self.ready_q = ctx.Queue()
        self.p_req_qs = [ctx.Queue() for _ in range(self.num_p)]
        self.d_meta_qs = [ctx.Queue() for _ in range(self.num_d)]
        self.p_ack_qs = [ctx.Queue() for _ in range(self.num_p)]
        self.result_q = ctx.Queue()
        self.p_done_q = ctx.Queue()
        self.d_closed_ev = ctx.Event()

        session_tag = f"{os.getpid()}_{time.time_ns() % 1_000_000}"
        self.shm_names: list[str] = []
        self.p_procs: list[mp.Process] = []
        self.d_procs: list[mp.Process] = []

        t_init = time.perf_counter()
        # 1. Spawn all P-Workers first so they create their /dev/shm pinned pools
        for p_id, gpu_id in enumerate(self.prefill_gpus):
            shm_name = f"nanovllm_pd_{session_tag}_p{p_id}"
            self.shm_names.append(shm_name)
            proc = ctx.Process(
                target=_prefill_worker_main,
                args=(
                    p_id,
                    gpu_id,
                    model_path,
                    shm_name,
                    transfer_gb_per_p,
                    max_model_len,
                    max_prefill_batched_tokens,
                    gpu_memory_utilization,
                    base_dist_port + gpu_id,
                    self.ready_q,
                    self.p_req_qs[p_id],
                    self.d_meta_qs,
                    self.p_ack_qs[p_id],
                    self.result_q,
                    self.p_done_q,
                    self.d_closed_ev,
                ),
            )
            proc.start()
            self.p_procs.append(proc)

        remote_shms: dict[int, tuple[str, int]] = {}
        for _ in range(self.num_p):
            kind, p_id, sname, nslots = self.ready_q.get(timeout=180)
            assert kind == "p"
            remote_shms[p_id] = (sname, nslots)

        # 2. Spawn all D-Workers (zero-copy attach to all P-Workers' /dev/shm pools)
        for d_id, gpu_id in enumerate(self.decode_gpus):
            proc = ctx.Process(
                target=_decode_worker_main,
                args=(
                    d_id,
                    gpu_id,
                    model_path,
                    remote_shms,
                    max_model_len,
                    max_decode_seqs,
                    gpu_memory_utilization,
                    base_dist_port + gpu_id,
                    self.ready_q,
                    self.d_meta_qs[d_id],
                    self.p_ack_qs,
                    self.result_q,
                ),
            )
            proc.start()
            self.d_procs.append(proc)

        self.d_hbm_blocks: dict[int, int] = {}
        for _ in range(self.num_d):
            kind, d_id, nblks = self.ready_q.get(timeout=180)
            assert kind == "d"
            self.d_hbm_blocks[d_id] = nblks

        self.init_time_s = time.perf_counter() - t_init
        self._req_counter = 0

    def run_workload(
        self,
        scheduled_requests: list[tuple[float, list[int], SamplingParams, str]],
    ) -> tuple[list[PDRequestResult], float]:
        """
        Execute a workload of (delay_s, prompt_token_ids, sampling_params, tag).
        `delay_s` is relative to workload start t0 (use 0.0 for immediate batch submission).
        Returns (results, total_wall_time_s).
        """
        pending = sorted(scheduled_requests, key=lambda x: x[0])
        total_reqs = len(pending)
        p_pending_tokens = [0] * self.num_p
        d_active_reqs = [0] * self.num_d
        results: list[PDRequestResult] = []

        t0 = time.perf_counter()
        idx = 0

        def drain_feedback():
            while True:
                try:
                    p_id, toks = self.p_done_q.get_nowait()
                    p_pending_tokens[p_id] = max(0, p_pending_tokens[p_id] - toks)
                except queue.Empty:
                    break
            while True:
                try:
                    res: PDRequestResult = self.result_q.get_nowait()
                    results.append(res)
                    if res.d_worker_id >= 0:
                        d_active_reqs[res.d_worker_id] = max(0, d_active_reqs[res.d_worker_id] - 1)
                except queue.Empty:
                    break

        while len(results) < total_reqs:
            drain_feedback()
            now = time.perf_counter()
            elapsed = now - t0

            # Dispatch all requests whose scheduled arrival time has passed
            while idx < total_reqs and pending[idx][0] <= elapsed:
                _, prompt_ids, sp, tag = pending[idx]
                idx += 1
                self._req_counter += 1
                # Least-pending-tokens routing to P; least-active-reqs routing to D
                p_id = min(range(self.num_p), key=lambda i: p_pending_tokens[i])
                d_id = min(range(self.num_d), key=lambda i: d_active_reqs[i])
                p_pending_tokens[p_id] += len(prompt_ids)
                if sp.max_tokens > 1:
                    d_active_reqs[d_id] += 1
                self.p_req_qs[p_id].put(
                    PDSubmitItem(
                        req_id=self._req_counter,
                        prompt_token_ids=prompt_ids,
                        sampling_params=sp,
                        arrival_t=now,
                        target_d_id=d_id,
                        tag=tag,
                    )
                )

            if len(results) >= total_reqs:
                break

            # Wait concisely until either next scheduled injection or a completed request arrives
            wait_s = 0.01
            if idx < total_reqs:
                wait_s = min(wait_s, max(0.0005, pending[idx][0] - (time.perf_counter() - t0)))
            try:
                res = self.result_q.get(timeout=wait_s)
                results.append(res)
                if res.d_worker_id >= 0:
                    d_active_reqs[res.d_worker_id] = max(0, d_active_reqs[res.d_worker_id] - 1)
            except queue.Empty:
                pass

        wall_s = time.perf_counter() - t0
        drain_feedback()
        return results, wall_s

    def close(self):
        if self._closed:
            return
        self._closed = True
        # 1. Stop P-Workers accepting new work (they stay alive holding /dev/shm until D-Workers exit!)
        for q in self.p_req_qs:
            q.put(None)
        # 2. Stop & join all D-Workers so they cleanly cudaHostUnregister & shm.close()
        for q in self.d_meta_qs:
            q.put(None)
        for proc in self.d_procs:
            proc.join(timeout=60)
            if proc.is_alive():
                proc.terminate()
        # 3. Release P-Workers to unlink /dev/shm and exit cleanly
        self.d_closed_ev.set()
        for proc in self.p_procs:
            proc.join(timeout=60)
            if proc.is_alive():
                proc.terminate()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
