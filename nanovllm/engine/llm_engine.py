import atexit
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.kv_offload import KVTransferPlan
from nanovllm.engine.pd_transfer import PDKVMeta, PDTransferSlotAllocator, PendingIngest


class LLMEngine:

    def __init__(self, model, **kwargs):
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        Sequence.block_size = config.kvcache_block_size
        self.ps = []
        self.events = []
        ctx = mp.get_context("spawn")
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)
        self.model_runner = ModelRunner(config, 0, self.events)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        self.config = config
        self.scheduler = Scheduler(config)
        atexit.register(self.exit)

    def exit(self):
        if not hasattr(self, "model_runner"):
            return
        self.model_runner.call("exit")
        del self.model_runner
        for p in self.ps:
            p.join()

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)

    def step(self):
        seqs, is_prefill, transfer_plan = self.scheduler.schedule()
        num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
        token_ids = self.model_runner.call("run", seqs, is_prefill, transfer_plan)
        self.scheduler.postprocess(seqs, token_ids, is_prefill, transfer_plan)
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        return outputs, num_tokens

    def is_finished(self):
        return self.scheduler.is_finished()

    # ------------------------------------------------------------------
    # M2 Disaggregated Prefill-Decode (xPyD) Primitives
    # ------------------------------------------------------------------

    def prefill_and_export_batch(
        self,
        items: list[tuple[int, list[int], SamplingParams, float, str]],
        p_worker_id: int,
        slot_allocator: PDTransferSlotAllocator,
    ) -> list[tuple[PDKVMeta, bool]]:
        """
        M2 P-Worker primitive:
          1. Allocates HBM blocks & outgoing /dev/shm slots for all ceil(L/256) blocks (incl. tail block).
          2. Runs Prefill + Layer-wise Async D2H on copy_stream (100% overlapped with 40-layer compute).
          3. Syncs d2h_event for cross-process /dev/shm visibility, then IMMEDIATELY frees P-GPU HBM!
          4. Returns list of (PDKVMeta, finished_on_p) ready to send to D-Workers.
        """
        assert self.config.pd_role == "prefill"
        bm = self.scheduler.block_manager
        seqs: list[Sequence] = []
        per_seq_slots: list[list[int]] = []
        d2h_ops: list[tuple[int, int]] = []

        for _, prompt_ids, sp, _, _ in items:
            seq = Sequence(prompt_ids, sp)
            hbm_blocks = bm.allocate_raw(seq.num_blocks)
            seq.block_table = hbm_blocks
            seq.num_cached_tokens = 0
            seq.num_scheduled_tokens = seq.num_tokens
            seqs.append(seq)
            if sp.max_tokens > 1:
                shm_slots = slot_allocator.alloc(seq.num_blocks)
                per_seq_slots.append(shm_slots)
                for hbm_id, shm_slot in zip(hbm_blocks, shm_slots):
                    d2h_ops.append((hbm_id, shm_slot))
            else:
                per_seq_slots.append([])

        transfer_plan = KVTransferPlan(d2h_ops=d2h_ops) if d2h_ops else None
        first_token_ids = self.model_runner.call("run", seqs, True, transfer_plan)
        first_token_t = perf_counter()

        # Guarantee cross-process memory visibility in /dev/shm BEFORE notifying D-Worker & freeing HBM
        if transfer_plan is not None and transfer_plan.d2h_event is not None:
            transfer_plan.d2h_event.synchronize()

        results: list[tuple[PDKVMeta, bool]] = []
        for (req_id, prompt_ids, sp, arrival_t, tag), seq, first_tok, shm_slots in zip(
            items, seqs, first_token_ids, per_seq_slots
        ):
            bm.deallocate(seq)
            finished_on_p = (sp.max_tokens <= 1) or (not sp.ignore_eos and first_tok == self.scheduler.eos)
            if finished_on_p and shm_slots:
                slot_allocator.free(shm_slots)
                shm_slots = []
            meta = PDKVMeta(
                req_id=req_id,
                p_worker_id=p_worker_id,
                prompt_token_ids=prompt_ids,
                first_token_id=first_tok,
                sampling_params=sp,
                shm_slot_ids=shm_slots,
                arrival_t=arrival_t,
                first_token_t=first_token_t,
                tag=tag,
            )
            results.append((meta, finished_on_p))
        return results

    def start_decode_ingest(self, meta: PDKVMeta, paced: bool = False) -> PendingIngest | None:
        """
        M2 D-Worker primitive:
          Allocates D-GPU HBM blocks (reserving headroom if next decode token crosses block boundary)
          and schedules non-blocking H2D DMA on copy_stream. When `paced=True` (active Decode running),
          enqueues blocks for Post-Graph-Launch Paced H2D inside ModelRunner.run() to eliminate
          GPU H2D Copy Engine FIFO Head-of-Line blocking against prepare_decode() metadata copies.
        """
        assert self.config.pd_role == "decode"
        bm = self.scheduler.block_manager
        num_blocks = len(meta.shm_slot_ids)
        extra_for_step1 = 1 if (len(meta.prompt_token_ids) + 1) % bm.block_size == 1 else 0
        if not bm.can_allocate_raw(num_blocks + extra_for_step1):
            return None
        hbm_blocks = bm.allocate_raw(num_blocks)
        if paced:
            pending = PendingIngest(meta=meta, hbm_block_ids=hbm_blocks, h2d_event=None)
            self.model_runner.enqueue_paced_kv_ingest(pending)
            return pending
        h2d_ev = self.model_runner.start_async_kv_ingest(meta.p_worker_id, meta.shm_slot_ids, hbm_blocks)
        return PendingIngest(meta=meta, hbm_block_ids=hbm_blocks, h2d_event=h2d_ev)

    def promote_ready_ingest(self, pending: PendingIngest, block_wait: bool = False) -> Sequence | None:
        """
        M2 D-Worker primitive:
          Once H2D completes on copy_stream, injects the Sequence directly into `scheduler.running`
          (skipping Prefill 100%) so it joins the very next Decode CUDA Graph batch.
        """
        if pending.h2d_event is None:
            if not block_wait:
                return None
            self.model_runner.flush_paced_kv_ingest()
        if not block_wait:
            if not pending.h2d_event.query():
                return None
        else:
            pending.h2d_event.synchronize()

        meta = pending.meta
        seq = Sequence(meta.prompt_token_ids, meta.sampling_params)
        seq.append_token(meta.first_token_id)
        seq.status = SequenceStatus.RUNNING
        seq.is_prefill = False
        seq.num_cached_tokens = len(meta.prompt_token_ids)
        seq.block_table = pending.hbm_block_ids
        self.scheduler.running.append(seq)
        return seq

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)
        outputs = {}
        prefill_throughput = decode_throughput = 0.
        while not self.is_finished():
            t = perf_counter()
            output, num_tokens = self.step()
            if num_tokens > 0:
                prefill_throughput = num_tokens / (perf_counter() - t)
            else:
                decode_throughput = -num_tokens / (perf_counter() - t)
            pbar.set_postfix({
                "Prefill": f"{int(prefill_throughput)}tok/s",
                "Decode": f"{int(decode_throughput)}tok/s",
            })
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                pbar.update(1)
        pbar.close()
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        return outputs
