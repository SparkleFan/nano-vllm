from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.kv_offload import KVTransferPlan


class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        self.block_manager = BlockManager(
            config.num_kvcache_blocks,
            config.kvcache_block_size,
            l2_num_blocks=config.l2_num_blocks if config.enable_l2_kvcache else 0,
        )
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()
        self._pending_d2h_meta: list[tuple[int, int, list[int]]] = []

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.waiting.append(seq)

    def schedule(self) -> tuple[list[Sequence], bool, KVTransferPlan | None]:
        scheduled_seqs = []
        num_batched_tokens = 0
        h2d_ops: list[tuple[int, int]] = []
        d2h_ops: list[tuple[int, int]] = []
        self._pending_d2h_meta = []

        # prefill
        while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.waiting[0]
            remaining = self.max_num_batched_tokens - num_batched_tokens
            if remaining == 0:
                break
            if not seq.block_table:
                num_cached_blocks = self.block_manager.can_allocate(seq)
                if num_cached_blocks == -1:
                    break
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            if remaining < num_tokens and scheduled_seqs:  # only allow chunked prefill for the first seq
                break
            if not seq.block_table:
                seq_h2d = self.block_manager.allocate(seq, num_cached_blocks)
                if seq_h2d:
                    h2d_ops.extend(seq_h2d)
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            num_batched_tokens += seq.num_scheduled_tokens
            seq_d2h, seq_d2h_meta = self.block_manager.plan_prefill_offload(seq)
            if seq_d2h:
                d2h_ops.extend(seq_d2h)
                self._pending_d2h_meta.extend(seq_d2h_meta)
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            scheduled_seqs.append(seq)

        if scheduled_seqs:
            plan = KVTransferPlan(h2d_ops=h2d_ops, d2h_ops=d2h_ops) if (h2d_ops or d2h_ops) else None
            return scheduled_seqs, True, plan

        # decode
        while self.running and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.running.popleft()
            while not self.block_manager.can_append(seq):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)
        assert scheduled_seqs
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False, None

    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def postprocess(
        self,
        seqs: list[Sequence],
        token_ids: list[int],
        is_prefill: bool,
        transfer_plan: KVTransferPlan | None = None,
    ):
        if transfer_plan is not None and self.block_manager.l2_manager is not None:
            l2 = self.block_manager.l2_manager
            for l2_slot_id, _ in transfer_plan.h2d_ops:
                if transfer_plan.h2d_event is not None:
                    l2.slots[l2_slot_id].in_use_event = transfer_plan.h2d_event
                l2.unpin(l2_slot_id)
            if transfer_plan.d2h_event is not None:
                for hbm_block_id, _ in transfer_plan.d2h_ops:
                    self.block_manager.blocks[hbm_block_id].offload_event = transfer_plan.d2h_event
            for l2_slot_id, block_hash, block_tokens in self._pending_d2h_meta:
                l2.commit_slot(l2_slot_id, block_hash, block_tokens, ready_event=transfer_plan.d2h_event)
            self._pending_d2h_meta = []

        for seq, token_id in zip(seqs, token_ids):
            self.block_manager.hash_blocks(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            if is_prefill and seq.num_cached_tokens < seq.num_tokens:
                continue
            seq.append_token(token_id)
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
