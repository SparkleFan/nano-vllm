from collections import deque
import xxhash
import numpy as np

from nanovllm.engine.sequence import Sequence
from nanovllm.engine.kv_offload import L2KVManager


class Block:

    def __init__(self, block_id):
        self.block_id = block_id
        self.ref_count = 0
        self.hash = -1
        self.token_ids = []
        self.offload_event = None  # CUDA Event for in-flight async D2H from this HBM block

    def update(self, hash: int, token_ids: list[int]):
        self.hash = hash
        self.token_ids = token_ids

    def reset(self):
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []
        self.offload_event = None


class BlockManager:

    def __init__(self, num_blocks: int, block_size: int, l2_num_blocks: int = 0):
        self.block_size = block_size
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        self.hash_to_block_id: dict[int, int] = dict()
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        self.used_block_ids: set[int] = set()
        self.l2_manager: L2KVManager | None = L2KVManager(l2_num_blocks) if l2_num_blocks > 0 else None
        self.l1_hits: int = 0
        self.l2_hits: int = 0

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()

    def _allocate_block(self) -> int:
        block_id = self.free_block_ids.popleft()
        block = self.blocks[block_id]
        assert block.ref_count == 0
        # WAR guard: ensure any in-flight async D2H reading this HBM block has finished before overwrite
        if block.offload_event is not None:
            if not block.offload_event.query():
                block.offload_event.synchronize()
            block.offload_event = None
        if block.hash != -1 and self.hash_to_block_id.get(block.hash) == block_id:
            del self.hash_to_block_id[block.hash]
        block.reset()
        self.used_block_ids.add(block_id)
        return block_id

    def _deallocate_block(self, block_id: int):
        assert self.blocks[block_id].ref_count == 0
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)

    def match_prefix(self, seq: Sequence) -> tuple[int, int]:
        """Read-only prefix cache probe returning (l1_hit_blocks, l2_hit_blocks)."""
        h = -1
        l1_hits = 0
        l2_hits = 0
        for i in range(seq.num_blocks - 1):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id.get(h, -1)
            if block_id != -1 and self.blocks[block_id].token_ids == token_ids:
                l1_hits += 1
            elif self.l2_manager is not None and self.l2_manager.contains(h, token_ids):
                l2_hits += 1
            else:
                break
        return l1_hits, l2_hits

    def can_allocate(self, seq: Sequence) -> int:
        h = -1
        num_cached_blocks = 0
        num_new_blocks = seq.num_blocks
        for i in range(seq.num_blocks - 1):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id.get(h, -1)
            if block_id != -1 and self.blocks[block_id].token_ids == token_ids:
                num_cached_blocks += 1
                if block_id in self.used_block_ids:
                    num_new_blocks -= 1
            elif self.l2_manager is not None and self.l2_manager.contains(h, token_ids):
                # L2 hit still needs 1 free HBM block as H2D destination
                num_cached_blocks += 1
            else:
                break
        if len(self.free_block_ids) < num_new_blocks:
            return -1
        return num_cached_blocks

    def allocate(self, seq: Sequence, num_cached_blocks: int) -> list[tuple[int, int]]:
        assert not seq.block_table
        h2d_ops: list[tuple[int, int]] = []
        # Pass 1: resolve & immediately claim all L1 hits so Pass 2 cannot evict them
        resolved = []
        h = -1
        for i in range(num_cached_blocks):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id.get(h, -1)
            if block_id != -1 and self.blocks[block_id].token_ids == token_ids:
                block = self.blocks[block_id]
                if block_id in self.used_block_ids:
                    block.ref_count += 1
                else:
                    block.ref_count = 1
                    self.free_block_ids.remove(block_id)
                    self.used_block_ids.add(block_id)
                self.l1_hits += 1
                resolved.append(("l1", block_id, h, token_ids))
            else:
                assert self.l2_manager is not None
                l2_slot_id = self.l2_manager.lookup(h, token_ids)
                assert l2_slot_id != -1, f"Expected L2 hit for block {i} hash={h}"
                self.l2_manager.pin(l2_slot_id)
                self.l2_hits += 1
                resolved.append(("l2", l2_slot_id, h, token_ids))

        # Pass 2: assign HBM blocks for L2 reloads & uncached suffix blocks
        for kind, idx_id, block_hash, token_ids in resolved:
            if kind == "l1":
                seq.block_table.append(idx_id)
            else:
                hbm_block_id = self._allocate_block()
                self.blocks[hbm_block_id].update(block_hash, token_ids)
                self.hash_to_block_id[block_hash] = hbm_block_id
                h2d_ops.append((idx_id, hbm_block_id))
                seq.block_table.append(hbm_block_id)

        for i in range(num_cached_blocks, seq.num_blocks):
            seq.block_table.append(self._allocate_block())
        seq.num_cached_tokens = num_cached_blocks * self.block_size
        return h2d_ops

    def plan_prefill_offload(self, seq: Sequence) -> tuple[list[tuple[int, int]], list[tuple[int, int, list[int]]]]:
        """Plan L1 -> L2 offload for full blocks that will be newly computed in this Prefill step."""
        if self.l2_manager is None:
            return [], []
        start = seq.num_cached_tokens // self.block_size
        end = (seq.num_cached_tokens + seq.num_scheduled_tokens) // self.block_size
        if start >= end:
            return [], []
        d2h_ops: list[tuple[int, int]] = []
        d2h_meta: list[tuple[int, int, list[int]]] = []
        h = self.blocks[seq.block_table[start - 1]].hash if start > 0 else -1
        for i in range(start, end):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            if self.l2_manager.is_present_or_pending(h, token_ids):
                continue
            l2_slot_id = self.l2_manager.allocate_slot(h)
            if l2_slot_id == -1:
                break
            d2h_ops.append((seq.block_table[i], l2_slot_id))
            d2h_meta.append((l2_slot_id, h, token_ids))
        return d2h_ops, d2h_meta

    def deallocate(self, seq: Sequence):
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id)
        seq.num_cached_tokens = 0
        seq.block_table.clear()

    def can_append(self, seq: Sequence) -> bool:
        return len(self.free_block_ids) >= (len(seq) % self.block_size == 1)

    def can_allocate_raw(self, num_blocks: int) -> bool:
        return len(self.free_block_ids) >= num_blocks

    def allocate_raw(self, num_blocks: int) -> list[int]:
        """Allocate raw HBM blocks (used by M2 D-Worker as H2D destination for incoming KV)."""
        assert len(self.free_block_ids) >= num_blocks
        return [self._allocate_block() for _ in range(num_blocks)]

    def may_append(self, seq: Sequence):
        if len(seq) % self.block_size == 1:
            seq.block_table.append(self._allocate_block())

    def hash_blocks(self, seq: Sequence):
        start = seq.num_cached_tokens // self.block_size
        end = (seq.num_cached_tokens + seq.num_scheduled_tokens) // self.block_size
        if start == end: return
        h = self.blocks[seq.block_table[start - 1]].hash if start > 0 else -1
        for i in range(start, end):
            block = self.blocks[seq.block_table[i]]
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block.update(h, token_ids)
            self.hash_to_block_id[h] = block.block_id
