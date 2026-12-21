"""
M2 Disaggregated Prefill-Decode (xPyD) Zero-Copy Transfer Primitives.

Reuses M1's Block-First [N, L, 2, B, H, D] layout and ShmPinnedKVPool (/dev/shm + cudaHostRegister):
  - Control plane: tiny pickleable PDKVMeta & SlotFreeAck messages (~1 KB over mp.Queue).
  - Data plane   : zero-copy /dev/shm pinned pools (each P-Worker owns 1 pool, D-Workers attach read-only).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import torch

from nanovllm.sampling_params import SamplingParams


@dataclass(slots=True)
class PDKVMeta:
    """Lightweight control-plane handoff from a P-Worker to a D-Worker."""
    req_id: int
    p_worker_id: int
    prompt_token_ids: list[int]
    first_token_id: int
    sampling_params: SamplingParams
    shm_slot_ids: list[int]      # All ceil(len(prompt_token_ids) / block_size) blocks (incl. tail block!)
    arrival_t: float
    first_token_t: float
    tag: str = ""


@dataclass(slots=True)
class SlotFreeAck:
    """Sent by D-Worker back to P-Worker once H2D finishes copying shm_slot_ids into D-GPU HBM."""
    p_worker_id: int
    shm_slot_ids: list[int]


@dataclass(slots=True)
class PendingIngest:
    """Tracks an in-flight async H2D KV transfer on a D-Worker's copy_stream."""
    meta: PDKVMeta
    hbm_block_ids: list[int]
    h2d_event: torch.cuda.Event | None = None


class PDTransferSlotAllocator:
    """
    Single-owner O(1) slot allocator for a P-Worker's outgoing /dev/shm transfer pool.
    Only P-Worker `p` allocates and recycles slots (upon SlotFreeAck), requiring zero locks.
    """

    def __init__(self, num_slots: int):
        assert num_slots > 0
        self.num_slots = num_slots
        self.free_slots: deque[int] = deque(range(num_slots))
        self.in_flight: int = 0

    @property
    def num_free(self) -> int:
        return len(self.free_slots)

    def can_alloc(self, n: int) -> bool:
        return len(self.free_slots) >= n

    def alloc(self, n: int) -> list[int]:
        assert len(self.free_slots) >= n, f"Need {n} shm slots, only {len(self.free_slots)} free"
        slots = [self.free_slots.popleft() for _ in range(n)]
        self.in_flight += n
        return slots

    def free(self, slot_ids: list[int]):
        self.free_slots.extend(slot_ids)
        self.in_flight -= len(slot_ids)
        assert self.in_flight >= 0, "Double-free detected in PDTransferSlotAllocator!"
