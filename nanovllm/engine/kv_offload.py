"""
L2 Host-DRAM Multi-Tier KV Cache Storage Engine for nano-vllm (M1 & M2 foundation).

Components:
  1. ShmPinnedKVPool:
     Allocates a Block-First [num_blocks, num_layers, 2, block_size, num_kv_heads, head_dim]
     tensor backed by POSIX /dev/shm SharedMemory and page-locked via cudaHostRegister
     (portable across CUDA contexts, zero-copy cross-process sharable for M2 1P3D).
  2. L2KVManager:
     Manages L2 host slots with O(1) OrderedDict LRU eviction, hash-collision token_ids
     verification, in-flight pin protection, and CUDA Event hooks (used in Step 4 async).
  3. KVTransferPlan:
     Lightweight descriptor passed from Scheduler to ModelRunner for H2D reloads & D2H offloads.
"""

from __future__ import annotations

import atexit
import ctypes
import gc
import glob
import os
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from multiprocessing.shared_memory import SharedMemory

import numpy as np
import torch


_CUDART_LIB: ctypes.CDLL | None = None
CUDA_HOST_REGISTER_PORTABLE = 1


def _load_cudart() -> ctypes.CDLL:
    global _CUDART_LIB
    if _CUDART_LIB is not None:
        return _CUDART_LIB
    candidates = [
        "/usr/local/cuda/lib64/libcudart.so",
        *glob.glob(
            os.path.join(
                os.path.dirname(torch.__file__), "..", "nvidia", "cuda_runtime", "lib", "libcudart.so*"
            )
        ),
        "libcudart.so",
    ]
    for path in candidates:
        try:
            lib = ctypes.CDLL(path)
            lib.cudaHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
            lib.cudaHostRegister.restype = ctypes.c_int
            lib.cudaHostUnregister.argtypes = [ctypes.c_void_p]
            lib.cudaHostUnregister.restype = ctypes.c_int
            _CUDART_LIB = lib
            return lib
        except OSError:
            continue
    raise RuntimeError("Could not load libcudart.so for cudaHostRegister")


class ShmPinnedKVPool:
    """
    Zero-copy /dev/shm Block-First KV Cache pool pinned via cudaHostRegister.

    Shape matches HBM Block-First layout:
        [num_blocks, num_layers, 2, block_size, num_kv_heads, head_dim]
    so every full block (`pool.tensor[slot]`) and every (block, layer) K+V pair
    (`pool.tensor[slot, layer]`) is physically contiguous for full-rate PCIe DMA.
    """

    def __init__(
        self,
        num_blocks: int,
        num_layers: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        shm_name: str | None = None,
        create: bool = True,
        pin_memory: bool = True,
    ):
        assert num_blocks > 0, f"num_blocks must be > 0, got {num_blocks}"
        self.num_blocks = num_blocks
        self.num_layers = num_layers
        self.block_size = block_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.create = create
        self.pin_memory = pin_memory
        self.shm_name = shm_name or f"nanovllm_l2kv_{os.getpid()}_{time.time_ns()}"

        self.block_bytes = num_layers * 2 * block_size * num_kv_heads * head_dim * dtype.itemsize
        self.nbytes = num_blocks * self.block_bytes
        self._ptr: int = 0
        self._registered: bool = False
        self._closed: bool = False
        self.shm: SharedMemory | None = None

        if create:
            self.shm = SharedMemory(create=True, size=self.nbytes, name=self.shm_name)
        else:
            self.shm = SharedMemory(create=False, name=self.shm_name)

        try:
            raw_arr = np.ndarray((self.nbytes,), dtype=np.uint8, buffer=self.shm.buf)
            if create:
                # Fault in physical DRAM pages before cudaHostRegister so OS allocates backing pages cleanly
                raw_arr[::4096] = 0
            self._ptr = raw_arr.ctypes.data

            if pin_memory:
                cudart = _load_cudart()
                err = cudart.cudaHostRegister(
                    ctypes.c_void_p(self._ptr),
                    ctypes.c_size_t(self.nbytes),
                    ctypes.c_uint(CUDA_HOST_REGISTER_PORTABLE),
                )
                if err != 0:
                    raise RuntimeError(
                        f"cudaHostRegister({self.nbytes / 1024**3:.2f} GiB) failed with CUDA error {err}. "
                        f"Check `ulimit -l` locked memory limit."
                    )
                self._registered = True

            # Zero-copy view into the exact /dev/shm mmap buffer (supports torch.bfloat16)
            self._raw_tensor: torch.Tensor | None = torch.from_numpy(raw_arr)
            self.tensor: torch.Tensor | None = self._raw_tensor.view(dtype).view(
                num_blocks, num_layers, 2, block_size, num_kv_heads, head_dim
            )
            assert self.tensor.data_ptr() == self._ptr
            del raw_arr
        except Exception:
            self.close()
            raise

        atexit.register(self.close)

    @classmethod
    def from_size_gb(
        cls,
        size_gb: float,
        num_layers: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        shm_name: str | None = None,
        create: bool = True,
        pin_memory: bool = True,
    ) -> "ShmPinnedKVPool":
        block_bytes = num_layers * 2 * block_size * num_kv_heads * head_dim * dtype.itemsize
        num_blocks = int(size_gb * (1024 ** 3)) // block_bytes
        if num_blocks <= 0:
            raise ValueError(
                f"Requested L2 size {size_gb:.2f} GiB is smaller than a single KV block "
                f"({block_bytes / 1024**2:.1f} MiB)."
            )
        return cls(
            num_blocks=num_blocks,
            num_layers=num_layers,
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=dtype,
            shm_name=shm_name,
            create=create,
            pin_memory=pin_memory,
        )

    def block_view(self, slot_id: int) -> torch.Tensor:
        """Contiguous [num_layers, 2, block_size, num_kv_heads, head_dim] view (40 MiB for Qwen3-14B)."""
        assert self.tensor is not None
        return self.tensor[slot_id]

    def layer_view(self, slot_id: int, layer_id: int) -> torch.Tensor:
        """Contiguous [2, block_size, num_kv_heads, head_dim] view (1 MiB for Qwen3-14B)."""
        assert self.tensor is not None
        return self.tensor[slot_id, layer_id]

    def close(self):
        if self._closed:
            return
        self._closed = True

        # 1. Release all tensor views referencing self.shm.buf BEFORE unregister/close
        self.tensor = None
        self._raw_tensor = None
        gc.collect()

        # 2. Unregister CUDA pinned mapping
        if self._registered and self._ptr != 0:
            try:
                _load_cudart().cudaHostUnregister(ctypes.c_void_p(self._ptr))
            except Exception:
                pass
            self._registered = False
            self._ptr = 0

        # 3. Close and unlink POSIX /dev/shm object
        if self.shm is not None:
            shm = self.shm
            self.shm = None
            try:
                shm.close()
            except Exception:
                pass
            if self.create:
                try:
                    shm.unlink()
                except FileNotFoundError:
                    pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def __del__(self):
        self.close()


@dataclass(slots=True)
class L2Slot:
    slot_id: int
    hash: int = -1
    token_ids: list[int] = field(default_factory=list)
    pin_count: int = 0
    ready_event: torch.cuda.Event | None = None    # Set after async D2H finishes (Step 4)
    in_use_event: torch.cuda.Event | None = None   # Set after async H2D finishes (Step 4)


@dataclass(slots=True)
class KVTransferPlan:
    """Per-step L1 <-> L2 transfer instructions generated by Scheduler for ModelRunner."""
    h2d_ops: list[tuple[int, int]] = field(default_factory=list)  # (l2_slot_id, hbm_block_id)
    d2h_ops: list[tuple[int, int]] = field(default_factory=list)  # (hbm_block_id, l2_slot_id)
    h2d_event: torch.cuda.Event | None = None  # Recorded on copy_stream after H2D finishes (Step 4)
    d2h_event: torch.cuda.Event | None = None  # Recorded on copy_stream after async D2H finishes (Step 4)


class L2KVManager:
    """
    O(1) LRU index and slot lifecycle manager for L2 Host DRAM KV Cache.

    Lifecycle of a stored block:
      1. allocate_slot(block_hash) -> reserves a free or LRU-evicted slot with pin_count=1
         (and marks block_hash as pending so duplicate blocks in the same batch aren't double-stored).
      2. ModelRunner copies HBM -> L2[slot_id] (sync in Step 3, async on copy_stream in Step 4).
      3. commit_slot(slot_id, block_hash, token_ids, ready_event) -> publishes hash->slot_id in LRU
         and releases the write pin.
      4. lookup(block_hash, token_ids) -> promotes slot to MRU and returns slot_id (or -1 on miss).
      5. pin(slot_id) / unpin(slot_id) -> prevents LRU eviction while H2D reload is in flight.
    """

    def __init__(self, num_slots: int):
        assert num_slots > 0
        self.num_slots = num_slots
        self.slots: list[L2Slot] = [L2Slot(i) for i in range(num_slots)]
        self.free_slot_ids: deque[int] = deque(range(num_slots))
        # OrderedDict maintains LRU order: front = least recently used, back = most recently used
        self.hash_to_slot: OrderedDict[int, int] = OrderedDict()
        # Hashes currently being offloaded (allocated but not yet committed) to avoid duplicates in same batch
        self.pending_hashes: set[int] = set()

        # Telemetry counters
        self.hits: int = 0
        self.misses: int = 0
        self.stores: int = 0
        self.evictions: int = 0

    def contains(self, block_hash: int, token_ids: list[int]) -> bool:
        """Read-only membership check without mutating LRU order or hit counters."""
        slot_id = self.hash_to_slot.get(block_hash, -1)
        if slot_id == -1:
            return False
        return self.slots[slot_id].token_ids == token_ids

    def is_present_or_pending(self, block_hash: int, token_ids: list[int]) -> bool:
        return block_hash in self.pending_hashes or self.contains(block_hash, token_ids)

    def lookup(self, block_hash: int, token_ids: list[int], record_stat: bool = True) -> int:
        """Lookup block by chained hash, verify token_ids, promote to MRU, and return slot_id (or -1)."""
        slot_id = self.hash_to_slot.get(block_hash, -1)
        if slot_id == -1 or self.slots[slot_id].token_ids != token_ids:
            if record_stat:
                self.misses += 1
            return -1
        self.hash_to_slot.move_to_end(block_hash)
        if record_stat:
            self.hits += 1
        return slot_id

    def pin(self, slot_id: int):
        self.slots[slot_id].pin_count += 1

    def unpin(self, slot_id: int):
        slot = self.slots[slot_id]
        assert slot.pin_count > 0, f"unpin() called on unpinned L2 slot {slot_id}"
        slot.pin_count -= 1

    def allocate_slot(self, block_hash: int) -> int:
        """
        Reserve an L2 slot for writing `block_hash`.
        Returns slot_id (pinned with pin_count=1) or -1 if all slots are currently pinned.
        """
        if self.free_slot_ids:
            slot_id = self.free_slot_ids.popleft()
            slot = self.slots[slot_id]
            slot.hash = -1
            slot.token_ids = []
            slot.ready_event = None
            slot.in_use_event = None
            slot.pin_count = 1
            self.pending_hashes.add(block_hash)
            return slot_id

        # Evict the least-recently-used UNPINNED slot
        evict_hash = None
        evict_slot_id = -1
        for h, sid in self.hash_to_slot.items():
            if self.slots[sid].pin_count == 0:
                evict_hash = h
                evict_slot_id = sid
                break

        if evict_slot_id == -1:
            return -1  # All L2 slots are pinned in-flight; caller safely skips offload

        del self.hash_to_slot[evict_hash]
        self.evictions += 1
        slot = self.slots[evict_slot_id]
        # Ensure any previous async DMA touching this slot has finished before overwriting it
        if slot.in_use_event is not None and not slot.in_use_event.query():
            slot.in_use_event.synchronize()
        if slot.ready_event is not None and not slot.ready_event.query():
            slot.ready_event.synchronize()
        slot.hash = -1
        slot.token_ids = []
        slot.ready_event = None
        slot.in_use_event = None
        slot.pin_count = 1
        self.pending_hashes.add(block_hash)
        return evict_slot_id

    def commit_slot(
        self,
        slot_id: int,
        block_hash: int,
        token_ids: list[int],
        ready_event: torch.cuda.Event | None = None,
    ):
        """Publish a written L2 slot into the LRU hash index and release its write pin."""
        self.pending_hashes.discard(block_hash)
        slot = self.slots[slot_id]
        assert slot.pin_count > 0

        # Guard against duplicate commit of an already-cached identical hash
        existing = self.hash_to_slot.get(block_hash, -1)
        if existing != -1 and self.slots[existing].token_ids == token_ids:
            self.hash_to_slot.move_to_end(block_hash)
            slot.hash = -1
            slot.token_ids = []
            slot.ready_event = None
            slot.pin_count -= 1
            if slot.pin_count == 0:
                self.free_slot_ids.append(slot_id)
            return

        slot.hash = block_hash
        slot.token_ids = list(token_ids)
        slot.ready_event = ready_event
        slot.pin_count -= 1
        self.hash_to_slot[block_hash] = slot_id
        self.hash_to_slot.move_to_end(block_hash)
        self.stores += 1

    def abort_slot(self, slot_id: int, block_hash: int):
        """Release a reserved slot if offload was cancelled."""
        self.pending_hashes.discard(block_hash)
        slot = self.slots[slot_id]
        slot.hash = -1
        slot.token_ids = []
        slot.ready_event = None
        if slot.pin_count > 0:
            slot.pin_count -= 1
        if slot.pin_count == 0:
            self.free_slot_ids.append(slot_id)

    def stats(self) -> dict:
        pinned = sum(1 for s in self.slots if s.pin_count > 0)
        return {
            "capacity_blocks": self.num_slots,
            "used_blocks": len(self.hash_to_slot),
            "free_blocks": len(self.free_slot_ids),
            "pinned_blocks": pinned,
            "hits": self.hits,
            "misses": self.misses,
            "stores": self.stores,
            "evictions": self.evictions,
        }
