"""
Step 2 Standalone Unit Tests for ShmPinnedKVPool and L2KVManager.

Tests (completely independent of LLMEngine):
  1. ShmPinnedKVPool allocation, Block-First contiguity, zero-copy bfloat16 view,
     cross-process attach (`create=False`), and clean /dev/shm unlink on close().
  2. Full-block (40 MiB) & single-layer (1 MiB) GPU <-> L2 DMA roundtrip bitwise
     equality + PCIe Gen4 x16 line-rate bandwidth check (~25 GB/s).
  3. L2KVManager O(1) LRU eviction order, MRU promotion on lookup(), collision check,
     in-flight pin() protection, and same-batch duplicate hash deduplication.
"""

import os
import torch

from nanovllm.engine.kv_offload import L2KVManager, ShmPinnedKVPool


def test_shm_pool_dma_and_cleanup():
    print("=== Test 1: ShmPinnedKVPool DMA Roundtrip, Cross-Attach & Cleanup ===")
    num_blocks = 8
    num_layers = 40
    block_size = 256
    num_kv_heads = 8
    head_dim = 128
    dtype = torch.bfloat16

    pool = ShmPinnedKVPool(
        num_blocks=num_blocks,
        num_layers=num_layers,
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        dtype=dtype,
        pin_memory=True,
    )
    shm_path = f"/dev/shm/{pool.shm_name}"
    assert os.path.exists(shm_path), f"Expected {shm_path} to exist"
    assert pool.tensor.shape == (num_blocks, num_layers, 2, block_size, num_kv_heads, head_dim)
    assert pool.block_bytes == 40 * 1024 * 1024, f"Expected 40 MiB/block, got {pool.block_bytes}"
    assert pool.block_view(0).is_contiguous()
    assert pool.layer_view(0, 17).is_contiguous()

    # GPU HBM mock blocks (Block-First layout)
    hbm_src = torch.randn(2, num_layers, 2, block_size, num_kv_heads, head_dim, dtype=dtype, device="cuda:0")
    hbm_dst = torch.zeros_like(hbm_src)

    # 1a. Whole-block (40 MiB) D2H -> L2 -> H2D roundtrip
    pool.block_view(3).copy_(hbm_src[0], non_blocking=False)
    hbm_dst[0].copy_(pool.block_view(3), non_blocking=False)
    assert torch.equal(hbm_src[0], hbm_dst[0]), "Whole-block 40 MiB roundtrip mismatch!"

    # 1b. Layer-wise (1 MiB x 40 layers) D2H -> L2 -> whole-block H2D roundtrip
    for l in range(num_layers):
        pool.layer_view(5, l).copy_(hbm_src[1, l], non_blocking=False)
    hbm_dst[1].copy_(pool.block_view(5), non_blocking=False)
    assert torch.equal(hbm_src[1], hbm_dst[1]), "Layer-wise D2H -> whole-block H2D roundtrip mismatch!"

    # 1c. Cross-process zero-copy attach test (verifies M2 1P3D reader can read same /dev/shm)
    reader_pool = ShmPinnedKVPool(
        num_blocks=num_blocks,
        num_layers=num_layers,
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        dtype=dtype,
        shm_name=pool.shm_name,
        create=False,
        pin_memory=True,
    )
    hbm_reader = torch.empty_like(hbm_src[0])
    hbm_reader.copy_(reader_pool.block_view(3), non_blocking=False)
    assert torch.equal(hbm_src[0], hbm_reader), "Zero-copy attached reader mismatch!"
    reader_pool.close()
    # Reader close must NOT unlink shm (create=False)
    assert os.path.exists(shm_path), "Attached reader must not unlink creator's /dev/shm!"

    # 1d. Measure 40 MiB block PCIe H2D & D2H bandwidth
    stream = torch.cuda.Stream(device=0)
    with torch.cuda.stream(stream):
        for _ in range(5):
            pool.block_view(0).copy_(hbm_src[0], non_blocking=True)
            hbm_dst[0].copy_(pool.block_view(0), non_blocking=True)
    stream.synchronize()

    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    iters = 30
    with torch.cuda.stream(stream):
        s.record(stream)
        for _ in range(iters):
            pool.block_view(0).copy_(hbm_src[0], non_blocking=True)
        e.record(stream)
    stream.synchronize()
    d2h_ms = s.elapsed_time(e) / iters
    d2h_gbs = (pool.block_bytes / 1e9) / (d2h_ms / 1e3)

    with torch.cuda.stream(stream):
        s.record(stream)
        for _ in range(iters):
            hbm_dst[0].copy_(pool.block_view(0), non_blocking=True)
        e.record(stream)
    stream.synchronize()
    h2d_ms = s.elapsed_time(e) / iters
    h2d_gbs = (pool.block_bytes / 1e9) / (h2d_ms / 1e3)

    print(f"  [PASS] 40 MiB block DMA: D2H = {d2h_gbs:.2f} GB/s ({d2h_ms:.3f} ms) | H2D = {h2d_gbs:.2f} GB/s ({h2d_ms:.3f} ms)")
    assert d2h_gbs > 20.0 and h2d_gbs > 20.0, f"Expected pinned PCIe > 20 GB/s, got {d2h_gbs:.1f}/{h2d_gbs:.1f}"

    # 1e. Creator close must unregister & unlink cleanly with zero BufferError / leak
    pool.close()
    assert not os.path.exists(shm_path), f"/dev/shm leak: {shm_path} still exists after close()!"
    pool.close()  # idempotency check
    print("  [PASS] Bitwise roundtrip, cross-attach, pinned bandwidth, and clean /dev/shm unlink!")


def test_l2_manager_lru_and_pinning():
    print("\n=== Test 2: L2KVManager O(1) LRU, Pin Protection & Dedup ===")
    mgr = L2KVManager(num_slots=4)

    # Store 4 blocks: hashes 10, 20, 30, 40 -> LRU order: [10, 20, 30, 40]
    for i, h in enumerate([10, 20, 30, 40]):
        sid = mgr.allocate_slot(h)
        assert sid == i
        assert mgr.slots[sid].pin_count == 1
        mgr.commit_slot(sid, h, [h, h + 1])
        assert mgr.slots[sid].pin_count == 0
    assert mgr.stats()["used_blocks"] == 4 and mgr.stats()["free_blocks"] == 0

    # Lookup 10 -> promotes 10 to MRU; LRU order becomes: [20, 30, 40, 10]
    s10 = mgr.lookup(10, [10, 11])
    assert s10 == 0
    # Hash collision guard: same hash 10 but wrong token_ids must miss!
    assert mgr.lookup(10, [999, 999]) == -1

    # Pin 20 (the LRU front!) -> next allocation must skip 20 and evict 30 instead!
    s20 = mgr.hash_to_slot[20]
    mgr.pin(s20)
    s50 = mgr.allocate_slot(50)
    assert s50 == 2, f"Expected pinned slot 1 (hash 20) skipped and slot 2 (hash 30) evicted, got {s50}"
    mgr.commit_slot(s50, 50, [50, 51])
    assert mgr.contains(20, [20, 21]), "Pinned block 20 must NOT be evicted!"
    assert not mgr.contains(30, [30, 31]), "Unpinned LRU block 30 should have been evicted!"
    assert mgr.contains(10, [10, 11]), "Recently used block 10 must survive!"

    # Pin ALL 4 slots -> allocate_slot must safely return -1 (graceful skip)
    for sid in range(4):
        if mgr.slots[sid].pin_count == 0:
            mgr.pin(sid)
    assert mgr.allocate_slot(99) == -1
    for sid in range(4):
        mgr.unpin(sid)

    # Duplicate commit safety: committing an already-existing hash returns duplicate slot to free list
    s_dup = mgr.allocate_slot(10)
    assert s_dup != -1
    mgr.commit_slot(s_dup, 10, [10, 11])
    assert mgr.stats()["free_blocks"] == 1
    print(f"  [PASS] LRU eviction, MRU promotion, collision guard, pin protection, dedup! Stats={mgr.stats()}")


if __name__ == "__main__":
    test_shm_pool_dma_and_cleanup()
    test_l2_manager_lru_and_pinning()
    print("\nALL STEP 2 UNIT TESTS PASSED!")
