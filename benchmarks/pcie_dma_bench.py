"""
M0 Hardware Microbenchmark: 4x A800 PCIe Gen4 x16 & /dev/shm Pinned DMA Profiling.

Measures:
1. Single-GPU H2D / D2H bandwidth across Host memory types:
   - Pageable host tensor
   - PyTorch pinned memory (cudaHostAlloc)
   - /dev/shm mmap (unpinned, pageable)
   - /dev/shm mmap + cudaHostRegister (zero-copy cross-process pinned pool prototype)
2. Transfer granularity sweep (aligned to Qwen3-14B BF16 KV cache):
   - 1 MB   (1 layer x 1 block of 256 tokens)
   - 4 MB   (4 layers x 1 block)
   - 40 MB  (40 layers x 1 block = full block)
   - 640 MB (40 layers x 16 blocks = 4096-token prompt)
3. Multi-GPU concurrent aggregate bandwidth (1 / 2 / 4 GPUs D2H, H2D, 1P3D, 2P2D)
4. Compute-DMA Overlap verification (GEMM on compute_stream || D2H on copy_stream)
"""

import ctypes
import glob
import os
import time
from multiprocessing.shared_memory import SharedMemory

import numpy as np
import torch


def load_cudart() -> ctypes.CDLL:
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
            return lib
        except OSError:
            continue
    raise RuntimeError("Could not load libcudart.so")


CUDART = load_cudart()


class ShmPinnedBuffer:
    """Zero-copy /dev/shm SharedMemory buffer optionally registered with cudaHostRegister."""

    def __init__(self, size_bytes: int, pin: bool = True, name_prefix: str = "nanovllm_bench"):
        self.size_bytes = size_bytes
        self.pin = pin
        self.shm = SharedMemory(create=True, size=size_bytes, name=f"{name_prefix}_{os.getpid()}_{time.time_ns()}")
        # Touch pages to fault them in physically before registration / measurement
        arr = np.ndarray((size_bytes,), dtype=np.uint8, buffer=self.shm.buf)
        arr[::4096] = 1
        self.ptr = arr.ctypes.data
        self._registered = False
        if self.pin:
            err = CUDART.cudaHostRegister(ctypes.c_void_p(self.ptr), ctypes.c_size_t(size_bytes), 0)
            if err != 0:
                self.close()
                raise RuntimeError(f"cudaHostRegister failed with CUDA error {err}")
            self._registered = True
        self.tensor = torch.from_numpy(arr)

    def close(self):
        if hasattr(self, "tensor"):
            del self.tensor
        if self._registered:
            CUDART.cudaHostUnregister(ctypes.c_void_p(self.ptr))
            self._registered = False
        if hasattr(self, "shm") and self.shm is not None:
            self.shm.close()
            try:
                self.shm.unlink()
            except FileNotFoundError:
                pass
            self.shm = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


def measure_transfer(src: torch.Tensor, dst: torch.Tensor, device: int, iters: int = 20, warmup: int = 5) -> float:
    """Returns bandwidth in GB/s (1e9 bytes/s)."""
    torch.cuda.set_device(device)
    stream = torch.cuda.Stream(device=device)
    nbytes = src.numel() * src.element_size()
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            dst.copy_(src, non_blocking=True)
    stream.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    with torch.cuda.stream(stream):
        start.record(stream)
        for _ in range(iters):
            dst.copy_(src, non_blocking=True)
        end.record(stream)
    stream.synchronize()
    ms = start.elapsed_time(end) / iters
    return (nbytes / 1e9) / (ms / 1e3), ms


def bench_memory_types(size_mb: int = 256):
    print(f"\n=== [Exp A] Single-GPU (GPU 0) H2D / D2H Bandwidth ({size_mb} MB) ===")
    nbytes = size_mb * 1024 * 1024
    gpu_buf = torch.empty(nbytes, dtype=torch.uint8, device="cuda:0")

    cases = []

    # 1. Pageable
    host_pageable = torch.ones(nbytes, dtype=torch.uint8, pin_memory=False)
    h2d_bw, h2d_ms = measure_transfer(host_pageable, gpu_buf, 0)
    d2h_bw, d2h_ms = measure_transfer(gpu_buf, host_pageable, 0)
    cases.append(("Pageable (malloc)", h2d_bw, h2d_ms, d2h_bw, d2h_ms))
    del host_pageable

    # 2. PyTorch Pinned
    host_pinned = torch.ones(nbytes, dtype=torch.uint8, pin_memory=True)
    h2d_bw, h2d_ms = measure_transfer(host_pinned, gpu_buf, 0)
    d2h_bw, d2h_ms = measure_transfer(gpu_buf, host_pinned, 0)
    cases.append(("PyTorch Pinned (cudaHostAlloc)", h2d_bw, h2d_ms, d2h_bw, d2h_ms))
    del host_pinned

    # 3. /dev/shm Unpinned
    with ShmPinnedBuffer(nbytes, pin=False, name_prefix="bench_unpin") as shm_buf:
        h2d_bw, h2d_ms = measure_transfer(shm_buf.tensor, gpu_buf, 0)
        d2h_bw, d2h_ms = measure_transfer(gpu_buf, shm_buf.tensor, 0)
        cases.append(("/dev/shm mmap (UNPINNED)", h2d_bw, h2d_ms, d2h_bw, d2h_ms))

    # 4. /dev/shm + cudaHostRegister
    with ShmPinnedBuffer(nbytes, pin=True, name_prefix="bench_pin") as shm_buf:
        h2d_bw, h2d_ms = measure_transfer(shm_buf.tensor, gpu_buf, 0)
        d2h_bw, d2h_ms = measure_transfer(gpu_buf, shm_buf.tensor, 0)
        cases.append(("/dev/shm + cudaHostRegister", h2d_bw, h2d_ms, d2h_bw, d2h_ms))

    print(f"{'Host Memory Type':<34} | {'H2D GB/s':>10} {'(ms)':>8} | {'D2H GB/s':>10} {'(ms)':>8}")
    print("-" * 80)
    for name, h2d_bw, h2d_ms, d2h_bw, d2h_ms in cases:
        print(f"{name:<34} | {h2d_bw:>10.2f} {h2d_ms:>8.2f} | {d2h_bw:>10.2f} {d2h_ms:>8.2f}")


def bench_granularity():
    print("\n=== [Exp B] Transfer Granularity Sweep (/dev/shm + cudaHostRegister, Qwen3-14B KV sizes) ===")
    sizes_mb = [
        (1, "1 layer x 1 block (256 tok)"),
        (4, "4 layers x 1 block"),
        (10, "10 layers x 1 block"),
        (40, "40 layers x 1 block (full block)"),
        (160, "40 layers x 4 blocks (1K prompt)"),
        (640, "40 layers x 16 blocks (4K prompt)"),
    ]
    print(f"{'Size':>7} {'Meaning':<34} | {'H2D GB/s':>9} {'(ms)':>8} | {'D2H GB/s':>9} {'(ms)':>8}")
    print("-" * 86)
    for mb, desc in sizes_mb:
        nbytes = mb * 1024 * 1024
        gpu_buf = torch.empty(nbytes, dtype=torch.uint8, device="cuda:0")
        iters = 100 if mb <= 4 else (30 if mb <= 40 else 10)
        with ShmPinnedBuffer(nbytes, pin=True, name_prefix=f"bench_g{mb}") as shm_buf:
            h2d_bw, h2d_ms = measure_transfer(shm_buf.tensor, gpu_buf, 0, iters=iters)
            d2h_bw, d2h_ms = measure_transfer(gpu_buf, shm_buf.tensor, 0, iters=iters)
        del gpu_buf
        print(f"{mb:>5}MB {desc:<34} | {h2d_bw:>9.2f} {h2d_ms:>8.3f} | {d2h_bw:>9.2f} {d2h_ms:>8.3f}")


def run_multi_gpu_pattern(pattern: dict[int, str], size_mb: int = 256, iters: int = 20, warmup: int = 5):
    """pattern maps gpu_id -> 'H2D' or 'D2H'."""
    nbytes = size_mb * 1024 * 1024
    gpu_ids = sorted(pattern.keys())
    shm_bufs = {g: ShmPinnedBuffer(nbytes, pin=True, name_prefix=f"bench_m{g}") for g in gpu_ids}
    gpu_bufs = {g: torch.empty(nbytes, dtype=torch.uint8, device=f"cuda:{g}") for g in gpu_ids}
    streams = {g: torch.cuda.Stream(device=g) for g in gpu_ids}

    try:
        # Warmup
        for _ in range(warmup):
            for g in gpu_ids:
                with torch.cuda.stream(streams[g]):
                    if pattern[g] == "H2D":
                        gpu_bufs[g].copy_(shm_bufs[g].tensor, non_blocking=True)
                    else:
                        shm_bufs[g].tensor.copy_(gpu_bufs[g], non_blocking=True)
        for g in gpu_ids:
            streams[g].synchronize()

        # Timed concurrent execution using wall clock synchronized across all active GPUs
        t0 = time.perf_counter()
        for _ in range(iters):
            for g in gpu_ids:
                with torch.cuda.stream(streams[g]):
                    if pattern[g] == "H2D":
                        gpu_bufs[g].copy_(shm_bufs[g].tensor, non_blocking=True)
                    else:
                        shm_bufs[g].tensor.copy_(gpu_bufs[g], non_blocking=True)
        for g in gpu_ids:
            streams[g].synchronize()
        elapsed = (time.perf_counter() - t0) / iters

        per_gpu_bw = (nbytes / 1e9) / elapsed
        agg_bw = per_gpu_bw * len(gpu_ids)
        return per_gpu_bw, agg_bw, elapsed * 1e3
    finally:
        for b in shm_bufs.values():
            b.close()
        del gpu_bufs


def bench_multi_gpu(size_mb: int = 256):
    num_gpus = torch.cuda.device_count()
    print(f"\n=== [Exp C] Multi-GPU Concurrent PCIe Bandwidth ({num_gpus} GPUs, {size_mb} MB/GPU, /dev/shm Pinned) ===")
    configs = [
        ("1 GPU  D2H", {0: "D2H"}),
        ("2 GPUs D2H", {0: "D2H", 1: "D2H"}),
        ("4 GPUs D2H (all write SHM)", {0: "D2H", 1: "D2H", 2: "D2H", 3: "D2H"}),
        ("1 GPU  H2D", {0: "H2D"}),
        ("2 GPUs H2D", {0: "H2D", 1: "H2D"}),
        ("4 GPUs H2D (all read  SHM)", {0: "H2D", 1: "H2D", 2: "H2D", 3: "H2D"}),
        ("1P3D (GPU0 D2H + GPU1-3 H2D)", {0: "D2H", 1: "H2D", 2: "H2D", 3: "H2D"}),
        ("2P2D (GPU0-1 D2H + GPU2-3 H2D)", {0: "D2H", 1: "D2H", 2: "H2D", 3: "H2D"}),
    ]
    print(f"{'Concurrency Pattern':<34} | {'Avg/GPU GB/s':>12} | {'Aggregate GB/s':>14} | {'Iter (ms)':>9}")
    print("-" * 78)
    for label, pat in configs:
        if any(g >= num_gpus for g in pat):
            continue
        per_bw, agg_bw, ms = run_multi_gpu_pattern(pat, size_mb=size_mb)
        print(f"{label:<34} | {per_bw:>12.2f} | {agg_bw:>14.2f} | {ms:>9.2f}")


def bench_compute_dma_overlap():
    """
    Simulate Qwen3-14B Prefill (seq_len=2048, hidden=5120, 40 layers):
    Each layer does ~MLP+Attn GEMM equivalent compute while asynchronously D2H copying
    previous layer's KV cache (8 MB for 2048 tokens of 1 layer: 2*2048*8*128*2B = 8 MB).
    """
    print("\n=== [Exp D] Layer-wise Compute-DMA Overlap (Simulating Qwen3-14B 2K-tok Prefill, 40 layers) ===")
    torch.cuda.set_device(0)
    num_layers = 40
    # 1 layer KV for 2048 tokens = 2 * 2048 * 8 * 128 * 2B = 8 MB
    kv_layer_bytes = 8 * 1024 * 1024
    # Simulate 1 layer dense compute: [2048, 5120] @ [5120, 17408] (~365 GFLOPs, ~1.4 ms on A800)
    a = torch.randn(2048, 5120, dtype=torch.bfloat16, device="cuda:0")
    w = torch.randn(5120, 17408, dtype=torch.bfloat16, device="cuda:0")
    kv_gpu = [torch.empty(kv_layer_bytes, dtype=torch.uint8, device="cuda:0") for _ in range(num_layers)]

    compute_stream = torch.cuda.Stream(device=0)
    copy_stream = torch.cuda.Stream(device=0)

    with ShmPinnedBuffer(kv_layer_bytes * num_layers, pin=True, name_prefix="bench_ovlp") as shm_buf:
        kv_host = [shm_buf.tensor[i * kv_layer_bytes : (i + 1) * kv_layer_bytes] for i in range(num_layers)]

        # Warmup
        for _ in range(3):
            _ = a @ w
            kv_host[0].copy_(kv_gpu[0], non_blocking=True)
        torch.cuda.synchronize()

        # 1. Compute only
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(compute_stream):
            s.record(compute_stream)
            for _ in range(num_layers):
                _ = a @ w
            e.record(compute_stream)
        compute_stream.synchronize()
        t_compute = s.elapsed_time(e)

        # 2. DMA only (40 x 8MB = 320MB)
        with torch.cuda.stream(copy_stream):
            s.record(copy_stream)
            for i in range(num_layers):
                kv_host[i].copy_(kv_gpu[i], non_blocking=True)
            e.record(copy_stream)
        copy_stream.synchronize()
        t_dma = s.elapsed_time(e)

        # 3. Serial (Compute + DMA on same stream)
        with torch.cuda.stream(compute_stream):
            s.record(compute_stream)
            for i in range(num_layers):
                _ = a @ w
                kv_host[i].copy_(kv_gpu[i], non_blocking=True)
            e.record(compute_stream)
        compute_stream.synchronize()
        t_serial = s.elapsed_time(e)

        # 4. Overlapped (Layer-wise event sync: compute layer i -> copy_stream D2H layer i while computing layer i+1)
        layer_events = [torch.cuda.Event() for _ in range(num_layers)]
        t0 = time.perf_counter()
        with torch.cuda.stream(compute_stream):
            for i in range(num_layers):
                _ = a @ w
                layer_events[i].record(compute_stream)
                with torch.cuda.stream(copy_stream):
                    copy_stream.wait_event(layer_events[i])
                    kv_host[i].copy_(kv_gpu[i], non_blocking=True)
        compute_stream.synchronize()
        copy_stream.synchronize()
        t_overlap = (time.perf_counter() - t0) * 1e3

        overhead_serial = t_serial - t_compute
        overhead_overlap = max(0.0, t_overlap - t_compute)
        hidden_pct = (1.0 - overhead_overlap / t_dma) * 100.0 if t_dma > 0 else 0.0

        print(f"Compute Only (40 layers):       {t_compute:7.2f} ms")
        print(f"DMA Only     (320 MB D2H):      {t_dma:7.2f} ms  ({320 / 1e3 / (t_dma / 1e3):.2f} GB/s)")
        print(f"Serial       (Compute + DMA):   {t_serial:7.2f} ms  (extra +{overhead_serial:.2f} ms)")
        print(f"Layer-wise Overlap (2 streams): {t_overlap:7.2f} ms  (extra +{overhead_overlap:.2f} ms, DMA hidden: {hidden_pct:.1f}%)")


if __name__ == "__main__":
    print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, GPUs: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    bench_memory_types(size_mb=256)
    bench_granularity()
    bench_multi_gpu(size_mb=256)
    bench_compute_dma_overlap()
