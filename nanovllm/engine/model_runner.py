from collections import deque
import pickle
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.kv_offload import KVTransferPlan, ShmPinnedKVPool
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.layers.sampler import Sampler
from nanovllm.utils.context import set_context, get_context, reset_context
from nanovllm.utils.loader import load_model


class ModelRunner:

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event

        dist.init_process_group("nccl", f"tcp://localhost:{config.dist_port}", world_size=self.world_size, rank=rank)
        torch.cuda.set_device(rank)
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(hf_config.dtype)
        torch.set_default_device("cuda")
        self.model = Qwen3ForCausalLM(hf_config)
        load_model(self.model, config.model)
        self.sampler = Sampler()
        self.l2_pool: ShmPinnedKVPool | None = None
        self.remote_kv_pools: dict[int, ShmPinnedKVPool] = {}
        self._paced_h2d_queue: deque = deque()
        self.copy_stream: torch.cuda.Stream | None = None
        self.layer_events: list[torch.cuda.Event] = []
        self.warmup_model()
        self.allocate_kv_cache()
        if not self.enforce_eager and config.pd_role != "prefill":
            self.capture_cudagraph()
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)
        if config.pd_role == "prefill":
            self.allocate_pd_prefill_pool()
        elif config.pd_role == "decode":
            self.attach_pd_remote_pools()
        elif config.enable_l2_kvcache:
            self.allocate_l2_kv_cache()

        if self.world_size > 1:
            if rank == 0:
                self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)
                dist.barrier()
            else:
                dist.barrier()
                self.shm = SharedMemory(name="nanovllm")
                self.loop()

    def exit(self):
        torch.cuda.synchronize()
        if self.l2_pool is not None:
            self.l2_pool.close()
            self.l2_pool = None
        for pool in self.remote_kv_pools.values():
            pool.close()
        self.remote_kv_pools.clear()
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()
        if not self.enforce_eager and hasattr(self, "graphs"):
            del self.graphs, self.graph_pool
        torch.cuda.synchronize()
        dist.destroy_process_group()

    def loop(self):
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        assert self.world_size > 1 and self.rank > 0
        self.event.wait()
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()
        return method_name, args

    def write_shm(self, method_name, *args):
        assert self.world_size > 1 and self.rank == 0
        data = pickle.dumps([method_name, *args])
        n = len(data)
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4:n+4] = data
        for event in self.event:
            event.set()

    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        return method(*args)

    def warmup_model(self):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        seq_len = min(max_num_batched_tokens, max_model_len)
        num_seqs = min(max_num_batched_tokens // seq_len, self.config.max_num_seqs)
        seqs = [Sequence([0] * seq_len) for _ in range(num_seqs)]
        for seq in seqs:
            seq.num_scheduled_tokens = seq_len
        self.run(seqs, True)
        torch.cuda.empty_cache()

    def allocate_kv_cache(self):
        config = self.config
        hf_config = config.hf_config
        free, total = torch.cuda.mem_get_info()
        used = total - free
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
        block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_dim * hf_config.dtype.itemsize
        config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
        assert config.num_kvcache_blocks > 0
        # Block-First layout: [num_blocks, num_layers, 2, block_size, num_kv_heads, head_dim]
        # Makes each full block (all layers K+V) contiguous for single-DMA H2D/D2H,
        # and each (block, layer) K+V contiguous for layer-wise async offload.
        self.kv_cache = torch.empty(config.num_kvcache_blocks, hf_config.num_hidden_layers, 2, self.block_size, num_kv_heads, head_dim)
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.layer_id = layer_id
                module.k_cache = self.kv_cache[:, layer_id, 0]
                module.v_cache = self.kv_cache[:, layer_id, 1]
                layer_id += 1

    def allocate_l2_kv_cache(self):
        config = self.config
        hf_config = config.hf_config
        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
        shm_name = f"{config.l2_shm_name}_r{self.rank}" if config.l2_shm_name else None
        self.l2_pool = ShmPinnedKVPool.from_size_gb(
            size_gb=config.l2_kvcache_size_gb,
            num_layers=hf_config.num_hidden_layers,
            block_size=self.block_size,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=hf_config.dtype,
            shm_name=shm_name,
            create=True,
            pin_memory=True,
        )
        config.l2_num_blocks = self.l2_pool.num_blocks
        self.copy_stream = torch.cuda.Stream(device=self.rank)
        self.layer_events = [torch.cuda.Event() for _ in range(hf_config.num_hidden_layers)]

    def allocate_pd_prefill_pool(self):
        """M2 P-Worker: allocate outgoing /dev/shm pinned KV transfer pool + dual-stream events."""
        config = self.config
        hf_config = config.hf_config
        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
        self.l2_pool = ShmPinnedKVPool.from_size_gb(
            size_gb=config.pd_transfer_gb,
            num_layers=hf_config.num_hidden_layers,
            block_size=self.block_size,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=hf_config.dtype,
            shm_name=config.pd_shm_name,
            create=True,
            pin_memory=True,
        )
        config.pd_shm_name = self.l2_pool.shm_name
        config.pd_num_transfer_blocks = self.l2_pool.num_blocks
        self.copy_stream = torch.cuda.Stream(device=self.rank)
        self.layer_events = [torch.cuda.Event() for _ in range(hf_config.num_hidden_layers)]

    def attach_pd_remote_pools(self):
        """M2 D-Worker: zero-copy attach (create=False) to all P-Workers' /dev/shm pinned pools."""
        config = self.config
        hf_config = config.hf_config
        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
        assert config.pd_remote_shms, "pd_remote_shms must be provided for pd_role='decode'"
        for p_id, (shm_name, num_blocks) in config.pd_remote_shms.items():
            self.remote_kv_pools[p_id] = ShmPinnedKVPool(
                num_blocks=num_blocks,
                num_layers=hf_config.num_hidden_layers,
                block_size=self.block_size,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                dtype=hf_config.dtype,
                shm_name=shm_name,
                create=False,
                pin_memory=True,
            )
        self.copy_stream = torch.cuda.Stream(device=self.rank)

    def start_async_kv_ingest(
        self,
        p_worker_id: int,
        shm_slot_ids: list[int],
        hbm_block_ids: list[int],
    ) -> torch.cuda.Event:
        """M2 D-Worker: asynchronously H2D copy KV blocks from P's /dev/shm pool on copy_stream."""
        pool = self.remote_kv_pools[p_worker_id]
        with torch.cuda.stream(self.copy_stream):
            for shm_slot, hbm_id in zip(shm_slot_ids, hbm_block_ids):
                self.kv_cache[hbm_id].copy_(pool.block_view(shm_slot), non_blocking=True)
        ev = torch.cuda.Event()
        ev.record(self.copy_stream)
        return ev

    def enqueue_paced_kv_ingest(self, pending):
        """Queue a PendingIngest for Post-Graph-Launch Paced H2D (prevents H2D Copy Engine HoL blocking)."""
        self._paced_h2d_queue.append([pending, 0])

    def dispatch_paced_kv_ingest(self, max_blocks: int = 8):
        """
        Dispatch up to `max_blocks` (default 8 x 40 MiB = 320 MiB ≈ 12.8 ms < 18.8 ms Decode step)
        on `copy_stream` AFTER prepare_decode() + graph.replay() have been submitted and BEFORE
        sampler.tolist() synchronizes CPU. Guarantees ~100% H2D-Decode overlap and 0 Copy Engine HoL.
        """
        budget = max_blocks
        with torch.cuda.stream(self.copy_stream):
            while self._paced_h2d_queue and budget > 0:
                entry = self._paced_h2d_queue[0]
                pending, idx = entry
                meta = pending.meta
                pool = self.remote_kv_pools[meta.p_worker_id]
                total = len(pending.hbm_block_ids)
                end_idx = min(total, idx + budget)
                for i in range(idx, end_idx):
                    self.kv_cache[pending.hbm_block_ids[i]].copy_(
                        pool.block_view(meta.shm_slot_ids[i]), non_blocking=True
                    )
                budget -= end_idx - idx
                entry[1] = end_idx
                if end_idx >= total:
                    ev = torch.cuda.Event()
                    ev.record(self.copy_stream)
                    pending.h2d_event = ev
                    self._paced_h2d_queue.popleft()

    def flush_paced_kv_ingest(self):
        """Immediately enqueue all remaining paced H2D blocks (called when D-Worker drains to idle)."""
        if self._paced_h2d_queue:
            self.dispatch_paced_kv_ingest(max_blocks=10**9)

    def prepare_block_tables(self, seqs: list[Sequence]):
        max_len = max(len(seq.block_table) for seq in seqs)
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        return block_tables

    def prepare_prefill(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []
        block_tables = None
        for seq in seqs:
            start = seq.num_cached_tokens
            seqlen_q = seq.num_scheduled_tokens
            end = start + seqlen_q
            seqlen_k = end
            input_ids.extend(seq[start:end])
            positions.extend(range(start, end))
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            if not seq.block_table:    # warmup
                continue
            start_block = start // self.block_size
            end_block = (end + self.block_size - 1) // self.block_size
            for i in range(start_block, end_block):
                slot_start = seq.block_table[i] * self.block_size
                if i == start_block:
                    slot_start += start % self.block_size
                if i != end_block - 1:
                    slot_end = seq.block_table[i] * self.block_size + self.block_size
                else:
                    slot_end = seq.block_table[i] * self.block_size + end - i * self.block_size
                slot_mapping.extend(range(slot_start, slot_end))
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:    # prefix cache
            block_tables = self.prepare_block_tables(seqs)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables)
        return input_ids, positions

    def prepare_decode(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []
        for seq in seqs:
            input_ids.append(seq.last_token)
            positions.append(len(seq) - 1)
            context_lens.append(len(seq))
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens  - 1)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        block_tables = self.prepare_block_tables(seqs)
        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)
        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence]):
        temperatures = [seq.temperature for seq in seqs]
        temperatures = torch.tensor(temperatures, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        return temperatures

    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
            return self.model.compute_logits(self.model(input_ids, positions))
        else:
            bs = input_ids.size(0)
            context = get_context()
            graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
            graph_vars = self.graph_vars
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
            graph_vars["slot_mapping"].fill_(-1)
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"].zero_()
            graph_vars["context_lens"][:bs] = context.context_lens
            graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
            graph.replay()
            return self.model.compute_logits(graph_vars["outputs"][:bs])

    def run(
        self,
        seqs: list[Sequence],
        is_prefill: bool,
        transfer_plan: KVTransferPlan | None = None,
    ) -> list[int]:
        use_async = self.config.l2_async_offload and self.copy_stream is not None
        compute_stream = torch.cuda.current_stream()

        # 1. H2D Reload (L2 -> L1) before Layer 0
        if transfer_plan is not None and transfer_plan.h2d_ops and self.l2_pool is not None:
            if use_async:
                # Dedicated copy_stream guarantees FIFO after any prior D2H; GPU-side wait_event avoids CPU stall
                with torch.cuda.stream(self.copy_stream):
                    for l2_slot_id, hbm_block_id in transfer_plan.h2d_ops:
                        self.kv_cache[hbm_block_id].copy_(self.l2_pool.block_view(l2_slot_id), non_blocking=True)
                h2d_done = torch.cuda.Event()
                h2d_done.record(self.copy_stream)
                compute_stream.wait_event(h2d_done)
                transfer_plan.h2d_event = h2d_done
            else:
                for l2_slot_id, hbm_block_id in transfer_plan.h2d_ops:
                    self.kv_cache[hbm_block_id].copy_(self.l2_pool.block_view(l2_slot_id), non_blocking=True)

        input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None

        # 2. Wire V2 Layer-wise Async D2H Callback (Prefill only -> zero impact on Decode CUDA Graph!)
        async_d2h = (
            use_async
            and is_prefill
            and transfer_plan is not None
            and bool(transfer_plan.d2h_ops)
            and self.l2_pool is not None
        )
        if async_d2h:
            d2h_ops = transfer_plan.d2h_ops
            l2_pool = self.l2_pool
            kv_cache = self.kv_cache
            copy_stream = self.copy_stream
            layer_events = self.layer_events

            def _layer_offload_cb(layer_id: int):
                ev = layer_events[layer_id]
                ev.record(compute_stream)
                with torch.cuda.stream(copy_stream):
                    copy_stream.wait_event(ev)
                    for hbm_block_id, l2_slot_id in d2h_ops:
                        l2_pool.layer_view(l2_slot_id, layer_id).copy_(
                            kv_cache[hbm_block_id, layer_id], non_blocking=True
                        )

            get_context().layer_offload_cb = _layer_offload_cb

        logits = self.run_model(input_ids, positions, is_prefill)

        # 3. Record D2H completion event (V2 Async) OR execute V1 Sync post-forward D2H
        if async_d2h:
            d2h_done = torch.cuda.Event()
            d2h_done.record(self.copy_stream)
            transfer_plan.d2h_event = d2h_done
        elif transfer_plan is not None and transfer_plan.d2h_ops and self.l2_pool is not None:
            for hbm_block_id, l2_slot_id in transfer_plan.d2h_ops:
                self.l2_pool.block_view(l2_slot_id).copy_(self.kv_cache[hbm_block_id], non_blocking=True)

        sample_tokens = self.sampler(logits, temperatures) if self.rank == 0 else None
        if not is_prefill and self._paced_h2d_queue:
            self.dispatch_paced_kv_ingest(max_blocks=8)
        token_ids = sample_tokens.tolist() if self.rank == 0 else None
        if not async_d2h and transfer_plan is not None and transfer_plan.d2h_ops and self.l2_pool is not None:
            torch.cuda.synchronize()
        reset_context()
        return token_ids

    @torch.inference_mode()
    def capture_cudagraph(self):
        config = self.config
        hf_config = config.hf_config
        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)
        self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
        self.graphs = {}
        self.graph_pool = None

        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # warmup
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # capture
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )
