import os
from dataclasses import dataclass
from transformers import AutoConfig


@dataclass(slots=True)
class Config:
    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1
    enable_l2_kvcache: bool = False
    l2_kvcache_size_gb: float = 16.0
    l2_shm_name: str | None = None
    l2_async_offload: bool = True
    l2_num_blocks: int = 0
    # M2 Disaggregated Prefill-Decode (xPyD) settings
    pd_role: str = "colocated"              # "colocated" | "prefill" | "decode"
    pd_shm_name: str | None = None          # P-Worker's outgoing /dev/shm pool name (create=True)
    pd_transfer_gb: float = 12.0            # Outgoing /dev/shm pool size per P-Worker
    pd_remote_shms: dict[int, tuple[str, int]] | None = None  # D-Worker: p_id -> (shm_name, num_blocks)
    pd_num_transfer_blocks: int = 0         # Populated by P-Worker ModelRunner
    dist_port: int = 2333                   # Unique port per independent TP=1 worker process

    def __post_init__(self):
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
