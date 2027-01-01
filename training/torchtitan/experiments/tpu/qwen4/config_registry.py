"""Qwen4-35B-A3B training benchmark recipes for TPU v7x-8 (Ironwood 2x2x2)."""

from __future__ import annotations

import dataclasses

from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.components.optim import Optim
from torchtitan.components.optim.lr_scheduler import LRSchedulersContainer
from torchtitan.components.optim.optimizer import default_adamw
from torchtitan.config.configs import CommConfig, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_checkpoint import FullAC
from torchtitan.experiments.tpu import tpu_flags
from torchtitan.experiments.tpu.components import expert_parallel
from torchtitan.experiments.tpu.components.datasets import c4_test_dataloader
from torchtitan.experiments.tpu.components.grouped_experts import TpuGroupedExperts
from torchtitan.experiments.tpu.graph_trainer.config import (
    GraphSplitterConfig,
    TpuGraphTrainerCompileConfig,
)
from torchtitan.experiments.tpu.graph_trainer.tpu_graph_trainer import (
    TpuGraphTrainer,
)
from torchtitan.experiments.tpu.qwen3_5.config_registry import (
    _TPU_MOE_CONVERTERS,
    _enable_pallas_cross_entropy,
    _no_gated_delta_document_resets,
    _use_tokamax_gated_delta,
    _use_tpu_moe_kernels,
)
from torchtitan.experiments.tpu.qwen4 import model_registry as qwen4_model_registry
from torchtitan.experiments.tpu.tpu_job_config import (
    SplashAttentionKernelConfig,
    TPUConfig,
    TPUTrainerConfig,
)
from torchtitan.observability.metrics import MetricsProcessor


def _build_qwen4_base(
    *,
    seq_len: int = 4096,
    local_batch_seqs: int = 4,
    mixed_precision_reduce: str = "float32",
    dtype: str = "float32",
    mixed_precision_param: str = "bfloat16",
    layers_per_executable: int = 2,
    memory_policy: str = "tpu_selective",
    frozen_ple: bool = True,
    enable_ple: bool = True,
    use_fused_hc: bool = False,
    use_pallas_hc: bool = False,
    exclude_ple_from_fsdp: bool = False,
    enable_tpu_topo_mesh: bool = True,
    tile_m: int = 512,
) -> TpuGraphTrainer.Config:
  from torchtitan.experiments.tpu.graph_trainer.qwen4 import (
      TpuGraphTrainerQwen4Model,
      model_registry as gt_model_registry,
  )

  model_cfg = qwen4_model_registry(
      "35B-A3B",
      converters=_TPU_MOE_CONVERTERS,
      ple_num_shards=16,
      frozen_ple=frozen_ple,
      enable_ple=enable_ple,
      use_fused_hc=use_fused_hc,
      use_pallas_hc=use_pallas_hc,
      exclude_ple_from_fsdp=exclude_ple_from_fsdp,
  )
  base_cfg = TPUTrainerConfig(
      loss=CrossEntropyLoss.Config(),
      hf_assets_path="./tests/assets/tokenizer",
      metrics=MetricsProcessor.Config(log_freq=5),
      model=model_cfg,
      optim=Optim.Config(
          optimizer=default_adamw(lr=3e-4, implementation="fused"),
          lr_scheduler=LRSchedulersContainer.Config(
              warmup_steps=200,
              decay_ratio=0.8,
              decay_type="cosine",
              min_lr_factor=0.1,
          ),
      ),
      training=TrainingConfig(
          num_tokens_per_microbatch_per_dp_rank=local_batch_seqs * seq_len,
          max_context_length=seq_len,
          steps=20,
          dtype=dtype,
          mixed_precision_param=mixed_precision_param,
          mixed_precision_reduce=mixed_precision_reduce,
      ),
      dataloader=c4_test_dataloader(),
      parallelism=ParallelismConfig(
          data_parallel_replicate_degree=1,
          data_parallel_shard_degree=-1,
          tensor_parallel_degree=1,
          pipeline_parallel_degree=1,
          context_parallel_degree=1,
          expert_parallel_degree=1,
          fsdp_reshard_after_forward="always",
          use_simple_fsdp=True,
          enable_tpu_topo_mesh=enable_tpu_topo_mesh,
      ),
      comm=CommConfig(train_timeout_seconds=600),
      activation_checkpoint=FullAC.Config(preserve_rng_state=False),
      compile=None,
      validator=None,
      splash_attention_kernel=SplashAttentionKernelConfig(
          use_splash_attention_kernel=True,
          sa_block_q=1024,
          sa_block_kv=1024,
          sa_block_dkv=1024,
          sa_block_kv_compute=512,
          sa_block_q_dkv=1024,
          sa_block_kv_dkv=1024,
          sa_block_kv_dkv_compute=512,
          sa_block_q_dq=1024,
          sa_block_kv_dq=1024,
      ),
      libtpu_init_flags=tpu_flags.merge_flags(
          {"xla_tpu_scoped_vmem_limit_kib": 65472},
          tpu_flags.TPU7X_THROUGHPUT_P_STATE,
          tpu_flags.SPARSECORE_LATENCY_HIDING_SCHEDULER,
          tpu_flags.SPARSECORE_ASYNC_ALL_GATHER,
          tpu_flags.DUAL_SPARSECORE_REDUCE_SCATTER,
      ),
      xla_flags=tpu_flags.merge_flags(xla_enable_hlo_sharding_v3=False),
      tpu_config=TPUConfig(
          enable_amp=False,
          enable_mfu_benchmark=False,
      ),
  )

  _use_tokamax_gated_delta(base_cfg)
  _no_gated_delta_document_resets(base_cfg)
  _enable_pallas_cross_entropy(
      base_cfg, b_block_size=1024, h_block_size=2048, v_block_size=640
  )
  _use_tpu_moe_kernels(base_cfg, tile_m=tile_m)

  # Convert to TpuGraphTrainer.Config while preserving all customized Qwen4 fields.
  cfg = TpuGraphTrainer.Config.from_tpu_trainer_config(
      base_cfg, gt_model_registry
  )
  cfg.model = TpuGraphTrainerQwen4Model.Config(
      **{
          f.name: getattr(base_cfg.model, f.name)
          for f in dataclasses.fields(base_cfg.model)
      }
  )
  cfg.parallelism.fsdp_reshard_after_forward = "always"
  cfg.compile = TpuGraphTrainerCompileConfig(
      enable=True,
      components=["model"],
      mode="aot_fx_trace",
      memory_policy=memory_policy,
      save_regions=("moe.routing", "attention.inner_attention") if memory_policy in ("tpu_selective", "tpu_selective_and_offload") else (),
      optimizer_compile="eager",
      compile_grad_norm=True,
      enable_remat_barriers=False,
      fsdp_barrier_policy="none",
      graph_split=GraphSplitterConfig(
          enabled=True,
          forward_layers_per_executable=layers_per_executable,
          forward_isolate_prefix=True,
          backward_partition_mode="fsdp_pipeline",
          backward_layers_per_executable=layers_per_executable,
      ),
  )
  cfg.optim.optimizer.implementation = "fused"
  return cfg


def qwen4_35b_a3b_baseline() -> TpuGraphTrainer.Config:
  """SimpleFSDP EP=1, S=4096 b=4 (16K tok/TC), FP32-red, BF16, SAC."""
  return _build_qwen4_base(
      seq_len=4096, local_batch_seqs=4, mixed_precision_reduce="float32"
  )


def qwen4_35b_a3b_bf16red_32k() -> TpuGraphTrainer.Config:
  """SimpleFSDP EP=1, S=4096 b=8 (32K tok/TC), BF16-red, Full-AC."""
  return _build_qwen4_base(
      seq_len=4096,
      local_batch_seqs=8,
      mixed_precision_reduce="bfloat16",
      dtype="bfloat16",
      memory_policy="full",
  )


def qwen4_35b_a3b_bf16red_sac() -> TpuGraphTrainer.Config:
  """SimpleFSDP EP=1, S=4096 b=4 (16K tok/TC), BF16-red, SAC."""
  return _build_qwen4_base(
      seq_len=4096,
      local_batch_seqs=4,
      mixed_precision_reduce="bfloat16",
      dtype="bfloat16",
      memory_policy="tpu_selective",
  )


def qwen4_35b_a3b_ep8_bf16() -> TpuGraphTrainer.Config:
  """FSDP + EP=8 Ring-of-Experts, S=4096 b=4 (16K tok/TC), BF16-red."""
  cfg = _build_qwen4_base(
      seq_len=4096,
      local_batch_seqs=4,
      mixed_precision_reduce="bfloat16",
      dtype="bfloat16",
      memory_policy="tpu_selective",
  )
  expert_parallel.enable_expert_parallel(cfg, ep_degree=8)
  expert_parallel.tune_expert_parallel(cfg)
  cfg.tpu_config.ep_token_chunks = 4
  cfg.tpu_config.ep_roe_3d_tokens = True
  cfg.tpu_config.ep_chunk_dw_fp32 = False
  cfg.parallelism.enable_tpu_ep_topo_mesh = True
  return cfg


def qwen4_35b_a3b_ep4_bf16() -> TpuGraphTrainer.Config:
  """FSDP + EP=4 Ring-of-Experts, S=4096 b=4 (16K tok/TC), BF16-red."""
  cfg = _build_qwen4_base(
      seq_len=4096,
      local_batch_seqs=4,
      mixed_precision_reduce="bfloat16",
      dtype="bfloat16",
      memory_policy="tpu_selective",
  )
  expert_parallel.enable_expert_parallel(cfg, ep_degree=4)
  expert_parallel.tune_expert_parallel(cfg)
  cfg.tpu_config.ep_token_chunks = 4
  cfg.tpu_config.ep_roe_3d_tokens = True
  cfg.tpu_config.ep_chunk_dw_fp32 = False
  cfg.parallelism.enable_tpu_ep_topo_mesh = True
  return cfg


def qwen4_35b_a3b_fp8_experts() -> TpuGraphTrainer.Config:
  """SimpleFSDP EP=1 + Tokamax FP8 MoE experts, S=4096 b=4, BF16-red."""
  cfg = _build_qwen4_base(
      seq_len=4096,
      local_batch_seqs=4,
      mixed_precision_reduce="bfloat16",
      dtype="bfloat16",
      memory_policy="tpu_selective",
  )
  tiles = ((512, 512, 512), (512, 512, 512), (512, 512, 512))
  for _, experts, _, _ in cfg.model.traverse(TpuGroupedExperts.Config):
    experts.use_fp8_grouped_mm = True
    experts.fp8_w13_tilings = tiles
    experts.fp8_w2_tilings = tiles
  return cfg


def qwen4_35b_a3b_fused_hc_fp8() -> TpuGraphTrainer.Config:
  """Fused stream-factored HC + FP8 experts + BF16-red, S=4096 b=4."""
  cfg = _build_qwen4_base(
      seq_len=4096,
      local_batch_seqs=4,
      mixed_precision_reduce="bfloat16",
      dtype="bfloat16",
      memory_policy="tpu_selective",
      use_fused_hc=True,
  )
  tiles = ((512, 512, 512), (512, 512, 512), (512, 512, 512))
  for _, experts, _, _ in cfg.model.traverse(TpuGroupedExperts.Config):
    experts.use_fp8_grouped_mm = True
    experts.fp8_w13_tilings = tiles
    experts.fp8_w2_tilings = tiles
  return cfg


def qwen4_35b_a3b_8k_sac() -> TpuGraphTrainer.Config:
  """Roofline prime sweet spot S=8192 b=2 (16K tok/TC), BF16-red, SAC."""
  return _build_qwen4_base(
      seq_len=8192,
      local_batch_seqs=2,
      mixed_precision_reduce="bfloat16",
      dtype="bfloat16",
      memory_policy="tpu_selective",
      use_fused_hc=True,
  )


def qwen4_35b_a3b_16k_sac() -> TpuGraphTrainer.Config:
  """Long-context S=16384 b=1 (16K tok/TC), BF16-red, SAC."""
  return _build_qwen4_base(
      seq_len=16384,
      local_batch_seqs=1,
      mixed_precision_reduce="bfloat16",
      dtype="bfloat16",
      memory_policy="tpu_selective",
      use_fused_hc=True,
  )


def qwen4_35b_a3b_ep8_fp8() -> TpuGraphTrainer.Config:
  """FSDP+EP=8 Ring-of-Experts + Tokamax FP8 MoE + Fused HC + BF16-red."""
  cfg = _build_qwen4_base(
      seq_len=4096,
      local_batch_seqs=4,
      mixed_precision_reduce="bfloat16",
      dtype="bfloat16",
      memory_policy="tpu_selective",
      use_fused_hc=True,
  )
  expert_parallel.enable_expert_parallel(cfg, ep_degree=8)
  expert_parallel.tune_expert_parallel(cfg)
  cfg.tpu_config.ep_token_chunks = 4
  cfg.tpu_config.ep_roe_3d_tokens = True
  cfg.tpu_config.ep_chunk_dw_fp32 = False
  cfg.parallelism.enable_tpu_ep_topo_mesh = True
  tiles = ((512, 512, 512), (512, 512, 512), (512, 512, 512))
  for _, experts, _, _ in cfg.model.traverse(TpuGroupedExperts.Config):
    experts.use_fp8_grouped_mm = True
    experts.fp8_w13_tilings = tiles
    experts.fp8_w2_tilings = tiles
  return cfg


def qwen4_35b_a3b_ep8_fp8_32k() -> TpuGraphTrainer.Config:
  """FSDP+EP=8 + FP8 MoE + Fused HC + BF16-red at 32K tok/TC (b=8, Full-AC)."""
  cfg = _build_qwen4_base(
      seq_len=4096,
      local_batch_seqs=8,
      mixed_precision_reduce="bfloat16",
      dtype="bfloat16",
      memory_policy="full",
      use_fused_hc=True,
  )
  expert_parallel.enable_expert_parallel(cfg, ep_degree=8)
  expert_parallel.tune_expert_parallel(cfg)
  cfg.tpu_config.ep_token_chunks = 4
  cfg.tpu_config.ep_roe_3d_tokens = True
  cfg.tpu_config.ep_chunk_dw_fp32 = False
  cfg.parallelism.enable_tpu_ep_topo_mesh = True
  tiles = ((512, 512, 512), (512, 512, 512), (512, 512, 512))
  for _, experts, _, _ in cfg.model.traverse(TpuGroupedExperts.Config):
    experts.use_fp8_grouped_mm = True
    experts.fp8_w13_tilings = tiles
    experts.fp8_w2_tilings = tiles
  return cfg


def qwen4_35b_a3b_ep8_d2d_flip() -> TpuGraphTrainer.Config:
  """Ironwood D2D axis flip (EFSDP=2 on 600 GB/s intra-chip D2D, EP=8)."""
  cfg = qwen4_35b_a3b_ep8_fp8()
  cfg.parallelism.tpu_topo_mesh_shape = (2, 8)
  return cfg


def qwen4_35b_a3b_ple_trainable() -> TpuGraphTrainer.Config:
  """Trainable PLE ablation (BF16 weights/AdamW, dtype=bfloat16, exclude_ple_from_fsdp=False)."""
  return _build_qwen4_base(
      seq_len=4096,
      local_batch_seqs=4,
      mixed_precision_reduce="bfloat16",
      dtype="bfloat16",
      memory_policy="tpu_selective",
      frozen_ple=False,
      use_fused_hc=True,
  )


def qwen4_35b_a3b_8k_fp8() -> TpuGraphTrainer.Config:
  """Prime sweet spot S=8192 b=2 + EP=8 + FP8 MoE + Fused HC + BF16-red."""
  cfg = _build_qwen4_base(
      seq_len=8192,
      local_batch_seqs=2,
      mixed_precision_reduce="bfloat16",
      dtype="bfloat16",
      memory_policy="tpu_selective",
      use_fused_hc=True,
  )
  expert_parallel.enable_expert_parallel(cfg, ep_degree=8)
  expert_parallel.tune_expert_parallel(cfg)
  cfg.tpu_config.ep_token_chunks = 4
  cfg.tpu_config.ep_roe_3d_tokens = True
  cfg.tpu_config.ep_chunk_dw_fp32 = False
  cfg.parallelism.enable_tpu_ep_topo_mesh = True
  tiles = ((512, 512, 512), (512, 512, 512), (512, 512, 512))
  for _, experts, _, _ in cfg.model.traverse(TpuGroupedExperts.Config):
    experts.use_fp8_grouped_mm = True
    experts.fp8_w13_tilings = tiles
    experts.fp8_w2_tilings = tiles
  return cfg


def qwen4_35b_a3b_16k_fp8() -> TpuGraphTrainer.Config:
  """Long-context S=16384 b=1 + EP=8 + FP8 MoE + Fused HC + BF16-red."""
  cfg = _build_qwen4_base(
      seq_len=16384,
      local_batch_seqs=1,
      mixed_precision_reduce="bfloat16",
      dtype="bfloat16",
      memory_policy="tpu_selective",
      use_fused_hc=True,
  )
  expert_parallel.enable_expert_parallel(cfg, ep_degree=8)
  expert_parallel.tune_expert_parallel(cfg)
  cfg.tpu_config.ep_token_chunks = 4
  cfg.tpu_config.ep_roe_3d_tokens = True
  cfg.tpu_config.ep_chunk_dw_fp32 = False
  cfg.parallelism.enable_tpu_ep_topo_mesh = True
  tiles = ((512, 512, 512), (512, 512, 512), (512, 512, 512))
  for _, experts, _, _ in cfg.model.traverse(TpuGroupedExperts.Config):
    experts.use_fp8_grouped_mm = True
    experts.fp8_w13_tilings = tiles
    experts.fp8_w2_tilings = tiles
  return cfg


# ============================================================================
# XProf-Guided Optimization Configs (PLE FSDP Fix & Custom Pallas HC)
# ============================================================================


def qwen4_35b_a3b_ple_fsdp_fix() -> TpuGraphTrainer.Config:
  """S=4K b=4 BF16-red SAC + exclude already-row-sharded ple_table from SimpleFSDP."""
  return _build_qwen4_base(
      seq_len=4096,
      local_batch_seqs=4,
      mixed_precision_reduce="bfloat16",
      dtype="bfloat16",
      memory_policy="tpu_selective",
      exclude_ple_from_fsdp=True,
  )


def qwen4_35b_a3b_pallas_hc_4k() -> TpuGraphTrainer.Config:
  """S=4K b=4 BF16-red SAC + ple_table FSDP fix + Custom VMEM Pallas 4-Stream HC."""
  return _build_qwen4_base(
      seq_len=4096,
      local_batch_seqs=4,
      mixed_precision_reduce="bfloat16",
      dtype="bfloat16",
      memory_policy="tpu_selective",
      use_pallas_hc=True,
      exclude_ple_from_fsdp=True,
  )


def qwen4_35b_a3b_pallas_hc_16k() -> TpuGraphTrainer.Config:
  """S=16K b=1 BF16-red SAC + ple_table FSDP fix + Custom VMEM Pallas 4-Stream HC."""
  return _build_qwen4_base(
      seq_len=16384,
      local_batch_seqs=1,
      mixed_precision_reduce="bfloat16",
      dtype="bfloat16",
      memory_policy="tpu_selective",
      use_pallas_hc=True,
      exclude_ple_from_fsdp=True,
  )


def qwen4_35b_a3b_pallas_hc_16k_lpe4() -> TpuGraphTrainer.Config:
  """S=16K b=1 + Pallas HC + ple_table fix + layers_per_executable=4."""
  return _build_qwen4_base(
      seq_len=16384,
      local_batch_seqs=1,
      mixed_precision_reduce="bfloat16",
      dtype="bfloat16",
      layers_per_executable=4,
      memory_policy="tpu_selective",
      use_pallas_hc=True,
      exclude_ple_from_fsdp=True,
  )


def qwen4_35b_a3b_pallas_hc_32k() -> TpuGraphTrainer.Config:
  """S=4K b=8 (32K tok/TC) Full-AC + BF16-red + ple_table fix + Pallas HC."""
  return _build_qwen4_base(
      seq_len=4096,
      local_batch_seqs=8,
      mixed_precision_reduce="bfloat16",
      dtype="bfloat16",
      memory_policy="full",
      use_pallas_hc=True,
      exclude_ple_from_fsdp=True,
  )


def qwen4_35b_a3b_pallas_hc_ep4_pipe() -> TpuGraphTrainer.Config:
  """EP=4 with fsdp_pipeline (2 layers/exec) + ep_token_chunks=1 + Pallas HC + ple_table fix."""
  cfg = _build_qwen4_base(
      seq_len=16384,
      local_batch_seqs=1,
      mixed_precision_reduce="bfloat16",
      dtype="bfloat16",
      layers_per_executable=2,
      memory_policy="tpu_selective",
      use_pallas_hc=True,
      exclude_ple_from_fsdp=True,
  )
  expert_parallel.enable_expert_parallel(cfg, ep_degree=4)
  expert_parallel.tune_expert_parallel(cfg, num_token_chunks=1)
  # Restore fsdp_pipeline (2 layers/exec) instead of tune_expert_parallel's by_layer!
  cfg.compile.graph_split.forward_layers_per_executable = 2
  cfg.compile.graph_split.backward_layers_per_executable = 2
  cfg.compile.graph_split.backward_partition_mode = "fsdp_pipeline"
  cfg.compile.graph_split.pipeline_kinds = ("all_gather", "reduce_scatter")
  cfg.parallelism.enable_tpu_ep_topo_mesh = True
  return cfg


# ============================================================================
# High-Utilization 32K tok/TC Configs (32K Batch + LPE=4 + Pallas HC)
# ============================================================================


def qwen4_35b_a3b_champ_32k_sac_lpe4() -> TpuGraphTrainer.Config:
  """S=4K b=8 (32K tok/TC) + tpu_selective AC + lpe=4 + Pallas HC + PLE fix."""
  return _build_qwen4_base(
      seq_len=4096,
      local_batch_seqs=8,
      mixed_precision_reduce="bfloat16",
      dtype="bfloat16",
      layers_per_executable=4,
      memory_policy="tpu_selective",
      use_pallas_hc=True,
      exclude_ple_from_fsdp=True,
  )


def qwen4_35b_a3b_champ_16k_b2_sac_lpe4() -> TpuGraphTrainer.Config:
  """S=16K b=2 (32K tok/TC) + tpu_selective AC + lpe=4 + Pallas HC + PLE fix."""
  return _build_qwen4_base(
      seq_len=16384,
      local_batch_seqs=2,
      mixed_precision_reduce="bfloat16",
      dtype="bfloat16",
      layers_per_executable=4,
      memory_policy="tpu_selective",
      use_pallas_hc=True,
      exclude_ple_from_fsdp=True,
  )


def qwen4_35b_a3b_champ_64k_full_lpe4() -> TpuGraphTrainer.Config:
  """S=4K b=16 (64K tok/TC = 1.05M tok/step) + full AC + lpe=4 + Pallas HC + PLE fix."""
  return _build_qwen4_base(
      seq_len=4096,
      local_batch_seqs=16,
      mixed_precision_reduce="bfloat16",
      dtype="bfloat16",
      layers_per_executable=4,
      memory_policy="full",
      use_pallas_hc=True,
      exclude_ple_from_fsdp=True,
  )


def qwen4_35b_a3b_champ_32k_seq_b1() -> TpuGraphTrainer.Config:
  """S=32K b=1 (32K tok/TC) + tpu_selective AC + lpe=4 + Pallas HC + PLE fix."""
  return _build_qwen4_base(
      seq_len=32768,
      local_batch_seqs=1,
      mixed_precision_reduce="bfloat16",
      dtype="bfloat16",
      layers_per_executable=4,
      memory_policy="tpu_selective",
      use_pallas_hc=True,
      exclude_ple_from_fsdp=True,
  )


# ============================================================================
# Unconfounded FP32-Master-Weight & Clean Ablation Configs
# ============================================================================


def qwen4_35b_a3b_fp32master_bf16red_4k() -> TpuGraphTrainer.Config:
  """S=4K b=4 FP32 master weights + FP32 AdamW + BF16 FSDP reduce (unconfounded)."""
  return _build_qwen4_base(
      seq_len=4096,
      local_batch_seqs=4,
      mixed_precision_reduce="bfloat16",
      dtype="float32",
      memory_policy="tpu_selective",
  )


def qwen4_35b_a3b_fp32master_pallas_hc_4k() -> TpuGraphTrainer.Config:
  """S=4K b=4 FP32 master weights + FP32 AdamW + BF16-red + PLE fix + Custom Pallas HC."""
  return _build_qwen4_base(
      seq_len=4096,
      local_batch_seqs=4,
      mixed_precision_reduce="bfloat16",
      dtype="float32",
      memory_policy="tpu_selective",
      use_pallas_hc=True,
      exclude_ple_from_fsdp=True,
  )


def qwen4_35b_a3b_fp32master_pallas_hc_4k_b8_fullac_lpe4() -> TpuGraphTrainer.Config:
  """S=4K b=8 (32K tok/TC) FP32 master weights + FP32 AdamW + Full-AC + LPE=4 + Pallas HC."""
  return _build_qwen4_base(
      seq_len=4096,
      local_batch_seqs=8,
      mixed_precision_reduce="bfloat16",
      dtype="float32",
      layers_per_executable=4,
      memory_policy="full",
      use_pallas_hc=True,
      exclude_ple_from_fsdp=True,
  )


def qwen4_35b_a3b_ple_trainable_4k_clean() -> TpuGraphTrainer.Config:
  """S=4K b=4 BF16 weights/AdamW + Trainable FSDP-sharded 1.28B PLE (exclude_ple_from_fsdp=False, use_fused_hc=False)."""
  return _build_qwen4_base(
      seq_len=4096,
      local_batch_seqs=4,
      mixed_precision_reduce="bfloat16",
      dtype="bfloat16",
      memory_policy="tpu_selective",
      frozen_ple=False,
      use_fused_hc=False,
  )
