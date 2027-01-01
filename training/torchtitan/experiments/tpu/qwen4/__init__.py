"""Qwen4-35B-A3B (text-only MoE) on TPU (TorchTitan + torch_tpu)."""

from __future__ import annotations

import dataclasses

from torchtitan.config import derive
from torchtitan.config.transform import ModelConfigConverter
from torchtitan.experiments.tpu.qwen3_5 import (
    attn_gym_stub,  # pylint: disable=unused-import
    to_tpu_model_config,
)
from torchtitan.experiments.tpu.qwen4.modules import (
    GatedResidual,
    TpuPLELayer,
    TpuQSAIndexer,
    TpuQSAAttention,
    TpuQwen4Model,
    TpuQwen4TransformerBlock,
    TpuRowShardedNGramTable,
    qwen4_ple_head_vocab_sizes,
    qwen4_ple_padded_rows,
)
import torchtitan.models.qwen3_5 as upstream_qwen3_5

__all__ = [
    "model_registry",
    "to_qwen4_tpu_model_config",
]


def to_qwen4_tpu_model_config(
    *,
    seq_len: int | None = None,
    converters: list[ModelConfigConverter.Config] | None = None,
    ple_num_shards: int = 16,
    frozen_ple: bool = True,
    enable_ple: bool = True,
    use_fused_hc: bool = False,
    use_pallas_hc: bool = False,
    exclude_ple_from_fsdp: bool = False,
    hc_rank: int = 256,
    num_streams: int = 4,
) -> TpuQwen4Model.Config:
  """Builds the exact Qwen4-35B-A3B text-only TPU model config.

  Starts from Qwen3.5-35B-A3B's identical backbone dimensions (40L, D=2048,
  256 experts top-8 F=512, 30 GDN 16K/32V d=128 + 10 full attn 16Q/2KV d=256
  rotary=64, vocab=248320) and upgrades every layer to Qwen4-35B-A3B:
  - 4-stream GatedResidual Hyper-Connections (S=4, R=256) on every sublayer +
    final hyper_connection_mixer (removing final norm).
  - QSAIndexer (4Q/1KV d=128, block=4) on all 10 full-attention layers.
  - Layer-2 PLELayer + 20.48B row-sharded NGramTable (160,003,584 x 128).
  """
  base = to_tpu_model_config(
      upstream_qwen3_5.build_model_config(
          "35B-A3B",
          seq_len=seq_len,
          attn_backend="sdpa",
          converters=converters,
      )
  )

  dim = 2048
  new_layers = []
  for i, layer in enumerate(base.layers):
    if layer.attention is not None:
      layer.attention = derive(
          layer.attention,
          TpuQSAAttention.Config,
          indexer=TpuQSAIndexer.Config(
              dim=dim, num_heads=4, head_dim=128, compress_ratio=4
          ),
      )
    ple_cfg = (
        TpuPLELayer.Config(dim=dim, num_streams=num_streams)
        if (enable_ple and i == 2)
        else None
    )
    q4_layer = derive(
        layer,
        TpuQwen4TransformerBlock.Config,
        attn_hyper_connection=GatedResidual.Config(
            dim=dim,
            num_streams=num_streams,
            hc_rank=hc_rank,
            use_combine=True,
            use_fused_hc=use_fused_hc,
            use_pallas_hc=use_pallas_hc,
        ),
        mlp_hyper_connection=GatedResidual.Config(
            dim=dim,
            num_streams=num_streams,
            hc_rank=hc_rank,
            use_combine=True,
            use_fused_hc=use_fused_hc,
            use_pallas_hc=use_pallas_hc,
        ),
        ple=ple_cfg,
    )
    new_layers.append(q4_layer)

  head_sizes = qwen4_ple_head_vocab_sizes(10_000_000, 16)
  total_rows = qwen4_ple_padded_rows(head_sizes, 512)
  ple_table_cfg = (
      TpuRowShardedNGramTable.Config(
          total_rows=total_rows,
          embedding_dim=dim // 16,
          num_heads=16,
          num_shards=ple_num_shards,
          frozen=frozen_ple,
      )
      if enable_ple
      else None
  )

  base_fields = {
      f.name: getattr(base, f.name) for f in dataclasses.fields(base)
  }
  base_fields["layers"] = new_layers
  return TpuQwen4Model.Config(
      **base_fields,
      num_streams=num_streams,
      hyper_connection_mixer=GatedResidual.Config(
          dim=dim,
          num_streams=num_streams,
          hc_rank=hc_rank,
          use_combine=False,
          use_fused_hc=use_fused_hc,
          use_pallas_hc=use_pallas_hc,
      ),
      ple_table=ple_table_cfg,
      exclude_ple_from_fsdp=exclude_ple_from_fsdp,
      ple_vocab_base=10_000_000,
      ple_heads_per_ngram=8,
  )


def model_registry(
    flavor: str = "35B-A3B",
    *,
    seq_len: int | None = None,
    converters: list[ModelConfigConverter.Config] | None = None,
    ple_num_shards: int = 16,
    frozen_ple: bool = True,
    enable_ple: bool = True,
    use_fused_hc: bool = False,
    use_pallas_hc: bool = False,
    exclude_ple_from_fsdp: bool = False,
) -> TpuQwen4Model.Config:
  if flavor != "35B-A3B":
    raise ValueError(f"Unsupported Qwen4 flavor: {flavor}")
  return to_qwen4_tpu_model_config(
      seq_len=seq_len,
      converters=converters,
      ple_num_shards=ple_num_shards,
      frozen_ple=frozen_ple,
      enable_ple=enable_ple,
      use_fused_hc=use_fused_hc,
      use_pallas_hc=use_pallas_hc,
      exclude_ple_from_fsdp=exclude_ple_from_fsdp,
  )


from .config_registry import *  # pylint: disable=wildcard-import,g-import-not-at-top,g-bad-import-order
