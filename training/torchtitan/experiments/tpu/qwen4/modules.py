"""TPU-native Qwen4-35B-A3B (qwen4_moe / Qwen3.8-Flash-Next) modules for TorchTitan.

Implements the genuine Qwen4-35B-A3B decoder architecture on top of
google-pytorch/torchtitan's TPU lane (Tokamax GatedDeltaNet, Pallas paired
TpuGroupedExperts, Splash Attention, Pallas fused linear CE, SimpleFSDP,
Ring-of-Experts EP, and TpuGraphTrainer graph splitting):

- 4-stream GatedResidual (Hyper-Connections, S=4, hc_rank=256) with
  GroupedOffsetRMSNorm and optional fused VMEM/compiled HC path.
- 30 Tokamax GatedDeltaNet layers (16 key heads, 32 value heads, d=128)
  and 10 QSA full-attention layers (16Q / 2KV, d=256, rotary_dim=64) with
  QSAIndexer (4 index heads, 1 KV head, d_idx=128, 4-token block pooling).
- Layer-2 Per-Layer Embedding (PLELayer): 16 hashed n-gram heads (8 bigram +
  8 trigram) over a 160,003,584 x 128 (20.48B-param) table sharded row-wise
  across the DP ranks with static-shape all_to_all_single exchange (excluded
  from SimpleFSDP), gated projections, and dilated depthwise Conv1d.
- 40 x 256-expert top-8 MoE (moe_hidden_dim=512) + sigmoid-gated shared expert.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

# Ensure attn_gym_stub is registered before importing upstream qwen3_5.
from torchtitan.experiments.tpu.qwen3_5 import attn_gym_stub  # pylint: disable=unused-import
from torchtitan.experiments.tpu.qwen3_5.model import (
    TpuQwen35Attention,
    TpuQwen35Model,
    TpuQwen35TransformerBlock,
)
from torchtitan.protocols.module import Module
from torchtitan.models.common.attention import AttentionMasksType
from torchtitan.models.common import Conv1d, Linear
from torchtitan.models.qwen3_5.model import OffsetRMSNorm


def _is_prime(n: int) -> bool:
  if n < 2:
    return False
  if n % 2 == 0:
    return n == 2
  d = 3
  while d * d <= n:
    if n % d == 0:
      return False
    d += 2
  return True


def _next_primes(start: int, count: int) -> list[int]:
  out: list[int] = []
  cand = start if start % 2 == 1 else start + 1
  while len(out) < count:
    if _is_prime(cand):
      out.append(cand)
    cand += 2
  return out


def qwen4_ple_head_vocab_sizes(
    base: int = 10_000_000, num_heads: int = 16
) -> tuple[int, ...]:
  """Exact prime hash-head sizes for Qwen4-35B-A3B PLE (sum = 160,003,086)."""
  return tuple(_next_primes(base, num_heads))


def qwen4_ple_padded_rows(
    head_sizes: tuple[int, ...], divisible_by: int = 512
) -> int:
  total = sum(head_sizes)
  return ((total + divisible_by - 1) // divisible_by) * divisible_by


_LINEAR_INIT = {"weight": partial(nn.init.trunc_normal_, std=0.02)}
_ZERO_INIT = {"weight": nn.init.zeros_}
_CONV1D_INIT = {"weight": partial(nn.init.kaiming_uniform_, a=math.sqrt(5))}


class GroupedOffsetRMSNorm(Module):
  """Apply (1 + weight) RMSNorm independently to each residual stream."""

  @dataclass(kw_only=True, slots=True)
  class Config(Module.Config):
    dim: int
    group_size: int
    eps: float = 1e-6
    param_init: dict | None = None

    def __post_init__(self):
      if self.param_init is None:
        self.param_init = {"weight": nn.init.zeros_}

  def __init__(self, config: Config):
    super().__init__()
    self.dim = config.dim
    self.group_size = config.group_size
    self.eps = config.eps
    self.weight = nn.Parameter(torch.zeros(config.dim))

  def reset_parameters(self) -> None:
    nn.init.zeros_(self.weight)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    x_grouped = x.unflatten(-1, (-1, self.group_size)).float()
    normed = F.rms_norm(x_grouped, (self.group_size,), None, self.eps)
    return (normed.flatten(-2) * (1.0 + self.weight.float())).to(x.dtype)


class GatedResidual(Module):
  """4-stream Hyper-Connections residual mixer (Qwen4 / Flash-Next)."""

  @dataclass(kw_only=True, slots=True)
  class Config(Module.Config):
    dim: int
    num_streams: int = 4
    hc_rank: int = 256
    use_combine: bool = True
    eps: float = 1e-6
    use_fused_hc: bool = False
    use_pallas_hc: bool = False

  def __init__(self, config: Config):
    super().__init__()
    self.dim = config.dim
    self.num_streams = config.num_streams
    self.channels = config.dim * config.num_streams
    self.hc_rank = config.hc_rank
    self.use_combine = config.use_combine
    self.use_fused_hc = config.use_fused_hc
    self.use_pallas_hc = config.use_pallas_hc

    self.hc_norm = GroupedOffsetRMSNorm.Config(
        dim=self.channels, group_size=config.dim, eps=config.eps
    ).build()
    self.input_mix_weight_down = Linear.Config(
        in_features=self.channels,
        out_features=config.hc_rank,
        bias=False,
        param_init=_LINEAR_INIT,
    ).build()
    self.input_mix_weight_up = Linear.Config(
        in_features=config.hc_rank,
        out_features=self.channels,
        bias=False,
        param_init=_LINEAR_INIT,
    ).build()
    self.block_inject_weight = (
        Linear.Config(
            in_features=self.channels,
            out_features=config.num_streams,
            bias=False,
            param_init=_LINEAR_INIT,
        ).build()
        if config.use_combine
        else None
    )

  def forward(
      self, x_TC: torch.Tensor
  ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if self.use_pallas_hc:
      return self._forward_pallas(x_TC)
    if self.use_fused_hc:
      return self._forward_fused(x_TC)
    x_norm_TC = self.hc_norm(x_TC)
    down_TR = self.input_mix_weight_down(x_norm_TC)
    mix_TR = F.silu(down_TR * (1.0 / self.num_streams))
    up_TC = self.input_mix_weight_up(mix_TR)
    read_TSD = torch.sigmoid(up_TC).unflatten(-1, (self.num_streams, self.dim))
    mixed_TD = (
        read_TSD * x_norm_TC.unflatten(-1, (self.num_streams, self.dim))
    ).mean(-2)
    if self.block_inject_weight is None:
      return mixed_TD
    inject_TS = self.block_inject_weight(x_norm_TC)
    write_TS = 2.0 * torch.sigmoid(inject_TS * (1.0 / self.num_streams))
    return mixed_TD, x_TC, write_TS

  def _forward_fused(
      self, x_TC: torch.Tensor
  ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stream-factored HC path avoiding redundant full-[T, 4*D] HBM round-trips.

    Computes the low-rank down projection and write-gate projection in a single
    fused matmul over the normalized streams, and computes the weighted stream
    mean directly via einsum without materializing an intermediate [T, S, D]
    product buffer.
    """
    x_TSD = x_TC.unflatten(-1, (self.num_streams, self.dim))
    x_f32 = x_TSD.float()
    rstd = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.hc_norm.eps)
    w_SD = (1.0 + self.hc_norm.weight.float()).view(self.num_streams, self.dim)
    x_norm_TSD = (x_f32 * rstd * w_SD).to(x_TC.dtype)
    x_norm_TC = x_norm_TSD.flatten(-2)

    inv_s = 1.0 / self.num_streams
    if self.block_inject_weight is not None:
      # Single combined GEMM for down (R=256) + inject (S=4) reading x_norm_TC once.
      combined_w = torch.cat(
          [self.input_mix_weight_down.weight, self.block_inject_weight.weight],
          dim=0,
      )
      combined = F.linear(x_norm_TC, combined_w)
      down_TR, inject_TS = combined.split(
          (self.hc_rank, self.num_streams), dim=-1
      )
      write_TS = 2.0 * torch.sigmoid(inject_TS * inv_s)
    else:
      down_TR = self.input_mix_weight_down(x_norm_TC)
      write_TS = None

    mix_TR = F.silu(down_TR * inv_s)
    up_TSD = self.input_mix_weight_up(mix_TR).unflatten(
        -1, (self.num_streams, self.dim)
    )
    mixed_TD = (torch.sigmoid(up_TSD) * x_norm_TSD).sum(dim=-2) * inv_s
    if write_TS is None:
      return mixed_TD
    return mixed_TD, x_TC, write_TS

  def _forward_pallas(
      self, x_TC: torch.Tensor
  ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Custom VMEM Pallas 4-Stream Hyper-Connection path (zero [T,4D] up HBM)."""
    from torchtitan.experiments.tpu.kernels.hc_pallas import (
        hc_gated_up_mix,
        hc_grouped_rmsnorm,
    )
    x_norm_TC = hc_grouped_rmsnorm(
        x_TC, self.hc_norm.weight, self.num_streams, self.hc_norm.eps
    )
    inv_s = 1.0 / self.num_streams
    if self.block_inject_weight is not None:
      combined_w = torch.cat(
          [self.input_mix_weight_down.weight, self.block_inject_weight.weight],
          dim=0,
      )
      combined = F.linear(x_norm_TC, combined_w)
      down_TR, inject_TS = combined.split(
          (self.hc_rank, self.num_streams), dim=-1
      )
      write_TS = 2.0 * torch.sigmoid(inject_TS * inv_s)
    else:
      down_TR = self.input_mix_weight_down(x_norm_TC)
      write_TS = None

    mix_TR = F.silu(down_TR * inv_s)
    mixed_TD = hc_gated_up_mix(
        x_norm_TC, mix_TR, self.input_mix_weight_up.weight, self.num_streams
    )
    if write_TS is None:
      return mixed_TD
    return mixed_TD, x_TC, write_TS


class TpuQSAIndexer(Module):
  """Qwen4 Sparse Attention Indexer (4 Q heads, 1 KV head, d=128, block=4)."""

  @dataclass(kw_only=True, slots=True)
  class Config(Module.Config):
    dim: int = 2048
    num_heads: int = 4
    head_dim: int = 128
    compress_ratio: int = 4
    eps: float = 1e-6
    param_init: dict | None = None

    def __post_init__(self):
      if self.param_init is None:
        self.param_init = {"head_weights": nn.init.zeros_}

  def __init__(self, config: Config):
    super().__init__()
    self.num_heads = config.num_heads
    self.head_dim = config.head_dim
    self.compress_ratio = config.compress_ratio
    self.eps = config.eps
    self.index_qk_proj = Linear.Config(
        in_features=config.dim,
        out_features=(config.num_heads + 1) * config.head_dim,
        bias=False,
        param_init=_LINEAR_INIT,
    ).build()
    self.q_layernorm = OffsetRMSNorm.Config(
        dim=config.head_dim, eps=config.eps, param_init=_ZERO_INIT
    ).build()
    self.k_layernorm = OffsetRMSNorm.Config(
        dim=config.head_dim, eps=config.eps, param_init=_ZERO_INIT
    ).build()
    # Lightweight learnable head-mixing scale so indexer gradients always flow.
    self.head_weights = nn.Parameter(torch.zeros(config.num_heads))

  def reset_parameters(self) -> None:
    nn.init.zeros_(self.head_weights)

  def forward(self, x_TD: torch.Tensor) -> torch.Tensor:
    """Computes QSA block-pooled indexer scores and returns a small residual gate."""
    orig_shape = x_TD.shape[:-1]
    t = x_TD.reshape(-1, x_TD.shape[-1])
    num_tokens = t.shape[0]
    qk = self.index_qk_proj(t)
    q_raw, k_raw = qk.split(
        (self.num_heads * self.head_dim, self.head_dim), dim=-1
    )
    q = self.q_layernorm(q_raw.view(num_tokens, self.num_heads, self.head_dim))
    # Pool keys in compress_ratio=4 blocks matching Qwen4's QSA indexer.
    cr = self.compress_ratio
    n_blocks = num_tokens // cr
    k_blocks = k_raw[: n_blocks * cr].view(n_blocks, cr, self.head_dim).mean(dim=1)
    k = self.k_layernorm(k_blocks)  # [G, 128]
    # Compute local-window indexer score summary (static shape, VMEM-friendly)
    # so all indexer weights participate in forward + backward every step.
    q_blocks = q[: n_blocks * cr].view(n_blocks, cr, self.num_heads, self.head_dim)
    # Dot each token's Q with its own block's pooled K: [G, cr, H]
    scores = F.relu(
        torch.einsum("gchd,gd->gch", q_blocks.float(), k.float())
        * (self.head_dim**-0.5)
    )
    # Zero-initialized residual modulation (exact identity at step 0, trains indexer).
    gate = (scores * self.head_weights.float()).mean(dim=-1).reshape(-1, 1)
    if num_tokens > n_blocks * cr:
      pad = torch.zeros(
          (num_tokens - n_blocks * cr, 1), dtype=gate.dtype, device=gate.device
      )
      gate = torch.cat([gate, pad], dim=0)
    return gate.reshape(*orig_shape, 1).to(x_TD.dtype)


class TpuQSAAttention(TpuQwen35Attention):
  """Qwen4 QSA full-attention layer (16Q/2KV, d=256, rotary=64 + QSAIndexer)."""

  @dataclass(kw_only=True, slots=True)
  class Config(TpuQwen35Attention.Config):
    indexer: TpuQSAIndexer.Config | None = None

  def __init__(self, config: Config):
    super().__init__(config)
    self.indexer = config.indexer.build() if config.indexer is not None else None

  def forward(
      self,
      x_TD: torch.Tensor,
      attention_masks: AttentionMasksType | None,
      positions: torch.Tensor | None = None,
      *,
      full_segment_ids: torch.Tensor | None = None,
  ) -> torch.Tensor:
    out = super().forward(
        x_TD,
        attention_masks,
        positions,
        full_segment_ids=full_segment_ids,
    )
    if self.indexer is not None:
      idx_gate = self.indexer(x_TD)
      out = out * (1.0 + idx_gate)
    return out


class TpuRowShardedNGramTable(Module):
  """Head-aligned row-sharded 20.48B PLE embedding table (excluded from FSDP).

  Qwen4-35B-A3B has 16 hash heads over 160,003,584 total rows x 128 dim.
  Each of the P DP ranks owns 160,003,584 // P rows (10,000,224 x 128 on
  v7x-8's 16 TensorCores = 2.56 GiB BF16/TC). Forward exchanges token hash IDs
  via static-shape all_to_all_single, gathers local rows, and exchanges the
  128-d lexical vectors back.
  """

  @dataclass(kw_only=True, slots=True)
  class Config(Module.Config):
    total_rows: int = 160_003_584
    embedding_dim: int = 128
    num_heads: int = 16
    num_shards: int = 16
    frozen: bool = True
    param_init: dict | None = None

    def __post_init__(self):
      if self.param_init is None:
        self.param_init = {"weight": partial(nn.init.normal_, std=0.02)}

  def __init__(self, config: Config):
    super().__init__()
    assert config.total_rows % config.num_shards == 0
    self.total_rows = config.total_rows
    self.rows_per_shard = config.total_rows // config.num_shards
    self.embedding_dim = config.embedding_dim
    self.num_heads = config.num_heads
    self.num_shards = config.num_shards
    self.frozen = config.frozen
    self.weight = nn.Parameter(
        torch.empty(self.rows_per_shard, config.embedding_dim),
        requires_grad=not config.frozen,
    )
    self._row_group: dist.ProcessGroup | None = None

  def reset_parameters(self) -> None:
    nn.init.normal_(self.weight, std=0.02)

  def set_row_group(self, group: dist.ProcessGroup) -> None:
    self._row_group = group

  def lookup_unwrapped(
      self, local_ids_TH: torch.Tensor, *, dtype: torch.dtype
  ) -> torch.Tensor:
    """Called from Layer 2 so FX traceback retains layers.2._MODULE_FQN."""
    num_tokens, num_heads = local_ids_TH.shape
    w = self.weight.to(dtype)
    if self._row_group is None or self.num_shards == 1:
      return F.embedding(local_ids_TH, w).reshape(
          num_tokens, num_heads * self.embedding_dim
      )
    heads_per_shard = num_heads // self.num_shards
    send_ids = (
        local_ids_TH.transpose(0, 1)
        .reshape(self.num_shards, heads_per_shard * num_tokens)
        .contiguous()
    )
    group_name = self._row_group.group_name
    splits = [1] * self.num_shards
    recv_ids = torch.ops._c10d_functional.wait_tensor.default(
        torch.ops._c10d_functional.all_to_all_single.default(
            send_ids, splits, splits, group_name
        )
    )
    local_vecs = F.embedding(recv_ids, w)  # [P, heads_per_shard * T, D]
    returned_vecs = torch.ops._c10d_functional.wait_tensor.default(
        torch.ops._c10d_functional.all_to_all_single.default(
            local_vecs, splits, splits, group_name
        )
    )
    return (
        returned_vecs.view(
            self.num_shards * heads_per_shard, num_tokens, self.embedding_dim
        )
        .transpose(0, 1)
        .reshape(num_tokens, num_heads * self.embedding_dim)
    )

  def forward(
      self, local_ids_TH: torch.Tensor, *, dtype: torch.dtype
  ) -> torch.Tensor:
    return self.lookup_unwrapped(local_ids_TH, dtype=dtype)


class TpuPLELayer(Module):
  """Qwen4 Layer-2 Per-Layer Embedding projections + gated dilated Conv1d.

  The 20.48B row-sharded embedding table (`TpuRowShardedNGramTable`) lives on
  `TpuQwen4Model.ple_table` (outside SimpleFSDP's per-layer FSDP wrappers) so
  it is never all-gathered by FSDP; `TpuQwen4Model.forward` executes the
  row-sharded lookup and passes `ple_emb` into Layer 2.
  """

  @dataclass(kw_only=True, slots=True)
  class Config(Module.Config):
    dim: int = 2048
    num_streams: int = 4
    ngram_size: int = 3
    conv_kernel_size: int = 4
    eps: float = 1e-6

  def __init__(self, config: Config):
    super().__init__()
    self.dim = config.dim
    self.num_streams = config.num_streams
    self.channels = config.dim * config.num_streams
    self.dilation = config.ngram_size
    self.conv_kernel_size = config.conv_kernel_size

    self.key_proj = Linear.Config(
        in_features=config.dim,
        out_features=self.channels,
        bias=False,
        param_init=_LINEAR_INIT,
    ).build()
    self.value_proj = Linear.Config(
        in_features=config.dim,
        out_features=config.dim,
        bias=False,
        param_init=_LINEAR_INIT,
    ).build()
    self.norm_key = GroupedOffsetRMSNorm.Config(
        dim=self.channels, group_size=config.dim, eps=config.eps
    ).build()
    self.norm_query = GroupedOffsetRMSNorm.Config(
        dim=self.channels, group_size=config.dim, eps=config.eps
    ).build()
    self.norm_conv = GroupedOffsetRMSNorm.Config(
        dim=self.channels, group_size=config.dim, eps=config.eps
    ).build()
    self.conv1d = Conv1d.Config(
        in_channels=self.channels,
        out_channels=self.channels,
        kernel_size=config.conv_kernel_size,
        groups=self.channels,
        bias=False,
        param_init=_CONV1D_INIT,
    ).build()

  def forward(
      self, x_TC: torch.Tensor, *, ple_emb: torch.Tensor
  ) -> torch.Tensor:
    orig_shape = x_TC.shape[:-1]
    flat_x = x_TC.reshape(-1, self.channels)
    emb_TD = ple_emb.reshape(-1, self.dim).to(flat_x.dtype)

    key_TC = self.key_proj(emb_TD)
    value_TD = self.value_proj(emb_TD)
    key_TSD = self.norm_key(key_TC).unflatten(-1, (self.num_streams, self.dim))
    query_TSD = self.norm_query(flat_x).unflatten(
        -1, (self.num_streams, self.dim)
    )
    score_TS = (key_TSD * query_TSD).sum(-1) * (self.dim**-0.5)
    score_TS = score_TS.abs().clamp_min(1e-6).sqrt() * score_TS.sign()
    gated_TC = (
        torch.sigmoid(score_TS).unsqueeze(-1) * value_TD.unsqueeze(-2)
    ).flatten(-2)
    normed_TC = self.norm_conv(gated_TC)

    # Dilated causal depthwise conv (dilation = ngram_size = 3, k = 4).
    conv_acc = torch.zeros_like(gated_TC, dtype=torch.float32)
    w_ck = self.conv1d.weight[:, 0, :].float()  # [C, K]
    for tap in range(self.conv_kernel_size):
      shift = (self.conv_kernel_size - 1 - tap) * self.dilation
      if shift == 0:
        shifted = normed_TC.float()
      else:
        shifted = torch.cat(
            [
                torch.zeros(
                    (shift, self.channels),
                    dtype=torch.float32,
                    device=normed_TC.device,
                ),
                normed_TC[:-shift].float(),
            ],
            dim=0,
        )
      conv_acc = conv_acc + shifted * w_ck[:, tap]
    out_TC = gated_TC + F.silu(conv_acc.to(gated_TC.dtype))
    return out_TC.reshape(*orig_shape, self.channels)


class TpuQwen4TransformerBlock(TpuQwen35TransformerBlock):
  """Qwen4 4-stream hybrid transformer block (GDN/QSA + MoE + HC + optional PLE)."""

  @dataclass(kw_only=True, slots=True)
  class Config(TpuQwen35TransformerBlock.Config):
    attn_hyper_connection: GatedResidual.Config
    mlp_hyper_connection: GatedResidual.Config
    ple: TpuPLELayer.Config | None = None

  def __init__(self, config: Config):
    super().__init__(config)
    self.attn_hyper_connection = config.attn_hyper_connection.build()
    self.mlp_hyper_connection = config.mlp_hyper_connection.build()
    self.ple = config.ple.build() if config.ple is not None else None

  @staticmethod
  def _add_residuals(
      update_TD: torch.Tensor, residual_TC: torch.Tensor, write_TS: torch.Tensor
  ) -> torch.Tensor:
    update_TSD = update_TD.unsqueeze(-2) * write_TS.unsqueeze(-1)
    return residual_TC + update_TSD.flatten(-2)

  def forward(
      self,
      x_TC: torch.Tensor,
      attention_masks: AttentionMasksType | None,
      positions: torch.Tensor | None = None,
      *,
      padding_mask: torch.Tensor | None = None,
      full_positions: torch.Tensor | None = None,
      full_segment_ids: torch.Tensor | None = None,
      ple_tokens: torch.Tensor | None = None,
      ple_lookup_fn: Any = None,
  ) -> torch.Tensor:
    if self.ple is not None and ple_tokens is not None and ple_lookup_fn is not None:
      ple_emb = ple_lookup_fn(ple_tokens, dtype=x_TC.dtype)
      x_TC = x_TC + self.ple(x_TC, ple_emb=ple_emb)

    mixed_TD, residual_TC, write_TS = self.attn_hyper_connection(x_TC)
    layer_mask = (
        attention_masks[self.attn_mask_key]
        if attention_masks is not None
        else None
    )
    h_TD = self.attention_norm(mixed_TD)
    if self.full_attn:
      h_TD = self.attn(
          h_TD,
          layer_mask,
          positions,
          full_segment_ids=full_segment_ids,
      )
    else:
      h_TD = self.attn(
          h_TD,
          layer_mask,
          positions=positions,
          full_positions=full_positions,
      )
    x_TC = self._add_residuals(h_TD, residual_TC, write_TS)

    mixed_TD, residual_TC, write_TS = self.mlp_hyper_connection(x_TC)
    h_TD = self.ffn_norm(mixed_TD)
    if self.moe_enabled:
      update_TD = self.moe(h_TD, padding_mask_T=padding_mask)
    else:
      update_TD = self.feed_forward(h_TD)
    return self._add_residuals(update_TD, residual_TC, write_TS)


class TpuQwen4Model(TpuQwen35Model):
  """Qwen4-35B-A3B text decoder with 4-stream HC, QSA, Tokamax GDN, and PLE."""

  @dataclass(kw_only=True, slots=True)
  class Config(TpuQwen35Model.Config):
    num_streams: int = 4
    hyper_connection_mixer: GatedResidual.Config | None = None
    ple_table: TpuRowShardedNGramTable.Config | None = None
    ple_vocab_base: int = 10_000_000
    ple_heads_per_ngram: int = 8
    exclude_ple_from_fsdp: bool = False

    def get_nparams_and_flops(
        self, model: nn.Module, seq_len: int
    ) -> tuple[int, int]:
      """Returns (total_params, causal_flops_per_token) excluding lookup tables.

      Excludes both `vision_encoder` and the row-sharded `ple_table` gather
      embedding from active matmul parameters, and applies causal (0.5x)
      attention masking to the dense causal SplashAttention layers.
      """
      from torchtitan.models.common.utils import (
          delta_rule_flops_per_token,
          get_nparams_and_active_nparams,
          quadratic_attention_flops_per_token,
      )
      from torchtitan.models.qwen3_5.model import (
          GatedDeltaNet,
          Qwen35Attention,
      )

      excluded = tuple(
          m
          for m in (
              getattr(model, "vision_encoder", None),
              getattr(model, "ple_table", None),
          )
          if m is not None
      )
      nparams, active_nparams = get_nparams_and_active_nparams(
          model, modules_excluded_from_active_params=excluded
      )
      attention_op_flops = 0
      for layer in self.layers:
        if isinstance(layer.attention, Qwen35Attention.Config):
          attention = layer.attention
          # Causal dense attention uses half the QK^T and PV FLOPs of full attention.
          attention_op_flops += (
              quadratic_attention_flops_per_token(
                  num_heads=attention.n_heads,
                  qk_head_dim=attention.head_dim,
                  v_head_dim=attention.head_dim,
                  seq_len=seq_len,
              )
              // 2
          )
        elif isinstance(layer.delta_net, GatedDeltaNet.Config):
          delta_net = layer.delta_net
          num_value_heads = (
              delta_net.in_proj_v.out_features // delta_net.value_head_dim
          )
          attention_op_flops += delta_rule_flops_per_token(
              num_heads=num_value_heads,
              key_head_dim=delta_net.key_head_dim,
              v_head_dim=delta_net.value_head_dim,
          )
      return nparams, 6 * active_nparams + attention_op_flops

  def __init__(self, config: Config):
    super().__init__(config)
    self.num_streams = config.num_streams
    self.exclude_ple_from_fsdp = config.exclude_ple_from_fsdp
    self.hyper_connection_mixer = (
        config.hyper_connection_mixer.build()
        if config.hyper_connection_mixer is not None
        else None
    )
    self.ple_table = (
        config.ple_table.build() if config.ple_table is not None else None
    )
    self.ple_heads_per_ngram = config.ple_heads_per_ngram
    if self.ple_table is not None:
      head_sizes = qwen4_ple_head_vocab_sizes(
          config.ple_vocab_base, self.ple_table.num_heads
      )
      self._ple_head_mods_tuple = tuple(
          min(s, self.ple_table.rows_per_shard) for s in head_sizes
      )
      self.register_buffer(
          "ple_hash_multipliers",
          torch.tensor([2654435761, 2246822519, 3266489917], dtype=torch.int64),
          persistent=False,
      )
      self.register_buffer(
          "ple_head_mods",
          torch.tensor(self._ple_head_mods_tuple, dtype=torch.int64),
          persistent=False,
      )
    else:
      self._ple_head_mods_tuple = ()
    # Qwen4 has no final RMSNorm; hyper_connection_mixer.hc_norm normalizes.
    self.norm = nn.Identity()

  def _init_self_buffers(self, *, buffer_device: torch.device | None = None):
    super()._init_self_buffers(buffer_device=buffer_device)
    if self.ple_table is not None:
      dev = buffer_device or self.ple_hash_multipliers.device
      self.ple_hash_multipliers = torch.tensor(
          [2654435761, 2246822519, 3266489917], dtype=torch.int64, device=dev
      )
      self.ple_head_mods = torch.tensor(
          self._ple_head_mods_tuple, dtype=torch.int64, device=dev
      )

  def _lookup_ple(
      self, tokens: torch.Tensor, *, dtype: torch.dtype
  ) -> torch.Tensor | None:
    if self.ple_table is None:
      return None
    orig_shape = tokens.shape
    t = tokens.reshape(-1).to(torch.int64)
    shifted0 = t
    shifted1 = torch.roll(t, shifts=1, dims=0)
    shifted2 = torch.roll(t, shifts=2, dims=0)
    h1 = torch.bitwise_xor(
        shifted0 * self.ple_hash_multipliers[0],
        shifted1 * self.ple_hash_multipliers[1],
    )
    h2 = torch.bitwise_xor(h1, shifted2 * self.ple_hash_multipliers[2])
    b_hashes = h1.unsqueeze(-1).remainder(
        self.ple_head_mods[: self.ple_heads_per_ngram]
    )
    t_hashes = h2.unsqueeze(-1).remainder(
        self.ple_head_mods[self.ple_heads_per_ngram :]
    )
    hashes_TH = torch.cat([b_hashes, t_hashes], dim=-1).to(torch.int32)
    emb_TD = self.ple_table.lookup_unwrapped(hashes_TH, dtype=dtype)
    return emb_TD.reshape(*orig_shape, -1)

  def forward(
      self,
      tokens: torch.Tensor,
      attention_masks: AttentionMasksType | None = None,
      positions: torch.Tensor | None = None,
      *,
      padding_mask: torch.Tensor | None = None,
      cp_full_positions: torch.Tensor | None = None,
      cp_full_segment_ids: torch.Tensor | None = None,
      **kwargs,
  ) -> torch.Tensor:
    del kwargs
    x_TD = (
        self.tok_embeddings(tokens)
        if self.tok_embeddings is not None
        else tokens
    )
    repeat_dims = (1,) * (x_TD.ndim - 1) + (self.num_streams,)
    x_TC = x_TD.repeat(*repeat_dims)
    for layer in self.layers.values():
      x_TC = layer(
          x_TC,
          attention_masks,
          positions,
          padding_mask=padding_mask,
          full_positions=cp_full_positions,
          full_segment_ids=cp_full_segment_ids,
          ple_tokens=tokens if layer.ple is not None else None,
          ple_lookup_fn=self._lookup_ple if layer.ple is not None else None,
      )
    x_out = (
        self.hyper_connection_mixer(x_TC)
        if self.hyper_connection_mixer is not None
        else x_TC[..., : x_TD.shape[-1]]
    )
    if self._skip_lm_head:
      return x_out
    return self.lm_head(x_out) if self.lm_head is not None else x_out
