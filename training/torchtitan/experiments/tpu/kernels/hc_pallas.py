"""Custom VMEM Pallas TPU kernels for Qwen4 4-Stream Hyper-Connections.

Baseline XProf diagnostics on TPU v7x-8 showed that Qwen4-35B-A3B's 81
GatedResidual Hyper-Connection modules (40 attn + 40 mlp + 1 final mixer) and
80 residual-add sites consume 392.78 ms/step (13.90% of baseline step time, ~16%
of the BF16-reduce step time) because XLA materializes huge [T, 4*D] ([16384,
8192] = 256 MiB) intermediates in HBM for:
  1. GroupedOffsetRMSNorm (`x_TC -> x_norm_TC`)
  2. Up-projection + sigmoid gating + cross-stream mean (`mix @ W_up.T` ->
     `sigmoid(up) * x_norm` -> `mean_s`) — 1.536 GiB HBM traffic/call fwd+bwd
  3. Residual injection (`residual_TC + update_TD * write_TS`)

These Pallas Mosaic TPU kernels keep all [B_T, 4*D] intermediates strictly in
VMEM (64 MiB/TC on TPU v7x) and recompute the tiny low-rank `up = mix @ W_up.T`
(R=256) in VMEM during backward, eliminating >124 GiB/step of HBM traffic and
activation saves.
"""

from __future__ import annotations

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import torch  # isort: skip
import spmd_types as spmd
from torch_tpu._internal import pallas

from torchtitan.experiments.tpu.kernels.pallas_vmem import vmem_limit_bytes

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float32)


@torch._dynamo.assume_constant_result
def _is_spmd_type_checking() -> bool:
  return spmd.is_type_checking()


def _has_sharded_last_dim(*tensors: torch.Tensor) -> bool:
  for t in tensors:
    ps = spmd.get_partition_spec(t)
    if ps is not None and len(ps) > 0 and ps[-1] is not None:
      return True
  return False


# ============================================================================
# Kernel 1: Fused VMEM Up-Proj + Sigmoid Gate + Cross-Stream Mean
#   out_TD = mean_s(sigmoid(mix_TR @ W_up_s.T) * x_norm_TSD)
# ============================================================================


def _hc_up_mix_block_rows(rows: int, dim: int, num_streams: int) -> int:
  # On TPU v7x (64 MiB VMEM), B_T=256 with C=8192, R=256 uses ~38.5 MiB in bwd
  # (double-buffered x_norm+dx_norm=16 MiB, dy=2 MiB, w_up=4 MiB, dw_up=8 MiB,
  # loop temps ~8 MiB). Use 128 on smaller VMEM gens (<=32 MiB).
  limit = vmem_limit_bytes()
  target = 256 if limit >= 64 * 1024 * 1024 else 128
  while target > 128 and (rows % target != 0):
    target //= 2
  if rows % target != 0:
    return 0
  # Require Mosaic TPU sublane alignment (8, 128) on tiles.
  if target % 8 != 0 or dim % 128 != 0:
    return 0
  return target


def _hc_up_mix_fwd_kernel(
    num_streams: int, dim: int, x_norm_ref, mix_ref, w_up_ref, out_ref
):
  mix = mix_ref[...].astype(jnp.bfloat16)  # (B_T, R)
  acc = jnp.zeros(out_ref.shape, dtype=jnp.float32)  # (B_T, D)
  for s in range(num_streams):
    w_s = w_up_ref[pl.ds(s * dim, dim), :].astype(jnp.bfloat16)  # (D, R)
    up_s = jax.lax.dot_general(
        mix,
        w_s,
        dimension_numbers=(((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )  # (B_T, D)
    x_s = x_norm_ref[:, pl.ds(s * dim, dim)].astype(jnp.float32)  # (B_T, D)
    acc = acc + jax.nn.sigmoid(up_s) * x_s
  out_ref[...] = (acc * (1.0 / num_streams)).astype(out_ref.dtype)


def _hc_up_mix_bwd_kernel(
    num_streams: int,
    dim: int,
    x_norm_ref,
    mix_ref,
    w_up_ref,
    dy_ref,
    dx_norm_ref,
    dmix_ref,
    dw_up_ref,
):
  @pl.when(pl.program_id(0) == 0)
  def _init_dw():
    dw_up_ref[...] = jnp.zeros_like(dw_up_ref)

  mix = mix_ref[...].astype(jnp.bfloat16)  # (B_T, R)
  dy_scaled = dy_ref[...].astype(jnp.float32) * (1.0 / num_streams)  # (B_T, D)
  dmix_acc = jnp.zeros(dmix_ref.shape, dtype=jnp.float32)  # (B_T, R)

  for s in range(num_streams):
    w_s = w_up_ref[pl.ds(s * dim, dim), :].astype(jnp.bfloat16)  # (D, R)
    up_s = jax.lax.dot_general(
        mix,
        w_s,
        dimension_numbers=(((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )  # (B_T, D)
    sig = jax.nn.sigmoid(up_s)
    x_s = x_norm_ref[:, pl.ds(s * dim, dim)].astype(jnp.float32)  # (B_T, D)
    dx_norm_ref[:, pl.ds(s * dim, dim)] = (dy_scaled * sig).astype(
        dx_norm_ref.dtype
    )
    d_up_s = (dy_scaled * x_s * sig * (1.0 - sig)).astype(jnp.bfloat16)  # (B_T, D)
    dmix_acc = dmix_acc + jax.lax.dot_general(
        d_up_s,
        w_s,
        dimension_numbers=(((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )  # (B_T, R)
    dw_s = jax.lax.dot_general(
        d_up_s,
        mix,
        dimension_numbers=(((0,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )  # (D, R)
    dw_up_ref[pl.ds(s * dim, dim), :] = (
        dw_up_ref[pl.ds(s * dim, dim), :] + dw_s
    )

  dmix_ref[...] = dmix_acc.astype(dmix_ref.dtype)


def hc_gated_up_mix_fwd_jax(
    x_norm: jax.Array, mix: jax.Array, w_up: jax.Array, num_streams: int
) -> jax.Array:
  rows, channels = x_norm.shape
  rank = mix.shape[1]
  dim = channels // num_streams
  block_rows = _hc_up_mix_block_rows(rows, dim, num_streams)
  if block_rows <= 0:
    raise ValueError(
        f"Unsupported shape for hc_gated_up_mix_fwd: rows={rows}, dim={dim}"
    )
  return pl.pallas_call(
      lambda *refs: _hc_up_mix_fwd_kernel(num_streams, dim, *refs),
      grid=(rows // block_rows,),
      in_specs=[
          pl.BlockSpec((block_rows, channels), lambda i: (i, 0)),
          pl.BlockSpec((block_rows, rank), lambda i: (i, 0)),
          pl.BlockSpec((channels, rank), lambda i: (0, 0)),
      ],
      out_specs=pl.BlockSpec((block_rows, dim), lambda i: (i, 0)),
      out_shape=jax.ShapeDtypeStruct((rows, dim), x_norm.dtype),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel",),
          vmem_limit_bytes=vmem_limit_bytes(),
      ),
      name="hc_gated_up_mix_fwd",
  )(x_norm, mix, w_up)


def hc_gated_up_mix_bwd_jax(
    x_norm: jax.Array,
    mix: jax.Array,
    w_up: jax.Array,
    dy: jax.Array,
    num_streams: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  rows, channels = x_norm.shape
  rank = mix.shape[1]
  dim = channels // num_streams
  block_rows = _hc_up_mix_block_rows(rows, dim, num_streams)
  if block_rows <= 0:
    raise ValueError(
        f"Unsupported shape for hc_gated_up_mix_bwd: rows={rows}, dim={dim}"
    )
  return pl.pallas_call(
      lambda *refs: _hc_up_mix_bwd_kernel(num_streams, dim, *refs),
      grid=(rows // block_rows,),
      in_specs=[
          pl.BlockSpec((block_rows, channels), lambda i: (i, 0)),
          pl.BlockSpec((block_rows, rank), lambda i: (i, 0)),
          pl.BlockSpec((channels, rank), lambda i: (0, 0)),
          pl.BlockSpec((block_rows, dim), lambda i: (i, 0)),
      ],
      out_specs=[
          pl.BlockSpec((block_rows, channels), lambda i: (i, 0)),
          pl.BlockSpec((block_rows, rank), lambda i: (i, 0)),
          pl.BlockSpec((channels, rank), lambda i: (0, 0)),
      ],
      out_shape=[
          jax.ShapeDtypeStruct(x_norm.shape, x_norm.dtype),
          jax.ShapeDtypeStruct(mix.shape, mix.dtype),
          jax.ShapeDtypeStruct(w_up.shape, jnp.float32),
      ],
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("arbitrary",),
          vmem_limit_bytes=vmem_limit_bytes(),
      ),
      name="hc_gated_up_mix_bwd",
  )(x_norm, mix, w_up, dy)


@pallas.jax_op("tt_qwen4::hc_gated_up_mix_fwd")
def _hc_up_mix_fwd_op(
    x_norm: jax.Array, mix: jax.Array, w_up: jax.Array, num_streams: int
) -> jax.Array:
  return hc_gated_up_mix_fwd_jax(x_norm, mix, w_up, num_streams)


@pallas.jax_op("tt_qwen4::hc_gated_up_mix_bwd")
def _hc_up_mix_bwd_op(
    x_norm: jax.Array,
    mix: jax.Array,
    w_up: jax.Array,
    dy: jax.Array,
    num_streams: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  return hc_gated_up_mix_bwd_jax(x_norm, mix, w_up, dy, num_streams)


def _hc_up_mix_setup_context(ctx, inputs, output):
  del output
  ctx.set_materialize_grads(False)
  x_norm, mix, w_up, num_streams = inputs
  ctx.save_for_backward(x_norm, mix, w_up)
  ctx.num_streams = num_streams


def _hc_up_mix_backward(ctx, dy):
  need_x, need_m, need_w, _ = ctx.needs_input_grad
  if dy is None or not (need_x or need_m or need_w):
    return None, None, None, None
  x_norm, mix, w_up = ctx.saved_tensors
  dx, dm, dw = _hc_up_mix_bwd_op(
      x_norm, mix, w_up, dy.contiguous(), ctx.num_streams
  )
  return (
      dx if need_x else None,
      dm if need_m else None,
      dw.to(w_up.dtype) if need_w else None,
      None,
  )


_hc_up_mix_fwd_op.register_autograd(
    _hc_up_mix_backward, setup_context=_hc_up_mix_setup_context
)


def _native_hc_gated_up_mix(
    x_norm: torch.Tensor,
    mix: torch.Tensor,
    w_up: torch.Tensor,
    num_streams: int,
) -> torch.Tensor:
  dim = x_norm.shape[-1] // num_streams
  up = torch.nn.functional.linear(mix, w_up).unflatten(-1, (num_streams, dim))
  x_s = x_norm.unflatten(-1, (num_streams, dim))
  return (torch.sigmoid(up.float()) * x_s.float()).mean(dim=-2).to(x_norm.dtype)


class _HcGatedUpMixSpmdFn(torch.autograd.Function):
  """SPMD-aware wrapper for ``hc_gated_up_mix``."""

  @staticmethod
  def forward(
      ctx,
      x_norm: torch.Tensor,
      mix: torch.Tensor,
      w_up: torch.Tensor,
      num_streams: int,
  ) -> torch.Tensor:
    ctx.set_materialize_grads(False)
    channels = x_norm.shape[-1]
    rank = mix.shape[-1]
    dim = channels // num_streams
    ctx.x_shape = x_norm.shape
    ctx.mix_shape = mix.shape
    ctx.w_dtype = w_up.dtype
    ctx.num_streams = int(num_streams)
    out_shape = (*x_norm.shape[:-1], dim)
    with spmd.no_typecheck():
      x_2d = x_norm.reshape(-1, channels).contiguous()
      mix_2d = mix.reshape(-1, rank).contiguous()
      w_2d = w_up.contiguous()
      out = _hc_up_mix_fwd_op(x_2d, mix_2d, w_2d, ctx.num_streams).reshape(
          out_shape
      )
    ctx.save_for_backward(x_2d, mix_2d, w_2d)
    return out

  @staticmethod
  def backward(ctx, dy):
    need_x, need_m, need_w, _ = ctx.needs_input_grad
    if dy is None or not (need_x or need_m or need_w):
      return None, None, None, None
    x_2d, mix_2d, w_2d = ctx.saved_tensors
    dim = ctx.x_shape[-1] // ctx.num_streams
    with spmd.no_typecheck():
      dx_2d, dm_2d, dw_2d = _hc_up_mix_bwd_op(
          x_2d,
          mix_2d,
          w_2d,
          dy.reshape(-1, dim).contiguous(),
          ctx.num_streams,
      )
      dx = dx_2d.reshape(ctx.x_shape) if need_x else None
      dm = dm_2d.reshape(ctx.mix_shape) if need_m else None
      dw = dw_2d.to(ctx.w_dtype) if need_w else None
    return dx, dm, dw, None


spmd.register_decomposition(_HcGatedUpMixSpmdFn, _native_hc_gated_up_mix)


def hc_gated_up_mix(
    x_norm: torch.Tensor,
    mix: torch.Tensor,
    w_up: torch.Tensor,
    num_streams: int = 4,
) -> torch.Tensor:
  """Fused VMEM Pallas Hyper-Connection up-proj + sigmoid gate + stream mean."""
  channels = x_norm.shape[-1]
  rank = mix.shape[-1]
  dim = channels // num_streams
  rows = x_norm.numel() // channels
  can_use_pallas = (
      x_norm.device.type == "tpu"
      and x_norm.dtype in _SUPPORTED_DTYPES
      and mix.dtype in _SUPPORTED_DTYPES
      and w_up.dtype in _SUPPORTED_DTYPES
      and channels == num_streams * dim
      and rank % 128 == 0
      and dim % 128 == 0
      and _hc_up_mix_block_rows(rows, dim, num_streams) > 0
      and not _has_sharded_last_dim(x_norm, mix)
  )
  if not can_use_pallas:
    return _native_hc_gated_up_mix(x_norm, mix, w_up, num_streams)
  if _is_spmd_type_checking():
    return _HcGatedUpMixSpmdFn.apply(x_norm, mix, w_up, num_streams)
  out_shape = (*x_norm.shape[:-1], dim)
  out = _hc_up_mix_fwd_op(
      x_norm.reshape(-1, channels).contiguous(),
      mix.reshape(-1, rank).contiguous(),
      w_up.contiguous(),
      int(num_streams),
  )
  return out.reshape(out_shape)


# ============================================================================
# Kernel 2: Fused VMEM GroupedOffsetRMSNorm
#   x_norm_TSD = (x_TSD * rsqrt(mean(x_TSD^2) + eps) * (1 + weight_SD))
# ============================================================================


def _hc_gnorm_block_rows(rows: int, dim: int) -> int:
  # Each (block_rows, dim) stream tile is 2*B_T*D bytes in bf16.
  # For D=2048, B_T=256 => 1 MiB/tile (4 MiB for 4 streams), well inside VMEM.
  target = 256 if vmem_limit_bytes() >= 64 * 1024 * 1024 else 128
  while target > 64 and rows % target != 0:
    target //= 2
  if rows % target != 0 or target % 8 != 0 or dim % 128 != 0:
    return 0
  return target


def _hc_gnorm_fwd_kernel(num_streams: int, dim: int, eps: float, x_ref, w_ref, o_ref):
  for s in range(num_streams):
    x_s = x_ref[:, pl.ds(s * dim, dim)].astype(jnp.float32)
    w_s = 1.0 + w_ref[:, pl.ds(s * dim, dim)].astype(jnp.float32)
    rstd = jax.lax.rsqrt(jnp.mean(x_s * x_s, axis=-1, keepdims=True) + eps)
    o_ref[:, pl.ds(s * dim, dim)] = (x_s * rstd * w_s).astype(o_ref.dtype)


def _hc_gnorm_bwd_kernel(
    num_streams: int, dim: int, eps: float, x_ref, w_ref, dy_ref, dx_ref, dw_ref
):
  @pl.when(pl.program_id(0) == 0)
  def _init_dw():
    dw_ref[...] = jnp.zeros_like(dw_ref)

  for s in range(num_streams):
    sl = pl.ds(s * dim, dim)
    x_s = x_ref[:, sl].astype(jnp.float32)
    w_s = 1.0 + w_ref[:, sl].astype(jnp.float32)
    dy_s = dy_ref[:, sl].astype(jnp.float32)
    rstd = jax.lax.rsqrt(jnp.mean(x_s * x_s, axis=-1, keepdims=True) + eps)
    n_s = x_s * rstd
    dw_ref[:, sl] = dw_ref[:, sl] + jnp.sum(dy_s * n_s, axis=0, keepdims=True)
    dn = dy_s * w_s
    dx_s = rstd * (dn - n_s * jnp.mean(dn * n_s, axis=-1, keepdims=True))
    dx_ref[:, sl] = dx_s.astype(dx_ref.dtype)


@pallas.jax_op("tt_qwen4::hc_grouped_rmsnorm_fwd")
def _hc_gnorm_fwd_op(
    x: jax.Array, w: jax.Array, num_streams: int, eps: float
) -> jax.Array:
  rows, channels = x.shape
  dim = channels // num_streams
  block_rows = _hc_gnorm_block_rows(rows, dim)
  return pl.pallas_call(
      lambda *refs: _hc_gnorm_fwd_kernel(num_streams, dim, eps, *refs),
      grid=(rows // block_rows,),
      in_specs=[
          pl.BlockSpec((block_rows, channels), lambda i: (i, 0)),
          pl.BlockSpec((1, channels), lambda i: (0, 0)),
      ],
      out_specs=pl.BlockSpec((block_rows, channels), lambda i: (i, 0)),
      out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel",),
          vmem_limit_bytes=vmem_limit_bytes(),
      ),
      name="hc_grouped_rmsnorm_fwd",
  )(x, w)


@pallas.jax_op("tt_qwen4::hc_grouped_rmsnorm_bwd")
def _hc_gnorm_bwd_op(
    x: jax.Array, w: jax.Array, dy: jax.Array, num_streams: int, eps: float
) -> tuple[jax.Array, jax.Array]:
  rows, channels = x.shape
  dim = channels // num_streams
  block_rows = _hc_gnorm_block_rows(rows, dim)
  return pl.pallas_call(
      lambda *refs: _hc_gnorm_bwd_kernel(num_streams, dim, eps, *refs),
      grid=(rows // block_rows,),
      in_specs=[
          pl.BlockSpec((block_rows, channels), lambda i: (i, 0)),
          pl.BlockSpec((1, channels), lambda i: (0, 0)),
          pl.BlockSpec((block_rows, channels), lambda i: (i, 0)),
      ],
      out_specs=[
          pl.BlockSpec((block_rows, channels), lambda i: (i, 0)),
          pl.BlockSpec((1, channels), lambda i: (0, 0)),
      ],
      out_shape=[
          jax.ShapeDtypeStruct(x.shape, x.dtype),
          jax.ShapeDtypeStruct((1, channels), jnp.float32),
      ],
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("arbitrary",),
          vmem_limit_bytes=vmem_limit_bytes(),
      ),
      name="hc_grouped_rmsnorm_bwd",
  )(x, w, dy)


def _hc_gnorm_setup(ctx, inputs, output):
  del output
  ctx.set_materialize_grads(False)
  x, w, num_streams, eps = inputs
  ctx.save_for_backward(x, w)
  ctx.num_streams = num_streams
  ctx.eps = eps


def _hc_gnorm_bwd(ctx, dy):
  need_x, need_w, _, _ = ctx.needs_input_grad
  if dy is None or not (need_x or need_w):
    return None, None, None, None
  x, w = ctx.saved_tensors
  dx, dw = _hc_gnorm_bwd_op(x, w, dy.contiguous(), ctx.num_streams, ctx.eps)
  return (
      dx if need_x else None,
      dw.reshape(w.shape) if need_w else None,
      None,
      None,
  )


_hc_gnorm_fwd_op.register_autograd(_hc_gnorm_bwd, setup_context=_hc_gnorm_setup)


def _native_hc_grouped_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, num_streams: int, eps: float
) -> torch.Tensor:
  dim = x.shape[-1] // num_streams
  x_g = x.unflatten(-1, (num_streams, dim)).float()
  rstd = torch.rsqrt(x_g.pow(2).mean(dim=-1, keepdim=True) + eps)
  w_g = (1.0 + weight.float()).view(num_streams, dim)
  return (x_g * rstd * w_g).flatten(-2).to(x.dtype)


class _HcGroupedRmsNormSpmdFn(torch.autograd.Function):
  @staticmethod
  def forward(ctx, x: torch.Tensor, weight: torch.Tensor, num_streams: int, eps: float):
    ctx.set_materialize_grads(False)
    channels = x.shape[-1]
    ctx.x_shape = x.shape
    ctx.w_shape = weight.shape
    ctx.w_dtype = weight.dtype
    ctx.num_streams = int(num_streams)
    ctx.eps = float(eps)
    with spmd.no_typecheck():
      x_2d = x.reshape(-1, channels).contiguous()
      w_2d = weight.to(torch.float32).reshape(1, channels).contiguous()
      out = _hc_gnorm_fwd_op(x_2d, w_2d, ctx.num_streams, ctx.eps).reshape(x.shape)
    ctx.save_for_backward(x_2d, w_2d)
    return out

  @staticmethod
  def backward(ctx, dy):
    need_x, need_w, _, _ = ctx.needs_input_grad
    if dy is None or not (need_x or need_w):
      return None, None, None, None
    x_2d, w_2d = ctx.saved_tensors
    channels = ctx.x_shape[-1]
    with spmd.no_typecheck():
      dx_2d, dw_2d = _hc_gnorm_bwd_op(
          x_2d, w_2d, dy.reshape(-1, channels).contiguous(), ctx.num_streams, ctx.eps
      )
      dx = dx_2d.reshape(ctx.x_shape) if need_x else None
      dw = dw_2d.reshape(ctx.w_shape).to(ctx.w_dtype) if need_w else None
    return dx, dw, None, None


spmd.register_decomposition(_HcGroupedRmsNormSpmdFn, _native_hc_grouped_rmsnorm)


def hc_grouped_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, num_streams: int = 4, eps: float = 1e-6
) -> torch.Tensor:
  """Fused VMEM Pallas GroupedOffsetRMSNorm for 4-stream Hyper-Connections."""
  channels = x.shape[-1]
  dim = channels // num_streams
  rows = x.numel() // channels
  can_use_pallas = (
      x.device.type == "tpu"
      and x.dtype in _SUPPORTED_DTYPES
      and channels == num_streams * dim
      and dim % 128 == 0
      and _hc_gnorm_block_rows(rows, dim) > 0
      and not _has_sharded_last_dim(x)
  )
  if not can_use_pallas:
    return _native_hc_grouped_rmsnorm(x, weight, num_streams, eps)
  if _is_spmd_type_checking():
    return _HcGroupedRmsNormSpmdFn.apply(x, weight, num_streams, float(eps))
  w_2d = weight.to(torch.float32).reshape(1, channels).contiguous()
  out = _hc_gnorm_fwd_op(
      x.reshape(-1, channels).contiguous(), w_2d, int(num_streams), float(eps)
  )
  return out.reshape(x.shape)


__all__ = ["hc_gated_up_mix", "hc_grouped_rmsnorm"]
