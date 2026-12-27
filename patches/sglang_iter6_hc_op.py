# SPDX-License-Identifier: Apache-2.0
"""Fused TPU Pallas Hyper-Connections GatedResidual (mix + combine) for Qwen4-Exp.

NOTE: PEP 563 (`from __future__ import annotations`) must remain disabled here
so `cpu_export_jax_op` sees real `jax.Array` type annotations.
"""

from threading import Lock
from typing import Callable, Optional

import torch

_HC_COUNT = 4
_HIDDEN_SIZE = 2048
_TOTAL_DIM = _HC_COUNT * _HIDDEN_SIZE
_HC_LOWRANK = 256
_PROJ_DIM = _HC_LOWRANK + _HC_COUNT

_OPS: Optional[tuple[Callable, Callable]] = None
_OPS_LOCK = Lock()


def supports_hc_gated_residual(
    hyper_input: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    hc_lowrank: int,
    hc_per_branch_norm: bool,
) -> bool:
    return (
        hc_count == _HC_COUNT
        and hidden_size == _HIDDEN_SIZE
        and hc_lowrank == _HC_LOWRANK
        and hc_per_branch_norm
        and hyper_input.dim() == 2
        and hyper_input.shape[0] > 0
        and hyper_input.shape[1] == _TOTAL_DIM
        and hyper_input.dtype == torch.bfloat16
        and hyper_input.device.type == "tpu"
    )


def register_ops() -> None:
    global _OPS
    with _OPS_LOCK:
        if _OPS is not None:
            return

        import jax

        from sglang_tpu.kernels.hc_gated_residual import (
            computation as hc_mix_gate_pallas,
            hc_combine_pallas,
        )
        from sglang_tpu.pallas_jax_op import cpu_export_jax_op

        def _mix_gate(
            hyper_input: jax.Array,
            norm_scale: jax.Array,
            w_down_inject: jax.Array,
            w_up: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            return hc_mix_gate_pallas(hyper_input, norm_scale, w_down_inject, w_up)

        def _combine(
            hyper_input: jax.Array,
            block_output: jax.Array,
            inject_gate: jax.Array,
        ) -> jax.Array:
            return hc_combine_pallas(hyper_input, block_output, inject_gate)

        mix_op = cpu_export_jax_op("sglang_tpu_pallas::hc_gated_residual_mix", _mix_gate)
        comb_op = cpu_export_jax_op("sglang_tpu_pallas::hc_gated_residual_combine", _combine)
        _OPS = (mix_op, comb_op)


def hc_mix_gate(
    hyper_input: torch.Tensor,
    norm_scale: torch.Tensor,
    w_down_inject: torch.Tensor,
    w_up: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if _OPS is None:
        register_ops()
    return _OPS[0](hyper_input, norm_scale, w_down_inject, w_up)


def hc_combine(
    hyper_input: torch.Tensor,
    block_output: torch.Tensor,
    inject_gate: torch.Tensor,
) -> torch.Tensor:
    if _OPS is None:
        register_ops()
    return _OPS[1](hyper_input, block_output, inject_gate)
