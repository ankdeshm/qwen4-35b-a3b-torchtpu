"""Standalone JAX baseline for Qwen4-35B-A3B Hyper-Connections GatedResidual
(GroupedGemmaRMSNorm + fused low-rank gated mix & combine injection gate).

Exact mathematical match to SGLang's `GatedResidual` in
`python/sglang/srt/layers/hyperconnection.py` for Qwen4-35B-A3B on TPU v5p:
  - hc_count = 4
  - hidden_size = 2048  (hc_count * hidden_size = 8192)
  - hc_lowrank = 256
  - hc_per_branch_norm = True (GroupedGemmaRMSNorm with group_size=2048, eps=1e-6)
  - Pre-packed load-time weights:
      * norm_scale:    f32[8192]       = (1.0 + norm_weight).astype(float32)
      * w_down_inject: bf16[260, 8192] = concat([w_down (256, 8192), w_inject (4, 8192)], axis=0)
      * w_up:          bf16[8192, 256]
  - Production token counts N in {2048, 128, 64, 1} (called 80x per step)
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

HC_COUNT = 4
HIDDEN_SIZE = 2048
HC_LOWRANK = 256
RMS_NORM_EPS = 1e-6


def computation(
    hyper_input: jax.Array,    # bf16[N, 8192]
    norm_scale: jax.Array,     # f32[8192] = 1.0 + norm_weight
    w_down_inject: jax.Array,  # bf16[260, 8192] = concat([w_down, w_inject], axis=0)
    w_up: jax.Array,           # bf16[8192, 256]
) -> tuple[jax.Array, jax.Array]:
    """Compute (mixed_input: bf16[N, 2048], inject_gate: bf16[N, 4])."""
    n = hyper_input.shape[0]
    # 1. GroupedGemmaRMSNorm (group_size = 2048, pre-offset f32 norm_scale)
    x_f32 = hyper_input.astype(jnp.float32).reshape(n, HC_COUNT, HIDDEN_SIZE)
    variance = jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True)
    x_norm = (x_f32 * jax.lax.rsqrt(variance + RMS_NORM_EPS)).reshape(
        n, HC_COUNT * HIDDEN_SIZE
    )
    x_norm = (x_norm * norm_scale).astype(jnp.bfloat16)

    # 2. Merged low-rank down projection + combine injection logits
    proj = jnp.matmul(
        x_norm, w_down_inject.T, preferred_element_type=jnp.float32
    ) / float(HC_COUNT)
    down = proj[:, :HC_LOWRANK]
    inject_logits = proj[:, HC_LOWRANK:]

    # 3. Low-rank up projection + gated branch mix
    down_act = jax.nn.silu(down).astype(jnp.bfloat16)
    up = jnp.matmul(down_act, w_up.T, preferred_element_type=jnp.float32)
    mix_gate = jax.nn.sigmoid(up).astype(jnp.bfloat16)

    mixed_input = jnp.mean(
        (
            mix_gate.reshape(n, HC_COUNT, HIDDEN_SIZE).astype(jnp.float32)
            * x_norm.reshape(n, HC_COUNT, HIDDEN_SIZE).astype(jnp.float32)
        ),
        axis=-2,
    ).astype(jnp.bfloat16)

    # 4. Combine injection gate: 2 * sigmoid((x_norm @ w_inject.T) / hc)
    inject_gate = (2.0 * jax.nn.sigmoid(inject_logits)).astype(jnp.bfloat16)

    return mixed_input, inject_gate


def get_inputs(n: int = 2048, seed: int = 42):
    key = jax.random.PRNGKey(seed)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    hyper_input = jax.random.normal(k1, (n, HC_COUNT * HIDDEN_SIZE), dtype=jnp.bfloat16)
    norm_scale = (
        1.0
        + jax.random.normal(k2, (HC_COUNT * HIDDEN_SIZE,), dtype=jnp.float32) * 0.1
    )
    w_down_inject = (
        jax.random.normal(
            k3, (HC_LOWRANK + HC_COUNT, HC_COUNT * HIDDEN_SIZE), dtype=jnp.bfloat16
        )
        * (1.0 / (HC_COUNT * HIDDEN_SIZE) ** 0.5)
    )
    w_up = (
        jax.random.normal(k4, (HC_COUNT * HIDDEN_SIZE, HC_LOWRANK), dtype=jnp.bfloat16)
        * (1.0 / HC_LOWRANK**0.5)
    )
    return [hyper_input, norm_scale, w_down_inject, w_up], []
