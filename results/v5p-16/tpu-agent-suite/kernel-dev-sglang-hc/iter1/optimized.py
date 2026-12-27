"""Fused Hyper-Connections GatedResidual (GroupedGemmaRMSNorm + low-rank gated mix + inject gate), Pallas TPU.

loaded: [
  kernel-optimization-index,
  hw-tpu-v5p,
  kernel-strategies,
  pallas-tpu-reference,
  pallas-core-mental-model,
  briefs,
  kernel-class-gemm-conv-epilogue,
  kernel-streaming-reduction,
  megacore,
  strat-mla-07,
  strat-mla-10,
  strat-sc-02,
  strat-sc-04,
  strat-sc-12,
  references/tpu-kernel-development/general_rules.md,
  references/tpu-kernel-development/tpu_hardware_facts.md,
  references/tpu-kernel-development/kernel_design_method.md,
  references/tpu-kernel-development/hw_probe_catalog.md,
  references/tpu-kernel-development/pallas_code_style.md,
  references/tpu-kernel-development/concepts/grid_blockspec.md,
  references/tpu-kernel-development/concepts/matmul.md,
  references/tpu-kernel-development/concepts/pipelining.md,
  references/tpu-kernel-development/design/fusion_boundary.md,
  references/tpu-kernel-development/design/partitioning.md,
  references/tpu-kernel-development/design/layout_precision.md,
  references/tpu-kernel-development/design/compute_units.md,
  references/tpu-kernel-development/design/pipelining.md,
  references/tpu-kernel-development/design/algorithm.md
]
"""

from __future__ import annotations

import functools
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Dimensions.
#   N         input token count (dynamic per call shape, static at trace time)
#   N_pad     N rounded up to hardware sublane alignment (decode path only when 2 <= N <= mxu_edge)
#   N_work    in-register row count for MXU contractions (max(sublanes, N_pad); 8 for N=1)
#   HC        hyper-connection branch count (4)
#   H         per-branch hidden dimension (2048)
#   D         total hyper-connection width = HC * H (8192)
#   R         low-rank bottleneck dimension (256)
#   R_TOT     merged down + inject projection rows = R + HC (260)
#   tn        prefill token tile extent (mxu_column_size = 128 on v5p)
#   nn        prefill token grid extent = cdiv(N, tn)
#   nc        active Megacore split count for decode = min(num_cores, 2)
#   nb_core   branches per core in decode stage 1 = HC // nc
#   bh        hidden slice width per core in decode stage 2 = H // nc

HC_COUNT = 4
HIDDEN_SIZE = 2048
TOTAL_DIM = HC_COUNT * HIDDEN_SIZE
HC_LOWRANK = 256
PROJ_DIM = HC_LOWRANK + HC_COUNT
RMS_NORM_EPS = 1e-6


# ---------------------------------------------------------------------------
# Tiling helpers (pure Python ints + runtime pltpu.get_tpu_info() queries)
# ---------------------------------------------------------------------------


def _get_hw_geometry(dtype: jnp.dtype) -> tuple[int, int, int, int, int]:
    """Read chip geometry at run time; never hardcode TPU hardware constants."""
    info = pltpu.get_tpu_info()
    num_cores = int(info.num_cores)
    num_lanes = int(info.num_lanes)
    sublane_tiling = int(info.get_sublane_tiling(dtype))
    mxu_edge = int(info.mxu_column_size)
    vmem_capacity = int(info.vmem_capacity_bytes)
    return num_cores, num_lanes, sublane_tiling, mxu_edge, vmem_capacity


def _prefill_tile_config(
    n_tokens: int, mxu_edge: int, vmem_capacity: int
) -> tuple[int, int, int]:
    """Compute prefill token tile size, grid extent, and scoped VMEM budget."""
    tn = mxu_edge  # Align token tile to 1x MXU column edge (128 on v5p) for 100% proj_T column fill
    nn = pl.cdiv(n_tokens, tn)
    # Working set at tn=128 is ~17.4 MiB (above default 15 MiB scoped limit, well below 64 MiB physical).
    # Allocate 75% of physical VMEM (capped at 48 MiB) so stationary weights fit with >30 MiB headroom.
    vmem_limit = min((vmem_capacity * 3) // 4, 48 * 1024 * 1024)
    return tn, nn, vmem_limit


def _decode_split_config(num_cores: int) -> tuple[int, int, int]:
    """Compute Megacore split factors for decode stage 1 (branches) and stage 2 (hidden halves)."""
    nc = 2 if (num_cores >= 2 and HC_COUNT % 2 == 0) else 1
    nb_core = HC_COUNT // nc
    bh = HIDDEN_SIZE // nc
    return nc, nb_core, bh


# ---------------------------------------------------------------------------
# Regime 1: Single-call weight-stationary fused prefill kernel (N > mxu_edge)
# ---------------------------------------------------------------------------


def kernel(
    # Inputs (Transfer: HBM -> VMEM via BlockSpec).
    x_vmem_ref,           # [tn, D] bf16        Memory: VMEM, double-buffered streamed token block
    scale_vmem_ref,       # [1, D] f32          Memory: VMEM, single-buffered stationary norm_scale
    w_di_vmem_ref,        # [R_TOT, D] bf16     Memory: VMEM, single-buffered stationary w_down_inject
    w_up_vmem_ref,        # [D, R] bf16         Memory: VMEM, single-buffered stationary w_up
    # Outputs (Write back: VMEM -> HBM via BlockSpec).
    mixed_out_vmem_ref,   # [tn, H] bf16        Memory: VMEM, double-buffered output mixed_input
    inject_out_vmem_ref,  # [tn, HC] bf16       Memory: VMEM, double-buffered output inject_gate
    *,
    n_tokens: int,
    has_tail: bool,
):
    """Fused single-call prefill kernel keeping all weights stationary in VMEM."""
    # 1. Grid index
    tile_i = pl.program_id(0)  # Token tile index along N

    # 2. Shape constants derived from refs
    tn, _ = x_vmem_ref.shape
    inv_hidden = 1.0 / float(HIDDEN_SIZE)
    inv_hc = 1.0 / float(HC_COUNT)

    # Optional tail mask for arbitrary N not divisible by tn (zero cost when has_tail=False)
    if has_tail:
        row_ids = jax.lax.broadcasted_iota(jnp.int32, (tn, 1), 0) + tile_i * tn  # [tn, 1] i32
        row_valid = row_ids < n_tokens  # [tn, 1] bool

    # 3. Stage 1 + Stage 2: 4-branch GroupedGemmaRMSNorm fused with merged down+inject projection.
    # Looping over 4 aligned [tn, H] (H=2048 = 16*128) slices eliminates the [N, 4, 2048] T(4,128)
    # HBM layout thrash, keeps f32 temporaries <= 1 MiB, and overlaps branch b's MXU matmul
    # with branch b+1's VPU RMSNorm.
    x_norm_branches = []
    proj_t_acc = None  # [R_TOT, tn] f32, Memory: Registers (accumulator across 4 branches)

    for b in range(HC_COUNT):
        col_start = b * HIDDEN_SIZE
        # Load: VMEM -> Registers (128-lane-aligned slice, zero relayout cost)
        x_b_bf16 = x_vmem_ref[:, pl.ds(col_start, HIDDEN_SIZE)]     # [tn, H] bf16, Registers
        scale_b = scale_vmem_ref[:, pl.ds(col_start, HIDDEN_SIZE)]  # [1, H] f32, Registers
        x_b_f32 = x_b_bf16.astype(jnp.float32)                      # [tn, H] f32, Registers
        if has_tail:
            # Mask out-of-bounds tail rows to 0.0 so rsqrt(0 + eps) stays finite.
            x_b_f32 = jnp.where(row_valid, x_b_f32, 0.0)

        var_b = jnp.sum(x_b_f32 * x_b_f32, axis=-1, keepdims=True) * inv_hidden  # [tn, 1] f32
        inv_rms_b = jax.lax.rsqrt(var_b + RMS_NORM_EPS)                          # [tn, 1] f32
        # Match base.py cast semantics: normalize in f32, scale by f32 norm_scale, cast to bf16.
        x_norm_b = ((x_b_f32 * inv_rms_b) * scale_b).astype(jnp.bfloat16)        # [tn, H] bf16
        x_norm_branches.append(x_norm_b)

        # Load: VMEM -> Registers (stationary weight branch slice)
        w_di_b = w_di_vmem_ref[:, pl.ds(col_start, HIDDEN_SIZE)]    # [R_TOT, H] bf16, Registers

        # Swap LHS/RHS: [R_TOT=260, H] @ [tn=128, H].T -> [260, 128] f32 on MXU.
        # Avoids padding 260 columns to 384 (+48% MXU waste); RHS transpose is absorbed free.
        proj_t_b = jax.lax.dot_general(
            w_di_b,
            x_norm_b,
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )  # [R_TOT, tn] f32, Registers
        proj_t_acc = proj_t_b if proj_t_acc is None else (proj_t_acc + proj_t_b)

    # Scale merged projection by 1 / HC_COUNT and split at 256 (multiple of 8 sublanes).
    proj_t = proj_t_acc * inv_hc             # [R_TOT, tn] f32, Registers
    down_t = proj_t[:HC_LOWRANK, :]          # [R, tn] f32, Registers
    inject_logits_t = proj_t[HC_LOWRANK:, :] # [HC, tn] f32, Registers

    # Apply SiLU in f32, cast to bf16, and transpose tiny [256, tn] -> [tn, 256] for Matmul 2.
    down_act = jax.nn.silu(down_t).astype(jnp.bfloat16).T  # [tn, R] bf16, Registers

    # Combine injection gate: transpose tiny [4, tn] in f32 before sigmoid+cast to avoid 4-sublane bf16 transpose.
    inject_gate = (2.0 * jax.nn.sigmoid(inject_logits_t.T)).astype(jnp.bfloat16)  # [tn, HC] bf16
    # Store: Registers -> VMEM
    inject_out_vmem_ref[...] = inject_gate

    # 4. Stage 3: 4-branch up projection + sigmoid + gated branch mix accumulation in f32.
    # Chunking into 4 branches keeps live up_b at 1 MiB and overlaps VPU sigmoid/mix with MXU up_b.
    mixed_acc = None  # [tn, H] f32, Memory: Registers
    for b in range(HC_COUNT):
        row_start = b * HIDDEN_SIZE
        # Load: VMEM -> Registers (stationary w_up slice)
        w_up_b = w_up_vmem_ref[pl.ds(row_start, HIDDEN_SIZE), :]  # [H, R] bf16, Registers

        # [tn, R] @ [H, R].T -> [tn, H] f32 on MXU (RHS transpose absorbed free).
        up_b = jax.lax.dot_general(
            down_act,
            w_up_b,
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )  # [tn, H] f32, Registers

        # Replicate base.py's explicit bf16 cast on mix_gate to stay bit-faithful on 5-sigma outliers.
        mix_gate_b = jax.nn.sigmoid(up_b).astype(jnp.bfloat16)  # [tn, H] bf16, Registers
        term_b = mix_gate_b.astype(jnp.float32) * x_norm_branches[b].astype(jnp.float32)  # [tn, H] f32
        mixed_acc = term_b if mixed_acc is None else (mixed_acc + term_b)

    # Store: Registers -> VMEM (auto-pipelined async DMA VMEM -> HBM)
    mixed_out_vmem_ref[...] = (mixed_acc * inv_hc).astype(jnp.bfloat16)


# ---------------------------------------------------------------------------
# Regime 2: Two-call Megacore split-hidden pipelined decode kernels (N <= mxu_edge)
# ---------------------------------------------------------------------------


def _decode_stage1_kernel(
    # Inputs (Transfer: HBM -> VMEM, double-buffered across branches per core).
    x_vmem_ref,               # [N_in, H] bf16      Memory: VMEM, 1 branch per step
    scale_vmem_ref,           # [1, H] f32          Memory: VMEM, 1 branch per step
    w_di_vmem_ref,            # [R_TOT, H] bf16     Memory: VMEM, 1 branch per step (half weights/core)
    # Outputs (Write back: VMEM -> HBM).
    x_norm_out_vmem_ref,      # [N_in, H] bf16      Memory: VMEM, normalized branch for stage 2
    down_partial_vmem_ref,    # [N_work, R] f32     Memory: VMEM, core partial sum of down logits
    inj_partial_vmem_ref,     # [N_work, HC] f32    Memory: VMEM, core partial sum of inject logits
    # Scratch (Memory: VMEM, strict (8, 128)-aligned accumulators carried across b_local).
    down_acc_scratch,         # [N_work, R] f32     Memory: VMEM
    inj_acc_scratch,          # [N_work, lanes] f32 Memory: VMEM (cols 0:HC active)
    *,
    nb_core: int,
    n_work: int,
    num_lanes: int,
):
    """Decode stage 1: per-core GroupedRMSNorm + half-width down/inject projection."""
    # 1. Grid index
    b_local = pl.program_id(1)  # Local branch index in [0, nb_core)

    # 2. Shape constants derived from refs
    n_in, _ = x_vmem_ref.shape
    inv_hidden = 1.0 / float(HIDDEN_SIZE)
    pad_lanes = num_lanes - HC_COUNT

    # 3. Init guard on first local branch
    @pl.when(b_local == 0)
    def _():
        down_acc_scratch[...] = jnp.zeros((n_work, HC_LOWRANK), dtype=jnp.float32)
        inj_acc_scratch[...] = jnp.zeros((n_work, num_lanes), dtype=jnp.float32)

    # 4. Load: VMEM -> Registers
    x_b_bf16 = x_vmem_ref[...]    # [N_in, H] bf16, Registers
    scale_b = scale_vmem_ref[...] # [1, H] f32, Registers
    w_di_b = w_di_vmem_ref[...]   # [R_TOT, H] bf16, Registers

    # 5. GroupedGemmaRMSNorm on full branch width H=2048
    x_b_f32 = x_b_bf16.astype(jnp.float32)                                   # [N_in, H] f32
    var_b = jnp.sum(x_b_f32 * x_b_f32, axis=-1, keepdims=True) * inv_hidden  # [N_in, 1] f32
    inv_rms_b = jax.lax.rsqrt(var_b + RMS_NORM_EPS)                          # [N_in, 1] f32
    x_norm_b = ((x_b_f32 * inv_rms_b) * scale_b).astype(jnp.bfloat16)        # [N_in, H] bf16

    # Store normalized branch to VMEM -> HBM for stage 2
    x_norm_out_vmem_ref[...] = x_norm_b

    # For N=1, broadcast [1, H] -> [8, H] in VREGs so MXU contraction and scratches stay (8,128)-aligned
    # with zero HBM padding.
    if n_in != n_work:
        x_norm_work = jnp.broadcast_to(x_norm_b, (n_work, HIDDEN_SIZE))  # [N_work, H] bf16
    else:
        x_norm_work = x_norm_b                                           # [N_work, H] bf16

    # 6. Contraction: [N_work, H] @ [R_TOT, H].T -> [N_work, R_TOT] f32 on MXU
    proj_b = jax.lax.dot_general(
        x_norm_work,
        w_di_b,
        (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )  # [N_work, R_TOT] f32, Registers

    down_b = proj_b[:, :HC_LOWRANK]                                         # [N_work, R] f32
    inj_b_padded = jnp.pad(proj_b[:, HC_LOWRANK:], ((0, 0), (0, pad_lanes)))  # [N_work, lanes] f32

    down_acc_scratch[...] = down_acc_scratch[...] + down_b
    inj_acc_scratch[...] = inj_acc_scratch[...] + inj_b_padded

    # 7. Finalizing store on last local branch
    @pl.when(b_local == nb_core - 1)
    def _():
        down_partial_vmem_ref[...] = down_acc_scratch[...]
        inj_partial_vmem_ref[...] = inj_acc_scratch[...][:, :HC_COUNT]


def _decode_stage2_kernel(
    # Inputs (Transfer: HBM -> VMEM).
    down_partial_vmem_ref,  # [nc, N_work, R] f32   Memory: VMEM, single-buffered constant across b
    inj_partial_vmem_ref,   # [nc, N_work, HC] f32  Memory: VMEM, single-buffered constant across b
    x_norm_vmem_ref,        # [N_in, bh] bf16       Memory: VMEM, double-buffered across 4 branches
    w_up_vmem_ref,          # [bh, R] bf16          Memory: VMEM, double-buffered across 4 branches
    # Outputs (Write back: VMEM -> HBM).
    mixed_out_vmem_ref,     # [N_in, bh] bf16       Memory: VMEM, core's disjoint half of mixed_input
    inject_dup_vmem_ref,    # [N_in, HC] bf16       Memory: VMEM, per-core slice of inject_gate
    # Scratch (Memory: VMEM, strict (8, 128)-aligned).
    down_act_scratch,       # [N_work, R] bf16      Memory: VMEM, silu(down) computed once at b=0
    mixed_acc_scratch,      # [N_work, bh] f32      Memory: VMEM, running sum across 4 branches
    *,
    n_work: int,
):
    """Decode stage 2: reduce partials in VMEM, stream half of w_up across 4 branches, emit outputs."""
    # 1. Grid index
    b_i = pl.program_id(1)  # Branch index in [0, HC_COUNT)

    # 2. Shape constants derived from refs
    n_in, bh = x_norm_vmem_ref.shape
    inv_hc = 1.0 / float(HC_COUNT)

    # 3. Init guard on branch 0: reduce partial down logits across cores and compute SiLU once
    @pl.when(b_i == 0)
    def _():
        down_sum = jnp.sum(down_partial_vmem_ref[...], axis=0) * inv_hc  # [N_work, R] f32
        down_act_scratch[...] = jax.nn.silu(down_sum).astype(jnp.bfloat16)
        mixed_acc_scratch[...] = jnp.zeros((n_work, bh), dtype=jnp.float32)

    # 4. Load: VMEM -> Registers
    down_act = down_act_scratch[...]  # [N_work, R] bf16, Registers
    w_up_b = w_up_vmem_ref[...]       # [bh, R] bf16, Registers
    x_norm_b = x_norm_vmem_ref[...]   # [N_in, bh] bf16, Registers
    if n_in != n_work:
        x_norm_work = jnp.broadcast_to(x_norm_b, (n_work, bh))  # [N_work, bh] bf16
    else:
        x_norm_work = x_norm_b                                  # [N_work, bh] bf16

    # 5. Up projection + sigmoid + gated branch mix accumulation
    up_b = jax.lax.dot_general(
        down_act,
        w_up_b,
        (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )  # [N_work, bh] f32, Registers

    mix_gate_b = jax.nn.sigmoid(up_b).astype(jnp.bfloat16)  # [N_work, bh] bf16, Registers
    term_b = mix_gate_b.astype(jnp.float32) * x_norm_work.astype(jnp.float32)  # [N_work, bh] f32
    mixed_acc_scratch[...] = mixed_acc_scratch[...] + term_b

    # 6. Finalizing store on last branch (b_i == HC_COUNT - 1)
    @pl.when(b_i == HC_COUNT - 1)
    def _():
        mixed_full = (mixed_acc_scratch[...] * inv_hc).astype(jnp.bfloat16)  # [N_work, bh] bf16
        inj_sum = jnp.sum(inj_partial_vmem_ref[...], axis=0) * inv_hc        # [N_work, HC] f32
        inj_full = (2.0 * jax.nn.sigmoid(inj_sum)).astype(jnp.bfloat16)      # [N_work, HC] bf16
        if n_in != n_work:
            mixed_out_vmem_ref[...] = mixed_full[:n_in, :]
            inject_dup_vmem_ref[...] = inj_full[:n_in, :]
        else:
            mixed_out_vmem_ref[...] = mixed_full
            inject_dup_vmem_ref[...] = inj_full


# ---------------------------------------------------------------------------
# Public entry point: computation()
# ---------------------------------------------------------------------------


def computation(
    hyper_input: jax.Array,    # bf16[N, 8192], Memory: HBM
    norm_scale: jax.Array,     # f32[8192], Memory: HBM
    w_down_inject: jax.Array,  # bf16[260, 8192], Memory: HBM
    w_up: jax.Array,           # bf16[8192, 256], Memory: HBM
) -> tuple[jax.Array, jax.Array]:
    """Compute (mixed_input: bf16[N, 2048], inject_gate: bf16[N, 4]) via Pallas TPU kernels."""
    n_tokens, total_dim = hyper_input.shape
    if total_dim != TOTAL_DIM:
        raise NotImplementedError(
            f"Expected hyper_input last dim {TOTAL_DIM}, got {total_dim}."
        )
    if norm_scale.shape != (TOTAL_DIM,):
        raise NotImplementedError(
            f"Expected norm_scale shape {(TOTAL_DIM,)}, got {norm_scale.shape}."
        )
    if w_down_inject.shape != (PROJ_DIM, TOTAL_DIM):
        raise NotImplementedError(
            f"Expected w_down_inject shape {(PROJ_DIM, TOTAL_DIM)}, got {w_down_inject.shape}."
        )
    if w_up.shape != (TOTAL_DIM, HC_LOWRANK):
        raise NotImplementedError(
            f"Expected w_up shape {(TOTAL_DIM, HC_LOWRANK)}, got {w_up.shape}."
        )

    num_cores, num_lanes, sublane_align, mxu_edge, vmem_capacity = _get_hw_geometry(
        hyper_input.dtype
    )
    # 2D view of tiny 32 KiB norm_scale so BlockSpec stays rank-2 (1, D) / (1, H).
    scale_2d = norm_scale.reshape(1, TOTAL_DIM)  # [1, D] f32

    # Regime 1: Prefill / large-batch (N > mxu_edge) -> single weight-stationary fused pallas_call.
    if n_tokens > mxu_edge:
        tn, nn, vmem_limit = _prefill_tile_config(n_tokens, mxu_edge, vmem_capacity)
        has_tail = (n_tokens % tn) != 0

        mixed_input, inject_gate = pl.pallas_call(
            functools.partial(kernel, n_tokens=n_tokens, has_tail=has_tail),
            out_shape=(
                jax.ShapeDtypeStruct((n_tokens, HIDDEN_SIZE), hyper_input.dtype),
                jax.ShapeDtypeStruct((n_tokens, HC_COUNT), hyper_input.dtype),
            ),
            grid=(nn,),
            in_specs=[
                pl.BlockSpec(
                    (tn, TOTAL_DIM),
                    lambda i: (i, 0),
                    pipeline_mode=pl.Buffered(2),
                    memory_space=pltpu.VMEM,
                ),
                pl.BlockSpec(
                    (1, TOTAL_DIM),
                    lambda i: (0, 0),
                    pipeline_mode=pl.Buffered(1),
                    memory_space=pltpu.VMEM,
                ),
                pl.BlockSpec(
                    (PROJ_DIM, TOTAL_DIM),
                    lambda i: (0, 0),
                    pipeline_mode=pl.Buffered(1),
                    memory_space=pltpu.VMEM,
                ),
                pl.BlockSpec(
                    (TOTAL_DIM, HC_LOWRANK),
                    lambda i: (0, 0),
                    pipeline_mode=pl.Buffered(1),
                    memory_space=pltpu.VMEM,
                ),
            ],
            out_specs=(
                pl.BlockSpec(
                    (tn, HIDDEN_SIZE),
                    lambda i: (i, 0),
                    pipeline_mode=pl.Buffered(2),
                    memory_space=pltpu.VMEM,
                ),
                pl.BlockSpec(
                    (tn, HC_COUNT),
                    lambda i: (i, 0),
                    pipeline_mode=pl.Buffered(2),
                    memory_space=pltpu.VMEM,
                ),
            ),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel",),
                vmem_limit_bytes=vmem_limit,
            ),
            debug=True,
        )(hyper_input, scale_2d, w_down_inject, w_up)
        return mixed_input, inject_gate

    # Regime 2: Decode / small-batch (N <= mxu_edge) -> two-call Megacore split-hidden pipeline.
    nc, nb_core, bh = _decode_split_config(num_cores)

    # Zero-padding fast paths for N=1 (broadcast inside VREGs) and N % sublane_align == 0 (N=64, 128).
    if n_tokens == 1:
        x_in = hyper_input
        n_in = 1
        n_work = sublane_align
        needs_unpad = False
    elif (n_tokens % sublane_align) == 0:
        x_in = hyper_input
        n_in = n_tokens
        n_work = n_tokens
        needs_unpad = False
    else:
        n_pad = pl.cdiv(n_tokens, sublane_align) * sublane_align
        x_in = jnp.pad(hyper_input, ((0, n_pad - n_tokens), (0, 0)))
        n_in = n_pad
        n_work = n_pad
        needs_unpad = True

    # Stage 1: split 4 branches across nc Megacore cores (each reads half of w_down_inject).
    x_norm, down_partial, inj_partial = pl.pallas_call(
        functools.partial(
            _decode_stage1_kernel,
            nb_core=nb_core,
            n_work=n_work,
            num_lanes=num_lanes,
        ),
        out_shape=(
            jax.ShapeDtypeStruct((n_in, TOTAL_DIM), hyper_input.dtype),
            jax.ShapeDtypeStruct((nc, n_work, HC_LOWRANK), jnp.float32),
            jax.ShapeDtypeStruct((nc, n_work, HC_COUNT), jnp.float32),
        ),
        grid=(nc, nb_core),
        in_specs=[
            pl.BlockSpec(
                (n_in, HIDDEN_SIZE),
                lambda c, b: (0, c * nb_core + b),
                pipeline_mode=pl.Buffered(2),
                memory_space=pltpu.VMEM,
            ),
            pl.BlockSpec(
                (1, HIDDEN_SIZE),
                lambda c, b: (0, c * nb_core + b),
                pipeline_mode=pl.Buffered(2),
                memory_space=pltpu.VMEM,
            ),
            pl.BlockSpec(
                (PROJ_DIM, HIDDEN_SIZE),
                lambda c, b: (0, c * nb_core + b),
                pipeline_mode=pl.Buffered(2),
                memory_space=pltpu.VMEM,
            ),
        ],
        out_specs=(
            pl.BlockSpec(
                (n_in, HIDDEN_SIZE),
                lambda c, b: (0, c * nb_core + b),
                pipeline_mode=pl.Buffered(2),
                memory_space=pltpu.VMEM,
            ),
            pl.BlockSpec(
                (None, n_work, HC_LOWRANK),
                lambda c, b: (c, 0, 0),
                pipeline_mode=pl.Buffered(1),
                memory_space=pltpu.VMEM,
            ),
            pl.BlockSpec(
                (None, n_work, HC_COUNT),
                lambda c, b: (c, 0, 0),
                pipeline_mode=pl.Buffered(1),
                memory_space=pltpu.VMEM,
            ),
        ),
        scratch_shapes=[
            pltpu.VMEM((n_work, HC_LOWRANK), jnp.float32),
            pltpu.VMEM((n_work, num_lanes), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary"),
        ),
        debug=True,
    )(x_in, scale_2d, w_down_inject)

    # Stage 2: split HIDDEN_SIZE=2048 across nc Megacore cores (each reads half of w_up across 4 branches).
    mixed_input, inject_dup = pl.pallas_call(
        functools.partial(_decode_stage2_kernel, n_work=n_work),
        out_shape=(
            jax.ShapeDtypeStruct((n_in, HIDDEN_SIZE), hyper_input.dtype),
            jax.ShapeDtypeStruct((nc, n_in, HC_COUNT), hyper_input.dtype),
        ),
        grid=(nc, HC_COUNT),
        in_specs=[
            pl.BlockSpec(
                (nc, n_work, HC_LOWRANK),
                lambda c, b: (0, 0, 0),
                pipeline_mode=pl.Buffered(1),
                memory_space=pltpu.VMEM,
            ),
            pl.BlockSpec(
                (nc, n_work, HC_COUNT),
                lambda c, b: (0, 0, 0),
                pipeline_mode=pl.Buffered(1),
                memory_space=pltpu.VMEM,
            ),
            pl.BlockSpec(
                (n_in, bh),
                lambda c, b: (0, nc * b + c),
                pipeline_mode=pl.Buffered(2),
                memory_space=pltpu.VMEM,
            ),
            pl.BlockSpec(
                (bh, HC_LOWRANK),
                lambda c, b: (nc * b + c, 0),
                pipeline_mode=pl.Buffered(2),
                memory_space=pltpu.VMEM,
            ),
        ],
        out_specs=(
            pl.BlockSpec(
                (n_in, bh),
                lambda c, b: (0, c),
                pipeline_mode=pl.Buffered(1),
                memory_space=pltpu.VMEM,
            ),
            pl.BlockSpec(
                (None, n_in, HC_COUNT),
                lambda c, b: (c, 0, 0),
                pipeline_mode=pl.Buffered(1),
                memory_space=pltpu.VMEM,
            ),
        ),
        scratch_shapes=[
            pltpu.VMEM((n_work, HC_LOWRANK), hyper_input.dtype),
            pltpu.VMEM((n_work, bh), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary"),
        ),
        debug=True,
    )(down_partial, inj_partial, x_norm, w_up)

    inject_gate = inject_dup[0]  # Major-axis slice from [nc, n_in, HC] -> [n_in, HC]
    if needs_unpad:
        mixed_input = mixed_input[:n_tokens, :]
        inject_gate = inject_gate[:n_tokens, :]
    return mixed_input, inject_gate


def _make_sample_inputs(n: int, seed: int = 1024):
    key = jax.random.PRNGKey(seed)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    hyper_input = jax.random.normal(k1, (n, TOTAL_DIM), dtype=jnp.bfloat16)
    norm_scale = (
        1.0 + jax.random.normal(k2, (TOTAL_DIM,), dtype=jnp.float32) * 0.1
    ).astype(jnp.float32)
    w_down_inject = (
        jax.random.normal(k3, (PROJ_DIM, TOTAL_DIM), dtype=jnp.bfloat16)
        * (1.0 / (TOTAL_DIM**0.5))
    ).astype(jnp.bfloat16)
    w_up = (
        jax.random.normal(k4, (TOTAL_DIM, HC_LOWRANK), dtype=jnp.bfloat16)
        * (1.0 / (HC_LOWRANK**0.5))
    ).astype(jnp.bfloat16)
    return hyper_input, norm_scale, w_down_inject, w_up


def main():
    """Verify eager and JIT compilation across all served token counts (N=2048, 64, 1, 128)."""
    jitted_computation = jax.jit(computation)
    for n in (2048, 64, 1, 128):
        args = _make_sample_inputs(n)
        print(f"Testing N={n} without JIT...")
        out_mixed, out_inject = computation(*args)
        jax.block_until_ready((out_mixed, out_inject))
        print(
            f"  eager shapes: mixed={out_mixed.shape} {out_mixed.dtype}, "
            f"inject={out_inject.shape} {out_inject.dtype}"
        )

        print(f"Testing N={n} with JIT...")
        jit_mixed, jit_inject = jitted_computation(*args)
        jax.block_until_ready((jit_mixed, jit_inject))
        print(
            f"  jit shapes:   mixed={jit_mixed.shape} {jit_mixed.dtype}, "
            f"inject={jit_inject.shape} {jit_inject.dtype}"
        )


if __name__ == "__main__":
    main()
