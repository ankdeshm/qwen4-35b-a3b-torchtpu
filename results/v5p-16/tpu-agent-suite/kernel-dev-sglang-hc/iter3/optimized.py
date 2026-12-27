"""Fused Hyper-Connections GatedResidual (pipelined step-0 weight DMA, zero-spill tr=8/bf16-only/tk=2048/th=128 prefill, zero-spill decode), Pallas TPU.

loaded: [
  kernel-optimization-index,
  hw-tpu-v5p,
  kernel-strategies,
  xprof-counters-that-mislead,
  pallas-tpu-reference,
  pallas-core-mental-model,
  briefs,
  kernel-class-gemm-conv-epilogue,
  kernel-streaming-reduction,
  megacore,
  strat-mla-15,
  strat-mla-07,
  strat-mla-10,
  strat-mla-11,
  strat-sc-02,
  strat-sc-08,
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
  references/tpu-kernel-development/design/algorithm.md,
  references/tpu-kernel-development/design/cross_area_moves.md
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
#   N_in      input row count seen by decode kernels (1 for N=1; N rounded up to sublane_align otherwise)
#   N_work    in-register row count for decode MXU contractions (max(sublane_align, N_in))
#   HC        hyper-connection branch count (4)
#   H         per-branch hidden dimension (2048)
#   D         total hyper-connection width = HC * H (8192)
#   R         low-rank bottleneck dimension (256)
#   R_TOT     merged down + inject projection rows = R + HC (260)
#   tn        prefill token tile extent (mxu_column_size = 128 on v5p)
#   nn        total prefill token tile count = cdiv(N, tn)
#   nc        active Megacore parallel core count (2 on v5p when divisible, else 1)
#   nn_core   prefill token tiles per Megacore core = nn // nc
#   tr        RMSNorm row strip height = sublane_align (8 on v5p; keeps 48 f32 VREGs <= 64 VREG file)
#   th        Stage 3 output column sub-tile width = mxu_edge (128 on v5p; keeps 16-VREG acc_h spill-free)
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
    n_tokens: int, num_cores: int, sublane_align: int, mxu_edge: int, vmem_capacity: int
) -> tuple[int, int, int, int, int, int]:
    """Compute prefill tile sizes, 2D Megacore grid, spill-free sub-tiles, and VMEM budget."""
    tn = mxu_edge  # 1x MXU column edge (128 on v5p): unique optimum balancing MXU fill & prologue
    nn = pl.cdiv(n_tokens, tn)
    nc = 2 if (num_cores >= 2 and nn % 2 == 0) else 1
    nn_core = nn // nc
    tr = min(tn, sublane_align)  # 8 rows -> [8, 2048] f32 = 16+16+16 = 48 <= 64 VREGs (0 spills)
    th = min(HIDDEN_SIZE, mxu_edge)  # 128 cols -> 16-VREG acc_h + 16 down_act + 16 up + 16 xn <= 64
    # Live working set is ~16.60 MiB (above default 15 MiB scoped limit, well below 64 MiB physical).
    vmem_limit = min((vmem_capacity * 3) // 4, 48 * 1024 * 1024)
    return tn, nc, nn_core, tr, th, vmem_limit


def _decode_split_config(
    num_cores: int, sublane_align: int
) -> tuple[int, int, int, int]:
    """Compute Megacore split factors and spill-free RMSNorm strip height for decode kernels."""
    nc = 2 if (num_cores >= 2 and HC_COUNT % 2 == 0) else 1
    nb_core = HC_COUNT // nc
    bh = HIDDEN_SIZE // nc
    tr = sublane_align  # 8 rows -> 48 <= 64 VREGs (kills 228 VREG spills at N=128)
    return nc, nb_core, bh, tr


# ---------------------------------------------------------------------------
# Pure array helpers (exact algebraic identities: sigmoid -> tanh)
# ---------------------------------------------------------------------------


def _half_silu_bf16(down_f32: jax.Array) -> jax.Array:
    """Compute (0.5 * silu(down_f32)).astype(bf16) via hardware EUP tanh (1.00x vs sigmoid 2.28x).

    Exact identity: 0.5 * x * sigmoid(x) = (0.25 * x) * (tanh(0.5 * x) + 1.0).
    Folding 0.5 here decrements only the exponent (zero mantissa loss) so Stage 3 matmul
    produces 0.5 * up directly with zero extra MXU/VPU ops.
    """
    return ((0.25 * down_f32) * (jnp.tanh(0.5 * down_f32) + 1.0)).astype(jnp.bfloat16)


def _inject_gate_bf16(inject_logits_f32: jax.Array) -> jax.Array:
    """Compute (2.0 * sigmoid(z)).astype(bf16) = (tanh(0.5 * z) + 1.0).astype(bf16)."""
    return (jnp.tanh(0.5 * inject_logits_f32) + 1.0).astype(jnp.bfloat16)


# ---------------------------------------------------------------------------
# Ref helpers (spill-free stage builders)
# ---------------------------------------------------------------------------


def _rmsnorm_branch_to_bf16_scratch(
    x_vmem_ref,           # [tn, D] bf16          Memory: VMEM
    scale_vmem_ref,       # [1, D] f32            Memory: VMEM
    x_norm_bf16_scratch,  # [HC, tn, H] bf16      Memory: VMEM
    *,
    branch_idx: int,
    tn: int,
    tr: int,
    tile_idx,
    n_tokens: int,
    has_tail: bool,
):
    """Run GroupedGemmaRMSNorm on one branch in tr=8-row strips into single bf16 scratch.

    Keeping only x_norm_bf16_scratch (dropping f32 scratch) deletes 1,024 VSTs/tile and 4 MiB VMEM,
    while tr=8 keeps live VREGs at 16 (scale_b) + 16 (x_sub_f32) + 16 (x_sub_f32^2) = 48 <= 64.
    """
    col_start = branch_idx * HIDDEN_SIZE
    inv_hidden = 1.0 / float(HIDDEN_SIZE)
    # Load: VMEM -> Registers ([1, H] f32 = 16 VREGs, reused across all tn // tr strips).
    scale_b = scale_vmem_ref[:, pl.ds(col_start, HIDDEN_SIZE)]  # [1, H] f32, Registers

    for r in range(0, tn, tr):
        # Load: VMEM -> Registers ([tr, H] bf16 -> [tr, H] f32 = 16 VREGs).
        x_sub_bf16 = x_vmem_ref[pl.ds(r, tr), pl.ds(col_start, HIDDEN_SIZE)]  # [tr, H] bf16
        x_sub_f32 = x_sub_bf16.astype(jnp.float32)                            # [tr, H] f32
        if has_tail:
            # Mask out-of-bounds tail rows to 0.0 so rsqrt(0.0 + eps) stays finite.
            row_ids = (
                jax.lax.broadcasted_iota(jnp.int32, (tr, 1), 0) + tile_idx * tn + r
            )  # [tr, 1] i32
            x_sub_f32 = jnp.where(row_ids < n_tokens, x_sub_f32, 0.0)

        var_sub = jnp.sum(x_sub_f32 * x_sub_f32, axis=-1, keepdims=True) * inv_hidden  # [tr, 1] f32
        inv_rms_sub = jax.lax.rsqrt(var_sub + RMS_NORM_EPS)                            # [tr, 1] f32
        x_norm_sub_bf16 = ((x_sub_f32 * inv_rms_sub) * scale_b).astype(jnp.bfloat16)   # [tr, H] bf16

        # Store: Registers -> VMEM (single bf16 scratch matches base.py x_norm quantization).
        x_norm_bf16_scratch[branch_idx, pl.ds(r, tr), :] = x_norm_sub_bf16


def _mm1_branch_to_acc(
    w_di_scratch,         # [HC, R_TOT, H] bf16   Memory: VMEM
    x_norm_bf16_scratch,  # [HC, tn, H] bf16      Memory: VMEM
    down_acc_scratch,     # [R, tn] f32           Memory: VMEM (8,128)-aligned
    inj_acc_scratch,      # [sublane, tn] f32     Memory: VMEM (8,128)-aligned
    *,
    branch_idx: int,
    sublane_align: int,
):
    """Run one full-branch swapped Matmul 1 (tk=2048) and update aligned VMEM accumulators.

    Accumulating into 132 KiB down/inj VMEM scratches avoids holding 33-VREG proj_t live across
    interleaved RMSNorm(b+1) and avoids dual-live 66-VREG conflicts; b=0 stores directly without
    zero-init and b=HC-1 returns (down_t, inj_t) directly without final scratch write/reload.
    """
    # Load: VMEM -> Registers (full branch width H=2048 streamed through MXU in one dot_general).
    w_di_b = w_di_scratch[branch_idx, :, :]         # [R_TOT, H] bf16, Registers
    x_norm_b = x_norm_bf16_scratch[branch_idx, :, :]  # [tn, H] bf16, Registers

    # Swapped [260, 2048] @ [128, 2048].T -> [260, 128] f32 (100% MXU col fill, free RHS transpose).
    proj_t_b = jax.lax.dot_general(
        w_di_b,
        x_norm_b,
        (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )  # [R_TOT, tn] f32, Registers

    down_b = proj_t_b[:HC_LOWRANK, :]  # [R, tn] f32, Registers
    inj_b = proj_t_b[HC_LOWRANK:, :]   # [HC, tn] f32, Registers
    inj_pad_rows = sublane_align - HC_COUNT

    if branch_idx == 0:
        down_acc_scratch[...] = down_b
        if inj_pad_rows > 0:
            inj_acc_scratch[...] = jnp.pad(inj_b, ((0, inj_pad_rows), (0, 0)))
        else:
            inj_acc_scratch[...] = inj_b
        return None, None
    elif branch_idx < HC_COUNT - 1:
        down_acc_scratch[...] = down_acc_scratch[...] + down_b
        if inj_pad_rows > 0:
            inj_acc_scratch[...] = inj_acc_scratch[...] + jnp.pad(
                inj_b, ((0, inj_pad_rows), (0, 0))
            )
        else:
            inj_acc_scratch[...] = inj_acc_scratch[...] + inj_b
        return None, None
    else:
        down_t = down_acc_scratch[...] + down_b                 # [R, tn] f32, Registers
        inj_t = inj_acc_scratch[...][:HC_COUNT, :] + inj_b      # [HC, tn] f32, Registers
        return down_t, inj_t


# ---------------------------------------------------------------------------
# Regime 1: Single-call weight-stationary fused prefill kernel (N > mxu_edge)
# ---------------------------------------------------------------------------


def kernel(
    # Inputs.
    x_vmem_ref,           # [tn, D] bf16          Memory: VMEM, double-buffered streamed token tile
    scale_vmem_ref,       # [1, D] f32            Memory: VMEM, single-buffered stationary norm_scale
    w_di_hbm_ref,         # [R_TOT, D] bf16       Memory: HBM (pl.ANY), whole array
    w_up_hbm_ref,         # [D, R] bf16           Memory: HBM (pl.ANY), whole array
    # Outputs.
    mixed_out_vmem_ref,   # [tn, H] bf16          Memory: VMEM, double-buffered output mixed_input
    inject_out_vmem_ref,  # [tn, HC] bf16         Memory: VMEM, double-buffered output inject_gate
    # Scratch (Memory: VMEM / SEMAPHORE, persistent across step_i on each Megacore core).
    w_di_scratch,         # [HC, R_TOT, H] bf16   Memory: VMEM, stationary per-branch w_down_inject
    w_up_scratch,         # [D, R] bf16           Memory: VMEM, stationary w_up copy
    x_norm_bf16_scratch,  # [HC, tn, H] bf16      Memory: VMEM, single normalized bf16 branch scratch
    down_acc_scratch,     # [R, tn] f32           Memory: VMEM, (8,128)-aligned MM1 down accumulator
    inj_acc_scratch,      # [sublane, tn] f32     Memory: VMEM, (8,128)-aligned MM1 inject accumulator
    mixed_acc_scratch,    # [tn, H] f32           Memory: VMEM, step-0 Stage-3 branch accumulator
    w_di_sem0,            # DMA semaphore for w_down_inject branch 0
    w_di_sem1,            # DMA semaphore for w_down_inject branch 1
    w_di_sem2,            # DMA semaphore for w_down_inject branch 2
    w_di_sem3,            # DMA semaphore for w_down_inject branch 3
    w_up_sem0,            # DMA semaphore for w_up branch 0
    w_up_sem1,            # DMA semaphore for w_up branch 1
    w_up_sem2,            # DMA semaphore for w_up branch 2
    w_up_sem3,            # DMA semaphore for w_up branch 3
    *,
    nn_core: int,
    sublane_align: int,
    tr: int,
    th: int,
    n_tokens: int,
    has_tail: bool,
):
    """Fused prefill kernel with 1-at-a-time step-0 weight pipeline and zero-spill steady state."""
    # 1. Grid indices
    core_i = pl.program_id(0)  # Megacore parallel core index in [0, nc)
    step_i = pl.program_id(1)  # Sequential per-core token step in [0, nn_core)
    tile_idx = core_i * nn_core + step_i

    # 2. Shape constants derived from refs
    tn, _ = x_vmem_ref.shape
    inv_hc = 1.0 / float(HC_COUNT)
    inv_2hc = 1.0 / float(2 * HC_COUNT)  # 0.125: absorbs outer 0.5 from sigmoid=(tanh(0.5*u)+1)/2

    # 3. Semaphore list aliases
    w_di_sems = (w_di_sem0, w_di_sem1, w_di_sem2, w_di_sem3)
    w_up_sems = (w_up_sem0, w_up_sem1, w_up_sem2, w_up_sem3)

    # 4. Step 0 (cold-start per Megacore core): pipeline strictly ONE ~1.0 MiB weight copy at a time
    # in consumption order (w_di[0..3] -> w_up[0..3]) so copies never contend on core HBM bandwidth.
    # Every started DMA is awaited unconditionally inside this same pl.when block.
    @pl.when(step_i == 0)
    def _():
        w_di_copies = [
            pltpu.make_async_copy(
                w_di_hbm_ref.at[:, pl.ds(b * HIDDEN_SIZE, HIDDEN_SIZE)],
                w_di_scratch.at[b],
                w_di_sems[b],
            )
            for b in range(HC_COUNT)
        ]
        w_up_copies = [
            pltpu.make_async_copy(
                w_up_hbm_ref.at[pl.ds(b * HIDDEN_SIZE, HIDDEN_SIZE), :],
                w_up_scratch.at[pl.ds(b * HIDDEN_SIZE, HIDDEN_SIZE), :],
                w_up_sems[b],
            )
            for b in range(HC_COUNT)
        ]

        # Transfer: HBM -> VMEM (start only w_di[0], 1.016 MiB, getting 100% core HBM BW during RMSNorm).
        w_di_copies[0].start()

        # Stage 1: all 4 RMSNorm branches (~0.85 us) overlap w_di[0] (~0.94 us).
        for b in range(HC_COUNT):
            _rmsnorm_branch_to_bf16_scratch(
                x_vmem_ref,
                scale_vmem_ref,
                x_norm_bf16_scratch,
                branch_idx=b,
                tn=tn,
                tr=tr,
                tile_idx=tile_idx,
                n_tokens=n_tokens,
                has_tail=has_tail,
            )

        # Stage 2: pipeline w_di[b+1] behind MM1(b), and w_up[0] behind MM1(3) + SiLU + inject.
        w_di_copies[0].wait()
        down_t = None
        inj_t = None
        for b in range(HC_COUNT):
            if b < HC_COUNT - 1:
                w_di_copies[b + 1].start()
            else:
                w_up_copies[0].start()
            down_t, inj_t = _mm1_branch_to_acc(
                w_di_scratch,
                x_norm_bf16_scratch,
                down_acc_scratch,
                inj_acc_scratch,
                branch_idx=b,
                sublane_align=sublane_align,
            )
            if b < HC_COUNT - 1:
                w_di_copies[b + 1].wait()

        # Transpose in f32 BEFORE bf16 cast so down_act_half lands in packed (8,128)(2,1) layout
        # (emits MATMUL_PACKED, 0 MATMUL_LMR).
        down_f32 = (down_t * inv_hc).T                            # [tn, R] f32, Registers
        down_act_half = _half_silu_bf16(down_f32)                 # [tn, R] bf16, Registers
        inject_out_vmem_ref[...] = _inject_gate_bf16((inj_t * inv_hc).T)

        # Stage 3 (step 0): pipeline w_up[b+1] behind branch b in th=128-col spill-free strips.
        w_up_copies[0].wait()
        for b in range(HC_COUNT):
            if b < HC_COUNT - 1:
                w_up_copies[b + 1].start()
            row_start = b * HIDDEN_SIZE
            for h0 in range(0, HIDDEN_SIZE, th):
                w_up_bh = w_up_scratch[pl.ds(row_start + h0, th), :]  # [th, R] bf16, Registers
                half_up_bh = jax.lax.dot_general(
                    down_act_half,
                    w_up_bh,
                    (((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )  # [tn, th] f32, Registers
                # Load bf16 scratch and widen onto 45%-idle VALU inside MXU window (matches base.py).
                xn_bh = x_norm_bf16_scratch[b, :, pl.ds(h0, th)].astype(jnp.float32)  # [tn, th] f32
                term_bh = (jnp.tanh(half_up_bh) + 1.0) * xn_bh                         # [tn, th] f32
                if b == 0:
                    mixed_acc_scratch[:, pl.ds(h0, th)] = term_bh
                elif b < HC_COUNT - 1:
                    mixed_acc_scratch[:, pl.ds(h0, th)] = (
                        mixed_acc_scratch[:, pl.ds(h0, th)] + term_bh
                    )
                else:
                    mixed_out_vmem_ref[:, pl.ds(h0, th)] = (
                        (mixed_acc_scratch[:, pl.ds(h0, th)] + term_bh) * inv_2hc
                    ).astype(jnp.bfloat16)
            if b < HC_COUNT - 1:
                w_up_copies[b + 1].wait()

    # 5. Steady state (steps 1..nn_core-1): straight-line, zero-barrier, zero-DMA, zero-spill body.
    # Interleaves RMSNorm(b+1) with MM1(b) so 75% of RMSNorm hides inside MM1's 4,352 MXU cycles,
    # then runs Stage 3 h0-outer (th=128 -> 16-VREG acc_h) / b-inner with zero mixed_acc VMEM traffic.
    if nn_core > 1:

        @pl.when(step_i != 0)
        def _():
            down_t = None
            inj_t = None
            for b in range(HC_COUNT):
                _rmsnorm_branch_to_bf16_scratch(
                    x_vmem_ref,
                    scale_vmem_ref,
                    x_norm_bf16_scratch,
                    branch_idx=b,
                    tn=tn,
                    tr=tr,
                    tile_idx=tile_idx,
                    n_tokens=n_tokens,
                    has_tail=has_tail,
                )
                down_t, inj_t = _mm1_branch_to_acc(
                    w_di_scratch,
                    x_norm_bf16_scratch,
                    down_acc_scratch,
                    inj_acc_scratch,
                    branch_idx=b,
                    sublane_align=sublane_align,
                )

            down_f32 = (down_t * inv_hc).T                        # [tn, R] f32, Registers
            down_act_half = _half_silu_bf16(down_f32)             # [tn, R] bf16, Registers
            inject_out_vmem_ref[...] = _inject_gate_bf16((inj_t * inv_hc).T)

            # Stage 3: h0 outer (th=128 -> 16-VREG acc_h), b inner -> zero mixed_acc scratch traffic.
            for h0 in range(0, HIDDEN_SIZE, th):
                acc_h = None  # [tn, th] f32, Registers (16 VREGs)
                for b in range(HC_COUNT):
                    w_up_bh = w_up_scratch[pl.ds(b * HIDDEN_SIZE + h0, th), :]  # [th, R] bf16
                    half_up_bh = jax.lax.dot_general(
                        down_act_half,
                        w_up_bh,
                        (((1,), (1,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )  # [tn, th] f32, Registers
                    xn_bh = x_norm_bf16_scratch[b, :, pl.ds(h0, th)].astype(jnp.float32)  # [tn, th]
                    term_bh = (jnp.tanh(half_up_bh) + 1.0) * xn_bh                        # [tn, th]
                    acc_h = term_bh if acc_h is None else (acc_h + term_bh)
                # Store: Registers -> VMEM (auto-pipelined async DMA VMEM -> HBM)
                mixed_out_vmem_ref[:, pl.ds(h0, th)] = (acc_h * inv_2hc).astype(jnp.bfloat16)


# ---------------------------------------------------------------------------
# Regime 2: Two-call Megacore split-hidden pipelined decode kernels (N <= mxu_edge)
# ---------------------------------------------------------------------------


def _decode_stage1_kernel(
    # Inputs (Transfer: HBM -> VMEM, double-buffered across branches per core).
    x_vmem_ref,               # [N_in, H] bf16          Memory: VMEM, 1 branch per step
    scale_vmem_ref,           # [1, H] f32              Memory: VMEM, 1 branch per step
    w_di_vmem_ref,            # [R_TOT, H] bf16         Memory: VMEM, 1 branch per step (half weights/core)
    # Outputs (Write back: VMEM -> HBM).
    x_norm_out_vmem_ref,      # [N_in, H] bf16          Memory: VMEM, normalized branch for stage 2
    down_partial_vmem_ref,    # [N_work, R] f32         Memory: VMEM, core partial sum of down logits
    inj_partial_vmem_ref,     # [N_work, HC] f32        Memory: VMEM, core partial sum of inject logits
    # Scratch (Memory: VMEM, strict (8, 128)-aligned accumulators carried across b_local).
    down_acc_scratch,         # [R, N_work] or [N_work, R] f32      Memory: VMEM
    inj_acc_scratch,          # [sub, N_work] or [N_work, lanes] f32 Memory: VMEM
    *,
    nb_core: int,
    n_work: int,
    sublane_align: int,
    num_lanes: int,
    tr: int,
    swap_mm1: bool,
):
    """Decode stage 1: spill-free tr=8 GroupedRMSNorm + full-branch MM1 with direct step-0/last stores."""
    # 1. Grid index
    b_local = pl.program_id(1)  # Local branch index in [0, nb_core)

    # 2. Shape constants derived from refs
    n_in, _ = x_vmem_ref.shape
    inv_hidden = 1.0 / float(HIDDEN_SIZE)

    # 3. GroupedGemmaRMSNorm: tr=8-row strips keep live VREGs at 48 <= 64 (0 spills at N=128).
    scale_b = scale_vmem_ref[...]  # [1, H] f32, Registers
    if n_in >= tr and (n_in % tr) == 0:
        for r in range(0, n_in, tr):
            x_sub_f32 = x_vmem_ref[pl.ds(r, tr), :].astype(jnp.float32)  # [tr, H] f32, Registers
            var_sub = jnp.sum(x_sub_f32 * x_sub_f32, axis=-1, keepdims=True) * inv_hidden
            inv_rms_sub = jax.lax.rsqrt(var_sub + RMS_NORM_EPS)
            x_norm_out_vmem_ref[pl.ds(r, tr), :] = (
                (x_sub_f32 * inv_rms_sub) * scale_b
            ).astype(jnp.bfloat16)
    else:
        x_b_f32 = x_vmem_ref[...].astype(jnp.float32)                    # [N_in, H] f32, Registers
        var_b = jnp.sum(x_b_f32 * x_b_f32, axis=-1, keepdims=True) * inv_hidden
        inv_rms_b = jax.lax.rsqrt(var_b + RMS_NORM_EPS)
        x_norm_out_vmem_ref[...] = ((x_b_f32 * inv_rms_b) * scale_b).astype(jnp.bfloat16)

    # 4. Full-branch Matmul 1 (tk=2048, single dot_general eliminates dual-live partial-sum spills).
    w_di_b = w_di_vmem_ref[...]        # [R_TOT, H] bf16, Registers
    x_norm_b = x_norm_out_vmem_ref[...]  # [N_in, H] bf16, Registers

    if swap_mm1:
        # N=128 (n_work == mxu_edge): swapped [260, 2048] @ [128, 2048].T -> [260, 128] (-29% pushes).
        proj_t_b = jax.lax.dot_general(
            w_di_b,
            x_norm_b,
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )  # [R_TOT, N_work] f32, Registers
        down_b = proj_t_b[:HC_LOWRANK, :]  # [R, N_work] f32
        inj_b = proj_t_b[HC_LOWRANK:, :]   # [HC, N_work] f32
        inj_pad_rows = sublane_align - HC_COUNT
        inj_b_pad = (
            jnp.pad(inj_b, ((0, inj_pad_rows), (0, 0))) if inj_pad_rows > 0 else inj_b
        )

        # 5. Accumulate without redundant zero-init on b_local==0 or final scratch round-trip on last step.
        if nb_core == 1:
            down_partial_vmem_ref[...] = down_b.T
            inj_partial_vmem_ref[...] = inj_b.T
        else:
            @pl.when(b_local == 0)
            def _():
                down_acc_scratch[...] = down_b
                inj_acc_scratch[...] = inj_b_pad

            if nb_core > 2:
                @pl.when((b_local > 0) & (b_local < nb_core - 1))
                def _():
                    down_acc_scratch[...] = down_acc_scratch[...] + down_b
                    inj_acc_scratch[...] = inj_acc_scratch[...] + inj_b_pad

            @pl.when(b_local == nb_core - 1)
            def _():
                down_partial_vmem_ref[...] = (down_acc_scratch[...] + down_b).T
                inj_partial_vmem_ref[...] = (
                    inj_acc_scratch[...][:HC_COUNT, :] + inj_b
                ).T
    else:
        # N <= 64: [N_work, 2048] @ [260, 2048].T -> [N_work, 260] uses fewer MXU pushes than swapped form.
        if n_in != n_work:
            x_norm_b = jnp.broadcast_to(x_norm_b, (n_work, HIDDEN_SIZE))
        proj_b = jax.lax.dot_general(
            x_norm_b,
            w_di_b,
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )  # [N_work, R_TOT] f32, Registers
        down_b = proj_b[:, :HC_LOWRANK]  # [N_work, R] f32
        inj_b = proj_b[:, HC_LOWRANK:]   # [N_work, HC] f32
        pad_lanes = num_lanes - HC_COUNT
        inj_b_pad = jnp.pad(inj_b, ((0, 0), (0, pad_lanes)))

        if nb_core == 1:
            down_partial_vmem_ref[...] = down_b
            inj_partial_vmem_ref[...] = inj_b
        else:
            @pl.when(b_local == 0)
            def _():
                down_acc_scratch[...] = down_b
                inj_acc_scratch[...] = inj_b_pad

            if nb_core > 2:
                @pl.when((b_local > 0) & (b_local < nb_core - 1))
                def _():
                    down_acc_scratch[...] = down_acc_scratch[...] + down_b
                    inj_acc_scratch[...] = inj_acc_scratch[...] + inj_b_pad

            @pl.when(b_local == nb_core - 1)
            def _():
                down_partial_vmem_ref[...] = down_acc_scratch[...] + down_b
                inj_partial_vmem_ref[...] = inj_acc_scratch[...][:, :HC_COUNT] + inj_b


def _decode_stage2_kernel(
    # Inputs.
    down_partial_vmem_ref,  # [nc, N_work, R] f32     Memory: VMEM, single-buffered constant across b
    inj_partial_vmem_ref,   # [nc, N_work, HC] f32    Memory: VMEM, single-buffered constant across b
    x_norm_vmem_ref,        # [N_in, bh] bf16         Memory: VMEM, double-buffered across 4 branches
    w_up_vmem_ref,          # [bh, R] bf16            Memory: VMEM, double-buffered across 4 branches
    # Outputs.
    mixed_out_vmem_ref,     # [N_in, bh] bf16         Memory: VMEM, core's disjoint half of mixed_input
    inject_out_hbm_ref,     # [N_in, HC] bf16         Memory: HBM (pl.ANY), written once by core 0
    # Scratch (Memory: VMEM / SEMAPHORE).
    down_act_scratch,       # [N_work, R] bf16        Memory: VMEM, 0.5*silu(down) computed at b=0
    mixed_acc_scratch,      # [N_work, bh] f32        Memory: VMEM, running sum across branches 0..2
    inj_vmem_scratch,       # [N_in, HC] bf16         Memory: VMEM, core-0 staging buffer for inject_gate
    inj_sem,                # DMA semaphore for core-0 async inject_gate writeback
    *,
    n_work: int,
):
    """Decode stage 2: tanh-rewritten gated mix with zero-init/final-scratch elimination & direct inject DMA."""
    # 1. Grid indices
    core_i = pl.program_id(0)  # Megacore parallel core index in [0, nc)
    b_i = pl.program_id(1)     # Sequential branch index in [0, HC_COUNT)

    # 2. Shape constants derived from refs
    n_in, bh = x_norm_vmem_ref.shape
    inv_hc = 1.0 / float(HC_COUNT)
    inv_2hc = 1.0 / float(2 * HC_COUNT)

    # 3. Async DMA descriptor for core-0 direct inject_gate writeback (0 slice_bitcast_fusion ops).
    inj_copy = pltpu.make_async_copy(inj_vmem_scratch, inject_out_hbm_ref, inj_sem)

    # 4. Init guard on branch 0: reduce partials, fold 0.5 into down_act, start core-0 inject DMA early.
    @pl.when(b_i == 0)
    def _():
        down_sum = jnp.sum(down_partial_vmem_ref[...], axis=0) * inv_hc  # [N_work, R] f32
        down_act_scratch[...] = _half_silu_bf16(down_sum)

        @pl.when(core_i == 0)
        def _():
            inj_sum = jnp.sum(inj_partial_vmem_ref[...], axis=0) * inv_hc  # [N_work, HC] f32
            inj_full = _inject_gate_bf16(inj_sum)                          # [N_work, HC] bf16
            if n_in != n_work:
                inj_vmem_scratch[...] = inj_full[:n_in, :]
            else:
                inj_vmem_scratch[...] = inj_full
            # Transfer: VMEM -> HBM asynchronously; overlaps all 4 Stage-2 branches.
            inj_copy.start()

    # 5. Load: VMEM -> Registers
    down_act_half = down_act_scratch[...]  # [N_work, R] bf16, Registers
    w_up_b = w_up_vmem_ref[...]            # [bh, R] bf16, Registers
    x_norm_b = x_norm_vmem_ref[...]        # [N_in, bh] bf16, Registers
    if n_in != n_work:
        x_norm_work = jnp.broadcast_to(x_norm_b, (n_work, bh))  # [N_work, bh] bf16
    else:
        x_norm_work = x_norm_b                                  # [N_work, bh] bf16

    # 6. Up projection (0.5 * up_b) + hardware EUP tanh + f32 gated mix term.
    half_up_b = jax.lax.dot_general(
        down_act_half,
        w_up_b,
        (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )  # [N_work, bh] f32, Registers
    term_b = (jnp.tanh(half_up_b) + 1.0) * x_norm_work.astype(jnp.float32)  # [N_work, bh] f32

    # 7. Branch accumulation specialized on b_i==0 (no zero-init/load) and b_i==HC-1 (direct output store).
    @pl.when(b_i == 0)
    def _():
        mixed_acc_scratch[...] = term_b

    @pl.when((b_i > 0) & (b_i < HC_COUNT - 1))
    def _():
        mixed_acc_scratch[...] = mixed_acc_scratch[...] + term_b

    @pl.when(b_i == HC_COUNT - 1)
    def _():
        mixed_full = ((mixed_acc_scratch[...] + term_b) * inv_2hc).astype(jnp.bfloat16)
        if n_in != n_work:
            mixed_out_vmem_ref[...] = mixed_full[:n_in, :]
        else:
            mixed_out_vmem_ref[...] = mixed_full

        @pl.when(core_i == 0)
        def _():
            inj_copy.wait()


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
    scale_2d = norm_scale.reshape(1, TOTAL_DIM)  # [1, D] f32

    # Regime 1: Prefill / large-batch (N > mxu_edge) -> single weight-stationary fused pallas_call.
    if n_tokens > mxu_edge:
        tn, nc, nn_core, tr, th, vmem_limit = _prefill_tile_config(
            n_tokens, num_cores, sublane_align, mxu_edge, vmem_capacity
        )
        has_tail = (n_tokens % tn) != 0

        mixed_input, inject_gate = pl.pallas_call(
            functools.partial(
                kernel,
                nn_core=nn_core,
                sublane_align=sublane_align,
                tr=tr,
                th=th,
                n_tokens=n_tokens,
                has_tail=has_tail,
            ),
            out_shape=(
                jax.ShapeDtypeStruct((n_tokens, HIDDEN_SIZE), hyper_input.dtype),
                jax.ShapeDtypeStruct((n_tokens, HC_COUNT), hyper_input.dtype),
            ),
            grid=(nc, nn_core),
            in_specs=[
                pl.BlockSpec(
                    (tn, TOTAL_DIM),
                    lambda c, s: (c * nn_core + s, 0),
                    pipeline_mode=pl.Buffered(2),
                    memory_space=pltpu.VMEM,
                ),
                pl.BlockSpec(
                    (1, TOTAL_DIM),
                    lambda c, s: (0, 0),
                    pipeline_mode=pl.Buffered(1),
                    memory_space=pltpu.VMEM,
                ),
                pl.BlockSpec(memory_space=pl.ANY),
                pl.BlockSpec(memory_space=pl.ANY),
            ],
            out_specs=(
                pl.BlockSpec(
                    (tn, HIDDEN_SIZE),
                    lambda c, s: (c * nn_core + s, 0),
                    pipeline_mode=pl.Buffered(2),
                    memory_space=pltpu.VMEM,
                ),
                pl.BlockSpec(
                    (tn, HC_COUNT),
                    lambda c, s: (c * nn_core + s, 0),
                    pipeline_mode=pl.Buffered(2),
                    memory_space=pltpu.VMEM,
                ),
            ),
            scratch_shapes=[
                pltpu.VMEM((HC_COUNT, PROJ_DIM, HIDDEN_SIZE), hyper_input.dtype),
                pltpu.VMEM((TOTAL_DIM, HC_LOWRANK), hyper_input.dtype),
                pltpu.VMEM((HC_COUNT, tn, HIDDEN_SIZE), hyper_input.dtype),
                pltpu.VMEM((HC_LOWRANK, tn), jnp.float32),
                pltpu.VMEM((sublane_align, tn), jnp.float32),
                pltpu.VMEM((tn, HIDDEN_SIZE), jnp.float32),
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
            ],
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "arbitrary"),
                vmem_limit_bytes=vmem_limit,
            ),
            debug=True,
        )(hyper_input, scale_2d, w_down_inject, w_up)
        return mixed_input, inject_gate

    # Regime 2: Decode / small-batch (N <= mxu_edge) -> two-call Megacore split-hidden pipeline.
    nc, nb_core, bh, tr = _decode_split_config(num_cores, sublane_align)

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

    swap_mm1 = n_work == mxu_edge
    if swap_mm1:
        s1_scratches = [
            pltpu.VMEM((HC_LOWRANK, n_work), jnp.float32),
            pltpu.VMEM((sublane_align, n_work), jnp.float32),
        ]
    else:
        s1_scratches = [
            pltpu.VMEM((n_work, HC_LOWRANK), jnp.float32),
            pltpu.VMEM((n_work, num_lanes), jnp.float32),
        ]

    # Stage 1: split 4 branches across nc Megacore cores (each reads half of w_down_inject).
    x_norm, down_partial, inj_partial = pl.pallas_call(
        functools.partial(
            _decode_stage1_kernel,
            nb_core=nb_core,
            n_work=n_work,
            sublane_align=sublane_align,
            num_lanes=num_lanes,
            tr=tr,
            swap_mm1=swap_mm1,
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
        scratch_shapes=s1_scratches,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary"),
        ),
        debug=True,
    )(x_in, scale_2d, w_down_inject)

    # Stage 2: split HIDDEN_SIZE=2048 across nc Megacore cores; emit inject_gate directly via core 0.
    mixed_input, inject_gate = pl.pallas_call(
        functools.partial(_decode_stage2_kernel, n_work=n_work),
        out_shape=(
            jax.ShapeDtypeStruct((n_in, HIDDEN_SIZE), hyper_input.dtype),
            jax.ShapeDtypeStruct((n_in, HC_COUNT), hyper_input.dtype),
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
            pl.BlockSpec(memory_space=pl.ANY),
        ),
        scratch_shapes=[
            pltpu.VMEM((n_work, HC_LOWRANK), hyper_input.dtype),
            pltpu.VMEM((n_work, bh), jnp.float32),
            pltpu.VMEM((n_in, HC_COUNT), hyper_input.dtype),
            pltpu.SemaphoreType.DMA,
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary"),
        ),
        debug=True,
    )(down_partial, inj_partial, x_norm, w_up)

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
