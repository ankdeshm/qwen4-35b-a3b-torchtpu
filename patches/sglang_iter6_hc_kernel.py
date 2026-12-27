"""Fused Hyper-Connections GatedResidual (tanh algebraic rewrite, packed MXU, sub-tiled VMEM accumulation, async weight overlap, zero-slice decode), Pallas TPU.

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
#   tr        RMSNorm row strip height = 2 * sublane_align (16 on v5p; keeps 32 f32 VREGs < 64 VREG file)
#   tk        Matmul 1 contraction sub-tile width = 2 * mxu_edge (256 in prefill; 4 * mxu_edge = 512 in decode)
#   th        Stage 3 output column sub-tile width = 2 * mxu_edge (256 on v5p; keeps 32-VREG acc_h in VREGs)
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
) -> tuple[int, int, int, int, int, int, int]:
    """Compute prefill tile sizes, 2D Megacore grid, sub-tile widths, and scoped VMEM budget."""
    tn = mxu_edge  # 1x MXU column edge (128 on v5p) for 100% proj_T column fill
    nn = pl.cdiv(n_tokens, tn)
    nc = 2 if (num_cores >= 2 and nn % 2 == 0) else 1
    nn_core = nn // nc
    tr = min(tn, 2 * sublane_align)  # 16 rows -> [16, 2048] f32 = 32 VREGs (zero RMSNorm spills)
    tk = min(HIDDEN_SIZE, 2 * mxu_edge)  # 256 cols -> 2x MXU K-depth, 34 packed VREGs of w_di
    th = min(HIDDEN_SIZE, 2 * mxu_edge)  # 256 cols -> 32-VREG acc_h resident across all 4 branches
    # Live working set is ~20.7 MiB (above default 15 MiB scoped ceiling, well below 64 MiB physical).
    vmem_limit = min((vmem_capacity * 3) // 4, 48 * 1024 * 1024)
    return tn, nc, nn_core, tr, tk, th, vmem_limit


def _decode_split_config(
    num_cores: int, sublane_align: int, mxu_edge: int
) -> tuple[int, int, int, int, int]:
    """Compute Megacore split factors and inner sub-tile sizes for decode stages 1 and 2."""
    nc = 2 if (num_cores >= 2 and HC_COUNT % 2 == 0) else 1
    nb_core = HC_COUNT // nc
    bh = HIDDEN_SIZE // nc
    tr = 2 * sublane_align
    tk = min(HIDDEN_SIZE, 4 * mxu_edge)
    return nc, nb_core, bh, tr, tk


# ---------------------------------------------------------------------------
# Pure array helper (exact algebraic identities: sigmoid -> tanh)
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
# Ref helpers (shared trace-time sub-tiled stage builders)
# ---------------------------------------------------------------------------


def _rmsnorm_branch_to_scratches(
    x_vmem_ref,           # [tn, D] bf16          Memory: VMEM
    scale_vmem_ref,       # [1, D] f32            Memory: VMEM
    x_norm_f32_scratch,   # [HC, tn, H] f32       Memory: VMEM
    x_norm_bf16_scratch,  # [HC, tn, H] bf16      Memory: VMEM
    *,
    branch_idx: int,
    tn: int,
    tr: int,
    tile_idx,
    n_tokens: int,
    has_tail: bool,
):
    """Run GroupedGemmaRMSNorm on one branch in tr-row strips to avoid VREG spills."""
    col_start = branch_idx * HIDDEN_SIZE
    inv_hidden = 1.0 / float(HIDDEN_SIZE)
    # Load branch scale once per branch ([1, H] f32 = 16 VREGs, reused across all tn // tr strips).
    scale_b = scale_vmem_ref[:, pl.ds(col_start, HIDDEN_SIZE)]  # [1, H] f32, Registers

    for r in range(0, tn, tr):
        # Load: VMEM -> Registers ([tr, H] bf16 -> [tr, H] f32 = 32 VREGs, fits in 64-VREG file).
        x_sub_bf16 = x_vmem_ref[pl.ds(r, tr), pl.ds(col_start, HIDDEN_SIZE)]  # [tr, H] bf16
        x_sub_f32 = x_sub_bf16.astype(jnp.float32)                            # [tr, H] f32
        if has_tail:
            row_ids = (
                jax.lax.broadcasted_iota(jnp.int32, (tr, 1), 0) + tile_idx * tn + r
            )  # [tr, 1] i32
            x_sub_f32 = jnp.where(row_ids < n_tokens, x_sub_f32, 0.0)

        var_sub = jnp.sum(x_sub_f32 * x_sub_f32, axis=-1, keepdims=True) * inv_hidden  # [tr, 1] f32
        inv_rms_sub = jax.lax.rsqrt(var_sub + RMS_NORM_EPS)                            # [tr, 1] f32
        x_norm_sub_f32 = (x_sub_f32 * inv_rms_sub) * scale_b                           # [tr, H] f32

        # Store: Registers -> VMEM (f32 scratch avoids Stage-3 bf16->f32 UNPACK; bf16 feeds MXU MM1).
        x_norm_f32_scratch[branch_idx, pl.ds(r, tr), :] = x_norm_sub_f32
        x_norm_bf16_scratch[branch_idx, pl.ds(r, tr), :] = x_norm_sub_f32.astype(jnp.bfloat16)


def _accumulate_mm1_branch(
    w_di_vmem_ref,        # [R_TOT, D] bf16       Memory: VMEM
    x_norm_bf16_scratch,  # [HC, tn, H] bf16      Memory: VMEM
    proj_t_acc,           # [R_TOT, tn] f32|None  Memory: Registers
    *,
    branch_idx: int,
    tk: int,
):
    """Accumulate swapped LHS/RHS Matmul 1 over one branch in tk-wide K chunks."""
    col_start = branch_idx * HIDDEN_SIZE
    for k0 in range(0, HIDDEN_SIZE, tk):
        # Load: VMEM -> Registers (tk=256 keeps w_di_bk at 34 VREGs and x_norm_bk at 16 VREGs).
        w_di_bk = w_di_vmem_ref[:, pl.ds(col_start + k0, tk)]            # [R_TOT, tk] bf16
        x_norm_bk = x_norm_bf16_scratch[branch_idx, :, pl.ds(k0, tk)]    # [tn, tk] bf16
        # Swapped [260, tk] @ [128, tk].T -> [260, 128] f32 (100% MXU col fill, free RHS transpose).
        proj_t_k = jax.lax.dot_general(
            w_di_bk,
            x_norm_bk,
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )  # [R_TOT, tn] f32, Registers
        proj_t_acc = proj_t_k if proj_t_acc is None else (proj_t_acc + proj_t_k)
    return proj_t_acc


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
    w_di_scratch,         # [R_TOT, D] bf16       Memory: VMEM, stationary w_down_inject copy
    w_up_scratch,         # [D, R] bf16           Memory: VMEM, stationary w_up copy
    x_norm_f32_scratch,   # [HC, tn, H] f32       Memory: VMEM, normalized f32 branches for Stage 3
    x_norm_bf16_scratch,  # [HC, tn, H] bf16      Memory: VMEM, normalized bf16 branches for Matmul 1
    mixed_acc_scratch,    # [tn, H] f32           Memory: VMEM, step-0 branch accumulator
    w_di_sem,             # DMA semaphore for w_down_inject async copy
    w_up_sem0,            # DMA semaphore for w_up branch 0 async copy
    w_up_sem1,            # DMA semaphore for w_up branch 1 async copy
    w_up_sem2,            # DMA semaphore for w_up branch 2 async copy
    w_up_sem3,            # DMA semaphore for w_up branch 3 async copy
    *,
    nn_core: int,
    tr: int,
    tk: int,
    th: int,
    n_tokens: int,
    has_tail: bool,
):
    """Fused prefill kernel with step-0 async weight overlap and zero-barrier steady state."""
    # 1. Grid indices
    core_i = pl.program_id(0)  # Megacore parallel core index in [0, nc)
    step_i = pl.program_id(1)  # Sequential per-core token step in [0, nn_core)
    tile_idx = core_i * nn_core + step_i

    # 2. Shape constants derived from refs
    tn, _ = x_vmem_ref.shape
    inv_hc = 1.0 / float(HC_COUNT)
    inv_2hc = 1.0 / float(2 * HC_COUNT)  # 0.125: absorbs outer 0.5 from sigmoid=(tanh(0.5*u)+1)/2

    # 3. Semaphore list alias
    w_up_sems = (w_up_sem0, w_up_sem1, w_up_sem2, w_up_sem3)

    # 4. Step 0 (cold-start per Megacore core): overlap async HBM->VMEM weight DMAs with Tile 0 compute.
    # Every started DMA is awaited inside this same pl.when block so semaphores always drain cleanly.
    @pl.when(step_i == 0)
    def _():
        # Transfer: HBM -> VMEM (1 contiguous 4.06 MiB copy for w_di + 4 contiguous 1.0 MiB copies for w_up).
        w_di_copy = pltpu.make_async_copy(w_di_hbm_ref, w_di_scratch, w_di_sem)
        w_di_copy.start()

        w_up_copies = []
        for b in range(HC_COUNT):
            row_start = b * HIDDEN_SIZE
            cp = pltpu.make_async_copy(
                w_up_hbm_ref.at[pl.ds(row_start, HIDDEN_SIZE), :],
                w_up_scratch.at[pl.ds(row_start, HIDDEN_SIZE), :],
                w_up_sems[b],
            )
            cp.start()
            w_up_copies.append(cp)

        # Stage 1 (RMSNorm across all 4 branches) runs immediately while w_di_copy streams from HBM.
        for b in range(HC_COUNT):
            _rmsnorm_branch_to_scratches(
                x_vmem_ref,
                scale_vmem_ref,
                x_norm_f32_scratch,
                x_norm_bf16_scratch,
                branch_idx=b,
                tn=tn,
                tr=tr,
                tile_idx=tile_idx,
                n_tokens=n_tokens,
                has_tail=has_tail,
            )

        # Wait w_di_copy, then run Stage 2 (Matmul 1 + SiLU + inject_gate) while w_up_copies stream in.
        w_di_copy.wait()
        proj_t_acc = None  # [R_TOT, tn] f32, Registers
        for b in range(HC_COUNT):
            proj_t_acc = _accumulate_mm1_branch(
                w_di_scratch,
                x_norm_bf16_scratch,
                proj_t_acc,
                branch_idx=b,
                tk=tk,
            )

        proj_t = proj_t_acc * inv_hc  # [R_TOT, tn] f32, Registers
        # Transpose in f32 BEFORE bf16 cast so down_act_half lands in native packed (8,128)(2,1) layout
        # (emits MATMUL_PACKED instead of unpacked MATMUL_LMR).
        down_f32 = proj_t[:HC_LOWRANK, :].T                       # [tn, R] f32, Registers
        down_act_half = _half_silu_bf16(down_f32)                 # [tn, R] bf16, Registers
        inject_out_vmem_ref[...] = _inject_gate_bf16(proj_t[HC_LOWRANK:, :].T)

        # Stage 3 (step 0): wait each branch's w_up slice right before consuming it in th-col strips.
        for b in range(HC_COUNT):
            w_up_copies[b].wait()
            row_start = b * HIDDEN_SIZE
            for h0 in range(0, HIDDEN_SIZE, th):
                w_up_bh = w_up_scratch[pl.ds(row_start + h0, th), :]  # [th, R] bf16, Registers
                half_up_bh = jax.lax.dot_general(
                    down_act_half,
                    w_up_bh,
                    (((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )  # [tn, th] f32, Registers
                xn_bh = x_norm_f32_scratch[b, :, pl.ds(h0, th)]       # [tn, th] f32, Registers
                term_bh = (jnp.tanh(half_up_bh) + 1.0) * xn_bh        # [tn, th] f32, Registers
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

    # 5. Steady state (steps 1..nn_core-1): straight-line, zero-barrier, zero-DMA body reading
    # persistent w_di_scratch and w_up_scratch. Outer h0 / inner b keeps acc_h in 32 VREGs (zero scratch).
    if nn_core > 1:

        @pl.when(step_i != 0)
        def _():
            # Stage 1 + Stage 2 interleaved per branch so branch b MXU overlaps branch b+1 RMSNorm.
            proj_t_acc = None  # [R_TOT, tn] f32, Registers
            for b in range(HC_COUNT):
                _rmsnorm_branch_to_scratches(
                    x_vmem_ref,
                    scale_vmem_ref,
                    x_norm_f32_scratch,
                    x_norm_bf16_scratch,
                    branch_idx=b,
                    tn=tn,
                    tr=tr,
                    tile_idx=tile_idx,
                    n_tokens=n_tokens,
                    has_tail=has_tail,
                )
                proj_t_acc = _accumulate_mm1_branch(
                    w_di_scratch,
                    x_norm_bf16_scratch,
                    proj_t_acc,
                    branch_idx=b,
                    tk=tk,
                )

            proj_t = proj_t_acc * inv_hc                              # [R_TOT, tn] f32, Registers
            down_f32 = proj_t[:HC_LOWRANK, :].T                       # [tn, R] f32, Registers
            down_act_half = _half_silu_bf16(down_f32)                 # [tn, R] bf16, Registers
            inject_out_vmem_ref[...] = _inject_gate_bf16(proj_t[HC_LOWRANK:, :].T)

            # Stage 3: h0 outer (th=256 -> 32 VREGs acc_h), b inner -> zero mixed_acc VMEM traffic.
            for h0 in range(0, HIDDEN_SIZE, th):
                acc_h = None  # [tn, th] f32, Registers (32 VREGs)
                for b in range(HC_COUNT):
                    w_up_bh = w_up_scratch[pl.ds(b * HIDDEN_SIZE + h0, th), :]  # [th, R] bf16
                    half_up_bh = jax.lax.dot_general(
                        down_act_half,
                        w_up_bh,
                        (((1,), (1,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )  # [tn, th] f32, Registers
                    xn_bh = x_norm_f32_scratch[b, :, pl.ds(h0, th)]             # [tn, th] f32
                    term_bh = (jnp.tanh(half_up_bh) + 1.0) * xn_bh              # [tn, th] f32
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
    tk: int,
    swap_mm1: bool,
):
    """Decode stage 1: sub-tiled GroupedRMSNorm + half-width down/inject projection."""
    # 1. Grid index
    b_local = pl.program_id(1)  # Local branch index in [0, nb_core)

    # 2. Shape constants derived from refs
    n_in, _ = x_vmem_ref.shape
    inv_hidden = 1.0 / float(HIDDEN_SIZE)

    # 3. Init guard on first local branch
    @pl.when(b_local == 0)
    def _():
        down_acc_scratch[...] = jnp.zeros_like(down_acc_scratch)
        inj_acc_scratch[...] = jnp.zeros_like(inj_acc_scratch)

    # 4. GroupedGemmaRMSNorm: sub-tile into tr=16-row strips when n_in >= tr to kill N=128 spills.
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

    # 5. Sub-tiled Matmul 1 (tk=512 chunks) keeping live w_di slices small in VREGs.
    if swap_mm1:
        # N=128 (n_work == mxu_edge): swapped [260, tk] @ [128, tk].T -> [260, 128] saves 29% MXU pushes.
        proj_t_b = None  # [R_TOT, N_work] f32, Registers
        for k0 in range(0, HIDDEN_SIZE, tk):
            w_di_k = w_di_vmem_ref[:, pl.ds(k0, tk)]             # [R_TOT, tk] bf16
            x_norm_k = x_norm_out_vmem_ref[:, pl.ds(k0, tk)]     # [N_work, tk] bf16
            part_t = jax.lax.dot_general(
                w_di_k,
                x_norm_k,
                (((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            )  # [R_TOT, N_work] f32, Registers
            proj_t_b = part_t if proj_t_b is None else (proj_t_b + part_t)

        down_acc_scratch[...] = down_acc_scratch[...] + proj_t_b[:HC_LOWRANK, :]
        inj_pad_rows = sublane_align - HC_COUNT
        inj_t_padded = jnp.pad(proj_t_b[HC_LOWRANK:, :], ((0, inj_pad_rows), (0, 0)))
        inj_acc_scratch[...] = inj_acc_scratch[...] + inj_t_padded

        # 6. Finalizing store on last local branch (transpose in f32 to [N_work, R] / [N_work, HC]).
        @pl.when(b_local == nb_core - 1)
        def _():
            down_partial_vmem_ref[...] = down_acc_scratch[...].T
            inj_partial_vmem_ref[...] = inj_acc_scratch[...][:HC_COUNT, :].T
    else:
        # N <= 64: [N_work, tk] @ [260, tk].T -> [N_work, 260] uses fewer MXU pushes than swapped form.
        proj_b = None  # [N_work, R_TOT] f32, Registers
        for k0 in range(0, HIDDEN_SIZE, tk):
            w_di_k = w_di_vmem_ref[:, pl.ds(k0, tk)]             # [R_TOT, tk] bf16
            x_norm_k = x_norm_out_vmem_ref[:, pl.ds(k0, tk)]     # [N_in, tk] bf16
            if n_in != n_work:
                x_norm_k = jnp.broadcast_to(x_norm_k, (n_work, tk))
            part = jax.lax.dot_general(
                x_norm_k,
                w_di_k,
                (((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            )  # [N_work, R_TOT] f32, Registers
            proj_b = part if proj_b is None else (proj_b + part)

        down_acc_scratch[...] = down_acc_scratch[...] + proj_b[:, :HC_LOWRANK]
        pad_lanes = num_lanes - HC_COUNT
        inj_padded = jnp.pad(proj_b[:, HC_LOWRANK:], ((0, 0), (0, pad_lanes)))
        inj_acc_scratch[...] = inj_acc_scratch[...] + inj_padded

        # 6. Finalizing store on last local branch.
        @pl.when(b_local == nb_core - 1)
        def _():
            down_partial_vmem_ref[...] = down_acc_scratch[...]
            inj_partial_vmem_ref[...] = inj_acc_scratch[...][:, :HC_COUNT]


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
    mixed_acc_scratch,      # [N_work, bh] f32        Memory: VMEM, running sum across 4 branches
    inj_vmem_scratch,       # [N_in, HC] bf16         Memory: VMEM, core-0 staging buffer for inject_gate
    inj_sem,                # DMA semaphore for core-0 async inject_gate writeback
    *,
    n_work: int,
):
    """Decode stage 2: tanh-rewritten gated mix + direct core-0 async inject_gate writeback."""
    # 1. Grid indices
    core_i = pl.program_id(0)  # Megacore parallel core index in [0, nc)
    b_i = pl.program_id(1)     # Sequential branch index in [0, HC_COUNT)

    # 2. Shape constants derived from refs
    n_in, bh = x_norm_vmem_ref.shape
    inv_hc = 1.0 / float(HC_COUNT)
    inv_2hc = 1.0 / float(2 * HC_COUNT)

    # 3. Async DMA descriptor for core-0 direct inject_gate writeback (eliminates slice_bitcast_fusion).
    inj_copy = pltpu.make_async_copy(inj_vmem_scratch, inject_out_hbm_ref, inj_sem)

    # 4. Init guard on branch 0: reduce partials, fold 0.5 into down_act, launch core-0 inject DMA early.
    @pl.when(b_i == 0)
    def _():
        down_sum = jnp.sum(down_partial_vmem_ref[...], axis=0) * inv_hc  # [N_work, R] f32
        down_act_scratch[...] = _half_silu_bf16(down_sum)
        mixed_acc_scratch[...] = jnp.zeros((n_work, bh), dtype=jnp.float32)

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

    # 6. Up projection (0.5 * up_b) + hardware EUP tanh + f32 gated mix accumulation.
    half_up_b = jax.lax.dot_general(
        down_act_half,
        w_up_b,
        (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )  # [N_work, bh] f32, Registers

    term_b = (jnp.tanh(half_up_b) + 1.0) * x_norm_work.astype(jnp.float32)  # [N_work, bh] f32
    mixed_acc_scratch[...] = mixed_acc_scratch[...] + term_b

    # 7. Finalizing store on last branch (b_i == HC_COUNT - 1) and wait core-0 inject DMA.
    @pl.when(b_i == HC_COUNT - 1)
    def _():
        mixed_full = (mixed_acc_scratch[...] * inv_2hc).astype(jnp.bfloat16)  # [N_work, bh] bf16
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
        tn, nc, nn_core, tr, tk, th, vmem_limit = _prefill_tile_config(
            n_tokens, num_cores, sublane_align, mxu_edge, vmem_capacity
        )
        has_tail = (n_tokens % tn) != 0

        mixed_input, inject_gate = pl.pallas_call(
            functools.partial(
                kernel,
                nn_core=nn_core,
                tr=tr,
                tk=tk,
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
                pltpu.VMEM((PROJ_DIM, TOTAL_DIM), hyper_input.dtype),
                pltpu.VMEM((TOTAL_DIM, HC_LOWRANK), hyper_input.dtype),
                pltpu.VMEM((HC_COUNT, tn, HIDDEN_SIZE), jnp.float32),
                pltpu.VMEM((HC_COUNT, tn, HIDDEN_SIZE), hyper_input.dtype),
                pltpu.VMEM((tn, HIDDEN_SIZE), jnp.float32),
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
            debug=False,
        )(hyper_input, scale_2d, w_down_inject, w_up)
        return mixed_input, inject_gate

    # Regime 2: Decode / small-batch (N <= mxu_edge) -> two-call Megacore split-hidden pipeline.
    nc, nb_core, bh, tr, tk = _decode_split_config(num_cores, sublane_align, mxu_edge)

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
            tk=tk,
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
        debug=False,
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
        debug=False,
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


# ---------------------------------------------------------------------------
# Fused Pallas combine kernel: hyper_input + block_output * inject_gate
# Eliminates 162 T(4,128)->T(8,128) XLA retile copies from .unflatten(-1, (4, 2048)).
# ---------------------------------------------------------------------------


def _combine_prefill_kernel(
    x_vmem_ref,       # [tn, D] bf16
    bo_vmem_ref,      # [tn, H] bf16
    gate_vmem_ref,    # [tn, HC] bf16
    out_vmem_ref,     # [tn, D] bf16
    *,
    tr: int,
):
    tn, _ = x_vmem_ref.shape
    for r in range(0, tn, tr):
        bo_f32 = bo_vmem_ref[pl.ds(r, tr), :].astype(jnp.float32)       # [tr, H] f32
        g_f32 = gate_vmem_ref[pl.ds(r, tr), :].astype(jnp.float32)      # [tr, 4] f32
        for b in range(HC_COUNT):
            c0 = b * HIDDEN_SIZE
            gb = g_f32[:, pl.ds(b, 1)]                                  # [tr, 1] f32
            xb = x_vmem_ref[pl.ds(r, tr), pl.ds(c0, HIDDEN_SIZE)].astype(jnp.float32)
            out_vmem_ref[pl.ds(r, tr), pl.ds(c0, HIDDEN_SIZE)] = (
                xb + bo_f32 * gb
            ).astype(jnp.bfloat16)


def _combine_decode_kernel(
    x_vmem_ref,       # [n_in, H] bf16
    bo_vmem_ref,      # [n_in, H] bf16
    gate_vmem_ref,    # [n_in, HC] bf16
    out_vmem_ref,     # [n_in, H] bf16
    *,
    nb_core: int,
    tr: int,
):
    core_i = pl.program_id(0)
    b_local = pl.program_id(1)
    b = core_i * nb_core + b_local
    n_in, _ = x_vmem_ref.shape
    if n_in >= tr and (n_in % tr) == 0:
        b_mask = jax.lax.broadcasted_iota(jnp.int32, (tr, HC_COUNT), 1) == b
        for r in range(0, n_in, tr):
            xb = x_vmem_ref[pl.ds(r, tr), :].astype(jnp.float32)
            bob = bo_vmem_ref[pl.ds(r, tr), :].astype(jnp.float32)
            g_all = gate_vmem_ref[pl.ds(r, tr), :].astype(jnp.float32)
            gb = jnp.sum(jnp.where(b_mask, g_all, 0.0), axis=-1, keepdims=True)
            out_vmem_ref[pl.ds(r, tr), :] = (xb + bob * gb).astype(jnp.bfloat16)
    else:
        b_mask = jax.lax.broadcasted_iota(jnp.int32, (n_in, HC_COUNT), 1) == b
        xb = x_vmem_ref[...].astype(jnp.float32)
        bob = bo_vmem_ref[...].astype(jnp.float32)
        g_all = gate_vmem_ref[...].astype(jnp.float32)
        gb = jnp.sum(jnp.where(b_mask, g_all, 0.0), axis=-1, keepdims=True)
        out_vmem_ref[...] = (xb + bob * gb).astype(jnp.bfloat16)


def hc_combine_pallas(
    hyper_input: jax.Array,   # bf16[N, 8192]
    block_output: jax.Array,  # bf16[N, 2048]
    inject_gate: jax.Array,   # bf16[N, 4]
) -> jax.Array:
    """Compute (hyper_input.reshape(N, 4, 2048) + block_output[:, None, :] * inject_gate[:, :, None]).reshape(N, 8192)
    in native 2D T(8,128)(2,1) layout without T(4,128) retile copies."""
    n_tokens, total_dim = hyper_input.shape
    if total_dim != TOTAL_DIM or block_output.shape != (n_tokens, HIDDEN_SIZE) or inject_gate.shape != (n_tokens, HC_COUNT):
        raise NotImplementedError(
            f"Unsupported hc_combine_pallas shapes: {hyper_input.shape}, {block_output.shape}, {inject_gate.shape}"
        )
    num_cores, _, sublane_align, mxu_edge, _ = _get_hw_geometry(hyper_input.dtype)
    tr = sublane_align  # 8 rows -> [8, 2048] f32 = 16 VREGs (zero VREG spills)

    if n_tokens > mxu_edge and (n_tokens % mxu_edge) == 0:
        tn = mxu_edge
        nn = n_tokens // tn
        nc = 2 if (num_cores >= 2 and nn % 2 == 0) else 1
        nn_core = nn // nc
        return pl.pallas_call(
            functools.partial(_combine_prefill_kernel, tr=tr),
            out_shape=jax.ShapeDtypeStruct((n_tokens, TOTAL_DIM), hyper_input.dtype),
            grid=(nc, nn_core),
            in_specs=[
                pl.BlockSpec((tn, TOTAL_DIM), lambda c, s: (c * nn_core + s, 0), pipeline_mode=pl.Buffered(2), memory_space=pltpu.VMEM),
                pl.BlockSpec((tn, HIDDEN_SIZE), lambda c, s: (c * nn_core + s, 0), pipeline_mode=pl.Buffered(2), memory_space=pltpu.VMEM),
                pl.BlockSpec((tn, HC_COUNT), lambda c, s: (c * nn_core + s, 0), pipeline_mode=pl.Buffered(2), memory_space=pltpu.VMEM),
            ],
            out_specs=pl.BlockSpec((tn, TOTAL_DIM), lambda c, s: (c * nn_core + s, 0), pipeline_mode=pl.Buffered(2), memory_space=pltpu.VMEM),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary")),
            debug=False,
        )(hyper_input, block_output, inject_gate)

    # Decode / arbitrary N: Megacore branch-split across 4 branches in 2D [N, 2048] slices
    nc = 2 if (num_cores >= 2 and HC_COUNT % 2 == 0) else 1
    nb_core = HC_COUNT // nc
    if n_tokens == 1 or (n_tokens % sublane_align) == 0:
        x_in, bo_in, g_in = hyper_input, block_output, inject_gate
        n_in = n_tokens
        needs_unpad = False
    else:
        n_pad = pl.cdiv(n_tokens, sublane_align) * sublane_align
        x_in = jnp.pad(hyper_input, ((0, n_pad - n_tokens), (0, 0)))
        bo_in = jnp.pad(block_output, ((0, n_pad - n_tokens), (0, 0)))
        g_in = jnp.pad(inject_gate, ((0, n_pad - n_tokens), (0, 0)))
        n_in = n_pad
        needs_unpad = True

    out = pl.pallas_call(
        functools.partial(_combine_decode_kernel, nb_core=nb_core, tr=tr),
        out_shape=jax.ShapeDtypeStruct((n_in, TOTAL_DIM), hyper_input.dtype),
        grid=(nc, nb_core),
        in_specs=[
            pl.BlockSpec((n_in, HIDDEN_SIZE), lambda c, b: (0, c * nb_core + b), pipeline_mode=pl.Buffered(2), memory_space=pltpu.VMEM),
            pl.BlockSpec((n_in, HIDDEN_SIZE), lambda c, b: (0, 0), pipeline_mode=pl.Buffered(1), memory_space=pltpu.VMEM),
            pl.BlockSpec((n_in, HC_COUNT), lambda c, b: (0, 0), pipeline_mode=pl.Buffered(1), memory_space=pltpu.VMEM),
        ],
        out_specs=pl.BlockSpec((n_in, HIDDEN_SIZE), lambda c, b: (0, c * nb_core + b), pipeline_mode=pl.Buffered(2), memory_space=pltpu.VMEM),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary")),
        debug=False,
    )(x_in, bo_in, g_in)
    return out[:n_tokens, :] if needs_unpad else out
