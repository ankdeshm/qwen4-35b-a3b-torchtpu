#!/usr/bin/env python3
"""Programmatically extracts verified TorchTitan training metrics from all 29 completed raw logs
(plus the 64K tok/TC OOM log) and generates clean summary JSON + publication-quality charts
for Qwen4-35B-A3B on TPU v7x-8.

FLOPs / MFU Accounting:
- TorchTitan's inherited Qwen35Model.Config.get_nparams_and_flops() counted the local rank's
  frozen 1.280B row-sharded ple_table gather shard (+7.680 GFLOP/tok) AND used non-causal 2x
  attention FLOPs (491,520 * S instead of causal 245,760 * S).
- This script computes True Causal Dense-QSA FLOPs/token directly from the model architecture
  (matching results/v7x-8/training/tpu-agent-suite/roofline/qwen4_35b_a3b_v7x8_training_roofline.md):
    non_qsa_gflop_per_tok = 20.313  (6 * 3.322B active incl. LM head + 0.38G GDN core)
    causal_qsa_gflop_per_tok(S) = 245,760 * S / 1e9  (3 * 10L * 4 * 16H * 256D * S/2)
  against TPU v7x peak BF16 = 1,153.5 TFLOP/s per TensorCore (2,307.0 TFLOP/s per chip).
- Both True Causal MFU (primary headline) and Raw TorchTitan Log MFU (for raw-log auditability)
  are stored in training_summary.json.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

REPO = Path(__file__).resolve().parents[2]
LOG_DIR = REPO / "results" / "v7x-8" / "training" / "logs"
OUT_JSON = REPO / "results" / "v7x-8" / "training" / "training_summary.json"
ASSETS = REPO / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
STEP_RE = re.compile(
    r"step:\s*(\d+)\s+loss:\s*([\d.]+)\s+grad_norm:\s*([\d.]+)\s+"
    r"memory:\s*([\d.]+)GiB\(([\d.]+)%\)\s+tps:\s*([\d,]+)\s+"
    r"tflops:\s*([\d.]+)\s+mfu:\s*([\d.]+)%\s+time_end_to_end:\s*([\d.]+)s"
)

PEAK_BF16_TFLOPS_PER_TC = 1153.5  # 2,307.0 TFLOP/s per TPU v7x chip (2 TensorCores)
NON_QSA_GFLOP_PER_TOK = 20.313    # 6 * 3.322B active params (incl. LM head) + 0.38G GDN core
CAUSAL_QSA_FLOPS_PER_TOK_PER_S = 245_760  # 3 * 10L * 4 * 16H * 256D * 0.5


def causal_gflop_per_tok(seq_len: int) -> float:
    return NON_QSA_GFLOP_PER_TOK + (CAUSAL_QSA_FLOPS_PER_TOK_PER_S * seq_len) / 1e9


def extract_config_flags(text: str) -> dict:
    flags = {}
    for key in [
        "dtype",
        "mixed_precision_reduce",
        "moment_dtype",
        "use_fused_hc",
        "use_pallas_hc",
        "exclude_ple_from_fsdp",
        "freeze_ple",
        "use_fp8_grouped_mm",
        "layers_per_executable",
    ]:
        m = re.search(rf'"{key}":\s*([^,\n}}]+)', text)
        if m:
            raw = m.group(1).strip().strip('"')
            if raw == "true":
                flags[key] = True
            elif raw == "false":
                flags[key] = False
            elif raw.isdigit():
                flags[key] = int(raw)
            else:
                flags[key] = raw
    return flags


CONFIGS = [
    # (filename, id, label, group, seq_len, local_bs, ep, ac, lpe, ple_mode)
    # --- FP32 Master Weights + FP32 AdamW (Standard Mixed Precision) ---
    ("baseline_4k_fp32red.log", "baseline_4k_fp32red", "Baseline (4K b=4, FP32-red, SAC)", "fp32_waterfall", 4096, 4, 1, "tpu_selective", 2, "frozen"),
    ("fp32master_bf16red_4k_sac.log", "fp32master_bf16red_4k_sac", "+ BF16 FSDP Reduce (FP32 Master/AdamW, 4K b=4)", "fp32_waterfall", 4096, 4, 1, "tpu_selective", 2, "frozen"),
    ("fp32master_pallas_hc_4k_sac.log", "fp32master_pallas_hc_4k_sac", "+ PLE Fix + Pallas HC (FP32 Master/AdamW, 4K b=4)", "fp32_waterfall", 4096, 4, 1, "tpu_selective", 2, "frozen_no_fsdp"),
    ("fp32master_pallas_hc_4k_b8_fullac_lpe4.log", "fp32master_pallas_hc_4k_b8_fullac_lpe4", "+ 32K/TC Batch Full-AC & LPE=4 (FP32 Master, 4K b=8)", "fp32_waterfall", 4096, 8, 1, "full", 4, "frozen_no_fsdp"),
    # --- BF16 Weights + BF16 AdamW (dtype=bfloat16, moment_dtype=parameter) ---
    ("bf16red_4k_sac.log", "bf16red_4k_sac", "BF16 Weights/AdamW + BF16-red (4K b=4, SAC)", "bf16_waterfall", 4096, 4, 1, "tpu_selective", 2, "frozen"),
    ("ple_fsdp_fix_4k.log", "ple_fsdp_fix_4k", "+ PLE FSDP Exclusion (BF16 Weights/AdamW, 4K b=4)", "bf16_waterfall", 4096, 4, 1, "tpu_selective", 2, "frozen_no_fsdp"),
    ("pallas_hc_4k.log", "pallas_hc_4k", "+ Custom Pallas 4-Stream HC (BF16 Weights/AdamW, 4K b=4)", "bf16_waterfall", 4096, 4, 1, "tpu_selective", 2, "frozen_no_fsdp"),
    ("bf16red_4k_b8_fullac.log", "bf16red_4k_b8_fullac", "4K b=8 (32K/TC, Full-AC, LPE=2, No Pallas HC)", "ablation", 4096, 8, 1, "full", 2, "frozen"),
    ("pallas_hc_4k_b8_fullac.log", "pallas_hc_4k_b8_fullac", "4K b=8 (32K/TC, Full-AC, LPE=2, Pallas HC + PLE Fix)", "ablation", 4096, 8, 1, "full", 2, "frozen_no_fsdp"),
    ("pallas_hc_4k_b8_sac_lpe4.log", "pallas_hc_4k_b8_sac_lpe4", "+ 32K/TC Batch SAC & LPE=4 (BF16 AdamW, 4K b=8)", "bf16_waterfall", 4096, 8, 1, "tpu_selective", 4, "frozen_no_fsdp"),
    ("pallas_hc_4k_b8_sac_lpe4_rep2.log", "pallas_hc_4k_b8_sac_lpe4_rep2", "4K b=8 SAC LPE=4 Replicate #2 (n=2)", "replicate", 4096, 8, 1, "tpu_selective", 4, "frozen_no_fsdp"),
    # --- Sequence-Length Scaling (BF16 Weights/AdamW, Dense Causal SplashAttention) ---
    ("bf16red_8k_b2_sac.log", "bf16red_8k_b2_sac", "8K b=2 (16K/TC, SAC, LPE=2, use_fused_hc=True)", "seqlen", 8192, 2, 1, "tpu_selective", 2, "frozen"),
    ("bf16red_16k_b1_sac.log", "bf16red_16k_b1_sac", "16K b=1 (16K/TC, SAC, LPE=2, use_fused_hc=True)", "seqlen", 16384, 1, 1, "tpu_selective", 2, "frozen"),
    ("pallas_hc_16k_b1.log", "pallas_hc_16k_b1", "16K b=1 (16K/TC, SAC, LPE=2, Pallas HC + PLE Fix)", "seqlen", 16384, 1, 1, "tpu_selective", 2, "frozen_no_fsdp"),
    ("pallas_hc_16k_b1_lpe4.log", "pallas_hc_16k_b1_lpe4", "16K b=1 (16K/TC, SAC, LPE=4, Pallas HC + PLE Fix)", "seqlen", 16384, 1, 1, "tpu_selective", 4, "frozen_no_fsdp"),
    ("champ_16k_b2_sac_lpe4.log", "champ_16k_b2_sac_lpe4", "Long-Context 16K b=2 (32K/TC, SAC, LPE=4, BF16 AdamW)", "bf16_waterfall", 16384, 2, 1, "tpu_selective", 4, "frozen_no_fsdp"),
    ("champ_32k_b1_sac_lpe4.log", "champ_32k_b1_sac_lpe4", "Long-Context 32K b=1 (32K/TC, SAC, LPE=4, BF16 AdamW)", "bf16_waterfall", 32768, 1, 1, "tpu_selective", 4, "frozen_no_fsdp"),
    ("champ_32k_b1_sac_lpe4_rep2.log", "champ_32k_b1_sac_lpe4_rep2", "32K b=1 SAC LPE=4 Replicate #2 (n=2)", "replicate", 32768, 1, 1, "tpu_selective", 4, "frozen_no_fsdp"),
    # --- Trainable PLE Ablations (Unconfounded vs. Confounded) ---
    ("ple_trainable_4k_clean.log", "ple_trainable_4k_clean", "4K b=4 Trainable FSDP-Sharded 1.28B PLE (BF16 AdamW, Clean)", "ablation", 4096, 4, 1, "tpu_selective", 2, "trainable"),
    ("ple_trainable_4k.log", "ple_trainable_4k", "4K b=4 Trainable FSDP-Sharded 1.28B PLE (BF16 AdamW, use_fused_hc=True)", "ablation", 4096, 4, 1, "tpu_selective", 2, "trainable"),
    # --- EP & Online FP8 MoE Negative Ablations ---
    ("ep4_bf16_4k.log", "ep4_bf16_4k", "4K b=4 EP=4 (BF16, by_layer LPE=1)", "ep_fp8", 4096, 4, 4, "tpu_selective", 1, "frozen"),
    ("ep8_bf16_4k.log", "ep8_bf16_4k", "4K b=4 EP=8 (BF16, by_layer LPE=1)", "ep_fp8", 4096, 4, 8, "tpu_selective", 1, "frozen"),
    ("fp8_experts_ep1_4k.log", "fp8_experts_ep1_4k", "4K b=4 EP=1 Online FP8 MoE", "ep_fp8", 4096, 4, 1, "tpu_selective", 2, "frozen"),
    ("fused_hc_fp8_ep1_4k.log", "fused_hc_fp8_ep1_4k", "4K b=4 EP=1 Online FP8 MoE + use_fused_hc=True", "ep_fp8", 4096, 4, 1, "tpu_selective", 2, "frozen"),
    ("ep8_fp8_4k.log", "ep8_fp8_4k", "4K b=4 EP=8 Online FP8 MoE", "ep_fp8", 4096, 4, 8, "tpu_selective", 1, "frozen"),
    ("ep8_fp8_32k_batch.log", "ep8_fp8_32k_batch", "4K b=8 (32K/TC) EP=8 Online FP8 MoE (Full-AC)", "ep_fp8", 4096, 8, 8, "full", 1, "frozen"),
    ("ep8_d2d_flip_4k.log", "ep8_d2d_flip_4k", "4K b=4 EP=8 Online FP8 + D2D Axis Flip", "ep_fp8", 4096, 4, 8, "tpu_selective", 1, "frozen"),
    ("ep8_fp8_8k.log", "ep8_fp8_8k", "8K b=2 EP=8 Online FP8 MoE", "ep_fp8", 8192, 2, 8, "tpu_selective", 1, "frozen"),
    ("ep8_fp8_16k.log", "ep8_fp8_16k", "16K b=1 EP=8 Online FP8 MoE", "ep_fp8", 16384, 1, 8, "tpu_selective", 1, "frozen"),
]

records = []
for fname, cid, label, group, seq_len, lbs, ep, ac, lpe, ple_mode in CONFIGS:
    p = LOG_DIR / fname
    assert p.exists(), f"Missing log: {p}"
    raw_text = p.read_text(errors="ignore")
    flags = extract_config_flags(raw_text)
    steps_by_num = {}
    for line in raw_text.splitlines():
        clean = ANSI_RE.sub("", line)
        m = STEP_RE.search(clean)
        if m:
            st = int(m.group(1))
            is_titan = "[titan]" in line
            if st not in steps_by_num or is_titan:
                steps_by_num[st] = {
                    "step": st,
                    "loss": float(m.group(2)),
                    "grad_norm": float(m.group(3)),
                    "memory_gib": float(m.group(4)),
                    "memory_pct": float(m.group(5)),
                    "tps_per_tc": int(m.group(6).replace(",", "")),
                    "raw_log_tflops_per_tc": float(m.group(7)),
                    "raw_log_mfu_pct": float(m.group(8)),
                    "step_time_s": float(m.group(9)),
                }
    steps = [steps_by_num[k] for k in sorted(steps_by_num)]
    assert steps, f"No metric lines found in {p}"
    s20 = steps_by_num.get(20, steps[-1])
    steady = [s for s in steps if s["step"] >= 10]

    gflop_tok = causal_gflop_per_tok(seq_len)
    c_tf_tc = round(s20["tps_per_tc"] * gflop_tok / 1000.0, 2)
    c_tf_chip = round(c_tf_tc * 2.0, 2)
    c_mfu = round(100.0 * (s20["tps_per_tc"] * gflop_tok / 1000.0) / PEAK_BF16_TFLOPS_PER_TC, 2)
    steady_c_mfu = round(
        float(np.mean([100.0 * (s["tps_per_tc"] * gflop_tok / 1000.0) / PEAK_BF16_TFLOPS_PER_TC for s in steady])),
        2,
    )

    master_dtype = flags.get("dtype", "unknown")
    reduce_dtype = flags.get("mixed_precision_reduce", "unknown")
    moment_dtype = flags.get("moment_dtype", "unknown")
    use_pallas_hc = bool(flags.get("use_pallas_hc", False))
    use_fused_hc = bool(flags.get("use_fused_hc", False))
    exclude_ple_from_fsdp = bool(flags.get("exclude_ple_from_fsdp", False))
    is_fp8_moe = bool(flags.get("use_fp8_grouped_mm", False)) or ("fp8" in cid)

    prec_str = (
        f"FP8 MoE ({'FP32' if master_dtype == 'float32' else 'BF16'} Master/AdamW)"
        if is_fp8_moe
        else (
            f"{'FP32' if master_dtype == 'float32' else 'BF16'} Master/AdamW "
            f"({'FP32' if reduce_dtype == 'float32' else 'BF16'}-red)"
        )
    )

    rec = {
        "id": cid,
        "label": label,
        "group": group,
        "seq_len": seq_len,
        "local_batch_seqs": lbs,
        "tokens_per_tc": seq_len * lbs,
        "global_batch_tokens": seq_len * lbs * 16,
        "ep_degree": ep,
        "precision": prec_str,
        "master_weight_dtype": master_dtype,
        "adamw_moment_dtype": "float32" if (master_dtype == "float32" and moment_dtype == "parameter") else ("bfloat16" if (master_dtype == "bfloat16" and moment_dtype == "parameter") else moment_dtype),
        "fsdp_reduce_dtype": reduce_dtype,
        "activation_checkpointing": ac,
        "layers_per_executable": lpe,
        "pallas_hc": use_pallas_hc,
        "use_fused_hc": use_fused_hc,
        "exclude_ple_from_fsdp": exclude_ple_from_fsdp,
        "ple_mode": ple_mode,
        "causal_gflop_per_tok": round(gflop_tok, 3),
        "step20": s20,
        "tps_per_tc": s20["tps_per_tc"],
        "tps_per_chip": s20["tps_per_tc"] * 2,
        "tps_total_8chip": s20["tps_per_tc"] * 16,
        "causal_tflops_per_tc": c_tf_tc,
        "causal_tflops_per_chip": c_tf_chip,
        "causal_mfu_pct": c_mfu,
        "raw_log_tflops_per_tc": s20["raw_log_tflops_per_tc"],
        "raw_log_tflops_per_chip": round(s20["raw_log_tflops_per_tc"] * 2.0, 2),
        "raw_log_mfu_pct": s20["raw_log_mfu_pct"],
        "step_time_s": s20["step_time_s"],
        "memory_stack_gib": s20["memory_gib"],
        "memory_stack_pct": s20["memory_pct"],
        "loss_step20": s20["loss"],
        "grad_norm_step20": s20["grad_norm"],
        "steady_mean_causal_mfu_pct": steady_c_mfu,
        "steady_mean_tps_per_tc": round(float(np.mean([s["tps_per_tc"] for s in steady])), 1),
    }
    records.append(rec)

rec_map = {r["id"]: r for r in records}

replicates = []
for base_id, rep_id in [
    ("pallas_hc_4k_b8_sac_lpe4", "pallas_hc_4k_b8_sac_lpe4_rep2"),
    ("champ_32k_b1_sac_lpe4", "champ_32k_b1_sac_lpe4_rep2"),
]:
    r1, r2 = rec_map[base_id], rec_map[rep_id]
    vals = [r1["tps_per_tc"], r2["tps_per_tc"]]
    mean_v = float(np.mean(vals))
    spread_pct = round((max(vals) - min(vals)) / mean_v * 100.0, 4)
    replicates.append({
        "config_id": base_id,
        "n_jobs": 2,
        "tps_per_tc_runs": vals,
        "tps_per_chip_runs": [v * 2 for v in vals],
        "mean_tps_per_chip": round(mean_v * 2.0, 1),
        "spread_pct": spread_pct,
        "causal_mfu_runs": [r1["causal_mfu_pct"], r2["causal_mfu_pct"]],
    })

oom_log = LOG_DIR / "champ_64k_full_lpe4_oom.log"
oom_excerpt = None
if oom_log.exists():
    for line in oom_log.read_text(errors="ignore").splitlines():
        if "Attempting to reserve" in line:
            oom_excerpt = line.strip()
            break

payload = {
    "hardware": "TPU v7x-8 (2x2x2, 8 chips / 16 TensorCores, 96 GiB HBM/TC, 1,153.5 TF/s BF16 per TC = 2,307.0 TF/s per chip)",
    "model": "Qwen/Qwen4-35B-A3B",
    "framework": "TorchTitan (torch_tpu)",
    "attention_training_fidelity": "Dense causal SplashAttention on 10 QSA layers with local 1-block TpuQSAIndexer proxy gate (not top-512 block-sparse QSA)",
    "flops_accounting": {
        "primary_metric": "True Causal Dense-QSA FLOPs/tok (20.313 + 245,760 * seq_len / 1e9 GFLOP/tok)",
        "non_qsa_gflop_per_tok": NON_QSA_GFLOP_PER_TOK,
        "causal_qsa_flops_per_tok_per_seq": CAUSAL_QSA_FLOPS_PER_TOK_PER_S,
        "peak_bf16_tflops_per_tc": PEAK_BF16_TFLOPS_PER_TC,
        "raw_log_mfu_note": "Raw TorchTitan logs used inherited Qwen35Model.Config.get_nparams_and_flops() which billed frozen 1.280B local ple_table gather (+7.680 GFLOP/tok) and 2x non-causal attention FLOPs; fixed in training/torchtitan/experiments/tpu/qwen4/modules.py.",
    },
    "xprof_full_peak_hbm_gib_per_tc": {
        "baseline_4k_fp32red": {"total_gib": 70.73, "heap_gib": 50.38, "stack_gib": 20.35, "adamw_gib": 32.68},
        "champ_16k_b2_sac_lpe4": {"total_gib": 83.89, "heap_gib": 49.69, "stack_gib": 34.19, "adamw_gib": 16.35, "free_gib": 10.85},
    },
    "independent_job_replicates": replicates,
    "oom_ceiling_64k_tok_per_tc": {
        "log_file": "results/v7x-8/training/logs/champ_64k_full_lpe4_oom.log",
        "error_line": oom_excerpt,
    },
    "runs": records,
}
OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")
print(f"Wrote {len(records)} verified training records to {OUT_JSON}")
for r in records:
    print(
        f"  {r['id']:38s} | S={r['seq_len']:5d} b={r['local_batch_seqs']:2d} EP={r['ep_degree']} "
        f"| dt={r['master_weight_dtype'][:4]}/{r['fsdp_reduce_dtype'][:4]} fHC={int(r['use_fused_hc'])} pHC={int(r['pallas_hc'])} "
        f"| CausalMFU={r['causal_mfu_pct']:5.2f}% ({r['causal_tflops_per_chip']:5.1f} TF/ch) [raw {r['raw_log_mfu_pct']:5.2f}%] "
        f"| {r['tps_per_chip']:6d} tok/s/ch | {r['step_time_s']:4.2f}s | {r['memory_stack_gib']:5.2f} GiB | gn={r['grad_norm_step20']:.3f}"
    )
print("Independent-job replicates (n=2):")
for rep in replicates:
    print(f"  {rep['config_id']}: {rep['tps_per_chip_runs']} tok/s/chip (spread = {rep['spread_pct']:.4f}%)")

# ==============================================================================
# Chart 1: Unconfounded Progression — Throughput (tok/s/chip) & True Causal MFU
# Separates FP32 Master/AdamW (Standard Mixed Precision) vs. BF16 Weights/AdamW
# ==============================================================================
chart1_rows = [
    ("baseline_4k_fp32red", "Baseline: 4K b=4, FP32-red, SAC\n(FP32 Master Weights + FP32 AdamW)", "#64748b"),
    ("fp32master_bf16red_4k_sac", "+ BF16 FSDP Reduce (4K b=4, SAC)\n[FP32 Master + FP32 AdamW]", "#2563eb"),
    ("fp32master_pallas_hc_4k_sac", "+ PLE Fix + Custom Pallas 4-Stream HC (4K b=4, SAC)\n[FP32 Master + FP32 AdamW]", "#0284c7"),
    ("fp32master_pallas_hc_4k_b8_fullac_lpe4", "+ 32K/TC Batch (4K b=8, Full-AC, LPE=4)\n[FP32 Master + FP32 AdamW]", "#0d9488"),
    ("bf16red_4k_sac", "BF16 Weights/AdamW + BF16-red (4K b=4, SAC)\n[dtype=bf16, moment_dtype=parameter]", "#84cc16"),
    ("pallas_hc_4k", "+ PLE Fix + Pallas HC (4K b=4, SAC)\n[BF16 Weights/AdamW]", "#16a34a"),
    ("pallas_hc_4k_b8_sac_lpe4", "+ 32K/TC Batch (4K b=8, SAC, LPE=4) — Peak 4K Tok/s\n[BF16 Weights/AdamW, n=2 spread 0.05%]", "#059669"),
    ("champ_16k_b2_sac_lpe4", "Long-Context 16K b=2 (32K/TC, SAC, LPE=4, Dense QSA)\n[BF16 Weights/AdamW, XProf HW MXU 28.3%]", "#d97706"),
    ("champ_32k_b1_sac_lpe4", "Long-Context 32K b=1 (32K/TC, SAC, LPE=4, Dense QSA)\n[BF16 Weights/AdamW, n=2 spread 0.05%]", "#b45309"),
]

fig, ax = plt.subplots(figsize=(14.4, 7.2), dpi=160)
y = np.arange(len(chart1_rows))
vals_tps = [rec_map[cid]["tps_per_chip"] for cid, _, _ in chart1_rows]
cols = [c for _, _, c in chart1_rows]
bars = ax.barh(y, vals_tps, color=cols, height=0.64, edgecolor="#1f2937", linewidth=0.65)
ax.axhline(3.5, color="#94a3b8", linestyle=":", linewidth=1.2)
ax.set_yticks(y)
ax.set_yticklabels([lbl for _, lbl, _ in chart1_rows], fontsize=8.4)
ax.invert_yaxis()
ax.set_xlabel("Throughput (tokens/s per TPU v7x chip, Step 20 Steady-State)", fontsize=10.2, fontweight="bold")
ax.set_xlim(0, 35800)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="x", linestyle="--", alpha=0.35)

base_tps = rec_map["baseline_4k_fp32red"]["tps_per_chip"]
for i, (bar, (cid, _, _)) in enumerate(zip(bars, chart1_rows)):
    r = rec_map[cid]
    tps_mult = r["tps_per_chip"] / base_tps
    tag = (
        f"  {r['tps_per_chip']:,} tok/s/ch ({tps_mult:.2f}x)  |  "
        f"{r['causal_mfu_pct']:.2f}% MFU ({r['causal_tflops_per_chip']:.0f} TF/ch)  |  "
        f"{r['memory_stack_gib']:.1f} GiB (stack)"
    )
    bold = cid in {"fp32master_pallas_hc_4k_b8_fullac_lpe4", "pallas_hc_4k_b8_sac_lpe4", "champ_32k_b1_sac_lpe4"}
    ax.text(
        bar.get_width() + 240,
        bar.get_y() + bar.get_height() / 2,
        tag,
        va="center",
        fontsize=8.2,
        fontweight="bold" if bold else "normal",
        color="#111827",
    )

legend_handles = [
    mpatches.Patch(color="#0284c7", label="FP32 Master + FP32 AdamW"),
    mpatches.Patch(color="#059669", label="BF16 Weights/AdamW (4K Scaling)"),
    mpatches.Patch(color="#d97706", label="BF16 Weights/AdamW (16K/32K Dense Causal SplashAttn)"),
]
ax.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.48, 1.095), ncol=3, fontsize=8.4, frameon=True, framealpha=0.95)
fig.suptitle(
    "Qwen4-35B-A3B TorchTitan Training (TPU v7x-8, 8 Chips / 16 TCs): Unconfounded Throughput & True Causal MFU",
    fontsize=11.4,
    fontweight="bold",
    y=0.985,
)
fig.text(
    0.5,
    0.012,
    "True Causal Dense-QSA MFU uses 21.32–28.37 GFLOP/tok vs. 2,307 TF/chip BF16 peak (excludes frozen 1.28B PLE gather shard & 2x non-causal attn).\n"
    "Memory shows XLA stack_reservation_gib; XProf full peak HBM (heap + stack) = 70.7 GiB/TC (Baseline) and 83.9 GiB/TC (16K b=2, 16.35 GiB BF16 AdamW).",
    ha="center",
    fontsize=7.7,
    color="#374151",
)
plt.tight_layout(rect=[0.0, 0.05, 0.995, 0.935])
c1 = ASSETS / "qwen4_training_mfu_progression.png"
plt.savefig(c1, dpi=160)
plt.close()

# ==============================================================================
# Chart 2: Two-Panel Unconfounded Ablation Matrix & Context-Length Scaling
# ==============================================================================
fig, (axL, axR) = plt.subplots(1, 2, figsize=(14.8, 5.8), dpi=160)

# Left panel: Fixed 4K b=4 (16K tok/TC) Architecture & Precision Ablations (ep8_fp8_4k marked * for use_fused_hc=True)
abl_ids = [
    ("fp32master_pallas_hc_4k_sac", "FP32-M\n+Pallas\n+PLE", "#0284c7"),
    ("pallas_hc_4k", "BF16-M\n+Pallas\n+PLE", "#059669"),
    ("ple_fsdp_fix_4k", "BF16-M\n+PLE\nFix", "#10b981"),
    ("bf16red_4k_sac", "BF16-M\nBF16-red", "#3b82f6"),
    ("fp32master_bf16red_4k_sac", "FP32-M\nBF16-red", "#2563eb"),
    ("ple_trainable_4k_clean", "BF16-M\nTrain\nPLE†", "#6366f1"),
    ("baseline_4k_fp32red", "Baseline\nFP32-M\nFP32-red", "#64748b"),
    ("fp8_experts_ep1_4k", "EP=1\nFP8\nMoE", "#f59e0b"),
    ("ep4_bf16_4k", "EP=4\nBF16\n(LPE=1)", "#ef4444"),
    ("ep8_bf16_4k", "EP=8\nBF16\n(LPE=1)", "#dc2626"),
    ("ep8_fp8_4k", "EP=8\nFP8*\nMoE", "#991b1b"),
]
xl = np.arange(len(abl_ids))
yl = [rec_map[k]["tps_per_chip"] for k, _, _ in abl_ids]
cl = [c for _, _, c in abl_ids]
bl = axL.bar(xl, yl, color=cl, width=0.68, edgecolor="#1f2937", linewidth=0.6)
axL.set_xticks(xl)
axL.set_xticklabels([lbl for _, lbl, _ in abl_ids], fontsize=7.4)
axL.set_ylabel("Throughput (tokens/s per TPU v7x chip)", fontsize=9.5, fontweight="bold")
axL.set_ylim(0, 16600)
axL.grid(axis="y", linestyle="--", alpha=0.35)
axL.spines["top"].set_visible(False)
axL.spines["right"].set_visible(False)
axL.set_title("Fixed 4K b=4 (16K tok/TC) Architecture & Precision Ablations", fontsize=10.0, fontweight="bold")
for bar, (k, _, _) in zip(bl, abl_ids):
    r = rec_map[k]
    axL.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 240,
        f"{r['tps_per_chip']:,}\n({r['causal_mfu_pct']:.1f}%)",
        ha="center",
        va="bottom",
        fontsize=6.9,
        fontweight="bold",
    )

# Right panel: Context-Length & Microbatch Scaling (True Causal MFU %, exact config annotated per bar!)
right_bars = [
    ("bf16red_4k_sac", "4K b=4\nNo Pal\nSAC L2", "#94a3b8"),
    ("pallas_hc_4k", "4K b=4\nPal+PLE\nSAC L2", "#0284c7"),
    ("bf16red_8k_b2_sac", "8K b=2\nfusedHC*\nSAC L2", "#cbd5e1"),
    ("bf16red_16k_b1_sac", "16K b=1\nfusedHC*\nSAC L2", "#cbd5e1"),
    ("pallas_hc_16k_b1_lpe4", "16K b=1\nPal+PLE\nSAC L4", "#0284c7"),
    ("bf16red_4k_b8_fullac", "4K b=8\nNo Pal\nFull L2", "#94a3b8"),
    ("fp32master_pallas_hc_4k_b8_fullac_lpe4", "4K b=8\nFP32+Pal\nFull L4", "#0d9488"),
    ("pallas_hc_4k_b8_sac_lpe4", "4K b=8\nBF16+Pal\nSAC L4", "#059669"),
    ("champ_16k_b2_sac_lpe4", "16K b=2\nBF16+Pal\nSAC L4", "#d97706"),
    ("champ_32k_b1_sac_lpe4", "32K b=1\nBF16+Pal\nSAC L4", "#b45309"),
]
xr = np.arange(len(right_bars))
yr = [rec_map[k]["causal_mfu_pct"] for k, _, _ in right_bars]
cr = [c for _, _, c in right_bars]
br = axR.bar(xr, yr, color=cr, width=0.68, edgecolor="#1f2937", linewidth=0.6)
axR.axvline(4.5, color="#64748b", linestyle=":", linewidth=1.1)
axR.text(2.0, 22.8, "16K tok/TC", ha="center", fontsize=8.3, fontweight="bold", color="#475569")
axR.text(7.0, 22.8, "32K tok/TC (524K GBS)", ha="center", fontsize=8.3, fontweight="bold", color="#475569")
axR.set_xticks(xr)
axR.set_xticklabels([lbl for _, lbl, _ in right_bars], fontsize=7.3)
axR.set_ylabel("True Causal Dense-QSA MFU (%)", fontsize=9.5, fontweight="bold")
axR.set_ylim(0, 24.5)
axR.grid(axis="y", linestyle="--", alpha=0.35)
axR.spines["top"].set_visible(False)
axR.spines["right"].set_visible(False)
axR.set_title("Context-Length & Microbatch Scaling (EP=1, Exact AC / LPE / Master Dtype)", fontsize=10.0, fontweight="bold")
for bar, (k, _, _) in zip(br, right_bars):
    r = rec_map[k]
    axR.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.35,
        f"{r['causal_mfu_pct']:.2f}%\n({r['tps_per_chip']/1000:.1f}k)",
        ha="center",
        va="bottom",
        fontsize=6.9,
        fontweight="bold",
        color="#111827",
    )

fig.text(
    0.5,
    0.01,
    "FP32-M / BF16-M = Master Weight & AdamW Moment Dtype; L2/L4 = layers_per_executable. *Bars marked * (EP=8 FP8*, 8K b=2, 16K b=1) ran use_fused_hc=True (~+80 ms).\n"
    "†Train PLE (ple_trainable_4k_clean) ran exclude_ple_from_fsdp=False (FSDP-sharded 1.28B shared PLE across 16 TCs, use_fused_hc=False).",
    ha="center",
    fontsize=7.7,
    color="#374151",
)
plt.suptitle("Qwen4-35B-A3B TorchTitan Training on TPU v7x-8: Unconfounded Ablations & Context Scaling", fontsize=11.5, fontweight="bold", y=0.985)
plt.tight_layout(rect=[0.0, 0.04, 1.0, 0.95])
c2 = ASSETS / "qwen4_training_ablation_matrix.png"
plt.savefig(c2, dpi=160)
plt.close()
print(f"Saved charts: {c1} and {c2}")
