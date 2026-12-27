#!/usr/bin/env python3
"""Generate publication-quality charts directly from raw benchmark JSON artifacts.

Every plotted value is read from JSON files under `results/v5p-16/` or from the
archived `tpu-diagnostics` XProf reports (zero extrapolated or synthetic data).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results" / "v5p-16"
ASSETS = REPO / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 180,
})

C_BLUE = "#1f77b4"
C_TEAL = "#00897b"
C_ORANGE = "#ef6c00"
C_RED = "#c62828"
C_PURPLE = "#6a1b9a"
C_SLATE = "#546e7a"
C_GREEN = "#2e7d32"
C_AMBER = "#f9a825"
C_DARK_ORANGE = "#bf360c"


def load_json(rel_path: str) -> dict:
    p = RESULTS / rel_path
    if not p.exists():
        raise FileNotFoundError(f"Missing raw artifact: {p}")
    return json.loads(p.read_text())


def chart_01_vllm_long_context() -> None:
    """vLLM-TorchTPU TP=4 progression: Baseline (1A) vs Code-Arm+PLE (5B) vs Pallas QSA+Mixed (6C)."""
    cases_lc = [
        ("32K/256\nc=1", "isl32k_osl256_c1", "core"),
        ("32K/256\nc=8", "isl32k_osl256_c8", "core"),
        ("64K/256\nc=1", "isl64k_osl256_c1", "core"),
        ("64K/256\nc=4", "isl64k_osl256_c4", "core"),
        ("128K/256\nc=1", "isl128k_osl256_c1", "core"),
    ]
    cases_tpot = [
        ("512/256\nc=1", "isl512_osl256_c1", "short_compare"),
        ("1K/256\nc=1", "isl1k_osl256_c1", "core"),
        ("32K/256\nc=1", "isl32k_osl256_c1", "core"),
        ("64K/256\nc=1", "isl64k_osl256_c1", "core"),
        ("128K/256\nc=1", "isl128k_osl256_c1", "core"),
    ]

    def get_ttft(cases, prefix_fn):
        return np.array([load_json(prefix_fn(n, s))["ttft_ms"]["p50"] / 1000.0 for _, n, s in cases])

    def get_tpot(cases, prefix_fn):
        return np.array([load_json(prefix_fn(n, s))["tpot_ms"]["p50"] for _, n, s in cases])

    b_ttft = get_ttft(cases_lc, lambda n, s: f"vllm-torchtpu/iter1a_tp4_bf16_nopc/{s}/{n}.json")
    i5_ttft = get_ttft(cases_lc, lambda n, s: f"vllm-torchtpu/iter5b_code_arm_qsa_ple/tp4/{n}.json")
    i6_ttft = get_ttft(cases_lc, lambda n, s: f"vllm-torchtpu/iter6c_pallas_qsa_mixed_ple/tp4/{n}.json")

    b_tpot = get_tpot(cases_tpot, lambda n, s: f"vllm-torchtpu/iter1a_tp4_bf16_nopc/{s}/{n}.json")
    i5_tpot = get_tpot(cases_tpot, lambda n, s: f"vllm-torchtpu/iter5b_code_arm_qsa_ple/tp4/{n}.json")
    i6_tpot = get_tpot(cases_tpot, lambda n, s: f"vllm-torchtpu/iter6c_pallas_qsa_mixed_ple/tp4/{n}.json")

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.1))
    w = 0.26

    # Left: Long-context cold TTFT
    x = np.arange(len(cases_lc))
    ax = axes[0]
    for off, vals, lbl, col in [
        (-w, b_ttft, "Baseline BF16 (Iter 1A)", C_SLATE),
        (0.0, i5_ttft, "Code-Arm QSA + PLE (Iter 5B)", C_BLUE),
        (w, i6_ttft, "Pallas QSA + Mixed-Batch + PLE (Iter 6C)", C_TEAL),
    ]:
        bars = ax.bar(x + off, vals, w, label=lbl, color=col)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.7, f"{v:.1f}s",
                    ha="center", va="bottom", fontsize=7.6, fontweight="bold" if col == C_TEAL else "normal")
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cases_lc])
    ax.set_ylabel("Median TTFT (seconds, lower is better)")
    ax.set_title("vLLM-TorchTPU Long-Context Cold Prefill TTFT (TP=4)")
    ax.set_ylim(0, max(b_ttft) * 1.18)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    # Right: Single-stream Decode TPOT across 512..128K
    x2 = np.arange(len(cases_tpot))
    ax = axes[1]
    for off, vals, lbl, col in [
        (-w, b_tpot, "Baseline BF16 (Iter 1A)", C_SLATE),
        (0.0, i5_tpot, "Code-Arm QSA + PLE (Iter 5B)", C_BLUE),
        (w, i6_tpot, "Pallas QSA + Mixed-Batch + PLE (Iter 6C)", C_TEAL),
    ]:
        bars = ax.bar(x2 + off, vals, w, label=lbl, color=col)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.25, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=7.8, fontweight="bold" if col == C_TEAL else "normal")
    ax.set_xticks(x2)
    ax.set_xticklabels([c[0] for c in cases_tpot])
    ax.set_ylabel("Median TPOT (ms/token, lower is better)")
    ax.set_title("vLLM-TorchTPU Single-Stream Decode TPOT (TP=4)")
    ax.set_ylim(0, max(b_tpot) * 1.18)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    fig.suptitle("Qwen4-35B-A3B on TPU v5p (TP=4): Pallas QSA + Layer-2 PLE Progression",
                 fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(ASSETS / "01_vllm_long_context_scaling.png", bbox_inches="tight")
    plt.close(fig)


def chart_02_vllm_vs_sglang_tp4() -> None:
    """Matched <=2048 TP=4 comparison: vLLM-TorchTPU Iter 6C vs SGLang-TorchTPU Iter 5 & Iter 6."""
    pts = [
        ("512/256\nc=64", "isl512_osl256_c64", "short_compare"),
        ("1K/256\nc=64", "isl1k_osl256_c64", "core"),
        ("1K/960\nc=64", "isl1k_osl960_c64", "short_compare"),
        ("1.5K/256\nPC 100% c=16", "pc_isl1536_p1280_hr100_c16", "short_prefix"),
    ]
    v1_out, v6_out, s5_out, s6_out = [], [], [], []
    for _, name, sub in pts:
        v1_path = f"vllm-torchtpu/iter1b_bf16_pc/tp4_short_prefix/{name}.json" if sub == "short_prefix" else f"vllm-torchtpu/iter1a_tp4_bf16_nopc/{sub}/{name}.json"
        v1_out.append(load_json(v1_path)["output_tok_s"])
        v6_out.append(load_json(f"vllm-torchtpu/iter6c_pallas_qsa_mixed_ple/tp4/{name}.json")["output_tok_s"])
        s5_out.append(load_json(f"sglang-torchtpu/iter5_diag_fixes/tp4/{name}.json")["output_tok_s"])
        s6_out.append(load_json(f"sglang-torchtpu/iter6_pallas_hc/tp4/{name}.json")["output_tok_s"])

    s3_128 = load_json("sglang-torchtpu/iter3_pallas_moe_batched_rpa_bs128/tp4/isl1k_osl960_c128.json")["output_tok_s"]
    s5_128 = load_json("sglang-torchtpu/iter5_diag_fixes/tp4/isl1k_osl960_c128.json")["output_tok_s"]
    s6_128 = load_json("sglang-torchtpu/iter6_pallas_hc/tp4/isl1k_osl960_c128.json")["output_tok_s"]

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.2), gridspec_kw={"width_ratios": [1.5, 1.05]})

    # Left: Matched concurrency (c=64 and PC c=16)
    ax = axes[0]
    x = np.arange(len(pts))
    w = 0.20
    for off, arr, lbl, col in [
        (-1.5 * w, v1_out, "vLLM Baseline (Iter 1A/1B)", C_SLATE),
        (-0.5 * w, v6_out, "vLLM Optimized (Iter 6C)", C_TEAL),
        (0.5 * w, s5_out, "SGLang Iter 5 (Packed PLE)", C_AMBER),
        (1.5 * w, s6_out, "SGLang Optimized (Iter 6: Pallas HC)", C_ORANGE),
    ]:
        bars = ax.bar(x + off, arr, w, label=lbl, color=col)
        for bar, v in zip(bars, arr):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 55, f"{v:,.0f}",
                    ha="center", va="bottom", fontsize=7.4, fontweight="bold" if col in (C_TEAL, C_ORANGE) else "normal")
    ax.set_xticks(x)
    ax.set_xticklabels([p[0] for p in pts])
    ax.set_ylabel("Output Throughput (tok/s on 4 chips)")
    ax.set_title("Matched Short-Context Workloads (TP=4, <=2048 Context)")
    ax.set_ylim(0, max(s6_out) * 1.18)
    ax.legend(frameon=False, fontsize=8.3, loc="upper left")

    # Right: Peak TP=4 throughput progression (1K/960)
    ax = axes[1]
    prog_labels = [
        "vLLM\nIter 1A\n(c=64)",
        "vLLM\nIter 6C\n(c=64)",
        "SGLang\nIter 3\n(c=128)",
        "SGLang\nIter 5\n(c=128)",
        "SGLang\nIter 6\n(c=128)",
    ]
    prog_vals = [v1_out[2], v6_out[2], s3_128, s5_128, s6_128]
    prog_cols = [C_SLATE, C_TEAL, C_AMBER, "#fb8c00", C_DARK_ORANGE]
    bars = ax.bar(np.arange(len(prog_labels)), prog_vals, width=0.58, color=prog_cols)
    for bar, v in zip(bars, prog_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 85, f"{v:,.0f}\n({v/4:.0f}/ch)",
                ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(np.arange(len(prog_labels)))
    ax.set_xticklabels(prog_labels, fontsize=8.4)
    ax.set_ylabel("Peak Output Throughput (tok/s on 4 chips)")
    ax.set_title("Peak TP=4 Throughput (1K/960, BF16)")
    ax.set_ylim(0, max(prog_vals) * 1.22)

    fig.suptitle("vLLM-TorchTPU vs. SGLang-TorchTPU on TPU v5p (TP=4, 4 Chips)",
                 fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(ASSETS / "02_vllm_vs_sglang_matched_tp4.png", bbox_inches="tight")
    plt.close(fig)


def chart_03_fleet_16chip_scaling() -> None:
    """16-chip (4 x TP=4) fleet scaling across vLLM-TorchTPU Iter 6C and SGLang-TorchTPU Iter 6."""
    labels = [
        "vLLM\nIter 1A\n(c=256)",
        "vLLM\nIter 6C\n(c=256)",
        "SGLang\nIter 2A\n(c=256)",
        "SGLang\nIter 3\n(c=512)",
        "SGLang\nIter 5\n(c=512)",
        "SGLang\nIter 6\n(c=512)",
    ]
    v1a = load_json("vllm-torchtpu/iter1a_4xtp4_bf16_nopc/isl1k_osl960_c256.json")
    v6c = load_json("vllm-torchtpu/iter6c_pallas_qsa_mixed_ple/4xtp4/isl1k_osl960_c256.json")
    s2a = load_json("sglang-torchtpu/iter2a_compiled_nopc/4xtp4_short_fleet/isl1k_osl960_c256.json")
    s3 = load_json("sglang-torchtpu/iter3_pallas_moe_batched_rpa_bs128/4xtp4_fleet/isl1k_osl960_c512.json")
    s5 = load_json("sglang-torchtpu/iter5_diag_fixes/4xtp4/isl1k_osl960_c512.json")
    s6 = load_json("sglang-torchtpu/iter6_pallas_hc/4xtp4/isl1k_osl960_c512.json")

    vals = [x["output_tok_s"] for x in (v1a, v6c, s2a, s3, s5, s6)]
    per_chip = [v / 16.0 for v in vals]
    cols = [C_SLATE, C_TEAL, "#ffb74d", C_AMBER, C_ORANGE, C_DARK_ORANGE]

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.1))
    ax = axes[0]
    bars = ax.bar(np.arange(len(labels)), vals, width=0.58, color=cols)
    for bar, v, pc in zip(bars, vals, per_chip):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 320, f"{v:,.0f}\n({pc:.0f}/ch)",
                ha="center", va="bottom", fontsize=7.9, fontweight="bold")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylabel("Aggregate Output Throughput (tok/s on 16 chips)")
    ax.set_title("16-Chip Fleet Peak Throughput (1K/960, 4 x TP=4)")
    ax.set_ylim(0, max(vals) * 1.21)

    # Right: SGLang Iter 6 vs Iter 5 16-chip workload sweep
    ax = axes[1]
    s_cases = [
        ("1K/256\nc=256", "isl1k_osl256_c256.json"),
        ("1K/256\nc=512", "isl1k_osl256_c512.json"),
        ("512/256\nc=256", "isl512_osl256_c256.json"),
        ("512/256\nc=512", "isl512_osl256_c512.json"),
        ("1K/960\nc=256", "isl1k_osl960_c256.json"),
        ("1K/960\nc=512", "isl1k_osl960_c512.json"),
    ]
    s5_vals = [load_json(f"sglang-torchtpu/iter5_diag_fixes/4xtp4/{fn}")["output_tok_s"] for _, fn in s_cases]
    s6_vals = [load_json(f"sglang-torchtpu/iter6_pallas_hc/4xtp4/{fn}")["output_tok_s"] for _, fn in s_cases]
    x = np.arange(len(s_cases))
    w = 0.36
    b5 = ax.bar(x - w / 2, s5_vals, w, label="SGLang Iter 5 (Packed PLE)", color=C_AMBER)
    b6 = ax.bar(x + w / 2, s6_vals, w, label="SGLang Iter 6 (+ Pallas HC)", color=C_DARK_ORANGE)
    for bar, v in zip(b5, s5_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 280, f"{v/1000:.1f}k", ha="center", va="bottom", fontsize=7.4)
    for bar, v in zip(b6, s6_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 280, f"{v/1000:.1f}k", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in s_cases], fontsize=8.4)
    ax.set_ylabel("Aggregate Output Throughput (tok/s on 16 chips)")
    ax.set_title("SGLang 16-Chip Fleet: Iter 5 vs. Iter 6 Pallas HC")
    ax.set_ylim(0, max(s6_vals) * 1.20)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    fig.suptitle("16-Chip TPU v5p (2x2x4) Multi-Replica Scaling (98.6%-99.8% Linear Efficiency)",
                 fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(ASSETS / "03_fleet_16chip_scaling.png", bbox_inches="tight")
    plt.close(fig)


def chart_04_prefix_caching() -> None:
    """Prefix caching sweeps on 32K long context (vLLM 1B vs 5B vs 6C) & 1.5K matched (vLLM 6C vs SGLang 6)."""
    pts_32k = [
        ("Cold\n(0%)", "isl32k_osl256_c8.json", "pc_isl32k_p25k6_hr0_c8.json"),
        ("16K pfx\n100% hit", "pc_isl32k_p16k_hr100_c8.json", "pc_isl32k_p16k_hr100_c8.json"),
        ("25.6K pfx\n50% hit", "pc_isl32k_p25k6_hr50_c8.json", "pc_isl32k_p25k6_hr50_c8.json"),
        ("25.6K pfx\n80% hit", "pc_isl32k_p25k6_hr80_c8.json", "pc_isl32k_p25k6_hr80_c8.json"),
        ("25.6K pfx\n100% hit", "pc_isl32k_p25k6_hr100_c8.json", "pc_isl32k_p25k6_hr100_c8.json"),
        ("30.4K pfx\n100% hit", "pc_isl32k_p30k4_hr100_c8.json", "pc_isl32k_p30k4_hr100_c8.json"),
    ]
    v1b_tps, v5b_tps, v6c_tps = [], [], []
    for _, f_opt, f1 in pts_32k:
        v1b_tps.append(load_json(f"vllm-torchtpu/iter1b_bf16_pc/tp4_prefix/{f1}")["output_tok_s"])
        v5b_tps.append(load_json(f"vllm-torchtpu/iter5b_code_arm_qsa_ple/tp4/{f_opt}")["output_tok_s"])
        v6c_tps.append(load_json(f"vllm-torchtpu/iter6c_pallas_qsa_mixed_ple/tp4/{f_opt}")["output_tok_s"])

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.1))
    x = np.arange(len(pts_32k))
    w = 0.26
    ax = axes[0]
    for off, arr, lbl, col in [
        (-w, v1b_tps, "vLLM Baseline + APC (Iter 1B)", C_SLATE),
        (0.0, v5b_tps, "vLLM Code-Arm + APC (Iter 5B)", C_BLUE),
        (w, v6c_tps, "vLLM Pallas QSA + APC (Iter 6C)", C_TEAL),
    ]:
        bars = ax.bar(x + off, arr, w, label=lbl, color=col)
        for bar, v in zip(bars, arr):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 4.0, f"{v:.0f}",
                    ha="center", va="bottom", fontsize=7.4, fontweight="bold" if col == C_TEAL else "normal")
    ax.set_xticks(x)
    ax.set_xticklabels([p[0] for p in pts_32k], fontsize=8.4)
    ax.set_ylabel("Output Throughput (tok/s on 4 chips)")
    ax.set_title("32K Long-Context Prefix Caching Sweep (32K/256, c=8, TP=4)")
    ax.set_ylim(0, max(v6c_tps) * 1.18)
    ax.legend(frameon=False, fontsize=8.4, loc="upper left")

    # Right: Matched 1.5K/256 c=16 prefix sweep (vLLM Iter 6C APC vs SGLang Iter 6 Radix)
    ax = axes[1]
    pts_15 = [
        ("Cold\n(0%)", "pc_isl1536_p0_hr0_c16.json"),
        ("768 pfx\n100% hit", "pc_isl1536_p768_hr100_c16.json"),
        ("1280 pfx\n50% hit", "pc_isl1536_p1280_hr50_c16.json"),
        ("1280 pfx\n80% hit", "pc_isl1536_p1280_hr80_c16.json"),
        ("1280 pfx\n100% hit", "pc_isl1536_p1280_hr100_c16.json"),
    ]
    x2 = np.arange(len(pts_15))
    w2 = 0.36
    v6_15 = [load_json(f"vllm-torchtpu/iter6c_pallas_qsa_mixed_ple/tp4/{f}")["output_tok_s"] for _, f in pts_15]
    s6_15 = [load_json(f"sglang-torchtpu/iter6_pallas_hc/tp4/{f}")["output_tok_s"] for _, f in pts_15]
    v6_tt = [load_json(f"vllm-torchtpu/iter6c_pallas_qsa_mixed_ple/tp4/{f}")["ttft_ms"]["p50"] for _, f in pts_15]
    s6_tt = [load_json(f"sglang-torchtpu/iter6_pallas_hc/tp4/{f}")["ttft_ms"]["p50"] for _, f in pts_15]

    b1 = ax.bar(x2 - w2 / 2, v6_15, w2, label="vLLM Iter 6C (APC)", color=C_TEAL)
    b2 = ax.bar(x2 + w2 / 2, s6_15, w2, label="SGLang Iter 6 (RadixAttention)", color=C_ORANGE)
    for bar, v, t in zip(b1, v6_15, v6_tt):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 22, f"{v:,.0f}\n{t:.0f}ms", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    for bar, v, t in zip(b2, s6_15, s6_tt):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 22, f"{v:,.0f}\n{t:.0f}ms", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x2)
    ax.set_xticklabels([p[0] for p in pts_15], fontsize=8.3)
    ax.set_ylabel("Output Throughput (tok/s on 4 chips)")
    ax.set_title("Matched Prefix Caching (1.5K/256, c=16, TP=4; label = tok/s & TTFT)")
    ax.set_ylim(0, max(v6_15) * 1.24)
    ax.legend(frameon=False, fontsize=8.4, loc="upper left")

    fig.suptitle("Prefix Caching Impact Across Long (32K) and Short (1.5K) Contexts on TPU v5p",
                 fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(ASSETS / "04_prefix_caching_sweeps.png", bbox_inches="tight")
    plt.close(fig)


def chart_05_xprof_breakdowns() -> None:
    """Stacked XProf HLO breakdowns directly from archived tpu-diagnostics reports."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.3))

    # Panel A: vLLM 32K Prefill Chunk 2 (16K..24K, 100% verbatim measured across all 3 runs)
    # Grouped bars avoid mixing wall clock with overlapping Events-DB QSA wrapper sums in Iter 1B.
    # Verbatim from qwen4_v5p_vllm_iter6_32k_pallas_qsa_report.md Sec 1 & Sec 5.1.
    ax = axes[0]
    cats = ["Iter 1B\n(Baseline)", "Iter 5B\n(Code-Arm)", "Iter 6\n(Pallas QSA)"]
    x_a = np.arange(len(cats))
    w_a = 0.36
    c2_wall = [2801.93, 1216.63, 432.62]
    c2_qsa = [2572.64, 893.91, 131.55]
    b_w = ax.bar(x_a - w_a / 2, c2_wall, w_a, label="Total Chunk-2 Wall (XLA Modules)", color=C_SLATE)
    b_q = ax.bar(x_a + w_a / 2, c2_qsa, w_a, label="qsa.py Subtotal (QSA Attn)", color=C_RED)
    for bar, v in zip(b_w, c2_wall):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 50, f"{v:,.1f}", ha="center", va="bottom", fontweight="bold", fontsize=8.0)
    for bar, v in zip(b_q, c2_qsa):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 50, f"{v:,.1f}", ha="center", va="bottom", fontweight="bold", fontsize=8.0, color=C_RED)
    ax.axhline(96.4, color=C_GREEN, linestyle="--", linewidth=1.3, label="v5p Chunk-2 SoL (96.4 ms)")
    ax.set_xticks(x_a)
    ax.set_xticklabels(cats)
    ax.set_ylabel("32K Prefill Chunk-2 Time (ms, 8K tok)")
    ax.set_title("vLLM 32K Prefill Chunk 2 (XProf)\nQSA 19.6x Faster, 6.5x Total Cut")
    ax.set_ylim(0, 3250)
    ax.legend(frameon=False, fontsize=7.6, loc="upper right")

    # Panel B: vLLM 32K Decode (Iter 1B 14.19ms -> Iter 5B 10.20ms -> Iter 6 8.31ms active self)
    # Measured verbatim from qwen4_v5p_vllm_iter6_32k_pallas_qsa_report.md Section 5.2
    ax = axes[1]
    cats = ["Iter 1B\n(Baseline)", "Iter 5B\n(Code+PLE)", "Iter 6\n(Pallas QSA)"]
    data = {
        "QSA Sparse Attn": [4.338, 3.042, 1.224],
        "Layer-2 PLE State": [2.870, 0.339, 0.325],
        "Hyper-Connections": [1.890, 2.006, 1.947],
        "MoE + Router": [1.691, 1.615, 1.691],
        "AR + GDN + RPA + Other": [3.400, 3.194, 3.122],
    }
    cols = [C_RED, C_ORANGE, C_PURPLE, C_BLUE, C_SLATE]
    bottom = np.zeros(3)
    for (k, vals), col in zip(data.items(), cols):
        ax.bar(cats, vals, bottom=bottom, width=0.52, label=k, color=col)
        bottom += np.array(vals)
    for i, tot in enumerate(bottom):
        ax.text(i, tot + 0.28, f"{tot:.2f} ms", ha="center", va="bottom", fontweight="bold", fontsize=8.8)
    ax.axhline(1.047, color=C_GREEN, linestyle="--", linewidth=1.3, label="v5p SoL Floor (1.05 ms)")
    ax.set_ylabel("Steady Decode Active Self Time (ms/step)")
    ax.set_title("vLLM 32K Decode (XProf)\nPLE -89%, QSA -72% -> 8.31 ms")
    ax.set_ylim(0, 16.5)
    ax.legend(frameon=False, fontsize=7.4, loc="upper right")

    # Panel C: SGLang 2K Extend (Iter 3 125.3ms -> Iter 5 105.2ms -> Iter 6 74.5ms step-to-step)
    # Measured verbatim from qwen4_v5p_sglang_iter5_report.md & qwen4_v5p_sglang_iter6_report.md Sec 3.1
    ax = axes[2]
    cats = ["Iter 3\n(Unpatched)", "Iter 5\n(Packed PLE)", "Iter 6\n(+ Pallas HC)"]
    data = {
        "Hyper-Connections": [42.32, 42.05, 11.38],
        "Layer-2 PLE": [21.00, 2.87, 2.90],
        "MoE (All Ops)": [29.97, 29.01, 29.56],
        "TP All-Reduce": [8.61, 8.68, 8.63],
        "GDN + RPA + Post + Other": [23.44, 22.64, 22.03],
    }
    cols = [C_PURPLE, C_RED, C_BLUE, C_AMBER, C_SLATE]
    bottom = np.zeros(3)
    for (k, vals), col in zip(data.items(), cols):
        ax.bar(cats, vals, bottom=bottom, width=0.52, label=k, color=col)
        bottom += np.array(vals)
    for i, tot in enumerate(bottom):
        ax.text(i, tot + 2.2, f"{tot:.1f} ms", ha="center", va="bottom", fontweight="bold", fontsize=8.8)
    ax.set_ylabel("2K Extend Step-to-Step Time (ms)")
    ax.set_title("SGLang 2K Extend (XProf)\nPLE -86%, HC -73% -> 74.5 ms")
    ax.set_ylim(0, 155)
    ax.legend(frameon=False, fontsize=7.4, loc="upper right")

    fig.suptitle("XProf HLO Attribution Across Optimization Iterations (TPU v5p, TP=4)",
                 fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(ASSETS / "05_xprof_before_after_breakdowns.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    chart_01_vllm_long_context()
    chart_02_vllm_vs_sglang_tp4()
    chart_03_fleet_16chip_scaling()
    chart_04_prefix_caching()
    chart_05_xprof_breakdowns()
    for p in sorted(ASSETS.glob("*.png")):
        print(f"Generated {p.name} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
