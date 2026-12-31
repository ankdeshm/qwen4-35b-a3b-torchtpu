#!/usr/bin/env python3
"""Generate 3 publication-grade TPU v7x-8 charts directly from raw JSONs."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent.parent
V78 = REPO / "results/v7x-8"
V716 = REPO / "results/v7x-16"
V516 = REPO / "results/v5p-16"
OUT_DIR = REPO / "assets/v7x-8"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#fafafa",
    "axes.edgecolor": "#cccccc",
    "axes.grid": True,
    "grid.color": "#e2e2e2",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "font.size": 10.2,
    "axes.titlesize": 11.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.4,
})

C_VLLM_FP8 = "#1a73e8"
C_VLLM_BF16 = "#34a853"
C_VLLM_TP8 = "#0d47a1"
C_SG_INDEP = "#e37400"
C_SG_DP4 = "#fbbc04"
C_SG_TP8 = "#c5221f"
C_V5P = "#7c8b99"

SUBDIR_PRIORITY = {"": 0, "core": 1, "short_compare": 2, "prefix": 3, "scaling": 4}


def _subdir_rank(run_dir: Path, p: Path) -> tuple[int, str]:
    rel = p.relative_to(run_dir)
    sub = rel.parts[0] if len(rel.parts) > 1 else ""
    return (SUBDIR_PRIORITY.get(sub, 99), rel.as_posix())


def load_cases(run_dir: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for p in sorted(run_dir.rglob("*.json"), key=lambda x: _subdir_rank(run_dir, x)):
        if "accuracy" in p.parts or p.name in (
            "suite_summary.json",
            "fleet_summary.json",
            "coherence_gate.json",
            "verify.json",
        ):
            continue
        obj = json.loads(p.read_text())
        if "output_tok_s" in obj and p.stem not in out:
            out[p.stem] = obj
    return out


def agg(cases: dict[str, dict], stem: str) -> dict | None:
    reps = [cases[f"{stem}_r{i}"] for i in (1, 2, 3) if f"{stem}_r{i}" in cases]
    if reps:
        outs = [r["output_tok_s"] for r in reps]
        mean_out = statistics.mean(outs)
        return {
            "out": mean_out,
            "err_low": mean_out - min(outs),
            "err_high": max(outs) - mean_out,
            "ttft": statistics.mean([r["ttft_ms"]["p50"] for r in reps]),
            "ttft_p99": statistics.mean([r["ttft_ms"]["p99"] for r in reps]),
            "tpot": statistics.mean([r["tpot_ms"]["p50"] for r in reps]),
            "n": len(reps),
        }
    if stem in cases:
        r = cases[stem]
        return {
            "out": r["output_tok_s"],
            "err_low": 0.0,
            "err_high": 0.0,
            "ttft": r["ttft_ms"]["p50"],
            "ttft_p99": r["ttft_ms"]["p99"],
            "tpot": r["tpot_ms"]["p50"],
            "n": 1,
        }
    return None


def main() -> None:
    v_fp8 = load_cases(V78 / "vllm-torchtpu/fleet-8x-tp2-fp8-pallas-opt")
    v_bf16 = load_cases(V78 / "vllm-torchtpu/fleet-8x-tp2-bf16-pallas-opt")
    v_tp8 = load_cases(V78 / "vllm-torchtpu/fleet-2x-tp8-bf16-pallas-opt")
    s_indep = load_cases(V78 / "sglang-torchtpu/fleet-8x-tp2-bf16-indep-xprof-opt")
    s_dp4 = load_cases(V78 / "sglang-torchtpu/fleet-8x-tp2-bf16-dp4-radix")
    s_tp8 = load_cases(V78 / "sglang-torchtpu/fleet-2x-tp8-bf16-xprof-opt")

    # ── Chart 1: 8-Chip Fleet Throughput Scaling (1K/960) ───────────────────
    fig, ax = plt.subplots(figsize=(11.6, 5.9), dpi=180)
    series = [
        ("vLLM 8×TP=2 MoE-FP8 (Pallas+PLE+RPA)", v_fp8, [256, 512, 1024, 2048], C_VLLM_FP8, "o", "-"),
        ("vLLM 8×TP=2 BF16 (Pallas+PLE+RPA, matched)", v_bf16, [256, 512, 1024, 2048], C_VLLM_BF16, "^", "-"),
        ("SGLang 8×TP=2 Indep BF16 (PLE+HC+XProf)", s_indep, [128, 512, 1024, 2048], C_SG_INDEP, "s", "-"),
        ("SGLang 8×TP=2 DP4 BF16 (barrier-bound)", s_dp4, [128, 512, 1024, 2048], C_SG_DP4, "D", ":"),
        ("SGLang 2×TP=8 BF16 (4 ch/replica)", s_tp8, [64, 256, 512], C_SG_TP8, "P", "--"),
        ("vLLM 2×TP=8 BF16 (4 ch/replica, 128K)", v_tp8, [128, 256], C_VLLM_TP8, "v", "-."),
    ]
    offsets = {
        (C_VLLM_FP8, 256): (0, 8),
        (C_VLLM_FP8, 512): (0, 9),
        (C_VLLM_FP8, 1024): (0, 9),
        (C_VLLM_FP8, 2048): (0, 9),
        (C_VLLM_BF16, 256): (0, -15),
        (C_VLLM_BF16, 512): (22, -13),
        (C_VLLM_BF16, 1024): (0, -15),
        (C_VLLM_BF16, 2048): (0, -15),
        (C_SG_INDEP, 512): (-26, 7),
        (C_SG_INDEP, 1024): (22, 6),
        (C_SG_INDEP, 2048): (0, 9),
        (C_SG_DP4, 1024): (-26, -15),
        (C_SG_DP4, 2048): (0, -15),
        (C_SG_TP8, 512): (0, 8),
        (C_VLLM_TP8, 256): (0, -15),
    }
    for label, cases, cs, color, marker, ls in series:
        xs, ys, err_lo, err_hi = [], [], [], []
        for c in cs:
            a = agg(cases, f"isl1k_osl960_c{c}")
            if a:
                xs.append(c)
                ys.append(a["out"] / 1000.0)
                err_lo.append(a["err_low"] / 1000.0)
                err_hi.append(a["err_high"] / 1000.0)
        ax.errorbar(xs, ys, yerr=[err_lo, err_hi], label=label, color=color, marker=marker, linestyle=ls, linewidth=2.2, markersize=6.8, capsize=3)
        for x, y in zip(xs, ys):
            if (color, x) in offsets:
                dx, dy = offsets[(color, x)]
                ax.annotate(f"{y:.1f}K", (x, y), xytext=(dx, dy), textcoords="offset points",
                            ha="center", fontsize=8.4, fontweight="bold", color=color)

    ax.set_xscale("log", base=2)
    ax.set_xticks([64, 128, 256, 512, 1024, 2048])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Slice Concurrency (8 Physical TPU v7x Chips, ISL=1024 / OSL=960 Cold)")
    ax.set_ylabel("Aggregate Output Throughput (K tok/s)")
    ax.set_title("Qwen4-35B-A3B on Cloud TPU v7x-8: Unconfounded BF16 & MoE-FP8 Scaling (1K/960)")
    ax.set_ylim(0, 58)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.6)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "01_v7x8_fleet_scaling_vllm_vs_sglang.png")
    plt.close(fig)

    # ── Chart 2: Paired TPOT vs. Throughput & TTFT vs. Throughput (1K/960) ──
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.8), dpi=180)
    pareto = [
        ("vLLM 8×TP=2 MoE-FP8 (PLE+RPA)", v_fp8, [256, 512, 1024, 2048], C_VLLM_FP8, "o", "-"),
        ("vLLM 8×TP=2 BF16 (PLE+RPA)", v_bf16, [256, 512, 1024, 2048], C_VLLM_BF16, "^", "-"),
        ("SGLang 8×TP=2 Indep BF16", s_indep, [128, 512, 1024, 2048], C_SG_INDEP, "s", "-"),
        ("SGLang 8×TP=2 DP4 BF16", s_dp4, [128, 512, 1024, 2048], C_SG_DP4, "D", ":"),
        ("vLLM 2×TP=8 BF16", v_tp8, [128, 256], C_VLLM_TP8, "v", "-."),
        ("SGLang 2×TP=8 BF16", s_tp8, [64, 256, 512], C_SG_TP8, "P", "--"),
    ]
    poff1 = {
        ("vLLM 8×TP=2 MoE-FP8 (PLE+RPA)", "c=512"): (8, 5),
        ("vLLM 8×TP=2 MoE-FP8 (PLE+RPA)", "c=1024"): (-6, 8),
        ("vLLM 8×TP=2 MoE-FP8 (PLE+RPA)", "c=2048"): (-10, 8),
        ("vLLM 8×TP=2 BF16 (PLE+RPA)", "c=512"): (12, -13),
        ("vLLM 8×TP=2 BF16 (PLE+RPA)", "c=1024"): (8, -10),
        ("vLLM 8×TP=2 BF16 (PLE+RPA)", "c=2048"): (-12, -14),
        ("SGLang 8×TP=2 Indep BF16", "c=512"): (-36, -6),
        ("SGLang 8×TP=2 Indep BF16", "c=1024"): (-38, 2),
        ("SGLang 8×TP=2 Indep BF16", "c=2048"): (-38, 3),
        ("SGLang 8×TP=2 DP4 BF16", "c=1024"): (-24, 14),
        ("SGLang 8×TP=2 DP4 BF16", "c=2048"): (-42, -14),
        ("SGLang 2×TP=8 BF16", "c=512"): (7, -4),
    }
    poff2 = {
        ("vLLM 8×TP=2 MoE-FP8 (PLE+RPA)", "c=1024"): (-10, 14),
        ("vLLM 8×TP=2 MoE-FP8 (PLE+RPA)", "c=2048"): (8, 6),
        ("vLLM 8×TP=2 BF16 (PLE+RPA)", "c=1024"): (10, -10),
        ("vLLM 8×TP=2 BF16 (PLE+RPA)", "c=2048"): (8, -10),
        ("SGLang 8×TP=2 Indep BF16", "c=1024"): (0, 8),
        ("SGLang 8×TP=2 Indep BF16", "c=2048"): (-8, 8),
        ("SGLang 8×TP=2 DP4 BF16", "c=1024"): (0, -14),
        ("SGLang 8×TP=2 DP4 BF16", "c=2048"): (-18, -14),
    }
    for label, cases, cs, color, marker, ls in pareto:
        tpots, ttfts, tpss, tags = [], [], [], []
        for c in cs:
            a = agg(cases, f"isl1k_osl960_c{c}")
            if a:
                tpots.append(a["tpot"])
                ttfts.append(a["ttft"] / 1000.0)
                tpss.append(a["out"] / 1000.0)
                tags.append(f"c={c}")
        ax1.plot(tpots, tpss, label=label, color=color, marker=marker, linestyle=ls, linewidth=2.1, markersize=6.4)
        ax2.plot(ttfts, tpss, label=label, color=color, marker=marker, linestyle=ls, linewidth=2.1, markersize=6.4)
        for x1, x2, y, t in zip(tpots, ttfts, tpss, tags):
            if (label, t) in poff1:
                dx1, dy1 = poff1[(label, t)]
                ax1.annotate(t, (x1, y), xytext=(dx1, dy1), textcoords="offset points", fontsize=7.9, color=color, fontweight="bold")
            if (label, t) in poff2:
                dx2, dy2 = poff2[(label, t)]
                ax2.annotate(t, (x2, y), xytext=(dx2, dy2), textcoords="offset points", fontsize=7.9, color=color, fontweight="bold")

    si_2k = agg(s_indep, "isl1k_osl960_c2048")
    assert si_2k
    eff_b_si = si_2k["out"] * si_2k["tpot"] / 1000.0
    eff_b_pct = eff_b_si / 2048.0 * 100.0
    ax1.annotate(f"eff_B ≈ {eff_b_si:.0f} ({eff_b_pct:.0f}% active)\nTTFT p50 = {si_2k['ttft']/1000:.1f}s",
                 (si_2k["tpot"], si_2k["out"] / 1000.0), xytext=(15.0, 48.0),
                 arrowprops=dict(arrowstyle="->", color=C_SG_INDEP, lw=1.2), fontsize=8.1, color=C_SG_INDEP, fontweight="bold")
    ax1.set_xlabel("Median Decode Latency — TPOT p50 (ms, lower is better)")
    ax1.set_ylabel("Aggregate Output Throughput (K tok/s)")
    ax1.set_title("Throughput vs. TPOT p50 (Decode Pacing)")
    ax1.set_xlim(3, 44)
    ax1.set_ylim(0, 56)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.0)

    ax2.annotate(f"Queueing wall:\n{si_2k['ttft']/1000:.1f}s p50 / {si_2k['ttft_p99']/1000:.1f}s p99",
                 (si_2k["ttft"] / 1000.0, si_2k["out"] / 1000.0), xytext=(14.0, 46.5),
                 arrowprops=dict(arrowstyle="->", color=C_SG_INDEP, lw=1.2), fontsize=8.1, color=C_SG_INDEP, fontweight="bold")
    ax2.set_xlabel("Median Time to First Token — TTFT p50 (seconds, lower is better)")
    ax2.set_ylabel("Aggregate Output Throughput (K tok/s)")
    ax2.set_title("Throughput vs. TTFT p50 (Queueing & Prefill Delay)")
    ax2.set_xlim(0, 32)
    ax2.set_ylim(0, 56)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.0)

    fig.suptitle("Qwen4-35B-A3B on TPU v7x-8: Paired TPOT & TTFT Trade-Offs (1K/960 Cold)", fontsize=12.6, fontweight="bold", y=0.99)
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT_DIR / "02_v7x8_paired_tpot_and_ttft_tradeoffs.png")
    plt.close(fig)

    # ── Chart 3: 32K least_inflight Prefix Caching + Cross-Topology Scaling ─
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.7), dpi=180)

    lc_cats = [
        "8×TP=2 MoE-FP8\n(c=64, 8 replicas)",
        "8×TP=2 BF16\n(c=64, 8 replicas)",
        "2×TP=8 BF16\n(c=16, 2 replicas)",
    ]
    cold_vals = [
        agg(v_fp8, "isl32k_osl256_c64")["out"],
        agg(v_bf16, "isl32k_osl256_c64")["out"],
        agg(v_tp8, "isl32k_osl256_c16")["out"],
    ]
    pc_vals = [
        agg(v_fp8, "pc_isl32k_p30k4_hr100_c64")["out"],
        agg(v_bf16, "pc_isl32k_p30k4_hr100_c64")["out"],
        agg(v_tp8, "pc_isl32k_p30k4_hr100_c16")["out"],
    ]
    x = np.arange(len(lc_cats))
    w = 0.34
    b1 = ax1.bar(x - w / 2, cold_vals, w, label="32K/256 Cold (0% cache hit)", color="#9aa7b4")
    b2 = ax1.bar(x + w / 2, pc_vals, w, label="32K/256 30.4K Prefix (g=1, least_inflight)", color=C_VLLM_FP8)
    for bar, val in zip(b1, cold_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 25, f"{val:,.1f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#444444")
    for bar, cval, pval in zip(b2, cold_vals, pc_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, pval + 25, f"{pval:,.1f}\n({pval/cval:.2f}×)", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_VLLM_FP8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(lc_cats, fontsize=8.8)
    ax1.set_ylabel("8-Chip Aggregate Output Throughput (tok/s)")
    ax1.set_title("vLLM-TorchTPU on v7x-8: 32K Prefix Caching (least_inflight, n=3)")
    ax1.set_ylim(0, 1850)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", fontsize=8.4)

    # Panel 2: Per-Chip 1K/960 Peak Scaling across v5p-16, v7x-8, v7x-16
    v5_vllm_ch = json.loads((V516 / "vllm-torchtpu/iter6c_pallas_qsa_mixed_ple/4xtp4/isl1k_osl960_c256.json").read_text())["output_tok_s"] / 16.0
    v5_sg_ch = json.loads((V516 / "sglang-torchtpu/iter6_pallas_hc/4xtp4/isl1k_osl960_c512.json").read_text())["output_tok_s"] / 16.0
    v78_sg_ch = agg(s_indep, "isl1k_osl960_c2048")["out"] / 8.0
    v78_vb_ch = agg(v_bf16, "isl1k_osl960_c2048")["out"] / 8.0
    v78_vf_ch = agg(v_fp8, "isl1k_osl960_c2048")["out"] / 8.0
    v716_sg_ch = agg(load_cases(V716 / "sglang-torchtpu/fleet-16x-tp2-bf16-indep-xprof-opt"), "isl1k_osl960_c4096")["out"] / 16.0
    v716_vb_ch = agg(load_cases(V716 / "vllm-torchtpu/fleet-16x-tp2-bf16-pallas-opt"), "isl1k_osl960_c4096")["out"] / 16.0
    v716_vf_ch = agg(load_cases(V716 / "vllm-torchtpu/fleet-16x-tp2-fp8-pallas-opt"), "isl1k_osl960_c4096")["out"] / 16.0

    cats2 = [
        "v5p-16\nvLLM\nBF16",
        "v5p-16\nSGLang\nBF16",
        "v7x-16\nvLLM BF16\n(Pre-PLE)",
        "v7x-16\nSGLang\nBF16",
        "v7x-8\nSGLang\nBF16",
        "v7x-16\nvLLM FP8\n+PLE/RPA",
        "v7x-8\nvLLM BF16\n+PLE/RPA",
        "v7x-8\nvLLM FP8\n+PLE/RPA",
    ]
    vals2 = [v5_vllm_ch, v5_sg_ch, v716_vb_ch, v716_sg_ch, v78_sg_ch, v716_vf_ch, v78_vb_ch, v78_vf_ch]
    cols2 = [C_V5P, "#9aa7b4", "#8ab4f8", "#f09300", C_SG_INDEP, "#4285f4", C_VLLM_BF16, C_VLLM_FP8]
    bars2 = ax2.bar(range(len(cats2)), vals2, color=cols2, width=0.62)
    ax2.set_xticks(range(len(cats2)))
    ax2.set_xticklabels(cats2, fontsize=7.6)
    ax2.set_ylabel("Per-Chip Peak Output Throughput (tok/s/chip, 1K/960)")
    ax2.set_title("Per-Chip Peak Scaling: TPU v5p-16 vs. v7x-8 vs. v7x-16")
    ax2.set_ylim(0, 7200)
    for b, val in zip(bars2, vals2):
        ax2.text(b.get_x() + b.get_width() / 2, val + 120, f"{val:,.0f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold")

    plt.tight_layout()
    fig.savefig(OUT_DIR / "03_v7x8_long_context_and_cross_topology_scaling.png")
    plt.close(fig)
    print("Generated 3 charts in", OUT_DIR)


if __name__ == "__main__":
    main()
