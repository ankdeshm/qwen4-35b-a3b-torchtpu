#!/usr/bin/env python3
"""Generate 4 publication-grade TPU v7x-16 charts directly from raw JSONs."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent.parent
V7 = REPO / "results/v7x-16"
V5 = REPO / "results/v5p-16"
OUT_DIR = REPO / "assets/v7x-16"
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
    "axes.titlesize": 11.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
})

C_VLLM_FP8 = "#1a73e8"
C_VLLM_BF16 = "#5e97f6"
C_VLLM_TP8 = "#0d47a1"
C_SG_INDEP = "#e37400"
C_SG_DP4 = "#fbbc04"
C_V5P = "#7c8b99"

SUBDIR_PRIORITY = {"": 0, "core": 1, "short_compare": 2, "prefix": 3, "scaling": 4}


def _subdir_rank(run_dir: Path, p: Path) -> tuple[int, str]:
    rel = p.relative_to(run_dir)
    sub = rel.parts[0] if len(rel.parts) > 1 else ""
    return (SUBDIR_PRIORITY.get(sub, 99), rel.as_posix())


def load_cases(run_dir: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for p in sorted(run_dir.rglob("*.json"), key=lambda x: _subdir_rank(run_dir, x)):
        if "accuracy" in p.parts or p.name in ("suite_summary.json", "fleet_summary.json", "verify.json"):
            continue
        obj = json.loads(p.read_text())
        if "output_tok_s" in obj and p.stem not in out:
            out[p.stem] = obj
    return out


def agg(cases: dict[str, dict], stem: str) -> dict | None:
    reps = [cases[f"{stem}_r{i}"] for i in (1, 2, 3) if f"{stem}_r{i}" in cases]
    if reps:
        outs = [r["output_tok_s"] for r in reps]
        return {
            "out": statistics.mean(outs),
            "err": (max(outs) - min(outs)) / 2.0,
            "ttft": statistics.mean([r["ttft_ms"]["p50"] for r in reps]),
            "tpot": statistics.mean([r["tpot_ms"]["p50"] for r in reps]),
            "n": len(reps),
        }
    if stem in cases:
        r = cases[stem]
        return {
            "out": r["output_tok_s"],
            "err": 0.0,
            "ttft": r["ttft_ms"]["p50"],
            "tpot": r["tpot_ms"]["p50"],
            "n": 1,
        }
    return None


def main() -> None:
    v_fp8 = load_cases(V7 / "vllm-torchtpu/fleet-16x-tp2-fp8-pallas-opt")
    v_bf16 = load_cases(V7 / "vllm-torchtpu/fleet-16x-tp2-bf16-pallas-opt")
    v_tp8 = load_cases(V7 / "vllm-torchtpu/fleet-4x-tp8-bf16-pallas-opt")
    s_indep = load_cases(V7 / "sglang-torchtpu/fleet-16x-tp2-bf16-indep-xprof-opt")
    s_dp4 = load_cases(V7 / "sglang-torchtpu/fleet-16x-tp2-bf16-dp4-radix")

    # ── Chart 1: 16-Chip Fleet Throughput Scaling (1K/960) ──────────────────
    fig, ax = plt.subplots(figsize=(11.5, 5.8), dpi=180)
    series = [
        ("vLLM 16×TP=2 MoE-FP8 (Pallas+PLE+RPA)", v_fp8, [1024, 2048, 4096], C_VLLM_FP8, "o", "-"),
        ("SGLang 16×TP=2 Indep BF16 (PLE+HC+XProf)", s_indep, [256, 512, 1024, 2048, 4096], C_SG_INDEP, "s", "-"),
        ("vLLM 16×TP=2 BF16 (Pre-PLE/RPA)", v_bf16, [256, 512, 1024, 2048, 4096], C_VLLM_BF16, "^", "--"),
        ("SGLang 16×TP=2 DP4 BF16 (barrier-bound)", s_dp4, [256, 512, 1024, 2048], C_SG_DP4, "D", ":"),
        ("vLLM 4×TP=8 BF16 (Pallas QSA, 128K)", v_tp8, [64, 256, 512], C_VLLM_TP8, "v", "-."),
    ]
    for label, cases, cs, color, marker, ls in series:
        xs, ys, errs = [], [], []
        for c in cs:
            a = agg(cases, f"isl1k_osl960_c{c}")
            if a:
                xs.append(c)
                ys.append(a["out"] / 1000.0)
                errs.append(a["err"] / 1000.0)
        ax.errorbar(xs, ys, yerr=errs, label=label, color=color, marker=marker, linestyle=ls, linewidth=2.3, markersize=7, capsize=3)
        for x, y in zip(xs, ys):
            if x in (512, 1024, 2048, 4096):
                offsets = {
                    (C_VLLM_FP8, 1024): (0, -15),
                    (C_VLLM_FP8, 2048): (0, 8),
                    (C_VLLM_FP8, 4096): (0, 8),
                    (C_SG_INDEP, 512): (0, 8),
                    (C_SG_INDEP, 1024): (0, 9),
                    (C_SG_INDEP, 2048): (0, 8),
                    (C_SG_INDEP, 4096): (0, 8),
                    (C_VLLM_BF16, 512): (0, 8),
                    (C_VLLM_BF16, 1024): (-18, 7),
                    (C_VLLM_BF16, 2048): (0, 8),
                    (C_VLLM_BF16, 4096): (0, -15),
                    (C_SG_DP4, 512): (0, 8),
                    (C_SG_DP4, 1024): (18, -14),
                    (C_SG_DP4, 2048): (0, -14),
                    (C_VLLM_TP8, 512): (0, -15),
                }
                dx, dy = offsets.get((color, x), (0, 8))
                ax.annotate(f"{y:.1f}K", (x, y), xytext=(dx, dy), textcoords="offset points",
                            ha="center", fontsize=8.6, fontweight="bold", color=color)

    ax.set_xscale("log", base=2)
    ax.set_xticks([64, 256, 512, 1024, 2048, 4096])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Slice Concurrency (16 Physical TPU v7x Chips, ISL=1024 / OSL=960 Cold)")
    ax.set_ylabel("Aggregate Output Throughput (K tok/s)")
    ax.set_title("Qwen4-35B-A3B on Cloud TPU v7x-16: 16-Chip Fleet Throughput Scaling (1K/960)")
    ax.set_ylim(0, 102)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, fontsize=9.0)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "01_v7x16_fleet_scaling_vllm_vs_sglang.png")
    plt.close(fig)

    # ── Chart 2: Paired TPOT vs. Throughput AND TTFT vs. Throughput (1K/960) ─
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.8), dpi=180)
    pareto_series = [
        ("vLLM 16×TP=2 MoE-FP8 (PLE+RPA)", v_fp8, [1024, 2048, 4096], C_VLLM_FP8, "o", "-"),
        ("SGLang 16×TP=2 Indep BF16", s_indep, [256, 512, 1024, 2048, 4096], C_SG_INDEP, "s", "-"),
        ("vLLM 16×TP=2 BF16 (Pre-PLE/RPA)", v_bf16, [256, 512, 1024, 2048, 4096], C_VLLM_BF16, "^", "--"),
        ("SGLang 16×TP=2 DP4 BF16", s_dp4, [256, 512, 1024, 2048], C_SG_DP4, "D", ":"),
        ("vLLM 4×TP=8 BF16", v_tp8, [64, 256, 512], C_VLLM_TP8, "v", "-."),
    ]
    for label, cases, cs, color, marker, ls in pareto_series:
        tpots, ttfts, tpss, tags = [], [], [], []
        for c in cs:
            a = agg(cases, f"isl1k_osl960_c{c}")
            if a:
                tpots.append(a["tpot"])
                ttfts.append(a["ttft"] / 1000.0)
                tpss.append(a["out"] / 1000.0)
                tags.append(f"c={c}")
        ax1.plot(tpots, tpss, label=label, color=color, marker=marker, linestyle=ls, linewidth=2.1, markersize=6.5)
        ax2.plot(ttfts, tpss, label=label, color=color, marker=marker, linestyle=ls, linewidth=2.1, markersize=6.5)
        for x1, x2, y, t in zip(tpots, ttfts, tpss, tags):
            if t in ("c=512", "c=1024", "c=2048", "c=4096"):
                poff1 = {
                    ("SGLang 16×TP=2 Indep BF16", "c=512"): (7, -2),
                    ("SGLang 16×TP=2 Indep BF16", "c=1024"): (-40, -10),
                    ("SGLang 16×TP=2 Indep BF16", "c=2048"): (-40, 2),
                    ("SGLang 16×TP=2 Indep BF16", "c=4096"): (-40, 3),
                    ("SGLang 16×TP=2 DP4 BF16", "c=512"): (-34, 4),
                    ("SGLang 16×TP=2 DP4 BF16", "c=1024"): (7, -4),
                    ("SGLang 16×TP=2 DP4 BF16", "c=2048"): (7, 2),
                    ("vLLM 16×TP=2 MoE-FP8 (PLE+RPA)", "c=1024"): (8, -9),
                    ("vLLM 16×TP=2 MoE-FP8 (PLE+RPA)", "c=2048"): (8, -12),
                    ("vLLM 16×TP=2 MoE-FP8 (PLE+RPA)", "c=4096"): (-10, 8),
                    ("vLLM 16×TP=2 BF16 (Pre-PLE/RPA)", "c=1024"): (8, -6),
                    ("vLLM 16×TP=2 BF16 (Pre-PLE/RPA)", "c=2048"): (8, -10),
                    ("vLLM 16×TP=2 BF16 (Pre-PLE/RPA)", "c=4096"): (-26, -14),
                    ("vLLM 4×TP=8 BF16", "c=512"): (7, -5),
                }
                dx1, dy1 = poff1.get((label, t), (6, 4))
                ax1.annotate(t, (x1, y), xytext=(dx1, dy1), textcoords="offset points", fontsize=8.0, color=color, fontweight="bold")
            if t in ("c=1024", "c=2048", "c=4096"):
                poff2 = {
                    ("SGLang 16×TP=2 Indep BF16", "c=1024"): (10, 6),
                    ("SGLang 16×TP=2 Indep BF16", "c=2048"): (0, -14),
                    ("SGLang 16×TP=2 Indep BF16", "c=4096"): (-6, -15),
                    ("SGLang 16×TP=2 DP4 BF16", "c=1024"): (6, -9),
                    ("SGLang 16×TP=2 DP4 BF16", "c=2048"): (-10, -14),
                    ("vLLM 16×TP=2 MoE-FP8 (PLE+RPA)", "c=1024"): (6, -10),
                    ("vLLM 16×TP=2 MoE-FP8 (PLE+RPA)", "c=2048"): (8, -10),
                    ("vLLM 16×TP=2 MoE-FP8 (PLE+RPA)", "c=4096"): (7, 4),
                    ("vLLM 16×TP=2 BF16 (Pre-PLE/RPA)", "c=2048"): (6, -9),
                    ("vLLM 16×TP=2 BF16 (Pre-PLE/RPA)", "c=4096"): (6, -6),
                }
                dx2, dy2 = poff2.get((label, t), (6, 4))
                ax2.annotate(t, (x2, y), xytext=(dx2, dy2), textcoords="offset points", fontsize=8.0, color=color, fontweight="bold")

    ax1.annotate("eff_B ≈ 768 (19% active)\nTTFT p50 = 23.4s", (10.36, 74.1), xytext=(14.5, 86.5),
                 arrowprops=dict(arrowstyle="->", color=C_SG_INDEP, lw=1.2), fontsize=8.1, color=C_SG_INDEP, fontweight="bold")
    ax1.set_xlabel("Median Decode Latency — TPOT p50 (ms, lower is better)")
    ax1.set_ylabel("Aggregate Output Throughput (K tok/s)")
    ax1.set_title("Throughput vs. TPOT p50 (Decode Pacing)")
    ax1.set_xlim(4, 56)
    ax1.set_ylim(0, 98)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.3)

    ax2.annotate("Queueing wall:\n23.4s p50 / 45.8s p99", (23.38, 74.1), xytext=(14.0, 84.5),
                 arrowprops=dict(arrowstyle="->", color=C_SG_INDEP, lw=1.2), fontsize=8.1, color=C_SG_INDEP, fontweight="bold")
    ax2.set_xlabel("Median Time to First Token — TTFT p50 (seconds, lower is better)")
    ax2.set_ylabel("Aggregate Output Throughput (K tok/s)")
    ax2.set_title("Throughput vs. TTFT p50 (Queueing & Prefill Delay)")
    ax2.set_xlim(0, 26.5)
    ax2.set_ylim(0, 98)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.3)

    fig.suptitle("Qwen4-35B-A3B on TPU v7x-16: Paired TPOT & TTFT Trade-Offs (1K/960 Cold)", fontsize=12.8, fontweight="bold", y=0.99)
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT_DIR / "02_v7x16_tpot_vs_throughput_pareto.png")
    plt.close(fig)

    # ── Chart 3: Per-Chip Optimization Progression (vLLM + SGLang) ──────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.7), dpi=180)

    v_steps = [
        ("TP=8 BF16\nBaseline\n(4 ch)", "tp8-bf16-baseline-cold", 4, "isl32k_osl256_c8"),
        ("TP=8 BF16\nPallas QSA†\n(4 ch)", "tp8-ep8-bf16-pallas-qsa", 4, "isl32k_osl256_c8"),
        ("TP=4 FP8\nPallas QSA†\n(2 ch)", "tp4-ep4-fp8-pallas-qsa", 2, "isl32k_osl256_c8"),
        ("TP=2 BF16\nPallas QSA\n(1 ch)", "tp2-ep2-bf16-pallas-qsa", 1, "isl32k_osl256_c8"),
        ("TP=2 BF16\nZero-Copy\n(1 ch)", "tp2-ep2-bf16-zerocopy-pallas-qsa", 1, "isl32k_osl256_c8"),
        ("TP=2 FP8\nPLE+RPA\n(1 ch)", "tp2-ep2-fp8-pallas-ple-rpa-opt", 1, "isl32k_osl256_c8"),
    ]
    v_labels, v_vals = [], []
    for lbl, dname, ch, stem in v_steps:
        c = load_cases(V7 / "vllm-torchtpu" / dname)
        v_labels.append(lbl)
        v_vals.append(c[stem]["output_tok_s"] / ch)
    bars1 = ax1.bar(range(len(v_labels)), v_vals, color=[C_V5P, C_VLLM_TP8, C_VLLM_BF16, "#8ab4f8", C_VLLM_FP8, "#0b57d0"], width=0.60)
    ax1.set_xticks(range(len(v_labels)))
    ax1.set_xticklabels(v_labels, fontsize=8.3)
    ax1.set_ylabel("32K/256 Cold Output Throughput (tok/s/chip)")
    ax1.set_title("vLLM-TorchTPU: 1-Chip 32K Optimization (11.4×/ch; 16-ch fleet 11.3×)")
    ax1.set_ylim(0, 92)
    for b, val in zip(bars1, v_vals):
        ax1.text(b.get_x() + b.get_width() / 2, val + 1.8, f"{val:.1f}", ha="center", va="bottom", fontsize=9.0, fontweight="bold")
    ax1.text(0.02, 0.94, "† 1.7%–3.1% seed-reuse PC hit on TP=8/4; 0.0% on all TP=2 & 16-ch fleets",
             transform=ax1.transAxes, fontsize=7.6, color="#555555", va="top")

    s_steps = [
        ("Cold Base\nNo Radix\n(1 ch, c=128)", load_cases(V7 / "sglang-torchtpu/tp2-bf16-baseline-cold")["isl1k_osl960_c128"]["output_tok_s"]),
        ("Radix Base\n(-40.6% cap)\n(1 ch, c=128)", load_cases(V7 / "sglang-torchtpu/tp2-bf16-radix")["isl1k_osl960_c128"]["output_tok_s"]),
        ("Padded\nSampling\n(1 ch, c=128)", load_cases(V7 / "sglang-torchtpu/tp2-ep2-bf16-radix-padded")["isl1k_osl960_c128"]["output_tok_s"]),
        ("PLE+HC\nbs=128\n(1 ch, c=128)", load_cases(V7 / "sglang-torchtpu/tp2-ep2-bf16-xprof-opt-bs128")["isl1k_osl960_c128"]["output_tok_s"]),
        ("PLE+HC\nbs=256\n(1 ch, c=256)", load_cases(V7 / "sglang-torchtpu/tp2-ep2-bf16-xprof-opt-bs256")["isl1k_osl960_c256"]["output_tok_s"]),
        ("16-Ch DP4\nBarrier\n(c=2048)", agg(s_dp4, "isl1k_osl960_c2048")["out"] / 16.0),
        ("16-Ch Indep\nBF16 Opt\n(c=4096)", agg(s_indep, "isl1k_osl960_c4096")["out"] / 16.0),
    ]
    s_labels = [x[0] for x in s_steps]
    s_vals = [x[1] for x in s_steps]
    bars2 = ax2.bar(range(len(s_labels)), s_vals, color=["#5f6368", C_V5P, "#f6c96c", C_SG_DP4, "#f09300", "#d96500", C_SG_INDEP], width=0.60)
    ax2.set_xticks(range(len(s_labels)))
    ax2.set_xticklabels(s_labels, fontsize=7.9)
    ax2.set_ylabel("1K/960 BF16 Output Throughput (tok/s/chip)")
    ax2.set_title("SGLang-TorchTPU: Cold Base, Radix Trade-Off & DP4→Indep Unlock")
    ax2.set_ylim(0, 6200)
    for b, val in zip(bars2, s_vals):
        ax2.text(b.get_x() + b.get_width() / 2, val + 110, f"{val:,.0f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    plt.tight_layout()
    fig.savefig(OUT_DIR / "03_v7x16_optimization_progression.png")
    plt.close(fig)

    # ── Chart 4: Long-Context TTFT + v5p-16 vs v7x-16 Cross-Gen ─────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.7), dpi=180)

    c_base = load_cases(V7 / "vllm-torchtpu/tp8-bf16-baseline-cold")
    c_tp8opt = load_cases(V7 / "vllm-torchtpu/tp8-ep8-bf16-pallas-qsa")
    c_tp2opt = load_cases(V7 / "vllm-torchtpu/tp2-ep2-fp8-pallas-ple-rpa-opt")
    ctxs = ["32K", "64K", "128K"]
    stems = ["isl32k_osl256_c1", "isl64k_osl256_c1", "isl128k_osl256_c1"]
    x = np.arange(len(ctxs))
    w = 0.25
    b_base = [c_base[s]["ttft_ms"]["p50"] / 1000.0 for s in stems]
    b_tp2 = [c_tp2opt[s]["ttft_ms"]["p50"] / 1000.0 for s in stems]
    b_tp8 = [c_tp8opt[s]["ttft_ms"]["p50"] / 1000.0 for s in stems]
    r1 = ax1.bar(x - w, b_base, w, label="TP=8 BF16 Baseline (4 ch)", color=C_V5P)
    r2 = ax1.bar(x, b_tp2, w, label="TP=2 MoE-FP8 PLE+RPA Opt (1 ch)", color=C_VLLM_FP8)
    r3 = ax1.bar(x + w, b_tp8, w, label="TP=8 BF16 Pallas QSA† (4 ch)", color=C_VLLM_TP8)
    for bars in (r1, r2, r3):
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 0.8, f"{h:.1f}s", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(ctxs)
    ax1.set_xlabel("Cold Prompt Context Length (c=1, OSL=256)")
    ax1.set_ylabel("Median Time to First Token — TTFT p50 (seconds, lower is better)")
    ax1.set_title("vLLM-TorchTPU: 32K–128K Cold TTFT on TPU v7x")
    ax1.set_ylim(0, 50)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.6)
    ax1.text(0.02, 0.72, "† 3.1% seed-reuse PC hit on 32K (0.0% on TP=2 & 16-ch fleets)",
             transform=ax1.transAxes, fontsize=7.6, color="#555555", va="top")

    # Panel 2: Cross-Gen 16-Chip Peak Throughput (v5p-16 vs v7x-16)
    v5_vllm_1k = json.loads((V5 / "vllm-torchtpu/iter6c_pallas_qsa_mixed_ple/4xtp4/isl1k_osl960_c256.json").read_text())["output_tok_s"] / 1000.0
    v5_sg_1k = json.loads((V5 / "sglang-torchtpu/iter6_pallas_hc/4xtp4/isl1k_osl960_c512.json").read_text())["output_tok_s"] / 1000.0
    v7_vllm_bf16 = agg(v_bf16, "isl1k_osl960_c4096")["out"] / 1000.0
    v7_vllm_fp8 = agg(v_fp8, "isl1k_osl960_c4096")["out"] / 1000.0
    v7_sg_bf16 = agg(s_indep, "isl1k_osl960_c4096")["out"] / 1000.0

    cats = [
        "v5p-16\nvLLM 4×TP=4\nBF16",
        "v5p-16\nSGLang 4×TP=4\nBF16",
        "v7x-16\nvLLM 16×TP=2\nBF16 (Pre-PLE)",
        "v7x-16\nSGLang 16×TP=2\nIndep BF16",
        "v7x-16\nvLLM 16×TP=2\nMoE-FP8+PLE",
    ]
    vals = [v5_vllm_1k, v5_sg_1k, v7_vllm_bf16, v7_sg_bf16, v7_vllm_fp8]
    cols = [C_V5P, "#9aa7b4", C_VLLM_BF16, C_SG_INDEP, C_VLLM_FP8]
    bars = ax2.bar(range(len(cats)), vals, color=cols, width=0.58)
    ax2.set_xticks(range(len(cats)))
    ax2.set_xticklabels(cats, fontsize=8.1)
    ax2.set_ylabel("16-Chip Peak Output Throughput (K tok/s, 1K/960)")
    ax2.set_title("16 Physical Chips: Cloud TPU v5p-16 vs. TPU v7x-16")
    ax2.set_ylim(0, 104)
    for b, val in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, val + 1.8, f"{val:.1f}K\n({val*1000/16:,.0f}/ch)", ha="center", va="bottom", fontsize=8.4, fontweight="bold")

    plt.tight_layout()
    fig.savefig(OUT_DIR / "04_v7x16_long_context_and_v5p_vs_v7x.png")
    plt.close(fig)
    print("Generated 4 charts in", OUT_DIR)


if __name__ == "__main__":
    main()
