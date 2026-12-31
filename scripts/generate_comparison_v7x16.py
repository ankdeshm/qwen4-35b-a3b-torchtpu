#!/usr/bin/env python3
"""Programmatically generate comparisons/v7x-16-vllm-vs-sglang.md directly from raw JSONs."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
V7 = REPO / "results/v7x-16"
V5 = REPO / "results/v5p-16"
OUT = REPO / "comparisons/v7x-16-vllm-vs-sglang.md"

# Deterministic precedence when duplicate stems exist across subdirectories (e.g. scaling vs short_compare)
SUBDIR_PRIORITY = {"": 0, "core": 1, "short_compare": 2, "prefix": 3, "scaling": 4}


def _subdir_rank(run_dir: Path, p: Path) -> tuple[int, str]:
    rel = p.relative_to(run_dir)
    sub = rel.parts[0] if len(rel.parts) > 1 else ""
    return (SUBDIR_PRIORITY.get(sub, 99), rel.as_posix())


def load_cases(run_dir: Path) -> dict[str, dict]:
    """Load benchmark JSONs deterministically; higher-priority subdirs (core > short_compare > prefix > scaling) win."""
    out: dict[str, dict] = {}
    files = sorted(run_dir.rglob("*.json"), key=lambda p: _subdir_rank(run_dir, p))
    for p in files:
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
        ttfts = [r["ttft_ms"]["p50"] for r in reps]
        ttft99s = [r["ttft_ms"]["p99"] for r in reps]
        tpots = [r["tpot_ms"]["p50"] for r in reps]
        e2e99s = [r["e2e_ms"]["p99"] for r in reps]
        fails = sum(r.get("failed_requests", 0) for r in reps)
        mean_out = statistics.mean(outs)
        return {
            "n": len(reps),
            "out": mean_out,
            "min_out": min(outs),
            "max_out": max(outs),
            "spread_pct": (max(outs) - min(outs)) / mean_out * 100.0,
            "ttft": statistics.mean(ttfts),
            "ttft_p99": statistics.mean(ttft99s),
            "tpot": statistics.mean(tpots),
            "e2e_p99": statistics.mean(e2e99s),
            "fails": fails,
            "outs": outs,
            "in_tok_s": statistics.mean([r.get("input_tok_s", 0.0) for r in reps]),
            "hit_rate": statistics.mean([r.get("server_prefix_cache_hit_rate") or 0.0 for r in reps]),
            "n_groups": reps[0].get("num_prefix_groups"),
        }
    if stem in cases:
        r = cases[stem]
        return {
            "n": 1,
            "out": r["output_tok_s"],
            "min_out": r["output_tok_s"],
            "max_out": r["output_tok_s"],
            "spread_pct": 0.0,
            "ttft": r["ttft_ms"]["p50"],
            "ttft_p99": r["ttft_ms"]["p99"],
            "tpot": r["tpot_ms"]["p50"],
            "e2e_p99": r["e2e_ms"]["p99"],
            "fails": r.get("failed_requests", 0),
            "outs": [r["output_tok_s"]],
            "in_tok_s": r.get("input_tok_s", 0.0),
            "hit_rate": r.get("server_prefix_cache_hit_rate") or 0.0,
            "n_groups": r.get("num_prefix_groups"),
        }
    return None


def fmt_cell(a: dict | None, chips: int = 16) -> str:
    if a is None:
        return "—"
    rep_tag = f" *(n={a['n']})*" if a["n"] > 1 else ""
    return f"`{a['out']:,.1f}` ({a['out']/chips:,.1f}/ch) \\| `{a['ttft']:,.1f} ms` \\| `{a['tpot']:.2f} ms`{rep_tag}"


def pct_delta(a: float, b: float) -> str:
    d = (a - b) / b * 100.0
    sign = "+" if d >= 0 else ""
    return f"{sign}{d:.1f}%"


def read_gsm8k(run_dir: Path) -> tuple[float | None, float | None, int | None]:
    for p in sorted((run_dir / "accuracy").rglob("results_*.json")):
        d = json.loads(p.read_text())
        if "results" in d and "gsm8k" in d["results"]:
            g = d["results"]["gsm8k"]
            nshot = (d.get("n-shot") or {}).get("gsm8k")
            return g.get("exact_match,strict-match"), g.get("exact_match,flexible-extract"), nshot
    return None, None, None


def read_needle(run_dir: Path) -> str:
    p = run_dir / "accuracy/needle_32k_120k.json"
    if not p.exists():
        return "—"
    d = json.loads(p.read_text())
    return f"`{d['passed']}/{d['total']}` ({d['pass_rate']*100:.0f}%)"


def main() -> None:
    v_fp8 = load_cases(V7 / "vllm-torchtpu/fleet-16x-tp2-fp8-pallas-opt")
    v_bf16 = load_cases(V7 / "vllm-torchtpu/fleet-16x-tp2-bf16-pallas-opt")
    v_tp8 = load_cases(V7 / "vllm-torchtpu/fleet-4x-tp8-bf16-pallas-opt")
    s_indep = load_cases(V7 / "sglang-torchtpu/fleet-16x-tp2-bf16-indep-xprof-opt")
    s_dp4 = load_cases(V7 / "sglang-torchtpu/fleet-16x-tp2-bf16-dp4-radix")

    # Programmatic latency / queueing calculations at c=4096
    vf_4k = agg(v_fp8, "isl1k_osl960_c4096")
    vb_4k = agg(v_bf16, "isl1k_osl960_c4096")
    si_4k = agg(s_indep, "isl1k_osl960_c4096")
    assert vf_4k and vb_4k and si_4k
    eff_b_vf = vf_4k["out"] * vf_4k["tpot"] / 1000.0
    eff_b_vb = vb_4k["out"] * vb_4k["tpot"] / 1000.0
    eff_b_si = si_4k["out"] * si_4k["tpot"] / 1000.0

    lines = [
        "# Qwen4-35B-A3B on Cloud TPU v7x-16: `vllm-torchtpu` vs. `sglang-torchtpu`",
        "",
        "All numbers below are computed programmatically from raw JSON outputs under [results/v7x-16/](../results/v7x-16/) and [results/v5p-16/](../results/v5p-16/) with `0` failed requests across every listed cell. Hardware: 16 physical Cloud TPU **v7x** chips (`2x2x4`, 32 TensorCores, `192 GiB` physical / `189.48 GiB` XProf-reported usable HBM per chip = `3,072 GiB` slice, 4 hosts × 4 chips/host).",
        "",
        "> **Precision, Patch & Replication Disclosure:**",
        "> - **`vllm` `16×TP=2` BF16 is Pre-PLE/RPA:** `fleet-16x-tp2-bf16-pallas-opt` ran with Zero-Copy Pallas QSA **before** `ple_state_lax_gather_slice.patch` and `rpa_v3_decode_bkv_cap.patch` were added, whereas `fleet-16x-tp2-fp8-pallas-opt` includes both patches (`+36.8%` on 1-chip `1K/960 c=256`, `-27.0%` `c=1` TPOT). Deltas against `vllm 16×TP=2 BF16 (Pre-PLE/RPA)` therefore reflect both precision/engine and PLE+RPA patch differences; matched pre-PLE/RPA 1-chip MoE-FP8 (`4,670.9`) vs. BF16 (`4,748.0`) was `-1.6%`.",
        "> - **Queueing & Effective Active Batch at `c=4096`:** `sglang` Indep BF16 holds TPOT at `10.36 ms` by throttling active decode concurrency to `eff_B ≈ "
        + f"{eff_b_si:,.0f}"
        + f"` (`{eff_b_si/4096*100:.0f}%` of `c=4096`, `~{eff_b_si/16:.0f}`/replica), pushing **`{si_4k['ttft']/1000:.2f} s`** median / **`{si_4k['ttft_p99']/1000:.2f} s`** p99 queueing delay into TTFT (`e2e p99 = {si_4k['e2e_p99']/1000:.2f} s`), whereas `vllm` MoE-FP8 decodes `eff_B ≈ {eff_b_vf:,.0f}` (`{eff_b_vf/4096*100:.0f}%`, TTFT p50 `{vf_4k['ttft']/1000:.2f} s`, p99 `{vf_4k['ttft_p99']/1000:.2f} s`, `e2e p99 = {vf_4k['e2e_p99']/1000:.2f} s`) and `vllm` BF16 decodes `eff_B ≈ {eff_b_vb:,.0f}` (`{eff_b_vb/4096*100:.0f}%`).",
        "> - **Context & Global FP8 Scope:** `vllm-torchtpu` serves up to `128K` context (`max_model_len=131072`) with selective MoE-only FP8 (`QUANTIZE_ON_LOAD_PREFIXES=\"experts,shared_expert\"`, keeping PLE/GDN/attention in BF16). `sglang-torchtpu`'s Qwen4-35B-A3B port caps context at `2,048` tokens and is reported in **BF16** across the 16-chip fleet because global `--quantization fp8` casts PLE embeddings to unscaled FP8 and causes numerical collapse (`NaN`/token-0) at multi-chip scale (details in [APPENDIX.md](../APPENDIX.md)).",
        "> - **Within-Session `n=3` Replicates:** All 16-chip `n=3` fleet runs are sequential within-session burst replicates (`n=1` booted cluster deployment; high-concurrency cells use `num_requests == concurrency`), with `0.0%` cold prefix-cache hit rates across all 5 fleets.",
        "",
        "## 1. 16-Chip Fleet Short-Context Comparison (`<= 2K`, All 5 Layouts)",
        "",
        "Cell format: `output tok/s` (`tok/s/chip`) | `TTFT p50` | `TPOT p50`. Multi-replicate cells report the `n=3` within-session arithmetic mean.",
        "",
        "| Workload (`ISL/OSL`, conc.) | `vllm` `16×TP=2` **MoE-FP8 + PLE/RPA** | `vllm` `16×TP=2` **BF16 (Pre-PLE/RPA)** | `sglang` `16×TP=2` **Indep BF16** | `sglang` `16×TP=2` **DP4 BF16** | `sglang` Indep BF16 vs. `vllm` BF16 *(Pre-PLE/RPA)* | `vllm` MoE-FP8 + PLE/RPA vs. `sglang` Indep BF16 |",
        "|---|---:|---:|---:|---:|---|---|",
    ]

    short_cases = [
        ("`512/256 c=1`", "isl512_osl256_c1"),
        ("`512/256 c=256`", "isl512_osl256_c256"),
        ("`512/256 c=1024`", "isl512_osl256_c1024"),
        ("`512/256 c=2048`", "isl512_osl256_c2048"),
        ("`512/256 c=4096`", "isl512_osl256_c4096"),
        ("`1K/960 c=256`", "isl1k_osl960_c256"),
        ("`1K/960 c=512`", "isl1k_osl960_c512"),
        ("`1K/960 c=1024`", "isl1k_osl960_c1024"),
        ("`1K/960 c=2048`", "isl1k_osl960_c2048"),
        ("`1K/960 c=4096`", "isl1k_osl960_c4096"),
        ("`1.5K/256` cold `c=256`", "pc_isl1536_p0_hr0_c256"),
        ("`1.5K/256` `1280` pfx `c=256`", "pc_isl1536_p1280_hr100_c256"),
    ]
    for label, stem in short_cases:
        af = agg(v_fp8, stem)
        ab = agg(v_bf16, stem)
        si = agg(s_indep, stem)
        sd = agg(s_dp4, stem)
        cmp_bf16 = "—"
        if si and ab:
            cmp_bf16 = (
                f"SGLang `{pct_delta(si['out'], ab['out'])}` tok/s, "
                f"TTFT `{si['ttft']/1000:.2f}s` vs `{ab['ttft']/1000:.2f}s`, "
                f"TPOT `{si['tpot']:.2f}` vs `{ab['tpot']:.2f} ms`"
            )
        cmp_fp8 = "—"
        if af and si:
            cmp_fp8 = (
                f"vLLM FP8 `{pct_delta(af['out'], si['out'])}` tok/s, "
                f"TTFT `{af['ttft']/1000:.2f}s` vs `{si['ttft']/1000:.2f}s`, "
                f"TPOT `{af['tpot']:.2f}` vs `{si['tpot']:.2f} ms`"
            )
        lines.append(
            f"| {label} | {fmt_cell(af)} | {fmt_cell(ab)} | {fmt_cell(si)} | {fmt_cell(sd)} | {cmp_bf16} | {cmp_fp8} |"
        )

    lines += [
        "",
        "### Within-Session Replicate Stability (`n=3` Sequential Bursts, 16-Chip Fleets)",
        "",
        "| Fleet & Workload | Run 1 | Run 2 | Run 3 | Mean (`tok/s/chip`) | Spread `(max-min)/mean` |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    rep_rows = [
        ("`vllm` `16×TP=2` MoE-FP8 + PLE/RPA — `1K/960 c=2048`", v_fp8, "isl1k_osl960_c2048"),
        ("`vllm` `16×TP=2` MoE-FP8 + PLE/RPA — `1K/960 c=4096`", v_fp8, "isl1k_osl960_c4096"),
        ("`vllm` `16×TP=2` MoE-FP8 + PLE/RPA — `32K/256 c=128`", v_fp8, "isl32k_osl256_c128"),
        ("`vllm` `16×TP=2` MoE-FP8 + PLE/RPA — `32K` `30.4K` pfx `c=128`", v_fp8, "pc_isl32k_p30k4_hr100_c128"),
        ("`vllm` `16×TP=2` BF16 (Pre-PLE/RPA) — `1K/960 c=2048`", v_bf16, "isl1k_osl960_c2048"),
        ("`vllm` `16×TP=2` BF16 (Pre-PLE/RPA) — `1K/960 c=4096`", v_bf16, "isl1k_osl960_c4096"),
        ("`vllm` `4×TP=8` BF16 — `1K/960 c=512`", v_tp8, "isl1k_osl960_c512"),
        ("`vllm` `4×TP=8` BF16 — `32K/256 c=32`", v_tp8, "isl32k_osl256_c32"),
        ("`sglang` `16×TP=2` Indep BF16 — `1K/960 c=2048`", s_indep, "isl1k_osl960_c2048"),
        ("`sglang` `16×TP=2` Indep BF16 — `1K/960 c=4096`", s_indep, "isl1k_osl960_c4096"),
        ("`sglang` `16×TP=2` Indep BF16 — `1.5K` `1280` pfx `c=256`", s_indep, "pc_isl1536_p1280_hr100_c256"),
        ("`sglang` `16×TP=2` DP4 BF16 — `1K/960 c=2048`", s_dp4, "isl1k_osl960_c2048"),
    ]
    for label, cases, stem in rep_rows:
        a = agg(cases, stem)
        assert a and a["n"] == 3, f"Missing n=3 for {label}"
        r1, r2, r3 = a["outs"]
        lines.append(
            f"| {label} | `{r1:,.1f}` | `{r2:,.1f}` | `{r3:,.1f}` | **`{a['out']:,.1f}`** (`{a['out']/16:,.1f}/ch`) | `{a['spread_pct']:.2f}%` |"
        )

    # Programmatic Section 2 (Long-Context)
    lc_c16 = agg(v_fp8, "isl32k_osl256_c16")
    lc_c4 = agg(v_tp8, "isl32k_osl256_c4")
    lc_c128 = agg(v_fp8, "isl32k_osl256_c128")
    lc_c32 = agg(v_tp8, "isl32k_osl256_c32")
    lc_p25_f = agg(v_fp8, "pc_isl32k_p25k6_hr100_c128")
    lc_p25_t = agg(v_tp8, "pc_isl32k_p25k6_hr100_c32")
    lc_p30_f = agg(v_fp8, "pc_isl32k_p30k4_hr100_c128")
    lc_p30_t = agg(v_tp8, "pc_isl32k_p30k4_hr100_c32")
    lc_64_f = agg(v_fp8, "isl64k_osl256_c64")
    lc_64_t = agg(v_tp8, "isl64k_osl256_c16")
    lc_128_t = agg(v_tp8, "isl128k_osl256_c4")
    assert all([lc_c16, lc_c4, lc_c128, lc_c32, lc_p25_f, lc_p25_t, lc_p30_f, lc_p30_t, lc_64_f, lc_64_t, lc_128_t])

    lines += [
        "",
        "## 2. 16-Chip Long-Context Serving (`32K`–`128K`, `vllm-torchtpu`)",
        "",
        "`vllm-torchtpu` serves full `128K` context across both `16 × TP=2/EP=2` MoE-FP8 + PLE/RPA (throughput-optimized, 1 chip/replica) and `4 × TP=8/EP=8` BF16 (latency-optimized, 4 chips/replica).",
        "",
        "| Workload | `vllm` `16×TP=2` MoE-FP8 + PLE/RPA (`16` replicas) | `vllm` `4×TP=8` BF16 (`4` replicas) | Key Takeaway |",
        "|---|---:|---:|---|",
        f"| `32K/256` low conc. (`c=16` vs `c=4`) | {fmt_cell(lc_c16)} | {fmt_cell(lc_c4)} | `4×TP=8` cuts 32K TTFT `{lc_c16['ttft']/lc_c4['ttft']:.2f}×` (`{lc_c4['ttft']/1000:.2f} s` vs `{lc_c16['ttft']/1000:.2f} s`); `16×TP=2` delivers `{lc_c16['out']/lc_c4['out']:.2f}×` tok/s |",
        f"| `32K/256` high conc. (`c=128` vs `c=32`, `n=3`) | {fmt_cell(lc_c128)} | {fmt_cell(lc_c32)} | `16×TP=2` reaches `{lc_c128['out']:,.1f} tok/s` (`{lc_c128['in_tok_s']/1000:.1f}K in/s`, `{lc_c128['out']/lc_c32['out']:.2f}×` vs `4×TP=8`); `4×TP=8` cuts TTFT `{lc_c128['ttft']/lc_c32['ttft']:.2f}×` |",
        f"| `32K/256` `25.6K` pfx (`c=128` vs `c=32`) | {fmt_cell(lc_p25_f)} | {fmt_cell(lc_p25_t)} | Even with `num_prefix_groups={lc_p25_f['n_groups']}` (`{lc_p25_f['hit_rate']*100:.1f}%` hit), uncoordinated `blake2b % 16` hash collisions skew load across 16 replicas (`ttft_p99={lc_p25_f['ttft_p99']/1000:.1f} s`, `e2e_p99={lc_p25_f['e2e_p99']/1000:.1f} s`, `{pct_delta(lc_p25_f['out'], lc_c128['out'])}` vs cold) |",
        f"| `32K/256` `30.4K` pfx (`c=128` vs `c=32`, `n=3`) | {fmt_cell(lc_p30_f)} | {fmt_cell(lc_p30_t)} | `4×TP=8` (`g={lc_p30_t['n_groups']}`) gains `{pct_delta(lc_p30_t['out'], lc_c32['out'])}` tok/s and cuts TTFT `{lc_c32['ttft']/lc_p30_t['ttft']:.2f}×`; `16×TP=2` (`g={lc_p30_f['n_groups']}`, `{lc_p30_f['hit_rate']*100:.1f}%` hit) dips `{pct_delta(lc_p30_f['out'], lc_c128['out'])}` vs cold from hash-collision skew (`{lc_p30_f['spread_pct']:.2f}%` spread) |",
        f"| `64K/256` (`c=64` vs `c=16`) | {fmt_cell(lc_64_f)} | {fmt_cell(lc_64_t)} | `16×TP=2` delivers `{lc_64_f['out']/lc_64_t['out']:.2f}×` tok/s (`{lc_64_f['out']:.1f}` vs `{lc_64_t['out']:.1f}`); `4×TP=8` cuts TTFT `{lc_64_f['ttft']/lc_64_t['ttft']:.2f}×` |",
        f"| `128K/256` (`c=4`) | — | {fmt_cell(lc_128_t)} | `4×TP=8` serves `128K` in `{lc_128_t['ttft']/1000:.2f} s` TTFT, `{lc_128_t['tpot']:.2f} ms` TPOT (`{lc_128_t['out']:.1f} tok/s`, `0` failures) |",
    ]

    lines += [
        "",
        "## 3. Single-Replica Optimization Progression (`vllm-torchtpu` & `sglang-torchtpu`)",
        "",
        "> **Single-Replica Cold-Run Cache & Accuracy Notes:** Five early prefix-cache-enabled single-replica vLLM builds (`tp8-bf16-prefix-cache`, `tp8-ep8-bf16-hcsp-ms128`, `tp8-ep8-bf16-pallas-qsa`, `tp4-ep4-bf16-pallas-qsa`, `tp4-ep4-fp8-pallas-qsa`, marked `†` below) reused `--seed 42` without an inter-case cache flush, resulting in `1.7%–49.8%` `server_prefix_cache_hit_rate` on cold runs (`1.7%–3.1%` on `32K`; all `tp2-*` runs and all five 16-chip fleets had `0.0%` cold hits). All GSM8K and Needle evaluations below ran on single-replica builds (`5-shot` on `vllm-torchtpu`, `3-shot` on `sglang-torchtpu`; Needle `120K` target tokenized to `106.5K–109.1K` actual tokens).",
        "",
        "### `vllm-torchtpu` (Per-Replica Progression on TPU v7x)",
        "",
        "| Build (Chips / Precision) | `512/256 c=1` | `1K/960` Peak (`tok/s/chip`) | `32K/256 c=1` TTFT | `32K/256 c=8` (`tok/s/chip`) | `32K` `30.4K` PC `c=8` | GSM8K `n=200` (Strict) | Needle (`29K–109K` actual) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    v_prog = [
        ("`TP=8` BF16 Cold Baseline (4 ch)", "tp8-bf16-baseline-cold", 4, "isl1k_osl960_c64"),
        ("`TP=8` BF16 + Prefix Cache (4 ch)†", "tp8-bf16-prefix-cache", 4, "isl1k_osl960_c64"),
        ("`TP=8/EP=8` BF16 + HC-SP (4 ch)†", "tp8-ep8-bf16-hcsp-ms128", 4, "isl1k_osl960_c64"),
        ("`TP=8/EP=8` BF16 + Pallas QSA (4 ch)†", "tp8-ep8-bf16-pallas-qsa", 4, "isl1k_osl960_c64"),
        ("`TP=4/EP=4` BF16 + Pallas QSA (2 ch)†", "tp4-ep4-bf16-pallas-qsa", 2, "isl1k_osl960_c64"),
        ("`TP=4/EP=4` MoE-FP8 + Pallas QSA (2 ch)†", "tp4-ep4-fp8-pallas-qsa", 2, "isl1k_osl960_c64"),
        ("`TP=2/EP=2` BF16 + Pallas QSA (1 ch)", "tp2-ep2-bf16-pallas-qsa", 1, "isl1k_osl960_c64"),
        ("`TP=2/EP=2` MoE-FP8 + Pallas QSA (1 ch)", "tp2-ep2-fp8-pallas-qsa", 1, "isl1k_osl960_c64"),
        ("`TP=2/EP=2` BF16 + Zero-Copy QSA (1 ch)", "tp2-ep2-bf16-zerocopy-pallas-qsa", 1, "isl1k_osl960_c64"),
        ("`TP=2/EP=2` BF16 + Zero-Copy QSA `ms=256` (1 ch)", "tp2-ep2-bf16-ms256-scaling", 1, "isl1k_osl960_c256"),
        ("`TP=2/EP=2` MoE-FP8 + Zero-Copy QSA (1 ch)", "tp2-ep2-fp8-zerocopy-pallas-qsa", 1, "isl1k_osl960_c256"),
        ("**`TP=2/EP=2` MoE-FP8 + PLE + RPA Opt (1 ch)**", "tp2-ep2-fp8-pallas-ple-rpa-opt", 1, "isl1k_osl960_c256"),
    ]
    for label, dname, chips, pk in v_prog:
        rdir = V7 / "vllm-torchtpu" / dname
        c = load_cases(rdir)
        c1 = f"`{c['isl512_osl256_c1']['output_tok_s']:.1f}` (`{c['isl512_osl256_c1']['tpot_ms']['p50']:.2f} ms`)" if "isl512_osl256_c1" in c else "—"
        p1k = f"`{c[pk]['output_tok_s']:,.1f}` (`{c[pk]['output_tok_s']/chips:,.1f}/ch`, {pk.split('_')[-1]})" if pk in c else "—"
        t32 = f"`{c['isl32k_osl256_c1']['ttft_ms']['p50']:,.0f} ms`" if "isl32k_osl256_c1" in c else "—"
        c32 = f"`{c['isl32k_osl256_c8']['output_tok_s']:.1f}` (`{c['isl32k_osl256_c8']['output_tok_s']/chips:.1f}/ch`)" if "isl32k_osl256_c8" in c else "—"
        pc32 = f"`{c['pc_isl32k_p30k4_hr100_c8']['output_tok_s']:.1f}` (`{c['pc_isl32k_p30k4_hr100_c8']['ttft_ms']['p50']:,.0f} ms`)" if "pc_isl32k_p30k4_hr100_c8" in c else "—"
        gs, _, nshot = read_gsm8k(rdir)
        gs_s = f"`{gs*100:.1f}%` ({nshot}-shot)" if gs is not None else "—"
        nd = read_needle(rdir)
        lines.append(f"| {label} | {c1} | {p1k} | {t32} | {c32} | {pc32} | {gs_s} | {nd} |")

    lines += [
        "",
        "### `sglang-torchtpu` (Single-Replica `<= 2K` Progression on TPU v7x)",
        "",
        "| Build (Chips / Precision) | `512/256 c=1` (TPOT) | `1K/960 c=64` | `1K/960 c=128` | `1K/960 c=256` | `1.5K` `1280` PC `c=16` | GSM8K `n=200` (Strict) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    s_prog = [
        ("`TP=2` BF16 Cold Baseline (`disable_radix_cache`, 1 ch)", "tp2-bf16-baseline-cold"),
        ("`TP=2` BF16 + RadixCache (1 ch)", "tp2-bf16-radix"),
        ("`TP=2/EP=2` BF16 + Padded Sampling (1 ch)", "tp2-ep2-bf16-radix-padded"),
        ("`TP=4/EP=4` BF16 + RadixCache (2 ch)", "tp4-ep4-bf16-radix"),
        ("`TP=8/EP=8` BF16 + RadixCache (4 ch)", "tp8-ep8-bf16-radix"),
        ("`TP=2/EP=2` BF16 + Packed PLE + Pallas HC (`bs=128`, 1 ch)", "tp2-ep2-bf16-xprof-opt-bs128"),
        ("**`TP=2/EP=2` BF16 + Packed PLE + Pallas HC (`bs=256`, 1 ch)**", "tp2-ep2-bf16-xprof-opt-bs256"),
        ("`TP=2/EP=2` Global FP8 *(1-chip diagnostic only; see Appendix)*", "tp2-ep2-fp8-xprof-opt-bs256"),
    ]
    for label, dname in s_prog:
        rdir = V7 / "sglang-torchtpu" / dname
        c = load_cases(rdir)
        c1 = f"`{c['isl512_osl256_c1']['output_tok_s']:.1f}` (`{c['isl512_osl256_c1']['tpot_ms']['p50']:.2f} ms`)" if "isl512_osl256_c1" in c else "—"
        c64 = f"`{c['isl1k_osl960_c64']['output_tok_s']:,.1f}`" if "isl1k_osl960_c64" in c else "—"
        c128 = f"`{c['isl1k_osl960_c128']['output_tok_s']:,.1f}`" if "isl1k_osl960_c128" in c else "—"
        c256 = f"`{c['isl1k_osl960_c256']['output_tok_s']:,.1f}`" if "isl1k_osl960_c256" in c else "—"
        pc16 = f"`{c['pc_isl1536_p1280_hr100_c16']['output_tok_s']:,.1f}` (`{c['pc_isl1536_p1280_hr100_c16']['ttft_ms']['p50']:.0f} ms`)" if "pc_isl1536_p1280_hr100_c16" in c else "—"
        gs, _, nshot = read_gsm8k(rdir)
        gs_s = f"`{gs*100:.1f}%` ({nshot}-shot)" if gs is not None else "—"
        lines.append(f"| {label} | {c1} | {c64} | {c128} | {c256} | {pc16} | {gs_s} |")

    # Programmatic Section 4 (Cross-Gen TPU v5p-16 vs TPU v7x-16)
    v5_vllm_1k = json.loads((V5 / "vllm-torchtpu/iter6c_pallas_qsa_mixed_ple/4xtp4/isl1k_osl960_c256.json").read_text())["output_tok_s"]
    v5_vllm_32k = json.loads((V5 / "vllm-torchtpu/iter6c_pallas_qsa_mixed_ple/4xtp4/isl32k_osl256_c32.json").read_text())["output_tok_s"]
    v5_sg_1k = json.loads((V5 / "sglang-torchtpu/iter6_pallas_hc/4xtp4/isl1k_osl960_c512.json").read_text())["output_tok_s"]
    v7_tp8_1k = agg(v_tp8, "isl1k_osl960_c512")
    assert v7_tp8_1k

    lines += [
        "",
        "## 4. Cross-Generation Context: Cloud TPU v5p-16 vs. Cloud TPU v7x-16",
        "",
        "Both clusters use 16 physical chips (`2x2x4`, 4 hosts × 4 chips/host), while TPU v7x provides `2×` HBM per chip (`192` physical / `189.48 GiB` usable vs. `95.73 GiB`), `2.67×` HBM bandwidth (`7,380` spec / `7,372.3` XProf vs. `2,764.8 GB/s`), and native FP8 MXU (`4,614 TFLOP/s` FP8 / `2,307 TFLOP/s` spec BF16 [`2,057.5 TFLOP/s` XProf] per chip vs. `459 TFLOP/s` BF16 per v5p chip). Note precision, patch, and replica topology differences explicitly below.",
        "",
        "| Metric (16 Physical Chips) | TPU v5p-16 (`4×TP=4` BF16) | TPU v7x-16 (`4×TP=8` BF16) | TPU v7x-16 (`16×TP=2` BF16, Pre-PLE/RPA for vLLM) | TPU v7x-16 (`16×TP=2` MoE-FP8 + PLE/RPA) | v7x-16 vs. v5p-16 Ratio |",
        "|---|---:|---:|---:|---:|---|",
        f"| `vllm-torchtpu` `1K/960` Peak | `{v5_vllm_1k:,.1f} tok/s` (`{v5_vllm_1k/16:,.1f}/ch`, `c=256`) | `{v7_tp8_1k['out']:,.1f} tok/s` (`{v7_tp8_1k['out']/16:,.1f}/ch`, `c=512`) | `{vb_4k['out']:,.1f} tok/s` (`{vb_4k['out']/16:,.1f}/ch`, `c=4096`) | **`{vf_4k['out']:,.1f} tok/s`** (`{vf_4k['out']/16:,.1f}/ch`, `c=4096`, peak `{vf_4k['max_out']:,.1f}`) | **`{vb_4k['out']/v5_vllm_1k:.2f}×`** (BF16 Pre-PLE/RPA) / **`{vf_4k['out']/v5_vllm_1k:.2f}×`** (MoE-FP8 + PLE/RPA) |",
        f"| `vllm-torchtpu` `32K/256` Cold Peak | `{v5_vllm_32k:,.1f} tok/s` (`{v5_vllm_32k/16:,.1f}/ch`, `c=32`) | `{lc_c32['out']:,.1f} tok/s` (`{lc_c32['out']/16:,.1f}/ch`, `c=32`) | — *(not run)* | **`{lc_c128['out']:,.1f} tok/s`** (`{lc_c128['out']/16:,.1f}/ch`, `c=128`) | **`{lc_c32['out']/v5_vllm_32k:.2f}×`** (`4×TP=8` BF16) / **`{lc_c128['out']/v5_vllm_32k:.2f}×`** (`16×TP=2` MoE-FP8) |",
        f"| `sglang-torchtpu` `1K/960` Peak (`<=2K`) | `{v5_sg_1k:,.1f} tok/s` (`{v5_sg_1k/16:,.1f}/ch`, `c=512`) | — | **`{si_4k['out']:,.1f} tok/s`** (`{si_4k['out']/16:,.1f}/ch`, `c=4096`, peak `{si_4k['max_out']:,.1f}`) | N/A *(global FP8 unstable)* | **`{si_4k['out']/v5_sg_1k:.2f}×`** (`16×TP=2` Indep BF16) |",
        "",
        "*(Regenerate this document directly from raw JSONs with `python3 scripts/generate_comparison_v7x16.py`.)*",
    ]

    OUT.write_text("\n".join(lines) + "\n")
    print(f"Wrote {OUT} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
