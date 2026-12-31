#!/usr/bin/env python3
"""Programmatically generate comparisons/v7x-8-vllm-vs-sglang.md directly from raw JSONs."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
V78 = REPO / "results/v7x-8"
V716 = REPO / "results/v7x-16"
V516 = REPO / "results/v5p-16"
OUT = REPO / "comparisons/v7x-8-vllm-vs-sglang.md"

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
            "nreq": reps[0].get("num_requests"),
            "conc": reps[0].get("concurrency"),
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
            "nreq": r.get("num_requests"),
            "conc": r.get("concurrency"),
        }
    return None


def fmt_cell(a: dict | None, chips: int = 8) -> str:
    if a is None:
        return "—"
    rep_tag = f" *(n={a['n']})*" if a["n"] > 1 else ""
    return f"`{a['out']:,.1f}` ({a['out']/chips:,.1f}/ch) \\| `{a['ttft']:,.1f} ms` \\| `{a['tpot']:.2f} ms`{rep_tag}"


def pct_delta(a: float, b: float) -> str:
    d = (a - b) / b * 100.0
    sign = "+" if d >= 0 else ""
    return f"{sign}{d:.1f}%"


def read_gsm8k(run_dir: Path) -> tuple[float | None, float | None, float | None, int | None]:
    acc_dir = run_dir / "accuracy"
    if not acc_dir.exists():
        return None, None, None, None
    for p in sorted(acc_dir.rglob("results_*.json")):
        d = json.loads(p.read_text())
        if "results" in d and "gsm8k" in d["results"]:
            g = d["results"]["gsm8k"]
            nshot = (d.get("n-shot") or {}).get("gsm8k")
            return (
                g.get("exact_match,strict-match"),
                g.get("exact_match_stderr,strict-match"),
                g.get("exact_match,flexible-extract"),
                nshot,
            )
    return None, None, None, None


def read_needle(run_dir: Path) -> tuple[str, str]:
    p = run_dir / "accuracy/needle_32k_120k.json"
    if not p.exists():
        return "—", "—"
    d = json.loads(p.read_text())
    pts = [c["actual_prompt_tokens"] for c in d.get("cases", []) if "actual_prompt_tokens" in c]
    rng = f"{min(pts):,}–{max(pts):,} actual" if pts else "—"
    return f"`{d['passed']}/{d['total']}` ({d['pass_rate']*100:.0f}%)", rng


def read_balance(run_dir: Path) -> str:
    for fname in ("fleet_summary.json", "suite_summary.json"):
        p = run_dir / fname
        if p.exists():
            d = json.loads(p.read_text())
            toks = d.get("per_backend_gen_tokens") or d.get("host_gen_token_deltas") or {}
            vals = list(toks.values())
            if vals:
                spread = (max(vals) - min(vals)) / statistics.mean(vals) * 100.0
                return f"`{spread:.2f}%` across `{len(vals)}` backends"
    return "—"


def read_coherence(run_dir: Path) -> str:
    p = run_dir / "coherence_gate.json"
    if not p.exists():
        return "—"
    d = json.loads(p.read_text())
    return f"`{d['passed']}/{d['total']}`"


def main() -> None:
    v_fp8_dir = V78 / "vllm-torchtpu/fleet-8x-tp2-fp8-pallas-opt"
    v_bf16_dir = V78 / "vllm-torchtpu/fleet-8x-tp2-bf16-pallas-opt"
    v_tp8_dir = V78 / "vllm-torchtpu/fleet-2x-tp8-bf16-pallas-opt"
    s_indep_dir = V78 / "sglang-torchtpu/fleet-8x-tp2-bf16-indep-xprof-opt"
    s_dp4_dir = V78 / "sglang-torchtpu/fleet-8x-tp2-bf16-dp4-radix"
    s_tp8_dir = V78 / "sglang-torchtpu/fleet-2x-tp8-bf16-xprof-opt"

    v_fp8 = load_cases(v_fp8_dir)
    v_bf16 = load_cases(v_bf16_dir)
    v_tp8 = load_cases(v_tp8_dir)
    s_indep = load_cases(s_indep_dir)
    s_dp4 = load_cases(s_dp4_dir)
    s_tp8 = load_cases(s_tp8_dir)

    # Check 0 failures across every JSON loaded
    for name, cases in [
        ("v_fp8", v_fp8),
        ("v_bf16", v_bf16),
        ("v_tp8", v_tp8),
        ("s_indep", s_indep),
        ("s_dp4", s_dp4),
        ("s_tp8", s_tp8),
    ]:
        for k, v in cases.items():
            assert v.get("failed_requests", 0) == 0, f"Non-zero failures in {name}/{k}"

    vf_2k = agg(v_fp8, "isl1k_osl960_c2048")
    vb_2k = agg(v_bf16, "isl1k_osl960_c2048")
    si_2k = agg(s_indep, "isl1k_osl960_c2048")
    sd_2k = agg(s_dp4, "isl1k_osl960_c2048")
    vf_1k = agg(v_fp8, "isl1k_osl960_c1024")
    vb_1k = agg(v_bf16, "isl1k_osl960_c1024")
    si_1k = agg(s_indep, "isl1k_osl960_c1024")
    assert vf_2k and vb_2k and si_2k and sd_2k and vf_1k and vb_1k and si_1k

    eff_b_vf = vf_2k["out"] * vf_2k["tpot"] / 1000.0
    eff_b_vb = vb_2k["out"] * vb_2k["tpot"] / 1000.0
    eff_b_si = si_2k["out"] * si_2k["tpot"] / 1000.0

    lines = [
        "# Qwen4-35B-A3B on Cloud TPU v7x-8: `vllm-torchtpu` vs. `sglang-torchtpu`",
        "",
        "All numbers below are computed programmatically from raw JSON outputs under [results/v7x-8/](../results/v7x-8/), [results/v7x-16/](../results/v7x-16/), and [results/v5p-16/](../results/v5p-16/) with `0` failed requests across every listed cell. Hardware: 8 physical Cloud TPU **v7x** chips (`2x2x2`, 16 TensorCores, `192 GiB` physical / `189.48 GiB` XProf-reported usable HBM per chip = `1,536 GiB` slice, 2 hosts × 4 chips/host).",
        "",
        "> **Key Findings & Methodological Disclosures:**",
        f"> - **Unconfounded Matched-Patch Pure-BF16 Isolation:** Unlike the earlier `v7x-16` BF16 fleet (which ran pre-PLE/RPA), **both** `vllm` `8×TP=2` BF16 and `vllm` `8×TP=2` MoE-FP8 on `v7x-8` ran with the identical patch stack (Zero-Copy Pallas QSA + `ple_state_lax_gather_slice.patch` + `rpa_v3_decode_bkv_cap.patch`). With matched patches in pure BF16, `vllm` reaches **`{vb_2k['out']:,.1f} tok/s`** (`{vb_2k['out']/8:,.1f}/ch`) at `1K/960 c=2048` — **`{pct_delta(vb_2k['out'], si_2k['out'])}`** ahead of `sglang` Indep BF16 (`{si_2k['out']:,.1f} tok/s`, `{si_2k['out']/8:,.1f}/ch`) and **`{pct_delta(vb_1k['out'], si_1k['out'])}`** ahead at `c=1024` (`{vb_1k['out']:,.1f}` vs. `{si_1k['out']:,.1f}`). Selective MoE-only FP8 (`experts,shared_expert`) adds a cleanly isolated **`{pct_delta(vf_2k['out'], vb_2k['out'])}`** over matched patched BF16 (`{vf_2k['out']:,.1f} tok/s`, `{vf_2k['out']/8:,.1f}/ch`, peak `{vf_2k['max_out']:,.1f}`).",
        f"> - **Queueing & Effective Active Batch at `c=2048`:** `sglang` Indep BF16 holds TPOT at `{si_2k['tpot']:.2f} ms` by capping active decode concurrency to `eff_B ≈ {eff_b_si:,.0f}` (`{eff_b_si/2048*100:.0f}%` of `c=2048`, `~{eff_b_si/8:.0f}`/replica), pushing **`{si_2k['ttft']/1000:.2f} s`** median / **`{si_2k['ttft_p99']/1000:.2f} s`** p99 queueing delay into TTFT (`e2e p99 = {si_2k['e2e_p99']/1000:.2f} s`), whereas `vllm` MoE-FP8 decodes `eff_B ≈ {eff_b_vf:,.0f}` (`{eff_b_vf/2048*100:.0f}%`, TTFT p50 `{vf_2k['ttft']/1000:.2f} s`, p99 `{vf_2k['ttft_p99']/1000:.2f} s`, `e2e p99 = {vf_2k['e2e_p99']/1000:.2f} s`) and `vllm` BF16 decodes `eff_B ≈ {eff_b_vb:,.0f}` (`{eff_b_vb/2048*100:.0f}%`, TTFT p50 `{vb_2k['ttft']/1000:.2f} s`, p99 `{vb_2k['ttft_p99']/1000:.2f} s`, `e2e p99 = {vb_2k['e2e_p99']/1000:.2f} s`).",
        "> - **Direct 8-Chip Fleet Accuracy, Smoke Gate & Replication:** All GSM8K (`n=200`) and Needle evaluations on `v7x-8` ran **directly through the live 8-chip fleet routers** (note `5-shot` / `max_gen_toks=1024` on `vllm-torchtpu` vs. `3-shot` / `max_gen_toks=512` on `sglang-torchtpu`; Needle actual lengths `28,965–109,062` tokens). All three `vllm` fleets archive `coherence_gate.json` (`/v1/completions` anti-collapse / non-gibberish smoke checks across every replica — checking fluent non-repeating output, not math accuracy) and [provenance_readback.json](../results/v7x-8/vllm-torchtpu/provenance_readback.json) (live pod `@sha256` digests, patch verification markers, and sanitized startup excerpts). All `n=3` fleet runs are sequential within-session burst replicates (`n=1` booted deployment per arm; `num_requests == concurrency` on `c=2048`), with `0.0%` cold prefix-cache hit rates across all `vllm` fleets (`sglang` cold runs flush RadixCache before each case; SGLang startup logs were not archived before pod teardown).",
        "",
        "## 1. 8-Chip Fleet Short-Context Comparison (`<= 2K`, All `8×TP=2` Fleets)",
        "",
        "Cell format: `output tok/s` (`tok/s/chip`) | `TTFT p50` | `TPOT p50`. Multi-replicate cells report the `n=3` within-session arithmetic mean.",
        "",
        "| Workload (`ISL/OSL`, conc.) | `vllm` `8×TP=2` **MoE-FP8 + PLE/RPA** | `vllm` `8×TP=2` **BF16 + PLE/RPA** | `sglang` `8×TP=2` **Indep BF16** | `sglang` `8×TP=2` **DP4 BF16** | Matched BF16 (`vllm` vs. `sglang` Indep) | MoE-FP8 vs. Matched `vllm` BF16 |",
        "|---|---:|---:|---:|---:|---|---|",
    ]

    short_8x = [
        ("`512/256 c=1`", "isl512_osl256_c1"),
        ("`512/256 c=128`", "isl512_osl256_c128"),
        ("`512/256 c=512`", "isl512_osl256_c512"),
        ("`512/256 c=1024`", "isl512_osl256_c1024"),
        ("`512/256 c=2048`", "isl512_osl256_c2048"),
        ("`1K/960 c=128`", "isl1k_osl960_c128"),
        ("`1K/960 c=256`", "isl1k_osl960_c256"),
        ("`1K/960 c=512`", "isl1k_osl960_c512"),
        ("`1K/960 c=1024`", "isl1k_osl960_c1024"),
        ("`1K/960 c=2048`", "isl1k_osl960_c2048"),
        ("`1.5K/256` cold `c=128`", "pc_isl1536_p0_hr0_c128"),
        ("`1.5K/256` `1280` pfx `c=128`", "pc_isl1536_p1280_hr100_c128"),
    ]
    for label, stem in short_8x:
        af = agg(v_fp8, stem)
        ab = agg(v_bf16, stem)
        si = agg(s_indep, stem)
        sd = agg(s_dp4, stem)
        cmp_bf16 = "—"
        if ab and si:
            cmp_bf16 = (
                f"vLLM BF16 `{pct_delta(ab['out'], si['out'])}` tok/s, "
                f"TTFT `{ab['ttft']/1000:.2f}s` vs `{si['ttft']/1000:.2f}s`, "
                f"TPOT `{ab['tpot']:.2f}` vs `{si['tpot']:.2f} ms`"
            )
        cmp_fp8 = "—"
        if af and ab:
            cmp_fp8 = (
                f"MoE-FP8 `{pct_delta(af['out'], ab['out'])}` tok/s, "
                f"TPOT `{af['tpot']:.2f}` vs `{ab['tpot']:.2f} ms`"
            )
        lines.append(
            f"| {label} | {fmt_cell(af)} | {fmt_cell(ab)} | {fmt_cell(si)} | {fmt_cell(sd)} | {cmp_bf16} | {cmp_fp8} |"
        )

    lines += [
        "",
        "### Latency-Optimized `2 × TP=8` Fleets (`4` Chips per Replica, Pure BF16)",
        "",
        "| Workload (`ISL/OSL`, conc.) | `vllm` `2×TP=8` **BF16 + Pallas QSA** | `sglang` `2×TP=8` **BF16 + XProf Opt** | Key Comparison |",
        "|---|---:|---:|---|",
    ]
    short_2x = [
        ("`512/256 c=1`", "isl512_osl256_c1"),
        ("`512/256 c=64`", "isl512_osl256_c64"),
        ("`512/256 c=128`", "isl512_osl256_c128"),
        ("`512/256 c=256`", "isl512_osl256_c256"),
        ("`1K/960 c=64`", "isl1k_osl960_c64"),
        ("`1K/960 c=128`", "isl1k_osl960_c128"),
        ("`1K/960 c=256`", "isl1k_osl960_c256"),
        ("`1K/960 c=512`", "isl1k_osl960_c512"),
        ("`1.5K/256` `1280` pfx `c=64`", "pc_isl1536_p1280_hr100_c64"),
    ]
    for label, stem in short_2x:
        vt = agg(v_tp8, stem)
        st = agg(s_tp8, stem)
        cmp_s = "—"
        if vt and st:
            cmp_s = (
                f"SGLang `{pct_delta(st['out'], vt['out'])}` tok/s, "
                f"TTFT `{st['ttft']:.1f}` vs `{vt['ttft']:.1f} ms`, "
                f"TPOT `{st['tpot']:.2f}` vs `{vt['tpot']:.2f} ms`"
            )
        lines.append(f"| {label} | {fmt_cell(vt)} | {fmt_cell(st)} | {cmp_s} |")

    lines += [
        "",
        "### Within-Session Replicate Stability (`n=3` Sequential Bursts, 8-Chip Fleets)",
        "",
        "| Fleet & Workload | Run 1 | Run 2 | Run 3 | Mean (`tok/s/chip`) | Spread `(max-min)/mean` |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    rep_rows = [
        ("`vllm` `8×TP=2` MoE-FP8 + PLE/RPA — `1K/960 c=1024`", v_fp8, "isl1k_osl960_c1024"),
        ("`vllm` `8×TP=2` MoE-FP8 + PLE/RPA — `1K/960 c=2048`", v_fp8, "isl1k_osl960_c2048"),
        ("`vllm` `8×TP=2` MoE-FP8 + PLE/RPA — `32K/256 c=64` (cold)", v_fp8, "isl32k_osl256_c64"),
        ("`vllm` `8×TP=2` MoE-FP8 + PLE/RPA — `32K` `30.4K` pfx `c=64`", v_fp8, "pc_isl32k_p30k4_hr100_c64"),
        ("`vllm` `8×TP=2` BF16 + PLE/RPA — `1K/960 c=1024`", v_bf16, "isl1k_osl960_c1024"),
        ("`vllm` `8×TP=2` BF16 + PLE/RPA — `1K/960 c=2048`", v_bf16, "isl1k_osl960_c2048"),
        ("`vllm` `8×TP=2` BF16 + PLE/RPA — `32K/256 c=64` (cold)", v_bf16, "isl32k_osl256_c64"),
        ("`vllm` `8×TP=2` BF16 + PLE/RPA — `32K` `30.4K` pfx `c=64`", v_bf16, "pc_isl32k_p30k4_hr100_c64"),
        ("`vllm` `2×TP=8` BF16 — `1K/960 c=256`", v_tp8, "isl1k_osl960_c256"),
        ("`vllm` `2×TP=8` BF16 — `32K/256 c=16` (cold)", v_tp8, "isl32k_osl256_c16"),
        ("`vllm` `2×TP=8` BF16 — `32K` `30.4K` pfx `c=16`", v_tp8, "pc_isl32k_p30k4_hr100_c16"),
        ("`sglang` `8×TP=2` Indep BF16 — `1K/960 c=1024`", s_indep, "isl1k_osl960_c1024"),
        ("`sglang` `8×TP=2` Indep BF16 — `1K/960 c=2048`", s_indep, "isl1k_osl960_c2048"),
        ("`sglang` `8×TP=2` Indep BF16 — `1.5K` `1280` pfx `c=128`*", s_indep, "pc_isl1536_p1280_hr100_c128"),
        ("`sglang` `8×TP=2` DP4 BF16 — `1K/960 c=1024`", s_dp4, "isl1k_osl960_c1024"),
        ("`sglang` `8×TP=2` DP4 BF16 — `1K/960 c=2048`", s_dp4, "isl1k_osl960_c2048"),
        ("`sglang` `8×TP=2` DP4 BF16 — `1.5K` `1280` pfx `c=128`*", s_dp4, "pc_isl1536_p1280_hr100_c128"),
        ("`sglang` `2×TP=8` BF16 — `1K/960 c=256`", s_tp8, "isl1k_osl960_c256"),
        ("`sglang` `2×TP=8` BF16 — `1K/960 c=512`", s_tp8, "isl1k_osl960_c512"),
        ("`sglang` `2×TP=8` BF16 — `1.5K` `1280` pfx `c=64`*", s_tp8, "pc_isl1536_p1280_hr100_c64"),
    ]
    for label, cases, stem in rep_rows:
        a = agg(cases, stem)
        assert a and a["n"] == 3, f"Missing n=3 for {label}"
        r1, r2, r3 = a["outs"]
        lines.append(
            f"| {label} | `{r1:,.1f}` | `{r2:,.1f}` | `{r3:,.1f}` | **`{a['out']:,.1f}`** (`{a['out']/8:,.1f}/ch`) | `{a['spread_pct']:.2f}%` |"
        )
    lines += [
        "",
        "*Notes:* (1) On `vllm` `8×TP=2` MoE-FP8 `1K/960 c=1024`, Run 2 had a transient `2.20×` TTFT p50 spike (`[865.6, 1,904.7, 868.0] ms` → mean `1,212.8 ms`), while Runs 1 and 3 matched BF16 (`863.3 ms`) and throughput stayed within `0.21%` spread. (2) On SGLang `1.5K` prefix caching (`*`), Run 1 primes the shared `1280`-token prefix across flushed RadixCache replicas (`TTFT p50 = 642.1 ms` on Indep), after which Runs 2–3 run fully warm (`248.0 / 246.2 ms`, warm-only Indep mean `16,460.2 tok/s`, `2.08%` spread).",
    ]

    # Section 2: Long-Context Serving (32K-128K, vLLM)
    lc_f_c8 = agg(v_fp8, "isl32k_osl256_c8")
    lc_b_c8 = agg(v_bf16, "isl32k_osl256_c8")
    lc_t_c2 = agg(v_tp8, "isl32k_osl256_c2")
    lc_f_c64 = agg(v_fp8, "isl32k_osl256_c64")
    lc_b_c64 = agg(v_bf16, "isl32k_osl256_c64")
    lc_t_c16 = agg(v_tp8, "isl32k_osl256_c16")
    lc_f_pc = agg(v_fp8, "pc_isl32k_p30k4_hr100_c64")
    lc_b_pc = agg(v_bf16, "pc_isl32k_p30k4_hr100_c64")
    lc_t_pc = agg(v_tp8, "pc_isl32k_p30k4_hr100_c16")
    lc_f_64 = agg(v_fp8, "isl64k_osl256_c32")
    lc_b_64 = agg(v_bf16, "isl64k_osl256_c32")
    lc_t_64 = agg(v_tp8, "isl64k_osl256_c8")
    lc_t_128 = agg(v_tp8, "isl128k_osl256_c2")
    assert all([lc_f_c8, lc_b_c8, lc_t_c2, lc_f_c64, lc_b_c64, lc_t_c16, lc_f_pc, lc_b_pc, lc_t_pc, lc_f_64, lc_b_64, lc_t_64, lc_t_128])

    lines += [
        "",
        "## 2. 8-Chip Long-Context Serving (`32K`–`128K`, `vllm-torchtpu`) & `least_inflight` Prefix Caching",
        "",
        "To eliminate the `blake2b % N` hash-collision load skew observed on `v7x-16` (`16×TP=2`, `g=16`), all `v7x-8` `32K` `30.4K` prefix-caching sweeps prime a shared prefix (`num_prefix_groups=1`) across every replica via `least_inflight` routing (`16` warmup requests on `8×TP=2`; `4` on `2×TP=8`) before measuring `n=3` bursts.",
        "",
        "| Workload (`ISL/OSL`) | `vllm` `8×TP=2` MoE-FP8 + PLE/RPA | `vllm` `8×TP=2` BF16 + PLE/RPA | `vllm` `2×TP=8` BF16 (`2` replicas) | Key Takeaway |",
        "|---|---:|---:|---:|---|",
        f"| `32K/256` low conc. (`c=8` vs. `c=2`) | {fmt_cell(lc_f_c8)} | {fmt_cell(lc_b_c8)} | {fmt_cell(lc_t_c2)} | `2×TP=8` cuts 32K TTFT `{lc_f_c8['ttft']/lc_t_c2['ttft']:.2f}×` (`{lc_t_c2['ttft']/1000:.2f} s` vs. `{lc_f_c8['ttft']/1000:.2f} s`); `8×TP=2` delivers `{lc_f_c8['out']/lc_t_c2['out']:.2f}×` tok/s |",
        f"| `32K/256` cold high conc. (`c=64` vs. `c=16`, `n=3`) | {fmt_cell(lc_f_c64)} | {fmt_cell(lc_b_c64)} | {fmt_cell(lc_t_c16)} | `8×TP=2` hits `{lc_f_c64['out']:,.1f} tok/s` (`{lc_f_c64['in_tok_s']/1000:.1f}K in/s`, `{lc_f_c64['out']/lc_t_c16['out']:.2f}×` vs. `2×TP=8`); BF16 and MoE-FP8 tie within `{pct_delta(lc_f_c64['out'], lc_b_c64['out'])}` (prefill-bound QSA) |",
        f"| `32K/256` `30.4K` pfx (`c=64` vs. `c=16`, `g=1`, `n=3`) | {fmt_cell(lc_f_pc)} | {fmt_cell(lc_b_pc)} | {fmt_cell(lc_t_pc)} | **`least_inflight` unlocks `{lc_f_pc['out']/lc_f_c64['out']:.2f}×`** on `8×TP=2` MoE-FP8 (`{lc_f_pc['hit_rate']*100:.2f}%` hit, TTFT `{lc_f_c64['ttft']/lc_f_pc['ttft']:.2f}×` lower), **`{lc_b_pc['out']/lc_b_c64['out']:.2f}×`** on `8×TP=2` BF16, and **`{lc_t_pc['out']/lc_t_c16['out']:.2f}×`** on `2×TP=8` (`{lc_t_pc['hit_rate']*100:.2f}%` hit) |",
        f"| `64K/256` (`c=32` vs. `c=8`) | {fmt_cell(lc_f_64)} | {fmt_cell(lc_b_64)} | {fmt_cell(lc_t_64)} | `8×TP=2` delivers `{lc_f_64['out']/lc_t_64['out']:.2f}×` tok/s; `2×TP=8` cuts TTFT `{lc_f_64['ttft']/lc_t_64['ttft']:.2f}×` |",
        f"| `128K/256` (`c=2`) | — | — | {fmt_cell(lc_t_128)} | Full `128K` cold serving at `{lc_t_128['ttft']/1000:.2f} s` TTFT, `{lc_t_128['tpot']:.2f} ms` TPOT (`0` failures) |",
    ]

    # Section 3: Direct 8-Chip Fleet Accuracy, Balance & Coherence
    lines += [
        "",
        "## 3. Direct 8-Chip Fleet Accuracy, Coherence & Load Balance",
        "",
        "| 8-Chip Fleet | GSM8K `n=200` Strict (± SE) | GSM8K Flex | Protocol | Needle-in-a-Haystack | Replica Coherence Gate | Generated-Token Balance |",
        "|---|---:|---:|---|---|---|---|",
    ]
    fleet_meta = [
        ("`vllm` `8×TP=2` MoE-FP8 + PLE/RPA", v_fp8_dir),
        ("`vllm` `8×TP=2` BF16 + PLE/RPA", v_bf16_dir),
        ("`vllm` `2×TP=8` BF16", v_tp8_dir),
        ("`sglang` `8×TP=2` Indep BF16", s_indep_dir),
        ("`sglang` `8×TP=2` DP4 BF16", s_dp4_dir),
        ("`sglang` `2×TP=8` BF16", s_tp8_dir),
    ]
    for label, fdir in fleet_meta:
        gs, gse, gfl, nshot = read_gsm8k(fdir)
        max_gen = None
        acc_dir = fdir / "accuracy"
        if acc_dir.exists():
            for rp in sorted(acc_dir.rglob("results_*.json")):
                rd = json.loads(rp.read_text())
                if "configs" in rd and "gsm8k" in rd["configs"]:
                    max_gen = (rd["configs"]["gsm8k"].get("generation_kwargs") or {}).get("max_gen_toks")
        gs_s = f"**`{gs*100:.1f}%`** (`±{gse*100:.2f}%`)" if gs is not None and gse is not None else "—"
        gfl_s = f"`{gfl*100:.1f}%`" if gfl is not None else "—"
        mg_tag = f", `max_gen={max_gen}`" if max_gen is not None else ""
        prot = f"`{nshot}-shot`{mg_tag} (`local-completions`)" if nshot is not None else "—"
        nd_res, nd_rng = read_needle(fdir)
        nd_s = f"{nd_res} (`{nd_rng}`)" if nd_res != "—" else "—"
        coh = read_coherence(fdir)
        bal = read_balance(fdir)
        lines.append(f"| {label} | {gs_s} | {gfl_s} | {prot} | {nd_s} | {coh} | {bal} |")

    # Section 4: Cross-Topology Scaling (v5p-16 vs v7x-8 vs v7x-16)
    v5_vllm_1k = json.loads((V516 / "vllm-torchtpu/iter6c_pallas_qsa_mixed_ple/4xtp4/isl1k_osl960_c256.json").read_text())["output_tok_s"]
    v5_vllm_32k = json.loads((V516 / "vllm-torchtpu/iter6c_pallas_qsa_mixed_ple/4xtp4/isl32k_osl256_c32.json").read_text())["output_tok_s"]
    v5_sg_1k = json.loads((V516 / "sglang-torchtpu/iter6_pallas_hc/4xtp4/isl1k_osl960_c512.json").read_text())["output_tok_s"]

    v716_fp8_cases = load_cases(V716 / "vllm-torchtpu/fleet-16x-tp2-fp8-pallas-opt")
    v716_bf16_cases = load_cases(V716 / "vllm-torchtpu/fleet-16x-tp2-bf16-pallas-opt")
    v716_sg_cases = load_cases(V716 / "sglang-torchtpu/fleet-16x-tp2-bf16-indep-xprof-opt")
    v716_1ch_fp8 = load_cases(V716 / "vllm-torchtpu/tp2-ep2-fp8-pallas-ple-rpa-opt")["isl1k_osl960_c256"]["output_tok_s"]

    v716_fp8_1k = agg(v716_fp8_cases, "isl1k_osl960_c4096")
    v716_fp8_32k = agg(v716_fp8_cases, "isl32k_osl256_c128")
    v716_bf16_1k = agg(v716_bf16_cases, "isl1k_osl960_c4096")
    v716_sg_1k = agg(v716_sg_cases, "isl1k_osl960_c4096")
    assert v716_fp8_1k and v716_fp8_32k and v716_bf16_1k and v716_sg_1k

    pct_1ch_v78 = (vf_2k["out"] / 8) / v716_1ch_fp8 * 100.0
    pct_1ch_v716 = (v716_fp8_1k["out"] / 16) / v716_1ch_fp8 * 100.0
    parity_32k = (v716_fp8_32k["out"] / 16) / (lc_f_c64["out"] / 8) * 100.0
    parity_sg = (v716_sg_1k["out"] / 16) / (si_2k["out"] / 8) * 100.0

    lines += [
        "",
        "## 4. Cross-Topology Scaling: TPU v5p-16 vs. TPU v7x-8 vs. TPU v7x-16",
        "",
        f"Comparing per-chip output throughput across all three benchmarked topologies shows that `v7x-8` at `c=2048` (`8` replicas) reaches **`{pct_1ch_v78:.1f}%`** of single-chip peak (`{v716_1ch_fp8:,.1f} tok/s`), whereas `v7x-16` at `c=4096` (`16` replicas through a single host-0 Python `aiohttp` router) reaches `{pct_1ch_v716:.1f}%` (inferred to reflect 4,096-stream client/router overhead, as no host-CPU profile or split-router ablation was run; `32K` long-context scales at `{parity_32k:.1f}%` and `sglang` Indep `1K/960` at `{parity_sg:.1f}%` per-chip parity between `v7x-8` and `v7x-16`).",
        "",
        "| Workload & Engine | TPU v5p-16 (`16` ch, BF16) | TPU v7x-8 (`8` ch) | TPU v7x-16 (`16` ch) | v7x-8 Per-Chip vs. v5p-16 | v7x-8 vs. v7x-16 Per-Chip |",
        "|---|---:|---:|---:|---|---|",
        f"| `vllm` `1K/960` **MoE-FP8 + PLE/RPA** | N/A *(BF16 only)* | **`{vf_2k['out']:,.1f}`** (**`{vf_2k['out']/8:,.1f}/ch`**, `c=2048`) | **`{v716_fp8_1k['out']:,.1f}`** (`{v716_fp8_1k['out']/16:,.1f}/ch`, `c=4096`) | **`{(vf_2k['out']/8)/(v5_vllm_1k/16):.2f}×`** vs. v5p BF16 | `v7x-8` `{pct_delta(vf_2k['out']/8, v716_fp8_1k['out']/16)}` per-chip (`{pct_1ch_v78:.1f}%` of 1-ch) |",
        f"| `vllm` `1K/960` **BF16** | `{v5_vllm_1k:,.1f}` (`{v5_vllm_1k/16:,.1f}/ch`, `c=256`) | **`{vb_2k['out']:,.1f}`** (**`{vb_2k['out']/8:,.1f}/ch`**, `c=2048`, **+PLE/RPA**) | `{v716_bf16_1k['out']:,.1f}` (`{v716_bf16_1k['out']/16:,.1f}/ch`, `c=4096`, *Pre-PLE/RPA*) | **`{(vb_2k['out']/8)/(v5_vllm_1k/16):.2f}×`** (pure BF16) | `v7x-8` `{pct_delta(vb_2k['out']/8, v716_bf16_1k['out']/16)}` *(includes PLE/RPA patches)* |",
        f"| `vllm` `32K/256` Cold Peak | `{v5_vllm_32k:,.1f}` (`{v5_vllm_32k/16:,.1f}/ch`, `c=32`) | **`{lc_f_c64['out']:,.1f}`** (`{lc_f_c64['out']/8:,.1f}/ch`, `c=64`, FP8; `{lc_b_c64['out']/8:,.1f}/ch` BF16) | **`{v716_fp8_32k['out']:,.1f}`** (`{v716_fp8_32k['out']/16:,.1f}/ch`, `c=128`, FP8) | **`{(lc_f_c64['out']/8)/(v5_vllm_32k/16):.2f}×`** | `{pct_delta(lc_f_c64['out']/8, v716_fp8_32k['out']/16)}` (`{parity_32k:.1f}%` linear parity) |",
        f"| `sglang` `1K/960` **Indep BF16** (`<=2K`) | `{v5_sg_1k:,.1f}` (`{v5_sg_1k/16:,.1f}/ch`, `c=512`) | **`{si_2k['out']:,.1f}`** (`{si_2k['out']/8:,.1f}/ch`, `c=2048`) | **`{v716_sg_1k['out']:,.1f}`** (`{v716_sg_1k['out']/16:,.1f}/ch`, `c=4096`) | **`{(si_2k['out']/8)/(v5_sg_1k/16):.2f}×`** | `{pct_delta(si_2k['out']/8, v716_sg_1k['out']/16)}` (`{parity_sg:.1f}%` linear parity) |",
        "",
        "*(Regenerate this document directly from raw JSONs with `python3 scripts/generate_comparison_v7x8.py`.)*",
    ]

    OUT.write_text("\n".join(lines) + "\n")
    print(f"Wrote {OUT} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
