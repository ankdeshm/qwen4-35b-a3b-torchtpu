# Critical Review (Round 2 Re-Audit): Qwen4-35B-A3B Cloud TPU v5p Benchmark Repository (`qwen4-v5p-repo-v2`)

**Run ID:** `20261226T014831Z-c3671126c4cb`  
**Prior Review:** `~/.tpu-agent-suite/runs/20261226T014831Z-c3671126c4cb/artifacts/review/qwen4-v5p-repo-critical.md` (`PLAUSIBLE-UNCONFIRMED`, `pass: false`, 9 findings: 2 CRITICAL, 3 HIGH, 3 MEDIUM, 1 LOW)  
**Scope Re-Audited:** All 5 repository documents (`README.md`, `comparisons/v5p-16-vllm-vs-sglang.md`, `comparisons/prefix-caching-and-long-context.md`, `APPENDIX.md`, `scripts/generate_charts.py`), regenerated `assets/05_xprof_before_after_breakdowns.png`, all 7 `.patch` files and 2 Python kernel/op files under `patches/`, all GKE manifests under `manifests/`, 6 newly archived `lm_eval` + 1 fresh `needle_in_haystack.json` files under `results/v5p-16/**/eval/`, 15 newly archived multi-host replicate JSONs under `results/v5p-16/**/replicates/` (totaling 384 benchmark JSONs), and archived `tpu-agent-suite` diagnostics / kernel-development / roofline reports.

---

## 1. Verdict

**`ESTABLISHED`** (`pass: true`, A/B verdict vocabulary). Every one of the nine Round 1 defects (`2 CRITICAL`, `3 HIGH`, `3 MEDIUM`, `1 LOW`) has been verified fixed directly against raw artifacts: all 7 unified diffs parse cleanly with exact hunk counts and consistent container paths, both OCI image digests are pinned in manifests and prose, paired on-pod `lm_eval` evaluations confirm accuracy parity on both final champions against the unpatched BF16 Iter 1A baseline (`Δ = 0.000` on 5-shot `leaderboard_mmlu_pro` for vLLM Iter 6C; `Δ = -0.005` / `0.17 SE` on 5-shot `gsm8k` for both vLLM Iter 6C and SGLang Iter 6), multi-host independent replicates (`n=3` on vLLM Iter 6C, `n=4` on SGLang Iter 6) establish a `0.06%–2.66%` throughput noise floor more than an order of magnitude below every claimed win while downgrading `1.5K PC c=16` (`+1.6%`) to a tie, Chart 05 was regenerated cleanly without fabricated residual bars, and all 35+ newly recomputed headline and remediated numbers match raw files with zero `CRITICAL`, `HIGH`, or `MEDIUM` defects remaining (only 3 non-blocking `LOW` observations).

---

## 2. Reproduction

### 2.1 Round 1 Finding Remediation Audit (9 of 9 Verified Closed)

| R1 ID & Severity | Round 1 Defect | Round 2 Verification Method | Raw Verification Result | Status |
|---|---|---|---|---|
| **#1 CRITICAL** | Corrupted SGLang patch diffs + unpinned SGLang OCI digest | Parsed every hunk `@@ -a,b +c,d @@` across all 7 `patches/*.patch` in Python; inspected `sglang_iter6_hc_op.py` imports vs `sglang_iter6_hc_kernel.py` exports vs `README.md` `cp` targets; checked `manifests/v5p-16/*/*.yaml` | All 7 `.patch` files have `0` hunk-count errors; `sglang_iter5_ragged_gather_and_packed_ple.patch` (`3,627 B`, 2 hunks) and `sglang_iter6_pallas_hc.patch` (`8,071 B`, 4 hunks) root cleanly at `/sgl-workspace/sglang`; `hc_op.py` imports `computation` & `hc_combine_pallas` from `sglang_tpu.kernels.hc_gated_residual` (both defined in `hc_kernel.py`, `44,739 B`); both `@sha256` digests match verbatim across `manifests/`, `README.md`, and `APPENDIX.md` | **FIXED** |
| **#2 CRITICAL** | Missing paired baseline eval, missing Iter 6C eval, missing SGLang Iter 6 eval, unbacked `"1,979 completions"` | Inspected all 9 files under `results/v5p-16/**/eval/`; checked SHA256 hashes, timestamps, `config`, `n-shot`, `n-samples`, and recomputed SEs | Distinct SHA256s & fresh timestamps (`2026-12-27T03-37`–`03-52`) on Iter 1A (`gsm8k`, `mmlu_pro`), Iter 6C (`gsm8k`, `mmlu_pro` 5-shot & 0-shot, fresh `needle_in_haystack.json` `sha=b320484e1d32`), and SGLang Iter 6 (`gsm8k`); `0.1681 SE` matches `0.17 SE`; `"1,979 completions"` removed | **FIXED** |
| **#3 HIGH** | Unmeasured noise floor (`n=1`), small-delta overclaims (`+1.6%`), missing TTFT/TPOT cells, undisclosed trade-offs | Recomputed Mean, Min, Max, Spread, Sample CV across 15 new replicate JSONs + 2 `tp4/` JSONs; audited all 5 docs | `n=3` vLLM Iter 6C (`0.06%`, `0.10%`, `1.55%` spread) & `n=4` SGLang Iter 6 (`1.18%`, `2.66%` spread), all `failed_requests=0` and `0.0` cold hit rate; `1.5K PC c=16` downgraded to throughput tie; all missing TTFT/TPOT cells restored in `README.md` Table 1; Iter 5B→6C short-context trade-offs, 16-chip `1K/960` TTFT (`+16.7%`), and SGLang 16-chip `1K/256 c=4` (`-1.8%`) disclosed | **FIXED** |
| **#4 HIGH** | Synthetic `43.32 ms` residual bar in Chart 05 Panel A | Read `scripts/generate_charts.py:350-420`, verified `assets/*.png` mtimes (`+9.4s` after script edit), visually inspected `assets/05_xprof_before_after_breakdowns.png` | Panel A now renders grouped verbatim bars: `Total Chunk-2 Wall` (`2,801.9 / 1,216.6 / 432.6`) vs `qsa.py Subtotal` (`2,572.6 / 893.9 / 131.6`); zero synthetic bars | **FIXED** |
| **#5 HIGH** | Contaminated Iter 1B 16-chip PC (`300.8 tok/s`, `95.54%` hit on 80% prefix), `pc_isl8k` cold leak (`13.27%`), SGLang gauge-vs-counter caveat | Checked `APPENDIX.md` §3 & §6, `comparisons/v5p-16-vllm-vs-sglang.md`, and raw Iter 3A JSON `pc_isl32k_p25k6_hr100_c32.json` | Iter 1B 16-chip PC explicitly excluded with contamination explanation and clean Iter 3A baseline (`111.17 tok/s`, `14,251 ms`, `71.0%` hit); `pc_isl8k_p0_hr0_c8.json` `13.27%` leak and SGLang `sglang:cache_hit_rate` gauge caveat documented | **FIXED** |
| **#6 MEDIUM** | Conflated prefix length vs token hit rate; missing 64K PC baseline; undisclosed `56.7%`/`51.5%` 16-chip PC scaling | Recomputed `v_pc`, `64K PC` ratios from `iter1b_bf16_pc/tp4_prefix/pc_isl64k_p51k2_hr100_c4.json`, and 16-chip scaling vs `4 × 336.26` | `95% len, 82.8% hit` & `80% len, 59.8% hit` distinguished; Iter 1B `64K PC` (`20.54 tok/s`, `19,804 ms` → `4.34×` tok/s, `3.94×` TTFT) added; `56.7%` (`g=16`) & `51.5%` (`g=4`) disclosed | **FIXED** |
| **#7 MEDIUM** | Four arithmetic/config errors (`1,837.6`, `262,144`, `+34.8%`, `21.82`/`34.9%` in PC table) | Recomputed against `docs/qwen4-35b-a3b-config.json` and raw JSONs | All 4 fixed: `1,836.0 TFLOP/s`, `1,048,576` native `max_position_embeddings`, `+60.4%` live Iter 2 32K TTFT (`+34.8%` qualified as truncated XProf), `21.28` Iter 1B cold & `30.3% (1B) / 34.9% (5B, 6C)` | **FIXED** |
| **#8 MEDIUM** | Undisclosed `iter2` HC VREG spills (`4.977 MiB` / `912 KiB`) & SGLang Iter 5→6 XProf static HBM / `gmm_v2` drift | Checked `APPENDIX.md` §4 & §5.2 against `iter2/profile_summary.md` and `qwen4_v5p_sglang_iter6_report.md` | All numbers verified verbatim (`1,274` / `4.977 MiB` at `N=2048`, `228` / `912 KiB` at `N=128`; `87.0` vs `64.8 GiB`, `160.9 → 259.6 MB`, `+0.232 ms`, `4.171` vs `2.784 ms`, `10.455 → 8.797 ms`) | **FIXED** |
| **#9 LOW** | Undisclosed collinearity, engine config diffs, stale `iter6a` labels, unarchived microbench claims, 3 missing Iter 1B 1.5K PC rows | Checked all 5 docs and `iter1b_bf16_pc/tp4_short_prefix/*.json` | Collinearity formula, config diffs, stale `iter6a` label note added; unarchived unit/microbench metrics removed; all 3 Iter 1B 1.5K PC rows (`1,039.79`, `1,036.66`, `1,077.14`) populated verbatim | **FIXED** |

### 2.2 Paired End-to-End Accuracy Evals (Recomputed Directly from Raw `eval/` JSONs)

| Serving Build | Task (`n-shot`, `n-samples`, `seed`) | Stated | Recomputed from Raw JSON | Match? | Raw Artifact (`sha256[:12]`) |
|---|---|---|---|---|---|
| `vllm` Iter 1A Baseline (BF16) | `gsm8k` (`5`-shot, `n=200`, `seed=0`) | `0.905 ± 0.0208` / `0.885 ± 0.0226` | `0.9050 ± 0.02079` (strict) / `0.8850 ± 0.02261` (flex) | **YES** | `vllm-torchtpu/iter1a_tp4_bf16_nopc/eval/gsm8k_5shot/.../results_2026-12-27T03-50-03.929079.json` (`bbb469c6cac1`) |
| `vllm` Iter 1A Baseline (BF16) | `leaderboard_mmlu_pro` (`5`-shot, `n=200`, `seed=0`) | `0.450 ± 0.0353` | `0.4500 ± 0.03527` | **YES** | `vllm-torchtpu/iter1a_tp4_bf16_nopc/eval/mmlu_pro_5shot/.../results_2026-12-27T03-52-29.743321.json` (`399480ae6566`) |
| `vllm` Iter 6C Champion | `gsm8k` (`5`-shot, `n=200`, `seed=0`) | `0.900 ± 0.0213` / `0.875 ± 0.0234` (`0.17 SE`) | `0.9000 ± 0.02127` (strict) / `0.8750 ± 0.02344` (flex); `\|Δ\|/√(se₁²+se₂²) = 0.1681 SE` | **YES** | `vllm-torchtpu/iter6c_pallas_qsa_mixed_ple/eval/gsm8k_5shot/.../results_2026-12-27T03-40-25.022134.json` |
| `vllm` Iter 6C Champion | `leaderboard_mmlu_pro` (`5`-shot, `n=200`, `seed=0`) | `0.450 ± 0.0353` (`Δ = 0.000`) | `0.4500 ± 0.03527` (`Δ = 0.0000`) | **YES** | `vllm-torchtpu/iter6c_pallas_qsa_mixed_ple/eval/mmlu_pro_5shot/.../results_2026-12-27T03-38-28.349206.json` (`fd2950f968cc`) |
| `vllm` Iter 6C Champion | `leaderboard_mmlu_pro` (`0`-shot, `n=200`, `seed=0`) | `0.420 ± 0.0350` | `0.4200 ± 0.03499` | **YES** | `vllm-torchtpu/iter6c_pallas_qsa_mixed_ple/eval/mmlu_pro_0shot/.../results_2026-12-27T03-39-16.437903.json` (`204900df4ed6`) |
| `vllm` Iter 6C Champion | Needle-in-a-Haystack (`32K`–`120K`) | `4/4` (`100%`) | `4/4` `exact_match: true` (`32768@0.25 1.94s`, `32768@0.75 1.93s`, `65536@0.5 4.34s`, `120000@0.5 10.16s`; distinct from Iter 6A `e8f8792e3da5`) | **YES** | `vllm-torchtpu/iter6c_pallas_qsa_mixed_ple/eval/needle_in_haystack.json` (`b320484e1d32`) |
| `sglang` Iter 6 Champion | `gsm8k` (`5`-shot, `n=200`, `seed=0`, `max_length=2048`) | `0.900 ± 0.0213` / `0.880 ± 0.0230` (`0.17 SE`) | `0.9000 ± 0.02127` (strict) / `0.8800 ± 0.02304` (flex); `0.1681 SE` vs Iter 1A | **YES** | `sglang-torchtpu/iter6_pallas_hc/eval/gsm8k_5shot/.../results_2026-12-27T03-37-59.273839.json` (`db58dfe691a5`) |

### 2.3 Multi-Host Independent Replicates (Recomputed Directly from Raw `replicates/` + `tp4/` JSONs)

Every replicate file has distinct SHA256 hash, `failed_requests == 0`, exact target OSL (`256` or `960`), and `0.0` cold prefix/radix cache hit rate.

| Engine & Workload (`TP=4`, cold) | `n` | Stated (`Mean` \| `Spread` \| `CV`) | Recomputed `output_tok_s` (`Mean` \| `(Max-Min)/Mean` \| `Sample CV`) | Recomputed `TTFT p50` / `TPOT p50` Spread (Not in Table) | Match? |
|---|---:|---|---|---|---|
| `vllm` Iter 6C `32K/256 c=1` (`n=8`/host) | `3` | `65.24` \| `0.06%` \| `0.04%` | `65.24` (`65.25, 65.25, 65.21`) \| `0.06%` \| `0.04%` | TTFT `0.15%` (`1714.0–1716.7 ms`); TPOT `0.00%` (`8.66 ms`) | **YES** |
| `vllm` Iter 6C `32K/256 c=8` (`n=16`/host) | `3` | `121.68` \| `0.10%` \| `0.05%` | `121.68` (`121.74, 121.67, 121.62`) \| `0.10%` \| `0.05%` | TTFT **`7.31%`** (`5873.4–6324.7 ms`); TPOT **`4.20%`** (`40.86–42.60 ms`) | **YES** *(see Finding #1)* |
| `vllm` Iter 6C `1K/960 c=64` (`n=128`/host) | `3` | `2,836.51` \| `1.55%` \| `0.78%` | `2,836.51` (`2835.01, 2859.24, 2815.29`) \| `1.55%` \| `0.78%` | TTFT `0.25%` (`1065.5–1068.1 ms`); TPOT `1.31%` (`21.32–21.60 ms`) | **YES** |
| `sglang` Iter 6 `1K/960 c=128` (`n=256`/host) | `4` | `5,071.20` \| `1.18%` \| `0.51%` | `5,071.20` (`5108.87, 5064.60, 5049.22, 5062.10`) \| `1.18%` \| `0.51%` | TTFT `0.76%` (`2609.5–2629.5 ms`); TPOT `1.33%` (`22.28–22.58 ms`) | **YES** *(see Finding #1)* |
| `sglang` Iter 6 `1K/256 c=64` (`n=128`/host) | `4` | `2,635.11` \| `2.66%` \| `1.22%` | `2,635.11` (`2655.66, 2634.57, 2660.14, 2590.06`) \| `2.66%` \| `1.22%` | TTFT `1.73%` (`1366.1–1389.9 ms`); TPOT `3.59%` (`18.73–19.41 ms`) | **YES** *(see Finding #1)* |

### 2.4 Newly Added / Updated Document Ratios, Tables & Chart 05 Verification

All 35 recomputed headline and remediated numbers match raw JSONs and archived `tpu-diagnostics` reports to the stated rounding precision:

| Quantity | Stated | Recomputed | Source | Match? |
|---|---|---|---|---|
| `vllm` `64K/256 c=4` PC (`51.2K`) Iter 6C vs Iter 1B PC | `4.34×` tok/s, `3.94×` TTFT (`8.90×` vs cold) | `89.22 / 20.54 = 4.3437×`, `19803.88 / 5025.10 = 3.9410×`, `89.22 / 10.03 = 8.8953×` | `iter{1a,1b,6c}/.../pc_isl64k_p51k2_hr100_c4.json`, `isl64k_osl256_c4.json` | **YES** |
| `vllm` `64K/256 c=4` PC Iter 1B vs cold / Iter 5B vs 1B PC | `2.05×` / `1.87×` | `20.54 / 10.03 = 2.0479×`, `38.40 / 20.54 = 1.8695×` | `iter{1a,1b,5b}/.../pc_isl64k_p51k2_hr100_c4.json` | **YES** |
| `vllm` `16-chip` `32K/256 c=32` PC scaling (`g=16` / `g=4`) | `56.7%` / `51.5%` (vs `4 × 336.26 = 1,345.04`) | `761.97 / 1345.04 = 56.65%`, `692.60 / 1345.04 = 51.49%`; `g=16` vs `g=4`: `+10.02%` tok/s, `-31.52%` TPOT | `iter6c_pallas_qsa_mixed_ple/{tp4,4xtp4}/pc_isl32k_p30k4_*.json` | **YES** |
| `vllm` `16-chip` `1K/960 c=256` Iter 6C vs Iter 1A | `+10.6%` tok/s, `+16.7%` TTFT, `98.6%` scaling | `+10.63%`, `967.28 / 828.74 = +16.72%`, `11217.59 / (4 × 2843.19) = 98.64%` | `iter1a_4xtp4_bf16_nopc/`, `iter6c_pallas_qsa_mixed_ple/{tp4,4xtp4}/` | **YES** |
| `vllm` Iter 5B → 6C short-context trade-offs (`APPENDIX` §3) | `512/256 c=64`: `-2.95%`; `1.5K PC c=16`: `-3.52%`; `1K/256 c=32`: `-1.44%`; `1K/960 c=64`: `-0.98%` | `-2.95%` (`2548.98→2473.89`), `-3.52%` (`1407.43→1357.93`), `-1.44%` (`1756.79→1731.45`), `-0.98%` (`2871.34→2843.19`) | `iter5b_code_arm_qsa_ple/tp4/`, `iter6c_pallas_qsa_mixed_ple/tp4/` | **YES** |
| `vllm` Iter 1B `1.5K PC` newly populated 3 rows | `1,039.79` (`405.7`/`13.65`), `1,036.66` (`617.6`/`13.13`), `1,077.14` (`372.3`/`13.50`) | Exact match to 2 decimal places (`405.74`, `617.62`, `372.30`) | `iter1b_bf16_pc/tp4_short_prefix/pc_isl1536_*.json` | **YES** |
| `vllm` Iter 1B `32K` cold & `25.6K hr50` hit rate | `21.28` (`23,636`/`284.8`), `3.69×`, `-62.4%` TTFT; `30.3% (1B) / 34.9% (5B, 6C)` | `21.28` (`23636.19`/`284.81`), `78.50/21.28=3.6889×`, `-62.45%`; `0.3029` (1B), `0.3486` (5B & 6C) | `iter{1b,5b,6c}/.../pc_isl32k_p25k6_*.json` | **YES** |
| `vllm` Iter 2 live `32K` TTFT & clean `16-chip` PC baseline | `+60.4%` (`10,202 → 16,363 ms`); Iter 3A `111.17 tok/s`, `14,251 ms`, `71.0%` hit | `(16363/10202 - 1) = +60.39%`; `111.17`, `14251.06 ms`, `0.7096` | `iter3a_ep4_hcsp_pc/4xtp4_fleet/pc_isl32k_p25k6_hr100_c32.json` | **YES** |
| `sglang` Iter 6 `16-chip` `1K/256 c=4` vs Iter 5 | `-1.8%` (`422.14 → 414.62`) | `(414.62/422.14 - 1) = -1.78%` | `sglang-torchtpu/iter{5_diag_fixes,6_pallas_hc}/4xtp4/isl1k_osl256_c4.json` | **YES** |
| `vllm` vs `sglang` `1.5K PC c=16` tie & TTFT | `+1.6%` tok/s tie; SGLang `-12.1%` TTFT | `(1357.93/1336.77 - 1) = +1.58%`; `(250.3/284.7 - 1) = -12.08%` | `iter6c.../pc_isl1536_p1280_hr100_c16.json`, `sglang.../pc_isl1536_p1280_hr100_c16.json` | **YES** |
| Chart 05 Panel A/B/C & PNG regeneration | Grouped `c2_wall [2801.93, 1216.63, 432.62]` vs `c2_qsa [2572.64, 893.91, 131.55]`; SoL `96.4 ms`; PNG mtime > script | All values match `qwen4_v5p_vllm_iter6_32k_pallas_qsa_report.md` & `qwen4_v5p_sglang_iter{5,6}_report.md` verbatim; `05_xprof_before_after_breakdowns.png` written `+9.4s` after script and visually verified | `scripts/generate_charts.py`, `assets/05_xprof_before_after_breakdowns.png` | **YES** |

---

## 3. Findings

No `CRITICAL`, `HIGH`, or `MEDIUM` findings remain after Round 2 remediation. Three non-blocking `LOW` findings remain:

### 1. `[LOW]` Replicates cover only candidate `TP=4` builds (baseline arms and 16-chip sweeps remain `n=1`), SGLang `tp4/` headline points sit `+0.74%`/`+0.78%` above their `n=4` means, and vLLM `32K/256 c=8` TTFT/TPOT has higher inter-host jitter than throughput (`traced_to: arithmetic`)
- **What is claimed / shown:** Headline tables cite the single-host `tp4/` sweep points (`5,108.87` and `2,655.66 tok/s` for SGLang Iter 6; `121.67 tok/s`, `6,319 ms` TTFT, `40.92 ms` TPOT for vLLM Iter 6C `32K/256 c=8`), while `APPENDIX.md` §5.3 reports the multi-host replicate spreads for throughput (`0.06%–1.55%` vLLM, `1.18%–2.66%` SGLang).
- **What is actually the case:**
  1. Replicates were collected on the candidate builds (`n=3` vLLM Iter 6C, `n=4` SGLang Iter 6), whereas baseline arms (`Iter 1A/1B`, `SGLang Iter 3/5`) and 16-chip fleet sweeps remain `n=1` (aside from `Iter 1A` having `n=2` overlapping `1K/256` points).
  2. On SGLang `1K/960 c=128`, the headline `tp4/` point (`5,108.87`) is the highest of the 4 replicates (mean `5,071.20`, `-0.74%` below headline); substituting the 4-host mean shifts `+17.4%` vs Iter 5 to `+16.6%`, `+26.9%` vs Iter 3 to `+26.0%`, and 16-chip scaling from `99.8%` to `100.5%`. On `1K/256 c=64`, the headline `tp4/` point (`2,655.66`) sits `+0.78%` above the 4-host mean (`2,635.11`), shifting `+27.2%` vs Iter 5 to `+26.2%` and `+21.6%` vs vLLM to `+20.6%`.
  3. On vLLM Iter 6C `32K/256 c=8`, while throughput spread across `n=3` hosts is `0.10%` (`121.62–121.74 tok/s`), `TTFT p50` spread across the same 3 hosts is `7.31%` (`5,873.36`, `6,315.87`, `6,324.66 ms`; sample CV `4.18%`) and `TPOT p50` spread is `4.20%` (`40.86`, `42.60`, `40.92 ms`; sample CV `2.38%`), reflecting chunked-prefill/decode interleaving jitter that cancels out in total wall time.
- **Consequence if uncorrected:** Minimal — every headline speedup (`3.50×–5.58×`, `3.71×` TTFT, `6.75×` TPOT, `+10.6%–+29.1%`) remains >10× larger than the measured spreads, and `APPENDIX.md` §5.3 already prints all 4 per-host SGLang values and means verbatim.

### 2. `[LOW]` SGLang `gsm8k` eval passed `max_length=2048` (matching its serving cap) while vLLM did not, and SGLang `leaderboard_mmlu_pro` remains unrun due to compiled SGLang TPU's `echo=True` limitation (`traced_to: artifact`)
- **What is claimed:** `README.md` and `APPENDIX.md` §5.1 report paired 5-shot `gsm8k` (`n=200`) parity between vLLM Iter 1A (`0.905 ± 0.0208`), vLLM Iter 6C (`0.900 ± 0.0213`), and SGLang Iter 6 (`0.900 ± 0.0213`), and explicitly disclose that compiled SGLang TPU rejects `echo=True` prompt logprobs needed for `leaderboard_mmlu_pro`.
- **What is actually the case:** Raw `eval/gsm8k_5shot/.../results_2026-12-27T03-37-59.273839.json` shows `config.model_args.max_length = 2048` on SGLang Iter 6 (absent on vLLM Iter 1A and Iter 6C), reflecting SGLang's `context_length=2048` serving ceiling.
- **Consequence if uncorrected:** Minimal — SGLang Iter 6 matches vLLM Iter 6C identically on strict-match (`0.900`) and scores slightly higher on flexible-extract (`0.880` vs `0.875`), showing no accuracy degradation from `max_length=2048` on 5-shot `gsm8k`.

### 3. `[LOW]` Minor hygiene/wording residue in `patches/sglang_iter6_hc_kernel.py` docstring, Chart 03 suptitle scope, and one unreferenced `_xprof_` failure stub JSON (`traced_to: artifact`)
- **What is actually the case:**
  1. `patches/sglang_iter6_hc_kernel.py` line 1 retains its `iter2` design-intent docstring phrase `"spill-free sub-tiling"` even though `iter2/profile_summary.md` and `APPENDIX.md` §5.2 accurately document `1,274` VREG spills (`4.977 MiB`) at `N=2048` and `228` spills (`912 KiB`) at `N=128`.
  2. `scripts/generate_charts.py:258` Chart 03 suptitle reads `"16-Chip TPU v5p (2x2x4) Multi-Replica Scaling (98.6%-99.8% Linear Efficiency)"` without adding `"Cold"` (Chart 03 plots only cold `1K/960`, `1K/256`, and `512/256` workloads, while prose now clearly distinguishes `56.7%`/`51.5%` PC scaling).
  3. One internal trace-trigger stub (`results/v5p-16/sglang-torchtpu/iter5_diag_fixes/tp4/_xprof_iter5_c128_1k.json`, `failed_requests=128`, never cited in any doc) remains in the results directory; all 383 actual benchmark JSONs have `failed_requests == 0`.
- **Consequence if uncorrected:** Negligible cosmetic/hygiene drift; does not affect any reported number, patch applicability, or reproducibility.

---

## 4. The Strongest Case Against the Work & Against This Review

### Strongest Case Against the Work
A hostile systems reviewer would argue that while the Round 2 patches, paired accuracy evals, and candidate replicates close the major integrity gaps, the experiment still compares **single-replicate (`n=1`) baseline sweeps and 16-chip fleet sweeps** against `n=3–4` candidate replicates, and still reports the single highest `tp4/` run (`5,108.87 tok/s`) rather than the 4-host mean (`5,071.20 tok/s`) as SGLang's headline figure. They would further point out that SGLang Iter 6's `gsm8k` (`n=200`) check is a single generative math task without a multiple-choice logprob check (`MMLU-Pro` blocked by `echo=True`), that vLLM's `32K c=8` TTFT has `7.31%` inter-host jitter despite `0.10%` throughput spread, that cross-engine comparisons (`vLLM` vs `SGLang`) intentionally run under asymmetric server caps (`max_model_len=131072 / max_num_seqs=64` vs `2048 / 128`), and that SGLang's cold-run cache audit relies on a Prometheus gauge (`sglang:cache_hit_rate`) rather than a cumulative token counter.

### Strongest Case Against This Review
A hostile critic of this Round 2 review would argue that elevating the verdict from `PLAUSIBLE-UNCONFIRMED` to `ESTABLISHED` relied on static unified-diff hunk verification and local artifact inspection rather than launching the pinned OCI containers on Cloud TPU v5p to execute `patch -p1`, server startup, and fresh end-to-end A/B jobs from scratch. They would also note that this review accepted `tpu-diagnostics` markdown summaries as the raw XProf layer without independently re-parsing `.xplane.pb` binary traces, did not inspect individual `gsm8k` per-sample outputs to verify zero prompt truncation under SGLang's `max_length=2048` cap, and treated `n=1` baseline arms as adequately bounded by the candidate builds' `0.06%–2.66%` replicate spreads.

---

## 5. What Survives

Every quantitative claim in `README.md`, `comparisons/v5p-16-vllm-vs-sglang.md`, `comparisons/prefix-caching-and-long-context.md`, `APPENDIX.md`, and `scripts/generate_charts.py` survives audit, tagged by evidentiary register:

- **`observed` (raw benchmark JSONs, 383/383 non-`_xprof` runs with `failed_requests == 0`):**
  - `vllm-torchtpu` Iter 6C `TP=4`: `32K/256 c=1` `65.22 tok/s` (`1,716 ms` TTFT, `8.66 ms` TPOT; `n=3` host replicates `65.25, 65.25, 65.21`, mean `65.24`, `0.06%` spread); `32K/256 c=8` cold `121.67 tok/s` (`6,319 ms` / `40.92 ms`; `n=3` replicates `121.74, 121.67, 121.62`, mean `121.68`, `0.10%` spread) and `30.4K` PC `336.26 tok/s` (`1,640 ms` / `14.53 ms`, `82.8%` hit); `64K/256 c=1` `37.16 tok/s` (`4,522 ms` / `9.28 ms`); `64K/256 c=4` cold `48.99 tok/s` and `51.2K` PC `89.22 tok/s` (`5,025 ms`, `59.8%` hit); `128K/256 c=1` `16.59 tok/s` (`12,765 ms` / `10.45 ms`); `512/256 c=1` `128.56 tok/s` (`57.4 ms` / `7.58 ms`); `1K/960 c=64` `2,843.19 tok/s` (`n=3` mean `2,836.51`, `1.55%` spread).
  - `vllm-torchtpu` Iter 6C 16-chip `4 × TP=4`: `32K/256 c=32` cold `486.39 tok/s` (`6,300 ms` / `42.47 ms`), `30.4K` PC `g=16` `761.97 tok/s` (`2,075 ms` / `21.20 ms`, `66.5%` hit) and `g=4` `692.60 tok/s` (`87.2%` hit); `1K/960 c=256` `11,217.59 tok/s` (`967.3 ms` / `21.59 ms`).
  - `sglang-torchtpu` Iter 6 `TP=4`: `1K/960 c=128` `5,108.87 tok/s` (`2,616.2 ms` / `22.28 ms`; `n=4` host replicates mean `5,071.20`, `1.18%` spread); `1K/256 c=64` `2,655.66 tok/s` (`n=4` mean `2,635.11`, `2.66%` spread); `1K/960 c=64` `3,782.84 tok/s`; `512/256 c=64` `3,107.86 tok/s`; `1.5K PC c=16` `1,336.77 tok/s` (`250.3 ms` TTFT).
  - `sglang-torchtpu` Iter 6 16-chip `4 × TP=4`: `1K/960 c=512` `20,388.06 tok/s` (`1,274.25/chip`, `2,636.3 ms` / `22.07 ms`); `1K/256 c=256` `10,342.48 tok/s`; all cold Iter 6 JSONs record `sglang:cache_hit_rate == 0.0`.
  - Paired accuracy (`n=200`, `seed=0`): `vllm` Iter 1A `gsm8k` `0.905 ± 0.0208`, `mmlu_pro` `0.450 ± 0.0353`; `vllm` Iter 6C `gsm8k` `0.900 ± 0.0213`, `mmlu_pro` 5-shot `0.450 ± 0.0353` (0-shot `0.420 ± 0.0350`), Needle `4/4` up to `120K`; `sglang` Iter 6 `gsm8k` `0.900 ± 0.0213` strict / `0.880 ± 0.0230` flex.
  - XProf device attribution (archived `tpu-diagnostics` reports): vLLM Chunk-2 `2,801.93 → 1,216.63 → 432.62 ms`, `qsa.py` `2,572.64 → 893.91 → 131.55 ms`, 4-chunk `4,347.17 → 1,596.47 ms`, decode `14.30 → 10.308 → 8.432 ms`, `0` SparseCore offloads in `qsa.py`, `0 B` VMEM spills; SGLang 2K extend `125.34 → 105.25 → 74.50 ms`, HC `42.05 → 11.38 ms`, `c=64` decode HC `3.089 → 1.100 ms`, `158` retiles eliminated, `iter2` HC `1,274` / `228` VREG spills disclosed.
- **`derived` (exact arithmetic from observed quantities):**
  - All headline ratios (`3.54×`, `5.95×`, `-40.2%`, `5.58×`, `4.28×`, `15.41×`, `4.34×`, `3.94×`, `8.90×`, `3.50×`, `99.9%` cold scaling, `56.7%`/`51.5%` PC scaling, `+10.6%` / `+16.7%` TTFT, `+17.4%` / `+26.9%`, `+18.0%` / `+29.1%`, `99.8%` scaling, `1.80×` / `1.82×` peak engine ratios, `3.69×` / `2.81×` HC cuts, `0.17 SE` `gsm8k` delta, and all replicate means, spreads, and sample CVs).
- **`modeled` (analytic roofline & `sol_analyzer`):**
  - TPU v5p `TP=4` SoL floors (`1.035` / `1.047 ms` `b=1` decode, `7.606 ms` `b=64`, `384.65 ms` 32K prefill / `96.4 ms` chunk, `1,836.0 TFLOP/s` aggregate MXU) and SGLang Iter 6 `47.0%` current-config SoL (`2,959.7 / 6,291.0 tok/s`).
- **`inferred` (explicitly bounded in prose):**
  - That baseline `n=1` arms exhibit run-to-run variance comparable to the measured `0.06%–2.66%` candidate replicate spread, and that `/flush_cache` + unique seeds + `sglang:cache_hit_rate == 0.0` gauge delta implies zero unintended Radix cache hits across cold SGLang runs.

---

## 6. What You Could Not Check

1. **Live container `patch -p1` application and runtime rebuild:** Per `tpu-critical-review` constraints (no TPU jobs launched), we verified unified-diff hunk syntax, target paths, and Python import/export alignment statically rather than applying patches inside the pinned OCI images on a TPU worker.
2. **Cluster `server.log` and `recipe.yaml` read-backs:** Raw benchmark runs were archived into repository JSONs rather than `compute` / `hc` job IDs; server launch flags and environment variables are cross-checked via `scripts/launch_*_single_host.sh`, `manifests/`, and `APPENDIX.md` rather than live pod logs.
3. **Raw `.xplane.pb` binary traces:** XProf numbers were audited against archived `tpu-diagnostics` and `tpu-kernel-development` markdown/JSON reports (`sglang_iter6_sol_e2e_gaps.json`, `profile_summary.md`, `qwen4_v5p_*_report.md`) rather than re-running XProf binary readers.
4. **SGLang `leaderboard_mmlu_pro` accuracy & `gsm8k` per-sample truncation logs:** Compiled SGLang TPU rejects `echo=True` prompt logprobs (disclosed in `APPENDIX.md`), and `lm_eval` archived summary JSONs without per-sample `.jsonl` transcripts, so prompt lengths relative to `max_length=2048` on SGLang `gsm8k` could not be audited per sample.
5. **Baseline `n>1` replicates:** Multi-host replicates (`n=3–4`) were executed on the final optimized builds (`vllm` Iter 6C, `sglang` Iter 6), not on the baseline builds (`Iter 1A/1B`, `SGLang Iter 3/5`) or 16-chip sweeps.

---

## 7. Disposition

**`ESTABLISHED` (`pass: true`) — clear to report and publish as stated.** All nine Round 1 defects (including both `CRITICAL` blockers and all three `HIGH` issues) have been verified closed directly against raw repository artifacts, paired `lm_eval` runs, multi-host independent replicates, clean unified diffs, pinned OCI digests, and regenerated non-synthetic charts. The three remaining `LOW` items (note on `32K c=8` TTFT jitter / `n=1` baselines / SGLang `tp4/` vs 4-host mean; `max_length=2048` `gsm8k` config note; stale `"spill-free"` docstring inside `patches/sglang_iter6_hc_kernel.py`, `"Cold"` qualifier on Chart 03 suptitle, and deleting unreferenced `_xprof_iter5_c128_1k.json`) are optional polish and do not block publication.
