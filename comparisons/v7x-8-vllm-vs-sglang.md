# Qwen4-35B-A3B on Cloud TPU v7x-8: `vllm-torchtpu` vs. `sglang-torchtpu`

All numbers below are computed programmatically from raw JSON outputs under [results/v7x-8/](../results/v7x-8/), [results/v7x-16/](../results/v7x-16/), and [results/v5p-16/](../results/v5p-16/) with `0` failed requests across every listed cell. Hardware: 8 physical Cloud TPU **v7x** chips (`2x2x2`, 16 TensorCores, `192 GiB` physical / `189.48 GiB` XProf-reported usable HBM per chip = `1,536 GiB` slice, 2 hosts × 4 chips/host).

> **Key Findings & Methodological Disclosures:**
> - **Unconfounded Matched-Patch Pure-BF16 Isolation:** Unlike the earlier `v7x-16` BF16 fleet (which ran pre-PLE/RPA), **both** `vllm` `8×TP=2` BF16 and `vllm` `8×TP=2` MoE-FP8 on `v7x-8` ran with the identical patch stack (Zero-Copy Pallas QSA + `ple_state_lax_gather_slice.patch` + `rpa_v3_decode_bkv_cap.patch`). With matched patches in pure BF16, `vllm` reaches **`46,442.8 tok/s`** (`5,805.4/ch`) at `1K/960 c=2048` — **`+23.8%`** ahead of `sglang` Indep BF16 (`37,499.5 tok/s`, `4,687.4/ch`) and **`+19.6%`** ahead at `c=1024` (`39,903.0` vs. `33,354.4`). Selective MoE-only FP8 (`experts,shared_expert`) adds a cleanly isolated **`+7.4%`** over matched patched BF16 (`49,892.3 tok/s`, `6,236.5/ch`, peak `50,050.3`).
> - **Queueing & Effective Active Batch at `c=2048`:** `sglang` Indep BF16 holds TPOT at `10.30 ms` by capping active decode concurrency to `eff_B ≈ 386` (`19%` of `c=2048`, `~48`/replica), pushing **`22.68 s`** median / **`45.35 s`** p99 queueing delay into TTFT (`e2e p99 = 51.58 s`), whereas `vllm` MoE-FP8 decodes `eff_B ≈ 1,773` (`87%`, TTFT p50 `4.66 s`, p99 `8.39 s`, `e2e p99 = 39.00 s`) and `vllm` BF16 decodes `eff_B ≈ 1,775` (`87%`, TTFT p50 `4.65 s`, p99 `8.36 s`, `e2e p99 = 41.91 s`).
> - **Direct 8-Chip Fleet Accuracy, Smoke Gate & Replication:** All GSM8K (`n=200`) and Needle evaluations on `v7x-8` ran **directly through the live 8-chip fleet routers** (note `5-shot` / `max_gen_toks=1024` on `vllm-torchtpu` vs. `3-shot` / `max_gen_toks=512` on `sglang-torchtpu`; Needle actual lengths `28,965–109,062` tokens). All three `vllm` fleets archive `coherence_gate.json` (`/v1/completions` anti-collapse / non-gibberish smoke checks across every replica — checking fluent non-repeating output, not math accuracy) and [provenance_readback.json](../results/v7x-8/vllm-torchtpu/provenance_readback.json) (live pod `@sha256` digests, patch verification markers, and sanitized startup excerpts). All `n=3` fleet runs are sequential within-session burst replicates (`n=1` booted deployment per arm; `num_requests == concurrency` on `c=2048`), with `0.0%` cold prefix-cache hit rates across all `vllm` fleets (`sglang` cold runs flush RadixCache before each case; SGLang startup logs were not archived before pod teardown).

## 1. 8-Chip Fleet Short-Context Comparison (`<= 2K`, All `8×TP=2` Fleets)

Cell format: `output tok/s` (`tok/s/chip`) | `TTFT p50` | `TPOT p50`. Multi-replicate cells report the `n=3` within-session arithmetic mean.

| Workload (`ISL/OSL`, conc.) | `vllm` `8×TP=2` **MoE-FP8 + PLE/RPA** | `vllm` `8×TP=2` **BF16 + PLE/RPA** | `sglang` `8×TP=2` **Indep BF16** | `sglang` `8×TP=2` **DP4 BF16** | Matched BF16 (`vllm` vs. `sglang` Indep) | MoE-FP8 vs. Matched `vllm` BF16 |
|---|---:|---:|---:|---:|---|---|
| `512/256 c=1` | `152.6` (19.1/ch) \| `43.0 ms` \| `6.41 ms` | `147.2` (18.4/ch) \| `45.1 ms` \| `6.64 ms` | `235.6` (29.5/ch) \| `40.9 ms` \| `4.10 ms` | `221.9` (27.7/ch) \| `45.6 ms` \| `4.33 ms` | vLLM BF16 `-37.5%` tok/s, TTFT `0.05s` vs `0.04s`, TPOT `6.64` vs `4.10 ms` | MoE-FP8 `+3.7%` tok/s, TPOT `6.41` vs `6.64 ms` |
| `512/256 c=128` | — | — | `16,611.2` (2,076.4/ch) \| `246.0 ms` \| `6.50 ms` | `15,619.6` (1,952.4/ch) \| `211.9 ms` \| `6.90 ms` | — | — |
| `512/256 c=512` | `27,562.5` (3,445.3/ch) \| `644.4 ms` \| `15.52 ms` | `24,865.4` (3,108.2/ch) \| `639.4 ms` \| `17.59 ms` | `24,347.0` (3,043.4/ch) \| `726.7 ms` \| `12.34 ms` | `25,339.2` (3,167.4/ch) \| `680.3 ms` \| `15.48 ms` | vLLM BF16 `+2.1%` tok/s, TTFT `0.64s` vs `0.73s`, TPOT `17.59` vs `12.34 ms` | MoE-FP8 `+10.8%` tok/s, TPOT `15.52` vs `17.59 ms` |
| `512/256 c=1024` | — | — | `25,647.2` (3,205.9/ch) \| `4,348.1 ms` \| `12.25 ms` | `29,356.7` (3,669.6/ch) \| `4,122.7 ms` \| `13.81 ms` | — | — |
| `512/256 c=2048` | `41,489.2` (5,186.1/ch) \| `2,659.7 ms` \| `37.60 ms` | `39,004.6` (4,875.6/ch) \| `2,628.2 ms` \| `40.60 ms` | `28,751.7` (3,594.0/ch) \| `8,285.5 ms` \| `12.28 ms` | — | vLLM BF16 `+35.7%` tok/s, TTFT `2.63s` vs `8.29s`, TPOT `40.60` vs `12.28 ms` | MoE-FP8 `+6.4%` tok/s, TPOT `37.60` vs `40.60 ms` |
| `1K/960 c=128` | — | — | `19,232.1` (2,404.0/ch) \| `398.8 ms` \| `5.93 ms` | `19,740.3` (2,467.5/ch) \| `251.9 ms` \| `5.84 ms` | — | — |
| `1K/960 c=256` | `21,662.2` (2,707.8/ch) \| `626.3 ms` \| `11.05 ms` | `19,798.7` (2,474.8/ch) \| `624.4 ms` \| `11.83 ms` | — | — | — | MoE-FP8 `+9.4%` tok/s, TPOT `11.05` vs `11.83 ms` |
| `1K/960 c=512` | `32,261.5` (4,032.7/ch) \| `845.4 ms` \| `14.74 ms` | `29,209.1` (3,651.1/ch) \| `840.0 ms` \| `16.11 ms` | `31,181.7` (3,897.7/ch) \| `1,233.2 ms` \| `10.34 ms` | `29,568.9` (3,696.1/ch) \| `1,566.5 ms` \| `14.35 ms` | vLLM BF16 `-6.3%` tok/s, TTFT `0.84s` vs `1.23s`, TPOT `16.11` vs `10.34 ms` | MoE-FP8 `+10.5%` tok/s, TPOT `14.74` vs `16.11 ms` |
| `1K/960 c=1024` | `42,646.8` (5,330.8/ch) \| `1,212.8 ms` \| `22.29 ms` *(n=3)* | `39,903.0` (4,987.9/ch) \| `863.3 ms` \| `24.03 ms` *(n=3)* | `33,354.4` (4,169.3/ch) \| `11,936.8 ms` \| `10.20 ms` *(n=3)* | `32,072.5` (4,009.1/ch) \| `14,162.0 ms` \| `13.50 ms` *(n=3)* | vLLM BF16 `+19.6%` tok/s, TTFT `0.86s` vs `11.94s`, TPOT `24.03` vs `10.20 ms` | MoE-FP8 `+6.9%` tok/s, TPOT `22.29` vs `24.03 ms` |
| `1K/960 c=2048` | `49,892.3` (6,236.5/ch) \| `4,657.0 ms` \| `35.53 ms` *(n=3)* | `46,442.8` (5,805.4/ch) \| `4,651.2 ms` \| `38.21 ms` *(n=3)* | `37,499.5` (4,687.4/ch) \| `22,681.0 ms` \| `10.30 ms` *(n=3)* | `30,123.2` (3,765.4/ch) \| `29,624.8 ms` \| `14.18 ms` *(n=3)* | vLLM BF16 `+23.8%` tok/s, TTFT `4.65s` vs `22.68s`, TPOT `38.21` vs `10.30 ms` | MoE-FP8 `+7.4%` tok/s, TPOT `35.53` vs `38.21 ms` |
| `1.5K/256` cold `c=128` | — | — | `13,542.3` (1,692.8/ch) \| `524.1 ms` \| `6.99 ms` | `12,876.4` (1,609.5/ch) \| `241.5 ms` \| `7.76 ms` | — | — |
| `1.5K/256` `1280` pfx `c=128` | — | — | `16,027.8` (2,003.5/ch) \| `378.7 ms` \| `5.64 ms` *(n=3)* | `13,917.9` (1,739.7/ch) \| `352.1 ms` \| `6.17 ms` *(n=3)* | — | — |

### Latency-Optimized `2 × TP=8` Fleets (`4` Chips per Replica, Pure BF16)

| Workload (`ISL/OSL`, conc.) | `vllm` `2×TP=8` **BF16 + Pallas QSA** | `sglang` `2×TP=8` **BF16 + XProf Opt** | Key Comparison |
|---|---:|---:|---|
| `512/256 c=1` | `148.5` (18.6/ch) \| `28.3 ms` \| `6.65 ms` | `205.6` (25.7/ch) \| `41.8 ms` \| `4.68 ms` | SGLang `+38.5%` tok/s, TTFT `41.8` vs `28.3 ms`, TPOT `4.68` vs `6.65 ms` |
| `512/256 c=64` | — | `5,715.8` (714.5/ch) \| `353.4 ms` \| `9.69 ms` | — |
| `512/256 c=128` | `9,346.3` (1,168.3/ch) \| `304.1 ms` \| `12.33 ms` | — | — |
| `512/256 c=256` | — | `11,507.7` (1,438.5/ch) \| `1,186.4 ms` \| `17.48 ms` | — |
| `1K/960 c=64` | — | `6,622.0` (827.8/ch) \| `616.3 ms` \| `8.96 ms` | — |
| `1K/960 c=128` | `10,015.9` (1,252.0/ch) \| `404.3 ms` \| `12.34 ms` | — | — |
| `1K/960 c=256` | `14,018.5` (1,752.3/ch) \| `423.3 ms` \| `17.57 ms` *(n=3)* | `14,858.7` (1,857.3/ch) \| `2,172.9 ms` \| `14.91 ms` *(n=3)* | SGLang `+6.0%` tok/s, TTFT `2172.9` vs `423.3 ms`, TPOT `14.91` vs `17.57 ms` |
| `1K/960 c=512` | — | `18,802.0` (2,350.3/ch) \| `4,345.9 ms` \| `22.57 ms` *(n=3)* | — |
| `1.5K/256` `1280` pfx `c=64` | — | `5,135.0` (641.9/ch) \| `457.6 ms` \| `8.91 ms` *(n=3)* | — |

### Within-Session Replicate Stability (`n=3` Sequential Bursts, 8-Chip Fleets)

| Fleet & Workload | Run 1 | Run 2 | Run 3 | Mean (`tok/s/chip`) | Spread `(max-min)/mean` |
|---|---:|---:|---:|---:|---:|
| `vllm` `8×TP=2` MoE-FP8 + PLE/RPA — `1K/960 c=1024` | `42,670.0` | `42,590.9` | `42,679.3` | **`42,646.8`** (`5,330.8/ch`) | `0.21%` |
| `vllm` `8×TP=2` MoE-FP8 + PLE/RPA — `1K/960 c=2048` | `49,897.8` | `50,050.3` | `49,728.8` | **`49,892.3`** (`6,236.5/ch`) | `0.64%` |
| `vllm` `8×TP=2` MoE-FP8 + PLE/RPA — `32K/256 c=64` (cold) | `607.2` | `606.9` | `607.2` | **`607.1`** (`75.9/ch`) | `0.04%` |
| `vllm` `8×TP=2` MoE-FP8 + PLE/RPA — `32K` `30.4K` pfx `c=64` | `1,516.8` | `1,519.7` | `1,521.7` | **`1,519.4`** (`189.9/ch`) | `0.32%` |
| `vllm` `8×TP=2` BF16 + PLE/RPA — `1K/960 c=1024` | `39,909.2` | `39,898.5` | `39,901.2` | **`39,903.0`** (`4,987.9/ch`) | `0.03%` |
| `vllm` `8×TP=2` BF16 + PLE/RPA — `1K/960 c=2048` | `46,772.6` | `46,414.6` | `46,141.2` | **`46,442.8`** (`5,805.4/ch`) | `1.36%` |
| `vllm` `8×TP=2` BF16 + PLE/RPA — `32K/256 c=64` (cold) | `605.7` | `605.7` | `606.0` | **`605.8`** (`75.7/ch`) | `0.05%` |
| `vllm` `8×TP=2` BF16 + PLE/RPA — `32K` `30.4K` pfx `c=64` | `1,502.2` | `1,510.1` | `1,504.3` | **`1,505.5`** (`188.2/ch`) | `0.52%` |
| `vllm` `2×TP=8` BF16 — `1K/960 c=256` | `14,037.1` | `14,009.3` | `14,009.1` | **`14,018.5`** (`1,752.3/ch`) | `0.20%` |
| `vllm` `2×TP=8` BF16 — `32K/256 c=16` (cold) | `291.2` | `291.4` | `291.3` | **`291.3`** (`36.4/ch`) | `0.06%` |
| `vllm` `2×TP=8` BF16 — `32K` `30.4K` pfx `c=16` | `637.5` | `638.5` | `636.5` | **`637.5`** (`79.7/ch`) | `0.31%` |
| `sglang` `8×TP=2` Indep BF16 — `1K/960 c=1024` | `33,358.9` | `33,377.9` | `33,326.3` | **`33,354.4`** (`4,169.3/ch`) | `0.15%` |
| `sglang` `8×TP=2` Indep BF16 — `1K/960 c=2048` | `37,293.3` | `37,281.0` | `37,924.1` | **`37,499.5`** (`4,687.4/ch`) | `1.72%` |
| `sglang` `8×TP=2` Indep BF16 — `1.5K` `1280` pfx `c=128`* | `15,162.9` | `16,288.7` | `16,631.7` | **`16,027.8`** (`2,003.5/ch`) | `9.16%` |
| `sglang` `8×TP=2` DP4 BF16 — `1K/960 c=1024` | `32,288.8` | `31,975.6` | `31,953.1` | **`32,072.5`** (`4,009.1/ch`) | `1.05%` |
| `sglang` `8×TP=2` DP4 BF16 — `1K/960 c=2048` | `31,342.9` | `28,262.3` | `30,764.5` | **`30,123.2`** (`3,765.4/ch`) | `10.23%` |
| `sglang` `8×TP=2` DP4 BF16 — `1.5K` `1280` pfx `c=128`* | `13,514.6` | `14,228.3` | `14,010.8` | **`13,917.9`** (`1,739.7/ch`) | `5.13%` |
| `sglang` `2×TP=8` BF16 — `1K/960 c=256` | `14,868.7` | `14,869.5` | `14,837.8` | **`14,858.7`** (`1,857.3/ch`) | `0.21%` |
| `sglang` `2×TP=8` BF16 — `1K/960 c=512` | `18,711.1` | `18,895.2` | `18,799.8` | **`18,802.0`** (`2,350.3/ch`) | `0.98%` |
| `sglang` `2×TP=8` BF16 — `1.5K` `1280` pfx `c=64`* | `4,845.3` | `5,279.3` | `5,280.4` | **`5,135.0`** (`641.9/ch`) | `8.47%` |

*Notes:* (1) On `vllm` `8×TP=2` MoE-FP8 `1K/960 c=1024`, Run 2 had a transient `2.20×` TTFT p50 spike (`[865.6, 1,904.7, 868.0] ms` → mean `1,212.8 ms`), while Runs 1 and 3 matched BF16 (`863.3 ms`) and throughput stayed within `0.21%` spread. (2) On SGLang `1.5K` prefix caching (`*`), Run 1 primes the shared `1280`-token prefix across flushed RadixCache replicas (`TTFT p50 = 642.1 ms` on Indep), after which Runs 2–3 run fully warm (`248.0 / 246.2 ms`, warm-only Indep mean `16,460.2 tok/s`, `2.08%` spread).

## 2. 8-Chip Long-Context Serving (`32K`–`128K`, `vllm-torchtpu`) & `least_inflight` Prefix Caching

To eliminate the `blake2b % N` hash-collision load skew observed on `v7x-16` (`16×TP=2`, `g=16`), all `v7x-8` `32K` `30.4K` prefix-caching sweeps prime a shared prefix (`num_prefix_groups=1`) across every replica via `least_inflight` routing (`16` warmup requests on `8×TP=2`; `4` on `2×TP=8`) before measuring `n=3` bursts.

| Workload (`ISL/OSL`) | `vllm` `8×TP=2` MoE-FP8 + PLE/RPA | `vllm` `8×TP=2` BF16 + PLE/RPA | `vllm` `2×TP=8` BF16 (`2` replicas) | Key Takeaway |
|---|---:|---:|---:|---|
| `32K/256` low conc. (`c=8` vs. `c=2`) | `414.4` (51.8/ch) \| `2,958.2 ms` \| `7.66 ms` | `411.2` (51.4/ch) \| `2,954.9 ms` \| `7.87 ms` | `155.7` (19.5/ch) \| `1,281.6 ms` \| `7.86 ms` | `2×TP=8` cuts 32K TTFT `2.31×` (`1.28 s` vs. `2.96 s`); `8×TP=2` delivers `2.66×` tok/s |
| `32K/256` cold high conc. (`c=64` vs. `c=16`, `n=3`) | `607.1` (75.9/ch) \| `8,828.7 ms` \| `70.10 ms` *(n=3)* | `605.8` (75.7/ch) \| `8,782.9 ms` \| `70.37 ms` *(n=3)* | `291.3` (36.4/ch) \| `3,961.1 ms` \| `39.30 ms` *(n=3)* | `8×TP=2` hits `607.1 tok/s` (`77.7K in/s`, `2.08×` vs. `2×TP=8`); BF16 and MoE-FP8 tie within `+0.2%` (prefill-bound QSA) |
| `32K/256` `30.4K` pfx (`c=64` vs. `c=16`, `g=1`, `n=3`) | `1,519.4` (189.9/ch) \| `3,033.7 ms` \| `19.52 ms` *(n=3)* | `1,505.5` (188.2/ch) \| `3,047.0 ms` \| `19.92 ms` *(n=3)* | `637.5` (79.7/ch) \| `1,338.0 ms` \| `16.93 ms` *(n=3)* | **`least_inflight` unlocks `2.50×`** on `8×TP=2` MoE-FP8 (`76.97%` hit, TTFT `2.91×` lower), **`2.49×`** on `8×TP=2` BF16, and **`2.19×`** on `2×TP=8` (`82.01%` hit) |
| `64K/256` (`c=32` vs. `c=8`) | `197.1` (24.6/ch) \| `23,254.3 ms` \| `70.52 ms` | `196.9` (24.6/ch) \| `23,227.8 ms` \| `70.76 ms` | `103.1` (12.9/ch) \| `10,230.9 ms` \| `37.47 ms` | `8×TP=2` delivers `1.91×` tok/s; `2×TP=8` cuts TTFT `2.27×` |
| `128K/256` (`c=2`) | — | — | `30.6` (3.8/ch) \| `14,087.5 ms` \| `10.18 ms` | Full `128K` cold serving at `14.09 s` TTFT, `10.18 ms` TPOT (`0` failures) |

## 3. Direct 8-Chip Fleet Accuracy, Coherence & Load Balance

| 8-Chip Fleet | GSM8K `n=200` Strict (± SE) | GSM8K Flex | Protocol | Needle-in-a-Haystack | Replica Coherence Gate | Generated-Token Balance |
|---|---:|---:|---|---|---|---|
| `vllm` `8×TP=2` MoE-FP8 + PLE/RPA | **`92.0%`** (`±1.92%`) | `91.0%` | `5-shot`, `max_gen=1024` (`local-completions`) | `4/4` (100%) (`28,965–109,062 actual`) | `8/8` | `0.36%` across `8` backends |
| `vllm` `8×TP=2` BF16 + PLE/RPA | **`90.5%`** (`±2.08%`) | `88.5%` | `5-shot`, `max_gen=1024` (`local-completions`) | `4/4` (100%) (`28,965–109,062 actual`) | `8/8` | `0.34%` across `8` backends |
| `vllm` `2×TP=8` BF16 | — | — | — | — | `2/2` | `0.61%` across `2` backends |
| `sglang` `8×TP=2` Indep BF16 | **`92.5%`** (`±1.87%`) | `91.0%` | `3-shot`, `max_gen=512` (`local-completions`) | — | — | — |
| `sglang` `8×TP=2` DP4 BF16 | — | — | — | — | — | `1.91%` across `2` backends |
| `sglang` `2×TP=8` BF16 | — | — | — | — | — | `0.34%` across `2` backends |

## 4. Cross-Topology Scaling: TPU v5p-16 vs. TPU v7x-8 vs. TPU v7x-16

Comparing per-chip output throughput across all three benchmarked topologies shows that `v7x-8` at `c=2048` (`8` replicas) reaches **`97.6%`** of single-chip peak (`6,390.1 tok/s`), whereas `v7x-16` at `c=4096` (`16` replicas through a single host-0 Python `aiohttp` router) reaches `85.6%` (inferred to reflect 4,096-stream client/router overhead, as no host-CPU profile or split-router ablation was run; `32K` long-context scales at `99.5%` and `sglang` Indep `1K/960` at `98.8%` per-chip parity between `v7x-8` and `v7x-16`).

| Workload & Engine | TPU v5p-16 (`16` ch, BF16) | TPU v7x-8 (`8` ch) | TPU v7x-16 (`16` ch) | v7x-8 Per-Chip vs. v5p-16 | v7x-8 vs. v7x-16 Per-Chip |
|---|---:|---:|---:|---|---|
| `vllm` `1K/960` **MoE-FP8 + PLE/RPA** | N/A *(BF16 only)* | **`49,892.3`** (**`6,236.5/ch`**, `c=2048`) | **`87,516.2`** (`5,469.8/ch`, `c=4096`) | **`8.90×`** vs. v5p BF16 | `v7x-8` `+14.0%` per-chip (`97.6%` of 1-ch) |
| `vllm` `1K/960` **BF16** | `11,217.6` (`701.1/ch`, `c=256`) | **`46,442.8`** (**`5,805.4/ch`**, `c=2048`, **+PLE/RPA**) | `71,036.1` (`4,439.8/ch`, `c=4096`, *Pre-PLE/RPA*) | **`8.28×`** (pure BF16) | `v7x-8` `+30.8%` *(includes PLE/RPA patches)* |
| `vllm` `32K/256` Cold Peak | `486.4` (`30.4/ch`, `c=32`) | **`607.1`** (`75.9/ch`, `c=64`, FP8; `75.7/ch` BF16) | **`1,208.5`** (`75.5/ch`, `c=128`, FP8) | **`2.50×`** | `+0.5%` (`99.5%` linear parity) |
| `sglang` `1K/960` **Indep BF16** (`<=2K`) | `20,388.1` (`1,274.3/ch`, `c=512`) | **`37,499.5`** (`4,687.4/ch`, `c=2048`) | **`74,120.1`** (`4,632.5/ch`, `c=4096`) | **`3.68×`** | `+1.2%` (`98.8%` linear parity) |

*(Regenerate this document directly from raw JSONs with `python3 scripts/generate_comparison_v7x8.py`.)*
