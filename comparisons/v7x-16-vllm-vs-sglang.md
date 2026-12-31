# Qwen4-35B-A3B on Cloud TPU v7x-16: `vllm-torchtpu` vs. `sglang-torchtpu`

All numbers below are computed programmatically from raw JSON outputs under [results/v7x-16/](../results/v7x-16/) and [results/v5p-16/](../results/v5p-16/) with `0` failed requests across every listed cell. Hardware: 16 physical Cloud TPU **v7x** chips (`2x2x4`, 32 TensorCores, `192 GiB` physical / `189.48 GiB` XProf-reported usable HBM per chip = `3,072 GiB` slice, 4 hosts × 4 chips/host).

> **Precision, Patch & Replication Disclosure:**
> - **`vllm` `16×TP=2` BF16 is Pre-PLE/RPA:** `fleet-16x-tp2-bf16-pallas-opt` ran with Zero-Copy Pallas QSA **before** `ple_state_lax_gather_slice.patch` and `rpa_v3_decode_bkv_cap.patch` were added, whereas `fleet-16x-tp2-fp8-pallas-opt` includes both patches (`+36.8%` on 1-chip `1K/960 c=256`, `-27.0%` `c=1` TPOT). Deltas against `vllm 16×TP=2 BF16 (Pre-PLE/RPA)` therefore reflect both precision/engine and PLE+RPA patch differences; matched pre-PLE/RPA 1-chip MoE-FP8 (`4,670.9`) vs. BF16 (`4,748.0`) was `-1.6%`.
> - **Queueing & Effective Active Batch at `c=4096`:** `sglang` Indep BF16 holds TPOT at `10.36 ms` by throttling active decode concurrency to `eff_B ≈ 768` (`19%` of `c=4096`, `~48`/replica), pushing **`23.38 s`** median / **`45.84 s`** p99 queueing delay into TTFT (`e2e p99 = 51.86 s`), whereas `vllm` MoE-FP8 decodes `eff_B ≈ 3,427` (`84%`, TTFT p50 `5.17 s`, p99 `8.95 s`, `e2e p99 = 44.58 s`) and `vllm` BF16 decodes `eff_B ≈ 3,618` (`88%`).
> - **Context & Global FP8 Scope:** `vllm-torchtpu` serves up to `128K` context (`max_model_len=131072`) with selective MoE-only FP8 (`QUANTIZE_ON_LOAD_PREFIXES="experts,shared_expert"`, keeping PLE/GDN/attention in BF16). `sglang-torchtpu`'s Qwen4-35B-A3B port caps context at `2,048` tokens and is reported in **BF16** across the 16-chip fleet because global `--quantization fp8` casts PLE embeddings to unscaled FP8 and causes numerical collapse (`NaN`/token-0) at multi-chip scale (details in [APPENDIX.md](../APPENDIX.md)).
> - **Within-Session `n=3` Replicates:** All 16-chip `n=3` fleet runs are sequential within-session burst replicates (`n=1` booted cluster deployment; high-concurrency cells use `num_requests == concurrency`), with `0.0%` cold prefix-cache hit rates across all 5 fleets.

## 1. 16-Chip Fleet Short-Context Comparison (`<= 2K`, All 5 Layouts)

Cell format: `output tok/s` (`tok/s/chip`) | `TTFT p50` | `TPOT p50`. Multi-replicate cells report the `n=3` within-session arithmetic mean.

| Workload (`ISL/OSL`, conc.) | `vllm` `16×TP=2` **MoE-FP8 + PLE/RPA** | `vllm` `16×TP=2` **BF16 (Pre-PLE/RPA)** | `sglang` `16×TP=2` **Indep BF16** | `sglang` `16×TP=2` **DP4 BF16** | `sglang` Indep BF16 vs. `vllm` BF16 *(Pre-PLE/RPA)* | `vllm` MoE-FP8 + PLE/RPA vs. `sglang` Indep BF16 |
|---|---:|---:|---:|---:|---|---|
| `512/256 c=1` | `152.3` (9.5/ch) \| `42.5 ms` \| `6.42 ms` | `118.0` (7.4/ch) \| `49.0 ms` \| `8.32 ms` | `225.5` (14.1/ch) \| `41.0 ms` \| `4.34 ms` | `198.2` (12.4/ch) \| `66.1 ms` \| `4.80 ms` | SGLang `+91.1%` tok/s, TTFT `0.04s` vs `0.05s`, TPOT `4.34` vs `8.32 ms` | vLLM FP8 `-32.4%` tok/s, TTFT `0.04s` vs `0.04s`, TPOT `6.42` vs `4.34 ms` |
| `512/256 c=256` | — | `18,847.7` (1,178.0/ch) \| `343.8 ms` \| `11.92 ms` | `32,454.1` (2,028.4/ch) \| `263.0 ms` \| `6.57 ms` | `22,069.1` (1,379.3/ch) \| `314.9 ms` \| `9.77 ms` | SGLang `+72.2%` tok/s, TTFT `0.26s` vs `0.34s`, TPOT `6.57` vs `11.92 ms` | — |
| `512/256 c=1024` | `53,569.6` (3,348.1/ch) \| `819.3 ms` \| `15.53 ms` | `39,665.9` (2,479.1/ch) \| `776.8 ms` \| `21.92 ms` | `49,928.5` (3,120.5/ch) \| `834.8 ms` \| `12.64 ms` | `38,824.3` (2,426.5/ch) \| `1,148.3 ms` \| `13.98 ms` | SGLang `+25.9%` tok/s, TTFT `0.83s` vs `0.78s`, TPOT `12.64` vs `21.92 ms` | vLLM FP8 `+7.3%` tok/s, TTFT `0.82s` vs `0.83s`, TPOT `15.53` vs `12.64 ms` |
| `512/256 c=2048` | — | `48,841.0` (3,052.6/ch) \| `1,758.9 ms` \| `33.15 ms` | `50,912.4` (3,182.0/ch) \| `4,488.9 ms` \| `11.95 ms` | — | SGLang `+4.2%` tok/s, TTFT `4.49s` vs `1.76s`, TPOT `11.95` vs `33.15 ms` | — |
| `512/256 c=4096` | `64,743.1` (4,046.4/ch) \| `3,306.8 ms` \| `44.63 ms` | `57,642.6` (3,602.7/ch) \| `3,435.5 ms` \| `55.01 ms` | `54,527.2` (3,408.0/ch) \| `9,075.6 ms` \| `12.40 ms` | — | SGLang `-5.4%` tok/s, TTFT `9.08s` vs `3.44s`, TPOT `12.40` vs `55.01 ms` | vLLM FP8 `+18.7%` tok/s, TTFT `3.31s` vs `9.08s`, TPOT `44.63` vs `12.40 ms` |
| `1K/960 c=256` | — | `21,361.7` (1,335.1/ch) \| `453.0 ms` \| `11.25 ms` | `38,762.8` (2,422.7/ch) \| `401.6 ms` \| `5.78 ms` | `26,526.2` (1,657.9/ch) \| `438.3 ms` \| `8.72 ms` | SGLang `+81.5%` tok/s, TTFT `0.40s` vs `0.45s`, TPOT `5.78` vs `11.25 ms` | — |
| `1K/960 c=512` | — | `31,310.4` (1,956.9/ch) \| `663.8 ms` \| `15.08 ms` | `58,929.8` (3,683.1/ch) \| `685.1 ms` \| `7.63 ms` | `41,769.7` (2,610.6/ch) \| `612.8 ms` \| `10.77 ms` | SGLang `+88.2%` tok/s, TTFT `0.69s` vs `0.66s`, TPOT `7.63` vs `15.08 ms` | — |
| `1K/960 c=1024` | `64,348.6` (4,021.8/ch) \| `1,212.5 ms` \| `14.47 ms` | `45,918.6` (2,869.9/ch) \| `890.4 ms` \| `20.55 ms` | `68,612.1` (4,288.3/ch) \| `1,329.4 ms` \| `10.68 ms` | `43,354.7` (2,709.7/ch) \| `1,820.5 ms` \| `12.38 ms` *(n=3)* | SGLang `+49.4%` tok/s, TTFT `1.33s` vs `0.89s`, TPOT `10.68` vs `20.55 ms` | vLLM FP8 `-6.2%` tok/s, TTFT `1.21s` vs `1.33s`, TPOT `14.47` vs `10.68 ms` |
| `1K/960 c=2048` | `81,207.9` (5,075.5/ch) \| `2,680.7 ms` \| `21.95 ms` *(n=3)* | `58,805.1` (3,675.3/ch) \| `2,915.1 ms` \| `30.84 ms` *(n=3)* | `68,072.5` (4,254.5/ch) \| `11,493.9 ms` \| `10.31 ms` *(n=3)* | `51,297.0` (3,206.1/ch) \| `14,391.2 ms` \| `12.03 ms` *(n=3)* | SGLang `+15.8%` tok/s, TTFT `11.49s` vs `2.92s`, TPOT `10.31` vs `30.84 ms` | vLLM FP8 `+19.3%` tok/s, TTFT `2.68s` vs `11.49s`, TPOT `21.95` vs `10.31 ms` |
| `1K/960 c=4096` | `87,516.2` (5,469.8/ch) \| `5,174.4 ms` \| `39.16 ms` *(n=3)* | `71,036.1` (4,439.8/ch) \| `5,470.7 ms` \| `50.94 ms` *(n=3)* | `74,120.1` (4,632.5/ch) \| `23,377.3 ms` \| `10.36 ms` *(n=3)* | — | SGLang `+4.3%` tok/s, TTFT `23.38s` vs `5.47s`, TPOT `10.36` vs `50.94 ms` | vLLM FP8 `+18.1%` tok/s, TTFT `5.17s` vs `23.38s`, TPOT `39.16` vs `10.36 ms` |
| `1.5K/256` cold `c=256` | — | — | `26,915.9` (1,682.2/ch) \| `536.9 ms` \| `6.98 ms` | `18,467.4` (1,154.2/ch) \| `535.0 ms` \| `11.00 ms` | — | — |
| `1.5K/256` `1280` pfx `c=256` | — | — | `30,967.9` (1,935.5/ch) \| `408.9 ms` \| `5.78 ms` *(n=3)* | `19,267.1` (1,204.2/ch) \| `449.1 ms` \| `9.60 ms` *(n=3)* | — | — |

### Within-Session Replicate Stability (`n=3` Sequential Bursts, 16-Chip Fleets)

| Fleet & Workload | Run 1 | Run 2 | Run 3 | Mean (`tok/s/chip`) | Spread `(max-min)/mean` |
|---|---:|---:|---:|---:|---:|
| `vllm` `16×TP=2` MoE-FP8 + PLE/RPA — `1K/960 c=2048` | `81,312.6` | `81,142.3` | `81,168.8` | **`81,207.9`** (`5,075.5/ch`) | `0.21%` |
| `vllm` `16×TP=2` MoE-FP8 + PLE/RPA — `1K/960 c=4096` | `88,396.1` | `85,327.3` | `88,825.2` | **`87,516.2`** (`5,469.8/ch`) | `4.00%` |
| `vllm` `16×TP=2` MoE-FP8 + PLE/RPA — `32K/256 c=128` | `1,208.8` | `1,208.1` | `1,208.6` | **`1,208.5`** (`75.5/ch`) | `0.06%` |
| `vllm` `16×TP=2` MoE-FP8 + PLE/RPA — `32K` `30.4K` pfx `c=128` | `1,087.4` | `1,093.0` | `1,194.5` | **`1,125.0`** (`70.3/ch`) | `9.52%` |
| `vllm` `16×TP=2` BF16 (Pre-PLE/RPA) — `1K/960 c=2048` | `58,812.2` | `58,692.3` | `58,910.8` | **`58,805.1`** (`3,675.3/ch`) | `0.37%` |
| `vllm` `16×TP=2` BF16 (Pre-PLE/RPA) — `1K/960 c=4096` | `71,001.3` | `71,028.6` | `71,078.5` | **`71,036.1`** (`4,439.8/ch`) | `0.11%` |
| `vllm` `4×TP=8` BF16 — `1K/960 c=512` | `27,324.5` | `27,455.2` | `27,424.8` | **`27,401.5`** (`1,712.6/ch`) | `0.48%` |
| `vllm` `4×TP=8` BF16 — `32K/256 c=32` | `583.3` | `583.0` | `583.1` | **`583.1`** (`36.4/ch`) | `0.05%` |
| `sglang` `16×TP=2` Indep BF16 — `1K/960 c=2048` | `68,250.5` | `68,049.6` | `67,917.6` | **`68,072.5`** (`4,254.5/ch`) | `0.49%` |
| `sglang` `16×TP=2` Indep BF16 — `1K/960 c=4096` | `74,167.5` | `73,566.9` | `74,625.8` | **`74,120.1`** (`4,632.5/ch`) | `1.43%` |
| `sglang` `16×TP=2` Indep BF16 — `1.5K` `1280` pfx `c=256` | `29,045.5` | `31,303.9` | `32,554.3` | **`30,967.9`** (`1,935.5/ch`) | `11.33%` |
| `sglang` `16×TP=2` DP4 BF16 — `1K/960 c=2048` | `51,607.0` | `51,020.9` | `51,263.2` | **`51,297.0`** (`3,206.1/ch`) | `1.14%` |

## 2. 16-Chip Long-Context Serving (`32K`–`128K`, `vllm-torchtpu`)

`vllm-torchtpu` serves full `128K` context across both `16 × TP=2/EP=2` MoE-FP8 + PLE/RPA (throughput-optimized, 1 chip/replica) and `4 × TP=8/EP=8` BF16 (latency-optimized, 4 chips/replica).

| Workload | `vllm` `16×TP=2` MoE-FP8 + PLE/RPA (`16` replicas) | `vllm` `4×TP=8` BF16 (`4` replicas) | Key Takeaway |
|---|---:|---:|---|
| `32K/256` low conc. (`c=16` vs `c=4`) | `830.5` (51.9/ch) \| `2,957.2 ms` \| `7.66 ms` | `309.4` (19.3/ch) \| `1,278.5 ms` \| `7.86 ms` | `4×TP=8` cuts 32K TTFT `2.31×` (`1.28 s` vs `2.96 s`); `16×TP=2` delivers `2.68×` tok/s |
| `32K/256` high conc. (`c=128` vs `c=32`, `n=3`) | `1,208.5` (75.5/ch) \| `13,108.6 ms` \| `53.58 ms` *(n=3)* | `583.1` (36.4/ch) \| `4,081.1 ms` \| `38.76 ms` *(n=3)* | `16×TP=2` reaches `1,208.5 tok/s` (`154.7K in/s`, `2.07×` vs `4×TP=8`); `4×TP=8` cuts TTFT `3.21×` |
| `32K/256` `25.6K` pfx (`c=128` vs `c=32`) | `629.7` (39.4/ch) \| `12,694.2 ms` \| `53.19 ms` | `414.9` (25.9/ch) \| `3,977.1 ms` \| `59.45 ms` | Even with `num_prefix_groups=16` (`64.1%` hit), uncoordinated `blake2b % 16` hash collisions skew load across 16 replicas (`ttft_p99=40.4 s`, `e2e_p99=52.0 s`, `-47.9%` vs cold) |
| `32K/256` `30.4K` pfx (`c=128` vs `c=32`, `n=3`) | `1,125.0` (70.3/ch) \| `9,903.6 ms` \| `32.05 ms` *(n=3)* | `813.8` (50.9/ch) \| `1,274.2 ms` \| `22.48 ms` *(n=3)* | `4×TP=8` (`g=4`) gains `+39.6%` tok/s and cuts TTFT `3.20×`; `16×TP=2` (`g=16`, `77.7%` hit) dips `-6.9%` vs cold from hash-collision skew (`9.52%` spread) |
| `64K/256` (`c=64` vs `c=16`) | `393.7` (24.6/ch) \| `23,732.0 ms` \| `68.21 ms` | `206.3` (12.9/ch) \| `10,214.4 ms` \| `37.45 ms` | `16×TP=2` delivers `1.91×` tok/s (`393.7` vs `206.3`); `4×TP=8` cuts TTFT `2.32×` |
| `128K/256` (`c=4`) | — | `61.4` (3.8/ch) \| `14,056.7 ms` \| `10.18 ms` | `4×TP=8` serves `128K` in `14.06 s` TTFT, `10.18 ms` TPOT (`61.4 tok/s`, `0` failures) |

## 3. Single-Replica Optimization Progression (`vllm-torchtpu` & `sglang-torchtpu`)

> **Single-Replica Cold-Run Cache & Accuracy Notes:** Five early prefix-cache-enabled single-replica vLLM builds (`tp8-bf16-prefix-cache`, `tp8-ep8-bf16-hcsp-ms128`, `tp8-ep8-bf16-pallas-qsa`, `tp4-ep4-bf16-pallas-qsa`, `tp4-ep4-fp8-pallas-qsa`, marked `†` below) reused `--seed 42` without an inter-case cache flush, resulting in `1.7%–49.8%` `server_prefix_cache_hit_rate` on cold runs (`1.7%–3.1%` on `32K`; all `tp2-*` runs and all five 16-chip fleets had `0.0%` cold hits). All GSM8K and Needle evaluations below ran on single-replica builds (`5-shot` on `vllm-torchtpu`, `3-shot` on `sglang-torchtpu`; Needle `120K` target tokenized to `106.5K–109.1K` actual tokens).

### `vllm-torchtpu` (Per-Replica Progression on TPU v7x)

| Build (Chips / Precision) | `512/256 c=1` | `1K/960` Peak (`tok/s/chip`) | `32K/256 c=1` TTFT | `32K/256 c=8` (`tok/s/chip`) | `32K` `30.4K` PC `c=8` | GSM8K `n=200` (Strict) | Needle (`29K–109K` actual) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `TP=8` BF16 Cold Baseline (4 ch) | `186.0` (`5.19 ms`) | `3,917.8` (`979.5/ch`, c64) | `8,413 ms` | `26.8` (`6.7/ch`) | — | `90.0%` (5-shot) | `4/4` (100%) |
| `TP=8` BF16 + Prefix Cache (4 ch)† | `183.2` (`5.27 ms`) | `3,855.1` (`963.8/ch`, c64) | `8,644 ms` | `26.3` (`6.6/ch`) | `99.6` (`7,710 ms`) | — | — |
| `TP=8/EP=8` BF16 + HC-SP (4 ch)† | `164.0` (`6.01 ms`) | `4,239.1` (`1,059.8/ch`, c64) | `8,402 ms` | `26.9` (`6.7/ch`) | `100.8` (`7,482 ms`) | — | — |
| `TP=8/EP=8` BF16 + Pallas QSA (4 ch)† | `144.2` (`6.85 ms`) | `4,035.5` (`1,008.9/ch`, c64) | `1,270 ms` | `136.7` (`34.2/ch`) | `317.1` (`1,361 ms`) | `92.0%` (5-shot) | `4/4` (100%) |
| `TP=4/EP=4` BF16 + Pallas QSA (2 ch)† | `141.3` (`6.97 ms`) | `3,686.1` (`1,843.1/ch`, c64) | `1,665 ms` | `115.0` (`57.5/ch`) | `300.0` (`1,583 ms`) | `91.0%` (5-shot) | `4/4` (100%) |
| `TP=4/EP=4` MoE-FP8 + Pallas QSA (2 ch)† | `147.4` (`6.68 ms`) | `4,000.4` (`2,000.2/ch`, c64) | `1,643 ms` | `124.2` (`62.1/ch`) | `311.4` (`1,551 ms`) | — | — |
| `TP=2/EP=2` BF16 + Pallas QSA (1 ch) | `166.3` (`5.86 ms`) | `3,370.5` (`3,370.5/ch`, c64) | `8,925 ms` | `25.4` (`25.4/ch`) | `113.0` (`8,830 ms`) | `89.5%` (5-shot) | `4/4` (100%) |
| `TP=2/EP=2` MoE-FP8 + Pallas QSA (1 ch) | `155.1` (`6.30 ms`) | `3,550.1` (`3,550.1/ch`, c64) | `8,919 ms` | `25.4` (`25.4/ch`) | `112.7` (`8,813 ms`) | `92.0%` (5-shot) | `3/4` (75%) |
| `TP=2/EP=2` BF16 + Zero-Copy QSA (1 ch) | `131.8` (`7.44 ms`) | `3,046.3` (`3,046.3/ch`, c64) | `2,952 ms` | `76.2` (`76.2/ch`) | `247.6` (`3,333 ms`) | `88.5%` (5-shot) | `4/4` (100%) |
| `TP=2/EP=2` BF16 + Zero-Copy QSA `ms=256` (1 ch) | — | `4,748.0` (`4,748.0/ch`, c256) | — | — | — | — | — |
| `TP=2/EP=2` MoE-FP8 + Zero-Copy QSA (1 ch) | `112.0` (`8.79 ms`) | `4,670.9` (`4,670.9/ch`, c256) | `2,957 ms` | `75.2` (`75.2/ch`) | `238.8` (`3,321 ms`) | `92.0%` (5-shot) | `4/4` (100%) |
| **`TP=2/EP=2` MoE-FP8 + PLE + RPA Opt (1 ch)** | `152.5` (`6.42 ms`) | `6,390.1` (`6,390.1/ch`, c256) | `2,954 ms` | `76.2` (`76.2/ch`) | `249.8` (`3,338 ms`) | `94.0%` (5-shot) | `4/4` (100%) |

### `sglang-torchtpu` (Single-Replica `<= 2K` Progression on TPU v7x)

| Build (Chips / Precision) | `512/256 c=1` (TPOT) | `1K/960 c=64` | `1K/960 c=128` | `1K/960 c=256` | `1.5K` `1280` PC `c=16` | GSM8K `n=200` (Strict) |
|---|---:|---:|---:|---:|---:|---:|
| `TP=2` BF16 Cold Baseline (`disable_radix_cache`, 1 ch) | `195.9` (`4.88 ms`) | `4,025.7` | `5,330.3` | — | — | `90.5%` (3-shot) |
| `TP=2` BF16 + RadixCache (1 ch) | `193.0` (`4.94 ms`) | `3,135.4` | `3,164.4` | — | `1,734.7` (`318 ms`) | — |
| `TP=2/EP=2` BF16 + Padded Sampling (1 ch) | `195.7` (`4.89 ms`) | `3,374.1` | `3,470.0` | — | `1,778.3` (`306 ms`) | — |
| `TP=4/EP=4` BF16 + RadixCache (2 ch) | `199.8` (`4.79 ms`) | `4,471.4` | `5,728.9` | — | `1,703.1` (`251 ms`) | — |
| `TP=8/EP=8` BF16 + RadixCache (4 ch) | `197.3` (`4.83 ms`) | `4,232.4` | — | — | `1,483.4` (`245 ms`) | — |
| `TP=2/EP=2` BF16 + Packed PLE + Pallas HC (`bs=128`, 1 ch) | `242.0` (`4.00 ms`) | `4,399.0` | `4,556.2` | — | `2,756.8` (`181 ms`) | `93.0%` (3-shot) |
| **`TP=2/EP=2` BF16 + Packed PLE + Pallas HC (`bs=256`, 1 ch)** | `248.1` (`3.92 ms`) | `4,399.8` | `4,812.6` | `5,119.3` | `2,543.6` (`208 ms`) | — |
| `TP=2/EP=2` Global FP8 *(1-chip diagnostic only; see Appendix)* | `237.6` (`4.04 ms`) | `5,430.8` | `6,963.9` | `6,288.3` | `2,679.0` (`210 ms`) | `89.5%` (3-shot) |

## 4. Cross-Generation Context: Cloud TPU v5p-16 vs. Cloud TPU v7x-16

Both clusters use 16 physical chips (`2x2x4`, 4 hosts × 4 chips/host), while TPU v7x provides `2×` HBM per chip (`192` physical / `189.48 GiB` usable vs. `95.73 GiB`), `2.67×` HBM bandwidth (`7,380` spec / `7,372.3` XProf vs. `2,764.8 GB/s`), and native FP8 MXU (`4,614 TFLOP/s` FP8 / `2,307 TFLOP/s` spec BF16 [`2,057.5 TFLOP/s` XProf] per chip vs. `459 TFLOP/s` BF16 per v5p chip). Note precision, patch, and replica topology differences explicitly below.

| Metric (16 Physical Chips) | TPU v5p-16 (`4×TP=4` BF16) | TPU v7x-16 (`4×TP=8` BF16) | TPU v7x-16 (`16×TP=2` BF16, Pre-PLE/RPA for vLLM) | TPU v7x-16 (`16×TP=2` MoE-FP8 + PLE/RPA) | v7x-16 vs. v5p-16 Ratio |
|---|---:|---:|---:|---:|---|
| `vllm-torchtpu` `1K/960` Peak | `11,217.6 tok/s` (`701.1/ch`, `c=256`) | `27,401.5 tok/s` (`1,712.6/ch`, `c=512`) | `71,036.1 tok/s` (`4,439.8/ch`, `c=4096`) | **`87,516.2 tok/s`** (`5,469.8/ch`, `c=4096`, peak `88,825.2`) | **`6.33×`** (BF16 Pre-PLE/RPA) / **`7.80×`** (MoE-FP8 + PLE/RPA) |
| `vllm-torchtpu` `32K/256` Cold Peak | `486.4 tok/s` (`30.4/ch`, `c=32`) | `583.1 tok/s` (`36.4/ch`, `c=32`) | — *(not run)* | **`1,208.5 tok/s`** (`75.5/ch`, `c=128`) | **`1.20×`** (`4×TP=8` BF16) / **`2.48×`** (`16×TP=2` MoE-FP8) |
| `sglang-torchtpu` `1K/960` Peak (`<=2K`) | `20,388.1 tok/s` (`1,274.3/ch`, `c=512`) | — | **`74,120.1 tok/s`** (`4,632.5/ch`, `c=4096`, peak `74,625.8`) | N/A *(global FP8 unstable)* | **`3.64×`** (`16×TP=2` Indep BF16) |

*(Regenerate this document directly from raw JSONs with `python3 scripts/generate_comparison_v7x16.py`.)*
