# Qwen4-35B-A3B on Cloud TPU (PyTorch/TPU)

End-to-end **PyTorch/TPU (`torch_tpu`)** serving and **TorchTitan training** benchmarks, XProf diagnostics, analytic roofline modeling, and custom Pallas kernel optimizations for **`Qwen/Qwen4-35B-A3B`** using **`vllm-torchtpu`**, **`sglang-torchtpu`**, and **`TorchTitan`** on **Cloud TPU v7x-16**, **Cloud TPU v7x-8**, and **Cloud TPU v5p-16**.

- **Cloud TPU v7x-16 (`2x2x4`, 16 chips / 32 TensorCores):**
  - **`vllm-torchtpu` (up to `128K` context, `16 × TP=2/EP=2` MoE-FP8 + PLE/RPA & Pre-PLE/RPA BF16, `4 × TP=8/EP=8` BF16):** Combining zero-copy sub-page Pallas Query-Sparse Attention (QSA), Layer-2 `ple_state` `lax.gather` slicing, `RPAd` decode `bkv` capping (`-85.8%` `RPAd` latency, `-92.4%` VREG spills), and selective MoE-only on-load FP8 (`QUANTIZE_ON_LOAD_PREFIXES="experts,shared_expert"`, keeping PLE/GDN/attention in BF16) reaches **`88,825.2 tok/s`** peak (**`87,516.2 tok/s`** `n=3` within-session mean, `5,469.8 tok/s/chip`, `TTFT p50 = 5.17 s`, `TPOT p50 = 39.16 ms`) at `1K/960 c=4096` — **`7.80×`** vs. TPU v5p-16 BF16 (`11,217.6 tok/s`) and **`+23.2%`** vs. the **pre-PLE/RPA** TPU v7x-16 BF16 fleet (`71,036.1 tok/s`; combined MoE-FP8 + PLE/RPA gain). At `32K` long context, `16 × TP=2` MoE-FP8 reaches **`1,208.5 tok/s`** (`154.7K` input tok/s, `n=3` spread `0.06%`, **`11.3×` per-chip** vs. `TP=8` BF16 baseline; `11.4×` on 1 chip), while `4 × TP=8` BF16 cuts `32K` TTFT to **`1.28 s`** (`c=4`) and serves `128K` in `14.06 s` TTFT (`10.18 ms` TPOT). Single-chip (`TP=2`) accuracy matches or exceeds baseline: **`94.0%`** 5-shot GSM8K (`n=200`, vs. `90.0%` `TP=8` BF16 baseline) and **`4/4` (`100%`)** Needle-in-a-Haystack (`29.0K–106.5K` actual prompt tokens).
  - **`sglang-torchtpu` (`<= 2K` context, `16 × TP=2/EP=2` independent BF16):** Stacking Packed `O(T*C)` PLE conv1d (`-12.53 GiB` peak HBM), Megacore Pallas Hyper-Connections (`-73.9%` HC decode time), SparseCore small-batch bypass, and 16 independent per-chip replicas (`SGLANG_TPU_PD_COLOCATED=1`, eliminating single-session `--dp-size 4` libtpu barrier serialization) raises 16-chip BF16 throughput `+32.7%` at `c=2048` (`51,297.0 → 68,072.5 tok/s`) and reaches **`74,625.8 tok/s`** peak (**`74,120.1 tok/s`** `n=3` within-session mean, `4,632.5 tok/s/chip`) at `1K/960 c=4096`. At `c=1`, `sglang` BF16 delivers **`225.5 tok/s`** (`4.34 ms` TPOT, **`+48.0%`** vs. fully-patched `vllm` MoE-FP8 `152.3 tok/s`) and at `c=1024` delivers **`68,612.1 tok/s`** (`+6.6%` vs. `vllm` MoE-FP8). At `c=4096`, `sglang` holds `TPOT p50 = 10.36 ms` by capping active batch at `eff_B ≈ 768` (`19%` of `c=4096`, `~48`/replica), shifting queueing into **`TTFT p50 = 23.38 s` (`p99 = 45.84 s`, `e2e p99 = 51.86 s`)** vs. `vllm` MoE-FP8's `TTFT p50 = 5.17 s` (`p99 = 8.95 s`, `e2e p99 = 44.58 s`). Single-chip `bs=128` BF16 achieves **`93.0%`** 3-shot GSM8K (`n=200`).
- **Cloud TPU v7x-8 (`2x2x2`, 8 chips / 16 TensorCores — unconfounded matched-patch BF16 vs. MoE-FP8 & `least_inflight` prefix caching):**
  - **`vllm-torchtpu` (`8 × TP=2/EP=2` MoE-FP8 & matched BF16, both with PLE+RPA; `2 × TP=8/EP=8` BF16):** With identical PLE+RPA patches in pure BF16, `vllm` reaches **`46,442.8 tok/s`** (`5,805.4 tok/s/chip`, peak `46,772.6`, `TTFT p50 = 4.65 s`, `TPOT p50 = 38.21 ms`) at `1K/960 c=2048` — **`+23.8%`** ahead of `sglang` Indep BF16 (`37,499.5 tok/s`) and **`+19.6%`** ahead at `c=1024` (`39,903.0` vs. `33,354.4`). Selective MoE-only FP8 adds a cleanly isolated **`+7.4%`** over matched patched BF16, reaching **`50,050.3 tok/s`** peak (**`49,892.3 tok/s`** `n=3` mean, **`6,236.5 tok/s/chip`**, `97.6%` of 1-chip peak). At `32K` long context, priming a shared `30.4K` prefix (`g=1`) via `least_inflight` routing lifts `8 × TP=2` MoE-FP8 **`2.50×`** over cold (`607.1 → 1,519.4 tok/s`, `76.97%` hit, `3.03 s` TTFT) and BF16 **`2.49×`** (`605.8 → 1,505.5 tok/s`), while `2 × TP=8` serves `128K` in `14.09 s` TTFT (`10.18 ms` TPOT). Direct 8-chip fleet accuracy: **`92.0%`** (MoE-FP8) / **`90.5%`** (BF16) 5-shot GSM8K (`n=200`) and **`4/4`** Needle (`28,965–109,062` actual tokens).
  - **`sglang-torchtpu` (`<= 2K`, `8 × TP=2` Indep & DP4 BF16, `2 × TP=8` BF16):** `8 × TP=2` Indep leads low-batch latency at **`235.6 tok/s`** (`4.10 ms` TPOT, **`+54.5%`** vs. `vllm` MoE-FP8 / **`+60.1%`** vs. `vllm` BF16) at `512/256 c=1`, and reaches **`37,924.1 tok/s`** peak (**`37,499.5 tok/s`** `n=3` mean, `4,687.4 tok/s/chip`, **`+24.5%`** vs. `DP4` `30,123.2`, holding `10.30 ms` TPOT at `eff_B ≈ 386` with `22.68 s` TTFT p50) at `1K/960 c=2048`. Direct 8-chip fleet accuracy: **`92.5%`** 3-shot GSM8K (`n=200`, `max_gen_toks=512`).
  - **`TorchTitan` Training (`torch_tpu`, BF16, `SimpleFSDP`, `16` TensorCores):** Combining BF16 FSDP gradient reduction, exclusion of the row-sharded 20.48B Layer-2 PLE table from SimpleFSDP (`0.00 ms` accidental All-Gather vs. `20.60 ms` baseline), custom VMEM Pallas 4-Stream Hyper-Connection kernels (`hc_grouped_rmsnorm` + `hc_gated_up_mix`, `62–83%` of peak Ironwood HBM BW, verified against real Hugging Face `layers.0.attn_hyper_connection.*` weights), `32K tok/TC` (`524K tok/step`) microbatching, and `layers_per_executable=4` (`3:1` GDN:QSA period alignment) lifts fixed-`4K` throughput **`1.20×`** (`11,540 → 13,808 tok/s/chip`) and `32K tok/TC` `Full-AC` throughput **`1.46×`** (**`16,874 tok/s/chip` = `134,992 tok/s`**, `15.59%` True Causal MFU) while retaining **full FP32 master weights and FP32 AdamW**. Switching to **BF16 weights + BF16 AdamW** (`dtype="bfloat16"`, `moment_dtype="parameter"`, halving AdamW HBM `32.68 → 16.35 GiB/TC`) unlocks `32K tok/TC` `tpu_selective` AC, reaching **`17,558 tok/s/chip` (`140,464 tok/s`, `1.52×` TPS, `16.23%` True Causal MFU, `n=2` spread `0.046%`)** at `4K b=8`, `17,096 tok/s/chip` (`18.04%` True Causal MFU) at `16K b=2`, and `16,512 tok/s/chip` (`1.43×` TPS, **`20.30%` True Causal MFU / `468.4 TFLOPS/chip`**, `n=2` spread `0.048%`) at `32K b=1` (dense causal `SplashAttention` + local 1-block `TpuQSAIndexer` proxy gate). XProf hardware counters (`step8` full step) confirm BF16 MXU rises **`19.68% → 28.34%`** while exposed collectives drop **`30.88% → 8.49%`**.
- **Cloud TPU v5p-16 (`2x2x4`, 16 chips, BF16):** `vllm-torchtpu` Pallas QSA + mixed-batch + `ple_state` reaches **`486.39 tok/s`** cold (`761.97 tok/s` with `30.4K` prefix cache) on `32K/256 c=32` (**`5.58×`** vs. baseline) and **`11,217.59 tok/s`** on `1K/960 c=256` (`90.0%` 5-shot GSM8K, `4/4` Needle). `sglang-torchtpu` Packed PLE + Pallas HC reaches **`20,388.06 tok/s`** on `1K/960 c=512` (`99.8%` linear scaling, **`+81.8%`** vs. vLLM v5p peak, `90.0%` 5-shot GSM8K).

---

## Model, Framework & Hardware

| Component | Details |
|---|---|
| **Model & License** | `Qwen/Qwen4-35B-A3B` — **Apache-2.0** (permissive commercial use, modification, and redistribution; no territorial, revenue, or user-count restrictions) |
| **Architecture & Precision** | 35B total / ~3B active MoE (`40` layers: `30` Gated DeltaNet linear-attention + `10` Query-Sparse Attention selecting top-512 4-token blocks = `2,048` keys/query; `256` routed experts top-8 + `1` shared expert; `4`-stream Hyper-Connections; Layer-2 Per-Layer Embedding); **BF16** (both engines on v5p and v7x) and selective **MoE-only FP8** (`experts,shared_expert` on `vllm-torchtpu` v7x, preserving BF16 PLE/GDN/attention) |
| **Engines (PyTorch/TPU only, pinned digests)** | `vllm-torchtpu`: `vllm/vllm-torchtpu:nightly-20261217-3931756-v0.34.0@sha256:49919dc6469a29679c2892e4f9d0a2909e2c75de5db0ff801964e94e5ea57436`; `sglang-torchtpu`: `lmsysorg/sglang:nightly-dev-tpu-20261230-9f14796@sha256:cf467c50b7467935755bf4794d48b1c4cc60177588c2568a2df936add47b629c` (v7x-16 & v7x-8) and `nightly-dev-tpu-20261225-b502d91@sha256:c43f076ca11f8b89389c02a5a760a3b14253a525fede0c3d86d70747bf18fecd` (v5p-16); **Training:** `TorchTitan` (`torch 2.13.0` + `torch_tpu` + `jax 0.12.0`, `TpuGraphTrainer`, SimpleFSDP, Tokamax GDN, SplashAttention, MegaBlox GMM, custom Pallas 4-Stream HC) |
| **TPU v7x-16 & v7x-8 Topologies** | Cloud TPU **v7x** (`v7x-16`: `2x2x4`, `16` chips / `32` TensorCores across `4` hosts × `4` chips/host, `3,072 GiB` HBM; `v7x-8`: `2x2x2`, `8` chips / `16` TensorCores across `2` hosts × `4` chips/host, `1,536 GiB` HBM; spec sheet: `192 GiB` HBM/chip, `7,380 GB/s` HBM BW/chip, `2,307 TFLOP/s` BF16 & `4,614 TFLOP/s` FP8/chip; XProf `get_device_information` reports `189.48 GiB` usable HBM, `7,372.3 GB/s`, `2,057.5 TFLOP/s` BF16); benchmarked in `16×TP=2`/`4×TP=8` (`v7x-16`) and `8×TP=2`/`2×TP=8` (`v7x-8`) |
| **TPU v5p-16 Topology** | Cloud TPU **v5p** (`2x2x4`, `16` chips across `4` hosts × `4` chips/host, `95.73 GiB` HBM/chip = `1,532 GiB`/slice, `2,764.8 GB/s` HBM BW/chip, `459 TFLOP/s` BF16/chip); benchmarked in `TP=4`, `TP=8`, and `4 × TP=4` |

---

## Main Results: Cloud TPU v7x-16 (16 Chips / 32 TensorCores)

All multi-replicate cells report the `n=3` sequential within-session arithmetic mean (`0` failed requests, `0.0%` cold prefix-cache hit rate across all 5 fleets; raw JSONs in [results/v7x-16/](results/v7x-16/), full programmatically generated matrix in [comparisons/v7x-16-vllm-vs-sglang.md](comparisons/v7x-16-vllm-vs-sglang.md)). Cell format: `output tok/s` (`tok/s/chip`) | `TTFT p50` | `TPOT p50`.

> **Important Comparison Notes:** (1) `vllm 16×TP=2 BF16` ran **before** `ple_state_lax_gather_slice.patch` and `rpa_v3_decode_bkv_cap.patch` (**Pre-PLE/RPA**), so differences against `vllm MoE-FP8 + PLE/RPA` (`+23.2%`) and `sglang Indep BF16` include those two patches; see [APPENDIX.md](APPENDIX.md) for matched single-chip isolations. (2) At `c=2048`/`c=4096`, `sglang` maintains `~10.3 ms` TPOT by capping active batch (`eff_B ≈ 768` = `19%` of `c=4096`), trading off `23.38 s` TTFT p50 (`45.84 s` p99).

### 1. 16-Chip Short-Context Fleet (`<= 2K`, `vllm-torchtpu` vs. `sglang-torchtpu`)

| Workload (`ISL/OSL`, conc.) | `vllm` `16×TP=2` **MoE-FP8 + PLE/RPA** | `vllm` `16×TP=2` **BF16 (Pre-PLE/RPA)** | `sglang` `16×TP=2` **Indep BF16** | Key Comparison |
|---|---:|---:|---:|---|
| `512/256 c=1` (cold) | `152.3` (`9.5/ch`) \| `42.5 ms` \| `6.42 ms` | `118.0` (`7.4/ch`) \| `49.0 ms` \| `8.32 ms` | **`225.5`** (`14.1/ch`) \| **`41.0 ms`** \| **`4.34 ms`** | **SGLang `+48.0%`** vs. patched vLLM MoE-FP8 (`+91.1%` vs. pre-PLE/RPA vLLM BF16) |
| `1K/960 c=512` (cold) | — | `31,310.4` (`1,956.9/ch`) \| `663.8 ms` \| `15.08 ms` | **`58,929.8`** (`3,683.1/ch`) \| `685.1 ms` \| **`7.63 ms`** | **SGLang `+88.2%`** vs. pre-PLE/RPA vLLM BF16 (`1.98×` lower TPOT, matched TTFT) |
| `1K/960 c=1024` (cold) | `64,348.6` (`4,021.8/ch`) \| `1,212.5 ms` \| `14.47 ms` | `45,918.6` (`2,869.9/ch`) \| `890.4 ms` \| `20.55 ms` | **`68,612.1`** (`4,288.3/ch`) \| `1,329.4 ms` \| **`10.68 ms`** | **SGLang `+6.6%`** vs. patched vLLM MoE-FP8 (`1.35×` lower TPOT, similar TTFT) |
| `1K/960 c=2048` (`n=3`) | **`81,207.9`** (`5,075.5/ch`) \| **`2,680.7 ms`** \| `21.95 ms` | `58,805.1` (`3,675.3/ch`) \| `2,915.1 ms` \| `30.84 ms` | `68,072.5` (`4,254.5/ch`) \| `11,493.9 ms` \| **`10.31 ms`** | **vLLM FP8 `+19.3%`** tok/s & **`4.29×` lower TTFT** vs. SGLang; SGLang `2.13×` lower TPOT |
| `1K/960 c=4096` (`n=3`) | **`87,516.2`** (`5,469.8/ch`, peak `88,825.2`) \| **`5,174.4 ms`** \| `39.16 ms` | `71,036.1` (`4,439.8/ch`) \| `5,470.7 ms` \| `50.94 ms` | `74,120.1` (`4,632.5/ch`, peak `74,625.8`) \| `23,377.3 ms` \| **`10.36 ms`** | **vLLM FP8 `+18.1%`** tok/s & **`4.52×` lower TTFT** (`8.95 s` vs. `45.84 s` p99) vs. SGLang; SGLang `3.78×` lower TPOT (`eff_B ≈ 768` vs. `3,427`) |
| **GSM8K `n=200` (1-chip, strict)** | **`94.0%`** *(5-shot, 1-ch PLE+RPA; `4/4` Needle `29K–106.5K` actual)* | `88.5%–92.0%` *(5-shot, 1-ch `TP=2/4/8` BF16; `4/4` Needle `29K–109.1K`)* | **`93.0%`** *(3-shot, 1-ch `bs=128`; `bs=256`/fleet not `lm_eval`'d; global FP8 `89.5%` 3-shot)* | Single-chip evals preserve BF16 quality (note `5-shot` vLLM vs. `3-shot` SGLang protocol) |

![TPU v7x-16 Fleet Scaling](assets/v7x-16/01_v7x16_fleet_scaling_vllm_vs_sglang.png)

### 2. 16-Chip Long-Context Serving (`32K`–`128K`, `vllm-torchtpu`)

| Workload (`ISL/OSL`) | `vllm` `16×TP=2` MoE-FP8 + PLE/RPA (`16` replicas) | `vllm` `4×TP=8` BF16 (`4` replicas) | Comparison |
|---|---:|---:|---|
| `32K/256` low conc. (`c=16` vs. `c=4`) | **`830.5`** (`51.9/ch`) \| `2,957.2 ms` \| **`7.66 ms`** | `309.4` (`19.3/ch`) \| **`1,278.5 ms`** \| `7.86 ms` | `4×TP=8` cuts TTFT **`2.31×`**; `16×TP=2` delivers **`2.68×`** tok/s |
| `32K/256` high conc. (`c=128` vs. `c=32`, `n=3`) | **`1,208.5`** (`75.5/ch`, `154.7K in/s`) \| `13,108.6 ms` \| `53.58 ms` | `583.1` (`36.4/ch`) \| **`4,081.1 ms`** \| **`38.76 ms`** | `16×TP=2` delivers **`2.07×`** tok/s (`99.1%` 16-chip scaling); `4×TP=8` cuts TTFT **`3.21×`** |
| `32K/256` `30.4K` pfx (`c=128` vs. `c=32`, `n=3`) | **`1,125.0`** (`70.3/ch`) \| `9,903.6 ms` \| `32.05 ms` | `813.8` (`50.9/ch`) \| **`1,274.2 ms`** \| **`22.48 ms`** | `4×TP=8` (`g=4`) gains **`+39.6%`** tok/s & cuts TTFT **`3.20×`** vs. cold; `16×TP=2` (`g=16`) dips `-6.9%` vs. cold from `blake2b % 16` replica hash skew |
| `64K/256` (`c=64` vs. `c=16`) | **`393.7`** (`24.6/ch`) \| `23,732.0 ms` \| `68.21 ms` | `206.3` (`12.9/ch`) \| **`10,214.4 ms`** \| **`37.45 ms`** | `16×TP=2` delivers **`1.91×`** tok/s; `4×TP=8` cuts TTFT **`2.32×`** |
| `128K/256` (`c=4`) | — | **`61.4`** (`3.8/ch`) \| **`14,056.7 ms`** \| **`10.18 ms`** | Full `128K` cold serving with `0` failures (`4/4` 1-replica Needle) |

![TPU v7x-16 Long Context & Cross-Gen Comparison](assets/v7x-16/04_v7x16_long_context_and_v5p_vs_v7x.png)

---

## Main Results: Cloud TPU v7x-8 (8 Chips / 16 TensorCores)

All multi-replicate cells report the `n=3` sequential within-session arithmetic mean (`0` failed requests, `0.0%` cold prefix-cache hit rate across all `vllm` fleets; raw JSONs in [results/v7x-8/](results/v7x-8/), full programmatically generated matrix including `DP4` and `2×TP=8` in [comparisons/v7x-8-vllm-vs-sglang.md](comparisons/v7x-8-vllm-vs-sglang.md)). Both `vllm` `8×TP=2` fleets ran with the **exact same PLE + RPA patch stack**, providing an unconfounded pure-BF16 comparison against `sglang` Indep BF16 and a clean MoE-FP8 isolation.

### 1. 8-Chip Short-Context Fleet (`<= 2K`, Unconfounded BF16 & MoE-FP8)

| Workload (`ISL/OSL`, conc.) | `vllm` `8×TP=2` **MoE-FP8 + PLE/RPA** | `vllm` `8×TP=2` **BF16 + PLE/RPA** | `sglang` `8×TP=2` **Indep BF16** | Key Comparison |
|---|---:|---:|---:|---|
| `512/256 c=1` (cold) | `152.6` (`19.1/ch`) \| `43.0 ms` \| `6.41 ms` | `147.2` (`18.4/ch`) \| `45.1 ms` \| `6.64 ms` | **`235.6`** (`29.5/ch`) \| **`40.9 ms`** \| **`4.10 ms`** | **SGLang `+54.5%`** vs. vLLM MoE-FP8 (`+60.1%` vs. matched vLLM BF16) |
| `1K/960 c=512` (cold) | **`32,261.5`** (`4,032.7/ch`) \| `845.4 ms` \| `14.74 ms` | `29,209.1` (`3,651.1/ch`) \| **`840.0 ms`** \| `16.11 ms` | `31,181.7` (`3,897.7/ch`) \| `1,233.2 ms` \| **`10.34 ms`** | **vLLM FP8 `+3.5%`** vs. SGLang; SGLang `+6.8%` vs. vLLM BF16 (`1.56×` lower TPOT) |
| `1K/960 c=1024` (`n=3`) | **`42,646.8`** (`5,330.8/ch`) \| `1,212.8 ms`\* \| `22.29 ms` | `39,903.0` (`4,987.9/ch`) \| **`863.3 ms`** \| `24.03 ms` | `33,354.4` (`4,169.3/ch`) \| `11,936.8 ms` \| **`10.20 ms`** | **Matched vLLM BF16 `+19.6%`** tok/s & **`13.8×` lower TTFT** vs. SGLang; MoE-FP8 `+6.9%` over BF16 |
| `1K/960 c=2048` (`n=3`) | **`49,892.3`** (`6,236.5/ch`, peak `50,050.3`) \| `4,657.0 ms` \| `35.53 ms` | `46,442.8` (`5,805.4/ch`, peak `46,772.6`) \| **`4,651.2 ms`** \| `38.21 ms` | `37,499.5` (`4,687.4/ch`, peak `37,924.1`) \| `22,681.0 ms` \| **`10.30 ms`** | **Matched vLLM BF16 `+23.8%`** tok/s & **`4.88×` lower TTFT** vs. SGLang; **MoE-FP8 `+7.4%`** over BF16 (`eff_B ≈ 386` vs. `1,773`) |
| **Direct 8-Chip Fleet Accuracy** | **`92.0%`** *(5-shot, `max_gen=1024`, GSM8K `n=200`; `4/4` Needle `29.0K–109.1K` actual)* | **`90.5%`** *(5-shot, `max_gen=1024`, GSM8K `n=200`; `4/4` Needle `29.0K–109.1K` actual)* | **`92.5%`** *(3-shot, `max_gen=512`, GSM8K `n=200`)* | Direct fleet evals confirm full quality (`8/8` anti-collapse smoke checks archived on vLLM) |

*\*Run 2 of `vllm` MoE-FP8 `c=1024` had a transient TTFT spike (`[865.6, 1,904.7, 868.0] ms` → `1,212.8 ms` mean; `r1/r3` matched BF16's `863.3 ms`).*

![TPU v7x-8 Unconfounded Fleet Scaling](assets/v7x-8/01_v7x8_fleet_scaling_vllm_vs_sglang.png)

### 2. 8-Chip Long-Context Serving (`32K`–`128K`, `vllm-torchtpu`) & `least_inflight` Prefix Caching

| Workload (`ISL/OSL`) | `vllm` `8×TP=2` MoE-FP8 + PLE/RPA | `vllm` `8×TP=2` BF16 + PLE/RPA | `vllm` `2×TP=8` BF16 (`2` replicas) | Comparison |
|---|---:|---:|---:|---|
| `32K/256` low conc. (`c=8` vs. `c=2`) | **`414.4`** (`51.8/ch`) \| `2,958.2 ms` \| **`7.66 ms`** | `411.2` (`51.4/ch`) \| `2,954.9 ms` \| `7.87 ms` | `155.7` (`19.5/ch`) \| **`1,281.6 ms`** \| `7.86 ms` | `2×TP=8` cuts 32K TTFT **`2.31×`**; `8×TP=2` delivers **`2.66×`** tok/s |
| `32K/256` cold high conc. (`c=64` vs. `c=16`, `n=3`) | **`607.1`** (`75.9/ch`, `77.7K in/s`) \| `8,828.7 ms` \| `70.10 ms` | `605.8` (`75.7/ch`) \| `8,782.9 ms` \| `70.37 ms` | `291.3` (`36.4/ch`) \| **`3,961.1 ms`** \| **`39.30 ms`** | `8×TP=2` delivers **`2.08×`** tok/s (`99.5%` per-chip parity vs. `v7x-16`); FP8 & BF16 tie (`+0.2%`) |
| `32K/256` `30.4K` pfx (`c=64` vs. `c=16`, `g=1`, `n=3`) | **`1,519.4`** (`189.9/ch`) \| `3,033.7 ms` \| `19.52 ms` | `1,505.5` (`188.2/ch`) \| `3,047.0 ms` \| `19.92 ms` | `637.5` (`79.7/ch`) \| **`1,338.0 ms`** \| **`16.93 ms`** | **`least_inflight` unlocks `2.50×`** over cold (`76.97%` hit, `2.91×` lower TTFT) on `8×TP=2` and **`2.19×`** (`82.01%` hit) on `2×TP=8` |
| `64K/256` (`c=32` vs. `c=8`) | **`197.1`** (`24.6/ch`) \| `23,254.3 ms` \| `70.52 ms` | `196.9` (`24.6/ch`) \| `23,227.8 ms` \| `70.76 ms` | `103.1` (`12.9/ch`) \| **`10,230.9 ms`** \| **`37.47 ms`** | `8×TP=2` delivers **`1.91×`** tok/s; `2×TP=8` cuts TTFT **`2.27×`** |
| `128K/256` (`c=2`) | — | — | **`30.6`** (`3.8/ch`) \| **`14,087.5 ms`** \| **`10.18 ms`** | Full `128K` cold serving with `0` failures |

![TPU v7x-8 32K Prefix Caching & Cross-Topology Scaling](assets/v7x-8/03_v7x8_long_context_and_cross_topology_scaling.png)

### 3. 8-Chip TorchTitan Training (`torch_tpu`, `SimpleFSDP` on 16 TensorCores)

All 29 completed training runs (plus the `64K tok/TC` OOM ceiling run) execute `Qwen4-35B-A3B` (`40` layers: `30` Tokamax GDN + `10` dense causal `SplashAttention` layers with a local 1-block `TpuQSAIndexer` proxy residual gate — not top-512 block-sparse QSA; `256` top-8 MoE experts + `1` shared expert; `4`-stream Hyper-Connections; `20.48B`-param row-sharded Layer-2 PLE; `248,320` vocab Fused Linear Cross-Entropy) for 20 steps on TPU v7x-8 ([results/v7x-8/training/training_summary.json](results/v7x-8/training/training_summary.json)).

> **Precision, FLOPs & Memory Accounting:**
> 1. **True Causal MFU vs. Raw TorchTitan Log MFU:** Reported MFU and TFLOPS/chip use True Causal Dense-QSA FLOPs (`20.313 + 245,760 × S / 1e9` GFLOP/tok = `21.320` at `4K`, `24.340` at `16K`, `28.366` at `32K` against `2,307 TF/chip` peak BF16). Archived pre-fix logs used TorchTitan's inherited `Qwen35Model.Config.get_nparams_and_flops()`, which billed the frozen `1.280B` local `ple_table` gather shard (`+7.680 GFLOP/tok`) and non-causal `2×` attention FLOPs (`14.97%–31.50%` raw log MFU); fixed in `training/torchtitan/experiments/tpu/qwen4/modules.py`.
> 2. **FP32 Master Weights/AdamW vs. BF16 Weights/AdamW:** Standard mixed precision (`dtype="float32"`, `32.68 GiB/TC` AdamW HBM) and pure-BF16 parameter/optimizer precision (`dtype="bfloat16"`, `moment_dtype="parameter"`, `16.35 GiB/TC` AdamW HBM) are separated explicitly below. Restoring FP32 master/AdamW (`+16.33 GiB/TC`) fits cleanly at `32K tok/TC` with `Full-AC` (`16,874 tok/s/chip`) but exceeds `94.74 GiB/TC` under `32K tok/TC` `SAC` (`83.89 + 16.33 = 100.22 GiB/TC`).
> 3. **Stack vs. Total Peak HBM:** TorchTitan's logged `memory` reports XLA `stack_reservation_gib`; XProf `get_memory_profile` measures full peak HBM (`heap + stack`) at **`70.73 GiB/TC`** (`50.38 + 20.35`, `74.7%`) for Baseline and **`83.89 GiB/TC`** (`49.69 + 34.19`, `88.6%`, `10.85 GiB/TC` free) for `16K b=2`.

| Optimization Stage (`EP=1`) | Master / Reduce | Microbatch (`Tok/TC`) | AC / `LPE` | Tok/s / Chip (`8-Chip Total`) | True Causal MFU (`TF/Chip`) | Step Time | Log Mem (`stack`) | vs. Baseline TPS |
|---|---|---|---|---:|---:|---:|---:|---|
| Baseline (`FP32-red`, Eager HC) | `FP32` / `FP32` | `4K × b=4` (`16K`) | `SAC` / `2` | `11,540` (`92,320`) | `10.66%` (`246.0`) | `2.84 s` | `20.35 GiB` | `1.00×` *(reference)* |
| + BF16 FSDP Reduce (unconfounded) | `FP32` / `BF16` | `4K × b=4` (`16K`) | `SAC` / `2` | `13,052` (`104,416`) | `12.06%` (`278.3`) | `2.51 s` | `16.95 GiB` | `1.13×` (`+13.1%`, `97%` of Step-2 gain) |
| + PLE Fix + Custom Pallas 4-Stream HC | `FP32` / `BF16` | `4K × b=4` (`16K`) | `SAC` / `2` | **`13,808` (`110,464`)** | `12.76%` (`294.4`) | `2.37 s` | `15.05 GiB` | **`1.20×`** (`+19.7%` fixed-`4K`, FP32 AdamW) |
| + `32K tok/TC` Batch (`Full-AC`, `LPE=4`) | `FP32` / `BF16` | `4K × b=8` (`32K`) | `Full` / `4` | **`16,874` (`134,992`)** | `15.59%` (`359.7`) | `3.88 s` | `42.19 GiB` | **`1.46×`** *(peak FP32-master throughput)* |
| BF16 Weights/AdamW + BF16-red | `BF16` / `BF16` | `4K × b=4` (`16K`) | `SAC` / `2` | `13,094` (`104,752`) | `12.10%` (`279.2`) | `2.50 s` | `17.04 GiB` | `1.13×` *(AdamW HBM `32.68→16.35 GiB`)* |
| + PLE Fix + Pallas HC (BF16 AdamW) | `BF16` / `BF16` | `4K × b=4` (`16K`) | `SAC` / `2` | `13,786` (`110,288`) | `12.74%` (`293.9`) | `2.38 s` | `14.98 GiB` | `1.19×` (`+3.95%` vs. PLE-fix-only `13,262`) |
| **+ `32K tok/TC` `SAC` & `LPE=4` (`4K b=8`)** | **`BF16` / `BF16`** | **`4K × b=8` (`32K`)** | **`SAC` / `4`** | **`17,558` (`140,464`)** | `16.23%` (`374.3`) | **`3.73 s`** | `35.82 GiB` | **`1.52×`** *(peak `4K` TPS; `n=2` `0.046%`)* |
| Long-Context `16K × b=2` (Dense QSA) | `BF16` / `BF16` | `16K × b=2` (`32K`) | `SAC` / `4` | `17,096` (`136,768`) | `18.04%` (`416.1`) | `3.83 s` | `34.19 GiB` | `1.48×` *(XProf `step8` HW MXU `28.34%`)* |
| **Long-Context `32K × b=1` (Dense QSA)** | **`BF16` / `BF16`** | **`32K × b=1` (`32K`)** | **`SAC` / `4`** | `16,512` (`132,096`) | **`20.30%` (`468.4`)** | `3.97 s` | `34.63 GiB` | `1.43×` TPS / **`1.90×` causal MFU**\* (`n=2` `0.048%`) |

*\*At `32K b=1`, token throughput is `-6.0%` below `4K b=8` (`16,512` vs. `17,558 tok/s/chip`); the `1.90×` causal MFU ratio over `4K` baseline reflects `1.43×` throughput × `1.33×` dense causal quadratic attention FLOPs (`28.37` vs. `21.32 GFLOP/tok`).*

![Qwen4-35B-A3B TorchTitan Training Optimization Progression](assets/qwen4_training_mfu_progression.png)

*Real Hugging Face HC Submodule Parity:* Loading the Layer-0 attention Hyper-Connection weights (`model.language_model.layers.0.attn_hyper_connection.*`, 4 of 1,466 safetensors tensors: `w_norm`, `w_down`, `w_up`, `w_inject`; reproduced live on TPU v7x via [training/scripts/test_hf_checkpoint_parity.py](training/scripts/test_hf_checkpoint_parity.py)) directly from `Qwen/Qwen4-35B-A3B` matches eager PyTorch (`loss = 1.515924` vs. `1.515931`, `fwd_mixed_rel_l2 = 0.00315`, `dx_rel_l2 = 0.00307`, `dw_up_rel_l2 = 0.00210`; [results/v7x-8/training/parity/](results/v7x-8/training/parity/)). See [APPENDIX.md](APPENDIX.md) for all 29 completed runs (including `EP=4/8`, online FP8 experts, trainable FSDP-sharded PLE, and the archived `64K tok/TC` OOM log) and Baseline vs. Champion XProf breakdowns.

---

## Main Results: Cloud TPU v5p-16 (16 Chips, BF16)

### 1. `vllm-torchtpu` — Short & Long Context (`512` through `128K`, `TP=4` & `4 × TP=4`)

All comparisons are measured in BF16 against the initial `vllm-torchtpu` baseline (`0` failed requests; raw JSONs in [results/v5p-16/vllm-torchtpu/](results/v5p-16/vllm-torchtpu/)). Independent-host replicate spread (`n=3` hosts): `0.06%` on `32K/256 c=1`, `0.10%` on `32K/256 c=8`, and `1.55%` on `1K/960 c=64`.

| Topology & Workload (`ISL/OSL`, conc.) | Baseline (Cold / PC) | Optimized (Pallas QSA + Mixed-Batch + `ple_state`) | Improvement vs. Baseline |
|---|---:|---:|---|
| `TP=4` `512/256 c=1` (cold) | `96.25 tok/s` \| `61.6 ms` \| `10.19 ms` | **`128.56 tok/s`** \| `57.4 ms` \| **`7.58 ms`** | **`+33.6%` tok/s**, **`-25.6%` TPOT** |
| `TP=4` `1K/960 c=64` (cold) | `2,552.14 tok/s` \| `1,092.8 ms` \| `24.25 ms` | **`2,843.19 tok/s`** (`710.8/ch`) \| `1,066.2 ms` \| **`21.26 ms`** | **`+11.4%` tok/s** |
| `TP=4` `32K/256 c=1` (cold) | `18.42 tok/s` \| `10,202 ms` \| `14.49 ms` | **`65.22 tok/s`** \| **`1,716 ms`** \| **`8.66 ms`** | **`3.54×` tok/s**, **`5.95×` lower TTFT**, **`-40.2%` TPOT** |
| `TP=4` `32K/256 c=8` (cold) | `21.82 tok/s` \| `23,443 ms` \| `276.4 ms` | **`121.67 tok/s`** \| **`6,319 ms`** \| **`40.92 ms`** | **`5.58×` tok/s**, **`3.71×` lower TTFT**, **`6.75×` lower TPOT** |
| `TP=4` `32K/256 c=8` (`30.4K` pfx, `82.8%` hit) | `78.50 tok/s` \| `8,876 ms` \| `46.83 ms` | **`336.26 tok/s`** \| **`1,640 ms`** \| **`14.53 ms`** | **`4.28×` vs. PC baseline** (**`15.4×`** vs. cold) |
| `TP=4` `64K/256 c=1` (cold) | `9.57 tok/s` \| `22,637 ms` \| `16.17 ms` | **`37.16 tok/s`** \| **`4,522 ms`** \| **`9.28 ms`** | **`3.88×` tok/s**, **`5.01×` lower TTFT**, **`-42.6%` TPOT** |
| `TP=4` `128K/256 c=1` (cold) | `4.74 tok/s` \| `49,180 ms` \| `18.81 ms` | **`16.59 tok/s`** \| **`12,765 ms`** \| **`10.45 ms`** | **`3.50×` tok/s**, **`3.85×` lower TTFT**, **`-44.4%` TPOT** |
| `4 × TP=4` `32K/256 c=32` (cold, 16 chips) | `87.21 tok/s` \| `23,463 ms` \| `276.5 ms` | **`486.39 tok/s`** (`62.3K in/s`) \| **`6,300 ms`** \| **`42.47 ms`** | **`5.58×` tok/s** (`99.9%` linear scaling) |
| `4 × TP=4` `32K/256 c=32` (`30.4K` pfx `g=16`, 16 chips) | `87.21 tok/s` (cold) \| `23,463 ms` \| `276.5 ms` | **`761.97 tok/s`** (`97.6K in/s`) \| **`2,075 ms`** \| **`21.20 ms`** | **`8.74×` vs. cold baseline** |
| `4 × TP=4` `1K/960 c=256` (cold, 16 chips) | `10,140.08 tok/s` \| `828.7 ms` \| `24.06 ms` | **`11,217.59 tok/s`** (`701.1/ch`) \| `967.3 ms` \| **`21.59 ms`** | **`+10.6%` tok/s** (`98.6%` scaling) |

### 2. `vllm-torchtpu` vs. `sglang-torchtpu` on TPU v5p-16 (`<= 2K`, BF16)

| Topology & Workload | `vllm-torchtpu` Optimized | `sglang-torchtpu` Optimized | Comparison |
|---|---:|---:|---|
| `TP=4` `512/256 c=1` (cold) | **`128.56 tok/s`** (`57.4 ms` / **`7.58 ms`**) | `108.21 tok/s` (`61.5 ms` / `9.10 ms`) | **vLLM `+18.8%`**, `-16.7%` TPOT |
| `TP=4` `1K/960 c=64` (cold) | `2,843.19 tok/s` (`710.8/ch`) | **`3,782.84 tok/s` (`945.7/ch`)** | **SGLang `+33.0%`** |
| `TP=4` `1K/960 c=128` (cold) | N/A (`max_num_seqs=64`) | **`5,108.87 tok/s` (`1,277.2/ch`)** | **SGLang `+79.7%`** vs. vLLM `c=64` peak |
| `4 × TP=4` `1K/256 c=256` (16 chips) | `8,527.88 tok/s` (**`804.2 ms`** / `26.23 ms`) | **`10,342.48 tok/s`** (`967.0 ms` / **`20.20 ms`**) | **SGLang `+21.3%`** |
| `4 × TP=4` `1K/960` Peak (16 chips) | `11,217.59 tok/s` (`701.1/ch`, `c=256`) | **`20,388.06 tok/s` (`1,274.3/ch`, `c=512`)** | **SGLang `+81.8%`** (`99.8%` linear scaling) |

![vLLM Long-Context Scaling (v5p)](assets/01_vllm_long_context_scaling.png)

---

## How to Reproduce

### 1. Cloud TPU v7x-16 (`16 × TP=2/EP=2`) & Cloud TPU v7x-8 (`8 × TP=2/EP=2`) — 4 Independent Replicas per Host

Use [manifests/v7x-16/](manifests/v7x-16/) (`4` hosts × `4` replicas = `16` chips) or [manifests/v7x-8/](manifests/v7x-8/) (`2` hosts × `4` replicas = `8` chips); the per-replica server commands below are identical on both topologies (for pure BF16 `vllm-torchtpu`, omit `QUANTIZE_ON_LOAD_PREFIXES` and `MOE_REQUANTIZE_WEIGHT_DTYPE`).

**`vllm-torchtpu` (MoE-only FP8 + Zero-Copy Pallas QSA + PLE + RPA Opt, up to `128K`):**
```bash
REPO_DIR=/path/to/qwen4-35b-a3b-torchtpu
cd /workspace/vllm-torchtpu/src
for p in tpu_pallas_qsa.patch tpu_pallas_qsa_mixed_batch.patch \
         tpu_pallas_qsa_general_heads.patch tpu_pallas_qsa_subpage_compact.patch \
         ple_state_lax_gather_slice.patch rpa_v3_decode_bkv_cap.patch; do
  patch -p1 < "$REPO_DIR/patches/$p"
done

# Isolate each host from multi-host slice env before launching per-chip replicas r in {0,1,2,3}
unset MEGASCALE_COORDINATOR_ADDRESS MEGASCALE_NUM_SLICES MEGASCALE_SLICE_ID \
      TPU_PROCESS_ADDRESSES TORCH_TPU_TOPOLOGY
export TPU_WORKER_HOSTNAMES=localhost TPU_WORKER_ID=0

# Per-chip replica r in {0,1,2,3} on each host (4 hosts on v7x-16; 2 hosts on v7x-8; VLLM_TPU_DEVICE_ORDER="0,1" .. "6,7")
ALLOW_MULTIPLE_LIBTPU_LOAD=1 TPU_HOST_BOUNDS=1,1,1 TPU_CHIPS_PER_HOST_BOUNDS=1,1,1 TPU_TOPOLOGY=1x1x1 \
  VLLM_TPU_DEVICE_ORDER="0,1" MASTER_ADDR=127.0.0.1 MASTER_PORT=29501 \
  TORCH_TPU_SLICEBUILDER_ADDRESSES="localhost:29601,localhost:29602" \
  QUANTIZE_ON_LOAD_PREFIXES="experts,shared_expert" MOE_REQUANTIZE_WEIGHT_DTYPE="float8_e4m3fn" \
  VLLM_TPU_RPA_DECODE_MAX_BKV=2176 TPU_MOE_SKIP_PADDED_TOKENS=1 TPU_ENABLE_GDN_DYNAMIC_TILING=1 \
  vllm serve /models/models/Qwen/Qwen4-35B-A3B --served-model-name Qwen/Qwen4-35B-A3B \
    --host 0.0.0.0 --port 8001 --tensor-parallel-size 2 --enable-expert-parallel --enable-hc-sp \
    --max-model-len 131072 --max-num-seqs 256 --max-num-batched-tokens 8192 \
    --gpu-memory-utilization 0.85 --kv-cache-dtype auto --block-size 512 \
    --enable-prefix-caching --safetensors-load-strategy prefetch --trust-remote-code
```

**`sglang-torchtpu` (BF16 + Packed PLE + Pallas HC + XProf Opt, `<= 2K`):**
```bash
REPO_DIR=/path/to/qwen4-35b-a3b-torchtpu
cd /sgl-workspace/sglang
patch -p1 < "$REPO_DIR/patches/sglang_iter5_ragged_gather_and_packed_ple.patch"
patch -p1 < "$REPO_DIR/patches/sglang_iter6_pallas_hc.patch"
cp "$REPO_DIR/patches/sglang_iter6_hc_kernel.py" sglang_tpu/kernels/hc_gated_residual.py
cp "$REPO_DIR/patches/sglang_iter6_hc_op.py" sglang_tpu/hc_gated_residual.py

# Isolate each host from multi-host slice env before launching per-chip replicas r in {0,1,2,3}
unset MEGASCALE_COORDINATOR_ADDRESS MEGASCALE_NUM_SLICES MEGASCALE_SLICE_ID \
      TPU_PROCESS_ADDRESSES TORCH_TPU_TOPOLOGY SGLANG_TPU_VL_TEXT_ONLY_EXTEND
export TPU_WORKER_HOSTNAMES=localhost TPU_WORKER_ID=0

# Per-chip replica r in {0,1,2,3} on each host (4 hosts on v7x-16; 2 hosts on v7x-8; --base-gpu-id 0,2,4,6; ports 30001..30004)
SGLANG_PLATFORM=tpu_oot SGLANG_TPU_PD_COLOCATED=1 ALLOW_MULTIPLE_LIBTPU_LOAD=1 \
  SGLANG_TPU_VIT_PRECOMPILE_SIZES="" \
  TPU_HOST_BOUNDS=1,1,1 TPU_CHIPS_PER_HOST_BOUNDS=1,1,1 TPU_TOPOLOGY=1x1x1 TPU_SKIP_MDS_QUERY=true \
  MASTER_ADDR=127.0.0.1 MASTER_PORT=29511 TORCH_TPU_SLICEBUILDER_ADDRESSES="localhost:29601,localhost:29602" \
  SGLANG_TPU_PADDED_LOGITS_SAMPLING=1 SGLANG_TPU_FUSED_MOE_SC_GATHER_MIN_ROWS=1024 \
  SGLANG_TPU_FUSED_MOE_PERMUTE_DENSE_THRESHOLD=1024 LIBTPU_INIT_ARGS="--xla_tpu_dvfs_p_state=7" \
  python3 -m sglang.launch_server --model-path /models/models/Qwen/Qwen4-35B-A3B \
    --served-model-name Qwen/Qwen4-35B-A3B --device tpu --dtype bfloat16 --trust-remote-code \
    --language-model-only --tp-size 2 --ep-size 2 --base-gpu-id 0 --host 0.0.0.0 --port 30001 \
    --dist-init-addr 127.0.0.1:10011 --context-length 2048 --chunked-prefill-size 2048 \
    --max-prefill-tokens 2048 --max-running-requests 256 --mem-fraction-static 0.76 \
    --enable-torch-compile --tpu-compile-tracer direct --use-spmd-compile \
    --tpu-compile-tokens 512 1024 2048 --tpu-compile-bs 1 2 4 8 16 32 64 128 256 \
    --torch-compile-max-bs 256 --grammar-backend none --enable-metrics --admin-api-key <ADMIN_KEY>
```

### 2. Cloud TPU v5p-16 (`TP=4` & `4 × TP=4`) & Chart Regeneration

```bash
# TPU v5p-16 single-host launchers (see manifests/v5p-16/ and scripts/)
PREFIX_CACHING=1 MAX_MODEL_LEN=131072 MAX_NUM_SEQS=64 ./scripts/launch_vllm_single_host.sh
MAX_MODEL_LEN=2048 MAX_RUNNING_REQS=128 MEM_FRACTION_STATIC=0.65 PREFIX_CACHING=1 ./scripts/launch_sglang_single_host.sh

# Regenerate programmatic comparison tables & PNG charts directly from raw JSONs
python3 scripts/generate_comparison_v7x16.py
python3 scripts/generate_comparison_v7x8.py
uv run --with matplotlib --with numpy python3 scripts/generate_charts_v7x16.py
uv run --with matplotlib --with numpy python3 scripts/generate_charts_v7x8.py
uv run --with matplotlib --with numpy python3 scripts/generate_charts.py
```

### 3. Cloud TPU v7x-8 TorchTitan Training (`2` Hosts × `8` TensorCores)

```bash
# Apply TorchTitan TPU patches and install the Qwen4-35B-A3B training module & custom Pallas HC kernel
cd "$TORCHTITAN_DIR"
git apply "$REPO_DIR/training/torchtitan_tpu.patch"
cp -r "$REPO_DIR/training/torchtitan/experiments/tpu/"* torchtitan/experiments/tpu/

# Run on both TPU v7x-8 hosts (TPU_WORKER_ID=0 on host 0, TPU_WORKER_ID=1 on host 1)
TORCHTITAN_DIR="$TORCHTITAN_DIR" MASTER_ADDR="<worker-0-ip>" MASTER_PORT=29510 \
  "$REPO_DIR/training/scripts/run_training.sh" qwen4_35b_a3b_champ_32k_seq_b1 20

# Regenerate training summary JSON and charts from training logs
uv run --with matplotlib --with numpy python3 "$REPO_DIR/training/scripts/summarize_and_plot_training.py"
```

---

## Detailed Comparisons, Optimization Appendix & Raw Artifacts

- **Cloud TPU v7x-8 TorchTitan training:** [training/](training/) | **Summary, parity, roofline & XProf reports:** [results/v7x-8/training/](results/v7x-8/training/) | **Charts:** [assets/qwen4_training_mfu_progression.png](assets/qwen4_training_mfu_progression.png), [assets/qwen4_training_ablation_matrix.png](assets/qwen4_training_ablation_matrix.png)

- **Cloud TPU v7x-16 full comparison:** [comparisons/v7x-16-vllm-vs-sglang.md](comparisons/v7x-16-vllm-vs-sglang.md) | **Charts:** [assets/v7x-16/](assets/v7x-16/) | **Raw JSONs & XProf/Roofline:** [results/v7x-16/](results/v7x-16/)
- **Cloud TPU v7x-8 full comparison:** [comparisons/v7x-8-vllm-vs-sglang.md](comparisons/v7x-8-vllm-vs-sglang.md) | **Charts:** [assets/v7x-8/](assets/v7x-8/) | **Raw JSONs:** [results/v7x-8/](results/v7x-8/)
- **Cloud TPU v5p-16 full comparison:** [comparisons/v5p-16-vllm-vs-sglang.md](comparisons/v5p-16-vllm-vs-sglang.md) | **Long-context & prefix caching:** [comparisons/prefix-caching-and-long-context.md](comparisons/prefix-caching-and-long-context.md) | **Raw JSONs:** [results/v5p-16/](results/v5p-16/)
- **Complete optimization log (what worked, what did not work, XProf breakdowns, custom Pallas kernels, accuracy evals, caveats):** [APPENDIX.md](APPENDIX.md)
- **Patches:** [patches/](patches/) | **Sanitized GKE manifests:** [manifests/](manifests/)
