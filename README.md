# Qwen4-35B-A3B on Cloud TPU (PyTorch/TPU)

End-to-end **PyTorch/TPU (`torch_tpu`)** serving benchmarks, XProf diagnostics, analytic roofline modeling, and custom Pallas kernel optimizations for **`Qwen/Qwen4-35B-A3B`** using **`vllm-torchtpu`** and **`sglang-torchtpu`** on **Cloud TPU v7x-16** and **Cloud TPU v5p-16**.

- **Cloud TPU v7x-16 (`2x2x4`, 16 chips / 32 TensorCores):**
  - **`vllm-torchtpu` (up to `128K` context, `16 × TP=2/EP=2` MoE-FP8 + PLE/RPA & Pre-PLE/RPA BF16, `4 × TP=8/EP=8` BF16):** Combining zero-copy sub-page Pallas Query-Sparse Attention (QSA), Layer-2 `ple_state` `lax.gather` slicing, `RPAd` decode `bkv` capping (`-85.8%` `RPAd` latency, `-92.4%` VREG spills), and selective MoE-only on-load FP8 (`QUANTIZE_ON_LOAD_PREFIXES="experts,shared_expert"`, keeping PLE/GDN/attention in BF16) reaches **`88,825.2 tok/s`** peak (**`87,516.2 tok/s`** `n=3` within-session mean, `5,469.8 tok/s/chip`, `TTFT p50 = 5.17 s`, `TPOT p50 = 39.16 ms`) at `1K/960 c=4096` — **`7.80×`** vs. TPU v5p-16 BF16 (`11,217.6 tok/s`) and **`+23.2%`** vs. the **pre-PLE/RPA** TPU v7x-16 BF16 fleet (`71,036.1 tok/s`; combined MoE-FP8 + PLE/RPA gain). At `32K` long context, `16 × TP=2` MoE-FP8 reaches **`1,208.5 tok/s`** (`154.7K` input tok/s, `n=3` spread `0.06%`, **`11.3×` per-chip** vs. `TP=8` BF16 baseline; `11.4×` on 1 chip), while `4 × TP=8` BF16 cuts `32K` TTFT to **`1.28 s`** (`c=4`) and serves `128K` in `14.06 s` TTFT (`10.18 ms` TPOT). Single-chip (`TP=2`) accuracy matches or exceeds baseline: **`94.0%`** 5-shot GSM8K (`n=200`, vs. `90.0%` `TP=8` BF16 baseline) and **`4/4` (`100%`)** Needle-in-a-Haystack (`29.0K–106.5K` actual prompt tokens).
  - **`sglang-torchtpu` (`<= 2K` context, `16 × TP=2/EP=2` independent BF16):** Stacking Packed `O(T*C)` PLE conv1d (`-12.53 GiB` peak HBM), Megacore Pallas Hyper-Connections (`-73.9%` HC decode time), SparseCore small-batch bypass, and 16 independent per-chip replicas (`SGLANG_TPU_PD_COLOCATED=1`, eliminating single-session `--dp-size 4` libtpu barrier serialization) raises 16-chip BF16 throughput `+32.7%` at `c=2048` (`51,297.0 → 68,072.5 tok/s`) and reaches **`74,625.8 tok/s`** peak (**`74,120.1 tok/s`** `n=3` within-session mean, `4,632.5 tok/s/chip`) at `1K/960 c=4096`. At `c=1`, `sglang` BF16 delivers **`225.5 tok/s`** (`4.34 ms` TPOT, **`+48.0%`** vs. fully-patched `vllm` MoE-FP8 `152.3 tok/s`) and at `c=1024` delivers **`68,612.1 tok/s`** (`+6.6%` vs. `vllm` MoE-FP8). At `c=4096`, `sglang` holds `TPOT p50 = 10.36 ms` by capping active batch at `eff_B ≈ 768` (`19%` of `c=4096`, `~48`/replica), shifting queueing into **`TTFT p50 = 23.38 s` (`p99 = 45.84 s`, `e2e p99 = 51.86 s`)** vs. `vllm` MoE-FP8's `TTFT p50 = 5.17 s` (`p99 = 8.95 s`, `e2e p99 = 44.58 s`). Single-chip `bs=128` BF16 achieves **`93.0%`** 3-shot GSM8K (`n=200`).
- **Cloud TPU v5p-16 (`2x2x4`, 16 chips, BF16):** `vllm-torchtpu` Pallas QSA + mixed-batch + `ple_state` reaches **`486.39 tok/s`** cold (`761.97 tok/s` with `30.4K` prefix cache) on `32K/256 c=32` (**`5.58×`** vs. baseline) and **`11,217.59 tok/s`** on `1K/960 c=256` (`90.0%` 5-shot GSM8K, `4/4` Needle). `sglang-torchtpu` Packed PLE + Pallas HC reaches **`20,388.06 tok/s`** on `1K/960 c=512` (`99.8%` linear scaling, **`+81.8%`** vs. vLLM v5p peak, `90.0%` 5-shot GSM8K).

---

## Model, Framework & Hardware

| Component | Details |
|---|---|
| **Model & License** | `Qwen/Qwen4-35B-A3B` — **Apache-2.0** (permissive commercial use, modification, and redistribution; no territorial, revenue, or user-count restrictions) |
| **Architecture & Precision** | 35B total / ~3B active MoE (`40` layers: `30` Gated DeltaNet linear-attention + `10` Query-Sparse Attention selecting top-512 4-token blocks = `2,048` keys/query; `256` routed experts top-8 + `1` shared expert; `4`-stream Hyper-Connections; Layer-2 Per-Layer Embedding); **BF16** (both engines on v5p and v7x) and selective **MoE-only FP8** (`experts,shared_expert` on `vllm-torchtpu` v7x, preserving BF16 PLE/GDN/attention) |
| **Engines (PyTorch/TPU only, pinned digests)** | `vllm-torchtpu`: `vllm/vllm-torchtpu:nightly-20261217-3931756-v0.34.0@sha256:49919dc6469a29679c2892e4f9d0a2909e2c75de5db0ff801964e94e5ea57436`; `sglang-torchtpu`: `lmsysorg/sglang:nightly-dev-tpu-20261230-9f14796@sha256:cf467c50b7467935755bf4794d48b1c4cc60177588c2568a2df936add47b629c` (v7x-16) and `nightly-dev-tpu-20261225-b502d91@sha256:c43f076ca11f8b89389c02a5a760a3b14253a525fede0c3d86d70747bf18fecd` (v5p-16) |
| **TPU v7x-16 Topology** | Cloud TPU **v7x** (`2x2x4`, `16` physical chips / `32` TensorCores across `4` hosts × `4` chips/host; spec sheet: `192 GiB` HBM/chip = `3,072 GiB`/slice, `7,380 GB/s` HBM BW/chip, `2,307 TFLOP/s` BF16 & `4,614 TFLOP/s` FP8/chip; XProf `get_device_information` reports `189.48 GiB` usable HBM, `7,372.3 GB/s`, `2,057.5 TFLOP/s` BF16); benchmarked in `16 × TP=2/EP=2` and `4 × TP=8/EP=8` |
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

### 1. Cloud TPU v7x-16 (`16 × TP=2/EP=2` — 4 Independent Replicas per Host)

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

# Per-chip replica r in {0,1,2,3} on each of the 4 hosts (VLLM_TPU_DEVICE_ORDER="0,1" .. "6,7")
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

# Per-chip replica r in {0,1,2,3} on each of the 4 hosts (--base-gpu-id 0,2,4,6; ports 30001..30004)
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
uv run --with matplotlib --with numpy python3 scripts/generate_charts_v7x16.py
uv run --with matplotlib --with numpy python3 scripts/generate_charts.py
```

---

## Detailed Comparisons, Optimization Appendix & Raw Artifacts

- **Cloud TPU v7x-16 full comparison:** [comparisons/v7x-16-vllm-vs-sglang.md](comparisons/v7x-16-vllm-vs-sglang.md) | **Charts:** [assets/v7x-16/](assets/v7x-16/) | **Raw JSONs & XProf/Roofline:** [results/v7x-16/](results/v7x-16/)
- **Cloud TPU v5p-16 full comparison:** [comparisons/v5p-16-vllm-vs-sglang.md](comparisons/v5p-16-vllm-vs-sglang.md) | **Long-context & prefix caching:** [comparisons/prefix-caching-and-long-context.md](comparisons/prefix-caching-and-long-context.md) | **Raw JSONs:** [results/v5p-16/](results/v5p-16/)
- **Complete optimization log (what worked, what did not work, XProf breakdowns, custom Pallas kernels, accuracy evals, caveats):** [APPENDIX.md](APPENDIX.md)
- **Patches:** [patches/](patches/) | **Sanitized GKE manifests:** [manifests/](manifests/)
