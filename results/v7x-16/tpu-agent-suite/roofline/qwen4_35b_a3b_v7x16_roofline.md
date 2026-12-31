# Analytic Cloud TPU v7x-16 (Ironwood) Roofline Report: `Qwen/Qwen4-35B-A3B`

**Provenance:** Every roofline number in this report is **modelled** from exact tensor shapes (`docs/qwen4-35b-a3b-config.json` and `qwen4_exp` / `sglang_targets` source), Cloud TPU v7x hardware specifications from `tpu-knowledge-base` (`hw/v7x/overview.md`, `vpu.md`), and `cost_estimator/collective.py` (`kernel_efficiency = 1.0`, within-op compute/HBM overlap, fully exposed collectives). No accelerator was touched.

## Executive Summary

On a 16-chip Cloud TPU **`tpu7x-16`** (`2x2x4` = 4 `tpu7x-standard-4t` hosts × 4 chips = **32 logical TensorCore devices**, **3,072 GiB** total HBM at **96 GiB/TC**, **118.08 TB/s** aggregate HBM BW at **3,690 GB/s/TC**, **36.91 PFLOP/s** BF16 and **73.82 PFLOP/s** native FP8 MXU, **600 GB/s** one-way intra-chip D2D, **1,200 GB/s** bidi ICI/chip over 6 links on a 3D mesh **without OCS wraparound**), serving **`Qwen/Qwen4-35B-A3B`** (`35.04B` backbone + `0.85B` built-in 1-layer full-attention MTP head = **`66.85 GiB` BF16 / `34.44 GiB` W8A8 FP8**, plus a **`20.48B`-element Layer-2 PLE N-gram table = `38.15 GiB` BF16 / `19.07 GiB` FP8**) exhibits three distinct Speed-of-Light (SoL) regimes driven by dual-chiplet D2D geometry and `256×256` MXU sizing:

1. **Balanced High-Throughput Serving Champion (`1K/960 @ c=512`): `4 × (DP=4/TP=2/EP=8 + D2D-SP)`** (4 independent single-host islands, `16` DP replicas total, intra-chip **600 GB/s D2D `TP=2`**, **0 KV replication** because `H_kv = 2`):
   - **BF16+BF16 KV:** `106,897 out tok/s` (`6,681 tok/s/chip`) at `k=1` → **`186,827 out tok/s`** (`11,677 tok/s/chip`) with `MTP k=3` (`tau=2.44`).
   - **W8A8 FP8+FP8 KV:** **`160,705 out tok/s`** (`10,044 tok/s/chip`) at `k=1` → **`266,467 out tok/s`** (`16,654 tok/s/chip`, **`1.66×`** MTP gain) with `MTP k=3` (`tau=2.44`), holding **`5,600` concurrent 32K** or **`1,552` concurrent 128K** FP8-KV sequences fleet-wide!
   - **Critical dual-chiplet finding:** Adding `--enable-hc-sp` (`D2D-SP`) on `DP=4/TP=2/EP=8` cuts **32K prefill `1.66×`** (`474.2 → 286.5 ms` FP8) and raises `c=512` MTP throughput **`+20.8%`** (`220.5K → 266.5K tok/s`) because without D2D-SP both chiplets on each chip send identical tokens over shared ICI links (`ici_contention = 2.0`).
2. **Lowest-Latency Interactive & Immediate `vllm-torchtpu` Champion (`c=1..64`, shortest TTFT): `4 × (TP=8, EP=8 + HC-SP)`** (4 independent single-host 4-chip replicas; zero cross-host traffic; works today without DP-in-MoE engine changes):
   - **Single-request decode (`c=1`, 1K):** **`0.77 ms`** (`k=1` FP8; `0.98 ms` BF16) and **`0.40 ms`** effective TPOT (`MTP k=3` `tau=2.44` FP8; `0.52 ms` BF16).
   - **Long-context TTFT (`mnbt=8192`):** **`116.3 ms`** (32K FP8; `141.2 ms` BF16), **`240.9 ms`** (64K FP8), **`515.1 ms`** (128K FP8). **`EP=8` is mandatory** on `TP=8` to eliminate **`4×` MXU contraction padding** on `MoE: Routed FFo` (`F_e_loc = 64 → 256`, 75% zeros), and **`--enable-hc-sp` cuts 32K TTFT `1.66×`** (`204.1 → 123.1 ms` FP8 @ `mnbt=4096`) by sharding 4-stream Hyper-Connections `8×`.
3. **Long-Context Prefill-Heavy Champion (`32K/256 @ c=64`, Precision-Induced Sharding Flip!): `16 × (TP=2, EP=2 + D2D-SP)`** (1 replica per physical chip, **0.00 ms inter-chip ICI**, 600 GB/s intra-chip D2D only, 0 KV replication):
   - Moving from BF16 (`33.9 GiB/TC` backbone+MTP) to W8A8 FP8 (`17.5 GiB/TC`, leaving `55.4 GiB/TC` for **`4,176` 32K / `1,168` 128K** FP8-KV sequences even with HBM-resident FP8 PLE) flips the optimal long-context topology to **zero-ICI 1-chip replicas**: **`3.09 M in tok/s`** (`193K tok/s/chip`, `169.9 ms` 32K TTFT @ `mnbt=4096`, `151.3 ms` @ `8192`) and **`17,667 out tok/s`** (`18,820` w/ MTP) on `32K/256 c=64` — **`2.4×` faster than `4 × TP=8` (`7,375 tok/s`) and `3.6×` faster than `DP=32/EP=32` (`4,919 tok/s`)**!
4. **Why `DP=32/EP=32` (`8` experts/TC) Is Collective- & GDN-State-Bound Without SparseCore Overlap:**
   - On `2x2x4` (no OCS wraparound, `Z=4` line axis, `ici_contention = 2.0`), 32-way EP Replicated-Input AG+RS consumes **80.1% of 32K prefill** (`1,425.6 ms` FP8, `5,753 ms` at 128K) and **42.8% of `b=64` decode**. Furthermore, at `b=64/TC` FP8 decode, **GDN's FP32 recurrent state r+w (`2.195 ms` = 32.0% of step)** overtakes MoE weights (`0.31 ms`!) as the `#1` single HBM op. Only **SparseCore async EP overlap** (`sol_analyzer`: **`+55.9%` overlap upside**; 50%/100% overlap cuts `c=512` decode `3.04 → 2.41 / 1.77 ms` and 32K prefill `1,426 → 854 / 283 ms`) plus **BF16 GDN state** unlocks full-slice `DP=32/EP=32`.

---

## Reproduce Commands

```bash
OUT=~/.tpu-agent-suite/runs/<RUN_ID>/artifacts/roofline/qwen4_35b_a3b_v7x16
SCRIPTS=~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/scripts/tpu-roofline
SOL=~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/scripts/sol_analyzer
CFG=~/.gemini/antigravity/scratch/torchtpu-qwen4-35b-a3b/docs/qwen4-35b-a3b-config.json

# 1. Bundled roofline.py selftest (50/50 tests) + reference GQA+DSA+MoE runs + roofline_data.json + serving.py --both
python3 "$SCRIPTS/roofline.py" --selftest
for name in ref2_tp8_ep8_bf16 ref2_dp4_tp2_ep8_fp8 ref2_dp32_ep32_fp8; do
  python3 "$SCRIPTS/roofline.py" "$OUT/$name.json" --layer-csv "$OUT/$name.layers.csv" > "$OUT/$name.raw.txt"
done
python3 "$SCRIPTS/roofline_data.py" \
  --run "$OUT/ref2_tp8_ep8_bf16.json" "$OUT/ref2_tp8_ep8_bf16.layers.csv" \
  --run "$OUT/ref2_dp4_tp2_ep8_fp8.json" "$OUT/ref2_dp4_tp2_ep8_fp8.layers.csv" \
  --run "$OUT/ref2_dp32_ep32_fp8.json" "$OUT/ref2_dp32_ep32_fp8.layers.csv" \
  -o "$OUT/roofline_data.json"
python3 "$SCRIPTS/serving.py" "$OUT/ref_tp8_ep8_bf16.json" --concurrency 64 --both > "$OUT/ref_tp8_ep8_bf16.serving.txt"
python3 "$SCRIPTS/serving.py" "$OUT/ref_dp4_tp2_ep8_fp8.json" --concurrency 64 --both > "$OUT/ref_dp4_tp2_ep8_fp8.serving.txt"
python3 "$SCRIPTS/serving.py" "$OUT/ref_dp32_ep32_fp8.json" --concurrency 512 --both > "$OUT/ref_dp32_ep32_fp8.serving.txt"

# 2. sol_analyzer --e2e_sweep (single-host 2x2x1 and full-slice 2x2x4, full precision ladder)
python3 "$SOL/cli.py" --e2e_sweep --hf_config "$CFG" --hardware tpu7x=2x2x1 --min_tp 1 --gpu_memory_utilization 0.90 --concurrency 64 --isl 1024 --osl 256 --chunk_budget 4096 --json_out "$OUT/sol_e2e_sweep_v7x_2x2x1_1k256_c64.json"
python3 "$SOL/cli.py" --e2e_sweep --hf_config "$CFG" --hardware tpu7x=2x2x4 --min_tp 1 --gpu_memory_utilization 0.90 --concurrency 512 --isl 1024 --osl 960 --chunk_budget 4096 --json_out "$OUT/sol_e2e_sweep_v7x_2x2x4_1k960_c512.json"
python3 "$SOL/cli.py" --e2e_sweep --hf_config "$CFG" --hardware tpu7x=2x2x4 --min_tp 1 --gpu_memory_utilization 0.90 --concurrency 64 --isl 32768 --osl 256 --chunk_budget 8192 --json_out "$OUT/sol_e2e_sweep_v7x_2x2x4_32k256_c64.json"

# 3. Complete exact Qwen4-35B-A3B TPU v7x-16 roofline model (with 8/8 asserted hand recomputes)
python3 "$OUT/qwen4_v7x16_roofline_model_v2.py"
```

---

## 1. Inputs & Provenance

Reference `roofline.py` numerics notice (verbatim from `ref2_tp8_ep8_bf16.raw.txt`, `ref2_dp4_tp2_ep8_fp8.raw.txt`, `ref2_dp32_ep32_fp8.raw.txt`):
```text
  ! numerics defaulted to bf16 at: dcp_lse, dcp_combine
```
*(Neither site fires because `dcp = 1` across all modeled configurations.)*

### 1.1 Model Shapes & Numerics (`Qwen/Qwen4-35B-A3B`, full spec in `arch-spec-qwen4-35b-a3b.md`)

| Input | Value | Source |
| :--- | :--- | :--- |
| Model & Architecture | `Qwen/Qwen4-35B-A3B` (`Qwen4MoeForConditionalGeneration`, `qwen4_moe_text`, Apache-2.0): **40 layers** = **30 GDN** (`linear_attention`) + **10 QSA** (`full_attention` at layers `3, 7, ..., 39`) | `docs/qwen4-35b-a3b-config.json`; `qwen4_exp/model.py` (`tpu-knowledge-base` had no `qwen4-35b-a3b-architecture` entry) |
| Backbone & MTP Params | `hidden_size = 2048`, `vocab = 248,320` (untied): **35.04 B** backbone (`65.26 GiB` BF16) + **0.85 B** 1-layer full-attention MTP head (`1.59 GiB` BF16) = **35.89 B** (**`66.85 GiB` BF16**, **~3.14 B active**; excl. `0.45B` ViT skipped in text-only) | Exact sum from `config.json` + `qwen4_exp` source (prompt: `~70 GiB` BF16) |
| GDN (30 layers) | `H_k = 16 × 128 = 2048`, `H_v = 32 × 128 = 4096`, `conv_k = 4` (`D_conv = 8192`), `in_proj_qkvz` `[2048, 12288]`, `in_proj_ba` `[2048, 64]`, chunk `C = 64`, `mamba_ssm_dtype = float32` (`2.0 MiB` FP32 state/layer/seq) | `config.json` + `model/common/attention/gdn/gdn.md` |
| QSA (10 layers) | `H_q = 16 × 256`, **`H_kv = 2 × 256`**, `D_rope = 64`, `output_gate_type = "sigmoid"` (`qkv_proj` `[2048, 9216]`), Indexer: `H_idx = 4, H_idx_kv = 1, D_idx = 128`, `compress_ratio = 4`, **`top-512` 4-token blocks = `2,048` keys/query** | `config.json` + `layers/attention/attention.py` + `layers/attention/qsa.py` |
| MoE (all 40 layers) | `E = 256` routed experts, `top_k = 8`, `F_e = 512`, `1` shared expert `F_s = 512`, SwiGLU (fused epilogue) | `config.json` + `layers/moe.py` |
| 4-Stream Hyper-Connections | `hc_count = 4, hc_lowrank = 256` across `80` sublayer boundaries + `1` final mixer: exact source weights `down [8192, 256]`, **`up [256, 8192]`**, `inject [8192, 4]` (`342.4M` params = `653 MiB` BF16) | `config.json` + `sglang_targets/hyperconnection_layer.py:158-249` |
| Layer-2 PLE (`ple_layer_ids=[2]`) | `ple_embed_dim = 2048`, `ngram_size = 3`, `heads_per_ngram = 8` → `16` heads × prime sizes `>= 10M` = **`160,003,584 × 128` (`20.48 B` elements = `38.15 GiB` BF16 / `19.07 GiB` FP8)** + `key_proj [2048, 8192]`, `value_proj [2048, 2048]`, dilated `conv1d (k=4, d=3, C=8192)` | `config.json` + `layers/ple.py` + `ops/ple.py` (confirmed by v5p XProf `5× gather_offload` chunks!) |
| Built-In MTP Head | `mtp = {"hybrid": true, "layer_types": ["full_attention"], "num_hidden_layers": 1}`, `mtp_use_dedicated_embeddings = false`; `k=3` runs `1×` 40L verify on `3b` tokens + `2×` 1L draft on `b` tokens (`tau ∈ {2.0, 2.44, 3.0}`) | `config.json` + prompt |
| Precision Profiles | **(a) BF16 + BF16 KV**; **(b) BF16 + FP8 KV**; **(c) W8A8 FP8 + FP8 KV** (full W8A8 on MoE/Shared/QSA/GDN/HC/PLE, BF16 output accum per `TYPE_PROMOTION.md`, BF16 router/indexer/attn-core/embed/head, FP8 EP dispatch, BF16 EP collect & TP AR, FP32 GDN state; selective FP8 keeping GDN+HC BF16 per `qwen4_exp/config.py:130` in §5) | Prompt + `TYPE_PROMOTION.md` + `qwen4_exp/config.py:130` |

### 1.2 Cloud TPU v7x (Ironwood) Hardware Specs (`tpu7x-16`, `2x2x4`)

Every hardware spec is taken strictly from `tpu-knowledge-base` (`hw/v7x/overview.md` and `vpu.md`, queried 2026-12-31). Frameworks expose each chiplet as one logical TensorCore device (`d2d = true`, no MegaCore).

| Hardware Field | Per Logical TensorCore (`1` Chiplet) | Per Full Chip (`2` Chiplets) | Slice Total (`16` Chips = `32` TCs) | Source (`tpu-knowledge-base`) |
| :--- | ---: | ---: | ---: | :--- |
| `gen`, `slice_dims` | `v7x`, `d2d = true` | `2` TCs, `4` SCs | `2x2x4` (`4` hosts; `2x2x1` = `1` host; **no OCS wraparound** below `4x4x4`) | [Cloud TPU 7x](https://docs.cloud.google.com/tpu/docs/tpu7x) (checked 2026-10-03) |
| `peak_bf16` | **1,153.5 TFLOP/s** *(derived `/2`)* | **2,307 TFLOP/s** | **36.91 PFLOP/s** | [Cloud TPU 7x](https://docs.cloud.google.com/tpu/docs/tpu7x) (checked 2026-10-03) |
| `peak_fp8` | **2,307.0 TFLOP/s** *(derived `/2`)* | **4,614 TFLOP/s** | **73.82 PFLOP/s** | [Cloud TPU 7x](https://docs.cloud.google.com/tpu/docs/tpu7x), [Ironwood Performance](https://docs.cloud.google.com/tpu/docs/ironwood-performance) (checked 2026-10-25) |
| `peak_vpu_bf16` / `fp32` | **18.0** / **9.0 TFLOP/s** *(est. ~2.2 GHz)* | 36.0 / 18.0 TFLOP/s | 576 / 288 TFLOP/s | [Scaling Book — TPUs](https://jax-ml.github.io/scaling-book/tpus/) (checked 2026-10-25), `vpu.md` |
| `hbm_capacity` | **96 GiB** (`103,079,215,104` B) | **192 GiB** | **3,072 GiB** (`768 GiB`/host) | [Cloud TPU 7x](https://docs.cloud.google.com/tpu/docs/tpu7x), [tpu_info/device.py](https://github.com/AI-Hypercomputer/cloud-accelerator-diagnostics/blob/main/tpu_info/tpu_info/device.py) (checked 2026-10-27) |
| `hbm_bw` | **3,690 GB/s** *(derived `/2`)* | **7,380 GB/s** (~7.37 TB/s) | **118.08 TB/s** (`29.52 TB/s`/host) | [Cloud TPU 7x](https://docs.cloud.google.com/tpu/docs/tpu7x) (checked 2026-10-03) |
| `d2d_bw` | **600 GB/s** one-way (`6×` 1D ICI) | Intra-chip chiplet link | `16` independent D2D bridges | [Cloud TPU 7x](https://docs.cloud.google.com/tpu/docs/tpu7x) (checked 2026-10-03) |
| `ici_bw` | **100 GB/s** one-way/link (`50 GB/s` eff/TC at `ici_contention=2.0`) | **1,200 GB/s** bidi (`6` links × `200 GB/s` bidi, `400/axis`) | 3D mesh `(2,2,4)` no wraparound | [Cloud TPU 7x](https://docs.cloud.google.com/tpu/docs/tpu7x) (checked 2026-10-03); `90 GB/s` sensitivity in §5 |
| `mxu_min_dim` | **256** (`256×256`, `2` MXUs/TC) | 4 MXUs/chip | 64 MXUs/slice | [TPU System Architecture](https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm) (checked 2026-10-25) |
| VMEM / `sparsecore_vmem_bytes` | **64 MiB** VMEM (`65,472 KiB` E1001); **8 MiB**/SC (`2` SCs/TC) | 128 MiB VMEM; 4 SCs | — | [Ironwood Performance](https://docs.cloud.google.com/tpu/docs/ironwood-performance), [XLA E1001](https://github.com/openxla/xla/blob/main/docs/errors/error_1001.md), [JAX tpu_info.py](https://github.com/jax-ml/jax/blob/ab54161869a7b637c128f8ebb3ca5114755ca140/jax/_src/tpu_info.py) |
| Host VM | `tpu7x-standard-4t`: `4` chips, `224` vCPUs, **`960 GB` RAM**, `2` NUMA nodes, `100 Gbps` DCN/chip | — | `4` hosts = **`3,840 GB` RAM** | [Cloud TPU 7x](https://docs.cloud.google.com/tpu/docs/tpu7x) (checked 2026-10-03) |
| **Assumed Constants** | `hop_latency=1e-06`, `d2d_hop_latency=1e-06`, `ici_contention=2.0`, `memory_utilization=0.92` (`0.90` also shown), `resident_overhead_gb=4.0`, `kernel_efficiency=1.0` | — | — | Starting config `glm-5.2-fp8-8k1k-2x2x2.json` |

### 1.3 TPU v7x Arithmetic Intensity Ridge Points (vs TPU v5p)

| Regime / Op Class | TPU v7x (per TC) | TPU v5p (per Megacore chip) | Ratio (`v7x TC / v5p chip`) | Implication for `Qwen4-35B-A3B` |
| :--- | ---: | ---: | ---: | :--- |
| BF16 Dense Ridge (`B_crit`) | **312.6** FLOPs/B (`312.6` tok) | 166.0 FLOPs/B (`166.0` tok) | **1.88×** | All decode batches `b <= 256` remain strictly HBM+ICI bound |
| W8A8 FP8 Dense Ridge (`B_crit`) | **625.2** FLOPs/B (`312.6` tok) | 166.0 (`83.0` tok) | **3.77×** | Native `2,307 TF` FP8 MXU keeps attention/MoE HBM-bound across all decode `b=1..256` |
| MoE Group Ridge (`T_ep_crit`, `E=256, K=8`) | **10,003** tokens (BF16 & W8A8 FP8!) | 5,312 tokens | **1.88×** | Every decode batch (`c=1..512`, even `MTP k=3` at `T_ep=1,536`) sits far below the MoE MXU ridge! |
| FP8 MXU : FP32 VPU Ratio | **256.3 : 1** (`2,307T / 9T`) | 32.8 : 1 (`459T / 14T`) | **7.81×** | Unfused VPU elementwise/norm/top-k ops are `7.8×` more dangerous relative to MXU than on v5p |

### 1.4 Sharding Configurations & Workload Scope

- **(1) Single-Host 4-Chip `TP=8` (`2x2x1`, 8 TCs, 768 GiB HBM) & `4 × TP=8` Fleet:** `TP=8/EP=1`, `TP=8/EP=8`, and `TP=8/EP=8 + HC-SP` (`--enable-hc-sp`). QSA `H_kv = 2` replicates `4×` (`H_kv_loc = 1`).
- **(2) Single-Host 4-Chip `DP=4/TP=2/EP=8` (`2x2x1`, 8 TCs) & `4 ×` Fleet (`16` DP replicas):** `TP=2` isolated on intra-chip **600 GB/s D2D (`axes=(0,)`)**, `0` KV replication (`H_kv_loc = 1`), `DP=4` on `axes=(1,2)`, `EP=8` on `(0,1,2)`, evaluated both without and with **D2D-SP (`--enable-hc-sp`)**. Also evaluated: **`16 × (TP=2, EP=2 + D2D-SP)`** (1-chip replicas, **0.00 ms ICI**) discovered as the FP8 prefill-heavy sharding flip.
- **(3) `DP=8/EP=8` (`2x2x1`, `TP=1`, `4 ×` Fleet = 32 DP replicas) & Full-Slice `DP=32/EP=32` (`2x2x4`, `TP=1`, `8` experts/TC):** Plus full-slice hybrid **`DP=16/TP=2/EP=32 + D2D-SP`** and zero-collective **`32 × (TP=1, EP=1)`** (`DP=32/EP=1`, FP8 / CPU-PLE).
- **Workload:** Decode `b ∈ {1, 16, 64, 128, 256}` per replica & matched fleet `c ∈ {1, 16, 64, 128, 256, 512}` (`ctx ∈ {1K, 32K, 128K}`); Prefill `ISL ∈ {512, 1K, 32K, 64K, 128K}` × `mnbt ∈ {2048, 4096, 8192}`.

---

## 2. Headline Speed-of-Light Floors, HBM Residency & KV Cache Capacity

### 2.1 Per-TC HBM Weight Footprint & Fleet KV Cache Capacity Gate (`96 GiB/TC`, `90%` Util = `86.4 − 4.0 = 82.4 GiB` Budget)

*Note on the Layer-2 PLE N-gram Table (`160,003,584 × 128 = 20.48 B` elements = `38.15 GiB` BF16 / `19.07 GiB` FP8):* Columns show available KV pool per TC under three PLE placements: **Global-EP sharded** (`38.15 / tcs_per_unit`, e.g., `SGLANG_USE_ATTN_TP_NGRAM=0`), **TP-sharded** (`38.15 / TP`), and **CPU-offloaded** (`0 GiB` HBM, pinned in `tpu7x-standard-4t`'s `960 GB` host RAM). Fleet sequence capacities compare **compact QSA index cache** (`32` pooled elems/tok/layer) vs current **`vllm-torchtpu` unified pool** (`index_cache` mirroring `main_pool` at `2×` size). At `92%` util (starting config), add `+1.92 GiB/TC` (`+61.4 GiB` fleet) to every `avail` column.

| Sharding (`tpu7x-16` Fleet) | Precision | Backbone + 1L MTP (`GiB/TC`) | PLE Table `TP / EP` (`GiB/TC`) | Avail KV `90%` `EP / TP / CPU` (`GiB/TC`) | `32K` Seq (`MiB/TC`) | **Fleet `32K` Max Seqs** (`Compact / 2×Unified`) | **Fleet `128K` Max Seqs** (`Compact / 2×Unified`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `4 × (TP=8, EP=8)` | BF16 + BF16 KV | 9.05 | 4.77 / 4.77 | **68.6** / 68.6 / 73.3 | 379.8 | **736** / 412 | **184** / 104 |
| `4 × (TP=8, EP=8)` | BF16 + FP8 KV | 9.05 | 4.77 / 4.77 | **68.6** / 68.6 / 73.3 | 193.8 | **1,448** / 816 | **372** / 204 |
| `4 × (TP=8, EP=8)` | W8A8 FP8 + FP8 KV | 4.68 | 2.38 / 2.38 | **75.3** / 75.3 / 77.7 | 193.8 | **1,592** / 896 | **408** / 228 |
| `4 × (DP=4/TP=2/EP=8)` | BF16 + BF16 KV | 10.75 | 19.07 / 4.77 | **66.9** / 52.6 / 71.7 | 402.8 | **2,720** / 1,552 | **720** / 400 |
| `4 × (DP=4/TP=2/EP=8)` | BF16 + FP8 KV | 10.75 | 19.07 / 4.77 | **66.9** / 52.6 / 71.7 | 216.8 | **5,040** / 2,976 | **1,408** / 784 |
| `4 × (DP=4/TP=2/EP=8)` | W8A8 FP8 + FP8 KV | 5.88 | 9.54 / 2.38 | **74.1** / 67.0 / 76.5 | 216.8 | **5,600** / 3,296 | **1,552** / 880 |
| `16 × (TP=2, EP=2 + SP)` | BF16 + BF16 KV | 33.94 | 19.07 / 19.07 | **29.4** / 29.4 / 48.5 | 402.8 | **1,184** / 672 | **304** / 176 |
| `16 × (TP=2, EP=2 + SP)` | W8A8 FP8 + FP8 KV | 17.48 | 9.54 / 9.54 | **55.4** / 55.4 / 64.9 | 216.8 | **4,176** / 2,464 | **1,168** / 656 |
| `4 × (DP=8/EP=8)` | BF16 + BF16 KV | 13.04 | 38.15 / 4.77 | **64.6** / 31.2 / 69.4 | 785.5 | **2,688** / 1,504 | **704** / 384 |
| `4 × (DP=8/EP=8)` | W8A8 FP8 + FP8 KV | 7.50 | 19.07 / 2.38 | **72.5** / 55.8 / 74.9 | 423.6 | **5,600** / 3,232 | **1,568** / 864 |
| **`DP=32/EP=32`** (`8` exp/TC) | BF16 + BF16 KV | 7.28 | 38.15 / 1.19 | **73.9** / 37.0 / 75.1 | 785.5 | **3,072** / 1,696 | **800** / 416 |
| **`DP=32/EP=32`** (`8` exp/TC) | W8A8 FP8 + FP8 KV | 4.62 | 19.07 / 0.60 | **77.2** / 58.7 / 77.8 | 423.6 | **5,952** / 3,424 | **1,664** / 896 |
| `DP=16/TP=2/EP=32 + SP` | W8A8 FP8 + FP8 KV | 3.06 | 9.54 / 0.60 | **78.7** / 69.8 / 79.3 | 216.8 | **5,936** / 3,504 | **1,664** / 928 |
| `32 × (TP=1, EP=1)` | BF16 + BF16 KV | 66.85 | 38.15 / 38.15 | **−22.6 (OOM!)** / −22.6 / **15.6** | 785.5 | **0** *(CPU-PLE: 640)* | **0** *(CPU-PLE: 160)* |
| `32 × (TP=1, EP=1)` | W8A8 FP8 + FP8 KV | 34.41 | 19.07 / 19.07 | **28.9** / 28.9 / **48.0** | 423.6 | **2,208** / 1,280 | **608** / 320 |

**Three HBM takeaways:**
1. **Eliminating `4×` KV replication (`TP=8 → TP=2`) multiplies 128K sequence capacity `3.8×–3.9×`** (`184 → 720` in BF16; `408 → 1,552` in FP8+FP8 KV) because `H_kv = 2` hits zero replication at `TP=2`.
2. **FP8 KV nearly doubles fleet capacity** (`1.85×–1.96×`), and replacing `vllm-torchtpu`'s mirrored `index_cache` with a compact pooled-key pool frees another **`1.7×–1.8×`** KV capacity.
3. **Critical PLE N-gram table trap on `TP=1`:** Under `DP=8/EP=8` or `DP=32/EP=32`, replicating the `38.15 GiB` BF16 PLE table eats `40%` of HBM (`avail` drops `73.9 → 37.0 GiB/TC`), and makes BF16 `DP=32/EP=1` OOM (`105.0 > 96 GiB`). Using **global-EP PLE sharding (`1.19–4.77 GiB/TC`)** or **pinned host-RAM offload** (`38.15 GiB` = just `4.0%` of a `tpu7x-standard-4t` host's `960 GB` RAM!) completely eliminates the trap.

---

### 2.2 Per-Replica Decode SoL (`b = 1, 16, 64, 128, 256` per DP Replica @ `ctx = 1K`)

Each cell reports **`k=1` step / TPOT (ms)** and in parentheses **`MTP k=3` effective TPOT (`tau = 2.44`, ms)** (`T_eff = (T_verify(3b) + 2·T_draft,1L(b)) / 2.44`).

| Sharding | Precision | `b = 1` | `b = 16` | `b = 64` | `b = 128` | `b = 256` | `b=64` Bound Split (HBM / MXU / ICI) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `TP=8, EP=1` | BF16 + BF16 KV | 0.93 (0.50) | 1.99 (1.40) | 3.85 (2.45) | 5.20 (3.58) | 7.45 (5.85) | HBM 79.7% / 0.0% / ICI 20.3% |
| `TP=8, EP=8` | BF16 + BF16 KV | 0.93 (0.50) | 1.96 (1.36) | 3.73 (2.30) | 4.96 (3.28) | 6.97 (5.25) | HBM 79.1% / 0.0% / ICI 20.9% |
| **`TP=8, EP=8 + HC-SP`** | BF16 + BF16 KV | 0.98 (0.52) | 1.98 (1.34) | 3.63 (2.13) | 4.70 (2.91) | 6.39 (4.48) | HBM 78.5% / 0.0% / ICI 21.5% |
| **`TP=8, EP=8 + HC-SP`** | BF16 + FP8 KV | 0.98 (0.52) | 1.96 (1.33) | 3.54 (2.08) | 4.52 (2.82) | 6.03 (4.30) | HBM 78.0% / 0.0% / ICI 22.0% |
| **`TP=8, EP=8 + HC-SP`** | **W8A8 FP8 + FP8 KV** | **0.77 (0.40)** | **1.34 (0.88)** | **2.38 (1.50)** | **3.21 (2.19)** | **4.63 (3.58)** | HBM 68.1% / 0.0% / ICI 31.9% |
| `DP=4/TP=2/EP=8` | BF16 + BF16 KV | 1.44 (0.93) | 3.64 (2.04) | 5.73 (3.53) | 8.13 (5.52) | 12.95 (9.68) | HBM 79.5% / 0.0% / ICI 20.5% |
| `DP=4/TP=2/EP=8` | W8A8 FP8 + FP8 KV | 1.01 (0.65) | 2.33 (1.37) | 4.05 (2.63) | 6.16 (4.32) | 10.38 (7.78) | HBM 74.8% / 0.0% / ICI 25.1% |
| **`DP=4/TP=2/EP=8 + D2D-SP`** | BF16 + BF16 KV | 1.50 (0.95) | 3.60 (1.92) | 5.34 (2.99) | 7.29 (4.41) | 11.19 (7.42) | HBM 84.1% / 0.0% / ICI 15.9% |
| **`DP=4/TP=2/EP=8 + D2D-SP`** | BF16 + FP8 KV | 1.50 (0.95) | 3.58 (1.91) | 5.25 (2.95) | 7.11 (4.32) | 10.83 (7.25) | HBM 83.8% / 0.0% / ICI 16.1% |
| **`DP=4/TP=2/EP=8 + D2D-SP`** | **W8A8 FP8 + FP8 KV** | **1.06 (0.67)** | **2.29 (1.28)** | **3.74 (2.20)** | **5.48 (3.42)** | **8.96 (5.97)** | HBM 79.4% / 0.0% / ICI 20.6% |
| `16 × (TP=2, EP=2 + D2D-SP)` | BF16 + BF16 KV | 1.23 (0.86) | 4.81 (3.63) | 10.12 (5.22) | 12.71 (6.23) | 16.06 (8.37) | HBM 97.7% / 0.0% / D2D 2.2% |
| `16 × (TP=2, EP=2 + D2D-SP)` | **W8A8 FP8 + FP8 KV** | **0.79 (0.56)** | **2.73 (2.04)** | **5.89 (3.13)** | **7.85 (4.03)** | **10.86 (5.88)** | HBM 96.2% / 0.0% / D2D 3.8% |
| `DP=8/EP=8` (`4×` fleet) | BF16 + BF16 KV | 2.16 (1.45) | 4.71 (2.52) | 7.58 (4.50) | 11.36 (7.14) | 18.92 (12.82) | HBM 85.7% / 0.0% / ICI 14.2% |
| `DP=8/EP=8` (`4×` fleet) | W8A8 FP8 + FP8 KV | 1.43 (0.99) | 3.05 (1.75) | 5.60 (3.44) | 8.96 (5.70) | 15.70 (10.44) | HBM 83.5% / 0.0% / ICI 16.4% |
| **`DP=32/EP=32`** (`8` exp/TC) | BF16 + BF16 KV | 2.42 (1.38) | 4.02 (2.66) | 8.51 (6.70) | 14.49 (12.10) | 26.47 (23.38) | HBM 57.9% / 0.0% / **ICI 42.0%** |
| **`DP=32/EP=32`** (`8` exp/TC) | W8A8 FP8 + FP8 KV | 1.75 (1.04) | 3.04 (2.09) | 6.87 (5.41) | 11.97 (9.83) | 22.17 (18.93) | HBM 57.1% / 0.0% / **ICI 42.8%** |
| `DP=16/TP=2/EP=32 + D2D-SP` | W8A8 FP8 + FP8 KV | 1.42 (0.79) | 2.19 (1.35) | 4.15 (3.08) | 6.75 (5.39) | 11.96 (10.10) | HBM 52.7% / 0.0% / **ICI 47.3%** |
| `32 × (TP=1, EP=1)` | W8A8 FP8 + FP8 KV | 1.09 (0.91) | 4.95 (3.81) | 11.15 (5.82) | 14.94 (7.39) | 20.67 (10.69) | **HBM 100.0%** / 0.0% / 0.0% |

*Long-context decode stability (`b=64/rep`, `1K → 32K → 128K`):* Because 30 GDN layers have constant `O(1)` state and 10 QSA layers attend only `2,048` sparse keys, raising context `128×` (`1K → 128K`) adds only **`+0.85 ms`** in FP8 KV (`+1.67 ms` in BF16 KV) on both `TP=8` (`2.38 → 2.66 → 3.23 ms`) and `DP=4/TP=2/EP=8 + D2D-SP` (`3.74 → 4.02 → 4.59 ms`), and `+0.94 ms` on `DP=32/EP=32` (`6.87 → 7.24 → 7.81 ms`).

---

### 2.3 Matched 16-Chip Fleet Concurrency Decode (`c = 1 .. 512`, `ctx = 1K`)

Cell format: `k=1 TPOT (ms) / k=1 Fleet tok/s (MTP k=3 tau=2.44 Fleet tok/s)`. Divide Fleet tok/s by `16` for per-chip tok/s.

| Fleet Topology (16 Chips = 32 TCs) | Precision | `c = 1` | `c = 16` | `c = 64` | `c = 128` | `c = 256` | `c = 512` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `4 × (TP=8, EP=8 + HC-SP)` | BF16 | **0.98** / 1.0k (1.9k) | **1.22** / 13.2k (20.9k) | **1.98** / 32.3k (47.8k) | 2.71 / 47.2k (75.5k) | 3.63 / 70.6k (120.2k) | 4.70 / 108.9k (176.2k) |
| `4 × (DP=4/TP=2/EP=8 + D2D-SP)` | BF16 | 1.50 / 0.7k (1.1k) | 1.50 / 10.6k (16.8k) | 2.21 / 29.0k (44.3k) | 2.85 / 44.9k (75.4k) | 3.60 / 71.2k (133.0k) | 4.33 / 118.1k (**224.1k**) |
| `4 × (DP=8/EP=8)` | BF16 | 2.16 / 0.5k (0.7k) | 2.16 / 7.4k (11.1k) | 2.60 / 24.6k (37.2k) | 3.24 / 39.5k (65.2k) | 3.98 / 64.3k (117.4k) | 4.71 / 108.8k (203.4k) |
| `DP=32/EP=32` | BF16 | 2.42 / 0.4k (0.7k) | 2.42 / 6.6k (11.6k) | 2.64 / 24.3k (43.4k) | 2.89 / 44.4k (77.8k) | 3.27 / 78.3k (129.1k) | 4.02 / 127.4k (192.7k) |
| `DP=16/TP=2/EP=32 + D2D-SP` | BF16 | 1.84 / 0.5k (1.0k) | 1.84 / 8.7k (15.7k) | 2.24 / 28.6k (**53.2k**) | **2.49** / **51.4k** (**92.9k**) | **2.88** / **88.8k** (**148.2k**) | **3.65** / **140.5k** (211.1k) |
| `4 × (TP=8, EP=8 + HC-SP)` | **W8A8 FP8** | **0.77** / **1.3k (2.5k)** | 0.90 / 17.8k (**29.8k**) | 1.34 / 47.9k (**72.7k**) | **1.77** / **72.2k** (113.0k) | 2.38 / 107.6k (170.5k) | 3.21 / 159.7k (233.7k) |
| `4 × (DP=4/TP=2/EP=8 + D2D-SP)` | **W8A8 FP8** | 1.06 / 0.9k (1.5k) | 1.06 / 15.0k (23.9k) | 1.45 / 44.1k (68.0k) | 1.82 / 70.3k (116.5k) | 2.29 / 111.7k (**200.5k**) | **2.85** / **179.6k** (**322.7k**) |
| `16 × (TP=2, EP=2 + D2D-SP)` | **W8A8 FP8** | 0.79 / 1.3k (1.8k) | **0.79** / **20.3k** (28.4k) | **1.24** / **51.6k** (62.9k) | 1.79 / 71.5k (87.1k) | 2.73 / 93.7k (125.5k) | 4.15 / 123.5k (198.0k) |
| `4 × (DP=8/EP=8)` | **W8A8 FP8** | 1.43 / 0.7k (1.0k) | 1.43 / 11.2k (16.2k) | 1.68 / 38.2k (56.1k) | 2.04 / 62.7k (99.1k) | 2.50 / 102.2k (175.5k) | 3.05 / 167.9k (293.5k) |
| `DP=32/EP=32` | **W8A8 FP8** | 1.75 / 0.6k (1.0k) | 1.75 / 9.1k (15.3k) | 1.89 / 33.8k (57.1k) | 2.08 / 61.5k (101.6k) | 2.40 / 106.4k (166.7k) | 3.04 / 168.3k (245.1k) |
| `DP=16/TP=2/EP=32 + D2D-SP` | **W8A8 FP8** | 1.42 / 0.7k (1.3k) | 1.42 / 11.3k (20.3k) | 1.67 / 38.4k (69.5k) | 1.86 / 68.7k (**120.1k**) | **2.19** / **116.8k** (189.1k) | **2.84** / **180.0k** (265.2k) |
| `32 × (TP=1, EP=1)` | **W8A8 FP8** | 1.09 / 0.9k (1.1k) | 1.09 / 14.7k (17.6k) | 1.40 / 45.7k (51.8k) | 1.99 / 64.3k (70.9k) | 3.08 / 83.1k (95.0k) | 4.95 / 103.4k (134.4k) |

---

### 2.4 Prefill SoL (`ISL = 512, 1K, 32K, 64K, 128K` @ `mnbt = 4096`) & `mnbt` Sensitivity (`2048 / 4096 / 8192`)

| Sharding (`16`-Chip Fleet) | Precision | `512` TTFT | `1K` TTFT | **`32K` TTFT** (`Fleet in tok/s`) | `64K` TTFT | **`128K` TTFT** | `32K` Bound Split (HBM / MXU / VPU / ICI) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `4 × (TP=8, EP=1)` | BF16 | 7.1 ms | 11.3 ms | 295.4 ms (444k/s) | 599.2 ms | 1,234.1 ms | HBM 64.1% / MXU 5.5% / 0.8% / ICI 29.7% |
| `4 × (TP=8, EP=8)` | BF16 | 6.2 ms | 9.4 ms | 234.2 ms (560k/s) | 477.0 ms | 989.7 ms | HBM 54.7% / MXU 6.9% / 0.9% / ICI 37.4% |
| **`4 × (TP=8, EP=8 + HC-SP)`** | BF16 | **4.9 ms** | **6.9 ms** | **152.7 ms** (859k/s) | **313.8 ms** | **663.1 ms** | HBM 30.5% / MXU 11.0% / 1.5% / **ICI 57.1%** |
| `4 × (DP=4/TP=2/EP=8)` | BF16 | 11.9 ms | 20.9 ms | 607.0 ms (864k/s) | 1,222.5 ms | 2,478.4 ms | HBM 24.4% / MXU 11.8% / 0.6% / **ICI 63.3%** |
| `4 × (DP=4/TP=2/EP=8 + D2D-SP)` | BF16 | 8.3 ms | 13.7 ms | 373.8 ms (1,403k/s) | 756.0 ms | 1,545.4 ms | HBM 27.0% / MXU 19.5% / 0.9% / **ICI 52.6%** |
| `16 × (TP=2, EP=2 + D2D-SP)` | BF16 | 11.8 ms | 14.3 ms | 244.8 ms (**2,142k/s**) | 497.9 ms | 1,029.3 ms | **HBM 68.6%** / MXU 22.0% / 1.4% / D2D 8.0% |
| `4 × (DP=8/EP=8)` | BF16 | 13.3 ms | 23.7 ms | 709.0 ms (1,479k/s) | 1,426.6 ms | 2,886.6 ms | HBM 27.1% / MXU 19.9% / 0.7% / **ICI 52.2%** |
| `DP=32/EP=32` | BF16 | 29.7 ms | 58.1 ms | 1,839.5 ms (570k/s) | 3,687.5 ms | 7,408.7 ms | HBM 13.1% / MXU 7.9% / 0.3% / **ICI 78.6%** |
| `4 × (TP=8, EP=1)` | **W8A8 FP8** | 5.4 ms | 9.0 ms | 249.9 ms (524k/s) | 508.2 ms | 1,050.1 ms | HBM 60.2% / MXU 3.9% / 0.9% / ICI 35.0% |
| `4 × (TP=8, EP=8)` | **W8A8 FP8** | 4.6 ms | 7.5 ms | 204.1 ms (642k/s) | 416.5 ms | 866.8 ms | HBM 51.3% / MXU 4.7% / 1.1% / ICI 42.9% |
| **`4 × (TP=8, EP=8 + HC-SP)`** | **W8A8 FP8** | **3.4 ms** | **5.0 ms** | **123.1 ms** (1,065k/s) | **254.5 ms** | **542.6 ms** | HBM 27.6% / MXU 8.1% / 1.8% / **ICI 62.5%** |
| `4 × (DP=4/TP=2/EP=8)` | **W8A8 FP8** | 8.8 ms | 15.9 ms | 474.2 ms (1,106k/s) | 956.8 ms | 1,947.0 ms | HBM 26.4% / MXU 8.9% / 0.7% / **ICI 64.0%** |
| `4 × (DP=4/TP=2/EP=8 + D2D-SP)` | **W8A8 FP8** | 5.9 ms | 10.0 ms | 286.5 ms (1,830k/s) | 581.3 ms | 1,196.1 ms | HBM 29.7% / MXU 14.7% / 1.2% / **ICI 54.3%** |
| **`16 × (TP=2, EP=2 + D2D-SP)`** | **W8A8 FP8** | 6.7 ms | 8.7 ms | **169.9 ms** (**3,086k/s**) | 348.2 ms | 729.8 ms | **HBM 68.5%** / MXU 19.2% / 2.1% / D2D 10.2% |
| `4 × (DP=8/EP=8)` | **W8A8 FP8** | 9.7 ms | 17.7 ms | 539.1 ms (1,945k/s) | 1,086.7 ms | 2,206.9 ms | HBM 30.6% / MXU 14.9% / 1.0% / **ICI 53.5%** |
| `DP=32/EP=32` | **W8A8 FP8** | 23.1 ms | 45.1 ms | 1,425.6 ms (736k/s) | 2,859.7 ms | 5,752.9 ms | HBM 13.9% / MXU 5.7% / 0.4% / **ICI 80.1%** |
| `DP=16/TP=2/EP=32 + D2D-SP` | **W8A8 FP8** | 12.4 ms | 23.4 ms | 730.1 ms (718k/s) | 1,468.6 ms | 2,970.5 ms | HBM 13.8% / MXU 5.8% / 0.5% / **ICI 80.0%** |
| `32 × (TP=1, EP=1)` | **W8A8 FP8** | 12.4 ms | 15.7 ms | 295.6 ms (**3,548k/s**) | 599.6 ms | 1,232.8 ms | **HBM 77.4%** / MXU 20.8% / 1.8% / **ICI 0.0%** |

#### `mnbt` Sensitivity (`2048` vs `4096` vs `8192`, W8A8 FP8 + FP8 KV)

| Sharding | `32K` TTFT (`2K / 4K / 8K`) | `128K` TTFT (`2K / 4K / 8K`) | `8K` vs `2K` Gain & Mechanism |
| :--- | ---: | ---: | :--- |
| `TP=8, EP=8 + HC-SP` | 136.9 / 123.1 / **116.3 ms** | 600.2 / 542.6 / **515.1 ms** | **1.18×** (amortizes `32`-expert MoE weight re-reads across 4 vs 16 chunks) |
| `DP=4/TP=2/EP=8 + D2D-SP` | 299.6 / 286.5 / **282.8 ms** | 1,248.6 / 1,196.1 / **1,181.3 ms** | **1.06×** (54% ICI BW-bound → chunk-invariant collectives) |
| `16 × (TP=2, EP=2 + D2D-SP)` | 207.0 / 169.9 / **151.3 ms** | 878.4 / 729.8 / **655.5 ms** | **1.37×** (`128` experts/TC = `15 GiB` MoE weights re-read per chunk → use `mnbt=8192`!) |
| `DP=8/EP=8` | 545.8 / 539.1 / **535.7 ms** | 2,233.8 / 2,206.9 / **2,193.4 ms** | **1.02×** (flat top; `mnbt=2048` minimizes decode ITL jitter) |
| `DP=32/EP=32` | 1,433.0 / 1,425.6 / **1,421.9 ms** | 5,782.6 / 5,752.9 / **5,738.1 ms** | **1.01×** (80% ICI BW-bound → use `mnbt=2048` for mixed-step ITL) |

---

### 2.5 Model-1 Fleet Serving Throughput & `sol_analyzer --e2e_sweep` Summary

Model-1 combines serial prefill and decode rates harmonically: $\text{QPS} = 1 / (1/\text{QPS}_{\text{pf}} + 1/\text{QPS}_{\text{dec}})$, $\text{Output tok/s} = \text{QPS} \times \text{OSL}$.

| Fleet Topology (`16` Chips = `32` TCs) | `1K/960 @ c=512` BF16 `k=1` (`MTP k=3`) | `1K/960 @ c=512` **W8A8 FP8 `k=1` (`MTP k=3`)** | `32K/256 @ c=64` BF16 `k=1` (`MTP`) | `32K/256 @ c=64` **W8A8 FP8 `k=1` (`MTP`)** |
| :--- | ---: | ---: | ---: | ---: |
| `4 × (TP=8, EP=8 + HC-SP)` | 91,144 (133,960) | 132,025 (178,918) | 5,850 (6,210) | 7,375 (7,781) |
| `4 × (DP=4/TP=2/EP=8)` | 98,740 (158,187) | 145,983 (220,549) | 5,519 (5,879) | 7,282 (7,695) |
| **`4 × (DP=4/TP=2/EP=8 + D2D-SP)`** | **106,897** (**186,827**) | **160,705** (**266,467**) | 8,005 (8,844) | 10,870 (11,900) |
| **`16 × (TP=2, EP=2 + D2D-SP)`** | 65,801 (102,244) | 115,459 (178,091) | **11,926** (**12,729**) | **17,667** (**18,820**) |
| `4 × (DP=8/EP=8)` | 100,376 (175,847) | 153,080 (251,064) | 7,865 (8,814) | 10,899 (11,983) |
| `DP=32/EP=32` | 102,693 (141,253) | 134,933 (180,281) | 3,764 (4,038) | 4,919 (5,227) |
| `DP=16/TP=2/EP=32 + D2D-SP` | **110,197** (149,417) | 141,236 (188,828) | 3,796 (4,044) | 4,912 (5,210) |
| `32 × (TP=1, EP=1)` *(CPU-PLE in BF16)* | 54,371 (69,388) | 98,237 (125,745) | 12,016 (12,827) | **18,585** (**19,492**) |

#### `sol_analyzer --e2e_sweep` Cross-Check (L1 Practical Derate: `0.95` MXU, `xprof` clock `977.3 TF` BF16 / `3,479 GB/s` HBM)

| Sweep Artifact | `same_precision_sol_tps` (`bf16`) | `quantized_target_sol_tps` (`fp8_full`) | `recommended_sharding` (`baseline → target`) | `sharding_changes_with_precision` | `peak_capacity` (`fp8_full`) & `ep_overlap_gain_pct` |
| :--- | ---: | ---: | :--- | :---: | :--- |
| `sol_e2e_sweep_v7x_2x2x1_1k256_c64.json` (`1` host, `1K/256 c=64`) | **14,098.1** tok/s (`L0: 18,686`) | **24,054.5** tok/s (`L0: 26,700`) | `TP2xDP4·EP8` → **`TP2xDP4·EP2`** *(zero ICI!)* | **`True`** | `TP2xDP4·EP2 @ c=2048` (`mns=512/rep, mnbt=4096`) → **`103,737 tok/s`** (`ep_overlap=8.0%`; `TP1xDP8·EP8` frontier shows **`ep_overlap_gain_pct = 39.0%–43.9%`**) |
| `sol_e2e_sweep_v7x_2x2x4_1k960_c512.json` (`16` chips, `1K/960 c=512`) | **107,701.6** tok/s (`L0: 178,534`) | **143,629.4** tok/s (`L0: 233,462`) | `TP1xDP32·EP32` → `TP1xDP32·EP32` | `False` | `TP1xDP32·EP32 @ c=2048` (`mns=64/rep, mnbt=256`) → **`233,917 tok/s`** (overlapped **`355,220 tok/s`**, **`ep_overlap_gain_pct = 51.9%–55.9%`**!) |
| `sol_e2e_sweep_v7x_2x2x4_32k256_c64.json` (`16` chips, `32K/256 c=64`) | **12,197.9** tok/s (`L0: 14,164`) | **17,733.0** tok/s (`L0: 19,373`) | `TP2xDP16·EP2` → **`TP1xDP32·EP1`** *(zero ICI!)* | **`True`** | `TP1xDP32·EP1 @ c=512` (`mns=16/rep, mnbt=8192`) → **`21,841 tok/s`** (`ep_overlap=0.0%`, zero EP comm!) |

*Note:* Both our exact Qwen4 model and `sol_analyzer --e2e_sweep` independently converge on the exact same structural conclusions: (1) zero-ICI `TP2xDP16·EP2` / `TP1xDP32·EP1` dominate 32K prefill-heavy mixes by `3.4×–3.6×` over `DP32·EP32`; (2) `EP=32` has `>50%` SparseCore collective overlap upside (`ep_overlap_gain_pct = 55.9%`); and (3) `sol_analyzer` misses Qwen4's `38.15 GiB` PLE N-gram table, `4`-stream HC (`[8192->256->8192]`), QSA 4× pooled indexer/sigmoid gate, and MTP `k=3` (which our exact model prices in full).

---

## 3. Where the Time Goes — By Block & Boundness Split

Every block row sums leaf ops from `qwen4_35b_a3b_v7x16_roofline.json` and reconciles identically to `Total ms`.

| Regime (`tpu7x`) | Embed / Head | PLE (L2) | Hyper-Conn | GDN (30L) | QSA (10L) | QSA Idx (10L) | MoE (40L) | **Total ms** | Bound Split (HBM / MXU / VPU / ICI) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `TP=8 EP=8` BF16 32K pf (`mnbt=8K`) | 1.16 | 3.33 | **89.07** | 42.70 | 15.05 | 4.92 | 66.51 | **222.73** | HBM 53.3% / MXU 7.3% / VPU 1.0% / ICI 38.4% |
| `TP=8 EP=8 + HC-SP` BF16 32K pf (`8K`) | 0.77 | 3.33 | **11.78** | 42.70 | 15.05 | 4.92 | 62.61 | **141.16** | HBM 26.1% / MXU 11.9% / VPU 1.6% / **ICI 60.4%** |
| `TP=8 EP=8 + HC-SP` FP8 32K pf (`8K`) | 0.77 | 2.71 | **9.93** | 38.95 | 13.93 | 4.92 | 45.14 | **116.34** | HBM 25.0% / MXU 8.6% / VPU 1.9% / **ICI 64.5%** |
| `DP=4/TP=2/EP=8 + SP` FP8 32K pf (`4K`) | 0.35 | 1.91 | 38.96 | 34.61 | 14.58 | 4.92 | **191.15** | **286.47** | HBM 29.7% / MXU 14.7% / VPU 1.2% / **ICI 54.3%** |
| `16×(TP=2/EP=2 + SP)` FP8 32K pf (`4K`) | 0.35 | 1.91 | 38.96 | 34.61 | 14.58 | 4.92 | **74.57** | **169.89** | **HBM 68.5%** / MXU 19.2% / VPU 2.1% / D2D 10.2% |
| `DP=32/EP=32` FP8 32K pf (`4K`) | 0.35 | 1.67 | 77.18 | 54.30 | 24.36 | 4.92 | **1,262.85** | **1,425.61** | HBM 13.9% / MXU 5.7% / VPU 0.4% / **ICI 80.1%** |
| `TP=8 EP=8 + HC-SP` BF16 Dec `b=64` 1K | 0.176 | 0.027 | 0.207 | 0.601 | 0.289 | 0.008 | **2.318** | **3.627** | **HBM 78.5%** / 0.0% / 0.0% / ICI 21.5% |
| `TP=8 EP=8 + HC-SP` FP8 Dec `b=64` 1K | 0.176 | 0.021 | 0.111 | 0.565 | 0.186 | 0.008 | **1.311** | **2.379** | **HBM 68.1%** / 0.0% / 0.0% / ICI 31.9% |
| `DP=4/TP=2/EP=8 + SP` FP8 Dec `b=64` 1K | 0.181 | 0.016 | 0.167 | **1.360** | 0.162 | 0.008 | **1.845** | **3.740** | **HBM 79.4%** / 0.0% / 0.0% / ICI 20.6% |
| `DP=32/EP=32` FP8 Dec `b=16` (`c=512`) | 0.280 | 0.017 | 0.219 | 0.779 | 0.123 | 0.008 | **1.617** | **3.043** | **HBM 58.1%** / 0.0% / 0.0% / **ICI 41.9%** |
| `DP=32/EP=32` FP8 Dec `b=64` (`c=2048`) | 0.302 | 0.019 | 0.240 | **2.567** | 0.270 | 0.008 | **3.462** | **6.867** | **HBM 57.1%** / 0.0% / 0.0% / **ICI 42.8%** |

### 3.1 TPU v7x `256×256` MXU Contracting-Dimension Padding Audit

On TPU v7x (`mxu_min_dim = 256`, twice TPU v5p's `128`), four operators pay $\ge 2\times$ MXU padding:

| Operator | Contracts Over | Pad Multiplier | Useful GFLOP (32K Prefill) | Charged GFLOP | Padding Waste & Fix |
| :--- | :--- | :---: | ---: | ---: | :--- |
| **`MoE: Routed FFo`** (`TP=8, EP=1`) | `F_e_loc = 512 / 8 = 64` | **`4.0×`** | 2,748.78 | **10,995.12** | **8,246.34 GFLOP (75.0%) pure padding!** Eliminated completely by **`EP=8`** (`F_e_loc = 512`) or `TP <= 2`. |
| **`MoE: Shared FFo`** (`TP=8`, no HC-SP) | `F_s_loc = 512 / 8 = 64` | **`4.0×`** | 343.60 | **1,374.39** | **1,030.79 GFLOP (75.0%) padding!** Eliminated by **`--enable-hc-sp`** (replicates shared expert to `512`). |
| **`GDN: Chunked Delta Rule`** (`C=64`) | `C = 64` (`4×`), `D_k = 128` (`2×`) | **`2.75×`** overall | 515.40 *(TP=8)* | **1,417.34** | **901.94 GFLOP (63.6%) padding!** Raising GDN chunk `C = 64 → 128` or `256` cuts MXU padding directly. |
| **`QSA Indexer: Pooled-Key QK Scan`** | `D_idx = 128` | **`2.0×`** | 1,374.39 *(32K)* / 21,990 *(128K)* | **2,748.78** / **43,980** | **50.0% padding** (`1.19 ms` at 32K, `19.06 ms` of `38.13 ms` at 128K). Packing 2 key heads or fusing block tiles cannot remove a 128-wide dot contraction on a 256-wide MXU without architectural change. |

---

## 4. Per-Layer & Per-Op Latency Tables

### 4.1 Per-Layer-Kind Breakdown

`Qwen/Qwen4-35B-A3B` has two distinct decoder layer kinds (`gdn_moe` × 30, `qsa_moe` × 10) plus the outer spine + Layer-2 PLE (`outer_ple` × 1). *(In the bundled `roofline.py` reference CSVs, these correspond to `moe` × 30 and `moe_idx` × 10; see §6 for the 7 unmodelled Qwen4 components.)*

| Phase & Sharding (W8A8 FP8 + FP8 KV) | `gdn_moe` (30L: `ms/layer` \| `all-layer ms` \| `%`) | `qsa_moe` (10L: `ms/layer` \| `all-layer ms` \| `%`) | `outer_ple` (`1×`: `ms` \| `%`) | **Total** |
| :--- | ---: | ---: | ---: | ---: |
| `TP=8 EP=8 + HC-SP` Prefill 32K (`4×8192`) | `2.674 ms/L` \| **80.224 ms** (69.0%) | `3.261 ms/L` \| **32.608 ms** (28.0%) | `3.511 ms` (3.0%) | **116.342 ms** |
| `DP=4/TP=2/EP=8 + D2D-SP` Prefill 32K (`8×4096`) | `6.904 ms/L` \| **207.104 ms** (72.3%) | `7.699 ms/L` \| **76.989 ms** (26.9%) | `2.378 ms` (0.8%) | **286.471 ms** |
| `DP=4/TP=2/EP=8 + D2D-SP` Decode `b=64` 1K | `0.0956 ms/L` \| **2.869 ms** (76.7%) | `0.0673 ms/L` \| **0.673 ms** (18.0%) | `0.198 ms` (5.3%) | **3.740 ms** |
| `DP=32/EP=32` Decode `b=64` (`c=2048`) 1K | `0.1783 ms/L` \| **5.350 ms** (77.9%) | `0.1209 ms/L` \| **1.209 ms** (17.6%) | `0.308 ms` (4.5%) | **6.867 ms** |

*Layer-kind contrast:* At prefill, a `qsa_moe` layer is `+0.59–0.80 ms/layer` slower than a `gdn_moe` layer due to the QSA pooled-key indexer scan (`0.49 ms/L`) and sparse QK+AV. At `b=64` decode, the sign flips: a `gdn_moe` layer is **`1.42×–1.47×` slower** than a `qsa_moe` layer because reading+writing the FP32 GDN recurrent state (`0.037–0.073 ms/L`) exceeds sparse QSA's FP8 KV read (`0.009–0.018 ms/L`)!

### 4.2 Full Dataflow-Order Op Table A: `TP=8, EP=8 + HC-SP` W8A8 FP8 Prefill 32K (`4 × 8192` chunks, **116.342 ms**)

| Block | Operator | Count | Useful GF | Padded GF | HBM MB | Coll MB | Comp ms | HBM ms | ICI ms | Floor ms | Share | Bound |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Embed/Head | Embed: Token Lookup (vocab-TP) | 1 | 0.00 | 0.00 | 268.57 | 0.00 | 0.000 | 0.073 | 0.000 | **0.073** | 0.1% | HBM |
| Embed/Head | Embed: SP Reduce-Scatter | 1 | 0.00 | 0.00 | 0.00 | 134.22 | 0.000 | 0.000 | 0.522 | **0.522** | 0.4% | ICI |
| PLE (L2) | PLE: N-gram Hash + Table Gather (`16×128`) | 1 | 0.01 | 0.01 | 203.42 | 0.00 | 0.001 | 0.055 | 0.000 | **0.055** | 0.0% | HBM |
| PLE (L2) | PLE: Table TP All-Reduce | 1 | 0.00 | 0.00 | 0.00 | 134.22 | 0.000 | 0.000 | 1.044 | **1.044** | 0.9% | ICI |
| PLE (L2) | PLE: `key_proj (2048->8192)` + `value_proj` | 1 | 1,374.39 | 1,374.39 | 889.19 | 0.00 | 0.596 | 0.241 | 0.000 | **0.596** | 0.5% | MXU |
| PLE (L2) | PLE: 3×Norm + Gate + Dilated Conv1D (`k=4,d=3`) | 1 | 8.32 | 8.32 | 3,758.95 | 0.00 | 0.925 | 1.019 | 0.000 | **1.019** | 0.9% | HBM |
| Hyper-Conn | HC: `input_mix_down (8192->256)` (`T/8`) | 81 | 1,391.57 | 1,391.57 | 3,567.26 | 0.00 | 0.603 | 0.967 | 0.000 | **0.967** | 0.8% | HBM |
| Hyper-Conn | HC: `input_mix_up (256->8192)` (`T/8`) | 81 | 1,391.57 | 1,391.57 | 6,200.23 | 0.00 | 0.603 | 1.680 | 0.000 | **1.680** | 1.4% | HBM |
| Hyper-Conn | HC: `block_inject_proj (8192->4)` (`T/8`) | 80 | 21.47 | 21.47 | 2,697.46 | 0.00 | 0.009 | 0.731 | 0.000 | **0.731** | 0.6% | HBM |
| Hyper-Conn | HC: 4-Stream RMSNorm + Gate Collapse + Combine | 80 | 26.84 | 26.84 | 24,159.19 | 0.00 | 2.983 | 6.547 | 0.000 | **6.547** | 5.6% | HBM |
| GDN (30L) | GDN: SP All-Gather (entry) | 30 | 0.00 | 0.00 | 0.00 | 4,026.53 | 0.000 | 0.000 | 15.660 | **15.660** | 13.5% | ICI |
| GDN (30L) | GDN: `in_proj_qkvz` + `in_proj_ba` | 30 | 6,216.97 | 6,216.97 | 7,441.61 | 0.00 | 2.695 | 2.016 | 0.000 | **3.231** | 2.8% | MXU/HBM |
| GDN (30L) | GDN: Causal Conv1D (`k=4`) | 30 | 8.05 | 8.05 | 4,028.25 | 0.00 | 0.447 | 1.092 | 0.000 | **1.092** | 0.9% | HBM |
| GDN (30L) | GDN: Chunked Delta Rule (`C=64`, `2.75×` pad) | 30 | 515.40 | 1,417.34 | 3,098.54 | 0.00 | 1.229 | 0.840 | 0.000 | **1.229** | 1.1% | MXU |
| GDN (30L) | GDN: Gated RMSNorm + `out_proj` | 30 | 2,064.60 | 2,064.60 | 7,675.58 | 0.00 | 1.230 | 2.080 | 0.000 | **2.080** | 1.8% | HBM |
| GDN (30L) | GDN: SP Reduce-Scatter (exit) | 30 | 0.00 | 0.00 | 0.00 | 4,026.53 | 0.000 | 0.000 | 15.660 | **15.660** | 13.5% | ICI |
| QSA (10L) | QSA: SP All-Gather (entry) | 10 | 0.00 | 0.00 | 0.00 | 1,342.18 | 0.000 | 0.000 | 5.220 | **5.220** | 4.5% | ICI |
| QSA (10L) | QSA: QKV + Sigmoid-Gate Proj + Norm/RoPE/Write | 10 | 2,063.22 | 2,063.22 | 2,977.96 | 0.00 | 1.076 | 0.807 | 0.000 | **1.212** | 1.0% | MXU/HBM |
| QSA Idx | QSA Indexer: `index_qk_proj` (`2048->640`) | 10 | 858.99 | 858.99 | 1,866.47 | 0.00 | 0.745 | 0.506 | 0.000 | **0.745** | 0.6% | MXU |
| QSA Idx | QSA Indexer: Pooled-Key QK Scan (`128->256`, `2×` pad) | 10 | 1,374.39 | 2,748.78 | 361.76 | 0.00 | 2.383 | 0.098 | 0.000 | **2.383** | 2.0% | MXU |
| QSA Idx | QSA Indexer: ReLU Sum + Tiled Top-512 | 10 | 16.11 | 16.11 | 671.09 | 0.00 | 1.790 | 0.182 | 0.000 | **1.790** | 1.5% | VPU |
| QSA (10L) | QSA: Flash Attention QK + Softmax + AV | 10 | 1,335.34 | 1,335.34 | 1,090.52 | 0.00 | 1.587 | 0.296 | 0.000 | **1.587** | 1.4% | MXU/VPU |
| QSA (10L) | QSA: Sigmoid Output Gate + `o_proj` | 10 | 687.86 | 687.86 | 2,558.52 | 0.00 | 0.373 | 0.694 | 0.000 | **0.694** | 0.6% | HBM |
| QSA (10L) | QSA: SP Reduce-Scatter (exit) | 10 | 0.00 | 0.00 | 0.00 | 1,342.18 | 0.000 | 0.000 | 5.220 | **5.220** | 4.5% | ICI |
| MoE (40L) | MoE: Router GEMM + Softmax/Top-8 | 40 | 172.05 | 172.05 | 1,101.01 | 0.00 | 0.177 | 0.298 | 0.000 | **0.298** | 0.3% | HBM |
| MoE (40L) | MoE: SP All-Gather (entry, FP8) | 40 | 0.00 | 0.00 | 0.00 | 2,684.35 | 0.000 | 0.000 | 10.680 | **10.680** | 9.2% | ICI |
| MoE (40L) | MoE: Token Permute + Unpermute + Combine | 40 | 5.37 | 5.37 | 21,474.84 | 0.00 | 0.597 | 5.820 | 0.000 | **5.820** | 5.0% | HBM |
| MoE (40L) | MoE: Routed `FFi+FFg` (fused SwiGLU) + `FFo` | 40 | 8,246.34 | 8,246.34 | 25,501.37 | 0.00 | 3.574 | 6.911 | 0.000 | **6.911** | 5.9% | HBM |
| MoE (40L) | MoE: Shared `FFi+FFg` + `FFo` (`F_s=512`) | 40 | 1,030.79 | 1,030.79 | 1,677.72 | 0.00 | 0.447 | 0.455 | 0.000 | **0.548** | 0.5% | MXU/HBM |
| MoE (40L) | MoE: SP Reduce-Scatter (exit, BF16) | 40 | 0.00 | 0.00 | 0.00 | 5,368.71 | 0.000 | 0.000 | 20.880 | **20.880** | 17.9% | ICI |
| Embed/Head | Head: Final SP AG + Norm + LM Head + Logits AG | 1 | 0.15 | 0.15 | 127.72 | 34.05 | 0.000 | 0.034 | 0.135 | **0.170** | 0.1% | ICI/HBM |
| **TOTAL** | **All Ops (`4 × 8192` chunks)** | — | **28,809.8** | **31,086.1** | **123,397** | **19,093** | — | — | **75.02** | **116.342** | **100.0%** | **ICI 64.5% / HBM 25.0% / MXU 8.6% / VPU 1.9%** |

### 4.3 Top Ops Table B: `DP=4/TP=2/EP=8 + D2D-SP` W8A8 FP8 Decode `b=64/rep` (`c=256`/host, `c=1,024`/fleet, **3.740 ms**)

| Block | Operator | Count | Padded GF | HBM MB | Coll MB | Comp ms | HBM ms | ICI/D2D ms | Floor ms | Share | Bound |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **GDN (30L)** | **GDN: Recurrent Delta Rule (FP32 state r+w)** | 30 | 3.52 | **4,050.25** | 0.00 | 0.391 | **1.098** | 0.000 | **1.098** | **29.3%** | **HBM** |
| **MoE (40L)** | **MoE: Routed `FFi + FFg` (fused SwiGLU, FP8)** | 40 | 42.95 | **2,709.78** | 0.00 | 0.019 | **0.734** | 0.000 | **0.734** | **19.6%** | **HBM** |
| **MoE (40L)** | **MoE: Routed `FFo` (Down, FP8)** | 40 | 21.47 | **1,388.97** | 0.00 | 0.009 | **0.376** | 0.000 | **0.376** | **10.1%** | **HBM** |
| MoE (40L) | MoE: EP Collect (reduce-scatter, BF16) | 40 | 0.00 | 0.00 | 41.94 | 0.000 | 0.000 | 0.279 | **0.279** | 7.5% | ICI |
| MoE (40L) | MoE: EP Dispatch (token AG, FP8) | 40 | 0.00 | 0.00 | 20.97 | 0.000 | 0.000 | 0.200 | **0.200** | 5.3% | ICI |
| Hyper-Conn | HC: `down` + `up` + `inject` + 4-Stream RMSNorm/Comb | 80 | 22.12 | 617.78 | 0.00 | 0.033 | 0.167 | 0.000 | **0.167** | 4.5% | HBM |
| MoE (40L) | MoE: EP Router Logits (AG, FP32) | 40 | 0.00 | 0.00 | 10.49 | 0.000 | 0.000 | 0.160 | **0.160** | 4.3% | ICI |
| Embed/Head | Head: LM Head GEMM + Logits D2D AG + Argmax | 1 | 32.57 | 557.01 | 32.04 | 0.030 | 0.151 | 0.028 | **0.179** | 4.8% | HBM/D2D |
| GDN (30L) | GDN: `in_proj_qkvz` + `out_proj` + Conv1D + SP D2D | 30 | 64.76 | 699.06 | 15.72 | 0.034 | 0.189 | 0.074 | **0.263** | 7.0% | HBM/D2D |
| QSA (10L) | QSA: Flash QK + AV (`FP8 KV`) + Projs + SP D2D | 10 | 26.25 | 538.33 | 5.24 | 0.017 | 0.146 | 0.024 | **0.170** | 4.6% | HBM/D2D |
| MoE (40L) | MoE: Permute/Unperm/Comb + Shared + Router | 40 | 9.43 | 351.80 | 0.00 | 0.009 | 0.095 | 0.000 | **0.095** | 2.5% | HBM |
| PLE (L2) | PLE: N-gram + Conv1D + Projs + D2D AR | 1 | 0.54 | 54.40 | 0.26 | 0.002 | 0.015 | 0.001 | **0.016** | 0.4% | HBM |
| **TOTAL** | **All Ops** | — | **223.6** | **10,967** | **126.7** | — | — | **0.770** | **3.740** | **100.0%** | **HBM 79.4% / ICI+D2D 20.6%** |

*Look at the `#1` row:* Under W8A8 FP8 at `b=64/rep`, **GDN's FP32 recurrent state r+w (`1.098 ms`, 29.3%) is the single largest op in the entire decode step** — beating MoE `FFi+FFg` (`0.734 ms`) and `FFo` (`0.376 ms`)! Notice also how cheap intra-chip 600 GB/s D2D SP collectives are (`0.074 ms` across 30 GDN layers + `0.024 ms` across 10 QSA layers = only **`0.098 ms` = 2.6%** of the step!).

---

## 5. Independent Hand Recomputes & Sensitivities

### 5.1 Eight Asserted Hand Recomputes (`qwen4_v7x16_roofline_model_v2.py` — 8/8 PASS)

| # | Check | Closed-Form Formula | Recomputed | Model Output | Status |
| :---: | :--- | :--- | ---: | ---: | :---: |
| 1 | Largest unsharded prefill MXU op (`HC: input_mix_down`, 81×, BF16 32K) | `81 × 2 × 32768 × 8192 × 256 / 1153.5e12 × 1e3` | **9.651110 ms** | 9.651110 ms | **PASS** |
| 2 | `4×` MXU padding op (`MoE: Routed FFo`, `TP=8 EP=1`, `64→256`, 32K) | `40 × 2 × (32768×8) × 256 × 2048 / 1e9` *(useful: 2,748.78 GF)* | **10,995.116278 GF** | 10,995.116278 GF | **PASS** |
| 3 | `2×` MXU padding op (`QSA Indexer QK Scan`, 10L, 128K, `128→256`) | `10 × 2 × 8192 × 4 × 256 × Σ_{c=0..15}((c+0.5)×2048) / 1153.5e12 × 1e3` | **38.127841 ms** | 38.127841 ms | **PASS** |
| 4 | Decode MoE weight+act read (`FFi+FFg`, `TP=8 EP=8` BF16 `b=64`, `E_hit=27.81`) | `40 × (2×27.8057×2048×512×2 + 64×(2048+512)×2) / 3690e9 × 1e3` | **1.267768 ms** | 1.267768 ms | **PASS** |
| 5 | Decode GDN FP32 state r+w (`DP=4/TP=2/EP=8`, `b=64/rep`, 30L) | `30 × (2×64×16×128×128×4 + 64×6176×2) / 3690e9 × 1e3` | **1.097628 ms** | 1.097628 ms | **PASS** |
| 6 | Intra-chip 600 GB/s D2D `TP=2` AR (30L GDN, `8 × 4096` chunks) | `30 × 8 × 2 × (16.777MB × 0.5 / 600GB/s + 1µs)` | **7.190886 ms** | 7.190886 ms | **PASS** |
| 7 | Layer-2 PLE N-gram table BF16 size (`16` prime heads `>= 10M`, pad `512`) | `160,003,584 × 128 × 2 / 2^30` | **38.147827 GiB** | 38.148 GiB | **PASS** |
| 8 | Model-1 fleet throughput (`4× DP=4/TP=2/EP=8+SP` FP8, `1K/960 c=512`) | `960 / (1/(16/0.01001) + 1/(512/(960×0.00285)))` | **160,704.76 tok/s** | 160,704.8 tok/s | **PASS** |

### 5.2 Key Engineering Sensitivities

1. **Selective FP8 (`qwen4_exp/config.py:130`, MoE+QSA FP8, GDN+HC BF16) vs Full W8A8 FP8 + Unfused Quant (+12%):**
   - Selective FP8 adds only `+6.6 ms` (`123.1 → 129.7 ms`, +5.3%) on `TP=8 EP=8 + HC-SP` 32K prefill and `+0.14 ms` (`2.38 → 2.52 ms`, +5.8%) on `b=64` decode — capturing **85%–93%** of full W8A8's decode win without risking GDN/HC numerical drift! On `DP=4/TP=2/EP=8 + D2D-SP`, selective FP8 is `308.6` vs `286.5 ms` (+7.7%) prefill and `2.53` vs `2.29 ms` (+10.5%) at `b=16`. If online dynamic activation quantization is unfused (`sol_analyzer` `fp8_online_unfused`, `+12%` overhead), `160.7K` Model-1 FP8 throughput scales to `~143.5K tok/s` (still `+34%` over BF16!).
2. **`DP=32/EP=32` Collective Variants (Variant B AG+RS vs Variant A All-to-All) & SparseCore Async Overlap:**
   - **32K Prefill (`mnbt=4096`, FP8):** Variant B AG+RS = **`1,425.6 ms`** vs Variant A A2A `sequential` = `2,836.4 ms` (`1.99×` slower!) vs Variant A A2A `concurrent` bisection floor = `1,494.2 ms` (still slower because `Z=4` has no OCS wraparound!). With **SparseCore async EP overlap**, `50%` overlap drops TTFT to **`854.5 ms` (`1.67×`)** and `100%` overlap drops it to **`283.4 ms` (`5.03×`!)**.
   - **Decode (`c=512`, `b=16/TC`, FP8):** Variant B AG+RS = `3.043 ms`, A2A `sequential` = `3.492 ms`, A2A `concurrent` = `2.837 ms`; `50%` overlap = **`2.405 ms`** (`212.9K tok/s`), `100%` overlap = **`1.768 ms`** (`289.6K tok/s`!).
3. **Fixed Collective Launch Overhead (`13.5 µs` measured in `collective.py` vs `0 µs` SoL) & `90 GB/s` vs `100 GB/s` ICI:**
   - At `b=1` decode, `13.5 µs/collective` adds `+2.23 ms` on `TP=8 + HC-SP` (`0.77 → 3.00 ms`), `+2.77 ms` on `DP=4/TP=2/EP=8 + SP` (`1.07 → 3.83 ms`), and `+1.62 ms` on `DP=32/EP=32` (`1.75 → 3.37 ms`), confirming `b=1` floors are strictly latency ceilings.
   - Using Scaling-Book illustrative `90 GB/s` one-way ICI instead of vendor `100 GB/s` shifts 32K FP8 prefill by `+6.2%` on `TP=8` (`123.1 → 130.7 ms`), `+5.2%` on `DP=4/TP=2/EP=8 + SP` (`286.5 → 301.4 ms`), `+8.5%` on `DP=32/EP=32` (`1,425.6 → 1,547.5 ms`), and **`0.0%`** on zero-ICI `16×(TP=2/EP=2)` (`169.9 ms`).
4. **`MTP k=3` Batch Crossover (`tau = 2.44`, W8A8 FP8, `b_rep = 1 .. 512`):**
   - `TP=8 EP=8 + HC-SP`: **`1.92×`** (`b=1`) → **`1.58×`** (`b=64, c=256`) → **`1.46×`** (`b=128, c=512`) → `1.29×` (`b=256, c=1024`) → `1.17×` (`b=512, c=2048`).
   - `DP=4/TP=2/EP=8 + D2D-SP`: **`1.59×`** (`b=1`) → **`1.80×`** (`b=32, c=512`) → **`1.70×`** (`b=64, c=1024`) → `1.50×` (`b=256, c=4096`) → `1.44×` (`b=512`).
   - `16 × (TP=2, EP=2 + D2D-SP)`: **`1.40×`** (`b=1`) → **`1.60×`** (`b=32, c=512`) → **`1.95×`** (`b=128, c=2048`) → `1.85×` (`b=256`) → `1.73×` (`b=512`).
   - `DP=32/EP=32`: **`1.67×`** (`b=1`) → **`1.46×`** (`b=16, c=512`) → `1.27×` (`b=64, c=2048`) → `1.15×` (`b=512, c=16,384`; crosses `< 1.0×` only if acceptance drops to `tau <= 1.7` at `c >= 2,048` because exposed EP=32 ICI scales linearly with `3b`!).

---

## 6. Caveats, `roofline.py` Unmodelled Components, Step-Model Delta & `tpu7x-16` Optimization Roadmap

### 6.1 Modelling Caveats & `roofline.py` Unmodelled Components

1. **Speed-of-Light ceiling:** `kernel_efficiency = 1.0`, within-op compute/HBM overlap, fully exposed collectives (collectives are `20%–32%` of `b=64` decode and `54%–80%` of 32K prefill on multi-chip topologies). Layout/retile copies (~5%–7% in real profiles), host Python/TorchDynamo dispatch (~9 ms on unoptimized SGLang `c=1`), collective launch overhead (`~13.5 µs`/call), and non-uniform MoE expert routing tails are excluded from the floor.
2. **Layer-1 PLE HC-SP reshard:** Under `--enable-hc-sp`, `qwen4_exp/model.py:213` all-gathers tokens before Layer-1 PLE and re-shards residuals after Layer-1 HC mix (`~1–2 ms` one-time cost at 32K prefill, not charged separately beyond the PLE table AR).
3. **Components unmodelled by bundled `roofline.py` (reported in `unmodelled`):** The bundled `roofline.py` reference runs (`roofline_data.json`, 6 regimes, 314 rows) approximate Qwen4 as 40 GQA+MoE layers with uncompressed DSA on 10 layers and lack ops for **8 Qwen4 components**: (1) **Gated DeltaNet (GDN, 30L)** incl. FP32 recurrent state r+w and chunked WY scan, (2) **GDN & PLE causal `conv1d (k=4)`**, (3) **QSA `4×` pooled-key compression**, (4) **QSA sigmoid output gate (`2× Q` projection)**, (5) **4-stream Hyper-Connections (`hc_count=4`, `[8192->256->8192]`)**, (6) **Layer-2 PLE (`20.48B` N-gram table + projections + dilated conv1d)**, (7) **built-in 1-layer full-attention MTP head (`k=3`)**, and (8) **sparse active-expert decode weight reads (`E_hit(T_ep)`) + outer spine (embed/LM head)**. All 8 are explicitly priced in `qwen4_v7x16_roofline_model_v2.py`.
4. **`serving.py --both` Model 1 vs Model 2 Delta (from `ref_*.serving.txt`):**
   - `ref_tp8_ep8_bf16` (`32K/256 c=64`): Model 1 = `430 out tok/s` (`T_step = 6.57 ms`, Little's Law off by `-5,071` steps) vs Model 2 = **`445 out tok/s` (+3.5%)** (`T_step = 131.9 ms`, fused `58.7 dec + 7,516 pf`, Little's Law `-0.03` steps).
   - `ref_dp4_tp2_ep8_fp8` (`32K/256 c=64`): Model 1 = `1,886 out tok/s` (`T_step = 2.41 ms`) vs Model 2 = **`1,976 out tok/s` (+4.8%)** (`T_step = 31.4 ms`, Little's Law `-0.03` steps).
   - `ref_dp32_ep32_fp8` (`1K/960 c=512`): Model 1 = `174,744 out tok/s` (`T_step = 2.22 ms`) vs Model 2 = **`177,412 out tok/s` (+1.5%)** (`T_step = 2.88 ms`, Little's Law `-1.00` steps).
   - Across all 3 cells, Model 1 and Model 2 agree on **throughput ranking with 0 inversions** and within **1.5%–4.8%** on level; Model 2 accurately exposes the `5×–20×` decode ITL stall during long-context mixed chunked prefill, confirming why **disaggregating prefill (`16× TP=2/EP=2`) from decode (`4× DP=4/TP=2/EP=8`)** or capping `mnbt = 2048` on `DP=32/EP=32` is essential for strict ITL SLOs!

### 6.2 Optimal Parallelism + Precision + MTP Optimization Roadmap for `tpu7x-16`

| Phase | Target Configuration & Code/Kernel Lever | Expected SoL Ceiling (16-Chip `tpu7x-16`) | Engineering Prerequisites & Verification Notes |
| :---: | :--- | :--- | :--- |
| **Phase 0 (Day-1 Baseline, Works Today)** | **`4 × (TP=8, EP=8 + HC-SP)`** in BF16 (`mnbt=8192`) + port v5p Iter 6C patches (`tpu_pallas_qsa`, `mixed_batch`, `ple_state_dynamic_slice`, skip discarded dense `rpa_v3` at `layers/attention/qsa.py:174`) + port Pallas Hyper-Connections kernel (`sglang_iter6_hc_kernel.py` retiled for `mxu_edge=256`) | `32K` TTFT **`141.2 ms`** (`128K`: `615 ms`); `c=1` TPOT **`0.98 ms`**; `1K/960 c=512` **`91.1K out tok/s`** | **Zero engine blockers** (`qwen4_exp/config.py:66` & `layers/moe.py:173` currently reject `dp_size > 1`). `EP=8` avoids `4×` MXU padding on `MoE FFo`; `--enable-hc-sp` cuts HC `8×`. |
| **Phase 1 (Precision Unlock)** | Enable **FP8 KV cache** (`--kv-cache-dtype fp8`, safe only after `ple_state_dynamic_slice.patch`!) + **W8A8 FP8 weights** (start with selective FP8 on MoE + QSA `qkv_proj`/`o_proj` per `qwen4_exp/config.py:130`, then extend to GDN + HC) | **`1.46×–1.60×` decode**, **`1.21×` prefill**, **`1.96×` KV capacity**: `4 × TP=8` reaches **`132.0K out tok/s`** (`1K/960 c=512`), `32K` TTFT **`116.3 ms`**, `c=1` **`0.77 ms`** | Verify fused dynamic activation quantization (avoid `+12%` unfused `ovh_act_quant`) and load-time coarse/per-channel scales (no block-32 VPU dequant!). |
| **Phase 2 (Zero-ICI Sharding Flip + MTP `k=3`)** | (a) Enable **built-in 1-layer full-attention MTP `k=3`** (`tau ≈ 2.44`); (b) Deploy **`16 × (TP=2, EP=2 + D2D-SP)`** (`1` replica/chip, **0.00 ms ICI**, `mnbt=8192`) for long-context / prefill-heavy workloads! | `16 × (TP=2/EP=2)` W8A8 FP8 hits **`3.09 M in tok/s`** (`32K` TTFT **`151.3 ms`**), **`17.7K–18.8K out tok/s`** on `32K/256 c=64` (**`2.4×` vs `4×TP=8`!**), **`178K out tok/s`** on `1K/960 c=512` w/ MTP `k=3`, **`1,168` 128K seqs** | `TP=2` works inside a single physical chip (`dp_size=1` per engine instance, `16` independent vLLM servers behind a router!) — **requires ZERO `dp_size > 1` engine changes!** Ensure `TP=2` binds strictly to intra-chip D2D (`axis 0`), and keep PLE table FP8 or CPU-pinned. |
| **Phase 3 (Peak Balanced Throughput: DP+EP + GDN State Opt)** | Enable **`dp_size > 1` in `qwen4_exp`** (`layers/moe.py:173` + `config.py:66`) with **global-EP PLE sharding / host-RAM pinning** → deploy **`4 × (DP=4/TP=2/EP=8 + D2D-SP)`** W8A8 FP8 + `MTP k=3`; evaluate **BF16 GDN recurrent state** (cuts `#1` decode op `1.10 → 0.55 ms`!) and **SparseCore async EP overlap** (`+55%` on `DP=32/EP=32`) | **`160.7K out tok/s` (`k=1`)** and **`266.5K out tok/s` (`16,654 tok/s/chip`, `MTP k=3`)** on `1K/960 c=512`, **`5,600` 32K / `1,552` 128K seqs**! (With `50%–100%` EP overlap, `DP=32/EP=32` climbs to `213K–290K tok/s` `k=1`!) | Unlocks the highest balanced throughput on `tpu7x-16` while keeping zero cross-host traffic inside each 4-chip host island (`4 × DP=4/TP=2/EP=8`). |
