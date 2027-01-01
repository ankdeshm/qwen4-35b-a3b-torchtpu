# Analytic Cloud TPU v7x-8 (Ironwood, 2×2×2) Training Roofline Report: `Qwen/Qwen4-35B-A3B` on TorchTitan (`torch_tpu`)

**Provenance:** Every performance, memory, and communication number in this report is **modelled** analytically from the verified checkpoint configuration ([qwen4-35b-a3b-config.json](../../../../../docs/qwen4-35b-a3b-config.json)) and TPU model source (`qwen4_exp/*.py`, `hyperconnection_layer.py`), Cloud TPU v7x (Ironwood) hardware specifications retrieved from `tpu-knowledge-base`, and the bundled `cost_estimator/collective.py` library (`kernel_efficiency = 1.0`, within-op compute/HBM overlap, `roofline.py --selftest` 50/50 passing, 14/14 independent hand-recompute assertions passing with `0.00e+00` relative error). No accelerator was touched.

---

## Executive Summary

On an 8-chip Cloud TPU Ironwood slice (`2×2×2` mesh = **2 hosts** × **4 chips** = **8 physical chips / 16 logical TensorCores**, GCP accelerator type `tpu7x-16`, **1,536 GiB** total HBM at **192 GiB/chip** / **96 GiB/TC**, **7,380 GB/s/chip** HBM BW, **2,307 TFLOP/s/chip** BF16 and **4,614 TFLOP/s/chip** native FP8 MXU, **600 GB/s** intra-chip one-way D2D, **1,200 GB/s** bidi ICI/chip with **no OCS wraparound** below `4×4×4`), training **`Qwen/Qwen4-35B-A3B`** (`35.038 B` backbone text params = `91.94%` routed MoE, `2.813 B` active non-embed / `3.322 B` active with untied `248,320`-vocab `lm_head`, plus `20.480 B` Layer-2 PLE N-gram table and `0.854 B` 1-layer MTP head) exhibits **five governing architectural and hardware regimes**:

1. **Pure SimpleFSDP (`DP=16/FSDP=16, EP=1`) Is Severely Weight-Collective-Bound at `T_local ≤ 16,384`:**
   - Every micro-step All-Gathers (`2×` BF16 ZeRO-3) and Reduce-Scatters (`1×` FP32 canonical) all **256 routed experts** (`32.212 B` params → **`244.8 GiB/TC`** wire traffic = **`959.4 ms`** FSDP latency across 40 layers, independent of sequence length and micro-batch size).
   - At `S=4096, b=1` (`T_local=4,096`), the comm-to-compute ratio is **`3.91×` (BF16) / `4.94×` (FP8)**, capping SimpleFSDP at **`8,387 tok/s/chip` (`7.8%` BF16 MFU)** even with full FSDP overlap. At the prime HBM sweet spot `S=8192, b=2` (`T_local=16,384`, SAC), SimpleFSDP with canonical FP32 reductions caps at **`33,543 tok/s/chip` (`32.5%` BF16 MFU)** — switching to MaxText-parity BF16 reductions + FP8 AG lifts `EP=1` to `43,104` (BF16) / `52,495 tok/s/chip` (FP8).
2. **`FSDP + EP=8` (`EFSDP=2, EP=8`) with Multi-Axis Ring-of-Experts (`ep_token_chunks=2`) and Cross-Layer Overlap Is the Overall Throughput Champion:**
   - On `S=8192, b=2` (`T_local=16,384`, `GBS=262K` tok, SAC, `147.4 GiB/chip` = `76.8%` HBM with frozen PLE), `EP=8` drops MoE FSDP collectives **`2.74×`** (`881.5 → 322.2 ms`), raises per-expert batch `M_e` **`8×`** (`512 → 4,096`, `2,048/chunk` — pushing MoE W1 above Ironwood's HBM ridge), and maps `EP=(0,1,2)` and `EFSDP=(3)` onto **100% physically disjoint wire sets**:
     - **BF16 (SAC, unfused HC):** **`46,269 tok/s/chip`** (`370.2K tok/s` slice, **`44.8%` BF16 MFU**; `+37.9%` over SimpleFSDP `EP=1`).
     - **FP8 MoE/Linear (SAC, unfused HC):** **`57,711 tok/s/chip`** (`461.7K tok/s` slice, **`55.9%` BF16-eq MFU / `27.9%` native FP8 MFU**; `+72.1%` over SimpleFSDP `EP=1`).
     - **FP8 MoE/Linear + Fused VMEM Pallas HC + Fused MoE Epilogue + BF16-Red/FP8-AG:** **`77,256 tok/s/chip`** (`618.0K tok/s` slice, **`74.8%` BF16-eq MFU / `37.4%` native FP8 MFU**; **`4.03×`** over serial BF16 SimpleFSDP!).
3. **Ironwood 4D Mesh Discovery — The `D2D Axis Assignment Flip` (`EFSDP-on-D2D` vs `EP-on-D2D`):**
   - On Ironwood's 4D `(D2D=2 @ 600 GB/s, X=2, Y=2, Z=2 @ 50 GB/s/TC eff)` topology, **both** `EFSDP-on-D2D` and `EP-on-D2D` keep `EFSDP` and `EP` on **100% physically disjoint wire sets** for `EP ∈ {2, 4, 8}`.
   - Because `Qwen4-35B-A3B` has an `11.5:1` total-to-active weight ratio, at small/medium micro-batches (`T_local ≤ 8,192`) **MoE `EFSDP` weight bytes exceed `EP` token bytes**: putting `EFSDP=2` on intra-chip D2D (`axis 0`) cuts `EP=8` MoE FSDP **`11.9×`** (`322.2 → 27.0 ms`), boosting `S=4096, b=1, EP=8` by **`+83.2%` in BF16 (`20,100 → 36,826 tok/s/chip`) and `+97.1%` in FP8 (`20,104 → 39,634 tok/s/chip`)** purely via mesh axis ordering. Above `T_local ≥ 16,384` (FP8) / `32,768` (BF16 Full-AC), EP token traffic overtakes weight traffic and **`EP-on-D2D` wins by up to `+30.0%`**.
4. **Top Single-Device Compute/HBM Bottleneck in FP8 Training Is Unfused 4-Stream Hyper-Connections (`33.4%` of Compute+HBM!):**
   - `81` `GatedResidual` boundaries operating on `D_hc = 4 × 2048 = 8,192` with `hc_lowrank = 256` (below Ironwood's `312.6` BF16 / `625.2` FP8 HBM ridge) move **`689.4 GB/TC`** of HBM traffic per step = **`186.8 ms` (`33.4%` of FP8 compute+HBM)** — larger than all 40 layers of Routed MoE (`103.6 ms`, `18.5%`) and all 30 layers of GDN (`128.4 ms`, `23.0%`). A VMEM-resident fused Pallas HC kernel (fwd + bwd VJP) alone unlocks **`+24.8%` FP8 throughput (`57.7K → 72.0K tok/s/chip`)**.
5. **HBM Capacity Walls on `192 GiB/chip` (`96 GiB/TC`) Driven by 4-Stream HC Residuals, 248K Vocab Logits & 20.48B PLE Table:**
   - **No-AC OOMs everywhere** (`179.0 GiB/chip` even at `S=4096, b=1`). **Chunked Cross-Entropy** is mandatory (`V=248,320` materialized FP32 logits alone eat `30.3 GiB/chip` at `T=16K` and `242.5 GiB/chip` at `T=131K`).
   - **SAC fits cleanly up to `T_local = 16,384` (`b=4 @ 4K, b=2 @ 8K, b=1 @ 16K`: `147.4 GiB/chip`)** with frozen row-sharded PLE (`4.77 GiB/chip`). Making the `20.48 B` PLE table trainable with AdamW adds **`+42.92 GiB/chip`** (`116.3 GiB/chip` static) and forces **Full-AC** at `T_local = 16,384`.
   - **Full-AC fits up to `T_local = 32,768` (`b=8 @ 4K, b=4 @ 8K, b=2 @ 16K`: `151.3 GiB/chip`)**. At `T_local ≥ 65,536` (`b=8 @ 8K`, `b=4,8 @ 16K`), even **Full-AC OOMs (`210.4–328.6 GiB/chip`)** because storing 40 layers of `4×`-wider Hyper-Connection boundary residuals `[T, 8192]` alone consumes **`80–160 GiB/chip`**; those cells require host-RAM activation offloading (`full_and_offload` into `tpu7x-standard-4t`'s `960 GB` host RAM) or gradient accumulation.

---

## Reproduce Commands

```bash
SCRIPTS="${TPU_ROOFLINE_SCRIPTS:-/path/to/tpu-roofline}"
ART="${ROOFLINE_ARTIFACT_DIR:-/path/to/roofline-artifacts}"

# 1. Verify bundled roofline.py + cost_estimator/collective.py selftest (50/50 tests)
python3 "$SCRIPTS/roofline.py" --selftest

# 2. Run full training roofline grid sweep (S x b x precision x EP x AC x transport x chunks)
python3 "$ART/qwen4_v7x8_training_roofline.py"

# 3. Run v2 D2D axis-flip sweep, kernel fusion ladder, 24-op breakdown, and 14/14 hand recomputes
python3 "$ART/qwen4_v7x8_training_roofline_v2.py"
```

---

## 1. Inputs & Grounded Hardware / Framework Provenance

### 1.1 Cloud TPU v7x-8 (`2×2×2`, GCP `tpu7x-16`) Hardware Specifications

All hardware specifications are taken from `tpu-knowledge-base` (`hw/v7x/overview.md`, `hw/v7x/memory-buffers.md`, `vpu.md`, queried `2026-12-31`). Note the Google Cloud / GKE naming convention: because Ironwood exposes **2 independent chiplets (TensorCores) per physical chip** (no MegaCore), a **`2×2×2` slice (8 physical chips, 2 `tpu7x-standard-4t` hosts)** exposes **16 logical TPU devices (`tpu7x-16`)**; TorchTitan launches 1 worker process per TensorCore (`world_size = 16`, `LOCAL_WORLD_SIZE = 8`).

| Hardware Field | Per TensorCore (`1` Chiplet) | Per Physical Chip (`2` TCs) | Slice Total (`8` Chips / `16` TCs) | Source (`tpu-knowledge-base`) |
| :--- | ---: | ---: | ---: | :--- |
| Topology / Hosts | `1` TC, `2` SparseCores (`d2d = true`) | `2` TCs, `4` SCs | `2×2×2` mesh (`2` hosts × `4` chips; **no OCS wraparound** below `4×4×4`) | [Cloud TPU 7x](https://docs.cloud.google.com/tpu/docs/tpu7x) (checked 2026-10-03), [GKE Plan TPUs](https://docs.cloud.google.com/kubernetes-engine/docs/concepts/plan-tpus) |
| Peak BF16 MXU | **1,153.5 TFLOP/s** *(derived `/2`)* | **2,307 TFLOP/s** | **18.456 PFLOP/s** | [Cloud TPU 7x](https://docs.cloud.google.com/tpu/docs/tpu7x) |
| Peak FP8 MXU | **2,307.0 TFLOP/s** *(derived `/2`)* | **4,614 TFLOP/s** | **36.912 PFLOP/s** | [Cloud TPU 7x](https://docs.cloud.google.com/tpu/docs/tpu7x), [Ironwood Performance](https://docs.cloud.google.com/tpu/docs/ironwood-performance) |
| Peak VPU (BF16 / FP32) | **18.0** / **9.0 TFLOP/s** *(est. ~2.2 GHz)* | 36.0 / 18.0 TFLOP/s | 288 / 144 TFLOP/s | [Scaling Book — TPUs](https://jax-ml.github.io/scaling-book/tpus/), `vpu.md` |
| HBM Capacity | **96 GiB** (`103,079,215,104` B) | **192 GiB** | **1,536 GiB** (`768 GiB`/host) | [Cloud TPU 7x](https://docs.cloud.google.com/tpu/docs/tpu7x), [tpu_info/device.py](https://github.com/AI-Hypercomputer/cloud-accelerator-diagnostics/blob/main/tpu_info/tpu_info/device.py) |
| HBM Bandwidth | **3,690 GB/s** *(derived `/2`)* | **7,380 GB/s** (~7.37 TB/s) | **59.04 TB/s** (`29.52 TB/s`/host) | [Cloud TPU 7x](https://docs.cloud.google.com/tpu/docs/tpu7x) |
| Intra-Chip D2D (`axis 0`) | **600 GB/s** one-way (`6×` 1D ICI) | Chiplet bridge (`contention=1.0`) | `8` independent D2D links | [Cloud TPU 7x](https://docs.cloud.google.com/tpu/docs/tpu7x) |
| ICI Bandwidth (`axes 1..3`) | **100 GB/s** one-way/link (**50 GB/s** eff/TC at `ici_contention=2.0`) | **1,200 GB/s** bidi (`6` links × `200 GB/s` bidi, `400/axis`) | 4D logical `(2, 2, 2, 2)` mesh | [Cloud TPU 7x](https://docs.cloud.google.com/tpu/docs/tpu7x); `90 GB/s` scaling-book sensitivity in Section 6 |
| MXU / VMEM / SC SPMEM | `2` MXUs at **`256×256`**; **`64 MiB`** VMEM (`65,472 KiB` scoped E1001); **`8 MiB`** SC SPMEM (`16 × 512 KiB`) | `4` MXUs; `128 MiB` VMEM; `4` SCs | `32` MXUs; `1,024 MiB` VMEM | [TPU System Architecture](https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm), [XLA E1001](https://github.com/openxla/xla/blob/main/docs/errors/error_1001.md), [JAX tpu_info.py](https://github.com/jax-ml/jax/blob/ab54161869a7b637c128f8ebb3ca5114755ca140/jax/_src/tpu_info.py) |
| Host VM (`tpu7x-standard-4t`) | — | `4` chips/VM | `2` hosts: `448` vCPUs, **`1,920 GB` RAM**, `100 Gbps` DCN/chip | [Cloud TPU 7x](https://docs.cloud.google.com/tpu/docs/tpu7x) |
| **Assumed Modelling Constants** | `hop_latency=1e-06`, `d2d_hop_latency=1e-06`, `ici_contention=2.0`, `memory_utilization=0.92`, `resident_overhead_gb=4.0` (`8.0 GiB/chip`), `kernel_efficiency=1.0` | — | Usable HBM ceiling: **`84.32 GiB/TC` (`168.64 GiB/chip` after 4 GiB/TC overhead; `176.64 GiB/chip` at 92% raw)** | Carried from `configs/glm-5.2-fp8-8k1k-2x2x2.json` `_provenance` |

**Ironwood Compute/Memory Ridge Points (Per TC):**
- **BF16 Dense Ridge:** `1,153.5 TF / 3,690 GB/s = 312.6 FLOPs/B` (any matmul with narrower dim `< 313` in BF16 — including `HC` `hc_lowrank = 256` and `MoE` at low `M_e` — is strictly HBM-bound).
- **W8A8 FP8 Dense Ridge:** `2,307.0 TF / 3,690 GB/s = 625.2 FLOPs/B` (`2×` steeper; `HC` `256` is `2.4×` below ridge and even `MoE W2` with BF16 output stays HBM-bound up to `M_e ≈ 2,400`).
- **MXU Contraction Padding (`mxu_min_dim = 256`):** Any matmul contracting over dimension $k < 256$ pays $\lceil k/256 \rceil \cdot 256 / k$ wasted MXU cycles — hitting **GDN Chunked Delta Rule (`2.75×` exact)**, **MoE Backward `dW` whenever `M_e_chunk < 256` (`2×–8×`)**, **QSA Indexer (`2×` on `D_idx=128`)**, and **HC `block_inject` `dX` (`64×` on `hc_count=4`)**. Crucially, **QSA attention `D_h = 256` has `1.00×` (zero) MXU padding**.

### 1.2 TorchTitan (`torch_tpu`) Training Grounding & Upstream Gaps

From `tpu-knowledge-base` ([Ironwood TPU7x Recipes](https://github.com/google-pytorch/tpu-agent-suite/blob/main/package/data/knowledgebase/wiki/codebases/torchtitan/doc-concepts/ironwood-tpu7x-recipes.md), [SimpleFSDP](https://github.com/google-pytorch/tpu-agent-suite/blob/main/package/data/knowledgebase/wiki/codebases/torch_tpu/doc-concepts/simple-fsdp.md), [FSDP Sharding](https://github.com/google-pytorch/tpu-agent-suite/blob/main/package/data/knowledgebase/wiki/codebases/torchtitan/concepts/fsdp-sharding.md), [Activation Checkpointing](https://github.com/google-pytorch/tpu-agent-suite/blob/main/package/data/knowledgebase/wiki/codebases/torchtitan/concepts/activation-checkpointing.md), [Float8 Training](https://github.com/google-pytorch/tpu-agent-suite/blob/main/package/data/knowledgebase/wiki/codebases/torchtitan/doc-concepts/float8-training.md), [EP Overlap Graph Chunking](https://github.com/google-pytorch/tpu-agent-suite/blob/main/package/data/knowledgebase/wiki/codebases/torchtitan/doc-concepts/ep-overlap-graph-chunking.md), [Qwen3-30B-A3B TPU7x Recipe](https://github.com/google-pytorch/torchtitan/blob/main/torchtitan/experiments/tpu/recipes/ironwood/qwen3-30b-a3b/tpu7x-4x4x4/README.md)):
- **SimpleFSDP** (`simple_fsdp.data_parallel`) is the compile-first TPU FSDP path using traceable DTensor `redistribute` nodes (no runtime hooks, single XLA graph, sum-reduced gradients requiring loss `/ world_size`). Under `FSDP + EP`, dense parameters shard on full `FSDP = 16`, while routed experts shard on `EP × EFSDP = 16` (`EFSDP = 16 / EP`).
- **Canonical Precision Policy:** FP32 master weights + FP32 AdamW `m, v` + BF16 active weights + **FP32 FSDP reductions (`mixed_precision_reduce = float32`)** = **`18 B/param`** persistent state (or **`16 B/param`** under MaxText-parity `mixed_precision_reduce = bfloat16`).
- **Upstream TPU Gaps (explicitly verified in KB):** (1) All shipped upstream Ironwood TorchTitan recipes currently run pure FSDP (`EP=1`; e.g., `qwen3-30b-a3b` on `4×4×4` measured `18.02%` MaxText / `20.12%` TorchTitan MFU at `10,056 TPS/device`); `MinimalAsyncEP` is CUDA-only, and TPU uses `moe_comm_backend="standard"`. (2) `TpuFloat8LinearConverter` supports native TPU7x rowwise FP8 dense linears (`torch._scaled_mm`, `use_fast_accum=False`), whereas `Float8GroupedExpertsConverter` is currently CUDA/ROCm-gated on upstream TorchTitan — modeling FP8 MoE here therefore defines the **ceiling motivating a TPU Pallas/tokamax FP8 grouped-matmul training kernel**. (3) Upstream `EpOverlapConfig` (`--compile.ep_overlap.*`) is omitted from `TpuGraphTrainer`, and `ring-of-experts` / `ep_token_chunks` are not in the public KB catalog; we model Ring-of-Experts explicitly as chunked multi-axis AG+RS via `collective.py` alongside 1D ring-permute and standard `all_to_all`.

---

## 2. Exact Model Parameter Breakdown (`Qwen/Qwen4-35B-A3B`)

Verified directly against [qwen4-35b-a3b-config.json](../../../../../docs/qwen4-35b-a3b-config.json) and `qwen4_exp/{model.py,layers/attention/attention.py,layers/attention/qsa.py,layers/moe.py,layers/ple.py,ops/ple.py}` plus `hyperconnection_layer.py`.

| Component | Exact Shape / Formula | Total Params | Share (Backbone) | Active / Token | BF16 GiB | AdamW `18 B/p` (`÷16` TC / Chip) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Routed MoE (`40L`)** | `40 × 256 × 3 × 2048 × 512` (top-8 active) | `32,212,254,720` | **91.94%** | `1,006,632,960` | 60.00 GiB | `33.75 / 67.50 GiB` |
| Shared Expert + Gate (`40L`) | `40 × (3 × 2048 × 512 + 2048)` | `125,911,040` | 0.36% | `125,911,040` | 0.23 GiB | `0.13 / 0.26 GiB` |
| Router Gate (`40L`) | `40 × 2048 × 256` | `20,971,520` | 0.06% | `20,971,520` | 0.04 GiB | `0.02 / 0.04 GiB` |
| **GDN Linear Attn (`30L`)** | `30 × ([2048,12288] + [2048,64] + [4096,2048] + conv[8192,4] + 192)` | `1,011,553,920` | 2.89% | `1,011,553,920` | 1.88 GiB | `1.06 / 2.12 GiB` |
| **QSA Full Attn (`10L`)** | `10 × ([2048,9216] + [4096,2048] + idx[2048,640] + 768)` | `285,744,640` | 0.82% | `285,744,640` | 0.53 GiB | `0.30 / 0.60 GiB` |
| **4-Stream HC (`80 + 1`)** | `80 × (2×8192×256 + 8192×4 + 8192) + (2×8192×256 + 8192)` | `343,023,616` | 0.98% | `343,023,616` | 0.64 GiB | `0.36 / 0.72 GiB` |
| Layer-2 PLE Dense (`1L`) | `key[2048,8192] + val[2048,2048] + 3×norm(8192) + conv[8192,4]` | `21,028,864` | 0.06% | `21,028,864` | 0.04 GiB | `0.02 / 0.04 GiB` |
| Input Embedding (untied) | `248,320 × 2,048` *(gather; 0 matmul FLOPs)* | `508,559,360` | 1.45% | *(gather)* | 0.95 GiB | `0.53 / 1.07 GiB` |
| **Untied LM Head** | `248,320 × 2,048` *(dense matmul every token!)* | `508,559,360` | 1.45% | `508,559,360` | 0.95 GiB | `0.53 / 1.07 GiB` |
| **Backbone Text Total** | **All 40 layers + embed + LM head** *(excl. PLE table, MTP, ViT)* | **`35,037,607,040`** | **100.00%** | **`2.813 B`** *(non-emb)* / **`3.322 B`** *(+LM)* | **65.26 GiB** | **`36.71 / 73.42 GiB`** |
| *+ Layer-2 PLE N-Gram Table* | `160,003,584 × 128` (`16` prime slices above `10M`, div `512`) | `20,480,458,752` | *(row-sharded)* | `2,048` *(gather)* | **38.15 GiB** | **`21.46 / 42.92 GiB`** *(AdamW)* or **`2.38 / 4.77 GiB`** *(frozen)* |
| *+ Built-In 1L MTP Head* | `proj[4096,2048] + 1×(QSA + MoE + 2×HC)` | `854,416,128` | *+2.44%* | `~70.3 M` | 1.59 GiB | `0.90 / 1.79 GiB` |
| **Grand Text Total (+MTP+PLE)** | — | **`56,372,481,920`** | — | — | **105.00 GiB** | **`59.06 / 118.13 GiB`** |
| *(Excluded: 27L ViT Vision)* | `depth=27, H=1152, F=4304` (dropped in text-only training) | `~453,000,000` | — | — | `~0.84 GiB` | — |

> **Critical PLE Sharding Rule:** Never FSDP-All-Gather the `20.480 B` (`38.15 GiB` BF16) Layer-2 PLE N-gram table across ranks. It must be **row-sharded (vocab-parallel / SparseCore-sharded)** across all 16 TCs (`10,000,224` rows/TC), communicating only the looked-up `[T_local, 2048]` activations (`~0.1–0.5 ms` RS vs `>100 ms` + `38 GiB` OOM if All-Gathered).

---

## 3. Exact Training FLOPs/Token & Theoretical Peak Ceilings

### 3.1 Algorithmic Training FLOPs/Token (`6 × N_active + Attention + GDN`)

| Component | Formula (Algorithmic Fwd + Bwd = `3×` Fwd) | `S = 4,096` | `S = 8,192` | `S = 16,384` | Share @ `8K` | FP8 Eligible? |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| Routed MoE (`40L, top-8`) | `6 × 40 × 8 × 3 × 2048 × 512` | `6.04 G` | `6.04 G` | `6.04 G` | 27.0% | Yes |
| GDN Projections (`30L`) | `6 × 30 × (2048×12352 + 4096×2048)` | `6.06 G` | `6.06 G` | `6.06 G` | 27.2% | Yes *(excl. `ba`)* |
| **Untied LM Head (`V=248,320`)** | `6 × 2048 × 248,320` | **`3.05 G`** | **`3.05 G`** | **`3.05 G`** | **13.7%** | **No (BF16)** |
| 4-Stream Hyper-Connections (`81`) | `6 × (81 × 2 × 8192 × 256 + 80 × 8192 × 4)` | `2.05 G` | `2.05 G` | `2.05 G` | 9.2% | Yes *(excl. `inj`)* |
| QSA Projections + Indexer (`10L`) | `6 × 10 × (2048×9216 + 4096×2048 + 2048×640)` | `1.71 G` | `1.71 G` | `1.71 G` | 7.7% | Yes *(excl. idx)* |
| Shared Expert + Router + PLE Proj | `6 × (40×3.67M + 20.97M)` | `1.01 G` | `1.01 G` | `1.01 G` | 4.5% | Shared/PLE Yes |
| **Subtotal `6 × N_active` (with LM / non-emb)** | — | **19.93 G** *(16.88 G)* | **19.93 G** *(16.88 G)* | **19.93 G** *(16.88 G)* | **89.3%** | `83.9%` of linear |
| **GDN Core (`30L`, chunk `C=64`)** | `3 × 30 × [6·32·128² + 2·64·32·256 + 2·8192·4]` | `0.38 G` | `0.38 G` | `0.38 G` | 1.7% | **No (BF16/FP32)** |
| **QSA Core Attention (`10L`, Dense Causal)** | `3 × 10 × 4 × 16 × 256 × (S / 2)` | `1.01 G` | `2.01 G` | **`4.03 G`** | **9.0%** *(16.5% @ 16K)* | **No (BF16)** |
| **Total Algorithmic FLOPs/Token (Dense QSA)** | `6 × N_active(+LM) + Attn + GDN` | **`21.32 G`** | **`22.33 G`** | **`24.34 G`** | **100.0%** | **75.0% @ 8K** |
| *Total Algorithmic (Sparse QSA `K=2048`)* | $\bar{K}(S) = \{1536, 1792, 1920\}$ + Indexer scan | *`21.08 G`* | *`21.23 G`* | *`21.32 G`* | — | *78.9% @ 8K* |

### 3.2 Absolute 100% MFU Speed-of-Light Ceilings (`tok/s/chip` & `8`-Chip Slice)

Because `LM Head` (`13.7%`), `QSA FlashAttention` (`9.0%–16.5%`), `GDN Core` (`1.7%`), and `Router/Indexer` remain in BF16 (`2,307 TF/chip`), the **Amdahl mixed-FP8 compute ceiling** sits at **`152.5%–164.7%` BF16-eq MFU** (`76%–82%` of raw `4,614 TF/chip` FP8 peak) even before accounting for SAC recomputation (`+16.7%` compute), HBM-bound ops, or ICI collectives.

| Sequence Length & Attention Mode | Algo GFLOP/tok | FP8-Eligible FLOP Share | **100% BF16 Ceiling** (`tok/s/chip` / Slice) | **Mixed-FP8 Ceiling** (`tok/s/chip` / BF16-eq MFU) | **100% Raw FP8 Ceiling** (`tok/s/chip`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `S = 4,096` (Dense QSA) | `21.32 G` | `78.6%` | **108,207** (`865.7K/s`) | **178,233** (`164.7%`) | 216,414 |
| `S = 8,192` (Dense QSA) | `22.33 G` | `75.0%` | **103,328** (`826.6K/s`) | **165,372** (`160.0%`) | 206,657 |
| `S = 16,384` (Dense QSA) | `24.34 G` | `68.8%` | **94,782** (`758.3K/s`) | **144,516** (`152.5%`) | 189,563 |
| `S = 16,384` (Sparse QSA `K=2048`) | `21.32 G` | `78.6%` | **108,207** (`865.7K/s`) | **178,233** (`164.7%`) | 216,414 |

---

## 4. Per-Chip HBM Budget (`192 GiB/chip` = `96 GiB/TC`) & Activation Checkpointing Map

All numbers are **per physical Ironwood chip (`2` TensorCores = `192.0 GiB` physical; `176.6 GiB` at `92%` utilization threshold)** using canonical TorchTitan `mixed_precision_reduce = fp32` (`18 B/param`), `8.0 GiB/chip` XLA/runtime reserve (`4.0 GiB/TC`), and **Chunked Cross-Entropy (`chunk = 2,048` tokens = `3.8 GiB/chip` peak logits)**.
*(Under `EP=1` SimpleFSDP, add `+10.4 GiB/chip` transient FSDP buffer vs `EP=8` (`12.6 vs 2.2 GiB/chip`). Switching `mixed_precision_reduce` from `fp32` to `bf16` frees `-8.2 GiB/chip` static + `-3.3 GiB/chip` transient at `EP=1`.)*

| `S` | `b` (`TC`) | `T_local/TC` (`GBS` tok) | AC Mode | Static (`Frozen / Train PLE`) | FSDP+EP Buf (`EP=8`) | Saved Activations | Chunked Logits *(vs Mat.)* | **Total HBM (`Frozen PLE`)** | **Total HBM (`Train PLE`)** | Status (`Frozen / Train`) |
| ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `4,096` | `1` | `4,096` (`64K`) | No-AC | `78.2 / 116.3` | `2.2` | `86.8` | `3.8` *(7.6)* | **179.0 GiB** (`93.2%`) | `217.2 GiB` | **OOM / OOM** |
| `4,096` | `1` | `4,096` (`64K`) | **SAC** | `78.2 / 116.3` | `2.2` | **`13.7`** | `3.8` *(7.6)* | **106.0 GiB** (`55.2%`) | **144.1 GiB** (`75.1%`) | **OK / OK** |
| `4,096` | `2` | `8,192` (`131K`) | **SAC** | `78.2 / 116.3` | `2.2` | **`27.5`** | `3.8` *(15.2)* | **119.8 GiB** (`62.4%`) | **157.9 GiB** (`82.3%`) | **OK / OK** |
| `4,096` | `4` | `16,384` (`262K`) | **SAC** | `78.2 / 116.3` | `2.2` | **`55.0`** | `3.8` *(30.3)* | **147.4 GiB** (`76.8%`) | `185.6 GiB` (`96.6%`) | **OK / OOM** |
| `4,096` | `4` | `16,384` (`262K`) | Full-AC | `78.2 / 116.3` | `2.2` | `29.3` | `3.8` *(30.3)* | **121.7 GiB** (`63.4%`) | **159.9 GiB** (`83.3%`) | **OK / OK** |
| `4,096` | `8` | `32,768` (`524K`) | SAC | `78.2 / 116.3` | `2.2` | `110.0` | `3.8` *(60.6)* | `202.7 GiB` (`105.6%`) | `240.8 GiB` | **OOM / OOM** |
| `4,096` | `8` | `32,768` (`524K`) | **Full-AC** | `78.2 / 116.3` | `2.2` | **`58.6`** | `3.8` *(60.6)* | **151.3 GiB** (`78.8%`) | `189.4 GiB` (`98.7%`) | **OK / OOM** |
| `8,192` | `1` | `8,192` (`131K`) | **SAC** | `78.2 / 116.3` | `2.2` | **`27.5`** | `3.8` *(15.2)* | **119.8 GiB** (`62.4%`) | **157.9 GiB** (`82.3%`) | **OK / OK** |
| `8,192` | `2` | `16,384` (`262K`) | No-AC | `78.2 / 116.3` | `2.2` | `347.2` | `3.8` *(30.3)* | `439.6 GiB` (`229%`) | `477.7 GiB` | **OOM / OOM** |
| `8,192` | `2` | `16,384` (`262K`) | **SAC** | `78.2 / 116.3` | `2.2` | **`55.0`** | `3.8` *(30.3)* | **147.4 GiB** (`76.8%`) | `185.6 GiB` (`96.6%`) | **OK / OOM** |
| `8,192` | `2` | `16,384` (`262K`) | Full-AC | `78.2 / 116.3` | `2.2` | `29.3` | `3.8` *(30.3)* | **121.7 GiB** (`63.4%`) | **159.9 GiB** (`83.3%`) | **OK / OK** |
| `8,192` | `4` | `32,768` (`524K`) | **Full-AC** | `78.2 / 116.3` | `2.2` | **`58.6`** | `3.8` *(60.6)* | **151.3 GiB** (`78.8%`) | `189.4 GiB` (`98.7%`) | **OK / OOM** |
| `8,192` | `8` | `65,536` (`1.05M`) | Full-AC | `78.2 / 116.3` | `2.2` | **`117.1`** | `3.8` *(121.2)* | **`210.4 GiB` (`109.6%`)** | `248.5 GiB` | **OOM / OOM** *(Offload)* |
| `16,384` | `1` | `16,384` (`262K`) | **SAC** | `78.2 / 116.3` | `2.2` | **`55.0`** | `3.8` *(30.3)* | **147.4 GiB** (`76.8%`) | `185.6 GiB` (`96.6%`) | **OK / OOM** |
| `16,384` | `2` | `32,768` (`524K`) | **Full-AC** | `78.2 / 116.3` | `2.2` | **`58.6`** | `3.8` *(60.6)* | **151.3 GiB** (`78.8%`) | `189.4 GiB` (`98.7%`) | **OK / OOM** |
| `16,384` | `4` | `65,536` (`1.05M`) | Full-AC | `78.2 / 116.3` | `2.2` | **`117.1`** | `3.8` *(121.2)* | **`210.4 GiB` (`109.6%`)** | `248.5 GiB` | **OOM / OOM** *(Offload)* |
| `16,384` | `8` | `131,072` (`2.10M`) | Full-AC | `78.2 / 116.3` | `2.2` | **`234.3`** | `3.8` *(242.5)* | **`328.6 GiB` (`171.1%`)** | `366.7 GiB` | **OOM / OOM** *(Offload)* |

**Three Architecture-Specific HBM Traps Quantified:**
1. **4-Stream Hyper-Connection Residual Tax (`4×` standard Transformer):** Even under Full-AC, saving only the 40 inter-layer residual inputs `[T_local, 8192]` BF16 takes `640 KiB/tok` = **`80.0 GiB/chip` at `T=65,536`** and **`160.0 GiB/chip` at `T=131,072`** (plus 1 active layer's working set `37–74 GiB/chip`). Running `b=8 @ 8K` or `b=4,8 @ 16K` therefore **requires TorchTitan `full_and_offload` into `tpu7x-standard-4t`'s `960 GB` host RAM** or gradient accumulation (`GA = 2..4` at `b=2`).
2. **248,320-Vocab Materialized Logits Spike:** Without chunked cross-entropy, FP32 logits `[T_local, 248320]` add `+30.3 GiB/chip` at `T=16K` (causing SAC at `S=8192, b=2` to hit `174 GiB/chip` borderline OOM) and `+60.6 GiB/chip` at `T=32K` (instant OOM even under Full-AC).
3. **Trainable PLE AdamW State (`+42.92 GiB/chip`):** Keeping the `20.48 B` PLE table frozen during SFT/CPT (or using Adafactor/SGD without FP32 2nd moments) frees `38.15 GiB/chip` — the exact margin that keeps `SAC` fitting at `T_local = 16,384` and `Full-AC` fitting at `T_local = 32,768`.

---

## 5. Complete Training Roofline Sweep Across `S`, `b`, Precision, Sharding & Overlap

All rows below use the **tightest fitting AC policy** (`SAC` for `T_local ≤ 16,384`, `Full-AC` for `T_local ≥ 32,768`), frozen row-sharded PLE, canonical `FP32` FSDP reductions, `BF16` FSDP All-Gather, **Multi-Axis Ring-of-Experts (`ep_token_chunks = 2`)** with standard `EP-on-D2D` axis layout, and unfused XLA Hyper-Connections. *(See Section 6 for the **`+83%–97%` `EFSDP-on-D2D` axis flip** and Section 8 for the **`+34%` kernel fusion ladder**!)*

### 5.1 `seq_len = 4,096` (`21.32 GFLOP/tok`, `100%` BF16 Ceiling = `108,207 tok/s/chip`)

| `b` (`AC`) | Prec | Sharding | HBM/chip | Wire `AG / RS / EP` (`GiB/TC`) | `Comp` (ms) | `FSDP` (ms) | `EP` (ms) | `C/C` Ratio | **Zero-Comm** (`tok/s/c`) | **Serial** (`tok/s/c`) | **FSDP-Ovl** (`tok/s/c`) | **Full-Ovl** (`tok/s/c`) | **MFU (`B16 / F8`)** | Bound (`Full-Ovl`) |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `1` (`SAC`) | BF16 | `SimpleFSDP (EP=1)` | `116.4G` | `122.4 / 122.4 / 0.0` | `245.2` | `959.2` | `0.0` | `3.91` | `33,407` | `6,801` | `8,387` | `8,387` | `7.8% / 3.9%` | `FSDP-ICI` |
| `1` (`SAC`) | BF16 | `FSDP + EP=2` | `110.5G` | `62.4 / 62.4 / 2.8` | `236.5` | `829.7` | `5.5` | `3.53` | `34,640` | `7,644` | `9,635` | `9,697` | `9.0% / 4.5%` | `FSDP-ICI` |
| `1` (`SAC`) | BF16 | `FSDP + EP=4` | `107.5G` | `32.4 / 32.4 / 8.4` | `204.5` | `561.2` | `46.1` | `2.97` | `40,062` | `10,092` | `13,271` | `14,335` | `13.2% / 6.6%` | `FSDP-ICI` |
| `1` (`SAC`) | BF16 | **`FSDP + EP=8`** | `106.0G` | `17.4 / 17.4 / 19.7` | `188.5` | `400.0` | `93.2` | `2.62` | `43,464` | `12,017` | `16,377` | **`20,100`** | `18.6% / 9.3%` | `FSDP-ICI` *(EFSDP-D2D: `36,826`!)* |
| `1` (`SAC`) | FP8 | **`FSDP + EP=8`** | `106.0G` | `17.4 / 17.4 / 17.5` | `155.0` | `400.0` | `83.0` | `3.12` | `52,849` | `12,840` | `16,718` | **`20,104`** | `18.6% / 9.3%` | `FSDP-ICI` *(EFSDP-D2D: `39,634`!)* |
| `2` (`SAC`) | BF16 | `SimpleFSDP (EP=1)` | `130.2G` | `122.4 / 122.4 / 0.0` | `407.8` | `959.3` | `0.0` | `2.35` | `40,173` | `11,984` | `16,774` | `16,774` | `15.5% / 7.8%` | `FSDP-ICI` |
| `2` (`SAC`) | BF16 | `FSDP + EP=4` | `121.3G` | `32.4 / 32.4 / 16.9` | `358.4` | `561.2` | `91.3` | `1.82` | `45,719` | `16,208` | `24,729` | `28,653` | `26.5% / 13.2%` | `FSDP-ICI` |
| `2` (`SAC`) | BF16 | **`FSDP + EP=8`** | `119.8G` | `17.4 / 17.4 / 39.4` | `351.4` | `400.0` | `185.0` | `1.67` | `46,626` | `17,496` | `27,673` | **`40,139`** | `37.1% / 18.5%` | `FSDP-ICI` *(EFSDP-D2D: `44,972`)* |
| `2` (`SAC`) | FP8 | **`FSDP + EP=8`** | `119.8G` | `17.4 / 17.4 / 35.0` | `282.3` | `400.0` | `164.6` | `2.00` | `58,036` | `19,344` | `28,660` | **`40,151`** | `37.1% / 18.6%` | `FSDP-ICI` *(EFSDP-D2D: `49,230`)* |
| `4` (`SAC`) | BF16 | `SimpleFSDP (EP=1)` | `157.7G` | `122.4 / 122.4 / 0.0` | `733.1` | `959.4` | `0.0` | `1.31` | `44,700` | `19,361` | `33,543` | `33,543` | `31.0% / 15.5%` | `FSDP-ICI` |
| `4` (`SAC`) | BF16 | `FSDP + EP=2` | `151.9G` | `62.4 / 62.4 / 11.2` | `698.1` | `829.9` | `20.6` | `1.22` | `46,936` | `21,159` | `37,858` | `38,776` | `35.8% / 17.9%` | `FSDP-ICI` |
| `4` (`SAC`) | BF16 | `FSDP + EP=4` | `148.9G` | `32.4 / 32.4 / 33.8` | `684.2` | `561.3` | `181.6` | `1.09` | `47,893` | `22,960` | `37,413` | `47,125` | `43.6% / 21.8%` | `MXU+HC-HBM` |
| `4` (`SAC`) | BF16 | **`FSDP + EP=8`** | `147.4G` | `17.4 / 17.4 / 78.8` | `682.2` | `400.2` | `368.6` | `1.13` | `48,030` | `22,583` | `30,976` | **`47,385`** | **`43.8% / 21.9%`** | `MXU+HC-HBM` |
| `4` (`SAC`) | FP8 | `SimpleFSDP (EP=1)` | `157.7G` | `122.4 / 122.4 / 0.0` | `600.0` | `959.4` | `0.0` | `1.60` | `54,616` | `21,013` | `33,543` | `33,543` | `31.0% / 15.5%` | `FSDP-ICI` |
| `4` (`SAC`) | FP8 | `FSDP + EP=4` | `148.9G` | `32.4 / 32.4 / 30.0` | `546.3` | `561.3` | `161.6` | `1.32` | `59,983` | `25,818` | `44,710` | `57,251` | `52.9% / 26.5%` | `FSDP-ICI` |
| `4` (`SAC`) | FP8 | **`FSDP + EP=8`** | `147.4G` | `17.4 / 17.4 / 70.0` | `542.1` | `400.2` | `327.8` | `1.34` | `60,449` | `25,800` | `37,368` | **`59,457`** | **`54.9% / 27.5%`** | `MXU+HC-HBM` |
| `8` (`Full`) | BF16 | `SimpleFSDP (EP=1)` | `161.2G` | `122.4 / 122.4 / 0.0` | `1,495.0` | `959.6` | `0.0` | `0.64` | `43,837` | `26,699` | `43,331` | `43,331` | `40.0% / 20.0%` | `MXU+HC-HBM` |
| `8` (`Full`) | BF16 | `FSDP + EP=4` | `152.8G` | `32.4 / 32.4 / 101.2` | `1,419.9` | `561.6` | `543.5` | `0.78` | `46,154` | `25,955` | `33,209` | `45,723` | `42.3% / 21.1%` | `MXU+HC-HBM` |
| `8` (`Full`) | FP8 | `FSDP + EP=2` | `155.8G` | `62.4 / 62.4 / 28.8` | `1,135.0` | `830.1` | `52.2` | `0.78` | `57,742` | `32,487` | `54,513` | `56,970` | `52.6% / 26.3%` | `MXU+HC-HBM` |
| `8` (`Full`) | FP8 | **`FSDP + EP=8`** | `151.3G` | `17.4 / 17.4 / 201.2` | `1,122.3` | `400.4` | `940.6` | `1.19` | `58,392` | `26,605` | `31,662` | **`57,730`** | `53.4% / 26.7%` | `MXU+HC-HBM` |

### 5.2 `seq_len = 8,192` (`22.33 GFLOP/tok`, `100%` BF16 Ceiling = `103,328 tok/s/chip`)

| `b` (`AC`) | Prec | Sharding | HBM/chip | Wire `AG / RS / EP` (`GiB/TC`) | `Comp` (ms) | `FSDP` (ms) | `EP` (ms) | `C/C` Ratio | **Zero-Comm** (`tok/s/c`) | **Serial** (`tok/s/c`) | **FSDP-Ovl** (`tok/s/c`) | **Full-Ovl** (`tok/s/c`) | **MFU (`B16 / F8`)** | Bound (`Full-Ovl`) |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `1` (`SAC`) | BF16 | `SimpleFSDP (EP=1)` | `130.2G` | `122.4 / 122.4 / 0.0` | `416.2` | `959.3` | `0.0` | `2.31` | `39,368` | `11,912` | `16,774` | `16,774` | `16.2% / 8.1%` | `FSDP-ICI` |
| `1` (`SAC`) | BF16 | **`FSDP + EP=8`** | `119.8G` | `17.4 / 17.4 / 39.4` | `359.7` | `400.0` | `185.0` | `1.63` | `45,545` | `17,341` | `27,673` | **`40,139`** | `38.8% / 19.4%` | `FSDP-ICI` |
| `1` (`SAC`) | FP8 | **`FSDP + EP=8`** | `119.8G` | `17.4 / 17.4 / 35.0` | `290.6` | `400.0` | `164.6` | `1.94` | `56,370` | `19,155` | `28,660` | **`40,151`** | `38.9% / 19.4%` | `FSDP-ICI` |
| `2` (`SAC`) | BF16 | `SimpleFSDP (EP=1)` | `157.7G` | `122.4 / 122.4 / 0.0` | `749.7` | `959.4` | `0.0` | `1.28` | `43,706` | `19,172` | `33,543` | `33,543` | `32.5% / 16.2%` | `FSDP-ICI` |
| `2` (`SAC`) | BF16 | `FSDP + EP=2` | `151.9G` | `62.4 / 62.4 / 11.2` | `714.8` | `829.9` | `20.6` | `1.19` | `45,841` | `20,934` | `37,858` | `38,776` | `37.5% / 18.8%` | `FSDP-ICI` *(EFSDP-D2D: `45,106`)* |
| `2` (`SAC`) | BF16 | `FSDP + EP=4` | `148.9G` | `32.4 / 32.4 / 33.8` | `700.9` | `561.3` | `181.6` | `1.06` | `46,753` | `22,695` | `36,714` | `46,021` | `44.5% / 22.3%` | `MXU+HC-HBM` |
| `2` (`SAC`) | BF16 | **`FSDP + EP=8`** | `147.4G` | `17.4 / 17.4 / 78.8` | `698.9` | `400.2` | `368.6` | `1.10` | `46,884` | `22,326` | `30,495` | **`46,269`** | **`44.8% / 22.4%`** | `MXU+HC-HBM` |
| `2` (`SAC`) | FP8 | `SimpleFSDP (EP=1)` | `157.7G` | `122.4 / 122.4 / 0.0` | `616.7` | `959.4` | `0.0` | `1.56` | `53,138` | `20,791` | `33,543` | `33,543` | `32.5% / 16.2%` | `FSDP-ICI` |
| `2` (`SAC`) | FP8 | `FSDP + EP=2` | `151.9G` | `62.4 / 62.4 / 10.0` | `581.7` | `829.9` | `18.4` | `1.46` | `56,328` | `22,915` | `37,956` | `38,776` | `37.5% / 18.8%` | `FSDP-ICI` |
| `2` (`SAC`) | FP8 | `FSDP + EP=4` | `148.9G` | `32.4 / 32.4 / 30.0` | `563.0` | `561.3` | `161.6` | `1.28` | `58,205` | `25,483` | `44,610` | `57,088` | `55.2% / 27.6%` | `MXU+HC-HBM` |
| `2` (`SAC`) | FP8 | **`FSDP + EP=8`** | `147.4G` | `17.4 / 17.4 / 70.0` | `558.8` | `400.2` | `327.8` | `1.30` | `58,644` | `25,466` | `36,670` | **`57,711`** | **`55.9% / 27.9%`** | `MXU+HC-HBM` |
| `2` (`SAC`) | FP8 | *Ref: `EP=16 (EFSDP=1)`* | `146.7G` | `9.9 / 9.9 / 150.0` | `557.7` | `77.9` | `589.3` | `1.20` | `58,754` | `26,751` | `28,545` | `48,776` | `47.2% / 23.6%` | **`EP-ICI`** *(over-sharded!)* |
| `4` (`Full`) | BF16 | `SimpleFSDP (EP=1)` | `161.2G` | `122.4 / 122.4 / 0.0` | `1,537.9` | `959.6` | `0.0` | `0.62` | `42,614` | `26,240` | `42,136` | `42,136` | `40.8% / 20.4%` | `MXU+HC-HBM` |
| `4` (`Full`) | BF16 | `FSDP + EP=4` | `152.8G` | `32.4 / 32.4 / 101.2` | `1,462.8` | `561.6` | `543.5` | `0.76` | `44,801` | `25,522` | `32,503` | `44,394` | `43.0% / 21.5%` | `MXU+HC-HBM` |
| `4` (`Full`) | FP8 | `FSDP + EP=2` | `155.8G` | `62.4 / 62.4 / 28.8` | `1,177.9` | `830.1` | `52.2` | `0.75` | `55,639` | `31,811` | `52,635` | `54,922` | `53.2% / 26.6%` | `MXU+HC-HBM` |
| `4` (`Full`) | FP8 | **`FSDP + EP=8`** | `151.3G` | `17.4 / 17.4 / 201.2` | `1,165.2` | `400.4` | `940.6` | `1.15` | `56,243` | `26,150` | `31,019` | **`55,628`** | `53.8% / 26.9%` | `MXU+HC-HBM` |
| `8` (`Full`) | FP8 | `FSDP + EP=4` *(OOM)* | **`211.9G`** | `32.4 / 32.4 / 172.5` | `2,312.1` | `562.0` | `924.9` | `0.64` | `56,689` | `34,501` | `40,367` | *`56,304`* | *`54.5% / 27.2%`* | **OOM** *(needs offload)* |

### 5.3 `seq_len = 16,384` (`24.34 GFLOP/tok` Dense QSA; `100%` BF16 Ceiling = `94,782 tok/s/chip`)

| `b` (`AC`) | Prec | Sharding | HBM/chip | Wire `AG / RS / EP` (`GiB/TC`) | `Comp` (ms) | `FSDP` (ms) | `EP` (ms) | `C/C` Ratio | **Zero-Comm** (`tok/s/c`) | **Serial** (`tok/s/c`) | **FSDP-Ovl** (`tok/s/c`) | **Full-Ovl** (`tok/s/c`) | **MFU (`B16 / F8`)** | Bound (`Full-Ovl`) |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `1` (`SAC`) | BF16 | `SimpleFSDP (EP=1)` | `157.7G` | `122.4 / 122.4 / 0.0` | `783.1` | `959.4` | `0.0` | `1.23` | `41,844` | `18,805` | `33,543` | `33,543` | `35.4% / 17.7%` | `FSDP-ICI` |
| `1` (`SAC`) | BF16 | `FSDP + EP=2` | `151.9G` | `62.4 / 62.4 / 11.2` | `748.2` | `829.9` | `20.6` | `1.14` | `43,797` | `20,497` | `37,858` | `38,776` | `40.9% / 20.5%` | `FSDP-ICI` |
| `1` (`SAC`) | BF16 | `FSDP + EP=4` | `148.9G` | `32.4 / 32.4 / 33.8` | `734.2` | `561.3` | `181.6` | `1.01` | `44,629` | `22,182` | `35,391` | `43,961` | `46.4% / 23.2%` | `MXU+HC-HBM` |
| `1` (`SAC`) | BF16 | **`FSDP + EP=8`** | `147.4G` | `17.4 / 17.4 / 78.8` | `732.3` | `400.2` | `368.6` | `1.05` | `44,748` | `21,830` | `29,576` | **`44,187`** | **`46.6% / 23.3%`** | `MXU+HC-HBM` |
| `1` (`SAC`) | FP8 | `SimpleFSDP (EP=1)` | `157.7G` | `122.4 / 122.4 / 0.0` | `650.0` | `959.4` | `0.0` | `1.48` | `50,411` | `20,360` | `33,543` | `33,543` | `35.4% / 17.7%` | `FSDP-ICI` |
| `1` (`SAC`) | FP8 | `FSDP + EP=4` | `148.9G` | `32.4 / 32.4 / 30.0` | `596.3` | `561.3` | `161.6` | `1.21` | `54,949` | `24,839` | `42,672` | `53,952` | `56.9% / 28.5%` | `MXU+HC-HBM` |
| `1` (`SAC`) | FP8 | **`FSDP + EP=8`** | `147.4G` | `17.4 / 17.4 / 70.0` | `592.1` | `400.2` | `327.8` | `1.23` | `55,340` | `24,822` | `35,350` | **`54,508`** | **`57.5% / 28.8%`** | `MXU+HC-HBM` |
| `2` (`Full`) | BF16 | `SimpleFSDP (EP=1)` | `161.2G` | `122.4 / 122.4 / 0.0` | `1,623.7` | `959.6` | `0.0` | `0.59` | `40,363` | `25,369` | `39,933` | `39,933` | `42.1% / 21.1%` | `MXU+HC-HBM` |
| `2` (`Full`) | BF16 | `FSDP + EP=4` | `152.8G` | `32.4 / 32.4 / 101.2` | `1,548.6` | `561.6` | `543.5` | `0.71` | `42,319` | `24,697` | `31,176` | `41,956` | `44.3% / 22.1%` | `MXU+HC-HBM` |
| `2` (`Full`) | FP8 | `FSDP + EP=2` | `155.8G` | `62.4 / 62.4 / 28.8` | `1,263.7` | `830.1` | `52.2` | `0.70` | `51,862` | `30,539` | `49,242` | `51,238` | `54.1% / 27.0%` | `MXU+HC-HBM` |
| `2` (`Full`) | FP8 | **`FSDP + EP=8`** | `151.3G` | `17.4 / 17.4 / 201.2` | `1,251.0` | `400.4` | `940.6` | `1.07` | `52,386` | `25,284` | `29,808` | **`51,853`** | `54.7% / 27.4%` | `MXU+HC-HBM` |
| `4` (`Full`) | FP8 | `FSDP + EP=4` *(OOM)* | **`211.9G`** | `32.4 / 32.4 / 172.5` | `2,483.7` | `562.0` | `924.9` | `0.60` | `52,773` | `33,010` | `38,341` | *`52,439`* | *`55.3% / 27.7%`* | **OOM** *(needs offload)* |
| `8` (`Full`) | FP8 | `FSDP + EP=2` *(OOM)* | **`333.1G`** | `62.4 / 62.4 / 115.0` | `4,949.1` | `831.5` | `206.5` | `0.21` | `52,968` | `43,785` | `50,699` | *`52,794`* | *`55.7% / 27.9%`* | **OOM** *(needs offload)* |

*Sparse QSA (`K_idx=2048`) delta at `S=16,384, b=2, FP8, EP=8`:* Cuts QSA core attention FLOPs `4.27×`, reducing step compute `1,163.9 → 1,065.9 ms` and lifting throughput **`+9.1%`** (`55,777 → 60,853 tok/s/chip` under SAC if offloaded; `+8.5%` under Full-AC).

---

## 6. Deep Dive: ICI / D2D Collectives, D2D Axis Flip & Ring-of-Experts Physics

### 6.1 Non-Linear `collective.py` Scaling on Ironwood's 4D `(2, 2, 2, 2)` Mesh

A naive `1/EP` manual ring formula dramatically misprices Ironwood `2×2×2` because shrinking `EFSDP` from `16 → 8 → 4 → 2` removes orthogonal interconnect axes (`3× ICI + D2D` → `3× ICI` → `2× ICI` → `1× ICI`). Using `cost_estimator/collective.py` directly:

| Sharding | `EFSDP` Axes (`AlgBW / TC`) | `EP` Axes (`AlgBW / TC`) | Physically Disjoint? | MoE `EFSDP` Time (`40L`, `2×BF16 AG + FP32 RS`) | MoE `EFSDP` Speedup vs `EP=1` |
| :--- | :--- | :--- | :---: | ---: | ---: |
| `SimpleFSDP (EP=1)` | `(0,1,2,3)` (`290.8 GB/s`) | — | — | `881.5 ms` | `1.00×` |
| `EP=2` (`EP-on-D2D`) | `(1,2,3)` (`171.0 GB/s`) | `(0,)` (`1,192.8 GB/s`) | **Yes** | `752.0 ms` | `1.17×` |
| `EP=2` (`EFSDP-on-D2D`) | `(0,2,3)` (`247.8 GB/s`) | `(1,)` (`100.0 GB/s`) | **Yes** | `490.0 ms` | `1.80×` |
| `EP=4` (`EP-on-D2D`) | `(2,3)` (`133.2 GB/s`) | `(0,1)` (`266.7 GB/s`) | **Yes** | `483.4 ms` | `1.82×` |
| `EP=4` (`EFSDP-on-D2D`) | `(0,1)` (`266.7 GB/s`) | `(2,3)` (`133.2 GB/s`) | **Yes** | `241.0 ms` | `3.66×` |
| `EP=8` (`EP-on-D2D`) | `(3,)` (`100.0 GB/s`) | `(0,1,2)` (`262.1 GB/s`) | **Yes** | `322.2 ms` | `2.74×` |
| **`EP=8` (`EFSDP-on-D2D`)** | **`(0,)` (`1,192.8 GB/s`)** | **`(1,2,3)` (`171.0 GB/s`)** | **Yes** | **`27.0 ms`** | **`32.6×`** |
| `EP=16` (`EFSDP=1`) | — | `(0,1,2,3)` (`290.8 GB/s`) | — | `0.0 ms` | `∞` |

### 6.2 The Ironwood `D2D Axis Assignment Flip` (`EFSDP-on-D2D` vs `EP-on-D2D`)

| Regime | `EP` | `EP-on-D2D` (`FSDP / EP` ms → `tok/s/chip`) | `EFSDP-on-D2D` (`FSDP / EP` ms → `tok/s/chip`) | Winner & Gain |
| :--- | ---: | ---: | ---: | :--- |
| `S=4096, b=1, SAC, BF16` | `8` | `400.0 / 93.2` → `20,100` (`18.6%`) | `104.7 / 142.4` → **`36,826` (`34.0%`)** | **`EFSDP-on-D2D` (`+83.2%`)** |
| `S=4096, b=1, SAC, FP8` | `8` | `400.0 / 83.0` → `20,104` (`18.6%`) | `104.7 / 126.7` → **`39,634` (`36.6%`)** | **`EFSDP-on-D2D` (`+97.1%`)** |
| `S=4096, b=2, SAC, BF16` | `4` | `561.2 / 91.3` → `28,653` (`26.5%`) | `318.9 / 182.2` → **`44,891` (`41.5%`)** | **`EFSDP-on-D2D` (`+56.7%`)** |
| `S=4096, b=2, SAC, FP8` | `8` | `400.0 / 164.6` → `40,151` (`37.1%`) | `104.8 / 252.0` → **`49,230` (`45.5%`)** | **`EFSDP-on-D2D` (`+22.6%`)** |
| `S=8192, b=2, SAC, BF16` | `2` | `829.9 / 20.6` → `38,776` (`37.5%`) | `567.9 / 242.1` → **`45,106` (`43.7%`)** | **`EFSDP-on-D2D` (`+16.3%`)** |
| `S=8192, b=2, SAC, FP8` | `8` | `400.2 / 327.8` → **`57,711` (`55.9%`)** | `104.9 / 502.5` → `56,011` (`54.2%`) | **`EP-on-D2D` (`+3.0%`)** |
| `S=8192, b=4, Full-AC, BF16` | `8` | `400.4 / 1103.8` → **`44,380` (`43.0%`)** | `105.1 / 1693.3` → `36,746` (`35.6%`) | **`EP-on-D2D` (`+20.8%`)** |
| `S=8192, b=4, Full-AC, FP8` | `8` | `400.4 / 940.6` → **`55,628` (`53.8%`)** | `105.1 / 1442.8` → `42,796` (`41.4%`) | **`EP-on-D2D` (`+30.0%`)** |

**Exact Crossover Law:** Put `EFSDP` on D2D (`axis 0`) whenever `T_local ≤ 8,192` (or `EP ≤ 4` at `T_local = 16,384` BF16) because fixed `O(E/EP)` MoE weights dominate wire time; flip `EP` onto D2D (`axis 0`) for `EP = 8` at `T_local ≥ 16,384` (FP8) and all `Full-AC` `T_local ≥ 32,768` runs where token-proportional EP traffic overtakes weight traffic.

### 6.3 EP Transport Comparison (`S=8192, b=2, SAC`): Why Multi-Axis Ring-of-Experts Beats Standard `All-to-All` and 1D Ring

Because `Qwen4-35B-A3B` routes `K = 8` experts per token while `EP ∈ {2, 4, 8}`, undeduplicated `all_to_all` (`elems = T_local × 8 × D`) sends duplicate copies of the same token to the same peer (`4×` worse wire volume at `EP=2`, `2×` worse at `EP=4`), and sequential multi-axis `all_to_all` suffers `COLLECTIVE.md Section 2.4` bisection penalties:

| `EP` | Transport (`S=8192, b=2, SAC`) | EP Time (`BF16 / FP8`, ms) | EP Wire (`BF16 / FP8`, GiB/TC) | **Full-Ovl `tok/s/chip` (`BF16 / FP8`)** | Slowdown vs Multi-Axis RoE |
| ---: | :--- | ---: | ---: | ---: | ---: |
| `2` | **Multi-Axis Ring-of-Experts (`AG+RS`)** | **`20.6 / 18.4`** | `11.2 / 10.0` | `38,776 / 38,776` | `1.00×` *(1D ring identical on D2D)* |
| `2` | Standard `all_to_all` (`K=8`) | `71.9 / 63.0` | `40.0 / 35.0` | `38,761 / 38,764` | `3.49×` slower EP leg |
| `4` | **Multi-Axis Ring-of-Experts (`AG+RS`)** | **`181.6 / 161.6`** | `33.8 / 30.0` | **`46,021 / 57,088`** | **`1.00×`** |
| `4` | 1D Hamiltonian Ring (`collective-permute`) | `725.7 / 645.2` | `33.8 / 30.0` | `40,049 / 44,452` | `4.00×` slower EP (`-22%` FP8 step) |
| `4` | Standard `all_to_all` (`conc` / `seq`) | `859.6 / 931.2` (`752 / 815` FP8) | `60.0 / 52.5` | `34,387 / 31,970` (`38.8K / 36.1K`) | `4.7×–5.1×` slower EP (`-32%` to `-37%` step) |
| `8` | **Multi-Axis Ring-of-Experts (`AG+RS`)** | **`368.6 / 327.8`** | `78.8 / 70.0` | **`46,269 / 57,711`** | **`1.00×`** |
| `8` | Standard `all_to_all` (`concurrent`) | `860.0 / 752.6` | `70.0 / 61.2` | `34,484 / 38,908` | `2.33×` slower EP (`-33%` FP8 step) |
| `8` | 1D Hamiltonian Ring (`collective-permute`) | `1,693.4 / 1,505.5` | `78.8 / 70.0` | `18,318 / 20,483` | `4.59×` slower EP (`-65%` FP8 step) |
| `8` | Standard `all_to_all` (`sequential`) | `1,790.5 / 1,566.8` | `70.0 / 61.2` | `17,369 / 19,722` | `4.86×` slower EP (`-66%` FP8 step) |

### 6.4 Exact `ep_token_chunks` Sizing Bound (`M_e_chunk ≥ 256` & Weight Re-Read Floor)

Splitting `T_local` into `C_tok = ep_token_chunks` chunks cuts EP buffer HBM and pipeline bubble by `1/C_tok`, **but** shrinks per-expert chunk batch size to $M_{e,\text{chunk}} = \frac{\text{EP} \cdot T_{\text{local}} \cdot K}{E \cdot C_{\text{tok}}} = \frac{\text{EP} \cdot T_{\text{local}}}{32 \cdot C_{\text{tok}}}$, triggering HBM weight re-reads (below `~636–800`) and **`2×–8×` MXU backward `dW` contraction padding** below `256`:

| Regime | `EP` | `C_tok` | `M_e_chunk` | `dW` MXU Pad | MoE W1 AI (`FLOPs/B`, FP8) | MoE Time (`BF16 / FP8`, ms) | Optimal `C_tok` Rule |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `S=4096, b=1` (`T=4K`) | `2` | `1 / 2 / 4` | `256 / 128 / 64` | **`1.0× / 2.0× / 4.0×`** | `293 / 171 / 93` | `58.2 / 90.2 / 154.2` (`41.8 / 62.2 / 102.9`) | **Cap at `C_tok = 1`** (`C=2` triggers `2×` `dW` pad!) |
| `S=4096, b=1` (`T=4K`) | `8` | `1 / 2 / 4 / 8` | `1024 / 512 / 256 / 128` | `1.0× / 1.0× / 1.0× / 2.0×` | `630 / 455 / 293 / 171` | `38.7 / 42.2 / 58.2 / 90.2` (`27.0 / 31.6 / 41.8 / 62.2`) | **`C_tok = 2`** (keeps `M_e=512`, low bubble) |
| `S=8192, b=2` (`T=16K`) | `8` | `1 / 2 / 4 / 8` | `4096 / 2048 / 1024 / 512` | `1.0× / 1.0× / 1.0× / 1.0×` | `886 / 780 / 630 / 455` | `152.9 / 152.9 / 154.8 / 168.8` (`102.6 / 103.6 / 107.8 / 126.6`) | **`C_tok = 2` (sweet spot)** or `4` (`C=8` drops below FP8 HBM ridge!) |

---

## 7. Granular Per-Op Compute & HBM Breakdown (`S=8192, b=2, EP=8, SAC`)

Full 24-operator accounting per TensorCore (`T_local = 16,384`, `ep_token_chunks = 2`, `M_e_chunk = 2,048`, unfused HC, canonical FP32-reduce):

| Operator | Cnt | MXU Pad | HBM (`FP8`, GB) | BF16 Time (ms) | BF16 Share | **FP8 Time (ms)** | **FP8 Share** | **FP8 Bound** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **HC: GroupedRMSNorm + Mix + Combine** | `81` | `1.00×` | **`478.4`** | `129.63` | `18.5%` | **`129.63`** | **`23.2%`** | **HBM** |
| **LM Head `[2048 → 248,320]`** | `1` | `1.00×` | `27.7` | `43.34` | `6.2%` | **`43.34`** | **`7.8%`** | **MXU (BF16)** |
| **GDN: `in_proj_qkvz`** | `30` | `1.00×` | `45.0` | `85.79` | `12.3%` | **`42.89`** | **`7.7%`** | **MXU (FP8)** |
| **GDN: Chunked Delta Rule (`C=64`)** | `30` | **`2.75×`** | **`155.0`** | `42.01` | `6.0%` | **`42.01`** | **`7.5%`** | **HBM** *(FP32 state)* |
| **MoE: Routed W1 (`Gate+Up`)** | `80` | `1.00×` | `112.7` | `76.26` | `10.9%` | **`38.13`** | **`6.8%`** | **MXU (FP8)** |
| **MoE: Token Permute + Unpermute** | `40` | `1.00×` | **`128.8`** | `34.92` | `5.0%` | **`34.92`** | **`6.2%`** | **HBM** |
| **QSA: Core FlashAttention (Dense Causal)** | `10` | `1.00×` | `10.6` | `33.36` | `4.8%` | **`33.36`** | **`6.0%`** | **MXU (BF16)** |
| **GDN: Causal Conv1D + Gated RMSNorm** | `30` | `1.00×` | `112.7` | `30.55` | `4.4%` | **`30.55`** | **`5.5%`** | **HBM** |
| **HC: `block_inject [8192 → 4]`** | `80` | **`16.75×`** | `86.0` | `23.30` | `3.3%` | **`23.30`** | **`4.2%`** | **HBM** |
| **HC: `mix_up [256 → 8192]`** | `81` | `1.00×` | `67.8` | `24.67` | `3.5%` | **`18.37`** | **`3.3%`** | **HBM** |
| AdamW Optimizer (`1/16` Sharded) | `1` | `1.00×` | `65.7` | `17.80` | `2.5%` | `17.80` | `3.2%` | HBM |
| MoE: Routed W2 (`Down`) | `80` | `1.00×` | `64.4` | `28.60` | `4.1%` | `17.46` | `3.1%` | **HBM** *(BF16 out)* |
| HC: `mix_down [8192 → 256]` | `81` | `1.00×` | `57.2` | `24.67` | `3.5%` | `15.51` | `2.8%` | HBM |
| Cross-Entropy Softmax (`V=248,320`) | `1` | `1.00×` | `48.8` | `13.23` | `1.9%` | `13.23` | `2.4%` | HBM (FP32) |
| MoE: SwiGLU Activation | `40` | `1.00×` | `48.3` | `13.09` | `1.9%` | `13.09` | `2.3%` | HBM |
| GDN: `out_proj` + `in_proj_ba` | `30` | `1.0/1.75×` | `21.4` | `23.71` | `3.4%` | `12.98` | `2.3%` | MXU / HBM |
| QSA: `qkv_gate_proj` + `o_proj` + `indexer` | `10` | `1.0/1.05×` | `19.7` | `30.16` | `4.3%` | `15.85` | `2.8%` | MXU |
| MoE: Shared W1/W2 + Router Gate | `40` | `1.00×` | `27.3` | `15.59` | `2.2%` | `9.28` | `1.7%` | MXU / HBM |
| QSA: QK-Norm + RoPE + Sigmoid Gate | `10` | `1.00×` | `17.4` | `4.73` | `0.7%` | `4.73` | `0.8%` | HBM |
| PLE: Key/Val Proj + Gather + Dilated Conv | `1` | `1.00×` | `5.5` | `3.49` | `0.5%` | `2.30` | `0.4%` | HBM |
| **Total Compute + HBM (Zero-Comm)** | — | **`1.04×`** | **`1,600.4`** | **`698.92`** | **100.0%** | **`558.76`** | **100.0%** | **58.6% HBM / 41.4% MXU** |

**Critical Takeaway from the Op Table:** Under FP8 on Ironwood, **58.6% of total compute+HBM time (`327.6 / 558.8 ms`) is HBM-bandwidth bound** — led by unfused 4-stream HC (`186.8 ms`), GDN chunk states + Conv1D/RMSNorm (`72.6 ms`), and MoE permute + SwiGLU (`48.0 ms`). That explains why FP8 MoE/Linear alone without kernel fusion lifts `EP=8` throughput by `1.25×` (`46.3K → 57.7K`), whereas pairing FP8 with VMEM HC fusion + MoE epilogue fusion lifts it to **`1.67×` (`77.3K tok/s/chip`)**!

---

## 8. Exact Bottleneck Shift Map & Optimization Progression Ladder

### 8.1 Bottleneck Shift Matrix Across `(EP, T_local = b × S, Precision)`

| Operating Regime (`T_local = b × S`) | `EP = 1` (`SimpleFSDP`) | `EP = 2` (`EFSDP=8`) | `EP = 4` (`EFSDP=4`) | `EP = 8` (`EFSDP=2`) | `EP = 16` (`EFSDP=1`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`T_local = 4,096`** (`b=1 @ 4K`, SAC) | **FSDP-ICI** (`3.9×–4.9×`) + `2×` `dW` pad + MoE-HBM | **FSDP-ICI** (`3.5×–4.5×`); use `C_tok=1` | **FSDP-ICI** (`3.0×–3.7×`) | **`EFSDP-on-D2D` flips to Compute/EP-balanced (`36.8K–39.6K`)** | **MXU/HBM-Compute** (`EP=16` small tokens) |
| **`T_local = 8,192`** (`b=2 @ 4K, b=1 @ 8K`, SAC) | **FSDP-ICI** (`2.3×–2.9×`) + MoE-HBM | **FSDP-ICI** (`2.1×–2.7×`) | **`EFSDP-on-D2D` reaches `44.9K` BF16** | **`EFSDP-on-D2D` reaches `45.0K` BF16 / `49.2K` FP8** | Balanced |
| **`T_local = 16,384`** (`b=4 @ 4K, b=2 @ 8K, b=1 @ 16K`, SAC) | **FSDP-ICI** (`1.3×–1.6×`; BF16-red flips to MoE-HBM) | **FSDP-ICI** (`EP-D2D`); **`EFSDP-D2D` flips to Compute (`45.1K`)** | **MXU + HC-HBM** (`46.0K` BF16 / `57.1K` FP8) | **CHAMPION (`46.3K` BF16 / `57.7K` FP8 → `77.3K` Fused)** | **EP-ICI Bound** (`589 ms > 558 ms`, `-15%` vs `EP=8`!) |
| **`T_local = 32,768`** (`b=8 @ 4K, b=4 @ 8K, b=2 @ 16K`, Full-AC) | **MXU + HC-HBM** (`42.1K` BF16 / `51.8K` FP8) | **MXU + HC-HBM** (`44.2K` BF16 / `54.9K` FP8; lowest exposed EP) | **MXU + HC-HBM** (`44.4K` BF16 / `55.5K` FP8) | **MXU + HC-HBM (`EP-on-D2D` mandatory; `+30%` over `EFSDP-D2D`)** | **Severe EP-ICI** (replayed under Full-AC!) |
| **`T_local ≥ 65,536`** (`b=8 @ 8K, b=4,8 @ 16K`) | **HBM OOM (`219–337 GiB`)** | **HBM OOM (`215–333 GiB`)** | **HBM OOM (`212–330 GiB`)** | **HBM OOM (`210–329 GiB`)** — *4-stream HC residual wall (`80–160 GiB`)* | **HBM OOM** |

### 8.2 Prioritized Optimization Progression Ladder (`S=8192, b=2, SAC, 147–158 GiB/chip`)

| Stage | Configuration / Optimization Added | Step (ms) | `tok/s/chip` (`8`-Chip Slice) | **MFU (`BF16-eq / Native FP8`)** | Cumulative Gain | Primary Remaining Bottleneck |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **L0** | SimpleFSDP (`EP=1`), BF16, FP32-red, Serial collectives | `1,709.2` | `19,172` (`153.4K`) | `18.6% / 9.3%` | `1.00×` | Exposed FSDP ICI (`959.4 ms`) |
| **L1** | + SimpleFSDP Async/LHS + SparseCore FSDP Overlap (`SPARSECORE_LATENCY_HIDING_SCHEDULER`) | `976.9` | `33,543` (`268.3K`) | `32.5% / 16.2%` | **`1.75×`** | FSDP-ICI (`959.4 > 749.7 ms`) |
| **L2** | + MaxText-Parity `BF16` FSDP Reductions (`EP=1`, ships today on TorchTitan TPU!) | `760.2` | `43,104` (`344.8K`) | `41.7% / 20.9%` | **`2.25×`** | MoE-HBM + Unfused HC (`748.6 ms`) |
| **L3** | + `FSDP + EP=8` (Multi-Axis RoE `C_tok=2`) + Cross-Layer Overlap (BF16, FP32-red) | `708.2` | `46,269` (`370.2K`) | `44.8% / 22.4%` | **`2.41×`** | Unfused HC (`202.3 ms`, `28.9%`) |
| **L4** | + Native TPU7x **FP8 MoE/Linear** (`TpuFloat8LinearConverter` + TPU FP8 Grouped-GEMM) | `567.8` | `57,711` (`461.7K`) | **`55.9% / 27.9%`** | **`3.01×`** | **Unfused HC (`186.8 ms`, `33.4%`)** |
| **L5** | + **Fused VMEM Pallas Hyper-Connection Kernel** (`3×` cut on `D_hc=8192` HBM passes, fwd+bwd) | `455.0` | `72,015` (`576.1K`) | **`69.7% / 34.8%`** | **`3.76×`** | GDN HBM (`128.4 ms`) + MoE Perm/SwiGLU (`48.0 ms`) |
| **L6** | + **Fused MoE SwiGLU/SparseCore Permute + BF16-Red + FP8-AG** (`EP=8`, FP8) | `424.1` | **`77,256`** (**`618.0K`**) | **`74.8% / 37.4%`** | **`4.03×`** | GDN Core/Conv (`128.4 ms`) + `LM Head` (`56.6 ms`) |
| *L6b* | *Same L6 fusions in pure BF16 (`EP=8`, BF16-red)* | *`550.6`* | *`59,510` (`476.1K`)* | *`57.6% / 28.8%`* | *`3.10×`* | *MXU Compute (GDN/MoE/LM)* |

**Additional `100 GB/s → 90 GB/s` ICI Sensitivity (`scaling-book` derate):** At `S=8192, b=2, BF16, EP=8, SAC`, lowering effective per-link ICI from `100 → 90 GB/s` raises FSDP `400.2 → 444.2 ms` and EP `368.6 → 407.0 ms` (still `< Comp 698.9 ms`), changing full-overlap throughput by only **`-0.1%`** (`46,269 → 46,203 tok/s/chip`; `-5.3%` under Serial).

---

## 9. Independent Hand-Recompute Verification (`14/14` Passed)

All 14 assertions executed in `qwen4_v7x8_training_roofline_v2.py` with **`max rel_err = 0.00e+00`**:

| # | Assertion / Quantity Checked | Model Output | Independent Hand Formula | Rel Err | Status |
| ---: | :--- | ---: | ---: | ---: | :---: |
| 1 | Routed MoE `40L` exact params | `32,212,254,720` | `40 × 256 × 3 × 2048 × 512` | `0.00e+00` | PASS |
| 2 | Layer-2 PLE N-gram table exact params | `20,480,458,752` | `160,003,584 × 128` | `0.00e+00` | PASS |
| 3 | Algorithmic FLOPs/tok @ `S=8192` (+LM head) | `22.3266 GFLOP` | `6·N_act(+LM) + 3·10·4·16·256·4096 + 3·30·GDN` | `0.00e+00` | PASS |
| 4 | Static backbone AdamW HBM/chip (`18 B/p`) | `73.4188 GiB` | `(35,037,607,040 / 16) × 18 × 2 / 2^30` | `0.00e+00` | PASS |
| 5–6 | MoE `M_e` & `dW` MXU pad @ `EP=1, b=1, S=4096` | `128`, `2.00×` | `4096 × 8 / 256 = 128 → pad256 = 2.00×` | `0.00e+00` | PASS |
| 7 | `EP=2` D2D AG (`elems_full = 2·4096·2048`, BF16) | `28.962 us` | `0.5 × 33,554,432 / 600e9 + 1e-6` | `0.00e+00` | PASS |
| 8–9 | `tok/s/chip` & BF16 MFU @ `EP=8, b=2, 8K, SAC` | `46,269`, `44.78%` | `(2·16384)/0.7082s`; `(tok × 22.33G)/2307T` | `0.00e+00` | PASS |
| 10 | Full-AC 4-stream HC residuals @ `b=8, S=16384` | `160.00 GiB/chip` | `40 × 131,072 × 8,192 × 2B × 2 / 2^30` | `0.00e+00` | PASS |
| 11–12 | `EP=8` `EFSDP=2` MoE FSDP: `D2D(0)` vs `ICI(3)` | `26.97` vs `322.24 ms` | `40 × (2×0.5×2B + 0.5×4B) × 100.66M / {600,50} GB/s` | `0.00e+00` | PASS |
| 13 | GDN Core (`C=64`) exact MXU `256`-padding ratio | `2.7500×` | `11 / 4` (`Dk=128 → 2×`, `C=64 → 4×`) | `0.00e+00` | PASS |
| 14 | Untied LM Head BF16 MXU latency @ `T=16,384` | `43.342 ms` | `6 × 16,384 × 2,048 × 248,320 / 1,153.5e12` | `0.00e+00` | PASS |

---

## 10. Caveats, Unmodelled Terms & Actionable TorchTitan Roadmap

- **Ceiling Assumptions (`kernel_efficiency = 1.0`):** Real TorchTitan TPU7x runs lose efficiency to XLA layout/copy insertions (`~5%–8%`), dynamic FP8 quantization/amax scaling passes (`~3%–5%` in `TpuFloat8LinearConverter`), collective fixed launch overhead (`~13.5 us/collective` measured on Ironwood vs `1 us` hop latency in `collective.py`), MoE routing load imbalance (uniform routing assumed; real skew inflates per-expert worst-case `M_e` by `1.15×–1.35×` and adds straggler barriers), host dataloader/step-boundary overhead, and imperfect XLA Latency-Hiding Scheduler overlap (`~75%–90%` of ideal overlap). Expect real measured throughput to sit around **`70%–85%`** of the modelled ceilings (`~32K–38K tok/s/chip` BF16 / `~42K–50K tok/s/chip` FP8 unfused, rising toward `~55K–64K tok/s/chip` with fused HC + MoE kernels).
- **Unmodelled Components (explicitly excluded from the step floor):**
  1. `vision_config` 27-layer ViT encoder (`~0.453 B` params) — text-only training assumed.
  2. Built-in 1-layer full-attention MTP auxiliary training head (`0.854 B` params, `+2.44%` backbone weights / `~+2.5%` step FLOPs if jointly trained).
  3. Dynamic FP8 per-row amax reduction & cast kernels and XLA 8-bit layout relayout copies (`xla-8bit-layout-copies`).
  4. MoE router load-imbalance skew and auxiliary load-balancing loss reductions.
  5. Host-to-device PCIe activation offload traffic (`full_and_offload`) for `T_local ≥ 65,536`.
- **Immediate Actionable TorchTitan (`torch_tpu`) Implementation Sequence on `v7x-8`:**
  1. **Day-1 Baseline (Zero Engine Forking):** Launch `SimpleFSDP (EP=1)` + `TpuGraphTrainer` + `tpu_selective` SAC + **Chunked Cross-Entropy** + **Frozen Row-Sharded PLE** + **MaxText-parity BF16 FSDP reductions** + Ironwood libtpu bundles (`SPARSECORE_LATENCY_HIDING_SCHEDULER`, `HIERARCHICAL_REDUCE_SCATTER`, `TPU7X_THROUGHPUT_P_STATE`) at `S=8192, b=2` (ceiling **`43,104 tok/s/chip`**, `41.7%` BF16 MFU; `146.3 GiB/chip`).
  2. **Highest-ROI Single-Device Kernel:** Port/write a **Fused VMEM Pallas Hyper-Connection kernel (forward + backward VJP)** to eliminate `~113–128 ms/step` (`33.4%` of FP8 compute+HBM) across all `81` `D_hc=8192` boundaries.
  3. **Highest-ROI Parallelism Upgrade:** Implement **Multi-Axis Ring-of-Experts (`EP=8, EFSDP=2, ep_token_chunks=2`)** with topology-aware D2D placement (`EFSDP-on-D2D` for `T_local ≤ 8K`, `EP-on-D2D` for `T_local ≥ 16K`) and cross-layer SparseCore overlap — avoiding 1D ring-permute (`4.6×` slower) and undeduplicated `all_to_all` (`4.9×` slower).
  4. **Highest-ROI Compute Upgrade:** Combine `TpuFloat8LinearConverter` (GDN/QSA/HC dense linears) with a **TPU Pallas/tokamax FP8 Grouped-Matmul training kernel (fwd + dX + dW)** and fused SwiGLU epilogue + SparseCore permute, unlocking the **`77,256 tok/s/chip` (`74.8%` BF16-eq MFU / `618K tok/s` slice)** ceiling.
