# Architecture Specification: `Qwen/Qwen4-35B-A3B` (`qwen4_moe`)

**Provenance:** Constructed directly from the checkpoint configuration (`docs/qwen4-35b-a3b-config.json`) and verified against the `vllm-torchtpu` / `sglang-torchtpu` TPU model source (`scratch_src/qwen4_exp/model.py`, `layers/attention/attention.py`, `layers/attention/qsa.py`, `layers/moe.py`, `layers/ple.py`, `ops/ple.py`, `scratch_src/sglang_targets/hyperconnection_layer.py`, `scratch_src/sglang_targets/qwen4_exp.py`). Queried `tpu-knowledge-base` for `qwen4-35b-a3b-architecture` (unmatched; no catalog entry exists).

Uses standard tensor dimension symbols from `references/tpu-roofline/NOTATION.md`.

---

## 1. Global Model Parameters

| Parameter | Symbol | Value | Notes / Source |
| :--- | :---: | ---: | :--- |
| Model / Architecture | — | `Qwen/Qwen4-35B-A3B` (`Qwen4MoeForConditionalGeneration` / `qwen4_moe_text`) | `config.json` (`Apache-2.0`) |
| Total Backbone Text Parameters | — | **35.04 B** (`65.26 GiB` BF16) | 40 layers + embed + LM head (excl. PLE N-gram table, MTP, vision) |
| Built-In MTP Head Parameters | — | **0.85 B** (`1.59 GiB` BF16) | 1-layer full-attention + MoE MTP head (`mtp.num_hidden_layers = 1`, shared embed/LM head) |
| Layer-2 PLE N-Gram Table | — | **20.48 B** elements (`38.15 GiB` BF16 / `19.07 GiB` FP8) | `160,003,584 × 128` (`16` prime-sized hash slices around `10,000,000`); vocab-parallel TP-sharded, global-EP sharded, or CPU-pinned |
| Vision Encoder Parameters | — | **0.45 B** (`0.84 GiB` BF16) | 27-layer ViT (`1152` hidden, `4304` FFN); dropped in text-only serving (`model.visual.: None`) |
| Active Text Parameters / Token | — | **~3.14 B** (backbone) | 8 of 256 routed experts + 1 shared expert + GDN/QSA + HC + embed/head |
| Decoder Layers | $L$ | **40** | `30` Gated DeltaNet (`linear_attention`) + `10` Query-Sparse Attention (`full_attention` at layers `3, 7, ..., 39`) |
| Hidden Dimension | $D$ | **2,048** | `hidden_size = 2048` |
| Vocabulary Size | $V$ | **248,320** | `tie_word_embeddings = false` (separate input embedding + LM head) |
| Max Position Embeddings | $S_{\max}$ | **1,048,576** | Native 1M context (`rope_theta = 10,000,000`, `partial_rotary_factor = 0.25`) |
| Default Checkpoint Dtype | — | `bfloat16` | `mamba_ssm_dtype = float32` for GDN recurrent state |

### 1.1 Attention Sublayers (30 GDN + 10 QSA)

| Sublayer | Symbol | Value | Notes |
| :--- | :---: | ---: | :--- |
| **Gated DeltaNet (GDN, 30 layers)** | | | Layers `i % 4 != 3` |
| GDN Key Heads & Dim | $H_{qk}, D_{h,qk}$ | $16 \times 128 = 2,048$ | `linear_num_key_heads = 16`, `linear_key_head_dim = 128` |
| GDN Value Heads & Dim | $H_v, D_{h,v}$ | $32 \times 128 = 4,096$ | `linear_num_value_heads = 32`, `linear_value_head_dim = 128` |
| GDN Causal Conv1D Kernel | $K_{\text{conv}}, D_{\text{conv}}$ | $K=4$, $D_{\text{conv}} = 2(2048) + 4096 = 8,192$ | Depthwise causal conv over `[Q, K, V]` |
| GDN `in_proj_qkvz` Output Width | — | $2(2048) + 2(4096) = 12,288$ | Fused `[Q, K, V, Z]` projection (`[D, 12288]`) |
| GDN `in_proj_ba` Output Width | — | $2 \times 32 = 64$ | Beta + alpha gates (`[D, 64]`) |
| GDN Recurrent State Shape | — | $[H_v, D_{h,qk}, D_{h,v}] = [32, 128, 128]$ in **FP32** | `524,288` FP32 elems = `2.0 MiB`/layer/seq (`60.0 MiB` across 30L before TP) |
| GDN Conv State Shape | — | $[K_{\text{conv}}-1, D_{\text{conv}}] = [3, 8192]$ in **BF16** | `48 KiB`/layer/seq (`1.41 MiB` across 30L before TP) |
| **Query-Sparse Attention (QSA, 10 layers)** | | | Layers `3, 7, 11, ..., 39` (`full_attention_interval = 4`) |
| QSA Query Heads & Dim | $H_q, D_h$ | $16 \times 256 = 4,096$ | `num_attention_heads = 16`, `head_dim = 256`, `D_rope = 64` |
| QSA KV Heads | $H_{kv}$ | **2** | `num_key_value_heads = 2` (0 KV replication at `TP <= 2`; replicated `4×` at `TP=8`!) |
| QSA Output Gate | — | `output_gate_type = "sigmoid"` | `qkv_proj` projects `2 × H_q = 32` Q+gate heads (`8192` cols) + `2 × H_kv = 4` KV heads (`1024` cols) = `9216` cols |
| QSA Indexer Geometry | $H_{\text{idx}}, H_{\text{idx},kv}, D_{\text{idx}}$ | $4, 1, 128$ | `index_qk_proj: [2048, (4 + 1) × 128] = [2048, 640]` (ReplicatedLinear) |
| QSA Compression & Top-K Budget | $r_{\text{idx}}, K_{\text{blk}}, K_{\text{idx}}$ | $r=4$, $512$ blocks = **$2,048$ keys/query** | Mean-pools every 4 raw index keys into 1 pooled block key; dense when `(pos + 1)//4 <= 512` (i.e. $S \le 2051$) |

### 1.2 MoE FFN Sublayer (All 40 Layers)

| Parameter | Symbol | Value | Notes |
| :--- | :---: | ---: | :--- |
| Routed Experts / Top-K | $E, K$ | $256, 8$ | `num_experts = 256`, `num_experts_per_tok = 8` |
| Routed Expert Intermediate Dim | $F_{\text{expert}}$ | **512** | SwiGLU (`3` matrices: gate, up, down); $256 \times 3 \times 2048 \times 512 = 805.31\text{M}$ params/layer |
| Shared Expert | $n_{\text{shared}}, F_{\text{shared}}$ | $1, 512$ | SwiGLU (`3` matrices) + `shared_expert_gate` `[2048, 1]`; `3.15M` params/layer |
| Router Gate | — | $[2048, 256]$ | Replicated linear + softmax top-8 (`0.52M` params/layer) |

### 1.3 Hyper-Connections (`GatedResidual`), Layer-2 PLE & Built-In 1-Layer MTP Head

| Component | Exact Weights & Dataflow (from source) |
| :--- | :--- |
| **4-Stream Hyper-Connections (`hc_count=4, hc_lowrank=256`)** | Residual stream has width $D_{\text{hc}} = 4 \times 2048 = 8,192$. Runs **twice per layer** (wrapping attention and MoE = `80` boundaries) plus `1` final `hyper_connection_mixer` (`use_combine=False`). Each boundary (`hyperconnection_layer.py:158-249`): (1) `GroupedGemmaRMSNorm(8192, group=2048)`, (2) `input_mix_weight_down [8192, 256]`, `SiLU(x/4)`, (3) **`input_mix_weight_up [256, 8192]`**, `sigmoid`, elementwise multiply & mean across 4 streams → `[T, 2048]` block input, (4) `combine`: `block_inject_weight [8192, 4]`, `2*sigmoid(z/4)`, broadcast-multiply with `block_output [T, 2048]` and add to 4-stream residual `[T, 8192]`. Weights: `4.227M`/boundary (`342.4M` total = `653 MiB` BF16). Under `--enable-hc-sp`, tokens are sharded across TP (`T/TP`), cutting HC compute and HBM `TP×`. |
| **Layer-2 Per-Layer Embedding (`ple_layer_ids=[2]`, 1-indexed → Layer 1)** | Runs once before Layer 1 attention (`layers/ple.py:372-463`): (1) hash token + 2 predecessors into `ngram_heads = (3-1)*8 = 16` slices of prime sizes `[10,000,019 .. 10,000,339]` (padded to `160,003,584` rows × `128` dim = `20.48B` elements = **`38.15 GiB` BF16 / `19.07 GiB` FP8**; TP vocab-parallel AR), (2) `key_proj [2048, 8192]` + `value_proj [2048, 2048]` (`20.97M` params), (3) `3 × GroupedGemmaRMSNorm(8192)`, dot-product sigmoid gate across 4 streams, (4) dilated depthwise causal `conv1d` (`channels=8192, k=4, dilation=3`, state window `[9, 8192]` = `144 KiB`/seq in BF16) + `SiLU` + residual add. |
| **Built-In 1-Layer Full-Attention MTP Head** | `mtp = {"hybrid": true, "layer_types": ["full_attention"], "num_hidden_layers": 1}`, `mtp_use_dedicated_embeddings = false`. Combines target hidden state + shifted token embedding via projection `[4096 -> 2048]` (`8.39M`), runs 1 full-attention/QSA + MoE decoder layer (`~845M` params), and shares the main untied `lm_head [2048, 248320]`. Total MTP-specific params: **`0.853B` (`1.59 GiB` BF16 / `0.81 GiB` FP8)**. Under MTP `k=3`, 1 target verification pass processes `3b` tokens across all 40 layers, preceded/followed by `2` sequential draft passes of the 1-layer MTP head on `b` tokens. |

---

## 2. Exact Parameter Breakdown

| Block | Parameter Count | Share (Backbone) | BF16 GiB | W8A8 FP8 (Selective / Full) GiB |
| :--- | ---: | ---: | ---: | ---: |
| Routed MoE (`40L × 256 × 3 × 2048 × 512`) | `32,212,254,720` | 91.94% | **60.00 GiB** | **30.00 / 30.00 GiB** |
| Shared Expert + Gate (`40L`) | `125,911,040` | 0.36% | 0.23 GiB | 0.12 / 0.12 GiB |
| Router Gate (`40L × 2048 × 256`) | `20,971,520` | 0.06% | 0.04 GiB | 0.04 / 0.04 GiB *(BF16)* |
| GDN Linear Attention (`30L`) | `1,010,728,960` | 2.88% | 1.88 GiB | 1.88 / 0.96 GiB *(Sel: BF16 per `config.py:130`)* |
| QSA Attention + Gate + Indexer (`10L`) | `285,222,400` | 0.81% | 0.53 GiB | 0.28 / 0.28 GiB *(Indexer BF16)* |
| 4-Stream Hyper-Connections (`80 + 1` mixer) | `342,392,832` | 0.98% | 0.64 GiB | 0.64 / 0.32 GiB *(Sel: BF16 / Full: FP8)* |
| Layer-2 PLE Projections + Conv1D (excl. table) | `21,028,864` | 0.06% | 0.04 GiB | 0.04 / 0.02 GiB |
| Input Embedding + Untied LM Head (`2 × 248320 × 2048`) | `1,017,118,720` | 2.90% | 1.89 GiB | 1.89 / 1.89 GiB *(BF16)* |
| **Backbone Text Total (excl. PLE table & MTP)** | **`35,035,629,056`** | **100.00%** | **65.26 GiB** | **34.89 / 33.63 GiB** |
| + Built-In 1-Layer Full-Attn MTP Head | `853,281,280` | +2.44% | **+1.59 GiB** | **+0.84 / +0.81 GiB** |
| **Backbone + MTP Total** | **`35,888,910,336`** | — | **66.85 GiB** | **35.73 / 34.44 GiB** |
| + Layer-2 PLE N-Gram Table (`160,003,584 × 128`) | `20,480,458,752` | *(separate)* | **+38.15 GiB** | **+19.07 GiB** *(if FP8)* or **0 GiB** *(if CPU-pinned)* |

---

## 3. Layer Tensor Flow & Roofline Mapping (`model/common/`)

- **GDN Layer (30×):** `HC.mix(8192→2048)` → `in_proj_qkvz [D, 12288]` + `in_proj_ba [D, 64]` → `Causal Conv1D (k=4, D_conv=8192)` (`model/common/conv1d/conv1d.md`) → `Gated Delta Rule` (prefill chunk-wise $C=64$, decode FP32 recurrent state r+w; `model/common/attention/gdn/gdn.md`) → `Gated RMSNorm` → `out_proj [4096, D]` → `[TP AR if TP>1]` → `HC.combine` → `HC.mix` → `MoE (256 top-8 + 1 shared)` (`model/common/moe/moe.md`) → `[TP AR or EP RS]` → `HC.combine`.
- **QSA Layer (10×):** `HC.mix` → `qkv_proj [D, 9216]` (Q + sigmoid gate + K + V) → `QK RMSNorm + Partial RoPE (64/256) + KV Cache Write` → `QSA Indexer`: `index_qk_proj [D, 640]`, 4-token key mean-pool + RoPE + `index_cache` write, pooled-key `ReLU(q_idx @ k_pool^T)` scan over $\lceil S/4 \rceil$ blocks, top-512 block selection (`model/common/attention/dsa/dsa.md` with $r=4$ compression) → `Sparse GQA FlashAttention (QK + Softmax + AV over 2048 selected keys)` → `sigmoid(gate) * o` → `o_proj [4096, D]` → `[TP AR if TP>1]` → `HC.combine` → `HC.mix` → `MoE` → `[TP AR or EP RS]` → `HC.combine`.
