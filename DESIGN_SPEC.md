# CPU-Native LLM Architecture Specification (`MiniCore-v0.1`)

## 1. Project Objective
Design and validate a **CPU-Native, non-Transformer-dominant LLM architecture** co-designed for x86 hybrid CPUs rather than GPU SIMT dense GEMM.
- **Current Phase (Track B — Architecture-First):** Implement, unit-test, and run small-scale ablations of `MiniCore-v0.1` in PyTorch on Ubuntu 24.04.
- **Next Phase (Track A — Kernel & Runtime):** Export trained per-block 1.58-bit ternary weights to a custom C/C++ AVX2 (`vpshufb` LUT + AVX-VNNI) inference engine with asymmetric 6P+8E thread pinning.

> **Engineering Invariant:** Every PyTorch tensor dimension, quantization group, and block layout MUST preserve a 1:1 mapping to the future C++ AVX2 64-byte cache-line layout. Never fuse or flatten micro-block scales.

---

## 2. Target Hardware Baseline (Thermal Throttling Excluded)
- **Platform:** ThinkPad X1 Carbon Gen 13 — Intel Core Ultra 7 255H (Arrow Lake-H)
- **OS:** Ubuntu 24.04 LTS
- **Memory:** 32 GB LPDDR5X-8533 MT/s (Theoretical: 136.5 GB/s, Effective CPU read: ~95–105 GB/s, Usable budget: ~26 GB)
- **Compute Topology:**
  - `Compute Tile`: 6 P-cores (Lion Cove) + 8 E-cores (Skymont), no SMT (14 worker threads, asymmetric workload split).
  - `SoC Tile`: 2 LP-E cores (excluded from matrix/LUT compute pool; reserved for tokenizer/I/O/async prefetch).
- **On-Die SRAM:** 24 MB shared L3 Smart Cache + per-core/cluster L2 (~50 MB total SRAM).
- **SIMD ISA:** AVX2 (256-bit YMM, `vpshufb`), AVX-VNNI (`vpdpbusd`). **No AVX-512.**

---

## 3. Macro & Micro Architecture (`MiniCore-v0.1`)

| Parameter | `MiniCore-v0.1` (Validation) | Target 32GB Scale (Reference) | Hardware Alignment Rationale |
| :--- | :--- | :--- | :--- |
| **Layer Pattern** | 12L: `[GLA, GLA, GLA, SlidingGQA] x 3` (3:1) | 24L: 18 GLA + 6 SlidingGQA | Linear recurrence for O(1) memory + periodic GQA for exact recall |
| **`d_model`** | `768` (12 heads × 64) | `2048` (32 heads × 64) | Exact multiple of 64B cache line & 256-bit AVX2 |
| **GQA Config** | `n_heads=12`, `n_kv_heads=4`, `window=2048` | `n_heads=32`, `n_kv_heads=4`, `window=2048` | Hard cap on KV cache footprint |
| **L3 State Budget** | **~3.85 MB** (GLA 0.85 MB FP16 + KV 3.0 MB INT8) | **~8.3 MB** | Permanently L3-resident (under 50% of 24 MB L3) |
| **Sparse FFN** | `64` micro-blocks × `128` (`d_ff=8192`), `top_k=8` (12.5%) | `128` blocks × `256`, `top_k=8` (6.25%) | Contiguous 64B-aligned chunks per block |
| **FFN Activation** | **ReLU²** (2-matrix: Up + Down, no Gate matrix) | **ReLU²** | 33% fewer weights than SwiGLU + intra-block zero sparsity |
| **Quantization** | **1.58-bit Ternary** `{-1,0,+1}` W / **INT8** Sym Act | Same | 1:1 match for C++ `vpshufb` 4-trit/5-trit LUT kernel |
| **Total / Active Params** | **216.1 M** (tied emb) / **45.4 M** core active | ~30 B / ~1.2 B active | Core DRAM read per token: **~9.1 MB** (v0.1) |

### Key Structural Rules
1. **Gated Linear Attention (GLA) Dual-Form Requirement:**
   - Training uses overflow-free parallel causal form via `logsigmoid` cumulative sums (`c_i - c_j <= 0`).
   - Inference uses O(1) recurrent `step(x_t, state)` updating fixed `[B, H, 64, 64]` state matrices.
   - `q` and `k` apply `F.normalize(F.silu(·), p=2, dim=-1)` to bound state norm without extra parameters.
   - `decay_proj` bias initialized to `+2.5` (`sigmoid(2.5) ≈ 0.924`) for stable long-range gradients.
2. **BitNet QAT Stabilization:**
   - Apply `SubLN` (`RMSNorm`) immediately before `o_proj` in both GLA and GQA mixers.
   - Use AbsMean Ternary STE (`{-1, 0, +1}`) on weights and per-token symmetric INT8 STE on activations.
   - **Per-Block Scale:** `SparseMicroBlockFFN` MUST compute ternary scale independently per micro-block (`scale_dims=(1, 2)`), never globally across all 64 blocks.
   - Provide `use_bitlinear: bool` and `dense_ffn: bool` config flags for clean A/B ablations.
3. **Router & Load Balancing:**
   - Lightweight linear router (`d_model -> n_blocks`, no bias) designed for future AVX-VNNI INT8 execution.
   - Include Switch-style load-balancing auxiliary loss (`aux_loss_coef = 0.01`) AND track per-block routing entropy / utilization histogram to detect expert collapse.
4. **Known Bottleneck & Future Hooks (`v0.2`):**
   - `lm_head` (`50304 x 768`) stays tied FP during v0.1 validation for convergence stability; must be quantized (INT4/INT8) or shrunk (<=32K vocab) before C++ inference benchmarking.
   - Leave clean extension hooks for: (a) DeltaNet error-correction state update, (b) RAM-resident O(1) Product Key Memory (PKM) at layer `n_layers // 2`.

---

## 4. Repository Structure
```text
cpu-native-llm/
├── DESIGN_SPEC.md
├── pyproject.toml / requirements.txt
├── configs/
│   ├── baseline_fp_dense.yaml      # Control: FP + Dense FFN (matched active params)
│   ├── minicore_v01.yaml           # Main: 1.58-bit + 3:1 Hybrid + 64-block Top-8 FFN
│   ├── minicore_v01_topk4.yaml     # Extreme sparsity: Top-4 (6.25% structural active)
│   └── minicore_v01_pure_gla.yaml  # Recall ablation: 12:0 GLA (no GQA)
├── src/minicore/
│   ├── __init__.py
│   ├── config.py                   # Dataclass + YAML loader + L3/DRAM budget calculator
│   ├── quant.py                    # ternary_ste, int8_act_ste, BitLinear, RMSNorm
│   ├── mixers.py                   # GatedLinearAttention (forward + step), SlidingWindowGQA (forward + step), RoPE
│   ├── ffn.py                      # SparseMicroBlockFFN (per-block scale, routing stats), DenseFFN
│   ├── model.py                    # HybridBlock, CPUNativeLM (forward + incremental generate)
│   └── export.py                   # Ternary packing verifier & weight dump schema for Track A C++
├── scripts/
│   ├── prepare_data.py             # Tokenize TinyStories / FineWeb-Edu subset to memory-mapped .bin
│   ├── train.py                    # Training loop (auto CPU/CUDA/XPU, cosine LR, BitNet LR schedule, JSONL telemetry)
│   └── eval_recall.py              # Synthetic Needle-in-a-Haystack / passkey recall evaluator (512~2048 ctx)
└── tests/
    ├── test_equivalence.py         # GLA & GQA parallel forward() vs O(1) step() numerical equivalence (< 1e-4)
    ├── test_quant_and_ffn.py       # Per-block scale isolation, STE gradient flow, ReLU^2 sparsity & aux loss
    └── test_budgets.py             # Exact L3 state byte count & per-token active weight byte budget checks
```

---

## 5. Verification & Acceptance Criteria
1. **Numerical Equivalence:** Both `GatedLinearAttention` and `SlidingWindowGQA` must pass `max(|forward(x) - sequential_step(x)|) < 1e-4` in FP32.
2. **Gradient & QAT Integrity:** Full backward pass produces zero NaNs/Infs; all `BitLinear` and `SparseMicroBlockFFN` latent FP weights receive non-zero gradients through STE.
3. **Hardware Budget Assertions:** Automated test verifies L3 state size <= 4.5 MB and active core ternary weight bytes per token <= 10.0 MB for `MiniCore-v0.1`.
4. **Telemetry Logged Every N Steps:**
   - Train/Val CE Loss & Perplexity, Aux Loss
   - Structural FFN skip ratio, Intra-block ReLU² zero ratio, Effective active FFN %
   - Router utilization entropy & min/max block hit counts (collapse detection)
   - Ternary weight distribution (`% of -1, 0, +1`) to verify weights aren't dead-stuck
5. **Ablation Readiness:** `train.py` can execute a 20-step smoke test cleanly on CPU (Ubuntu 24.04) and scale seamlessly to CUDA/XPU for 100M–300M token ablations.
