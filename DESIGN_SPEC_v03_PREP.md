# TritLine-v0.3 Pre-Flight Specification (3090 Surgery & 2-Stage `lm_head` Prep)

> **Goal:** Complete all CPU-verifiable engineering prerequisites on the 255H Ubuntu 24.04 laptop before moving to the RTX 3090 desktop for `EXAONE 4.0 1.2B` surgical distillation.
> **Compatibility Invariant:** All existing `v0.1` / `v0.2` configs, all 21 existing `pytest` tests, and Track A `runtime/` C++ parity tests MUST remain 100% green.

---

## 1. Target `v0.3` Production Scale (`EXAONE 4.0 1.2B` Surgical Base)
Matches `LGAI-EXAONE/EXAONE-4.0-1.2B` native dimensions while fitting inside the 255H 24 MiB L3 Smart Cache:
- **Base Dimensions:** `n_layers = 30`, `d_model = 2048`, `n_heads = 32`, `n_kv_heads = 8`, `d_head = 64`.
- **Normalization Alignment (`QK-Reorder-LN`):**
  - Add `norm_placement: Literal["pre_ln", "qk_reorder_ln"] = "pre_ln"` and `qk_norm: bool = False` to `MiniCoreConfig`.
  - Under `"qk_reorder_ln"` (matching HF `Exaone4DecoderLayer` / OLMo-2 style): apply `q_norm` & `k_norm` (`RMSNorm(head_dim)`) inside attention/mixer projections, and apply `post_mixer_norm` / `post_ffn_norm` (`RMSNorm(d_model)`) *after* mixer/FFN output before residual addition (no pre-sublayer norm).
- **3:1 Hybrid Mixers (23 GLA + 7 Sliding GQA, `(i+1)%4 == 0`):**
  - `window_size = 1024` (INT8 KV) → GLA State `5.75 MiB` (FP16) + GQA KV `7.00 MiB` (INT8) = **`12.75 MiB`**.
- **3-Tier FFN + L3 Budget:**
  - Tier 0 Shared Spine (`d_shared = 256`, 1.58-bit Ternary, 2.0 bpw in L3): `30 × 2 × 2048 × 256` = `31.46M` params → **`7.50 MiB`**.
  - **Total L3 Resident (State + Spine):** `12.75 + 7.50 = 20.25 MiB` (`<= 22.0 MiB`, fits comfortably inside 24 MiB L3).
  - Tier 1 Sparse FFN: `64` micro-blocks × `128` (`d_ff = 8192`), `top_k = 8` (`1024` active), `load_balance_mode = "bias"`.
  - Tier 2 PKM (`layer_idx = 15`): `pkm_n_keys = 512` (`262,144` slots × `2048` INT8 = `512 MiB` RAM; `32 × 2048 B = 64 KiB/tok` random read).
- **Pruned Vocab & 2-Stage `lm_head`:** `vocab_size = 49152` (48K, 64B-aligned), `hot_vocab_size = 4096`.

---

## 2. Five Concrete Engineering Modules to Build & Verify Now

### Module 1: PKM Awakening Fix (`src/minicore/pkm.py`)
- Add `pkm_init_mode: Literal["zero_gate", "zero_values"] = "zero_gate"` (keeps `v0.2` backward-compatible; `v0.3` uses `"zero_values"`).
- Under `"zero_values"`:
  - Initialize `pkm.values.weight` to exact `0.0` (LoRA-B principle) and `pkm.gate` to `1.0`.
  - At Step 0, PKM residual contribution is strictly `0.0` (zero disruption when attached to a pretrained base model).
  - At Step 1, 100% of upstream gradients flow directly into `pkm.values.weight` (eliminating the `g = -0.003` deadlock seen in `v0.2`).
  - Ensure `int8_sym_per_row_ste` and `export.py` handle all-zero rows cleanly (`scale` clamped to `1e-5`, zero NaN/Inf).

### Module 2: GPU-Ready Vectorized `SparseMicroBlockFFN` (`src/minicore/ffn.py`)
- Add `ffn_dispatch: Literal["loop", "vectorized"] = "loop"` (preserve `"loop"` as golden reference; use `"vectorized"` for GPU/fast training).
- Vectorized implementation MUST eliminate the 64-iteration Python `for e in range(n_blocks):` loop using sorted token-to-block gathering + grouped/batched matmul (or `torch.bmm` over active block buckets) that is `torch.compile`-compatible and preserves **per-block independent ternary scales (`scale_dims=(1, 2)`)**.
- Unit test MUST verify forward output AND parameter gradients (`w_up`, `w_down`, `router`, `spine`) match `"loop"` within `atol=1e-4`.

### Module 3: 2-Stage Hierarchical `lm_head` (`src/minicore/lm_head.py` + C++ Benchmark)
- **PyTorch (`TwoStageLMHead`):**
  - Vocab IDs are frequency-ordered: `[0 .. hot_vocab_size-1]` = Hot (default `4,096`), `[hot_vocab_size .. V-1]` = Cold.
  - **Training:** Exact full logits `[hot_logits, cold_logits]` (zero approximation during training).
  - **Inference (`step` / `forward_infer`):**
    1. Compute only `hot_logits` (`[B, 1, 4096]`).
    2. Compute `hot_conf = max(softmax(hot_logits))` (or top1-top2 margin) — if `hot_conf >= hot_conf_threshold` (e.g., `0.85`), **skip Cold matrix completely** and return early-exit token (`early_exit_hit = True`).
    3. Otherwise compute `cold_logits`, concatenate, and return exact full argmax/distribution.
- **C++ Runtime Benchmark (`runtime/src/main_bench.cpp`):**
  - Add `--two-stage-lm` benchmark mode comparing Full INT8 `lm_head` vs 2-Stage INT8 `lm_head` (Hot `4,096` + Cold remainder) across simulated early-exit rates (`0%`, `80%`, `85%`, `90%`) on 255H, reporting µs/tok and full End-to-End tok/s.

### Module 4: Tokenizer Fertility Analyzer & 48K Lossless Vocab Pruner (`scripts/`)
- **`scripts/analyze_tokenizers.py`:**
  - Compare `LGAI-EXAONE/EXAONE-4.0-1.2B` vs `Qwen/Qwen3-4B` (fallback `Qwen/Qwen2.5-3B` or local `--offline-mock` if network/HF is unavailable) across built-in benchmark passages for:
    1. Korean conversational & technical prose
    2. Transfer/GRE-level English reading comprehension & rare vocabulary (`perspicacious`, `obfuscate`, `recalcitrant`, `equanimity`, `albeit`, `notwithstanding`, etc.)
    3. C & Verilog RTL code snippets (`always_ff @(posedge clk)`, `<=`, `->`, `::`, hex literals, indentation)
  - Report tokens/char, tokens/word, and byte-fallback count for each domain.
- **`scripts/prune_vocab.py`:**
  - Deterministic 48K (`target_vocab=49152`, 64B-aligned) lossless pruner for BBPE tokenizers:
    - Mandatory retention tiers (in priority order):
      1. All special tokens + all 256 byte-level fallback tokens (guarantees 0 `<UNK>` losslessness)
      2. C/Verilog operator, punctuation, digit, and multi-space indentation tokens
      3. English general + curated GRE/Latin-Greek root & academic vocabulary whitelist
      4. Korean core syllables/morphemes & high-frequency tokens (up to `target_vocab`)
    - Frequency-sorts retained IDs so `[0 .. 4095]` are optimal Hot `lm_head` candidates, writes `vocab_map.json` (`old_to_new`, `new_to_old`, `hot_vocab_size`), and runs an automated **100% lossless round-trip encode/decode verification** on all 3 domains.

### Module 5: `EXAONE 4.0` → `TritLine v0.3` Surgery Pipeline & QAT Annealing (`src/minicore/surgery.py`)
- **Gradual QAT Annealing (`src/minicore/quant.py`):**
  - Add `bitlinear_alpha: float = 1.0` attribute/setter on `CPUNativeLM` & `BitLinear` / `SparseMicroBlockFFN`:
    `w_eff = (1 - alpha) * w_fp + alpha * ternary_ste(w_fp)` (and matching activation blend).
  - Enables smooth FP16 (`alpha=0.0`) → 1.58-bit (`alpha=1.0`) transition during Stage B on RTX 3090 without catastrophic loss spikes.
- **Surgery Engine (`src/minicore/surgery.py`):**
  - `load_and_convert_exaone4(state_dict, target_cfg, vocab_map=None)`:
    1. Slices `embed_tokens` / `lm_head` via `vocab_map` if provided.
    2. Maps `q_proj, k_proj, v_proj, o_proj, q_norm, k_norm, post_attention_layernorm, post_feedforward_layernorm` directly into `TritLine v0.3` 3:1 `GLA + SlidingGQA` layers (expanding GQA KV weights cleanly when initializing GLA `k_proj`/`v_proj`).
    3. Splits Dense SwiGLU (`gate_proj, up_proj, down_proj`) into **Tier 0 Shared Spine** (top-norm neurons) + **Tier 1 Sparse Micro-Blocks** (grouped remaining neurons) with exact shape alignment.
    4. Attaches `zero_values` Tier 2 PKM (`Step 0 residual == 0.0`).
  - Include **Stage A Layerwise MSE Alignment helper** (`scripts/train_surgery.py` with `--stage a_align | b_qat | sft` and `--dry-run-mini` CPU test mode) + `configs/tritline_v03_exaone12b.yaml` + `configs/tritline_v03_mini_dryrun.yaml`.

---

## 3. Acceptance Criteria
1. `pytest -v tests` passes **all 21 existing tests + new `tests/test_v03_prep.py`** (0 failures):
   - PKM `zero_values` mode: Step 0 output strictly `0.0`, Step 1 `pkm.values.grad` strictly non-zero.
   - Vectorized `SparseMicroBlockFFN`: forward & backward parity vs `"loop"` `< 1e-4`.
   - `TwoStageLMHead`: full-mode exact equivalence vs `nn.Linear`, early-exit skips Cold matmul when confident.
   - `QK-Reorder-LN` `forward()` vs `step()` equivalence `< 1e-4` and `bitlinear_alpha` smooth transition (`0.0 -> 0.5 -> 1.0`).
   - `tritline_v03_exaone12b.yaml` budget assertions: L3 `(State + Spine) <= 22.0 MiB` and exact meta param count match.
   - End-to-end synthetic mini EXAONE-4.0 → `TritLine v0.3` surgery dry-run + Stage A align (5 steps) + Stage B QAT annealing (5 steps) + `.trit` export verification.
2. Tokenizer fertility report & 48K lossless round-trip verification run on 255H.
3. C++ `runtime/` `main_verify` stays 100% green AND `main_bench --two-stage-lm` logs real 255H Hot-4K/Cold speedup to `REVISIONS.md`.
