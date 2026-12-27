# MiniCore-v0.2 Architecture Delta Specification (3-Tier Neural Hierarchy)

> **Compatibility Invariant:** `v0.2` MUST remain 100% backward-compatible with all `v0.1` configs (`configs/v01/` or existing YAML files) and keep all 16 existing `v0.1` unit tests green. Every revision must be reproducible from the same codebase under identical seeds and datasets.

---

## 1. Motivation (Observed from `v0.1` Smoke Telemetry)
In `v0.1` smoke runs (`bsz=2, seq_len=128`), `SparseMicroBlockFFN` exhibited classic routing starvation (`Block Hits [min, max] = [0, 256]`) and rising Switch Aux Loss (`1.12 -> 2.06`), indicating a few blocks were forced to act as a shared grammatical backbone while others starved. `v0.2` resolves this by aligning the neural network directly to the CPU memory hierarchy.

---

## 2. Three Architectural Upgrades in `v0.2`

### Upgrade A: Tier 0 L3-Resident `Shared Spine` (Unified 1.58-bit Ternary)
- **Role:** Always-on grammatical & basic reasoning backbone inside every `HybridBlock` FFN, freeing Tier 1 sparse blocks to specialize.
- **Iso-Active Reallocation:**
  - `v0.1`: Tier 1 Sparse `top_k=8 × 128 = 1024` active FFN dim.
  - `v0.2`: **Tier 0 Shared Spine (`d_shared=256`, always-on)** + **Tier 1 Sparse (`top_k=6 × 128 = 768`)** = **identical `1024` active FFN dim**.
- **Precision & Kernel Unity:** Unified **1.58-bit Ternary `BitLinear` + ReLU²** (2-matrix: `w_up`, `w_down`, no gate matrix) so worst-case CPUs without AVX-VNNI (e.g., AMD Zen 3) execute a single uniform LUT path.
- **Hardware Mapping (`export.py` & `config.py`):**
  - Tagged `tier="TIER0_SPINE"` in export manifest.
  - Budgeted & packed at **2-Trit/Nibble (2.0 bpw, zero-unpack L3 execution)**:
    - 12 layers × `2 × 768 × 256` = `4.72 M` params → **`1.125 MiB`** in L3.
    - Total L3 resident footprint = State (`3.844 MiB`) + Tier 0 Spine (`1.125 MiB`) = **`4.969 MiB`** (`<= 6.0 MiB` budget).
  - Tier 1 active DRAM read per token drops from `9.326 MiB` (`v0.1`) to **`~8.42 MiB`** (`v0.2`).

### Upgrade B: Loss-Free Dynamic Bias Load Balancing
- Add config field `load_balance_mode: Literal["aux", "bias"] = "aux"` (`v0.1` defaults to `"aux"`, `v0.2` uses `"bias"`), plus `router_bias_gamma: float = 1e-3`.
- **Mechanism:**
  - Maintain a non-parameter buffer `router_bias` of shape `[n_blocks]` initialized to zeros.
  - Block selection uses `topk(logits + router_bias, k=top_k)`.
  - Gating weights applied to selected block outputs MUST use the **unbiased** `softmax(logits)` values (renormalized over the selected Top-K).
  - When `load_balance_mode == "bias"`, `aux_loss` is `0.0`. After each training forward/step, update `router_bias` with no grad:
    `router_bias += gamma * sign(expected_load - observed_load)` (clamped to e.g. `[-5.0, 5.0]`).
- **Telemetry:** Log `router_bias_min`, `router_bias_max`, `router_entropy`, `block_hits [min, max]`, and `starved_blocks` (count of blocks with 0 hits).

### Upgrade C: Tier 2 RAM-Resident $O(1)$ Product Key Memory (`PKM`)
- **Placement:** Inserted at the reserved hook `layer_idx == n_layers // 2` (configurable via `use_pkm: bool = False`, `pkm_layer_idx: Optional[int] = None`).
- **Structure (`v0.2` Validation Scale):**
  - `pkm_n_keys: int = 256` → $N = 256 \times 256 = 65,536$ total slots.
  - `pkm_heads: int = 4`, `pkm_key_dim: int = 128` (two subkeys of 64 each), `pkm_sub_topk: int = 32`, `pkm_top_k: int = 32`.
  - **Lookup:** Project input `x` into two subqueries `(q1, q2)` per head → L2-normalize (or RMSNorm) both subqueries and subkeys with learnable log-temperature (prevents key collapse) → top-32 on each subkey table → Cartesian candidate scores (`32 × 32 = 1024`) → global Top-32 slot indices → weighted gather from RAM Value table (`nn.Embedding(N, d_model)`).
  - **Output:** Residual addition with a zero-initialized learnable scalar gate (or RMSNorm + projection) so attaching PKM never destabilizes early training.
  - **Value Storage & Cost:** Tagged `tier="TIER2_PKM"`. INT8 quantized export: `65,536 × 768 B = 48.0 MiB` RAM footprint; **per-token random read = `32 × 768 B = 24.0 KiB` (~0.023 MiB)**.
- **Critical Optimizer Rule (`train.py`):**
  - PKM value table (`pkm.values.weight`) MUST be placed in a separate AdamW parameter group with **`weight_decay = 0.0`** and **`lr = base_lr * pkm_lr_mult`** (default `pkm_lr_mult = 5.0`) to prevent unselected slots from decaying to zero.
- **Telemetry:** Track `pkm_slot_coverage_pct` (cumulative unique slots hit over an epoch/window divided by total slots) and `pkm_entropy`.

---

## 3. Synthetic Entity-Fact KB Benchmark (`eval_fact_kb`)
To isolate and prove Tier 2 PKM's factual offloading capability beyond raw parameter count:
- **Dataset Generator (`scripts/prepare_fact_kb.py`):**
  - Deterministically generate `N` synthetic facts (default `N=2000` for fast CPU runs, scalable to `10,000+`) mapping fictional entities/chip specs/API keys to multi-token target values (e.g., `SPEC_ID_0419 | clock=142MHz | cache=24MB | codename=Kestrel-7`).
  - Emit (a) training corpus mixing facts across multiple paraphrased phrasing templates + background filler text, and (b) held-out query prompts (`"What is the codename of SPEC_ID_0419? Answer:"`) in JSONL format.
- **Evaluator (`scripts/eval_fact_kb.py`):**
  - Evaluate exact-match accuracy and mean target token log-prob across `v0.1`, `v0.2_spine_bias` (PKM off), and `v0.2_full_pkm` (PKM on).

---

## 4. Revision Tracking & Experiment Ledger (`REVISIONS.md`)
Maintain `REVISIONS.md` at repo root recording every architectural revision with:
- Revision ID (`v0.1`, `v0.2-spine-bias`, `v0.2-full-pkm`), config path, git commit (if git is initialized), total/active params, L3 state+spine MiB, Tier 1 DRAM MiB/tok, Tier 2 PKM KiB/tok, test status, and benchmark tables (CE/PPL, starved blocks, Fact-KB accuracy, Passkey recall).
