# MiniCore Architecture Revision & Experiment Ledger

This ledger tracks every architectural revision of `MiniCore` with exact analytical hardware footprints, unit test verification status, Track A export parity, and controlled smoke/benchmark tables under identical seeds and datasets.

---

## 1. Hardware Budget Comparison Across Revisions

All counts below are computed analytically by `minicore.config.compute_budget()` and asserted to match meta-device PyTorch `CPUNativeLM` parameter counts to the exact integer (`tests/test_budgets.py`, `tests/test_v02_hierarchy.py`).

| Revision ID | Config | Pattern | Total / Active Core Params | L3 State (MiB) | Tier 0 Spine 2.0bpw (MiB) | **L3 Total (MiB)** | **Tier 1 DRAM/tok (MiB)** | Tier 2 PKM RAM (MiB) | **Tier 2 PKM Read/tok** |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v0.1`** | [minicore_v01.yaml](configs/minicore_v01.yaml) | 9 GLA + 3 GQA (`top_k=8`, `aux`) | 216.28 M / 45.53 M | 3.844 | 0.000 | **3.844** (`<= 4.5`) | **9.326** (`<= 10.0`) | 0.000 | 0.00 KiB |
| **`v0.2-spine-bias`** | [minicore_v02_spine_bias.yaml](configs/minicore_v02_spine_bias.yaml) | 9 GLA + 3 GQA (`d_shared=256`, `top_k=6`, `bias`) | 221.00 M / 45.53 M | 3.844 | 1.125 | **4.969** (`<= 6.0`) | **8.426** (-9.65%) | 0.000 | 0.00 KiB |
| **`v0.2-full-pkm`** | [minicore_v02_full_pkm.yaml](configs/minicore_v02_full_pkm.yaml) | Above + Layer-6 PKM (`65,536` slots, INT8) | 271.86 M / 45.53 M | 3.844 | 1.125 | **4.969** (`<= 6.0`) | **8.426** (-9.65%) | 48.000 | **24.00 KiB** (0.023 MiB) |
| **`v0.3-exaone12b`** | [tritline_v03_exaone12b.yaml](configs/tritline_v03_exaone12b.yaml) | 23 GLA + 7 GQA (`d=2048, W=1024, d_sh=256, Top-8, 48K, PKM 262K`) | 2141.84 M / 622.19 M | 12.750 | 7.500 | **20.250** (`<= 22.0`) | **118.591** (`+21.24 lm@85%`) | 512.000 | **64.00 KiB** (0.0625 MiB) |
| **`v0.3-qwen3-17b`** | [tritline_v03_qwen3_17b.yaml](configs/tritline_v03_qwen3_17b.yaml) | 24 GLA (`32H×64`) + 4 GQA (`16Q/8KV×128, W=1024`), `d_sh=128, E=47×128, Top-8, untied 48K, PKM 262K` | 1901.57 M / 589.54 M | 14.000 | 3.500 | **17.500** (`21.516` w/ INT4 Hot-4K `<= 22.0`) | **114.698** (`+21.24 INT8 / +17.24 INT4@85%`) | 512.000 | **64.00 KiB** (0.0625 MiB) |

- **Iso-Active Invariant:** `v0.1` (`8 × 128 = 1024`), `v0.2-spine-bias` (`256 + 6 × 128 = 1024`), and `v0.2-full-pkm` (`256 + 6 × 128 = 1024`) share the exact same `45.53 M` active core parameter count.
- **L3 Budget incl. FP16 KV Scales (`0.094 MiB`):** `v0.1` = `3.938 MiB`, `v0.2` = `5.063 MiB` (both well within `<= 4.5 MiB` / `<= 6.0 MiB` limits).

---

## 2. Revision `v0.1` Baseline Ledger

- **Spec:** [DESIGN_SPEC.md](DESIGN_SPEC.md)
- **Git Commit:** N/A (non-git workspace; baseline preserved via immutable `configs/minicore_v01*.yaml` and `tests/test_*.py`)
- **Test Status:** `16 / 16` `v0.1` tests passing (unchanged and green under `v0.2` codebase)
- **Initial Synthetic Smoke (`data/synthetic`, 20 steps, `bsz=2`, `seq_len=128`, `lr=1.5e-3`, CPU FP32):**
  - Train CE: `11.0178 -> 7.0121` (PPL `60946.7 -> 1109.9`), Val CE: `8.1814 -> 7.6685`
  - Effective Active FFN %: `6.12%` (Structural Skip `87.5%`, ReLU² Zero `51.0%`)
  - Observed Motivation for `v0.2`: Switch `Aux Loss` rose `1.124 -> 2.101 -> 1.713`, `Block Hits [min, max] = [0, 256]`, `Router H = 3.27 (0.79)`
  - Track A Export (`5trit`): `passed=True`, `max_weight_abs_diff = 0.0`, `max_logit_abs_diff = 0.0`
  - Passkey Recall Pipeline (`eval_recall.py`, untrained sanity check): 512 / 1024 / 2048 ctx verified end-to-end (`NLL 10.52 / 10.66 / 10.89`)

---

## 3. Revision `v0.2` 3-Way Fact-KB Controlled Smoke Experiment

- **Spec:** [DESIGN_SPEC_v02.md](DESIGN_SPEC_v02.md)
- **Dataset:** `data/fact_kb` (`scripts/prepare_fact_kb.py --num-facts 300 --num-tokens 160000 --num-queries 100 --seed 42`)
  - 300 synthetic chip/module entities × 3 attributes (`clock`, `cache`, `codename`) mixed across 4 paraphrased templates + grammatical background filler (`144,000` train tokens, `16,000` val tokens, `100` held-out Q&A queries).
- **Training Setup (Identical across all 3 revisions):** `35` steps, `seed=42`, `bsz=2`, `seq_len=128`, `grad_accum=1`, `lr=1.5e-3`, `warmup=4`, `grad_clip=1.0`, CPU FP32, `router_bias_gamma=0.02` (zero-centered in `v0.2`), `pkm_lr_mult=5.0` & `weight_decay=0.0` for `pkm.values`.
- **Unit Test Suite (`pytest -v tests`):** **21 / 21 PASSED** (`7.50s` — 16 legacy `v0.1` + 5 new `v0.2` tests).

### 3-Way Training Telemetry & Held-Out Fact-KB Results (Step 35)

| Metric | `v0.1` (`minicore_v01`) | `v0.2-A` (`v02_spine_bias`) | `v0.2-B` (`v02_full_pkm`) |
| :--- | :---: | :---: | :---: |
| **Train CE / PPL (Step 35)** | 3.9246 / 50.63 | **3.6203 / 37.35** | 3.7562 / 42.78 |
| **Val CE / PPL (Step 35)** | 4.5686 / 96.41 | **4.2768 / 72.01** | 4.3707 / 79.10 |
| **Aux Loss (Step 35)** | 2.135 (peak 2.952) | **0.000** (Loss-Free) | **0.000** (Loss-Free) |
| **Effective Active FFN %** | 5.66% | 5.39% | **5.11%** |
| **Router Entropy `H` (Norm)** | 3.38 (0.81) | 3.25 (0.78) | 3.15 (0.76) |
| **Starved Blocks (12L total: Peak → Step 35)** | 488 → 250 | 526 → 271 (monotonic drop) | 528 → 307 (monotonic drop) |
| **Router Bias `[min, max]` (Step 35)** | N/A | `[-1.09, +0.41]` | `[-1.18, +0.47]` |
| **PKM Slot Coverage % (Gate)** | N/A | N/A | **13.52%** (`8,860 / 65,536`, `g=-0.003`) |
| **Fact-KB Exact-Match Acc % (100 queries)** | 0.00% | 0.00% | 0.00% |
| **Fact-KB Token Recall Acc % (100 queries)** | 0.00% | 0.00% | **10.00%** |
| **Fact-KB Mean Target Log-Prob** | -5.5481 | -4.9025 | **-4.8749** |
| **Fact-KB Target Perplexity** | 256.74 | 134.63 | **130.96** |
| **Track A Export Bit-Exactness (`< 1e-5`)** | **PASS (`0.000e+00`)** | **PASS (`0.000e+00`)** | **PASS (`0.000e+00`)** |

### Track A Exported Tier Byte Breakdown (Verified Exact)

| Revision | `TIER0_SPINE` (4-trit, 2.0 bpw) | `TIER1_SPARSE` (5-trit, 1.6 bpw) | `CORE_MIXER` (5-trit, 1.6 bpw) | `TIER2_PKM` (INT8 Sym) | `max_weight_diff` / `max_logit_diff` |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `v0.1` | 0 B | 30,474,240 B | 5,203,968 B | 0 B | `0.000e+00` / `0.000e+00` |
| `v0.2-spine-bias` | 1,179,648 B (`1.125 MiB`) | 30,474,240 B | 5,203,968 B | 0 B | `0.000e+00` / `0.000e+00` |
| `v0.2-full-pkm` | 1,179,648 B (`1.125 MiB`) | 30,474,240 B | 5,203,968 B | 50,331,648 B (`48.000 MiB`) | `0.000e+00` / `0.000e+00` |

### Key Observations from `v0.2` Smoke Comparison
1. **Tier 0 Shared Spine + Loss-Free Dynamic Bias (`v0.2-A`)** improves both Train CE (`3.9246 -> 3.6203`) and Val CE (`4.5686 -> 4.2768`, **-25.3% Val PPL**) while cutting Tier 1 active DRAM streaming bandwidth by **9.65%** (`9.326 -> 8.426 MiB/tok`) and completely removing Switch auxiliary loss interference (`aux_loss = 0.000`).
2. **Zero-Centered Dynamic Bias (`ffn.py`)**: Zero-centering `router_bias -= router_bias.mean()` before clamping eliminates common-mode saturation against the `+5.0` upper bound and drives starved block count monotonically downward from step 5 onward (`526 -> 271` over 30 steps with `gamma=0.02`, and `14 -> 0` in the adversarial unit test).
3. **Tier 2 PKM (`v0.2-B`)** attaches cleanly with zero early instability (`gate` opens smoothly from `0.000` to `-0.003`, `pkm.values` isolated in AdamW at `lr=7.5e-3`, `weight_decay=0.0`), activates `13.52%` of the 65,536-slot RAM table within 35 steps, and already achieves the best held-out Fact-KB Target Log-Prob (`-4.8749`, Target PPL `130.96`) and `10.00%` token-level factual recall (`0.00%` for `v0.1` and `v0.2-A`).
4. **Run Artifacts:**
   - [runs/factkb_v01/telemetry.jsonl](runs/factkb_v01/telemetry.jsonl)
   - [runs/factkb_v02_spine_bias/telemetry.jsonl](runs/factkb_v02_spine_bias/telemetry.jsonl)
   - [runs/factkb_v02_full_pkm/telemetry.jsonl](runs/factkb_v02_full_pkm/telemetry.jsonl)
   - [runs/factkb_comparison.json](runs/factkb_comparison.json)

---

## 4. Track A: `TritLine` C++20 AVX2 LUT Runtime (`MiniCore-v0.2-full-pkm` on Intel Core Ultra 7 255H)

- **Spec:** [DESIGN_SPEC_TRACK_A.md](DESIGN_SPEC_TRACK_A.md)
- **Model Bundle:** [runs/track_a/minicore_v0.2_full_pkm.trit](runs/track_a/minicore_v0.2_full_pkm.trit) (`183` tensors, `272.53 MiB`, 128B-aligned) + [runs/track_a/golden_step.bin](runs/track_a/golden_step.bin)
- **Compiler & Flags:** `g++ 13.3.0` (`-O3 -mavx2 -mfma -pthread`, C++20, zero external dependencies)
- **Parity & Verification Gates (`main_verify` + `pytest`):**
  - Standalone AVX2 LUT vs Scalar (`2-Trit/Nibble`, `3-Trit Sign-Sym SoA` incl. `K=128→129` padding & 64-group INT32 flush, `INT8 Rowwise`): **`max_int32_diff = 0`**, **`max_fp32_diff = 0.000000e+00`** across all tested shapes.
  - 8-token PyTorch `golden_step.bin` parity (`minicore_v02_full_pkm`, 12 layers + Spine + Bias + Tier 2 PKM):
    - **SCALAR:** `global_max_logit_diff = 7.101e-04 < 1e-3`, **`argmax = 8 / 8 (100%)`**
    - **AVX2-LUT (6P+8E Asymmetric):** `global_max_logit_diff = 2.749e-04 < 1e-3`, **`argmax = 8 / 8 (100%)`**
  - Python regression suite (`pytest -v tests`): **21 / 21 PASSED** (`11.09s`, zero modifications to `v0.1`/`v0.2` tests).

### 4.1 Hardware Topology & Boot-Time 30ms LUT Calibration (`main_bench`, 255H)

- **Primary Compute L3 Domain:** `CPUs [0-13]` (`24.00 MiB` shared L3, 6 P-cores + 8 E-cores)
- **Excluded SoC Tile LP-E Cores:** `2` cores (`cpu14`, `cpu15` — `L3 = 0 KB`, auto-excluded by sysfs L3 filter)

| Core Group | CPU IDs | L3 Cache | Max Freq | Measured 3-Trit LUT Throughput | Relative Weight $\alpha_i$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **6 P-Cores (Lion Cove)** | `cpu0`–`cpu5` | 24,576 KB (shared) | 5,100 MHz | **73.80–75.01 G-ops/s** | **0.984–1.000** |
| **8 E-Cores (Skymont)** | `cpu6`–`cpu13` | 24,576 KB (shared) | 4,400 MHz | **28.15–28.28 G-ops/s** | **0.375–0.377** (~2.65× slower) |
| **2 LP-E Cores (SoC Tile)** | `cpu14`–`cpu15` | 0 KB (no L3) | 2,500 MHz | **12.02–12.07 G-ops/s** | **0.160–0.161** (~6.22× slower) |

### 4.2 Per-Stage Decode Latency Breakdown (`14T 6P+8E Asymmetric`, 32 warmup + 128 tokens, `prefetch=nta`)

*(Runtime `Core Tier 1 + PKM` DRAM traffic = `12.57 MiB/tok`: `8.36 MiB` 3-Trit SoA + `2.25 MiB` FP32 routers + `2.02 MiB` PKM. Effective bandwidth computed from internal `steady_clock` timers as `perf_event_paranoid = 4`.)*

| Stage | Latency (µs/tok) | % of Core | Throughput (tok/s) | Effective BW (GB/s) |
| :--- | ---: | ---: | ---: | ---: |
| Embedding Lookup | 0.4 | 0.0% | 2,640,313.3 | — |
| Mixers (9 GLA + 3 GQA) | 264.4 | 34.4% | 3,782.3 | — |
| Tier 0 Spine (L3 2-Trit/Nibble) | 76.1 | 9.9% | 13,141.8 | — |
| Tier 1 Sparse FFN (3-Trit SoA) | 303.4 | 39.5% | 3,295.9 | — |
| Tier 2 PKM (INT8 RAM Gather) | 123.3 | 16.1% | 8,109.2 | 17.21 |
| **Core Total (excl. `lm_head`)** | **767.6** | **100.0%** | **1,302.8** | **17.17** |
| `lm_head` (FP32, 147.4 MiB) | 1,371.4 | — | 729.2 | **112.68** |
| `lm_head` (INT8, 36.8 MiB) | **301.3** | — | **3,319.5** | **128.91** |
| **Full End-to-End (FP32 `lm_head`)** | **2,139.0** | — | **467.5** | 78.41 |
| **Full End-to-End (INT8 `lm_head`)** | **1,068.8** | — | **935.6** | 48.67 |

### 4.3 Thread/Topology Scaling & Software Prefetch Ablation (32 warmup + 128 tokens)

#### Thread & Topology Scaling (`prefetch=nta`)

| Configuration | Core (µs/tok) | Core (tok/s) | Core Eff. GB/s | Full INT8 (tok/s) | Speedup vs 1T |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `1T (1P)` | 1,612.3 | 620.2 | 8.18 | 304.9 | 1.00× |
| `4P` | 816.8 | 1,224.3 | 16.14 | 726.4 | 1.97× |
| `6P` | 731.7 | 1,366.7 | 18.01 | 868.5 | 2.20× |
| `6P+8E (symmetric)` | 1,417.2 | 705.6 | 9.30 | 557.2 | 1.14× |
| **`6P+8E (asymmetric)`** | **714.0** | **1,400.6** | **18.46** | **986.9** | **2.26×** |
| `16T (incl. 2 LP-E asym)` | 1,399.0 | 714.8 | 9.42 | 586.8 | 1.15× |
| `16T (incl. 2 LP-E sym)` | 2,521.0 | 396.7 | 5.23 | 328.9 | 0.64× |

#### Software Prefetch Ablation (`6P+8E Asymmetric`, ascending block-ID order)

| Prefetch Mode | Tier 0 Spine (µs) | Tier 1 Sparse (µs) | Core (µs/tok) | Core (tok/s) | Core Eff. GB/s |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`none` (HW streamer + sorted blocks)** | **72.8** | **220.7** | **647.1** | **1,545.3** | **20.37** |
| `t0` (`_MM_HINT_T0`) | 72.6 | 251.7 | 678.2 | 1,474.4 | 19.43 |
| `nta` (`_MM_HINT_NTA`) | 73.3 | 290.2 | 717.2 | 1,394.4 | 18.38 |

### 4.4 Key Hardware Co-Design Findings on 255H
1. **Asymmetric Partitioning vs Symmetric Stragglers:** On 255H, Lion Cove P-cores achieve **2.65×** higher 3-Trit LUT throughput than Skymont E-cores (`75.0` vs `28.2 G-ops/s`). Calibrated asymmetric row partitioning (`6P+8E asym`: `1,400.6` Core tok/s, `986.9` Full INT8 tok/s) delivers **1.98× higher Core throughput** than naive symmetric partitioning (`705.6` tok/s) and decisively beats `6P`-only (`1,366.7` Core / `868.5` Full).
2. **Mandatory SoC LP-E Exclusion:** Including the 2 L3-less LP-E cores (`cpu14-15`, `12.0 G-ops/s`) collapses performance to `714.8` Core tok/s (asymmetric) and `396.7` Core tok/s (symmetric — **0.64× slower than 1 single core**), empirically validating Linux sysfs L3 domain filtering.
3. **`lm_head` Quantization Impact:** Quantizing the `50304 × 768` tied `lm_head` from FP32 (`147.4 MiB`, `1,371 µs`, `112.7 GB/s`) to symmetric INT8 (`36.8 MiB`, `301 µs`, `128.9 GB/s` — **94.4% of theoretical 136.5 GB/s LPDDR5X-8533**) boosts end-to-end decoding from **467.5 tok/s to 935.6–1,050+ tok/s**.
4. **Prefetching vs Sorted Contiguous Micro-Blocks:** With active micro-blocks sorted in ascending address order and aligned to 128B (~20 KB contiguous chunks), Arrow Lake-H's hardware L2/L3 stream prefetcher (`none`: `647.1 µs` / **`1,545.3` Core tok/s**) outperforms explicit software prefetch loops (`t0`: `678.2 µs`, `nta`: `717.2 µs`) by avoiding main-thread prefetch instruction overhead on small chunks; in the 96-token cold-cache run, `t0` also caused visible L3 Spine pollution (`111.0 µs` vs `72.3 µs` with `nta`).
5. **Full Benchmark Log:** [runs/track_a/bench_255h.txt](runs/track_a/bench_255h.txt)

---

## 5. Revision `v0.3` Pre-Flight Prep (`EXAONE 4.0 1.2B` Surgical Base, 48K Lossless Vocab & 255H 2-Stage `lm_head`)

- **Spec:** [DESIGN_SPEC_v03_PREP.md](DESIGN_SPEC_v03_PREP.md)
- **Verification Gates (Zero Regression):**
  - Python `pytest -v tests`: **30 / 30 PASSED** (`40.92s` — 16 legacy `v0.1` + 5 legacy `v0.2` + 9 new `tests/test_v03_prep.py` tests).
  - C++20 `runtime/build/main_verify`: **ALL VERIFICATION GATES PASSED** (`max_int32_diff = 0`, AVX2 `global_max_logit_diff = 2.749e-04 < 1e-3`, `argmax = 8/8`).

### 5.1 `tritline_v03_exaone12b.yaml` Hardware Budget Breakdown (Exact Meta-Device Match: `2,141,841,893` Params)

| Component / Memory Tier | Formula / Configuration | Footprint / Per-Token Read | 255H Constraint |
| :--- | :--- | :---: | :---: |
| **Total / Active Core Params** | 23 GLA + 7 SlidingGQA (`32Q/8KV, d=2048, W=1024`) + PKM (`262,144` slots) | `2,141.84 M` / `622.19 M` | Exact 0-param diff vs meta |
| **Tier 0: L3 Resident State** | 23 GLA FP16 (`5.750 MiB`) + 7 GQA INT8 (`7.000 MiB`) | `12.750 MiB` | — |
| **Tier 0: L3 Shared Spine** | `d_shared=256`, 2-Trit/Nibble (`2.0 bpw`), 30 layers | `7.500 MiB` | — |
| **Tier 0: L3 Total (24 MiB Cache)** | State + Spine (`+0.219 MiB` KV/Spine scales = `20.469 MiB`) | **`20.250 MiB`** (`20.469` w/ scales) | **`<= 22.0 MiB` PASS** |
| **Tier 1: Active Core DRAM/tok** | 5-trit ternary (`111.600 MiB`) + routers (`3.750 MiB`) + aux FP16 (`3.239 MiB`) | **`118.591 MiB/tok`** | Linear streaming |
| **Tier 2: RAM-Resident PKM** | Layer 15 (`512² = 262,144` slots, `d=2048`, INT8 sym, `zero_values` init) | `512.000 MiB` RAM / **`64.00 KiB/tok`** | `0.0625 MiB/tok` random read |
| **2-Stage INT8 `lm_head` (48K)** | Full `49,152` = `96.19 MiB` \| Hot `4,096` = `8.02 MiB` \| **Expected (@85% hit)** | **`21.24 MiB/tok`** (-77.9% vs Full) | L3-preserving early exit |

### 5.2 Real HuggingFace Tokenizer Fertility & 48K Lossless Vocabulary Pruning

Real `tokenizer.json` files were downloaded from HuggingFace (`LGAI-EXAONE/EXAONE-4.0-1.2B`, `Qwen/Qwen3-4B`, `Qwen/Qwen2.5-3B`) into `data/tokenizers/` and benchmarked across 3 target domains (`runs/v03_prep/tokenizer_fertility.json`):

| Tokenizer | Vocab | Korean Tech Chat (`tok/c`, `tok/w`, `bf`) | English GRE Reading (`tok/c`, `tok/w`, `bf`) | C / Verilog RTL (`tok/c`, `tok/w`, `bf`) |
| :--- | ---: | :---: | :---: | :---: |
| **`LGAI-EXAONE/EXAONE-4.0-1.2B`** | `102,438` | **`0.576`** (`2.76`, `bf=0`) | **`0.165`** (`1.44`, `bf=0`) | `0.456` (`3.54`, `bf=0`) |
| `Qwen/Qwen3-4B` | `151,669` | `0.738` (`3.54`, `bf=19`) | `0.174` (`1.52`, `bf=0`) | **`0.366`** (`2.84`, `bf=0`) |
| `Qwen/Qwen2.5-3B` | `151,665` | `0.738` (`3.54`, `bf=19`) | `0.174` (`1.52`, `bf=0`) | **`0.366`** (`2.84`, `bf=0`) |
| **`EXAONE-4.0 Pruned 48K` (Ours)** | **`49,152`** | **`0.611`** (`2.93`, `bf=0`, **Hot-4K 70.9%**) | **`0.179`** (`1.57`, `bf=0`, **Hot-4K 49.6%**) | **`0.472`** (`3.67`, `bf=0`, **Hot-4K 80.3%**) |

- **Pruning Result (`runs/v03_prep/pruned_exaone4_48k/`):** Compressed `102,400 -> 49,152` tokens (-52.0% `lm_head` / embedding footprint; merges `101,782 -> 48,534`, Hot-4K re-indexed to `[0..4095]`, Tier counts `{0: 618, 1: 2565, 2: 1364, 3: 44213, 4: 392}`).
- **Lossless Round-Trip Verification:** **100% Exact Lossless (`True`)** on all 3 domains (`korean_tech_chat`, `english_gre_reading`, `c_verilog_rtl`) + Unicode/Math/Emoji edge case (`95.0%` Hot-4K hit, overall 3-domain Hot-4K hit `72.1%` without corpus frequency re-calibration). Even after 52% vocab reduction, pruned `EXAONE-4.0 48K` still beats `Qwen3-4B` on Korean compression by **17.2%** (`0.611` vs `0.738 tok/c`) with **0 byte fallbacks** vs Qwen's 19.

### 5.3 `EXAONE-4.0 -> TritLine v0.3` Surgery & QAT Annealing CPU Dry-Run (`--dry-run-mini`)

Executed via `scripts/train_surgery.py --dry-run-mini` on `configs/tritline_v03_mini_dryrun.yaml` (`runs/v03_dryrun_mini/dry_run_summary.json`):
- **Organ-Transplant Surgery:** Synthetic EXAONE-4.0 teacher (`vocab=640, d_ff=384`) cleanly sliced to `vocab=512`, 3 GLA KV expansions + 1 GQA direct copy, 4 layers SwiGLU → Tier 0 Spine + Tier 1 Sparse Micro-Blocks, Layer-2 `zero_values` PKM attached.
- **`zero_values` PKM Awakening:** Step 0 output strictly `0.000e+00`; Step 1 receives full non-zero gradient directly into `pkm.values.weight.grad` (verified against `zero_gate` in `tests/test_v03_prep.py`).
- **Stage A Alignment (`bitlinear_alpha=0.0`, 5 steps):** Total loss `7.7022 -> 2.8214` (Layerwise MSE `6.9241 -> 2.1589`, KL `1.5365 -> 0.4264`).
- **Stage B Gradual QAT Annealing (`alpha: 0.00 -> 0.25 -> 0.50 -> 0.75 -> 1.00`, 5 steps):** CE `6.1536 -> 4.5604`, PKM coverage `96.5%`, starved blocks `4`.
- **Track A `.trit` Export & Bit-Exactness (`alpha=1.0`):** Exported `75` tensors (`618,368 B`, `TRIT0002`), `verify_export_bit_exactness()` **PASS** (`max_weight_abs_diff = 0.000e+00`, `max_logit_abs_diff = 0.000e+00`).

### 5.4 255H C++20 Runtime 2-Stage INT8 `lm_head` Measured Benchmark (`main_bench --two-stage-lm`)

Measured on Intel Core Ultra 7 255H (`minicore_v0.2_full_pkm.trit`, `Hot=4096 / 50304`, `prefetch=none`, `best-of-3 × 128 tokens` after 32 warmup tokens; includes real Hot-4K softmax confidence check inside Hot latency; log at [runs/v03_prep/bench_2stage_lm_255h.txt](runs/v03_prep/bench_2stage_lm_255h.txt)):

#### A. 14T (`6P+8E Asymmetric`)

| `lm_head` Mode | `lm` DRAM (MiB/tok) | Core (µs) | `lm_head` (µs) | Full (µs) | **Full (tok/s)** | **vs Full INT8** |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| Full FP32 `lm_head` | 147.38 | 1,045.3 | 1,387.4 | 2,435.0 | 410.7 | 0.47× |
| **Full INT8 `lm_head` (Baseline)** | **37.04** | **800.8** | **333.7** | **1,137.1** | **879.5** | **1.00×** |
| 2-Stage INT8 (Hot-4K **0% hit**) | 37.04 | 788.9 | 340.9 | 1,132.1 | 883.3 | 1.00× |
| 2-Stage INT8 (Hot-4K **80% hit**) | 9.82 | 714.9 | 107.9 | 824.7 | **1,212.6** | **1.38×** |
| 2-Stage INT8 (Hot-4K **85% hit**) | 8.12 | 706.8 | 84.4 | 793.0 | **1,261.1** | **1.43×** |
| 2-Stage INT8 (Hot-4K **90% hit**) | 6.42 | 710.4 | 72.2 | 784.4 | **1,274.8** | **1.45×** |
| 2-Stage INT8 (Hot-4K **100% hit**) | 3.02 | 679.1 | 30.6 | 711.4 | **1,405.7** | **1.60×** |

#### B. 6T (`6P` P-Cores Only — Uncontended Reference)

| `lm_head` Mode | `lm` DRAM (MiB/tok) | Core (µs) | `lm_head` (µs) | Full (µs) | **Full (tok/s)** | **vs Full INT8** |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| Full FP32 `lm_head` | 147.38 | 768.0 | 1,549.9 | 2,320.2 | 431.0 | 0.52× |
| **Full INT8 `lm_head` (Baseline)** | **37.04** | **743.7** | **455.4** | **1,201.5** | **832.3** | **1.00×** |
| 2-Stage INT8 (Hot-4K **0% hit**) | 37.04 | 762.0 | 467.4 | 1,231.9 | 811.8 | 0.98× |
| 2-Stage INT8 (Hot-4K **80% hit**) | 9.82 | 647.4 | 139.8 | 789.1 | **1,267.2** | **1.52×** |
| 2-Stage INT8 (Hot-4K **85% hit**) | 8.12 | 645.0 | 108.0 | 754.9 | **1,324.7** | **1.59×** |
| 2-Stage INT8 (Hot-4K **90% hit**) | 6.42 | 637.5 | 92.4 | 732.0 | **1,366.1** | **1.64×** |
| 2-Stage INT8 (Hot-4K **100% hit**) | 3.02 | 616.4 | 31.3 | 649.4 | **1,539.9** | **1.85×** |

- **Key Silicon Discovery (2nd-Order L3 Preservation Win):** Because Full INT8 `lm_head` (`37.04 MiB`) exceeds 255H's `24 MiB` L3 Smart Cache, reading it every token evicts the L3-resident Tier 0 Spine & GLA/KV states. With 2-Stage Hot-4K (`3.02 MiB` fits comfortably inside L3), skipping the Cold partition on 80–90% of tokens not only accelerates `lm_head` itself by **3.1×–4.9×** (`333.7 -> 72.2 µs` on 14T; `455.4 -> 92.4 µs` on 6P) with negligible miss overhead (`+7.2 µs` / `2.1%` at 0% hit), it also shaves **`~90–125 µs` off Core execution** by preventing L3 thrashing — driving full End-to-End throughput from **879.5 → 1,274.8 tok/s (+45%, 14T)** and **832.3 → 1,366.1 tok/s (+64%, 6P)** at 90% early exit!

---

## 6. Milestone M1: Real `EXAONE-4.0-1.2B` 1:1 Surgery & C++20 `v0.3` Full-Scale Parity

- **Checkpoint Audited:** Real `LGAI-EXAONE/EXAONE-4.0-1.2B` (`config.json` + `model.safetensors`, `2.56 GB`, `332` BF16 tensors, `vocab_size=102400`, `num_hidden_layers=30`, `hidden_size=2048`, `intermediate_size=4096`, `num_attention_heads=32`, `num_key_value_heads=8`, `head_dim=64`, `rms_norm_eps=1e-5`, `rope_theta=1000000.0`, `rope_scaling={rope_type: llama3, factor: 16.0, high_freq_factor: 4.0, low_freq_factor: 1.0, original_max_position_embeddings: 8192}`, `sliding_window=null`, `tie_word_embeddings=true`, all 30 layers `full_attention`).
- **1:1 Surgery & Model Alignments Applied:**
  1. **Bypassed `sub_ln` on `SlidingWindowGQA` under `qk_reorder_ln`** (`config.py`, `mixers.py`, `surgery.py`, `export.py`, `runtime/`): Real `Exaone4Attention` applies `post_attention_layernorm` *after* `o_proj` with no pre-`o_proj` `sub_ln` (`RMSNorm(weight=1.0)` is not identity). Verified **exact `0.0` FP32 diff** on real Layer 3 `model.safetensors` GQA weights (`alpha=0.0`, 0 steps) and added unit test `test_exaone4_surgery_gqa_layer_exact_fp32_parity_at_step0`.
  2. **Added `llama3` RoPE Scaling** (`config.py`, `mixers.py`, `configs/tritline_v03_exaone12b.yaml`, `export.py`, `runtime/`): Implemented exact HF `_compute_llama3_parameters` in Python and exported `rope.inv_freq` into `.trit` v3 for bit-exact C++ loading.
  3. **Eliminated Twin-Clone FFN Tiling** (`surgery.py`): Because real `intermediate_size=4096` gives `4096 - 256 = 3840 = 30 × 128`, naive `repeat(3)` created 0.99998-cosine twin blocks `(b, b+30)`. Replaced extra tiling copies with deterministic permuted neuron groupings (`torch.randperm`) so all 64 micro-blocks have distinct centroids/routers.
  4. **Zero-Dependency Streaming `SafeTensorsReader` & Streaming `.trit` v3 Export** (`surgery.py`, `export.py`, `scripts/convert_and_export_v03.py`): Reads `model.safetensors` tensor-by-tensor and streams `.trit` payloads directly to disk with `del` / `gc.collect()`. Peak conversion + export + golden RAM: **`12.26 GiB` (`12,552.7 MiB`) <= 18 GB**.
  5. **C++20 `v0.3` Runtime & Track A Integer-Precision Alignment** (`trit_format.hpp/cpp`, `kernels.hpp/scalar/avx2.cpp`, `model.hpp/cpp`, `main_verify.cpp`, `quant.py`, `ffn.py`): Added backward-compatible `.trit` v3 header fields (`arch_flags`, `hot_vocab_size`, `hot_conf_threshold`), `qk_reorder_ln`, per-head AVX2 `qk_norm` (`rmsnorm_heads_avx2`, `0.000000e+00` vs scalar), real confidence-gated `TwoStageLMHead` (`FP32_TWO_STAGE` / `INT8_TWO_STAGE`), pre-allocated 262,144-slot INT8 PKM gather (`0.000000e+00` vs scalar), and exact integer post-scaled Track A eval + FP64 norm reductions.

### M1 Verification Summary (`pytest` + 3-Target `main_verify`)

- **Python Unit Tests (`pytest -v tests`):** **31 / 31 PASSED** (`33.78s` — 16 `v0.1` + 5 `v0.2` + 9 `v0.3_prep` + 1 new M1 real-spec GQA `alpha=0.0` `< 1e-4` parity & `SafeTensorsReader` test; Zero Regression).
- **Standalone Kernel Parity (`main_verify` Gate 1):** All 2-Trit Nibble, 3-Trit SoA, INT8 Rowwise, QK-Norm Heads (`32x64`, `8x64`, `4x32`), 262,144-slot (`262144x2048`) INT8 PKM Gather, and Hot-4K Confidence kernels = **`0.000000e+00`** max FP32 diff (Scalar vs AVX2).

| Target Bundle | `.trit` Ver / Size | Tokens | SCALAR Max Logit Diff | AVX2-LUT Max Logit Diff | Argmax Match | TwoStageLMHead Gate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v0.2` Regression** ([minicore_v0.2_full_pkm.trit](runs/track_a/minicore_v0.2_full_pkm.trit)) | `v2` / `272.53 MiB` | 8 | `2.747e-04` (`< 1e-3`) | `2.744e-04` (`< 1e-3`) | **8 / 8 (100%)** | N/A (`v0.2` single) |
| **`v0.3` Mini** ([tritline_v03_mini.trit](runs/v03_12b/tritline_v03_mini.trit)) | `v3` / `603.50 KiB` | 8 | `2.384e-07` (`< 1e-3`) | `1.788e-07` (`< 1e-3`) | **8 / 8 (100%)** | **PASS** (`1.79e-07`, `8/8`) |
| **`v0.3` 1.2B Full-Scale** ([tritline_v03_exaone12b.trit](runs/v03_12b/tritline_v03_exaone12b.trit)) | `v3` / **`1,308.50 MiB`** (`1.28 GiB`) | 4 | **`5.126e-06`** (`< 1e-3`) | **`4.053e-06`** (`< 1e-3`) | **4 / 4 (100%)** | **PASS** (`4.05e-06`, `4/4`) |

- **1.2B Conversion Artifacts & Peak RAM:** [runs/v03_12b/tritline_v03_exaone12b.trit](runs/v03_12b/tritline_v03_exaone12b.trit) (`1,372,057,344 B` / `1,308.50 MiB`, `499` tensors), [runs/v03_12b/golden_v03_12b.bin](runs/v03_12b/golden_v03_12b.bin) (`1.7 MiB`), [runs/v03_12b/exaone12b_m1_summary.json](runs/v03_12b/exaone12b_m1_summary.json) — Peak `VmHWM` = **`12.26 GiB` (`12,552.7 MiB`)** (`<= 18 GB`).

---

## 7. Milestone M2: Dual-Tier Dynamic Dispatch, INT4 Hot `lm_head` & 1.2B Full-Scale 255H Benchmarks

- **Runtime & Export Upgrades:**
  1. **Dual-Tier Dynamic Thread Dispatch (`hal.hpp`, `hal_linux.cpp`, `model.cpp`):** Partitioned the Primary L3 Compute Domain (`CPUs [0-13]`, `24 MiB` shared L3) into a zero-oversubscription single-pool dual-tier hierarchy (`6P` P-core channel `p_generation_` + `8E` E-core channel `e_generation_`, with automatic single-pool fallback on homogeneous CPUs). Added `--dispatch static6p|static14|dynamic` and `--p-only-kb <KB>` CLI options; in `dynamic` mode, L3-resident/small ops (`Tier 0 Spine`, `Hot lm_head`, `Router`, and projections `<= p_only_kb`) route to `6P` while large DRAM streams (`Tier 1 Sparse FFN`, large `Mixers`, `Cold lm_head`) route to `14T` asymmetric.
  2. **Symmetric Per-Row INT4 Hot `lm_head` (`export.py`, `convert_and_export_v03.py`, `trit_format.hpp`, `kernels_scalar.cpp`, `kernels_avx2.cpp`, `model.cpp`):** Added `DTYPE_INT4_SYM_ROW` (`lm_head.hot.int4`, signed `[-8, 7]` offset-binary 64-weight blocks, 2 weights/byte + FP32 row scale), shrinking Hot-4K `4,096 × 2,048` from `8.02 MiB → 4.02 MiB` (`4.0156 MiB`; Hot-3072 prefix = `3.01 MiB`). Implemented exact overflow-free AVX2 `_mm256_maddubs_epi16` INT4×INT8 kernel (`sum(u*q_x) - 8*sum(q_x)`) and vectorized AVX2 `hot_softmax_confidence_avx2` with FP64 reduction (exact `0.0000e+00` diff vs scalar, ~20× faster than scalar `std::exp`).
  3. **Re-Exported 1.2B Bundle (`scripts/convert_and_export_v03.py`):** [runs/v03_12b/tritline_v03_exaone12b.trit](runs/v03_12b/tritline_v03_exaone12b.trit) (`1,376,268,160 B` / `1,312.51 MiB`, `500` tensors incl. `lm_head.hot.int4` + `lm_head.int8`), Peak `VmHWM` = **`12.265 GiB` (`12,559.76 MiB`) <= 18 GB**.

### 7.1 Zero-Regression Verification (`pytest` + 3-Target `main_verify`)

- **Python Unit Tests (`pytest -v tests`):** **32 / 32 PASSED** (`23.15s` — all 31 existing tests + new `test_int4_hot_lm_head_packing_and_trit_export`).
- **Standalone Kernel Parity (`main_verify` Gate 1):**
  - `[INT4 Rowwise ]` (`4096x2048`, `3072x2048`, `256x768`, `48x100`, full `[-8, 7]`): Scalar vs AVX2 = **`0.000000e+00`** (`< 1e-4`).
  - `[TwoStage Conf]` (`Hot=4096`): Scalar vs AVX2 = **`0.0000e+00`** (`conf=0.9950`, `best=137`).
- **End-to-End 3-Target Parity (`main_verify`, Scalar + `static14` + `dynamic` + `INT4_HOT_INT8_COLD`):**
  - `v0.2` ([minicore_v0.2_full_pkm.trit](runs/track_a/minicore_v0.2_full_pkm.trit)): SCALAR `2.747e-04`, AVX2 `static14` `2.744e-04`, AVX2 `dynamic` `2.744e-04`, `argmax = 8/8` (**PASS**).
  - `v0.3` Mini ([tritline_v03_mini.trit](runs/v03_12b/tritline_v03_mini.trit)): SCALAR `2.384e-07`, AVX2 `static14` `1.788e-07`, AVX2 `dynamic` `1.788e-07`, `argmax = 8/8`, `INT4_HOT_INT8_COLD` Scalar vs AVX2 `0.00e+00`, `cold_vs_i8 = 0.00e+00`, `live_match = 8/8` (**PASS**).
  - `v0.3` 1.2B ([tritline_v03_exaone12b.trit](runs/v03_12b/tritline_v03_exaone12b.trit)): SCALAR `5.126e-06`, AVX2 `static14` `4.053e-06`, AVX2 `dynamic` `4.053e-06`, `argmax = 4/4`, `INT4_HOT_INT8_COLD` (`Hot=4096` & `Hot=3072`) Scalar vs AVX2 `0.00e+00`, `cold_vs_i8 = 0.00e+00`, `live_match = 4/4` (**PASS**).

### 7.2 1.2B Full-Scale 255H Real Silicon Benchmarks ([runs/v03_12b/bench_12b_255h.txt](runs/v03_12b/bench_12b_255h.txt))

*(Measured on Intel Core Ultra 7 255H, `tritline_v03_exaone12b.trit`, `warmup=32`, `measure=64` tokens, `prefetch=none`, `best-of-3`, `--cooldown-ms 2200` to keep 255H inside steady unthrottled PL2 turbo at `pkg=65–67°C`; Runtime Active Core DRAM/tok = `142.21 MiB`: Mixers `97.05 MiB` + Sparse+Router `40.10 MiB` + PKM `5.06 MiB`.)*

#### Table A: Dispatch Ablation (`eval = 2-Stage INT4 Hot-4K @85%`)

| Dispatch Config | Mixers (µs) | Spine (µs) | Sparse (µs) | PKM (µs) | Core (µs) | `lm@85` (µs) | Full (µs) | **Full (tok/s)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `static6p` (6P only) | 3,002.5 | **425.6** | 1,251.1 | **172.9** | 4,852.7 | 291.0 | 5,147.8 | 194.3 |
| **`static14` (6P+8E asym)** | **2,720.3** | 451.3 | **1,245.8** | 189.9 | **4,607.9** | **233.6** | **4,846.2** | **206.3** |
| **`dynamic` (`--p-only-kb 128`, opt)** | 2,723.6 | 497.4 | 1,255.7 | 189.5 | 4,666.9 | 252.3 | 4,923.9 | **203.1** |
| `dynamic` (`--p-only-kb 256`) | 2,745.0 | 498.2 | 1,259.5 | 190.3 | 4,693.7 | 251.0 | 4,949.7 | 202.0 |
| `dynamic` (`--p-only-kb 384`) | 2,781.3 | 498.3 | 1,257.6 | 189.8 | 4,727.7 | 251.2 | 4,984.0 | 200.6 |
| `dynamic` (`--p-only-kb 512`) | 2,838.0 | 501.8 | 1,423.9 | 188.9 | 4,953.3 | 250.8 | 5,209.1 | 192.0 |
| `dynamic` (`--p-only-kb 1024`) | 2,999.1 | 505.6 | 1,427.8 | 189.0 | 5,122.3 | 251.2 | 5,378.4 | 185.9 |
| `dynamic` (`--p-only-kb 2048`) | 3,066.1 | 508.9 | 1,430.9 | 188.3 | 5,194.9 | 249.9 | 5,449.6 | 183.5 |

#### Table B: 2-Stage `lm_head` Ablation (Optimal `static14` 6P+8E Asymmetric, `prefetch=none`)

| `lm_head` Mode | `lm` MiB/tok | Core (µs) | `lm_head` (µs) | Full (µs) | **Full (tok/s)** | **vs Full INT8** |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **Full INT8 `lm_head` (49,152)** | **96.19** | 4,635.3 | 1,152.1 | 5,791.8 | **172.7** | **1.00×** |
| 2-Stage INT8 Hot-4K (0% hit) | 96.19 | 4,638.4 | 1,160.4 | 5,803.8 | 172.3 | 1.00× |
| 2-Stage INT8 Hot-4K (80% hit) | 25.65 | 4,621.0 | 321.2 | 4,947.2 | 202.1 | 1.17× |
| 2-Stage INT8 Hot-4K (85% hit) | 21.24 | 4,628.6 | 270.3 | 4,903.9 | 203.9 | 1.18× |
| 2-Stage INT8 Hot-4K (90% hit) | 16.83 | 4,620.7 | 205.2 | 4,830.9 | 207.0 | 1.20× |
| 2-Stage INT4 Hot-4K (0% hit) | 92.19 | 4,624.7 | 1,122.0 | 5,751.7 | 173.9 | 1.01× |
| 2-Stage INT4 Hot-4K (80% hit) | 21.65 | 4,617.4 | 282.9 | 4,905.3 | 203.9 | 1.18× |
| **2-Stage INT4 Hot-4K (85% hit)** | **17.24** | **4,618.6** | **232.9** | **4,856.4** | **205.9** | **1.19×** |
| **2-Stage INT4 Hot-4K (90% hit)** | **12.83** | **4,622.0** | **166.8** | **4,793.8** | **208.6** | **1.21×** |
| 2-Stage INT4 Hot-3072 (0% hit) | 93.19 | 4,629.7 | 1,129.5 | 5,764.3 | 173.5 | 1.00× |
| 2-Stage INT4 Hot-3072 (80% hit) | 21.05 | 4,615.6 | 270.9 | 4,891.5 | 204.4 | 1.18× |
| **2-Stage INT4 Hot-3072 (85% hit)** | **16.54** | **4,604.4** | **220.8** | **4,830.2** | **207.0** | **1.20×** |
| **2-Stage INT4 Hot-3072 (90% hit)** | **12.03** | **4,615.1** | **153.0** | **4,773.1** | **209.5** | **1.21×** |

#### Table C: 1.2B Full-Scale Optimal Stage Breakdown (`static14`, `2-Stage INT4 Hot-4K @85%`, `prefetch=none`)

| Stage | Latency (µs/tok) | % of Full | Throughput (tok/s) | Effective BW (GB/s) |
| :--- | ---: | ---: | ---: | ---: |
| Embedding Lookup | 0.7 | 0.0% | 1,364,579.1 | — |
| Mixers (23 GLA + 7 GQA) | 2,725.5 | 56.1% | 366.9 | 37.34 |
| Tier 0 Spine (L3 2-Trit, `7.50 MiB`) | 453.8 | 9.3% | 2,203.6 | 17.33 |
| Tier 1 Sparse FFN (3-Trit + Router) | 1,248.8 | 25.7% | 800.8 | 33.67 |
| Tier 2 PKM (INT8 RAM Gather) | 189.8 | 3.9% | 5,268.7 | 27.97 |
| **Core Total (excl. `lm_head`)** | **4,618.6** | **95.1%** | **216.5** | **32.29** |
| `lm_head` (`2-Stage INT4 Hot-4K @85%`) | **232.9** | **4.8%** | **4,294.3** | **77.64** |
| **Full End-to-End (`INT4 Hot-4K @85%`)** | **4,856.4** | **100.0%** | **205.9** | **34.43** |
| **Full End-to-End (`INT4 Hot-4K @90%`)** | **4,793.8** | **100.0%** | **208.6** | **33.91** |

#### 7.3 1.2B L3 Smart Cache Budget Summary (`255H 24.00 MiB` Shared L3) & Key Silicon Findings
- **L3 Budget (`State + Spine + INT4 Hot`):**
  - `L3 State` (23 GLA FP16 `5.75 MiB` + 7 GQA INT8 `7.00 MiB`) = **`12.75 MiB`**
  - `Tier 0 Shared Spine` (30L, `d_shared=256`, 2.0 bpw) = **`7.50 MiB`**
  - Core L3 Subtotal = **`20.25 MiB`**
  - `+ INT8 Hot-4K` (`8.02 MiB`, pre-M2) = `28.27 MiB` (`+4.27 MiB` over 24 MiB L3)
  - **`+ INT4 Hot-4K` (`4.02 MiB`, M2)** = **`24.27 MiB`** (`+0.27 MiB` borderline; cuts Hot `lm_head` footprint by 50% and latency `270.3 → 232.9 µs` @85%, `205.2 → 166.8 µs` @90%)
  - **`+ INT4 Hot-3072` (`3.01 MiB`, M2 option)** = **`23.26 MiB`** (**strictly `<= 24.00 MiB` L3**, reaching **`207.0 tok/s` @85% / `209.5 tok/s` @90%**)
- **Scale-Dependent Dispatch Insight (1.2B vs v0.2):** On 1.2B (`d=2048`), individual ops are 2.7×–7.1× larger than `v0.2` (`d=768`), so 14T (`6P+8E = 9.01` P-core-equivalents) amortizes synchronization overhead on `>= 128 KiB` ops (`static14 = 206.3 tok/s` > `dynamic@128KB = 203.1 tok/s` > `static6p = 194.3 tok/s`). In `static6p`, sleeping E-cores lift P-core turbo clocks (giving the fastest `Spine = 425.6 µs` and `PKM = 172.9 µs`), whereas in `dynamic`, keeping E-cores spinning on the 14-core turbo rail while idling them during `Spine`/`Router`/`Hot-4K` trades `-1.6%` vs `static14` on 1.2B while still outperforming `static6p` by `+4.5%`.
- **INT4 Hot `lm_head` Gain:** 2-Stage INT4 Hot-4K cuts `lm_head` latency by **4.95× (`1,152.1 → 232.9 µs` @85%)** to **6.91× (`→ 166.8 µs` @90%)** — and **7.53× (`→ 153.0 µs` @90%)** with `Hot-3072` — pushing full 1.2B end-to-end decoding from **`172.7 tok/s` → `205.9–209.5 tok/s`** (`+19%–21%`) with **zero miss penalty** (`0% hit = 173.9 tok/s`, faster than Full INT8!).

---

## 8. Milestone M3: Zero-Dependency C++20 BBPE Tokenizer, Prefill Loop, Sampler & `main_chat` CLI

- **Artifacts & Source Additions:**
  1. **Flat Binary `TVOC0001` Exporter & Parity Fixture (`scripts/export_tokenizer_bin.py`, `runtime/include/unicode_tables.hpp`):** Converts [runs/v03_prep/pruned_exaone4_48k/pruned_tokenizer.json](runs/v03_prep/pruned_exaone4_48k/pruned_tokenizer.json) (`1.98 MiB` JSON) into zero-dependency flat binary [runs/v03_prep/pruned_exaone4_48k/vocab.bin](runs/v03_prep/pruned_exaone4_48k/vocab.bin) (**`1,151,936 B` / `1,124.94 KiB` / `1.10 MiB`**, magic `TVOC0001`, `49,152` vocab entries, `48,534` BPE merge ranks, `256` byte-level fallback table, `362` added tokens, `bos_id=1`, `eos_id=361` `[|endofturn|]`, `alt_eos_id=2` `[EOS]`, `pad_id=0`, `unk_id=3`). Loads in **`~2.1–2.4 ms`** in C++20.
  2. **Zero-Dependency C++20 BBPE Tokenizer (`runtime/include/tokenizer.hpp`, `runtime/src/tokenizer.cpp`):** Implements `O(N)` byte-Trie `LeftmostLongest` matching over all `added_tokens` (including EXAONE-4.0 multi-space/tab tokens and special tags), exact GPT-2/EXAONE-4.0 ByteLevel regex pre-tokenization (`'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`) with embedded Unicode General Category `\p{L}`/`\p{N}`/`White_Space` range tables, open-addressing hash-table BPE merge execution (L1-resident scan for `<=256B` chunks + `O(L log L)` doubly-linked min-heap for `>256B` chunks), and RFC 3629 maximal-subpart `Utf8StreamDecoder` for unbroken multi-byte Hangul/Emoji streaming.
  3. **Prefill Loop, Sampler & Interactive CLI (`runtime/include/model.hpp`, `runtime/src/model.cpp`, `runtime/src/main_chat.cpp`, `runtime/CMakeLists.txt`):** Added `MiniCoreEngine::prefill()` (sequentially injects prompt tokens into GLA states and SlidingGQA ring buffers with `LMHeadMode::SKIP` on `[0..N-2]` and active `lm_mode` on token `N-1`) and `l3_state_bytes()`. Built `main_chat` defaulting to M2 optimal (`--dispatch static14 --lm-mode int4_hot_int8_cold --prefetch none`) with full CLI options (`--dispatch`, `--lm-mode`, `--hot-thresh`, `--temp`, `--top-p`, `--rep-penalty`, `--seed`, `--greedy`, `--max-tokens`, `--prompt`, `--interactive`), UTF-8 buffered live streaming, and per-turn `[prefill | decode | hot_lm_hit | l3_state]` telemetry.

### 8.1 Zero-Regression & 4-Domain Tokenizer Parity Verification

- **Python Unit Tests (`pytest -v tests`):** **36 / 36 PASSED** (`28.40s` — all 32 legacy M1/M2 tests + 4 new M3 tests in [tests/test_m3_tokenizer_and_chat.py](tests/test_m3_tokenizer_and_chat.py); Zero Regression).
- **Existing 3-Model `main_verify` Regression Gates:**
  - `v0.2` ([minicore_v0.2_full_pkm.trit](runs/track_a/minicore_v0.2_full_pkm.trit)): **PASS** (`argmax = 8/8`).
  - `v0.3` Mini ([tritline_v03_mini.trit](runs/v03_12b/tritline_v03_mini.trit)): **PASS** (`argmax = 8/8`, `INT4_HOT_INT8_COLD 0.00e+00`).
  - `v0.3` 1.2B ([tritline_v03_exaone12b.trit](runs/v03_12b/tritline_v03_exaone12b.trit)): **PASS** (SCALAR `5.126e-06`, AVX2 `static14`/`dynamic` `4.053e-06`, `argmax = 4/4`, `INT4_HOT_INT8_COLD 0.00e+00`).
- **New `main_verify --tokenizer` 4-Domain Parity Gate** ([tokenizer_parity_fixture.bin](runs/v03_prep/pruned_exaone4_48k/tokenizer_parity_fixture.bin)):

| Domain | Tokens (C++ / Python) | Token ID Match | Decode Match | Skip-Special & UTF-8 Stream |
| :--- | :---: | :---: | :---: | :---: |
| `korean_tech_chat` | `273 / 273` | **100.00% EXACT** | **100.00% EXACT** | **PASS** |
| `english_gre_reading` | `210 / 210` | **100.00% EXACT** | **100.00% EXACT** | **PASS** |
| `c_verilog_rtl` | `485 / 485` | **100.00% EXACT** | **100.00% EXACT** | **PASS** |
| `edge_unicode_math` | `219 / 219` | **100.00% EXACT** | **100.00% EXACT** | **PASS** |
| **Total (4 Domains)** | **`1,187 / 1,187`** | **100.00% EXACT** | **100.00% EXACT** | **4 / 4 PASS** |

*(Additional adversarial test suite in `tests/test_m3_tokenizer_and_chat.py` — empty string, 400-char ASCII & 300-char Hangul `>256B` heap-BPE runs, 35-space/12-tab bounds, contractions, ZWJ emoji — also passed 6/6 with 100.00% exact token ID parity.)*

### 8.2 End-to-End Generation Parity (`v0.3` Mini) & 1.2B Full-Scale Live `main_chat` Telemetry

- **`v0.3` Mini 16-Token `--greedy` Parity (`tritline_v03_mini.trit`, 23-tok prompt → 16 gen = 39 pos > `W=32` wrap-around):**
  - Python `CPUNativeLM.generate()` IDs: `[138, 236, 301, 460, 282, 197, 123, 331, 181, 287, 460, 91, 460, 123, 95, 224]`
  - C++ `main_chat` (`--lm-mode fp32`): **16 / 16 (100% EXACT)**
  - C++ `main_chat` (default `--lm-mode int4_hot_int8_cold`): **16 / 16 (100% EXACT)**
- **1.2B Full-Scale `main_chat` Live Execution (`tritline_v03_exaone12b.trit` + `vocab.bin`, Korean+English mixed 128-tok prompt Prefill + 32-tok Decode, strict UTF-8 verified, zero crashes):**
  - **Default M2 (`static14` + `INT4_HOT_INT8_COLD`, `thresh=0.85`, `--greedy`, unthrottled PL2):**
    `[prefill: 224.1 tok/s (128 tok) | decode: 158.8 tok/s (32 tok) | hot_lm_hit: 0.0% | l3_state: 12.75 MiB]`
    *(Untrained 1.2B shell produces flat logits `< 0.85`, exercising 100% Cold INT8 fallback across 49,152 rows with 129..160 GQA KV context; post-load thermally-warm PL1 steady run measured `prefill: 169.8 tok/s | decode: 119.2 tok/s` with identical deterministic IDs.)*
  - **Hot-4K Early-Exit Path Check (`--hot-thresh 0.0`, `--greedy`, PL2):**
    `[prefill: 217.4 tok/s (128 tok) | decode: 213.4 tok/s (32 tok) | hot_lm_hit: 100.0% | l3_state: 12.75 MiB]`
  - **Nucleus Sampling + Rep-Penalty Check (`--temp 0.8 --top-p 0.9 --rep-penalty 1.2 --seed 42`):**
    Strict UTF-8 streaming verified cleanly across mixed English/Korean output tokens.

---

## 9. Milestone M4: Hot-4K Vocab Frequency Recalibration & RTX 3090 Offline Teacher / GRE PKM-KB Pipeline

- **Artifacts & Scripts Added:**
  1. **Hot-4K / Hot-3072 Frequency Recalibrator (`scripts/recalibrate_hot_vocab.py`):** Preserves the **exact 49,152-token lossless vocabulary set** and **exact 48,534 BPE merge rules** of `pruned_exaone4_48k`, permuting only token IDs using a balanced Korean / English+GRE / C·Verilog corpus (`71,867` calibration tokens, strictly zero overlap with evaluation passages; supports fast online HF streaming with millisecond offline fallback) plus a clean class-balanced Zipf prior. Evicting `~730` wasted Hot-4K slots (`dead_added` `[unused*]`/`[extra_id_*]`/`PI:*` `365 -> 8`, invalid multi-byte `partial_utf8_multi` intermediates `267 -> 10`, raw non-ASCII bytes `128 -> 10`) expands Korean Hangul occupancy in Hot-4K from **`1,180 -> 1,780` (+600)** and in Hot-3072 from **`837 -> 1,374` (+537)** while keeping 16 active control/chat/thinking/tool tokens pinned at `[0..15]`.
     - New artifacts in [runs/v03_prep/pruned_exaone4_48k_recal/](runs/v03_prep/pruned_exaone4_48k_recal/): `pruned_tokenizer.json`, drop-in 102K-composed `vocab_map.json`, `vocab.bin` (`1,151,936 B` / `1.10 MiB`, `bos=1, eos=4, eot=4, alt_eos=2, pad=0, unk=3`), and `tokenizer_parity_fixture.bin`.
     - Comparison report: [runs/v03_prep/hot_recalibration_report.json](runs/v03_prep/hot_recalibration_report.json).
  2. **RTX 3090 Offline Teacher Extractor (`scripts/generate_teacher_data.py`):** Zero-extra-dependency async/batched OpenAI-compatible (`/v1/chat/completions`) extractor for `llama-server` / `vllm` supporting `--track ko_exaone45` (`EXAONE 4.5 33B`, daily chat + tech explain + summarization + `<think>` reasoning), `--track en_gre_qwen3` (`Qwen3 32B`, structured JSON Transfer/GRE questions + bilingual explanations + vocab/synonym/nuance pairs), and `--track code_future` (C/SystemVerilog extension stub), with crash-safe JSONL `sample_id` resume, retries/timeouts, live `tok/s` telemetry, and offline `--mock` (+ `--mock-bad-ratio`) mode.
  3. **Deterministic GRE Verifier & Tier 2 PKM Fact-KB Converter (`scripts/verify_gre_dataset.py`):** Validates JSON schema, 4–5 deduplicated choices, single unambiguous in-range answer key (`answer_index` ↔ `answer_letter` consistency), Korean/English explanation length & anti-degeneracy quality, and scalable `O(N)` inverted-shingle near-duplicate filtering (`>= 0.75`). Emits `verified_gre_sft.jsonl`, `rejected_gre.jsonl`, `verification_report.json`, and `prepare_fact_kb.py` / `eval_fact_kb.py`-compatible `verified_gre_pkm_kb.jsonl` (plus optional `train.bin`/`val.bin`/`queries.jsonl`/`facts.json`/`meta.json` memmaps).

### 9.1 Hot-4K & Hot-3072 Recalibration Before vs After Comparison (100% Exact Vocab Set & 100% Lossless)

| Domain | Tokens | Lossless | Hot-4K Before → After (Delta) | Hot-3072 Before → After (Delta) |
| :--- | ---: | :---: | :---: | :---: |
| `korean_tech_chat` | 196 | **100%** | `70.92%` → **`87.24%`** (**`+16.32 pp`**) | `68.88%` → **`82.65%`** (**`+13.77 pp`**) |
| `english_gre_reading` | 141 | **100%** | `49.65%` → **`58.16%`** (**`+8.51 pp`**) | `46.10%` → **`54.61%`** (**`+8.51 pp`**) |
| `c_verilog_rtl` | 411 | **100%** | `80.29%` → **`91.73%`** (**`+11.44 pp`**) | `78.10%` → **`86.86%`** (**`+8.76 pp`**) |
| `edge_unicode_math` *(rare byte fallback)* | 80 | **100%** | `95.00%` → `63.75%` (`-31.25 pp`) | `95.00%` → `62.50%` (`-32.50 pp`) |
| **Core 3-Domain Total** | **748** | **100%** | `72.06%` → **`84.22%`** (**`+12.16 pp`**) | `69.65%` → **`79.68%`** (**`+10.03 pp`**) |
| *Held-Out Unseen Korean* | 135 | **100%** | `51.11%` → **`78.52%`** (**`+27.41 pp`**) | `48.15%` → **`77.04%`** (**`+28.89 pp`**) |
| *Held-Out Unseen GRE* | 89 | **100%** | `49.44%` → **`56.18%`** (**`+6.74 pp`**) | `47.19%` → **`50.56%`** (**`+3.37 pp`**) |
| *Held-Out Unseen C/Verilog* | 250 | **100%** | `82.00%` → **`90.80%`** (**`+8.80 pp`**) | `79.20%` → **`82.80%`** (**`+3.60 pp`**) |

### 9.2 End-to-End `--mock` Pipeline Verification (`runs/v03_m4_mock/`)

- **Mock Extraction (`generate_teacher_data.py --mock`):**
  - `ko_exaone45`: `24` samples (`12` fresh + `12` resumed via JSONL ID resume, `0` failed).
  - `en_gre_qwen3` (`--mock-bad-ratio 0.30`): `32` raw samples generated (`11` injected defects across all 7 defect classes).
  - `code_future`: `4` extensible stub samples generated cleanly.
- **Deterministic GRE Verification (`verify_gre_dataset.py`):**
  - **Passed:** `20 / 32` (`62.5%` → `verified_gre_sft.jsonl`), **Blocked:** `12 / 32` (`invalid_json: 2`, `duplicate_choices: 2`, `invalid_choice_count: 2`, `answer_index_out_of_range: 2`, `answer_key_mismatch: 1`, `short_or_missing_explanation_ko/en: 1`, `near_duplicate: 2` incl. 1 real `0.8364` Jaccard near-dup).
  - **Tier 2 PKM Fact-KB (`verified_gre_pkm_kb.jsonl`):** `152` deduplicated EAV queries across `38` unique vocabulary entities (`korean_gloss: 38`, `synonyms: 38`, `antonyms: 38`, `nuance: 38`), `prepare_fact_kb.py`/`eval_fact_kb.py` schema-verified (`gre_fact_kb/train.bin`: `18,830` tok, `val.bin`: `2,093` tok, `vocab_size=49,152`).
- **Recalibrated 48K Tokenization Telemetry (`pruned_exaone4_48k_recal`):**
  - `ko_exaone45` (`24` rec): `8,426` tokens (`351.1/rec`), 100% lossless, **Hot-4K `82.87%` (`+15.5 pp` vs `67.3%` pre-recal) / Hot-3072 `79.85%`**
  - `verified_gre_sft` (`20` rec): `9,453` tokens (`472.7/rec`), 100% lossless, **Hot-4K `72.35%` (`+9.9 pp` vs `62.4%` pre-recal) / Hot-3072 `68.78%`**
  - `verified_gre_pkm_kb` (`152` rec): `20,315` template tokens (`133.7/rec`), 100% lossless, **Hot-4K `69.09%` / Hot-3072 `65.03%`**
  - `code_future_stub` (`4` rec): `990` tokens (`247.5/rec`), 100% lossless, **Hot-4K `83.64%` (`+8.7 pp` vs `75.0%` pre-recal) / Hot-3072 `77.37%`**

### 9.3 Zero-Regression Full Verification Gates (`pytest` + 5-Target C++20 `main_verify`)

- **Python Unit Tests (`pytest -v tests`):** **41 / 41 PASSED** (all 36 legacy M1–M3 tests + 5 new M4 tests in [tests/test_m4_pipeline.py](tests/test_m4_pipeline.py); Zero Regression).
- **C++20 `runtime/build/main_verify` (All 5 Targets PASS):**
  - `v0.2` regression (`minicore_v0.2_full_pkm.trit`): **PASS** (`argmax = 8/8`, AVX2 `2.744e-04`).
  - `v0.3` Mini (`tritline_v03_mini.trit`): **PASS** (`argmax = 8/8`, `INT4_HOT_INT8_COLD 0.00e+00`).
  - `v0.3` 1.2B (`tritline_v03_exaone12b.trit`): **PASS** (`argmax = 4/4`, AVX2 `4.053e-06`, `INT4_HOT_INT8_COLD 0.00e+00`).
  - Original `pruned_exaone4_48k/vocab.bin`: **PASS** (`4/4 domains`, `1,187/1,187` = **100.00% exact**).
  - Recalibrated `pruned_exaone4_48k_recal/vocab.bin`: **PASS** (`4/4 domains`, `1,187/1,187` = **100.00% exact**).

---

## 10. Branch `track/qwen3-a100`: 100% Apache 2.0 Single-Line (`Qwen3-1.7B` B3 + `Qwen4-35B-A3B` Fast Distillation)

- **Scope & Disk Protection (255H CPU-Only Prep):** Downloaded only `Qwen/Qwen3-1.7B` metadata/tokenizer JSONs into `data/tokenizers/Qwen__Qwen3-1.7B/` (zero `.safetensors`/`.gguf` weights and zero 60M corpus written on 255H).
- **Verified Real `Qwen/Qwen3-1.7B` `config.json`:**
  - `num_hidden_layers=28`, `hidden_size=2048`, `intermediate_size=6144`, `num_attention_heads=16`, `num_key_value_heads=8`, `head_dim=128`, `vocab_size=151936`, `rope_theta=1000000`, `rope_scaling=null`, `tie_word_embeddings=true`, `rms_norm_eps=1e-06`, `bos_token_id=151643`, `eos_token_id=151645`.

### 10.1 `tritline_v03_qwen3_17b.yaml` Hardware Budget (Exact 0-Param Meta Match: `1,901,574,917` Params)

| Component / Memory Tier | Configuration | Footprint / Per-Token Read | 255H Constraint |
| :--- | :--- | :---: | :---: |
| **Total / Active Core Params** | 24 GLA (`32H×64`) + 4 SlidingGQA (`[6, 13, 20, 27]`, `16Q/8KV×128, W=1024`) + untied 48K `lm_head` + Layer-14 PKM | `1,901.57 M` / `589.54 M` | Exact `0`-param diff vs `meta` |
| **FFN (Exact 6144 Split)** | Tier 0 Spine `d_shared=128` (2.0 bpw) + Tier 1 `47 × 128 = 6016`, `top_k=8`, `bias` LB | `6,144` exact (zero neuron duplication) | Dynamic `n_blocks=47` |
| **Tier 0: L3 Resident State** | 24 GLA FP16 (`6.000 MiB`) + 4 GQA INT8 (`8.000 MiB`) | `14.000 MiB` (`+0.125 MiB` KV scales) | — |
| **Tier 0: L3 Shared Spine** | `d_shared=128`, 2-Trit/Nibble (`2.0 bpw`), 28 layers | `3.500 MiB` | — |
| **Tier 0: L3 Total (24 MiB Cache)** | State + Spine (`17.625 MiB` w/ scales) | **`17.500 MiB`** (`21.641 MiB` incl. INT4 Hot-4K + scales) | **`<= 22.0 MiB` PASS** |
| **Tier 1: Active Core DRAM/tok** | 5-trit ternary (`108.800 MiB`) + routers (`2.570 MiB`) + aux FP16 (`3.326 MiB`) + scales | **`114.698 MiB/tok`** | Linear streaming |
| **Tier 2: RAM-Resident PKM** | Layer 14 (`512² = 262,144` slots, `d=2048`, INT8 sym, `zero_values` init) | `512.000 MiB` RAM / **`64.00 KiB/tok`** | `0.0625 MiB/tok` random read |
| **Untied 2-Stage `lm_head` (48K)** | Full INT8 `96.19 MiB` \| Hot-4K INT4 `4.02 MiB` \| Expected INT8 `@85%` `21.24 MiB` (INT4 Hot `@85%` `17.24 MiB`) | **`17.24–21.24 MiB/tok`** | Untied `.clone()` preserves `tok_emb` |

### 10.2 48K Lossless Qwen3 Tokenizer & Hot-4K Recalibration (`runs/qwen3_b3/pruned_qwen3_48k/`)

- **Artifacts Tracked in Git (4.2 MB total):** `vocab_map.json`, `pruned_tokenizer.json`, `vocab.bin` (`1.07 MiB`, `TVOC0001` with `VOCAB_FLAG_QWEN2_REGEX`), `tokenizer_parity_fixture.bin`, `hot_recalibration_report.json`.
- **Pruning & Fix Highlights:**
  - Compressed `151,669 -> 49,152` (-67.6% vocab/lm_head; merges `151,387 -> 48,870`) with `--prioritize-hangul` preserving Qwen3's Korean Hangul vocabulary (`korean_tech_chat`: `237 -> 238` tokens, `0.738 -> 0.741 tok/c`) and registering all 26 `added_tokens` inside `model.vocab` so Rust `tokenizers` honors exact Hot-4K IDs (`<|endoftext|>=0, <|im_start|>=1, <|im_end|>=2, <think>=3, </think>=4`).
  - Verified **100% lossless round-trip** across Korean, English, Verilog, C, Python, Qwen3 specials, and `<thought>...</thought>`.
  - Added exact Qwen2/Qwen3 regex pre-tokenization (`VOCAB_FLAG_QWEN2_REGEX = 1 << 2`) in `scripts/export_tokenizer_bin.py` and `runtime/src/tokenizer.cpp`: C++ `main_verify --tokenizer` achieved **1,182 / 1,182 tokens (100.00% exact match)** in `3.42 ms` load time.

| Domain | Tokens | Lossless | Hot-4K Before → After (Delta) | Hot-3072 Before → After (Delta) |
| :--- | ---: | :---: | :---: | :---: |
| `korean_tech_chat` | 238 | **100%** | `39.50%` → **`95.00%`** (**`+55.46 pp`**) | `37.80%` → **`92.00%`** (**`+54.20 pp`**) |
| `english_gre_reading` | 156 | **100%** | `55.10%` → **`57.70%`** (`+2.56 pp`) | `51.30%` → **`56.40%`** (`+5.13 pp`) |
| `c_verilog_rtl` | 333 | **100%** | `79.90%` → **`87.70%`** (`+7.81 pp`) | `78.70%` → **`83.80%`** (`+5.10 pp`) |
| **Core 3-Domain Total** | **727** | **100%** | `61.40%` → **`83.60%`** (**`+22.28 pp`**) | `59.40%` → **`80.60%`** (**`+21.19 pp`**) |
| *Held-Out Unseen Korean* | 208 | **100%** | `15.90%` → **`99.50%`** (**`+83.65 pp`**) | `15.90%` → **`96.60%`** (**`+80.76 pp`**) |

### 10.3 Surgical Traps Resolved & A100 Pipeline Additions

1. **3 Qwen3 Surgical Traps (`src/minicore/` + `runtime/`):**
   - **Mixed `head_dim` (`gla_head_dim=64 != gqa_head_dim=128`):** Independent `gla_n_heads`/`gla_head_dim` vs `gqa_n_heads`/`gqa_head_dim` across `config.py`, `mixers.py`, `export.py` (`ARCH_FLAG_MIXED_HEAD_DIM` inside existing 128B `TritHeader`), `surgery.py` (`load_and_convert_qwen3()` + `ShardedSafeTensorsReader` + channel-aligned KV expansion + `[128 -> 64]` mean-folded QK-Norm), and C++ `runtime/` (`trit_format.hpp`, `model.hpp/cpp`, `main_verify.cpp`, `main_bench.cpp`).
   - **Dynamic `n_blocks=47`:** Verified zero hardcoded `64`-block limits across PyTorch and C++ (pre-allocated `router_cands_` sized dynamically to `cfg_.n_blocks`).
   - **Tied → Untied `lm_head`:** `load_and_convert_qwen3()` clones `tok_emb.weight` into an independent `lm_head.weight` parameter (`data_ptr` verified distinct) protecting input embeddings from INT4 Hot-4K quantization.
2. **Fast Text-Only Teacher Extractor (`scripts/extract_qwen4_fast.py`):** 487 unique seeds (`code_debug: 108`, `code_gen: 105`, `arch_decision: 141`, `collab_multiturn: 133`, default `--target 2200`, `--concurrency 8..16`), no execution verifier, 4 text guards (reasoning→`<thought>` unification, CJK/JP/VI blocker outside fenced code, `arch_decision` hedging blocker, length cap + immediate per-record `flush()` + `--out` auto-resume + `--mock`).
3. **A100 Base Corpus & Training Upgrades (`scripts/prepare_base_corpus.py`, `scripts/train_surgery.py`):**
   - Streaming `uint16` memmap builder (`--dry-run-small --num-tokens 50000 --synthetic` passed at `38.3%` code / `61.7%` KO+EN text, **`Peak RSS = 69.8 MiB <= 2.5 GiB`**).
   - `train_surgery.py --base-arch qwen3`: Stage A online BF16 teacher KL+MSE (`--no-grad-ckpt`), Stage B `bitlinear_alpha` annealing + `--compile mixers_only` + FP32 1D/Norm hygiene + `--resume`, Stage C `extract_qwen4_fast.py` JSONL assistant-only masking (`--seq-len 2560`) + `--export-trit` / `--auto-export-trit`.

### 10.4 Full Zero-Regression Verification Summary

- **Python Unit & Integration Suite (`pytest -v tests`):** **48 / 48 PASSED** (all 41 legacy `v0.1`/`v0.2`/`v0.3-EXAONE`/`M1-M4` tests + 7 new tests in [tests/test_qwen3_b3.py](tests/test_qwen3_b3.py) including synthetic Mini Qwen3 B3 `gla_hd=32 != gqa_hd=64`, `n_blocks=7`, `pre_ln+qk_norm`, untied `lm_head` -> Stage A -> Stage B -> `.trit` v3 -> C++ `main_verify` `< 1e-3`, `argmax=8/8`).
- **C++20 `runtime/build/main_verify` (All 7 Targets PASS):**
  - `v0.2` (`minicore_v0.2_full_pkm.trit`), `v0.3` Mini (`tritline_v03_mini.trit`), `v0.3` 1.2B (`tritline_v03_exaone12b.trit`), Mini Qwen3 B3 (`GLA=8x32 GQA=4x64 E=7x64`), `pruned_exaone4_48k/vocab.bin`, `pruned_exaone4_48k_recal/vocab.bin`, and `pruned_qwen3_48k/vocab.bin` (`1,182/1,182 = 100.00%`).

---

## 11. End-to-End Distillation, Surgery QAT & C++20 Verification (`v1_60m`, `track/qwen3-a100`)

- **Compute Environment:** Elice Cloud Spot VM — started on **H100 80GB SXM (`sm_90`, 235 GiB RAM, 24 vCore)** for Step 0, Step 2, and Step 1 samples `1..1,388`; switched mid-run by user to **NVIDIA A100X 80GB (`sm_80`, 188 GiB RAM, 16 vCore, 290 GiB disk)** for Step 1 samples `1,389..2,196` and all of Step 3 & Step 4.
- **Software Stack:** `.venv-cuda` (`Python 3.12.3`, `torch 2.11.0+cu128` BF16/TF32 verified, `transformers 5.27.1`, `datasets 5.2.0`, `pytest 9.2.0`), C++20 runtime (`g++ 13.3.0 -O3 -mavx2 -mfma`), dual-arch `tools/llama.cpp` (`-DCMAKE_CUDA_ARCHITECTURES="80;90"`, FlashAttention `q8_0-q8_0`).
- **Zero-Regression & Optimization Highlights:** Added exact `O(S*C)` chunkwise GLA (`C=64`), CUDA BF16 SDPA GQA, `F.embedding_bag` PKM (eliminating `8–12 GiB` gather OOM), deferred post-backward `router_bias` hook & checkpoint-safe PKM placement, zero-recompile `BitLinear._alpha_buf`, exact token-level Stage A KL (`reshape(-1, V)`), rolling checkpoints, Spot `SIGTERM` save, and held-out SFT `val_ce` tracking. Full regression suite: **`pytest -q tests` = 48 / 48 PASSED**.

### 11.1 Step 1 (`Qwen4-35B-A3B` SFT Extraction) & Step 2 (`60M` Base Corpus) Telemetry

| Pipeline Stage | Configuration / Source | Measured Output & Quality Telemetry |
| :--- | :--- | :--- |
| **Step 1: Teacher SFT** (`data/qwen4_fast_sft/sft_qwen4_fast.jsonl`, `12.48 MiB`) | `unsloth/Qwen4-35B-A3B-GGUF` `Q8_0` (`56 GiB`, no `mmproj`), `llama-server -ngl 99 --flash-attn on -ctk q8_0 -ctv q8_0 -np 16 -c 49152 --kv-unified --reasoning-budget 240` (`37.5 GiB` VRAM, `20.3 GiB` `per_layer_token_embd` in RAM) | **Throughput:** `~760–900 tok/s` (H100), `~350–362 tok/s` (A100X); 10-sample smoke verified first (`0` errors). **Yield:** `2,196 / 2,200` unique valid (`99.82%`, `dups=0`: `code_debug 600`, `code_gen 397`, `arch_decision 600`, `collab_multiturn 599`). **Guards:** `empty=0`, `bad_cjk=0`, `bad_hedge=0`, `bad_fmt=0`. **48K Tokens:** `3,837,316` total (`avg=1,747.4`, `p50=1,600`, `p90=2,616`, `p95=2,949`, `p99=3,709`, `max=6,073`). **`>2560`: `233/2,196` (`10.61% >= 5%` → upgraded Stage C to `--seq-len 3072`)**; **`>3072`: `80/2,196` (`3.64%`)**; **Hot-4K hit: `83.20%`**. Server shut down → VRAM `0 MiB`. |
| **Step 2: Base Corpus** (`data/base_corpus_qwen3_60m/`, `114.44 MiB`) | `prepare_base_corpus.py`, `pruned_qwen3_48k/pruned_tokenizer.json`, `uint16` memmap (`max_id=49,150 < 49,152`) | **Exact `60,000,000` tokens** (`train: 58,728,965`, `val: 1,271,035`, `val_ratio: 2.118%`) in `162.6s` (`369,112 tok/s`, Peak RSS `2.235 GiB`). **Mix:** Code `37.99%` (`Magicoder-OSS-Instruct-75K`), KO `31.01%` (`wikipedia.ko`), EN `31.00%` (`fineweb-edu`). **Hot-4K hit: `72.23%`** (`val: 72.55%`, Hot-3072 `67.45%`). |

### 11.2 Step 3: 20-Step Probe & `v1_60m` Stage A / B / C Training Telemetry (A100X 80GB, BF16+TF32)

- **20-Step Throughput Probe (`seq_len=2048`):** `--no-grad-ckpt` OOM'd (`mbs=2..32`, 1.9B FP32+AdamW `30.4 GiB` + 28L activations > `79.3 GiB`). Optimal safe batch with `--grad-checkpoint`: Stage B **`mbs=16, --compile mixers_only`** (`63.99 GiB` probe / `69.30 GiB` full run, `4,566 → 5,464 tok/s`); Stage A **`mbs=8, --compile mixers_only`** (`64.54 GiB` peak).

| Stage (`v1_60m`) | Tokens / Steps / Config | Loss Convergence (Start → End) | Held-Out Validation | Speed / VRAM / Wall Time | Safety & Audit |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Stage A (`a_align`)** | `15.07M` tok (`460` steps, `mbs=8×ga=2, S=2048`), online BF16 `Qwen3-1.7B` KL+MSE | `loss: 635.59 → 130.23` (`-79.5%`), `ce: 15.16 → 4.06`, `kl: 13.91 → 2.43` (`-82.6%`), `mse: 625.61 → 128.20` | — | `4,256 tok/s` / `64.54 GiB` / `1h 06m` | `NaN=0`, `starved: 776 → 73`, `pkm_cov=42.8%` |
| **Stage B (`b_qat`)** | `60.03M` tok (`916` steps, `mbs=16×ga=2, S=2048`), `alpha 0→1` (`anneal_frac=0.70`, `lr 2e-4→2e-5`) | `ce: 4.16 → 2.73` (`2.44–2.73` final window at `alpha=1.000`, `~18M` tok at full `alpha=1.0`) | Base `val.bin` (`524K` tok, `alpha=1.0`): **`val_ce = 2.6971` (`val_ppl = 14.84`)** | `5,014 → 5,464 tok/s` (`alpha=1.0`) / `69.30 GiB` / `~3h 40m` total | **1D/Norm/Gate/Bias FP32 audit: `191/191 PASS`, `non_fp32=0`, `NaN=0`**, `starved → 5..9`, saved `stage_b_final.pt` (`22 GiB`) |
| **Stage C (`sft`)** | `2,086` train + `110` val (`391` steps = `3.00 ep`, `mbs=8×ga=2, S=3072`), `alpha=1.0`, `lr 5e-5→5e-6` | `train_ce: 4.44 → 2.21–2.32` (`3,288,733` assistant loss tokens, `avg 1,497.6/ex`) | **Ep 1:** `2.9788` (`19.67`) → **Ep 2:** `2.6987` (`14.86`) → **Ep 3:** **`2.6218` (`13.76`)** | `4,830 → 5,048 tok/s` / `59.57 GiB` / `1h 15m` | `NaN=0`, `starved → 1..2`, exported `tritline_v03_qwen3_17b.trit` (`1,625.91 MiB` / `1.59 GiB`, `475` tensors) |

### 11.3 Step 4: `v1_60m` C++20 `main_verify` Parity & Live 3-Prompt `main_chat` Outputs

- **`main_verify` Numerical Parity (`runs/h100_qwen3_b3/tritline_v03_qwen3_17b.trit` + `golden_qwen3_17b_v1.bin` + `vocab.bin`):**
  - **Tokenizer Parity:** `4/4` domains, **`1,182 / 1,182` tokens (`100.00%` exact)**, `2.44 ms` load.
  - **Standalone AVX2 vs Scalar Kernels (20/20):** `0.000000e+00` max FP32 diff (`max_int32_diff = 0`).
  - **End-to-End 4-Token Parity (`seed=99`):** SCALAR `max_hidden_diff = 2.441e-04`, **`max_logit_diff = 1.335e-05` (`< 1e-3`)**, **`argmax = 4/4`**; AVX2 `static14` & `dynamic` **`max_logit_diff = 1.335e-05`**, **`argmax = 4/4`**; TwoStage `INT4_HOT_INT8_COLD` `early_diff = 2.86e-06`, `full_diff = 3.81e-06`, `cold_vs_i8 = 0.00e+00`, `live_match = 4/4` — **ALL VERIFICATION GATES PASSED**.
  - *(Diagnostic note: on initial `seed=1234` token `3917`, Layer 8 `norm2(x)/scale` landed at exact `k + 0.500000` [`min_half2 = 0.00e+00`], where 1-ULP FP32/FP64 RMSNorm difference flipped one discrete INT8 bin across Layer 9's `3.37e-4` router margin; even then SCALAR vs AVX2 stayed `0.00e+00` identical and `argmax` matched `4/4`.)*
- **Live `runtime/build/main_chat` Mandatory 3 Prompts (`--tokenizer runs/qwen3_b3/pruned_qwen3_48k/vocab.bin --temp 0.6 --top-p 0.9 --rep-penalty 1.1 --seed 42 --max-tokens 256`, 16-vCore cloud CPU; full 10Q log in `runs/h100_qwen3_b3/v1_60m/eval_10q.txt`):**
  - **Q1 (Verilog Blocking Assignment):** `prefill: 139.0 tok/s (104 tok) | decode: 134.7 tok/s (256 tok) | hot_lm_hit: 77.3% | l3_state: 14.00 MiB`
    ```text
    <thought>
    The user asks about caching with b = b = b. Must be b. Need to answer in pure Korean, no Hanja/Chinese/Japanese characters. Keep under 750 tokens.

    Key points:
    - b = b; c = a;
    - c = c; c = c; c = c; ... [repetition collapse to 256 tok]
    ```
  - **Q2 (24 MiB L3 Arch Decision):** `prefill: 157.9 tok/s (148 tok) | decode: 115.1 tok/s (256 tok) | hot_lm_hit: 43.4% | l3_state: 14.00 MiB`
    ```text
    <thought>
    The user asks about architecture decision: 1.7B model vs 1.7B L3 cache (per-channel bandwidth), with 1.7B model, or 24 MiB L3? Need to check hidden assumptions, give one clear decision, no both-sidesism, and end with "전환 조건".

    Key technical points:
    1. 1.7B model = 24 MiB — actually 24 MiB (e.g. 1.7B params + 24 MiB, or 24 MiB). So 1.7B model → 24 MiB ≈ 24 MiB. 24 MiB ≈ 24 MiB = 1.7B params ≈ 2.1GB. So 24 MiB = 4.1GB. So 24 MiB = 1.7B params ≈ 1.7B = 1.7B. So 24 MiB = 1.7B params ≈ 1.7B = 0.01. So
    ```
  - **Q3 (Peer Chat):** `prefill: 160.3 tok/s (102 tok) | decode: 117.9 tok/s (256 tok) | hot_lm_hit: 18.4% | l3_state: 14.00 MiB`
    ```text
    <thought>
    The user asks about a “cheap-like forgetting”: "새벽부터 학습 돌리느라 피감한 시간" — meaning the teacher is not a training logit or a teacher's internal state; they're not a separate teacher. I need to give practical guidance on how to handle the lost student. Keep under 750 tokens.

    Key points:
    - Teacher is the only way to save the loss (loss-free, forgetless). If you need to keep it in one session, teacher's internal state is not the same number of iterations.
    - If you have the student that time to warmup (e.g. on a local teacher), then you get the loss back to the teacher's internal state.
    - If you want to re-fine the loss (e.g. throughput) and you need to re-fine the loss into one session, then teacher is the teacher (teacher).
    - If you have the teacher that you need to regenerate, you get the loss back to the teacher. If you need to re-fine, then you get the loss back to the teacher.

    Also mention: if you want teacher to regenerate, you get the loss back to
    ```
  - **Diagnosis of `v1_60m` Generation Quality:** C++20 runtime speed (`115–139 tok/s` decode on cloud vCPUs, up to `80.5%` Hot-4K hit, `14.00 MiB` L3 state), ChatML/`<thought>` format, and CJK guard (`0` foreign chars) all function cleanly, **but `v1_60m` exhibits repetition collapse in 5/10 prompts (Q1, Q2, Q4, Q6, Q8) and semantic drift in `<thought>`** because Stage B spent `70%` of its 60M tokens annealing (`alpha: 0 → 1`), leaving only `~18M` tokens at full 1.58-bit `alpha=1.0` before SFT. This directly motivates **`v2_100m`** (`+40M` cooldown QAT strictly at `alpha=1.0`, low LR `5e-5 → 5e-6`, tripling full-ternary token exposure from `~18M → ~58M`).

### 11.4 255H Laptop Retrieval File-Size Summary (`v1_60m`)

| Target Artifact (for 255H Local Inference / Backup) | Path | Size | Required on 255H? |
| :--- | :--- | ---: | :---: |
| **Final `.trit` Runtime Bundle (`v1_60m`)** | `runs/h100_qwen3_b3/v1_60m/tritline_v03_qwen3_17b.trit` | **`1.59 GiB`** (`1,625.91 MiB`) | **YES (Primary)** |
| **48K C++20 Tokenizer Binary (`TVOC0001`)** | `runs/qwen3_b3/pruned_qwen3_48k/vocab.bin` | **`1.07 MiB`** (dir `4.2 MiB`) | **YES (Tracked in Git)** |
| **SFT Distilled Dataset (`2,196` records)** | `data/qwen4_fast_sft/sft_qwen4_fast.jsonl` | **`12.48 MiB`** | Optional (Valuable Data) |
| **10Q Eval Log + Checksums + Telemetry** | `runs/h100_qwen3_b3/v1_60m/{eval_10q.txt,SHA256SUMS,REVISIONS.md}` | **`< 100 KiB`** | Optional (Audit) |
| **Training Checkpoints (`stage_b_final.pt`, `stage_c_final.pt`)** | `runs/h100_qwen3_b3/v1_60m/*.pt` | **`22 GiB` each** | Only if resuming GPU training |
| **Base 60M Corpus / Teacher GGUF** | `data/base_corpus_qwen3_60m/` (`115 MiB`) / `data/teachers/` (`56 GiB`) | `115 MiB` / `56 GiB` | NO (Cloud-only) |

