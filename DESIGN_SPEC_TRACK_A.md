# Track A Specification: `TritLine` C++ AVX2 LUT Inference Engine (`v0.2` Target)

## 1. Objective
Build a zero-dependency C++20 inference runtime (`runtime/`) that loads exported `MiniCore-v0.2` checkpoints (3-Tier Hierarchy: GLA/GQA Mixers + Tier 0 L3 Spine + Tier 1 Sparse Micro-Blocks + Tier 2 INT8 PKM) and executes single-token autoregressive decoding on x86 CPUs using **multiplication-free AVX2 LUT microkernels** and **hardware-adaptive core scheduling**.

> **Design Principle:** Hardware-agnostic `.trit` disk container (128B-aligned) + boot-time HAL probing & JIT repacking so the exact same binary runs optimally on **Intel Core Ultra 7 255H (6P+8E+2LP-E)** as well as **AMD Ryzen 5800X (8C homogeneous)** or generic AVX2 CPUs.

---

## 2. Flat Binary Container Format (`.trit`) & Golden Fixture
Extend `src/minicore/export.py` with `export_trit_runtime_bundle(...)` so C++ requires **zero Python / libtorch / JSON parser dependencies**:
1. **`.trit` Binary File:**
   - Fixed 128-byte header (`magic="TRIT0002"`, version, model config struct, tensor count, table offset).
   - Tensor Directory: fixed-size entries (`name[64]`, `tier_id`, `dtype`, `ndims`, `shape[4]`, `data_offset`, `data_bytes`, `scale_offset`, `scale_bytes`).
   - Payload: every tensor and every `SparseMicroBlockFFN` micro-block chunk **128-byte aligned**.
   - Stored on disk in compact canonical format:
     - `TIER0_SPINE`: 4-trit/byte (2.0 bpw) or 5-trit/byte (repacked to 2-trit/nibble at boot).
     - `TIER1_SPARSE` & `CORE_MIXER`: 5-trit/byte (1.6 bpw) + per-block FP32 scales.
     - `TIER2_PKM`: INT8 symmetric per-row values + FP32 row scales + FP32 subkeys/projections.
     - `ROUTER`, `RMSNorm`, `decay_proj`, `tok_emb`/`lm_head`: FP32 (plus optional INT8 `lm_head` benchmark mode).
2. **Golden Verification Fixture (`golden_step.bin`):**
   - Generated from PyTorch `CPUNativeLM.step()` over a short sequence (e.g., 8 tokens) storing input token IDs, per-layer reference hidden states, and final logits for automated C++ parity tests.

---

## 3. Multiplication-Free AVX2 LUT Microkernels (`runtime/src/kernels_avx2.cpp`)

All ternary GEMV kernels compute `y[n] = scale_x * scale_w * sum_k (q_x[k] * t_w[n, k])` where `q_x[k] in [-128, 127]` (per-token symmetric INT8) and `t_w in {-1, 0, +1}`.

### Kernel 1: Tier 0 L3-Resident Spine — Exact 2-Trit / Nibble (`2.00 bpw`, Zero Sign Overhead)
- Group every 2 input activations `(a0, a1)`. $3^2 = 9 \le 16$ combinations fit in a 4-bit nibble (`0..8`).
- Precompute 16-entry exact signed **INT16 LUT** split into `lut_lo[16]` and `lut_hi[16]` (max abs `2 * 127 = 254`).
- Inner loop over 16 output channels per YMM iteration:
  - Load packed nibbles, decode via two `_mm256_shuffle_epi8` (`vpshufb`) + unpack to exact INT16 partial sums, accumulate via `_mm256_add_epi16`.
  - **INT16 Overflow Guard:** Flush INT16 accumulators to INT32 via `_mm256_cvtepi16_epi32` every **64 input groups** (128 inputs: max `64 * 254 = 16,256 < 32,767`, zero overflow).

### Kernel 2: Tier 1 Sparse Blocks & Mixers — Exact 3-Trit Sign-Sym SoA (`1.67 bpw`)
- Group every 3 input activations `(a0, a1, a2)`. $3^3 = 27 = 0 + 13\text{ sign-opposite pairs} \Rightarrow 14 \le 16$ LUT entries!
- **SoA Repacking at Boot (per 16 output channels × 3 inputs = 48 trits → 10 bytes):**
  - `idx_bytes[8]`: 16 × 4-bit unsigned LUT indices (`0..13`), packed 2 nibbles per byte.
  - `sign_mask[2]`: 16 × 1-bit signs (`0 -> +1`, `1 -> -1`).
  - **K-Padding Rule:** If input dim `K` is not divisible by 3 (specifically `SparseMicroBlockFFN.w_down` where `K = 128`), boot-time repacker pads `K` to `ceil(K / 3) * 3` (`129`) with trailing `0`-trits so the inner loop has zero scalar tail branches.
- Inner loop (zero multiplications):
  - Precompute 16-entry signed INT16 LUT (`lut_lo`, `lut_hi`, max abs `3 * 127 = 381`).
  - Lookup magnitude via 2× `vpshufb`, apply sign via native AVX2 **`_mm256_sign_epi16` (`vpsignw`)**, accumulate in INT16.
  - **INT16 Overflow Guard:** Flush INT16 accumulators to INT32 every **64 input groups** (192 inputs: max `64 * 381 = 24,384 < 32,767`, guaranteed bit-exact with scalar reference).

### Kernel 3: Sparse Prefetching & Cache Pollution Control
- Sort the `top_k` active micro-block indices in **ascending memory address order** before dispatch.
- Prefetch 1–2 micro-blocks ahead with CLI-toggleable strategy (`--prefetch none|t0|nta`) to empirically benchmark `_MM_HINT_NTA` (L3 preservation for Tier 0 Spine & GLA/GQA State) vs `_MM_HINT_T0` on 255H.

### Kernel 4: Scalar Reference Fallback (`kernels_scalar.cpp`)
- Exact scalar implementation of every layer (GLA, SlidingGQA, Tier 0 Spine, Tier 1 Sparse, Tier 2 PKM, RMSNorm, RoPE) used both as a correctness oracle and portable fallback.

---

## 4. Hardware Abstraction Layer (HAL) & Asymmetric Thread Pool (`runtime/src/hal_linux.cpp`)

No hardcoded core IDs. Detect topology dynamically from Linux sysfs (`/sys/devices/system/cpu/`):
1. **L3-Sharing Filter (LP-E Exclusion):**
   - Read `/sys/devices/system/cpu/cpu*/cache/index3/shared_cpu_list` (and `size`).
   - Identify the primary L3 compute domain (on 255H: the 14 cores sharing the 24 MB L3 — 6P + 8E).
   - Cores with **no L3 or outside the primary L3 domain** (on 255H: the 2 SoC LP-E cores) are automatically tagged `ROLE_SOC_IO` and excluded from the matrix/LUT worker pool (unless overridden by `--include-lpe` for ablation benchmarking).
2. **Boot-Time Throughput Calibration & Asymmetric Channel Partitioning:**
   - Run a ~30 ms 3-Trit LUT microbenchmark pinned to each compute core (`pthread_setaffinity_np`) to measure relative throughput weight $\alpha_i$.
   - Partition output rows `[0, N)` across workers proportionally to $\alpha_i$ (aligned to 16-channel SIMD blocks) so P-cores and E-cores hit the spin/futex barrier simultaneously (zero straggler stall).
   - On homogeneous CPUs (e.g., AMD 5800X), all $\alpha_i \approx 1.0$ automatically collapses to uniform partitioning.
3. **Low-Latency Thread Pool:**
   - Persistent pinned worker threads with atomic generation counter + brief spin-wait (`_mm_pause`) before futex sleep to keep per-layer synchronization under ~2 µs.

---

## 5. Build, Verification & Benchmark Suite (`runtime/`)

```text
runtime/
├── CMakeLists.txt (or Makefile, -O3 -march=native -mavx2 -mfma -pthread)
├── include/
│   ├── trit_format.hpp       # .trit binary header, tensor directory, loader
│   ├── hal.hpp               # Linux sysfs topology probe, pinning, asymmetric pool
│   ├── kernels.hpp           # Scalar & AVX2 LUT kernel interfaces
│   └── model.hpp             # MiniCore v0.2 stateful decode engine & KV/GLA L3 arena
├── src/
│   ├── trit_format.cpp
│   ├── hal_linux.cpp
│   ├── kernels_scalar.cpp
│   ├── kernels_avx2.cpp
│   ├── model.cpp
│   ├── main_verify.cpp       # Parity test against PyTorch golden_step.bin
│   └── main_bench.cpp        # Stage breakdown, thread-scaling & prefetch ablation suite
```

### Acceptance Criteria
1. **Kernel Bit-Exactness:** AVX2 2-Trit and 3-Trit SoA GEMV outputs match scalar reference with **exact integer equality (`diff == 0`)** and FP32 post-scale error `< 1e-5` (including `K=128` padded `w_down`).
2. **End-to-End PyTorch Parity:** C++ `main_verify` matches PyTorch `CPUNativeLM.step()` across all 8 tokens on `minicore_v02_full_pkm` with `max_logit_abs_diff < 1e-3` and **100% greedy argmax match**.
3. **Required 255H Benchmarks (`main_bench`, reported to `REVISIONS.md`):**
   - **Per-Stage Latency Breakdown (µs/tok & %):** `Mixers (GLA/GQA)` | `Tier 0 Spine` | `Tier 1 Sparse FFN` | `Tier 2 PKM` | `Core Total (excl. lm_head)` | `lm_head (FP32 vs INT8)` | `Full End-to-End`.
   - **Thread & Topology Sweep:** `1T`, `4P`, `6P`, `6P+8E (symmetric)`, `6P+8E (asymmetric)`, `16T (incl. 2 LP-E)`.
   - **Prefetch Ablation:** `--prefetch none` vs `t0` vs `nta` (plus `perf stat` LLC miss rate if permitted by kernel `perf_event_paranoid`).
