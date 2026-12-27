#pragma once

#include <cstddef>
#include <cstdint>

namespace tritline {

enum class KernelBackend : uint32_t {
    SCALAR = 0,
    AVX2 = 1,
};

enum class PrefetchMode : uint32_t {
    NONE = 0,
    T0 = 1,
    NTA = 2,
};

// Boot-repacked Tier 0 L3 Spine matrix: Exact 2-Trit / Nibble (2.00 bpw)
// Layout: [N/16 tiles][K/2 groups][8 bytes] (16 rows x 2 inputs = 32 trits -> 8 bytes)
struct Packed2TritMatrix {
    int rows = 0;         // N (multiple of 16)
    int cols = 0;         // K (multiple of 2)
    int groups = 0;       // K / 2
    float scale = 1.0f;   // FP32 AbsMean scale
    uint8_t* data = nullptr;       // 128B aligned, size = (N/16) * (K/2) * 8
    size_t data_bytes = 0;
    // Optional scalar reference copy of unpacked int8 trits {-1, 0, +1}
    int8_t* ref_trits = nullptr;

    Packed2TritMatrix() = default;
    ~Packed2TritMatrix();
    Packed2TritMatrix(const Packed2TritMatrix&) = delete;
    Packed2TritMatrix& operator=(const Packed2TritMatrix&) = delete;
    Packed2TritMatrix(Packed2TritMatrix&& o) noexcept;
    Packed2TritMatrix& operator=(Packed2TritMatrix&& o) noexcept;
};

// Boot-repacked Tier 1 Sparse / Core Mixer matrix: Exact 3-Trit Sign-Sym SoA (1.67 bpw)
// Layout per 16-row tile:
//   idx_data : [groups][8 bytes]  (16 x 4-bit unsigned LUT indices in 0..13)
//   sign_data: [groups][uint16_t] (16 x 1-bit signs: 0 -> +1, 1 -> -1)
// If cols % 3 != 0 (e.g. w_down K=128), cols_padded = ceil(K/3)*3 (129) with 0-trit padding.
struct Packed3TritMatrix {
    int rows = 0;         // N (multiple of 16)
    int cols = 0;         // Logical K
    int cols_padded = 0;  // ceil(K / 3) * 3
    int groups = 0;       // cols_padded / 3
    float scale = 1.0f;   // FP32 AbsMean scale (scalar or per-block)
    uint8_t* idx_data = nullptr;   // 128B aligned, size = (N/16) * groups * 8
    uint16_t* sign_data = nullptr; // 128B aligned, size = (N/16) * groups * 2
    size_t idx_bytes = 0;
    size_t sign_bytes = 0;
    // Optional scalar reference copy of unpacked int8 trits {-1, 0, +1} [rows, cols]
    int8_t* ref_trits = nullptr;

    Packed3TritMatrix() = default;
    ~Packed3TritMatrix();
    Packed3TritMatrix(const Packed3TritMatrix&) = delete;
    Packed3TritMatrix& operator=(const Packed3TritMatrix&) = delete;
    Packed3TritMatrix(Packed3TritMatrix&& o) noexcept;
    Packed3TritMatrix& operator=(Packed3TritMatrix&& o) noexcept;
};

// Precomputed per-group LUT tables for 2-Trit and 3-Trit AVX2 GEMV
// Each group stores 16 bytes lut_lo + 16 bytes lut_hi = 32 bytes (reused across all rows)
struct alignas(32) LutGroupBytes {
    uint8_t lo[16];
    uint8_t hi[16];
};

// Boot-time repacking functions
void repack_2trit_nibble(
    const int8_t* trits, int rows, int cols, float scale,
    Packed2TritMatrix& out, bool keep_ref = true);

void repack_3trit_soa(
    const int8_t* trits, int rows, int cols, float scale,
    Packed3TritMatrix& out, bool keep_ref = true);

// Software prefetch helper for a 3-Trit matrix range
void prefetch_3trit_matrix(const Packed3TritMatrix& mat, PrefetchMode mode);

// Per-token symmetric INT8 activation quantization (matches PyTorch int8_act_ste bit-for-bit)
float quantize_act_int8_scalar(const float* x, int8_t* q_out, int cols, int padded_cols, float eps = 1e-5f);
float quantize_act_int8_avx2(const float* x, int8_t* q_out, int cols, int padded_cols, float eps = 1e-5f);

// LUT table builders (computed once per input vector, reused across all output rows)
void build_lut_2trit(const int8_t* q_x, int groups, LutGroupBytes* luts);
void build_lut_3trit(const int8_t* q_x_padded, int groups, LutGroupBytes* luts);

// Exact integer dot-product kernels (row range [row_start, row_end), multiple of 16)
void gemv_2trit_int32_scalar(
    const Packed2TritMatrix& mat, const int8_t* q_x, int32_t* out_i32,
    int row_start, int row_end);
void gemv_2trit_int32_avx2(
    const Packed2TritMatrix& mat, const LutGroupBytes* luts, int32_t* out_i32,
    int row_start, int row_end);

void gemv_3trit_int32_scalar(
    const Packed3TritMatrix& mat, const int8_t* q_x_padded, int32_t* out_i32,
    int row_start, int row_end);
void gemv_3trit_int32_avx2(
    const Packed3TritMatrix& mat, const LutGroupBytes* luts, int32_t* out_i32,
    int row_start, int row_end);

// Scaled FP32 GEMV wrappers: y[r] = scale_x * mat.scale * dot_int32[r] (or accumulate += weight * ...)
void gemv_2trit_fp32_scalar(
    const Packed2TritMatrix& mat, const int8_t* q_x, float scale_x,
    float* y, int row_start, int row_end, bool accumulate = false, float alpha = 1.0f);
void gemv_2trit_fp32_avx2(
    const Packed2TritMatrix& mat, const LutGroupBytes* luts, float scale_x,
    float* y, int row_start, int row_end, bool accumulate = false, float alpha = 1.0f);

void gemv_3trit_fp32_scalar(
    const Packed3TritMatrix& mat, const int8_t* q_x_padded, float scale_x,
    float* y, int row_start, int row_end, bool accumulate = false, float alpha = 1.0f);
void gemv_3trit_fp32_avx2(
    const Packed3TritMatrix& mat, const LutGroupBytes* luts, float scale_x,
    float* y, int row_start, int row_end, bool accumulate = false, float alpha = 1.0f);

// Supporting FP32 / INT8 kernels (scalar & AVX2)
void rmsnorm_scalar(const float* x, const float* w, float* y, int n, float eps);
void rmsnorm_avx2(const float* x, const float* w, float* y, int n, float eps);

// Per-head QK-Norm RMSNorm (v0.3 EXAONE-4.0: applies shared [head_dim] weight across n_heads in-place)
void rmsnorm_heads_scalar(float* x_inout, const float* w, int n_heads, int head_dim, float eps);
void rmsnorm_heads_avx2(float* x_inout, const float* w, int n_heads, int head_dim, float eps);

// Numerically stable Hot-slice max softmax probability + argmax (v0.3 TwoStageLMHead early exit)
float hot_softmax_confidence_scalar(const float* hot_logits, int n_hot, int32_t* best_idx_out);
float hot_softmax_confidence_avx2(const float* hot_logits, int n_hot, int32_t* best_idx_out);

void gemv_fp32_scalar(
    const float* W, const float* x, const float* bias, float* y,
    int rows, int cols, int row_start, int row_end);
void gemv_fp32_avx2(
    const float* W, const float* x, const float* bias, float* y,
    int rows, int cols, int row_start, int row_end);

void gemv_int8_rowwise_scalar(
    const int8_t* W_q, const float* W_scales, const int8_t* q_x, float scale_x,
    float* y, int cols, int row_start, int row_end);
void gemv_int8_rowwise_avx2(
    const int8_t* W_q, const float* W_scales, const int8_t* q_x, float scale_x,
    float* y, int cols, int row_start, int row_end);

// Symmetric per-row INT4 (signed [-8, 7], offset-binary 64-weight blocks) x INT8 activation GEMV
void gemv_int4_rowwise_scalar(
    const uint8_t* W_q4, const float* W_scales, const int8_t* q_x, float scale_x,
    float* y, int cols, int row_start, int row_end);
void gemv_int4_rowwise_avx2(
    const uint8_t* W_q4, const float* W_scales, const int8_t* q_x, float scale_x,
    float* y, int cols, int row_start, int row_end);

// GLA head recurrence step (single head [64 x 64] state matrix)
void gla_head_step_scalar(
    float* state, const float* q_h, const float* k_h, const float* v_h,
    float alpha, float* y_h, int hd);
void gla_head_step_avx2(
    float* state, const float* q_h, const float* k_h, const float* v_h,
    float alpha, float* y_h, int hd);

// PKM weighted INT8 row gather + residual gate addition
void pkm_gather_int8_scalar(
    const int8_t* values_q, const float* values_scales,
    const int32_t* slot_indices, const float* slot_weights,
    int top_k, int d_model, float gate, float* x_inout);
void pkm_gather_int8_avx2(
    const int8_t* values_q, const float* values_scales,
    const int32_t* slot_indices, const float* slot_weights,
    int top_k, int d_model, float gate, float* x_inout);

}  // namespace tritline
