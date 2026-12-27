#include "kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <stdexcept>

#include "trit_format.hpp"

namespace tritline {

// ---------------------------------------------------------------------------
// Packed matrix lifecycle & boot-time repacking (2-Trit/Nibble & 3-Trit SoA)
// ---------------------------------------------------------------------------

Packed2TritMatrix::~Packed2TritMatrix() {
    aligned_free_128(data);
    aligned_free_128(ref_trits);
}

Packed2TritMatrix::Packed2TritMatrix(Packed2TritMatrix&& o) noexcept
    : rows(o.rows), cols(o.cols), groups(o.groups), scale(o.scale),
      data(o.data), data_bytes(o.data_bytes), ref_trits(o.ref_trits) {
    o.data = nullptr;
    o.ref_trits = nullptr;
}

Packed2TritMatrix& Packed2TritMatrix::operator=(Packed2TritMatrix&& o) noexcept {
    if (this != &o) {
        aligned_free_128(data);
        aligned_free_128(ref_trits);
        rows = o.rows;
        cols = o.cols;
        groups = o.groups;
        scale = o.scale;
        data = o.data;
        data_bytes = o.data_bytes;
        ref_trits = o.ref_trits;
        o.data = nullptr;
        o.ref_trits = nullptr;
    }
    return *this;
}

Packed3TritMatrix::~Packed3TritMatrix() {
    aligned_free_128(idx_data);
    aligned_free_128(sign_data);
    aligned_free_128(ref_trits);
}

Packed3TritMatrix::Packed3TritMatrix(Packed3TritMatrix&& o) noexcept
    : rows(o.rows), cols(o.cols), cols_padded(o.cols_padded), groups(o.groups), scale(o.scale),
      idx_data(o.idx_data), sign_data(o.sign_data), idx_bytes(o.idx_bytes), sign_bytes(o.sign_bytes),
      ref_trits(o.ref_trits) {
    o.idx_data = nullptr;
    o.sign_data = nullptr;
    o.ref_trits = nullptr;
}

Packed3TritMatrix& Packed3TritMatrix::operator=(Packed3TritMatrix&& o) noexcept {
    if (this != &o) {
        aligned_free_128(idx_data);
        aligned_free_128(sign_data);
        aligned_free_128(ref_trits);
        rows = o.rows;
        cols = o.cols;
        cols_padded = o.cols_padded;
        groups = o.groups;
        scale = o.scale;
        idx_data = o.idx_data;
        sign_data = o.sign_data;
        idx_bytes = o.idx_bytes;
        sign_bytes = o.sign_bytes;
        ref_trits = o.ref_trits;
        o.idx_data = nullptr;
        o.sign_data = nullptr;
        o.ref_trits = nullptr;
    }
    return *this;
}

void repack_2trit_nibble(
    const int8_t* trits, int rows, int cols, float scale,
    Packed2TritMatrix& out, bool keep_ref) {
    if (rows % 16 != 0 || cols % 2 != 0) {
        throw std::invalid_argument("repack_2trit_nibble requires rows%16==0 and cols%2==0");
    }
    aligned_free_128(out.data);
    aligned_free_128(out.ref_trits);
    out.rows = rows;
    out.cols = cols;
    out.groups = cols / 2;
    out.scale = scale;

    const int n_tiles = rows / 16;
    out.data_bytes = static_cast<size_t>(n_tiles) * static_cast<size_t>(out.groups) * 8;
    out.data = static_cast<uint8_t*>(aligned_alloc_128(out.data_bytes));

    for (int t = 0; t < n_tiles; ++t) {
        for (int g = 0; g < out.groups; ++g) {
            uint8_t* dst = out.data + (static_cast<size_t>(t) * out.groups + g) * 8;
            for (int j = 0; j < 8; ++j) {
                int r_lo = t * 16 + j;
                int r_hi = t * 16 + j + 8;

                int t0_lo = trits[static_cast<size_t>(r_lo) * cols + 2 * g];
                int t1_lo = trits[static_cast<size_t>(r_lo) * cols + 2 * g + 1];
                uint8_t c_lo = static_cast<uint8_t>((t0_lo + 1) + 3 * (t1_lo + 1));  // 0..8

                int t0_hi = trits[static_cast<size_t>(r_hi) * cols + 2 * g];
                int t1_hi = trits[static_cast<size_t>(r_hi) * cols + 2 * g + 1];
                uint8_t c_hi = static_cast<uint8_t>((t0_hi + 1) + 3 * (t1_hi + 1));  // 0..8

                dst[j] = static_cast<uint8_t>(c_lo | (c_hi << 4));
            }
        }
    }

    if (keep_ref) {
        size_t nb = static_cast<size_t>(rows) * static_cast<size_t>(cols);
        out.ref_trits = static_cast<int8_t*>(aligned_alloc_128(nb));
        std::memcpy(out.ref_trits, trits, nb);
    } else {
        out.ref_trits = nullptr;
    }
}

void repack_3trit_soa(
    const int8_t* trits, int rows, int cols, float scale,
    Packed3TritMatrix& out, bool keep_ref) {
    if (rows % 16 != 0) {
        throw std::invalid_argument("repack_3trit_soa requires rows%16==0");
    }
    aligned_free_128(out.idx_data);
    aligned_free_128(out.sign_data);
    aligned_free_128(out.ref_trits);

    out.rows = rows;
    out.cols = cols;
    out.cols_padded = ((cols + 2) / 3) * 3;
    out.groups = out.cols_padded / 3;
    out.scale = scale;

    const int n_tiles = rows / 16;
    out.idx_bytes = static_cast<size_t>(n_tiles) * static_cast<size_t>(out.groups) * 8;
    out.sign_bytes = static_cast<size_t>(n_tiles) * static_cast<size_t>(out.groups) * sizeof(uint16_t);
    out.idx_data = static_cast<uint8_t*>(aligned_alloc_128(out.idx_bytes));
    out.sign_data = static_cast<uint16_t*>(aligned_alloc_128(out.sign_bytes));

    auto encode_triple = [](int t0, int t1, int t2, uint8_t& lut_idx, uint16_t& sign_bit) {
        // Base-3 value v in 0..26; v==13 is (0,0,0), v>13 is positive half, v<13 is negated half (26 - v)
        int v = (t0 + 1) + 3 * (t1 + 1) + 9 * (t2 + 1);
        if (v >= 13) {
            lut_idx = static_cast<uint8_t>(v - 13);  // 0..13
            sign_bit = 0;                            // +1
        } else {
            lut_idx = static_cast<uint8_t>(13 - v);  // 1..13
            sign_bit = 1;                            // -1
        }
    };

    for (int t = 0; t < n_tiles; ++t) {
        for (int g = 0; g < out.groups; ++g) {
            const size_t tile_g = static_cast<size_t>(t) * out.groups + g;
            uint8_t* dst_idx = out.idx_data + tile_g * 8;
            uint16_t sign_mask = 0;

            const int k0 = 3 * g;
            const int k1 = 3 * g + 1;
            const int k2 = 3 * g + 2;

            for (int j = 0; j < 8; ++j) {
                int r_lo = t * 16 + j;
                int r_hi = t * 16 + j + 8;

                const size_t base_lo = static_cast<size_t>(r_lo) * cols;
                int a0 = (k0 < cols) ? trits[base_lo + k0] : 0;
                int a1 = (k1 < cols) ? trits[base_lo + k1] : 0;
                int a2 = (k2 < cols) ? trits[base_lo + k2] : 0;
                uint8_t idx_lo = 0;
                uint16_t s_lo = 0;
                encode_triple(a0, a1, a2, idx_lo, s_lo);

                const size_t base_hi = static_cast<size_t>(r_hi) * cols;
                int b0 = (k0 < cols) ? trits[base_hi + k0] : 0;
                int b1 = (k1 < cols) ? trits[base_hi + k1] : 0;
                int b2 = (k2 < cols) ? trits[base_hi + k2] : 0;
                uint8_t idx_hi = 0;
                uint16_t s_hi = 0;
                encode_triple(b0, b1, b2, idx_hi, s_hi);

                dst_idx[j] = static_cast<uint8_t>(idx_lo | (idx_hi << 4));
                if (s_lo) sign_mask |= static_cast<uint16_t>(1u << j);
                if (s_hi) sign_mask |= static_cast<uint16_t>(1u << (j + 8));
            }
            out.sign_data[tile_g] = sign_mask;
        }
    }

    if (keep_ref) {
        size_t nb = static_cast<size_t>(rows) * static_cast<size_t>(cols);
        out.ref_trits = static_cast<int8_t*>(aligned_alloc_128(nb));
        std::memcpy(out.ref_trits, trits, nb);
    } else {
        out.ref_trits = nullptr;
    }
}

void prefetch_3trit_matrix(const Packed3TritMatrix& mat, PrefetchMode mode) {
    if (mode == PrefetchMode::NONE) return;
    const char* p_idx = reinterpret_cast<const char*>(mat.idx_data);
    const char* p_sgn = reinterpret_cast<const char*>(mat.sign_data);
    if (mode == PrefetchMode::T0) {
        for (size_t off = 0; off < mat.idx_bytes; off += 64) {
            _mm_prefetch(p_idx + off, _MM_HINT_T0);
        }
        for (size_t off = 0; off < mat.sign_bytes; off += 64) {
            _mm_prefetch(p_sgn + off, _MM_HINT_T0);
        }
    } else if (mode == PrefetchMode::NTA) {
        for (size_t off = 0; off < mat.idx_bytes; off += 64) {
            _mm_prefetch(p_idx + off, _MM_HINT_NTA);
        }
        for (size_t off = 0; off < mat.sign_bytes; off += 64) {
            _mm_prefetch(p_sgn + off, _MM_HINT_NTA);
        }
    }
}

// ---------------------------------------------------------------------------
// Scalar Reference Implementations (exact correctness oracle)
// ---------------------------------------------------------------------------

float quantize_act_int8_scalar(const float* x, int8_t* q_out, int cols, int padded_cols, float eps) {
    float abs_max = eps;
    for (int i = 0; i < cols; ++i) {
        float a = std::fabs(x[i]);
        if (a > abs_max) abs_max = a;
    }
    float scale = abs_max / 127.0f;
    for (int i = 0; i < cols; ++i) {
        float q = std::nearbyintf(x[i] / scale);
        if (q > 127.0f) q = 127.0f;
        if (q < -127.0f) q = -127.0f;
        q_out[i] = static_cast<int8_t>(q);
    }
    for (int i = cols; i < padded_cols; ++i) {
        q_out[i] = 0;
    }
    return scale;
}

void build_lut_2trit(const int8_t* q_x, int groups, LutGroupBytes* luts) {
    for (int g = 0; g < groups; ++g) {
        int16_t a0 = static_cast<int16_t>(q_x[2 * g]);
        int16_t a1 = static_cast<int16_t>(q_x[2 * g + 1]);
        LutGroupBytes& lut = luts[g];
        std::memset(&lut, 0, sizeof(LutGroupBytes));
        for (int code = 0; code < 9; ++code) {
            int t0 = (code % 3) - 1;
            int t1 = (code / 3) - 1;
            int16_t val = static_cast<int16_t>(t0 * a0 + t1 * a1);
            uint16_t u = static_cast<uint16_t>(val);
            lut.lo[code] = static_cast<uint8_t>(u & 0xFFu);
            lut.hi[code] = static_cast<uint8_t>((u >> 8) & 0xFFu);
        }
    }
}

void build_lut_3trit(const int8_t* q_x_padded, int groups, LutGroupBytes* luts) {
    for (int g = 0; g < groups; ++g) {
        int16_t a0 = static_cast<int16_t>(q_x_padded[3 * g]);
        int16_t a1 = static_cast<int16_t>(q_x_padded[3 * g + 1]);
        int16_t a2 = static_cast<int16_t>(q_x_padded[3 * g + 2]);
        LutGroupBytes& lut = luts[g];
        std::memset(&lut, 0, sizeof(LutGroupBytes));
        // idx = 0..13 corresponds to canonical base-3 value v = idx + 13
        for (int idx = 0; idx < 14; ++idx) {
            int v = idx + 13;
            int t0 = (v % 3) - 1;
            int t1 = ((v / 3) % 3) - 1;
            int t2 = (v / 9) - 1;
            int16_t val = static_cast<int16_t>(t0 * a0 + t1 * a1 + t2 * a2);
            uint16_t u = static_cast<uint16_t>(val);
            lut.lo[idx] = static_cast<uint8_t>(u & 0xFFu);
            lut.hi[idx] = static_cast<uint8_t>((u >> 8) & 0xFFu);
        }
    }
}

void gemv_2trit_int32_scalar(
    const Packed2TritMatrix& mat, const int8_t* q_x, int32_t* out_i32,
    int row_start, int row_end) {
    const int K = mat.cols;
    for (int r = row_start; r < row_end; ++r) {
        const int8_t* w_row = mat.ref_trits + static_cast<size_t>(r) * K;
        int32_t acc = 0;
        for (int k = 0; k < K; ++k) {
            acc += static_cast<int32_t>(w_row[k]) * static_cast<int32_t>(q_x[k]);
        }
        out_i32[r] = acc;
    }
}

void gemv_3trit_int32_scalar(
    const Packed3TritMatrix& mat, const int8_t* q_x_padded, int32_t* out_i32,
    int row_start, int row_end) {
    const int K = mat.cols;
    for (int r = row_start; r < row_end; ++r) {
        const int8_t* w_row = mat.ref_trits + static_cast<size_t>(r) * K;
        int32_t acc = 0;
        for (int k = 0; k < K; ++k) {
            acc += static_cast<int32_t>(w_row[k]) * static_cast<int32_t>(q_x_padded[k]);
        }
        out_i32[r] = acc;
    }
}

void gemv_2trit_fp32_scalar(
    const Packed2TritMatrix& mat, const int8_t* q_x, float scale_x,
    float* y, int row_start, int row_end, bool accumulate, float alpha) {
    const int K = mat.cols;
    const float mult = scale_x * mat.scale * alpha;
    for (int r = row_start; r < row_end; ++r) {
        const int8_t* w_row = mat.ref_trits + static_cast<size_t>(r) * K;
        int32_t acc = 0;
        for (int k = 0; k < K; ++k) {
            acc += static_cast<int32_t>(w_row[k]) * static_cast<int32_t>(q_x[k]);
        }
        float val = static_cast<float>(acc) * mult;
        y[r] = accumulate ? (y[r] + val) : val;
    }
}

void gemv_3trit_fp32_scalar(
    const Packed3TritMatrix& mat, const int8_t* q_x_padded, float scale_x,
    float* y, int row_start, int row_end, bool accumulate, float alpha) {
    const int K = mat.cols;
    const float mult = scale_x * mat.scale * alpha;
    for (int r = row_start; r < row_end; ++r) {
        const int8_t* w_row = mat.ref_trits + static_cast<size_t>(r) * K;
        int32_t acc = 0;
        for (int k = 0; k < K; ++k) {
            acc += static_cast<int32_t>(w_row[k]) * static_cast<int32_t>(q_x_padded[k]);
        }
        float val = static_cast<float>(acc) * mult;
        y[r] = accumulate ? (y[r] + val) : val;
    }
}

void rmsnorm_scalar(const float* x, const float* w, float* y, int n, float eps) {
    double sum_sq = 0.0;
    for (int i = 0; i < n; ++i) {
        double v = static_cast<double>(x[i]);
        sum_sq += v * v;
    }
    float inv_rms = static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(n) + static_cast<double>(eps)));
    for (int i = 0; i < n; ++i) {
        y[i] = x[i] * inv_rms * w[i];
    }
}

void rmsnorm_heads_scalar(float* x_inout, const float* w, int n_heads, int head_dim, float eps) {
    for (int h = 0; h < n_heads; ++h) {
        float* xh = x_inout + static_cast<size_t>(h) * head_dim;
        double sum_sq = 0.0;
        for (int i = 0; i < head_dim; ++i) {
            double v = static_cast<double>(xh[i]);
            sum_sq += v * v;
        }
        float inv_rms = static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(head_dim) + static_cast<double>(eps)));
        for (int i = 0; i < head_dim; ++i) {
            xh[i] = xh[i] * inv_rms * w[i];
        }
    }
}

float hot_softmax_confidence_scalar(const float* hot_logits, int n_hot, int32_t* best_idx_out) {
    float max_v = hot_logits[0];
    int32_t best_idx = 0;
    for (int i = 1; i < n_hot; ++i) {
        if (hot_logits[i] > max_v) {
            max_v = hot_logits[i];
            best_idx = static_cast<int32_t>(i);
        }
    }
    double sum_exp = 0.0;
    for (int i = 0; i < n_hot; ++i) {
        sum_exp += std::exp(static_cast<double>(hot_logits[i] - max_v));
    }
    if (best_idx_out) *best_idx_out = best_idx;
    return static_cast<float>(1.0 / std::max(sum_exp, 1e-12));
}

void gemv_fp32_scalar(
    const float* W, const float* x, const float* bias, float* y,
    int rows, int cols, int row_start, int row_end) {
    (void)rows;
    for (int r = row_start; r < row_end; ++r) {
        const float* wr = W + static_cast<size_t>(r) * cols;
        double acc = bias ? static_cast<double>(bias[r]) : 0.0;
        for (int c = 0; c < cols; ++c) {
            acc += static_cast<double>(wr[c]) * static_cast<double>(x[c]);
        }
        y[r] = static_cast<float>(acc);
    }
}

void gemv_int8_rowwise_scalar(
    const int8_t* W_q, const float* W_scales, const int8_t* q_x, float scale_x,
    float* y, int cols, int row_start, int row_end) {
    for (int r = row_start; r < row_end; ++r) {
        const int8_t* wr = W_q + static_cast<size_t>(r) * cols;
        int32_t acc = 0;
        for (int c = 0; c < cols; ++c) {
            acc += static_cast<int32_t>(wr[c]) * static_cast<int32_t>(q_x[c]);
        }
        y[r] = static_cast<float>(acc) * (scale_x * W_scales[r]);
    }
}

void gemv_int4_rowwise_scalar(
    const uint8_t* W_q4, const float* W_scales, const int8_t* q_x, float scale_x,
    float* y, int cols, int row_start, int row_end) {
    const int packed_cols = cols >> 1;
    const int full_cols = (cols / 64) * 64;
    const int rem = cols - full_cols;
    const int rem_half = rem >> 1;

    for (int r = row_start; r < row_end; ++r) {
        const uint8_t* wr = W_q4 + static_cast<size_t>(r) * packed_cols;
        int32_t acc = 0;
        for (int c = 0; c < full_cols; c += 64) {
            const uint8_t* blk = wr + (c >> 1);
            for (int j = 0; j < 32; ++j) {
                const uint8_t byte = blk[j];
                const int32_t w_lo = static_cast<int32_t>(byte & 0x0Fu) - 8;
                const int32_t w_hi = static_cast<int32_t>((byte >> 4) & 0x0Fu) - 8;
                acc += w_lo * static_cast<int32_t>(q_x[c + j]) +
                       w_hi * static_cast<int32_t>(q_x[c + 32 + j]);
            }
        }
        if (rem > 0) {
            const uint8_t* blk = wr + (full_cols >> 1);
            for (int j = 0; j < rem_half; ++j) {
                const uint8_t byte = blk[j];
                const int32_t w_lo = static_cast<int32_t>(byte & 0x0Fu) - 8;
                const int32_t w_hi = static_cast<int32_t>((byte >> 4) & 0x0Fu) - 8;
                acc += w_lo * static_cast<int32_t>(q_x[full_cols + j]) +
                       w_hi * static_cast<int32_t>(q_x[full_cols + rem_half + j]);
            }
        }
        y[r] = static_cast<float>(acc) * (scale_x * W_scales[r]);
    }
}

void gla_head_step_scalar(
    float* state, const float* q_h, const float* k_h, const float* v_h,
    float alpha, float* y_h, int hd) {
    std::memset(y_h, 0, static_cast<size_t>(hd) * sizeof(float));
    for (int m = 0; m < hd; ++m) {
        float* s_row = state + static_cast<size_t>(m) * hd;
        const float km = k_h[m];
        const float qm = q_h[m];
        for (int n = 0; n < hd; ++n) {
            float s_new = std::fmaf(alpha, s_row[n], km * v_h[n]);
            s_row[n] = s_new;
            y_h[n] = std::fmaf(qm, s_new, y_h[n]);
        }
    }
}

void pkm_gather_int8_scalar(
    const int8_t* values_q, const float* values_scales,
    const int32_t* slot_indices, const float* slot_weights,
    int top_k, int d_model, float gate, float* x_inout) {
    for (int k = 0; k < top_k; ++k) {
        int32_t idx = slot_indices[k];
        float coeff = gate * slot_weights[k] * values_scales[idx];
        const int8_t* row = values_q + static_cast<size_t>(idx) * d_model;
        for (int d = 0; d < d_model; ++d) {
            x_inout[d] += coeff * static_cast<float>(row[d]);
        }
    }
}

}  // namespace tritline
