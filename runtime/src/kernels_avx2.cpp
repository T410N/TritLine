#include "kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <immintrin.h>

namespace tritline {

namespace {

inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

inline int32_t hsum256_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

}  // namespace

float quantize_act_int8_avx2(const float* x, int8_t* q_out, int cols, int padded_cols, float eps) {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    __m256 vmax = _mm256_set1_ps(eps);
    int i = 0;
    for (; i + 8 <= cols; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        __m256 av = _mm256_andnot_ps(sign_mask, v);
        vmax = _mm256_max_ps(vmax, av);
    }
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, vmax);
    float abs_max = eps;
    for (int j = 0; j < 8; ++j) {
        if (tmp[j] > abs_max) abs_max = tmp[j];
    }
    for (; i < cols; ++i) {
        float a = std::fabs(x[i]);
        if (a > abs_max) abs_max = a;
    }

    const float scale = abs_max / 127.0f;
    const __m256 vscale = _mm256_set1_ps(scale);
    const __m256 vmin_q = _mm256_set1_ps(-127.0f);
    const __m256 vmax_q = _mm256_set1_ps(127.0f);

    i = 0;
    for (; i + 8 <= cols; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        // Match PyTorch `torch.round(x / scale)` exactly using division + round-to-nearest-even
        __m256 qf = _mm256_round_ps(_mm256_div_ps(v, vscale), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        qf = _mm256_min_ps(_mm256_max_ps(qf, vmin_q), vmax_q);
        __m256i qi = _mm256_cvtps_epi32(qf);
        alignas(32) int32_t buf[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(buf), qi);
        for (int j = 0; j < 8; ++j) {
            q_out[i + j] = static_cast<int8_t>(buf[j]);
        }
    }
    for (; i < cols; ++i) {
        float q = std::nearbyintf(x[i] / scale);
        if (q > 127.0f) q = 127.0f;
        if (q < -127.0f) q = -127.0f;
        q_out[i] = static_cast<int8_t>(q);
    }
    for (int k = cols; k < padded_cols; ++k) {
        q_out[k] = 0;
    }
    return scale;
}

// ---------------------------------------------------------------------------
// Kernel 1: Tier 0 L3 Spine — Exact 2-Trit / Nibble (2.00 bpw, ZERO Multiplies)
// ---------------------------------------------------------------------------

void gemv_2trit_int32_avx2(
    const Packed2TritMatrix& mat, const LutGroupBytes* luts, int32_t* out_i32,
    int row_start, int row_end) {
    const int G = mat.groups;
    const int tile_start = row_start / 16;
    const int tile_end = row_end / 16;
    const __m128i mask_0f = _mm_set1_epi8(0x0F);

    int t = tile_start;
    // Process 2 tiles (32 output rows) per LUT load for maximum YMM ILP
    for (; t + 1 < tile_end; t += 2) {
        const uint8_t* w0 = mat.data + static_cast<size_t>(t) * G * 8;
        const uint8_t* w1 = mat.data + static_cast<size_t>(t + 1) * G * 8;

        __m256i acc32_0_lo = _mm256_setzero_si256();
        __m256i acc32_0_hi = _mm256_setzero_si256();
        __m256i acc32_1_lo = _mm256_setzero_si256();
        __m256i acc32_1_hi = _mm256_setzero_si256();

        // Flush INT16 accumulators to INT32 every 64 groups: max 64 * 254 = 16,256 < 32,767
        for (int g0 = 0; g0 < G; g0 += 64) {
            const int g_end = std::min(g0 + 64, G);
            __m256i acc16_0 = _mm256_setzero_si256();
            __m256i acc16_1 = _mm256_setzero_si256();

            for (int g = g0; g < g_end; ++g) {
                const __m256i lut_lo = _mm256_broadcastsi128_si256(
                    _mm_load_si128(reinterpret_cast<const __m128i*>(luts[g].lo)));
                const __m256i lut_hi = _mm256_broadcastsi128_si256(
                    _mm_load_si128(reinterpret_cast<const __m128i*>(luts[g].hi)));

                // Tile 0 (16 rows)
                __m128i b0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w0 + static_cast<size_t>(g) * 8));
                __m128i lo0 = _mm_and_si128(b0, mask_0f);
                __m128i hi0 = _mm_and_si128(_mm_srli_epi16(b0, 4), mask_0f);
                __m256i idx0 = _mm256_set_m128i(hi0, lo0);
                __m256i p0 = _mm256_unpacklo_epi8(
                    _mm256_shuffle_epi8(lut_lo, idx0),
                    _mm256_shuffle_epi8(lut_hi, idx0));
                acc16_0 = _mm256_add_epi16(acc16_0, p0);

                // Tile 1 (16 rows)
                __m128i b1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w1 + static_cast<size_t>(g) * 8));
                __m128i lo1 = _mm_and_si128(b1, mask_0f);
                __m128i hi1 = _mm_and_si128(_mm_srli_epi16(b1, 4), mask_0f);
                __m256i idx1 = _mm256_set_m128i(hi1, lo1);
                __m256i p1 = _mm256_unpacklo_epi8(
                    _mm256_shuffle_epi8(lut_lo, idx1),
                    _mm256_shuffle_epi8(lut_hi, idx1));
                acc16_1 = _mm256_add_epi16(acc16_1, p1);
            }

            acc32_0_lo = _mm256_add_epi32(acc32_0_lo, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16_0)));
            acc32_0_hi = _mm256_add_epi32(acc32_0_hi, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc16_0, 1)));
            acc32_1_lo = _mm256_add_epi32(acc32_1_lo, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16_1)));
            acc32_1_hi = _mm256_add_epi32(acc32_1_hi, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc16_1, 1)));
        }

        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_i32 + t * 16), acc32_0_lo);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_i32 + t * 16 + 8), acc32_0_hi);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_i32 + (t + 1) * 16), acc32_1_lo);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_i32 + (t + 1) * 16 + 8), acc32_1_hi);
    }

    // Remainder 16-row tile
    for (; t < tile_end; ++t) {
        const uint8_t* w0 = mat.data + static_cast<size_t>(t) * G * 8;
        __m256i acc32_lo = _mm256_setzero_si256();
        __m256i acc32_hi = _mm256_setzero_si256();

        for (int g0 = 0; g0 < G; g0 += 64) {
            const int g_end = std::min(g0 + 64, G);
            __m256i acc16 = _mm256_setzero_si256();
            for (int g = g0; g < g_end; ++g) {
                const __m256i lut_lo = _mm256_broadcastsi128_si256(
                    _mm_load_si128(reinterpret_cast<const __m128i*>(luts[g].lo)));
                const __m256i lut_hi = _mm256_broadcastsi128_si256(
                    _mm_load_si128(reinterpret_cast<const __m128i*>(luts[g].hi)));
                __m128i b0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w0 + static_cast<size_t>(g) * 8));
                __m128i lo0 = _mm_and_si128(b0, mask_0f);
                __m128i hi0 = _mm_and_si128(_mm_srli_epi16(b0, 4), mask_0f);
                __m256i idx0 = _mm256_set_m128i(hi0, lo0);
                __m256i p0 = _mm256_unpacklo_epi8(
                    _mm256_shuffle_epi8(lut_lo, idx0),
                    _mm256_shuffle_epi8(lut_hi, idx0));
                acc16 = _mm256_add_epi16(acc16, p0);
            }
            acc32_lo = _mm256_add_epi32(acc32_lo, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16)));
            acc32_hi = _mm256_add_epi32(acc32_hi, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc16, 1)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_i32 + t * 16), acc32_lo);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_i32 + t * 16 + 8), acc32_hi);
    }
}

void gemv_2trit_fp32_avx2(
    const Packed2TritMatrix& mat, const LutGroupBytes* luts, float scale_x,
    float* y, int row_start, int row_end, bool accumulate, float alpha) {
    const int G = mat.groups;
    const int tile_start = row_start / 16;
    const int tile_end = row_end / 16;
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m256 vmult = _mm256_set1_ps(scale_x * mat.scale * alpha);

    int t = tile_start;
    for (; t + 1 < tile_end; t += 2) {
        const uint8_t* w0 = mat.data + static_cast<size_t>(t) * G * 8;
        const uint8_t* w1 = mat.data + static_cast<size_t>(t + 1) * G * 8;

        __m256i acc32_0_lo = _mm256_setzero_si256();
        __m256i acc32_0_hi = _mm256_setzero_si256();
        __m256i acc32_1_lo = _mm256_setzero_si256();
        __m256i acc32_1_hi = _mm256_setzero_si256();

        for (int g0 = 0; g0 < G; g0 += 64) {
            const int g_end = std::min(g0 + 64, G);
            __m256i acc16_0 = _mm256_setzero_si256();
            __m256i acc16_1 = _mm256_setzero_si256();

            for (int g = g0; g < g_end; ++g) {
                const __m256i lut_lo = _mm256_broadcastsi128_si256(
                    _mm_load_si128(reinterpret_cast<const __m128i*>(luts[g].lo)));
                const __m256i lut_hi = _mm256_broadcastsi128_si256(
                    _mm_load_si128(reinterpret_cast<const __m128i*>(luts[g].hi)));

                __m128i b0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w0 + static_cast<size_t>(g) * 8));
                __m256i idx0 = _mm256_set_m128i(
                    _mm_and_si128(_mm_srli_epi16(b0, 4), mask_0f),
                    _mm_and_si128(b0, mask_0f));
                acc16_0 = _mm256_add_epi16(acc16_0, _mm256_unpacklo_epi8(
                    _mm256_shuffle_epi8(lut_lo, idx0), _mm256_shuffle_epi8(lut_hi, idx0)));

                __m128i b1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w1 + static_cast<size_t>(g) * 8));
                __m256i idx1 = _mm256_set_m128i(
                    _mm_and_si128(_mm_srli_epi16(b1, 4), mask_0f),
                    _mm_and_si128(b1, mask_0f));
                acc16_1 = _mm256_add_epi16(acc16_1, _mm256_unpacklo_epi8(
                    _mm256_shuffle_epi8(lut_lo, idx1), _mm256_shuffle_epi8(lut_hi, idx1)));
            }

            acc32_0_lo = _mm256_add_epi32(acc32_0_lo, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16_0)));
            acc32_0_hi = _mm256_add_epi32(acc32_0_hi, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc16_0, 1)));
            acc32_1_lo = _mm256_add_epi32(acc32_1_lo, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16_1)));
            acc32_1_hi = _mm256_add_epi32(acc32_1_hi, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc16_1, 1)));
        }

        __m256 f0_lo = _mm256_mul_ps(_mm256_cvtepi32_ps(acc32_0_lo), vmult);
        __m256 f0_hi = _mm256_mul_ps(_mm256_cvtepi32_ps(acc32_0_hi), vmult);
        __m256 f1_lo = _mm256_mul_ps(_mm256_cvtepi32_ps(acc32_1_lo), vmult);
        __m256 f1_hi = _mm256_mul_ps(_mm256_cvtepi32_ps(acc32_1_hi), vmult);
        if (accumulate) {
            f0_lo = _mm256_add_ps(_mm256_loadu_ps(y + t * 16), f0_lo);
            f0_hi = _mm256_add_ps(_mm256_loadu_ps(y + t * 16 + 8), f0_hi);
            f1_lo = _mm256_add_ps(_mm256_loadu_ps(y + (t + 1) * 16), f1_lo);
            f1_hi = _mm256_add_ps(_mm256_loadu_ps(y + (t + 1) * 16 + 8), f1_hi);
        }
        _mm256_storeu_ps(y + t * 16, f0_lo);
        _mm256_storeu_ps(y + t * 16 + 8, f0_hi);
        _mm256_storeu_ps(y + (t + 1) * 16, f1_lo);
        _mm256_storeu_ps(y + (t + 1) * 16 + 8, f1_hi);
    }

    for (; t < tile_end; ++t) {
        const uint8_t* w0 = mat.data + static_cast<size_t>(t) * G * 8;
        __m256i acc32_lo = _mm256_setzero_si256();
        __m256i acc32_hi = _mm256_setzero_si256();
        for (int g0 = 0; g0 < G; g0 += 64) {
            const int g_end = std::min(g0 + 64, G);
            __m256i acc16 = _mm256_setzero_si256();
            for (int g = g0; g < g_end; ++g) {
                const __m256i lut_lo = _mm256_broadcastsi128_si256(
                    _mm_load_si128(reinterpret_cast<const __m128i*>(luts[g].lo)));
                const __m256i lut_hi = _mm256_broadcastsi128_si256(
                    _mm_load_si128(reinterpret_cast<const __m128i*>(luts[g].hi)));
                __m128i b0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w0 + static_cast<size_t>(g) * 8));
                __m256i idx0 = _mm256_set_m128i(
                    _mm_and_si128(_mm_srli_epi16(b0, 4), mask_0f),
                    _mm_and_si128(b0, mask_0f));
                acc16 = _mm256_add_epi16(acc16, _mm256_unpacklo_epi8(
                    _mm256_shuffle_epi8(lut_lo, idx0), _mm256_shuffle_epi8(lut_hi, idx0)));
            }
            acc32_lo = _mm256_add_epi32(acc32_lo, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16)));
            acc32_hi = _mm256_add_epi32(acc32_hi, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc16, 1)));
        }
        __m256 f_lo = _mm256_mul_ps(_mm256_cvtepi32_ps(acc32_lo), vmult);
        __m256 f_hi = _mm256_mul_ps(_mm256_cvtepi32_ps(acc32_hi), vmult);
        if (accumulate) {
            f_lo = _mm256_add_ps(_mm256_loadu_ps(y + t * 16), f_lo);
            f_hi = _mm256_add_ps(_mm256_loadu_ps(y + t * 16 + 8), f_hi);
        }
        _mm256_storeu_ps(y + t * 16, f_lo);
        _mm256_storeu_ps(y + t * 16 + 8, f_hi);
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: Tier 1 Sparse & Mixers — Exact 3-Trit Sign-Sym SoA (vpshufb + vpsignw)
// ---------------------------------------------------------------------------

void gemv_3trit_int32_avx2(
    const Packed3TritMatrix& mat, const LutGroupBytes* luts, int32_t* out_i32,
    int row_start, int row_end) {
    const int G = mat.groups;
    const int tile_start = row_start / 16;
    const int tile_end = row_end / 16;
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m256i bit_masks = _mm256_setr_epi16(
        1 << 0, 1 << 1, 1 << 2, 1 << 3, 1 << 4, 1 << 5, 1 << 6, 1 << 7,
        1 << 8, 1 << 9, 1 << 10, 1 << 11, 1 << 12, 1 << 13, 1 << 14,
        static_cast<int16_t>(1u << 15));
    const __m256i ones_16 = _mm256_set1_epi16(1);

    int t = tile_start;
    for (; t + 1 < tile_end; t += 2) {
        const uint8_t* idx_p0 = mat.idx_data + static_cast<size_t>(t) * G * 8;
        const uint16_t* sgn_p0 = mat.sign_data + static_cast<size_t>(t) * G;
        const uint8_t* idx_p1 = mat.idx_data + static_cast<size_t>(t + 1) * G * 8;
        const uint16_t* sgn_p1 = mat.sign_data + static_cast<size_t>(t + 1) * G;

        __m256i acc32_0_lo = _mm256_setzero_si256();
        __m256i acc32_0_hi = _mm256_setzero_si256();
        __m256i acc32_1_lo = _mm256_setzero_si256();
        __m256i acc32_1_hi = _mm256_setzero_si256();

        // Flush INT16 accumulators to INT32 every 64 groups: max 64 * 381 = 24,384 < 32,767
        for (int g0 = 0; g0 < G; g0 += 64) {
            const int g_end = std::min(g0 + 64, G);
            __m256i acc16_0 = _mm256_setzero_si256();
            __m256i acc16_1 = _mm256_setzero_si256();

            for (int g = g0; g < g_end; ++g) {
                const __m256i lut_lo = _mm256_broadcastsi128_si256(
                    _mm_load_si128(reinterpret_cast<const __m128i*>(luts[g].lo)));
                const __m256i lut_hi = _mm256_broadcastsi128_si256(
                    _mm_load_si128(reinterpret_cast<const __m128i*>(luts[g].hi)));

                // Tile 0: vpshufb lookup + vpsignw sign apply
                __m128i b0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(idx_p0 + static_cast<size_t>(g) * 8));
                __m256i idx0 = _mm256_set_m128i(
                    _mm_and_si128(_mm_srli_epi16(b0, 4), mask_0f),
                    _mm_and_si128(b0, mask_0f));
                __m256i mag0 = _mm256_unpacklo_epi8(
                    _mm256_shuffle_epi8(lut_lo, idx0), _mm256_shuffle_epi8(lut_hi, idx0));
                __m256i sm0 = _mm256_set1_epi16(static_cast<int16_t>(sgn_p0[g]));
                __m256i sign0 = _mm256_or_si256(
                    _mm256_cmpeq_epi16(_mm256_and_si256(sm0, bit_masks), bit_masks), ones_16);
                acc16_0 = _mm256_add_epi16(acc16_0, _mm256_sign_epi16(mag0, sign0));

                // Tile 1
                __m128i b1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(idx_p1 + static_cast<size_t>(g) * 8));
                __m256i idx1 = _mm256_set_m128i(
                    _mm_and_si128(_mm_srli_epi16(b1, 4), mask_0f),
                    _mm_and_si128(b1, mask_0f));
                __m256i mag1 = _mm256_unpacklo_epi8(
                    _mm256_shuffle_epi8(lut_lo, idx1), _mm256_shuffle_epi8(lut_hi, idx1));
                __m256i sm1 = _mm256_set1_epi16(static_cast<int16_t>(sgn_p1[g]));
                __m256i sign1 = _mm256_or_si256(
                    _mm256_cmpeq_epi16(_mm256_and_si256(sm1, bit_masks), bit_masks), ones_16);
                acc16_1 = _mm256_add_epi16(acc16_1, _mm256_sign_epi16(mag1, sign1));
            }

            acc32_0_lo = _mm256_add_epi32(acc32_0_lo, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16_0)));
            acc32_0_hi = _mm256_add_epi32(acc32_0_hi, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc16_0, 1)));
            acc32_1_lo = _mm256_add_epi32(acc32_1_lo, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16_1)));
            acc32_1_hi = _mm256_add_epi32(acc32_1_hi, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc16_1, 1)));
        }

        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_i32 + t * 16), acc32_0_lo);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_i32 + t * 16 + 8), acc32_0_hi);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_i32 + (t + 1) * 16), acc32_1_lo);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_i32 + (t + 1) * 16 + 8), acc32_1_hi);
    }

    for (; t < tile_end; ++t) {
        const uint8_t* idx_p0 = mat.idx_data + static_cast<size_t>(t) * G * 8;
        const uint16_t* sgn_p0 = mat.sign_data + static_cast<size_t>(t) * G;

        __m256i acc32_lo = _mm256_setzero_si256();
        __m256i acc32_hi = _mm256_setzero_si256();
        for (int g0 = 0; g0 < G; g0 += 64) {
            const int g_end = std::min(g0 + 64, G);
            __m256i acc16 = _mm256_setzero_si256();
            for (int g = g0; g < g_end; ++g) {
                const __m256i lut_lo = _mm256_broadcastsi128_si256(
                    _mm_load_si128(reinterpret_cast<const __m128i*>(luts[g].lo)));
                const __m256i lut_hi = _mm256_broadcastsi128_si256(
                    _mm_load_si128(reinterpret_cast<const __m128i*>(luts[g].hi)));
                __m128i b0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(idx_p0 + static_cast<size_t>(g) * 8));
                __m256i idx0 = _mm256_set_m128i(
                    _mm_and_si128(_mm_srli_epi16(b0, 4), mask_0f),
                    _mm_and_si128(b0, mask_0f));
                __m256i mag0 = _mm256_unpacklo_epi8(
                    _mm256_shuffle_epi8(lut_lo, idx0), _mm256_shuffle_epi8(lut_hi, idx0));
                __m256i sm0 = _mm256_set1_epi16(static_cast<int16_t>(sgn_p0[g]));
                __m256i sign0 = _mm256_or_si256(
                    _mm256_cmpeq_epi16(_mm256_and_si256(sm0, bit_masks), bit_masks), ones_16);
                acc16 = _mm256_add_epi16(acc16, _mm256_sign_epi16(mag0, sign0));
            }
            acc32_lo = _mm256_add_epi32(acc32_lo, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16)));
            acc32_hi = _mm256_add_epi32(acc32_hi, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc16, 1)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_i32 + t * 16), acc32_lo);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_i32 + t * 16 + 8), acc32_hi);
    }
}

void gemv_3trit_fp32_avx2(
    const Packed3TritMatrix& mat, const LutGroupBytes* luts, float scale_x,
    float* y, int row_start, int row_end, bool accumulate, float alpha) {
    const int G = mat.groups;
    const int tile_start = row_start / 16;
    const int tile_end = row_end / 16;
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m256i bit_masks = _mm256_setr_epi16(
        1 << 0, 1 << 1, 1 << 2, 1 << 3, 1 << 4, 1 << 5, 1 << 6, 1 << 7,
        1 << 8, 1 << 9, 1 << 10, 1 << 11, 1 << 12, 1 << 13, 1 << 14,
        static_cast<int16_t>(1u << 15));
    const __m256i ones_16 = _mm256_set1_epi16(1);
    const __m256 vmult = _mm256_set1_ps(scale_x * mat.scale * alpha);

    int t = tile_start;
    for (; t + 1 < tile_end; t += 2) {
        const uint8_t* idx_p0 = mat.idx_data + static_cast<size_t>(t) * G * 8;
        const uint16_t* sgn_p0 = mat.sign_data + static_cast<size_t>(t) * G;
        const uint8_t* idx_p1 = mat.idx_data + static_cast<size_t>(t + 1) * G * 8;
        const uint16_t* sgn_p1 = mat.sign_data + static_cast<size_t>(t + 1) * G;

        __m256i acc32_0_lo = _mm256_setzero_si256();
        __m256i acc32_0_hi = _mm256_setzero_si256();
        __m256i acc32_1_lo = _mm256_setzero_si256();
        __m256i acc32_1_hi = _mm256_setzero_si256();

        for (int g0 = 0; g0 < G; g0 += 64) {
            const int g_end = std::min(g0 + 64, G);
            __m256i acc16_0 = _mm256_setzero_si256();
            __m256i acc16_1 = _mm256_setzero_si256();

            for (int g = g0; g < g_end; ++g) {
                const __m256i lut_lo = _mm256_broadcastsi128_si256(
                    _mm_load_si128(reinterpret_cast<const __m128i*>(luts[g].lo)));
                const __m256i lut_hi = _mm256_broadcastsi128_si256(
                    _mm_load_si128(reinterpret_cast<const __m128i*>(luts[g].hi)));

                __m128i b0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(idx_p0 + static_cast<size_t>(g) * 8));
                __m256i idx0 = _mm256_set_m128i(
                    _mm_and_si128(_mm_srli_epi16(b0, 4), mask_0f),
                    _mm_and_si128(b0, mask_0f));
                __m256i mag0 = _mm256_unpacklo_epi8(
                    _mm256_shuffle_epi8(lut_lo, idx0), _mm256_shuffle_epi8(lut_hi, idx0));
                __m256i sm0 = _mm256_set1_epi16(static_cast<int16_t>(sgn_p0[g]));
                __m256i sign0 = _mm256_or_si256(
                    _mm256_cmpeq_epi16(_mm256_and_si256(sm0, bit_masks), bit_masks), ones_16);
                acc16_0 = _mm256_add_epi16(acc16_0, _mm256_sign_epi16(mag0, sign0));

                __m128i b1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(idx_p1 + static_cast<size_t>(g) * 8));
                __m256i idx1 = _mm256_set_m128i(
                    _mm_and_si128(_mm_srli_epi16(b1, 4), mask_0f),
                    _mm_and_si128(b1, mask_0f));
                __m256i mag1 = _mm256_unpacklo_epi8(
                    _mm256_shuffle_epi8(lut_lo, idx1), _mm256_shuffle_epi8(lut_hi, idx1));
                __m256i sm1 = _mm256_set1_epi16(static_cast<int16_t>(sgn_p1[g]));
                __m256i sign1 = _mm256_or_si256(
                    _mm256_cmpeq_epi16(_mm256_and_si256(sm1, bit_masks), bit_masks), ones_16);
                acc16_1 = _mm256_add_epi16(acc16_1, _mm256_sign_epi16(mag1, sign1));
            }

            acc32_0_lo = _mm256_add_epi32(acc32_0_lo, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16_0)));
            acc32_0_hi = _mm256_add_epi32(acc32_0_hi, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc16_0, 1)));
            acc32_1_lo = _mm256_add_epi32(acc32_1_lo, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16_1)));
            acc32_1_hi = _mm256_add_epi32(acc32_1_hi, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc16_1, 1)));
        }

        __m256 f0_lo = _mm256_mul_ps(_mm256_cvtepi32_ps(acc32_0_lo), vmult);
        __m256 f0_hi = _mm256_mul_ps(_mm256_cvtepi32_ps(acc32_0_hi), vmult);
        __m256 f1_lo = _mm256_mul_ps(_mm256_cvtepi32_ps(acc32_1_lo), vmult);
        __m256 f1_hi = _mm256_mul_ps(_mm256_cvtepi32_ps(acc32_1_hi), vmult);
        if (accumulate) {
            f0_lo = _mm256_add_ps(_mm256_loadu_ps(y + t * 16), f0_lo);
            f0_hi = _mm256_add_ps(_mm256_loadu_ps(y + t * 16 + 8), f0_hi);
            f1_lo = _mm256_add_ps(_mm256_loadu_ps(y + (t + 1) * 16), f1_lo);
            f1_hi = _mm256_add_ps(_mm256_loadu_ps(y + (t + 1) * 16 + 8), f1_hi);
        }
        _mm256_storeu_ps(y + t * 16, f0_lo);
        _mm256_storeu_ps(y + t * 16 + 8, f0_hi);
        _mm256_storeu_ps(y + (t + 1) * 16, f1_lo);
        _mm256_storeu_ps(y + (t + 1) * 16 + 8, f1_hi);
    }

    for (; t < tile_end; ++t) {
        const uint8_t* idx_p0 = mat.idx_data + static_cast<size_t>(t) * G * 8;
        const uint16_t* sgn_p0 = mat.sign_data + static_cast<size_t>(t) * G;
        __m256i acc32_lo = _mm256_setzero_si256();
        __m256i acc32_hi = _mm256_setzero_si256();
        for (int g0 = 0; g0 < G; g0 += 64) {
            const int g_end = std::min(g0 + 64, G);
            __m256i acc16 = _mm256_setzero_si256();
            for (int g = g0; g < g_end; ++g) {
                const __m256i lut_lo = _mm256_broadcastsi128_si256(
                    _mm_load_si128(reinterpret_cast<const __m128i*>(luts[g].lo)));
                const __m256i lut_hi = _mm256_broadcastsi128_si256(
                    _mm_load_si128(reinterpret_cast<const __m128i*>(luts[g].hi)));
                __m128i b0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(idx_p0 + static_cast<size_t>(g) * 8));
                __m256i idx0 = _mm256_set_m128i(
                    _mm_and_si128(_mm_srli_epi16(b0, 4), mask_0f),
                    _mm_and_si128(b0, mask_0f));
                __m256i mag0 = _mm256_unpacklo_epi8(
                    _mm256_shuffle_epi8(lut_lo, idx0), _mm256_shuffle_epi8(lut_hi, idx0));
                __m256i sm0 = _mm256_set1_epi16(static_cast<int16_t>(sgn_p0[g]));
                __m256i sign0 = _mm256_or_si256(
                    _mm256_cmpeq_epi16(_mm256_and_si256(sm0, bit_masks), bit_masks), ones_16);
                acc16 = _mm256_add_epi16(acc16, _mm256_sign_epi16(mag0, sign0));
            }
            acc32_lo = _mm256_add_epi32(acc32_lo, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16)));
            acc32_hi = _mm256_add_epi32(acc32_hi, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc16, 1)));
        }
        __m256 f_lo = _mm256_mul_ps(_mm256_cvtepi32_ps(acc32_lo), vmult);
        __m256 f_hi = _mm256_mul_ps(_mm256_cvtepi32_ps(acc32_hi), vmult);
        if (accumulate) {
            f_lo = _mm256_add_ps(_mm256_loadu_ps(y + t * 16), f_lo);
            f_hi = _mm256_add_ps(_mm256_loadu_ps(y + t * 16 + 8), f_hi);
        }
        _mm256_storeu_ps(y + t * 16, f_lo);
        _mm256_storeu_ps(y + t * 16 + 8, f_hi);
    }
}

// ---------------------------------------------------------------------------
// Supporting AVX2 Kernels (RMSNorm, FP32 GEMV, INT8 GEMV, GLA State, PKM Gather)
// ---------------------------------------------------------------------------

void rmsnorm_avx2(const float* x, const float* w, float* y, int n, float eps) {
    __m256d vsum0 = _mm256_setzero_pd();
    __m256d vsum1 = _mm256_setzero_pd();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        __m256d lo = _mm256_cvtps_pd(_mm256_castps256_ps128(vx));
        __m256d hi = _mm256_cvtps_pd(_mm256_extractf128_ps(vx, 1));
        vsum0 = _mm256_fmadd_pd(lo, lo, vsum0);
        vsum1 = _mm256_fmadd_pd(hi, hi, vsum1);
    }
    __m256d vsum = _mm256_add_pd(vsum0, vsum1);
    alignas(32) double dtmp[4];
    _mm256_store_pd(dtmp, vsum);
    double sum_sq = (dtmp[0] + dtmp[1]) + (dtmp[2] + dtmp[3]);
    for (; i < n; ++i) {
        double v = static_cast<double>(x[i]);
        sum_sq += v * v;
    }

    float inv_rms = static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(n) + static_cast<double>(eps)));
    __m256 vinv = _mm256_set1_ps(inv_rms);
    i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        __m256 vw = _mm256_loadu_ps(w + i);
        _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw));
    }
    for (; i < n; ++i) y[i] = x[i] * inv_rms * w[i];
}

void rmsnorm_heads_avx2(float* x_inout, const float* w, int n_heads, int head_dim, float eps) {
    if (head_dim == 64) {
        const __m256 w0 = _mm256_loadu_ps(w + 0);
        const __m256 w1 = _mm256_loadu_ps(w + 8);
        const __m256 w2 = _mm256_loadu_ps(w + 16);
        const __m256 w3 = _mm256_loadu_ps(w + 24);
        const __m256 w4 = _mm256_loadu_ps(w + 32);
        const __m256 w5 = _mm256_loadu_ps(w + 40);
        const __m256 w6 = _mm256_loadu_ps(w + 48);
        const __m256 w7 = _mm256_loadu_ps(w + 56);
        for (int h = 0; h < n_heads; ++h) {
            float* xh = x_inout + static_cast<size_t>(h) * 64;
            __m256 x0 = _mm256_loadu_ps(xh + 0);
            __m256 x1 = _mm256_loadu_ps(xh + 8);
            __m256 x2 = _mm256_loadu_ps(xh + 16);
            __m256 x3 = _mm256_loadu_ps(xh + 24);
            __m256 x4 = _mm256_loadu_ps(xh + 32);
            __m256 x5 = _mm256_loadu_ps(xh + 40);
            __m256 x6 = _mm256_loadu_ps(xh + 48);
            __m256 x7 = _mm256_loadu_ps(xh + 56);

            __m256d ds = _mm256_setzero_pd();
            for (int k = 0; k < 64; k += 8) {
                __m256 vx = _mm256_loadu_ps(xh + k);
                __m256d lo = _mm256_cvtps_pd(_mm256_castps256_ps128(vx));
                __m256d hi = _mm256_cvtps_pd(_mm256_extractf128_ps(vx, 1));
                ds = _mm256_fmadd_pd(lo, lo, _mm256_fmadd_pd(hi, hi, ds));
            }
            alignas(32) double dtmp[4];
            _mm256_store_pd(dtmp, ds);
            double sum_sq = (dtmp[0] + dtmp[1]) + (dtmp[2] + dtmp[3]);
            float inv_rms = static_cast<float>(1.0 / std::sqrt(sum_sq * (1.0 / 64.0) + static_cast<double>(eps)));
            __m256 vinv = _mm256_set1_ps(inv_rms);

            _mm256_storeu_ps(xh + 0, _mm256_mul_ps(_mm256_mul_ps(x0, vinv), w0));
            _mm256_storeu_ps(xh + 8, _mm256_mul_ps(_mm256_mul_ps(x1, vinv), w1));
            _mm256_storeu_ps(xh + 16, _mm256_mul_ps(_mm256_mul_ps(x2, vinv), w2));
            _mm256_storeu_ps(xh + 24, _mm256_mul_ps(_mm256_mul_ps(x3, vinv), w3));
            _mm256_storeu_ps(xh + 32, _mm256_mul_ps(_mm256_mul_ps(x4, vinv), w4));
            _mm256_storeu_ps(xh + 40, _mm256_mul_ps(_mm256_mul_ps(x5, vinv), w5));
            _mm256_storeu_ps(xh + 48, _mm256_mul_ps(_mm256_mul_ps(x6, vinv), w6));
            _mm256_storeu_ps(xh + 56, _mm256_mul_ps(_mm256_mul_ps(x7, vinv), w7));
        }
        return;
    }
    for (int h = 0; h < n_heads; ++h) {
        float* xh = x_inout + static_cast<size_t>(h) * head_dim;
        rmsnorm_avx2(xh, w, xh, head_dim, eps);
    }
}

namespace {

inline __m256 fast_exp_neg_avx2(__m256 x) {
    // Accurate AVX2 exp(x) for x <= 0 (Cody-Waite range reduction + degree-6 polynomial, rel err < 2e-7)
    const __m256 xmin = _mm256_set1_ps(-87.3f);
    const __m256 valid = _mm256_cmp_ps(x, xmin, _CMP_GT_OQ);
    x = _mm256_max_ps(x, xmin);

    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);

    __m256 kf = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(kf, ln2_hi, x);
    r = _mm256_fnmadd_ps(kf, ln2_lo, r);

    __m256 p = _mm256_set1_ps(1.38888889e-3f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.33333333e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.16666667e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.66666667e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.00000000e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));

    __m256i ki = _mm256_add_epi32(_mm256_cvtps_epi32(kf), _mm256_set1_epi32(127));
    __m256 pow2k = _mm256_castsi256_ps(_mm256_slli_epi32(ki, 23));
    return _mm256_and_ps(_mm256_mul_ps(p, pow2k), valid);
}

}  // namespace

float hot_softmax_confidence_avx2(const float* hot_logits, int n_hot, int32_t* best_idx_out) {
    // 1. AVX2 max scan + argmax
    __m256 vmax = _mm256_set1_ps(hot_logits[0]);
    int i = 0;
    for (; i + 8 <= n_hot; i += 8) {
        vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(hot_logits + i));
    }
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, vmax);
    float max_v = tmp[0];
    for (int j = 1; j < 8; ++j) {
        if (tmp[j] > max_v) max_v = tmp[j];
    }
    for (; i < n_hot; ++i) {
        if (hot_logits[i] > max_v) max_v = hot_logits[i];
    }

    const __m256 vmax_bcast = _mm256_set1_ps(max_v);
    int32_t best_idx = 0;
    i = 0;
    bool found = false;
    for (; i + 8 <= n_hot; i += 8) {
        __m256 eq = _mm256_cmp_ps(_mm256_loadu_ps(hot_logits + i), vmax_bcast, _CMP_EQ_OQ);
        int mask = _mm256_movemask_ps(eq);
        if (mask != 0) {
            best_idx = static_cast<int32_t>(i + __builtin_ctz(static_cast<unsigned>(mask)));
            found = true;
            break;
        }
    }
    if (!found) {
        for (; i < n_hot; ++i) {
            if (hot_logits[i] == max_v) {
                best_idx = static_cast<int32_t>(i);
                break;
            }
        }
    }

    // 2. Vectorized AVX2 exp(logit - max_v) sum with FP64 reduction (cuts 4096-elem softmax ~45us -> ~2us, err < 1e-7)
    __m256d dsum0 = _mm256_setzero_pd();
    __m256d dsum1 = _mm256_setzero_pd();
    int v = 0;
    for (; v + 8 <= n_hot; v += 8) {
        __m256 e = fast_exp_neg_avx2(_mm256_sub_ps(_mm256_loadu_ps(hot_logits + v), vmax_bcast));
        dsum0 = _mm256_add_pd(dsum0, _mm256_cvtps_pd(_mm256_castps256_ps128(e)));
        dsum1 = _mm256_add_pd(dsum1, _mm256_cvtps_pd(_mm256_extractf128_ps(e, 1)));
    }
    alignas(32) double dtmp[4];
    _mm256_store_pd(dtmp, _mm256_add_pd(dsum0, dsum1));
    double sum_exp = (dtmp[0] + dtmp[1]) + (dtmp[2] + dtmp[3]);
    for (; v < n_hot; ++v) {
        sum_exp += std::exp(static_cast<double>(hot_logits[v] - max_v));
    }
    if (best_idx_out) *best_idx_out = best_idx;
    return static_cast<float>(1.0 / std::max(sum_exp, 1e-12));
}

void gemv_fp32_avx2(
    const float* W, const float* x, const float* bias, float* y,
    int rows, int cols, int row_start, int row_end) {
    (void)rows;
    int r = row_start;
    for (; r + 3 < row_end; r += 4) {
        const float* w0 = W + static_cast<size_t>(r) * cols;
        const float* w1 = W + static_cast<size_t>(r + 1) * cols;
        const float* w2 = W + static_cast<size_t>(r + 2) * cols;
        const float* w3 = W + static_cast<size_t>(r + 3) * cols;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        int c = 0;
        for (; c + 8 <= cols; c += 8) {
            __m256 vx = _mm256_loadu_ps(x + c);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + c), vx, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + c), vx, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + c), vx, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + c), vx, a3);
        }
        float s0 = hsum256_ps(a0) + (bias ? bias[r] : 0.0f);
        float s1 = hsum256_ps(a1) + (bias ? bias[r + 1] : 0.0f);
        float s2 = hsum256_ps(a2) + (bias ? bias[r + 2] : 0.0f);
        float s3 = hsum256_ps(a3) + (bias ? bias[r + 3] : 0.0f);
        for (; c < cols; ++c) {
            s0 += w0[c] * x[c];
            s1 += w1[c] * x[c];
            s2 += w2[c] * x[c];
            s3 += w3[c] * x[c];
        }
        y[r] = s0;
        y[r + 1] = s1;
        y[r + 2] = s2;
        y[r + 3] = s3;
    }
    for (; r < row_end; ++r) {
        const float* wr = W + static_cast<size_t>(r) * cols;
        __m256 acc = _mm256_setzero_ps();
        int c = 0;
        for (; c + 8 <= cols; c += 8) {
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(wr + c), _mm256_loadu_ps(x + c), acc);
        }
        float s = hsum256_ps(acc) + (bias ? bias[r] : 0.0f);
        for (; c < cols; ++c) s += wr[c] * x[c];
        y[r] = s;
    }
}

void gemv_int8_rowwise_avx2(
    const int8_t* W_q, const float* W_scales, const int8_t* q_x, float scale_x,
    float* y, int cols, int row_start, int row_end) {
    const __m256i ones_16 = _mm256_set1_epi16(1);
    int r = row_start;
    for (; r + 3 < row_end; r += 4) {
        const int8_t* w0 = W_q + static_cast<size_t>(r) * cols;
        const int8_t* w1 = W_q + static_cast<size_t>(r + 1) * cols;
        const int8_t* w2 = W_q + static_cast<size_t>(r + 2) * cols;
        const int8_t* w3 = W_q + static_cast<size_t>(r + 3) * cols;
        __m256i a0 = _mm256_setzero_si256();
        __m256i a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256();
        __m256i a3 = _mm256_setzero_si256();

        int c = 0;
        for (; c + 32 <= cols; c += 32) {
            __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_x + c));

            __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + c));
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_sign_epi8(v0, v0), _mm256_sign_epi8(vx, v0)), ones_16));

            __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + c));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_sign_epi8(v1, v1), _mm256_sign_epi8(vx, v1)), ones_16));

            __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2 + c));
            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_sign_epi8(v2, v2), _mm256_sign_epi8(vx, v2)), ones_16));

            __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w3 + c));
            a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_sign_epi8(v3, v3), _mm256_sign_epi8(vx, v3)), ones_16));
        }

        int32_t s0 = hsum256_epi32(a0);
        int32_t s1 = hsum256_epi32(a1);
        int32_t s2 = hsum256_epi32(a2);
        int32_t s3 = hsum256_epi32(a3);
        for (; c < cols; ++c) {
            int32_t qv = static_cast<int32_t>(q_x[c]);
            s0 += static_cast<int32_t>(w0[c]) * qv;
            s1 += static_cast<int32_t>(w1[c]) * qv;
            s2 += static_cast<int32_t>(w2[c]) * qv;
            s3 += static_cast<int32_t>(w3[c]) * qv;
        }
        y[r] = static_cast<float>(s0) * (scale_x * W_scales[r]);
        y[r + 1] = static_cast<float>(s1) * (scale_x * W_scales[r + 1]);
        y[r + 2] = static_cast<float>(s2) * (scale_x * W_scales[r + 2]);
        y[r + 3] = static_cast<float>(s3) * (scale_x * W_scales[r + 3]);
    }
    for (; r < row_end; ++r) {
        const int8_t* wr = W_q + static_cast<size_t>(r) * cols;
        __m256i acc = _mm256_setzero_si256();
        int c = 0;
        for (; c + 32 <= cols; c += 32) {
            __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_x + c));
            __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr + c));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_sign_epi8(vw, vw), _mm256_sign_epi8(vx, vw)), ones_16));
        }
        int32_t s = hsum256_epi32(acc);
        for (; c < cols; ++c) s += static_cast<int32_t>(wr[c]) * static_cast<int32_t>(q_x[c]);
        y[r] = static_cast<float>(s) * (scale_x * W_scales[r]);
    }
}

void gemv_int4_rowwise_avx2(
    const uint8_t* W_q4, const float* W_scales, const int8_t* q_x, float scale_x,
    float* y, int cols, int row_start, int row_end) {
    // Exact signed [-8, 7] x INT8 dot product via offset-binary unsigned nibble u = q + 8 in [0, 15]:
    //   sum((u - 8) * q_x) = sum(u * q_x) - 8 * sum(q_x)
    // Uses _mm256_maddubs_epi16(u, vx) with 4 x 64-weight (= 8 x maddubs) INT16 accumulation
    // before INT32 flush: max |acc16| = 8 * (15*128*2) = 30,720 < 32,767 (exact, overflow-free).
    int32_t sum_qx = 0;
    for (int c = 0; c < cols; ++c) {
        sum_qx += static_cast<int32_t>(q_x[c]);
    }
    const int32_t bias_corr = 8 * sum_qx;

    const int packed_cols = cols >> 1;
    const int full_cols = (cols / 64) * 64;
    const int rem = cols - full_cols;
    const int rem_half = rem >> 1;
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m256i ones_16 = _mm256_set1_epi16(1);

    int r = row_start;
    for (; r + 3 < row_end; r += 4) {
        const uint8_t* w0 = W_q4 + static_cast<size_t>(r) * packed_cols;
        const uint8_t* w1 = W_q4 + static_cast<size_t>(r + 1) * packed_cols;
        const uint8_t* w2 = W_q4 + static_cast<size_t>(r + 2) * packed_cols;
        const uint8_t* w3 = W_q4 + static_cast<size_t>(r + 3) * packed_cols;

        __m256i a0 = _mm256_setzero_si256();
        __m256i a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256();
        __m256i a3 = _mm256_setzero_si256();

        for (int c0 = 0; c0 < full_cols; c0 += 256) {
            const int c_end = std::min(c0 + 256, full_cols);
            __m256i acc16_0 = _mm256_setzero_si256();
            __m256i acc16_1 = _mm256_setzero_si256();
            __m256i acc16_2 = _mm256_setzero_si256();
            __m256i acc16_3 = _mm256_setzero_si256();

            for (int c = c0; c < c_end; c += 64) {
                const __m256i vx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_x + c));
                const __m256i vx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_x + c + 32));
                const int boff = c >> 1;

                const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + boff));
                acc16_0 = _mm256_add_epi16(acc16_0, _mm256_maddubs_epi16(_mm256_and_si256(b0, mask_0f), vx0));
                acc16_0 = _mm256_add_epi16(acc16_0, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(b0, 4), mask_0f), vx1));

                const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + boff));
                acc16_1 = _mm256_add_epi16(acc16_1, _mm256_maddubs_epi16(_mm256_and_si256(b1, mask_0f), vx0));
                acc16_1 = _mm256_add_epi16(acc16_1, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(b1, 4), mask_0f), vx1));

                const __m256i b2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2 + boff));
                acc16_2 = _mm256_add_epi16(acc16_2, _mm256_maddubs_epi16(_mm256_and_si256(b2, mask_0f), vx0));
                acc16_2 = _mm256_add_epi16(acc16_2, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(b2, 4), mask_0f), vx1));

                const __m256i b3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w3 + boff));
                acc16_3 = _mm256_add_epi16(acc16_3, _mm256_maddubs_epi16(_mm256_and_si256(b3, mask_0f), vx0));
                acc16_3 = _mm256_add_epi16(acc16_3, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(b3, 4), mask_0f), vx1));
            }

            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(acc16_0, ones_16));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(acc16_1, ones_16));
            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(acc16_2, ones_16));
            a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(acc16_3, ones_16));
        }

        int32_t s0 = hsum256_epi32(a0) - bias_corr;
        int32_t s1 = hsum256_epi32(a1) - bias_corr;
        int32_t s2 = hsum256_epi32(a2) - bias_corr;
        int32_t s3 = hsum256_epi32(a3) - bias_corr;

        if (rem > 0) {
            const int boff = full_cols >> 1;
            for (int j = 0; j < rem_half; ++j) {
                const int32_t ql = static_cast<int32_t>(q_x[full_cols + j]);
                const int32_t qh = static_cast<int32_t>(q_x[full_cols + rem_half + j]);
                const uint8_t b0 = w0[boff + j];
                const uint8_t b1 = w1[boff + j];
                const uint8_t b2 = w2[boff + j];
                const uint8_t b3 = w3[boff + j];
                s0 += static_cast<int32_t>(b0 & 0x0Fu) * ql + static_cast<int32_t>((b0 >> 4) & 0x0Fu) * qh;
                s1 += static_cast<int32_t>(b1 & 0x0Fu) * ql + static_cast<int32_t>((b1 >> 4) & 0x0Fu) * qh;
                s2 += static_cast<int32_t>(b2 & 0x0Fu) * ql + static_cast<int32_t>((b2 >> 4) & 0x0Fu) * qh;
                s3 += static_cast<int32_t>(b3 & 0x0Fu) * ql + static_cast<int32_t>((b3 >> 4) & 0x0Fu) * qh;
            }
        }

        y[r] = static_cast<float>(s0) * (scale_x * W_scales[r]);
        y[r + 1] = static_cast<float>(s1) * (scale_x * W_scales[r + 1]);
        y[r + 2] = static_cast<float>(s2) * (scale_x * W_scales[r + 2]);
        y[r + 3] = static_cast<float>(s3) * (scale_x * W_scales[r + 3]);
    }

    for (; r < row_end; ++r) {
        const uint8_t* wr = W_q4 + static_cast<size_t>(r) * packed_cols;
        __m256i acc = _mm256_setzero_si256();
        for (int c0 = 0; c0 < full_cols; c0 += 256) {
            const int c_end = std::min(c0 + 256, full_cols);
            __m256i acc16 = _mm256_setzero_si256();
            for (int c = c0; c < c_end; c += 64) {
                const __m256i vx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_x + c));
                const __m256i vx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_x + c + 32));
                const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr + (c >> 1)));
                acc16 = _mm256_add_epi16(acc16, _mm256_maddubs_epi16(_mm256_and_si256(b, mask_0f), vx0));
                acc16 = _mm256_add_epi16(acc16, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(b, 4), mask_0f), vx1));
            }
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(acc16, ones_16));
        }
        int32_t s = hsum256_epi32(acc) - bias_corr;
        if (rem > 0) {
            const int boff = full_cols >> 1;
            for (int j = 0; j < rem_half; ++j) {
                const uint8_t b = wr[boff + j];
                s += static_cast<int32_t>(b & 0x0Fu) * static_cast<int32_t>(q_x[full_cols + j]) +
                     static_cast<int32_t>((b >> 4) & 0x0Fu) * static_cast<int32_t>(q_x[full_cols + rem_half + j]);
            }
        }
        y[r] = static_cast<float>(s) * (scale_x * W_scales[r]);
    }
}

void gla_head_step_avx2(
    float* state, const float* q_h, const float* k_h, const float* v_h,
    float alpha, float* y_h, int hd) {
    // Optimized for hd == 64 (8 x YMM vectors fit completely in YMM0..YMM7!)
    if (hd == 64) {
        __m256 y0 = _mm256_setzero_ps(), y1 = _mm256_setzero_ps();
        __m256 y2 = _mm256_setzero_ps(), y3 = _mm256_setzero_ps();
        __m256 y4 = _mm256_setzero_ps(), y5 = _mm256_setzero_ps();
        __m256 y6 = _mm256_setzero_ps(), y7 = _mm256_setzero_ps();

        const __m256 v0 = _mm256_loadu_ps(v_h + 0);
        const __m256 v1 = _mm256_loadu_ps(v_h + 8);
        const __m256 v2 = _mm256_loadu_ps(v_h + 16);
        const __m256 v3 = _mm256_loadu_ps(v_h + 24);
        const __m256 v4 = _mm256_loadu_ps(v_h + 32);
        const __m256 v5 = _mm256_loadu_ps(v_h + 40);
        const __m256 v6 = _mm256_loadu_ps(v_h + 48);
        const __m256 v7 = _mm256_loadu_ps(v_h + 56);
        const __m256 valpha = _mm256_set1_ps(alpha);

        for (int m = 0; m < 64; ++m) {
            float* sr = state + m * 64;
            const __m256 vkm = _mm256_set1_ps(k_h[m]);
            const __m256 vqm = _mm256_set1_ps(q_h[m]);

            __m256 s0 = _mm256_fmadd_ps(valpha, _mm256_loadu_ps(sr + 0), _mm256_mul_ps(vkm, v0));
            __m256 s1 = _mm256_fmadd_ps(valpha, _mm256_loadu_ps(sr + 8), _mm256_mul_ps(vkm, v1));
            __m256 s2 = _mm256_fmadd_ps(valpha, _mm256_loadu_ps(sr + 16), _mm256_mul_ps(vkm, v2));
            __m256 s3 = _mm256_fmadd_ps(valpha, _mm256_loadu_ps(sr + 24), _mm256_mul_ps(vkm, v3));
            __m256 s4 = _mm256_fmadd_ps(valpha, _mm256_loadu_ps(sr + 32), _mm256_mul_ps(vkm, v4));
            __m256 s5 = _mm256_fmadd_ps(valpha, _mm256_loadu_ps(sr + 40), _mm256_mul_ps(vkm, v5));
            __m256 s6 = _mm256_fmadd_ps(valpha, _mm256_loadu_ps(sr + 48), _mm256_mul_ps(vkm, v6));
            __m256 s7 = _mm256_fmadd_ps(valpha, _mm256_loadu_ps(sr + 56), _mm256_mul_ps(vkm, v7));

            _mm256_storeu_ps(sr + 0, s0);
            _mm256_storeu_ps(sr + 8, s1);
            _mm256_storeu_ps(sr + 16, s2);
            _mm256_storeu_ps(sr + 24, s3);
            _mm256_storeu_ps(sr + 32, s4);
            _mm256_storeu_ps(sr + 40, s5);
            _mm256_storeu_ps(sr + 48, s6);
            _mm256_storeu_ps(sr + 56, s7);

            y0 = _mm256_fmadd_ps(vqm, s0, y0);
            y1 = _mm256_fmadd_ps(vqm, s1, y1);
            y2 = _mm256_fmadd_ps(vqm, s2, y2);
            y3 = _mm256_fmadd_ps(vqm, s3, y3);
            y4 = _mm256_fmadd_ps(vqm, s4, y4);
            y5 = _mm256_fmadd_ps(vqm, s5, y5);
            y6 = _mm256_fmadd_ps(vqm, s6, y6);
            y7 = _mm256_fmadd_ps(vqm, s7, y7);
        }

        _mm256_storeu_ps(y_h + 0, y0);
        _mm256_storeu_ps(y_h + 8, y1);
        _mm256_storeu_ps(y_h + 16, y2);
        _mm256_storeu_ps(y_h + 24, y3);
        _mm256_storeu_ps(y_h + 32, y4);
        _mm256_storeu_ps(y_h + 40, y5);
        _mm256_storeu_ps(y_h + 48, y6);
        _mm256_storeu_ps(y_h + 56, y7);
        return;
    }
    gla_head_step_scalar(state, q_h, k_h, v_h, alpha, y_h, hd);
}

void pkm_gather_int8_avx2(
    const int8_t* values_q, const float* values_scales,
    const int32_t* slot_indices, const float* slot_weights,
    int top_k, int d_model, float gate, float* x_inout) {
    for (int k = 0; k < top_k; ++k) {
        int32_t idx = slot_indices[k];
        if (k + 1 < top_k) {
            const char* next_row = reinterpret_cast<const char*>(
                values_q + static_cast<size_t>(slot_indices[k + 1]) * d_model);
            for (int off = 0; off < d_model; off += 64) {
                _mm_prefetch(next_row + off, _MM_HINT_T0);
            }
        }
        const float coeff = gate * slot_weights[k] * values_scales[idx];
        const __m256 vcoeff = _mm256_set1_ps(coeff);
        const int8_t* row = values_q + static_cast<size_t>(idx) * d_model;
        int d = 0;
        for (; d + 8 <= d_model; d += 8) {
            __m128i b8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(row + d));
            __m256i i32 = _mm256_cvtepi8_epi32(b8);
            __m256 vf = _mm256_cvtepi32_ps(i32);
            __m256 cur = _mm256_loadu_ps(x_inout + d);
            _mm256_storeu_ps(x_inout + d, _mm256_fmadd_ps(vcoeff, vf, cur));
        }
        for (; d < d_model; ++d) {
            x_inout[d] += coeff * static_cast<float>(row[d]);
        }
    }
}

}  // namespace tritline
