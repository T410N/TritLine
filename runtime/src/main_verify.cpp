#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "hal.hpp"
#include "kernels.hpp"
#include "model.hpp"
#include "tokenizer.hpp"

using namespace tritline;

namespace {

bool verify_standalone_kernels() {
    std::cout << "=== 1. Standalone AVX2 LUT vs Scalar Exact Integer Parity ===\n";
    std::mt19937 rng(2026);
    std::uniform_int_distribution<int> trit_dist(-1, 1);
    std::uniform_real_distribution<float> act_dist(-2.5f, 2.5f);

    // A. Test 2-Trit / Nibble (Tier 0 Spine shapes: [256, 768] and [768, 256])
    for (auto [N, K] : std::vector<std::pair<int, int>>{{256, 768}, {768, 256}, {48, 300}}) {
        std::vector<int8_t> trits(static_cast<size_t>(N) * K);
        for (auto& v : trits) v = static_cast<int8_t>(trit_dist(rng));

        Packed2TritMatrix mat;
        repack_2trit_nibble(trits.data(), N, K, 0.037f, mat, true);

        std::vector<float> x(K);
        for (auto& v : x) v = act_dist(rng);

        std::vector<int8_t> q_s(K), q_a(K);
        float sc_s = quantize_act_int8_scalar(x.data(), q_s.data(), K, K);
        float sc_a = quantize_act_int8_avx2(x.data(), q_a.data(), K, K);
        if (q_s != q_a || std::fabs(sc_s - sc_a) > 1e-7f) {
            std::cerr << "[FAIL] quantize_act_int8 mismatch on 2-Trit K=" << K << "\n";
            return false;
        }

        std::vector<LutGroupBytes> luts(mat.groups);
        build_lut_2trit(q_a.data(), mat.groups, luts.data());

        std::vector<int32_t> i_s(N), i_a(N);
        gemv_2trit_int32_scalar(mat, q_s.data(), i_s.data(), 0, N);
        gemv_2trit_int32_avx2(mat, luts.data(), i_a.data(), 0, N);

        int32_t max_i_diff = 0;
        for (int r = 0; r < N; ++r) {
            max_i_diff = std::max(max_i_diff, std::abs(i_s[r] - i_a[r]));
        }

        std::vector<float> y_s(N), y_a(N);
        gemv_2trit_fp32_scalar(mat, q_s.data(), sc_s, y_s.data(), 0, N);
        gemv_2trit_fp32_avx2(mat, luts.data(), sc_a, y_a.data(), 0, N);
        float max_f_diff = 0.0f;
        for (int r = 0; r < N; ++r) max_f_diff = std::max(max_f_diff, std::fabs(y_s[r] - y_a[r]));

        std::cout << "  [2-Trit Nibble] (" << N << "x" << K << ") max_int32_diff=" << max_i_diff
                  << " max_fp32_diff=" << std::scientific << max_f_diff << std::defaultfloat << "\n";
        if (max_i_diff != 0 || max_f_diff > 1e-5f) return false;
    }

    // B. Test 3-Trit Sign-Sym SoA (including K=128 -> 129 padded w_down & >64 group flush!)
    for (auto [N, K] : std::vector<std::pair<int, int>>{{768, 768}, {128, 768}, {768, 128}, {256, 768}, {48, 400}}) {
        std::vector<int8_t> trits(static_cast<size_t>(N) * K);
        for (auto& v : trits) v = static_cast<int8_t>(trit_dist(rng));

        Packed3TritMatrix mat;
        repack_3trit_soa(trits.data(), N, K, 0.041f, mat, true);

        std::vector<float> x(K);
        for (auto& v : x) v = act_dist(rng);

        std::vector<int8_t> q_s(mat.cols_padded), q_a(mat.cols_padded);
        float sc_s = quantize_act_int8_scalar(x.data(), q_s.data(), K, mat.cols_padded);
        float sc_a = quantize_act_int8_avx2(x.data(), q_a.data(), K, mat.cols_padded);
        if (q_s != q_a) {
            std::cerr << "[FAIL] quantize_act_int8 mismatch on 3-Trit K=" << K << "\n";
            return false;
        }

        std::vector<LutGroupBytes> luts(mat.groups);
        build_lut_3trit(q_a.data(), mat.groups, luts.data());

        std::vector<int32_t> i_s(N), i_a(N);
        gemv_3trit_int32_scalar(mat, q_s.data(), i_s.data(), 0, N);
        gemv_3trit_int32_avx2(mat, luts.data(), i_a.data(), 0, N);

        int32_t max_i_diff = 0;
        for (int r = 0; r < N; ++r) {
            max_i_diff = std::max(max_i_diff, std::abs(i_s[r] - i_a[r]));
        }

        std::vector<float> y_s(N), y_a(N);
        gemv_3trit_fp32_scalar(mat, q_s.data(), sc_s, y_s.data(), 0, N);
        gemv_3trit_fp32_avx2(mat, luts.data(), sc_a, y_a.data(), 0, N);
        float max_f_diff = 0.0f;
        for (int r = 0; r < N; ++r) max_f_diff = std::max(max_f_diff, std::fabs(y_s[r] - y_a[r]));

        std::cout << "  [3-Trit SoA   ] (" << N << "x" << K << ", pad=" << mat.cols_padded
                  << ", G=" << mat.groups << ") max_int32_diff=" << max_i_diff
                  << " max_fp32_diff=" << std::scientific << max_f_diff << std::defaultfloat << "\n";
        if (max_i_diff != 0 || max_f_diff > 1e-5f) return false;
    }

    // C. Test INT8 rowwise GEMV (lm_head INT8 path)
    {
        const int N = 256, K = 768;
        std::uniform_int_distribution<int> i8_dist(-127, 127);
        std::vector<int8_t> W(N * K), qx(K);
        std::vector<float> ws(N, 0.013f);
        for (auto& v : W) v = static_cast<int8_t>(i8_dist(rng));
        for (auto& v : qx) v = static_cast<int8_t>(i8_dist(rng));
        std::vector<float> ys(N), ya(N);
        gemv_int8_rowwise_scalar(W.data(), ws.data(), qx.data(), 0.02f, ys.data(), K, 0, N);
        gemv_int8_rowwise_avx2(W.data(), ws.data(), qx.data(), 0.02f, ya.data(), K, 0, N);
        float md = 0.0f;
        for (int r = 0; r < N; ++r) md = std::max(md, std::fabs(ys[r] - ya[r]));
        std::cout << "  [INT8 Rowwise ] (" << N << "x" << K << ") max_fp32_diff="
                  << std::scientific << md << std::defaultfloat << "\n";
        if (md > 1e-5f) return false;
    }

    // C2. Test INT4 Symmetric Per-Row GEMV (Hot-4K 4096x2048, Hot-3072 3072x2048, + tail K=100; full [-8, 7])
    for (auto [N, K] : std::vector<std::pair<int, int>>{{4096, 2048}, {3072, 2048}, {256, 768}, {48, 100}}) {
        std::uniform_int_distribution<int> i4_dist(-8, 7);
        std::uniform_int_distribution<int> i8_dist(-127, 127);
        const int packed_cols = K / 2;
        const int full_cols = (K / 64) * 64;
        const int rem = K - full_cols;
        const int rem_half = rem / 2;

        std::vector<int8_t> W_raw(static_cast<size_t>(N) * K);
        for (auto& v : W_raw) v = static_cast<int8_t>(i4_dist(rng));
        // Explicitly exercise boundary values -8 and +7 on row 0
        W_raw[0] = -8;
        W_raw[1] = 7;
        W_raw[K - 1] = -8;

        std::vector<uint8_t> W_packed(static_cast<size_t>(N) * packed_cols, 0);
        for (int r = 0; r < N; ++r) {
            const int8_t* src = W_raw.data() + static_cast<size_t>(r) * K;
            uint8_t* dst = W_packed.data() + static_cast<size_t>(r) * packed_cols;
            for (int c = 0; c < full_cols; c += 64) {
                uint8_t* blk = dst + (c / 2);
                for (int j = 0; j < 32; ++j) {
                    uint8_t u_lo = static_cast<uint8_t>(src[c + j] + 8);
                    uint8_t u_hi = static_cast<uint8_t>(src[c + 32 + j] + 8);
                    blk[j] = static_cast<uint8_t>((u_lo & 0x0Fu) | ((u_hi & 0x0Fu) << 4));
                }
            }
            if (rem > 0) {
                uint8_t* blk = dst + (full_cols / 2);
                for (int j = 0; j < rem_half; ++j) {
                    uint8_t u_lo = static_cast<uint8_t>(src[full_cols + j] + 8);
                    uint8_t u_hi = static_cast<uint8_t>(src[full_cols + rem_half + j] + 8);
                    blk[j] = static_cast<uint8_t>((u_lo & 0x0Fu) | ((u_hi & 0x0Fu) << 4));
                }
            }
        }

        std::vector<int8_t> qx(K);
        for (auto& v : qx) v = static_cast<int8_t>(i8_dist(rng));
        std::vector<float> ws(N);
        for (int r = 0; r < N; ++r) ws[r] = 0.011f + 0.0007f * static_cast<float>(r % 19);

        std::vector<float> ys(N), ya(N);
        gemv_int4_rowwise_scalar(W_packed.data(), ws.data(), qx.data(), 0.023f, ys.data(), K, 0, N);
        gemv_int4_rowwise_avx2(W_packed.data(), ws.data(), qx.data(), 0.023f, ya.data(), K, 0, N);

        // Also cross-check against direct unpacked [-8, 7] reference dot product
        float md_avx = 0.0f;
        float md_raw = 0.0f;
        for (int r = 0; r < N; ++r) {
            md_avx = std::max(md_avx, std::fabs(ys[r] - ya[r]));
            int32_t ref_acc = 0;
            const int8_t* wr = W_raw.data() + static_cast<size_t>(r) * K;
            for (int c = 0; c < K; ++c) ref_acc += static_cast<int32_t>(wr[c]) * static_cast<int32_t>(qx[c]);
            float y_ref = static_cast<float>(ref_acc) * (0.023f * ws[r]);
            md_raw = std::max(md_raw, std::fabs(ya[r] - y_ref));
        }
        std::cout << "  [INT4 Rowwise ] (" << N << "x" << K << ") max_fp32_diff="
                  << std::scientific << md_avx << " (vs raw=" << md_raw << ")" << std::defaultfloat << "\n";
        if (md_avx >= 1e-4f || md_raw >= 1e-4f) return false;
    }

    // D. Test v0.3 Per-Head QK-Norm RMSNorm (EXAONE 32x64/8x64, Qwen3 16x128/8x128, Mini 4x32)
    for (auto [NH, HD] : std::vector<std::pair<int, int>>{{32, 64}, {8, 64}, {16, 128}, {8, 128}, {4, 32}}) {
        std::vector<float> xs(NH * HD), xa(NH * HD), w(HD);
        for (auto& v : xs) v = act_dist(rng);
        for (auto& v : w) v = 0.5f + 0.5f * std::fabs(act_dist(rng));
        xa = xs;
        rmsnorm_heads_scalar(xs.data(), w.data(), NH, HD, 1e-5f);
        rmsnorm_heads_avx2(xa.data(), w.data(), NH, HD, 1e-5f);
        float md = 0.0f;
        for (int i = 0; i < NH * HD; ++i) md = std::max(md, std::fabs(xs[i] - xa[i]));
        std::cout << "  [QK-Norm Heads] (" << NH << "x" << HD << ") max_fp32_diff="
                  << std::scientific << md << std::defaultfloat << "\n";
        if (md > 1e-5f) return false;
    }

    // E. Test v0.3 262,144-Slot (512^2 x 2048 = 512 MiB) INT8 PKM Gather with High Indices
    {
        constexpr size_t N_SLOTS = 262144;
        constexpr int D_PKM = 2048;
        constexpr int TOP_K = 32;
        std::vector<int8_t> table(N_SLOTS * D_PKM, 0);
        std::vector<float> scales(N_SLOTS, 1e-5f / 127.0f);
        std::uniform_int_distribution<int> i8_dist(-127, 127);
        std::vector<int32_t> slot_idx(TOP_K);
        std::vector<float> slot_w(TOP_K, 1.0f / static_cast<float>(TOP_K));
        for (int k = 0; k < TOP_K; ++k) {
            // Exercise low, mid, and high (>200,000 up to 262,143) slot offsets for 64-bit safety
            int32_t idx = (k == 0) ? 0 : (k == TOP_K - 1 ? 262143 : (180000 + k * 2503));
            slot_idx[k] = idx;
            scales[idx] = 0.015f + 0.001f * static_cast<float>(k % 7);
            int8_t* row = table.data() + static_cast<size_t>(idx) * D_PKM;
            for (int d = 0; d < D_PKM; ++d) row[d] = static_cast<int8_t>(i8_dist(rng));
        }
        std::vector<float> xs(D_PKM, 0.25f), xa(D_PKM, 0.25f);
        pkm_gather_int8_scalar(table.data(), scales.data(), slot_idx.data(), slot_w.data(), TOP_K, D_PKM, 1.0f, xs.data());
        pkm_gather_int8_avx2(table.data(), scales.data(), slot_idx.data(), slot_w.data(), TOP_K, D_PKM, 1.0f, xa.data());
        float md = 0.0f;
        for (int d = 0; d < D_PKM; ++d) md = std::max(md, std::fabs(xs[d] - xa[d]));
        std::cout << "  [PKM 262K INT8] (262144x2048, top32) max_fp32_diff="
                  << std::scientific << md << std::defaultfloat << "\n";
        if (md > 1e-5f) return false;
    }

    // F. Test v0.3 Hot-4K Softmax Confidence Helper (Scalar vs AVX2)
    {
        constexpr int V_HOT = 4096;
        std::vector<float> hl(V_HOT);
        for (auto& v : hl) v = act_dist(rng);
        hl[137] = 14.5f;  // Strong confident peak
        int32_t bs = -1, ba = -1;
        float cs = hot_softmax_confidence_scalar(hl.data(), V_HOT, &bs);
        float ca = hot_softmax_confidence_avx2(hl.data(), V_HOT, &ba);
        float cd = std::fabs(cs - ca);
        std::cout << "  [TwoStage Conf] (Hot=4096) conf=" << std::fixed << std::setprecision(4) << ca
                  << " best=" << ba << " diff=" << std::scientific << cd << std::defaultfloat << "\n";
        if (bs != ba || bs != 137 || cd > 1e-6f || ca < 0.90f) return false;
    }

    std::cout << "[PASS] All standalone AVX2 LUT & v0.3 kernels achieved exact parity!\n\n";
    return true;
}

struct GoldenFixture {
    uint32_t seq_len = 0;
    uint32_t n_layers = 0;
    uint32_t d_model = 0;
    uint32_t vocab_size = 0;
    std::vector<int32_t> token_ids;
    std::vector<std::vector<float>> layer_hiddens;  // [seq_len][n_layers * d_model]
    std::vector<std::vector<float>> logits;         // [seq_len][vocab_size]
};

bool load_golden(const std::string& path, GoldenFixture& g) {
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) {
        std::cerr << "Failed to open golden fixture: " << path << "\n";
        return false;
    }
    char magic[8];
    f.read(magic, 8);
    if (std::memcmp(magic, "GOLD0002", 8) != 0) {
        std::cerr << "Bad golden magic in: " << path << "\n";
        return false;
    }
    f.read(reinterpret_cast<char*>(&g.seq_len), 4);
    f.read(reinterpret_cast<char*>(&g.n_layers), 4);
    f.read(reinterpret_cast<char*>(&g.d_model), 4);
    f.read(reinterpret_cast<char*>(&g.vocab_size), 4);

    g.token_ids.resize(g.seq_len);
    f.read(reinterpret_cast<char*>(g.token_ids.data()), static_cast<std::streamsize>(g.seq_len * 4));

    g.layer_hiddens.resize(g.seq_len);
    g.logits.resize(g.seq_len);
    for (uint32_t t = 0; t < g.seq_len; ++t) {
        g.layer_hiddens[t].resize(static_cast<size_t>(g.n_layers) * g.d_model);
        g.logits[t].resize(g.vocab_size);
        f.read(reinterpret_cast<char*>(g.layer_hiddens[t].data()),
               static_cast<std::streamsize>(g.layer_hiddens[t].size() * sizeof(float)));
        f.read(reinterpret_cast<char*>(g.logits[t].data()),
               static_cast<std::streamsize>(g.logits[t].size() * sizeof(float)));
    }
    return f.good();
}

bool verify_model_backend(
    MiniCoreEngine& engine,
    const GoldenFixture& golden,
    AsymmetricThreadPool& pool,
    KernelBackend backend,
    const std::string& label,
    bool verbose_layers = false) {
    std::cout << "=== 2. End-to-End " << golden.seq_len << "-Token PyTorch Parity (" << label << ") ===\n";
    engine.reset_state();

    std::vector<float> logits(golden.vocab_size);
    std::vector<float> hiddens(static_cast<size_t>(golden.n_layers) * golden.d_model);

    float global_max_logit_diff = 0.0f;
    float global_max_hidden_diff = 0.0f;
    int argmax_matches = 0;

    for (uint32_t t = 0; t < golden.seq_len; ++t) {
        engine.step(
            golden.token_ids[t],
            pool,
            backend,
            PrefetchMode::NONE,
            LMHeadMode::FP32,
            logits.data(),
            hiddens.data());

        float max_h_diff = 0.0f;
        int worst_layer = 0;
        for (uint32_t l = 0; l < golden.n_layers; ++l) {
            float ld = 0.0f;
            for (uint32_t d = 0; d < golden.d_model; ++d) {
                size_t idx = static_cast<size_t>(l) * golden.d_model + d;
                ld = std::max(ld, std::fabs(hiddens[idx] - golden.layer_hiddens[t][idx]));
            }
            if (verbose_layers && t == 0) {
                std::cout << "    [L" << std::setw(2) << l << "] max_diff="
                          << std::scientific << std::setprecision(3) << ld << std::defaultfloat << "\n";
            }
            if (ld > max_h_diff) {
                max_h_diff = ld;
                worst_layer = static_cast<int>(l);
            }
        }

        float max_l_diff = 0.0f;
        for (uint32_t v = 0; v < golden.vocab_size; ++v) {
            max_l_diff = std::max(max_l_diff, std::fabs(logits[v] - golden.logits[t][v]));
        }

        int pred_cpp = static_cast<int>(std::max_element(logits.begin(), logits.end()) - logits.begin());
        int pred_pt = static_cast<int>(
            std::max_element(golden.logits[t].begin(), golden.logits[t].end()) - golden.logits[t].begin());
        if (pred_cpp == pred_pt) ++argmax_matches;

        global_max_hidden_diff = std::max(global_max_hidden_diff, max_h_diff);
        global_max_logit_diff = std::max(global_max_logit_diff, max_l_diff);

        std::cout << "  tok[" << t << "]=" << std::setw(5) << golden.token_ids[t]
                  << " | max_hidden_diff=" << std::scientific << std::setprecision(3) << max_h_diff
                  << " (L" << worst_layer << ")"
                  << " | max_logit_diff=" << max_l_diff
                  << " | argmax cpp=" << pred_cpp << " vs pt=" << pred_pt
                  << (pred_cpp == pred_pt ? " [OK]" : " [MISMATCH]")
                  << std::defaultfloat << "\n";
    }

    bool ok = (global_max_logit_diff < 1e-3f) && (argmax_matches == static_cast<int>(golden.seq_len));
    std::cout << "[" << (ok ? "PASS" : "FAIL") << "] " << label
              << ": global_max_hidden_diff=" << std::scientific << global_max_hidden_diff
              << ", global_max_logit_diff=" << global_max_logit_diff
              << ", argmax=" << argmax_matches << "/" << golden.seq_len
              << std::defaultfloat << "\n\n";
    return ok;
}

bool verify_two_stage_lm_head(
    MiniCoreEngine& engine,
    const GoldenFixture& golden,
    AsymmetricThreadPool& pool) {
    const auto& c = engine.cfg();
    if (c.hot_vocab_size == 0) return true;
    const int V = static_cast<int>(c.vocab_size);
    const int V_hot = std::min(static_cast<int>(c.hot_vocab_size), V);
    std::cout << "=== 3. v0.3 TwoStageLMHead Confidence Early-Exit Verification (Hot=" << V_hot
              << "/" << V << ", thresh=" << std::fixed << std::setprecision(2) << c.hot_conf_threshold
              << std::defaultfloat << ") ===\n";

    std::vector<float> logits(V, 0.0f);

    // 3a. Forced Early-Exit (thresh=0.0): must skip Cold partition and match Hot slice of golden!
    engine.reset_state();
    float max_hot_diff = 0.0f;
    for (uint32_t t = 0; t < golden.seq_len; ++t) {
        std::fill(logits.begin() + V_hot, logits.end(), -9999.0f);
        TwoStageLMStats st{};
        engine.step(
            golden.token_ids[t], pool, KernelBackend::AVX2, PrefetchMode::NONE,
            LMHeadMode::FP32_TWO_STAGE, logits.data(), nullptr, nullptr,
            V_hot, /*conf_threshold=*/0.0f, &st);
        if (!st.early_exit || st.cold_computed) {
            std::cerr << "[FAIL] Expected early_exit at thresh=0.0 on tok " << t << "\n";
            return false;
        }
        // Cold sentinel must remain untouched (proves Cold GEMV was completely skipped!)
        if (V_hot < V && logits[V_hot] != -9999.0f) {
            std::cerr << "[FAIL] Cold buffer modified during early exit!\n";
            return false;
        }
        for (int v = 0; v < V_hot; ++v) {
            max_hot_diff = std::max(max_hot_diff, std::fabs(logits[v] - golden.logits[t][v]));
        }
    }

    // 3b. Forced Cold Fallback (thresh=1.01): must compute Cold partition & match full golden < 1e-3!
    engine.reset_state();
    float max_full_diff = 0.0f;
    int full_argmax_ok = 0;
    for (uint32_t t = 0; t < golden.seq_len; ++t) {
        TwoStageLMStats st{};
        engine.step(
            golden.token_ids[t], pool, KernelBackend::AVX2, PrefetchMode::NONE,
            LMHeadMode::FP32_TWO_STAGE, logits.data(), nullptr, nullptr,
            V_hot, /*conf_threshold=*/1.01f, &st);
        if (V_hot < V && (st.early_exit || !st.cold_computed)) {
            std::cerr << "[FAIL] Expected Cold fallback at thresh=1.01 on tok " << t << "\n";
            return false;
        }
        for (int v = 0; v < V; ++v) {
            max_full_diff = std::max(max_full_diff, std::fabs(logits[v] - golden.logits[t][v]));
        }
        int pred_pt = static_cast<int>(
            std::max_element(golden.logits[t].begin(), golden.logits[t].end()) - golden.logits[t].begin());
        if (st.predicted_token == pred_pt) ++full_argmax_ok;
    }

    // 3c. Model's real threshold (FP32_TWO_STAGE + INT8_TWO_STAGE) vs PyTorch golden confidence decision
    engine.reset_state();
    int real_exits_fp32 = 0, real_exits_int8 = 0, decision_matches = 0;
    for (uint32_t t = 0; t < golden.seq_len; ++t) {
        TwoStageLMStats st_fp{};
        engine.step(
            golden.token_ids[t], pool, KernelBackend::AVX2, PrefetchMode::NONE,
            LMHeadMode::FP32_TWO_STAGE, logits.data(), nullptr, nullptr,
            V_hot, c.hot_conf_threshold, &st_fp);
        if (st_fp.early_exit) ++real_exits_fp32;

        // Compare against PyTorch golden Hot confidence decision
        int32_t pt_hot_best = 0;
        float pt_hot_conf = hot_softmax_confidence_scalar(golden.logits[t].data(), V_hot, &pt_hot_best);
        bool pt_exit = (V_hot >= V) || (pt_hot_conf >= c.hot_conf_threshold);
        if (st_fp.early_exit == pt_exit) ++decision_matches;
    }
    engine.reset_state();
    for (uint32_t t = 0; t < golden.seq_len; ++t) {
        TwoStageLMStats st_i8{};
        engine.step(
            golden.token_ids[t], pool, KernelBackend::AVX2, PrefetchMode::NONE,
            LMHeadMode::INT8_TWO_STAGE, logits.data(), nullptr, nullptr,
            V_hot, c.hot_conf_threshold, &st_i8);
        if (st_i8.early_exit) ++real_exits_int8;
    }

    bool ok = (max_hot_diff < 1e-3f) && (max_full_diff < 1e-3f) &&
              (full_argmax_ok == static_cast<int>(golden.seq_len)) &&
              (decision_matches == static_cast<int>(golden.seq_len));

    // 3d. M2 INT4_HOT_INT8_COLD 2-Stage lm_head verification (Scalar vs AVX2 < 1e-4, Cold skip & fallback)
    bool ok_int4 = true;
    if (engine.has_hot_int4_lm_head()) {
        std::vector<float> logits_s(V, 0.0f), logits_a(V, 0.0f), logits_i8(V, 0.0f);
        float max_i4_hot_diff = 0.0f;
        float max_i4_full_diff = 0.0f;
        float max_cold_vs_i8_diff = 0.0f;
        int i4_live_match = 0;
        int i4_exits = 0;

        // 3d-i. Forced Early-Exit (thresh=0.0): Cold untouched + Scalar vs AVX2 < 1e-4
        engine.reset_state();
        for (uint32_t t = 0; t < golden.seq_len; ++t) {
            std::fill(logits_s.begin() + V_hot, logits_s.end(), -8888.0f);
            TwoStageLMStats st_s{};
            engine.step(golden.token_ids[t], pool, KernelBackend::SCALAR, PrefetchMode::NONE,
                        LMHeadMode::INT4_HOT_INT8_COLD, logits_s.data(), nullptr, nullptr,
                        V_hot, /*conf_threshold=*/0.0f, &st_s);
            if (!st_s.early_exit || st_s.cold_computed || (V_hot < V && logits_s[V_hot] != -8888.0f)) {
                ok_int4 = false;
            }
        }
        engine.reset_state();
        for (uint32_t t = 0; t < golden.seq_len; ++t) {
            std::fill(logits_s.begin() + V_hot, logits_s.end(), -8888.0f);
            std::fill(logits_a.begin() + V_hot, logits_a.end(), -8888.0f);
            TwoStageLMStats st_a{};
            engine.step(golden.token_ids[t], pool, KernelBackend::AVX2, PrefetchMode::NONE,
                        LMHeadMode::INT4_HOT_INT8_COLD, logits_a.data(), nullptr, nullptr,
                        V_hot, /*conf_threshold=*/0.0f, &st_a);
            if (!st_a.early_exit || st_a.cold_computed || (V_hot < V && logits_a[V_hot] != -8888.0f)) {
                ok_int4 = false;
            }
        }

        // Compare Scalar vs AVX2 step-by-step on Forced Early-Exit (thresh=0.0) and Forced Cold Fallback (thresh=1.01)
        std::vector<std::vector<float>> sc_hot(golden.seq_len, std::vector<float>(V, 0.0f));
        engine.reset_state();
        for (uint32_t t = 0; t < golden.seq_len; ++t) {
            engine.step(golden.token_ids[t], pool, KernelBackend::SCALAR, PrefetchMode::NONE,
                        LMHeadMode::INT4_HOT_INT8_COLD, sc_hot[t].data(), nullptr, nullptr,
                        V_hot, 0.0f, nullptr);
        }
        engine.reset_state();
        for (uint32_t t = 0; t < golden.seq_len; ++t) {
            engine.step(golden.token_ids[t], pool, KernelBackend::AVX2, PrefetchMode::NONE,
                        LMHeadMode::INT4_HOT_INT8_COLD, logits_a.data(), nullptr, nullptr,
                        V_hot, 0.0f, nullptr);
            for (int v = 0; v < V_hot; ++v) {
                max_i4_hot_diff = std::max(max_i4_hot_diff, std::fabs(logits_a[v] - sc_hot[t][v]));
            }
        }

        std::vector<std::vector<float>> sc_full(golden.seq_len, std::vector<float>(V, 0.0f));
        std::vector<std::vector<float>> i8_full(golden.seq_len, std::vector<float>(V, 0.0f));
        engine.reset_state();
        for (uint32_t t = 0; t < golden.seq_len; ++t) {
            engine.step(golden.token_ids[t], pool, KernelBackend::SCALAR, PrefetchMode::NONE,
                        LMHeadMode::INT4_HOT_INT8_COLD, sc_full[t].data(), nullptr, nullptr,
                        V_hot, 1.01f, nullptr);
        }
        engine.reset_state();
        for (uint32_t t = 0; t < golden.seq_len; ++t) {
            engine.step(golden.token_ids[t], pool, KernelBackend::AVX2, PrefetchMode::NONE,
                        LMHeadMode::INT8_TWO_STAGE, i8_full[t].data(), nullptr, nullptr,
                        V_hot, 1.01f, nullptr);
        }
        engine.reset_state();
        for (uint32_t t = 0; t < golden.seq_len; ++t) {
            TwoStageLMStats st_a{};
            engine.step(golden.token_ids[t], pool, KernelBackend::AVX2, PrefetchMode::NONE,
                        LMHeadMode::INT4_HOT_INT8_COLD, logits_a.data(), nullptr, nullptr,
                        V_hot, 1.01f, &st_a);
            if (V_hot < V && (st_a.early_exit || !st_a.cold_computed)) ok_int4 = false;
            for (int v = 0; v < V; ++v) {
                max_i4_full_diff = std::max(max_i4_full_diff, std::fabs(logits_a[v] - sc_full[t][v]));
            }
            for (int v = V_hot; v < V; ++v) {
                max_cold_vs_i8_diff = std::max(max_cold_vs_i8_diff, std::fabs(logits_a[v] - i8_full[t][v]));
            }
        }

        // 3d-iii. Live threshold: Scalar vs AVX2 decision & predicted token parity
        std::vector<TwoStageLMStats> sc_live(golden.seq_len);
        engine.reset_state();
        for (uint32_t t = 0; t < golden.seq_len; ++t) {
            engine.step(golden.token_ids[t], pool, KernelBackend::SCALAR, PrefetchMode::NONE,
                        LMHeadMode::INT4_HOT_INT8_COLD, logits_s.data(), nullptr, nullptr,
                        V_hot, c.hot_conf_threshold, &sc_live[t]);
        }
        engine.reset_state();
        for (uint32_t t = 0; t < golden.seq_len; ++t) {
            TwoStageLMStats st_a{};
            engine.step(golden.token_ids[t], pool, KernelBackend::AVX2, PrefetchMode::NONE,
                        LMHeadMode::INT4_HOT_INT8_COLD, logits_a.data(), nullptr, nullptr,
                        V_hot, c.hot_conf_threshold, &st_a);
            if (st_a.early_exit) ++i4_exits;
            if (st_a.early_exit == sc_live[t].early_exit &&
                st_a.predicted_token == sc_live[t].predicted_token) {
                ++i4_live_match;
            }
        }

        // Also test Hot-3072 prefix slice when V_hot >= 4096
        float max_i4_3072_diff = 0.0f;
        if (engine.hot_int4_rows() >= 3072 && V > 3072) {
            engine.reset_state();
            engine.step(golden.token_ids[0], pool, KernelBackend::SCALAR, PrefetchMode::NONE,
                        LMHeadMode::INT4_HOT_INT8_COLD, logits_s.data(), nullptr, nullptr,
                        3072, 1.01f, nullptr);
            engine.reset_state();
            engine.step(golden.token_ids[0], pool, KernelBackend::AVX2, PrefetchMode::NONE,
                        LMHeadMode::INT4_HOT_INT8_COLD, logits_a.data(), nullptr, nullptr,
                        3072, 1.01f, nullptr);
            for (int v = 0; v < V; ++v) {
                max_i4_3072_diff = std::max(max_i4_3072_diff, std::fabs(logits_a[v] - logits_s[v]));
            }
        }

        ok_int4 = ok_int4 && (max_i4_hot_diff < 1e-4f) && (max_i4_full_diff < 1e-4f) &&
                  (max_cold_vs_i8_diff < 1e-4f) && (max_i4_3072_diff < 1e-4f) &&
                  (i4_live_match == static_cast<int>(golden.seq_len));
        std::cout << "  [INT4_HOT_INT8_COLD] Hot=" << V_hot << " (" << std::fixed << std::setprecision(2)
                  << (static_cast<double>(engine.lm_head_bytes_per_tok(LMHeadMode::INT4_HOT_ONLY, V_hot)) / (1024.0 * 1024.0))
                  << " MiB) | early_diff=" << std::scientific << max_i4_hot_diff
                  << " | full_diff=" << max_i4_full_diff
                  << " | cold_vs_i8=" << max_cold_vs_i8_diff
                  << " | hot3072_diff=" << max_i4_3072_diff
                  << " | live_match=" << i4_live_match << "/" << golden.seq_len
                  << " (exits=" << i4_exits << ")" << std::defaultfloat << "\n";
    }
    ok = ok && ok_int4;

    std::cout << "  [EarlyExit  thresh=0.00] Cold skipped=YES | max_hot_diff=" << std::scientific << max_hot_diff << "\n"
              << "  [ColdMiss   thresh=1.01] Cold run=YES     | max_full_diff=" << max_full_diff
              << " | argmax=" << full_argmax_ok << "/" << golden.seq_len << std::defaultfloat << "\n"
              << "  [LiveThresh thresh=" << std::fixed << std::setprecision(2) << c.hot_conf_threshold
              << "] FP32 exits=" << real_exits_fp32 << "/" << golden.seq_len
              << " | INT8 exits=" << real_exits_int8 << "/" << golden.seq_len
              << " | decision_match_pt=" << decision_matches << "/" << golden.seq_len << std::defaultfloat << "\n"
              << "[" << (ok ? "PASS" : "FAIL") << "] TwoStageLMHead verification\n\n";
    return ok;
}

bool is_valid_utf8(std::string_view s) {
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        uint8_t b0 = static_cast<uint8_t>(s[i]);
        if (b0 < 0x80u) {
            i += 1;
        } else if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 1 >= n || (static_cast<uint8_t>(s[i + 1]) & 0xC0u) != 0x80u) return false;
            i += 2;
        } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
            if (i + 2 >= n) return false;
            uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
            uint8_t b2 = static_cast<uint8_t>(s[i + 2]);
            bool b1_ok = (b0 == 0xE0u) ? (b1 >= 0xA0u && b1 <= 0xBFu)
                         : (b0 == 0xEDu) ? (b1 >= 0x80u && b1 <= 0x9Fu)
                                         : ((b1 & 0xC0u) == 0x80u);
            if (!b1_ok || (b2 & 0xC0u) != 0x80u) return false;
            i += 3;
        } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
            if (i + 3 >= n) return false;
            uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
            uint8_t b2 = static_cast<uint8_t>(s[i + 2]);
            uint8_t b3 = static_cast<uint8_t>(s[i + 3]);
            bool b1_ok = (b0 == 0xF0u) ? (b1 >= 0x90u && b1 <= 0xBFu)
                         : (b0 == 0xF4u) ? (b1 >= 0x80u && b1 <= 0x8Fu)
                                         : ((b1 & 0xC0u) == 0x80u);
            if (!b1_ok || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return false;
            i += 4;
        } else {
            return false;
        }
    }
    return true;
}

bool verify_tokenizer_parity(const std::string& vocab_path, const std::string& fixture_path) {
    std::cout << "=== Tokenizer Parity Verification (C++20 BBPE vs Python pruned_tokenizer.json) ===\n";
    auto t0 = std::chrono::steady_clock::now();
    BpeTokenizer tok;
    if (!tok.load(vocab_path)) {
        return false;
    }
    double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "  Loaded " << vocab_path << " in " << std::fixed << std::setprecision(2) << load_ms
              << " ms | vocab=" << tok.vocab_size() << " merges=" << tok.num_merges()
              << " added=" << tok.num_added_tokens()
              << " | bos=" << tok.bos_id() << " eos=" << tok.eos_id()
              << " eot=" << tok.eot_id() << " alt_eos=" << tok.alt_eos_id()
              << " pad=" << tok.pad_id() << " unk=" << tok.unk_id() << "\n";

    // Unit-check Utf8StreamDecoder byte-by-byte on 3-byte Hangul & 4-byte Emoji + invalid sequence
    {
        const std::string sample = "한글테스트🚀🔥A";
        Utf8StreamDecoder sd;
        std::string rebuilt;
        for (size_t i = 0; i < sample.size(); ++i) {
            std::string piece = sd.push(std::string_view(sample.data() + i, 1));
            if (!is_valid_utf8(piece)) {
                std::cerr << "[FAIL] Utf8StreamDecoder emitted invalid UTF-8 chunk at byte " << i << "\n";
                return false;
            }
            rebuilt += piece;
        }
        rebuilt += sd.flush();
        if (rebuilt != sample) {
            std::cerr << "[FAIL] Utf8StreamDecoder byte-by-byte mismatch!\n";
            return false;
        }
        // Invalid truncated Hangul lead + ASCII 'X' must produce valid UTF-8 with U+FFFD + 'X'
        Utf8StreamDecoder sd2;
        std::string out2 = sd2.push(std::string_view("\xED\x9E", 2));
        if (!out2.empty()) {
            std::cerr << "[FAIL] Utf8StreamDecoder flushed incomplete 2/3 Hangul prematurely!\n";
            return false;
        }
        out2 += sd2.push("X");
        out2 += sd2.flush();
        if (!is_valid_utf8(out2) || out2 != "\xEF\xBF\xBDX") {
            std::cerr << "[FAIL] Utf8StreamDecoder invalid-byte recovery mismatch!\n";
            return false;
        }
        std::cout << "  [Utf8Stream   ] Byte-by-byte Hangul/Emoji buffering & recovery: PASS\n";
    }

    // Long chunk (>256B) heap-BPE lossless round-trip check
    {
        std::string long_run(400, 'a');
        auto ids = tok.encode(long_run);
        if (tok.decode(ids) != long_run) {
            std::cerr << "[FAIL] Long-chunk (>256B) BPE round-trip mismatch!\n";
            return false;
        }
    }

    std::ifstream f(fixture_path, std::ios::binary);
    if (!f.is_open()) {
        std::cerr << "[FAIL] Could not open tokenizer parity fixture: " << fixture_path << "\n";
        return false;
    }
    char magic[8];
    uint32_t ver = 0, num_cases = 0;
    f.read(magic, 8);
    f.read(reinterpret_cast<char*>(&ver), 4);
    f.read(reinterpret_cast<char*>(&num_cases), 4);
    if (!f.good() || std::memcmp(magic, TFIX_MAGIC, 8) != 0 || ver != 1 || num_cases == 0) {
        std::cerr << "[FAIL] Invalid tokenizer parity fixture header: " << fixture_path << "\n";
        return false;
    }

    bool all_ok = true;
    int passed_cases = 0;
    size_t total_tokens = 0;
    size_t total_id_matches = 0;

    for (uint32_t c = 0; c < num_cases; ++c) {
        uint32_t name_len = 0, text_len = 0, n_ids = 0, dec_full_len = 0, dec_skip_len = 0;
        f.read(reinterpret_cast<char*>(&name_len), 4);
        f.read(reinterpret_cast<char*>(&text_len), 4);
        f.read(reinterpret_cast<char*>(&n_ids), 4);
        f.read(reinterpret_cast<char*>(&dec_full_len), 4);
        f.read(reinterpret_cast<char*>(&dec_skip_len), 4);

        std::string name(name_len, '\0');
        std::string text(text_len, '\0');
        std::vector<int32_t> exp_ids(n_ids);
        std::string exp_dec_full(dec_full_len, '\0');
        std::string exp_dec_skip(dec_skip_len, '\0');

        f.read(name.data(), static_cast<std::streamsize>(name_len));
        f.read(text.data(), static_cast<std::streamsize>(text_len));
        if (n_ids > 0) {
            f.read(reinterpret_cast<char*>(exp_ids.data()), static_cast<std::streamsize>(n_ids * sizeof(int32_t)));
        }
        f.read(exp_dec_full.data(), static_cast<std::streamsize>(dec_full_len));
        f.read(exp_dec_skip.data(), static_cast<std::streamsize>(dec_skip_len));
        if (!f.good()) {
            std::cerr << "[FAIL] Truncated fixture at case " << c << "\n";
            return false;
        }

        std::vector<int32_t> got_ids = tok.encode(text, /*add_bos=*/false, /*add_eos=*/false);
        std::string got_dec_full = tok.decode(got_ids, /*skip_special_tokens=*/false);
        std::string got_dec_skip = tok.decode(got_ids, /*skip_special_tokens=*/true);

        // Also test token-by-token streaming UTF-8 decode!
        Utf8StreamDecoder stream_dec;
        std::string streamed;
        bool stream_chunks_valid = true;
        for (int32_t tid : got_ids) {
            std::string chunk = stream_dec.push(tok.decode_token_bytes(tid, false));
            if (!is_valid_utf8(chunk)) stream_chunks_valid = false;
            streamed += chunk;
        }
        streamed += stream_dec.flush();

        bool ids_ok = (got_ids == exp_ids);
        bool dec_full_ok = (got_dec_full == exp_dec_full) && (got_dec_full == text);
        bool dec_skip_ok = (got_dec_skip == exp_dec_skip);
        bool stream_ok = stream_chunks_valid && (streamed == exp_dec_full);

        size_t matched = 0;
        size_t min_n = std::min(got_ids.size(), exp_ids.size());
        for (size_t k = 0; k < min_n; ++k) {
            if (got_ids[k] == exp_ids[k]) ++matched;
        }
        total_tokens += exp_ids.size();
        total_id_matches += (ids_ok ? exp_ids.size() : matched);

        bool case_ok = ids_ok && dec_full_ok && dec_skip_ok && stream_ok;
        if (case_ok) ++passed_cases;
        all_ok = all_ok && case_ok;

        std::cout << "  [" << std::left << std::setw(20) << name << std::right << "] "
                  << "tokens=" << std::setw(4) << got_ids.size() << "/" << std::setw(4) << exp_ids.size()
                  << " | ids=" << (ids_ok ? "100% EXACT" : "MISMATCH")
                  << " | decode=" << (dec_full_ok ? "100% EXACT" : "MISMATCH")
                  << " | skip_sp=" << (dec_skip_ok ? "OK" : "FAIL")
                  << " | utf8_stream=" << (stream_ok ? "OK" : "FAIL") << "\n";

        if (!ids_ok) {
            for (size_t k = 0; k < std::max(got_ids.size(), exp_ids.size()); ++k) {
                int32_t g = k < got_ids.size() ? got_ids[k] : -1;
                int32_t e = k < exp_ids.size() ? exp_ids[k] : -1;
                if (g != e) {
                    std::cerr << "    First ID diff at pos " << k << ": cpp=" << g << " vs py=" << e << "\n";
                    break;
                }
            }
        }
    }

    double pct = (total_tokens > 0) ? (100.0 * static_cast<double>(total_id_matches) / static_cast<double>(total_tokens)) : 100.0;
    std::cout << "[" << (all_ok ? "PASS" : "FAIL") << "] Tokenizer Parity: "
              << passed_cases << "/" << num_cases << " domains passed ("
              << total_id_matches << "/" << total_tokens << " tokens = "
              << std::fixed << std::setprecision(2) << pct << "% exact match)\n\n";
    return all_ok;
}

}  // namespace

int main(int argc, char** argv) {
    std::string trit_path = "runs/track_a/minicore_v0.2_full_pkm.trit";
    std::string golden_path = "runs/track_a/golden_step.bin";
    std::string tokenizer_path;
    std::string fixture_path;
    bool has_model_arg = false;
    DispatchMode dispatch_mode = DispatchMode::DYNAMIC;
    size_t p_only_kb = 256;
    bool verbose_layers = false;
    int pos_arg = 0;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) {
            trit_path = argv[++i];
            has_model_arg = true;
        } else if (arg == "--golden" && i + 1 < argc) {
            golden_path = argv[++i];
            has_model_arg = true;
        } else if (arg == "--tokenizer" && i + 1 < argc) {
            tokenizer_path = argv[++i];
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                fixture_path = argv[++i];
            }
        } else if (arg == "--fixture" && i + 1 < argc) {
            fixture_path = argv[++i];
        } else if (arg == "--dispatch" && i + 1 < argc) {
            dispatch_mode = parse_dispatch_mode(argv[++i]);
        } else if (arg == "--p-only-kb" && i + 1 < argc) {
            p_only_kb = static_cast<size_t>(std::stoull(argv[++i]));
        } else if (arg == "--verbose-layers") {
            verbose_layers = true;
        } else if (!arg.empty() && arg[0] != '-') {
            if (!tokenizer_path.empty() && fixture_path.empty()) {
                fixture_path = arg;
            } else {
                if (pos_arg == 0) trit_path = arg;
                else if (pos_arg == 1) golden_path = arg;
                ++pos_arg;
                has_model_arg = true;
            }
        }
    }

    if (!tokenizer_path.empty()) {
        if (fixture_path.empty()) {
            fixture_path = "runs/v03_prep/pruned_exaone4_48k/tokenizer_parity_fixture.bin";
        }
        bool ok_tok = verify_tokenizer_parity(tokenizer_path, fixture_path);
        if (!ok_tok) {
            std::cerr << "[VERIFY FAILED: TOKENIZER PARITY]\n";
            return 1;
        }
        if (!has_model_arg) {
            std::cout << "=== TOKENIZER VERIFICATION GATE PASSED (100% Python vs C++ Parity) ===\n";
            return 0;
        }
    }

    if (!verify_standalone_kernels()) {
        return 1;
    }

    GoldenFixture golden;
    if (!load_golden(golden_path, golden)) {
        return 1;
    }

    MiniCoreEngine engine;
    if (!engine.load(trit_path, /*keep_scalar_ref=*/true)) {
        return 1;
    }
    const auto& hc = engine.cfg();
    std::cout << "[Loaded .trit v" << hc.version << "] " << trit_path
              << " | L=" << hc.n_layers << " D=" << hc.d_model << " V=" << hc.vocab_size
              << " | GLA=" << engine.gla_n_heads() << "x" << engine.gla_head_dim()
              << " GQA=" << engine.gqa_n_heads() << "x" << engine.gqa_head_dim()
              << " | E=" << hc.n_blocks << "x" << hc.block_size
              << " | norm=" << (engine.is_qk_reorder_ln() ? "qk_reorder_ln" : "pre_ln")
              << " | qk_norm=" << (engine.use_qk_norm() ? "on" : "off")
              << " | hot_vocab=" << hc.hot_vocab_size
              << " | hot_int4=" << (engine.has_hot_int4_lm_head() ? "on" : "off")
              << " | pkm_slots=" << (hc.use_pkm ? static_cast<size_t>(hc.pkm_n_keys) * hc.pkm_n_keys : 0)
              << "\n\n";

    TopologyInfo topo = probe_linux_topology();
    calibrate_topology_lut(topo, 15, /*include_lpe=*/false);

    AsymmetricThreadPool pool;
    pool.init(
        topo.compute_cores,
        /*asymmetric=*/true,
        static_cast<int>(topo.p_cores.size()),
        dispatch_mode,
        p_only_kb);

    bool ok_scalar = verify_model_backend(engine, golden, pool, KernelBackend::SCALAR, "SCALAR", verbose_layers);
    pool.set_dispatch_mode(DispatchMode::STATIC_ALL);
    bool ok_avx2_static14 = verify_model_backend(engine, golden, pool, KernelBackend::AVX2, "AVX2-LUT (static14 6P+8E)", verbose_layers);
    pool.set_dispatch_mode(DispatchMode::DYNAMIC);
    pool.set_p_only_kb(p_only_kb);
    bool ok_avx2_dyn = verify_model_backend(engine, golden, pool, KernelBackend::AVX2, "AVX2-LUT (dynamic 6P/14T)", verbose_layers);
    pool.set_dispatch_mode(dispatch_mode);
    bool ok_2stage = verify_two_stage_lm_head(engine, golden, pool);

    if (!ok_scalar || !ok_avx2_static14 || !ok_avx2_dyn || !ok_2stage) {
        std::cerr << "[VERIFY FAILED]\n";
        return 1;
    }
    std::cout << "=== ALL VERIFICATION GATES PASSED (Scalar + AVX2 LUT + Dynamic Dispatch + v0.3 INT4) ===\n";
    return 0;
}
