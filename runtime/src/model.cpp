#include "model.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <iostream>
#include <numeric>
#include <utility>

namespace tritline {

namespace {

inline double now_us() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(clk::now().time_since_epoch()).count();
}

inline void silu_and_l2_norm(float* vec, int len, float eps = 1e-6f) {
    double sum_sq = 0.0;
    for (int i = 0; i < len; ++i) {
        double v = static_cast<double>(vec[i]);
        float s = static_cast<float>(v / (1.0 + std::exp(-v)));
        vec[i] = s;
        sum_sq += static_cast<double>(s) * static_cast<double>(s);
    }
    float denom = static_cast<float>(std::max(std::sqrt(sum_sq), static_cast<double>(eps)));
    for (int i = 0; i < len; ++i) {
        vec[i] /= denom;
    }
}

inline void l2_norm_inplace(float* vec, int len, float eps = 1e-6f) {
    double sum_sq = 0.0;
    for (int i = 0; i < len; ++i) sum_sq += static_cast<double>(vec[i]) * static_cast<double>(vec[i]);
    float denom = static_cast<float>(std::max(std::sqrt(sum_sq), static_cast<double>(eps)));
    for (int i = 0; i < len; ++i) vec[i] /= denom;
}

inline void apply_rope_head(float* vec, int hd, int pos, const float* inv_freq) {
    const int half = hd / 2;
    for (int j = 0; j < half; ++j) {
        double angle = static_cast<double>(pos) * static_cast<double>(inv_freq[j]);
        float c = static_cast<float>(std::cos(angle));
        float s = static_cast<float>(std::sin(angle));
        float x0 = vec[j];
        float x1 = vec[j + half];
        vec[j] = x0 * c - x1 * s;
        vec[j + half] = x1 * c + x0 * s;
    }
}

inline void softmax_inplace(float* x, int n) {
    float mx = x[0];
    for (int i = 1; i < n; ++i) {
        if (x[i] > mx) mx = x[i];
    }
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        double e = std::exp(static_cast<double>(x[i]) - static_cast<double>(mx));
        x[i] = static_cast<float>(e);
        sum += e;
    }
    double denom = std::max(sum, 1e-12);
    for (int i = 0; i < n; ++i) x[i] = static_cast<float>(static_cast<double>(x[i]) / denom);
}

void load_and_repack_3trit(
    const TensorView& tv, Packed3TritMatrix& dst, bool keep_ref) {
    const int rows = static_cast<int>(tv.desc->shape[0]);
    const int cols = static_cast<int>(tv.desc->shape[1]);
    std::vector<int8_t> tmp(static_cast<size_t>(rows) * cols);
    if (tv.desc->dtype == DTYPE_TRIT_5PACK) {
        unpack_trits_5(tv.data, tmp.data(), rows, cols);
    } else if (tv.desc->dtype == DTYPE_TRIT_4PACK) {
        unpack_trits_4(tv.data, tmp.data(), rows, cols);
    } else {
        throw std::runtime_error("Unexpected dtype for 3-trit matrix");
    }
    repack_3trit_soa(tmp.data(), rows, cols, tv.scales[0], dst, keep_ref);
}

void load_and_repack_2trit(
    const TensorView& tv, Packed2TritMatrix& dst, bool keep_ref) {
    const int rows = static_cast<int>(tv.desc->shape[0]);
    const int cols = static_cast<int>(tv.desc->shape[1]);
    std::vector<int8_t> tmp(static_cast<size_t>(rows) * cols);
    if (tv.desc->dtype == DTYPE_TRIT_4PACK) {
        unpack_trits_4(tv.data, tmp.data(), rows, cols);
    } else if (tv.desc->dtype == DTYPE_TRIT_5PACK) {
        unpack_trits_5(tv.data, tmp.data(), rows, cols);
    } else {
        throw std::runtime_error("Unexpected dtype for 2-trit matrix");
    }
    repack_2trit_nibble(tmp.data(), rows, cols, tv.scales[0], dst, keep_ref);
}

void load_and_repack_blocks_3trit(
    const TensorView& tv, std::vector<Packed3TritMatrix>& dst_blocks, bool keep_ref) {
    const int n_blocks = static_cast<int>(tv.desc->shape[0]);
    const int rows = static_cast<int>(tv.desc->shape[1]);
    const int cols = static_cast<int>(tv.desc->shape[2]);
    const size_t block_packed_bytes =
        (tv.desc->dtype == DTYPE_TRIT_5PACK)
            ? static_cast<size_t>(rows) * ((cols + 4) / 5)
            : static_cast<size_t>(rows) * ((cols + 3) / 4);

    dst_blocks.resize(n_blocks);
    std::vector<int8_t> tmp(static_cast<size_t>(rows) * cols);
    for (int e = 0; e < n_blocks; ++e) {
        const uint8_t* src = tv.data + static_cast<size_t>(e) * block_packed_bytes;
        if (tv.desc->dtype == DTYPE_TRIT_5PACK) {
            unpack_trits_5(src, tmp.data(), rows, cols);
        } else {
            unpack_trits_4(src, tmp.data(), rows, cols);
        }
        repack_3trit_soa(tmp.data(), rows, cols, tv.scales[e], dst_blocks[e], keep_ref);
    }
}

}  // namespace

bool MiniCoreEngine::load(const std::string& trit_path, bool keep_scalar_ref) {
    if (!file_.load(trit_path)) return false;
    cfg_ = file_.header();

    gqa_n_heads_ = static_cast<int>(cfg_.n_heads);
    gqa_head_dim_ = static_cast<int>(cfg_.d_model / cfg_.n_heads);
    gla_n_heads_ = gqa_n_heads_;
    if (cfg_.has_mixed_head_dim() && cfg_.encoded_gla_n_heads() > 0) {
        gla_n_heads_ = static_cast<int>(cfg_.encoded_gla_n_heads());
    } else {
        // Also auto-detect GLA head count from the first GLA layer's decay_proj.bias shape
        for (uint32_t i = 0; i < cfg_.n_layers; ++i) {
            if (((cfg_.layer_mask >> i) & 1u) == 0) {
                std::string decay_b_name = "blocks." + std::to_string(i) + ".mixer.decay_proj.bias";
                if (file_.has_tensor(decay_b_name)) {
                    gla_n_heads_ = static_cast<int>(file_.get_tensor(decay_b_name).desc->shape[0]);
                }
                break;
            }
        }
    }
    gla_head_dim_ = static_cast<int>(cfg_.d_model / gla_n_heads_);
    kv_dim_ = static_cast<int>(cfg_.n_kv_heads * gqa_head_dim_);
    n_rep_ = static_cast<int>(gqa_n_heads_ / cfg_.n_kv_heads);

    // Detect v0.2 (pre_ln) vs v0.3 (qk_reorder_ln + qk_norm) cleanly from header flags + tensor layout
    is_qk_reorder_ln_ = cfg_.is_qk_reorder_ln() ||
                        (!file_.has_tensor("blocks.0.norm1.weight") &&
                         file_.has_tensor("blocks.0.post_mixer_norm.weight"));
    use_qk_norm_ = cfg_.has_qk_norm() || file_.has_tensor("blocks.0.mixer.q_norm.weight");

    tok_emb_w_ = file_.get_tensor("tok_emb.weight").as_fp32();
    lm_head_fp32_w_ = file_.has_tensor("lm_head.weight")
                          ? file_.get_tensor("lm_head.weight").as_fp32()
                          : tok_emb_w_;
    if (file_.has_tensor("lm_head.int8")) {
        auto lm_tv = file_.get_tensor("lm_head.int8");
        lm_head_int8_w_ = lm_tv.as_int8();
        lm_head_int8_scales_ = lm_tv.scales;
    }
    lm_head_hot_int4_w_ = nullptr;
    lm_head_hot_int4_scales_ = nullptr;
    lm_head_hot_int4_rows_ = 0;
    if (file_.has_tensor("lm_head.hot.int4")) {
        auto hot4_tv = file_.get_tensor("lm_head.hot.int4");
        lm_head_hot_int4_w_ = hot4_tv.data;
        lm_head_hot_int4_scales_ = hot4_tv.scales;
        lm_head_hot_int4_rows_ = static_cast<int>(hot4_tv.desc->shape[0]);
    }
    norm_f_w_ = file_.get_tensor("norm_f.weight").as_fp32();

    // Load exact RoPE inverse frequencies for GQA head_dim (supports llama3 RoPE scaling in v0.3)
    rope_inv_freq_.resize(gqa_head_dim_ / 2);
    if (file_.has_tensor("rope.inv_freq")) {
        auto rope_tv = file_.get_tensor("rope.inv_freq");
        std::memcpy(rope_inv_freq_.data(), rope_tv.as_fp32(), static_cast<size_t>(gqa_head_dim_ / 2) * sizeof(float));
    } else {
        for (int j = 0; j < gqa_head_dim_ / 2; ++j) {
            rope_inv_freq_[j] = 1.0f / std::pow(cfg_.rope_theta, static_cast<float>(2 * j) / static_cast<float>(gqa_head_dim_));
        }
    }

    // Boot-time repacking into 128B-aligned 2-Trit/Nibble & 3-Trit SoA arenas
    layers_.clear();
    layers_.resize(cfg_.n_layers);
    states_.clear();
    states_.resize(cfg_.n_layers);

    for (uint32_t i = 0; i < cfg_.n_layers; ++i) {
        std::string p = "blocks." + std::to_string(i);
        LayerWeights& lw = layers_[i];
        lw.layer_idx = static_cast<int>(i);
        lw.is_gqa = ((cfg_.layer_mask >> i) & 1u) != 0;

        if (is_qk_reorder_ln_) {
            lw.post_mixer_norm_w = file_.get_tensor(p + ".post_mixer_norm.weight").as_fp32();
            lw.post_ffn_norm_w = file_.get_tensor(p + ".post_ffn_norm.weight").as_fp32();
        } else {
            lw.norm1_w = file_.get_tensor(p + ".norm1.weight").as_fp32();
            lw.norm2_w = file_.get_tensor(p + ".norm2.weight").as_fp32();
        }
        if (use_qk_norm_ && file_.has_tensor(p + ".mixer.q_norm.weight")) {
            lw.q_norm_w = file_.get_tensor(p + ".mixer.q_norm.weight").as_fp32();
            lw.k_norm_w = file_.get_tensor(p + ".mixer.k_norm.weight").as_fp32();
        }
        if (file_.has_tensor(p + ".mixer.sub_ln.weight")) {
            lw.sub_ln_w = file_.get_tensor(p + ".mixer.sub_ln.weight").as_fp32();
        } else {
            lw.sub_ln_w = nullptr;
        }

        load_and_repack_3trit(file_.get_tensor(p + ".mixer.q_proj.weight"), lw.q_proj, keep_scalar_ref);
        load_and_repack_3trit(file_.get_tensor(p + ".mixer.k_proj.weight"), lw.k_proj, keep_scalar_ref);
        load_and_repack_3trit(file_.get_tensor(p + ".mixer.v_proj.weight"), lw.v_proj, keep_scalar_ref);
        load_and_repack_3trit(file_.get_tensor(p + ".mixer.o_proj.weight"), lw.o_proj, keep_scalar_ref);

        if (!lw.is_gqa) {
            lw.decay_w = file_.get_tensor(p + ".mixer.decay_proj.weight").as_fp32();
            lw.decay_b = file_.get_tensor(p + ".mixer.decay_proj.bias").as_fp32();
        }

        lw.router_w = file_.get_tensor(p + ".ffn.router.weight").as_fp32();
        if (file_.has_tensor(p + ".ffn.router_bias")) {
            lw.router_bias = file_.get_tensor(p + ".ffn.router_bias").as_fp32();
        }

        if (cfg_.d_shared > 0 && file_.has_tensor(p + ".ffn.shared_up.weight")) {
            lw.has_shared = true;
            load_and_repack_2trit(file_.get_tensor(p + ".ffn.shared_up.weight"), lw.shared_up, keep_scalar_ref);
            load_and_repack_2trit(file_.get_tensor(p + ".ffn.shared_down.weight"), lw.shared_down, keep_scalar_ref);
        }

        load_and_repack_blocks_3trit(file_.get_tensor(p + ".ffn.w_up"), lw.w_up, keep_scalar_ref);
        load_and_repack_blocks_3trit(file_.get_tensor(p + ".ffn.w_down"), lw.w_down, keep_scalar_ref);

        if (cfg_.use_pkm && i == cfg_.pkm_layer_idx && file_.has_tensor(p + ".pkm_memory.values.weight")) {
            lw.has_pkm = true;
            lw.pkm_q_proj_w = file_.get_tensor(p + ".pkm_memory.q_proj.weight").as_fp32();
            auto k1_tv = file_.get_tensor(p + ".pkm_memory.keys1");
            auto k2_tv = file_.get_tensor(p + ".pkm_memory.keys2");
            const size_t k_elems = static_cast<size_t>(cfg_.pkm_heads) * cfg_.pkm_n_keys * (cfg_.pkm_key_dim / 2);
            lw.pkm_keys1_norm.assign(k1_tv.as_fp32(), k1_tv.as_fp32() + k_elems);
            lw.pkm_keys2_norm.assign(k2_tv.as_fp32(), k2_tv.as_fp32() + k_elems);
            const int sub_kd = static_cast<int>(cfg_.pkm_key_dim / 2);
            const int total_subkeys = static_cast<int>(cfg_.pkm_heads * cfg_.pkm_n_keys);
            for (int sk = 0; sk < total_subkeys; ++sk) {
                l2_norm_inplace(lw.pkm_keys1_norm.data() + static_cast<size_t>(sk) * sub_kd, sub_kd);
                l2_norm_inplace(lw.pkm_keys2_norm.data() + static_cast<size_t>(sk) * sub_kd, sub_kd);
            }
            lw.pkm_log_temp = file_.get_tensor(p + ".pkm_memory.log_temp").as_fp32();
            lw.pkm_gate = file_.get_tensor(p + ".pkm_memory.gate").as_fp32()[0];
            auto val_tv = file_.get_tensor(p + ".pkm_memory.values.weight");
            lw.pkm_values_q = val_tv.as_int8();
            lw.pkm_values_scales = val_tv.scales;
        }

        // Allocate runtime state arena (supports mixed GLA/GQA head_dim)
        LayerRuntimeState& st = states_[i];
        st.is_gqa = lw.is_gqa;
        st.pos = 0;
        if (lw.is_gqa) {
            size_t kv_sz = static_cast<size_t>(cfg_.n_kv_heads) * cfg_.window_size * gqa_head_dim_;
            st.k_cache.assign(kv_sz, 0.0f);
            st.v_cache.assign(kv_sz, 0.0f);
        } else {
            size_t gla_sz = static_cast<size_t>(gla_n_heads_) * gla_head_dim_ * gla_head_dim_;
            st.gla_state.assign(gla_sz, 0.0f);
        }
    }

    // Pre-allocate scratch buffers (zero heap allocations during decode!)
    const int D = static_cast<int>(cfg_.d_model);
    const int D_pad3 = ((D + 2) / 3) * 3;
    const int B_pad3 = ((static_cast<int>(cfg_.block_size) + 2) / 3) * 3;
    x_.resize(D);
    x_norm_.resize(D);
    q_buf_.resize(D);
    k_buf_.resize(D);
    v_buf_.resize(D);
    attn_out_.resize(D);
    attn_norm_.resize(D);
    mixer_out_.resize(D);
    decay_logits_.resize(gla_n_heads_);
    router_logits_.resize(cfg_.n_blocks);
    router_probs_.resize(cfg_.n_blocks);
    router_cands_.resize(cfg_.n_blocks);
    ffn_out_.resize(D);
    spine_h_.resize(std::max<uint32_t>(1, cfg_.d_shared));
    spine_out_.resize(D);
    sparse_h_.resize(cfg_.top_k * cfg_.block_size);
    pkm_q_.resize(cfg_.use_pkm ? cfg_.pkm_heads * cfg_.pkm_key_dim : 1);
    pkm_s1_.resize(cfg_.use_pkm ? cfg_.pkm_n_keys : 1);
    pkm_s2_.resize(cfg_.use_pkm ? cfg_.pkm_n_keys : 1);
    if (cfg_.use_pkm) {
        pkm_global_cands_.reserve(static_cast<size_t>(cfg_.pkm_heads) * cfg_.pkm_sub_topk * cfg_.pkm_sub_topk);
        pkm_sub1_.resize(cfg_.pkm_n_keys);
        pkm_sub2_.resize(cfg_.pkm_n_keys);
        pkm_slot_idx_.resize(cfg_.pkm_top_k);
        pkm_slot_w_.resize(cfg_.pkm_top_k);
    }

    q_act_d_.resize(D_pad3);
    q_act_shared_.resize(std::max<uint32_t>(1, cfg_.d_shared));
    q_act_blocks_.resize(cfg_.top_k * B_pad3);
    scale_blocks_.resize(cfg_.top_k);
    lut2_d_.resize(D / 2);
    lut2_sh_.resize(std::max<uint32_t>(1, cfg_.d_shared / 2));
    lut3_d_.resize(D_pad3 / 3);
    lut3_blk_.resize(cfg_.top_k * (B_pad3 / 3));
    gqa_scores_.resize(static_cast<size_t>(gqa_n_heads_) * cfg_.window_size);

    return true;
}

void MiniCoreEngine::reset_state() {
    for (auto& st : states_) {
        st.pos = 0;
        std::fill(st.gla_state.begin(), st.gla_state.end(), 0.0f);
        std::fill(st.k_cache.begin(), st.k_cache.end(), 0.0f);
        std::fill(st.v_cache.begin(), st.v_cache.end(), 0.0f);
    }
}

int MiniCoreEngine::num_gla_layers() const {
    int cnt = 0;
    for (const auto& lw : layers_) {
        if (!lw.is_gqa) ++cnt;
    }
    return cnt;
}

int MiniCoreEngine::num_gqa_layers() const {
    int cnt = 0;
    for (const auto& lw : layers_) {
        if (lw.is_gqa) ++cnt;
    }
    return cnt;
}

size_t MiniCoreEngine::l3_state_bytes() const {
    // Hardware-contract L3 resident state: GLA FP16 (2B/elem) + SlidingWindowGQA INT8 KV (1B/elem)
    const size_t gla_bytes =
        static_cast<size_t>(num_gla_layers()) * gla_n_heads_ * gla_head_dim_ * gla_head_dim_ * 2ULL;
    const size_t gqa_bytes =
        static_cast<size_t>(num_gqa_layers()) * 2ULL * cfg_.n_kv_heads * cfg_.window_size * gqa_head_dim_ * 1ULL;
    return gla_bytes + gqa_bytes;
}

void MiniCoreEngine::prefill(
    const std::vector<int32_t>& prompt_tokens,
    AsymmetricThreadPool& pool,
    KernelBackend backend,
    PrefetchMode prefetch,
    LMHeadMode lm_mode,
    float* logits_out,
    StageTimingsUs* timings_out,
    int hot_vocab_size,
    float conf_threshold,
    TwoStageLMStats* last_two_stage_out) {
    if (prompt_tokens.empty()) return;
    const size_t n = prompt_tokens.size();
    for (size_t i = 0; i + 1 < n; ++i) {
        step(prompt_tokens[i], pool, backend, prefetch, LMHeadMode::SKIP,
             nullptr, nullptr, timings_out);
    }
    step(prompt_tokens.back(), pool, backend, prefetch, lm_mode,
         logits_out, nullptr, timings_out, hot_vocab_size, conf_threshold, last_two_stage_out);
}

size_t MiniCoreEngine::mixers_dram_bytes_per_tok() const {
    size_t total = 0;
    for (const auto& lw : layers_) {
        total += lw.q_proj.idx_bytes + lw.q_proj.sign_bytes;
        total += lw.k_proj.idx_bytes + lw.k_proj.sign_bytes;
        total += lw.v_proj.idx_bytes + lw.v_proj.sign_bytes;
        total += lw.o_proj.idx_bytes + lw.o_proj.sign_bytes;
        if (!lw.is_gqa) {
            total += static_cast<size_t>(gla_n_heads_) * (cfg_.d_model + 1) * sizeof(float);
        }
    }
    return total;
}

size_t MiniCoreEngine::tier0_spine_l3_bytes_per_tok() const {
    size_t total = 0;
    for (const auto& lw : layers_) {
        if (lw.has_shared) {
            total += lw.shared_up.data_bytes + lw.shared_down.data_bytes;
        }
    }
    return total;
}

size_t MiniCoreEngine::tier1_sparse_dram_bytes_per_tok() const {
    size_t total = 0;
    for (const auto& lw : layers_) {
        total += static_cast<size_t>(cfg_.n_blocks) * cfg_.d_model * sizeof(float);  // router FP32
        if (!lw.w_up.empty()) {
            total += static_cast<size_t>(cfg_.top_k) * (lw.w_up[0].idx_bytes + lw.w_up[0].sign_bytes);
            total += static_cast<size_t>(cfg_.top_k) * (lw.w_down[0].idx_bytes + lw.w_down[0].sign_bytes);
        }
    }
    return total;
}

size_t MiniCoreEngine::core_dram_bytes_per_tok() const {
    // Exact Tier 1 DRAM bytes streamed per token (mixers + top_k FFN blocks + routers + FP32 aux)
    return mixers_dram_bytes_per_tok() + tier1_sparse_dram_bytes_per_tok();
}

size_t MiniCoreEngine::pkm_dram_bytes_per_tok() const {
    if (!cfg_.use_pkm) return 0;
    // q_proj FP32 + keys1/keys2 FP32 + random INT8 gather (top_k * d_model)
    size_t meta = (static_cast<size_t>(cfg_.pkm_heads) * cfg_.pkm_key_dim * cfg_.d_model +
                   static_cast<size_t>(cfg_.pkm_heads) * cfg_.pkm_n_keys * cfg_.pkm_key_dim) *
                  sizeof(float);
    size_t values_gather = static_cast<size_t>(cfg_.pkm_top_k) * cfg_.d_model * sizeof(int8_t);
    return meta + values_gather;
}

size_t MiniCoreEngine::lm_head_bytes_per_tok(LMHeadMode mode, int hot_vocab_size) const {
    if (mode == LMHeadMode::SKIP) return 0;
    const size_t V = static_cast<size_t>(cfg_.vocab_size);
    const size_t D = static_cast<size_t>(cfg_.d_model);
    const int resolved_hot = (hot_vocab_size > 0)
                                 ? hot_vocab_size
                                 : (cfg_.hot_vocab_size > 0 ? static_cast<int>(cfg_.hot_vocab_size) : 4096);
    const size_t V_hot = static_cast<size_t>(std::min(std::max(resolved_hot, 16), static_cast<int>(V)));
    const size_t V_cold = V - V_hot;

    if (mode == LMHeadMode::INT8 || mode == LMHeadMode::INT8_HOT_COLD || mode == LMHeadMode::INT8_TWO_STAGE) {
        return V * (D + sizeof(float));
    }
    if (mode == LMHeadMode::INT8_HOT_ONLY) {
        return V_hot * (D + sizeof(float));
    }
    if (mode == LMHeadMode::INT4_HOT_ONLY || mode == LMHeadMode::INT4_HOT_INT8_COLD) {
        return V_hot * (D / 2 + sizeof(float));
    }
    if (mode == LMHeadMode::INT4_HOT_COLD) {
        return V_hot * (D / 2 + sizeof(float)) + V_cold * (D + sizeof(float));
    }
    return V * D * sizeof(float);
}

void MiniCoreEngine::step(
    int32_t token_id,
    AsymmetricThreadPool& pool,
    KernelBackend backend,
    PrefetchMode prefetch,
    LMHeadMode lm_mode,
    float* logits_out,
    float* layer_hiddens_out,
    StageTimingsUs* timings_out,
    int hot_vocab_size,
    float conf_threshold,
    TwoStageLMStats* two_stage_out) {
    const int D = static_cast<int>(cfg_.d_model);
    const int D_pad3 = ((D + 2) / 3) * 3;
    const int G3_D = D_pad3 / 3;
    const int G2_D = D / 2;
    const int B_ff = static_cast<int>(cfg_.block_size);
    const int B_pad3 = ((B_ff + 2) / 3) * 3;
    const int G3_B = B_pad3 / 3;
    const int K_top = static_cast<int>(cfg_.top_k);
    const int E = static_cast<int>(cfg_.n_blocks);
    const int H_gla = gla_n_heads_;
    const int HD_gla = gla_head_dim_;
    const int H_gqa = gqa_n_heads_;
    const int HD_gqa = gqa_head_dim_;
    const int H_kv = static_cast<int>(cfg_.n_kv_heads);
    const int W_win = static_cast<int>(cfg_.window_size);
    const bool use_avx2 = (backend == KernelBackend::AVX2);
    const bool track_time = (timings_out != nullptr);

    StageTimingsUs t_local{};
    double t_start_total = track_time ? now_us() : 0.0;

    // 0. Token Embedding Lookup
    std::memcpy(x_.data(), tok_emb_w_ + static_cast<size_t>(token_id) * D, static_cast<size_t>(D) * sizeof(float));
    if (track_time) t_local.embed_us += now_us() - t_start_total;

    // 1. Transformer / Hybrid Layers
    for (uint32_t l_idx = 0; l_idx < cfg_.n_layers; ++l_idx) {
        const LayerWeights& lw = layers_[l_idx];
        LayerRuntimeState& st = states_[l_idx];

        // --- Stage A: Mixer (GLA or SlidingWindowGQA) ---
        double t_mix0 = track_time ? now_us() : 0.0;

        const float* mixer_in = nullptr;
        if (!is_qk_reorder_ln_) {
            if (use_avx2) {
                rmsnorm_avx2(x_.data(), lw.norm1_w, x_norm_.data(), D, cfg_.norm_eps);
            } else {
                rmsnorm_scalar(x_.data(), lw.norm1_w, x_norm_.data(), D, cfg_.norm_eps);
            }
            mixer_in = x_norm_.data();
        } else {
            // v0.3 EXAONE-4.0 QK-Reorder-LN: raw residual enters mixer directly
            mixer_in = x_.data();
        }

        float scale_x = use_avx2
                            ? quantize_act_int8_avx2(mixer_in, q_act_d_.data(), D, D_pad3)
                            : quantize_act_int8_scalar(mixer_in, q_act_d_.data(), D, D_pad3);
        if (use_avx2) {
            build_lut_3trit(q_act_d_.data(), G3_D, lut3_d_.data());
        }

        // Fused QKV dispatch (1 barrier for Q + K + V!)
        const int q_rows = D;
        const int kv_rows = lw.is_gqa ? kv_dim_ : D;
        const int total_qkv_rows = q_rows + 2 * kv_rows;
        const size_t qkv_bytes =
            lw.q_proj.idx_bytes + lw.q_proj.sign_bytes +
            lw.k_proj.idx_bytes + lw.k_proj.sign_bytes +
            lw.v_proj.idx_bytes + lw.v_proj.sign_bytes;
        pool.parallel_rows_work(total_qkv_rows, 16, qkv_bytes, WorkHint::DRAM_STREAM, [&](int, int r0, int r1) {
            // Segment 1: Q [0, q_rows)
            int s0 = std::max(r0, 0), e0 = std::min(r1, q_rows);
            if (s0 < e0) {
                if (use_avx2) gemv_3trit_fp32_avx2(lw.q_proj, lut3_d_.data(), scale_x, q_buf_.data(), s0, e0);
                else gemv_3trit_fp32_scalar(lw.q_proj, q_act_d_.data(), scale_x, q_buf_.data(), s0, e0);
            }
            // Segment 2: K [q_rows, q_rows + kv_rows)
            int s1 = std::max(r0, q_rows), e1 = std::min(r1, q_rows + kv_rows);
            if (s1 < e1) {
                if (use_avx2) gemv_3trit_fp32_avx2(lw.k_proj, lut3_d_.data(), scale_x, k_buf_.data(), s1 - q_rows, e1 - q_rows);
                else gemv_3trit_fp32_scalar(lw.k_proj, q_act_d_.data(), scale_x, k_buf_.data(), s1 - q_rows, e1 - q_rows);
            }
            // Segment 3: V [q_rows + kv_rows, total_qkv_rows)
            int s2 = std::max(r0, q_rows + kv_rows), e2 = std::min(r1, total_qkv_rows);
            if (s2 < e2) {
                if (use_avx2) gemv_3trit_fp32_avx2(lw.v_proj, lut3_d_.data(), scale_x, v_buf_.data(), s2 - q_rows - kv_rows, e2 - q_rows - kv_rows);
                else gemv_3trit_fp32_scalar(lw.v_proj, q_act_d_.data(), scale_x, v_buf_.data(), s2 - q_rows - kv_rows, e2 - q_rows - kv_rows);
            }
        });

        // Optional v0.3 QK-Norm (per-layer head count & head_dim; applied BEFORE GLA act / GQA RoPE)
        if (lw.q_norm_w != nullptr && lw.k_norm_w != nullptr) {
            const int q_heads = lw.is_gqa ? H_gqa : H_gla;
            const int k_heads = lw.is_gqa ? H_kv : H_gla;
            const int cur_hd = lw.is_gqa ? HD_gqa : HD_gla;
            if (use_avx2) {
                rmsnorm_heads_avx2(q_buf_.data(), lw.q_norm_w, q_heads, cur_hd, cfg_.norm_eps);
                rmsnorm_heads_avx2(k_buf_.data(), lw.k_norm_w, k_heads, cur_hd, cfg_.norm_eps);
            } else {
                rmsnorm_heads_scalar(q_buf_.data(), lw.q_norm_w, q_heads, cur_hd, cfg_.norm_eps);
                rmsnorm_heads_scalar(k_buf_.data(), lw.k_norm_w, k_heads, cur_hd, cfg_.norm_eps);
            }
        }

        if (!lw.is_gqa) {
            // GLA decay gate + O(1) per-head recurrent state update (uses H_gla, HD_gla)
            const size_t decay_bytes = static_cast<size_t>(H_gla) * D * sizeof(float);
            if (decay_bytes >= 64ULL * 1024ULL) {
                pool.parallel_rows_work(H_gla, 1, decay_bytes, WorkHint::AUTO, [&](int, int r0, int r1) {
                    if (use_avx2) gemv_fp32_avx2(lw.decay_w, mixer_in, lw.decay_b, decay_logits_.data(), H_gla, D, r0, r1);
                    else gemv_fp32_scalar(lw.decay_w, mixer_in, lw.decay_b, decay_logits_.data(), H_gla, D, r0, r1);
                });
            } else {
                if (use_avx2) {
                    gemv_fp32_avx2(lw.decay_w, mixer_in, lw.decay_b, decay_logits_.data(), H_gla, D, 0, H_gla);
                } else {
                    gemv_fp32_scalar(lw.decay_w, mixer_in, lw.decay_b, decay_logits_.data(), H_gla, D, 0, H_gla);
                }
            }

            const size_t gla_state_bytes = static_cast<size_t>(H_gla) * HD_gla * HD_gla * sizeof(float);
            pool.parallel_rows_work(H_gla, 1, gla_state_bytes, WorkHint::AUTO, [&](int, int h0, int h1) {
                for (int h = h0; h < h1; ++h) {
                    float* qh = q_buf_.data() + h * HD_gla;
                    float* kh = k_buf_.data() + h * HD_gla;
                    const float* vh = v_buf_.data() + h * HD_gla;
                    silu_and_l2_norm(qh, HD_gla);
                    silu_and_l2_norm(kh, HD_gla);
                    float alpha = static_cast<float>(1.0 / (1.0 + std::exp(-static_cast<double>(decay_logits_[h]))));
                    float* s_h = st.gla_state.data() + static_cast<size_t>(h) * HD_gla * HD_gla;
                    float* y_h = attn_out_.data() + h * HD_gla;
                    if (use_avx2) {
                        gla_head_step_avx2(s_h, qh, kh, vh, alpha, y_h, HD_gla);
                    } else {
                        gla_head_step_scalar(s_h, qh, kh, vh, alpha, y_h, HD_gla);
                    }
                }
            });
            st.pos += 1;
        } else {
            // SlidingWindowGQA: RoPE + ring-buffer update + causal sliding-window attention (uses H_gqa, HD_gqa)
            const int pos = st.pos;
            for (int h = 0; h < H_gqa; ++h) {
                apply_rope_head(q_buf_.data() + h * HD_gqa, HD_gqa, pos, rope_inv_freq_.data());
            }
            const int slot = pos % W_win;
            for (int kvh = 0; kvh < H_kv; ++kvh) {
                apply_rope_head(k_buf_.data() + kvh * HD_gqa, HD_gqa, pos, rope_inv_freq_.data());
                float* kc_dst = st.k_cache.data() + (static_cast<size_t>(kvh) * W_win + slot) * HD_gqa;
                float* vc_dst = st.v_cache.data() + (static_cast<size_t>(kvh) * W_win + slot) * HD_gqa;
                std::memcpy(kc_dst, k_buf_.data() + kvh * HD_gqa, static_cast<size_t>(HD_gqa) * sizeof(float));
                std::memcpy(vc_dst, v_buf_.data() + kvh * HD_gqa, static_cast<size_t>(HD_gqa) * sizeof(float));
            }
            st.pos = pos + 1;
            const int valid_len = std::min(st.pos, W_win);
            const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(HD_gqa));
            const size_t gqa_kv_bytes = static_cast<size_t>(H_kv) * valid_len * HD_gqa * sizeof(float) * 2;

            pool.parallel_rows_work(H_gqa, 1, gqa_kv_bytes, WorkHint::AUTO, [&](int, int h0, int h1) {
                for (int h = h0; h < h1; ++h) {
                    const int kvh = h / n_rep_;
                    const float* qh = q_buf_.data() + h * HD_gqa;
                    const float* kc = st.k_cache.data() + static_cast<size_t>(kvh) * W_win * HD_gqa;
                    const float* vc = st.v_cache.data() + static_cast<size_t>(kvh) * W_win * HD_gqa;
                    float* scores = gqa_scores_.data() + static_cast<size_t>(h) * W_win;

                    for (int s = 0; s < valid_len; ++s) {
                        const float* ks = kc + static_cast<size_t>(s) * HD_gqa;
                        double dot = 0.0;
                        for (int d = 0; d < HD_gqa; ++d) {
                            dot += static_cast<double>(qh[d]) * static_cast<double>(ks[d]);
                        }
                        scores[s] = static_cast<float>(dot * static_cast<double>(inv_sqrt_hd));
                    }
                    softmax_inplace(scores, valid_len);

                    float* yh = attn_out_.data() + h * HD_gqa;
                    for (int d = 0; d < HD_gqa; ++d) {
                        double acc = 0.0;
                        for (int s = 0; s < valid_len; ++s) {
                            acc += static_cast<double>(scores[s]) *
                                   static_cast<double>(vc[static_cast<size_t>(s) * HD_gqa + d]);
                        }
                        yh[d] = static_cast<float>(acc);
                    }
                }
            });
        }

        // Optional SubLN (GLA + v0.1/v0.2 GQA; bypassed on v0.3 EXAONE-4.0 GQA) + o_proj + residual add
        const float* o_in = attn_out_.data();
        if (lw.sub_ln_w != nullptr) {
            if (use_avx2) {
                rmsnorm_avx2(attn_out_.data(), lw.sub_ln_w, attn_norm_.data(), D, cfg_.norm_eps);
            } else {
                rmsnorm_scalar(attn_out_.data(), lw.sub_ln_w, attn_norm_.data(), D, cfg_.norm_eps);
            }
            o_in = attn_norm_.data();
        }
        float scale_o = use_avx2
                            ? quantize_act_int8_avx2(o_in, q_act_d_.data(), D, D_pad3)
                            : quantize_act_int8_scalar(o_in, q_act_d_.data(), D, D_pad3);
        if (use_avx2) {
            build_lut_3trit(q_act_d_.data(), G3_D, lut3_d_.data());
        }
        const size_t o_bytes = lw.o_proj.idx_bytes + lw.o_proj.sign_bytes;
        pool.parallel_rows_work(D, 16, o_bytes, WorkHint::DRAM_STREAM, [&](int, int r0, int r1) {
            if (use_avx2) gemv_3trit_fp32_avx2(lw.o_proj, lut3_d_.data(), scale_o, mixer_out_.data(), r0, r1);
            else gemv_3trit_fp32_scalar(lw.o_proj, q_act_d_.data(), scale_o, mixer_out_.data(), r0, r1);
        });
        if (is_qk_reorder_ln_) {
            if (use_avx2) {
                rmsnorm_avx2(mixer_out_.data(), lw.post_mixer_norm_w, x_norm_.data(), D, cfg_.norm_eps);
            } else {
                rmsnorm_scalar(mixer_out_.data(), lw.post_mixer_norm_w, x_norm_.data(), D, cfg_.norm_eps);
            }
            for (int d = 0; d < D; ++d) x_[d] += x_norm_[d];
        } else {
            for (int d = 0; d < D; ++d) x_[d] += mixer_out_[d];
        }

        if (track_time) t_local.mixers_us += now_us() - t_mix0;

        // --- Stage B: Norm2 (pre_ln) + Tier 0 Shared Spine (L3 2-Trit) + Tier 1 Sparse Micro-Blocks (3-Trit) ---
        double t_ffn0 = track_time ? now_us() : 0.0;

        const float* ffn_in = nullptr;
        if (!is_qk_reorder_ln_) {
            if (use_avx2) {
                rmsnorm_avx2(x_.data(), lw.norm2_w, x_norm_.data(), D, cfg_.norm_eps);
            } else {
                rmsnorm_scalar(x_.data(), lw.norm2_w, x_norm_.data(), D, cfg_.norm_eps);
            }
            ffn_in = x_norm_.data();
        } else {
            ffn_in = x_.data();
        }

        float scale_ffn = use_avx2
                              ? quantize_act_int8_avx2(ffn_in, q_act_d_.data(), D, D_pad3)
                              : quantize_act_int8_scalar(ffn_in, q_act_d_.data(), D, D_pad3);

        // Tier 0 Shared Spine (L3-resident -> 6P pool in dynamic mode!)
        if (lw.has_shared) {
            const int Ds = static_cast<int>(cfg_.d_shared);
            if (use_avx2) build_lut_2trit(q_act_d_.data(), G2_D, lut2_d_.data());

            pool.parallel_rows_work(Ds, 16, lw.shared_up.data_bytes, WorkHint::L3_SMALL, [&](int, int r0, int r1) {
                if (use_avx2) gemv_2trit_fp32_avx2(lw.shared_up, lut2_d_.data(), scale_ffn, spine_h_.data(), r0, r1);
                else gemv_2trit_fp32_scalar(lw.shared_up, q_act_d_.data(), scale_ffn, spine_h_.data(), r0, r1);
                for (int r = r0; r < r1; ++r) {
                    float v = spine_h_[r];
                    spine_h_[r] = (v > 0.0f) ? (v * v) : 0.0f;
                }
            });

            float scale_sh = use_avx2
                                 ? quantize_act_int8_avx2(spine_h_.data(), q_act_shared_.data(), Ds, Ds)
                                 : quantize_act_int8_scalar(spine_h_.data(), q_act_shared_.data(), Ds, Ds);
            if (use_avx2) build_lut_2trit(q_act_shared_.data(), Ds / 2, lut2_sh_.data());

            pool.parallel_rows_work(D, 16, lw.shared_down.data_bytes, WorkHint::L3_SMALL, [&](int, int r0, int r1) {
                if (use_avx2) gemv_2trit_fp32_avx2(lw.shared_down, lut2_sh_.data(), scale_sh, spine_out_.data(), r0, r1);
                else gemv_2trit_fp32_scalar(lw.shared_down, q_act_shared_.data(), scale_sh, spine_out_.data(), r0, r1);
            });
        }
        double t_spine_end = track_time ? now_us() : 0.0;
        if (track_time) t_local.tier0_spine_us += (lw.has_shared ? (t_spine_end - t_ffn0) : 0.0);

        // Tier 1 Sparse Micro-Block FFN (Router -> 6P in dynamic mode; Up/Down -> DRAM stream)
        double t_sparse0 = track_time ? now_us() : 0.0;

        const size_t router_bytes = static_cast<size_t>(E) * D * sizeof(float);
        if (router_bytes >= 64ULL * 1024ULL) {
            pool.parallel_rows_work(E, 1, router_bytes, WorkHint::L3_SMALL, [&](int, int r0, int r1) {
                if (use_avx2) gemv_fp32_avx2(lw.router_w, ffn_in, nullptr, router_logits_.data(), E, D, r0, r1);
                else gemv_fp32_scalar(lw.router_w, ffn_in, nullptr, router_logits_.data(), E, D, r0, r1);
            });
        } else {
            if (use_avx2) {
                gemv_fp32_avx2(lw.router_w, ffn_in, nullptr, router_logits_.data(), E, D, 0, E);
            } else {
                gemv_fp32_scalar(lw.router_w, ffn_in, nullptr, router_logits_.data(), E, D, 0, E);
            }
        }
        std::memcpy(router_probs_.data(), router_logits_.data(), static_cast<size_t>(E) * sizeof(float));
        softmax_inplace(router_probs_.data(), E);

        // Select Top-K using (logits + router_bias) in bias mode, gate strictly with unbiased softmax(logits)
        std::pair<float, int>* cptr = router_cands_.data();
        for (int e = 0; e < E; ++e) {
            float sel = router_logits_[e] + (lw.router_bias ? lw.router_bias[e] : 0.0f);
            cptr[e] = {sel, e};
        }
        std::partial_sort(
            cptr, cptr + K_top, cptr + E,
            [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });

        struct ActiveBlock {
            int id;
            float weight;
        };
        ActiveBlock active[16];
        std::vector<ActiveBlock> active_vec;
        ActiveBlock* aptr = active;
        if (K_top > 16) {
            active_vec.resize(K_top);
            aptr = active_vec.data();
        }
        float w_sum = 0.0f;
        for (int m = 0; m < K_top; ++m) {
            int bid = cptr[m].second;
            float pw = router_probs_[bid];
            aptr[m] = {bid, pw};
            w_sum += pw;
        }
        float inv_wsum = 1.0f / (w_sum + 1e-9f);
        for (int m = 0; m < K_top; ++m) aptr[m].weight *= inv_wsum;

        // Sort active micro-blocks in ascending memory address order (block_id ascending)
        std::sort(aptr, aptr + K_top, [](const ActiveBlock& a, const ActiveBlock& b) {
            return a.id < b.id;
        });

        // Build 3-Trit LUT for x_norm ONCE, then dispatch all K_top Up projections in ONE parallel_rows call
        if (use_avx2) build_lut_3trit(q_act_d_.data(), G3_D, lut3_d_.data());

        // Prefetch first 1-2 active w_up blocks ahead
        if (prefetch != PrefetchMode::NONE) {
            for (int pf = 0; pf < std::min(2, K_top); ++pf) {
                prefetch_3trit_matrix(lw.w_up[aptr[pf].id], prefetch);
            }
        }

        const int total_up_rows = K_top * B_ff;
        const size_t sparse_up_bytes =
            static_cast<size_t>(K_top) * (lw.w_up[0].idx_bytes + lw.w_up[0].sign_bytes);
        pool.parallel_rows_work(total_up_rows, 16, sparse_up_bytes, WorkHint::DRAM_STREAM, [&](int, int r0, int r1) {
            int cur = r0;
            while (cur < r1) {
                int m = cur / B_ff;
                int local_r0 = cur % B_ff;
                int local_r1 = std::min(B_ff, local_r0 + (r1 - cur));
                int bid = aptr[m].id;

                if (prefetch != PrefetchMode::NONE && local_r0 == 0 && m + 2 < K_top) {
                    prefetch_3trit_matrix(lw.w_up[aptr[m + 2].id], prefetch);
                }

                float* h_dst = sparse_h_.data() + m * B_ff;
                if (use_avx2) {
                    gemv_3trit_fp32_avx2(lw.w_up[bid], lut3_d_.data(), scale_ffn, h_dst, local_r0, local_r1);
                } else {
                    gemv_3trit_fp32_scalar(lw.w_up[bid], q_act_d_.data(), scale_ffn, h_dst, local_r0, local_r1);
                }
                for (int r = local_r0; r < local_r1; ++r) {
                    float v = h_dst[r];
                    h_dst[r] = (v > 0.0f) ? (v * v) : 0.0f;
                }
                cur += (local_r1 - local_r0);
            }
        });

        // Quantize each active block's ReLU^2 hidden vector (128 -> padded to 129 with 0-trit!) & build tiny LUTs
        for (int m = 0; m < K_top; ++m) {
            int8_t* qm = q_act_blocks_.data() + m * B_pad3;
            const float* hm = sparse_h_.data() + m * B_ff;
            scale_blocks_[m] = use_avx2
                                   ? quantize_act_int8_avx2(hm, qm, B_ff, B_pad3)
                                   : quantize_act_int8_scalar(hm, qm, B_ff, B_pad3);
            if (use_avx2) {
                build_lut_3trit(qm, G3_B, lut3_blk_.data() + m * G3_B);
            }
        }

        if (prefetch != PrefetchMode::NONE) {
            for (int pf = 0; pf < std::min(2, K_top); ++pf) {
                prefetch_3trit_matrix(lw.w_down[aptr[pf].id], prefetch);
            }
        }

        // Dispatch all K_top Down projections in ONE parallel_rows_work call over output rows [0, D)
        const size_t sparse_down_bytes =
            static_cast<size_t>(K_top) * (lw.w_down[0].idx_bytes + lw.w_down[0].sign_bytes);
        pool.parallel_rows_work(D, 16, sparse_down_bytes, WorkHint::DRAM_STREAM, [&](int, int r0, int r1) {
            for (int m = 0; m < K_top; ++m) {
                if (prefetch != PrefetchMode::NONE && m + 2 < K_top) {
                    // Prefetch upcoming block's rows for this worker slice
                    const Packed3TritMatrix& next_mat = lw.w_down[aptr[m + 2].id];
                    const int t0 = r0 / 16, t1 = r1 / 16;
                    const char* pi = reinterpret_cast<const char*>(next_mat.idx_data + static_cast<size_t>(t0) * next_mat.groups * 8);
                    size_t nbi = static_cast<size_t>(t1 - t0) * next_mat.groups * 8;
                    if (prefetch == PrefetchMode::NTA) {
                        for (size_t off = 0; off < nbi; off += 64) _mm_prefetch(pi + off, _MM_HINT_NTA);
                    } else {
                        for (size_t off = 0; off < nbi; off += 64) _mm_prefetch(pi + off, _MM_HINT_T0);
                    }
                }
                int bid = aptr[m].id;
                float gw = aptr[m].weight;
                bool accum = (m > 0);
                if (use_avx2) {
                    gemv_3trit_fp32_avx2(
                        lw.w_down[bid], lut3_blk_.data() + m * G3_B, scale_blocks_[m],
                        ffn_out_.data(), r0, r1, accum, gw);
                } else {
                    gemv_3trit_fp32_scalar(
                        lw.w_down[bid], q_act_blocks_.data() + m * B_pad3, scale_blocks_[m],
                        ffn_out_.data(), r0, r1, accum, gw);
                }
            }
        });

        if (lw.has_shared) {
            for (int d = 0; d < D; ++d) ffn_out_[d] += spine_out_[d];
        }
        if (is_qk_reorder_ln_) {
            if (use_avx2) {
                rmsnorm_avx2(ffn_out_.data(), lw.post_ffn_norm_w, x_norm_.data(), D, cfg_.norm_eps);
            } else {
                rmsnorm_scalar(ffn_out_.data(), lw.post_ffn_norm_w, x_norm_.data(), D, cfg_.norm_eps);
            }
            for (int d = 0; d < D; ++d) x_[d] += x_norm_[d];
        } else {
            for (int d = 0; d < D; ++d) x_[d] += ffn_out_[d];
        }

        if (track_time) t_local.tier1_sparse_us += now_us() - t_sparse0;

        // --- Stage C: Tier 2 RAM-Resident Product Key Memory (65K v0.2 & 262,144-slot v0.3) ---
        if (lw.has_pkm) {
            double t_pkm0 = track_time ? now_us() : 0.0;
            const int ph = static_cast<int>(cfg_.pkm_heads);
            const int pkd = static_cast<int>(cfg_.pkm_key_dim);
            const int sub_kd = pkd / 2;
            const int nk = static_cast<int>(cfg_.pkm_n_keys);
            const int sub_tk = static_cast<int>(cfg_.pkm_sub_topk);
            const int pkm_tk = static_cast<int>(cfg_.pkm_top_k);

            const size_t pkm_q_bytes = static_cast<size_t>(ph * pkd) * D * sizeof(float);
            if (pkm_q_bytes >= 64ULL * 1024ULL) {
                pool.parallel_rows_work(ph * pkd, 16, pkm_q_bytes, WorkHint::AUTO, [&](int, int r0, int r1) {
                    if (use_avx2) {
                        gemv_fp32_avx2(lw.pkm_q_proj_w, x_.data(), nullptr, pkm_q_.data(), ph * pkd, D, r0, r1);
                    } else {
                        gemv_fp32_scalar(lw.pkm_q_proj_w, x_.data(), nullptr, pkm_q_.data(), ph * pkd, D, r0, r1);
                    }
                });
            } else {
                if (use_avx2) {
                    gemv_fp32_avx2(lw.pkm_q_proj_w, x_.data(), nullptr, pkm_q_.data(), ph * pkd, D, 0, ph * pkd);
                } else {
                    gemv_fp32_scalar(lw.pkm_q_proj_w, x_.data(), nullptr, pkm_q_.data(), ph * pkd, D, 0, ph * pkd);
                }
            }

            pkm_global_cands_.clear();
            for (int h = 0; h < ph; ++h) {
                float* q1 = pkm_q_.data() + h * pkd;
                float* q2 = q1 + sub_kd;
                l2_norm_inplace(q1, sub_kd);
                l2_norm_inplace(q2, sub_kd);

                float lt = std::clamp(lw.pkm_log_temp[h], -2.0f, 4.5f);
                float temp = std::exp(lt);

                const float* k1_h = lw.pkm_keys1_norm.data() + static_cast<size_t>(h) * nk * sub_kd;
                const float* k2_h = lw.pkm_keys2_norm.data() + static_cast<size_t>(h) * nk * sub_kd;

                if (use_avx2) {
                    gemv_fp32_avx2(k1_h, q1, nullptr, pkm_s1_.data(), nk, sub_kd, 0, nk);
                    gemv_fp32_avx2(k2_h, q2, nullptr, pkm_s2_.data(), nk, sub_kd, 0, nk);
                } else {
                    gemv_fp32_scalar(k1_h, q1, nullptr, pkm_s1_.data(), nk, sub_kd, 0, nk);
                    gemv_fp32_scalar(k2_h, q2, nullptr, pkm_s2_.data(), nk, sub_kd, 0, nk);
                }

                for (int k = 0; k < nk; ++k) {
                    pkm_sub1_[k] = {pkm_s1_[k] * temp, k};
                    pkm_sub2_[k] = {pkm_s2_[k] * temp, k};
                }
                auto cmp = [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                    if (a.first != b.first) return a.first > b.first;
                    return a.second < b.second;
                };
                std::partial_sort(pkm_sub1_.begin(), pkm_sub1_.begin() + sub_tk, pkm_sub1_.end(), cmp);
                std::partial_sort(pkm_sub2_.begin(), pkm_sub2_.begin() + sub_tk, pkm_sub2_.end(), cmp);

                for (int a = 0; a < sub_tk; ++a) {
                    for (int b = 0; b < sub_tk; ++b) {
                        pkm_global_cands_.push_back(
                            {pkm_sub1_[a].first + pkm_sub2_[b].first,
                             static_cast<int32_t>(pkm_sub1_[a].second * nk + pkm_sub2_[b].second)});
                    }
                }
            }

            std::partial_sort(
                pkm_global_cands_.begin(), pkm_global_cands_.begin() + pkm_tk, pkm_global_cands_.end(),
                [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
                    if (a.first != b.first) return a.first > b.first;
                    return a.second < b.second;
                });

            for (int k = 0; k < pkm_tk; ++k) {
                pkm_slot_w_[k] = pkm_global_cands_[k].first;
                pkm_slot_idx_[k] = pkm_global_cands_[k].second;
            }
            softmax_inplace(pkm_slot_w_.data(), pkm_tk);

            if (use_avx2) {
                pkm_gather_int8_avx2(
                    lw.pkm_values_q, lw.pkm_values_scales,
                    pkm_slot_idx_.data(), pkm_slot_w_.data(), pkm_tk, D, lw.pkm_gate, x_.data());
            } else {
                pkm_gather_int8_scalar(
                    lw.pkm_values_q, lw.pkm_values_scales,
                    pkm_slot_idx_.data(), pkm_slot_w_.data(), pkm_tk, D, lw.pkm_gate, x_.data());
            }

            if (track_time) t_local.tier2_pkm_us += now_us() - t_pkm0;
        }

        if (layer_hiddens_out) {
            std::memcpy(
                layer_hiddens_out + static_cast<size_t>(l_idx) * D,
                x_.data(),
                static_cast<size_t>(D) * sizeof(float));
        }
    }

    // --- Stage D: Final RMSNorm + lm_head (v0.2 single & v0.3 confidence-gated TwoStageLMHead) ---
    double t_lm0 = track_time ? now_us() : 0.0;
    if (use_avx2) {
        rmsnorm_avx2(x_.data(), norm_f_w_, x_norm_.data(), D, cfg_.norm_eps);
    } else {
        rmsnorm_scalar(x_.data(), norm_f_w_, x_norm_.data(), D, cfg_.norm_eps);
    }

    if (lm_mode != LMHeadMode::SKIP && logits_out != nullptr) {
        const int V = static_cast<int>(cfg_.vocab_size);
        const int resolved_hot = (hot_vocab_size > 0)
                                     ? hot_vocab_size
                                     : (cfg_.hot_vocab_size > 0 ? static_cast<int>(cfg_.hot_vocab_size) : 4096);
        const int V_hot = std::min(std::max(resolved_hot, 16), V);
        const float resolved_thresh = (conf_threshold >= 0.0f)
                                          ? conf_threshold
                                          : (cfg_.hot_conf_threshold > 0.0f ? cfg_.hot_conf_threshold : 0.85f);

        const bool can_use_hot_int4 =
            (lm_head_hot_int4_w_ != nullptr && lm_head_hot_int4_rows_ >= V_hot);

        if (lm_mode == LMHeadMode::INT4_HOT_INT8_COLD && can_use_hot_int4 && lm_head_int8_w_ != nullptr) {
            float scale_lm = use_avx2
                                 ? quantize_act_int8_avx2(x_norm_.data(), q_act_d_.data(), D, D)
                                 : quantize_act_int8_scalar(x_norm_.data(), q_act_d_.data(), D, D);
            const size_t hot_bytes = static_cast<size_t>(V_hot) * (static_cast<size_t>(D / 2) + sizeof(float));

            // Stage 1: L3-resident INT4 Hot partition [0 .. V_hot) -> 6P pool in dynamic mode
            pool.parallel_rows_work(V_hot, 16, hot_bytes, WorkHint::L3_SMALL, [&](int, int r0, int r1) {
                if (use_avx2) {
                    gemv_int4_rowwise_avx2(lm_head_hot_int4_w_, lm_head_hot_int4_scales_, q_act_d_.data(), scale_lm, logits_out, D, r0, r1);
                } else {
                    gemv_int4_rowwise_scalar(lm_head_hot_int4_w_, lm_head_hot_int4_scales_, q_act_d_.data(), scale_lm, logits_out, D, r0, r1);
                }
            });

            int32_t best_tok = 0;
            float hot_conf = use_avx2
                                 ? hot_softmax_confidence_avx2(logits_out, V_hot, &best_tok)
                                 : hot_softmax_confidence_scalar(logits_out, V_hot, &best_tok);

            if (V_hot >= V || hot_conf >= resolved_thresh) {
                if (two_stage_out) {
                    two_stage_out->predicted_token = best_tok;
                    two_stage_out->hot_conf = hot_conf;
                    two_stage_out->early_exit = true;
                    two_stage_out->cold_computed = false;
                }
            } else {
                // Stage 2: Cold INT8 partition [V_hot .. V) -> 14T asymmetric DRAM pool
                const int V_cold = V - V_hot;
                const size_t cold_bytes = static_cast<size_t>(V_cold) * (static_cast<size_t>(D) + sizeof(float));
                pool.parallel_rows_work(V_cold, 16, cold_bytes, WorkHint::DRAM_STREAM, [&](int, int c0, int c1) {
                    int r0 = V_hot + c0;
                    int r1 = V_hot + c1;
                    if (use_avx2) {
                        gemv_int8_rowwise_avx2(lm_head_int8_w_, lm_head_int8_scales_, q_act_d_.data(), scale_lm, logits_out, D, r0, r1);
                    } else {
                        gemv_int8_rowwise_scalar(lm_head_int8_w_, lm_head_int8_scales_, q_act_d_.data(), scale_lm, logits_out, D, r0, r1);
                    }
                });
                float best_val = logits_out[best_tok];
                for (int v = V_hot; v < V; ++v) {
                    if (logits_out[v] > best_val) {
                        best_val = logits_out[v];
                        best_tok = static_cast<int32_t>(v);
                    }
                }
                if (two_stage_out) {
                    two_stage_out->predicted_token = best_tok;
                    two_stage_out->hot_conf = hot_conf;
                    two_stage_out->early_exit = false;
                    two_stage_out->cold_computed = true;
                }
            }
        } else if ((lm_mode == LMHeadMode::INT4_HOT_ONLY || lm_mode == LMHeadMode::INT4_HOT_COLD) &&
                   can_use_hot_int4 && lm_head_int8_w_ != nullptr) {
            float scale_lm = use_avx2
                                 ? quantize_act_int8_avx2(x_norm_.data(), q_act_d_.data(), D, D)
                                 : quantize_act_int8_scalar(x_norm_.data(), q_act_d_.data(), D, D);
            const size_t hot_bytes = static_cast<size_t>(V_hot) * (static_cast<size_t>(D / 2) + sizeof(float));

            // Stage 1: INT4 Hot slice [0 .. V_hot) -> 6P pool in dynamic mode
            pool.parallel_rows_work(V_hot, 16, hot_bytes, WorkHint::L3_SMALL, [&](int, int r0, int r1) {
                if (use_avx2) {
                    gemv_int4_rowwise_avx2(lm_head_hot_int4_w_, lm_head_hot_int4_scales_, q_act_d_.data(), scale_lm, logits_out, D, r0, r1);
                } else {
                    gemv_int4_rowwise_scalar(lm_head_hot_int4_w_, lm_head_hot_int4_scales_, q_act_d_.data(), scale_lm, logits_out, D, r0, r1);
                }
            });
            int32_t best_hot = 0;
            volatile float hot_conf = use_avx2
                                          ? hot_softmax_confidence_avx2(logits_out, V_hot, &best_hot)
                                          : hot_softmax_confidence_scalar(logits_out, V_hot, &best_hot);
            (void)hot_conf;

            // Stage 2: Cold INT8 remainder [V_hot .. V) -> 14T DRAM pool ONLY on miss
            if (lm_mode == LMHeadMode::INT4_HOT_COLD && V_hot < V) {
                const int V_cold = V - V_hot;
                const size_t cold_bytes = static_cast<size_t>(V_cold) * (static_cast<size_t>(D) + sizeof(float));
                pool.parallel_rows_work(V_cold, 16, cold_bytes, WorkHint::DRAM_STREAM, [&](int, int c0, int c1) {
                    int r0 = V_hot + c0;
                    int r1 = V_hot + c1;
                    if (use_avx2) {
                        gemv_int8_rowwise_avx2(lm_head_int8_w_, lm_head_int8_scales_, q_act_d_.data(), scale_lm, logits_out, D, r0, r1);
                    } else {
                        gemv_int8_rowwise_scalar(lm_head_int8_w_, lm_head_int8_scales_, q_act_d_.data(), scale_lm, logits_out, D, r0, r1);
                    }
                });
            }
        } else if (lm_mode == LMHeadMode::FP32_TWO_STAGE ||
                   (lm_mode == LMHeadMode::INT8_TWO_STAGE && lm_head_int8_w_ != nullptr) ||
                   (lm_mode == LMHeadMode::INT4_HOT_INT8_COLD && lm_head_int8_w_ != nullptr)) {
            const bool use_int8 = (lm_mode != LMHeadMode::FP32_TWO_STAGE);
            float scale_lm = 1.0f;
            if (use_int8) {
                scale_lm = use_avx2
                               ? quantize_act_int8_avx2(x_norm_.data(), q_act_d_.data(), D, D)
                               : quantize_act_int8_scalar(x_norm_.data(), q_act_d_.data(), D, D);
            }
            const size_t hot_bytes = use_int8
                                         ? static_cast<size_t>(V_hot) * (static_cast<size_t>(D) + sizeof(float))
                                         : static_cast<size_t>(V_hot) * static_cast<size_t>(D) * sizeof(float);

            // Stage 1: Compute Hot partition [0 .. V_hot) -> 6P pool in dynamic mode
            pool.parallel_rows_work(V_hot, 16, hot_bytes, WorkHint::L3_SMALL, [&](int, int r0, int r1) {
                if (use_int8) {
                    if (use_avx2) {
                        gemv_int8_rowwise_avx2(lm_head_int8_w_, lm_head_int8_scales_, q_act_d_.data(), scale_lm, logits_out, D, r0, r1);
                    } else {
                        gemv_int8_rowwise_scalar(lm_head_int8_w_, lm_head_int8_scales_, q_act_d_.data(), scale_lm, logits_out, D, r0, r1);
                    }
                } else {
                    if (use_avx2) {
                        gemv_fp32_avx2(lm_head_fp32_w_, x_norm_.data(), nullptr, logits_out, V, D, r0, r1);
                    } else {
                        gemv_fp32_scalar(lm_head_fp32_w_, x_norm_.data(), nullptr, logits_out, V, D, r0, r1);
                    }
                }
            });

            int32_t best_tok = 0;
            float hot_conf = use_avx2
                                 ? hot_softmax_confidence_avx2(logits_out, V_hot, &best_tok)
                                 : hot_softmax_confidence_scalar(logits_out, V_hot, &best_tok);

            if (V_hot >= V || hot_conf >= resolved_thresh) {
                // Early Exit: skip Cold partition completely!
                if (two_stage_out) {
                    two_stage_out->predicted_token = best_tok;
                    two_stage_out->hot_conf = hot_conf;
                    two_stage_out->early_exit = true;
                    two_stage_out->cold_computed = false;
                }
            } else {
                // Confidence below threshold -> evaluate Cold partition [V_hot .. V) on 14T DRAM pool
                const int V_cold = V - V_hot;
                const size_t cold_bytes = use_int8
                                              ? static_cast<size_t>(V_cold) * (static_cast<size_t>(D) + sizeof(float))
                                              : static_cast<size_t>(V_cold) * static_cast<size_t>(D) * sizeof(float);
                pool.parallel_rows_work(V_cold, 16, cold_bytes, WorkHint::DRAM_STREAM, [&](int, int c0, int c1) {
                    int r0 = V_hot + c0;
                    int r1 = V_hot + c1;
                    if (use_int8) {
                        if (use_avx2) {
                            gemv_int8_rowwise_avx2(lm_head_int8_w_, lm_head_int8_scales_, q_act_d_.data(), scale_lm, logits_out, D, r0, r1);
                        } else {
                            gemv_int8_rowwise_scalar(lm_head_int8_w_, lm_head_int8_scales_, q_act_d_.data(), scale_lm, logits_out, D, r0, r1);
                        }
                    } else {
                        if (use_avx2) {
                            gemv_fp32_avx2(lm_head_fp32_w_, x_norm_.data(), nullptr, logits_out, V, D, r0, r1);
                        } else {
                            gemv_fp32_scalar(lm_head_fp32_w_, x_norm_.data(), nullptr, logits_out, V, D, r0, r1);
                        }
                    }
                });
                float best_val = logits_out[best_tok];
                for (int v = V_hot; v < V; ++v) {
                    if (logits_out[v] > best_val) {
                        best_val = logits_out[v];
                        best_tok = static_cast<int32_t>(v);
                    }
                }
                if (two_stage_out) {
                    two_stage_out->predicted_token = best_tok;
                    two_stage_out->hot_conf = hot_conf;
                    two_stage_out->early_exit = false;
                    two_stage_out->cold_computed = true;
                }
            }
        } else if ((lm_mode == LMHeadMode::INT8_HOT_ONLY || lm_mode == LMHeadMode::INT8_HOT_COLD) &&
                   lm_head_int8_w_ != nullptr) {
            float scale_lm = use_avx2
                                 ? quantize_act_int8_avx2(x_norm_.data(), q_act_d_.data(), D, D)
                                 : quantize_act_int8_scalar(x_norm_.data(), q_act_d_.data(), D, D);
            const size_t hot_bytes = static_cast<size_t>(V_hot) * (static_cast<size_t>(D) + sizeof(float));
            // Stage 1: Hot rows only -> 6P pool in dynamic mode
            pool.parallel_rows_work(V_hot, 16, hot_bytes, WorkHint::L3_SMALL, [&](int, int r0, int r1) {
                if (use_avx2) {
                    gemv_int8_rowwise_avx2(lm_head_int8_w_, lm_head_int8_scales_, q_act_d_.data(), scale_lm, logits_out, D, r0, r1);
                } else {
                    gemv_int8_rowwise_scalar(lm_head_int8_w_, lm_head_int8_scales_, q_act_d_.data(), scale_lm, logits_out, D, r0, r1);
                }
            });
            int32_t best_hot = 0;
            volatile float hot_conf = use_avx2
                                          ? hot_softmax_confidence_avx2(logits_out, V_hot, &best_hot)
                                          : hot_softmax_confidence_scalar(logits_out, V_hot, &best_hot);
            (void)hot_conf;

            // Stage 2: Cold remainder [V_hot .. V) executed ONLY on miss -> 14T DRAM pool
            if (lm_mode == LMHeadMode::INT8_HOT_COLD && V_hot < V) {
                const int V_cold = V - V_hot;
                const size_t cold_bytes = static_cast<size_t>(V_cold) * (static_cast<size_t>(D) + sizeof(float));
                pool.parallel_rows_work(V_cold, 16, cold_bytes, WorkHint::DRAM_STREAM, [&](int, int c0, int c1) {
                    int r0 = V_hot + c0;
                    int r1 = V_hot + c1;
                    if (use_avx2) {
                        gemv_int8_rowwise_avx2(lm_head_int8_w_, lm_head_int8_scales_, q_act_d_.data(), scale_lm, logits_out, D, r0, r1);
                    } else {
                        gemv_int8_rowwise_scalar(lm_head_int8_w_, lm_head_int8_scales_, q_act_d_.data(), scale_lm, logits_out, D, r0, r1);
                    }
                });
            }
        } else if (lm_mode == LMHeadMode::INT8 && lm_head_int8_w_ != nullptr) {
            float scale_lm = use_avx2
                                 ? quantize_act_int8_avx2(x_norm_.data(), q_act_d_.data(), D, D)
                                 : quantize_act_int8_scalar(x_norm_.data(), q_act_d_.data(), D, D);
            const size_t full_bytes = static_cast<size_t>(V) * (static_cast<size_t>(D) + sizeof(float));
            pool.parallel_rows_work(V, 16, full_bytes, WorkHint::DRAM_STREAM, [&](int, int r0, int r1) {
                if (use_avx2) {
                    gemv_int8_rowwise_avx2(lm_head_int8_w_, lm_head_int8_scales_, q_act_d_.data(), scale_lm, logits_out, D, r0, r1);
                } else {
                    gemv_int8_rowwise_scalar(lm_head_int8_w_, lm_head_int8_scales_, q_act_d_.data(), scale_lm, logits_out, D, r0, r1);
                }
            });
        } else {
            const size_t full_bytes = static_cast<size_t>(V) * static_cast<size_t>(D) * sizeof(float);
            pool.parallel_rows_work(V, 16, full_bytes, WorkHint::DRAM_STREAM, [&](int, int r0, int r1) {
                if (use_avx2) {
                    gemv_fp32_avx2(lm_head_fp32_w_, x_norm_.data(), nullptr, logits_out, V, D, r0, r1);
                } else {
                    gemv_fp32_scalar(lm_head_fp32_w_, x_norm_.data(), nullptr, logits_out, V, D, r0, r1);
                }
            });
        }
    }

    if (track_time) {
        double t_end = now_us();
        t_local.lm_head_us = t_end - t_lm0;
        t_local.total_us = t_end - t_start_total;
        timings_out->add(t_local);
    }
}

}  // namespace tritline
