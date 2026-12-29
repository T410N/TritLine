#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "hal.hpp"
#include "kernels.hpp"
#include "trit_format.hpp"

namespace tritline {

enum class LMHeadMode : uint32_t {
    FP32 = 0,
    INT8 = 1,
    SKIP = 2,                // For Core-only microbenchmarking if desired
    INT8_HOT_ONLY = 3,       // 2-Stage lm_head fixed benchmark early-exit path: Hot INT8 only
    INT8_HOT_COLD = 4,       // 2-Stage lm_head fixed benchmark miss path: Hot INT8 + Cold INT8
    FP32_TWO_STAGE = 5,      // v0.3 real confidence-gated 2-Stage FP32 lm_head (skips Cold if hot_conf >= thresh)
    INT8_TWO_STAGE = 6,      // v0.3 real confidence-gated 2-Stage INT8 lm_head (skips Cold if hot_conf >= thresh)
    INT4_HOT_ONLY = 7,       // 2-Stage lm_head fixed benchmark early-exit path: Hot INT4 only
    INT4_HOT_COLD = 8,       // 2-Stage lm_head fixed benchmark miss path: Hot INT4 + Cold INT8
    INT4_HOT_INT8_COLD = 9,  // v0.3 M2 real confidence-gated 2-Stage: Hot INT4 + Cold INT8
};

struct TwoStageLMStats {
    int32_t predicted_token = -1;
    float hot_conf = 0.0f;
    bool early_exit = false;
    bool cold_computed = false;
};

struct StageTimingsUs {
    double embed_us = 0.0;
    double mixers_us = 0.0;
    double tier0_spine_us = 0.0;
    double tier1_sparse_us = 0.0;
    double tier2_pkm_us = 0.0;
    double lm_head_us = 0.0;
    double total_us = 0.0;

    double core_us() const {
        return embed_us + mixers_us + tier0_spine_us + tier1_sparse_us + tier2_pkm_us;
    }

    void add(const StageTimingsUs& o) {
        embed_us += o.embed_us;
        mixers_us += o.mixers_us;
        tier0_spine_us += o.tier0_spine_us;
        tier1_sparse_us += o.tier1_sparse_us;
        tier2_pkm_us += o.tier2_pkm_us;
        lm_head_us += o.lm_head_us;
        total_us += o.total_us;
    }

    void scale(double factor) {
        embed_us *= factor;
        mixers_us *= factor;
        tier0_spine_us *= factor;
        tier1_sparse_us *= factor;
        tier2_pkm_us *= factor;
        lm_head_us *= factor;
        total_us *= factor;
    }
};

struct LayerWeights {
    int layer_idx = 0;
    bool is_gqa = false;

    const float* norm1_w = nullptr;            // pre_ln (v0.1/v0.2)
    const float* norm2_w = nullptr;            // pre_ln (v0.1/v0.2)
    const float* post_mixer_norm_w = nullptr;  // qk_reorder_ln (v0.3 EXAONE-4.0)
    const float* post_ffn_norm_w = nullptr;    // qk_reorder_ln (v0.3 EXAONE-4.0)
    const float* q_norm_w = nullptr;           // qk_norm (v0.3 EXAONE-4.0, [head_dim])
    const float* k_norm_w = nullptr;           // qk_norm (v0.3 EXAONE-4.0, [head_dim])
    const float* sub_ln_w = nullptr;           // optional (GLA + v0.1/v0.2 GQA; nullptr on v0.3 GQA)

    // Mixers (Tier 1 / Core Mixer 3-Trit Sign-Sym SoA)
    Packed3TritMatrix q_proj;
    Packed3TritMatrix k_proj;
    Packed3TritMatrix v_proj;
    Packed3TritMatrix o_proj;
    const float* decay_w = nullptr;  // GLA only [H, D]
    const float* decay_b = nullptr;  // GLA only [H]

    // Router
    const float* router_w = nullptr;     // [E, D]
    const float* router_bias = nullptr;  // [E] or nullptr

    // Tier 0 Shared Spine (2-Trit / Nibble, L3-resident)
    bool has_shared = false;
    Packed2TritMatrix shared_up;
    Packed2TritMatrix shared_down;

    // Tier 1 Sparse Micro-Blocks (3-Trit Sign-Sym SoA, per-block independent scales)
    std::vector<Packed3TritMatrix> w_up;    // [E] each [block_size, D]
    std::vector<Packed3TritMatrix> w_down;  // [E] each [D, block_size]

    // Tier 2 PKM (only present at pkm_layer_idx)
    bool has_pkm = false;
    const float* pkm_q_proj_w = nullptr;      // [H * key_dim, D]
    std::vector<float> pkm_keys1_norm;        // L2-normalized [H, n_keys, sub_kd]
    std::vector<float> pkm_keys2_norm;        // L2-normalized [H, n_keys, sub_kd]
    const float* pkm_log_temp = nullptr;      // [H]
    float pkm_gate = 0.0f;
    const int8_t* pkm_values_q = nullptr;     // [N, D]
    const float* pkm_values_scales = nullptr; // [N]
};

struct LayerRuntimeState {
    bool is_gqa = false;
    // GLA state: [n_heads * head_dim * head_dim] (128B aligned)
    std::vector<float> gla_state;
    // SlidingWindowGQA ring buffer: [n_kv_heads * window_size * head_dim]
    std::vector<float> k_cache;
    std::vector<float> v_cache;
    int pos = 0;
};

class MiniCoreEngine {
public:
    MiniCoreEngine() = default;
    ~MiniCoreEngine() = default;

    bool load(const std::string& trit_path, bool keep_scalar_ref = true);
    void reset_state();

    const TritHeader& cfg() const { return cfg_; }
    const std::vector<LayerWeights>& layers() const { return layers_; }
    bool is_qk_reorder_ln() const { return is_qk_reorder_ln_; }
    bool use_qk_norm() const { return use_qk_norm_; }
    bool has_hot_int4_lm_head() const { return lm_head_hot_int4_w_ != nullptr && lm_head_hot_int4_rows_ > 0; }
    int hot_int4_rows() const { return lm_head_hot_int4_rows_; }
    int num_gla_layers() const;
    int num_gqa_layers() const;
    int gla_n_heads() const { return gla_n_heads_; }
    int gla_head_dim() const { return gla_head_dim_; }
    int gqa_n_heads() const { return gqa_n_heads_; }
    int gqa_head_dim() const { return gqa_head_dim_; }
    int current_pos() const { return states_.empty() ? 0 : states_[0].pos; }

    // Execute single-token autoregressive decode step.
    // If `layer_hiddens_out` is non-null, writes [n_layers * d_model] post-block hidden states.
    void step(
        int32_t token_id,
        AsymmetricThreadPool& pool,
        KernelBackend backend,
        PrefetchMode prefetch,
        LMHeadMode lm_mode,
        float* logits_out,
        float* layer_hiddens_out = nullptr,
        StageTimingsUs* timings_out = nullptr,
        int hot_vocab_size = -1,
        float conf_threshold = -1.0f,
        TwoStageLMStats* two_stage_out = nullptr);

    // Sequentially inject a multi-token prompt into GLA recurrent states and SlidingGQA ring buffers.
    // Intermediate tokens [0..n-2] use LMHeadMode::SKIP; final token [n-1] computes logits via `lm_mode`.
    void prefill(
        const std::vector<int32_t>& prompt_tokens,
        AsymmetricThreadPool& pool,
        KernelBackend backend,
        PrefetchMode prefetch,
        LMHeadMode lm_mode,
        float* logits_out,
        StageTimingsUs* timings_out = nullptr,
        int hot_vocab_size = -1,
        float conf_threshold = -1.0f,
        TwoStageLMStats* last_two_stage_out = nullptr);

    // Analytical active bytes read per token & L3 state footprint for telemetry/bandwidth reporting
    size_t l3_state_bytes() const;
    size_t mixers_dram_bytes_per_tok() const;
    size_t tier0_spine_l3_bytes_per_tok() const;
    size_t tier1_sparse_dram_bytes_per_tok() const;
    size_t core_dram_bytes_per_tok() const;
    size_t pkm_dram_bytes_per_tok() const;
    size_t lm_head_bytes_per_tok(LMHeadMode mode, int hot_vocab_size = -1) const;

private:
    TritFile file_;
    TritHeader cfg_{};
    int gqa_n_heads_ = 0;
    int gqa_head_dim_ = 0;
    int gla_n_heads_ = 0;
    int gla_head_dim_ = 0;
    int kv_dim_ = 0;
    int n_rep_ = 1;
    bool is_qk_reorder_ln_ = false;
    bool use_qk_norm_ = false;

    const float* tok_emb_w_ = nullptr;
    const float* lm_head_fp32_w_ = nullptr;
    const int8_t* lm_head_int8_w_ = nullptr;
    const float* lm_head_int8_scales_ = nullptr;
    const uint8_t* lm_head_hot_int4_w_ = nullptr;
    const float* lm_head_hot_int4_scales_ = nullptr;
    int lm_head_hot_int4_rows_ = 0;
    const float* norm_f_w_ = nullptr;

    std::vector<float> rope_inv_freq_;
    std::vector<LayerWeights> layers_;
    std::vector<LayerRuntimeState> states_;

    // Scratch arenas (pre-allocated once, zero per-token heap allocations!)
    std::vector<float> x_;
    std::vector<float> x_norm_;
    std::vector<float> q_buf_;
    std::vector<float> k_buf_;
    std::vector<float> v_buf_;
    std::vector<float> attn_out_;
    std::vector<float> attn_norm_;
    std::vector<float> mixer_out_;
    std::vector<float> decay_logits_;
    std::vector<float> router_logits_;
    std::vector<float> router_probs_;
    std::vector<std::pair<float, int>> router_cands_;
    std::vector<float> ffn_out_;
    std::vector<float> spine_h_;
    std::vector<float> spine_out_;
    std::vector<float> sparse_h_;  // [top_k * block_size]
    std::vector<float> pkm_q_;     // [pkm_heads * pkm_key_dim]
    std::vector<float> pkm_s1_;    // [pkm_n_keys]
    std::vector<float> pkm_s2_;    // [pkm_n_keys]
    std::vector<std::pair<float, int32_t>> pkm_global_cands_;
    std::vector<std::pair<float, int>> pkm_sub1_;
    std::vector<std::pair<float, int>> pkm_sub2_;
    std::vector<int32_t> pkm_slot_idx_;
    std::vector<float> pkm_slot_w_;

    std::vector<int8_t> q_act_d_;          // [d_model_padded_3]
    std::vector<int8_t> q_act_shared_;     // [d_shared]
    std::vector<int8_t> q_act_blocks_;     // [top_k * block_size_padded_3]
    std::vector<float> scale_blocks_;      // [top_k]
    std::vector<LutGroupBytes> lut2_d_;    // [d_model / 2]
    std::vector<LutGroupBytes> lut2_sh_;   // [d_shared / 2]
    std::vector<LutGroupBytes> lut3_d_;    // [ceil(d_model / 3)]
    std::vector<LutGroupBytes> lut3_blk_;  // [top_k * ceil(block_size / 3)]
    std::vector<float> gqa_scores_;        // [n_heads * window_size]
};

}  // namespace tritline
