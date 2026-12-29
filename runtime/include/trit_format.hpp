#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace tritline {

constexpr char TRIT_MAGIC[8] = {'T', 'R', 'I', 'T', '0', '0', '0', '2'};
constexpr uint32_t TRIT_VERSION = 2;
constexpr uint32_t TRIT_VERSION_V2 = 2;
constexpr uint32_t TRIT_VERSION_V3 = 3;
constexpr size_t TRIT_ALIGN = 128;

enum TritArchFlags : uint32_t {
    ARCH_FLAG_QK_REORDER_LN  = 1u << 0,
    ARCH_FLAG_QK_NORM        = 1u << 1,
    ARCH_FLAG_NO_GQA_SUB_LN  = 1u << 2,
    ARCH_FLAG_ROPE_INV_FREQ  = 1u << 3,
    ARCH_FLAG_MIXED_HEAD_DIM = 1u << 4,
};

enum TritTier : uint32_t {
    TIER_CORE_MIXER = 0,
    TIER_TIER0_SPINE = 1,
    TIER_TIER1_SPARSE = 2,
    TIER_TIER2_PKM = 3,
    TIER_AUX_FP = 4,
    TIER_LM_HEAD = 5,
};

enum TritDtype : uint32_t {
    DTYPE_FP32 = 0,
    DTYPE_INT8_SYM_ROW = 1,
    DTYPE_TRIT_4PACK = 2,
    DTYPE_TRIT_5PACK = 3,
    DTYPE_INT4_SYM_ROW = 4,
};

struct alignas(8) TritHeader {
    char magic[8];
    uint32_t version;
    uint32_t num_tensors;
    uint64_t table_offset;
    uint64_t payload_offset;
    uint32_t vocab_size;
    uint32_t d_model;
    uint32_t n_layers;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t window_size;
    uint32_t d_shared;
    uint32_t n_blocks;
    uint32_t block_size;
    uint32_t top_k;
    uint32_t load_balance_mode;  // 0 = aux, 1 = bias
    uint32_t use_pkm;
    uint32_t pkm_layer_idx;
    uint32_t pkm_n_keys;
    uint32_t pkm_heads;
    uint32_t pkm_key_dim;
    uint32_t pkm_sub_topk;
    uint32_t pkm_top_k;
    uint32_t layer_mask;  // bit i == 1 -> GQA, 0 -> GLA
    float rope_theta;
    float norm_eps;
    uint32_t arch_flags;          // v0.3 bitmask (0 in legacy v0.2 files)
    uint32_t hot_vocab_size;      // v0.3 2-Stage lm_head Hot slice (0 in v0.2)
    float hot_conf_threshold;     // v0.3 early-exit confidence threshold (0.0 in v0.2)

    bool is_qk_reorder_ln() const { return (arch_flags & ARCH_FLAG_QK_REORDER_LN) != 0; }
    bool has_qk_norm() const { return (arch_flags & ARCH_FLAG_QK_NORM) != 0; }
    bool no_gqa_sub_ln() const { return (arch_flags & ARCH_FLAG_NO_GQA_SUB_LN) != 0; }
    bool has_rope_inv_freq() const { return (arch_flags & ARCH_FLAG_ROPE_INV_FREQ) != 0; }
    bool has_mixed_head_dim() const { return (arch_flags & ARCH_FLAG_MIXED_HEAD_DIM) != 0; }
    uint32_t encoded_gla_n_heads() const { return (arch_flags >> 16) & 0xFFu; }
};
static_assert(sizeof(TritHeader) == 128, "TritHeader must be exactly 128 bytes");

struct alignas(8) TritTensorDesc {
    char name[64];
    uint32_t tier_id;
    uint32_t dtype;
    uint32_t ndims;
    uint32_t shape[4];
    uint32_t pad0;
    uint64_t data_offset;
    uint64_t data_bytes;
    uint64_t scale_offset;
    uint64_t scale_bytes;
};
static_assert(sizeof(TritTensorDesc) == 128, "TritTensorDesc must be exactly 128 bytes");

struct TensorView {
    const TritTensorDesc* desc = nullptr;
    const uint8_t* data = nullptr;
    const float* scales = nullptr;
    size_t num_scales = 0;

    const float* as_fp32() const { return reinterpret_cast<const float*>(data); }
    const int8_t* as_int8() const { return reinterpret_cast<const int8_t*>(data); }
};

class TritFile {
public:
    TritFile() = default;
    ~TritFile();
    TritFile(const TritFile&) = delete;
    TritFile& operator=(const TritFile&) = delete;

    bool load(const std::string& path);
    const TritHeader& header() const { return header_; }
    bool has_tensor(const std::string& name) const;
    TensorView get_tensor(const std::string& name) const;
    const std::vector<TritTensorDesc>& descriptors() const { return descs_; }
    size_t file_size() const { return file_size_; }

private:
    void* mapped_ = nullptr;
    size_t file_size_ = 0;
    int fd_ = -1;
    TritHeader header_{};
    std::vector<TritTensorDesc> descs_;
    std::unordered_map<std::string, size_t> index_;
};

// Canonical disk unpacking helpers -> signed int8 {-1, 0, +1}
void unpack_trits_4(const uint8_t* packed, int8_t* out, size_t rows, size_t cols);
void unpack_trits_5(const uint8_t* packed, int8_t* out, size_t rows, size_t cols);

// 128-byte aligned heap allocation helpers
void* aligned_alloc_128(size_t bytes);
void aligned_free_128(void* ptr);

}  // namespace tritline
