#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace tritline {

constexpr char TVOC_MAGIC[8] = {'T', 'V', 'O', 'C', '0', '0', '0', '1'};
constexpr char TFIX_MAGIC[8] = {'T', 'F', 'I', 'X', '0', '0', '0', '1'};
constexpr uint32_t TVOC_VERSION = 1;

constexpr uint8_t TOKEN_FLAG_ADDED   = 1u << 0;
constexpr uint8_t TOKEN_FLAG_SPECIAL = 1u << 1;

constexpr uint32_t VOCAB_FLAG_USE_REGEX        = 1u << 0;
constexpr uint32_t VOCAB_FLAG_ADD_PREFIX_SPACE = 1u << 1;
constexpr uint32_t VOCAB_FLAG_QWEN2_REGEX      = 1u << 2;

struct VocabHeader {
    char     magic[8];
    uint32_t version;
    uint32_t vocab_size;
    uint32_t num_merges;
    uint32_t num_added_tokens;
    int32_t  bos_id;
    int32_t  eos_id;
    int32_t  pad_id;
    int32_t  unk_id;
    int32_t  eot_id;
    int32_t  alt_eos_id;
    uint32_t flags;
    uint32_t pieces_blob_bytes;
    uint32_t reserved[2];
};
static_assert(sizeof(VocabHeader) == 64, "VocabHeader must be exactly 64 bytes");

// Streaming UTF-8 decoder: buffers incomplete trailing multi-byte UTF-8 sequences
// (e.g., 3-byte Hangul or 4-byte emoji split across BBPE tokens) and emits only complete
// valid UTF-8 chunks immediately. Invalid byte sequences are replaced with U+FFFD per
// Unicode Standard Table 3-7 (maximal subpart).
class Utf8StreamDecoder {
public:
    void reset() { pending_.clear(); }
    std::string push(std::string_view raw_bytes);
    std::string flush();

private:
    std::string pending_;
};

// Zero-dependency C++20 Byte-Level BPE tokenizer matching EXAONE-4.0 / HuggingFace `tokenizers`.
class BpeTokenizer {
public:
    BpeTokenizer() = default;

    bool load(const std::string& vocab_bin_path);
    bool is_loaded() const { return loaded_; }

    uint32_t vocab_size() const { return header_.vocab_size; }
    uint32_t num_merges() const { return header_.num_merges; }
    uint32_t num_added_tokens() const { return header_.num_added_tokens; }
    int32_t bos_id() const { return header_.bos_id; }
    int32_t eos_id() const { return header_.eos_id; }
    int32_t pad_id() const { return header_.pad_id; }
    int32_t unk_id() const { return header_.unk_id; }
    int32_t eot_id() const { return header_.eot_id; }
    int32_t alt_eos_id() const { return header_.alt_eos_id; }

    bool is_added(int32_t token_id) const;
    bool is_special(int32_t token_id) const;
    bool is_eos_like(int32_t token_id) const;

    // Raw decoded bytes for token ID (empty if out of range)
    std::string_view token_bytes(int32_t token_id) const;

    // Exact EXAONE-4.0 BBPE encode: LeftmostLongest added_tokens -> GPT-2 regex -> BPE merges
    std::vector<int32_t> encode(std::string_view text, bool add_bos = false, bool add_eos = false) const;

    // Exact UTF-8 decode (lossless on valid UTF-8; U+FFFD on invalid byte sequences)
    std::string decode(const std::vector<int32_t>& ids, bool skip_special_tokens = false) const;
    std::string_view decode_token_bytes(int32_t token_id, bool skip_special_tokens = false) const;

private:
    struct MergeSlot {
        uint64_t key = 0;         // ((uint64_t(left) + 1) << 32) | right  (0 = empty)
        uint32_t rank = 0;
        uint32_t merged_id = 0;
    };

    struct TrieEdge {
        uint8_t ch;
        int32_t next;
    };

    struct TrieNode {
        int32_t token_id = -1;
        std::vector<TrieEdge> children;
    };

    bool lookup_merge(uint32_t left_id, uint32_t right_id, uint32_t& out_rank, uint32_t& out_merged) const;
    void insert_added_trie(std::string_view bytes, int32_t token_id);
    int32_t match_added_longest(std::string_view text, size_t pos, size_t& out_len) const;
    void encode_plain_segment(std::string_view seg, std::vector<int32_t>& out) const;
    void bpe_encode_chunk(std::string_view chunk, std::vector<int32_t>& out) const;

    bool loaded_ = false;
    VocabHeader header_{};
    uint32_t byte_to_token_id_[256]{};
    std::vector<uint32_t> piece_offsets_;
    std::vector<uint8_t> token_flags_;
    std::vector<uint8_t> pieces_blob_;

    // Power-of-2 open-addressing hash table for O(1) merge pair lookup
    std::vector<MergeSlot> merge_table_;
    size_t merge_mask_ = 0;

    // Compact byte-Trie for O(N) LeftmostLongest added_token matching
    std::vector<TrieNode> added_trie_;
    bool added_first_byte_[256]{};
};

}  // namespace tritline
