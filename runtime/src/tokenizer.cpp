#include "tokenizer.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <queue>
#include <utility>

#include "unicode_tables.hpp"

namespace tritline {

namespace {

inline bool is_utf8_cont(uint8_t b) {
    return (b & 0xC0u) == 0x80u;
}

inline size_t pad4(size_t n) {
    return (4u - (n % 4u)) % 4u;
}

inline uint64_t make_merge_key(uint32_t left_id, uint32_t right_id) {
    return ((static_cast<uint64_t>(left_id) + 1ULL) << 32) | static_cast<uint64_t>(right_id);
}

inline uint64_t mix_u64(uint64_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return k;
}

struct CpSpan {
    uint32_t cp;
    uint32_t byte_off;
    uint32_t byte_len;
};

void decode_utf8_spans(std::string_view seg, std::vector<CpSpan>& spans) {
    spans.clear();
    spans.reserve(seg.size());
    const size_t n = seg.size();
    size_t i = 0;
    while (i < n) {
        uint8_t b0 = static_cast<uint8_t>(seg[i]);
        if (b0 < 0x80u) {
            spans.push_back({static_cast<uint32_t>(b0), static_cast<uint32_t>(i), 1u});
            i += 1;
        } else if (b0 >= 0xC2u && b0 <= 0xDFu && i + 1 < n) {
            uint8_t b1 = static_cast<uint8_t>(seg[i + 1]);
            if (is_utf8_cont(b1)) {
                uint32_t cp = ((static_cast<uint32_t>(b0 & 0x1Fu)) << 6) | (b1 & 0x3Fu);
                spans.push_back({cp, static_cast<uint32_t>(i), 2u});
                i += 2;
                continue;
            }
            spans.push_back({0xFFFDu, static_cast<uint32_t>(i), 1u});
            i += 1;
        } else if (b0 >= 0xE0u && b0 <= 0xEFu && i + 2 < n) {
            uint8_t b1 = static_cast<uint8_t>(seg[i + 1]);
            uint8_t b2 = static_cast<uint8_t>(seg[i + 2]);
            bool b1_ok = (b0 == 0xE0u) ? (b1 >= 0xA0u && b1 <= 0xBFu)
                         : (b0 == 0xEDu) ? (b1 >= 0x80u && b1 <= 0x9Fu)
                                         : is_utf8_cont(b1);
            if (b1_ok && is_utf8_cont(b2)) {
                uint32_t cp = ((static_cast<uint32_t>(b0 & 0x0Fu)) << 12) |
                              ((static_cast<uint32_t>(b1 & 0x3Fu)) << 6) |
                              (b2 & 0x3Fu);
                spans.push_back({cp, static_cast<uint32_t>(i), 3u});
                i += 3;
                continue;
            }
            spans.push_back({0xFFFDu, static_cast<uint32_t>(i), 1u});
            i += 1;
        } else if (b0 >= 0xF0u && b0 <= 0xF4u && i + 3 < n) {
            uint8_t b1 = static_cast<uint8_t>(seg[i + 1]);
            uint8_t b2 = static_cast<uint8_t>(seg[i + 2]);
            uint8_t b3 = static_cast<uint8_t>(seg[i + 3]);
            bool b1_ok = (b0 == 0xF0u) ? (b1 >= 0x90u && b1 <= 0xBFu)
                         : (b0 == 0xF4u) ? (b1 >= 0x80u && b1 <= 0x8Fu)
                                         : is_utf8_cont(b1);
            if (b1_ok && is_utf8_cont(b2) && is_utf8_cont(b3)) {
                uint32_t cp = ((static_cast<uint32_t>(b0 & 0x07u)) << 18) |
                              ((static_cast<uint32_t>(b1 & 0x3Fu)) << 12) |
                              ((static_cast<uint32_t>(b2 & 0x3Fu)) << 6) |
                              (b3 & 0x3Fu);
                spans.push_back({cp, static_cast<uint32_t>(i), 4u});
                i += 4;
                continue;
            }
            spans.push_back({0xFFFDu, static_cast<uint32_t>(i), 1u});
            i += 1;
        } else {
            spans.push_back({0xFFFDu, static_cast<uint32_t>(i), 1u});
            i += 1;
        }
    }
}

constexpr const char* kUtf8Replacement = "\xEF\xBF\xBD";

}  // namespace

std::string Utf8StreamDecoder::push(std::string_view raw_bytes) {
    if (!raw_bytes.empty()) {
        pending_.append(raw_bytes.data(), raw_bytes.size());
    }
    std::string out;
    out.reserve(pending_.size());

    const size_t n = pending_.size();
    size_t i = 0;
    while (i < n) {
        uint8_t b0 = static_cast<uint8_t>(pending_[i]);
        if (b0 < 0x80u) {
            out.push_back(static_cast<char>(b0));
            i += 1;
        } else if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 1 >= n) break;  // Incomplete 2-byte char: hold for next token
            uint8_t b1 = static_cast<uint8_t>(pending_[i + 1]);
            if (is_utf8_cont(b1)) {
                out.append(pending_.data() + i, 2);
                i += 2;
            } else {
                out.append(kUtf8Replacement, 3);
                i += 1;
            }
        } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
            if (i + 1 >= n) break;  // Incomplete 3-byte char (1/3)
            uint8_t b1 = static_cast<uint8_t>(pending_[i + 1]);
            bool b1_ok = (b0 == 0xE0u) ? (b1 >= 0xA0u && b1 <= 0xBFu)
                         : (b0 == 0xEDu) ? (b1 >= 0x80u && b1 <= 0x9Fu)
                                         : is_utf8_cont(b1);
            if (!b1_ok) {
                out.append(kUtf8Replacement, 3);
                i += 1;
                continue;
            }
            if (i + 2 >= n) break;  // Incomplete 3-byte char (2/3)
            uint8_t b2 = static_cast<uint8_t>(pending_[i + 2]);
            if (!is_utf8_cont(b2)) {
                out.append(kUtf8Replacement, 3);
                i += 2;
                continue;
            }
            out.append(pending_.data() + i, 3);
            i += 3;
        } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
            if (i + 1 >= n) break;  // Incomplete 4-byte char (1/4)
            uint8_t b1 = static_cast<uint8_t>(pending_[i + 1]);
            bool b1_ok = (b0 == 0xF0u) ? (b1 >= 0x90u && b1 <= 0xBFu)
                         : (b0 == 0xF4u) ? (b1 >= 0x80u && b1 <= 0x8Fu)
                                         : is_utf8_cont(b1);
            if (!b1_ok) {
                out.append(kUtf8Replacement, 3);
                i += 1;
                continue;
            }
            if (i + 2 >= n) break;  // Incomplete 4-byte char (2/4)
            uint8_t b2 = static_cast<uint8_t>(pending_[i + 2]);
            if (!is_utf8_cont(b2)) {
                out.append(kUtf8Replacement, 3);
                i += 2;
                continue;
            }
            if (i + 3 >= n) break;  // Incomplete 4-byte char (3/4)
            uint8_t b3 = static_cast<uint8_t>(pending_[i + 3]);
            if (!is_utf8_cont(b3)) {
                out.append(kUtf8Replacement, 3);
                i += 3;
                continue;
            }
            out.append(pending_.data() + i, 4);
            i += 4;
        } else {
            out.append(kUtf8Replacement, 3);
            i += 1;
        }
    }

    if (i > 0) {
        pending_.erase(0, i);
    }
    return out;
}

std::string Utf8StreamDecoder::flush() {
    if (pending_.empty()) return {};
    pending_.clear();
    return std::string(kUtf8Replacement, 3);
}

bool BpeTokenizer::load(const std::string& vocab_bin_path) {
    loaded_ = false;
    std::ifstream f(vocab_bin_path, std::ios::binary);
    if (!f.is_open()) {
        std::cerr << "[BpeTokenizer] Failed to open: " << vocab_bin_path << "\n";
        return false;
    }

    f.read(reinterpret_cast<char*>(&header_), sizeof(VocabHeader));
    if (!f.good() || std::memcmp(header_.magic, TVOC_MAGIC, 8) != 0) {
        std::cerr << "[BpeTokenizer] Invalid magic in: " << vocab_bin_path << "\n";
        return false;
    }
    if (header_.version != TVOC_VERSION || header_.vocab_size == 0) {
        std::cerr << "[BpeTokenizer] Unsupported version/vocab_size in: " << vocab_bin_path << "\n";
        return false;
    }

    f.read(reinterpret_cast<char*>(byte_to_token_id_), sizeof(byte_to_token_id_));
    piece_offsets_.resize(static_cast<size_t>(header_.vocab_size) + 1);
    f.read(reinterpret_cast<char*>(piece_offsets_.data()),
           static_cast<std::streamsize>(piece_offsets_.size() * sizeof(uint32_t)));

    token_flags_.resize(header_.vocab_size);
    f.read(reinterpret_cast<char*>(token_flags_.data()),
           static_cast<std::streamsize>(token_flags_.size()));
    size_t pad_flags = pad4(token_flags_.size());
    if (pad_flags > 0) f.seekg(static_cast<std::streamoff>(pad_flags), std::ios::cur);

    pieces_blob_.resize(header_.pieces_blob_bytes);
    if (header_.pieces_blob_bytes > 0) {
        f.read(reinterpret_cast<char*>(pieces_blob_.data()),
               static_cast<std::streamsize>(pieces_blob_.size()));
    }
    size_t pad_blob = pad4(pieces_blob_.size());
    if (pad_blob > 0) f.seekg(static_cast<std::streamoff>(pad_blob), std::ios::cur);

    // Validate piece offsets monotonically within pieces_blob_
    if (piece_offsets_[0] != 0 || piece_offsets_[header_.vocab_size] != header_.pieces_blob_bytes) {
        std::cerr << "[BpeTokenizer] Corrupt piece_offsets table in: " << vocab_bin_path << "\n";
        return false;
    }
    for (uint32_t i = 0; i < header_.vocab_size; ++i) {
        if (piece_offsets_[i] > piece_offsets_[i + 1]) {
            std::cerr << "[BpeTokenizer] Non-monotonic piece_offsets at id=" << i << "\n";
            return false;
        }
    }

    // Build open-addressing hash table for merges (load factor <= 0.5)
    size_t cap = 64;
    while (cap < static_cast<size_t>(header_.num_merges) * 2 + 16) {
        cap <<= 1;
    }
    merge_table_.assign(cap, MergeSlot{});
    merge_mask_ = cap - 1;

    struct RawMerge {
        uint32_t left_id;
        uint32_t right_id;
        uint32_t merged_id;
    };
    std::vector<RawMerge> raw_merges(header_.num_merges);
    if (header_.num_merges > 0) {
        f.read(reinterpret_cast<char*>(raw_merges.data()),
               static_cast<std::streamsize>(raw_merges.size() * sizeof(RawMerge)));
    }

    std::vector<uint32_t> added_ids(header_.num_added_tokens);
    if (header_.num_added_tokens > 0) {
        f.read(reinterpret_cast<char*>(added_ids.data()),
               static_cast<std::streamsize>(added_ids.size() * sizeof(uint32_t)));
    }
    if (!f.good()) {
        std::cerr << "[BpeTokenizer] Truncated file: " << vocab_bin_path << "\n";
        return false;
    }

    for (uint32_t rank = 0; rank < header_.num_merges; ++rank) {
        const auto& rm = raw_merges[rank];
        uint64_t key = make_merge_key(rm.left_id, rm.right_id);
        size_t slot = static_cast<size_t>(mix_u64(key)) & merge_mask_;
        while (merge_table_[slot].key != 0) {
            if (merge_table_[slot].key == key) break;
            slot = (slot + 1) & merge_mask_;
        }
        if (merge_table_[slot].key == 0) {
            merge_table_[slot] = MergeSlot{key, rank, rm.merged_id};
        }
    }

    // Build byte-Trie over all added_tokens for O(N) LeftmostLongest matching
    added_trie_.clear();
    added_trie_.push_back(TrieNode{});
    std::memset(added_first_byte_, 0, sizeof(added_first_byte_));
    for (uint32_t tid : added_ids) {
        if (tid < header_.vocab_size) {
            std::string_view sv = token_bytes(static_cast<int32_t>(tid));
            if (!sv.empty()) {
                added_first_byte_[static_cast<uint8_t>(sv[0])] = true;
                insert_added_trie(sv, static_cast<int32_t>(tid));
            }
        }
    }

    loaded_ = true;
    return true;
}

bool BpeTokenizer::is_added(int32_t token_id) const {
    if (token_id < 0 || static_cast<uint32_t>(token_id) >= header_.vocab_size) return false;
    return (token_flags_[static_cast<size_t>(token_id)] & TOKEN_FLAG_ADDED) != 0;
}

bool BpeTokenizer::is_special(int32_t token_id) const {
    if (token_id < 0 || static_cast<uint32_t>(token_id) >= header_.vocab_size) return false;
    return (token_flags_[static_cast<size_t>(token_id)] & TOKEN_FLAG_SPECIAL) != 0;
}

bool BpeTokenizer::is_eos_like(int32_t token_id) const {
    if (token_id < 0) return false;
    if (header_.eos_id >= 0 && token_id == header_.eos_id) return true;
    if (header_.eot_id >= 0 && token_id == header_.eot_id) return true;
    if (header_.alt_eos_id >= 0 && token_id == header_.alt_eos_id) return true;
    return false;
}

std::string_view BpeTokenizer::token_bytes(int32_t token_id) const {
    if (token_id < 0 || static_cast<uint32_t>(token_id) >= header_.vocab_size) {
        return {};
    }
    uint32_t off = piece_offsets_[static_cast<size_t>(token_id)];
    uint32_t end = piece_offsets_[static_cast<size_t>(token_id) + 1];
    return std::string_view(
        reinterpret_cast<const char*>(pieces_blob_.data() + off),
        static_cast<size_t>(end - off));
}

bool BpeTokenizer::lookup_merge(
    uint32_t left_id, uint32_t right_id, uint32_t& out_rank, uint32_t& out_merged) const {
    uint64_t key = make_merge_key(left_id, right_id);
    size_t slot = static_cast<size_t>(mix_u64(key)) & merge_mask_;
    while (true) {
        const MergeSlot& s = merge_table_[slot];
        if (s.key == 0) return false;
        if (s.key == key) {
            out_rank = s.rank;
            out_merged = s.merged_id;
            return true;
        }
        slot = (slot + 1) & merge_mask_;
    }
}

void BpeTokenizer::insert_added_trie(std::string_view bytes, int32_t token_id) {
    int32_t cur = 0;
    for (char c : bytes) {
        uint8_t uc = static_cast<uint8_t>(c);
        int32_t nxt = -1;
        for (const auto& edge : added_trie_[cur].children) {
            if (edge.ch == uc) {
                nxt = edge.next;
                break;
            }
        }
        if (nxt < 0) {
            nxt = static_cast<int32_t>(added_trie_.size());
            added_trie_[cur].children.push_back(TrieEdge{uc, nxt});
            added_trie_.push_back(TrieNode{});
        }
        cur = nxt;
    }
    added_trie_[cur].token_id = token_id;
}

int32_t BpeTokenizer::match_added_longest(std::string_view text, size_t pos, size_t& out_len) const {
    out_len = 0;
    if (pos >= text.size() || !added_first_byte_[static_cast<uint8_t>(text[pos])]) {
        return -1;
    }
    int32_t cur = 0;
    int32_t best_id = -1;
    size_t best_len = 0;
    const size_t n = text.size();
    for (size_t k = pos; k < n; ++k) {
        uint8_t uc = static_cast<uint8_t>(text[k]);
        int32_t nxt = -1;
        for (const auto& edge : added_trie_[cur].children) {
            if (edge.ch == uc) {
                nxt = edge.next;
                break;
            }
        }
        if (nxt < 0) break;
        cur = nxt;
        if (added_trie_[cur].token_id >= 0) {
            best_id = added_trie_[cur].token_id;
            best_len = (k - pos) + 1;
        }
    }
    out_len = best_len;
    return best_id;
}

void BpeTokenizer::bpe_encode_chunk(std::string_view chunk, std::vector<int32_t>& out) const {
    const size_t L = chunk.size();
    if (L == 0) return;
    if (L == 1) {
        out.push_back(static_cast<int32_t>(byte_to_token_id_[static_cast<uint8_t>(chunk[0])]));
        return;
    }

    if (L <= 256) {
        int32_t ids[256];
        for (size_t k = 0; k < L; ++k) {
            ids[k] = static_cast<int32_t>(byte_to_token_id_[static_cast<uint8_t>(chunk[k])]);
        }
        size_t len = L;
        while (len >= 2) {
            uint32_t best_rank = std::numeric_limits<uint32_t>::max();
            uint32_t best_merged = 0;
            int32_t best_a = 0;
            int32_t best_b = 0;
            for (size_t k = 0; k + 1 < len; ++k) {
                uint32_t r = 0, m = 0;
                if (lookup_merge(static_cast<uint32_t>(ids[k]), static_cast<uint32_t>(ids[k + 1]), r, m)) {
                    if (r < best_rank) {
                        best_rank = r;
                        best_merged = m;
                        best_a = ids[k];
                        best_b = ids[k + 1];
                    }
                }
            }
            if (best_rank == std::numeric_limits<uint32_t>::max()) break;
            size_t w = 0;
            for (size_t k = 0; k < len;) {
                if (k + 1 < len && ids[k] == best_a && ids[k + 1] == best_b) {
                    ids[w++] = static_cast<int32_t>(best_merged);
                    k += 2;
                } else {
                    ids[w++] = ids[k++];
                }
            }
            len = w;
        }
        for (size_t k = 0; k < len; ++k) out.push_back(ids[k]);
        return;
    }

    // O(L log L) doubly-linked list + min-heap BPE for long chunks (> 256 bytes)
    std::vector<int32_t> sym(L);
    std::vector<int32_t> prev(L), next(L);
    std::vector<uint8_t> alive(L, 1);
    for (size_t k = 0; k < L; ++k) {
        sym[k] = static_cast<int32_t>(byte_to_token_id_[static_cast<uint8_t>(chunk[k])]);
        prev[k] = static_cast<int32_t>(k) - 1;
        next[k] = (k + 1 < L) ? static_cast<int32_t>(k + 1) : -1;
    }

    struct HeapItem {
        uint32_t rank;
        int32_t pos;
        int32_t left_sym;
        int32_t right_sym;
        uint32_t merged_id;
        bool operator>(const HeapItem& o) const {
            if (rank != o.rank) return rank > o.rank;
            return pos > o.pos;
        }
    };
    std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> pq;
    for (size_t k = 0; k + 1 < L; ++k) {
        uint32_t r = 0, m = 0;
        if (lookup_merge(static_cast<uint32_t>(sym[k]), static_cast<uint32_t>(sym[k + 1]), r, m)) {
            pq.push(HeapItem{r, static_cast<int32_t>(k), sym[k], sym[k + 1], m});
        }
    }

    while (!pq.empty()) {
        HeapItem it = pq.top();
        pq.pop();
        int32_t p = it.pos;
        if (!alive[p]) continue;
        int32_t q = next[p];
        if (q < 0 || !alive[q]) continue;
        if (sym[p] != it.left_sym || sym[q] != it.right_sym) continue;

        sym[p] = static_cast<int32_t>(it.merged_id);
        alive[q] = 0;
        int32_t rgt = next[q];
        next[p] = rgt;
        if (rgt >= 0) prev[rgt] = p;

        int32_t lft = prev[p];
        if (lft >= 0 && alive[lft]) {
            uint32_t rk = 0, mg = 0;
            if (lookup_merge(static_cast<uint32_t>(sym[lft]), static_cast<uint32_t>(sym[p]), rk, mg)) {
                pq.push(HeapItem{rk, lft, sym[lft], sym[p], mg});
            }
        }
        if (rgt >= 0 && alive[rgt]) {
            uint32_t rk = 0, mg = 0;
            if (lookup_merge(static_cast<uint32_t>(sym[p]), static_cast<uint32_t>(sym[rgt]), rk, mg)) {
                pq.push(HeapItem{rk, p, sym[p], sym[rgt], mg});
            }
        }
    }

    for (int32_t cur = 0; cur >= 0; cur = next[cur]) {
        if (alive[cur]) out.push_back(sym[cur]);
    }
}

void BpeTokenizer::encode_plain_segment(std::string_view seg, std::vector<int32_t>& out) const {
    if (seg.empty()) return;

    std::string prefixed_buf;
    if ((header_.flags & VOCAB_FLAG_ADD_PREFIX_SPACE) != 0 && seg[0] != ' ') {
        prefixed_buf.reserve(seg.size() + 1);
        prefixed_buf.push_back(' ');
        prefixed_buf.append(seg.data(), seg.size());
        seg = prefixed_buf;
    }

    if ((header_.flags & VOCAB_FLAG_USE_REGEX) == 0) {
        bpe_encode_chunk(seg, out);
        return;
    }

    // Pre-tokenize via Qwen2/Qwen3 regex OR GPT-2/EXAONE-4.0 ByteLevel regex
    std::vector<CpSpan> sp;
    decode_utf8_spans(seg, sp);
    const size_t m = sp.size();
    size_t i = 0;

    auto emit_range = [&](size_t first_cp, size_t end_cp) {
        size_t b0 = sp[first_cp].byte_off;
        size_t b1 = sp[end_cp - 1].byte_off + sp[end_cp - 1].byte_len;
        bpe_encode_chunk(seg.substr(b0, b1 - b0), out);
    };

    if ((header_.flags & VOCAB_FLAG_QWEN2_REGEX) != 0) {
        // Exact Qwen2 / Qwen3 regex:
        // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
        auto ascii_lower = [](uint32_t cp) -> uint32_t {
            return (cp >= 'A' && cp <= 'Z') ? (cp + 32u) : cp;
        };
        while (i < m) {
            uint32_t c0 = sp[i].cp;

            // 1. Case-insensitive English contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
            if (c0 == '\'' && i + 1 < m) {
                uint32_t l1 = ascii_lower(sp[i + 1].cp);
                if (l1 == 's' || l1 == 't' || l1 == 'm' || l1 == 'd') {
                    emit_range(i, i + 2);
                    i += 2;
                    continue;
                }
                if (i + 2 < m) {
                    uint32_t l2 = ascii_lower(sp[i + 2].cp);
                    if ((l1 == 'r' && l2 == 'e') ||
                        (l1 == 'v' && l2 == 'e') ||
                        (l1 == 'l' && l2 == 'l')) {
                        emit_range(i, i + 3);
                        i += 3;
                        continue;
                    }
                }
            }

            // 2. [^\r\n\p{L}\p{N}]?\p{L}+
            if (unicode::is_letter(c0)) {
                size_t j = i + 1;
                while (j < m && unicode::is_letter(sp[j].cp)) ++j;
                emit_range(i, j);
                i = j;
                continue;
            }
            if (c0 != '\r' && c0 != '\n' && !unicode::is_number(c0) &&
                i + 1 < m && unicode::is_letter(sp[i + 1].cp)) {
                size_t j = i + 2;
                while (j < m && unicode::is_letter(sp[j].cp)) ++j;
                emit_range(i, j);
                i = j;
                continue;
            }

            // 3. \p{N} (single digit / numeric char)
            if (unicode::is_number(c0)) {
                emit_range(i, i + 1);
                i += 1;
                continue;
            }

            // 4. " ?[^\s\p{L}\p{N}]+[\r\n]*"
            if (c0 == ' ' && i + 1 < m && unicode::is_other(sp[i + 1].cp)) {
                size_t j = i + 2;
                while (j < m && unicode::is_other(sp[j].cp)) ++j;
                while (j < m && (sp[j].cp == '\r' || sp[j].cp == '\n')) ++j;
                emit_range(i, j);
                i = j;
                continue;
            }
            if (unicode::is_other(c0)) {
                size_t j = i + 1;
                while (j < m && unicode::is_other(sp[j].cp)) ++j;
                while (j < m && (sp[j].cp == '\r' || sp[j].cp == '\n')) ++j;
                emit_range(i, j);
                i = j;
                continue;
            }

            // 5. \s*[\r\n]+ | \s+(?!\S) | \s+
            size_t j = i;
            size_t last_nl = std::numeric_limits<size_t>::max();
            while (j < m && unicode::is_whitespace(sp[j].cp)) {
                if (sp[j].cp == '\r' || sp[j].cp == '\n') last_nl = j;
                ++j;
            }
            if (last_nl != std::numeric_limits<size_t>::max()) {
                emit_range(i, last_nl + 1);
                i = last_nl + 1;
            } else if (j < m && (j - i) >= 2) {
                emit_range(i, j - 1);
                i = j - 1;
            } else {
                emit_range(i, j);
                i = j;
            }
        }
        return;
    }

    // Exact GPT-2 / EXAONE-4.0 ByteLevel pre-tokenizer pattern:
    // 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+

    while (i < m) {
        uint32_t c0 = sp[i].cp;

        // 1. Lowercase English contractions: 's|'t|'re|'ve|'m|'ll|'d
        if (c0 == '\'' && i + 1 < m) {
            uint32_t c1 = sp[i + 1].cp;
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                emit_range(i, i + 2);
                i += 2;
                continue;
            }
            if (i + 2 < m) {
                uint32_t c2 = sp[i + 2].cp;
                if ((c1 == 'r' && c2 == 'e') ||
                    (c1 == 'v' && c2 == 'e') ||
                    (c1 == 'l' && c2 == 'l')) {
                    emit_range(i, i + 3);
                    i += 3;
                    continue;
                }
            }
        }

        // 2. Optional leading ASCII space + \p{L}+ | \p{N}+ | [^\s\p{L}\p{N}]+
        if (c0 == ' ' && i + 1 < m) {
            uint32_t c1 = sp[i + 1].cp;
            if (unicode::is_letter(c1)) {
                size_t j = i + 2;
                while (j < m && unicode::is_letter(sp[j].cp)) ++j;
                emit_range(i, j);
                i = j;
                continue;
            }
            if (unicode::is_number(c1)) {
                size_t j = i + 2;
                while (j < m && unicode::is_number(sp[j].cp)) ++j;
                emit_range(i, j);
                i = j;
                continue;
            }
            if (unicode::is_other(c1)) {
                size_t j = i + 2;
                while (j < m && unicode::is_other(sp[j].cp)) ++j;
                emit_range(i, j);
                i = j;
                continue;
            }
        }

        // 3. Direct \p{L}+ | \p{N}+ | [^\s\p{L}\p{N}]+
        if (unicode::is_letter(c0)) {
            size_t j = i + 1;
            while (j < m && unicode::is_letter(sp[j].cp)) ++j;
            emit_range(i, j);
            i = j;
            continue;
        }
        if (unicode::is_number(c0)) {
            size_t j = i + 1;
            while (j < m && unicode::is_number(sp[j].cp)) ++j;
            emit_range(i, j);
            i = j;
            continue;
        }
        if (unicode::is_other(c0)) {
            size_t j = i + 1;
            while (j < m && unicode::is_other(sp[j].cp)) ++j;
            emit_range(i, j);
            i = j;
            continue;
        }

        // 4. \s+(?!\S) | \s+
        size_t j = i + 1;
        while (j < m && unicode::is_whitespace(sp[j].cp)) ++j;
        if (j < m && (j - i) >= 2) {
            // Followed by \S: backtracking lookahead leaves last whitespace for next token
            emit_range(i, j - 1);
            i = j - 1;
        } else {
            emit_range(i, j);
            i = j;
        }
    }
}

std::vector<int32_t> BpeTokenizer::encode(std::string_view text, bool add_bos, bool add_eos) const {
    std::vector<int32_t> out;
    if (!loaded_) return out;

    out.reserve(text.size() / 2 + 4);
    if (add_bos && header_.bos_id >= 0) {
        out.push_back(header_.bos_id);
    }

    const size_t n = text.size();
    size_t i = 0;
    size_t seg_start = 0;
    while (i < n) {
        size_t mlen = 0;
        int32_t added_id = match_added_longest(text, i, mlen);
        if (added_id >= 0 && mlen > 0) {
            if (i > seg_start) {
                encode_plain_segment(text.substr(seg_start, i - seg_start), out);
            }
            out.push_back(added_id);
            i += mlen;
            seg_start = i;
        } else {
            ++i;
        }
    }
    if (seg_start < n) {
        encode_plain_segment(text.substr(seg_start, n - seg_start), out);
    }

    if (add_eos && header_.eos_id >= 0) {
        out.push_back(header_.eos_id);
    }
    return out;
}

std::string_view BpeTokenizer::decode_token_bytes(int32_t token_id, bool skip_special_tokens) const {
    if (!loaded_ || token_id < 0 || static_cast<uint32_t>(token_id) >= header_.vocab_size) {
        return {};
    }
    if (skip_special_tokens && is_special(token_id)) {
        return {};
    }
    return token_bytes(token_id);
}

std::string BpeTokenizer::decode(const std::vector<int32_t>& ids, bool skip_special_tokens) const {
    if (!loaded_ || ids.empty()) return {};
    Utf8StreamDecoder dec;
    std::string out;
    out.reserve(ids.size() * 4);
    for (int32_t tid : ids) {
        std::string_view sv = decode_token_bytes(tid, skip_special_tokens);
        if (!sv.empty()) {
            out += dec.push(sv);
        }
    }
    out += dec.flush();
    return out;
}

}  // namespace tritline
