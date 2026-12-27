#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "hal.hpp"
#include "kernels.hpp"
#include "model.hpp"
#include "tokenizer.hpp"

using namespace tritline;

namespace {

std::string to_lower_copy(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

PrefetchMode parse_prefetch(const std::string& raw) {
    std::string s = to_lower_copy(raw);
    if (s == "t0") return PrefetchMode::T0;
    if (s == "nta") return PrefetchMode::NTA;
    return PrefetchMode::NONE;
}

LMHeadMode parse_lm_mode(const std::string& raw) {
    std::string s = to_lower_copy(raw);
    if (s == "fp32") return LMHeadMode::FP32;
    if (s == "int8") return LMHeadMode::INT8;
    if (s == "fp32_two_stage" || s == "fp32_2stage") return LMHeadMode::FP32_TWO_STAGE;
    if (s == "int8_two_stage" || s == "int8_2stage") return LMHeadMode::INT8_TWO_STAGE;
    if (s == "int4_hot_int8_cold" || s == "int4_two_stage" || s == "int4_2stage" || s == "int4") {
        return LMHeadMode::INT4_HOT_INT8_COLD;
    }
    std::cerr << "[main_chat] Unknown --lm-mode '" << raw << "', defaulting to INT4_HOT_INT8_COLD.\n";
    return LMHeadMode::INT4_HOT_INT8_COLD;
}

std::string lm_mode_name(LMHeadMode m) {
    switch (m) {
        case LMHeadMode::FP32: return "FP32";
        case LMHeadMode::INT8: return "INT8";
        case LMHeadMode::FP32_TWO_STAGE: return "FP32_TWO_STAGE";
        case LMHeadMode::INT8_TWO_STAGE: return "INT8_TWO_STAGE";
        case LMHeadMode::INT4_HOT_INT8_COLD: return "INT4_HOT_INT8_COLD";
        default: return "OTHER";
    }
}

bool is_two_stage_lm(LMHeadMode m) {
    return m == LMHeadMode::FP32_TWO_STAGE ||
           m == LMHeadMode::INT8_TWO_STAGE ||
           m == LMHeadMode::INT4_HOT_INT8_COLD;
}

std::vector<int32_t> parse_csv_ids(const std::string& s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            out.push_back(static_cast<int32_t>(std::stoi(item)));
        }
    }
    return out;
}

struct SamplerConfig {
    float temp = 0.7f;
    float top_p = 0.9f;
    float rep_penalty = 1.0f;
    bool greedy = false;
    uint64_t seed = 42;
};

int32_t sample_next_token(
    std::vector<float>& logits,
    int active_vocab,
    const std::vector<int32_t>& seen_tokens,
    std::vector<uint8_t>& seen_bitmap,
    const SamplerConfig& cfg,
    std::mt19937_64& rng) {
    if (active_vocab <= 0) return 0;

    // 1. Repetition penalty (Keskar/HF rule: applied once per distinct seen token)
    if (cfg.rep_penalty > 1.0f && !seen_tokens.empty()) {
        for (int32_t tid : seen_tokens) {
            if (tid >= 0 && tid < active_vocab && !seen_bitmap[static_cast<size_t>(tid)]) {
                seen_bitmap[static_cast<size_t>(tid)] = 1;
                float& lv = logits[static_cast<size_t>(tid)];
                lv = (lv > 0.0f) ? (lv / cfg.rep_penalty) : (lv * cfg.rep_penalty);
            }
        }
        for (int32_t tid : seen_tokens) {
            if (tid >= 0 && tid < active_vocab) {
                seen_bitmap[static_cast<size_t>(tid)] = 0;
            }
        }
    }

    // 2. Deterministic greedy argmax (exact tie-break: smallest index, matching torch.argmax)
    if (cfg.greedy || cfg.temp <= 0.0f) {
        int32_t best_id = 0;
        float best_val = logits[0];
        for (int i = 1; i < active_vocab; ++i) {
            if (logits[static_cast<size_t>(i)] > best_val) {
                best_val = logits[static_cast<size_t>(i)];
                best_id = static_cast<int32_t>(i);
            }
        }
        return best_id;
    }

    // 3. Temperature + Top-P (Nucleus) sampling in FP64
    const double inv_temp = 1.0 / static_cast<double>(cfg.temp);
    double max_scaled = static_cast<double>(logits[0]) * inv_temp;
    for (int i = 1; i < active_vocab; ++i) {
        double v = static_cast<double>(logits[static_cast<size_t>(i)]) * inv_temp;
        if (v > max_scaled) max_scaled = v;
    }

    struct ProbIdx {
        float p;
        int32_t id;
    };
    std::vector<ProbIdx> probs;
    probs.reserve(static_cast<size_t>(active_vocab));
    double sum_exp = 0.0;
    for (int i = 0; i < active_vocab; ++i) {
        double v = static_cast<double>(logits[static_cast<size_t>(i)]) * inv_temp - max_scaled;
        if (v > -40.0) {
            double e = std::exp(v);
            sum_exp += e;
            probs.push_back(ProbIdx{static_cast<float>(e), static_cast<int32_t>(i)});
        }
    }
    if (probs.empty() || sum_exp <= 0.0) {
        return 0;
    }
    const float inv_sum = static_cast<float>(1.0 / sum_exp);
    for (auto& item : probs) item.p *= inv_sum;

    if (cfg.top_p > 0.0f && cfg.top_p < 1.0f) {
        auto desc_cmp = [](const ProbIdx& a, const ProbIdx& b) {
            if (a.p != b.p) return a.p > b.p;
            return a.id < b.id;
        };
        // Fast exact top-p: check top-256 via O(V) nth_element before falling back to full sort
        size_t sort_end = probs.size();
        if (probs.size() > 256) {
            std::nth_element(probs.begin(), probs.begin() + 256, probs.end(), desc_cmp);
            double top_sum = 0.0;
            for (size_t i = 0; i < 256; ++i) top_sum += static_cast<double>(probs[i].p);
            if (top_sum >= static_cast<double>(cfg.top_p)) {
                sort_end = 256;
            }
        }
        std::sort(probs.begin(), probs.begin() + static_cast<std::ptrdiff_t>(sort_end), desc_cmp);
        double cum = 0.0;
        size_t keep = 0;
        for (size_t i = 0; i < sort_end; ++i) {
            cum += static_cast<double>(probs[i].p);
            keep = i + 1;
            if (cum >= static_cast<double>(cfg.top_p)) break;
        }
        probs.resize(keep);
        double renorm = 0.0;
        for (const auto& item : probs) renorm += static_cast<double>(item.p);
        std::uniform_real_distribution<double> u01(0.0, renorm);
        double target = u01(rng);
        double acc = 0.0;
        for (const auto& item : probs) {
            acc += static_cast<double>(item.p);
            if (target <= acc) return item.id;
        }
        return probs.back().id;
    }

    std::uniform_real_distribution<double> u01(0.0, 1.0);
    double target = u01(rng);
    double acc = 0.0;
    for (const auto& item : probs) {
        acc += static_cast<double>(item.p);
        if (target <= acc) return item.id;
    }
    return probs.back().id;
}

struct TurnResult {
    std::vector<int32_t> generated_ids;
    size_t prefill_tokens = 0;
    double prefill_sec = 0.0;
    size_t decode_steps = 0;
    double decode_sec = 0.0;
    size_t lm_evals = 0;
    size_t hot_lm_hits = 0;
    int32_t pending_tail_token = -1;  // Last emitted token not yet fed to engine.step()
};

void print_usage() {
    std::cout
        << "TritLine C++20 Zero-Dependency Chat CLI (M3)\n"
        << "Usage: main_chat [options]\n\n"
        << "Defaults: M2 optimal (--dispatch static14 --lm-mode int4_hot_int8_cold --prefetch none)\n\n"
        << "Options:\n"
        << "  --model <path>         Path to .trit model bundle (default: runs/v03_12b/tritline_v03_exaone12b.trit)\n"
        << "  --tokenizer <path>     Path to TVOC0001 vocab.bin (default: runs/v03_prep/pruned_exaone4_48k/vocab.bin)\n"
        << "  --dispatch <mode>      static14 (default) | static6p | dynamic\n"
        << "  --p-only-kb <KB>       Dynamic dispatch P-core threshold in KiB (default: 128)\n"
        << "  --prefetch <mode>      none (default) | t0 | nta\n"
        << "  --lm-mode <mode>       int4_hot_int8_cold (default) | int8_two_stage | fp32_two_stage | int8 | fp32\n"
        << "  --hot-vocab <N>        Override Hot lm_head partition size (default: model header)\n"
        << "  --hot-thresh <float>   2-stage Hot confidence threshold (default: model header, e.g. 0.85)\n"
        << "  --temp <float>         Sampling temperature (default: 0.7)\n"
        << "  --top-p <float>        Nucleus sampling top-p (default: 0.9)\n"
        << "  --rep-penalty <float>  Repetition penalty >= 1.0 (default: 1.0)\n"
        << "  --seed <uint64>        PRNG seed (default: 42)\n"
        << "  --greedy               Force deterministic greedy argmax decoding\n"
        << "  --max-tokens <int>     Max generated tokens per turn (default: 128)\n"
        << "  --prompt <text>        Run single-turn generation on prompt text\n"
        << "  --prompt-ids <csv>     Run single-turn generation directly on comma-separated token IDs\n"
        << "  --interactive          Interactive multi-turn CLI REPL (/reset, /quit)\n"
        << "  --chat-template        Wrap interactive turns in EXAONE-4.0 [|user|]...[|assistant|] tags\n"
        << "  --add-bos              Prepend BOS token on initial prompt\n"
        << "  --ignore-eos           Do not stop early on EOS/EOT tokens\n"
        << "  --print-ids            Print generated token IDs line after telemetry\n"
        << "  --quiet                Suppress startup diagnostics on stderr\n"
        << "  --help                 Show this help message\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path = "runs/v03_12b/tritline_v03_exaone12b.trit";
    std::string tok_path = "runs/v03_prep/pruned_exaone4_48k/vocab.bin";
    DispatchMode dispatch_mode = DispatchMode::STATIC_ALL;  // M2 optimal: static14
    size_t p_only_kb = 128;
    PrefetchMode prefetch_mode = PrefetchMode::NONE;        // M2 optimal: prefetch=none
    LMHeadMode lm_mode = LMHeadMode::INT4_HOT_INT8_COLD;    // M2 optimal: INT4 Hot + INT8 Cold
    int hot_vocab_override = -1;
    float hot_thresh = -1.0f;
    SamplerConfig sampler;
    int max_tokens = 128;
    std::string prompt_text;
    bool has_prompt = false;
    std::string prompt_ids_csv;
    bool interactive = false;
    bool use_chat_template = false;
    bool add_bos = false;
    bool ignore_eos = false;
    bool print_ids = false;
    bool quiet = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage();
            return 0;
        } else if (arg == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (arg == "--tokenizer" && i + 1 < argc) {
            tok_path = argv[++i];
        } else if (arg == "--dispatch" && i + 1 < argc) {
            dispatch_mode = parse_dispatch_mode(argv[++i]);
        } else if (arg == "--p-only-kb" && i + 1 < argc) {
            p_only_kb = static_cast<size_t>(std::stoull(argv[++i]));
        } else if (arg == "--prefetch" && i + 1 < argc) {
            prefetch_mode = parse_prefetch(argv[++i]);
        } else if (arg == "--lm-mode" && i + 1 < argc) {
            lm_mode = parse_lm_mode(argv[++i]);
        } else if (arg == "--hot-vocab" && i + 1 < argc) {
            hot_vocab_override = std::stoi(argv[++i]);
        } else if (arg == "--hot-thresh" && i + 1 < argc) {
            hot_thresh = std::stof(argv[++i]);
        } else if (arg == "--temp" && i + 1 < argc) {
            sampler.temp = std::stof(argv[++i]);
        } else if (arg == "--top-p" && i + 1 < argc) {
            sampler.top_p = std::stof(argv[++i]);
        } else if (arg == "--rep-penalty" && i + 1 < argc) {
            sampler.rep_penalty = std::stof(argv[++i]);
        } else if (arg == "--seed" && i + 1 < argc) {
            sampler.seed = std::stoull(argv[++i]);
        } else if (arg == "--greedy") {
            sampler.greedy = true;
        } else if (arg == "--max-tokens" && i + 1 < argc) {
            max_tokens = std::max(1, std::stoi(argv[++i]));
        } else if (arg == "--prompt" && i + 1 < argc) {
            prompt_text = argv[++i];
            has_prompt = true;
        } else if (arg == "--prompt-ids" && i + 1 < argc) {
            prompt_ids_csv = argv[++i];
        } else if (arg == "--interactive" || arg == "-i") {
            interactive = true;
        } else if (arg == "--chat-template") {
            use_chat_template = true;
        } else if (arg == "--add-bos") {
            add_bos = true;
        } else if (arg == "--ignore-eos") {
            ignore_eos = true;
        } else if (arg == "--print-ids") {
            print_ids = true;
        } else if (arg == "--quiet" || arg == "-q") {
            quiet = true;
        } else {
            std::cerr << "[main_chat] Unknown option: " << arg << " (use --help)\n";
            return 1;
        }
    }

    if (!has_prompt && prompt_ids_csv.empty()) {
        interactive = true;
    }

    // 1. Load tokenizer (optional only if --prompt-ids is used and tok file missing)
    BpeTokenizer tokenizer;
    const bool tok_loaded = tokenizer.load(tok_path);
    if (!tok_loaded && prompt_ids_csv.empty()) {
        std::cerr << "[main_chat] Failed to load tokenizer: " << tok_path << "\n";
        return 1;
    }

    // 2. Load .trit model
    auto t_load0 = std::chrono::steady_clock::now();
    MiniCoreEngine engine;
    if (!engine.load(model_path, /*keep_scalar_ref=*/false)) {
        return 1;
    }
    double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load0).count();

    const auto& cfg = engine.cfg();
    const int V = static_cast<int>(cfg.vocab_size);
    const int resolved_hot = (hot_vocab_override > 0)
                                 ? hot_vocab_override
                                 : (cfg.hot_vocab_size > 0 ? static_cast<int>(cfg.hot_vocab_size) : 4096);
    const int V_hot = std::min(std::max(resolved_hot, 16), V);
    const double l3_state_mib = static_cast<double>(engine.l3_state_bytes()) / (1024.0 * 1024.0);

    // 3. Probe Linux HAL topology & calibrate asymmetric LUT throughput
    TopologyInfo topo = probe_linux_topology();
    calibrate_topology_lut(topo, /*ms_per_core=*/15, /*include_lpe=*/false);

    AsymmetricThreadPool pool;
    pool.init(
        topo.compute_cores,
        /*asymmetric=*/true,
        static_cast<int>(topo.p_cores.size()),
        dispatch_mode,
        p_only_kb);

    if (!quiet) {
        std::cerr << "[TritLine] Loaded " << model_path << " (" << std::fixed << std::setprecision(1) << load_ms
                  << " ms) | L=" << cfg.n_layers << " D=" << cfg.d_model << " V=" << V
                  << " | pool=" << pool.num_threads() << "T (" << dispatch_mode_name(dispatch_mode)
                  << ") | lm=" << lm_mode_name(lm_mode)
                  << " | hot=" << V_hot
                  << " thresh=" << std::setprecision(2)
                  << (hot_thresh >= 0.0f ? hot_thresh : (cfg.hot_conf_threshold > 0.0f ? cfg.hot_conf_threshold : 0.85f))
                  << " | l3_state=" << l3_state_mib << " MiB\n";
    }

    if (tok_loaded && static_cast<int>(tokenizer.vocab_size()) > V && !quiet) {
        std::cerr << "[TritLine] Note: tokenizer vocab (" << tokenizer.vocab_size()
                  << ") > model vocab (" << V << "); token IDs must be < " << V << ".\n";
    }

    std::vector<float> logits(static_cast<size_t>(V), 0.0f);
    std::vector<uint8_t> seen_bitmap(static_cast<size_t>(V), 0);
    std::vector<int32_t> seen_tokens;
    std::mt19937_64 rng(sampler.seed);
    int32_t pending_tail_token = -1;

    auto run_turn = [&](std::vector<int32_t> turn_tokens, bool stream_text) -> TurnResult {
        TurnResult res{};
        if (pending_tail_token >= 0) {
            turn_tokens.insert(turn_tokens.begin(), pending_tail_token);
            pending_tail_token = -1;
        }
        if (turn_tokens.empty()) {
            int32_t fallback = (tok_loaded && tokenizer.bos_id() >= 0 && tokenizer.bos_id() < V)
                                   ? tokenizer.bos_id()
                                   : 0;
            turn_tokens.push_back(fallback);
        }

        // Validate bounds cleanly (never allow OOB embedding index)
        for (int32_t& tid : turn_tokens) {
            if (tid < 0 || tid >= V) {
                std::cerr << "[main_chat] Warning: prompt token ID " << tid
                          << " out of model vocab [0, " << V << "), clamping via modulo.\n";
                tid = ((tid % V) + V) % V;
            }
            seen_tokens.push_back(tid);
        }

        res.prefill_tokens = turn_tokens.size();
        TwoStageLMStats lm_st{};
        StageTimingsUs last_prefill_t{};
        auto t_pre0 = std::chrono::steady_clock::now();
        engine.prefill(
            turn_tokens,
            pool,
            KernelBackend::AVX2,
            prefetch_mode,
            lm_mode,
            logits.data(),
            &last_prefill_t,
            hot_vocab_override,
            hot_thresh,
            &lm_st);
        auto t_pre1 = std::chrono::steady_clock::now();
        res.prefill_sec = std::chrono::duration<double>(t_pre1 - t_pre0).count();

        if (is_two_stage_lm(lm_mode)) {
            res.lm_evals += 1;
            if (lm_st.early_exit) res.hot_lm_hits += 1;
        }

        Utf8StreamDecoder stream_dec;
        auto emit_token = [&](int32_t tid) {
            if (stream_text && tok_loaded) {
                std::string_view raw = tokenizer.decode_token_bytes(tid, /*skip_special_tokens=*/true);
                if (!raw.empty()) {
                    std::string chunk = stream_dec.push(raw);
                    if (!chunk.empty()) {
                        std::cout << chunk << std::flush;
                    }
                }
            }
        };

        // Sample 1st generated token from prefill's final-token logits
        int active_vocab = (is_two_stage_lm(lm_mode) && lm_st.early_exit) ? V_hot : V;
        int32_t next_tok = sample_next_token(logits, active_vocab, seen_tokens, seen_bitmap, sampler, rng);

        auto t_dec0 = std::chrono::steady_clock::now();
        for (int g = 0; g < max_tokens; ++g) {
            res.generated_ids.push_back(next_tok);
            seen_tokens.push_back(next_tok);
            emit_token(next_tok);

            bool hit_eos = !ignore_eos && tok_loaded && tokenizer.is_eos_like(next_tok);
            if (hit_eos || (g + 1 >= max_tokens)) {
                res.pending_tail_token = next_tok;
                break;
            }

            TwoStageLMStats step_st{};
            engine.step(
                next_tok,
                pool,
                KernelBackend::AVX2,
                prefetch_mode,
                lm_mode,
                logits.data(),
                nullptr,
                nullptr,
                hot_vocab_override,
                hot_thresh,
                &step_st);
            res.decode_steps += 1;
            if (is_two_stage_lm(lm_mode)) {
                res.lm_evals += 1;
                if (step_st.early_exit) res.hot_lm_hits += 1;
            }
            int step_vocab = (is_two_stage_lm(lm_mode) && step_st.early_exit) ? V_hot : V;
            next_tok = sample_next_token(logits, step_vocab, seen_tokens, seen_bitmap, sampler, rng);
        }
        auto t_dec1 = std::chrono::steady_clock::now();
        res.decode_sec = std::chrono::duration<double>(t_dec1 - t_dec0).count();

        if (stream_text && tok_loaded) {
            std::string tail = stream_dec.flush();
            if (!tail.empty()) {
                std::cout << tail << std::flush;
            }
        }
        pending_tail_token = res.pending_tail_token;

        // Print exact turn telemetry line
        const double prefill_tps = (res.prefill_sec > 1e-9)
                                       ? (static_cast<double>(res.prefill_tokens) / res.prefill_sec)
                                       : 0.0;
        const double decode_tps =
            (res.decode_steps > 0 && res.decode_sec > 1e-9)
                ? (static_cast<double>(res.decode_steps) / res.decode_sec)
                : ((res.generated_ids.size() == 1 && last_prefill_t.total_us > 0.0)
                       ? (1e6 / (last_prefill_t.total_us / static_cast<double>(res.prefill_tokens)))
                       : 0.0);
        const double hot_pct = (res.lm_evals > 0)
                                   ? (100.0 * static_cast<double>(res.hot_lm_hits) / static_cast<double>(res.lm_evals))
                                   : 0.0;

        std::cout << "\n[prefill: " << std::fixed << std::setprecision(1) << prefill_tps
                  << " tok/s (" << res.prefill_tokens << " tok) | decode: " << decode_tps
                  << " tok/s (" << res.generated_ids.size() << " tok) | hot_lm_hit: " << hot_pct
                  << "% | l3_state: " << std::setprecision(2) << l3_state_mib << " MiB]\n";

        if (print_ids) {
            std::cout << "[gen_ids:";
            for (size_t k = 0; k < res.generated_ids.size(); ++k) {
                std::cout << (k == 0 ? " " : ",") << res.generated_ids[k];
            }
            std::cout << "]\n";
        }
        std::cout << std::flush;
        return res;
    };

    // Single-shot mode (--prompt or --prompt-ids)
    if (!interactive) {
        std::vector<int32_t> prompt_tokens;
        if (!prompt_ids_csv.empty()) {
            prompt_tokens = parse_csv_ids(prompt_ids_csv);
        } else {
            prompt_tokens = tokenizer.encode(prompt_text, add_bos, /*add_eos=*/false);
        }
        run_turn(std::move(prompt_tokens), /*stream_text=*/prompt_ids_csv.empty());
        return 0;
    }

    // Interactive REPL mode
    if (!quiet) {
        std::cerr << "[TritLine Interactive] Type a prompt and press Enter. Commands: /reset, /quit\n";
    }
    bool first_turn = true;
    std::string line;
    while (true) {
        std::cout << "\n> " << std::flush;
        if (!std::getline(std::cin, line)) {
            std::cout << "\n";
            break;
        }
        if (line == "/quit" || line == "/exit") break;
        if (line == "/reset") {
            engine.reset_state();
            seen_tokens.clear();
            pending_tail_token = -1;
            first_turn = true;
            std::cout << "[State reset: GLA & SlidingGQA caches cleared]\n";
            continue;
        }
        if (line.empty()) continue;

        std::string formatted = line;
        if (use_chat_template) {
            formatted = "[|user|]" + line + "[|endofturn|]\n[|assistant|]";
        } else if (!first_turn) {
            formatted = "\n" + line;
        }
        std::vector<int32_t> turn_tokens = tokenizer.encode(formatted, first_turn && add_bos, /*add_eos=*/false);
        run_turn(std::move(turn_tokens), /*stream_text=*/true);
        first_turn = false;
    }
    return 0;
}
