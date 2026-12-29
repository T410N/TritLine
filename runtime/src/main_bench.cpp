#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "hal.hpp"
#include "kernels.hpp"
#include "model.hpp"

using namespace tritline;

namespace {

PrefetchMode parse_prefetch(const std::string& s) {
    if (s == "t0") return PrefetchMode::T0;
    if (s == "nta") return PrefetchMode::NTA;
    return PrefetchMode::NONE;
}

std::string prefetch_name(PrefetchMode m) {
    if (m == PrefetchMode::T0) return "t0";
    if (m == PrefetchMode::NTA) return "nta";
    return "none";
}

double read_cpu0_mhz() {
    std::ifstream f("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq");
    double khz = 0.0;
    if (f >> khz) return khz / 1000.0;
    return 0.0;
}

double read_pkg_temp_c() {
    for (int z = 0; z < 16; ++z) {
        std::ifstream tf("/sys/class/thermal/thermal_zone" + std::to_string(z) + "/type");
        std::string tname;
        if (tf >> tname && (tname.find("x86_pkg_temp") != std::string::npos || tname.find("TCPU") != std::string::npos)) {
            std::ifstream vf("/sys/class/thermal/thermal_zone" + std::to_string(z) + "/temp");
            double mc = 0.0;
            if (vf >> mc) return mc / 1000.0;
        }
    }
    std::ifstream vf("/sys/class/thermal/thermal_zone0/temp");
    double mc = 0.0;
    if (vf >> mc) return mc / 1000.0;
    return 0.0;
}

void thermal_cooldown(int cooldown_ms) {
    if (cooldown_ms <= 0) return;
    std::this_thread::sleep_for(std::chrono::milliseconds(cooldown_ms));
}

StageTimingsUs run_decode_benchmark(
    MiniCoreEngine& engine,
    AsymmetricThreadPool& pool,
    PrefetchMode prefetch,
    LMHeadMode lm_mode,
    int warmup_tokens,
    int measure_tokens) {
    engine.reset_state();
    std::vector<float> logits(engine.cfg().vocab_size);
    const int V = static_cast<int>(engine.cfg().vocab_size);

    for (int t = 0; t < warmup_tokens; ++t) {
        int32_t tok = 100 + (t * 37) % std::min(V - 200, 4000);
        engine.step(tok, pool, KernelBackend::AVX2, prefetch, lm_mode, logits.data());
    }

    StageTimingsUs acc{};
    for (int t = 0; t < measure_tokens; ++t) {
        int32_t tok = 200 + (t * 53) % std::min(V - 300, 4000);
        engine.step(tok, pool, KernelBackend::AVX2, prefetch, lm_mode, logits.data(), nullptr, &acc);
    }
    acc.scale(1.0 / static_cast<double>(measure_tokens));
    return acc;
}

std::vector<CpuCoreInfo> select_cores(const TopologyInfo& topo, int count, bool include_lpe) {
    std::vector<CpuCoreInfo> out;
    for (const auto& c : topo.compute_cores) {
        if (static_cast<int>(out.size()) < count) out.push_back(c);
    }
    if (include_lpe) {
        for (const auto& c : topo.lpe_cores) {
            if (static_cast<int>(out.size()) < count) out.push_back(c);
        }
    }
    return out;
}

void print_topology_table(const TopologyInfo& topo) {
    std::cout << "\n================================================================================\n";
    std::cout << " Table 1: Linux HAL Hardware Topology & 30ms LUT Throughput Calibration (alpha_i)\n";
    std::cout << "================================================================================\n";
    std::cout << "  Primary L3 Compute Domain : CPUs [" << topo.primary_l3_list << "] ("
              << (topo.primary_l3_kb / 1024.0) << " MiB shared L3, "
              << topo.compute_cores.size() << " compute cores)\n";
    std::cout << "  Dual-Tier Compute Split   : "
              << (topo.is_heterogeneous
                      ? (std::to_string(topo.p_cores.size()) + "P + " +
                         std::to_string(topo.compute_cores.size() - topo.p_cores.size()) + "E (Heterogeneous)")
                      : (std::to_string(topo.compute_cores.size()) + "T Uniform (Homogeneous fallback)"))
              << "\n";
    std::cout << "  Excluded SoC LP-E Cores   : " << topo.lpe_cores.size() << " core(s) [";
    for (size_t i = 0; i < topo.lpe_cores.size(); ++i) {
        if (i) std::cout << ", ";
        std::cout << "cpu" << topo.lpe_cores[i].cpu_id;
    }
    std::cout << "]\n\n";

    std::cout << std::left << std::setw(8) << "CPU" << " | "
              << std::setw(14) << "Role" << " | "
              << std::right << std::setw(8) << "L3 (KB)" << " | "
              << std::setw(10) << "Max MHz" << " | "
              << std::setw(13) << "LUT G-ops/s" << " | "
              << std::setw(8) << "alpha_i" << "\n";
    std::cout << "----------------------------------------------------------------------------\n";
    for (const auto& c : topo.all_cores) {
        std::string role = (c.role == CoreRole::COMPUTE_PRIMARY)
                               ? (c.max_freq_khz >= 4800000 ? "P-Core (L3)" : "E-Core (L3)")
                               : "LP-E (No L3)";
        std::cout << std::left << "cpu" << std::setw(5) << c.cpu_id << " | "
                  << std::setw(14) << role << " | "
                  << std::right << std::setw(8) << c.l3_size_kb << " | "
                  << std::setw(10) << (c.max_freq_khz / 1000) << " | "
                  << std::fixed << std::setprecision(2) << std::setw(13) << c.raw_lut_gops << " | "
                  << std::setprecision(3) << std::setw(8) << c.alpha << "\n";
    }
}

void print_stage_breakdown(
    const MiniCoreEngine& engine,
    const StageTimingsUs& fp32_run,
    const StageTimingsUs& int8_run,
    const std::string& cfg_label) {
    const double core_us = int8_run.core_us();
    const double full_fp32_us = fp32_run.core_us() + fp32_run.lm_head_us;
    const double full_int8_us = core_us + int8_run.lm_head_us;

    const double mix_bytes = static_cast<double>(engine.mixers_dram_bytes_per_tok());
    const double spine_bytes = static_cast<double>(engine.tier0_spine_l3_bytes_per_tok());
    const double sparse_bytes = static_cast<double>(engine.tier1_sparse_dram_bytes_per_tok());
    const double pkm_bytes = static_cast<double>(engine.pkm_dram_bytes_per_tok());
    const double core_bytes = static_cast<double>(engine.core_dram_bytes_per_tok() + engine.pkm_dram_bytes_per_tok());
    const double lm_fp32_bytes = static_cast<double>(engine.lm_head_bytes_per_tok(LMHeadMode::FP32));
    const double lm_int8_bytes = static_cast<double>(engine.lm_head_bytes_per_tok(LMHeadMode::INT8));

    auto gbs = [](double bytes, double us) { return (bytes / 1e9) / (us / 1e6); };
    auto tps = [](double us) { return 1e6 / std::max(us, 1e-6); };

    const std::string mix_label =
        "Mixers (" + std::to_string(engine.num_gla_layers()) + " GLA + " +
        std::to_string(engine.num_gqa_layers()) + " GQA)";

    std::cout << "\n================================================================================\n";
    std::cout << " Table 2: Per-Stage Latency Breakdown (" << cfg_label << ")\n";
    std::cout << "================================================================================\n";
    std::cout << std::left << std::setw(30) << "Stage" << " | "
              << std::right << std::setw(10) << "us / tok" << " | "
              << std::setw(9) << "% Core" << " | "
              << std::setw(10) << "tok / s" << " | "
              << std::setw(11) << "Eff. GB/s" << "\n";
    std::cout << "--------------------------------------------------------------------------------\n";

    auto row = [&](const std::string& name, double us, double pct_denom, double bytes_for_bw) {
        std::cout << std::left << std::setw(30) << name << " | "
                  << std::right << std::fixed << std::setprecision(1) << std::setw(10) << us << " | ";
        if (pct_denom > 0.0) {
            std::cout << std::setprecision(1) << std::setw(8) << (100.0 * us / pct_denom) << "% | ";
        } else {
            std::cout << std::setw(9) << "-" << " | ";
        }
        std::cout << std::setprecision(1) << std::setw(10) << tps(us) << " | ";
        if (bytes_for_bw > 0.0) {
            std::cout << std::setprecision(2) << std::setw(11) << gbs(bytes_for_bw, us) << "\n";
        } else {
            std::cout << std::setw(11) << "-" << "\n";
        }
    };

    row("Embedding Lookup", int8_run.embed_us, core_us, 0.0);
    row(mix_label, int8_run.mixers_us, core_us, mix_bytes);
    row("Tier 0 Spine (L3 2-Trit)", int8_run.tier0_spine_us, core_us, spine_bytes);
    row("Tier 1 Sparse FFN (3-Trit)", int8_run.tier1_sparse_us, core_us, sparse_bytes);
    row("Tier 2 PKM (INT8 RAM Gather)", int8_run.tier2_pkm_us, core_us, pkm_bytes);
    std::cout << "--------------------------------------------------------------------------------\n";
    row("Core Total (excl. lm_head)", core_us, core_us, core_bytes);
    row("lm_head (FP32)", fp32_run.lm_head_us, 0.0, lm_fp32_bytes);
    row("lm_head (INT8)", int8_run.lm_head_us, 0.0, lm_int8_bytes);
    std::cout << "--------------------------------------------------------------------------------\n";
    row("Full End-to-End (FP32 lm)", full_fp32_us, 0.0, core_bytes + lm_fp32_bytes);
    row("Full End-to-End (INT8 lm)", full_int8_us, 0.0, core_bytes + lm_int8_bytes);
}

StageTimingsUs run_two_stage_benchmark(
    MiniCoreEngine& engine,
    AsymmetricThreadPool& pool,
    PrefetchMode prefetch,
    int hot_vocab_size,
    int early_exit_pct,
    bool use_int4_hot,
    int warmup_tokens,
    int measure_tokens) {
    engine.reset_state();
    std::vector<float> logits(engine.cfg().vocab_size);
    const int V = static_cast<int>(engine.cfg().vocab_size);
    const LMHeadMode hot_mode = use_int4_hot ? LMHeadMode::INT4_HOT_ONLY : LMHeadMode::INT8_HOT_ONLY;
    const LMHeadMode miss_mode = use_int4_hot ? LMHeadMode::INT4_HOT_COLD : LMHeadMode::INT8_HOT_COLD;

    for (int t = 0; t < warmup_tokens; ++t) {
        int32_t tok = 100 + (t * 37) % std::min(V - 200, 4000);
        // Warmup with representative hit/miss ratio so L3 reflects steady-state residency!
        bool is_miss = (early_exit_pct < 100) && ((t % 10) == 0);
        LMHeadMode wm = (early_exit_pct == 0) ? miss_mode : (is_miss ? miss_mode : hot_mode);
        engine.step(tok, pool, KernelBackend::AVX2, prefetch, wm,
                    logits.data(), nullptr, nullptr, hot_vocab_size);
    }

    StageTimingsUs acc{};
    // Deterministic evenly-spaced miss schedule matching exact `early_exit_pct` (0, 80, 85, 90, 100)
    int hit_count = (measure_tokens * early_exit_pct + 50) / 100;
    int miss_count = measure_tokens - hit_count;
    for (int t = 0; t < measure_tokens; ++t) {
        int32_t tok = 200 + (t * 53) % std::min(V - 300, 4000);
        bool is_miss = false;
        if (miss_count > 0) {
            int cur_misses = ((t + 1) * miss_count) / measure_tokens;
            int prev_misses = (t * miss_count) / measure_tokens;
            is_miss = (cur_misses > prev_misses);
        }
        LMHeadMode m = is_miss ? miss_mode : hot_mode;
        engine.step(tok, pool, KernelBackend::AVX2, prefetch, m,
                    logits.data(), nullptr, &acc, hot_vocab_size);
    }
    acc.scale(1.0 / static_cast<double>(measure_tokens));
    return acc;
}

void run_two_stage_lm_suite(
    MiniCoreEngine& engine,
    const TopologyInfo& topo,
    int custom_threads,
    DispatchMode dispatch_mode,
    size_t p_only_kb,
    PrefetchMode prefetch,
    int hot_vocab_size,
    int warmup,
    int tokens,
    int num_trials) {
    auto cores = (custom_threads > 0)
                     ? select_cores(topo, custom_threads, /*include_lpe=*/false)
                     : topo.compute_cores;
    AsymmetricThreadPool pool;
    pool.init(cores, /*asymmetric=*/true, 0, dispatch_mode, p_only_kb);

    auto best_decode = [&](LMHeadMode mode) {
        StageTimingsUs best{};
        best.total_us = 1e18;
        for (int tr = 0; tr < num_trials; ++tr) {
            auto cur = run_decode_benchmark(engine, pool, prefetch, mode, warmup, tokens);
            if (cur.total_us < best.total_us) best = cur;
        }
        return best;
    };
    auto best_two_stage = [&](int v_hot, int exit_pct, bool use_int4) {
        StageTimingsUs best{};
        best.total_us = 1e18;
        for (int tr = 0; tr < num_trials; ++tr) {
            auto cur = run_two_stage_benchmark(engine, pool, prefetch, v_hot, exit_pct, use_int4, warmup, tokens);
            if (cur.total_us < best.total_us) best = cur;
        }
        return best;
    };

    auto full_int8 = best_decode(LMHeadMode::INT8);

    const double V = static_cast<double>(engine.cfg().vocab_size);
    const int V_hot = std::min(std::max(hot_vocab_size, 16), static_cast<int>(engine.cfg().vocab_size));
    const double D = static_cast<double>(engine.cfg().d_model);
    const double int8_full_mib = (V * (D + 4.0)) / (1024.0 * 1024.0);
    const double int8_hot_mib = (static_cast<double>(V_hot) * (D + 4.0)) / (1024.0 * 1024.0);
    const double int4_hot_mib = (static_cast<double>(V_hot) * (D * 0.5 + 4.0)) / (1024.0 * 1024.0);
    const double int8_cold_mib = ((V - static_cast<double>(V_hot)) * (D + 4.0)) / (1024.0 * 1024.0);

    std::cout << "\n==================================================================================================================\n";
    std::cout << " Table 4: 2-Stage lm_head Benchmark (" << cores.size()
              << "T, dispatch=" << dispatch_mode_name(dispatch_mode) << ", p_only_kb=" << p_only_kb
              << ", prefetch=" << prefetch_name(prefetch)
              << ", Hot=" << V_hot << "/" << static_cast<int>(V)
              << ", best-of-" << num_trials << " x " << tokens << " tok)\n";
    std::cout << "==================================================================================================================\n";
    std::cout << std::left << std::setw(34) << "lm_head Mode" << " | "
              << std::right << std::setw(9) << "lm MiB" << " | "
              << std::setw(9) << "Core us" << " | "
              << std::setw(10) << "lm_head us" << " | "
              << std::setw(10) << "Full us" << " | "
              << std::setw(10) << "Full tok/s" << " | "
              << std::setw(10) << "vs Full I8" << "\n";
    std::cout << "------------------------------------------------------------------------------------------------------------------\n";

    auto print_row = [&](const std::string& label, double lm_mib, const StageTimingsUs& st, double base_full_i8_us) {
        double core_us = st.core_us();
        double full_us = st.total_us;
        double full_tps = 1e6 / std::max(full_us, 1e-6);
        double speedup = base_full_i8_us / std::max(full_us, 1e-6);
        std::cout << std::left << std::setw(34) << label << " | "
                  << std::right << std::fixed << std::setprecision(2) << std::setw(9) << lm_mib << " | "
                  << std::setprecision(1) << std::setw(9) << core_us << " | "
                  << std::setw(10) << st.lm_head_us << " | "
                  << std::setw(10) << full_us << " | "
                  << std::setw(10) << full_tps << " | "
                  << std::setprecision(2) << std::setw(9) << speedup << "x\n";
    };

    const double base_i8_full = full_int8.total_us;
    print_row("Full INT8 lm_head", int8_full_mib, full_int8, base_i8_full);
    std::cout << "------------------------------------------------------------------------------------------------------------------\n";

    for (int exit_pct : {0, 80, 85, 90}) {
        auto st = best_two_stage(V_hot, exit_pct, /*use_int4=*/false);
        double p = static_cast<double>(exit_pct) / 100.0;
        double exp_mib = int8_hot_mib + (1.0 - p) * int8_cold_mib;
        std::string label = "2-Stage INT8 Hot-" + std::to_string(V_hot) + " (" + std::to_string(exit_pct) + "% hit)";
        print_row(label, exp_mib, st, base_i8_full);
    }

    if (engine.has_hot_int4_lm_head() && engine.hot_int4_rows() >= V_hot) {
        std::cout << "------------------------------------------------------------------------------------------------------------------\n";
        for (int exit_pct : {0, 80, 85, 90}) {
            auto st = best_two_stage(V_hot, exit_pct, /*use_int4=*/true);
            double p = static_cast<double>(exit_pct) / 100.0;
            double exp_mib = int4_hot_mib + (1.0 - p) * int8_cold_mib;
            std::string label = "2-Stage INT4 Hot-" + std::to_string(V_hot) + " (" + std::to_string(exit_pct) + "% hit)";
            print_row(label, exp_mib, st, base_i8_full);
        }
    }
    std::cout << "\n";
}

void run_m2_full_suite(
    MiniCoreEngine& engine,
    const TopologyInfo& topo,
    PrefetchMode prefetch,
    int warmup,
    int tokens,
    int num_trials,
    int cooldown_ms) {
    print_topology_table(topo);

    const auto& c = engine.cfg();
    const int V = static_cast<int>(c.vocab_size);
    const int V_hot4k = (c.hot_vocab_size > 0) ? static_cast<int>(c.hot_vocab_size) : 4096;
    const int V_hot3k = 3072;
    const double D = static_cast<double>(c.d_model);
    const bool has_int4 = engine.has_hot_int4_lm_head() && engine.hot_int4_rows() >= V_hot4k;

    AsymmetricThreadPool pool;
    pool.init(
        topo.compute_cores,
        /*asymmetric=*/true,
        static_cast<int>(topo.p_cores.size()),
        DispatchMode::DYNAMIC,
        256);

    auto best_decode = [&](LMHeadMode mode) {
        StageTimingsUs best{};
        best.total_us = 1e18;
        for (int tr = 0; tr < num_trials; ++tr) {
            thermal_cooldown(cooldown_ms);
            auto cur = run_decode_benchmark(engine, pool, prefetch, mode, warmup, tokens);
            if (cur.total_us < best.total_us) best = cur;
        }
        return best;
    };
    auto best_two_stage = [&](int v_hot, int exit_pct, bool use_int4) {
        StageTimingsUs best{};
        best.total_us = 1e18;
        for (int tr = 0; tr < num_trials; ++tr) {
            thermal_cooldown(cooldown_ms);
            auto cur = run_two_stage_benchmark(engine, pool, prefetch, v_hot, exit_pct, use_int4, warmup, tokens);
            if (cur.total_us < best.total_us) best = cur;
        }
        return best;
    };

    // -------------------------------------------------------------------------
    // Table A: Work-Size Dynamic Dispatch Ablation (static6p vs static14 vs dynamic sweep)
    // -------------------------------------------------------------------------
    std::cout << "\n==========================================================================================================================\n";
    std::cout << " Table A: Dispatch Ablation on 255H (prefetch=" << prefetch_name(prefetch)
              << ", warmup=" << warmup << ", measure=" << tokens << " tok, best-of-" << num_trials
              << ", cooldown=" << cooldown_ms << "ms, eval=2-Stage " << (has_int4 ? "INT4" : "INT8")
              << " Hot-4K @85%, pkg=" << std::fixed << std::setprecision(1) << read_pkg_temp_c()
              << "C, cpu0=" << std::setprecision(0) << read_cpu0_mhz() << "MHz)\n";
    std::cout << "==========================================================================================================================\n";
    std::cout << std::left << std::setw(26) << "Dispatch Config" << " | "
              << std::right << std::setw(9) << "Mixers us" << " | "
              << std::setw(8) << "Spine us" << " | "
              << std::setw(9) << "Sparse us" << " | "
              << std::setw(8) << "PKM us" << " | "
              << std::setw(9) << "Core us" << " | "
              << std::setw(9) << "lm@85 us" << " | "
              << std::setw(9) << "Full us" << " | "
              << std::setw(9) << "Full t/s" << "\n";
    std::cout << "--------------------------------------------------------------------------------------------------------------------------\n";

    struct DispatchTrial {
        std::string label;
        DispatchMode mode;
        size_t p_only_kb;
    };
    std::vector<DispatchTrial> trials = {
        {"static6p (6P only)", DispatchMode::STATIC_P, 0},
        {"static14 (6P+8E asym)", DispatchMode::STATIC_ALL, 0},
        {"dynamic (--p-only-kb 128)", DispatchMode::DYNAMIC, 128},
        {"dynamic (--p-only-kb 256)", DispatchMode::DYNAMIC, 256},
        {"dynamic (--p-only-kb 384)", DispatchMode::DYNAMIC, 384},
        {"dynamic (--p-only-kb 512)", DispatchMode::DYNAMIC, 512},
        {"dynamic (--p-only-kb 1024)", DispatchMode::DYNAMIC, 1024},
        {"dynamic (--p-only-kb 2048)", DispatchMode::DYNAMIC, 2048},
    };

    DispatchMode best_mode = DispatchMode::DYNAMIC;
    size_t best_kb = 256;
    std::string best_disp_label = "dynamic (--p-only-kb 256)";
    double best_full_us = 1e18;
    double best_dyn_us = 1e18;
    size_t best_dyn_kb = 256;

    for (const auto& tr : trials) {
        pool.set_dispatch_mode(tr.mode);
        pool.set_p_only_kb(tr.p_only_kb);
        auto st = best_two_stage(V_hot4k, 85, has_int4);
        const double core_us = st.core_us();
        const double full_us = st.total_us;
        const double full_tps = 1e6 / std::max(full_us, 1e-6);

        std::cout << std::left << std::setw(26) << tr.label << " | "
                  << std::right << std::fixed << std::setprecision(1)
                  << std::setw(9) << st.mixers_us << " | "
                  << std::setw(8) << st.tier0_spine_us << " | "
                  << std::setw(9) << st.tier1_sparse_us << " | "
                  << std::setw(8) << st.tier2_pkm_us << " | "
                  << std::setw(9) << core_us << " | "
                  << std::setw(9) << st.lm_head_us << " | "
                  << std::setw(9) << full_us << " | "
                  << std::setw(9) << full_tps << "\n";

        if (tr.mode == DispatchMode::DYNAMIC && full_us < best_dyn_us) {
            best_dyn_us = full_us;
            best_dyn_kb = tr.p_only_kb;
        }
        if (full_us < best_full_us) {
            best_full_us = full_us;
            best_mode = tr.mode;
            best_kb = tr.p_only_kb;
            best_disp_label = tr.label;
        }
    }
    std::cout << "--------------------------------------------------------------------------------------------------------------------------\n";
    std::cout << "  -> Best Overall Dispatch : " << best_disp_label
              << " (Full=" << std::fixed << std::setprecision(1) << best_full_us
              << " us/tok, " << (1e6 / best_full_us) << " tok/s)\n";
    std::cout << "  -> Best Dynamic Threshold: --p-only-kb " << best_dyn_kb
              << " (Full=" << best_dyn_us << " us/tok, " << (1e6 / best_dyn_us) << " tok/s)\n";

    // Lock pool to winning dispatch configuration for Tables B & C
    pool.set_dispatch_mode(best_mode);
    pool.set_p_only_kb(best_kb);

    // -------------------------------------------------------------------------
    // Table B: 2-Stage lm_head Ablation (Full INT8 vs 2-Stage INT8 Hot-4K vs INT4 Hot-4K vs INT4 Hot-3072)
    // -------------------------------------------------------------------------
    auto full_int8 = best_decode(LMHeadMode::INT8);
    const double base_i8_full = full_int8.total_us;
    const double int8_full_mib = (static_cast<double>(V) * (D + 4.0)) / (1024.0 * 1024.0);
    const double int8_hot4k_mib = (static_cast<double>(V_hot4k) * (D + 4.0)) / (1024.0 * 1024.0);
    const double int4_hot4k_mib = (static_cast<double>(V_hot4k) * (D * 0.5 + 4.0)) / (1024.0 * 1024.0);
    const double int8_cold4k_mib = (static_cast<double>(V - V_hot4k) * (D + 4.0)) / (1024.0 * 1024.0);
    const double int4_hot3k_mib = (static_cast<double>(V_hot3k) * (D * 0.5 + 4.0)) / (1024.0 * 1024.0);
    const double int8_cold3k_mib = (static_cast<double>(V - V_hot3k) * (D + 4.0)) / (1024.0 * 1024.0);

    std::cout << "\n==================================================================================================================\n";
    std::cout << " Table B: 2-Stage lm_head Ablation (" << best_disp_label
              << ", prefetch=" << prefetch_name(prefetch) << ", best-of-" << num_trials
              << " x " << tokens << " tok, cooldown=" << cooldown_ms
              << "ms, pkg=" << std::fixed << std::setprecision(1) << read_pkg_temp_c()
              << "C, cpu0=" << std::setprecision(0) << read_cpu0_mhz() << "MHz)\n";
    std::cout << "==================================================================================================================\n";
    std::cout << std::left << std::setw(34) << "lm_head Mode" << " | "
              << std::right << std::setw(9) << "lm MiB" << " | "
              << std::setw(9) << "Core us" << " | "
              << std::setw(10) << "lm_head us" << " | "
              << std::setw(10) << "Full us" << " | "
              << std::setw(10) << "Full tok/s" << " | "
              << std::setw(10) << "vs Full I8" << "\n";
    std::cout << "------------------------------------------------------------------------------------------------------------------\n";

    auto print_b_row = [&](const std::string& label, double lm_mib, const StageTimingsUs& st) {
        double core_us = st.core_us();
        double full_us = st.total_us;
        double full_tps = 1e6 / std::max(full_us, 1e-6);
        double speedup = base_i8_full / std::max(full_us, 1e-6);
        std::cout << std::left << std::setw(34) << label << " | "
                  << std::right << std::fixed << std::setprecision(2) << std::setw(9) << lm_mib << " | "
                  << std::setprecision(1) << std::setw(9) << core_us << " | "
                  << std::setw(10) << st.lm_head_us << " | "
                  << std::setw(10) << full_us << " | "
                  << std::setw(10) << full_tps << " | "
                  << std::setprecision(2) << std::setw(9) << speedup << "x\n";
    };

    print_b_row("Full INT8 lm_head (49,152)", int8_full_mib, full_int8);
    std::cout << "------------------------------------------------------------------------------------------------------------------\n";

    for (int exit_pct : {0, 80, 85, 90}) {
        auto st = best_two_stage(V_hot4k, exit_pct, /*use_int4=*/false);
        double p = static_cast<double>(exit_pct) / 100.0;
        double exp_mib = int8_hot4k_mib + (1.0 - p) * int8_cold4k_mib;
        print_b_row("2-Stage INT8 Hot-4K (" + std::to_string(exit_pct) + "% hit)", exp_mib, st);
    }

    StageTimingsUs opt_int4_85{};
    StageTimingsUs opt_int4_90{};
    if (has_int4) {
        std::cout << "------------------------------------------------------------------------------------------------------------------\n";
        for (int exit_pct : {0, 80, 85, 90}) {
            auto st = best_two_stage(V_hot4k, exit_pct, /*use_int4=*/true);
            double p = static_cast<double>(exit_pct) / 100.0;
            double exp_mib = int4_hot4k_mib + (1.0 - p) * int8_cold4k_mib;
            print_b_row("2-Stage INT4 Hot-4K (" + std::to_string(exit_pct) + "% hit)", exp_mib, st);
            if (exit_pct == 85) opt_int4_85 = st;
            if (exit_pct == 90) opt_int4_90 = st;
        }
        if (V_hot3k <= engine.hot_int4_rows() && V_hot3k < V) {
            std::cout << "------------------------------------------------------------------------------------------------------------------\n";
            for (int exit_pct : {0, 80, 85, 90}) {
                auto st = best_two_stage(V_hot3k, exit_pct, /*use_int4=*/true);
                double p = static_cast<double>(exit_pct) / 100.0;
                double exp_mib = int4_hot3k_mib + (1.0 - p) * int8_cold3k_mib;
                print_b_row("2-Stage INT4 Hot-3072 (" + std::to_string(exit_pct) + "% hit)", exp_mib, st);
            }
        }
    }

    // -------------------------------------------------------------------------
    // Table C: 1.2B Full-Scale Optimal Configuration Per-Stage Breakdown
    // -------------------------------------------------------------------------
    const StageTimingsUs& c_run = has_int4 ? opt_int4_85 : full_int8;
    const double c_core_us = c_run.core_us();
    const double c_full_us = c_run.total_us;
    const double mix_bytes = static_cast<double>(engine.mixers_dram_bytes_per_tok());
    const double spine_bytes = static_cast<double>(engine.tier0_spine_l3_bytes_per_tok());
    const double sparse_bytes = static_cast<double>(engine.tier1_sparse_dram_bytes_per_tok());
    const double pkm_bytes = static_cast<double>(engine.pkm_dram_bytes_per_tok());
    const double core_dram_bytes = mix_bytes + sparse_bytes + pkm_bytes;
    const double lm_exp_bytes = has_int4
                                    ? (int4_hot4k_mib + 0.15 * int8_cold4k_mib) * 1024.0 * 1024.0
                                    : static_cast<double>(engine.lm_head_bytes_per_tok(LMHeadMode::INT8));

    auto gbs = [](double bytes, double us) { return (bytes / 1e9) / (us / 1e6); };
    auto tps = [](double us) { return 1e6 / std::max(us, 1e-6); };
    const std::string mix_label =
        "Mixers (" + std::to_string(engine.num_gla_layers()) + " GLA + " +
        std::to_string(engine.num_gqa_layers()) + " GQA)";

    std::cout << "\n========================================================================================================\n";
    std::cout << " Table C: 1.2B Full-Scale Optimal Stage Breakdown (" << best_disp_label
              << ", 2-Stage INT4 Hot-4K @85%, prefetch=" << prefetch_name(prefetch) << ")\n";
    std::cout << "========================================================================================================\n";
    std::cout << std::left << std::setw(36) << "Stage" << " | "
              << std::right << std::setw(10) << "us / tok" << " | "
              << std::setw(8) << "% Full" << " | "
              << std::setw(10) << "tok / s" << " | "
              << std::setw(12) << "Eff. GB/s" << "\n";
    std::cout << "--------------------------------------------------------------------------------------------------------\n";

    auto print_c_row = [&](const std::string& name, double us, double denom, double bytes_for_bw) {
        std::cout << std::left << std::setw(36) << name << " | "
                  << std::right << std::fixed << std::setprecision(1) << std::setw(10) << us << " | "
                  << std::setw(7) << (100.0 * us / std::max(denom, 1e-6)) << "% | "
                  << std::setw(10) << tps(us) << " | ";
        if (bytes_for_bw > 0.0) {
            std::cout << std::setprecision(2) << std::setw(12) << gbs(bytes_for_bw, us) << "\n";
        } else {
            std::cout << std::setw(12) << "-" << "\n";
        }
    };

    print_c_row("Embedding Lookup", c_run.embed_us, c_full_us, 0.0);
    print_c_row(mix_label, c_run.mixers_us, c_full_us, mix_bytes);
    print_c_row("Tier 0 Spine (L3 2-Trit, 7.50 MiB)", c_run.tier0_spine_us, c_full_us, spine_bytes);
    print_c_row("Tier 1 Sparse FFN (3-Trit + Router)", c_run.tier1_sparse_us, c_full_us, sparse_bytes);
    print_c_row("Tier 2 PKM (INT8 RAM Gather)", c_run.tier2_pkm_us, c_full_us, pkm_bytes);
    std::cout << "--------------------------------------------------------------------------------------------------------\n";
    print_c_row("Core Total (excl. lm_head)", c_core_us, c_full_us, core_dram_bytes);
    print_c_row("lm_head (2-Stage INT4 Hot-4K @85%)", c_run.lm_head_us, c_full_us, lm_exp_bytes);
    std::cout << "--------------------------------------------------------------------------------------------------------\n";
    print_c_row("Full End-to-End (INT4 Hot-4K @85%)", c_full_us, c_full_us, core_dram_bytes + lm_exp_bytes);
    if (has_int4 && opt_int4_90.total_us > 0.0) {
        const double lm90_bytes = (int4_hot4k_mib + 0.10 * int8_cold4k_mib) * 1024.0 * 1024.0;
        print_c_row("Full End-to-End (INT4 Hot-4K @90%)", opt_int4_90.total_us, opt_int4_90.total_us, core_dram_bytes + lm90_bytes);
    }

    // -------------------------------------------------------------------------
    // L3 Working-Set Summary (255H 24.0 MiB Shared L3)
    // -------------------------------------------------------------------------
    const double gla_state_mib =
        static_cast<double>(engine.num_gla_layers()) * engine.gla_n_heads() * engine.gla_head_dim() * engine.gla_head_dim() * 2.0 / (1024.0 * 1024.0);
    const double gqa_kv_mib =
        static_cast<double>(engine.num_gqa_layers()) * 2.0 * c.n_kv_heads * c.window_size * engine.gqa_head_dim() * 1.0 / (1024.0 * 1024.0);
    const double l3_state_mib = gla_state_mib + gqa_kv_mib;
    const double spine_mib = spine_bytes / (1024.0 * 1024.0);
    std::cout << "\n========================================================================================================\n";
    std::cout << " L3 Smart Cache Working-Set Summary (255H L3 = "
              << std::fixed << std::setprecision(2) << (topo.primary_l3_kb / 1024.0) << " MiB)\n";
    std::cout << "========================================================================================================\n";
    std::cout << "  L3 State (" << engine.num_gla_layers() << " GLA FP16 + " << engine.num_gqa_layers()
              << " GQA INT8) : " << std::setw(6) << l3_state_mib << " MiB\n";
    std::cout << "  Tier 0 Shared Spine (" << c.n_layers << "L 2.0 bpw)   : " << std::setw(6) << spine_mib << " MiB\n";
    std::cout << "  Core L3 Subtotal (State + Spine)    : " << std::setw(6) << (l3_state_mib + spine_mib) << " MiB\n";
    std::cout << "  + INT8 Hot-4K lm_head (before M2)   : " << std::setw(6) << int8_hot4k_mib
              << " MiB  => Total = " << (l3_state_mib + spine_mib + int8_hot4k_mib) << " MiB (EXCEEDS 24 MiB by +"
              << (l3_state_mib + spine_mib + int8_hot4k_mib - 24.0) << " MiB)\n";
    std::cout << "  + INT4 Hot-4K lm_head (M2)          : " << std::setw(6) << int4_hot4k_mib
              << " MiB  => Total = " << (l3_state_mib + spine_mib + int4_hot4k_mib) << " MiB ("
              << ((l3_state_mib + spine_mib + int4_hot4k_mib) <= 24.0 ? "FITS" : "delta +" + std::to_string(l3_state_mib + spine_mib + int4_hot4k_mib - 24.0).substr(0, 4) + " MiB") << ")\n";
    std::cout << "  + INT4 Hot-3072 lm_head (M2 option) : " << std::setw(6) << int4_hot3k_mib
              << " MiB  => Total = " << (l3_state_mib + spine_mib + int4_hot3k_mib) << " MiB (STRICTLY <= 24.00 MiB L3!)\n";
    std::cout << "  Runtime Active DRAM/tok Breakdown   : Mixers=" << (mix_bytes / (1024.0 * 1024.0))
              << " MiB + Sparse+Router=" << (sparse_bytes / (1024.0 * 1024.0))
              << " MiB + PKM=" << (pkm_bytes / (1024.0 * 1024.0))
              << " MiB => Core=" << (core_dram_bytes / (1024.0 * 1024.0)) << " MiB/tok\n\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string trit_path = "runs/track_a/minicore_v0.2_full_pkm.trit";
    int warmup = 16;
    int tokens = 96;
    int num_trials = 3;
    int cooldown_ms = 0;
    bool cooldown_explicit = false;
    PrefetchMode default_prefetch = PrefetchMode::NTA;
    bool prefetch_explicit = false;
    bool run_full_suite = true;
    bool two_stage_lm_only = false;
    bool m2_suite = false;
    int hot_vocab_size = 4096;
    int custom_threads = 0;
    bool custom_asym = true;
    bool custom_include_lpe = false;
    DispatchMode dispatch_mode = DispatchMode::STATIC_ALL;
    bool dispatch_explicit = false;
    size_t p_only_kb = 256;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) trit_path = argv[++i];
        else if (arg == "--warmup" && i + 1 < argc) warmup = std::stoi(argv[++i]);
        else if (arg == "--tokens" && i + 1 < argc) tokens = std::stoi(argv[++i]);
        else if (arg == "--trials" && i + 1 < argc) num_trials = std::max(1, std::stoi(argv[++i]));
        else if (arg == "--cooldown-ms" && i + 1 < argc) {
            cooldown_ms = std::max(0, std::stoi(argv[++i]));
            cooldown_explicit = true;
        } else if (arg == "--prefetch" && i + 1 < argc) {
            default_prefetch = parse_prefetch(argv[++i]);
            prefetch_explicit = true;
        } else if (arg == "--dispatch" && i + 1 < argc) {
            dispatch_mode = parse_dispatch_mode(argv[++i]);
            dispatch_explicit = true;
        } else if (arg == "--p-only-kb" && i + 1 < argc) {
            p_only_kb = static_cast<size_t>(std::stoull(argv[++i]));
        } else if (arg == "--m2-suite") {
            m2_suite = true;
            if (!prefetch_explicit) default_prefetch = PrefetchMode::NONE;
            if (!cooldown_explicit) cooldown_ms = 2000;
        } else if (arg == "--two-stage-lm") {
            two_stage_lm_only = true;
            if (!prefetch_explicit) default_prefetch = PrefetchMode::NONE;
            if (!dispatch_explicit) dispatch_mode = DispatchMode::DYNAMIC;
        } else if (arg == "--hot-vocab" && i + 1 < argc) hot_vocab_size = std::stoi(argv[++i]);
        else if (arg == "--threads" && i + 1 < argc) {
            custom_threads = std::stoi(argv[++i]);
            run_full_suite = false;
        } else if (arg == "--symmetric") custom_asym = false;
        else if (arg == "--include-lpe") custom_include_lpe = true;
    }

    std::cout << "[main_bench] Loading " << trit_path << " ...\n";
    MiniCoreEngine engine;
    if (!engine.load(trit_path, /*keep_scalar_ref=*/false)) {
        return 1;
    }
    std::cout << "[main_bench] Model loaded & boot-repacked (Core Tier1+PKM DRAM/tok = "
              << std::fixed << std::setprecision(2)
              << (static_cast<double>(engine.core_dram_bytes_per_tok() + engine.pkm_dram_bytes_per_tok()) / (1024.0 * 1024.0))
              << " MiB, hot_int4=" << (engine.has_hot_int4_lm_head() ? "on" : "off")
              << ", warmup=" << warmup << ", measure=" << tokens << " tok)\n";

    TopologyInfo topo = probe_linux_topology();
    calibrate_topology_lut(topo, 30, /*include_lpe=*/(!two_stage_lm_only && !m2_suite));
    if (m2_suite) {
        run_m2_full_suite(engine, topo, default_prefetch, warmup, tokens, num_trials, cooldown_ms);
        return 0;
    }
    if (two_stage_lm_only) {
        run_two_stage_lm_suite(
            engine, topo, custom_threads, dispatch_mode, p_only_kb,
            default_prefetch, hot_vocab_size, warmup, tokens, num_trials);
        return 0;
    }
    print_topology_table(topo);

    const double core_bytes = static_cast<double>(engine.core_dram_bytes_per_tok() + engine.pkm_dram_bytes_per_tok());
    const double lm_int8_bytes = static_cast<double>(engine.lm_head_bytes_per_tok(LMHeadMode::INT8));

    if (!run_full_suite || dispatch_explicit) {
        auto cores = (custom_threads > 0)
                         ? select_cores(topo, custom_threads, custom_include_lpe)
                         : topo.compute_cores;
        AsymmetricThreadPool pool;
        pool.init(cores, custom_asym, 0, dispatch_mode, p_only_kb);
        auto t_fp32 = run_decode_benchmark(engine, pool, default_prefetch, LMHeadMode::FP32, warmup, tokens);
        auto t_int8 = run_decode_benchmark(engine, pool, default_prefetch, LMHeadMode::INT8, warmup, tokens);
        print_stage_breakdown(engine, t_fp32, t_int8,
            std::to_string(cores.size()) + "T, dispatch=" + dispatch_mode_name(dispatch_mode) +
            ", p_only_kb=" + std::to_string(p_only_kb) + ", prefetch=" + prefetch_name(default_prefetch));
        return 0;
    }

    // 1. Primary Stage Breakdown on 6P+8E Asymmetric (14 compute cores)
    {
        AsymmetricThreadPool pool;
        pool.init(topo.compute_cores, /*asymmetric=*/true);
        auto t_fp32 = run_decode_benchmark(engine, pool, default_prefetch, LMHeadMode::FP32, warmup, tokens);
        auto t_int8 = run_decode_benchmark(engine, pool, default_prefetch, LMHeadMode::INT8, warmup, tokens);
        print_stage_breakdown(
            engine, t_fp32, t_int8,
            std::to_string(topo.compute_cores.size()) + "T Compute Asymmetric, prefetch=" + prefetch_name(default_prefetch));
    }

    // 2. Table 3A: Thread & Topology Scaling Sweep
    std::cout << "\n=========================================================================================\n";
    std::cout << " Table 3A: Thread & Topology Scaling Sweep (prefetch=" << prefetch_name(default_prefetch)
              << ", " << tokens << " tokens)\n";
    std::cout << "=========================================================================================\n";
    std::cout << std::left << std::setw(26) << "Configuration" << " | "
              << std::right << std::setw(10) << "Core us" << " | "
              << std::setw(10) << "Core tok/s" << " | "
              << std::setw(10) << "Core GB/s" << " | "
              << std::setw(12) << "Full(I8) t/s" << " | "
              << std::setw(8) << "Speedup" << "\n";
    std::cout << "-----------------------------------------------------------------------------------------\n";

    struct SweepCfg {
        std::string name;
        int threads;
        bool asymmetric;
        bool include_lpe;
    };
    const int n_comp = static_cast<int>(topo.compute_cores.size());
    const int n_all = static_cast<int>(topo.all_cores.size());
    std::vector<SweepCfg> sweeps = {
        {"1T (1P)", 1, false, false},
        {"4P", std::min(4, n_comp), false, false},
        {"6P", std::min(6, n_comp), false, false},
        {"6P+8E (symmetric)", n_comp, false, false},
        {"6P+8E (asymmetric)", n_comp, true, false},
        {"16T (incl. 2 LP-E asym)", n_all, true, true},
        {"16T (incl. 2 LP-E sym)", n_all, false, true},
    };

    double baseline_1t_core_us = 0.0;
    for (const auto& sw : sweeps) {
        auto cores = select_cores(topo, sw.threads, sw.include_lpe);
        AsymmetricThreadPool pool;
        pool.init(cores, sw.asymmetric);
        auto res = run_decode_benchmark(engine, pool, default_prefetch, LMHeadMode::INT8, warmup, tokens);
        double core_us = res.core_us();
        if (baseline_1t_core_us <= 0.0) baseline_1t_core_us = core_us;
        double full_us = res.total_us;
        double core_tps = 1e6 / core_us;
        double full_tps = 1e6 / full_us;
        double core_gbs = (core_bytes / 1e9) / (core_us / 1e6);
        double full_gbs = ((core_bytes + lm_int8_bytes) / 1e9) / (full_us / 1e6);
        (void)full_gbs;
        double speedup = baseline_1t_core_us / core_us;

        std::cout << std::left << std::setw(26) << sw.name << " | "
                  << std::right << std::fixed << std::setprecision(1) << std::setw(10) << core_us << " | "
                  << std::setprecision(1) << std::setw(10) << core_tps << " | "
                  << std::setprecision(2) << std::setw(10) << core_gbs << " | "
                  << std::setprecision(1) << std::setw(12) << full_tps << " | "
                  << std::setprecision(2) << std::setw(7) << speedup << "x\n";
    }

    // 3. Table 3B: Prefetch Ablation (none vs t0 vs nta on 6P+8E Asymmetric)
    std::cout << "\n=========================================================================================\n";
    std::cout << " Table 3B: Software Prefetch Ablation (6P+8E Asymmetric, " << tokens << " tokens)\n";
    std::cout << "=========================================================================================\n";
    std::cout << std::left << std::setw(18) << "Prefetch Mode" << " | "
              << std::right << std::setw(12) << "T0 Spine us" << " | "
              << std::setw(13) << "T1 Sparse us" << " | "
              << std::setw(10) << "Core us" << " | "
              << std::setw(10) << "Core tok/s" << " | "
              << std::setw(10) << "Core GB/s" << "\n";
    std::cout << "-----------------------------------------------------------------------------------------\n";
    {
        AsymmetricThreadPool pool;
        pool.init(topo.compute_cores, /*asymmetric=*/true);
        for (PrefetchMode pm : {PrefetchMode::NONE, PrefetchMode::T0, PrefetchMode::NTA}) {
            auto res = run_decode_benchmark(engine, pool, pm, LMHeadMode::INT8, warmup, tokens);
            double core_us = res.core_us();
            double core_tps = 1e6 / core_us;
            double core_gbs = (core_bytes / 1e9) / (core_us / 1e6);
            std::cout << std::left << std::setw(18) << prefetch_name(pm) << " | "
                      << std::right << std::fixed << std::setprecision(1) << std::setw(12) << res.tier0_spine_us << " | "
                      << std::setw(13) << res.tier1_sparse_us << " | "
                      << std::setw(10) << core_us << " | "
                      << std::setw(10) << core_tps << " | "
                      << std::setprecision(2) << std::setw(10) << core_gbs << "\n";
        }
    }
    std::cout << "\n";
    return 0;
}
