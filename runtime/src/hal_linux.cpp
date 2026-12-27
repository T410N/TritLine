#include "hal.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <immintrin.h>
#include <map>
#include <pthread.h>
#include <sched.h>

#include "kernels.hpp"

namespace tritline {

namespace {

std::string read_sysfs_string(const std::string& path) {
    std::ifstream f(path);
    if (!f.is_open()) return "";
    std::string line;
    std::getline(f, line);
    while (!line.empty() && (line.back() == '\n' || line.back() == '\r' || line.back() == ' ')) {
        line.pop_back();
    }
    return line;
}

size_t parse_cache_size_kb(const std::string& s) {
    if (s.empty()) return 0;
    size_t val = 0;
    size_t i = 0;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
        val = val * 10 + static_cast<size_t>(s[i] - '0');
        ++i;
    }
    if (i < s.size() && (s[i] == 'M' || s[i] == 'm')) {
        val *= 1024;
    }
    return val;
}

uint64_t parse_u64(const std::string& s) {
    if (s.empty()) return 0;
    try {
        return std::stoull(s);
    } catch (...) {
        return 0;
    }
}

}  // namespace

TopologyInfo probe_linux_topology() {
    TopologyInfo topo;
    const std::string base = "/sys/devices/system/cpu";
    DIR* dir = opendir(base.c_str());
    if (!dir) {
        unsigned n = std::max(1u, std::thread::hardware_concurrency());
        for (unsigned i = 0; i < n; ++i) {
            CpuCoreInfo c;
            c.cpu_id = static_cast<int>(i);
            c.role = CoreRole::COMPUTE_PRIMARY;
            c.alpha = 1.0;
            topo.all_cores.push_back(c);
            topo.compute_cores.push_back(c);
        }
        return topo;
    }

    std::vector<int> cpu_ids;
    while (struct dirent* ent = readdir(dir)) {
        std::string name(ent->d_name);
        if (name.rfind("cpu", 0) == 0 && name.size() > 3) {
            bool all_digits = true;
            for (size_t i = 3; i < name.size(); ++i) {
                if (name[i] < '0' || name[i] > '9') {
                    all_digits = false;
                    break;
                }
            }
            if (all_digits) cpu_ids.push_back(std::stoi(name.substr(3)));
        }
    }
    closedir(dir);
    std::sort(cpu_ids.begin(), cpu_ids.end());

    std::map<std::pair<std::string, size_t>, int> domain_counts;
    for (int id : cpu_ids) {
        std::string cpu_dir = base + "/cpu" + std::to_string(id);
        std::string online = read_sysfs_string(cpu_dir + "/online");
        if (!online.empty() && online == "0") continue;

        CpuCoreInfo info;
        info.cpu_id = id;
        info.l3_shared_list = read_sysfs_string(cpu_dir + "/cache/index3/shared_cpu_list");
        info.l3_size_kb = parse_cache_size_kb(read_sysfs_string(cpu_dir + "/cache/index3/size"));
        info.max_freq_khz = parse_u64(read_sysfs_string(cpu_dir + "/cpufreq/cpuinfo_max_freq"));
        topo.all_cores.push_back(info);

        if (info.l3_size_kb > 0 && !info.l3_shared_list.empty()) {
            domain_counts[{info.l3_shared_list, info.l3_size_kb}]++;
        }
    }

    std::string primary_list;
    size_t primary_kb = 0;
    size_t best_score = 0;
    for (const auto& [key, cnt] : domain_counts) {
        size_t score = key.second * static_cast<size_t>(cnt);
        if (score > best_score) {
            best_score = score;
            primary_list = key.first;
            primary_kb = key.second;
        }
    }
    topo.primary_l3_list = primary_list;
    topo.primary_l3_kb = primary_kb;

    for (auto& c : topo.all_cores) {
        if (primary_kb == 0 || (c.l3_size_kb == primary_kb && c.l3_shared_list == primary_list)) {
            c.role = CoreRole::COMPUTE_PRIMARY;
            topo.compute_cores.push_back(c);
        } else {
            c.role = CoreRole::SOC_IO;
            topo.lpe_cores.push_back(c);
        }
    }

    std::sort(
        topo.compute_cores.begin(),
        topo.compute_cores.end(),
        [](const CpuCoreInfo& a, const CpuCoreInfo& b) {
            if (a.max_freq_khz != b.max_freq_khz) return a.max_freq_khz > b.max_freq_khz;
            return a.cpu_id < b.cpu_id;
        });

    classify_compute_tiers(topo);
    return topo;
}

int detect_p_core_tier_count(const std::vector<CpuCoreInfo>& cores) {
    const int n = static_cast<int>(cores.size());
    if (n <= 1) return n;

    // 1. Prefer empirical LUT calibration alpha spread when available
    bool all_calibrated = true;
    double max_alpha = 0.0;
    double min_alpha = 1e9;
    for (const auto& c : cores) {
        if (c.raw_lut_gops <= 0.0) {
            all_calibrated = false;
            break;
        }
        max_alpha = std::max(max_alpha, c.alpha);
        min_alpha = std::min(min_alpha, c.alpha);
    }
    if (all_calibrated && max_alpha > 0.0) {
        if (min_alpha < 0.75 * max_alpha) {
            int p_cnt = 0;
            for (const auto& c : cores) {
                if (c.alpha >= 0.70 * max_alpha) ++p_cnt;
            }
            if (p_cnt > 0 && p_cnt < n) return p_cnt;
        }
        return n;  // Homogeneous calibrated throughput -> single uniform pool
    }

    // 2. Fallback to sysfs max_freq_khz tier detection before calibration
    uint64_t max_freq = 0;
    uint64_t min_freq = UINT64_MAX;
    for (const auto& c : cores) {
        if (c.max_freq_khz > 0) {
            max_freq = std::max(max_freq, c.max_freq_khz);
            min_freq = std::min(min_freq, c.max_freq_khz);
        }
    }
    if (max_freq > 0 && min_freq < UINT64_MAX &&
        min_freq < static_cast<uint64_t>(0.92 * static_cast<double>(max_freq))) {
        int p_cnt = 0;
        const uint64_t thresh = static_cast<uint64_t>(0.95 * static_cast<double>(max_freq));
        for (const auto& c : cores) {
            if (c.max_freq_khz >= thresh) ++p_cnt;
        }
        if (p_cnt > 0 && p_cnt < n) return p_cnt;
    }

    return n;  // Homogeneous CPU fallback -> single uniform pool
}

void classify_compute_tiers(TopologyInfo& topo) {
    topo.p_cores.clear();
    topo.is_heterogeneous = false;
    if (topo.compute_cores.empty()) return;

    // Ensure fastest cores are ordered first (calibrated alpha if available, else max_freq_khz)
    bool all_calibrated = true;
    for (const auto& c : topo.compute_cores) {
        if (c.raw_lut_gops <= 0.0) {
            all_calibrated = false;
            break;
        }
    }
    if (all_calibrated) {
        double max_alpha = 0.0;
        for (const auto& c : topo.compute_cores) max_alpha = std::max(max_alpha, c.alpha);
        const double thresh = 0.70 * max_alpha;
        std::stable_partition(
            topo.compute_cores.begin(),
            topo.compute_cores.end(),
            [thresh](const CpuCoreInfo& c) { return c.alpha >= thresh; });
    }

    const int n = static_cast<int>(topo.compute_cores.size());
    const int p_cnt = detect_p_core_tier_count(topo.compute_cores);
    topo.is_heterogeneous = (p_cnt > 0 && p_cnt < n);
    topo.p_cores.assign(topo.compute_cores.begin(), topo.compute_cores.begin() + p_cnt);
}

DispatchMode parse_dispatch_mode(const std::string& s) {
    if (s == "static6p" || s == "static_p" || s == "p_only") return DispatchMode::STATIC_P;
    if (s == "static14" || s == "static_all" || s == "static") return DispatchMode::STATIC_ALL;
    return DispatchMode::DYNAMIC;
}

std::string dispatch_mode_name(DispatchMode mode) {
    if (mode == DispatchMode::STATIC_P) return "static6p";
    if (mode == DispatchMode::STATIC_ALL) return "static14";
    return "dynamic";
}

bool pin_current_thread(int cpu_id) {
    if (cpu_id < 0) return false;
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(cpu_id, &cpuset);
    return pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset) == 0;
}

void calibrate_topology_lut(TopologyInfo& topo, int ms_per_core, bool include_lpe) {
    constexpr int N = 256;
    constexpr int K = 768;
    constexpr int G = K / 3;

    std::vector<int8_t> dummy_trits(N * K);
    for (size_t i = 0; i < dummy_trits.size(); ++i) {
        dummy_trits[i] = static_cast<int8_t>((i * 131 + 7) % 3 - 1);
    }
    Packed3TritMatrix mat;
    repack_3trit_soa(dummy_trits.data(), N, K, 0.05f, mat, /*keep_ref=*/false);

    std::vector<int8_t> q_x(K);
    for (int k = 0; k < K; ++k) q_x[k] = static_cast<int8_t>((k * 17) % 255 - 127);
    std::vector<LutGroupBytes> luts(G);
    build_lut_3trit(q_x.data(), G, luts.data());

    auto measure_core = [&](int cpu_id) -> double {
        double gops = 1.0;
        std::thread t([&]() {
            pin_current_thread(cpu_id);
            std::vector<int32_t> out(N, 0);
            auto warm_end = std::chrono::steady_clock::now() + std::chrono::milliseconds(5);
            while (std::chrono::steady_clock::now() < warm_end) {
                gemv_3trit_int32_avx2(mat, luts.data(), out.data(), 0, N);
            }
            auto t0 = std::chrono::steady_clock::now();
            auto target_end = t0 + std::chrono::milliseconds(ms_per_core);
            int64_t iters = 0;
            while (std::chrono::steady_clock::now() < target_end) {
                for (int r = 0; r < 16; ++r) {
                    gemv_3trit_int32_avx2(mat, luts.data(), out.data(), 0, N);
                }
                iters += 16;
            }
            auto t1 = std::chrono::steady_clock::now();
            double secs = std::chrono::duration<double>(t1 - t0).count();
            volatile int32_t sink = out[0];
            (void)sink;
            double total_ops = static_cast<double>(iters) * static_cast<double>(N) * static_cast<double>(K);
            gops = (total_ops / std::max(secs, 1e-9)) / 1e9;
        });
        t.join();
        return gops;
    };

    double max_gops = 0.0;
    for (auto& c : topo.compute_cores) {
        c.raw_lut_gops = measure_core(c.cpu_id);
        max_gops = std::max(max_gops, c.raw_lut_gops);
    }
    if (include_lpe) {
        for (auto& c : topo.lpe_cores) {
            c.raw_lut_gops = measure_core(c.cpu_id);
            max_gops = std::max(max_gops, c.raw_lut_gops);
        }
    }

    double denom = std::max(max_gops, 1e-9);
    for (auto& c : topo.compute_cores) c.alpha = c.raw_lut_gops / denom;
    for (auto& c : topo.lpe_cores) c.alpha = include_lpe ? (c.raw_lut_gops / denom) : 0.0;

    for (auto& ac : topo.all_cores) {
        for (const auto& cc : topo.compute_cores) {
            if (ac.cpu_id == cc.cpu_id) {
                ac.raw_lut_gops = cc.raw_lut_gops;
                ac.alpha = cc.alpha;
            }
        }
        for (const auto& lc : topo.lpe_cores) {
            if (ac.cpu_id == lc.cpu_id) {
                ac.raw_lut_gops = lc.raw_lut_gops;
                ac.alpha = lc.alpha;
            }
        }
    }
    classify_compute_tiers(topo);
}

void partition_rows_weighted_fixed(
    int total_rows,
    const double* weights,
    int n_workers,
    int tile_size,
    RowRange* out_ranges) {
    if (n_workers <= 0 || total_rows <= 0) return;
    if (tile_size <= 0) tile_size = 1;
    const int total_tiles = (total_rows + tile_size - 1) / tile_size;

    double w_sum = 0.0;
    for (int i = 0; i < n_workers; ++i) w_sum += std::max(weights[i], 1e-6);

    double cum = 0.0;
    int prev_tile = 0;
    for (int i = 0; i < n_workers; ++i) {
        cum += std::max(weights[i], 1e-6) / w_sum;
        int next_tile = (i == n_workers - 1)
                            ? total_tiles
                            : static_cast<int>(std::llround(cum * total_tiles));
        next_tile = std::clamp(next_tile, prev_tile, total_tiles);
        out_ranges[i].start = std::min(prev_tile * tile_size, total_rows);
        out_ranges[i].end = std::min(next_tile * tile_size, total_rows);
        prev_tile = next_tile;
    }
}

AsymmetricThreadPool::~AsymmetricThreadPool() {
    shutdown();
}

void AsymmetricThreadPool::init(
    const std::vector<CpuCoreInfo>& active_cores,
    bool asymmetric,
    int p_core_count,
    DispatchMode dispatch_mode,
    size_t p_only_kb) {
    shutdown();
    active_cores_ = active_cores;
    asymmetric_ = asymmetric;
    dispatch_mode_ = dispatch_mode;
    p_only_bytes_ = p_only_kb * 1024ULL;
    num_threads_ = std::clamp(static_cast<int>(active_cores_.size()), 1, MAX_POOL_THREADS);

    if (p_core_count > 0 && p_core_count <= num_threads_) {
        p_threads_ = p_core_count;
    } else {
        p_threads_ = std::clamp(detect_p_core_tier_count(active_cores_), 1, num_threads_);
    }

    for (int i = 0; i < num_threads_; ++i) {
        weights_all_[i] = asymmetric_ ? std::max(active_cores_[i].alpha, 0.05) : 1.0;
        worker_slots_[i].done_gen.store(0, std::memory_order_relaxed);
    }
    for (int i = 0; i < p_threads_; ++i) {
        weights_p_[i] = asymmetric_ ? std::max(active_cores_[i].alpha, 0.05) : 1.0;
    }

    stop_.store(false, std::memory_order_relaxed);
    p_generation_.store(0, std::memory_order_relaxed);
    p_sleeping_count_.store(0, std::memory_order_relaxed);
    e_generation_.store(0, std::memory_order_relaxed);
    e_sleeping_count_.store(0, std::memory_order_relaxed);

    if (!active_cores_.empty()) {
        pin_current_thread(active_cores_[0].cpu_id);
    }

    workers_.reserve(num_threads_ - 1);
    for (int w = 1; w < num_threads_; ++w) {
        const bool is_p_tier = (w < p_threads_);
        workers_.emplace_back(&AsymmetricThreadPool::worker_loop, this, w, is_p_tier);
    }
}

void AsymmetricThreadPool::shutdown() {
    if (!workers_.empty()) {
        {
            std::scoped_lock lk(p_sleep_mtx_, e_sleep_mtx_);
            stop_.store(true, std::memory_order_seq_cst);
            p_generation_.fetch_add(1, std::memory_order_seq_cst);
            e_generation_.fetch_add(1, std::memory_order_seq_cst);
        }
        p_sleep_cv_.notify_all();
        e_sleep_cv_.notify_all();
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
        workers_.clear();
    }
}

void AsymmetricThreadPool::worker_loop(int worker_idx, bool is_p_tier) {
    if (worker_idx < static_cast<int>(active_cores_.size())) {
        pin_current_thread(active_cores_[worker_idx].cpu_id);
    }
    std::atomic<uint64_t>& gen_var = is_p_tier ? p_generation_ : e_generation_;
    std::atomic<int>& sleep_cnt = is_p_tier ? p_sleeping_count_ : e_sleeping_count_;
    std::mutex& sleep_mtx = is_p_tier ? p_sleep_mtx_ : e_sleep_mtx_;
    std::condition_variable& sleep_cv = is_p_tier ? p_sleep_cv_ : e_sleep_cv_;

    uint64_t seen_gen = 0;
    while (true) {
        uint64_t cur_gen = gen_var.load(std::memory_order_acquire);
        if (cur_gen == seen_gen) {
            // Active spin-wait (~200-400 us) keeps workers hot across an entire token decode
            constexpr int MAX_SPINS = 16000;
            int spins = 0;
            while ((cur_gen = gen_var.load(std::memory_order_acquire)) == seen_gen &&
                   spins < MAX_SPINS) {
                _mm_pause();
                ++spins;
            }
            if (cur_gen == seen_gen) {
                // Dekker seq_cst handoff into condvar wait: mathematically impossible to lose a wakeup
                std::unique_lock<std::mutex> lk(sleep_mtx);
                sleep_cnt.fetch_add(1, std::memory_order_seq_cst);
                sleep_cv.wait(lk, [&]() {
                    return gen_var.load(std::memory_order_seq_cst) != seen_gen ||
                           stop_.load(std::memory_order_seq_cst);
                });
                sleep_cnt.fetch_sub(1, std::memory_order_release);
                cur_gen = gen_var.load(std::memory_order_acquire);
            }
        }
        if (stop_.load(std::memory_order_acquire)) {
            return;
        }
        seen_gen = cur_gen;
        task_fn_(task_ctx_, worker_idx);
        // Per-worker cache-line store: zero atomic RMW cache-line contention!
        worker_slots_[worker_idx].done_gen.store(cur_gen, std::memory_order_release);
    }
}

void AsymmetricThreadPool::dispatch_raw(RawTaskFn fn, void* ctx, bool p_only) {
    task_fn_ = fn;
    task_ctx_ = ctx;

    uint64_t next_e = 0;
    const bool use_e = (!p_only) && (p_threads_ < num_threads_);
    if (use_e) {
        // Wake E-tier first (slightly higher wake latency than P-cores)
        next_e = e_generation_.fetch_add(1, std::memory_order_seq_cst) + 1;
        if (e_sleeping_count_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(e_sleep_mtx_);
            e_sleep_cv_.notify_all();
        }
    }

    uint64_t next_p = 0;
    if (p_threads_ > 1) {
        next_p = p_generation_.fetch_add(1, std::memory_order_seq_cst) + 1;
        if (p_sleeping_count_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(p_sleep_mtx_);
            p_sleep_cv_.notify_all();
        }
    }

    // Worker 0 (P-core 0) runs inline on main thread
    fn(ctx, 0);

    // Wait on P-tier workers
    for (int w = 1; w < p_threads_; ++w) {
        while (worker_slots_[w].done_gen.load(std::memory_order_acquire) != next_p) {
            _mm_pause();
        }
    }
    // Wait on E-tier workers only when full asymmetric pool was dispatched
    if (use_e) {
        for (int w = p_threads_; w < num_threads_; ++w) {
            while (worker_slots_[w].done_gen.load(std::memory_order_acquire) != next_e) {
                _mm_pause();
            }
        }
    }
}

}  // namespace tritline
