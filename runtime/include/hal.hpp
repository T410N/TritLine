#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace tritline {

constexpr int MAX_POOL_THREADS = 64;

enum class CoreRole : uint32_t {
    COMPUTE_PRIMARY = 0,  // Shares primary L3 cache (6P + 8E on 255H)
    SOC_IO = 1,           // No L3 or outside primary L3 (2 LP-E on 255H)
};

struct CpuCoreInfo {
    int cpu_id = -1;
    CoreRole role = CoreRole::SOC_IO;
    std::string l3_shared_list;
    size_t l3_size_kb = 0;
    uint64_t max_freq_khz = 0;
    double raw_lut_gops = 0.0;  // Measured 3-Trit LUT throughput (G-trit-ops/s)
    double alpha = 1.0;         // Relative throughput weight normalized to fastest core
};

struct TopologyInfo {
    std::vector<CpuCoreInfo> all_cores;
    std::vector<CpuCoreInfo> compute_cores;  // Primary L3 domain, P-cores first then E-cores
    std::vector<CpuCoreInfo> p_cores;        // Fast P-core tier (equals compute_cores on homogeneous CPUs)
    std::vector<CpuCoreInfo> lpe_cores;      // Excluded LP-E cores
    size_t primary_l3_kb = 0;
    std::string primary_l3_list;
    bool is_heterogeneous = false;           // True when compute_cores has distinct P-core & E-core tiers
};

enum class DispatchMode : uint32_t {
    STATIC_P = 0,    // static6p: P-core pool only (6P on 255H; single uniform pool on homogeneous CPU)
    STATIC_ALL = 1,  // static14: full asymmetric compute pool (6P+8E on 255H)
    DYNAMIC = 2,     // dynamic: L3/small ops -> P-core pool, large DRAM streaming -> full asymmetric pool
};

enum class WorkHint : uint32_t {
    AUTO = 0,        // Dispatch via work_bytes <= p_only_threshold_bytes
    L3_SMALL = 1,    // L3-resident / small ops (Tier 0 Spine, Hot lm_head, Router) -> P-core pool in DYNAMIC
    DRAM_STREAM = 2, // DRAM streaming ops (Tier 1 Sparse FFN, large Mixers, Cold lm_head) -> threshold/full
};

struct RowRange {
    int start = 0;
    int end = 0;
};

TopologyInfo probe_linux_topology();
bool pin_current_thread(int cpu_id);
void calibrate_topology_lut(TopologyInfo& topo, int ms_per_core = 30, bool include_lpe = false);
void classify_compute_tiers(TopologyInfo& topo);
int detect_p_core_tier_count(const std::vector<CpuCoreInfo>& cores);
DispatchMode parse_dispatch_mode(const std::string& s);
std::string dispatch_mode_name(DispatchMode mode);

// Zero-allocation weighted partitioning into caller-provided fixed array
void partition_rows_weighted_fixed(
    int total_rows,
    const double* weights,
    int n_workers,
    int tile_size,
    RowRange* out_ranges);

// Zero-allocation, deadlock-free (Dekker seq_cst + per-worker cache-line flags) pinned dual-tier thread pool.
// Owns one pinned thread per physical core (0..p_threads-1 = P-cores, p_threads..num_threads-1 = E-cores)
// so switching between P-only (6P) and Full (6P+8E = 14T) has zero thread oversubscription and zero E-core barrier cost.
class AsymmetricThreadPool {
public:
    AsymmetricThreadPool() = default;
    ~AsymmetricThreadPool();
    AsymmetricThreadPool(const AsymmetricThreadPool&) = delete;
    AsymmetricThreadPool& operator=(const AsymmetricThreadPool&) = delete;

    void init(
        const std::vector<CpuCoreInfo>& active_cores,
        bool asymmetric = true,
        int p_core_count = 0,
        DispatchMode dispatch_mode = DispatchMode::STATIC_ALL,
        size_t p_only_kb = 256);
    void shutdown();

    void set_dispatch_mode(DispatchMode mode) { dispatch_mode_ = mode; }
    void set_p_only_kb(size_t kb) { p_only_bytes_ = kb * 1024ULL; }

    int num_threads() const { return num_threads_; }
    int p_threads() const { return p_threads_; }
    bool is_asymmetric() const { return asymmetric_; }
    bool is_heterogeneous() const { return p_threads_ > 0 && p_threads_ < num_threads_; }
    DispatchMode dispatch_mode() const { return dispatch_mode_; }
    size_t p_only_kb() const { return p_only_bytes_ / 1024ULL; }
    const std::vector<CpuCoreInfo>& active_cores() const { return active_cores_; }

    // Decide whether a given dispatch uses the P-only tier or full asymmetric tier
    bool should_use_p_only(size_t work_bytes, WorkHint hint) const {
        if (!is_heterogeneous()) return false;
        if (dispatch_mode_ == DispatchMode::STATIC_P) return true;
        if (dispatch_mode_ == DispatchMode::STATIC_ALL) return false;
        // DYNAMIC mode:
        if (hint == WorkHint::L3_SMALL) return true;
        return work_bytes <= p_only_bytes_;
    }

    // Work-size & tier-aware parallel row dispatch over [0, total_rows) aligned to tile_size
    template <typename Fn>
    void parallel_rows_work(int total_rows, int tile_size, size_t work_bytes, WorkHint hint, Fn&& fn) {
        if (total_rows <= 0) return;
        const bool use_p_only = should_use_p_only(work_bytes, hint);
        const int active_n = use_p_only ? p_threads_ : num_threads_;
        if (active_n <= 1) {
            fn(0, 0, total_rows);
            return;
        }
        const double* w_arr = use_p_only ? weights_p_ : weights_all_;
        RowRange ranges[MAX_POOL_THREADS];
        partition_rows_weighted_fixed(total_rows, w_arr, active_n, tile_size, ranges);

        struct Ctx {
            Fn* fn_ptr;
            const RowRange* ranges_ptr;
        } ctx{&fn, ranges};

        auto trampoline = [](void* raw, int w) {
            auto* c = static_cast<Ctx*>(raw);
            const RowRange r = c->ranges_ptr[w];
            if (r.start < r.end) {
                (*c->fn_ptr)(w, r.start, r.end);
            }
        };
        dispatch_raw(trampoline, &ctx, use_p_only);
    }

    // Backward-compatible wrapper (dispatches across full pool in STATIC_ALL/DYNAMIC, or P-only in STATIC_P)
    template <typename Fn>
    void parallel_rows(int total_rows, int tile_size, Fn&& fn) {
        parallel_rows_work(total_rows, tile_size, ~static_cast<size_t>(0), WorkHint::AUTO, std::forward<Fn>(fn));
    }

private:
    using RawTaskFn = void (*)(void*, int);

    struct alignas(64) WorkerSlot {
        std::atomic<uint64_t> done_gen{0};
    };

    void dispatch_raw(RawTaskFn fn, void* ctx, bool p_only);
    void worker_loop(int worker_idx, bool is_p_tier);

    int num_threads_ = 1;
    int p_threads_ = 1;
    bool asymmetric_ = true;
    DispatchMode dispatch_mode_ = DispatchMode::STATIC_ALL;
    size_t p_only_bytes_ = 256ULL * 1024ULL;
    std::vector<CpuCoreInfo> active_cores_;
    double weights_all_[MAX_POOL_THREADS]{};
    double weights_p_[MAX_POOL_THREADS]{};
    std::vector<std::thread> workers_;

    // Separate generation & sleep channels for P-tier and E-tier workers (zero cross-tier wakeups!)
    alignas(64) std::atomic<uint64_t> p_generation_{0};
    alignas(64) std::atomic<int> p_sleeping_count_{0};
    alignas(64) std::atomic<uint64_t> e_generation_{0};
    alignas(64) std::atomic<int> e_sleeping_count_{0};
    alignas(64) std::atomic<bool> stop_{false};
    alignas(64) RawTaskFn task_fn_ = nullptr;
    void* task_ctx_ = nullptr;
    WorkerSlot worker_slots_[MAX_POOL_THREADS];

    std::mutex p_sleep_mtx_;
    std::condition_variable p_sleep_cv_;
    std::mutex e_sleep_mtx_;
    std::condition_variable e_sleep_cv_;
};

}  // namespace tritline
