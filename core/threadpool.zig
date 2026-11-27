const std = @import("std");
const memory = @import("memory.zig");

// Darwin QoS definitions
const QOS_CLASS_USER_INTERACTIVE: c_uint = 0x21; // Routes thread to Firestorm (Performance) cores
const QOS_CLASS_UTILITY: c_uint = 0x11;          // Routes thread to Icestorm (Efficiency) cores

extern "c" fn pthread_self() ?*anyopaque;
extern "c" fn pthread_set_qos_class_self_np(qos: c_uint, relative_priority: c_int) c_int;

const pthread_mutex_t = extern struct {
    __sig: c_long = 0,
    __opaque: [56]u8 = [_]u8{0} ** 56,
};

const pthread_cond_t = extern struct {
    __sig: c_long = 0,
    __opaque: [40]u8 = [_]u8{0} ** 40,
};

extern "c" fn pthread_mutex_init(mutex: *pthread_mutex_t, attr: ?*anyopaque) c_int;
extern "c" fn pthread_mutex_destroy(mutex: *pthread_mutex_t) c_int;
extern "c" fn pthread_mutex_lock(mutex: *pthread_mutex_t) c_int;
extern "c" fn pthread_mutex_unlock(mutex: *pthread_mutex_t) c_int;

extern "c" fn pthread_cond_init(cond: *pthread_cond_t, attr: ?*anyopaque) c_int;
extern "c" fn pthread_cond_destroy(cond: *pthread_cond_t) c_int;
extern "c" fn pthread_cond_wait(cond: *pthread_cond_t, mutex: *pthread_mutex_t) c_int;
extern "c" fn pthread_cond_broadcast(cond: *pthread_cond_t) c_int;

const builtin = @import("builtin");

// Pure ARM64 Assembly Microkernels with cross-architecture fallbacks
pub const vectorium_gemm_tiled_8x8_f32_neon = if (builtin.cpu.arch == .aarch64)
    struct {
        extern "c" fn vectorium_gemm_tiled_8x8_f32_neon(a: [*]const f32, b: [*]const f32, c: [*]f32, m: u64, n: u64, k: u64, lda: u64, ldb: u64, ldc: u64, alpha: f32, beta: f32) c_int;
    }.vectorium_gemm_tiled_8x8_f32_neon
else
    struct {
        fn f(a: [*]const f32, b: [*]const f32, c: [*]f32, m: u64, n: u64, k: u64, lda: u64, ldb: u64, ldc: u64, alpha: f32, beta: f32) c_int {
            _ = lda; _ = ldb; _ = ldc;
            for (0..@intCast(m)) |r| {
                for (0..@intCast(n)) |col| {
                    var sum: f32 = 0.0;
                    for (0..@intCast(k)) |p| sum += a[r * @as(usize, @intCast(k)) + p] * b[p * @as(usize, @intCast(n)) + col];
                    c[r * @as(usize, @intCast(n)) + col] = alpha * sum + beta * c[r * @as(usize, @intCast(n)) + col];
                }
            }
            return 0;
        }
    }.f;

pub const vectorium_gemm_fused_epilogue_f32_neon = if (builtin.cpu.arch == .aarch64)
    struct {
        extern "c" fn vectorium_gemm_fused_epilogue_f32_neon(a: [*]const f32, b: [*]const f32, c: [*]f32, m: u64, n: u64, k: u64, lda: u64, ldb: u64, ldc: u64, bias: [*]const f32, epilogue_mode: u64, alpha: f32, beta: f32) c_int;
    }.vectorium_gemm_fused_epilogue_f32_neon
else
    struct {
        fn f(a: [*]const f32, b: [*]const f32, c: [*]f32, m: u64, n: u64, k: u64, lda: u64, ldb: u64, ldc: u64, bias: [*]const f32, epilogue_mode: u64, alpha: f32, beta: f32) c_int {
            _ = lda; _ = ldb; _ = ldc;
            for (0..@intCast(m)) |r| {
                for (0..@intCast(n)) |col| {
                    var sum: f32 = 0.0;
                    for (0..@intCast(k)) |p| sum += a[r * @as(usize, @intCast(k)) + p] * b[p * @as(usize, @intCast(n)) + col];
                    var acc = alpha * sum + beta * c[r * @as(usize, @intCast(n)) + col];
                    if (bias != undefined and bias != @as([*]const f32, @ptrFromInt(0))) acc += bias[col];
                    if (epilogue_mode == 2) acc = @max(0.0, acc); // ReLU
                    c[r * @as(usize, @intCast(n)) + col] = acc;
                }
            }
            return 0;
        }
    }.f;

/// Architecture-neutral low-latency synchronization and timing
pub inline fn cpuRelax() void {
    if (builtin.cpu.arch == .aarch64 or builtin.cpu.arch == .arm or builtin.cpu.arch == .thumb) {
        asm volatile ("yield");
    } else if (builtin.cpu.arch == .x86_64) {
        asm volatile ("pause");
    }
}

pub inline fn dataMemoryBarrier() void {
    if (builtin.cpu.arch == .aarch64) {
        asm volatile ("dmb ish");
    } else if (builtin.cpu.arch == .arm or builtin.cpu.arch == .thumb) {
        asm volatile ("dmb");
    } else if (builtin.cpu.arch == .x86_64) {
        asm volatile ("mfence");
    }
}

pub inline fn readVirtualTimer() u64 {
    if (builtin.cpu.arch == .aarch64) {
        return asm volatile ("mrs %[val], cntvct_el0" : [val] "=r" (-> u64));
    } else if (builtin.cpu.arch == .x86_64) {
        return asm volatile ("rdtsc" : [val] "=A" (-> u64));
    } else if (builtin.os.tag == .freestanding) {
        if (builtin.cpu.arch == .thumb or builtin.cpu.arch == .arm) {
            const dwt_cyccnt: *const volatile u32 = @ptrFromInt(0xE0001004);
            return @as(u64, dwt_cyccnt.*);
        }
        return 0;
    } else {
        const Timespec = extern struct {
            tv_sec: isize,
            tv_nsec: isize,
        };
        const CLOCK_MONOTONIC: c_int = 1;
        const S = struct {
            extern "c" fn clock_gettime(clk_id: c_int, tp: *Timespec) c_int;
        };
        var ts: Timespec = undefined;
        if (S.clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
            return @as(u64, @intCast(ts.tv_sec)) * 1_000_000_000 + @as(u64, @intCast(ts.tv_nsec));
        }
        return 0;
    }
}

pub const ExecutionProfile = enum {
    SingleCore,             // 1 Firestorm P-Core (Worker 0)
    PerformanceCluster,     // 4 Firestorm P-Cores (Workers 0..3) - Primary / Default
    AllCoresHeterogeneous,  // 8 Cores (4P + 4E) - Selectable High-Core Option
};

pub const EpilogueMode = enum(u64) {
    None = 0,
    Bias = 1,
    BiasRelu = 2,
    BiasGelu = 3,
};

pub const TaskKind = enum {
    None,
    GemmStandard,
    GemmFused,
    Shutdown,
};

pub const GemmPayload = struct {
    a: [*]const f32,
    b: [*]const f32,
    c: [*]f32,
    m: usize,
    n: usize,
    k: usize,
    lda: usize,
    ldb: usize,
    ldc: usize,
    bias: [*]const f32,
    epilogue_mode: EpilogueMode,
    alpha: f32,
    beta: f32,
    p_chunk_rows: usize,
    e_chunk_rows: usize,
};

/// Worker slot aligned to 128 bytes to match Apple Silicon L2 cache line size
/// Eliminates false sharing between Firestorm and Icestorm L2 cache controllers.
pub const align_cache_line: usize = 128;

pub const WorkerSlot = struct {
    worker_id: u32,
    is_p_core: bool,
    rows_processed: usize,
    chunks_processed: usize,
    epoch: std.atomic.Value(u32),
    done_epoch: std.atomic.Value(u32),
    is_sleeping: std.atomic.Value(bool),
    _pad: [align_cache_line - 48]u8 = [_]u8{0} ** (align_cache_line - 48),
};

pub const ThreadPoolConfig = struct {
    num_p_cores: u32 = 4,
    num_e_cores: u32 = 4,
};

pub const ThreadPool = struct {
    allocator: std.mem.Allocator,
    num_p_cores: u32,
    num_e_cores: u32,
    total_workers: u32,

    // Worker slots aligned to 128-byte cache lines
    workers: []align(align_cache_line) WorkerSlot,
    threads: []std.Thread,

    // Idle parking synchronization
    mutex: pthread_mutex_t,
    cond: pthread_cond_t,

    // Task control
    task_kind: std.atomic.Value(u32),
    current_epoch: std.atomic.Value(u32),
    next_row: std.atomic.Value(usize),
    active_worker_count: std.atomic.Value(u32),

    // Shared payload
    payload: GemmPayload,

    pub fn init(allocator: std.mem.Allocator, config: ThreadPoolConfig) !*ThreadPool {
        const total = config.num_p_cores + config.num_e_cores;
        const pool = try allocator.create(ThreadPool);

        pool.allocator = allocator;
        pool.num_p_cores = config.num_p_cores;
        pool.num_e_cores = config.num_e_cores;
        pool.total_workers = total;

        pool.workers = try allocator.alignedAlloc(WorkerSlot, std.mem.Alignment.fromByteUnits(align_cache_line), total);
        pool.threads = try allocator.alloc(std.Thread, total - 1); // Worker 0 is the calling thread

        pool.mutex = .{};
        pool.cond = .{};
        _ = pthread_mutex_init(&pool.mutex, null);
        _ = pthread_cond_init(&pool.cond, null);

        pool.task_kind = std.atomic.Value(u32).init(@intFromEnum(TaskKind.None));
        pool.current_epoch = std.atomic.Value(u32).init(0);
        pool.next_row = std.atomic.Value(usize).init(0);
        pool.active_worker_count = std.atomic.Value(u32).init(total);

        pool.payload = undefined;

        // Initialize slots
        for (0..total) |i| {
            const is_p = i < config.num_p_cores;
            pool.workers[i] = WorkerSlot{
                .worker_id = @intCast(i),
                .is_p_core = is_p,
                .rows_processed = 0,
                .chunks_processed = 0,
                .epoch = std.atomic.Value(u32).init(0),
                .done_epoch = std.atomic.Value(u32).init(0),
                .is_sleeping = std.atomic.Value(bool).init(false),
                ._pad = [_]u8{0} ** (align_cache_line - 48),
            };
        }

        // Pin the calling thread (Worker 0) to Firestorm P-core QoS
        _ = pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);

        // Spawn background worker threads (Workers 1..total - 1)
        for (1..total) |i| {
            pool.threads[i - 1] = try std.Thread.spawn(.{}, workerThreadFn, .{ pool, @as(u32, @intCast(i)) });
        }

        return pool;
    }

    pub fn deinit(pool: *ThreadPool) void {
        // Broadcast shutdown
        _ = pthread_mutex_lock(&pool.mutex);
        _ = pool.current_epoch.fetchAdd(1, .release);
        pool.task_kind.store(@intFromEnum(TaskKind.Shutdown), .release);
        _ = pthread_cond_broadcast(&pool.cond);
        _ = pthread_mutex_unlock(&pool.mutex);

        for (pool.threads) |thread| {
            thread.join();
        }

        _ = pthread_cond_destroy(&pool.cond);
        _ = pthread_mutex_destroy(&pool.mutex);

        pool.allocator.free(pool.threads);
        pool.allocator.free(pool.workers);
        pool.allocator.destroy(pool);
    }

    fn workerThreadFn(pool: *ThreadPool, worker_id: u32) void {
        // Pin Darwin thread QoS according to core cluster
        const is_p = worker_id < pool.num_p_cores;
        const qos = if (is_p) QOS_CLASS_USER_INTERACTIVE else QOS_CLASS_UTILITY;
        _ = pthread_set_qos_class_self_np(qos, 0);

        var last_seen_epoch: u32 = 0;
        const max_spin_cycles: u32 = 50_000;

        while (true) {
            var current_ep = pool.current_epoch.load(.acquire);

            // 1. Hot path: bounded user-space spin wait using ARM64 yield
            var spin_count: u32 = 0;
            while (current_ep == last_seen_epoch and spin_count < max_spin_cycles) : (spin_count += 1) {
                cpuRelax();
                current_ep = pool.current_epoch.load(.acquire);
            }

            // 2. Cold path: if no work arrived after bounded spin, park cleanly to save power & avoid OS preemption
            if (current_ep == last_seen_epoch) {
                pool.workers[worker_id].is_sleeping.store(true, .release);
                _ = pthread_mutex_lock(&pool.mutex);
                while (pool.current_epoch.load(.acquire) == last_seen_epoch) {
                    _ = pthread_cond_wait(&pool.cond, &pool.mutex);
                }
                current_ep = pool.current_epoch.load(.acquire);
                _ = pthread_mutex_unlock(&pool.mutex);
                pool.workers[worker_id].is_sleeping.store(false, .release);
            }

            last_seen_epoch = current_ep;

            const kind_val = pool.task_kind.load(.acquire);
            const kind: TaskKind = @enumFromInt(kind_val);

            if (kind == .Shutdown) {
                break;
            }

            // Only participate if this worker is within active_worker_count
            const active_limit = pool.active_worker_count.load(.acquire);
            if (worker_id < active_limit and (kind == .GemmStandard or kind == .GemmFused)) {
                pool.executeAssignedChunks(worker_id, is_p, kind);
            }

            // Signal task completion for this worker
            pool.workers[worker_id].done_epoch.store(current_ep, .release);
        }
    }

    fn executeAssignedChunks(pool: *ThreadPool, worker_id: u32, is_p: bool, kind: TaskKind) void {
        const payload = pool.payload;
        const m = payload.m;
        const n = payload.n;
        const k = payload.k;
        const lda = payload.lda;
        const ldb = payload.ldb;
        const ldc = payload.ldc;
        const alpha = payload.alpha;
        const beta = payload.beta;

        // Asymmetric Guided Chunking:
        // P-cores take 16 or 32 rows; E-cores strictly take 8 rows.
        // This guarantees an E-core never holds a large slice at the end of execution,
        // completely eliminating the straggler problem!
        const chunk_rows = if (is_p) payload.p_chunk_rows else payload.e_chunk_rows;

        while (true) {
            // Lock-free chunk claim using ARMv8.1-A ldadd atomic instruction
            const row_start = pool.next_row.fetchAdd(chunk_rows, .monotonic);
            if (row_start >= m) {
                break;
            }

            const row_end = @min(row_start + chunk_rows, m);
            const actual_m = row_end - row_start;

            const a_sub = payload.a + row_start * lda;
            const c_sub = payload.c + row_start * ldc;

            switch (kind) {
                .GemmStandard => {
                    _ = vectorium_gemm_tiled_8x8_f32_neon(
                        a_sub,
                        payload.b,
                        c_sub,
                        actual_m,
                        n,
                        k,
                        lda,
                        ldb,
                        ldc,
                        alpha,
                        beta,
                    );
                },
                .GemmFused => {
                    _ = vectorium_gemm_fused_epilogue_f32_neon(
                        a_sub,
                        payload.b,
                        c_sub,
                        actual_m,
                        n,
                        k,
                        lda,
                        ldb,
                        ldc,
                        payload.bias,
                        @intFromEnum(payload.epilogue_mode),
                        alpha,
                        beta,
                    );
                },
                else => {},
            }

            pool.workers[worker_id].chunks_processed += 1;
            pool.workers[worker_id].rows_processed += actual_m;
        }
    }

    /// Dispatch standard GEMM across a configurable number of active workers
    /// (e.g. 1 = single core, 4 = P-cores only, 8 = full 4P + 4E heterogeneous)
    pub fn dispatchGemm(
        pool: *ThreadPool,
        num_active_workers: u32,
        a: [*]const f32,
        b: [*]const f32,
        c: [*]f32,
        m: usize,
        n: usize,
        k: usize,
        lda: usize,
        ldb: usize,
        ldc: usize,
        alpha: f32,
        beta: f32,
    ) void {
        pool.dispatchInternal(
            num_active_workers,
            .GemmStandard,
            a,
            b,
            c,
            m,
            n,
            k,
            lda,
            ldb,
            ldc,
            c, // dummy bias pointer
            .None,
            alpha,
            beta,
        );
    }

    /// Dispatch standard GEMM using ExecutionProfile:
    /// .PerformanceCluster (4 P-cores default) or .AllCoresHeterogeneous (8 cores)
    pub fn dispatchGemmProfile(
        pool: *ThreadPool,
        profile: ExecutionProfile,
        a: [*]const f32,
        b: [*]const f32,
        c: [*]f32,
        m: usize,
        n: usize,
        k: usize,
        lda: usize,
        ldb: usize,
        ldc: usize,
        alpha: f32,
        beta: f32,
    ) void {
        const workers: u32 = switch (profile) {
            .SingleCore => 1,
            .PerformanceCluster => pool.num_p_cores,
            .AllCoresHeterogeneous => pool.total_workers,
        };
        pool.dispatchGemm(workers, a, b, c, m, n, k, lda, ldb, ldc, alpha, beta);
    }

    /// Dispatch epilogue-fused GEMM using ExecutionProfile
    pub fn dispatchGemmFusedProfile(
        pool: *ThreadPool,
        profile: ExecutionProfile,
        a: [*]const f32,
        b: [*]const f32,
        c: [*]f32,
        m: usize,
        n: usize,
        k: usize,
        lda: usize,
        ldb: usize,
        ldc: usize,
        bias: [*]const f32,
        mode: EpilogueMode,
        alpha: f32,
        beta: f32,
    ) void {
        const workers: u32 = switch (profile) {
            .SingleCore => 1,
            .PerformanceCluster => pool.num_p_cores,
            .AllCoresHeterogeneous => pool.total_workers,
        };
        pool.dispatchGemmFused(workers, a, b, c, m, n, k, lda, ldb, ldc, bias, mode, alpha, beta);
    }

    /// Dispatch epilogue-fused GEMM (+Bias, +ReLU, +GELU)
    pub fn dispatchGemmFused(
        pool: *ThreadPool,
        num_active_workers: u32,
        a: [*]const f32,
        b: [*]const f32,
        c: [*]f32,
        m: usize,
        n: usize,
        k: usize,
        lda: usize,
        ldb: usize,
        ldc: usize,
        bias: [*]const f32,
        mode: EpilogueMode,
        alpha: f32,
        beta: f32,
    ) void {
        pool.dispatchInternal(
            num_active_workers,
            .GemmFused,
            a,
            b,
            c,
            m,
            n,
            k,
            lda,
            ldb,
            ldc,
            bias,
            mode,
            alpha,
            beta,
        );
    }

    fn dispatchInternal(
        pool: *ThreadPool,
        num_active_workers: u32,
        kind: TaskKind,
        a: [*]const f32,
        b: [*]const f32,
        c: [*]f32,
        m: usize,
        n: usize,
        k: usize,
        lda: usize,
        ldb: usize,
        ldc: usize,
        bias: [*]const f32,
        mode: EpilogueMode,
        alpha: f32,
        beta: f32,
    ) void {
        const workers_to_use = @min(num_active_workers, pool.total_workers);

        // Asymmetric Chunk Sizing:
        // P-cores take 16 or 32 rows; E-cores strictly take 8 rows.
        const p_chunk: usize = if (m >= 512) 32 else 16;
        const e_chunk: usize = 8;

        // Reset work distributor
        pool.payload = GemmPayload{
            .a = a,
            .b = b,
            .c = c,
            .m = m,
            .n = n,
            .k = k,
            .lda = lda,
            .ldb = ldb,
            .ldc = ldc,
            .bias = bias,
            .epilogue_mode = mode,
            .alpha = alpha,
            .beta = beta,
            .p_chunk_rows = p_chunk,
            .e_chunk_rows = e_chunk,
        };

        pool.next_row.store(0, .monotonic);
        pool.active_worker_count.store(workers_to_use, .release);

        // Fast path: if single core requested, Worker 0 does all rows directly
        if (workers_to_use == 1) {
            pool.executeAssignedChunks(0, true, kind);
            return;
        }

        // Check if any active worker is sleeping; if so, wake via condition broadcast
        var has_sleeping = false;
        for (1..workers_to_use) |w_id| {
            if (pool.workers[w_id].is_sleeping.load(.acquire)) {
                has_sleeping = true;
                break;
            }
        }

        pool.task_kind.store(@intFromEnum(kind), .release);
        const new_epoch = pool.current_epoch.fetchAdd(1, .release) + 1;

        if (has_sleeping) {
            _ = pthread_mutex_lock(&pool.mutex);
            _ = pthread_cond_broadcast(&pool.cond);
            _ = pthread_mutex_unlock(&pool.mutex);
        }

        // Worker 0 (calling thread, P-core) cooperatively executes chunks alongside workers
        pool.executeAssignedChunks(0, true, kind);
        pool.workers[0].done_epoch.store(new_epoch, .release);

        // Spin-wait barrier for background workers to reach new_epoch
        for (1..workers_to_use) |w_id| {
            while (pool.workers[w_id].done_epoch.load(.acquire) < new_epoch) {
                cpuRelax();
            }
        }
    }

    /// Reset chunk tracking statistics
    pub fn resetStats(pool: *ThreadPool) void {
        for (0..pool.total_workers) |i| {
            pool.workers[i].chunks_processed = 0;
            pool.workers[i].rows_processed = 0;
        }
    }

    pub const DistributionStats = struct {
        p_core_rows: usize,
        e_core_rows: usize,
        total_rows: usize,
        p_ratio: f64,
        e_ratio: f64,
        p_to_e_throughput_ratio: f64,
    };

    pub fn getDistributionStats(pool: *ThreadPool) DistributionStats {
        var p_sum: usize = 0;
        var e_sum: usize = 0;
        for (0..pool.total_workers) |i| {
            if (pool.workers[i].is_p_core) {
                p_sum += pool.workers[i].rows_processed;
            } else {
                e_sum += pool.workers[i].rows_processed;
            }
        }
        const total = p_sum + e_sum;
        const p_ratio = if (total > 0) @as(f64, @floatFromInt(p_sum)) / @as(f64, @floatFromInt(total)) else 0.0;
        const e_ratio = if (total > 0) @as(f64, @floatFromInt(e_sum)) / @as(f64, @floatFromInt(total)) else 0.0;
        
        // Per-core throughput ratio: (p_sum / num_p) / (e_sum / num_e)
        const p_per_core = if (pool.num_p_cores > 0) @as(f64, @floatFromInt(p_sum)) / @as(f64, @floatFromInt(pool.num_p_cores)) else 0.0;
        const e_per_core = if (pool.num_e_cores > 0 and e_sum > 0) @as(f64, @floatFromInt(e_sum)) / @as(f64, @floatFromInt(pool.num_e_cores)) else 1.0;
        const p_to_e = if (e_per_core > 0.0) p_per_core / e_per_core else 0.0;

        return DistributionStats{
            .p_core_rows = p_sum,
            .e_core_rows = e_sum,
            .total_rows = total,
            .p_ratio = p_ratio,
            .e_ratio = e_ratio,
            .p_to_e_throughput_ratio = p_to_e,
        };
    }
};

/// Compensated Kahan-Babuška summation.
/// Eliminates lower-bit truncation errors across non-associative floating-point accumulations.
pub fn deterministicKahanSum(slice: []const f32) f32 {
    var sum: f32 = 0.0;
    var c: f32 = 0.0;
    for (slice) |val| {
        const y = val - c;
        const t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    return sum;
}

/// Static locked reduction tree.
/// Enforces bitwise identical summation order across multi-threaded partial sums.
pub fn reduceTreeDeterministic(comptime NumThreads: usize, partial_sums: *const [NumThreads]f32) f32 {
    var acc: [NumThreads]f32 = partial_sums.*;
    comptime var step: usize = 1;
    inline while (step < NumThreads) : (step *= 2) {
        inline for (0..NumThreads) |i| {
            if (i % (2 * step) == 0 and i + step < NumThreads) {
                acc[i] += acc[i + step];
            }
        }
    }
    return acc[0];
}

test "core.threadpool: NEON 8x8 tiled GEMM and fused epilogue numerical correctness" {
    var arena = try memory.Arena.init(4 * 1024 * 1024);
    defer arena.deinit();

    const n: usize = 64;
    const a = try arena.allocateSlice(f32, n * n);
    const b = try arena.allocateSlice(f32, n * n);
    const c = try arena.allocateSlice(f32, n * n);
    const bias = try arena.allocateSlice(f32, n);
    const c_ref = try arena.allocateSlice(f32, n * n);

    for (0..n) |i| bias[i] = 0.5;
    for (0..n * n) |i| {
        const fi: f32 = @floatFromInt(i);
        a[i] = @sin(fi * 0.05);
        b[i] = @cos(fi * 0.05);
    }

    // 1. NEON 8x8 Tiled GEMM
    _ = vectorium_gemm_tiled_8x8_f32_neon(a.ptr, b.ptr, c.ptr, n, n, n, n, n, n, 1.0, 0.0);

    // Scalar reference computation
    for (0..n) |r| {
        for (0..n) |col| {
            var sum: f32 = 0.0;
            for (0..n) |k| sum += a[r * n + k] * b[k * n + col];
            c_ref[r * n + col] = sum;
        }
    }

    var max_drift: f32 = 0.0;
    for (0..n * n) |i| {
        const drift = @abs(c[i] - c_ref[i]);
        if (drift > max_drift) max_drift = drift;
    }
    try std.testing.expect(max_drift < 1e-4);

    // 2. Fused Epilogue (Bias + ReLU)
    _ = vectorium_gemm_fused_epilogue_f32_neon(a.ptr, b.ptr, c.ptr, n, n, n, n, n, n, bias.ptr, @intFromEnum(EpilogueMode.BiasRelu), 1.0, 0.0);
    for (0..n) |r| {
        for (0..n) |col| {
            const ref_val = @max(0.0, c_ref[r * n + col] + bias[col]);
            const drift = @abs(c[r * n + col] - ref_val);
            try std.testing.expect(drift < 1e-4);
        }
    }

    // 3. Compensated Kahan Summation and Locked Tree Invariance
    var kahan_test: [8]f32 = [_]f32{ 1.0, 2.0, 3.0, 4.0, 0.5, 0.25, 0.125, 0.0625 };
    const kahan_sum = deterministicKahanSum(&kahan_test);
    try std.testing.expectEqual(@as(f32, 10.9375), kahan_sum);

    const thread_partials: [4]f32 = [_]f32{ 10.5, 20.25, 30.125, 40.0625 };
    const reduced = reduceTreeDeterministic(4, &thread_partials);
    try std.testing.expectEqual(@as(f32, 100.9375), reduced);
}
