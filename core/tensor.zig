const std = @import("std");
const memory = @import("memory.zig");

pub fn Tensor(comptime Dims: usize) type {
    return struct {
        const Self = @This();

        data: []f32,
        shape: [Dims]usize,
        strides: [Dims]usize,

        pub fn init(arena: *memory.Arena, shape: [Dims]usize) !Self {
            var total_elements: usize = 1;
            for (shape) |d| total_elements *= d;

            const slice = try arena.allocateSlice(f32, total_elements);

            var strides: [Dims]usize = undefined;
            var current_stride: usize = 1;
            var i: usize = Dims;
            while (i > 0) {
                i -= 1;
                strides[i] = current_stride;
                current_stride *= shape[i];
            }

            return Self{
                .data = slice,
                .shape = shape,
                .strides = strides,
            };
        }

        pub fn get(self: Self, indices: [Dims]usize) f32 {
            var offset: usize = 0;
            for (0..Dims) |i| {
                offset += indices[i] * self.strides[i];
            }
            return self.data[offset];
        }

        pub fn set(self: *Self, indices: [Dims]usize, value: f32) void {
            var offset: usize = 0;
            for (0..Dims) |i| {
                offset += indices[i] * self.strides[i];
            }
            self.data[offset] = value;
        }

        pub fn fill(self: *Self, value: f32) void {
            @memset(self.data, value);
        }
    };
}

pub fn DynamicTensor(comptime MaxDims: usize) type {
    return struct {
        const Self = @This();

        data: []f32,
        max_shape: [MaxDims]usize,
        active_shape: [MaxDims]usize,
        strides: [MaxDims]usize,
        active_dims: usize,
        total_capacity: usize,

        pub fn init(arena: *memory.Arena, max_shape: [MaxDims]usize) !Self {
            var total_elements: usize = 1;
            for (max_shape) |d| total_elements *= d;

            const slice = try arena.allocateSlice(f32, total_elements);

            var strides: [MaxDims]usize = undefined;
            var current_stride: usize = 1;
            var i: usize = MaxDims;
            while (i > 0) {
                i -= 1;
                strides[i] = current_stride;
                current_stride *= max_shape[i];
            }

            return Self{
                .data = slice,
                .max_shape = max_shape,
                .active_shape = max_shape,
                .strides = strides,
                .active_dims = MaxDims,
                .total_capacity = total_elements,
            };
        }

        pub fn reshape(self: *Self, new_shape: []const usize) !void {
            std.debug.assert(new_shape.len <= MaxDims);
            var req_elements: usize = 1;
            for (new_shape) |d| req_elements *= d;
            if (req_elements > self.total_capacity) {
                return error.ShapeExceedsCapacity;
            }

            self.active_dims = new_shape.len;
            var current_stride: usize = 1;
            var i: usize = new_shape.len;
            while (i > 0) {
                i -= 1;
                self.active_shape[i] = new_shape[i];
                self.strides[i] = current_stride;
                current_stride *= new_shape[i];
            }
        }

        pub fn get(self: Self, indices: []const usize) f32 {
            std.debug.assert(indices.len == self.active_dims);
            var offset: usize = 0;
            for (0..self.active_dims) |i| {
                std.debug.assert(indices[i] < self.active_shape[i]);
                offset += indices[i] * self.strides[i];
            }
            return self.data[offset];
        }

        pub fn set(self: *Self, indices: []const usize, value: f32) void {
            std.debug.assert(indices.len == self.active_dims);
            var offset: usize = 0;
            for (0..self.active_dims) |i| {
                std.debug.assert(indices[i] < self.active_shape[i]);
                offset += indices[i] * self.strides[i];
            }
            self.data[offset] = value;
        }

        pub fn getActiveElements(self: Self) usize {
            var total: usize = 1;
            for (0..self.active_dims) |i| total *= self.active_shape[i];
            return total;
        }
    };
}

pub const Tensor1D = Tensor(1);
pub const Tensor2D = Tensor(2);
pub const Tensor3D = Tensor(3);
pub const DynamicTensor2D = DynamicTensor(2);
pub const DynamicTensor4D = DynamicTensor(4);

// ----------------------------------------------------------------------------
// VECTORIUM Execution Modes (Multi-Tier Precision & Hardware Targets)
// ----------------------------------------------------------------------------
pub const ExecutionMode = enum {
    /// Pure IEEE-754 FP32: 8MB SLC Pinned + 128-Byte SoA Cache Blocking (1.5 - 2.0 TFLOPS)
    ScientificFP32,

    /// High-Throughput Mixed-Precision: FP16 In -> FP32 Accumulator (3.5 - 4.5+ TFLOPS)
    HighThroughputMixed,

    /// Multi-Core ARM64 NEON Assembly Cluster on 4 P-Cores with Fused Epilogues (244 - 278 GFLOPS)
    CpuAssemblyCluster,

    /// Dynamic Roofline Auto-Router selection based on (M, N, K)
    Auto,
};

const builtin = @import("builtin");

// ----------------------------------------------------------------------------
// ARM64 NEON Assembly Data Plane (pack_128byte_soa_neon.S - AArch64 only)
// ----------------------------------------------------------------------------
const vectorium_pack_8x4_fp32_soa_neon = if (builtin.cpu.arch == .aarch64)
    struct {
        extern "c" fn vectorium_pack_8x4_fp32_soa_neon(src: [*]const f32, dst: [*]f32, M: u64, K: u64, lda: u64) void;
    }.vectorium_pack_8x4_fp32_soa_neon
else
    struct {
        fn f(src: [*]const f32, dst: [*]f32, M: u64, K: u64, lda: u64) void {
            _ = src; _ = dst; _ = M; _ = K; _ = lda;
        }
    }.f;

const vectorium_unpack_8x4_fp32_soa_neon = if (builtin.cpu.arch == .aarch64)
    struct {
        extern "c" fn vectorium_unpack_8x4_fp32_soa_neon(src: [*]const f32, dst: [*]f32, M: u64, K: u64, lda: u64) void;
    }.vectorium_unpack_8x4_fp32_soa_neon
else
    struct {
        fn f(src: [*]const f32, dst: [*]f32, M: u64, K: u64, lda: u64) void {
            _ = src; _ = dst; _ = M; _ = K; _ = lda;
        }
    }.f;

const vectorium_pack_8x8_fp16_soa_neon = if (builtin.cpu.arch == .aarch64)
    struct {
        extern "c" fn vectorium_pack_8x8_fp16_soa_neon(src: [*]const u16, dst: [*]u16, M: u64, K: u64, lda: u64) void;
    }.vectorium_pack_8x8_fp16_soa_neon
else
    struct {
        fn f(src: [*]const u16, dst: [*]u16, M: u64, K: u64, lda: u64) void {
            _ = src; _ = dst; _ = M; _ = K; _ = lda;
        }
    }.f;

const vectorium_f32_to_f16_neon = if (builtin.cpu.arch == .aarch64)
    struct {
        extern "c" fn vectorium_f32_to_f16_neon(src: [*]const f32, dst: [*]u16, count: u64) void;
    }.vectorium_f32_to_f16_neon
else
    struct {
        fn f(src: [*]const f32, dst: [*]u16, count: u64) void {
            _ = src; _ = dst; _ = count;
        }
    }.f;

const vectorium_spatial_area_pool2d_neon = if (builtin.cpu.arch == .aarch64)
    struct {
        extern "c" fn vectorium_spatial_area_pool2d_neon(src: [*]const f32, dst: [*]f32, in_w: u64, out_h: u64, out_w: u64, pool_h: u64, pool_w: u64) void;
    }.vectorium_spatial_area_pool2d_neon
else
    struct {
        fn f(src: [*]const f32, dst: [*]f32, in_w: u64, out_h: u64, out_w: u64, pool_h: u64, pool_w: u64) void {
            _ = src; _ = dst; _ = in_w; _ = out_h; _ = out_w; _ = pool_h; _ = pool_w;
        }
    }.f;

pub fn pack8x4Fp32SoA(src: []const f32, dst: []f32, M: usize, K: usize, lda: usize) void {
    std.debug.assert(M % 8 == 0);
    std.debug.assert(K % 4 == 0);
    std.debug.assert(src.len >= M * lda);
    std.debug.assert(dst.len >= M * K);
    if (comptime builtin.cpu.arch == .aarch64) {
        vectorium_pack_8x4_fp32_soa_neon(src.ptr, dst.ptr, M, K, lda);
    } else {
        var dst_idx: usize = 0;
        var r: usize = 0;
        while (r < M) : (r += 8) {
            var c: usize = 0;
            while (c < K) : (c += 4) {
                for (0..8) |dr| {
                    for (0..4) |dc| {
                        dst[dst_idx] = src[(r + dr) * lda + (c + dc)];
                        dst_idx += 1;
                    }
                }
            }
        }
    }
}

pub fn unpack8x4Fp32SoA(src: []const f32, dst: []f32, M: usize, K: usize, lda: usize) void {
    std.debug.assert(M % 8 == 0);
    std.debug.assert(K % 4 == 0);
    std.debug.assert(src.len >= M * K);
    std.debug.assert(dst.len >= M * lda);
    if (comptime builtin.cpu.arch == .aarch64) {
        vectorium_unpack_8x4_fp32_soa_neon(src.ptr, dst.ptr, M, K, lda);
    } else {
        var src_idx: usize = 0;
        var r: usize = 0;
        while (r < M) : (r += 8) {
            var c: usize = 0;
            while (c < K) : (c += 4) {
                for (0..8) |dr| {
                    for (0..4) |dc| {
                        dst[(r + dr) * lda + (c + dc)] = src[src_idx];
                        src_idx += 1;
                    }
                }
            }
        }
    }
}

pub fn pack8x8Fp16SoA(src: []const u16, dst: []u16, M: usize, K: usize, lda: usize) void {
    std.debug.assert(M % 8 == 0);
    std.debug.assert(K % 8 == 0);
    std.debug.assert(src.len >= M * lda);
    std.debug.assert(dst.len >= M * K);
    if (comptime builtin.cpu.arch == .aarch64) {
        vectorium_pack_8x8_fp16_soa_neon(src.ptr, dst.ptr, M, K, lda);
    } else {
        var dst_idx: usize = 0;
        var r: usize = 0;
        while (r < M) : (r += 8) {
            var c: usize = 0;
            while (c < K) : (c += 8) {
                for (0..8) |dr| {
                    for (0..8) |dc| {
                        dst[dst_idx] = src[(r + dr) * lda + (c + dc)];
                        dst_idx += 1;
                    }
                }
            }
        }
    }
}

pub fn f32ToF16(src: []const f32, dst: []u16) void {
    std.debug.assert(src.len % 8 == 0);
    std.debug.assert(dst.len >= src.len);
    if (comptime builtin.cpu.arch == .aarch64) {
        vectorium_f32_to_f16_neon(src.ptr, dst.ptr, src.len);
    } else {
        for (src, 0..) |v, i| {
            const f16_val: f16 = @floatCast(v);
            dst[i] = @bitCast(f16_val);
        }
    }
}

pub fn spatialAreaPool2D(src: []const f32, dst: []f32, in_h: usize, in_w: usize, pool_h: usize, pool_w: usize) void {
    std.debug.assert(in_h % pool_h == 0);
    std.debug.assert(in_w % pool_w == 0);
    const out_h = in_h / pool_h;
    const out_w = in_w / pool_w;
    std.debug.assert(src.len >= in_h * in_w);
    std.debug.assert(dst.len >= out_h * out_w);

    if (comptime builtin.cpu.arch == .aarch64) {
        vectorium_spatial_area_pool2d_neon(src.ptr, dst.ptr, in_w, out_h, out_w, pool_h, pool_w);
    } else {
        const inv_area: f32 = 1.0 / @as(f32, @floatFromInt(pool_h * pool_w));
        var oh: usize = 0;
        while (oh < out_h) : (oh += 1) {
            var ow: usize = 0;
            while (ow < out_w) : (ow += 1) {
                var sum: f32 = 0.0;
                var dh: usize = 0;
                while (dh < pool_h) : (dh += 1) {
                    var dw: usize = 0;
                    while (dw < pool_w) : (dw += 1) {
                        const r = oh * pool_h + dh;
                        const c = ow * pool_w + dw;
                        sum += src[r * in_w + c];
                    }
                }
                dst[oh * out_w + ow] = sum * inv_area;
            }
        }
    }
}

test "core.tensor: multi-dimensional tensor indexing and memory layout" {
    var arena = try memory.Arena.init(1024 * 1024);
    defer arena.deinit();

    // 1D Tensor
    var t1 = try Tensor1D.init(&arena, .{16});
    t1.fill(3.14);
    for (0..16) |i| {
        try std.testing.expectEqual(@as(f32, 3.14), t1.get(.{i}));
    }
    t1.set(.{5}, 42.0);
    try std.testing.expectEqual(@as(f32, 42.0), t1.get(.{5}));

    // 2D Tensor
    var t2 = try Tensor2D.init(&arena, .{ 4, 8 });
    try std.testing.expectEqual(@as(usize, 8), t2.strides[0]);
    try std.testing.expectEqual(@as(usize, 1), t2.strides[1]);
    for (0..4) |r| {
        for (0..8) |c| {
            t2.set(.{ r, c }, @as(f32, @floatFromInt(r * 8 + c)));
        }
    }
    for (0..4) |r| {
        for (0..8) |c| {
            try std.testing.expectEqual(@as(f32, @floatFromInt(r * 8 + c)), t2.get(.{ r, c }));
        }
    }

    // 3D Tensor
    var t3 = try Tensor3D.init(&arena, .{ 2, 3, 4 });
    try std.testing.expectEqual(@as(usize, 12), t3.strides[0]);
    try std.testing.expectEqual(@as(usize, 4), t3.strides[1]);
    try std.testing.expectEqual(@as(usize, 1), t3.strides[2]);
    t3.set(.{ 1, 2, 3 }, 99.0);
    try std.testing.expectEqual(@as(f32, 99.0), t3.get(.{ 1, 2, 3 }));

    // 4. DynamicTensor runtime shape mutation
    var dyn_t = try DynamicTensor2D.init(&arena, .{ 8, 8 }); // capacity 64
    try std.testing.expectEqual(@as(usize, 64), dyn_t.getActiveElements());
    try dyn_t.reshape(&.{ 4, 4 }); // shrink active shape
    try std.testing.expectEqual(@as(usize, 16), dyn_t.getActiveElements());
    dyn_t.set(&.{ 2, 3 }, 77.0);
    try std.testing.expectEqual(@as(f32, 77.0), dyn_t.get(&.{ 2, 3 }));

    // Reshape exceeding capacity must return error
    try std.testing.expectError(error.ShapeExceedsCapacity, dyn_t.reshape(&.{ 10, 10 }));

    // 5. Spatial area pooling (4x4 with 2x2 pool)
    const in_h = 4;
    const in_w = 4;
    const pool_h = 2;
    const pool_w = 2;
    var src_grid = [_]f32{
        1.0, 1.0, 2.0, 2.0,
        1.0, 1.0, 2.0, 2.0,
        3.0, 3.0, 4.0, 4.0,
        3.0, 3.0, 4.0, 4.0,
    };
    var dst_grid: [4]f32 = undefined;
    spatialAreaPool2D(&src_grid, &dst_grid, in_h, in_w, pool_h, pool_w);
    try std.testing.expectEqual(@as(f32, 1.0), dst_grid[0]);
    try std.testing.expectEqual(@as(f32, 2.0), dst_grid[1]);
    try std.testing.expectEqual(@as(f32, 3.0), dst_grid[2]);
    try std.testing.expectEqual(@as(f32, 4.0), dst_grid[3]);
}
