const std = @import("std");

pub const MemoryError = error{
    OutOfMemory,
    AllocationTooLarge,
    InvalidAlignment,
    MetalBufferCreationFailed,
};

pub const Arena = struct {
    base_ptr: [*]align(std.heap.page_size_min) u8,
    total_capacity: usize,
    used_offset: usize,
    page_size: usize,

    pub const DEFAULT_ALIGNMENT: usize = 64; // 64-byte cache-line & AVX/NEON boundary
    pub const PAGE_SIZE: usize = std.heap.page_size_min;
    pub const APPLE_PAGE_SIZE: usize = 16384; // 16 KB hardware page size on Apple Silicon

    /// Initializes a page-aligned bump-pointer arena with a fixed capacity.
    /// Memory is mapped directly from the OS kernel using mmap to ensure clean page boundaries.
    pub fn init(capacity_bytes: usize) !Arena {
        const builtin = @import("builtin");
        const page_size = std.heap.page_size_min;
        // Round capacity up to the nearest multiple of the page size
        const aligned_capacity = (capacity_bytes + page_size - 1) & ~(page_size - 1);

        if (builtin.os.tag == .freestanding) {
            const StaticPool = struct {
                var pool: [1024 * 1024]u8 align(std.heap.page_size_min) = undefined;
                var used: bool = false;
            };
            if (StaticPool.used or aligned_capacity > StaticPool.pool.len) {
                return MemoryError.OutOfMemory;
            }
            StaticPool.used = true;
            return Arena{
                .base_ptr = &StaticPool.pool,
                .total_capacity = aligned_capacity,
                .used_offset = 0,
                .page_size = page_size,
            };
        }

        const prot: std.posix.PROT = .{ .READ = true, .WRITE = true };
        const flags: std.posix.MAP = .{ .TYPE = .PRIVATE, .ANONYMOUS = true };

        const ptr = try std.posix.mmap(
            null,
            aligned_capacity,
            prot,
            flags,
            -1,
            0,
        );

        return Arena{
            .base_ptr = ptr.ptr,
            .total_capacity = aligned_capacity,
            .used_offset = 0,
            .page_size = page_size,
        };
    }

    /// Allocates a contiguous block of bytes with the specified alignment (default: 64 bytes).
    /// Sub-allocations are carved out sequentially with zero runtime OS calls.
    pub fn allocate(self: *Arena, size_bytes: usize, alignment: usize) ![*]u8 {
        if (size_bytes == 0) {
            return self.base_ptr + self.used_offset;
        }

        const align_mask = alignment - 1;
        if ((alignment & align_mask) != 0) {
            return MemoryError.InvalidAlignment;
        }

        const current_addr = @intFromPtr(self.base_ptr + self.used_offset);
        const aligned_addr = (current_addr + align_mask) & ~align_mask;
        const padding = aligned_addr - current_addr;

        const new_used = self.used_offset + padding + size_bytes;
        if (new_used > self.total_capacity) {
            return MemoryError.OutOfMemory;
        }

        const result_ptr = self.base_ptr + (self.used_offset + padding);
        self.used_offset = new_used;
        return result_ptr;
    }

    /// Allocates typed slice from the arena.
    pub fn allocateSlice(self: *Arena, comptime T: type, count: usize) ![]T {
        const byte_size = count * @sizeOf(T);
        const alignment = @max(DEFAULT_ALIGNMENT, @alignOf(T));
        const raw_ptr = try self.allocate(byte_size, alignment);
        const typed_ptr: [*]T = @ptrCast(@alignCast(raw_ptr));
        return typed_ptr[0..count];
    }

    /// Bridges the entire Arena memory region directly to a zero-copy Apple Metal buffer.
    /// The resulting MTLBuffer references the exact same physical DRAM pages without copying.
    pub fn createZeroCopyMetalBuffer(self: *Arena, device: anytype) !@TypeOf(device.newBufferWithBytesNoCopy(self.base_ptr, self.total_capacity, 0).?) {
        const MTLResourceStorageModeShared: u64 = 0;
        const buf = device.newBufferWithBytesNoCopy(
            self.base_ptr,
            self.total_capacity,
            MTLResourceStorageModeShared,
        ) orelse return MemoryError.MetalBufferCreationFailed;

        return buf;
    }

    /// Resets the bump pointer to zero. Memory is retained in the process for the next session.
    pub fn reset(self: *Arena) void {
        self.used_offset = 0;
    }

    /// Unmaps the entire virtual memory region back to the operating system.
    pub fn deinit(self: *Arena) void {
        const builtin = @import("builtin");
        if (builtin.os.tag != .freestanding) {
            std.posix.munmap(self.base_ptr[0..self.total_capacity]);
        }
        self.base_ptr = undefined;
        self.total_capacity = 0;
        self.used_offset = 0;
    }

    pub fn getUsedBytes(self: Arena) usize {
        return self.used_offset;
    }

    pub fn getAvailableBytes(self: Arena) usize {
        return self.total_capacity - self.used_offset;
    }
};

pub const ArenaFailureMode = enum {
    None,
    PrimaryExhaustedFallbackToSecondary,
    DoubleArenaExhausted,
};

pub const DoubleStaticArena = struct {
    primary: Arena,
    secondary: Arena,
    active_is_secondary: bool = false,
    failure_mode: ArenaFailureMode = .None,
    secondary_alloc_count: usize = 0,

    /// Initializes a dual-stage static arena.
    /// If an allocation overflows the primary arena, it triggers a controlled failure mode
    /// and falls back to the secondary static arena (which doubles capacity without heap reallocation).
    pub fn init(primary_capacity: usize, secondary_capacity: usize) !DoubleStaticArena {
        const prim = try Arena.init(primary_capacity);
        errdefer {
            var p = prim;
            p.deinit();
        }
        const sec = try Arena.init(secondary_capacity);
        return DoubleStaticArena{
            .primary = prim,
            .secondary = sec,
            .active_is_secondary = false,
            .failure_mode = .None,
            .secondary_alloc_count = 0,
        };
    }

    pub fn allocate(self: *DoubleStaticArena, size_bytes: usize, alignment: usize) ![*]u8 {
        if (!self.active_is_secondary) {
            if (self.primary.allocate(size_bytes, alignment)) |ptr| {
                return ptr;
            } else |err| {
                if (err == MemoryError.OutOfMemory) {
                    // Trigger Failure Mode: Primary Exhausted -> Double to Secondary
                    self.failure_mode = .PrimaryExhaustedFallbackToSecondary;
                    self.active_is_secondary = true;
                } else {
                    return err;
                }
            }
        }

        self.secondary_alloc_count += 1;
        if (self.secondary.allocate(size_bytes, alignment)) |ptr| {
            return ptr;
        } else |err| {
            if (err == MemoryError.OutOfMemory) {
                self.failure_mode = .DoubleArenaExhausted;
            }
            return err;
        }
    }

    pub fn allocateSlice(self: *DoubleStaticArena, comptime T: type, count: usize) ![]T {
        const byte_size = count * @sizeOf(T);
        const alignment = @max(Arena.DEFAULT_ALIGNMENT, @alignOf(T));
        const raw_ptr = try self.allocate(byte_size, alignment);
        const typed_ptr: [*]T = @ptrCast(@alignCast(raw_ptr));
        return typed_ptr[0..count];
    }

    pub fn reset(self: *DoubleStaticArena) void {
        self.primary.reset();
        self.secondary.reset();
        self.active_is_secondary = false;
        self.failure_mode = .None;
        self.secondary_alloc_count = 0;
    }

    pub fn deinit(self: *DoubleStaticArena) void {
        self.primary.deinit();
        self.secondary.deinit();
    }

    pub fn getTotalAvailableBytes(self: DoubleStaticArena) usize {
        return self.primary.getAvailableBytes() + self.secondary.getAvailableBytes();
    }
};

test "core.memory: DoubleStaticArena fallback, capacity doubling, and failure mode tracking" {
    // 64 KB primary, 128 KB secondary (capacity doubling)
    var darena = try DoubleStaticArena.init(64 * 1024, 128 * 1024);
    defer darena.deinit();

    try std.testing.expectEqual(ArenaFailureMode.None, darena.failure_mode);
    try std.testing.expect(!darena.active_is_secondary);

    // 1. Allocate within primary capacity
    const s1 = try darena.allocateSlice(f32, 1024); // 4 KB
    try std.testing.expectEqual(ArenaFailureMode.None, darena.failure_mode);
    try std.testing.expect(!darena.active_is_secondary);
    s1[0] = 42.0;

    // 2. Allocate chunk that exceeds remaining primary (forces overflow to secondary)
    const s2 = try darena.allocateSlice(f32, 18 * 1024); // 72 KB > remaining 60 KB
    try std.testing.expectEqual(ArenaFailureMode.PrimaryExhaustedFallbackToSecondary, darena.failure_mode);
    try std.testing.expect(darena.active_is_secondary);
    try std.testing.expect(darena.secondary_alloc_count >= 1);
    s2[0] = 84.0;

    try std.testing.expectEqual(@as(f32, 42.0), s1[0]);
    try std.testing.expectEqual(@as(f32, 84.0), s2[0]);

    // 3. Reset restores primary state
    darena.reset();
    try std.testing.expectEqual(ArenaFailureMode.None, darena.failure_mode);
    try std.testing.expect(!darena.active_is_secondary);
}

test "core.memory: Arena page alignment, 64-byte SIMD alignment, and bump reset" {
    const arena_size = 16 * 1024 * 1024;
    var arena = try Arena.init(arena_size);
    defer arena.deinit();

    // 1. Page alignment
    const is_page_aligned = (@intFromPtr(arena.base_ptr) % arena.page_size) == 0;
    try std.testing.expect(is_page_aligned);

    // 2. 64-byte alignment on allocations
    const slice1 = try arena.allocateSlice(f32, 1024);
    const slice2 = try arena.allocateSlice(f32, 2048);
    try std.testing.expect((@intFromPtr(slice1.ptr) % 64) == 0);
    try std.testing.expect((@intFromPtr(slice2.ptr) % 64) == 0);

    // 3. Write integrity
    for (slice1, 0..) |*val, i| val.* = @as(f32, @floatFromInt(i)) * 2.0;
    for (slice2, 0..) |*val, i| val.* = @as(f32, @floatFromInt(i)) * -1.5;

    for (slice1, 0..) |val, i| {
        try std.testing.expectEqual(@as(f32, @floatFromInt(i)) * 2.0, val);
    }
    for (slice2, 0..) |val, i| {
        try std.testing.expectEqual(@as(f32, @floatFromInt(i)) * -1.5, val);
    }

    // 4. Capacity and usage accounting
    try std.testing.expect(arena.getUsedBytes() > 0);
    try std.testing.expect(arena.getAvailableBytes() < arena.total_capacity);

    // 5. Reset bump offset
    arena.reset();
    try std.testing.expectEqual(@as(usize, 0), arena.getUsedBytes());
    try std.testing.expectEqual(arena.total_capacity, arena.getAvailableBytes());
}
