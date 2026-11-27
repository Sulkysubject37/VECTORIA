const std = @import("std");

pub const StorageError = error{
    OutOfMemory,
    InvalidAlignment,
    IntegrityCheckFailed,
};

pub fn StaticStorage(comptime CapacityBytes: usize) type {
    return struct {
        const Self = @This();
        pub const CAPACITY = CapacityBytes;
        pub const ALIGNMENT = 64;

        raw_storage: [CapacityBytes]u8 align(ALIGNMENT) = undefined,
        offset: usize = 0,
        expected_crc: u32 = 0,

        pub fn init() Self {
            return Self{
                .raw_storage = [_]u8{0} ** CapacityBytes,
                .offset = 0,
                .expected_crc = 0,
            };
        }

        pub fn allocate(self: *Self, comptime T: type, count: usize) StorageError![]T {
            const byte_size = count * @sizeOf(T);
            const req_align: usize = @max(@alignOf(T), ALIGNMENT);
            const align_mask: usize = req_align - 1;

            const current = self.offset;
            const aligned = (current + align_mask) & ~align_mask;
            const end = aligned + byte_size;

            if (end > CapacityBytes) {
                return StorageError.OutOfMemory;
            }

            self.offset = end;
            const ptr: [*]T = @ptrCast(@alignCast(&self.raw_storage[aligned]));
            return ptr[0..count];
        }

        pub fn reset(self: *Self) void {
            self.offset = 0;
            self.expected_crc = 0;
        }

        pub fn computeChecksum(self: *Self) u32 {
            if (self.offset == 0) return 0;
            const active_slice = self.raw_storage[0..self.offset];
            const crc = std.hash.Crc32.hash(active_slice);
            self.expected_crc = crc;
            return crc;
        }

        pub fn verifyChecksum(self: *const Self) bool {
            if (self.offset == 0) return true;
            const active_slice = self.raw_storage[0..self.offset];
            const current = std.hash.Crc32.hash(active_slice);
            return current == self.expected_crc;
        }

        pub fn getUsedBytes(self: *const Self) usize {
            return self.offset;
        }

        pub fn getRemainingBytes(self: *const Self) usize {
            return CapacityBytes - self.offset;
        }
    };
}

test "vectorion.static_storage: zero-heap static allocation and CRC integrity" {
    const StorageSize = 1024 * 64;
    var storage = StaticStorage(StorageSize).init();

    try std.testing.expectEqual(@as(usize, 0), storage.getUsedBytes());
    try std.testing.expectEqual(StorageSize, storage.getRemainingBytes());

    const slice_f32 = try storage.allocate(f32, 128);
    try std.testing.expectEqual(@as(usize, 128), slice_f32.len);
    try std.testing.expect((@intFromPtr(slice_f32.ptr) % 64) == 0);

    for (slice_f32, 0..) |*val, i| {
        val.* = @as(f32, @floatFromInt(i)) * 1.5;
    }

    const initial_crc = storage.computeChecksum();
    try std.testing.expect(storage.verifyChecksum());

    // Inject 1-bit memory corruption (Single Event Upset)
    storage.raw_storage[10] ^= 0x01;
    try std.testing.expect(!storage.verifyChecksum());

    // Restore bit
    storage.raw_storage[10] ^= 0x01;
    try std.testing.expect(storage.verifyChecksum());
    try std.testing.expectEqual(initial_crc, storage.expected_crc);

    // Bounded overflow prevention
    const huge_alloc = storage.allocate(u8, StorageSize);
    try std.testing.expectError(StorageError.OutOfMemory, huge_alloc);

    storage.reset();
    try std.testing.expectEqual(@as(usize, 0), storage.getUsedBytes());
}
