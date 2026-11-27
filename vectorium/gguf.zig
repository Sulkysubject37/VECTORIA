const std = @import("std");

pub const GGUF_MAGIC: u32 = 0x46554747; // "GGUF" in little-endian
pub const GGUF_VERSION_V3: u32 = 3;
pub const DEFAULT_ALIGNMENT: usize = 32;

pub const GgufType = enum(u32) {
    f32 = 0,
    f16 = 1,
    q4_0 = 2,
    q4_1 = 3,
    q5_0 = 6,
    q5_1 = 7,
    q8_0 = 8,
    q8_1 = 9,
    q2_k = 10,
    q3_k = 11,
    q4_k = 12,
    q5_k = 13,
    q6_k = 14,
    q8_k = 15,
    i8 = 16,
    i16 = 17,
    i32 = 18,
    i64 = 19,
    f64 = 20,
    iq2_xxs = 21,
    iq2_xs = 22,
    iq3_xxs = 23,
    iq1_s = 24,
    iq4_nl = 25,
    iq3_s = 26,
    iq2_s = 27,
    iq4_xs = 28,
    i16_bf = 29,
    _,

    pub fn typeSize(self: GgufType) usize {
        return switch (self) {
            .f32 => 4,
            .f16 => 2,
            .q4_0 => 18, // 32 values per 18 bytes (fp16 scale + 16 bytes)
            .q8_0 => 34, // 32 values per 34 bytes (fp16 scale + 32 bytes)
            .q4_k => 144, // 256 values per 144 bytes
            .i8 => 1,
            .i16, .i16_bf => 2,
            .i32 => 4,
            .i64, .f64 => 8,
            else => 1,
        };
    }

    pub fn blockValues(self: GgufType) usize {
        return switch (self) {
            .q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .q8_1 => 32,
            .q2_k, .q3_k, .q4_k, .q5_k, .q6_k, .q8_k => 256,
            else => 1,
        };
    }
};

pub const GgufMetadataValueType = enum(u32) {
    uint8 = 0,
    int8 = 1,
    uint16 = 2,
    int16 = 3,
    uint32 = 4,
    int32 = 5,
    float32 = 6,
    bool_val = 7,
    string = 8,
    array = 9,
    uint64 = 10,
    int64 = 11,
    float64 = 12,
    _,
};

pub const TensorDescriptor = struct {
    name: []const u8,
    n_dims: u32,
    shape: [4]u64,
    dtype: GgufType,
    offset: u64,
    data_ptr: [*]const u8,
    byte_size: usize,
};

pub const GgufError = error{
    InvalidMagic,
    UnsupportedVersion,
    UnexpectedEof,
    InvalidStringLength,
    InvalidMetadataType,
    TensorNotFound,
};

pub const GgufFile = struct {
    buffer: []const u8,
    version: u32,
    tensor_count: u64,
    metadata_kv_count: u64,
    alignment: usize,
    data_offset: usize,
    tensors: []TensorDescriptor,
    allocator: std.mem.Allocator,

    pub fn loadFromMemory(allocator: std.mem.Allocator, buffer: []const u8) GgufError!GgufFile {
        var stream = BufferStream{ .buffer = buffer, .pos = 0 };

        const magic = try stream.readU32();
        if (magic != GGUF_MAGIC) return GgufError.InvalidMagic;

        const version = try stream.readU32();
        if (version != GGUF_VERSION_V3 and version != 2) return GgufError.UnsupportedVersion;

        const tensor_count = try stream.readU64();
        const metadata_kv_count = try stream.readU64();

        var alignment: usize = DEFAULT_ALIGNMENT;

        // Skip/parse metadata KV pairs
        var kv_idx: u64 = 0;
        while (kv_idx < metadata_kv_count) : (kv_idx += 1) {
            const key = try stream.readString();
            const val_type = try stream.readU32();
            if (std.mem.eql(u8, key, "general.alignment")) {
                if (val_type == @intFromEnum(GgufMetadataValueType.uint32)) {
                    alignment = @intCast(try stream.readU32());
                } else {
                    try stream.skipValue(val_type);
                }
            } else {
                try stream.skipValue(val_type);
            }
        }

        // Parse Tensor Information Headers
        const count_usize: usize = std.math.cast(usize, tensor_count) orelse return GgufError.UnexpectedEof;
        const tensors = allocator.alloc(TensorDescriptor, count_usize) catch return GgufError.UnexpectedEof;
        var t_idx: usize = 0;
        while (t_idx < count_usize) : (t_idx += 1) {
            const name = try stream.readString();
            const n_dims = try stream.readU32();
            if (n_dims > 4) return GgufError.UnexpectedEof;

            var shape: [4]u64 = [_]u64{ 1, 1, 1, 1 };
            for (0..n_dims) |d| {
                shape[d] = try stream.readU64();
            }

            const raw_type = try stream.readU32();
            const dtype: GgufType = @enumFromInt(raw_type);
            const offset = try stream.readU64();

            var total_elements: u64 = 1;
            for (0..n_dims) |d| {
                total_elements *= shape[d];
            }

            const block_vals = dtype.blockValues();
            const block_size = dtype.typeSize();
            const byte_size: usize = @intCast(((total_elements + block_vals - 1) / block_vals) * block_size);

            tensors[t_idx] = .{
                .name = name,
                .n_dims = n_dims,
                .shape = shape,
                .dtype = dtype,
                .offset = offset,
                .data_ptr = undefined,
                .byte_size = byte_size,
            };
        }

        // Align data offset to configured boundary
        const raw_pos = stream.pos;
        const data_offset = (raw_pos + alignment - 1) & ~(alignment - 1);
        if (data_offset > buffer.len) return GgufError.UnexpectedEof;

        for (tensors) |*t| {
            const abs_offset = std.math.cast(usize, data_offset + t.offset) orelse return GgufError.UnexpectedEof;
            if (abs_offset + t.byte_size > buffer.len) return GgufError.UnexpectedEof;
            t.data_ptr = buffer.ptr + abs_offset;
        }

        return GgufFile{
            .buffer = buffer,
            .version = version,
            .tensor_count = tensor_count,
            .metadata_kv_count = metadata_kv_count,
            .alignment = alignment,
            .data_offset = data_offset,
            .tensors = tensors,
            .allocator = allocator,
        };
    }

    pub fn getTensor(self: *const GgufFile, name: []const u8) ?TensorDescriptor {
        for (self.tensors) |t| {
            if (std.mem.eql(u8, t.name, name)) {
                return t;
            }
        }
        return null;
    }

    pub fn deinit(self: *GgufFile) void {
        self.allocator.free(self.tensors);
    }
};

const BufferStream = struct {
    buffer: []const u8,
    pos: usize,

    fn readU32(self: *BufferStream) GgufError!u32 {
        if (self.pos + 4 > self.buffer.len) return GgufError.UnexpectedEof;
        const val = std.mem.readInt(u32, self.buffer[self.pos..][0..4], .little);
        self.pos += 4;
        return val;
    }

    fn readU64(self: *BufferStream) GgufError!u64 {
        if (self.pos + 8 > self.buffer.len) return GgufError.UnexpectedEof;
        const val = std.mem.readInt(u64, self.buffer[self.pos..][0..8], .little);
        self.pos += 8;
        return val;
    }

    fn readString(self: *BufferStream) GgufError![]const u8 {
        const len_u64 = try self.readU64();
        const len: usize = @intCast(len_u64);
        if (self.pos + len > self.buffer.len) return GgufError.UnexpectedEof;
        const str = self.buffer[self.pos .. self.pos + len];
        self.pos += len;
        return str;
    }

    fn skipValue(self: *BufferStream, val_type_raw: u32) GgufError!void {
        const val_type: GgufMetadataValueType = @enumFromInt(val_type_raw);
        switch (val_type) {
            .uint8, .int8, .bool_val => {
                if (self.pos + 1 > self.buffer.len) return GgufError.UnexpectedEof;
                self.pos += 1;
            },
            .uint16, .int16 => {
                if (self.pos + 2 > self.buffer.len) return GgufError.UnexpectedEof;
                self.pos += 2;
            },
            .uint32, .int32, .float32 => {
                if (self.pos + 4 > self.buffer.len) return GgufError.UnexpectedEof;
                self.pos += 4;
            },
            .uint64, .int64, .float64 => {
                if (self.pos + 8 > self.buffer.len) return GgufError.UnexpectedEof;
                self.pos += 8;
            },
            .string => {
                _ = try self.readString();
            },
            .array => {
                const elem_type = try self.readU32();
                const count = try self.readU64();
                var i: u64 = 0;
                while (i < count) : (i += 1) {
                    try self.skipValue(elem_type);
                }
            },
            else => return GgufError.InvalidMetadataType,
        }
    }
};

test "vectorium.gguf: GGUF v3 binary ingestion, alignment, and tensor table lookup" {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const allocator = arena.allocator();

    var buf: [4096]u8 = undefined;
    @memset(&buf, 0);

    var pos: usize = 0;

    // Header
    std.mem.writeInt(u32, buf[pos..][0..4], GGUF_MAGIC, .little);
    pos += 4;
    std.mem.writeInt(u32, buf[pos..][0..4], GGUF_VERSION_V3, .little);
    pos += 4;
    std.mem.writeInt(u64, buf[pos..][0..8], 2, .little); // 2 tensors
    pos += 8;
    std.mem.writeInt(u64, buf[pos..][0..8], 1, .little); // 1 metadata KV
    pos += 8;

    // Metadata KV: "general.alignment" -> uint32(64)
    const key = "general.alignment";
    std.mem.writeInt(u64, buf[pos..][0..8], key.len, .little);
    pos += 8;
    @memcpy(buf[pos .. pos + key.len], key);
    pos += key.len;
    std.mem.writeInt(u32, buf[pos..][0..4], @intFromEnum(GgufMetadataValueType.uint32), .little);
    pos += 4;
    std.mem.writeInt(u32, buf[pos..][0..4], 64, .little);
    pos += 4;

    // Tensor 1: "blk.0.attn_q.weight", shape=[16, 16], dtype=F32, offset=0
    const t1_name = "blk.0.attn_q.weight";
    std.mem.writeInt(u64, buf[pos..][0..8], t1_name.len, .little);
    pos += 8;
    @memcpy(buf[pos .. pos + t1_name.len], t1_name);
    pos += t1_name.len;
    std.mem.writeInt(u32, buf[pos..][0..4], 2, .little); // 2 dimensions
    pos += 4;
    std.mem.writeInt(u64, buf[pos..][0..8], 16, .little);
    pos += 8;
    std.mem.writeInt(u64, buf[pos..][0..8], 16, .little);
    pos += 8;
    std.mem.writeInt(u32, buf[pos..][0..4], @intFromEnum(GgufType.f32), .little);
    pos += 4;
    std.mem.writeInt(u64, buf[pos..][0..8], 0, .little); // offset 0
    pos += 8;

    // Tensor 2: "blk.0.attn_k.weight", shape=[32, 1], dtype=Q8_0, offset=1024
    const t2_name = "blk.0.attn_k.weight";
    std.mem.writeInt(u64, buf[pos..][0..8], t2_name.len, .little);
    pos += 8;
    @memcpy(buf[pos .. pos + t2_name.len], t2_name);
    pos += t2_name.len;
    std.mem.writeInt(u32, buf[pos..][0..4], 1, .little); // 1 dimension
    pos += 4;
    std.mem.writeInt(u64, buf[pos..][0..8], 32, .little);
    pos += 8;
    std.mem.writeInt(u32, buf[pos..][0..4], @intFromEnum(GgufType.q8_0), .little);
    pos += 4;
    std.mem.writeInt(u64, buf[pos..][0..8], 1024, .little);
    pos += 8;

    // Compute expected data offset aligned to 64 bytes
    const expected_data_offset = (pos + 63) & ~@as(usize, 63);

    // Place marker bytes at payload offsets
    buf[expected_data_offset + 0] = 0xAA;
    buf[expected_data_offset + 1024] = 0xBB;

    var file = try GgufFile.loadFromMemory(allocator, &buf);
    defer file.deinit();

    try std.testing.expectEqual(@as(u32, 3), file.version);
    try std.testing.expectEqual(@as(usize, 2), file.tensor_count);
    try std.testing.expectEqual(@as(u32, 64), file.alignment);
    try std.testing.expectEqual(expected_data_offset, file.data_offset);

    const t1 = file.getTensor("blk.0.attn_q.weight") orelse return error.MissingTensor;
    try std.testing.expectEqual(GgufType.f32, t1.dtype);
    try std.testing.expectEqual(@as(u64, 16), t1.shape[0]);
    try std.testing.expectEqual(@as(u64, 16), t1.shape[1]);
    try std.testing.expectEqual(@as(u8, 0xAA), t1.data_ptr[0]);
    try std.testing.expectEqual(@as(usize, 16 * 16 * 4), t1.byte_size);

    const t2 = file.getTensor("blk.0.attn_k.weight") orelse return error.MissingTensor;
    try std.testing.expectEqual(GgufType.q8_0, t2.dtype);
    try std.testing.expectEqual(@as(u64, 32), t2.shape[0]);
    try std.testing.expectEqual(@as(u8, 0xBB), t2.data_ptr[0]);
    try std.testing.expectEqual(@as(usize, 34), t2.byte_size);
}
