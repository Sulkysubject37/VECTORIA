const std = @import("std");

// Raw C ABI bindings to libobjc and Metal
extern "c" fn objc_getClass(name: [*:0]const u8) ?*anyopaque;
extern "c" fn sel_registerName(name: [*:0]const u8) *anyopaque;
extern "c" fn MTLCreateSystemDefaultDevice() ?*anyopaque;
extern "c" fn objc_msgSend() void;

pub const MTLResourceStorageModeShared: usize = 0;

pub const MetalDevice = struct {
    handle: *anyopaque,

    pub fn getSystemDefault() ?MetalDevice {
        const dev = MTLCreateSystemDefaultDevice() orelse return null;
        return MetalDevice{ .handle = dev };
    }

    pub fn getName(self: MetalDevice) [*:0]const u8 {
        const sel_name = sel_registerName("name");
        const msgSend: *const fn (?*anyopaque, *anyopaque) callconv(.c) ?*anyopaque = @ptrCast(&objc_msgSend);
        const ns_str = msgSend(self.handle, sel_name);

        const sel_utf8 = sel_registerName("UTF8String");
        const msgSendUtf8: *const fn (?*anyopaque, *anyopaque) callconv(.c) [*:0]const u8 = @ptrCast(&objc_msgSend);
        return msgSendUtf8(ns_str, sel_utf8);
    }

    pub fn newBufferWithBytesNoCopy(
        self: MetalDevice,
        bytes: *anyopaque,
        length: usize,
        options: usize,
    ) ?MetalBuffer {
        const sel = sel_registerName("newBufferWithBytesNoCopy:length:options:deallocator:");
        const msgSend: *const fn (
            ?*anyopaque,
            *anyopaque,
            *anyopaque,
            usize,
            usize,
            ?*anyopaque,
        ) callconv(.c) ?*anyopaque = @ptrCast(&objc_msgSend);

        const buf = msgSend(self.handle, sel, bytes, length, options, null);
        if (buf) |b| {
            return MetalBuffer{ .handle = b };
        }
        return null;
    }

    pub fn newCommandQueue(self: MetalDevice) ?MetalCommandQueue {
        const sel = sel_registerName("newCommandQueue");
        const msgSend: *const fn (?*anyopaque, *anyopaque) callconv(.c) ?*anyopaque = @ptrCast(&objc_msgSend);
        const q = msgSend(self.handle, sel) orelse return null;
        return MetalCommandQueue{ .handle = q };
    }

    pub fn newLibraryWithSource(self: MetalDevice, source: [*:0]const u8) !MetalLibrary {
        const nsstring_class = objc_getClass("NSString") orelse return error.NSStringClassNotFound;
        const sel_str = sel_registerName("stringWithUTF8String:");
        const msgSendStr: *const fn (?*anyopaque, *anyopaque, [*:0]const u8) callconv(.c) ?*anyopaque = @ptrCast(&objc_msgSend);
        const ns_source = msgSendStr(nsstring_class, sel_str, source) orelse return error.StringCreationError;

        var err_obj: ?*anyopaque = null;
        const sel_lib = sel_registerName("newLibraryWithSource:options:error:");
        const msgSendLib: *const fn (
            ?*anyopaque,
            *anyopaque,
            ?*anyopaque,
            ?*anyopaque,
            *?*anyopaque,
        ) callconv(.c) ?*anyopaque = @ptrCast(&objc_msgSend);

        const lib = msgSendLib(self.handle, sel_lib, ns_source, null, &err_obj);
        if (lib) |l| {
            return MetalLibrary{ .handle = l };
        }
        if (err_obj) |err| {
            const sel_desc = sel_registerName("localizedDescription");
            const msgSendDesc: *const fn (?*anyopaque, *anyopaque) callconv(.c) ?*anyopaque = @ptrCast(&objc_msgSend);
            const desc_obj = msgSendDesc(err, sel_desc);
            if (desc_obj) |d| {
                const sel_utf8 = sel_registerName("UTF8String");
                const msgSendUtf8: *const fn (?*anyopaque, *anyopaque) callconv(.c) [*:0]const u8 = @ptrCast(&objc_msgSend);
                std.debug.print("\n[METAL SHADER COMPILATION ERROR]:\n{s}\n", .{msgSendUtf8(d, sel_utf8)});
            }
        }
        return error.ShaderCompilationFailed;
    }

    pub fn newComputePipelineStateWithFunction(self: MetalDevice, function: MetalFunction) !MetalComputePipelineState {
        var err_obj: ?*anyopaque = null;
        const sel = sel_registerName("newComputePipelineStateWithFunction:error:");
        const msgSend: *const fn (
            ?*anyopaque,
            *anyopaque,
            *anyopaque,
            *?*anyopaque,
        ) callconv(.c) ?*anyopaque = @ptrCast(&objc_msgSend);

        const pipeline = msgSend(self.handle, sel, function.handle, &err_obj);
        if (pipeline) |p| {
            return MetalComputePipelineState{ .handle = p };
        }
        return error.ComputePipelineStateCreationFailed;
    }
};

pub const MetalBuffer = struct {
    handle: *anyopaque,

    pub fn getContents(self: MetalBuffer) *anyopaque {
        const sel = sel_registerName("contents");
        const msgSend: *const fn (?*anyopaque, *anyopaque) callconv(.c) *anyopaque = @ptrCast(&objc_msgSend);
        return msgSend(self.handle, sel);
    }

    pub fn getLength(self: MetalBuffer) usize {
        const sel = sel_registerName("length");
        const msgSend: *const fn (?*anyopaque, *anyopaque) callconv(.c) usize = @ptrCast(&objc_msgSend);
        return msgSend(self.handle, sel);
    }

    pub fn release(self: MetalBuffer) void {
        const sel = sel_registerName("release");
        const msgSend: *const fn (?*anyopaque, *anyopaque) callconv(.c) void = @ptrCast(&objc_msgSend);
        msgSend(self.handle, sel);
    }
};

pub const MetalLibrary = struct {
    handle: *anyopaque,

    pub fn newFunctionWithName(self: MetalLibrary, name: [*:0]const u8) !MetalFunction {
        const nsstring_class = objc_getClass("NSString") orelse return error.NSStringClassNotFound;
        const sel_str = sel_registerName("stringWithUTF8String:");
        const msgSendStr: *const fn (?*anyopaque, *anyopaque, [*:0]const u8) callconv(.c) ?*anyopaque = @ptrCast(&objc_msgSend);
        const ns_name = msgSendStr(nsstring_class, sel_str, name) orelse return error.StringCreationError;

        const sel_fn = sel_registerName("newFunctionWithName:");
        const msgSendFn: *const fn (?*anyopaque, *anyopaque, ?*anyopaque) callconv(.c) ?*anyopaque = @ptrCast(&objc_msgSend);
        const f = msgSendFn(self.handle, sel_fn, ns_name);
        if (f) |func| {
            return MetalFunction{ .handle = func };
        }
        return error.FunctionNotFound;
    }
};

pub const MetalFunction = struct {
    handle: *anyopaque,
};

pub const MetalComputePipelineState = struct {
    handle: *anyopaque,
};

pub const MetalCommandQueue = struct {
    handle: *anyopaque,

    pub fn getCommandBuffer(self: MetalCommandQueue) ?MetalCommandBuffer {
        const sel = sel_registerName("commandBuffer");
        const msgSend: *const fn (?*anyopaque, *anyopaque) callconv(.c) ?*anyopaque = @ptrCast(&objc_msgSend);
        const buf = msgSend(self.handle, sel) orelse return null;
        return MetalCommandBuffer{ .handle = buf };
    }
};

pub const MetalCommandBuffer = struct {
    handle: *anyopaque,

    pub fn getComputeCommandEncoder(self: MetalCommandBuffer) ?MetalComputeCommandEncoder {
        const sel = sel_registerName("computeCommandEncoder");
        const msgSend: *const fn (?*anyopaque, *anyopaque) callconv(.c) ?*anyopaque = @ptrCast(&objc_msgSend);
        const enc = msgSend(self.handle, sel) orelse return null;
        return MetalComputeCommandEncoder{ .handle = enc };
    }

    pub fn commit(self: MetalCommandBuffer) void {
        const sel = sel_registerName("commit");
        const msgSend: *const fn (?*anyopaque, *anyopaque) callconv(.c) void = @ptrCast(&objc_msgSend);
        msgSend(self.handle, sel);
    }

    pub fn waitUntilCompleted(self: MetalCommandBuffer) void {
        const sel = sel_registerName("waitUntilCompleted");
        const msgSend: *const fn (?*anyopaque, *anyopaque) callconv(.c) void = @ptrCast(&objc_msgSend);
        msgSend(self.handle, sel);
    }
};

pub const MTLSize = extern struct {
    width: usize,
    height: usize,
    depth: usize,
};

pub const MetalComputeCommandEncoder = struct {
    handle: *anyopaque,

    pub fn setComputePipelineState(self: MetalComputeCommandEncoder, pipeline: MetalComputePipelineState) void {
        const sel = sel_registerName("setComputePipelineState:");
        const msgSend: *const fn (?*anyopaque, *anyopaque, *anyopaque) callconv(.c) void = @ptrCast(&objc_msgSend);
        msgSend(self.handle, sel, pipeline.handle);
    }

    pub fn setBuffer(self: MetalComputeCommandEncoder, buffer: MetalBuffer, offset: usize, index: usize) void {
        const sel = sel_registerName("setBuffer:offset:atIndex:");
        const msgSend: *const fn (?*anyopaque, *anyopaque, *anyopaque, usize, usize) callconv(.c) void = @ptrCast(&objc_msgSend);
        msgSend(self.handle, sel, buffer.handle, offset, index);
    }

    pub fn setBytes(self: MetalComputeCommandEncoder, bytes: *const anyopaque, length: usize, index: usize) void {
        const sel = sel_registerName("setBytes:length:atIndex:");
        const msgSend: *const fn (?*anyopaque, *anyopaque, *const anyopaque, usize, usize) callconv(.c) void = @ptrCast(&objc_msgSend);
        msgSend(self.handle, sel, bytes, length, index);
    }

    pub fn dispatchThreadgroups(
        self: MetalComputeCommandEncoder,
        threadgroupsPerGrid: MTLSize,
        threadsPerThreadgroup: MTLSize,
    ) void {
        const sel = sel_registerName("dispatchThreadgroups:threadsPerThreadgroup:");
        // On Apple ARM64 ABI, structs > 16 bytes (like MTLSize = 24 bytes) are passed by reference via pointer in x2 and x3
        const msgSend: *const fn (
            ?*anyopaque,
            *anyopaque,
            *const MTLSize,
            *const MTLSize,
        ) callconv(.c) void = @ptrCast(&objc_msgSend);
        msgSend(self.handle, sel, &threadgroupsPerGrid, &threadsPerThreadgroup);
    }

    pub fn endEncoding(self: MetalComputeCommandEncoder) void {
        const sel = sel_registerName("endEncoding");
        const msgSend: *const fn (?*anyopaque, *anyopaque) callconv(.c) void = @ptrCast(&objc_msgSend);
        msgSend(self.handle, sel);
    }
};
