pub const soc = @import("soc.zig");
pub const actuator_guard = @import("actuator_guard.zig");
pub const controller = @import("controller.zig");
pub const rt_loop = @import("rt_loop.zig");

test {
    _ = @import("soc.zig");
    _ = @import("actuator_guard.zig");
    _ = @import("controller.zig");
    _ = @import("rt_loop.zig");
}
