pub const static_storage = @import("static_storage.zig");
pub const integrity = @import("integrity.zig");
pub const wcet = @import("wcet.zig");
pub const simplex = @import("simplex.zig");

pub const StaticStorage = static_storage.StaticStorage;
pub const StorageError = static_storage.StorageError;

pub const isFiniteSlice = integrity.isFiniteSlice;
pub const verifyDualRail = integrity.verifyDualRail;
pub const WatchdogTimer = integrity.WatchdogTimer;
pub const IntegrityStatus = integrity.IntegrityStatus;

pub const branchlessSelect = wcet.branchlessSelect;
pub const branchlessClamp = wcet.branchlessClamp;
pub const branchlessAbs = wcet.branchlessAbs;
pub const boundedDotProduct = wcet.boundedDotProduct;
pub const ExecutionBudget = wcet.ExecutionBudget;
pub const AuditProbe = wcet.AuditProbe;

pub const SimplexController = simplex.SimplexController;
pub const SimplexConfig = simplex.SimplexConfig;
pub const SimplexStatus = simplex.SimplexStatus;
pub const SimplexTripReason = simplex.SimplexTripReason;

test {
    _ = static_storage;
    _ = integrity;
    _ = wcet;
    _ = simplex;
}
