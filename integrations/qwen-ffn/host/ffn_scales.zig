//! Persistent split-6 FFN scales. The prompt keeps its upstream packed view.
const std = @import("std");
const cuda = @import("cuda");
const bank_bytes: usize = (17408 * 5120 / 16) * 3 / 4;
const tile_count: u32 = (17408 / 64) * (5120 / 64);

fn encodeBank(kernel: cuda.Function, e: anytype, scales: u64, dst: u64, bad: u64) !void {
    var a: cuda.Args = .{};
    inline for (.{ scales, dst, bad, tile_count }) |v| a.add(v);
    try cuda.launch.launch(kernel, .{ .grid = .{ .x = (tile_count * 32 + 255) / 256 }, .block = .{ .x = 256 } }, e.stream, &a);
}

pub const State = struct {
    module: cuda.Module,
    storage: cuda.DeviceBuffer,
    down: cuda.Function,

    pub fn open(e: anytype, lane: *cuda.qmmf.Lane) !State {
        const image align(8) = @embedFile("ffn_scale_compute.cubin").*;
        var mod = try cuda.Module.load(e.d, &image);
        errdefer mod.unload();
        const encode = try mod.function("wh_encode_scales");
        const consume = try mod.function("wh_split6");
        try consume.allowDynamicShared(cuda.qmmf.sharedBytes(.fp4, 16));
        const down = try mod.function("wh_down6");
        try down.allowDynamicShared(cuda.qmmf.sharedBytes(.fp4, 16));
        if (e.layers.len != 64) return error.ByteHingeShape;
        const compact = try @import("sys").environment.read(bool, "TF_LAB_WH_COMPACT_BANKS", false);
        const alias = try @import("sys").environment.read(bool, "TF_LAB_GU_SCALE_ALIAS", false);
        if (alias and (try @import("ffn_profile.zig").gateMode() != 2 or
            try @import("sys").environment.read(u64, "TF_LAB_FFN_PAIR_SCOPE", 0) != 2)) return error.BadWireFFNConfiguration;
        const alias_down = try @import("sys").environment.read(bool, "TF_LAB_DOWN_SCALE_ALIAS", false);
        if (alias_down and (!alias or !compact)) return error.BadWireFFNConfiguration;
        var invalid = try cuda.DeviceBuffer.alloc(e.d, 65 * 4);
        defer invalid.free();
        var bad_flags: [65]u32 = @splat(0);
        try invalid.upload(0, std.mem.sliceAsBytes(&bad_flags));
        var rejected: usize = 0;
        if (compact) {
            // Probe real native scales using the same encoder and range check as the published bank.
            // A single temporary is safe because every encode uses the same ordered stream.
            var probe = try cuda.DeviceBuffer.alloc(e.d, bank_bytes);
            defer probe.free();
            for (e.layers, 0..) |*layer, idx| {
                if (layer.mlp != .dense) return error.ByteHingeShape;
                const proj = &layer.mlp.dense.down;
                if (proj.* != .ql or proj.ql != .nvfp4) return error.ByteHingeShape;
                const w = &proj.ql.nvfp4;
                if (w.n != 5120 or w.npad != 5120 or w.k != 17408) return error.ByteHingeShape;
                try encodeBank(encode, e, w.scales, probe.ptr, invalid.ptr + (idx + 1) * 4);
            }
            try e.stream.synchronize();
            try invalid.download(0, std.mem.sliceAsBytes(&bad_flags));
            for (bad_flags[1..]) |bad| rejected += @intFromBool(bad != 0);
        }
        var validation: ?cuda.DeviceBuffer = if (alias) try cuda.DeviceBuffer.alloc(e.d, bank_bytes) else null;
        defer if (validation) |*v| v.free();
        const aliased_banks: usize = if (alias) 2 * e.layers.len else 0;
        const shared_down: usize = if (alias_down) e.layers.len - rejected else 0;
        var storage = try cuda.DeviceBuffer.alloc(e.d, @max(1, (e.layers.len * 3 - rejected - aliased_banks - shared_down) * bank_bytes));
        errdefer storage.free();
        var cursor: usize = 0;
        for (e.layers, 0..) |*layer, idx| {
            if (layer.mlp != .dense) return error.ByteHingeShape;
            const m = &layer.mlp.dense;
            inline for (.{ &m.gate, &m.up }) |proj| {
                if (proj.* != .ql or proj.ql != .nvfp4) return error.ByteHingeShape;
                const weight = &proj.ql.nvfp4;
                if (weight.npad != 17408 or !cuda.qmmf.Lane.pairEligible(16, weight.*, weight.*))
                    return error.ByteHingeShape;
                const ptr = if (validation) |v| v.ptr else storage.ptr + cursor;
                try encodeBank(encode, e, weight.scales, ptr, invalid.ptr);
                weight.wh_scale6 = if (alias) weight.scales else ptr;
                if (!alias) cursor += bank_bytes;
            }
            if (m.down != .ql or m.down.ql != .nvfp4) return error.ByteHingeShape;
            const w = &m.down.ql.nvfp4;
            if (w.n != 5120 or w.npad != 5120 or w.k != 17408) return error.ByteHingeShape;
            if (compact and bad_flags[idx + 1] != 0) {
                w.wh_scale6 = 0;
                continue;
            }
            if (alias_down) {
                // The capacity check above already validated the complete bank. The
                // canonical bytes stay in place until the first packed verification.
                w.wh_scale6 = w.scales;
                continue;
            }
            const ptr = storage.ptr + cursor;
            try encodeBank(encode, e, w.scales, ptr, invalid.ptr + (idx + 1) * 4);
            w.wh_scale6 = ptr;
            cursor += bank_bytes;
        }
        try e.stream.synchronize();
        try invalid.download(0, std.mem.sliceAsBytes(&bad_flags));
        if (bad_flags[0] != 0 or @max(1, cursor) != storage.len) return error.ByteHingeScaleFormat;
        var admitted: usize = 0;
        for (e.layers, 0..) |*layer, idx| {
            if (bad_flags[idx + 1] != 0) layer.mlp.dense.down.ql.nvfp4.wh_scale6 = 0 else admitted += 1;
        }
        std.log.info("ByteHinge DOWN exact scale banks={d}/64", .{admitted});
        if (compact) {
            if (admitted + rejected != e.layers.len) return error.ByteHingeScaleFormat;
            std.log.info("BYTEHINGE_ARENA stored={d} omitted={d} saved_bytes={d}", .{ cursor / bank_bytes, rejected, rejected * bank_bytes });
        }
        if (alias_down) std.log.info("BYTEHINGE_DOWN_SCALE_ALIAS banks={d} removed_bytes={d}", .{ shared_down, shared_down * bank_bytes });
        // Outside the wire route aliased banks contain the canonical 8-bit representation.
        // shape.gu_wire dispatches its own pair kernel when the 6-bit representation is live.
        lane.wh_fp4_pair = if (alias) null else consume;
        if (alias) std.log.info("BYTEHINGE_GU_SCALE_ALIAS banks={d} saved_bytes={d}", .{ aliased_banks, aliased_banks * bank_bytes });
        std.log.info("ByteHinge split6 ready: {d} scale banks, {d} encoded bytes, range checked", .{ e.layers.len * 2, cursor });
        return .{ .module = mod, .storage = storage, .down = down };
    }

    pub fn downIfEligible(self: *const State, e: anytype, w: cuda.qmmf.Weight, x: u64, y: u64, m: usize) !bool {
        // On the raw path the aliased address contains the 8-bit canonical scales.
        if (w.wh_scale6 != 0 and w.wh_scale6 == w.scales) {
            const wire = e.mo.?.gu_wire orelse return false;
            if (!wire.is_packed) return false;
        }
        return downWith(self.down, e, w, x, y, m);
    }

    pub fn downWith(kernel: cuda.Function, e: anytype, w: cuda.qmmf.Weight, x: u64, y: u64, m: usize) !bool {
        if (m == 0 or m > 16 or w.mode != .fp4 or w.n != 5120 or w.k != 17408 or w.npad != 5120 or w.wh_scale6 == 0 or w.act != 0) return false;
        const cfg = cuda.qmmf.planFor(m, w, e.mo.?.lane.clusters);
        if (!cfg.cluster or cfg.bm != 16 or cfg.sk != 4 or cfg.reduce or cfg.fused) return false;
        var a: cuda.Args = .{};
        inline for (.{ x, w.codes, w.wh_scale6, w.scale, y, @as(u64, 0) }) |v| a.add(v);
        inline for (.{ m, w.n, w.k, cfg.sk, w.npad, w.k, 1 }) |v| a.add(@as(i32, @intCast(v)));
        try cuda.launch.launch(kernel, .{ .grid = .{ .x = 80, .y = 1, .z = 4 }, .block = .{ .x = 128 }, .shared = cuda.qmmf.sharedBytes(.fp4, 16), .cluster = .{ .x = 1, .y = 1, .z = 4 } }, e.stream, &a);
        return true;
    }

    pub fn close(self: *State) void {
        self.storage.free();
        self.module.unload();
    }
};
