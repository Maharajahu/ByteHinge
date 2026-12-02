//! Interleave the NVFP4 gate/up banks for target verification. Both physical banks keep
//! their original addresses. All layout changes precede capture or replay on the target stream.
const std = @import("std");
const cuda = @import("cuda");
const Engine = @import("cuda_engine.zig").Engine;
const Weight = cuda.qmmf.Weight;
const codes_per_bank = 17408 * 5120 / 2;
const scales_per_bank = 17408 * 5120 / 16 * 3 / 4;
const scratch_size = 2 * (codes_per_bank + scales_per_bank);
const tiles = 272 * 80;

pub const Mode = enum { separate, interleaved };

fn launch(f: cuda.Function, stream: cuda.Stream, cfg: cuda.launch.Config, vals: anytype) !void {
    var args: cuda.Args = .{};
    inline for (vals) |v| args.add(v);
    try cuda.launch.launch(f, cfg, stream, &args);
}

pub const State = struct {
    module: cuda.Module,
    alias_module: ?cuda.Module,
    down_scale_module: ?cuda.Module,
    down_scale_codec: ?cuda.Function,
    scale_transforms: usize = 0,
    scratch_bytes: usize,
    one: cuda.Function,
    wide: cuda.Function,
    transform: cuda.Function,
    pair_scope: u64,
    down_transform: ?cuda.Function,
    narrow_module: ?cuda.Module,
    narrow_down: ?cuda.Function,
    scratch: ?cuda.DeviceBuffer,
    scratch_ptr: u64 = 0,
    borrow_requested: bool = false,
    first: cuda.Event,
    last: cuda.Event,
    mode: Mode,
    is_packed: bool = false,
    failed: bool = false,
    packs: usize = 0,
    restores: usize = 0,
    narrow_calls: usize = 0,
    wide_calls: usize = 0,
    verified: ?@import("wh_verified_ffn.zig").State = null,

    pub fn open(e: *const Engine, mode: Mode) !State {
        if (e.layers.len != 64 or e.g.hidden != 5120 or e.g.intermediate != 17408) return error.BadWireFFNGeometry;
        for (e.layers) |layer| {
            if (layer.mlp != .dense) return error.BadWireFFNGeometry;
            const m = layer.mlp.dense;
            if (m.gate != .ql or m.up != .ql or m.gate.ql != .nvfp4 or m.up.ql != .nvfp4) return error.BadWireFFNGeometry;
            const a = m.gate.ql.nvfp4;
            const b = m.up.ql.nvfp4;
            if (!cuda.qmmf.Lane.pairEligible(16, a, b) or a.npad != 17408 or b.npad != 17408 or
                a.wh_scale6 == 0 or b.wh_scale6 == 0 or a.codes == b.codes or a.wh_scale6 == b.wh_scale6) return error.BadWireFFNBanks;
        }
        const scope = try @import("sys").environment.read(u64, "TF_LAB_FFN_PAIR_SCOPE", 0);
        if (scope > 2 or (scope != 0 and mode != .interleaved)) return error.BadWireFFNConfiguration;
        if (scope != 0) for (e.layers) |layer| {
            const down = layer.mlp.dense.down;
            if (down != .ql or down.ql != .nvfp4 or down.ql.nvfp4.n != 5120 or
                down.ql.nvfp4.npad != 5120 or down.ql.nvfp4.k != 17408 or down.ql.nvfp4.act != 0)
                return error.BadWireFFNBanks;
        };
        const wide_image align(8) = @embedFile("ffn_pair.cubin").*;
        const narrow_image align(8) = @embedFile("down_narrow.cubin").*;
        const image align(8) = @embedFile("wh_gu_interleave.cubin").*;
        var mod = try cuda.Module.load(e.d, if (scope != 0) &wide_image else &image);
        errdefer mod.unload();
        const one = try mod.function(if (mode == .interleaved) "wh_gu_wire_m1" else "wh_gu_split_m1");
        const wide = try mod.function(if (mode == .interleaved) "wh_gu_wire_m16" else "wh_gu_split_m16");
        const alias = try @import("sys").environment.read(bool, "TF_LAB_GU_SCALE_ALIAS", false);
        if (alias and (scope != 2 or mode != .interleaved)) return error.BadWireFFNConfiguration;
        const alias_image align(8) = @embedFile("gate_up_alias.cubin").*;
        var alias_module: ?cuda.Module = if (alias) try cuda.Module.load(e.d, &alias_image) else null;
        errdefer if (alias_module) |*m| m.unload();
        const transform = if (alias_module) |m| try m.function("ffn_gu_alias") else try mod.function(if (scope != 0) "ffn_gu_pair_permute" else "wh_gu_permute");
        const alias_down = try @import("sys").environment.read(bool, "TF_LAB_DOWN_SCALE_ALIAS", false);
        if (alias_down and !alias) return error.BadWireFFNConfiguration;
        const scale_image align(8) = @embedFile("down_scale_codec.cubin").*;
        var down_scale_module: ?cuda.Module = if (alias_down) try cuda.Module.load(e.d, &scale_image) else null;
        errdefer if (down_scale_module) |*m| m.unload();
        const down_scale_codec = if (down_scale_module) |m| try m.function("cycle_down_scales") else null;
        const scratch_bytes: usize = if (alias) 2 * (codes_per_bank + scales_per_bank / 3 * 4) else scratch_size;
        const down_transform = if (scope == 2) try mod.function("pair_down_bank") else null;
        var narrow_mod: ?cuda.Module = if (scope == 2) try cuda.Module.load(e.d, &narrow_image) else null;
        errdefer if (narrow_mod) |*m| m.unload();
        const narrow_down = if (narrow_mod) |m| try m.function("paired_down_narrow") else null;
        var first = try cuda.Event.init(e.d, true);
        errdefer first.deinit();
        var last = try cuda.Event.init(e.d, true);
        errdefer last.deinit();
        const enable_verified = try @import("ffn_profile.zig").clusterEnabled();
        if (scope != 0 and !enable_verified) return error.BadWireFFNConfiguration;
        if (enable_verified and mode != .interleaved) return error.BadWireFFNConfiguration;
        var verified = if (enable_verified) try @import("wh_verified_ffn.zig").State.open(e.d) else null;
        errdefer if (verified) |*v| v.close();
        // The paired GATE/UP kernel receives four lookahead arguments after the scale factors.
        if (scope != 0 and !verified.?.prefetch_scales) return error.BadWireFFNConfiguration;
        // Physical scratch addresses are not assigned until after reserveParts.
        const borrow = mode == .interleaved and e.compact_scratch and
            e.prompt_expand.bytes(e.g.kv_heads) >= scratch_bytes and
            try @import("sys").environment.read(bool, "TF_LAB_FFN_BORROW_PREFILL", false);
        const scratch = if (mode == .interleaved and !borrow) try cuda.DeviceBuffer.alloc(e.d, scratch_bytes) else null;
        if (enable_verified) std.log.info("WH_FFN_CLUSTER armed M16 packed=octet_s4 raw=warp_s3", .{});
        std.log.info("WH_GU ready mode={s} layers=64 scratch={d} codes_per_bank={d}", .{ @tagName(mode), if (scratch != null) scratch_bytes else 0, codes_per_bank });
        return .{ .module = mod, .alias_module = alias_module, .down_scale_module = down_scale_module, .down_scale_codec = down_scale_codec, .scratch_bytes = scratch_bytes, .one = one, .wide = wide, .transform = transform, .pair_scope = scope, .down_transform = down_transform, .narrow_module = narrow_mod, .narrow_down = narrow_down, .first = first, .last = last, .scratch = scratch, .scratch_ptr = if (scratch) |b| b.ptr else 0, .borrow_requested = borrow, .mode = mode, .verified = verified };
    }

    pub fn bindScratch(self: *State, e: *const Engine) !void {
        if (!self.borrow_requested or self.scratch_ptr != 0) return;
        // The prompt rewrites expanded K/V from the persistent page cache for every
        // attention layer. The transition runs before the body on that same stream.
        // Any fallback DOWN runs after activation and uses only act and r.
        const round = @import("cuda_round.zig");
        const protected_end = @max(e.x + round.max_rows * e.g.hidden * 2, e.act + round.max_rows * e.g.intermediate * 2, e.logits + round.most_verify * e.g.vocab * 2);
        if (tailWorkspaceSize(e.arena.ptr, e.arena.len, e.prompt_expand.ptr, e.prompt_expand.bytes(e.g.kv_heads), protected_end, self.scratch_bytes)) |ptr| {
            self.scratch_ptr = ptr;
            std.log.info("WH_GU prefill tail scratch bytes={d}", .{self.scratch_bytes});
        } else {
            self.scratch = try cuda.DeviceBuffer.alloc(e.d, self.scratch_bytes);
            self.scratch_ptr = self.scratch.?.ptr;
        }
    }

    pub fn select(self: *State, e: *const Engine, need_packed: bool, live_rows: usize) !void {
        if (self.failed) return error.InterruptedWireFFNLayout;
        if (self.mode == .separate or self.is_packed == need_packed) return;
        // After a partial device-side transition, the engine must fail closed.
        errdefer self.failed = true;
        if (self.pair_scope != 0 and e.bf105 == null) return error.BadWireFFNConfiguration;
        const tmp = self.scratch_ptr;
        if (tmp == 0) return error.UnboundWireFFNScratch;
        try self.first.record(e.stream);
        for (e.layers) |layer| {
            const m = layer.mlp.dense;
            const a = m.gate.ql.nvfp4;
            const b = m.up.ql.nvfp4;
            try launch(self.transform, e.stream, .{ .grid = .{ .x = tiles }, .block = .{ .x = 256 } }, .{ a.codes, b.codes, a.wh_scale6, b.wh_scale6, tmp, @as(u32, @intFromBool(!need_packed)) });
            const publish_scales: usize = if (self.alias_module != null and !need_packed) scales_per_bank / 3 * 4 else scales_per_bank;
            inline for (.{ a.codes, b.codes, a.wh_scale6, b.wh_scale6 }, .{ 0, codes_per_bank, 2 * codes_per_bank, 2 * codes_per_bank + publish_scales }, .{ codes_per_bank, codes_per_bank, publish_scales, publish_scales }) |dst, offset, bytes| {
                try e.d.check(e.d.api.cuMemcpyDtoDAsync_v2(dst, tmp + offset, bytes, e.stream.handle), "FFN layout publish");
            }
            if (self.down_transform) |transform| {
                const down = m.down.ql.nvfp4;
                if (down.wh_scale6 != 0) {
                    try reorderDown(e, transform, down.codes, down.codes, !need_packed);
                    if (self.down_scale_codec) |codec| {
                        if (down.wh_scale6 != down.scales) return error.BadWireFFNBanks;
                        try cycleDownScales(e, codec, down.scales, tmp, !need_packed);
                        const bytes: usize = if (need_packed) scales_per_bank else scales_per_bank / 3 * 4;
                        try e.d.check(e.d.api.cuMemcpyDtoDAsync_v2(down.scales, tmp, bytes, e.stream.handle), "DOWN scale publish");
                        self.scale_transforms += 1;
                    }
                }
            }
        }
        if (need_packed and self.pair_scope == 0) if (self.verified) |*v| try v.preparePair(e);
        try self.last.record(e.stream);
        try e.stream.synchronize();
        const ms = try cuda.Event.elapsedMs(self.first, self.last);
        self.is_packed = need_packed;
        if (need_packed) self.packs += 1 else self.restores += 1;
        std.log.info("WH_GU switch packed={} live_rows={d} elapsed_ms={d:.4}", .{ need_packed, live_rows, ms });
    }

    fn cycleDownScales(e: *const Engine, k: cuda.Function, src: u64, dst: u64, restore: bool) !void {
        try launch(k, e.stream, .{ .grid = .{ .x = tiles * 32 / 256 }, .block = .{ .x = 256 } }, .{ src, dst, @as(u32, tiles), @as(u32, @intFromBool(restore)) });
    }

    fn reorderDown(e: *const Engine, transform: cuda.Function, src: u64, dst: u64, inverse: bool) !void {
        const vectors: u32 = codes_per_bank / 16;
        try launch(transform, e.stream, .{ .grid = .{ .x = vectors / 256 }, .block = .{ .x = 256 } }, .{ src, dst, vectors, @as(u32, @intFromBool(inverse)) });
    }

    // The original fallbacks consume canonical codes. Prefer the equivalent narrow
    // reader; if its geometry is ineligible, restore one bank into the shared scratch.
    pub fn fallbackDown(self: *State, e: *Engine, p: @import("cuda_engine.zig").Proj, x: u64, y: u64, rows: usize, prompt: bool) !void {
        if (self.pair_scope != 2 or !self.is_packed or p != .ql or p.ql != .nvfp4 or p.ql.nvfp4.wh_scale6 == 0)
            return e.projAgain(p, x, y, rows, prompt);
        var w = p.ql.nvfp4;
        if (!prompt and try @import("ffn_scales.zig").State.downWith(self.narrow_down.?, e, w, x, y, rows))
            return;
        if (self.scratch_ptr == 0) return error.UnboundWireFFNScratch;
        try reorderDown(e, self.down_transform.?, w.codes, self.scratch_ptr, true);
        if (self.down_scale_codec) |codec| {
            const raw = self.scratch_ptr + codes_per_bank;
            try cycleDownScales(e, codec, w.wh_scale6, raw, true);
            w.wh_scale6 = 0;
            w.scales = raw;
        }
        w.codes = self.scratch_ptr;
        return e.projAgain(.{ .ql = .{ .nvfp4 = w } }, x, y, rows, prompt);
    }

    pub fn submit(self: *State, e: *const Engine, a: Weight, b: Weight, input: u64, params: u64, rows: usize) !void {
        if (self.failed or self.is_packed != (self.mode == .interleaved) or (rows != 1 and rows != 16) or params == 0) return error.BadWireFFNDispatch;
        if (rows == 1) self.narrow_calls += 1 else self.wide_calls += 1;
        try launch(if (rows == 1) self.one else self.wide, e.stream, .{ .grid = .{ .x = 272 }, .block = .{ .x = 256 }, .shared = 26624 }, .{ input, a.codes, a.wh_scale6, b.codes, b.wh_scale6, e.gate, e.up, e.act, params, a.scale, b.scale });
    }

    pub fn deinit(self: *State) void {
        if (self.verified) |*v| v.close();
        std.log.info("WH_GU done mode={s} packs={d} restores={d} captured_m1={d} captured_m16={d}", .{ @tagName(self.mode), self.packs, self.restores, self.narrow_calls, self.wide_calls });
        if (self.scratch) |*s| s.free();
        self.first.deinit();
        self.last.deinit();
        if (self.narrow_module) |*m| m.unload();
        if (self.down_scale_module) |*m| {
            std.log.info("BYTEHINGE_DOWN_SCALE_TRANSITIONS banks={d}", .{self.scale_transforms});
            m.unload();
        }
        if (self.alias_module) |*m| m.unload();
        self.module.unload();
    }
};

pub fn tailWorkspace(arena: u64, capacity: usize, expand: u64, bytes: usize, protected_end: u64) ?u64 {
    return tailWorkspaceSize(arena, capacity, expand, bytes, protected_end, scratch_size);
}

fn tailWorkspaceSize(arena: u64, capacity: usize, expand: u64, bytes: usize, protected_end: u64, required: usize) ?u64 {
    if (arena == 0 or expand < arena or bytes < required or bytes > capacity) return null;
    if (expand - arena > capacity - bytes) return null;
    const end = std.math.add(u64, expand, bytes) catch return null;
    const ptr = end - required;
    return if (ptr >= protected_end and ptr % 256 == 0) ptr else null;
}
