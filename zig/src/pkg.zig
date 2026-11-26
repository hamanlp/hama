//! Loader for the flat `.hama` weight package produced by tools/convert_onnx.py.
//!
//! Format (little-endian):
//!   magic[6]="HAMAPK", version:u8, kind:u8, tensor_count:u32,
//!   table: { name_len:u16, name[name_len], dtype:u8, rank:u8, dims:u32*rank,
//!            offset:u64, nbytes:u64 } * tensor_count,
//!   pad to 16 bytes, then the data blob (each tensor 16-byte aligned).
//!
//! The package bytes are *borrowed* (the caller keeps them alive). Weight
//! lookups copy/upcast into aligned f32 (or i64) working buffers, which both
//! sidesteps alignment hazards and gives kernels contiguous arrays. Upcasting
//! f16->f32 at load is lossless, so it preserves the graph's fp16-rounded
//! weight values exactly.

const std = @import("std");
const f16u = @import("f16.zig");

pub const DType = enum(u8) {
    f32 = 0,
    f16 = 1,
    i64 = 2,
    i32 = 3,
    u8 = 4,
    i8 = 5,
    q4_g32 = 6,
};

/// Packed weight matrix kept in native quantized format (INT8 / Q4_G32) in RAM
/// for zero-expansion memory footprint and fused SIMD dot products.
pub const LinearWeight = union(enum) {
    f32: []f32,
    i8: struct { data: []i8, scales: []f32 },
    q4_g32: struct { packed_data: []u8, scales: []f32 },

    pub fn deinit(self: LinearWeight, allocator: std.mem.Allocator) void {
        switch (self) {
            .f32 => |w| allocator.free(w),
            .i8 => |w| {
                allocator.free(w.data);
                allocator.free(w.scales);
            },
            .q4_g32 => |w| {
                allocator.free(w.packed_data);
                allocator.free(w.scales);
            },
        }
    }

    pub fn byteSize(self: LinearWeight) usize {
        return switch (self) {
            .f32 => |w| w.len * @sizeOf(f32),
            .i8 => |w| w.data.len + w.scales.len * @sizeOf(f32),
            .q4_g32 => |w| w.packed_data.len + w.scales.len * @sizeOf(f32),
        };
    }
};

pub const Tensor = struct {
    name: []const u8,
    dtype: DType,
    dims: []const u32,
    bytes: []const u8,

    pub fn numel(self: Tensor) !usize {
        var n: usize = 1;
        for (self.dims) |d| {
            n = std.math.mul(usize, n, @as(usize, d)) catch return error.Overflow;
        }
        return n;
    }
};

pub const Package = struct {
    bytes: []const u8,
    version: u8,
    kind: u8,
    tensors: []Tensor,
    dims_pool: []u32,
    arena: std.mem.Allocator,

    pub fn deinit(self: *Package) void {
        self.arena.free(self.tensors);
        self.arena.free(self.dims_pool);
        self.* = undefined;
    }

    pub fn find(self: *const Package, name: []const u8) ?*const Tensor {
        for (self.tensors) |*t| {
            if (std.mem.eql(u8, t.name, name)) return t;
        }
        return null;
    }

    pub fn must(self: *const Package, name: []const u8) !*const Tensor {
        return self.find(name) orelse error.TensorNotFound;
    }

    /// Allocate an aligned f32 array and fill it from a f32, f16, or per-channel
    /// symmetric i8 tensor (with companion `<name>.__scale` f32 vector).
    pub fn getF32(self: *const Package, allocator: std.mem.Allocator, name: []const u8) ![]f32 {
        const t = try self.must(name);
        const n = try t.numel();
        switch (t.dtype) {
            .f32 => if (t.bytes.len < (std.math.mul(usize, n, 4) catch return error.Overflow)) return error.Truncated,
            .f16 => if (t.bytes.len < (std.math.mul(usize, n, 2) catch return error.Overflow)) return error.Truncated,
            .i8 => if (t.bytes.len < n) return error.Truncated,
            .q4_g32 => if (t.bytes.len < (n + 1) / 2) return error.Truncated,
            else => return error.NotFloatTensor,
        }
        const out = try allocator.alloc(f32, n);
        errdefer allocator.free(out);
        switch (t.dtype) {
            .f32 => {
                var i: usize = 0;
                while (i < n) : (i += 1) {
                    const bits = std.mem.readInt(u32, t.bytes[i * 4 ..][0..4], .little);
                    out[i] = @bitCast(bits);
                }
            },
            .f16 => {
                var i: usize = 0;
                while (i < n) : (i += 1) {
                    const bits = std.mem.readInt(u16, t.bytes[i * 2 ..][0..2], .little);
                    out[i] = f16u.fromBits(bits);
                }
            },
            .i8 => {
                var sname_buf: [256]u8 = undefined;
                const sname = try std.fmt.bufPrint(&sname_buf, "{s}.__scale", .{name});
                const scales = try self.getF32(allocator, sname);
                defer allocator.free(scales);
                const out_ch: usize = if (t.dims.len > 0) @intCast(t.dims[0]) else 1;
                if (scales.len != out_ch or out_ch == 0 or (n % out_ch) != 0) return error.BadScaleShape;
                const stride = n / out_ch;
                var c: usize = 0;
                while (c < out_ch) : (c += 1) {
                    const sc = scales[c];
                    const base = c * stride;
                    var j: usize = 0;
                    while (j < stride) : (j += 1) {
                        const q: i8 = @bitCast(t.bytes[base + j]);
                        out[base + j] = @as(f32, @floatFromInt(q)) * sc;
                    }
                }
            },
            .q4_g32 => {
                var sname_buf: [256]u8 = undefined;
                const sname = try std.fmt.bufPrint(&sname_buf, "{s}.__scale", .{name});
                const scales = try self.getF32(allocator, sname);
                defer allocator.free(scales);
                const expected_groups = (n + 31) / 32;
                if (scales.len != expected_groups) return error.BadScaleShape;
                var i: usize = 0;
                while (i < n) : (i += 1) {
                    const byte = t.bytes[i / 2];
                    const raw_nib: u8 = if ((i & 1) == 0) (byte & 0x0F) else (byte >> 4);
                    const q: i8 = if (raw_nib >= 8) @as(i8, @intCast(raw_nib)) - 16 else @as(i8, @intCast(raw_nib));
                    out[i] = @as(f32, @floatFromInt(q)) * scales[i / 32];
                }
            },
            else => unreachable,
        }
        return out;
    }

    /// Load a 2D/pointwise weight tensor keeping INT8 (`i8`) and Group-32 INT4 (`q4_g32`)
    /// weights packed in RAM instead of expanding to FP32 (cuts RAM 4x-6x).
    pub fn getLinearWeight(self: *const Package, allocator: std.mem.Allocator, name: []const u8) !LinearWeight {
        const t = try self.must(name);
        const n = try t.numel();
        switch (t.dtype) {
            .i8 => {
                if (t.bytes.len < n) return error.Truncated;
                var sname_buf: [256]u8 = undefined;
                const sname = try std.fmt.bufPrint(&sname_buf, "{s}.__scale", .{name});
                const scales = try self.getF32(allocator, sname);
                errdefer allocator.free(scales);
                const out_ch: usize = if (t.dims.len > 0) @intCast(t.dims[0]) else 1;
                if (scales.len != out_ch or out_ch == 0 or (n % out_ch) != 0) return error.BadScaleShape;
                const data = try allocator.alloc(i8, n);
                @memcpy(@as([]u8, @ptrCast(data)), t.bytes[0..n]);
                return .{ .i8 = .{ .data = data, .scales = scales } };
            },
            .q4_g32 => {
                const packed_len = (n + 1) / 2;
                if (t.bytes.len < packed_len) return error.Truncated;
                var sname_buf: [256]u8 = undefined;
                const sname = try std.fmt.bufPrint(&sname_buf, "{s}.__scale", .{name});
                const scales = try self.getF32(allocator, sname);
                errdefer allocator.free(scales);
                const expected_groups = (n + 31) / 32;
                if (scales.len != expected_groups) return error.BadScaleShape;
                const packed_data = try allocator.dupe(u8, t.bytes[0..packed_len]);
                return .{ .q4_g32 = .{ .packed_data = packed_data, .scales = scales } };
            },
            else => return .{ .f32 = try self.getF32(allocator, name) },
        }
    }

    pub fn getBytes(self: *const Package, name: []const u8) ![]const u8 {
        const t = try self.must(name);
        return t.bytes;
    }

    pub fn getI64(self: *const Package, allocator: std.mem.Allocator, name: []const u8) ![]i64 {
        const t = try self.must(name);
        if (t.dtype != .i64) return error.NotI64Tensor;
        const n = try t.numel();
        const needed = std.math.mul(usize, n, 8) catch return error.Overflow;
        if (t.bytes.len < needed) return error.Truncated;
        const out = try allocator.alloc(i64, n);
        errdefer allocator.free(out);
        var i: usize = 0;
        while (i < n) : (i += 1) {
            out[i] = @bitCast(std.mem.readInt(u64, t.bytes[i * 8 ..][0..8], .little));
        }
        return out;
    }
};

pub fn parse(allocator: std.mem.Allocator, bytes: []const u8) !Package {
    if (bytes.len < 12) return error.Truncated;
    if (!std.mem.eql(u8, bytes[0..6], "HAMAPK")) return error.BadMagic;
    const version = bytes[6];
    const kind = bytes[7];
    const count = std.mem.readInt(u32, bytes[8..12], .little);

    var tensors = try allocator.alloc(Tensor, count);
    errdefer allocator.free(tensors);

    // First pass over the table to count total dims, so we can pool them.
    var cur: usize = 12;
    var total_dims: usize = 0;
    {
        var i: usize = 0;
        var c = cur;
        while (i < count) : (i += 1) {
            if (c + 2 > bytes.len) return error.Truncated;
            const name_len = std.mem.readInt(u16, bytes[c..][0..2], .little);
            c += 2 + name_len;
            if (c + 2 > bytes.len) return error.Truncated;
            const rank = bytes[c + 1];
            c += 2; // dtype + rank
            total_dims += rank;
            c += @as(usize, rank) * 4; // dims
            c += 16; // offset + nbytes
        }
    }
    var dims_pool = try allocator.alloc(u32, total_dims);
    errdefer allocator.free(dims_pool);

    const data_start = align16(cur_after_table(bytes, cur, count) catch return error.Truncated);

    var dims_cursor: usize = 0;
    var ti: usize = 0;
    while (ti < count) : (ti += 1) {
        const name_len = std.mem.readInt(u16, bytes[cur..][0..2], .little);
        cur += 2;
        const name = bytes[cur .. cur + name_len];
        cur += name_len;
        if (bytes[cur] > 6) return error.UnsupportedDType;
        const dtype: DType = @enumFromInt(bytes[cur]);
        const rank = bytes[cur + 1];
        cur += 2;
        const dims = dims_pool[dims_cursor .. dims_cursor + rank];
        var d: usize = 0;
        while (d < rank) : (d += 1) {
            dims[d] = std.mem.readInt(u32, bytes[cur..][0..4], .little);
            cur += 4;
        }
        dims_cursor += rank;
        const offset = std.math.cast(usize, std.mem.readInt(u64, bytes[cur..][0..8], .little)) orelse return error.Overflow;
        cur += 8;
        const nbytes = std.math.cast(usize, std.mem.readInt(u64, bytes[cur..][0..8], .little)) orelse return error.Overflow;
        cur += 8;
        const begin = std.math.add(usize, data_start, offset) catch return error.Overflow;
        const end = std.math.add(usize, begin, nbytes) catch return error.Overflow;
        if (end > bytes.len) return error.Truncated;
        tensors[ti] = .{
            .name = name,
            .dtype = dtype,
            .dims = dims,
            .bytes = bytes[begin .. begin + nbytes],
        };
    }

    return .{
        .bytes = bytes,
        .version = version,
        .kind = kind,
        .tensors = tensors,
        .dims_pool = dims_pool,
        .arena = allocator,
    };
}

inline fn align16(n: usize) usize {
    return (n + 15) & ~@as(usize, 15);
}

/// Walk the table to find where it ends (start of padding before the blob).
fn cur_after_table(bytes: []const u8, start: usize, count: u32) !usize {
    var c = start;
    var i: usize = 0;
    while (i < count) : (i += 1) {
        if (c + 2 > bytes.len) return error.Truncated;
        const name_len = std.mem.readInt(u16, bytes[c..][0..2], .little);
        c += 2 + name_len;
        if (c + 2 > bytes.len) return error.Truncated;
        const rank = bytes[c + 1];
        c += 2 + @as(usize, rank) * 4 + 16;
    }
    return c;
}

// --------------------------------------------------------------------------- //
test "parse real encoder.hama package" {
    const data = @embedFile("hama_encoder");
    var pkg = try parse(std.testing.allocator, data);
    defer pkg.deinit();

    try std.testing.expectEqual(@as(u8, 1), pkg.version);
    try std.testing.expectEqual(@as(u8, 0), pkg.kind);
    try std.testing.expectEqual(@as(usize, 17), pkg.tensors.len);

    const emb = try pkg.must("model.encoder_embedding.weight");
    try std.testing.expectEqual(DType.f16, emb.dtype);
    try std.testing.expectEqual(@as(usize, 2), emb.dims.len);
    try std.testing.expectEqual(@as(u32, 19750), emb.dims[0]);
    try std.testing.expectEqual(@as(u32, 80), emb.dims[1]);

    // upcast a slice and sanity check it is finite
    const row = try pkg.getF32(std.testing.allocator, "model.bridge.weight");
    defer std.testing.allocator.free(row);
    try std.testing.expectEqual(@as(usize, 96 * 192), row.len);
    for (row) |v| try std.testing.expect(std.math.isFinite(v));
}
