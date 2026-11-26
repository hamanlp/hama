//! Dense matmul / linear kernels. All accumulation is in f32 (matching ORT CPU
//! MLAS). Callers round activations to f16 at the graph's cast boundaries before
//! invoking these, so products of f16-valued operands are exact in f32.

const std = @import("std");
const pkg = @import("../pkg.zig");

/// Vectorized dot product of two contiguous f32 slices (length n). Uses explicit
/// SIMD so it stays fast even under ReleaseSmall and wasm `simd128`; the dominant
/// cost in the projection/logits matmuls.
pub inline fn dot(a: []const f32, b: []const f32, n: usize) f32 {
    const W = 16;
    const Vec = @Vector(W, f32);
    var acc: Vec = @splat(0);
    var p: usize = 0;
    while (p + W <= n) : (p += W) {
        const av: Vec = a[p..][0..W].*;
        const bv: Vec = b[p..][0..W].*;
        acc += av * bv;
    }
    var s: f32 = @reduce(.Add, acc);
    while (p < n) : (p += 1) s += a[p] * b[p];
    return s;
}

/// Vectorized `dst[0..n] += alpha * src[0..n]` (critical under WASM ReleaseSmall).
pub inline fn axpy(dst: []f32, alpha: f32, src: []const f32, n: usize) void {
    const W = 8;
    const Vec = @Vector(W, f32);
    const av: Vec = @splat(alpha);
    var p: usize = 0;
    while (p + W <= n) : (p += W) {
        const dv: Vec = dst[p..][0..W].*;
        const sv: Vec = src[p..][0..W].*;
        dst[p..][0..W].* = dv + av * sv;
    }
    while (p < n) : (p += 1) dst[p] += alpha * src[p];
}

/// C[m,n] = A[m,k] @ B[k,n]  (all row-major). out.len == m*n.
pub fn matmul(out: []f32, a: []const f32, b: []const f32, m: usize, k: usize, n: usize) void {
    std.debug.assert(a.len == m * k and b.len == k * n and out.len == m * n);
    var i: usize = 0;
    while (i < m) : (i += 1) {
        const arow = a[i * k ..][0..k];
        const crow = out[i * n ..][0..n];
        @memset(crow, 0);
        var p: usize = 0;
        while (p < k) : (p += 1) {
            axpy(crow, arow[p], b[p * n ..][0..n], n);
        }
    }
}

/// y[m,n] = x[m,k] @ W[n,k]^T + bias[n]   (PyTorch/ONNX Linear; W row-major [n,k]).
/// 4-frame tiled SIMD (`W=4` = 1 native 128-bit reg per accumulator, zero register spilling).
pub fn linear(out: []f32, x: []const f32, w: []const f32, bias: ?[]const f32, m: usize, k: usize, n: usize) void {
    std.debug.assert(x.len == m * k and w.len == n * k and out.len == m * n);
    const W = 4;
    const Vec = @Vector(W, f32);
    var i: usize = 0;
    while (i + 4 <= m) : (i += 4) {
        const x0 = x[(i + 0) * k ..][0..k];
        const x1 = x[(i + 1) * k ..][0..k];
        const x2 = x[(i + 2) * k ..][0..k];
        const x3 = x[(i + 3) * k ..][0..k];
        const o0 = out[(i + 0) * n ..][0..n];
        const o1 = out[(i + 1) * n ..][0..n];
        const o2 = out[(i + 2) * n ..][0..n];
        const o3 = out[(i + 3) * n ..][0..n];
        var j: usize = 0;
        while (j < n) : (j += 1) {
            const wr = w[j * k ..][0..k];
            var a0: Vec = @splat(0);
            var a1: Vec = @splat(0);
            var a2: Vec = @splat(0);
            var a3: Vec = @splat(0);
            var p: usize = 0;
            while (p + W <= k) : (p += W) {
                const wf: Vec = wr[p..][0..W].*;
                a0 += @as(Vec, x0[p..][0..W].*) * wf;
                a1 += @as(Vec, x1[p..][0..W].*) * wf;
                a2 += @as(Vec, x2[p..][0..W].*) * wf;
                a3 += @as(Vec, x3[p..][0..W].*) * wf;
            }
            var s0: f32 = @reduce(.Add, a0);
            var s1: f32 = @reduce(.Add, a1);
            var s2: f32 = @reduce(.Add, a2);
            var s3: f32 = @reduce(.Add, a3);
            while (p < k) : (p += 1) {
                const wf = wr[p];
                s0 += x0[p] * wf;
                s1 += x1[p] * wf;
                s2 += x2[p] * wf;
                s3 += x3[p] * wf;
            }
            const bv: f32 = if (bias) |bb| bb[j] else 0;
            o0[j] = s0 + bv;
            o1[j] = s1 + bv;
            o2[j] = s2 + bv;
            o3[j] = s3 + bv;
        }
    }
    while (i < m) : (i += 1) {
        const xrow = x[i * k ..][0..k];
        const orow = out[i * n ..][0..n];
        var j: usize = 0;
        while (j < n) : (j += 1) {
            const acc = dot(xrow, w[j * k ..][0..k], k);
            orow[j] = if (bias) |bb| acc + bb[j] else acc;
        }
    }
}

/// Fused per-channel symmetric INT8 linear (`y[m,n] = x[m,k] @ (W_i8[n,k] * scales[n])^T + bias[n]`).
/// Uses 4-frame tiled `W=4` SIMD (1 v128 register per accumulator -> zero spilling on ARM64 & WASM,
/// zero scalar tail on any multiple-of-4 `d_model`, 4x lower weight RAM, and faster than FP32).
pub fn linearI8(
    out: []f32,
    x: []const f32,
    w: []const i8,
    scales: []const f32,
    bias: ?[]const f32,
    m: usize,
    k: usize,
    n: usize,
) void {
    std.debug.assert(x.len == m * k and w.len == n * k and scales.len == n and out.len == m * n);
    const W = 4;
    const VecF = @Vector(W, f32);
    const VecI = @Vector(W, i8);

    var i: usize = 0;
    while (i + 4 <= m) : (i += 4) {
        const x0 = x[(i + 0) * k ..][0..k];
        const x1 = x[(i + 1) * k ..][0..k];
        const x2 = x[(i + 2) * k ..][0..k];
        const x3 = x[(i + 3) * k ..][0..k];
        const o0 = out[(i + 0) * n ..][0..n];
        const o1 = out[(i + 1) * n ..][0..n];
        const o2 = out[(i + 2) * n ..][0..n];
        const o3 = out[(i + 3) * n ..][0..n];

        var j: usize = 0;
        while (j < n) : (j += 1) {
            const wrow = w[j * k ..][0..k];
            var a0: VecF = @splat(0);
            var a1: VecF = @splat(0);
            var a2: VecF = @splat(0);
            var a3: VecF = @splat(0);
            var p: usize = 0;
            while (p + W <= k) : (p += W) {
                const wi: VecI = wrow[p..][0..W].*;
                const wf: VecF = @floatFromInt(wi);
                a0 += @as(VecF, x0[p..][0..W].*) * wf;
                a1 += @as(VecF, x1[p..][0..W].*) * wf;
                a2 += @as(VecF, x2[p..][0..W].*) * wf;
                a3 += @as(VecF, x3[p..][0..W].*) * wf;
            }
            var s0: f32 = @reduce(.Add, a0);
            var s1: f32 = @reduce(.Add, a1);
            var s2: f32 = @reduce(.Add, a2);
            var s3: f32 = @reduce(.Add, a3);
            while (p < k) : (p += 1) {
                const wf: f32 = @floatFromInt(wrow[p]);
                s0 += x0[p] * wf;
                s1 += x1[p] * wf;
                s2 += x2[p] * wf;
                s3 += x3[p] * wf;
            }
            const sc = scales[j];
            const b_val: f32 = if (bias) |bb| bb[j] else 0;
            o0[j] = s0 * sc + b_val;
            o1[j] = s1 * sc + b_val;
            o2[j] = s2 * sc + b_val;
            o3[j] = s3 * sc + b_val;
        }
    }

    while (i < m) : (i += 1) {
        const xrow = x[i * k ..][0..k];
        const orow = out[i * n ..][0..n];
        var j: usize = 0;
        while (j < n) : (j += 1) {
            const wrow = w[j * k ..][0..k];
            var acc: VecF = @splat(0);
            var p: usize = 0;
            while (p + W <= k) : (p += W) {
                const wi: VecI = wrow[p..][0..W].*;
                const wf: VecF = @floatFromInt(wi);
                acc += @as(VecF, xrow[p..][0..W].*) * wf;
            }
            var s: f32 = @reduce(.Add, acc);
            while (p < k) : (p += 1) {
                s += xrow[p] * @as(f32, @floatFromInt(wrow[p]));
            }
            const v = s * scales[j];
            orow[j] = if (bias) |bb| v + bb[j] else v;
        }
    }
}

/// Fused Group-32 INT4 (`q4_g32`) linear (`y[m,n] = x[m,k] @ deq(W_q4[n,k])^T + bias[n]`).
/// Register-pressure-optimal 4-lane (`f32x4`) SIMD dequant path when `k % 32 == 0` with 4-frame reuse
/// (zero spilling on ARM64 NEON & WASM simd128), plus exact bit-identical fallback for unaligned `k`.
pub fn linearQ4G32(
    out: []f32,
    x: []const f32,
    packed_data: []const u8,
    scales: []const f32,
    bias: ?[]const f32,
    m: usize,
    k: usize,
    n: usize,
) void {
    std.debug.assert(x.len == m * k and out.len == m * n);
    if ((k & 31) == 0) {
        const VecU8 = @Vector(4, u8);
        const VecI8 = @Vector(4, i8);
        const VecF = @Vector(4, f32);
        const sh4: @Vector(4, u3) = @splat(4);
        const even_mask = [4]i32{ 0, 2, -1, -3 };
        const odd_mask = [4]i32{ 1, 3, -2, -4 };
        const groups_per_row = k / 32;

        var i: usize = 0;
        while (i + 4 <= m) : (i += 4) {
            const x0 = x[(i + 0) * k ..][0..k];
            const x1 = x[(i + 1) * k ..][0..k];
            const x2 = x[(i + 2) * k ..][0..k];
            const x3 = x[(i + 3) * k ..][0..k];
            const o0 = out[(i + 0) * n ..][0..n];
            const o1 = out[(i + 1) * n ..][0..n];
            const o2 = out[(i + 2) * n ..][0..n];
            const o3 = out[(i + 3) * n ..][0..n];

            var j: usize = 0;
            while (j < n) : (j += 1) {
                const g_base = j * groups_per_row;
                var a0: VecF = @splat(0);
                var a1: VecF = @splat(0);
                var a2: VecF = @splat(0);
                var a3: VecF = @splat(0);

                var g: usize = 0;
                while (g < groups_per_row) : (g += 1) {
                    const sc_v: VecF = @splat(scales[g_base + g]);
                    const g_byte = (g_base + g) * 16;
                    const g_elem = g * 32;
                    // Process 32 weights as 4 x (4 bytes = 8 weights) using 1 v128 reg per accumulator
                    inline for (0..4) |sub| {
                        const raw: VecU8 = packed_data[g_byte + sub * 4 ..][0..4].*;
                        const lo_i8: VecI8 = @as(VecI8, @bitCast(raw << sh4)) >> sh4;
                        const hi_i8: VecI8 = @as(VecI8, @bitCast(raw)) >> sh4;
                        const lo_w: VecF = @as(VecF, @floatFromInt(lo_i8)) * sc_v;
                        const hi_w: VecF = @as(VecF, @floatFromInt(hi_i8)) * sc_v;
                        const p = g_elem + sub * 8;
                        inline for (.{ .{ x0, &a0 }, .{ x1, &a1 }, .{ x2, &a2 }, .{ x3, &a3 } }) |pair| {
                            const xr = pair[0];
                            const xa: VecF = xr[p..][0..4].*;
                            const xb: VecF = xr[p + 4 ..][0..4].*;
                            const xe = @shuffle(f32, xa, xb, even_mask);
                            const xo = @shuffle(f32, xa, xb, odd_mask);
                            pair[1].* += xe * lo_w + xo * hi_w;
                        }
                    }
                }
                const b_val: f32 = if (bias) |bb| bb[j] else 0;
                o0[j] = @reduce(.Add, a0) + b_val;
                o1[j] = @reduce(.Add, a1) + b_val;
                o2[j] = @reduce(.Add, a2) + b_val;
                o3[j] = @reduce(.Add, a3) + b_val;
            }
        }

        while (i < m) : (i += 1) {
            const xr = x[i * k ..][0..k];
            const orow = out[i * n ..][0..n];
            var j: usize = 0;
            while (j < n) : (j += 1) {
                const g_base = j * groups_per_row;
                var acc: VecF = @splat(0);
                var g: usize = 0;
                while (g < groups_per_row) : (g += 1) {
                    const sc_v: VecF = @splat(scales[g_base + g]);
                    const g_byte = (g_base + g) * 16;
                    const g_elem = g * 32;
                    inline for (0..4) |sub| {
                        const raw: VecU8 = packed_data[g_byte + sub * 4 ..][0..4].*;
                        const lo_i8: VecI8 = @as(VecI8, @bitCast(raw << sh4)) >> sh4;
                        const hi_i8: VecI8 = @as(VecI8, @bitCast(raw)) >> sh4;
                        const p = g_elem + sub * 8;
                        const xa: VecF = xr[p..][0..4].*;
                        const xb: VecF = xr[p + 4 ..][0..4].*;
                        const xe = @shuffle(f32, xa, xb, even_mask);
                        const xo = @shuffle(f32, xa, xb, odd_mask);
                        acc += (xe * @as(VecF, @floatFromInt(lo_i8)) + xo * @as(VecF, @floatFromInt(hi_i8))) * sc_v;
                    }
                }
                const s = @reduce(.Add, acc);
                orow[j] = if (bias) |bb| s + bb[j] else s;
            }
        }
        return;
    }

    // Exact unaligned fallback for `k % 32 != 0` (e.g. d_model = 152, 120, 88), 4-frame tiled
    var i: usize = 0;
    while (i + 4 <= m) : (i += 4) {
        const x0 = x[(i + 0) * k ..][0..k];
        const x1 = x[(i + 1) * k ..][0..k];
        const x2 = x[(i + 2) * k ..][0..k];
        const x3 = x[(i + 3) * k ..][0..k];
        const o0 = out[(i + 0) * n ..][0..n];
        const o1 = out[(i + 1) * n ..][0..n];
        const o2 = out[(i + 2) * n ..][0..n];
        const o3 = out[(i + 3) * n ..][0..n];

        var j: usize = 0;
        while (j < n) : (j += 1) {
            const row_base = j * k;
            var s0: f32 = 0;
            var s1: f32 = 0;
            var s2: f32 = 0;
            var s3: f32 = 0;
            var p: usize = 0;
            while (p < k) {
                const elem = row_base + p;
                const grp = elem / 32;
                const grp_end = @min(k, p + (32 - (elem & 31)));
                var g0: f32 = 0;
                var g1: f32 = 0;
                var g2: f32 = 0;
                var g3: f32 = 0;
                while (p < grp_end) : (p += 1) {
                    const idx = row_base + p;
                    const byte = packed_data[idx / 2];
                    const q: i8 = if ((idx & 1) == 0)
                        (@as(i8, @bitCast(byte << 4)) >> 4)
                    else
                        (@as(i8, @bitCast(byte)) >> 4);
                    const qf: f32 = @floatFromInt(q);
                    g0 += x0[p] * qf;
                    g1 += x1[p] * qf;
                    g2 += x2[p] * qf;
                    g3 += x3[p] * qf;
                }
                const sc = scales[grp];
                s0 += g0 * sc;
                s1 += g1 * sc;
                s2 += g2 * sc;
                s3 += g3 * sc;
            }
            const b_val: f32 = if (bias) |bb| bb[j] else 0;
            o0[j] = s0 + b_val;
            o1[j] = s1 + b_val;
            o2[j] = s2 + b_val;
            o3[j] = s3 + b_val;
        }
    }

    while (i < m) : (i += 1) {
        const xr = x[i * k ..][0..k];
        const orow = out[i * n ..][0..n];
        var j: usize = 0;
        while (j < n) : (j += 1) {
            const row_base = j * k;
            var s: f32 = 0;
            var p: usize = 0;
            while (p < k) {
                const elem = row_base + p;
                const grp = elem / 32;
                const grp_end = @min(k, p + (32 - (elem & 31)));
                var gacc: f32 = 0;
                while (p < grp_end) : (p += 1) {
                    const idx = row_base + p;
                    const byte = packed_data[idx / 2];
                    const q: i8 = if ((idx & 1) == 0)
                        (@as(i8, @bitCast(byte << 4)) >> 4)
                    else
                        (@as(i8, @bitCast(byte)) >> 4);
                    gacc += xr[p] * @as(f32, @floatFromInt(q));
                }
                s += gacc * scales[grp];
            }
            orow[j] = if (bias) |bb| s + bb[j] else s;
        }
    }
}

/// Dispatch linear across FP32, packed INT8, or packed Q4_G32 weights.
pub fn linearWeight(
    out: []f32,
    x: []const f32,
    w: pkg.LinearWeight,
    bias: ?[]const f32,
    m: usize,
    k: usize,
    n: usize,
) void {
    switch (w) {
        .f32 => |wf| linear(out, x, wf, bias, m, k, n),
        .i8 => |wi| linearI8(out, x, wi.data, wi.scales, bias, m, k, n),
        .q4_g32 => |wq| linearQ4G32(out, x, wq.packed_data, wq.scales, bias, m, k, n),
    }
}

/// General matmul with optional transpose of B: if trans_b, B is [n,k] and
/// C[m,n] = A[m,k] @ B^T; else B is [k,n] and C = A @ B. alpha/beta + optional
/// C add (broadcast row vector of length n) cover ONNX Gemm.
pub fn gemm(
    out: []f32,
    a: []const f32,
    b: []const f32,
    c: ?[]const f32,
    m: usize,
    k: usize,
    n: usize,
    trans_b: bool,
    alpha: f32,
    beta: f32,
) void {
    var i: usize = 0;
    while (i < m) : (i += 1) {
        const arow = a[i * k ..][0..k];
        const orow = out[i * n ..][0..n];
        var j: usize = 0;
        while (j < n) : (j += 1) {
            var acc: f32 = 0;
            if (trans_b) {
                acc = dot(arow, b[j * k ..][0..k], k);
            } else {
                var p: usize = 0;
                while (p < k) : (p += 1) acc += arow[p] * b[p * n + j];
            }
            acc *= alpha;
            if (c) |cc| acc += beta * cc[j];
            orow[j] = acc;
        }
    }
}

const t = std.testing;

test "matmul 2x3 @ 3x2" {
    const a = [_]f32{ 1, 2, 3, 4, 5, 6 };
    const b = [_]f32{ 7, 8, 9, 10, 11, 12 };
    var out: [4]f32 = undefined;
    matmul(&out, &a, &b, 2, 3, 2);
    try t.expectEqualSlices(f32, &[_]f32{ 58, 64, 139, 154 }, &out);
}

test "linear with bias" {
    // x[1,3] @ W[2,3]^T + b[2]
    const x = [_]f32{ 1, 2, 3 };
    const w = [_]f32{ 1, 0, -1, 2, 2, 2 }; // row0=[1,0,-1], row1=[2,2,2]
    const bias = [_]f32{ 0.5, -1 };
    var out: [2]f32 = undefined;
    linear(&out, &x, &w, &bias, 1, 3, 2);
    // y0 = (1*1+2*0+3*-1)+0.5 = -2+0.5 = -1.5 ; y1 = (2+4+6)-1 = 11
    try t.expectEqualSlices(f32, &[_]f32{ -1.5, 11 }, &out);
}

test "gemm trans_b matches linear" {
    const x = [_]f32{ 1, 2, 3, 4, 5, 6 };
    const w = [_]f32{ 1, 0, -1, 2, 2, 2 };
    var g: [4]f32 = undefined;
    gemm(&g, &x, &w, null, 2, 3, 2, true, 1.0, 0.0);
    var l: [4]f32 = undefined;
    linear(&l, &x, &w, null, 2, 3, 2);
    try t.expectEqualSlices(f32, &l, &g);
}

test "linearI8 matches dequantized f32 linear (tiled + tail)" {
    const m: usize = 7;
    const k: usize = 37;
    const n: usize = 5;
    var x: [m * k]f32 = undefined;
    for (&x, 0..) |*v, idx| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(idx % 13)) - 6)) * 0.17;
    var w_i8: [n * k]i8 = undefined;
    var scales: [n]f32 = .{ 0.03, 0.07, 0.11, 0.02, 0.05 };
    var bias: [n]f32 = .{ 0.1, -0.2, 0.3, -0.4, 0.5 };
    var w_f32: [n * k]f32 = undefined;
    for (0..n) |j| {
        for (0..k) |p| {
            const q: i8 = @intCast(@as(i32, @intCast((j * 17 + p * 7) % 255)) - 127);
            w_i8[j * k + p] = q;
            w_f32[j * k + p] = @as(f32, @floatFromInt(q)) * scales[j];
        }
    }
    var ref: [m * n]f32 = undefined;
    var got: [m * n]f32 = undefined;
    linear(&ref, &x, &w_f32, &bias, m, k, n);
    linearI8(&got, &x, &w_i8, &scales, &bias, m, k, n);
    for (ref, got) |a, b| try t.expectApproxEqAbs(a, b, 1e-4);
}

test "linearQ4G32 matches dequantized f32 linear (aligned k=64 and unaligned k=52)" {
    inline for (.{ 64, 52 }) |k| {
        const m: usize = 7;
        const n: usize = 5;
        const total = n * k;
        const num_groups = (total + 31) / 32;
        var x: [m * k]f32 = undefined;
        for (&x, 0..) |*v, idx| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(idx % 11)) - 5)) * 0.21;
        var scales: [num_groups]f32 = undefined;
        for (&scales, 0..) |*s, g| s.* = 0.04 + @as(f32, @floatFromInt(g % 7)) * 0.015;
        var bias: [n]f32 = .{ -0.3, 0.2, -0.1, 0.4, 0.0 };
        var packed_w = [_]u8{0} ** ((total + 1) / 2);
        var w_f32: [total]f32 = undefined;
        for (0..total) |idx| {
            const q: i8 = @intCast(@as(i32, @intCast((idx * 13 + 3) % 15)) - 7); // [-7, +7]
            const nib: u8 = @as(u8, @bitCast(q)) & 0x0F;
            if ((idx & 1) == 0) {
                packed_w[idx / 2] |= nib;
            } else {
                packed_w[idx / 2] |= (nib << 4);
            }
            w_f32[idx] = @as(f32, @floatFromInt(q)) * scales[idx / 32];
        }
        var ref: [m * n]f32 = undefined;
        var got: [m * n]f32 = undefined;
        linear(&ref, &x, &w_f32, &bias, m, k, n);
        linearQ4G32(&got, &x, &packed_w, &scales, &bias, m, k, n);
        for (ref, got) |a, b| try t.expectApproxEqAbs(a, b, 1e-4);
    }
}
