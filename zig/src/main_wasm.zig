//! Freestanding WASM surface consumed by the Bun/Node/browser loaders.
//!
//! Pointers are u32 offsets into the module's linear memory. The host copies
//! inputs in via `hama_alloc`, calls the load/run functions, then reads outputs
//! back from `memory`. Same model code as the native build; only the ABI differs.

const std = @import("std");
const pkg = @import("pkg.zig");
const Enc = @import("models/g2p_encoder.zig");
const Dec = @import("models/g2p_decoder.zig");
const Asr = @import("models/asr.zig");
const AsrV4 = @import("models/asr_v4.zig");
const P2g = @import("models/p2g.zig");

const galloc = std.heap.wasm_allocator;

const EncoderHandle = struct { model: Enc.Encoder };
const DecoderHandle = struct { model: Dec.Decoder };
const AsrHandle = struct { model: Asr.Asr };
const AsrV4Handle = struct { model: AsrV4.AsrV4 };
const P2gHandle = struct { model: P2g.P2G };

export fn hama_version() u32 {
    return 1;
}

// 16-byte-aligned static scratch slot returned for zero-length allocations so
// JS TypedArray views never see Zig's `0xFFFFFFFF` (-1) empty-slice sentinel.
var zero_scratch: [16]u8 align(16) = [_]u8{0} ** 16;

// Linear-memory allocation for the host (16-byte aligned for i64/f32/SIMD).
export fn hama_alloc(len: u32) u32 {
    if (len == 0) return @intCast(@intFromPtr(&zero_scratch));
    const buf = galloc.alignedAlloc(u8, .@"16", len) catch return 0;
    return @intCast(@intFromPtr(buf.ptr));
}

export fn hama_free(ptr: u32, len: u32) void {
    if (ptr == 0 or len == 0 or ptr == @as(u32, @intCast(@intFromPtr(&zero_scratch)))) return;
    const p: [*]align(16) u8 = @ptrFromInt(@as(usize, ptr));
    galloc.free(p[0..len]);
}

fn slice(comptime T: type, ptr: u32, len: usize) []T {
    const p: [*]T = @ptrFromInt(@as(usize, ptr));
    return p[0..len];
}
fn cslice(comptime T: type, ptr: u32, len: usize) []const T {
    const p: [*]const T = @ptrFromInt(@as(usize, ptr));
    return p[0..len];
}

export fn hama_encoder_load(data: u32, len: u32) u32 {
    var p = pkg.parse(galloc, cslice(u8, data, len)) catch return 0;
    defer p.deinit();
    const h = galloc.create(EncoderHandle) catch return 0;
    h.model = Enc.Encoder.init(galloc, &p) catch {
        galloc.destroy(h);
        return 0;
    };
    return @intCast(@intFromPtr(h));
}

export fn hama_encoder_run(h: u32, ids: u32, t: u32, length: u32, eo: u32, pk: u32, hidden: u32, mask: u32, prev: u32) i32 {
    const handle: *EncoderHandle = @ptrFromInt(@as(usize, h));
    const T: usize = t;
    var arena = std.heap.ArenaAllocator.init(galloc);
    defer arena.deinit();
    const out: Enc.EncOut = .{
        .encoder_outputs = slice(f32, eo, T * Enc.D2),
        .projected_keys = slice(f32, pk, T * Enc.H),
        .hidden = slice(f32, hidden, 2 * Enc.H),
        .encoder_mask = slice(u8, mask, T),
        .prev_attn = slice(f32, prev, T),
    };
    handle.model.forward(arena.allocator(), cslice(i64, ids, T), length, out) catch return -1;
    return 0;
}

export fn hama_decoder_load(data: u32, len: u32) u32 {
    var p = pkg.parse(galloc, cslice(u8, data, len)) catch return 0;
    defer p.deinit();
    const h = galloc.create(DecoderHandle) catch return 0;
    h.model = Dec.Decoder.init(galloc, &p) catch {
        galloc.destroy(h);
        return 0;
    };
    return @intCast(@intFromPtr(h));
}

export fn hama_decoder_step(h: u32, token: i64, eo: u32, pk: u32, mask: u32, prev: u32, hidden: u32, positions: u32, t: u32, next_token: u32, attn_argmax: u32, hidden_out: u32, prev_out: u32) i32 {
    const handle: *DecoderHandle = @ptrFromInt(@as(usize, h));
    const T: usize = t;
    var arena = std.heap.ArenaAllocator.init(galloc);
    defer arena.deinit();
    const out: Dec.DecOut = .{
        .next_token_id = @ptrFromInt(@as(usize, next_token)),
        .attn_argmax = @ptrFromInt(@as(usize, attn_argmax)),
        .hidden_out = slice(f32, hidden_out, 2 * Dec.H),
        .prev_attn_out = slice(f32, prev_out, T),
    };
    handle.model.step(
        arena.allocator(),
        token,
        cslice(f32, eo, T * Dec.CTX),
        cslice(f32, pk, T * Dec.H),
        cslice(u8, mask, T),
        cslice(f32, prev, T),
        cslice(f32, hidden, 2 * Dec.H),
        cslice(f32, positions, T),
        out,
    ) catch return -1;
    return 0;
}

export fn hama_asr_load(data: u32, len: u32) u32 {
    var p = pkg.parse(galloc, cslice(u8, data, len)) catch return 0;
    defer p.deinit();
    const h = galloc.create(AsrHandle) catch return 0;
    h.model = Asr.Asr.init(galloc, &p) catch {
        galloc.destroy(h);
        return 0;
    };
    return @intCast(@intFromPtr(h));
}

export fn hama_asr_num_frames(n: u32) u32 {
    const stft = @min(@as(usize, n) / Asr.HOP + 1, Asr.MAX_FRAMES);
    return @intCast((stft - 1) / 2 + 1);
}

export fn hama_asr_run(h: u32, wav: u32, n: u32, log_probs: u32, out_length: u32) i32 {
    const handle: *AsrHandle = @ptrFromInt(@as(usize, h));
    const N: usize = n;
    var arena = std.heap.ArenaAllocator.init(galloc);
    defer arena.deinit();
    const T = handle.model.numFrames(N);
    const wav_slice: []const f32 = if (N == 0 or wav == 0) &.{} else cslice(f32, wav, N);
    const got = handle.model.forward(arena.allocator(), wav_slice, slice(f32, log_probs, T * Asr.VOCAB)) catch return -1;
    const olp: *i64 = @ptrFromInt(@as(usize, out_length));
    olp.* = @intCast(got);
    return @intCast(got);
}

export fn hama_p2g_load(data: u32, len: u32) u32 {
    var p = pkg.parse(galloc, cslice(u8, data, len)) catch return 0;
    defer p.deinit();
    const h = galloc.create(P2gHandle) catch return 0;
    h.model = P2g.P2G.init(galloc, &p) catch {
        galloc.destroy(h);
        return 0;
    };
    return @intCast(@intFromPtr(h));
}

export fn hama_p2g_greedy(h: u32, prefix_ids: u32, prefix_len: u32, max_new: u32, eos: i64, pad: i64, out: u32) i64 {
    const handle: *P2gHandle = @ptrFromInt(@as(usize, h));
    const P: usize = prefix_len;
    const mn: usize = max_new;
    var arena = std.heap.ArenaAllocator.init(galloc);
    defer arena.deinit();
    const n = handle.model.greedyCached(arena.allocator(), cslice(i64, prefix_ids, P), mn, eos, pad, slice(i64, out, mn), null) catch return -1;
    return @intCast(n);
}

export fn hama_p2g_greedy_align(h: u32, prefix_ids: u32, prefix_len: u32, max_new: u32, eos: i64, pad: i64, out: u32, out_align: u32) i64 {
    const handle: *P2gHandle = @ptrFromInt(@as(usize, h));
    const P: usize = prefix_len;
    const mn: usize = max_new;
    var arena = std.heap.ArenaAllocator.init(galloc);
    defer arena.deinit();
    const n = handle.model.greedyCached(arena.allocator(), cslice(i64, prefix_ids, P), mn, eos, pad, slice(i64, out, mn), slice(i64, out_align, mn)) catch return -1;
    return @intCast(n);
}

// Explicit model handle destructors (prevents WASM heap leaks on model reload)
export fn hama_encoder_free(h: u32) void {
    if (h == 0) return;
    const handle: *EncoderHandle = @ptrFromInt(@as(usize, h));
    handle.model.deinit();
    galloc.destroy(handle);
}
export fn hama_decoder_free(h: u32) void {
    if (h == 0) return;
    const handle: *DecoderHandle = @ptrFromInt(@as(usize, h));
    handle.model.deinit();
    galloc.destroy(handle);
}
export fn hama_asr_free(h: u32) void {
    if (h == 0) return;
    const handle: *AsrHandle = @ptrFromInt(@as(usize, h));
    handle.model.deinit();
    galloc.destroy(handle);
}
export fn hama_p2g_free(h: u32) void {
    if (h == 0) return;
    const handle: *P2gHandle = @ptrFromInt(@as(usize, h));
    handle.model.deinit();
    galloc.destroy(handle);
}

// ------------------------- Tiny-ASR v4 Dual-Head WASM ABI ------------------------- //

export fn hama_asr_v4_load(data: u32, len: u32) u32 {
    var p = pkg.parse(galloc, cslice(u8, data, len)) catch return 0;
    defer p.deinit();
    const h = galloc.create(AsrV4Handle) catch return 0;
    h.model = AsrV4.AsrV4.init(galloc, &p) catch {
        galloc.destroy(h);
        return 0;
    };
    return @intCast(@intFromPtr(h));
}

export fn hama_asr_v4_free(h: u32) void {
    if (h == 0) return;
    const handle: *AsrV4Handle = @ptrFromInt(@as(usize, h));
    handle.model.deinit();
    galloc.destroy(handle);
}

export fn hama_asr_v4_text_vocab(h: u32) u32 {
    const handle: *const AsrV4Handle = @ptrFromInt(@as(usize, h));
    return @intCast(handle.model.spec.num_text_classes);
}

export fn hama_asr_v4_phoneme_vocab(h: u32) u32 {
    const handle: *const AsrV4Handle = @ptrFromInt(@as(usize, h));
    return @intCast(handle.model.spec.num_phoneme_classes);
}

export fn hama_asr_v4_num_text_frames(h: u32, n: u32) u32 {
    const handle: *const AsrV4Handle = @ptrFromInt(@as(usize, h));
    return @intCast(handle.model.numTextFrames(n));
}

export fn hama_asr_v4_num_phoneme_frames(h: u32, n: u32) u32 {
    const handle: *const AsrV4Handle = @ptrFromInt(@as(usize, h));
    return @intCast(handle.model.numPhonemeFrames(n));
}

export fn hama_asr_v4_subsample_factor(h: u32) u32 {
    const handle: *const AsrV4Handle = @ptrFromInt(@as(usize, h));
    return @intCast(handle.model.spec.subsampleFactor());
}

export fn hama_asr_v4_meta_ptr(h: u32) u32 {
    const handle: *const AsrV4Handle = @ptrFromInt(@as(usize, h));
    if (handle.model.meta_json.len == 0) return 0;
    return @intCast(@intFromPtr(handle.model.meta_json.ptr));
}

export fn hama_asr_v4_meta_len(h: u32) u32 {
    const handle: *const AsrV4Handle = @ptrFromInt(@as(usize, h));
    return @intCast(handle.model.meta_json.len);
}

export fn hama_asr_v4_run(
    h: u32,
    wav: u32,
    n: u32,
    text_log_probs: u32,
    phoneme_log_probs: u32,
    out_text_frames: u32,
    out_phoneme_frames: u32,
) i32 {
    const handle: *const AsrV4Handle = @ptrFromInt(@as(usize, h));
    const N: usize = n;
    var arena = std.heap.ArenaAllocator.init(galloc);
    defer arena.deinit();
    const t_tx = handle.model.numTextFrames(N);
    const t_ph = handle.model.numPhonemeFrames(N);
    const out: AsrV4.AsrV4Out = .{
        .text_log_probs = if (text_log_probs != 0 and t_tx > 0) slice(f32, text_log_probs, t_tx * handle.model.spec.num_text_classes) else null,
        .phoneme_log_probs = if (phoneme_log_probs != 0 and t_ph > 0) slice(f32, phoneme_log_probs, t_ph * handle.model.spec.num_phoneme_classes) else null,
    };
    const wav_slice: []const f32 = if (N == 0 or wav == 0) &.{} else cslice(f32, wav, N);
    const lens = handle.model.forward(arena.allocator(), wav_slice, out) catch return -1;
    if (out_text_frames != 0) {
        const p: *i64 = @ptrFromInt(@as(usize, out_text_frames));
        p.* = @intCast(lens.text_frames);
    }
    if (out_phoneme_frames != 0) {
        const p: *i64 = @ptrFromInt(@as(usize, out_phoneme_frames));
        p.* = @intCast(lens.phoneme_frames);
    }
    return 0;
}
