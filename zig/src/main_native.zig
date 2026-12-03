//! Native C-ABI surface consumed by the Python ctypes shim (python/src/hama/_engine.py).
//!
//! The host drives the autoregressive G2P loop (matching the current runtime);
//! the engine exposes the encoder, a single decoder step, and the ASR forward.
//! All output buffers are caller-allocated to known sizes (the host computes T):
//!   encoder: eo[T*192] pk[T*96] hidden[2*96] mask[T] prev[T]
//!   decoder: *next *attn_argmax hidden_out[2*96] prev_out[T]
//!   asr:     log_probs[T*191] *out_length   (T = hama_asr_num_frames(N))

const std = @import("std");
const pkg = @import("pkg.zig");
const Enc = @import("models/g2p_encoder.zig");
const Dec = @import("models/g2p_decoder.zig");
const Asr = @import("models/asr.zig");
const AsrV4 = @import("models/asr_v4.zig");
const P2g = @import("models/p2g.zig");

const galloc = std.heap.page_allocator;

const EncoderHandle = struct { model: Enc.Encoder };
const DecoderHandle = struct { model: Dec.Decoder };
const AsrHandle = struct { model: Asr.Asr };
const AsrV4Handle = struct { model: AsrV4.AsrV4 };
const P2gHandle = struct { model: P2g.P2G };

export fn hama_version() u32 {
    return 1;
}

fn loadEncoder(data: [*]const u8, len: usize) !*EncoderHandle {
    var p = try pkg.parse(galloc, data[0..len]);
    defer p.deinit();
    const h = try galloc.create(EncoderHandle);
    errdefer galloc.destroy(h);
    h.model = try Enc.Encoder.init(galloc, &p);
    return h;
}

export fn hama_encoder_load(data: [*]const u8, len: usize) ?*EncoderHandle {
    return loadEncoder(data, len) catch null;
}

export fn hama_encoder_free(h: ?*EncoderHandle) void {
    if (h) |hh| {
        hh.model.deinit();
        galloc.destroy(hh);
    }
}

export fn hama_encoder_run(
    h: *EncoderHandle,
    ids: [*]const i64,
    t: i64,
    length: i64,
    eo: [*]f32,
    pk: [*]f32,
    hidden: [*]f32,
    mask: [*]u8,
    prev: [*]f32,
) i32 {
    const T: usize = @intCast(t);
    var arena = std.heap.ArenaAllocator.init(galloc);
    defer arena.deinit();
    const out: Enc.EncOut = .{
        .encoder_outputs = eo[0 .. T * Enc.D2],
        .projected_keys = pk[0 .. T * Enc.H],
        .hidden = hidden[0 .. 2 * Enc.H],
        .encoder_mask = mask[0..T],
        .prev_attn = prev[0..T],
    };
    h.model.forward(arena.allocator(), ids[0..T], @intCast(length), out) catch return -1;
    return 0;
}

fn loadDecoder(data: [*]const u8, len: usize) !*DecoderHandle {
    var p = try pkg.parse(galloc, data[0..len]);
    defer p.deinit();
    const h = try galloc.create(DecoderHandle);
    errdefer galloc.destroy(h);
    h.model = try Dec.Decoder.init(galloc, &p);
    return h;
}

export fn hama_decoder_load(data: [*]const u8, len: usize) ?*DecoderHandle {
    return loadDecoder(data, len) catch null;
}

export fn hama_decoder_free(h: ?*DecoderHandle) void {
    if (h) |hh| {
        hh.model.deinit();
        galloc.destroy(hh);
    }
}

export fn hama_decoder_step(
    h: *DecoderHandle,
    token: i64,
    eo: [*]const f32,
    pk: [*]const f32,
    mask: [*]const u8,
    prev: [*]const f32,
    hidden: [*]const f32,
    positions: [*]const f32,
    t: i64,
    next_token: *i64,
    attn_argmax: *i64,
    hidden_out: [*]f32,
    prev_out: [*]f32,
) i32 {
    const T: usize = @intCast(t);
    var arena = std.heap.ArenaAllocator.init(galloc);
    defer arena.deinit();
    const out: Dec.DecOut = .{
        .next_token_id = next_token,
        .attn_argmax = attn_argmax,
        .hidden_out = hidden_out[0 .. 2 * Dec.H],
        .prev_attn_out = prev_out[0..T],
    };
    h.model.step(
        arena.allocator(),
        token,
        eo[0 .. T * Dec.CTX],
        pk[0 .. T * Dec.H],
        mask[0..T],
        prev[0..T],
        hidden[0 .. 2 * Dec.H],
        positions[0..T],
        out,
    ) catch return -1;
    return 0;
}

fn loadAsr(data: [*]const u8, len: usize) !*AsrHandle {
    var p = try pkg.parse(galloc, data[0..len]);
    defer p.deinit();
    const h = try galloc.create(AsrHandle);
    errdefer galloc.destroy(h);
    h.model = try Asr.Asr.init(galloc, &p);
    return h;
}

export fn hama_asr_load(data: [*]const u8, len: usize) ?*AsrHandle {
    return loadAsr(data, len) catch null;
}

export fn hama_asr_free(h: ?*AsrHandle) void {
    if (h) |hh| {
        hh.model.deinit();
        galloc.destroy(hh);
    }
}

export fn hama_asr_num_frames(n: i64) i64 {
    if (n < 0) return 0;
    const stft = @min(@as(usize, @intCast(n)) / Asr.HOP + 1, Asr.MAX_FRAMES);
    return @intCast((stft - 1) / 2 + 1);
}

export fn hama_asr_run(h: *AsrHandle, wav: ?[*]const f32, n: i64, log_probs: [*]f32, out_length: *i64) i64 {
    if (n < 0) return -1;
    const N: usize = @intCast(n);
    var arena = std.heap.ArenaAllocator.init(galloc);
    defer arena.deinit();
    const T = h.model.numFrames(N);
    const wav_slice: []const f32 = if (N == 0 or wav == null) &.{} else wav.?[0..N];
    const got = h.model.forward(arena.allocator(), wav_slice, log_probs[0 .. T * Asr.VOCAB]) catch return -1;
    out_length.* = @intCast(got);
    return @intCast(got);
}

fn loadP2g(data: [*]const u8, len: usize) !*P2gHandle {
    var p = try pkg.parse(galloc, data[0..len]);
    defer p.deinit();
    const h = try galloc.create(P2gHandle);
    errdefer galloc.destroy(h);
    h.model = try P2g.P2G.init(galloc, &p);
    return h;
}

export fn hama_p2g_load(data: [*]const u8, len: usize) ?*P2gHandle {
    return loadP2g(data, len) catch null;
}

export fn hama_p2g_free(h: ?*P2gHandle) void {
    if (h) |hh| {
        hh.model.deinit();
        galloc.destroy(hh);
    }
}

/// Greedy decode. prefix_ids is [bos, src, phones..., tgt]; out receives up to
/// max_new generated token ids (excluding eos/pad). Returns the count, or -1.
export fn hama_p2g_greedy(
    h: *P2gHandle,
    prefix_ids: [*]const i64,
    prefix_len: i64,
    max_new: i64,
    eos: i64,
    pad: i64,
    out: [*]i64,
) i64 {
    const P: usize = @intCast(prefix_len);
    const mn: usize = @intCast(max_new);
    var arena = std.heap.ArenaAllocator.init(galloc);
    defer arena.deinit();
    const n = h.model.greedyCached(arena.allocator(), prefix_ids[0..P], mn, eos, pad, out[0..mn], null) catch return -1;
    return @intCast(n);
}

/// Greedy decode + output->input alignment. Like hama_p2g_greedy, but also fills
/// out_align[0..n] with the source-phoneme index each generated token most attends
/// to (-1 if unaligned). out_align must hold max_new i64s.
export fn hama_p2g_greedy_align(
    h: *P2gHandle,
    prefix_ids: [*]const i64,
    prefix_len: i64,
    max_new: i64,
    eos: i64,
    pad: i64,
    out: [*]i64,
    out_align: [*]i64,
) i64 {
    const P: usize = @intCast(prefix_len);
    const mn: usize = @intCast(max_new);
    var arena = std.heap.ArenaAllocator.init(galloc);
    defer arena.deinit();
    const n = h.model.greedyCached(arena.allocator(), prefix_ids[0..P], mn, eos, pad, out[0..mn], out_align[0..mn]) catch return -1;
    return @intCast(n);
}

// ------------------------- Tiny-ASR v4 Dual-Head ABI ------------------------- //

fn loadAsrV4(data: [*]const u8, len: usize) !*AsrV4Handle {
    var p = try pkg.parse(galloc, data[0..len]);
    defer p.deinit();
    const h = try galloc.create(AsrV4Handle);
    errdefer galloc.destroy(h);
    h.model = try AsrV4.AsrV4.init(galloc, &p);
    return h;
}

export fn hama_asr_v4_load(data: [*]const u8, len: usize) ?*AsrV4Handle {
    return loadAsrV4(data, len) catch null;
}

export fn hama_asr_v4_free(h: ?*AsrV4Handle) void {
    if (h) |hh| {
        hh.model.deinit();
        galloc.destroy(hh);
    }
}

export fn hama_asr_v4_text_vocab(h: *const AsrV4Handle) i64 {
    return @intCast(h.model.spec.num_text_classes);
}

export fn hama_asr_v4_phoneme_vocab(h: *const AsrV4Handle) i64 {
    return @intCast(h.model.spec.num_phoneme_classes);
}

export fn hama_asr_v4_num_text_frames(h: *const AsrV4Handle, n: i64) i64 {
    if (n < 0) return 0;
    return @intCast(h.model.numTextFrames(@intCast(n)));
}

export fn hama_asr_v4_num_phoneme_frames(h: *const AsrV4Handle, n: i64) i64 {
    if (n < 0) return 0;
    return @intCast(h.model.numPhonemeFrames(@intCast(n)));
}

export fn hama_asr_v4_subsample_factor(h: *const AsrV4Handle) i64 {
    return @intCast(h.model.spec.subsampleFactor());
}

export fn hama_asr_v4_meta_ptr(h: *const AsrV4Handle) ?[*]const u8 {
    if (h.model.meta_json.len == 0) return null;
    return h.model.meta_json.ptr;
}

export fn hama_asr_v4_meta_len(h: *const AsrV4Handle) usize {
    return h.model.meta_json.len;
}

export fn hama_asr_v4_run(
    h: *const AsrV4Handle,
    wav: ?[*]const f32,
    n: i64,
    text_log_probs: ?[*]f32,
    phoneme_log_probs: ?[*]f32,
    out_text_frames: ?*i64,
    out_phoneme_frames: ?*i64,
) i32 {
    if (n < 0) return -1;
    const N: usize = @intCast(n);
    var arena = std.heap.ArenaAllocator.init(galloc);
    defer arena.deinit();
    const t_tx = h.model.numTextFrames(N);
    const t_ph = h.model.numPhonemeFrames(N);
    const out: AsrV4.AsrV4Out = .{
        .text_log_probs = if (text_log_probs != null and t_tx > 0) text_log_probs.?[0 .. t_tx * h.model.spec.num_text_classes] else null,
        .phoneme_log_probs = if (phoneme_log_probs != null and t_ph > 0) phoneme_log_probs.?[0 .. t_ph * h.model.spec.num_phoneme_classes] else null,
    };
    const wav_slice: []const f32 = if (N == 0 or wav == null) &.{} else wav.?[0..N];
    const lens = h.model.forward(arena.allocator(), wav_slice, out) catch return -1;
    if (out_text_frames) |p| p.* = @intCast(lens.text_frames);
    if (out_phoneme_frames) |p| p.* = @intCast(lens.phoneme_frames);
    return 0;
}
