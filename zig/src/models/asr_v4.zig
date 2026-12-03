//! Tiny-ASR v4 Dual-Head FastConformer forward pass (batch=1, native & WASM simd128).
//!
//! Improvements over v3 `asr.zig`:
//!   - Procedural Hann STFT (n_fft=400, hop=160) & 80-bin Slaney mel filterbank at `init()`
//!     (saves ~708 KB in every `.hama` weight package).
//!   - Safe reflect padding for arbitrarily short clips (including n <= 200 samples).
//!   - Per-utterance Log-Mel CMVN (matches PyTorch `compute_log_mel_cmvn`).
//!   - Supports FP16 (v1) and per-channel symmetric INT8 (v2) `.hama` packages transparently.
//!   - Dynamic architecture loaded from embedded `__meta.json` (zero hardcoded ONNX counters):
//!       * Subsampling stems: `conv1d_2x`, `dw_conv2d_2x`, `conv2d_4x`, `dw_conv2d_4x`, `dw_conv2d_8x`
//!       * Rotary Position Embeddings (RoPE)
//!       * Masked ConvModule with per-frame LayerNorm (zero padding leakage)
//!       * Macaron FFN (SiLU or SwiGLU) using SIMD `k_mm.linear` everywhere
//!       * InterCTC Self-Conditioning (`sc_text_proj`, `sc_phoneme_proj`)
//!       * Dual-Head outputs: direct subword BPE text + clean IPA phonemes (including 8x->4x skip!)

const std = @import("std");
const pkg = @import("../pkg.zig");
const k_mm = @import("../kernels/matmul.zig");
const k_conv = @import("../kernels/conv1d.zig");
const k_ln = @import("../kernels/layernorm.zig");
const k_soft = @import("../kernels/softmax.zig");
const act = @import("../kernels/activations.zig");

pub const SAMPLE_RATE: usize = 16000;
pub const N_FFT: usize = 400;
pub const HOP: usize = 160;
pub const N_FREQ: usize = N_FFT / 2 + 1; // 201
pub const PAD: usize = N_FFT / 2; // 200
pub const MAX_FRAMES: usize = 3000;
pub const LN_EPS: f32 = 1e-5;
pub const F_MIN: f32 = 40.0;
pub const F_MAX: f32 = 7600.0;

pub const StemKind = enum(u8) {
    conv1d_2x = 0,
    dw_conv2d_2x = 1,
    conv2d_4x = 2,
    dw_conv2d_4x = 3,
    dw_conv2d_8x = 4,
};

pub const Spec = struct {
    n_mels: usize = 80,
    d_model: usize = 128,
    num_blocks: usize = 8,
    num_heads: usize = 4,
    kernel_size: usize = 15,
    ff_expansion: usize = 2,
    stem_kind: StemKind = .dw_conv2d_8x,
    use_rope: bool = true,
    swiglu: bool = false,
    multiscale_conv: bool = false,
    num_loops: usize = 1,
    num_stem_blocks: usize = 2,
    loop_lora_rank: usize = 0,
    num_text_classes: usize = 1025,
    num_phoneme_classes: usize = 45,
    interctc_mask: u64 = 0, // bitmask of 0-indexed interctc layers
    first_interctc: usize = 64,
    interctc_count: usize = 0,
    self_conditioned: bool = true,
    phoneme_guides_text: bool = false,
    cmvn: bool = true,

    pub fn subsampleFactor(self: Spec) usize {
        return switch (self.stem_kind) {
            .conv1d_2x, .dw_conv2d_2x => 2,
            .conv2d_4x, .dw_conv2d_4x => 4,
            .dw_conv2d_8x => 8,
        };
    }

    pub fn numTextFrames(self: Spec, num_samples: usize) usize {
        const stft = @min(num_samples / HOP + 1, MAX_FRAMES);
        return switch (self.stem_kind) {
            .conv1d_2x, .dw_conv2d_2x => (stft + 1) / 2,
            .conv2d_4x, .dw_conv2d_4x => ((stft + 1) / 2 + 1) / 2,
            .dw_conv2d_8x => (((stft + 1) / 2 + 1) / 2 + 1) / 2,
        };
    }

    pub fn numPhonemeFrames(self: Spec, num_samples: usize) usize {
        const stft = @min(num_samples / HOP + 1, MAX_FRAMES);
        return switch (self.stem_kind) {
            .conv1d_2x, .dw_conv2d_2x => (stft + 1) / 2,
            .conv2d_4x, .dw_conv2d_4x, .dw_conv2d_8x => ((stft + 1) / 2 + 1) / 2,
        };
    }
};

const MetaJson = struct {
    spec: struct {
        n_mels: usize = 80,
        d_model: usize = 128,
        num_blocks: usize = 8,
        num_heads: usize = 4,
        kernel_size: usize = 15,
        ff_expansion: usize = 2,
        stem_type: []const u8 = "dw_conv2d_8x",
        pos_enc: []const u8 = "rope",
        swiglu: bool = false,
        multiscale_unet: bool = false,
        multiscale_conv: bool = false,
        num_loops: usize = 1,
        num_stem_blocks: usize = 2,
        loop_lora_rank: usize = 8,
        num_text_classes: usize = 1025,
        num_phoneme_classes: usize = 45,
        interctc_layers: []const usize = &.{},
        self_conditioned: bool = true,
        phoneme_guides_text: bool = false,
    },
};

const FfnWeights = struct {
    hidden_dim: usize,
    norm_w: []f32,
    norm_b: []f32,
    fc1_w: pkg.LinearWeight, // [FF*(1 or 2), D]
    fc1_b: []f32,
    fc2_w: pkg.LinearWeight, // [D, FF]
    fc2_b: []f32,
};

const AttnWeights = struct {
    norm_w: []f32,
    norm_b: []f32,
    qkv_w: pkg.LinearWeight, // [3D, D]
    qkv_b: []f32,
    out_w: pkg.LinearWeight, // [D, D]
    out_b: []f32,
};

const ConvWeights = struct {
    norm_w: []f32,
    norm_b: []f32,
    pw1_w: pkg.LinearWeight, // [2D, D]
    pw1_b: []f32,
    dw_w: ?[]f32 = null, // [D, 1, K]
    dw_b: ?[]f32 = null,
    dw_short_w: ?[]f32 = null, // [D/2, 1, 7]
    dw_short_b: ?[]f32 = null,
    dw_long_w: ?[]f32 = null, // [D - D/2, 1, 23]
    dw_long_b: ?[]f32 = null,
    dw_norm_w: []f32,
    dw_norm_b: []f32,
    pw2_w: pkg.LinearWeight, // [D, D]
    pw2_b: []f32,
};

const LoopLoraWeights = struct {
    down_w: pkg.LinearWeight, // [rank, D]
    up_w: pkg.LinearWeight, // [D, rank]
};

const BlockWeights = struct {
    ffn1: FfnWeights,
    attn: AttnWeights,
    conv: ConvWeights,
    ffn2: FfnWeights,
    final_norm_w: []f32,
    final_norm_b: []f32,
};

const StemWeights = struct {
    mid: usize = 0,
    freq_out: usize = 0,
    conv1d_w: ?[]f32 = null,
    conv1d_b: ?[]f32 = null,
    conv1_w: ?[]f32 = null, // [mid, 1, 3, 3]
    conv1_b: ?[]f32 = null,
    conv2_w: ?[]f32 = null, // [mid, mid, 3, 3]
    conv2_b: ?[]f32 = null,
    dw2_w: ?[]f32 = null, // [mid, 1, 3, 3]
    dw2_b: ?[]f32 = null,
    pw2_w: ?[]f32 = null, // [mid, mid]
    pw2_b: ?[]f32 = null,
    dw3_w: ?[]f32 = null, // [mid, 1, 3, 3]
    dw3_b: ?[]f32 = null,
    pw3_w: ?[]f32 = null, // [mid, mid]
    pw3_b: ?[]f32 = null,
    out_proj_w: ?pkg.LinearWeight = null, // [D, mid*freq_out]
    out_proj_b: ?[]f32 = null,
    norm_w: []f32,
    norm_b: []f32,
};

pub const AsrV4Out = struct {
    text_log_probs: ?[]f32 = null, // [T_text * num_text_classes]
    phoneme_log_probs: ?[]f32 = null, // [T_ph * num_phoneme_classes]
};

pub const AsrV4Lens = struct {
    text_frames: usize,
    phoneme_frames: usize,
};

pub const AsrV4 = struct {
    alloc: std.mem.Allocator,
    spec: Spec,
    meta_json: []u8,
    stft_re: []f32, // [201, 400] (procedurally generated!)
    stft_im: []f32, // [201, 400]
    mel_fb_t: []f32, // [n_mels, 201] (row-major [n_mels, N_FREQ] for SIMD k_mm.linear!)
    stem: StemWeights,
    blocks: []BlockWeights,
    loop_film_gamma: ?[]f32 = null,
    loop_film_beta: ?[]f32 = null,
    loop_anchor_gate: ?[]f32 = null,
    loop_loras: []LoopLoraWeights = &.{},
    text_head_w: ?pkg.LinearWeight = null,
    text_head_b: ?[]f32 = null,
    phoneme_head_w: ?pkg.LinearWeight = null,
    phoneme_head_b: ?[]f32 = null,
    phoneme_up_w: ?[]f32 = null,
    phoneme_up_b: ?[]f32 = null,
    sc_text_w: ?pkg.LinearWeight = null,
    sc_text_b: ?[]f32 = null,
    sc_phoneme_w: ?pkg.LinearWeight = null,
    sc_phoneme_b: ?[]f32 = null,
    owned: std.ArrayList([]f32),
    owned_weights: std.ArrayList(pkg.LinearWeight),

    pub fn weightBytesInRam(self: *const AsrV4) usize {
        var total: usize = 0;
        for (self.owned.items) |buf| total += buf.len * @sizeOf(f32);
        for (self.owned_weights.items) |w| total += w.byteSize();
        return total;
    }

    pub fn numTextFrames(self: *const AsrV4, num_samples: usize) usize {
        if (self.text_head_w == null) return 0;
        return self.spec.numTextFrames(num_samples);
    }

    pub fn numPhonemeFrames(self: *const AsrV4, num_samples: usize) usize {
        if (self.phoneme_head_w == null) return 0;
        if (self.spec.stem_kind == .dw_conv2d_8x and self.phoneme_up_w == null) {
            return self.spec.numTextFrames(num_samples);
        }
        return self.spec.numPhonemeFrames(num_samples);
    }

    fn take(self: *AsrV4, p: *const pkg.Package, name: []const u8) ![]f32 {
        const tensor = try p.getF32(self.alloc, name);
        errdefer self.alloc.free(tensor);
        try self.owned.append(self.alloc, tensor);
        return tensor;
    }

    fn takeOpt(self: *AsrV4, p: *const pkg.Package, name: []const u8) !?[]f32 {
        if (p.find(name) == null) return null;
        return try self.take(p, name);
    }

    fn takeWeight(self: *AsrV4, p: *const pkg.Package, name: []const u8) !pkg.LinearWeight {
        const w = try p.getLinearWeight(self.alloc, name);
        errdefer w.deinit(self.alloc);
        try self.owned_weights.append(self.alloc, w);
        return w;
    }

    fn takeWeightOpt(self: *AsrV4, p: *const pkg.Package, name: []const u8) !?pkg.LinearWeight {
        if (p.find(name) == null) return null;
        return try self.takeWeight(p, name);
    }

    pub fn init(alloc: std.mem.Allocator, p: *const pkg.Package) !AsrV4 {
        const meta_bytes = try p.getBytes("__meta.json");
        const parsed = try std.json.parseFromSlice(MetaJson, alloc, meta_bytes, .{ .ignore_unknown_fields = true });
        defer parsed.deinit();
        const ms = parsed.value.spec;
        if (ms.multiscale_unet) return error.UnsupportedMultiscaleUnet;
        if (ms.d_model == 0 or ms.num_heads == 0 or (ms.d_model % ms.num_heads) != 0 or ms.n_mels == 0) {
            return error.InvalidSpec;
        }

        const stem_kind: StemKind = if (std.mem.eql(u8, ms.stem_type, "conv1d_2x"))
            .conv1d_2x
        else if (std.mem.eql(u8, ms.stem_type, "dw_conv2d_2x"))
            .dw_conv2d_2x
        else if (std.mem.eql(u8, ms.stem_type, "conv2d_4x"))
            .conv2d_4x
        else if (std.mem.eql(u8, ms.stem_type, "dw_conv2d_4x"))
            .dw_conv2d_4x
        else if (std.mem.eql(u8, ms.stem_type, "dw_conv2d_8x"))
            .dw_conv2d_8x
        else
            return error.UnsupportedStem;

        var mask: u64 = 0;
        var first_ic: usize = 64;
        for (ms.interctc_layers) |li| {
            if (li < 64) {
                mask |= (@as(u64, 1) << @intCast(li));
                if (li < first_ic) first_ic = li;
            }
        }

        const num_loops = if (ms.num_loops == 0) @as(usize, 1) else ms.num_loops;
        if (num_loops > 1 and ms.num_stem_blocks >= ms.num_blocks) return error.InvalidSpec;

        const spec: Spec = .{
            .n_mels = ms.n_mels,
            .d_model = ms.d_model,
            .num_blocks = ms.num_blocks,
            .num_heads = ms.num_heads,
            .kernel_size = ms.kernel_size,
            .ff_expansion = ms.ff_expansion,
            .stem_kind = stem_kind,
            .use_rope = std.mem.eql(u8, ms.pos_enc, "rope"),
            .swiglu = ms.swiglu,
            .multiscale_conv = ms.multiscale_conv,
            .num_loops = num_loops,
            .num_stem_blocks = ms.num_stem_blocks,
            .loop_lora_rank = if (num_loops > 1) ms.loop_lora_rank else 0,
            .num_text_classes = ms.num_text_classes,
            .num_phoneme_classes = ms.num_phoneme_classes,
            .interctc_mask = mask,
            .first_interctc = first_ic,
            .interctc_count = ms.interctc_layers.len,
            .self_conditioned = ms.self_conditioned,
            .phoneme_guides_text = ms.phoneme_guides_text,
            .cmvn = true,
        };

        var self: AsrV4 = undefined;
        self.alloc = alloc;
        self.spec = spec;
        self.meta_json = &.{};
        self.owned = .empty;
        self.owned_weights = .empty;
        self.blocks = &.{};
        self.loop_loras = &.{};
        errdefer self.deinit();

        self.meta_json = try alloc.dupe(u8, meta_bytes);

        // Procedural STFT & Slaney mel filterbank (zero bytes in .hama!)
        const sre = try buildStftBasis(alloc, false);
        errdefer alloc.free(sre);
        try self.owned.append(alloc, sre);
        self.stft_re = sre;

        const sim = try buildStftBasis(alloc, true);
        errdefer alloc.free(sim);
        try self.owned.append(alloc, sim);
        self.stft_im = sim;

        const mfb = try buildSlaneyMelFilterbankTransposed(alloc, SAMPLE_RATE, N_FFT, spec.n_mels, F_MIN, F_MAX);
        errdefer alloc.free(mfb);
        try self.owned.append(alloc, mfb);
        self.mel_fb_t = mfb;

        // Stem weights
        self.stem = .{
            .norm_w = try self.take(p, "stem.norm.weight"),
            .norm_b = try self.take(p, "stem.norm.bias"),
        };
        switch (stem_kind) {
            .conv1d_2x => {
                self.stem.conv1d_w = try self.take(p, "stem.conv.weight");
                self.stem.conv1d_b = try self.take(p, "stem.conv.bias");
            },
            .dw_conv2d_2x => {
                const c1t = try p.must("stem.conv1.weight");
                self.stem.mid = @intCast(c1t.dims[0]);
                self.stem.freq_out = (spec.n_mels + 1) / 2;
                self.stem.conv1_w = try self.take(p, "stem.conv1.weight");
                self.stem.conv1_b = try self.take(p, "stem.conv1.bias");
                self.stem.out_proj_w = try self.takeWeight(p, "stem.out_proj.weight");
                self.stem.out_proj_b = try self.take(p, "stem.out_proj.bias");
            },
            .conv2d_4x => {
                const c1t = try p.must("stem.conv1.weight");
                self.stem.mid = @intCast(c1t.dims[0]);
                self.stem.freq_out = ((spec.n_mels + 1) / 2 + 1) / 2;
                self.stem.conv1_w = try self.take(p, "stem.conv1.weight");
                self.stem.conv1_b = try self.take(p, "stem.conv1.bias");
                self.stem.conv2_w = try self.take(p, "stem.conv2.weight");
                self.stem.conv2_b = try self.take(p, "stem.conv2.bias");
                self.stem.out_proj_w = try self.takeWeight(p, "stem.out_proj.weight");
                self.stem.out_proj_b = try self.take(p, "stem.out_proj.bias");
            },
            .dw_conv2d_4x => {
                const c1t = try p.must("stem.conv1.weight");
                self.stem.mid = @intCast(c1t.dims[0]);
                self.stem.freq_out = ((spec.n_mels + 1) / 2 + 1) / 2;
                self.stem.conv1_w = try self.take(p, "stem.conv1.weight");
                self.stem.conv1_b = try self.take(p, "stem.conv1.bias");
                self.stem.dw2_w = try self.take(p, "stem.dw2.weight");
                self.stem.dw2_b = try self.take(p, "stem.dw2.bias");
                self.stem.pw2_w = try self.take(p, "stem.pw2.weight");
                self.stem.pw2_b = try self.take(p, "stem.pw2.bias");
                self.stem.out_proj_w = try self.takeWeight(p, "stem.out_proj.weight");
                self.stem.out_proj_b = try self.take(p, "stem.out_proj.bias");
            },
            .dw_conv2d_8x => {
                const c1t = try p.must("stem.conv1.weight");
                self.stem.mid = @intCast(c1t.dims[0]);
                const f4 = ((spec.n_mels + 1) / 2 + 1) / 2;
                self.stem.freq_out = (f4 + 1) / 2;
                self.stem.conv1_w = try self.take(p, "stem.conv1.weight");
                self.stem.conv1_b = try self.take(p, "stem.conv1.bias");
                self.stem.dw2_w = try self.take(p, "stem.dw2.weight");
                self.stem.dw2_b = try self.take(p, "stem.dw2.bias");
                self.stem.pw2_w = try self.take(p, "stem.pw2.weight");
                self.stem.pw2_b = try self.take(p, "stem.pw2.bias");
                self.stem.dw3_w = try self.take(p, "stem.dw3.weight");
                self.stem.dw3_b = try self.take(p, "stem.dw3.bias");
                self.stem.pw3_w = try self.take(p, "stem.pw3.weight");
                self.stem.pw3_b = try self.take(p, "stem.pw3.bias");
                self.stem.out_proj_w = try self.takeWeight(p, "stem.out_proj.weight");
                self.stem.out_proj_b = try self.take(p, "stem.out_proj.bias");
            },
        }

        // Conformer blocks (packed INT8 / Q4_G32 weights stay compressed in RAM!)
        self.blocks = try alloc.alloc(BlockWeights, spec.num_blocks);
        var nb: [128]u8 = undefined;
        for (0..spec.num_blocks) |i| {
            const f1_fc2_t = try p.must(try std.fmt.bufPrint(&nb, "blocks.{d}.ffn1.fc2.weight", .{i}));
            const f2_fc2_t = try p.must(try std.fmt.bufPrint(&nb, "blocks.{d}.ffn2.fc2.weight", .{i}));
            self.blocks[i] = .{
                .ffn1 = .{
                    .hidden_dim = @intCast(f1_fc2_t.dims[1]),
                    .norm_w = try self.take(p, try std.fmt.bufPrint(&nb, "blocks.{d}.ffn1.norm.weight", .{i})),
                    .norm_b = try self.take(p, try std.fmt.bufPrint(&nb, "blocks.{d}.ffn1.norm.bias", .{i})),
                    .fc1_w = try self.takeWeight(p, try std.fmt.bufPrint(&nb, "blocks.{d}.ffn1.fc1.weight", .{i})),
                    .fc1_b = try self.take(p, try std.fmt.bufPrint(&nb, "blocks.{d}.ffn1.fc1.bias", .{i})),
                    .fc2_w = try self.takeWeight(p, try std.fmt.bufPrint(&nb, "blocks.{d}.ffn1.fc2.weight", .{i})),
                    .fc2_b = try self.take(p, try std.fmt.bufPrint(&nb, "blocks.{d}.ffn1.fc2.bias", .{i})),
                },
                .attn = .{
                    .norm_w = try self.take(p, try std.fmt.bufPrint(&nb, "blocks.{d}.mhsa.norm.weight", .{i})),
                    .norm_b = try self.take(p, try std.fmt.bufPrint(&nb, "blocks.{d}.mhsa.norm.bias", .{i})),
                    .qkv_w = try self.takeWeight(p, try std.fmt.bufPrint(&nb, "blocks.{d}.mhsa.qkv.weight", .{i})),
                    .qkv_b = try self.take(p, try std.fmt.bufPrint(&nb, "blocks.{d}.mhsa.qkv.bias", .{i})),
                    .out_w = try self.takeWeight(p, try std.fmt.bufPrint(&nb, "blocks.{d}.mhsa.out_proj.weight", .{i})),
                    .out_b = try self.take(p, try std.fmt.bufPrint(&nb, "blocks.{d}.mhsa.out_proj.bias", .{i})),
                },
                .conv = .{
                    .norm_w = try self.take(p, try std.fmt.bufPrint(&nb, "blocks.{d}.conv.norm.weight", .{i})),
                    .norm_b = try self.take(p, try std.fmt.bufPrint(&nb, "blocks.{d}.conv.norm.bias", .{i})),
                    .pw1_w = try self.takeWeight(p, try std.fmt.bufPrint(&nb, "blocks.{d}.conv.pw1.weight", .{i})),
                    .pw1_b = try self.take(p, try std.fmt.bufPrint(&nb, "blocks.{d}.conv.pw1.bias", .{i})),
                    .dw_w = if (!spec.multiscale_conv) try self.take(p, try std.fmt.bufPrint(&nb, "blocks.{d}.conv.dw.weight", .{i})) else null,
                    .dw_b = if (!spec.multiscale_conv) try self.take(p, try std.fmt.bufPrint(&nb, "blocks.{d}.conv.dw.bias", .{i})) else null,
                    .dw_short_w = if (spec.multiscale_conv) try self.take(p, try std.fmt.bufPrint(&nb, "blocks.{d}.conv.dw_short.weight", .{i})) else null,
                    .dw_short_b = if (spec.multiscale_conv) try self.take(p, try std.fmt.bufPrint(&nb, "blocks.{d}.conv.dw_short.bias", .{i})) else null,
                    .dw_long_w = if (spec.multiscale_conv) try self.take(p, try std.fmt.bufPrint(&nb, "blocks.{d}.conv.dw_long.weight", .{i})) else null,
                    .dw_long_b = if (spec.multiscale_conv) try self.take(p, try std.fmt.bufPrint(&nb, "blocks.{d}.conv.dw_long.bias", .{i})) else null,
                    .dw_norm_w = try self.take(p, try std.fmt.bufPrint(&nb, "blocks.{d}.conv.post_dw_norm.weight", .{i})),
                    .dw_norm_b = try self.take(p, try std.fmt.bufPrint(&nb, "blocks.{d}.conv.post_dw_norm.bias", .{i})),
                    .pw2_w = try self.takeWeight(p, try std.fmt.bufPrint(&nb, "blocks.{d}.conv.pw2.weight", .{i})),
                    .pw2_b = try self.take(p, try std.fmt.bufPrint(&nb, "blocks.{d}.conv.pw2.bias", .{i})),
                },
                .ffn2 = .{
                    .hidden_dim = @intCast(f2_fc2_t.dims[1]),
                    .norm_w = try self.take(p, try std.fmt.bufPrint(&nb, "blocks.{d}.ffn2.norm.weight", .{i})),
                    .norm_b = try self.take(p, try std.fmt.bufPrint(&nb, "blocks.{d}.ffn2.norm.bias", .{i})),
                    .fc1_w = try self.takeWeight(p, try std.fmt.bufPrint(&nb, "blocks.{d}.ffn2.fc1.weight", .{i})),
                    .fc1_b = try self.take(p, try std.fmt.bufPrint(&nb, "blocks.{d}.ffn2.fc1.bias", .{i})),
                    .fc2_w = try self.takeWeight(p, try std.fmt.bufPrint(&nb, "blocks.{d}.ffn2.fc2.weight", .{i})),
                    .fc2_b = try self.take(p, try std.fmt.bufPrint(&nb, "blocks.{d}.ffn2.fc2.bias", .{i})),
                },
                .final_norm_w = try self.take(p, try std.fmt.bufPrint(&nb, "blocks.{d}.final_norm.weight", .{i})),
                .final_norm_b = try self.take(p, try std.fmt.bufPrint(&nb, "blocks.{d}.final_norm.bias", .{i})),
            };
        }

        // Looped Conformer FiLM + Acoustic Anchor Gate + Per-Loop LoRA weights (if num_loops > 1)
        if (spec.num_loops > 1) {
            self.loop_film_gamma = try self.take(p, "loop_film_gamma");
            self.loop_film_beta = try self.take(p, "loop_film_beta");
            self.loop_anchor_gate = try self.takeOpt(p, "loop_anchor_gate");
            const num_core = spec.num_blocks - spec.num_stem_blocks;
            const total_lora = spec.num_loops * num_core;
            if (spec.loop_lora_rank > 0 and p.find("loop_loras.0.down.weight") != null) {
                self.loop_loras = try alloc.alloc(LoopLoraWeights, total_lora);
                for (0..total_lora) |li| {
                    self.loop_loras[li] = .{
                        .down_w = try self.takeWeight(p, try std.fmt.bufPrint(&nb, "loop_loras.{d}.down.weight", .{li})),
                        .up_w = try self.takeWeight(p, try std.fmt.bufPrint(&nb, "loop_loras.{d}.up.weight", .{li})),
                    };
                }
            }
        } else {
            self.loop_film_gamma = null;
            self.loop_film_beta = null;
            self.loop_anchor_gate = null;
        }

        // Output & self-conditioning heads
        self.text_head_w = try self.takeWeightOpt(p, "text_head.weight");
        self.text_head_b = try self.takeOpt(p, "text_head.bias");
        self.phoneme_head_w = try self.takeWeightOpt(p, "phoneme_head.weight");
        self.phoneme_head_b = try self.takeOpt(p, "phoneme_head.bias");
        self.phoneme_up_w = try self.takeOpt(p, "phoneme_up_conv.weight");
        self.phoneme_up_b = try self.takeOpt(p, "phoneme_up_conv.bias");
        self.sc_text_w = try self.takeWeightOpt(p, "sc_text_proj.weight");
        self.sc_text_b = try self.takeOpt(p, "sc_text_proj.bias");
        self.sc_phoneme_w = try self.takeWeightOpt(p, "sc_phoneme_proj.weight");
        self.sc_phoneme_b = try self.takeOpt(p, "sc_phoneme_proj.bias");

        if (self.text_head_w == null) self.spec.num_text_classes = 0;
        if (self.phoneme_head_w == null) self.spec.num_phoneme_classes = 0;

        return self;
    }

    pub fn deinit(self: *AsrV4) void {
        if (self.meta_json.len > 0) self.alloc.free(self.meta_json);
        if (self.blocks.len > 0) self.alloc.free(self.blocks);
        if (self.loop_loras.len > 0) self.alloc.free(self.loop_loras);
        for (self.owned.items) |tensor| self.alloc.free(tensor);
        self.owned.deinit(self.alloc);
        for (self.owned_weights.items) |w| w.deinit(self.alloc);
        self.owned_weights.deinit(self.alloc);
        self.* = undefined;
    }

    pub fn forward(self: *const AsrV4, sc: std.mem.Allocator, waveform: []const f32, out: AsrV4Out) !AsrV4Lens {
        const n = waveform.len;
        const t_stft_full = n / HOP + 1;
        const t_stft = @min(t_stft_full, MAX_FRAMES);
        const n_mels = self.spec.n_mels;

        // 1. Safe reflect pad + STFT via SIMD dot product (stft_re/im [201, 400])
        const padded = try sc.alloc(f32, n + 2 * PAD);
        reflectPad(padded, waveform, PAD);

        const power = try sc.alloc(f32, t_stft * N_FREQ);
        for (0..t_stft) |t| {
            const frame = padded[t * HOP ..][0..N_FFT];
            const prow = power[t * N_FREQ ..][0..N_FREQ];
            for (0..N_FREQ) |f| {
                const re = k_mm.dot(frame, self.stft_re[f * N_FFT ..][0..N_FFT], N_FFT);
                const im = k_mm.dot(frame, self.stft_im[f * N_FFT ..][0..N_FFT], N_FFT);
                prow[f] = re * re + im * im;
            }
        }

        // 2. Mel projection [t_stft, 201] @ mel_fb_t[n_mels, 201]^T -> [t_stft, n_mels] + log + CMVN
        const logmel = try sc.alloc(f32, t_stft * n_mels);
        k_mm.linear(logmel, power, self.mel_fb_t, null, t_stft, N_FREQ, n_mels);
        for (logmel) |*v| v.* = @log(@max(v.*, 1e-10));
        if (self.spec.cmvn and t_stft > 1) {
            const inv_t: f32 = 1.0 / @as(f32, @floatFromInt(t_stft));
            for (0..n_mels) |m| {
                var mean: f32 = 0;
                for (0..t_stft) |t| mean += logmel[t * n_mels + m];
                mean *= inv_t;
                var variance: f32 = 0;
                for (0..t_stft) |t| {
                    const diff = logmel[t * n_mels + m] - mean;
                    variance += diff * diff;
                }
                const inv_std = 1.0 / @max(@sqrt(variance * inv_t), 1e-5);
                for (0..t_stft) |t| {
                    logmel[t * n_mels + m] = (logmel[t * n_mels + m] - mean) * inv_std;
                }
            }
        }

        return self.forwardFromFeatures(sc, logmel, t_stft, out);
    }

    /// Forward pass starting directly from [t_stft, n_mels] log-mel features (for exact parity tests).
    pub fn forwardFromFeatures(self: *const AsrV4, sc: std.mem.Allocator, features: []const f32, t_stft: usize, out: AsrV4Out) !AsrV4Lens {
        const D = self.spec.d_model;
        const n_mels = self.spec.n_mels;

        // 3. Subsampling stem -> h[T, D]
        var T: usize = undefined;
        var h: []f32 = undefined;
        switch (self.spec.stem_kind) {
            .conv1d_2x => {
                T = (t_stft + 1) / 2;
                const x_ct = try sc.alloc(f32, n_mels * t_stft);
                for (0..t_stft) |t| for (0..n_mels) |c| {
                    x_ct[c * t_stft + t] = features[t * n_mels + c];
                };
                const y_ct = try sc.alloc(f32, D * T);
                k_conv.conv1d(y_ct, x_ct, self.stem.conv1d_w.?, self.stem.conv1d_b.?, n_mels, t_stft, D, 3, 2, 1, 1, 1, 1);
                act.siluInplace(y_ct);
                h = try sc.alloc(f32, T * D);
                for (0..T) |t| for (0..D) |c| {
                    h[t * D + c] = y_ct[c * T + t];
                };
            },
            .dw_conv2d_2x, .conv2d_4x, .dw_conv2d_4x, .dw_conv2d_8x => {
                const mid = self.stem.mid;
                const t1 = (t_stft + 1) / 2;
                const f1 = (n_mels + 1) / 2;
                var cur = try sc.alloc(f32, mid * t1 * f1);
                conv2dK3S2P1(cur, features, self.stem.conv1_w.?, self.stem.conv1_b.?, 1, t_stft, n_mels, mid);
                act.siluInplace(cur);
                var cur_t = t1;
                var cur_f = f1;

                if (self.spec.stem_kind == .conv2d_4x) {
                    const t2 = (cur_t + 1) / 2;
                    const f2 = (cur_f + 1) / 2;
                    const nxt = try sc.alloc(f32, mid * t2 * f2);
                    conv2dK3S2P1(nxt, cur, self.stem.conv2_w.?, self.stem.conv2_b.?, mid, cur_t, cur_f, mid);
                    act.siluInplace(nxt);
                    cur = nxt;
                    cur_t = t2;
                    cur_f = f2;
                } else if (self.spec.stem_kind == .dw_conv2d_4x or self.spec.stem_kind == .dw_conv2d_8x) {
                    const t2 = (cur_t + 1) / 2;
                    const f2 = (cur_f + 1) / 2;
                    const dw = try sc.alloc(f32, mid * t2 * f2);
                    dwConv2dK3S2P1(dw, cur, self.stem.dw2_w.?, self.stem.dw2_b.?, mid, cur_t, cur_f);
                    const pw = try sc.alloc(f32, mid * t2 * f2);
                    pwConv2d(pw, dw, self.stem.pw2_w.?, self.stem.pw2_b.?, mid, mid, t2 * f2);
                    act.siluInplace(pw);
                    cur = pw;
                    cur_t = t2;
                    cur_f = f2;
                }

                if (self.spec.stem_kind == .dw_conv2d_8x) {
                    const t3 = (cur_t + 1) / 2;
                    const f3 = (cur_f + 1) / 2;
                    const dw = try sc.alloc(f32, mid * t3 * f3);
                    dwConv2dK3S2P1(dw, cur, self.stem.dw3_w.?, self.stem.dw3_b.?, mid, cur_t, cur_f);
                    const pw = try sc.alloc(f32, mid * t3 * f3);
                    pwConv2d(pw, dw, self.stem.pw3_w.?, self.stem.pw3_b.?, mid, mid, t3 * f3);
                    act.siluInplace(pw);
                    cur = pw;
                    cur_t = t3;
                    cur_f = f3;
                }

                T = cur_t;
                const flat_dim = mid * cur_f;
                // Transpose [mid, T, cur_f] -> [T, mid * cur_f]
                const flat = try sc.alloc(f32, T * flat_dim);
                for (0..T) |t| {
                    for (0..mid) |c| {
                        const src = cur[(c * T + t) * cur_f ..][0..cur_f];
                        @memcpy(flat[t * flat_dim + c * cur_f ..][0..cur_f], src);
                    }
                }
                h = try sc.alloc(f32, T * D);
                k_mm.linearWeight(h, flat, self.stem.out_proj_w.?, self.stem.out_proj_b.?, T, flat_dim, D);
            },
        }
        k_ln.layerNorm(h, T, D, self.stem.norm_w, self.stem.norm_b, LN_EPS);

        // Precompute RoPE cos/sin tables [T, head_dim]
        const head_dim = D / self.spec.num_heads;
        const half = head_dim / 2;
        const rope_cos = try sc.alloc(f32, T * half);
        const rope_sin = try sc.alloc(f32, T * half);
        if (self.spec.use_rope) {
            for (0..half) |k| {
                const inv_freq: f32 = 1.0 / std.math.pow(f32, 10000.0, @as(f32, @floatFromInt(k)) / @as(f32, @floatFromInt(@max(half, 1))));
                for (0..T) |t| {
                    const ang = @as(f32, @floatFromInt(t)) * inv_freq;
                    rope_cos[t * half + k] = @cos(ang);
                    rope_sin[t * half + k] = @sin(ang);
                }
            }
        }

        // 4. Conformer blocks (untied OR Depth-Conditioned Looped + Iterative Draft-and-Refine)
        const is_8x = self.spec.stem_kind == .dw_conv2d_8x;
        if (self.spec.num_loops > 1) {
            const num_stem = self.spec.num_stem_blocks;
            const num_core = self.spec.num_blocks - num_stem;
            const rank = self.spec.loop_lora_rank;

            for (0..num_stem) |s_idx| {
                try self.runBlock(sc, h, T, self.blocks[s_idx], rope_cos, rope_sin);
            }

            if (num_stem > 0 and !is_8x and self.phoneme_head_w != null and (self.text_head_w == null or self.spec.phoneme_guides_text)) {
                if (self.sc_phoneme_w) |scw| {
                    const Vp = self.spec.num_phoneme_classes;
                    const ph_probs = try sc.alloc(f32, T * Vp);
                    k_mm.linearWeight(ph_probs, h, self.phoneme_head_w.?, self.phoneme_head_b.?, T, D, Vp);
                    k_soft.softmax(ph_probs, T, Vp, null);
                    const delta = try sc.alloc(f32, T * D);
                    k_mm.linearWeight(delta, ph_probs, scw, self.sc_phoneme_b.?, T, Vp, D);
                    for (h, delta) |*dst, d| dst.* += d;
                }
            }

            const h_stem = if (self.loop_anchor_gate != null) try sc.dupe(f32, h) else &[_]f32{};

            for (0..self.spec.num_loops) |r| {
                if (r > 0) {
                    if (self.loop_anchor_gate) |ag| {
                        const gate = ag[(r - 1) * D ..][0..D];
                        for (0..T) |t| {
                            const row = h[t * D ..][0..D];
                            const srow = h_stem[t * D ..][0..D];
                            for (0..D) |d| {
                                row[d] += gate[d] * srow[d];
                            }
                        }
                    }
                }
                for (0..num_core) |c_idx| {
                    const step_idx = r * num_core + c_idx;
                    const gamma = self.loop_film_gamma.?[step_idx * D ..][0..D];
                    const beta = self.loop_film_beta.?[step_idx * D ..][0..D];
                    for (0..T) |t| {
                        const row = h[t * D ..][0..D];
                        for (0..D) |d| {
                            row[d] = row[d] * (1.0 + gamma[d]) + beta[d];
                        }
                    }

                    const h_mod = if (self.loop_loras.len > 0) try sc.dupe(f32, h) else &[_]f32{};
                    try self.runBlock(sc, h, T, self.blocks[num_stem + c_idx], rope_cos, rope_sin);

                    if (self.loop_loras.len > 0) {
                        const lora = self.loop_loras[step_idx];
                        const l_mid = try sc.alloc(f32, T * rank);
                        k_mm.linearWeight(l_mid, h_mod, lora.down_w, null, T, D, rank);
                        const l_out = try sc.alloc(f32, T * D);
                        k_mm.linearWeight(l_out, l_mid, lora.up_w, null, T, rank, D);
                        for (h, l_out) |*dst, dv| dst.* += dv;
                    }
                }

                if (r + 1 < self.spec.num_loops and self.spec.self_conditioned) {
                    if (self.text_head_w != null) {
                        if (self.sc_text_w) |scw| {
                            const Vt = self.spec.num_text_classes;
                            const tx_probs = try sc.alloc(f32, T * Vt);
                            k_mm.linearWeight(tx_probs, h, self.text_head_w.?, self.text_head_b.?, T, D, Vt);
                            k_soft.softmax(tx_probs, T, Vt, null);
                            const delta = try sc.alloc(f32, T * D);
                            k_mm.linearWeight(delta, tx_probs, scw, self.sc_text_b.?, T, Vt, D);
                            for (h, delta) |*dst, d| dst.* += d;
                        }
                    } else if (self.phoneme_head_w != null and !is_8x) {
                        if (self.sc_phoneme_w) |scw| {
                            const Vp = self.spec.num_phoneme_classes;
                            const ph_probs = try sc.alloc(f32, T * Vp);
                            k_mm.linearWeight(ph_probs, h, self.phoneme_head_w.?, self.phoneme_head_b.?, T, D, Vp);
                            k_soft.softmax(ph_probs, T, Vp, null);
                            const delta = try sc.alloc(f32, T * D);
                            k_mm.linearWeight(delta, ph_probs, scw, self.sc_phoneme_b.?, T, Vp, D);
                            for (h, delta) |*dst, d| dst.* += d;
                        }
                    }
                }
            }
        } else {
            for (0..self.spec.num_blocks) |idx| {
                try self.runBlock(sc, h, T, self.blocks[idx], rope_cos, rope_sin);

                const is_ic = idx < 64 and ((self.spec.interctc_mask & (@as(u64, 1) << @intCast(idx))) != 0);
                if (is_ic and self.spec.self_conditioned) {
                    const use_ph = !is_8x and self.phoneme_head_w != null and (self.text_head_w == null or (self.spec.phoneme_guides_text and idx == self.spec.first_interctc));
                    const use_tx = self.text_head_w != null and (is_8x or !self.spec.phoneme_guides_text or idx > self.spec.first_interctc or self.spec.interctc_count == 1);

                    if (use_ph) {
                        if (self.sc_phoneme_w) |scw| {
                            const Vp = self.spec.num_phoneme_classes;
                            const ph_probs = try sc.alloc(f32, T * Vp);
                            k_mm.linearWeight(ph_probs, h, self.phoneme_head_w.?, self.phoneme_head_b.?, T, D, Vp);
                            k_soft.softmax(ph_probs, T, Vp, null);
                            const delta = try sc.alloc(f32, T * D);
                            k_mm.linearWeight(delta, ph_probs, scw, self.sc_phoneme_b.?, T, Vp, D);
                            for (h, delta) |*dst, d| dst.* += d;
                        }
                    }
                    if (use_tx) {
                        if (self.sc_text_w) |scw| {
                            const Vt = self.spec.num_text_classes;
                            const tx_probs = try sc.alloc(f32, T * Vt);
                            k_mm.linearWeight(tx_probs, h, self.text_head_w.?, self.text_head_b.?, T, D, Vt);
                            k_soft.softmax(tx_probs, T, Vt, null);
                            const delta = try sc.alloc(f32, T * D);
                            k_mm.linearWeight(delta, tx_probs, scw, self.sc_text_b.?, T, Vt, D);
                            for (h, delta) |*dst, d| dst.* += d;
                        }
                    }
                }
            }
        }

        // 5. Dual-head final projections + LogSoftmax
        if (out.text_log_probs) |dst| {
            if (self.text_head_w) |tw| {
                const Vt = self.spec.num_text_classes;
                k_mm.linearWeight(dst[0 .. T * Vt], h, tw, self.text_head_b.?, T, D, Vt);
                k_soft.logSoftmax(dst[0 .. T * Vt], T, Vt);
            }
        }

        var T_ph = T;
        if (out.phoneme_log_probs) |dst| {
            if (self.phoneme_head_w) |pw| {
                const Vp = self.spec.num_phoneme_classes;
                if (self.phoneme_up_w) |up_w| {
                    // Exact 8x -> 4x nearest repeat_interleave(2) + depthwise conv1d k=3 + SiLU
                    T_ph = ((t_stft + 1) / 2 + 1) / 2;
                    const x_up_ct = try sc.alloc(f32, D * T_ph);
                    for (0..T_ph) |t| {
                        const src_t = @min(t / 2, T - 1);
                        for (0..D) |c| {
                            x_up_ct[c * T_ph + t] = h[src_t * D + c];
                        }
                    }
                    const conv_ct = try sc.alloc(f32, D * T_ph);
                    k_conv.conv1d(conv_ct, x_up_ct, up_w, self.phoneme_up_b.?, D, T_ph, D, 3, 1, 1, 1, 1, D);
                    act.siluInplace(conv_ct);
                    const x_up = try sc.alloc(f32, T_ph * D);
                    for (0..T_ph) |t| for (0..D) |c| {
                        x_up[t * D + c] = conv_ct[c * T_ph + t];
                    };
                    k_mm.linearWeight(dst[0 .. T_ph * Vp], x_up, pw, self.phoneme_head_b.?, T_ph, D, Vp);
                    k_soft.logSoftmax(dst[0 .. T_ph * Vp], T_ph, Vp);
                } else {
                    k_mm.linearWeight(dst[0 .. T * Vp], h, pw, self.phoneme_head_b.?, T, D, Vp);
                    k_soft.logSoftmax(dst[0 .. T * Vp], T, Vp);
                }
            }
        } else if (self.phoneme_up_w != null) {
            T_ph = ((t_stft + 1) / 2 + 1) / 2;
        }

        return .{ .text_frames = T, .phoneme_frames = T_ph };
    }

    fn runFfn(self: *const AsrV4, sc: std.mem.Allocator, h: []f32, T: usize, ff: FfnWeights) !void {
        const D = self.spec.d_model;
        const hidden_dim = ff.hidden_dim;
        const norm = try sc.dupe(f32, h);
        k_ln.layerNorm(norm, T, D, ff.norm_w, ff.norm_b, LN_EPS);

        const mid = try sc.alloc(f32, T * hidden_dim);
        if (self.spec.swiglu) {
            const proj = try sc.alloc(f32, T * 2 * hidden_dim);
            k_mm.linearWeight(proj, norm, ff.fc1_w, ff.fc1_b, T, D, 2 * hidden_dim);
            for (0..T) |t| {
                const row = proj[t * 2 * hidden_dim ..];
                const out_row = mid[t * hidden_dim ..][0..hidden_dim];
                for (0..hidden_dim) |j| {
                    out_row[j] = act.silu(row[j]) * row[hidden_dim + j];
                }
            }
        } else {
            k_mm.linearWeight(mid, norm, ff.fc1_w, ff.fc1_b, T, D, hidden_dim);
            act.siluInplace(mid);
        }

        const out = try sc.alloc(f32, T * D);
        k_mm.linearWeight(out, mid, ff.fc2_w, ff.fc2_b, T, hidden_dim, D);
        for (h, out) |*dst, v| dst.* += 0.5 * v;
    }

    fn runAttn(
        self: *const AsrV4,
        sc: std.mem.Allocator,
        h: []f32,
        T: usize,
        attn: AttnWeights,
        rope_cos: []const f32,
        rope_sin: []const f32,
    ) !void {
        const D = self.spec.d_model;
        const H = self.spec.num_heads;
        const Dh = D / H;
        const half = Dh / 2;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(Dh)));

        const norm = try sc.dupe(f32, h);
        k_ln.layerNorm(norm, T, D, attn.norm_w, attn.norm_b, LN_EPS);

        const qkv = try sc.alloc(f32, T * 3 * D);
        k_mm.linearWeight(qkv, norm, attn.qkv_w, attn.qkv_b, T, D, 3 * D);

        // Apply RoPE in-place to Q and K
        if (self.spec.use_rope) {
            for (0..T) |t| {
                const cos_t = rope_cos[t * half ..][0..half];
                const sin_t = rope_sin[t * half ..][0..half];
                for (0..H) |head| {
                    const q = qkv[t * 3 * D + head * Dh ..][0..Dh];
                    const k = qkv[t * 3 * D + D + head * Dh ..][0..Dh];
                    for (0..half) |j| {
                        const q1 = q[j];
                        const q2 = q[half + j];
                        q[j] = q1 * cos_t[j] - q2 * sin_t[j];
                        q[half + j] = q2 * cos_t[j] + q1 * sin_t[j];
                        const k1 = k[j];
                        const k2 = k[half + j];
                        k[j] = k1 * cos_t[j] - k2 * sin_t[j];
                        k[half + j] = k2 * cos_t[j] + k1 * sin_t[j];
                    }
                }
            }
        }

        const context = try sc.alloc(f32, T * D);
        const scores = try sc.alloc(f32, T);
        for (0..H) |head| {
            const qoff = head * Dh;
            const koff = D + head * Dh;
            const voff = 2 * D + head * Dh;
            for (0..T) |i| {
                const query = qkv[i * 3 * D + qoff ..][0..Dh];
                for (0..T) |j| {
                    const key = qkv[j * 3 * D + koff ..][0..Dh];
                    scores[j] = k_mm.dot(query, key, Dh) * scale;
                }
                k_soft.softmaxRow(scores, null);
                const crow = context[i * D + qoff ..][0..Dh];
                @memset(crow, 0);
                for (0..T) |j| {
                    k_mm.axpy(crow, scores[j], qkv[j * 3 * D + voff ..][0..Dh], Dh);
                }
            }
        }

        const out = try sc.alloc(f32, T * D);
        k_mm.linearWeight(out, context, attn.out_w, attn.out_b, T, D, D);
        for (h, out) |*dst, v| dst.* += v;
    }

    fn runConv(self: *const AsrV4, sc: std.mem.Allocator, h: []f32, T: usize, conv: ConvWeights) !void {
        const D = self.spec.d_model;
        const K = self.spec.kernel_size;

        const norm = try sc.dupe(f32, h);
        k_ln.layerNorm(norm, T, D, conv.norm_w, conv.norm_b, LN_EPS);

        // Pointwise1: [T, D] -> [T, 2D] via packed SIMD linear, then GLU -> [D, T]
        const pw1 = try sc.alloc(f32, T * 2 * D);
        k_mm.linearWeight(pw1, norm, conv.pw1_w, conv.pw1_b, T, D, 2 * D);

        const gated_ct = try sc.alloc(f32, D * T);
        for (0..T) |t| {
            const row = pw1[t * 2 * D ..];
            for (0..D) |c| {
                gated_ct[c * T + t] = row[c] * act.sigmoid(row[D + c]);
            }
        }

        const dw_ct = try sc.alloc(f32, D * T);
        if (self.spec.multiscale_conv) {
            const half_d = D / 2;
            const rem_d = D - half_d;
            k_conv.conv1d(dw_ct[0 .. half_d * T], gated_ct[0 .. half_d * T], conv.dw_short_w.?, conv.dw_short_b.?, half_d, T, half_d, 7, 1, 3, 3, 1, half_d);
            k_conv.conv1d(dw_ct[half_d * T .. D * T], gated_ct[half_d * T .. D * T], conv.dw_long_w.?, conv.dw_long_b.?, rem_d, T, rem_d, 23, 1, 11, 11, 1, rem_d);
        } else {
            k_conv.conv1d(dw_ct, gated_ct, conv.dw_w.?, conv.dw_b.?, D, T, D, K, 1, K / 2, K / 2, 1, D);
        }

        // Transpose [D, T] -> [T, D], per-frame LayerNorm + SiLU, then Pointwise2 via packed SIMD linear!
        const dw_tc = try sc.alloc(f32, T * D);
        for (0..T) |t| for (0..D) |c| {
            dw_tc[t * D + c] = dw_ct[c * T + t];
        };
        k_ln.layerNorm(dw_tc, T, D, conv.dw_norm_w, conv.dw_norm_b, LN_EPS);
        act.siluInplace(dw_tc);

        const out = try sc.alloc(f32, T * D);
        k_mm.linearWeight(out, dw_tc, conv.pw2_w, conv.pw2_b, T, D, D);
        for (h, out) |*dst, v| dst.* += v;
    }

    fn runBlock(
        self: *const AsrV4,
        sc: std.mem.Allocator,
        h: []f32,
        T: usize,
        blk: BlockWeights,
        rope_cos: []const f32,
        rope_sin: []const f32,
    ) !void {
        try self.runFfn(sc, h, T, blk.ffn1);
        try self.runAttn(sc, h, T, blk.attn, rope_cos, rope_sin);
        try self.runConv(sc, h, T, blk.conv);
        try self.runFfn(sc, h, T, blk.ffn2);
        k_ln.layerNorm(h, T, self.spec.d_model, blk.final_norm_w, blk.final_norm_b, LN_EPS);
    }
};

// -------------------- 2D Conv & Procedural Audio Helpers -------------------- //

fn conv2dK3S2P1(
    out: []f32,
    x: []const f32,
    w: []const f32,
    b: []const f32,
    c_in: usize,
    h_in: usize,
    w_in: usize,
    c_out: usize,
) void {
    const h_out = (h_in + 1) / 2;
    const w_out = (w_in + 1) / 2;
    for (0..c_out) |oc| {
        const bias = b[oc];
        for (0..h_out) |oh| {
            const ih0: isize = @as(isize, @intCast(oh * 2)) - 1;
            for (0..w_out) |ow| {
                const iw0: isize = @as(isize, @intCast(ow * 2)) - 1;
                var acc: f32 = bias;
                for (0..c_in) |ic| {
                    const xbase = ic * h_in * w_in;
                    const wbase = (oc * c_in + ic) * 9;
                    for (0..3) |kh| {
                        const ih = ih0 + @as(isize, @intCast(kh));
                        if (ih < 0 or ih >= @as(isize, @intCast(h_in))) continue;
                        const xrow = xbase + @as(usize, @intCast(ih)) * w_in;
                        for (0..3) |kw| {
                            const iw = iw0 + @as(isize, @intCast(kw));
                            if (iw < 0 or iw >= @as(isize, @intCast(w_in))) continue;
                            acc += x[xrow + @as(usize, @intCast(iw))] * w[wbase + kh * 3 + kw];
                        }
                    }
                }
                out[(oc * h_out + oh) * w_out + ow] = acc;
            }
        }
    }
}

fn dwConv2dK3S2P1(
    out: []f32,
    x: []const f32,
    w: []const f32,
    b: []const f32,
    ch: usize,
    h_in: usize,
    w_in: usize,
) void {
    const h_out = (h_in + 1) / 2;
    const w_out = (w_in + 1) / 2;
    for (0..ch) |c| {
        const bias = b[c];
        const xbase = c * h_in * w_in;
        const wbase = c * 9;
        for (0..h_out) |oh| {
            const ih0: isize = @as(isize, @intCast(oh * 2)) - 1;
            for (0..w_out) |ow| {
                const iw0: isize = @as(isize, @intCast(ow * 2)) - 1;
                var acc: f32 = bias;
                for (0..3) |kh| {
                    const ih = ih0 + @as(isize, @intCast(kh));
                    if (ih < 0 or ih >= @as(isize, @intCast(h_in))) continue;
                    const xrow = xbase + @as(usize, @intCast(ih)) * w_in;
                    for (0..3) |kw| {
                        const iw = iw0 + @as(isize, @intCast(kw));
                        if (iw < 0 or iw >= @as(isize, @intCast(w_in))) continue;
                        acc += x[xrow + @as(usize, @intCast(iw))] * w[wbase + kh * 3 + kw];
                    }
                }
                out[(c * h_out + oh) * w_out + ow] = acc;
            }
        }
    }
}

fn pwConv2d(out: []f32, x: []const f32, w: []const f32, b: []const f32, c_in: usize, c_out: usize, spatial: usize) void {
    for (0..c_out) |oc| {
        const bias = b[oc];
        const orow = out[oc * spatial ..][0..spatial];
        @memset(orow, bias);
        for (0..c_in) |ic| {
            k_mm.axpy(orow, w[oc * c_in + ic], x[ic * spatial ..][0..spatial], spatial);
        }
    }
}

inline fn cleanSample(v: f32) f32 {
    return if (std.math.isFinite(v)) v else 0.0;
}

fn reflectIndex(idx: isize, n: usize) usize {
    if (n <= 1) return 0;
    const period: isize = @intCast(2 * (n - 1));
    var r = @mod(idx, period);
    if (r < 0) r += period;
    const nm1: isize = @intCast(n - 1);
    if (r > nm1) r = period - r;
    return @intCast(r);
}

fn reflectPad(dst: []f32, src: []const f32, pad: usize) void {
    const n = src.len;
    if (n == 0) {
        @memset(dst, 0);
        return;
    }
    for (0..pad) |i| {
        const idx: isize = @as(isize, @intCast(i)) - @as(isize, @intCast(pad));
        dst[i] = cleanSample(src[reflectIndex(idx, n)]);
    }
    for (src, 0..) |v, k| dst[pad + k] = cleanSample(v);
    for (0..pad) |j| {
        const idx: isize = @as(isize, @intCast(n + j));
        dst[pad + n + j] = cleanSample(src[reflectIndex(idx, n)]);
    }
}

fn buildStftBasis(alloc: std.mem.Allocator, imag: bool) ![]f32 {
    const buf = try alloc.alloc(f32, N_FREQ * N_FFT);
    const two_pi: f64 = 2.0 * std.math.pi;
    const nf: f64 = @floatFromInt(N_FFT);
    for (0..N_FFT) |n| {
        // Periodic Hann window matching torch.hann_window(400)
        const win = 0.5 * (1.0 - @cos(two_pi * @as(f64, @floatFromInt(n)) / nf));
        for (0..N_FREQ) |f| {
            const ang = two_pi * @as(f64, @floatFromInt(f * n)) / nf;
            const v = if (imag) -win * @sin(ang) else win * @cos(ang);
            buf[f * N_FFT + n] = @floatCast(v);
        }
    }
    return buf;
}

fn hzToMelSlaney(freq_hz: f64) f64 {
    const f_sp: f64 = 200.0 / 3.0;
    const min_log_hz: f64 = 1000.0;
    const min_log_mel: f64 = min_log_hz / f_sp;
    const log_step: f64 = @log(6.4) / 27.0;
    if (freq_hz >= min_log_hz) return min_log_mel + @log(freq_hz / min_log_hz) / log_step;
    return freq_hz / f_sp;
}

fn melToHzSlaney(mel: f64) f64 {
    const f_sp: f64 = 200.0 / 3.0;
    const min_log_hz: f64 = 1000.0;
    const min_log_mel: f64 = min_log_hz / f_sp;
    const log_step: f64 = @log(6.4) / 27.0;
    if (mel >= min_log_mel) return min_log_hz * @exp(log_step * (mel - min_log_mel));
    return mel * f_sp;
}

/// Builds Slaney mel filterbank [n_mels, N_FREQ] matching `features.py:_mel_filterbank_cpu`.
fn buildSlaneyMelFilterbankTransposed(
    alloc: std.mem.Allocator,
    sr: usize,
    n_fft: usize,
    n_mels: usize,
    f_min: f32,
    f_max: f32,
) ![]f32 {
    const n_freqs = n_fft / 2 + 1;
    const fb = try alloc.alloc(f32, n_mels * n_freqs);
    @memset(fb, 0);

    const hz_pts = try alloc.alloc(f64, n_mels + 2);
    defer alloc.free(hz_pts);
    const bins = try alloc.alloc(usize, n_mels + 2);
    defer alloc.free(bins);

    const f_hi = @min(@as(f64, f_max), @as(f64, @floatFromInt(sr)) / 2.0);
    const mel_min = hzToMelSlaney(@as(f64, f_min));
    const mel_max = hzToMelSlaney(f_hi);
    for (0..n_mels + 2) |i| {
        const frac = @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(n_mels + 1));
        const hz = melToHzSlaney(mel_min + frac * (mel_max - mel_min));
        hz_pts[i] = hz;
        const b_f = @floor(@as(f64, @floatFromInt(n_fft + 1)) * hz / @as(f64, @floatFromInt(sr)));
        const b_i: isize = @intFromFloat(b_f);
        bins[i] = @intCast(std.math.clamp(b_i, @as(isize, 0), @as(isize, @intCast(n_freqs - 1))));
    }

    for (0..n_mels) |i| {
        const left = bins[i];
        const center = @min(@max(bins[i + 1], left + 1), n_freqs - 1);
        const right = @min(@max(bins[i + 2], center + 1), n_freqs);
        const scale = 2.0 / @max(hz_pts[i + 2] - hz_pts[i], 1e-10);
        if (center > left) {
            for (left..center) |f| {
                const tri = @as(f64, @floatFromInt(f - left)) / @as(f64, @floatFromInt(center - left));
                fb[i * n_freqs + f] = @floatCast(tri * scale);
            }
        }
        if (right > center) {
            for (center..right) |f| {
                const tri = @as(f64, @floatFromInt(right - f)) / @as(f64, @floatFromInt(right - center));
                fb[i * n_freqs + f] = @floatCast(tri * scale);
            }
        }
    }
    return fb;
}

const t_ = std.testing;
const k_reduce = @import("../kernels/reduce.zig");

test "asr_v4 INT8 dual-head (dw_conv2d_8x + RoPE + procedural STFT/mel + CMVN + 4x IPA) matches PyTorch oracle" {
    const alloc = t_.allocator;
    var wpkg = try pkg.parse(alloc, @embedFile("fixture_asr_v4_model"));
    defer wpkg.deinit();
    var oracle = try pkg.parse(alloc, @embedFile("fixture_asr_v4_oracle"));
    defer oracle.deinit();

    var model = try AsrV4.init(alloc, &wpkg);
    defer model.deinit();

    const wav = try oracle.getF32(alloc, "waveform");
    defer alloc.free(wav);
    const ref_text = try oracle.getF32(alloc, "text_log_probs");
    defer alloc.free(ref_text);
    const ref_ph = try oracle.getF32(alloc, "phoneme_log_probs");
    defer alloc.free(ref_ph);

    const t_tx = model.spec.numTextFrames(wav.len);
    const t_ph = model.spec.numPhonemeFrames(wav.len);
    const got_text = try alloc.alloc(f32, t_tx * model.spec.num_text_classes);
    defer alloc.free(got_text);
    const got_ph = try alloc.alloc(f32, t_ph * model.spec.num_phoneme_classes);
    defer alloc.free(got_ph);

    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const lens = try model.forward(arena.allocator(), wav, .{
        .text_log_probs = got_text,
        .phoneme_log_probs = got_ph,
    });
    try t_.expectEqual(t_tx, lens.text_frames);
    try t_.expectEqual(t_ph, lens.phoneme_frames);
    try t_.expectEqual(ref_text.len, got_text.len);
    try t_.expectEqual(ref_ph.len, got_ph.len);

    var max_diff_t: f32 = 0;
    for (got_text, ref_text) |a, b| max_diff_t = @max(max_diff_t, @abs(a - b));
    var max_diff_p: f32 = 0;
    for (got_ph, ref_ph) |a, b| max_diff_p = @max(max_diff_p, @abs(a - b));
    try t_.expect(max_diff_t < 5e-3);
    try t_.expect(max_diff_p < 5e-3);

    const Vt = model.spec.num_text_classes;
    for (0..t_tx) |f| {
        try t_.expectEqual(
            k_reduce.argmax(ref_text[f * Vt ..][0..Vt]),
            k_reduce.argmax(got_text[f * Vt ..][0..Vt]),
        );
    }
    const Vp = model.spec.num_phoneme_classes;
    for (0..t_ph) |f| {
        try t_.expectEqual(
            k_reduce.argmax(ref_ph[f * Vp ..][0..Vp]),
            k_reduce.argmax(got_ph[f * Vp ..][0..Vp]),
        );
    }

    // Also verify very short audio (<200 samples) never panics in reflectPad!
    const tiny_wav = [_]f32{ 0.1, -0.2, 0.3, -0.1, 0.05 };
    const st = model.spec.numTextFrames(tiny_wav.len);
    const sp = model.spec.numPhonemeFrames(tiny_wav.len);
    const gt = try alloc.alloc(f32, st * Vt);
    defer alloc.free(gt);
    const gp = try alloc.alloc(f32, sp * Vp);
    defer alloc.free(gp);
    _ = try model.forward(arena.allocator(), &tiny_wav, .{ .text_log_probs = gt, .phoneme_log_probs = gp });
}
