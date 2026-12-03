// WASM-backed inference engine (the compiled Zig `hama.wasm`). Marshals inputs
// into the module's linear memory, calls the exported model functions, and reads
// outputs back. Used identically by the Node/Bun, browser, and Cloudflare Workers entry points.

interface WasmExports {
  memory: WebAssembly.Memory;
  hama_alloc: (len: number) => number;
  hama_free: (ptr: number, len: number) => void;
  hama_encoder_load: (data: number, len: number) => number;
  hama_encoder_run: (
    h: number, ids: number, t: number, length: number,
    eo: number, pk: number, hidden: number, mask: number, prev: number,
  ) => number;
  hama_decoder_load: (data: number, len: number) => number;
  hama_decoder_step: (
    h: number, token: bigint, eo: number, pk: number, mask: number, prev: number,
    hidden: number, positions: number, t: number,
    nextToken: number, attnArgmax: number, hiddenOut: number, prevOut: number,
  ) => number;
  hama_asr_load: (data: number, len: number) => number;
  hama_asr_num_frames: (n: number) => number;
  hama_asr_run: (h: number, wav: number, n: number, logProbs: number, outLen: number) => number;
  hama_p2g_load: (data: number, len: number) => number;
  hama_p2g_greedy: (
    h: number, prefixIds: number, prefixLen: number, maxNew: number, eos: bigint, pad: bigint, out: number,
  ) => bigint;
  hama_p2g_greedy_align: (
    h: number, prefixIds: number, prefixLen: number, maxNew: number, eos: bigint, pad: bigint,
    out: number, outAlign: number,
  ) => bigint;
  hama_encoder_free?: (h: number) => void;
  hama_decoder_free?: (h: number) => void;
  hama_asr_free?: (h: number) => void;
  hama_p2g_free?: (h: number) => void;
  hama_asr_v4_load: (data: number, len: number) => number;
  hama_asr_v4_free: (h: number) => void;
  hama_asr_v4_text_vocab: (h: number) => number;
  hama_asr_v4_phoneme_vocab: (h: number) => number;
  hama_asr_v4_num_text_frames: (h: number, n: number) => number;
  hama_asr_v4_num_phoneme_frames: (h: number, n: number) => number;
  hama_asr_v4_subsample_factor?: (h: number) => number;
  hama_asr_v4_meta_ptr?: (h: number) => number;
  hama_asr_v4_meta_len?: (h: number) => number;
  hama_asr_v4_run: (
    h: number, wav: number, n: number,
    textLogProbs: number, phonemeLogProbs: number,
    outTextFrames: number, outPhonemeFrames: number,
  ) => number;
}

export const ENC_FEAT = 192;
export const ENC_HID = 96;
export const DEC_HID = 96;
export const ASR_VOCAB = 191;

export interface EncoderOut {
  encoderOutputs: Float32Array;
  projectedKeys: Float32Array;
  hidden: Float32Array;
  mask: Uint8Array;
  prevAttn: Float32Array;
  T: number;
}

export interface DecoderOut {
  nextToken: number;
  attnArgmax: number;
  hiddenOut: Float32Array;
  prevOut: Float32Array;
}

export class HamaEngine {
  private ex: WasmExports;

  private constructor(ex: WasmExports) {
    this.ex = ex;
  }

  static async fromBytes(wasm: Uint8Array | ArrayBuffer | WebAssembly.Module): Promise<HamaEngine> {
    if (wasm instanceof WebAssembly.Module) {
      const instance = await WebAssembly.instantiate(wasm, {});
      return new HamaEngine(instance.exports as unknown as WasmExports);
    }
    const { instance } = await WebAssembly.instantiate(wasm as unknown as BufferSource, {});
    return new HamaEngine(instance.exports as unknown as WasmExports);
  }

  private alloc(byteLen: number): number {
    const ptr = this.ex.hama_alloc(byteLen) >>> 0;
    if (ptr === 0) throw new Error(`hama_alloc(${byteLen}) out of WASM memory`);
    return ptr;
  }

  private free(ptr: number, byteLen: number): void {
    if (ptr !== 0) this.ex.hama_free(ptr >>> 0, byteLen);
  }

  private writeBytes(ptr: number, src: Uint8Array): void {
    if (src.length === 0) return;
    new Uint8Array(this.ex.memory.buffer, ptr >>> 0, src.length).set(src);
  }
  private writeF32(ptr: number, src: Float32Array): void {
    if (src.length === 0) return;
    new Float32Array(this.ex.memory.buffer, ptr >>> 0, src.length).set(src);
  }
  private writeI64(ptr: number, src: BigInt64Array): void {
    if (src.length === 0) return;
    new BigInt64Array(this.ex.memory.buffer, ptr >>> 0, src.length).set(src);
  }
  private readF32(ptr: number, len: number): Float32Array {
    if (len === 0) return new Float32Array(0);
    return new Float32Array(this.ex.memory.buffer, ptr >>> 0, len).slice();
  }
  private readU8(ptr: number, len: number): Uint8Array {
    if (len === 0) return new Uint8Array(0);
    return new Uint8Array(this.ex.memory.buffer, ptr >>> 0, len).slice();
  }
  private readI64(ptr: number, len: number): BigInt64Array {
    if (len === 0) return new BigInt64Array(0);
    return new BigInt64Array(this.ex.memory.buffer, ptr >>> 0, len).slice();
  }

  private loadModel(kind: "encoder" | "decoder" | "asr" | "p2g", bytes: Uint8Array): number {
    const ptr = this.alloc(bytes.length);
    try {
      this.writeBytes(ptr, bytes);
      const fn = kind === "encoder" ? this.ex.hama_encoder_load
        : kind === "decoder" ? this.ex.hama_decoder_load
          : kind === "asr" ? this.ex.hama_asr_load
            : this.ex.hama_p2g_load;
      const h = fn(ptr, bytes.length) >>> 0;
      if (h === 0) throw new Error(`hama_${kind}_load failed`);
      return h;
    } finally {
      this.free(ptr, bytes.length);
    }
  }

  loadEncoder(bytes: Uint8Array): number { return this.loadModel("encoder", bytes); }
  loadDecoder(bytes: Uint8Array): number { return this.loadModel("decoder", bytes); }
  loadAsr(bytes: Uint8Array): number { return this.loadModel("asr", bytes); }
  loadP2g(bytes: Uint8Array): number { return this.loadModel("p2g", bytes); }

  freeEncoder(h: number): void { if (h !== 0) this.ex.hama_encoder_free?.(h >>> 0); }
  freeDecoder(h: number): void { if (h !== 0) this.ex.hama_decoder_free?.(h >>> 0); }
  freeAsr(h: number): void { if (h !== 0) this.ex.hama_asr_free?.(h >>> 0); }
  freeP2g(h: number): void { if (h !== 0) this.ex.hama_p2g_free?.(h >>> 0); }

  p2gGreedy(h: number, prefixIds: BigInt64Array, maxNew: number, eos: number, pad: number): number[] {
    const P = prefixIds.length;
    let pPtr = 0, outPtr = 0;
    try {
      pPtr = this.alloc(P * 8);
      outPtr = this.alloc(maxNew * 8);
      this.writeI64(pPtr, prefixIds);
      const n = Number(this.ex.hama_p2g_greedy(h >>> 0, pPtr, P, maxNew, BigInt(eos), BigInt(pad), outPtr));
      if (n < 0) throw new Error("hama_p2g_greedy failed");
      return Array.from(this.readI64(outPtr, n), Number);
    } finally {
      this.free(pPtr, P * 8);
      this.free(outPtr, maxNew * 8);
    }
  }

  p2gGreedyAlign(
    h: number, prefixIds: BigInt64Array, maxNew: number, eos: number, pad: number,
  ): { ids: number[]; align: number[] } {
    const P = prefixIds.length;
    let pPtr = 0, outPtr = 0, alignPtr = 0;
    try {
      pPtr = this.alloc(P * 8);
      outPtr = this.alloc(maxNew * 8);
      alignPtr = this.alloc(maxNew * 8);
      this.writeI64(pPtr, prefixIds);
      const n = Number(
        this.ex.hama_p2g_greedy_align(h >>> 0, pPtr, P, maxNew, BigInt(eos), BigInt(pad), outPtr, alignPtr),
      );
      if (n < 0) throw new Error("hama_p2g_greedy_align failed");
      const ids = Array.from(this.readI64(outPtr, n), Number);
      const align = Array.from(this.readI64(alignPtr, n), Number);
      return { ids, align };
    } finally {
      this.free(pPtr, P * 8);
      this.free(outPtr, maxNew * 8);
      this.free(alignPtr, maxNew * 8);
    }
  }

  encoderRun(h: number, ids: BigInt64Array, length: number): EncoderOut {
    const T = ids.length;
    let idsPtr = 0, eoPtr = 0, pkPtr = 0, hidPtr = 0, maskPtr = 0, prevPtr = 0;
    try {
      idsPtr = this.alloc(T * 8);
      eoPtr = this.alloc(T * ENC_FEAT * 4);
      pkPtr = this.alloc(T * ENC_HID * 4);
      hidPtr = this.alloc(2 * ENC_HID * 4);
      maskPtr = this.alloc(T);
      prevPtr = this.alloc(T * 4);
      this.writeI64(idsPtr, ids);
      const rc = this.ex.hama_encoder_run(h >>> 0, idsPtr, T, length, eoPtr, pkPtr, hidPtr, maskPtr, prevPtr);
      if (rc !== 0) throw new Error("hama_encoder_run failed");
      return {
        encoderOutputs: this.readF32(eoPtr, T * ENC_FEAT),
        projectedKeys: this.readF32(pkPtr, T * ENC_HID),
        hidden: this.readF32(hidPtr, 2 * ENC_HID),
        mask: this.readU8(maskPtr, T),
        prevAttn: this.readF32(prevPtr, T),
        T,
      };
    } finally {
      this.free(idsPtr, T * 8);
      this.free(eoPtr, T * ENC_FEAT * 4);
      this.free(pkPtr, T * ENC_HID * 4);
      this.free(hidPtr, 2 * ENC_HID * 4);
      this.free(maskPtr, T);
      this.free(prevPtr, T * 4);
    }
  }

  decoderStep(
    h: number, token: number, eo: Float32Array, pk: Float32Array, mask: Uint8Array,
    prev: Float32Array, hidden: Float32Array, positions: Float32Array,
  ): DecoderOut {
    const T = prev.length;
    let eoPtr = 0, pkPtr = 0, maskPtr = 0, prevPtr = 0, hidPtr = 0, posPtr = 0;
    let nextPtr = 0, attnPtr = 0, hidOutPtr = 0, prevOutPtr = 0;
    try {
      eoPtr = this.alloc(eo.length * 4);
      pkPtr = this.alloc(pk.length * 4);
      maskPtr = this.alloc(T);
      prevPtr = this.alloc(T * 4);
      hidPtr = this.alloc(hidden.length * 4);
      posPtr = this.alloc(T * 4);
      nextPtr = this.alloc(8);
      attnPtr = this.alloc(8);
      hidOutPtr = this.alloc(2 * DEC_HID * 4);
      prevOutPtr = this.alloc(T * 4);
      this.writeF32(eoPtr, eo);
      this.writeF32(pkPtr, pk);
      this.writeBytes(maskPtr, mask);
      this.writeF32(prevPtr, prev);
      this.writeF32(hidPtr, hidden);
      this.writeF32(posPtr, positions);
      const rc = this.ex.hama_decoder_step(
        h >>> 0, BigInt(token), eoPtr, pkPtr, maskPtr, prevPtr, hidPtr, posPtr, T,
        nextPtr, attnPtr, hidOutPtr, prevOutPtr,
      );
      if (rc !== 0) throw new Error("hama_decoder_step failed");
      return {
        nextToken: Number(this.readI64(nextPtr, 1)[0]),
        attnArgmax: Number(this.readI64(attnPtr, 1)[0]),
        hiddenOut: this.readF32(hidOutPtr, 2 * DEC_HID),
        prevOut: this.readF32(prevOutPtr, T),
      };
    } finally {
      this.free(eoPtr, eo.length * 4);
      this.free(pkPtr, pk.length * 4);
      this.free(maskPtr, T);
      this.free(prevPtr, T * 4);
      this.free(hidPtr, hidden.length * 4);
      this.free(posPtr, T * 4);
      this.free(nextPtr, 8);
      this.free(attnPtr, 8);
      this.free(hidOutPtr, 2 * DEC_HID * 4);
      this.free(prevOutPtr, T * 4);
    }
  }

  asrRun(h: number, wav: Float32Array): { logProbs: Float32Array; T: number; outLength: number } {
    const N = wav.length;
    const T = this.ex.hama_asr_num_frames(N) >>> 0;
    let wavPtr = 0, lpPtr = 0, olPtr = 0;
    try {
      wavPtr = this.alloc(N * 4);
      lpPtr = this.alloc(T * ASR_VOCAB * 4);
      olPtr = this.alloc(8);
      this.writeF32(wavPtr, wav);
      const rc = this.ex.hama_asr_run(h >>> 0, wavPtr, N, lpPtr, olPtr);
      if (rc < 0) throw new Error("hama_asr_run failed");
      const logProbs = this.readF32(lpPtr, T * ASR_VOCAB);
      const outLength = Number(this.readI64(olPtr, 1)[0]);
      return { logProbs, T, outLength };
    } finally {
      this.free(wavPtr, N * 4);
      this.free(lpPtr, T * ASR_VOCAB * 4);
      this.free(olPtr, 8);
    }
  }

  loadAsrV4(bytes: Uint8Array): number {
    const ptr = this.alloc(bytes.length);
    try {
      this.writeBytes(ptr, bytes);
      const h = this.ex.hama_asr_v4_load(ptr, bytes.length) >>> 0;
      if (h === 0) throw new Error("hama_asr_v4_load failed");
      return h;
    } finally {
      this.free(ptr, bytes.length);
    }
  }

  freeAsrV4(h: number): void {
    if (h !== 0) this.ex.hama_asr_v4_free(h >>> 0);
  }

  asrV4MetaJson(h: number): Record<string, unknown> {
    if (!this.ex.hama_asr_v4_meta_ptr || !this.ex.hama_asr_v4_meta_len) return {};
    const ptr = this.ex.hama_asr_v4_meta_ptr(h >>> 0) >>> 0;
    const len = this.ex.hama_asr_v4_meta_len(h >>> 0) >>> 0;
    if (ptr === 0 || len === 0) return {};
    const raw = this.readU8(ptr, len);
    return JSON.parse(new TextDecoder("utf-8").decode(raw)) as Record<string, unknown>;
  }

  asrV4SubsampleFactor(h: number): number {
    return this.ex.hama_asr_v4_subsample_factor ? (this.ex.hama_asr_v4_subsample_factor(h >>> 0) >>> 0) : 8;
  }

  asrV4Run(h: number, wav: Float32Array): {
    textLogProbs: Float32Array | null;
    textFrames: number;
    textVocab: number;
    phonemeLogProbs: Float32Array | null;
    phonemeFrames: number;
    phonemeVocab: number;
  } {
    const N = wav.length;
    const hh = h >>> 0;
    const textVocab = this.ex.hama_asr_v4_text_vocab(hh) >>> 0;
    const phonemeVocab = this.ex.hama_asr_v4_phoneme_vocab(hh) >>> 0;
    const nt = this.ex.hama_asr_v4_num_text_frames(hh, N) >>> 0;
    const np = this.ex.hama_asr_v4_num_phoneme_frames(hh, N) >>> 0;
    let wavPtr = 0, tPtr = 0, pPtr = 0, otPtr = 0, opPtr = 0;
    try {
      wavPtr = this.alloc(N * 4);
      tPtr = textVocab > 0 && nt > 0 ? this.alloc(nt * textVocab * 4) : 0;
      pPtr = phonemeVocab > 0 && np > 0 ? this.alloc(np * phonemeVocab * 4) : 0;
      otPtr = this.alloc(8);
      opPtr = this.alloc(8);
      this.writeF32(wavPtr, wav);
      const rc = this.ex.hama_asr_v4_run(hh, wavPtr, N, tPtr, pPtr, otPtr, opPtr);
      if (rc !== 0) throw new Error("hama_asr_v4_run failed");
      const textFrames = Number(this.readI64(otPtr, 1)[0]);
      const phonemeFrames = Number(this.readI64(opPtr, 1)[0]);
      const textLogProbs = tPtr !== 0 ? this.readF32(tPtr, textFrames * textVocab) : null;
      const phonemeLogProbs = pPtr !== 0 ? this.readF32(pPtr, phonemeFrames * phonemeVocab) : null;
      return { textLogProbs, textFrames, textVocab, phonemeLogProbs, phonemeFrames, phonemeVocab };
    } finally {
      this.free(wavPtr, N * 4);
      if (tPtr !== 0) this.free(tPtr, nt * textVocab * 4);
      if (pPtr !== 0) this.free(pPtr, np * phonemeVocab * 4);
      this.free(otPtr, 8);
      this.free(opPtr, 8);
    }
  }
}
