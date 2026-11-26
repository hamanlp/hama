import fs from "node:fs";

import vocabData from "./assets/g2p_vocab.json" with { type: "json" };
import { clampUnit, readWavBytes, resampleSinc, toFloat32Mono } from "./audio.js";
import { ASR_OUTPUT_FRAME_SAMPLES, ctcPhonemeSpans, type PhonemeSpan } from "./ctc.js";
import { ASR_VOCAB, HamaEngine } from "./engine.js";
import { loadWasm, resolveModelBytes } from "./engine.node.js";

interface VocabularyLike {
  decoder: string[];
}

export interface ASRNodeOptions {
  modelPath?: string;
  vocabPath?: string;
  sampleRate?: number;
  blankToken?: string;
  unkToken?: string;
  wordBoundaryToken?: string;
  temperature?: number;
  blankBias?: number;
  unkBias?: number;
  collapseRepeats?: boolean;
}

export interface ASRResult {
  phonemes: string[];
  phonemeText: string;
  wordPhonemeText: string;
  tokenIds: number[];
  frameTokenIds: number[];
  numFrames: number;
}

export interface CTCDecodeOptions {
  blankId: number;
  wordBoundaryToken: string;
  collapseRepeats?: boolean;
}

let asrEnginePromise: Promise<HamaEngine> | null = null;
const getAsrEngine = (): Promise<HamaEngine> => {
  if (asrEnginePromise == null) {
    asrEnginePromise = loadWasm()
      .then((w) => HamaEngine.fromBytes(w))
      .catch((err) => {
        asrEnginePromise = null;
        throw err;
      });
  }
  return asrEnginePromise;
};

export const decodeCtcTokens = (
  frameTokenIds: readonly number[],
  decoderTokens: readonly string[],
  options: CTCDecodeOptions,
): { tokenIds: number[]; phonemes: string[]; words: string[][] } => {
  const collapseRepeats = options.collapseRepeats ?? true;

  const tokenIds: number[] = [];
  let prev = -1;
  for (const tokenId of frameTokenIds) {
    if (collapseRepeats && tokenId === prev) {
      continue;
    }
    prev = tokenId;
    if (tokenId === options.blankId) {
      continue;
    }
    tokenIds.push(tokenId);
  }

  const rawTokens = tokenIds.map((tokenId) => decoderTokens[tokenId] ?? "<unk>");
  const phonemes = rawTokens.filter((token) => token !== options.wordBoundaryToken);
  const words: string[][] = [];
  let current: string[] = [];
  for (const token of rawTokens) {
    if (token === options.wordBoundaryToken) {
      if (current.length > 0) {
        words.push(current);
        current = [];
      }
      continue;
    }
    current.push(token);
  }
  if (current.length > 0) {
    words.push(current);
  }

  return { tokenIds, phonemes, words };
};

const loadDecoderTokens = (vocabPath?: string): string[] => {
  let vocab: VocabularyLike;
  if (vocabPath) {
    const raw = fs.readFileSync(vocabPath, "utf-8");
    vocab = JSON.parse(raw) as VocabularyLike;
  } else {
    vocab = vocabData as VocabularyLike;
  }
  if (!Array.isArray(vocab.decoder) || vocab.decoder.length === 0) {
    throw new Error("Invalid vocabulary JSON: missing decoder token list");
  }
  return [...vocab.decoder, "<wb>", "<blank>"];
};

export class ASRNodeModel {
  private readonly engine: HamaEngine;
  private readonly handle: number;
  private readonly decoderTokens: string[];
  private readonly blankId: number;
  private readonly unkId: number | null;
  private readonly wordBoundaryToken: string;
  private readonly temperature: number;
  private readonly blankBias: number;
  private readonly unkBias: number;
  private readonly collapseRepeats: boolean;
  private readonly sampleRate: number;

  private constructor(engine: HamaEngine, handle: number, options: Required<ASRNodeOptions>) {
    this.engine = engine;
    this.handle = handle;
    this.sampleRate = options.sampleRate;
    this.wordBoundaryToken = options.wordBoundaryToken;
    this.temperature = options.temperature;
    this.blankBias = options.blankBias;
    this.unkBias = options.unkBias;
    this.collapseRepeats = options.collapseRepeats;
    this.decoderTokens = loadDecoderTokens(options.vocabPath);
    this.blankId = this.decoderTokens.indexOf(options.blankToken);
    if (this.blankId < 0) {
      throw new Error(`blank token '${options.blankToken}' not found in decoder tokens`);
    }
    const unk = this.decoderTokens.indexOf(options.unkToken);
    this.unkId = unk >= 0 ? unk : null;
  }

  static async create(options: ASRNodeOptions = {}): Promise<ASRNodeModel> {
    const opts: Required<ASRNodeOptions> = {
      modelPath: options.modelPath ?? "",
      vocabPath: options.vocabPath ?? "",
      sampleRate: options.sampleRate ?? 16000,
      blankToken: options.blankToken ?? "<blank>",
      unkToken: options.unkToken ?? "<unk>",
      wordBoundaryToken: options.wordBoundaryToken ?? "<wb>",
      temperature: options.temperature ?? 0.95,
      blankBias: options.blankBias ?? -0.1,
      unkBias: options.unkBias ?? 0.0,
      collapseRepeats: options.collapseRepeats ?? true,
    };
    const engine = await getAsrEngine();
    const handle = engine.loadAsr(resolveModelBytes(options.modelPath || undefined, "asr_waveform.hama"));
    return new ASRNodeModel(engine, handle, opts);
  }

  get inputFormat(): "waveform" {
    return "waveform";
  }

  async transcribeWavFile(wavPath: string): Promise<ASRResult> {
    const { waveform, sampleRate } = readWavMono(wavPath);
    return this.transcribeWaveform(waveform, sampleRate);
  }

  async transcribeWaveform(
    waveform: readonly number[] | Float32Array,
    sampleRate: number,
  ): Promise<ASRResult> {
    const mono = toFloat32Mono(waveform);
    const resampled =
      sampleRate === this.sampleRate
        ? mono
        : resampleSinc(mono, sampleRate, this.sampleRate);
    const { logProbs, T, outLength } = this.engine.asrRun(this.handle, resampled);
    const numFrames = Math.max(0, Math.min(outLength, T));
    const frameTokenIds = this.argmaxFrames(logProbs, numFrames);
    const decoded = decodeCtcTokens(frameTokenIds, this.decoderTokens, {
      blankId: this.blankId,
      wordBoundaryToken: this.wordBoundaryToken,
      collapseRepeats: this.collapseRepeats,
    });
    return {
      phonemes: decoded.phonemes,
      phonemeText: decoded.phonemes.join(" "),
      wordPhonemeText: decoded.words.map((word) => word.join(" ")).join(" | "),
      tokenIds: decoded.tokenIds,
      frameTokenIds,
      numFrames,
    };
  }

  /** Approximate per-phoneme time spans (ms) from an ASRResult. */
  phonemeSpans(result: ASRResult): PhonemeSpan[] {
    return ctcPhonemeSpans(result.frameTokenIds, this.decoderTokens, {
      blankId: this.blankId,
      wordBoundaryToken: this.wordBoundaryToken,
      frameMs: (1000 * ASR_OUTPUT_FRAME_SAMPLES) / this.sampleRate,
      collapseRepeats: this.collapseRepeats,
    });
  }

  private argmaxFrames(logProbs: Float32Array, numFrames: number): number[] {
    const classes = ASR_VOCAB;
    const out: number[] = [];
    for (let t = 0; t < numFrames; t++) {
      let bestIdx = 0;
      let bestScore = -Infinity;
      const base = t * classes;
      for (let c = 0; c < classes; c++) {
        const raw = logProbs[base + c];
        const score =
          (this.temperature > 0 && Math.abs(this.temperature - 1.0) > 1e-8 ? raw / this.temperature : raw)
          + (c === this.blankId ? this.blankBias : 0.0)
          + (this.unkId !== null && c === this.unkId ? this.unkBias : 0.0);
        if (score > bestScore) {
          bestScore = score;
          bestIdx = c;
        }
      }
      out.push(bestIdx);
    }
    return out;
  }
}

const readWavMono = (wavPath: string): { waveform: Float32Array; sampleRate: number } => {
  const buf = fs.readFileSync(wavPath);
  return readWavBytes(new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength));
};

export { readWavBytes };
