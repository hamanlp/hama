// Universal Tiny-ASR v4 Dual-Head model (Direct English BPE Text + 40ms Clean-IPA Phonemes).
// Works identically in Node.js, Bun, Browsers, and Cloudflare Workers from a single `.hama` bundle.

import { readWavBytes, resampleSinc, toFloat32Mono } from "./audio.js";
import { HamaEngine } from "./engine.js";

export interface WordSpan {
  word: string;
  startMs: number;
  endMs: number;
  confidence: number;
}

export interface ASRV4PhonemeSpan {
  phoneme: string;
  startMs: number;
  endMs: number;
  confidence: number;
}

export interface ASRV4Result {
  text: string;
  ipa: string;
  wordIpa: string;
  phonemes: string[];
  words: WordSpan[];
  phonemeSpans: ASRV4PhonemeSpan[];
  durationMs: number;
}

export interface ASRV4InitOptions {
  textTokens?: readonly string[];
  phonemeTokens?: readonly string[];
  chunkLengthSec?: number;
  overlapSec?: number;
}

interface CtcRun {
  tok: number;
  startMs: number;
  endMs: number;
  prob: number;
}

const collapseCtcRuns = (
  logProbs: Float32Array,
  frames: number,
  vocab: number,
  blankId: number,
  offsetMs: number,
  frameMs: number,
): CtcRun[] => {
  if (frames <= 0 || vocab <= 0 || logProbs.length === 0) return [];
  const frameIds = new Int32Array(frames);
  for (let t = 0; t < frames; t++) {
    const base = t * vocab;
    let best = 0;
    let bestVal = logProbs[base];
    for (let c = 1; c < vocab; c++) {
      const v = logProbs[base + c];
      if (v > bestVal) {
        bestVal = v;
        best = c;
      }
    }
    frameIds[t] = best;
  }

  const runs: CtcRun[] = [];
  let i = 0;
  while (i < frames) {
    const tok = frameIds[i];
    let j = i + 1;
    while (j < frames && frameIds[j] === tok) j++;
    if (tok !== blankId) {
      let peakLp = -Infinity;
      for (let f = i; f < j; f++) {
        const lp = logProbs[f * vocab + tok];
        if (lp > peakLp) peakLp = lp;
      }
      const prob = Math.min(1, Math.max(0, Math.exp(Math.min(0, peakLp))));
      runs.push({ tok, startMs: offsetMs + i * frameMs, endMs: offsetMs + j * frameMs, prob });
    }
    i = j;
  }
  return runs;
};

const decodeBpeWords = (runs: readonly CtcRun[], textTokens: readonly string[]): { text: string; words: WordSpan[] } => {
  const pieces: string[] = [];
  const words: WordSpan[] = [];
  let curChars: string[] = [];
  let curStart = 0;
  let curEnd = 0;
  let curLogP: number[] = [];

  const flush = () => {
    const w = curChars.join("").trim();
    if (w) {
      const avgLp = curLogP.reduce((a, b) => a + b, 0) / Math.max(1, curLogP.length);
      words.push({
        word: w,
        startMs: Math.round(curStart * 10) / 10,
        endMs: Math.round(curEnd * 10) / 10,
        confidence: Math.round(Math.exp(avgLp) * 10000) / 10000,
      });
    }
    curChars = [];
    curLogP = [];
  };

  for (const r of runs) {
    const raw = textTokens[r.tok] ?? "";
    if (!raw || raw === "<blank>" || raw === "<pad>" || raw === "<unk>" || raw === "<s>" || raw === "</s>") continue;
    pieces.push(raw);
    const startsNew = raw.startsWith("▁") || raw.startsWith("Ġ") || raw === " ";
    const clean = raw.replaceAll("▁", " ").replaceAll("Ġ", " ");
    if (startsNew && curChars.length > 0) flush();
    if (curChars.length === 0) curStart = r.startMs;
    curChars.push(clean);
    curEnd = r.endMs;
    curLogP.push(Math.log(Math.max(r.prob, 1e-6)));
  }
  if (curChars.length > 0) flush();

  const text = pieces.join("").replaceAll("▁", " ").replaceAll("Ġ", " ").replace(/\s+/g, " ").trim();
  return { text, words };
};

const decodeCleanIpa = (
  runs: readonly CtcRun[],
  phonemeTokens: readonly string[],
  wbId: number,
): { phonemes: string[]; ipa: string; wordIpa: string; phonemeSpans: ASRV4PhonemeSpan[] } => {
  const phonemes: string[] = [];
  const phonemeSpans: ASRV4PhonemeSpan[] = [];
  const words: string[][] = [];
  let cur: string[] = [];

  for (const r of runs) {
    if (r.tok === wbId) {
      if (cur.length > 0) {
        words.push(cur);
        cur = [];
      }
      continue;
    }
    const tok = phonemeTokens[r.tok] ?? "";
    if (!tok || tok === "<blank>" || tok === "<wb>" || tok === "<pad>" || tok === "<unk>") continue;
    phonemes.push(tok);
    cur.push(tok);
    phonemeSpans.push({
      phoneme: tok,
      startMs: Math.round(r.startMs * 10) / 10,
      endMs: Math.round(r.endMs * 10) / 10,
      confidence: Math.round(r.prob * 10000) / 10000,
    });
  }
  if (cur.length > 0) words.push(cur);
  return {
    phonemes,
    ipa: phonemes.join(" "),
    wordIpa: words.map((w) => w.join(" ")).join(" | "),
    phonemeSpans,
  };
};

export class ASRV4Model {
  private readonly engine: HamaEngine;
  private handle: number;
  readonly sampleRate: number;
  readonly subsampleFactor: number;
  readonly textFrameMs: number;
  readonly phonemeFrameMs: number;
  private readonly textTokens: string[];
  private readonly textBlankId: number;
  private readonly phonemeTokens: string[];
  private readonly phonemeWbId: number;
  private readonly phonemeBlankId: number;
  private readonly chunkLengthSec: number;
  private readonly overlapSec: number;

  constructor(engine: HamaEngine, modelBytes: Uint8Array, options: ASRV4InitOptions = {}) {
    this.engine = engine;
    this.handle = engine.loadAsrV4(modelBytes);
    const meta = engine.asrV4MetaJson(this.handle);
    this.sampleRate = Number(meta.sample_rate ?? 16000);
    this.subsampleFactor = engine.asrV4SubsampleFactor(this.handle);
    this.textFrameMs = (1000 * 160 * this.subsampleFactor) / this.sampleRate;
    const phSub = this.subsampleFactor === 8 ? 4 : this.subsampleFactor;
    this.phonemeFrameMs = (1000 * 160 * phSub) / this.sampleRate;

    const metaText = Array.isArray(meta.text_tokens) ? (meta.text_tokens as string[]) : [];
    const metaPh = Array.isArray(meta.phoneme_tokens) ? (meta.phoneme_tokens as string[]) : [];
    this.textTokens = options.textTokens ? [...options.textTokens] : metaText;
    this.phonemeTokens = options.phonemeTokens ? [...options.phonemeTokens] : metaPh;
    this.textBlankId = typeof meta.text_blank_id === "number" && meta.text_blank_id >= 0
      ? meta.text_blank_id
      : Math.max(0, this.textTokens.length - 1);
    this.phonemeWbId = typeof meta.phoneme_wb_id === "number" && meta.phoneme_wb_id >= 0
      ? meta.phoneme_wb_id
      : Math.max(0, this.phonemeTokens.length - 2);
    this.phonemeBlankId = typeof meta.phoneme_blank_id === "number" && meta.phoneme_blank_id >= 0
      ? meta.phoneme_blank_id
      : Math.max(0, this.phonemeTokens.length - 1);

    this.chunkLengthSec = options.chunkLengthSec ?? 25.0;
    this.overlapSec = options.overlapSec ?? 2.0;
  }

  static async fromBytes(
    wasm: Uint8Array | ArrayBuffer | WebAssembly.Module,
    modelBytes: Uint8Array | ArrayBuffer,
    options: ASRV4InitOptions = {},
  ): Promise<ASRV4Model> {
    const engine = await HamaEngine.fromBytes(wasm);
    const mb = modelBytes instanceof Uint8Array ? modelBytes : new Uint8Array(modelBytes);
    return new ASRV4Model(engine, mb, options);
  }

  dispose(): void {
    if (this.handle !== 0) {
      this.engine.freeAsrV4(this.handle);
      this.handle = 0;
    }
  }

  [Symbol.dispose](): void {
    this.dispose();
  }

  transcribeWavBytes(wavBytes: Uint8Array): ASRV4Result {
    const { waveform, sampleRate } = readWavBytes(wavBytes);
    return this.transcribeWaveform(waveform, sampleRate);
  }

  transcribeWaveform(
    waveform: readonly number[] | Float32Array | Float64Array | Int16Array,
    sampleRate: number = 16000,
  ): ASRV4Result {
    if (this.handle === 0) throw new Error("ASRV4Model has been disposed");
    const mono = toFloat32Mono(waveform);
    const resampled = sampleRate === this.sampleRate ? mono : resampleSinc(mono, sampleRate, this.sampleRate);
    const nSamples = resampled.length;
    const durationMs = Math.round((1000 * nSamples) / this.sampleRate * 10) / 10;
    if (nSamples === 0) {
      return { text: "", ipa: "", wordIpa: "", phonemes: [], words: [], phonemeSpans: [], durationMs: 0 };
    }

    const maxChunk = Math.max(this.sampleRate * 5, Math.round(this.chunkLengthSec * this.sampleRate));
    const overlap = Math.max(0, Math.min(Math.floor(maxChunk / 3), Math.round(this.overlapSec * this.sampleRate)));

    const tRuns: CtcRun[] = [];
    const pRuns: CtcRun[] = [];

    if (nSamples <= maxChunk) {
      const out = this.engine.asrV4Run(this.handle, resampled);
      if (out.textLogProbs) {
        tRuns.push(...collapseCtcRuns(out.textLogProbs, out.textFrames, out.textVocab, this.textBlankId, 0, this.textFrameMs));
      }
      if (out.phonemeLogProbs) {
        pRuns.push(...collapseCtcRuns(out.phonemeLogProbs, out.phonemeFrames, out.phonemeVocab, this.phonemeBlankId, 0, this.phonemeFrameMs));
      }
    } else {
      const step = maxChunk - overlap;
      const halfOvMs = (500 * overlap) / this.sampleRate;
      let pos = 0;
      while (pos < nSamples) {
        const end = Math.min(nSamples, pos + maxChunk);
        const chunk = resampled.subarray(pos, end);
        const offsetMs = (1000 * pos) / this.sampleRate;
        const keepStartMs = pos === 0 ? 0 : offsetMs + halfOvMs;
        const keepEndMs = end >= nSamples ? durationMs + 1000 : (1000 * end) / this.sampleRate - halfOvMs;

        const out = this.engine.asrV4Run(this.handle, chunk);
        if (out.textLogProbs) {
          for (const r of collapseCtcRuns(out.textLogProbs, out.textFrames, out.textVocab, this.textBlankId, offsetMs, this.textFrameMs)) {
            const mid = 0.5 * (r.startMs + r.endMs);
            if (mid >= keepStartMs && mid < keepEndMs) tRuns.push(r);
          }
        }
        if (out.phonemeLogProbs) {
          for (const r of collapseCtcRuns(out.phonemeLogProbs, out.phonemeFrames, out.phonemeVocab, this.phonemeBlankId, offsetMs, this.phonemeFrameMs)) {
            const mid = 0.5 * (r.startMs + r.endMs);
            if (mid >= keepStartMs && mid < keepEndMs) pRuns.push(r);
          }
        }
        if (end >= nSamples) break;
        pos += step;
      }
    }

    const { text, words } = this.textTokens.length > 0 ? decodeBpeWords(tRuns, this.textTokens) : { text: "", words: [] };
    const { phonemes, ipa, wordIpa, phonemeSpans } = this.phonemeTokens.length > 0
      ? decodeCleanIpa(pRuns, this.phonemeTokens, this.phonemeWbId)
      : { phonemes: [], ipa: "", wordIpa: "", phonemeSpans: [] };

    return { text, ipa, wordIpa, phonemes, words, phonemeSpans, durationMs };
  }
}
