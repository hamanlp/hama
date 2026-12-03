// Universal Tiny-ASR v4 Dual-Head model (Direct English BPE Text + 40ms Clean-IPA Phonemes).
// Works identically in Node.js, Bun, Browsers, and Cloudflare Workers from a single `.hama` bundle.
// Supports HWM2 Word-2g + Dual-Head Clean-IPA CTC cross-rescoring and 40ms acoustic IPA hotwords.

import { readWavBytes, resampleSinc, toFloat32Mono } from "./audio.js";
import { HamaEngine } from "./engine.js";
import {
  CompactWordBigramLM,
  ctcWordBeamNbest,
  DEFAULT_PHONE_TO_ID,
  rescoreCandidatesWithIpa,
  snapHotwordsWithIpa,
  type HotwordMatch,
  type HotwordOptions,
  type HotwordTerm,
  type WordBeamSpan,
} from "./word_lm.js";

export type { HotwordMatch, HotwordOptions, HotwordTerm } from "./word_lm.js";
export { CompactWordBigramLM } from "./word_lm.js";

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
  /** Any domain hotwords snapped via the 40ms Clean-IPA head. */
  hotwordMatches: HotwordMatch[];
}

export interface ASRV4InitOptions {
  textTokens?: readonly string[];
  phonemeTokens?: readonly string[];
  chunkLengthSec?: number;
  overlapSec?: number;
  /** CTC prefix beam width (`1` = greedy default, `12` when `wordLm` is supplied). */
  beamSize?: number;
  /** Optional HWM2 Word-Level Bigram LM + embedded 10k Clean-IPA lexicon (`en_word_10k_ipa_2gram.hwm`). */
  wordLm?: CompactWordBigramLM | Uint8Array | ArrayBuffer | null;
  /** Word-bigram LM weight (default: `0.15`). */
  lmWeight?: number;
  /** Per-word insertion bonus for Word-2g beam search (default: `0.90`). */
  wordBonus?: number;
  /** Dual-Head Clean-IPA CTC cross-rescoring weight (default: `0.80` when `wordLm` or `beamSize > 1`, else `0`). */
  ipaWeight?: number;
  /** Default domain/OOV hotwords snapped via 40ms acoustic IPA matching + CTC posterior verification. */
  hotwords?: ReadonlyArray<string | HotwordTerm>;
  hotwordOptions?: HotwordOptions;
}

export interface ASRV4TranscribeOptions {
  /** Per-call hotwords (overrides instance default hotwords if provided). */
  hotwords?: ReadonlyArray<string | HotwordTerm>;
  hotwordOptions?: HotwordOptions;
  beamSize?: number;
  ipaWeight?: number;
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

const spansToCtcRuns = (spans: readonly WordBeamSpan[], offsetMs: number, frameMs: number): CtcRun[] =>
  spans.map((s) => ({
    tok: s.tok,
    startMs: offsetMs + s.startF * frameMs,
    endMs: offsetMs + s.endF * frameMs,
    prob: Math.min(1, Math.max(0, Math.exp(Math.min(0, s.peakLp)))),
  }));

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
  private readonly phoneToId: Map<string, number>;
  private readonly phonemeWbId: number;
  private readonly phonemeBlankId: number;
  private readonly chunkLengthSec: number;
  private readonly overlapSec: number;
  private readonly beamSize: number;
  private readonly wordLm: CompactWordBigramLM | null;
  private readonly lmWeight: number;
  private readonly wordBonus: number;
  private readonly ipaWeight: number;
  private readonly defaultHotwords: ReadonlyArray<string | HotwordTerm>;
  private readonly defaultHotwordOptions: HotwordOptions;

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

    const p2i = new Map<string, number>();
    for (let i = 0; i < this.phonemeTokens.length; i++) {
      const p = this.phonemeTokens[i];
      if (p && p !== "<blank>" && p !== "<wb>" && p !== "<pad>" && p !== "<unk>") {
        p2i.set(p, i);
      }
    }
    this.phoneToId = p2i.size > 0 ? p2i : new Map(DEFAULT_PHONE_TO_ID);

    if (options.wordLm instanceof CompactWordBigramLM) {
      this.wordLm = options.wordLm;
    } else if (options.wordLm instanceof Uint8Array || options.wordLm instanceof ArrayBuffer) {
      this.wordLm = CompactWordBigramLM.fromBytes(options.wordLm);
    } else {
      this.wordLm = null;
    }

    this.chunkLengthSec = options.chunkLengthSec ?? 25.0;
    this.overlapSec = options.overlapSec ?? 2.0;
    this.beamSize = Math.max(1, Math.floor(options.beamSize ?? (this.wordLm ? 12 : 1)));
    this.lmWeight = options.lmWeight ?? 0.15;
    this.wordBonus = options.wordBonus ?? 0.9;
    this.ipaWeight = options.ipaWeight ?? (this.wordLm ? 0.8 : 0.0);
    this.defaultHotwords = options.hotwords ?? [];
    this.defaultHotwordOptions = options.hotwordOptions ?? {};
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

  private decodeTextChunk(
    textLogProbs: Float32Array,
    textFrames: number,
    textVocab: number,
    phonemeLogProbs: Float32Array | null,
    phonemeFrames: number,
    phonemeVocab: number,
    offsetMs: number,
    beamSize: number,
    ipaWeight: number,
  ): CtcRun[] {
    if (beamSize <= 1 && !this.wordLm) {
      return collapseCtcRuns(textLogProbs, textFrames, textVocab, this.textBlankId, offsetMs, this.textFrameMs);
    }
    const cands = ctcWordBeamNbest(textLogProbs, textFrames, textVocab, this.textBlankId, this.textTokens, {
      wordLm: this.wordLm,
      lmWeight: this.lmWeight,
      wordBonus: this.wordBonus,
      beamSize,
    });
    const best =
      phonemeLogProbs && ipaWeight > 0 && phonemeFrames > 0
        ? rescoreCandidatesWithIpa(
            cands,
            phonemeLogProbs,
            phonemeFrames,
            phonemeVocab,
            this.phonemeBlankId,
            this.phonemeWbId,
            this.phoneToId,
            this.wordLm,
            ipaWeight,
          )
        : cands[0];
    return best ? spansToCtcRuns(best.spans, offsetMs, this.textFrameMs) : [];
  }

  transcribeWavBytes(wavBytes: Uint8Array, options: ASRV4TranscribeOptions = {}): ASRV4Result {
    const { waveform, sampleRate } = readWavBytes(wavBytes);
    return this.transcribeWaveform(waveform, sampleRate, options);
  }

  transcribeWaveform(
    waveform: readonly number[] | Float32Array | Float64Array | Int16Array,
    sampleRate: number = 16000,
    options: ASRV4TranscribeOptions = {},
  ): ASRV4Result {
    if (this.handle === 0) throw new Error("ASRV4Model has been disposed");
    const mono = toFloat32Mono(waveform);
    const resampled = sampleRate === this.sampleRate ? mono : resampleSinc(mono, sampleRate, this.sampleRate);
    const nSamples = resampled.length;
    const durationMs = Math.round((1000 * nSamples) / this.sampleRate * 10) / 10;
    if (nSamples === 0) {
      return {
        text: "",
        ipa: "",
        wordIpa: "",
        phonemes: [],
        words: [],
        phonemeSpans: [],
        durationMs: 0,
        hotwordMatches: [],
      };
    }

    const beamSize = Math.max(1, Math.floor(options.beamSize ?? this.beamSize));
    const ipaWeight = options.ipaWeight ?? this.ipaWeight;
    const hotwords = options.hotwords ?? this.defaultHotwords;
    const hotwordOpts = options.hotwordOptions ?? this.defaultHotwordOptions;

    const maxChunk = Math.max(this.sampleRate * 5, Math.round(this.chunkLengthSec * this.sampleRate));
    const overlap = Math.max(0, Math.min(Math.floor(maxChunk / 3), Math.round(this.overlapSec * this.sampleRate)));

    const tRuns: CtcRun[] = [];
    const pRuns: CtcRun[] = [];
    let singlePhLogProbs: Float32Array | null = null;
    let singlePhFrames = 0;
    let singlePhVocab = 0;

    if (nSamples <= maxChunk) {
      const out = this.engine.asrV4Run(this.handle, resampled);
      if (out.textLogProbs) {
        tRuns.push(
          ...this.decodeTextChunk(
            out.textLogProbs,
            out.textFrames,
            out.textVocab,
            out.phonemeLogProbs,
            out.phonemeFrames,
            out.phonemeVocab,
            0,
            beamSize,
            ipaWeight,
          ),
        );
      }
      if (out.phonemeLogProbs) {
        singlePhLogProbs = out.phonemeLogProbs;
        singlePhFrames = out.phonemeFrames;
        singlePhVocab = out.phonemeVocab;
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
          for (const r of this.decodeTextChunk(
            out.textLogProbs,
            out.textFrames,
            out.textVocab,
            out.phonemeLogProbs,
            out.phonemeFrames,
            out.phonemeVocab,
            offsetMs,
            beamSize,
            ipaWeight,
          )) {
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

    let { text, words } = this.textTokens.length > 0 ? decodeBpeWords(tRuns, this.textTokens) : { text: "", words: [] };
    const { phonemes, ipa, wordIpa, phonemeSpans } = this.phonemeTokens.length > 0
      ? decodeCleanIpa(pRuns, this.phonemeTokens, this.phonemeWbId)
      : { phonemes: [], ipa: "", wordIpa: "", phonemeSpans: [] };

    let hotwordMatches: HotwordMatch[] = [];
    if (hotwords.length > 0 && words.length > 0) {
      const snapped = snapHotwordsWithIpa(
        words,
        phonemeSpans,
        singlePhLogProbs,
        singlePhFrames,
        singlePhVocab,
        this.phonemeFrameMs,
        this.phonemeBlankId,
        this.phoneToId,
        this.phonemeTokens,
        hotwords,
        this.wordLm,
        hotwordOpts,
      );
      text = snapped.text;
      words = snapped.words;
      hotwordMatches = snapped.matches;
    }

    return { text, ipa, wordIpa, phonemes, words, phonemeSpans, durationMs, hotwordMatches };
  }
}
