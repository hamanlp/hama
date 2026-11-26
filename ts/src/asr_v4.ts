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
  /** CTC prefix beam width (`1` = greedy default, `8` = blank-skipping prefix beam search). */
  beamSize?: number;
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

const logAdd = (a: number, b: number): number => {
  if (a === -Infinity) return b;
  if (b === -Infinity) return a;
  return a > b ? a + Math.log1p(Math.exp(b - a)) : b + Math.log1p(Math.exp(a - b));
};

interface BeamSpan {
  tok: number;
  startF: number;
  endF: number;
  peakLp: number;
}

interface BeamState {
  ids: number[];
  pb: number;
  pnb: number;
  spans: BeamSpan[];
}

const beamCtcRuns = (
  logProbs: Float32Array,
  frames: number,
  vocab: number,
  blankId: number,
  offsetMs: number,
  frameMs: number,
  beamSize: number,
  topk = 8,
  blankSkipProb = 0.97,
): CtcRun[] => {
  if (beamSize <= 1) return collapseCtcRuns(logProbs, frames, vocab, blankId, offsetMs, frameMs);
  if (frames <= 0 || vocab <= 0 || logProbs.length === 0) return [];

  const k = Math.min(topk, vocab);
  const blankSkipLp = Math.log(blankSkipProb);
  let beams = new Map<string, BeamState>([
    ["", { ids: [], pb: 0, pnb: -Infinity, spans: [] }],
  ]);

  const topIdx = new Int32Array(k);
  const topVal = new Float32Array(k);

  for (let t = 0; t < frames; t++) {
    const base = t * vocab;
    const lpBlank = logProbs[base + blankId];
    if (lpBlank >= blankSkipLp) {
      for (const st of beams.values()) {
        st.pb = logAdd(st.pb, st.pnb) + lpBlank;
        st.pnb = -Infinity;
      }
      continue;
    }

    // Find top-k candidate indices in O(V * k) without allocations
    topVal.fill(-Infinity);
    topIdx.fill(0);
    for (let c = 0; c < vocab; c++) {
      const v = logProbs[base + c];
      if (v > topVal[k - 1]) {
        let pos = k - 1;
        while (pos > 0 && v > topVal[pos - 1]) {
          topVal[pos] = topVal[pos - 1];
          topIdx[pos] = topIdx[pos - 1];
          pos--;
        }
        topVal[pos] = v;
        topIdx[pos] = c;
      }
    }

    const next = new Map<string, BeamState>();
    const merge = (key: string, ids: number[], addPb: number, addPnb: number, spans: BeamSpan[]) => {
      const cur = next.get(key);
      if (!cur) {
        next.set(key, { ids, pb: addPb, pnb: addPnb, spans });
      } else {
        if (logAdd(addPb, addPnb) > logAdd(cur.pb, cur.pnb)) cur.spans = spans;
        cur.pb = logAdd(cur.pb, addPb);
        cur.pnb = logAdd(cur.pnb, addPnb);
      }
    };

    for (const [key, st] of beams.entries()) {
      const pTot = logAdd(st.pb, st.pnb);
      merge(key, st.ids, pTot + lpBlank, -Infinity, st.spans);
      const lastTok = st.ids.length > 0 ? st.ids[st.ids.length - 1] : -1;

      for (let j = 0; j < k; j++) {
        const c = topIdx[j];
        if (c === blankId) continue;
        const lpC = topVal[j];
        if (c === lastTok) {
          if (st.pnb > -Infinity) {
            const upd = st.spans.slice();
            const last = upd[upd.length - 1];
            upd[upd.length - 1] = { tok: last.tok, startF: last.startF, endF: t + 1, peakLp: Math.max(last.peakLp, lpC) };
            merge(key, st.ids, -Infinity, st.pnb + lpC, upd);
          }
          if (st.pb > -Infinity) {
            const extKey = key ? `${key},${c}` : `${c}`;
            merge(extKey, [...st.ids, c], -Infinity, st.pb + lpC, [...st.spans, { tok: c, startF: t, endF: t + 1, peakLp: lpC }]);
          }
        } else {
          const extKey = key ? `${key},${c}` : `${c}`;
          merge(extKey, [...st.ids, c], -Infinity, pTot + lpC, [...st.spans, { tok: c, startF: t, endF: t + 1, peakLp: lpC }]);
        }
      }
    }

    if (next.size > beamSize) {
      const ranked = [...next.entries()]
        .sort((a, b) => logAdd(b[1].pb, b[1].pnb) - logAdd(a[1].pb, a[1].pnb))
        .slice(0, beamSize);
      beams = new Map(ranked);
    } else {
      beams = next;
    }
  }

  let best: BeamState | null = null;
  let bestScore = -Infinity;
  for (const st of beams.values()) {
    const sc = logAdd(st.pb, st.pnb);
    if (sc > bestScore) {
      bestScore = sc;
      best = st;
    }
  }
  if (!best) return [];
  return best.spans.map((s) => ({
    tok: s.tok,
    startMs: offsetMs + s.startF * frameMs,
    endMs: offsetMs + s.endF * frameMs,
    prob: Math.min(1, Math.max(0, Math.exp(Math.min(0, s.peakLp)))),
  }));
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
  private readonly beamSize: number;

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
    this.beamSize = Math.max(1, Math.floor(options.beamSize ?? 1));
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
        tRuns.push(...beamCtcRuns(out.textLogProbs, out.textFrames, out.textVocab, this.textBlankId, 0, this.textFrameMs, this.beamSize));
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
          for (const r of beamCtcRuns(out.textLogProbs, out.textFrames, out.textVocab, this.textBlankId, offsetMs, this.textFrameMs, this.beamSize)) {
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
