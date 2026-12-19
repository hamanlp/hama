import vocabData from "./assets/g2p_vocab.json" with { type: "json" };
import p2gVocabData from "./assets/p2g_vocab.json" with { type: "json" };
import { readWavBytes, resampleSinc, toFloat32Mono as toFloat32MonoShared } from "./audio.js";
export {
  ASRV4Model,
  CompactWordBigramLM,
  type ASRV4InitOptions,
  type ASRV4PhonemeSpan,
  type ASRV4Result,
  type ASRV4TranscribeOptions,
  type HotwordMatch,
  type HotwordOptions,
  type HotwordTerm,
  type WordSpan,
} from "./asr_v4.js";
export { readWavBytes } from "./audio.js";
import { ASR_OUTPUT_FRAME_SAMPLES, ctcPhonemeSpans, type PhonemeSpan } from "./ctc.js";
export { ctcPhonemeSpans, ASR_OUTPUT_FRAME_SAMPLES } from "./ctc.js";
export type { PhonemeSpan } from "./ctc.js";
import { ASR_VOCAB, HamaEngine } from "./engine.js";
import { loadWasm, resolveModelBytes } from "./engine.browser.js";
import { decodeP2GOutput, normalizePhonemeTokens, type P2GAlignment } from "./p2g-text.js";
export type { P2GAlignment } from "./p2g-text.js";

import {
  buildDisplayIpa,
  decodeIdsToResult,
  decoderIds,
  encodeText,
  G2PResult,
  prepareTextForPrediction,
  PreserveLiteralsMode,
} from "./tokenizer.js";
import {
  PronunciationMatch,
  PronunciationPatch,
  pronunciationReplaceWithModel,
  PronunciationReplaceOptions,
  PronunciationReplaceResult,
  pronunciationScanWithModel,
  PronunciationScanOptions,
  PronunciationScanResult,
  PronunciationTerm,
} from "./pronunciation.js";

export interface BrowserOptions {
  modelUrl?: string;
  encoderUrl?: string;
  decoderStepUrl?: string;
  maxInputLen?: number;
  maxOutputLen?: number;
}

interface VocabularyLike {
  decoder: string[];
}

export interface BrowserPredictOptions {
  splitDelimiter?: string | RegExp | null;
  outputDelimiter?: string;
  preserveLiterals?: PreserveLiteralsMode;
}

export interface ASRBrowserOptions {
  modelUrl?: string;
  vocabUrl?: string;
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

let defaultPronunciationBrowserModelPromise: Promise<G2PBrowserModel> | null = null;
let browserEnginePromise: Promise<HamaEngine> | null = null;

const getBrowserEngine = (): Promise<HamaEngine> => {
  if (browserEnginePromise == null) {
    browserEnginePromise = loadWasm()
      .then((w) => HamaEngine.fromBytes(w))
      .catch((err) => {
        browserEnginePromise = null;
        throw err;
      });
  }
  return browserEnginePromise;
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

const loadDecoderTokens = async (vocabUrl?: string): Promise<string[]> => {
  let vocab: VocabularyLike;
  if (vocabUrl) {
    const response = await fetch(vocabUrl);
    if (!response.ok) {
      throw new Error(`Failed to fetch ASR vocab: ${response.status} ${response.statusText}`);
    }
    vocab = await response.json() as VocabularyLike;
  } else {
    vocab = vocabData as VocabularyLike;
  }
  if (!Array.isArray(vocab.decoder) || vocab.decoder.length === 0) {
    throw new Error("Invalid vocabulary JSON: missing decoder token list");
  }
  return [...vocab.decoder, "<wb>", "<blank>"];
};

export class G2PBrowserModel {
  private readonly engine: HamaEngine;
  private readonly encHandle: number;
  private readonly decHandle: number;
  private readonly options: Required<BrowserOptions>;

  private constructor(engine: HamaEngine, encHandle: number, decHandle: number, options: Required<BrowserOptions>) {
    this.engine = engine;
    this.encHandle = encHandle;
    this.decHandle = decHandle;
    this.options = options;
  }

  static async create(options: BrowserOptions = {}): Promise<G2PBrowserModel> {
    if ((options.encoderUrl === undefined) !== (options.decoderStepUrl === undefined)) {
      throw new Error("encoderUrl and decoderStepUrl must be provided together");
    }
    const opts: Required<BrowserOptions> = {
      modelUrl: options.modelUrl ?? "",
      encoderUrl: options.encoderUrl ?? "",
      decoderStepUrl: options.decoderStepUrl ?? "",
      maxInputLen: options.maxInputLen ?? 128,
      maxOutputLen: options.maxOutputLen ?? 32,
    };
    const engine = await getBrowserEngine();
    const [encBytes, decBytes] = await Promise.all([
      resolveModelBytes(options.encoderUrl, "encoder.hama"),
      resolveModelBytes(options.decoderStepUrl, "decoder_step.hama"),
    ]);
    return new G2PBrowserModel(engine, engine.loadEncoder(encBytes), engine.loadDecoder(decBytes), opts);
  }

  async predict(text: string, options: BrowserPredictOptions = {}): Promise<G2PResult> {
    const splitDelimiter = options.splitDelimiter ?? /\s+/u;
    const outputDelimiter = options.outputDelimiter ?? " ";
    const preserveLiterals = options.preserveLiterals ?? "none";
    const segments = splitSegments(text, splitDelimiter);
    if (segments.length === 0) {
      return this.predictSingle(text, 0, preserveLiterals);
    }

    const results = await Promise.all(
      segments.map(async (segment) =>
        this.predictSingle(
          segment.text,
          codePointOffset(text, segment.startCodeUnit),
          preserveLiterals,
        ),
      ),
    );

    const ipaParts: string[] = [];
    const displayParts: string[] = [];
    const alignments: G2PResult["alignments"] = [];
    for (let i = 0; i < results.length; i++) {
      if (i > 0) ipaParts.push(outputDelimiter);
      if (i > 0) displayParts.push(outputDelimiter);
      ipaParts.push(results[i].ipa);
      displayParts.push(results[i].displayIpa);
      for (const alignment of results[i].alignments) {
        alignments.push({
          phoneme: alignment.phoneme,
          phonemeIndex: alignments.length,
          charIndex: alignment.charIndex,
        });
      }
    }
    return { ipa: ipaParts.join(""), displayIpa: displayParts.join(""), alignments };
  }

  async pronunciationScan(
    text: string,
    terms: Array<string | PronunciationTerm>,
    options: PronunciationScanOptions = {},
  ): Promise<PronunciationScanResult> {
    return pronunciationScanWithModel(this, text, terms, options);
  }

  async pronunciationReplace(
    text: string,
    terms: Array<string | PronunciationTerm>,
    options: PronunciationReplaceOptions = {},
  ): Promise<PronunciationReplaceResult> {
    return pronunciationReplaceWithModel(this, text, terms, options);
  }

  getMaxInputLen(): number {
    return this.options.maxInputLen;
  }

  private async predictSingle(
    text: string,
    baseCharIndex: number,
    preserveLiterals: PreserveLiteralsMode,
  ): Promise<G2PResult> {
    const prepared = prepareTextForPrediction(text, preserveLiterals);
    if (preserveLiterals === "punct" && !/\S/u.test(prepared.modelText)) {
      return {
        ipa: "",
        displayIpa: Array.from(text).filter((ch) => /\p{P}/u.test(ch)).join(""),
        alignments: [],
      };
    }
    return this.predictSingleSplit(prepared.modelText, text, prepared.charIndexMap, baseCharIndex, preserveLiterals);
  }

  private predictSingleSplit(
    text: string,
    originalText: string,
    charIndexMap: number[],
    baseCharIndex: number,
    preserveLiterals: PreserveLiteralsMode,
  ): G2PResult {
    const encoded = encodeText(text, this.options.maxInputLen);
    const inputIds = BigInt64Array.from(encoded.ids);
    const enc = this.engine.encoderRun(this.encHandle, inputIds, encoded.length || 1);

    const positions = new Float32Array(enc.T);
    for (let i = 0; i < enc.T; i++) positions[i] = i;

    let hidden = enc.hidden;
    let prevAttn = enc.prevAttn;
    let token = decoderIds.sos;
    const decoded: number[] = [];
    const attnIndices: number[] = [];

    for (let step = 0; step < this.options.maxOutputLen; step++) {
      const out = this.engine.decoderStep(
        this.decHandle, token, enc.encoderOutputs, enc.projectedKeys, enc.mask, prevAttn, hidden, positions,
      );
      decoded.push(out.nextToken);
      attnIndices.push(out.attnArgmax);
      hidden = out.hiddenOut;
      prevAttn = out.prevOut;
      token = out.nextToken;
      if (token === decoderIds.eos) break;
    }

    const rawResult = decodeIdsToResult(decoded, attnIndices, encoded.positionMap);
    const relativeAlignments = rawResult.alignments.map((alignment, idx) => ({
      phoneme: alignment.phoneme,
      phonemeIndex: idx,
      charIndex:
        alignment.charIndex >= 0 && alignment.charIndex < charIndexMap.length
          ? charIndexMap[alignment.charIndex]
          : -1,
    }));
    return {
      ipa: rawResult.ipa,
      displayIpa:
        preserveLiterals === "punct"
          ? buildDisplayIpa(rawResult.ipa, relativeAlignments, originalText)
          : rawResult.ipa,
      alignments: relativeAlignments.map((alignment, idx) => ({
        phoneme: alignment.phoneme,
        phonemeIndex: idx,
        charIndex:
          alignment.charIndex < 0 ? alignment.charIndex : alignment.charIndex + baseCharIndex,
      })),
    };
  }
}

export class ASRBrowserModel {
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

  private constructor(
    engine: HamaEngine,
    handle: number,
    decoderTokens: string[],
    options: Required<Omit<ASRBrowserOptions, "modelUrl" | "vocabUrl">>,
  ) {
    this.engine = engine;
    this.handle = handle;
    this.sampleRate = options.sampleRate;
    this.wordBoundaryToken = options.wordBoundaryToken;
    this.temperature = options.temperature;
    this.blankBias = options.blankBias;
    this.unkBias = options.unkBias;
    this.collapseRepeats = options.collapseRepeats;
    this.decoderTokens = decoderTokens;
    this.blankId = this.decoderTokens.indexOf(options.blankToken);
    if (this.blankId < 0) {
      throw new Error(`blank token '${options.blankToken}' not found in decoder tokens`);
    }
    const unk = this.decoderTokens.indexOf(options.unkToken);
    this.unkId = unk >= 0 ? unk : null;
  }

  static async create(options: ASRBrowserOptions = {}): Promise<ASRBrowserModel> {
    if (!options.modelUrl) {
      throw new Error(
        "Legacy `asr_waveform.hama` is no longer bundled as of hama-js v1.10.0. Pass `modelUrl`, or use `hama-js/asr/tiny/browser` or `hama-js/asr/base/browser`.",
      );
    }
    const engine = await getBrowserEngine();
    const [decoderTokens, modelBytes] = await Promise.all([
      loadDecoderTokens(options.vocabUrl),
      resolveModelBytes(options.modelUrl, "asr_waveform.hama"),
    ]);
    const handle = engine.loadAsr(modelBytes);
    return new ASRBrowserModel(engine, handle, decoderTokens, {
      sampleRate: options.sampleRate ?? 16000,
      blankToken: options.blankToken ?? "<blank>",
      unkToken: options.unkToken ?? "<unk>",
      wordBoundaryToken: options.wordBoundaryToken ?? "<wb>",
      temperature: options.temperature ?? 0.95,
      blankBias: options.blankBias ?? -0.1,
      unkBias: options.unkBias ?? 0.0,
      collapseRepeats: options.collapseRepeats ?? true,
    });
  }

  get inputFormat(): "waveform" {
    return "waveform";
  }

  async transcribeWaveform(
    waveform: readonly number[] | Float32Array,
    sampleRate: number,
  ): Promise<ASRResult> {
    const mono = toFloat32Mono(waveform);
    const resampled =
      sampleRate === this.sampleRate
        ? mono
        : resampleLinear(mono, sampleRate, this.sampleRate);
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

export interface P2GBrowserOptions {
  modelUrl?: string;
  vocabUrl?: string;
}

export interface P2GResult {
  text: string;
  tokens: string[];
  alignments: P2GAlignment[];
}

const P2G_MAX_INPUT_LEN = 192;
const P2G_MAX_OUTPUT_LEN = 192;
const P2G_MAX_SEQUENCE_LEN = 416;

export class P2GBrowserModel {
  private readonly engine: HamaEngine;
  private readonly handle: number;
  private readonly tokens: string[];
  private readonly token2id: Map<string, number>;
  private readonly bos: number;
  private readonly src: number;
  private readonly tgt: number;
  private readonly eos: number;
  private readonly pad: number;
  private readonly unk: number;

  private constructor(engine: HamaEngine, handle: number, tokens: string[]) {
    this.engine = engine;
    this.handle = handle;
    this.tokens = tokens;
    this.token2id = new Map(tokens.map((t, i) => [t, i]));
    this.bos = this.token2id.get("<bos>")!;
    this.src = this.token2id.get("<src>")!;
    this.tgt = this.token2id.get("<tgt>")!;
    this.eos = this.token2id.get("<eos>")!;
    this.pad = this.token2id.get("<pad>")!;
    this.unk = this.token2id.get("<unk>")!;
  }

  static async create(options: P2GBrowserOptions = {}): Promise<P2GBrowserModel> {
    if (!options.modelUrl) {
      throw new Error(
        "Legacy `p2g.hama` is no longer bundled as of hama-js v1.10.0. Pass `modelUrl`, or use `hama-js/asr/tiny/browser` or `hama-js/asr/base/browser`.",
      );
    }
    const engine = await getBrowserEngine();
    const handle = engine.loadP2g(await resolveModelBytes(options.modelUrl, "p2g.hama"));
    let tokens = (p2gVocabData as { tokens: string[] }).tokens;
    if (options.vocabUrl) {
      const res = await fetch(options.vocabUrl);
      if (!res.ok) {
        throw new Error(`Failed to fetch P2G vocab: ${res.status} ${res.statusText}`);
      }
      tokens = ((await res.json()) as { tokens: string[] }).tokens;
    }
    return new P2GBrowserModel(engine, handle, tokens.map(String));
  }

  predict(phonemes: string | readonly string[]): P2GResult {
    const source = normalizePhonemeTokens(phonemes).slice(0, P2G_MAX_INPUT_LEN);
    if (source.length === 0) source.push("<unk>");
    let prefix = [this.bos, this.src, ...source.map((t) => this.token2id.get(t) ?? this.unk), this.tgt];
    if (prefix.length >= P2G_MAX_SEQUENCE_LEN) {
      prefix = [...prefix.slice(0, P2G_MAX_SEQUENCE_LEN - 1), this.tgt];
    }
    const maxNew = Math.min(P2G_MAX_OUTPUT_LEN + 1, P2G_MAX_SEQUENCE_LEN - prefix.length);
    const { ids, align } = this.engine.p2gGreedyAlign(this.handle, BigInt64Array.from(prefix, BigInt), maxNew, this.eos, this.pad);
    return decodeP2GOutput(ids, align, this.tokens, source);
  }
}

const escapeRegex = (value: string): string => value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

const toGlobalRegex = (delimiter: string | RegExp): RegExp => {
  if (typeof delimiter === "string") {
    if (delimiter.length === 0) {
      throw new Error("splitDelimiter must not be an empty string");
    }
    return new RegExp(escapeRegex(delimiter), "gu");
  }
  const flags = delimiter.flags.includes("g") ? delimiter.flags : `${delimiter.flags}g`;
  return new RegExp(delimiter.source, flags.includes("u") ? flags : `${flags}u`);
};

const splitSegments = (
  text: string,
  delimiter: string | RegExp | null,
): Array<{ text: string; startCodeUnit: number }> => {
  if (delimiter === null) {
    return [{ text, startCodeUnit: 0 }];
  }
  const regex = toGlobalRegex(delimiter);
  if (regex.test("")) {
    throw new Error("splitDelimiter must not match an empty string");
  }
  regex.lastIndex = 0;

  const segments: Array<{ text: string; startCodeUnit: number }> = [];
  let start = 0;
  for (const match of text.matchAll(regex)) {
    const end = match.index ?? 0;
    if (end > start) {
      segments.push({ text: text.slice(start, end), startCodeUnit: start });
    }
    start = end + match[0].length;
  }
  if (start < text.length) {
    segments.push({ text: text.slice(start), startCodeUnit: start });
  }
  return segments;
};

const codePointOffset = (text: string, codeUnitOffset: number): number => {
  let codePointIndex = 0;
  let i = 0;
  while (i < codeUnitOffset) {
    const cp = text.codePointAt(i) ?? 0;
    i += cp > 0xffff ? 2 : 1;
    codePointIndex += 1;
  }
  return codePointIndex;
};

const getDefaultPronunciationBrowserModel = (): Promise<G2PBrowserModel> => {
  if (defaultPronunciationBrowserModelPromise == null) {
    defaultPronunciationBrowserModelPromise = G2PBrowserModel.create();
  }
  return defaultPronunciationBrowserModelPromise;
};

export const pronunciationScan = async (
  text: string,
  terms: Array<string | PronunciationTerm>,
  options: PronunciationScanOptions = {},
): Promise<PronunciationScanResult> =>
  pronunciationScanWithModel(await getDefaultPronunciationBrowserModel(), text, terms, options);

export const pronunciationReplace = async (
  text: string,
  terms: Array<string | PronunciationTerm>,
  options: PronunciationReplaceOptions = {},
): Promise<PronunciationReplaceResult> =>
  pronunciationReplaceWithModel(await getDefaultPronunciationBrowserModel(), text, terms, options);

export type {
  PronunciationMatch,
  PronunciationPatch,
  PronunciationReplaceOptions,
  PronunciationReplaceResult,
  PronunciationScanOptions,
  PronunciationScanResult,
  PronunciationTerm,
} from "./pronunciation.js";

const toFloat32Mono = (waveform: readonly number[] | Float32Array): Float32Array =>
  toFloat32MonoShared(waveform);

const resampleLinear = (waveform: Float32Array, srcRate: number, dstRate: number): Float32Array =>
  resampleSinc(waveform, srcRate, dstRate);
