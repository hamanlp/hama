// Self-contained HWM2 Word-Level Bigram LM (e.g. 50k words / 150k bigrams, 1.52 MiB / 823 KB gzip),
// Dual-Head Clean-IPA CTC Cross-Rescoring, and 40ms Acoustic IPA Hotword Snapping.
// Zero external dependencies — works identically in Node, Bun, Workers, and Browsers.

export interface WordBeamSpan {
  tok: number;
  startF: number;
  endF: number;
  peakLp: number;
}

export interface WordBeamCandidate {
  text: string;
  ids: number[];
  spans: WordBeamSpan[];
  acousticLogp: number;
  lmScore: number;
}

export interface HotwordTerm {
  /** Display / canonical replacement text (e.g. "WebAssembly", "INT8", "ONNX Runtime"). */
  text: string;
  /** Optional explicit canonical form (defaults to `text`). */
  canonical?: string;
  /**
   * Optional explicit pronunciations: either Clean-IPA strings/arrays (e.g. `"ɪ n t eɪ t"`)
   * or spoken English hints (e.g. `"int eight"`, `"sim dee"`, `"on ix runtime"`).
   */
  pronunciations?: Array<string | readonly string[]>;
}

export interface HotwordMatch {
  term: string;
  matchedText: string;
  matchedIpa: string;
  termIpa: string;
  startWord: number;
  endWord: number;
  startMs: number;
  endMs: number;
  similarity: number;
  acousticDelta: number;
}

export interface HotwordOptions {
  /** Minimum phonetic similarity in [0, 1] required to snap (default: adaptive 0.68..0.80). */
  minSimilarity?: number;
  /** Maximum consecutive decoded words that a single hotword can span (default: 6). */
  maxSpanWords?: number;
}

export const CLEAN_EN_IPA_PHONES: readonly string[] = [
  "ə", "n", "ɪ", "s", "l", "t", "ɹ", "k", "i", "d",
  "m", "ɛ", "ɑ", "æ", "z", "b", "ɝ", "p", "oʊ", "f",
  "eɪ", "g", "aɪ", "ɔ", "u", "v", "ŋ", "ʃ", "h", "w",
  "ʌ", "d͡ʒ", "j", "t͡ʃ", "ʊ", "θ", "aʊ", "ɔɪ", "ʒ", "ð",
  "ɪə", "e", "eə",
];

export const DEFAULT_PHONE_TO_ID: ReadonlyMap<string, number> = new Map(
  CLEAN_EN_IPA_PHONES.map((p, i) => [p, i]),
);

const ENGLISH_OVERRIDES: Record<string, readonly string[]> = {
  a: ["ə"], an: ["æ", "n"], the: ["ð", "ə"], to: ["t", "u"], of: ["ʌ", "v"],
  in: ["ɪ", "n"], is: ["ɪ", "z"], it: ["ɪ", "t"], i: ["aɪ"], we: ["w", "i"],
  are: ["ɑ", "ɹ"], be: ["b", "i"], me: ["m", "i"], he: ["h", "i"], she: ["ʃ", "i"],
  you: ["j", "u"], they: ["ð", "eɪ"], that: ["ð", "æ", "t"], this: ["ð", "ɪ", "s"],
  have: ["h", "æ", "v"], one: ["w", "ʌ", "n"], once: ["w", "ʌ", "n", "s"],
  into: ["ɪ", "n", "t", "u"], also: ["ɔ", "l", "s", "oʊ"], yes: ["j", "ɛ", "s"],
  yeah: ["j", "æ"], regular: ["ɹ", "ɛ", "g", "j", "ə", "l", "ɝ"],
  pieces: ["p", "i", "s", "ɪ", "z"], quite: ["k", "w", "aɪ", "t"], do: ["d", "u"],
  as: ["æ", "z"], for: ["f", "ɔ", "ɹ"], or: ["ɔ", "ɹ"], from: ["f", "ɹ", "ʌ", "m"],
  was: ["w", "ʌ", "z"], were: ["w", "ɝ"], what: ["w", "ʌ", "t"], where: ["w", "ɛ", "ɹ"],
  when: ["w", "ɛ", "n"], why: ["w", "aɪ"], which: ["w", "ɪ", "t͡ʃ"],
  while: ["w", "aɪ", "l"], white: ["w", "aɪ", "t"], who: ["h", "u"],
  with: ["w", "ɪ", "θ"], would: ["w", "ʊ", "d"], could: ["k", "ʊ", "d"],
  should: ["ʃ", "ʊ", "d"],
  "i'm": ["aɪ", "m"], "i've": ["aɪ", "v"], "i'll": ["aɪ", "l"], "i'd": ["aɪ", "d"],
  "you're": ["j", "ʊ", "ɹ"], "you've": ["j", "u", "v"], "you'll": ["j", "u", "l"], "you'd": ["j", "u", "d"],
  "we're": ["w", "ɪ", "ɹ"], "we've": ["w", "i", "v"], "we'll": ["w", "i", "l"], "we'd": ["w", "i", "d"],
  "they're": ["ð", "ɛ", "ɹ"], "they've": ["ð", "eɪ", "v"], "they'll": ["ð", "eɪ", "l"], "they'd": ["ð", "eɪ", "d"],
  "he's": ["h", "i", "z"], "he'll": ["h", "i", "l"], "he'd": ["h", "i", "d"],
  "she's": ["ʃ", "i", "z"], "she'll": ["ʃ", "i", "l"], "she'd": ["ʃ", "i", "d"],
  "it's": ["ɪ", "t", "s"], "it'll": ["ɪ", "t", "ə", "l"], "it'd": ["ɪ", "t", "ə", "d"],
  "that's": ["ð", "æ", "t", "s"], "there's": ["ð", "ɛ", "ɹ", "z"], "here's": ["h", "ɪ", "ɹ", "z"],
  "what's": ["w", "ʌ", "t", "s"], "who's": ["h", "u", "z"], "where's": ["w", "ɛ", "ɹ", "z"],
  "let's": ["l", "ɛ", "t", "s"], "don't": ["d", "oʊ", "n", "t"],
  "doesn't": ["d", "ʌ", "z", "ə", "n", "t"], "didn't": ["d", "ɪ", "d", "ə", "n", "t"],
  "can't": ["k", "æ", "n", "t"], cannot: ["k", "æ", "n", "ɑ", "t"],
  "won't": ["w", "oʊ", "n", "t"], "wouldn't": ["w", "ʊ", "d", "ə", "n", "t"],
  "couldn't": ["k", "ʊ", "d", "ə", "n", "t"], "shouldn't": ["ʃ", "ʊ", "d", "ə", "n", "t"],
  "isn't": ["ɪ", "z", "ə", "n", "t"], "aren't": ["ɑ", "ɹ", "n", "t"],
  "wasn't": ["w", "ʌ", "z", "ə", "n", "t"], "weren't": ["w", "ɝ", "n", "t"],
  "haven't": ["h", "æ", "v", "ə", "n", "t"], "hasn't": ["h", "æ", "z", "ə", "n", "t"],
  "hadn't": ["h", "æ", "d", "ə", "n", "t"], "ain't": ["eɪ", "n", "t"],
  ok: ["oʊ", "k", "eɪ"], okay: ["oʊ", "k", "eɪ"],
  um: ["ʌ", "m"], uh: ["ʌ"], mm: ["m"], hmm: ["h", "m"],
  eight: ["eɪ", "t"],
};

const LETTER_IPA: Record<string, readonly string[]> = {
  a: ["eɪ"], b: ["b", "i"], c: ["s", "i"], d: ["d", "i"], e: ["i"],
  f: ["ɛ", "f"], g: ["d͡ʒ", "i"], h: ["eɪ", "t͡ʃ"], i: ["aɪ"], j: ["d͡ʒ", "eɪ"],
  k: ["k", "eɪ"], l: ["ɛ", "l"], m: ["ɛ", "m"], n: ["ɛ", "n"], o: ["oʊ"],
  p: ["p", "i"], q: ["k", "j", "u"], r: ["ɑ", "ɹ"], s: ["ɛ", "s"], t: ["t", "i"],
  u: ["j", "u"], v: ["v", "i"], w: ["d", "ʌ", "b", "ə", "l", "j", "u"],
  x: ["ɛ", "k", "s"], y: ["w", "aɪ"], z: ["z", "i"],
};

const TECH_SPELLED_VARIANTS: Record<string, readonly string[]> = {
  mb: ["megabyte", "megabytes", "em bee"],
  kb: ["kilobyte", "kilobytes", "kay bee"],
  gb: ["gigabyte", "gigabytes", "gee bee"],
  tb: ["terabyte", "terabytes", "tee bee"],
  ms: ["millisecond", "milliseconds", "em ess"],
  hz: ["hertz"],
  khz: ["kilohertz"],
  simd: ["sim dee", "sim d", "s i m d"],
  wasm: ["waz um", "w a s m"],
  onnx: ["on ix", "on ex", "o n n x"],
  onnxruntime: ["on ix runtime", "on ex runtime", "on ix run time"],
  webassembly: ["web assembly"],
  ipa: ["i p a"],
  int8: ["int eight", "in tate"],
  int4: ["int four"],
  fp16: ["fp sixteen", "f p sixteen"],
  fp32: ["fp thirty two", "f p thirty two"],
  bf16: ["b f sixteen", "bf sixteen"],
  q4: ["q four"],
  bpe: ["b p e"],
  ctc: ["c t c"],
  asr: ["a s r"],
  stt: ["s t t"],
  tts: ["t t s"],
  g2p: ["g two p"],
  p2g: ["p two g"],
  api: ["a p i"],
  cpu: ["c p u"],
  gpu: ["g p u"],
  cli: ["c l i"],
  sdk: ["s d k"],
  url: ["u r l"],
  http: ["h t t p"],
  https: ["h t t p s"],
  json: ["jason", "j s o n"],
  yaml: ["yamel"],
  sql: ["sequel", "s q l"],
  cuda: ["koo da"],
  pytorch: ["pie torch"],
  hama: ["ha ma"],
  zig: ["zig"],
  rust: ["rust"],
  rope: ["rope"],
};

const FALLBACK_RULES: ReadonlyArray<readonly [string, readonly string[]]> = [
  ["tion", ["ʃ", "ə", "n"]],
  ["sion", ["ʒ", "ə", "n"]],
  ["tious", ["ʃ", "ə", "s"]],
  ["cious", ["ʃ", "ə", "s"]],
  ["ough", ["oʊ"]],
  ["igh", ["aɪ"]],
  ["tch", ["t͡ʃ"]],
  ["dge", ["d͡ʒ"]],
  ["sch", ["ʃ"]],
  ["thr", ["θ", "ɹ"]],
  ["ch", ["t͡ʃ"]],
  ["sh", ["ʃ"]],
  ["th", ["θ"]],
  ["ph", ["f"]],
  ["wh", ["w"]],
  ["ng", ["ŋ"]],
  ["nk", ["ŋ", "k"]],
  ["ck", ["k"]],
  ["qu", ["k", "w"]],
  ["kn", ["n"]],
  ["wr", ["ɹ"]],
  ["ee", ["i"]],
  ["ea", ["i"]],
  ["oo", ["u"]],
  ["ou", ["aʊ"]],
  ["ow", ["oʊ"]],
  ["oi", ["ɔɪ"]],
  ["oy", ["ɔɪ"]],
  ["ai", ["eɪ"]],
  ["ay", ["eɪ"]],
  ["au", ["ɔ"]],
  ["aw", ["ɔ"]],
  ["ei", ["eɪ"]],
  ["ie", ["i"]],
  ["oa", ["oʊ"]],
  ["er", ["ɝ"]],
  ["ir", ["ɝ"]],
  ["ur", ["ɝ"]],
  ["ar", ["ɑ", "ɹ"]],
  ["or", ["ɔ", "ɹ"]],
];

const SINGLE_CHAR_MAP: Record<string, readonly string[]> = {
  a: ["æ"], b: ["b"], c: ["k"], d: ["d"], e: ["ɛ"],
  f: ["f"], g: ["g"], h: ["h"], i: ["ɪ"], j: ["d͡ʒ"],
  k: ["k"], l: ["l"], m: ["m"], n: ["n"], o: ["ɑ"],
  p: ["p"], q: ["k"], r: ["ɹ"], s: ["s"], t: ["t"],
  u: ["ʌ"], v: ["v"], w: ["w"], x: ["k", "s"], y: ["j"],
  z: ["z"],
};

const ONES = [
  "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
  "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
  "seventeen", "eighteen", "nineteen",
];
const TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];

const intToWords = (n: number): string => {
  if (n < 0) return `minus ${intToWords(-n)}`;
  if (n < 20) return ONES[n];
  if (n < 100) {
    const t = Math.floor(n / 10);
    const r = n % 10;
    return r === 0 ? TENS[t] : `${TENS[t]} ${ONES[r]}`;
  }
  if (n < 1000) {
    const h = Math.floor(n / 100);
    const r = n % 100;
    return r === 0 ? `${ONES[h]} hundred` : `${ONES[h]} hundred ${intToWords(r)}`;
  }
  if (n >= 1100 && n <= 2099 && n % 100 !== 0) {
    const hi = Math.floor(n / 100);
    const lo = n % 100;
    return lo < 10 ? `${intToWords(hi)} oh ${ONES[lo]}` : `${intToWords(hi)} ${intToWords(lo)}`;
  }
  for (const [scale, name] of [[1_000_000_000, "billion"], [1_000_000, "million"], [1_000, "thousand"]] as const) {
    if (n >= scale) {
      const q = Math.floor(n / scale);
      const r = n % scale;
      return r === 0 ? `${intToWords(q)} ${name}` : `${intToWords(q)} ${name} ${intToWords(r)}`;
    }
  }
  return String(n).split("").map((d) => ONES[Number(d)] ?? d).join(" ");
};

const verbalizeNumber = (s: string): string => {
  const clean = s.replaceAll(",", "");
  if (clean.includes(".")) {
    const [whole, frac] = clean.split(".", 2);
    const w = /^\d+$/.test(whole) ? intToWords(Number(whole)) : "";
    const f = frac.split("").filter((c) => /\d/.test(c)).map((c) => ONES[Number(c)]).join(" ");
    return `${w} point ${f}`.trim();
  }
  if (!/^\d+$/.test(clean)) return clean;
  if (clean.length > 10) return clean.split("").map((c) => ONES[Number(c)]).join(" ");
  return intToWords(Number(clean));
};

export const normalizeEnglishText = (text: string): string => {
  if (!text) return "";
  let s = text
    .normalize("NFKC")
    .replace(/[\u2018\u2019\u201a\u201b`]/g, "'")
    .replace(/[\u201c\u201d\u2013\u2014\-_/]/g, " ")
    .replaceAll("&", " and ");
  s = s.replace(/\d[\d,]*(?:\.\d+)?/g, (m) => ` ${verbalizeNumber(m)} `);
  s = s.toLowerCase().replace(/[^a-z' ]+/g, " ");
  const out: string[] = [];
  for (const tok of s.trim().split(/\s+/)) {
    const cleaned = tok.replace(/^'+|'+$/g, "");
    if (!cleaned) continue;
    out.push(ENGLISH_OVERRIDES[tok] ? tok : cleaned);
  }
  return out.join(" ");
};

export const fallbackEnG2p = (word: string): string[] => {
  const w = word.toLowerCase().replace(/[^a-z]/g, "");
  if (!w) return [];
  const out: string[] = [];
  let i = 0;
  const n = w.length;
  while (i < n) {
    let matched = false;
    for (const [pat, phones] of FALLBACK_RULES) {
      if (w.startsWith(pat, i)) {
        out.push(...phones);
        i += pat.length;
        matched = true;
        break;
      }
    }
    if (matched) continue;
    const ch = w[i];
    if (ch === "e" && i === n - 1 && n > 2 && !"aeiou".includes(w[i - 1])) {
      i += 1;
      continue;
    }
    if (ch === "c" && i + 1 < n && "eiy".includes(w[i + 1])) {
      out.push("s");
    } else if (ch === "g" && i + 1 < n && "eiy".includes(w[i + 1])) {
      out.push("d͡ʒ");
    } else if (ch === "y" && i === n - 1 && n > 1) {
      out.push("i");
    } else if (SINGLE_CHAR_MAP[ch]) {
      if (i + 1 < n && w[i + 1] === ch && !"aeiou".includes(ch)) i += 1;
      out.push(...SINGLE_CHAR_MAP[ch]);
    }
    i += 1;
  }
  return out;
};

const logAdd = (a: number, b: number): number => {
  if (a === -Infinity) return b;
  if (b === -Infinity) return a;
  return a > b ? a + Math.log1p(Math.exp(b - a)) : b + Math.log1p(Math.exp(a - b));
};

export class CompactWordBigramLM {
  static readonly BOS_ID = 0xffff;
  static readonly OOV_ID = 0xfffe;

  readonly words: string[];
  readonly word2id: Map<string, number>;
  readonly unigramLogp: Float32Array;
  private readonly bigramKeys: Uint32Array;
  private readonly bigramLogp: Float32Array;
  readonly wordIpaIds: Uint8Array[];
  readonly backoffLog: number;
  readonly oovLogp: number;
  private readonly ipaTextCache = new Map<string, number[]>();

  private constructor(
    words: string[],
    unigramLogp: Float32Array,
    bigramKeys: Uint32Array,
    bigramLogp: Float32Array,
    wordIpaIds: Uint8Array[],
    backoffLog: number,
    oovLogp: number,
  ) {
    this.words = words;
    this.word2id = new Map(words.map((w, i) => [w, i]));
    this.unigramLogp = unigramLogp;
    this.bigramKeys = bigramKeys;
    this.bigramLogp = bigramLogp;
    this.wordIpaIds = wordIpaIds;
    this.backoffLog = backoffLog;
    this.oovLogp = oovLogp;
  }

  static fromBytes(raw: Uint8Array | ArrayBuffer): CompactWordBigramLM {
    const bytes = raw instanceof Uint8Array ? raw : new Uint8Array(raw);
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const magic = String.fromCharCode(bytes[0], bytes[1], bytes[2], bytes[3]);
    let vocabSize: number;
    let vocabLen: number;
    let nBi: number;
    let ipaLen: number;
    let backoffLog: number;
    let oovLogp: number;
    let off: number;

    if (magic === "HWM2") {
      vocabSize = dv.getUint16(4, true);
      vocabLen = dv.getUint32(6, true);
      nBi = dv.getUint32(10, true);
      ipaLen = dv.getUint32(14, true);
      backoffLog = dv.getFloat32(18, true);
      oovLogp = dv.getFloat32(22, true);
      off = 26;
    } else if (magic === "HWM1") {
      vocabSize = dv.getUint16(4, true);
      vocabLen = dv.getUint32(6, true);
      nBi = dv.getUint32(10, true);
      ipaLen = 0;
      backoffLog = dv.getFloat32(14, true);
      oovLogp = dv.getFloat32(18, true);
      off = 22;
    } else {
      throw new Error(`Invalid CompactWordBigramLM magic: ${magic}`);
    }

    const vocabStr = new TextDecoder("utf-8").decode(bytes.subarray(off, off + vocabLen));
    const words = vocabStr ? vocabStr.split("\n") : [];
    off += vocabLen;

    const unigramLogp = new Float32Array(vocabSize);
    for (let i = 0; i < vocabSize; i++) {
      unigramLogp[i] = (bytes[off + i] / 255.0) * 14.0 - 14.0;
    }
    off += vocabSize;

    const bigramKeys = new Uint32Array(nBi);
    const bigramLogp = new Float32Array(nBi);
    for (let i = 0; i < nBi; i++) {
      const p = off + i * 5;
      bigramKeys[i] = dv.getUint32(p, true);
      bigramLogp[i] = (bytes[p + 4] / 255.0) * 12.0 - 12.0;
    }
    off += nBi * 5;

    const wordIpaIds: Uint8Array[] = new Array(vocabSize);
    if (ipaLen > 0) {
      const endIpa = off + ipaLen;
      for (let i = 0; i < vocabSize; i++) {
        if (off >= endIpa) {
          wordIpaIds[i] = new Uint8Array(0);
          continue;
        }
        const ln = bytes[off++];
        wordIpaIds[i] = bytes.slice(off, off + ln);
        off += ln;
      }
    } else {
      for (let i = 0; i < vocabSize; i++) wordIpaIds[i] = new Uint8Array(0);
    }

    return new CompactWordBigramLM(words, unigramLogp, bigramKeys, bigramLogp, wordIpaIds, backoffLog, oovLogp);
  }

  private lookupBigram(key: number): number | undefined {
    const keys = this.bigramKeys;
    let lo = 0;
    let hi = keys.length - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >>> 1;
      const k = keys[mid];
      if (k === key) return this.bigramLogp[mid];
      if (k < key) lo = mid + 1;
      else hi = mid - 1;
    }
    return undefined;
  }

  scoreWord(prevWid: number, word: string): { logp: number; wid: number; isInVocab: boolean } {
    const wid = this.word2id.get(word);
    if (wid === undefined) {
      return { logp: this.oovLogp, wid: CompactWordBigramLM.OOV_ID, isInVocab: false };
    }
    if (prevWid !== CompactWordBigramLM.OOV_ID) {
      const key = ((prevWid << 16) | wid) >>> 0;
      const hit = this.lookupBigram(key);
      if (hit !== undefined) return { logp: hit, wid, isInVocab: true };
    }
    return { logp: this.backoffLog + this.unigramLogp[wid], wid, isInVocab: true };
  }

  wordToIpaIds(word: string, phoneToId: ReadonlyMap<string, number> = DEFAULT_PHONE_TO_ID): number[] {
    const w = word.toLowerCase();
    const wid = this.word2id.get(w);
    if (wid !== undefined && this.wordIpaIds[wid] && this.wordIpaIds[wid].length > 0) {
      return Array.from(this.wordIpaIds[wid]);
    }
    const ov = ENGLISH_OVERRIDES[w];
    if (ov) {
      const out: number[] = [];
      for (const p of ov) {
        const id = phoneToId.get(p);
        if (id !== undefined) out.push(id);
      }
      return out;
    }
    // Simple morphological suffix stem check against lexicon
    for (const [suf, addPhones] of [
      ["ing", ["ɪ", "ŋ"]],
      ["ed", ["d"]],
      ["s", ["s"]],
    ] as const) {
      if (w.length > suf.length + 2 && w.endsWith(suf)) {
        const stem = w.slice(0, -suf.length);
        const swid = this.word2id.get(stem);
        if (swid !== undefined && this.wordIpaIds[swid]?.length > 0) {
          const out = Array.from(this.wordIpaIds[swid]);
          for (const p of addPhones) {
            const id = phoneToId.get(p);
            if (id !== undefined) out.push(id);
          }
          return out;
        }
      }
    }
    const phones = fallbackEnG2p(w);
    const out: number[] = [];
    for (const p of phones) {
      const id = phoneToId.get(p);
      if (id !== undefined) out.push(id);
    }
    return out;
  }

  textToIpaIds(
    text: string,
    wbId = 43,
    phoneToId: ReadonlyMap<string, number> = DEFAULT_PHONE_TO_ID,
  ): number[] {
    const cacheKey = `${wbId}|${text}`;
    const hit = this.ipaTextCache.get(cacheKey);
    if (hit) return hit;

    const norm = normalizeEnglishText(text);
    const out: number[] = [];
    let first = true;
    for (const w of norm.split(" ")) {
      if (!w) continue;
      const pids = this.wordToIpaIds(w, phoneToId);
      if (pids.length === 0) continue;
      if (!first && wbId >= 0) out.push(wbId);
      for (let i = 0; i < pids.length; i++) out.push(pids[i]);
      first = false;
    }
    if (this.ipaTextCache.size > 20_000) this.ipaTextCache.clear();
    this.ipaTextCache.set(cacheKey, out);
    return out;
  }
}

export const textToIpaIdsStandalone = (
  text: string,
  wbId = 43,
  phoneToId: ReadonlyMap<string, number> = DEFAULT_PHONE_TO_ID,
  wordLm?: CompactWordBigramLM | null,
): number[] => {
  if (wordLm) return wordLm.textToIpaIds(text, wbId, phoneToId);
  const norm = normalizeEnglishText(text);
  const out: number[] = [];
  let first = true;
  for (const w of norm.split(" ")) {
    if (!w) continue;
    const phones = ENGLISH_OVERRIDES[w] ?? fallbackEnG2p(w);
    const pids: number[] = [];
    for (const p of phones) {
      const id = phoneToId.get(p);
      if (id !== undefined) pids.push(id);
    }
    if (pids.length === 0) continue;
    if (!first && wbId >= 0) out.push(wbId);
    out.push(...pids);
    first = false;
  }
  return out;
};

interface WordBeamState {
  ids: number[];
  spans: WordBeamSpan[];
  pb: number;
  pnb: number;
  lmScore: number;
  prevWid: number;
  curWord: string;
}

export const ctcWordBeamNbest = (
  logProbs: Float32Array,
  frames: number,
  vocab: number,
  blankId: number,
  textTokens: readonly string[],
  options: {
    wordLm?: CompactWordBigramLM | null;
    lmWeight?: number;
    wordBonus?: number;
    oovPenalty?: number;
    beamSize?: number;
    topkTokens?: number;
    blankSkipProb?: number;
  } = {},
): WordBeamCandidate[] => {
  if (frames <= 0 || vocab <= 0 || logProbs.length === 0) {
    return [{ text: "", ids: [], spans: [], acousticLogp: 0, lmScore: 0 }];
  }

  const wordLm = options.wordLm ?? null;
  const lmWeight = options.lmWeight ?? 0.15;
  const wordBonus = options.wordBonus ?? 0.9;
  const oovPenalty = options.oovPenalty ?? 0.0;
  const beamSize = Math.max(1, options.beamSize ?? 12);
  const k = Math.min(options.topkTokens ?? 8, vocab);
  const blankSkipLp = Math.log(options.blankSkipProb ?? 0.97);
  const bos = CompactWordBigramLM.BOS_ID;

  const nTok = textTokens.length;
  const startsWord = new Uint8Array(nTok);
  const cleanPiece: string[] = new Array(nTok).fill("");
  for (let i = 0; i < nTok; i++) {
    const raw = textTokens[i];
    if (!raw || raw === "<blank>" || raw === "<pad>" || raw === "<unk>" || raw === "<s>" || raw === "</s>") continue;
    if (raw.startsWith("▁") || raw.startsWith("Ġ") || raw === " ") {
      startsWord[i] = 1;
      cleanPiece[i] = raw.replaceAll("▁", "").replaceAll("Ġ", "").trim().toLowerCase();
    } else {
      cleanPiece[i] = raw.toLowerCase();
    }
  }

  const scoreFinish = (lms: number, prevWid: number, cw: string): [number, number] => {
    if (!cw || !wordLm) return [lms, prevWid];
    const r = wordLm.scoreWord(prevWid, cw);
    const bonus = r.isInVocab ? wordBonus : wordBonus - oovPenalty;
    return [lms + lmWeight * r.logp + bonus, r.wid];
  };

  let beams = new Map<string, WordBeamState>([
    ["", { ids: [], spans: [], pb: 0, pnb: -Infinity, lmScore: 0, prevWid: bos, curWord: "" }],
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

    const next = new Map<string, WordBeamState>();
    const merge = (
      key: string,
      ids: number[],
      spans: WordBeamSpan[],
      addPb: number,
      addPnb: number,
      lms: number,
      pwid: number,
      cw: string,
    ) => {
      const cur = next.get(key);
      if (!cur) {
        next.set(key, { ids, spans, pb: addPb, pnb: addPnb, lmScore: lms, prevWid: pwid, curWord: cw });
      } else {
        if (logAdd(addPb, addPnb) > logAdd(cur.pb, cur.pnb)) cur.spans = spans;
        cur.pb = logAdd(cur.pb, addPb);
        cur.pnb = logAdd(cur.pnb, addPnb);
      }
    };

    for (const [key, st] of beams.entries()) {
      const pTot = logAdd(st.pb, st.pnb);
      merge(key, st.ids, st.spans, pTot + lpBlank, -Infinity, st.lmScore, st.prevWid, st.curWord);
      const lastTok = st.ids.length > 0 ? st.ids[st.ids.length - 1] : -1;

      for (let j = 0; j < k; j++) {
        const c = topIdx[j];
        if (c === blankId) continue;
        const lpC = topVal[j];

        const extend = (acLp: number) => {
          let newLms = st.lmScore;
          let newPwid = st.prevWid;
          let newCw = st.curWord;
          if (c < nTok && startsWord[c]) {
            [newLms, newPwid] = scoreFinish(st.lmScore, st.prevWid, st.curWord);
            newCw = cleanPiece[c];
          } else if (c < nTok) {
            newCw = st.curWord + cleanPiece[c];
          }
          const extKey = key ? `${key},${c}` : `${c}`;
          merge(
            extKey,
            [...st.ids, c],
            [...st.spans, { tok: c, startF: t, endF: t + 1, peakLp: lpC }],
            -Infinity,
            acLp,
            newLms,
            newPwid,
            newCw,
          );
        };

        if (c === lastTok) {
          if (st.pnb > -Infinity) {
            const upd = st.spans.slice();
            const last = upd[upd.length - 1];
            upd[upd.length - 1] = { tok: last.tok, startF: last.startF, endF: t + 1, peakLp: Math.max(last.peakLp, lpC) };
            merge(key, st.ids, upd, -Infinity, st.pnb + lpC, st.lmScore, st.prevWid, st.curWord);
          }
          if (st.pb > -Infinity) extend(st.pb + lpC);
        } else {
          extend(pTot + lpC);
        }
      }
    }

    if (next.size > beamSize) {
      const ranked = [...next.entries()]
        .sort((a, b) => (logAdd(b[1].pb, b[1].pnb) + b[1].lmScore) - (logAdd(a[1].pb, a[1].pnb) + a[1].lmScore))
        .slice(0, beamSize);
      beams = new Map(ranked);
    } else {
      beams = next;
    }
  }

  const byText = new Map<string, WordBeamCandidate>();
  for (const st of beams.values()) {
    const ac = logAdd(st.pb, st.pnb);
    const [finLms] = scoreFinish(st.lmScore, st.prevWid, st.curWord);
    const pieces: string[] = [];
    for (const id of st.ids) {
      if (id >= 0 && id < nTok) pieces.push(textTokens[id]);
    }
    const txt = pieces.join("").replaceAll("▁", " ").replaceAll("Ġ", " ").toLowerCase().replace(/\s+/g, " ").trim();
    const prev = byText.get(txt);
    if (!prev || ac + finLms > prev.acousticLogp + prev.lmScore) {
      byText.set(txt, { text: txt, ids: st.ids, spans: st.spans, acousticLogp: ac, lmScore: finLms });
    }
  }

  const out = [...byText.values()];
  out.sort((a, b) => (b.acousticLogp + b.lmScore) - (a.acousticLogp + a.lmScore));
  return out;
};

export const ctcForwardLogProb = (
  logProbs: Float32Array,
  frames: number,
  vocab: number,
  targets: readonly number[],
  blankId: number,
  startFrame = 0,
  endFrame = frames,
): number => {
  const f0 = Math.max(0, startFrame);
  const f1 = Math.min(frames, endFrame);
  const T = f1 - f0;
  const L = targets.length;
  if (T <= 0) return L === 0 ? 0 : -1e9;
  if (L === 0) {
    let s = 0;
    for (let t = f0; t < f1; t++) s += logProbs[t * vocab + blankId];
    return s;
  }
  if (L > T) return -1e9;

  const S = 2 * L + 1;
  const ext = new Int32Array(S);
  ext.fill(blankId);
  for (let i = 0; i < L; i++) ext[2 * i + 1] = targets[i];

  const canSkip = new Uint8Array(S);
  for (let s = 3; s < S; s += 2) {
    if (ext[s] !== ext[s - 2]) canSkip[s] = 1;
  }

  const NEG_INF = -1e30;
  let alpha = new Float64Array(S);
  let next = new Float64Array(S);
  alpha.fill(NEG_INF);
  alpha[0] = logProbs[f0 * vocab + blankId];
  alpha[1] = logProbs[f0 * vocab + ext[1]];

  for (let t = f0 + 1; t < f1; t++) {
    const base = t * vocab;
    for (let s = 0; s < S; s++) {
      let acc = alpha[s];
      if (s > 0) acc = logAdd(acc, alpha[s - 1]);
      if (canSkip[s]) acc = logAdd(acc, alpha[s - 2]);
      next[s] = acc + logProbs[base + ext[s]];
    }
    const tmp = alpha;
    alpha = next;
    next = tmp;
  }

  return logAdd(alpha[S - 1], alpha[S - 2]);
};

export const rescoreCandidatesWithIpa = (
  candidates: readonly WordBeamCandidate[],
  phonemeLogProbs: Float32Array,
  phFrames: number,
  phVocab: number,
  phBlankId: number,
  phWbId: number,
  phoneToId: ReadonlyMap<string, number>,
  wordLm?: CompactWordBigramLM | null,
  ipaWeight = 0.8,
): WordBeamCandidate => {
  if (candidates.length === 0) {
    return { text: "", ids: [], spans: [], acousticLogp: 0, lmScore: 0 };
  }
  if (candidates.length === 1 || ipaWeight <= 0 || phFrames <= 0) {
    return candidates[0];
  }
  let best = candidates[0];
  let bestTot = -Infinity;
  for (const cand of candidates) {
    const ipaIds = textToIpaIdsStandalone(cand.text, phWbId, phoneToId, wordLm);
    const ipaLp = ctcForwardLogProb(phonemeLogProbs, phFrames, phVocab, ipaIds, phBlankId);
    const tot = cand.acousticLogp + cand.lmScore + ipaWeight * ipaLp;
    if (tot > bestTot) {
      bestTot = tot;
      best = cand;
    }
  }
  return best;
};

// ── 40ms Clean-IPA Acoustic Hotword Snapping ──────────────────────────────────────────────

const NEAR_PHONE_GROUPS: readonly (readonly string[])[] = [
  ["ə", "ɪ", "ʌ", "ɛ", "e"],
  ["ɑ", "ɔ", "æ"],
  ["i", "ɪ", "ɪə"],
  ["u", "ʊ"],
  ["oʊ", "ɔ", "ɑ"],
  ["eɪ", "ɛ", "e", "eə"],
  ["aɪ", "ɑ", "æ"],
  ["s", "z"],
  ["t", "d"],
  ["p", "b"],
  ["k", "g"],
  ["f", "v", "θ"],
  ["θ", "ð", "d", "t"],
  ["ʃ", "ʒ", "t͡ʃ", "d͡ʒ"],
  ["n", "ŋ", "m"],
  ["ɹ", "ɝ", "l"],
];

const NEAR_PHONE_PAIRS = new Set<string>();
for (const grp of NEAR_PHONE_GROUPS) {
  for (let i = 0; i < grp.length; i++) {
    for (let j = i + 1; j < grp.length; j++) {
      NEAR_PHONE_PAIRS.add(`${grp[i]}|${grp[j]}`);
      NEAR_PHONE_PAIRS.add(`${grp[j]}|${grp[i]}`);
    }
  }
}

const phoneSubCost = (a: string, b: string): number => {
  if (a === b) return 0;
  if (NEAR_PHONE_PAIRS.has(`${a}|${b}`)) return 0.4;
  return 1.0;
};

export const weightedPhoneDistance = (a: readonly string[], b: readonly string[]): number => {
  const m = a.length;
  const n = b.length;
  if (m === 0) return n;
  if (n === 0) return m;
  let prev = new Float32Array(n + 1);
  let curr = new Float32Array(n + 1);
  for (let j = 0; j <= n; j++) prev[j] = j;
  for (let i = 1; i <= m; i++) {
    curr[0] = i;
    const ai = a[i - 1];
    for (let j = 1; j <= n; j++) {
      const del = prev[j] + 1.0;
      const ins = curr[j - 1] + 1.0;
      const sub = prev[j - 1] + phoneSubCost(ai, b[j - 1]);
      curr[j] = del < ins ? (del < sub ? del : sub) : (ins < sub ? ins : sub);
    }
    const tmp = prev;
    prev = curr;
    curr = tmp;
  }
  return prev[n];
};

const spellLettersIpa = (letters: string): string[] => {
  const out: string[] = [];
  for (const ch of letters.toLowerCase()) {
    const p = LETTER_IPA[ch];
    if (p) out.push(...p);
  }
  return out;
};

const numberSpokenVariants = (numStr: string): string[] => {
  const clean = numStr.replaceAll(",", "");
  const primary = verbalizeNumber(clean);
  const out = new Set<string>([primary]);
  // Natural spoken 3-digit numbers: "161" -> "one sixty one", "192" -> "one ninety two"
  if (/^\d{3}$/.test(clean) && clean[0] !== "0") {
    const h = Number(clean[0]);
    const rest = Number(clean.slice(1));
    if (rest >= 10) out.add(`${ONES[h]} ${intToWords(rest)}`);
    else if (rest > 0) out.add(`${ONES[h]} oh ${ONES[rest]}`);
  }
  return [...out];
};

const expandTokenToSpokenVariants = (rawTok: string): string[] => {
  const clean = rawTok.replace(/^[^a-zA-Z0-9.]+|[^a-zA-Z0-9.]+$/g, "");
  if (!clean) return [];
  const low = clean.toLowerCase();
  if (TECH_SPELLED_VARIANTS[low]) return [...TECH_SPELLED_VARIANTS[low]];

  // Pure numeric token
  if (/^\d[\d,]*(?:\.\d+)?$/.test(clean)) return numberSpokenVariants(clean);

  // Split CamelCase and alpha<->digit boundaries (e.g. WebAssembly -> Web Assembly, INT8 -> INT 8)
  const parts = clean
    .replace(/([a-z])([A-Z])/g, "$1 $2")
    .replace(/([A-Z]+)([A-Z][a-z])/g, "$1 $2")
    .replace(/([a-zA-Z])(\d)/g, "$1 $2")
    .replace(/(\d)([a-zA-Z])/g, "$1 $2")
    .split(/[\s\-_/]+/)
    .filter(Boolean);

  if (parts.length > 1) {
    let combos: string[] = [""];
    for (const part of parts) {
      const pVars = expandTokenToSpokenVariants(part).slice(0, 2);
      const next: string[] = [];
      for (const c of combos) {
        for (const pv of pVars) next.push(c ? `${c} ${pv}` : pv);
      }
      combos = next.slice(0, 4);
    }
    return combos;
  }

  // Single token: check ALL-CAPS short acronym (2-5 chars)
  if (/^[A-Z]{2,5}$/.test(clean)) {
    const spelled = clean.toLowerCase().split("").join(" ");
    const hasVowel = /[AEIOU]/.test(clean);
    return hasVowel ? [spelled, low] : [spelled];
  }
  return [low];
};

export interface CompiledHotword {
  canonical: string;
  /** Clean-IPA phone string sequences (without `<wb>`). */
  phoneSeqs: string[][];
  /** Clean-IPA phone ID sequences (without `<wb>`). */
  idSeqs: number[][];
}

export const compileHotwords = (
  hotwords: ReadonlyArray<string | HotwordTerm>,
  phoneToId: ReadonlyMap<string, number>,
  idToPhone: readonly string[],
  wordLm?: CompactWordBigramLM | null,
): CompiledHotword[] => {
  const compiled: CompiledHotword[] = [];
  for (const raw of hotwords) {
    const term: HotwordTerm = typeof raw === "string" ? { text: raw } : raw;
    const canonical = (term.canonical ?? term.text).trim();
    if (!canonical) continue;

    const seqMap = new Map<string, { phones: string[]; ids: number[] }>();
    const addIds = (ids: number[]) => {
      if (ids.length === 0) return;
      const phones = ids.map((id) => idToPhone[id] ?? "").filter(Boolean);
      if (phones.length === 0) return;
      const key = phones.join(" ");
      if (!seqMap.has(key)) seqMap.set(key, { phones, ids });
    };
    const addPhones = (phones: readonly string[]) => {
      const ids: number[] = [];
      for (const p of phones) {
        const id = phoneToId.get(p);
        if (id !== undefined) ids.push(id);
      }
      addIds(ids);
    };

    const addPhrase = (phrase: string) => {
      const toks = phrase.trim().split(/\s+/).filter(Boolean);
      let variants: string[][] = [[]];
      for (const tok of toks) {
        const low = tok.toLowerCase().replace(/^[^a-z0-9.]+|[^a-z0-9.]+$/g, "");
        if (low.length === 1 && LETTER_IPA[low] && /^[a-z]$/.test(low) && toks.length >= 2) {
          // Single-letter spelled token inside acronym expansion (e.g. "i p a")
          variants = variants.map((v) => [...v, ...LETTER_IPA[low]]);
          continue;
        }
        const spokenList = expandTokenToSpokenVariants(tok).slice(0, 3);
        const next: string[][] = [];
        for (const sp of spokenList) {
          const spToks = sp.split(/\s+/).filter(Boolean);
          const spPhones: string[] = [];
          for (const st of spToks) {
            if (st.length === 1 && LETTER_IPA[st] && spToks.length >= 2 && !/^[ai]$/.test(st)) {
              spPhones.push(...LETTER_IPA[st]);
            } else if (st.length === 1 && LETTER_IPA[st] && /^[A-Z]{2,5}$/.test(tok)) {
              spPhones.push(...LETTER_IPA[st]);
            } else {
              const ids = textToIpaIdsStandalone(st, -1, phoneToId, wordLm);
              for (const id of ids) {
                const ph = idToPhone[id];
                if (ph) spPhones.push(ph);
              }
            }
          }
          if (spPhones.length === 0) continue;
          for (const v of variants) next.push([...v, ...spPhones]);
        }
        if (next.length > 0) variants = next.slice(0, 6);
      }
      for (const v of variants) addPhones(v);
    };

    if (term.pronunciations && term.pronunciations.length > 0) {
      for (const pron of term.pronunciations) {
        const toks: readonly string[] = typeof pron === "string" ? pron.trim().split(/\s+/).filter(Boolean) : pron;
        if (toks.length > 0 && toks.every((t: string) => phoneToId.has(t))) {
          addPhones(toks);
        } else {
          addPhrase(typeof pron === "string" ? pron : pron.join(" "));
        }
      }
    } else {
      addPhrase(term.text);
      // Also allow pure letter-spelling for short all-caps tokens (e.g. "IPA", "SIMD")
      const stripped = term.text.trim();
      if (/^[A-Z]{2,5}$/.test(stripped)) addPhones(spellLettersIpa(stripped));
    }

    if (seqMap.size > 0) {
      const vals = [...seqMap.values()];
      compiled.push({
        canonical,
        phoneSeqs: vals.map((v) => v.phones),
        idSeqs: vals.map((v) => v.ids),
      });
    }
  }
  return compiled;
};

export interface WordSpanLike {
  word: string;
  startMs: number;
  endMs: number;
  confidence: number;
}

export interface PhonemeSpanLike {
  phoneme: string;
  startMs: number;
  endMs: number;
  confidence: number;
}

export const snapHotwordsWithIpa = <W extends WordSpanLike>(
  words: readonly W[],
  phonemeSpans: readonly PhonemeSpanLike[],
  phonemeLogProbs: Float32Array | null,
  phFrames: number,
  phVocab: number,
  phFrameMs: number,
  phBlankId: number,
  phoneToId: ReadonlyMap<string, number>,
  idToPhone: readonly string[],
  hotwords: ReadonlyArray<string | HotwordTerm>,
  wordLm?: CompactWordBigramLM | null,
  options: HotwordOptions = {},
): { text: string; words: W[]; matches: HotwordMatch[] } => {
  if (words.length === 0 || hotwords.length === 0) {
    return { text: words.map((w) => w.word).join(" "), words: [...words], matches: [] };
  }

  const compiled = compileHotwords(hotwords, phoneToId, idToPhone, wordLm);
  if (compiled.length === 0) {
    return { text: words.map((w) => w.word).join(" "), words: [...words], matches: [] };
  }

  const maxSpan = Math.max(1, options.maxSpanWords ?? 6);
  const userMinSim = options.minSimilarity;

  interface CandidateHit {
    startWord: number;
    endWord: number;
    canonical: string;
    matchedText: string;
    matchedIpa: string;
    termIpa: string;
    similarity: number;
    acousticDelta: number;
    rankScore: number;
  }

  const hits: CandidateHit[] = [];

  for (let i = 0; i < words.length; i++) {
    const maxJ = Math.min(words.length - 1, i + maxSpan - 1);
    for (let j = i; j <= maxJ; j++) {
      const startMs = words[i].startMs;
      const endMs = words[j].endMs;
      const spanWords = words.slice(i, j + 1);
      const matchedText = spanWords.map((w) => w.word).join(" ");

      // Extract 40ms acoustic IPA phones overlapping [startMs - 45ms, endMs + 45ms]
      const obsPhones: string[] = [];
      for (let p = 0; p < phonemeSpans.length; p++) {
        const ps = phonemeSpans[p];
        const mid = 0.5 * (ps.startMs + ps.endMs);
        if (mid >= startMs - 45 && mid <= endMs + 45) {
          obsPhones.push(ps.phoneme);
        }
      }
      // Fallback to text-derived IPA if acoustic span is empty
      const textIpaIds = textToIpaIdsStandalone(matchedText, -1, phoneToId, wordLm);
      const textPhones = textIpaIds.map((id) => idToPhone[id] ?? "").filter(Boolean);
      const cmpPhones = obsPhones.length > 0 ? obsPhones : textPhones;
      if (cmpPhones.length === 0) continue;

      for (const hw of compiled) {
        if (matchedText === hw.canonical) continue;

        let bestSim = -1;
        let bestIdx = -1;
        for (let v = 0; v < hw.phoneSeqs.length; v++) {
          const targetPhones = hw.phoneSeqs[v];
          const maxLen = Math.max(cmpPhones.length, targetPhones.length);
          if (maxLen === 0) continue;
          // Fast length-ratio filter
          if (Math.abs(cmpPhones.length - targetPhones.length) > Math.ceil(maxLen * 0.42) + 1) continue;

          const distObs = weightedPhoneDistance(cmpPhones, targetPhones);
          let sim = 1.0 - distObs / maxLen;
          if (textPhones.length > 0 && obsPhones.length > 0) {
            const distTxt = weightedPhoneDistance(textPhones, targetPhones);
            const simTxt = 1.0 - distTxt / Math.max(textPhones.length, targetPhones.length);
            sim = Math.max(sim, 0.7 * sim + 0.3 * simTxt);
          }
          if (sim > bestSim) {
            bestSim = sim;
            bestIdx = v;
          }
        }

        if (bestIdx < 0) continue;
        const targetPhones = hw.phoneSeqs[bestIdx];
        const targetIds = hw.idSeqs[bestIdx];
        const minSim =
          userMinSim ??
          (targetPhones.length <= 3 ? 0.82 : targetPhones.length <= 5 ? 0.72 : 0.65);
        if (bestSim < minSim) continue;

        // Verify directly against 40ms Clean-IPA neural posterior slice via CTC forward log-prob!
        let acousticDelta = 0;
        if (phonemeLogProbs && phFrames > 0 && phFrameMs > 0) {
          const f0 = Math.max(0, Math.floor((startMs - 60) / phFrameMs));
          const f1 = Math.min(phFrames, Math.ceil((endMs + 60) / phFrameMs));
          if (f1 > f0 && targetIds.length <= f1 - f0) {
            const hwLp = ctcForwardLogProb(phonemeLogProbs, phFrames, phVocab, targetIds, phBlankId, f0, f1);
            const origLp =
              textIpaIds.length > 0 && textIpaIds.length <= f1 - f0
                ? ctcForwardLogProb(phonemeLogProbs, phFrames, phVocab, textIpaIds, phBlankId, f0, f1)
                : hwLp;
            acousticDelta = hwLp - origLp;
            const maxAllowedDrop = Math.max(4.0, 1.0 * targetIds.length);
            if (acousticDelta < -maxAllowedDrop && bestSim < 0.92) continue;
          }
        }

        const clampedAc = Math.max(-5, Math.min(5, acousticDelta));
        const rankScore = bestSim + 0.03 * Math.min(targetPhones.length, 12) + 0.015 * clampedAc;
        hits.push({
          startWord: i,
          endWord: j,
          canonical: hw.canonical,
          matchedText,
          matchedIpa: cmpPhones.join(" "),
          termIpa: targetPhones.join(" "),
          similarity: Math.round(bestSim * 1000) / 1000,
          acousticDelta: Math.round(acousticDelta * 100) / 100,
          rankScore,
        });
      }
    }
  }

  if (hits.length === 0) {
    return { text: words.map((w) => w.word).join(" "), words: [...words], matches: [] };
  }

  // Greedy highest-score non-overlapping word-span resolution
  hits.sort((a, b) => b.rankScore - a.rankScore || (b.endWord - b.startWord) - (a.endWord - a.startWord));
  const chosen: CandidateHit[] = [];
  const used = new Uint8Array(words.length);
  for (const h of hits) {
    let overlaps = false;
    for (let k = h.startWord; k <= h.endWord; k++) {
      if (used[k]) {
        overlaps = true;
        break;
      }
    }
    if (overlaps) continue;
    for (let k = h.startWord; k <= h.endWord; k++) used[k] = 1;
    chosen.push(h);
  }
  chosen.sort((a, b) => a.startWord - b.startWord);

  const outWords: W[] = [];
  const matches: HotwordMatch[] = [];
  let cursor = 0;
  for (const h of chosen) {
    while (cursor < h.startWord) {
      outWords.push(words[cursor++]);
    }
    const first = words[h.startWord];
    const last = words[h.endWord];
    let avgConf = 0;
    for (let k = h.startWord; k <= h.endWord; k++) avgConf += words[k].confidence;
    avgConf /= h.endWord - h.startWord + 1;
    outWords.push({
      ...first,
      word: h.canonical,
      startMs: first.startMs,
      endMs: last.endMs,
      confidence: Math.round(avgConf * 10000) / 10000,
    });
    matches.push({
      term: h.canonical,
      matchedText: h.matchedText,
      matchedIpa: h.matchedIpa,
      termIpa: h.termIpa,
      startWord: h.startWord,
      endWord: h.endWord,
      startMs: first.startMs,
      endMs: last.endMs,
      similarity: h.similarity,
      acousticDelta: h.acousticDelta,
    });
    cursor = h.endWord + 1;
  }
  while (cursor < words.length) {
    outWords.push(words[cursor++]);
  }

  return {
    text: outWords.map((w) => w.word).join(" "),
    words: outWords,
    matches,
  };
};
