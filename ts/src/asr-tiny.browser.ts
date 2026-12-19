import {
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
import { HamaEngine } from "./engine.js";

export { readWavBytes } from "./audio.js";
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
};

export interface ASRV4BrowserOptions extends ASRV4InitOptions {
  modelUrl?: string;
  wordLmUrl?: string | null;
  wasmUrl?: string;
}

const fetchBytes = async (url: string | URL, label: string): Promise<Uint8Array> => {
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Failed to fetch ${label} (${res.status} ${res.statusText}): ${String(url)}`);
  }
  return new Uint8Array(await res.arrayBuffer());
};

/**
 * Create a `<5 MB` INT4 English speech-to-text model in the browser or a Web Worker.
 * Uses static asset URLs so bundlers emit only `asr_v4_tiny_int4.hama` (never the `<10 MB` model).
 */
export const createASRV4 = async (options: ASRV4BrowserOptions = {}): Promise<ASRV4Model> => {
  const { modelUrl, wordLmUrl, wasmUrl, wordLm, ...rest } = options;
  const resolvedWasmUrl = wasmUrl ?? new URL("./assets/hama.wasm", import.meta.url);
  const resolvedModelUrl = modelUrl ?? new URL("./assets/asr_v4_tiny_int4.hama", import.meta.url);
  const shouldFetchLm = wordLm === undefined && wordLmUrl !== null;
  const resolvedLmUrl = shouldFetchLm
    ? (wordLmUrl ?? new URL("./assets/en_word_50k_ipa_2gram.hwm", import.meta.url))
    : null;

  const [wasmBytes, modelBytes, lmBytes] = await Promise.all([
    fetchBytes(resolvedWasmUrl, "hama.wasm"),
    fetchBytes(resolvedModelUrl, "asr_v4_tiny_int4.hama"),
    resolvedLmUrl ? fetchBytes(resolvedLmUrl, "en_word_50k_ipa_2gram.hwm") : Promise.resolve(undefined),
  ]);

  const engine = await HamaEngine.fromBytes(wasmBytes);
  return new ASRV4Model(engine, modelBytes, {
    ...rest,
    wordLm: wordLm !== undefined ? wordLm : lmBytes,
  });
};
