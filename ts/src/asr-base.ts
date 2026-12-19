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
import { loadWasm, resolveModelBytes } from "./engine.node.js";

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

export interface ASRV4SubpathNodeOptions extends ASRV4InitOptions {
  modelPath?: string;
  wordLmPath?: string | null;
}

let enginePromise: Promise<HamaEngine> | null = null;
const getEngine = (): Promise<HamaEngine> => {
  if (enginePromise == null) {
    enginePromise = loadWasm().then((w) => HamaEngine.fromBytes(w));
  }
  return enginePromise;
};

/** Create the default `<10 MB` INT4 English speech-to-text model (Node / Bun). */
export const createASRV4 = async (options: ASRV4SubpathNodeOptions = {}): Promise<ASRV4Model> => {
  const { modelPath, wordLmPath, wordLm, ...rest } = options;
  const engine = await getEngine();
  const modelBytes = resolveModelBytes(modelPath, "asr_v4_int4.hama");
  let resolvedLm = wordLm;
  if (resolvedLm === undefined && wordLmPath !== null) {
    try {
      resolvedLm = resolveModelBytes(wordLmPath, "en_word_50k_ipa_2gram.hwm");
    } catch {
      resolvedLm = undefined;
    }
  }
  return new ASRV4Model(engine, modelBytes, { ...rest, wordLm: resolvedLm });
};
