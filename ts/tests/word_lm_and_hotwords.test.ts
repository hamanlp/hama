import fs from "node:fs";
import path from "node:path";
import { describe, expect, test } from "bun:test";
import {
  ASRNodeModel,
  ASRV4Model,
  CompactWordBigramLM,
  createASRV4,
  P2GNodeModel,
} from "../src/index.js";
import { createASRV4 as createASRV4Tiny } from "../src/asr-tiny.js";
import { createASRV4 as createASRV4Base } from "../src/asr-base.js";
import {
  CLEAN_EN_IPA_PHONES,
  ctcForwardLogProb,
  DEFAULT_PHONE_TO_ID,
  snapHotwordsWithIpa,
} from "../src/word_lm.js";

const ASSETS_DIR = path.resolve(import.meta.dir, "../src/assets");

describe("HWM2 Word-2g + Dual-Head Clean-IPA Rescoring & Hotwords", () => {
  test("loads bundled en_word_50k_ipa_2gram.hwm and scores words", () => {
    const raw = fs.readFileSync(path.join(ASSETS_DIR, "en_word_50k_ipa_2gram.hwm"));
    const lm = CompactWordBigramLM.fromBytes(raw);
    expect(lm.words.length).toBe(50_000);
    const r = lm.scoreWord(CompactWordBigramLM.BOS_ID, "the");
    expect(r.isInVocab).toBe(true);
    expect(r.logp).toBeLessThan(0);
    const ipaIds = lm.textToIpaIds("carrots and bruised potatoes");
    expect(ipaIds.length).toBeGreaterThan(10);
    expect(ipaIds).toContain(43);
  });

  test("ctcForwardLogProb prefers matching sequence", () => {
    const probs = [
      0.7, 0.1, 0.2,
      0.1, 0.8, 0.1,
      0.1, 0.2, 0.7,
      0.05, 0.05, 0.9,
    ];
    const lp = new Float32Array(probs.map((p) => Math.log(p)));
    const good = ctcForwardLogProb(lp, 4, 3, [0, 1], 2);
    const bad = ctcForwardLogProb(lp, 4, 3, [1, 0], 2);
    expect(good).toBeGreaterThan(bad + 2.0);
  });

  test("snaps OOV tech terms via 40ms IPA with zero false positives on normal speech", () => {
    const raw = fs.readFileSync(path.join(ASSETS_DIR, "en_word_50k_ipa_2gram.hwm"));
    const lm = CompactWordBigramLM.fromBytes(raw);
    const hotwords = ["WebAssembly", "INT8", "SIMD", "ONNX Runtime", "IPA", "4.7 MB", "40 ms", "192 KB"];
    const idToPhone = [...CLEAN_EN_IPA_PHONES, "<wb>", "<blank>"];

    const specs: Array<[string, string[]]> = [
      ["a", ["ə"]],
      ["single", ["s", "ɪ", "ŋ", "g", "ə", "l"]],
      ["four", ["f", "ɔ", "ɹ"]],
      ["point", ["p", "ɔɪ", "n", "t"]],
      ["seven", ["s", "ɛ", "v", "ə", "n"]],
      ["megabyte", ["m", "ɛ", "g", "ə", "b", "aɪ", "t"]],
      ["in", ["ɪ", "n"]],
      ["tate", ["t", "eɪ", "t"]],
      ["encoder", ["ɛ", "n", "k", "oʊ", "d", "ɝ"]],
      ["with", ["w", "ɪ", "θ"]],
      ["forty", ["f", "ɔ", "ɹ", "t", "i"]],
      ["millisecond", ["m", "ɪ", "l", "ə", "s", "ɛ", "k", "ə", "n", "d"]],
      ["eye", ["aɪ"]],
      ["pea", ["p", "i"]],
      ["ay", ["eɪ"]],
      ["on", ["ɑ", "n"]],
      ["sim", ["s", "ɪ", "m"]],
      ["dee", ["d", "i"]],
      ["web", ["w", "ɛ", "b"]],
      ["a", ["ə"]],
      ["sembly", ["s", "ɛ", "m", "b", "l", "i"]],
      ["no", ["n", "oʊ"]],
      ["on", ["ɑ", "n"]],
      ["ex", ["ɪ", "k", "s"]],
      ["run", ["ɹ", "ʌ", "n"]],
      ["time", ["t", "aɪ", "m"]],
    ];

    const words = [];
    const phSpans = [];
    let t = 0;
    for (const [w, phs] of specs) {
      const sW = t;
      for (const p of phs) {
        phSpans.push({ phoneme: p, startMs: t, endMs: t + 40, confidence: 0.95 });
        t += 40;
      }
      words.push({ word: w, startMs: sW, endMs: t, confidence: 0.9 });
      t += 40;
    }

    const snapped = snapHotwordsWithIpa(
      words,
      phSpans,
      null,
      0,
      45,
      40,
      44,
      DEFAULT_PHONE_TO_ID,
      idToPhone,
      hotwords,
      lm,
    );
    expect(snapped.text).toBe("a single 4.7 MB INT8 encoder with 40 ms IPA on SIMD WebAssembly no ONNX Runtime");
    expect(snapped.matches.map((m) => m.term)).toEqual([
      "4.7 MB",
      "INT8",
      "40 ms",
      "IPA",
      "SIMD",
      "WebAssembly",
      "ONNX Runtime",
    ]);

    // False-positive safety check
    const plainWords = "a single red car drove down the quiet road today".split(" ").map((w, i) => ({
      word: w,
      startMs: i * 300,
      endMs: i * 300 + 260,
      confidence: 0.95,
    }));
    const plainPh = [];
    for (const ws of plainWords) {
      const pids = lm.wordToIpaIds(ws.word);
      const dt = 260 / Math.max(1, pids.length);
      pids.forEach((pid, k) => {
        plainPh.push({ phoneme: idToPhone[pid], startMs: ws.startMs + k * dt, endMs: ws.startMs + (k + 1) * dt, confidence: 0.95 });
      });
    }
    const plain = snapHotwordsWithIpa(
      plainWords,
      plainPh,
      null,
      0,
      45,
      40,
      44,
      DEFAULT_PHONE_TO_ID,
      idToPhone,
      hotwords,
      lm,
    );
    expect(plain.matches).toEqual([]);
    expect(plain.text).toBe("a single red car drove down the quiet road today");
  });

  test("createASRV4 loads bundled E022 INT4 (4x stride) + 50k HWM2 out of the box", async () => {
    const model = await createASRV4();
    try {
      expect(model).toBeInstanceOf(ASRV4Model);
      expect(model.subsampleFactor).toBe(4);
      const res = model.transcribeWaveform(new Float32Array(16000), 16000, { hotwords: ["WebAssembly", "SIMD"] });
      expect(res.durationMs).toBe(1000);
      expect(res.hotwordMatches).toEqual([]);
    } finally {
      model.dispose();
    }
  });

  test("tiny and base subpaths and size option load lazily and independently", async () => {
    const tiny = await createASRV4Tiny();
    const tinyByOpt = await createASRV4({ size: "tiny" });
    const base = await createASRV4Base();
    try {
      expect(tiny.subsampleFactor).toBe(4);
      expect(tinyByOpt.subsampleFactor).toBe(4);
      expect(base.subsampleFactor).toBe(4);
      expect(tiny.transcribeWaveform(new Float32Array(8000), 16000).durationMs).toBe(500);
      expect(tinyByOpt.transcribeWaveform(new Float32Array(8000), 16000).durationMs).toBe(500);
      expect(base.transcribeWaveform(new Float32Array(8000), 16000).durationMs).toBe(500);
    } finally {
      tiny.dispose();
      tinyByOpt.dispose();
      base.dispose();
    }

    // Verify browser subpath bundles never cross-reference the other model weight file
    const tinyBrowserSrc = fs.readFileSync(path.resolve(import.meta.dir, "../src/asr-tiny.browser.ts"), "utf-8");
    const baseBrowserSrc = fs.readFileSync(path.resolve(import.meta.dir, "../src/asr-base.browser.ts"), "utf-8");
    expect(tinyBrowserSrc).toContain("asr_v4_tiny_int4.hama");
    expect(tinyBrowserSrc).not.toContain("asr_v4_int4.hama");
    expect(baseBrowserSrc).toContain("asr_v4_int4.hama");
    expect(baseBrowserSrc).not.toContain("asr_v4_tiny_int4.hama");

    // Legacy bundled weights removed in v1.10.0
    await expect(ASRNodeModel.create()).rejects.toThrow("not included");
    await expect(P2GNodeModel.create()).rejects.toThrow("not included");
  });
});
