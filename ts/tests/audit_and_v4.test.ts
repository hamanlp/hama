import { describe, expect, test } from "bun:test";
import fs from "node:fs";
import path from "node:path";

import { ASRV4Model, readWavBytes } from "../src/index.js";
import { resampleSinc, toFloat32Mono } from "../src/audio.js";
import { joinJamoTokens } from "../src/jamo.js";
import { renderText } from "../src/p2g-text.js";

function makeStreamingFloat32Wav(samples: Float32Array, sampleRate = 16000): Uint8Array {
  const dataBytes = samples.length * 4;
  const buf = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buf);
  const u8 = new Uint8Array(buf);
  u8.set([0x52, 0x49, 0x46, 0x46], 0); // RIFF
  view.setUint32(4, 0xffffffff, true); // streaming unknown size
  u8.set([0x57, 0x41, 0x56, 0x45], 8); // WAVE
  u8.set([0x66, 0x6d, 0x74, 0x20], 12); // fmt 
  view.setUint32(16, 16, true);
  view.setUint16(20, 3, true); // IEEE float
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 4, true);
  view.setUint16(32, 4, true);
  view.setUint16(34, 32, true);
  u8.set([0x64, 0x61, 0x74, 0x61], 36); // data
  view.setUint32(40, 0xffffffff, true); // streaming dataSize=0xFFFFFFFF!
  for (let i = 0; i < samples.length; i++) view.setFloat32(44 + i * 4, samples[i], true);
  return u8;
}

describe("Audit regression & Tiny-ASR v4 WASM suite", () => {
  test("48kHz length % 3 === 0 (N=48003) never produces NaN and suppresses >8kHz aliasing", () => {
    const wav48 = new Float32Array(48003);
    for (let i = 0; i < wav48.length; i++) {
      // 12 kHz ultrasonic tone above 16 kHz Nyquist (8 kHz)
      wav48[i] = Math.sin((2 * Math.PI * 12000 * i) / 48000);
    }
    const down = resampleSinc(wav48, 48000, 16000);
    expect(down.length).toBe(16002);
    let rms = 0;
    for (let i = 0; i < down.length; i++) {
      expect(Number.isFinite(down[i])).toBe(true);
      rms += down[i] * down[i];
    }
    rms = Math.sqrt(rms / down.length);
    expect(rms).toBeLessThan(0.05);
  });

  test("NaN/Inf sanitization, consecutive Hangul vowels, and multi-char tokens", () => {
    const clean = toFloat32Mono(new Float32Array([0.25, Number.NaN, Infinity, -Infinity]));
    expect(Array.from(clean)).toEqual([0.25, 0, 1, -1]);
    expect(joinJamoTokens(["\u1161", "\u1175"])).toBe("아이");
    expect(joinJamoTokens(["<unk>", "aɪ"])).toBe("<unk>aɪ");
    expect(renderText(["aɪ", "t͡ʃ", "k"])).toBe("aɪt͡ʃk");
  });

  test("readWavBytes handles IEEE Float32 and 0xFFFFFFFF streaming dataSize safely", () => {
    const src = new Float32Array([0.1, -0.2, 0.5, -0.75]);
    const wav = makeStreamingFloat32Wav(src, 24000);
    const { waveform, sampleRate } = readWavBytes(wav);
    expect(sampleRate).toBe(24000);
    expect(waveform.length).toBe(4);
    expect(Math.abs(waveform[2] - 0.5)).toBeLessThan(1e-6);
  });

  test("ASRV4Model WASM handles N=0 empty audio, 48kHz N=48003, and >25s chunking cleanly", async () => {
    const wasmBytes = new Uint8Array(fs.readFileSync(path.join(import.meta.dir, "../src/assets/hama.wasm")));
    const fixtureBytes = new Uint8Array(
      fs.readFileSync(path.join(import.meta.dir, "../../zig/src/models/fixtures/asr_v4_model_i8.hama")),
    );
    const textVocab = Array.from({ length: 1024 }, (_, i) => `▁w${i}`).concat(["<blank>"]);
    const phVocab = Array.from({ length: 43 }, (_, i) => `p${i}`).concat(["<wb>", "<blank>"]);

    const model = await ASRV4Model.fromBytes(wasmBytes, fixtureBytes, {
      textTokens: textVocab,
      phonemeTokens: phVocab,
      chunkLengthSec: 6,
      overlapSec: 1,
    });
    try {
      const empty = model.transcribeWaveform(new Float32Array(0), 16000);
      expect(empty.text).toBe("");
      expect(empty.durationMs).toBe(0);

      const w48 = new Float32Array(48003);
      w48[5] = Number.NaN;
      const r48 = model.transcribeWaveform(w48, 48000);
      expect(r48.durationMs).toBeGreaterThan(999);

      const longWav = new Float32Array(16000 * 14);
      for (let i = 0; i < longWav.length; i++) longWav[i] = 0.1 * Math.sin(i * 0.03);
      const rLong = model.transcribeWaveform(longWav, 16000);
      expect(Math.abs(rLong.durationMs - 14000)).toBeLessThan(1);
    } finally {
      model.dispose();
    }
  });
});
