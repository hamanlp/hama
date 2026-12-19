import { describe, expect, it } from "bun:test";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

import { ASRNodeModel, decodeCtcTokens } from "../src/asr";
import { ASR_VOCAB } from "../src/engine";

const LEGACY_ASR_MODEL = path.resolve(import.meta.dir, "../../zig/models/asr_waveform.hama");

describe("decodeCtcTokens", () => {
  it("collapses repeats, removes blank, and splits word boundaries", () => {
    const decoderTokens = ["a", "b", "<wb>", "<blank>"];
    const result = decodeCtcTokens(
      [0, 0, 3, 3, 1, 1, 2, 2, 0],
      decoderTokens,
      { blankId: 3, wordBoundaryToken: "<wb>" },
    );
    expect(result.tokenIds).toEqual([0, 1, 2, 0]);
    expect(result.phonemes).toEqual(["a", "b", "a"]);
    expect(result.words).toEqual([["a", "b"], ["a"]]);
  });
});

describe("ASRNodeModel (wasm backend)", () => {
  it("is waveform-only", async () => {
    const model = await ASRNodeModel.create({ modelPath: LEGACY_ASR_MODEL });
    expect(model.inputFormat).toBe("waveform");
    expect("transcribeFeatures" in model).toBe(false);
  });

  it("runs waveform inference (with resampling)", async () => {
    const model = await ASRNodeModel.create({ modelPath: LEGACY_ASR_MODEL, sampleRate: 16000 });
    const sampleRate = 8000;
    const n = sampleRate;
    const waveform = new Float32Array(n);
    for (let i = 0; i < n; i++) waveform[i] = 0.1 * Math.sin((2 * Math.PI * 220 * i) / sampleRate);

    const result = await model.transcribeWaveform(waveform, sampleRate);
    expect(result.numFrames).toBeGreaterThan(0);
    expect(result.frameTokenIds.length).toBe(result.numFrames);
    expect(result.tokenIds.length).toBeLessThanOrEqual(result.numFrames);
    expect(result.phonemeText).toBe(result.phonemes.join(" "));
  });

  it("runs wav file inference", async () => {
    const model = await ASRNodeModel.create({ modelPath: LEGACY_ASR_MODEL });
    const sampleRate = 16000;
    const n = Math.floor(sampleRate * 0.4);
    const pcm16 = new Int16Array(n);
    for (let i = 0; i < n; i++) {
      const v = 0.1 * Math.sin((2 * Math.PI * 440 * i) / sampleRate);
      pcm16[i] = Math.max(-32768, Math.min(32767, Math.round(v * 32767)));
    }
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "hama-asr-test-"));
    const wavPath = path.join(tmpDir, "tone.wav");
    fs.writeFileSync(wavPath, encodePcm16MonoWav(pcm16, sampleRate));
    try {
      const result = await model.transcribeWavFile(wavPath);
      expect(result.numFrames).toBeGreaterThan(0);
      expect(result.frameTokenIds.length).toBe(result.numFrames);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it("applies temperature before decode scoring (private argmaxFrames)", async () => {
    const model = await ASRNodeModel.create({
      modelPath: LEGACY_ASR_MODEL,
      temperature: 0.5,
      blankBias: 0.25,
      unkBias: 0.0,
    });
    const blankId = (model as any).blankId as number;
    const T = 4;
    const logits = new Float32Array(T * ASR_VOCAB).fill(-10.0);
    for (let t = 0; t < T; t++) {
      logits[t * ASR_VOCAB + 0] = 0.2; // token 0
      logits[t * ASR_VOCAB + blankId] = 0.0; // blank
    }
    // With temperature 0.5: token0 -> 0.4 ; blank -> 0/0.5 + 0.25 = 0.25 -> token 0 wins.
    const result = (model as any).argmaxFrames(logits, T) as number[];
    expect(result.every((v) => v === 0)).toBe(true);
  });
});

const encodePcm16MonoWav = (samples: Int16Array, sampleRate: number): Buffer => {
  const bytesPerSample = 2;
  const dataSize = samples.length * bytesPerSample;
  const buf = Buffer.alloc(44 + dataSize);
  buf.write("RIFF", 0, 4, "ascii");
  buf.writeUInt32LE(36 + dataSize, 4);
  buf.write("WAVE", 8, 4, "ascii");
  buf.write("fmt ", 12, 4, "ascii");
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(1, 22);
  buf.writeUInt32LE(sampleRate, 24);
  buf.writeUInt32LE(sampleRate * bytesPerSample, 28);
  buf.writeUInt16LE(bytesPerSample, 32);
  buf.writeUInt16LE(16, 34);
  buf.write("data", 36, 4, "ascii");
  buf.writeUInt32LE(dataSize, 40);
  for (let i = 0; i < samples.length; i++) buf.writeInt16LE(samples[i], 44 + i * 2);
  return buf;
};
