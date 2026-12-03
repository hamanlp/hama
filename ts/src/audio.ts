// Universal, zero-dependency audio decoding & anti-aliased resampling helpers
// shared across Node, Bun, Browser, and Cloudflare Workers.

export const clampUnit = (arr: Float32Array): Float32Array => {
  const out = new Float32Array(arr.length);
  for (let i = 0; i < arr.length; i++) {
    const v = arr[i];
    if (!Number.isFinite(v)) {
      out[i] = v === Infinity ? 1 : v === -Infinity ? -1 : 0;
    } else {
      out[i] = v < -1 ? -1 : v > 1 ? 1 : v;
    }
  }
  return out;
};

export const toFloat32Mono = (
  waveform: readonly number[] | Float32Array | Float64Array | Int16Array,
): Float32Array => {
  if (waveform instanceof Float32Array) {
    return clampUnit(waveform);
  }
  if (waveform instanceof Float64Array) {
    const out = new Float32Array(waveform.length);
    for (let i = 0; i < waveform.length; i++) out[i] = waveform[i];
    return clampUnit(out);
  }
  if (waveform instanceof Int16Array) {
    const out = new Float32Array(waveform.length);
    for (let i = 0; i < waveform.length; i++) out[i] = waveform[i] / 32768;
    return clampUnit(out);
  }
  if (!Array.isArray(waveform)) {
    throw new Error("waveform must be Float32Array, Float64Array, Int16Array, or number[]");
  }
  const out = new Float32Array(waveform.length);
  for (let i = 0; i < waveform.length; i++) {
    out[i] = Number(waveform[i]);
  }
  return clampUnit(out);
};

/**
 * Anti-aliased windowed-sinc (Blackman window) resampler.
 * Eliminates both the `waveform.length % 3 === 0` OOB NaN bug and >8kHz sibilant aliasing
 * when downsampling 48kHz / 44.1kHz WebAudio microphone recordings to 16kHz.
 */
export const resampleSinc = (waveform: Float32Array, srcRate: number, dstRate: number): Float32Array => {
  if (!Number.isFinite(srcRate) || !Number.isFinite(dstRate) || srcRate <= 0 || dstRate <= 0) {
    throw new Error(`Invalid sample rates: ${srcRate} -> ${dstRate}`);
  }
  const clean = clampUnit(waveform);
  if (srcRate === dstRate || clean.length === 0) return clean;
  const nIn = clean.length;
  if (nIn === 1) {
    const single = new Float32Array(Math.max(1, Math.round(dstRate / srcRate)));
    single.fill(clean[0]);
    return single;
  }
  const dstLen = Math.max(1, Math.round(((nIn - 1) * dstRate) / srcRate) + 1);

  const ratio = dstRate / srcRate;
  const cutoff = Math.min(1.0, ratio) * 0.94; // anti-aliasing low-pass cutoff below Nyquist
  const halfTaps = ratio < 1.0 ? Math.min(24, Math.ceil(10 / ratio)) : 10;
  const out = new Float32Array(dstLen);
  const lastIdx = nIn - 1;

  for (let i = 0; i < dstLen; i++) {
    const center = Math.min(lastIdx, (i * srcRate) / dstRate);
    const kStart = Math.max(0, Math.floor(center) - halfTaps + 1);
    const kEnd = Math.min(lastIdx, Math.floor(center) + halfTaps);
    let sum = 0;
    let wSum = 0;
    for (let k = kStart; k <= kEnd; k++) {
      const x = k - center;
      const u = x / halfTaps;
      if (Math.abs(u) >= 1) continue;
      // Blackman window (~74 dB stopband attenuation)
      const win = 0.42 + 0.5 * Math.cos(Math.PI * u) + 0.08 * Math.cos(2 * Math.PI * u);
      const sx = x * cutoff;
      const sinc = Math.abs(sx) < 1e-7 ? 1.0 : Math.sin(Math.PI * sx) / (Math.PI * sx);
      const w = win * sinc * cutoff;
      sum += clean[k] * w;
      wSum += w;
    }
    const v = wSum > 1e-8 ? sum / wSum : clean[Math.min(lastIdx, Math.round(center))];
    out[i] = v < -1 ? -1 : v > 1 ? 1 : v;
  }
  return out;
};

/** Universal RIFF/WAVE decoder (PCM 8/16/24/32, IEEE float 32/64, WAVE_FORMAT_EXTENSIBLE). */
export const readWavBytes = (bytes: Uint8Array): { waveform: Float32Array; sampleRate: number } => {
  if (bytes.byteLength < 44) {
    throw new Error("Invalid WAV: buffer shorter than 44 bytes");
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = (off: number) =>
    String.fromCharCode(bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]);
  if (magic(0) !== "RIFF" || magic(8) !== "WAVE") {
    throw new Error("Invalid WAV header: expected RIFF/WAVE");
  }

  let offset = 12;
  let format = 0;
  let channels = 0;
  let sampleRate = 0;
  let bitsPerSample = 0;
  let dataOffset = -1;
  let dataSize = 0;

  while (offset + 8 <= bytes.byteLength) {
    const id = magic(offset);
    const chunkSize = view.getUint32(offset + 4, true);
    const chunkData = offset + 8;
    if (id === "fmt " && chunkSize >= 16 && chunkData + 16 <= bytes.byteLength) {
      format = view.getUint16(chunkData, true);
      channels = view.getUint16(chunkData + 2, true);
      sampleRate = view.getUint32(chunkData + 4, true);
      bitsPerSample = view.getUint16(chunkData + 14, true);
      if (format === 0xfffe && chunkSize >= 40 && chunkData + 26 <= bytes.byteLength) {
        format = view.getUint16(chunkData + 24, true);
      }
    } else if (id === "data") {
      dataOffset = chunkData;
      dataSize = Math.min(chunkSize, bytes.byteLength - chunkData);
      break;
    }
    offset = chunkData + chunkSize + (chunkSize & 1);
  }

  if (dataOffset < 0 || channels <= 0 || sampleRate <= 0) {
    throw new Error("Invalid WAV: missing fmt or data chunk");
  }
  if (dataSize <= 0) {
    return { waveform: new Float32Array(0), sampleRate };
  }

  const bytesPerSample = bitsPerSample >> 3;
  if (bytesPerSample <= 0) {
    throw new Error(`Unsupported WAV bitsPerSample=${bitsPerSample}`);
  }
  const frames = Math.floor(dataSize / (channels * bytesPerSample));
  const mono = new Float32Array(frames);

  for (let f = 0; f < frames; f++) {
    let acc = 0;
    for (let ch = 0; ch < channels; ch++) {
      const p = dataOffset + (f * channels + ch) * bytesPerSample;
      let s = 0;
      if (format === 1) {
        if (bitsPerSample === 8) s = (bytes[p] - 128) / 128;
        else if (bitsPerSample === 16) s = view.getInt16(p, true) / 32768;
        else if (bitsPerSample === 24) {
          let v = bytes[p] | (bytes[p + 1] << 8) | (bytes[p + 2] << 16);
          if (v & 0x800000) v -= 0x1000000;
          s = v / 8388608;
        } else if (bitsPerSample === 32) s = view.getInt32(p, true) / 2147483648;
        else throw new Error(`Unsupported PCM WAV bits_per_sample=${bitsPerSample}`);
      } else if (format === 3) {
        if (bitsPerSample === 32) s = view.getFloat32(p, true);
        else if (bitsPerSample === 64) s = view.getFloat64(p, true);
        else throw new Error(`Unsupported IEEE Float WAV bits_per_sample=${bitsPerSample}`);
      } else {
        throw new Error(`Unsupported WAV format=${format} bits_per_sample=${bitsPerSample}`);
      }
      acc += Number.isFinite(s) ? s : 0;
    }
    const avg = acc / channels;
    mono[f] = avg < -1 ? -1 : avg > 1 ? 1 : avg;
  }

  return { waveform: mono, sampleRate };
};
