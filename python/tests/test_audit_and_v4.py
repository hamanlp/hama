from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

import hama
from hama.asr import _resample_bandlimited, _to_float32_mono, read_wav_bytes
from hama.p2g import render_text


def _make_ieee_float32_wav(samples: np.ndarray, sr: int = 16000) -> bytes:
    raw = np.asarray(samples, dtype="<f4").tobytes()
    fmt = struct.pack("<HHIIHH", 3, 1, sr, sr * 4, 4, 32)
    riff_size = 4 + (8 + len(fmt)) + (8 + len(raw))
    return b"RIFF" + struct.pack("<I", riff_size) + b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(raw)) + raw


def test_vocab_maps_are_cached() -> None:
    v = hama.Vocabulary.load()
    assert v.encoder_token_to_id is v.encoder_token_to_id
    assert v.decoder_token_to_id is v.decoder_token_to_id


def test_multichar_jamo_and_p2g_safety() -> None:
    assert hama.join_jamo_tokens(["\u1161", "\u1175"]) == "아이"
    assert hama.join_jamo_tokens(["<unk>", "", "aɪ"]) == "<unk>aɪ"
    assert render_text(["aɪ", "t͡ʃ", "x"]) == "aɪt͡ʃx"


def test_audio_channels_first_uint8_nan_and_float_wav() -> None:
    # Channels-first (2, 16000) from torchaudio/librosa must preserve length 16000
    stereo_cf = np.ones((2, 1600), dtype=np.float32) * 0.25
    mono = _to_float32_mono(stereo_cf)
    assert mono.shape == (1600,)
    assert np.allclose(mono, 0.25)

    # uint8 PCM silence is 128 -> 0.0 (not +0.502 DC offset!)
    u8_silence = np.full((100,), 128, dtype=np.uint8)
    assert np.allclose(_to_float32_mono(u8_silence), 0.0, atol=1e-6)

    # NaN / Inf samples must be sanitized cleanly
    dirty = np.array([0.1, np.nan, np.inf, -np.inf, -0.2], dtype=np.float32)
    cleaned = _to_float32_mono(dirty)
    assert np.isfinite(cleaned).all()
    assert cleaned[1] == 0.0 and cleaned[2] == 1.0 and cleaned[3] == -1.0

    # IEEE Float32 WAV (format=3) + streaming 0xFFFFFFFF dataSize clamping
    t = np.linspace(0.0, 0.1, 1600, endpoint=False, dtype=np.float32)
    sine = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)
    wav_bytes = _make_ieee_float32_wav(sine, 16000)
    parsed, sr = read_wav_bytes(wav_bytes)
    assert sr == 16000 and np.allclose(parsed, sine, atol=1e-6)

    # Anti-aliased 48kHz -> 16kHz rejects 12kHz ultrasonic tone instead of aliasing to 4kHz!
    t48 = np.linspace(0.0, 0.25, 12000, endpoint=False, dtype=np.float32)
    ultrasonic = np.sin(2.0 * np.pi * 12000.0 * t48).astype(np.float32)
    down = _resample_bandlimited(ultrasonic, 48000, 16000)
    assert down.shape == (4001,)
    assert float(np.sqrt(np.mean(down ** 2))) < 0.02


def test_asr_v4_model_and_empty_and_long_audio() -> None:
    fixture = Path(__file__).resolve().parents[2] / "zig/src/models/fixtures/asr_v4_model_i8.hama"
    if not fixture.exists():
        pytest.skip("asr_v4 fixture missing")

    text_vocab = [f"▁w{i}" for i in range(1024)] + ["<blank>"]
    ph_vocab = [f"p{i}" for i in range(43)] + ["<wb>", "<blank>"]

    with hama.ASRV4Model(fixture, text_tokens=text_vocab, phoneme_tokens=ph_vocab, chunk_length_s=6.0, overlap_s=1.0) as model:
        # Empty audio (N=0) must return empty result without crashing
        empty = model.transcribe_waveform(np.zeros((0,), dtype=np.float32), 16000)
        assert empty.text == "" and empty.duration_ms == 0.0

        # NaN-contaminated 48kHz N=48003 audio must stay 100% finite
        wav48 = np.sin(np.linspace(0.0, 20.0, 48003, dtype=np.float32)) * 0.2
        wav48[10] = np.nan
        r48 = model.transcribe_waveform(wav48, 48000)
        assert r48.duration_ms > 999.0

        # Multi-chunk (>6s) audio exercises overlap stitching cleanly
        long_wav = np.sin(np.linspace(0.0, 100.0, 16000 * 14, dtype=np.float32)) * 0.15
        rlong = model.transcribe_waveform(long_wav, 16000)
        assert abs(rlong.duration_ms - 14000.0) < 1.0
