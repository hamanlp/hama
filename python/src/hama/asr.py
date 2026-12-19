from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from pathlib import Path
import struct
from typing import Iterable, List, Sequence

import numpy as np

from . import _engine
from .vocab import Vocabulary


@dataclass(frozen=True)
class ASRDecodeConfig:
    blank_token: str = "<blank>"
    word_boundary_token: str = "<wb>"
    unk_token: str = "<unk>"
    temperature: float = 0.95
    blank_bias: float = -0.1
    unk_bias: float = 0.0
    collapse_repeats: bool = True


@dataclass
class ASRResult:
    phonemes: List[str]
    phoneme_text: str
    word_phoneme_text: str
    token_ids: List[int]
    frame_token_ids: List[int]
    num_frames: int


def _resolve_name(available: Sequence[str], primary: str, *fallbacks: str) -> str:
    if primary in available:
        return primary
    for name in fallbacks:
        if name in available:
            return name
    prefix_matches = [name for name in available if name.startswith(f"{primary}.") or name.startswith(primary)]
    if len(prefix_matches) == 1:
        return prefix_matches[0]
    if prefix_matches:
        numeric_suffix = [name for name in prefix_matches if name.startswith(f"{primary}.")]
        if len(numeric_suffix) == 1:
            return numeric_suffix[0]
        return prefix_matches[0]
    raise KeyError(f"Could not resolve ONNX tensor name for '{primary}'. Available: {list(available)}")


def _read_asr_hama_bytes(path_like) -> bytes:
    """Resolve ASR `.hama` weight bytes from an explicit path (a `.hama`, or a
    sibling of a `.onnx` path) or fall back to the packaged asset."""
    if path_like is not None:
        p = Path(str(path_like))
        if p.suffix != ".hama":
            p = p.with_suffix(".hama")
        return p.read_bytes()
    try:
        return resources.files("hama.assets").joinpath("asr_waveform.hama").read_bytes()
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            "Legacy `asr_waveform.hama` is no longer bundled as of hama v1.10.0. "
            "Pass an explicit `model_path='/path/to/asr_waveform.hama'`, or use `hama.transcribe()` / `ASRV4Model`."
        ) from exc


def _to_float32_mono(waveform: np.ndarray) -> np.ndarray:
    if hasattr(waveform, "detach") and hasattr(waveform, "cpu"):
        waveform = waveform.detach().cpu().numpy()
    arr = np.asarray(waveform)
    if arr.ndim == 2:
        # Handle both channels-first (C, N) from torchaudio/librosa and channels-last (N, C)
        if arr.shape[0] <= 8 < arr.shape[1]:
            arr = arr.mean(axis=0)
        else:
            arr = arr.mean(axis=1)
    if arr.ndim != 1:
        raise ValueError("waveform must be rank-1 (mono) or rank-2 (channels/time)")

    if arr.dtype == np.uint8:
        arr = (arr.astype(np.float32) - 128.0) / 128.0
    elif np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        denom = max(abs(info.min), info.max)
        arr = arr.astype(np.float32) / float(denom)
    else:
        arr = arr.astype(np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    return np.clip(arr, -1.0, 1.0)


def read_wav_bytes(buf: bytes | memoryview) -> tuple[np.ndarray, int]:
    """Parse RIFF/WAVE bytes (PCM 8/16/24/32, IEEE float 32/64, and WAVE_FORMAT_EXTENSIBLE)."""
    mv = memoryview(buf)
    if len(mv) < 44 or bytes(mv[0:4]) != b"RIFF" or bytes(mv[8:12]) != b"WAVE":
        raise ValueError("Invalid WAV header: expected RIFF/WAVE")

    offset = 12
    fmt_tag = 0
    channels = 0
    sample_rate = 0
    bits_per_sample = 0
    data_offset = -1
    data_size = 0

    while offset + 8 <= len(mv):
        chunk_id = bytes(mv[offset : offset + 4])
        chunk_size = struct.unpack_from("<I", mv, offset + 4)[0]
        chunk_data = offset + 8
        if chunk_id == b"fmt " and chunk_size >= 16 and chunk_data + 16 <= len(mv):
            fmt_tag, channels, sample_rate, _, _, bits_per_sample = struct.unpack_from("<HHIIHH", mv, chunk_data)
            if fmt_tag == 0xFFFE and chunk_size >= 40 and chunk_data + 26 <= len(mv):
                fmt_tag = struct.unpack_from("<H", mv, chunk_data + 24)[0]
        elif chunk_id == b"data":
            data_offset = chunk_data
            data_size = min(chunk_size, len(mv) - chunk_data)
            break
        offset = chunk_data + chunk_size + (chunk_size & 1)

    if data_offset < 0 or channels <= 0 or sample_rate <= 0:
        raise ValueError("Invalid WAV file: missing fmt or data chunk")
    if data_size <= 0:
        return np.zeros((0,), dtype=np.float32), sample_rate

    raw = mv[data_offset : data_offset + data_size]
    if fmt_tag == 1:  # PCM
        if bits_per_sample == 8:
            data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif bits_per_sample == 16:
            n = (len(raw) // 2) * 2
            data = np.frombuffer(raw[:n], dtype="<i2").astype(np.float32) / 32768.0
        elif bits_per_sample == 24:
            n = (len(raw) // 3) * 3
            b3 = np.frombuffer(raw[:n], dtype=np.uint8).reshape(-1, 3)
            signed = b3[:, 0].astype(np.int32) | (b3[:, 1].astype(np.int32) << 8) | (b3[:, 2].astype(np.int32) << 16)
            signed = np.where(signed & (1 << 23), signed - (1 << 24), signed)
            data = signed.astype(np.float32) / float(1 << 23)
        elif bits_per_sample == 32:
            n = (len(raw) // 4) * 4
            data = np.frombuffer(raw[:n], dtype="<i4").astype(np.float32) / float(1 << 31)
        else:
            raise ValueError(f"Unsupported PCM WAV bit depth: {bits_per_sample}")
    elif fmt_tag == 3:  # IEEE Float
        if bits_per_sample == 32:
            n = (len(raw) // 4) * 4
            data = np.frombuffer(raw[:n], dtype="<f4").astype(np.float32)
        elif bits_per_sample == 64:
            n = (len(raw) // 8) * 8
            data = np.frombuffer(raw[:n], dtype="<f8").astype(np.float32)
        else:
            raise ValueError(f"Unsupported IEEE Float WAV bit depth: {bits_per_sample}")
    else:
        raise ValueError(f"Unsupported WAV format tag: {fmt_tag}")

    if channels > 1:
        frames = len(data) // channels
        data = data[: frames * channels].reshape(frames, channels).mean(axis=1)
    data = np.nan_to_num(data, nan=0.0, posinf=1.0, neginf=-1.0)
    return np.clip(data.astype(np.float32, copy=False), -1.0, 1.0), sample_rate


def read_wav_mono(path: str | Path) -> tuple[np.ndarray, int]:
    return read_wav_bytes(Path(path).read_bytes())


def _resample_bandlimited(waveform: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Zero-dependency anti-aliased FFT bandlimited resampler (prevents >8kHz sibilant aliasing)."""
    if src_sr <= 0 or dst_sr <= 0:
        raise ValueError(f"Sample rates must be positive (got {src_sr} -> {dst_sr})")
    if src_sr == dst_sr or waveform.size == 0:
        return waveform.astype(np.float32, copy=False)
    src = np.asarray(waveform, dtype=np.float32)
    n_in = src.shape[0]
    if n_in == 1:
        n_out = max(1, int(round(float(dst_sr) / float(src_sr))))
        return np.full((n_out,), float(src[0]), dtype=np.float32)
    n_out = max(1, int(round((n_in - 1) * float(dst_sr) / float(src_sr))) + 1)
    spec = np.fft.rfft(src)
    out_bins = n_out // 2 + 1
    new_spec = np.zeros((out_bins,), dtype=spec.dtype)
    keep = min(spec.shape[0], out_bins)
    new_spec[:keep] = spec[:keep]
    # Smooth cosine roll-off near Nyquist on downsampling to suppress ringing
    if out_bins < spec.shape[0] and keep > 8:
        taper = max(4, min(32, keep // 20))
        win = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, taper, dtype=np.float32)))
        new_spec[keep - taper : keep] *= win
    out = np.fft.irfft(new_spec, n=n_out) * (float(n_out) / float(n_in))
    return np.clip(out.astype(np.float32), -1.0, 1.0)


def _resample_linear(waveform: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    return _resample_bandlimited(waveform, src_sr, dst_sr)


def _ctc_collapse(
    frame_token_ids: Iterable[int],
    *,
    blank_id: int,
    collapse_repeats: bool,
) -> List[int]:
    out: List[int] = []
    prev = -1
    for token_id in frame_token_ids:
        tok = int(token_id)
        if collapse_repeats and tok == prev:
            continue
        prev = tok
        if tok == blank_id:
            continue
        out.append(tok)
    return out


def decode_ctc_tokens(
    frame_token_ids: Sequence[int],
    decoder_tokens: Sequence[str],
    *,
    blank_id: int,
    word_boundary_token: str,
    collapse_repeats: bool = True,
) -> tuple[List[int], List[str], List[List[str]]]:
    collapsed_ids = _ctc_collapse(
        frame_token_ids,
        blank_id=blank_id,
        collapse_repeats=collapse_repeats,
    )
    tokens = [
        decoder_tokens[token_id] if 0 <= token_id < len(decoder_tokens) else "<unk>"
        for token_id in collapsed_ids
    ]
    words: List[List[str]] = []
    cur: List[str] = []
    for token in tokens:
        if token == word_boundary_token:
            if cur:
                words.append(cur)
                cur = []
            continue
        cur.append(token)
    if cur:
        words.append(cur)
    return collapsed_ids, [t for t in tokens if t != word_boundary_token], words


# The shipped ASR model subsamples by 2 over a 160-sample STFT hop, so each output
# frame (one entry of `frame_token_ids`) spans 160 * 2 = 320 input samples.
ASR_OUTPUT_FRAME_SAMPLES = 320


@dataclass
class PhonemeSpan:
    phoneme: str
    start_ms: float
    end_ms: float
    start_frame: int
    end_frame: int


def ctc_phoneme_spans(
    frame_token_ids: Sequence[int],
    decoder_tokens: Sequence[str],
    *,
    blank_id: int,
    word_boundary_token: str,
    frame_ms: float,
    collapse_repeats: bool = True,
) -> List[PhonemeSpan]:
    """Approximate time alignment for ASR output.

    Returns one `PhonemeSpan` per emitted phoneme (same emissions as
    `decode_ctc_tokens`, `<wb>` excluded), tiling the output-frame timeline:
    a phoneme runs from the frame it is emitted until the next emission (or the
    end). CTC is peaky, so these are coarse acoustic spans, not precise boundaries.
    """
    emissions: List[tuple[int, str]] = []  # (frame_index, token_str)
    prev = -1
    for frame, token_id in enumerate(frame_token_ids):
        tok = int(token_id)
        if collapse_repeats and tok == prev:
            continue
        prev = tok
        if tok == blank_id:
            continue
        emissions.append(
            (frame, decoder_tokens[tok] if 0 <= tok < len(decoder_tokens) else "<unk>")
        )

    n_frames = len(list(frame_token_ids)) if not isinstance(frame_token_ids, (list, tuple)) else len(frame_token_ids)
    spans: List[PhonemeSpan] = []
    for i, (frame, token) in enumerate(emissions):
        if token == word_boundary_token:
            continue
        end_frame = emissions[i + 1][0] if i + 1 < len(emissions) else n_frames
        spans.append(
            PhonemeSpan(
                phoneme=token,
                start_ms=frame * frame_ms,
                end_ms=end_frame * frame_ms,
                start_frame=frame,
                end_frame=end_frame,
            )
        )
    return spans


class ASRModel:
    def __init__(
        self,
        model_path: str | Path | None = None,
        vocab_path: str | Path | None = None,
        decode: ASRDecodeConfig | None = None,
        providers: Sequence[str] | None = None,
        model_sample_rate: int = 16000,
    ):
        _ = providers  # retained for API compatibility; the Zig engine is CPU-only

        self.model_sample_rate = int(model_sample_rate)
        self.vocab = Vocabulary.load(vocab_path)
        self.decoder_tokens = list(self.vocab.decoder) + ["<wb>", "<blank>"]
        self.decode_cfg = decode or ASRDecodeConfig()
        self.blank_id = self.decoder_tokens.index(self.decode_cfg.blank_token)
        self.unk_id = (
            self.decoder_tokens.index(self.decode_cfg.unk_token)
            if self.decode_cfg.unk_token in self.decoder_tokens
            else None
        )

        self.session = _engine.AsrSession(_read_asr_hama_bytes(model_path))
        input_names = [node.name for node in self.session.get_inputs()]
        output_names = [node.name for node in self.session.get_outputs()]
        has_waveform = "waveform" in input_names or any(name.startswith("waveform.") for name in input_names)
        if not has_waveform:
            raise RuntimeError(
                f"Unsupported ASR ONNX inputs {input_names}. "
                "hama ASR requires a waveform-input model with waveform/waveform_lengths."
            )
        self._waveform_input_name = _resolve_name(input_names, "waveform")
        self._waveform_lengths_input_name = _resolve_name(
            input_names, "waveform_lengths", "waveform_length"
        )
        self._log_probs_output_name = _resolve_name(output_names, "log_probs")
        self._out_lengths_output_name = _resolve_name(output_names, "out_lengths")

    def close(self) -> None:
        if getattr(self, "session", None) is not None:
            self.session.close()

    def __enter__(self) -> "ASRModel":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @property
    def input_format(self) -> str:
        return "waveform"

    def __call__(self, waveform: np.ndarray, sample_rate: int) -> ASRResult:
        return self.transcribe_waveform(waveform=waveform, sample_rate=sample_rate)

    def transcribe_file(self, wav_path: str | Path) -> ASRResult:
        waveform, sample_rate = read_wav_mono(wav_path)
        return self.transcribe_waveform(waveform=waveform, sample_rate=sample_rate)

    def transcribe_waveform(self, waveform: np.ndarray, sample_rate: int) -> ASRResult:
        mono = _to_float32_mono(waveform)
        if int(sample_rate) != self.model_sample_rate:
            mono = _resample_linear(mono, int(sample_rate), self.model_sample_rate)
        wav = mono.reshape(1, -1).astype(np.float32, copy=False)
        lengths = np.array([wav.shape[1]], dtype=np.int64)
        feeds = {
            self._waveform_input_name: wav,
            self._waveform_lengths_input_name: lengths,
        }
        log_probs, out_lengths = self.session.run(
            [self._log_probs_output_name, self._out_lengths_output_name],
            feeds,
        )
        out_lengths_arr = np.asarray(out_lengths).reshape(-1)
        return self._decode_single(log_probs[0], int(out_lengths_arr[0]))

    def phoneme_spans(self, result: ASRResult) -> List[PhonemeSpan]:
        """Approximate per-phoneme time spans (ms) from an `ASRResult`."""
        frame_ms = 1000.0 * ASR_OUTPUT_FRAME_SAMPLES / float(self.model_sample_rate)
        return ctc_phoneme_spans(
            result.frame_token_ids,
            self.decoder_tokens,
            blank_id=self.blank_id,
            word_boundary_token=self.decode_cfg.word_boundary_token,
            frame_ms=frame_ms,
            collapse_repeats=self.decode_cfg.collapse_repeats,
        )

    def _decode_single(self, log_probs: np.ndarray, out_length: int) -> ASRResult:
        valid = max(0, min(int(out_length), int(log_probs.shape[0])))
        logits = np.asarray(log_probs[:valid], dtype=np.float32)
        if logits.size == 0:
            return ASRResult(
                phonemes=[],
                phoneme_text="",
                word_phoneme_text="",
                token_ids=[],
                frame_token_ids=[],
                num_frames=0,
            )

        if self.decode_cfg.temperature > 0.0 and abs(self.decode_cfg.temperature - 1.0) > 1e-8:
            logits = logits.copy()
            logits /= float(self.decode_cfg.temperature)
        if abs(self.decode_cfg.blank_bias) > 1e-8:
            if self.decode_cfg.temperature <= 0.0 or abs(self.decode_cfg.temperature - 1.0) <= 1e-8:
                logits = logits.copy()
            logits[:, self.blank_id] += float(self.decode_cfg.blank_bias)
        if self.unk_id is not None and abs(self.decode_cfg.unk_bias) > 1e-8:
            if abs(self.decode_cfg.blank_bias) <= 1e-8:
                logits = logits.copy()
            logits[:, self.unk_id] += float(self.decode_cfg.unk_bias)

        frame_token_ids = np.argmax(logits, axis=-1).astype(np.int64).tolist()
        token_ids, phonemes, words = decode_ctc_tokens(
            frame_token_ids,
            self.decoder_tokens,
            blank_id=self.blank_id,
            word_boundary_token=self.decode_cfg.word_boundary_token,
            collapse_repeats=self.decode_cfg.collapse_repeats,
        )
        return ASRResult(
            phonemes=phonemes,
            phoneme_text=" ".join(phonemes),
            word_phoneme_text=" | ".join(" ".join(word) for word in words if word),
            token_ids=token_ids,
            frame_token_ids=frame_token_ids,
            num_frames=valid,
        )
