"""High-level user-facing Tiny-ASR v4 Dual-Head runtime (Direct Subword Text + 40ms Clean IPA).

Loads self-contained `.hama` v4 bundles (FP16, per-channel INT8, or group-wise Q4_G32) powered by `libhama`:
  - Zero external tokenizer/vocab dependencies (reads embedded `__meta.json` directly).
  - Decodes BOTH direct English BPE text (`▁` subword detokenization) AND 40ms Clean-IPA phonemes.
  - Supports self-contained `HWM2` Word-2g + Dual-Head Clean-IPA CTC Cross-Rescoring (3.90% LS-Clean WER on E022 with 50k HWM2).
  - Supports 40ms Clean-IPA acoustic hotword snapping with CTC posterior verification for OOV/domain terms.
  - Emits blank-bounded `WordSpan` and `ASRV4PhonemeSpan` timestamps + geometric-mean confidence.
  - Automatically chunks long audio (`>25s`) with overlap stitching so podcasts/meetings work seamlessly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib import resources
import json
import math
from pathlib import Path
from typing import Any, List, Literal, Mapping, Optional, Sequence

ASRV4Size = Literal["base", "tiny"]

_ASR_V4_ASSET_BY_SIZE: dict[str, str] = {
    "base": "asr_v4_int4.hama",
    "tiny": "asr_v4_tiny_int4.hama",
}

import numpy as np

from . import _engine
from .asr import _resample_bandlimited, _to_float32_mono, read_wav_bytes, read_wav_mono
from .word_lm import (
    CompactWordBigramLM,
    DEFAULT_PHONE_TO_ID,
    HotwordMatch,
    HotwordTerm,
    ctc_word_beam_nbest,
    rescore_candidates_with_ipa,
    snap_hotwords_with_ipa,
)


@dataclass
class WordSpan:
    word: str
    start_ms: float
    end_ms: float
    confidence: float


@dataclass
class ASRV4PhonemeSpan:
    phoneme: str
    start_ms: float
    end_ms: float
    confidence: float


@dataclass
class ASRV4Result:
    text: str
    ipa: str
    word_ipa: str
    phonemes: List[str]
    words: List[WordSpan]
    phoneme_spans: List[ASRV4PhonemeSpan]
    duration_ms: float
    hotword_matches: List[HotwordMatch] = field(default_factory=list)


def _read_v4_hama_bytes(
    model: str | Path | bytes | None,
    size: ASRV4Size = "base",
) -> bytes:
    if isinstance(model, (bytes, bytearray, memoryview)):
        return bytes(model)
    if model is not None:
        p = Path(str(model))
        if p.exists():
            return p.read_bytes()
        raise FileNotFoundError(f"ASR v4 model file not found: {p}")
    asset_name = _ASR_V4_ASSET_BY_SIZE.get(size)
    if asset_name is None:
        raise ValueError(f"Unknown ASR v4 size {size!r}; expected 'base' or 'tiny'.")
    try:
        return resources.files("hama.assets").joinpath(asset_name).read_bytes()
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"No default `{asset_name}` asset found; pass `model_path='/path/to/model.hama'`."
        ) from exc


def _resolve_word_lm(
    word_lm: CompactWordBigramLM | str | Path | bytes | bool | None,
    *,
    using_default_model: bool,
) -> Optional[CompactWordBigramLM]:
    if word_lm is False or word_lm is None:
        return None
    if isinstance(word_lm, CompactWordBigramLM):
        return word_lm
    if isinstance(word_lm, (bytes, bytearray, memoryview)):
        return CompactWordBigramLM.from_bytes(word_lm)
    if word_lm == "auto":
        if not using_default_model:
            return None
        try:
            return CompactWordBigramLM.from_bytes(
                resources.files("hama.assets").joinpath("en_word_50k_ipa_2gram.hwm").read_bytes()
            )
        except FileNotFoundError:
            return None
    if word_lm is True or word_lm == "default":
        return CompactWordBigramLM.from_bytes(
            resources.files("hama.assets").joinpath("en_word_50k_ipa_2gram.hwm").read_bytes()
        )
    p = Path(str(word_lm))
    if not p.exists():
        raise FileNotFoundError(f"Word LM file not found: {p}")
    return CompactWordBigramLM.from_bytes(p.read_bytes())


def _collapse_ctc_runs(
    log_probs: np.ndarray,
    blank_id: int,
    offset_ms: float,
    frame_ms: float,
) -> List[tuple[int, float, float, float]]:
    """Collapse CTC frame log-probs into `(token_id, start_ms, end_ms, prob)` runs bounded by blanks."""
    if log_probs.size == 0:
        return []
    frame_ids = np.argmax(log_probs, axis=-1)
    runs: List[tuple[int, float, float, float]] = []
    n = int(frame_ids.shape[0])
    i = 0
    while i < n:
        tok = int(frame_ids[i])
        j = i + 1
        while j < n and int(frame_ids[j]) == tok:
            j += 1
        if tok != blank_id:
            peak_lp = float(np.max(log_probs[i:j, tok]))
            prob = float(min(1.0, max(0.0, math.exp(min(0.0, peak_lp)))))
            runs.append((tok, offset_ms + i * frame_ms, offset_ms + j * frame_ms, prob))
        i = j
    return runs


def _spans_to_runs(
    spans: Sequence[tuple[int, int, int, float]],
    offset_ms: float,
    frame_ms: float,
) -> List[tuple[int, float, float, float]]:
    return [
        (tok, offset_ms + s * frame_ms, offset_ms + e * frame_ms, float(min(1.0, max(0.0, math.exp(min(0.0, pk))))))
        for tok, s, e, pk in spans
    ]


def _decode_bpe_words(
    runs: Sequence[tuple[int, float, float, float]],
    text_tokens: Sequence[str],
) -> tuple[str, List[WordSpan]]:
    pieces: List[str] = []
    words: List[WordSpan] = []
    cur_chars: List[str] = []
    cur_start = 0.0
    cur_end = 0.0
    cur_logp: List[float] = []

    def flush_word() -> None:
        nonlocal cur_chars, cur_logp
        w = "".join(cur_chars).strip()
        if w:
            conf = math.exp(sum(cur_logp) / len(cur_logp)) if cur_logp else 0.0
            words.append(WordSpan(word=w, start_ms=round(cur_start, 1), end_ms=round(cur_end, 1), confidence=round(conf, 4)))
        cur_chars = []
        cur_logp = []

    for tid, s_ms, e_ms, prob in runs:
        raw = text_tokens[tid] if 0 <= tid < len(text_tokens) else ""
        if not raw or raw in ("<blank>", "<pad>", "<unk>", "<s>", "</s>"):
            continue
        pieces.append(raw)
        starts_new = raw.startswith("▁") or raw.startswith("Ġ") or raw == " "
        clean = raw.replace("▁", " ").replace("Ġ", " ")
        if starts_new and cur_chars:
            flush_word()
        if not cur_chars:
            cur_start = s_ms
        cur_chars.append(clean)
        cur_end = e_ms
        cur_logp.append(math.log(max(prob, 1e-6)))

    if cur_chars:
        flush_word()

    full_text = " ".join("".join(pieces).replace("▁", " ").replace("Ġ", " ").split())
    return full_text, words


def _decode_clean_ipa(
    runs: Sequence[tuple[int, float, float, float]],
    phoneme_tokens: Sequence[str],
    wb_id: int,
) -> tuple[List[str], str, str, List[ASRV4PhonemeSpan]]:
    phonemes: List[str] = []
    spans: List[ASRV4PhonemeSpan] = []
    words: List[List[str]] = []
    cur_w: List[str] = []

    for tid, s_ms, e_ms, prob in runs:
        if tid == wb_id:
            if cur_w:
                words.append(cur_w)
                cur_w = []
            continue
        tok = phoneme_tokens[tid] if 0 <= tid < len(phoneme_tokens) else ""
        if not tok or tok in ("<blank>", "<wb>", "<pad>", "<unk>"):
            continue
        phonemes.append(tok)
        cur_w.append(tok)
        spans.append(ASRV4PhonemeSpan(phoneme=tok, start_ms=round(s_ms, 1), end_ms=round(e_ms, 1), confidence=round(prob, 4)))
    if cur_w:
        words.append(cur_w)
    return phonemes, " ".join(phonemes), " | ".join(" ".join(w) for w in words), spans


class ASRV4Model:
    """Tiny-ASR v4 Dual-Head inference model (English Text + 40ms Clean IPA)."""

    def __init__(
        self,
        model_path: str | Path | bytes | None = None,
        *,
        size: ASRV4Size = "base",
        text_tokens: Sequence[str] | None = None,
        phoneme_tokens: Sequence[str] | None = None,
        chunk_length_s: float = 25.0,
        overlap_s: float = 2.0,
        beam_size: int | None = None,
        word_lm: CompactWordBigramLM | str | Path | bytes | bool | None = "auto",
        lm_weight: float = 0.15,
        word_bonus: float = 0.90,
        ipa_weight: float | None = None,
        hotwords: Sequence[str | HotwordTerm | Mapping[str, Any]] | None = None,
    ):
        self.size: ASRV4Size | None = size if model_path is None else None
        raw_bytes = _read_v4_hama_bytes(model_path, size=size)
        self.session = _engine.AsrV4Session(raw_bytes)
        meta_raw = self.session.meta_bytes()
        meta = json.loads(meta_raw.decode("utf-8")) if meta_raw else {}

        self.sample_rate = int(meta.get("sample_rate", 16000))
        self.spec = meta.get("spec") or {}
        self.subsample_factor = int(self.session.subsample_factor)
        self.text_frame_ms = 1000.0 * (160.0 * self.subsample_factor) / float(self.sample_rate)
        ph_sub = 4 if self.subsample_factor == 8 else self.subsample_factor
        self.phoneme_frame_ms = 1000.0 * (160.0 * ph_sub) / float(self.sample_rate)

        self.text_tokens: List[str] = list(text_tokens) if text_tokens is not None else list(meta.get("text_tokens") or [])
        self.text_blank_id: int = int(meta.get("text_blank_id", self.session.text_vocab - 1))
        self.phoneme_tokens: List[str] = list(phoneme_tokens) if phoneme_tokens is not None else list(meta.get("phoneme_tokens") or [])
        self.phoneme_wb_id: int = int(meta.get("phoneme_wb_id", max(0, self.session.phoneme_vocab - 2)))
        self.phoneme_blank_id: int = int(meta.get("phoneme_blank_id", self.session.phoneme_vocab - 1))

        p2i = {
            p: i
            for i, p in enumerate(self.phoneme_tokens)
            if p and p not in ("<blank>", "<wb>", "<pad>", "<unk>")
        }
        self.phone_to_id = p2i if p2i else dict(DEFAULT_PHONE_TO_ID)

        self.word_lm = _resolve_word_lm(word_lm, using_default_model=(model_path is None))
        self.chunk_length_s = float(chunk_length_s)
        self.overlap_s = float(overlap_s)
        self.beam_size = max(1, int(beam_size if beam_size is not None else (12 if self.word_lm is not None else 1)))
        self.lm_weight = float(lm_weight)
        self.word_bonus = float(word_bonus)
        self.ipa_weight = float(ipa_weight if ipa_weight is not None else (0.65 if self.word_lm is not None else 0.0))
        self.hotwords: List[str | HotwordTerm | Mapping[str, Any]] = list(hotwords) if hotwords else []

    def close(self) -> None:
        if getattr(self, "session", None) is not None:
            self.session.close()

    def __enter__(self) -> "ASRV4Model":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __call__(
        self,
        audio: str | Path | bytes | np.ndarray,
        sample_rate: int | None = None,
        *,
        hotwords: Sequence[str | HotwordTerm | Mapping[str, Any]] | None = None,
    ) -> ASRV4Result:
        return self.transcribe(audio, sample_rate=sample_rate, hotwords=hotwords)

    def _decode_text_chunk(
        self,
        text_log_probs: np.ndarray,
        phoneme_log_probs: Optional[np.ndarray],
        offset_ms: float,
        beam_size: int,
        ipa_weight: float,
    ) -> List[tuple[int, float, float, float]]:
        if beam_size <= 1 and self.word_lm is None:
            return _collapse_ctc_runs(text_log_probs, self.text_blank_id, offset_ms, self.text_frame_ms)
        cands = ctc_word_beam_nbest(
            text_log_probs,
            self.text_blank_id,
            self.text_tokens,
            word_lm=self.word_lm,
            lm_weight=self.lm_weight,
            word_bonus=self.word_bonus,
            beam_size=beam_size,
        )
        if phoneme_log_probs is not None and ipa_weight > 0.0 and phoneme_log_probs.shape[0] > 0:
            _, _, best_spans = rescore_candidates_with_ipa(
                cands,
                phoneme_log_probs,
                self.phoneme_blank_id,
                self.phoneme_wb_id,
                self.phone_to_id,
                self.word_lm,
                ipa_weight=ipa_weight,
            )
        else:
            best_spans = cands[0][2] if cands else ()
        return _spans_to_runs(best_spans, offset_ms, self.text_frame_ms)

    def transcribe_file(
        self,
        wav_path: str | Path,
        *,
        hotwords: Sequence[str | HotwordTerm | Mapping[str, Any]] | None = None,
    ) -> ASRV4Result:
        wav, sr = read_wav_mono(wav_path)
        return self.transcribe_waveform(wav, sr, hotwords=hotwords)

    def transcribe(
        self,
        audio: str | Path | bytes | np.ndarray,
        sample_rate: int | None = None,
        *,
        hotwords: Sequence[str | HotwordTerm | Mapping[str, Any]] | None = None,
    ) -> ASRV4Result:
        if isinstance(audio, (str, Path)):
            return self.transcribe_file(audio, hotwords=hotwords)
        if isinstance(audio, (bytes, bytearray, memoryview)):
            wav, sr = read_wav_bytes(audio)
            return self.transcribe_waveform(wav, sr, hotwords=hotwords)
        return self.transcribe_waveform(audio, int(sample_rate or self.sample_rate), hotwords=hotwords)

    def transcribe_waveform(
        self,
        waveform: np.ndarray,
        sample_rate: int = 16000,
        *,
        hotwords: Sequence[str | HotwordTerm | Mapping[str, Any]] | None = None,
        beam_size: int | None = None,
        ipa_weight: float | None = None,
    ) -> ASRV4Result:
        mono = _to_float32_mono(waveform)
        if int(sample_rate) != self.sample_rate:
            mono = _resample_bandlimited(mono, int(sample_rate), self.sample_rate)
        n_samples = int(mono.shape[0])
        duration_ms = round(1000.0 * n_samples / float(self.sample_rate), 1)
        if n_samples == 0:
            return ASRV4Result(text="", ipa="", word_ipa="", phonemes=[], words=[], phoneme_spans=[], duration_ms=0.0)

        bs = max(1, int(beam_size if beam_size is not None else self.beam_size))
        iw = float(ipa_weight if ipa_weight is not None else self.ipa_weight)
        active_hotwords = list(hotwords) if hotwords is not None else self.hotwords

        max_chunk = max(self.sample_rate * 5, int(round(self.chunk_length_s * self.sample_rate)))
        overlap = max(0, min(max_chunk // 3, int(round(self.overlap_s * self.sample_rate))))

        single_ph_lp: Optional[np.ndarray] = None
        if n_samples <= max_chunk:
            out = self.session.forward(mono)
            ph_lp = out.get("phoneme_log_probs")
            single_ph_lp = ph_lp
            t_runs = (
                self._decode_text_chunk(out["text_log_probs"], ph_lp, 0.0, bs, iw)
                if "text_log_probs" in out
                else []
            )
            p_runs = (
                _collapse_ctc_runs(ph_lp, self.phoneme_blank_id, 0.0, self.phoneme_frame_ms)
                if ph_lp is not None
                else []
            )
        else:
            t_runs = []
            p_runs = []
            step = max_chunk - overlap
            half_ov_ms = 500.0 * overlap / float(self.sample_rate)
            pos = 0
            while pos < n_samples:
                end = min(n_samples, pos + max_chunk)
                chunk = mono[pos:end]
                offset_ms = 1000.0 * pos / float(self.sample_rate)
                keep_start_ms = 0.0 if pos == 0 else offset_ms + half_ov_ms
                keep_end_ms = duration_ms + 1000.0 if end >= n_samples else (1000.0 * end / float(self.sample_rate)) - half_ov_ms

                out = self.session.forward(chunk)
                ph_lp = out.get("phoneme_log_probs")
                if "text_log_probs" in out:
                    for r in self._decode_text_chunk(out["text_log_probs"], ph_lp, offset_ms, bs, iw):
                        mid = 0.5 * (r[1] + r[2])
                        if keep_start_ms <= mid < keep_end_ms:
                            t_runs.append(r)
                if ph_lp is not None:
                    for r in _collapse_ctc_runs(ph_lp, self.phoneme_blank_id, offset_ms, self.phoneme_frame_ms):
                        mid = 0.5 * (r[1] + r[2])
                        if keep_start_ms <= mid < keep_end_ms:
                            p_runs.append(r)
                if end >= n_samples:
                    break
                pos += step

        text, words = _decode_bpe_words(t_runs, self.text_tokens) if self.text_tokens else ("", [])
        phonemes, ipa, word_ipa, ph_spans = (
            _decode_clean_ipa(p_runs, self.phoneme_tokens, self.phoneme_wb_id)
            if self.phoneme_tokens
            else ([], "", "", [])
        )

        hw_matches: List[HotwordMatch] = []
        if active_hotwords and words:
            text, words, hw_matches = snap_hotwords_with_ipa(
                words,
                ph_spans,
                single_ph_lp,
                self.phoneme_frame_ms,
                self.phoneme_blank_id,
                self.phone_to_id,
                self.phoneme_tokens,
                active_hotwords,
                self.word_lm,
            )

        return ASRV4Result(
            text=text,
            ipa=ipa,
            word_ipa=word_ipa,
            phonemes=phonemes,
            words=words,
            phoneme_spans=ph_spans,
            duration_ms=duration_ms,
            hotword_matches=hw_matches,
        )
