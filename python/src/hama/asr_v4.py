"""High-level user-facing Tiny-ASR v4 Dual-Head runtime (Direct Subword Text + Clean IPA).

Loads self-contained `.hama` v4 bundles (FP16 or per-channel INT8) powered by `libhama`:
  - Zero external tokenizer/vocab dependencies (reads embedded `__meta.json` directly).
  - Decodes BOTH direct English BPE text (`▁` subword detokenization) AND 40ms Clean-IPA phonemes.
  - Emits blank-bounded `WordSpan` and `ASRV4PhonemeSpan` timestamps + geometric-mean confidence.
  - Automatically chunks long audio (`>25s`) with overlap stitching so podcasts/meetings work seamlessly.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
import json
import math
from pathlib import Path
from typing import List, Sequence

import numpy as np

from . import _engine
from .asr import _resample_bandlimited, _to_float32_mono, read_wav_bytes, read_wav_mono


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


def _read_v4_hama_bytes(model: str | Path | bytes | None) -> bytes:
    if isinstance(model, (bytes, bytearray, memoryview)):
        return bytes(model)
    if model is not None:
        p = Path(str(model))
        if p.exists():
            return p.read_bytes()
    # Fallback to packaged asset if bundled
    try:
        return resources.files("hama.assets").joinpath("asr_v4_tiny_int8.hama").read_bytes()
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            "No default `asr_v4_tiny_int8.hama` asset found; pass `model_path='/path/to/model.hama'`."
        ) from exc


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


def _log_add(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def _beam_ctc_runs(
    log_probs: np.ndarray,
    blank_id: int,
    offset_ms: float,
    frame_ms: float,
    beam_size: int = 8,
    topk_tokens: int = 8,
    blank_skip_prob: float = 0.97,
) -> List[tuple[int, float, float, float]]:
    """Zero-byte blank-skipping CTC prefix beam search returning `(token_id, start_ms, end_ms, prob)` runs."""
    if log_probs.size == 0:
        return []
    if beam_size <= 1:
        return _collapse_ctc_runs(log_probs, blank_id, offset_ms, frame_ms)

    T, V = int(log_probs.shape[0]), int(log_probs.shape[1])
    k = min(topk_tokens, V)
    blank_skip_lp = math.log(blank_skip_prob)

    # prefix (tuple[int, ...]) -> (p_blank, p_non_blank, spans tuple[(tok, start_f, end_f, peak_lp), ...])
    beams: dict[tuple[int, ...], tuple[float, float, tuple[tuple[int, int, int, float], ...]]] = {
        (): (0.0, -math.inf, ()),
    }

    for t in range(T):
        row = log_probs[t]
        lp_blank = float(row[blank_id])
        if lp_blank >= blank_skip_lp:
            beams = {
                pref: (_log_add(pb, pnb) + lp_blank, -math.inf, spans)
                for pref, (pb, pnb, spans) in beams.items()
            }
            continue

        cand_ids = np.argpartition(row, -k)[-k:]
        next_beams: dict[tuple[int, ...], tuple[float, float, tuple[tuple[int, int, int, float], ...]]] = {}

        def _merge(
            pref: tuple[int, ...],
            add_pb: float,
            add_pnb: float,
            spans: tuple[tuple[int, int, int, float], ...],
        ) -> None:
            cur = next_beams.get(pref)
            if cur is None:
                next_beams[pref] = (add_pb, add_pnb, spans)
            else:
                # Keep spans from whichever branch currently carries higher probability mass
                best_spans = spans if _log_add(add_pb, add_pnb) > _log_add(cur[0], cur[1]) else cur[2]
                next_beams[pref] = (_log_add(cur[0], add_pb), _log_add(cur[1], add_pnb), best_spans)

        for pref, (pb, pnb, spans) in beams.items():
            p_tot = _log_add(pb, pnb)
            _merge(pref, p_tot + lp_blank, -math.inf, spans)
            last_tok = pref[-1] if pref else -1
            for cid_np in cand_ids:
                c = int(cid_np)
                if c == blank_id:
                    continue
                lp_c = float(row[c])
                if c == last_tok:
                    if pnb > -math.inf:
                        lt, ls, _, lpk = spans[-1]
                        upd = spans[:-1] + ((lt, ls, t + 1, max(lpk, lp_c)),)
                        _merge(pref, -math.inf, pnb + lp_c, upd)
                    if pb > -math.inf:
                        _merge(pref + (c,), -math.inf, pb + lp_c, spans + ((c, t, t + 1, lp_c),))
                else:
                    _merge(pref + (c,), -math.inf, p_tot + lp_c, spans + ((c, t, t + 1, lp_c),))

        if len(next_beams) > beam_size:
            ranked = sorted(
                next_beams.items(),
                key=lambda kv: _log_add(kv[1][0], kv[1][1]),
                reverse=True,
            )[:beam_size]
            beams = dict(ranked)
        else:
            beams = next_beams

    best_spans = max(beams.items(), key=lambda kv: _log_add(kv[1][0], kv[1][1]))[1][2]
    return [
        (tok, offset_ms + s * frame_ms, offset_ms + e * frame_ms, float(min(1.0, max(0.0, math.exp(min(0.0, pk))))))
        for tok, s, e, pk in best_spans
    ]


class ASRV4Model:
    """Tiny-ASR v4 Dual-Head inference model (English Text + 40ms Clean IPA)."""

    def __init__(
        self,
        model_path: str | Path | bytes | None = None,
        *,
        text_tokens: Sequence[str] | None = None,
        phoneme_tokens: Sequence[str] | None = None,
        chunk_length_s: float = 25.0,
        overlap_s: float = 2.0,
        beam_size: int = 1,
    ):
        raw_bytes = _read_v4_hama_bytes(model_path)
        self.session = _engine.AsrV4Session(raw_bytes)
        meta_raw = self.session.meta_bytes()
        meta = json.loads(meta_raw.decode("utf-8")) if meta_raw else {}

        self.sample_rate = int(meta.get("sample_rate", 16000))
        self.spec = meta.get("spec") or {}
        self.subsample_factor = int(self.session.subsample_factor)
        self.text_frame_ms = 1000.0 * (160.0 * self.subsample_factor) / float(self.sample_rate)
        # 8x stem upsamples phoneme head 2x to 40ms when phoneme_up_conv is present
        ph_sub = 4 if self.subsample_factor == 8 else self.subsample_factor
        self.phoneme_frame_ms = 1000.0 * (160.0 * ph_sub) / float(self.sample_rate)

        self.text_tokens: List[str] = list(text_tokens) if text_tokens is not None else list(meta.get("text_tokens") or [])
        self.text_blank_id: int = int(meta.get("text_blank_id", self.session.text_vocab - 1))
        self.phoneme_tokens: List[str] = list(phoneme_tokens) if phoneme_tokens is not None else list(meta.get("phoneme_tokens") or [])
        self.phoneme_wb_id: int = int(meta.get("phoneme_wb_id", max(0, self.session.phoneme_vocab - 2)))
        self.phoneme_blank_id: int = int(meta.get("phoneme_blank_id", self.session.phoneme_vocab - 1))

        self.chunk_length_s = float(chunk_length_s)
        self.overlap_s = float(overlap_s)
        self.beam_size = max(1, int(beam_size))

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
    ) -> ASRV4Result:
        return self.transcribe(audio, sample_rate=sample_rate)

    def transcribe_file(self, wav_path: str | Path) -> ASRV4Result:
        wav, sr = read_wav_mono(wav_path)
        return self.transcribe_waveform(wav, sr)

    def transcribe(
        self,
        audio: str | Path | bytes | np.ndarray,
        sample_rate: int | None = None,
    ) -> ASRV4Result:
        if isinstance(audio, (str, Path)):
            return self.transcribe_file(audio)
        if isinstance(audio, (bytes, bytearray, memoryview)):
            wav, sr = read_wav_bytes(audio)
            return self.transcribe_waveform(wav, sr)
        return self.transcribe_waveform(audio, int(sample_rate or self.sample_rate))

    def transcribe_waveform(self, waveform: np.ndarray, sample_rate: int = 16000) -> ASRV4Result:
        mono = _to_float32_mono(waveform)
        if int(sample_rate) != self.sample_rate:
            mono = _resample_bandlimited(mono, int(sample_rate), self.sample_rate)
        n_samples = int(mono.shape[0])
        duration_ms = round(1000.0 * n_samples / float(self.sample_rate), 1)
        if n_samples == 0:
            return ASRV4Result(text="", ipa="", word_ipa="", phonemes=[], words=[], phoneme_spans=[], duration_ms=0.0)

        max_chunk = max(self.sample_rate * 5, int(round(self.chunk_length_s * self.sample_rate)))
        overlap = max(0, min(max_chunk // 3, int(round(self.overlap_s * self.sample_rate))))

        if n_samples <= max_chunk:
            out = self.session.forward(mono)
            t_runs = (
                _beam_ctc_runs(out["text_log_probs"], self.text_blank_id, 0.0, self.text_frame_ms, beam_size=self.beam_size)
                if "text_log_probs" in out
                else []
            )
            p_runs = (
                _collapse_ctc_runs(out["phoneme_log_probs"], self.phoneme_blank_id, 0.0, self.phoneme_frame_ms)
                if "phoneme_log_probs" in out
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
                if "text_log_probs" in out:
                    for r in _beam_ctc_runs(out["text_log_probs"], self.text_blank_id, offset_ms, self.text_frame_ms, beam_size=self.beam_size):
                        mid = 0.5 * (r[1] + r[2])
                        if keep_start_ms <= mid < keep_end_ms:
                            t_runs.append(r)
                if "phoneme_log_probs" in out:
                    for r in _collapse_ctc_runs(out["phoneme_log_probs"], self.phoneme_blank_id, offset_ms, self.phoneme_frame_ms):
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
        return ASRV4Result(
            text=text,
            ipa=ipa,
            word_ipa=word_ipa,
            phonemes=phonemes,
            words=words,
            phoneme_spans=ph_spans,
            duration_ms=duration_ms,
        )
