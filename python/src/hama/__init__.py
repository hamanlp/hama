"""
Python runtime for Hama G2P, Tiny-ASR v4 Dual-Head (Text + Clean IPA), legacy phoneme ASR, and P2G,
powered by a self-contained Zig SIMD engine (`libhama`, zero `onnxruntime` dependency).
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Pattern

import numpy as np

from .asr import (
    ASRDecodeConfig,
    ASRModel,
    ASRResult,
    PhonemeSpan,
    ctc_phoneme_spans,
    decode_ctc_tokens,
    read_wav_bytes,
    read_wav_mono,
)
from .asr_v4 import (
    ASRV4Model,
    ASRV4PhonemeSpan,
    ASRV4Result,
    ASRV4Size,
    WordSpan,
)
from .word_lm import (
    CompactWordBigramLM,
    HotwordMatch,
    HotwordTerm,
)
from .inference import G2PAlignment, G2PModel, G2PResult
from .jamo import join_jamo_tokens, split_text_to_jamo
from .p2g import P2GAlignment, P2GModel, P2GResult
from .pronunciation import (
    PronunciationMatch,
    PronunciationPatch,
    PronunciationReplaceOptions,
    PronunciationReplaceResult,
    PronunciationScanOptions,
    PronunciationScanResult,
    PronunciationTerm,
    pronunciation_replace,
    pronunciation_scan,
)
from .tokenizer import TextTokenizer
from .vocab import Vocabulary

_DEFAULT_G2P: G2PModel | None = None
_DEFAULT_P2G: P2GModel | None = None
_DEFAULT_ASR_V4: dict[str, ASRV4Model] = {}


def g2p(
    text: str,
    *,
    split_delimiter: str | Pattern[str] | None = r"\s+",
    output_delimiter: str = " ",
    preserve_literals: Literal["none", "punct"] = "none",
) -> G2PResult:
    """One-line G2P convenience helper backed by a cached default `G2PModel`."""
    global _DEFAULT_G2P
    if _DEFAULT_G2P is None:
        _DEFAULT_G2P = G2PModel()
    return _DEFAULT_G2P.predict(
        text,
        split_delimiter=split_delimiter,
        output_delimiter=output_delimiter,
        preserve_literals=preserve_literals,
    )


def p2g(phonemes: str | list[str]) -> P2GResult:
    """One-line P2G convenience helper backed by a cached default `P2GModel`."""
    global _DEFAULT_P2G
    if _DEFAULT_P2G is None:
        _DEFAULT_P2G = P2GModel()
    return _DEFAULT_P2G.predict(phonemes)


def transcribe(
    audio: str | Path | bytes | np.ndarray,
    *,
    sample_rate: int | None = None,
    model_path: str | Path | None = None,
    size: ASRV4Size = "base",
    hotwords: list[str | HotwordTerm] | None = None,
) -> ASRV4Result:
    """One-line speech-to-text transcription (`size='base'` <10 MB default, or `size='tiny'` <5 MB)."""
    key = f"path:{model_path}" if model_path is not None else f"size:{size}"
    if key not in _DEFAULT_ASR_V4:
        _DEFAULT_ASR_V4[key] = ASRV4Model(model_path=model_path, size=size)
    return _DEFAULT_ASR_V4[key].transcribe(audio, sample_rate=sample_rate, hotwords=hotwords)


__all__ = [
    "join_jamo_tokens",
    "split_text_to_jamo",
    "G2PAlignment",
    "G2PModel",
    "G2PResult",
    "g2p",
    "P2GModel",
    "P2GResult",
    "P2GAlignment",
    "p2g",
    "PronunciationTerm",
    "PronunciationMatch",
    "PronunciationPatch",
    "PronunciationScanOptions",
    "PronunciationScanResult",
    "PronunciationReplaceOptions",
    "PronunciationReplaceResult",
    "pronunciation_scan",
    "pronunciation_replace",
    "ASRDecodeConfig",
    "ASRModel",
    "ASRResult",
    "PhonemeSpan",
    "ctc_phoneme_spans",
    "decode_ctc_tokens",
    "read_wav_bytes",
    "read_wav_mono",
    "ASRV4Model",
    "ASRV4PhonemeSpan",
    "ASRV4Result",
    "ASRV4Size",
    "WordSpan",
    "CompactWordBigramLM",
    "HotwordTerm",
    "HotwordMatch",
    "transcribe",
    "TextTokenizer",
    "Vocabulary",
]
