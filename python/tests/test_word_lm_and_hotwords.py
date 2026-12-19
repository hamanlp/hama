from __future__ import annotations

from importlib import resources
import numpy as np

import hama
from hama.asr_v4 import ASRV4PhonemeSpan, WordSpan
from hama.word_lm import (
    CLEAN_EN_IPA_PHONES,
    CompactWordBigramLM,
    DEFAULT_PHONE_TO_ID,
    ctc_forward_log_prob,
    snap_hotwords_with_ipa,
)


def _load_default_hwm() -> CompactWordBigramLM:
    data = resources.files("hama.assets").joinpath("en_word_50k_ipa_2gram.hwm").read_bytes()
    return CompactWordBigramLM.from_bytes(data)


def test_hwm2_binary_loads_and_scores() -> None:
    lm = _load_default_hwm()
    assert len(lm.words) == 50_000
    assert len(lm.bigrams) == 150_000
    lp_the, wid_the, iv = lm.score_word(lm.BOS_ID, "the")
    assert iv and wid_the >= 0 and lp_the < 0.0
    # Embedded 50k Clean-IPA lexicon lookup + rule fallback
    ipa_ids = lm.text_to_ipa_ids("carrots and bruised potatoes")
    assert len(ipa_ids) > 10 and 43 in ipa_ids


def test_ctc_forward_log_prob_exactness() -> None:
    # 4 frames, 3 classes (blank=2): sequence [0, 1]
    lp = np.log(
        np.array(
            [
                [0.7, 0.1, 0.2],
                [0.1, 0.8, 0.1],
                [0.1, 0.2, 0.7],
                [0.05, 0.05, 0.9],
            ],
            dtype=np.float32,
        )
    )
    score_good = ctc_forward_log_prob(lp, [0, 1], blank_id=2)
    score_bad = ctc_forward_log_prob(lp, [1, 0], blank_id=2)
    assert score_good > score_bad + 2.0


def test_40ms_ipa_hotword_snapping_and_no_false_positives() -> None:
    lm = _load_default_hwm()
    hotwords = [
        "WebAssembly",
        "INT8",
        "SIMD",
        "ONNX Runtime",
        "IPA",
        "4.7 MB",
        "40 ms",
        "192 KB",
    ]
    id_to_phone = list(CLEAN_EN_IPA_PHONES) + ["<wb>", "<blank>"]

    # Simulate realistic BPE misspellings while 40ms Clean-IPA head hears exact phonemes
    word_specs = [
        ("a", ["ə"]),
        ("single", ["s", "ɪ", "ŋ", "g", "ə", "l"]),
        ("four", ["f", "ɔ", "ɹ"]),
        ("point", ["p", "ɔɪ", "n", "t"]),
        ("seven", ["s", "ɛ", "v", "ə", "n"]),
        ("megabyte", ["m", "ɛ", "g", "ə", "b", "aɪ", "t"]),
        ("in", ["ɪ", "n"]),
        ("tate", ["t", "eɪ", "t"]),
        ("encoder", ["ɛ", "n", "k", "oʊ", "d", "ɝ"]),
        ("with", ["w", "ɪ", "θ"]),
        ("forty", ["f", "ɔ", "ɹ", "t", "i"]),
        ("millisecond", ["m", "ɪ", "l", "ə", "s", "ɛ", "k", "ə", "n", "d"]),
        ("eye", ["aɪ"]),
        ("pea", ["p", "i"]),
        ("ay", ["eɪ"]),
        ("on", ["ɑ", "n"]),
        ("sim", ["s", "ɪ", "m"]),
        ("dee", ["d", "i"]),
        ("web", ["w", "ɛ", "b"]),
        ("a", ["ə"]),
        ("sembly", ["s", "ɛ", "m", "b", "l", "i"]),
        ("no", ["n", "oʊ"]),
        ("on", ["ɑ", "n"]),
        ("ex", ["ɪ", "k", "s"]),
        ("run", ["ɹ", "ʌ", "n"]),
        ("time", ["t", "aɪ", "m"]),
    ]
    words: list[WordSpan] = []
    ph_spans: list[ASRV4PhonemeSpan] = []
    t = 0.0
    for w, phs in word_specs:
        s_w = t
        for p in phs:
            ph_spans.append(ASRV4PhonemeSpan(phoneme=p, start_ms=t, end_ms=t + 40.0, confidence=0.95))
            t += 40.0
        words.append(WordSpan(word=w, start_ms=s_w, end_ms=t, confidence=0.9))
        t += 40.0

    text, out_words, matches = snap_hotwords_with_ipa(
        words,
        ph_spans,
        None,
        40.0,
        44,
        DEFAULT_PHONE_TO_ID,
        id_to_phone,
        hotwords,
        lm,
    )
    matched_terms = [m.term for m in matches]
    for expected in ("4.7 MB", "INT8", "40 ms", "IPA", "SIMD", "WebAssembly", "ONNX Runtime"):
        assert expected in matched_terms, f"Expected {expected!r} in {matched_terms} (text={text!r})"
    assert "a single 4.7 MB INT8 encoder with 40 ms IPA on SIMD WebAssembly no ONNX Runtime" == text
    assert len(out_words) == 13

    # False-positive safety on normal everyday English
    plain_words = [
        WordSpan(word=w, start_ms=i * 300.0, end_ms=i * 300.0 + 260.0, confidence=0.95)
        for i, w in enumerate("a single red car drove down the quiet road today".split())
    ]
    plain_ph: list[ASRV4PhonemeSpan] = []
    for ws in plain_words:
        pids = lm.word_to_ipa_ids(ws.word)
        dt = 260.0 / max(1, len(pids))
        for k, pid in enumerate(pids):
            plain_ph.append(ASRV4PhonemeSpan(phoneme=id_to_phone[pid], start_ms=ws.start_ms + k * dt, end_ms=ws.start_ms + (k + 1) * dt, confidence=0.95))
    plain_text, _, plain_matches = snap_hotwords_with_ipa(
        plain_words, plain_ph, None, 40.0, 44, DEFAULT_PHONE_TO_ID, id_to_phone, hotwords, lm
    )
    assert plain_matches == [], f"Unexpected false positive hotwords: {plain_matches}"
    assert plain_text == "a single red car drove down the quiet road today"


def test_default_bundled_e022_model_loads_and_runs() -> None:
    with hama.ASRV4Model() as m:
        assert m.size == "base"
        assert m.subsample_factor == 4
        assert m.word_lm is not None
        assert len(m.word_lm.words) == 50_000
        assert m.beam_size == 12
        silence = np.zeros((16000,), dtype=np.float32)
        res = m.transcribe_waveform(silence, 16000, hotwords=["WebAssembly", "SIMD"])
        assert res.duration_ms == 1000.0
        assert res.hotword_matches == []


def test_tiny_bundled_model_loads_and_runs() -> None:
    with hama.ASRV4Model(size="tiny") as m:
        assert m.size == "tiny"
        assert m.spec.get("d_model") == 288
        assert m.subsample_factor == 4
        assert m.word_lm is not None
        assert len(m.word_lm.words) == 50_000
        silence = np.zeros((16000,), dtype=np.float32)
        res = m.transcribe_waveform(silence, 16000)
        assert res.duration_ms == 1000.0

    # Top-level helper routes size="tiny" independently
    res2 = hama.transcribe(np.zeros((8000,), dtype=np.float32), sample_rate=16000, size="tiny")
    assert res2.duration_ms == 500.0


def test_invalid_size_and_removed_legacy_assets_raise_cleanly() -> None:
    import pytest

    with pytest.raises(ValueError, match="expected 'base' or 'tiny'"):
        hama.ASRV4Model(size="huge")  # type: ignore[arg-type]

    with pytest.raises(FileNotFoundError, match="no longer bundled"):
        hama.ASRModel()

    with pytest.raises(FileNotFoundError, match="no longer bundled"):
        hama.P2GModel()
