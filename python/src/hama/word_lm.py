"""Self-contained HWM2 Word-Level Bigram LM (~278 KB), Dual-Head Clean-IPA CTC Cross-Rescoring,
and 40ms Acoustic IPA Hotword Snapping for Hama Tiny-ASR v4.

Zero external dependencies (pure Python + NumPy) — Apache-2.0 clean.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
import struct
import unicodedata
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

CLEAN_EN_IPA_PHONES: Tuple[str, ...] = (
    "ə", "n", "ɪ", "s", "l", "t", "ɹ", "k", "i", "d",
    "m", "ɛ", "ɑ", "æ", "z", "b", "ɝ", "p", "oʊ", "f",
    "eɪ", "g", "aɪ", "ɔ", "u", "v", "ŋ", "ʃ", "h", "w",
    "ʌ", "d͡ʒ", "j", "t͡ʃ", "ʊ", "θ", "aʊ", "ɔɪ", "ʒ", "ð",
    "ɪə", "e", "eə",
)
DEFAULT_PHONE_TO_ID: Dict[str, int] = {p: i for i, p in enumerate(CLEAN_EN_IPA_PHONES)}

ENGLISH_OVERRIDES: Dict[str, Tuple[str, ...]] = {
    "a": ("ə",), "an": ("æ", "n"), "the": ("ð", "ə"), "to": ("t", "u"), "of": ("ʌ", "v"),
    "in": ("ɪ", "n"), "is": ("ɪ", "z"), "it": ("ɪ", "t"), "i": ("aɪ",), "we": ("w", "i"),
    "are": ("ɑ", "ɹ"), "be": ("b", "i"), "me": ("m", "i"), "he": ("h", "i"), "she": ("ʃ", "i"),
    "you": ("j", "u"), "they": ("ð", "eɪ"), "that": ("ð", "æ", "t"), "this": ("ð", "ɪ", "s"),
    "have": ("h", "æ", "v"), "one": ("w", "ʌ", "n"), "once": ("w", "ʌ", "n", "s"),
    "into": ("ɪ", "n", "t", "u"), "also": ("ɔ", "l", "s", "oʊ"), "yes": ("j", "ɛ", "s"),
    "yeah": ("j", "æ"), "regular": ("ɹ", "ɛ", "g", "j", "ə", "l", "ɝ"),
    "pieces": ("p", "i", "s", "ɪ", "z"), "quite": ("k", "w", "aɪ", "t"), "do": ("d", "u"),
    "as": ("æ", "z"), "for": ("f", "ɔ", "ɹ"), "or": ("ɔ", "ɹ"), "from": ("f", "ɹ", "ʌ", "m"),
    "was": ("w", "ʌ", "z"), "were": ("w", "ɝ"), "what": ("w", "ʌ", "t"), "where": ("w", "ɛ", "ɹ"),
    "when": ("w", "ɛ", "n"), "why": ("w", "aɪ"), "which": ("w", "ɪ", "t͡ʃ"),
    "while": ("w", "aɪ", "l"), "white": ("w", "aɪ", "t"), "who": ("h", "u"),
    "with": ("w", "ɪ", "θ"), "would": ("w", "ʊ", "d"), "could": ("k", "ʊ", "d"),
    "should": ("ʃ", "ʊ", "d"),
    "i'm": ("aɪ", "m"), "i've": ("aɪ", "v"), "i'll": ("aɪ", "l"), "i'd": ("aɪ", "d"),
    "you're": ("j", "ʊ", "ɹ"), "you've": ("j", "u", "v"), "you'll": ("j", "u", "l"), "you'd": ("j", "u", "d"),
    "we're": ("w", "ɪ", "ɹ"), "we've": ("w", "i", "v"), "we'll": ("w", "i", "l"), "we'd": ("w", "i", "d"),
    "they're": ("ð", "ɛ", "ɹ"), "they've": ("ð", "eɪ", "v"), "they'll": ("ð", "eɪ", "l"), "they'd": ("ð", "eɪ", "d"),
    "he's": ("h", "i", "z"), "he'll": ("h", "i", "l"), "he'd": ("h", "i", "d"),
    "she's": ("ʃ", "i", "z"), "she'll": ("ʃ", "i", "l"), "she'd": ("ʃ", "i", "d"),
    "it's": ("ɪ", "t", "s"), "it'll": ("ɪ", "t", "ə", "l"), "it'd": ("ɪ", "t", "ə", "d"),
    "that's": ("ð", "æ", "t", "s"), "there's": ("ð", "ɛ", "ɹ", "z"), "here's": ("h", "ɪ", "ɹ", "z"),
    "what's": ("w", "ʌ", "t", "s"), "who's": ("h", "u", "z"), "where's": ("w", "ɛ", "ɹ", "z"),
    "let's": ("l", "ɛ", "t", "s"), "don't": ("d", "oʊ", "n", "t"),
    "doesn't": ("d", "ʌ", "z", "ə", "n", "t"), "didn't": ("d", "ɪ", "d", "ə", "n", "t"),
    "can't": ("k", "æ", "n", "t"), "cannot": ("k", "æ", "n", "ɑ", "t"),
    "won't": ("w", "oʊ", "n", "t"), "wouldn't": ("w", "ʊ", "d", "ə", "n", "t"),
    "couldn't": ("k", "ʊ", "d", "ə", "n", "t"), "shouldn't": ("ʃ", "ʊ", "d", "ə", "n", "t"),
    "isn't": ("ɪ", "z", "ə", "n", "t"), "aren't": ("ɑ", "ɹ", "n", "t"),
    "wasn't": ("w", "ʌ", "z", "ə", "n", "t"), "weren't": ("w", "ɝ", "n", "t"),
    "haven't": ("h", "æ", "v", "ə", "n", "t"), "hasn't": ("h", "æ", "z", "ə", "n", "t"),
    "hadn't": ("h", "æ", "d", "ə", "n", "t"), "ain't": ("eɪ", "n", "t"),
    "ok": ("oʊ", "k", "eɪ"), "okay": ("oʊ", "k", "eɪ"),
    "um": ("ʌ", "m"), "uh": ("ʌ",), "mm": ("m",), "hmm": ("h", "m"),
    "eight": ("eɪ", "t"),
}

_LETTER_IPA: Dict[str, Tuple[str, ...]] = {
    "a": ("eɪ",), "b": ("b", "i"), "c": ("s", "i"), "d": ("d", "i"), "e": ("i",),
    "f": ("ɛ", "f"), "g": ("d͡ʒ", "i"), "h": ("eɪ", "t͡ʃ"), "i": ("aɪ",), "j": ("d͡ʒ", "eɪ"),
    "k": ("k", "eɪ"), "l": ("ɛ", "l"), "m": ("ɛ", "m"), "n": ("ɛ", "n"), "o": ("oʊ",),
    "p": ("p", "i"), "q": ("k", "j", "u"), "r": ("ɑ", "ɹ"), "s": ("ɛ", "s"), "t": ("t", "i"),
    "u": ("j", "u"), "v": ("v", "i"), "w": ("d", "ʌ", "b", "ə", "l", "j", "u"),
    "x": ("ɛ", "k", "s"), "y": ("w", "aɪ"), "z": ("z", "i"),
}

_TECH_SPELLED_VARIANTS: Dict[str, Tuple[str, ...]] = {
    "mb": ("megabyte", "megabytes", "em bee"),
    "kb": ("kilobyte", "kilobytes", "kay bee"),
    "gb": ("gigabyte", "gigabytes", "gee bee"),
    "tb": ("terabyte", "terabytes", "tee bee"),
    "ms": ("millisecond", "milliseconds", "em ess"),
    "hz": ("hertz",),
    "khz": ("kilohertz",),
    "simd": ("sim dee", "sim d", "s i m d"),
    "wasm": ("waz um", "w a s m"),
    "onnx": ("on ix", "on ex", "o n n x"),
    "onnxruntime": ("on ix runtime", "on ex runtime", "on ix run time"),
    "webassembly": ("web assembly",),
    "ipa": ("i p a",),
    "int8": ("int eight", "in tate"),
    "int4": ("int four",),
    "fp16": ("fp sixteen", "f p sixteen"),
    "fp32": ("fp thirty two", "f p thirty two"),
    "bf16": ("b f sixteen", "bf sixteen"),
    "q4": ("q four",),
    "bpe": ("b p e",),
    "ctc": ("c t c",),
    "asr": ("a s r",),
    "stt": ("s t t",),
    "tts": ("t t s",),
    "g2p": ("g two p",),
    "p2g": ("p two g",),
    "api": ("a p i",),
    "cpu": ("c p u",),
    "gpu": ("g p u",),
    "cli": ("c l i",),
    "sdk": ("s d k",),
    "url": ("u r l",),
    "http": ("h t t p",),
    "https": ("h t t p s",),
    "json": ("jason", "j s o n"),
    "yaml": ("yamel",),
    "sql": ("sequel", "s q l"),
    "cuda": ("koo da",),
    "pytorch": ("pie torch",),
    "hama": ("ha ma",),
    "zig": ("zig",),
    "rust": ("rust",),
    "rope": ("rope",),
}

_FALLBACK_RULES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("tion", ("ʃ", "ə", "n")),
    ("sion", ("ʒ", "ə", "n")),
    ("tious", ("ʃ", "ə", "s")),
    ("cious", ("ʃ", "ə", "s")),
    ("ough", ("oʊ",)),
    ("igh", ("aɪ",)),
    ("tch", ("t͡ʃ",)),
    ("dge", ("d͡ʒ",)),
    ("sch", ("ʃ",)),
    ("thr", ("θ", "ɹ")),
    ("ch", ("t͡ʃ",)),
    ("sh", ("ʃ",)),
    ("th", ("θ",)),
    ("ph", ("f",)),
    ("wh", ("w",)),
    ("ng", ("ŋ",)),
    ("nk", ("ŋ", "k")),
    ("ck", ("k",)),
    ("qu", ("k", "w")),
    ("kn", ("n",)),
    ("wr", ("ɹ",)),
    ("ee", ("i",)),
    ("ea", ("i",)),
    ("oo", ("u",)),
    ("ou", ("aʊ",)),
    ("ow", ("oʊ",)),
    ("oi", ("ɔɪ",)),
    ("oy", ("ɔɪ",)),
    ("ai", ("eɪ",)),
    ("ay", ("eɪ",)),
    ("au", ("ɔ",)),
    ("aw", ("ɔ",)),
    ("ei", ("eɪ",)),
    ("ie", ("i",)),
    ("oa", ("oʊ",)),
    ("er", ("ɝ",)),
    ("ir", ("ɝ",)),
    ("ur", ("ɝ",)),
    ("ar", ("ɑ", "ɹ")),
    ("or", ("ɔ", "ɹ")),
)

_SINGLE_CHAR_MAP: Dict[str, Tuple[str, ...]] = {
    "a": ("æ",), "b": ("b",), "c": ("k",), "d": ("d",), "e": ("ɛ",),
    "f": ("f",), "g": ("g",), "h": ("h",), "i": ("ɪ",), "j": ("d͡ʒ",),
    "k": ("k",), "l": ("l",), "m": ("m",), "n": ("n",), "o": ("ɑ",),
    "p": ("p",), "q": ("k",), "r": ("ɹ",), "s": ("s",), "t": ("t",),
    "u": ("ʌ",), "v": ("v",), "w": ("w",), "x": ("k", "s"), "y": ("j",),
    "z": ("z",),
}

_ONES = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
)
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")


def _int_to_words(n: int) -> str:
    if n < 0:
        return "minus " + _int_to_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        t, r = divmod(n, 10)
        return _TENS[t] if r == 0 else f"{_TENS[t]} {_ONES[r]}"
    if n < 1000:
        h, r = divmod(n, 100)
        return f"{_ONES[h]} hundred" if r == 0 else f"{_ONES[h]} hundred {_int_to_words(r)}"
    if 1100 <= n <= 2099 and n % 100 != 0:
        hi, lo = divmod(n, 100)
        return f"{_int_to_words(hi)} oh {_ONES[lo]}" if lo < 10 else f"{_int_to_words(hi)} {_int_to_words(lo)}"
    for scale, name in ((1_000_000_000, "billion"), (1_000_000, "million"), (1_000, "thousand")):
        if n >= scale:
            q, r = divmod(n, scale)
            left = f"{_int_to_words(q)} {name}"
            return left if r == 0 else f"{left} {_int_to_words(r)}"
    return " ".join(_ONES[int(ch)] for ch in str(n))


def _verbalize_number(s: str) -> str:
    clean = s.replace(",", "")
    if "." in clean:
        whole, frac = clean.split(".", 1)
        w = _int_to_words(int(whole)) if whole.isdigit() else ""
        f = " ".join(_ONES[int(c)] for c in frac if c.isdigit())
        return f"{w} point {f}".strip()
    if not clean.isdigit():
        return clean
    if len(clean) > 10:
        return " ".join(_ONES[int(c)] for c in clean)
    return _int_to_words(int(clean))


_NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
_APOS_MAP = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'", "`": "'",
    "\u201c": " ", "\u201d": " ", "\u2013": " ", "\u2014": " ", "-": " ",
    "_": " ", "/": " ", "&": " and ",
})
_NON_EN_RE = re.compile(r"[^a-z' ]+")


def normalize_english_text(text: str) -> str:
    if not text:
        return ""
    s = unicodedata.normalize("NFKC", str(text)).translate(_APOS_MAP)
    s = _NUM_RE.sub(lambda m: f" {_verbalize_number(m.group(0))} ", s)
    s = _NON_EN_RE.sub(" ", s.lower())
    out: List[str] = []
    for tok in s.strip().split():
        cleaned = tok.strip("'")
        if not cleaned:
            continue
        out.append(tok if tok in ENGLISH_OVERRIDES else cleaned)
    return " ".join(out)


def fallback_en_g2p(word: str) -> List[str]:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return []
    out: List[str] = []
    i = 0
    n = len(w)
    while i < n:
        matched = False
        for pat, phones in _FALLBACK_RULES:
            if w.startswith(pat, i):
                out.extend(phones)
                i += len(pat)
                matched = True
                break
        if matched:
            continue
        ch = w[i]
        if ch == "e" and i == n - 1 and n > 2 and w[i - 1] not in "aeiou":
            i += 1
            continue
        if ch == "c" and i + 1 < n and w[i + 1] in "eiy":
            out.append("s")
        elif ch == "g" and i + 1 < n and w[i + 1] in "eiy":
            out.append("d͡ʒ")
        elif ch == "y" and i == n - 1 and n > 1:
            out.append("i")
        elif ch in _SINGLE_CHAR_MAP:
            if i + 1 < n and w[i + 1] == ch and ch not in "aeiou":
                i += 1
            out.extend(_SINGLE_CHAR_MAP[ch])
        i += 1
    return out


@dataclass
class HotwordTerm:
    text: str
    canonical: Optional[str] = None
    pronunciations: Optional[Sequence[str | Sequence[str]]] = None


@dataclass
class HotwordMatch:
    term: str
    matched_text: str
    matched_ipa: str
    term_ipa: str
    start_word: int
    end_word: int
    start_ms: float
    end_ms: float
    similarity: float
    acoustic_delta: float


class CompactWordBigramLM:
    """Self-contained quantized Word-Level Bigram LM + embedded 10k Clean-IPA lexicon (`HWM2`)."""

    MAGIC = b"HWM2"
    BOS_ID = 0xFFFF
    OOV_ID = 0xFFFE

    def __init__(
        self,
        words: List[str],
        unigram_logp: np.ndarray,
        bigrams: Dict[int, float],
        word_ipa_ids: Optional[List[List[int]]] = None,
        backoff_log: float = math.log(0.4),
        oov_logp: float = -13.5,
    ):
        self.words = words
        self.word2id: Dict[str, int] = {w: i for i, w in enumerate(words)}
        self.unigram_logp = unigram_logp
        self.bigrams = bigrams
        self.word_ipa_ids: List[List[int]] = word_ipa_ids if word_ipa_ids is not None else [[] for _ in words]
        self.backoff_log = float(backoff_log)
        self.oov_logp = float(oov_logp)
        self._ipa_text_cache: Dict[Tuple[int, str], List[int]] = {}

    @classmethod
    def from_bytes(cls, data: bytes | bytearray | memoryview) -> "CompactWordBigramLM":
        buf = bytes(data)
        magic = buf[:4]
        if magic == b"HWM2":
            _, vocab_size, vocab_len, n_bi, ipa_len, backoff_log, oov_logp = struct.unpack_from("<4sHIIIff", buf, 0)
            off = 26
        elif magic == b"HWM1":
            _, vocab_size, vocab_len, n_bi, backoff_log, oov_logp = struct.unpack_from("<4sHIIff", buf, 0)
            ipa_len = 0
            off = 22
        else:
            raise ValueError(f"Invalid CompactWordBigramLM magic: {magic!r}")

        vocab_str = buf[off : off + vocab_len].decode("utf-8")
        words = vocab_str.split("\n") if vocab_str else []
        off += vocab_len

        uni_raw = np.frombuffer(buf, dtype=np.uint8, count=vocab_size, offset=off)
        unigram_logp = (uni_raw.astype(np.float32) / 255.0) * 14.0 - 14.0
        off += vocab_size

        bigrams: Dict[int, float] = {}
        for i in range(n_bi):
            bkey, q = struct.unpack_from("<IB", buf, off + i * 5)
            bigrams[bkey] = (q / 255.0) * 12.0 - 12.0
        off += n_bi * 5

        word_ipa_ids: List[List[int]] = []
        if ipa_len > 0:
            end_ipa = off + ipa_len
            for _ in range(vocab_size):
                if off >= end_ipa:
                    word_ipa_ids.append([])
                    continue
                ln = buf[off]
                off += 1
                word_ipa_ids.append(list(buf[off : off + ln]))
                off += ln
        else:
            word_ipa_ids = [[] for _ in range(vocab_size)]

        return cls(
            words=words,
            unigram_logp=unigram_logp,
            bigrams=bigrams,
            word_ipa_ids=word_ipa_ids,
            backoff_log=backoff_log,
            oov_logp=oov_logp,
        )

    def score_word(self, prev_wid: int, word: str) -> Tuple[float, int, bool]:
        wid = self.word2id.get(word, -1)
        if wid < 0:
            return self.oov_logp, self.OOV_ID, False
        if prev_wid != self.OOV_ID:
            hit = self.bigrams.get((prev_wid << 16) | wid)
            if hit is not None:
                return hit, wid, True
        return self.backoff_log + float(self.unigram_logp[wid]), wid, True

    def word_to_ipa_ids(
        self,
        word: str,
        phone_to_id: Mapping[str, int] = DEFAULT_PHONE_TO_ID,
    ) -> List[int]:
        w = word.lower()
        wid = self.word2id.get(w, -1)
        if 0 <= wid < len(self.word_ipa_ids) and self.word_ipa_ids[wid]:
            return list(self.word_ipa_ids[wid])
        ov = ENGLISH_OVERRIDES.get(w)
        if ov is not None:
            return [phone_to_id[p] for p in ov if p in phone_to_id]
        for suf, add_phones in (("ing", ("ɪ", "ŋ")), ("ed", ("d",)), ("s", ("s",))):
            if len(w) > len(suf) + 2 and w.endswith(suf):
                stem = w[: -len(suf)]
                swid = self.word2id.get(stem, -1)
                if 0 <= swid < len(self.word_ipa_ids) and self.word_ipa_ids[swid]:
                    return list(self.word_ipa_ids[swid]) + [phone_to_id[p] for p in add_phones if p in phone_to_id]
        return [phone_to_id[p] for p in fallback_en_g2p(w) if p in phone_to_id]

    def text_to_ipa_ids(
        self,
        text: str,
        wb_id: int = 43,
        phone_to_id: Mapping[str, int] = DEFAULT_PHONE_TO_ID,
    ) -> List[int]:
        key = (wb_id, text)
        hit = self._ipa_text_cache.get(key)
        if hit is not None:
            return hit
        norm = normalize_english_text(text)
        out: List[int] = []
        first = True
        for w in norm.split():
            pids = self.word_to_ipa_ids(w, phone_to_id)
            if not pids:
                continue
            if not first and wb_id >= 0:
                out.append(wb_id)
            out.extend(pids)
            first = False
        if len(self._ipa_text_cache) > 20_000:
            self._ipa_text_cache.clear()
        self._ipa_text_cache[key] = out
        return out


def text_to_ipa_ids_standalone(
    text: str,
    wb_id: int = 43,
    phone_to_id: Mapping[str, int] = DEFAULT_PHONE_TO_ID,
    word_lm: Optional[CompactWordBigramLM] = None,
) -> List[int]:
    if word_lm is not None:
        return word_lm.text_to_ipa_ids(text, wb_id=wb_id, phone_to_id=phone_to_id)
    norm = normalize_english_text(text)
    out: List[int] = []
    first = True
    for w in norm.split():
        phones = ENGLISH_OVERRIDES.get(w) or fallback_en_g2p(w)
        pids = [phone_to_id[p] for p in phones if p in phone_to_id]
        if not pids:
            continue
        if not first and wb_id >= 0:
            out.append(wb_id)
        out.extend(pids)
        first = False
    return out


def _log_add(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def ctc_word_beam_nbest(
    log_probs: np.ndarray,
    blank_id: int,
    text_tokens: Sequence[str],
    *,
    word_lm: Optional[CompactWordBigramLM] = None,
    lm_weight: float = 0.15,
    word_bonus: float = 0.9,
    oov_penalty: float = 0.0,
    beam_size: int = 12,
    topk_tokens: int = 8,
    blank_skip_prob: float = 0.97,
) -> List[Tuple[str, List[int], Tuple[Tuple[int, int, int, float], ...], float, float]]:
    """Blank-skipping BPE CTC prefix beam search with word-boundary bigram scoring and span tracking."""
    if log_probs.size == 0:
        return [("", [], (), 0.0, 0.0)]
    T, V = int(log_probs.shape[0]), int(log_probs.shape[1])
    k = min(topk_tokens, V)
    blank_skip_lp = math.log(blank_skip_prob)
    bos = CompactWordBigramLM.BOS_ID

    n_tok = len(text_tokens)
    starts_word = [False] * n_tok
    clean_piece = [""] * n_tok
    for i, raw in enumerate(text_tokens):
        if not raw or raw in ("<blank>", "<pad>", "<unk>", "<s>", "</s>"):
            continue
        if raw.startswith("▁") or raw.startswith("Ġ") or raw == " ":
            starts_word[i] = True
            clean_piece[i] = raw.replace("▁", "").replace("Ġ", "").strip().lower()
        else:
            clean_piece[i] = raw.lower()

    def _score_finish(lms: float, prev_wid: int, cur_w: str) -> Tuple[float, int]:
        if not cur_w or word_lm is None:
            return lms, prev_wid
        wlp, wid, is_iv = word_lm.score_word(prev_wid, cur_w)
        bonus = word_bonus if is_iv else (word_bonus - oov_penalty)
        return lms + lm_weight * wlp + bonus, wid

    # prefix -> (pb, pnb, spans, lms, pwid, cur_word)
    beams: Dict[Tuple[int, ...], Tuple[float, float, Tuple[Tuple[int, int, int, float], ...], float, int, str]] = {
        (): (0.0, -math.inf, (), 0.0, bos, ""),
    }

    for t in range(T):
        row = log_probs[t]
        lp_blank = float(row[blank_id])
        if lp_blank >= blank_skip_lp:
            beams = {
                pref: (_log_add(pb, pnb) + lp_blank, -math.inf, spans, lms, pwid, cw)
                for pref, (pb, pnb, spans, lms, pwid, cw) in beams.items()
            }
            continue

        cand_ids = np.argpartition(row, -k)[-k:]
        next_beams: Dict[Tuple[int, ...], Tuple[float, float, Tuple[Tuple[int, int, int, float], ...], float, int, str]] = {}

        def _merge(
            pref: Tuple[int, ...],
            add_pb: float,
            add_pnb: float,
            spans: Tuple[Tuple[int, int, int, float], ...],
            lms: float,
            pwid: int,
            cw: str,
        ) -> None:
            cur = next_beams.get(pref)
            if cur is None:
                next_beams[pref] = (add_pb, add_pnb, spans, lms, pwid, cw)
            else:
                best_spans = spans if _log_add(add_pb, add_pnb) > _log_add(cur[0], cur[1]) else cur[2]
                next_beams[pref] = (_log_add(cur[0], add_pb), _log_add(cur[1], add_pnb), best_spans, cur[3], cur[4], cur[5])

        for pref, (pb, pnb, spans, lms, pwid, cw) in beams.items():
            p_tot = _log_add(pb, pnb)
            _merge(pref, p_tot + lp_blank, -math.inf, spans, lms, pwid, cw)
            last_tok = pref[-1] if pref else -1

            for cid_np in cand_ids:
                c = int(cid_np)
                if c == blank_id:
                    continue
                lp_c = float(row[c])

                def _extend(ac_lp: float) -> None:
                    if c < n_tok and starts_word[c]:
                        new_lms, new_pwid = _score_finish(lms, pwid, cw)
                        new_cw = clean_piece[c]
                    elif c < n_tok:
                        new_lms, new_pwid = lms, pwid
                        new_cw = cw + clean_piece[c]
                    else:
                        new_lms, new_pwid, new_cw = lms, pwid, cw
                    _merge(pref + (c,), -math.inf, ac_lp, spans + ((c, t, t + 1, lp_c),), new_lms, new_pwid, new_cw)

                if c == last_tok:
                    if pnb > -math.inf:
                        lt, ls, _, lpk = spans[-1]
                        upd = spans[:-1] + ((lt, ls, t + 1, max(lpk, lp_c)),)
                        _merge(pref, -math.inf, pnb + lp_c, upd, lms, pwid, cw)
                    if pb > -math.inf:
                        _extend(pb + lp_c)
                else:
                    _extend(p_tot + lp_c)

        if len(next_beams) > beam_size:
            ranked = sorted(
                next_beams.items(),
                key=lambda kv: _log_add(kv[1][0], kv[1][1]) + kv[1][3],
                reverse=True,
            )[:beam_size]
            beams = dict(ranked)
        else:
            beams = next_beams

    by_text: Dict[str, Tuple[List[int], Tuple[Tuple[int, int, int, float], ...], float, float]] = {}
    for pref, (pb, pnb, spans, lms, pwid, cw) in beams.items():
        ac = _log_add(pb, pnb)
        fin_lms, _ = _score_finish(lms, pwid, cw)
        raw_pieces = [text_tokens[i] for i in pref if 0 <= i < n_tok]
        txt = " ".join("".join(raw_pieces).replace("▁", " ").replace("Ġ", " ").lower().split())
        prev = by_text.get(txt)
        if prev is None or (ac + fin_lms) > (prev[2] + prev[3]):
            by_text[txt] = (list(pref), spans, ac, fin_lms)

    out = [(txt, ids, sp, ac, lms) for txt, (ids, sp, ac, lms) in by_text.items()]
    out.sort(key=lambda item: item[3] + item[4], reverse=True)
    return out


def ctc_forward_log_prob(
    log_probs: np.ndarray,
    targets: Sequence[int],
    blank_id: int,
) -> float:
    T = int(log_probs.shape[0])
    L = len(targets)
    if T <= 0:
        return 0.0 if L == 0 else -1e9
    if L == 0:
        return float(np.sum(log_probs[:, blank_id]))
    if L > T:
        return -1e9

    S = 2 * L + 1
    ext = np.full(S, blank_id, dtype=np.int32)
    ext[1::2] = np.asarray(targets, dtype=np.int32)

    can_skip = np.zeros(S, dtype=bool)
    for s in range(3, S, 2):
        if ext[s] != ext[s - 2]:
            can_skip[s] = True

    neg_inf = -1e30
    alpha = np.full(S, neg_inf, dtype=np.float64)
    alpha[0] = float(log_probs[0, blank_id])
    alpha[1] = float(log_probs[0, ext[1]])

    idx_skip = np.where(can_skip)[0]
    a_shift1 = np.empty(S, dtype=np.float64)
    a_shift1[0] = neg_inf
    for t in range(1, T):
        emit = log_probs[t, ext]
        a_shift1[1:] = alpha[:-1]
        prev = np.logaddexp(alpha, a_shift1)
        if idx_skip.size > 0:
            prev[idx_skip] = np.logaddexp(prev[idx_skip], alpha[idx_skip - 2])
        alpha = prev + emit

    return float(np.logaddexp(alpha[S - 1], alpha[S - 2]))


def rescore_candidates_with_ipa(
    candidates: Sequence[Tuple[str, List[int], Tuple[Tuple[int, int, int, float], ...], float, float]],
    phoneme_log_probs: np.ndarray,
    ph_blank_id: int,
    ph_wb_id: int,
    phone_to_id: Mapping[str, int],
    word_lm: Optional[CompactWordBigramLM] = None,
    *,
    ipa_weight: float = 0.80,
) -> Tuple[str, List[int], Tuple[Tuple[int, int, int, float], ...]]:
    if not candidates:
        return "", [], ()
    if len(candidates) == 1 or ipa_weight <= 0.0 or phoneme_log_probs.shape[0] <= 0:
        return candidates[0][0], candidates[0][1], candidates[0][2]

    best = candidates[0]
    best_tot = -math.inf
    for cand in candidates:
        txt, _ids, _sp, ac, lms = cand
        ipa_ids = text_to_ipa_ids_standalone(txt, wb_id=ph_wb_id, phone_to_id=phone_to_id, word_lm=word_lm)
        ipa_lp = ctc_forward_log_prob(phoneme_log_probs, ipa_ids, ph_blank_id)
        tot = ac + lms + ipa_weight * ipa_lp
        if tot > best_tot:
            best_tot = tot
            best = cand
    return best[0], best[1], best[2]


# ── 40ms Clean-IPA Acoustic Hotword Snapping ──────────────────────────────────────────────

_NEAR_PHONE_GROUPS = (
    ("ə", "ɪ", "ʌ", "ɛ", "e"),
    ("ɑ", "ɔ", "æ"),
    ("i", "ɪ", "ɪə"),
    ("u", "ʊ"),
    ("oʊ", "ɔ", "ɑ"),
    ("eɪ", "ɛ", "e", "eə"),
    ("aɪ", "ɑ", "æ"),
    ("s", "z"),
    ("t", "d"),
    ("p", "b"),
    ("k", "g"),
    ("f", "v", "θ"),
    ("θ", "ð", "d", "t"),
    ("ʃ", "ʒ", "t͡ʃ", "d͡ʒ"),
    ("n", "ŋ", "m"),
    ("ɹ", "ɝ", "l"),
)
_NEAR_PAIRS = frozenset(
    (a, b) for grp in _NEAR_PHONE_GROUPS for a in grp for b in grp if a != b
)


def weighted_phone_distance(a: Sequence[str], b: Sequence[str]) -> float:
    m, n = len(a), len(b)
    if m == 0:
        return float(n)
    if n == 0:
        return float(m)
    prev = [float(j) for j in range(n + 1)]
    curr = [0.0] * (n + 1)
    for i in range(1, m + 1):
        curr[0] = float(i)
        ai = a[i - 1]
        for j in range(1, n + 1):
            bj = b[j - 1]
            sub_cost = 0.0 if ai == bj else (0.4 if (ai, bj) in _NEAR_PAIRS else 1.0)
            curr[j] = min(prev[j] + 1.0, curr[j - 1] + 1.0, prev[j - 1] + sub_cost)
        prev, curr = curr, prev
    return prev[n]


def _number_spoken_variants(num_str: str) -> List[str]:
    clean = num_str.replace(",", "")
    out = [_verbalize_number(clean)]
    if re.fullmatch(r"\d{3}", clean) and clean[0] != "0":
        h = int(clean[0])
        rest = int(clean[1:])
        alt = f"{_ONES[h]} {_int_to_words(rest)}" if rest >= 10 else (f"{_ONES[h]} oh {_ONES[rest]}" if rest > 0 else "")
        if alt and alt not in out:
            out.append(alt)
    return out


def _expand_token_variants(raw_tok: str) -> List[str]:
    clean = re.sub(r"^[^a-zA-Z0-9.]+|[^a-zA-Z0-9.]+$", "", raw_tok)
    if not clean:
        return []
    low = clean.lower()
    if low in _TECH_SPELLED_VARIANTS:
        return list(_TECH_SPELLED_VARIANTS[low])
    if re.fullmatch(r"\d[\d,]*(?:\.\d+)?", clean):
        return _number_spoken_variants(clean)

    split = re.sub(r"([a-z])([A-Z])", r"\1 \2", clean)
    split = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", split)
    split = re.sub(r"([a-zA-Z])(\d)", r"\1 \2", split)
    split = re.sub(r"(\d)([a-zA-Z])", r"\1 \2", split)
    parts = [p for p in re.split(r"[\s\-_/]+", split) if p]
    if len(parts) > 1:
        combos = [""]
        for part in parts:
            pvars = _expand_token_variants(part)[:2]
            combos = [f"{c} {pv}".strip() for c in combos for pv in pvars][:4]
        return combos
    if re.fullmatch(r"[A-Z]{2,5}", clean):
        spelled = " ".join(low)
        return [spelled, low] if any(ch in "AEIOU" for ch in clean) else [spelled]
    return [low]


def compile_hotwords(
    hotwords: Sequence[str | HotwordTerm | Mapping[str, Any]],
    phone_to_id: Mapping[str, int],
    id_to_phone: Sequence[str],
    word_lm: Optional[CompactWordBigramLM] = None,
) -> List[Tuple[str, List[List[str]], List[List[int]]]]:
    compiled: List[Tuple[str, List[List[str]], List[List[int]]]] = []
    for raw in hotwords:
        if isinstance(raw, str):
            text, canonical, prons = raw, raw.strip(), None
        elif isinstance(raw, HotwordTerm):
            text = raw.text
            canonical = (raw.canonical or raw.text).strip()
            prons = raw.pronunciations
        else:
            text = str(raw.get("text", ""))
            canonical = str(raw.get("canonical") or text).strip()
            prons = raw.get("pronunciations")
        if not canonical:
            continue

        seq_map: Dict[str, Tuple[List[str], List[int]]] = {}

        def _add_phones(phones: Sequence[str]) -> None:
            ids = [phone_to_id[p] for p in phones if p in phone_to_id]
            if not ids:
                return
            phs = [id_to_phone[i] for i in ids if 0 <= i < len(id_to_phone)]
            if phs:
                seq_map.setdefault(" ".join(phs), (phs, ids))

        def _add_phrase(phrase: str) -> None:
            toks = phrase.strip().split()
            variants: List[List[str]] = [[]]
            for tok in toks:
                low = re.sub(r"^[^a-z0-9.]+|[^a-z0-9.]+$", "", tok.lower())
                if len(low) == 1 and low in _LETTER_IPA and len(toks) >= 2:
                    variants = [v + list(_LETTER_IPA[low]) for v in variants]
                    continue
                spoken_list = _expand_token_variants(tok)[:3]
                nxt: List[List[str]] = []
                for sp in spoken_list:
                    sp_toks = sp.split()
                    sp_phones: List[str] = []
                    for st in sp_toks:
                        if len(st) == 1 and st in _LETTER_IPA and ((len(sp_toks) >= 2 and st not in ("a", "i")) or re.fullmatch(r"[A-Z]{2,5}", tok)):
                            sp_phones.extend(_LETTER_IPA[st])
                        else:
                            ids = text_to_ipa_ids_standalone(st, wb_id=-1, phone_to_id=phone_to_id, word_lm=word_lm)
                            sp_phones.extend(id_to_phone[i] for i in ids if 0 <= i < len(id_to_phone))
                    if sp_phones:
                        for v in variants:
                            nxt.append(v + sp_phones)
                if nxt:
                    variants = nxt[:6]
            for v in variants:
                _add_phones(v)

        if prons:
            for pron in prons:
                toks = pron.split() if isinstance(pron, str) else list(pron)
                if toks and all(t in phone_to_id for t in toks):
                    _add_phones(toks)
                else:
                    _add_phrase(" ".join(toks))
        else:
            _add_phrase(text)
            stripped = text.strip()
            if re.fullmatch(r"[A-Z]{2,5}", stripped):
                _add_phones([p for ch in stripped.lower() for p in _LETTER_IPA.get(ch, ())])

        if seq_map:
            vals = list(seq_map.values())
            compiled.append((canonical, [v[0] for v in vals], [v[1] for v in vals]))
    return compiled


def snap_hotwords_with_ipa(
    words: Sequence[Any],
    phoneme_spans: Sequence[Any],
    phoneme_log_probs: Optional[np.ndarray],
    ph_frame_ms: float,
    ph_blank_id: int,
    phone_to_id: Mapping[str, int],
    id_to_phone: Sequence[str],
    hotwords: Sequence[str | HotwordTerm | Mapping[str, Any]],
    word_lm: Optional[CompactWordBigramLM] = None,
    *,
    min_similarity: Optional[float] = None,
    max_span_words: int = 6,
) -> Tuple[str, List[Any], List[HotwordMatch]]:
    if not words or not hotwords:
        return " ".join(w.word for w in words), list(words), []

    compiled = compile_hotwords(hotwords, phone_to_id, id_to_phone, word_lm)
    if not compiled:
        return " ".join(w.word for w in words), list(words), []

    T_ph = int(phoneme_log_probs.shape[0]) if phoneme_log_probs is not None else 0
    hits: List[Tuple[float, int, int, str, str, str, str, float, float]] = []

    for i in range(len(words)):
        max_j = min(len(words) - 1, i + max(1, max_span_words) - 1)
        for j in range(i, max_j + 1):
            start_ms = float(words[i].start_ms)
            end_ms = float(words[j].end_ms)
            matched_text = " ".join(w.word for w in words[i : j + 1])

            obs_phones = [
                ps.phoneme
                for ps in phoneme_spans
                if (start_ms - 45.0) <= 0.5 * (ps.start_ms + ps.end_ms) <= (end_ms + 45.0)
            ]
            text_ipa_ids = text_to_ipa_ids_standalone(matched_text, wb_id=-1, phone_to_id=phone_to_id, word_lm=word_lm)
            text_phones = [id_to_phone[idx] for idx in text_ipa_ids if 0 <= idx < len(id_to_phone)]
            cmp_phones = obs_phones if obs_phones else text_phones
            if not cmp_phones:
                continue

            for canonical, phone_seqs, id_seqs in compiled:
                if matched_text == canonical:
                    continue
                best_sim = -1.0
                best_idx = -1
                for v, target_phones in enumerate(phone_seqs):
                    max_len = max(len(cmp_phones), len(target_phones))
                    if max_len == 0:
                        continue
                    if abs(len(cmp_phones) - len(target_phones)) > math.ceil(max_len * 0.42) + 1:
                        continue
                    dist_obs = weighted_phone_distance(cmp_phones, target_phones)
                    sim = 1.0 - dist_obs / max_len
                    if text_phones and obs_phones:
                        dist_txt = weighted_phone_distance(text_phones, target_phones)
                        sim_txt = 1.0 - dist_txt / max(len(text_phones), len(target_phones))
                        sim = max(sim, 0.7 * sim + 0.3 * sim_txt)
                    if sim > best_sim:
                        best_sim = sim
                        best_idx = v

                if best_idx < 0:
                    continue
                target_phones = phone_seqs[best_idx]
                target_ids = id_seqs[best_idx]
                thr = (
                    min_similarity
                    if min_similarity is not None
                    else (0.82 if len(target_phones) <= 3 else (0.72 if len(target_phones) <= 5 else 0.65))
                )
                if best_sim < thr:
                    continue

                acoustic_delta = 0.0
                if phoneme_log_probs is not None and T_ph > 0 and ph_frame_ms > 0:
                    f0 = max(0, int(math.floor((start_ms - 60.0) / ph_frame_ms)))
                    f1 = min(T_ph, int(math.ceil((end_ms + 60.0) / ph_frame_ms)))
                    if f1 > f0 and len(target_ids) <= (f1 - f0):
                        ph_slice = phoneme_log_probs[f0:f1]
                        hw_lp = ctc_forward_log_prob(ph_slice, target_ids, ph_blank_id)
                        orig_lp = (
                            ctc_forward_log_prob(ph_slice, text_ipa_ids, ph_blank_id)
                            if (text_ipa_ids and len(text_ipa_ids) <= (f1 - f0))
                            else hw_lp
                        )
                        acoustic_delta = hw_lp - orig_lp
                        if acoustic_delta < -max(4.0, 1.0 * len(target_ids)) and best_sim < 0.92:
                            continue

                clamped_ac = max(-5.0, min(5.0, acoustic_delta))
                rank_score = best_sim + 0.03 * min(len(target_phones), 12) + 0.015 * clamped_ac
                hits.append((
                    rank_score, i, j, canonical, matched_text,
                    " ".join(cmp_phones), " ".join(target_phones),
                    round(best_sim, 3), round(acoustic_delta, 2),
                ))

    if not hits:
        return " ".join(w.word for w in words), list(words), []

    hits.sort(key=lambda h: (h[0], h[2] - h[1]), reverse=True)
    used = [False] * len(words)
    chosen = []
    for h in hits:
        if any(used[k] for k in range(h[1], h[2] + 1)):
            continue
        for k in range(h[1], h[2] + 1):
            used[k] = True
        chosen.append(h)
    chosen.sort(key=lambda h: h[1])

    word_cls = type(words[0])
    out_words: List[Any] = []
    matches: List[HotwordMatch] = []
    cursor = 0
    for _score, s_i, e_i, canonical, m_txt, m_ipa, t_ipa, sim, ac_d in chosen:
        while cursor < s_i:
            out_words.append(words[cursor])
            cursor += 1
        first, last = words[s_i], words[e_i]
        avg_conf = sum(words[k].confidence for k in range(s_i, e_i + 1)) / (e_i - s_i + 1)
        out_words.append(word_cls(
            word=canonical,
            start_ms=first.start_ms,
            end_ms=last.end_ms,
            confidence=round(avg_conf, 4),
        ))
        matches.append(HotwordMatch(
            term=canonical,
            matched_text=m_txt,
            matched_ipa=m_ipa,
            term_ipa=t_ipa,
            start_word=s_i,
            end_word=e_i,
            start_ms=first.start_ms,
            end_ms=last.end_ms,
            similarity=sim,
            acoustic_delta=ac_d,
        ))
        cursor = e_i + 1
    while cursor < len(words):
        out_words.append(words[cursor])
        cursor += 1

    return " ".join(w.word for w in out_words), out_words, matches
