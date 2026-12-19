# Changelog

## v1.10.0 - 2026-12-20

- Added lazy `<5 MB` (`tiny`) and `<10 MB` (`base`) speech-to-text model tiers sharing the bundled `50k` `HWM2` rescorer and Zig/WASM engine:
  - **Bundled `tiny` model (`asr_v4_tiny_int4.hama`, `4.43 MiB` `Q4_G32` INT4):** `6.02%` greedy / `5.15%` LibriSpeech clean WER with rescoring, `2.57%` PER, `~45× RT` on 1 CPU thread.
  - **Default `base` model (`asr_v4_int4.hama`, `8.60 MiB` `Q4_G32` INT4):** `4.71%` greedy / `3.90%` LibriSpeech clean WER with rescoring, `1.98%` PER.
  - **Python:** `hama.transcribe(audio, size="tiny" | "base")` and `ASRV4Model(size="tiny" | "base")` load only the requested weight file into RAM.
  - **TypeScript (`hama-js`):** `createASRV4({ size: "tiny" | "base" })` in Node/Bun, plus dedicated tree-shakeable subpath exports **`hama-js/asr/tiny`**, **`hama-js/asr/tiny/browser`**, **`hama-js/asr/base`**, and **`hama-js/asr/base/browser`**. Each browser subpath resolves only its own `.hama` file via static `new URL(..., import.meta.url)` so bundlers never emit or fetch the other tier.
- Removed legacy `p2g.hama` (`14.6 MB`) and `asr_waveform.hama` (`4.7 MB`) from the shipped Python wheel and npm package (`-19.3 MB` savings, bringing the wheel down to `~19 MiB` even with both `tiny` and `base` models included). `ASRModel`, `P2GModel`, `ASRNodeModel`, `P2GNodeModel`, `ASRBrowserModel`, and `P2GBrowserModel` remain available when passed an explicit `model_path` / `modelPath` / `modelUrl`.

## v1.9.0 - 2026-12-19

- Upgraded the bundled **Tiny-ASR v4 Dual-Head** model from `E015` (4.68 MB INT8) to **`E022` (`asr_v4_int4.hama`, 8.60 MiB `Q4_G32` INT4)** — a 4-loop (`18` effective-layer, `d=384`) Looped Conformer with per-loop FiLM, LoRA, acoustic anchor gating, and multi-scale convolutions, trained on `11,409h` of permissive audio with dual-teacher ensemble distillation (`parakeet-ctc-1.1b` + `0.6b`).
  - **LibriSpeech Clean WER:** **`3.90%`** with bundled `50k` `HWM2` rescoring (`4.71%` greedy INT4 with **0.00% 4-bit PTQ drop**), down from `9.82%` in `v1.8.0`.
  - **LibriSpeech Other WER:** **`8.89%`** (`10.21%` greedy) | **AMI Meetings WER:** **`16.20%`** (`18.28%` greedy) | **8-Domain Macro WER:** **`13.76%`** | **LS-Clean IPA PER:** **`1.98%`**.
- Upgraded the bundled `HWM2` rescorer from `10k` words / `25k` bigrams (`en_word_10k_ipa_2gram.hwm`) to **`en_word_50k_ipa_2gram.hwm`** (`1.52 MiB` / `823 KB` gzip: `50k` English words, `150k` bigrams, and embedded `50k` Clean-IPA pronunciation lexicon). Old `E015` and `10k` assets are removed from the packages.
- Zero breaking changes: existing `ASRV4Model`, `hama.transcribe`, `createASRV4`, G2P, v3 phoneme ASR, and P2G APIs remain unchanged, and the `v1.8.0` Zig native libraries and `hama.wasm` run `E022` `Q4_G32` looped inference with bit-exact Python ↔ WASM parity.

## v1.8.0 - 2026-12-04

- Added self-contained **Tiny-ASR v4 Dual-Head** inference (`ASRV4Model`, Python `hama.transcribe(...)`, Node/Bun `createASRV4()`, Browser `ASRV4Model.fromBytes(...)`) powered by the bundled **`E015` 4.68 MB INT8** 40 ms (`4×` stride) model (`11.41%` greedy / **`9.82%` LS-Clean WER** with rescoring, **`4.24%` PER**).
- Added **HAMAPK v3** support in the Zig engine (`zig/src/pkg.zig`, `matmul.zig`, `asr_v4.zig`): fused packed `INT8` & group-wise `Q4_G32` 4-bit SIMD128 matmul kernels (zero FP32 weight expansion in RAM, ~3×–5× lower memory footprint, `~98× RT` native / `~84× RT` WASM), looped Conformer layers (`loop_lora`, `loop_anchor_gate`), and multi-scale convolutions.
- Ported the **278 KB (`147 KB` gzip) `HWM2` Word-2g + Dual-Head Clean-IPA CTC Cross-Rescoring** engine (`CompactWordBigramLM`, span-preserving word-boundary beam search, exact CTC forward IPA rescoring) with zero external dependencies in both Python and TypeScript.
- Added **40 ms Acoustic IPA Hotword Biasing** (`hotwords=[...]`) that snaps domain/OOV terms (`WebAssembly`, `INT8`, `SIMD`, `ONNX Runtime`, `IPA`, units/numbers, custom names) against the observed 40 ms Clean-IPA head with CTC forward posterior verification.
- Added GitHub Actions OIDC Trusted Publishing workflow (`.github/workflows/release.yml`) for zero-token PyPI + npm releases with provenance, and validated 34 Zig tests, 94 Python tests, and 93 TypeScript/WASM tests.

## v1.7.0 - 2026-07-19

- Replaced the shipped v2 phoneme ASR encoder with the v3 epoch-3 EMA Conformer from `hama-training`. The waveform ABI, 191-token vocabulary, 320-sample output-frame timing, and public APIs are unchanged.
- The v3 encoder has 2,005,535 parameters and four 144-channel Conformer blocks. Its shipped fp16 weight archive is 4,723,088 bytes. The Zig forward pass implements macaron FFNs, four-head self-attention, and GLU/depthwise-convolution modules directly for native and WASM inference.
- Updated the default ASR decode temperature from `1.0` to the benchmarked `0.95` in Python, Node, and browser runtimes; blank bias remains `-0.1`.
- Epoch-3 EMA PER is 22.08% on the 36,359-row robust test and 22.60% on the legacy 5,559-row test. The LibriSpeech slice is 14.76% (clean 10.94%, other 18.71%).
- Regenerated ASR assets, stage fixtures, native libraries, WASM, and public goldens. Validation passes 31 Zig tests, 86 Python tests, and 85 TypeScript/WASM tests.

## v1.6.0 - 2026-06-28

- Added ASR time alignment: `ASRModel.phoneme_spans(result)` (Python) and `ASRNodeModel` / `ASRBrowserModel.phonemeSpans(result)` (TypeScript), plus the standalone `ctc_phoneme_spans` / `ctcPhonemeSpans`, return approximate per-phoneme time spans (`PhonemeSpan` with start/end ms and frame indices) derived from the CTC frame alignment. CTC is peaky, so these are coarse acoustic spans; pure post-processing, no model change.
- Added P2G output→input alignment: `P2GResult.alignments` (Python `P2GAlignment{token, phoneme_index, phoneme}`, TS `{token, phonemeIndex, phoneme}`), parallel to `tokens`, mapping each generated grapheme token to the source phoneme it most attends to. Derived from the decoder's last-layer attention (captured during the cached greedy decode — no extra forward pass).
- The P2G alignment is validated against PyTorch's real `nn.MultiheadAttention` weights on a committed golden fixture, and the Python (native) and TypeScript (WASM) runtimes produce bit-identical alignments. No change to any existing output.
- Aligned Python `hama` and TypeScript `hama-js` on version `1.6.0`.

## v1.5.0 - 2026-06-27

- Added a phoneme-to-grapheme (P2G) modality: `P2GModel` (Python) and `P2GNodeModel` / `P2GBrowserModel` (TypeScript via `hama-js/p2g` and `hama-js/p2g/browser`). It turns a sequence of phoneme tokens into text.
- The model is a decoder-only PrefixLM (char-level transformer, 7.30M params) reimplemented from scratch in the Zig engine: learned positional embeddings, 4 pre-norm transformer blocks with a PrefixLM attention mask (bidirectional source prefix, causal target), tied output projection, and KV-cached greedy decode.
- No onnxruntime and no ONNX export: the weights are converted directly from the PyTorch checkpoint to a `.hama` package (`tools/convert_torch.py`). The Zig forward + decode are validated stage-by-stage against PyTorch, and reproduce the reference token ids and rendered text exactly on a committed golden corpus (`tests/fixtures/p2g_golden.json`).
- Performance: the projection/matmul kernels are now hand-vectorized with explicit SIMD, and the WASM build enables `simd128`. P2G decode is ~4x faster in the browser/Node (the dominant per-token vocab projection now runs on wasm SIMD) while `hama.wasm` stays small (~39 KB). No change to outputs — full G2P/ASR/P2G golden parity is preserved.
- Size: the shipped P2G weights (`p2g.hama`) are stored as float16, halving the model from 29 MB to 14.6 MB (the Python wheel drops from ~41 MB to ~23 MB). The engine upcasts to float32 at load and computes in float32, so the golden corpus is reproduced exactly — float16 storage passes the same token-id/text parity gate as float32.
- Aligned Python `hama` and TypeScript `hama-js` on version `1.5.0`.

## v1.4.0 - 2026-06-24

- Replaced ONNX Runtime with a self-contained inference engine written from scratch in Zig. `onnxruntime` (Python) and `onnxruntime-node` / `onnxruntime-web` (TypeScript) are no longer dependencies.
  - Python calls a native shared library (`libhama`) via `ctypes`; the wheel bundles prebuilt libraries for macOS (arm64/x86_64) and Linux (x86_64/aarch64) under `hama/_libs/<platform>/`.
  - TypeScript loads one freestanding `hama.wasm` (~31 KB, ReleaseSmall) in Node/Bun and the browser.
  - Models ship as flat `.hama` weight packages (converted from the original `.onnx` via `tools/convert_onnx.py`); the source `.onnx` files live under the top-level `assets/` and are no longer packaged.
- No behavior change: the engine reproduces the previous ONNX Runtime outputs. A committed golden corpus captured from ONNX Runtime (`tests/fixtures/`) is asserted byte-for-byte by both runtimes — G2P IPA/alignments and ASR phonemes/frames match exactly across the corpus.
- The G2P encoder, location-aware decoder, and the waveform ASR acoustic model (STFT → mel → conv backbone with squeeze-excite → transformer → CTC) are all hand-written Zig, validated stage-by-stage against ONNX Runtime intermediates.
- Aligned Python `hama` and TypeScript `hama-js` on version `1.4.0`.

## v1.3.13 - 2026-06-10

- Sped up character-span pronunciation matching by 4-40x in both runtimes. Candidate windows are now pre-screened with approximate phonemes sliced from each token's character alignments (length, q-gram, and banded edit-distance filters with slack), so the G2P model only runs on windows that plausibly match.
- Kept the exact verification path unchanged: surviving windows are still phonemized for real and verified with the same thresholds. Tokens whose pronunciations cannot be sliced reliably (spell-out mode, truncated alignments, non-compositional normalization) fall back to per-window G2P.
- Pronunciation matching now ignores literal separator tokens that some languages decode between phonemes, so they no longer inflate phoneme edit distances.
- Verified byte-identical scan/replace output on the demo example set in both runtimes before/after the change. Note: `stats` counters (window/rejection counts) reflect the new filter order and may differ from v1.3.12.
- Added Python and TypeScript coverage for sub-token latin matching through the prefilter and for the predictor-call budget.
- Aligned Python `hama` and TypeScript `hama-js` on version `1.3.13`.

## v1.3.12 - 2026-04-15

- Made character-span pronunciation matching the default in both runtimes.
- Default matching now ignores whitespace inside the candidate span and can match inside larger tokens while preserving original-input offsets and replacement behavior.
- Character-span matching now skips candidate windows and implicit term pronunciations that would exceed the G2P encoder input limit instead of silently truncating them.
- Kept explicit token-span behavior available:
  - Python: `options={"span_unit": "token"}`
  - TypeScript: `options={ spanUnit: "token" }`
- Added Python and TypeScript coverage for default matching of `성민` inside `성민님이`, whitespace-insensitive `성 민` matching, explicit token-mode boundary behavior, and overlong-input guardrails.
- Aligned Python `hama` and TypeScript `hama-js` on version `1.3.12`.

## v1.3.11 - 2026-04-15

- Added pronunciation-aware transcript correction APIs in both runtimes:
  - Python: `pronunciation_scan`, `pronunciation_replace`
  - TypeScript: `pronunciationScan`, `pronunciationReplace`
- Added deterministic token-boundary matching with original-input offsets, phoneme q-gram candidate filtering, exact edit-distance verification, and weighted non-overlap selection for replacements.
- Updated `README.md` and `llms.txt` to document the new transcript-correction surface.
- Aligned Python `hama` and TypeScript `hama-js` on version `1.3.11`.

## v1.3.10 - 2026-04-14

- Refreshed the packaged ASR waveform ONNX model in both Python and TypeScript runtimes.
- Kept the public ASR API unchanged while updating the shipped `asr_waveform_fp16.onnx` asset.
- Aligned Python `hama` and TypeScript `hama-js` on version `1.3.10`.

## v1.3.9 - 2026-03-24

- Refreshed the packaged ASR waveform ONNX model in both Python and TypeScript runtimes.
- Kept the public ASR surface unchanged while updating the shipped `asr_waveform_fp16.onnx` asset.
- Aligned Python `hama` and TypeScript `hama-js` on version `1.3.9`.

## v1.3.8 - 2026-03-19

- Exported and packaged a new G2P split ONNX model for both Python and TypeScript runtimes.
- Fixed the packaged `g2p_vocab.json` files so they now match the shipped G2P model instead of a stale vocab ordering.
- This release is primarily a packaged-asset correctness update:
  - G2P decoding output now maps token IDs through the correct vocab file
  - Python and TypeScript package versions are aligned at `1.3.8`

## v1.3.7 - 2026-03-16

- Aligned Python `hama` and TypeScript `hama-js` on version `1.3.7` for cross-runtime release parity.
- Fixed `hama-js` browser export targets:
  - `hama-js/browser`
  - `hama-js/g2p/browser`
  - `hama-js/asr/browser`
- Browser package exports now point at the actual emitted browser bundle file:
  - `dist/browser/browser.js`
  instead of the nonexistent `dist/browser/index.js`
- Python package change in this release is version alignment only; runtime behavior is unchanged.

## v1.3.6 - 2026-03-11

- Added a real browser ASR runtime in `hama-js`:
  - `hama-js/asr/browser`
  - `hama-js/browser` now re-exports both browser G2P and browser ASR
- Added browser validation scripts:
  - `bun run validate:browser`
  - `bun run validate:browser:asr`
- Updated TypeScript package exports and docs to reflect browser ASR support.
- Bumped package versions:
  - Python `hama` -> `1.3.6`
  - TypeScript `hama-js` -> `1.3.6`

## v1.3.5 - 2026-03-11

- Added punctuation-preserving display output for G2P in both runtimes:
  - Python: `result.display_ipa`
  - TypeScript: `result.displayIpa`
- Added opt-in punctuation preservation during prediction:
  - Python: `preserve_literals="punct"`
  - TypeScript: `preserveLiterals: "punct"`
- Kept canonical `ipa` unchanged so downstream code still receives normalized phoneme-only output.
- Added Python and TypeScript tests for:
  - default display parity
  - punctuation-preserving output
  - split-delimiter interaction
- Updated `README.md` and `llms.txt` for the new G2P result shape.

## v1.3.4 - 2026-03-11

- Standardized the public ASR path around a single waveform-input ONNX asset:
  - `asr_waveform_fp16.onnx`
- Added waveform ASR APIs to the Python and TypeScript runtimes as the canonical public ASR surface.
- Added Python and TypeScript live ASR examples using Silero VAD.
- Tightened package/docs metadata around the canonical homepage and shipped assets.
