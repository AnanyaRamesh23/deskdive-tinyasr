# DeskDive TinyASR Integration — Change Plan (Option A)

**DeskDive Crate Version:** `0.5.2` (branch `main` / `feat/tinyasr-native`)  
**Note:** `tinyasr` is enabled in default Cargo features (`default = ["tray", "tinyasr"]`); `flate2` adds `zlib-rs` alongside `miniz_oxide` / `crc32fast` in `Cargo.lock`.

## Strategy (Option A — Safe Incremental Default)

Make **TinyASR (`tinyasr 0.1.0`, API `v10`)** the **default local speech engine** in DeskDive **without deleting** `openai.rs` / `eot.rs` / Gemini Live / OpenAI Realtime until **all** acceptance criteria (including native Hindi & Kannada accuracy recordings) are verified.

## Acceptance Criteria

1. RTF `< 1.0` for English, Hindi, and Kannada.
2. WER within **2 percentage points** of Whisper `base` on identical test datasets.
3. Proper noun recognition tested, especially `"Sankalpa"`.
4. Streaming stability, VAD, and end-of-turn behavior verified.
5. Peak RAM `< 150 MiB` per active model.

## Exact Verified Model Manifest (SHA-256)

Base URL: `https://raw.githubusercontent.com/dkaraush/tinyasr/main/models/`

| File | Format | Size (gz) | SHA-256 |
| :--- | :--- | ---: | :--- |
| `en-es-it-pt.tzf.gz` | `TZF3` | `30.71 MiB` | `7f2dcfcf16abd076769291aff538afa48ae08697c1ec69b90c7b9896f28b2e20` |
| `en-ru-uk.tzf.gz` | `TZF3` | `31.85 MiB` | `5215d4e6c90b9c119f1267862d83833ba5b6ea9c28c5df4ebefe4265e26f2f53` |
| `hi-mr-ur.tzf.gz` | `TZF6` | `30.37 MiB` | `5f537351717b1770462a9d5b5c073e02a8f861b7610afcf517f7b7127cff3840` |
| `ta-te-kn-ml.tzf.gz` | `TZF7` | `36.95 MiB` | `650a602c38c3472f0edc7aed79419fa059dc1b8887dc2e49e2333503add04853` |
| `silero_vad.onnx.gz` | ONNX | `1.85 MiB` | `4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13` |
| `tinylid.bin.gz` | TinyLID | `3.70 MiB` | `3c5a84e8ef21c8245f07a9fe1f3ea2c0bf1366b2a2db7ecc26668d491ecf8e79` |

## Planned Changes (Minimal, Maintainable)

1. **`Cargo.toml`**: Change `default = ["tray"]` → `default = ["tray", "tinyasr"]` so TinyASR is built in by default (keeping `--no-default-features` opt-out clean).
2. **`src/models/speech/tinyasr.rs`**:
   - Lazy single-model loading via `OnceLock<Arc<LoadedEngine>>` (already present — ensure tests cover single-load reuse, corrupted `.gz`/`.tzf` error handling, hotword biasing, VAD/EOU event sequence, and all 3 languages).
   - Add `pub(super) fn read_maybe_gz` unit test with corrupted bytes.
3. **`scripts/fetch_tinyasr_models.ps1`**: SHA-256-verified external model downloader supporting `en`, `en-ru`, `hi`, `kn`, `vad`, `lid`, or `all`. Models remain outside the executable.
4. **`examples/bench_tinyasr.rs`**: Add optional `--hotwords` flag and CPU time measurement so we compare `en-es-it-pt`, `en-ru-uk`, `hi-mr-ur`, `ta-te-kn-ml`, and `whisper-cli.exe` (`ggml-base.bin`) identically.
5. **`deskdive-tinyasr.toml`**: Select whichever English pack (`en-es-it-pt` vs `en-ru-uk`) wins the measured benchmark.
6. **Retained (not deleted yet):** `openai.rs`, `eot.rs`, `gemini-live`, `openai-realtime`, `reqwest`, `tokio-tungstenite`, `cpal`, all 38+9 upstream test references.

## Rollback / Removal Gate

Only remove `openai.rs` / `eot.rs` / Whisper fallback **after**:
- Real English, Hindi, and Kannada human recordings pass the WER delta (`<= 2 pp`) gate against Whisper `base`.
- The 38 + 9 existing integration tests are explicitly migrated.
