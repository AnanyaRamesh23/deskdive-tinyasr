# Native tinyASR Integration for DeskDive (`feat/tinyasr-native`)

Integrates **[tinyASR](https://github.com/dkaraush/tinyasr)** (`0.1.0`, API `v10`, `Apache-2.0`) directly in-process as the **default local speech recognition engine** in **[DeskDive](https://github.com/lymvista/DeskDive)** (`default = ["tray", "tinyasr"]`).

Under **Option A**, `openai.rs` / `eot.rs` / `gemini-live` / `openai-realtime` and all shared dependencies (`reqwest`, `tokio-tungstenite`, `cpal`) are **retained** during validation so zero existing DeskDive integration tests break.

## Head-to-Head Benchmark: TinyASR vs. `whisper.cpp` 1.9.6 (`ggml-base.bin`)

Measured on Windows x64, 4 CPU threads, identical 16 kHz mono WAVs (clean + 10 dB SNR additive noise, 5 English cases via `scripts/bench_compare.py`):

| Engine | Avg WER | Avg CER | Avg RTF | Max Peak RAM | 1st Partial | Model Size (Disk) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`tinyasr:en-ru-uk.tzf.gz` (`TZF3`)** *(default)* | **`25.00%`** | **`16.08%`** | `0.368` (`2.7×` RT) | **`115.6 MiB`** | `44–137 ms` | `31.85 MiB` |
| `tinyasr:en-es-it-pt.tzf.gz` (`TZF3`) | `28.33%` | `17.64%` | **`0.308`** (`3.2×` RT) | `116.7 MiB` | **`38–114 ms`** | **`30.71 MiB`** |
| `whisper.cpp 1.9.6: ggml-base.bin` | `35.00%` | `19.76%` | `0.592` (`1.7×` RT) | `298.6 MiB` | None (batch) | `141.10 MiB` |

*Clean & 10 dB noisy command phrases achieved `0.0%` WER across all three engines. On robotic SAPI en-US pronunciation of `"Sankalpa"`, neither TinyASR nor unprompted Whisper `base` matched the Sanskrit spelling (only `whisper.cpp + --prompt "Sankalpa"` got `"Saankalpa stop"` on the short clip); on real human voice, TinyASR recognized `"Sankalpa."` and `"Sankalpa start object detection."` accurately.*

### Hindi & Kannada Load / Latency / RAM (4 CPU threads, 5.38s WAV)

| Language | Model Pack (gzipped) | Load | 1st Partial | Final | RTF | Peak RAM | Native WER |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Hindi (`hi`)** | `hi-mr-ur.tzf.gz` (`TZF6`, `30.37 MiB`) | `363 ms` | `121 ms` | `2,144 ms` | `0.399` | `129.5 MiB` | *Unverified (no native HI WAV locally)* |
| **Kannada (`kn`)** | `ta-te-kn-ml.tzf.gz` (`TZF7`, `36.95 MiB`) | `404 ms` | `51 ms` | `3,271 ms` | `0.609` | `121.8 MiB` | *Unverified (no native KN WAV locally)* |

## Download Models (SHA-256 Verified)

```powershell
powershell -ExecutionPolicy Bypass -Command "& '.\scripts\fetch_tinyasr_models.ps1' -Packs en-ru,vad"
# Optional: Hindi, Kannada, alternate English, and 78-language auto-LID
powershell -ExecutionPolicy Bypass -Command "& '.\scripts\fetch_tinyasr_models.ps1' -Packs en,hi,kn,lid"
```

## Build & Run

`tinyasr` is included in DeskDive's default Cargo features (`default = ["tray", "tinyasr"]`, Cargo package version `0.5.2`; `flate2` pulls pure-Rust `crc32fast`, `miniz_oxide`, and `zlib-rs` in `Cargo.lock`). Pass `--no-default-features` to build without it.

```powershell
cargo build --release --bin deskdive
setx GEMINI_API_KEY "<your-key>"
$env:TINYASR_HOTWORDS = "Sankalpa"
target\release\deskdive.exe run --config deskdive-tinyasr.toml --transcript
```

Run tests & benchmark:

```powershell
cargo test --lib models::speech
cargo run --release --example bench_tinyasr -- models/en-es-it-pt.tzf.gz models/silero_vad.onnx.gz en sample.wav
```

## Licensing

- `tinyasr` source and models: **Apache License 2.0** (not GPL-3.0)
- Silero VAD: **MIT License**
- Model training corpus (YODAS v3): **CC BY 3.0**
- DeskDive: **MIT OR Apache-2.0**
