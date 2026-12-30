# Native tinyASR Integration for DeskDive (`feat/tinyasr-native`)

Integrates **[tinyASR](https://github.com/dkaraush/tinyasr)** (`Apache-2.0`) directly in-process into **[DeskDive](https://github.com/lymvista/DeskDive)** (`MIT OR Apache-2.0`) behind an optional Cargo feature (`--features tinyasr`).

No loopback HTTP server, no Python, no whisper.cpp, no CMake/LLVM, and zero `unsafe`.

## Key Measured Results (Windows x64)

- **Baseline DeskDive v0.5.2 binary:** `19.50 MiB`
- **DeskDive + native `tinyasr` binary (`--release --features tinyasr`, stripped + fat LTO):** **`21.33 MiB`** (`+1.83 MiB` delta)
- **Single-language total (EN + Silero VAD, gzipped on disk):** **`53.89 MiB`** (well under `100 MB`)
- **All 3 languages (EN + HI + KN + VAD + tinyLID + binary):** **`124.91 MiB`**
- **Speech unit & cancellation tests (`cargo test --features tinyasr --lib models::speech`):** **20 passed, 0 failed** (`0.10s`)
- **DeskDive `self-check`:** passed (`capture_excluded`, `captured`, `hud_visible`, `monitor_healthy`)

### Streaming Benchmarks (5.38s audio, 20 ms / 320-sample DeskDive cadence, 4 CPU threads)

| Language | Model Pack (gzipped) | Load | 1st Partial | Final | RTF | Speed | Peak RAM |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **English (`en`)** | `en-es-it-pt.tzf.gz` (`30.71 MiB`) | `365 ms` | `36 ms` | `1,608 ms` | `0.299` | `3.3×` | `112.1 MiB` |
| **Hindi (`hi`)** | `hi-mr-ur.tzf.gz` (`30.37 MiB`) | `407 ms` | `120 ms` | `2,166 ms` | `0.403` | `2.5×` | `126.7 MiB` |
| **Kannada (`kn`)** | `ta-te-kn-ml.tzf.gz` (`36.95 MiB`) | `434 ms` | `60 ms` | `3,615 ms` | `0.673` | `1.5×` | `121.3 MiB` |

*(Only `en-US` SAPI voices were installed on the test machine, so Hindi and Kannada latency/RTF/RAM were measured with the same 5.38s WAV. Run `examples/bench_tinyasr.rs` with native recordings for HI/KN WER.)*

## Files Changed / Added

- `vendor/tinyasr/` — Upstream `dkaraush/tinyasr` Rust source + `LICENSE` (Apache-2.0, zero external crates).
- `src/models/speech/tinyasr.rs` — Native `Speech` adapter (dedicated worker thread, `i16 → f32`, `Partial`/`Final`/`SpeechStarted`/`SpeechEnded`, gzip decompression, optional `tinylid` auto-LID, hotword biasing via `TINYASR_HOTWORDS`, cancellation, unit tests).
- `src/models/speech/mod.rs`, `src/models/catalog.rs`, `src/models/routing.rs`, `src/telemetry/pricing.rs`, `Cargo.toml` — Feature-gated `"tinyasr"` adapter wiring.
- `THIRD_PARTY_LICENSES/tinyasr-NOTICE.txt` — Attribution for `tinyasr` (Apache-2.0), Silero VAD (MIT), and YODAS v3 (CC BY 3.0).
- `deskdive-tinyasr.toml` — Example config using native `tinyasr` + `gemini-3.1-flash-lite` (reads `GEMINI_API_KEY` from env).
- `examples/bench_tinyasr.rs` — Streaming benchmark harness using DeskDive's 20 ms / 320-sample frame size.

## Download Model Packs

Place the models you need inside `models/` (excluded from Git):

```powershell
mkdir models
curl.exe -fsSL -o models\en-es-it-pt.tzf.gz https://raw.githubusercontent.com/dkaraush/tinyasr/main/models/en-es-it-pt.tzf.gz
curl.exe -fsSL -o models\silero_vad.onnx.gz  https://raw.githubusercontent.com/dkaraush/tinyasr/main/models/silero_vad.onnx.gz
# Optional: Hindi, Kannada, and 78-language auto-LID
curl.exe -fsSL -o models\hi-mr-ur.tzf.gz    https://raw.githubusercontent.com/dkaraush/tinyasr/main/models/hi-mr-ur.tzf.gz
curl.exe -fsSL -o models\ta-te-kn-ml.tzf.gz https://raw.githubusercontent.com/dkaraush/tinyasr/main/models/ta-te-kn-ml.tzf.gz
curl.exe -fsSL -o models\tinylid.bin.gz     https://raw.githubusercontent.com/dkaraush/tinyasr/main/models/tinylid.bin.gz
```

## Build & Run

```powershell
cargo build --release --features tinyasr
setx GEMINI_API_KEY "<your-key>"
$env:TINYASR_HOTWORDS = "Sankalpa"
target\release\deskdive.exe run --config deskdive-tinyasr.toml --transcript
```

Run tests & benchmark:

```powershell
cargo test --features tinyasr --lib models::speech
cargo run --release --features tinyasr --example bench_tinyasr -- models/en-es-it-pt.tzf.gz models/silero_vad.onnx.gz en sample.wav
```

## Licensing

- `tinyasr` source and models: **Apache License 2.0** (not GPL-3.0)
- Silero VAD: **MIT License**
- Model training corpus (YODAS v3): **CC BY 3.0**
- DeskDive: **MIT OR Apache-2.0**
