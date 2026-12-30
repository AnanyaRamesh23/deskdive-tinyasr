//! Native in-process tinyASR speech recognition adapter.
//!
//! Pipeline:
//!   DeskDive AudioBackend (16 kHz mono i16)
//!     -> keyword::monitor (preserves PlaybackEcho + VoiceGateHint + drop tracking)
//!     -> dedicated worker std::thread running `tinyasr::Session` (Silero VAD + EOU)
//!     -> SpeechEvent::{SpeechStarted, Partial, Final, SpeechEnded}
//!
//! Zero HTTP loopback server, zero C API bindings, zero `unsafe`, zero Tokio blocking.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use flate2::read::GzDecoder;
use futures::StreamExt;
use tinyasr::{Event as AsrEvent, Files, Models, Options, Session, Word, lid};
use tokio::sync::mpsc;

use super::{Ctx, Input, ModelError, Output, Pcm, ProfileConfig, Speech, SpeechEvent};
use crate::models::exchange::usage::Billing;

const AUDIO_QUEUE_DEPTH: usize = 32;
const DEFAULT_LANGUAGE: &str = "en";
const AUTO_LID_MIN_SAMPLES: usize = tinyasr::SAMPLE_RATE as usize; // 1.0s audio before tinylid locks language

/// Configuration resolved from `ProfileConfig`, `Billing`, and optional `TINYASR_*` env vars.
#[derive(Clone, Debug)]
pub(super) struct TinyAsrConfig {
    pub model_path: PathBuf,
    pub vad_path: PathBuf,
    pub lid_path: Option<PathBuf>,
    pub language: String,
    pub threads: usize,
    pub beam: usize,
    pub hotwords: Vec<String>,
}

impl TinyAsrConfig {
    pub(super) fn resolve(profile: &ProfileConfig, billing: &Billing) -> Result<Self, ModelError> {
        let model_raw = profile
            .model
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                ModelError::Config(
                    "tinyasr requires 'model' set to a .tzf or .tzf.gz model path".into(),
                )
            })?;
        let model_path = PathBuf::from(model_raw);
        let model_dir = model_path.parent().unwrap_or_else(|| Path::new("."));

        let vad_path = env_path("TINYASR_VAD_PATH")
            .or_else(|| find_sibling(model_dir, &["silero_vad.onnx.gz", "silero_vad.onnx"]))
            .ok_or_else(|| {
                ModelError::Config(format!(
                    "tinyasr could not find silero_vad.onnx[.gz] next to {} (set TINYASR_VAD_PATH)",
                    model_path.display()
                ))
            })?;

        let lid_path = env_path("TINYASR_LID_PATH")
            .or_else(|| find_sibling(model_dir, &["tinylid.bin.gz", "tinylid.bin"]));

        let language = super::transcription_language(billing)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(DEFAULT_LANGUAGE)
            .to_string();

        let threads = std::env::var("TINYASR_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(4)
            .max(1);

        let beam = std::env::var("TINYASR_BEAM")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(tinyasr::DEFAULT_BEAM)
            .max(1);

        let hotwords = std::env::var("TINYASR_HOTWORDS")
            .ok()
            .map(|raw| {
                raw.split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToOwned::to_owned)
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();

        Ok(Self {
            model_path,
            vad_path,
            lid_path,
            language,
            threads,
            beam,
            hotwords,
        })
    }
}

fn env_path(name: &str) -> Option<PathBuf> {
    std::env::var(name)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}

fn find_sibling(dir: &Path, names: &[&str]) -> Option<PathBuf> {
    names
        .iter()
        .map(|name| dir.join(name))
        .find(|path| path.is_file())
}

fn read_maybe_gz(path: &Path) -> Result<Vec<u8>, ModelError> {
    let raw = std::fs::read(path).map_err(|err| {
        ModelError::Unavailable(format!("tinyasr failed to read {}: {err}", path.display()))
    })?;
    let is_gz = path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gz"))
        || (raw.len() >= 2 && raw[0] == 0x1f && raw[1] == 0x8b);
    if !is_gz {
        return Ok(raw);
    }
    let mut decoder = GzDecoder::new(raw.as_slice());
    let mut out = Vec::new();
    decoder.read_to_end(&mut out).map_err(|err| {
        ModelError::Unavailable(format!(
            "tinyasr failed to decompress {}: {err}",
            path.display()
        ))
    })?;
    Ok(out)
}

pub(super) struct LoadedEngine {
    pub models: Models,
    pub vad_bytes: Vec<u8>,
    pub lid_bytes: Option<Vec<u8>>,
}

impl LoadedEngine {
    pub(super) fn load(cfg: &TinyAsrConfig) -> Result<Self, ModelError> {
        let started = Instant::now();
        let asr_bytes = read_maybe_gz(&cfg.model_path)?;
        let vad_bytes = read_maybe_gz(&cfg.vad_path)?;
        let lid_bytes = cfg
            .lid_path
            .as_deref()
            .filter(|p| p.is_file())
            .map(read_maybe_gz)
            .transpose()?;

        let mut models = Models::load(Files {
            asr: &asr_bytes,
            vad: &vad_bytes,
        })
        .map_err(|err| ModelError::Unavailable(format!("tinyasr model load failed: {err}")))?;
        models.set_threads(cfg.threads);
        let load_ms = started.elapsed().as_millis();
        tracing::info!(
            model = %cfg.model_path.display(),
            langs = ?models.langs(),
            threads = cfg.threads,
            load_ms,
            "tinyASR models loaded"
        );
        Ok(Self {
            models,
            vad_bytes,
            lid_bytes,
        })
    }
}

pub(super) struct NativeTinyAsr {
    cfg: TinyAsrConfig,
    engine: Arc<OnceLock<Arc<LoadedEngine>>>,
}

impl NativeTinyAsr {
    pub(super) fn new(profile: &ProfileConfig, billing: &Billing) -> Result<Self, ModelError> {
        let cfg = TinyAsrConfig::resolve(profile, billing)?;
        if !cfg.model_path.is_file() {
            return Err(ModelError::Config(format!(
                "tinyasr model file not found: {}",
                cfg.model_path.display()
            )));
        }
        Ok(Self {
            cfg,
            engine: Arc::new(OnceLock::new()),
        })
    }
}

impl Speech for NativeTinyAsr {
    fn open(&self, ctx: Ctx, pcm: Input<Pcm>) -> Output<SpeechEvent> {
        let cfg = self.cfg.clone();
        let engine_cell = Arc::clone(&self.engine);

        super::capture(ctx, pcm, true, move |ctx, mut pcm, _policy| {
            let (audio_tx, mut audio_rx) = mpsc::channel::<Vec<f32>>(AUDIO_QUEUE_DEPTH);
            let (event_tx, event_rx) = mpsc::channel::<Result<SpeechEvent, ModelError>>(64);
            let cancel = ctx.cancellation_token.clone();
            let worker_cancel = cancel.clone();

            // Dedicated OS thread: tinyASR CPU inference never blocks Tokio workers.
            std::thread::Builder::new()
                .name("deskdive-tinyasr".into())
                .spawn(move || {
                    let loaded = match engine_cell.get() {
                        Some(e) => Arc::clone(e),
                        None => match LoadedEngine::load(&cfg) {
                            Ok(e) => {
                                let arc = Arc::new(e);
                                Arc::clone(engine_cell.get_or_init(|| arc))
                            }
                            Err(err) => {
                                let _ = event_tx.blocking_send(Err(err));
                                return;
                            }
                        },
                    };

                    if let Err(err) =
                        run_session(&loaded, &cfg, &mut audio_rx, &event_tx, &worker_cancel)
                    {
                        let _ = event_tx.blocking_send(Err(err));
                    }
                })
                .ok();

            // Forward 16 kHz mono i16 PCM frames to the worker thread.
            let fwd_cancel = cancel.clone();
            tokio::spawn(async move {
                loop {
                    tokio::select! {
                        biased;
                        _ = fwd_cancel.cancelled() => return,
                        frame = pcm.next() => {
                            let Some(samples_i16) = frame else {
                                return;
                            };
                            if samples_i16.is_empty() {
                                continue;
                            }
                            let samples_f32 = pcm_i16_to_f32(&samples_i16);
                            if audio_tx.send(samples_f32).await.is_err() {
                                return;
                            }
                        }
                    }
                }
            });

            Box::pin(futures::stream::unfold(
                (event_rx, cancel),
                |(mut rx, cancel)| async move {
                    tokio::select! {
                        biased;
                        _ = cancel.cancelled() => None,
                        item = rx.recv() => item.map(|ev| (ev, (rx, cancel))),
                    }
                },
            ))
        })
    }
}

/// Convert signed 16-bit PCM mono samples to normalized f32 in `[-1.0, 1.0]`.
pub(super) fn pcm_i16_to_f32(pcm: &[i16]) -> Vec<f32> {
    pcm.iter().map(|&s| f32::from(s) / 32768.0).collect()
}

/// Join tinyASR word tokens honoring `Word::join` (no space for CJK/Khmer syllables).
pub(super) fn join_words(words: &[Word]) -> String {
    let mut out = String::new();
    for w in words {
        let t = w.text.trim();
        if t.is_empty() {
            continue;
        }
        if !out.is_empty() && !w.join {
            out.push(' ');
        }
        out.push_str(t);
    }
    out.trim().to_string()
}

/// Map a tinyASR event into DeskDive `SpeechEvent`s, tracking active utterance state.
pub(super) fn map_event(event: AsrEvent, in_speech: &mut bool) -> Vec<SpeechEvent> {
    match event {
        AsrEvent::Partial { open, tail } => {
            let mut combined = open;
            combined.extend(tail);
            let text = join_words(&combined);
            if text.is_empty() {
                return Vec::new();
            }
            let mut out = Vec::new();
            if !*in_speech {
                *in_speech = true;
                out.push(SpeechEvent::SpeechStarted);
            }
            out.push(SpeechEvent::Partial(text));
            out
        }
        AsrEvent::Commit(words) | AsrEvent::Replace(words) => {
            let text = join_words(&words);
            if text.is_empty() {
                return Vec::new();
            }
            let mut out = Vec::new();
            if !*in_speech {
                out.push(SpeechEvent::SpeechStarted);
            }
            out.push(SpeechEvent::Final(text));
            out.push(SpeechEvent::SpeechEnded);
            *in_speech = false;
            out
        }
        AsrEvent::Eou { .. } => Vec::new(),
    }
}

fn new_session<'m>(loaded: &'m LoadedEngine, cfg: &TinyAsrConfig, lang: &str) -> Result<Session<'m>, ModelError> {
    let opts = Options {
        beam: cfg.beam,
        ..Options::default()
    };
    let mut session = Session::new(&loaded.models, lang, opts)
        .map_err(|err| ModelError::Config(format!("tinyasr session error for '{lang}': {err}")))?;
    if !cfg.hotwords.is_empty() {
        let refs: Vec<&str> = cfg.hotwords.iter().map(String::as_str).collect();
        session.set_context_phrases(&refs, tinyasr::DEFAULT_CONTEXT_SCORE);
    }
    Ok(session)
}

fn detect_language(loaded: &LoadedEngine, audio: &[f32], fallback: &str) -> String {
    let Some(lid_bytes) = loaded.lid_bytes.as_deref() else {
        return fallback.to_string();
    };
    let Ok(mut model) = lid::Model::from_bytes(lid_bytes) else {
        return fallback.to_string();
    };
    let _ = model.set_vad(&loaded.vad_bytes);
    let langs = loaded.models.langs();
    model
        .detect(audio, &langs)
        .map(|(code, _prob)| code)
        .unwrap_or_else(|| fallback.to_string())
}

fn run_session(
    loaded: &LoadedEngine,
    cfg: &TinyAsrConfig,
    audio_rx: &mut mpsc::Receiver<Vec<f32>>,
    event_tx: &mpsc::Sender<Result<SpeechEvent, ModelError>>,
    cancel: &tokio_util::sync::CancellationToken,
) -> Result<(), ModelError> {
    let auto_lid = cfg.language.eq_ignore_ascii_case("auto");
    let default_lang = if auto_lid {
        loaded.models.langs().first().copied().unwrap_or(DEFAULT_LANGUAGE)
    } else {
        cfg.language.as_str()
    };

    let mut session = if auto_lid {
        None
    } else {
        Some(new_session(loaded, cfg, default_lang)?)
    };
    let mut lid_buf: Vec<f32> = Vec::new();
    let mut in_speech = false;

    while let Some(chunk) = audio_rx.blocking_recv() {
        if cancel.is_cancelled() {
            return Ok(());
        }
        let s = match session.as_mut() {
            Some(s) => s,
            None => {
                lid_buf.extend_from_slice(&chunk);
                if lid_buf.len() < AUTO_LID_MIN_SAMPLES {
                    continue;
                }
                let picked = detect_language(loaded, &lid_buf, default_lang);
                tracing::info!(language = %picked, "tinylid selected spoken language");
                let mut created = new_session(loaded, cfg, &picked)?;
                for ev in created.push(&lid_buf) {
                    for mapped in map_event(ev, &mut in_speech) {
                        if event_tx.blocking_send(Ok(mapped)).is_err() {
                            return Ok(());
                        }
                    }
                }
                lid_buf.clear();
                session.insert(created)
            }
        };

        for ev in s.push(&chunk) {
            for mapped in map_event(ev, &mut in_speech) {
                if event_tx.blocking_send(Ok(mapped)).is_err() {
                    return Ok(());
                }
            }
        }
    }

    if cancel.is_cancelled() {
        return Ok(());
    }
    if session.is_none() && !lid_buf.is_empty() {
        let picked = detect_language(loaded, &lid_buf, default_lang);
        let mut created = new_session(loaded, cfg, &picked)?;
        for ev in created.push(&lid_buf) {
            for mapped in map_event(ev, &mut in_speech) {
                let _ = event_tx.blocking_send(Ok(mapped));
            }
        }
        session = Some(created);
    }
    if let Some(mut s) = session {
        for ev in s.finish() {
            for mapped in map_event(ev, &mut in_speech) {
                if event_tx.blocking_send(Ok(mapped)).is_err() {
                    return Ok(());
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::stream;

    fn word(text: &str, join: bool) -> Word {
        Word {
            text: text.into(),
            start: 0.0,
            end: 0.5,
            join,
        }
    }

    #[test]
    fn converts_i16_pcm_to_normalized_f32() {
        let out = pcm_i16_to_f32(&[0, 16384, -32768]);
        assert!((out[0] - 0.0).abs() < 1e-6);
        assert!((out[1] - 0.5).abs() < 1e-4);
        assert!((out[2] - (-1.0)).abs() < 1e-6);
    }

    #[test]
    fn joins_words_respecting_join_flag() {
        assert_eq!(join_words(&[word("Hello", false), word("world.", false)]), "Hello world.");
        assert_eq!(join_words(&[word("你", false), word("好", true)]), "你好");
    }

    #[test]
    fn maps_partial_commit_and_eou_events_preserving_lifecycle() {
        let mut in_speech = false;
        let partial = map_event(
            AsrEvent::Partial {
                open: vec![word("open", false)],
                tail: vec![word("Notepad", false)],
            },
            &mut in_speech,
        );
        assert_eq!(
            partial,
            vec![
                SpeechEvent::SpeechStarted,
                SpeechEvent::Partial("open Notepad".into())
            ]
        );
        assert!(in_speech);

        let second = map_event(
            AsrEvent::Partial {
                open: vec![word("open", false), word("Notepad", false)],
                tail: vec![],
            },
            &mut in_speech,
        );
        assert_eq!(second, vec![SpeechEvent::Partial("open Notepad".into())]);

        let final_ev = map_event(
            AsrEvent::Commit(vec![word("Open", false), word("Notepad.", false)]),
            &mut in_speech,
        );
        assert_eq!(
            final_ev,
            vec![
                SpeechEvent::Final("Open Notepad.".into()),
                SpeechEvent::SpeechEnded
            ]
        );
        assert!(!in_speech);

        assert!(map_event(AsrEvent::Eou { at: 1.0, p: 0.9 }, &mut in_speech).is_empty());
    }

    #[test]
    fn missing_model_fails_with_config_error() {
        let profile = ProfileConfig {
            adapter: "tinyasr".into(),
            model: Some("nonexistent-model.tzf.gz".into()),
            ..Default::default()
        };
        let err = NativeTinyAsr::new(&profile, &Billing::default()).err().unwrap();
        assert!(matches!(err, ModelError::Config(_)));
    }

    #[test]
    fn corrupted_model_file_returns_unavailable_error() {
        let dir = tempfile::tempdir().unwrap();
        let bad_model = dir.path().join("bad.tzf.gz");
        let bad_vad = dir.path().join("silero_vad.onnx.gz");
        std::fs::write(&bad_model, b"\x1f\x8b\x08\x00not-valid-gzip").unwrap();
        std::fs::write(&bad_vad, b"not-valid-onnx").unwrap();
        let cfg = TinyAsrConfig {
            model_path: bad_model,
            vad_path: bad_vad,
            lid_path: None,
            language: "en".into(),
            threads: 1,
            beam: 4,
            hotwords: vec![],
        };
        let err = LoadedEngine::load(&cfg).err().unwrap();
        assert!(matches!(err, ModelError::Unavailable(_)));
    }

    #[test]
    fn loads_en_hi_kn_models_individually_without_reloading() {
        let models_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models");
        let vad = models_dir.join("silero_vad.onnx.gz");
        if !vad.is_file() {
            return;
        }
        for (file, lang) in [
            ("en-es-it-pt.tzf.gz", "en"),
            ("hi-mr-ur.tzf.gz", "hi"),
            ("ta-te-kn-ml.tzf.gz", "kn"),
        ] {
            let path = models_dir.join(file);
            if !path.is_file() {
                continue;
            }
            let cfg = TinyAsrConfig {
                model_path: path,
                vad_path: vad.clone(),
                lid_path: None,
                language: lang.into(),
                threads: 2,
                beam: 4,
                hotwords: vec![],
            };
            let loaded = LoadedEngine::load(&cfg).expect("valid language pack loads");
            assert!(
                loaded.models.langs().iter().any(|l| l.starts_with(lang)),
                "expected {lang} in {:?}",
                loaded.models.langs()
            );
        }
    }

    #[tokio::test]
    async fn cancellation_terminates_stream_cleanly() {
        let model = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models/en-es-it-pt.tzf.gz");
        if !model.is_file() {
            return;
        }
        let profile = ProfileConfig {
            adapter: "tinyasr".into(),
            model: Some(model.to_string_lossy().into_owned()),
            ..Default::default()
        };
        let speech = NativeTinyAsr::new(&profile, &Billing::default()).unwrap();
        let cancel = tokio_util::sync::CancellationToken::new();
        cancel.cancel();
        let ctx = Ctx {
            budget: None,
            memory: Default::default(),
            task_kind: Default::default(),
            command_origin: None,
            session_id: "cancel-test".into(),
            generation_id: 1,
            deadline: tokio::time::Instant::now() + std::time::Duration::from_secs(5),
            cancellation_token: cancel,
        };
        let mut events = speech.open(ctx, stream::pending().boxed());
        assert!(events.next().await.is_none());
    }
}
