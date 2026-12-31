//! Native in-process tinyASR speech recognition adapter.
//!
//! Pipeline:
//!   DeskDive AudioBackend (16 kHz mono i16)
//!     -> keyword::monitor (preserves PlaybackEcho + VoiceGateHint + drop tracking)
//!     -> dedicated worker std::thread running `tinyasr::Session` (Silero VAD + EOU)
//!     -> SpeechEvent::{SpeechStarted, Partial, Final, SpeechEnded}
//!
//! Zero HTTP loopback server, zero C API bindings, zero `unsafe`, zero Tokio blocking.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use flate2::read::GzDecoder;
use futures::StreamExt;
use tinyasr::{Event as AsrEvent, Files, Models, Options, Session, Word, lid};
use tokio::sync::mpsc;

use super::{
    CapturePolicy, Ctx, Input, ModelError, Output, Pcm, ProfileConfig, Speech, SpeechEvent,
    TurnCheck, eot, openai::MAX_SAMPLES,
};
use crate::models::exchange::usage::Billing;

const AUDIO_QUEUE_DEPTH: usize = 32;
const MAX_PUSH_SAMPLES: usize = 5_120; // 320 ms at 16 kHz: bound coalesced burst latency in Session::push
const DEFAULT_LANGUAGE: &str = "en";
const AUTO_LID_MIN_SPEECH_SAMPLES: usize = 12_800; // 0.8 s of VAD-confirmed speech before locking language
const AUTO_LID_PREROLL_SAMPLES: usize = 5_120; // 0.32 s pre-roll retained while waiting out startup silence
const AUTO_LID_MAX_SAMPLES: usize = 48_000; // 3.0 s upper bound once speech starts
const MIN_NOISE_FLOOR: f32 = 120.0;
const MAX_NOISE_FLOOR: f32 = 512.0;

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

fn resolve_configured_path(raw: &str, config_dir: Option<&Path>) -> PathBuf {
    let raw_path = Path::new(raw);
    if raw_path.is_absolute() {
        return raw_path.to_path_buf();
    }
    if let Some(dir) = config_dir {
        let candidate = dir.join(raw_path);
        if candidate.is_file() || !raw_path.is_file() {
            return candidate;
        }
    }
    raw_path.to_path_buf()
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
        let model_path = resolve_configured_path(model_raw, profile.config_dir.as_deref());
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

fn is_gzip_file(path: &Path) -> Result<bool, ModelError> {
    if path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gz"))
    {
        return Ok(true);
    }
    let mut file = File::open(path).map_err(|err| {
        ModelError::Unavailable(format!("tinyasr failed to open {}: {err}", path.display()))
    })?;
    let mut magic = [0u8; 2];
    let n = file.read(&mut magic).map_err(|err| {
        ModelError::Unavailable(format!("tinyasr failed to read {}: {err}", path.display()))
    })?;
    Ok(n == 2 && magic == [0x1f, 0x8b])
}

fn read_maybe_gz(path: &Path) -> Result<Vec<u8>, ModelError> {
    let is_gz = is_gzip_file(path)?;
    let file = File::open(path).map_err(|err| {
        ModelError::Unavailable(format!("tinyasr failed to open {}: {err}", path.display()))
    })?;
    let reader = BufReader::new(file);
    let mut out = Vec::new();
    if is_gz {
        let mut decoder = GzDecoder::new(reader);
        decoder.read_to_end(&mut out).map_err(|err| {
            ModelError::Unavailable(format!(
                "tinyasr failed to decompress {}: {err}",
                path.display()
            ))
        })?;
    } else {
        let mut reader = reader;
        reader.read_to_end(&mut out).map_err(|err| {
            ModelError::Unavailable(format!("tinyasr failed to read {}: {err}", path.display()))
        })?;
    }
    Ok(out)
}

struct TempModelFile(PathBuf);

impl Drop for TempModelFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn decompress_to_temp_tzf(path: &Path) -> Result<Option<TempModelFile>, ModelError> {
    let src = File::open(path).map_err(|err| {
        ModelError::Unavailable(format!("tinyasr failed to open {}: {err}", path.display()))
    })?;
    let tmp_path =
        std::env::temp_dir().join(format!("deskdive-tinyasr-{}.tzf", uuid::Uuid::new_v4()));
    let Ok(dst) = File::create(&tmp_path) else {
        return Ok(None);
    };
    let guard = TempModelFile(tmp_path);
    let mut decoder = GzDecoder::new(BufReader::new(src));
    let mut writer = BufWriter::new(dst);
    std::io::copy(&mut decoder, &mut writer).map_err(|err| {
        ModelError::Unavailable(format!(
            "tinyasr failed to decompress {}: {err}",
            path.display()
        ))
    })?;
    if std::io::Write::flush(&mut writer).is_err() {
        return Ok(None);
    }
    Ok(Some(guard))
}

pub(super) struct LoadedEngine {
    pub models: Models,
    pub vad_bytes: Vec<u8>,
    pub lid_bytes: Option<Vec<u8>>,
}

impl LoadedEngine {
    pub(super) fn load(cfg: &TinyAsrConfig) -> Result<Self, ModelError> {
        let started = Instant::now();
        let vad_bytes = read_maybe_gz(&cfg.vad_path)?;
        let is_gz = is_gzip_file(&cfg.model_path)?;
        let mut models = if !is_gz {
            Models::load_file_with_vad_bytes(&cfg.model_path, &vad_bytes).map_err(|err| {
                ModelError::Unavailable(format!("tinyasr model load failed: {err}"))
            })?
        } else if let Some(temp_tzf) = decompress_to_temp_tzf(&cfg.model_path)? {
            Models::load_file_with_vad_bytes(&temp_tzf.0, &vad_bytes).map_err(|err| {
                ModelError::Unavailable(format!("tinyasr model load failed: {err}"))
            })?
        } else {
            let asr_bytes = read_maybe_gz(&cfg.model_path)?;
            Models::load(Files {
                asr: &asr_bytes,
                vad: &vad_bytes,
            })
            .map_err(|err| ModelError::Unavailable(format!("tinyasr model load failed: {err}")))?
        };
        let lid_bytes = if cfg.language.eq_ignore_ascii_case("auto") {
            cfg.lid_path
                .as_deref()
                .filter(|p| p.is_file())
                .map(read_maybe_gz)
                .transpose()?
        } else {
            None
        };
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
    engine: Arc<LoadedEngine>,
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
        // Eagerly load models before live microphone capture begins so startup
        // decompression/unpacking never creates a multi-second audio backlog.
        let engine = Arc::new(LoadedEngine::load(&cfg)?);
        Ok(Self { cfg, engine })
    }
}

struct PolicyFilter {
    minimum_samples: usize,
    silence_samples: usize,
    check: Option<TurnCheck>,
    eot: Option<eot::Sidecar>,
    rt: Option<tokio::runtime::Handle>,
    in_speech: bool,
    committed_any: bool,
    floor: f32,
    active_samples: usize,
    trailing_quiet_samples: usize,
    utterance_pcm: Vec<i16>,
    previous_tail: Vec<i16>,
    pending_commit: Option<String>,
    deferred_partial: Option<String>,
    eot_extended: bool,
}

impl PolicyFilter {
    fn new(policy: Option<&mut CapturePolicy>, rt: Option<tokio::runtime::Handle>) -> Self {
        let (minimum_samples, silence_samples, check, eot) = match policy {
            Some(p) => (p.minimum, p.silence, p.check, p.eot.take()),
            None => (0, 0, None, None),
        };
        Self {
            minimum_samples,
            silence_samples,
            check,
            eot,
            rt,
            in_speech: false,
            committed_any: false,
            floor: MIN_NOISE_FLOOR,
            active_samples: 0,
            trailing_quiet_samples: 0,
            utterance_pcm: Vec::new(),
            previous_tail: Vec::new(),
            pending_commit: None,
            deferred_partial: None,
            eot_extended: false,
        }
    }

    fn observe_audio(&mut self, samples_i16: &[i16]) -> Vec<SpeechEvent> {
        for frame in samples_i16.chunks(320) {
            let rms = frame_rms(frame);
            let speech_ongoing =
                self.in_speech || self.deferred_partial.is_some() || self.pending_commit.is_some();
            // Hysteresis matching OpenAI VoiceGate: higher onset bar, lower pause bar.
            let quiet = if speech_ongoing {
                rms < 2.0 * self.floor
            } else {
                rms < 2.5 * self.floor
            };
            if quiet || rms <= MAX_NOISE_FLOOR {
                let alpha = if rms > self.floor { 0.40 } else { 0.05 };
                self.floor = (self.floor + alpha * (rms - self.floor))
                    .clamp(MIN_NOISE_FLOOR, MAX_NOISE_FLOOR);
            }
            if quiet {
                self.trailing_quiet_samples =
                    self.trailing_quiet_samples.saturating_add(frame.len());
                if speech_ongoing {
                    self.push_utterance_pcm(frame);
                } else if self.trailing_quiet_samples >= self.silence_samples.max(3_200) {
                    // Isolated sub-minimum bumps should not accumulate across pauses.
                    self.active_samples = 0;
                    self.deferred_partial = None;
                }
            } else {
                self.trailing_quiet_samples = 0;
                self.eot_extended = false;
                self.active_samples = self.active_samples.saturating_add(frame.len());
                self.push_utterance_pcm(frame);
            }
        }
        let mut out = Vec::new();
        if self.active_samples >= self.minimum_samples
            && let Some(partial) = self.deferred_partial.take()
        {
            if !self.in_speech {
                self.in_speech = true;
                out.push(SpeechEvent::SpeechStarted);
            }
            out.push(SpeechEvent::Partial(partial));
        }
        if self.pending_commit.is_some() && self.ready_to_commit() {
            self.flush_commit(&mut out);
        }
        out
    }

    fn push_utterance_pcm(&mut self, frame: &[i16]) {
        let total = self.utterance_pcm.len() + frame.len();
        if total > MAX_SAMPLES {
            let drop = total - MAX_SAMPLES;
            if drop >= self.utterance_pcm.len() {
                self.utterance_pcm.clear();
            } else {
                self.utterance_pcm.drain(..drop);
            }
        }
        self.utterance_pcm.extend_from_slice(frame);
    }

    fn ready_to_commit(&mut self) -> bool {
        if self.trailing_quiet_samples < self.silence_samples {
            return false;
        }
        if self.check.is_some_and(|test| !test(&self.utterance_pcm)) {
            return false;
        }
        if let (Some(eot), Some(rt)) = (&self.eot, &self.rt)
            && self.silence_samples > 0
            && self.trailing_quiet_samples < self.silence_samples.saturating_mul(2)
            && !self.eot_extended
        {
            let complete = rt.block_on(eot.complete(&self.previous_tail, &self.utterance_pcm));
            if !complete {
                self.eot_extended = true;
                return false;
            }
        }
        true
    }

    fn flush_commit(&mut self, out: &mut Vec<SpeechEvent>) {
        let Some(text) = self.pending_commit.take() else {
            return;
        };
        if !self.in_speech {
            out.push(SpeechEvent::SpeechStarted);
        }
        out.push(SpeechEvent::Final(text));
        out.push(SpeechEvent::SpeechEnded);
        self.committed_any = true;
        self.reset_utterance(true);
    }

    fn reset_utterance(&mut self, keep_tail: bool) {
        self.in_speech = false;
        self.active_samples = 0;
        self.deferred_partial = None;
        self.pending_commit = None;
        self.eot_extended = false;
        if keep_tail && self.eot.is_some() {
            let tail = crate::models::wire::turn::WINDOW.min(self.utterance_pcm.len());
            self.previous_tail = self.utterance_pcm[self.utterance_pcm.len() - tail..].to_vec();
        } else {
            self.previous_tail.clear();
        }
        self.utterance_pcm.clear();
    }

    fn handle_event(&mut self, event: AsrEvent) -> Vec<SpeechEvent> {
        let mut out = Vec::new();
        match event {
            AsrEvent::Partial { open, tail } => {
                let mut combined = open;
                combined.extend(tail);
                let text = join_words(&combined);
                if text.is_empty() {
                    return out;
                }
                let merged = join_segments(self.pending_commit.as_deref(), &text);
                if self.active_samples < self.minimum_samples {
                    self.deferred_partial = Some(merged);
                    return out;
                }
                if !self.in_speech {
                    self.in_speech = true;
                    out.push(SpeechEvent::SpeechStarted);
                }
                out.push(SpeechEvent::Partial(merged));
            }
            AsrEvent::Commit(words) => {
                let text = join_words(&words);
                if text.is_empty() {
                    return out;
                }
                if self.active_samples < self.minimum_samples {
                    self.reset_utterance(false);
                    return out;
                }
                let merged = join_segments(self.pending_commit.as_deref(), &text);
                self.pending_commit = Some(merged.clone());
                if self.ready_to_commit() {
                    self.flush_commit(&mut out);
                } else {
                    tracing::debug!(
                        trailing_quiet_samples = self.trailing_quiet_samples,
                        silence_samples = self.silence_samples,
                        noise_floor = self.floor,
                        "tinyasr commit waiting for CapturePolicy silence window"
                    );
                    if !self.in_speech {
                        self.in_speech = true;
                        out.push(SpeechEvent::SpeechStarted);
                    }
                    out.push(SpeechEvent::Partial(merged));
                }
            }
            AsrEvent::Replace(words) => {
                // `Replace` re-formats the full session on `finish()` when tinypar is loaded.
                // Avoid emitting a duplicate `Final` after incremental `Commit`s already ran.
                if self.committed_any {
                    return out;
                }
                let text = join_words(&words);
                if text.is_empty() || self.active_samples < self.minimum_samples {
                    return out;
                }
                self.pending_commit = Some(text);
                self.flush_commit(&mut out);
            }
            AsrEvent::Eou { .. } => {}
        }
        out
    }

    fn finish(&mut self) -> Vec<SpeechEvent> {
        let mut out = Vec::new();
        if self.active_samples >= self.minimum_samples {
            self.flush_commit(&mut out);
        } else {
            self.reset_utterance(false);
        }
        out
    }
}

fn frame_rms(frame: &[i16]) -> f32 {
    if frame.is_empty() {
        return 0.0;
    }
    let sum_sq: u64 = frame
        .iter()
        .map(|&s| {
            let v = i64::from(s);
            (v * v) as u64
        })
        .sum();
    (sum_sq as f32 / frame.len() as f32).sqrt()
}

fn join_segments(prefix: Option<&str>, next: &str) -> String {
    match prefix.map(str::trim).filter(|s| !s.is_empty()) {
        Some(prev) if !next.is_empty() => format!("{prev} {next}"),
        Some(prev) => prev.to_owned(),
        None => next.to_owned(),
    }
}

impl Speech for NativeTinyAsr {
    fn open(&self, ctx: Ctx, pcm: Input<Pcm>) -> Output<SpeechEvent> {
        let cfg = self.cfg.clone();
        let loaded = Arc::clone(&self.engine);
        let rt = tokio::runtime::Handle::try_current().ok();

        super::capture(ctx, pcm, true, move |ctx, mut pcm, mut policy| {
            let mut filter = PolicyFilter::new(policy.as_mut(), rt);
            let (audio_tx, mut audio_rx) = mpsc::channel::<Vec<i16>>(AUDIO_QUEUE_DEPTH);
            let (event_tx, event_rx) = mpsc::channel::<Result<SpeechEvent, ModelError>>(64);
            let cancel = ctx.cancellation_token.clone();
            let worker_cancel = cancel.clone();
            let spawn_tx = event_tx.clone();

            // Dedicated OS thread: tinyASR CPU inference never blocks Tokio workers.
            if let Err(err) = std::thread::Builder::new()
                .name("deskdive-tinyasr".into())
                .spawn(move || {
                    if let Err(err) = run_session(
                        &loaded,
                        &cfg,
                        &mut audio_rx,
                        &event_tx,
                        &worker_cancel,
                        &mut filter,
                    ) {
                        let _ = event_tx.blocking_send(Err(err));
                    }
                })
            {
                let _ = spawn_tx.try_send(Err(ModelError::Unavailable(format!(
                    "tinyasr failed to spawn worker thread: {err}"
                ))));
            }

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
                            if audio_tx.send(samples_i16).await.is_err() {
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
#[cfg(test)]
pub(super) fn map_event(event: AsrEvent, in_speech: &mut bool) -> Vec<SpeechEvent> {
    let mut filter = PolicyFilter::new(None, None);
    filter.in_speech = *in_speech;
    let out = filter.handle_event(event);
    *in_speech = filter.in_speech;
    out
}

fn new_session<'m>(
    loaded: &'m LoadedEngine,
    cfg: &TinyAsrConfig,
    lang: &str,
) -> Result<Session<'m>, ModelError> {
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

fn detect_language(
    loaded: &LoadedEngine,
    audio: &[f32],
    fallback: &str,
    force: bool,
) -> Option<String> {
    let Some(lid_bytes) = loaded.lid_bytes.as_deref() else {
        return Some(fallback.to_string());
    };
    let Ok(mut model) = lid::Model::from_bytes(lid_bytes) else {
        return force.then(|| fallback.to_string());
    };
    let _ = model.set_vad(&loaded.vad_bytes);
    let speech = model.speech(audio);
    let speech_len = speech.as_deref().map_or(audio.len(), <[f32]>::len);
    if speech_len == 0 {
        return force.then(|| fallback.to_string());
    }
    if speech_len < AUTO_LID_MIN_SPEECH_SAMPLES && audio.len() < AUTO_LID_MAX_SAMPLES && !force {
        return None;
    }
    let langs = loaded.models.langs();
    let probe = speech.as_deref().unwrap_or(audio);
    model
        .detect(probe, &langs)
        .map(|(code, _prob)| code)
        .or_else(|| force.then(|| fallback.to_string()))
}

fn has_speech_for_lid(loaded: &LoadedEngine, audio: &[f32]) -> bool {
    let Some(lid_bytes) = loaded.lid_bytes.as_deref() else {
        return true;
    };
    let Ok(mut model) = lid::Model::from_bytes(lid_bytes) else {
        return true;
    };
    let _ = model.set_vad(&loaded.vad_bytes);
    model.speech(audio).is_none_or(|s| !s.is_empty())
}

fn send_events(
    event_tx: &mpsc::Sender<Result<SpeechEvent, ModelError>>,
    events: Vec<SpeechEvent>,
) -> bool {
    for mapped in events {
        if event_tx.blocking_send(Ok(mapped)).is_err() {
            return false;
        }
    }
    true
}

fn run_session(
    loaded: &LoadedEngine,
    cfg: &TinyAsrConfig,
    audio_rx: &mut mpsc::Receiver<Vec<i16>>,
    event_tx: &mpsc::Sender<Result<SpeechEvent, ModelError>>,
    cancel: &tokio_util::sync::CancellationToken,
    filter: &mut PolicyFilter,
) -> Result<(), ModelError> {
    let auto_lid = cfg.language.eq_ignore_ascii_case("auto");
    let default_lang = if auto_lid {
        loaded
            .models
            .langs()
            .first()
            .copied()
            .unwrap_or(DEFAULT_LANGUAGE)
    } else {
        cfg.language.as_str()
    };

    let mut session = if auto_lid {
        None
    } else {
        Some(new_session(loaded, cfg, default_lang)?)
    };
    let mut lid_buf_i16: Vec<i16> = Vec::new();
    let mut lid_buf_f32: Vec<f32> = Vec::new();

    while let Some(chunk_i16) = audio_rx.blocking_recv() {
        if cancel.is_cancelled() {
            return Ok(());
        }
        let s = match session.as_mut() {
            Some(s) => s,
            None => {
                for slice_i16 in chunk_i16.chunks(MAX_PUSH_SAMPLES) {
                    if !send_events(event_tx, filter.observe_audio(slice_i16)) {
                        return Ok(());
                    }
                    lid_buf_i16.extend_from_slice(slice_i16);
                    lid_buf_f32.extend(pcm_i16_to_f32(slice_i16));
                }
                if lid_buf_f32.len() < AUTO_LID_MIN_SPEECH_SAMPLES {
                    continue;
                }
                let Some(picked) = detect_language(loaded, &lid_buf_f32, default_lang, false)
                else {
                    if lid_buf_f32.len() >= AUTO_LID_MAX_SAMPLES
                        && !has_speech_for_lid(loaded, &lid_buf_f32)
                    {
                        // Trim prolonged startup silence to a short pre-roll so auto-LID waits for real speech.
                        let keep = AUTO_LID_PREROLL_SAMPLES.min(lid_buf_f32.len());
                        let drop_n = lid_buf_f32.len() - keep;
                        lid_buf_f32.drain(..drop_n);
                        lid_buf_i16.drain(..drop_n);
                    }
                    continue;
                };
                tracing::info!(language = %picked, "tinylid selected spoken language");
                let mut created = new_session(loaded, cfg, &picked)?;
                for slice_f32 in lid_buf_f32.chunks(MAX_PUSH_SAMPLES) {
                    if cancel.is_cancelled() {
                        return Ok(());
                    }
                    for ev in created.push(slice_f32) {
                        if !send_events(event_tx, filter.handle_event(ev)) {
                            return Ok(());
                        }
                    }
                }
                lid_buf_i16.clear();
                lid_buf_f32.clear();
                session.insert(created)
            }
        };

        for slice_i16 in chunk_i16.chunks(MAX_PUSH_SAMPLES) {
            if cancel.is_cancelled() {
                return Ok(());
            }
            if !send_events(event_tx, filter.observe_audio(slice_i16)) {
                return Ok(());
            }
            let slice_f32 = pcm_i16_to_f32(slice_i16);
            for ev in s.push(&slice_f32) {
                if !send_events(event_tx, filter.handle_event(ev)) {
                    return Ok(());
                }
            }
        }
    }

    if cancel.is_cancelled() {
        return Ok(());
    }
    if session.is_none() && !lid_buf_f32.is_empty() {
        if let Some(picked) = detect_language(loaded, &lid_buf_f32, default_lang, true) {
            let mut created = new_session(loaded, cfg, &picked)?;
            for slice_f32 in lid_buf_f32.chunks(MAX_PUSH_SAMPLES) {
                for ev in created.push(slice_f32) {
                    if !send_events(event_tx, filter.handle_event(ev)) {
                        return Ok(());
                    }
                }
            }
            session = Some(created);
        }
    }
    if let Some(mut s) = session {
        for ev in s.finish() {
            if !send_events(event_tx, filter.handle_event(ev)) {
                return Ok(());
            }
        }
    }
    let _ = send_events(event_tx, filter.finish());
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
        assert_eq!(
            join_words(&[word("Hello", false), word("world.", false)]),
            "Hello world."
        );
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
        let err = NativeTinyAsr::new(&profile, &Billing::default())
            .err()
            .unwrap();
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
    fn resolves_relative_model_path_against_config_dir() {
        let dir = tempfile::tempdir().unwrap();
        let models_dir = dir.path().join("models");
        std::fs::create_dir_all(&models_dir).unwrap();
        let model = models_dir.join("en-ru-uk.tzf.gz");
        let vad = models_dir.join("silero_vad.onnx.gz");
        std::fs::write(&model, b"dummy").unwrap();
        std::fs::write(&vad, b"dummy").unwrap();

        let profile = ProfileConfig {
            adapter: "tinyasr".into(),
            model: Some("models/en-ru-uk.tzf.gz".into()),
            config_dir: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        let resolved = TinyAsrConfig::resolve(&profile, &Billing::default()).unwrap();
        assert_eq!(resolved.model_path, model);
        assert_eq!(resolved.vad_path, vad);
    }

    #[test]
    fn policy_filter_enforces_minimum_speech_silence_and_turn_check() {
        fn reject_all(_: &[i16]) -> bool {
            false
        }
        fn accept_all(_: &[i16]) -> bool {
            true
        }

        let mut policy = CapturePolicy {
            eot: None,
            hints: None,
            gate: None,
            early: 0,
            silence: 1600,
            minimum: 1600,
            check: Some(reject_all),
            restricted: None,
            local_only: true,
        };
        let mut filter = PolicyFilter::new(Some(&mut policy), None);
        // Sub-minimum burst should be discarded when committed.
        assert!(filter.observe_audio(&vec![2000; 640]).is_empty());
        assert!(
            filter
                .handle_event(AsrEvent::Commit(vec![word("uh", false)]))
                .is_empty()
        );

        // Above minimum speech, held while silence < 1600 or TurnCheck rejects.
        assert!(filter.observe_audio(&vec![2000; 2000]).is_empty());
        let partial = filter.handle_event(AsrEvent::Commit(vec![word("Open", false)]));
        assert_eq!(
            partial,
            vec![
                SpeechEvent::SpeechStarted,
                SpeechEvent::Partial("Open".into())
            ]
        );
        // Enough silence, but check still rejects: remains pending.
        assert!(filter.observe_audio(&vec![0; 1600]).is_empty());
        // Flip check to allow and feed one quiet frame: flushes Final + SpeechEnded.
        filter.check = Some(accept_all);
        let flushed = filter.observe_audio(&vec![0; 320]);
        assert_eq!(
            flushed,
            vec![SpeechEvent::Final("Open".into()), SpeechEvent::SpeechEnded]
        );
    }

    #[test]
    fn replace_does_not_duplicate_committed_final_events() {
        let mut filter = PolicyFilter::new(None, None);
        let committed = filter.handle_event(AsrEvent::Commit(vec![word("Hello.", false)]));
        assert_eq!(
            committed,
            vec![
                SpeechEvent::SpeechStarted,
                SpeechEvent::Final("Hello.".into()),
                SpeechEvent::SpeechEnded
            ]
        );
        assert!(
            filter
                .handle_event(AsrEvent::Replace(vec![word("Hello.", false)]))
                .is_empty()
        );
    }

    #[test]
    fn policy_filter_commits_through_real_mic_ambient_noise() {
        let mut policy = CapturePolicy {
            early: 1600,
            silence: 9600,
            minimum: 1600,
            check: None,
            eot: None,
            restricted: None,
            local_only: false,
            hints: None,
            gate: None,
        };
        let mut filter = PolicyFilter::new(Some(&mut policy), None);

        // 1 s of ambient room/fan noise (~180 RMS): adapts floor upward without counting as speech.
        for _ in 0..50 {
            assert!(filter.observe_audio(&vec![180i16; 320]).is_empty());
        }
        assert_eq!(filter.active_samples, 0);

        // 400 ms of speech well above adaptive floor.
        for _ in 0..20 {
            assert!(filter.observe_audio(&vec![1500i16; 320]).is_empty());
        }
        let held = filter.handle_event(AsrEvent::Commit(vec![
            word("Open", false),
            word("Notepad.", false),
        ]));
        assert_eq!(
            held,
            vec![
                SpeechEvent::SpeechStarted,
                SpeechEvent::Partial("Open Notepad.".into()),
            ]
        );

        // 600 ms of trailing ambient noise (~180 RMS) cleanly satisfies CapturePolicy::silence.
        let mut out = Vec::new();
        for _ in 0..30 {
            out.extend(filter.observe_audio(&vec![180i16; 320]));
        }
        assert_eq!(
            out,
            vec![
                SpeechEvent::Final("Open Notepad.".into()),
                SpeechEvent::SpeechEnded,
            ]
        );
    }

    #[test]
    fn loads_en_hi_kn_models_individually_without_reloading() {
        let models_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models");
        let vad = models_dir.join("silero_vad.onnx.gz");
        if !vad.is_file() {
            return;
        }
        for (file, lang) in [
            ("en-ru-uk.tzf.gz", "en"),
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
        let models_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models");
        let model = ["en-ru-uk.tzf.gz", "en-es-it-pt.tzf.gz"]
            .into_iter()
            .map(|f| models_dir.join(f))
            .find(|p| p.is_file());
        let Some(model) = model else {
            return;
        };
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

    #[test]
    fn decompress_to_temp_tzf_removes_temp_file_on_drop() {
        let model = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("models")
            .join("en-ru-uk.tzf.gz");
        if !model.is_file() {
            return;
        }
        let guard = decompress_to_temp_tzf(&model)
            .expect("decompress ok")
            .expect("temp file created");
        let tmp_path = guard.0.clone();
        assert!(tmp_path.is_file(), "expected temp file at {:?}", tmp_path);
        drop(guard);
        assert!(
            !tmp_path.exists(),
            "TempModelFile guard left stray file {:?}",
            tmp_path
        );
    }

    fn parse_wav_i16_16k(wav: &[u8]) -> Option<Vec<i16>> {
        if wav.len() < 44 || &wav[0..4] != b"RIFF" || &wav[8..12] != b"WAVE" {
            return None;
        }
        let mut offset = 12usize;
        while offset + 8 <= wav.len() {
            let chunk_id = &wav[offset..offset + 4];
            let chunk_size =
                u32::from_le_bytes(wav[offset + 4..offset + 8].try_into().ok()?) as usize;
            let data_start = offset + 8;
            let data_end = data_start.checked_add(chunk_size)?.min(wav.len());
            if chunk_id == b"data" {
                let samples = wav[data_start..data_end]
                    .chunks_exact(2)
                    .map(|pair| i16::from_le_bytes([pair[0], pair[1]]))
                    .collect();
                return Some(samples);
            }
            // RIFF chunks are word-aligned (2 bytes).
            offset = data_start + chunk_size + (chunk_size & 1);
        }
        None
    }

    fn synthesize_sapi_wav_pcm(phrase: &str) -> Option<Vec<i16>> {
        #[cfg(not(target_os = "windows"))]
        {
            let _ = phrase;
            None
        }
        #[cfg(target_os = "windows")]
        {
            let wav_path =
                std::env::temp_dir().join(format!("deskdive-sapi-{}.wav", uuid::Uuid::new_v4()));
            let _cleanup = TempModelFile(wav_path.clone());
            let escaped_path = wav_path.to_string_lossy().replace('\'', "''");
            let escaped_phrase = phrase.replace('\'', "''");
            let ps = format!(
                "$ErrorActionPreference='Stop'; \
                 Add-Type -AssemblyName System.Speech; \
                 $s=New-Object System.Speech.Synthesis.SpeechSynthesizer; \
                 $fmt=[System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(16000,[System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,[System.Speech.AudioFormat.AudioChannel]::Mono); \
                 $s.SetOutputToWaveFile('{escaped_path}',$fmt); \
                 $s.Speak('{escaped_phrase}'); \
                 $s.Dispose()"
            );
            let output = std::process::Command::new("powershell")
                .args(["-NoProfile", "-NonInteractive", "-Command", &ps])
                .output()
                .ok()?;
            if !output.status.success() {
                return None;
            }
            let bytes = std::fs::read(&wav_path).ok()?;
            parse_wav_i16_16k(&bytes)
        }
    }

    async fn run_mock_utterance(
        speech: &NativeTinyAsr,
        control_cfg: &crate::control::ControlConfig,
        audio_pcm: &[i16],
        session_tag: &str,
        generation: u64,
    ) -> String {
        use crate::audio::{AudioBackend, MockAudio};

        let mock = Arc::new(MockAudio::new());
        let cancel = tokio_util::sync::CancellationToken::new();
        let ctx = Ctx {
            budget: None,
            memory: Default::default(),
            task_kind: Default::default(),
            command_origin: None,
            session_id: session_tag.into(),
            generation_id: generation,
            deadline: tokio::time::Instant::now() + std::time::Duration::from_secs(60),
            cancellation_token: cancel.clone(),
        };
        let mic_stream = mock
            .capture_16k()
            .filter_map(|frame| futures::future::ready(frame.ok()))
            .boxed();
        let mut events =
            crate::models::speech::open_controlled(speech, ctx, mic_stream, control_cfg);

        // Push 320 ms leading silence, spoken audio, and 2.5 s trailing silence in 20 ms chunks.
        let mut padded = vec![0i16; 5_120];
        padded.extend_from_slice(audio_pcm);
        padded.extend(std::iter::repeat_n(0i16, 40_000));

        let feeder_mock = Arc::clone(&mock);
        let feeder_cancel = cancel.clone();
        let feeder = tokio::spawn(async move {
            for chunk in padded.chunks(320) {
                if feeder_cancel.is_cancelled() {
                    break;
                }
                if feeder_mock.push_capture(chunk.to_vec()).is_err() {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
        });

        let mut finals = Vec::new();
        let deadline = tokio::time::sleep(std::time::Duration::from_secs(30));
        tokio::pin!(deadline);
        loop {
            tokio::select! {
                _ = &mut deadline => {
                    panic!("timed out waiting for Final transcript in {session_tag}");
                }
                next = events.next() => {
                    match next {
                        Some(Ok(SpeechEvent::Final(text))) => {
                            if !text.trim().is_empty() {
                                finals.push(text);
                            }
                        }
                        Some(Ok(SpeechEvent::SpeechEnded)) if !finals.is_empty() => break,
                        Some(Ok(_)) => {}
                        Some(Err(err)) => {
                            panic!("unexpected tinyasr error in {session_tag}: {err}");
                        }
                        None => break,
                    }
                }
            }
        }
        cancel.cancel();
        let _ = feeder.await;
        // Stream drops and exits cleanly without panicking or hanging after cancellation.
        assert!(
            tokio::time::timeout(std::time::Duration::from_secs(2), async {
                while events.next().await.is_some() {}
            })
            .await
            .is_ok(),
            "speech stream failed to shut down cleanly after cancellation"
        );
        finals.join(" ")
    }

    #[tokio::test]
    async fn end_to_end_controlled_speech_decider_and_clean_restart() {
        use crate::models::{AddressabilityVerdict, Decider, LocalDecider};

        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let models_dir = manifest_dir.join("models");
        if !models_dir.join("en-ru-uk.tzf.gz").is_file()
            || !models_dir.join("silero_vad.onnx.gz").is_file()
        {
            return;
        }
        let Some(cmd1_pcm) = synthesize_sapi_wav_pcm("Open Notepad.") else {
            return;
        };
        let Some(cmd2_pcm) = synthesize_sapi_wav_pcm("Close Notepad.") else {
            return;
        };

        let profile = ProfileConfig {
            adapter: "tinyasr".into(),
            model: Some("models/en-ru-uk.tzf.gz".into()),
            config_dir: Some(manifest_dir),
            ..Default::default()
        };
        assert!(crate::models::speech::validate_local_speech_profile(&profile).is_ok());
        let speech = NativeTinyAsr::new(&profile, &Billing::default()).unwrap();

        let mut control_cfg = crate::control::ControlConfig::default();
        control_cfg.wake_enabled = false;
        control_cfg.companion.voice_gate = false;

        let transcript1 =
            run_mock_utterance(&speech, &control_cfg, &cmd1_pcm, "mic-run-1", 1).await;
        let lower1 = transcript1.to_lowercase();
        assert!(
            lower1.contains("open") && lower1.contains("notepad"),
            "expected 'open notepad' in transcript1, got: {transcript1:?}"
        );

        let decider = LocalDecider::default();
        let dec_ctx = Ctx {
            budget: None,
            memory: Default::default(),
            task_kind: Default::default(),
            command_origin: None,
            session_id: "decider-1".into(),
            generation_id: 1,
            deadline: tokio::time::Instant::now() + std::time::Duration::from_secs(5),
            cancellation_token: Default::default(),
        };
        let verdict1 = decider
            .addressability(dec_ctx.clone(), transcript1.clone())
            .await
            .expect("local decider ok");
        assert_eq!(verdict1, AddressabilityVerdict::Command);

        // Immediately restart capture on a fresh MockAudio with the same NativeTinyAsr engine.
        let transcript2 =
            run_mock_utterance(&speech, &control_cfg, &cmd2_pcm, "mic-run-2", 2).await;
        let lower2 = transcript2.to_lowercase();
        assert!(
            lower2.contains("close") && lower2.contains("notepad"),
            "expected 'close notepad' in transcript2, got: {transcript2:?}"
        );
        let verdict2 = decider
            .addressability(dec_ctx, transcript2)
            .await
            .expect("local decider ok");
        assert_eq!(verdict2, AddressabilityVerdict::Command);
    }
}
