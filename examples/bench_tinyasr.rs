//! Benchmark native tinyASR streaming directly with DeskDive's exact 16 kHz / 20 ms frame cadence.
//! Run:
//!   cargo run --release --features tinyasr --example bench_tinyasr -- <model.tzf.gz> <vad.onnx.gz> <lang> <wav>

use std::io::Read;
use std::path::Path;
use std::time::Instant;

use flate2::read::GzDecoder;
use tinyasr::{Event, Files, Models, Options, Session};

fn read_maybe_gz(path: &Path) -> Vec<u8> {
    let raw = std::fs::read(path).expect("read file");
    if path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("gz"))
        || (raw.len() >= 2 && raw[0] == 0x1f && raw[1] == 0x8b)
    {
        let mut dec = GzDecoder::new(raw.as_slice());
        let mut out = Vec::new();
        dec.read_to_end(&mut out).expect("gzip decode");
        out
    } else {
        raw
    }
}

fn read_wav_16k_f32(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).expect("read wav");
    let mut pos = 12;
    let mut sr = 16000u32;
    let mut ch = 1usize;
    let mut bits = 16u16;
    let mut data: &[u8] = &[];
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let sz = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        if pos + sz > bytes.len() {
            if id == b"data" {
                data = &bytes[pos..];
            }
            break;
        }
        if id == b"fmt " && sz >= 16 {
            ch = u16::from_le_bytes([bytes[pos + 2], bytes[pos + 3]]) as usize;
            sr = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap());
            bits = u16::from_le_bytes([bytes[pos + 14], bytes[pos + 15]]);
        } else if id == b"data" {
            data = &bytes[pos..pos + sz];
            break;
        }
        pos += sz + (sz & 1);
    }
    assert_eq!(bits, 16, "expected 16-bit PCM WAV");
    let interleaved: Vec<f32> = data
        .chunks_exact(2)
        .map(|b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32768.0)
        .collect();
    let mono: Vec<f32> = interleaved
        .chunks_exact(ch.max(1))
        .map(|c| c.iter().sum::<f32>() / ch.max(1) as f32)
        .collect();
    if sr == 16000 {
        return mono;
    }
    let ratio = sr as f64 / 16000.0;
    let n = (mono.len() as f64 / ratio).round() as usize;
    (0..n)
        .map(|i| {
            let src = i as f64 * ratio;
            let idx = src.floor() as usize;
            let frac = (src - idx as f64) as f32;
            let a = mono.get(idx).copied().unwrap_or(0.0);
            let b = mono.get(idx + 1).copied().unwrap_or(a);
            a + (b - a) * frac
        })
        .collect()
}

fn join_words(words: &[tinyasr::Word]) -> String {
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
    out
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 4 {
        eprintln!(
            "usage: bench_tinyasr <model.tzf.gz> <vad.onnx.gz> <lang> <wav> [--hotwords a,b] [--threads n]"
        );
        std::process::exit(2);
    }
    let (model_p, vad_p, lang, wav_p) = (
        Path::new(&args[0]),
        Path::new(&args[1]),
        &args[2],
        Path::new(&args[3]),
    );
    let mut hotwords: Vec<String> = Vec::new();
    let mut threads: usize = std::env::var("TINYASR_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(4)
        .max(1);
    let mut i = 4;
    while i < args.len() {
        if args[i] == "--hotwords"
            && let Some(val) = args.get(i + 1)
        {
            hotwords = val
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned)
                .collect();
            i += 2;
        } else if args[i] == "--threads"
            && let Some(val) = args.get(i + 1)
        {
            threads = val.parse::<usize>().unwrap_or(threads).max(1);
            i += 2;
        } else {
            i += 1;
        }
    }
    let audio = read_wav_16k_f32(wav_p);
    let audio_s = audio.len() as f64 / 16000.0;

    let t_load = Instant::now();
    let asr_bytes = read_maybe_gz(model_p);
    let vad_bytes = read_maybe_gz(vad_p);
    let mut models = Models::load(Files {
        asr: &asr_bytes,
        vad: &vad_bytes,
    })
    .expect("load tinyasr");
    models.set_threads(threads);
    let load_ms = t_load.elapsed().as_millis();

    let t_stream = Instant::now();
    let mut session = Session::new(&models, lang, Options::default()).expect("session");
    if !hotwords.is_empty() {
        let refs: Vec<&str> = hotwords.iter().map(String::as_str).collect();
        session.set_context_phrases(&refs, tinyasr::DEFAULT_CONTEXT_SCORE);
    }
    let mut first_partial_ms: Option<u128> = None;
    let mut commits = Vec::new();
    let mut last_partial = String::new();

    for chunk in audio.chunks(320) {
        for ev in session.push(chunk) {
            match ev {
                Event::Partial { open, tail } => {
                    let mut all = open;
                    all.extend(tail);
                    let txt = join_words(&all);
                    if !txt.is_empty() {
                        first_partial_ms.get_or_insert_with(|| t_stream.elapsed().as_millis());
                        last_partial = txt;
                    }
                }
                Event::Commit(words) | Event::Replace(words) => {
                    let txt = join_words(&words);
                    if !txt.is_empty() {
                        commits.push(txt);
                    }
                }
                Event::Eou { .. } => {}
            }
        }
    }
    for ev in session.finish() {
        if let Event::Commit(words) | Event::Replace(words) = ev {
            let txt = join_words(&words);
            if !txt.is_empty() {
                commits.push(txt);
            }
        }
    }
    let total_ms = t_stream.elapsed().as_millis();
    let rtf = (total_ms as f64 / 1000.0) / audio_s.max(0.001);
    let final_text = if commits.is_empty() {
        last_partial
    } else {
        commits.join(" ")
    };

    println!(
        "lang={lang} langs={:?} model_raw_mib={:.2} vad_raw_mib={:.2} audio_s={audio_s:.2} load_ms={load_ms} first_partial_ms={:?} final_ms={total_ms} rtf={rtf:.4} speed_x={:.1}x text={final_text:?}",
        models.langs(),
        asr_bytes.len() as f64 / (1024.0 * 1024.0),
        vad_bytes.len() as f64 / (1024.0 * 1024.0),
        first_partial_ms,
        if rtf > 0.0 { 1.0 / rtf } else { 0.0 },
    );
}
