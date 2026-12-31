"""Controlled head-to-head benchmark: TinyASR 0.1.0 vs optional whisper.cpp (ggml-base.bin).

Uses identical 16 kHz mono WAV recordings and measures:
- WER & CER (Unicode-safe NFKC normalization + Levenshtein distance)
- Model load time, first partial latency, final latency, RTF
- Peak RAM (Working Set MiB) and CPU seconds (Get-Process)
- Background noise robustness (~10 dB SNR additive noise)
- Proper noun recognition ("Sankalpa") with & without hotwords
- Optional Hindi/Kannada native WAV manifests when provided
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import re
import struct
import subprocess
import tempfile
import time
import unicodedata
import wave

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = ROOT / "models"


def default_bench_exe() -> pathlib.Path:
    for candidate in [
        ROOT / "target" / "release" / "examples" / "bench_tinyasr.exe",
        ROOT / "target" / "debug" / "examples" / "bench_tinyasr.exe",
        ROOT / "target" / "release" / "examples" / "bench_tinyasr",
        ROOT / "target" / "debug" / "examples" / "bench_tinyasr",
    ]:
        if candidate.is_file():
            return candidate
    return ROOT / "target" / "release" / "examples" / "bench_tinyasr.exe"


def normalize(text: str) -> str:
    """Unicode-aware normalization preserving Latin, Devanagari, Kannada, and combining marks."""
    text = unicodedata.normalize("NFKC", text).casefold()
    chars: list[str] = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat[0] in ("P", "S", "C") or ch.isspace():
            chars.append(" ")
        else:
            chars.append(ch)
    return re.sub(r"\s+", " ", "".join(chars)).strip()


def levenshtein(a: list[str] | str, b: list[str] | str) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[n]


def wer_cer(ref: str, hyp: str) -> tuple[float, float]:
    rn, hn = normalize(ref), normalize(hyp)
    rw, hw = rn.split(), hn.split()
    wer = (levenshtein(rw, hw) / max(1, len(rw))) * 100.0
    cer = (levenshtein(rn, hn) / max(1, len(rn))) * 100.0
    return wer, cer


def make_sapi_wav(path: pathlib.Path, text: str, voice: str | None = None) -> float:
    ps_voice = f'$s.SelectVoice("{voice}"); ' if voice else ""
    cmd = (
        f'Add-Type -AssemblyName System.Speech; '
        f'$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; '
        f'{ps_voice}'
        f'$f = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, 16, 1); '
        f'$s.SetOutputToWaveFile("{path}", $f); '
        f'$s.Speak("{text}"); '
        f'$s.Dispose()'
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", cmd], check=True)
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def add_noise_wav(src: pathlib.Path, dst: pathlib.Path, snr_db: float = 10.0) -> None:
    with wave.open(str(src), "rb") as w:
        params = w.getparams()
        raw = w.readframes(w.getnframes())
    samples = list(struct.unpack("<" + "h" * (len(raw) // 2), raw))
    sig_power = sum(s * s for s in samples) / max(1, len(samples))
    noise_std = math.sqrt(sig_power / (10.0 ** (snr_db / 10.0)))
    rng = random.Random(42)
    noisy = [max(-32768, min(32767, int(s + rng.gauss(0.0, noise_std)))) for s in samples]
    with wave.open(str(dst), "wb") as w:
        w.setparams(params)
        w.writeframes(struct.pack("<" + "h" * len(noisy), *noisy))


def run_monitored(args: list[str], tmp_dir: pathlib.Path) -> tuple[str, str, float, float]:
    """Run process while sampling Peak WorkingSet64 (MiB) and CPU seconds via PowerShell."""
    out_file = tmp_dir / "_stdout.txt"
    err_file = tmp_dir / "_stderr.txt"
    ps_args = ",".join("'" + a.replace("'", "''") + "'" for a in args[1:])
    ps = f"""
$p = Start-Process -FilePath '{args[0]}' -ArgumentList @({ps_args}) -NoNewWindow -PassThru -RedirectStandardOutput '{out_file}' -RedirectStandardError '{err_file}'
$peak = 0.0
$cpu = 0.0
while (-not $p.HasExited) {{
  try {{
    $p.Refresh()
    $ws = $p.WorkingSet64 / 1MB
    if ($ws -gt $peak) {{ $peak = $ws }}
    $c = $p.CPU
    if ($c -gt $cpu) {{ $cpu = $c }}
  }} catch {{}}
  Start-Sleep -Milliseconds 20
}}
try {{
  $p.Refresh()
  $ws = $p.WorkingSet64 / 1MB
  if ($ws -gt $peak) {{ $peak = $ws }}
  $c = $p.CPU
  if ($c -gt $cpu) {{ $cpu = $c }}
}} catch {{}}
Write-Output ("PEAK_MIB=" + [math]::Round($peak, 1) + " CPU_S=" + [math]::Round($cpu, 3) + " EXIT=" + $p.ExitCode)
"""
    res = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps],
        capture_output=True,
        text=True,
        check=True,
    )
    meta = res.stdout.strip().splitlines()[-1]
    peak = float(re.search(r"PEAK_MIB=([\d.]+)", meta).group(1))
    cpu = float(re.search(r"CPU_S=([\d.]+)", meta).group(1))
    stdout = out_file.read_text(encoding="utf-8", errors="replace") if out_file.exists() else ""
    stderr = err_file.read_text(encoding="utf-8", errors="replace") if err_file.exists() else ""
    return stdout, stderr, peak, cpu


def bench_tinyasr(
    bench_exe: pathlib.Path,
    models_dir: pathlib.Path,
    vad_path: pathlib.Path,
    tmp_dir: pathlib.Path,
    model_file: str,
    lang: str,
    wav: pathlib.Path,
    threads: int,
    hotwords: str | None = None,
) -> dict:
    args = [
        str(bench_exe),
        str(models_dir / model_file),
        str(vad_path),
        lang,
        str(wav),
        "--threads",
        str(threads),
    ]
    if hotwords:
        args += ["--hotwords", hotwords]
    out, _err, peak, cpu = run_monitored(args, tmp_dir)
    line = out.strip().splitlines()[-1]
    load_ms = int(re.search(r"load_ms=(\d+)", line).group(1))
    fp_m = re.search(r"first_partial_ms=Some\((\d+)\)", line)
    first_partial = int(fp_m.group(1)) if fp_m else None
    final_ms = int(re.search(r"final_ms=(\d+)", line).group(1))
    rtf = float(re.search(r"rtf=([\d.]+)", line).group(1))
    txt_m = re.search(r'text="(.*)"$', line)
    text = txt_m.group(1) if txt_m else ""
    return {
        "engine": f"tinyasr:{model_file}" + ("+hw" if hotwords else ""),
        "load_ms": load_ms,
        "first_partial_ms": first_partial,
        "final_ms": final_ms,
        "rtf": rtf,
        "peak_mib": peak,
        "cpu_s": cpu,
        "text": text,
    }


def bench_whisper(
    whisper_cli: pathlib.Path,
    whisper_model: pathlib.Path,
    tmp_dir: pathlib.Path,
    wav: pathlib.Path,
    threads: int,
    lang: str = "en",
    prompt: str | None = None,
) -> dict:
    args = [
        str(whisper_cli),
        "-m",
        str(whisper_model),
        "-f",
        str(wav),
        "-l",
        lang,
        "-t",
        str(threads),
        "-nt",
        "-np",
    ]
    if prompt:
        args += ["--prompt", prompt]
    t0 = time.perf_counter()
    out, _err, peak, cpu = run_monitored(args, tmp_dir)
    wall_ms = int((time.perf_counter() - t0) * 1000)
    with wave.open(str(wav), "rb") as w:
        dur = w.getnframes() / float(w.getframerate())
    text = " ".join(ln.strip() for ln in out.splitlines() if ln.strip())
    return {
        "engine": "whisper.cpp:base" + ("+prompt" if prompt else ""),
        "load_ms": None,
        "first_partial_ms": None,
        "final_ms": wall_ms,
        "rtf": round((wall_ms / 1000.0) / max(0.001, dur), 4),
        "peak_mib": peak,
        "cpu_s": cpu,
        "text": text,
    }


def run_self_test() -> None:
    assert normalize("Open Notepad and type «Hello World»!") == "open notepad and type hello world"
    hi_wer, hi_cer = wer_cer("संकल्प नोटपैड खोलो।", "संकल्प नोटपैड खोलो")
    assert hi_wer == 0.0 and hi_cer == 0.0, (hi_wer, hi_cer)
    kn_wer, kn_cer = wer_cer("ಸಂಕಲ್ಪ ನೋಟ್‌ಪ್ಯಾಡ್ ತೆರೆಯಿರಿ.", "ಸಂಕಲ್ಪ ನೋಟ್‌ಪ್ಯಾಡ್ ತೆರೆಯಿರಿ")
    assert kn_wer == 0.0 and kn_cer == 0.0, (kn_wer, kn_cer)
    print("Unicode WER/CER normalization self-test passed (EN/HI/KN).")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark TinyASR packs (and optional whisper.cpp).")
    p.add_argument("--models-dir", type=pathlib.Path, default=DEFAULT_MODELS_DIR)
    p.add_argument("--bench-exe", type=pathlib.Path, default=default_bench_exe())
    p.add_argument("--whisper-cli", type=pathlib.Path, default=None)
    p.add_argument("--whisper-model", type=pathlib.Path, default=None)
    p.add_argument("--tmp-dir", type=pathlib.Path, default=None)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--manifest", type=pathlib.Path, default=None, help="Optional JSON list of {lang, model, wav, ref} for native WER")
    p.add_argument("--self-test", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_test:
        run_self_test()
        return

    models_dir: pathlib.Path = args.models_dir
    vad_path = models_dir / "silero_vad.onnx.gz"
    if not args.bench_exe.is_file():
        raise SystemExit(f"bench_tinyasr executable not found at {args.bench_exe} (build with `cargo build --release --example bench_tinyasr`)")
    if not vad_path.is_file():
        raise SystemExit(f"Silero VAD model not found at {vad_path}")

    has_whisper = bool(args.whisper_cli and args.whisper_model and args.whisper_cli.is_file() and args.whisper_model.is_file())
    en_packs = [f for f in ("en-ru-uk.tzf.gz", "en-es-it-pt.tzf.gz") if (models_dir / f).is_file()]
    if not en_packs:
        raise SystemExit(f"No English TinyASR model pack found in {models_dir}")

    with tempfile.TemporaryDirectory(prefix="deskdive_bench_") as auto_tmp:
        tmp_dir = args.tmp_dir if args.tmp_dir else pathlib.Path(auto_tmp)
        tmp_dir.mkdir(parents=True, exist_ok=True)

        cases = [
            ("en_cmd_clean", "Open Notepad and type hello world. What is on my screen right now?", False),
            ("en_cmd_noisy_10db", "Open Notepad and type hello world. What is on my screen right now?", True),
            ("en_wake_clean", "Sankalpa, open the browser and draw a box around the login button.", False),
            ("en_wake_noisy_10db", "Sankalpa, open the browser and draw a box around the login button.", True),
            ("en_stop_clean", "Sankalpa stop.", False),
        ]

        print("=== GENERATING IDENTICAL 16kHz MONO WAV TEST SET ===")
        wavs: dict[str, tuple[pathlib.Path, str, float]] = {}
        for cid, text, noisy in cases:
            clean = tmp_dir / f"{cid}_base.wav"
            dur = make_sapi_wav(clean, text)
            if noisy:
                np = tmp_dir / f"{cid}.wav"
                add_noise_wav(clean, np, snr_db=10.0)
                wavs[cid] = (np, text, dur)
            else:
                wavs[cid] = (clean, text, dur)
            print(f"  {cid}: {dur:.2f}s | ref={text!r}")

        print(f"\n=== ENGLISH HEAD-TO-HEAD RESULTS ({args.threads} CPU THREADS) ===")
        agg: dict[str, list[tuple[float, float, float, float, bool]]] = {}
        for cid, (wav, ref, dur) in wavs.items():
            print(f"\n--- Case: {cid} ({dur:.2f}s) ---")
            hw = "Sankalpa" if "wake" in cid or "stop" in cid else None
            runs = [
                bench_tinyasr(args.bench_exe, models_dir, vad_path, tmp_dir, pack, "en", wav, args.threads, None)
                for pack in en_packs
            ]
            if has_whisper:
                runs.append(bench_whisper(args.whisper_cli, args.whisper_model, tmp_dir, wav, args.threads, "en", None))
            if hw:
                for pack in en_packs:
                    runs.append(bench_tinyasr(args.bench_exe, models_dir, vad_path, tmp_dir, pack, "en", wav, args.threads, hw))
                if has_whisper:
                    runs.append(bench_whisper(args.whisper_cli, args.whisper_model, tmp_dir, wav, args.threads, "en", hw))
            for r in runs:
                wer, cer = wer_cer(ref, r["text"])
                has_kw = ("sankalpa" in normalize(r["text"])) if ("sankalpa" in ref.lower()) else True
                agg.setdefault(r["engine"], []).append((wer, cer, r["rtf"], r["peak_mib"], has_kw))
                print(
                    f"  {r['engine']:<32} WER={wer:5.1f}% CER={cer:5.1f}% "
                    f"RTF={r['rtf']:.3f} load={r['load_ms']}ms 1st={r['first_partial_ms']}ms "
                    f"total={r['final_ms']}ms peak={r['peak_mib']:.1f}MiB cpu={r['cpu_s']:.2f}s "
                    f"kw={has_kw} | {r['text']!r}"
                )

        print("\n=== AGGREGATE SUMMARY (ENGLISH) ===")
        for eng, vals in agg.items():
            n = len(vals)
            avg_wer = sum(v[0] for v in vals) / n
            avg_cer = sum(v[1] for v in vals) / n
            avg_rtf = sum(v[2] for v in vals) / n
            max_ram = max(v[3] for v in vals)
            kw_hits = sum(1 for v in vals if v[4])
            print(f"  {eng:<32} n={n} avg_WER={avg_wer:5.2f}% avg_CER={avg_cer:5.2f}% avg_RTF={avg_rtf:.3f} max_RAM={max_ram:.1f}MiB kw_ok={kw_hits}/{n}")

        sample_wav = wavs["en_cmd_clean"][0]
        for model_file, lang in [("hi-mr-ur.tzf.gz", "hi"), ("ta-te-kn-ml.tzf.gz", "kn")]:
            if not (models_dir / model_file).is_file():
                continue
            r = bench_tinyasr(args.bench_exe, models_dir, vad_path, tmp_dir, model_file, lang, sample_wav, args.threads, None)
            print(f"  [TIMING/RAM ONLY - unverified native WER] {r['engine']:<32} lang={lang} RTF={r['rtf']:.3f} load={r['load_ms']}ms 1st={r['first_partial_ms']}ms final={r['final_ms']}ms peak={r['peak_mib']:.1f}MiB cpu={r['cpu_s']:.2f}s")

        if args.manifest and args.manifest.is_file():
            items = json.loads(args.manifest.read_text(encoding="utf-8"))
            print(f"\n=== NATIVE MANIFEST WER ({len(items)} clips) ===")
            for item in items:
                r = bench_tinyasr(
                    args.bench_exe,
                    models_dir,
                    vad_path,
                    tmp_dir,
                    item["model"],
                    item["lang"],
                    pathlib.Path(item["wav"]),
                    args.threads,
                    item.get("hotwords"),
                )
                wer, cer = wer_cer(item["ref"], r["text"])
                print(f"  [{item['lang']}] {item['wav']} WER={wer:5.1f}% CER={cer:5.1f}% RTF={r['rtf']:.3f} | {r['text']!r}")


if __name__ == "__main__":
    main()
