"""Controlled head-to-head benchmark: TinyASR 0.1.0 vs prebuilt whisper.cpp (ggml-base.bin).

Uses identical 16 kHz mono WAV recordings, 4 CPU threads, and measures:
- WER & CER (normalized Levenshtein distance)
- Model load time, first partial latency, final latency, RTF
- Peak RAM (Working Set MiB) and CPU seconds (Get-Process)
- Background noise robustness (~10 dB SNR additive noise)
- Proper noun recognition ("Sankalpa") with & without hotwords
"""

from __future__ import annotations

import math
import pathlib
import random
import re
import subprocess
import time
import wave
import struct

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
VAD_PATH = MODELS_DIR / "silero_vad.onnx.gz"
BENCH_EXE = pathlib.Path(r"D:\Users\anany\tools\deskdive-tinyasr-target\release\examples\bench_tinyasr.exe")
WHISPER_CLI = pathlib.Path(r"D:\Users\anany\tools\_bench_whisper\bin\Release\whisper-cli.exe")
WHISPER_MODEL = pathlib.Path(r"D:\Users\anany\tools\_bench_whisper\ggml-base.bin")
TMP_DIR = pathlib.Path(r"D:\Users\anany\tools\_bench_whisper\wavs")
TMP_DIR.mkdir(parents=True, exist_ok=True)


def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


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


def run_monitored(args: list[str]) -> tuple[str, str, float, float]:
    """Run process while sampling Peak WorkingSet64 (MiB) and CPU seconds via PowerShell."""
    ps_args = ",".join("'" + a.replace("'", "''") + "'" for a in args)
    out_file = TMP_DIR / "_stdout.txt"
    err_file = TMP_DIR / "_stderr.txt"
    ps = f"""
$p = Start-Process -FilePath '{args[0]}' -ArgumentList @({','.join("'" + a.replace("'", "''") + "'" for a in args[1:])}) -NoNewWindow -PassThru -RedirectStandardOutput '{out_file}' -RedirectStandardError '{err_file}'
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
    t0 = time.perf_counter()
    res = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, check=True)
    wall = time.perf_counter() - t0
    meta = res.stdout.strip().splitlines()[-1]
    peak = float(re.search(r"PEAK_MIB=([\d.]+)", meta).group(1))
    cpu = float(re.search(r"CPU_S=([\d.]+)", meta).group(1))
    stdout = out_file.read_text(encoding="utf-8", errors="replace") if out_file.exists() else ""
    stderr = err_file.read_text(encoding="utf-8", errors="replace") if err_file.exists() else ""
    return stdout, stderr, peak, cpu


def bench_tinyasr(model_file: str, lang: str, wav: pathlib.Path, hotwords: str | None = None) -> dict:
    args = [str(BENCH_EXE), str(MODELS_DIR / model_file), str(VAD_PATH), lang, str(wav)]
    if hotwords:
        args += ["--hotwords", hotwords]
    out, _err, peak, cpu = run_monitored(args)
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


def bench_whisper(wav: pathlib.Path, lang: str = "en", prompt: str | None = None) -> dict:
    args = [str(WHISPER_CLI), "-m", str(WHISPER_MODEL), "-f", str(wav), "-l", lang, "-t", "4", "-nt", "-np"]
    if prompt:
        args += ["--prompt", prompt]
    t0 = time.perf_counter()
    out, err, peak, cpu = run_monitored(args)
    wall_ms = int((time.perf_counter() - t0) * 1000)
    with wave.open(str(wav), "rb") as w:
        dur = w.getnframes() / float(w.getframerate())
    # whisper.cpp sometimes prints timings to stderr if -np omitted; wall_ms is total incl. load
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


def main() -> None:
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
        clean = TMP_DIR / f"{cid}_base.wav"
        dur = make_sapi_wav(clean, text)
        if noisy:
            np = TMP_DIR / f"{cid}.wav"
            add_noise_wav(clean, np, snr_db=10.0)
            wavs[cid] = (np, text, dur)
        else:
            wavs[cid] = (clean, text, dur)
        print(f"  {cid}: {dur:.2f}s | ref={text!r}")

    print("\n=== ENGLISH HEAD-TO-HEAD RESULTS (4 CPU THREADS) ===")
    agg: dict[str, list[tuple[float, float, float, float, bool]]] = {}
    for cid, (wav, ref, dur) in wavs.items():
        print(f"\n--- Case: {cid} ({dur:.2f}s) ---")
        hw = "Sankalpa" if "wake" in cid or "stop" in cid else None
        runs = [
            bench_tinyasr("en-es-it-pt.tzf.gz", "en", wav, None),
            bench_tinyasr("en-ru-uk.tzf.gz", "en", wav, None),
            bench_whisper(wav, "en", None),
        ]
        if hw:
            runs.append(bench_tinyasr("en-es-it-pt.tzf.gz", "en", wav, hw))
            runs.append(bench_tinyasr("en-ru-uk.tzf.gz", "en", wav, hw))
            runs.append(bench_whisper(wav, "en", hw))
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

    print("\n=== HINDI & KANNADA PACK LOAD/RTF/RAM BENCH (using 5.38s English WAV — native WER requires HI/KN recordings) ===")
    sample_wav = wavs["en_cmd_clean"][0]
    for model_file, lang in [("hi-mr-ur.tzf.gz", "hi"), ("ta-te-kn-ml.tzf.gz", "kn")]:
        r = bench_tinyasr(model_file, lang, sample_wav, None)
        print(f"  {r['engine']:<32} lang={lang} RTF={r['rtf']:.3f} load={r['load_ms']}ms 1st={r['first_partial_ms']}ms final={r['final_ms']}ms peak={r['peak_mib']:.1f}MiB cpu={r['cpu_s']:.2f}s")


if __name__ == "__main__":
    main()
