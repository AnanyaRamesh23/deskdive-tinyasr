<#
.SYNOPSIS
  Download TinyASR model packs externally into models\ with SHA-256 verification.
.EXAMPLE
  powershell -ExecutionPolicy Bypass -Command "& '.\scripts\fetch_tinyasr_models.ps1' -Packs en-ru,vad"
  powershell -ExecutionPolicy Bypass -Command "& '.\scripts\fetch_tinyasr_models.ps1' -Packs en,hi,kn,vad,lid"
#>
param(
  [string[]]$Packs = @("en", "vad"),
  [string]$OutDir = ""
)

$ErrorActionPreference = "Stop"
if (-not $OutDir) {
  $OutDir = Join-Path (Split-Path $PSScriptRoot -Parent) "models"
}
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

# Accept both PowerShell arrays (-Command ... -Packs en,vad) and single comma-joined strings (-File ... -Packs en,vad).
$Packs = @($Packs | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ })

$BaseUrl = "https://raw.githubusercontent.com/dkaraush/tinyasr/main/models"
$Manifest = @{
  "en"    = @{ File = "en-es-it-pt.tzf.gz"; Sha256 = "7f2dcfcf16abd076769291aff538afa48ae08697c1ec69b90c7b9896f28b2e20"; Desc = "English/ES/IT/PT (TZF3, 30.71 MiB)" }
  "en-ru" = @{ File = "en-ru-uk.tzf.gz";    Sha256 = "5215d4e6c90b9c119f1267862d83833ba5b6ea9c28c5df4ebefe4265e26f2f53"; Desc = "English/RU/UK (TZF3, 31.85 MiB)" }
  "hi"    = @{ File = "hi-mr-ur.tzf.gz";    Sha256 = "5f537351717b1770462a9d5b5c073e02a8f861b7610afcf517f7b7127cff3840"; Desc = "Hindi/Marathi/Urdu (TZF6, 30.37 MiB)" }
  "kn"    = @{ File = "ta-te-kn-ml.tzf.gz"; Sha256 = "650a602c38c3472f0edc7aed79419fa059dc1b8887dc2e49e2333503add04853"; Desc = "Tamil/Telugu/Kannada/Malayalam (TZF7, 36.95 MiB)" }
  "vad"   = @{ File = "silero_vad.onnx.gz"; Sha256 = "4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13"; Desc = "Silero VAD (ONNX, 1.85 MiB)" }
  "lid"   = @{ File = "tinylid.bin.gz";     Sha256 = "3c5a84e8ef21c8245f07a9fe1f3ea2c0bf1366b2a2db7ecc26668d491ecf8e79"; Desc = "tinyLID 78-language ID (3.70 MiB)" }
}

if ($Packs -contains "all") {
  $Packs = @("en", "en-ru", "hi", "kn", "vad", "lid")
}

foreach ($pack in $Packs) {
  $key = $pack.Trim().ToLowerInvariant()
  if (-not $Manifest.ContainsKey($key)) {
    throw "Unknown pack '$pack'. Valid packs: en, en-ru, hi, kn, vad, lid, all"
  }
  $entry = $Manifest[$key]
  $dest = Join-Path $OutDir $entry.File
  if (Test-Path $dest) {
    $existing = (Get-FileHash -Path $dest -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($existing -eq $entry.Sha256) {
      Write-Host "[OK] $($entry.File) already verified ($($entry.Desc))"
      continue
    }
    Write-Host "[WARN] $($entry.File) checksum mismatch; re-downloading..."
  }
  $part = "$dest.part"
  $url = "$BaseUrl/$($entry.File)"
  Write-Host "[DL] $($entry.File) — $($entry.Desc)"
  & curl.exe -fsSL --retry 2 -o $part $url
  if ($LASTEXITCODE -ne 0) {
    Remove-Item -Force $part -ErrorAction SilentlyContinue
    throw "Download failed for $($entry.File) (curl.exe exited with $LASTEXITCODE)"
  }
  $actual = (Get-FileHash -Path $part -Algorithm SHA256).Hash.ToLowerInvariant()
  if ($actual -ne $entry.Sha256) {
    Remove-Item -Force $part -ErrorAction SilentlyContinue
    throw "SHA-256 verification failed for $($entry.File)! expected=$($entry.Sha256) actual=$actual"
  }
  Move-Item -Force $part $dest
  Write-Host "[VERIFIED] $($entry.File) (sha256=$actual)"
}
