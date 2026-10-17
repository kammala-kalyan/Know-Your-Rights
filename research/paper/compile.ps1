# Builds main.pdf from main.tex + refs.bib with the bundled Tectonic compiler.
# Usage (from any folder):  powershell -ExecutionPolicy Bypass -File research\paper\compile.ps1
# Tectonic runs LaTeX and BibTeX as many times as needed and downloads missing
# packages on the first run (internet needed once; later runs work offline).

$ErrorActionPreference = "Stop"
$paper = $PSScriptRoot
$tectonic = Join-Path $paper "tools\tectonic\tectonic.exe"

if (-not (Test-Path $tectonic)) {
    Write-Host "Tectonic not found, downloading..."
    $dir = Split-Path $tectonic
    New-Item -ItemType Directory -Force $dir | Out-Null
    $url = "https://github.com/tectonic-typesetting/tectonic/releases/download/tectonic%400.15.0/tectonic-0.15.0-x86_64-pc-windows-msvc.zip"
    Invoke-WebRequest -Uri $url -OutFile "$dir\tectonic.zip" -UseBasicParsing
    Expand-Archive -Force "$dir\tectonic.zip" $dir
    Remove-Item "$dir\tectonic.zip"
}

# Keep the package cache inside the repo folder instead of the C: drive.
$env:TECTONIC_CACHE_DIR = Join-Path $paper "tools\tectonic\cache"

Push-Location $paper
try {
    & $tectonic main.tex --keep-logs
    if ($LASTEXITCODE -ne 0) { throw "Compilation failed; see main.log" }
    Write-Host "Done: $(Join-Path $paper 'main.pdf')"
} finally {
    Pop-Location
}
