$ErrorActionPreference = "Stop"
$folder = $PSScriptRoot
$compiler = Join-Path $folder "tectonic.exe"
$env:TECTONIC_CACHE_DIR = Join-Path $folder ".tectonic-cache"
Push-Location $folder
try {
    for ($pass = 1; $pass -le 3; $pass++) {
        Write-Host "LaTeX pass $pass of 3..."
        & $compiler "Know_Your_Rights_Report.tex" --keep-logs --keep-intermediates
        if ($LASTEXITCODE -ne 0) { throw "LaTeX compilation failed. Review the generated log in this folder." }
    }
    Write-Host "Compiled report: $(Join-Path $folder 'Know_Your_Rights_Report.pdf')"
} finally {
    Pop-Location
}
