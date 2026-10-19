#!/bin/bash
# Stops the simulated-capture OCR after pages P01-P08 (48 images), so chain5 continues with
# scoring and the claim check. Run from the repository root.
F=research/eval/ocr/realsim/outputs.jsonl
until [ "$(wc -l < $F 2>/dev/null || echo 0)" -ge 48 ]; do sleep 20; done
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { \$_.CommandLine -match 'realsim.py run' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }"
echo "stopped OCR after $(wc -l < $F) images at $(date +%H:%M)"
