@echo off
rem Double-click to build main.pdf (calls compile.ps1).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0compile.ps1"
pause
