# Renames the phone photos in photos\ to P01_phone_flat_<brand>.jpg, P01_phone_angle_<brand>.jpg, ...
# Assumes you took them IN THIS ORDER: P01 flat, P01 slanted, P02 flat, P02 slanted, ... P08 slanted.
# Photos are ordered by the time they were taken (EXIF date, else file date).
#
# 1) Preview only (changes nothing):
#    powershell -ExecutionPolicy Bypass -File rename_photos.ps1
# 2) Really rename:
#    powershell -ExecutionPolicy Bypass -File rename_photos.ps1 -Apply
# Options: -Brand samsung   -Pages 8

param([string]$Brand = "redmi", [int]$Pages = 8, [switch]$Apply)

Add-Type -AssemblyName System.Drawing
$dir = Join-Path $PSScriptRoot "photos"
$files = Get-ChildItem $dir -File | Where-Object { $_.Extension -match '^\.(jpe?g|png|heic)$' -and $_.Name -notmatch '^P\d\d_' }

function TakenAt($f) {
    try {
        $img = [System.Drawing.Image]::FromFile($f.FullName)
        $raw = [System.Text.Encoding]::ASCII.GetString($img.GetPropertyItem(36867).Value).Trim([char]0)
        $img.Dispose()
        return [datetime]::ParseExact($raw, "yyyy:MM:dd HH:mm:ss", $null)
    } catch { return $f.LastWriteTime }
}

$sorted = $files | Sort-Object { TakenAt $_ }
$expected = $Pages * 2
if ($sorted.Count -ne $expected) {
    Write-Host "Found $($sorted.Count) new photos in $dir, expected $expected. Check the folder first." -ForegroundColor Red
    exit 1
}

$i = 0
foreach ($f in $sorted) {
    $page = [math]::Floor($i / 2) + 1
    $kind = if ($i % 2 -eq 0) { "phone_flat" } else { "phone_angle" }
    $new = "P{0:D2}_{1}_{2}{3}" -f $page, $kind, $Brand, $f.Extension.ToLower()
    Write-Host ("{0,-40} -> {1}" -f $f.Name, $new)
    if ($Apply) { Rename-Item $f.FullName $new }
    $i++
}
if (-not $Apply) { Write-Host "`nPreview only. If the list is right, run again with -Apply" -ForegroundColor Yellow }
