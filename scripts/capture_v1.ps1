# Capture dataset v1 in chunks, restarting FlightGear between chunks.
#
# FlightGear slows from about 2 s per frame to 10 s per frame after an hour or so of capture.
# This script launches a fresh FlightGear, captures up to $ChunkFrames new frames, closes
# FlightGear, and repeats until every batch in configs/splits.yaml is done. It can be stopped
# and re-run at any time: finished frames are skipped.
#
#   powershell -ExecutionPolicy Bypass -File scripts\capture_v1.ps1
#
# FlightGear is fullscreen while it captures and must stay in front: a minimized window gives
# black frames, which stop the capture with an error.

param(
    [string]$Dataset = "data/v1",
    [int]$ChunkFrames = 1500,
    [double]$Fraction = 1.0,
    [string]$FgExe = "C:\Program Files\FlightGear 2024.1\bin\fgfs.exe",
    [string]$FgRoot = "C:/Users/Admin/FlightGear/Downloads/fgdata_2024_1",
    [int]$Port = 5401
)

$repo = Split-Path -Parent $PSScriptRoot
$python = Join-Path $repo ".venv\Scripts\python.exe"
$fgArgs = @(
    "--fg-root=$FgRoot", "--aircraft=c172p", "--fdm=null", "--airport=VOTV", "--runway=14",
    "--props=socket,bi,100,,$Port,tcp", "--geometry=1920x1080", "--fov=50", "--timeofday=noon",
    "--enable-terrasync", "--disable-ai-traffic", "--disable-real-weather-fetch", "--disable-sound",
    "--prop:/sim/menubar/visibility=false", "--prop:/sim/model/c172p/enable-fog-frost=false"
)

Set-Location $repo
$chunk = 0
while ($true) {
    $chunk += 1
    Write-Host "=== chunk ${chunk}: starting FlightGear ==="
    Get-Process fgfs -ErrorAction SilentlyContinue | Stop-Process -Force -Confirm:$false
    Start-Sleep -Seconds 3
    $fg = Start-Process -FilePath $FgExe -ArgumentList $fgArgs -WorkingDirectory (Split-Path -Parent $FgExe) -PassThru

    # Wait until the property server answers and the scenery is in.
    & $python -c "import sys, time
from chakora.sim.fg_props import FGProps, FGPropsError
deadline = time.time() + 600
while time.time() < deadline:
    try:
        with FGProps(port=$Port, timeout_s=3.0) as fg:
            if fg.get('/sim/fdm-initialized') == 'true' and fg.get('/sim/sceneryloaded') == 'true':
                sys.exit(0)
    except FGPropsError:
        pass
    time.sleep(5)
sys.exit(1)"
    if ($LASTEXITCODE -ne 0) { Write-Host "FlightGear did not come up"; exit 1 }

    & $python scripts\capture_dataset.py --dataset $Dataset --fraction $Fraction --max-frames $ChunkFrames --port $Port
    $code = $LASTEXITCODE
    Stop-Process -Id $fg.Id -Force -Confirm:$false -ErrorAction SilentlyContinue

    if ($code -eq 0) { Write-Host "=== capture complete ==="; break }
    if ($code -ne 3) { Write-Host "=== capture stopped with an error (exit code $code); fix it and re-run ==="; exit $code }
}

& $python scripts\label_qa.py --dataset $Dataset --n 50 | Select-Object -Last 14
& $python scripts\report_phase1.py --dataset $Dataset
