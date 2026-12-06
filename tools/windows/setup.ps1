# One-time setup of maplebrain on this PC: a private Python environment (.venv) with OpenCV, screen capture
# and PyTorch for NVIDIA GPUs (CUDA 12.8). Run from anywhere:
#     powershell -ExecutionPolicy Bypass -File C:\Users\thoma\neuro\tools\windows\setup.ps1
# Safe to run again (e.g. after a git pull that adds packages).

$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $repo
Write-Host "maplebrain setup in $repo"

function Step($what, [scriptblock]$cmd) {
    Write-Host "`n== $what"
    & $cmd
    if ($LASTEXITCODE -ne 0) { Write-Host "FAILED: $what (exit $LASTEXITCODE)" -ForegroundColor Red; exit 1 }
}

if (-not (Test-Path .venv\Scripts\python.exe)) {
    Step "Creating .venv" { python -m venv .venv }
}
$py = Join-Path $repo ".venv\Scripts\python.exe"
Step "Updating pip" { & $py -m pip install --upgrade pip --quiet }
Step "Installing OpenCV, NumPy, Pillow, screen capture, pytest" {
    & $py -m pip install numpy opencv-python-headless pillow mss dxcam pytest --quiet
}
Step "Installing PyTorch with CUDA (about 3 GB, takes a while)" {
    & $py -m pip install torch --index-url https://download.pytorch.org/whl/cu128
}
Step "Checking the GPU" {
    & $py -c "import torch; ok = torch.cuda.is_available(); print('CUDA GPU:', torch.cuda.get_device_name(0) if ok else 'NOT FOUND - mob finding will run on the CPU (slow)')"
}
Step "Checking maplebrain loads" {
    & $py -c "import maplebrain.__main__, cv2, mss, dxcam; print('maplebrain is ready')"
}
Write-Host "`nDone. Start the bot with tools\windows\start.ps1" -ForegroundColor Green
