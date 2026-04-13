# Install CARLA 0.9.15 Python API for Python 3.9
# Run this after extracting CARLA 0.9.15

Write-Host "=== CARLA 0.9.15 Installation ===" -ForegroundColor Cyan

# Check if CARLA 0.9.15 is extracted
$carlaPath = "C:\CARLA_0.9.15"
if (-not (Test-Path $carlaPath)) {
    Write-Host "ERROR: CARLA 0.9.15 not found at $carlaPath" -ForegroundColor Red
    Write-Host "Please extract CARLA_0.9.15.zip to C:\CARLA_0.9.15" -ForegroundColor Yellow
    Write-Host "Or update this script with the correct path" -ForegroundColor Yellow
    exit 1
}

Write-Host "Found CARLA at: $carlaPath" -ForegroundColor Green

# Find the Python 3.9 wheel
$wheelPath = Get-ChildItem "$carlaPath\PythonAPI\carla\dist\carla-0.9.15-cp39-cp39-win_amd64.whl" -ErrorAction SilentlyContinue
if (-not $wheelPath) {
    Write-Host "ERROR: Python 3.9 wheel not found" -ForegroundColor Red
    Write-Host "Looking for: $carlaPath\PythonAPI\carla\dist\carla-0.9.15-cp39-cp39-win_amd64.whl" -ForegroundColor Yellow
    Write-Host "`nAvailable wheels:" -ForegroundColor Yellow
    Get-ChildItem "$carlaPath\PythonAPI\carla\dist\*.whl" | ForEach-Object { Write-Host "  $_" -ForegroundColor Yellow }
    exit 1
}

Write-Host "`nInstalling CARLA Python API..." -ForegroundColor Green
pip install $wheelPath.FullName

Write-Host "`n=== Verification ===" -ForegroundColor Cyan
python check_gpu.py

Write-Host "`n=== Installation Complete! ===" -ForegroundColor Green
Write-Host "`nNext steps:" -ForegroundColor Yellow
Write-Host "1. Start CARLA server: cd $carlaPath; .\CarlaUE4.exe -carla-rpc-port=2000 -RenderOffScreen" -ForegroundColor White
Write-Host "2. Start training: cd C:\Users\Student2\Desktop\Capstone_project\src; python train.py" -ForegroundColor White
