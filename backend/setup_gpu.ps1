# Creates a Python 3.12 venv with CUDA PyTorch for GPU training.
$ErrorActionPreference = "Stop"
$BackendDir = $PSScriptRoot
$VenvDir = Join-Path $BackendDir "venv"
$ReqFile = Join-Path $BackendDir "requirements.txt"

function Find-Python312 {
    $candidates = @(
        (Get-Command py -ErrorAction SilentlyContinue | ForEach-Object { "py -3.12" }),
        "C:\Python312\python.exe",
        "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe"
    )
    foreach ($cmd in @("py -3.12 -c ""import sys; print(sys.executable)""")) {
        try {
            $exe = Invoke-Expression $cmd 2>$null
            if ($exe -and (Test-Path $exe)) { return $exe }
        } catch {}
    }
    return $null
}

$python312 = Find-Python312
if (-not $python312) {
    Write-Host "Python 3.12 not found. Installing via winget..."
    winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
    $python312 = Find-Python312
    if (-not $python312) {
        throw "Python 3.12 is required. Install from https://www.python.org/downloads/"
    }
}

Write-Host "Using: $python312"
& $python312 -m venv $VenvDir
$pip = Join-Path $VenvDir "Scripts\pip.exe"
$python = Join-Path $VenvDir "Scripts\python.exe"

& $pip install --upgrade pip
& $pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
& $pip install -r $ReqFile

Write-Host ""
& $python -c "import torch; print('torch', torch.__version__); print('cuda', torch.cuda.is_available()); print('gpu', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'n/a')"
Write-Host ""
Write-Host "Done. Start the app with:"
Write-Host "  backend\venv\Scripts\python backend\app.py"
