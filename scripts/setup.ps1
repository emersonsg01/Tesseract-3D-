# Tesseract 3D Studio - prepara o ambiente (Python 3.11 + PyTorch com CUDA + dependencias + interface).
# Uso:  powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 [-Cuda cu128] [-SkipUI]
# (arquivo sem acentos de proposito: o PowerShell 5.1 le .ps1 sem BOM como ANSI)
param(
  [string]$Cuda = "cu128",
  [switch]$SkipUI
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

# Tudo fica dentro da pasta do projeto (nada em AppData).
$env:UV_PYTHON_INSTALL_DIR = Join-Path $Root ".runtime\python"
$env:UV_CACHE_DIR = Join-Path $Root ".runtime\uv-cache"
# O PyTorch com CUDA tem ~2.6 GB: da tempo para conexoes mais lentas.
$env:UV_HTTP_TIMEOUT = "900"

function Invoke-Step([string]$Title, [scriptblock]$Block) {
  Write-Host ""
  Write-Host "==> $Title"
  & $Block
  if ($LASTEXITCODE -ne 0) { throw "Falhou: $Title (codigo $LASTEXITCODE)" }
}

Invoke-Step "Python 3.11" { uv python install 3.11 }
if (-not (Test-Path ".venv\Scripts\python.exe")) {
  Invoke-Step "Ambiente virtual (.venv)" { uv venv .venv --python 3.11 }
}
$py = Join-Path $Root ".venv\Scripts\python.exe"

Invoke-Step "PyTorch ($Cuda)" {
  uv pip install --python $py torch torchvision --index-url "https://download.pytorch.org/whl/$Cuda"
}
Invoke-Step "Dependencias do Tesseract 3D Studio" {
  uv pip install --python $py -e ".[engines,dev]"
}
Invoke-Step "Motor Hunyuan3D-2 (codigo oficial da Tencent)" {
  uv pip install --python $py --no-deps "hy3dgen @ git+https://github.com/Tencent/Hunyuan3D-2"
}

if (-not $SkipUI) {
  Push-Location ui
  try {
    Invoke-Step "Interface: dependencias" { npm install }
    Invoke-Step "Interface: build" { npm run build }
  } finally { Pop-Location }
}

Write-Host ""
Write-Host "Pronto. Para abrir:  .venv\Scripts\python.exe -m tesseract3d"
