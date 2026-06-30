$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $projectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $python)) {
    throw "Create the Python 3.12 environment first: py -3.12 -m venv .venv"
}

$api = Start-Process -FilePath $python `
    -ArgumentList @("-m", "uvicorn", "f1_strategy.api.main:app", "--port", "8000") `
    -WorkingDirectory $projectRoot `
    -PassThru `
    -WindowStyle Hidden

try {
    & $python -m streamlit run (Join-Path $projectRoot "src\f1_strategy\app\main.py")
}
finally {
    Stop-Process -Id $api.Id -ErrorAction SilentlyContinue
}

