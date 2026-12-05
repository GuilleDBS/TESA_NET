# Script reproducible de compilación Windows 100 % offline (PyInstaller --onedir)
param(
    [switch]$Clean
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$PyInstaller = Join-Path $RepoRoot ".venv\Scripts\pyinstaller.exe"

if (-not (Test-Path $PyInstaller)) {
    throw "No se encontró PyInstaller en $PyInstaller. Instale primero las dependencias: pip install -e .[build]"
}

Push-Location $RepoRoot
try {
    if ($Clean) {
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue "build", "dist"
    }
    & $PyInstaller --noconfirm --clean "packaging\tesa_inspect.spec"
    Write-Host ""
    Write-Host "Compilación completada: $RepoRoot\dist\TESA_NET_Inspect\TESA_NET_Inspect.exe" -ForegroundColor Green
}
finally {
    Pop-Location
}
