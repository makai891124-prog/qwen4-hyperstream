# Build qwen4-hyperstream Release with CUDA sm_89 (Ada Lovelace) + AVX2/FMA
param(
    [string]$CudaComputeCap = "89",
    [switch]$Offline
)
$ErrorActionPreference = "Stop"
$projDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$batPath = Join-Path $projDir "scripts\_build_cuda.bat"
$vcvarsCandidates = @(
    "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
    "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
    "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat",
    "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"
)
$vcvars = $vcvarsCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $vcvars) { throw "Visual Studio 2022 vcvars64.bat not found." }
$offlineFlag = if ($Offline) { "--offline" } else { "" }

$batContent = @"
@echo off
call "$vcvars"
if errorlevel 1 exit /b 1
set "CUDA_COMPUTE_CAP=$CudaComputeCap"
set "NVCC_APPEND_FLAGS=-allow-unsupported-compiler -Xcompiler /D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH"
cd /d "$projDir"
cargo test --release $offlineFlag
if errorlevel 1 exit /b 1
cargo build --release $offlineFlag
if errorlevel 1 exit /b 1
"@

Set-Content -Path $batPath -Value $batContent -Encoding ASCII
cmd.exe /c "`"$batPath`""
$code = $LASTEXITCODE
if ($code -ne 0) {
    throw "CUDA Release build failed with exit code $code"
}
if (-not (Test-Path "$projDir\target\release\qwen4-hyperstream.exe")) {
    throw "Binary was not produced!"
}
Write-Host "Build succeeded: $projDir\target\release\qwen4-hyperstream.exe"
