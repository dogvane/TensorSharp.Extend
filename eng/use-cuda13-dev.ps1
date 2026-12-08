# Activate the TensorSharp CUDA 13 redist for THIS PowerShell process only.
# Does not change User/Machine environment variables: the machine default
# (CUDA 12.4 / CUDA_PATH) stays as-is for every other terminal and app.
#
#   . .\eng\use-cuda13-dev.ps1
#   . .\eng\use-cuda13-dev.ps1 -Root D:\ai\cuda13
#
# After sourcing, child processes (dotnet test, nvcc, …) see CUDA 13 via
# CUDA_PATH / CUDA_HOME and PATH. Close the shell to go back to 12.4.
param(
    [string] $Root = $(if ($env:TENSORSHARP_CUDA13_ROOT) { $env:TENSORSHARP_CUDA13_ROOT } else { "D:\ai\cuda13" })
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path -LiteralPath $Root).Path
$bin = Join-Path $Root "bin"
$binArch = Join-Path $bin "x64"
if (-not (Test-Path -LiteralPath (Join-Path $bin "nvcc.exe"))) {
    throw "nvcc.exe not found under '$bin'. Pass -Root to the CUDA 13 redist from eng/install-cuda-redist.py."
}
if (-not (Test-Path -LiteralPath (Join-Path $binArch "cublas64_13.dll"))) {
    throw "cublas64_13.dll not found under '$binArch'."
}

$env:CUDA_PATH = $Root
$env:CUDA_HOME = $Root
$env:CUDACXX = Join-Path $bin "nvcc.exe"
# Prefer 13 for this session only; keep the rest of PATH (including any 12.4 bins) after.
$env:Path = "$binArch;$bin;$env:Path"

Write-Host "CUDA 13 (dev session): CUDA_PATH=$Root"
Write-Host "  PATH prepended: $binArch ; $bin"
Write-Host "  Machine/User defaults unchanged; open a new shell for CUDA 12.4 again."
Write-Host "  Backend build example: dotnet build TensorSharp.Backends.Cuda -p:CudaNvcc=`"$($env:CUDACXX)`""
Write-Host "  Conv kernels stay on 12.4 unless you pass -p:ConvCudaRoot=... (see TensorSharp.Ops.Conv.csproj)."
