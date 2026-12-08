# Unit tests for TensorSharp.Ops.Conv (CPU always; CUDA tests skip when no usable CUDA 13 runtime).
#
# Build: TensorSharpSkipCudaPtx=true so a machine whose default toolkit is CUDA 12.4
# can still compile (backend PTX is not rebuilt). Conv's own kernels still load from
# the pack's committed/compiled PTX.
#
# Runtime (this process only): if D:\ai\cuda13 (or TENSORSHARP_CUDA13_ROOT) has
# cublas64_13.dll, prepend its bin\x64 and set CUDA_PATH for the test host so
# CudaAllocator can load CUDA 13 cuBLAS without changing the User/Machine PATH
# (system default stays 12.4). Override with -NoCuda13Dev to force the skip path.
param(
    [switch] $NoCuda13Dev
)

$ErrorActionPreference = "Stop"
$cuda13 = if ($env:TENSORSHARP_CUDA13_ROOT) { $env:TENSORSHARP_CUDA13_ROOT } else { "D:\ai\cuda13" }
$cublas13 = Join-Path $cuda13 "bin\x64\cublas64_13.dll"
if (-not $NoCuda13Dev -and (Test-Path -LiteralPath $cublas13)) {
    $root = (Resolve-Path -LiteralPath $cuda13).Path
    $bin = Join-Path $root "bin"
    $binArch = Join-Path $bin "x64"
    $env:CUDA_PATH = $root
    $env:CUDA_HOME = $root
    $env:Path = "$binArch;$bin;$env:Path"
    Write-Host "Conv tests: using CUDA 13 redist at $root for this process only (system default unchanged)."
}

dotnet test "$PSScriptRoot\TensorSharp.Ops.Conv.Tests.csproj" @args -p:TensorSharpSkipCudaPtx=true
