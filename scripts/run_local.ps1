# pintoss local runner (Windows, Intel Iris Xe Vulkan or CPU fallback).
# Usage: .\scripts\run_local.ps1 -Model .\gpt-oss-20b-pintoss-iq2-mix.gguf [-Ngl 99] [-Ctx 8192] [-Threads 4]
param(
  [Parameter(Mandatory=$true)][string]$Model,
  [int]$Ngl = 99,
  [int]$Ctx = 8192,
  [int]$Threads = 4,
  [string]$Binary = ""
)
$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if (-not $Binary) { $Binary = Join-Path $RepoRoot "tools\llama.cpp\llama-cli.exe" }
if (-not (Test-Path $Model)) { throw "Model not found: $Model" }
if (-not (Test-Path $Binary)) {
  Write-Host "llama-cli not at $Binary -- downloading Vulkan prebuilt into tools\..."
  & (Join-Path $PSScriptRoot "get_llama_cpp_vulkan.ps1") -DestDir (Join-Path $RepoRoot "tools\llama.cpp")
}
if (-not (Test-Path $Binary)) { throw "llama-cli still not found at $Binary after download attempt" }
Write-Host "Devices (expect an Intel Vulkan line for GPU runs):"
& $Binary --list-devices
Write-Host "RAM-aware context suggestion: python -m pintoss local-commands <model.gguf>"
& $Binary -m $Model -ngl $Ngl -c $Ctx --cache-type-k q8_0 --cache-type-v q8_0 -t $Threads
