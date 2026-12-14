# OPTIONAL: build llama.cpp Vulkan with the GNU toolchain (MSYS2 UCRT64) -- no Visual Studio.
# Requires: MSYS2 UCRT64 (gcc/g++/make) + LunarG Vulkan SDK, per llama.cpp Windows+Vulkan docs.
# The prebuilt (get_llama_cpp_vulkan.ps1) is strongly preferred unless you need patches.
param(
  [string]$Msys2Root = "D:\MSYS2"
)
$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$UcrtBin = Join-Path $Msys2Root "ucrt64\bin"
if (-not (Test-Path (Join-Path $UcrtBin "gcc.exe"))) {
  throw "MSYS2 UCRT64 gcc not found under $UcrtBin -- pass -Msys2Root or use the prebuilt script instead."
}
if (-not $env:VULKAN_SDK) {
  throw "VULKAN_SDK is not set. Install the LunarG Vulkan SDK (default location) and reopen the shell."
}
$env:PATH = "$UcrtBin;$env:PATH"
$Src = Join-Path $RepoRoot "tools\llama.cpp-src"
if (-not (Test-Path (Join-Path $Src "CMakeLists.txt"))) {
  git clone --depth 1 https://github.com/ggml-org/llama.cpp $Src
}
Push-Location $Src
cmake -B build -G "MinGW Makefiles" -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
if ($LASTEXITCODE -ne 0) { throw "cmake configure failed" }
cmake --build build -j 8
if ($LASTEXITCODE -ne 0) { throw "cmake build failed" }
Pop-Location
Write-Host "Built: $Src\build\bin\llama-cli.exe"
