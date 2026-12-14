# pintoss-runtime build on Windows 11 (GNU toolchain; no Visual Studio required).
$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
  throw "cargo not found. Install Rust (GNU toolchain) via rustup: https://rustup.rs"
}
Push-Location $RepoRoot
cargo build --release --manifest-path runtime\Cargo.toml
if ($LASTEXITCODE -ne 0) { throw "cargo build failed" }
Pop-Location
$exe = Join-Path $RepoRoot "runtime\target\release\pintoss-runtime.exe"
Write-Host "Built: $exe"
Write-Host "Chat:  & `"$exe`" chat --model .\model.pint --ctx 32768 --kv q4"
Write-Host "Bench: & `"$exe`" bench --model .\model.pint --gen 200 --prefill 512"
