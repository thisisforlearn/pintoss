# Download the official Windows Vulkan llama.cpp prebuilt into the project tools dir (NOT C:).
# No compiler and no Visual Studio needed. Pin a tag with -TagPattern bXXXX.
param(
  [string]$DestDir = "",
  [string]$TagPattern = "latest"
)
$ErrorActionPreference = "Stop"
if (-not $DestDir) {
  $RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
  $DestDir = Join-Path $RepoRoot "tools\llama.cpp"
}
New-Item -ItemType Directory -Force -Path $DestDir | Out-Null

if ($TagPattern -eq "latest") {
  $release = Invoke-RestMethod "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest" -UseBasicParsing -TimeoutSec 120
} else {
  $release = Invoke-RestMethod "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/$TagPattern" -UseBasicParsing -TimeoutSec 120
}
$asset = $release.assets | Where-Object { $_.name -match "win-vulkan-x64\.zip$" } | Select-Object -First 1
if (-not $asset) { throw "No win-vulkan-x64 asset in release $($release.tag_name). Assets: $($release.assets.name -join ', ')" }

$zip = Join-Path $DestDir $asset.name
Write-Host "Downloading $($asset.name) ($([math]::Round($asset.size/1MB,1)) MB) from $($release.tag_name) ..."
Invoke-WebRequest $asset.browser_download_url -OutFile $zip -UseBasicParsing -TimeoutSec 1800
Expand-Archive -Force $zip -DestinationPath $DestDir
Write-Host "Done. Verify GPU:  & `"$DestDir\llama-cli.exe`" --list-devices"
Write-Host "Bench Vulkan vs CPU:  llama-bench -m <model> -ngl 99 -c 4096   /   -ngl 0 -t 8 -c 4096"
