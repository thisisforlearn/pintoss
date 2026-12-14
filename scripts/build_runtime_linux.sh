#!/usr/bin/env bash
# pintoss-runtime build on Linux (x86_64 or aarch64).
set -euo pipefail
cd "$(dirname "$0")/../runtime"
cargo build --release
echo "Built: $(pwd)/target/release/pintoss-runtime"
echo 'Run:   ./target/release/pintoss-runtime chat --model ../model.pint --ctx 32768 --kv q4'
