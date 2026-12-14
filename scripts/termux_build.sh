#!/usr/bin/env bash
# pintoss-runtime on Android Termux (native aarch64 build on-device).
# Usage: bash scripts/termux_build.sh   (then copy/link model.pint and run chat)
set -euo pipefail
pkg install -y rust clang pkg-config
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"
termux-wake-lock || true
cd "$(dirname "$0")/../runtime"
cargo build --release
echo "Built: $(pwd)/target/release/pintoss-runtime"
echo 'Run:    ./target/release/pintoss-runtime chat --model ../model.pint --ctx 32768 --kv q4'
echo 'Bench:  ./target/release/pintoss-runtime bench --model ../model.pint --gen 200 --prefill 512'
echo "Tip: disable battery optimisation for Termux (App info -> Battery -> Unrestricted)."
