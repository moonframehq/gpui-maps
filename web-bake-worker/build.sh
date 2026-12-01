#!/usr/bin/env bash
# Builds the browser bake worker into dist/: bake-worker.js and the
# wasm-bindgen output it imports. A host copies dist/ next to its own wasm
# and passes that folder's URL to `gpui_maps::bake_pool::set_bake_workers`.
# Needs the wasm32-unknown-unknown target and wasm-bindgen CLI 0.2.127.
set -euo pipefail
cd "$(dirname "$0")"
OUT="${1:-dist}"
cargo build --release --lib --target wasm32-unknown-unknown
TARGET="$(cargo metadata --format-version 1 --no-deps | sed -E 's/.*"target_directory":"([^"]*)".*/\1/')"
mkdir -p "$OUT"
wasm-bindgen "$TARGET/wasm32-unknown-unknown/release/gpui_maps_bake_worker.wasm" \
    --out-dir "$OUT" --target web --no-typescript
cp bake-worker.js "$OUT/"
ls -la "$OUT"
