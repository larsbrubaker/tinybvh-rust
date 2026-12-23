#!/bin/bash
set -eu
cd "$(dirname "$0")"
features=""
if [[ "${FRAME_TESTS:-0}" == 1 ]]; then features=frame-tests; fi
cargo build --features "$features" --locked --manifest-path app/Cargo.toml --target-dir target --lib --target wasm32-unknown-unknown --release
bindgen=wasm-bindgen
if ! command -v "$bindgen" >/dev/null; then
    bindgen="$HOME/Library/Caches/.wasm-pack/wasm-bindgen-cargo-install-0.2.130/wasm-bindgen"
fi
"$bindgen" --target web --out-dir site/pkg --no-typescript target/wasm32-unknown-unknown/release/tinybvh_explorer.wasm
python3 meshes.py
cp ../cpp-reference/testdata/suzanne.bin site/
cp ../../agg-gui/agg-view3d/LICENSE-MatterCAD site/MatterCAD-LICENSE.txt
cp index.html site/
