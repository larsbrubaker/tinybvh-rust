#!/bin/bash
set -eu
cd "$(dirname "$0")"
cargo build --manifest-path app/Cargo.toml --target-dir target --lib --target wasm32-unknown-unknown --release
bindgen=wasm-bindgen
if ! command -v "$bindgen" >/dev/null; then
    bindgen="$HOME/Library/Caches/.wasm-pack/wasm-bindgen-cargo-install-0.2.130/wasm-bindgen"
fi
"$bindgen" --target web --out-dir site/pkg --no-typescript target/wasm32-unknown-unknown/release/tinybvh_explorer.wasm
python3 meshes.py
cp ../cpp-reference/testdata/suzanne.bin site/
cp ../../agg-gui/agg-view3d/LICENSE-MatterCAD site/MatterCAD-LICENSE.txt
cp index.html site/
cargo run --locked --manifest-path scene/Cargo.toml --release --bin projection >target/sky-uv.bin
gzip -nc target/sky-uv.bin >site/sky-uv.bin.gz
