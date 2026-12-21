#!/bin/bash
set -eu
cd "$(dirname "$0")"
cargo build --target wasm32-unknown-unknown --release
wasm-bindgen --target web --out-dir site/pkg --no-typescript target/wasm32-unknown-unknown/release/tinybvh_demo.wasm
python3 meshes.py
cp ../cpp-reference/testdata/suzanne.bin site/
cargo run --locked --manifest-path scene/Cargo.toml --release --bin projection >target/sky-uv.bin
gzip -nc target/sky-uv.bin >site/sky-uv.bin.gz
cat ../examples/gpu2/m5-rsqrt.bin ../examples/gpu2/m5-sine.bin >site/m5-math.bin
cp ../../agg-gui/agg-view3d/LICENSE-MatterCAD site/MatterCAD-LICENSE.txt
cp math.wgsl hair.wgsl hair.js preferences.js navigation.js batch.wgsl batch.js dragon.wgsl dragon.js spheres.js orbit.js index.html app.js worker.js style.css site/
