#!/bin/bash
set -eu
cd "$(dirname "$0")"
cargo build --target wasm32-unknown-unknown --release
wasm-bindgen --target web --out-dir site/pkg --no-typescript target/wasm32-unknown-unknown/release/tinybvh_demo.wasm
python3 meshes.py
cp spheres.js orbit.js index.html app.js worker.js style.css site/
