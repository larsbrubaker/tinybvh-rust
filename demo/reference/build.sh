#!/bin/bash
# Test-only oracle for the old browser-worker parity suites. Never stage in site/.
set -eu
cd "$(dirname "$0")/.."
out=target/reference-site
mkdir -p "$out"
cargo build --manifest-path reference/Cargo.toml --target-dir target --target wasm32-unknown-unknown --release
wasm-bindgen --target web --out-dir "$out/pkg" --out-name tinybvh_demo --no-typescript target/wasm32-unknown-unknown/release/tinybvh_browser_oracle.wasm
cp reference/*.js reference/index.html reference/style.css *.wgsl site/*.stl site/suzanne.bin "$out/"
cargo run --locked --manifest-path scene/Cargo.toml --release --bin projection >target/sky-uv.bin
gzip -nc target/sky-uv.bin >"$out/sky-uv.bin.gz"
cat ../examples/gpu2/m5-rsqrt.bin ../examples/gpu2/m5-sine.bin >"$out/m5-math.bin"
