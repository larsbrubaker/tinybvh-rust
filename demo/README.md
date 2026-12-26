# TinyBVH ray explorer

From the tinybvh-rust checkout in Rust Apps, run `cargo run`. The checkout-only launcher runs an optimized native build of the AGG GUI explorer. For a specific scene use `cargo run -- gpu2` or `cargo run -- path/to/model.stl`. The library package excludes the launcher and demo dependencies.

The app expects sibling AGG GUI and AGG Rust checkouts. Initialize the pinned cpp-reference submodule for the example assets. The sphere flake and random triangles are procedural. For the five Thingi10K presets, native builds read the local mesh archives or the files prepared by `python3 demo/meshes.py`.

The Pages build applies [the shared AGG GUI changes](agg-gui.patch) to its pinned dependency for popup edge fades and consistent navigation ring rasterization. For a fresh checkout at the same pin, run `git -C ../agg-gui apply ../tinybvh-rust/demo/agg-gui.patch` once from the TinyBVH root. Skip this step when the changes are already in AGG GUI.

## Controls

The native and browser shells follow the system theme. The scene selector uses AGG GUI’s ComboBox. A scrollbar stays visible when the list overflows, and fades mark edges with more options.

- Select a scene from the top dropdown. Choose a construction method and Shaded, Depth or Cost in the mesh explorer.
- Drag to orbit, middle-drag to pan, and scroll to zoom. Click to pin a ray. The view cube and projection controls are shared across platforms.
- Use Step or Play for collision and Add sample or Refine for progressive rendering.
- Run `cargo run -- xray` or select **14 Sponza BVH study**. Switch between DOBB and MBVH8, then compare leaf visits or traversal costs. Dragging uses a 100 × 100 preview. Release to render at 400 × 400. Reset returns to the selected viewpoint.
- The browser remembers the last manually selected scene and the Sponza layout, display mode and viewpoint. A `?model=` link overrides the saved scene. Camera drags and accumulated samples reset on reload.
- Select the optimizer to change bin counts, switch representative ray sets, or run the full sweep. The panel shows how many of the 240 settings have been tested. Cancel keeps the previous settings.
- Select a GPU batch example to compare GPU output with the CPU reference and save a CSV.

## Performance

The live rate counts primary rays per frame and includes shading. GPU timing also includes scheduling and readback. It excludes window presentation. **Compare BVHs** measures build time and single-threaded nearest-hit and any-hit traversal on the current mesh. Every builder uses the same camera and 384 × 256 primary rays. Each traversal result is the median of three runs after a warm-up. The separate upstream C++ comparison uses approximate values from the [original chart](../cpp-reference/images/perfgraphs.png).

The native mesh and wavefront renderers use Rayon. Set `RAYON_NUM_THREADS=4 cargo run` to limit that pool. Some examples use the library's own CPU workers. Browser CPU rendering runs on one thread. Both platforms dispatch compute shaders through wgpu when supported.

## Browser build

Install the wasm32-unknown-unknown target and wasm-bindgen-cli 0.2.130. Run from the repository root.

```sh
bash demo/build.sh
python3 -m http.server 8743 --bind 127.0.0.1 --directory demo/site
```

Open [the local app](http://localhost:8743/) or [a specific scene](http://localhost:8743/?model=viewer). The app loads large upstream assets on demand. The native and WebAssembly explorers use the same pinned Rust math for wavefront sampling and foliage sky coordinates, including after camera movement. Only the separate C++ comparison harness generates host-specific reference tables.

The shared Rust application lives in `app/src/lib.rs`. The native and browser shells supply a device, queue, and optional initial model. The scene and traversal library lives in `src`. The deployment directory contains the canvas host, generated WASM bindings, assets and WebAssembly. The original JavaScript client lives in `reference` solely for the existing C++ comparison tests. Run `bash demo/reference/build.sh` after the production build and serve `demo/target/reference-site` for those legacy tests.

## Verification

With Playwright and Chromium installed, run `node demo/app-test.cjs` for the browser smoke test. Set CHROMIUM to override the executable. For a byte comparison on macOS, use the same machine for the native and browser builds and run the following after the browser build.

```sh
cargo test --manifest-path demo/app/Cargo.toml --target-dir demo/target --release --lib -- --include-ignored --test-threads=1
cargo build --manifest-path demo/app/Cargo.toml --target-dir demo/target --lib --target wasm32-unknown-unknown --release --features frame-tests
wasm-bindgen --target web --out-dir demo/target/test-web/pkg --no-typescript demo/target/wasm32-unknown-unknown/release/tinybvh_explorer.wasm
FRAMES=1 METAL=1 DOBB=1 PT=1 node demo/app-test.cjs
```

The browser test routes requests to local fixture files. It compares all first-frame RGBA bytes or ASCII output before the UI overlays and separately compares navigation images. The `oriented_views` native test writes Sponza fixtures for `DOBB=1`, which checks layout and mode changes, refinement, reload, drag and reset. Set `PT=1` to compare the path tracer after adding a sample, switching projection, refining and resetting the view. Set `CONTROLS=1` for theme switching and scrolling checks. The Retina test checks the open menu independently on a 2× GPU surface.

## Mixed GPU instance test

From the repository root, run the analytic fixture with `cargo test --test mixed_gpu`. Each scene has 12 instances. Two scenes use two binary and two compressed trees with precomputed or edge triangles. The third runs the glTF host packer on three binary trees and one compressed tree. The device checks compare all six words of each result with the reference. Each scene runs 1,980 rays with translations and another 1,980 with affine transforms.

```sh
# Compare the pinned host packing loops without a GPU.
cargo test --locked --manifest-path demo/scene/Cargo.toml --test host

# OpenCL headers and an OpenCL device are required for this comparison.
cargo test --release --test mixed_gpu -- --include-ignored

# Run on AGG GUI’s native headless WebGPU device.
cargo test --locked --manifest-path demo/app/Cargo.toml --target-dir demo/target --lib mixed_descriptors -- --ignored

# Use the browser test build with Playwright and Chromium installed.
FRAME_TESTS=1 bash demo/build.sh
MIXED=1 node demo/app-test.cjs
```

Set `METAL=1` on macOS to use the Metal launch configuration. Run `bash demo/build.sh` without `FRAME_TESTS` to restore the normal Pages build. The normal build omits the test fixture and its browser export.

For the pinned sample’s mixed layout, call [`tinybvh_scene::host::traversal`](scene/src/host.rs) with the mesh slots and four buffers (TLAS nodes, instance order, instance records and rays). Pass the returned buffers to `MixedQuery::submit`. Supply valid binary trees plus one precomputed static tree. The helper rejects holes, static opacity maps and additional static trees. Use `host::pack` for offline comparisons only. It preserves the sample’s overwrite of earlier static triangle records.

For application use, call `tinybvh_explorer::MixedQuery::submit` with the shared device, queue and [11 scene buffers](../tests/support/mixed_scene.rs). Supply validated trees with binary ordered vertices and precomputed compressed triangles. For edge triangles, use `MixedQuery::submit_with_format(device, queue, buffers, false)`. All compressed trees in a batch must share one encoding.

The upstream `tri8Offset` counts 64-byte blocks in both modes. An edge triangle takes 48 bytes, so pad each tree to a 64-byte boundary before appending the next. For example, after 20 edge triangles the next tree starts at offset 15 (960 bytes). The [packer](scene/src/mixed.rs) checks record lengths, descriptor bases and instance references. It trusts internal node links and triangle IDs. Poll the returned query on successive frames until it returns a result. The six words are the f32 bits for distance, u and v, followed by the packed ID, shadow flag and traversal count.
