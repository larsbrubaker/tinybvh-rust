# Working on tinybvh-rust

Publish only with explicit release approval. Document known parity gaps for early releases.
Read PORTING_PLAN.md and the corresponding code in cpp-reference before editing.
The initial contract is byte-identical output on the same inputs and configuration.
Keep the library dependency-free and entirely safe Rust. C++ runs only as a separate
test executable. Never link it into Rust. Keep demo dependencies in demo/.
Avoid stubs and invented APIs. Split modules before they reach 800 lines.

1. For a bug, reduce to a failing test against production first. For a new port, add the C++ oracle path and cases before implementing the Rust path.
2. Preserve operand order, comparisons on ties, signed zero, layout, permutation, traversal order and the selected compiler's FMA behavior. Compare exact fields, including hit and miss state. Do not compare padding or pointers.
3. Instrument both sides at the first divergence. Never widen tolerances, discard failing inputs or change upstream to pass.
4. Add independent invariants and prove discrete properties on production modules with Verus. State assumptions and bounds. Never use proof bypasses.
5. Run cargo fmt --check, cargo clippy --all-targets --all-features -- -D warnings, cargo test --all-features, cargo test --release --all-features, bash verification/check.sh and cargo package. For demo changes run bash demo/build.sh and exercise all modes and presets in a browser.
6. Update PORTING_PLAN.md with tested scope. Review the submodule pin and package contents. Keep optimizations and extensions separate until parity is complete.

The checkin, port and fix-test-failures skills live under .claude/skills.
