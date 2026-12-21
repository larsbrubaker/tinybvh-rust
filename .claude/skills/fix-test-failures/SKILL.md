---
name: fix-test-failures
description: Diagnose and reduce a Rust or reference mismatch.
---
Record the pin, compiler, CPU, flags, profile, scene and ray. Reproduce on a clean
build. Compare raw operands at the first divergent split or slab, then reduce the input
while retaining the failure. Add that regression first. Correct the production path,
remove debugging output and run the full CLAUDE.md checks. Explain the bit change.
