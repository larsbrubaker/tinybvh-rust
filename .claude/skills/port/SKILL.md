---
name: port
description: Port one pinned TinyBVH entry point and establish parity.
---
Read the declaration, templated body, helper macros and corresponding examples.
List precision, flags, valid inputs, output fields and tie choices. Extend tests/reference.cpp
and tests/parity.rs together with identical input words. Include boundaries, a deterministic
random corpus and real geometry. Implement safe Rust and compare in both profiles.
Add invariant tests and Verus contracts for the index arithmetic. Run the CLAUDE.md
checks. Record untested variants in PORTING_PLAN.md before marking progress.
