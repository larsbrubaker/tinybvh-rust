---
name: checkin
description: Review, validate and commit a requested porting change.
---
Inspect git status, both diffs and git submodule status. Run the CLAUDE.md checks.
Confirm cargo package --list excludes C++, verification binaries and demo assets.
Review changed outputs and proof assumptions. Stage only related paths and verify
git diff --cached --check. Describe the reproduced behavior and evidence in the commit.
Push and publish only when requested.
