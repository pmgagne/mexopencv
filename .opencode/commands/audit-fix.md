---
description: Fix one audit finding with a targeted regression test and a verified build
agent: build
---

Fix one audit finding in this repository, in build mode, with the smallest safe change and a targeted regression test.

Target: $ARGUMENTS

`$ARGUMENTS` names a finding (`C2`), a remediation lot (`L03`), or a path (`src/opencv/MxArray.cpp`, `src/opencv/+cv/private/Odometry_.cpp`). If empty, stop and ask which finding to fix.

## Read first

- `AGENTS.md` for the MEX architecture and the C++ safety constraints.
- `~/.opencode/plan/mexopencv-octave-safety-build.md` when the target maps to a lot.

This repository uses the MEX API (`mexFunction`, `mxArray`, `mkoctfile --mex`), not `DEFUN_DLD`/`NDArray`. Do not port it.

## Procedure

1. **Revalidate.** Read the current code and the relevant library contract before editing. If the finding no longer applies or differs from the description, stop and report the discrepancy instead of applying it blindly.
2. **Fix minimally.** Prefer the shared helper over per-wrapper workarounds. Keep the change scoped to eliminating the defect. Follow the invariants in `AGENTS.md`.
3. **Add a regression test.** Extend the existing harness with a focused case for the defect (invalid arities, offset ROI, non-contiguous matrix, sparse/complex input, bad handle, etc.). Do not add a new framework.
4. **Verify by running, not just compiling.** Build the touched wrapper(s) and run the focused test. Report raw results. Compilation alone is not proof.
5. **Report** with this format:

```text
Finding/lot: ...
Revalidated: applies / differs — details
Files changed: ...
Test added: ...
Commands run and results: ...
Not run and why: ...
Public contract change: none / description
Remaining risk: ...
```

## Guardrails

- One finding or lot per invocation. Do not batch unrelated fixes.
- Preserve uncommitted user work. Start with `git status --short` and never reset, delete, or overwrite unrelated changes.
- Do not modify `third_party/opencv` or `third_party/opencv_contrib` submodules or generated files.
- Do not run `scripts/macos/build_opencv.sh` (it deletes `build/opencv-macos-<cpu>` and `dist/opencv-macos-<cpu>`).
- Do not commit, push, or download models/datasets.
- Run crash-prone argument, memory, and callback checks in an isolated Octave process with a timeout.
- If the fix needs a contract decision or a prerequisite you cannot satisfy, stop and explain the blocker instead of guessing.
- Leave the change uncommitted unless explicitly asked to commit.
