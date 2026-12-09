# Known issues

## Flaky Octave teardown crash after the full test suite (macOS)

### Symptom

Running the full unit-test suite finishes normally and prints its summary,
then the Octave process dies during teardown:

```
RESULT passed=1733 failed=0 incomplete=84
fatal: caught signal Bus error: 10 -- stopping myself...      # exit 138
```

or

```
RESULT passed=1733 failed=0 incomplete=84
fatal: caught signal Segmentation fault: 11 -- stopping myself...  # exit 139
```

The `RESULT` line is printed by the test harness *before* `exit()`, so all
tests have already run and passed when the crash occurs.

### Environment where observed

- macOS arm64, Octave 11.3.0 (Homebrew), OpenCV 5.1.0 built from the pinned
  submodules, Apple clang.

### Evidence

- **Non-deterministic.** Three identical contrib-only runs returned exit
  codes `139`, `0`, `139`.
- **Triggered by volume/combination, not one module.** Core-only suite exits
  `0`. Contrib-only suite crashes. Splitting contrib by class name: `[A-F]`
  exits `0`, `[G-R]` crashes, `[S-Z]` exits `0`; but `[G-L]` and `[M-R]`
  each exit `0` on their own. No single test class reproduces it.
- **Not caused by the L21 conversion work.** A run whose wrapper binaries
  predated the `MxArray` change also crashed. The change is behaviour-
  preserving and the core suite (which exercises the conversion heavily)
  exits cleanly.
- Loading a few wrappers and exiting (`cv.resize`, `cv.blur`) does not crash;
  the harness alone does not crash. It needs the large mixed run.

### Interpretation

This is a latent teardown bug (suspect: Octave module unload / static
destructors interacting with OpenCV state on macOS), not a test failure and
not a regression from the conversion fast path.

### Impact on CI

`.github/workflows/ci.yml` judges success by the `RESULT ... failed=0` line,
not the process exit code, so this does not fail the job.

### Next steps (not yet done)

- Reproduce under a debugger or with `OCTAVE_...` teardown logging to catch
  the faulting frame.
- Check whether any class wrapper `mexLock()`s without a matching
  `mexUnlock()` when tests omit `delete`, and whether the registry/static
  destructors run after OpenCV globals are destroyed.
- Consider `crash_dumps_octave_core(false)` and running the suite in batches
  to keep each interpreter small.

### How to read a suite run

Judge correctness by the summary line, not the exit code:

```
RESULT passed=<n> failed=<m> incomplete=<k>
```

Only `failed != 0` (or a missing `RESULT` line) means a real problem. A
non-zero exit code with `failed=0` is this known issue.
