# Known issues

## `cv.RetinaFastToneMapping` corrupts the heap (OpenCV contrib bug)

Constructing a `cv.RetinaFastToneMapping` object overflows a heap buffer
inside OpenCV. The crash shows up later, somewhere unrelated, most often
as a flaky Octave crash after the full test suite has printed its result.

### Symptom

The full unit-test suite finishes and prints its summary, then Octave dies
during teardown:

```text
RESULT passed=1733 failed=0 incomplete=84
fatal: caught signal Bus error: 10 -- stopping myself...          # exit 138
```

or `Segmentation fault: 11` (exit 139). Occasionally the process dies in
the middle of the run instead (`Trace/BPT trap: 5`, exit 133, no `RESULT`
line). About 2 runs in 3 crashed. The crash is not tied to a single test
class, because the overflow clobbers whatever heap block sits next to the
buffer.

### Root cause

`build/contrib/modules/bioinspired/src/retinafasttonemapping.cpp`
(`RetinaFastToneMappingImpl`):

- The constructor creates `makePtr<BasicRetinaFilter>(h, w, 2)`. The filter
  allocates its coefficient table as `3 * parametersListSize` = 6 floats
  (24 bytes).
- The constructor then calls `setup()`, which calls
  `setLPfilterParameters(..., 1)` and `setLPfilterParameters(..., 2)`. Each
  call writes three floats starting at `filterIndex * 3`. The second call
  therefore writes table indices 6 to 8, 12 bytes past the end.

So every `RetinaFastToneMapping::create()` call writes 12 bytes out of
bounds. mexopencv only calls `create()`. It is not involved in the overflow.

### Evidence

- Standalone C++ program, no Octave, no mexopencv, only
  `cv::bioinspired::RetinaFastToneMapping::create(cv::Size(8, 8))`, run
  under macOS Guard Malloc
  (`DYLD_INSERT_LIBRARIES=/usr/lib/libgmalloc.dylib`): the allocator
  reports a trashed block header, and under `lldb` the faulting frame is
  `BasicRetinaFilter::setLPfilterParameters`, called from
  `RetinaFastToneMappingImpl::RetinaFastToneMappingImpl`.
- In Octave, `cv.RetinaFastToneMapping([8 8])` followed by `exit` crashed
  5 of 5 runs. The single test method
  `TestLoadTransactionalContribL11.test_retina_fast_tone_load_failure`
  crashed 8 of 8 runs. Its neighbours (`test_retina_load_failure`,
  `test_transient_areas_load_failure`) crashed 0 of 8 runs each.
- Crash reports and `lldb` stacks all end in Octave's classdef cleanup
  (`interpreter::shutdown` -> `symbol_table::clear_functions` ->
  `cdef_class_rep::destroy` -> a method or property accessor of a `cv.*`
  class -> parse-tree destructor, for example `set.MinX` of `cv.Plot2d`).
  No OpenCV or MEX frame is on the faulting stack. That is the neighbouring
  allocation being freed after the overflow overwrote it. It is not an
  Octave teardown bug.
- `opencv_contrib/test/unit_tests/TestRetinaFastToneMapping.m` is skipped
  with the note "intermittent MATLAB crashes!", which is probably the same
  bug.
- Running the full suite 10 times without `TestLoadTransactionalContribL11`
  (the only test that constructs the object): 0 crashes, every run exited 0.
  The same suite crashed in 5 of 7 runs before. One of the 10 runs reported
  `failed=1` (`TestSolvePnP.test_numeric_Nxd`, "input must be of class
  double but was of class uint8"). That is a separate, unrelated flaky test
  and has not been investigated.

### Earlier hypotheses that the evidence rules out

- MEX module unload, static destructor order or OpenCV globals at exit:
  the crash happens before any module is unloaded.
- `mexLock` without a matching `mexUnlock`.
- The L21 conversion fast path.

### Status

Not fixed. The overflow is inside `create()`, so the wrapper cannot make
construction safe. Options, none applied yet:

1. Make `RetinaFastToneMapping_.cpp` refuse `new` with a clear error, and
   mark `TestLoadTransactionalContribL11.test_retina_fast_tone_load_failure`
   as a skipped test, the same way `TestRetinaFastToneMapping` already is.
2. Patch the pinned contrib source (`makePtr<BasicRetinaFilter>(h, w, 3)`)
   as a local patch applied at build time, and report it upstream.

Until then, using `cv.RetinaFastToneMapping` is unsafe and can crash the
interpreter at any later point.

### Impact on CI

`.github/workflows/ci.yml` judges success by the `RESULT ... failed=0` line,
not the process exit code, so this does not fail the job.

### How to read a suite run

Judge correctness by the summary line, not the exit code:

```text
RESULT passed=<n> failed=<m> incomplete=<k>
```

Only `failed != 0` (or a missing `RESULT` line) means a real problem. A
non-zero exit code with `failed=0` is this known issue.

### Reproducing

Standalone, from the repository root (OpenCV built under `build/dist`):

```cpp
// rftm.cpp
#include <opencv2/bioinspired.hpp>
int main() {
    cv::bioinspired::RetinaFastToneMapping::create(cv::Size(8, 8));
}
```

```sh
export PKG_CONFIG_PATH="$PWD/build/dist/lib/pkgconfig"
clang++ -std=c++17 -g rftm.cpp -o rftm $(pkg-config --cflags --libs opencv5) \
    -Wl,-rpath,"$PWD/build/dist/lib"
DYLD_INSERT_LIBRARIES=/usr/lib/libgmalloc.dylib ./rftm
```

In Octave (with `DYLD_LIBRARY_PATH=$PWD/build/dist/lib`, and
`cvsetup(true)` or the equivalent `addpath` calls):
`m = cv.RetinaFastToneMapping([8 8]); clear m; exit`
crashes the interpreter at exit.

### Notes for debugging crashes in the suite

- `DYLD_LIBRARY_PATH` must reach `octave-cli`. `/usr/bin/timeout` is
  protected by SIP and strips `DYLD_*` variables, so do not launch Octave
  through it. Every `.mex` then fails with "Library not loaded".
- `TestBuildL18` and `TestBuildConfigL19` run `make` inside the repository.
  A run that includes them can rewrite `lib/.build-config`, the lib objects
  and `+cv/add.mex`. Exclude them when bisecting, for example with
  `MatchPattern` set to `^(?!TestBuild).` (the trailing `.` is needed:
  `UnitTest` treats an empty regexp match as no match).
- Crash reports are in `~/Library/Logs/DiagnosticReports/octave-cli-*.ips`.
  Running the suite under `lldb` (`process launch -X false`) gives the
  faulting frame, and Guard Malloc turns an overflow into an immediate
  fault at the writing instruction.
