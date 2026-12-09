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

Upstream reports it as
[opencv_contrib#2340](https://github.com/opencv/opencv_contrib/issues/2340)
(open since 2019, no fix). The file is unchanged on `3.4`, `4.13.0`, `4.x`,
`5.x` and `5.1.0`, so upgrading OpenCV does not help.

Fixed locally by a patch that changes the filter allocation to 3 parameter
sets (`makePtr<BasicRetinaFilter>(h, w, 3)`):

- `build/patches/opencv_contrib/0001-bioinspired-retinafasttonemapping-table-size.patch`
- `build/apply_patches.sh` applies every patch in that directory to
  `build/contrib`. `build_opencv_macos.sh` runs it before configuring, so
  CI picks it up too (the CI cache key includes the patch files).
- The script is idempotent: a patch that is already applied is skipped. If
  neither the patch nor its reverse applies (upstream changed the code
  around it), it stops with an error. Then check whether upstream fixed the
  bug (delete the patch, and this section) or update the patch.

The patch only takes effect after OpenCV is rebuilt and installed into
`build/dist` (`build/build_opencv_macos.sh`, which also deletes
`build/opencv-build` and `build/dist`). Until then the installed
`libopencv_world` still overflows. Verified outside the full build: a
standalone program built from the patched `retinafasttonemapping.cpp` runs
cleanly under Guard Malloc, while the same program built from the original
file crashes.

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
