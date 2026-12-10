# Known issues

## Windows with Octave

Found while building and testing with Octave 11.3 (MinGW-w64) and OpenCV
5.1.0 on Windows 11. See "Build on Windows with Octave" in `README.md`.

### `cv.FreeType2` is not built

`src/opencv/+cv/private/FreeType2_.cpp` needs `opencv2/freetype.hpp`. The OpenCV
`freetype` module is not built: Octave ships FreeType but no `harfbuzz.pc`,
which the module requires through pkg-config. Three tests fail because of
it: `TestFreeType2.test_1`, `TestFreeType2.test_error` and
`TestRegistryCoreL11.test_free_type_model_net_registry`. All other 375 core
and 157 contrib MEX files build.

### `cv.FASTForPointSet` reads outside the image (OpenCV contrib bug)

`cv::xfeatures2d::FASTForPointSet` reads outside the image buffer for a
keypoint close to the border, and can crash Octave.

#### Symptom

`TestFASTForPointSet.test_1` draws its points with `randi` over the whole
image. In some runs Octave dies with `Segmentation fault` (exit 3 on Windows)
and stops the whole suite. Measured on Windows, with a fresh `imread` on each
iteration (3 runs of 600 calls each):

| Points | Crashes |
| --- | --- |
| within 3 pixels of the border | 3 of 3 runs |
| at least 4 pixels from the border | 0 of 3 runs |

Other platforms probably read neighbouring heap memory without faulting, so
the defect is hidden there, not absent.

#### Root cause

`third_party/opencv_contrib/modules/xfeatures2d/src/fast.cpp`, `FASTForPointSet_t`: for
each keypoint it takes `img.ptr(y, x)` and reads the pixels at the
precomputed offsets of the FAST pattern, up to 3 rows and columns away,
without checking the position. The detector `FAST` in OpenCV starts 3 pixels
inside the image for the same reason. The mexopencv wrapper
`src/opencv-contrib/+cv/FASTForPointSet.cpp` only passes the keypoints
through.

No upstream report was found (searched opencv_contrib issues and pull
requests, December 2026). The function was added by opencv_contrib#450 and
#1387.

#### Local fix

`patches/opencv_contrib/0002-xfeatures2d-fastforpointset-border-check.patch`
skips a keypoint whose position is closer than 3 pixels to the border. Its
response stays -1, so it is removed from the result like any keypoint that
is not a corner. The wrapper and the test are unchanged.

`scripts/apply_patches.sh` applies it to `third_party/opencv_contrib`. The Windows script
and `scripts/macos/build_opencv.sh` run it before configuring. It only takes effect
after OpenCV is rebuilt and installed into `dist/opencv-<os>-<cpu>`.

#### Removing the fix

Check `modules/xfeatures2d/src/fast.cpp` in the opencv_contrib release the
submodule points to. Once `FASTForPointSet_t` validates the keypoint
position itself:

1. Delete the patch file above.
2. Delete this section.
3. Rebuild OpenCV.

If the upstream code around the change moved, `apply_patches.sh` stops with
"neither applies nor is already applied". That is the cue to do this check.
Then confirm that the crash stays gone: call `cv.FASTForPointSet` 600 times
on a fresh `imread` image with 100 random points within 3 pixels of the
border, 3 runs. Before the fix all 3 runs crashed. With the fix, `TestFASTForPointSet`
passes and the full suite no longer stops (1708 passed, 3 failed for FreeType2,
93 incomplete).

### `toStruct(Ptr<Feature2D>)` is defined twice

`src/opencv/mexopencv_stitching.cpp` defines `toStruct(Ptr<Feature2D>)` and
`src/opencv/mexopencv_videostab.cpp` defines `toStruct(Ptr<FeatureDetector>)`.
`FeatureDetector` is an alias of `Feature2D`, so both are the same function.
Linking both object files into one MEX file fails with "multiple definition".
The `Makefile` and `mexopencv.make` link the static library `build/obj-<tag>/libMxArray.a`
instead, where the linker only pulls the members a MEX file needs, so no
current MEX file is affected. A new MEX file that needs both modules would
fail to link on any platform.

### Windows build notes

- `windres` does not quote include paths, and Octave is installed under
  `C:\Program Files`. `scripts/windows/build_opencv_octave.ps1` sets
  `OPENCV_VS_VERSIONINFO_SKIP_GENERATION=ON`: the OpenCV DLLs have no version
  resource (file properties only).
- On Windows, `dir('*.cpp')` also matches 8.3 short names, so a disabled
  wrapper such as `randGaussMixture.cpp_` looks like a source.
  `mexopencv.make` keeps exact `.cpp` names only.
- FFmpeg is built as OpenCV's prebuilt plugin
  (`opencv_videoio_ffmpeg510_64.dll`). `TestVideoWriter.test_1` is skipped
  ("codecs").
- The OpenCV DLLs must be on `PATH` before Octave starts, or each MEX file
  fails to load. `mexopencv.make` adds the folder to `PATH` for its own
  session only.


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

`third_party/opencv_contrib/modules/bioinspired/src/retinafasttonemapping.cpp`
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
- `src/opencv-contrib/test/unit_tests/TestRetinaFastToneMapping.m` is skipped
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

- `patches/opencv_contrib/0001-bioinspired-retinafasttonemapping-table-size.patch`
- `scripts/apply_patches.sh` applies every patch in that directory to
  `third_party/opencv_contrib`. `scripts/macos/build_opencv.sh` runs it before configuring.
- The script is idempotent: a patch that is already applied is skipped. If
  neither the patch nor its reverse applies (upstream changed the code
  around it), it stops with an error. Then check whether upstream fixed the
  bug (delete the patch, and this section) or update the patch.

The patch only takes effect after OpenCV is rebuilt and installed into
`dist/opencv-macos-<cpu>` (`scripts/macos/build_opencv.sh`, which also deletes
`build/opencv-macos-<cpu>` and `dist/opencv-macos-<cpu>`). Until then the installed
`libopencv_world` still overflows. Verified outside the full build: a
standalone program built from the patched `retinafasttonemapping.cpp` runs
cleanly under Guard Malloc, while the same program built from the original
file crashes.

### How to read a suite run

Judge correctness by the summary line, not the exit code:

```text
RESULT passed=<n> failed=<m> incomplete=<k>
```

Only `failed != 0` (or a missing `RESULT` line) means a real problem. A
non-zero exit code with `failed=0` is this known issue.

### Reproducing

Standalone, from the repository root (OpenCV built under `dist/opencv-<os>-<cpu>`):

```cpp
// rftm.cpp
#include <opencv2/bioinspired.hpp>
int main() {
    cv::bioinspired::RetinaFastToneMapping::create(cv::Size(8, 8));
}
```

```sh
export PKG_CONFIG_PATH="$PWD/dist/opencv-macos-$(uname -m)/lib/pkgconfig"
clang++ -std=c++17 -g rftm.cpp -o rftm $(pkg-config --cflags --libs opencv5) \
    -Wl,-rpath,"$PWD/dist/opencv-macos-$(uname -m)/lib"
DYLD_INSERT_LIBRARIES=/usr/lib/libgmalloc.dylib ./rftm
```

In Octave (with `DYLD_LIBRARY_PATH=$PWD/dist/opencv-macos-$(uname -m)/lib`, and
`cvsetup(true)` or the equivalent `addpath` calls):
`m = cv.RetinaFastToneMapping([8 8]); clear m; exit`
crashes the interpreter at exit.

### Notes for debugging crashes in the suite

- `DYLD_LIBRARY_PATH` must reach `octave-cli`. `/usr/bin/timeout` is
  protected by SIP and strips `DYLD_*` variables, so do not launch Octave
  through it. Every `.mex` then fails with "Library not loaded".
- `TestBuildL18` and `TestBuildConfigL19` run `make` inside the repository.
  A run that includes them can rewrite `build/obj-<tag>/.build-config`, the
  objects there and `dist/<tag>/+cv/add.mex`. Exclude them when bisecting, for example with
  `MatchPattern` set to `^(?!TestBuild).` (the trailing `.` is needed:
  `UnitTest` treats an empty regexp match as no match).
- Crash reports are in `~/Library/Logs/DiagnosticReports/octave-cli-*.ips`.
  Running the suite under `lldb` (`process launch -X false`) gives the
  faulting frame, and Guard Malloc turns an overflow into an immediate
  fault at the writing instruction.

## MATLAB build and toolbox projects (not updated for `dist/`)

The build now writes to `dist/<interpreter>-<os>-<cpu>` and
`build/obj-<interpreter>-<os>-<cpu>`, and the `.m` sources are in `src/opencv/+cv/` and
`src/opencv-contrib/+cv/`. Only the Octave paths were run and tested (Windows,
Linux; the macOS scripts were read, not run). Not updated, and not tested:

- The MATLAB branch of `mexopencv.make` (`dist/matlab-*`), and the MATLAB
  `Makefile` path.
- The toolbox projects `packaging/matlab/*.prj`, which list the files of the old
  `+cv/`, `opencv_contrib/+cv/`, `test/` and `samples/` folders. Regenerate the file lists from
  `dist/matlab-<os>-<cpu>/+cv` before you package.
- `scripts/windows/matlab/mex_compile.m`, which copies `opencv_contrib/+cv` into
  `+cv` (the old layout).
