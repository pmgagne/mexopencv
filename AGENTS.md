# Working in mexopencv

## Architecture and toolchain

- This fork targets OpenCV 5.1.0. Its Octave interface is MEX
  (`mexFunction`, `mxArray`, `mkoctfile --mex`), not `DEFUN_DLD`.
- Shared conversions live in `include/MxArray.hpp` and `src/MxArray.cpp`;
  wrapper helpers live in `include/mexopencv.hpp`. Fix shared conversion
  defects there instead of adding wrapper-specific workarounds.
- `src/+cv/` builds into `+cv/`; contrib wrappers build into
  `opencv_contrib/+cv/`. Public `.m` files may be help stubs or class
  frontends calling private MEX dispatchers: inspect both before changing
  an interface.
- `build/opencv` and `build/contrib` are dependency submodules, distinct
  from this project's `opencv_contrib/` wrappers.
- OpenCV's contrib sources are required even for some core wrappers:
  OpenCV 5 moved ML and parts of object detection there.
- Helpers linked from `lib/libMxArray.a` do not provide a process-wide
  object registry shared by separately linked MEX modules.

## Build

Run from the repository root with Octave and mkoctfile on PATH:

```sh
export PKG_CONFIG_PATH="$PWD/build/dist/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
pkg-config --modversion opencv5
make WITH_OCTAVE=1 WITH_CONTRIB=1 MEX='mkoctfile --mex' CXXFLAGS=-std=c++17 all contrib
```

- For one wrapper, replace `all contrib` with its output target, e.g.
  `+cv/resize.mex`. Keep the same configuration flags.
- Plain `make` selects MATLAB, not Octave. The Octave Makefile defaults
  to `/usr/bin/mkoctfile`; override `MEX` for Homebrew installations.
- `bash build/check_toolchain.sh` checks the local OpenCV/Octave link.
- `build/build_opencv_macos.sh` deletes `build/opencv-build` and
  `build/dist` before rebuilding. Do not run it as routine verification.
- README macOS examples and `build/build_mex_macos.sh` contain legacy
  toolchain settings; verify against the current Makefile.
- CI lives in `.github/workflows/ci.yml` (single macOS job). It builds
  OpenCV 5.1 from the submodules and judges results by the `RESULT` line,
  not the exit code. Linux/Windows are not covered.
- `img_hash` may require its separate library even with `opencv_world`;
  the Makefile detects and adds it.

## Tests

Run a focused test class from the repository root:

```sh
octave-cli --no-gui --no-init-file --no-history --quiet --eval "addpath('.ci'); cvsetup(true); [~,ok]=UnitTest('ContribModules',true,'MatchPattern','^TestResize$','LogFile','','XUnitFile','','Verbosity',2); exit(~ok);"
```

- Remove `MatchPattern` and its value for the full core/contrib suite.
- Use `.ci/cvsetup.m`: Octave needs explicit private-directory paths;
  adding only the repository root is insufficient.
- `UnitTest` discovers `Test*.m` classes in `test/unit_tests` and
  `opencv_contrib/test/unit_tests`. Its filter is a class-name regex,
  not a filename glob. `+cv/+test/MxArrayTest.m` is a separate test suite.
- Without explicit empty `LogFile`/`XUnitFile`, tests write timestamped
  logs and `tests.xml` into the working directory.
- Setup attempts to load the image/statistics packages; individual tests
  may need datasets, models or optional modules. Report skipped tests
  separately from passing tests.
- Run crash-prone argument, memory and callback regressions in isolated
  Octave processes with timeouts.
- The full contrib suite can crash Octave at teardown *after* printing
  `RESULT ... failed=0` (bus error / segfault, exit 138/139). It is flaky
  and pre-existing. Judge correctness by the `RESULT` line, not the exit
  code, and re-run once if only the exit code is non-zero. See
  `KNOWN_ISSUES.md` for evidence and next steps.

## C++ safety constraints from the audit

- Check each dispatch branch's `nrhs`/`nlhs` before indexing arguments.
  A permissive top-level guard does not validate individual methods.
- Dense accessors must reject sparse and complex inputs explicitly:
  `isNumeric()` alone does not establish dense real storage.
- Respect `cv::Mat` strides. Flattening `mat.data` requires proven
  contiguity; test offset ROIs and non-square multichannel matrices.
- `cv::Mat` cannot express a per-channel view of interleaved data: the
  public constructors only set the row step, so the column stride is
  always `elemSize()`. Deinterleaving needs `cv::split` (or an
  equivalent copy); do not expect a zero-copy strided channel view.
- Keep memory layout, channel order and intensity scaling separate.
  General Mat conversion must not globally swap RGB/BGR or scale by 255.
- Verify OpenCV 5 depth support before changing mappings. Never implement
  numeric conversion by reinterpreting unsigned storage as signed.
- Check size narrowing, dimension products and channel limits before
  allocation. Integer parameters require finite, integral, in-range
  values; debug assertions are not input validation.
- Preserve scalar precision until arithmetic is complete; coercing a
  fractional scalar to an integer image depth changes the operation.
- Use `vectorToMat` for geometric `N×C` outputs; old
  `Mat(vector).reshape(1,0)` assumptions do not hold under OpenCV 5.
- Validate every handle, including secondary handles, without inserting
  map entries. Prove runtime type before downcasting; balance module
  locks on every creation/deletion path.
- Load replacements into validated temporaries before changing a registry.
- Use a host-validated exception boundary, preserving Octave control
  exceptions. Do not copy the existing global `redirectError` pattern.
- Never call Octave/MEX from OpenCV workers. Initialize callback outputs,
  clean up on failure and propagate errors rather than substituting zeros.
- Preserve ownership when views outlive local buffers. Do not remove
  `clone()` calls without checking lifetime and stride requirements.

## Audit follow-up

- Existing wrappers are not automatically safe examples. Revalidate
  suspected defects against current code and installed library contracts.
- Detailed remediation plan, when available locally:
  `~/.opencode/plan/mexopencv-octave-safety-build.md`.
  It is a work plan, not an instruction to implement every lot automatically.
