# Working in mexopencv

## Architecture and toolchain

- This fork targets OpenCV 5.1.0. Its Octave interface is MEX
  (`mexFunction`, `mxArray`, `mkoctfile --mex`), not `DEFUN_DLD`.
- Sources: `src/opencv/` (core wrappers) and `src/opencv-contrib/` (the
  opencv_contrib wrappers), each with `+cv/`, `include/`, `test/` and
  `samples/`. Test data is in `src/opencv/test` (`mexopencv.testdir()`).
- Shared conversions live in `src/opencv/include/MxArray.hpp` and
  `src/opencv/MxArray.cpp`; wrapper helpers live in
  `src/opencv/include/mexopencv.hpp`. Fix shared conversion
  defects there instead of adding wrapper-specific workarounds.
- The build never writes in the source tree. `src/opencv/+cv/*.cpp` and
  `src/opencv-contrib/+cv/*.cpp` build into one folder, `dist/<tag>/+cv/`
  (`<tag>` = `octave-<os>-<cpu>`, e.g. `octave-windows-x86_64`;
  `mexopencv.distdir()` and `make print-dist` give it), where the `.m` files
  of `src/opencv/+cv/` and `src/opencv-contrib/+cv/` are copied too. Intermediates
  are in `build/obj-<tag>/`. Edit the `.m` and `.cpp` in `src/opencv*/`, never the
  copies in `dist/`. The same name in core and contrib is a build error.
  Public `.m` files may be help stubs or class frontends calling private MEX
  dispatchers: inspect both before changing an interface.
- `dist/` keeps what a build produces: `dist/octave-<os>-<cpu>` (mexopencv) and
  `dist/opencv-<os>-<cpu>` (OpenCV install prefix, not the same thing). `build/`
  is scratch space (OpenCV's CMake tree, mexopencv objects, Docker test logs,
  `.venv`, `qt-tools`): never keep a file there that is needed to use or package `dist/`.
  The OpenCV build scripts write `dist/opencv-<os>-<cpu>/OPENCV_NONFREE`
  (`ON`/`OFF`) for the packaging scripts, which read it before the CMake cache.
- Layout of the rest: `scripts/` (build scripts by platform, `apply_patches.sh`),
  `patches/` (patches to opencv_contrib), `third_party/` (submodules),
  `packaging/` (Octave package scripts, MATLAB projects), `doc/`.
- `third_party/opencv` and `third_party/opencv_contrib` are dependency submodules, distinct
  from this project's `src/opencv-contrib/` wrappers.
- OpenCV's contrib sources are required even for some core wrappers:
  OpenCV 5 moved ML and parts of object detection there.
- Helpers linked from `build/obj-<tag>/libMxArray.a` do not provide a process-wide
  object registry shared by separately linked MEX modules.

## Build

Run from the repository root with Octave and mkoctfile on PATH:

```sh
export PKG_CONFIG_PATH="$PWD/dist/opencv-macos-$(uname -m)/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
pkg-config --modversion opencv5
make WITH_OCTAVE=1 WITH_CONTRIB=1 MEX='mkoctfile --mex' CXXFLAGS=-std=c++17 all contrib
```

- For one wrapper, replace `all contrib` with its output target, e.g.
  `dist/octave-linux-x86_64/+cv/resize.mex` (`make print-dist` gives the
  folder). Keep the same configuration flags.
- Plain `make` selects MATLAB, not Octave. The Octave Makefile defaults
  to `/usr/bin/mkoctfile`; override `MEX` for Homebrew installations.
- `bash scripts/macos/check_toolchain.sh` checks the local OpenCV/Octave link.
- `scripts/macos/build_opencv.sh` deletes `build/opencv-macos-<cpu>` and
  `dist/opencv-macos-<cpu>` before rebuilding. Do not run it as routine verification.
- `scripts/macos/build_mex.sh` contains legacy toolchain settings; verify
  against the current Makefile.
- `scripts/macos/build_opencv.sh` applies the patches in
  `patches/opencv_contrib` to the pinned contrib submodule (through
  `scripts/apply_patches.sh`). Do not edit `third_party/opencv_contrib` in place: this
  repository does not record those edits. Add or change a patch file, and
  rebuild OpenCV.
- `HELPCONV=true` (Makefile, Octave only) or `mexopencv.make('helpconv',true)`
  converts the help of the `.m` copies in `dist/<tag>/+cv` to Texinfo with
  `utils/helpconv` (Python 3.10+), so that `help cv.resize` is formatted in
  Octave. Only the copies change, never `src/`; classes (`classdef`) are left
  alone. It converts every unconverted `.m` of `dist/`, so it can be switched on
  for an existing folder; to switch it off, `make clean` (converted copies stay).
- OpenCV is built with `BUILD_opencv_apps=ON` on every platform, and the
  packages ship the programs it installs (`opencv_version`, ...): Windows
  package, Linux package (RUNPATH `$ORIGIN/../lib`) and macOS package (rpath
  `@loader_path/../lib`), all in `inst/<arch>/bin`. Each packaging script
  requires `opencv_version`; all of them also check that it runs. The MATLAB projects in `packaging/matlab/` do not ship them.
- Binary packages are Octave `pkg` packages on every platform
  (`packaging/octave/make_package_macos.sh`, `make_package_linux.sh`,
  `make_package_win64.ps1`; they read `dist/`), plus the MATLAB projects in
  `packaging/matlab/`. Their output goes to `packaging/octave/dist/` (ignored).
  There are no bundles (zip or tarball loaded with `addpath`): they were
  replaced by the packages.
- `img_hash` may require its separate library even with `opencv_world`;
  the Makefile detects and adds it.

## Windows (Octave)

- Octave for Windows is MinGW-w64: build OpenCV and the MEX files with the
  `g++` bundled in `<Octave>\mingw64\bin`. No MSVC, no external MSYS2/MinGW
  toolchain, no prebuilt OpenCV.
- OpenCV: `powershell -File scripts\windows\build_opencv_octave.ps1` (Ninja and
  Python from `build/.venv`, made with uv; `-Clean` starts over; `-NonFree`
  enables the patented algorithms, off by default). Install layout: `dist/opencv-windows-x86_64/x64/mingw/{bin,lib}`, library `libopencv_world510`.
- MEX files: use `mexopencv.make('opencv_contrib', true, 'progress', false,
  'keepgoing', true)` in `octave-cli`, not the Makefile. It builds
  `build/obj-octave-windows-x86_64/libMxArray.a`, links with it and writes
  `dist/octave-windows-x86_64`. Expected failure: `FreeType2_`.
- Run Octave with `dist\opencv-windows-x86_64\x64\mingw\bin` on `PATH` (no
  `DYLD_LIBRARY_PATH`), or call `mexopencv.setup` after `addpath(pwd)`: it sets the
  paths and the `PATH` of the session for the build in `dist/` (see its help). Exclude `TestBuild*`. The only expected failures are
  the 3 FreeType2 tests. See `KNOWN_ISSUES.md`.
- Package: `packaging/octave/make_package_win64.ps1` (pkg tarball, installs it to
  test). It reads `dist/` only.

## Linux (Docker)

- `scripts/linux/build.sh [--nonfree] [--test] [--package]` runs `scripts/linux/Dockerfile`
  on the `gnuoctave/octave:11.3.0` image (Ubuntu 26.04, amd64 only, pinned by
  digest). Run it on Linux, macOS or in WSL, not in Git Bash.
- OpenCV comes from GitHub at the commits recorded for the submodules
  `third_party/opencv` and `third_party/opencv_contrib`, not from the host checkout. mexopencv
  comes from the working tree, with CRLF normalised to LF inside the image.
- MEX files are built with the Makefile (`WITH_OCTAVE=1 WITH_CONTRIB=1`), not
  `mexopencv.make`. Output: `dist/octave-linux-x86_64` and `dist/opencv-linux-x86_64`, the test
  log in `build/docker-tests/` and the package in `packaging/octave/dist/`.
- Non-free OpenCV algorithms are off unless `--nonfree`. Judge a test run by the
  `Totals` in `build/docker-tests/RESULT.txt`.
- `--package` runs `packaging/octave/make_package_linux.sh` in the container and
  installs the tarball in a scratch prefix (`pkg install -local`, as root pkg is
  global otherwise). RUNPATH is set with patchelf. Do not edit a script while a
  build runs it: bash reads scripts as it goes.
- Image facts that matter: Octave is built with 64-bit integers and its OpenBLAS
  is ILP64, so OpenCV must not link LAPACK (`WITH_LAPACK=OFF`); test data such as
  `src/opencv/test/memorial.hdr` is binary, so only source files get their CRLF removed.
- Expected on Linux without `--nonfree`: 9 failures (SURF, BM3D, TonemapDurand).

## Qt help generator

Qt Help files (`.qch`) need Qt's `qhelpgenerator`. `mexopencv.qhelpgenerator()` returns the
command to run it, or `''`. It looks at `QHELPGENERATOR`, the `PATH`, the libexec folder of Qt 6
(Homebrew `qttools`, Linux `qt6-tools`), then `build/qt-tools`. On Windows, when none works, it
downloads Qt's tools there once (about 340 MB, Qt 6.7.3 MSVC like Octave 11.3, with `uvx
aqtinstall`, or `pip` in a private venv): nothing is added to git, and the build does not fail
without it. Never start the `qhelpgenerator.exe` of Octave 11.3 for Windows: it has size 0 and
Windows opens a blocking dialog. Clear `QT_PLUGIN_PATH` while it runs (Octave's MinGW plugins
crash it); the function does it for its own calls.

## Contents.m

`mexopencv.contents` lists the functions and classes of mexopencv, by repository and OpenCV
module, in the format of a MATLAB `Contents.m`. There are two files, both generated, never edited
by hand:

- **`dist/<tag>/Contents.m`, written by every build** (`mexopencv.make`, and `make` `all`,
  `contrib` and `mfiles`): only what the build has, that is the `.m` file and the MEX file behind
  it (a failed wrapper such as `FreeType2`, or the contrib without `opencv_contrib`, is not listed).
  The three packaging scripts read it, refuse a package whose OpenCV version differs from the one
  of the installed OpenCV, build the Octave `INDEX` from it (`% module:` lines and
  `%   cv.name  - text` lines: keep that format) and copy it to the package. A package therefore
  never lists a function that it does not ship. The Makefile warns, and does not fail, when it
  cannot run Octave (`MATLAB`, or `octave-cli` from the `PATH`); the packaging script then stops
  because the file is missing.
- **`Contents.m` at the repository root, checked in**: every `.m` file of `src/`, for MATLAB
  (`ver`, the toolbox). Regenerate it from the repository root, with Octave or MATLAB, when a
  wrapper (`.m` file in `src/opencv*/+cv/`) is added, removed or renamed, or its first help line
  (H1) changes: `mexopencv.contents('Contents.m')`, e.g.

  ```sh
  octave-cli --no-gui --no-init-file --quiet --eval "addpath(pwd); mexopencv.contents('Contents.m')"
  ```

  `MDoc('-contents')` calls the same function. Running it twice must give the same file: check
  `git diff Contents.m`.

How the entries are found:

- The module of an entry is the `@ingroup` of its C++ source (`+cv/name.cpp` or
  `+cv/private/name_.cpp`). A `.m` file with no C++ source takes the module, and the MEX file that
  counts as "built", of its superclass (`classdef X < cv.Y`), of the first `cv.*` it calls or of its
  MEX back end `Name_(...)`. The generator stops and lists the files with no module: add an
  `@ingroup` to the C++ source (or, for a file with no C++ source, derive it from or make it call a
  wrapper of that module) instead of editing the output.
- The summary text of an entry is the H1 of the `.m` file (`%NAME  summary`): fix the help, not
  `Contents.m`.
- The version line (`% Version 5.1.0 (OpenCV 5.1.0)`) is the `Version` option, which the Makefile
  gets from `pkg-config`, or else `third_party/opencv/modules/core/include/opencv2/core/version.hpp`.
- MATLAB reads it (`ver`). In Octave, `help mexopencv` and `help cv` show the packages, not these
  files: use `help(mexopencv.distdir())` or `help(mexopencv.root())` (the folder must be on the
  path, which `mexopencv.setup` does). Do not copy it into `+cv`: Octave could not find it there by
  name, `helpconv`, which converts every unconverted `.m` of `dist/+cv`, would treat it as a help
  stub, and `MDoc` reads the automatic list of `help('cv')`.

## Tests

Run a focused test class from the repository root:

```sh
export DYLD_LIBRARY_PATH="$PWD/dist/opencv-macos-$(uname -m)/lib"
octave-cli --no-gui --no-init-file --no-history --quiet --eval "root = pwd; dist = mexopencv.distdir(); addpath(root, [root '/src/opencv/test'], dist, [dist '/+cv/private']); [~,ok]=UnitTest('ContribModules',true,'MatchPattern','^TestResize$','LogFile','','XUnitFile','','Verbosity',2); exit(~ok);"
```

- Remove `MatchPattern` and its value for the full core/contrib suite. Use
  `'^(?!TestBuild).'` to skip `TestBuildL18` and `TestBuildConfigL19`: they
  run `make` inside the repository and can rebuild `dist/` and `build/obj-*`.
- Octave needs the output folder `dist/<tag>` and its private folder
  `dist/<tag>/+cv/private` on the path, besides the repository root (it
  holds `+mexopencv` and the test data); adding only the root is
  insufficient.
- `DYLD_LIBRARY_PATH` must reach `octave-cli`. SIP-protected tools
  (`/usr/bin/timeout`, `/usr/bin/make`, `/bin/bash`) drop it from the
  environment they inherit, so export it in the same shell that starts
  `octave-cli`, with no `timeout` or `make` in between.
- `UnitTest` discovers `Test*.m` classes in `src/opencv/test/unit_tests` and
  `src/opencv-contrib/test/unit_tests`. Its filter is a class-name regex,
  not a filename glob. `src/opencv/+cv/+test/MxArrayTest.m` (copied to
  `dist/<tag>/+cv/+test`) is a separate test suite.
- Without explicit empty `LogFile`/`XUnitFile`, tests write timestamped
  logs and `tests.xml` into the working directory.
- Individual tests may need datasets, models or optional modules. Report
  skipped tests separately from passing tests.
- Run crash-prone argument, memory and callback regressions in isolated
  Octave processes with timeouts.
- The Octave crash that used to follow the full contrib suite (bus error or
  segfault, exit 138/139, after the `RESULT` line) was a heap overflow in
  `RetinaFastToneMapping::create()` of opencv_contrib. It is fixed by a
  patch in `patches/opencv_contrib`, which takes effect only after
  OpenCV is rebuilt. See `KNOWN_ISSUES.md`. Judge correctness by the
  `RESULT` line, not the exit code.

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
