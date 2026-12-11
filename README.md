[![License](https://img.shields.io/badge/license-BSD%203--Clause-blue.svg)](LICENSE)

# mexopencv

mexopencv lets you call [OpenCV][opencv] from [Octave][octave] and
[MATLAB][matlab]. It provides MEX functions for hundreds of OpenCV APIs, in the
`cv` package, and a C++ library that converts between Octave/MATLAB arrays and
OpenCV data types. Use it to prototype OpenCV applications, to use OpenCV as an
external toolbox, or as a base for your own MEX functions.

This repository is a fork of [kyamagu/mexopencv](https://github.com/kyamagu/mexopencv)
(Kota Yamaguchi). It targets **OpenCV 5.1.0** and adds Octave support.

## Contents

- [mexopencv](#mexopencv)
  - [Contents](#contents)
  - [Supported platforms](#supported-platforms)
  - [Requirements](#requirements)
  - [Where the files go](#where-the-files-go)
  - [Build on macOS with Octave](#build-on-macos-with-octave)
  - [Build on Windows with Octave](#build-on-windows-with-octave)
  - [Build on Linux with Octave, in Docker](#build-on-linux-with-octave-in-docker)
  - [Build on other platforms](#build-on-other-platforms)
    - [MATLAB on macOS or Linux](#matlab-on-macos-or-linux)
    - [Linux with Octave, without Docker](#linux-with-octave-without-docker)
    - [Windows with MATLAB](#windows-with-matlab)
  - [Use mexopencv](#use-mexopencv)
  - [Run the tests](#run-the-tests)
  - [Create a package](#create-a-package)
    - [Octave package](#octave-package)
      - [macOS](#macos)
      - [Windows](#windows)
      - [Linux](#linux)
    - [MATLAB toolbox](#matlab-toolbox)
  - [Repository layout](#repository-layout)
  - [Troubleshooting](#troubleshooting)
  - [Known issues](#known-issues)
  - [License](#license)

## Supported platforms

| Platform | Status |
| --- | --- |
| macOS on Apple silicon, Octave 11.3, OpenCV 5.1.0 | Built and tested. |
| MATLAB, any platform | Build and packaging files are inherited from upstream. Not tested in this fork. |
| Windows 11, Octave 11.3 (MinGW-w64), OpenCV 5.1.0 | Built and tested, with one known limit: `cv.FreeType2` is not built. See [Known issues](#known-issues). |
| Linux x86-64, Octave 11.3 (Docker image), OpenCV 5.1.0 | Built and tested in Docker: 1687 tests passed, 9 failed (SURF, BM3D and TonemapDurand, which are non-free), 108 incomplete (skipped). The Octave package installs, works and uninstalls. See [Build on Linux](#build-on-linux-with-octave-in-docker). |
| Linux without Docker, MATLAB on Windows | Instructions are inherited from upstream. Not tested in this fork. |

mexopencv supports exactly one OpenCV version: the **5.1.0 release**. Do not
use the `master` branch of `opencv` or `opencv_contrib`. This repository pins
both as git submodules under `third_party/`.

## Requirements

| Requirement | Details |
| --- | --- |
| Octave or MATLAB | Octave 11.3 is the tested version. |
| OpenCV 5.1.0 | Built together with the `opencv_contrib` modules. OpenCV 5 moved the machine-learning module and parts of object detection into `opencv_contrib`, so even the core functions need it. |
| C++17 compiler and `make` | Xcode Command Line Tools on macOS, `g++` on Linux. |
| `pkg-config` | Must find `opencv5.pc`. |
| CMake | To build OpenCV from the submodules. |

## Where the files go

Every build follows the same rule:

- `dist/` keeps what you use. `dist/octave-<os>-<cpu>/` is the `+cv` package
  (`.m` and `.mex` files) and `dist/opencv-<os>-<cpu>/` is the OpenCV install
  that the MEX files load at run time.
- `build/` is scratch space: the CMake build tree of OpenCV
  (`build/opencv-<os>-<cpu>/`), the objects of the MEX files
  (`build/obj-*/`), the logs of the Docker tests and the Python environment of
  the Windows script. Delete it when a build is done; `dist/` still works.
  The next build starts from scratch, which for OpenCV takes about an hour.
- The source tree is never written to.

The OpenCV build scripts record in `dist/opencv-<os>-<cpu>/OPENCV_NONFREE`
whether the patented algorithms were enabled, so the packaging scripts do not
need `build/`.

## Build on macOS with Octave

This is the tested configuration. Run all commands from the repository root.

1. Install the tools with [Homebrew](https://brew.sh/):

    ```sh
    brew install cmake pkg-config ffmpeg octave
    ```

2. Fetch the OpenCV sources, which are git submodules:

    ```sh
    git submodule update --init --depth 1 third_party/opencv third_party/opencv_contrib
    ```

3. Build OpenCV 5.1.0 and install it into `dist/opencv-macos-<cpu>`:

    ```sh
    scripts/macos/build_opencv.sh
    ```

    The script applies the patches in `patches/opencv_contrib` to the
    contrib sources, deletes `build/opencv-macos-<cpu>` and `dist/opencv-macos-<cpu>`, and
    rebuilds both from scratch. This takes a while. Repeat it only when OpenCV
    itself changes.

4. Build the MEX files:

    ```sh
    export PKG_CONFIG_PATH="$PWD/dist/opencv-macos-$(uname -m)/lib/pkgconfig"
    pkg-config --modversion opencv5    # prints 5.1.0
    make WITH_OCTAVE=1 WITH_CONTRIB=1 MEX='mkoctfile --mex' \
        CXXFLAGS=-std=c++17 all contrib
    ```

    The build never writes in the source tree. The `+cv` package (the `.m` and
    `.mex` files, core and contrib together) is made in
    `dist/octave-macos-<cpu>/`, for example `dist/octave-macos-arm64`, and the
    objects and `libMxArray.a` in `build/obj-octave-macos-<cpu>/`.

    To rebuild a single function, replace `all contrib` with its output file,
    for example `dist/octave-macos-arm64/+cv/resize.mex`, and keep the other
    options. `make print-dist` prints the output folder.

5. Let the MEX files find the OpenCV libraries:

    ```sh
    export DYLD_LIBRARY_PATH="$PWD/dist/opencv-macos-$(uname -m)/lib"
    ```

6. Check the build:

    ```sh
    octave-cli --no-gui --eval "addpath(pwd, mexopencv.distdir(), fullfile(mexopencv.distdir(), '+cv', 'private')); disp(cv.add(uint8([1 2 3]), uint8([4 5 6])))"
    ```

    The output is `5 7 9`.

Notes:

- Plain `make` builds for MATLAB. `WITH_OCTAVE=1` selects Octave. The Octave
  Makefile defaults to `/usr/bin/mkoctfile`, which Homebrew does not provide,
  so pass `MEX='mkoctfile --mex'`.
- `bash scripts/macos/check_toolchain.sh` checks that the installed OpenCV and Octave
  link together. Run it before step 4 if the build fails.
- To recompile one OpenCV source file after you change it, run
  `cmake --build build/opencv-macos-<cpu>` and then
  `cmake --install build/opencv-macos-<cpu>` instead of step 3.
- `make` accepts more options. See the comments at the top of the `Makefile`.

## Build on Windows with Octave

Octave for Windows is a MinGW-w64 build, so everything that links with it must
be built with the `g++` that ships with Octave: OpenCV and the MEX files. Do
not use MSVC, and do not mix in another MinGW or MSYS2 toolchain or an OpenCV
package from it, because their C++ runtime and ABI differ. Run the commands
from the repository root in PowerShell.

1. Install [Octave 11.3 for Windows][octave-win], [Git for Windows][git-win]
   and [uv][uv]. Octave provides `g++`, `cmake` and `pkg-config`. uv provides
   Ninja and Python (in `build/.venv`). Visual Studio is not needed.

2. Fetch the OpenCV sources, which are git submodules:

    ```powershell
    git submodule update --init --depth 1 third_party/opencv third_party/opencv_contrib
    ```

3. Build OpenCV 5.1.0 and install it into `dist/opencv-windows-x86_64`:

    ```powershell
    powershell -File scripts\windows\build_opencv_octave.ps1
    ```

    The script applies the patches in `patches/opencv_contrib`,
    creates `build/.venv` with Ninja, configures OpenCV with the contrib
    modules, builds and installs it. The build is incremental: pass `-Clean`
    to delete `build/opencv-windows-x86_64` and `dist/opencv-windows-x86_64` first. This takes about an
    hour. Extra CMake options go through `-CMakeArgs`.

    The patented algorithms of OpenCV (SURF, BM3D denoising, TonemapDurand)
    are off by default, so that the build can be redistributed: `cv.SURF`,
    `cv.bm3dDenoising` and `cv.TonemapDurand` then raise an error. Pass
    `-NonFree` to enable them for local use; the package script reports which
    mode OpenCV was built in. Switching modes rebuilds part of OpenCV.

    The libraries are installed in `dist/opencv-windows-x86_64/x64/mingw/lib` and the DLLs in
    `dist/opencv-windows-x86_64/x64/mingw/bin`, together with the programs of OpenCV's `apps/`
    folder (`opencv_version.exe`, `opencv_interactive-calibration.exe`, ...). They are shipped in
    the packages too (see [Create a package](#create-a-package)). For an OpenCV already built,
    run the script again (without `-Clean`): it only builds and installs what is missing.

4. Build the MEX files with Octave itself. The folder with the OpenCV DLLs
   must be on `PATH`, and `mexopencv.make` takes `dist/opencv-windows-x86_64` as the OpenCV
   location by default:

    ```powershell
    $env:PATH = "$PWD\dist\opencv-windows-x86_64\x64\mingw\bin;$env:PATH"
    $env:PATH = "C:\Program Files\GNU Octave\Octave-11.3.0\mingw64\bin;$env:PATH"
    octave-cli --no-gui --eval "addpath(pwd); mexopencv.make('opencv_contrib', true, 'progress', false, 'keepgoing', true)"
    ```

    The `+cv` package (the `.m` and `.mex` files, core and contrib together)
    is made in `dist/octave-windows-x86_64/`, and the objects and
    `libMxArray.a` in `build/obj-octave-windows-x86_64/`; the source tree is
    not written to. The build compiles one file at a time and takes a
    long while. With `keepgoing`, a file that fails to compile is listed at
    the end instead of stopping the build. Expect one failure,
    `src/opencv/+cv/private/FreeType2_.cpp` (see [Known issues](#known-issues)).

    Optional: add `'helpconv', true` to format the help in Octave. It converts
    the help text of the `.m` files copied to `dist/octave-windows-x86_64/+cv`
    to Texinfo, so that `help cv.resize` is formatted; the sources in `src/` are
    not changed, and classes such as `cv.VideoCapture` keep their plain help. It
    needs Python 3.10 or later (`py -3` or `python`) and can be added to an
    existing build, since it converts every file not converted yet. To switch it
    off again, run `mexopencv.make('clean',true)` first. See `utils/helpconv/README.md`. With the
    Makefile, the same is `HELPCONV=true`.

    ```powershell
    octave-cli --no-gui --eval "addpath(pwd); mexopencv.make('opencv_contrib', true, 'progress', false, 'keepgoing', true, 'helpconv', true)"
    ```

5. Check the build, in the same PowerShell session:

    ```powershell
    octave-cli --no-gui --eval "addpath(pwd, mexopencv.distdir(), fullfile(mexopencv.distdir(), '+cv', 'private')); disp(cv.add(uint8([1 2 3]), uint8([4 5 6])))"
    ```

    The output is `5 7 9`. To run the unit tests, see
    [Run the tests](#run-the-tests).

## Build on Linux with Octave, in Docker

The build runs in a container made from the official `gnuoctave/octave:11.3.0`
image (Ubuntu 26.04, Octave 11.3.0 in `/usr`, pinned by digest in
`scripts/linux/Dockerfile`). Nothing is installed on the host and nothing
in the repository is overwritten: the Windows and macOS builds stay as they are.

Requirements: Docker with BuildKit, on Linux, macOS, or WSL (not Git Bash), and
access to GitHub, where the build fetches OpenCV. The image is `linux/amd64`
only; on an arm64 host it runs under emulation and is very slow.

```sh
scripts/linux/build.sh            # OpenCV + MEX files
scripts/linux/build.sh --test     # also run the unit tests
scripts/linux/build.sh --package  # also make the Octave package and test it
scripts/linux/build.sh --nonfree  # with the patented algorithms (local use only)
```

What the script does:

1. It reads the commits pinned by the submodules `third_party/opencv` and
   `third_party/opencv_contrib`, and fetches exactly those from GitHub into the image. The
   submodule checkouts on the host are not used, so line endings and local edits
   do not matter. The patches in `patches/opencv_contrib` are applied.
2. It builds OpenCV 5.1.0 with the contrib modules (`opencv_world`, FFmpeg from
   the system, no GUI toolkit) and installs it in the image. The CMake build
   tree is a BuildKit cache, so a failed or interrupted build resumes. This
   takes about an hour.
3. It builds the core and contrib MEX files with the `Makefile`
   (`WITH_OCTAVE=1 WITH_CONTRIB=1`), in parallel. The sources are those of the
   working tree, uncommitted changes included, with LF line endings.
4. With `--test`, it runs the unit tests in the image (all but `TestBuild*`)
   and keeps the log. Read the `Totals`, not the exit code.
5. With `--package`, it makes the Octave package (see
   [Linux](#linux)) and installs it in a scratch prefix to check it.

The output goes to `dist/octave-linux-x86_64/` (the `+cv` package, `.m` and
`.mex` files, with `BUILD_INFO.txt`: the same as after a native build) and
`dist/opencv-linux-x86_64/` (the OpenCV install). With `--test`, the log
`tests.log` and `RESULT.txt` are in `build/docker-tests/`, and with `--package`
the tarball is in `packaging/octave/dist/`. As on Windows, the
non-free algorithms (SURF, BM3D, TonemapDurand) are off unless you pass
`--nonfree`; the 9 failing tests are the ones that use them.

The OpenCV build differs from the macOS one in three options, for reasons that
the comments in `scripts/linux/Dockerfile` give: no LAPACK (the Octave
image ships an OpenBLAS with 64-bit integers, which OpenCV would call with
32-bit integers and crash in `cv.calibrateCamera`), no Intel IPP (nothing
proprietary to download or redistribute), and no GUI toolkit.

Limits:

- The MEX files link to the OpenCV libraries and to the FFmpeg, Tesseract and
  HDF5 libraries of Ubuntu 26.04. They run in that image, or on a system with
  the same libraries, a compatible glibc and Octave 11.3. Use the Octave
  package ([Linux](#linux)) rather than the loose files.
- To use the loose files outside the container, put `artifacts/opencv/lib` on
  `LD_LIBRARY_PATH` in the shell that starts Octave.
- `cv.FreeType2` is built here, unlike on Windows.

## Build on other platforms

These instructions are inherited from upstream and are not tested in this fork.

### MATLAB on macOS or Linux

Install OpenCV 5.1.0 with the contrib modules so that `pkg-config --modversion
opencv5` reports 5.1.0, then run:

```sh
make MATLABDIR=/path/to/MATLAB all contrib
```

### Linux with Octave, without Docker

Build OpenCV 5.1.0 from [source][opencv-src] with the
[contrib modules][contrib-src], and install it:

```sh
cd <opencv_build_dir>
cmake -D OPENCV_EXTRA_MODULES_PATH=<opencv_contrib>/modules <opencv_src_dir>
make
sudo make install
```

Distribution packages (such as `libopencv-dev`) are usually older than 5.1.0
and do not work. Then, from the mexopencv directory:

```sh
pkg-config --cflags --libs opencv5    # must succeed
make WITH_OCTAVE=1 WITH_CONTRIB=1 all contrib
```

### Windows with MATLAB

Build OpenCV as described in the [upstream wiki][wiki-windows], which was
written for OpenCV 3. Then, in MATLAB:

```matlab
addpath('C:\path\to\mexopencv')
mexopencv.make('opencv_path', 'C:\OpenCV\build')                         % core
mexopencv.make('opencv_path', 'C:\OpenCV\build', 'opencv_contrib', true) % with contrib
mexopencv.make('clean', true)                                            % remove the build output
```

`opencv_path` is the `CMAKE_INSTALL_PREFIX` that you used to build OpenCV.
The output is in `dist/matlab-windows-x86_64/`. Clean it before you build with
a different configuration. (This path of the build is not tested in this fork.)

## Use mexopencv

Add the build output to the path (or load the
[package](#octave-package)), then call the functions through the `cv`
package. The repository root holds `+mexopencv` and the test data, and
`dist/<tag>` holds the `cv` package that you built. `mexopencv.distdir()` returns
that folder.

The simplest way to use the build, for example to debug it, is `mexopencv.setup`.
It changes only the current session (no package is installed):

```matlab
addpath('/path/to/mexopencv');   % the repository root
mexopencv.setup                  % path, OpenCV DLLs (Windows), check that it loads
```

It adds the repository root, `dist/<tag>` and `dist/<tag>/+cv/private` to the
path, puts the OpenCV DLLs and applications on the `PATH` (Windows) and runs
`cv.Utils.version()` to check that OpenCV is found. On macOS and Linux the
loader reads `DYLD_LIBRARY_PATH` or `LD_LIBRARY_PATH` when the program starts,
so set it before you start Octave or MATLAB (the message of `mexopencv.setup`
gives the command). Do not use it together with a loaded package: `pkg unload
mexopencv` first. The manual steps that it does are these:

```matlab
addpath('/path/to/mexopencv');
addpath('/path/to/mexopencv/dist/octave-linux-x86_64');             % the platform you built
addpath('/path/to/mexopencv/dist/octave-linux-x86_64/+cv/private'); % Octave only, see below

img = cv.imread('/path/to/image.png');
out = cv.GaussianBlur(img, 'KSize', [5 5]);
```

Octave does not search the `private` folders of a package, so you must add them
to the path yourself. The test command in [Run the tests](#run-the-tests) and
the package (`PKG_ADD`) do this.

Prefer the `cv.` prefix over `import cv.*`: some functions, such as
`cv.imread`, have the same name as built-in functions.

To list the functions and read their documentation:

```matlab
help cv                  % all functions in the package
help cv.VideoCapture     % one function or class
```

The `src/opencv/samples/` and `src/opencv-contrib/samples/` directories contain examples. To generate HTML help pages in
`doc/matlab/`, run `addpath('utils'); MDoc` in MATLAB. The
[online documentation][docs-online] is for the upstream OpenCV 3 version. To
build the C++ API documentation with Doxygen, run `make doc`.

## Run the tests

Run the unit tests from the repository root, with `DYLD_LIBRARY_PATH` set as in
the build steps:

```sh
octave-cli --no-gui --no-init-file --no-history --quiet --eval "root = pwd; dist = mexopencv.distdir(); addpath(root, [root '/src/opencv/test'], dist, [dist '/+cv/private']); r = UnitTest('ContribModules', true, 'MatchPattern', '^(?!TestBuild).', 'LogFile', '', 'XUnitFile', '', 'Verbosity', 1); printf('\nRESULT passed=%d failed=%d incomplete=%d\n', r.Passed, r.Failed, r.Incomplete);"
```

The test run succeeded if the output has a `RESULT` line with `failed=0`.
Tests that need datasets, models, or optional modules are counted as
`incomplete`, not `failed`.

- The command skips `TestBuildL18` and `TestBuildConfigL19`, because they run
  `make` inside the repository and can rebuild `dist/` and `build/obj-*`.
  To include them, remove the `MatchPattern` argument.
- To run one test class, use `'MatchPattern', '^TestResize$'` instead. The
  value is a regular expression matched against the class name.
- The test classes are in `src/opencv/test/unit_tests/` and
  `src/opencv-contrib/test/unit_tests/`. The test data (images, videos,
  models) is in `src/opencv/test/`.
- On Windows, put `dist\opencv-windows-x86_64\x64\mingw\bin` on `PATH` instead of setting
  `DYLD_LIBRARY_PATH`, and add `'Progress', false` in `octave-cli`. Last run
  on Windows 11: 1708 passed, 3 failed (all FreeType2, see
  [Known issues](#known-issues)), 93 incomplete in 1804 tests.
- In MATLAB, run `addpath('src/opencv/test'); UnitTest;`.

## Create a package

Package after you build mexopencv. Both packages contain compiled binaries.
The Octave scripts read the build output of their platform in
`dist/octave-<os>-<cpu>` (set `DIST_DIR`, or `-DistDir` on Windows, to use
another folder) and the OpenCV install in `dist/opencv-<os>-<cpu>`.

### Octave package

On every platform the Octave package is a real Octave package, installed with
`pkg install` and loaded with `pkg load mexopencv`. It holds the MEX files, the
OpenCV libraries and the OpenCV applications (`opencv_version`, ... from
OpenCV's `apps/` folder, built on every platform with `BUILD_opencv_apps=ON`;
which ones are built depends on the OpenCV modules, and those with a window need
a GUI backend, which the Docker image does not have). Each platform has its own
package, made on that platform after you build mexopencv there.

#### macOS

To create it, after [building mexopencv on macOS](#build-on-macos-with-octave):

```sh
packaging/octave/make_package_macos.sh
```

The script writes
`packaging/octave/dist/mexopencv-<version>-octave-<octave>-macos-<arch>.tar.gz`,
for example `mexopencv-5.1.0-octave-11.3.0-macos-arm64.tar.gz`. It builds
nothing and does not change the repository. The layout is the one described for
Windows below. The OpenCV libraries are in `inst/<arch>/lib` and the
applications in `inst/<arch>/bin`; each binary gets an rpath to find them, and
is signed again (ad hoc), so the package needs no `DYLD_LIBRARY_PATH` and not the
build tree. The script then installs the tarball in a scratch prefix, in three
Octave sessions without `DYLD_LIBRARY_PATH`, and checks that it loads, works and
uninstalls (`--skip-test` skips this).

To install it, in Octave:

```matlab
pkg install mexopencv-5.1.0-octave-11.3.0-macos-arm64.tar.gz
pkg load mexopencv
```

The package works only on a machine like the one that built it, because the MEX
files and the OpenCV library load some libraries by absolute path. The
`SystemRequirements` field of `DESCRIPTION` lists them:

- The same operating system and CPU architecture.
- The same Homebrew Octave version.
- The Homebrew libraries that OpenCV uses, such as FFmpeg, HDF5, and Tesseract.

This script has not been run on a Mac yet (it was written from the Linux script
and the former macOS bundle script): report a failure of its checks.

#### Windows

On Windows the Octave package is a real Octave package, installed with
`pkg install`. To create it, after
[building mexopencv on Windows](#build-on-windows-with-octave):

```powershell
powershell -File packaging\octave\make_package_win64.ps1
```

The script writes
`packaging\octave\dist\mexopencv-<version>-octave-<octave>-windows-<arch>.tar.gz`,
for example `mexopencv-5.1.0-octave-11.3.0-windows-x86_64.tar.gz`. It builds
nothing and does not change the repository. The package follows the layout of
the Octave manual ("Creating Packages"): `DESCRIPTION`, `COPYING`, `INDEX`,
`NEWS`, `PKG_ADD`, `PKG_DEL`, `doc/` (the licenses of OpenCV and of the
libraries in it), and `inst/` with the `.m` files. The MEX files, their `.m`
help stubs, the OpenCV DLLs and the OpenCV applications (in `bin/`) are in `inst/<arch>/`, where `<arch>` is the
architecture directory of the Octave that built it (for example
`x86_64-w64-mingw32-api-v61`), so there is nothing to compile at install time.

The script then checks the package in scratch folders, with three Octave
sessions that have no reference to the build tree: `pkg install`, `pkg load`
and use (core and contrib functions, a class, `help`), then `pkg uninstall`.
Your own packages and settings are not touched. `-SkipTest` skips this.

To install it, in Octave:

```matlab
pkg install mexopencv-5.1.0-octave-11.3.0-windows-x86_64.tar.gz
pkg load mexopencv
```

Add `pkg load mexopencv` to your `.octaverc` to load it in every session. `pkg
load` also puts the OpenCV DLLs and the applications on the `PATH` (try
`system('opencv_version')`), and `pkg describe -verbose
mexopencv` lists the functions. To remove it, run `pkg uninstall mexopencv` in
a session that has not loaded it: Windows cannot delete DLLs that are in use.

The package works only with the same Octave version (`Depends: octave (>=
11.3.0)`), because the MEX files and the OpenCV DLLs also load DLLs from the
Octave installation (`libstdc++`, `libhdf5`, `liboctmex`, ...). The
`SystemRequirements` field of `DESCRIPTION` lists them. The package does not
include the test helpers of `+cv/+test`, so 8 tests of the suite that use
them fail when you run it against an installed package.

#### Linux

On Linux the Octave package is a real Octave package too, with the layout
described for Windows above. It is made from the Docker build:

```sh
scripts/linux/build.sh --package
```

This writes `packaging/octave/dist/mexopencv-<version>-octave-<octave>-linux-x86_64.tar.gz`
(about 62 MB). The script that makes it, `packaging/octave/make_package_linux.sh`,
runs inside the container and also works on a Linux machine where mexopencv is
built (see its header for the environment variables). The MEX files and the
two OpenCV libraries are in `inst/<arch>/` (`x86_64-pc-linux-gnu-api-v61`);
each binary gets a `RUNPATH` of `$ORIGIN`, so the package needs neither
`LD_LIBRARY_PATH` nor the build tree. The script installs the tarball in a
scratch prefix, in three Octave sessions without `LD_LIBRARY_PATH`, and checks
that OpenCV is loaded from the package.

To install it, in Octave:

```matlab
pkg install mexopencv-5.1.0-octave-11.3.0-linux-x86_64.tar.gz
pkg load mexopencv
```

Unlike on Windows, `pkg uninstall mexopencv` works in a session that has loaded
the package. As root, `pkg` installs and uninstalls globally unless you add
`-local`.

The package does not ship the system libraries that OpenCV links to (FFmpeg,
Tesseract, HDF5, the C and C++ runtime, ...) or the libraries of Octave. The
`SystemRequirements` field of `DESCRIPTION` lists the Ubuntu 26.04 packages;
install them with `apt`. It works with Octave 11.3 on a system with those
libraries, such as Ubuntu 26.04 or the `gnuoctave/octave:11.3.0` image. The
test helpers of `+cv/+test` are not included.

### MATLAB toolbox

The toolbox projects are `packaging/matlab/mexopencv_mac64.prj` and
`packaging/matlab/mexopencv_win64.prj`. In MATLAB, open the project for your
platform and click **Package Toolbox**.

The projects were created when they were in the repository root and for older
mexopencv releases. Before you package, set the toolbox folder to the
repository root, and check the version number and the file list.

## Repository layout

| Path | Contents |
| --- | --- |
| `+mexopencv/` | Utility functions for building and using mexopencv (`mexopencv.make`, `mexopencv.distdir`, ...). |
| `src/opencv/` | The wrappers of the OpenCV modules. `+cv/*.cpp` (MEX), `+cv/*.m` (the help file of each function, and the class front ends), `+cv/private/` (MEX back ends of the classes), the shared C++ (`MxArray.cpp`, `mexopencv_*.cpp`), `include/` (headers), `test/` (unit tests and test data) and `samples/`. |
| `src/opencv-contrib/` | The same layout for the wrappers of the opencv_contrib modules. Not the OpenCV contrib sources: those are in `third_party/opencv_contrib`. |
| `dist/` | Everything the builds produce and keep, one folder per platform: `octave-<os>-<cpu>` (`octave-windows-x86_64`, `octave-linux-x86_64`, `octave-macos-arm64`), the `+cv` package with the `.m` and `.mex` files of the core and contrib together, and `opencv-<os>-<cpu>`, the OpenCV install. Generated and ignored. |
| `build/` | Scratch directory for the intermediate files (OpenCV's CMake build tree `opencv-<os>-<cpu>/`, the mexopencv objects `obj-*/`, the test logs of the Docker build, the Python environment `.venv/`). Generated and ignored: delete it whenever a build is done. |
| `scripts/` | The build scripts by platform: `macos/`, `windows/` (`matlab/` holds the old MATLAB and Visual Studio scripts) and `linux/` (Docker), and `apply_patches.sh`. `LICENSE` (MIT) is here too. |
| `patches/` | Local patches to opencv_contrib, applied by the OpenCV build scripts. |
| `third_party/` | The OpenCV sources, as the submodules `opencv/` and `opencv_contrib/`. |
| `packaging/` | MATLAB toolbox projects (`matlab/`) and the Octave package scripts, one per platform (`octave/`). |
| `doc/`, `utils/` | Documentation sources and tools (`MDoc.m` builds the HTML help, `publish_samples.m` the published samples). |
| `Makefile`, `Doxyfile` | Build and documentation configuration. |
| `Contents.m`, `info.xml`, `demos.xml` | MATLAB help and toolbox metadata. `Contents.m` lists every function and class by OpenCV module (read by MATLAB's `ver`, shown by `help(mexopencv.root())` in Octave); Regenerate it with `mexopencv.contents('Contents.m')` (MATLAB or Octave, no build needed) after adding or removing a wrapper. Each build also writes `dist/<tag>/Contents.m`, the list of what it built, from which the package scripts make the Octave `INDEX`. |
| `AGENTS.md`, `KNOWN_ISSUES.md` | Notes for contributors and coding agents, and the known limits. |

## Troubleshooting

| Message | Cause and fix |
| --- | --- |
| `Library not loaded: @rpath/libopencv_world.501.dylib` | The loader cannot find OpenCV. Set `DYLD_LIBRARY_PATH` to `dist/opencv-<os>-<cpu>/lib`, or use the [package](#octave-package). |
| `OpenCV 5 package was not found in pkg-config search path` | Set `PKG_CONFIG_PATH` to `dist/opencv-<os>-<cpu>/lib/pkgconfig` before you run `make`. |
| `make` cannot run `mkoctfile` | Add `MEX='mkoctfile --mex'` to the `make` command. |
| `'Something_' undefined` in Octave | The `private` folders are not on the path. Add them as described in [Use mexopencv](#use-mexopencv). |
| `member 'Something' in package 'cv' does not exist` | The function is a contrib function, or `dist/<tag>` is not on the path. Build with `WITH_CONTRIB=1` (or `'opencv_contrib', true`) and add `dist/<tag>` to the path. |

## Known issues

[KNOWN_ISSUES.md](KNOWN_ISSUES.md) lists open problems, their causes, and
workarounds.

## License

The code may be redistributed under the [BSD 3-Clause license](LICENSE).

[opencv]: https://opencv.org/
[octave]: https://www.gnu.org/software/octave/
[octave-win]: https://octave.org/download#ms-windows
[git-win]: https://git-scm.com/download/win
[uv]: https://docs.astral.sh/uv/
[matlab]: https://www.mathworks.com/products/matlab.html
[opencv-src]: https://github.com/opencv/opencv/releases/tag/5.1.0
[contrib-src]: https://github.com/opencv/opencv_contrib/releases/tag/5.1.0
[wiki-windows]: https://github.com/kyamagu/mexopencv/wiki/Installation-%28Windows%2C-MATLAB%2C-OpenCV-3%29
[docs-online]: http://kyamagu.github.io/mexopencv/matlab
