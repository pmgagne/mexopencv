# syntax=docker/dockerfile:1
#
# Linux build of OpenCV 5.1.0 + mexopencv (Octave MEX files), inside Docker.
#
# Build context: the repository root. Use scripts/linux/build.sh, which
# passes the build arguments below; the stages are:
#
#   base          Octave image + the libraries OpenCV needs
#   sources       OpenCV and opencv_contrib at the revisions the submodules pin,
#                 with the local patches of patches/ applied
#   opencv        OpenCV built and installed to /opt/opencv
#   mex           the core and contrib MEX files, built with the Makefile
#                 (dist/octave-linux-x86_64/+cv, without the .m files, so that a
#                 change of a help text does not rebuild them)
#   repo          the whole repository on top of it, and the .m files copied
#                 to dist/
#   tests         the unit test suite, run against dist/
#   artifacts     (scratch) OpenCV install + dist/, for --output
#   test-results  (scratch) the test log and its Totals, for --output
#   package       the Octave package (pkg install), installed and tested
#   package-out   (scratch) the package tarball, for --output
#
# The sources of OpenCV come from GitHub (pinned revisions, shallow fetch), not
# from the working tree: they are the same on every host and the working tree
# may hold other line endings. The sources of mexopencv come from the build
# context, with uncommitted changes, and their line endings are normalised to LF.

# Octave version = the Octave that will load the MEX files: the MEX API must
# match. Pinned by digest (amd64 only; the image has no arm64 variant).
ARG OCTAVE_IMAGE=gnuoctave/octave:11.3.0@sha256:b22abbe607c15ed821521ab9cf8a7c466dc47506730a0de9503bd554731b3e32

# ---------------------------------------------------------------------------
FROM ${OCTAVE_IMAGE} AS base
# bash, because the steps below use $'...' and fail on the first error
SHELL ["/bin/bash", "-eu", "-c"]
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
 && apt-get install --no-install-recommends --yes \
        ca-certificates git cmake ninja-build pkg-config build-essential \
        libavcodec-dev libavformat-dev libswscale-dev libavutil-dev libswresample-dev \
        libfreetype-dev libharfbuzz-dev \
        libtesseract-dev libleptonica-dev \
        libhdf5-dev \
        libeigen3-dev \
 && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------------------------
FROM base AS sources
# Revisions of the submodules third_party/opencv and third_party/opencv_contrib
# (git gitlinks).
ARG OPENCV_REV
ARG CONTRIB_REV
RUN test -n "$OPENCV_REV" && test -n "$CONTRIB_REV" \
 || { echo "error: pass --build-arg OPENCV_REV=... CONTRIB_REV=... (use scripts/linux/build.sh)" >&2; exit 1; }
RUN set -eu; \
    fetch() { \
        git init -q "$2" && cd "$2" \
        && git remote add origin "https://github.com/opencv/$1.git" \
        && git fetch -q --depth 1 origin "$3" \
        && git -c advice.detachedHead=false checkout -q FETCH_HEAD; \
    }; \
    fetch opencv         /src/opencv  "$OPENCV_REV"; \
    fetch opencv_contrib /src/contrib "$CONTRIB_REV"

# Local fixes for the pinned opencv_contrib (see KNOWN_ISSUES.md). The script
# stops if a patch no longer applies.
COPY scripts/apply_patches.sh /build/scripts/apply_patches.sh
COPY patches/ /build/patches/
RUN find /build -type f -exec sed -i 's/\r$//' {} + \
 && bash /build/scripts/apply_patches.sh /src/contrib

# ---------------------------------------------------------------------------
FROM sources AS opencv
# ON enables the patented algorithms (SURF, BM3D, TonemapDurand): local use only.
ARG NONFREE=OFF
ARG JOBS=0
RUN case "$NONFREE" in ON|OFF) ;; *) echo "error: NONFREE must be ON or OFF" >&2; exit 1;; esac

# The CMake build tree is a BuildKit cache: a failed or modified build resumes
# instead of starting over. Same options as scripts/macos/build_opencv.sh, except for
# the windowing toolkits (not needed, and they would add runtime dependencies).
# WITH_LAPACK=OFF: the Octave image ships an OpenBLAS with 64-bit integers
# (Octave is built with --enable-64) under the usual symbol names. OpenCV would
# link it but call it with 32-bit integers: cv::SVD (calibrateCamera) then fails
# with "DGESDD: parameter number 8 is invalid" and aborts. OpenCV's own
# implementation is used instead.
# BUILD_opencv_apps=ON: the programs of OpenCV's apps/ folder (opencv_version, ...)
# are built, installed in /opt/opencv/bin and shipped in the package. There is
# no GUI backend (WITH_GTK/WITH_QT are OFF): the apps with a window cannot show it.
# WITH_IPP=OFF: no download of the prebuilt Intel IPP at build time, and nothing
# proprietary in a package that may be redistributed (as for the Windows build).
RUN --mount=type=cache,target=/work/opencv-build \
    set -eu; \
    jobs="$JOBS"; [ "$jobs" -gt 0 ] || jobs="$(nproc)"; \
    cmake -G Ninja -S /src/opencv -B /work/opencv-build \
        -D CMAKE_BUILD_TYPE=Release \
        -D CMAKE_INSTALL_PREFIX=/opt/opencv \
        -D CMAKE_CXX_STANDARD=17 \
        -D OPENCV_EXTRA_MODULES_PATH=/src/contrib/modules \
        -D BUILD_TESTS=OFF \
        -D BUILD_PERF_TESTS=OFF \
        -D BUILD_EXAMPLES=OFF \
        -D BUILD_DOCS=OFF \
        -D BUILD_opencv_apps=ON \
        -D BUILD_opencv_world=ON \
        -D OPENCV_GENERATE_PKGCONFIG=ON \
        -D OPENCV_ENABLE_NONFREE="$NONFREE" \
        -D BUILD_JAVA=OFF \
        -D BUILD_opencv_python2=OFF \
        -D BUILD_opencv_python3=OFF \
        -D WITH_CUDA=OFF \
        -D WITH_FFMPEG=ON \
        -D WITH_OPENCL=OFF \
        -D WITH_GTK=OFF \
        -D WITH_QT=OFF \
        -D WITH_LAPACK=OFF \
        -D WITH_IPP=OFF \
    && cmake --build /work/opencv-build --parallel "$jobs" \
    && cmake --install /work/opencv-build \
    && test -f /opt/opencv/lib/pkgconfig/opencv5.pc

# ---------------------------------------------------------------------------
FROM base AS mex
ARG JOBS=0
COPY --from=opencv /opt/opencv /opt/opencv
ENV PKG_CONFIG_PATH=/opt/opencv/lib/pkgconfig \
    LD_LIBRARY_PATH=/opt/opencv/lib
WORKDIR /src
# Only what the Makefile needs, so that a change in the tests does not rebuild
# the MEX files.
COPY Makefile ./
COPY --exclude=**/*.m --exclude=*/test --exclude=*/samples src/ src/
RUN find Makefile src -type f \( -name Makefile -o -name '*.cpp' -o -name '*.hpp' -o -name '*.h' \) -exec sed -i 's/\r$//' {} +
# The Octave image installs to /usr, which is the default of the Makefile.
RUN set -eu; \
    jobs="$JOBS"; [ "$jobs" -gt 0 ] || jobs="$(nproc)"; \
    pkg-config --exists --atleast-version=5.1.0 opencv5; \
    make -j"$jobs" WITH_OCTAVE=1 WITH_CONTRIB=1 CXXFLAGS=-std=c++17 all contrib

# ---------------------------------------------------------------------------
# The whole repository, on top of the built MEX files, with the .m files copied
# next to them: /src/dist/octave-linux-x86_64 is then the complete build output.
FROM mex AS repo
COPY . /src/
# Line endings of the source files (a Windows checkout has CRLF). Only files of
# known text types: test data such as memorial.hdr is binary and contains CR LF
# bytes that must stay (grep -I does not detect it as binary).
RUN find . -type f \( -name Makefile -o -name '*.m' -o -name '*.cpp' -o -name '*.hpp' -o -name '*.h' -o -name '*.sh' \) \
        -not -path './.git/*' -exec sed -i 's/\r$//' {} +
RUN make WITH_OCTAVE=1 WITH_CONTRIB=1 mfiles

# ---------------------------------------------------------------------------
FROM repo AS tests
RUN mkdir -p /out
# Judge the run by its Totals, not by the exit code. TestBuild* run `make`
# in the repository and would rebuild dist/. The log is the artefact:
# the step does not fail on test failures.
RUN status=0; \
    octave-cli --no-gui --no-init-file --no-history --quiet --eval "\
        root = pwd; \
        dist = [root '/dist/octave-linux-x86_64']; \
        addpath(root, [root '/src/opencv/test'], dist, [dist '/+cv/private']); \
        crash_dumps_octave_core(false); more('off'); \
        [~, ok] = UnitTest('ContribModules', true, 'MatchPattern', '^(?!TestBuild).', 'LogFile', '', 'XUnitFile', '', 'Verbosity', 2); \
        exit(~ok);" > /out/tests.log 2>&1 || status=$?; \
    echo "octave exit code: $status" >> /out/tests.log; \
    { grep -A2 -E '^Totals:' /out/tests.log || echo 'Totals not found: the run did not finish'; } > /out/RESULT.txt

# ---------------------------------------------------------------------------
FROM repo AS staging
ARG OPENCV_REV
ARG CONTRIB_REV
ARG NONFREE=OFF
RUN set -eu; \
    mkdir -p /out; \
    cp -a /src/dist/octave-linux-x86_64 /out/; \
    { echo "OpenCV:   $(pkg-config --modversion opencv5) (rev $OPENCV_REV)"; \
      echo "contrib:  rev $CONTRIB_REV"; \
      echo "non-free: $NONFREE"; \
      echo "Octave:   $(octave-config -v)"; \
      echo "compiler: $(g++ --version | head -1)"; \
      echo "libc:     $(ldd --version | head -1)"; \
      echo "OS:       $(. /etc/os-release && echo "$PRETTY_NAME")"; } > /out/octave-linux-x86_64/BUILD_INFO.txt

# What a native build puts in dist/: the cv package and the OpenCV install.
FROM scratch AS artifacts
COPY --from=staging /out/ /
COPY --from=opencv /opt/opencv/ /opencv-linux-x86_64/

FROM scratch AS test-results
COPY --from=tests /out/ /

# ---------------------------------------------------------------------------
# The Octave package (pkg install), tested in a scratch prefix without
# LD_LIBRARY_PATH. patchelf sets the RUNPATH of the MEX files and the libraries.
FROM repo AS package
ARG NONFREE=OFF
COPY --from=sources /src/opencv/LICENSE /opt/opencv-LICENSE
RUN apt-get update \
 && apt-get install --no-install-recommends --yes patchelf \
 && rm -rf /var/lib/apt/lists/*
RUN OPENCV_PREFIX=/opt/opencv OPENCV_NONFREE="$NONFREE" OPENCV_LICENSE=/opt/opencv-LICENSE OUT_DIR=/out \
    bash packaging/octave/make_package_linux.sh

FROM scratch AS package-out
COPY --from=package /out/ /
