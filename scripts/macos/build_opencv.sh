#!/usr/bin/env bash
#
# scripts/macos/build_opencv.sh  Build OpenCV 5.1.0 + opencv_contrib for mexopencv on macOS.
#
# Usage:  scripts/macos/build_opencv.sh [extra cmake args...]
#
# Layout (relative to the repository root):
#   third_party/opencv          OpenCV source tree     (git submodule, tag 5.1.0)
#   third_party/opencv_contrib  opencv_contrib source  (git submodule, tag 5.1.0)
#   build/opencv-macos-<cpu>/   CMake build tree       (intermediate files: delete it when done)
#   dist/opencv-macos-<cpu>/    OpenCV install prefix  (the MEX files load its libraries)
#
# Extra arguments are forwarded to the initial `cmake` configure step.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CPU="$(uname -m)"
OPENCV_SRC="$ROOT/third_party/opencv"
CONTRIB_SRC="$ROOT/third_party/opencv_contrib"
BUILD_DIR="$ROOT/build/opencv-macos-$CPU"
DIST_DIR="$ROOT/dist/opencv-macos-$CPU"

JOBS="$(sysctl -n hw.ncpu 2>/dev/null || echo 4)"

if [ ! -d "$OPENCV_SRC/modules" ]; then
    echo "error: OpenCV source not found at $OPENCV_SRC" >&2
    echo "       run 'git submodule update --init --depth 1 third_party/opencv third_party/opencv_contrib'" >&2
    exit 1
fi
if [ ! -d "$CONTRIB_SRC/modules" ]; then
    echo "error: opencv_contrib source not found at $CONTRIB_SRC" >&2
    exit 1
fi

# local fixes for the pinned opencv_contrib (see patches/opencv_contrib
# and KNOWN_ISSUES.md); stops if the upstream code no longer matches a patch
"$ROOT/scripts/apply_patches.sh" "$CONTRIB_SRC"

# fresh configure/build/install trees
rm -rf "$BUILD_DIR" "$DIST_DIR"
mkdir -p "$BUILD_DIR" "$DIST_DIR"

# BUILD_opencv_world=ON produces a single libopencv_world library (see ADR 0005).
# The contrib modules are required because ml, CascadeClassifier and HOGDescriptor
# now live in opencv_contrib (see ADR 0005).
# WITH_OPENCL=OFF avoids the OpenCV 5 Stitcher/UMat crash seen on macOS, where
# OpenCL is deprecated and half-configured.
cmake -S "$OPENCV_SRC" -B "$BUILD_DIR" \
    -D CMAKE_BUILD_TYPE=Release \
    -D CMAKE_INSTALL_PREFIX="$DIST_DIR" \
    -D CMAKE_CXX_STANDARD=17 \
    -D OPENCV_EXTRA_MODULES_PATH="$CONTRIB_SRC/modules" \
    -D BUILD_TESTS=OFF \
    -D BUILD_PERF_TESTS=OFF \
    -D BUILD_EXAMPLES=OFF \
    -D BUILD_opencv_apps=ON \
    -D BUILD_opencv_world=ON \
    -D OPENCV_GENERATE_PKGCONFIG=ON \
    -D OPENCV_ENABLE_NONFREE=ON \
    -D BUILD_JAVA=OFF \
    -D BUILD_opencv_python2=OFF \
    -D BUILD_opencv_python3=OFF \
    -D WITH_CUDA=OFF \
    -D WITH_FFMPEG=ON \
    -D WITH_OPENCL=OFF \
    "$@"

cmake --build "$BUILD_DIR" --parallel "$JOBS"
cmake --install "$BUILD_DIR"
# The packaging scripts read this: build/ can be deleted once the build is done
echo ON > "$DIST_DIR/OPENCV_NONFREE"

echo
echo "OpenCV installed to: $DIST_DIR"
echo "pkg-config file(s):"
ls -1 "$DIST_DIR"/lib/pkgconfig/*.pc 2>/dev/null || echo "  (none found)"
