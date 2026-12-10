#!/usr/bin/env bash
#
# build/macos/build_opencv.sh  Build OpenCV 5.1.0 + opencv_contrib for mexopencv on macOS.
#
# Usage:  build/macos/build_opencv.sh [extra cmake args...]
#
# Layout (relative to build/, the parent of this script's directory):
#   opencv/        OpenCV source tree        (git submodule, tag 5.1.0)
#   contrib/       opencv_contrib source     (git submodule, tag 5.1.0)
#   opencv-build/  CMake build tree          (generated)
#   dist/          OpenCV install prefix     (generated)
#
# Extra arguments are forwarded to the initial `cmake` configure step.

set -euo pipefail

BUILD="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OPENCV_SRC="$BUILD/opencv"
CONTRIB_SRC="$BUILD/contrib"
BUILD_DIR="$BUILD/opencv-build"
DIST_DIR="$BUILD/dist"

JOBS="$(sysctl -n hw.ncpu 2>/dev/null || echo 4)"

if [ ! -d "$OPENCV_SRC/modules" ]; then
    echo "error: OpenCV source not found at $OPENCV_SRC" >&2
    echo "       run 'git submodule update --init --depth 1 build/opencv build/contrib'" >&2
    exit 1
fi
if [ ! -d "$CONTRIB_SRC/modules" ]; then
    echo "error: opencv_contrib source not found at $CONTRIB_SRC" >&2
    exit 1
fi

# local fixes for the pinned opencv_contrib (see build/patches/opencv_contrib
# and KNOWN_ISSUES.md); stops if the upstream code no longer matches a patch
"$BUILD/apply_patches.sh" "$CONTRIB_SRC"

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

echo
echo "OpenCV installed to: $DIST_DIR"
echo "pkg-config file(s):"
ls -1 "$DIST_DIR"/lib/pkgconfig/*.pc 2>/dev/null || echo "  (none found)"
