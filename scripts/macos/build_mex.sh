#!/usr/bin/env bash
#
# scripts/macos/build_mex.sh  Build mexopencv against the local OpenCV 5 install.
#
# This script never rebuilds OpenCV. It requires an existing install under
# dist/opencv-macos-<cpu> (see scripts/macos/build_opencv.sh) and uses the project Makefile with
# the same configuration as the supported build commands.
#
# Toolchain selection:
#   - If MATLABDIR points at a MATLAB installation containing bin/mex, build
#     for MATLAB.
#   - Otherwise build for Octave using mkoctfile (override with MKOCTFILE).
#
# Environment:
#   PKG_CONFIG_OPENCV  pkg-config package name (default: opencv5)
#   MATLABDIR          MATLAB root directory (optional)
#   MKOCTFILE          Octave MEX compiler (optional)
#
# Usage: scripts/macos/build_mex.sh

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
DIST="$ROOT/dist/opencv-macos-$(uname -m)"   # OpenCV install
PKG="${PKG_CONFIG_OPENCV:-opencv5}"

if [ ! -d "$DIST" ]; then
    echo "error: OpenCV install not found at $DIST" >&2
    echo "       run scripts/macos/build_opencv.sh first (it rebuilds OpenCV)" >&2
    exit 1
fi

export PKG_CONFIG_PATH="$DIST/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"

if ! pkg-config --exists --atleast-version=5.1.0 "$PKG"; then
    echo "error: pkg-config package '$PKG' (>= 5.1.0) was not found" >&2
    echo "       PKG_CONFIG_PATH=$PKG_CONFIG_PATH" >&2
    exit 1
fi

MAKE_ARGS=("PKG_CONFIG_OPENCV=$PKG" "WITH_CONTRIB=1")

if [ -n "${MATLABDIR:-}" ] && [ -x "$MATLABDIR/bin/mex" ]; then
    MAKE_ARGS+=("MATLABDIR=$MATLABDIR" "MEXEXT=$("$MATLABDIR/bin/mexext")")
else
    MKOCTFILE="${MKOCTFILE:-$(command -v mkoctfile || true)}"
    if [ -z "$MKOCTFILE" ]; then
        echo "error: neither MATLABDIR/bin/mex nor mkoctfile was found" >&2
        exit 1
    fi
    MAKE_ARGS+=("MATLABDIR=${MATLABDIR:-/opt/homebrew}" \
        "MEXEXT=mex" "WITH_OCTAVE=1" "MEX=$MKOCTFILE --mex")
fi

echo "Building mexopencv with $PKG"
echo "  root: $ROOT"
echo "  config: ${MAKE_ARGS[*]}"

make -C "$ROOT" "${MAKE_ARGS[@]}" all contrib