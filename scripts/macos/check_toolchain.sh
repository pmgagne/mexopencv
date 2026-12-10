#!/usr/bin/env bash
#
# check_toolchain.sh  Verify the Octave MEX toolchain builds against OpenCV 5.
#
# Compiles a trivial MEX file that calls cv::getVersionString(), runs it in
# Octave, and checks that the reported version starts with "5.".
#
# Usage:  scripts/macos/check_toolchain.sh [pkg-config-name]
#
# Assumes OpenCV is already installed under dist/opencv-macos-<cpu>/ (see
# scripts/macos/build_opencv.sh).

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DIST="$HERE/../../dist/opencv-macos-$(uname -m)"
PKG="${1:-opencv5}"

if [ ! -d "$DIST" ]; then
    echo "error: OpenCV install not found at $DIST" >&2
    echo "       run scripts/macos/build_opencv.sh first" >&2
    exit 1
fi

export PKG_CONFIG_PATH="$DIST/lib/pkgconfig"
export DYLD_LIBRARY_PATH="$DIST/lib:${DYLD_LIBRARY_PATH:-}"

PKG_CFLAGS="$(pkg-config --cflags "$PKG")"
PKG_LIBS="$(pkg-config --libs "$PKG")"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

cat > "$TMP/cvversion.cpp" <<'EOF'
#include "mex.h"
#include "opencv2/core.hpp"

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    (void)nlhs; (void)nrhs; (void)prhs;
    plhs[0] = mxCreateString(cv::getVersionString().c_str());
}
EOF

echo "pkg-config --cflags $PKG: $PKG_CFLAGS"
echo "pkg-config --libs   $PKG: $PKG_LIBS"

# shellcheck disable=SC2086
mkoctfile --mex $PKG_CFLAGS "$TMP/cvversion.cpp" -o "$TMP/cvversion.mex" $PKG_LIBS

VERSION="$(octave-cli --no-gui --quiet --eval "addpath('$TMP'); disp(cvversion());")"
VERSION="$(echo "$VERSION" | tr -d '[:space:]')"

echo "OpenCV version reported by MEX: $VERSION"

case "$VERSION" in
    5.*) echo "OK: toolchain builds and links against OpenCV 5" ;;
    *)   echo "FAIL: expected version starting with 5." >&2; exit 1 ;;
esac
