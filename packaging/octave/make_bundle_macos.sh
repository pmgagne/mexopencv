#!/usr/bin/env bash
#
# make_bundle_macos.sh  Package the built Octave MEX files as a relocatable tarball.
#
# This is the Octave counterpart of the MATLAB toolbox projects in
# packaging/matlab. It does not build anything: build mexopencv first
# (see README.md), then run this script. It stages
#
#     +cv/, +mexopencv/                        the .m files and the .mex files
#                                              (core and contrib; +cv comes
#                                              from dist/octave-macos-<cpu>)
#     lib/                                     the OpenCV libraries
#     bin/                                     the OpenCV applications
#                                              (opencv_version, ...)
#     mexopencv_setup.m, Contents.m, LICENSE, README.md, BUILD_INFO.txt
#
# in a scratch directory, adds an rpath to each staged MEX file and application
# so that it finds lib/ without DYLD_LIBRARY_PATH, re-signs the modified binaries, and
# writes <out>/mexopencv-<opencv>-octave-<octave>-macos-<arch>.tar.gz.
# The files in the repository are never modified.
#
# The bundle is only usable on a machine like the one it was built on: the MEX
# files and the OpenCV library link to Homebrew libraries by absolute path
# (Octave itself, FFmpeg, HDF5, Tesseract, ...). See BUILD_INFO.txt inside.
#
# Environment:
#   PKG_CONFIG_OPENCV  pkg-config package name (default: opencv5)
#   OUT_DIR            output directory (default: packaging/octave/dist)
#   DIST_DIR           the mexopencv build output, with its +cv folder
#                      (default: dist/octave-macos-<cpu>)
#
# Usage: packaging/octave/make_bundle_macos.sh

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
DIST="$ROOT/dist/opencv-macos-$(uname -m)"      # OpenCV's install prefix
PKG="${PKG_CONFIG_OPENCV:-opencv5}"
OUT_DIR="${OUT_DIR:-$HERE/dist}"

die() { echo "error: $*" >&2; exit 1; }

[ "$(uname -s)" = "Darwin" ] || die "only macOS is supported (rpath and signing steps)"
for tool in install_name_tool codesign otool rsync tar pkg-config octave-config; do
    command -v "$tool" >/dev/null || die "required tool not found: $tool"
done

export PKG_CONFIG_PATH="$DIST/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
CV_VERSION="$(pkg-config --modversion "$PKG")" || die "pkg-config package '$PKG' not found"
OCT_VERSION="$(octave-config -v)"
ARCH="$(uname -m)"
NAME="mexopencv-$CV_VERSION-octave-$OCT_VERSION-macos-$ARCH"
# the tag is the one of the Makefile and mexopencv.distdir()
DIST_DIR="${DIST_DIR:-$ROOT/dist/octave-macos-$ARCH}"

# the build must exist: Octave MEX files for the core and the contrib modules
# (the core and the contrib files are in the same folder: count each from its sources)
[ -d "$DIST_DIR/+cv" ] || die "$DIST_DIR/+cv not found. Build mexopencv first (see README.md)"
count_built() {  # <folder with the .cpp sources>
    local n=0 cpp
    for cpp in "$1"/*.cpp; do
        [ ! -f "$DIST_DIR/+cv/$(basename "$cpp" .cpp).mex" ] || n=$((n + 1))
    done
    echo "$n"
}
n_core=$(count_built "$ROOT/src/opencv/+cv")
n_contrib=$(count_built "$ROOT/src/opencv-contrib/+cv")
[ "$n_core" -gt 0 ] || die "no MEX files in $DIST_DIR/+cv. Build mexopencv first (see README.md)"
[ "$n_contrib" -gt 0 ] || die "no opencv_contrib MEX files in $DIST_DIR/+cv. Build with WITH_CONTRIB=1"
for lib in libopencv_world.501.dylib libopencv_img_hash.501.dylib; do
    [ -f "$DIST/lib/$lib" ] || die "$DIST/lib/$lib not found (build OpenCV first)"
done

STAGE_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/mexopencv-bundle.XXXXXX")"
trap 'rm -rf "$STAGE_ROOT"' EXIT
STAGE="$STAGE_ROOT/$NAME"
mkdir -p "$STAGE/lib" "$STAGE/bin" "$OUT_DIR"

echo "Staging $NAME ($n_core core + $n_contrib contrib MEX files)"

# runtime files only: .m and .mex, without sources, tests or *.m_ leftovers
copy_pkg() {  # <source dir> <destination dir>
    rsync -a --exclude='+test/' --include='*/' --include='*.m' --include='*.mex' \
        --exclude='*' "$1/" "$2/"
}
copy_pkg "$DIST_DIR/+cv"              "$STAGE/+cv"
copy_pkg "$ROOT/+mexopencv"           "$STAGE/+mexopencv"
cp "$ROOT/Contents.m" "$ROOT/LICENSE" "$ROOT/README.md" "$HERE/mexopencv_setup.m" "$STAGE/"

# OpenCV libraries, as real files under their install names
for lib in libopencv_world.501.dylib libopencv_img_hash.501.dylib; do
    cp -L "$DIST/lib/$lib" "$STAGE/lib/$lib"
done

# The programs of OpenCV's apps/ folder (BUILD_opencv_apps=ON). Which ones are
# built depends on the OpenCV modules: ship all, and require opencv_version.
n_apps=0
for app in "$DIST"/bin/opencv_*; do
    [ -f "$app" ] && [ -x "$app" ] || continue
    cp "$app" "$STAGE/bin/"
    n_apps=$((n_apps + 1))
done
[ -x "$STAGE/bin/opencv_version" ] || die "$DIST/bin/opencv_version not found (build OpenCV with BUILD_opencv_apps=ON)"

# the libraries: drop the rpath of the build tree, look next to themselves
for lib in "$STAGE"/lib/*.dylib; do
    while read -r rp; do
        case "$rp" in "$ROOT"/*) install_name_tool -delete_rpath "$rp" "$lib" ;; esac
    done < <(otool -l "$lib" | awk '/LC_RPATH/{f=1} f&&/path /{print $2; f=0}')
    install_name_tool -add_rpath @loader_path "$lib"
done

# the applications: drop the rpath of the build tree, look in ../lib
for app in "$STAGE"/bin/*; do
    while read -r rp; do
        case "$rp" in "$ROOT"/*) install_name_tool -delete_rpath "$rp" "$app" ;; esac
    done < <(otool -l "$app" | awk '/LC_RPATH/{f=1} f&&/path /{print $2; f=0}')
    install_name_tool -add_rpath @loader_path/../lib "$app"
done

# the MEX files: rpath to lib/, relative to each file's own depth
while IFS= read -r mex; do
    rel="${mex#"$STAGE"/}"
    depth=$(awk -F/ '{print NF-1}' <<<"$rel")
    up=""; for ((i = 0; i < depth; i++)); do up="$up../"; done
    install_name_tool -add_rpath "@loader_path/${up}lib" "$mex"
done < <(find "$STAGE" -name '*.mex')

# any rpath add invalidates the signature; arm64 refuses unsigned code
find "$STAGE" \( -name '*.mex' -o -name '*.dylib' -o -path "$STAGE/bin/*" \) -print0 \
    | xargs -0 -n 50 -P 4 codesign --force --sign - >/dev/null 2>&1

# fail now if a binary still loads something from the build tree
leaks=$(find "$STAGE" \( -name '*.mex' -o -name '*.dylib' -o -path "$STAGE/bin/*" \) -print0 \
    | xargs -0 otool -l 2>/dev/null | grep -F "$ROOT" || true)
[ -z "$leaks" ] || die "the staged binaries still reference the build tree:
$leaks"

{
    echo "mexopencv Octave bundle"
    echo "built:     $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "git:       $(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
    echo "OpenCV:    $CV_VERSION"
    echo "Octave:    $OCT_VERSION"
    echo "platform:  macOS $ARCH"
    echo "MEX files: $n_core core, $n_contrib contrib"
    echo "OpenCV applications: $n_apps (bin/)"
    echo
    echo "Libraries outside the bundle that the MEX files and OpenCV load by"
    echo "absolute path. They must exist on the target machine:"
    otool -L "$STAGE/lib/libopencv_world.501.dylib" "$STAGE/+cv/add.mex" \
        | awk '/^\t/{print $1}' | grep -vE '^(@rpath|/usr/lib|/System)' | sort -u | sed 's/^/  /'
} > "$STAGE/BUILD_INFO.txt"

tar -C "$STAGE_ROOT" -czf "$OUT_DIR/$NAME.tar.gz" "$NAME"
echo "Wrote $OUT_DIR/$NAME.tar.gz ($(du -h "$OUT_DIR/$NAME.tar.gz" | cut -f1))"
