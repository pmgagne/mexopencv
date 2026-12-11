#!/usr/bin/env bash
#
# make_package_macos.sh  Build the mexopencv Octave package (pkg install) for macOS.
#
# Makes a real Octave package, installable with "pkg install", from the MEX
# files built from this repository (dist/octave-macos-<cpu>/, made by the
# Makefile). It builds nothing: build OpenCV and mexopencv first (see README.md,
# "Build on macOS with Octave"). It is the macOS counterpart of
# make_package_linux.sh and make_package_win64.ps1.
#
# Layout, following the Octave manual ("Creating Packages"):
#
#     mexopencv/
#       DESCRIPTION, COPYING, INDEX, NEWS, PKG_ADD, PKG_DEL
#       doc/                      licenses of mexopencv and of what it ships
#       inst/                     .m files: +cv/ (the classes), +mexopencv/,
#                                 Contents.m
#       inst/<arch>/              what "pkg install" moves to the
#                                 architecture dependent directory
#         +cv/                    the MEX files (core and contrib), each with
#                                 its .m help stub: a MEX file has no help text
#                                 of its own, Octave reads it from the .m file
#                                 next to it
#         +cv/private/            the MEX back ends of the classes
#         lib/                    the OpenCV libraries (.dylib), under their
#                                 install names. Every MEX file and library gets
#                                 an rpath (@loader_path/...) to find them
#                                 there, so the package needs no
#                                 DYLD_LIBRARY_PATH and not the build tree.
#         bin/                    the OpenCV applications (opencv_version, ...),
#                                 with an rpath to ../lib. "pkg load" adds an
#                                 architecture dependent bin/ to EXEC_PATH, so
#                                 system() finds them.
#
# <arch> is the architecture of the Octave that runs this script, for example
# aarch64-apple-darwin24.6.0-api-v61. The package has no src/ directory, so
# "pkg install" does not compile anything.
#
# What the package does NOT ship: the libraries that OpenCV and the MEX files
# load by absolute path (Octave itself, FFmpeg, HDF5, Tesseract, ... from
# Homebrew). DESCRIPTION lists them: the package works only on a machine like
# the one that built it, with the same Octave version.
#
# The result is <OUT_DIR>/mexopencv-<version>-octave-<octave>-macos-<cpu>.tar.gz.
# The files in the repository are never modified. The modified binaries are
# re-signed (ad hoc): an rpath change invalidates the signature, and arm64
# refuses unsigned code.
#
# Unless --skip-test is given, the script then installs the tarball into a
# scratch prefix with "pkg install", loads it in a fresh Octave without
# DYLD_LIBRARY_PATH, runs a few functions, unloads and uninstalls it. Your own
# Octave packages and settings are not touched.
#
# Tools: octave-cli, octave-config, install_name_tool, otool, codesign, tar.
#
# Environment:
#   OPENCV_PREFIX     OpenCV install prefix (default: dist/opencv-macos-<cpu>)
#   DIST_DIR          the mexopencv build output, with its +cv folder (default:
#                     dist/octave-macos-<cpu>)
#   OPENCV_NONFREE    ON or OFF: how OpenCV was built (default: the file
#                     OPENCV_NONFREE of the install prefix, else
#                     build/opencv-macos-<cpu>/CMakeCache.txt)
#   OPENCV_LICENSE    OpenCV's LICENSE file (default: third_party/opencv/LICENSE; the
#                     install does not contain it)
#   OUT_DIR           output directory (default: packaging/octave/dist)
#
# Usage: packaging/octave/make_package_macos.sh [--skip-test]

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
# the tag is the one of the Makefile and mexopencv.distdir()
DIST_CPU="$(uname -m)"
case "$DIST_CPU" in aarch64) DIST_CPU=arm64 ;; amd64) DIST_CPU=x86_64 ;; esac
DIST_DIR="${DIST_DIR:-$ROOT/dist/octave-macos-$DIST_CPU}"
PREFIX="${OPENCV_PREFIX:-$ROOT/dist/opencv-macos-$DIST_CPU}"
OUT_DIR="${OUT_DIR:-$HERE/dist}"
RUN_TEST=true

die() { echo "error: $*" >&2; exit 1; }

for arg in "$@"; do
    case "$arg" in
        --skip-test) RUN_TEST=false ;;
        -h|--help)   sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
        *)           die "unknown option: $arg" ;;
    esac
done

[ "$(uname -s)" = "Darwin" ] || die "this script is for macOS (rpath and signing steps)"
for tool in octave-cli octave-config install_name_tool otool codesign tar; do
    command -v "$tool" >/dev/null || die "required tool not found: $tool"
done

OCT_VERSION="$(octave-config -v)"
HOST_TYPE="$(octave-config -p CANONICAL_HOST_TYPE)"
CPU="$DIST_CPU"
# The directory that pkg uses for architecture dependent files: it is built
# from the host type and the API version of this Octave.
ARCH_DIR="$(octave-cli --no-gui --no-init-file --no-history --quiet --eval \
    "printf('%s', [__octave_config_info__('canonical_host_type') '-' __octave_config_info__('api_version')])")"
[ -n "$ARCH_DIR" ] || die "could not get the architecture directory name from Octave"

# --- OpenCV install -----------------------------------------------------------
PC="$PREFIX/lib/pkgconfig/opencv5.pc"
[ -f "$PC" ] || die "$PC not found (build OpenCV first, or set OPENCV_PREFIX)"
CV_VERSION="$(sed -n 's/^Version:[[:space:]]*\([^[:space:]]*\).*/\1/p' "$PC" | head -1)"
NONFREE="${OPENCV_NONFREE:-}"
if [ -z "$NONFREE" ]; then
    cache="$ROOT/build/opencv-macos-$DIST_CPU/CMakeCache.txt"
    if [ -f "$PREFIX/OPENCV_NONFREE" ]; then
        NONFREE="$(head -n 1 "$PREFIX/OPENCV_NONFREE" | tr -d '[:space:]')"
    elif [ -f "$cache" ]; then
        NONFREE="$(sed -n 's/^OPENCV_ENABLE_NONFREE:BOOL=\(.*\)$/\1/p' "$cache")"
    else
        die "cannot tell how OpenCV was built: set OPENCV_NONFREE=ON or OFF"
    fi
fi
case "$NONFREE" in ON|OFF) ;; *) die "OPENCV_NONFREE must be ON or OFF (got '$NONFREE')" ;; esac
echo "OpenCV non-free algorithms: $NONFREE$([ "$NONFREE" = ON ] && echo ' (do not redistribute this package)')"

# --- the build must exist -------------------------------------------------------
# The core and the contrib files are in the same folder: count the MEX files of
# each, from their sources.
[ -d "$DIST_DIR/+cv" ] || die "$DIST_DIR/+cv not found. Build mexopencv first (see README.md)"
count_built() {   # count_built <folder with the .cpp sources>
    local n=0 cpp
    for cpp in "$1"/*.cpp; do
        [ ! -f "$DIST_DIR/+cv/$(basename "$cpp" .cpp).mex" ] || n=$((n + 1))
    done
    echo "$n"
}
N_CORE="$(count_built "$ROOT/src/opencv/+cv")"
N_CONTRIB="$(count_built "$ROOT/src/opencv-contrib/+cv")"
[ "$N_CORE" -gt 0 ]    || die "no MEX files in $DIST_DIR/+cv. Build mexopencv first (see README.md)"
[ "$N_CONTRIB" -gt 0 ] || die "no opencv_contrib MEX files in $DIST_DIR/+cv. Build with WITH_CONTRIB=1"

# --- package version: the one of the build (Contents.m of the output folder) ---
# The build writes DIST_DIR/Contents.m (make, or mexopencv.make): the functions
# that the build has, and the OpenCV version. INDEX is made from it.
CONTENTS="$DIST_DIR/Contents.m"
[ -f "$CONTENTS" ] || die "$CONTENTS not found: build mexopencv first (the build writes it)"
VERSION="$(tr -d '\r' < "$CONTENTS" | sed -n 's/^%[[:space:]]*Version[[:space:]]\{1,\}\([^[:space:]]\{1,\}\).*/\1/p' | head -1)"
[ -n "$VERSION" ] || die 'no "Version" line in Contents.m'
[ "$VERSION" = "$CV_VERSION" ] || die "Contents.m says version $VERSION but the installed OpenCV is $CV_VERSION"

NAME="mexopencv-$VERSION-octave-$OCT_VERSION-macos-$CPU"
STAGE_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/mexopencv-pkg.XXXXXX")"
STAGE="$STAGE_ROOT/mexopencv"
TEST_ROOT=""
trap 'rm -rf "$STAGE_ROOT" ${TEST_ROOT:+"$TEST_ROOT"}' EXIT

INST="$STAGE/inst"
ARCH_INST="$INST/$ARCH_DIR"
mkdir -p "$INST/+cv" "$INST/+mexopencv" "$ARCH_INST/+cv/private" "$ARCH_INST/lib" "$ARCH_INST/bin" "$STAGE/doc" "$OUT_DIR"
echo "Staging $NAME ($N_CORE core + $N_CONTRIB contrib MEX files)"

# .m files: the help stub of a MEX file goes next to the MEX file, in
# inst/<arch>/+cv (otherwise "help cv.add" finds nothing); the others (the
# classdef files) go to inst/+cv. inst/+mexopencv: make.m builds from the
# sources, so it is of no use in an installed package.
for f in "$DIST_DIR/+cv"/*.m; do
    base="$(basename "$f" .m)"
    if [ -f "$DIST_DIR/+cv/$base.mex" ]; then dest="$ARCH_INST/+cv"; else dest="$INST/+cv"; fi
    cp "$f" "$dest/"
done
for f in "$ROOT/+mexopencv"/*.m; do
    [ "$(basename "$f")" = make.m ] || cp "$f" "$INST/+mexopencv/"
done
cp "$CONTENTS" "$INST/"

# .mex files: inst/<arch>/+cv (and +cv/private), without the test helpers
while IFS= read -r -d '' f; do
    rel="${f#"$DIST_DIR/+cv"/}"
    mkdir -p "$(dirname "$ARCH_INST/+cv/$rel")"
    cp "$f" "$ARCH_INST/+cv/$rel"
done < <(find "$DIST_DIR/+cv" -name '*.mex' -not -path '*/+test/*' -print0)
N_MEX="$(find "$ARCH_INST/+cv" -name '*.mex' | wc -l | tr -d ' ')"
N_M="$(find "$INST" "$ARCH_INST" -name '*.m' | wc -l | tr -d ' ')"

# --- OpenCV libraries, found through an rpath -----------------------------------
# One copy of each library, as a real file under its install name (the name
# that the MEX files ask for), without the symbolic links. The install names are
# @rpath/<file name>.
n_libs=0
for lib in "$PREFIX"/lib/libopencv_*.dylib; do
    [ -e "$lib" ] || continue
    iname="$(otool -D "$lib" | tail -n 1)"
    [ -n "$iname" ] || die "$lib has no install name"
    base="${iname##*/}"
    [ ! -f "$ARCH_INST/lib/$base" ] || continue
    cp -L "$lib" "$ARCH_INST/lib/$base"
    n_libs=$((n_libs + 1))
done
[ "$n_libs" -gt 0 ] || die "no libopencv_*.dylib in $PREFIX/lib (build OpenCV first)"
ls "$ARCH_INST"/lib/libopencv_world.*.dylib >/dev/null 2>&1 || die "libopencv_world.dylib is missing in $PREFIX/lib"

# --- OpenCV applications --------------------------------------------------------
# The programs of OpenCV's apps/ folder (BUILD_opencv_apps=ON). Which ones are
# built depends on the OpenCV modules: ship all, and require opencv_version.
n_apps=0
for app in "$PREFIX"/bin/opencv_*; do
    [ -f "$app" ] && [ -x "$app" ] || continue
    cp "$app" "$ARCH_INST/bin/"
    n_apps=$((n_apps + 1))
done
[ -x "$ARCH_INST/bin/opencv_version" ] || die "$PREFIX/bin/opencv_version is missing (build OpenCV with BUILD_opencv_apps=ON)"

# --- rpaths ---------------------------------------------------------------------
# Drop the rpaths that point into the build tree, add the ones of the package.
# A library looks next to itself, an application in ../lib, a MEX file in the
# lib folder, relative to its own depth.
fix_rpaths() {   # fix_rpaths <binary> <rpath to add>
    local file="$1" rp
    while read -r rp; do
        case "$rp" in "$ROOT"/*|"$PREFIX"/*) install_name_tool -delete_rpath "$rp" "$file" ;; esac
    done < <(otool -l "$file" | awk '/LC_RPATH/{f=1} f&&/path /{print $2; f=0}')
    install_name_tool -add_rpath "$2" "$file"
}
for lib in "$ARCH_INST"/lib/*.dylib; do
    fix_rpaths "$lib" "@loader_path"
done
for app in "$ARCH_INST"/bin/*; do
    fix_rpaths "$app" "@loader_path/../lib"
done
while IFS= read -r -d '' mex; do
    rel="${mex#"$ARCH_INST"/}"
    depth="$(awk -F/ '{print NF-1}' <<<"$rel")"
    up=""
    for ((i = 0; i < depth; i++)); do up="$up../"; done
    fix_rpaths "$mex" "@loader_path/${up}lib"
done < <(find "$ARCH_INST/+cv" -name '*.mex' -print0)

# any change invalidates the signature: sign again (ad hoc)
find "$ARCH_INST" \( -name '*.mex' -o -name '*.dylib' -o -path "$ARCH_INST/bin/*" \) -print0 \
    | xargs -0 -n 50 codesign --force --sign - >/dev/null 2>&1 \
    || die "codesign failed"

# fail now if a binary still loads something from the build tree
leaks="$(find "$ARCH_INST" \( -name '*.mex' -o -name '*.dylib' -o -path "$ARCH_INST/bin/*" \) -print0 \
    | xargs -0 otool -l 2>/dev/null | grep -F -e "$ROOT" -e "$PREFIX" || true)"
[ -z "$leaks" ] || die "the staged binaries still reference the build tree:
$leaks"

# --- every library the binaries need must be found somewhere --------------------
# @rpath/<name> must be in the package (or in the library folder of Octave,
# which Octave has loaded before it loads a MEX file). The libraries that are
# named by an absolute path outside the system ones (Homebrew: Octave, FFmpeg,
# HDF5, ...) are not shipped: DESCRIPTION lists them.
OCTLIBDIR="$(octave-config -p OCTLIBDIR)"
deps_file="$STAGE_ROOT/dependencies.txt"
find "$ARCH_INST" \( -name '*.mex' -o -name '*.dylib' -o -path "$ARCH_INST/bin/*" \) -print0 \
    | xargs -0 -n 1 otool -L 2>/dev/null | awk '/^\t/ {print $1}' | sort -u > "$deps_file"
missing=""
octave_libs=""
system_libs=""
while IFS= read -r dep; do
    case "$dep" in
        @rpath/*)
            name="${dep#@rpath/}"
            [ -f "$ARCH_INST/lib/$name" ] || [ -e "$OCTLIBDIR/$name" ] || missing="$missing"$'\n'"  $dep"
            ;;
        @loader_path/*|@executable_path/*|/usr/lib/*|/System/*) ;;
        "$OCTLIBDIR"/*) octave_libs="$octave_libs ${dep##*/}" ;;
        /*) system_libs="$system_libs $dep" ;;
    esac
done < "$deps_file"
[ -z "$missing" ] || die "these libraries are not in the package or in Octave:$missing"
SYSTEM_LIBS="$(printf '%s\n' $system_libs | sort -u | paste -sd, - | sed 's/,/, /g')"
OCTAVE_LIBS="$(printf '%s\n' $octave_libs | sort -u | paste -sd, - | sed 's/,/, /g')"
OS_NAME="macOS $(sw_vers -productVersion)"

# --- DESCRIPTION ----------------------------------------------------------------
# Format: "Name: value" lines. Octave joins a continuation line (it starts with
# a blank) with an extra space, so each value stays on one line.
PROBLEMS=""
if [ "$NONFREE" = ON ]; then
    PROBLEMS="This build includes patented algorithms (SURF, BM3D, TonemapDurand): do not redistribute it."
else
    PROBLEMS="cv.SURF, cv.bm3dDenoising and cv.TonemapDurand raise an error: OpenCV was built without its non-free algorithms."
fi
cat > "$STAGE/DESCRIPTION" <<EOF
Name: mexopencv
Version: $VERSION
Date: $(date +%Y-%m-%d)
Author: Kota Yamaguchi and contributors
Maintainer: Philippe Gagne
Title: OpenCV $CV_VERSION bindings
Description: MEX functions for OpenCV $CV_VERSION, in the cv package, with the opencv_contrib modules. This is a binary package for Octave $OCT_VERSION on macOS ($HOST_TYPE), built on $OS_NAME; it ships the OpenCV libraries it was built with and the OpenCV applications (opencv_version, ...).
Categories: Image processing
Depends: octave (>= $OCT_VERSION)
License: BSD-3-Clause
SystemRequirements: GNU Octave $OCT_VERSION for macOS ($HOST_TYPE), the same version that built the package, and the libraries that OpenCV links to by absolute path (Homebrew), at the same place: $SYSTEM_LIBS.${OCTAVE_LIBS:+ The MEX files also load libraries of the Octave installation: $OCTAVE_LIBS.}
Url: https://github.com/pmgagne/mexopencv
Problems: $PROBLEMS
EOF

# --- COPYING and the other licenses ---------------------------------------------
cp "$ROOT/LICENSE" "$STAGE/COPYING"
mkdir -p "$STAGE/doc/licenses"
cv_license="${OPENCV_LICENSE:-$ROOT/third_party/opencv/LICENSE}"
[ -f "$cv_license" ] || die "OpenCV's LICENSE not found at $cv_license (set OPENCV_LICENSE)"
cp "$cv_license" "$STAGE/doc/licenses/OpenCV-LICENSE.txt"
if [ -d "$PREFIX/share/licenses/opencv5" ]; then
    cp "$PREFIX"/share/licenses/opencv5/* "$STAGE/doc/licenses/"
fi
cp "$ROOT/README.md" "$STAGE/doc/README.md"
{
    echo 'Licenses of the software that this package ships.'
    echo
    echo 'mexopencv:  COPYING at the top of the package (BSD 3-clause).'
    echo 'OpenCV:     OpenCV-LICENSE.txt in this folder. The OpenCV libraries also contain the'
    echo '            third-party code whose licenses are in the other files of this folder.'
    echo 'Other libraries (FFmpeg, Tesseract, HDF5, ...): not shipped, installed by Homebrew'
    echo '            at the places that DESCRIPTION lists; their licenses apply.'
    echo
    if [ "$NONFREE" = ON ]; then
        echo 'OpenCV was built with OPENCV_ENABLE_NONFREE=ON: the package includes the'
        echo 'non-free algorithms (SURF, BM3D, TonemapDurand), which may be covered by patents.'
    else
        echo 'OpenCV was built with OPENCV_ENABLE_NONFREE=OFF: the non-free algorithms'
        echo '(SURF, BM3D, TonemapDurand) are disabled and raise an error when used.'
    fi
} > "$STAGE/doc/LICENSES.txt"

# --- INDEX, from the Contents.m of the build -----------------------------------------------------
# "% module:" starts a category, "%   cv.name  - text" is a function. A category
# with no function is dropped.
tr -d '\r' < "$CONTENTS" | awk -v title="mexopencv >> OpenCV $CV_VERSION bindings" '
    function flush(   i, line) {
        for (i = 1; i <= n; i += 8) {
            line = "  " fn[i]
            for (j = i + 1; j < i + 8 && j <= n; j++) line = line " " fn[j]
            print line
        }
        n = 0
    }
    BEGIN { print title }
    /^%[ \t]+cv\.[^ \t]+[ \t]+-/ {
        name = $2
        if (category != "") { print category; category = "" }
        fn[++n] = name
        next
    }
    /^%[ \t]*[A-Za-z][A-Za-z0-9_ ]*:[ \t]*$/ {
        flush()
        category = $0
        sub(/^%[ \t]*/, "", category); sub(/[ \t]*:[ \t]*$/, "", category)
        next
    }
    END { flush() }
' > "$STAGE/INDEX"

# --- PKG_ADD / PKG_DEL ----------------------------------------------------------
# Octave does not search the private folders of a package namespace
# (https://savannah.gnu.org/bugs/?45444), and the MEX back ends of the classes
# are in +cv/private: PKG_ADD adds that folder to the path. It also runs while
# "pkg install" builds the documentation cache, so it must not load a MEX file
# (which ("cv.add") would): it looks at the path entries instead. PKG_DEL
# removes only the folders of an installed package, whose architecture
# dependent directory is named <host type>-api-v<N>.
cat > "$STAGE/PKG_ADD" <<'EOF'
## The MEX back ends of the cv classes are in +cv/private, which Octave does
## not search (https://savannah.gnu.org/bugs/?45444): add it to the path.
dirs = strsplit (path (), pathsep ());
for i = 1:numel (dirs)
  priv = fullfile (dirs{i}, "+cv", "private");
  if (isfolder (priv))
    addpath (priv);
  endif
endfor
EOF
cat > "$STAGE/PKG_DEL" <<'EOF'
## Remove the +cv/private folders that PKG_ADD added: those in the
## architecture dependent directory (<host type>-api-v<N>) of a package.
dirs = strsplit (path (), pathsep ());
for i = 1:numel (dirs)
  [parent, name] = fileparts (dirs{i});
  [archdir, plus] = fileparts (parent);
  [~, arch] = fileparts (archdir);
  if (strcmp (name, "private") && strcmp (plus, "+cv") ...
      && ! isempty (regexp (arch, '-api-v\d+$', "once")))
    rmpath (dirs{i});
  endif
endfor
EOF
cat > "$STAGE/NEWS" <<EOF
mexopencv $VERSION, OpenCV $CV_VERSION

Binary package for Octave on macOS. See README.md in doc/ and the
repository for the list of changes.
EOF

# --- tarball: one top-level directory -------------------------------------------
mkdir -p "$OUT_DIR"
TARBALL="$(cd "$OUT_DIR" && pwd)/$NAME.tar.gz"
rm -f "$TARBALL"
COPYFILE_DISABLE=1 tar -czf "$TARBALL" -C "$STAGE_ROOT" mexopencv
echo "Wrote $TARBALL ($(du -m "$TARBALL" | cut -f1) MB: $N_M .m, $N_MEX .mex, $n_libs libraries, $n_apps applications)"

# --- install it in a scratch prefix and use it ----------------------------------
if [ "$RUN_TEST" = true ]; then
    TEST_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/mexopencv-pkg-test.XXXXXX")"
    PREFIX_TEST="$TEST_ROOT/prefix"
    LIST_FILE="$TEST_ROOT/octave_packages"

    # -local: as root (in a container) pkg installs and uninstalls globally unless told so.
    # Three Octave sessions, as a user would: install, use, uninstall. They
    # run without DYLD_LIBRARY_PATH, from a folder that is not the repository
    # (Octave would find the repository's +cv before the installed package).
    run_octave() {  # <code>
        local out
        out="$(cd "$TEST_ROOT" && env -u DYLD_LIBRARY_PATH -u DYLD_FALLBACK_LIBRARY_PATH octave-cli --no-gui --no-init-file --no-history --quiet --eval "$1" 2>&1)" \
            || { echo "$out"; die "Octave failed (see the output above)"; }
        echo "$out" >&2
        printf '%s\n' "$out"
    }
    SETUP="pkg prefix '$PREFIX_TEST' '$PREFIX_TEST'; pkg local_list '$LIST_FILE'; "

    echo '--- session 1: pkg install'
    run_octave "${SETUP}pkg install -local -verbose '$TARBALL'; disp('INSTALLED=ok');" > /dev/null

    echo '--- session 2: pkg load and use'
    out="$(run_octave "${SETUP}"'
pkg load mexopencv;
disp(["PKG_VERSION=" pkg("list", "mexopencv"){1}.version]);
disp(["VERSION=" cv.Utils.version()]);
disp(["ADD=" num2str(cv.add(uint8([1 2 3]), uint8([4 5 6])))]);
kp = cv.KeyPointsFilter.convertFromPoints([20 20]);
k = cv.FASTForPointSet(uint8(randi(255, 64, 64)), kp); disp("CONTRIB=ok");
s = cv.SVM(); s.train(single([randn(20,2)+2; randn(20,2)-2]), int32([ones(20,1); -ones(20,1)])); disp("CLASS=ok");
disp(["ROOT_OK=" num2str(isfolder(mexopencv.root()))]);
[st, app] = system("opencv_version"); disp(["APP=" num2str(st == 0 && ! isempty(strfind(app, cv.Utils.version())))]);
h = help("cv.add"); disp(["HELP=" num2str(! isempty(strfind(h, "cv.add")))]);
h = help("cv.SVM"); disp(["HELP_CLASS=" num2str(! isempty(strfind(h, "SVM")))]);
disp(["FROM_PACKAGE=" num2str(! isempty(strfind(which("cv.add"), "prefix")))]);
clear s;
pkgdir = pkg("list", "mexopencv"){1}.dir;
pkg unload mexopencv;
left = cellfun(@(x) strncmpi(x, pkgdir, numel(pkgdir)), strsplit(path(), pathsep()));
disp(["UNLOADED=" num2str(! any(left))]);
')"
    for e in "PKG_VERSION=$VERSION" "VERSION=$CV_VERSION" 'ADD= *5 *7 *9' 'CONTRIB=ok' 'CLASS=ok' 'ROOT_OK=1' 'APP=1' \
             'HELP=1' 'HELP_CLASS=1' 'FROM_PACKAGE=1' 'UNLOADED=1'; do
        printf '%s\n' "$out" | grep -Eq "^$e\$" || die "the installed package failed the check '$e' (see the output above)"
    done

    echo '--- session 3: pkg uninstall'
    out="$(run_octave "${SETUP}pkg uninstall -local mexopencv; disp(['REMAINING=' num2str(numel(pkg('list', 'mexopencv')))]);")"
    printf '%s\n' "$out" | grep -q '^REMAINING=0$' || die "the package is still listed after pkg uninstall"
    echo 'OK: the package installs, loads, works without the build tree, unloads and uninstalls'
fi
