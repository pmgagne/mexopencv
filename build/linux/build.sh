#!/usr/bin/env bash
#
# build.sh  Build OpenCV 5.1.0 + the mexopencv MEX files for Linux in a
#           Docker container (build/linux/Dockerfile).
#
# Usage: build/linux/build.sh [--nonfree] [--test] [--package] [--jobs N] [--no-cache] [--out DIR]
#
#   --nonfree   build the patented OpenCV algorithms (SURF, BM3D, TonemapDurand).
#               Off by default; the result must not be redistributed.
#   --test      also run the unit test suite in the container (long)
#   --package   also make the Octave package (pkg install), and test it by
#               installing it in the container
#   --jobs N    parallel compile jobs (default: all processors of the Docker VM)
#   --no-cache  ignore the Docker layer cache (the CMake build tree cache is kept)
#   --out DIR   output directory (default: build/docker-out)
#
# Run it on Linux, macOS or in WSL, with the repository checked out where
# Docker can read it. The Docker image is linux/amd64 only (the Octave image
# has no arm64 variant): on an arm64 host it runs under emulation, very slowly.
#
# Output, under --out:
#   artifacts/opencv/   the OpenCV install prefix (lib/, include/, ...)
#   artifacts/dist/octave-linux-x86_64/   the build output: +cv/ (.m and .mex files, core and
#                       contrib), as dist/octave-linux-x86_64 in the repository
#   artifacts/build/obj-octave-linux-x86_64/   libMxArray.a
#   artifacts/BUILD_INFO.txt
#   tests/              with --test: tests.log and RESULT.txt (the Totals)
#   package/            with --package: mexopencv-<version>-octave-<octave>-linux-<cpu>.tar.gz
#
# OpenCV is fetched from GitHub at the revisions pinned by the submodules
# build/opencv and build/contrib (their recorded commits, not the files in the
# working tree). The sources of mexopencv are those of the working tree,
# uncommitted changes included.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
OUT="$ROOT/build/docker-out"
NONFREE=OFF
RUN_TESTS=false
RUN_PACKAGE=false
JOBS=0
BUILD_FLAGS=()

die() { echo "error: $*" >&2; exit 1; }

while [ $# -gt 0 ]; do
    case "$1" in
        --nonfree)  NONFREE=ON ;;
        --test)     RUN_TESTS=true ;;
        --package)  RUN_PACKAGE=true ;;
        --jobs)     [ $# -ge 2 ] || die "--jobs needs a value"; JOBS="$2"; shift ;;
        --no-cache) BUILD_FLAGS+=(--no-cache) ;;
        --out)      [ $# -ge 2 ] || die "--out needs a value"; OUT="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"; shift ;;
        -h|--help)  sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
        *)          die "unknown option: $1" ;;
    esac
    shift
done
case "$JOBS" in ''|*[!0-9]*) die "--jobs needs a number" ;; esac

case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*) die "run this script in WSL, not in Git Bash: Docker needs Linux paths" ;;
esac
command -v docker >/dev/null || die "docker not found"
docker info >/dev/null 2>&1 || die "the Docker daemon does not answer (docker info failed)"

# the commits that the submodules pin (the index records them as gitlinks)
gitlink() { git -c safe.directory='*' -C "$ROOT" ls-files -s -- "$1" | awk '$1 == "160000" {print $2}'; }
OPENCV_REV="$(gitlink build/opencv)"
CONTRIB_REV="$(gitlink build/contrib)"
[ -n "$OPENCV_REV" ]  || die "cannot read the commit pinned for build/opencv (is this a git checkout?)"
[ -n "$CONTRIB_REV" ] || die "cannot read the commit pinned for build/contrib"

echo "OpenCV $OPENCV_REV, contrib $CONTRIB_REV, non-free $NONFREE, output $OUT"

build() {  # <target> <output dir>
    mkdir -p "$2"
    DOCKER_BUILDKIT=1 docker build \
        --platform linux/amd64 \
        --file "$HERE/Dockerfile" \
        --build-arg OPENCV_REV="$OPENCV_REV" \
        --build-arg CONTRIB_REV="$CONTRIB_REV" \
        --build-arg NONFREE="$NONFREE" \
        --build-arg JOBS="$JOBS" \
        --target "$1" \
        --output "type=local,dest=$2" \
        ${BUILD_FLAGS[@]+"${BUILD_FLAGS[@]}"} \
        "$ROOT"
}

# a stale output of a previous run would mix with the new one
rm -rf "$OUT/artifacts"
build artifacts "$OUT/artifacts"
cat "$OUT/artifacts/BUILD_INFO.txt"

if [ "$RUN_TESTS" = true ]; then
    rm -rf "$OUT/tests"
    build test-results "$OUT/tests"
    echo
    echo "Tests (log: $OUT/tests/tests.log):"
    cat "$OUT/tests/RESULT.txt"
fi

if [ "$RUN_PACKAGE" = true ]; then
    rm -rf "$OUT/package"
    build package-out "$OUT/package"
    echo
    echo "Package:"
    ls -1 "$OUT/package"
fi
