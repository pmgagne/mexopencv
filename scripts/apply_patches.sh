#!/usr/bin/env bash
#
# apply_patches.sh  Apply the local patches in patches/opencv_contrib to
#                   the pinned third_party/opencv_contrib checkout.
#
# Why: the contrib source is a git submodule, so edits made inside it are not
# recorded by this repository and are lost on a fresh checkout or a version
# bump. The patches live here instead and are re-applied before every OpenCV
# build (see scripts/macos/build_opencv.sh).
#
# For each patch, in name order:
#   - applies cleanly            -> apply it
#   - reverse applies cleanly    -> already applied, skip
#   - neither                    -> stop with an error. The upstream code around
#                                   the change moved. Check whether upstream
#                                   fixed the problem (then delete the patch)
#                                   or whether the patch needs to be updated.
#
# Usage: scripts/apply_patches.sh [contrib-source-dir]

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONTRIB_SRC="${1:-$HERE/../third_party/opencv_contrib}"
PATCH_DIR="$HERE/../patches/opencv_contrib"

if [ ! -d "$CONTRIB_SRC/modules" ]; then
    echo "error: opencv_contrib source not found at $CONTRIB_SRC" >&2
    exit 1
fi

shopt -s nullglob
patches=("$PATCH_DIR"/*.patch)
if [ ${#patches[@]} -eq 0 ]; then
    echo "apply_patches: no patches in $PATCH_DIR"
    exit 0
fi

cd "$CONTRIB_SRC"
for p in "${patches[@]}"; do
    name="$(basename "$p")"
    if git apply --check "$p" 2>/dev/null; then
        git apply "$p"
        echo "apply_patches: applied   $name"
    elif git apply --check --reverse "$p" 2>/dev/null; then
        echo "apply_patches: already applied   $name"
    else
        echo "error: $name neither applies nor is already applied to $CONTRIB_SRC" >&2
        echo "       The upstream code changed. Check whether upstream fixed the issue" >&2
        echo "       (then delete the patch) or update the patch. See KNOWN_ISSUES.md." >&2
        exit 1
    fi
done
