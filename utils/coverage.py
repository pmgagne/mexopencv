#!/usr/bin/env python3
"""List the public OpenCV API that mexopencv does not wrap yet.

The OpenCV public (wrapper-bound) API is approximated by scanning the
installed headers for `CV_EXPORTS_W` free functions/classes and `CV_WRAP`
class methods.  A declaration counts as *wrapped* when mexopencv ships a
`.m` file with the same base name under `src/opencv/+cv/` or
`src/opencv-contrib/+cv/`.

This is a rough guide, not an exact diff: mexopencv renames a few functions
(e.g. `fisheyeCalibrate`) and exposes some classes through a generic wrapper.

Usage:
    python3 utils/coverage.py [--include DIR] [--root DIR]
                              [--module NAME ...] [--show-wrapped]
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys

# `CV_EXPORTS_W void foo(...)` / `CV_EXPORTS_W_SIMPLE` / `CV_EXPORTS_W_MAP`
FUNC_RE = re.compile(
    r"CV_EXPORTS_W(?:_SIMPLE|_MAP)?\s+"      # export macro
    r"(?:[\w:<>,\s*&]+?)\s+"                  # return type (best effort)
    r"(\w+)\s*\(",                            # function name
    re.MULTILINE,
)
CLASS_RE = re.compile(r"class\s+CV_EXPORTS_W(?:_SIMPLE|_MAP)?\s+(\w+)")
METHOD_RE = re.compile(r"CV_WRAP\s+(?:static\s+)?(?:[\w:<>,\s*&]+?)\s+(\w+)\s*\(")
NAMESPACE_OPEN_RE = re.compile(r"\bnamespace\s+(\w+)\s*\{")

# names that are keywords / noise picked up by the loose regexes
BLACKLIST = {
    "CV_EXPORTS_W", "CV_EXPORTS_W_SIMPLE", "CV_EXPORTS_W_MAP", "if", "for",
    "while", "switch", "return", "sizeof", "static_assert", "CV_Assert",
    "CV_Error", "CV_Check", "operator", "defined", "class", "struct",
    "namespace", "extern", "using", "template", "typename", "throw",
}


def installed_modules(include: pathlib.Path):
    """Yield (module_name, header_paths) present in the OpenCV install."""
    cv2 = include / "opencv2"
    if not cv2.is_dir():
        sys.exit(f"error: {cv2} is not a directory (pass --include)")
    for entry in sorted(cv2.iterdir()):
        if entry.is_file() and entry.suffix == ".hpp":
            # skip the aggregate / version headers
            if entry.name in {"opencv.hpp", "opencv_modules.hpp", "cvconfig.h"}:
                continue
            yield entry.stem, [entry]
        elif entry.is_dir():
            headers = sorted(entry.glob("*.hpp"))
            if headers:
                yield entry.name, headers


METHOD_IMPL_RE = re.compile(r'method\s*==\s*"(\w+)"')


def wrapped_names(root: pathlib.Path):
    names = set()
    for sub in ("src/opencv/+cv", "src/opencv-contrib/+cv"):
        d = root / sub
        if d.is_dir():
            names.update(p.stem for p in d.glob("*.m"))
    # class methods implemented in the private *_ MEX sources and in the
    # shared module helpers (e.g. src/opencv/mexopencv_dnn.cpp)
    for sub in ("src/opencv", "src/opencv/+cv/private", "src/opencv-contrib/+cv/private"):
        d = root / sub
        if d.is_dir():
            for p in d.glob("*.cpp"):
                names.update(METHOD_IMPL_RE.findall(p.read_text(errors="ignore")))
    return names


def scan_header(path: pathlib.Path):
    """Return (module_api: dict[name] -> kind) declared in one header."""
    text = path.read_text(errors="ignore")
    found = {}

    # restrict to namespaces that are not obviously internal
    for name in CLASS_RE.findall(text):
        found.setdefault(name, "class")
    for name in FUNC_RE.findall(text):
        if name not in BLACKLIST:
            found.setdefault(name, "func")
    for name in METHOD_RE.findall(text):
        if name not in BLACKLIST:
            found.setdefault(name, "method")
    return found


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    here = pathlib.Path(__file__).resolve().parent
    ap.add_argument("--root", type=pathlib.Path, default=here.parent,
                    help="mexopencv root (default: parent of utils/)")
    ap.add_argument("--include", type=pathlib.Path,
                    default=here.parent / "build" / "dist" / "include" / "opencv5",
                    help="OpenCV install include dir")
    ap.add_argument("--module", action="append", default=[],
                    help="only report this module (repeatable)")
    ap.add_argument("--show-wrapped", action="store_true",
                    help="also list API names that are wrapped")
    args = ap.parse_args()

    if not args.include.is_dir():
        sys.exit(f"error: include dir {args.include} not found")

    wrapped = wrapped_names(args.root)
    only = {m.lower() for m in args.module}

    total_api = total_wrapped = 0
    for module, headers in installed_modules(args.include):
        if only and module.lower() not in only:
            continue
        api = {}
        for h in headers:
            api.update(scan_header(h))
        if not api:
            continue
        # collapse methods into their class-agnostic name; the simple match
        # below is intentionally loose (a method name only counts if a
        # top-level wrapper shares it)
        missing = sorted(n for n in api if n not in wrapped)
        have = sorted(n for n in api if n in wrapped)
        total_api += len(api)
        total_wrapped += len(have)
        if not missing and not args.show_wrapped:
            continue
        print(f"\n=== {module} ({len(have)}/{len(api)} names present) ===")
        if missing:
            print("  unwrapped:")
            for n in missing:
                print(f"    {api[n]:7s} {n}")
        if args.show_wrapped and have:
            print("  wrapped:")
            for n in have:
                print(f"    {api[n]:7s} {n}")

    pct = 100 * total_wrapped / total_api if total_api else 0
    print(f"\nTOTAL: {total_wrapped}/{total_api} API names present "
          f"({pct:.1f}% by name match; approximate)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
