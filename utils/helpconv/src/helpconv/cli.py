"""The ``helpconv`` command line."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from helpconv import __version__
from helpconv.convert import DIALECTS, m_to_texi, texi_to_m
from helpconv.live import live_to_publish, publish_to_live

OK, ERROR, UNCHANGED = 0, 1, 2


def read(path: Path) -> str:
    return path.read_bytes().decode("utf-8", errors="surrogateescape")


def write(path: Path, text: str) -> None:
    path.write_bytes(text.encode("utf-8", errors="surrogateescape"))


def qualified_name(path: Path) -> str | None:
    """The name of the function of a file in package folders: ``+cv/resize.m`` is ``cv.resize``."""
    packages = [p.name[1:] for p in reversed(path.resolve().parents) if p.name.startswith("+")]
    return ".".join([*packages, path.stem]) if packages else None


def run_help(args: argparse.Namespace) -> int:
    """``m2texi`` and ``texi2m``: convert the help block of .m files."""
    paths = collect(args.files, args.recursive)
    converted = 0
    for path in paths:
        if args.command == "m2texi":
            new_text, lines, reason = m_to_texi(read(path), qualified_name(path), args.dialect)
        else:
            new_text, lines, reason = texi_to_m(read(path), args.place)
        if new_text is None:
            if not args.quiet:
                print(f"{path}: unchanged ({reason})", file=sys.stderr)
            continue
        converted += 1
        if args.docstring:
            sys.stdout.write("\n".join(lines) + "\n")
        elif args.in_place:
            write(path, new_text)
            if not args.quiet:
                print(f"{path}: converted", file=sys.stderr)
        elif args.output:
            write(Path(args.output), new_text)
        else:
            sys.stdout.write(new_text)
    if converted == 0:
        return UNCHANGED
    return OK


def run_live(args: argparse.Namespace) -> int:
    """``live2pub`` and ``pub2live``: convert a whole file."""
    convert = live_to_publish if args.command == "live2pub" else publish_to_live
    new_text, warnings = convert(read(Path(args.file)))
    for warning in warnings:
        print(f"{args.file}: {warning}", file=sys.stderr)
    if args.output:
        write(Path(args.output), new_text)
    else:
        sys.stdout.write(new_text)
    return OK


def collect(files: list[str], recursive: bool) -> list[Path]:
    paths: list[Path] = []
    for name in files:
        path = Path(name)
        if path.is_dir():
            paths.extend(sorted(path.rglob("*.m") if recursive else path.glob("*.m")))
        else:
            paths.append(path)
    return paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="helpconv", description=__doc__)
    parser.add_argument("--version", action="version", version=f"helpconv {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    for command, summary in (
        ("m2texi", "plain-text (MATLAB-style) help of .m files to a Texinfo docstring"),
        ("texi2m", "Texinfo docstring of .m files to MATLAB-style help"),
    ):
        help_parser = sub.add_parser(command, help=summary, description=summary)
        help_parser.add_argument("files", nargs="+", help=".m files (or folders with --recursive)")
        help_parser.add_argument("-r", "--recursive", action="store_true")
        help_parser.add_argument("-q", "--quiet", action="store_true")
        target = help_parser.add_mutually_exclusive_group()
        target.add_argument("--in-place", action="store_true", help="rewrite the files")
        target.add_argument("-o", "--output", help="write the converted file here")
        target.add_argument("--docstring", action="store_true", help="print only the help text")
        if command == "m2texi":
            help_parser.add_argument(
                "--dialect",
                choices=DIALECTS,
                default="auto",
                help="the markup of the help: plain text, the Markdown of mexopencv, or detect",
            )
        if command == "texi2m":
            help_parser.add_argument(
                "--place",
                choices=("after", "keep"),
                default="after",
                help="write the help after the declaration (MATLAB) or where it is",
            )
        help_parser.set_defaults(run=run_help)

    for command, summary in (
        ("live2pub", "live-code .m file (%%[text] Markdown) to a script with publish markup"),
        ("pub2live", "script with publish markup to live-code text (no appendix)"),
    ):
        live_parser = sub.add_parser(command, help=summary, description=summary)
        live_parser.add_argument("file")
        live_parser.add_argument("-o", "--output", help="write here instead of stdout")
        live_parser.set_defaults(run=run_live)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.run(args)
    except Exception as error:  # noqa: BLE001
        print(f"helpconv: {error}", file=sys.stderr)
        return ERROR
