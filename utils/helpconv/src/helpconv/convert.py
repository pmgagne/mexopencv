"""The conversions of whole ``.m`` files."""

from __future__ import annotations

import re

from helpconv.markdown_read import read_markdown
from helpconv.matlab_read import read_matlab
from helpconv.matlab_write import render as matlab_render
from helpconv.mfile import (
    MFile,
    declaration_kind,
    find_help,
    is_texinfo,
    replace_help,
    signature,
)
from helpconv.texinfo_read import read_texinfo
from helpconv.texinfo_write import render

DIALECTS = ("auto", "plain", "markdown")
MARKDOWN_MARKS = re.compile(r"^(?:#{1,6} \S|\s*\* (?:__|\*\*)\S)")


def is_markdown(lines: list[str]) -> bool:
    """True when help lines use the Markdown of mexopencv (headings, ``* __name__`` items)."""
    return any(MARKDOWN_MARKS.match(line) for line in lines)


def m_to_texi(
    text: str, name: str | None = None, dialect: str = "auto"
) -> tuple[str | None, list[str], str]:
    """Convert the help of a ``.m`` file to a Texinfo docstring.

    The help is plain text (the "plain" dialect) or the Markdown of mexopencv (``markdown``);
    ``auto`` picks the one the help looks like. ``name`` is the qualified name of the function
    (``cv.resize``), read from the help when it is None. A file without a ``function`` line
    (a help stub) is converted only when its help is Markdown.

    Returns ``(new_text, docstring_lines, reason)``. ``new_text`` is None when the file is left
    unchanged, and ``reason`` then says why.
    """
    mfile = MFile.parse(text)
    block = find_help(mfile)
    if block is None:
        return None, [], "no help text"
    if is_texinfo(block):
        return None, [], "the help is already Texinfo"
    kind = declaration_kind(mfile)
    if kind == "class":
        return None, [], "class files are not converted"
    if dialect == "auto":
        dialect = "markdown" if kind == "stub" or is_markdown(block.text) else "plain"
    call = signature(mfile)
    if dialect == "plain":
        if call is None:
            return None, [], "not a function file"
        doc = read_matlab(block.text, call.name, call)
        prefix = "##"
    else:
        doc = read_markdown(block.text, name, call)
        prefix = "%"
    if doc is None:
        return None, [], "the help text has no content to convert"
    lines = render(doc)
    return replace_help(mfile, block, lines, prefix, move_after=False), lines, ""


def texi_to_m(text: str, place: str = "after") -> tuple[str | None, list[str], str]:
    """Convert a Texinfo docstring to MATLAB-style help.

    ``place`` is ``"after"`` (the help goes right after the declaration, where MATLAB looks
    for it) or ``"keep"`` (it stays where it is). The comment marks become ``%``.
    """
    mfile = MFile.parse(text)
    block = find_help(mfile)
    if block is None:
        return None, [], "no help text"
    if not is_texinfo(block):
        return None, [], "the help is not Texinfo"
    doc = read_texinfo(block.text)
    call = signature(mfile)
    doc.name = call.name if call else (doc.calls[0].name if doc.calls else "")
    lines = matlab_render(doc)
    move = place == "after" and block.placement == "before"
    return replace_help(mfile, block, lines, "%", move_after=move), lines, ""
