"""Find and replace the help block of a ``.m`` file, keeping the rest byte for byte."""

from __future__ import annotations

import re
from dataclasses import dataclass

from helpconv.model import Call

COMMENT = re.compile(r"^\s*[%#]")
DECLARATION = re.compile(r"^\s*(function|classdef)\b")
COMMENT_MARKS = re.compile(r"^\s*[%#]+ ?")
SIGNATURE = re.compile(
    r"^\s*function\s*(?:(\[[^\]]*\]|[A-Za-z_]\w*)\s*=\s*)?([A-Za-z_][\w.]*)\s*(?:\(([^)]*)\))?"
)


@dataclass
class HelpBlock:
    start: int  # first comment line
    end: int  # one past the last comment line
    placement: str  # "before" or "after" the declaration, or "stub" (no declaration)
    text: list[str]  # the comment lines without their comment marks


@dataclass
class MFile:
    lines: list[str]  # the lines without their line ending
    endings: list[str]  # the line ending of each line ("" for an unterminated last line)
    eol: str  # the line ending used for new lines

    @classmethod
    def parse(cls, text: str) -> MFile:
        raw = text.splitlines(keepends=True)
        lines = [r.rstrip("\r\n") for r in raw]
        endings = [r[len(r.rstrip("\r\n")) :] for r in raw]
        eol = "\r\n" if text.count("\r\n") * 2 > text.count("\n") else "\n"
        return cls(lines, endings, eol)

    def render(self) -> str:
        return "".join(line + end for line, end in zip(self.lines, self.endings, strict=True))


def strip_marks(line: str) -> str:
    """The text of a comment line: the comment marks and one space are removed."""
    return COMMENT_MARKS.sub("", line, count=1).rstrip()


def declaration_index(lines: list[str]) -> int | None:
    for i, line in enumerate(lines):
        if DECLARATION.match(line):
            return i
    return None


def declaration_end(lines: list[str], start: int) -> int:
    """The index of the last line of a declaration that may continue with ``...``."""
    end = start
    while end + 1 < len(lines) and re.search(r"\.\.\.\s*(?:[%#].*)?$", lines[end]):
        end += 1
    return end


def comment_runs(lines: list[str], stop: int) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    i = 0
    while i < stop:
        if COMMENT.match(lines[i]):
            j = i
            while j < stop and COMMENT.match(lines[j]):
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    return runs


def find_help(mfile: MFile) -> HelpBlock | None:
    """The help block of a function or class file, as Octave and MATLAB find it.

    It is the first comment block before the declaration that does not begin with a
    copyright notice or, when there is none, the comment lines right after the declaration.
    A file without a declaration is a help stub (the help of a MEX function): its help is the
    first comment block that does not begin with a copyright notice.
    """
    lines = mfile.lines
    decl = declaration_index(lines)
    for start, end in comment_runs(lines, len(lines) if decl is None else decl):
        text = [strip_marks(line) for line in lines[start:end]]
        if text[0].lstrip().lower().startswith("copyright"):
            continue
        return HelpBlock(start, end, "before" if decl is not None else "stub", text)
    if decl is None:
        return None
    after = declaration_end(lines, decl) + 1
    if after < len(lines) and COMMENT.match(lines[after]):
        end = after
        while end < len(lines) and COMMENT.match(lines[end]):
            end += 1
        return HelpBlock(after, end, "after", [strip_marks(line) for line in lines[after:end]])
    return None


def declaration_kind(mfile: MFile) -> str:
    """``function``, ``class`` or ``stub`` (a file without a declaration)."""
    decl = declaration_index(mfile.lines)
    if decl is None:
        return "stub"
    return "class" if mfile.lines[decl].lstrip().startswith("classdef") else "function"


def is_texinfo(block: HelpBlock) -> bool:
    return any(line.strip() == "-*- texinfo -*-" for line in block.text[:2])


def signature(mfile: MFile) -> Call | None:
    """The call form written on the ``function`` line, or None for a class or no function."""
    decl = declaration_index(mfile.lines)
    if decl is None or not mfile.lines[decl].lstrip().startswith("function"):
        return None
    end = declaration_end(mfile.lines, decl)
    joined = " ".join(
        re.sub(r"\.\.\.\s*(?:[%#].*)?$", "", ln) for ln in mfile.lines[decl : end + 1]
    )
    match = SIGNATURE.match(joined)
    if not match:
        return None
    outputs_text, name, args_text = match.groups()
    outputs = re.findall(r"[A-Za-z_]\w*", outputs_text or "")
    args = [a.strip() for a in (args_text or "").split(",") if a.strip() and a.strip() != "~"]
    return Call(outputs, name.split(".")[-1], args)


def replace_help(
    mfile: MFile, block: HelpBlock, comment_lines: list[str], prefix: str, move_after: bool
) -> str:
    """The file with the help block replaced by ``comment_lines``.

    Each line gets ``prefix`` and a space (just the prefix when the line is empty). With
    ``move_after`` the new block is written right after the declaration.
    """
    new = [(prefix + " " + line) if line else prefix for line in comment_lines]
    lines = list(mfile.lines)
    endings = list(mfile.endings)
    eol = mfile.eol
    new_endings = [eol] * len(new)
    if move_after:
        decl_end = declaration_end(lines, declaration_index(lines) or 0)
        # Remove the old block (and the blank line that follows it), then insert the new one.
        cut_end = block.end
        if block.placement == "before" and cut_end < len(lines) and not lines[cut_end].strip():
            cut_end += 1
        if block.placement == "after":
            decl_end = block.start - 1
        del lines[block.start : cut_end]
        del endings[block.start : cut_end]
        if block.placement == "before":
            decl_end -= cut_end - block.start
        at = decl_end + 1
        if endings[decl_end] == "":
            endings[decl_end] = eol
    else:
        at = block.start
        del lines[block.start : block.end]
        del endings[block.start : block.end]
    if at == len(lines) and new_endings:
        # The block ends the file: keep an unterminated last line unterminated.
        new_endings[-1] = mfile.endings[-1] if block.end == len(mfile.lines) else eol
    if move_after and at < len(lines) and COMMENT.match(lines[at]):
        # A comment that follows would join the help block: a blank line ends it.
        new.append("")
        new_endings.append(eol)
    lines[at:at] = new
    endings[at:at] = new_endings
    return MFile(lines, endings, eol).render()
