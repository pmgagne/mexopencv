"""Read an Octave Texinfo docstring (the subset of ``docs/octave/texinfo-cheatsheet.md``)."""

from __future__ import annotations

import re

from helpconv.model import (
    Block,
    Call,
    ConvertError,
    Example,
    HelpDoc,
    Item,
    Items,
    Paragraph,
)

# Inline commands and what they become in plain text.
KEEP = {
    "var", "code", "qcode", "tcode", "samp", "emph", "strong", "dfn", "cite", "sc", "t", "w",
    "math", "file", "command", "option", "env", "key", "kbd", "nospell", "asis", "r", "i", "b",
    "ref", "xref", "pxref", "abbr", "acronym", "email", "verb", "anchor", "indicateurl",
}  # fmt: skip
SYMBOLS = {
    "dots": "...", "enddots": "...", "result": "=>", "xresult": "=>", "print": "-|",
    "error": "error->", "equiv": "==", "minus": "-", "bullet": "*", "comma": ",", "tie": " ",
    "backslashchar": "\\", "copyright": "(C)", "tex": "TeX", "latex": "LaTeX",
}  # fmt: skip
INLINE = re.compile(r"@([A-Za-z]+)\{([^{}]*)\}")
SKIP_LINE = re.compile(r"^@(noindent|group|end group|cindex\b.*|c\b.*|comment\b.*|sp\b.*)$")
ESCAPES = {"@@": "\x00a", "@{": "\x00l", "@}": "\x00r"}
RESTORE = {"\x00a": "@", "\x00l": "{", "\x00r": "}"}


def plain(text: str, lineno: int) -> str:
    """The text of a line with its inline Texinfo commands replaced by plain text."""
    for escaped, token in ESCAPES.items():
        text = text.replace(escaped, token)

    def replace(match: re.Match[str]) -> str:
        command, argument = match.group(1), match.group(2)
        if command in SYMBOLS:
            return SYMBOLS[command]
        if command in KEEP:
            return argument
        if command in ("url", "uref"):
            target, _, label = argument.partition(",")
            return f"{label.strip()} ({target.strip()})" if label.strip() else target.strip()
        raise ConvertError(f"line {lineno}: unsupported Texinfo command @{command}")

    previous = None
    while previous != text:
        previous = text
        text = INLINE.sub(replace, text)
    text = re.sub(r"@:|@\*", "", text)
    leftover = re.search(r"@([A-Za-z]+)", text)
    if leftover:
        raise ConvertError(f"line {lineno}: unsupported Texinfo command @{leftover.group(1)}")
    for token, char in RESTORE.items():
        text = text.replace(token, char)
    return text


def brace_groups(text: str, count: int) -> tuple[list[str], str]:
    """Read ``count`` brace groups at the start of ``text``; return them and the rest."""
    groups: list[str] = []
    rest = text.lstrip()
    for _ in range(count):
        if not rest.startswith("{"):
            raise ConvertError(f"expected a {{...}} group in: {text.strip()}")
        depth = 0
        for k, ch in enumerate(rest):
            if ch == "{" and rest[k - 1 : k] != "@":
                depth += 1
            elif ch == "}" and rest[k - 1 : k] != "@":
                depth -= 1
                if depth == 0:
                    groups.append(rest[1:k])
                    rest = rest[k + 1 :].lstrip()
                    break
        else:
            raise ConvertError(f"unbalanced braces in: {text.strip()}")
    return groups, rest


def split_args(text: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    current = ""
    for ch in text:
        if ch in "({":
            depth += 1
        elif ch in ")}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(current.strip())
            current = ""
        else:
            current += ch
    if current.strip():
        parts.append(current.strip())
    return parts


def parse_deftypefn(line: str, lineno: int) -> Call:
    body = re.sub(r"^@deftypefnx?\s*", "", line)
    (_category, outputs), rest = brace_groups(body, 2)
    outputs = outputs.strip()
    if outputs.endswith("="):
        outputs = outputs[:-1].strip()
    names = [plain(o, lineno) for o in re.split(r",\s*", outputs.strip("[]")) if o.strip()]
    match = re.match(r"([\w.]+)\s*(?:\((.*)\))?\s*$", rest)
    if not match:
        raise ConvertError(f"line {lineno}: cannot read the call form: {rest}")
    args = [plain(a, lineno) for a in split_args(match.group(2) or "")]
    return Call(names, match.group(1).split(".")[-1], args)


class Parser:
    """Reads the lines of a docstring into blocks."""

    def __init__(self) -> None:
        self.doc = HelpDoc(name="")
        self.blocks: list[Block] = []
        self.sink: list = self.blocks  # where paragraphs and examples go
        self.paragraph: list[str] = []
        self.skipping = 0  # depth of @tex, @iftex ... blocks
        self.example: list[str] | None = None
        self.verbatim = False
        self.items: Items | None = None
        self.item: Item | None = None

    def flush(self) -> None:
        if self.paragraph:
            self.sink.append(Paragraph(self.paragraph))
        self.paragraph = []

    def start_list(self, command: str) -> None:
        if self.items is not None:
            raise ConvertError(f"nested @{command} lists are not supported")
        kind = {"table": "table", "itemize": "bullets", "enumerate": "numbers"}[command]
        self.items = Items([], kind)
        self.item = None

    def end_list(self) -> None:
        self.flush()
        assert self.items is not None
        self.blocks.append(self.items)
        self.items = None
        self.item = None
        self.sink = self.blocks

    def start_item(self, names_text: str, lineno: int, continued: bool) -> None:
        self.flush()
        names = [n.strip() for n in plain(names_text, lineno).split(",") if n.strip()]
        if continued and self.item is not None:
            self.item.names.extend(names)
            return
        self.item = Item(names, [])
        assert self.items is not None
        self.items.items.append(self.item)
        self.sink = self.item.blocks

    def line(self, raw: str, lineno: int) -> bool:
        """Read one line; False at ``@end deftypefn``."""
        line = raw.rstrip()
        stripped = line.strip()
        if stripped == "-*- texinfo -*-" and lineno <= 2:
            return True
        if self.skipping:
            if re.match(r"^@end\s+(tex|iftex|ifhtml|ifnotinfo)\b", stripped):
                self.skipping -= 1
            return True
        if self.example is not None:
            end = "@end verbatim" if self.verbatim else "@end example"
            if stripped == end:
                self.sink.append(Example(self.example))
                self.example = None
                self.verbatim = False
            elif self.verbatim:
                self.example.append(line)
            elif stripped not in ("@group", "@end group"):
                self.example.append(plain(line, lineno))
            return True
        if re.match(r"^@(tex|iftex|ifhtml|ifnotinfo)\b", stripped):
            self.flush()
            self.skipping += 1
            return True
        if re.match(r"^@(end )?(ifnottex|ifinfo)\b", stripped) or SKIP_LINE.match(stripped):
            return True
        if stripped.startswith("@deftypefn"):
            self.doc.calls.append(parse_deftypefn(stripped, lineno))
            return True
        if stripped == "@end deftypefn":
            return False
        if stripped in ("@example", "@verbatim"):
            self.flush()
            self.example = []
            self.verbatim = stripped == "@verbatim"
            return True
        seealso = re.match(r"^@seealso\{(.*)\}$", stripped)
        if seealso:
            self.flush()
            self.doc.see_also = [n.strip() for n in seealso.group(1).split(",") if n.strip()]
            return True
        start = re.match(r"^@(table|itemize|enumerate)\b", stripped)
        if start:
            self.flush()
            self.start_list(start.group(1))
            return True
        if re.match(r"^@end\s+(table|itemize|enumerate)\b", stripped):
            self.end_list()
            return True
        entry = re.match(r"^@(item|itemx)\b\s*(.*)$", stripped)
        if entry and self.items is not None:
            self.start_item(entry.group(2), lineno, entry.group(1) == "itemx")
            return True
        if not stripped:
            self.flush()
        else:
            self.paragraph.append(plain(line, lineno))
        return True


def read_texinfo(lines: list[str]) -> HelpDoc:
    """The :class:`HelpDoc` of a Texinfo docstring (lines without their comment marks)."""
    parser = Parser()
    for lineno, raw in enumerate(lines, start=1):
        if not parser.line(raw, lineno):
            break
    parser.flush()
    doc = parser.doc
    doc.blocks = parser.blocks
    split_summary(doc)
    return doc


def split_summary(doc: HelpDoc) -> None:
    """The first sentence of the first paragraph is the summary."""
    for k, block in enumerate(doc.blocks):
        if not isinstance(block, Paragraph):
            continue
        text = " ".join(line.strip() for line in block.lines)
        match = re.match(r"^(.*?[.!?])(?=\s|$)\s*(.*)$", text) if text else None
        if match and len(match.group(1)) < 200:
            doc.summary = match.group(1).rstrip(".")
            rest = match.group(2)
            if rest:
                block.lines = [rest]
            else:
                del doc.blocks[k]
        else:
            doc.summary = text
            del doc.blocks[k]
        return
