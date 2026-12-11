"""Read the Markdown dialect of mexopencv's help text into a :class:`HelpDoc`.

The help of a mexopencv function looks like this::

    %RESIZE  Resizes an image
    %
    %     dst = cv.resize(src, dsize)
    %     dst = cv.resize(..., 'OptionName',optionValue, ...)
    %
    % ## Input
    % * __src__ input image.
    %
    % ## Options
    % * __Interpolation__ interpolation method. One of:
    %   * __Nearest__ a nearest-neighbor interpolation
    %
    % Prose with `code`, [links](https://example.org) and **bold** text.
    %
    % See also: cv.warpAffine, imresize

It is Markdown: ``#`` headings, ``*`` and numbered lists (nested by indentation), blocks
indented by four spaces or fenced with three backticks, ``>`` quotes and inline markup. A list
whose items all begin with a ``__name__`` is read as a table of names and descriptions.
"""

from __future__ import annotations

import re

from helpconv.matlab_read import IDENT, parse_call
from helpconv.model import Block, Call, Example, Heading, HelpDoc, Item, Items, Paragraph

H1 = re.compile(rf"^({IDENT})(?:\s{{2,}}(\S.*))?$")
HEADING = re.compile(r"^#{1,6}\s+(\S.*?)(?:\s+#+)?\s*$")
MARKER = re.compile(r"^(?P<indent> *)(?P<mark>[*-]|\d+\.)(?:\s+(?P<text>\S.*)|\s*)$")
FENCE = re.compile(r"^\s*```")
QUOTE = re.compile(r"^\s*>\s?(.*)$")
SEE_ALSO = re.compile(r"^See\s+also\s*:?\s*(.*)$", re.IGNORECASE | re.DOTALL)
CALL_NAME = re.compile(rf"^\s*(?:(?:\[[^\]]*\]|{IDENT})\s*=\s*)?({IDENT}(?:\.{IDENT})*)\s*\(")
NAME = r"(?:__|\*\*)(?P<{n}>[^\s*]+?)(?:__|\*\*)"
NAMES = re.compile(
    rf"^{NAME.format(n='first')}(?P<more>(?:\s*,\s*{NAME.format(n='other')})*)\s*:?\s*(?P<rest>.*)$"
)
SINGLE_NAME = re.compile(NAME.format(n="name"))
CODE_INDENT = 4


def indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def is_marker(line: str) -> re.Match[str] | None:
    return MARKER.match(line) if indent(line) < CODE_INDENT else None


def interrupts_paragraph(line: str) -> bool:
    """True when ``line`` starts a block in the middle of a paragraph."""
    if FENCE.match(line) or (indent(line) < CODE_INDENT and HEADING.match(line.strip())):
        return True
    if indent(line) < CODE_INDENT and QUOTE.match(line):
        return True
    marker = is_marker(line)
    return bool(marker and (marker.group("mark") in "*-" or marker.group("mark") == "1."))


def dedent(lines: list[str], width: int) -> list[str]:
    return [ln[width:] if ln.strip() else "" for ln in lines]


def parse_blocks(lines: list[str]) -> list[Block]:
    """Read the blocks of Markdown ``lines`` (comment marks already removed)."""
    blocks: list[Block] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
        elif FENCE.match(line):
            i = read_fence(lines, i, blocks)
        elif indent(line) >= CODE_INDENT:
            i = read_code(lines, i, blocks)
        elif HEADING.match(line.strip()):
            blocks.append(Heading(HEADING.match(line.strip()).group(1)))  # type: ignore[union-attr]
            i += 1
        elif is_marker(line):
            i = read_list(lines, i, blocks)
        elif QUOTE.match(line):
            i = read_quote(lines, i, blocks)
        else:
            i = read_paragraph(lines, i, blocks)
    return blocks


def read_fence(lines: list[str], i: int, blocks: list[Block]) -> int:
    width = indent(lines[i])
    body: list[str] = []
    i += 1
    while i < len(lines) and not FENCE.match(lines[i]):
        body.append(lines[i])
        i += 1
    blocks.append(Example(trim(dedent(body, width))))
    return i + 1


def read_code(lines: list[str], i: int, blocks: list[Block]) -> int:
    body: list[str] = []
    while i < len(lines) and (not lines[i].strip() or indent(lines[i]) >= CODE_INDENT):
        body.append(lines[i])
        i += 1
    least = min(indent(ln) for ln in body if ln.strip())
    blocks.append(Example(trim(dedent(body, least))))
    return i


def trim(lines: list[str]) -> list[str]:
    while lines and not lines[-1].strip():
        lines = lines[:-1]
    while lines and not lines[0].strip():
        lines = lines[1:]
    return lines


def read_quote(lines: list[str], i: int, blocks: list[Block]) -> int:
    body: list[str] = []
    while i < len(lines) and (match := QUOTE.match(lines[i])):
        body.append(match.group(1).strip())
        i += 1
    blocks.append(Paragraph(body, markdown=True))
    return i


def read_paragraph(lines: list[str], i: int, blocks: list[Block]) -> int:
    body = [lines[i].strip()]
    i += 1
    while i < len(lines) and lines[i].strip() and not interrupts_paragraph(lines[i]):
        body.append(lines[i].strip())
        i += 1
    blocks.append(Paragraph(body, markdown=True))
    return i


def read_list(lines: list[str], i: int, blocks: list[Block]) -> int:
    first = is_marker(lines[i])
    assert first is not None
    base = len(first.group("indent"))
    numbered = first.group("mark")[0].isdigit()
    entries: list[list[str]] = []
    while i < len(lines):
        marker = is_marker(lines[i])
        if not marker or len(marker.group("indent")) != base:
            break
        if marker.group("mark")[0].isdigit() != numbered:
            break
        body = [marker.group("text") or ""]
        i += 1
        while i < len(lines):
            line = lines[i]
            if not line.strip():
                after = i
                while after < len(lines) and not lines[after].strip():
                    after += 1
                if after < len(lines) and indent(lines[after]) > base:
                    body.extend([""] * (after - i))
                    i = after
                    continue
                break
            if indent(line) > base:
                body.append(line)
                i += 1
            else:
                break
        entries.append(body)
        while i < len(lines) and not lines[i].strip():
            i += 1  # a blank line between two items
        if i < len(lines) and not is_marker(lines[i]):
            break
    blocks.append(make_items(entries, numbered))
    return i


def split_entry(body: list[str]) -> tuple[str, list[str]]:
    """The first line of a list item and its other lines, made relative to the item text."""
    head, rest = body[0], body[1:]
    least = min((indent(ln) for ln in rest if ln.strip()), default=0)
    return head, dedent(rest, least)


def make_items(entries: list[list[str]], numbered: bool) -> Items:
    split = [split_entry(body) for body in entries]
    named: list[tuple[list[str], str, list[str]] | None] = []
    for head, rest in split:
        # A list of names may continue on the next line: "__a__, __b__,\n__c__ text".
        while head.rstrip().endswith(",") and rest and SINGLE_NAME.match(rest[0].strip()):
            head += " " + rest[0].strip()
            rest = rest[1:]
        match = None if numbered else NAMES.match(head)
        if match:
            names = [match.group("first")]
            names += [m.group("name") for m in SINGLE_NAME.finditer(match.group("more"))]
            named.append((names, match.group("rest"), rest))
        else:
            named.append(None)
    if numbered or any(n is None for n in named):
        kind = "numbers" if numbered else "bullets"
        return Items([Item([], parse_blocks([h, *r])) for h, r in split], kind)
    items = [Item(n[0], parse_blocks([n[1], *n[2]])) for n in named if n is not None]
    return Items(items, "table")


def call_name(lines: list[str], summary_name: str) -> str | None:
    """The name of the function, as written in the first call form that fits ``summary_name``."""
    for line in lines:
        match = CALL_NAME.match(line)
        if match and match.group(1).split(".")[-1].lower() == summary_name.lower():
            return match.group(1)
    return None


def take_calls(text: list[str], name: str) -> tuple[list[Call], list[str]]:
    """Read the call forms that begin ``text`` (indented lines), and return them and the rest.

    A run of indented lines that all are call forms is read; the first other line ends the
    search. The indentation is not four spaces in every file, so this is done before the
    Markdown is read.
    """
    calls: list[Call] = []
    i = 0
    while True:
        j = i
        while j < len(text) and not text[j].strip():
            j += 1
        k = j
        while k < len(text) and text[k].strip():
            k += 1
        run = text[j:k]
        found = [parse_call([ln], 0, name)[0] if indent(ln) else None for ln in run]
        if not run or any(c is None for c in found):
            return calls, text[i:]
        calls.extend(c for c in found if c is not None)
        i = k


def mark_literals(blocks: list[Block]) -> None:
    """The names of the lists under "Input" and "Output" are variables, all others are literal.

    The names in the lists of options, values and struct fields are written as they are.
    """
    variables = False
    for block in blocks:
        if isinstance(block, Heading):
            variables = block.text.lower().startswith(("input", "output"))
        elif isinstance(block, Items):
            block.literal = not variables
        if isinstance(block, Items):
            for item in block.items:
                for inner in item.blocks:
                    set_literal(inner)


def set_literal(block: Block) -> None:
    if isinstance(block, Items):
        block.literal = True
        for item in block.items:
            for inner in item.blocks:
                set_literal(inner)


def take_see_also(blocks: list[Block]) -> list[str]:
    """Remove the final "See also: a, b" paragraph from ``blocks`` and return its names."""
    if blocks and isinstance(blocks[-1], Paragraph):
        match = SEE_ALSO.match(" ".join(blocks[-1].lines))
        if match:
            blocks.pop()
            names = [n.strip(".;:") for n in re.split(r"[\s,]+", match.group(1))]
            return [n for n in names if n]
    return []


def read_markdown(lines: list[str], name: str | None, fallback: Call | None) -> HelpDoc | None:
    """The :class:`HelpDoc` of mexopencv help ``lines``.

    ``name`` is the qualified name of the function (``cv.resize``); when it is None it is
    read from the call forms. Returns None when there is no call form to convert.
    """
    text = [ln.expandtabs(8).rstrip() for ln in lines]
    text = trim(text)
    if not text:
        return None
    summary = ""
    h1 = H1.match(text[0])
    named = h1 and (name is None or h1.group(1).lower() == name.split(".")[-1].lower())
    if h1 and (named or h1.group(1).isupper()):
        summary = (h1.group(2) or "").strip()
        if name is None:
            name = call_name(text[1:], h1.group(1))
        text = text[1:]
    if name is None:
        return None
    doc = HelpDoc(name=name, summary=summary, markdown=True)
    doc.calls, text = take_calls(text, name)
    blocks = parse_blocks(text)
    mark_literals(blocks)
    if not doc.calls and fallback is not None:
        doc.calls.append(fallback)
    if not doc.calls:
        return None
    doc.see_also = take_see_also(blocks)
    doc.blocks = blocks
    return doc
