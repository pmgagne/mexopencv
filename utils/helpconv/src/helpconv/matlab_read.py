"""Read the help text of a MATLAB-style ``.m`` file into a :class:`HelpDoc`.

The help of the files this converts is free-form: an H1 line, call forms, argument lists written
``name - description`` and prose. The reader recognises these and keeps everything else as
paragraphs and examples, so that no text is lost.
"""

from __future__ import annotations

import re

from helpconv.model import Block, Call, Example, HelpDoc, Item, Items, Paragraph

IDENT = r"[A-Za-z_]\w*"
HEADER = re.compile(
    r"^\s*(usage|arguments?|inputs?|parameters?|returns?|returned values?|outputs?)\s*:\s*(.*)$",
    re.IGNORECASE,
)
SEE_ALSO = re.compile(r"^\s*see\s+also\b\s*:?\s*(.*)$", re.IGNORECASE)
EXAMPLE_HEADER = re.compile(r"^\s*examples?\s*:", re.IGNORECASE)
ITEM = re.compile(
    rf"^\s*(?P<names>\[?{IDENT}(?:\s*,\s*{IDENT})*\]?)"
    r"(?:\s+(?P<default>(?!-(?:\s|$))\S+))?\s+(?P<dash>-)\s+(?P<text>.*)$"
)
ARG_OK = re.compile(
    rf"^(?:{IDENT}|\.\.\.|\"[^\"]*\"|'[^']*'|\[[^\[\]]*\]|\{{[^{{}}]*\}}|[-+]?\d+(?:\.\d+)?)$"
)
INNER_COLUMNS = re.compile(r"\S {3,}\S")


def indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def split_top(text: str) -> list[str]:
    """Split on the commas that are not inside brackets or parentheses."""
    parts: list[str] = []
    depth = 0
    current = ""
    for ch in text:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(current)
            current = ""
        else:
            current += ch
    parts.append(current)
    return [p.strip() for p in parts]


def call_start(name: str) -> re.Pattern[str]:
    return re.compile(
        rf"^\s*(?:(\[[^\]]*\]|{IDENT})\s*=\s*)?({re.escape(name)})\s*\(", re.IGNORECASE
    )


def parse_call(lines: list[str], i: int, name: str) -> tuple[Call | None, str, int]:
    """Try to read a call form that starts at ``lines[i]``.

    Returns the call (None when the text is not a plain call form), the text that follows the
    closing parenthesis, and the index of the next unread line.
    """
    if not call_start(name).match(lines[i]):
        return None, "", i + 1
    text = lines[i].strip()
    j = i
    while text.count("(") > text.count(")") and j + 1 < len(lines) and j - i < 10:
        j += 1
        text = re.sub(r"\.\.\.\s*$", "", text) + " " + lines[j].strip()
    match = call_start(name).match(text)
    if not match:
        return None, "", i + 1
    depth = 0
    close = -1
    for k in range(match.end() - 1, len(text)):
        if text[k] == "(":
            depth += 1
        elif text[k] == ")":
            depth -= 1
            if depth == 0:
                close = k
                break
    if close < 0:
        return None, "", i + 1
    args_text = text[match.end() : close]
    note = text[close + 1 :].strip().lstrip(";").strip()
    outputs_text = match.group(1) or ""
    outputs = [o for o in re.split(r"[\s,\[\]]+", outputs_text) if o]
    args = split_top(args_text) if args_text.strip() else []
    if not all(ARG_OK.match(a) for a in args) or not all(
        re.fullmatch(IDENT, o) or o in ("...", "~") for o in outputs
    ):
        return None, "", i + 1
    return Call(outputs, name, args), note, j + 1


def lowercase_names(doc: HelpDoc) -> None:
    """Old MATLAB help writes the names in capitals (``Y = FILTER(B, A, X)``): lower them."""
    words = [w for c in doc.calls for w in (*c.outputs, *c.args) if w != "..."]
    if not words or not all(w.isupper() for w in words):
        return
    for call in doc.calls:
        call.outputs = [w.lower() for w in call.outputs]
        call.args = [w.lower() if w != "..." else w for w in call.args]
    for block in doc.blocks:
        if isinstance(block, Items):
            for item in block.items:
                item.names = [n.lower() for n in item.names]


def classify(lines: list[str]) -> list[Paragraph | Example]:
    """Turn consecutive text lines into paragraphs and examples."""
    if not lines:
        return []
    base = min(indent(ln) for ln in lines if ln.strip())
    wide = sum(1 for ln in lines if INNER_COLUMNS.search(ln.strip()))
    has_prompt = any(ln.strip().startswith(">>") for ln in lines)
    if wide >= 2 and wide * 2 >= len(lines) and not has_prompt:
        return [Example([ln[base:] for ln in lines])]
    blocks: list[Paragraph | Example] = []
    current: list[str] = []
    current_is_example = False
    for ln in lines:
        is_example = ln.strip().startswith(">>") or indent(ln) >= base + 2
        if current and is_example != current_is_example:
            blocks.append(Example(current) if current_is_example else Paragraph(current))
            current = []
        current_is_example = is_example
        current.append(ln[base:])
    if current:
        blocks.append(Example(current) if current_is_example else Paragraph(current))
    return blocks


def classify_groups(lines: list[str]) -> list[Paragraph | Example]:
    """Like :func:`classify`, for lines that contain blank lines (one run per group)."""
    blocks: list[Paragraph | Example] = []
    group: list[str] = []
    for line in [*lines, ""]:
        if line.strip():
            group.append(line)
        elif group:
            blocks.extend(classify(group))
            group = []
    return blocks


def merge_examples(blocks: list[Block]) -> list[Block]:
    """Examples that follow each other are one example."""
    merged: list[Block] = []
    for block in blocks:
        if merged and isinstance(block, Example) and isinstance(merged[-1], Example):
            merged[-1] = Example([*merged[-1].lines, "", *block.lines])
        else:
            merged.append(block)
    return merged


def h1(lines: list[str], name: str) -> tuple[str, list[str]]:
    """The summary of the H1 line (``NAME - summary``) and the lines that remain."""
    if not lines:
        return "", []
    first = lines[0].strip()
    named = re.match(rf"^({IDENT})\s*(?:-+|:|\s{{2,}})\s*(\S.*)$", first)
    if named and named.group(1).lower() == name.lower():
        return named.group(2).strip(), lines[1:]
    if re.fullmatch(IDENT, first) and first.lower() == name.lower():
        return "", lines[1:]
    return "", lines


class Reader:
    """The state of one conversion."""

    def __init__(self, name: str, queue: list[str]) -> None:
        self.name = name
        self.queue = list(queue)
        self.i = 0
        self.doc = HelpDoc(name=name)
        self.blocks: list[Block] = []
        self.buffer: list[str] = []
        self.seen: set[tuple[tuple[str, ...], str, tuple[str, ...]]] = set()
        self.mode = "text"
        self.calls_allowed = True
        # The list being read in "args" / "returns" mode.
        self.items: list[Item] = []
        self.dash_col = -1
        self.current: tuple[list[str], str | None, str] | None = None
        self.continuation: list[str] = []
        self.pending_blank = False
        self.preamble: list[str] = []

    # -- text ---------------------------------------------------------------------------------

    def flush(self) -> None:
        if self.buffer:
            self.blocks.extend(classify(self.buffer))
        self.buffer = []

    def add_call(self, call: Call, note: str, source: str) -> None:
        if call.key() not in self.seen:
            self.seen.add(call.key())
            self.doc.calls.append(call)
        if note:
            self.blocks.append(Paragraph([source.strip()]))

    # -- lists --------------------------------------------------------------------------------

    def close_item(self) -> None:
        if self.current is None:
            return
        names, default, first = self.current
        least = min((indent(ln) for ln in self.continuation if ln.strip()), default=0)
        lines = [first, *(ln[least:] if ln.strip() else "" for ln in self.continuation)]
        blocks = classify_groups(lines)
        if default is not None:
            if blocks and isinstance(blocks[0], Paragraph):
                blocks[0].lines.append(f"The default is {default}.")
            else:
                blocks.insert(0, Paragraph([f"The default is {default}."]))
        self.items.append(Item(names, blocks))
        self.current = None
        self.continuation = []

    def close_items(self) -> None:
        self.close_item()
        if self.preamble:
            self.blocks.extend(classify(self.preamble))
        if self.items:
            self.blocks.append(Items(self.items))
        self.items = []
        self.preamble = []
        self.mode = "text"
        self.dash_col = -1
        self.pending_blank = False

    def read_item_line(self, line: str) -> bool:
        """Consume ``line`` as part of a list; False when the list has ended."""
        if not line.strip():
            self.pending_blank = True
            return True
        match = ITEM.match(line)
        if match and (self.dash_col < 0 or abs(match.start("dash") - self.dash_col) <= 1):
            self.close_item()
            if self.dash_col < 0:
                self.dash_col = match.start("dash")
            names = [n for n in re.split(r"[\s,\[\]]+", match.group("names")) if n]
            self.current = (names, match.group("default"), match.group("text").strip())
            self.pending_blank = False
            return True
        if self.current is not None and indent(line) > self.dash_col:
            if self.pending_blank:
                self.continuation.append("")
            self.continuation.append(line)
            self.pending_blank = False
            return True
        if self.current is None and not self.items and len(self.preamble) < 3:
            self.preamble.append(line)
            return True
        return False

    # -- main loop ----------------------------------------------------------------------------

    def run(self) -> None:
        while self.i < len(self.queue):
            line = self.queue[self.i]
            self.i += 1
            if self.mode in ("args", "returns"):
                if self.read_item_line(line):
                    continue
                self.close_items()
            if self.mode == "usage" and self.read_usage(line):
                continue
            self.read_text(line)
        if self.mode in ("args", "returns"):
            self.close_items()
        self.flush()

    def read_usage(self, line: str) -> bool:
        """In a "Usage:" section: True when ``line`` was a call form or a blank line."""
        if not line.strip():
            return True
        call, note, nxt = parse_call(self.queue, self.i - 1, self.name)
        if call is not None:
            self.add_call(call, note, self.queue[self.i - 1])
            self.i = nxt
            return True
        self.mode = "text"
        if call_start(self.name).match(line):
            # A call form that is not a plain one: keep it, and what follows it, as an example.
            lines = [line.strip()]
            while self.i < len(self.queue) and self.queue[self.i].strip():
                lines.append(self.queue[self.i].strip())
                self.i += 1
            self.blocks.append(Example(lines))
            return True
        return False

    def read_text(self, line: str) -> None:
        if not line.strip():
            self.flush()
            return
        see = SEE_ALSO.match(line)
        if see:
            self.flush()
            text = see.group(1)
            while self.i < len(self.queue) and self.queue[self.i].strip():
                text += " " + self.queue[self.i].strip()
                self.i += 1
            names = [n.strip(".;:") for n in re.split(r"[\s,]+", text) if n.strip(".;:")]
            if names and all(n.isupper() for n in names):
                names = [n.lower() for n in names]
            self.doc.see_also.extend(names)
            return
        header = HEADER.match(line)
        if header:
            self.flush()
            word = header.group(1).lower()
            remainder = header.group(2)
            if word == "usage":
                self.mode = "usage"
                if remainder.strip():
                    self.queue.insert(self.i, remainder.strip())
                return
            self.blocks.append(Paragraph([header.group(1).capitalize() + ":"]))
            self.mode = "args" if word.startswith(("arg", "input", "param")) else "returns"
            self.calls_allowed = False
            if remainder.strip():
                column = len(line) - len(remainder)
                self.queue.insert(self.i, " " * column + remainder)
            return
        if EXAMPLE_HEADER.match(line):
            self.calls_allowed = False
        if self.calls_allowed and not line.strip().startswith(">>"):
            call, note, nxt = parse_call(self.queue, self.i - 1, self.name)
            if call is not None:
                self.flush()
                self.add_call(call, note, self.queue[self.i - 1])
                self.i = nxt
                return
        self.buffer.append(line)


def read_matlab(lines: list[str], name: str, fallback: Call | None) -> HelpDoc | None:
    """The :class:`HelpDoc` of the help lines of function ``name``.

    ``fallback`` is the call form of the ``function`` line, used when the help has none.
    Returns None when there is no help to convert.
    """
    text = [ln.expandtabs(8).rstrip() for ln in lines]
    while text and not text[0].strip():
        text.pop(0)
    while text and not text[-1].strip():
        text.pop()
    if not text:
        return None
    summary, rest = h1(text, name)
    reader = Reader(name, rest)
    reader.run()
    doc = reader.doc
    doc.summary = summary
    doc.blocks = merge_examples(reader.blocks)
    if not doc.calls and fallback is not None:
        doc.calls.append(fallback)
    if not doc.calls:
        return None
    lowercase_names(doc)
    return doc
