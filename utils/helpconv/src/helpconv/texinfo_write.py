"""Write a :class:`HelpDoc` as an Octave Texinfo docstring."""

from __future__ import annotations

import re

from helpconv.markdown import inline
from helpconv.model import Block, Call, Example, Heading, HelpDoc, Items, Paragraph

BULLET = re.compile(r"^(\s*)([-*])\s+(.*)$")
VARIADIC = {"varargin", "varargout", "..."}


def escape(text: str) -> str:
    """Escape the characters that Texinfo reads."""
    return text.replace("@", "@@").replace("{", "@{").replace("}", "@}")


def var(name: str) -> str:
    if name in VARIADIC:
        return "@dots{}"
    if name[:1] in "\"'":
        return f"@qcode{{{escape(name)}}}"
    if name[:1] == "[" and name[-1:] == "]" and name != "[]":
        # A vector of arguments: [top, bottom].
        return "[" + ", ".join(var(part.strip()) for part in name[1:-1].split(",")) + "]"
    if not re.fullmatch(r"[A-Za-z_]\w*", name):
        return escape(name)  # a literal such as [] or 1
    return f"@var{{{name}}}"


def call_line(call: Call) -> str:
    if not call.outputs:
        outputs = "{}"
    elif call.outputs == ["..."]:
        outputs = "{[@dots{}] =}"
    elif len(call.outputs) == 1:
        outputs = f"{{{var(call.outputs[0])} =}}"
    else:
        outputs = "{[" + ", ".join(var(o) for o in call.outputs) + "] =}"
    args = ", ".join(var(a) for a in call.args)
    return f"{outputs} {call.name} ({args})"


def sentence(text: str) -> str:
    text = text.strip()
    return text if not text or text[-1] in ".!?:" else text + "."


def text_lines(lines: list[str]) -> list[str]:
    """Prose lines, with the ``- item`` lines written as an ``@itemize`` list."""
    out: list[str] = []
    in_list = False
    marker_indent = 0
    blank_seen = False
    for line in lines:
        bullet = BULLET.match(line)
        if bullet:
            if not in_list:
                out.append("@itemize @bullet")
                in_list = True
            marker_indent = len(bullet.group(1))
            out.append("@item")
            out.append(escape(bullet.group(3)))
            blank_seen = False
        elif in_list and not line.strip():
            blank_seen = True
        elif in_list and not blank_seen and len(line) - len(line.lstrip()) >= marker_indent:
            out.append(escape(line.strip()))
        else:
            if in_list:
                out.append("@end itemize")
                in_list = False
            out.append(escape(line.strip()))
    if in_list:
        out.append("@end itemize")
    return out


def example_lines(lines: list[str]) -> list[str]:
    body = [escape(ln.rstrip()) for ln in lines]
    group = len(body) <= 20
    return [
        "@example",
        *(["@group"] if group else []),
        *body,
        *(["@end group"] if group else []),
        "@end example",
    ]


def render(doc: HelpDoc) -> list[str]:
    """The lines of the docstring, without comment marks."""
    out = ["-*- texinfo -*-"]
    for k, call in enumerate(doc.calls):
        out.append(("@deftypefn  {} " if k == 0 else "@deftypefnx {} ") + call_line(call))
    if doc.summary:
        summary = sentence(doc.summary)
        out.extend((inline(summary) if doc.markdown else escape(summary)).split("\n"))
    for block in doc.blocks:
        out.append("")
        out.extend(render_block(block))
    if doc.see_also:
        out.extend(["", "@seealso{" + ", ".join(doc.see_also) + "}"])
    out.append("@end deftypefn")
    return out


def render_block(block: Block) -> list[str]:
    if isinstance(block, Heading):
        return [f"@strong{{{inline(block.text)}}}"]
    if isinstance(block, Paragraph):
        if block.markdown:
            return inline("\n".join(block.lines)).split("\n")
        return text_lines(block.lines)
    if isinstance(block, Example):
        return example_lines(block.lines)
    return render_items(block)


def render_item_blocks(blocks: list[Block]) -> list[str]:
    out: list[str] = []
    for k, block in enumerate(blocks):
        if k:
            out.append("")
        out.extend(render_block(block))
    return out


def item_name(name: str, literal: bool = False) -> str:
    if name == "...":
        return "@dots{}"
    return f"@qcode{{{escape(name)}}}" if literal else f"@var{{{escape(name)}}}"


def render_items(block: Items) -> list[str]:
    out: list[str] = []
    if block.kind == "table":
        out.append("@table @asis")
        for item in block.items:
            out.append("@item " + ", ".join(item_name(n, block.literal) for n in item.names))
            out.extend(render_item_blocks(item.blocks))
        out.append("@end table")
    else:
        out.append("@itemize @bullet" if block.kind == "bullets" else "@enumerate")
        for item in block.items:
            out.append("@item")
            out.extend(render_item_blocks(item.blocks))
        out.append("@end itemize" if block.kind == "bullets" else "@end enumerate")
    return out
