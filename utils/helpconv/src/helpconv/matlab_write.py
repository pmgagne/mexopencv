"""Write a :class:`HelpDoc` as MATLAB-style help text (an H1 line, call forms, plain text)."""

from __future__ import annotations

from helpconv.model import Block, Call, Example, Heading, HelpDoc, Item, Items, Paragraph

INDENT = "  "


def call_text(call: Call) -> str:
    args = ", ".join(call.args)
    if not call.outputs:
        left = ""
    elif call.outputs == ["..."]:
        left = "[...] = "
    elif len(call.outputs) == 1:
        left = f"{call.outputs[0]} = "
    else:
        left = "[" + ", ".join(call.outputs) + "] = "
    return f"{left}{call.name}({args})"


def block_lines(block: Block) -> list[str]:
    if isinstance(block, Heading):
        return [block.text + ":"]
    if isinstance(block, Paragraph):
        return list(block.lines)
    if isinstance(block, Example):
        return [(INDENT + ln) if ln else "" for ln in block.lines]
    return items_lines(block)


def body_lines(blocks: list[Block]) -> list[str]:
    out: list[str] = []
    for k, block in enumerate(blocks):
        if k:
            out.append("")
        out.extend(block_lines(block))
    return out


def items_lines(block: Items) -> list[str]:
    out: list[str] = []
    if block.kind == "table":
        width = max((len(", ".join(i.names)) for i in block.items), default=0)
        for item in block.items:
            out.extend(item_lines(item, ", ".join(item.names).ljust(width) + " - ", width + 3))
    else:
        for number, item in enumerate(block.items, start=1):
            marker = "* " if block.kind == "bullets" else f"{number}. "
            out.extend(item_lines(item, marker, len(marker)))
    return out


def item_lines(item: Item, first: str, width: int) -> list[str]:
    body = body_lines(item.blocks) or [""]
    out = [first + body[0]]
    out.extend((" " * width + ln) if ln else "" for ln in body[1:])
    return out


def render(doc: HelpDoc) -> list[str]:
    """The lines of the help block, without comment marks."""
    name = doc.calls[0].name if doc.calls else doc.name
    out = [f"{name.upper()}  {doc.summary}".rstrip()]
    out.extend(INDENT + call_text(call) for call in doc.calls)
    for block in doc.blocks:
        out.append("")
        out.extend((INDENT + ln) if ln else "" for ln in block_lines(block))
    if doc.see_also:
        out.extend(["", INDENT + "See also " + ", ".join(doc.see_also) + "."])
    return out
