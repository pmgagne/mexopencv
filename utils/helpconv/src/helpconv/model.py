"""The neutral model between the help formats."""

from __future__ import annotations

from dataclasses import dataclass, field


class ConvertError(Exception):
    """A document cannot be read or written in the requested format."""


@dataclass
class Call:
    """One way to call a function: ``[outputs] = name (args)``."""

    outputs: list[str]
    name: str
    args: list[str]

    def key(self) -> tuple[tuple[str, ...], str, tuple[str, ...]]:
        return (tuple(self.outputs), self.name, tuple(self.args))


@dataclass
class Paragraph:
    """Prose. With ``markdown`` the lines hold Markdown inline markup (code spans, links...)."""

    lines: list[str]
    markdown: bool = False


@dataclass
class Heading:
    """A section title, such as ``Input``."""

    text: str


@dataclass
class Example:
    lines: list[str]


@dataclass
class Item:
    """A list item: its names (for a table) and its text, as paragraphs and examples."""

    names: list[str]
    blocks: list[Block]


@dataclass
class Items:
    """A list: ``table`` (name and description), ``bullets`` or ``numbers``."""

    items: list[Item]
    kind: str = "table"
    literal: bool = False  # the names are written as they are (options, values), not variables


Block = Paragraph | Example | Items | Heading


@dataclass
class HelpDoc:
    name: str
    summary: str = ""
    calls: list[Call] = field(default_factory=list)
    blocks: list[Block] = field(default_factory=list)
    see_also: list[str] = field(default_factory=list)
    markdown: bool = False  # the summary holds Markdown inline markup
