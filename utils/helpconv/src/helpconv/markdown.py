"""The inline Markdown of mexopencv's help text, written as Texinfo."""

from __future__ import annotations

import re

ENTITIES = {8660: "<=>"}
ENTITY = re.compile(r"&#(\d+);")
TOKEN = re.compile(
    r"(?P<ticks>`+)(?P<code>.+?)(?P=ticks)"
    r"|!\[(?P<alt>[^\]]*)\]\((?P<image>[^)\s]+)\)"
    r"|\[(?P<label>[^\]]+)\]\((?P<url>[^)\s]+)\)"
    r"|(?<![\w*])(?P<mark>__|\*\*)(?=\S)(?P<strong>.+?)(?<=\S)(?P=mark)(?![\w*])"
    r"|(?<![\w*])\*(?=[^\s*])(?P<emph>[^*\n]+?)(?<=[^\s*])\*(?![\w*])",
    re.DOTALL,
)


def escape(text: str) -> str:
    """Escape the characters that Texinfo reads."""
    return text.replace("@", "@@").replace("{", "@{").replace("}", "@}")


def entity(match: re.Match[str]) -> str:
    number = int(match.group(1))
    return ENTITIES.get(number, chr(number))


def uref(url: str, label: str) -> str:
    # The comma separates the arguments of @uref.
    url = escape(url).replace(",", "@comma{}")
    return f"@uref{{{url}, {label}}}" if label else f"@uref{{{url}}}"


def plain(text: str) -> str:
    """Text without markup: entities are read and Texinfo characters escaped."""
    return escape(ENTITY.sub(entity, text))


def inline(text: str) -> str:
    """Convert ``text`` (which may span lines) from Markdown inline markup to Texinfo.

    Code spans become ``@code``, ``**x**`` and ``__x__`` become ``@strong``, ``*x*`` becomes
    ``@emph``, links become ``@uref``. Everything else is escaped.
    """
    out: list[str] = []
    position = 0
    for match in TOKEN.finditer(text):
        out.append(plain(text[position : match.start()]))
        position = match.end()
        if match.group("code") is not None:
            code = match.group("code")
            if len(match.group("ticks")) > 1:
                code = code.strip()
            out.append(f"@code{{{escape(code)}}}")
        elif match.group("image") is not None:
            out.append(uref(match.group("image"), plain(match.group("alt"))))
        elif match.group("url") is not None:
            out.append(uref(match.group("url"), inline(match.group("label"))))
        elif match.group("strong") is not None:
            out.append(f"@strong{{{inline(match.group('strong'))}}}")
        else:
            out.append(f"@emph{{{inline(match.group('emph'))}}}")
    out.append(plain(text[position:]))
    return "".join(out)
