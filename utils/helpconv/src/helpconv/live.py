"""Live-code ``.m`` files (``%[text]`` Markdown) to publish markup, and the way back.

Publish markup is what Octave's ``publish`` and MATLAB's ``publish`` read: ``%%`` cells,
``*bold*``, ``_italic_``, ``|monospaced|``, ``* `` and ``# `` lists, ``<url label>`` links,
``<<image>>`` images and ``$...$`` LaTeX. The live-code appendix (``%[appendix]`` and what
follows) is dropped when going to publish markup: its format is not documented here, so the way
back writes the text and the code only.
"""

from __future__ import annotations

import re

TEXT_LINE = re.compile(r"^\s*%\[text\](?: ?(.*))?$")
OTHER_MARKER_LINE = re.compile(r"^\s*%\[(?!appendix)[a-z]+(?::[^\]]*)?\]")
TRAILING_MARKER = re.compile(r"\s*%\[[a-z]+(?::[^\]]*)?\](?:\{.*\})?\s*$")
HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*$")
BULLET = re.compile(r"^(\s*)[-*+]\s+(.*)$")
NUMBER = re.compile(r"^(\s*)\d+[.)]\s+(.*)$")
MATH = re.compile(r"\$\$.+?\$\$|\$[^$\n]+\$")
CODE = re.compile(r"`([^`]+)`")
LINK = re.compile(r"(?<!!)\[([^\]]*)\]\(([^)\s]+)\)")
IMAGE_LINE = re.compile(r"^\s*!\[[^\]]*\]\(([^)\s]+)\)\s*$")


def protect(text: str, pattern: re.Pattern[str], store: list[str]) -> str:
    def keep(match: re.Match[str]) -> str:
        store.append(match.group(0))
        return f"\x00{len(store) - 1}\x00"

    return pattern.sub(keep, text)


def restore(text: str, store: list[str]) -> str:
    return re.sub(r"\x00(\d+)\x00", lambda m: store[int(m.group(1))], text)


def inline_to_publish(text: str) -> str:
    """Markdown inline markup to publish markup."""
    store: list[str] = []
    text = protect(text, MATH, store)
    codes: list[str] = []
    text = CODE.sub(lambda m: (codes.append(m.group(1)), f"\x01{len(codes) - 1}\x01")[1], text)
    text = LINK.sub(
        lambda m: f"<{m.group(2)} {m.group(1)}>" if m.group(1) else f"<{m.group(2)}>", text
    )
    text = re.sub(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1", "\x02\\2\x03", text)
    text = re.sub(r"(?<![\w*])\*(?=\S)(.+?)(?<=\S)\*(?![\w*])", r"_\1_", text)
    text = text.replace("\x02", "*").replace("\x03", "*")
    text = re.sub(r"\x01(\d+)\x01", lambda m: f"|{codes[int(m.group(1))]}|", text)
    return restore(text, store)


def inline_to_markdown(text: str) -> str:
    """Publish inline markup to Markdown."""
    store: list[str] = []
    text = protect(text, MATH, store)
    text = re.sub(r"<<([^>]+)>>", r"![](\1)", text)
    text = re.sub(r"<((?:https?|ftp|file)://\S+|matlab:\S+)(?: ([^>]+))?>", _link, text)
    text = re.sub(r"(?<![\w*])\*(?=\S)(.+?)(?<=\S)\*(?![\w*])", "\x02\\1\x03", text)
    text = re.sub(r"(?<![\w])_(?=\S)(.+?)(?<=\S)_(?![\w])", r"*\1*", text)
    text = re.sub(r"\|([^|\s][^|]*)\|", r"`\1`", text)
    text = text.replace("\x02", "**").replace("\x03", "**")
    return restore(text, store)


def _link(match: re.Match[str]) -> str:
    url, label = match.group(1), match.group(2)
    return f"[{label}]({url})" if label else f"<{url}>"


def live_to_publish(text: str) -> tuple[str, list[str]]:
    """Convert the text of a live-code file; returns the new text and warnings."""
    warnings: list[str] = []
    eol = "\r\n" if "\r\n" in text else "\n"
    out: list[str] = []
    in_text = False
    in_list = False

    def start_list() -> None:
        # Octave's publish reads a list only after a blank comment line.
        nonlocal in_list
        if not in_list and out and out[-1] != "%":
            out.append("%")
        in_list = True

    def end_list() -> None:
        nonlocal in_list
        if in_list:
            out.append("%")
            in_list = False

    for number, line in enumerate(text.splitlines(), start=1):
        if line.strip().startswith("%[appendix]"):
            break
        match = TEXT_LINE.match(line)
        if match:
            content = match.group(1) or ""
            heading = HEADING.match(content)
            image = IMAGE_LINE.match(content)
            bullet = BULLET.match(content)
            numbered = NUMBER.match(content)
            if heading:
                end_list()
                if out and out[-1].strip():
                    out.append("")
                out.append("%% " + inline_to_publish(heading.group(2)))
            else:
                if not in_text:
                    if out and out[-1].strip():
                        out.append("")
                    out.append("%%")
                if image:
                    end_list()
                    out.append(f"% <<{image.group(1)}>>")
                elif bullet:
                    start_list()
                    out.append("% * " + inline_to_publish(bullet.group(2)))
                elif numbered:
                    start_list()
                    out.append("% # " + inline_to_publish(numbered.group(2)))
                elif not content.strip():
                    if in_list:
                        end_list()
                    else:
                        out.append("%")
                else:
                    if in_list and not content.startswith(" "):
                        end_list()
                    out.append("% " + inline_to_publish(content))
            in_text = True
            continue
        if OTHER_MARKER_LINE.match(line):
            warnings.append(f"line {number}: dropped the marker {line.strip()}")
            continue
        end_list()
        if in_text and line.strip():
            out.append("")
        in_text = False if line.strip() else in_text
        out.append(TRAILING_MARKER.sub("", line))
    end_list()
    while out and not out[-1].strip():
        out.pop()
    return eol.join(out) + eol, warnings


def publish_to_live(text: str) -> tuple[str, list[str]]:
    """Convert a script with publish markup to live-code text (no appendix is written)."""
    eol = "\r\n" if "\r\n" in text else "\n"
    out: list[str] = []
    lines = text.splitlines()
    i = 0
    number = 0
    while i < len(lines):
        line = lines[i]
        cell = re.match(r"^\s*%%\s?(.*)$", line)
        if not cell:
            out.append(line)
            i += 1
            continue
        title = cell.group(1).strip()
        if title:
            out.append("%[text] # " + inline_to_markdown(title))
        i += 1
        while i < len(lines) and re.match(r"^\s*%(?!%)", lines[i]):
            content = re.sub(r"^\s*% ?", "", lines[i])
            if re.match(r"^\s*\* ", content):
                content = "- " + re.sub(r"^\s*\* ", "", content)
            elif re.match(r"^\s*# ", content):
                number += 1
                content = f"{number}. " + re.sub(r"^\s*# ", "", content)
            else:
                number = 0
                image = re.fullmatch(r"\s*<<([^>]+)>>\s*", content)
                content = f"![]({image.group(1)})" if image else content
            out.append(("%[text] " + inline_to_markdown(content)) if content.strip() else "%[text]")
            i += 1
        while out and out[-1] == "%[text]":
            out.pop()
        number = 0
    return eol.join(out) + eol, []
