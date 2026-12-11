import pytest

from helpconv.model import Call, ConvertError, Example, HelpDoc, Item, Items, Paragraph
from helpconv.texinfo_read import read_texinfo
from helpconv.texinfo_write import escape, render


def doc() -> HelpDoc:
    return HelpDoc(
        name="f",
        summary="Return the frob of x",
        calls=[Call(["y", "info"], "f", ["x", "..."]), Call(["y"], "f", ["x"])],
        blocks=[
            Paragraph(["A line with @ and {braces}.", "- one", "- two"]),
            Items([Item(["x"], [Paragraph(["The input."]), Example(["f (1)"])])]),
            Example(["f (1, 2)", "  ans = 3"]),
        ],
        see_also=["g", "h"],
    )


def test_render_makes_a_docstring() -> None:
    lines = render(doc())
    assert lines[0] == "-*- texinfo -*-"
    assert lines[1] == "@deftypefn  {} {[@var{y}, @var{info}] =} f (@var{x}, @dots{})"
    assert lines[2] == "@deftypefnx {} {@var{y} =} f (@var{x})"
    assert lines[3] == "Return the frob of x."
    assert "A line with @@ and @{braces@}." in lines
    assert "@itemize @bullet" in lines
    assert "@item @var{x}" in lines
    assert lines[-2] == "@seealso{g, h}"
    assert lines[-1] == "@end deftypefn"


def test_escape() -> None:
    assert escape("a@b {c}") == "a@@b @{c@}"


def test_read_texinfo_back() -> None:
    back = read_texinfo(render(doc()))
    assert back.calls == doc().calls
    assert back.calls[0] == Call(["y", "info"], "f", ["x", "..."])
    assert back.summary == "Return the frob of x"
    assert back.see_also == ["g", "h"]
    table = next(b for b in back.blocks if isinstance(b, Items) and b.kind == "table")
    assert table.items[0].names == ["x"]
    assert any(isinstance(b, Example) for b in table.items[0].blocks)


def test_inline_commands_become_plain_text() -> None:
    lines = [
        "@deftypefn {} {} f ()",
        "Summary.",
        "",
        'Use @var{x} and @code{f (1)}, @qcode{"on"}@dots{} @xresult{} 3 @@ @{@}.',
        "@end deftypefn",
    ]
    parsed = read_texinfo(lines)
    assert parsed.summary == "Summary"
    assert parsed.blocks == [Paragraph(['Use x and f (1), "on"... => 3 @ {}.'])]


def test_unknown_command_is_an_error_naming_the_line() -> None:
    with pytest.raises(ConvertError, match="line 2.*@frobnicate"):
        read_texinfo(["@deftypefn {} {} f ()", "Some @frobnicate{x}.", "@end deftypefn"])


def test_tex_blocks_are_skipped_and_ifnottex_kept() -> None:
    lines = [
        "@deftypefn {} {} f ()",
        "Summary.",
        "",
        "@tex",
        "$$ x $$",
        "@end tex",
        "@ifnottex",
        "x",
        "@end ifnottex",
        "@end deftypefn",
    ]
    parsed = read_texinfo(lines)
    flat = [ln for b in parsed.blocks if isinstance(b, Paragraph) for ln in b.lines]
    assert flat == ["x"]
