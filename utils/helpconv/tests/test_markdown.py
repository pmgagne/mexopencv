"""The Markdown help of mexopencv: help stubs and function files."""

from pathlib import Path

import pytest

from helpconv.cli import main, qualified_name
from helpconv.convert import m_to_texi
from helpconv.markdown import inline
from helpconv.markdown_read import parse_blocks, read_markdown
from helpconv.model import Example, Heading, Items, Paragraph

STUB = """\
%RESIZE  Resizes an image
%
%     dst = cv.resize(src, dsize)
%     dst = cv.resize(..., 'OptionName',optionValue, ...)
%
% ## Input
% * __src__ input image.
% * __dsize__ output image size `[w,h]`.
%
% ## Options
% * __Interpolation__ interpolation method, default 'Linear'. One of:
%   * __Nearest__ a nearest-neighbor interpolation
%   * __Area__ resampling using pixel area relation. It may be a
%     preferred method for decimation.
%
% The function cv.resize resizes the image `src`. Call it as follows:
%
%     dst = cv.resize(src, [w,h])
%
% See also: cv.warpAffine, imresize
%
"""


def convert(text: str, name: str | None = None) -> list[str]:
    new_text, lines, reason = m_to_texi(text, name)
    assert new_text is not None, reason
    return lines


def test_inline_markup() -> None:
    assert (
        inline("use `a{1}` and **b** or __c__") == "use @code{a@{1@}} and @strong{b} or @strong{c}"
    )
    assert inline("an *italic* word, 2*x and y*3") == "an @emph{italic} word, 2*x and y*3"
    assert inline("[text](https://x.org/a,b)") == "@uref{https://x.org/a@comma{}b, text}"
    assert inline("a@b {c}") == "a@@b @{c@}"
    assert inline("A &#8660; B") == "A <=> B"
    assert inline("a ``x`y`` b") == "a @code{x`y} b"
    assert inline("**see `f`**") == "@strong{see @code{f}}"


def test_blocks_of_a_nested_list() -> None:
    blocks = parse_blocks(["* __a__ first", "  * __b__ nested", "  * __c__ more", "", "text"])
    assert isinstance(blocks[0], Items)
    outer = blocks[0].items[0]
    assert outer.names == ["a"]
    inner = outer.blocks[-1]
    assert isinstance(inner, Items)
    assert [item.names for item in inner.items] == [["b"], ["c"]]
    assert isinstance(blocks[1], Paragraph)


def test_a_list_with_a_plain_item_is_a_bullet_list() -> None:
    (items,) = parse_blocks(["* __a__ first", "* second"])
    assert isinstance(items, Items)
    assert items.kind == "bullets"
    assert all(not item.names for item in items.items)


def test_name_lists_and_wrapped_names() -> None:
    (items,) = parse_blocks(["* __a__, __b__,", "  __c__ text", "* __...__ more", "* __d__: x"])
    assert isinstance(items, Items)
    assert [item.names for item in items.items] == [["a", "b", "c"], ["..."], ["d"]]


def test_code_blocks_and_headings() -> None:
    blocks = parse_blocks(["# Title", "", "    x = 1", "", "    y = 2", "```xml", "<a/>", "```"])
    assert isinstance(blocks[0], Heading)
    assert isinstance(blocks[1], Example)
    assert blocks[1].lines == ["x = 1", "", "y = 2"]
    assert isinstance(blocks[2], Example)
    assert blocks[2].lines == ["<a/>"]


def test_numbered_list() -> None:
    (items,) = parse_blocks(["1. one", "2. two"])
    assert isinstance(items, Items)
    assert items.kind == "numbers"
    assert len(items.items) == 2


def test_the_stub_becomes_a_docstring() -> None:
    lines = convert(STUB)
    assert lines[:4] == [
        "-*- texinfo -*-",
        "@deftypefn  {} {@var{dst} =} cv.resize (@var{src}, @var{dsize})",
        "@deftypefnx {} {@var{dst} =} cv.resize "
        "(@dots{}, @qcode{'OptionName'}, @var{optionValue}, @dots{})",
        "Resizes an image.",
    ]
    text = "\n".join(lines)
    assert "@item @var{dsize}\noutput image size @code{[w,h]}." in text
    assert "@item @qcode{Nearest}\na nearest-neighbor interpolation" in text
    assert text.count("@table @asis") == 3  # Input, Options and the nested list
    assert "@strong{Options}" in text
    assert "@item @qcode{Interpolation}" in text  # an option name is not a variable
    assert "@example\n@group\ndst = cv.resize(src, [w,h])\n@end group\n@end example" in text
    assert lines[-2:] == ["@seealso{cv.warpAffine, imresize}", "@end deftypefn"]


def test_every_line_of_the_stub_is_replaced_with_percent_comments() -> None:
    new_text, _, _ = m_to_texi(STUB)
    assert new_text is not None
    assert new_text.startswith("% -*- texinfo -*-\n% @deftypefn  {} {@var{dst} =} cv.resize")
    assert all(line.startswith("%") for line in new_text.splitlines())


def test_calls_may_be_indented_by_three_spaces_and_have_outputs_in_brackets() -> None:
    text = "%F  Summary\n%\n%    [a, ~] = cv.f(x, [p, q])\n%    [...] = cv.f(..., 'Opt', v)\n"
    lines = convert(text, "cv.f")
    assert lines[1] == "@deftypefn  {} {[@var{a}, ~] =} cv.f (@var{x}, [@var{p}, @var{q}])"
    assert lines[2] == "@deftypefnx {} {[@dots{}] =} cv.f (@dots{}, @qcode{'Opt'}, @var{v})"


def test_the_name_is_read_from_the_call_forms() -> None:
    doc = read_markdown(["F  Summary", "", "    y = cv.F(x)"], None, None)
    assert doc is not None
    assert doc.calls[0].name == "cv.F"
    assert read_markdown(["F  Summary", "", "text only"], None, None) is None


def test_a_function_file_keeps_its_code() -> None:
    text = (
        "function y = f(x)\n%F  Summary\n%\n%    y = cv.f(x)\n%\n"
        "% ## Input\n% * __x__ Text with `x`.\n\n  y = x;\n"
    )
    new_text, _, _ = m_to_texi(text, "cv.f")
    assert new_text is not None
    assert new_text.endswith("\n\n  y = x;\n")
    assert new_text.startswith("function y = f(x)\n% -*- texinfo -*-\n")


def test_class_files_are_left_alone() -> None:
    new_text, _, reason = m_to_texi("classdef C\n    %C  Summary\n    %\n    % * __a__ b\nend\n")
    assert new_text is None
    assert reason == "class files are not converted"


def test_plain_dialect_still_needs_a_function_line() -> None:
    new_text, _, reason = m_to_texi("% F - Summary\n%\n% Usage: y = f(x)\n", dialect="plain")
    assert new_text is None
    assert reason == "not a function file"


def test_qualified_name_comes_from_the_package_folders(tmp_path: Path) -> None:
    assert qualified_name(tmp_path / "+cv" / "resize.m") == "cv.resize"
    assert qualified_name(tmp_path / "resize.m") is None


def test_cli_converts_a_stub_in_a_package_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "+cv"
    folder.mkdir()
    path = folder / "resize.m"
    path.write_text(STUB, encoding="utf-8")
    assert main(["m2texi", "--in-place", "--quiet", str(path)]) == 0
    assert path.read_text(encoding="utf-8").startswith("% -*- texinfo -*-\n")
    assert main(["m2texi", "--in-place", str(path)]) == 2
    assert "already Texinfo" in capsys.readouterr().err


def test_input_and_output_names_are_variables_and_nested_names_literal() -> None:
    doc = read_markdown(
        ["F  S", "", "    y = cv.f(x)", "", "## Input", "* __x__ a struct with", "  * __field__ f"],
        "cv.f",
        None,
    )
    assert doc is not None
    heading, items = doc.blocks
    assert isinstance(heading, Heading)
    assert isinstance(items, Items)
    assert not items.literal
    inner = items.items[0].blocks[-1]
    assert isinstance(inner, Items)
    assert inner.literal
