from helpconv.convert import m_to_texi, texi_to_m
from helpconv.mfile import MFile, find_help, signature

KOVESI = """\
% F - Summary
%
% Usage: y = f(x)

% Copyright (c) 2020 Someone

function y = f(x)
  y = x;
end
"""

MATHWORKS = """\
function [a, b] = g(x, ...
                    y)
% G  Summary of g
%   [A, B] = G(X, Y) does things.

  a = x; b = y;
end
"""


def test_help_before_the_declaration_skips_the_copyright_block() -> None:
    block = find_help(MFile.parse(KOVESI))
    assert block is not None
    assert block.placement == "before"
    assert block.text[0] == "F - Summary"


def test_help_after_the_declaration_and_a_continued_signature() -> None:
    mfile = MFile.parse(MATHWORKS)
    block = find_help(mfile)
    assert block is not None
    assert block.placement == "after"
    assert block.text[0] == "G  Summary of g"
    call = signature(mfile)
    assert call is not None
    assert (call.outputs, call.name, call.args) == (["a", "b"], "g", ["x", "y"])


def test_only_the_help_block_changes_and_line_endings_are_kept() -> None:
    text = KOVESI.replace("\n", "\r\n")
    new_text, _, _ = m_to_texi(text)
    assert new_text is not None
    assert "\n" not in new_text.replace("\r\n", "")
    assert new_text.endswith("function y = f(x)\r\n  y = x;\r\nend\r\n")
    assert "% Copyright (c) 2020 Someone" in new_text
    assert new_text.startswith("## -*- texinfo -*-\r\n")


def test_an_unterminated_last_line_stays_unterminated() -> None:
    new_text, _, _ = m_to_texi(KOVESI.rstrip("\n"))
    assert new_text is not None
    assert not new_text.endswith("\n")


def test_texinfo_help_is_left_alone() -> None:
    new_text, _, reason = m_to_texi(
        "## -*- texinfo -*-\n## @deftypefn {} {} f ()\n## x\n"
        "## @end deftypefn\n\nfunction f ()\nend\n"
    )
    assert new_text is None
    assert "already Texinfo" in reason


def test_a_script_is_left_alone() -> None:
    new_text, _, reason = m_to_texi("% Just a script\nx = 1;\n")
    assert new_text is None
    assert reason == "the help text has no content to convert"


def test_texi_to_m_moves_the_help_after_the_declaration() -> None:
    source = (
        "## -*- texinfo -*-\n## @deftypefn {} {@var{y} =} f (@var{x})\n"
        "## Return @var{x}.\n## @seealso{g}\n## @end deftypefn\n\n"
        "function y = f (x)\n  y = x;\nendfunction\n"
    )
    new_text, _, _ = texi_to_m(source, "after")
    assert new_text == (
        "function y = f (x)\n% F  Return x\n%   y = f(x)\n%\n%   See also g.\n"
        "  y = x;\nendfunction\n"
    )


def test_a_comment_after_the_moved_help_does_not_join_it() -> None:
    source = (
        "## -*- texinfo -*-\n## @deftypefn {} {} f ()\n## Do it.\n## @end deftypefn\n\n"
        "function f ()\n  ## An implementation note.\n  x = 1;\nendfunction\n"
    )
    new_text, _, _ = texi_to_m(source, "after")
    assert new_text is not None
    assert "%   f()\n\n  ## An implementation note." in new_text
