"""Texinfo -> MATLAB help -> Texinfo keeps the call forms and the see-also names."""

from helpconv.convert import m_to_texi, texi_to_m

SOURCE = (
    "## -*- texinfo -*-\n## @deftypefn {} {@var{y} =} f (@var{x})\n## Return @var{x}.\n"
    "## @seealso{g, h}\n## @end deftypefn\n\nfunction y = f (x)\n  y = x;\nendfunction\n"
)


def test_the_result_can_be_converted_back_to_texinfo() -> None:
    as_matlab, _, _ = texi_to_m(SOURCE)
    assert as_matlab is not None
    again, lines, _ = m_to_texi(as_matlab)
    assert again is not None
    assert lines[1] == "@deftypefn  {} {@var{y} =} f (@var{x})"
    assert lines[-2] == "@seealso{g, h}"
