from helpconv.matlab_read import read_matlab
from helpconv.model import Call, Example, Items, Paragraph

HELP = """\
CANNY - Canny edge detection

Function to perform Canny edge detection.

Usage: [gradient or] = canny(im, sigma)

Arguments:   im    - image to be processed
             sigma - standard deviation of the filter.
                     Optional, defaults to 1.

Returns:     gradient - edge strength image

To obtain a binary edge image one would do
 >> [gr or] = canny(im, sigma);

See also:  NONMAXSUP, HYSTHRESH
""".splitlines()


def test_reads_summary_calls_items_and_see_also() -> None:
    doc = read_matlab(HELP, "canny", None)
    assert doc is not None
    assert doc.summary == "Canny edge detection"
    assert doc.calls == [Call(["gradient", "or"], "canny", ["im", "sigma"])]
    assert doc.see_also == ["nonmaxsup", "hysthresh"]
    tables = [b for b in doc.blocks if isinstance(b, Items)]
    assert [[i.names for i in t.items] for t in tables] == [
        [["im"], ["sigma"]],
        [["gradient"]],
    ]
    sigma = tables[0].items[1]
    assert sigma.blocks == [
        Paragraph(["standard deviation of the filter.", "Optional, defaults to 1."])
    ]
    assert any(isinstance(b, Example) and ">> [gr or]" in b.lines[0] for b in doc.blocks)


def test_default_value_column_becomes_a_sentence() -> None:
    lines = [
        "F - Does things",
        "",
        "Arguments:",
        "   nscale    4    - Number of scales",
        "   mult      2.1  - Scaling factor",
    ]
    doc = read_matlab(lines, "f", Call([], "f", []))
    assert doc is not None
    table = next(b for b in doc.blocks if isinstance(b, Items))
    assert [i.names for i in table.items] == [["nscale"], ["mult"]]
    assert table.items[0].blocks[0].lines[-1] == "The default is 4."


def test_falls_back_on_the_function_line_when_the_help_has_no_call_form() -> None:
    doc = read_matlab(["G - Summary", "", "Some text."], "g", Call(["y"], "g", ["x"]))
    assert doc is not None
    assert doc.calls == [Call(["y"], "g", ["x"])]


def test_unparsable_usage_is_kept_as_an_example() -> None:
    lines = ["R - Summary", "", "Usage:", "[M, inliers] = r(x, a b, ...", "      c)", "", "Text."]
    doc = read_matlab(lines, "r", Call(["m"], "r", ["x"]))
    assert doc is not None
    assert doc.calls == [Call(["m"], "r", ["x"])]
    assert any(isinstance(b, Example) and "a b" in " ".join(b.lines) for b in doc.blocks)


def test_capitalised_names_are_lowercased() -> None:
    lines = ["FILT  Filter", "", "  Y = FILT(B, X)", "", "Arguments:", "  B - coefficients"]
    doc = read_matlab(lines, "filt", None)
    assert doc is not None
    assert doc.calls == [Call(["y"], "filt", ["b", "x"])]
    table = next(b for b in doc.blocks if isinstance(b, Items))
    assert table.items[0].names == ["b"]


def test_empty_help_gives_nothing() -> None:
    assert read_matlab(["", ""], "f", None) is None
