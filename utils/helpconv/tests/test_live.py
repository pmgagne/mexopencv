from helpconv.live import inline_to_markdown, inline_to_publish, live_to_publish, publish_to_live

LIVE = """\
%[text] # Title
%[text] A **bold** and *italic* word, `code`, [link](https://x.org) and $a_b$.
%[text] - one
%[text] - two
%[text]
x = 1
m = mean(x) %[output:2f1a9c00]

%[appendix]{"version":"1.0"}
%---
%[output:2f1a9c00]
%   data: {}
"""


def test_inline_markup_both_ways() -> None:
    publish = inline_to_publish("A **bold** and *italic* word, `code`, [t](https://x.org), $a_b$.")
    assert publish == "A *bold* and _italic_ word, |code|, <https://x.org t>, $a_b$."
    assert inline_to_markdown(publish) == (
        "A **bold** and *italic* word, `code`, [t](https://x.org), $a_b$."
    )


def test_live_to_publish() -> None:
    text, warnings = live_to_publish(LIVE)
    assert warnings == []
    assert text.splitlines() == [
        "%% Title",
        "% A *bold* and _italic_ word, |code|, <https://x.org link> and $a_b$.",
        "%",
        "% * one",
        "% * two",
        "%",
        "",
        "x = 1",
        "m = mean(x)",
    ]


def test_other_markers_are_dropped_with_a_warning() -> None:
    text, warnings = live_to_publish("%[text:tableOfContents]{}\nx = 1\n")
    assert "tableOfContents" not in text
    assert len(warnings) == 1


def test_publish_to_live_round_trip_of_the_text() -> None:
    publish, _ = live_to_publish(LIVE)
    live, _ = publish_to_live(publish)
    assert live.splitlines()[:7] == [
        "%[text] # Title",
        "%[text] A **bold** and *italic* word, `code`, [link](https://x.org) and $a_b$.",
        "%[text]",
        "%[text] - one",
        "%[text] - two",
        "",
        "x = 1",
    ]
