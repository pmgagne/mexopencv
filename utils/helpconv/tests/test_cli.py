from pathlib import Path

import pytest

from helpconv.cli import build_parser, main

SOURCE = "% F - Summary\n%\n% Usage: y = f(x)\n\nfunction y = f(x)\n  y = x;\nend\n"


def test_every_subcommand_has_valid_help() -> None:
    parser = build_parser()
    for command in ("m2texi", "texi2m", "live2pub", "pub2live"):
        with pytest.raises(SystemExit) as stop:
            parser.parse_args([command, "--help"])
        assert stop.value.code == 0


def test_in_place_conversion_and_exit_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "f.m"
    path.write_text(SOURCE, encoding="utf-8")
    assert main(["m2texi", "--in-place", "--quiet", str(path)]) == 0
    assert path.read_text(encoding="utf-8").startswith("## -*- texinfo -*-\n")
    # Already Texinfo: nothing to do.
    assert main(["m2texi", "--in-place", str(path)]) == 2
    assert "already Texinfo" in capsys.readouterr().err
    assert main(["m2texi", "--in-place", str(tmp_path / "missing.m")]) == 1


def test_docstring_option_prints_only_the_help(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "f.m"
    path.write_text(SOURCE, encoding="utf-8")
    assert main(["m2texi", "--docstring", str(path)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("-*- texinfo -*-\n@deftypefn  {} {@var{y} =} f (@var{x})\n")
    assert "function" not in out
    assert path.read_text(encoding="utf-8") == SOURCE


def test_recursive_folder(tmp_path: Path) -> None:
    (tmp_path / "+pkg").mkdir()
    (tmp_path / "+pkg" / "f.m").write_text(SOURCE, encoding="utf-8")
    (tmp_path / "g.m").write_text("% just a script\nx = 1;\n", encoding="utf-8")
    assert main(["m2texi", "--in-place", "--recursive", "--quiet", str(tmp_path)]) == 0
    assert (tmp_path / "g.m").read_text(encoding="utf-8") == "% just a script\nx = 1;\n"


def test_a_folder_without_recursive_holds_only_its_own_files(tmp_path: Path) -> None:
    (tmp_path / "+pkg").mkdir()
    (tmp_path / "+pkg" / "f.m").write_text(SOURCE, encoding="utf-8")
    (tmp_path / "h.m").write_text(SOURCE.replace("function y = f", "function y = h"), "utf-8")
    assert main(["m2texi", "--in-place", "--quiet", str(tmp_path)]) == 0
    assert (tmp_path / "h.m").read_text(encoding="utf-8").startswith("## -*- texinfo -*-")
    assert (tmp_path / "+pkg" / "f.m").read_text(encoding="utf-8") == SOURCE
