"""CLI surface tests. Pinned to user-visible behavior: exit codes and
stderr lines, not internal call shapes."""

from __future__ import annotations

import pytest

from pop_lifter.cli import main


def test_missing_explicit_file_reports_and_exits_nonzero(tmp_path, capsys):
    # `--source-root` points at a directory that *has* the expected layout
    # so the CLI gets past its directory check and then validates the
    # explicit file arguments.
    src = tmp_path / "01 POP Source" / "Source"
    src.mkdir(parents=True)
    bogus = tmp_path / "does_not_exist.S"

    rc = main(["--source-root", str(tmp_path), "parse", str(bogus)])

    assert rc == 2
    err = capsys.readouterr().err
    assert "input file not found" in err
    assert str(bogus) in err


def test_partial_missing_files_reports_all_and_exits_nonzero(tmp_path, capsys):
    src = tmp_path / "01 POP Source" / "Source"
    src.mkdir(parents=True)
    real = tmp_path / "real.S"
    real.write_text("FOO = 1\n")
    bogus = tmp_path / "missing.S"

    rc = main(["--source-root", str(tmp_path), "parse", str(real), str(bogus)])

    # Even though one file exists, the CLI should refuse the run and
    # surface every missing file rather than silently lifting a partial
    # set.
    assert rc == 2
    err = capsys.readouterr().err
    assert str(bogus) in err


@pytest.mark.parametrize(
    "command",
    ["lift", "struct", "reloop", "fold", "match", "loops", "temps", "emit", "smc"],
)
def test_pass_commands_share_routing_output_and_errors(command, tmp_path, capsys):
    src = tmp_path / "01 POP Source" / "Source"
    src.mkdir(parents=True)
    (src / "A.S").write_text("one lda #1\n rts\n")
    (src / "B.S").write_text("two lda #2\n rts\n")
    out = tmp_path / "sub" / "dump"
    base = ["--source-root", str(tmp_path), command, "A.S", "B.S", "--entry", "two"]

    # Each entry is found in whichever file defines it.
    assert main([*base, "--entry", "one", "--out", str(out)]) == 0
    assert capsys.readouterr().out.startswith(f"wrote {out} (2 routines")
    dump = out.read_text()
    assert "one" in dump and "two" in dump

    # An entry no file defines, and a file that doesn't exist.
    assert main([*base, "--entry", "nope"]) == 1
    assert "entries not found in any input file: ['nope']" in capsys.readouterr().err
    assert main(["--source-root", str(tmp_path), command, "C.S", "--entry", "one"]) == 2
    assert "input file not found: C.S" in capsys.readouterr().err
