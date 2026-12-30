"""Regen test for the checked-in pass-0 / pass-1 artifacts under `ir/`.

The lifter writes its intermediate output to disk so reviewers can
inspect (and diff) the generated AST and IR1 dumps directly. This test
re-generates the artifacts in-memory and asserts they match the
committed bytes — any drift between the lifter and the snapshot fails
CI, with a clear hint on how to regenerate.
"""

from __future__ import annotations

from pathlib import Path

from pop_lifter import ir1 as ir1_mod
from pop_lifter.pass0_parse import parse_files
from pop_lifter.pass1_lift import discover_entries, lift_file

REPO_ROOT = Path(__file__).resolve().parents[3]
IR_PASS0 = REPO_ROOT / "ir" / "pass0" / "equates.json"
IR_PILOT = REPO_ROOT / "ir" / "pilot" / "auto_combat.ir1"
IR_PILOT_RNDP = REPO_ROOT / "ir" / "pilot" / "rndp.ir1"
IR_PILOT_CHECKFLOOR = REPO_ROOT / "ir" / "pilot" / "checkfloor.ir1"
IR_PILOT_CHECKFLOOR_IR2 = REPO_ROOT / "ir" / "pilot" / "checkfloor.ir2"
IR_PILOT_CHECKFLOOR_IR3 = REPO_ROOT / "ir" / "pilot" / "checkfloor.ir3"
IR_PILOT_CHGSHADPOSN_IR3 = REPO_ROOT / "ir" / "pilot" / "chgshadposn.ir3"
IR_PILOT_CHGSHADPOSN_PASS3 = REPO_ROOT / "ir" / "pilot" / "chgshadposn.pass3.ir3"
IR_PILOT_CUP_PASS3 = REPO_ROOT / "ir" / "pilot" / "cup.pass3.ir3"
IR_PILOT_CUP_RS = REPO_ROOT / "ir" / "pilot" / "cup.rs"
IR_PILOT_CHGSHADPOSN_RS = REPO_ROOT / "ir" / "pilot" / "chgshadposn.rs"
IR_PILOT_CMPSPACE_MATCH = REPO_ROOT / "ir" / "pilot" / "cmpspace.match.ir3"
IR_PILOT_FASTBLACK_SMC = REPO_ROOT / "ir" / "pilot" / "fastblack.smc.ir1"
IR_PILOT_CHGSHADPOSN_LOOPS = REPO_ROOT / "ir" / "pilot" / "chgshadposn.loops.ir3"
IR_PILOT_PAUSE_LOOPS = REPO_ROOT / "ir" / "pilot" / "pause.loops.ir3"
IR_RAW = REPO_ROOT / "ir" / "raw"
IR_RAW_RS = REPO_ROOT / "ir" / "raw-rs"

PILOT_ENTRIES = [
    "DoStrike", "DoBlock", "DoTurn",
    "DoStandup", "DoEngarde", "DoRelBtn", "DoRelease",
]


def _regen_equates_json(source_dir: Path) -> str:
    ast = parse_files(
        [source_dir / "EQ.S", source_dir / "GAMEEQ.S"],
        search_paths=[source_dir],
    )
    return ast.to_json() + "\n"


def _regen_auto_combat(source_dir: Path) -> str:
    ast = parse_files(
        [source_dir / "EQ.S", source_dir / "GAMEEQ.S", source_dir / "AUTO.S"],
        search_paths=[source_dir],
    )
    file_ast = next(f for f in ast.files if Path(f.path).name == "AUTO.S")
    report = lift_file(file_ast, ast.symbols(), PILOT_ENTRIES)
    return ir1_mod.format_module(report.module)


def test_pass0_equates_artifact_matches(source_dir):
    if not IR_PASS0.exists():
        # If the artifact is missing entirely, point the reviewer at the
        # regen command rather than emitting a generic failure.
        raise AssertionError(
            f"missing artifact {IR_PASS0}. regenerate with:\n"
            f"  pop-lifter dump-ast --out {IR_PASS0.relative_to(REPO_ROOT)}"
        )
    expected = IR_PASS0.read_text(encoding="utf-8")
    actual = _regen_equates_json(source_dir)
    assert actual == expected, (
        f"{IR_PASS0.relative_to(REPO_ROOT)} is stale. regenerate with:\n"
        f"  pop-lifter dump-ast --out {IR_PASS0.relative_to(REPO_ROOT)}"
    )


def test_pass1_pilot_artifact_matches(source_dir):
    if not IR_PILOT.exists():
        raise AssertionError(
            f"missing artifact {IR_PILOT}. regenerate with:\n"
            f"  pop-lifter lift AUTO.S "
            f"{' '.join('--entry ' + e for e in PILOT_ENTRIES)} "
            f"--out {IR_PILOT.relative_to(REPO_ROOT)}"
        )
    expected = IR_PILOT.read_text(encoding="utf-8")
    actual = _regen_auto_combat(source_dir)
    assert actual == expected, (
        f"{IR_PILOT.relative_to(REPO_ROOT)} is stale. regenerate with:\n"
        f"  pop-lifter lift AUTO.S "
        f"{' '.join('--entry ' + e for e in PILOT_ENTRIES)} "
        f"--out {IR_PILOT.relative_to(REPO_ROOT)}"
    )


def _regen_rndp_pilot(source_dir: Path) -> str:
    """Reproduce `pop-lifter lift AUTO.S GRAFIX.S --entry rndp --entry RND`.

    Builds the cross-module rndp/RND dump as a concatenation of the two
    module dumps separated by a single blank line, matching what the
    CLI writes.
    """
    ast = parse_files(
        [
            source_dir / "EQ.S",
            source_dir / "GAMEEQ.S",
            source_dir / "AUTO.S",
            source_dir / "GRAFIX.S",
        ],
        search_paths=[source_dir],
    )
    auto = next(f for f in ast.files if Path(f.path).name == "AUTO.S")
    grafix = next(f for f in ast.files if Path(f.path).name == "GRAFIX.S")
    m_auto = lift_file(auto, ast.symbols(), ["rndp"]).module
    m_grafix = lift_file(grafix, ast.symbols(), ["RND"]).module
    return "\n".join([
        ir1_mod.format_module(m_auto),
        ir1_mod.format_module(m_grafix),
    ])


def test_pass1_rndp_pilot_artifact_matches(source_dir):
    if not IR_PILOT_RNDP.exists():
        raise AssertionError(
            f"missing artifact {IR_PILOT_RNDP}. regenerate with:\n"
            f"  pop-lifter lift AUTO.S GRAFIX.S --entry rndp --entry RND "
            f"--out {IR_PILOT_RNDP.relative_to(REPO_ROOT)}"
        )
    expected = IR_PILOT_RNDP.read_text(encoding="utf-8")
    actual = _regen_rndp_pilot(source_dir)
    assert actual == expected, (
        f"{IR_PILOT_RNDP.relative_to(REPO_ROOT)} is stale. regenerate with:\n"
        f"  pop-lifter lift AUTO.S GRAFIX.S --entry rndp --entry RND "
        f"--out {IR_PILOT_RNDP.relative_to(REPO_ROOT)}"
    )


def _regen_checkfloor_pilot(source_dir: Path) -> str:
    ast = parse_files(
        [
            source_dir / "EQ.S",
            source_dir / "GAMEEQ.S",
            source_dir / "CTRL.S",
        ],
        search_paths=[source_dir],
    )
    ctrl = next(f for f in ast.files if Path(f.path).name == "CTRL.S")
    report = lift_file(ctrl, ast.symbols(), ["CHECKFLOOR"])
    return ir1_mod.format_module(report.module)


def test_pass1_checkfloor_pilot_artifact_matches(source_dir):
    if not IR_PILOT_CHECKFLOOR.exists():
        raise AssertionError(
            f"missing artifact {IR_PILOT_CHECKFLOOR}. regenerate with:\n"
            f"  pop-lifter lift CTRL.S --entry CHECKFLOOR "
            f"--out {IR_PILOT_CHECKFLOOR.relative_to(REPO_ROOT)}"
        )
    expected = IR_PILOT_CHECKFLOOR.read_text(encoding="utf-8")
    actual = _regen_checkfloor_pilot(source_dir)
    assert actual == expected, (
        f"{IR_PILOT_CHECKFLOOR.relative_to(REPO_ROOT)} is stale. "
        f"regenerate with:\n"
        f"  pop-lifter lift CTRL.S --entry CHECKFLOOR "
        f"--out {IR_PILOT_CHECKFLOOR.relative_to(REPO_ROOT)}"
    )


def _regen_checkfloor_ir2(source_dir: Path) -> str:
    from pop_lifter.pass2_struct import structure_module
    ast = parse_files(
        [
            source_dir / "EQ.S",
            source_dir / "GAMEEQ.S",
            source_dir / "CTRL.S",
        ],
        search_paths=[source_dir],
    )
    ctrl = next(f for f in ast.files if Path(f.path).name == "CTRL.S")
    ir1_module = lift_file(ctrl, ast.symbols(), ["CHECKFLOOR"]).module
    ir2_module = structure_module(ir1_module)
    return ir1_mod.format_module(ir2_module)


def test_pass2_checkfloor_ir2_artifact_matches(source_dir):
    if not IR_PILOT_CHECKFLOOR_IR2.exists():
        raise AssertionError(
            f"missing artifact {IR_PILOT_CHECKFLOOR_IR2}. regenerate with:\n"
            f"  pop-lifter struct CTRL.S --entry CHECKFLOOR "
            f"--out {IR_PILOT_CHECKFLOOR_IR2.relative_to(REPO_ROOT)}"
        )
    expected = IR_PILOT_CHECKFLOOR_IR2.read_text(encoding="utf-8")
    actual = _regen_checkfloor_ir2(source_dir)
    assert actual == expected, (
        f"{IR_PILOT_CHECKFLOOR_IR2.relative_to(REPO_ROOT)} is stale. "
        f"regenerate with:\n"
        f"  pop-lifter struct CTRL.S --entry CHECKFLOOR "
        f"--out {IR_PILOT_CHECKFLOOR_IR2.relative_to(REPO_ROOT)}"
    )


def _regen_checkfloor_ir3(source_dir: Path) -> str:
    from pop_lifter.pass2_reloop import reloop_module
    from pop_lifter.pass2_struct import structure_module
    from pop_lifter import ir3 as ir3_mod
    ast = parse_files(
        [
            source_dir / "EQ.S",
            source_dir / "GAMEEQ.S",
            source_dir / "CTRL.S",
        ],
        search_paths=[source_dir],
    )
    ctrl = next(f for f in ast.files if Path(f.path).name == "CTRL.S")
    ir1_module = lift_file(ctrl, ast.symbols(), ["CHECKFLOOR"]).module
    ir3_module = reloop_module(structure_module(ir1_module))
    return ir3_mod.format_module(ir3_module)


def test_pass2_checkfloor_ir3_artifact_matches(source_dir):
    if not IR_PILOT_CHECKFLOOR_IR3.exists():
        raise AssertionError(
            f"missing artifact {IR_PILOT_CHECKFLOOR_IR3}. regenerate with:\n"
            f"  pop-lifter reloop CTRL.S --entry CHECKFLOOR "
            f"--out {IR_PILOT_CHECKFLOOR_IR3.relative_to(REPO_ROOT)}"
        )
    expected = IR_PILOT_CHECKFLOOR_IR3.read_text(encoding="utf-8")
    actual = _regen_checkfloor_ir3(source_dir)
    assert actual == expected, (
        f"{IR_PILOT_CHECKFLOOR_IR3.relative_to(REPO_ROOT)} is stale. "
        f"regenerate with:\n"
        f"  pop-lifter reloop CTRL.S --entry CHECKFLOOR "
        f"--out {IR_PILOT_CHECKFLOOR_IR3.relative_to(REPO_ROOT)}"
    )


def _regen_chgshadposn_ir3(source_dir: Path) -> str:
    from pop_lifter.pass2_reloop import reloop_module
    from pop_lifter.pass2_struct import structure_module
    from pop_lifter import ir3 as ir3_mod
    ast = parse_files(
        [
            source_dir / "EQ.S",
            source_dir / "GAMEEQ.S",
            source_dir / "AUTO.S",
        ],
        search_paths=[source_dir],
    )
    auto = next(f for f in ast.files if Path(f.path).name == "AUTO.S")
    ir1_module = lift_file(auto, ast.symbols(), ["chgshadposn"]).module
    ir3_module = reloop_module(structure_module(ir1_module))
    return ir3_mod.format_module(ir3_module)


def test_pass2_chgshadposn_ir3_artifact_matches(source_dir):
    """The chgshadposn pilot artifact pins the loop-relooper's output
    for a classic do-while-with-counter shape (`:loop ... dey ; bpl
    :loop`). Used to catch accidental changes in loop emission."""
    if not IR_PILOT_CHGSHADPOSN_IR3.exists():
        raise AssertionError(
            f"missing artifact {IR_PILOT_CHGSHADPOSN_IR3}. regenerate with:\n"
            f"  pop-lifter reloop AUTO.S --entry chgshadposn "
            f"--out {IR_PILOT_CHGSHADPOSN_IR3.relative_to(REPO_ROOT)}"
        )
    expected = IR_PILOT_CHGSHADPOSN_IR3.read_text(encoding="utf-8")
    actual = _regen_chgshadposn_ir3(source_dir)
    assert actual == expected, (
        f"{IR_PILOT_CHGSHADPOSN_IR3.relative_to(REPO_ROOT)} is stale. "
        f"regenerate with:\n"
        f"  pop-lifter reloop AUTO.S --entry chgshadposn "
        f"--out {IR_PILOT_CHGSHADPOSN_IR3.relative_to(REPO_ROOT)}"
    )


def _regen_chgshadposn_pass3(source_dir: Path) -> str:
    from pop_lifter.pass2_reloop import reloop_module
    from pop_lifter.pass2_struct import structure_module
    from pop_lifter.pass3_expr import fold_module
    from pop_lifter import ir3 as ir3_mod
    ast = parse_files(
        [
            source_dir / "EQ.S",
            source_dir / "GAMEEQ.S",
            source_dir / "AUTO.S",
        ],
        search_paths=[source_dir],
    )
    auto = next(f for f in ast.files if Path(f.path).name == "AUTO.S")
    ir1_module = lift_file(auto, ast.symbols(), ["chgshadposn"]).module
    ir3_module = fold_module(reloop_module(structure_module(ir1_module)))
    return ir3_mod.format_module(ir3_module)


def test_pass3_chgshadposn_fold_artifact_matches(source_dir):
    """The chgshadposn pass-3 pilot pins accumulator copy folding: the
    loop body collapses to `*(Char + y) = *(ztemp)[y]` and the constant
    store becomes `CharID = #1`, while the `PlayCount` store before the
    `return` stays unfolded (A may be a return value)."""
    if not IR_PILOT_CHGSHADPOSN_PASS3.exists():
        raise AssertionError(
            f"missing artifact {IR_PILOT_CHGSHADPOSN_PASS3}. regenerate with:\n"
            f"  pop-lifter fold AUTO.S --entry chgshadposn "
            f"--out {IR_PILOT_CHGSHADPOSN_PASS3.relative_to(REPO_ROOT)}"
        )
    expected = IR_PILOT_CHGSHADPOSN_PASS3.read_text(encoding="utf-8")
    actual = _regen_chgshadposn_pass3(source_dir)
    assert actual == expected, (
        f"{IR_PILOT_CHGSHADPOSN_PASS3.relative_to(REPO_ROOT)} is stale. "
        f"regenerate with:\n"
        f"  pop-lifter fold AUTO.S --entry chgshadposn "
        f"--out {IR_PILOT_CHGSHADPOSN_PASS3.relative_to(REPO_ROOT)}"
    )


def _regen_cup_pass3(source_dir: Path) -> str:
    from pop_lifter.pass2_reloop import reloop_module
    from pop_lifter.pass2_struct import structure_module
    from pop_lifter.pass3_expr import fold_module
    from pop_lifter import ir3 as ir3_mod
    ast = parse_files(
        [
            source_dir / "EQ.S",
            source_dir / "GAMEEQ.S",
            source_dir / "AUTO.S",
        ],
        search_paths=[source_dir],
    )
    auto = next(f for f in ast.files if Path(f.path).name == "AUTO.S")
    ir1_module = lift_file(auto, ast.symbols(), ["Cup"]).module
    ir3_module = fold_module(reloop_module(structure_module(ir1_module)))
    return ir3_mod.format_module(ir3_module)


def test_pass3_cup_fold_artifact_matches(source_dir):
    """The Cup pass-3 pilot pins arithmetic folding: `CharBlockY +=
    #3` collapses to a `BinExpr`, while the `CharScrn` copy stays
    unfolded (a call sits between load and store) and the `CharY +=
    #0xbd` stays unfolded (A is live at the `return`)."""
    if not IR_PILOT_CUP_PASS3.exists():
        raise AssertionError(
            f"missing artifact {IR_PILOT_CUP_PASS3}. regenerate with:\n"
            f"  pop-lifter fold AUTO.S --entry Cup "
            f"--out {IR_PILOT_CUP_PASS3.relative_to(REPO_ROOT)}"
        )
    expected = IR_PILOT_CUP_PASS3.read_text(encoding="utf-8")
    actual = _regen_cup_pass3(source_dir)
    assert actual == expected, (
        f"{IR_PILOT_CUP_PASS3.relative_to(REPO_ROOT)} is stale. "
        f"regenerate with:\n"
        f"  pop-lifter fold AUTO.S --entry Cup "
        f"--out {IR_PILOT_CUP_PASS3.relative_to(REPO_ROOT)}"
    )


def _regen_cup_rs(source_dir: Path) -> str:
    from pop_lifter.pass2_reloop import reloop_module
    from pop_lifter.pass2_struct import structure_module
    from pop_lifter.pass3_expr import fold_module
    from pop_lifter.pass3_loops import recover_loops
    from pop_lifter.pass3_match import recognize_module
    from pop_lifter.pass3_temps import recover_temps
    from pop_lifter.pass4_emit_rust import emit_module
    ast = parse_files(
        [
            source_dir / "EQ.S",
            source_dir / "GAMEEQ.S",
            source_dir / "AUTO.S",
        ],
        search_paths=[source_dir],
    )
    from pop_lifter.pass3_smc import recognize_smc
    auto = next(f for f in ast.files if Path(f.path).name == "AUTO.S")
    ir1_module = recognize_smc(lift_file(auto, ast.symbols(), ["Cup"]).module)
    ir3_module = reloop_module(structure_module(ir1_module))
    recovered = recover_temps(recover_loops(recognize_module(fold_module(ir3_module))))
    return emit_module(recovered)


def test_pass4_cup_rs_artifact_matches(source_dir):
    """The Cup pass-4 pilot pins the Rust skeleton emitter output after
    all data-movement and carry-arithmetic raw-atom lowering. The folded
    `CharBlockY += 3` becomes `wrapping_add`, unfolded loads/stores lower
    to direct register/memory moves with `sym::` names, and the previously
    deferred `clc ; adc #$bd` pair now expands to `self.c = 0` plus a
    `u16` carry-add. Cup has no remaining `// raw:` comments."""
    if not IR_PILOT_CUP_RS.exists():
        raise AssertionError(
            f"missing artifact {IR_PILOT_CUP_RS}. regenerate with:\n"
            f"  pop-lifter emit AUTO.S --entry Cup "
            f"--out {IR_PILOT_CUP_RS.relative_to(REPO_ROOT)}"
        )
    expected = IR_PILOT_CUP_RS.read_text(encoding="utf-8")
    actual = _regen_cup_rs(source_dir)
    assert actual == expected, (
        f"{IR_PILOT_CUP_RS.relative_to(REPO_ROOT)} is stale. "
        f"regenerate with:\n"
        f"  pop-lifter emit AUTO.S --entry Cup "
        f"--out {IR_PILOT_CUP_RS.relative_to(REPO_ROOT)}"
    )


def _regen_chgshadposn_rs(source_dir: Path) -> str:
    from pop_lifter.pass2_reloop import reloop_module
    from pop_lifter.pass2_struct import structure_module
    from pop_lifter.pass3_expr import fold_module
    from pop_lifter.pass3_loops import recover_loops
    from pop_lifter.pass3_match import recognize_module
    from pop_lifter.pass3_temps import recover_temps
    from pop_lifter.pass4_emit_rust import emit_module
    ast = parse_files(
        [
            source_dir / "EQ.S",
            source_dir / "GAMEEQ.S",
            source_dir / "AUTO.S",
        ],
        search_paths=[source_dir],
    )
    from pop_lifter.pass3_smc import recognize_smc
    auto = next(f for f in ast.files if Path(f.path).name == "AUTO.S")
    ir1_module = recognize_smc(lift_file(auto, ast.symbols(), ["chgshadposn"]).module)
    ir3_module = reloop_module(structure_module(ir1_module))
    recovered = recover_temps(recover_loops(recognize_module(fold_module(ir3_module))))
    return emit_module(recovered)


def test_pass4_chgshadposn_rs_artifact_matches(source_dir):
    """The chgshadposn pass-4 pilot pins control-flow lowering: the
    down-counter `for y in (0..=6).rev()` becomes an inlined
    `self.y = 0x06; loop { … step … if !(signed cond) { break; } }`,
    and the `jumpseq` call lowers to `self.jumpseq();` (a regular call
    here — more statements follow it, so it is not a tail call). Both
    `(ztemp),y` reads — the folded `Char[y] = (ztemp),y` in the loop and
    the standalone `lda (ztemp),y` — now lower to the 16-bit pointer
    fetch `self.ram[(self.ram[sym::ztemp] | self.ram[sym::ztemp + 1] <<
    8) + y]`, with the high byte resolving to `sym::ztemp + 1`. The
    routine has no remaining `// raw:` / `todo!` lines."""
    if not IR_PILOT_CHGSHADPOSN_RS.exists():
        raise AssertionError(
            f"missing artifact {IR_PILOT_CHGSHADPOSN_RS}. regenerate with:\n"
            f"  pop-lifter emit AUTO.S --entry chgshadposn "
            f"--out {IR_PILOT_CHGSHADPOSN_RS.relative_to(REPO_ROOT)}"
        )
    expected = IR_PILOT_CHGSHADPOSN_RS.read_text(encoding="utf-8")
    actual = _regen_chgshadposn_rs(source_dir)
    assert actual == expected, (
        f"{IR_PILOT_CHGSHADPOSN_RS.relative_to(REPO_ROOT)} is stale. "
        f"regenerate with:\n"
        f"  pop-lifter emit AUTO.S --entry chgshadposn "
        f"--out {IR_PILOT_CHGSHADPOSN_RS.relative_to(REPO_ROOT)}"
    )


def _regen_cmpspace_match(source_dir: Path) -> str:
    from pop_lifter.pass2_reloop import reloop_module
    from pop_lifter.pass2_struct import structure_module
    from pop_lifter.pass3_expr import fold_module
    from pop_lifter.pass3_match import recognize_module
    from pop_lifter import ir3 as ir3_mod
    ast = parse_files(
        [
            source_dir / "EQ.S",
            source_dir / "GAMEEQ.S",
            source_dir / "CTRLSUBS.S",
        ],
        search_paths=[source_dir],
    )
    sub = next(f for f in ast.files if Path(f.path).name == "CTRLSUBS.S")
    ir1_module = lift_file(sub, ast.symbols(), ["CMPSPACE"]).module
    matched = recognize_module(fold_module(reloop_module(structure_module(ir1_module))))
    return ir3_mod.format_module(matched)


def test_pass3_cmpspace_match_artifact_matches(source_dir):
    """The CMPSPACE pass-3 pilot. CMPSPACE is a *shared-handler*
    dispatch — four keys (`cmp K ; beq shared_tail`) all branch to one
    `a = 0 ; return` tail. The relooper dedupes that tail (emitting it
    once), so the routine comes out as a negated `if a != K { … }` chain
    over a shared terminating tail.

    `pass3_match` now recognises that shape: the chain folds into
    `match a { space | pillartop | panelwof | block => { a = 0 ; return } }`
    followed by the innermost `rest` (`if a < archtop1 { a = 1 ; return }`)
    and the tail re-appended as the implicit default — re-duplicating the
    small terminating handler. This pilot pins that `match` form."""
    if not IR_PILOT_CMPSPACE_MATCH.exists():
        raise AssertionError(
            f"missing artifact {IR_PILOT_CMPSPACE_MATCH}. regenerate with:\n"
            f"  pop-lifter match CTRLSUBS.S --entry CMPSPACE "
            f"--out {IR_PILOT_CMPSPACE_MATCH.relative_to(REPO_ROOT)}"
        )
    expected = IR_PILOT_CMPSPACE_MATCH.read_text(encoding="utf-8")
    actual = _regen_cmpspace_match(source_dir)
    assert actual == expected, (
        f"{IR_PILOT_CMPSPACE_MATCH.relative_to(REPO_ROOT)} is stale. "
        f"regenerate with:\n"
        f"  pop-lifter match CTRLSUBS.S --entry CMPSPACE "
        f"--out {IR_PILOT_CMPSPACE_MATCH.relative_to(REPO_ROOT)}"
    )


def _regen_fastblack_smc(source_dir: Path) -> str:
    from pop_lifter.pass3_smc import recognize_smc
    ast = parse_files(
        [
            source_dir / "EQ.S",
            source_dir / "GAMEEQ.S",
            source_dir / "HIRES.S",
        ],
        search_paths=[source_dir],
    )
    hires = next(f for f in ast.files if Path(f.path).name == "HIRES.S")
    module = recognize_smc(lift_file(hires, ast.symbols(), ["FASTBLACK"]).module)
    return ir1_mod.format_module(module)


def test_pass3_fastblack_smc_artifact_matches(source_dir):
    """The FASTBLACK pass-3 pilot pins SMC operand-variable recognition:
    five immediate patches (`opvar smCOLOR/smPAGE/smXCO/smSTART/smTOP`)
    are connected to their `#{...}` immediate reads, while the 16-bit
    `:smod` address patch stays an opaque `patch *:smod+1/+2`."""
    if not IR_PILOT_FASTBLACK_SMC.exists():
        raise AssertionError(
            f"missing artifact {IR_PILOT_FASTBLACK_SMC}. regenerate with:\n"
            f"  pop-lifter smc HIRES.S --entry FASTBLACK "
            f"--out {IR_PILOT_FASTBLACK_SMC.relative_to(REPO_ROOT)}"
        )
    expected = IR_PILOT_FASTBLACK_SMC.read_text(encoding="utf-8")
    actual = _regen_fastblack_smc(source_dir)
    assert actual == expected, (
        f"{IR_PILOT_FASTBLACK_SMC.relative_to(REPO_ROOT)} is stale. "
        f"regenerate with:\n"
        f"  pop-lifter smc HIRES.S --entry FASTBLACK "
        f"--out {IR_PILOT_FASTBLACK_SMC.relative_to(REPO_ROOT)}"
    )


def _regen_chgshadposn_loops(source_dir: Path) -> str:
    from pop_lifter.pass2_reloop import reloop_module
    from pop_lifter.pass2_struct import structure_module
    from pop_lifter.pass3_expr import fold_module
    from pop_lifter.pass3_loops import recover_loops
    from pop_lifter import ir3 as ir3_mod
    ast = parse_files(
        [
            source_dir / "EQ.S",
            source_dir / "GAMEEQ.S",
            source_dir / "AUTO.S",
        ],
        search_paths=[source_dir],
    )
    auto = next(f for f in ast.files if Path(f.path).name == "AUTO.S")
    ir1_module = lift_file(auto, ast.symbols(), ["chgshadposn"]).module
    rec = recover_loops(fold_module(reloop_module(structure_module(ir1_module))))
    return ir3_mod.format_module(rec)


def test_pass3_chgshadposn_loops_artifact_matches(source_dir):
    """The chgshadposn pass-3 loops pilot pins loop recovery: the
    `loop { ... ; y -= 1 ; if y < 0 { break } }` down-counter is
    promoted all the way to `for y in (0..=0x06).rev() { ... }`."""
    if not IR_PILOT_CHGSHADPOSN_LOOPS.exists():
        raise AssertionError(
            f"missing artifact {IR_PILOT_CHGSHADPOSN_LOOPS}. regenerate with:\n"
            f"  pop-lifter loops AUTO.S --entry chgshadposn "
            f"--out {IR_PILOT_CHGSHADPOSN_LOOPS.relative_to(REPO_ROOT)}"
        )
    expected = IR_PILOT_CHGSHADPOSN_LOOPS.read_text(encoding="utf-8")
    actual = _regen_chgshadposn_loops(source_dir)
    assert actual == expected, (
        f"{IR_PILOT_CHGSHADPOSN_LOOPS.relative_to(REPO_ROOT)} is stale. "
        f"regenerate with:\n"
        f"  pop-lifter loops AUTO.S --entry chgshadposn "
        f"--out {IR_PILOT_CHGSHADPOSN_LOOPS.relative_to(REPO_ROOT)}"
    )


def _regen_pause_loops(source_dir: Path) -> str:
    from pop_lifter.pass2_reloop import reloop_module
    from pop_lifter.pass2_struct import structure_module
    from pop_lifter.pass3_expr import fold_module
    from pop_lifter.pass3_loops import recover_loops
    from pop_lifter import ir3 as ir3_mod
    ast = parse_files(
        [
            source_dir / "EQ.S",
            source_dir / "GAMEEQ.S",
            source_dir / "SUBS.S",
        ],
        search_paths=[source_dir],
    )
    subs = next(f for f in ast.files if Path(f.path).name == "SUBS.S")
    ir1_module = lift_file(subs, ast.symbols(), ["PAUSE"]).module
    rec = recover_loops(fold_module(reloop_module(structure_module(ir1_module))))
    return ir3_mod.format_module(rec)


def test_pass3_pause_loops_artifact_matches(source_dir):
    """The PAUSE pilot pins delay-loop recovery: the busy-wait
    `x = #0 ; do { x -= 1 } while x != 0` collapses to `repeat 0x0100 {}`."""
    if not IR_PILOT_PAUSE_LOOPS.exists():
        raise AssertionError(
            f"missing artifact {IR_PILOT_PAUSE_LOOPS}. regenerate with:\n"
            f"  pop-lifter loops SUBS.S --entry PAUSE "
            f"--out {IR_PILOT_PAUSE_LOOPS.relative_to(REPO_ROOT)}"
        )
    expected = IR_PILOT_PAUSE_LOOPS.read_text(encoding="utf-8")
    actual = _regen_pause_loops(source_dir)
    assert actual == expected, (
        f"{IR_PILOT_PAUSE_LOOPS.relative_to(REPO_ROOT)} is stale. "
        f"regenerate with:\n"
        f"  pop-lifter loops SUBS.S --entry PAUSE "
        f"--out {IR_PILOT_PAUSE_LOOPS.relative_to(REPO_ROOT)}"
    )


def _regen_raw_lift(source_dir: Path) -> dict[str, str]:
    """Reproduce what `pop-lifter lift-all` writes — one IR1 dump and
    one IR2 dump per code file, keyed by output filename (e.g.
    `AUTO.ir1` / `AUTO.ir2`)."""
    from pop_lifter.cli import _flag_demand
    from pop_lifter.pass2_struct import structure_module

    files = sorted(source_dir.glob("*.S"))
    base_order = [source_dir / "EQ.S", source_dir / "GAMEEQ.S"]
    base = [p for p in base_order if p.exists()]
    others = [p for p in files if p not in base]
    ast = parse_files([*base, *others], search_paths=[source_dir])
    symbols = ast.symbols()
    demand = _flag_demand(ast, symbols)

    out: dict[str, str] = {}
    for src_path in files:
        file_ast = next(
            (f for f in ast.files if Path(f.path).resolve() == src_path.resolve()),
            None,
        )
        if file_ast is None:
            continue
        entries = discover_entries(file_ast)
        if not entries:
            continue
        report = lift_file(file_ast, symbols, entries)
        if not report.module.routines:
            continue
        stem = src_path.stem.upper()
        out[f"{stem}.ir1"] = ir1_mod.format_module(report.module)
        # Mirror the CLI's pass-2 follow-up so `.ir2` artifacts stay
        # in sync with the same structurer pipeline reviewers actually
        # invoke.
        out[f"{stem}.ir2"] = ir1_mod.format_module(
            structure_module(report.module, demand[report.module.name])
        )
    return out


def test_pass1_raw_artifacts_match(source_dir):
    """The full per-file IR1 sweep under `ir/raw/` is the most direct
    "what does pass 1 see across the whole tree" view. Regenerating it
    must match what's checked in, byte for byte."""
    if not IR_RAW.is_dir():
        raise AssertionError(
            f"missing artifact dir {IR_RAW}. regenerate with:\n"
            f"  pop-lifter lift-all --out-dir {IR_RAW.relative_to(REPO_ROOT)}"
        )

    actual = _regen_raw_lift(source_dir)
    # Pick up both `.ir1` (raw) and `.ir2` (fused) variants — `lift-
    # all` writes one of each per module.
    expected = {
        p.name: p.read_text(encoding="utf-8")
        for p in IR_RAW.iterdir()
        if p.suffix in (".ir1", ".ir2")
    }

    extra_on_disk = set(expected) - set(actual)
    missing_on_disk = set(actual) - set(expected)
    regen_cmd = (
        f"  pop-lifter lift-all --out-dir {IR_RAW.relative_to(REPO_ROOT)}"
    )
    assert not extra_on_disk, (
        f"{sorted(extra_on_disk)} present in {IR_RAW} but not in regen output. "
        f"regenerate with:\n{regen_cmd}"
    )
    assert not missing_on_disk, (
        f"{sorted(missing_on_disk)} produced by regen but not in {IR_RAW}. "
        f"regenerate with:\n{regen_cmd}"
    )
    stale = sorted(name for name, body in actual.items() if expected[name] != body)
    assert not stale, (
        f"{stale} are stale under {IR_RAW.relative_to(REPO_ROOT)}. "
        f"regenerate with:\n{regen_cmd}"
    )


def test_pass4_emit_all_artifacts_match(source_dir):
    """The full per-file pass-4 Rust sweep under `ir/raw-rs/` is the
    whole-codebase view of what the emitter produces today. Its
    SUMMARY.md lowered-% is the headline progress signal; every lifting
    change must regenerate the tree so the diff records the change."""
    from pop_lifter.cli import _emit_all_artifacts

    if not IR_RAW_RS.is_dir():
        raise AssertionError(
            f"missing artifact dir {IR_RAW_RS}. regenerate with:\n"
            f"  pop-lifter emit-all --out-dir {IR_RAW_RS.relative_to(REPO_ROOT)}"
        )

    actual = dict(_emit_all_artifacts(source_dir))
    expected = {
        p.name: p.read_text(encoding="utf-8")
        for p in IR_RAW_RS.iterdir()
        if p.suffix == ".rs" or p.name == "SUMMARY.md"
    }

    regen_cmd = f"  pop-lifter emit-all --out-dir {IR_RAW_RS.relative_to(REPO_ROOT)}"
    extra_on_disk = set(expected) - set(actual)
    missing_on_disk = set(actual) - set(expected)
    assert not extra_on_disk, (
        f"{sorted(extra_on_disk)} present in {IR_RAW_RS} but not in regen output. "
        f"regenerate with:\n{regen_cmd}"
    )
    assert not missing_on_disk, (
        f"{sorted(missing_on_disk)} produced by regen but not in {IR_RAW_RS}. "
        f"regenerate with:\n{regen_cmd}"
    )
    stale = sorted(name for name, body in actual.items() if expected[name] != body)
    assert not stale, (
        f"{stale} are stale under {IR_RAW_RS.relative_to(REPO_ROOT)}. "
        f"regenerate with:\n{regen_cmd}"
    )
