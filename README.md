# pop-rs

A multi-pass effort to lift the original *Prince of Persia* (Apple II, 6502
assembly, Jordan Mechner, 1985–89) into a C-like intermediate representation
and then into a Rust port with a pluggable graphics/audio/input backend.

The original 6502 source is vendored as a git submodule at
[`vendor/pop-apple2/`](./vendor/pop-apple2). It is read by the lifter and is
**not** modified.

![Status quo: game](.readme/pop.png)

For level/tile inspection, an editor is available:

![Status quo: editor](.readme/editor.png)

## Status

Two bodies of Rust come out of this repository:

- **The lift** (`ir/crate/`): all 826 original routines go from [Merlin] source
  through IR1–IR3 to compiling, generated Rust. Tests run the generated code
  against a Python interpreter of the same IR. It is a reference, not the game.
- **The game** (`crates/pop-rs/`): a hand-written port that uses the original's
  behaviour and art: all levels with their guards, traps, potions and events,
  the hour on the clock, sound effects, the demo and the princess's scenes.
  Ctrl-P switches between the original colours and modern ones with torchlight.
  Games can be saved; the keys are listed in `crates/pop-cli/src/play.rs`.
  The music and the title, prologue and epilogue pictures are not in the
  vendored sources. With an image of the original 3.5" disk (`.po`, `.2mg` or `.woz`),
  the game takes them from there: `task run DISK=IMAGE`, or put `POP_DISK=IMAGE`
  into a file `.env` once.
  The [woz-a-day collection](https://mirrors.apple2.org.za/ftp.apple.asimov.net/images/games/collections/woz-a-day/)
  has a preserved copy: take "Prince of Persia 800K" and unpack the `.woz` file
  (the version without "800K" is not supported). The game is still under
  copyright, and this repository does not contain the disk.
  Try it with `task run` (or
  `cargo run -p pop-cli --bin pop --features game -- play`); add `--level 3` to
  start there. On Linux the build needs the ALSA headers (`libasound2-dev`).

Still planned: having pass 4 generate the port's own modules
(`crates/pop-rs/src/modules/`) on top of the backend traits.

[Merlin]: https://en.wikipedia.org/wiki/Merlin_(assembler)

Inspectable intermediate artifacts:

| Path                          | What it is                                                                                          |
|-------------------------------|-----------------------------------------------------------------------------------------------------|
| `ir/pass0/equates.json`       | Pass-0 AST: every named address from `EQ.S` + `GAMEEQ.S`, plus the `dum`/`dend` overlays.           |
| `ir/pilot/auto_combat.ir1`    | Pass-1 IR1: the combat-button routines from `AUTO.S` (first pilot slice).                           |
| `ir/pilot/rndp.ir1`           | Pass-1 IR1: `rndp` (AUTO.S) + `RND` (GRAFIX.S) — the cross-module RNG slice.                        |
| `ir/pilot/checkfloor.ir1`     | Pass-1 IR1: `CHECKFLOOR` (CTRL.S) — the cmp / conditional-branch / `]rts`-trampoline slice.         |
| `ir/pilot/checkfloor.ir2`     | Pass-2 IR2: after `cmp + branch` → `if reg op rhs goto` fusion and flag-liveness elision (CHECKFLOOR ends up cmp-free). |
| `ir/pilot/checkfloor.ir3`     | Pass-2 IR3: relooped into structured `if` / `tail_call` / `return` (zero gotos for CHECKFLOOR; callees with loops fall back to unstructured form). |
| `ir/raw/*.ir1` + `*.ir2` + `SUMMARY.md` | Whole-tree sweep: per-module `.ir1` (raw pass-1, with `??? ...` lines for unlifted opcodes) and `.ir2` (pass-2 fused — `cmp + branch` collapsed into self-contained `if a == #foo goto :L`, dead cmps elided). |

Regenerate after lifter changes:

```sh
pop-lifter dump-ast --out ir/pass0/equates.json
pop-lifter lift AUTO.S --entry DoStrike --entry DoBlock --entry DoTurn \
    --entry DoStandup --entry DoEngarde --entry DoRelBtn --entry DoRelease \
    --out ir/pilot/auto_combat.ir1
pop-lifter lift AUTO.S GRAFIX.S --entry rndp --entry RND \
    --out ir/pilot/rndp.ir1
pop-lifter lift CTRL.S --entry CHECKFLOOR --out ir/pilot/checkfloor.ir1
pop-lifter struct CTRL.S --entry CHECKFLOOR --out ir/pilot/checkfloor.ir2
pop-lifter reloop CTRL.S --entry CHECKFLOOR --out ir/pilot/checkfloor.ir3
pop-lifter lift-all --out-dir ir/raw
pop-lifter emit-all
pop-lifter emit-crate
```

`tests/test_artifacts.py` re-generates them in-memory and fails CI on drift.

## Layout

```
vendor/pop-apple2/          original Apple II source (submodule, read-only)
tooling/pop_lifter/         Python lifter: Merlin .S -> IR1..IR3 -> Rust
crates/pop-rs/              the Rust port (Cargo workspace member)
  src/game.rs               central Game struct (formerly global memory)
  src/modules/              one module per .S file (ctrl, mover, coll, ...)
  src/backend/              Renderer / Audio / Input traits
  src/data/                 generated const tables (do not hand-edit)
ir/pilot/                   checked-in IR snapshots for pilot routines
assets/extracted/           binary game data extracted from upstream
tests/                      differential and golden-frame tests
docs/                       architecture and per-module notes
```

Animation tables under `crates/pop-assets/src/anim/generated.rs` are baked
`@generated` Rust (from the vendored `FRAMEDEF.S`/`SEQTABLE.S`); the shipped
crate has no runtime `.S` parse. Regenerate with `task gen:anim`; the
`anim::tests::generated_matches_a_fresh_parse` drift test fails CI on staleness.

## The four lifter passes

| Pass | Input | Output | Purpose |
|------|-------|--------|---------|
| 0    | `.S`  | AST + symbol table | Parse Merlin syntax; resolve `put` includes, `dum`/`dend` overlays, jump tables |
| 1    | AST   | IR1 (C-like)       | Opcode-for-opcode lift: pseudo-registers `a,x,y`, flags `c,z,n,v`, named globals, branches as `goto` |
| 2    | IR1   | IR2                | CFG → structured control flow, 16-bit fold, parallel arrays → struct AoS |
| 3    | IR2   | IR3                | GRAFIX/HIRES/SOUND/disk → backend trait calls; data tables → typed consts |
| 4    | IR3   | Rust               | Emit `crates/pop-rs/src/modules/*.rs` and `src/data/*.rs` |

See [`docs/architecture.md`](./docs/architecture.md) for details.

## Building

```sh
git clone --recurse-submodules https://github.com/sunsided/pop-rs.git
cd pop-rs
# lifter
pip install -e tooling/pop_lifter
# Rust port
cargo build
# play it / browse the levels (needs https://taskfile.dev)
task run
task editor
```

## Licensing

### This repository's own code (lifter + Rust port)

Licensed under the [European Union Public Licence v. 1.2 (EUPL-1.2)](./LICENSE).

SPDX-License-Identifier: `EUPL-1.2`

This covers everything under `tooling/`, `crates/`, `ir/`, `tests/`, `docs/`,
and the build/config files at the repository root. It does **not** cover the
vendored upstream source at `vendor/pop-apple2/`, nor the *Prince of Persia*
franchise itself.

### Vendored upstream source (`vendor/pop-apple2/`)

The Apple II source code is included as a git submodule pointing at
<https://github.com/widemeadows/Prince-of-Persia-Apple-II>. Per the upstream
README by Jordan Mechner:

> We extracted and posted the 6502 code because it was a piece of computer
> history that could be of interest to others, and because if we hadn't, it
> might have been lost for all time. We did this for fun, not profit. As the
> author and copyright holder of this source code, I personally have no
> problem with anyone studying it, modifying it, attempting to run it, etc.
> Please understand that this does NOT constitute a grant of rights of any
> kind in Prince of Persia, which is an ongoing Ubisoft game franchise.
> Ubisoft alone has the right to make and distribute Prince of Persia games.

This project exists for study, archival, and technical interest. It does
**not** grant rights in *Prince of Persia* as a franchise, trademark, or
product. Game assets (sprites, level data, sound) are not redistributed
here — the lifter extracts them from your local checkout of the upstream
submodule.

See [`LICENSE-VENDORED.md`](./LICENSE-VENDORED.md) for the full vendored
licensing statement.
