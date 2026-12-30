# pop-lifter

The lifter pipeline for `pop-rs`. Translates Apple II 6502 assembly written
in Merlin 16+ syntax into Rust, via three intermediate representations.

| Module           | Pass | Purpose                                        |
|------------------|------|------------------------------------------------|
| `pass0_lex`      | 0    | Tokenize Merlin syntax                         |
| `pass0_parse`    | 0    | AST + symbol table; follow `put` includes      |
| `pass1_lift`     | 1    | Per-opcode lift to C-like IR1                  |
| `pass2_struct`   | 2    | Fuse `cmp` + branch, drop dead flags (IR2)     |
| `pass2_reloop`   | 2    | CFG → structured control flow (IR3)            |
| `pass3_expr`     | 3    | Fold accumulator copies and arithmetic         |
| `pass3_loops`    | 3    | Recover `for` / `do while` / `repeat` loops    |
| `pass3_match`    | 3    | Jump-table dispatch → `match`                  |
| `pass3_smc`      | 3    | Self-modifying operands → named variables      |
| `pass3_temps`    | 3    | `pha` / `pla` pairs → scoped temporaries       |
| `pass3_domain`   | 3    | Domain abstraction (planned, stub)             |
| `pass4_emit_rust`| 4    | Rust source emission                           |
| `pass4_crate`    | 4    | Assemble the emitted modules into `ir/crate`   |
| `interp_ir1`, `interp_ir3` | – | IR interpreters for differential tests |

See the top-level `docs/architecture.md` for the full design.
