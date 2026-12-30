"""IR1: a C-like, opcode-for-opcode lifting of 6502 assembly.

Goals for this stage:

* Stay close to the underlying 6502. Pseudo-registers `a, x, y`; flag
  pseudo-globals `c, z, n, v`. Every IR1 instruction maps back to exactly
  one Merlin source line via `SourceRef`.
* Resolve operand symbols against the equate table from pass 0 so each
  memory access carries both its name (`clrU`) and the concrete address
  (`$d6`).
* Keep control flow explicit and unstructured. Conditional branches lower
  to `branch(cond, label)`; unconditional jumps to `goto(label)`.

Pass 2 will reconstruct structured control flow, fold flag updates, fuse
parallel arrays, and recognise 16-bit add/sub patterns. None of that
happens here.

The instruction set covered by the current lifter is the minimum the
AUTO.S combat-button pilot needs (immediate load, absolute store,
unconditional jump, rts). Other opcodes appear as `Unsupported` so the
lifted IR1 still round-trips line-for-line with the source.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum


class Reg(str, Enum):
    A = "a"
    X = "x"
    Y = "y"

    def __str__(self) -> str:  # nicer repr in dumps
        return self.value


@dataclass(frozen=True)
class SourceRef:
    """Back-reference from an IR1 instruction to the source line it lifted from.

    The lifter promises that every emitted IR1 item has a `src` and that
    `src.line` matches the 1-based line number in `src.file`. Pass 4 uses
    this to generate the `// @generated` manifest required by the plan.
    """

    file: str
    line: int
    raw: str
    # The source line's trailing comment, if any, kept so emitted code can
    # surface human-meaningful annotations (e.g. `lda #99 "stabbed"`).
    comment: str | None = None

    def short(self) -> str:
        # Normalise both separators by hand: on POSIX hosts `PurePath`
        # doesn't recognise `\\` as a separator, so a path produced on
        # a Windows checkout would otherwise come through verbatim.
        normalised = self.file.replace("\\", "/")
        return f"{normalised.rsplit('/', 1)[-1]}:{self.line}"


# ---------------------------------------------------------------- operands
#
# Operands are tagged so the interpreter can route each instruction to the
# right memory access without re-parsing the operand string. The `name`
# field carries the symbolic origin (`clrU`, future: `mob,x`, `(ptr),y`)
# for diagnostics and later passes.


@dataclass(frozen=True)
class Imm:
    """`#expr` — an immediate byte. Stored as a signed Python int so the
    Merlin `#-1` form survives without an extra masking step; the
    interpreter masks to 8 bits at the point of use.

    `opvar` names a self-modifying-code *operand variable*: when set,
    this immediate is the patchable operand of an instruction whose byte
    gets rewritten at runtime (`sta :smXCO+1`). The interpreter then
    reads the variable's current value (`Trace.operand_vars[opvar]`),
    falling back to `value` before any patch. Pass 3's SMC recognition
    fills this in; it's `None` for ordinary immediates."""

    value: int
    text: str  # original operand text, e.g. "#-1" or "#$ff"
    opvar: str | None = None


@dataclass(frozen=True)
class Abs:
    """An absolute (or zero-page) address — e.g. `STA clrU`. We don't
    distinguish zero-page from absolute in IR1; the address value does.

    `opvar` names a self-modifying-code *address* operand variable: when
    set, this operand's effective address isn't the assembled `addr` but
    a runtime value patched byte-wise by `StoreOpAddr` (low byte from
    `:label+1`, high byte from `:label+2`). Pass 3's SMC recognition sets
    it on the instruction a patch pair targets; the interpreter reads the
    patched address from `Trace.operand_addr_lo`/`_hi`, falling back to
    the assembled `addr` byte for any half that was never patched.

    `opvar_halves` records which byte halves are actually patched
    (`("lo",)`, `("hi",)`, or `("lo", "hi")`) so the emitter can read the
    operand-variable field for a patched half but bake the assembled
    `addr` byte for an un-patched one — matching the interpreter's
    per-byte fallback instead of reading an uninitialised field."""

    name: str
    addr: int
    opvar: str | None = None
    opvar_halves: tuple[str, ...] = ()


# Other operand kinds (`IndexedX`, `IndexedY`, `IndY`, `IndX`) will land
# alongside `rndp` / `CheckFloor` in the next pilot slice. They are not
# emitted by the current lifter, so we omit them here to avoid speculative
# scaffolding.

Operand = Imm | Abs


# ---------------------------------------------------------------- instrs


@dataclass(frozen=True)
class Label:
    """A named program point inside a routine. The first instruction's
    entry labels live on `Routine.entry_aliases`; everything reachable
    only by branch/jump from inside the routine is a `Label` item in the
    body."""

    name: str
    src: SourceRef


@dataclass(frozen=True)
class LoadImm:
    """`lda/ldx/ldy #imm`. Sets N and Z; C/V untouched."""

    reg: Reg
    imm: Imm
    src: SourceRef


@dataclass(frozen=True)
class StoreAbs:
    """`sta/stx/sty addr`. No flag effects."""

    reg: Reg
    target: Abs
    src: SourceRef


@dataclass(frozen=True)
class StoreLocal:
    """`sta/stx/sty :label+N` — store to a *local-label-relative*
    address. The 6502 `:label` (Merlin local) / `]label` (Merlin
    macro-local) names aren't in the cross-file symbol table — they
    only have meaning inside the routine — so we keep the symbolic
    `(target_label, offset)` instead of resolving to an address.

    Two things wear this shape:

    * **Self-modifying code** (the common case, `offset >= 1`):
      `sta :smXCO+1` patches the operand byte of the instruction
      labelled `:smXCO`. POP's HIRES.S blitter is full of it —
      patching immediate values and absolute addresses at runtime
      for speed. The standard high-level-port transform converts
      the patched operand into a mutable variable; that's pass 3's
      job. Lifting the store as a structured node (instead of
      leaving it `???`) gives pass 3 a recognisable idiom to match.

    * **Plain stores to a local data label** (`offset == 0`):
      `sta :buffer`. Not SMC — just a store to a labelled scratch
      location. We can't tell the two apart at pass 1 without
      knowing what `:label` points at, so both lift to `StoreLocal`
      and pass 3 disambiguates from the label's definition.

    The interpreter records the write in `Trace.code_patches`
    (keyed by `(target_label, offset)`) rather than aliasing real
    RAM — we don't assemble the program, so there's no real address
    to write to. Nothing reads that dict back yet; a faithful SMC
    model is future work."""

    reg: Reg
    target_label: str
    offset: int
    src: SourceRef


@dataclass(frozen=True)
class StoreOpVar:
    """`opvar NAME = reg` — a recognised self-modifying-code immediate
    patch. Pass 3's SMC recognition rewrites a `StoreLocal` whose
    `:label+1` patches the immediate byte of the instruction at
    `:label` into this form, naming the operand variable after the
    label. The matching immediate read carries `Imm.opvar = NAME`.

    The interpreter writes `Trace.operand_vars[name]`, which the patched
    immediate then reads — so unlike the opaque `StoreLocal` /
    `code_patches` model, the patch actually takes effect."""

    reg: Reg
    name: str
    src: SourceRef


@dataclass(frozen=True)
class StoreOpAddr:
    """`opaddr NAME.half = reg` — a recognised self-modifying-code
    *address* patch. Pass 3's SMC recognition rewrites a `StoreLocal`
    whose `:label+1` / `:label+2` patches the low / high byte of the
    16-bit absolute operand of the instruction at `:label` (a
    `lda/sta abs[,x/y]`) into this form. `half` is `"lo"` (offset 1) or
    `"hi"` (offset 2).

    The matching memory operand carries `Abs.opvar = NAME`. The
    interpreter writes `Trace.operand_addr_lo`/`_hi[name]`, which that
    operand reads back — so the patched address actually takes effect
    (the opaque `StoreLocal` / `code_patches` model silently dropped
    it). A half never patched falls back to the assembled `Abs.addr`
    byte, so a low-byte-only patch keeps the original high byte."""

    reg: Reg
    name: str
    half: str  # "lo" | "hi"
    src: SourceRef


@dataclass(frozen=True)
class Goto:
    """`jmp target` — unconditional control transfer.

    `kind` distinguishes:
    * `tail_call` — the target is another routine; the interpreter
      switches to executing it and inherits its return.
    * `local` — the target is a label inside the current routine.

    Pass 1 picks `tail_call` for jumps to global-style names and `local`
    for jumps to Merlin's local (`:foo`) or macro (`]foo`) label forms.
    Pass 2 will refine this against the full call graph.
    """

    target: str
    kind: str  # "tail_call" | "local"
    src: SourceRef


@dataclass(frozen=True)
class Return:
    """`rts` — return from subroutine."""

    src: SourceRef


@dataclass(frozen=True)
class Call:
    """`jsr target` — push return address, transfer to `target`. The
    interpreter implements this with an explicit call stack so step
    counts and stack depth stay observable. `target` is the symbolic
    label name; pass 1 records non-local names verbatim and lets the
    interpreter resolve them across modules / aliases at run time."""

    target: str
    src: SourceRef


@dataclass(frozen=True)
class LoadAbs:
    """`lda/ldx/ldy addr`. Loads an 8-bit value from memory into the
    named register. Sets N/Z conceptually; the interpreter doesn't
    track them yet because the rndp slice never reads them."""

    reg: Reg
    source: Abs
    src: SourceRef


@dataclass(frozen=True)
class LoadLocal:
    """`lda/ldx/ldy :label+N` / `]label+N` — load from a *local-label-
    relative* address. The read counterpart to `StoreLocal`: local
    (`:`) and Merlin-variable (`]`) names aren't in the resolved symbol
    table, so the address stays symbolic as `(source_label, offset)`.
    The pair share a per-`Cpu` keyed byte store (`self.local`), so a
    `sta ]flag` followed by `lda ]flag` round-trips. Sets Z/N like any
    load."""

    reg: Reg
    source_label: str
    offset: int
    src: SourceRef


@dataclass(frozen=True)
class Asl:
    """`asl a` — shift accumulator left one bit. New C = old bit 7;
    new A = (A << 1) & 0xff."""

    src: SourceRef


@dataclass(frozen=True)
class Clc:
    """`clc` — clear carry."""

    src: SourceRef


@dataclass(frozen=True)
class Sec:
    """`sec` — set carry."""

    src: SourceRef


@dataclass(frozen=True)
class Nop:
    """`nop` — no operation. No registers, memory, or flags change."""

    src: SourceRef


@dataclass(frozen=True)
class FlagOp:
    """`sei`/`cli` (interrupt-disable, I) and `sed`/`cld` (decimal
    mode, D) — set or clear a processor-status flag.

    `flag` is "I" or "D"; `value` is 0 (clear) or 1 (set). We don't
    simulate interrupts. Decimal mode is resolved at lift time: POP
    turns it on around a single `sbc #1` (the BCD countdown in
    `SPECIALK.S GETMINLEFT`), and pass 1 marks that atom
    `SbcImm.decimal`. So the interpreter records `trace.i` /
    `trace.d` but nothing reads them."""

    flag: str
    value: int
    src: SourceRef


@dataclass(frozen=True)
class AdcImm:
    """`adc #imm` — A = A + imm + C (mod 256); C = overflow."""

    imm: Imm
    src: SourceRef


@dataclass(frozen=True)
class AdcAbs:
    """`adc addr` — A = A + mem[addr] + C (mod 256); C = overflow."""

    source: Abs
    src: SourceRef


# ---------------------------------------------------------------- pass-1 medium-tail atoms


@dataclass(frozen=True)
class SbcImm:
    """`sbc #imm` — A = A - imm - (1 - C) (mod 256). C = 1 means "no
    borrow needed" (the result fit without underflow); C = 0 means a
    borrow happened. Sets N, Z, C (and V, which we don't currently
    model since no branch reads it).

    Implemented in the interpreter as the standard `A + ~operand + C`
    trick so the 6502's borrow convention falls out of the same
    arithmetic the chip itself uses.

    `decimal` marks a subtract that runs between `sed` and `cld`: A and
    the operand are BCD bytes ($60 - $01 = $59)."""

    imm: Imm
    src: SourceRef
    decimal: bool = False


@dataclass(frozen=True)
class SbcAbs:
    """`sbc addr` — same as `SbcImm` but reading the subtrahend from
    memory. Pairs with `Clc`/`Sec` + `Adc*` to form 16-bit math."""

    source: Abs
    src: SourceRef


@dataclass(frozen=True)
class SbcIndirect:
    """`sbc (ptr),y` — subtract the post-indexed-indirect byte from A
    with borrow. The indirect-indexed analog of `SbcAbs`; mirrors
    `CmpIndirect`. POP's HIRES.S uses it for sprite-mask subtraction
    (`sbc (IMAGE),y`)."""

    source: IndirectY
    src: SourceRef


@dataclass(frozen=True)
class Lsr:
    """`lsr a` / `lsr` — accumulator-only logical shift right.
    `C = old A bit 0`, `A = A >> 1`. N is always 0 (the shifted-in
    bit). Z = (A == 0).

    Memory variants go through `ShiftMem(op="lsr", target=addr)`."""

    src: SourceRef


@dataclass(frozen=True)
class Rol:
    """`rol a` / `rol` — accumulator rotate left through carry.
    `new C = old A bit 7`, `new A = (A << 1) | old C`. Sets Z/N from
    the result. Symmetric with `Asl` but rotates the carry bit in
    from the bottom instead of shifting in a 0."""

    src: SourceRef


@dataclass(frozen=True)
class Ror:
    """`ror a` / `ror` — accumulator rotate right through carry.
    `new C = old A bit 0`, `new A = (A >> 1) | (old C << 7)`. Sets
    Z/N from the result. Symmetric with `Lsr` but rotates the carry
    bit in from the top instead of shifting in a 0."""

    src: SourceRef


@dataclass(frozen=True)
class ShiftMem:
    """Memory shift / rotate. `op` ∈ {"asl", "lsr", "rol", "ror"}.
    The target byte is read from memory, shifted/rotated, and
    written back. Same flag effects as the accumulator variants
    (`Asl`/`Lsr`/`Rol`/`Ror`).

    POP uses these mostly for the 16-bit-shift idiom:

        asl framepoint          ; low byte: bit 7 → C, shift left
        rol framepoint+1        ; high byte: rotate in C from low

    That two-instruction pair is a 16-bit `framepoint <<= 1`. Lifted
    pairwise as two `ShiftMem` nodes; pass 3 can fold them into the
    16-bit operation later."""

    op: str
    target: Abs
    src: SourceRef


@dataclass(frozen=True)
class MemBitOp:
    """`tsb addr` / `trb addr` — 65C02 test-and-set / test-and-reset bits.

    Both first test A's bits against the memory byte non-destructively
    (`Z = (A & mem) == 0`), then update memory: `tsb` *sets* the bits A
    selects (`mem |= A`), `trb` *resets* them (`mem &= ~A`). Only Z is
    written — N/V/C are untouched (unlike `Bit`, which also writes N/V).

    POP uses these solely on the IIgs system-speed register `$C036`
    (`FASTSPEED`/`NORMSPEED`), gated behind `lda IIGS`. Like `ShiftMem`,
    the memory write is the headline side effect, so this is never elided
    even when Z is dead."""

    op: str  # "tsb" | "trb"
    target: Abs
    src: SourceRef


@dataclass(frozen=True)
class Bit:
    """`bit operand` — bit-test. Sets:

    * `Z = (A & operand) == 0` — fusable in principle but our
      `Compare` form has no masked-equality variant, so pass 2
      leaves `bit ; beq` unfused for now.
    * `N = bit 7 of operand` — *not* of `(A & operand)`. The N flag
      reflects the OPERAND, independent of A.
    * `V = bit 6 of operand` — same as N but for bit 6. (Like
      `SbcImm`, V is conceptually written but **not currently
      tracked** in `Trace`; nothing reads it yet. `bvc`/`bvs` aren't
      lifted, so a V-dependent test would surface as `Unsupported`
      rather than silently misbehave.)

    Crucially, `bit` does NOT modify A. `Bit(Imm)` is therefore a
    pure flag-setter, eligible for elision by `pass2_struct` when
    its outputs are dead. `Bit(Abs)` is **not** elided, because the
    memory read itself can be side-effecting — `bit $c0xx` is the
    classic Apple II soft-switch idiom (speaker click, page select,
    paddle reads)."""

    source: "Imm | Abs"
    src: SourceRef


@dataclass(frozen=True)
class Pha:
    """`pha` — push A onto the 6502 stack. The interpreter models
    the stack as a Python list (`Trace.value_stack`) rather than as
    bytes at `$0100..$01ff`. PHA pushes `A`; PLA pops the most
    recently pushed byte back into A.

    The two-stack design — `Trace.value_stack` for PHA/PLA bytes,
    plus a separate `stack` local in `interp_ir1.run` for JSR/RTS
    continuation tuples — is sound when:

    1. Every callee balances its own PHA/PLA over each control path,
       so a routine's PHA bytes don't leak into its caller's frame
       — true for POP's source.
    2. No code uses the `pha; rts` "computed jump via the stack"
       idiom — true for POP's source (we grepped to confirm).

    If a future input violates either assumption we'd need full
    byte-level stack emulation with a stack pointer and the actual
    `$0100..$01ff` page in `Trace.ram`. Documented here so the
    limitation is visible at the IR1-type level, not just buried in
    the interpreter."""

    src: SourceRef


@dataclass(frozen=True)
class Pla:
    """`pla` — pop the top of the stack into A. Sets Z/N on the
    popped value. Same two-stack caveat as `Pha`."""

    src: SourceRef


@dataclass(frozen=True)
class Phy:
    """`phy` — push Y onto the stack (65C02). The Y-register analogue of
    `Pha`: it rides the same `Trace.value_stack` byte stack with the same
    balanced-push/pop caveats. POP uses it only in the IIgs control-panel
    toolbox calls (`getparam`/`setparam`), to stack the parameter for the
    `jsl $E10000` firmware call. No flag effects."""

    src: SourceRef


# ---------------------------------------------------------------- indirect addressing


@dataclass(frozen=True)
class IndirectY:
    """`(ptr),y` post-indexed indirect addressing. The CPU reads a
    16-bit pointer from `mem[ptr.addr]` (low byte) and
    `mem[ptr.addr + 1]` (high byte), then adds Y to that pointer and
    uses the result as the effective address.

    Notes:

    * On the NMOS 6502 the high-byte fetch wraps at the page boundary
      of the zero-page pointer (so `($ff),y` reads at $ff and $00).
      The interpreter follows the more permissive `(addr + 1) & 0xffff`
      rule because POP's pointers never sit at $ff and we don't want
      to surprise authors of synthetic test inputs. If the engine
      ends up exercising the wrap case we'll switch to the real
      semantics.

    * The 6502 has no `(ptr),x` form for absolute pointers, and POP's
      source never uses `(zp,x)` — pre-indexed indirect — so this
      single node type covers every indirect form we'll lift."""

    ptr: Abs


@dataclass(frozen=True)
class IndirectX:
    """`(ptr,x)` pre-indexed indirect addressing. X is added to the
    zero-page pointer *location* (with zero-page wrap), and the 16-bit
    pointer fetched from `mem[(ptr+x) & 0xff]` (low) /
    `mem[(ptr+x+1) & 0xff]` (high) is the effective address — no
    post-indexing. Contrast `IndirectY`, which adds Y to the *fetched*
    pointer. POP's UNPACK blitter uses the `lda (PAC,x)` form."""

    ptr: Abs


@dataclass(frozen=True)
class LoadIndirect:
    """`lda (ptr),y` — load A from the post-indexed indirect address.
    Sets Z/N on the loaded byte. The 6502 only has the `lda` form
    here (no `ldx`/`ldy` against `(ptr),y`), so `reg` is always A;
    we record it explicitly so the same `_affected_register` rule
    that handles `LoadAbs`/`LoadImm`/`LoadIndexed` also accepts this
    node — `lda (ptr),y ; beq L` fuses into `if a == 0 goto L`
    exactly like the other loads.

    `source` is `IndirectY` for the `(ptr),y` form or `IndirectX` for the
    pre-indexed `(ptr,x)` form."""

    reg: Reg
    source: "IndirectY | IndirectX"
    src: SourceRef


@dataclass(frozen=True)
class StoreIndirect:
    """`sta (ptr),y` — store A at the post-indexed indirect address.
    Doesn't affect flags. As with `LoadIndirect`, only `sta` exists
    for this addressing mode on stock 6502."""

    reg: Reg
    target: IndirectY
    src: SourceRef


@dataclass(frozen=True)
class CmpIndirect:
    """`cmp (ptr),y` — compute A - mem[(ptr)+Y]; set Z/N/C without
    storing. Only one site uses this in POP, but lifting it keeps
    the dump consistent with the source."""

    reg: Reg
    source: IndirectY
    src: SourceRef


# ---------------------------------------------------------------- indexed-absolute addressing


@dataclass(frozen=True)
class IndexedAbs:
    """`base,x` or `base,y` — indexed-absolute addressing as a value
    type so it can appear anywhere `Abs` does in instruction source/
    target unions. Mirrors how `LoadIndexed` / `StoreIndexed` already
    embed `(base, index)` for the load/store opcodes, but exposes it
    as a value so non-load/store ops (`cmp tbl,x`, `and table,x`,
    `adc base,y`, `ora list,y`) can also carry indexed operands.

    `index` is always `Reg.X` or `Reg.Y` on the 6502; the IR
    enforces that at construction by the lifter (`_parse_indexed`)."""

    base: Abs
    index: Reg


@dataclass(frozen=True)
class CmpIndexed:
    """`cmp base,x` or `cmp base,y` — compare A against the byte at
    `mem[base + idx_reg]`. Sets Z/N/C without storing. Same fusion
    rules as `CmpAbs` (`bcs`/`bcc` → `>=`/`<`, `beq`/`bne` →
    `==`/`!=`), so chains like

        cmp tbl,x
        bne :next

    fuse cleanly into `if a != *tbl[x] goto :next`.

    Limited to `cmp` on stock 6502: `cpx`/`cpy` have no abs-indexed
    addressing mode (zero-page-only). `reg` is therefore always
    `Reg.A`; the lifter rejects `cpx tbl,y` / `cpy tbl,x` as
    `Unsupported` rather than synthesising a CmpIndexed for them.
    The field is kept for shape consistency with `CmpAbs` / `CmpImm`,
    not to imply cpx/cpy coverage."""

    reg: Reg
    base: Abs
    index: Reg
    src: SourceRef


@dataclass(frozen=True)
class AdcIndexed:
    """`adc base,x` or `,y` — A += mem[base + idx_reg] + C. Mirror of
    `AdcAbs` for the indexed addressing mode. Used by POP's
    arithmetic helpers (`adc BarL,y` etc.)."""

    base: Abs
    index: Reg
    src: SourceRef


@dataclass(frozen=True)
class SbcIndexed:
    """`sbc base,x` or `,y` — same shape as `AdcIndexed` but
    subtracts with borrow. Pairs with `SbcAbs` / `SbcImm` for the
    other addressing modes already lifted."""

    base: Abs
    index: Reg
    src: SourceRef


# ---------------------------------------------------------------- pass-1 long-tail atoms


@dataclass(frozen=True)
class LocalRef:
    """A `:label+N` / `]label+N` reference whose address stays
    symbolic (local labels aren't in the resolved symbol table).
    Used as an `IncTarget`/`DecTarget` target for self-modifying-code
    operand bumps — `inc :smod+2` advances the high byte of the
    instruction operand labelled `:smod`. The store analog is
    `StoreLocal`; the interpreter routes both through the
    `Trace.code_patches` side channel."""

    label: str
    offset: int


@dataclass(frozen=True)
class OpVarRef:
    """Target of an `inc`/`dec` on a *recognised* SMC operand variable —
    the read-modify-write analog of `StoreOpVar` / `StoreOpAddr`. Pass 3's
    SMC recognition rewrites an `IncTarget`/`DecTarget` whose `LocalRef`
    names an operand-var site into this form. `name` is the operand
    variable; `half` is `None` (the immediate operand byte → field
    `<name>`) or `"lo"` / `"hi"` (an address operand byte → `<name>_lo` /
    `<name>_hi`). The interpreter bumps the same `operand_vars` /
    `operand_addr_lo`/`_hi` slot the matching store writes and the patched
    instruction reads, so the bump actually takes effect."""

    name: str
    half: str | None


@dataclass(frozen=True)
class IncTarget:
    """`inx` / `iny` / `inc addr` / `inc :label+N` — add 1 to a
    register, memory location, or self-modifying-code operand byte.
    Sets Z/N on the result; does NOT touch C. `target` is a `Reg`
    (X or Y — `ina` doesn't exist on stock 6502), an `Abs` for memory
    counters, an `IndexedAbs` for the `inc addr,x` indexed form, a
    `LocalRef` for an unrecognised SMC operand bump, or an `OpVarRef`
    once pass-3 SMC recognition connects it to an operand variable."""

    target: "Reg | Abs | IndexedAbs | LocalRef | OpVarRef"
    src: SourceRef


@dataclass(frozen=True)
class DecTarget:
    """`dex` / `dey` / `dec addr` / `dec :label+N` / `dec addr,x` — same
    as `IncTarget` but decrement. Sets Z/N; does NOT touch C."""

    target: "Reg | Abs | IndexedAbs | LocalRef | OpVarRef"
    src: SourceRef


@dataclass(frozen=True)
class Transfer:
    """`tax` / `tay` / `txa` / `tya` — copy one register into another.
    Sets Z/N based on the destination value. The 6502 has no
    accumulator↔X+Y transfers via memory in this set; we never
    emit one for `tsx`/`txs` here since the stack pointer is
    modelled separately by the interpreter."""

    src_reg: Reg
    dst_reg: Reg
    src: SourceRef


@dataclass(frozen=True)
class Bitwise:
    """`and` / `ora` / `eor` against A. `op` ∈ {"and", "or", "eor"}.
    `source` is `Imm` (immediate operand), `Abs` (memory), or
    `IndirectY` (`(ptr),y` post-indexed indirect — added for the
    `and (ptr),y` / `ora (ptr),y` patterns POP uses for masked
    sprite blits). Updates A and Z/N; does NOT touch C.

    POP uses these heavily for flag-mask tests. The classic
    `and #fcheckmark ; beq ]rts` lowers to two IR items in order:

        a = a & fcheckmark            # Bitwise (mutates A, sets Z/N)
        if a == 0 goto ]rts           # If (reads Z of post-and A)

    Pass 2's fuser collapses the `Bitwise + Branch` pair into the
    structured `If` shown above. The fused Compare always tests
    against `0`; the mask is preserved by the prior `Bitwise` body
    item (still visible in the dump). Semantically this is the
    same as `if (a & fcheckmark) == 0 goto ]rts`, just expressed
    as two statements because pass-2's Compare doesn't have an
    embedded-expression form."""

    op: str
    # `IndexedAbs` extends the union for `and table,x` / `ora list,y`
    # / `eor mask,x` patterns POP uses for table-driven blits and
    # parallel-array bit checks.
    source: "Imm | Abs | IndirectY | IndexedAbs"
    src: SourceRef


@dataclass(frozen=True)
class LoadIndexed:
    """`lda/ldx/ldy base,idx` — load from `mem[base + idx_reg]`.

    The 6502 has separate forms for `,x` and `,y`; we just record the
    index register on the IR node. Loads also conceptually set Z/N
    based on the loaded value; the interpreter updates `Trace.z` /
    `Trace.n` so subsequent branches can read them."""

    reg: Reg
    base: Abs
    index: Reg          # always X or Y
    src: SourceRef


@dataclass(frozen=True)
class StoreIndexed:
    """`sta/stx/sty base,idx` — store register at `mem[base + idx_reg]`.
    Doesn't affect flags."""

    reg: Reg
    base: Abs
    index: Reg
    src: SourceRef


@dataclass(frozen=True)
class CmpImm:
    """`cmp #imm` / `cpx #imm` / `cpy #imm` — compute `reg - imm`,
    don't store; set Z, N, and C (C is set when there's no borrow,
    i.e. when `reg >= imm`)."""

    reg: Reg
    imm: Imm
    src: SourceRef


@dataclass(frozen=True)
class CmpAbs:
    """`cmp addr` / `cpx addr` / `cpy addr` — same semantics as
    `CmpImm`, but the operand is read from memory."""

    reg: Reg
    source: Abs
    src: SourceRef


@dataclass(frozen=True)
class CmpLocal:
    """`cmp/cpx/cpy :label+N` / `]label+N` — compare a register against a
    byte read from a *local-label-relative* address. Same flag effect as
    `CmpAbs` (sets Z/N/C, leaves registers alone); the operand is read
    from the shared local byte store (`self.local`) that `StoreLocal`
    writes, mirroring `LoadLocal`."""

    reg: Reg
    source_label: str
    offset: int
    src: SourceRef


@dataclass(frozen=True)
class Branch:
    """Conditional control transfer. `cond` is the 6502 flag combination
    encoded as the suffix of the original mnemonic — `eq` (Z=1),
    `ne` (Z=0), `cc` (C=0), `cs` (C=1), `pl` (N=0), `mi` (N=1),
    `vc` (V=0), `vs` (V=1).

    Pass 1 always emits `target` as a label name. The lifter places the
    `Label` items inside the routine body when it walks past a labeled
    code line, so `_find_label_index` in the interpreter can resolve
    them. Cross-routine branches in the upstream source are rare —
    they'll surface as InterpError until the lifter handles them.
    """

    cond: str
    target: str
    src: SourceRef


# ---------------------------------------------------------------- IR2 atoms
#
# Pass 2 fuses `CmpImm/CmpAbs + Branch` pairs into a single `If` node
# whose `Compare` carries an explicit operator. Same data, fewer items,
# and the interpreter can evaluate the condition without consulting
# flag state. The IR2 nodes live in the same union so a `Routine` can
# mix fused and unfused items where fusion isn't yet possible.


@dataclass(frozen=True)
class Compare:
    """Structured comparison: `reg <op> rhs`. `op` is one of `==`, `!=`,
    `<`, `>=` (unsigned), `<0`, `>=0` (sign tests with no rhs).

    `rhs` carries the right-hand operand. For sign tests (`<0`, `>=0`)
    it's `None`. For value comparisons it's an `Imm` (`cmp #k`) or an
    `Abs` (`cmp addr`)."""

    reg: Reg
    op: str
    # `IndexedAbs` joined the union so `cmp tbl,x ; bne :L` fuses
    # cleanly into `if a != *(tbl + x) goto :L`. Without it the
    # indexed cmp would stay unfused even when the addressing mode
    # is otherwise well-handled.
    rhs: "Imm | Abs | IndexedAbs | None"


@dataclass(frozen=True)
class If:
    """`if Compare goto target` — structured conditional branch.

    Replaces a `CmpImm/CmpAbs` followed immediately by a `Branch` in
    the lifted body. Semantics are identical to the original 6502
    sequence but the interpreter doesn't need to read Z/C from prior
    state — the Compare is self-contained."""

    cond: Compare
    target: str
    src: SourceRef


@dataclass(frozen=True)
class Unsupported:
    """An opcode the current lifter does not yet model. We keep it in
    the IR so dumps stay aligned with the source and so pass-2 reports
    can highlight exactly what still needs lifting."""

    mnemonic: str
    operand: str | None
    src: SourceRef


# 65816-only instructions (absent on the 6502 / 65C02). POP uses these
# solely in Apple IIgs code paths gated behind `lda IIGS` and bracketed by
# Merlin's `xc`/`xc off` — native-mode setup, bank registers, and the
# `mvn` block move for the Super Hires picture/palette. They're inert on
# the stock-Apple-II target we lift, so we mark them as intentional
# out-of-scope platform stubs rather than generic unknown opcodes. (65C02
# ops like `phy`/`tsb`/`trb` are *not* here — they're modellable later.)
OPS_65816 = frozenset({
    "xce", "rep", "sep", "mvn", "mvp", "phb", "plb", "phk", "phd", "pld",
    "tcd", "tdc", "tcs", "tsc", "txy", "tyx", "jml", "jsl", "rtl", "brl",
    "cop", "per", "wdm", "xba", "pei", "pea",
    # 65816 24-bit absolute stores. POP uses `stlx` (the `,x`-indexed form
    # of `stl`) in `UNPACK/FADEIN`'s IIgs SHR scan-line-clear loop.
    "stl", "stlx",
})


def is_65816(mnemonic: str) -> bool:
    """True if `mnemonic` is a 65816-only opcode — an IIgs-platform op the
    lifter deliberately leaves as an out-of-scope stub (see `OPS_65816`)."""
    return mnemonic in OPS_65816


Instr = (
    LoadImm | StoreAbs | Goto | Return | Call
    | LoadAbs | Asl | Clc | Sec | AdcImm | AdcAbs
    | LoadIndexed | StoreIndexed | CmpImm | CmpAbs | Branch
    | If
    | IncTarget | DecTarget | Transfer | Bitwise
    | LoadIndirect | StoreIndirect | CmpIndirect
    | SbcImm | SbcAbs | Lsr | Bit
    | Pha | Pla | Phy | MemBitOp
    | CmpIndexed | AdcIndexed | SbcIndexed
    | Rol | Ror | ShiftMem
    | StoreLocal | LoadLocal | CmpLocal | StoreOpVar | StoreOpAddr | SbcIndirect
    | Nop | FlagOp
    | Unsupported
)
Item = Label | Instr


# ---------------------------------------------------------------- routines


@dataclass
class Routine:
    """A single lifted routine.

    `entry_aliases` lists every label *other than* `name` that resolves
    to this routine's first instruction. Merlin allows several labels on
    consecutive lines before a single opcode (e.g. `DoBlock` / `DoUp`);
    they collapse into one routine here. `body` interleaves `Label`
    markers and `Instr` nodes.
    """

    name: str
    entry_aliases: list[str] = field(default_factory=list)
    body: list[Item] = field(default_factory=list)

    def all_entry_names(self) -> set[str]:
        return {self.name, *self.entry_aliases}

    def label_names(self) -> set[str]:
        out = self.all_entry_names()
        for item in self.body:
            if isinstance(item, Label):
                out.add(item.name)
        return out


@dataclass
class ModuleIR1:
    """All routines lifted from a single `.S` file."""

    name: str  # e.g. "AUTO"
    file: str  # full path
    routines: list[Routine] = field(default_factory=list)

    def find(self, name: str) -> Routine | None:
        for r in self.routines:
            if name in r.all_entry_names():
                return r
        return None


# ---------------------------------------------------------------- pretty-print
#
# Used by the CLI and snapshot tests. Format is deliberately readable
# rather than canonical IR — pass 2 will define its own dump format.


_NUMERIC_IMM_RE = re.compile(
    # `#$ff`, `#%01010101`, `#-1`, `#42` — anything that's just a
    # number after the `#` (with optional `<`/`>` byte operator).
    r"^#[<>]?[\s]*[-+]?(?:\$[0-9a-fA-F]+|%[01]+|\d+)\s*$"
)


def _fmt_imm(imm: Imm) -> str:
    """Render an immediate operand for the IR1 dump.

    Pure-numeric Merlin sources (`#$06`, `#42`, `#-1`) get normalised
    to the `#0x..` hex form so the dump stays consistent. But when the
    text references a *symbol* (e.g. `#shadpos6a`, `#<MoreBytes`,
    `#>jumptable+1`), preserving that name is more useful than showing
    the synthetic-address byte that pass-0 happens to have assigned.
    Reviewers can still see the resolved value via `imm.value` in the
    object, but for visual scanning the symbol carries the engineering
    intent — what code in 1989 called the address by its name, not by
    its assembled offset.

    `.strip()` covers belt-and-suspenders whitespace from synthetic
    test fixtures; pass-0's lexer already removes `;` comments and
    leading/trailing whitespace from operands, so the call is a
    no-op in normal CLI usage.
    """
    if imm.opvar is not None:
        # Self-modifying-code operand variable — render the mutable name
        # rather than the placeholder byte the source happened to assemble.
        return f"#{{{imm.opvar}}}"
    if _NUMERIC_IMM_RE.match(imm.text or ""):
        return f"#{imm.value & 0xff:#04x}"
    return imm.text.strip()


def _fmt_abs(a: Abs) -> str:
    if a.opvar is not None:
        # SMC address operand: show the patched-operand variable and the
        # assembled fallback address.
        return f"{{{a.opvar}}}@{a.addr:#06x}"
    return f"{a.name}@{a.addr:#06x}"


def _fmt_compare(c: Compare) -> str:
    if c.rhs is None:
        # Sign test: `a < 0` or `a >= 0`.
        return f"{c.reg} {c.op}"
    if isinstance(c.rhs, Imm):
        return f"{c.reg} {c.op} {_fmt_imm(c.rhs)}"
    if isinstance(c.rhs, IndexedAbs):
        return f"{c.reg} {c.op} *({_fmt_abs(c.rhs.base)} + {c.rhs.index})"
    return f"{c.reg} {c.op} *{_fmt_abs(c.rhs)}"


def format_item(item: Item) -> str:
    if isinstance(item, Label):
        return f"{item.name}:"
    if isinstance(item, LoadImm):
        return f"  {item.reg} = {_fmt_imm(item.imm)}                  ; {item.src.short()}"
    if isinstance(item, LoadAbs):
        return f"  {item.reg} = *{_fmt_abs(item.source)}        ; {item.src.short()}"
    if isinstance(item, StoreAbs):
        return f"  *{_fmt_abs(item.target)} = {item.reg}            ; {item.src.short()}"
    if isinstance(item, StoreLocal):
        loc = item.target_label if item.offset == 0 else f"{item.target_label}+{item.offset}"
        return f"  patch *{loc} = {item.reg}            ; {item.src.short()}"
    if isinstance(item, LoadLocal):
        loc = item.source_label if item.offset == 0 else f"{item.source_label}+{item.offset}"
        return f"  {item.reg} = *{loc}            ; {item.src.short()}"
    if isinstance(item, StoreOpVar):
        return f"  opvar {item.name} = {item.reg}            ; {item.src.short()}"
    if isinstance(item, StoreOpAddr):
        return f"  opaddr {item.name}.{item.half} = {item.reg}            ; {item.src.short()}"
    if isinstance(item, Asl):
        return f"  a = a << 1                       ; {item.src.short()}"
    if isinstance(item, Clc):
        return f"  c = 0                            ; {item.src.short()}"
    if isinstance(item, Sec):
        return f"  c = 1                            ; {item.src.short()}"
    if isinstance(item, Nop):
        return f"  nop                              ; {item.src.short()}"
    if isinstance(item, FlagOp):
        return f"  {item.flag.lower()} = {item.value}                            ; {item.src.short()}"
    if isinstance(item, AdcImm):
        return f"  a = a + {_fmt_imm(item.imm)} + c              ; {item.src.short()}"
    if isinstance(item, AdcAbs):
        return f"  a = a + *{_fmt_abs(item.source)} + c    ; {item.src.short()}"
    if isinstance(item, SbcImm):
        bcd = " [bcd]" if item.decimal else ""
        return f"  a = a - {_fmt_imm(item.imm)} - (1 - c){bcd}        ; {item.src.short()}"
    if isinstance(item, SbcAbs):
        return f"  a = a - *{_fmt_abs(item.source)} - (1 - c) ; {item.src.short()}"
    if isinstance(item, SbcIndirect):
        return (
            f"  a = a - *({_fmt_abs(item.source.ptr)})[y] - (1 - c)"
            f"   ; {item.src.short()}"
        )
    if isinstance(item, Lsr):
        return f"  a = a >> 1                       ; {item.src.short()}"
    if isinstance(item, Rol):
        return f"  a = (a << 1) | c                 ; {item.src.short()}"
    if isinstance(item, Ror):
        return f"  a = (a >> 1) | (c << 7)          ; {item.src.short()}"
    if isinstance(item, ShiftMem):
        sym = {
            "asl": "<<",
            "lsr": ">>",
            "rol": "<rol",
            "ror": "ror>",
        }[item.op]
        return f"  *{_fmt_abs(item.target)} {sym}= 1                 ; {item.src.short()}"
    if isinstance(item, Bit):
        rhs = _fmt_imm(item.source) if isinstance(item.source, Imm) else f"*{_fmt_abs(item.source)}"
        return f"  bit {rhs}                ; {item.src.short()}"
    if isinstance(item, Pha):
        return f"  push a                           ; {item.src.short()}"
    if isinstance(item, Pla):
        return f"  a = pop                          ; {item.src.short()}"
    if isinstance(item, Phy):
        return f"  push y                           ; {item.src.short()}"
    if isinstance(item, MemBitOp):
        sym = "|= a" if item.op == "tsb" else "&= ~a"
        return f"  *{_fmt_abs(item.target)} {sym}                 ; {item.src.short()}"
    if isinstance(item, LoadIndexed):
        return (
            f"  {item.reg} = *({_fmt_abs(item.base)} + {item.index})"
            f"   ; {item.src.short()}"
        )
    if isinstance(item, StoreIndexed):
        return (
            f"  *({_fmt_abs(item.base)} + {item.index}) = {item.reg}"
            f"   ; {item.src.short()}"
        )
    if isinstance(item, CmpImm):
        return f"  cmp {item.reg}, {_fmt_imm(item.imm)}              ; {item.src.short()}"
    if isinstance(item, CmpAbs):
        return f"  cmp {item.reg}, *{_fmt_abs(item.source)}    ; {item.src.short()}"
    if isinstance(item, CmpLocal):
        loc = item.source_label if item.offset == 0 else f"{item.source_label}+{item.offset}"
        return f"  cmp {item.reg}, *{loc}    ; {item.src.short()}"
    if isinstance(item, Branch):
        return f"  if {item.cond} goto {item.target}       ; {item.src.short()}"
    if isinstance(item, If):
        return f"  if {_fmt_compare(item.cond)} goto {item.target}  ; {item.src.short()}"
    if isinstance(item, Call):
        return f"  call {item.target}                  ; {item.src.short()}"
    if isinstance(item, Goto):
        kw = "tail_call" if item.kind == "tail_call" else "goto"
        return f"  {kw} {item.target}                ; {item.src.short()}"
    if isinstance(item, Return):
        return f"  return                           ; {item.src.short()}"
    if isinstance(item, (IncTarget, DecTarget)):
        if isinstance(item.target, Reg):
            tgt = str(item.target)
        elif isinstance(item.target, OpVarRef):
            half = f".{item.target.half}" if item.target.half else ""
            tgt = f"opvar {item.target.name}{half}"
        elif isinstance(item.target, LocalRef):
            loc = item.target.label
            if item.target.offset != 0:
                loc = f"{loc}+{item.target.offset}"
            tgt = f"patch *{loc}"
        elif isinstance(item.target, IndexedAbs):
            tgt = f"*({_fmt_abs(item.target.base)} + {item.target.index})"
        else:
            tgt = f"*{_fmt_abs(item.target)}"
        sym = "+= 1" if isinstance(item, IncTarget) else "-= 1"
        return f"  {tgt} {sym}                         ; {item.src.short()}"
    if isinstance(item, Transfer):
        return f"  {item.dst_reg} = {item.src_reg}                            ; {item.src.short()}"
    if isinstance(item, Bitwise):
        sym = {"and": "&", "or": "|", "eor": "^"}[item.op]
        if isinstance(item.source, Imm):
            rhs = _fmt_imm(item.source)
        elif isinstance(item.source, IndirectY):
            rhs = f"*({_fmt_abs(item.source.ptr)})[y]"
        elif isinstance(item.source, IndexedAbs):
            rhs = f"*({_fmt_abs(item.source.base)} + {item.source.index})"
        else:
            rhs = f"*{_fmt_abs(item.source)}"
        return f"  a = a {sym} {rhs}              ; {item.src.short()}"
    if isinstance(item, CmpIndexed):
        return (
            f"  cmp {item.reg}, *({_fmt_abs(item.base)} + {item.index})"
            f"   ; {item.src.short()}"
        )
    if isinstance(item, AdcIndexed):
        return (
            f"  a = a + *({_fmt_abs(item.base)} + {item.index}) + c"
            f"   ; {item.src.short()}"
        )
    if isinstance(item, SbcIndexed):
        return (
            f"  a = a - *({_fmt_abs(item.base)} + {item.index}) - (1 - c)"
            f"   ; {item.src.short()}"
        )
    if isinstance(item, LoadIndirect):
        idx = "x" if isinstance(item.source, IndirectX) else "y"
        form = (
            f"*({_fmt_abs(item.source.ptr)},x)" if idx == "x"
            else f"*({_fmt_abs(item.source.ptr)})[y]"
        )
        return f"  {item.reg} = {form}   ; {item.src.short()}"
    if isinstance(item, StoreIndirect):
        return (
            f"  *({_fmt_abs(item.target.ptr)})[y] = {item.reg}"
            f"   ; {item.src.short()}"
        )
    if isinstance(item, CmpIndirect):
        return (
            f"  cmp {item.reg}, *({_fmt_abs(item.source.ptr)})[y]"
            f"   ; {item.src.short()}"
        )
    if isinstance(item, Unsupported):
        op = item.operand if item.operand else ""
        if is_65816(item.mnemonic):
            return (
                f"  {item.mnemonic} {op}            "
                f"; 65816/IIgs op (not modeled) — {item.src.short()}"
            )
        if item.mnemonic == "usr":
            # POP's wiring of Merlin's user-hook to RW18 (see
            # `vendor/pop-apple2/04 Support/MakeDisk/USR18.S`):
            # `usr <BbundID>,<track>,<offset>,<length>` is a pass-2 disk
            # write of the just-assembled module, no bytes emitted into
            # the binary. The line stays in the dump so the build-time
            # intent at each site is visible.
            return (
                f"  {item.mnemonic} {op}            "
                f"; build-time RW18 disk write (no bytes emitted) — "
                f"{item.src.short()}"
            )
        return f"  ??? {item.mnemonic} {op}            ; {item.src.short()}"
    raise TypeError(f"unknown IR1 item: {type(item)}")


def format_routine(r: Routine) -> str:
    header = f"fn {r.name}"
    if r.entry_aliases:
        header += f"  (aka {', '.join(r.entry_aliases)})"
    out = [header + " {"]
    for item in r.body:
        out.append(format_item(item))
    out.append("}")
    return "\n".join(out)


def _portable_path(file: str) -> str:
    """Strip everything up to and including `vendor/pop-apple2/` so the
    dumped path matches across machines/CI checkouts. Falls back to the
    basename if the marker isn't present.

    We replace backslashes with forward slashes before applying the
    marker logic so Windows-style inputs are handled even when the
    interpreter is running on POSIX (where `PurePath` won't recognise
    `\\` as a separator)."""
    posix = file.replace("\\", "/")
    marker = "vendor/pop-apple2/"
    idx = posix.find(marker)
    if idx >= 0:
        return posix[idx + len(marker):]
    return posix.rsplit("/", 1)[-1]


def format_module(m: ModuleIR1) -> str:
    parts = [f"; module {m.name} from {_portable_path(m.file)}"]
    for r in m.routines:
        parts.append("")
        parts.append(format_routine(r))
    return "\n".join(parts) + "\n"
