# Copy protection — strip it during the lift

The vendored upstream (`vendor/pop-apple2`, a pin of
`widemeadows/Prince-of-Persia-Apple-II`) is the **3.5"-only** recovered
source. The 3.5" retail disk was not copy-protected, so the protection
*setup* code lives only in the 5.25" build under `04 Support/`, which is
out of scope. The protection *checks*, however, are scattered through the
in-scope game files. A faithful lift reproduces those checks against memory
that nothing ever writes, which silently steers the game into its own
anti-piracy sabotage paths.

## The `redherring` trap

| What | Where | In scope? |
|------|-------|-----------|
| `redherring` declared (`ds 1`) | `01 POP Source/Source/GAMEEQ.S:515` | yes |
| `redherring2` declared (`ds 1`) | `01 POP Source/Source/EQ.S:465` | yes |
| Both **written** | `04 Support/MakeDisk/S/MASTER525.S:193,336` | **no** (5.25" master) |
| 1st check reads them | `01 POP Source/Source/TOPCTRL.S:1559-1560` (`lda redherring` / `eor redherring2`) | yes |

In our lift the two variables are read but never assigned, so the
`eor` produces garbage and the "passed copy protection" branch
(`TOPCTRL.S:1567`) is not taken.

## The sabotage layers

The protection is staged: a check runs early, but the visible failure is
delayed several levels so a naive bypass looks fine at first. Named by the
"colour" comments in the source:

| Layer | Refs | Delayed effect (per Ferrie) |
|-------|------|------------------------------|
| 1st check (`redherring`) | `TOPCTRL.S:1557-1567` | gates later levels |
| `yellowcheck` / "Yellow" | `TOPCTRL.S:399,1703`, `GAMEBG.S:1144` | — |
| `purpleflag` / purple | `TOPCTRL.S:1549`, `GRAFIX.S:519` | — |
| `timebomb` (2nd-level) | `SUBS.S:1596` | corrupt gfx / crash later |
| crash payload | `SUBS.S:1121` (`lda #120 ;crash (copy protect)`) | hard crash |

Observed symptoms when bypassed the wrong way (from Peter Ferrie's
2-side 16-sector writeup — see ref at the end): corrupted graphics on
level 4, crash into text mode on level 7, hang with corrupted graphics
on level 14 (the reunion scene).

## What we do about it

The source already gates protection code behind a Merlin assembly equate:

```
CopyProtect = 1        ; 01 POP Source/Source/GRAFIX.S:2
  do CopyProtect       ; ... GRAFIX.S:442, etc.
```

Lift strategy:

- Treat `CopyProtect` as **0** in pass 0, so `do CopyProtect` / `fin`
  conditional-assembly regions are dropped before they reach IR1.
- For protection checks *not* guarded by that equate (e.g. the
  `redherring` `eor` in `TOPCTRL.S`), excise the check and force the
  "passed" path.
- Add a difftest guard asserting no `redherring`, `yellowcheck`,
  `purpleflag`, `timebomb`, or the `#120` crash store survive into IR1.

## Is anything missing from the sources?

Peter Ferrie notes that "rebuilt from source" disk images shipped with
truncated graphics data and a missing track `$11` on side B. That is about
those disk images. What the vendored tree has and lacks:

| What | State |
|------|-------|
| Levels 0-14 | Complete; both copies in the tree are identical. |
| Characters (`IMG.CHTAB1-7`) | Complete; no picture is cut off. |
| Dungeon and palace backgrounds | Complete: `01 POP Source/Images/IMG.BGTAB{1,2}.{DUN,PAL}`, with identical copies in `04 Support/DRAZ/I`. |
| Third background set (levels 7-9, 12, 13) | No file of its own: it is the dungeon again, see below. |
| Songs, title / prologue / epilogue pictures | Missing; only on the disk (`pop play --disk`). |

### Drafts are not truncated files

Until December 2026 the port loaded `04 Support/DRAZ/IP/IMG.BGTAB.*`. Those are
older drafts, with 1x1 stand-ins for pictures not drawn yet: `0x1b` (`looseb`)
and `0x6f` in `TWR1` and `RED1`. We took that for truncation and patched around
it (#109, #112, #113). The final tables have those pictures, along with the
sword on the floor and seamless palace floors.

### The third background set

`MISC.S:772 bgset1` gives levels 7-9, 12 and 13 a set of their own, on disk
tracks 7-9. It is a second copy of the dungeon set. An image of the original
3.5" disk shows it: tracks 7-9 of side B and tracks 5, 6 and 18 of side A are the
same but for one byte, the picture count, which the game does not need. The
sources had hinted at it:

- The code only asks "is it the palace?" (`FRAMEADV.S`, `MOVER.S`,
  `GRAFIX.S`); set 2 is handled like the dungeon.
- The dungeon set (tracks 5, 6, 18) cannot be on side B, as `ch4trk` puts a
  character set on track 5 there. Side B needs its own copy. Level 3 is on
  side B too, but still has the dungeon in memory from level 2.
- The draft `TWR1` differs from the draft `DUN1` in four of 126 pictures, two
  of them stand-ins.

On that disk the levels are also byte for byte those of the vendored tree.

Ref: <https://pferrie.epizy.com/misc/lowlevel14.htm> (Peter Ferrie,
"Old School Hacks of the New School Hacks #14" — POP protection
writeup).
