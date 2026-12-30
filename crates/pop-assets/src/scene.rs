//! Per-room scene compositor — turns one [`crate::level::Room`] into
//! a 280×192 RGBA frame using the biome's `IMG.BGTAB.*` sprites.
//!
//! Mirrors the Apple II background renderer in
//! `vendor/pop-apple2/01 POP Source/Source/FRAMEADV.S` (around the
//! `SURE` and `RedBlockSure` labels), but does the compositing in CPU
//! bytes — no $2000-page interleaving, no draw planes — and then
//! scan-converts via [`crate::hires::render_linear`] at the end.
//!
//! # What's modelled
//!
//! * Per-cell A/B/C/D/front pieces with the masks from
//!   [`crate::bgdata`]. `domaskb` (left's `MASK_B` AND'd into the
//!   current D-strip) runs at the end of `draw_c`, BEFORE `draw_b`,
//!   matching `FRAMEADV.S:906`.
//! * Left-neighbour and below-left-neighbour adjacency: when rendering
//!   cell (col, row) we pick up the left tile's B-section and the
//!   below-left tile's C-section, exactly as `RedBlockSure` does.
//! * Cross-room context: if the room being rendered has a left / below
//!   / above neighbour wired in the [`crate::level::Level`] graph, we
//!   read their edge tiles too so edges don't lose detail.
//! * The "ceiling row" D-pass that draws the bottom row of the room
//!   above (FRAMEADV.S:113-178).
//! * Biome-aware back-wall variants (`SPACE_B` / `FLOOR_B`) and
//!   conditional palace `B_STRIPE`.
//! * Multi-variant blocks / panels (`BLOCK_*` / `PANEL_*`) keyed off
//!   `Tile::variant`.
//! * At-rest "movable" pieces: torch flame (`drawtorchb`), loose-floor
//!   B-edge (`drawlooseb`), closed-gate vertical bars (`drawgateb`),
//!   gate top piece into the cell above (`drawgatec` via `draw_mc`),
//!   the exit-door stack + stairs + top-repair (`drawexitb`), and the
//!   slicer's retracted mechanism + front face (`drawslicera` /
//!   `drawslicerf` via `draw_ma` / `draw_front`). The stairs piece is
//!   suppressed in the prince's start room, matching the
//!   `cmp KidStartScrn beq :nostairs` branch in `FRAMEADV.S:1635`.
//! * Loose-floor visual fix: `LOOSE_A[0]` + `LOOSE_D[0]` substituted
//!   for the empty `PIECE_A` / `PIECE_D` so the editor doesn't show
//!   blank cells where breakable tiles live.
//!
//! # What's not modelled (yet)
//!
//! Mid-animation frames cycle under [`Anim::traps`] (a non-physical editor
//! preview): torch flame (ambient), spike/slicer extend-retract, the
//! loose-floor wobble (`LOOSE_A`/`LOOSE_D` frames + `LOOSE_B_Y` bob), and the
//! gate grill / exit door rising open and shut (#111).

// Tile / pixel coordinates here are bounded (≤ 280×192 + small
// neighbour deltas); casts between i32 / usize / u8 are exact for the
// inputs this module ever sees.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use crate::bgdata::{
    Biome, PieceRef, ARCHPANEL, BLOCK_B, BLOCK_BOT_ROW, BLOCK_C, BLOCK_D, BLOCK_FR, BUBBLES,
    B_STRIPE, CELL_WIDTH_BYTES, CU_MASK, CU_PIECE, CU_POST, DOOR, DOOR_MASK, D_HEIGHT, FLOOR_B,
    FLOOR_B_Y, FRONT_I, FRONT_X, FRONT_Y, GATE_8B, GATE_8C, GATE_B1, GATE_BOT_ORA, GATE_BOT_STA,
    GATE_C_MASK, LOOSE_A, LOOSE_B, LOOSE_B_Y, LOOSE_D, MASK_A, MASK_B, METER_BLANK, METER_BULLET,
    PANEL_B, PANEL_B0_SENTINEL, PANEL_C, PANEL_C0_SENTINEL, PIECE_A, PIECE_A_Y, PIECE_B, PIECE_B_Y,
    PIECE_C, PIECE_D, ROOM_HEIGHT_PX, ROOM_WIDTH_BYTES, SLICER_BOT, SLICER_BOT2, SLICER_FRNT,
    SLICER_GAP, SLICER_RET, SLICER_SEQ, SLICER_TOP, SPACE_B, SPACE_B_Y, SPECIAL_FLASK, SPIKE_A,
    SPIKE_B, SPIKE_EXT, STAIRS, SWORDGLEAM0, SWORDGLEAM1, TOP_REPAIR, TORCH_FLAME,
};
use crate::draz::image_table::{self, Image, ImageTable};
use crate::hires::{self, Frame, RenderMode};
use crate::level::{Level, Room, Tile, TileKind, ROOM_HEIGHT, ROOM_WIDTH};
use crate::sprite::{draw_character, Cel};

/// The two `IMG.BGTAB.*` image tables for one biome.
///
/// Both are needed because piece-ID bit 7 selects between them
/// (`PieceRef::resolve`). For a given level: `table1` ↔
/// `IMG.BGTAB.{biome}1`, `table2` ↔ `IMG.BGTAB.{biome}2`.
#[derive(Clone, Debug)]
pub struct BiomeTables {
    /// The biome these tables belong to.
    pub biome: Biome,
    /// First image table (sprite IDs `1..=0x7E`).
    pub table1: ImageTable,
    /// Second image table (sprite IDs `0x81..=0xFE`).
    pub table2: ImageTable,
    /// Optional fallback biome. When a sprite in this biome resolves to
    /// a truncated 3.5"-rebuild placeholder (see [`is_placeholder`]),
    /// [`Self::resolve`] substitutes the same sprite from this fallback
    /// — the editor attaches a complete dungeon set so tower-biome rooms
    /// render correctly despite the #112 truncation. `None` keeps the
    /// faithful (truncated) behaviour. See `docs/copy-protection.md`.
    fallback: Option<Box<BiomeTables>>,
}

impl BiomeTables {
    /// Load both tables from `DRAZ/IP/IMG.BGTAB.{biome}{1,2}` under
    /// `data_root`. Errors bubble up unchanged from the
    /// [`crate::draz::image_table`] parser.
    ///
    /// # Errors
    ///
    /// Returns the underlying [`image_table::ParseError`] if
    /// either table file is missing or malformed.
    pub fn load(
        data_root: &std::path::Path,
        biome: Biome,
    ) -> Result<Self, image_table::ParseError> {
        let (n1, n2) = biome.bgtab_filenames();
        let dir = data_root.join("DRAZ").join("IP");
        let table1 = ImageTable::from_file(dir.join(n1))?;
        let table2 = ImageTable::from_file(dir.join(n2))?;
        Ok(Self {
            biome,
            table1,
            table2,
            fallback: None,
        })
    }

    /// Attach a `fallback` biome whose sprites are substituted for any
    /// truncated placeholder in this biome (see the `fallback` field).
    /// Chainable; replaces any existing fallback.
    #[must_use]
    pub fn with_fallback(mut self, fallback: BiomeTables) -> Self {
        self.fallback = Some(Box::new(fallback));
        self
    }

    /// Raw table lookup for `piece_id`, no truncation handling.
    fn raw_lookup(&self, piece_id: u8) -> Option<&Image> {
        match PieceRef::resolve(piece_id)? {
            PieceRef::Table1(i) => self.table1.images.get(usize::from(i)),
            PieceRef::Table2(i) => self.table2.images.get(usize::from(i)),
        }
    }

    fn resolve(&self, piece_id: u8) -> Option<&Image> {
        let img = self.raw_lookup(piece_id);
        match img {
            Some(im) if is_truncated(im) => {
                // 1. Prefer a near-identical sprite *in this biome* so the
                //    substitute keeps the biome's colour (e.g. block-wall
                //    variant 1 `0x6f` -> variant 0 `0x84`, which differ
                //    only in a trivial brick offset). The dungeon fallback
                //    would render this wall in the wrong (dungeon) colour.
                if let Some(alias) = same_biome_alias(piece_id) {
                    if let Some(a) = self.raw_lookup(alias) {
                        if !is_truncated(a) {
                            return Some(a);
                        }
                    }
                }
                // 2. Otherwise substitute from the fallback biome.
                self.fallback
                    .as_deref()
                    .and_then(|fb| fb.resolve(piece_id))
                    .or(Some(im))
            }
            other => other,
        }
    }

    /// `true` if `piece_id` resolves to a truncated sprite in *this*
    /// biome's own tables — i.e. a loading conflict that [`Self::resolve`]
    /// works around via an alias or the fallback biome. The editor uses
    /// this to flag affected cells even though they render fine.
    #[must_use]
    pub fn is_conflicted(&self, piece_id: u8) -> bool {
        self.raw_lookup(piece_id).is_some_and(is_truncated)
    }

    /// Heuristic diagnostics for the loaded BGTAB pair.
    ///
    /// The vendored `vendor/pop-apple2/` tree is the 3.5"-only recovered
    /// source (`widemeadows/Prince-of-Persia-Apple-II`), and per Peter
    /// Ferrie's [POP protection writeup][ferrie] the rebuilt-from-source
    /// asset binaries shipped with truncated graphics. The truncation
    /// is visible in tower-biome rooms — sprite ID `0x1b` (`looseb` from
    /// `BGDATA.S:143`, drawn by `FRAMEADV.S:1388 drawlooseb` into every
    /// cell right of a `LooseFloor`) collapses to a 1×1 placeholder in
    /// `IMG.BGTAB.RED1` where the palace / dungeon equivalents carry a
    /// 28×13 floor-edge sprite. The renderer faithfully reproduces the
    /// engine's algorithm against whatever bytes the table holds, so
    /// the visible gap is a real-asset issue, not a renderer bug.
    ///
    /// This method walks the loaded tables and returns one
    /// [`BiomeTablesIssue`] per pattern it recognises. Non-fatal —
    /// callers (the editor especially) can surface them as a banner so
    /// users wondering "why does my LV13 floor have gaps" find an
    /// answer.
    ///
    /// See `docs/copy-protection.md` for the full story and the
    /// retail-image extraction workaround.
    ///
    /// [ferrie]: https://pferrie.epizy.com/misc/lowlevel14.htm
    #[must_use]
    pub fn load_diagnostics(&self) -> Vec<BiomeTablesIssue> {
        // The truncated assets in the vendored 3.5" rebuild are
        // distinguishable by a very specific fingerprint — sprites
        // that became `1×1 = 0x80` (the canonical CLS-fill byte)
        // **placeholders**. Real BGTAB sprites are never that small
        // in the 1989 build, even when narrower than a cell: DUN1's
        // `looseb` is 21×12 (3 hires bytes wide, a deliberate
        // sub-cell width) but very much a real sprite.
        //
        // We therefore probe known-used sprite ids and flag only
        // genuine 1×1 placeholders whose single byte is `0x80`. The
        // byte check matters: a custom or hand-repaired BGTAB might
        // legitimately have a 1×1 non-`0x80` sprite somewhere, and
        // we shouldn't false-positive against that.
        //
        // The set is intentionally narrow — if more cases surface,
        // add them here with a citation to the engine reference.
        let mut issues = Vec::new();
        for (sprite_id, role) in PROBED_SPRITES {
            // Use `PieceRef::resolve` so the probe list can carry
            // raw BGDATA sprite ids — bit 7 selects table 2 per
            // `GRAFIX.S:828`. Today's only entry (`looseb = 0x1b`)
            // resolves to table 1, but `front` / `archtop` etc.
            // pieces with high IDs (`0xa7..=0xad`) live in table 2;
            // resolve-via-ref keeps the door open without a future
            // off-by-one rewrite.
            let Some(piece_ref) = PieceRef::resolve(*sprite_id) else {
                continue;
            };
            let (table, img) = match piece_ref {
                PieceRef::Table1(i) => (BgTable::One, self.table1.images.get(usize::from(i))),
                PieceRef::Table2(i) => (BgTable::Two, self.table2.images.get(usize::from(i))),
            };
            let Some(img) = img else { continue };
            if is_placeholder(img) {
                issues.push(BiomeTablesIssue::TruncatedSprite {
                    biome: self.biome,
                    table,
                    sprite_id: *sprite_id,
                    width_bytes: img.width_bytes,
                    height: img.height,
                    role,
                });
            }
        }
        issues
    }
}

/// Sprite IDs whose absence has visible renderer consequences and
/// which the truncated 3.5" rebuild is known to have stripped. Each
/// row is `(sprite_id, short role description with engine ref)`.
///
/// Keep the list small — false positives on legitimate sub-cell-width
/// sprites (DUN1's 21×12 `looseb`, palace decorative pieces, etc.)
/// would just train users to ignore the diagnostic.
const PROBED_SPRITES: &[(u8, &str)] = &[(
    LOOSE_B,
    "`looseb` — `drawlooseb` spillover (FRAMEADV.S:1388)",
)];

/// A BGTAB sprite is a "placeholder" iff it's a single byte AND that
/// byte is `0x80` — the canonical `CLS` fill byte
/// (`HIRES.S:213 lda #$80 ;black2`) that the truncated 3.5" rebuild
/// stamped into stripped-sprite slots. Real game sprites have
/// meaningful width × height even when narrower than a cell, and a
/// hand-repaired BGTAB might legitimately carry a 1×1 non-`0x80`
/// sprite — both stay clear of this predicate.
fn is_placeholder(img: &Image) -> bool {
    img.width_bytes == 1 && img.height == 1 && img.bitmap.first() == Some(&0x80)
}

/// Broader truncation test used to trigger the [`BiomeTables`] fallback.
///
/// The 3.5" rebuild collapsed stripped sprites to degenerate sizes —
/// `looseb` (`0x1b`) and the variant-1 block wall (`0x6f`) are both
/// `1 byte × 1 px` in `IMG.BGTAB.TWR1`, but they don't all share the
/// `0x80` fill byte that [`is_placeholder`] keys on. Any real BGTAB
/// sprite is at least a few pixels tall (the shortest, the floor
/// D-strip, is 3 px), so a height of `<= 1` (or zero width) is a
/// reliable "this slot was stripped" signal for substitution.
fn is_truncated(img: &Image) -> bool {
    img.width_bytes == 0 || img.height <= 1
}

/// A near-identical sprite *within the same biome* to use when
/// `piece_id` is truncated, preferred over the cross-biome fallback so
/// the substitute keeps the biome's colour.
///
/// The only case today: the two solid-block wall variants. A block's
/// state byte selects `BLOCK_B` between `0x84` (variant 0) and `0x6f`
/// (variant 1); the C/D/front pieces are identical for both, and the
/// two wall sprites differ only by a one-pixel brick offset. The 3.5"
/// rebuild stripped `0x6f` in tower biome but kept `0x84`, so a tower
/// variant-1 wall reads correctly (in its own colour) from `0x84`.
fn same_biome_alias(piece_id: u8) -> Option<u8> {
    match piece_id {
        x if x == BLOCK_B[1] => Some(BLOCK_B[0]),
        _ => None,
    }
}

/// Sprite IDs a tile contributes when drawn — its generic pieces plus
/// any variant / special sprites. Used to flag cells whose render hit a
/// truncated (substituted) sprite. Not exhaustive of every spilled
/// piece, but covers each kind's signature sprites.
fn tile_sprite_ids(tile: Tile) -> Vec<u8> {
    let k = tile.kind as usize;
    let mut ids = vec![PIECE_A[k], PIECE_B[k], PIECE_C[k], PIECE_D[k], FRONT_I[k]];
    match tile.kind {
        TileKind::Block => {
            let v = block_variant(tile.modifier);
            ids.extend([BLOCK_B[v], BLOCK_C[v], BLOCK_D[v], BLOCK_FR[v]]);
        }
        TileKind::LooseFloor => ids.extend([LOOSE_B, LOOSE_A[0], LOOSE_D[0]]),
        TileKind::Sword => ids.extend([SWORDGLEAM0, SWORDGLEAM1]),
        TileKind::Slicer => {
            ids.extend(SLICER_BOT);
            ids.extend(SLICER_TOP);
            ids.extend(SLICER_FRNT);
        }
        _ => {}
    }
    ids
}

/// `(col, row)` of cells in `room_id` whose tile draws a sprite that is
/// truncated in `bg`'s own tables — a loading conflict the renderer
/// worked around (alias / fallback) but the editor should still flag.
/// Empty when nothing is conflicted (e.g. a complete biome).
#[must_use]
pub fn conflicted_cells(level: &Level, room_id: u8, bg: &BiomeTables) -> Vec<(usize, usize)> {
    let Some(room_idx) = usize::from(room_id).checked_sub(1) else {
        return Vec::new();
    };
    let Some(room) = level.rooms.get(room_idx) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for row in 0..ROOM_HEIGHT {
        for col in 0..ROOM_WIDTH {
            let tile = room.tiles[row * ROOM_WIDTH + col];
            if tile_sprite_ids(tile)
                .into_iter()
                .any(|id| id != 0 && bg.is_conflicted(id))
            {
                out.push((col, row));
            }
        }
    }
    out
}

/// Which of a biome's two BGTAB image tables a diagnostic refers to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BgTable {
    /// `IMG.BGTAB.{biome}1`.
    One,
    /// `IMG.BGTAB.{biome}2`.
    Two,
}

/// A non-fatal data-completeness finding from
/// [`BiomeTables::load_diagnostics`].
///
/// See `docs/copy-protection.md` (the "Data-completeness caveat"
/// section) for context: the vendored upstream is the 3.5" rebuild
/// Peter Ferrie flagged as carrying truncated graphics data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BiomeTablesIssue {
    /// A specific sprite resolves to a 1×1 placeholder — the
    /// fingerprint of the 3.5"-rebuild truncation.
    TruncatedSprite {
        /// Biome whose tables were loaded.
        biome: Biome,
        /// Which of the two BGTAB tables (1 or 2) the sprite came from.
        table: BgTable,
        /// Sprite id (raw byte, bit 7 = table-2 select).
        sprite_id: u8,
        /// Sprite width as recorded in the file header.
        width_bytes: u8,
        /// Sprite height as recorded in the file header.
        height: u8,
        /// Short human-readable description of what this sprite is
        /// used for in the engine.
        role: &'static str,
    },
}

impl std::fmt::Display for BiomeTablesIssue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TruncatedSprite {
                biome,
                table,
                sprite_id,
                width_bytes,
                height,
                role,
            } => {
                let table_n = match table {
                    BgTable::One => 1,
                    BgTable::Two => 2,
                };
                write!(
                    f,
                    "IMG.BGTAB.{biome}{table_n} sprite 0x{sprite_id:02x} ({role}) \
                     is a {width_bytes}×{height} placeholder — likely the truncated 3.5\" \
                     rebuild; see docs/copy-protection.md",
                    biome = biome.short_name(),
                )
            }
        }
    }
}

/// Render one room of a level to a 280×192 RGBA frame.
///
/// `room_id` is **1-based** (`1..=ROOMS_PER_LEVEL`) matching POP's
/// screen-number convention.
///
/// Returns `None` if `room_id` is out of range. Cross-room neighbour
/// data is looked up via `level.room_links()`; cells beyond the
/// rendered room's edges fall back to [`TileKind::Empty`] when no
/// neighbour exists.
#[must_use]
pub fn render_room(
    level: &Level,
    room_id: u8,
    bg: &BiomeTables,
    mode: RenderMode,
) -> Option<Frame> {
    render_room_animated(level, room_id, bg, mode, Anim::REST)
}

/// Animation phase for time-varying tiles.
///
/// `tick` is a monotonic counter the caller advances each animation
/// step. [`Anim::REST`] (tick 0, traps off) reproduces the at-rest pose
/// exactly, so the plain [`render_room`] path renders identically to
/// before. `traps` cycles the gameplay-*triggered* traps (slicer,
/// spikes) through their sequences — a non-physical "preview" for the
/// editor; torch flames always cycle with `tick` since they are ambient
/// in the real game.
#[derive(Clone, Copy, Default)]
pub struct Anim {
    /// Monotonic animation step counter.
    pub tick: u32,
    /// Cycle the triggered traps (slicer / spikes) for preview.
    pub traps: bool,
}

impl Anim {
    /// The static at-rest phase — identical output to the original
    /// non-animated renderer.
    pub const REST: Self = Self {
        tick: 0,
        traps: false,
    };

    /// Torch-flame frame (always cycles; frame 0 at `tick == 0`).
    fn torch_frame(self) -> usize {
        (self.tick as usize / 4) % TORCH_FLAME.len()
    }

    /// Effective slicer state byte: the cycled preview state when
    /// `traps`, else the tile's stored state.
    fn slicer_state(self, stored: u8) -> u8 {
        if self.traps {
            (self.tick / 4 % (SLICER_RET as u32 + 1)) as u8
        } else {
            stored
        }
    }

    /// Effective spike state byte (see [`Self::slicer_state`]).
    fn spike_state(self, stored: u8) -> u8 {
        if self.traps {
            (self.tick / 3 % SPIKE_A.len() as u32) as u8
        } else {
            stored
        }
    }

    /// Loose-floor wobble frame (`0` = at-rest intact floor) — the `LOOSE_A` /
    /// `LOOSE_D` cracked-floor pieces and the `LOOSE_B_Y` vertical bob. Cycled
    /// while `traps` previews the trap animations, else taken from the tile's
    /// state, whose bit 7 means "only rattling" (`FRAMEADV.S getloosey`).
    fn loose_state(self, stored: u8) -> usize {
        if self.traps {
            (self.tick as usize / 3) % LOOSE_A.len()
        } else {
            usize::from(stored & 0x7f).min(LOOSE_A.len() - 1)
        }
    }

    /// Pixels a gate's grill has risen: a quarter of its state, which counts
    /// on past the top while it stays open. Cycled open↔closed while `traps`.
    fn gate_open(self, stored: u8) -> i32 {
        if self.traps {
            triangle(self.tick, GATE_OPEN_MAX, 2)
        } else {
            i32::from(stored.min(GATE_TOP) / 4)
        }
    }

    /// Pixels an exit door has risen (see [`Self::gate_open`]).
    fn exit_open(self, stored: u8) -> i32 {
        if self.traps {
            triangle(self.tick, EXIT_OPEN_MAX, 2)
        } else {
            i32::from(stored / 4)
        }
    }
}

/// A `0 → max → 0` triangle wave over `tick`, rising `step` px/tick — for
/// cycling a previewed gate / door open and shut.
fn triangle(tick: u32, max: u32, step: u32) -> i32 {
    if max == 0 {
        return 0;
    }
    let phase = tick.wrapping_mul(step) % (max * 2);
    i32::try_from(phase.min(max * 2 - phase)).unwrap_or(0)
}

/// A gate's state byte when fully open (`gmaxval`).
pub const GATE_TOP: u8 = 47 * 4;
/// Full open travel of a previewed gate grill / exit door, px.
const GATE_OPEN_MAX: u32 = 52;
const EXIT_OPEN_MAX: u32 = 50;

/// Width, in hi-res bytes, of a composed room byte buffer (one byte =
/// 7 pixels). Equal to [`crate::bgdata::ROOM_WIDTH_BYTES`].
pub const ROOM_BYTES_WIDTH: usize = ROOM_WIDTH_BYTES as usize;
/// Height, in scan-lines, of a composed room byte buffer. Equal to
/// [`crate::bgdata::ROOM_HEIGHT_PX`].
pub const ROOM_BYTES_HEIGHT: usize = ROOM_HEIGHT_PX as usize;
/// Length of a room's top-down linear hi-res byte buffer
/// (`ROOM_BYTES_WIDTH * ROOM_BYTES_HEIGHT`). The decoded RGBA frame is
/// `ROOM_BYTES_WIDTH * 7` (= 280) pixels wide × `ROOM_BYTES_HEIGHT`
/// (= 192) tall.
pub const ROOM_BYTES: usize = ROOM_BYTES_WIDTH * ROOM_BYTES_HEIGHT;

/// Render one room at animation phase `anim`. [`render_room`] is the
/// `Anim::REST` (static) special case.
#[must_use]
pub fn render_room_animated(
    level: &Level,
    room_id: u8,
    bg: &BiomeTables,
    mode: RenderMode,
    anim: Anim,
) -> Option<Frame> {
    Some(render_room_animated_with_bytes(level, room_id, bg, mode, anim)?.0)
}

/// Compose one room at phase `anim` to its **top-down** linear hi-res
/// bytes (`ROOM_BYTES_WIDTH × ROOM_BYTES_HEIGHT`, row 0 = visual top) —
/// the pre-decode form [`render_room_animated`] turns into a [`Frame`].
///
/// Callers doing incremental updates compose successive phases, diff
/// them row-by-row, and decode only the changed scan-lines via
/// [`decode_room_rows`]. Returns `None` for an out-of-range `room_id`.
#[must_use]
pub fn compose_room_bytes(
    level: &Level,
    room_id: u8,
    bg: &BiomeTables,
    anim: Anim,
) -> Option<Box<[u8; ROOM_BYTES]>> {
    let room_idx = usize::from(room_id).checked_sub(1)?;
    if room_idx >= level.rooms.len() {
        return None;
    }
    let ctx = RoomContext::from_level(level, room_idx);
    // `drawexitb` skips stairs when the current room is the prince's
    // entry point (`FRAMEADV.S:1635` `cmp KidStartScrn beq :nostairs`).
    let draw_stairs = room_id != level.prince_start().screen;
    Some(Canvas::compose(&ctx, bg, draw_stairs, anim).bytes)
}

/// What moves through a room, for [`compose_room_with_character`].
#[derive(Clone, Copy, Default)]
pub struct Action<'a> {
    /// The character's `(col, row)`: in a gateway the bars are in front of him.
    pub at: (i32, i32),
    /// Floors hanging over him: `(col, row, half)`.
    pub floors: &'a [(usize, usize, bool)],
    /// Slabs falling: the column, and the scan-line of the bottom.
    pub slabs: &'a [(i32, i32)],
}

/// Like [`compose_room_bytes`], with a character in the scene. `draw` puts the
/// character on the finished background; then the floors hanging over him
/// and every foreground piece go on top, the original's
/// order (`FRAMEADV.S`: `drawobjs`, `drawfloor` / `drawhalf`, `drawfrnt`).
#[must_use]
pub fn compose_room_with_character(
    level: &Level,
    room_id: u8,
    bg: &BiomeTables,
    anim: Anim,
    action: Action,
    draw: impl FnOnce(&mut [u8]),
) -> Option<Box<[u8; ROOM_BYTES]>> {
    let Action { at, floors, slabs } = action;
    let bytes = compose_room_bytes(level, room_id, bg, anim)?;
    let ctx = RoomContext::from_level(level, usize::from(room_id) - 1);
    let mut canvas = Canvas { bytes };
    for &(col, y) in slabs {
        draw_slab(&mut canvas, bg, col * i32::from(CELL_WIDTH_BYTES), y);
    }
    draw(&mut canvas.bytes[..]);

    for &(col, row, half) in floors {
        let Some(&dy) = BLOCK_BOT_ROW.get(row) else {
            continue;
        };
        if ctx.left_of(col, row).kind == TileKind::Empty {
            let me = ctx.tile(col as i32, row as i32);
            let x = col as i32 * i32::from(CELL_WIDTH_BYTES);
            draw_floor_over(&mut canvas, bg, me, x, i32::from(dy), half, anim);
        }
    }

    for (row, &dy) in BLOCK_BOT_ROW.iter().enumerate().take(ROOM_HEIGHT).rev() {
        let ay = i32::from(dy) - i32::from(D_HEIGHT);
        for col in 0..ROOM_WIDTH {
            let x = (col as i32) * i32::from(CELL_WIDTH_BYTES);
            let left = ctx.left_of(col, row);
            if left.kind == TileKind::Gate && at == (col as i32 - 1, row as i32) {
                let open = anim.gate_open(left.modifier);
                draw_gate_bars(&mut canvas, bg, x, ay, open, true);
            }
            draw_front(
                &mut canvas,
                bg,
                ctx.tile(col as i32, row as i32),
                x,
                ay,
                anim,
            );
        }
    }
    Some(canvas.bytes)
}

/// Like [`render_room_animated`], but also returns the top-down linear
/// hi-res bytes it decoded from, so callers can cache them for
/// incremental [`compose_room_bytes`] diffs. The [`Frame`] is identical
/// to what `render_room_animated` returns for the same arguments.
#[must_use]
pub fn render_room_animated_with_bytes(
    level: &Level,
    room_id: u8,
    bg: &BiomeTables,
    mode: RenderMode,
    anim: Anim,
) -> Option<(Frame, Box<[u8; ROOM_BYTES]>)> {
    let bytes = compose_room_bytes(level, room_id, bg, anim)?;
    let frame = hires::render_linear_topdown(&bytes[..], ROOM_WIDTH_BYTES, ROOM_HEIGHT_PX, mode)?;
    Some((frame, bytes))
}

/// Decode scan-lines `[y0, y1)` of a room's [`compose_room_bytes`]
/// buffer into an RGBA [`Frame`] of `(y1 - y0)` rows. The rows are
/// byte-identical to the matching rows of the full
/// [`render_room_animated`] output — see
/// [`hires::render_linear_topdown_rows`]. Returns `None` on a range
/// error.
#[must_use]
pub fn decode_room_rows(
    bytes: &[u8; ROOM_BYTES],
    y0: usize,
    y1: usize,
    mode: RenderMode,
) -> Option<Frame> {
    hires::render_linear_topdown_rows(&bytes[..], ROOM_WIDTH_BYTES, ROOM_HEIGHT_PX, y0, y1, mode)
}

/// Tile kinds whose appearance varies with [`Anim`] — used by callers
/// (the editor) to decide which rooms need re-rendering each tick.
#[must_use]
pub fn is_animated_kind(kind: TileKind) -> bool {
    matches!(kind, TileKind::Torch | TileKind::Slicer | TileKind::Spikes)
}

// ---------------------------------------------------------------------------
// Room neighbour context.
// ---------------------------------------------------------------------------

/// One room plus enough neighbour data to render its edges correctly.
struct RoomContext<'a> {
    level: &'a Level,
    room: &'a Room,
    /// Room visible immediately to the left, if any — its rightmost
    /// column provides PRECED for cells in column 0.
    left: Option<&'a Room>,
    /// Room visible immediately below — its top row provides BELOW for
    /// the bottom-row drawing pass.
    below: Option<&'a Room>,
    /// Room visible below-left — its top-right tile provides BELOW[0]
    /// for column 0 of the bottom row.
    below_left: Option<&'a Room>,
    /// Room visible above — its bottom row provides the "ceiling"
    /// D-pass (FRAMEADV.S:113-178).
    above: Option<&'a Room>,
}

impl<'a> RoomContext<'a> {
    fn from_level(level: &'a Level, room_idx: usize) -> Self {
        let room = &level.rooms[room_idx];
        let neighbours = level
            .room_links()
            .get(room_idx)
            .copied()
            .unwrap_or_default();
        let lookup = |id: u8| -> Option<&'a Room> {
            let i = usize::from(id).checked_sub(1)?;
            level.rooms.get(i)
        };
        let left = lookup(neighbours.left);
        let below = lookup(neighbours.down);
        let above = lookup(neighbours.up);
        let below_left = below.and_then(|_| {
            let below_idx = usize::from(neighbours.down).checked_sub(1)?;
            let below_neighbours = level.room_links().get(below_idx).copied()?;
            lookup(below_neighbours.left)
        });
        Self {
            level,
            room,
            left,
            below,
            below_left,
            above,
        }
    }

    /// `tile` as it looks now: a pressed plate lies flat (`FRAMEADV.S
    /// getobjid`).
    fn shown(&self, tile: Tile) -> Tile {
        let pressed = |t: Tile| self.level.plate_timer(t.modifier) >= 2;
        match tile.kind {
            TileKind::PressPlate if pressed(tile) => Tile {
                kind: TileKind::DownPressPlate,
                ..tile
            },
            TileKind::UPressPlate if pressed(tile) => Tile {
                kind: TileKind::Floor,
                modifier: 0,
                ..tile
            },
            _ => tile,
        }
    }

    /// Tile at `(col, row)` within the current room. Out-of-room
    /// indices return [`Tile::default()`] (Empty).
    fn tile(&self, col: i32, row: i32) -> Tile {
        if col >= 0
            && row >= 0
            && usize::try_from(col).is_ok_and(|c| c < ROOM_WIDTH)
            && usize::try_from(row).is_ok_and(|r| r < ROOM_HEIGHT)
        {
            self.shown(self.room.tiles[(row as usize) * ROOM_WIDTH + (col as usize)])
        } else {
            Tile::default()
        }
    }

    /// Tile in the left neighbour at `(col, row)`, treating `col` as
    /// 0-based from the neighbour's left edge.
    fn left_tile(&self, col: usize, row: usize) -> Tile {
        self.left.map_or_else(Tile::default, |r| {
            self.shown(r.tiles[row * ROOM_WIDTH + col])
        })
    }

    /// The tile left of `(col, row)`, in the left neighbour for column 0.
    fn left_of(&self, col: usize, row: usize) -> Tile {
        match col.checked_sub(1) {
            Some(col) => self.tile(col as i32, row as i32),
            None => self.left_tile(ROOM_WIDTH - 1, row),
        }
    }

    /// Top-row tile in the below-neighbour at `col`.
    fn below_top(&self, col: usize) -> Tile {
        self.below
            .map_or_else(Tile::default, |r| self.shown(r.tiles[col]))
    }

    /// Top-right tile in the below-left-neighbour (for BELOW[0] in the
    /// bottom row).
    fn below_left_top_right(&self) -> Tile {
        self.below_left
            .map_or_else(Tile::default, |r| self.shown(r.tiles[ROOM_WIDTH - 1]))
    }

    /// Bottom row of the above-neighbour, used for the "ceiling"
    /// D-pass at the top of the rendered screen.
    fn above_bottom_row(&self, col: usize) -> Tile {
        self.above.map_or_else(Tile::default, |r| {
            self.shown(r.tiles[(ROOM_HEIGHT - 1) * ROOM_WIDTH + col])
        })
    }
}

// ---------------------------------------------------------------------------
// Hires canvas + blit primitives.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum Opacity {
    /// `canvas[i] |= piece[i]` (additive).
    Or,
    /// `canvas[i] &= piece[i]` (mask-clear).
    And,
    /// `canvas[i] = piece[i]` (overwrite).
    Sta,
    /// `canvas[i] &= mask(piece[i]); canvas[i] |= piece[i]` — the piece with
    /// a black outline (`maddfore`).
    Mask,
}

/// 40-byte × 192-row hires byte canvas. Y axis matches the screen
/// (`y=0` is the top scan-line).
struct Canvas {
    /// Linear hires bytes, indexed `y * ROOM_WIDTH_BYTES + x`.
    bytes: Box<[u8; (ROOM_WIDTH_BYTES as usize) * (ROOM_HEIGHT_PX as usize)]>,
}

impl Canvas {
    fn new() -> Self {
        // Original `CLS` (`HIRES.S:206`) fills the hires page with
        // `lda #$80` ("black2") — bit 7 of every byte set. That bit
        // is the NTSC palette-select; for unlit pixels it doesn't
        // change `black-stays-black`, but it DOES affect downstream
        // `AND`/`OR` operations: `MASK_B`'s AND can preserve or
        // clear the palette bit per the mask sprite, and a later
        // `pieceb` OR then paints lit pixels with whichever palette
        // bit survives. Initialising to `0x00` instead silently
        // shifts NTSC artifact colours inside `domaskb` carved
        // regions — visible as the "triangular gaps" in the floor
        // strip alongside columns / arches.
        Self {
            bytes: Box::new([0x80; (ROOM_WIDTH_BYTES as usize) * (ROOM_HEIGHT_PX as usize)]),
        }
    }

    /// Blit `sprite` at (`x_byte`, `y_bottom`) using `opacity`.
    /// `y_bottom` is the screen Y of the sprite's bottom row (matching
    /// POP's `YCO` convention); the sprite extends upward.
    fn blit(&mut self, sprite: &Image, x_byte: i32, y_bottom: i32, opacity: Opacity) {
        let w = usize::from(sprite.width_bytes);
        let h = i32::from(sprite.height);
        if w == 0 || h <= 0 {
            return;
        }
        for k in 0..h {
            // Sprite row k (0 = bottom) → screen y = y_bottom - k.
            let screen_y = y_bottom - k;
            if !(0..i32::from(ROOM_HEIGHT_PX)).contains(&screen_y) {
                continue;
            }
            let row_in_sprite = k as usize; // bottom-up source
            let src = &sprite.bitmap[row_in_sprite * w..(row_in_sprite + 1) * w];
            for (i, &byte) in src.iter().enumerate() {
                let dst_x = x_byte + i32::try_from(i).expect("sprite width fits in i32");
                if !(0..i32::from(ROOM_WIDTH_BYTES)).contains(&dst_x) {
                    continue;
                }
                let idx = (screen_y as usize) * usize::from(ROOM_WIDTH_BYTES) + (dst_x as usize);
                let dst = &mut self.bytes[idx];
                match opacity {
                    Opacity::Or => *dst |= byte,
                    Opacity::And => *dst &= byte,
                    Opacity::Sta => *dst = byte,
                    Opacity::Mask => *dst = (*dst & crate::sprite::mask_of(byte)) | byte,
                }
            }
        }
    }

    /// Compose every cell of `ctx.room` onto a fresh canvas.
    fn compose(ctx: &RoomContext, bg: &BiomeTables, draw_stairs: bool, anim: Anim) -> Self {
        let mut canvas = Self::new();
        // Three on-screen rows, bottom → top — matches `FRAMEADV.S:62
        // SURE` (`ldy #2 :row sty rowno ... dey jmp :row`). Order
        // matters: row 1's tall sprites (e.g. tower-biome
        // `SPACE_B[1]` 52-px window, drawn at `Ay − 20`) extend
        // upward into row 0's pixel area. With bottom-up rendering
        // row 0 is processed *after* row 1, so row 0's own `pieced`
        // (STA opacity at the bottom of its A-section) cleanly
        // overwrites any bleed-up before the frame is finalised.
        // Top-down rendering produced the visible "window bleeds
        // through floor" artefact in LV12 R19 / R20.
        for (row, &dy_byte) in BLOCK_BOT_ROW.iter().enumerate().take(ROOM_HEIGHT).rev() {
            let dy = i32::from(dy_byte);
            let ay = dy - i32::from(D_HEIGHT);
            for col in 0..ROOM_WIDTH {
                let blockxco = (col as i32) * i32::from(CELL_WIDTH_BYTES);
                let me = ctx.tile(col as i32, row as i32);
                let left = if col == 0 {
                    ctx.left_tile(ROOM_WIDTH - 1, row)
                } else {
                    ctx.tile((col - 1) as i32, row as i32)
                };
                let below_left = if row + 1 >= ROOM_HEIGHT {
                    // Below-row off-screen: pull from below-neighbour.
                    if col == 0 {
                        ctx.below_left_top_right()
                    } else {
                        ctx.below_top(col - 1)
                    }
                } else if col == 0 {
                    ctx.left_tile(ROOM_WIDTH - 1, row + 1)
                } else {
                    ctx.tile((col - 1) as i32, (row + 1) as i32)
                };
                draw_block(
                    &mut canvas,
                    bg,
                    me,
                    left,
                    below_left,
                    blockxco,
                    ay,
                    dy,
                    draw_stairs,
                    anim,
                );
            }
        }
        // "Ceiling" D-pass: bottom row of the above-neighbour, drawn at
        // the top of the screen (FRAMEADV.S:113-178).
        // Top-of-screen baselines for the "ceiling" D-pass — Dy=2
        // sits 2px below the top, Ay=-1 places A-pieces just off
        // the top of the visible area.
        let ceil_dy: i32 = 2;
        let ceil_above_y: i32 = -1;
        for col in 0..ROOM_WIDTH {
            let blockxco = (col as i32) * i32::from(CELL_WIDTH_BYTES);
            let me = ctx.above_bottom_row(col);
            let left = if col == 0 {
                Tile::default()
            } else {
                ctx.above_bottom_row(col - 1)
            };
            let below_left = if col == 0 {
                ctx.left_tile(ROOM_WIDTH - 1, 0)
            } else {
                ctx.tile((col - 1) as i32, 0)
            };
            draw_d_only(
                &mut canvas,
                bg,
                me,
                left,
                below_left,
                blockxco,
                ceil_above_y,
                ceil_dy,
                anim,
            );
        }
        canvas
    }
}

// ---------------------------------------------------------------------------
// Per-cell draw — mirrors FRAMEADV.S RedBlockSure.
// ---------------------------------------------------------------------------

/// Returns `true` if a tile's A-section blocks the C-section beneath
/// (the "checkc" predicate in `FRAMEADV.S:917`).
fn c_section_visible(me: TileKind) -> bool {
    matches!(
        me,
        TileKind::Empty
            | TileKind::PillarTop
            | TileKind::PanelWithoutFloor
            | TileKind::ArchTop1
            | TileKind::ArchTop2
            | TileKind::ArchTop3
            | TileKind::ArchTop4
    )
}

/// Clamp a block-tile state byte to `0..2` (`numblox`). Matches the
/// `cpy #numblox bcc :1 ldy #0` clamp branches in
/// `FRAMEADV.S:1048` / `1118` / `:block` cases — out-of-range states
/// fall back to variant 0, **not** wrap-around.
fn block_variant(state: u8) -> usize {
    if usize::from(state) < BLOCK_B.len() {
        usize::from(state)
    } else {
        0
    }
}

/// Resolve a panel-tile state byte to a 0..`numpans` index. Returns
/// `None` for out-of-range — the original engine `bcs ]rts` in
/// `FRAMEADV.S:1041` skips the panel branch entirely rather than
/// clamping (so weird state bytes don't paint a stray default).
fn panel_index(state: u8) -> Option<usize> {
    let v = usize::from(state);
    if v < PANEL_B.len() {
        Some(v)
    } else {
        None
    }
}

/// Resolve a `space`-back-wall state byte. Skips out-of-range per
/// `FRAMEADV.S:1067 cpy #numbpans+1 bcs ]rts`.
fn space_index(state: u8) -> Option<usize> {
    let v = usize::from(state);
    if v < SPACE_B.len() {
        Some(v)
    } else {
        None
    }
}

/// Resolve a `floor`-back-wall state byte. Clamps to 0 per
/// `FRAMEADV.S:1056 cpy #numbpans+1 bcc :3 ldy #0`.
fn floor_index(state: u8) -> usize {
    let v = usize::from(state);
    if v < FLOOR_B.len() {
        v
    } else {
        0
    }
}

/// Returns `true` if the left tile's B-section "intrudes" into this
/// cell and we need to AND a mask before OR'ing the A-piece
/// (FRAMEADV.S:1134-1153).
fn left_intrudes(left: TileKind) -> bool {
    matches!(
        left,
        TileKind::PanelWithFloor
            | TileKind::PanelWithoutFloor
            | TileKind::PillarTop
            | TileKind::Block
    )
}

/// Full per-cell draw: C, mC, B, mB, D, mD, A, Front. Order matches
/// `RedBlockSure` in `FRAMEADV.S`.
#[allow(clippy::too_many_arguments)]
fn draw_block(
    canvas: &mut Canvas,
    bg: &BiomeTables,
    me: Tile,
    left: Tile,
    below_left: Tile,
    blockxco: i32,
    ay: i32,
    dy: i32,
    draw_stairs: bool,
    anim: Anim,
) {
    draw_c(canvas, bg, me.kind, below_left, blockxco, dy, left.kind);
    draw_mc(canvas, bg, me.kind, below_left, blockxco, dy, anim);
    draw_b(canvas, bg, left, below_left, blockxco, ay, dy, bg.biome);
    draw_mb(canvas, bg, left, blockxco, ay, dy, draw_stairs, anim);
    draw_d(canvas, bg, me, blockxco, dy, anim);
    draw_a(canvas, bg, me, left.kind, blockxco, ay, anim);
    draw_ma(canvas, bg, me, blockxco, ay, anim);
    draw_front(canvas, bg, me, blockxco, ay, anim);
}

/// Reduced per-cell draw used for the ceiling pass — C, B, D, Front
/// only (no A — that would belong to the cell whose top we're
/// peeking at).
#[allow(clippy::too_many_arguments)]
fn draw_d_only(
    canvas: &mut Canvas,
    bg: &BiomeTables,
    me: Tile,
    left: Tile,
    below_left: Tile,
    blockxco: i32,
    ay: i32,
    dy: i32,
    anim: Anim,
) {
    draw_c(canvas, bg, me.kind, below_left, blockxco, dy, left.kind);
    draw_b(canvas, bg, left, below_left, blockxco, ay, dy, bg.biome);
    draw_d(canvas, bg, me, blockxco, dy, anim);
    draw_front(canvas, bg, me, blockxco, ay, anim);
}

fn draw_a(
    canvas: &mut Canvas,
    bg: &BiomeTables,
    me: Tile,
    left: TileKind,
    blockxco: i32,
    ay: i32,
    anim: Anim,
) {
    // `drawa` special (`FRAMEADV.S:1136-1155`): when a panel-without-floor
    // cell's left neighbour is an `archtop1`, the arch curve "ends to the
    // left of a panel" and the engine draws the `archpanel` transition
    // piece in place of the (empty) `PIECE_A[panelwof]`, with no A-mask.
    // Without it the cell between an arch and a right-edge wall panel is
    // blank — the gap seen left of LV4 R6's panelwof.
    if left == TileKind::ArchTop1 && me.kind == TileKind::PanelWithoutFloor {
        if let Some(piece) = bg.resolve(ARCHPANEL) {
            let y = ay + i32::from(PIECE_A_Y[me.kind as usize]);
            canvas.blit(piece, blockxco, y, Opacity::Or);
        }
        return;
    }
    if left_intrudes(left) {
        if let Some(mask) = bg.resolve(MASK_A[me.kind as usize]) {
            canvas.blit(mask, blockxco, ay, Opacity::And);
        }
    }
    // Loose floor's `PIECE_A` is empty in BGDATA (the game fills the
    // upper section via the left-neighbour's `pieceb` overflow). Substitute
    // the loose A-piece for the wobble frame (`LOOSE_A[0]` = regular floor),
    // shifted by the same `LOOSE_B_Y` bob as the B-edge.
    let loose = me.kind == TileKind::LooseFloor;
    let state = anim.loose_state(me.modifier);
    let piece_id = if loose {
        LOOSE_A[state]
    } else {
        PIECE_A[me.kind as usize]
    };
    if let Some(piece) = bg.resolve(piece_id) {
        let bob = if loose {
            i32::from(LOOSE_B_Y[state])
        } else {
            0
        };
        let y = ay + i32::from(PIECE_A_Y[me.kind as usize]) + bob;
        canvas.blit(piece, blockxco, y, Opacity::Or);
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_b(
    canvas: &mut Canvas,
    bg: &BiomeTables,
    left: Tile,
    _below_left: Tile,
    blockxco: i32,
    ay: i32,
    dy: i32,
    biome: Biome,
) {
    // Block solid hides B-section (FRAMEADV.S:998-1000). State byte
    // (BLUESPEC, exposed as `Tile::modifier`) selects between two
    // block-B variants; FRAMEADV's `:block` branch clamps an
    // out-of-range state to 0 rather than skipping (FRAMEADV.S:1048).
    if left.kind == TileKind::Block {
        let v = block_variant(left.modifier);
        if let Some(piece) = bg.resolve(BLOCK_B[v]) {
            let y = ay + i32::from(PIECE_B_Y[TileKind::Block as usize]);
            canvas.blit(piece, blockxco, y, Opacity::Or);
        }
        return;
    }
    // Back-wall variants for space / floor (FRAMEADV.S:1055-1072).
    // Both branches key off `spreced` — the LEFT-neighbour's state
    // byte — not the cell-below-left's. Space SKIPS on out-of-range,
    // floor CLAMPS to 0; we mirror both exactly.
    match left.kind {
        TileKind::Empty => {
            if let Some(v) = space_index(left.modifier) {
                if let Some(piece) = bg.resolve(SPACE_B[v]) {
                    let y = ay + i32::from(SPACE_B_Y[v]);
                    canvas.blit(piece, blockxco, y, Opacity::Or);
                }
            }
            return;
        }
        TileKind::Floor => {
            let v = floor_index(left.modifier);
            if let Some(piece) = bg.resolve(FLOOR_B[v]) {
                let y = ay + i32::from(FLOOR_B_Y[v]);
                canvas.blit(piece, blockxco, y, Opacity::Or);
            }
            return;
        }
        _ => {}
    }
    let raw_b = PIECE_B[left.kind as usize];
    if raw_b == PANEL_B0_SENTINEL {
        // Panel branch SKIPS for out-of-range state (FRAMEADV.S:1041
        // `cpy #numpans bcs ]rts`).
        if let Some(v) = panel_index(left.modifier) {
            if let Some(piece) = bg.resolve(PANEL_B[v]) {
                let y = ay + i32::from(PIECE_B_Y[left.kind as usize]);
                canvas.blit(piece, blockxco, y, Opacity::Or);
            }
        }
    } else if let Some(piece) = bg.resolve(raw_b) {
        let y = ay + i32::from(PIECE_B_Y[left.kind as usize]);
        canvas.blit(piece, blockxco, y, Opacity::Or);
    }
    // Palace-only diagonal stripe (FRAMEADV.S:1020-1037).
    if biome == Biome::Palace {
        if let Some(stripe) = bg.resolve(B_STRIPE[left.kind as usize]) {
            canvas.blit(stripe, blockxco, ay - 32, Opacity::Or);
        }
    }
    // Note: `domaskb` (MASK_B AND'd at Dy) runs at the *end of drawc*
    // in `FRAMEADV.S:906`, BEFORE drawb fires. That ordering matters:
    // mask carves the canvas, then pieceb fills the carved area. We
    // mirror it via `draw_c`'s tail.
    let _ = dy;
}

/// `drawc` from `FRAMEADV.S:906` — when `me` is "see-through" (the
/// C-section behind it is visible), OR the below-left's C-piece into
/// the current cell and AND the left-neighbour's `MASK_B` over the
/// D-strip area to carve room for the left's `pieceb` overflow.
///
/// Both the C-piece draw AND the mask are gated on `c_section_visible`
/// — the original engine returns at `bcc ]rts` (FRAMEADV.S:908) before
/// `domaskb` runs when `checkc` says the C-section is hidden, because
/// the current tile's own `pieced` (drawn later with `Sta` opacity)
/// would otherwise overwrite the carved area, AND the mask is tall
/// enough to bleed *above* the floor strip into the A-section where
/// the overdraw never restores it — that bled-out area is what showed
/// up as a black rectangle to the left of solid-floor neighbours.
fn draw_c(
    canvas: &mut Canvas,
    bg: &BiomeTables,
    me: TileKind,
    below_left: Tile,
    blockxco: i32,
    dy: i32,
    left: TileKind,
) {
    if !c_section_visible(me) {
        return;
    }
    draw_c_piece(canvas, bg, below_left, blockxco, dy);
    if let Some(mask) = bg.resolve(MASK_B[left as usize]) {
        canvas.blit(mask, blockxco, dy, Opacity::And);
    }
}

fn draw_c_piece(canvas: &mut Canvas, bg: &BiomeTables, below_left: Tile, blockxco: i32, dy: i32) {
    if below_left.kind == TileKind::Block {
        let v = block_variant(below_left.modifier);
        if let Some(piece) = bg.resolve(BLOCK_C[v]) {
            canvas.blit(piece, blockxco, dy, Opacity::Or);
        }
        return;
    }
    let raw_c = PIECE_C[below_left.kind as usize];
    if raw_c == PANEL_C0_SENTINEL {
        if let Some(v) = panel_index(below_left.modifier) {
            if let Some(piece) = bg.resolve(PANEL_C[v]) {
                canvas.blit(piece, blockxco, dy, Opacity::Or);
            }
        }
    } else if let Some(piece) = bg.resolve(raw_c) {
        canvas.blit(piece, blockxco, dy, Opacity::Or);
    }
}

fn draw_d(canvas: &mut Canvas, bg: &BiomeTables, me: Tile, blockxco: i32, dy: i32, anim: Anim) {
    let opacity = if me.kind == TileKind::PanelWithoutFloor {
        Opacity::Or
    } else {
        Opacity::Sta
    };
    if me.kind == TileKind::Block {
        let v = block_variant(me.modifier);
        if let Some(piece) = bg.resolve(BLOCK_D[v]) {
            canvas.blit(piece, blockxco, dy, opacity);
        }
        return;
    }
    // Loose floor's `PIECE_D` is empty in BGDATA; the game emits the
    // strip via `drawmd → drawloosed`. Use the loose D-strip for the wobble
    // frame (`LOOSE_D[0]` = regular floor D-strip at rest).
    let piece_id = if me.kind == TileKind::LooseFloor {
        LOOSE_D[anim.loose_state(me.modifier)]
    } else {
        PIECE_D[me.kind as usize]
    };
    if let Some(piece) = bg.resolve(piece_id) {
        canvas.blit(piece, blockxco, dy, opacity);
    }
}

/// A piece of floor on its way down (`FRAMEADV.S DrawFF`).
fn draw_slab(canvas: &mut Canvas, bg: &BiomeTables, blockxco: i32, y: i32) {
    let ay = y - i32::from(D_HEIGHT);
    let falling = LOOSE_A.len() - 1;
    let right = blockxco + i32::from(CELL_WIDTH_BYTES);
    for (id, x, y, opacity) in [
        (MASK_A[TileKind::Floor as usize], blockxco, ay, Opacity::And),
        (LOOSE_A[falling], blockxco, ay, Opacity::Or),
        (LOOSE_D[falling], blockxco, y, Opacity::Sta),
        (LOOSE_B, right, ay - 1, Opacity::Or),
    ] {
        if let Some(piece) = bg.resolve(id) {
            canvas.blit(piece, x, y, opacity);
        }
    }
}

/// A strength meter at the bottom: the kid's at the left (`GAMEBG.S
/// DRAWKIDMETER`), an `opponent`'s mirrored at the right (`DRAWOPPMETER`).
/// `strength` units are lit out of `max`. The last one blinks: it is dark when
/// `blink` is set.
pub fn draw_meter(
    bytes: &mut [u8],
    bg: &BiomeTables,
    strength: usize,
    max: usize,
    blink: bool,
    opponent: bool,
) {
    let w = ROOM_BYTES_WIDTH;
    let bottom = ROOM_BYTES_HEIGHT - 1;
    for unit in 0..max {
        let x = unit * 8;
        if unit < strength && !(blink && strength == 1) {
            if let Some(image) = bg.resolve(METER_BULLET) {
                let far = 7 * (w as i32 - i32::from(image.width_bytes)) - x as i32;
                let cel = Cel {
                    image,
                    x: if opponent { far } else { x as i32 },
                    bottom: bottom as i32,
                    flip: opponent,
                    crop_top: 0,
                    columns: (0, w as i32),
                    xor: false,
                };
                draw_character(bytes, w, &cel);
            }
        } else if let Some(img) = bg.resolve(METER_BLANK).filter(|_| !opponent) {
            for (row, keep) in img.bitmap.iter().enumerate() {
                let dark = u16::from(!keep & 0x7f) << (x % 7);
                let at = (bottom - row) * w + x / 7;
                bytes[at] &= !(dark as u8 & 0x7f);
                bytes[at + 1] &= !((dark >> 7) as u8);
            }
        }
    }
}

/// A box with words in the middle of the screen (`GAMEBG.S` messages).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Message {
    /// "Press button to continue".
    Continue {
        /// At the bottom, out of his way.
        low: bool,
    },
    /// "Level" and its number.
    Level(u8),
    /// Time left on the clock.
    Time {
        /// Minutes, or seconds.
        left: u8,
        /// It is seconds.
        seconds: bool,
        /// At the bottom, out of his way.
        low: bool,
    },
}

/// Put `message` on top of the finished scene.
pub fn draw_message(bytes: &mut [u8; ROOM_BYTES], bg: &BiomeTables, message: Message) {
    // Byte column, pixels to the right of it, bottom line and image.
    let mut put = |x: i32, offset: i32, y: i32, image: u8, over: bool| {
        let Some(img) = bg.resolve(image) else { return };
        let w = usize::from(img.width_bytes);
        for (row, line) in img.bitmap.chunks_exact(w).enumerate() {
            let at = (y as usize - row) * ROOM_BYTES_WIDTH + x as usize;
            let mut carry = 0;
            for (i, &b) in line.iter().chain(&[0]).enumerate() {
                let lit = u16::from(b & 0x7f) << offset | carry;
                carry = lit >> 7;
                let out = &mut bytes[at + i];
                if over {
                    *out |= lit as u8 & 0x7f;
                } else if i < w {
                    *out = b;
                }
            }
        }
    };
    let digit = |n: u8| 0x70 + n;
    match message {
        Message::Continue { low } => put(13, 0, if low { 168 } else { 73 }, 0x7c, false),
        Message::Level(n) => {
            put(15, 0, 90, 0x7b, false);
            put(16, if n < 10 { 3 } else { 0 }, 85, 0x7a, true);
            if n >= 10 {
                put(22, 0, 85, digit(n / 10), true);
                put(23, 0, 85, digit(n % 10), true);
            } else {
                put(22, 3, 85, digit(n), true);
            }
        }
        Message::Time { left, seconds, low } => {
            let y = if low { 153 } else { 90 };
            put(11, 0, y, 0x7d, false);
            if left >= 10 {
                put(12, 0, y - 5, digit(left / 10), true);
            }
            put(13, 0, y - 5, digit(left % 10), true);
            if seconds {
                put(14, 0, y - 5, 0x7f, false);
            }
        }
    }
}

/// A floor piece drawn over a character below it (`FRAMEADV.S drawfloor`), or
/// just its front edge while he climbs onto it (`drawhalf`).
fn draw_floor_over(
    canvas: &mut Canvas,
    bg: &BiomeTables,
    me: Tile,
    blockxco: i32,
    dy: i32,
    half: bool,
    anim: Anim,
) {
    let ay = dy - i32::from(D_HEIGHT);
    let palace = bg.biome == Biome::Palace;
    let half_piece = match me.kind {
        TileKind::Floor | TileKind::Torch | TileKind::DownPressPlate | TileKind::Exit => {
            Some(CU_PIECE)
        }
        TileKind::Posts | TileKind::ArchBottom if palace => Some(CU_POST),
        _ => None,
    };
    if let (true, Some(piece)) = (half, half_piece) {
        let y = ay + i32::from(me.kind == TileKind::DownPressPlate);
        for (id, opacity) in [(CU_MASK, Opacity::And), (piece, Opacity::Or)] {
            if let Some(img) = bg.resolve(id) {
                canvas.blit(img, blockxco, y, opacity);
            }
        }
    } else {
        // `PanelWithoutFloor`: any neighbour that makes `draw_a` mask first.
        draw_a(
            canvas,
            bg,
            me,
            TileKind::PanelWithoutFloor,
            blockxco,
            ay,
            anim,
        );
        draw_ma(canvas, bg, me, blockxco, ay, anim);
    }
    draw_d(canvas, bg, me, blockxco, dy, anim);
}

/// Movable B-piece — drawn into the CURRENT cell based on the
/// LEFT neighbour's kind. Mirrors `FRAMEADV.S:drawmb` for the few
/// tile kinds that have a visible at-rest spillover:
/// torch flame, loose-floor B-edge, closed-gate bar grill, and the
/// exit-door stairs / door stack.
#[allow(clippy::too_many_arguments)]
fn draw_mb(
    canvas: &mut Canvas,
    bg: &BiomeTables,
    left: Tile,
    blockxco: i32,
    ay: i32,
    dy: i32,
    draw_stairs: bool,
    anim: Anim,
) {
    match left.kind {
        TileKind::Torch => {
            // SETUPFLAME (`GAMEBG.S:735`): no flame on the leftmost
            // torch (would draw off the room's left edge), advance
            // X by 1 byte, drop Y by 43 px. Frame cycles with `anim`
            // (frame 0 at rest) — the flame is ambient in-game.
            if blockxco == 0 {
                return;
            }
            if let Some(piece) = bg.resolve(TORCH_FLAME[anim.torch_frame()]) {
                canvas.blit(piece, blockxco + 1, ay - 43, Opacity::Sta);
            }
        }
        TileKind::LooseFloor => {
            // drawlooseb (`FRAMEADV.S:1388`): looseb at Ay + LOOSE_B_Y[state]
            // (state 0 = at-rest, Ay + 0; the wobble bobs it ±1 px).
            if let Some(piece) = bg.resolve(LOOSE_B) {
                let bob = i32::from(LOOSE_B_Y[anim.loose_state(left.modifier)]);
                canvas.blit(piece, blockxco, ay + bob, Opacity::Or);
            }
        }
        TileKind::Spikes => {
            let state = anim.spike_state(left.modifier);
            draw_spikes(canvas, bg, &SPIKE_B, state, blockxco, ay);
        }
        TileKind::Gate => {
            draw_gate_bars(
                canvas,
                bg,
                blockxco,
                ay,
                anim.gate_open(left.modifier),
                false,
            );
        }
        TileKind::Exit => {
            draw_exit_door(
                canvas,
                bg,
                blockxco,
                ay,
                dy,
                draw_stairs,
                anim.exit_open(left.modifier),
            );
        }
        _ => {}
    }
}

/// Movable A-piece — `drawma` from `FRAMEADV.S:1214`, called right
/// after the generic `draw_a`. Dispatches the animated trap tiles
/// whose moving parts are *not* in the generic `PIECE_A` table:
/// spikes (`drawspikea`) and the slicer / chomper (`drawslicera`).
///
/// We render the at-rest pose (state byte 0). For spikes that frame is
/// empty, so the cell reads as plain floor; for the slicer it's the
/// retracted mechanism (top + bottom housing) that was previously
/// missing — leaving slicer cells as bare floor with a visible gap.
///
/// `PIECE_A[sword]` is empty, so the sword sprite must
/// come from `drawsworda` or the cell is bare floor.
fn draw_ma(canvas: &mut Canvas, bg: &BiomeTables, me: Tile, blockxco: i32, ay: i32, anim: Anim) {
    match me.kind {
        TileKind::Spikes => {
            let state = anim.spike_state(me.modifier);
            draw_spikes(canvas, bg, &SPIKE_A, state, blockxco, ay);
        }
        TileKind::Flask => draw_bubbles(canvas, bg, me.modifier >> 5, anim, blockxco, ay),
        TileKind::Slicer => {
            draw_slicer_a(canvas, bg, anim.slicer_state(me.modifier), blockxco, ay);
        }
        TileKind::Sword => {
            // drawsworda (`FRAMEADV.S:1530`): swordgleam1 when state==1,
            // else swordgleam0, at (blockxco, Ay). The engine uses `sta`,
            // but the sword sprite has a transparent (black) upper-left
            // corner; a raw store would stamp that black over the floor
            // edge (`FLOOR_B`) drawn underneath, leaving a gap. We `Or`
            // instead so the sword composites onto the floor — same
            // reasoning as the slicer front piece above.
            let id = if me.modifier == 1 {
                SWORDGLEAM1
            } else {
                SWORDGLEAM0
            };
            if let Some(piece) = bg.resolve(id) {
                canvas.blit(piece, blockxco, ay, Opacity::Or);
            }
        }
        _ => {}
    }
}

/// The bubbles in a flask holding `potion` (`GAMEBG.S SETUPFLASK`). None in
/// an empty one, nor in the editor, where the tile holds a bare number.
fn draw_bubbles(canvas: &mut Canvas, bg: &BiomeTables, potion: u8, anim: Anim, x: i32, ay: i32) {
    let Some(img) = bg.resolve(BUBBLES[anim.tick as usize / 4 % BUBBLES.len()]) else {
        return;
    };
    // The odd pixel turns the bubbles of the strange potions blue.
    let (dx, dy) = match potion {
        0 => return,
        1 => (2, 14),
        2 => (2, 18),
        _ => (3, 18),
    };
    let (w, edge) = (ROOM_BYTES_WIDTH, i32::from(ROOM_WIDTH_BYTES));
    let x = (x + 2) * 7 + dx;
    let cel = Cel {
        image: img,
        x,
        bottom: ay - dy,
        flip: false,
        crop_top: 0,
        columns: (0, edge),
        xor: false,
    };
    draw_character(&mut canvas.bytes[..], w, &cel);
}

/// Spikes, left half from `SPIKE_A` and right half from `SPIKE_B`
/// (`FRAMEADV.S drawspikea`, `drawspikeb`): the state byte is the frame, or
/// extended when bit 7 is set. Retracted ones draw nothing.
fn draw_spikes(
    canvas: &mut Canvas,
    bg: &BiomeTables,
    pieces: &[u8],
    state: u8,
    blockxco: i32,
    ay: i32,
) {
    let idx = if state & 0x80 != 0 {
        SPIKE_EXT
    } else {
        usize::from(state & 0x7f)
    };
    let Some(&piece_id) = pieces.get(idx) else {
        return;
    };
    if piece_id == 0 {
        return;
    }
    if let Some(piece) = bg.resolve(piece_id) {
        canvas.blit(piece, blockxco, ay - 1, Opacity::Or);
    }
}

/// Resolve a slicer state byte to a 0-based index into the `SLICER_*`
/// piece tables. Mirrors `drawslicera`'s `and #$7f` / clamp to
/// [`SLICER_RET`] / `lda slicerseq,x` / `tax; dex`.
fn slicer_seq_index(state: u8) -> usize {
    let x = usize::from(state & 0x7f).min(SLICER_RET);
    // `slicerseq` values are 1-based; the engine's `dex` makes them
    // 0-based. All entries are >= 1, so the subtraction never wraps.
    usize::from(SLICER_SEQ[x]).saturating_sub(1)
}

/// `drawslicera` (`FRAMEADV.S:1548`): bottom piece OR'd at `Ay`, then
/// the top piece OR'd at `Ay − SLICER_GAP[i]`. The "smeared" bottom
/// (state bit 7) falls back to the clean bottom when its entry is 0.
///
/// Editor deviation from the engine: in the original the top blade
/// retracts *upward into the cell above* as the slicer opens (`Ay −
/// slicergap` rises up to 85 px above `Ay`, well past the cell's top
/// edge — over open passage it shows there, over a solid tile it gets
/// clobbered). In a per-cell editor preview that protrusion looks wrong
/// — the upper blade appears in the wrong cell, leaving the slicer's own
/// top-right empty mid-animation. We instead clamp the top piece so it
/// hangs from its own cell's ceiling: the whole chomper stays
/// self-contained in its cell, with the open gap between the retracted
/// halves still visible. The bottom piece already fits (max height = one
/// cell) so it needs no clamp.
fn draw_slicer_a(canvas: &mut Canvas, bg: &BiomeTables, state: u8, blockxco: i32, ay: i32) {
    let idx = slicer_seq_index(state);
    let bot_id = if state & 0x80 != 0 && SLICER_BOT2[idx] != 0 {
        SLICER_BOT2[idx]
    } else {
        SLICER_BOT[idx]
    };
    if bot_id != 0 {
        if let Some(piece) = bg.resolve(bot_id) {
            canvas.blit(piece, blockxco, ay, Opacity::Or);
        }
    }
    let top_id = SLICER_TOP[idx];
    if top_id != 0 {
        if let Some(piece) = bg.resolve(top_id) {
            // Engine Y for the top piece's bottom row.
            let engine_y = ay - i32::from(SLICER_GAP[idx]);
            // The cell's top scan-line: `Ay` is the A-section bottom,
            // `BLOCK_HEIGHT − D_HEIGHT` rows above it is the ceiling.
            let cell_top = ay - (i32::from(crate::bgdata::BLOCK_HEIGHT) - i32::from(D_HEIGHT));
            // Lowest bottom-row that still keeps the whole piece inside
            // the cell (piece extends `height − 1` rows upward).
            let min_bottom = cell_top + i32::from(piece.height) - 1;
            let y = engine_y.max(min_bottom);
            canvas.blit(piece, blockxco, y, Opacity::Or);
        }
    }
}

/// Movable C-piece — fires only when CURRENT is a "see-through" kind
/// (space / panelwof / pillartop) and the BELOW-LEFT neighbour is a
/// gate. Mirrors `FRAMEADV.S:drawmc → drawgatec`: AND a fixed mask
/// over the current cell's D-strip, then OR the gate's top piece.
/// The top piece repeats every 8 px the gate rises.
fn draw_mc(
    canvas: &mut Canvas,
    bg: &BiomeTables,
    me: TileKind,
    below_left: Tile,
    blockxco: i32,
    dy: i32,
    anim: Anim,
) {
    if !matches!(
        me,
        TileKind::Empty | TileKind::PanelWithoutFloor | TileKind::PillarTop
    ) {
        return;
    }
    if below_left.kind != TileKind::Gate {
        return;
    }
    if let Some(mask) = bg.resolve(GATE_C_MASK) {
        canvas.blit(mask, blockxco, dy, Opacity::And);
    }
    let phase = anim.gate_open(below_left.modifier) % 8;
    if let Some(piece) = bg.resolve(GATE_8C[phase as usize]) {
        canvas.blit(piece, blockxco, dy, Opacity::Or);
    }
}

/// Draw a gate's vertical bar grill, `open` px off the floor, into the cell
/// to the right of the gate tile. Mirrors `FRAMEADV.S:drawgateb`, or with
/// `over` `drawgatebf`: the bars once more, over a character behind them.
///
/// Stacks `GATE_B1` 8-pixel grill pieces from `gatebot − 12`
/// upward by 8 pixels each, stopping when the next piece's top
/// would rise above `blockthr = Ay − 59`. A closed gate fits
/// six middle pieces between the bottom strip and a variable-height
/// `GATE_8B[height − 1]` top piece that fills the leftover space —
/// matching the `:done` tail of `FRAMEADV.S:drawgateb` (without that
/// top piece the rendered gate had a black horizontal gap at the top
/// edge inside the bars).
fn draw_gate_bars(
    canvas: &mut Canvas,
    bg: &BiomeTables,
    blockxco: i32,
    ay: i32,
    open: i32,
    over: bool,
) {
    // The grill retracts upward as it opens: its bottom rises by `open`.
    let gate_bot = ay - 1 - open;
    // Bottom strip: added to the floor edge while it is low, else stored.
    let (id, y, opacity) = if over || gate_bot + 12 >= ay {
        (GATE_BOT_ORA, gate_bot - 2, Opacity::Or)
    } else {
        (GATE_BOT_STA, gate_bot, Opacity::Sta)
    };
    if let Some(piece) = bg.resolve(id) {
        canvas.blit(piece, blockxco, y, opacity);
    }
    let bars = if over { Opacity::Or } else { Opacity::Sta };
    // Middle grill pieces.
    let blockthr = ay - 59;
    let middle = bg.resolve(GATE_B1);
    let mut y = gate_bot - 12;
    while y - 7 >= blockthr && y >= 0 {
        if let Some(piece) = middle {
            canvas.blit(piece, blockxco, y, bars);
        }
        y -= 8;
    }
    // Variable-height top piece (`FRAMEADV.S:1889-1907`):
    //   desired_height = YCO − blockthr + 1, in 1..=8
    //   sprite        = GATE_8B[desired_height − 1]
    // `y` here is the YCO that *failed* the loop's `y-7 >= blockthr`
    // test, so it's the right starting point for the top piece.
    if y >= 0 && !over {
        let desired_height = y - blockthr + 1;
        if (1..=8).contains(&desired_height) {
            let idx = usize::try_from(desired_height - 1).unwrap_or(0);
            if let Some(piece) = bg.resolve(GATE_8B[idx]) {
                canvas.blit(piece, blockxco, y, Opacity::Sta);
            }
        }
    }
}

/// Draw the closed-exit door + stairs + top-repair into the cell to
/// the right of an exit tile. Mirrors `FRAMEADV.S:drawexitb` at
/// state=0 (gateposn = 0, door at rest).
///
/// * Stairs sit at `(blockxco + 1, ay − 12)` — skipped when this
///   room is the prince's start (the entrance side has no stairs)
///   or when the cell hugs the right wall (`blockxco >= 36`,
///   matching the original's "can't protrude off R" guard).
/// * Door pieces stack from `ay − 14` downward by 4 px each, with
///   `DOOR_MASK` AND'd then `DOOR` OR'd, until the next piece's
///   bottom would dip below `blockthr = dy − 67`. Top-row exits
///   (where blockthr would wrap negative in the original 6502
///   byte arithmetic) skip the door stack entirely.
/// * `TOP_REPAIR` paints the cell strip above the door so the
///   wall edge reads cleanly.
fn draw_exit_door(
    canvas: &mut Canvas,
    bg: &BiomeTables,
    blockxco: i32,
    ay: i32,
    dy: i32,
    draw_stairs: bool,
    open: i32,
) {
    let canvas_h = i32::from(ROOM_HEIGHT_PX);
    // `drawexitb` sets `XCO = blockxco + 1` once for the stairs and never
    // resets it, so the door, mask and top-repair share that column — else
    // the door sits a byte (7 px) left of the opening and the stairs show
    // through a strip on the right.
    let door_x = blockxco + 1;
    if draw_stairs && blockxco < 36 {
        if let Some(piece) = bg.resolve(STAIRS) {
            canvas.blit(piece, door_x, ay - 12, Opacity::Sta);
        }
    }
    let blockthr = dy - 67;
    if (0..canvas_h).contains(&blockthr) {
        // Both sprite refs are loop-invariant — resolve them once up
        // front so we don't re-index the BGTAB tables per slice.
        let door_mask = bg.resolve(DOOR_MASK);
        let door = bg.resolve(DOOR);
        // state=0 → gateposn=0; door bottom at `ay − 14`. As it opens the
        // door rises, lifting its bottom by `open` (the gap appears below).
        let mut y = ay - 14 - open;
        while y >= blockthr {
            if let Some(mask) = door_mask {
                canvas.blit(mask, door_x, y, Opacity::And);
            }
            if let Some(piece) = door {
                canvas.blit(piece, door_x, y, Opacity::Or);
            }
            y -= 4;
        }
    }
    let top_y = ay - 64;
    if (0..canvas_h).contains(&top_y) {
        if let Some(piece) = bg.resolve(TOP_REPAIR) {
            canvas.blit(piece, door_x, top_y, Opacity::Sta);
        }
    }
}

fn draw_front(canvas: &mut Canvas, bg: &BiomeTables, me: Tile, blockxco: i32, ay: i32, anim: Anim) {
    // `drawfrnt` (`FRAMEADV.S:760`) jumps straight to `drawslicerf` for
    // a slicer, bypassing the generic `FRONT_I` lookup. The front piece
    // is `slicerfrnt[i]` at `Ay`. The engine draws it with `maddfore`
    // (masked foreground add).
    if me.kind == TileKind::Slicer {
        let id = SLICER_FRNT[slicer_seq_index(anim.slicer_state(me.modifier))];
        if id != 0 {
            if let Some(piece) = bg.resolve(id) {
                canvas.blit(piece, blockxco, ay, Opacity::Mask);
            }
        }
        return;
    }
    if me.kind == TileKind::Block {
        let v = block_variant(me.modifier);
        if let Some(piece) = bg.resolve(BLOCK_FR[v]) {
            // Block front: Y offset is 0 per BGDATA (FRONT_Y[block]=0).
            canvas.blit(piece, blockxco, ay, Opacity::Sta);
        }
        return;
    }
    let piece_id = match (me.kind, me.modifier >> 5) {
        (TileKind::Flask, 2..=4 | 6..) => SPECIAL_FLASK,
        _ => FRONT_I[me.kind as usize],
    };
    if let Some(piece) = bg.resolve(piece_id) {
        let y = ay + i32::from(FRONT_Y[me.kind as usize]);
        let x = blockxco + i32::from(FRONT_X[me.kind as usize]);
        canvas.blit(piece, x, y, front_opacity(me.kind));
    }
}

/// Opacity for a generic `FRONT_I` piece, mirroring `drawfrnt`'s
/// `sta`-vs-`maddfore` split (`FRAMEADV.S:786-808`).
///
/// The engine stores (overwrites) only `archtop2..=archtop4`; every
/// other front piece — `archbot`, `posts`, gate/panel/pillar/flask/
/// mirror/rubble fronts — is drawn with `maddfore` (a masked add).
///
/// The game also stores dungeon `posts`, but its level-editor build draws
/// posts masked in every biome (`FRAMEADV.S:794`); so do we, since storing
/// them clobbers the floor edge in the tower biome.
fn front_opacity(kind: TileKind) -> Opacity {
    if matches!(
        kind,
        TileKind::ArchTop2 | TileKind::ArchTop3 | TileKind::ArchTop4
    ) {
        Opacity::Sta
    } else {
        Opacity::Mask
    }
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};

    fn vendor_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vendor/pop-apple2/04 Support")
    }

    fn load_level(n: u8) -> Level {
        Level::from_file(vendor_root().join("Levels").join(format!("LEVEL{n}"))).unwrap()
    }

    #[test]
    fn foreground_and_floors_cover_a_character() {
        let level = load_level(1);
        let bg = BiomeTables::load(&vendor_root(), Biome::Dungeon).unwrap();
        // A "character" filling the whole room, so whatever is not white
        // afterwards was drawn over it.
        let covered = |floors: &[(usize, usize, bool)]| {
            let white = |b: &mut [u8]| b.fill(0xff);
            let action = Action {
                at: (-9, 0),
                floors,
                slabs: &[],
            };
            compose_room_with_character(&level, 1, &bg, Anim::REST, action, white)
                .unwrap()
                .iter()
                .filter(|&&b| b != 0xff)
                .count()
        };
        let fronts = covered(&[]);
        assert!(fronts > 0, "room 1 has foreground pieces");
        assert!(fronts < ROOM_BYTES / 2, "most of the room is background");
        // A floor piece with a gap to its left hides him; others don't.
        let room = &level.rooms[0];
        let kind = |c, r| room.tile_at(c, r).unwrap().kind;
        let find = |gap: bool| {
            (0..3)
                .flat_map(|r| (1..10).map(move |c| (c, r)))
                .find(|&(c, r)| {
                    kind(c, r) == TileKind::Floor && (kind(c - 1, r) == TileKind::Empty) == gap
                })
                .unwrap()
        };
        let ((c, r), (sc, sr)) = (find(true), find(false));
        assert!(covered(&[(c, r, false)]) > fronts);
        assert!(covered(&[(c, r, true)]) > fronts);
        assert_eq!(covered(&[(sc, sr, false)]), fronts);
    }

    #[test]
    fn dungeon_tables_load() {
        let tables = BiomeTables::load(&vendor_root(), Biome::Dungeon).expect("DUN1 + DUN2 load");
        // Both tables ship a non-trivial number of sprites. Exact
        // counts differ between BGTAB1 (the full piece set) and BGTAB2
        // (extras / overflow), so we only sanity-check the floor here
        // — a stricter pin would just track vendor-file fingerprints.
        assert!(tables.table1.images.len() >= 30);
        assert!(tables.table2.images.len() >= 10);
    }

    #[test]
    fn dungeon_and_palace_load_diagnostics_are_clean() {
        // The vendored DUN / PAL tables match the canonical 1989 build
        // (per Peter Ferrie's writeup, only the tower biome shipped
        // truncated in the 3.5" rebuild). Diagnostics should be empty.
        for biome in [Biome::Dungeon, Biome::Palace] {
            let tables = BiomeTables::load(&vendor_root(), biome).expect("biome tables load");
            let issues = tables.load_diagnostics();
            assert!(
                issues.is_empty(),
                "{biome:?} should load without diagnostics; got: {issues:?}",
            );
        }
    }

    #[test]
    fn tower_biome_surfaces_known_truncation() {
        // Pin the fingerprint flagged in #109 / #110 / #112: in
        // `IMG.BGTAB.TWR1` sprite 0x1b (`looseb`) collapses to a 1×1
        // placeholder where DUN1 carries 21×12 and PAL1 carries
        // 28×13. The diagnostic exists so the editor can surface a
        // clear explanation instead of silently rendering with the
        // visible floor gaps.
        let tables = BiomeTables::load(&vendor_root(), Biome::Tower).expect("TWR tables load");
        let issues = tables.load_diagnostics();
        assert_eq!(
            issues,
            vec![BiomeTablesIssue::TruncatedSprite {
                biome: Biome::Tower,
                table: BgTable::One,
                sprite_id: 0x1b,
                width_bytes: 1,
                height: 1,
                role: "`looseb` — `drawlooseb` spillover (FRAMEADV.S:1388)",
            }],
        );
    }

    #[test]
    fn is_placeholder_requires_dimensions_and_byte() {
        // The fingerprint is 1×1 AND byte=0x80. A 1×1 sprite with a
        // different byte is presumed legitimate (e.g. a custom or
        // repaired table) and should NOT trip the diagnostic.
        use crate::draz::image_table::Image;
        let placeholder = Image {
            width_bytes: 1,
            height: 1,
            bitmap: vec![0x80],
        };
        assert!(is_placeholder(&placeholder));
        let non_placeholder = Image {
            width_bytes: 1,
            height: 1,
            bitmap: vec![0x7f],
        };
        assert!(!is_placeholder(&non_placeholder));
        let bigger = Image {
            width_bytes: 3,
            height: 12,
            bitmap: vec![0; 36],
        };
        assert!(!is_placeholder(&bigger));
    }

    #[test]
    fn truncated_sprite_diagnostic_message_mentions_workaround() {
        // The Display impl must point at `docs/copy-protection.md` so
        // the editor banner (and any future stderr-warning surface)
        // gets users to the workaround in one hop.
        let tables = BiomeTables::load(&vendor_root(), Biome::Tower).unwrap();
        let msg = tables
            .load_diagnostics()
            .iter()
            .map(|i| format!("{i}"))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(msg.contains("docs/copy-protection.md"), "got:\n{msg}");
        assert!(msg.contains("IMG.BGTAB.TWR1"), "got:\n{msg}");
    }

    #[test]
    fn render_level1_room1_produces_full_size_frame() {
        // LEVEL1 room 1 is the prince start. Verify the framebuffer
        // comes back at the expected screen dimensions, isn't
        // all-zero, and is reproducible from the same inputs.
        let level = load_level(1);
        let tables = BiomeTables::load(&vendor_root(), Biome::Dungeon).unwrap();
        let frame =
            render_room(&level, 1, &tables, RenderMode::Monochrome).expect("room 1 renders");
        assert_eq!(frame.width, 280);
        assert_eq!(frame.height, 192);
        let nonblack = frame
            .pixels
            .chunks_exact(4)
            .filter(|p| p[0..3] != [0, 0, 0])
            .count();
        assert!(
            nonblack > 100,
            "expected non-trivial sprite coverage; got {nonblack} non-black pixels"
        );
        // Determinism: same call again hashes identically.
        let again = render_room(&level, 1, &tables, RenderMode::Monochrome).unwrap();
        assert_eq!(frame.pixels, again.pixels);
    }

    #[test]
    fn render_returns_none_for_out_of_range_room() {
        let level = load_level(1);
        let tables = BiomeTables::load(&vendor_root(), Biome::Dungeon).unwrap();
        assert!(render_room(&level, 0, &tables, RenderMode::Monochrome).is_none());
        assert!(render_room(&level, 25, &tables, RenderMode::Monochrome).is_none());
    }

    #[test]
    fn every_bundled_level_renders_room_one() {
        // Catches OOB indexing, missing biome files, and panics in the
        // BGDATA tables for any of the 15 bundled levels.
        for n in 0u8..=14 {
            let level = load_level(n);
            let biome = Biome::for_level(usize::from(n)).expect("bundled biome");
            let tables = BiomeTables::load(&vendor_root(), biome).expect("biome tables");
            let frame = render_room(&level, 1, &tables, RenderMode::Monochrome).expect("renders");
            assert_eq!(frame.width, 280);
            assert_eq!(frame.height, 192);
        }
    }

    #[test]
    fn ntsc_and_mono_modes_produce_different_output() {
        let level = load_level(1);
        let tables = BiomeTables::load(&vendor_root(), Biome::Dungeon).unwrap();
        let mono = render_room(&level, 1, &tables, RenderMode::Monochrome).unwrap();
        let ntsc = render_room(&level, 1, &tables, RenderMode::NtscColor).unwrap();
        assert_eq!(mono.pixels.len(), ntsc.pixels.len());
        assert_ne!(mono.pixels, ntsc.pixels);
    }

    /// Synth a single-room mini-level for renderer-bug pinning. All
    /// rooms after the seed are blank so cross-room neighbour fetches
    /// land on `Empty` tiles cleanly.
    fn synth_level_with(tiles: [Tile; ROOM_WIDTH * ROOM_HEIGHT]) -> Level {
        // Base off a real level so headers + maps parse — then poke
        // the room 1 tiles. Reusing LEVEL0 also gives the dungeon
        // biome, so loading DUN1/DUN2 works.
        let mut level = load_level(0);
        level.rooms[0] = crate::level::Room { tiles };
        level
    }

    /// True if any pixel in the canvas rect `(x0..x1, y0..y1)` is
    /// non-black (i.e. the renderer drew something there).
    fn has_non_black(frame: &Frame, x0: u32, y0: u32, x1: u32, y1: u32) -> bool {
        let w = frame.width;
        for y in y0..y1 {
            for x in x0..x1 {
                let i = ((y * w + x) * 4) as usize;
                if frame.pixels[i..i + 3] != [0, 0, 0] {
                    return true;
                }
            }
        }
        false
    }

    #[test]
    fn loose_floor_renders_as_floor_at_rest() {
        // Regression: pre-fix the editor showed loose tiles as
        // completely empty cells (PIECE_A[loose] = 0, PIECE_D[loose]
        // = 0). The render now substitutes LOOSE_A[0] / LOOSE_D[0]
        // for the at-rest visual.
        let mut tiles = [Tile::default(); ROOM_WIDTH * ROOM_HEIGHT];
        // Single loose floor in the middle of the top row, with
        // Empty (= space) tiles to either side so left-neighbour
        // pieceb can't accidentally fill the cell.
        tiles[5] = Tile {
            kind: TileKind::LooseFloor,
            variant: 0,
            modifier: 0,
        };
        let level = synth_level_with(tiles);
        let tables = BiomeTables::load(&vendor_root(), Biome::Dungeon).unwrap();
        let frame = render_room(&level, 1, &tables, RenderMode::Monochrome).unwrap();
        // Loose tile sits at row 0, col 5. Cell occupies screen
        // (col*28..(col+1)*28, 2..65) (top row's D-strip at y=65).
        // The D-strip alone (3 px tall) would put any pixels in
        // y=62..65; the LOOSE_A substitution adds extra pixels above
        // that. Probe well above the strip — pre-fix this area was
        // all black.
        assert!(
            has_non_black(&frame, 140, 50, 168, 62),
            "loose-floor A-section should be visible above the D-strip"
        );
    }

    #[test]
    fn slicer_renders_mechanism_at_rest() {
        // Regression: pre-fix slicer cells rendered as bare floor
        // (PIECE_A[slicer] = 0 and `drawslicera` was not ported), so the
        // chomper mechanism was invisible — the "missing triangular
        // segment" the level browser showed. `draw_ma` now draws the
        // retracted bottom/top housing and `draw_front` the front face.
        let idx = ROOM_WIDTH + 5; // middle row, col 5
        let mut tiles = [Tile::default(); ROOM_WIDTH * ROOM_HEIGHT];
        tiles[idx] = Tile {
            kind: TileKind::Slicer,
            variant: 0,
            modifier: 0,
        };
        let level = synth_level_with(tiles);
        let tables = BiomeTables::load(&vendor_root(), Biome::Dungeon).unwrap();
        let slicer = render_room(&level, 1, &tables, RenderMode::Monochrome).unwrap();

        // Baseline: an all-empty room. The slicer's cell column must
        // gain pixels *above* the floor D-strip (y < 125), which is
        // exactly the region that was black pre-fix.
        let empty = render_room(
            &synth_level_with([Tile::default(); ROOM_WIDTH * ROOM_HEIGHT]),
            1,
            &tables,
            RenderMode::Monochrome,
        )
        .unwrap();

        let count_above_strip = |f: &Frame| -> usize {
            let mut n = 0;
            for y in 60..124u32 {
                for x in 140..168u32 {
                    let i = ((y * f.width + x) * 4) as usize;
                    if f.pixels[i..i + 3] != [0, 0, 0] {
                        n += 1;
                    }
                }
            }
            n
        };
        assert!(
            count_above_strip(&slicer) > count_above_strip(&empty),
            "slicer mechanism should add pixels above the floor strip"
        );
    }

    #[test]
    fn slicer_stays_within_its_own_cell() {
        // Regression: the engine telescopes the slicer's top blade up to
        // ~85 px above `Ay`, which lands it in the cell *above* the
        // slicer mid-animation — in a per-cell editor preview that shows
        // as a second, broken slicer one cell up while the slicer's own
        // top-right stays black. `draw_slicer_a` now clamps the top piece
        // into its own cell. Pin it: across every animation phase, a
        // slicer adds zero pixels to the cell above (here `Empty`), so
        // the column above its own cell top is byte-identical with and
        // without the slicer.
        let tables = BiomeTables::load(&vendor_root(), Biome::Dungeon).unwrap();
        let col = 5usize;
        let w = ROOM_BYTES_WIDTH;
        // Middle-row slicer: Ay = 125, cell top = 125 - (63 - 3) = 65.
        let cell_top = 65usize;
        let render = |slicer: bool, st: u32| -> Box<[u8; ROOM_BYTES]> {
            let mut t = [Tile::default(); ROOM_WIDTH * ROOM_HEIGHT];
            if slicer {
                t[ROOM_WIDTH + col] = Tile {
                    kind: TileKind::Slicer,
                    variant: 0,
                    modifier: 0,
                };
            }
            compose_room_bytes(
                &synth_level_with(t),
                1,
                &tables,
                Anim {
                    tick: st * 4,
                    traps: true,
                },
            )
            .unwrap()
        };
        for st in 0u32..=6 {
            let base = render(false, st);
            let with = render(true, st);
            for y in 0..cell_top {
                for c in 0..4usize {
                    let i = y * w + col * 4 + c;
                    assert_eq!(
                        base[i], with[i],
                        "slicer leaked a pixel into the cell above at y={y} \
                         byte={c} (state {st})"
                    );
                }
            }
            // And it must still draw *something* inside its own cell.
            let own: usize = (cell_top..ROOM_BYTES_HEIGHT)
                .flat_map(|y| (0..4).map(move |c| (y, c)))
                .filter(|&(y, c)| with[y * w + col * 4 + c] != base[y * w + col * 4 + c])
                .count();
            assert!(own > 0, "slicer drew nothing in its own cell (state {st})");
        }
    }

    #[test]
    fn tower_biome_fallback_fills_truncated_sprites() {
        // The tower biome's looseb (0x1b) etc. are truncated 1x1 placeholders
        // (#112). Attaching a dungeon fallback should substitute the
        // complete sprite, filling the floor edges that were gaps.
        // LV9 R5 has loose + up-pressplate tiles that spill 0x1b.
        let level = load_level(9);
        let plain = BiomeTables::load(&vendor_root(), Biome::Tower).unwrap();
        let with_fb = BiomeTables::load(&vendor_root(), Biome::Tower)
            .unwrap()
            .with_fallback(BiomeTables::load(&vendor_root(), Biome::Dungeon).unwrap());
        let a = render_room(&level, 5, &plain, RenderMode::Monochrome).unwrap();
        let b = render_room(&level, 5, &with_fb, RenderMode::Monochrome).unwrap();
        assert_ne!(
            a.pixels, b.pixels,
            "fallback should change the truncated-sprite render"
        );
        let lit = |f: &Frame| {
            f.pixels
                .chunks_exact(4)
                .filter(|p| p[0..3] != [0, 0, 0])
                .count()
        };
        assert!(
            lit(&b) > lit(&a),
            "fallback should fill truncated floor edges with more lit pixels"
        );
    }

    #[test]
    fn block_variant1_wall_uses_same_biome_variant0_in_tower() {
        // The tower biome's BLOCK_B[1] (0x6f) is truncated; the same-biome
        // alias makes a variant-1 block render its wall from the intact
        // variant-0 sprite (0x84) — so a variant-1 block's right-face
        // cell renders identically to a variant-0 block's, in the tower's
        // own colour (not the dungeon-fallback colour).
        let cell = ROOM_WIDTH + 4; // middle row, col 4; col 5 gets the wall
        let mk = |modifier: u8| {
            let mut tiles = [Tile::default(); ROOM_WIDTH * ROOM_HEIGHT];
            tiles[cell] = Tile {
                kind: TileKind::Block,
                variant: 0,
                modifier,
            };
            synth_level_with(tiles)
        };
        let tower = BiomeTables::load(&vendor_root(), Biome::Tower)
            .unwrap()
            .with_fallback(BiomeTables::load(&vendor_root(), Biome::Dungeon).unwrap());
        let v0 = render_room(&mk(0), 1, &tower, RenderMode::NtscColor).unwrap();
        let v1 = render_room(&mk(1), 1, &tower, RenderMode::NtscColor).unwrap();
        assert_eq!(
            v0.pixels, v1.pixels,
            "variant-1 block wall should alias to the variant-0 sprite in tower"
        );
    }

    #[test]
    fn conflicted_cells_flags_tower_truncations_not_dungeon() {
        // A tower room with loose / pressplate / block:01 tiles draws
        // truncated sprites (#112) and should be flagged; the same tiles
        // under the complete dungeon tables are not conflicted.
        let level = load_level(9);
        let tower = BiomeTables::load(&vendor_root(), Biome::Tower).unwrap();
        let dungeon = BiomeTables::load(&vendor_root(), Biome::Dungeon).unwrap();
        assert!(
            !conflicted_cells(&level, 5, &tower).is_empty(),
            "tower room 5 should flag truncated-sprite cells"
        );
        assert!(
            conflicted_cells(&level, 5, &dungeon).is_empty(),
            "dungeon tables are complete for these tiles — no conflicts"
        );
    }

    #[test]
    fn sword_renders_on_floor() {
        // Regression: sword cells rendered as bare floor — PIECE_A[sword]
        // is 0x00 and the sword sprite comes from `drawsworda`, which was
        // initially not ported (the "triangular missing floor" in LV1
        // R15). draw_ma now draws swordgleam0.
        let idx = ROOM_WIDTH + 5; // middle row, col 5
        let mut tiles = [Tile::default(); ROOM_WIDTH * ROOM_HEIGHT];
        tiles[idx] = Tile {
            kind: TileKind::Sword,
            variant: 0,
            modifier: 0,
        };
        let sword = render_room(
            &synth_level_with(tiles),
            1,
            &BiomeTables::load(&vendor_root(), Biome::Dungeon).unwrap(),
            RenderMode::Monochrome,
        )
        .unwrap();
        let tables = BiomeTables::load(&vendor_root(), Biome::Dungeon).unwrap();
        let empty = render_room(
            &synth_level_with([Tile::default(); ROOM_WIDTH * ROOM_HEIGHT]),
            1,
            &tables,
            RenderMode::Monochrome,
        )
        .unwrap();
        let count = |f: &Frame| -> usize {
            let mut n = 0;
            for y in 80..124u32 {
                for x in 140..168u32 {
                    let i = ((y * f.width + x) * 4) as usize;
                    if f.pixels[i..i + 3] != [0, 0, 0] {
                        n += 1;
                    }
                }
            }
            n
        };
        assert!(
            count(&sword) > count(&empty),
            "sword sprite should add pixels over the bare floor cell"
        );
    }

    #[test]
    fn animation_phase_changes_output() {
        // A torch + slicer room at a non-rest phase must differ from the
        // at-rest render, and `Anim::REST` via the animated entry point
        // must equal the static `render_room` output.
        let mut tiles = [Tile::default(); ROOM_WIDTH * ROOM_HEIGHT];
        tiles[ROOM_WIDTH + 3] = Tile {
            kind: TileKind::Torch,
            variant: 0,
            modifier: 0,
        };
        tiles[ROOM_WIDTH + 6] = Tile {
            kind: TileKind::Slicer,
            variant: 0,
            modifier: 0,
        };
        let level = synth_level_with(tiles);
        let tables = BiomeTables::load(&vendor_root(), Biome::Dungeon).unwrap();
        let rest = render_room(&level, 1, &tables, RenderMode::Monochrome).unwrap();
        let moved = render_room_animated(
            &level,
            1,
            &tables,
            RenderMode::Monochrome,
            Anim {
                tick: 20,
                traps: true,
            },
        )
        .unwrap();
        assert_ne!(
            rest.pixels, moved.pixels,
            "animated phase should differ from the rest pose"
        );
        let rest2 =
            render_room_animated(&level, 1, &tables, RenderMode::Monochrome, Anim::REST).unwrap();
        assert_eq!(
            rest.pixels, rest2.pixels,
            "Anim::REST must match the static render"
        );
    }

    #[test]
    fn archpanel_bridges_arch_to_panel() {
        // Regression: a panelwof whose left neighbour is an archtop1
        // must draw the `archpanel` transition piece (sprite 0xa1) in
        // its A-section — PIECE_A[panelwof] is empty, so without the
        // `drawa` special (FRAMEADV.S:1151) the cell between an arch and
        // a wall panel was blank (the gap left of LV4 R6's panelwof).
        let panel_at = 5usize; // row 0, col 5
        let with_arch = {
            let mut tiles = [Tile::default(); ROOM_WIDTH * ROOM_HEIGHT];
            tiles[panel_at - 1] = Tile {
                kind: TileKind::ArchTop1,
                variant: 0,
                modifier: 0,
            };
            tiles[panel_at] = Tile {
                kind: TileKind::PanelWithoutFloor,
                variant: 0,
                modifier: 2,
            };
            synth_level_with(tiles)
        };
        let without_arch = {
            // Left neighbour is Empty → no archpanel substitution.
            let mut tiles = [Tile::default(); ROOM_WIDTH * ROOM_HEIGHT];
            tiles[panel_at] = Tile {
                kind: TileKind::PanelWithoutFloor,
                variant: 0,
                modifier: 2,
            };
            synth_level_with(tiles)
        };
        let tables = BiomeTables::load(&vendor_root(), Biome::Palace).unwrap();
        let a = render_room(&with_arch, 1, &tables, RenderMode::Monochrome).unwrap();
        let b = render_room(&without_arch, 1, &tables, RenderMode::Monochrome).unwrap();
        // Panel cell A-section: x 140..168, above the top-row D-strip.
        let count = |f: &Frame| -> usize {
            let mut n = 0;
            for y in 20..60u32 {
                for x in 140..168u32 {
                    let i = ((y * f.width + x) * 4) as usize;
                    if f.pixels[i..i + 3] != [0, 0, 0] {
                        n += 1;
                    }
                }
            }
            n
        };
        assert!(
            count(&a) > count(&b),
            "archpanel piece should fill the arch-to-panel cell"
        );
    }

    #[test]
    fn torch_emits_flame_in_right_cell() {
        // Regression: pre-fix torches had no flame because `drawmb`
        // wasn't wired up. The flame sprite belongs to the cell to
        // the right of the torch base.
        let mut tiles = [Tile::default(); ROOM_WIDTH * ROOM_HEIGHT];
        // Torch in middle row, col 3 — flame should appear in col 4
        // at roughly Ay − 43 above the row baseline.
        tiles[ROOM_WIDTH + 3] = Tile {
            kind: TileKind::Torch,
            variant: 0,
            modifier: 0,
        };
        let level = synth_level_with(tiles);
        let tables = BiomeTables::load(&vendor_root(), Biome::Dungeon).unwrap();
        let frame = render_room(&level, 1, &tables, RenderMode::Monochrome).unwrap();
        // Middle row Ay = 125, flame baseline at y = 82. Probe a
        // band around the right-of-torch cell.
        assert!(
            has_non_black(&frame, 112, 70, 168, 95),
            "torch flame should be visible in the cell to the right"
        );
    }

    #[test]
    fn preview_tile_renders_and_animates() {
        // The editor's tile preview (#89) builds a one-tile level and cycles
        // it through `Anim.tick`. A torch is the reliable ambient animator:
        // it must render something and its flame must change across ticks.
        let tables = BiomeTables::load(&vendor_root(), Biome::Dungeon).unwrap();
        let tile = Tile {
            kind: TileKind::Torch,
            variant: 0,
            modifier: 0,
        };
        let level = Level::preview_tile(tile, 4, 1);
        let render = |tick| {
            render_room_animated(
                &level,
                1,
                &tables,
                RenderMode::Monochrome,
                Anim { tick, traps: true },
            )
            .unwrap()
        };
        let f0 = render(0);
        assert!(
            f0.pixels.chunks_exact(4).any(|p| p[0] | p[1] | p[2] != 0),
            "the previewed torch renders (not an all-black frame)"
        );
        assert!(
            (1..16).any(|t| render(t).pixels != f0.pixels),
            "the torch flame animates across ticks"
        );
    }

    #[test]
    fn loose_floor_wobbles_when_previewed() {
        // At rest a loose floor reads as intact floor; the trap preview
        // cycles its `LOOSE_A` cracked frames + `LOOSE_B_Y` bob (#111).
        let tables = BiomeTables::load(&vendor_root(), Biome::Dungeon).unwrap();
        let tile = Tile {
            kind: TileKind::LooseFloor,
            variant: 0,
            modifier: 0,
        };
        let level = Level::preview_tile(tile, 4, 1);
        let rest =
            render_room_animated(&level, 1, &tables, RenderMode::Monochrome, Anim::REST).unwrap();
        let wobble = |tick| {
            render_room_animated(
                &level,
                1,
                &tables,
                RenderMode::Monochrome,
                Anim { tick, traps: true },
            )
            .unwrap()
        };
        assert!(
            (1..33).any(|t| wobble(t).pixels != rest.pixels),
            "the previewed loose floor wobbles across ticks"
        );
    }

    #[test]
    fn gate_and_exit_open_in_the_preview() {
        // Both render closed at rest; the trap preview cycles them open (#111).
        let tables = BiomeTables::load(&vendor_root(), Biome::Dungeon).unwrap();
        for kind in [TileKind::Gate, TileKind::Exit] {
            let tile = Tile {
                kind,
                variant: 0,
                modifier: 0,
            };
            let level = Level::preview_tile(tile, 4, 1);
            let rest = render_room_animated(&level, 1, &tables, RenderMode::Monochrome, Anim::REST)
                .unwrap();
            let cycle = |tick| {
                render_room_animated(
                    &level,
                    1,
                    &tables,
                    RenderMode::Monochrome,
                    Anim { tick, traps: true },
                )
                .unwrap()
            };
            assert!(
                (1..40).any(|t| cycle(t).pixels != rest.pixels),
                "{kind:?} should open across the trap-preview ticks"
            );
        }
    }

    #[test]
    fn a_gate_and_a_plate_are_drawn_in_their_current_state() {
        let tables = BiomeTables::load(&vendor_root(), Biome::Dungeon).unwrap();
        let tile = |kind, modifier| {
            let variant = 0;
            Level::preview_tile(
                Tile {
                    kind,
                    variant,
                    modifier,
                },
                4,
                1,
            )
        };
        let bytes = |l: &Level| compose_room_bytes(l, 1, &tables, Anim::REST).unwrap();
        // The middle of the gateway, just above the floor.
        let lit_low = |l: &Level| {
            let b = bytes(l);
            (100..112).any(|y| b[y * ROOM_BYTES_WIDTH + 21] & 0x7f != 0)
        };
        assert!(lit_low(&tile(TileKind::Gate, 0)));
        assert!(!lit_low(&tile(TileKind::Gate, GATE_TOP)));

        let mut plate = tile(TileKind::UPressPlate, 7);
        let up = bytes(&plate);
        plate.set_plate_timer(7, 5);
        assert_ne!(up, bytes(&plate));
        assert_eq!(bytes(&plate), bytes(&tile(TileKind::Floor, 0)));
    }

    #[test]
    fn gate_emits_bars_in_right_cell() {
        // Regression: pre-fix gates rendered as plain floor in the
        // right cell because `drawgateb` wasn't wired. At state=0
        // (closed) the bars fill most of the vertical cell.
        let mut tiles = [Tile::default(); ROOM_WIDTH * ROOM_HEIGHT];
        tiles[ROOM_WIDTH + 2] = Tile {
            kind: TileKind::Gate,
            variant: 0,
            modifier: 0,
        };
        let level = synth_level_with(tiles);
        let tables = BiomeTables::load(&vendor_root(), Biome::Dungeon).unwrap();
        let frame = render_room(&level, 1, &tables, RenderMode::Monochrome).unwrap();
        // Gate's right cell is col 3, middle row (Ay = 125). The
        // bars span roughly y = 70..125. Probe the middle of that
        // band.
        assert!(
            has_non_black(&frame, 84, 80, 112, 120),
            "closed-gate bars should fill the cell to the right"
        );
    }

    #[test]
    fn exit_emits_door_in_right_cell() {
        // Regression: pre-fix exit tiles rendered as plain floor
        // because `drawexitb` wasn't wired. At state=0 (closed) the
        // door stack fills the cell to the right vertically.
        let mut tiles = [Tile::default(); ROOM_WIDTH * ROOM_HEIGHT];
        // Bottom row, col 4 — door pieces in col 5.
        tiles[2 * ROOM_WIDTH + 4] = Tile {
            kind: TileKind::Exit,
            variant: 0,
            modifier: 0,
        };
        let level = synth_level_with(tiles);
        let tables = BiomeTables::load(&vendor_root(), Biome::Dungeon).unwrap();
        // Pick a room id different from the bundled prince start so
        // the stairs piece also draws (and we get the door + stairs
        // combo this test cares about).
        let start = level.prince_start().screen;
        let render_room_id = if start == 1 { 2 } else { 1 };
        let frame = render_room(&level, render_room_id, &tables, RenderMode::Monochrome).unwrap();
        // Bottom row Ay = 188; door stack spans roughly y = 124..174.
        // Probe the middle of that band, cell to right of the exit
        // (col 5 → x = 140..168).
        assert!(
            has_non_black(&frame, 140, 130, 168, 170),
            "closed exit door should fill the cell to the right"
        );
    }

    #[test]
    fn exit_stairs_present_outside_start_room_absent_inside() {
        // The `drawexitb` stairs piece (`STAIRS`) at `(blockxco + 1,
        // Ay − 12)` is drawn only when the current room is NOT the
        // prince's start (`FRAMEADV.S:1635`). Render the same exit
        // tile as both a start and a non-start room and confirm the
        // stairs band differs.
        let mut tiles = [Tile::default(); ROOM_WIDTH * ROOM_HEIGHT];
        tiles[2 * ROOM_WIDTH + 4] = Tile {
            kind: TileKind::Exit,
            variant: 0,
            modifier: 0,
        };
        let level = synth_level_with(tiles);
        let tables = BiomeTables::load(&vendor_root(), Biome::Dungeon).unwrap();
        // Derive the start room from the level header rather than
        // hard-coding it — that way an unrelated vendor / INFO header
        // change doesn't break this test silently.
        let start = level.prince_start().screen;
        let non_start = if start == 1 { 2 } else { 1 };
        let with_stairs = render_room(&level, non_start, &tables, RenderMode::Monochrome).unwrap();
        let without_stairs = render_room(&level, start, &tables, RenderMode::Monochrome).unwrap();
        // Whole-frame inequality: the start-room render skips the
        // stairs sprite, so some pixels must differ between the two.
        // Pinning a tighter pixel rect would couple the test to the
        // stairs sprite's exact shape, and a lit-pixel count would be
        // fragile too — `Opacity::Sta` *overwrites* canvas bytes, so
        // the stairs branch can clear previously-lit pixels just as
        // easily as it adds new ones.
        assert_ne!(
            with_stairs.pixels, without_stairs.pixels,
            "stairs flag should produce a visibly different render",
        );
    }
}
