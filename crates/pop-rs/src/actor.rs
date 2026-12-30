//! The characters: a port of the original controller (`CTRL.S`, `COLL.S`,
//! `CTRLSUBS.S`), routine by routine. As there, the player and his opponents
//! share it and differ in who holds the joystick; `fight.rs` has the sword
//! fighting and the opponents' minds.
//!
//! Positions use the original's coordinates: x on a 140-wide screen (14 units
//! per tile, tile 0 starting at 58, two pixels each) and y in scan-lines. `x`
//! is the edge of the figure he turns around; which tile he stands in depends
//! on the foot mark of the frame being shown ([`Actor::base_x`]), so every frame
//! keeps its own contact point. Changing one rule here in isolation tends to
//! break another: check the `.S` routine named in the comment first.

// Tile and sprite coordinates are small and range-checked before casting.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

mod fight;

pub(crate) use fight::Post;

use pop_assets::anim::{self, FrameDef, SeqOp, SpriteRef};
use pop_assets::bgdata::ROOM_WIDTH_BYTES;
use pop_assets::draz::image_table::{Image, ImageTable};
use pop_assets::level::{Level, RoomNeighbours, TileKind, ROOM_HEIGHT, ROOM_WIDTH};
use pop_assets::sprite::Cel;

use crate::backend::InputState;
use crate::music::Song;
use crate::sound::Sound;

/// Width of a room in x units.
const SCREEN_W: i32 = 140;
/// X of the left screen edge (`ScrnLeft`).
const SCREEN_LEFT: i32 = 58;
/// Tile width in x units.
const TILE_W: i32 = 14;
/// Tile height in scan-lines.
const TILE_H: i32 = 63;
/// How far the floor's centre line is shifted from the tile edge (`angle`).
const ANGLE: i32 = 7;

/// Y of the line he stands on in `row` (`FloorY`).
pub(crate) fn floor_y(row: i32) -> i32 {
    55 + TILE_H * row
}

/// First scan-line of `row` (`BlockTop`).
fn row_top(row: i32) -> i32 {
    3 + TILE_H * row
}

/// Row containing scan-line `y`; `-1` above the room, `3` below it.
fn row_at(y: i32) -> i32 {
    (y - row_top(0)).div_euclid(TILE_H).clamp(-1, 3)
}

/// Column containing `x` (`GETBLOCKX`).
fn col_at(x: i32) -> i32 {
    (x - SCREEN_LEFT).div_euclid(TILE_W)
}

/// X of the left edge of column `col` (`GETBLOCKEJ`).
fn col_edge(col: i32) -> i32 {
    SCREEN_LEFT + TILE_W * col
}

/// `true` for the tiles he can stand on — all but `CMPSPACE`'s "space".
pub(crate) fn has_floor(kind: TileKind) -> bool {
    !matches!(
        kind,
        TileKind::Empty
            | TileKind::PillarTop
            | TileKind::PanelWithoutFloor
            | TileKind::Block
            | TileKind::ArchTop1
            | TileKind::ArchTop2
            | TileKind::ArchTop3
            | TileKind::ArchTop4
    )
}

fn is_panel(kind: TileKind) -> bool {
    matches!(kind, TileKind::PanelWithFloor | TileKind::PanelWithoutFloor)
}

/// Where a tile's wall starts and ends, from the tile's left edge
/// (`CMPBARR` + `BarL`, `BarR`). An open gate or slicer counts too, see
/// [`Edges::passes`].
fn wall(kind: TileKind) -> Option<(i32, i32)> {
    match kind {
        TileKind::Block => Some((0, 13)),
        TileKind::Gate => Some((12, 13)),
        TileKind::Mirror | TileKind::Slicer => Some((0, 2)),
        _ if is_panel(kind) => Some((12, 13)),
        _ => None,
    }
}

/// A slicer's state (low 7 bits) when its jaws are shut (`slicerExt`).
pub(crate) const SLICER_SHUT: u8 = 2;

/// A tile looked up from some room, and where it really is (`RDBLOCK`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Block {
    /// Room id; `0` is the solid void around the level.
    pub room: u8,
    pub col: i32,
    pub row: i32,
    pub kind: TileKind,
    /// The tile's state byte (`BLUESPEC`).
    pub state: u8,
}

impl Block {
    /// Its index in the room's tiles. Meaningless in the void, room 0.
    pub fn index(&self) -> usize {
        (self.row * ROOM_WIDTH as i32 + self.col) as usize
    }
}

/// What the controller reads about the world.
#[derive(Clone, Copy)]
pub(crate) struct Stage<'a> {
    /// Level number.
    pub number: u8,
    pub level: &'a Level,
    pub chtabs: &'a [Option<ImageTable>],
}

impl<'a> Stage<'a> {
    /// The rooms next to `room`; none around the void.
    fn links(&self, room: u8) -> RoomNeighbours {
        usize::from(room)
            .checked_sub(1)
            .and_then(|i| self.level.room_links().get(i))
            .copied()
            .unwrap_or_default()
    }

    /// The tile at `(col, row)` of `room`, following the room links when the
    /// coordinates lie outside it.
    pub fn block(&self, mut room: u8, mut col: i32, mut row: i32) -> Block {
        let (w, h) = (ROOM_WIDTH as i32, ROOM_HEIGHT as i32);
        while !(0..w).contains(&col) || !(0..h).contains(&row) {
            let link = self.links(room);
            if col < 0 {
                (room, col) = (link.left, col + w);
            } else if col >= w {
                (room, col) = (link.right, col - w);
            } else if row < 0 {
                (room, row) = (link.up, row + h);
            } else {
                (room, row) = (link.down, row - h);
            }
        }
        let tile = usize::from(room)
            .checked_sub(1)
            .and_then(|i| self.level.rooms.get(i))
            .and_then(|r| r.tile_at(col as usize, row as usize));
        Block {
            room,
            col,
            row,
            kind: tile.map_or(TileKind::Block, |t| t.kind),
            state: tile.map_or(0, |t| t.modifier),
        }
    }

    fn sprite(&self, sprite: SpriteRef) -> Option<&'a Image> {
        self.chtabs
            .get(usize::from(sprite.chtab).checked_sub(1)?)?
            .as_ref()?
            .images
            .get(sprite.index)
    }
}

/// Too low a gate to climb past (`gclimbthres`).
fn is_low_gate(b: Block) -> bool {
    b.kind == TileKind::Gate && b.state / 4 < 6
}

/// How dangerous spikes are (`GETSPIKES`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Spikes {
    /// In, going in, stuck in someone, or no spikes at all.
    Safe,
    Out,
    Springing,
}

fn spikes_out(b: Block) -> Spikes {
    match (b.kind, b.state) {
        (TileKind::Spikes, 0x80..=0xfe) => Spikes::Out,
        (TileKind::Spikes, 1..=4) => Spikes::Springing,
        _ => Spikes::Safe,
    }
}

/// The figure's extent (`SETUPCHAR`, `GETEDGES`).
struct Edges {
    height: i32,
    /// Screen pixel the figure starts at (facing left) or ends at (right).
    anchor_px: i32,
    /// Bottom scan-line.
    bottom: i32,
    top: i32,
    left: i32,
    right: i32,
    /// `left` / `right` as walls see them: thinner for some frames.
    hit_left: i32,
    hit_right: i32,
}

impl Edges {
    /// `true` if `b` is a gate raised high enough for him (`gatebarr?`).
    fn passes(&self, b: Block) -> bool {
        b.kind == TileKind::Gate && i32::from(b.state / 4) + 6 >= self.height
    }

    /// `true` if he can walk through `b` just now (`CHECKCOLL`).
    fn clears(&self, b: Block) -> bool {
        self.passes(b) || (b.kind == TileKind::Slicer && b.state != SLICER_SHUT)
    }
}

/// Which wall edges he overlapped, per column (`CHECKBARR`'s `SN`/`CD`
/// buffers). `None`: column not looked at.
type Overlaps = [Option<Overlap>; ROOM_WIDTH];

#[derive(Clone, Copy, Debug)]
struct Overlap {
    room: u8,
    left_edge: bool,
    right_edge: bool,
}

/// One key: `-1` freshly pressed and unused, `1` used and still held, `0`
/// released (`clrF`, `clrB`, `clrU`, `clrD`, `clrbtn`).
type Press = i8;

/// How to draw him this frame.
pub(crate) struct Figure<'a> {
    /// Himself, his sword, and the star where he got hit.
    pub cels: Vec<Cel<'a>>,
    /// Floor pieces drawn over him: `(col, row, half)`.
    pub floors: Vec<(usize, usize, bool)>,
}

/// What he does to a tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Touch {
    /// Puts his weight on it, or knocks his head against it.
    Press,
    /// The same, dead.
    DeadWeight,
    /// Makes it shake (a loose floor).
    Rattle,
    /// Passes over it, or over the drop above it (spikes).
    Provoke,
    /// Got impaled on it.
    Jam,
    /// Picks up what is on it.
    Take,
    /// Starts the slicers in this row.
    Slicers,
    /// Got cut in half by it.
    Slice,
    /// Leaps into it (a mirror).
    Smash,
    /// Walks on air, on level 12 (`Phantom bridge`).
    Bridge,
}

/// Who a character is (`CharID`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Who {
    Kid,
    Shadow,
    /// Also the vizier.
    Guard,
    Skeleton,
    Mouse,
    /// Only in the story scenes, like the vizier in this guise.
    Princess,
    Vizier,
}

/// What the two characters know about each other and the fight.
#[derive(Clone, Debug, Default)]
#[allow(clippy::struct_excessive_bools)] // independent facts
pub(crate) struct Duel {
    /// Seen across clear floor (2), across an obstacle (1), or not at all
    /// (`EnemyAlert`).
    pub alert: u8,
    /// Something made a noise (`alertguard`).
    pub heard: bool,
    /// What there is to hear this tick (`soundtable`).
    pub sounds: Vec<Sound>,
    /// The kid owns a sword (`gotsword`).
    pub has_sword: bool,
    /// The kid put his sword away in front of the enemy (`offguard`).
    pub off_guard: bool,
    /// The kid fell out of the fight (`droppedout`).
    pub dropped_out: bool,
    /// Ticks the opponent waits after a hit, before stepping up, and until
    /// he blocks well again (`refract`, `gdtimer`, `justblocked`).
    pub refract: u8,
    pub patience: u8,
    pub just_blocked: u8,
    /// The opponent's skill (`guardprog`).
    pub prog: usize,
    /// Row offset of loose floors to rattle this tick (`jarabove`).
    pub jar: Option<i32>,
    /// He leapt through the mirror: his reflection comes alive
    /// (`createshad`).
    pub mirrored: bool,
    /// The shadow and the kid are one again (`mergetimer` below 0).
    pub merged: bool,
    /// The kid walked into the shadow this tick (`:merge`).
    pub merging: bool,
    /// The opponent died this tick (`deadenemy`).
    pub beaten: bool,
    /// The kid is in a fight, or was when he died (`heroic`).
    pub heroic: bool,
    /// The shadow on level 12 has jumped down (`shadowaction`).
    pub dropped_in: bool,
    /// The song to play as soon as everybody stands still, and how many ticks
    /// that may take (`SongCue`, `SongCount`).
    pub cue: Option<(Song, u8)>,
    /// The random number (`RNDseed`).
    pub seed: u8,
}

impl Duel {
    /// He bumps into something, for all to hear (`BumpSound`).
    fn bang(&mut self) {
        self.heard = true;
        self.sounds.push(Sound::SmackWall);
    }

    /// The next random number (`GRAFIX.S RND`).
    pub fn random(&mut self) -> u8 {
        self.seed = self.seed.wrapping_mul(5).wrapping_add(23);
        self.seed
    }
}

/// What a character gets to see during his tick, and what he leaves behind.
pub(crate) struct Tick<'a> {
    pub st: Stage<'a>,
    pub duel: &'a mut Duel,
    /// The opponent.
    pub op: Option<&'a Actor>,
    pub touched: Vec<(Block, Touch)>,
}

impl Tick<'_> {
    /// What is played for the dead kid (`TOPCTRL.S DEATHSONG`).
    fn death_song(&self) -> Song {
        match self.op {
            Some(op) if op.who == Who::Shadow => Song::SHADOW,
            _ if self.duel.heroic => Song::HEROIC,
            _ => Song::ACCIDENT,
        }
    }

    /// Slicers wake when someone enters their row (`SUBS.S ADDSLICERS`).
    fn wake_slicers(&mut self, room: u8, row: i32) {
        if (0..ROOM_HEIGHT as i32).contains(&row) {
            let first = self.st.block(room, 0, row);
            self.touched.push((first, Touch::Slicers));
        }
    }
}

/// Which way someone leaves a room.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Exit {
    Left,
    Right,
    Up,
    Down,
}

/// The potion number of the sword, which he takes the same way.
const SWORD: u8 = 0xff;
/// Ticks a potion makes him weightless for (`wtlesstimer`).
const WEIGHTLESS_TICKS: u8 = 200;
/// Strength he starts with, and the most he can get (`initmaxstr`,
/// `maxmaxstr`).
pub(crate) const START_STRENGTH: i32 = 3;
pub(crate) const MAX_STRENGTH: i32 = 10;
/// Damage nobody survives.
const DEADLY: i32 = 100;
/// Ticks he lies dead before a key starts the level over (`deadenough`).
const DEAD_TICKS: u8 = 4;

/// `lightcolor`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Flash {
    White,
    Orange,
}

/// A character (`KidVars`, `ShadVars`).
#[derive(Clone, Debug)]
#[allow(clippy::struct_excessive_bools)] // independent facts
pub(crate) struct Actor {
    pub who: Who,
    pub x: i32,
    pub y: i32,
    pub facing_left: bool,
    /// Tile his foot mark is in. The row changes only when he passes a floor.
    pub col: i32,
    pub row: i32,
    /// Room id, 1-based; `0` once he left the level.
    pub room: u8,
    /// `CharAction`: 0 standing, 1 running, 2 hanging, 3 in mid-air,
    /// 4 falling, 5 bumped, 6 hanging straight, 7 turning.
    pub action: u8,
    /// Frame shown (`CharPosn`).
    pub frame: u8,
    /// His foot carried weight when the frame was last looked at (`Fcheck`):
    /// a bump starts a new frame, but still counts as the one before.
    footing: bool,
    x_vel: i32,
    y_vel: i32,
    /// Next instruction in [`anim::seq_code`].
    seq: usize,
    /// Ticks until he can climb after catching a ledge.
    stunned: u8,
    pub alive: bool,
    /// Sword in hand, ready to fight (`CharSword` is 2).
    pub armed: bool,
    /// Climbed the stairs to the next level.
    pub upstairs: bool,
    /// Leaves the game at the end of this tick (`VanishChar`).
    pub gone: bool,
    /// Hit by the sword this tick (`CharAction` 99).
    pub stabbed: bool,
    /// Wears red (`GuardColor`).
    pub red: bool,
    /// Ticks he is into his scripted part (`PlayCount`).
    pub script: u8,
    /// Ticks since he came to rest dead.
    dead_ticks: u8,
    pub strength: i32,
    pub max_strength: i32,
    /// Strength lost or won this tick (`ChgKidStr`).
    pub change: i32,
    /// What he drinks or picks up, until it takes effect (`lastpotion`).
    potion: u8,
    /// Ticks he stays weightless.
    weightless: u8,
    /// A potion turned the picture upside down (`invert`).
    pub upside_down: bool,
    /// Colour the screen lights up in and for how many ticks.
    pub flash: (Flash, u8),
    /// `0` once he has felt for the brink with his foot (`CharRepeat`).
    step_repeat: i32,
    // Input. Horizontal keys are relative to his facing while he acts.
    fwd: Press,
    back: Press,
    up: Press,
    down: Press,
    button: Press,
    /// `-1` forward, `1` back.
    stick_x: i8,
    /// `-1` up, `1` down.
    stick_y: i8,
    held: bool,
    // Collision memory: this row, the one above, the one below.
    near: [Overlaps; 3],
    /// `near[0]` as of the tick before (`CDlastframe`).
    last: Overlaps,
    near_row: i32,
}

impl Actor {
    /// Put the player at the start of level `number` (`SUBS.S STARTKID`).
    pub fn spawn(level: &Level, number: u8, strength: i32) -> Self {
        let start = level.prince_start();
        let (col, row) = start.col_row().unwrap_or((0, 0));
        let x = col_edge(col.into()) + ANGLE + 7;
        // An out-of-range start room would leave nothing to show.
        let rooms = u8::try_from(level.rooms.len()).unwrap_or(1);
        let room = start.screen.clamp(1, rooms);
        let left = (start.face_raw ^ 0xff) & 0x80 != 0;
        let mut kid = Self::blank(Who::Kid, x, row.into(), room, left, strength);
        // Level 1 starts with a drop from the ceiling, level 13 in full run,
        // the others by turning away from the door.
        kid.play(match number {
            1 => "stepfall",
            13 => "running",
            _ => "turn",
        });
        kid.show_next();
        // He plunges into level 7 from the one before.
        if number == 7 && kid.room == 17 {
            let stage = Stage {
                number,
                level,
                chtabs: &[],
            };
            kid.cut(&stage, Exit::Down);
        }
        kid
    }

    fn blank(who: Who, x: i32, row: i32, room: u8, facing_left: bool, strength: i32) -> Self {
        Self {
            who,
            x,
            y: floor_y(row),
            facing_left,
            col: col_at(x - ANGLE),
            row,
            room,
            action: 0,
            frame: 0,
            footing: false,
            x_vel: 0,
            y_vel: 0,
            seq: 0,
            stunned: 0,
            alive: true,
            armed: false,
            upstairs: false,
            gone: false,
            stabbed: false,
            red: false,
            script: 0,
            dead_ticks: 0,
            strength,
            max_strength: strength,
            change: 0,
            potion: 0,
            weightless: 0,
            upside_down: false,
            flash: (Flash::White, 0),
            step_repeat: 1,
            fwd: 0,
            back: 0,
            up: 0,
            down: 0,
            button: 0,
            stick_x: 0,
            stick_y: 0,
            held: false,
            near: [[None; ROOM_WIDTH]; 3],
            last: [None; ROOM_WIDTH],
            near_row: row,
        }
    }

    /// Advance the player one tick (`TOPCTRL.S DoKid`).
    pub fn step(&mut self, t: &mut Tick, input: InputState) {
        self.reread();
        self.mourn(t);
        if self.alive && self.room == 0 {
            // He fell out of the level (`kill0`).
            self.hurt(DEADLY);
            t.duel.sounds.push(Sound::Splat);
            (self.alive, self.frame) = (false, 185);
        }
        let dying = self.alive && self.strength <= 0;
        self.stunned = self.stunned.saturating_sub(1);
        if dying && self.upside_down {
            // The picture flips back first, which takes this tick.
            self.upside_down = false;
            self.read_input(input);
            return;
        }
        self.alive &= !dying;
        if t.st.number == 0 {
            self.act_demo(t, t.duel.beaten);
        } else {
            self.read_input(input);
            self.control(t);
        }
        if !self.alive {
            self.upside_down = false;
            // Dead on the ground, impaled or cut in half.
            if matches!(self.frame, 185 | 177 | 178) {
                if self.dead_ticks == 0 {
                    t.duel.cue = Some((t.death_song(), 255));
                }
                self.dead_ticks = (self.dead_ticks + 1).min(DEAD_TICKS);
            }
        }
        self.weightless = self.weightless.saturating_sub(1);
        if self.room == 0 {
            return; // fell out of the level
        }
        self.animate(t);
        self.fall();
        let e = self.edges(&t.st);
        self.stop_at_guard(t);
        self.check_walls(t, &e);
        self.check_gate(t, &e);
        self.check_floor(t);
        self.check_press(t);
        self.check_spikes(t, &e);
        self.check_impale(t);
        self.check_slicers(t);
        // Not on level 13, where what rattles falls.
        if let Some(rows) = t.duel.jar.take().filter(|_| t.st.number != 13) {
            let (st, room, row) = (t.st, self.room, self.row + rows);
            let shaken = |c| (st.block(room, c, row), Touch::Rattle);
            t.touched.extend((0..ROOM_WIDTH as i32).map(shaken));
        }
    }

    /// Advance an opponent one tick, seen from the room on screen
    /// (`TOPCTRL.S DoShad`).
    pub fn step_foe(&mut self, t: &mut Tick, on_screen: u8) {
        self.reread();
        self.mourn(t);
        self.shadow_control(t);
        if self.room != on_screen || self.gone {
            return;
        }
        self.animate(t);
        if !(SCREEN_LEFT - TILE_W..SCREEN_LEFT + SCREEN_W - 1 + TILE_W).contains(&self.x) {
            return;
        }
        self.fall();
        let e = self.edges(&t.st);
        self.back_into_wall(t, &e);
        self.check_floor(t);
        self.check_press(t);
        self.check_spikes(t, &e);
        self.check_impale(t);
        self.check_slicer_underfoot(t, &e);
    }

    /// `GRAVITY`, `ADDFALL`.
    fn fall(&mut self) {
        if self.action == 4 {
            let (pull, limit) = if self.weightless > 0 { (1, 4) } else { (3, 33) };
            self.y_vel = (self.y_vel + pull).min(limit);
            self.forward(self.x_vel);
        }
        self.y += self.y_vel;
        self.reread();
    }

    /// Settle what the tick did to his strength (`chgmeters`).
    pub fn settle_strength(&mut self) {
        self.strength = (self.strength + self.change).clamp(0, self.max_strength);
    }

    /// `true` once he has lain dead long enough to start over.
    pub fn is_done_for(&self) -> bool {
        self.dead_ticks >= DEAD_TICKS
    }

    /// Take `damage` (`DECSTR`); `false` if that kills him.
    fn hurt(&mut self, damage: i32) -> bool {
        self.change = -damage.min(self.strength);
        damage < self.strength
    }

    /// Hit by the piece of floor falling in column `col` of `room`, now at
    /// `y`, if it reaches him (`MOVER.S checkcrush`).
    /// Running, he gets away, but not from the ones that crumble on `level` 13.
    pub fn crush(&mut self, level: u8, room: u8, col: i32, y: i32) {
        let below = self.y - 30 < y && y < self.y;
        if (room, col) != (self.room, self.col)
            || !below
            || (level != 13 && matches!(self.frame, 5..=14))
            || !matches!(self.action, 0 | 1 | 7)
        {
            return;
        }
        self.y = floor_y(self.row);
        if !self.hurt(1) {
            self.play("hardland");
        } else if self.frame != 109 {
            self.play("crush");
        }
    }

    /// Which way he is leaving the room (`AUTO.S cutchar`).
    pub fn leaves(&self, st: &Stage) -> Option<Exit> {
        let e = self.edges(st);
        if !matches!(self.action, 3..=5) && self.y < 10 {
            return Some(Exit::Up);
        }
        // The original compares y as a byte, so falling just above the top edge
        // also counts as below the bottom and drops him a room; not copied.
        if self.y >= 215 {
            // He falls on into the next level.
            let plunge = st.number == 6 && self.room == 1;
            return (!plunge).then_some(Exit::Down);
        }
        // Not while climbing, standing up, striking, blocking or turning.
        if self.action == 7 || matches!(self.frame, 135..=149 | 110..=119 | 150..=162 | 166..=168) {
            return None;
        }
        let (left, right) = if self.facing_left {
            (e.left <= 54, e.left >= 198)
        } else {
            let panel = is_panel(st.block(self.room, 9, self.row).kind);
            (e.right <= 57, e.right >= 201 && !panel)
        };
        if left {
            Some(Exit::Left)
        } else {
            right.then_some(Exit::Right)
        }
    }

    /// Move him to the room next door (`CUT`).
    pub fn cut(&mut self, st: &Stage, way: Exit) {
        let link = st.links(self.room);
        match way {
            Exit::Left => (self.room, self.x) = (link.left, self.x + SCREEN_W),
            Exit::Right => (self.room, self.x) = (link.right, self.x - SCREEN_W),
            Exit::Up => {
                (self.room, self.row, self.y) = (link.up, self.row + 3, self.y + 3 * TILE_H);
            }
            Exit::Down => {
                (self.room, self.row, self.y) = (link.down, self.row - 3, self.y - 3 * TILE_H);
            }
        }
    }

    #[cfg(test)]
    pub fn stand_for_test(&mut self) {
        (self.action, self.x_vel, self.y_vel) = (0, 0, 0);
        self.play("stand");
        self.show_next();
        self.reread();
    }

    #[cfg(test)]
    pub fn step_repeat_for_test(&self) -> i32 {
        self.step_repeat
    }

    // --- Position helpers -------------------------------------------------

    fn dir(&self) -> i32 {
        if self.facing_left {
            -1
        } else {
            1
        }
    }

    /// Move `by` units the way he faces (`ADDCHARX`).
    fn forward(&mut self, by: i32) {
        self.x += self.dir() * by;
    }

    /// The frame he shows; opponents have some of their own (`GETFRAMEINFO`).
    fn frame_def(&self) -> FrameDef {
        let def = match self.who {
            Who::Kid | Who::Mouse => anim::frame_def(self.frame),
            // Quirk of `usealtsets`: the shadow falls like the kid.
            Who::Shadow if self.frame < 150 => anim::frame_def(self.frame),
            Who::Princess | Who::Vizier => anim::story_frame_def(self.frame),
            _ => anim::guard_frame_def(self.frame),
        };
        def.unwrap_or(FrameDef::EMPTY)
    }

    fn image<'a>(&self, st: &Stage<'a>) -> Option<&'a Image> {
        st.sprite(self.frame_def().sprite()?)
    }

    /// X of his foot mark (`GETBASEX`).
    pub fn base_x(&self) -> i32 {
        self.x + self.dir() * self.base_offset()
    }

    /// How far his feet are ahead of `x` in the frame he shows.
    pub fn base_offset(&self) -> i32 {
        let f = self.frame_def();
        i32::from(f.dx) - i32::from(f.check & anim::check::BASE_X)
    }

    /// Update the column he is in after moving (`REREADBLOCKS`).
    fn reread(&mut self) {
        self.footing = self.frame_def().check & anim::check::MARK != 0;
        self.col = col_at(self.base_x() - ANGLE);
    }

    /// Units from `x` to the end of its tile, the way he faces (`GETDIST1`).
    fn dist_from(&self, x: i32) -> i32 {
        let offset = (x - ANGLE - SCREEN_LEFT).rem_euclid(TILE_W);
        if self.facing_left {
            offset
        } else {
            TILE_W - 1 - offset
        }
    }

    /// Units from his foot to the end of the tile ahead (`GETDIST`).
    fn dist(&self) -> i32 {
        self.dist_from(self.base_x())
    }

    /// The tile `ahead` columns in front of him and `rows` down.
    fn at(&self, st: &Stage, ahead: i32, rows: i32) -> Block {
        st.block(self.room, self.col + self.dir() * ahead, self.row + rows)
    }

    fn edges(&self, st: &Stage) -> Edges {
        let f = self.frame_def();
        let (w, h) = self
            .image(st)
            .map_or((0, 0), |i| (i32::from(i.width_bytes), i32::from(i.height)));
        let (anchor_px, bottom) = self.place();
        let width = (7 * w + 1) / 2;
        let mut left = anchor_px.div_euclid(2) + SCREEN_LEFT;
        if !self.facing_left {
            left -= width;
        }
        let thin = if f.check & anim::check::THIN != 0 {
            3
        } else {
            0
        };
        Edges {
            height: h,
            anchor_px,
            bottom,
            top: (bottom - h + 1).max(0),
            left,
            right: left + width,
            hit_left: left + thin,
            hit_right: left + width - thin,
        }
    }

    // --- Animation --------------------------------------------------------

    /// Continue with the named sequence (`JUMPSEQ`).
    pub fn play(&mut self, name: &str) {
        let at = anim::seq_entry(name);
        self.seq = usize::from(at.unwrap_or_else(|| panic!("no sequence `{name}`")));
    }

    /// Run the sequence up to its next frame (`ANIMCHAR`).
    fn animate(&mut self, t: &mut Tick) {
        loop {
            match self.next_op() {
                SeqOp::Frame(_) => return,
                SeqOp::Row(_) => t.wake_slicers(self.room, self.row),
                SeqOp::Jar(rows) => t.duel.jar = Some(i32::from(rows)),
                SeqOp::Tap(sound) => {
                    t.duel.heard = true;
                    match sound {
                        1 => t.duel.sounds.push(Sound::Footstep),
                        2 => t.duel.sounds.push(Sound::SmackWall),
                        _ => {}
                    }
                }
                SeqOp::Effect => self.take_effect(t.duel),
                _ => {}
            }
        }
    }

    /// The same where nobody sees or hears it, at the start of a level.
    fn show_next(&mut self) {
        while !matches!(self.next_op(), SeqOp::Frame(_)) {}
    }

    /// Someone in a story scene, at `x` with his feet at `y`, doing `does`.
    pub fn on_stage(who: Who, x: i32, y: i32, facing_left: bool, does: &str) -> Self {
        let mut a = Self::blank(who, x, 2, 1, facing_left, START_STRENGTH);
        a.y = y;
        a.play(does);
        a.show_next();
        a
    }

    /// The next frame of a story scene.
    pub fn act_out(&mut self, sounds: &mut Vec<Sound>) {
        loop {
            match self.next_op() {
                SeqOp::Frame(_) => return,
                SeqOp::Tap(1) => sounds.push(Sound::Footstep),
                SeqOp::Tap(2) => sounds.push(Sound::SmackWall),
                _ => {}
            }
        }
    }

    /// Pixel his figure starts from, and its lowest line (`SETUPCHAR`).
    pub fn place(&self) -> (i32, i32) {
        let f = self.frame_def();
        // Frames start on an even pixel, or an odd one when the parity bit
        // matches his facing.
        let odd = (f.check & anim::check::ODD_X != 0) == self.facing_left;
        let x = self.x + self.dir() * i32::from(f.dx) - SCREEN_LEFT;
        (2 * x + i32::from(odd), self.y + i32::from(f.dy))
    }

    /// His figure in a story scene; `cast` is `chtable6` there.
    pub fn cel<'a>(
        &self,
        cast: &'a ImageTable,
        chtabs: &'a [Option<ImageTable>],
    ) -> Option<Cel<'a>> {
        let sprite = self.frame_def().sprite()?;
        let table = match sprite.chtab {
            6 => cast,
            n => chtabs.get(usize::from(n).checked_sub(1)?)?.as_ref()?,
        };
        let image = table.images.get(sprite.index)?;
        let (x, bottom) = self.place();
        Some(Cel {
            image,
            x: if self.facing_left {
                x
            } else {
                x - 7 * i32::from(image.width_bytes)
            },
            bottom,
            flip: !self.facing_left,
            crop_top: 0,
            columns: (0, i32::from(ROOM_WIDTH_BYTES)),
            xor: false,
        })
    }

    /// Carry out one instruction as far as it concerns only him.
    fn next_op(&mut self) -> SeqOp {
        let op = anim::seq_code()[self.seq];
        self.seq += 1;
        match op {
            SeqOp::Frame(frame) => self.frame = frame,
            SeqOp::Chx(by) => self.forward(i32::from(by)),
            SeqOp::Chy(by) => self.y += i32::from(by),
            SeqOp::Act(action) => self.action = action,
            SeqOp::SetFall(x, y) => {
                self.x_vel = i32::from(x);
                self.y_vel = i32::from(y);
            }
            SeqOp::AboutFace => self.facing_left = !self.facing_left,
            SeqOp::Row(by) => self.row += i32::from(by),
            SeqOp::Goto(at) => self.seq = usize::from(at),
            SeqOp::IfWeightless(at) if self.weightless > 0 => self.seq = usize::from(at),
            SeqOp::NextLevel => self.upstairs = true,
            _ => {}
        }
        op
    }

    /// What he drank or picked up starts to work (`MISC.S POTIONEFFECT`).
    fn take_effect(&mut self, duel: &mut Duel) {
        if self.who != Who::Kid {
            return; // the thief gains nothing
        }
        match self.potion {
            SWORD => {
                duel.has_sword = true;
                duel.cue = Some((Song::SWORD, 25));
                self.flash = (Flash::White, 3);
            }
            1 if self.strength < self.max_strength => {
                self.change = 1;
                self.flash = (Flash::Orange, 2);
                duel.cue = Some((Song::SHORT_POTION, 25));
            }
            2 => {
                self.boost();
                self.flash = (Flash::Orange, 5);
                duel.cue = Some((Song::POTION, 25));
            }
            3 => {
                self.weightless = WEIGHTLESS_TICKS;
                duel.cue = Some((Song::SHORT_POTION, 25));
            }
            4 => self.upside_down = !self.upside_down,
            5 => {
                self.change = -1;
                duel.sounds.push(Sound::Splat);
            }
            _ => {}
        }
    }

    /// One unit of strength more, and all of them back (`BOOSTMETER`).
    pub fn boost(&mut self) {
        self.max_strength = (self.max_strength + 1).min(MAX_STRENGTH);
        self.change = self.max_strength - self.strength;
    }

    // --- Control ----------------------------------------------------------

    /// Latch fresh key presses (`SPECIALK.S CLRJSTK`).
    fn read_input(&mut self, input: InputState) {
        let left = input.left && !input.right;
        let latch = |press: &mut Press, down: bool| {
            if !down && *press > 0 {
                *press = 0;
            } else if down && *press == 0 {
                *press = -1;
            }
        };
        // Between ticks `fwd` is the left key and `back` the right one, so
        // turning does not swap what is held (`control` does).
        latch(&mut self.fwd, left);
        latch(&mut self.back, input.right);
        latch(&mut self.up, input.up);
        latch(&mut self.down, input.down);
        latch(&mut self.button, input.shift);
        self.stick_x = i8::from(input.right) - i8::from(left);
        if !self.facing_left {
            self.stick_x = -self.stick_x;
        }
        self.stick_y = i8::from(input.down) - i8::from(input.up);
        self.held = input.shift;
    }

    /// Forget the arrow presses (`clrall`).
    fn clear_presses(&mut self) {
        (self.fwd, self.back, self.up, self.down) = (0, 0, 0, 0);
    }

    /// Act on the input (`UserCtrl`).
    fn control(&mut self, t: &mut Tick) {
        let swap = !self.facing_left;
        if swap {
            std::mem::swap(&mut self.fwd, &mut self.back);
        }
        self.act(t);
        if swap {
            std::mem::swap(&mut self.fwd, &mut self.back);
        }
    }

    /// `GENCTRL`: what the keys mean depends on the frame he is in.
    fn act(&mut self, t: &mut Tick) {
        let st = &{ t.st };
        if !self.alive {
            if matches!(self.frame, 15 | 158 | 166 | 171) {
                self.play("dropdead");
            }
            return;
        }
        if matches!(self.action, 4 | 5) {
            self.clear_presses();
            return;
        }
        if self.armed {
            self.fight(t);
            return;
        }
        if !matches!(self.who, Who::Kid | Who::Shadow) {
            self.stand_guard(t);
            return;
        }
        // Standing, the button must still be down.
        let reaches = self.frame == 109 || (self.held && matches!(self.frame, 15 | 50..=52));
        if reaches && self.button < 0 && self.pick_up(t) {
            return;
        }
        match self.frame {
            15 | 50..=52 => self.standing(t),
            // Starting to run, or jumping up: too late for anything but a jump.
            0..=3 if self.stick_y < 0 && self.stick_x < 0 => self.standing_jump(),
            67..=69 if self.stick_x < 0 || self.fwd < 0 => self.standing_jump(),
            48 if !self.held && self.stick_x < 0 && self.stick_y >= 0 => self.play("turnrun"),
            4..=14 => self.running(st),
            87..=99 => self.hanging(st),
            109 => self.crouching(),
            _ => {}
        }
    }

    fn standing(&mut self, t: &mut Tick) {
        let st = &{ t.st };
        if self.draws(t) {
            return;
        }
        if self.held {
            if self.back < 0 {
                self.turn(t);
            } else if self.up < 0 {
                self.up_pressed(st);
            } else if self.down < 0 {
                self.down_pressed(st);
            } else if self.stick_x < 0 && self.fwd < 0 {
                self.careful_step(st);
            }
        } else if self.fwd < 0 {
            self.start_run(st);
        } else if self.back < 0 {
            self.turn(t);
        } else if self.up < 0 {
            self.up_pressed(st);
        } else if self.down < 0 {
            self.down_pressed(st);
        } else if self.stick_x < 0 {
            self.start_run(st);
        }
    }

    /// Pick up the flask or sword ahead, crouching first (`TryPickup`);
    /// `false` if there is none.
    fn pick_up(&mut self, t: &mut Tick) -> bool {
        let st = &{ t.st };
        let takable = |b: Block| matches!(b.kind, TileKind::Flask | TileKind::Sword);
        if takable(self.at(st, 0, 0)) {
            // He stands on it: step back a tile, if there is one.
            if !has_floor(self.at(st, -1, 0).kind) {
                return false;
            }
            self.forward(-TILE_W);
            self.reread();
        }
        let item = self.at(st, 1, 0);
        if !takable(item) {
            return false;
        }
        if self.frame != 109 {
            let (dist, wall) = self.forward_dist(st);
            if wall || self.dist() > 0 {
                self.forward(dist);
            }
            if !self.facing_left {
                self.forward(-2); // within reach
            }
            self.crouch();
            return true;
        }
        self.button = 1;
        t.touched.push((item, Touch::Take));
        if item.kind == TileKind::Sword {
            self.potion = SWORD;
            self.play("pickupsword");
        } else {
            self.potion = item.state >> 5;
            self.play("drinkpotion");
        }
        true
    }

    fn crouch(&mut self) {
        self.play("stoop");
        self.clear_presses();
        self.down = 1;
    }

    fn turn(&mut self, t: &mut Tick) {
        self.clear_presses();
        self.back = 1;
        // With an enemy behind him he draws as he turns.
        let behind = t.duel.has_sword && t.duel.alert >= 2 && self.op_dist(t) < 0;
        if behind && self.dist() >= 2 {
            self.armed = true;
            t.duel.off_guard = false;
            self.play("turndraw");
        } else {
            self.play("turn");
        }
    }

    fn standing_jump(&mut self) {
        self.up = 1;
        self.fwd = 1;
        self.play("standjump");
    }

    fn up_pressed(&mut self, st: &Stage) {
        // Stairs behind an open door?
        let door = [0, -1, 1]
            .map(|ahead| self.at(st, ahead, 0))
            .into_iter()
            .find(|b| b.kind == TileKind::Exit);
        if let Some(door) = door.filter(|b| b.state / 4 >= 30) {
            self.x = col_edge(door.col) + 10;
            self.facing_left = true;
            self.play("climbstairs");
            return;
        }
        if self.stick_x < 0 {
            self.standing_jump();
        } else {
            self.jump_up(st);
        }
    }

    /// Down: step off a brink ahead, climb down one behind, or crouch.
    fn down_pressed(&mut self, st: &Stage) {
        self.down = 1;
        if !has_floor(self.at(st, 1, 0).kind) && self.dist() < 3 {
            self.forward(5);
            self.reread();
            return;
        }
        let (behind, under) = (self.at(st, -1, 0), self.at(st, 0, 0));
        if !has_floor(behind.kind)
            && self.dist() >= 8
            && self.can_grab(behind, under)
            && !(self.facing_left && is_low_gate(under))
        {
            self.forward(self.dist() - 9);
            self.play("climbdown");
            return;
        }
        self.crouch();
    }

    fn crouching(&mut self) {
        if self.stick_y != 1 {
            self.play("standup");
        } else if self.fwd < 0 {
            self.fwd = 1;
            self.play("crawl");
        }
    }

    fn running(&mut self, st: &Stage) {
        if self.stick_x == 0 {
            // He can only stop with the right foot down.
            if matches!(self.frame, 7 | 11) {
                self.clear_presses();
                self.fwd = 1;
                self.play("runstop");
            }
        } else if self.stick_x > 0 {
            self.clear_presses();
            self.back = 1;
            self.play("runturn");
        } else if self.stick_y < 0 {
            if self.up < 0 {
                self.running_jump(st);
            }
        } else if self.down < 0 {
            self.down = 1;
            self.play("rdiveroll");
        }
    }

    fn hanging(&mut self, st: &Stage) {
        let ledge = self.at(st, 0, -1);
        let above = ledge.kind;
        let under = self.at(st, 0, 0).kind;
        // A wall right below the ledge: he hangs flat against it.
        let sheer = under == TileKind::Block || (self.facing_left && is_panel(under));
        if self.stunned == 0 && self.stick_y < 0 {
            self.clear_presses();
            self.up = 1;
            self.button = 1;
            let barred = if self.facing_left {
                is_low_gate(ledge)
            } else {
                matches!(above, TileKind::Mirror | TileKind::Slicer)
            };
            self.play(if barred { "climbfail" } else { "climbup" });
        } else if self.held && self.action != 6 && sheer {
            self.play("hangstraight");
        } else if !self.held || !has_floor(above) {
            self.clear_presses();
            self.down = 1;
            if !has_floor(self.at(st, -1, 0).kind) && !has_floor(under) {
                self.play("hangfall");
            } else {
                if sheer {
                    self.forward(-7);
                }
                self.play("hangdrop");
            }
        }
    }

    fn start_run(&mut self, st: &Stage) {
        let (dist, wall) = self.forward_dist(st);
        let (here, ahead) = (self.at(st, 0, 0), self.at(st, 1, 0));
        let inside = self.wall_dist(&self.edges(st), self.col, here).is_some();
        let slicer = if inside { here } else { ahead }.kind == TileKind::Slicer;
        if wall && dist < 8 && !slicer {
            if self.fwd < 0 {
                self.careful_step(st);
            }
        } else {
            self.play("startrun");
        }
    }

    /// Step exactly up to a wall or brink; at a brink the first try only
    /// feels for it, the second steps off (`DoStepfwd`).
    fn careful_step(&mut self, st: &Stage) {
        self.fwd = 1;
        self.button = 1;
        let (mut dist, wall) = self.forward_dist(st);
        if dist == 0 {
            if !wall && self.step_repeat != 0 {
                self.step_repeat = 0;
                self.play("testfoot");
                return;
            }
            dist = 11;
        }
        self.step_repeat = dist;
        self.play(&format!("step{dist}"));
    }

    /// Jump straight up, catching a ledge if there is one (`DoJumpup`).
    fn jump_up(&mut self, st: &Stage) {
        self.clear_presses();
        self.up = 1;
        let above = self.at(st, 0, -1);
        if self.can_grab(above, self.at(st, 1, -1)) {
            self.jump_hang(st);
        } else if self.can_grab(self.at(st, -1, -1), above) && self.dist() >= 6 {
            // The ledge is right overhead: move back a tile first.
            if has_floor(self.at(st, -1, 0).kind) {
                self.forward(self.dist() - TILE_W);
                self.reread();
                self.jump_hang(st);
            } else {
                self.forward(self.dist() - 10);
                self.play("jumpbackhang");
            }
        } else {
            self.jump_high(st);
        }
    }

    fn jump_hang(&mut self, st: &Stage) {
        let ledge = self.dist();
        let (dist, wall) = self.forward_dist(st);
        if ledge >= 4 || (dist < 4 && wall) {
            self.forward(ledge - 4);
            self.play("jumphangLong");
        } else {
            self.forward(ledge);
            self.play("jumphangMed");
        }
    }

    fn jump_high(&mut self, st: &Stage) {
        let (dist, wall) = self.forward_dist(st);
        if wall && dist < 4 {
            self.forward(dist - 3);
        }
        let hand = col_at(self.base_x() - 6);
        let ceiling = st.block(self.room, hand, self.row - 1).kind;
        self.play(if ceiling == TileKind::Block || has_floor(ceiling) {
            "jumpup"
        } else {
            "highjump"
        });
    }

    /// Take off from the brink ahead, shifted a little if he is slightly
    /// early or late; too early waits for the next frame (`DoRunjump`).
    fn running_jump(&mut self, st: &Stage) {
        if self.frame < 7 {
            return;
        }
        let ahead = self.x + self.dir() * 4;
        let col = col_at(ahead - ANGLE);
        let brink = (0..2).find(|&n| {
            let kind = st
                .block(self.room, col + self.dir() * (n + 1), self.row)
                .kind;
            kind == TileKind::Spikes || !has_floor(kind)
        });
        if let Some(n) = brink {
            let mut off = self.dist_from(ahead) + TILE_W * n - TILE_W;
            if off >= 2 {
                return;
            }
            if off < -8 {
                off = -3; // too late to make it
            }
            self.forward(off + 4);
        }
        self.clear_presses();
        self.up = 1;
        self.play("runjump");
    }

    /// `true` if he can catch `ledge` with `clear` open below his hands
    /// (`CHECKLEDGE`).
    fn can_grab(&self, clear: Block, ledge: Block) -> bool {
        let open = clear.kind != TileKind::Block
            && (self.facing_left || clear.kind != TileKind::PanelWithoutFloor)
            && !has_floor(clear.kind);
        let breaking = ledge.kind == TileKind::LooseFloor && ledge.state & 0x0b != 0;
        let walled = ledge.kind == TileKind::PanelWithFloor && self.facing_left;
        open && !breaking && !walled && has_floor(ledge.kind)
    }

    /// Units to the wall `b` in column `col`, if it is ahead of him (`DBarr`).
    fn wall_dist(&self, e: &Edges, col: i32, b: Block) -> Option<i32> {
        if e.passes(b) {
            return None;
        }
        let (from, to) = wall(b.kind)?;
        let edge = col_edge(col) + ANGLE;
        let dist = if self.facing_left {
            e.hit_left - (edge + to)
        } else {
            edge + from - e.hit_right
        };
        (dist >= 0).then_some(dist)
    }

    /// How far he can step, and whether a wall is what stops him
    /// (`GETFWDDIST`).
    fn forward_dist(&mut self, st: &Stage) -> (i32, bool) {
        const FULL: (i32, bool) = (11, false);
        self.reread();
        let e = self.edges(st);
        let ahead = self.at(st, 1, 0);
        let front = ahead.kind;
        let mut wall = self.wall_dist(&e, self.col, self.at(st, 0, 0));
        if wall.is_none() {
            if front == TileKind::PanelWithoutFloor && !self.facing_left {
                return (self.dist(), false);
            }
            wall = self.wall_dist(&e, self.col + self.dir(), ahead);
        }
        match (wall, front) {
            (Some(d), _) if d < TILE_W => (d, true),
            (Some(_), _) => FULL,
            (None, TileKind::PressPlate | TileKind::Sword | TileKind::Flask)
                if self.dist() == 0 =>
            {
                FULL
            }
            (
                None,
                TileKind::LooseFloor | TileKind::PressPlate | TileKind::Sword | TileKind::Flask,
            ) => (self.dist(), false),
            _ if !has_floor(front) => (self.dist(), false),
            _ => FULL,
        }
    }

    // --- Walls ------------------------------------------------------------

    /// Notice walls he ran into since the last tick and react (`CHECKBARR`,
    /// `COLLISIONS`).
    fn check_walls(&mut self, t: &mut Tick, e: &Edges) {
        let st = &{ t.st };
        if self.action == 7 {
            return;
        }
        // Compare with what was seen last tick on the row he is on now.
        let last = match (self.row - self.near_row).rem_euclid(3) {
            0 => self.near[0],
            2 => self.near[1],
            _ => self.near[2],
        };
        self.last = last;
        self.near_row = self.row;
        let from = col_at(e.hit_left - ANGLE) - 1;
        let to = (col_at(e.hit_right - ANGLE) + 2).min(11);
        for (seen, rows) in self.near.iter_mut().zip([0, -1, 1]) {
            *seen = [None; ROOM_WIDTH];
            for col in from..to {
                let b = st.block(self.room, col, self.row + rows);
                let edge = col_edge(col) + ANGLE;
                let wall = wall(b.kind);
                seen[b.col as usize] = Some(Overlap {
                    room: b.room,
                    left_edge: wall.is_some_and(|(from, _)| edge + from < e.hit_right),
                    right_edge: wall.is_some_and(|(_, to)| edge + to > e.hit_left),
                });
            }
        }

        if matches!(self.action, 2 | 6) || matches!(self.frame, 135..=148) {
            return; // hands or feet are on the ledge: he may overlap it
        }
        let hit = |edge: fn(&Overlap) -> bool| {
            self.near[0].iter().zip(&last).position(|(now, before)| {
                matches!((now, before), (Some(n), Some(b))
                    if n.room == b.room && edge(n) && !edge(b))
            })
        };
        let (left, right) = (hit(|o| o.left_edge), hit(|o| o.right_edge));
        // A left edge hit takes precedence, even when he faces away from it.
        let Some(col) = left.or(right) else { return };
        if left.is_some() == self.facing_left && !self.armed {
            return;
        }
        let room = self.near[0][col].map_or(self.room, |o| o.room);
        let wall = st.block(room, col as i32, self.row.rem_euclid(3));
        let leaps = matches!(self.frame, 39..=43) && self.facing_left;
        if wall.kind == TileKind::Mirror && self.who == Who::Kid && leaps {
            t.touched.push((wall, Touch::Smash));
            t.duel.mirrored = true;
        } else if !e.clears(wall) {
            self.bump(t, e, wall, left.is_none());
        }
    }

    /// A gate closing on him while he stands under it pushes him aside
    /// (`CHECKGATE`).
    fn check_gate(&mut self, t: &mut Tick, e: &Edges) {
        let st = &{ t.st };
        if self.action != 7 && !matches!(self.frame, 15 | 108..=110) {
            return;
        }
        let under = self.at(st, 0, 0);
        let mut gate = under;
        if gate.kind != TileKind::Gate {
            gate = st.block(under.room, under.col - 1, under.row);
        }
        let astride = |seen: &Overlaps| {
            usize::try_from(gate.col)
                .ok()
                .and_then(|c| seen[c])
                .is_some_and(|o| o.left_edge && o.right_edge)
        };
        if gate.kind == TileKind::Gate
            && astride(&self.near[0])
            && astride(&self.last)
            && !e.passes(gate)
        {
            t.duel.bang();
            self.x += if under.col > gate.col { 5 } else { -5 };
        }
    }

    /// Push him out of `wall`, which is to his left if `leftward`, and make
    /// him stumble or fall (`collide`).
    fn bump(&mut self, t: &mut Tick, e: &Edges, wall: Block, leftward: bool) {
        let st = &{ t.st };
        if !self.alive || self.frame == 177 {
            return;
        }
        let (here, below) = (st.links(self.room), st.links(self.room).down);
        let screen = if wall.room == self.room {
            0
        } else if wall.room == here.left || wall.room == st.links(below).left {
            -SCREEN_W
        } else if wall.room == here.right || wall.room == st.links(below).right {
            SCREEN_W
        } else {
            0
        };
        let edge = col_edge(wall.col) + ANGLE + screen;
        let span = self::wall(wall.kind).unwrap_or_default();
        self.x += if leftward {
            edge + span.1 - e.hit_left
        } else {
            edge + span.0 - e.hit_right
        };

        // The floor he lands on: beside a block, or beside a panel's far side.
        let mut spot = wall;
        if leftward {
            // Gates and slicers have a floor of their own on both sides.
            spot.col += i32::from(wall.kind == TileKind::Block || is_panel(wall.kind));
        } else if wall.kind == TileKind::Block {
            spot.col -= 1;
        }
        if wall.room == 0 && !(0..ROOM_WIDTH as i32).contains(&spot.col) {
            spot.room = self.room; // back in from the void
            spot.col = spot.col.rem_euclid(ROOM_WIDTH as i32);
        }
        let floor = has_floor(st.block(spot.room, spot.col, spot.row).kind);
        let near = (0..15).contains(&(floor_y(self.row) - self.y));
        if !floor || !(near || self.armed) {
            t.duel.bang();
            self.forward(-4);
            if self.action == 4 {
                self.x_vel = 0;
            } else {
                self.play("bumpfall");
                self.animate(t);
            }
            return;
        }
        self.y = floor_y(self.row);
        if self.y_vel >= 22 {
            self.forward(-5);
            return; // the landing takes care of the rest
        }
        self.y_vel = 0;
        if self.armed {
            // Forward into it, or backing into it.
            if leftward == self.facing_left {
                t.duel.bang();
                self.play("bumpengfwd");
                self.animate(t);
            } else {
                self.play("bumpengback");
                self.animate(t);
                self.forward(1);
            }
            return;
        }
        t.duel.bang();
        self.play(match self.frame {
            24 | 25 | 40..=42 | 102..=106 => "hardbump",
            _ => "bump",
        });
        self.animate(t);
    }

    // --- Floors -----------------------------------------------------------

    /// `CHECKFLOOR`.
    fn check_floor(&mut self, t: &mut Tick) {
        match self.action {
            2 | 6 => {}
            3 => {
                if matches!(self.frame, 102..=105) {
                    self.catch_ledge(t);
                }
            }
            4 => self.falling(t),
            5 if !matches!(self.frame, 109 | 185) => {}
            _ => self.on_ground(t),
        }
    }

    fn on_ground(&mut self, t: &mut Tick) {
        let st = &{ t.st };
        if !self.footing {
            return;
        }
        let mut under = self.at(st, 0, 0);
        if under.kind == TileKind::Block {
            under = self.leave_block(st);
        }
        if has_floor(under.kind) {
            return;
        }
        let bridge = st.number == 12
            && t.duel.merged
            && self.row == 0
            && (self.room == 2 || (self.room == 13 && under.col >= 6));
        if bridge {
            t.touched.push((under, Touch::Bridge));
        } else {
            self.start_fall(t);
        }
    }

    fn falling(&mut self, t: &mut Tick) {
        let st = &{ t.st };
        if self.y < floor_y(self.row) {
            self.catch_ledge(t);
            return;
        }
        let mut under = self.at(st, 0, 0);
        if under.kind == TileKind::Block {
            under = self.leave_block(st);
        }
        if has_floor(under.kind) {
            self.land(t, under);
        } else {
            self.row += 1;
        }
    }

    /// The floor stops his fall (`hitflr`).
    fn land(&mut self, t: &mut Tick, under: Block) {
        let st = &{ t.st };
        self.y = floor_y(self.row);
        let mut spikes = under;
        if under.kind != TileKind::Spikes {
            if !has_floor(self.at(st, 1, 0).kind) && self.dist() < 4 {
                self.forward(-3);
            }
            t.wake_slicers(self.room, self.row);
            if self.alive {
                spikes = self.at(st, if self.dist() >= 12 { -1 } else { 0 }, 0);
                if spikes.kind != TileKind::Spikes {
                    spikes = self.at(st, 0, 0);
                }
            }
        }
        // Onto spikes his body counts even when he is dead already.
        let dead = !self.alive && under.kind != TileKind::Spikes;
        if !dead && spikes_out(spikes) != Spikes::Safe {
            self.impale(t, spikes);
            return;
        }
        // Guards don't survive two storeys; the shadow doesn't notice.
        let (hurts, kills) = match self.who {
            Who::Kid => (22, 33),
            Who::Shadow => (33, 33),
            _ => (22, 22),
        };
        let soft = !dead && self.y_vel < hurts;
        let armed = self.armed || !matches!(self.who, Who::Kid | Who::Shadow);
        let lives = soft
            || self.hurt(if dead || self.y_vel >= kills {
                DEADLY
            } else {
                1
            });
        if !soft {
            t.duel.sounds.push(Sound::Splat);
        }
        self.play(if !lives {
            "hardland"
        } else if !soft {
            "medland"
        } else if armed {
            "landengarde"
        } else {
            "softland"
        });
        self.armed |= soft && armed;
        self.animate(t);
        self.y_vel = 0;
    }

    /// Spikes go off when he comes near, also those below a drop he is over
    /// (`CHECKSPIKES`).
    fn check_spikes(&self, t: &mut Tick, e: &Edges) {
        let st = &{ t.st };
        let right = col_at(e.right - ANGLE);
        if right < 0 {
            return;
        }
        for col in col_at(e.left - ANGLE)..=right {
            let mut b = st.block(self.room, col, self.row);
            while !has_floor(b.kind) && b.room == self.room && b.room != 0 {
                b = st.block(b.room, b.col, b.row + 1);
            }
            if b.kind == TileKind::Spikes {
                t.touched.push((b, Touch::Provoke));
            }
        }
    }

    /// Running or jumping onto spikes (`CHECKIMPALE`); walking is safe.
    fn check_impale(&mut self, t: &mut Tick) {
        let st = &{ t.st };
        let under = st.block(self.room, self.col, self.row);
        let out = spikes_out(under);
        let hit = match self.frame {
            7..=14 => out == Spikes::Springing,
            26 | 43 => out != Spikes::Safe,
            _ => false,
        };
        if hit {
            self.impale(t, under);
        }
    }

    /// `DOIMPALE`.
    fn impale(&mut self, t: &mut Tick, spikes: Block) {
        t.touched.push((spikes, Touch::Jam));
        self.y = floor_y(self.row);
        self.x = col_edge(spikes.col) + 10;
        self.forward(8);
        self.y_vel = 0;
        self.hurt(DEADLY);
        t.duel.sounds.push(Sound::Impaled);
        self.play("impale");
        self.animate(t);
    }

    /// Caught between a slicer's jaws (`CHECKSLICE`).
    fn check_slicers(&mut self, t: &mut Tick) {
        for (col, seen) in self.near[0].into_iter().enumerate().rev() {
            let Some(o) = seen.filter(|o| o.left_edge && o.right_edge) else {
                continue;
            };
            let b = t.st.block(o.room, col as i32, self.row);
            if b.kind == TileKind::Slicer && b.state & 0x7f == SLICER_SHUT {
                self.halve(t, b);
                return;
            }
        }
    }

    /// The same for opponents, who only look around their feet
    /// (`CHECKSLICE2`).
    fn check_slicer_underfoot(&mut self, t: &mut Tick, e: &Edges) {
        for col in [self.col, self.col + 1] {
            let b = t.st.block(self.room, col, self.row);
            let edge = col_edge(b.col) + ANGLE;
            if b.kind == TileKind::Slicer
                && b.state & 0x7f == SLICER_SHUT
                && edge < e.hit_right
                && edge + 2 > e.hit_left
            {
                self.halve(t, b);
                return;
            }
        }
    }

    fn halve(&mut self, t: &mut Tick, slicer: Block) {
        t.touched.push((slicer, Touch::Slice));
        if self.frame == 178 {
            return;
        }
        self.x = col_edge(slicer.col) + 7;
        self.forward(8);
        self.y = floor_y(self.row);
        self.hurt(DEADLY);
        t.duel.sounds.push(Sound::Splat);
        self.play("halve");
        self.animate(t);
    }

    /// Grab a ledge while falling past it with the button held (`fallon`).
    fn catch_ledge(&mut self, t: &mut Tick) {
        let st = &{ t.st };
        // Too low in the room, the original's byte overflows and he misses it.
        let reach = self.y + 25;
        if !self.held
            || !self.alive
            || self.y_vel >= 32
            || !(floor_y(self.row)..256).contains(&reach)
        {
            return;
        }
        let x = self.x;
        self.forward(-8);
        self.reread();
        if !self.can_grab(self.at(st, 0, -1), self.at(st, 1, -1)) {
            self.x = x;
            self.reread();
            return;
        }
        self.forward(self.dist());
        self.y = floor_y(self.row);
        self.y_vel = 0;
        self.play("fallhang");
        self.animate(t);
        self.stunned = 12;
    }

    /// The floor ended under him (`startfall`).
    fn start_fall(&mut self, t: &mut Tick) {
        let st = &{ t.st };
        let fighter = !matches!(self.who, Who::Kid | Who::Shadow);
        self.armed = false;
        self.row += 1;
        t.wake_slicers(self.room, self.row);
        let from = self.frame;
        let fall = match from {
            13 => "stepfall2",
            26 => "jumpfall",
            44 => "rjumpfall",
            81..=85 => {
                self.forward(5);
                self.reread();
                "stepfall2"
            }
            150..=179 if fighter && self.x_vel < 0 => "efightfall",
            150..=179 => {
                t.duel.dropped_out = !fighter;
                if fighter {
                    "efightfallfwd"
                } else {
                    "fightfall"
                }
            }
            _ => "stepfall",
        };
        self.play(fall);
        self.animate(t);
        self.reread();
        // `CMPWALL`: a panel only blocks someone facing left.
        let is_wall = |k: TileKind| k == TileKind::Block || (self.facing_left && is_panel(k));
        if is_wall(self.at(st, 0, 0).kind) {
            self.leave_block(st);
        } else if is_wall(self.at(st, 1, 0).kind) {
            if from == 44 && self.dist() < 6 {
                self.play("patchfall");
                self.animate(t);
            } else {
                self.forward(-1);
            }
            self.reread();
        }
    }

    /// Move him to the nearer side of the solid block he is in; returns the
    /// tile he ends up in (`InsideBlock`).
    fn leave_block(&mut self, st: &Stage) -> Block {
        let dist = self.dist();
        let by = if dist < 8 && self.at(st, 1, 0).kind != TileKind::Block {
            dist + 4
        } else if self.at(st, -1, 0).kind == TileKind::Block {
            7 - (dist + TILE_W)
        } else {
            7 - dist
        };
        self.forward(by);
        self.reread();
        self.at(st, 0, 0)
    }

    /// Weight on a plate or loose floor (`CHECKPRESS`).
    fn check_press(&self, t: &mut Tick) {
        let st = &{ t.st };
        let on_ground = matches!(self.action, 0 | 1 | 5 | 7);
        let b = match self.frame {
            // Hanging from it, or climbing onto it.
            87..=99 | 135..=140 => self.at(st, 0, -1),
            79 if on_ground => {
                // His head sets off loose floors only, not plates.
                let above = self.at(st, 0, -1);
                if above.kind != TileKind::LooseFloor {
                    return;
                }
                above
            }
            _ if on_ground && self.footing => self.at(st, 0, 0),
            _ => return,
        };
        let plate = b.kind != TileKind::LooseFloor;
        t.duel.heard |= !plate && self.frame != 79;
        let how = if plate && !self.alive {
            Touch::DeadWeight
        } else {
            Touch::Press
        };
        t.touched.push((b, how));
    }

    // --- Drawing ----------------------------------------------------------

    /// How to draw him now, or `None` without a sprite.
    pub fn figure<'a>(&self, st: &Stage<'a>) -> Option<Figure<'a>> {
        let image = self.image(st)?;
        let e = self.edges(st);
        let (crop_top, crop_right) = self.crop(st, &e);
        let place = |image: &Image, anchor: i32| {
            anchor
                - if self.facing_left {
                    0
                } else {
                    7 * i32::from(image.width_bytes)
                }
        };
        // `SETUPSWORD`: also while he puts it away; guards never do.
        let shown = self.armed
            || (229..=237).contains(&self.frame)
            || (self.who == Who::Guard && self.alive);
        let sword = shown
            .then(|| anim::sword(self.frame_def()))
            .flatten()
            .and_then(|(sprite, dx, dy)| {
                let image = st.sprite(sprite)?;
                let anchor = e.anchor_px + self.dir() * i32::from(dx);
                Some((image, place(image, anchor), e.bottom + i32::from(dy)))
            });
        let mut parts = vec![(image, place(image, e.anchor_px), e.bottom)];
        parts.extend(sword);
        if self.change < 0 {
            parts.extend(
                self.star(st, &e)
                    .map(|(image, anchor, bottom)| (image, place(image, anchor), bottom)),
            );
        }
        // Red guards are the blue ones, shifted by a pixel.
        parts[0].1 += i32::from(self.red);
        // `addshadobj`: his body only.
        let ghost = self.who == Who::Shadow;
        let cel = |(i, (image, x, bottom))| Cel {
            image,
            x,
            bottom,
            flip: !self.facing_left,
            crop_top,
            columns: (0, crop_right),
            xor: ghost && i == 0,
        };
        Some(Figure {
            cels: parts.into_iter().enumerate().map(cel).collect(),
            floors: self.floors_over(&e),
        })
    }

    /// The star where he got hit: image, front edge and bottom (`GAMEBG.S
    /// SETUPCOMIX`).
    fn star<'a>(&self, st: &Stage<'a>, e: &Edges) -> Option<(&'a Image, i32, i32)> {
        let image = st.sprite(SpriteRef {
            chtab: 1,
            index: 0x40,
        })?;
        let (dx, dy) = match self.frame {
            178 => return None,
            177 => (-5, 0),
            185 | 106..=110 => (5, 4),
            _ if self.who == Who::Kid => (5, -15),
            _ => (5, -11),
        };
        let mut x = e.anchor_px + self.dir() * dx;
        // Red on the kid, blue on the others.
        let odd = i32::from(self.who != Who::Kid) ^ i32::from(self.facing_left);
        x += i32::from((x ^ odd) & 1 == 0);
        Some((image, x, e.bottom + dy))
    }

    /// Edges of the drawn figure, px, for the debug overlay.
    pub fn span_px(&self, st: &Stage) -> (i32, i32) {
        let e = self.edges(st);
        (2 * (e.left - SCREEN_LEFT), 2 * (e.right - SCREEN_LEFT))
    }

    /// First visible scan-line and first hidden byte column (`CROPCHAR`).
    fn crop(&self, st: &Stage, e: &Edges) -> (i32, i32) {
        let kind = |col, row| st.block(self.room, col, row).kind;
        let solid = |k: TileKind| k == TileKind::Block || has_floor(k);

        // Under a ceiling: hide what sticks into it.
        let head = row_at(e.top);
        let touching = self.action == 0 && matches!(self.frame, 79 | 81);
        let covered =
            solid(kind(col_at(e.left), head)) && (touching || solid(kind(col_at(e.right), head)));
        let top = row_top(self.row);
        let near = self.row == 0 || (top < e.bottom && top - 15 < e.top);
        let mut crop_top = if covered && near { top } else { 0 };
        // Up the stairs he goes behind the door.
        if matches!(self.frame, 224..=228) {
            let door =
                |c| Some(st.block(self.room, c, self.row)).filter(|b| b.kind == TileKind::Exit);
            if let Some(b) = [self.col, self.col - 1, self.col + 1]
                .into_iter()
                .find_map(door)
            {
                crop_top = 62 + 63 * self.row - 12 - i32::from(b.state / 4);
            }
        }

        // Behind a wall to his right.
        let on_screen = |col: i32| (0..ROOM_WIDTH as i32).contains(&col);
        let col = col_at(e.hit_left);
        if on_screen(col) && is_panel(kind(col, self.row)) {
            let above = kind(col, head);
            let hanging = !self.facing_left && self.action == 2;
            if hanging || above == TileKind::Block || is_panel(above) {
                return (crop_top, col * 4 + 4);
            }
        }
        let col = col_at(e.hit_right);
        let block = on_screen(col)
            && (0..ROOM_HEIGHT as i32).contains(&head)
            && kind(col, self.row) == TileKind::Block
            && kind(col, head) == TileKind::Block;
        (crop_top, if block { col * 4 } else { 40 })
    }

    /// Floor pieces between him and the viewer: when he hangs, climbs or
    /// falls, the floors up and to the right of him (`QUICKFLOOR`,
    /// `INDEXCHAR` and the drawing order in `FRAMEADV.S`).
    fn floors_over(&self, e: &Edges) -> Vec<(usize, usize, bool)> {
        let climbing = matches!(self.frame, 135..=148);
        let airborne = matches!(self.action, 2 | 3 | 4 | 6)
            || (self.action == 1 && matches!(self.frame, 78 | 79));
        if !climbing && !airborne {
            return Vec::new();
        }
        let (left, right) = (col_at(e.left), col_at(e.right));
        let (top, bottom) = (row_at(e.top), row_at(e.bottom));
        let (mut col, row) = if self.action == 1 {
            (left, bottom)
        } else {
            (self.col, self.row)
        };
        if climbing {
            col -= 1;
        }
        let on_screen = (0..ROOM_WIDTH as i32).contains(&col) && row < ROOM_HEIGHT as i32;
        let mut floors = Vec::new();
        for r in [bottom, top] {
            for c in left..=right {
                // Tiles are drawn bottom row first, left to right.
                let after = !on_screen || r < row.max(0) || (r == row.max(0) && c > col);
                let (Ok(uc), Ok(ur)) = (usize::try_from(c), usize::try_from(r)) else {
                    continue;
                };
                if after
                    && uc < ROOM_WIDTH
                    && ur < ROOM_HEIGHT
                    && !floors.contains(&(uc, ur, climbing))
                {
                    floors.push((uc, ur, climbing));
                }
            }
        }
        floors
    }
}
