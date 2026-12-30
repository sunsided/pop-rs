//! World model and frame loop (Path B, issues #92 / #94 / #120).
//!
//! [`World`] holds a loaded level + its biome sprites, a [`Mode`] machine and
//! the characters: the kid and at most one opponent, both an
//! `actor::Actor`. Each tick runs in the order of the original's
//! `TOPCTRL.S NextFrame`: things that move, the kid, his opponent, their
//! swords, and his way into the next room. `render` composites the room scene
//! ([`pop_assets::scene`]) with them in it.
//!
//! The engine does no file I/O: when a new level is due it asks for it
//! ([`World::wanted_level`]) and the host answers with [`World::enter`].
//!
//! The music and the title, prologue and epilogue pictures come from the game's
//! disk ([`World::with_disk`]); without it the game does without them.

// Rooms, tiles and strengths are small and range-checked before casting.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use pop_assets::bgdata::{
    Biome, CELL_WIDTH_BYTES, ROOM_HEIGHT_PX, ROOM_WIDTH_BYTES, SLICER_RET, SPIKE_EXT, SPIKE_RET,
};
use pop_assets::disk::{Pictures, SongData};
use pop_assets::draz::image_table::ImageTable;
use pop_assets::hires::{self, Frame, RenderMode};
use pop_assets::level::{Level, Tile, TileKind, ROOM_WIDTH};
use pop_assets::scene::{self, Action, Anim, BiomeTables, Message, GATE_TOP};
use pop_assets::sprite;

use crate::actor::{
    Actor, Block, Duel, Exit, Flash, Post, Stage, Tick, Touch, Who, MAX_STRENGTH, SLICER_SHUT,
    START_STRENGTH,
};
use crate::backend::InputState;
use crate::music::{Song, Songbook};
use crate::sound::{Sound, CLOCK};
use crate::story::{Scene, Slides, Step, Story, StoryArt};
use crate::TICK;

/// A loose floor's state byte when it falls out (`Ffalling`). Counts up from
/// 1 once stepped on.
const LOOSE_FALLS: u8 = 10;
/// The same while it only rattles, counting from `0x80` (`wiggletime`).
const LOOSE_SETTLES: u8 = 0x84;

/// Ticks a pressure plate stays down after he leaves it (`pptimer`).
const PLATE_TICKS: u8 = 5;
/// A gate's state byte when it has just opened: it counts down to
/// [`GATE_TOP`] before the gate starts to sink (`gatetimer`).
const GATE_OPENED: u8 = GATE_TOP + 50;
/// The same for a gate that never closes again.
const GATE_JAMMED: u8 = 0xff;
/// State change per tick of a gate slamming shut, by [`Moving::dir`]
/// (`gatevel`).
const GATE_SPEED: [u8; 9] = [0, 0, 0, 20, 40, 60, 80, 100, 120];
/// An exit door's state byte when open (`emaxval`).
const EXIT_TOP: u8 = 43 * 4;

/// Spikes' state byte when they are all the way out: bit 7, and a count of the
/// ticks left (`spiketimer`).
const SPIKES_OUT: u8 = 0x8f;
/// The same with a body on them.
const SPIKES_JAMMED: u8 = 0xff;

/// Scan-lines per tick from which on a slab gets no faster (`FFtermvel`).
const SLAB_FULL_SPEED: i32 = 29;

/// A piece of loose floor on its way down (`MOB`).
#[derive(Clone, Copy)]
struct Slab {
    room: u8,
    col: i32,
    /// Row whose floor it passes next.
    row: i32,
    /// Bottom scan-line.
    y: i32,
    speed: i32,
}

/// Scan-line at which a slab touches the floor of `row` (`BlockAy`).
fn slab_rest(row: i32) -> i32 {
    62 + 63 * row
}

/// Ticks from one slice to the next (`slicetimer`), and how far slicers in a
/// row run out of step (`slicersync`).
const SLICE_TICKS: u8 = 15;
const SLICE_STEP: u8 = 3;

/// Ticks to a minute on the game's clock (`min`), and minutes he has.
const MINUTE: u16 = 725;
const HOUR: u16 = 60;
/// When the time left is announced, in minutes played (`timetable`).
const REMINDERS: [u16; 16] = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 56, 57, 58, 59];
/// Ticks a message stays (`leveltimer`, `timemsgtimer`).
const MESSAGE_TICKS: u8 = 20;
/// Ticks "Press button to continue" stays, from when on it blinks, and when it
/// is gone (`contflash`, `contoff`).
const CONTINUE_TICKS: (u8, u8, u8) = (255, 95, 15);

/// Ticks he has to wait in the mouse's room, and for the shadow to become one
/// with him (`mousetimer`, `mergetimer`).
const MOUSE_TICKS: u8 = 150;
const MERGE_TICKS: u8 = 42;

/// A gate, exit, slicer, pressure plate or set of spikes in motion (`trloc`, `trscrn`, `trdirec`).
#[derive(Clone, Copy)]
struct Moving {
    room: u8,
    /// Tile index in the room.
    tile: usize,
    /// 0 sinking, 1 rising, 2 rising to stay, 3 and up slamming shut, ever faster.
    dir: u8,
}

/// Top-level game mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// The title pictures, the vizier's scene and the demo take turns until a
    /// key is pressed.
    Title,
    /// In a level, or in the scene before it.
    Playing,
    /// The hour is over.
    Lost,
    /// He is with the princess.
    Won,
}

/// Debug snapshot of the Prince's geometry for the `pop play` overlay
/// ([`World::prince_debug`]). Positions are pixels in the 280×192 frame
/// except `col`, which is a tile-column index.
#[derive(Clone, Copy, Debug)]
pub struct PrinceDebug {
    /// His foot mark, which decides what tile he is on.
    pub x: i32,
    /// Feet line y.
    pub feet_y: i32,
    /// Tile column of his foot mark.
    pub col: i32,
    /// Drawn figure's left / right edge.
    pub fig_left: i32,
    pub fig_right: i32,
    /// Cell width (for the grid).
    pub cell_w: i32,
}

/// What of the game outlasts a level.
#[derive(Clone)]
struct Progress {
    /// Strength he starts the level with (`origstrength`).
    strength: i32,
    /// Past the first gate of level 3, where he starts again (`milestone`).
    milestone: bool,
    /// Ticks played (`FrameCount`).
    ticks: u16,
    /// Next of [`REMINDERS`].
    reminder: usize,
}

impl Default for Progress {
    fn default() -> Self {
        Self {
            strength: START_STRENGTH,
            milestone: false,
            ticks: 0,
            reminder: 0,
        }
    }
}

/// High-level game state for one loaded level.
pub struct World {
    /// Level number.
    number: u8,
    level: Level,
    /// The level as loaded, to start it over.
    fresh: Level,
    progress: Progress,
    /// The level to go to next, once he has left this one.
    wanted: Option<u8>,
    /// That is where a saved game goes on.
    resumed: bool,
    moving: Vec<Moving>,
    slabs: Vec<Slab>,
    tables: BiomeTables,
    /// Monotonic frame counter, advanced once per [`World::tick`].
    frame: u64,
    /// Current top-level mode.
    mode: Mode,
    /// The story scene that plays now, and what the scenes are drawn with.
    story: Option<Story>,
    art: Option<StoryArt>,
    /// The pictures that are shown now, and all of them.
    slides: Option<Slides>,
    pictures: Option<Pictures>,
    songbook: Option<Songbook>,
    /// The song that plays now, and how many have been so far.
    song: Option<Playing>,
    songs_begun: u32,
    /// No music.
    muted: bool,
    /// Previous frame's input, for key-press edge detection.
    prev: InputState,
    /// The player character. The room on screen is the one he is in.
    kid: Actor,
    /// His opponent, if there is one near.
    foe: Option<Actor>,
    duel: Duel,
    /// Who waits in each room.
    posts: Vec<Option<Post>>,
    /// Counts up from 1 once the exit is open; the first use on some levels is
    /// another one (`exitopen`).
    exit_open: u8,
    /// Ticks until the kid and his shadow are one (`mergetimer`).
    merge_ticks: u8,
    /// Ticks until he may leave the room again (`CUTTIMER`).
    cut_ticks: u8,
    /// Words on screen, and for how many ticks yet.
    message: Option<(Notice, u8)>,
    /// The time left is due to be shown (`timerequest`).
    tell_time: bool,
    /// Last room he was in, which stays on screen when he falls out of it.
    seen: u8,
    /// Character sprite tables (`IMG.CHTAB1..8`), host-loaded; slot `i` holds
    /// CHTAB `i+1`. Empty / missing → bare scene, and no walls either: they
    /// are felt with the drawn figure's edges.
    chtabs: Vec<Option<ImageTable>>,
}

/// Lowest level that can be saved (`FirstSideB`), and the highest that can be
/// skipped.
const FIRST_SAVED: u8 = 3;
const LAST_SKIPPED: u8 = 3;

/// A game to go on with later, from the start of the level (`savedgame`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SavedGame {
    level: u8,
    strength: u8,
    ticks: u16,
    reminder: u8,
}

impl SavedGame {
    /// As the original lays it out (`GAMEEQ.S`).
    #[must_use]
    pub fn to_bytes(self) -> [u8; 7] {
        let [low, high] = self.ticks.to_le_bytes();
        [
            self.level,
            self.strength,
            0,
            low,
            high,
            2 * self.reminder,
            0,
        ]
    }

    /// `None` if that is no saved game.
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let &[level, strength, _, low, high, reminder, _] = bytes else {
            return None;
        };
        let known = (FIRST_SAVED..=14).contains(&level)
            && (1..=MAX_STRENGTH).contains(&i32::from(strength));
        known.then_some(Self {
            level,
            strength,
            ticks: u16::from_le_bytes([low, high]),
            reminder: reminder / 2,
        })
    }
}

/// A song that plays: its clicks, and for how many ticks yet.
struct Playing {
    clicks: Vec<u32>,
    ticks: u32,
}

/// What a message says.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Notice {
    Continue,
    Level,
    Time,
}

impl World {
    /// Build a world from parsed level `number` and its biome sprite tables.
    /// Starts in [`Mode::Playing`] in the level's start room.
    #[must_use]
    pub fn new(number: u8, level: Level, tables: BiomeTables) -> Self {
        let mut world = Self {
            number,
            kid: Actor::spawn(&level, number, START_STRENGTH),
            foe: None,
            duel: Duel::default(),
            posts: Vec::new(),
            exit_open: 0,
            merge_ticks: 0,
            cut_ticks: 0,
            message: None,
            tell_time: false,
            seen: 1,
            fresh: level.clone(),
            level,
            progress: Progress::default(),
            wanted: None,
            resumed: false,
            moving: Vec::new(),
            slabs: Vec::new(),
            tables,
            frame: 0,
            mode: Mode::Playing,
            story: None,
            art: None,
            slides: None,
            pictures: None,
            songbook: None,
            song: None,
            songs_begun: 0,
            muted: false,
            prev: InputState::default(),
            chtabs: Vec::new(),
        };
        world.start_level();
        world
    }

    /// From the beginning.
    fn new_game(&mut self) {
        self.mode = Mode::Playing;
        self.kid.max_strength = START_STRENGTH;
        self.progress = Progress::default();
        (self.story, self.slides, self.song) = (None, None, None);
        self.duel.cue = Some((Song::DANGER, 25));
        self.wanted = Some(1);
    }

    /// The game as it can be saved, `None` if it is too early for that
    /// (`MISC.S DOSAVEGAME`).
    #[must_use]
    pub fn save(&self) -> Option<SavedGame> {
        if self.mode != Mode::Playing || self.number < FIRST_SAVED {
            return None;
        }
        Some(SavedGame {
            level: self.number,
            strength: self.progress.strength as u8,
            ticks: self.progress.ticks,
            reminder: self.progress.reminder as u8,
        })
    }

    /// Go on with a saved game (`TOPCTRL.S ResumeGame`).
    pub fn resume(&mut self, game: SavedGame) {
        self.new_game();
        self.kid.max_strength = i32::from(game.strength);
        self.progress.ticks = game.ticks;
        self.progress.reminder = usize::from(game.reminder);
        self.wanted = Some(game.level);
        self.duel.cue = None;
        self.resumed = true;
    }

    /// Start the level over.
    pub fn restart(&mut self) {
        if self.mode == Mode::Playing && self.story.is_none() && self.wanted.is_none() {
            self.start_level();
        }
    }

    /// Show how much time is left.
    pub fn show_time(&mut self) {
        self.tell_time |= self.mode == Mode::Playing;
    }

    /// On to the next level, for the price of a shorter hour. Works on the
    /// first levels only.
    pub fn skip_level(&mut self) {
        // `SHORTENTIME`: a quarter of an hour is left.
        const CUT: usize = 9;
        let here = self.mode == Mode::Playing && self.story.is_none() && self.wanted.is_none();
        if !here || self.number > LAST_SKIPPED {
            return;
        }
        self.wanted = Some(self.number + 1);
        if self.progress.reminder < CUT + 1 {
            self.progress.reminder = CUT;
            self.progress.ticks = REMINDERS[CUT] * MINUTE;
        }
    }

    /// What there is to hear since the last [`World::tick`].
    #[must_use]
    pub fn sounds(&self) -> &[Sound] {
        &self.duel.sounds
    }

    /// The level he is on the way to; the host is to load it and call
    /// [`World::enter`].
    #[must_use]
    pub fn wanted_level(&self) -> Option<u8> {
        self.wanted.filter(|_| self.song.is_none())
    }

    /// Go on in level `number` (`TOPCTRL.S LoadNextLevel`). `guards` are the
    /// bodies of the opponents there (`IMG.CHTAB4.*`).
    pub fn enter(
        &mut self,
        number: u8,
        level: Level,
        tables: BiomeTables,
        guards: Option<ImageTable>,
    ) {
        // The way from 12 to 13 is no new level to him.
        let resumed = std::mem::take(&mut self.resumed);
        let quiet = self.number == 12 && number == 13 && !resumed;
        self.progress.strength = self.kid.max_strength;
        self.progress.milestone = false;
        (self.number, self.fresh, self.tables) = (number, level, tables);
        if let Some(slot) = self.chtabs.get_mut(3) {
            *slot = guards;
        }
        self.start_level();
        if quiet {
            self.message = None;
        }
        self.tell_time = number != 14;
        // A saved game goes on without a scene.
        if self.mode == Mode::Playing && !resumed {
            self.start_story(Scene::Before(number));
        }
    }

    /// Attach what the story scenes are drawn with; without it there are
    /// none. Chainable.
    #[must_use]
    pub fn with_story(mut self, art: StoryArt) -> Self {
        self.art = Some(art);
        self
    }

    /// Play the title sequence until somebody wants to play.
    pub fn show_title(&mut self) {
        self.mode = Mode::Title;
        self.message = None;
        self.wanted = None;
        (self.song, self.duel.cue) = (None, None);
        (self.story, self.slides) = (None, None);
        if self.pictures.is_some() {
            self.slides = Some(Slides::new(Slides::OPENING));
        } else {
            self.show_prologue();
        }
    }

    /// The vizier's scene, or else straight on to the demo.
    fn show_prologue(&mut self) {
        self.start_story(Scene::Prologue);
        if self.story.is_none() {
            self.wanted = Some(0);
        }
    }

    /// The game is over; see how it ends.
    fn finish(&mut self, mode: Mode, scene: Scene) {
        self.mode = mode;
        self.start_story(scene);
    }

    fn start_story(&mut self, scene: Scene) {
        let minutes = self.minutes_left();
        self.story = self.art.as_ref().and_then(|_| Story::new(scene, minutes));
    }

    /// One tick of a story scene; `skip` ends it.
    fn play_story(&mut self, skip: bool) {
        let quiet = self.quiet();
        let Some(story) = &mut self.story else { return };
        if self.song.is_some() && !skip {
            story.burn();
            return;
        }
        self.song = None;
        let step = story.tick(&mut self.duel.sounds, quiet);
        let scene = story.scene();
        match step {
            _ if skip => {}
            Step::On => return,
            Step::Sing(song) => return self.sing(song),
            Step::Over => {}
        }
        match scene {
            Scene::Won if self.pictures.is_some() => {
                self.slides = Some(Slides::new(Slides::EPILOGUE));
            }
            // They stay together.
            Scene::Won if !skip => return,
            Scene::Won => return self.show_title(),
            Scene::Prologue if self.pictures.is_some() => {
                self.slides = Some(Slides::new(Slides::SUM_UP));
            }
            Scene::Prologue => self.wanted = Some(0), // the demo
            Scene::Before(_) | Scene::Lost => {}
        }
        self.story = None;
    }

    /// One tick of the pictures before and after the game.
    fn play_slides(&mut self, skip: bool) {
        let quiet = self.quiet();
        let Some(slides) = &mut self.slides else {
            return;
        };
        if self.song.is_some() {
            return;
        }
        match slides.tick(quiet) {
            Step::On => {}
            Step::Sing(song) => self.sing(song),
            // The last picture stays until somebody wants to play again.
            Step::Over if self.mode == Mode::Won => {
                if skip {
                    self.show_title();
                }
            }
            Step::Over => {
                // After the opening comes the scene, after that the demo.
                let opening = slides.is_opening();
                self.slides = None;
                if opening {
                    self.show_prologue();
                } else {
                    self.wanted = Some(0);
                }
            }
        }
    }

    // --- Music --------------------------------------------------------------

    /// Attach the songs and pictures from the game's disk. Chainable.
    #[must_use]
    pub fn with_disk(mut self, songs: SongData, pictures: Pictures) -> Self {
        self.songbook = Some(Songbook::new(songs));
        self.pictures = Some(pictures);
        self
    }

    /// Turn the music off or on. The song that plays ends.
    pub fn mute_music(&mut self, off: bool) {
        self.muted = off;
        if off {
            self.song = None;
        }
    }

    /// The song that plays now: its number in the order they were started, and
    /// the clock cycles from one click to the next
    /// ([`crate::sound::play_clicks`]).
    #[must_use]
    pub fn song(&self) -> Option<(u32, &[u32])> {
        let playing = self.song.as_ref()?;
        Some((self.songs_begun, &playing.clicks))
    }

    fn quiet(&self) -> bool {
        self.muted || self.songbook.is_none()
    }

    /// Start a song; everything waits for it.
    fn sing(&mut self, song: Song) {
        if let Some(book) = self.songbook.as_ref().filter(|_| !self.muted) {
            let clicks = book.clicks(song);
            let cycles: u64 = clicks.iter().map(|&c| u64::from(c)).sum();
            let ticks = cycles * 1000 / u64::from(CLOCK) / TICK.as_millis() as u64;
            let ticks = u32::try_from(ticks).unwrap_or(u32::MAX);
            self.song = Some(Playing { clicks, ticks });
            self.songs_begun = self.songs_begun.wrapping_add(1);
        }
    }

    /// Play the song that is due, if everybody stands still (`SONGCUES`).
    fn sing_on_cue(&mut self) {
        if self.quiet() || self.number == 0 {
            self.duel.cue = None;
        }
        let Some((song, ticks)) = self.duel.cue else {
            return;
        };
        if ticks == 0 {
            self.duel.cue = None;
            return;
        }
        self.duel.cue = Some((song, ticks - 1));
        // Once he is on the stairs only one song is played.
        if self.kid.frame == 0 && self.wanted.is_none() {
            return;
        }
        let still =
            |who: &Actor| matches!(who.frame, 0 | 15 | 229 | 109 | 171 | 166 | 185 | 177 | 178);
        let foe = self.foe.as_ref();
        let near = foe.filter(|foe| foe.room == self.seen);
        let fast = |m: &Moving| {
            let kind = self.level.rooms[usize::from(m.room) - 1].tiles[m.tile].kind;
            let fast = [TileKind::LooseFloor, TileKind::Spikes, TileKind::Slicer];
            m.room == self.seen && fast.contains(&kind)
        };
        let change = self.kid.change | foe.map_or(0, |foe| foe.change);
        if still(&self.kid)
            && near.is_none_or(still)
            && !self.moving.iter().any(fast)
            && self.slabs.is_empty()
            && self.kid.flash.1 == 0
            && self.merge_ticks == 0
            && (change == 0 || self.duel.merged)
        {
            self.duel.cue = None;
            self.sing(song);
        }
    }

    /// Put everything in its place for the start of the level (`SUBS.S
    /// SETINITIALS`, `STARTKID`).
    fn start_level(&mut self) {
        self.level = self.fresh.clone();
        self.moving.clear();
        self.slabs.clear();
        for tile in self.level.rooms.iter_mut().flat_map(|r| &mut r.tiles) {
            tile.modifier = match (tile.kind, tile.modifier) {
                (TileKind::Gate, 1) => GATE_TOP,
                (TileKind::Gate, 2) => 0,
                // The potion goes into the top bits (`getinitobj`).
                (TileKind::Flask, potion) => potion << 5,
                (_, state) => state,
            };
        }
        let guards = self.level.guard_spawns();
        self.posts = guards.map(|g| g.and_then(Post::from_level)).to_vec();
        self.foe = None;
        self.duel = Duel {
            has_sword: self.number != 1,
            seed: self.duel.seed,
            cue: self.duel.cue.filter(|cue| cue.0 == Song::DANGER),
            ..Duel::default()
        };
        (self.exit_open, self.merge_ticks, self.cut_ticks) = (0, 0, 2);
        self.wanted = None;
        let announced = !matches!(self.number, 0 | 14);
        self.message = announced.then_some((Notice::Level, MESSAGE_TICKS));

        // Level 3 goes on inside its first gate, once he got that far.
        if self.number == 3 && self.progress.milestone {
            self.level.move_prince_start(2, 6);
            if let Some(loose) = self.tile_mut(7, 4) {
                *loose = Tile::default();
            }
        }
        let strength = if self.number == 0 {
            4
        } else {
            self.progress.strength
        };
        self.kid = Actor::spawn(&self.level, self.number, strength);
        self.seen = self.kid.room;
        if self.number == 1 {
            // The gate behind him slams shut.
            let plate = self.stage().block(5, 2, 0);
            self.press_plate(plate);
        }
        // So does the door he came in by.
        let door = |t: &&(usize, &Tile)| t.1.kind == TileKind::Exit;
        let room = self.kid.room;
        let tiles = &self.level.rooms[usize::from(room) - 1].tiles;
        if let Some((tile, _)) = tiles.iter().enumerate().rev().find(|t| door(&t)) {
            self.level.rooms[usize::from(room) - 1].tiles[tile].modifier = EXIT_TOP;
            self.set_moving(room, tile, 3);
        }
        self.enter_room();
    }

    /// Attach the character sprite tables (`IMG.CHTAB1..8`; the host loads
    /// them so the engine stays free of file I/O). Slot `i` is CHTAB `i+1`.
    /// Chainable.
    #[must_use]
    pub fn with_chtabs(mut self, chtabs: Vec<Option<ImageTable>>) -> Self {
        self.chtabs = chtabs;
        self
    }

    fn stage(&self) -> Stage<'_> {
        Stage {
            number: self.number,
            level: &self.level,
            chtabs: &self.chtabs,
        }
    }

    /// Number of the level he is in.
    #[must_use]
    pub fn level_number(&self) -> u8 {
        self.number
    }

    /// Room on screen (1-based).
    #[must_use]
    pub fn room_id(&self) -> u8 {
        self.seen
    }

    /// Frames elapsed since construction.
    #[must_use]
    pub fn frame(&self) -> u64 {
        self.frame
    }

    /// Current mode.
    #[must_use]
    pub fn mode(&self) -> Mode {
        self.mode
    }

    /// `true` if the picture is a room of the level, not one of the story's.
    #[must_use]
    pub fn in_room(&self) -> bool {
        self.slides.is_none() && self.story.is_none()
    }

    /// The words on screen, pixel by pixel of the picture: `true` in a letter,
    /// `false` right around one. The colours of the Apple II blur them.
    #[must_use]
    pub fn letters(&self) -> Option<Vec<Option<bool>>> {
        if let (Some(slides), Some(pictures)) = (&self.slides, &self.pictures) {
            return slides.letters(pictures);
        }
        let words = self.words().filter(|_| self.in_room())?;
        let mut dots = scene::message_dots(&self.tables, words);
        if self.kid.upside_down {
            let line = 7 * usize::from(ROOM_WIDTH_BYTES);
            dots = dots.rchunks(line).flatten().copied().collect();
        }
        Some(dots)
    }

    /// Where flames burn in the room on screen, in pixels.
    #[must_use]
    pub fn flames(&self) -> Vec<(i32, i32)> {
        let stage = self.stage();
        let tiles = (0..3).flat_map(|row| (0..ROOM_WIDTH as i32 - 1).map(move |col| (col, row)));
        let torches = tiles
            .filter(|&(col, row)| stage.block(self.room_id(), col, row).kind == TileKind::Torch);
        // `SETUPFLAME`: in the next tile, above the middle.
        let flame = |(col, row)| {
            let y = 63 * row + 13;
            let height = i32::from(ROOM_HEIGHT_PX);
            let y = if self.kid.upside_down {
                height - 1 - y
            } else {
                y
            };
            (28 * (col + 1) + 11, y)
        };
        torches.map(flame).collect()
    }

    /// Debug snapshot of the Prince's geometry for the `pop play` overlay
    /// (see [`PrinceDebug`] for field units).
    #[must_use]
    pub fn prince_debug(&self) -> PrinceDebug {
        let (fig_left, fig_right) = self.kid.span_px(&self.stage());
        PrinceDebug {
            x: 2 * (self.kid.base_x() - 58),
            feet_y: self.kid.y,
            col: self.kid.col,
            fig_left,
            fig_right,
            cell_w: i32::from(CELL_WIDTH_BYTES) * 7,
        }
    }

    /// `true` while he is neither falling, jumping nor hanging.
    #[must_use]
    pub fn prince_on_ground(&self) -> bool {
        matches!(self.kid.action, 0 | 1 | 5 | 7)
    }

    /// Advance one logic frame given the latest input.
    pub fn tick(&mut self, input: InputState) {
        self.frame = self.frame.wrapping_add(1);
        self.duel.sounds.clear();
        let fresh = pressed(input) && !pressed(self.prev);
        match self.mode {
            Mode::Title if fresh && self.wanted.is_none() => self.new_game(),
            _ if self.slides.is_some() => self.play_slides(fresh),
            _ if self.story.is_some() => self.play_story(fresh),
            _ if self.song.is_some() => {}   // the game waits
            _ if self.wanted.is_some() => {} // waiting for the host
            Mode::Title => self.play(NO_INPUT),
            Mode::Lost => self.show_title(),
            Mode::Won => {
                if fresh {
                    self.show_title();
                }
            }
            Mode::Playing => {
                if self.kid.is_done_for() && fresh {
                    if self.minutes_left() == 0 {
                        self.finish(Mode::Lost, Scene::Lost);
                    } else {
                        self.start_level();
                    }
                } else {
                    self.play(input);
                }
            }
        }
        self.prev = input;
        if let Some(playing) = &mut self.song {
            playing.ticks = playing.ticks.saturating_sub(1);
            if playing.ticks == 0 {
                self.song = None;
            }
        }
    }

    /// One tick of the level (`TOPCTRL.S NextFrame`).
    fn play(&mut self, input: InputState) {
        self.duel.random();
        for who in std::iter::once(&mut self.kid).chain(&mut self.foe) {
            who.change = 0;
            who.flash.1 = who.flash.1.saturating_sub(1);
        }
        self.run_timers();
        self.run_slabs();
        self.run_moving();
        self.raise_bones();
        self.duel.alert = self
            .kid
            .alertness(self.foe.as_ref(), &self.stage(), self.duel.alert);

        self.act(|kid, foe, t| {
            t.op = foe.map(|foe| &*foe);
            kid.step(t, input);
        });
        let on_screen = self.seen;
        self.act(|kid, foe, t| {
            if let Some(foe) = foe {
                t.op = Some(kid);
                foe.step_foe(t, on_screen);
            }
        });
        self.meet_shadow();
        self.act(|kid, foe, t| {
            let Some(foe) = foe else { return };
            // Not on the stairs.
            if !matches!(kid.frame, 0 | 219..=228) {
                foe.test_strike(kid, t);
                kid.test_strike(foe, t);
            }
            // The kid wins a tie.
            kid.stabbed &= !foe.stabbed;
            let offset = foe.base_offset();
            if foe.stabbed {
                foe.stab(t, offset);
                Actor::recover(t.duel);
            }
            if kid.stabbed {
                kid.stab(t, offset);
            }
        });
        // A blow was parried (`addsfx`).
        if self.kid.frame == 167 || self.foe.as_ref().is_some_and(|foe| foe.frame == 167) {
            self.duel.sounds.push(Sound::SwordClash);
        }
        self.settle_strength();
        self.follow_kid();
        self.catch_foe();
        self.open_last_exit();
        self.leave_level();
        self.run_clock();
        // The demo ends with him leaving, dying, or his part being over.
        let gone = self.kid.room == 24 || self.kid.is_done_for() || self.kid.script >= DEMO_TICKS;
        if self.number == 0 && gone {
            self.show_title();
        }
        self.sing_on_cue();
    }

    /// Let the characters do something, then have it work on the level.
    fn act(
        &mut self,
        what: impl for<'a> FnOnce(&'a mut Actor, Option<&'a mut Actor>, &mut Tick<'a>),
    ) {
        let mut t = Tick {
            st: Stage {
                number: self.number,
                level: &self.level,
                chtabs: &self.chtabs,
            },
            duel: &mut self.duel,
            op: None,
            touched: Vec::new(),
        };
        what(&mut self.kid, self.foe.as_mut(), &mut t);
        let touched = t.touched;
        for (block, how) in touched {
            self.touch(block, how);
        }
    }

    /// `MISC.S`-level timers (`misctimers`).
    fn run_timers(&mut self) {
        if self.merge_ticks > 0 {
            self.merge_ticks -= 1;
            self.duel.merged |= self.merge_ticks == 0;
        }
        // Level 8: when he has waited behind the gate for a while with the
        // exit open, the mouse comes to his rescue.
        if self.number == 8 && self.kid.room == 16 && (1..=MOUSE_TICKS).contains(&self.exit_open) {
            if self.exit_open == MOUSE_TICKS {
                self.foe = Some(Actor::mouse(16));
            }
            self.exit_open += 1;
        }
    }

    /// Level 3: the bones come alive when he passes them on his way to the
    /// open exit.
    fn raise_bones(&mut self) {
        const ROOM: u8 = 1;
        const TILE: usize = ROOM_WIDTH + 5;
        if self.number != 3
            || self.foe.is_some()
            || self.seen != ROOM
            || self.exit_open == 0
            || !matches!(self.kid.col, 2 | 3)
        {
            return;
        }
        if let Some(tile) = self
            .tile_mut(ROOM, TILE)
            .filter(|t| t.kind == TileKind::Bones)
        {
            tile.kind = TileKind::Floor;
            self.foe = Some(Actor::risen(ROOM, 5, 1, &mut self.duel));
        }
    }

    /// The shadow comes out of the mirror, goes away, or turns into the kid.
    fn meet_shadow(&mut self) {
        if std::mem::take(&mut self.duel.mirrored) {
            self.duel.sounds.push(Sound::MirrorCrack);
            self.foe = Some(self.kid.step_out_of_mirror());
        }
        if std::mem::take(&mut self.duel.merging) {
            if let Some(shadow) = &self.foe {
                self.kid.merge_into(shadow);
                self.merge_ticks = MERGE_TICKS;
                self.duel.cue = Some((Song::REJOIN, 85));
            }
        }
        self.foe.take_if(|foe| foe.gone);
    }

    /// With the vizier dead the way to the princess is open.
    fn open_last_exit(&mut self) {
        // In the demo it stays set: he runs on.
        if self.number == 13 && std::mem::take(&mut self.duel.beaten) {
            self.kid.flash = (Flash::White, 10);
            self.exit_open = 1;
            self.tell_time = true;
            let plate = self.stage().block(24, 0, 0);
            self.press_plate(plate);
        }
    }

    /// Settle what the tick did to their strength (`chgmeters`).
    fn settle_strength(&mut self) {
        if let Some(foe) = &mut self.foe {
            // What hurts one of the two hurts the other.
            if self.number == 12 && foe.who == Who::Shadow {
                if self.kid.change < 0 {
                    foe.change = self.kid.change;
                } else if foe.change < 0 {
                    self.kid.change = foe.change;
                }
            }
            foe.settle_strength();
        }
        self.kid.settle_strength();
    }

    /// Move on to the next room when he leaves this one (`AUTO.S CUTCHECK`,
    /// `TOPCTRL.S PrepCut`).
    fn follow_kid(&mut self) {
        if self.kid.room == 0 {
            return;
        }
        if self.cut_ticks > 0 {
            self.cut_ticks -= 1;
            return;
        }
        let Some(way) = self.kid.leaves(&self.stage()) else {
            return;
        };
        let from = self.kid.room;
        match (self.number, from, way) {
            // Towards the mirror, once it is there; and to the vizier.
            (4, 11, Exit::Left)
                if self.kid.row == 0 && !matches!(self.exit_open, 0 | THEME_PLAYED) =>
            {
                self.duel.cue = Some((Song::DANGER, 50));
                self.exit_open = THEME_PLAYED;
            }
            (13, 3, Exit::Right) if self.exit_open == 0 => {
                self.duel.cue = Some((Song::JAFFAR, 25));
            }
            (3, 7, Exit::Left) => {
                self.progress.milestone = true;
                self.progress.strength = self.kid.max_strength;
            }
            // Level 12: the shadow takes the sword away.
            (12, 18, Exit::Right) => {
                if let Some(tile) = self.tile_mut(15, 1) {
                    tile.kind = TileKind::Floor;
                }
            }
            _ => {}
        }
        let stage = Stage {
            number: self.number,
            level: &self.level,
            chtabs: &self.chtabs,
        };
        self.kid.cut(&stage, way);
        let to = self.kid.room;
        if let Some(foe) = &mut self.foe {
            let post = |room: u8| self.posts.get(usize::from(room).wrapping_sub(1));
            let guarded = post(to).is_some_and(|p| p.is_some_and(|p| !p.is_dead()));
            let near = match way {
                Exit::Left => foe.x < 256 - 140 - 25,
                Exit::Right => foe.x >= 140 + 25,
                Exit::Up => foe.row < 0,
                Exit::Down => foe.row >= 3,
            };
            if foe.alive && foe.armed && near && !guarded {
                // He comes along.
                foe.cut(&stage, way);
                for room in [from, to] {
                    if let Some(post) = self.posts.get_mut(usize::from(room).wrapping_sub(1)) {
                        *post = None;
                    }
                }
            } else {
                self.leave_foe();
            }
        }
        if to != 0 {
            self.enter_room();
        }
    }

    /// Leave the opponent where he is. The shadow stays himself.
    fn leave_foe(&mut self) {
        let Some(post) = self.foe.as_ref().and_then(|f| f.to_post(&self.duel)) else {
            return;
        };
        let room = self.foe.take().map_or(0, |foe| foe.room);
        if let Some(slot) = self.posts.get_mut(usize::from(room).wrapping_sub(1)) {
            *slot = Some(post);
        }
    }

    /// Show the room he is in now and wake what is there.
    fn enter_room(&mut self) {
        self.seen = self.kid.room;
        self.cut_ticks = 2;
        if self.number == 14 && self.seen == 5 {
            self.finish(Mode::Won, Scene::Won);
            return;
        }
        if (0..3).contains(&self.kid.row) {
            self.wake_slicers(self.seen, self.kid.row);
        }
        if self.number == 13 && matches!(self.seen, 16 | 23) {
            // The ceiling comes down, piece by piece.
            for col in (2..=7).rev() {
                let b = self.stage().block(self.seen, col, -1);
                let wait = self.duel.random() & 0x0f;
                if b.kind == TileKind::LooseFloor {
                    self.disturb_floor(b, 0u8.wrapping_sub(wait));
                }
            }
        }
        self.add_foe();
    }

    /// Bring in whoever waits in the room on screen (`AUTO.S ADDGUARD`).
    fn add_foe(&mut self) {
        self.duel.off_guard = false;
        let room = self.seen;
        let kind = |tile: usize| self.level.rooms[usize::from(room) - 1].tiles[tile].kind;
        match (self.number, room) {
            (12, _) => {
                let waiting = room == 15 && self.exit_open == 0 && !self.duel.merged;
                if waiting && self.merge_ticks == 0 && kind(1) != TileKind::Sword {
                    self.exit_open = 1;
                    self.duel.dropped_in = false;
                    self.foe = Some(Actor::shadow(12, room, &mut self.duel));
                }
            }
            (6, 1) => {
                if self.exit_open != THEME_PLAYED {
                    self.duel.cue = Some((Song::DANGER, 50));
                    self.exit_open = THEME_PLAYED;
                }
                self.foe = Some(Actor::shadow(6, room, &mut self.duel));
            }
            (5, 24) => {
                if kind(3) == TileKind::Flask {
                    self.foe = Some(Actor::shadow(5, room, &mut self.duel));
                }
            }
            _ => {
                if let Some(Some(post)) = self.posts.get(usize::from(room) - 1) {
                    self.foe = Some(Actor::from_post(post, room, self.number, &mut self.duel));
                }
            }
        }
    }

    /// Get rid of an opponent who fell out of the room (`AUTO.S CUTGUARD`).
    fn catch_foe(&mut self) {
        let below = |st: Stage, room| st.block(room, 0, 3).room;
        let Some(foe) = self.foe.as_mut().filter(|foe| foe.y >= 215) else {
            return;
        };
        let (room, who) = (foe.room, foe.who);
        if who == Who::Shadow && foe.action != 4 {
            return;
        }
        if who == Who::Skeleton && below(self.stage(), room) == 3 {
            // He lands in room 3 and waits there.
            self.duel.sounds.push(Sound::Splat);
            if let Some(slot) = self.posts.get_mut(2) {
                *slot = Some(Post::fallen_skeleton(&self.duel));
            }
        } else if who != Who::Shadow {
            self.duel.beaten = true;
            if let Some(slot) = self.posts.get_mut(usize::from(self.seen) - 1) {
                *slot = None;
            }
        }
        self.foe = None;
    }

    /// Off to the next level?
    fn leave_level(&mut self) {
        let done = match self.number {
            // Off the bottom of the chasm.
            6 => self.kid.room == 1 && self.kid.y >= 215,
            12 => self.kid.room == 23,
            _ => false,
        };
        if self.kid.upstairs && self.wanted.is_none() {
            self.duel.cue = match self.number {
                13 => self.duel.cue,
                4 => Some((Song::SHADOW, 25)),
                _ => Some((Song::UPSTAIRS, 25)),
            };
        }
        if done || self.kid.upstairs {
            self.wanted = Some(self.number + 1);
        }
    }

    // --- Time ---------------------------------------------------------------

    /// Minutes until the hour is over, rounded up (`GETMINLEFT`).
    fn minutes_left(&self) -> u16 {
        HOUR + 1 - self.progress.ticks.div_ceil(MINUTE).min(HOUR + 1)
    }

    /// Seconds left of the last minute.
    fn seconds_left(&self) -> u16 {
        let into = self.progress.ticks.saturating_sub((HOUR - 1) * MINUTE);
        HOUR + 1 - into.div_ceil(MINUTE / 60).min(HOUR + 1)
    }

    /// The hour runs, and he is told from time to time (`SPECIALK.S
    /// KEEPTIME`, `SUBS.S SHOWTIME`).
    fn run_clock(&mut self) {
        // It stands still in the demo, when he is dead, and once the vizier is.
        let runs = match self.number {
            0 | 14.. => false,
            13 => self.exit_open == 0,
            _ => true,
        };
        if let Some((notice, ticks)) = &mut self.message {
            *ticks -= 1;
            if *ticks == 0 {
                // Nobody pressed a button.
                if *notice == Notice::Continue {
                    self.show_title();
                    return;
                }
                self.message = None;
            }
        }
        if let Some((Notice::Continue, ticks)) = self.message {
            let (_, blinks, off) = CONTINUE_TICKS;
            if (off..blinks).contains(&ticks) && ticks & 7 == 2 {
                self.duel.sounds.push(Sound::FlashMsg);
            }
        }
        if self.kid.is_done_for() {
            let asked = matches!(self.message, Some((Notice::Continue, _)));
            if !asked && self.number != 0 && self.duel.cue.is_none() {
                self.message = Some((Notice::Continue, CONTINUE_TICKS.0));
            }
        }
        if !self.kid.alive || self.number == 0 {
            return;
        }
        if runs {
            self.progress.ticks = self.progress.ticks.saturating_add(1);
            let due = REMINDERS.get(self.progress.reminder);
            if self.message.is_none() && due.is_some_and(|m| self.progress.ticks >= m * MINUTE) {
                self.progress.reminder += 1;
                self.tell_time = true;
            }
        }
        // The last minute is counted down.
        let last = runs && self.minutes_left() < 2;
        if last && self.seconds_left() >= 2 {
            if !matches!(self.message, Some((Notice::Level, _))) {
                self.message = Some((Notice::Time, 2));
            }
        } else if self.tell_time && self.message.is_none() && self.minutes_left() > 0 {
            self.tell_time = false;
            self.message = Some((Notice::Time, MESSAGE_TICKS));
        }
        // On level 13 he gets one more chance.
        if self.number < 13 && self.minutes_left() == 0 {
            self.finish(Mode::Lost, Scene::Lost);
        }
    }

    /// The words on screen now.
    fn words(&self) -> Option<Message> {
        let (notice, ticks) = self.message?;
        let (_, blinks, off) = CONTINUE_TICKS;
        match notice {
            Notice::Continue if ticks < off || (ticks < blinks && ticks & 7 >= 3) => None,
            Notice::Continue => Some(Message::Continue {
                low: self.kid.col & 1 == 0,
            }),
            // The first ticks show the level bare.
            Notice::Level if ticks > MESSAGE_TICKS - 2 => None,
            Notice::Level => Some(Message::Level(self.number.min(12))),
            Notice::Time => {
                let (minutes, seconds) = (self.minutes_left() as u8, self.seconds_left() as u8);
                let last = minutes < 2;
                let low = last && self.kid.row == 1 && !matches!(self.kid.action, 3 | 4);
                Some(Message::Time {
                    left: if last { seconds } else { minutes },
                    seconds: last,
                    low,
                })
            }
        }
    }

    /// Start the slicers in `row` of `room`, one after the other (`SUBS.S
    /// ADDSLICERS`).
    fn wake_slicers(&mut self, room: u8, row: i32) {
        let mut state = SLICE_TICKS;
        for col in 0..ROOM_WIDTH {
            let i = row as usize * ROOM_WIDTH + col;
            let Some(tile) = self.tile_mut(room, i) else {
                return;
            };
            let at_rest = matches!(tile.modifier & 0x7f, 0 | 6..);
            if tile.kind != TileKind::Slicer || !at_rest {
                continue;
            }
            tile.modifier = tile.modifier & 0x80 | state;
            self.set_moving(room, i, 1);
            state -= SLICE_STEP;
            if state < SLICER_RET as u8 {
                state += SLICE_TICKS + 1 - SLICER_RET as u8;
            }
        }
    }

    /// Let him have his effect on a tile.
    fn touch(&mut self, b: Block, how: Touch) {
        if b.kind == TileKind::LooseFloor {
            match how {
                Touch::Press => self.disturb_floor(b, 1),
                Touch::Rattle => self.disturb_floor(b, 0x80),
                _ => {}
            }
            return;
        }
        let Some(tile) = self.tile_mut(b.room, b.index()) else {
            return;
        };
        match how {
            Touch::Press if b.kind != TileKind::Rubble => self.press_plate(b),
            Touch::DeadWeight => self.jam_plate(b),
            Touch::Provoke => match tile.modifier {
                0 => {
                    self.set_moving(b.room, b.index(), 1);
                    self.duel.sounds.push(Sound::GateDown);
                }
                0x80..=0xfe => tile.modifier = SPIKES_OUT,
                _ => {}
            },
            Touch::Jam => tile.modifier = SPIKES_JAMMED,
            Touch::Slicers => self.wake_slicers(b.room, b.row),
            Touch::Slice => tile.modifier |= 0x80,
            Touch::Smash => tile.modifier = 86,
            Touch::Bridge => tile.kind = TileKind::Floor,
            Touch::Take => (tile.kind, tile.modifier) = (TileKind::Floor, 0),
            Touch::Press | Touch::Rattle => {}
        }
    }

    /// Dead weight holds a plate down for good (`MOVER.S JAMPP`).
    fn jam_plate(&mut self, b: Block) {
        let Some(tile) = self.tile_mut(b.room, b.index()) else {
            return;
        };
        match b.kind {
            TileKind::PressPlate => {
                tile.kind = TileKind::DownPressPlate;
                self.press_plate(b);
            }
            TileKind::UPressPlate => {
                (tile.kind, tile.modifier) = (TileKind::Floor, 0);
                // The original forgets which plate it was as well, and jams
                // open what the level's first one is wired to.
                self.press_plate(Block {
                    kind: TileKind::Rubble,
                    state: 0,
                    ..b
                });
            }
            _ => {}
        }
    }

    fn tile_mut(&mut self, room: u8, tile: usize) -> Option<&mut Tile> {
        let room = usize::from(room).checked_sub(1)?;
        self.level.rooms.get_mut(room)?.tiles.get_mut(tile)
    }

    /// Something presses the plate `b` (`MOVER.S PUSHPP`). One turned to
    /// rubble jams its gates open.
    fn press_plate(&mut self, b: Block) {
        let timer = self.level.plate_timer(b.state);
        let is_plate = matches!(
            b.kind,
            TileKind::PressPlate | TileKind::UPressPlate | TileKind::Rubble
        );
        if timer == 31 || !is_plate {
            return;
        }
        if timer < 2 {
            self.set_moving(b.room, b.index(), 1);
            self.duel.sounds.push(Sound::PlateDown);
        }
        self.duel.heard |= timer < 2;
        self.level.set_plate_timer(b.state, PLATE_TICKS);
        for (room, tile) in self.level.plate_targets(b.state) {
            self.trigger(room, tile, b.kind);
        }
    }

    /// Open or shut what a plate is wired to (`MOVER.S trigobj`).
    fn trigger(&mut self, room: u8, tile: usize, plate: TileKind) {
        let Some(target) = self.tile_mut(room, tile) else {
            return;
        };
        let dir = match (target.kind, plate, &mut target.modifier) {
            (TileKind::Gate, TileKind::PressPlate, 1..) => 3,
            (TileKind::Gate, TileKind::UPressPlate, 0..GATE_TOP) | (TileKind::Exit, _, 0) => 1,
            (TileKind::Gate, TileKind::UPressPlate, state) if *state != GATE_JAMMED => {
                *state = GATE_OPENED; // stay open for longer
                return;
            }
            (TileKind::Gate, TileKind::Rubble, 0..GATE_TOP) => 2,
            (TileKind::Gate, TileKind::Rubble, state) => {
                *state = GATE_JAMMED;
                return;
            }
            _ => return,
        };
        self.set_moving(room, tile, dir);
    }

    /// `MOVER.S addtrob`.
    fn set_moving(&mut self, room: u8, tile: usize, dir: u8) {
        let same = |m: &&mut Moving| (m.room, m.tile) == (room, tile);
        match self.moving.iter_mut().find(same) {
            Some(m) => m.dir = dir,
            None => self.moving.push(Moving { room, tile, dir }),
        }
    }

    /// Move every gate, exit and plate on, and drop those that came to rest
    /// (`MOVER.S ANIMTRANS`).
    fn run_moving(&mut self) {
        let mut moving = std::mem::take(&mut self.moving);
        moving.retain_mut(|m| self.advance(m));
        self.moving = moving;
    }

    /// One tick of `m`; `false` once it stops.
    #[allow(clippy::too_many_lines)] // one arm for each kind of thing
    fn advance(&mut self, m: &mut Moving) -> bool {
        // Slicers stop out of sight, and once he is dead.
        let watched = m.room == self.seen && (m.tile / ROOM_WIDTH) as i32 == self.kid.row;
        let alive = self.kid.alive;
        let seen = self.shows_gate(m);
        let mut noise = None;
        let (hole, settles) = (self.hole(), self.number != 13);
        let Some(tile) = self.tile_mut(m.room, m.tile) else {
            return false;
        };
        let state = tile.modifier;
        let goes_on = match (tile.kind, m.dir) {
            (TileKind::PressPlate | TileKind::UPressPlate, _) => {
                let left = self.level.plate_timer(state).saturating_sub(1);
                self.level.set_plate_timer(state, left);
                noise = (left < 2).then_some(Sound::PlateUp);
                left >= 2
            }
            // It rattles and settles again, or falls out (`animfloor`). On
            // level 13 rattling ends in falling too.
            (TileKind::LooseFloor, _) => {
                tile.modifier = state.wrapping_add(1);
                match tile.modifier {
                    LOOSE_FALLS..=0x7f => {
                        *tile = hole;
                        let (col, row) = (m.tile % ROOM_WIDTH, m.tile / ROOM_WIDTH);
                        self.slabs.push(Slab {
                            room: m.room,
                            col: col as i32,
                            row: row as i32,
                            y: slab_rest(row as i32) + 3,
                            speed: 0,
                        });
                        false
                    }
                    LOOSE_SETTLES.. if settles => {
                        tile.modifier = 0;
                        false
                    }
                    _ => true,
                }
            }
            (TileKind::Gate | TileKind::Exit, 3..) => {
                m.dir = (m.dir + 1).min(8);
                let speed = GATE_SPEED[usize::from(m.dir)];
                tile.modifier = state.saturating_sub(speed);
                noise = (state < speed).then_some(Sound::GateSlam);
                state >= speed
            }
            (TileKind::Gate, _) if state == GATE_JAMMED => {
                noise = Some(Sound::GateDown);
                false
            }
            (TileKind::Gate, 0) => {
                tile.modifier = state.saturating_sub(1);
                noise = match tile.modifier {
                    0 => Some(Sound::GateDown),
                    left if left < GATE_TOP && left % 2 == 1 && seen => Some(Sound::LoweringGate),
                    _ => None,
                };
                tile.modifier > 0
            }
            (TileKind::Gate, _) => {
                tile.modifier = state.saturating_add(4);
                let jams = tile.modifier >= GATE_TOP && m.dir == 2;
                if jams {
                    tile.modifier = GATE_JAMMED;
                    noise = Some(Sound::GateDown);
                } else if tile.modifier >= GATE_TOP {
                    (tile.modifier, m.dir) = (GATE_OPENED, 0);
                } else {
                    noise = Some(Sound::RaisingGate);
                }
                !jams
            }
            (TileKind::Spikes, _) => {
                tile.modifier = match state {
                    SPIKES_JAMMED => return false,
                    0x81 => SPIKE_EXT as u8 + 1, // time to go back in
                    0x82.. => state - 1,
                    _ if state == SPIKE_EXT as u8 => SPIKES_OUT,
                    _ if state >= SPIKE_RET as u8 => 0,
                    _ => state + 1,
                };
                tile.modifier != 0
            }
            (TileKind::Exit, _) => {
                tile.modifier = state.saturating_add(4);
                let open = tile.modifier >= EXIT_TOP;
                noise = Some(Sound::RaisingExit);
                if open {
                    noise = Some(Sound::GateDown);
                    self.duel.cue = Some((Song::STAIRS, 15));
                    self.exit_open = 1;
                    if self.number == 4 {
                        if let Some(mirror) = self.tile_mut(4, 4) {
                            mirror.kind = TileKind::Mirror;
                        }
                    }
                }
                !open
            }
            (TileKind::Slicer, _) => {
                let blood = state & 0x80;
                let count = (state & 0x7f) % SLICE_TICKS + 1;
                tile.modifier = blood | count;
                noise = (count == SLICER_SHUT).then_some(Sound::JawsClash);
                let runs = watched && (alive || blood != 0);
                runs || count < SLICER_RET as u8
            }
            _ => false,
        };
        self.duel.sounds.extend(noise);
        goes_on
    }

    /// Whether the gate `m` can be seen, which is when it is heard to close
    /// (`ADDLOWERSOUND`). A gate stands on the far edge of its tile.
    fn shows_gate(&self, m: &Moving) -> bool {
        let last = m.tile % ROOM_WIDTH == ROOM_WIDTH - 1;
        let left = self.stage().block(self.seen, -1, 0).room;
        (self.number, m.room) == (3, 2) || m.room == if last { left } else { self.seen }
    }

    /// Make a loose floor rattle (`state` `0x80`) or start to break (`1`),
    /// unless it already does (`MOVER.S BREAKLOOSE`, `shakeit`).
    fn disturb_floor(&mut self, b: Block, state: u8) {
        let Some(tile) = self.tile_mut(b.room, b.index()) else {
            return;
        };
        // `reqmask`: some loose floors are propped up and only rattle.
        let propped = tile.variant & 1 != 0;
        let shakes = state == 0x80;
        let breaks = !shakes && !propped && tile.modifier & 0x80 != 0;
        if (tile.modifier == 0 && (shakes || !propped)) || breaks {
            tile.modifier = state;
            self.set_moving(b.room, b.index(), 0);
        }
    }

    /// What a loose floor leaves behind (`MOVER.S makespace`).
    fn hole(&self) -> Tile {
        Tile {
            modifier: u8::from(self.tables.biome == Biome::Palace),
            ..Tile::default()
        }
    }

    /// Let the broken pieces of floor fall, hit him and shatter
    /// (`MOVER.S ANIMMOBS`).
    fn run_slabs(&mut self) {
        // Newest first; one knocked loose on the way joins in next tick.
        let mut slabs = Vec::new();
        for mut slab in std::mem::take(&mut self.slabs).into_iter().rev() {
            let falling = self.drop_slab(&mut slab);
            self.kid.crush(self.number, slab.room, slab.col, slab.y);
            if falling {
                slabs.push(slab);
            }
        }
        slabs.reverse();
        slabs.append(&mut self.slabs);
        self.slabs = slabs;
    }

    /// One tick of `slab`; `false` when it is gone.
    fn drop_slab(&mut self, slab: &mut Slab) -> bool {
        if slab.speed < SLAB_FULL_SPEED {
            slab.speed += 3;
        }
        slab.y += slab.speed;
        if slab.y < slab_rest(slab.row) {
            return true;
        }
        let below = self.stage().block(slab.room, slab.col, slab.row);
        if below.kind == TileKind::LooseFloor {
            // It takes that one along.
            let hole = self.hole();
            if let Some(tile) = self.tile_mut(below.room, below.index()) {
                *tile = hole;
            }
            slab.speed /= 2;
            let mut knocked = Slab {
                y: slab.y + 6,
                ..*slab
            };
            self.pass_floor(&mut knocked);
            self.slabs.push(knocked);
        } else if below.kind != TileKind::Empty {
            self.shatter(slab, below);
            return false;
        }
        self.pass_floor(slab);
        slab.room != 0
    }

    fn pass_floor(&self, slab: &mut Slab) {
        slab.row += 1;
        if slab.row == 3 {
            slab.row = 0;
            slab.y -= i32::from(ROOM_HEIGHT_PX);
            slab.room = self.stage().block(slab.room, slab.col, 3).room;
        }
    }

    /// `slab` breaks on the tile `on`, crushing plates (`makerubble`).
    fn shatter(&mut self, slab: &mut Slab, on: Block) {
        self.duel.sounds.push(Sound::LooseCrash);
        for col in 0..ROOM_WIDTH as i32 {
            let b = self.stage().block(slab.room, col, slab.row);
            self.touch(b, Touch::Rattle);
        }
        slab.y = slab_rest(slab.row);
        match on.kind {
            TileKind::PressPlate => self.press_plate(on),
            TileKind::UPressPlate => self.press_plate(Block {
                kind: TileKind::Rubble,
                ..on
            }),
            TileKind::Floor | TileKind::Spikes | TileKind::Flask | TileKind::Torch => {}
            _ => return,
        }
        if let Some(tile) = self.tile_mut(on.room, on.index()) {
            tile.kind = TileKind::Rubble;
        }
    }

    /// Render the current frame to RGBA: the room with the Prince in it.
    ///
    /// `None` only if the current room id is out of range for the loaded
    /// level (shouldn't happen for a valid level).
    #[must_use]
    pub fn render(&self, mode: RenderMode) -> Option<Frame> {
        if let (Some(slides), Some(pictures)) = (&self.slides, &self.pictures) {
            return slides.render(pictures, mode);
        }
        if let (Some(story), Some(art)) = (&self.story, &self.art) {
            return story.render(art, &self.chtabs, mode);
        }
        let stage = self.stage();
        let room = self.room_id();
        // Those just below the bottom edge still show at the bottom.
        let below = stage.block(room, 0, 3).room;
        let slabs: Vec<_> = self
            .slabs
            .iter()
            .filter_map(|s| match s.room {
                r if r == room => Some((s.col, s.y)),
                r if r == below && s.y < 17 => Some((s.col, s.y + i32::from(ROOM_HEIGHT_PX))),
                _ => None,
            })
            .collect();
        let anim = Anim {
            // Flames change every tick.
            tick: (self.frame as u32).wrapping_mul(4),
            traps: false,
        };
        let mut cels = Vec::new();
        let mut floors = Vec::new();
        // Lowest in front; the kid behind an enemy on the same line.
        if let Some(image) = self.mirror_image() {
            // Only the glass shows it.
            let ceiling = 63 * self.kid.row + 2;
            let glass = 4 * self.kid.col + 1;
            cels.extend(image.figure(&stage).into_iter().flat_map(|f| f.cels));
            for cel in &mut cels {
                cel.crop_top = cel.crop_top.max(ceiling);
                cel.columns.0 = glass;
            }
        }
        let foe = self.foe.as_ref().filter(|foe| !foe.gone);
        // Nobody shows who fell out of the level.
        let mut cast: Vec<_> = [&self.kid].into_iter().chain(foe).collect();
        cast.retain(|who| who.room == room);
        cast.sort_by_key(|who| (who.who == Who::Shadow, who.y));
        // While they become one he flickers between himself and the shadow.
        let ghost = self.merge_ticks % 2 == 1;
        for who in cast {
            let Some(mut figure) = who.figure(&stage) else {
                continue;
            };
            let leaps = self.number == 4 && room == 4 && who.who == Who::Shadow;
            if leaps {
                figure.cels[0].columns.0 = 4 * 4 + 1;
            }
            figure.cels[0].xor |= ghost && who.who == Who::Kid;
            cels.append(&mut figure.cels);
            floors.append(&mut figure.floors);
        }
        let action = Action {
            at: (self.kid.col, self.kid.row),
            floors: &floors,
            slabs: &slabs,
        };
        let mut bytes = scene::compose_room_with_character(
            &self.level,
            room,
            &self.tables,
            anim,
            action,
            |bytes| {
                for cel in &cels {
                    sprite::draw_character(bytes, usize::from(ROOM_WIDTH_BYTES), cel);
                }
            },
        )?;
        let blink = self.frame % 2 == 1;
        let mut meter = |who: &Actor, opponent| {
            let (strength, max) = (who.strength as usize, who.max_strength as usize);
            scene::draw_meter(&mut bytes[..], &self.tables, strength, max, blink, opponent);
        };
        meter(&self.kid, false);
        let shows = |foe: &&Actor| match foe.who {
            Who::Guard => true,
            Who::Shadow => self.number == 12,
            _ => false,
        };
        if let Some(foe) = foe.filter(shows) {
            meter(foe, true);
        }
        if let Some(words) = self.words() {
            scene::draw_message(&mut bytes, &self.tables, words);
        }
        let mut frame =
            hires::render_linear_topdown(&bytes[..], ROOM_WIDTH_BYTES, ROOM_HEIGHT_PX, mode)?;
        if self.kid.upside_down {
            let line = 4 * frame.width as usize;
            frame.pixels = frame.pixels.rchunks(line).flatten().copied().collect();
        }
        if let Some(light) = self.light() {
            for px in frame.pixels.chunks_exact_mut(4) {
                if px[..3] == [0, 0, 0] {
                    px[..3].copy_from_slice(&light);
                }
            }
        }
        Some(frame)
    }

    /// His image in the mirror he stands in front of (`MISC.S REFLECTION`).
    fn mirror_image(&self) -> Option<Actor> {
        let kid = &self.kid;
        let before = self.stage().block(kid.room, kid.col, kid.row).kind == TileKind::Mirror;
        before.then(|| kid.reflection()).flatten()
    }

    /// The colour the dark parts of the screen light up in: red when he gets
    /// hurt, others when a potion works. Steady, where the original flickers.
    fn light(&self) -> Option<[u8; 3]> {
        match self.kid.flash {
            _ if self.kid.change < 0 => Some([0x90, 0x17, 0x40]),
            (_, 0) => None,
            (Flash::White, _) => Some([0xff; 3]),
            (Flash::Orange, _) => Some([0xdc, 0x64, 0x00]),
        }
    }
}

/// `exit_open` once the theme that goes with a place has been played.
const THEME_PLAYED: u8 = 77;

/// How long the demo runs (`EndDemo`).
const DEMO_TICKS: u8 = 233;

const NO_INPUT: InputState = InputState {
    left: false,
    right: false,
    up: false,
    down: false,
    shift: false,
};

/// `true` if any directional or shift key is held.
fn pressed(i: InputState) -> bool {
    i.left || i.right || i.up || i.down || i.shift
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::actor::{floor_y, has_floor};

    mod search;

    const NONE: InputState = InputState {
        left: false,
        right: false,
        up: false,
        down: false,
        shift: false,
    };
    const LEFT: InputState = InputState { left: true, ..NONE };
    const RIGHT: InputState = InputState {
        right: true,
        ..NONE
    };
    const UP: InputState = InputState { up: true, ..NONE };
    const DOWN: InputState = InputState { down: true, ..NONE };
    const SHIFT: InputState = InputState {
        shift: true,
        ..NONE
    };

    fn vendor() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vendor/pop-apple2/04 Support")
    }

    fn load(level: u8) -> World {
        use pop_assets::bgdata::Biome;
        let path = vendor().join("Levels").join(format!("LEVEL{level}"));
        let tables = BiomeTables::load(&vendor(), Biome::Dungeon).expect("tables load");
        let guards = match level {
            3 => "4.SKEL",
            6 => "4.FAT",
            12 => "4.SHAD",
            13 | 14 => "4.VIZ",
            _ => "4.GD",
        };
        let chtabs = ["1", "2", "3", guards, "5", "6.A", "7"]
            .map(|n| {
                let dir = vendor().join("DRAZ").join("I");
                ImageTable::from_file(dir.join(format!("IMG.CHTAB{n}"))).ok()
            })
            .into();
        World::new(level, Level::from_file(path).expect("level loads"), tables).with_chtabs(chtabs)
    }

    fn run(world: &mut World, input: InputState, ticks: usize) {
        for _ in 0..ticks {
            world.tick(input);
        }
    }

    /// A room drawn as text, him standing at `(col, row)` facing `left`:
    /// `#` block, `=` floor, `~` loose floor, `|` panel with floor, `^` spikes,
    /// `u` flask, `s` sword, `x` slicer, `[` and `]` the stairs, ` ` gap.
    fn room(rows: [&str; 3], col: i32, row: i32, left: bool) -> World {
        let mut w = load(1);
        for (tile, c) in w.level.rooms[0].tiles.iter_mut().zip(rows.concat().chars()) {
            tile.variant = 0;
            tile.modifier = 0;
            tile.kind = match c {
                '#' => TileKind::Block,
                '=' => TileKind::Floor,
                '~' => TileKind::LooseFloor,
                '|' => TileKind::PanelWithFloor,
                '^' => TileKind::Spikes,
                'u' => TileKind::Flask,
                's' => TileKind::Sword,
                'x' => TileKind::Slicer,
                '[' => TileKind::Exit,
                ']' => TileKind::Exit2,
                _ => TileKind::Empty,
            };
        }
        w.kid.facing_left = left;
        w.kid.x = 58 + 14 * col + if left { 6 } else { 15 };
        w.kid.y = floor_y(row);
        w.kid.row = row;
        w.kid.stand_for_test();
        run(&mut w, NONE, 3);
        assert_eq!((w.kid.col, w.kid.row), (col, row), "test setup");
        assert!(standing(&w));
        w
    }

    fn standing(w: &World) -> bool {
        w.kid.frame == 15
    }

    /// Release the keys until he stands still again.
    fn settle(w: &mut World) {
        for _ in 0..80 {
            w.tick(NONE);
            if standing(w) {
                return;
            }
        }
        panic!("he never came to rest: {:?}", w.kid);
    }

    fn feet_tile(w: &World) -> TileKind {
        w.stage().block(w.kid.room, w.kid.col, w.kid.row).kind
    }

    #[test]
    fn level_1_drops_him_onto_the_floor() {
        let mut w = load(1);
        assert!(!w.prince_on_ground());
        settle(&mut w);
        assert_eq!((w.kid.room, w.kid.col, w.kid.row), (1, 0, 1));
        assert_eq!(w.kid.y, floor_y(1));
    }

    #[test]
    fn every_level_starts_with_him_on_a_floor() {
        for n in 0..=14 {
            let mut w = load(n);
            // Into level 7 he plunges, and has to grab a ledge on the way.
            if n == 7 {
                run(&mut w, SHIFT, 20);
                run(&mut w, InputState { up: true, ..SHIFT }, 20);
            }
            settle(&mut w);
            assert!(has_floor(feet_tile(&w)), "level {n}: {:?}", w.kid);
        }
    }

    #[test]
    fn turning_on_the_spot_keeps_his_place() {
        let mut w = room(["          ", "          ", "=========="], 4, 2, false);
        let foot = w.kid.base_x();
        for key in [LEFT, RIGHT, LEFT, RIGHT] {
            w.tick(key);
            settle(&mut w);
            assert!((w.kid.base_x() - foot).abs() <= 3, "{:?}", w.kid);
            assert_eq!(w.kid.col, 4);
        }
        assert!(!w.kid.facing_left);
    }

    #[test]
    fn running_into_a_wall_stops_him_in_front_of_it() {
        for (cells, key) in [("#====#====", LEFT), ("====#====#", RIGHT)] {
            let mut w = room(["          ", "          ", cells], 6, 2, key.left);
            for _ in 0..60 {
                w.tick(key);
                assert_ne!(feet_tile(&w), TileKind::Block, "{:?}", w.kid);
            }
            settle(&mut w);
            let gap = if key.left { 6 } else { 8 };
            assert_eq!(w.kid.col, gap, "{:?}", w.kid);
        }
    }

    #[test]
    fn a_panel_stops_him_from_both_sides() {
        let row = "====|=====";
        let mut w = room(["          ", "          ", row], 1, 2, false);
        run(&mut w, RIGHT, 60);
        settle(&mut w);
        assert_eq!(w.kid.col, 4, "in front of the panel's wall");
        let mut w = room(["          ", "          ", row], 8, 2, true);
        run(&mut w, LEFT, 60);
        settle(&mut w);
        assert_eq!(w.kid.col, 5, "behind it");
    }

    #[test]
    fn up_below_a_ledge_climbs_onto_it() {
        for (rows, left) in [
            (["          ", "      ====", "=========="], false),
            (["          ", "====      ", "=========="], true),
        ] {
            let mut w = room(rows, if left { 4 } else { 5 }, 2, left);
            // He jumps, hangs, and pulls himself up while Up is held.
            run(&mut w, UP, 45);
            settle(&mut w);
            assert_eq!(w.kid.row, 1, "{:?}", w.kid);
            assert_eq!(w.kid.y, floor_y(1));
            assert_eq!(w.kid.col, if left { 3 } else { 6 });
        }
    }

    #[test]
    fn hanging_from_a_ledge_he_drops_when_shift_is_released() {
        let rows = ["          ", "      ====", "=========="];
        let mut w = room(rows, 5, 2, false);
        run(&mut w, UP, 2);
        run(&mut w, SHIFT, 25);
        assert_eq!(w.kid.action, 2, "{:?}", w.kid);
        settle(&mut w);
        assert_eq!((w.kid.row, w.kid.y), (2, floor_y(2)));
    }

    #[test]
    fn down_at_a_brink_behind_him_climbs_down() {
        let rows = ["          ", "====      ", "=========="];
        let mut w = room(rows, 3, 1, true);
        w.kid.x += 6; // back to the brink
        run(&mut w, NONE, 1);
        run(&mut w, DOWN, 1);
        settle(&mut w);
        assert_eq!((w.kid.row, w.kid.y), (2, floor_y(2)), "{:?}", w.kid);
    }

    #[test]
    fn a_solid_ceiling_or_wall_top_is_not_climbed() {
        for rows in [
            ["          ", "##########", "=========="],
            ["          ", "      ####", "======####"],
        ] {
            let mut w = room(rows, 5, 2, false);
            run(&mut w, UP, 40);
            settle(&mut w);
            assert_eq!(w.kid.row, 2, "{:?}", w.kid);
        }
    }

    #[test]
    fn jumps_clear_the_original_gaps() {
        // A standing jump clears two tiles from the brink, a running one three.
        let up_right = InputState { up: true, ..RIGHT };
        let mut w = room(["          ", "====  ====", "=========="], 3, 1, false);
        w.kid.x += 6;
        run(&mut w, up_right, 2);
        settle(&mut w);
        assert_eq!(w.kid.row, 1, "standing: {:?}", w.kid);

        let mut w = room(["          ", "=====   ==", "=========="], 0, 1, false);
        run(&mut w, RIGHT, 12);
        run(&mut w, up_right, 14);
        settle(&mut w);
        assert_eq!(w.kid.row, 1, "running: {:?}", w.kid);
        assert!(w.kid.col >= 7);
    }

    #[test]
    fn running_off_a_brink_lands_him_a_row_below() {
        let mut w = room(["          ", "=====     ", "=========="], 1, 1, false);
        run(&mut w, RIGHT, 20);
        settle(&mut w);
        assert_eq!((w.kid.row, w.kid.y), (2, floor_y(2)));
        assert!(w.kid.col >= 5);
    }

    #[test]
    fn careful_steps_stop_at_a_brink_then_step_off() {
        let careful = InputState {
            shift: true,
            ..RIGHT
        };
        let mut w = room(["          ", "=====     ", "=========="], 2, 1, false);
        let step = |w: &mut World| {
            w.tick(careful);
            settle(w);
        };
        for _ in 0..6 {
            step(&mut w);
            if w.kid.step_repeat_for_test() == 0 {
                break;
            }
        }
        assert_eq!((w.kid.col, w.kid.row), (4, 1), "felt for the brink");
        step(&mut w);
        assert_eq!(w.kid.row, 2, "second try steps off");
    }

    #[test]
    fn a_loose_floor_rattles_then_falls_out_under_him() {
        let mut w = room(["          ", "====~=====", "=========="], 4, 1, false);
        let state = |w: &World| w.level.rooms[0].tiles[ROOM_WIDTH + 4];
        assert_ne!(state(&w).modifier, 0, "rattling");
        settle_or_fall(&mut w);
        assert_eq!(state(&w).kind, TileKind::Empty);
        assert_eq!(w.kid.row, 2);

        // Jumping up rattles the ones above without breaking them.
        let mut w = room(["          ", "~=========", "=========="], 5, 2, false);
        run(&mut w, UP, 1);
        let mut rattled = false;
        for _ in 0..40 {
            w.tick(NONE);
            rattled |= state_at(&w, 0, 1).modifier & 0x80 != 0;
        }
        assert!(rattled);
        assert_eq!(state_at(&w, 0, 1).modifier, 0);
    }

    #[test]
    fn a_deep_fall_costs_strength_and_a_deeper_one_his_life() {
        let mut w = room(["====      ", "====      ", "=========="], 3, 0, false);
        run(&mut w, RIGHT, 20);
        settle(&mut w);
        assert_eq!((w.kid.row, w.kid.strength), (2, 2), "two floors");

        // Three floors: off the bottom of the room into one with a floor.
        let mut w = room(["====      ", "====      ", "====      "], 3, 0, false);
        let below = w.stage().block(1, 5, 3).room;
        assert_ne!(below, 0, "level 1 has a room below");
        for t in &mut w.level.rooms[usize::from(below) - 1].tiles {
            (t.kind, t.modifier) = (TileKind::Floor, 0);
        }
        run(&mut w, RIGHT, 60);
        assert_eq!((w.kid.strength, w.kid.frame), (0, 185));
        run(&mut w, NONE, 10);
        assert_eq!(w.kid.frame, 185, "stays dead");
        w.tick(SHIFT);
        assert_eq!(w.kid.strength, 3, "a key starts over");
    }

    #[test]
    fn running_onto_spikes_kills_walking_over_them_does_not() {
        let rows = ["          ", "          ", "====^====="];
        let mut w = room(rows, 0, 2, false);
        run(&mut w, RIGHT, 40);
        assert_eq!((w.kid.strength, w.kid.frame), (0, 177));
        assert_eq!(state_at(&w, 4, 2).modifier, SPIKES_JAMMED);

        let careful = InputState {
            shift: true,
            ..RIGHT
        };
        let mut w = room(rows, 2, 2, false);
        let mut out = false;
        for _ in 0..7 {
            w.tick(careful);
            settle(&mut w);
            out |= state_at(&w, 4, 2).modifier & 0x80 != 0;
        }
        assert!(out && w.kid.col > 4, "{:?}", w.kid);
        assert_eq!(w.kid.strength, 3);
        run(&mut w, NONE, 40);
        assert_eq!(state_at(&w, 4, 2).modifier, 0, "back in");
    }

    #[test]
    fn he_drinks_potions_and_takes_the_sword() {
        let drink = |potion: u8, strength: i32| {
            let mut w = room(["          ", "          ", "====u====="], 2, 2, false);
            w.level.rooms[0].tiles[2 * ROOM_WIDTH + 4].modifier = potion << 5;
            w.kid.strength = strength;
            run(&mut w, SHIFT, 1);
            settle(&mut w);
            assert_eq!(state_at(&w, 4, 2).kind, TileKind::Flask, "out of reach");
            w.kid.x += 14;
            run(&mut w, NONE, 1);
            run(&mut w, SHIFT, 1);
            settle(&mut w);
            assert_eq!(state_at(&w, 4, 2).kind, TileKind::Floor);
            (w.kid.strength, w.kid.max_strength)
        };
        assert_eq!(drink(0, 2), (2, 3), "empty");
        assert_eq!(drink(1, 2), (3, 3), "heals");
        assert_eq!(drink(1, 3), (3, 3), "already full");
        assert_eq!(drink(2, 1), (4, 4), "one more, and all of it");
        assert_eq!(drink(5, 2), (1, 3), "poison");

        let mut w = room(["          ", "          ", "====s====="], 3, 2, false);
        run(&mut w, SHIFT, 1);
        settle(&mut w);
        assert_eq!(state_at(&w, 4, 2).kind, TileKind::Floor);
    }

    #[test]
    fn a_falling_slab_hits_him_and_leaves_rubble() {
        let rows = ["          ", "====~=====", "=========="];
        let mut w = room(rows, 4, 2, false);
        let slab = w.stage().block(1, 4, 1);
        w.disturb_floor(slab, 1);
        for _ in 0..40 {
            w.tick(NONE);
        }
        settle(&mut w);
        assert_eq!(w.kid.strength, 2);
        assert_eq!(state_at(&w, 4, 1).kind, TileKind::Empty);
        assert_eq!(state_at(&w, 4, 2).kind, TileKind::Rubble);
        assert!(w.slabs.is_empty());

        // One knocks out the next, and both go through to the floor.
        let rows = ["====~=====", "====~=====", "=========="];
        let mut w = room(rows, 1, 2, false);
        let slab = w.stage().block(1, 4, 0);
        w.disturb_floor(slab, 1);
        run(&mut w, NONE, 40);
        assert_eq!(w.kid.strength, 3);
        assert_eq!(state_at(&w, 4, 1).kind, TileKind::Empty);
        assert_eq!(state_at(&w, 4, 2).kind, TileKind::Rubble);
    }

    /// Level 1: the plate past the gap in room 6 opens the gate at its left
    /// edge, which lets him through and sinks again.
    #[test]
    fn a_plate_opens_its_gate_for_a_while() {
        let gate = |w: &World| w.level.rooms[7].tiles[9];
        let mut w = load(1);
        assert_eq!((gate(&w).kind, gate(&w).modifier), (TileKind::Gate, 0));
        (w.kid.room, w.kid.row, w.kid.y) = (6, 0, floor_y(0));
        (w.kid.x, w.kid.facing_left) = (58 + 14 + 6, true);
        w.kid.stand_for_test();

        run(&mut w, LEFT, 30);
        assert_eq!(w.kid.room, 6, "the closed gate stops him");
        assert_eq!(gate(&w).modifier, 0);

        settle(&mut w);
        let plate = w.stage().block(6, 2, 0);
        assert_eq!(plate.kind, TileKind::UPressPlate);
        w.press_plate(plate);
        assert!(w.level.plate_timer(plate.state) >= 2, "pressed");
        run(&mut w, NONE, 48);
        assert!(gate(&w).modifier >= GATE_TOP, "open");
        assert_eq!(w.level.plate_timer(plate.state), 1, "popped up");
        run(&mut w, LEFT, 30);
        assert_eq!(w.kid.room, 8, "through the open gate");
        run(&mut w, NONE, 250);
        assert_eq!(gate(&w).modifier, 0, "closed again");
    }

    #[test]
    fn level_1_starts_with_the_gate_slamming_shut() {
        let mut w = load(1);
        let gate = |w: &World| w.level.rooms[4].tiles[9].modifier;
        assert_eq!(gate(&w), GATE_TOP);
        run(&mut w, NONE, 8);
        assert_eq!(gate(&w), 0);
    }

    #[test]
    fn a_slicer_cuts_him_in_half_unless_he_times_it() {
        let mut fates = [0, 0];
        for wait in 0..15 {
            let mut w = room(["          ", "          ", "====x====="], 1, 2, false);
            w.wake_slicers(1, 2);
            run(&mut w, NONE, wait);
            for _ in 0..40 {
                w.tick(if w.kid.col < 7 { RIGHT } else { NONE });
            }
            assert!(w.kid.alive || w.kid.frame == 178, "{:?}", w.kid);
            fates[usize::from(w.kid.alive)] += 1;
        }
        assert!(fates[0] > 0 && fates[1] > 0, "{fates:?}");
    }

    #[test]
    fn open_stairs_lead_to_the_next_level() {
        for (state, next) in [(0, None), (EXIT_TOP, Some(2))] {
            let mut w = room(["          ", "          ", "===[]====="], 3, 2, true);
            w.level.rooms[0].tiles[2 * ROOM_WIDTH + 3].modifier = state;
            w.exit_open = u8::from(state > 0);
            for _ in 0..200 {
                w.tick(UP);
                if w.wanted_level().is_some() {
                    break;
                }
            }
            assert_eq!(w.wanted_level(), next);
        }
    }

    /// Meet a guard with a sword, and walk up to him and strike, or don't.
    #[test]
    fn a_guard_can_be_beaten_and_can_win() {
        for (fights, wins) in [(true, true), (false, false)] {
            let mut w = room(["          ", "          ", "=========="], 2, 2, false);
            w.duel.has_sword = true;
            let mut post = Post::fallen_skeleton(&w.duel);
            (post.prog, post.row) = (1, 2);
            w.posts[0] = Some(post);
            w.enter_room();
            for t in 0..1500 {
                let far = w.foe.as_ref().is_some_and(|f| f.x - w.kid.x > 14);
                w.tick(match (far, t % 6) {
                    (true, 0) if fights => RIGHT,
                    (false, 0..2) if fights => SHIFT,
                    _ => NONE,
                });
                if w.foe.as_ref().is_some_and(|f| !f.alive) || !w.kid.alive {
                    break;
                }
            }
            let beaten = w.foe.as_ref().is_some_and(|f| !f.alive);
            assert_eq!((beaten, w.kid.alive), (wins, wins), "{:?}", w.foe);
        }
    }

    #[test]
    fn the_game_is_lost_after_an_hour() {
        let mut w = room(["          ", "          ", "=========="], 2, 2, false);
        w.progress.ticks = HOUR * MINUTE - 5;
        run(&mut w, NONE, 3);
        assert_eq!(w.mode, Mode::Playing);
        while w.mode == Mode::Playing {
            assert!(w.progress.ticks < HOUR * MINUTE + 5);
            w.tick(NONE);
        }
        assert_eq!(w.mode, Mode::Lost);
    }

    #[test]
    fn a_jump_brings_down_the_loose_ceiling_above_him_only() {
        for (above, hits) in [("    ~     ", true), ("      ~   ", false)] {
            let mut w = room(["          ", above, "=========="], 4, 2, false);
            let col = above.find('~').unwrap();
            run(&mut w, UP, 12);
            run(&mut w, NONE, 60);
            let ceiling = state_at(&w, col, 1).kind;
            assert_eq!(ceiling == TileKind::Empty, hits);
            assert_eq!(state_at(&w, col, 2).kind == TileKind::Rubble, hits);
            assert_eq!(w.kid.strength, if hits { 2 } else { 3 });
        }
    }

    /// A disk on which every song is one note and every picture is black.
    fn with_disk(w: World) -> World {
        let mut song = vec![0; 0x400];
        for n in 0..0x20 {
            (song[n], song[n + 0x68]) = (0xf0 - 2, 0xd0);
        }
        song[0xf0..0xf8].copy_from_slice(&[30 << 2, 0x3f, 1, 0x80, 0, 0, 0, 0]);
        let black = || vec![0; 80 * 192];
        let songs = SongData {
            title: song.clone(),
            game: song.clone(),
            epilogue: song,
        };
        let pictures = Pictures {
            palace: black(),
            presents: black(),
            byline: black(),
            title: black(),
            prologue: black(),
            sum_up: black(),
            epilogue: black(),
        };
        w.with_disk(songs, pictures)
    }

    #[test]
    fn the_game_waits_for_a_song() {
        let flat = || room(["          ", "          ", "=========="], 4, 2, false);
        let mut w = with_disk(flat());
        run(&mut w, NONE, 5);
        w.duel.cue = Some((Song::POTION, 25));
        w.tick(NONE);
        let (first, before) = (w.song().expect("plays").0, w.kid.x);
        run(&mut w, RIGHT, 10);
        assert_eq!(w.kid.x, before, "he waits");
        while w.song().is_some() {
            w.tick(NONE);
        }
        run(&mut w, RIGHT, 10);
        assert_ne!(w.kid.x, before);
        // Not while he moves, and forgotten when it takes too long.
        w.duel.cue = Some((Song::POTION, 3));
        run(&mut w, RIGHT, 2);
        assert!(w.song().is_none());
        w.duel.cue = Some((Song::POTION, 25));
        w.mute_music(true);
        run(&mut w, NONE, 40);
        assert_eq!((w.song().is_none(), w.duel.cue), (true, None));
        w.mute_music(false);
        w.duel.cue = Some((Song::POTION, 25));
        run(&mut w, NONE, 2);
        assert_eq!(w.song().expect("the next one").0, first + 1);
    }

    #[test]
    fn the_opening_runs_through_to_the_demo() {
        let mut w = with_disk(load(1));
        w.show_title();
        let mut songs = 0;
        while w.wanted_level().is_none() {
            assert!(w.frame < 5000);
            w.tick(NONE);
            songs = w.songs_begun;
        }
        // No princess here, as she has no pictures in this test.
        assert_eq!((w.wanted_level(), songs), (Some(0), 4));

        w.finish(Mode::Won, Scene::Won);
        w.slides = Some(Slides::new(Slides::EPILOGUE));
        run(&mut w, NONE, 1000);
        assert_eq!((w.mode, w.songs_begun), (Mode::Won, 6));
        assert_eq!(w.render(RenderMode::NtscColor).unwrap().width, 560);
    }

    #[test]
    fn a_saved_game_goes_on_at_the_start_of_its_level() {
        let go = |w: &mut World| {
            let number = w.wanted_level().expect("a level to load");
            w.enter(number, load(number).level, load(number).tables, None);
        };
        let mut w = load(2);
        assert_eq!(w.save(), None, "too early");
        w.kid.max_strength = 5;
        w.skip_level();
        go(&mut w);
        // Skipping costs him all but a quarter of an hour.
        assert_eq!((w.number, w.minutes_left()), (3, 16));
        run(&mut w, NONE, 100);
        let saved = w.save().expect("level 3 can be saved");
        assert_eq!(SavedGame::from_bytes(&saved.to_bytes()), Some(saved));
        assert_eq!(SavedGame::from_bytes(&[0xff; 7]), None);
        assert_eq!(SavedGame::from_bytes(&[]), None);

        let mut w = load(0);
        w.show_title();
        w.resume(saved);
        go(&mut w);
        assert_eq!((w.number, w.mode, w.kid.strength), (3, Mode::Playing, 5));
        assert_eq!(w.save(), Some(saved));
    }

    #[test]
    fn the_demo_ends_and_a_key_starts_the_game() {
        let mut w = load(0);
        w.mode = Mode::Title;
        for _ in 0..600 {
            w.tick(NONE);
            if w.wanted_level().is_some() {
                break;
            }
        }
        assert_eq!((w.mode, w.wanted_level()), (Mode::Title, Some(0)));
        let mut w = load(0);
        w.mode = Mode::Title;
        run(&mut w, NONE, 20);
        w.tick(SHIFT);
        assert_eq!((w.mode, w.wanted_level()), (Mode::Playing, Some(1)));
    }

    #[test]
    fn rattling_ceilings_fall_on_level_13_only() {
        for (number, kind) in [(12, TileKind::LooseFloor), (13, TileKind::Empty)] {
            let mut w = room(["      ~   ", "          ", "=========="], 2, 2, false);
            w.number = number;
            let ceiling = w.stage().block(1, 6, 0);
            w.disturb_floor(ceiling, 0x80);
            run(&mut w, NONE, 160);
            assert_eq!(state_at(&w, 6, 0).kind, kind, "level {number}");
        }
    }

    fn state_at(w: &World, col: usize, row: usize) -> Tile {
        w.level.rooms[0].tiles[row * ROOM_WIDTH + col]
    }

    fn settle_or_fall(w: &mut World) {
        for _ in 0..40 {
            w.tick(NONE);
        }
        settle(w);
    }

    /// Play every level with random keys: he must never end up standing
    /// inside a wall, or anywhere without a floor.
    #[test]
    fn he_never_comes_to_rest_inside_a_wall() {
        let mut seed = 1u32;
        let mut random = move |n: u32| {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            (seed >> 16) % n
        };
        for level in 0..=14 {
            let mut w = load(level);
            for _ in 0..400 {
                let (x, y) = (random(3), random(5));
                let input = InputState {
                    left: x == 1,
                    right: x == 2,
                    up: y < 2,
                    down: y == 2,
                    shift: random(3) == 0,
                };
                for _ in 0..=random(12) {
                    w.tick(input);
                    let k = &w.kid;
                    assert!(k.row <= 4, "level {level}: {k:?}");
                    if standing(&w) && k.room != 0 {
                        assert_ne!(feet_tile(&w), TileKind::Block, "level {level}: {k:?}");
                        assert_eq!(k.y, floor_y(k.row), "level {level}: {k:?}");
                    }
                }
            }
        }
    }

    /// Keys as written in `playthroughs.txt`, like `RS12`, and their ticks.
    fn keys(step: &str) -> (InputState, usize) {
        let digits = step.trim_start_matches(|c: char| c.is_ascii_uppercase());
        let held = |key| step.contains(key);
        let input = InputState {
            left: held('L'),
            right: held('R'),
            up: held('U'),
            down: held('D'),
            shift: held('S'),
        };
        (input, digits.parse().expect("ticks"))
    }

    /// Play a line of `playthroughs.txt`; the level and how it ends.
    fn replay(line: &str) -> (u8, World) {
        let (level, steps) = line.split_once(": ").expect("level: keys");
        let level = level.parse().expect("level number");
        let mut w = load(level);
        for (input, ticks) in steps.split(' ').map(keys) {
            run(&mut w, input, ticks);
        }
        (level, w)
    }

    fn won(w: &World) -> bool {
        w.mode == Mode::Won || w.wanted == Some(w.number + 1)
    }

    /// If a change breaks a run on purpose, `task playthroughs` finds another.
    #[test]
    fn every_level_can_be_won() {
        let runs = include_str!("world/playthroughs.txt");
        let runs = runs.lines().filter(|line| !line.starts_with('#'));
        let mut levels = Vec::new();
        for (level, w) in runs.map(replay) {
            assert!(won(&w), "level {level}: {:?}", w.kid);
            levels.push(level);
        }
        assert_eq!(levels, Vec::from_iter(1..=14));
    }

    /// Put him onto each trap of the game, also those in rooms no way leads to.
    #[test]
    fn every_trap_can_kill() {
        let mut traps = 0;
        for level in 1..=14 {
            let start = load(level);
            for (r, room) in start.level.rooms.iter().enumerate().take(24) {
                for (i, tile) in room.tiles.iter().enumerate() {
                    let fatal_frame = match tile.kind {
                        TileKind::Spikes => 177,
                        TileKind::Slicer => 178,
                        _ => continue,
                    };
                    let (col, row) = ((i % ROOM_WIDTH) as i32, (i / ROOM_WIDTH) as i32);
                    let mut w = load(level);
                    w.foe = None;
                    w.posts.fill(None);
                    w.kid.room = r as u8 + 1;
                    w.kid.x = 58 + 14 * col + 15;
                    (w.kid.row, w.kid.y) = (row, floor_y(row));
                    w.kid.facing_left = false;
                    w.kid.stand_for_test();
                    w.enter_room();
                    if tile.kind == TileKind::Spikes {
                        // Onto them from a little above.
                        w.kid.y -= 30;
                        w.kid.play("freefall");
                    }
                    run(&mut w, NONE, 40);
                    assert_eq!(
                        (w.kid.alive, w.kid.frame),
                        (false, fatal_frame),
                        "level {level} room {} tile {i}: {:?}",
                        r + 1,
                        w.kid
                    );
                    traps += 1;
                }
            }
        }
        assert_eq!(traps, 159);
    }

    #[test]
    fn letters_are_the_dots_of_the_message() {
        let mut w = load(1);
        w.message = None;
        assert!(w.letters().is_none());
        w.message = Some((Notice::Time, 5));
        let letters = w.letters().expect("a message");
        let frame = w.render(RenderMode::Monochrome).expect("renders");
        assert_eq!(letters.len() * 4, frame.pixels.len());
        let mut lit = 0;
        for (letter, pixel) in letters.iter().zip(frame.pixels.chunks_exact(4)) {
            if let Some(letter) = letter {
                assert_eq!(*letter, pixel[0] > 0);
                lit += u32::from(*letter);
            }
        }
        assert!(lit > 100, "{lit}");
        // On its head with the rest of the picture.
        w.kid.upside_down = true;
        let turned = w.letters().expect("a message");
        assert_eq!(turned[..280], letters[191 * 280..]);
    }

    #[test]
    fn render_draws_him_into_a_full_frame() {
        let mut w = room(["          ", "          ", "=========="], 4, 2, false);
        let with = w.render(RenderMode::Monochrome).expect("renders");
        assert_eq!((with.width, with.height), (280, 192));
        w.chtabs.clear();
        assert_ne!(
            with.pixels,
            w.render(RenderMode::Monochrome).unwrap().pixels
        );
    }
}
