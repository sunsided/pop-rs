//! The scenes in the princess's room: before the game, between some of the
//! levels, and at the end (`SUBS.S PLAYCUT`).
//!
//! The songs are not in the vendored sources, so the scenes wait as long as
//! the original does with its music switched off.

// Everything on the 280x192 screen is small and range-checked before casting.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use pop_assets::bgdata::{ROOM_HEIGHT_PX, ROOM_WIDTH_BYTES};
use pop_assets::draz::image_table::{Image, ImageTable};
use pop_assets::hires::{self, Frame, RenderMode};
use pop_assets::sprite;

use crate::actor::{Actor, Who};
use crate::sound::Sound;

/// What the scenes are drawn with.
pub struct StoryArt {
    /// Her empty room, scan-lines from the top down.
    pub room: Vec<u8>,
    /// `IMG.CHTAB6.A` and `.B`: who and what is in it, on either disk side.
    pub cast: [ImageTable; 2],
}

/// `chtable6` images, counted from 1.
const POST: usize = 0x0c;
const STARS: [(usize, i32); 4] = [(0x2a, 0x62), (0x2b, 0x65), (0x2b, 0x6d), (0x2a, 0x72)];
const GLASS: [usize; 9] = [0x15, 0x0d, 0x0e, 0x0f, 0x10, 0x11, 0x12, 0x13, 0x14];
const SAND: [usize; 3] = [0x16, 0x17, 0x18];
const FLAMES: [usize; 18] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 3, 5, 7, 1, 4, 9, 2, 8, 6];
/// Blackens what is behind her head while she lies down.
const LYING_MASK: usize = 0x2c;
/// The frame she lies in.
const LYING: u8 = 19;
/// Pixels from the left of the two torches (`ptorchx`, `ptorchoff`).
const TORCHES: [i32; 2] = [13 * 7, 25 * 7 + 6];
/// Bottom line of the hourglass, and its left pixel.
const GLASS_AT: (i32, i32) = (19 * 7, 151);
/// `floorY`.
const FLOOR: i32 = 151;

/// One instruction to the scene.
#[derive(Clone, Copy)]
enum Cue {
    /// Let this many ticks pass.
    Play(u8),
    /// She takes her place: x, height above [`FLOOR`], facing left, doing.
    Princess(i32, i32, bool, &'static str),
    /// The other one does.
    Other(Who, i32, i32, &'static str),
    /// She, or the other one, goes on with this.
    She(&'static str),
    Do(&'static str),
    /// The other one is gone.
    Leave,
    /// The hourglass stands there: so full, or as the time left says.
    Glass(usize),
    GlassNow,
    /// Its sand runs.
    Sand,
    Flash,
}
use Cue::{Do, Flash, Glass, GlassNow, Leave, Other, Play, Princess, Sand, She};

/// The vizier starts the hourglass.
const PROLOGUE: &[Cue] = &[
    Other(Who::Vizier, 197, 0, "Vstand"),
    Princess(120, 0, true, "Pstand"),
    Play(15),
    She("Palert"),
    Play(14),
    Do("Vwalk"),
    Play(6),
    Do("Vstop"),
    Play(20),
    Do("Vwalk"),
    Play(30),
    Do("Vstop"),
    Play(29),
    Do("Vraise"),
    Play(1),
    She("Pback"),
    Play(13),
    Glass(0),
    Flash,
    Play(5),
    Sand,
    Play(8),
    Do("Vexit"),
    Play(17),
    Glass(1),
    Play(12),
    She("Pslump"),
    Play(48),
];
const WAITING: &[Cue] = &[GlassNow, Sand, Princess(120, 0, false, "Pstand"), Play(52)];
const LYING_DOWN: &[Cue] = &[GlassNow, Sand, Princess(89, 0, true, "Plie"), Play(52)];
const MOUSE_RETURNS: &[Cue] = &[
    GlassNow,
    Sand,
    Princess(142, -3, false, "Pstand"),
    Other(Who::Mouse, 199, -1, "Mscurry"),
    Play(5),
    She("Pcrouch"),
    Play(9),
    Do("Mraise"),
    Play(58),
];
const LITTLE_TIME: &[Cue] = &[
    GlassNow,
    Sand,
    Princess(160, 0, true, "Pstand"),
    Play(52),
    She("Palert"),
    Play(32),
];
const MOUSE_LEAVES: &[Cue] = &[
    GlassNow,
    Sand,
    Princess(130, -3, true, "Pstroke"),
    Other(Who::Mouse, 144, -1, "Mstop"),
    Play(20),
    Do("Mleave"),
    Play(20),
    She("Prise"),
    Play(20),
    Leave,
    Play(50),
];
const TOO_LATE: &[Cue] = &[Glass(8), Sand, Play(102)];
const TOGETHER: &[Cue] = &[
    Princess(136, 2, true, "Pwaiting"),
    Play(8),
    Other(Who::Kid, 198, 2, "startrun"),
    Play(8),
    She("Pembrace"),
    Play(5),
    Do("runstop"),
    Play(2),
    Leave,
    Play(9),
    Other(Who::Mouse, 199, 2, "Mscurry"),
    Play(12),
    Do("Mclimb"),
    Play(30),
];

/// Which scene.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Scene {
    /// Before the game.
    Prologue,
    /// On the way to this level.
    Before(u8),
    /// The hour is over.
    Lost,
    /// He made it.
    Won,
}

/// A scene as it is played.
pub(crate) struct Story {
    scene: Scene,
    cues: std::slice::Iter<'static, Cue>,
    /// Ticks until the next cue.
    wait: u8,
    princess: Option<Actor>,
    other: Option<Actor>,
    /// State of the hourglass now, and as the time left would have it.
    glass: Option<usize>,
    time: usize,
    /// Which picture of the running sand, if it runs.
    sand: Option<usize>,
    /// Ticks the four stars still twinkle for, and what the torches show.
    stars: [u8; 4],
    flames: [usize; 2],
    flash: u8,
    seed: u8,
}

impl Story {
    /// `None` if there is no scene; `minutes` are left.
    pub fn new(scene: Scene, minutes: u16) -> Option<Self> {
        // `getglass`.
        let time = match minutes {
            0..=5 => 7,
            6..=10 => 6,
            11..=20 => 5,
            21..=40 => 4,
            _ => 3,
        };
        let cues = match scene {
            Scene::Prologue => PROLOGUE,
            Scene::Before(4) => LYING_DOWN,
            Scene::Before(8) => MOUSE_LEAVES,
            Scene::Before(9) => MOUSE_RETURNS,
            Scene::Before(12) if time == 7 => LITTLE_TIME,
            Scene::Before(2 | 6 | 12) => WAITING,
            Scene::Before(_) => return None,
            Scene::Lost => TOO_LATE,
            Scene::Won => TOGETHER,
        };
        Some(Self {
            scene,
            cues: cues.iter(),
            wait: 0,
            princess: None,
            other: None,
            glass: None,
            time,
            sand: None,
            stars: [0; 4],
            flames: [1, 6],
            flash: 0,
            seed: minutes as u8,
        })
    }

    pub fn scene(&self) -> Scene {
        self.scene
    }

    /// Advance one tick; `false` once it is over.
    pub fn tick(&mut self, sounds: &mut Vec<Sound>) -> bool {
        self.flash = self.flash.saturating_sub(1);
        while self.wait == 0 {
            let Some(&cue) = self.cues.next() else {
                return false;
            };
            self.follow(cue);
        }
        self.wait -= 1;
        for who in [&mut self.other, &mut self.princess].into_iter().flatten() {
            who.act_out(sounds);
        }
        self.burn();
        true
    }

    fn follow(&mut self, cue: Cue) {
        match cue {
            Play(ticks) => self.wait = ticks,
            Princess(x, up, left, does) => {
                self.princess = Some(Actor::on_stage(Who::Princess, x, FLOOR - up, left, does));
            }
            Other(who, x, up, does) => {
                self.other = Some(Actor::on_stage(who, x, FLOOR - up, true, does));
            }
            She(does) => self.princess.iter_mut().for_each(|p| p.play(does)),
            Do(does) => self.other.iter_mut().for_each(|o| o.play(does)),
            Leave => self.other = None,
            Glass(state) => self.glass = Some(state),
            GlassNow => self.glass = Some(self.time),
            Sand => self.sand = Some(0),
            Flash => self.flash = 5,
        }
    }

    /// The torches burn, the sand runs, a star may twinkle.
    fn burn(&mut self) {
        for i in 0..self.flames.len() {
            let next = usize::from(self.random());
            let now = self.flames[i];
            self.flames[i] = if next == now || next >= FLAMES.len() {
                (now + 1) % FLAMES.len()
            } else {
                next
            };
        }
        self.sand = self.sand.map(|s| (s + 1) % SAND.len());
        for star in &mut self.stars {
            *star = star.saturating_sub(1);
        }
        if self.random() < 10 {
            let ticks = 5 + (self.random() & 3);
            let star = usize::from(self.random() >> 4 & 3);
            self.stars[star] = ticks;
        }
    }

    fn random(&mut self) -> u8 {
        self.seed = self.seed.wrapping_mul(5).wrapping_add(23);
        self.seed
    }

    /// Draw it (`DoFast`). `chtabs` are those the level uses.
    pub fn render(
        &self,
        art: &StoryArt,
        chtabs: &[Option<ImageTable>],
        mode: RenderMode,
    ) -> Option<Frame> {
        let first_side = matches!(self.scene, Scene::Prologue | Scene::Before(2));
        let cast = &art.cast[usize::from(!first_side)];
        let image = |n: usize| cast.images.get(n - 1);
        let mut screen = art.room.clone();
        let mut lay = |n: usize, (x, bottom): (i32, i32), how| {
            if let Some(image) = image(n) {
                lay(&mut screen, image, x, bottom, how);
            }
        };
        if let Some(state) = self.glass {
            lay(GLASS[state], GLASS_AT, How::Over);
        }
        for (x, flame) in TORCHES.into_iter().zip(self.flames) {
            lay(FLAMES[flame], (x, 113), How::Over);
        }
        for ((star, y), ticks) in STARS.into_iter().zip(self.stars) {
            if ticks > 0 {
                lay(star, (2 * 7, y), How::Flip);
            }
        }
        if let Some(p) = self.princess.as_ref().filter(|p| p.frame == LYING) {
            let (x, bottom) = p.place();
            lay(LYING_MASK, (x.div_euclid(7) * 7, bottom - 4), How::Mask);
        }
        for who in [&self.other, &self.princess].into_iter().flatten() {
            if let Some(cel) = who.cel(cast, chtabs) {
                sprite::draw_character(&mut screen, usize::from(ROOM_WIDTH_BYTES), &cel);
            }
        }
        let mut front = |n: usize, at: (i32, i32), how| {
            if let Some(image) = image(n) {
                self::lay(&mut screen, image, at.0, at.1, how);
            }
        };
        front(POST, (31 * 7, 152), How::Add);
        // Only as far down as the heap of sand leaves room.
        if let (Some(state), Some(sand)) = (self.glass.filter(|g| *g < 8), self.sand) {
            let at = (GLASS_AT.0 + 7, GLASS_AT.1 - 2);
            front(SAND[sand], at, How::Above(GLASS_AT.1 - state as i32));
        }
        let mut frame =
            hires::render_linear_topdown(&screen, ROOM_WIDTH_BYTES, ROOM_HEIGHT_PX, mode)?;
        if self.flash > 0 {
            for px in frame.pixels.chunks_exact_mut(4) {
                if px[..3] == [0, 0, 0] {
                    px[..3].copy_from_slice(&[0xff; 3]);
                }
            }
        }
        Some(frame)
    }
}

/// How an image is put on the screen (`OPACITY`).
#[derive(Clone, Copy)]
enum How {
    Over,
    /// The same, for the lines above this one.
    Above(i32),
    Add,
    Mask,
    Flip,
}

/// Put `image` with its bottom left corner at `(x, bottom)`.
fn lay(screen: &mut [u8], image: &Image, x: i32, bottom: i32, how: How) {
    let width = i32::from(image.width_bytes);
    if width == 0 {
        return;
    }
    let rows = image.bitmap.chunks_exact(width as usize);
    for (row, y) in rows.zip((0..=bottom).rev()) {
        if matches!(how, How::Above(cut) if y >= cut) {
            continue;
        }
        for (px, i) in (x..).zip(0..7 * width) {
            let column = px.div_euclid(7);
            if !(0..i32::from(ROOM_WIDTH_BYTES)).contains(&column) {
                continue;
            }
            let from = row[(i / 7) as usize];
            let bit = 1 << px.rem_euclid(7);
            let lit = from >> (i % 7) & 1 == 1;
            let to = &mut screen[(y * i32::from(ROOM_WIDTH_BYTES) + column) as usize];
            match how {
                // The top bit picks the colours.
                How::Over | How::Above(_) => {
                    *to = (*to & !bit & 0x7f) | (from & 0x80) | if lit { bit } else { 0 };
                }
                How::Add if lit => *to |= bit,
                How::Mask if !lit => *to &= !bit,
                How::Flip if lit => *to ^= bit,
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_scene_plays_to_its_end() {
        let between = (1..=14).map(Scene::Before);
        let scenes = between.chain([Scene::Prologue, Scene::Lost, Scene::Won]);
        let mut played = 0;
        for scene in scenes {
            for minutes in [60, 1] {
                let Some(mut story) = Story::new(scene, minutes) else {
                    continue;
                };
                let ticks = (0..1000)
                    .take_while(|_| story.tick(&mut Vec::new()))
                    .count();
                assert!((50..400).contains(&ticks), "{scene:?}: {ticks}");
                played += 1;
            }
        }
        assert_eq!(played, 18);
    }
}
