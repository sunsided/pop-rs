//! The music (`MSYS.S`, Kyle Freeman's Music System II): up to two voices,
//! each a train of short pulses on the Apple II speaker.
//!
//! The songs themselves are not in the vendored sources, only on the game's
//! disk ([`pop_assets::disk`]).

use pop_assets::disk::SongData;

use crate::sound;

/// A set of songs: 1 KB as the game keeps it at `$d000`.
pub struct Songs(Vec<u8>);

/// All the songs of the game.
pub(crate) struct Songbook {
    title: Songs,
    game: Songs,
    epilogue: Songs,
}

/// A song, by its number in one of the sets (`SOUNDNAMES.S`, `MASTER.S`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Song {
    Title(u8),
    Game(u8),
    Epilogue(u8),
}

impl Song {
    pub const ACCIDENT: Self = Self::Game(1);
    pub const HEROIC: Self = Self::Game(2);
    pub const DANGER: Self = Self::Game(3);
    pub const SWORD: Self = Self::Game(4);
    pub const REJOIN: Self = Self::Game(5);
    pub const SHADOW: Self = Self::Game(6);
    pub const VICTORY: Self = Self::Game(7);
    pub const STAIRS: Self = Self::Game(8);
    pub const UPSTAIRS: Self = Self::Game(9);
    pub const JAFFAR: Self = Self::Game(10);
    pub const POTION: Self = Self::Game(11);
    pub const SHORT_POTION: Self = Self::Game(12);
    pub const TIMER: Self = Self::Game(13);
    pub const TRAGIC: Self = Self::Game(14);
    pub const EMBRACE: Self = Self::Game(15);
    pub const HEARTBEAT: Self = Self::Game(16);

    pub const PRESENTS: Self = Self::Title(1);
    pub const BYLINE: Self = Self::Title(2);
    pub const TITLE: Self = Self::Title(3);
    pub const PROLOGUE: Self = Self::Title(4);
    pub const SUM_UP: Self = Self::Title(5);
    pub const PRINCESS: Self = Self::Title(7);
    pub const SQUEAK: Self = Self::Title(8);
    pub const VIZIER: Self = Self::Title(9);
    pub const BUILDUP: Self = Self::Title(10);
    pub const MAGIC: Self = Self::Title(11);
    pub const START_TIMER: Self = Self::Title(12);

    pub const EPILOGUE: Self = Self::Epilogue(1);
    pub const CURTAIN: Self = Self::Epilogue(2);
}

impl Songbook {
    pub fn new(data: SongData) -> Self {
        Self {
            title: Songs::new(data.title),
            game: Songs::new(data.game),
            epilogue: Songs::new(data.epilogue),
        }
    }

    pub fn clicks(&self, song: Song) -> Vec<u32> {
        match song {
            Song::Title(n) => self.title.clicks(n),
            Song::Game(n) => self.game.clicks(n),
            Song::Epilogue(n) => self.epilogue.clicks(n),
        }
    }
}

/// Where in memory the songs expect to be.
const BASE: u16 = 0xd000;
/// Offset of the high bytes of the songs' addresses.
const HIGH_BYTES: u16 = 0x68;
/// Longest a song may take, in clock cycles: two minutes. Bad data could go on
/// for ever.
const LONGEST: u64 = 120 * sound::CLOCK as u64;
/// Commands in a row without a note, by the same token.
const MOST_COMMANDS: usize = 1000;
/// Clock cycles from one stretch of a note to the next, about.
const BETWEEN: u32 = 170;

/// One voice: its place in the song and the note it plays.
#[derive(Default)]
struct Voice {
    at: u16,
    /// Where to go on after a repeated passage.
    back: Option<u16>,
    transpose: u8,
    /// Index into [`VOICES`], and the place in it.
    timbre: usize,
    pulse: usize,
    /// What is done to the loudness, 1 to 8; 0 is nothing.
    effect: u8,
    /// Index into [`NOTES`]; 0 is a rest.
    note: u8,
    /// Two octaves lower than the table says.
    low: bool,
    ticks: u8,
    loudness: u8,
    envelope: usize,
    env_at: usize,
}

/// What a voice comes to next.
enum Next {
    Note,
    /// It is over (`0,0`).
    End,
    /// Go to song `n`, once this one is over.
    Song(u8),
    /// The second voice starts here; the first goes on that many bytes on.
    Second(u16),
}

impl Songs {
    /// From the bytes on the disk.
    #[must_use]
    pub fn new(data: Vec<u8>) -> Self {
        Self(data)
    }

    fn byte(&self, at: u16) -> u8 {
        let i = usize::from(at.wrapping_sub(BASE));
        self.0.get(i).copied().unwrap_or(0)
    }

    /// Song `number` as the clock cycles from one click of the speaker to the
    /// next.
    #[must_use]
    pub fn clicks(&self, number: u8) -> Vec<u32> {
        let (mut clicks, mut quiet, mut total) = (Vec::new(), 0, 0u64);
        let start = |song: u8| Voice {
            at: u16::from_le_bytes([
                self.byte(BASE + u16::from(song)),
                self.byte(BASE + HIGH_BYTES + u16::from(song)),
            ]),
            ..Voice::default()
        };
        let mut song = number;
        let (mut first, mut second) = (start(song), Voice::default());
        // Whether there is a second voice, and whether it sang last.
        let (mut duet, mut sang_second) = (false, false);
        let mut commands = 0;
        while total < LONGEST {
            if first.ticks == 0 {
                match self.next(&mut first, false) {
                    Next::Note => {
                        commands = 0;
                        continue;
                    }
                    Next::Song(next) => song = next,
                    Next::End if song == 0 => break,
                    Next::End => {
                        (first, second, duet) = (start(song), Voice::default(), false);
                    }
                    Next::Second(skip) => {
                        second.at = first.at;
                        first.at = first.at.wrapping_add(skip);
                        duet = matches!(self.next(&mut second, true), Next::Note);
                        sang_second = false;
                    }
                }
                commands += 1;
                if commands > MOST_COMMANDS {
                    break;
                }
                continue;
            }
            sang_second = duet && !sang_second;
            if sang_second {
                second.sing(&mut clicks, &mut quiet, &mut total);
                duet = second.ticks > 0 || matches!(self.next(&mut second, true), Next::Note);
            } else {
                first.sing(&mut clicks, &mut quiet, &mut total);
            }
        }
        clicks.push(quiet);
        clicks
    }

    /// Read on to the next note, or to something that concerns the whole song
    /// (`NEWNOTE`, `MMNNOTE`).
    fn next(&self, v: &mut Voice, second: bool) -> Next {
        for _ in 0..MOST_COMMANDS {
            v.at = v.at.wrapping_add(2);
            let (x, y) = (self.byte(v.at), self.byte(v.at.wrapping_add(1)));
            (v.env_at, v.pulse, v.low) = (0, 0, false);
            let jump = 2 * u16::from(x);
            match (x, y, y >> 6) {
                (0, 0, _) => return Next::End,
                (0xfe, 0, _) => v.at = v.back.take().unwrap_or(v.at),
                // Sets a flag for whoever listens in; nobody does.
                (0xfd, 0, _) if !second => {}
                (0xff, 0, _) => {
                    // A rest of 255 stretches; the loudness stays.
                    (v.note, v.ticks) = (0, 0xff);
                    return Next::Note;
                }
                (1..=8, 0, _) => v.effect = x,
                (_, 0, _) => {
                    let timbre = x - 9;
                    v.timbre = usize::from(timbre % 32);
                    v.transpose = TRANSPOSE[v.timbre] + if timbre < 32 { 0 } else { 12 };
                }
                (_, _, top) if y % 64 == 0 => match top {
                    3 => {
                        if let Some(back) = v.back.take() {
                            v.at = back;
                        } else {
                            v.back = Some(v.at);
                            // The second voice cannot go back that far.
                            if !(second && x >= 0x80) {
                                v.at = v.at.wrapping_sub(jump);
                            }
                        }
                    }
                    2 if !second && (x == 0 || x > 0x80) => {} // on a signal nobody gives
                    2 if !second => return Next::Song(x - 1),
                    1 if !second => return Next::Second(jump),
                    _ => {}
                },
                _ => {
                    v.note = match x >> 2 {
                        0 => 0,
                        note => note.wrapping_add(v.transpose),
                    };
                    v.low = v.note > 0 && v.note < 25;
                    v.ticks = y & 0x3f;
                    v.envelope = usize::from(y >> 6 << 2 | x & 3);
                    v.loudness = LOUDNESS[v.envelope];
                    return Next::Note;
                }
            }
        }
        Next::End
    }
}

impl Voice {
    /// One stretch of the note (`MPLAY`, `MMPLAY`): some rounds of pulses.
    /// `quiet` is how long the speaker has been still.
    fn sing(&mut self, clicks: &mut Vec<u32>, quiet: &mut u32, total: &mut u64) {
        self.shape();
        if self.timbre == 0 {
            self.pulse = 0;
        }
        let loud = self.loudness;
        // Pulse widths by the numbers in the timbre, less one.
        let half = loud >> 1;
        let widths = match self.note {
            0 => [0; 5],
            _ => [
                0,
                half.wrapping_add(1),
                loud.wrapping_add(1),
                half.wrapping_add(loud).wrapping_add(1),
                loud.wrapping_mul(2).wrapping_add(1),
            ],
        };
        let last = NOTES.len() - 1;
        let pitch = NOTES[usize::from(self.note).min(last)];
        let rounds = ROUNDS[usize::from(self.note).min(last)];
        let timbre = VOICES[self.timbre];
        *quiet += BETWEEN;
        *total += u64::from(BETWEEN);
        for _ in 0..rounds {
            let mut before = 0;
            let mut step = timbre.get(self.pulse).copied().unwrap_or(0x80);
            if step >= 0x80 {
                before = 15;
                self.pulse = usize::from(step & 0x7f);
                step = timbre.get(self.pulse).copied().unwrap_or(1);
            }
            self.pulse += 1;
            let width = widths.get(usize::from(step) - 1).copied().unwrap_or(0);
            // The wait makes up for the width, so the pitch stays. The numbers
            // are the clock cycles the instructions take.
            let wait = match pitch.wrapping_sub(width) {
                0 => 256,
                n => u32::from(n),
            };
            let repeats = if self.low { 7 } else { 1 };
            before += 30 + 5 * wait - 1 + 2 + repeats * (5 * u32::from(pitch) + 9) - 1 + 3;
            let after = if width > 0 {
                let pulse = 5 * u32::from(width) - 1 + 4;
                clicks.extend([*quiet + before + 2 + 4, pulse]);
                *quiet = 0;
                *total += u64::from(pulse + 2 + 4);
                5
            } else {
                3 + 5
            };
            *quiet += if width > 0 { after } else { before + after };
            *total += u64::from(before + after);
        }
        self.ticks = self.ticks.wrapping_sub(1);
    }

    /// Let the loudness follow the envelope.
    fn shape(&mut self) {
        const HOLD: u8 = 0x7f;
        let envelope = |at: usize| ENVELOPES[self.envelope].get(at).copied().unwrap_or(0xff);
        let mut value = envelope(self.env_at);
        while value == HOLD {
            if self.env_at < usize::from(self.ticks) {
                return;
            }
            self.env_at += 1;
            value = envelope(self.env_at);
        }
        if value >= 0x80 {
            return;
        }
        self.loudness = match self.effect {
            1 => value >> 2,
            2 => value >> 1,
            4 => value << 1,
            5 => value << 2,
            6 => value ^ 0x0f,
            7 => value + 7,
            8 if value != 0 => return,
            _ => value,
        };
        self.env_at += 1;
    }
}

/// Length of the wait that makes the pitch (`NOTE`).
const NOTES: [u8; 76] = [
    122, 254, 238, 226, 214, 202, 190, 178, 170, 158, 150, 142, 134, 126, 118, 112, 106, 100, 94,
    88, 84, 78, 74, 70, 66, 250, 234, 222, 210, 198, 186, 174, 166, 154, 146, 138, 130, 122, 114,
    108, 102, 96, 90, 84, 80, 74, 70, 66, 62, 58, 54, 51, 48, 45, 42, 39, 37, 34, 32, 30, 28, 26,
    24, 22, 21, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9,
];
/// Rounds in one stretch, which makes all of them last about as long (`LENGTH`).
const ROUNDS: [u8; 76] = [
    28, 4, 4, 4, 4, 4, 5, 5, 5, 6, 6, 6, 7, 7, 8, 8, 8, 9, 9, 10, 11, 11, 12, 13, 13, 14, 15, 16,
    17, 18, 19, 20, 21, 23, 24, 25, 27, 28, 30, 32, 34, 36, 38, 40, 42, 45, 48, 50, 53, 57, 60, 64,
    67, 71, 76, 81, 84, 91, 95, 101, 107, 113, 121, 125, 134, 139, 151, 158, 165, 181, 191, 201,
    213, 227, 242, 255,
];
/// Where the loudness starts, by envelope (`AMPTBL`).
const LOUDNESS: [u8; 16] = [1, 2, 3, 4, 5, 7, 9, 11, 14, 17, 21, 26, 32, 39, 47, 56];
/// Semitones up, by timbre (`HTPTBL`).
const TRANSPOSE: [u8; 32] = [
    0, 24, 19, 16, 12, 22, 7, 24, 16, 22, 35, 0, 0, 26, 19, 16, 24, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0,
];
/// Loudness from stretch to stretch; `$7f` holds it to the end of the note,
/// `$ff` from then on (`MV0` to `MV15`).
const ENVELOPES: [&[u8]; 16] = [
    &[14, 1, 0, 255],
    &[14, 4, 2, 1, 0, 255],
    &[14, 8, 6, 4, 2, 1, 0, 255],
    &[14, 10, 8, 6, 5, 4, 3, 2, 1, 1, 0, 255],
    &[
        14, 10, 8, 7, 6, 5, 4, 4, 3, 3, 127, 2, 2, 2, 2, 1, 1, 1, 1, 1, 0, 255,
    ],
    &[1, 11, 13, 255],
    &[0, 1, 3, 5, 11, 13, 255],
    &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 255],
    &[1, 14, 127, 2, 0, 255],
    &[1, 4, 14, 127, 4, 1, 0, 255],
    &[1, 3, 6, 9, 14, 127, 9, 6, 3, 1, 0, 255],
    &[
        14, 6, 11, 4, 8, 3, 6, 2, 5, 1, 5, 1, 4, 0, 3, 0, 2, 0, 2, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0,
        255,
    ],
    &[
        1, 4, 14, 4, 13, 4, 12, 4, 11, 4, 11, 4, 11, 4, 11, 4, 11, 4, 11, 4, 11, 4, 11, 4, 11, 4,
        11, 4, 255,
    ],
    &[4, 14, 8, 127, 4, 1, 0, 255],
    &[
        14, 2, 8, 127, 4, 1, 0, 255, 11, 3, 10, 3, 9, 3, 8, 3, 7, 3, 6, 3, 5, 3, 4, 3, 4, 3, 255,
    ],
    &[
        1, 3, 11, 3, 1, 3, 11, 3, 1, 3, 11, 3, 1, 3, 11, 3, 1, 3, 11, 3, 1, 3, 11, 3, 1, 3, 11, 3,
        1, 3, 11, 2, 1, 2, 4, 1, 255,
    ],
];
/// Pulse widths from round to round; `$80` and up leads back to a place in it
/// (`HM1` to `HM32`).
const VOICES: [&[u8]; 32] = [
    &[1, 3, 128],
    &[
        3, 1, 1, 1, 1, 1, 1, 2, 2, 1, 1, 1, 1, 1, 2, 1, 2, 1, 1, 1, 1, 2, 1, 1, 2, 1, 1, 1, 2, 1,
        1, 1, 2, 1, 1, 2, 1, 1, 1, 1, 2, 1, 2, 1, 1, 1, 1, 1, 2, 2, 1, 1, 1, 1, 1, 1, 128,
    ],
    &[
        3, 1, 1, 1, 1, 2, 2, 1, 1, 1, 2, 1, 2, 1, 1, 2, 1, 1, 2, 1, 2, 1, 1, 1, 2, 2, 1, 1, 1, 1,
        128,
    ],
    &[
        3, 1, 1, 1, 2, 2, 1, 1, 2, 1, 2, 1, 2, 1, 1, 2, 2, 1, 1, 1, 128,
    ],
    &[3, 1, 1, 2, 2, 1, 2, 1, 2, 2, 1, 1, 128],
    &[
        3, 1, 1, 1, 1, 2, 1, 2, 1, 1, 2, 1, 1, 1, 2, 2, 1, 1, 1, 1, 2, 2, 1, 1, 1, 2, 1, 1, 2, 1,
        2, 1, 1, 1, 1, 128,
    ],
    &[3, 1, 2, 2, 2, 1, 128],
    &[
        3, 1, 1, 1, 1, 2, 1, 1, 2, 1, 2, 1, 1, 1, 1, 2, 2, 1, 1, 1, 2, 1, 1, 1, 2, 2, 1, 1, 1, 1,
        2, 1, 2, 1, 1, 2, 1, 1, 1, 1, 128,
    ],
    &[3, 1, 1, 2, 1, 2, 2, 1, 1, 2, 2, 1, 2, 1, 1, 128],
    &[
        3, 1, 1, 1, 2, 1, 1, 2, 2, 1, 1, 1, 2, 1, 2, 1, 2, 1, 1, 1, 2, 2, 1, 1, 2, 1, 1, 1, 128,
    ],
    &[
        3, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 2, 2, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1,
        2, 1, 2, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 2, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1,
        2, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 2, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 2, 1,
        2, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 2, 2, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1,
        128,
    ],
    &[3, 2, 128],
    &[5, 2, 3, 2, 4, 2, 3, 2, 128],
    &[
        4, 1, 1, 1, 1, 1, 2, 2, 1, 2, 1, 1, 2, 1, 2, 1, 1, 1, 3, 1, 1, 2, 1, 1, 2, 1, 1, 2, 2, 1,
        2, 1, 1, 1, 1, 2, 3, 1, 1, 1, 1, 1, 3, 1, 1, 2, 1, 1, 2, 2, 1, 1, 1, 1, 3, 1, 2, 1, 1, 1,
        2, 1, 1, 3, 1, 1, 2, 1, 1, 1, 2, 1, 3, 1, 1, 1, 1, 2, 2, 1, 1, 2, 1, 1, 3, 1, 1, 1, 1, 1,
        3, 2, 1, 1, 1, 1, 2, 1, 2, 1, 1, 1, 2, 1, 1, 2, 1, 1, 3, 1, 1, 1, 2, 1, 2, 1, 1, 2, 1, 2,
        2, 1, 1, 1, 1, 1, 128,
    ],
    &[
        4, 1, 1, 1, 2, 2, 2, 1, 2, 1, 2, 1, 3, 1, 1, 2, 2, 1, 2, 1, 3, 1, 1, 1, 3, 2, 1, 1, 2, 1,
        3, 1, 2, 1, 1, 2, 3, 1, 1, 1, 3, 1, 2, 1, 2, 2, 1, 1, 3, 1, 2, 1, 2, 1, 2, 2, 2, 1, 1, 1,
        128,
    ],
    &[
        4, 1, 1, 2, 2, 2, 2, 1, 2, 2, 2, 1, 3, 1, 1, 3, 2, 1, 2, 1, 3, 2, 1, 1, 3, 2, 1, 2, 2, 1,
        3, 1, 2, 2, 1, 2, 3, 1, 1, 2, 3, 1, 2, 1, 2, 3, 1, 1, 3, 1, 2, 2, 2, 1, 2, 2, 2, 2, 1, 1,
        128,
    ],
    &[
        4, 1, 1, 1, 1, 2, 2, 1, 2, 1, 2, 1, 2, 1, 1, 2, 2, 1, 2, 1, 2, 1, 1, 1, 3, 2, 1, 1, 1, 1,
        3, 1, 2, 1, 1, 2, 2, 1, 1, 1, 3, 1, 2, 1, 1, 2, 1, 1, 3, 1, 2, 1, 1, 1, 2, 2, 2, 1, 1, 1,
        3, 1, 1, 1, 2, 2, 2, 1, 1, 1, 2, 1, 3, 1, 1, 2, 1, 1, 2, 1, 3, 1, 1, 1, 2, 2, 1, 1, 2, 1,
        3, 1, 1, 1, 1, 2, 3, 1, 1, 1, 2, 1, 2, 1, 2, 2, 1, 1, 2, 1, 2, 1, 2, 1, 2, 2, 1, 1, 1, 1,
        128,
    ],
    &[3, 128],
    &[3, 1, 1, 1, 3, 1, 1, 1, 3, 1, 1, 3, 1, 1, 3, 1, 142],
    &[3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 1, 142],
    &[5, 3, 5, 3, 5, 2, 4, 2, 4, 2, 4, 2, 4, 2, 3, 1, 142],
    &[
        3, 1, 1, 2, 3, 1, 1, 1, 3, 1, 3, 1, 1, 1, 3, 1, 3, 2, 1, 1, 1, 2, 1, 1, 3, 1, 1, 1, 1, 1,
        1, 1, 3, 2, 1, 1, 1, 1, 3, 1, 1, 1, 1, 2, 1, 2, 1, 1, 1, 3, 1, 3, 1, 1, 2, 1, 1, 1, 1, 1,
        1, 1, 3, 1, 1, 3, 2, 1, 1, 1, 3, 1, 1, 1, 3, 1, 1, 2, 1, 1, 3, 1, 1, 2, 1, 1, 1, 1, 1, 1,
        3, 2, 1, 1, 1, 3, 1, 1, 3, 1, 1, 3, 1, 2, 2, 1, 1, 1, 1, 1, 3, 1, 1, 3, 1, 1, 1, 3, 1, 1,
        1, 1, 1, 1, 3, 1, 1, 2, 1, 1, 1, 2, 3, 1, 1, 2, 1, 1, 3, 1, 1, 1, 3, 1, 2, 1, 1, 1, 3, 1,
        1, 2, 1, 1, 3, 2, 1, 1, 1, 3, 1, 1, 2, 1, 1, 1, 3, 1, 1, 3, 1, 1, 1, 3, 1, 2, 1, 3, 1, 1,
        128,
    ],
    &[
        4, 1, 2, 1, 1, 4, 1, 1, 2, 1, 4, 1, 2, 4, 1, 1, 2, 1, 4, 1, 3, 1, 2, 4, 1, 3, 1, 2, 1, 1,
        1, 3, 1, 4, 1, 3, 1, 2, 1, 3, 1, 2, 1, 2, 1, 3, 1, 4, 1, 3, 1, 1, 2, 1, 1, 1, 3, 1, 1, 4,
        1, 2, 1, 2, 1, 3, 1, 1, 4, 1, 4, 1, 1, 2, 1, 1, 4, 1, 1, 2, 1, 3, 1, 4, 1, 1, 2, 1, 4, 1,
        1, 1, 2, 1, 1, 4, 1, 1, 1, 3, 1, 1, 2, 1, 1, 1, 4, 1, 1, 2, 1, 1, 4, 1, 1, 2, 1, 1, 4, 1,
        4, 1, 1, 3, 1, 1, 2, 1, 4, 1, 2, 1, 1, 4, 1, 1, 3, 1, 1, 4, 1, 1, 3, 1, 4, 1, 2, 1, 4, 1,
        1, 4, 1, 1, 2, 1, 2, 1, 4, 1, 1, 1, 1, 3, 1, 2, 1, 2, 1, 4, 1, 1, 3, 1, 4, 1, 3, 1, 1, 2,
        1, 4, 1, 2, 1, 1, 4, 1, 1, 1, 3, 1, 2, 1, 4, 1, 2, 1, 1, 1, 4, 1, 1, 2, 1, 4, 1, 3, 1, 4,
        1, 1, 2, 1, 1, 2, 1, 1, 1, 4, 1, 3, 1, 1, 2, 1, 4, 1, 1, 1, 2, 1, 1, 4, 1, 3, 1, 4, 1, 1,
        1, 1, 2, 1, 4, 1, 1, 128,
    ],
    &[
        3, 3, 3, 3, 3, 3, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 1, 3, 1, 1, 3, 1, 1, 3, 1, 1,
        3, 1, 1, 3, 1, 1, 3, 1, 1, 1, 3, 1, 1, 1, 3, 1, 1, 1, 3, 1, 1, 1, 3, 1, 1, 1, 3, 1, 1, 1,
        3, 1, 1, 3, 1, 1, 3, 1, 1, 3, 1, 1, 3, 1, 1, 3, 1, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1,
        128,
    ],
    &[
        3, 3, 3, 1, 3, 1, 3, 1, 1, 3, 1, 1, 3, 1, 1, 1, 3, 1, 1, 1, 3, 1, 1, 3, 1, 1, 3, 1, 3, 1,
        128,
    ],
    &[3, 3, 1, 1, 1, 1, 3, 3, 3, 128],
    &[3, 3, 1, 1, 3, 1, 3, 1, 1, 128],
    &[3, 3, 1, 128],
    &[3, 3, 3, 3, 3, 3, 1, 3, 1, 3, 1, 3, 1, 1, 3, 141],
    &[
        3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 1, 3, 1, 1, 3, 1, 3, 1, 3, 3,
        3, 3, 3, 1, 3, 1, 146,
    ],
    &[1, 4, 128],
    &[1, 3, 128],
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_song_plays_its_notes_and_ends() {
        // Song 1 is at $d010: middle note, rest, note; then on to song 0.
        let mut data = vec![0; 0x20];
        let address = (BASE + 0x10 - 2).to_le_bytes();
        data.resize(0x80, 0);
        (data[1], data[0x69]) = (address[0], address[1]);
        data[0x10..0x1a].copy_from_slice(&[30 << 2, 2, 0, 1, 40 << 2, 2, 1, 0x80, 0, 0]);
        let clicks = Songs::new(data).clicks(1);
        // Every other round has a pulse, which is two clicks; the silence at
        // the end counts as one.
        let pulses = |note: usize| usize::from(ROUNDS[note] / 2);
        assert_eq!(clicks.len(), 4 * (pulses(30) + pulses(40)) + 1);
        assert!(Songs::new(Vec::new()).clicks(1).len() < 2);
    }
}
