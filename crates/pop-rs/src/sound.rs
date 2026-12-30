//! The sound effects (`SOUND.S`): square waves the original clicks out on
//! the Apple II speaker.
//! The music is in [`crate::music`].

/// A sound effect (`SOUNDNAMES.S`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sound {
    PlateDown,
    PlateUp,
    GateDown,
    Splat,
    MirrorCrack,
    LooseCrash,
    Footstep,
    RaisingExit,
    RaisingGate,
    LoweringGate,
    SmackWall,
    Impaled,
    GateSlam,
    FlashMsg,
    SwordClash,
    JawsClash,
}

/// Clock of the Apple II in Hz.
pub(crate) const CLOCK: u32 = 1_020_484;
/// How loud, out of 1.
const VOLUME: f32 = 0.2;
/// The same for songs. Their pulses are short, so they need more.
const MUSIC_VOLUME: f32 = 0.6;

impl Sound {
    /// Its tones: the wait between two clicks (`pitch`), and how many clicks.
    fn tones(self) -> &'static [(u16, u16)] {
        match self {
            Self::PlateDown | Self::GateDown => &[(70, 4)],
            Self::PlateUp => &[(90, 4)],
            Self::JawsClash => &[(10, 50)],
            Self::SwordClash => &[(15, 50)],
            Self::Splat
            | Self::MirrorCrack
            | Self::LooseCrash
            | Self::SmackWall
            | Self::Impaled
            | Self::GateSlam => &[(1000, 3)],
            Self::FlashMsg => &[(500, 15), (100, 25), (500, 15), (100, 25)],
            Self::Footstep => &[(35, 3)],
            Self::RaisingExit => &[(40, 6)],
            Self::RaisingGate => &[(20, 2)],
            Self::LoweringGate => &[(7, 8)],
        }
    }

    /// The sound as mono samples at `rate` Hz.
    #[must_use]
    pub fn samples(self, rate: u32) -> Vec<f32> {
        let tones = self.tones().iter();
        let clicks = tones.flat_map(|&(pitch, clicks)| {
            std::iter::repeat_n(cycles_between_clicks(pitch), clicks.into())
        });
        click(clicks, [VOLUME, -VOLUME], rate)
    }
}

/// A song ([`crate::World::song`]) as mono samples at `rate` Hz.
#[must_use]
pub fn play_clicks(clicks: &[u32], rate: u32) -> Vec<f32> {
    click(clicks.iter().copied(), [0.0, MUSIC_VOLUME], rate)
}

/// Highest tone the speaker does well, in Hz; from there on it gets duller.
/// The bare clicks are shrill, which nobody heard from the small paper cone in
/// the original's case. Not measured, but set by ear.
const SPEAKER_CUTOFF: f64 = 3000.0;

/// The speaker's cone, which follows the voltage with some delay: two equal
/// low-pass filters in a row.
#[derive(Default)]
struct Cone {
    /// What the first and the second filter have come to.
    first: f64,
    second: f64,
}

impl Cone {
    /// Let `time` pass at a voltage of `level`; the sum of where the cone was.
    /// `time` is in units of the filters' delay. Exact, so tones too high for
    /// the sample rate do not come back as false ones.
    fn follow(&mut self, level: f64, time: f64) -> f64 {
        let (first, second) = (self.first - level, self.second - level);
        let fade = (-time).exp();
        self.first = level + first * fade;
        self.second = level + (second + first * time) * fade;
        level * time + (first + second) * (1.0 - fade) - first * time * fade
    }
}

/// Move the speaker from one of the two `levels` to the other after each of
/// `clicks`, which are clock cycles. A sample is the average over its time, so
/// that pulses shorter than that still count.
#[allow(clippy::cast_possible_truncation)]
fn click(clicks: impl Iterator<Item = u32>, levels: [f32; 2], rate: u32) -> Vec<f32> {
    // Time in units of the cone's delay.
    let unit = std::f64::consts::TAU * SPEAKER_CUTOFF;
    let (cycle, step) = (unit / f64::from(CLOCK), unit / f64::from(rate));
    let mut cone = Cone::default();
    let mut samples = Vec::new();
    // Of the sample being made: what it adds up to, and how long it lacks.
    let (mut sum, mut lacks) = (0.0, step);
    for (cycles, level) in clicks.zip(levels.into_iter().cycle()) {
        let (mut time, level) = (f64::from(cycles) * cycle, f64::from(level));
        while time >= lacks {
            sum += cone.follow(level, lacks);
            samples.push((sum / step) as f32);
            time -= lacks;
            (sum, lacks) = (0.0, step);
        }
        sum += cone.follow(level, time);
        lacks -= time;
    }
    samples
}

/// What the loop in `tone` takes from one click to the next.
fn cycles_between_clicks(pitch: u16) -> u32 {
    let [low, high] = pitch.to_le_bytes().map(u32::from);
    high.max(1) * (9 * low.max(1) + 10) + 12
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_pulses_still_count() {
        // A pulse of a tenth of a sample. The cone smears it, but no more.
        let step = CLOCK / 10_000;
        let samples = play_clicks(&[step + step / 2, step / 10, 20 * step], 10_000);
        assert_eq!(samples.len(), 21);
        assert!(samples[0] == 0.0 && samples[1] > samples[4]);
        let sum: f32 = samples.iter().sum();
        assert!((sum - 0.1 * MUSIC_VOLUME).abs() < 0.005 * MUSIC_VOLUME);
    }

    #[test]
    fn high_tones_are_duller() {
        let loudness = |cycles| {
            let samples = play_clicks(&vec![cycles; 2000], 44_100);
            let half = MUSIC_VOLUME / 2.0;
            let settled = &samples[samples.len() / 2..];
            settled.iter().map(|s| (s - half).abs()).fold(0.0, f32::max) / half
        };
        // 250 Hz, and 10 kHz.
        assert!(loudness(CLOCK / 500) > 0.95);
        assert!(loudness(CLOCK / 20_000) < 0.15);
    }

    #[test]
    fn tones_have_the_original_length() {
        // `Splat`: 3 clicks, 3 * 232 rounds of 9 cycles apart: 18.6 ms.
        let splat = Sound::Splat.samples(44_100);
        assert_eq!(splat.len(), 817);
        assert_eq!(splat.windows(2).filter(|w| w[0] * w[1] < 0.0).count(), 2);
    }
}
