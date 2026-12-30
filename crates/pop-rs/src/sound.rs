//! The sound effects (`SOUND.S`): square waves the original clicks out on
//! the Apple II speaker.
//!
//! Not in: the music. Its player is in the sources, the songs are not.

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
        let mut samples = Vec::new();
        let (mut level, mut cycles) = (VOLUME, 0u64);
        for &(pitch, clicks) in self.tones() {
            for _ in 0..clicks {
                cycles += u64::from(cycles_between_clicks(pitch));
                let end = cycles * u64::from(rate) / u64::from(CLOCK);
                samples.resize(usize::try_from(end).unwrap_or(0), level);
                level = -level;
            }
        }
        samples
    }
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
    fn tones_have_the_original_length() {
        // `Splat`: 3 clicks, 3 * 232 rounds of 9 cycles apart: 18.6 ms.
        let splat = Sound::Splat.samples(44_100);
        assert_eq!(splat.len(), 817);
        assert_eq!(splat.windows(2).filter(|w| w[0] * w[1] < 0.0).count(), 2);
    }
}
