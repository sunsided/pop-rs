//! The game's 3.5" disk, for what is not in the vendored sources: the songs,
//! and the title, prologue and epilogue pictures.
//!
//! The disk is a plain sequence of 512-byte blocks. The game pretends that it
//! is made of the tracks of its 5.25" version, 4.5 KB each, one side after the
//! other (`RW1835.POP.S`). So an image in block order is all it takes: a
//! ProDOS-ordered `.po` file, or a `.2mg` file around one. A `.woz` file has the
//! raw bits of the disk instead, which are decoded first.
//!
//! shortcut: no 5.25" images, add them for whoever has only that disk; the
//! vendored sources are those of the 3.5" one.

use std::path::Path;

use thiserror::Error;

use crate::draz::screen;

mod woz;

const BLOCK: usize = 512;
/// 800 KB.
const DISK_BYTES: usize = 1600 * BLOCK;
/// What the game looks for to know its disk, and in which block.
const SIGNATURE: (&[u8], usize) = (b"Prince of Persia 3.5!", 16 + 315);
/// Bytes per track.
const TRACK: usize = 0x1200;
/// Bytes in a set of songs.
const SONGS: usize = 0x400;

/// Errors returned from [`Disk::from_bytes`] and [`Disk::from_file`].
#[derive(Debug, Error)]
pub enum DiskError {
    /// Neither an 800 KB image in block order, nor a `.2mg` file around one, nor
    /// a `.woz` file (version 2) of a 3.5" disk.
    #[error("not an image of an 800 KB disk (.po, .2mg or .woz)")]
    WrongFormat,
    /// A block of a `.woz` file is missing or its checksum is wrong.
    #[error("block {0} of the disk is damaged")]
    Unreadable(usize),
    /// Some other disk.
    #[error("not the 3.5-inch disk of Prince of Persia")]
    WrongDisk,
    /// A picture on it is damaged.
    #[error("damaged picture: {0}")]
    Picture(#[from] screen::ParseError),
    /// I/O failure while reading the image.
    #[error("reading disk image: {0}")]
    Io(#[from] std::io::Error),
}

/// An image of the game's disk.
pub struct Disk(Vec<u8>);

/// Side of the 5.25" disk that a track was on.
#[derive(Clone, Copy)]
enum Side {
    A,
    B,
}

/// Double hi-res pictures, ready for [`crate::hires::render_double`].
pub struct Pictures {
    /// The palace, alone.
    pub palace: Vec<u8>,
    /// The palace with "Broderbund Software presents".
    pub presents: Vec<u8>,
    /// The palace with "A game by Jordan Mechner".
    pub byline: Vec<u8>,
    /// The palace with "Prince of Persia".
    pub title: Vec<u8>,
    /// The start of the story.
    pub prologue: Vec<u8>,
    /// Shown after the scene with the vizier.
    pub sum_up: Vec<u8>,
    /// Shown when the game is won.
    pub epilogue: Vec<u8>,
}

/// Sets of songs, as they lie in memory.
pub struct SongData {
    /// For the title sequence.
    pub title: Vec<u8>,
    /// For the levels and the scenes between them.
    pub game: Vec<u8>,
    /// For the epilogue.
    pub epilogue: Vec<u8>,
}

impl Disk {
    /// Check a disk image.
    ///
    /// # Errors
    ///
    /// [`DiskError::WrongFormat`], [`DiskError::Unreadable`] or
    /// [`DiskError::WrongDisk`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, DiskError> {
        if woz::is_woz(bytes) {
            return Self::from_bytes(&woz::blocks(bytes)?);
        }
        // A `.2mg` file says where the blocks start, and that they are blocks.
        let word = |at: usize| Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?));
        let start = if bytes.starts_with(b"2IMG") {
            let start = word(24).filter(|_| word(12) == Some(1));
            start.and_then(|n| usize::try_from(n).ok())
        } else {
            (bytes.len() == DISK_BYTES).then_some(0)
        };
        let blocks = start
            .and_then(|start| bytes.get(start..)?.get(..DISK_BYTES))
            .ok_or(DiskError::WrongFormat)?;
        // Apple II text may have the top bit set.
        let (text, block) = SIGNATURE;
        let found = blocks[block * BLOCK..].iter().map(|b| b & 0x7f);
        if !found.take(text.len()).eq(text.iter().copied()) {
            return Err(DiskError::WrongDisk);
        }
        Ok(Self(blocks.to_vec()))
    }

    /// Read a disk image.
    ///
    /// # Errors
    ///
    /// As for [`Self::from_bytes`], and [`DiskError::Io`].
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, DiskError> {
        Self::from_bytes(&std::fs::read(path)?)
    }

    /// What starts `offset` bytes into `track` of `side`.
    fn at(&self, side: Side, track: usize, offset: usize) -> &[u8] {
        let first_block = match side {
            Side::A => 16,
            Side::B => 16 + 315 + 1,
        };
        &self.0[first_block * BLOCK + track * TRACK + offset..]
    }

    /// The songs (`MASTER.S LOADMUSIC1` to `3`).
    #[must_use]
    pub fn songs(&self) -> SongData {
        let songs = |side, track, offset| self.at(side, track, offset)[..SONGS].to_vec();
        SongData {
            title: songs(Side::A, 34, 0x200),
            game: songs(Side::A, 20, 0),
            epilogue: songs(Side::B, 34, 0x200),
        }
    }

    /// The pictures (`MASTER.S LOADSTAGE1A` and `B`).
    ///
    /// # Errors
    ///
    /// [`DiskError::Picture`] if one is damaged.
    pub fn pictures(&self) -> Result<Pictures, DiskError> {
        // They are loaded to `$4000` on, the first five tracks of them.
        let first = |page: usize| self.at(Side::A, 22, (page - 0x40) << 8);
        let last = |page: usize| self.at(Side::B, 18, (page - 0x40) << 8);
        let palace = screen::unpack_double(first(0x40))?;
        let with = |page| {
            let mut picture = palace.clone();
            screen::lay_over(&mut picture, first(page))?;
            Ok::<_, DiskError>(picture)
        };
        Ok(Pictures {
            presents: with(0x70)?,
            byline: with(0x72)?,
            title: with(0x74)?,
            prologue: screen::unpack_double(first(0x7c))?,
            sum_up: screen::unpack_double(self.at(Side::A, 27, 0))?,
            epilogue: screen::unpack_double(last(0x76))?,
            palace,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A disk that has only its mark, and a tag where each thing starts.
    fn blank() -> Vec<u8> {
        let mut disk = vec![0; DISK_BYTES];
        let (text, block) = SIGNATURE;
        disk[block * BLOCK..][..text.len()].copy_from_slice(text);
        disk
    }

    #[test]
    fn finds_the_songs() {
        let mut disk = blank();
        // Track 20 starts 9 blocks a track after the 16 for ProDOS.
        disk[(16 + 9 * 20) * BLOCK] = 1;
        disk[(16 + 9 * 34 + 1) * BLOCK] = 2;
        disk[(332 + 9 * 34 + 1) * BLOCK] = 3;
        let songs = Disk::from_bytes(&disk).unwrap().songs();
        let first = [&songs.game, &songs.title, &songs.epilogue].map(|s| s[0]);
        assert_eq!(first, [1, 2, 3]);
        assert_eq!(songs.game.len(), SONGS);

        // The same in a `.2mg` file.
        let mut file = b"2IMG".to_vec();
        file.resize(64, 0);
        (file[12], file[24]) = (1, 64);
        file.extend(&disk);
        assert_eq!(Disk::from_bytes(&file).unwrap().songs().game[0], 1);
        file[12] = 0;
        assert!(matches!(
            Disk::from_bytes(&file),
            Err(DiskError::WrongFormat)
        ));
    }

    #[test]
    fn turns_other_files_down() {
        let other = Disk::from_bytes(&vec![0; DISK_BYTES]);
        assert!(matches!(other, Err(DiskError::WrongDisk)));
        let floppy = Disk::from_bytes(&vec![0; 143_360]);
        assert!(matches!(floppy, Err(DiskError::WrongFormat)));
        assert!(Disk::from_bytes(b"2IMG").is_err());
        // The pictures are blank here, but reading them stays in bounds.
        assert!(Disk::from_bytes(&blank()).unwrap().pictures().is_ok());
    }
}
