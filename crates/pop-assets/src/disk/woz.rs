//! `.woz` files of 3.5" disks: the bits as they lie on each track. See
//! <https://applesaucefdc.com/woz/reference2/> for the file, and Apple's Sony
//! driver for the sectors.
//!
//! A track is a ring of bytes that all have the top bit set ("nibbles"). Each
//! stands for 6 bits; three bytes of data take four of them.

use super::{DiskError, BLOCK, DISK_BYTES};

const TRACKS: usize = 80;
/// Where the file has its list of tracks, and what it says about each.
const TRACK_MAP: usize = 88;
const TRACK_INFO: usize = 256;
/// Bytes in a sector: 12 for the system, and a block.
const TAG: usize = 12;
const SECTOR: usize = TAG + BLOCK;
/// Nibbles that a sector takes, and its checksum.
const SECTOR_NIBBLES: usize = SECTOR.div_ceil(3) + SECTOR;
const CHECKSUM_NIBBLES: usize = 4;

/// What comes before a sector's address, and before its data.
const ADDRESS_MARK: [u8; 3] = [0xd5, 0xaa, 0x96];
const DATA_MARK: [u8; 3] = [0xd5, 0xaa, 0xad];
/// The data follows its address within that many nibbles.
const GAP: usize = 40;

/// The nibbles for 0 to 63.
const NIBBLES: [u8; 64] = [
    0x96, 0x97, 0x9a, 0x9b, 0x9d, 0x9e, 0x9f, 0xa6, 0xa7, 0xab, 0xac, 0xad, 0xae, 0xaf, 0xb2, 0xb3,
    0xb4, 0xb5, 0xb6, 0xb7, 0xb9, 0xba, 0xbb, 0xbc, 0xbd, 0xbe, 0xbf, 0xcb, 0xcd, 0xce, 0xcf, 0xd3,
    0xd6, 0xd7, 0xd9, 0xda, 0xdb, 0xdc, 0xdd, 0xde, 0xdf, 0xe5, 0xe6, 0xe7, 0xe9, 0xea, 0xeb, 0xec,
    0xed, 0xee, 0xef, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf9, 0xfa, 0xfb, 0xfc, 0xfd, 0xfe, 0xff,
];

/// `true` if this is a `.woz` file of any kind.
pub fn is_woz(file: &[u8]) -> bool {
    file.starts_with(b"WOZ")
}

/// Sectors on each side of a track: the outer ones hold more.
fn sectors(track: usize) -> usize {
    12 - track / 16
}

/// All blocks of the disk, in order.
pub fn blocks(file: &[u8]) -> Result<Vec<u8>, DiskError> {
    // Byte 21 is the kind of disk: 1 is 5.25", 2 is 3.5".
    if !file.starts_with(b"WOZ2") || file.get(21) != Some(&2) {
        return Err(DiskError::WrongFormat);
    }
    let mut disk = Vec::with_capacity(DISK_BYTES);
    for track in 0..TRACKS {
        for side in 0..2 {
            let nibbles = nibbles(track_bits(file, 2 * track + side).unwrap_or_default());
            let mut found = vec![None; sectors(track)];
            for (at, _) in nibbles
                .windows(ADDRESS_MARK.len())
                .enumerate()
                .filter(|(_, mark)| *mark == ADDRESS_MARK)
            {
                let rest = &nibbles[at + ADDRESS_MARK.len()..];
                let slot = address(rest, track).and_then(|sector| found.get_mut(sector));
                if let Some(slot @ None) = slot {
                    *slot = data(rest);
                }
            }
            for sector in found {
                let number = disk.len() / BLOCK;
                disk.extend(sector.ok_or(DiskError::Unreadable(number))?);
            }
        }
    }
    Ok(disk)
}

/// The bytes of a track, and how many bits of them count.
fn track_bits(file: &[u8], index: usize) -> Option<(&[u8], usize)> {
    let entry = usize::from(*file.get(TRACK_MAP + index)?);
    let info = file.get(TRACK_INFO + 8 * entry..)?.get(..8)?;
    let word = |at: usize| usize::from(u16::from_le_bytes([info[at], info[at + 1]]));
    let bits = word(4) | word(6) << 16;
    let bytes = file.get(word(0) * 512..)?.get(..bits.div_ceil(8))?;
    Some((bytes, bits))
}

/// Read a track like the drive does: a byte is complete once its top bit is
/// set, so zeros in between only shift where the next one starts. Twice round:
/// the first bytes are out of step, and a sector may lie across the ends.
fn nibbles((bytes, bits): (&[u8], usize)) -> Vec<u8> {
    let mut nibbles = Vec::with_capacity(bits / 4);
    let mut byte = 0;
    for bit in (0..bits).chain(0..bits) {
        byte = byte << 1 | bytes[bit / 8] >> (7 - bit % 8) & 1;
        if byte & 0x80 != 0 {
            nibbles.push(byte);
            byte = 0;
        }
    }
    nibbles
}

/// What nibble `at` stands for.
fn value(nibbles: &[u8], at: usize) -> Option<u8> {
    let value = NIBBLES.binary_search(nibbles.get(at)?).ok()?;
    u8::try_from(value).ok()
}

/// The sector number in the address at the start of `nibbles`, if that is
/// intact and on this `track`.
fn address(nibbles: &[u8], track: usize) -> Option<usize> {
    let [low, sector, side, format, check] = [0, 1, 2, 3, 4].map(|at| value(nibbles, at));
    let (low, sector) = (low?, sector?);
    let intact = low ^ sector ^ side? ^ format? == check?;
    (intact && usize::from(low) == track % 64).then_some(sector.into())
}

/// The block that follows an address, if it is intact.
fn data(nibbles: &[u8]) -> Option<[u8; BLOCK]> {
    let near = nibbles.get(..GAP)?;
    let mark = near.windows(3).position(|mark| mark == DATA_MARK)?;
    // After the mark comes the sector number once more.
    let nibbles = nibbles.get(mark + DATA_MARK.len() + 1..)?;
    let nibbles = nibbles.get(..SECTOR_NIBBLES + CHECKSUM_NIBBLES)?;
    let mut sums = Sums::default();
    let mut sector = Vec::with_capacity(SECTOR);
    let (body, check) = nibbles.split_at(SECTOR_NIBBLES);
    for four in body.chunks(4) {
        // The first has the top two bits of each of the others.
        let top = value(four, 0)?;
        for at in 1..four.len() {
            sector.push(sums.decode(value(four, at)? | top << (2 * at) & 0xc0));
        }
    }
    let top = value(check, 0)?;
    for (at, sum) in [(1, sums.0[2]), (2, sums.0[1]), (3, sums.0[0])] {
        if value(check, at)? | top << (2 * at) & 0xc0 != sum {
            return None;
        }
    }
    sector.get(TAG..)?.try_into().ok()
}

/// The three running checksums, which also scramble the data.
#[derive(Default)]
struct Sums([u8; 3], usize, bool);

impl Sums {
    /// The next byte, from what is on the disk.
    fn decode(&mut self, scrambled: u8) -> u8 {
        let byte = scrambled ^ self.key();
        self.add(byte);
        byte
    }

    /// What the next byte is scrambled with.
    fn key(&mut self) -> u8 {
        let Self(sums, turn, carry) = self;
        if *turn == 0 {
            *carry = sums[0] & 0x80 != 0;
            sums[0] = sums[0].rotate_left(1);
        }
        sums[[0, 2, 1][*turn]]
    }

    /// Take in the plain `byte`.
    fn add(&mut self, byte: u8) {
        let Self(sums, turn, carry) = self;
        let sum = &mut sums[[2, 1, 0][*turn]];
        let total = u16::from(*sum) + u16::from(byte) + u16::from(*carry);
        [*sum, _] = total.to_le_bytes();
        *carry = total > 0xff;
        *turn = (*turn + 1) % 3;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Put `bytes` on the disk: groups of three, the top bits first.
    fn encode(bytes: &[u8], out: &mut Vec<u8>) {
        for three in bytes.chunks(3) {
            let top = (1..).zip(three).map(|(at, b)| (b & 0xc0) >> (2 * at));
            out.push(NIBBLES[usize::from(top.sum::<u8>())]);
            out.extend(three.iter().map(|b| NIBBLES[usize::from(b & 0x3f)]));
        }
    }

    /// A `.woz` file around a disk.
    fn file(disk: &[u8]) -> Vec<u8> {
        let mut file = b"WOZ2\xff\n\r\n".to_vec();
        file.resize(3 * 512, 0);
        file[21] = 2;
        let mut blocks = disk.chunks(BLOCK);
        for index in 0..2 * TRACKS {
            let (track, side) = (index / 2, index % 2);
            let mut bits = Vec::new();
            for (sector, &number) in NIBBLES.iter().enumerate().take(sectors(track)) {
                // A short gap, so that a reader out of step may well stay so.
                bits.extend([true; 8]);
                bits.extend([false; 2]);
                let mut nibbles = ADDRESS_MARK.to_vec();
                let side = side << 5 | track >> 6;
                let address = [track % 64, sector, side, 0x22];
                let check = address.iter().fold(0, |sum, part| sum ^ part);
                nibbles.extend(address.map(|part| NIBBLES[part]));
                nibbles.extend([NIBBLES[check], 0xde, 0xaa, 0xff, 0xff]);
                nibbles.extend(DATA_MARK);
                nibbles.push(number);
                let mut sums = Sums::default();
                let plain = [&[0; TAG], blocks.next().unwrap()].concat();
                let scramble = |byte: &u8| {
                    let scrambled = byte ^ sums.key();
                    sums.add(*byte);
                    scrambled
                };
                let scrambled: Vec<u8> = plain.iter().map(scramble).collect();
                encode(&scrambled, &mut nibbles);
                encode(&[sums.0[2], sums.0[1], sums.0[0]], &mut nibbles);
                nibbles.extend([0xde, 0xaa]);
                let bit = |byte: u8| (0..8).rev().map(move |n| byte >> n & 1 > 0);
                bits.extend(nibbles.into_iter().flat_map(bit));
            }
            // The file starts anywhere on the ring, also within a byte.
            let turn = index * 311 % bits.len();
            bits.rotate_left(turn);
            let start = u16::try_from(file.len() / 512).unwrap();
            let count = u32::try_from(bits.len()).unwrap();
            file[TRACK_MAP + index] = u8::try_from(index).unwrap();
            let info = &mut file[TRACK_INFO + 8 * index..][..8];
            info[..2].copy_from_slice(&start.to_le_bytes());
            info[4..].copy_from_slice(&count.to_le_bytes());
            let pack = |bits: &[bool]| {
                let set = (0..8).zip(bits).filter(|(_, bit)| **bit);
                set.map(|(n, _)| 0x80 >> n).sum::<u8>()
            };
            file.extend(bits.chunks(8).map(pack));
            file.resize((file.len() / 512 + 1) * 512, 0);
        }
        file
    }

    #[test]
    fn reads_every_block() {
        let byte = |i: usize| (i * 7 + i / 251 + i / BLOCK).to_le_bytes()[0];
        let disk: Vec<u8> = (0..DISK_BYTES).map(byte).collect();
        let mut file = file(&disk);
        assert!(blocks(&file).unwrap() == disk);

        // On a blank disk every byte is the same, and a reader out of step
        // never gets back into it.
        let blank = vec![0; DISK_BYTES];
        assert!(blocks(&self::file(&blank)).unwrap() == blank);

        // One wrong bit in a sector on the second side of the first track.
        let track = usize::from(file[TRACK_INFO + 8]) * 512;
        file[track + 400] ^= 1;
        assert!(matches!(blocks(&file), Err(DiskError::Unreadable(12..=23))));
    }

    #[test]
    fn turns_other_files_down() {
        let mut floppy = file(&vec![0; DISK_BYTES]);
        // Cut short, it is damaged, wherever that is.
        for len in [0, 21, 22, 100, 300, 2000, 700_000] {
            assert!(blocks(&floppy[..len]).is_err());
        }
        floppy[21] = 1;
        assert!(matches!(blocks(&floppy), Err(DiskError::WrongFormat)));
    }
}
