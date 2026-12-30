//! 8 KiB hi-res screen dumps from `DRAZ/I/`, `DRAZ/SS/`, and `DRAZ/IP/`.
//!
//! These files are byte-for-byte copies of one Apple II hi-res page
//! (8192 bytes, the same layout you'd get by snapshotting `$2000` or
//! `$4000` at runtime). Pair [`from_file`] / [`from_bytes`] with
//! [`crate::hires::render`] to produce a 280 × 192 RGBA frame.
//!
//! ```text
//!   let bytes  = pop_assets::draz::screen::from_file("vendor/.../SS/SS0")?;
//!   let frame  = pop_assets::hires::render(&bytes, RenderMode::NtscColor);
//! ```
//!
//! Heuristic ID: any file under `04 Support/DRAZ/` whose length is
//! exactly [`crate::hires::HIRES_PAGE_BYTES`] is a screen dump in this
//! sense. (A handful of `.OLD` and `TEST` variants in the same folders
//! also fit.)

use std::path::Path;

use thiserror::Error;

use crate::hires::{DOUBLE_BYTES_PER_ROW, HIRES_PAGE_BYTES};

/// Errors returned from [`from_bytes`] and [`from_file`].
#[derive(Debug, Error)]
pub enum ParseError {
    /// The buffer wasn't exactly [`HIRES_PAGE_BYTES`] bytes.
    #[error("hi-res screen file must be {HIRES_PAGE_BYTES} bytes, got {0}")]
    WrongSize(usize),
    /// A packed screen that ends before the picture is full.
    #[error("packed screen ends too early")]
    TooShort,
    /// I/O failure while reading the file from disk.
    #[error("reading screen file: {0}")]
    Io(#[from] std::io::Error),
}

/// Validate a byte slice as an 8 KiB hi-res page and return it as a
/// boxed fixed-size array suitable for [`crate::hires::render`].
///
/// # Errors
///
/// [`ParseError::WrongSize`] if `bytes.len() != HIRES_PAGE_BYTES`.
pub fn from_bytes(bytes: &[u8]) -> Result<Box<[u8; HIRES_PAGE_BYTES]>, ParseError> {
    if bytes.len() != HIRES_PAGE_BYTES {
        return Err(ParseError::WrongSize(bytes.len()));
    }
    let mut arr: Box<[u8; HIRES_PAGE_BYTES]> = Box::new([0u8; HIRES_PAGE_BYTES]);
    arr.copy_from_slice(bytes);
    Ok(arr)
}

/// Read and validate a hi-res screen file from disk.
///
/// # Errors
///
/// [`ParseError::Io`] on read failure; [`ParseError::WrongSize`] if the
/// file isn't exactly [`HIRES_PAGE_BYTES`] bytes.
pub fn from_file(path: impl AsRef<Path>) -> Result<Box<[u8; HIRES_PAGE_BYTES]>, ParseError> {
    let bytes = std::fs::read(path.as_ref())?;
    from_bytes(&bytes)
}

/// Bytes per scan-line, and scan-lines, of a screen.
const WIDTH: usize = 40;
const HEIGHT: usize = 192;

/// Unpack a `PAC.*` screen (`UNPACK.S SNGEXPAND`) into scan-lines from the
/// top down, [`crate::hires::render_linear_topdown`] style. It is stored in
/// columns, last one first, each from the bottom up; `$fe`, count, byte
/// stands for a run.
///
/// # Errors
///
/// [`ParseError::TooShort`] if the data ends before the picture is full.
pub fn unpack(packed: &[u8]) -> Result<Vec<u8>, ParseError> {
    let mut packed = packed.iter().copied();
    let mut next = || packed.next().ok_or(ParseError::TooShort);
    let mut screen = vec![0; WIDTH * HEIGHT];
    let (mut left, mut byte) = (0u8, 0);
    for column in (0..WIDTH).rev() {
        for line in (0..HEIGHT).rev() {
            if left == 0 {
                (left, byte) = match next()? {
                    0xfe => (next()?, next()?),
                    single => (1, single),
                };
            }
            left = left.wrapping_sub(1); // a count of 0 stands for 256
            screen[line * WIDTH + column] = byte | 0x80;
        }
    }
    Ok(screen)
}

/// Unpack a double hi-res screen (`UNPACK.S DBLEXPAND`) for
/// [`crate::hires::render_double`]. A byte for the kind of packing comes
/// first; then the columns from the left, of each first the even lines, then
/// the odd ones. A byte with the top bit set stands for a run, whose length
/// comes next.
///
/// # Errors
///
/// [`ParseError::TooShort`] if the data ends before the picture is full.
pub fn unpack_double(packed: &[u8]) -> Result<Vec<u8>, ParseError> {
    let mut packed = packed.iter().copied().skip(1);
    let mut next = || packed.next().ok_or(ParseError::TooShort);
    let mut screen = vec![0; DOUBLE_BYTES_PER_ROW * HEIGHT];
    for column in 0..DOUBLE_BYTES_PER_ROW {
        for first in [0, 1] {
            let mut line = first;
            while line < HEIGHT {
                let byte = next()?;
                let count = if byte & 0x80 == 0 { 1 } else { run(next()?) };
                for line in (line..HEIGHT).step_by(2).take(count) {
                    screen[line * DOUBLE_BYTES_PER_ROW + column] = byte & 0x7f;
                }
                line += 2 * count;
            }
        }
    }
    Ok(screen)
}

/// A count of 0 stands for 256.
fn run(count: u8) -> usize {
    match count {
        0 => 256,
        n => usize::from(n),
    }
}

/// Lay a picture with gaps over `screen` (`UNPACK.S DELTAEXP`), like the title
/// over the palace.
///
/// It goes down the columns. A byte is drawn; with the top bit set it is
/// instead the length of a run of the next byte, which leaves a gap if that
/// has the top bit set too. `$80`, column, line goes somewhere else; `$ff` is
/// the end.
///
/// # Errors
///
/// [`ParseError::TooShort`] if the data ends before that.
pub fn lay_over(screen: &mut [u8], packed: &[u8]) -> Result<(), ParseError> {
    let mut packed = packed.iter().copied();
    let mut next = || packed.next().ok_or(ParseError::TooShort);
    let (mut column, mut line) = (0, 0);
    // The original stops at column 128, too.
    while column < 128 {
        let (byte, count) = match next()? {
            0xff => break,
            0x80 => {
                (column, line) = (usize::from(next()?), usize::from(next()?));
                continue;
            }
            count @ 0x81.. => (next()?, count & 0x7f),
            byte => (byte, 1),
        };
        for _ in 0..count {
            let spot = screen.get_mut(line * DOUBLE_BYTES_PER_ROW + column);
            if let Some(spot) = spot.filter(|_| byte & 0x80 == 0 && column < DOUBLE_BYTES_PER_ROW) {
                *spot = byte;
            }
            line += 1;
            if line == HEIGHT {
                (column, line) = (column + 1, 0);
            }
        }
    }
    Ok(())
}

/// The princess's room without anybody in it, from the `DRAZ/SS` folder.
///
/// The empty one the game used was only on its disk. Two pictures of the room
/// survive with different things in it, so each fills in for the other.
///
/// # Errors
///
/// [`ParseError::Io`] on read failure; [`ParseError::TooShort`] on bad data.
pub fn princess_room(slides: &Path) -> Result<Vec<u8>, ParseError> {
    let read = |name: &str| unpack(&std::fs::read(slides.join(name))?);
    // The first has the princess and the vizier in it, and the window; the
    // second the hourglass.
    let (mut room, bare) = (read("PAC.ROOM2")?, read("PAC.HG")?);
    for (i, byte) in room.iter_mut().enumerate() {
        if matches!(i % WIDTH, 11..=17 | 24..) {
            *byte = bare[i];
        }
    }
    Ok(room)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn double_screens_unpack_and_overlay() {
        // Column 0: even lines 5, odd lines 6; the others 1.
        let mut packed = vec![0, 0x85, 96, 0x86, 96];
        packed.extend([0x81, 96].repeat(2 * (DOUBLE_BYTES_PER_ROW - 1)));
        let mut screen = unpack_double(&packed).unwrap();
        let at = |x: usize, y: usize| y * DOUBLE_BYTES_PER_ROW + x;
        assert_eq!(
            (screen[at(0, 2)], screen[at(0, 191)], screen[at(79, 7)]),
            (5, 6, 1)
        );
        assert!(unpack_double(&packed[..packed.len() - 1]).is_err());

        // At column 3, line 190: 9, a gap of two, then 8 in the next column.
        let over = [0x80, 3, 190, 9, 0x82, 0xff, 8, 0xff];
        lay_over(&mut screen, &over).unwrap();
        let seen = [at(3, 190), at(3, 191), at(4, 0), at(4, 1), at(4, 2)].map(|i| screen[i]);
        assert_eq!(seen, [9, 1, 1, 8, 1]);
        assert!(lay_over(&mut screen, &[0x82]).is_err());
    }

    #[test]
    fn packed_screens_unpack_to_their_last_byte() {
        for name in ["SS/PAC.SS0", "SS/PAC.ROOM2", "SS/PAC.SS4"] {
            let packed = std::fs::read(draz_dir().join(name)).expect("readable");
            assert_eq!(unpack(&packed).expect(name).len(), WIDTH * HEIGHT);
            assert!(unpack(&packed[..packed.len() / 2]).is_err(), "{name}");
        }
    }

    fn draz_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vendor/pop-apple2/04 Support/DRAZ")
    }

    #[test]
    fn wrong_size_rejected() {
        let err = from_bytes(&[0u8; 100]).unwrap_err();
        assert!(matches!(err, ParseError::WrongSize(100)));
    }

    #[test]
    fn ss0_is_a_valid_screen() {
        let p = draz_dir().join("SS/SS0");
        let arr = from_file(&p).expect("SS0 readable");
        assert_eq!(arr.len(), HIRES_PAGE_BYTES);
    }
}
