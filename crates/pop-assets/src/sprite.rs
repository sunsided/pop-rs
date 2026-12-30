//! Character-sprite compositing.
//!
//! The background scene comes from [`crate::scene`]; characters (the
//! Prince, guards) are a separate layer: [`draw_character`] writes them into
//! the room's **hi-res byte buffer** *before* NTSC decode.

// Frame coordinates are bounded (≤ 280×192 + small sprite deltas);
// i32 ↔ u32 casts here are exact for the inputs this module sees.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use crate::draz::image_table::Image;

/// The mask a sprite byte is laid down with (`HRTABLES.S MASKTAB`): every lit
/// pixel also blanks its two neighbours, which outlines the sprite in black.
pub(crate) fn mask_of(b: u8) -> u8 {
    let b = b & 0x7f;
    !(b | b << 1 | b >> 1) | 0x80
}

/// A sprite in its place in the scene.
#[derive(Clone, Copy)]
pub struct Cel<'a> {
    /// What to draw.
    pub image: &'a Image,
    /// Pixel of its left edge.
    pub x: i32,
    /// Its lowest scan-line.
    pub bottom: i32,
    /// Mirrored left to right.
    pub flip: bool,
    /// Rows above this one are left alone.
    pub crop_top: i32,
    /// Only bytes in this range are drawn.
    pub columns: (i32, i32),
    /// Inverts what is behind it, like the shadow.
    pub xor: bool,
}

/// Lay a character sprite into a top-down hi-res byte buffer (`HIRES.S
/// LayMask`). Unlit pixels away from lit ones stay transparent.
///
/// Compositing in byte space, before [`crate::hires`] decodes the buffer,
/// keeps every pixel's NTSC artifact colour tied to its true screen column.
pub fn draw_character(dst: &mut [u8], dst_width_bytes: usize, cel: &Cel) {
    let Cel {
        image: img,
        x,
        bottom,
        flip: flip_h,
        crop_top,
        columns: (left, right),
        xor,
    } = *cel;
    let w = usize::from(img.width_bytes);
    if w == 0 {
        return;
    }
    let (first, shift) = (x.div_euclid(7), x.rem_euclid(7));
    let shown = left.max(0)..right.min(dst_width_bytes as i32);
    // Bitmaps are stored bottom row first.
    for (row, y) in img.bitmap.chunks_exact(w).zip((0..=bottom).rev()) {
        if y < crop_top {
            break;
        }
        // Pixels carried into the next byte; the mask starts out transparent.
        let (mut lit, mut clear) = (0u32, (1u32 << shift) - 1);
        for i in 0..=w {
            let src = match (i < w, flip_h) {
                (false, _) => None,
                (true, false) => Some(row[i]),
                (true, true) => Some(mirror_byte(row[w - 1 - i])),
            };
            lit |= src.map_or(0, |b| u32::from(b & 0x7f)) << shift;
            clear |= src.map_or(0x7f, |b| u32::from(mask_of(b) & 0x7f)) << shift;
            let bx = first + i as i32;
            if shown.contains(&bx) {
                if let Some(out) = dst.get_mut(y as usize * dst_width_bytes + bx as usize) {
                    if xor {
                        *out ^= lit as u8 & 0x7f;
                    } else if i < w || shift > 0 {
                        *out = (*out & (clear as u8 | 0x80)) | (lit as u8 & 0x7f) | 0x80;
                    }
                }
            }
            lit >>= 7;
            clear >>= 7;
        }
    }
}

/// Mirror one hi-res byte horizontally: reverse the 7 pixel bits (bit 0 =
/// leftmost pixel) and keep bit 7 (the palette / half-dot bit).
#[must_use]
pub fn mirror_byte(b: u8) -> u8 {
    let reversed_7 = (b & 0x7f).reverse_bits() >> 1;
    (b & 0x80) | (reversed_7 & 0x7f)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mirror_byte_reverses_pixels_keeps_palette() {
        // bit 0 (leftmost pixel) → bit 6 (rightmost).
        assert_eq!(mirror_byte(0b000_0001), 0b100_0000);
        assert_eq!(mirror_byte(0b100_0000), 0b000_0001);
        // Palette/high bit preserved; pixel bits reversed.
        assert_eq!(mirror_byte(0b1000_0001), 0b1100_0000);
        // Symmetric pattern is its own mirror.
        assert_eq!(mirror_byte(0b000_1000), 0b000_1000);
    }

    #[test]
    fn draw_character_shifts_mirrors_masks_and_crops() {
        // One row; only the leftmost pixel of the left byte is lit.
        let img = Image {
            width_bytes: 2,
            height: 1,
            bitmap: vec![0x81, 0x80],
        };
        let draw = |x, flip, crop_top, crop_right| {
            let mut buf = [0xffu8; 8]; // two all-white rows of four bytes
            let cel = Cel {
                image: &img,
                x,
                bottom: 1,
                flip,
                crop_top,
                columns: (0, crop_right),
                xor: false,
            };
            draw_character(&mut buf, 4, &cel);
            assert_eq!(buf[..4], [0xff; 4], "only the bottom row is touched");
            [buf[4], buf[5], buf[6], buf[7]]
        };
        // Lit pixel 7 + 3 keeps its place; its right neighbour turns black.
        assert_eq!(draw(10, false, 0, 40), [0xff, !(1 << 4), 0xff, 0xff]);
        // Mirrored: the pixel becomes the box's last one, 10 + 13 = 23.
        assert_eq!(draw(10, true, 0, 40), [0xff, 0xff, 0xff, !(1 << 1)]);
        assert_eq!(draw(10, false, 2, 40), [0xff; 4], "hidden by a ceiling");
        assert_eq!(draw(10, false, 0, 1), [0xff; 4], "hidden by a wall");
        assert_eq!(draw(-7, false, 0, 40), [0xff; 4], "off the left edge");
    }
}
