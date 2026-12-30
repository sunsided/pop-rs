//! Calmer colours for a finished picture. The Apple II knows only a few, and
//! they glare on a modern screen. Its artists mixed more of them from patterns of
//! dots, which ran together on the monitors of the time; here they do again.

use crate::hires::Frame;

type Rgb = [f32; 3];

/// What black and white become.
const DARK: Rgb = [14.0, 15.0, 24.0];
const LIGHT: Rgb = [244.0, 236.0, 220.0];
/// What the pure hues become, from red on, 30 degrees apart: red, orange,
/// yellow, lime, green, mint, cyan, azure, blue, violet, magenta, rose.
const HUES: [Rgb; 12] = [
    [196.0, 66.0, 62.0],
    [224.0, 134.0, 72.0],
    [226.0, 182.0, 92.0],
    [142.0, 170.0, 84.0],
    [84.0, 148.0, 96.0],
    [70.0, 150.0, 128.0],
    [82.0, 152.0, 164.0],
    [78.0, 122.0, 168.0],
    [74.0, 88.0, 150.0],
    [112.0, 84.0, 152.0],
    [164.0, 88.0, 146.0],
    [200.0, 90.0, 110.0],
];

/// Colours closer than this, in each part, count as alike.
const ALIKE: u8 = 70;
/// Dots that differ less than this are no pattern.
const FLAT: u8 = 20;

/// Give `frame` the modern colours, and melt its patterns of dots.
pub fn modernize(frame: &mut Frame) {
    // Neighbours are often alike.
    let mut last = ([0; 3], modern([0; 3]));
    for pixel in frame.pixels.chunks_exact_mut(4) {
        let old = [pixel[0], pixel[1], pixel[2]];
        if old != last.0 {
            last = (old, modern(old));
        }
        pixel[..3].copy_from_slice(&last.1);
    }
    // Once more for patterns of patterns.
    melt(frame);
    melt(frame);
}

/// Mix each dot with its neighbours where every other one is alike, in a row or
/// in a column. Edges stay as they are.
fn melt(frame: &mut Frame) {
    let (width, height) = (frame.width as usize, frame.height as usize);
    let old = frame.pixels.clone();
    let part = |x: usize, y: usize, i: usize| old[(y * width + x) * 4 + i];
    let distance = |a: (usize, usize), b: (usize, usize)| {
        let parts = (0..3).map(|i| part(a.0, a.1, i).abs_diff(part(b.0, b.1, i)));
        parts.max().unwrap_or(0)
    };
    for y in 0..height {
        for x in 0..width {
            let here = (x, y);
            // Two steps each way, not past the borders.
            let row = [
                (x.saturating_sub(2), y),
                (x.saturating_sub(1), y),
                ((x + 1).min(width - 1), y),
                ((x + 2).min(width - 1), y),
            ];
            let column = [
                (x, y.saturating_sub(2)),
                (x, y.saturating_sub(1)),
                (x, (y + 1).min(height - 1)),
                (x, (y + 2).min(height - 1)),
            ];
            let pattern = [row, column].into_iter().find(|[far, near, next, beyond]| {
                distance(*near, *next) < ALIKE
                    && distance(here, *near) >= FLAT
                    && (distance(here, *far) < ALIKE || distance(here, *beyond) < ALIKE)
            });
            let Some([_, near, next, _]) = pattern else {
                continue;
            };
            for i in 0..3 {
                let [a, b, c] = [near, here, next].map(|(x, y)| u16::from(part(x, y, i)));
                let [mixed, _] = ((a + 2 * b + c) / 4).to_le_bytes();
                frame.pixels[(y * width + x) * 4 + i] = mixed;
            }
        }
    }
}

/// A colour is so much white, so much of a pure hue, and the rest black. Mix
/// it anew from their replacements.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn modern(old: [u8; 3]) -> [u8; 3] {
    let [r, g, b] = old.map(|part| f32::from(part) / 255.0);
    let (most, white) = (r.max(g).max(b), r.min(g).min(b));
    let pure = most - white;
    let top = old.iter().max();
    // In steps of 30 degrees.
    let hue = if old.iter().min() == top {
        0.0
    } else if top == Some(&old[0]) {
        (2.0 * (g - b) / pure).rem_euclid(12.0)
    } else if top == Some(&old[1]) {
        4.0 + 2.0 * (b - r) / pure
    } else {
        8.0 + 2.0 * (r - g) / pure
    };
    let (at, part) = (hue as usize, hue.fract());
    let (from, to) = (HUES[at % 12], HUES[(at + 1) % 12]);
    std::array::from_fn(|i| {
        let colour = from[i] + (to[i] - from[i]) * part;
        // `as` keeps it within a byte.
        (DARK[i] * (1.0 - most) + LIGHT[i] * white + colour * pure).round() as u8
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(rgb: Rgb) -> [u8; 3] {
        rgb.map(|part| part.to_string().parse().unwrap())
    }

    #[test]
    fn replaces_black_white_and_the_hues() {
        assert_eq!(modern([0; 3]), bytes(DARK));
        assert_eq!(modern([255; 3]), bytes(LIGHT));
        for (old, hue) in [
            ([255, 0, 0], 0),
            ([255, 255, 0], 2),
            ([0, 255, 0], 4),
            ([0, 255, 255], 6),
            ([0, 0, 255], 8),
            ([255, 0, 255], 10),
        ] {
            assert_eq!(modern(old), bytes(HUES[hue]), "{old:?}");
        }
        // Just below red, the circle closes.
        assert!(modern([255, 0, 1])[0].abs_diff(196) < 3);
    }

    #[test]
    fn melts_dots_but_not_edges() {
        // A chequered left half, a black right half.
        let dot = |x: u32, y: u32| if x < 8 && (x + y) % 2 == 0 { 255 } else { 0 };
        let dots = (0..8 * 16).map(|i| dot(i % 16, i / 16));
        let mut frame = Frame {
            width: 16,
            height: 8,
            pixels: dots.flat_map(|part| [part, part, part, 255]).collect(),
        };
        modernize(&mut frame);
        let red = |x: u32| frame.pixel(x, 4).unwrap()[0];
        assert!((2..6).all(|x| red(x).abs_diff(red(3)) < 5), "even");
        assert!((100..160).contains(&red(3)), "half way");
        assert!((9..16).all(|x| red(x) == bytes(DARK)[0]), "untouched");
    }

    #[test]
    fn keeps_size_and_alpha() {
        let mut frame = Frame {
            width: 2,
            height: 1,
            pixels: vec![0, 0, 0, 255, 255, 255, 255, 7],
        };
        modernize(&mut frame);
        assert_eq!(frame.pixels, [14, 15, 24, 255, 244, 236, 220, 7]);
    }
}
