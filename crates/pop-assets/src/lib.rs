//! Asset extraction for Prince of Persia (Apple II).
//!
//! Pure-data library — file-format readers for the bundled game files
//! and (eventually) on-disk resources. No UI, no host I/O beyond
//! `std::fs`.
//!
//! Levels, sprites and animations come from the vendored sources. The title
//! pictures and the songs exist only on the game's disk, see [`disk`].

#![cfg_attr(not(test), warn(missing_docs))]

pub mod anim;
pub mod bgdata;
pub mod discovery;
pub mod disk;
pub mod draz;
pub mod hires;
pub mod level;
pub mod palette;
pub mod scene;
pub mod sprite;
