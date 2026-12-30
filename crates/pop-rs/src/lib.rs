//! Rust port of the original *Prince of Persia* (Apple II, 1989) game logic.
//!
//! See the repository `README.md` and `docs/architecture.md` for design.

mod actor;
pub mod backend;
pub mod data;
pub mod game;
pub mod modules;
pub mod music;
pub mod sound;
mod story;
pub mod world;

/// How long one tick of [`World::tick`] lasts. About as fast as the original.
pub const TICK: std::time::Duration = std::time::Duration::from_millis(55);

pub use game::Game;
pub use sound::Sound;
pub use story::StoryArt;
pub use world::{Mode, PrinceDebug, SavedGame, World};
