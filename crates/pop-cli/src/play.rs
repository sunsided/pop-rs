//! `pop play` — windowed game host (Path B, #79 / #91).
//!
//! The first runtime milestone: open a real window, run a frame loop,
//! and display a 280×192 [`pop_assets::hires::Frame`] scaled up with
//! nearest-neighbour pixels. The gameplay logic lives in the
//! [`pop_rs::World`] engine; this file is only the host shell — asset
//! loading, the eframe window, the input map, and the blit.
//!
//! It starts with the title sequence, or in the level asked for, and loads
//! the next level when the engine wants it ([`World::wanted_level`]).
//!
//! The arrow keys move him, Shift is the button. The other keys are those of
//! the original (`SPECIALK.S LegitKeys`): Esc freezes the game, and Esc again
//! moves it on by one tick; Space shows the time left; Ctrl-A starts the level
//! over and Ctrl-R the whole game; Ctrl-S turns the sound off and on, Ctrl-N the
//! music; Ctrl-G
//! saves the game (from level 3 on) and Ctrl-L, during the title sequence,
//! goes on with it; Ctrl-P switches to modern colours and back (not in the
//! original); typing SKIP leads to the next level (up to 4).

use std::num::NonZero;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::anyhow;
use clap::Args as ClapArgs;
use eframe::egui::{self, Color32, ColorImage, Pos2, Rect, Stroke, TextureHandle, Vec2};

use pop_assets::bgdata::Biome;
use pop_assets::discovery;
use pop_assets::disk::Disk;
use pop_assets::draz::image_table::ImageTable;
use pop_assets::draz::screen;
use pop_assets::hires::RenderMode;
use pop_assets::level::Level;
use pop_assets::palette;
use pop_assets::scene::BiomeTables;
use pop_rs::backend::InputState;
use pop_rs::sound::play_clicks;
use pop_rs::{Mode, PrinceDebug, SavedGame, Sound, StoryArt, World, TICK};
use rodio::buffer::SamplesBuffer;
use rodio::{DeviceSinkBuilder, MixerDeviceSink, Player};

/// Arguments for the `play` subcommand.
#[derive(Debug, ClapArgs)]
pub struct Args {
    /// POP data root to load from. Overrides discovery. Should be a
    /// directory containing `Levels/` and `DRAZ/`.
    #[arg(value_name = "PATH")]
    pub path: Option<PathBuf>,
    /// Level to start in (the `LEVEL{n}` file suffix). Without it the
    /// opening scene and the demo play until a key is pressed.
    #[arg(long)]
    pub level: Option<u8>,
    /// Image of the game's 3.5" disk (`.po`, `.2mg` or `.woz`), for the music and the
    /// title pictures.
    #[arg(long, value_name = "IMAGE")]
    pub disk: Option<PathBuf>,
    /// Render in monochrome instead of the NTSC artifact palette.
    #[arg(long)]
    pub mono: bool,
    /// Start with calmer, modern colours and solid surfaces instead of dots
    /// and torchlight (Ctrl-P in the game).
    #[arg(long)]
    pub modern: bool,
}

/// Run the `play` subcommand.
///
/// # Errors
///
/// Bubbles up data-root discovery, level-parse, and sprite-load
/// failures, plus the eframe initialisation error.
pub fn run(args: &Args) -> anyhow::Result<()> {
    let root = match &args.path {
        Some(p) => p.clone(),
        None => discovery::primary_data_root()
            .map(|r| r.path)
            .ok_or_else(|| anyhow!("no POP data root found; pass one as an argument"))?,
    };

    let mode = if args.mono {
        RenderMode::Monochrome
    } else {
        RenderMode::NtscColor
    };
    let number = args.level.unwrap_or(1);
    let (level, tables, guards) = load_level(&root, number)?;
    let mut world = World::new(number, level, tables);
    let chtabs = load_chtabs(&root, guards);
    if chtabs.iter().any(Option::is_some) {
        world = world.with_chtabs(chtabs);
    }
    match load_story(&root) {
        Ok(art) => world = world.with_story(art),
        Err(e) => eprintln!("no story scenes: {e:#}"),
    }
    if let Some(path) = &args.disk {
        let disk = Disk::from_file(path).map_err(|e| anyhow!("{}: {e}", path.display()))?;
        world = world.with_disk(disk.songs(), disk.pictures()?);
    }
    if args.level.is_none() {
        world.show_title();
    }
    let mut app = GameApp::new(root, world, mode);
    app.modern = args.modern;

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Prince of Persia")
            .with_inner_size([
                f32::from(FRAME_W) * DEFAULT_SCALE,
                f32::from(FRAME_H) * DEFAULT_SCALE,
            ]),
        ..Default::default()
    };
    eframe::run_native("pop play", options, Box::new(|_cc| Ok(Box::new(app))))
        .map_err(|e| anyhow!("eframe failed to launch: {e}"))
}

/// Load level `number`, its scenery, and the guards there (`MISC.S chset`),
/// if their art is there.
fn load_level(
    root: &std::path::Path,
    number: u8,
) -> anyhow::Result<(Level, BiomeTables, Option<ImageTable>)> {
    let levels_dir = discovery::levels_dir_in(root)
        .ok_or_else(|| anyhow!("no Levels/ directory under {}", root.display()))?;
    let path = levels_dir.join(format!("LEVEL{number}"));
    let level =
        Level::from_file(&path).map_err(|e| anyhow!("failed to load {}: {e}", path.display()))?;
    let biome = Biome::for_level(usize::from(number))
        .ok_or_else(|| anyhow!("LEVEL{number} has no biome mapping"))?;
    let guards = match number {
        3 => "SKEL",
        6 => "FAT",
        12 => "SHAD",
        13 | 14 => "VIZ",
        _ => "GD",
    };
    let guards = discovery::draz_dir_in(root)
        .map(|d| d.join("I").join(format!("IMG.CHTAB4.{guards}")))
        .and_then(|path| ImageTable::from_file(path).ok());
    let tables = BiomeTables::load(root, biome)
        .map_err(|e| anyhow!("failed to load {} sprites: {e}", biome.name()))?;
    Ok((level, tables, guards))
}

/// Load the character sprite tables (`IMG.CHTAB1..8`) from `DRAZ/I` for the
/// animation engine to index by frame (`pop_assets::anim::frame_sprite`).
/// Slot `i` holds CHTAB `i+1`; a missing table is a `None` slot — non-fatal,
/// an unresolved frame just renders the bare scene rather than refusing to
/// start. CHTAB1-3 and 5 carry the kid, slot 4 the level's `guards`.
fn load_chtabs(root: &std::path::Path, guards: Option<ImageTable>) -> Vec<Option<ImageTable>> {
    let Some(dir) = discovery::draz_dir_in(root).map(|d| d.join("I")) else {
        return Vec::new();
    };
    let load = |name: &str| ImageTable::from_file(dir.join(name)).ok();
    vec![
        load("IMG.CHTAB1"),
        load("IMG.CHTAB2"),
        load("IMG.CHTAB3"),
        guards,
        load("IMG.CHTAB5"),
        load("IMG.CHTAB6.A"),
        load("IMG.CHTAB7"),
        load("IMG.CHTAB8"),
    ]
}

/// Load what the scenes in the princess's room are drawn with.
fn load_story(root: &std::path::Path) -> anyhow::Result<StoryArt> {
    let draz = discovery::draz_dir_in(root).ok_or_else(|| anyhow!("no DRAZ/ directory"))?;
    let cast = |name| ImageTable::from_file(draz.join("I").join(name));
    Ok(StoryArt {
        room: screen::princess_room(&draz.join("SS"))?,
        cast: [cast("IMG.CHTAB6.A")?, cast("IMG.CHTAB6.B")?],
    })
}

/// POP's hi-res frame is 280×192; the window opens at this integer
/// scale and letterboxes any leftover space.
const FRAME_W: u16 = 280;
const FRAME_H: u16 = 192;
const DEFAULT_SCALE: f32 = 3.0;

/// eframe application: owns the engine and the GPU texture for the
/// current frame, re-uploading only when the displayed room changes.
#[allow(clippy::struct_excessive_bools)] // independent switches
struct GameApp {
    /// Where the next levels are loaded from.
    root: PathBuf,
    world: World,
    mode: RenderMode,
    /// Modern colours instead of the original ones.
    modern: bool,
    texture: Option<TextureHandle>,
    /// Where the sound goes, if there is a device for it.
    speaker: Option<MixerDeviceSink>,
    /// Wall-clock time of the last logic tick; `None` until the first.
    last_tick: Option<Instant>,
    /// Arrow keys seen since the last logic tick, so a tap that starts and
    /// ends between two ticks still counts.
    arrows: InputState,
    /// Debug overlay (cell grid, the Prince's foot mark and figure edges),
    /// toggled with `G`.
    debug: bool,
    /// Frozen until a key is pressed.
    paused: bool,
    /// The sound is off, or only the music.
    muted: bool,
    no_music: bool,
    /// The song that plays, and its number ([`World::song`]).
    song: Option<(u32, Player)>,
    /// The last letters typed, for the magic word.
    typed: String,
}

/// Where the saved game is kept.
fn save_path() -> anyhow::Result<PathBuf> {
    let var = |name| std::env::var_os(name).filter(|v| !v.is_empty());
    let data = var("XDG_DATA_HOME")
        .or_else(|| var("APPDATA"))
        .map(PathBuf::from)
        .or_else(|| var("HOME").map(|home| PathBuf::from(home).join(".local/share")))
        .ok_or_else(|| anyhow!("no home directory"))?;
    Ok(data.join("pop-rs").join("savegame"))
}

fn write_save(game: SavedGame) -> anyhow::Result<()> {
    let path = save_path()?;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    Ok(std::fs::write(path, game.to_bytes())?)
}

fn read_save() -> anyhow::Result<SavedGame> {
    let path = save_path()?;
    let bytes = std::fs::read(&path).map_err(|e| anyhow!("{}: {e}", path.display()))?;
    SavedGame::from_bytes(&bytes).ok_or_else(|| anyhow!("{} is damaged", path.display()))
}

const MONO: NonZero<u16> = NonZero::new(1).unwrap();
const RATE: NonZero<u32> = NonZero::new(44_100).unwrap();

/// Without a sound device the game is silent.
fn open_speaker() -> Option<MixerDeviceSink> {
    let mut speaker = DeviceSinkBuilder::open_default_sink()
        .inspect_err(|e| eprintln!("no sound: {e}"))
        .ok()?;
    speaker.log_on_drop(false);
    Some(speaker)
}

impl GameApp {
    fn new(root: PathBuf, world: World, mode: RenderMode) -> Self {
        Self {
            root,
            world,
            mode,
            modern: false,
            texture: None,
            speaker: open_speaker(),
            last_tick: None,
            arrows: InputState::default(),
            debug: false,
            paused: false,
            muted: false,
            no_music: false,
            song: None,
            typed: String::new(),
        }
    }

    /// Obey the keys other than those that move him. `true` if the game is to
    /// go on by a single tick although it is frozen.
    fn obey_keys(&mut self, ctx: &egui::Context) -> bool {
        let (ctrl, pressed, typed) = ctx.input(|i| {
            let key = |e: &egui::Event| match e {
                egui::Event::Key {
                    key,
                    pressed: true,
                    repeat: false,
                    ..
                } => Some(*key),
                _ => None,
            };
            let text = |e: &egui::Event| match e {
                egui::Event::Text(text) => Some(text.to_uppercase()),
                _ => None,
            };
            let events = &i.events;
            (
                i.modifiers.ctrl,
                events.iter().filter_map(key).collect::<Vec<_>>(),
                events.iter().filter_map(text).collect::<String>(),
            )
        });
        let step = self.paused && pressed.contains(&egui::Key::Escape);
        if !pressed.is_empty() {
            self.paused = pressed.contains(&egui::Key::Escape);
        }
        for key in pressed {
            match key {
                egui::Key::Space => self.world.show_time(),
                egui::Key::G if !ctrl => self.debug = !self.debug,
                egui::Key::A if ctrl => self.world.restart(),
                egui::Key::R if ctrl => self.world.show_title(),
                egui::Key::S if ctrl => self.muted = !self.muted,
                egui::Key::P if ctrl => self.modern = !self.modern,
                egui::Key::N if ctrl => self.no_music = !self.no_music,
                egui::Key::G => match self.world.save().map(write_save) {
                    Some(Ok(())) => {}
                    Some(Err(e)) => eprintln!("cannot save the game: {e:#}"),
                    None => self.play_sounds(&[Sound::Splat]),
                },
                egui::Key::L if ctrl && self.world.mode() == Mode::Title => match read_save() {
                    Ok(game) => self.world.resume(game),
                    Err(e) => eprintln!("no saved game: {e:#}"),
                },
                _ => {}
            }
        }
        self.world.mute_music(self.muted || self.no_music);
        for letter in typed.chars() {
            self.typed.push(letter);
            if self.typed.ends_with("SKIP") {
                self.world.skip_level();
                self.typed.clear();
            }
        }
        // Nothing longer than the word is needed.
        if self.typed.chars().count() > 64 {
            self.typed.clear();
        }
        step
    }

    /// Play `sounds` one after the other, like the original.
    fn play_sounds(&self, sounds: &[Sound]) {
        let samples: Vec<f32> = sounds.iter().flat_map(|s| s.samples(RATE.get())).collect();
        if let Some(speaker) = self
            .speaker
            .as_ref()
            .filter(|_| !samples.is_empty() && !self.muted)
        {
            speaker.mixer().add(SamplesBuffer::new(MONO, RATE, samples));
        }
    }

    /// Start or stop the song as the engine has it. It pauses with the game.
    fn play_song(&mut self) {
        let playing = self.world.song();
        let now = playing.map(|(number, _)| number);
        if self.song.as_ref().map(|(number, _)| *number) != now {
            // Dropping the player stops it.
            self.song = playing
                .zip(self.speaker.as_ref())
                .map(|((number, clicks), speaker)| {
                    let player = Player::connect_new(speaker.mixer());
                    let samples = play_clicks(clicks, RATE.get());
                    player.append(SamplesBuffer::new(MONO, RATE, samples));
                    (number, player)
                });
        }
        if let Some((_, player)) = &self.song {
            if self.paused {
                player.pause();
            } else {
                player.play();
            }
        }
    }

    /// Re-render the current world state and upload it to the texture.
    fn refresh_texture(&mut self, ctx: &egui::Context) {
        let Some(mut frame) = self.world.render(self.mode) else {
            return;
        };
        if self.modern {
            palette::modernize(&mut frame);
            if self.world.in_room() {
                palette::light(&mut frame, &self.world.flames(), self.world.frame());
            }
            if let Some(letters) = self.world.letters() {
                palette::write(&mut frame, &letters);
            }
        }
        let size = [
            usize::try_from(frame.width).unwrap_or(0),
            usize::try_from(frame.height).unwrap_or(0),
        ];
        let image = ColorImage::from_rgba_unmultiplied(size, &frame.pixels);
        self.texture = Some(ctx.load_texture("pop-frame", image, egui::TextureOptions::NEAREST));
    }
}

impl eframe::App for GameApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let arrows = &mut self.arrows;
        let shift = ctx.input(|i| {
            let hit = |key| i.key_down(key) || i.key_pressed(key);
            arrows.left |= hit(egui::Key::ArrowLeft);
            arrows.right |= hit(egui::Key::ArrowRight);
            arrows.up |= hit(egui::Key::ArrowUp);
            arrows.down |= hit(egui::Key::ArrowDown);
            i.modifiers.shift
        });
        let step = self.obey_keys(ctx);

        // Advance the world at a fixed cadence rather than at the host
        // repaint rate. egui can call `update` far more often than the
        // logic should step; `request_repaint_after(TICK)` below keeps
        // it ticking without busy-spinning. (Mirrors the editor's
        // ANIM_STEP gate.)
        let now = Instant::now();
        let waiting = self.last_tick.is_some_and(|t| now.duration_since(t) < TICK);
        if step || !(waiting || self.paused) {
            self.last_tick = Some(now);
            let arrows = std::mem::take(&mut self.arrows);
            self.world.tick(InputState { shift, ..arrows });
            self.play_sounds(self.world.sounds());
            if let Some(number) = self.world.wanted_level() {
                match load_level(&self.root, number) {
                    Ok((level, tables, guards)) => self.world.enter(number, level, tables, guards),
                    Err(e) => {
                        eprintln!("cannot go on: {e:#}");
                        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                    }
                }
            }
            // The world is dynamic now (the Prince moves), so re-render
            // every tick — not just when the room changes.
            self.refresh_texture(ctx);
        }

        self.play_song();

        egui::CentralPanel::default()
            .frame(egui::Frame::none().fill(Color32::BLACK))
            .show(ctx, |ui| {
                let Some(texture) = &self.texture else { return };
                let avail = ui.available_size();
                let scale = (avail.x / f32::from(FRAME_W))
                    .min(avail.y / f32::from(FRAME_H))
                    .floor()
                    .max(1.0);
                let draw = Vec2::new(f32::from(FRAME_W) * scale, f32::from(FRAME_H) * scale);
                let origin = ui.min_rect().min + ((avail - draw) * 0.5).max(Vec2::ZERO);
                let rect = Rect::from_min_size(origin, draw);
                ui.painter().image(
                    texture.id(),
                    rect,
                    Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                    Color32::WHITE,
                );
                if self.debug {
                    draw_debug_overlay(ui, &self.world.prince_debug(), origin, draw, scale);
                }
            });

        // Wake again in time for the next logic tick (no busy-spin).
        ctx.request_repaint_after(TICK);
    }
}

/// Draw the debug overlay over the scaled frame: a dim-yellow cell grid, the
/// edges of the Prince's drawn figure (magenta), his foot mark (green), which
/// decides what tile he stands on, and his feet line (white).
#[allow(clippy::cast_precision_loss)]
fn draw_debug_overlay(ui: &egui::Ui, d: &PrinceDebug, origin: Pos2, draw: Vec2, scale: f32) {
    let painter = ui.painter();
    let (top, bot) = (origin.y, origin.y + draw.y);
    let sx = |px: i32| origin.x + px as f32 * scale;
    // Guard the grid divisor (`cell_w` is always 28 today, but it's a plain
    // public field — a zero would panic the loop).
    if d.cell_w > 0 {
        for c in 0..=i32::from(FRAME_W) / d.cell_w {
            painter.vline(
                sx(c * d.cell_w),
                top..=bot,
                Stroke::new(1.0_f32, Color32::from_rgb(80, 80, 0)),
            );
        }
    }
    let magenta = Color32::from_rgb(255, 0, 255);
    painter.vline(sx(d.fig_left), top..=bot, Stroke::new(1.0_f32, magenta));
    painter.vline(sx(d.fig_right), top..=bot, Stroke::new(1.0_f32, magenta));
    painter.vline(
        sx(d.x),
        top..=bot,
        Stroke::new(1.5_f32, Color32::from_rgb(0, 255, 0)),
    );
    let fy = origin.y + d.feet_y as f32 * scale;
    painter.hline(
        origin.x..=origin.x + draw.x,
        fy,
        Stroke::new(1.0_f32, Color32::WHITE),
    );
}
