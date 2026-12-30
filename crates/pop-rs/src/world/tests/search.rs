//! Finds a winning run for a level by trying keys, and writes it to
//! `playthroughs.txt`. For when a change to movement, traps or fights breaks a
//! recorded run on purpose: `task playthroughs`.
//!
//! It keeps a snapshot of every new situation it gets into (where he is, which
//! gates are open, whom he has beaten), picks one that got little attention,
//! and plays on from there with random moves.

use super::*;
use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

const FILE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/src/world/playthroughs.txt");

/// The keys held in one tick, as bits.
type Keys = u8;
const L: Keys = 1;
const R: Keys = 2;
const U: Keys = 4;
const D: Keys = 8;
const S: Keys = 16;

fn input(keys: Keys) -> InputState {
    InputState {
        left: keys & L > 0,
        right: keys & R > 0,
        up: keys & U > 0,
        down: keys & D > 0,
        shift: keys & S > 0,
    }
}

/// The run as a line of `playthroughs.txt`, without the level.
fn write_down(run: &[Keys]) -> String {
    let step = |held: &[Keys]| {
        let names = [(L, 'L'), (R, 'R'), (U, 'U'), (D, 'D'), (S, 'S')];
        let names = names.iter().filter(|(key, _)| held[0] & key > 0);
        names.map(|(_, c)| *c).collect::<String>() + &held.len().to_string()
    };
    let steps: Vec<_> = run.chunk_by(|a, b| a == b).map(step).collect();
    steps.join(" ")
}

/// Random numbers (xorshift).
struct Dice(u64);

impl Dice {
    /// A number below `n`.
    fn roll(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 20) as usize % n
    }

    fn one_in(&mut self, n: usize) -> bool {
        self.roll(n) == 0
    }

    fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.roll(from.len())]
    }
}

/// All of a [`World`] that changes while he plays a level.
struct Snapshot {
    level: Level,
    progress: Progress,
    moving: Vec<Moving>,
    slabs: Vec<Slab>,
    kid: Actor,
    foe: Option<Actor>,
    duel: Duel,
    posts: Vec<Option<Post>>,
    message: Option<(Notice, u8)>,
    tell_time: bool,
    prev: InputState,
    frame: u64,
    /// `exit_open`, `merge_ticks`, `cut_ticks`, `seen`.
    counts: [u8; 4],
}

impl Snapshot {
    fn save(w: &World) -> Self {
        Self {
            level: w.level.clone(),
            progress: w.progress.clone(),
            moving: w.moving.clone(),
            slabs: w.slabs.clone(),
            kid: w.kid.clone(),
            foe: w.foe.clone(),
            duel: w.duel.clone(),
            posts: w.posts.clone(),
            message: w.message,
            tell_time: w.tell_time,
            prev: w.prev,
            frame: w.frame,
            counts: [w.exit_open, w.merge_ticks, w.cut_ticks, w.seen],
        }
    }

    /// Go back to it. Only from a tick that did not win.
    fn load(&self, w: &mut World) {
        w.level.clone_from(&self.level);
        w.progress.clone_from(&self.progress);
        w.moving.clone_from(&self.moving);
        w.slabs.clone_from(&self.slabs);
        w.kid.clone_from(&self.kid);
        w.foe.clone_from(&self.foe);
        w.duel.clone_from(&self.duel);
        w.posts.clone_from(&self.posts);
        (w.message, w.tell_time) = (self.message, self.tell_time);
        (w.prev, w.frame) = (self.prev, self.frame);
        [w.exit_open, w.merge_ticks, w.cut_ticks, w.seen] = self.counts;
    }
}

fn dead(w: &World) -> bool {
    w.kid.strength <= 0 || !w.kid.alive || w.kid.room == 0
}

/// What makes a situation worth a snapshot of its own.
fn situation(w: &World) -> u64 {
    let kid = &w.kid;
    let pose = match kid.frame {
        15 => 0,
        109 => 1,
        87..=99 => 2,
        158 | 170 | 171 => 3,
        135..=149 => 4,
        _ => 5,
    };
    let mut hash = DefaultHasher::new();
    (kid.room, kid.col, kid.row, kid.facing_left, pose).hash(&mut hash);
    for (r, room) in (1..).zip(&w.level.rooms) {
        for (i, tile) in room.tiles.iter().enumerate() {
            let gate = match tile.kind {
                TileKind::Gate if r == kid.room => tile.modifier / 48,
                TileKind::Gate => u8::from(tile.modifier > 150),
                _ => 0,
            };
            let thing = matches!(tile.kind, TileKind::Flask | TileKind::Sword);
            if r == kid.room || gate > 0 || thing {
                (r, i, tile.kind as u8, gate).hash(&mut hash);
            }
        }
    }
    let jammed = (0..=255).filter(|&link| w.level.plate_timer(link) == 31);
    let beaten = w.posts.iter().flatten().filter(|post| post.is_dead());
    let foe = w.foe.as_ref().map(|f| (f.alive, f.strength / 2));
    (jammed.count(), beaten.count(), foe).hash(&mut hash);
    (w.exit_open > 0, w.exit_open / 50).hash(&mut hash);
    (w.duel.has_sword, w.duel.merged).hash(&mut hash);
    kid.max_strength.hash(&mut hash);
    hash.finish()
}

/// How far all gates are open together: more leaves him more time.
fn gates(w: &World) -> u32 {
    let tiles = w.level.rooms.iter().flat_map(|room| &room.tiles);
    let gates = tiles.filter(|tile| tile.kind == TileKind::Gate);
    gates.map(|gate| u32::from(gate.modifier)).sum()
}

/// A situation he got into.
struct Place {
    snapshot: Snapshot,
    /// The place he came from, and the keys since.
    from: usize,
    keys: Vec<Keys>,
    visits: u32,
    gates: u32,
}

/// Keys for a random move.
fn random_move(dice: &mut Dice, facing_left: bool) -> Vec<Keys> {
    let (ahead, back) = if facing_left { (L, R) } else { (R, L) };
    let shift = |dice: &mut Dice| if dice.one_in(2) { S } else { 0 };
    let mut keys = Vec::new();
    let mut hold = |key: Keys, ticks: usize| keys.extend(std::iter::repeat_n(key, ticks));
    match dice.roll(24) {
        0 | 1 => hold(back, 1 + dice.roll(3)),
        2 | 3 => hold(ahead | S, 1 + dice.roll(2)),
        4 | 5 => hold(ahead, 2 + dice.roll(30)),
        // Run and jump, once or more often, and catch a ledge.
        n @ (6..=8 | 20..) => {
            for _ in 0..if n < 20 { 1 } else { 2 + dice.roll(2) } {
                hold(ahead, 2 + dice.roll(25));
                hold(ahead | U, 2 + dice.roll(5));
            }
            let grab = shift(dice);
            hold(ahead | grab, dice.roll(25));
            if grab > 0 && dice.one_in(2) {
                hold(U | S, 20 + dice.roll(20));
            }
        }
        9 => {
            hold(ahead | U, 3);
            hold(dice.pick(&[S, ahead]), dice.roll(20));
        }
        10 | 11 => hold(U | dice.pick(&[0, 0, S]), 5 + dice.roll(45)),
        12 => hold(D, 2 + dice.roll(30)),
        13 => {
            hold(D | shift(dice), 4 + dice.roll(8));
            hold(S, dice.roll(40));
        }
        14 => hold(S, 1 + dice.roll(3)),
        15 => hold(0, 1 + dice.roll(40)),
        16 => hold(0, dice.pick(&[10, 10, 10, 170])),
        17 => hold(back, 20 + dice.roll(10)),
        18 => {
            hold(ahead, 3 + dice.roll(12));
            hold(ahead | D, 2 + dice.roll(8));
        }
        _ => {
            for _ in 0..3 {
                let key = dice.pick(&[0, L, R]) | dice.pick(&[0, U, D]) | shift(dice);
                hold(key, 1 + dice.roll(8));
            }
        }
    }
    keys
}

/// The next key in a sword fight, or `None` when it is over.
fn fight(dice: &mut Dice, w: &World, last: Keys) -> Option<Keys> {
    let foe = w.foe.as_ref().filter(|foe| foe.alive)?;
    let (toward, away) = if foe.x > w.kid.x { (R, L) } else { (L, R) };
    let key = if matches!(foe.frame, 151..=153) {
        U // parry
    } else if !w.kid.armed {
        S
    } else if (foe.x - w.kid.x).abs() > 40 {
        toward
    } else {
        dice.pick(&[S, S, toward, U, away])
    };
    // The same key counts again only once released.
    Some(if key == last { 0 } else { key })
}

/// Look for a run that wins `level`, until `end` or somebody else has one.
fn search(level: u8, seed: u64, end: Instant, found: &AtomicBool) -> Option<Vec<Keys>> {
    // shortcut: about 4 KB each, so half a GB per thread at most.
    const MOST_PLACES: usize = 120_000;
    let dice = &mut Dice(seed * 7919 + u64::from(level) * 104_729 + 1);
    let mut w = load(level);
    let start = Snapshot::save(&w);
    // Let him land. On level 7 he has to grab a ledge.
    for keys in [0, S] {
        start.load(&mut w);
        run(&mut w, input(keys), 40);
        if !dead(&w) {
            let first = Place {
                snapshot: Snapshot::save(&w),
                from: 0,
                keys: vec![keys; 40],
                visits: 0,
                gates: gates(&w),
            };
            return explore(first, w, dice, end, found, MOST_PLACES);
        }
    }
    None
}

/// The search itself, from the `first` place on.
fn explore(
    first: Place,
    mut w: World,
    dice: &mut Dice,
    end: Instant,
    found: &AtomicBool,
    most_places: usize,
) -> Option<Vec<Keys>> {
    /// Visits to a room and the places in it. The open exit makes it a new one.
    type Rooms = Vec<((u8, bool), u32, Vec<usize>)>;
    let mut known = HashMap::from([(situation(&w), 0)]);
    let mut rooms: Rooms = vec![((w.kid.room, false), 0, vec![0])];
    let mut places = vec![first];
    while places.len() < most_places && Instant::now() < end && !found.load(Ordering::Relaxed) {
        // A room that got little attention, then a place in it that did.
        let mut r = dice.roll(rooms.len());
        for _ in 0..2 {
            let other = dice.roll(rooms.len());
            let exit = rooms[other].0 .1 && !rooms[r].0 .1;
            if rooms[other].1 < rooms[r].1 || (exit && dice.one_in(2)) {
                r = other;
            }
        }
        rooms[r].1 += 1;
        let tries: [usize; 6] = std::array::from_fn(|_| dice.pick(&rooms[r].2));
        let mut from = tries[0];
        for at in tries {
            if places[at].visits < places[from].visits {
                from = at;
            }
        }
        places[from].visits += 1;
        places[from].snapshot.load(&mut w);

        let mut keys: Vec<Keys> = Vec::new();
        for _ in 0..=dice.roll(4) {
            let fighting = w.kid.armed || (w.foe.is_some() && w.duel.alert == 2);
            if !play_move(&mut w, dice, fighting, &mut keys) {
                break;
            }
            if won(&w) {
                found.store(true, Ordering::Relaxed);
                let mut parts = vec![keys];
                while from > 0 {
                    parts.push(places[from].keys.clone());
                    from = places[from].from;
                }
                parts.push(places[0].keys.clone());
                parts.reverse();
                return Some(parts.concat());
            }
            let id = places.len();
            let gates = gates(&w);
            let old = known.entry(situation(&w)).or_insert(id);
            if *old != id {
                let old = &places[*old];
                let (now, then) = (w.kid.strength, old.snapshot.kid.strength);
                if now < then || (now == then && gates <= old.gates + 8) {
                    continue;
                }
            }
            *old = id;
            let room = (w.kid.room, w.exit_open > 0);
            match rooms.iter_mut().find(|known| known.0 == room) {
                Some(known) => known.2.push(id),
                None => rooms.push((room, 0, vec![id])),
            }
            places.push(Place {
                snapshot: Snapshot::save(&w),
                from,
                keys: keys.clone(),
                visits: 0,
                gates,
            });
        }
    }
    None
}

/// Make one move or fight a while, and add the keys to `keys`. `false` if it
/// killed him.
fn play_move(w: &mut World, dice: &mut Dice, fighting: bool, keys: &mut Vec<Keys>) -> bool {
    let mut step = |w: &mut World, key| {
        w.tick(input(key));
        keys.push(key);
        !dead(w)
    };
    if fighting && !dice.one_in(4) {
        let mut last = 0;
        for _ in 0..20 + dice.roll(150) {
            let Some(key) = fight(dice, w, last) else {
                break;
            };
            if !step(w, key) {
                return false;
            }
            if won(w) {
                return true;
            }
            last = key;
        }
    } else {
        for key in random_move(dice, w.kid.facing_left) {
            if !step(w, key) {
                return false;
            }
            if won(w) {
                return true;
            }
        }
    }
    // Then let him come to rest, now and then hanging on.
    let rest = if dice.one_in(6) { S } else { 0 };
    for _ in 0..80 {
        if !step(w, rest) {
            return false;
        }
        let still = matches!(w.kid.frame, 15 | 109 | 158 | 170 | 171)
            || (rest > 0 && matches!(w.kid.frame, 87..=99));
        if still || won(w) {
            break;
        }
    }
    true
}

/// Leave out keys for as long as he still wins, until `end`.
fn shorten(level: u8, seed: u64, end: Instant, mut best: Vec<Keys>) -> Vec<Keys> {
    let dice = &mut Dice(seed * 7919 + 99);
    let mut w = load(level);
    let start = Snapshot::save(&w);
    while Instant::now() < end {
        let most = dice.pick(&[4, 20, 120, 600]);
        let from = dice.roll(best.len());
        let to = (from + 1 + dice.roll(most)).min(best.len());
        let mut keys = best[..from].to_vec();
        if dice.one_in(3) {
            let wait = dice.roll((to - from).min(12));
            keys.extend(std::iter::repeat_n(dice.pick(&[0, best[from], S]), wait));
        }
        keys.extend(&best[to..]);
        if keys.len() >= best.len() {
            continue;
        }
        start.load(&mut w);
        for (i, &key) in keys.iter().enumerate() {
            w.tick(input(key));
            if won(&w) {
                keys.truncate(i + 1);
                best = keys;
                // A win cannot be undone by a snapshot.
                w = load(level);
                break;
            }
            if dead(&w) {
                break;
            }
        }
    }
    best
}

/// Do the same with several seeds at once, on half of the processor.
fn in_parallel<T: Send>(seed: u64, job: impl Fn(u64) -> T + Sync) -> Vec<T> {
    let threads = std::thread::available_parallelism().map_or(1, |n| (n.get() / 2).max(1));
    std::thread::scope(|scope| {
        let job = &job;
        let seeds = (0..threads as u64).map(|n| seed + n);
        let threads: Vec<_> = seeds.map(|n| scope.spawn(move || job(n))).collect();
        let results = threads.into_iter().map(|t| t.join().expect("no panic"));
        results.collect()
    })
}

/// Search the levels in `LEVELS` (like `3 9`; those whose recorded run is
/// broken, if not set) for `SECS` each, and shorten what it finds.
#[test]
#[ignore = "takes minutes and writes to playthroughs.txt"]
fn record_playthroughs() {
    let number =
        |name, default| std::env::var(name).map_or(default, |s| s.parse().expect("a whole number"));
    let levels: Option<Vec<u8>> = std::env::var("LEVELS").ok().map(|levels| {
        let levels = levels.split_whitespace();
        levels.map(|n| n.parse().expect("level number")).collect()
    });
    let (time, seed) = (Duration::from_secs(number("SECS", 120)), number("SEED", 1));
    let mut unsolved = Vec::new();
    for level in 1..=14 {
        let text = std::fs::read_to_string(FILE).expect("recorded runs");
        let recorded = text.lines().find(|l| l.starts_with(&format!("{level}: ")));
        let wanted = match &levels {
            Some(levels) => levels.contains(&level),
            None => !recorded.is_some_and(|line| won(&replay(line).1)),
        };
        if !wanted {
            continue;
        }
        let (found, end) = (AtomicBool::new(false), Instant::now() + time);
        let runs = in_parallel(seed, |seed| search(level, seed, end, &found));
        let Some(first) = runs.into_iter().flatten().min_by_key(Vec::len) else {
            println!("level {level}: no run found, try another SEED or more SECS");
            unsolved.push(level);
            continue;
        };
        let end = Instant::now() + time / 4;
        let runs = in_parallel(seed, |seed| shorten(level, seed, end, first.clone()));
        let best = runs.into_iter().min_by_key(Vec::len).expect("a thread");
        println!("level {level}: won in {} ticks", best.len());

        let line = format!("{level}: {}", write_down(&best));
        assert!(won(&replay(&line).1), "the run as written down wins");
        let mut lines: Vec<_> = text.lines().collect();
        match lines.iter_mut().find(|l| Some(**l) == recorded) {
            Some(old) => *old = &line,
            None => lines.push(&line),
        }
        let text = lines.join("\n") + "\n";
        std::fs::write(FILE, text).expect("write recorded runs");
    }
    assert!(unsolved.is_empty(), "levels without a run: {unsolved:?}");
}
