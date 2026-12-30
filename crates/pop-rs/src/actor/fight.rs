//! Sword fighting (`CTRL.S FightCtrl`) and the opponents' minds (`AUTO.S`,
//! parts of `MISC.S`).
//!
//! Distances to the opponent ([`Actor::gap`]) are in units, positive ahead.
//! The original compares them as unsigned bytes, so "too far" often means "or
//! behind"; the ranges here spell that out.

use pop_assets::level::{GuardSpawn, TileKind};

use super::{
    col_at, col_edge, floor_y, has_floor, is_panel, wall, Actor, Duel, Edges, Flash, Stage, Tick,
    Who, ANGLE, DEADLY, TILE_W,
};
use crate::music::Song;
use crate::sound::Sound;

/// How each kind of opponent fights, by [`Duel::prog`]. Chances are out of 256.
struct Skill {
    strike: u8,
    restrike: u8,
    block: u8,
    /// The same shortly after blocking.
    block_again: u8,
    advance: u8,
    /// Ticks he needs to recover from a hit.
    refract: u8,
    /// Wears the colour the level's other guards don't.
    odd_colour: bool,
    extra_strength: i32,
}

/// `strikeprob` and the tables after it, turned on their side.
const SKILLS: [Skill; 12] = {
    #[allow(clippy::fn_params_excessive_bools, clippy::too_many_arguments)]
    const fn skill(p: [u8; 6], odd_colour: bool, extra_strength: i32) -> Skill {
        Skill {
            strike: p[0],
            restrike: p[1],
            block: p[2],
            block_again: p[3],
            advance: p[4],
            refract: p[5],
            odd_colour,
            extra_strength,
        }
    }
    [
        skill([75, 0, 0, 0, 255, 20], false, 0),
        skill([100, 0, 150, 75, 200, 20], false, 0),
        skill([75, 0, 150, 75, 200, 20], false, 0),
        skill([75, 5, 200, 100, 200, 20], true, 0),
        skill([75, 5, 200, 100, 255, 10], false, 1),
        skill([50, 175, 255, 145, 255, 10], true, 0),
        skill([100, 20, 200, 100, 200, 10], true, 0),
        skill([220, 10, 250, 250, 0, 10], false, 0),
        skill([0, 0, 0, 0, 0, 0], false, 0),
        skill([60, 255, 255, 145, 255, 10], false, 0),
        skill([40, 255, 255, 255, 100, 0], false, 0),
        skill([60, 150, 255, 175, 100, 0], true, 0),
    ]
};
/// The skill of guards the level gives none, and of the shadow.
const USUAL_SKILL: usize = 3;
/// The kid's and the guard's in the demo.
const DEMO_SKILLS: (usize, usize) = (10, 11);
/// Strength of the guards on each level (`basicstrength`).
const GUARD_STRENGTH: [i32; 14] = [4, 3, 3, 3, 3, 4, 5, 4, 4, 5, 5, 5, 4, 6];
/// Levels with red guards (`basiccolor`).
const RED_LEVELS: [u8; 6] = [0, 4, 5, 6, 10, 11];
const SHADOW_STRENGTH: i32 = 4;

/// A strike lands from this near to this far (`strikerange1`, `strikerange2`).
const STRIKE: std::ops::Range<i32> = 12..29;
/// Ticks a guard blocks badly after blocking (`blocktime`).
const BLOCK_TICKS: u8 = 4;

/// The thief's part on level 5 (`ShadProg5`): when, and what to do from then on.
const THIEF: [(u8, Cue); 7] = [
    (0, Cue::Rest),
    (2, Cue::Forward),
    (14, Cue::Rest),
    (18, Cue::Press),
    (29, Cue::Release),
    (45, Cue::Back),
    (49, Cue::Forward),
];
/// The kid's part in the demo up to the fight (`SUBS.S DemoProg1`).
const DEMO: [(u8, Cue); 24] = [
    (0, Cue::Rest),
    (2, Cue::Forward),
    (13, Cue::Rest),
    (30, Cue::Forward),
    (37, Cue::UpForward),
    (47, Cue::Rest),
    (48, Cue::Forward),
    (65, Cue::Rest),
    (73, Cue::Back),
    (75, Cue::Rest),
    (99, Cue::Back),
    (100, Cue::Rest),
    (115, Cue::UpForward),
    (128, Cue::Press),
    (136, Cue::Up),
    (157, Cue::Release),
    (158, Cue::Rest),
    (159, Cue::Forward),
    (173, Cue::Down),
    (177, Cue::Rest),
    (178, Cue::Forward),
    (188, Cue::Rest),
    (193, Cue::Forward),
    (205, Cue::Rest),
];

/// A key held in a scripted part (`Ctr`, `Fwd` ...).
#[derive(Clone, Copy)]
enum Cue {
    Rest,
    Forward,
    Back,
    Up,
    Down,
    UpForward,
    Press,
    Release,
}

/// Someone left behind in a room (`GdStartBlock` and the arrays after it).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Post {
    pub row: i32,
    x: i32,
    facing_left: bool,
    pub prog: usize,
    /// Where in his sequence he lies dead, or `None` if he is alive.
    corpse: Option<usize>,
}

impl Post {
    /// Where the level puts a guard (`SUBS.S INITIALGUARDS`).
    pub fn from_level(spawn: GuardSpawn) -> Option<Self> {
        let (col, row) = spawn.col_row()?;
        Some(Self {
            row: row.into(),
            x: col_edge(col.into()) + ANGLE + 7,
            facing_left: spawn.face_raw & 0x80 != 0,
            prog: spawn.prog.into(),
            corpse: None,
        })
    }

    /// The skeleton after his fall into room 3.
    pub fn fallen_skeleton(duel: &Duel) -> Self {
        Self {
            row: 1,
            x: 0x85,
            facing_left: false,
            prog: duel.prog,
            corpse: None,
        }
    }

    /// `true` for a body.
    pub fn is_dead(&self) -> bool {
        self.corpse.is_some()
    }
}

impl Actor {
    /// Somebody other than the kid at `(x, y)`.
    fn extra(who: Who, room: u8, x: i32, row: i32, facing_left: bool, strength: i32) -> Self {
        let mut a = Self::blank(who, x, row, room, facing_left, strength);
        a.reread();
        a
    }

    /// Bring whoever is posted in `room` of level `number` to life, or to
    /// death (`AUTO.S AddNormalGd`).
    pub fn from_post(post: &Post, room: u8, number: u8, duel: &mut Duel) -> Self {
        let who = if number == 3 {
            Who::Skeleton
        } else {
            Who::Guard
        };
        let prog = if post.prog < SKILLS.len() {
            post.prog
        } else {
            USUAL_SKILL
        };
        let strength = GUARD_STRENGTH
            .get(usize::from(number))
            .copied()
            .unwrap_or(4)
            // Like the original: the skill of the guard met before him.
            + SKILLS[duel.prog].extra_strength;
        let mut a = Self::extra(who, room, post.x, post.row, post.facing_left, strength);
        match post.corpse {
            Some(seq) => a.seq = seq,
            None if who == Who::Skeleton => {
                a.armed = true;
                duel.jar = Some(0); // he drops onto the floor
                a.play("landengarde");
            }
            None => a.play("alertstand"),
        }
        a.show_next();
        a.col = col_at(post.x - ANGLE);
        a.action = 1;
        a.alive = !matches!(a.frame, 185 | 177 | 178);
        if a.alive {
            (duel.heard, duel.refract, duel.just_blocked) = (false, 0, 0);
        } else {
            a.strength = 0;
        }
        a.red = RED_LEVELS.contains(&number) != SKILLS[prog].odd_colour;
        duel.prog = prog;
        a
    }

    /// Remember him for when the kid comes back (`updateguard`).
    pub fn to_post(&self, duel: &Duel) -> Option<Post> {
        (!matches!(self.who, Who::Shadow | Who::Mouse)).then_some(Post {
            row: self.row,
            x: self.x,
            facing_left: self.facing_left,
            prog: duel.prog,
            corpse: (!self.alive).then_some(self.seq),
        })
    }

    /// The shadow where he waits in `room` of level `number` (`shadpos5`,
    /// `shadpos6a`, `shadpos12`).
    pub fn shadow(number: u8, room: u8, duel: &mut Duel) -> Self {
        let (x, y, row, does) = match number {
            5 => (55, 55, 0, "stand"),
            6 => (81, 118, 1, "stand"),
            _ => (81, -16, 0, "stepfall"),
        };
        let mut a = Self::extra(Who::Shadow, room, x, row, false, SHADOW_STRENGTH);
        (a.y, a.frame) = (y, 15);
        a.play(does);
        duel.prog = USUAL_SKILL;
        a
    }

    /// The bones on level 3 rise (`MISC.S BONESRISE`).
    pub fn risen(room: u8, col: i32, row: i32, duel: &mut Duel) -> Self {
        let x = col_edge(col) + ANGLE + 7;
        let mut a = Self::extra(Who::Skeleton, room, x, row, true, 3);
        a.armed = true;
        a.play("arise");
        a.show_next();
        (duel.prog, duel.heard, duel.refract) = (2, false, 0);
        a
    }

    /// The mouse on level 8 (`MISC.S MOUSERESCUE`).
    pub fn mouse(room: u8) -> Self {
        let mut a = Self::extra(Who::Mouse, room, 200, 0, true, 1);
        a.play("Mscurry");
        a.show_next();
        a
    }

    /// His mirror image: `None` when he stands behind the mirror
    /// (`MISC.S getreflect`).
    pub fn reflection(&self) -> Option<Self> {
        let mirror = col_edge(self.col) + ANGLE + 3;
        let back = if self.facing_left {
            self.dist()
        } else {
            TILE_W - self.dist()
        };
        let mut image = self.clone();
        image.x = 2 * mirror - self.x;
        image.facing_left = !self.facing_left;
        image.change = 0;
        (back >= 2).then_some(image)
    }

    /// His reflection leaps out of the mirror (`CreateShad`).
    pub fn step_out_of_mirror(&mut self) -> Self {
        let mut shadow = self.clone();
        let mirror = col_edge(self.col) + ANGLE + 3;
        shadow.x = 2 * mirror - self.x;
        shadow.facing_left = !self.facing_left;
        shadow.who = Who::Shadow;
        shadow.strength = self.max_strength;
        self.strength = 1;
        shadow
    }

    /// The kid takes the place of the shadow he walked into (`:merge`).
    pub fn merge_into(&mut self, shadow: &Self) {
        let Actor {
            x,
            y,
            facing_left,
            col,
            row,
            room,
            action,
            frame,
            footing,
            x_vel,
            y_vel,
            seq,
            armed,
            ..
        } = *shadow;
        *self = Self {
            x,
            y,
            facing_left,
            col,
            row,
            room,
            action,
            frame,
            footing,
            x_vel,
            y_vel,
            seq,
            armed,
            ..self.clone()
        };
        self.boost();
        self.flash = (Flash::White, 10);
    }

    // --- Seeing each other ------------------------------------------------

    /// Units ahead of him to `op`, negative behind (`GETOPDIST`).
    pub fn gap(&self, op: Option<&Actor>) -> i32 {
        let Some(op) = op.filter(|op| op.room == self.room) else {
            return 127;
        };
        let ahead = self.dir() * (op.x - self.x).clamp(-127, 127);
        // Face to face they are closer than they stand.
        let near = self.facing_left != op.facing_left && (0..114).contains(&ahead);
        ahead + if near { 13 } else { 0 }
    }

    pub(super) fn op_dist(&self, t: &Tick) -> i32 {
        self.gap(t.op)
    }

    /// How well the kid (`self`) and `op` see each other: [`Duel::alert`]
    /// (`MISC.S CHECKALERT`), which was `before` until now.
    pub fn alertness(&self, op: Option<&Actor>, st: &Stage, before: u8) -> u8 {
        let Some(op) = op else { return 0 };
        if op.who == Who::Mouse {
            return before;
        }
        let climbs_stairs = matches!(self.frame, 0 | 219..=228);
        if climbs_stairs
            || (op.who == Who::Shadow && st.number != 12)
            || !(self.alive && op.alive)
            || (self.room, self.row) != (op.room, op.row)
        {
            return 0;
        }
        let kind = |col| st.block(self.room, col, self.row).kind;
        let (mut from, mut to) = (self.col.min(op.col), self.col.max(op.col));
        from += i32::from(kind(from) == TileKind::Slicer);
        to -= i32::from(kind(to) == TileKind::Gate);
        let mut alert = 2;
        for col in from..=to {
            let b = st.block(self.room, col, self.row);
            match b.kind {
                TileKind::Block => return 0,
                k if is_panel(k) => return 0,
                TileKind::Gate if b.state >= 28 * 4 => {}
                TileKind::LooseFloor | TileKind::Gate | TileKind::Slicer => alert = 1,
                k if !has_floor(k) => alert = 1,
                _ => {}
            }
        }
        alert
    }

    // --- Fighting ---------------------------------------------------------

    fn is_ready(&self) -> bool {
        matches!(self.frame, 158 | 170 | 171)
    }

    /// Standing with the sword away: draw it if the enemy is near
    /// (`standing`). `true` if that is what he does.
    pub(super) fn draws(&mut self, t: &mut Tick) -> bool {
        if self.who == Who::Shadow {
            let draws = self.down < 0 && self.fwd < 0;
            if draws {
                self.en_garde(t);
            }
            return draws;
        }
        if !t.duel.has_sword || (t.duel.off_guard && !self.held) {
            return false;
        }
        let dist = self.op_dist(t);
        if t.duel.alert >= 2 && (-10..90).contains(&dist) {
            t.duel.heroic = true;
            if (-6..0).contains(&dist) {
                self.turn(t);
                return true;
            }
            // Let the shadow land first.
            let lands = |op: &Actor| {
                op.who == Who::Shadow && (op.action == 3 || (107..118).contains(&op.frame))
            };
            if !t.op.is_some_and(lands) {
                self.en_garde(t);
                return true;
            }
        }
        t.duel.off_guard = false;
        false
    }

    /// Draw the sword (`DoEngarde`).
    fn en_garde(&mut self, t: &mut Tick) {
        self.clear_presses();
        (self.fwd, self.button) = (1, 1);
        self.armed = true;
        if self.who == Who::Kid {
            t.duel.off_guard = false;
        }
        self.play(if matches!(self.who, Who::Kid | Who::Shadow) {
            "engarde"
        } else {
            "guardengarde"
        });
    }

    /// A guard with his sword down (`GuardCtrl`).
    pub(super) fn stand_guard(&mut self, t: &mut Tick) {
        if self.frame != 166 || self.down >= 0 {
            return;
        }
        if self.fwd < 0 {
            self.en_garde(t);
        } else {
            self.down = 1;
            self.play("alertturn");
        }
    }

    /// Sword in hand (`FightCtrl`).
    pub(super) fn fight(&mut self, t: &mut Tick) {
        if self.action >= 2 {
            return;
        }
        let person = matches!(self.who, Who::Kid | Who::Shadow);
        let shaky = self.at(&t.st, 0, 0).kind == TileKind::LooseFloor;
        let dist = self.op_dist(t);
        if (t.duel.alert < 2 && !shaky) || dist >= 90 {
            // Nobody to fight. Guards stay ready all the same.
            if self.who == Who::Kid {
                t.duel.heroic = false;
            }
            if person {
                if self.frame == 171 {
                    self.armed = false;
                    self.play("resheathe");
                }
                return;
            }
        } else if dist < -4 {
            self.play("turnengarde");
            return;
        }
        let blocked = self.frame == 161;
        if self.button < 0 {
            if self.who == Who::Kid {
                t.duel.patience = 15;
            }
            self.strike();
            if self.button == 1 {
                return;
            }
        } else if blocked {
            self.play("retreat");
            return;
        }
        if self.down < 0 {
            if self.is_ready() {
                self.lower_sword(t);
            }
        } else if self.up < 0 {
            self.block(t);
        } else if self.fwd < 0 {
            if self.is_ready() {
                self.fwd = 1;
                self.play(if self.who == Who::Kid {
                    "fastadvance"
                } else {
                    "advance"
                });
            }
        } else if self.back < 0 {
            self.retreat();
        }
    }

    fn lower_sword(&mut self, t: &mut Tick) {
        self.down = 1;
        self.armed = false;
        self.play(match self.who {
            Who::Kid => {
                t.duel.off_guard = true;
                t.duel.refract = 9;
                t.duel.heroic = false;
                "fastsheathe"
            }
            Who::Shadow => "resheathe",
            _ => "goalertstand",
        });
    }

    fn strike(&mut self) {
        let how = match self.frame {
            157 | 158 | 165 | 170 | 171 if self.who == Who::Kid => "faststrike",
            157 | 158 | 165 | 170 | 171 => "strike",
            150 | 161 => "blocktostrike",
            _ => return,
        };
        self.button = 1;
        self.play(how);
    }

    fn retreat(&mut self) {
        if self.is_ready() {
            self.back = 1;
            self.play("retreat");
        }
    }

    fn block(&mut self, t: &mut Tick) {
        if self.frame == 167 {
            self.up = 1;
            self.play("strikeblock");
            return;
        }
        if !self.is_ready() && !matches!(self.frame, 165 | 168) {
            return;
        }
        let near = (0..32).contains(&self.op_dist(t));
        let his = t.op.map_or(0, |op| op.frame);
        if self.who != Who::Kid {
            // Guards don't waste blocks.
            if !near {
                self.retreat();
            } else if his == 152 {
                self.up = 1;
                self.play("readyblock");
            }
            return;
        }
        if near && his == 168 {
            return; // too early by a frame
        }
        self.up = 1;
        self.play("readyblock");
        if near && his == 153 {
            self.animate(t); // too late by a frame
        }
    }

    /// Does his strike reach `op` this tick, or is it blocked (`TestStrike`)?
    pub fn test_strike(&mut self, op: &mut Actor, t: &mut Tick) {
        if !self.armed || self.row != op.row || !matches!(self.frame, 153 | 154) {
            return;
        }
        let dist = self.gap(Some(op));
        if (0..STRIKE.end).contains(&dist) && matches!(op.frame, 150 | 161) {
            op.frame = 161;
            if self.who != Who::Kid {
                t.duel.just_blocked = BLOCK_TICKS;
            }
            self.play("blockedstrike");
            self.animate(t);
            return;
        }
        let from = if op.armed { STRIKE.start } else { 8 };
        if self.frame == 154 && (from..STRIKE.end).contains(&dist) {
            op.stabbed = true;
        }
    }

    /// The sword hits him (`MISC.S STABCHAR`).
    /// Like the original it finds the edge by the frame that was worked out
    /// last, the opponent's: `offset` is that frame's [`Actor::base_offset`].
    pub fn stab(&mut self, t: &mut Tick, offset: i32) {
        self.stabbed = false;
        if !self.alive {
            return;
        }
        let survives = if self.armed {
            // There is nothing to hurt in a skeleton.
            self.who == Who::Skeleton || self.hurt(1)
        } else {
            self.hurt(DEADLY)
        };
        let brink = self.at(&t.st, -1, 0).kind;
        let dist = self.dist_from(self.x + self.dir() * offset);
        if !survives && brink == TileKind::Empty && dist >= 4 {
            // Killed at the edge, he goes over it.
            self.forward(dist - 14);
            self.row += 1;
            self.play("fightfall");
        } else {
            self.play(if survives { "stabbed" } else { "stabkill" });
            self.y = floor_y(self.row);
            self.y_vel = 0;
        }
        t.duel.sounds.push(Sound::Splat);
        self.animate(t);
    }

    /// Recovery time after a hit (`refractimer`).
    pub fn recover(duel: &mut Duel) {
        duel.random();
        duel.refract = SKILLS[duel.prog].refract;
    }

    /// If one of the two on level 12 dies, so does the other (`UNHOLY`).
    pub(super) fn mourn(&mut self, t: &mut Tick) {
        let kin = |a: &Actor| matches!(a.who, Who::Kid | Who::Shadow);
        let bereft = t.op.is_some_and(|op| kin(op) && !op.alive);
        if t.st.number == 12 && self.alive && kin(self) && bereft {
            self.flash = (Flash::White, 5);
            t.duel.sounds.push(Sound::Splat);
            self.hurt(DEADLY);
        }
    }

    /// Running unarmed into a drawn sword (`FIRSTGUARD`).
    pub(super) fn stop_at_guard(&mut self, t: &mut Tick) {
        let Some(op) = t.op else { return };
        if t.duel.alert >= 2
            && !self.armed
            && op.armed
            && op.action < 2
            && self.facing_left != op.facing_left
            && (-15..0).contains(&self.gap(Some(op)))
        {
            self.y = floor_y(self.row);
            self.play("bump");
            self.animate(t);
        }
    }

    /// Backing into a wall while fighting (`COLL.S ENEMYCOLL`).
    pub(super) fn back_into_wall(&mut self, t: &mut Tick, e: &Edges) {
        if self.action != 1 || !self.alive || !self.armed {
            return;
        }
        let bars = |b: super::Block| match b.kind {
            TileKind::Block | TileKind::PanelWithFloor => true,
            TileKind::Gate => !e.passes(b),
            _ => false,
        };
        let mut b = self.at(&t.st, 0, 0);
        let mut col = self.col; // counted from this room, even next door
        if !bars(b) {
            if self.facing_left {
                return;
            }
            b = self.at(&t.st, -1, 0);
            col -= 1;
            if !bars(b) || b.kind == TileKind::Block {
                return;
            }
        }
        let Some((from, to)) = wall(b.kind) else {
            return;
        };
        let edge = col_edge(col) + ANGLE;
        let room = if self.facing_left {
            edge + from - e.hit_right
        } else {
            e.hit_left - (edge + to)
        };
        if room < 0 {
            self.forward(-room);
            self.play("bumpengback");
            self.animate(t);
            self.reread();
        }
    }

    // --- Opponents' minds -------------------------------------------------

    /// What an opponent does this tick (`CTRL.S SHADCTRL`).
    pub(super) fn shadow_control(&mut self, t: &mut Tick) {
        if self.alive && self.strength == 0 {
            self.alive = false;
            t.duel.beaten = true;
            t.duel.cue = match (t.st.number, self.who) {
                (0, _) | (_, Who::Shadow) => t.duel.cue,
                (13, _) => Some((Song::UPSTAIRS, 25)),
                _ => Some((Song::VICTORY, 25)),
            };
        }
        if !self.alive && self.who == Who::Shadow {
            self.gone = true;
            return;
        }
        self.think(t);
        if !self.gone {
            self.act(t);
        }
    }

    /// `AUTOCTRL`: press the keys for him.
    fn think(&mut self, t: &mut Tick) {
        self.let_go();
        if self.who != Who::Kid {
            let duel = &mut *t.duel;
            for timer in [
                &mut duel.just_blocked,
                &mut duel.patience,
                &mut duel.refract,
            ] {
                *timer = timer.saturating_sub(1);
            }
        }
        // The bones never let go of the sword, not even falling.
        self.armed |= self.who == Who::Skeleton;
        match (self.who, t.st.number) {
            (Who::Mouse, _) => self.think_mouse(t),
            (Who::Shadow, 4) => {
                // The original keeps x in a byte: past the right edge it is small.
                if self.room == 4 && self.x & 0xff < 80 {
                    self.gone = true;
                } else if self.room == 4 {
                    self.press_forward();
                }
            }
            (Who::Shadow, 5) => self.think_thief(t),
            (Who::Shadow, 6) => {
                // He steps on the plate when the kid jumps the chasm.
                let jumps = |kid: &Actor| kid.frame == 43 && kid.x < 0x80;
                if self.room == 1 && t.op.is_some_and(jumps) {
                    self.press_button();
                    self.press_forward();
                }
            }
            (Who::Shadow, 12) => self.think_shadow(t),
            (Who::Shadow, _) => {}
            _ if self.armed => self.think_fight(t),
            _ => self.think_alert(t),
        }
    }

    /// Who plays the kid in the demo (`DemoCtrl`); `won` once the guard is
    /// beaten.
    pub(super) fn act_demo(&mut self, t: &mut Tick, won: bool) {
        if won {
            self.let_go();
            self.press_forward();
        } else if self.armed {
            t.duel.prog = DEMO_SKILLS.0;
            self.think(t);
            t.duel.prog = DEMO_SKILLS.1;
        } else {
            self.follow(&DEMO);
        }
        self.act(t);
    }

    fn let_go(&mut self) {
        self.clear_presses();
        (self.button, self.stick_x, self.stick_y, self.held) = (0, 0, 0, false);
    }

    fn press_forward(&mut self) {
        (self.fwd, self.stick_x) = (-1, -1);
    }

    fn press_back(&mut self) {
        (self.back, self.stick_x) = (-1, 1);
    }

    fn press_up(&mut self) {
        (self.up, self.stick_y) = (-1, -1);
    }

    fn press_down(&mut self) {
        (self.down, self.stick_y) = (-1, 1);
    }

    fn press_button(&mut self) {
        (self.button, self.held) = (-1, true);
    }

    /// Play the next tick of a scripted part (`AUTOPLAYBACK`).
    fn follow(&mut self, part: &[(u8, Cue)]) {
        if self.script >= 254 {
            return;
        }
        self.script += 1;
        let due = part.iter().take_while(|(at, _)| *at <= self.script);
        match due.last().map_or(Cue::Rest, |&(_, cue)| cue) {
            Cue::Rest => self.let_go(),
            Cue::Forward => self.press_forward(),
            Cue::Back => self.press_back(),
            Cue::Up => self.press_up(),
            Cue::Down => self.press_down(),
            Cue::UpForward => {
                self.press_up();
                self.press_forward();
            }
            Cue::Press => self.press_button(),
            Cue::Release => self.held = false,
        }
    }

    fn think_mouse(&mut self, t: &mut Tick) {
        if self.action == 0 {
            self.gone = self.x >= 200;
        } else if self.x < 166 {
            self.play("Mleave");
            self.animate(t);
        }
    }

    /// Level 5: steal the potion once the gate is open.
    fn think_thief(&mut self, t: &Tick) {
        if self.room != 24 || (self.script == 0 && t.st.block(24, 1, 0).state < 20) {
            return;
        }
        self.follow(&THIEF);
        self.gone = self.x < 15;
    }

    /// Level 12: jump down on the kid, then do as he does.
    fn think_shadow(&mut self, t: &mut Tick) {
        let Some(kid) = t.op else { return };
        if self.room == 15 && !t.duel.dropped_in {
            if kid.x >= 150 {
                // Wait up there for him.
                *self = Self::shadow(12, self.room, t.duel);
                return;
            }
            t.duel.dropped_in = true;
        }
        let dist = self.op_dist(t);
        if self.armed {
            if t.duel.off_guard && t.duel.refract == 0 {
                self.press_down();
            } else {
                self.think_fight(t);
            }
        } else if !kid.armed && t.duel.off_guard {
            // Face to face, swords down.
            if dist < 0 {
                t.duel.merging = true;
                self.gone = true;
            } else if t.duel.alert == 2 && matches!(kid.frame, 3..=14 | 127..=132) {
                self.press_forward();
            }
        } else if t.duel.alert >= 2 && (0..90).contains(&dist) {
            if self.frame == 15 {
                self.press_down();
                self.press_forward();
            }
        } else if dist < 0 {
            self.press_back();
        }
    }

    /// Not fighting yet (`Alert`).
    fn think_alert(&mut self, t: &mut Tick) {
        let Some(kid) = t.op.filter(|kid| kid.alive) else {
            return;
        };
        let dist = self.op_dist(t);
        let touching = kid.row == self.row && (-8..0).contains(&dist);
        if !touching {
            let heard = std::mem::take(&mut t.duel.heard);
            if dist < 0 {
                if heard && dist < -4 {
                    self.press_down(); // turn around
                }
                return;
            }
        }
        // The vizier waits for his music to finish.
        if t.duel.alert > 0 && (t.st.number != 13 || t.duel.cue.is_none()) {
            self.press_down();
            self.press_forward();
        }
    }

    /// Sword drawn (`EnGarde`).
    fn think_fight(&mut self, t: &mut Tick) {
        if self.frame == 166 || self.frame < 150 || t.duel.alert == 1 {
            return;
        }
        let Some(op) = t.op else { return };
        if t.duel.alert == 0 {
            if t.duel.dropped_out {
                self.go_after(t);
            } else if self.who != Who::Skeleton {
                self.press_down();
                self.press_back();
            }
            return;
        }
        let dist = self.op_dist(t);
        if dist >= 12 && (102..118).contains(&op.frame) && op.action == 5 {
            return; // let him get up
        }
        let same_way = self.facing_left == op.facing_left;
        if !(0..35).contains(&dist) {
            if t.duel.refract > 0 {
                return;
            }
            // He tries to get past: cut him down.
            let rush = match op.frame {
                7..=14 => Some(40),
                34..=43 => Some(50),
                _ => None,
            };
            if let Some(reach) = rush.filter(|_| !same_way) {
                if (0..reach).contains(&dist) {
                    self.press_button();
                }
            } else if [1, 2].iter().all(|&n| has_floor(self.at(&t.st, n, 0).kind)) {
                self.press_forward();
            } else {
                self.press_back();
            }
        } else if dist < STRIKE.start {
            if same_way {
                self.press_back();
            } else {
                self.press_forward();
            }
        } else if op.armed {
            self.think_duel(t, dist, op.frame);
        } else if t.duel.refract == 0 {
            if dist < STRIKE.end {
                self.press_button();
            } else {
                self.press_forward();
            }
        }
    }

    /// Two drawn swords in reach (`GenFight`).
    fn think_duel(&mut self, t: &mut Tick, dist: i32, his: u8) {
        let duel = &mut *t.duel;
        let skill = &SKILLS[duel.prog];
        if dist >= STRIKE.end {
            if (duel.prog == 0 || duel.patience == 0) && duel.random() < skill.advance {
                self.press_forward();
            }
            return;
        }
        if matches!(his, 152 | 153 | 162) {
            let chance = if duel.just_blocked > 0 {
                skill.block_again
            } else {
                skill.block
            };
            if duel.random() < chance {
                self.press_up();
            }
        }
        if duel.refract > 0 || matches!(his, 151 | 169) {
            return;
        }
        let chance = if matches!(self.frame, 150 | 161) {
            skill.restrike
        } else {
            skill.strike
        };
        if duel.random() < chance {
            self.press_button();
        }
    }

    /// The kid fell out of the fight: follow him down if it is safe
    /// (`FollowKid`).
    fn go_after(&mut self, t: &mut Tick) {
        let Some(kid) = t.op else { return };
        if matches!(kid.action, 2 | 6) {
            return; // he hangs from the ledge
        }
        let barrier = |k: TileKind| wall(k).is_some() || k == TileKind::Flask;
        let ahead = self.at(&t.st, 1, 0).kind;
        let below = self.at(&t.st, 1, 1).kind;
        let safe = has_floor(below)
            && !barrier(below)
            && !matches!(below, TileKind::Spikes | TileKind::LooseFloor)
            && kid.row == self.row + 1;
        if !barrier(ahead) && (has_floor(ahead) || safe) {
            self.press_forward();
        } else {
            t.duel.dropped_out = false;
            self.press_back();
        }
    }
}
