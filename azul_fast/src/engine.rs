//! Two-player colored-wall Azul, mirroring `azul_ai/game.py` exactly (rules, action order, discard order, RNG).
//!
//! `Pos` is the public, copyable part of the state (boards, factories, center, turn). It is all a search needs inside
//! a round: nothing random happens until the refill. `Game` adds the hidden supplies (bag, discard lid, RNG).

use crate::mt::Mt;

pub const NC: usize = 5;
pub const CENTER: u8 = 5;
pub const FLOOR: u8 = 5;
pub const EMPTY: i8 = -1;
pub const FLOOR_PEN: [i32; 7] = [-1, -1, -2, -2, -2, -3, -3];
pub const ACTION_SIZE: usize = 180;

#[inline]
pub fn wall_col(row: usize, color: usize) -> usize {
    (color + row) % NC
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, PartialOrd, Ord)]
pub struct Action {
    pub source: u8,
    pub color: u8,
    pub dest: u8,
}

impl Action {
    #[inline]
    pub fn index(&self) -> usize {
        (self.source as usize * NC + self.color as usize) * 6 + self.dest as usize
    }
    #[inline]
    pub fn from_index(i: usize) -> Action {
        let (sc, d) = (i / 6, i % 6);
        Action { source: (sc / NC) as u8, color: (sc % NC) as u8, dest: d as u8 }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct Board {
    pub wall: [[i8; NC]; NC],
    pub line_color: [i8; NC],
    pub line_len: [u8; NC],
    pub floor: [u8; 7],
    pub floor_len: u8,
    pub marker: bool,
    pub score: i32,
}

impl Board {
    pub fn empty() -> Board {
        Board { wall: [[EMPTY; NC]; NC], line_color: [EMPTY; NC], line_len: [0; NC], floor: [0; 7], floor_len: 0, marker: false, score: 0 }
    }
    #[inline]
    pub fn can_place(&self, row: usize, color: usize) -> bool {
        (self.line_len[row] as usize) < row + 1
            && (self.line_len[row] == 0 || self.line_color[row] as usize == color)
            && self.wall[row][wall_col(row, color)] == EMPTY
    }
    pub fn endgame_bonus(&self) -> (i32, i32) {
        let rows = (0..NC).filter(|&r| self.wall[r].iter().all(|&t| t != EMPTY)).count() as i32;
        let cols = (0..NC).filter(|&c| (0..NC).all(|r| self.wall[r][c] != EMPTY)).count() as i32;
        let mut cc = [0; NC];
        for r in 0..NC {
            for c in 0..NC {
                if self.wall[r][c] != EMPTY {
                    cc[self.wall[r][c] as usize] += 1;
                }
            }
        }
        let sets = cc.iter().filter(|&&n| n == NC).count() as i32;
        (2 * rows + 7 * cols + 10 * sets, rows)
    }
    pub fn has_full_row(&self) -> bool {
        (0..NC).any(|r| self.wall[r].iter().all(|&t| t != EMPTY))
    }
}

pub fn placement_score(wall: &[[i8; NC]; NC], row: usize, col: usize) -> i32 {
    let mut h = 1;
    let mut c = col as i32 - 1;
    while c >= 0 && wall[row][c as usize] != EMPTY {
        h += 1;
        c -= 1;
    }
    let mut c = col + 1;
    while c < NC && wall[row][c] != EMPTY {
        h += 1;
        c += 1;
    }
    let mut v = 1;
    let mut r = row as i32 - 1;
    while r >= 0 && wall[r as usize][col] != EMPTY {
        v += 1;
        r -= 1;
    }
    let mut r = row + 1;
    while r < NC && wall[r][col] != EMPTY {
        v += 1;
        r += 1;
    }
    match (h > 1, v > 1) {
        (true, true) => h + v,
        (true, false) => h,
        (false, true) => v,
        _ => 1,
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct GameResult {
    pub before_bonus: [i32; 2],
    pub bonus: [i32; 2],
    pub final_scores: [i32; 2],
    pub rows: [i32; 2],
    /// 0 or 1 = that player won, 2 = shared victory
    pub winner: u8,
}

impl GameResult {
    /// +1 win, -1 loss, 0 shared, from `player`'s view.
    pub fn outcome(&self, player: usize) -> f32 {
        if self.winner == 2 {
            0.0
        } else if self.winner as usize == player {
            1.0
        } else {
            -1.0
        }
    }
}

/// Public state. Copy, about 170 bytes.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct Pos {
    pub boards: [Board; 2],
    pub factories: [[u8; NC]; 5],
    pub center: [u8; NC],
    pub marker_center: bool,
    pub starting: u8,
    pub next_starting: u8,
    pub current: u8,
    pub round: u16,
    pub total_actions: u32,
}

/// What a move did (mirrors `TurnEvent`), plus discarded overflow for the lid.
#[derive(Clone, Copy, Debug, Default)]
pub struct Turn {
    pub picked: u8,
    pub placed_line: u8,
    pub placed_floor: u8,
    pub overflow: u8,
    pub marker_taken: bool,
}

impl Pos {
    pub fn round_empty(&self) -> bool {
        self.factories.iter().all(|f| f.iter().all(|&n| n == 0)) && self.center.iter().all(|&n| n == 0)
    }

    /// Legal actions in the same order as `azul_ai.game.legal_actions`.
    pub fn legal(&self, out: &mut Vec<Action>) {
        out.clear();
        let b = &self.boards[self.current as usize];
        let mut dest: [[bool; NC]; NC] = [[false; NC]; NC];
        for color in 0..NC {
            for row in 0..NC {
                dest[color][row] = b.can_place(row, color);
            }
        }
        for s in 0..6 {
            let counts = if s == 5 { &self.center } else { &self.factories[s] };
            for color in 0..NC {
                if counts[color] == 0 {
                    continue;
                }
                for row in 0..NC {
                    if dest[color][row] {
                        out.push(Action { source: s as u8, color: color as u8, dest: row as u8 });
                    }
                }
                out.push(Action { source: s as u8, color: color as u8, dest: FLOOR });
            }
        }
    }

    pub fn is_legal(&self, a: Action) -> bool {
        if a.source > 5 || a.color as usize >= NC || a.dest > 5 {
            return false;
        }
        let counts = if a.source == CENTER { &self.center } else { &self.factories[a.source as usize] };
        counts[a.color as usize] > 0
            && (a.dest == FLOOR || self.boards[self.current as usize].can_place(a.dest as usize, a.color as usize))
    }

    /// Apply a move within the round (no tiling, no refill). Overflow tiles beyond the floor are returned in `Turn`.
    #[inline]
    pub fn apply(&mut self, a: Action) -> Turn {
        let p = self.current as usize;
        let c = a.color as usize;
        let mut t = Turn::default();
        if a.source == CENTER {
            t.picked = self.center[c];
            self.center[c] = 0;
            t.marker_taken = self.marker_center;
        } else {
            let f = &mut self.factories[a.source as usize];
            t.picked = f[c];
            f[c] = 0;
            for k in 0..NC {
                self.center[k] += f[k];
                f[k] = 0;
            }
        }
        let b = &mut self.boards[p];
        if t.marker_taken {
            b.marker = true;
        }
        let mut to_floor = t.picked;
        if a.dest != FLOOR {
            let row = a.dest as usize;
            let room = row as u8 + 1 - b.line_len[row];
            t.placed_line = room.min(t.picked);
            if t.placed_line > 0 {
                b.line_color[row] = c as i8;
                b.line_len[row] += t.placed_line;
            }
            to_floor = t.picked - t.placed_line;
        }
        let cap = 7u8.saturating_sub(b.floor_len + b.marker as u8);
        t.placed_floor = cap.min(to_floor);
        for _ in 0..t.placed_floor {
            b.floor[b.floor_len as usize] = c as u8;
            b.floor_len += 1;
        }
        t.overflow = to_floor - t.placed_floor;
        if t.marker_taken {
            self.next_starting = p as u8;
            self.marker_center = false;
        }
        self.current = 1 - self.current;
        self.total_actions += 1;
        t
    }

    /// Wall tiling and floor penalties for both players. Pushes discards in the Python engine's order when given a lid.
    /// Returns per-player placement points, floor penalties and whether the game ended.
    pub fn tile_round(&mut self, mut lid: Option<&mut Vec<u8>>) -> ([i32; 2], [i32; 2], bool) {
        let mut pts = [0; 2];
        let mut pens = [0; 2];
        for p in 0..2 {
            let b = &mut self.boards[p];
            let mut score = b.score;
            for row in 0..NC {
                if b.line_len[row] as usize != row + 1 {
                    continue;
                }
                let color = b.line_color[row] as usize;
                let col = wall_col(row, color);
                let s = placement_score(&b.wall, row, col);
                b.wall[row][col] = color as i8;
                score += s;
                pts[p] += s;
                if let Some(l) = lid.as_deref_mut() {
                    for _ in 0..row {
                        l.push(color as u8);
                    }
                }
                b.line_len[row] = 0;
                b.line_color[row] = EMPTY;
            }
            let items = (b.floor_len + b.marker as u8).min(7) as usize;
            let pen: i32 = FLOOR_PEN[..items].iter().sum();
            pens[p] = pen;
            score = (score + pen).max(0);
            if let Some(l) = lid.as_deref_mut() {
                for i in 0..b.floor_len as usize {
                    l.push(b.floor[i]);
                }
            }
            b.floor_len = 0;
            b.marker = false;
            b.score = score;
        }
        let ended = self.boards[0].has_full_row() || self.boards[1].has_full_row();
        (pts, pens, ended)
    }

    pub fn finish_game(&mut self) -> GameResult {
        let mut r = GameResult { before_bonus: [0; 2], bonus: [0; 2], final_scores: [0; 2], rows: [0; 2], winner: 2 };
        for p in 0..2 {
            let (bonus, rows) = self.boards[p].endgame_bonus();
            r.before_bonus[p] = self.boards[p].score;
            r.bonus[p] = bonus;
            r.rows[p] = rows;
            self.boards[p].score += bonus;
            r.final_scores[p] = self.boards[p].score;
        }
        let (s, w) = (r.final_scores, r.rows);
        r.winner = if s[0] > s[1] {
            0
        } else if s[1] > s[0] {
            1
        } else if w[0] > w[1] {
            0
        } else if w[1] > w[0] {
            1
        } else {
            2
        };
        r
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RoundInfo {
    pub points: [i32; 2],
    pub penalties: [i32; 2],
    pub scores_before: [i32; 2],
    pub ended: bool,
}

#[derive(Clone)]
pub struct Game {
    pub pos: Pos,
    pub bag: Vec<u8>,
    pub discard: Vec<u8>,
    pub rng: Mt,
    pub seed: u64,
    pub result: Option<GameResult>,
}

impl Game {
    pub fn new(seed: u64, starting: u8) -> Game {
        let mut rng = Mt::from_seed(seed);
        let mut bag: Vec<u8> = (0..NC as u8).flat_map(|c| std::iter::repeat(c).take(20)).collect();
        rng.shuffle(&mut bag);
        let mut factories = [[0u8; NC]; 5];
        for f in factories.iter_mut() {
            for _ in 0..4 {
                let c = bag.pop().unwrap();
                f[c as usize] += 1;
            }
        }
        Game {
            pos: Pos {
                boards: [Board::empty(); 2],
                factories,
                center: [0; NC],
                marker_center: true,
                starting,
                next_starting: starting,
                current: starting,
                round: 1,
                total_actions: 0,
            },
            bag,
            discard: Vec::with_capacity(100),
            rng,
            seed,
            result: None,
        }
    }

    pub fn game_over(&self) -> bool {
        self.result.is_some()
    }

    fn refill(&mut self) {
        let mut remaining = std::mem::take(&mut self.discard);
        for f in 0..5 {
            let mut counts = [0u8; NC];
            for _ in 0..4 {
                if self.bag.is_empty() && !remaining.is_empty() {
                    self.bag = std::mem::take(&mut remaining);
                    self.rng.shuffle(&mut self.bag);
                }
                match self.bag.pop() {
                    Some(c) => counts[c as usize] += 1,
                    None => break,
                }
            }
            self.pos.factories[f] = counts;
        }
        self.discard = remaining;
    }

    /// Apply a legal move; resolves tiling, refill and the end of the game like `azul_ai.game.step`.
    pub fn step(&mut self, a: Action) -> (Turn, Option<RoundInfo>) {
        assert!(self.result.is_none(), "cannot act after the game is over");
        assert!(self.pos.is_legal(a), "action is not legal in the current state");
        let t = self.pos.apply(a);
        for _ in 0..t.overflow {
            self.discard.push(a.color);
        }
        if !self.pos.round_empty() {
            return (t, None);
        }
        let before = [self.pos.boards[0].score, self.pos.boards[1].score];
        let (points, penalties, ended) = self.pos.tile_round(Some(&mut self.discard));
        let info = RoundInfo { points, penalties, scores_before: before, ended };
        if ended {
            self.result = Some(self.pos.finish_game());
            return (t, Some(info));
        }
        self.refill();
        self.pos.center = [0; NC];
        self.pos.marker_center = true;
        self.pos.starting = self.pos.next_starting;
        self.pos.current = self.pos.next_starting;
        self.pos.round += 1;
        (t, Some(info))
    }
}
