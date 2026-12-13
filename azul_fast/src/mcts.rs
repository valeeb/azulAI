//! Round-bounded PUCT search with a value/policy network, self-play data generation and arena matches.
//!
//! Inside a round nothing is random, so the tree is exact. A move that empties the supply is tiled immediately:
//! if the game ends the node gets the exact result, otherwise it becomes an "afterstate" leaf valued by the network
//! (the refill is never sampled, so the search cannot see hidden draws).
//! All values in the tree are stored from player 0's view.

use crate::engine::*;
use crate::features::{encode, F};
use crate::net::{Net, Scratch};

// ---------------------------------------------------------------- small RNG (search noise, sampling)
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let u1 = self.uniform().max(1e-300);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
    /// Gamma(a, 1), Marsaglia-Tsang.
    pub fn gamma(&mut self, a: f64) -> f64 {
        if a < 1.0 {
            return self.gamma(a + 1.0) * self.uniform().max(1e-300).powf(1.0 / a);
        }
        let d = a - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.normal();
            let v = (1.0 + c * x).powi(3);
            if v <= 0.0 {
                continue;
            }
            let u = self.uniform();
            if u.ln() < 0.5 * x * x + d - d * v + d * v.ln() {
                return d * v;
            }
        }
    }
}

// ---------------------------------------------------------------- search
#[derive(Clone, Copy)]
pub struct SearchCfg {
    pub sims: u32,
    pub c_puct: f32,
    pub fpu: f32,
    pub dir_alpha_total: f32,
    pub dir_eps: f32,
}

impl Default for SearchCfg {
    fn default() -> Self {
        SearchCfg { sims: 128, c_puct: 1.5, fpu: 0.2, dir_alpha_total: 10.0, dir_eps: 0.25 }
    }
}

const NORMAL: u8 = 0;
const AFTER: u8 = 1;
const OVER: u8 = 2;

struct Node {
    pos: Pos,
    kind: u8,
    known: bool,
    fixed0: f32,
    expanded: bool,
    first: u32,
    nch: u16,
    prior: f32,
    action: Action,
    n: u32,
    w0: f32,
}

pub struct Searcher<'a> {
    pub net: &'a Net,
    scratch: Scratch,
    x: Vec<f32>,
    logits: Vec<f32>,
    idx: Vec<usize>,
    legal: Vec<Action>,
    nodes: Vec<Node>,
    path: Vec<u32>,
}

/// Lid composition is implied by tile conservation: 20 per color minus bag and everything visible.
pub fn lid_counts(p: &Pos, bag: &[u8; NC]) -> [u8; NC] {
    let mut vis = [0i32; NC];
    for b in &p.boards {
        for r in 0..NC {
            for c in 0..NC {
                if b.wall[r][c] != EMPTY {
                    vis[b.wall[r][c] as usize] += 1;
                }
            }
            if b.line_len[r] > 0 {
                vis[b.line_color[r] as usize] += b.line_len[r] as i32;
            }
        }
        for i in 0..b.floor_len as usize {
            vis[b.floor[i] as usize] += 1;
        }
    }
    for s in 0..6 {
        let src = if s == 5 { &p.center } else { &p.factories[s] };
        for c in 0..NC {
            vis[c] += src[c] as i32;
        }
    }
    let mut lid = [0u8; NC];
    for c in 0..NC {
        lid[c] = (20 - bag[c] as i32 - vis[c]).max(0) as u8;
    }
    lid
}

/// Position after a round-ending move: tiled, before refill; the next starting player is to move.
/// Returns (pos, Some(result) if the game ended).
pub fn after_round(mut p: Pos) -> (Pos, Option<GameResult>) {
    let (_, _, ended) = p.tile_round(None);
    if ended {
        let r = p.finish_game();
        return (p, Some(r));
    }
    p.current = p.next_starting;
    (p, None)
}

impl<'a> Searcher<'a> {
    pub fn new(net: &'a Net) -> Searcher<'a> {
        Searcher {
            net,
            scratch: Scratch::new(net),
            x: Vec::with_capacity(F),
            logits: Vec::with_capacity(128),
            idx: Vec::with_capacity(128),
            legal: Vec::with_capacity(128),
            nodes: Vec::with_capacity(4096),
            path: Vec::with_capacity(64),
        }
    }

    /// Network value of a position for its player to move.
    pub fn value_of(&mut self, p: &Pos, bag: &[u8; NC], after: bool) -> f32 {
        let lid = lid_counts(p, bag);
        encode(p, bag, &lid, after, &mut self.x);
        self.net.value(&self.x, &mut self.scratch)
    }

    fn new_node(pos: Pos, action: Action, prior: f32) -> Node {
        Node { pos, kind: NORMAL, known: false, fixed0: 0.0, expanded: false, first: 0, nch: 0, prior, action, n: 0, w0: 0.0 }
    }

    fn expand(&mut self, i: usize, bag: &[u8; NC]) -> f32 {
        let pos = self.nodes[i].pos;
        pos.legal(&mut self.legal);
        let lid = lid_counts(&pos, bag);
        encode(&pos, bag, &lid, false, &mut self.x);
        self.idx.clear();
        self.idx.extend(self.legal.iter().map(|a| a.index()));
        let (v, _) = self.net.eval(&self.x, &self.idx, &mut self.logits, &mut self.scratch);
        let mx = self.logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut z = 0.0;
        for l in self.logits.iter_mut() {
            *l = (*l - mx).exp();
            z += *l;
        }
        let first = self.nodes.len() as u32;
        for k in 0..self.legal.len() {
            let a = self.legal[k];
            let mut cp = pos;
            cp.apply(a);
            let mut node = Self::new_node(cp, a, self.logits[k] / z);
            if cp.round_empty() {
                let (ap, res) = after_round(cp);
                node.pos = ap;
                match res {
                    Some(r) => {
                        node.kind = OVER;
                        node.known = true;
                        node.fixed0 = r.outcome(0);
                    }
                    None => node.kind = AFTER,
                }
            }
            self.nodes.push(node);
        }
        let n = &mut self.nodes[i];
        n.first = first;
        n.nch = self.legal.len() as u16;
        n.expanded = true;
        if pos.current == 0 {
            v
        } else {
            -v
        }
    }

    fn select(&self, i: usize, cfg: &SearchCfg) -> usize {
        let n = &self.nodes[i];
        let sign = if n.pos.current == 0 { 1.0 } else { -1.0 };
        let parent_q = if n.n > 0 { sign * n.w0 / n.n as f32 } else { 0.0 };
        let fpu_q = parent_q - cfg.fpu;
        let sq = (n.n.max(1) as f32).sqrt();
        let mut best = (f32::NEG_INFINITY, n.first as usize);
        for c in n.first as usize..(n.first as usize + n.nch as usize) {
            let ch = &self.nodes[c];
            let q = if ch.n > 0 { sign * ch.w0 / ch.n as f32 } else { fpu_q };
            let s = q + cfg.c_puct * ch.prior * sq / (1.0 + ch.n as f32);
            if s > best.0 {
                best = (s, c);
            }
        }
        best.1
    }

    /// Run a search from `root`. Returns (actions, visit counts, root value for the player to move).
    pub fn search(&mut self, root: &Pos, bag: &[u8; NC], cfg: &SearchCfg, noise: Option<&mut Rng>) -> (Vec<Action>, Vec<u32>, f32) {
        self.nodes.clear();
        self.nodes.push(Self::new_node(*root, Action { source: 0, color: 0, dest: 0 }, 1.0));
        let v0 = self.expand(0, bag);
        self.nodes[0].n = 1;
        self.nodes[0].w0 = v0;
        let (first, nch) = (self.nodes[0].first as usize, self.nodes[0].nch as usize);
        if let Some(rng) = noise {
            if nch > 1 && cfg.dir_eps > 0.0 {
                let alpha = (cfg.dir_alpha_total / nch as f32) as f64;
                let g: Vec<f64> = (0..nch).map(|_| rng.gamma(alpha)).collect();
                let s: f64 = g.iter().sum::<f64>().max(1e-12);
                for k in 0..nch {
                    let ch = &mut self.nodes[first + k];
                    ch.prior = (1.0 - cfg.dir_eps) * ch.prior + cfg.dir_eps * (g[k] / s) as f32;
                }
            }
        }
        if nch > 1 {
            for _ in 0..cfg.sims {
                self.path.clear();
                self.path.push(0);
                let mut i = 0usize;
                let v0 = loop {
                    let node = &self.nodes[i];
                    if node.kind != NORMAL {
                        if !node.known {
                            let p = node.pos;
                            let v = self.value_of(&p, bag, true);
                            let n = &mut self.nodes[i];
                            n.fixed0 = if p.current == 0 { v } else { -v };
                            n.known = true;
                        }
                        break self.nodes[i].fixed0;
                    }
                    if !node.expanded {
                        break self.expand(i, bag);
                    }
                    i = self.select(i, cfg);
                    self.path.push(i as u32);
                };
                for &k in &self.path {
                    let n = &mut self.nodes[k as usize];
                    n.n += 1;
                    n.w0 += v0;
                }
            }
        }
        let root = &self.nodes[0];
        let acts: Vec<Action> = (first..first + nch).map(|c| self.nodes[c].action).collect();
        let visits: Vec<u32> = (first..first + nch).map(|c| self.nodes[c].n).collect();
        let v = root.w0 / root.n as f32;
        (acts, visits, if root.pos.current == 0 { v } else { -v })
    }
}

pub fn argmax_visits(acts: &[Action], visits: &[u32], prior_tiebreak: Option<&[f32]>) -> Action {
    let mut best = 0;
    for k in 1..acts.len() {
        let better = visits[k] > visits[best]
            || (visits[k] == visits[best] && prior_tiebreak.map_or(false, |p| p[k] > p[best]));
        if better {
            best = k;
        }
    }
    acts[best]
}

// ---------------------------------------------------------------- self-play
#[derive(Clone, Copy)]
pub struct SelfPlayCfg {
    pub search: SearchCfg,
    /// share of moves searched with the full budget and recorded (playout-cap randomization)
    pub p_full: f32,
    pub fast_sims: u32,
    /// moves (per game) sampled in proportion to visits before switching to the most-visited move
    pub temp_moves: u32,
    /// games longer than this are adjudicated on the current score (+ end bonuses), like a truncation
    pub max_moves: u32,
}

#[derive(Default)]
pub struct Samples {
    pub x: Vec<f32>,
    pub pi: Vec<f32>,
    pub mask: Vec<u8>,
    pub z: Vec<f32>,
    pub margin: Vec<f32>,
    pub after: Vec<u8>,
    pub games: u64,
    pub moves: u64,
    pub p0_score: f64,
    pub p1_score: f64,
    pub draws: u64,
    pub truncated: u64,
    pub max_len: u64,
    pub evals: u64,
    pub cache_hits: u64,
    pub forced: u64,
    pub batch_sum: u64,
    pub batches: u64,
}

impl Samples {
    pub fn extend(&mut self, o: Samples) {
        self.x.extend(o.x);
        self.pi.extend(o.pi);
        self.mask.extend(o.mask);
        self.z.extend(o.z);
        self.margin.extend(o.margin);
        self.after.extend(o.after);
        self.games += o.games;
        self.moves += o.moves;
        self.p0_score += o.p0_score;
        self.p1_score += o.p1_score;
        self.draws += o.draws;
        self.truncated += o.truncated;
        self.max_len = self.max_len.max(o.max_len);
        self.evals += o.evals;
        self.cache_hits += o.cache_hits;
        self.forced += o.forced;
        self.batch_sum += o.batch_sum;
        self.batches += o.batches;
    }
    pub fn len(&self) -> usize {
        self.z.len()
    }
}
