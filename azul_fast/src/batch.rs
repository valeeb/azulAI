//! Batched search: many games per thread run in lockstep; their searches pause whenever they need the network and all
//! pending positions are evaluated with one matrix multiply (Accelerate/AMX on macOS).
//!
//! The search is the same PUCT as `mcts::Searcher` (same FPU, priors, afterstate leaves, Dirichlet noise), plus:
//! * lazy children: a node stores only statistics (~32 bytes); a child's position is computed when it is first visited;
//! * a round-scoped evaluation cache per game: inside a round nothing is random and the bag is fixed, so a position
//!   reached again (by transposition, or in the next move's search) reuses the network output instead of re-evaluating.
//!   The cache is cleared at every round boundary and never outlives one network.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::engine::*;
use crate::features::{counts, encode, F};
use crate::mcts::{after_round, argmax_visits, lid_counts, Rng, Samples, SearchCfg, SelfPlayCfg};
use crate::net::{BatchScratch, Net};

// ---------------------------------------------------------------- fast hash for the cache
#[derive(Default)]
pub struct Fx(u64);
impl Hasher for Fx {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for c in bytes.chunks(8) {
            let mut w = [0u8; 8];
            w[..c.len()].copy_from_slice(c);
            self.0 = (self.0.rotate_left(5) ^ u64::from_le_bytes(w)).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
        }
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}
type FxMap<K, V> = HashMap<K, V, BuildHasherDefault<Fx>>;

/// Network outputs cached for one round of one game: value + logits of the legal actions (in legal order).
pub struct EvalCache {
    map: FxMap<(Pos, bool), (f32, u32, u16)>,
    logits: Vec<f32>,
    round: (u64, u16),
    pub hits: u64,
}

impl EvalCache {
    pub fn new() -> EvalCache {
        EvalCache { map: FxMap::default(), logits: Vec::with_capacity(1 << 14), round: (u64::MAX, 0), hits: 0 }
    }
    /// Clear when the game or round changes (`key` = (game id, round)).
    pub fn scope(&mut self, key: (u64, u16)) {
        if key != self.round {
            self.map.clear();
            self.logits.clear();
            self.round = key;
        }
    }
}

// ---------------------------------------------------------------- tree
const NORMAL: u8 = 0;
const AFTER: u8 = 1;
const OVER: u8 = 2;
const NO_POS: u32 = u32::MAX;

#[derive(Clone, Copy)]
struct Node {
    action: Action,
    kind: u8,
    known: bool,
    expanded: bool,
    nch: u16,
    first: u32,
    pos: u32,
    prior: f32,
    n: u32,
    w0: f32,
    fixed0: f32,
}

fn leaf(action: Action, prior: f32) -> Node {
    Node { action, kind: NORMAL, known: false, expanded: false, nch: 0, first: 0, pos: NO_POS, prior, n: 0, w0: 0.0, fixed0: 0.0 }
}

pub enum Need {
    Eval,
    Done,
}

pub struct Tree {
    nodes: Vec<Node>,
    positions: Vec<Pos>,
    path: Vec<u32>,
    pub bag: [u8; NC],
    pub cfg: SearchCfg,
    sims_done: u32,
    pending: (usize, bool),
    root_ready: bool,
    noise: bool,
    legal: Vec<Action>,
    lg: Vec<f32>,
    gam: Vec<f64>,
    pub cache: EvalCache,
    pub use_cache: bool,
    pub evals: u64,
}

impl Tree {
    pub fn new() -> Tree {
        Tree { nodes: Vec::with_capacity(4096), positions: Vec::with_capacity(512), path: Vec::with_capacity(64), bag: [0; NC],
               cfg: SearchCfg::default(), sims_done: 0, pending: (0, false), root_ready: false, noise: false,
               legal: Vec::with_capacity(128), lg: Vec::with_capacity(128), gam: Vec::with_capacity(128), cache: EvalCache::new(),
               use_cache: true, evals: 0 }
    }

    /// Start a search. The evaluation cache is scoped by (bag composition, round): inside that scope an equal position
    /// means an identical network input, so a hit is always exact (across moves and even across games).
    pub fn reset(&mut self, root: &Pos, bag: [u8; NC], cfg: SearchCfg, noise: bool, _game_id: u64) {
        self.nodes.clear();
        self.positions.clear();
        self.positions.push(*root);
        let mut r = leaf(Action { source: 0, color: 0, dest: 0 }, 1.0);
        r.pos = 0;
        self.nodes.push(r);
        self.bag = bag;
        self.cfg = cfg;
        self.sims_done = 0;
        self.root_ready = false;
        self.noise = noise;
        let packed = bag.iter().fold(0u64, |acc, &c| (acc << 8) | c as u64);
        self.cache.scope((packed, root.round));
    }

    #[inline]
    fn pos_of(&self, i: usize) -> &Pos {
        &self.positions[self.nodes[i].pos as usize]
    }

    /// Compute a child's position on first visit (tiling it if the move ends the round).
    fn materialize(&mut self, parent: usize, c: usize) {
        if self.nodes[c].pos != NO_POS {
            return;
        }
        let mut cp = *self.pos_of(parent);
        cp.apply(self.nodes[c].action);
        let idx = self.positions.len() as u32;
        if cp.round_empty() {
            let (ap, res) = after_round(cp);
            self.positions.push(ap);
            let n = &mut self.nodes[c];
            match res {
                Some(r) => {
                    n.kind = OVER;
                    n.known = true;
                    n.fixed0 = r.outcome(0);
                }
                None => n.kind = AFTER,
            }
        } else {
            self.positions.push(cp);
        }
        self.nodes[c].pos = idx;
    }

    fn select(&self, i: usize) -> usize {
        let n = &self.nodes[i];
        let sign = if self.pos_of(i).current == 0 { 1.0 } else { -1.0 };
        let parent_q = if n.n > 0 { sign * n.w0 / n.n as f32 } else { 0.0 };
        let fpu_q = parent_q - self.cfg.fpu;
        let sq = (n.n.max(1) as f32).sqrt();
        let mut best = (f32::NEG_INFINITY, n.first as usize);
        for c in n.first as usize..(n.first as usize + n.nch as usize) {
            let ch = &self.nodes[c];
            let q = if ch.n > 0 { sign * ch.w0 / ch.n as f32 } else { fpu_q };
            let s = q + self.cfg.c_puct * ch.prior * sq / (1.0 + ch.n as f32);
            if s > best.0 {
                best = (s, c);
            }
        }
        best.1
    }

    fn backup(&mut self, v0: f32) {
        for &k in &self.path {
            let n = &mut self.nodes[k as usize];
            n.n += 1;
            n.w0 += v0;
        }
    }

    /// Try the cache for the pending node; returns true if it was resolved without the network.
    fn from_cache(&mut self, rng: &mut Rng) -> bool {
        if !self.use_cache {
            return false;
        }
        let (i, after) = self.pending;
        let key = (*self.pos_of(i), after);
        let Some(&(v, off, len)) = self.cache.map.get(&key) else { return false };
        self.cache.hits += 1;
        if after {
            self.resolve_after(v);
        } else {
            self.lg.clear();
            self.lg.extend_from_slice(&self.cache.logits[off as usize..off as usize + len as usize]);
            let pos = *self.pos_of(i);
            pos.legal(&mut self.legal);
            self.expand_with(v, rng);
        }
        true
    }

    /// Run selection until a network evaluation is needed or the simulation budget is spent.
    pub fn advance(&mut self, rng: &mut Rng) -> Need {
        if !self.root_ready {
            self.pending = (0, false);
            self.path.clear();
            if !self.from_cache(rng) {
                return Need::Eval;
            }
        }
        if self.nodes[0].nch <= 1 {
            return Need::Done;
        }
        while self.sims_done < self.cfg.sims {
            self.path.clear();
            self.path.push(0);
            let mut i = 0usize;
            loop {
                let nd = self.nodes[i];
                if nd.kind != NORMAL {
                    if !nd.known {
                        self.pending = (i, true);
                        if self.from_cache(rng) {
                            break;
                        }
                        return Need::Eval;
                    }
                    self.backup(nd.fixed0);
                    self.sims_done += 1;
                    break;
                }
                if !nd.expanded {
                    self.pending = (i, false);
                    if self.from_cache(rng) {
                        break;
                    }
                    return Need::Eval;
                }
                let c = self.select(i);
                self.materialize(i, c);
                self.path.push(c as u32);
                i = c;
            }
        }
        Need::Done
    }

    /// Features of the pending node (player to move's view).
    pub fn features(&self, out: &mut Vec<f32>) {
        let (i, after) = self.pending;
        let p = self.pos_of(i);
        let lid = lid_counts(p, &self.bag);
        encode(p, &self.bag, &lid, after, out);
    }

    fn resolve_after(&mut self, v: f32) {
        let i = self.pending.0;
        let v0 = if self.pos_of(i).current == 0 { v } else { -v };
        let n = &mut self.nodes[i];
        n.fixed0 = v0;
        n.known = true;
        self.backup(v0);
        self.sims_done += 1;
    }

    /// Expand the pending node from `self.legal` / `self.lg` (logits in legal order).
    fn expand_with(&mut self, v: f32, rng: &mut Rng) {
        let i = self.pending.0;
        let v0 = if self.pos_of(i).current == 0 { v } else { -v };
        let mx = self.lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut z = 0.0;
        for l in self.lg.iter_mut() {
            *l = (*l - mx).exp();
            z += *l;
        }
        let first = self.nodes.len() as u32;
        for k in 0..self.legal.len() {
            self.nodes.push(leaf(self.legal[k], self.lg[k] / z));
        }
        let nch = self.legal.len();
        {
            let n = &mut self.nodes[i];
            n.first = first;
            n.nch = nch as u16;
            n.expanded = true;
        }
        if i == 0 && !self.root_ready {
            self.root_ready = true;
            self.nodes[0].n = 1;
            self.nodes[0].w0 = v0;
            if self.noise && nch > 1 && self.cfg.dir_eps > 0.0 {
                let alpha = (self.cfg.dir_alpha_total / nch as f32) as f64;
                self.gam.clear();
                for _ in 0..nch {
                    let g = rng.gamma(alpha);
                    self.gam.push(g);
                }
                let s: f64 = self.gam.iter().sum::<f64>().max(1e-12);
                for k in 0..nch {
                    let ch = &mut self.nodes[first as usize + k];
                    ch.prior = (1.0 - self.cfg.dir_eps) * ch.prior + self.cfg.dir_eps * (self.gam[k] / s) as f32;
                }
            }
        } else {
            self.backup(v0);
            self.sims_done += 1;
        }
    }

    /// Supply the network output for the pending node (`logits`: all 180 action logits).
    pub fn provide(&mut self, v: f32, logits: &[f32], rng: &mut Rng) {
        self.evals += 1;
        let (i, after) = self.pending;
        let key = (*self.pos_of(i), after);
        if after {
            if self.use_cache {
                self.cache.map.insert(key, (v, 0, 0));
            }
            self.resolve_after(v);
            return;
        }
        key.0.legal(&mut self.legal);
        self.lg.clear();
        for a in &self.legal {
            self.lg.push(logits[a.index()]);
        }
        if self.use_cache {
            let off = self.cache.logits.len() as u32;
            self.cache.logits.extend_from_slice(&self.lg);
            self.cache.map.insert(key, (v, off, self.lg.len() as u16));
        }
        self.expand_with(v, rng);
    }

    pub fn result(&self) -> (Vec<Action>, Vec<u32>, f32) {
        let r = &self.nodes[0];
        let (f, n) = (r.first as usize, r.nch as usize);
        let v = r.w0 / r.n.max(1) as f32;
        ((f..f + n).map(|c| self.nodes[c].action).collect(), (f..f + n).map(|c| self.nodes[c].n).collect(),
         if self.positions[0].current == 0 { v } else { -v })
    }

    pub fn root_nch(&self) -> u16 {
        self.nodes[0].nch
    }
}

/// Reusable buffers for one batched network call.
pub struct Batcher {
    x: Vec<f32>,
    feat: Vec<f32>,
    vals: Vec<f32>,
    logits: Vec<f32>,
    bs: BatchScratch,
}

impl Batcher {
    pub fn new() -> Batcher {
        Batcher { x: Vec::with_capacity(256 * F), feat: Vec::with_capacity(F), vals: vec![], logits: vec![], bs: BatchScratch::new() }
    }
    /// Evaluate the pending node of every tree in `trees` (selected by index into `all`) in one batch.
    pub fn run(&mut self, net: &Net, items: &mut [(&mut Tree, &mut Rng)]) {
        let b = items.len();
        if b == 0 {
            return;
        }
        self.x.clear();
        for (t, _) in items.iter() {
            t.features(&mut self.feat);
            self.x.extend_from_slice(&self.feat);
        }
        net.eval_batch(&self.x, b, &mut self.vals, &mut self.logits, &mut self.bs);
        for (k, (t, r)) in items.iter_mut().enumerate() {
            t.provide(self.vals[k], &self.logits[k * ACTION_SIZE..(k + 1) * ACTION_SIZE], r);
        }
    }
}

/// Run one search to completion (batch size 1; play-time use and tests).
pub fn search_one(net: &Net, tree: &mut Tree, rng: &mut Rng) -> (Vec<Action>, Vec<u32>, f32) {
    let mut b = Batcher::new();
    loop {
        match tree.advance(rng) {
            Need::Done => return tree.result(),
            Need::Eval => b.run(net, &mut [(&mut *tree, &mut *rng)]),
        }
    }
}

// ---------------------------------------------------------------- self-play
struct Slot {
    game: Game,
    game_id: u64,
    tree: Tree,
    rng: Rng,
    recs: Vec<(usize, u8)>,
    move_no: u32,
    full: bool,
    active: bool,
}

fn sample_or_best(acts: &[Action], visits: &[u32], sample: bool, rng: &mut Rng) -> Action {
    if !sample || acts.len() == 1 {
        return argmax_visits(acts, visits, None);
    }
    let tot: u32 = visits.iter().sum();
    let mut r = rng.uniform() * tot as f64;
    for (a, &v) in acts.iter().zip(visits) {
        if r < v as f64 {
            return *a;
        }
        r -= v as f64;
    }
    acts[acts.len() - 1]
}

fn push_sample(out: &mut Samples, x: &[f32], pi: &[f32; ACTION_SIZE], mask: &[u8; ACTION_SIZE], after: bool) -> usize {
    out.x.extend_from_slice(x);
    out.pi.extend_from_slice(pi);
    out.mask.extend_from_slice(mask);
    out.after.push(after as u8);
    out.z.push(0.0);
    out.margin.push(0.0);
    out.z.len() - 1
}

/// Self-play with `parallel` games per thread in lockstep. Games are pulled from a queue shared by all threads
/// (`next`), and each game's randomness depends only on (rng_seed, game seed), not on scheduling.
pub fn selfplay_batched(net: &Net, seeds: &[u64], next: &AtomicUsize, cfg: &SelfPlayCfg, rng_seed: u64, parallel: usize,
                        use_cache: bool) -> Samples {
    let mut out = Samples::default();
    let mut slots: Vec<Slot> = (0..parallel.max(1))
        .map(|_| Slot { game: Game::new(0, 0), game_id: 0, tree: Tree::new(), rng: Rng::new(0), recs: vec![], move_no: 0,
                        full: false, active: false })
        .collect();
    let mut batcher = Batcher::new();
    let mut xf = Vec::with_capacity(F);
    let mut waiting: Vec<usize> = Vec::with_capacity(parallel);

    fn new_game(s: &mut Slot, seeds: &[u64], next: &AtomicUsize, rng_seed: u64) -> bool {
        let k = next.fetch_add(1, Ordering::Relaxed);
        if k >= seeds.len() {
            s.active = false;
            return false;
        }
        let sd = seeds[k];
        s.game = Game::new(sd, (sd % 2) as u8);
        s.game_id = sd;
        s.rng = Rng::new(sd ^ rng_seed.wrapping_mul(0x2545_F491_4F6C_DD1D));
        s.recs.clear();
        s.move_no = 0;
        s.active = true;
        true
    }
    fn start_move(s: &mut Slot, cfg: &SelfPlayCfg) {
        let bag = counts(&s.game.bag);
        s.full = (s.rng.uniform() as f32) < cfg.p_full;
        let mut sc = cfg.search;
        if !s.full {
            sc.sims = cfg.fast_sims;
        }
        s.tree.reset(&s.game.pos, bag, sc, s.full, s.game_id);
    }

    for s in slots.iter_mut() {
        s.tree.use_cache = use_cache;
        if new_game(s, seeds, next, rng_seed) {
            start_move(s, cfg);
        }
    }

    loop {
        waiting.clear();
        for si in 0..slots.len() {
            loop {
                let s = &mut slots[si];
                if !s.active {
                    break;
                }
                match s.tree.advance(&mut s.rng) {
                    Need::Eval => {
                        waiting.push(si);
                        break;
                    }
                    Need::Done => {
                        if s.tree.root_nch() <= 1 {
                            out.forced += 1;
                        }
                        let (acts, visits, _) = s.tree.result();
                        let bag = s.tree.bag;
                        if s.full && acts.len() > 1 {
                            let lid = lid_counts(&s.game.pos, &bag);
                            encode(&s.game.pos, &bag, &lid, false, &mut xf);
                            let tot: u32 = visits.iter().sum();
                            let mut pi = [0f32; ACTION_SIZE];
                            let mut mask = [0u8; ACTION_SIZE];
                            for (a, &v) in acts.iter().zip(&visits) {
                                pi[a.index()] = v as f32 / tot.max(1) as f32;
                                mask[a.index()] = 1;
                            }
                            let i = push_sample(&mut out, &xf, &pi, &mask, false);
                            s.recs.push((i, s.game.pos.current));
                        }
                        let a = sample_or_best(&acts, &visits, s.move_no < cfg.temp_moves, &mut s.rng);
                        let mut cp = s.game.pos;
                        cp.apply(a);
                        if cp.round_empty() {
                            let (ap, res) = after_round(cp);
                            if res.is_none() {
                                let lid = lid_counts(&ap, &bag);
                                encode(&ap, &bag, &lid, true, &mut xf);
                                let i = push_sample(&mut out, &xf, &[0f32; ACTION_SIZE], &[0u8; ACTION_SIZE], true);
                                s.recs.push((i, ap.current));
                            }
                        }
                        s.game.step(a);
                        s.move_no += 1;
                        if s.game.game_over() || s.move_no >= cfg.max_moves {
                            if !s.game.game_over() {
                                out.truncated += 1;
                                s.game.result = Some(s.game.pos.finish_game());
                            }
                            let r = s.game.result.unwrap();
                            out.max_len = out.max_len.max(s.move_no as u64);
                            for &(i, p) in &s.recs {
                                out.z[i] = r.outcome(p as usize);
                                out.margin[i] = (r.final_scores[p as usize] - r.final_scores[1 - p as usize]) as f32 / 50.0;
                            }
                            out.games += 1;
                            out.moves += s.move_no as u64;
                            out.p0_score += r.final_scores[0] as f64;
                            out.p1_score += r.final_scores[1] as f64;
                            out.draws += (r.winner == 2) as u64;
                            if !new_game(s, seeds, next, rng_seed) {
                                break;
                            }
                        }
                        start_move(s, cfg);
                    }
                }
            }
        }
        if waiting.is_empty() {
            break;
        }
        out.batch_sum += waiting.len() as u64;
        out.batches += 1;
        let mut items: Vec<(&mut Tree, &mut Rng)> = Vec::with_capacity(waiting.len());
        let mut wi = 0;
        for (si, s) in slots.iter_mut().enumerate() {
            if wi < waiting.len() && waiting[wi] == si {
                items.push((&mut s.tree, &mut s.rng));
                wi += 1;
            }
        }
        batcher.run(net, &mut items);
    }
    for s in &slots {
        out.evals += s.tree.evals;
        out.cache_hits += s.tree.cache.hits;
    }
    out
}

// ---------------------------------------------------------------- arena (batched, both nets)
struct ArenaSlot {
    game: Game,
    seed: u64,
    a_seat: u8,
    trees: [Tree; 2], // [net A's tree, net B's tree]
    rng: Rng,
    moves: u32,
    active: bool,
}

/// Paired, seat-swapped matches between two networks (argmax of visits, no noise). Jobs = (seed, a_seat) pulled from
/// a shared queue. Returns per game (seed, a_seat, a_outcome, a_margin).
pub fn arena_batched(nets: [&Net; 2], sims: [u32; 2], jobs: &[(u64, u8)], next: &AtomicUsize, parallel: usize)
                     -> Vec<(u64, u8, f32, i32)> {
    let mut out = vec![];
    let mut slots: Vec<ArenaSlot> = (0..parallel.max(1))
        .map(|_| ArenaSlot { game: Game::new(0, 0), seed: 0, a_seat: 0, trees: [Tree::new(), Tree::new()], rng: Rng::new(0),
                             moves: 0, active: false })
        .collect();
    let mut batchers = [Batcher::new(), Batcher::new()];
    let mut waiting: [Vec<usize>; 2] = [vec![], vec![]];

    fn side(s: &ArenaSlot) -> usize {
        (s.game.pos.current != s.a_seat) as usize
    }
    fn start(s: &mut ArenaSlot, sims: [u32; 2]) {
        let k = side(s);
        let mut cfg = SearchCfg::default();
        cfg.sims = sims[k];
        let bag = counts(&s.game.bag);
        let gid = s.seed * 2 + s.a_seat as u64;
        s.trees[k].reset(&s.game.pos, bag, cfg, false, gid);
    }
    fn take(s: &mut ArenaSlot, jobs: &[(u64, u8)], next: &AtomicUsize, sims: [u32; 2]) -> bool {
        let k = next.fetch_add(1, Ordering::Relaxed);
        if k >= jobs.len() {
            s.active = false;
            return false;
        }
        let (seed, seat) = jobs[k];
        s.game = Game::new(seed, 0);
        s.seed = seed;
        s.a_seat = seat;
        s.moves = 0;
        s.active = true;
        start(s, sims);
        true
    }
    for s in slots.iter_mut() {
        take(s, jobs, next, sims);
    }
    loop {
        waiting[0].clear();
        waiting[1].clear();
        for si in 0..slots.len() {
            loop {
                let s = &mut slots[si];
                if !s.active {
                    break;
                }
                let k = side(s);
                match s.trees[k].advance(&mut s.rng) {
                    Need::Eval => {
                        waiting[k].push(si);
                        break;
                    }
                    Need::Done => {
                        let (acts, visits, _) = s.trees[k].result();
                        s.game.step(argmax_visits(&acts, &visits, None));
                        s.moves += 1;
                        if s.game.game_over() || s.moves >= 1000 {
                            if !s.game.game_over() {
                                s.game.result = Some(s.game.pos.finish_game());
                            }
                            let r = s.game.result.unwrap();
                            let me = s.a_seat as usize;
                            out.push((s.seed, s.a_seat, r.outcome(me), r.final_scores[me] - r.final_scores[1 - me]));
                            if !take(s, jobs, next, sims) {
                                break;
                            }
                        } else {
                            start(s, sims);
                        }
                    }
                }
            }
        }
        if waiting[0].is_empty() && waiting[1].is_empty() {
            break;
        }
        for k in 0..2 {
            if waiting[k].is_empty() {
                continue;
            }
            let mut items: Vec<(&mut Tree, &mut Rng)> = Vec::with_capacity(waiting[k].len());
            let mut wi = 0;
            for (si, s) in slots.iter_mut().enumerate() {
                if wi < waiting[k].len() && waiting[k][wi] == si {
                    let ArenaSlot { trees, rng, .. } = s;
                    items.push((&mut trees[k], rng));
                    wi += 1;
                }
            }
            batchers[k].run(nets[k], &mut items);
        }
    }
    out
}
