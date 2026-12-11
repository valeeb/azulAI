//! Python bindings for the search bot: network (`AzNet`), search on `FastGame`, `Bot`, self-play and arena.
use crate::engine::*;
use crate::features::{counts, encode, F};
use crate::mcts::{self, SearchCfg, SelfPlayCfg};
use crate::net::Net;
use crate::py::FastGame;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use std::sync::Arc;

/// Network weights (AZN1 format) for search; shared read-only across threads.
#[pyclass(module = "azul_fast._azul_fast", frozen)]
pub struct AzNet {
    pub net: Arc<Net>,
}

#[pymethods]
impl AzNet {
    #[new]
    fn new(data: &[u8]) -> PyResult<Self> {
        let net = Net::from_bytes(data).map_err(PyValueError::new_err)?;
        if net.n_in != F || net.n_act != ACTION_SIZE {
            return Err(PyValueError::new_err(format!("network expects {} inputs / {} actions, engine has {} / {}", net.n_in, net.n_act, F, ACTION_SIZE)));
        }
        Ok(AzNet { net: Arc::new(net) })
    }
    /// Raw forward pass on a feature vector: (value, margin, logits for all 180 actions). For tests.
    fn forward(&self, x: Vec<f32>) -> PyResult<(f32, f32, Vec<f32>)> {
        if x.len() != F {
            return Err(PyValueError::new_err("wrong feature length"));
        }
        let mut s = crate::net::Scratch::new(&self.net);
        let all: Vec<usize> = (0..ACTION_SIZE).collect();
        let mut logits = vec![];
        let (v, m) = self.net.eval(&x, &all, &mut logits, &mut s);
        Ok((v, m, logits))
    }
    #[getter]
    fn hidden(&self) -> usize {
        self.net.h
    }
    #[getter]
    fn blocks(&self) -> usize {
        self.net.blocks
    }
}

fn search_cfg(sims: u32, c_puct: f32, fpu: f32, dir_alpha_total: f32, dir_eps: f32) -> SearchCfg {
    SearchCfg { sims, c_puct, fpu, dir_alpha_total, dir_eps }
}

#[pymethods]
impl FastGame {
    /// Observation features for the player to move (list of FEATURE_SIZE floats).
    fn features(&self) -> Vec<f32> {
        let bag = counts(&self.g.bag);
        let lid = counts(&self.g.discard);
        let mut x = Vec::with_capacity(F);
        encode(&self.g.pos, &bag, &lid, false, &mut x);
        x
    }

    /// Search the current position. Returns (best action, [(action, visits)], root value for the player to move).
    #[pyo3(signature = (net, sims=128, c_puct=1.5, fpu=0.2))]
    fn search(&self, py: Python<'_>, net: &AzNet, sims: u32, c_puct: f32, fpu: f32)
        -> PyResult<((u8, u8, u8), Vec<((u8, u8, u8), u32)>, f32)> {
        if self.g.game_over() {
            return Err(PyValueError::new_err("game is over"));
        }
        let n = net.net.clone();
        let pos = self.g.pos;
        let bag = counts(&self.g.bag);
        let (acts, visits, v) = py.detach(move || {
            let mut t = crate::batch::Tree::new();
            t.reset(&pos, bag, search_cfg(sims, c_puct, fpu, 10.0, 0.0), false, 0);
            crate::batch::search_one(&n, &mut t, &mut mcts::Rng::new(0))
        });
        let best = mcts::argmax_visits(&acts, &visits, None);
        let list = acts.iter().zip(&visits).map(|(a, &n)| ((a.source, a.color, a.dest), n)).collect();
        Ok(((best.source, best.color, best.dest), list, v))
    }

    /// Reference (unbatched, uncached) search, kept for tests.
    #[pyo3(signature = (net, sims=128))]
    fn search_reference(&self, net: &AzNet, sims: u32) -> ((u8, u8, u8), Vec<((u8, u8, u8), u32)>, f32) {
        let mut s = mcts::Searcher::new(&net.net);
        let (acts, visits, v) = s.search(&self.g.pos, &counts(&self.g.bag), &search_cfg(sims, 1.5, 0.2, 10.0, 0.0), None);
        let best = mcts::argmax_visits(&acts, &visits, None);
        ((best.source, best.color, best.dest), acts.iter().zip(&visits).map(|(a, &n)| ((a.source, a.color, a.dest), n)).collect(), v)
    }
}

/// A playing bot: network + search with an evaluation cache kept across moves (exact, scoped by bag and round).
#[pyclass(module = "azul_fast._azul_fast")]
pub struct Bot {
    net: Arc<Net>,
    tree: std::sync::Mutex<crate::batch::Tree>,
    #[pyo3(get, set)]
    sims: u32,
}

#[pymethods]
impl Bot {
    #[new]
    #[pyo3(signature = (net, sims=1024))]
    fn new(net: &AzNet, sims: u32) -> Self {
        Bot { net: net.net.clone(), tree: std::sync::Mutex::new(crate::batch::Tree::new()), sims }
    }

    /// Choose a move: returns (action, [(action, visits)], value for the player to move).
    fn choose(&self, py: Python<'_>, game: &FastGame) -> PyResult<((u8, u8, u8), Vec<((u8, u8, u8), u32)>, f32)> {
        if game.g.game_over() {
            return Err(PyValueError::new_err("game is over"));
        }
        let (pos, bag, sims, net) = (game.g.pos, counts(&game.g.bag), self.sims, self.net.clone());
        let tree = &self.tree;
        let (acts, visits, v) = py.detach(move || {
            let mut t = tree.lock().unwrap();
            t.reset(&pos, bag, search_cfg(sims, 1.5, 0.2, 10.0, 0.0), false, 0);
            crate::batch::search_one(&net, &mut t, &mut mcts::Rng::new(0))
        });
        let best = mcts::argmax_visits(&acts, &visits, None);
        Ok(((best.source, best.color, best.dest), acts.iter().zip(&visits).map(|(a, &n)| ((a.source, a.color, a.dest), n)).collect(), v))
    }
}

fn to_bytes<'py, T: Copy>(py: Python<'py>, v: &[T]) -> Bound<'py, PyBytes> {
    let b = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) };
    PyBytes::new(py, b)
}

/// Multi-threaded self-play. Returns a dict of raw little-endian arrays (x f32[n,F], pi f32[n,180], mask u8[n,180],
/// z f32[n], margin f32[n], after u8[n]) and statistics.
#[pyfunction]
#[pyo3(signature = (net, seeds, threads=12, sims=128, fast_sims=24, p_full=0.25, temp_moves=12,
                    c_puct=1.5, fpu=0.2, dir_alpha_total=10.0, dir_eps=0.25, rng_seed=0, max_moves=400, parallel=128, cache=true))]
fn selfplay<'py>(py: Python<'py>, net: &AzNet, seeds: Vec<u64>, threads: usize, sims: u32, fast_sims: u32, p_full: f32,
                 temp_moves: u32, c_puct: f32, fpu: f32, dir_alpha_total: f32, dir_eps: f32, rng_seed: u64, max_moves: u32, parallel: usize, cache: bool)
                 -> PyResult<Bound<'py, PyDict>> {
    let cfg = SelfPlayCfg { search: search_cfg(sims, c_puct, fpu, dir_alpha_total, dir_eps), p_full, fast_sims, temp_moves, max_moves };
    let n = net.net.clone();
    let threads = threads.max(1);
    let all = py.detach(move || {
        let mut out = mcts::Samples::default();
        let next = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|sc| {
            let hs: Vec<_> = (0..threads).map(|_| {
                let (n, seeds, next) = (&n, &seeds, &next);
                sc.spawn(move || crate::batch::selfplay_batched(n, seeds, next, &cfg, rng_seed, parallel.max(1), cache))
            }).collect();
            for h in hs {
                out.extend(h.join().unwrap());
            }
        });
        out
    });
    let d = PyDict::new(py);
    d.set_item("x", to_bytes(py, &all.x))?;
    d.set_item("pi", to_bytes(py, &all.pi))?;
    d.set_item("mask", to_bytes(py, &all.mask))?;
    d.set_item("z", to_bytes(py, &all.z))?;
    d.set_item("margin", to_bytes(py, &all.margin))?;
    d.set_item("after", to_bytes(py, &all.after))?;
    d.set_item("n", all.len())?;
    d.set_item("games", all.games)?;
    d.set_item("moves", all.moves)?;
    d.set_item("mean_score", (all.p0_score + all.p1_score) / (2.0 * all.games.max(1) as f64))?;
    d.set_item("draws", all.draws)?;
    d.set_item("truncated", all.truncated)?;
    d.set_item("max_len", all.max_len)?;
    for (k, v) in [("evals", all.evals), ("cache_hits", all.cache_hits), ("forced", all.forced),
                   ("batch_sum", all.batch_sum), ("batches", all.batches)] {
        d.set_item(k, v)?;
    }
    Ok(d)
}

/// Paired, seat-swapped matches between two networks with search (batched). Returns [(seed, a_seat, a_outcome, a_margin)].
#[pyfunction]
#[pyo3(signature = (net_a, net_b, seeds, sims_a=128, sims_b=128, threads=8, parallel=64))]
fn arena(py: Python<'_>, net_a: &AzNet, net_b: &AzNet, seeds: Vec<u64>, sims_a: u32, sims_b: u32, threads: usize,
         parallel: usize) -> Vec<(u64, u8, f32, i32)> {
    let (a, b) = (net_a.net.clone(), net_b.net.clone());
    let jobs: Vec<(u64, u8)> = seeds.iter().flat_map(|&s| [(s, 0u8), (s, 1u8)]).collect();
    py.detach(move || {
        let next = std::sync::atomic::AtomicUsize::new(0);
        let mut out = vec![];
        std::thread::scope(|sc| {
            let hs: Vec<_> = (0..threads.max(1)).map(|_| {
                let (a, b, jobs, next) = (&a, &b, &jobs, &next);
                sc.spawn(move || crate::batch::arena_batched([a, b], [sims_a, sims_b], jobs, next, parallel))
            }).collect();
            for h in hs {
                out.extend(h.join().unwrap());
            }
        });
        out.sort_by_key(|r| (r.0, r.1));
        out
    })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<AzNet>()?;
    m.add_class::<Bot>()?;
    m.add_function(wrap_pyfunction!(selfplay, m)?)?;
    m.add_function(wrap_pyfunction!(arena, m)?)?;
    m.add("FEATURE_SIZE", F)?;
    Ok(())
}
