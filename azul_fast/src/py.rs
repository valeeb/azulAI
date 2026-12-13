//! Python bindings for the engine: `azul_fast.FastGame`. The search bot's bindings live in `py_bot.rs`.
use crate::engine::*;
use crate::mt::Mt;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

/// A game on the Rust engine. Same seed + same actions = same game as `azul_ai.game`.
#[pyclass(module = "azul_fast._azul_fast")]
#[derive(Clone)]
pub struct FastGame {
    pub g: Game,
    pub seed: u64,
    pub seed_negative: bool,
}

fn act(t: (u8, u8, u8)) -> Action {
    Action { source: t.0, color: t.1, dest: t.2 }
}

#[pymethods]
impl FastGame {
    #[new]
    #[pyo3(signature = (seed=0, starting_player=0))]
    fn new(seed: u64, starting_player: u8) -> PyResult<Self> {
        if starting_player > 1 {
            return Err(PyValueError::new_err("starting_player must be 0 or 1"));
        }
        Ok(FastGame {
            g: Game::new(seed, starting_player),
            seed,
            seed_negative: false,
        })
    }

    /// Build from an `azul_ai.game.GameState` (any point in a game, including its RNG state).
    #[staticmethod]
    fn from_state(state: &Bound<'_, PyAny>) -> PyResult<Self> {
        let rng_state = state.getattr("rng_state")?;
        let words: Vec<u64> = rng_state.get_item(1)?.extract()?;
        if words.len() != 625 {
            return Err(PyValueError::new_err("unexpected rng_state"));
        }
        let w32: Vec<u32> = words[..624].iter().map(|&x| x as u32).collect();
        let rng = Mt::from_state(&w32, words[624] as usize);
        let mut boards = [Board::empty(); 2];
        let players = state.getattr("players")?;
        for p in 0..2 {
            let pb = players.get_item(p)?;
            let b = &mut boards[p];
            let wall: Vec<Vec<i8>> = pb.getattr("wall")?.extract()?;
            for r in 0..NC {
                for c in 0..NC {
                    b.wall[r][c] = wall[r][c];
                }
            }
            let lines: Vec<Vec<u8>> = pb.getattr("pattern_lines")?.extract()?;
            for r in 0..NC {
                b.line_len[r] = lines[r].len() as u8;
                b.line_color[r] = if lines[r].is_empty() { EMPTY } else { lines[r][0] as i8 };
            }
            let floor: Vec<u8> = pb.getattr("floor_tiles")?.extract()?;
            b.floor_len = floor.len() as u8;
            b.floor[..floor.len()].copy_from_slice(&floor);
            b.marker = pb.getattr("marker_on_floor")?.extract()?;
            b.score = pb.getattr("score")?.extract()?;
        }
        let fac: Vec<Vec<u8>> = state.getattr("factories")?.extract()?;
        let mut factories = [[0u8; NC]; 5];
        for f in 0..5 {
            factories[f].copy_from_slice(&fac[f]);
        }
        let cen: Vec<u8> = state.getattr("center")?.extract()?;
        let mut center = [0u8; NC];
        center.copy_from_slice(&cen);
        let seed_value = state.getattr("seed")?;
        let (seed, seed_negative) = match seed_value.extract::<u64>() {
            Ok(seed) => (seed, false),
            Err(_) => {
                let seed: i64 = seed_value.extract()?;
                (seed.unsigned_abs(), true)
            }
        };
        let game_over: bool = state.getattr("game_over")?.extract()?;
        if game_over {
            return Err(PyValueError::new_err("game is already over"));
        }
        Ok(FastGame {
            g: Game {
                pos: Pos {
                    boards,
                    factories,
                    center,
                    marker_center: state.getattr("first_player_marker_in_center")?.extract()?,
                    starting: state.getattr("starting_player")?.extract()?,
                    next_starting: state.getattr("next_starting_player")?.extract()?,
                    current: state.getattr("current_player")?.extract()?,
                    round: state.getattr("round_number")?.extract()?,
                    total_actions: state.getattr("total_actions")?.extract()?,
                },
                bag: state.getattr("bag")?.extract()?,
                discard: state.getattr("discard")?.extract()?,
                rng,
                seed,
                result: None,
            },
            seed,
            seed_negative,
        })
    }

    fn copy(&self) -> Self {
        self.clone()
    }

    /// Legal actions as (source, color, destination), in `azul_ai.game.legal_actions` order.
    fn legal_actions(&self) -> Vec<(u8, u8, u8)> {
        if self.g.game_over() {
            return vec![];
        }
        let mut v = Vec::with_capacity(64);
        self.g.pos.legal(&mut v);
        v.iter().map(|a| (a.source, a.color, a.dest)).collect()
    }

    /// Legal actions as indices into the fixed 180-slot action space of `azul_ai.encoding`.
    fn legal_indices(&self) -> Vec<usize> {
        if self.g.game_over() {
            return vec![];
        }
        let mut v = Vec::with_capacity(64);
        self.g.pos.legal(&mut v);
        v.iter().map(|a| a.index()).collect()
    }

    /// Apply (source, color, destination). Returns (round_finished, game_finished).
    fn step(&mut self, action: (u8, u8, u8)) -> PyResult<(bool, bool)> {
        let a = act(action);
        if self.g.game_over() || !self.g.pos.is_legal(a) {
            return Err(PyValueError::new_err("action is not legal in the current state"));
        }
        let (_, r) = self.g.step(a);
        Ok((r.is_some(), self.g.game_over()))
    }

    fn step_index(&mut self, index: usize) -> PyResult<(bool, bool)> {
        if index >= ACTION_SIZE {
            return Err(PyValueError::new_err("action index must be in 0-179"));
        }
        let a = Action::from_index(index);
        self.step((a.source, a.color, a.dest))
    }

    #[getter]
    fn game_over(&self) -> bool {
        self.g.game_over()
    }
    #[getter]
    fn current_player(&self) -> u8 {
        self.g.pos.current
    }
    #[getter]
    fn round_number(&self) -> u16 {
        self.g.pos.round
    }
    #[getter]
    fn total_actions(&self) -> u32 {
        self.g.pos.total_actions
    }
    #[getter]
    fn scores(&self) -> (i32, i32) {
        (self.g.pos.boards[0].score, self.g.pos.boards[1].score)
    }

    /// None, or dict(final_scores, scores_before_bonuses, endgame_bonuses, completed_rows, winners).
    fn result<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(r) = self.g.result else { return Ok(None) };
        let d = PyDict::new(py);
        d.set_item("final_scores", (r.final_scores[0], r.final_scores[1]))?;
        d.set_item("scores_before_bonuses", (r.before_bonus[0], r.before_bonus[1]))?;
        d.set_item("endgame_bonuses", (r.bonus[0], r.bonus[1]))?;
        d.set_item("completed_rows", (r.rows[0], r.rows[1]))?;
        let w: Vec<u8> = if r.winner == 2 { vec![0, 1] } else { vec![r.winner] };
        d.set_item("winners", PyTuple::new(py, w)?)?;
        Ok(Some(d))
    }

    /// Full state as plain Python values, in `azul_ai.game.GameState` field layout (rng as (words, index)).
    fn snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let p = &self.g.pos;
        let d = PyDict::new(py);
        let mut players = vec![];
        for b in &p.boards {
            let pd = PyDict::new(py);
            let wall: Vec<Vec<i8>> = b.wall.iter().map(|r| r.to_vec()).collect();
            let lines: Vec<Vec<u8>> =
                (0..NC).map(|r| vec![b.line_color[r].max(0) as u8; b.line_len[r] as usize]).collect();
            pd.set_item("wall", wall)?;
            pd.set_item("pattern_lines", lines)?;
            pd.set_item("floor_tiles", b.floor[..b.floor_len as usize].to_vec())?;
            pd.set_item("marker_on_floor", b.marker)?;
            pd.set_item("score", b.score)?;
            players.push(pd);
        }
        d.set_item("players", players)?;
        d.set_item("factories", p.factories.iter().map(|f| f.to_vec()).collect::<Vec<_>>())?;
        d.set_item("center", p.center.to_vec())?;
        d.set_item("first_player_marker_in_center", p.marker_center)?;
        d.set_item("bag", self.g.bag.clone())?;
        d.set_item("discard", self.g.discard.clone())?;
        if self.seed_negative {
            let seed = if self.seed == 1 << 63 {
                i64::MIN
            } else {
                -(self.seed as i64)
            };
            d.set_item("seed", seed)?;
        } else {
            d.set_item("seed", self.seed)?;
        }
        d.set_item("starting_player", p.starting)?;
        d.set_item("next_starting_player", p.next_starting)?;
        d.set_item("current_player", p.current)?;
        d.set_item("round_number", p.round)?;
        d.set_item("total_actions", p.total_actions)?;
        d.set_item("rng", (self.g.rng.mt.to_vec(), self.g.rng.idx))?;
        Ok(d)
    }
}

/// Benchmark: uniformly random self-play. Returns (games, actions).
#[pyfunction]
fn random_playouts(games: u64, seed: u64) -> (u64, u64) {
    let mut rng = Mt::from_seed(seed);
    let mut acts = 0u64;
    let mut legal = Vec::with_capacity(128);
    for gi in 0..games {
        let mut g = Game::new(seed.wrapping_add(gi), 0);
        while !g.game_over() {
            g.pos.legal(&mut legal);
            let a = legal[rng.randbelow(legal.len() as u32) as usize];
            g.step(a);
            acts += 1;
        }
    }
    (games, acts)
}

#[pymodule]
fn _azul_fast(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<FastGame>()?;
    m.add_function(wrap_pyfunction!(random_playouts, m)?)?;
    m.add("ACTION_SIZE", ACTION_SIZE)?;
    crate::py_bot::register(m)?;
    Ok(())
}
