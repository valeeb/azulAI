//! Observation features for the learned bot, from the view of the player to move.
//!
//! Uses only public information: both boards, factories, center, and the *composition* of bag and discard lid
//! (derivable from public history, as heuristic-v2's tracker does). Never the bag order.
//! A position after the last move of a round but before the refill ("afterstate") has empty supplies and flag 1;
//! the player to move is then the next round's starting player.

use crate::engine::*;

pub const BOARD_F: usize = 25 + 35 + 2 + 1 + 15 + 2 + 25;
pub const F: usize = 2 * BOARD_F + 25 + 5 + 1 + 15 + 12 + 6;

fn board_features(b: &Board, out: &mut Vec<f32>) {
    for r in 0..NC {
        for c in 0..NC {
            out.push((b.wall[r][c] != EMPTY) as i32 as f32);
        }
    }
    for r in 0..NC {
        for c in 0..NC {
            out.push((b.line_len[r] > 0 && b.line_color[r] as usize == c) as i32 as f32);
        }
        out.push(b.line_len[r] as f32 / (r + 1) as f32);
        out.push((r + 1 - b.line_len[r] as usize) as f32 / 5.0);
    }
    let items = (b.floor_len + b.marker as u8).min(7);
    out.push(items as f32 / 7.0);
    out.push(b.marker as i32 as f32);
    out.push(b.score as f32 / 100.0);
    let mut rows = [0f32; NC];
    let mut cols = [0f32; NC];
    let mut colors = [0f32; NC];
    for r in 0..NC {
        for c in 0..NC {
            if b.wall[r][c] != EMPTY {
                rows[r] += 1.0;
                cols[c] += 1.0;
                colors[b.wall[r][c] as usize] += 1.0;
            }
        }
    }
    for v in rows.iter().chain(cols.iter()).chain(colors.iter()) {
        out.push(v / 5.0);
    }
    // points if the round were tiled now, and the current floor penalty
    let mut wall = b.wall;
    let mut pts = 0;
    for r in 0..NC {
        if b.line_len[r] as usize == r + 1 {
            let col = wall_col(r, b.line_color[r] as usize);
            pts += placement_score(&wall, r, col);
            wall[r][col] = b.line_color[r];
        }
    }
    out.push(pts as f32 / 20.0);
    out.push(-FLOOR_PEN[..items as usize].iter().sum::<i32>() as f32 / 14.0);
    for r in 0..NC {
        for c in 0..NC {
            out.push(b.can_place(r, c) as i32 as f32);
        }
    }
}

/// `bag` and `lid` are per-color counts. `afterstate` marks a tiled, not yet refilled position.
pub fn encode(p: &Pos, bag: &[u8; NC], lid: &[u8; NC], afterstate: bool, out: &mut Vec<f32>) {
    out.clear();
    let me = p.current as usize;
    board_features(&p.boards[me], out);
    board_features(&p.boards[1 - me], out);
    for f in 0..5 {
        for c in 0..NC {
            out.push(p.factories[f][c] as f32 / 4.0);
        }
    }
    for c in 0..NC {
        out.push(p.center[c] as f32 / 15.0);
    }
    out.push(p.marker_center as i32 as f32);
    let mut total = [0f32; NC];
    let mut maxs = [0f32; NC];
    let mut nsrc = [0f32; NC];
    for s in 0..6 {
        let src = if s == 5 { &p.center } else { &p.factories[s] };
        for c in 0..NC {
            let n = src[c] as f32;
            total[c] += n;
            if n > maxs[c] {
                maxs[c] = n;
            }
            if n > 0.0 {
                nsrc[c] += 1.0;
            }
        }
    }
    for c in 0..NC {
        out.push(total[c] / 20.0);
        out.push(maxs[c] / 8.0);
        out.push(nsrc[c] / 6.0);
    }
    let (mut nb, mut nl) = (0f32, 0f32);
    for c in 0..NC {
        out.push(bag[c] as f32 / 20.0);
        out.push(lid[c] as f32 / 20.0);
        nb += bag[c] as f32;
        nl += lid[c] as f32;
    }
    out.push(nb / 100.0);
    out.push(nl / 100.0);
    let diff = p.boards[me].score - p.boards[1 - me].score;
    out.push(diff as f32 / 50.0);
    out.push(p.round as f32 / 10.0);
    out.push((p.next_starting as usize == me) as i32 as f32);
    out.push((p.starting as usize == me) as i32 as f32);
    out.push(total.iter().sum::<f32>() / 20.0);
    out.push(afterstate as i32 as f32);
    debug_assert_eq!(out.len(), F);
}

pub fn counts(tiles: &[u8]) -> [u8; NC] {
    let mut c = [0u8; NC];
    for &t in tiles {
        c[t as usize] += 1;
    }
    c
}
