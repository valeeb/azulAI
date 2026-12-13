//! Residual MLP forward pass (mirrors `azul_ai.alphazero.model.AzulNet`), so search and self-play need no PyTorch.
//!
//! File format (little endian): b"AZN1", u32 n_in, u32 hidden, u32 blocks, u32 n_actions, then f32 arrays:
//! W_in[h][n_in], b_in[h], per block (W1[h][h], b1[h], W2[h][h], b2[h]), W_pol[A][h], b_pol[A], w_val[h], b_val, w_mar[h], b_mar.

pub struct Net {
    pub n_in: usize,
    pub h: usize,
    pub blocks: usize,
    pub n_act: usize,
    w_in: Vec<f32>,
    b_in: Vec<f32>,
    blk: Vec<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)>,
    w_pol: Vec<f32>,
    b_pol: Vec<f32>,
    w_val: Vec<f32>,
    b_val: f32,
    w_mar: Vec<f32>,
    b_mar: f32,
}

pub struct Scratch {
    h: Vec<f32>,
    t: Vec<f32>,
    u: Vec<f32>,
}

impl Scratch {
    pub fn new(net: &Net) -> Scratch {
        Scratch { h: vec![0.0; net.h], t: vec![0.0; net.h], u: vec![0.0; net.h] }
    }
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let ca = a.chunks_exact(8);
    let cb = b.chunks_exact(8);
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for k in 0..8 {
            acc[k] += x[k] * y[k];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (x, y) in ra.iter().zip(rb) {
        s += x * y;
    }
    s
}

fn matvec(w: &[f32], b: &[f32], x: &[f32], out: &mut [f32]) {
    let n = x.len();
    for (j, o) in out.iter_mut().enumerate() {
        *o = dot(&w[j * n..(j + 1) * n], x) + b[j];
    }
}

impl Net {
    pub fn from_bytes(buf: &[u8]) -> Result<Net, String> {
        if buf.len() < 20 || &buf[..4] != b"AZN1" {
            return Err("not an AZN1 weights file".into());
        }
        let u = |i: usize| u32::from_le_bytes(buf[4 + 4 * i..8 + 4 * i].try_into().unwrap()) as usize;
        let (n_in, h, blocks, n_act) = (u(0), u(1), u(2), u(3));
        let floats: Vec<f32> = buf[20..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let mut off = 0;
        let mut take = |n: usize| -> Result<Vec<f32>, String> {
            if off + n > floats.len() {
                return Err("weights file too short".into());
            }
            let v = floats[off..off + n].to_vec();
            off += n;
            Ok(v)
        };
        let w_in = take(h * n_in)?;
        let b_in = take(h)?;
        let mut blk = vec![];
        for _ in 0..blocks {
            blk.push((take(h * h)?, take(h)?, take(h * h)?, take(h)?));
        }
        let w_pol = take(n_act * h)?;
        let b_pol = take(n_act)?;
        let w_val = take(h)?;
        let b_val = take(1)?[0];
        let w_mar = take(h)?;
        let b_mar = take(1)?[0];
        if off != floats.len() {
            return Err("weights file has trailing data".into());
        }
        Ok(Net { n_in, h, blocks, n_act, w_in, b_in, blk, w_pol, b_pol, w_val, b_val, w_mar, b_mar })
    }

    /// Trunk forward; leaves the final hidden activation in `s.h`.
    fn trunk(&self, x: &[f32], s: &mut Scratch) {
        matvec(&self.w_in, &self.b_in, x, &mut s.h);
        for v in s.h.iter_mut() {
            *v = v.max(0.0);
        }
        for (w1, b1, w2, b2) in &self.blk {
            matvec(w1, b1, &s.h, &mut s.t);
            for v in s.t.iter_mut() {
                *v = v.max(0.0);
            }
            matvec(w2, b2, &s.t, &mut s.u);
            for (hv, tv) in s.h.iter_mut().zip(s.u.iter()) {
                *hv = (*hv + tv).max(0.0);
            }
        }
    }

    /// Value in [-1, 1] for the player to move, plus logits for the requested action indices only.
    pub fn eval(&self, x: &[f32], actions: &[usize], logits: &mut Vec<f32>, s: &mut Scratch) -> (f32, f32) {
        self.trunk(x, s);
        logits.clear();
        for &a in actions {
            logits.push(dot(&self.w_pol[a * self.h..(a + 1) * self.h], &s.h) + self.b_pol[a]);
        }
        let v = (dot(&self.w_val, &s.h) + self.b_val).tanh();
        let m = dot(&self.w_mar, &s.h) + self.b_mar;
        (v, m)
    }

    pub fn value(&self, x: &[f32], s: &mut Scratch) -> f32 {
        self.trunk(x, s);
        (dot(&self.w_val, &s.h) + self.b_val).tanh()
    }
}

// ---------------------------------------------------------------- batched forward (matrix-matrix)
#[cfg(target_os = "macos")]
#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    fn cblas_sgemm(order: i32, ta: i32, tb: i32, m: i32, n: i32, k: i32, alpha: f32, a: *const f32, lda: i32,
                   b: *const f32, ldb: i32, beta: f32, c: *mut f32, ldc: i32);
}

/// C[b][o] = beta*C[b][o] + sum_i A[b][i] * W[o][i]   (A: b x k row-major, W: o x k row-major)
fn gemm_nt(a: &[f32], w: &[f32], c: &mut [f32], b: usize, o: usize, k: usize, beta: f32) {
    #[cfg(target_os = "macos")]
    unsafe {
        cblas_sgemm(101, 111, 112, b as i32, o as i32, k as i32, 1.0, a.as_ptr(), k as i32, w.as_ptr(), k as i32, beta,
                    c.as_mut_ptr(), o as i32);
    }
    #[cfg(not(target_os = "macos"))]
    for r in 0..b {
        for j in 0..o {
            let d = dot(&a[r * k..(r + 1) * k], &w[j * k..(j + 1) * k]);
            c[r * o + j] = if beta == 0.0 { d } else { beta * c[r * o + j] + d };
        }
    }
}

pub struct BatchScratch {
    h: Vec<f32>,
    t: Vec<f32>,
}

impl BatchScratch {
    pub fn new() -> BatchScratch {
        BatchScratch { h: vec![], t: vec![] }
    }
}

impl Net {
    /// Batched forward: x is b x n_in. Writes values (tanh) to `values[..b]` and all 180 logits per row to `logits`.
    pub fn eval_batch(&self, x: &[f32], b: usize, values: &mut Vec<f32>, logits: &mut Vec<f32>, s: &mut BatchScratch) {
        let h = self.h;
        s.h.resize(b * h, 0.0);
        s.t.resize(b * h, 0.0);
        gemm_nt(&x[..b * self.n_in], &self.w_in, &mut s.h, b, h, self.n_in, 0.0);
        for r in 0..b {
            for j in 0..h {
                let v = &mut s.h[r * h + j];
                *v = (*v + self.b_in[j]).max(0.0);
            }
        }
        for (w1, b1, w2, b2) in &self.blk {
            gemm_nt(&s.h, w1, &mut s.t, b, h, h, 0.0);
            for r in 0..b {
                for j in 0..h {
                    let v = &mut s.t[r * h + j];
                    *v = (*v + b1[j]).max(0.0);
                }
            }
            // h = relu(h + t W2^T + b2): accumulate into h with beta = 1
            let t = std::mem::take(&mut s.t);
            gemm_nt(&t, w2, &mut s.h, b, h, h, 1.0);
            s.t = t;
            for r in 0..b {
                for j in 0..h {
                    let v = &mut s.h[r * h + j];
                    *v = (*v + b2[j]).max(0.0);
                }
            }
        }
        logits.resize(b * self.n_act, 0.0);
        gemm_nt(&s.h, &self.w_pol, logits, b, self.n_act, h, 0.0);
        values.resize(b, 0.0);
        for r in 0..b {
            for j in 0..self.n_act {
                logits[r * self.n_act + j] += self.b_pol[j];
            }
            values[r] = (dot(&s.h[r * h..(r + 1) * h], &self.w_val) + self.b_val).tanh();
        }
    }
}
