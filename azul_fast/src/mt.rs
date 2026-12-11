//! MT19937 matching CPython's `random.Random` bit for bit: seeding from an int, `getrandbits`,
//! `_randbelow` and `shuffle`. This keeps the Rust engine's tile draws identical to `azul_ai.game`.

pub const N: usize = 624;
const M: usize = 397;

#[derive(Clone)]
pub struct Mt {
    pub mt: [u32; N],
    pub idx: usize,
}

impl Mt {
    fn init_genrand(s: u32) -> Mt {
        let mut mt = [0u32; N];
        mt[0] = s;
        for i in 1..N {
            mt[i] = 1812433253u32.wrapping_mul(mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_add(i as u32);
        }
        Mt { mt, idx: N }
    }

    fn init_by_array(key: &[u32]) -> Mt {
        let mut r = Mt::init_genrand(19650218);
        let mt = &mut r.mt;
        let (mut i, mut j) = (1usize, 0usize);
        let mut k = N.max(key.len());
        while k > 0 {
            mt[i] = (mt[i] ^ (mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_mul(1664525))
                .wrapping_add(key[j])
                .wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i >= N {
                mt[0] = mt[N - 1];
                i = 1;
            }
            if j >= key.len() {
                j = 0;
            }
            k -= 1;
        }
        k = N - 1;
        while k > 0 {
            mt[i] = (mt[i] ^ (mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_mul(1566083941)).wrapping_sub(i as u32);
            i += 1;
            if i >= N {
                mt[0] = mt[N - 1];
                i = 1;
            }
            k -= 1;
        }
        mt[0] = 0x8000_0000;
        r
    }

    /// `random.Random(seed)` for a non-negative integer seed (CPython uses abs(seed)).
    pub fn from_seed(seed: u64) -> Mt {
        let lo = seed as u32;
        let hi = (seed >> 32) as u32;
        if hi == 0 {
            Mt::init_by_array(&[lo])
        } else {
            Mt::init_by_array(&[lo, hi])
        }
    }

    pub fn from_state(words: &[u32], idx: usize) -> Mt {
        let mut mt = [0u32; N];
        mt.copy_from_slice(&words[..N]);
        Mt { mt, idx }
    }

    #[inline]
    pub fn genrand_u32(&mut self) -> u32 {
        if self.idx >= N {
            let mag01 = [0u32, 0x9908_b0df];
            let mut kk = 0;
            while kk < N - M {
                let y = (self.mt[kk] & 0x8000_0000) | (self.mt[kk + 1] & 0x7fff_ffff);
                self.mt[kk] = self.mt[kk + M] ^ (y >> 1) ^ mag01[(y & 1) as usize];
                kk += 1;
            }
            while kk < N - 1 {
                let y = (self.mt[kk] & 0x8000_0000) | (self.mt[kk + 1] & 0x7fff_ffff);
                self.mt[kk] = self.mt[kk + M - N] ^ (y >> 1) ^ mag01[(y & 1) as usize];
                kk += 1;
            }
            let y = (self.mt[N - 1] & 0x8000_0000) | (self.mt[0] & 0x7fff_ffff);
            self.mt[N - 1] = self.mt[M - 1] ^ (y >> 1) ^ mag01[(y & 1) as usize];
            self.idx = 0;
        }
        let mut y = self.mt[self.idx];
        self.idx += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }

    /// CPython `getrandbits(k)` for 1 <= k <= 32.
    #[inline]
    pub fn getrandbits(&mut self, k: u32) -> u32 {
        self.genrand_u32() >> (32 - k)
    }

    /// CPython `_randbelow_with_getrandbits(n)`.
    #[inline]
    pub fn randbelow(&mut self, n: u32) -> u32 {
        let k = 32 - n.leading_zeros();
        let mut r = self.getrandbits(k);
        while r >= n {
            r = self.getrandbits(k);
        }
        r
    }

    /// CPython `random.shuffle`.
    pub fn shuffle(&mut self, x: &mut [u8]) {
        if x.len() < 2 {
            return;
        }
        for i in (1..x.len()).rev() {
            let j = self.randbelow(i as u32 + 1) as usize;
            x.swap(i, j);
        }
    }
}
