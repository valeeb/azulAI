//! Fast Rust engine for azulAI, bit-exact with `azul_ai.game` (same seed and actions give the same game).
pub mod engine;
pub mod mt;
#[cfg(feature = "python")]
mod py;
