//! Fast Rust engine for azulAI, bit-exact with `azul_ai.game` (same seed and actions give the same game),
//! plus the AlphaZero-style search bot: feature encoder, network inference, batched PUCT search and self-play.
pub mod batch;
pub mod engine;
pub mod features;
pub mod mcts;
pub mod mt;
pub mod net;
#[cfg(feature = "python")]
mod py;
#[cfg(feature = "python")]
mod py_bot;
