//! Behavioural-equivalence signatures for HashLink bytecode.
//!
//! Port of `crashlink.equivalence` to idiomatic Rust. Produces a canonical
//! behavioural digest proving two functions are equivalent despite
//! register-allocation, layout, or constant-pool differences.

pub mod build;
pub mod digest;
pub mod lift;
pub mod names;
pub mod score;

mod sccp;
mod signature;
pub use signature::{equivalent, signature, Signature, Signer};
