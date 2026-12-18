//! Small bitset helpers for node and register sets.

use crate::cfg::NodeId;

/// A fixed-capacity set of indices stored as `u64` words.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct Bits(pub Vec<u64>);

impl Bits {
    /// An empty set able to hold `len` indices.
    pub fn new(len: usize) -> Bits {
        Bits(vec![0; (len + 63) / 64])
    }
    pub fn get(&self, i: usize) -> bool {
        self.0[i / 64] >> (i % 64) & 1 != 0
    }
    pub fn set(&mut self, i: usize) {
        self.0[i / 64] |= 1 << (i % 64);
    }
    pub fn clear(&mut self, i: usize) {
        self.0[i / 64] &= !(1 << (i % 64));
    }
    pub fn node(&self, n: NodeId) -> bool {
        self.get(n.0 as usize)
    }
    pub fn set_node(&mut self, n: NodeId) {
        self.set(n.0 as usize)
    }
    pub fn union_with(&mut self, other: &Bits) {
        for (a, b) in self.0.iter_mut().zip(&other.0) {
            *a |= *b;
        }
    }
}
