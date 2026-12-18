//! Register liveness over the CFG blocks, solved once on first use.

use super::opinfo::{op_dst, op_reads};
use super::Lifter;
use crate::cfg::NodeId;
use hlbc::opcodes::Opcode;

impl<'a> Lifter<'a> {
    fn solve_liveness(&mut self) {
        let n = self.nregs;
        let words = (n + 63) / 64;
        let nodes = self.cfg.nodes();
        let nn = nodes.len();
        let mut gen = vec![0u64; nn * words];
        let mut kill = vec![0u64; nn * words];
        for (ni, node) in nodes.iter().enumerate() {
            let base = ni * words;
            for idx in node.ops() {
                let op = &self.ops[idx];
                op_reads(op, true, |r| {
                    let r = r as usize;
                    if r < n && kill[base + r / 64] >> (r % 64) & 1 == 0 {
                        gen[base + r / 64] |= 1 << (r % 64);
                    }
                });
                if !matches!(op, Opcode::Setref { .. }) {
                    if let Some(d) = op_dst(op) {
                        let d = d as usize;
                        if d < n {
                            kill[base + d / 64] |= 1 << (d % 64);
                        }
                    }
                }
            }
        }
        let mut live = gen.clone();
        let mut changed = true;
        while changed {
            changed = false;
            for ni in (0..nn).rev() {
                for w in 0..words {
                    let mut out = 0u64;
                    for e in nodes[ni].edges() {
                        out |= live[e.target.0 as usize * words + w];
                    }
                    let new = gen[ni * words + w] | (out & !kill[ni * words + w]);
                    if new != live[ni * words + w] {
                        live[ni * words + w] = new;
                        changed = true;
                    }
                }
            }
        }
        self.live = Some(live);
    }

    /// Whether any path from `node` reads the incoming value of `reg` before
    /// overwriting it. Void registers carry no value and are never live.
    pub(super) fn register_live_at(&mut self, node: Option<NodeId>, reg: u32) -> bool {
        let Some(node) = node else { return false };
        if self.is_void[reg as usize] {
            return false;
        }
        if self.live.is_none() {
            self.solve_liveness();
        }
        let words = (self.nregs + 63) / 64;
        let live = self.live.as_ref().unwrap();
        live[node.0 as usize * words + reg as usize / 64] >> (reg % 64) & 1 != 0
    }
}
