//! Control flow graph construction and analysis.
//!
//! Port of crashlink's `decomp/cfg.py` stage. [`CfGraph::build`] splits a
//! function's ops into basic blocks, threads jumps, eliminates dead code, then
//! computes the structural analyses the IR lifter consumes: predecessors,
//! dominators, post-dominators, immediate post-dominators and natural loops.

use std::ops::{Index, Range};

use hlbc::opcodes::Opcode;
use hlbc::types::Function;

/// Index of a basic block ([`Node`]) in a [`CfGraph`].
///
/// Indices are `0..graph.nodes().len()`, in ascending op order.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct NodeId(pub u32);

/// Why control flows from one block to another.
///
/// Mirrors the branch labels of the original implementation, including the
/// trap semantics: a `Trap` has a [`Trap`] edge to its handler and a
/// [`Fallthrough`] edge into the try body; `EndTrap` falls through.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EdgeKind {
    /// The condition of a conditional jump holds (jump target taken).
    True,
    /// The condition of a conditional jump fails (fall-through).
    False,
    /// Unconditional jump, or fall-through into the next block (`Throw` and
    /// `Rethrow` fall through too, except into a paired `EndTrap`).
    Unconditional,
    /// A `Switch` case was selected. The value is the case index.
    SwitchCase(u32),
    /// The `Switch` default case (fall-through; the switch's `end` operand is
    /// the boundary after the switch, not a jump target).
    Default,
    /// The `Trap` handler (jump target of the trap setup).
    Trap,
    /// `EndTrap` fall-through.
    EndTrap,
    /// `Trap` fall-through (the try body starts here).
    Fallthrough,
}

/// A control flow edge from a block to a target block.
#[derive(Clone, Copy, Debug)]
pub struct Edge {
    /// The target block.
    pub target: NodeId,
    /// Why control flows to the target.
    pub kind: EdgeKind,
}

/// A basic block: a contiguous range of ops, ended by a single terminating op.
#[derive(Clone, Debug)]
pub struct Node {
    start: usize,
    end: usize,
    edges: Vec<Edge>,
}

impl Node {
    /// The op range of this block, indexing the function's `ops`.
    pub fn ops(&self) -> Range<usize> {
        self.start..self.end
    }

    /// Index of the op terminating this block: always the last op of the
    /// range. For the trailing block of a function whose ops don't end on a
    /// terminator, that op is not an actual terminator.
    pub fn terminator(&self) -> usize {
        self.end - 1
    }

    /// Outgoing edges, in branch order.
    pub fn edges(&self) -> &[Edge] {
        &self.edges
    }
}

/// A natural loop: a header block and the blocks that can reach the back-edge
/// sources without leaving the header's dominance.
#[derive(Clone, Debug)]
pub struct NaturalLoop {
    /// The loop header: target of the loop's back edges.
    pub header: NodeId,
    /// The loop body, sorted by node index. Always contains the header.
    pub body: Vec<NodeId>,
}

/// The control flow graph of a function, with its structural analysis.
///
/// Built by [`CfGraph::build`] as:
/// 1. **split** the ops into basic blocks at jump targets and after
///    terminator ops (conditional jumps, `JAlways`, `Switch`, `Ret`, `Trap`,
///    `EndTrap`, `Throw`, `Rethrow`);
/// 2. **optimize** — thread chains of single-`JAlways` blocks (preserving
///    jump-only cycles, which encode infinite loops) and drop unreachable
///    blocks;
/// 3. **analyze** — predecessors, dominators, post-dominators, immediate
///    post-dominators and natural loops, all computed once and stored.
#[derive(Clone, Debug)]
pub struct CfGraph {
    nodes: Vec<Node>,
    entry: Option<NodeId>,
    preds: Vec<Vec<NodeId>>,
    dom: DomTree,
    pdom: Option<DomTree>,
    ipdom: Vec<Option<NodeId>>,
    loops: Vec<NaturalLoop>,
}

impl CfGraph {
    /// Build the control flow graph of `func`, optimized and analyzed.
    ///
    /// The graph owns only indices and edges: blocks reference the function's
    /// ops by range and the lifter re-reads the ops it needs.
    pub fn build(func: &Function) -> CfGraph {
        let ops = &func.ops;
        let nops = ops.len();
        if nops == 0 {
            return CfGraph {
                nodes: Vec::new(),
                entry: None,
                preds: Vec::new(),
                dom: DomTree::empty(),
                pdom: None,
                ipdom: Vec::new(),
                loops: Vec::new(),
            };
        }

        // Split: leaders are the jump targets. Conditional jumps, `JAlways`
        // and `Trap` jump by an offset, `Switch` jumps to each of its cases.
        let mut is_target = vec![false; nops];
        {
            let mut mark = |i: usize, off: i32| {
                if let Some(t) = jump_target(i, off, nops) {
                    is_target[t] = true;
                }
            };
            for (i, op) in ops.iter().enumerate() {
                if let Some(off) = conditional_offset(op) {
                    mark(i, off);
                } else {
                    match op {
                        Opcode::JAlways { offset } => mark(i, *offset),
                        Opcode::Trap { offset, .. } => mark(i, *offset),
                        Opcode::Switch { offsets, .. } => {
                            for off in offsets {
                                mark(i, *off);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        // Split after every terminator op too, giving contiguous blocks.
        let mut nodes: Vec<Node> = Vec::new();
        let mut start = 0;
        for i in 0..nops {
            if is_target[i] && i > start {
                nodes.push(Node {
                    start,
                    end: i,
                    edges: Vec::new(),
                });
                start = i;
            }
            if is_terminator(&ops[i]) {
                nodes.push(Node {
                    start,
                    end: i + 1,
                    edges: Vec::new(),
                });
                start = i + 1;
            }
        }
        if start < nops {
            nodes.push(Node {
                start,
                end: nops,
                edges: Vec::new(),
            });
        }

        // Edges, mirroring the original branch labels.
        for i in 0..nodes.len() {
            let last = nodes[i].end - 1;
            let next = nodes[i].end;
            let op = &ops[last];
            if let Some(off) = conditional_offset(op) {
                // Jump target is the true branch, fall-through the false one.
                if let Some(t) = jump_target(last, off, nops) {
                    let target = block_containing(&nodes, t);
                    nodes[i].edges.push(Edge {
                        target,
                        kind: EdgeKind::True,
                    });
                }
                if next < nops {
                    let target = block_containing(&nodes, next);
                    nodes[i].edges.push(Edge {
                        target,
                        kind: EdgeKind::False,
                    });
                }
            } else {
                match op {
                    Opcode::Switch { offsets, .. } => {
                        // A zero case offset is the fall-through, covered by
                        // the default edge.
                        for (case, off) in offsets.iter().enumerate() {
                            if *off != 0 {
                                if let Some(t) = jump_target(last, *off, nops) {
                                    let target = block_containing(&nodes, t);
                                    nodes[i].edges.push(Edge {
                                        target,
                                        kind: EdgeKind::SwitchCase(case as u32),
                                    });
                                }
                            }
                        }
                        if next < nops {
                            let target = block_containing(&nodes, next);
                            nodes[i].edges.push(Edge {
                                target,
                                kind: EdgeKind::Default,
                            });
                        }
                    }
                    Opcode::Trap { offset, .. } => {
                        if let Some(t) = jump_target(last, *offset, nops) {
                            let target = block_containing(&nodes, t);
                            nodes[i].edges.push(Edge {
                                target,
                                kind: EdgeKind::Trap,
                            });
                        }
                        if next < nops {
                            let target = block_containing(&nodes, next);
                            nodes[i].edges.push(Edge {
                                target,
                                kind: EdgeKind::Fallthrough,
                            });
                        }
                    }
                    Opcode::EndTrap { .. } => {
                        if next < nops {
                            let target = block_containing(&nodes, next);
                            nodes[i].edges.push(Edge {
                                target,
                                kind: EdgeKind::EndTrap,
                            });
                        }
                    }
                    Opcode::JAlways { offset } => {
                        if let Some(t) = jump_target(last, *offset, nops) {
                            let target = block_containing(&nodes, t);
                            nodes[i].edges.push(Edge {
                                target,
                                kind: EdgeKind::Unconditional,
                            });
                        }
                    }
                    // A return ends the block with no successor.
                    Opcode::Ret { .. } => {}
                    Opcode::Throw { .. } | Opcode::Rethrow { .. } => {
                        // A throw never continues into its paired EndTrap: that
                        // edge would let the trap's catch entry pose as the
                        // try/catch convergence point and leave the catch empty.
                        if next < nops && !matches!(&ops[next], Opcode::EndTrap { .. }) {
                            let target = block_containing(&nodes, next);
                            nodes[i].edges.push(Edge {
                                target,
                                kind: EdgeKind::Unconditional,
                            });
                        }
                    }
                    // Only the trailing block of a function ends on a
                    // non-terminator, and then there is no next block.
                    _ => {
                        if next < nops {
                            let target = block_containing(&nodes, next);
                            nodes[i].edges.push(Edge {
                                target,
                                kind: EdgeKind::Unconditional,
                            });
                        }
                    }
                }
            }
        }

        // Optimize: jump threading. Find the single-JAlways blocks.
        let n = nodes.len();
        let mut jumps: Vec<Option<u32>> = vec![None; n];
        for i in 0..n {
            let node = &nodes[i];
            if node.end - node.start == 1
                && node.edges.len() == 1
                && matches!(&ops[node.start], Opcode::JAlways { .. })
            {
                jumps[i] = Some(node.edges[0].target.0);
            }
        }

        // Resolve whole chains before mutating edges. Keep every member of a
        // jump-only cycle: removing its last node would erase an infinite loop.
        let mut resolved: Vec<Option<u32>> = vec![None; n];
        let mut stamp: Vec<u32> = vec![0; n];
        let mut pos: Vec<u32> = vec![0; n];
        let mut run = 0u32;
        for start in 0..n {
            if jumps[start].is_none() || resolved[start].is_some() {
                continue;
            }
            run += 1;
            let mut path: Vec<u32> = Vec::new();
            let mut node = start as u32;
            while jumps[node as usize].is_some()
                && resolved[node as usize].is_none()
                && stamp[node as usize] != run
            {
                stamp[node as usize] = run;
                pos[node as usize] = path.len() as u32;
                path.push(node);
                node = jumps[node as usize].unwrap();
            }
            if stamp[node as usize] == run {
                // Jump-only cycle: every member keeps itself.
                let cycle = pos[node as usize] as usize;
                for &member in &path[cycle..] {
                    resolved[member as usize] = Some(member);
                }
                path.truncate(cycle);
            }
            let target = resolved[node as usize].unwrap_or(node);
            for &member in path.iter().rev() {
                resolved[member as usize] = Some(target);
            }
        }

        // Redirect every edge through `resolved`, then drop threaded-away nodes.
        for node in &mut nodes {
            for edge in &mut node.edges {
                if let Some(r) = resolved[edge.target.0 as usize] {
                    edge.target = NodeId(r);
                }
            }
        }
        let mut entry = NodeId(0);
        if let Some(r) = resolved[0] {
            entry = NodeId(r);
        }
        let keep: Vec<bool> = (0..n)
            .map(|i| resolved[i].map_or(true, |r| r == i as u32))
            .collect();
        let (nodes, entry) = compact(nodes, &keep, entry);

        // Optimize: dead code elimination, a reachability sweep from the entry.
        let n = nodes.len();
        let mut reachable = vec![false; n];
        let mut worklist = vec![entry];
        while let Some(node) = worklist.pop() {
            if reachable[node.0 as usize] {
                continue;
            }
            reachable[node.0 as usize] = true;
            worklist.extend(nodes[node.0 as usize].edges.iter().map(|edge| edge.target));
        }
        let (nodes, entry) = compact(nodes, &reachable, entry);

        // Analyze.
        let n = nodes.len();
        let mut preds: Vec<Vec<u32>> = vec![Vec::new(); n];
        for i in 0..n as u32 {
            for edge in &nodes[i as usize].edges {
                preds[edge.target.0 as usize].push(i);
            }
        }
        let succ: Vec<Vec<u32>> = nodes
            .iter()
            .map(|node| node.edges.iter().map(|edge| edge.target.0).collect())
            .collect();
        let keys: Vec<u32> = nodes.iter().map(|node| node.start as u32).collect();

        // Dominators.
        let dom = DomTree::build(entry.0, n, &succ, &preds, &keys);

        // Natural loops: a back edge u -> v where v dominates u. The body is
        // every node that can reach u without leaving v's dominance.
        let mut loop_bits: Vec<Option<BitSet>> = vec![None; n];
        let mut processed: Vec<u32> = vec![0; n];
        let mut run = 0u32;
        for u in 0..n {
            for edge in &nodes[u].edges {
                let v = edge.target.0 as usize;
                if !dom.dominates(v as u32, u as u32) {
                    continue;
                }
                let bits = loop_bits[v].get_or_insert_with(|| BitSet::new(n));
                run += 1;
                processed[v] = run;
                processed[u] = run;
                bits.set(v);
                bits.set(u);
                let mut stack = vec![u];
                while let Some(current) = stack.pop() {
                    for &pred in &preds[current] {
                        if processed[pred as usize] != run && dom.dominates(v as u32, pred) {
                            processed[pred as usize] = run;
                            bits.set(pred as usize);
                            stack.push(pred as usize);
                        }
                    }
                }
            }
        }
        let loops: Vec<NaturalLoop> = loop_bits
            .into_iter()
            .enumerate()
            .filter_map(|(header, bits)| {
                bits.map(|bits| NaturalLoop {
                    header: NodeId(header as u32),
                    body: bits.ones().map(|i| NodeId(i as u32)).collect(),
                })
            })
            .collect();

        // Post-dominators: dominators of the reversed graph, rooted at a
        // virtual exit joining every exit node.
        let exits: Vec<u32> = (0..n as u32)
            .filter(|&i| nodes[i as usize].edges.is_empty())
            .collect();
        let pdom = if exits.is_empty() {
            // Infinite loop with no exit: no node post-dominates another.
            None
        } else {
            let mut rsucc = preds.clone();
            rsucc.push(exits);
            let mut rpred = succ;
            for list in &mut rpred {
                if list.is_empty() {
                    // Exit nodes' predecessor in the reversed graph.
                    list.push(n as u32);
                }
            }
            // The virtual root has none (never queried).
            rpred.push(Vec::new());
            Some(DomTree::build(n as u32, n, &rsucc, &rpred, &keys))
        };
        let ipdom: Vec<Option<NodeId>> = match &pdom {
            Some(pdom) => (0..n as u32)
                .map(|i| pdom.immediate(i).map(NodeId))
                .collect(),
            None => vec![None; n],
        };

        CfGraph {
            nodes,
            entry: Some(entry),
            preds: preds
                .into_iter()
                .map(|list| list.into_iter().map(NodeId).collect())
                .collect(),
            dom,
            pdom,
            ipdom,
            loops,
        }
    }

    /// The entry block, or `None` for a function without ops.
    pub fn entry(&self) -> Option<NodeId> {
        self.entry
    }

    /// All blocks, in ascending op order.
    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    /// Predecessors of `node`, in edge scan order. Can contain the same node
    /// twice when several of its edges target `node` (e.g. two switch cases).
    pub fn preds(&self, node: NodeId) -> &[NodeId] {
        &self.preds[node.0 as usize]
    }

    /// Whether `a` dominates `b`: every path from the entry to `b` passes
    /// through `a`.
    pub fn dominates(&self, a: NodeId, b: NodeId) -> bool {
        self.dom.dominates(a.0, b.0)
    }

    /// The dominators of `node`, nearest first (the node itself, then its
    /// dominator-tree ancestors).
    pub fn dominators(&self, node: NodeId) -> Vec<NodeId> {
        self.dom.chain(node.0).into_iter().map(NodeId).collect()
    }

    /// Size of `node`'s dominator set.
    pub fn dominator_count(&self, node: NodeId) -> usize {
        self.dom.set_size(node.0)
    }

    /// Whether `a` post-dominates `b`: every path from `b` to an exit passes
    /// through `a`. Always `false` when the graph has no exit.
    pub fn post_dominates(&self, a: NodeId, b: NodeId) -> bool {
        match &self.pdom {
            Some(pdom) => pdom.dominates(a.0, b.0),
            None => false,
        }
    }

    /// The post-dominators of `node`, nearest first. Empty when the graph has
    /// no exit.
    pub fn post_dominators(&self, node: NodeId) -> Vec<NodeId> {
        match &self.pdom {
            Some(pdom) => pdom.chain(node.0).into_iter().map(NodeId).collect(),
            None => Vec::new(),
        }
    }

    /// Size of `node`'s post-dominator set (0 when the graph has no exit).
    pub fn post_dominator_count(&self, node: NodeId) -> usize {
        match &self.pdom {
            Some(pdom) => pdom.set_size(node.0),
            None => 0,
        }
    }

    /// The immediate post-dominator of `node`: where every path leaving
    /// `node` that doesn't end (return/throw) converges. `None` when only the
    /// (virtual) exit post-dominates it, when `node` can't reach an exit at
    /// all, or when the graph has no exit.
    pub fn immediate_post_dominator(&self, node: NodeId) -> Option<NodeId> {
        self.ipdom[node.0 as usize]
    }

    /// All natural loops, sorted by header index.
    pub fn loops(&self) -> &[NaturalLoop] {
        &self.loops
    }

    /// The body of the loop headed by `header`, sorted by node index, or
    /// `None` when `header` is not a loop header.
    pub fn loop_body(&self, header: NodeId) -> Option<&[NodeId]> {
        let index = self
            .loops
            .binary_search_by(|l| l.header.cmp(&header))
            .ok()?;
        Some(&self.loops[index].body)
    }
}

impl Index<NodeId> for CfGraph {
    type Output = Node;
    /// The block `index`.
    fn index(&self, index: NodeId) -> &Node {
        &self.nodes[index.0 as usize]
    }
}

/// Dominator tree over a graph or its reverse, backing the dominator and
/// post-dominator queries. Slots are node indices, plus one virtual root slot
/// for the post-dominator case (a virtual exit joining every exit node).
#[derive(Clone, Debug)]
struct DomTree {
    /// Number of real node slots. A root at index `n_real` is virtual.
    n_real: usize,
    /// Root slot: the entry node, or the virtual exit.
    root: u32,
    /// Dominator-tree parent per slot; only meaningful where `reached`.
    idom: Vec<u32>,
    /// Whether the slot is reachable from the root.
    reached: Vec<bool>,
    /// Preorder number of the tree, for O(1) ancestor tests.
    pre: Vec<u32>,
    /// Postorder number of the tree, for O(1) ancestor tests.
    post: Vec<u32>,
    /// Number of real nodes on the chain from a slot up to the root (the size
    /// of its dominator set); only meaningful where `reached`.
    size: Vec<u32>,
    /// Sort key (block start op index) of each real slot, for tie-breaking.
    key: Vec<u32>,
}

impl DomTree {
    /// A vacuous tree, for graphs without ops.
    fn empty() -> DomTree {
        DomTree {
            n_real: 0,
            root: 0,
            idom: Vec::new(),
            reached: Vec::new(),
            pre: Vec::new(),
            post: Vec::new(),
            size: Vec::new(),
            key: Vec::new(),
        }
    }

    /// Build the dominator tree of the graph `succ`/`pred` rooted at `root`
    /// (Cooper, Harvey & Kennedy, "A Simple, Fast Dominance Algorithm").
    fn build(
        root: u32,
        n_real: usize,
        succ: &[Vec<u32>],
        pred: &[Vec<u32>],
        key: &[u32],
    ) -> DomTree {
        let m = succ.len();

        // Reverse postorder of the slots reachable from the root.
        let mut seen = vec![false; m];
        seen[root as usize] = true;
        let mut order: Vec<u32> = Vec::with_capacity(m);
        let mut stack: Vec<(u32, usize)> = vec![(root, 0)];
        while !stack.is_empty() {
            let node = stack[stack.len() - 1].0;
            let succs = &succ[node as usize];
            let at = stack[stack.len() - 1].1;
            if at < succs.len() {
                if let Some(top) = stack.last_mut() {
                    top.1 += 1;
                }
                let next = succs[at];
                if !seen[next as usize] {
                    seen[next as usize] = true;
                    stack.push((next, 0));
                }
            } else {
                stack.pop();
                order.push(node);
            }
        }
        order.reverse();

        // Immediate dominators, by fixpoint over the reverse postorder.
        let mut index = vec![u32::MAX; m];
        for (i, &node) in order.iter().enumerate() {
            index[node as usize] = i as u32;
        }
        let mut idom = vec![u32::MAX; m];
        let mut reached = vec![false; m];
        idom[root as usize] = root;
        reached[root as usize] = true;
        let mut changed = true;
        while changed {
            changed = false;
            for &node in order.iter().skip(1) {
                let mut new = u32::MAX;
                for &p in &pred[node as usize] {
                    if reached[p as usize] {
                        new = if new == u32::MAX {
                            p
                        } else {
                            intersect(p, new, &idom, &index)
                        };
                    }
                }
                if new != u32::MAX && (!reached[node as usize] || idom[node as usize] != new) {
                    idom[node as usize] = new;
                    reached[node as usize] = true;
                    changed = true;
                }
            }
        }

        // Pre/post numbering of the tree: O(1) ancestor tests and set sizes.
        let mut children: Vec<Vec<u32>> = vec![Vec::new(); m];
        for slot in 0..m as u32 {
            if reached[slot as usize] && slot != root {
                children[idom[slot as usize] as usize].push(slot);
            }
        }
        let mut pre = vec![u32::MAX; m];
        let mut post = vec![u32::MAX; m];
        let mut size = vec![0; m];
        let mut counter = 0u32;
        let mut stack: Vec<(u32, bool)> = vec![(root, false)];
        while let Some((node, leaving)) = stack.pop() {
            if leaving {
                post[node as usize] = counter;
            } else {
                pre[node as usize] = counter;
                size[node as usize] = if node == root {
                    if (root as usize) < n_real {
                        1
                    } else {
                        0
                    }
                } else {
                    size[idom[node as usize] as usize] + 1
                };
                stack.push((node, true));
                for &child in &children[node as usize] {
                    stack.push((child, false));
                }
            }
            counter += 1;
        }

        DomTree {
            n_real,
            root,
            idom,
            reached,
            pre,
            post,
            size,
            key: key.to_vec(),
        }
    }

    /// Whether `a` dominates `b`.
    ///
    /// A slot the root can't reach is dominated by every node (the fixpoint
    /// the classic iterative formulation leaves it at); a virtual slot
    /// dominates nothing.
    fn dominates(&self, a: u32, b: u32) -> bool {
        if a as usize >= self.n_real {
            return false;
        }
        if !self.reached[b as usize] {
            return true;
        }
        if !self.reached[a as usize] {
            return false;
        }
        self.pre[a as usize] <= self.pre[b as usize]
            && self.post[b as usize] <= self.post[a as usize]
    }

    /// Size of `node`'s dominator set.
    fn set_size(&self, node: u32) -> usize {
        if self.reached[node as usize] {
            self.size[node as usize] as usize
        } else {
            self.n_real
        }
    }

    /// The immediate dominator of `node`: its parent in the tree, `None` for
    /// the root or when only the virtual root dominates it.
    ///
    /// For a node the root can't reach — which every node dominates — the
    /// nearest other such node by key stands in, falling back to the deepest
    /// reached node.
    fn immediate(&self, node: u32) -> Option<u32> {
        if self.reached[node as usize] {
            let parent = self.idom[node as usize];
            if parent != node && (parent as usize) < self.n_real {
                Some(parent)
            } else {
                None
            }
        } else {
            // Nearest other unreached node by key distance, ties by smaller key.
            let mut best: Option<u32> = None;
            for other in 0..self.n_real as u32 {
                if other == node || self.reached[other as usize] {
                    continue;
                }
                let better = match best {
                    None => true,
                    Some(best) => {
                        let key = self.key[node as usize] as i64;
                        let dist = (self.key[other as usize] as i64 - key).abs();
                        let best_dist = (self.key[best as usize] as i64 - key).abs();
                        dist < best_dist
                            || (dist == best_dist
                                && self.key[other as usize] < self.key[best as usize])
                    }
                };
                if better {
                    best = Some(other);
                }
            }
            if best.is_some() {
                return best;
            }
            // No unreached peer: the deepest reached node, ties by smaller key.
            let mut best: Option<u32> = None;
            for other in 0..self.n_real as u32 {
                if !self.reached[other as usize] {
                    continue;
                }
                let better = match best {
                    None => true,
                    Some(best) => {
                        let (size, best_size) =
                            (self.size[other as usize], self.size[best as usize]);
                        size > best_size
                            || (size == best_size
                                && self.key[other as usize] < self.key[best as usize])
                    }
                };
                if better {
                    best = Some(other);
                }
            }
            best
        }
    }

    /// The dominator set chain of `node`, nearest first.
    ///
    /// A node the root can't reach is dominated by every node, so its chain
    /// is every real slot.
    fn chain(&self, node: u32) -> Vec<u32> {
        if !self.reached[node as usize] {
            return (0..self.n_real as u32).collect();
        }
        let mut chain = Vec::new();
        let mut slot = node;
        loop {
            if (slot as usize) < self.n_real {
                chain.push(slot);
            }
            if slot == self.root {
                break;
            }
            slot = self.idom[slot as usize];
        }
        chain
    }
}

/// Cooper–Harvey–Kennedy intersection: the nearest common dominator of two
/// slots that both have an immediate dominator.
fn intersect(mut a: u32, mut b: u32, idom: &[u32], index: &[u32]) -> u32 {
    while a != b {
        while index[a as usize] > index[b as usize] {
            a = idom[a as usize];
        }
        while index[b as usize] > index[a as usize] {
            b = idom[b as usize];
        }
    }
    a
}

/// Minimal fixed-size bitset over node indices.
#[derive(Clone, Debug)]
struct BitSet {
    words: Vec<u64>,
}

impl BitSet {
    /// A zeroed bitset for `len` indices.
    fn new(len: usize) -> BitSet {
        BitSet {
            words: vec![0; (len + 63) / 64],
        }
    }

    /// Set the bit at `i`.
    fn set(&mut self, i: usize) {
        self.words[i / 64] |= 1 << (i % 64);
    }

    /// Indices whose bit is set, ascending.
    fn ones(&self) -> impl Iterator<Item = usize> + '_ {
        self.words.iter().enumerate().flat_map(|(word, &bits)| {
            (0..64).filter_map(move |bit| {
                if bits >> bit & 1 == 1 {
                    Some(word * 64 + bit)
                } else {
                    None
                }
            })
        })
    }
}

/// Offset operand of a conditional jump op, or `None` if `op` isn't one.
fn conditional_offset(op: &Opcode) -> Option<i32> {
    use Opcode::*;
    match op {
        JTrue { offset, .. }
        | JFalse { offset, .. }
        | JNull { offset, .. }
        | JNotNull { offset, .. }
        | JSLt { offset, .. }
        | JSGte { offset, .. }
        | JSGt { offset, .. }
        | JSLte { offset, .. }
        | JULt { offset, .. }
        | JUGte { offset, .. }
        | JNotLt { offset, .. }
        | JNotGte { offset, .. }
        | JEq { offset, .. }
        | JNotEq { offset, .. } => Some(*offset),
        _ => None,
    }
}

/// Whether `op` ends a basic block.
fn is_terminator(op: &Opcode) -> bool {
    conditional_offset(op).is_some()
        || matches!(
            op,
            Opcode::JAlways { .. }
                | Opcode::Switch { .. }
                | Opcode::Ret { .. }
                | Opcode::Trap { .. }
                | Opcode::EndTrap { .. }
                | Opcode::Throw { .. }
                | Opcode::Rethrow { .. }
        )
}

/// Jump target (block start op index) of the op at index `i` jumping by
/// `offset`: `i + offset + 1`, when it lands inside the ops.
fn jump_target(i: usize, offset: i32, nops: usize) -> Option<usize> {
    let target = i as i64 + offset as i64 + 1;
    if target >= 0 && target < nops as i64 {
        Some(target as usize)
    } else {
        None
    }
}

/// The block containing the op at `op`, in a fresh (unoptimized) block list.
fn block_containing(nodes: &[Node], op: usize) -> NodeId {
    // Blocks are contiguous and sorted by start, and `op` is always inside one.
    let index = nodes
        .binary_search_by(|node| node.start.cmp(&op))
        .unwrap_or_else(|index| index - 1);
    NodeId(index as u32)
}

/// Keep the nodes marked in `keep` (in order), remapping every edge target and
/// `entry` to the compacted indices.
fn compact(nodes: Vec<Node>, keep: &[bool], entry: NodeId) -> (Vec<Node>, NodeId) {
    let mut remap = vec![u32::MAX; keep.len()];
    let mut count = 0u32;
    for (i, &keep) in keep.iter().enumerate() {
        if keep {
            remap[i] = count;
            count += 1;
        }
    }
    let mut out = Vec::with_capacity(count as usize);
    for (i, mut node) in nodes.into_iter().enumerate() {
        if keep[i] {
            for edge in &mut node.edges {
                edge.target = NodeId(remap[edge.target.0 as usize]);
            }
            out.push(node);
        }
    }
    (out, NodeId(remap[entry.0 as usize]))
}
