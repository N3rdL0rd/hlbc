//! Structured control flow recovery: regions, conditionals, short-circuit
//! conditions, loops, switches and try/catch (port of `_lift_block`,
//! `_lift_region`, `_lift_loop`, `_lift_loop_edge` and friends).

use std::collections::HashMap;

use hlbc::opcodes::Opcode;
use hlbc::types::{FunPtr, Type};
use hlbc::Resolve;

use super::clone::{fold_loop_tail, Cloner};
use super::opinfo::{is_conditional, is_control_flow, op_dst};
use super::util::Bits;
use super::{str_of, CacheKey, CacheVal, Lifter, LoopCtx};
use crate::cfg::{CfGraph, Edge, EdgeKind, NodeId};
use crate::ir::{BoolOp, CaseKey, Const, Expr, ExprId, LocalId, Stmt, StmtId};

type Ctx = Option<u32>;

/// Breadth-first shortest distances with reusable scratch storage.
pub(super) struct Bfs {
    dist: Vec<u32>,
    stamp: Vec<u32>,
    generation: u32,
    pub visited: Vec<NodeId>,
    queue: Vec<(NodeId, u32)>,
}

impl Bfs {
    pub fn new(n: usize) -> Bfs {
        Bfs {
            dist: vec![0; n],
            stamp: vec![0; n],
            generation: 0,
            visited: Vec::new(),
            queue: Vec::new(),
        }
    }

    /// Distances from `start`, over `allowed` nodes only and not entering
    /// `stop` nodes. Stops early (returning `true`) when `goal` is reached.
    pub fn run(
        &mut self,
        cfg: &CfGraph,
        start: NodeId,
        allowed: Option<&Bits>,
        stop: &[NodeId],
        goal: Option<NodeId>,
    ) -> bool {
        self.generation += 1;
        self.visited.clear();
        self.queue.clear();
        self.queue.push((start, 0));
        let mut head = 0;
        while head < self.queue.len() {
            let (cur, d) = self.queue[head];
            head += 1;
            let ci = cur.0 as usize;
            if self.stamp[ci] == self.generation {
                continue;
            }
            if allowed.map_or(false, |a| !a.node(cur)) {
                continue;
            }
            if stop.contains(&cur) {
                continue;
            }
            self.stamp[ci] = self.generation;
            self.dist[ci] = d;
            self.visited.push(cur);
            if goal == Some(cur) {
                return true;
            }
            for e in cfg[cur].edges() {
                if self.stamp[e.target.0 as usize] != self.generation {
                    self.queue.push((e.target, d + 1));
                }
            }
        }
        false
    }

    fn dist(&self, n: NodeId) -> Option<u32> {
        (self.stamp[n.0 as usize] == self.generation).then(|| self.dist[n.0 as usize])
    }
}

/// Post-dominators within one loop body: a jump back to the header (a
/// `continue`), an edge leaving the loop and a return/throw all end a path.
pub(super) struct LoopPdom {
    nodes: Vec<NodeId>,
    /// Immediate post-dominator (local index); `u32::MAX` when unreached.
    idom: Vec<u32>,
    root: u32,
}

impl LoopPdom {
    fn build(cfg: &CfGraph, header: NodeId, body: &[NodeId]) -> LoopPdom {
        let nodes: Vec<NodeId> = body.to_vec();
        let m = nodes.len();
        let local = |n: NodeId| nodes.binary_search(&n).ok();
        let root = m as u32;
        let mut exits: Vec<u32> = Vec::new();
        let mut preds: Vec<Vec<u32>> = vec![Vec::new(); m + 1];
        let mut rpreds: Vec<Vec<u32>> = vec![Vec::new(); m + 1];
        for (i, &n) in nodes.iter().enumerate() {
            let edges = cfg[n].edges();
            if edges.is_empty() || edges.iter().any(|e| e.target == header || local(e.target).is_none()) {
                exits.push(i as u32);
            }
            for e in edges {
                match local(e.target) {
                    Some(t) if e.target != header => {
                        preds[t].push(i as u32);
                        rpreds[i].push(t as u32);
                    }
                    _ => rpreds[i].push(root),
                }
            }
            if rpreds[i].is_empty() {
                rpreds[i].push(root);
            }
        }
        // Reversed graph: successors of a node are its forward preds.
        let succ = |n: u32| -> &[u32] {
            if n == root {
                &exits
            } else {
                &preds[n as usize]
            }
        };
        let mut seen = vec![false; m + 1];
        seen[root as usize] = true;
        let mut order: Vec<u32> = Vec::new();
        let mut stack: Vec<(u32, usize)> = vec![(root, 0)];
        while let Some(&(n, at)) = stack.last() {
            let s = succ(n);
            if at < s.len() {
                stack.last_mut().unwrap().1 += 1;
                let next = s[at];
                if !seen[next as usize] {
                    seen[next as usize] = true;
                    stack.push((next, 0));
                }
            } else {
                stack.pop();
                order.push(n);
            }
        }
        order.reverse();
        let mut index = vec![u32::MAX; m + 1];
        for (i, &n) in order.iter().enumerate() {
            index[n as usize] = i as u32;
        }
        let mut idom = vec![u32::MAX; m + 1];
        idom[root as usize] = root;
        let mut changed = true;
        while changed {
            changed = false;
            for &n in order.iter().skip(1) {
                let mut new = u32::MAX;
                for &p in &rpreds[n as usize] {
                    if idom[p as usize] != u32::MAX {
                        new = if new == u32::MAX {
                            p
                        } else {
                            let (mut a, mut b) = (p, new);
                            while a != b {
                                while index[a as usize] > index[b as usize] {
                                    a = idom[a as usize];
                                }
                                while index[b as usize] > index[a as usize] {
                                    b = idom[b as usize];
                                }
                            }
                            a
                        };
                    }
                }
                if new != u32::MAX && idom[n as usize] != new {
                    idom[n as usize] = new;
                    changed = true;
                }
            }
        }
        LoopPdom { nodes, idom, root }
    }

    fn contains(&self, n: NodeId) -> bool {
        self.nodes.binary_search(&n).is_ok()
    }

    /// Whether `a` post-dominates `b` within the loop (an unreached `b` is
    /// dominated by every node).
    fn dominates(&self, a: NodeId, b: NodeId) -> bool {
        let (Ok(a), Ok(b)) = (self.nodes.binary_search(&a), self.nodes.binary_search(&b)) else {
            return false;
        };
        if self.idom[b] == u32::MAX {
            return true;
        }
        if self.idom[a] == u32::MAX {
            return false;
        }
        let mut cur = b as u32;
        loop {
            if cur == a as u32 {
                return true;
            }
            if cur == self.root {
                return false;
            }
            cur = self.idom[cur as usize];
        }
    }

    fn immediate(&self, n: NodeId) -> Option<NodeId> {
        let i = self.nodes.binary_search(&n).ok()?;
        let p = self.idom[i];
        (p != u32::MAX && p != self.root && p as usize != i).then(|| self.nodes[p as usize])
    }
}

/// Whether an operand expression has a float type.
fn expr_is_float(code: &hlbc::Bytecode, ir: &crate::ir::Ir, e: ExprId) -> bool {
    let ty = match &ir[e] {
        Expr::Local { local } => Some(ir[*local].ty),
        Expr::Field { ty, .. } => Some(*ty),
        Expr::Cast { target_ty, .. } => Some(*target_ty),
        Expr::Const {
            value: Const::Float(_),
        } => return true,
        Expr::Arithmetic { left, .. } => return expr_is_float(code, ir, *left),
        _ => None,
    };
    ty.map_or(false, |t| matches!(code.types[t.0], Type::F32 | Type::F64))
}

/// A string-switch lowering found in the CFG.
struct StringSwitch {
    value_reg: u32,
    /// (case literal, body node) in chain order.
    cases: Vec<(hlbc::types::RefString, NodeId)>,
    /// Where the chain continues when no case matched.
    default: NodeId,
    /// Chain nodes after the head.
    nodes: Vec<NodeId>,
    /// Every chain opcode (the head's `JNull` included), by op index.
    ops: Vec<u32>,
}

impl<'a> Lifter<'a> {
    // ---- small graph helpers --------------------------------------------

    fn edges(&self, n: NodeId) -> Vec<Edge> {
        self.cfg[n].edges().to_vec()
    }

    fn edge_to(&self, n: NodeId, kind: EdgeKind) -> Option<NodeId> {
        self.cfg[n].edges().iter().rev().find(|e| e.kind == kind).map(|e| e.target)
    }

    fn in_loop(&self, ctx: Ctx, n: NodeId) -> bool {
        ctx.map_or(false, |c| self.loops[c as usize].nodes.node(n))
    }

    fn empty_block(&mut self) -> StmtId {
        self.ir.empty_block()
    }

    fn single_block(&mut self, s: Stmt) -> StmtId {
        let id = self.ir.push_stmt(s);
        self.new_block(vec![id])
    }

    fn last_op(&self, n: NodeId) -> &'a Opcode {
        &self.ops[self.cfg[n].terminator()]
    }

    /// Shortest-distance convergence of two branches: the common node with
    /// the smallest combined distance.
    fn find_convergence_node(
        &mut self,
        left: Option<NodeId>,
        right: Option<NodeId>,
        ctx: Ctx,
        use_stop: bool,
    ) -> Option<NodeId> {
        let (left, right) = (left?, right?);
        let stop: Vec<NodeId> = match (ctx, use_stop) {
            (Some(c), true) => vec![self.loops[c as usize].header],
            _ => Vec::new(),
        };
        let allowed = ctx.map(|c| &self.loops[c as usize].nodes);
        let [b0, b1] = &mut self.bfs;
        b0.run(&self.cfg, left, allowed, &stop, None);
        b1.run(&self.cfg, right, allowed, &stop, None);
        let mut best: Option<(u32, NodeId)> = None;
        for &n in &b0.visited {
            if let Some(d1) = b1.dist(n) {
                let key = (b0.dist(n).unwrap() + d1, n);
                if best.map_or(true, |b| key < b) {
                    best = Some(key);
                }
            }
        }
        best.map(|b| b.1)
    }

    /// Whether `goal` is reachable from any of `starts` without passing
    /// `barrier` (nor, inside a loop, the loop header).
    fn reaches_bypassing(
        &mut self,
        starts: &[Option<NodeId>],
        goal: NodeId,
        barrier: NodeId,
        ctx: Ctx,
        use_header: bool,
    ) -> bool {
        let header = ctx.map(|c| self.loops[c as usize].header);
        if use_header && header == Some(goal) {
            return false;
        }
        let mut barriers = vec![barrier];
        if use_header {
            if let Some(h) = header {
                barriers.push(h);
            }
        }
        let allowed = ctx.map(|c| &self.loops[c as usize].nodes);
        for &s in starts.iter().flatten() {
            if self.bfs[0].run(&self.cfg, s, allowed, &barriers, Some(goal)) {
                return true;
            }
        }
        false
    }

    fn is_terminal_branch_node(&self, node: Option<NodeId>, ctx: Ctx) -> bool {
        let Some(node) = node else { return true };
        if let Some(c) = ctx {
            if node == self.loops[c as usize].header {
                return false;
            }
        }
        let edges = self.cfg[node].edges();
        if edges.is_empty() {
            return true;
        }
        if ctx.is_some() {
            return edges.iter().all(|e| !self.in_loop(ctx, e.target));
        }
        false
    }

    /// Whether every path from `start` ends in a return or throw without
    /// re-entering the loop, within a small region of its own.
    fn only_returns(&mut self, start: NodeId, ctx: u32) -> bool {
        if self.entries.is_none() {
            let mut entries: Vec<Vec<NodeId>> = vec![Vec::new(); self.cfg.nodes().len()];
            for (i, node) in self.cfg.nodes().iter().enumerate() {
                for e in node.edges() {
                    let l = &mut entries[e.target.0 as usize];
                    if !l.contains(&NodeId(i as u32)) {
                        l.push(NodeId(i as u32));
                    }
                }
            }
            self.entries = Some(entries);
        }
        if self.inlined.node(start) {
            return true;
        }
        let nn = self.cfg.nodes().len();
        let mut region = Bits::new(nn);
        let mut members: Vec<NodeId> = Vec::new();
        let mut pending = vec![start];
        while let Some(node) = pending.pop() {
            if region.node(node) {
                continue;
            }
            region.set_node(node);
            members.push(node);
            if self.loops[ctx as usize].nodes.node(node) || members.len() > 12 {
                return false;
            }
            let edges = self.cfg[node].edges();
            if edges.is_empty() {
                if !matches!(
                    self.last_op(node),
                    Opcode::Ret { .. } | Opcode::Throw { .. } | Opcode::Rethrow { .. }
                ) {
                    return false;
                }
                continue;
            }
            pending.extend(edges.iter().map(|e| e.target));
        }
        let entries = self.entries.as_ref().unwrap();
        if entries[start.0 as usize].len() > 1 {
            return false;
        }
        if members
            .iter()
            .filter(|&&n| n != start)
            .all(|&n| entries[n.0 as usize].iter().all(|&p| region.node(p)))
        {
            for &n in &members {
                self.inlined.set_node(n);
            }
            return true;
        }
        false
    }

    /// A return-only exit of a loop is code of the loop, not what follows it.
    fn exits_only_return(&mut self, ctx: u32, node: NodeId) -> bool {
        let (header, exit) = {
            let l = &self.loops[ctx as usize];
            (l.header, l.exit)
        };
        Some(node) != exit && !self.cfg.post_dominates(header, node) && self.only_returns(node, ctx)
    }

    fn jumps_to_header_implicitly(&self, ctx: u32) -> bool {
        self.trap_depth == 0 && self.bounded[ctx as usize] == 0
    }

    // ---- conditions ------------------------------------------------------

    fn build_bool_expr(&mut self, op: &Opcode) -> ExprId {
        use Opcode::*;
        let (bop, a, b): (BoolOp, u32, Option<u32>) = match op {
            JTrue { cond, .. } => (BoolOp::IsTrue, cond.0, None),
            JFalse { cond, .. } => (BoolOp::IsFalse, cond.0, None),
            JNull { reg, .. } => (BoolOp::IsNull, reg.0, None),
            JNotNull { reg, .. } => (BoolOp::IsNotNull, reg.0, None),
            JSLt { a, b, .. } => (BoolOp::Lt, a.0, Some(b.0)),
            JSGte { a, b, .. } => (BoolOp::Gte, a.0, Some(b.0)),
            JSGt { a, b, .. } => (BoolOp::Gt, a.0, Some(b.0)),
            JSLte { a, b, .. } => (BoolOp::Lte, a.0, Some(b.0)),
            JULt { a, b, .. } => (BoolOp::ULt, a.0, Some(b.0)),
            JUGte { a, b, .. } => (BoolOp::UGte, a.0, Some(b.0)),
            JNotLt { a, b, .. } => (BoolOp::NotLt, a.0, Some(b.0)),
            JNotGte { a, b, .. } => (BoolOp::NotGte, a.0, Some(b.0)),
            JEq { a, b, .. } => (BoolOp::Eq, a.0, Some(b.0)),
            JNotEq { a, b, .. } => (BoolOp::Neq, a.0, Some(b.0)),
            _ => unreachable!("not a conditional jump"),
        };
        let left = self.cur_local_expr(a);
        let right = b.map(|b| self.cur_local_expr(b));
        self.e(Expr::Bool {
            op: bop,
            left: Some(left),
            right,
        })
    }

    fn cur_local_expr(&mut self, reg: u32) -> ExprId {
        let l = self.cur[reg as usize];
        self.local_expr(l)
    }

    fn invert(&mut self, cond: ExprId) -> bool {
        let code = self.code;
        self.ir.invert_cond(cond, &|ir, e| expr_is_float(code, ir, e))
    }

    fn subst_temps(
        &mut self,
        id: ExprId,
        values: &HashMap<LocalId, (Vec<u32>, ExprId)>,
        order: &mut Vec<u32>,
    ) -> (ExprId, bool) {
        match self.ir[id].clone() {
            Expr::Const { .. } => (id, true),
            Expr::Local { local } => match values.get(&local) {
                None => (id, true),
                Some((seq, value)) => {
                    order.extend_from_slice(seq);
                    let c = Cloner { ir: &mut self.ir }.expr(*value);
                    (c, true)
                }
            },
            Expr::Arithmetic { op, left, right, step } => {
                let (l, lok) = self.subst_temps(left, values, order);
                let (r, rok) = self.subst_temps(right, values, order);
                self.ir.exprs[id.0 as usize] = Expr::Arithmetic {
                    op,
                    left: l,
                    right: r,
                    step,
                };
                (id, lok && rok)
            }
            Expr::Bool { op, left, right } => {
                let (mut lok, mut rok) = (true, true);
                let l = left.map(|e| {
                    let (n, ok) = self.subst_temps(e, values, order);
                    lok = ok;
                    n
                });
                let r = right.map(|e| {
                    let (n, ok) = self.subst_temps(e, values, order);
                    rok = ok;
                    n
                });
                self.ir.exprs[id.0 as usize] = Expr::Bool { op, left: l, right: r };
                (id, lok && rok)
            }
            Expr::Field {
                target,
                field,
                name,
                ty,
                dynamic,
            } => {
                let (t, ok) = self.subst_temps(target, values, order);
                self.ir.exprs[id.0 as usize] = Expr::Field {
                    target: t,
                    field,
                    name,
                    ty,
                    dynamic,
                };
                (id, ok)
            }
            Expr::Cast {
                target_ty,
                expr,
                untyped,
                unsafe_,
            } => {
                let (e, ok) = self.subst_temps(expr, values, order);
                self.ir.exprs[id.0 as usize] = Expr::Cast {
                    target_ty,
                    expr: e,
                    untyped,
                    unsafe_,
                };
                (id, ok)
            }
            Expr::Not { expr } => {
                let (e, ok) = self.subst_temps(expr, values, order);
                self.ir.exprs[id.0 as usize] = Expr::Not { expr: e };
                (id, ok)
            }
            Expr::Neg { expr } => {
                let (e, ok) = self.subst_temps(expr, values, order);
                self.ir.exprs[id.0 as usize] = Expr::Neg { expr: e };
                (id, ok)
            }
            Expr::EnumIndex { value } => {
                let (e, ok) = self.subst_temps(value, values, order);
                self.ir.exprs[id.0 as usize] = Expr::EnumIndex { value: e };
                (id, ok)
            }
            Expr::Call {
                kind,
                target,
                args,
                dynamic_callee,
                receiver_checked,
                omitted_trailing,
            } => {
                let mut ok = true;
                let t = target.map(|e| {
                    let (n, o) = self.subst_temps(e, values, order);
                    ok &= o;
                    n
                });
                let mut new_args = Vec::with_capacity(args.len());
                for a in args {
                    let (n, o) = self.subst_temps(a, values, order);
                    ok &= o;
                    new_args.push(n);
                }
                self.ir.exprs[id.0 as usize] = Expr::Call {
                    kind,
                    target: t,
                    args: new_args,
                    dynamic_callee,
                    receiver_checked,
                    omitted_trailing,
                };
                (id, ok)
            }
            Expr::EnumConstruct {
                construct,
                enum_ty,
                args,
            } => {
                let mut ok = true;
                let mut new_args = Vec::with_capacity(args.len());
                for a in args {
                    let (n, o) = self.subst_temps(a, values, order);
                    ok &= o;
                    new_args.push(n);
                }
                self.ir.exprs[id.0 as usize] = Expr::EnumConstruct {
                    construct,
                    enum_ty,
                    args: new_args,
                };
                (id, ok)
            }
            _ => (id, false),
        }
    }

    fn has_call(&self, id: ExprId) -> bool {
        if matches!(self.ir[id], Expr::Call { .. }) {
            return true;
        }
        self.ir.child_expr_exprs(id).into_iter().any(|c| self.has_call(c))
    }

    /// If `test` can join a short-circuit condition (entered only from the
    /// tests in `absorbed`, computing its operands into temporaries nothing
    /// reads afterwards), its condition for taking the jump, its jump target
    /// and its fall-through.
    fn short_circuit_test(
        &mut self,
        test: NodeId,
        ctx: Ctx,
        absorbed: &[NodeId],
    ) -> Option<(ExprId, NodeId, NodeId)> {
        if absorbed.contains(&test) {
            return None;
        }
        let last_op = self.last_op(test);
        if !is_conditional(last_op) || self.cfg[test].edges().len() != 2 {
            return None;
        }
        if self.cfg.loop_body(test).is_some() || !self.cfg.preds(test).iter().all(|p| absorbed.contains(p)) {
            return None;
        }
        if let Some(c) = ctx {
            if !self.loops[c as usize].nodes.node(test) || test == self.loops[c as usize].header {
                return None;
            }
        }
        let jump_target = self.edge_to(test, EdgeKind::True);
        let fall_through = self.edge_to(test, EdgeKind::False);
        let (jump_target, fall_through) = (jump_target?, fall_through?);
        if jump_target == fall_through {
            return None;
        }
        if test == jump_target
            || test == fall_through
            || absorbed.contains(&jump_target)
            || absorbed.contains(&fall_through)
        {
            return None;
        }
        if matches!(last_op, Opcode::JNull { .. }) && self.match_string_switch(test).is_some() {
            return None;
        }
        let range = self.cfg[test].ops();
        let body = range.start..range.end - 1;
        let written: Vec<u32> = self.ops[body.clone()].iter().filter_map(op_dst).collect();
        for target in [jump_target, fall_through] {
            for &reg in &written {
                if self.register_live_at(Some(target), reg) {
                    return None;
                }
            }
        }

        let saved_locals = self.cur.clone();
        let saved_new = self.new_defined.clone();
        let (stmt_mark, expr_mark) = (self.ir.stmts.len(), self.ir.exprs.len());
        let result = self.short_circuit_condition(body, last_op);
        self.cur = saved_locals;
        self.new_defined = saved_new;
        match result {
            Some(cond) => Some((cond, jump_target, fall_through)),
            None => {
                // Nothing references the scratch nodes.
                self.ir.stmts.truncate(stmt_mark);
                self.ir.exprs.truncate(expr_mark);
                None
            }
        }
    }

    fn short_circuit_condition(&mut self, body: std::ops::Range<usize>, last_op: &Opcode) -> Option<ExprId> {
        let mut scratch: Vec<StmtId> = Vec::new();
        self.lift_ops(body, &mut scratch);
        let mut values: HashMap<LocalId, (Vec<u32>, ExprId)> = HashMap::new();
        let mut assigned: Vec<(StmtId, ExprId)> = Vec::new();
        for (index, &stmt) in scratch.iter().enumerate() {
            let Stmt::Assign { target, value } = self.ir[stmt].clone() else {
                return None;
            };
            let Expr::Local { local } = self.ir[target] else {
                return None;
            };
            let mut sequence = Vec::new();
            let (new_value, ok) = self.subst_temps(value, &values, &mut sequence);
            if !ok {
                return None;
            }
            sequence.push(index as u32);
            values.insert(local, (sequence, new_value));
            assigned.push((stmt, value));
        }
        let cond = self.build_bool_expr(last_op);
        let mut sequence = Vec::new();
        let (cond, ok) = self.subst_temps(cond, &values, &mut sequence);
        if !ok {
            return None;
        }
        let any_call = assigned.iter().any(|&(_, v)| self.has_call(v));
        if any_call {
            let significant: Vec<u32> = assigned
                .iter()
                .enumerate()
                .filter(|(_, (_, v))| !matches!(self.ir[*v], Expr::Const { .. }))
                .map(|(i, _)| i as u32)
                .collect();
            let seen: Vec<u32> = sequence.iter().copied().filter(|i| significant.contains(i)).collect();
            if seen != significant {
                return None;
            }
        }
        Some(cond)
    }

    /// Tests starting at `start` that together exit only to `shared` and one
    /// other node: their condition for reaching `shared`, that other node and
    /// the tests.
    fn short_circuit_group(
        &mut self,
        start: Option<NodeId>,
        shared: Option<NodeId>,
        ctx: Ctx,
        absorbed: &[NodeId],
        targets: &[NodeId],
        nested: bool,
    ) -> Option<(ExprId, NodeId, Vec<NodeId>)> {
        let (start, shared) = (start?, shared?);
        if start == shared || targets.contains(&start) {
            return None;
        }
        let (mut condition, mut then_node, mut else_node) = self.short_circuit_test(start, ctx, absorbed)?;
        let mut group: Vec<NodeId> = absorbed.to_vec();
        group.push(start);
        if nested {
            let mut t2 = targets.to_vec();
            t2.push(shared);
            let r = self.grow_short_circuit(condition, then_node, else_node, ctx, &mut group, &t2);
            condition = r.0;
            then_node = r.1;
            else_node = r.2;
        }
        let tests: Vec<NodeId> = group.iter().copied().filter(|n| !absorbed.contains(n)).collect();
        if then_node == shared && else_node != shared {
            return Some((condition, else_node, tests));
        }
        if else_node == shared && then_node != shared {
            if !self.invert(condition) {
                return None;
            }
            return Some((condition, then_node, tests));
        }
        None
    }

    /// Grow `if (condition) then_node else else_node` over the tests that
    /// follow it into `a && b` / `a || b` chains.
    fn grow_short_circuit(
        &mut self,
        mut condition: ExprId,
        mut then_node: NodeId,
        mut else_node: NodeId,
        ctx: Ctx,
        absorbed: &mut Vec<NodeId>,
        targets: &[NodeId],
    ) -> (ExprId, NodeId, NodeId) {
        'outer: loop {
            for nested in [false, true] {
                if let Some((to_else, other, tests)) =
                    self.short_circuit_group(Some(then_node), Some(else_node), ctx, absorbed, targets, nested)
                {
                    if !self.invert(to_else) {
                        return (condition, then_node, else_node);
                    }
                    absorbed.extend(tests);
                    condition = self.e(Expr::Bool {
                        op: BoolOp::And,
                        left: Some(condition),
                        right: Some(to_else),
                    });
                    then_node = other;
                    continue 'outer;
                }
                if let Some((to_then, other, tests)) =
                    self.short_circuit_group(Some(else_node), Some(then_node), ctx, absorbed, targets, nested)
                {
                    absorbed.extend(tests);
                    condition = self.e(Expr::Bool {
                        op: BoolOp::Or,
                        left: Some(condition),
                        right: Some(to_then),
                    });
                    else_node = other;
                    continue 'outer;
                }
            }
            return (condition, then_node, else_node);
        }
    }

    // ---- string switches -------------------------------------------------

    /// The `String` field read by `op` (a `Field` on `obj_reg`).
    fn string_field(&self, obj_reg: u32, op: &Opcode) -> Option<&'a str> {
        let Opcode::Field { obj, field, .. } = op else {
            return None;
        };
        if obj.0 != obj_reg {
            return None;
        }
        let o = self.code.types[self.func.regs[obj_reg as usize].0].get_type_obj()?;
        if str_of(self.code, o.name) != "String" {
            return None;
        }
        Some(str_of(self.code, o.fields.get(field.0)?.name))
    }

    #[allow(clippy::type_complexity)]
    fn match_string_case(
        &self,
        node: NodeId,
        value_reg: u32,
        is_head: bool,
    ) -> Option<(hlbc::types::RefString, NodeId, NodeId, [NodeId; 2], Vec<u32>)> {
        let range = self.cfg[node].ops();
        let last = range.end - 1;
        match &self.ops[last] {
            Opcode::JNull { reg, .. } if reg.0 == value_reg => {}
            _ => return None,
        }
        if !is_head && range.len() != 1 {
            return None;
        }
        let miss = self.edge_to(node, EdgeKind::True)?;
        let length_node = self.edge_to(node, EdgeKind::False)?;
        let compare_node = self.edge_to(length_node, EdgeKind::False)?;
        if self.edge_to(length_node, EdgeKind::True) != Some(miss) {
            return None;
        }
        let body = self.edge_to(compare_node, EdgeKind::True)?;
        if self.edge_to(compare_node, EdgeKind::False) != Some(miss) {
            return None;
        }
        if self.cfg.preds(length_node) != [node] || self.cfg.preds(compare_node) != [length_node] {
            return None;
        }
        // len = s.length; n = <int>; JNotEq len, n
        let lr = self.cfg[length_node].ops();
        if lr.len() != 3 {
            return None;
        }
        let (f0, f1, f2) = (&self.ops[lr.start], &self.ops[lr.start + 1], &self.ops[lr.start + 2]);
        if self.string_field(value_reg, f0) != Some("length") {
            return None;
        }
        let Opcode::Field { dst: length_reg, .. } = f0 else {
            return None;
        };
        let Opcode::Int { dst: int_reg, .. } = f1 else {
            return None;
        };
        let Opcode::JNotEq { a, b, .. } = f2 else {
            return None;
        };
        if !((a == length_reg && b == int_reg) || (a == int_reg && b == length_reg)) {
            return None;
        }
        // b = s.bytes; lit = "<literal>"; r = string_compare(b, lit, len); z = 0; JEq r, z
        let cr = self.cfg[compare_node].ops();
        if cr.len() != 5 {
            return None;
        }
        let c: Vec<&Opcode> = self.ops[cr.clone()].iter().collect();
        if self.string_field(value_reg, c[0]) != Some("bytes") {
            return None;
        }
        let Opcode::Field { dst: bytes_reg, .. } = c[0] else {
            return None;
        };
        let Opcode::String { dst: lit_reg, ptr: literal } = c[1] else {
            return None;
        };
        let Opcode::Call3 {
            dst: call_dst,
            fun,
            arg0,
            arg1,
            arg2,
        } = c[2]
        else {
            return None;
        };
        let FunPtr::Native(native) = self.code.get(*fun) else {
            return None;
        };
        if str_of(self.code, native.name) != "string_compare" {
            return None;
        }
        if (arg0, arg1, arg2) != (bytes_reg, lit_reg, length_reg) {
            return None;
        }
        let Opcode::Int { dst: zero_reg, ptr: zero } = c[3] else {
            return None;
        };
        if self.code.ints[zero.0] != 0 {
            return None;
        }
        let Opcode::JEq { a, b, .. } = c[4] else {
            return None;
        };
        if !((a == call_dst && b == zero_reg) || (a == zero_reg && b == call_dst)) {
            return None;
        }
        // The scrutinee must survive the chain.
        if self.ops[lr.start..lr.end]
            .iter()
            .chain(&self.ops[cr.clone()])
            .any(|op| op_dst(op) == Some(value_reg))
        {
            return None;
        }
        let mut chain_ops = vec![last as u32];
        chain_ops.extend(lr.start as u32..lr.end as u32);
        chain_ops.extend(cr.start as u32..cr.end as u32);
        Some((*literal, body, miss, [length_node, compare_node], chain_ops))
    }

    /// Recognise HashLink's lowering of `switch (s) { case "lit": ... }`: a
    /// chain of three-node cases whose failure edges all lead to the next
    /// case, lifted as one switch instead of copying the rest of the chain
    /// into every failure edge.
    fn match_string_switch(&mut self, head: NodeId) -> Option<StringSwitch> {
        let Opcode::JNull { reg, .. } = self.last_op(head) else {
            return None;
        };
        let value_reg = reg.0;
        let mut cases = Vec::new();
        let mut nodes: Vec<NodeId> = Vec::new();
        let mut chain_ops: Vec<u32> = Vec::new();
        let mut node = head;
        let mut previous: Vec<NodeId> = Vec::new();
        loop {
            if node != head && !self.cfg.preds(node).iter().all(|p| previous.contains(p)) {
                break;
            }
            let Some((literal, body, miss, case_nodes, case_ops)) = self.match_string_case(node, value_reg, node == head)
            else {
                break;
            };
            if node != head {
                nodes.push(node);
            }
            nodes.extend(case_nodes);
            chain_ops.extend(case_ops);
            cases.push((literal, body));
            previous = vec![node, case_nodes[0], case_nodes[1]];
            node = miss;
        }
        if cases.is_empty() {
            return None;
        }
        // Dropping the scratch writes is only sound if nothing reads them.
        let mut scratch: Vec<u32> = Vec::new();
        for &o in &chain_ops {
            if let Some(d) = op_dst(&self.ops[o as usize]) {
                if d != value_reg && !scratch.contains(&d) {
                    scratch.push(d);
                }
            }
        }
        let mut bodies: Vec<NodeId> = cases.iter().map(|c| c.1).collect();
        bodies.sort_unstable();
        bodies.dedup();
        for body in bodies {
            for &reg in &scratch {
                if self.register_live_at(Some(body), reg) {
                    return None;
                }
            }
        }
        Some(StringSwitch {
            value_reg,
            cases,
            default: node,
            nodes,
            ops: chain_ops,
        })
    }

    fn lift_string_switch(
        &mut self,
        stmts: &mut Vec<StmtId>,
        head: NodeId,
        sw: StringSwitch,
        visited: &mut Bits,
        stop_at: Option<NodeId>,
        ctx: Ctx,
    ) {
        for &n in &sw.nodes {
            visited.set_node(n);
        }
        let mut targets: Vec<Option<NodeId>> = sw.cases.iter().map(|c| Some(c.1)).collect();
        targets.push(Some(sw.default));
        let mut convergence = self.cfg.immediate_post_dominator(head);
        if convergence.is_none() {
            // Some cases return or throw: merge where the ones that fall
            // through all meet, never at a case body itself.
            let live: Vec<NodeId> = targets
                .iter()
                .flatten()
                .copied()
                .filter(|&t| !self.is_terminal_branch_node(Some(t), ctx))
                .collect();
            let bodies: Vec<NodeId> = sw.cases.iter().map(|c| c.1).collect();
            let mut best: Option<(usize, NodeId)> = None;
            if let Some(&first) = live.first() {
                for cand in self.cfg.post_dominators(first) {
                    if bodies.contains(&cand) || !live.iter().all(|&t| self.cfg.post_dominates(cand, t)) {
                        continue;
                    }
                    let count = self.cfg.post_dominator_count(cand);
                    if best.map_or(true, |(bc, bn)| count > bc || (count == bc && cand < bn)) {
                        best = Some((count, cand));
                    }
                }
            }
            convergence = best.map(|b| b.1).or(stop_at);
        }
        if let (Some(stop), Some(conv)) = (stop_at, convergence) {
            let header = ctx.map(|c| self.loops[c as usize].header);
            if conv != stop && self.reaches_bypassing(&targets, stop, conv, ctx, header.is_some()) {
                convergence = stop_at;
            }
        }
        if let (Some(c), Some(conv)) = (ctx, convergence) {
            let (header, in_nodes) = {
                let l = &self.loops[c as usize];
                (l.header, l.nodes.node(conv))
            };
            if !in_nodes
                && conv != header
                && targets.iter().flatten().any(|&t| self.in_loop(ctx, t))
            {
                convergence = Some(header);
            }
        }

        let entry_locals = self.cur.clone();
        let entry_new = self.new_defined.clone();
        let mut new_regs = entry_new.clone();
        let mut arms: Vec<(StmtId, Vec<LocalId>)> = Vec::new();
        let mut lift_arm = |s: &mut Self, target: NodeId, visited: &mut Bits| -> StmtId {
            s.cur = entry_locals.clone();
            s.new_defined = entry_new.clone();
            let arm = match s.lift_loop_edge(Some(target), visited, ctx) {
                Some(a) => a,
                None => s.lift_block(Some(target), &mut visited.clone(), convergence, ctx, false),
            };
            arms.push((arm, s.cur.clone()));
            new_regs.union_with(&s.new_defined);
            arm
        };
        let mut cases: Vec<(CaseKey, StmtId)> = Vec::new();
        let mut aliases: Vec<Vec<CaseKey>> = Vec::new();
        let mut keys: Vec<(NodeId, usize)> = Vec::new();
        for (literal, target) in &sw.cases {
            let value = Const::Str(*literal);
            if let Some(&(_, ci)) = keys.iter().find(|(n, _)| n == target) {
                aliases[ci].push(value);
                continue;
            }
            keys.push((*target, cases.len()));
            let arm = lift_arm(self, *target, visited);
            cases.push((value, arm));
            aliases.push(Vec::new());
        }
        let default = lift_arm(self, sw.default, visited);
        self.new_defined = new_regs;
        self.join_branch_locals(&entry_locals, &arms, convergence);

        let value = {
            let l = entry_locals[sw.value_reg as usize];
            self.local_expr(l)
        };
        let s = self.ir.push_stmt(Stmt::Switch {
            value,
            cases,
            default,
            case_aliases: aliases,
            enum_patterns: Vec::new(),
        });
        if let Some(&first) = sw.ops.first() {
            self.ir.set_stmt_src_op(s, first);
        }
        stmts.push(s);
        let next = self.lift_block(convergence, visited, stop_at, ctx, false);
        stmts.extend_from_slice(&self.ir.block(next).to_vec());
    }

    // ---- joins -----------------------------------------------------------

    fn branch_falls_through(&self, block: StmtId) -> bool {
        let Some(&last) = self.ir.block(block).last() else {
            return true;
        };
        match &self.ir[last] {
            Stmt::Return { .. } | Stmt::Throw { .. } | Stmt::Break | Stmt::Continue { .. } => false,
            Stmt::Block(_) => self.branch_falls_through(last),
            Stmt::Conditional {
                then_blk, else_blk, ..
            } => self.branch_falls_through(*then_blk) || self.branch_falls_through(*else_blk),
            _ => true,
        }
    }

    /// Materialize register merges on live branch edges.
    fn join_branch_locals(
        &mut self,
        entry: &[LocalId],
        branches: &[(StmtId, Vec<LocalId>)],
        convergence: Option<NodeId>,
    ) {
        let live: Vec<&(StmtId, Vec<LocalId>)> = branches
            .iter()
            .filter(|(b, _)| self.branch_falls_through(*b))
            .collect();
        self.cur = entry.to_vec();
        if live.is_empty() {
            return;
        }
        let nparams = self
            .code
            .types[self.func.t.0]
            .get_type_fun()
            .map_or(0, |f| f.args.len());
        for reg in 0..entry.len() {
            let first = live[0].1[reg];
            if live[1..].iter().all(|(_, l)| self.same_local(l[reg], first)) {
                self.cur[reg] = first;
                continue;
            }
            let incoming: Vec<LocalId> = live.iter().map(|(_, l)| l[reg]).collect();
            if !self.register_live_at(convergence, reg as u32) {
                continue;
            }
            let e = entry[reg];
            let is_param = {
                let l = &self.ir.locals[e.0 as usize];
                reg < nparams && l.reg as usize == reg && l.defining_op.is_none()
            };
            if is_param && incoming.iter().any(|&l| self.same_local(l, e)) {
                // A branch giving the parameter a new value writes the
                // parameter itself; the others need no copy.
                for ((branch, _), &local) in live.iter().zip(&incoming) {
                    if !self.same_local(local, e) {
                        let t = self.local_expr(e);
                        let v = self.local_expr(local);
                        let s = self.ir.push_stmt(Stmt::Assign { target: t, value: v });
                        self.ir.block_mut(*branch).push(s);
                    }
                }
                self.cur[reg] = e;
                continue;
            }
            // A fresh name avoids overwriting a still-live source local in
            // another register.
            let name = self.fresh_name(&format!("var{reg}"), reg as u32);
            let merged = self.split_local(reg as u32, &name, None, false, false);
            for ((branch, _), &local) in live.iter().zip(&incoming) {
                let t = self.local_expr(merged);
                let v = self.local_expr(local);
                let s = self.ir.push_stmt(Stmt::Assign { target: t, value: v });
                self.ir.block_mut(*branch).push(s);
            }
        }
    }

    // ---- loops -----------------------------------------------------------

    fn lift_loop(&mut self, header: NodeId, visited: &mut Bits, stop_at: Option<NodeId>, parent: Ctx) -> StmtId {
        visited.set_node(header);
        let mut stmts: Vec<StmtId> = Vec::new();
        let nn = self.cfg.nodes().len();
        let mut loop_nodes = Bits::new(nn);
        for &n in self.cfg.loop_body(header).expect("loop header") {
            loop_nodes.set_node(n);
        }
        let header_edges = self.edges(header);
        let header_last = self.last_op(header);
        let outside: Vec<NodeId> = header_edges
            .iter()
            .map(|e| e.target)
            .filter(|&t| !loop_nodes.node(t))
            .collect();
        let non_exit: Vec<NodeId> = header_edges
            .iter()
            .map(|e| e.target)
            .filter(|t| !outside.contains(t))
            .collect();
        let gate = is_conditional(header_last) && outside.len() == 1 && non_exit.len() == 1;
        let mut exit_node: Option<NodeId> = None;
        if gate {
            exit_node = Some(outside[0]);
        }
        if exit_node.is_none() {
            let mut exits: Vec<NodeId> = Vec::new();
            for (i, _) in self.cfg.nodes().iter().enumerate() {
                let n = NodeId(i as u32);
                if !loop_nodes.node(n) {
                    continue;
                }
                for e in self.cfg[n].edges() {
                    if !loop_nodes.node(e.target) && !exits.contains(&e.target) {
                        exits.push(e.target);
                    }
                }
            }
            exits.sort_unstable();
            if exits.len() == 1 {
                exit_node = Some(exits[0]);
            }
        }
        let ctx = self.loops.len() as u32;
        self.loops.push(LoopCtx {
            header,
            nodes: loop_nodes,
            exit: exit_node,
        });
        self.bounded.push(0);
        let c = Some(ctx);

        if gate {
            let range = self.cfg[header].ops();
            let mut cond_stmts = Vec::new();
            self.lift_ops(range.start..range.end - 1, &mut cond_stmts);
            let (left, right, cond) = match header_last {
                Opcode::JTrue { cond, .. } | Opcode::JFalse { cond, .. } => (None, None, Some(cond.0)),
                Opcode::JNull { reg, .. } | Opcode::JNotNull { reg, .. } => (None, None, Some(reg.0)),
                Opcode::JSLt { a, b, .. }
                | Opcode::JSGte { a, b, .. }
                | Opcode::JSGt { a, b, .. }
                | Opcode::JSLte { a, b, .. }
                | Opcode::JULt { a, b, .. }
                | Opcode::JUGte { a, b, .. }
                | Opcode::JNotLt { a, b, .. }
                | Opcode::JNotGte { a, b, .. }
                | Opcode::JEq { a, b, .. }
                | Opcode::JNotEq { a, b, .. } => (Some(a.0), Some(b.0), None),
                _ => unreachable!("gate header ends in a conditional"),
            };
            let left = left.map(|r| self.cur_local_expr(r));
            let right = right.map(|r| self.cur_local_expr(r));
            let cond = cond.map(|r| self.cur_local_expr(r));
            let exit_on_true = header_edges
                .iter()
                .any(|e| Some(e.target) == exit_node && e.kind == EdgeKind::True);
            let jump = self.e(Expr::PrimitiveJump {
                op_index: (range.end - 1) as u32,
                left,
                right,
                cond,
                exit_on_true,
            });
            let js = self.ir.push_stmt(Stmt::Expr { expr: jump });
            self.ir.set_stmt_src_op(js, (range.end - 1) as u32);
            cond_stmts.push(js);
            let cond_block = self.new_block(cond_stmts);
            let body_start = non_exit[0];
            let body = if body_start != header {
                self.lift_block(Some(body_start), &mut visited.clone(), Some(header), c, false)
            } else {
                self.empty_block()
            };
            fold_loop_tail(&mut self.ir, body);
            let s = self.ir.push_stmt(Stmt::PrimitiveLoop {
                cond: cond_block,
                body,
            });
            stmts.push(s);
        } else {
            let mut body_visited = visited.clone();
            body_visited.clear(header.0 as usize);
            let body = self.lift_block(Some(header), &mut body_visited, Some(header), c, true);
            fold_loop_tail(&mut self.ir, body);
            let cond = self.e(Expr::Bool {
                op: BoolOp::True,
                left: None,
                right: None,
            });
            let s = self.ir.push_stmt(Stmt::While {
                cond,
                body,
                comment: None,
            });
            stmts.push(s);
        }
        let next = self.lift_block(exit_node, visited, stop_at, parent, false);
        stmts.extend_from_slice(&self.ir.block(next).to_vec());
        self.new_block(stmts)
    }

    /// Lift a branch edge that leaves the ordinary flow of the enclosing
    /// loop: `None` means `target` is lifted as a regular branch.
    fn lift_loop_edge(&mut self, target: Option<NodeId>, visited: &Bits, ctx: Ctx) -> Option<StmtId> {
        let Some(target) = target else {
            return Some(self.empty_block());
        };
        let c = ctx?;
        let (header, exit) = {
            let l = &self.loops[c as usize];
            (l.header, l.exit)
        };
        if target == header {
            return Some(self.single_block(Stmt::Continue { synthetic: false }));
        }
        if !self.loops[c as usize].nodes.node(target) {
            if self.exits_only_return(c, target) {
                return None;
            }
            if let Some(exit) = exit {
                // Lift the exiting branch outside the loop context up to the
                // loop's normal exit, then break unless it terminates.
                let block = self.lift_block(Some(target), &mut visited.clone(), Some(exit), None, false);
                let ends = self
                    .ir
                    .block(block)
                    .last()
                    .map_or(false, |&l| matches!(self.ir[l], Stmt::Return { .. } | Stmt::Throw { .. }));
                if !ends {
                    let b = self.ir.push_stmt(Stmt::Break);
                    self.ir.block_mut(block).push(b);
                }
                return Some(block);
            }
            return Some(self.single_block(Stmt::Break));
        }
        None
    }

    // ---- regions ---------------------------------------------------------

    /// Lift a region (see [`Self::lift_region`]), tracking whether it ends at
    /// the end of the enclosing loop body.
    pub(super) fn lift_block(
        &mut self,
        node: Option<NodeId>,
        visited: &mut Bits,
        stop_at: Option<NodeId>,
        ctx: Ctx,
        is_loop_entry: bool,
    ) -> StmtId {
        let bounded = match (ctx, stop_at) {
            (Some(c), Some(s)) => s != self.loops[c as usize].header,
            _ => false,
        };
        if bounded {
            self.bounded[ctx.unwrap() as usize] += 1;
        }
        let r = self.lift_region(node, visited, stop_at, ctx, is_loop_entry);
        if bounded {
            self.bounded[ctx.unwrap() as usize] -= 1;
        }
        r
    }

    fn append(&mut self, stmts: &mut Vec<StmtId>, block: StmtId) {
        let list = self.ir.block(block);
        stmts.extend_from_slice(list);
    }

    fn lift_region(
        &mut self,
        node: Option<NodeId>,
        visited: &mut Bits,
        stop_at: Option<NodeId>,
        ctx: Ctx,
        is_loop_entry: bool,
    ) -> StmtId {
        let Some(node) = node else {
            return self.empty_block();
        };
        if (Some(node) == stop_at && !is_loop_entry) || visited.node(node) {
            return self.empty_block();
        }
        if let Some(c) = ctx {
            if !self.loops[c as usize].nodes.node(node)
                && !self.cfg[node].edges().is_empty()
                && !self.exits_only_return(c, node)
            {
                return self.single_block(Stmt::Break);
            }
        }
        let is_header_of_other = self.cfg.loop_body(node).is_some()
            && ctx.map_or(true, |c| node != self.loops[c as usize].header);
        if is_header_of_other {
            return self.lift_loop(node, visited, stop_at, ctx);
        }

        let implicit = ctx.map_or(false, |c| self.jumps_to_header_implicitly(c));
        let key = CacheKey {
            node: node.0,
            stop_at: stop_at.map_or(u32::MAX, |n| n.0),
            loop_ctx: ctx.unwrap_or(u32::MAX),
            locals: self.cur.iter().map(|l| l.0).collect(),
            new_defined: self.new_defined.clone(),
            implicit_header: implicit,
        };
        if let Some(hit) = self.cache.get(&key) {
            let (block, len) = (hit.block, hit.len);
            let (locals, new_defined) = (hit.locals.clone(), hit.new_defined.clone());
            visited.set_node(node);
            self.cur = locals;
            self.new_defined = new_defined;
            return Cloner { ir: &mut self.ir }.stmt_limited(block, len);
        }
        visited.set_node(node);

        let mut stmts: Vec<StmtId> = Vec::new();
        let range = self.cfg[node].ops();
        let last_op = self.last_op(node);
        let last_is_flow = is_control_flow(last_op);
        let content_end = if last_is_flow { range.end - 1 } else { range.end };
        self.lift_ops(range.start..content_end, &mut stmts);

        let string_switch = if matches!(last_op, Opcode::JNull { .. }) {
            self.match_string_switch(node)
        } else {
            None
        };
        if let Some(sw) = string_switch {
            self.lift_string_switch(&mut stmts, node, sw, visited, stop_at, ctx);
        } else if is_conditional(last_op) {
            self.lift_conditional(&mut stmts, node, last_op, visited, stop_at, ctx);
        } else if let Opcode::Switch { reg, .. } = last_op {
            self.lift_switch(&mut stmts, node, reg.0, visited, stop_at, ctx);
        } else if let Opcode::Trap { exc, .. } = last_op {
            self.lift_trap(&mut stmts, node, exc.0, visited, stop_at, ctx);
        } else if let Opcode::Ret { ret } = last_op {
            let value = if self.is_void[ret.0 as usize] {
                None
            } else {
                Some(self.cur_local_expr(ret.0))
            };
            let s = self.ir.push_stmt(Stmt::Return { value });
            stmts.push(s);
        } else if let Opcode::Throw { exc } | Opcode::Rethrow { exc } = last_op {
            let value = self.cur_local_expr(exc.0);
            let s = self.ir.push_stmt(Stmt::Throw { value });
            stmts.push(s);
        } else if matches!(last_op, Opcode::JAlways { .. } | Opcode::EndTrap { .. }) || !last_is_flow {
            // The successor of an EndTrap may be a loop header/exit after jump
            // threading: it needs the same continue/break handling.
            if let Some(succ) = self.cfg[node].edges().first().map(|e| e.target) {
                if let Some(c) = ctx {
                    if succ == self.loops[c as usize].header {
                        // Falling into the header ends the body: implicit
                        // unless code follows in this loop, or inside a try.
                        if !self.jumps_to_header_implicitly(c) {
                            let synthetic = self.trap_depth == 0;
                            let s = self.ir.push_stmt(Stmt::Continue { synthetic });
                            stmts.push(s);
                        }
                        return self.new_block(stmts);
                    }
                }
                let leaves = ctx.map_or(false, |c| {
                    !self.loops[c as usize].nodes.node(succ) && !self.exits_only_return(c, succ)
                });
                if leaves {
                    let s = self.ir.push_stmt(Stmt::Break);
                    stmts.push(s);
                } else {
                    let next = self.lift_block(Some(succ), visited, stop_at, ctx, false);
                    self.append(&mut stmts, next);
                }
            }
        }

        let block = self.new_block(stmts);
        let len = self.ir.block(block).len();
        self.cache.insert(
            key,
            CacheVal {
                block,
                len,
                locals: self.cur.clone(),
                new_defined: self.new_defined.clone(),
            },
        );
        block
    }

    fn lift_branch(
        &mut self,
        target: Option<NodeId>,
        entry: &[LocalId],
        entry_new: &Bits,
        visited: &Bits,
        convergence: Option<NodeId>,
        ctx: Ctx,
    ) -> StmtId {
        self.cur = entry.to_vec();
        self.new_defined = entry_new.clone();
        match self.lift_loop_edge(target, visited, ctx) {
            Some(b) => b,
            None => self.lift_block(target, &mut visited.clone(), convergence, ctx, false),
        }
    }

    fn lift_conditional(
        &mut self,
        stmts: &mut Vec<StmtId>,
        node: NodeId,
        last_op: &Opcode,
        visited: &mut Bits,
        stop_at: Option<NodeId>,
        ctx: Ctx,
    ) {
        // The jump is taken when the condition holds: its target is the else
        // block, the fall-through the then block.
        let jump_target = self.edge_to(node, EdgeKind::True);
        let fall_through = self.edge_to(node, EdgeKind::False);
        let mut cond_expr = self.build_bool_expr(last_op);
        self.invert(cond_expr);
        // Fold `a && b` / `a || b` chains into one condition.
        let (mut then_node, mut else_node) = (fall_through, jump_target);
        if let (Some(t), Some(e)) = (then_node, else_node) {
            let mut absorbed = vec![node];
            let (c, t2, e2) = self.grow_short_circuit(cond_expr, t, e, ctx, &mut absorbed, &[]);
            cond_expr = c;
            then_node = Some(t2);
            else_node = Some(e2);
            for n in absorbed {
                if n != node {
                    visited.set_node(n);
                }
            }
        }
        let fall_through = then_node;
        let jump_target = else_node;

        let mut convergence = self.find_convergence_node(jump_target, fall_through, ctx, true);
        if convergence.is_none() {
            convergence = self.cfg.immediate_post_dominator(node);
        }

        // Prefer the node every path through this loop iteration passes.
        if let (Some(c), Some(conv)) = (ctx, convergence) {
            let header = self.loops[c as usize].header;
            if conv != header && self.loops[c as usize].nodes.node(conv) {
                let pd = self.loop_pdom(c);
                if pd.contains(node) && !pd.dominates(conv, node) {
                    if let Some(merge) = pd.immediate(node) {
                        convergence = Some(merge);
                    }
                }
            }
        }

        // A branch target that is also reachable only through one of the
        // other branch's internal sub-paths is not the merge point.
        if ctx.is_none() {
            if let Some(conv) = convergence {
                if Some(conv) == jump_target || Some(conv) == fall_through {
                    let other = if Some(conv) == jump_target { fall_through } else { jump_target };
                    let dominates_other = other.map_or(true, |o| self.cfg.post_dominates(conv, o));
                    if !dominates_other {
                        if let Some(pd) = self.cfg.immediate_post_dominator(node) {
                            if pd != conv {
                                convergence = Some(pd);
                            }
                        }
                    }
                }
            }
        }

        // One branch terminates: merge at the live branch's post-dominator.
        if convergence.is_none() {
            let tl = self.is_terminal_branch_node(jump_target, ctx);
            let tr = self.is_terminal_branch_node(fall_through, ctx);
            if tl && !tr {
                convergence = fall_through.and_then(|n| self.cfg.immediate_post_dominator(n));
            } else if tr && !tl {
                convergence = jump_target.and_then(|n| self.cfg.immediate_post_dominator(n));
            }
        }
        if convergence.is_none() {
            convergence = stop_at;
        }

        // A candidate the enclosing boundary can bypass is not a merge point.
        if let (Some(stop), Some(conv)) = (stop_at, convergence) {
            if conv != stop && self.reaches_bypassing(&[fall_through, jump_target], stop, conv, ctx, true) {
                convergence = Some(stop);
            }
        }

        // One branch leaves the loop and the other loops back: don't let the
        // convergence be outside the loop.
        if let (Some(c), Some(conv)) = (ctx, convergence) {
            let header = self.loops[c as usize].header;
            if !self.loops[c as usize].nodes.node(conv) && conv != header {
                let loops_back = fall_through.map_or(false, |n| self.in_loop(ctx, n))
                    || jump_target.map_or(false, |n| self.in_loop(ctx, n));
                if loops_back {
                    convergence = Some(header);
                }
            }
        }

        let entry_locals = self.cur.clone();
        let entry_new = self.new_defined.clone();
        let then_blk = self.lift_branch(fall_through, &entry_locals, &entry_new, visited, convergence, ctx);
        let then_locals = self.cur.clone();
        let then_new = self.new_defined.clone();
        let else_blk = self.lift_branch(jump_target, &entry_locals, &entry_new, visited, convergence, ctx);
        let else_locals = self.cur.clone();
        self.new_defined.union_with(&then_new);
        self.join_branch_locals(
            &entry_locals,
            &[(then_blk, then_locals), (else_blk, else_locals)],
            convergence,
        );
        let s = self.ir.push_stmt(Stmt::Conditional {
            cond: cond_expr,
            then_blk,
            else_blk,
        });
        stmts.push(s);
        let next = self.lift_block(convergence, visited, stop_at, ctx, false);
        self.append(stmts, next);
    }

    fn loop_pdom(&mut self, ctx: u32) -> &LoopPdom {
        let header = self.loops[ctx as usize].header;
        if !self.loop_pdoms.contains_key(&header) {
            let body = self.cfg.loop_body(header).expect("loop header").to_vec();
            let pd = LoopPdom::build(&self.cfg, header, &body);
            self.loop_pdoms.insert(header, pd);
        }
        &self.loop_pdoms[&header]
    }

    fn lift_switch(
        &mut self,
        stmts: &mut Vec<StmtId>,
        node: NodeId,
        reg: u32,
        visited: &mut Bits,
        stop_at: Option<NodeId>,
        ctx: Ctx,
    ) {
        let edges = self.edges(node);
        let mut convergence = self.find_convergence_node(
            edges.first().map(|e| e.target),
            edges.get(1).map(|e| e.target),
            ctx,
            true,
        );
        let case_targets: Vec<Option<NodeId>> = edges.iter().map(|e| Some(e.target)).collect();
        if ctx.is_none() {
            if let Some(pd) = self.cfg.immediate_post_dominator(node) {
                let take = match convergence {
                    None => true,
                    Some(conv) => pd != conv && self.reaches_bypassing(&case_targets, pd, conv, None, false),
                };
                if take {
                    convergence = Some(pd);
                }
            }
        }
        if let (Some(stop), Some(conv)) = (stop_at, convergence) {
            if conv != stop && self.reaches_bypassing(&case_targets, stop, conv, ctx, ctx.is_some()) {
                convergence = Some(stop);
            }
        }
        let value = self.cur_local_expr(reg);
        let entry_locals = self.cur.clone();
        let entry_new = self.new_defined.clone();
        let mut arms: Vec<(StmtId, Vec<LocalId>)> = Vec::new();
        let mut new_regs = Bits::new(self.nregs);
        let mut cases: Vec<(CaseKey, StmtId)> = Vec::new();
        let mut aliases: Vec<Vec<CaseKey>> = Vec::new();
        let mut case_keys: Vec<(NodeId, usize)> = Vec::new();
        let mut default_block: Option<StmtId> = None;
        let mut default_arm: Option<(StmtId, Vec<LocalId>)> = None;
        for e in &edges {
            let case = match e.kind {
                EdgeKind::SwitchCase(i) => Some(i),
                _ => None,
            };
            if let Some(i) = case {
                if let Some(&(_, ci)) = case_keys.iter().find(|(n, _)| *n == e.target) {
                    aliases[ci].push(Const::Int(i as i32));
                    continue;
                }
                case_keys.push((e.target, cases.len()));
            }
            self.cur = entry_locals.clone();
            self.new_defined = entry_new.clone();
            let header = ctx.map(|c| self.loops[c as usize].header);
            let block = if header == Some(e.target) {
                // An arm straight back to the header is a `continue`.
                let synthetic = self.trap_depth == 0;
                self.single_block(Stmt::Continue { synthetic })
            } else {
                self.lift_block(Some(e.target), &mut visited.clone(), convergence, ctx, false)
            };
            new_regs.union_with(&self.new_defined);
            match case {
                Some(i) => {
                    cases.push((Const::Int(i as i32), block));
                    aliases.push(Vec::new());
                    arms.push((block, self.cur.clone()));
                }
                None if e.kind == EdgeKind::Default => {
                    default_block = Some(block);
                    default_arm = Some((block, self.cur.clone()));
                }
                None => {}
            }
        }
        let default_block = match default_block {
            Some(b) => b,
            None => self.empty_block(),
        };
        // Without a default edge the other values go straight on.
        arms.push(default_arm.unwrap_or((default_block, entry_locals.clone())));
        let mut nd = entry_new;
        nd.union_with(&new_regs);
        self.new_defined = nd;
        self.join_branch_locals(&entry_locals, &arms, convergence);
        let s = self.ir.push_stmt(Stmt::Switch {
            value,
            cases,
            default: default_block,
            case_aliases: aliases,
            enum_patterns: Vec::new(),
        });
        stmts.push(s);
        let next = self.lift_block(convergence, visited, stop_at, ctx, false);
        self.append(stmts, next);
    }

    fn lift_trap(
        &mut self,
        stmts: &mut Vec<StmtId>,
        node: NodeId,
        exc_reg: u32,
        visited: &mut Bits,
        stop_at: Option<NodeId>,
        ctx: Ctx,
    ) {
        let try_node = self.edge_to(node, EdgeKind::Fallthrough);
        let catch_node = self.edge_to(node, EdgeKind::Trap);
        let mut convergence = self.find_convergence_node(try_node, catch_node, ctx, true);
        if convergence.is_none() {
            convergence = stop_at;
        }
        let entry_locals = self.cur.clone();
        let entry_new = self.new_defined.clone();
        self.trap_depth += 1;
        let try_blk = self.lift_block(try_node, &mut visited.clone(), convergence, ctx, false);
        let try_locals = self.cur.clone();
        let try_new = self.new_defined.clone();
        self.cur = entry_locals.clone();
        self.new_defined = entry_new;
        // The trap rebinds this register fresh: split before the catch.
        let name = format!("var{exc_reg}");
        let catch_local = self.split_local(exc_reg, &name, None, false, false);
        let catch_blk = self.lift_block(catch_node, &mut visited.clone(), convergence, ctx, false);
        self.separate_catch_local(catch_local, catch_blk);
        let catch_locals = self.cur.clone();
        self.new_defined.union_with(&try_new);
        self.trap_depth -= 1;
        self.join_branch_locals(
            &entry_locals,
            &[(try_blk, try_locals), (catch_blk, catch_locals)],
            convergence,
        );
        // Split again so later code can't inherit the catch local's identity.
        if self.cur[exc_reg as usize] == catch_local {
            self.split_local(exc_reg, &name, None, false, false);
        }
        let explicit = catch_node.map_or(false, |n| self.catch_has_explicit_type(n));
        let s = self.ir.push_stmt(Stmt::TryCatch {
            try_blk,
            catch_local: Some(catch_local),
            catch_blk,
            explicit_catch_type: explicit,
            extra_catches: Vec::new(),
        });
        stmts.push(s);
        let next = self.lift_block(convergence, visited, stop_at, ctx, false);
        self.append(stmts, next);
    }

    /// A handler that writes the register the exception arrived in writes the
    /// catch variable: name it apart so the join of the paths copies.
    fn separate_catch_local(&mut self, catch_local: LocalId, handler: StmtId) {
        self.refresh_owners();
        let mut pending = vec![handler];
        while let Some(s) = pending.pop() {
            if let Stmt::Assign { target, .. } = &self.ir[s] {
                if matches!(self.ir[*target], Expr::Local { local } if local == catch_local) {
                    let (base, reg) = {
                        let l = &self.ir[catch_local];
                        (l.name.clone(), l.reg)
                    };
                    let mut suffix = 1;
                    loop {
                        let cand = format!("{base}{suffix}");
                        if !self.names.used.contains(&*cand) && !self.anonymous_name_taken(&cand, reg) {
                            self.names.used.insert(cand.as_str().into());
                            self.ir.locals[catch_local.0 as usize].name = cand.into();
                            return;
                        }
                        suffix += 1;
                    }
                }
            }
            pending.extend(self.ir.child_stmts(s));
        }
    }

    /// Whether the source spelled `catch (e: Dynamic)`: an explicit annotation
    /// emits a dead `Null` store to a scratch register.
    fn catch_has_explicit_type(&self, catch_node: NodeId) -> bool {
        self.ops[self.cfg[catch_node].ops()].iter().any(|op| {
            matches!(op, Opcode::Null { dst } if !self.names.read_any.get(dst.0 as usize).copied().unwrap_or(false))
        })
    }
}
