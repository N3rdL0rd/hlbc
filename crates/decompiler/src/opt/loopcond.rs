//! `IRLoopConditionOptimizer`: turn the lifter's primitive loops (condition
//! block + body) into `while (cond)` loops, folding the condition's setup
//! statements into the condition only when evaluation order is provably
//! preserved.

use std::collections::HashMap;

use super::util::*;
use super::PassCtx;
use crate::ir::*;

struct Lco<'c, 'a> {
    ctx: &'c mut PassCtx<'a>,
    census: Census,
    loop_live_out: HashMap<StmtId, LiveSet>,
    catch_reads: LiveSet,
    n_locals: usize,
    changed: bool,
}

impl Lco<'_, '_> {
    fn reads(&self, s: StmtId) -> LiveSet {
        let mut set = LiveSet::new(self.n_locals);
        stmt_reads_into(self.ctx.ir, s, &mut set);
        set
    }

    fn expr_reads(&self, e: ExprId) -> LiveSet {
        let mut set = LiveSet::new(self.n_locals);
        walk_expr(self.ctx.ir, e, &mut |x| {
            if let Expr::Local { local } = self.ctx.ir[x] {
                set.insert(local);
            }
        });
        set
    }

    /// Backward liveness over locals; records each loop's live-out set.
    fn live_before(&mut self, s: StmtId, live_out: &LiveSet) -> LiveSet {
        match self.ctx.ir[s].clone() {
            Stmt::Block(list) => {
                let mut live = live_out.clone();
                for &child in list.iter().rev() {
                    if let Some((l, v)) = assign_local_target(self.ctx.ir, child) {
                        live.remove(l);
                        live.union(&self.expr_reads(v));
                    } else {
                        live = self.live_before(child, &live);
                    }
                }
                live
            }
            Stmt::Assign { value, .. } if assign_local_target(self.ctx.ir, s).is_some() => {
                let (l, _) = assign_local_target(self.ctx.ir, s).unwrap();
                let mut live = live_out.clone();
                live.remove(l);
                live.union(&self.expr_reads(value));
                live
            }
            Stmt::Conditional {
                cond,
                then_blk,
                else_blk,
            } => {
                let mut live = self.expr_reads(cond);
                live.union(&self.live_before(then_blk, live_out));
                live.union(&self.live_before(else_blk, live_out));
                live
            }
            Stmt::While { .. } | Stmt::PrimitiveLoop { .. } => {
                self.loop_live_out
                    .entry(s)
                    .or_insert_with(|| LiveSet::new(self.n_locals))
                    .union(live_out);
                let mut live = live_out.clone();
                loop {
                    let (body, cond_reads, cond_blk) = match self.ctx.ir[s] {
                        Stmt::While { cond, body, .. } => (body, Some(self.expr_reads(cond)), None),
                        Stmt::PrimitiveLoop { cond, body } => (body, None, Some(cond)),
                        _ => unreachable!(),
                    };
                    let body_in = self.live_before(body, &live);
                    let mut inp = body_in;
                    inp.union(live_out);
                    let mut before = match (cond_reads, cond_blk) {
                        (Some(r), _) => {
                            let mut x = inp.clone();
                            x.union(&r);
                            x
                        }
                        (_, Some(c)) => self.live_before(c, &inp),
                        _ => unreachable!(),
                    };
                    before.union(&live);
                    if before == live {
                        return live;
                    }
                    live = before;
                }
            }
            _ => {
                let mut live = live_out.clone();
                live.union(&self.reads(s));
                for k in self.ctx.ir.child_stmts(s) {
                    if matches!(self.ctx.ir[k], Stmt::Block(_)) {
                        self.live_before(k, &live);
                    }
                }
                live
            }
        }
    }

    /// Which operand indices of a condition expression the order proof may
    /// descend into; `None` for anything it cannot reason about.
    fn condition_children(&self, e: ExprId) -> Option<Vec<usize>> {
        let ir = &*self.ctx.ir;
        match &ir[e] {
            Expr::Local { .. } | Expr::Const { .. } => {
                if self.ctx.has_effects(e) {
                    None
                } else {
                    Some(vec![])
                }
            }
            Expr::Field { .. } => Some(vec![0]),
            Expr::ArrayAccess { .. } => Some(vec![0, 1]),
            Expr::Bool { op, .. } => {
                if matches!(op, BoolOp::And | BoolOp::Or) {
                    return None;
                }
                let mut v = Vec::new();
                let mut i = 0;
                while expr_child(&ir[e], i).is_some() {
                    v.push(i);
                    i += 1;
                }
                Some(v)
            }
            Expr::Arithmetic { op, .. } => {
                if matches!(op, ArithOp::SDiv | ArithOp::UDiv | ArithOp::SMod | ArithOp::UMod) {
                    return None;
                }
                let t = self.ctx.ty(e);
                if is_float_ty(self.ctx.code, t) || is_int_ty(self.ctx.code, t) {
                    Some(vec![0, 1])
                } else {
                    None
                }
            }
            Expr::Neg { .. } | Expr::Not { .. } => Some(vec![0]),
            _ => None,
        }
    }

    fn ordered_reads(&self, e: ExprId, out: &mut Vec<ExprId>) -> bool {
        let ir = &*self.ctx.ir;
        if matches!(ir[e], Expr::Call { .. }) {
            if self.census.reads_address_taken(ir, e) {
                return false;
            }
            let mut i = 0;
            while let Some(c) = expr_child(&ir[e], i) {
                if !self.ordered_reads(c, out) {
                    return false;
                }
                i += 1;
            }
            out.push(e);
            return true;
        }
        let Some(attrs) = self.condition_children(e) else {
            return false;
        };
        if self.census.reads_address_taken(ir, e) {
            return false;
        }
        for a in attrs {
            let Some(c) = expr_child(&ir[e], a) else {
                return false;
            };
            if !self.ordered_reads(c, out) {
                return false;
            }
        }
        if matches!(ir[e], Expr::Field { .. } | Expr::ArrayAccess { .. }) {
            out.push(e);
        }
        true
    }

    /// Replace `target` by `value` in `e`, copying only the changed paths.
    fn substitute(
        &mut self,
        e: ExprId,
        target: LocalId,
        value: ExprId,
        origins: &mut HashMap<ExprId, ExprId>,
    ) -> (ExprId, u32) {
        if is_local(self.ctx.ir, e, target) {
            return (value, 1);
        }
        let idxs: Vec<usize> = if matches!(self.ctx.ir[e], Expr::Call { .. }) {
            let mut v = Vec::new();
            let mut i = 0;
            while expr_child(&self.ctx.ir[e], i).is_some() {
                v.push(i);
                i += 1;
            }
            v
        } else {
            self.condition_children(e).unwrap_or_default()
        };
        let mut node: Option<Expr> = None;
        let mut count = 0;
        for i in idxs {
            let Some(c) = expr_child(&self.ctx.ir[e], i) else {
                continue;
            };
            let (n, k) = self.substitute(c, target, value, origins);
            if k > 0 {
                count += k;
                let node = node.get_or_insert_with(|| self.ctx.ir[e].clone());
                if let Some(slot) = expr_child_mut(node, i) {
                    *slot = n;
                }
            }
        }
        match node {
            Some(n) => {
                let tracked = matches!(n, Expr::Field { .. } | Expr::ArrayAccess { .. } | Expr::Call { .. });
                let id = self.ctx.ir.push_expr(n);
                if tracked {
                    let origin = origins.get(&e).copied().unwrap_or(e);
                    origins.insert(id, origin);
                }
                (id, count)
            }
            None => (e, count),
        }
    }

    fn reads_target_before_redefine(&self, stmts: &[StmtId], target: LocalId) -> bool {
        let ir = &*self.ctx.ir;
        for &s in stmts {
            if reads_local_deep(ir, s, target) {
                return true;
            }
            if reachable_from(ir, s).into_iter().any(|k| is_terminator(ir, k)) {
                return true;
            }
            if assign_local_target(ir, s).is_some_and(|(l, _)| l == target) {
                return false;
            }
        }
        false
    }

    /// Fold `setup` into `condition` as one ordered expression chain, or
    /// `None` when that cannot be proven safe.
    fn fold_condition_setup(
        &mut self,
        loop_id: StmtId,
        loop_body: StmtId,
        setup: &[StmtId],
        condition: ExprId,
    ) -> Option<ExprId> {
        let mut reads = Vec::new();
        let mut assigns: Vec<(LocalId, ExprId)> = Vec::new();
        for &s in setup {
            let (l, v) = assign_local_target(self.ctx.ir, s)?;
            if self.census.address_taken(self.ctx.ir, l) || !self.ordered_reads(v, &mut reads) {
                return None;
            }
            assigns.push((l, v));
        }
        if !self.ordered_reads(condition, &mut reads) {
            return None;
        }
        let mut origins: HashMap<ExprId, ExprId> = HashMap::new();
        let mut working = condition;
        for i in (0..assigns.len()).rev() {
            let (target, value) = assigns[i];
            let later = &assigns[i + 1..];
            if later
                .iter()
                .any(|&(other, _)| expr_mentions(self.ctx.ir, value, other))
            {
                return None;
            }
            let killed = later.iter().any(|&(o, _)| o == target);
            if self.catch_reads.contains(target) {
                return None;
            }
            if !killed {
                let live_out = self
                    .loop_live_out
                    .get(&loop_id)
                    .is_some_and(|s| s.contains(target));
                let mut scan: Vec<StmtId> = stmts_of(self.ctx.ir, loop_body).to_vec();
                scan.extend_from_slice(&setup[..=i]);
                if live_out || self.reads_target_before_redefine(&scan, target) {
                    return None;
                }
            }
            let (w, count) = self.substitute(working, target, value, &mut origins);
            if count != 1 {
                return None;
            }
            working = w;
        }
        let mut folded = Vec::new();
        if !self.ordered_reads(working, &mut folded) {
            return None;
        }
        let mapped: Vec<ExprId> = folded
            .iter()
            .map(|o| origins.get(o).copied().unwrap_or(*o))
            .collect();
        if reads != mapped {
            return None;
        }
        Some(self.clone_bool(working))
    }

    fn clone_bool(&mut self, e: ExprId) -> ExprId {
        let node = self.ctx.ir[e].clone();
        let id = self.ctx.ir.push_expr(node);
        if let Some(op) = self.ctx.ir.expr_src_op(e) {
            self.ctx.ir.set_expr_src_op(id, op);
        }
        id
    }

    fn convert_primitive(&mut self, loop_id: StmtId) {
        let Stmt::PrimitiveLoop { cond, body } = self.ctx.ir[loop_id] else {
            return;
        };
        let list = stmts_of(self.ctx.ir, cond).to_vec();
        let Some((&last, setup)) = list.split_last() else {
            return;
        };
        let Stmt::Expr { expr } = self.ctx.ir[last] else {
            return;
        };
        if !matches!(self.ctx.ir[expr], Expr::Bool { .. }) {
            return;
        }
        let mut exit = self.clone_bool(expr);
        if !setup.is_empty() {
            match self.fold_condition_setup(loop_id, body, setup, exit) {
                Some(f) => exit = f,
                None => {
                    // Keep the setup in a while(true)/break loop.
                    let brk = self.ctx.ir.push_stmt(Stmt::Break);
                    let then_blk = self.ctx.ir.push_stmt(Stmt::Block(vec![brk]));
                    let else_blk = self.ctx.ir.empty_block();
                    let guard = self.ctx.ir.push_stmt(Stmt::Conditional {
                        cond: exit,
                        then_blk,
                        else_blk,
                    });
                    let mut stmts = setup.to_vec();
                    stmts.push(guard);
                    stmts.extend_from_slice(stmts_of(self.ctx.ir, body));
                    let new_body = self.ctx.ir.push_stmt(Stmt::Block(stmts));
                    let t = mk_bool(self.ctx.ir, BoolOp::True, None, None);
                    self.ctx.ir.stmts[loop_id.0 as usize] = Stmt::While {
                        cond: t,
                        body: new_body,
                        comment: None,
                    };
                    self.changed = true;
                    return;
                }
            }
        }
        let cont = self.ctx.negate(exit);
        self.ctx.ir.stmts[loop_id.0 as usize] = Stmt::While {
            cond: cont,
            body,
            comment: None,
        };
        self.changed = true;
    }

    /// Rebuild `while (cond)` from the `while (true)` + leading break form.
    fn recover_condition(&mut self, loop_id: StmtId) {
        let Stmt::While {
            cond,
            body,
            comment,
        } = self.ctx.ir[loop_id].clone()
        else {
            return;
        };
        if !matches!(self.ctx.ir[cond], Expr::Bool { op: BoolOp::True, .. }) {
            return;
        }
        let stmts = stmts_of(self.ctx.ir, body).to_vec();
        let Some(idx) = stmts
            .iter()
            .position(|&s| matches!(self.ctx.ir[s], Stmt::Conditional { .. }))
        else {
            return;
        };
        let setup = &stmts[..idx];
        let Stmt::Conditional {
            cond: bc,
            then_blk,
            else_blk,
        } = self.ctx.ir[stmts[idx]]
        else {
            return;
        };
        let rest = &stmts[idx + 1..];
        let breaks = |ir: &Ir, b: StmtId| matches!(stmts_of(ir, b), [s] if matches!(ir[*s], Stmt::Break));
        if !matches!(self.ctx.ir[bc], Expr::Bool { .. }) {
            return;
        }
        let (mut exit, mut body_stmts): (ExprId, Vec<StmtId>);
        if breaks(self.ctx.ir, then_blk) && block_empty(self.ctx.ir, else_blk) {
            exit = self.clone_bool(bc);
            body_stmts = rest.to_vec();
        } else if breaks(self.ctx.ir, else_blk) {
            let c = self.clone_bool(bc);
            exit = self.ctx.negate(c);
            body_stmts = stmts_of(self.ctx.ir, then_blk).to_vec();
            body_stmts.extend_from_slice(rest);
        } else {
            return;
        }
        if !setup.is_empty() {
            // Split: what the condition depends on vs. the rest.
            let mut needed = self.expr_reads(exit);
            let mut required_ids: Vec<StmtId> = Vec::new();
            for &s in setup.iter().rev() {
                if let Some((l, v)) = assign_local_target(self.ctx.ir, s) {
                    if needed.contains(l) {
                        required_ids.push(s);
                        needed.union(&self.expr_reads(v));
                    }
                }
            }
            let required: Vec<StmtId> = setup
                .iter()
                .copied()
                .filter(|s| required_ids.contains(s))
                .collect();
            let deferred: Vec<StmtId> = setup
                .iter()
                .copied()
                .filter(|s| !required_ids.contains(s))
                .collect();
            let mut live_after = self
                .loop_live_out
                .get(&loop_id)
                .cloned()
                .unwrap_or_else(|| LiveSet::new(self.n_locals));
            live_after.union(&self.catch_reads);
            for &s in &deferred {
                match assign_local_target(self.ctx.ir, s) {
                    Some((l, v)) => {
                        if self.ctx.has_effects(v) || live_after.contains(l) {
                            return;
                        }
                    }
                    None => return,
                }
            }
            for &s in &required {
                let (target, _) = assign_local_target(self.ctx.ir, s).unwrap();
                for &later in deferred.iter().chain(body_stmts.iter()) {
                    if reads_local_deep(self.ctx.ir, later, target) {
                        return;
                    }
                    if assign_local_target(self.ctx.ir, later).is_some_and(|(l, _)| l == target) {
                        break;
                    }
                }
            }
            if !required.is_empty() {
                match self.fold_condition_setup(loop_id, body, &required, exit) {
                    Some(f) => exit = f,
                    None => return,
                }
            }
            let mut nb = deferred;
            nb.extend(body_stmts);
            body_stmts = nb;
        }
        let c = self.clone_bool(exit);
        let continuation = self.ctx.negate(c);
        let new_body = self.ctx.ir.push_stmt(Stmt::Block(body_stmts));
        self.ctx.ir.stmts[loop_id.0 as usize] = Stmt::While {
            cond: continuation,
            body: new_body,
            comment,
        };
        self.changed = true;
    }
}

fn run(ctx: &mut PassCtx, retry: bool) -> bool {
    let census = ctx.take_census();
    let n_locals = ctx.ir.locals.len();
    let root = ctx.ir.root;
    let mut catch_reads = LiveSet::new(n_locals);
    for s in reachable_stmts(ctx.ir) {
        if matches!(ctx.ir[s], Stmt::TryCatch { .. }) {
            stmt_reads_into(ctx.ir, s, &mut catch_reads);
        }
    }
    let mut lco = Lco {
        ctx,
        census,
        loop_live_out: HashMap::new(),
        catch_reads,
        n_locals,
        changed: false,
    };
    let empty = LiveSet::new(n_locals);
    lco.live_before(root, &empty);
    let mut blocks = Vec::new();
    walk_blocks(lco.ctx.ir, |_, b| blocks.push(b));
    for b in blocks {
        let list = lco.ctx.ir.block(b).to_vec();
        for s in list {
            match lco.ctx.ir[s] {
                Stmt::PrimitiveLoop { .. } => lco.convert_primitive(s),
                Stmt::While { .. } if retry => lco.recover_condition(s),
                _ => {}
            }
        }
    }
    lco.changed
}

/// Convert primitive loops to `while` loops.
pub fn loop_condition_optimizer(ctx: &mut PassCtx) -> bool {
    run(ctx, false)
}

/// Like [`loop_condition_optimizer`], additionally rebuilding `while (cond)`
/// from the `while (true) { if (exit) break; ... }` form once array guards
/// collapsed.
pub fn loop_condition_optimizer_retry(ctx: &mut PassCtx) -> bool {
    run(ctx, true)
}
