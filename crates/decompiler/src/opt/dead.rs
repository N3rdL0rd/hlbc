//! Dead-code passes (unread temps, overwritten stores, dead assignments) and
//! small local simplifications (sequential temp folding, recompute removal,
//! shift-constant substitution).

use std::collections::HashMap;
use std::mem::take;

use super::util::*;
use super::PassCtx;
use crate::ir::*;

fn is_var_name(ir: &Ir, l: LocalId) -> bool {
    let n = &ir[l].name;
    n.strip_prefix("var")
        .is_some_and(|r| !r.is_empty() && r.bytes().all(|b| b.is_ascii_digit()))
}

/// Whether an unread assignment to `l` may be deleted: compiler temps always,
/// user variables never; a `varN` kept alive only by register reuse is fine.
fn dead_removable(ctx: &mut PassCtx, l: LocalId) -> bool {
    if ctx.is_named(l) {
        return false;
    }
    !ctx.is_user_local(l) || is_var_name(ctx.ir, l)
}

/// Rewrite an assignment whose result is dead: keep what has effects, drop
/// the rest. Returns the replacement for the statement, `None` to delete it.
fn dead_assign_replacement(ctx: &PassCtx, s: StmtId, value: ExprId) -> Option<()> {
    let _ = s;
    if ctx.has_effects(value)
        && !is_pure_numeric_cast_tree(ctx.code, &ctx.tt, ctx.ir, value)
    {
        Some(())
    } else {
        None
    }
}

/// Apply the "dead assignment" rule to statement `s` in place; returns
/// `Some(keep)` where `keep` says whether the statement stays in its block.
fn kill_assign(ctx: &mut PassCtx, s: StmtId, value: ExprId) -> bool {
    if dead_assign_replacement(ctx, s, value).is_none() {
        return false;
    }
    // A bare `o.f;` or `a[i];` is dropped by the compiler, and its null check
    // with it: the read stays, into a variable nothing uses.
    if matches!(ctx.ir[value], Expr::Field { .. } | Expr::ArrayAccess { .. }) {
        return true;
    }
    ctx.ir.stmts[s.0 as usize] = Stmt::Expr { expr: value };
    true
}

/// Remove assignments to compiler temps that are never read
/// (`IRDeadTempEliminator`). Repeats until nothing more dies.
pub fn dead_temp_eliminator(ctx: &mut PassCtx) -> bool {
    let mut any = false;
    for _ in 0..4 {
        let census = ctx.take_census();
        let mut changed = false;
        let mut blocks = Vec::new();
        walk_blocks(ctx.ir, |_, b| blocks.push(b));
        for b in blocks {
            let list = take(ctx.ir.block_mut(b));
            let mut kept = Vec::with_capacity(list.len());
            for s in list {
                if let Some((l, v)) = assign_local_target(ctx.ir, s) {
                    if !census.address_taken(ctx.ir, l)
                        && census.reads(l) == 0
                        && dead_removable(ctx, l)
                    {
                        changed = true;
                        if kill_assign(ctx, s, v) {
                            kept.push(s);
                        }
                        continue;
                    }
                }
                kept.push(s);
            }
            *ctx.ir.block_mut(b) = kept;
        }
        any |= changed;
        if !changed {
            break;
        }
    }
    any
}

// ---------------------------------------------------------------------------
// Dead store elimination (overwritten before read, within a block)
// ---------------------------------------------------------------------------

#[derive(PartialEq, Eq, Clone, Copy)]
enum Use {
    Read,
    Kill,
    None,
}

fn expr_reads(ir: &Ir, e: ExprId, l: LocalId) -> bool {
    expr_mentions(ir, e, l)
}

/// Reads of `l` performed by the statement itself (not nested blocks).
fn stmt_reads(ir: &Ir, s: StmtId, l: LocalId) -> bool {
    let skip_target = assign_local_target(ir, s).is_some();
    let mut i = 0;
    while let Some(e) = stmt_expr(&ir[s], i) {
        if !(skip_target && i == 0) && expr_reads(ir, e, l) {
            return true;
        }
        i += 1;
    }
    false
}

fn first_use(ir: &Ir, s: StmtId, l: LocalId, visited: &mut Visited) -> Use {
    if !visited.insert(s.0 as usize) {
        return Use::None;
    }
    match &ir[s] {
        Stmt::Assign { .. } => {
            if stmt_reads(ir, s, l) {
                return Use::Read;
            }
            match assign_local_target(ir, s) {
                Some((t, _)) if t == l || same_register(ir, t, l) => Use::Kill,
                _ => Use::None,
            }
        }
        Stmt::Break | Stmt::Continue { .. } => Use::Read,
        Stmt::Return { .. } | Stmt::Throw { .. } => {
            if stmt_reads(ir, s, l) {
                Use::Read
            } else {
                Use::Kill
            }
        }
        Stmt::Conditional {
            cond,
            then_blk,
            else_blk,
        } => {
            if expr_reads(ir, *cond, l) {
                return Use::Read;
            }
            combine(
                ir,
                [*then_blk, *else_blk].iter().copied(),
                l,
                visited,
            )
        }
        Stmt::Switch {
            value,
            cases,
            default,
            ..
        } => {
            if expr_reads(ir, *value, l) {
                return Use::Read;
            }
            combine(
                ir,
                cases.iter().map(|(_, b)| *b).chain(std::iter::once(*default)),
                l,
                visited,
            )
        }
        Stmt::Expr { expr } => {
            if expr_reads(ir, *expr, l) {
                Use::Read
            } else {
                Use::None
            }
        }
        Stmt::Block(list) => {
            for &c in list {
                let r = first_use(ir, c, l, visited);
                if r != Use::None {
                    return r;
                }
            }
            Use::None
        }
        _ => {
            // Loops, try/catch, ...: any occurrence at all is a read.
            if stmt_reads(ir, s, l) {
                return Use::Read;
            }
            for k in ir.child_stmts(s) {
                let kids: Vec<StmtId> = match &ir[k] {
                    Stmt::Block(list) => list.clone(),
                    _ => vec![k],
                };
                for c in kids {
                    if first_use(ir, c, l, &mut Visited::default()) != Use::None {
                        return Use::Read;
                    }
                }
            }
            Use::None
        }
    }
}

fn combine(ir: &Ir, arms: impl Iterator<Item = StmtId>, l: LocalId, visited: &mut Visited) -> Use {
    let mut all_kill = true;
    let mut any = false;
    for arm in arms {
        any = true;
        let r = first_use(ir, arm, l, visited);
        if r == Use::Read {
            return Use::Read;
        }
        if r != Use::Kill {
            all_kill = false;
        }
    }
    if any && all_kill {
        Use::Kill
    } else {
        Use::None
    }
}

/// Remove stores to non-user locals that are overwritten (or die with a
/// terminator) before any read, within one block (`IRDeadStoreEliminator`).
pub fn dead_store_eliminator(ctx: &mut PassCtx) -> bool {
    let census = ctx.take_census();
    let mut changed = false;
    let mut blocks = Vec::new();
    walk_blocks(ctx.ir, |_, b| blocks.push(b));
    for b in blocks {
        let list = ctx.ir.block(b).to_vec();
        let mut drop = Vec::new();
        for (i, &s) in list.iter().enumerate() {
            let Some((l, v)) = assign_local_target(ctx.ir, s) else {
                continue;
            };
            if census.address_taken(ctx.ir, l) || ctx.has_effects(v) {
                continue;
            }
            // Cheap filter first: a store to a user variable is never removed.
            if ctx.is_user_local(l) {
                continue;
            }
            let mut visited = Visited::default();
            let mut verdict = Use::None;
            for &later in &list[i + 1..] {
                verdict = first_use(ctx.ir, later, l, &mut visited);
                if verdict != Use::None {
                    break;
                }
            }
            if verdict == Use::Kill {
                drop.push(s);
            }
        }
        if !drop.is_empty() {
            ctx.ir.block_mut(b).retain(|s| !drop.contains(s));
            changed = true;
        }
    }
    changed
}

// ---------------------------------------------------------------------------
// Dead assignment elimination (structured backward liveness)
// ---------------------------------------------------------------------------

struct Dae<'c, 'a> {
    ctx: &'c mut PassCtx<'a>,
    census: Census,
    words: usize,
    block_live: HashMap<StmtId, (LiveSet, LiveSet)>,
    changed: bool,
}

impl Dae<'_, '_> {
    fn expr_uses(&self, e: ExprId, out: &mut LiveSet) {
        walk_expr(self.ctx.ir, e, &mut |x| {
            if let Expr::Local { local } = self.ctx.ir[x] {
                out.insert(local);
            }
        });
    }

    fn process_block(&mut self, b: StmtId, live_out: &LiveSet, mutate: bool) -> LiveSet {
        let mut live_out = live_out.clone();
        if mutate {
            if let Some((cached_out, cached_in)) = self.block_live.get(&b) {
                if live_out.is_subset(cached_out) {
                    return cached_in.clone();
                }
                live_out.union(cached_out);
            }
        }
        let mut live = live_out.clone();
        let list = self.ctx.ir.block(b).to_vec();
        let mut kept: Vec<StmtId> = Vec::with_capacity(list.len());
        for &s in list.iter().rev() {
            let (uses, def) = self.uses_defs(s, &live, mutate);
            if mutate {
                if let Some((l, v)) = assign_local_target(self.ctx.ir, s) {
                    if !self.census.address_taken(self.ctx.ir, l) && !live.contains(l) {
                        if self.ctx.is_named(l) {
                            kept.push(s);
                        } else if self.ctx.has_effects(v) {
                            if kill_assign(self.ctx, s, v) {
                                kept.push(s);
                            }
                            self.changed = true;
                        } else {
                            self.changed = true;
                        }
                        if let Some(d) = def {
                            live.remove(d);
                        }
                        live.union(&uses);
                        continue;
                    }
                }
                kept.push(s);
            }
            if let Some(d) = def {
                live.remove(d);
            }
            live.union(&uses);
        }
        if mutate {
            kept.reverse();
            *self.ctx.ir.block_mut(b) = kept;
            self.block_live.insert(b, (live_out, live.clone()));
        }
        live
    }

    fn live_in(&mut self, b: StmtId, live_out: &LiveSet) -> LiveSet {
        let mut live = live_out.clone();
        let list = self.ctx.ir.block(b).to_vec();
        for &s in list.iter().rev() {
            let (uses, def) = self.uses_defs(s, &live, false);
            if let Some(d) = def {
                live.remove(d);
            }
            live.union(&uses);
        }
        live
    }

    fn loop_body(&mut self, body: StmtId, live_after: &LiveSet, header: &LiveSet, mutate: bool) -> LiveSet {
        let mut out = live_after.clone();
        out.union(header);
        if !mutate {
            return self.live_in(body, &out);
        }
        loop {
            let body_in = self.live_in(body, &out);
            let mut next = live_after.clone();
            next.union(header);
            next.union(&body_in);
            if next == out {
                break;
            }
            out = next;
        }
        self.process_block(body, &out, true)
    }

    fn uses_defs(&mut self, s: StmtId, live_after: &LiveSet, mutate: bool) -> (LiveSet, Option<LocalId>) {
        let mut uses = LiveSet::new(self.words);
        let mut def = None;
        let local_target = assign_local_target(self.ctx.ir, s);
        if let Some((l, _)) = local_target {
            def = Some(l);
        }
        let mut i = 0;
        while let Some(e) = stmt_expr(&self.ctx.ir[s], i) {
            if !(local_target.is_some() && i == 0) {
                self.expr_uses(e, &mut uses);
            }
            i += 1;
        }
        match self.ctx.ir[s].clone() {
            Stmt::Conditional {
                then_blk, else_blk, ..
            } => {
                let t = self.process_block(then_blk, live_after, mutate);
                let f = self.process_block(else_blk, live_after, mutate);
                uses.union(&t);
                uses.union(&f);
            }
            Stmt::While { cond, body, .. } => {
                let mut header = LiveSet::new(self.words);
                self.expr_uses(cond, &mut header);
                let b = self.loop_body(body, live_after, &header, mutate);
                uses.union(&b);
            }
            Stmt::PrimitiveLoop { cond, body } => {
                // The condition block is never rewritten here; everything it
                // reads counts as a header use.
                let mut header = LiveSet::new(self.words);
                for k in reachable_from(self.ctx.ir, cond) {
                    let mut j = 0;
                    while let Some(e) = stmt_expr(&self.ctx.ir[k], j) {
                        self.expr_uses(e, &mut header);
                        j += 1;
                    }
                }
                let b = self.loop_body(body, live_after, &header, mutate);
                uses.union(&b);
                uses.union(&header);
            }
            Stmt::ForEach { array, body, .. } => {
                let mut header = LiveSet::new(self.words);
                self.expr_uses(array, &mut header);
                let b = self.loop_body(body, live_after, &header, mutate);
                uses.union(&b);
                uses.union(&header);
            }
            Stmt::IntRange {
                start, end, body, ..
            } => {
                let mut header = LiveSet::new(self.words);
                self.expr_uses(start, &mut header);
                self.expr_uses(end, &mut header);
                let b = self.loop_body(body, live_after, &header, mutate);
                uses.union(&b);
                uses.union(&header);
            }
            Stmt::Switch { cases, default, .. } => {
                for (_, c) in cases {
                    let r = self.process_block(c, live_after, mutate);
                    uses.union(&r);
                }
                let r = self.process_block(default, live_after, mutate);
                uses.union(&r);
            }
            Stmt::TryCatch {
                try_blk,
                catch_blk,
                extra_catches,
                ..
            } => {
                // A throw inside the try block can reach any handler, so what
                // the handlers read is live throughout the try block.
                let mut handlers = live_after.clone();
                let catch_in = self.process_block(catch_blk, live_after, mutate);
                handlers.union(&catch_in);
                uses.union(&catch_in);
                for (_, extra) in extra_catches {
                    let r = self.process_block(extra, live_after, mutate);
                    handlers.union(&r);
                    uses.union(&r);
                }
                let t = self.process_block(try_blk, &handlers, mutate);
                uses.union(&t);
            }
            _ => {}
        }
        (uses, def)
    }
}

/// Remove assignments to locals that are not read before being redefined, via
/// a structured backward liveness sweep (`IRDeadAssignmentEliminator`).
pub fn dead_assignment_eliminator(ctx: &mut PassCtx) -> bool {
    let census = ctx.take_census();
    let words = ctx.ir.locals.len();
    let root = ctx.ir.root;
    let mut dae = Dae {
        ctx,
        census,
        words,
        block_live: HashMap::new(),
        changed: false,
    };
    let empty = LiveSet::new(words);
    dae.process_block(root, &empty, true);
    dae.changed
}

// ---------------------------------------------------------------------------
// Sequential temp folding
// ---------------------------------------------------------------------------

/// `t = A; t = f(t)` -> `t = f(A)` for pure `A` (`IRSequentialTempFolder`).
pub fn sequential_temp_folder(ctx: &mut PassCtx) -> bool {
    let census = ctx.take_census();
    let mut changed = false;
    let mut blocks = Vec::new();
    walk_blocks(ctx.ir, |_, b| blocks.push(b));
    for b in blocks {
        let mut i = 0;
        while i + 1 < ctx.ir.block(b).len() {
            let (s, n) = (ctx.ir.block(b)[i], ctx.ir.block(b)[i + 1]);
            let Some((l, v)) = assign_local_target(ctx.ir, s) else {
                i += 1;
                continue;
            };
            let Some((nl, nv)) = assign_local_target(ctx.ir, n) else {
                i += 1;
                continue;
            };
            if nl != l
                || census.address_taken(ctx.ir, l)
                || census.reads_address_taken(ctx.ir, v)
                || ctx.has_effects(v)
                || expr_mentions(ctx.ir, v, l)
            {
                i += 1;
                continue;
            }
            let (new_val, k) = substitute_local_unshared(ctx.ir, nv, l, v);
            if k == 0 {
                i += 1;
                continue;
            }
            if let Stmt::Assign { value, .. } = &mut ctx.ir.stmts[n.0 as usize] {
                *value = new_val;
            }
            ctx.ir.block_mut(b).remove(i);
            changed = true;
        }
    }
    changed
}

// ---------------------------------------------------------------------------
// Redundant recompute
// ---------------------------------------------------------------------------

fn closure_producing_field(ctx: &PassCtx, e: ExprId) -> bool {
    match &ctx.ir[e] {
        Expr::Field { ty, .. } => matches!(
            ctx.code[*ty],
            hlbc::types::Type::Fun(_) | hlbc::types::Type::Method(_)
        ),
        _ => false,
    }
}

/// `t1 = E; t2 = E` -> `t1 = E; t2 = t1`, and `t = E; return E` -> `return E`
/// (`IRRedundantRecomputeEliminator`).
pub fn redundant_recompute_eliminator(ctx: &mut PassCtx) -> bool {
    let census = ctx.take_census();
    let mut changed = false;
    let mut blocks = Vec::new();
    walk_blocks(ctx.ir, |_, b| blocks.push(b));
    for b in blocks {
        let old = take(ctx.ir.block_mut(b));
        let mut new = Vec::with_capacity(old.len());
        let mut i = 0;
        while i < old.len() {
            let s = old[i];
            let next = old.get(i + 1).copied();
            if let (Some(n), Some((l, v))) = (next, assign_local_target(ctx.ir, s)) {
                let simple = !matches!(ctx.ir[v], Expr::Local { .. } | Expr::Const { .. })
                    && !ctx.has_effects(v);
                if simple {
                    if let Some((nl, nv)) = assign_local_target(ctx.ir, n) {
                        if nl != l
                            && !closure_producing_field(ctx, v)
                            && expr_eq(ctx.ir, v, nv, true)
                            && !expr_mentions(ctx.ir, v, l)
                        {
                            let copy = ctx.ir.push_expr(Expr::Local { local: l });
                            if let Stmt::Assign { value, .. } = &mut ctx.ir.stmts[n.0 as usize] {
                                *value = copy;
                            }
                            new.push(s);
                            new.push(n);
                            i += 2;
                            changed = true;
                            continue;
                        }
                    }
                    let tv = match &ctx.ir[n] {
                        Stmt::Return { value: Some(r) } | Stmt::Throw { value: r } => Some(*r),
                        _ => None,
                    };
                    if let Some(r) = tv {
                        if !census.address_taken(ctx.ir, l) && expr_eq(ctx.ir, v, r, true) {
                            inherit_src(ctx.ir, n, s);
                            i += 1;
                            changed = true;
                            continue;
                        }
                    }
                }
            }
            new.push(s);
            i += 1;
        }
        *ctx.ir.block_mut(b) = new;
    }
    changed
}

// ---------------------------------------------------------------------------
// Shift constants
// ---------------------------------------------------------------------------

fn writes_local_deep(ir: &Ir, s: StmtId, l: LocalId) -> bool {
    reachable_from(ir, s).into_iter().any(|k| match &ir[k] {
        Stmt::Assign { target, .. } => as_local(ir, *target) == Some(l),
        Stmt::ForEach { elem, .. } | Stmt::IntRange { elem, .. } => *elem == l,
        Stmt::TryCatch {
            catch_local,
            extra_catches,
            ..
        } => *catch_local == Some(l) || extra_catches.iter().any(|(x, _)| *x == l),
        _ => false,
    })
}

/// Replace temp shift amounts by the constants they hold
/// (`IRShiftConstantOptimizer`).
pub fn shift_constant_optimizer(ctx: &mut PassCtx) -> bool {
    let mut changed = false;
    let mut blocks = Vec::new();
    walk_blocks(ctx.ir, |_, b| blocks.push(b));
    for b in blocks {
        let mut consts: HashMap<LocalId, ExprId> = HashMap::new();
        let list = ctx.ir.block(b).to_vec();
        for s in list {
            if !consts.is_empty() {
                // Only the operands crashlink visited: assignment values,
                // returns, conditions and switch scrutinees.
                let slot_range = match &ctx.ir[s] {
                    Stmt::Assign { .. } => 1..2,
                    Stmt::Return { .. } | Stmt::Conditional { .. } | Stmt::Switch { .. } => 0..1,
                    _ => 0..0,
                };
                for slot in slot_range {
                    let Some(e) = stmt_expr(&ctx.ir[s], slot) else {
                        continue;
                    };
                    let mut touched = false;
                    let n = rewrite_expr(ctx.ir, e, &mut |ir, x| {
                        if let Expr::Arithmetic {
                            op: ArithOp::Shl | ArithOp::SShr | ArithOp::UShr,
                            right,
                            ..
                        } = ir[x]
                        {
                            if let Some(l) = as_local(ir, right) {
                                if let Some(&c) = consts.get(&l) {
                                    let c = clone_expr(ir, c);
                                    if let Expr::Arithmetic { right, .. } = &mut ir.exprs[x.0 as usize] {
                                        *right = c;
                                    }
                                    touched = true;
                                }
                            }
                        }
                        None
                    });
                    debug_assert_eq!(n, e);
                    changed |= touched;
                }
            }
            if let Some((l, v)) = assign_local_target(ctx.ir, s) {
                consts.remove(&l);
                if is_temp(ctx.ir, l)
                    && matches!(
                        ctx.ir[v],
                        Expr::Const {
                            value: Const::Int(_)
                        }
                    )
                {
                    consts.insert(l, v);
                }
            } else if !consts.is_empty() && !ctx.ir.child_stmts(s).is_empty() {
                let keys: Vec<LocalId> = consts.keys().copied().collect();
                for k in keys {
                    if writes_local_deep(ctx.ir, s, k) {
                        consts.remove(&k);
                    }
                }
            }
        }
    }
    changed
}
