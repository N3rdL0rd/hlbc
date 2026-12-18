//! Structural cleanup passes: block/else flattening, guard clauses, loop-tail
//! `continue` folding, dead code after terminators.

use super::util::*;
use super::PassCtx;
use crate::ir::*;

use std::mem::take;

/// Merge nested `Block` statements into their parent block
/// (`IRBlockFlattener`). Children are flattened before their parent.
pub fn block_flattener(ctx: &mut PassCtx) -> bool {
    let mut changed = false;
    walk_stmts_post(ctx.ir, |ir, id| {
        let Stmt::Block(list) = &ir[id] else { return };
        if !list.iter().any(|&s| matches!(ir[s], Stmt::Block(_))) {
            return;
        }
        let old = take(ir.block_mut(id));
        let mut new = Vec::with_capacity(old.len());
        for s in old {
            match &ir[s] {
                Stmt::Block(inner) => new.extend_from_slice(inner),
                _ => new.push(s),
            }
        }
        *ir.block_mut(id) = new;
        changed = true;
    });
    changed
}

fn terminates(ir: &Ir, b: StmtId) -> bool {
    stmts_of(ir, b).last().is_some_and(|&s| is_terminator(ir, s))
}

/// Whether every path through `b` ends in return/throw/break/continue.
pub fn always_terminates(ir: &Ir, b: StmtId) -> bool {
    let Some(&last) = stmts_of(ir, b).last() else {
        return false;
    };
    if is_terminator(ir, last) {
        return true;
    }
    match &ir[last] {
        Stmt::Block(_) => always_terminates(ir, last),
        Stmt::Conditional {
            then_blk, else_blk, ..
        } => always_terminates(ir, *then_blk) && always_terminates(ir, *else_blk),
        _ => false,
    }
}

/// Number of parents referencing each block that is a child of a statement.
fn block_refs(ir: &Ir) -> Vec<u32> {
    let mut refs = vec![0u32; ir.stmts.len()];
    for s in reachable_stmts(ir) {
        if let Stmt::Block(list) = &ir[s] {
            for &c in list {
                for k in ir.child_stmts(c) {
                    if matches!(ir[k], Stmt::Block(_)) {
                        refs[k.0 as usize] += 1;
                    }
                }
            }
        }
    }
    refs
}

/// Swap the branches of `if (c) { A } else { ...; exit }` so the terminating
/// one comes first, inverting the condition. False if it cannot be inverted.
fn invert_into_guard(ctx: &mut PassCtx, s: StmtId) -> bool {
    let Stmt::Conditional { cond, .. } = ctx.ir[s] else {
        return false;
    };
    let new_cond = if matches!(ctx.ir[cond], Expr::Bool { .. }) {
        let (code, tt) = (ctx.code, ctx.tt);
        let float = |ir: &Ir, e: ExprId| is_float_ty(code, expr_type(code, &tt, ir, e));
        if !ctx.ir.invert_cond(cond, &float) {
            return false;
        }
        cond
    } else {
        ctx.ir.wrap_not(cond)
    };
    if let Stmt::Conditional {
        cond,
        then_blk,
        else_blk,
    } = &mut ctx.ir.stmts[s.0 as usize]
    {
        *cond = new_cond;
        std::mem::swap(then_blk, else_blk);
    }
    true
}

fn else_flatten(ctx: &mut PassCtx, make_guards: bool) -> bool {
    let refs = block_refs(ctx.ir);
    let mut changed = false;
    let mut blocks = Vec::new();
    walk_blocks(ctx.ir, |_, id| blocks.push(id));
    // `walk_blocks` cannot borrow `ctx` mutably (inversion needs it), so the
    // block list is collected first; statements spliced in by this pass are
    // blocks' members, never new blocks, so the list stays complete.
    for b in blocks {
        let stmts = stmts_of(ctx.ir, b);
        if !stmts.iter().any(|&s| {
            matches!(ctx.ir[s], Stmt::Conditional { then_blk, else_blk, .. }
                if !block_empty(ctx.ir, then_blk) && !block_empty(ctx.ir, else_blk))
        }) {
            continue;
        }
        let old = take(ctx.ir.block_mut(b));
        let mut new = Vec::with_capacity(old.len());
        for s in old {
            new.push(s);
            let Stmt::Conditional {
                then_blk, else_blk, ..
            } = ctx.ir[s]
            else {
                continue;
            };
            if block_empty(ctx.ir, then_blk) || block_empty(ctx.ir, else_blk) {
                continue;
            }
            if make_guards
                && stmts_of(ctx.ir, else_blk).len() == 1
                && terminates(ctx.ir, else_blk)
                && !always_terminates(ctx.ir, then_blk)
                && refs[then_blk.0 as usize] <= 1
                && {
                    let exit = first_op(ctx.ir, else_blk);
                    let body = first_op(ctx.ir, then_blk);
                    match (exit, body) {
                        (Some(e), Some(b)) => e < b,
                        _ => true,
                    }
                }
                && !invert_into_guard(ctx, s)
            {
                continue;
            }
            // Re-read: inversion may have swapped the arms.
            let Stmt::Conditional {
                then_blk, else_blk, ..
            } = ctx.ir[s]
            else {
                continue;
            };
            if terminates(ctx.ir, then_blk) && refs[else_blk.0 as usize] <= 1 {
                new.extend_from_slice(stmts_of(ctx.ir, else_blk));
                let empty = ctx.ir.empty_block();
                if let Stmt::Conditional { else_blk, .. } = &mut ctx.ir.stmts[s.0 as usize] {
                    *else_blk = empty;
                }
                changed = true;
            } else if make_guards {
                // The branches may have been swapped without a splice.
                changed = true;
            }
        }
        *ctx.ir.block_mut(b) = new;
    }
    changed
}

/// `if (c) { ...; return } else { A }` -> `if (c) { ...; return } A`
/// (`IRElseFlattener`).
pub fn else_flattener(ctx: &mut PassCtx) -> bool {
    else_flatten(ctx, false)
}

/// Like [`else_flattener`], additionally turning
/// `if (c) { A } else { return; } B` into `if (!c) { return; } A B` when the
/// bytecode lays the exit out before `A` (`IRGuardClauseNormalizer`).
pub fn guard_clause_normalizer(ctx: &mut PassCtx) -> bool {
    else_flatten(ctx, true)
}

/// Un-invert `if (a >= b) {}` with both arms empty back to `if (a < b) {}`
/// (`IREmptyConditionalNormalizer`).
pub fn empty_conditional_normalizer(ctx: &mut PassCtx) -> bool {
    let (code, tt) = (ctx.code, ctx.tt);
    let float = |ir: &Ir, e: ExprId| is_float_ty(code, expr_type(code, &tt, ir, e));
    let mut changed = false;
    for s in reachable_stmts(ctx.ir) {
        let Stmt::Conditional {
            cond,
            then_blk,
            else_blk,
        } = ctx.ir[s]
        else {
            continue;
        };
        if !(block_empty(ctx.ir, then_blk) && block_empty(ctx.ir, else_blk)) {
            continue;
        }
        let Expr::Bool { op, .. } = ctx.ir[cond] else {
            continue;
        };
        use BoolOp::*;
        if matches!(op, Lt | Lte | Gt | Gte | Eq | Neq) && ctx.ir.invert_cond(cond, &float) {
            changed = true;
        }
    }
    changed
}

/// Drop `x = x` (also through round-trip casts to the local's own type)
/// (`IRSelfAssignOptimizer`).
pub fn self_assign_optimizer(ctx: &mut PassCtx) -> bool {
    let mut changed = false;
    walk_blocks(ctx.ir, |ir, b| {
        let list = stmts_of(ir, b);
        let redundant = |s: StmtId| -> bool {
            let Some((t, v)) = assign_local_target(ir, s) else {
                return false;
            };
            if let Expr::Cast { target_ty, .. } = &ir[v] {
                if *target_ty != ir[t].ty {
                    return false;
                }
            }
            as_local(ir, strip_casts(ir, v)) == Some(t)
        };
        if list.iter().any(|&s| redundant(s)) {
            let kept: Vec<StmtId> = list.iter().copied().filter(|&s| !redundant(s)).collect();
            *ir.block_mut(b) = kept;
            changed = true;
        }
    });
    changed
}

/// Remove a trailing `else { continue; }` of a loop body
/// (`IRRedundantContinueEliminator`).
pub fn redundant_continue_eliminator(ctx: &mut PassCtx) -> bool {
    let mut tail = Visited::default();
    let mut changed = false;
    walk_stmts(ctx.ir, |ir, id| {
        match &ir[id] {
            Stmt::While { body, .. } | Stmt::PrimitiveLoop { body, .. } => {
                tail.insert(body.0 as usize);
            }
            Stmt::Block(list) if tail.contains(id.0 as usize) => {
                let Some(&last) = list.last() else { return };
                let Stmt::Conditional {
                    then_blk, else_blk, ..
                } = ir[last]
                else {
                    return;
                };
                let non_ret: Vec<StmtId> = stmts_of(ir, else_blk)
                    .iter()
                    .copied()
                    .filter(|&s| !matches!(ir[s], Stmt::Return { .. }))
                    .collect();
                if non_ret.len() == 1 && matches!(ir[non_ret[0]], Stmt::Continue { .. }) {
                    let empty = ir.empty_block();
                    if let Stmt::Conditional { else_blk, .. } = &mut ir.stmts[last.0 as usize] {
                        *else_blk = empty;
                    }
                    changed = true;
                } else {
                    tail.insert(else_blk.0 as usize);
                }
                tail.insert(then_blk.0 as usize);
            }
            _ => {}
        }
    });
    changed
}

fn ends_in_synthetic_continue(ir: &Ir, b: StmtId) -> bool {
    stmts_of(ir, b)
        .last()
        .is_some_and(|&s| matches!(ir[s], Stmt::Continue { synthetic: true }))
}

fn falls_through(ir: &Ir, b: StmtId) -> bool {
    let Some(&last) = stmts_of(ir, b).last() else {
        return true;
    };
    if is_terminator(ir, last) {
        return false;
    }
    match &ir[last] {
        Stmt::Block(_) => falls_through(ir, last),
        Stmt::Conditional {
            then_blk, else_blk, ..
        } => falls_through(ir, *then_blk) || falls_through(ir, *else_blk),
        _ => true,
    }
}

/// Tidy the lifter's synthetic `continue`s in the tail positions of a loop
/// body: a trailing one is dropped and code following an always-continuing arm
/// moves into the other arm. Returns whether anything changed.
pub fn fold_loop_tail(ir: &mut Ir, block: StmtId) -> bool {
    let mut changed = false;
    while ends_in_synthetic_continue(ir, block) {
        ir.block_mut(block).pop();
        changed = true;
    }
    let mut i = 0;
    while i < ir.block(block).len() {
        let s = ir.block(block)[i];
        i += 1;
        if i == ir.block(block).len() {
            break;
        }
        let Stmt::Conditional {
            then_blk, else_blk, ..
        } = ir[s]
        else {
            continue;
        };
        let t = ends_in_synthetic_continue(ir, then_blk);
        let f = ends_in_synthetic_continue(ir, else_blk);
        if t == f {
            continue;
        }
        let other = if t { else_blk } else { then_blk };
        if !falls_through(ir, other) {
            continue;
        }
        let rest = ir.block_mut(block).split_off(i);
        ir.block_mut(other).extend(rest);
        changed = true;
        break;
    }
    let Some(&last) = ir.block(block).last() else {
        return changed;
    };
    match ir[last].clone() {
        Stmt::Conditional {
            then_blk, else_blk, ..
        } => {
            changed |= fold_loop_tail(ir, then_blk);
            changed |= fold_loop_tail(ir, else_blk);
        }
        Stmt::Switch { cases, default, .. } => {
            for (_, b) in cases {
                changed |= fold_loop_tail(ir, b);
            }
            changed |= fold_loop_tail(ir, default);
        }
        _ => {}
    }
    changed
}

/// Apply [`fold_loop_tail`] to every loop body (`IRLoopTailContinueFolder`).
pub fn loop_tail_continue_folder(ctx: &mut PassCtx) -> bool {
    let mut changed = false;
    walk_stmts(ctx.ir, |ir, id| {
        let body = match ir[id] {
            Stmt::While { body, .. }
            | Stmt::PrimitiveLoop { body, .. }
            | Stmt::ForEach { body, .. }
            | Stmt::IntRange { body, .. } => body,
            _ => return,
        };
        if matches!(ir[body], Stmt::Block(_)) {
            changed |= fold_loop_tail(ir, body);
        }
    });
    changed
}

/// `void_local = f()` becomes the bare call (`IRVoidAssignOptimizer`).
pub fn void_assign_optimizer(ctx: &mut PassCtx) -> bool {
    let mut changed = false;
    for s in reachable_stmts(ctx.ir) {
        if let Some((l, v)) = assign_local_target(ctx.ir, s) {
            if matches!(ctx.code[ctx.ir[l].ty], hlbc::types::Type::Void) {
                ctx.ir.stmts[s.0 as usize] = Stmt::Expr { expr: v };
                changed = true;
            }
        }
    }
    changed
}

fn is_infinite_cond(ir: &Ir, cond: ExprId) -> bool {
    match &ir[cond] {
        Expr::Bool {
            op: BoolOp::True, ..
        } => true,
        Expr::Bool {
            op: BoolOp::IsTrue,
            left: Some(l),
            ..
        } => bool_const(ir, *l) == Some(true),
        _ => false,
    }
}

fn body_has_break(ir: &Ir, b: StmtId) -> bool {
    let mut seen = Visited::default();
    let mut stack = vec![b];
    while let Some(id) = stack.pop() {
        if !seen.insert(id.0 as usize) {
            continue;
        }
        if matches!(ir[id], Stmt::Break) {
            return true;
        }
        stack.extend(ir.child_stmts(id));
    }
    false
}

/// Remove statements after a terminator in the same block, and constants
/// evaluated for nothing (`IRDeadCodeEliminator`). Code after a `while (true)`
/// without any `break` is unreachable as well.
pub fn dead_code_eliminator(ctx: &mut PassCtx) -> bool {
    let mut changed = false;
    walk_blocks(ctx.ir, |ir, b| {
        let list = ir.block(b);
        let mut cut = None;
        let mut has_const = false;
        for (i, &s) in list.iter().enumerate() {
            match &ir[s] {
                Stmt::Expr { expr } if matches!(ir[*expr], Expr::Const { .. }) => has_const = true,
                Stmt::Return { .. } | Stmt::Break | Stmt::Continue { .. } | Stmt::Throw { .. } => {
                    cut = Some(i + 1);
                    break;
                }
                Stmt::While { cond, body, .. }
                    if is_infinite_cond(ir, *cond) && !body_has_break(ir, *body) =>
                {
                    cut = Some(i + 1);
                    break;
                }
                _ => {}
            }
        }
        if cut.is_none() && !has_const {
            return;
        }
        let end = cut.unwrap_or(list.len());
        let kept: Vec<StmtId> = list[..end]
            .iter()
            .copied()
            .filter(|&s| {
                !matches!(&ir[s], Stmt::Expr { expr } if matches!(ir[*expr], Expr::Const { .. }))
            })
            .collect();
        if kept.len() != list.len() {
            *ir.block_mut(b) = kept;
            changed = true;
        }
    });
    changed
}

/// Hoist the common statement suffix of both arms of a conditional behind it
/// (`IRCommonBlockMerger`). Not part of the default pipeline (crashlink does
/// not schedule it either).
pub fn common_block_merger(ctx: &mut PassCtx) -> bool {
    let mut changed = false;
    walk_blocks(ctx.ir, |ir, b| {
        let old = take(ir.block_mut(b));
        let mut new = Vec::with_capacity(old.len());
        for s in old {
            new.push(s);
            let Stmt::Conditional {
                then_blk, else_blk, ..
            } = ir[s]
            else {
                continue;
            };
            let (t, f) = (stmts_of(ir, then_blk), stmts_of(ir, else_blk));
            if f.is_empty() {
                continue;
            }
            let (mut ti, mut fi) = (t.len(), f.len());
            while ti > 0 && fi > 0 && stmt_eq(ir, t[ti - 1], f[fi - 1], false) {
                ti -= 1;
                fi -= 1;
            }
            let suffix: Vec<StmtId> = t[ti..].to_vec();
            if suffix.is_empty() {
                continue;
            }
            ir.block_mut(then_blk).truncate(ti);
            ir.block_mut(else_blk).truncate(fi);
            new.extend(suffix);
            changed = true;
        }
        *ir.block_mut(b) = new;
    });
    changed
}
