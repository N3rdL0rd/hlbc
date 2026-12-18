//! Boolean / conditional recovery: bool materialization, short-circuit
//! values, ternaries and `??`, guard merging.

use std::mem::take;

use hlbc::opcodes::Opcode;
use hlbc::types::Type;

use super::util::*;
use super::PassCtx;
use crate::ir::*;

fn new_stmt(ir: &mut Ir, stmt: Stmt, from: StmtId) -> StmtId {
    let id = ir.push_stmt(stmt);
    inherit_src(ir, id, from);
    id
}

fn single(ir: &Ir, b: StmtId) -> Option<StmtId> {
    match stmts_of(ir, b) {
        [s] => Some(*s),
        _ => None,
    }
}

fn is_var_name(ir: &Ir, l: LocalId) -> bool {
    ir[l]
        .name
        .strip_prefix("var")
        .is_some_and(|r| !r.is_empty() && r.bytes().all(|b| b.is_ascii_digit()))
}

// ---------------------------------------------------------------------------
// Bool materialization
// ---------------------------------------------------------------------------

fn negated_operand(ir: &Ir, e: ExprId) -> Option<ExprId> {
    match &ir[e] {
        Expr::Not { expr } => Some(*expr),
        Expr::Bool {
            op: BoolOp::IsFalse | BoolOp::Not,
            left: Some(l),
            ..
        } => Some(*l),
        _ => None,
    }
}

fn strip_istrue(ir: &Ir, mut e: ExprId) -> ExprId {
    while let Expr::Bool {
        op: BoolOp::IsTrue,
        left: Some(l),
        ..
    } = &ir[e]
    {
        e = *l;
    }
    e
}

fn unwrap_double_not(ir: &Ir, e: ExprId) -> ExprId {
    let Some(inner) = negated_operand(ir, strip_istrue(ir, e)) else {
        return e;
    };
    let Some(inner2) = negated_operand(ir, strip_istrue(ir, inner)) else {
        return e;
    };
    unwrap_double_not(ir, inner2)
}

/// `(local, constant)` of a block that is a single `local = true/false`.
fn branch_bool_assign(ir: &Ir, b: StmtId) -> Option<(LocalId, ExprId, bool)> {
    let s = single(ir, b)?;
    let (l, v) = assign_local_target(ir, s)?;
    Some((l, v, bool_const(ir, v)?))
}

/// `if (c) { t = true } else { t = false }` -> `t = c` (negated for the
/// reversed pair), and double negations unwrapped (`IRBoolMaterializationCollapser`).
pub fn bool_materialization_collapser(ctx: &mut PassCtx) -> bool {
    let mut changed = false;
    let mut blocks = Vec::new();
    walk_blocks(ctx.ir, |_, b| blocks.push(b));
    for b in blocks {
        let list = ctx.ir.block(b).to_vec();
        for (idx, &s) in list.iter().enumerate() {
            // Double negation.
            let slot = match &ctx.ir[s] {
                Stmt::Assign { .. } => Some(1),
                Stmt::Conditional { .. } | Stmt::While { .. } | Stmt::Return { value: Some(_) } => Some(0),
                _ => None,
            };
            if let Some(slot) = slot {
                if let Some(e) = stmt_expr(&ctx.ir[s], slot) {
                    let n = unwrap_double_not(ctx.ir, e);
                    if n != e {
                        *stmt_expr_mut(&mut ctx.ir.stmts[s.0 as usize], slot).unwrap() = n;
                        changed = true;
                    }
                }
            }
            let Stmt::Conditional {
                cond,
                then_blk,
                else_blk,
            } = ctx.ir[s]
            else {
                continue;
            };
            let (Some(ta), Some(fa)) = (
                branch_bool_assign(ctx.ir, then_blk),
                branch_bool_assign(ctx.ir, else_blk),
            ) else {
                continue;
            };
            if ta.0 != fa.0 || ta.2 == fa.2 {
                continue;
            }
            let target = ta.0;
            // A named `varN` keeps its branches unless it is returned right after.
            let returned_next = list.get(idx + 1).is_some_and(|&n| {
                matches!(&ctx.ir[n], Stmt::Return { value: Some(v) } if as_local(ctx.ir, *v) == Some(target))
            });
            if is_var_name(ctx.ir, target) && ctx.is_named(target) && !returned_next {
                continue;
            }
            let value = if ta.2 { cond } else { ctx.negate(cond) };
            let target_expr = match &ctx.ir[single(ctx.ir, then_blk).unwrap()] {
                Stmt::Assign { target, .. } => *target,
                _ => unreachable!(),
            };
            ctx.ir.stmts[s.0 as usize] = Stmt::Assign {
                target: target_expr,
                value,
            };
            changed = true;
        }
    }
    changed
}

// ---------------------------------------------------------------------------
// Short-circuit values
// ---------------------------------------------------------------------------

fn is_bool_typed(ctx: &PassCtx, e: ExprId) -> bool {
    matches!(ctx.code[ctx.ty(e)], Type::Bool)
}

/// `cond ? const : value` (or `cond ? value : const`) as `&&` / `||`.
fn combine(ctx: &mut PassCtx, cond: ExprId, const_on_true: bool, k: bool, value: ExprId) -> ExprId {
    let mut left = as_bool_expr(ctx.ir, cond);
    if const_on_true != k {
        left = ctx.negate(left);
    }
    let right = as_bool_expr(ctx.ir, value);
    let op = if k { BoolOp::Or } else { BoolOp::And };
    mk_bool(ctx.ir, op, Some(left), Some(right))
}

fn const_after(ir: &Ir, const_part: StmtId, value_part: StmtId) -> bool {
    match (first_op(ir, const_part), first_op(ir, value_part)) {
        (Some(c), Some(v)) => c > v,
        _ => false,
    }
}

/// (constant, value) of a (constant arm, value arm) pair of the same kind.
fn value_arm(ctx: &PassCtx, stmt: StmtId, const_arm: StmtId) -> Option<(bool, ExprId)> {
    let ir = &*ctx.ir;
    let (k, value) = match (&ir[const_arm], &ir[stmt]) {
        (Stmt::Return { value: cv }, Stmt::Return { value: Some(v) }) => (bool_const(ir, (*cv)?)?, *v),
        (Stmt::Assign { target: ct, value: cv }, Stmt::Assign { target: t, value: v }) => {
            let (a, b) = (as_local(ir, *ct)?, as_local(ir, *t)?);
            if a != b {
                return None;
            }
            (bool_const(ir, *cv)?, *v)
        }
        _ => return None,
    };
    if bool_const(ir, value).is_some() || !is_bool_typed(ctx, value) {
        return None;
    }
    Some((k, value))
}

fn short_circuit_rewrite(ctx: &mut PassCtx, stmts: &[StmtId], i: usize) -> Option<(Stmt, usize)> {
    let s = stmts[i];
    let Stmt::Conditional {
        cond,
        then_blk,
        else_blk,
    } = ctx.ir[s]
    else {
        return None;
    };
    let t = single(ctx.ir, then_blk)?;
    let f = single(ctx.ir, else_blk);
    let nxt = stmts.get(i + 1).copied();
    for (const_on_true, const_arm, value_arm_s, const_block, value_block) in [
        (true, Some(t), f, then_blk, else_blk),
        (false, f, Some(t), else_blk, then_blk),
    ] {
        let (Some(const_arm), Some(value_arm_s)) = (const_arm, value_arm_s) else {
            continue;
        };
        if !const_after(ctx.ir, const_block, value_block) {
            continue;
        }
        if let Some((k, value)) = value_arm(ctx, value_arm_s, const_arm) {
            let combined = combine(ctx, cond, const_on_true, k, value);
            return Some(match ctx.ir[value_arm_s].clone() {
                Stmt::Return { .. } => (Stmt::Return { value: Some(combined) }, 1),
                Stmt::Assign { target, .. } => (
                    Stmt::Assign {
                        target,
                        value: combined,
                    },
                    1,
                ),
                _ => unreachable!(),
            });
        }
        // `if (c) { v = b; } else { return K; } return v;`
        if let (
            Stmt::Return { value: Some(cv) },
            Some((vl, ve)),
            Some(n),
        ) = (
            &ctx.ir[const_arm],
            assign_local_target(ctx.ir, value_arm_s),
            nxt,
        ) {
            if let Stmt::Return { value: Some(rv) } = ctx.ir[n] {
                if as_local(ctx.ir, rv) == Some(vl) && is_bool_typed(ctx, ve) {
                    if let Some(k) = bool_const(ctx.ir, *cv) {
                        let target = match ctx.ir[value_arm_s] {
                            Stmt::Assign { target, .. } => target,
                            _ => unreachable!(),
                        };
                        let combined = combine(ctx, cond, const_on_true, k, ve);
                        return Some((
                            Stmt::Assign {
                                target,
                                value: combined,
                            },
                            1,
                        ));
                    }
                }
            }
        }
    }
    // Flattened: `if (c) { return K; } return b;` or `... v = b; return v;`
    if let Stmt::Return { value: Some(cv) } = ctx.ir[t] {
        if let (Some(k), true, Some(n)) = (bool_const(ctx.ir, cv), block_empty(ctx.ir, else_blk), nxt) {
            let after = stmts.get(i + 2).copied();
            let (value, rebuilt) = match ctx.ir[n].clone() {
                Stmt::Return { value: Some(v) } => (v, None),
                Stmt::Assign { target, value } => {
                    let (Some(tl), Some(a)) = (as_local(ctx.ir, target), after) else {
                        return None;
                    };
                    match ctx.ir[a] {
                        Stmt::Return { value: Some(rv) } if as_local(ctx.ir, rv) == Some(tl) => {
                            (value, Some(target))
                        }
                        _ => return None,
                    }
                }
                _ => return None,
            };
            if bool_const(ctx.ir, value).is_some() || !is_bool_typed(ctx, value) {
                return None;
            }
            if !const_after(ctx.ir, then_blk, n) {
                return None;
            }
            let combined = combine(ctx, cond, true, k, value);
            return Some(match rebuilt {
                None => (Stmt::Return { value: Some(combined) }, 2),
                Some(target) => (
                    Stmt::Assign {
                        target,
                        value: combined,
                    },
                    2,
                ),
            });
        }
    }
    None
}

/// `if (a) { v = b } else { v = false }` -> `v = a && b` and the `||` /
/// `return` forms (`IRShortCircuitValueRecovery`). Only fires when the
/// constant arm is laid out after the value arm in the bytecode.
pub fn short_circuit_value_recovery(ctx: &mut PassCtx) -> bool {
    let mut changed = false;
    let mut blocks = Vec::new();
    walk_blocks(ctx.ir, |_, b| blocks.push(b));
    for b in blocks {
        let stmts = ctx.ir.block(b).to_vec();
        if !stmts
            .iter()
            .any(|&s| matches!(ctx.ir[s], Stmt::Conditional { .. }))
        {
            continue;
        }
        let mut out = Vec::with_capacity(stmts.len());
        let mut i = 0;
        let mut local_change = false;
        while i < stmts.len() {
            let s = stmts[i];
            let rewritten = if matches!(ctx.ir[s], Stmt::Conditional { .. }) {
                short_circuit_rewrite(ctx, &stmts, i)
            } else {
                None
            };
            match rewritten {
                Some((stmt, span)) => {
                    let id = new_stmt(ctx.ir, stmt, s);
                    out.push(id);
                    i += span;
                    local_change = true;
                }
                None => {
                    out.push(s);
                    i += 1;
                }
            }
        }
        if local_change {
            *ctx.ir.block_mut(b) = out;
            changed = true;
        }
    }
    changed
}

// ---------------------------------------------------------------------------
// Ternary / null-coalesce recovery
// ---------------------------------------------------------------------------

fn safe_arm(ctx: &PassCtx, e: ExprId) -> bool {
    !ctx.has_effects(e)
}

fn same_value(ir: &Ir, a: ExprId, b: ExprId) -> bool {
    match (as_local(ir, a), as_local(ir, b)) {
        (Some(x), Some(y)) => x == y,
        _ => expr_eq(ir, a, b, false),
    }
}

/// `cond ? a : b`, collapsing the redundant boolean forms.
fn make_ternary(ctx: &mut PassCtx, cond: ExprId, then_e: ExprId, else_e: ExprId, ty: hlbc::types::RefType) -> ExprId {
    if let (Some(t), Some(f)) = (bool_const(ctx.ir, then_e), bool_const(ctx.ir, else_e)) {
        if t != f {
            return if t { cond } else { ctx.negate(cond) };
        }
    }
    ctx.ir.push_expr(Expr::Ternary {
        cond,
        then_expr: then_e,
        else_expr: else_e,
        result_ty: ty,
    })
}

fn copies_into(ctx: &PassCtx, s: StmtId, target: LocalId) -> bool {
    match ctx.ir.stmt_src_op(s) {
        Some(op) => matches!(
            ctx.func.ops.get(op as usize),
            Some(Opcode::Mov { dst, .. }) if dst.0 == ctx.ir[target].reg
        ),
        None => match &ctx.ir[s] {
            Stmt::Assign { value, .. } => matches!(ctx.ir[*value], Expr::Local { .. }),
            _ => false,
        },
    }
}

fn unwrap_value(ir: &Ir, e: ExprId) -> ExprId {
    strip_casts(ir, e)
}

fn try_fallthrough_ternary(ctx: &mut PassCtx, cond_stmt: StmtId, fall: StmtId) -> Option<Stmt> {
    let Stmt::Conditional {
        cond,
        then_blk,
        else_blk,
    } = ctx.ir[cond_stmt]
    else {
        return None;
    };
    if !block_empty(ctx.ir, else_blk) {
        return None;
    }
    let in_branch = single(ctx.ir, then_blk)?;
    match (ctx.ir[in_branch].clone(), ctx.ir[fall].clone()) {
        (Stmt::Return { value: Some(a) }, Stmt::Return { value: Some(b) }) => {
            if !(safe_arm(ctx, a) && safe_arm(ctx, b)) {
                return None;
            }
            if bool_const(ctx.ir, a).is_some() && bool_const(ctx.ir, b).is_some() {
                return None;
            }
            let ty = ctx.ty(a);
            let e = make_ternary(ctx, cond, a, b, ty);
            Some(Stmt::Return { value: Some(e) })
        }
        (Stmt::Assign { target: t1, value: a }, Stmt::Assign { target: t2, value: b }) => {
            let (l1, l2) = (as_local(ctx.ir, t1)?, as_local(ctx.ir, t2)?);
            if l1 != l2 || !(safe_arm(ctx, a) && safe_arm(ctx, b)) {
                return None;
            }
            let ty = ctx.ir[l1].ty;
            let e = make_ternary(ctx, cond, a, b, ty);
            Some(Stmt::Assign {
                target: t1,
                value: e,
            })
        }
        _ => None,
    }
}

fn try_conditional_return_temp(ctx: &mut PassCtx, s: StmtId, following: StmtId) -> Option<Stmt> {
    let Stmt::Conditional {
        cond,
        then_blk,
        else_blk,
    } = ctx.ir[s]
    else {
        return None;
    };
    let Stmt::Return { value: Some(fv) } = ctx.ir[following] else {
        return None;
    };
    let (t, f) = (single(ctx.ir, then_blk)?, single(ctx.ir, else_blk)?);
    let (assign, ret, assign_true) = match (&ctx.ir[t], &ctx.ir[f]) {
        (Stmt::Assign { .. }, Stmt::Return { .. }) => (t, f, true),
        (Stmt::Return { .. }, Stmt::Assign { .. }) => (f, t, false),
        _ => return None,
    };
    let Stmt::Return { value: Some(rv) } = ctx.ir[ret] else {
        return None;
    };
    let (tl, av) = assign_local_target(ctx.ir, assign)?;
    if !is_temp(ctx.ir, tl) || as_local(ctx.ir, fv) != Some(tl) {
        return None;
    }
    if !(safe_arm(ctx, av) && safe_arm(ctx, rv)) {
        return None;
    }
    let (then_e, else_e) = if assign_true { (av, rv) } else { (rv, av) };
    let ty = ctx.ty(then_e);
    let e = make_ternary(ctx, cond, then_e, else_e, ty);
    Some(Stmt::Return { value: Some(e) })
}

fn try_null_coalesce(ctx: &mut PassCtx, cond_stmt: StmtId, fall: StmtId) -> Option<Stmt> {
    let Stmt::Conditional {
        cond,
        then_blk,
        else_blk,
    } = ctx.ir[cond_stmt]
    else {
        return None;
    };
    let Expr::Bool {
        op: BoolOp::IsNotNull,
        left: Some(value),
        ..
    } = ctx.ir[cond]
    else {
        return None;
    };
    let in_branch = single(ctx.ir, then_blk)?;
    if !block_empty(ctx.ir, else_blk) {
        return None;
    }
    match (ctx.ir[in_branch].clone(), ctx.ir[fall].clone()) {
        (Stmt::Return { value: Some(a) }, Stmt::Return { value: Some(b) }) => {
            if !same_value(ctx.ir, unwrap_value(ctx.ir, a), unwrap_value(ctx.ir, value)) {
                return None;
            }
            if !(safe_arm(ctx, value) && safe_arm(ctx, b)) {
                return None;
            }
            let ty = ctx.ty(a);
            let e = ctx.ir.push_expr(Expr::NullCoalesce {
                value: a,
                default: b,
                result_ty: ty,
            });
            Some(Stmt::Return { value: Some(e) })
        }
        (Stmt::Assign { target: t1, value: a }, Stmt::Assign { target: t2, value: b }) => {
            if !same_value(ctx.ir, t1, t2) {
                return None;
            }
            let tl = as_local(ctx.ir, t2)?;
            if !same_value(ctx.ir, unwrap_value(ctx.ir, a), unwrap_value(ctx.ir, value)) {
                return None;
            }
            if !(safe_arm(ctx, value) && safe_arm(ctx, b)) {
                return None;
            }
            let ty = ctx.ir[tl].ty;
            let e = ctx.ir.push_expr(Expr::NullCoalesce {
                value,
                default: b,
                result_ty: ty,
            });
            Some(Stmt::Assign {
                target: t2,
                value: e,
            })
        }
        _ => None,
    }
}

fn try_null_coalesce_else(ctx: &mut PassCtx, cond_stmt: StmtId) -> Option<Stmt> {
    let Stmt::Conditional {
        cond,
        then_blk,
        else_blk,
    } = ctx.ir[cond_stmt]
    else {
        return None;
    };
    let Expr::Bool {
        op: BoolOp::IsNotNull,
        left: Some(value),
        ..
    } = ctx.ir[cond]
    else {
        return None;
    };
    let (a, b) = (single(ctx.ir, then_blk)?, single(ctx.ir, else_blk)?);
    let (Stmt::Assign { target: t1, value: v1 }, Stmt::Assign { target: t2, value: v2 }) =
        (ctx.ir[a].clone(), ctx.ir[b].clone())
    else {
        return None;
    };
    let tl = as_local(ctx.ir, t2)?;
    if !same_value(ctx.ir, t1, t2) || !same_value(ctx.ir, v1, value) || !safe_arm(ctx, value) {
        return None;
    }
    let ty = ctx.ir[tl].ty;
    let e = ctx.ir.push_expr(Expr::NullCoalesce {
        value,
        default: v2,
        result_ty: ty,
    });
    Some(Stmt::Assign {
        target: t2,
        value: e,
    })
}

fn try_recover(ctx: &mut PassCtx, s: StmtId) -> Option<Stmt> {
    let Stmt::Conditional {
        cond,
        then_blk,
        else_blk,
    } = ctx.ir[s]
    else {
        return None;
    };
    let (t0, f0) = (single(ctx.ir, then_blk)?, single(ctx.ir, else_blk)?);
    let mut t = ctx.ir[t0].clone();
    let mut f = ctx.ir[f0].clone();
    let (mut t_checked, mut f_checked) = (false, false);
    if matches!(t, Stmt::Conditional { .. }) {
        if let Some(folded) = try_recover(ctx, t0) {
            t = folded;
            t_checked = true;
        }
    }
    if matches!(f, Stmt::Conditional { .. }) {
        if let Some(folded) = try_recover(ctx, f0) {
            f = folded;
            f_checked = true;
        }
    }
    match (&t, &f) {
        (Stmt::Return { value: Some(a) }, Stmt::Return { value: Some(b) }) => {
            if (t_checked || safe_arm(ctx, *a)) && (f_checked || safe_arm(ctx, *b)) {
                let ty = ctx.ty(*a);
                let e = make_ternary(ctx, cond, *a, *b, ty);
                Some(Stmt::Return { value: Some(e) })
            } else {
                None
            }
        }
        (Stmt::Assign { target: t1, value: a }, Stmt::Assign { target: t2, value: b }) => {
            let l1 = as_local(ctx.ir, *t1)?;
            if !same_value(ctx.ir, *t1, *t2) {
                return None;
            }
            if !((t_checked || safe_arm(ctx, *a)) && (f_checked || safe_arm(ctx, *b))) {
                return None;
            }
            if !(t_checked || f_checked) && copies_into(ctx, t0, l1) && copies_into(ctx, f0, l1) {
                return None;
            }
            let ty = ctx.ir[l1].ty;
            let e = make_ternary(ctx, cond, *a, *b, ty);
            Some(Stmt::Assign {
                target: *t1,
                value: e,
            })
        }
        _ => None,
    }
}

/// `if (c) { x = a } else { x = b }` -> `x = c ? a : b`, `?? ` forms and the
/// return variants (`IRTernaryRecovery`). Arms must be side-effect free.
pub fn ternary_recovery(ctx: &mut PassCtx) -> bool {
    let mut changed = false;
    let mut blocks = Vec::new();
    walk_blocks(ctx.ir, |_, b| blocks.push(b));
    for b in blocks {
        let stmts = ctx.ir.block(b).to_vec();
        if !stmts
            .iter()
            .any(|&s| matches!(ctx.ir[s], Stmt::Conditional { .. }))
        {
            continue;
        }
        let mut out = Vec::with_capacity(stmts.len());
        let mut i = 0;
        let mut local_change = false;
        while i < stmts.len() {
            let s = stmts[i];
            if !matches!(ctx.ir[s], Stmt::Conditional { .. }) {
                out.push(s);
                i += 1;
                continue;
            }
            let next = stmts.get(i + 1).copied();
            let mut done: Option<(Stmt, usize)> = None;
            if let Some(n) = next {
                if let Some(r) = try_null_coalesce(ctx, s, n) {
                    done = Some((r, 2));
                } else if let Some(r) = try_fallthrough_ternary(ctx, s, n) {
                    done = Some((r, 2));
                }
            }
            if done.is_none() {
                if let Some(r) = try_null_coalesce_else(ctx, s) {
                    done = Some((r, 1));
                }
            }
            if done.is_none() {
                if let Some(n) = next {
                    if let Some(r) = try_conditional_return_temp(ctx, s, n) {
                        done = Some((r, 2));
                    }
                }
            }
            if done.is_none() {
                if let Some(r) = try_recover(ctx, s) {
                    done = Some((r, 1));
                }
            }
            match done {
                Some((stmt, span)) => {
                    out.push(new_stmt(ctx.ir, stmt, s));
                    i += span;
                    local_change = true;
                }
                None => {
                    out.push(s);
                    i += 1;
                }
            }
        }
        if local_change {
            *ctx.ir.block_mut(b) = out;
            changed = true;
        }
    }
    changed
}

// ---------------------------------------------------------------------------
// Guard merging
// ---------------------------------------------------------------------------

fn origin_ops(ir: &Ir, list: &[StmtId]) -> Vec<u32> {
    let mut ops = Vec::new();
    for &s in list {
        for k in reachable_from(ir, s) {
            if let Some(op) = ir.stmt_src_op(k) {
                ops.push(op);
            }
        }
    }
    ops.sort_unstable();
    ops.dedup();
    ops
}

/// Two arms that read the same and come from the same bytecode: merging
/// `if (A) { T } else if (B) { T }` into `A || B` is only right when `T` is
/// one jump target reached twice, not two copies of `T`.
fn same_arm(ir: &Ir, a: &[StmtId], b: &[StmtId]) -> bool {
    if a == b {
        return true;
    }
    if !stmt_lists_eq(ir, a, b, true) {
        return false;
    }
    let (oa, ob) = (origin_ops(ir, a), origin_ops(ir, b));
    oa.is_empty() || ob.is_empty() || oa == ob
}

struct Cond {
    cond: ExprId,
    then_blk: StmtId,
    else_blk: StmtId,
}

fn cond_of(ir: &Ir, s: StmtId) -> Option<Cond> {
    match ir[s] {
        Stmt::Conditional {
            cond,
            then_blk,
            else_blk,
        } => Some(Cond {
            cond,
            then_blk,
            else_blk,
        }),
        _ => None,
    }
}

fn mk_cond(ir: &mut Ir, cond: ExprId, then_blk: StmtId, else_blk: StmtId, from: StmtId) -> StmtId {
    new_stmt(
        ir,
        Stmt::Conditional {
            cond,
            then_blk,
            else_blk,
        },
        from,
    )
}

fn combine_cond(ir: &mut Ir, op: BoolOp, l: ExprId, r: ExprId) -> ExprId {
    let l = as_bool_expr(ir, l);
    let r = as_bool_expr(ir, r);
    mk_bool(ir, op, Some(l), Some(r))
}

fn merge_else(ctx: &mut PassCtx, s: StmtId) -> Option<StmtId> {
    let c = cond_of(ctx.ir, s)?;
    let outer_true = stmts_of(ctx.ir, c.then_blk);
    let [inner_s] = stmts_of(ctx.ir, c.else_blk) else {
        return None;
    };
    if outer_true.is_empty() {
        return None;
    }
    let i = cond_of(ctx.ir, *inner_s)?;
    if !same_arm(ctx.ir, outer_true, stmts_of(ctx.ir, i.then_blk)) {
        return None;
    }
    let or = combine_cond(ctx.ir, BoolOp::Or, c.cond, i.cond);
    Some(mk_cond(ctx.ir, or, i.then_blk, i.else_blk, s))
}

/// The inner conditional of a short-circuit-OR true branch, with the
/// expression to use as the right-hand side.
fn resolve_or_inner(ctx: &PassCtx, outer_true: &[StmtId]) -> Option<(Cond, ExprId)> {
    let ir = &*ctx.ir;
    match outer_true {
        [inner] => {
            let i = cond_of(ir, *inner)?;
            let rhs = i.cond;
            Some((i, rhs))
        }
        [temp_stmt, inner] => {
            let (tl, tv) = assign_local_target(ir, *temp_stmt)?;
            let i = cond_of(ir, *inner)?;
            let tests_temp = as_local(ir, i.cond) == Some(tl)
                || matches!(&ir[i.cond], Expr::Bool { op: BoolOp::IsTrue, left: Some(l), .. }
                    if as_local(ir, *l) == Some(tl));
            if !tests_temp {
                return None;
            }
            let reads: u32 = outer_true.iter().map(|&s| reads_deep(ir, s, tl)).sum();
            if reads != 1 {
                return None;
            }
            Some((i, tv))
        }
        _ => None,
    }
}

fn merge_true(ctx: &mut PassCtx, s: StmtId) -> Option<StmtId> {
    let c = cond_of(ctx.ir, s)?;
    let outer_true = stmts_of(ctx.ir, c.then_blk).to_vec();
    let false_stmts = stmts_of(ctx.ir, c.else_blk).to_vec();
    if false_stmts.is_empty() {
        return None;
    }
    let (inner, rhs) = resolve_or_inner(ctx, &outer_true)?;
    if !same_arm(ctx.ir, &false_stmts, stmts_of(ctx.ir, inner.then_blk)) {
        return None;
    }
    let not_a = ctx.negate(c.cond);
    let or = combine_cond(ctx.ir, BoolOp::Or, not_a, rhs);
    Some(mk_cond(ctx.ir, or, inner.then_blk, inner.else_blk, s))
}

fn merge_and_else(ctx: &mut PassCtx, s: StmtId) -> Option<StmtId> {
    let c = cond_of(ctx.ir, s)?;
    let [inner_s] = stmts_of(ctx.ir, c.then_blk) else {
        return None;
    };
    let false_stmts = stmts_of(ctx.ir, c.else_blk);
    if false_stmts.is_empty() {
        return None;
    }
    let i = cond_of(ctx.ir, *inner_s)?;
    if block_empty(ctx.ir, i.else_blk) || !same_arm(ctx.ir, false_stmts, stmts_of(ctx.ir, i.else_blk)) {
        return None;
    }
    let and = combine_cond(ctx.ir, BoolOp::And, c.cond, i.cond);
    Some(mk_cond(ctx.ir, and, i.then_blk, i.else_blk, s))
}

fn merge_and_no_else(ctx: &mut PassCtx, s: StmtId) -> Option<StmtId> {
    let c = cond_of(ctx.ir, s)?;
    if !block_empty(ctx.ir, c.else_blk) {
        return None;
    }
    let [inner_s] = stmts_of(ctx.ir, c.then_blk) else {
        return None;
    };
    let i = cond_of(ctx.ir, *inner_s)?;
    if !block_empty(ctx.ir, i.else_blk) {
        return None;
    }
    let and = combine_cond(ctx.ir, BoolOp::And, c.cond, i.cond);
    Some(mk_cond(ctx.ir, and, i.then_blk, i.else_blk, s))
}

fn merge_and_empty_else(ctx: &mut PassCtx, s: StmtId) -> Option<StmtId> {
    let c = cond_of(ctx.ir, s)?;
    if !block_empty(ctx.ir, c.else_blk) {
        return None;
    }
    let [inner_s] = stmts_of(ctx.ir, c.then_blk) else {
        return None;
    };
    let i = cond_of(ctx.ir, *inner_s)?;
    if !block_empty(ctx.ir, i.then_blk)
        || block_empty(ctx.ir, i.else_blk)
        || !matches!(ctx.ir[i.cond], Expr::Bool { .. })
    {
        return None;
    }
    let inv = ctx.negate(i.cond);
    let and = combine_cond(ctx.ir, BoolOp::And, c.cond, inv);
    Some(mk_cond(ctx.ir, and, i.else_blk, c.else_blk, s))
}

fn merge_sibling(ctx: &mut PassCtx, s: StmtId, following: &[StmtId]) -> Option<(StmtId, usize)> {
    let c = cond_of(ctx.ir, s)?;
    let outer_true = stmts_of(ctx.ir, c.then_blk).to_vec();
    if !block_empty(ctx.ir, c.else_blk) || outer_true.is_empty() {
        return None;
    }
    let i = cond_of(ctx.ir, outer_true[0])?;
    if !block_empty(ctx.ir, i.else_blk) {
        return None;
    }
    let inner_true = stmts_of(ctx.ir, i.then_blk).to_vec();
    let n = inner_true.len();
    if n == 0 || following.len() < n || !same_arm(ctx.ir, &inner_true, &following[..n]) {
        return None;
    }
    let not_a = ctx.negate(c.cond);
    let or = combine_cond(ctx.ir, BoolOp::Or, not_a, i.cond);
    let rest = ctx.ir.push_stmt(Stmt::Block(outer_true[1..].to_vec()));
    Some((mk_cond(ctx.ir, or, i.then_blk, rest, s), n))
}

fn merge_sibling_and(ctx: &mut PassCtx, s: StmtId, following: &[StmtId]) -> Option<(StmtId, usize)> {
    let c = cond_of(ctx.ir, s)?;
    let outer_true = stmts_of(ctx.ir, c.then_blk).to_vec();
    if !block_empty(ctx.ir, c.else_blk) || outer_true.is_empty() {
        return None;
    }
    let i = cond_of(ctx.ir, outer_true[0])?;
    let tail = &outer_true[1..];
    let inner_false = stmts_of(ctx.ir, i.else_blk).to_vec();
    let (wanted, false_blk): (Vec<StmtId>, StmtId) = if !inner_false.is_empty() {
        let mut w = inner_false;
        w.extend_from_slice(tail);
        (w, i.else_blk)
    } else if !tail.is_empty()
        && stmts_of(ctx.ir, i.then_blk)
            .last()
            .is_some_and(|&l| is_terminator(ctx.ir, l))
    {
        let blk = ctx.ir.push_stmt(Stmt::Block(tail.to_vec()));
        (tail.to_vec(), blk)
    } else {
        return None;
    };
    let consumed = if stmts_of(ctx.ir, i.else_blk).is_empty() {
        wanted.len()
    } else {
        stmts_of(ctx.ir, i.else_blk).len()
    };
    if wanted.is_empty() || following.len() < wanted.len() || !same_arm(ctx.ir, &wanted, &following[..wanted.len()]) {
        return None;
    }
    let and = combine_cond(ctx.ir, BoolOp::And, c.cond, i.cond);
    Some((mk_cond(ctx.ir, and, i.then_blk, false_blk, s), consumed))
}

/// Merge `if (A) { T } else if (B) { T }` shapes back into `A || B` /
/// `A && B` conditions (`IRGuardOrMerger`).
pub fn guard_or_merger(ctx: &mut PassCtx) -> bool {
    let mut changed = false;
    let mut blocks = Vec::new();
    walk_blocks(ctx.ir, |_, b| blocks.push(b));
    for b in blocks {
        let stmts = ctx.ir.block(b).to_vec();
        if !stmts
            .iter()
            .any(|&s| matches!(ctx.ir[s], Stmt::Conditional { .. }))
        {
            continue;
        }
        let mut out = Vec::with_capacity(stmts.len());
        let mut i = 0;
        let mut local_change = false;
        while i < stmts.len() {
            let mut stmt = stmts[i];
            if matches!(ctx.ir[stmt], Stmt::Conditional { .. }) {
                loop {
                    let cand = merge_else(ctx, stmt)
                        .or_else(|| merge_true(ctx, stmt))
                        .or_else(|| merge_and_else(ctx, stmt))
                        .or_else(|| merge_and_no_else(ctx, stmt))
                        .or_else(|| merge_and_empty_else(ctx, stmt));
                    match cand {
                        Some(c) => stmt = c,
                        None => break,
                    }
                }
                if stmt != stmts[i] {
                    out.push(stmt);
                    i += 1;
                    local_change = true;
                    continue;
                }
                let following = &stmts[i + 1..];
                if let Some((n, consumed)) = merge_sibling(ctx, stmt, following)
                    .or_else(|| merge_sibling_and(ctx, stmt, following))
                {
                    out.push(n);
                    i += 1 + consumed;
                    local_change = true;
                    continue;
                }
            }
            out.push(stmt);
            i += 1;
        }
        if local_change {
            *ctx.ir.block_mut(b) = out;
            changed = true;
        }
    }
    let _ = take::<Vec<u8>>;
    changed
}
