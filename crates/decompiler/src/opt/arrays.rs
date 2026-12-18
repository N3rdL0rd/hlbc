//! Removal of the compiler-emitted array growth / bounds-check scaffolding.

use std::collections::HashMap;
use std::mem::take;

use hlbc::types::RefFun;

use super::util::*;
use super::PassCtx;
use crate::ir::*;

fn const_fun(ir: &Ir, e: ExprId) -> Option<RefFun> {
    match ir[e] {
        Expr::Const {
            value: Const::Fun(f),
        } => Some(f),
        _ => None,
    }
}

/// Whether `s` is `Array.__expand(...)` guarding a bracket write.
fn is_expand_guard(ctx: &PassCtx, s: StmtId) -> bool {
    let Stmt::Conditional {
        then_blk, else_blk, ..
    } = ctx.ir[s]
    else {
        return false;
    };
    if !block_empty(ctx.ir, else_blk) {
        return false;
    }
    let Some(inner) = single_stmt(ctx.ir, then_blk) else {
        return false;
    };
    let Stmt::Expr { expr } = ctx.ir[inner] else {
        return false;
    };
    let Expr::Call {
        target: Some(t),
        args,
        ..
    } = &ctx.ir[expr]
    else {
        return false;
    };
    let Some(f) = const_fun(ctx.ir, *t) else {
        return false;
    };
    if partial_func_name(ctx.code, f) != "__expand"
        || !full_func_name(ctx.code, f).starts_with("hl.types.Array")
    {
        return false;
    }
    // `__expand` on `this` is the array implementation's own body.
    !args
        .first()
        .and_then(|&a| as_local(ctx.ir, a))
        .is_some_and(|l| &*ctx.ir[l].name == "this")
}

fn single_stmt(ir: &Ir, b: StmtId) -> Option<StmtId> {
    match stmts_of(ir, b) {
        [s] => Some(*s),
        _ => None,
    }
}

/// `t = arr.array; ...; t[i] = v` -> `arr[i] = v` once the guard is gone.
fn fold_backing_array(ctx: &mut PassCtx, b: StmtId) {
    let mut index = 0;
    while index < ctx.ir.block(b).len() {
        let list = ctx.ir.block(b).to_vec();
        let s = list[index];
        if let Some((t, v)) = assign_local_target(ctx.ir, s) {
            if matches!(&ctx.ir[v], Expr::Field { name, .. } if &**name == "array")
                && !ctx.is_user_local(t)
            {
                let at = (index + 1..list.len()).find(|&k| match &ctx.ir[list[k]] {
                    Stmt::Assign { target, .. } => matches!(&ctx.ir[*target],
                        Expr::ArrayAccess { array, .. } if is_local(ctx.ir, *array, t)),
                    _ => false,
                });
                if let Some(at) = at {
                    let Stmt::Assign { target, value } = ctx.ir[list[at]] else {
                        unreachable!()
                    };
                    let Expr::ArrayAccess { index: idx_e, .. } = ctx.ir[target] else {
                        unreachable!()
                    };
                    let between_clean = (index + 1..at).all(|k| stmt_mentions_deep(ctx.ir, list[k], t) == 0);
                    let after_clean = list[at + 1..]
                        .iter()
                        .all(|&l| stmt_mentions_deep(ctx.ir, l, t) == 0);
                    if between_clean
                        && after_clean
                        && !expr_mentions(ctx.ir, value, t)
                        && !expr_mentions(ctx.ir, idx_e, t)
                    {
                        if let Expr::ArrayAccess { array, .. } = &mut ctx.ir.exprs[target.0 as usize] {
                            *array = v;
                        }
                        inherit_src(ctx.ir, list[at], s);
                        ctx.ir.block_mut(b).remove(index);
                        continue;
                    }
                }
            }
        }
        index += 1;
    }
}

/// Drop `if (idx >= arr.length) arr.__expand(idx)` guards
/// (`IRArrayGrowGuardEliminator`).
pub fn array_grow_guard_eliminator(ctx: &mut PassCtx) -> bool {
    let mut changed = false;
    let mut blocks = Vec::new();
    walk_blocks(ctx.ir, |_, b| blocks.push(b));
    for b in blocks {
        let list = ctx.ir.block(b).to_vec();
        if !list.iter().any(|&s| is_expand_guard(ctx, s)) {
            continue;
        }
        let kept: Vec<StmtId> = list
            .iter()
            .copied()
            .filter(|&s| !is_expand_guard(ctx, s))
            .collect();
        *ctx.ir.block_mut(b) = kept;
        fold_backing_array(ctx, b);
        changed = true;
    }
    changed
}

// ---------------------------------------------------------------------------

type Defs = HashMap<LocalId, ExprId>;

fn resolve(ir: &Ir, mut e: ExprId, defs: &Defs) -> ExprId {
    let mut hops = 0;
    while let Some(l) = as_local(ir, e) {
        match defs.get(&l) {
            Some(&d) if hops < 32 => {
                e = d;
                hops += 1;
            }
            _ => break,
        }
    }
    e
}

fn is_guard_default(ir: &Ir, e: ExprId) -> bool {
    match &ir[e] {
        Expr::Const { value } => matches!(
            value,
            Const::Null | Const::Int(0) | Const::Bool(false)
        ) || matches!(value, Const::Float(f) if *f == 0.0),
        _ => false,
    }
}

fn array_base(ir: &Ir, e: ExprId, defs: &Defs) -> Option<ExprId> {
    let backing = |x: ExprId| match &ir[x] {
        Expr::Field { name, target, .. } if matches!(&**name, "array" | "bytes") => Some(*target),
        _ => None,
    };
    if let Some(t) = backing(e) {
        return Some(t);
    }
    if as_local(ir, e).is_some() {
        let r = resolve(ir, e, defs);
        return Some(backing(r).unwrap_or(e));
    }
    None
}

fn read_after(ir: &Ir, list: &[StmtId], idx: usize, l: LocalId) -> bool {
    for &s in &list[idx + 1..] {
        if let Some((t, v)) = assign_local_target(ir, s) {
            if t == l {
                return expr_mentions(ir, v, l);
            }
        }
        if stmt_mentions_deep(ir, s, l) > 0 {
            return true;
        }
    }
    false
}

fn try_collapse(ctx: &mut PassCtx, list: &[StmtId], idx: usize) -> Option<(Stmt, Option<usize>)> {
    let s = list[idx];
    let Stmt::Conditional {
        cond,
        then_blk,
        else_blk,
    } = ctx.ir[s]
    else {
        return None;
    };
    let Expr::Bool {
        op: BoolOp::Gte | BoolOp::UGte,
        left: Some(cl),
        right: Some(cr),
    } = ctx.ir[cond]
    else {
        return None;
    };
    let true_stmt = single_stmt(ctx.ir, then_blk)?;
    let false_stmts = stmts_of(ctx.ir, else_blk).to_vec();
    let last_false = *false_stmts.last()?;
    let Stmt::Assign {
        target: tt_target,
        value: tv,
    } = ctx.ir[true_stmt]
    else {
        return None;
    };
    let Stmt::Assign {
        target: ft_target,
        value: fv,
    } = ctx.ir[last_false]
    else {
        return None;
    };
    if !is_guard_default(ctx.ir, tv) || !expr_eq(ctx.ir, tt_target, ft_target, true) {
        return None;
    }
    // Temp definitions visible to the guard, nearest definition winning.
    let mut outer: Defs = HashMap::new();
    for &p in &list[..idx] {
        if let Some((l, v)) = assign_local_target(ctx.ir, p) {
            if !ctx.is_user_local(l) {
                outer.insert(l, v);
            } else {
                outer.remove(&l);
            }
        }
    }
    let mut branch = outer.clone();
    for &inner in &false_stmts[..false_stmts.len() - 1] {
        let (l, v) = assign_local_target(ctx.ir, inner)?;
        if ctx.is_user_local(l) {
            return None;
        }
        branch.insert(l, v);
    }
    let mut cast_elem = None;
    let mut value = resolve(ctx.ir, fv, &branch);
    while let Expr::Cast { target_ty, expr, .. } = ctx.ir[value] {
        cast_elem = Some(target_ty);
        value = resolve(ctx.ir, expr, &branch);
    }
    let Expr::ArrayAccess {
        array,
        index,
        elem_ty,
        bytes_kind,
    } = ctx.ir[value]
    else {
        return None;
    };
    let cast_elem = cast_elem.or(elem_ty);
    let base = array_base(ctx.ir, array, &branch)?;
    let length = resolve(ctx.ir, cr, &outer);
    let Expr::Field {
        name,
        target: len_target,
        ..
    } = &ctx.ir[length]
    else {
        return None;
    };
    if &**name != "length" || !expr_eq(ctx.ir, *len_target, base, true) {
        return None;
    }
    let l = resolve(ctx.ir, cl, &outer);
    let r = resolve(ctx.ir, index, &branch);
    if !expr_eq(ctx.ir, l, r, true) {
        return None;
    }
    let access = ctx.ir.push_expr(Expr::ArrayAccess {
        array: base,
        index,
        elem_ty: cast_elem,
        bytes_kind,
    });
    // The hoisted length read exists only for the guard.
    let mut consumed = None;
    if let Some(len_local) = as_local(ctx.ir, cr) {
        if !ctx.is_user_local(len_local) {
            let def = (0..idx).rev().find(|&k| {
                assign_local_target(ctx.ir, list[k]).is_some_and(|(t, _)| t == len_local)
            });
            if let Some(d) = def {
                if !read_after(ctx.ir, list, idx, len_local) {
                    consumed = Some(d);
                }
            }
        }
    }
    Some((
        Stmt::Assign {
            target: tt_target,
            value: access,
        },
        consumed,
    ))
}

/// `if (i >= a.length) x = null else x = (T) a.array[i]` -> `x = a[i]`
/// (`IRArrayObjBoundsCheckCollapser`).
pub fn array_obj_bounds_check_collapser(ctx: &mut PassCtx) -> bool {
    let mut changed = false;
    let mut blocks = Vec::new();
    walk_blocks(ctx.ir, |_, b| blocks.push(b));
    for b in blocks {
        loop {
            let list = ctx.ir.block(b).to_vec();
            let mut hit = false;
            for idx in 0..list.len() {
                if !matches!(ctx.ir[list[idx]], Stmt::Conditional { .. }) {
                    continue;
                }
                if let Some((stmt, consumed)) = try_collapse(ctx, &list, idx) {
                    ctx.ir.stmts[list[idx].0 as usize] = stmt;
                    if let Some(c) = consumed {
                        inherit_src(ctx.ir, list[idx], list[c]);
                        ctx.ir.block_mut(b).remove(c);
                    }
                    hit = true;
                    changed = true;
                    break;
                }
            }
            if !hit {
                break;
            }
        }
    }
    changed
}

// ---------------------------------------------------------------------------

const STORAGE_FIELDS: [&str; 3] = ["length", "bytes", "array"];

fn storage_bases(ctx: &PassCtx, e: ExprId) -> Option<Vec<LocalId>> {
    match &ctx.ir[e] {
        Expr::Field { name, target, .. } if STORAGE_FIELDS.contains(&&**name) => {
            as_local(ctx.ir, *target).map(|l| vec![l])
        }
        Expr::Arithmetic {
            op, left, right, ..
        } if !matches!(op, ArithOp::SDiv | ArithOp::UDiv | ArithOp::SMod | ArithOp::UMod) => {
            let mut l = operand_bases(ctx, *left)?;
            l.extend(operand_bases(ctx, *right)?);
            Some(l)
        }
        _ => None,
    }
}

fn operand_bases(ctx: &PassCtx, e: ExprId) -> Option<Vec<LocalId>> {
    match &ctx.ir[e] {
        Expr::Local { .. } => Some(vec![]),
        Expr::Const { .. } if !ctx.has_effects(e) => Some(vec![]),
        _ => storage_bases(ctx, e),
    }
}

fn derefs_expr(ir: &Ir, e: ExprId, base: LocalId) -> bool {
    match &ir[e] {
        Expr::ArrayAccess { array, .. } if is_local(ir, *array, base) => return true,
        Expr::Field { target, .. } if is_local(ir, *target, base) => return true,
        _ => {}
    }
    let mut i = 0;
    while let Some(c) = expr_child(&ir[e], i) {
        if derefs_expr(ir, c, base) {
            return true;
        }
        i += 1;
    }
    false
}

fn derefs_stmt(ir: &Ir, s: StmtId, base: LocalId) -> bool {
    let mut i = 0;
    while let Some(e) = stmt_expr(&ir[s], i) {
        if derefs_expr(ir, e, base) {
            return true;
        }
        i += 1;
    }
    false
}

fn faults_later(ir: &Ir, list: &[StmtId], idx: usize, base: LocalId) -> bool {
    for &later in &list[idx + 1..] {
        if derefs_stmt(ir, later, base) {
            return true;
        }
        if assign_local_target(ir, later).is_some_and(|(l, _)| l == base) {
            return false;
        }
    }
    false
}

/// Drop the storage reads (`a.length`, `a.bytes`, ...) left behind by a
/// collapsed array access guard when the following access faults on the same
/// receiver anyway (`IRArrayGuardResidueEliminator`).
pub fn array_guard_residue_eliminator(ctx: &mut PassCtx) -> bool {
    let mut changed = false;
    let mut blocks = Vec::new();
    walk_blocks(ctx.ir, |_, b| blocks.push(b));
    for b in blocks {
        let list = ctx.ir.block(b).to_vec();
        let residue = |idx: usize| -> bool {
            let Stmt::Expr { expr } = ctx.ir[list[idx]] else {
                return false;
            };
            match storage_bases(ctx, expr) {
                Some(bases) if !bases.is_empty() => {
                    bases.iter().all(|&base| faults_later(ctx.ir, &list, idx, base))
                }
                _ => false,
            }
        };
        let drop: Vec<bool> = (0..list.len()).map(residue).collect();
        if drop.iter().any(|d| *d) {
            let kept: Vec<StmtId> = list
                .iter()
                .zip(&drop)
                .filter(|(_, d)| !**d)
                .map(|(s, _)| *s)
                .collect();
            *ctx.ir.block_mut(b) = kept;
            changed = true;
        }
    }
    let _ = take::<Vec<u8>>;
    changed
}
