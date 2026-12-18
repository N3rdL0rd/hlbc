//! Loop-recovery passes, ported from crashlink's `decomp/opt/loops.py`:
//!
//! * [`loop_reroll`] — `IRLoopRerollOptimizer`: rebuild `for (e in [c0..])`
//!   loops the compiler unrolled into consecutive constant assignments.
//! * [`unrolled_loop_reroll`] — `IRUnrolledLoopRerollOptimizer`: rebuild
//!   `for (i in 0...n)` loops emitted as N structurally identical copies.
//! * [`for_each_loop`] — `IRForEachLoopOptimizer`: raise the manual
//!   `idx < arr.length` index-while lowering back to `for (e in arr)`.
//! * [`int_range_loop`] — `IRIntRangeLoopOptimizer`: same lowering over an
//!   integer range (`elem = idx`) back to `for (e in start...end)`.
//!
//! Pipeline slot (crashlink `IRFunction.optimizers`): all four run in the
//! late loop slot, after `BlockFlattener` and before the final
//! `ConstructorFolder`.

use std::collections::HashSet;

use hlbc::types::Type;

use crate::ir::*;
use crate::opt::util::{self};
use crate::opt::PassCtx;

fn int_const(ir: &Ir, e: ExprId) -> Option<i64> {
    match ir[e] {
        Expr::Const {
            value: Const::Int(v),
        } => Some(v as i64),
        _ => None,
    }
}

/// Strip one representation cast (`(T)x` -> `x`), like crashlink's inline
/// `isinstance(expr, IRCast)` unwraps.
fn strip_one_cast(ir: &Ir, e: ExprId) -> ExprId {
    match ir[e] {
        Expr::Cast { expr, .. } => expr,
        _ => e,
    }
}

// ---------------------------------------------------------------------------
// Shared readers (crashlink's `_expr_reads_local`, `_stmt_reads_local`,
// `_stmt_assigns_local` and friends)
// ---------------------------------------------------------------------------

/// Does expression `e` read `local`? `deep` mirrors the two crashlink
/// variants: the narrow one skips enum reads / string converts, the full one
/// descends into every child expression.
fn expr_reads_local(ir: &Ir, e: ExprId, local: LocalId, deep: bool) -> bool {
    if matches!(ir[e], Expr::Local { local: l } if l == local) {
        return true;
    }
    if !deep
        && matches!(
            ir[e],
            Expr::EnumIndex { .. } | Expr::EnumField { .. } | Expr::StringConvert { .. }
        )
    {
        return false;
    }
    ir.child_expr_exprs(e)
        .into_iter()
        .any(|c| expr_reads_local(ir, c, local, deep))
}

fn block_reads_local(ir: &Ir, b: StmtId, local: LocalId, deep: bool) -> bool {
    ir.block(b).iter().any(|&s| stmt_reads_local(ir, s, local, deep))
}

/// crashlink's `_stmt_reads_local`: does `s` read `local`? A plain local
/// assignment target is a write, not a read; `ArrayAccess` targets still
/// read their array/index operands. Control-flow children mirror
/// crashlink's `get_children` (conditions of while/for/primitive loops and
/// switch values are included).
fn stmt_reads_local(ir: &Ir, s: StmtId, local: LocalId, deep: bool) -> bool {
    match &ir[s] {
        Stmt::Assign { target, value } => {
            expr_reads_local(ir, *value, local, deep)
                || match ir[*target] {
                    Expr::ArrayAccess { array, index, .. } => {
                        expr_reads_local(ir, array, local, deep)
                            || expr_reads_local(ir, index, local, deep)
                    }
                    _ => false,
                }
        }
        Stmt::Return { value } => value.is_some_and(|v| expr_reads_local(ir, v, local, deep)),
        Stmt::Throw { value } => expr_reads_local(ir, *value, local, deep),
        Stmt::Expr { expr } => expr_reads_local(ir, *expr, local, deep),
        Stmt::RefSet { reference, value } => {
            expr_reads_local(ir, *reference, local, deep)
                || expr_reads_local(ir, *value, local, deep)
        }
        Stmt::Conditional { cond, .. } | Stmt::While { cond, .. } => {
            expr_reads_local(ir, *cond, local, deep)
                || ir.child_stmts(s)
                    .iter()
                    .any(|&b| block_reads_local(ir, b, local, deep))
        }
        Stmt::ForEach { array, .. } => {
            expr_reads_local(ir, *array, local, deep)
                || ir.child_stmts(s)
                    .iter()
                    .any(|&b| block_reads_local(ir, b, local, deep))
        }
        Stmt::IntRange { start, end, .. } => {
            expr_reads_local(ir, *start, local, deep)
                || expr_reads_local(ir, *end, local, deep)
                || ir.child_stmts(s)
                    .iter()
                    .any(|&b| block_reads_local(ir, b, local, deep))
        }
        Stmt::PrimitiveLoop { cond, body } => {
            block_reads_local(ir, *cond, local, deep) || block_reads_local(ir, *body, local, deep)
        }
        Stmt::Switch { value, .. } => {
            expr_reads_local(ir, *value, local, deep)
                || ir.child_stmts(s)
                    .iter()
                    .any(|&b| block_reads_local(ir, b, local, deep))
        }
        Stmt::Trace {
            msg, extra_args, ..
        } => {
            expr_reads_local(ir, *msg, local, deep)
                || extra_args
                    .iter()
                    .any(|&a| expr_reads_local(ir, a, local, deep))
        }
        Stmt::TryCatch {
            try_blk,
            catch_blk,
            extra_catches,
            ..
        } => {
            block_reads_local(ir, *try_blk, local, deep)
                || block_reads_local(ir, *catch_blk, local, deep)
                || extra_catches
                    .iter()
                    .any(|(_, b)| block_reads_local(ir, *b, local, deep))
        }
        Stmt::Block(_) | Stmt::Break | Stmt::Continue { .. } | Stmt::NativeStub { .. } | Stmt::Unlifted { .. } => {
            ir.child_stmts(s)
                .iter()
                .any(|&b| block_reads_local(ir, b, local, deep))
        }
    }
}

fn block_assigns_local(ir: &Ir, b: StmtId, local: LocalId) -> bool {
    ir.block(b).iter().any(|&s| stmt_assigns_local(ir, s, local))
}

/// crashlink's `_stmt_assigns_local`: `s` (deeply) assigns to `local`.
/// Python checks `stmt.target == local` — an `IRLocal` compares by
/// name+type, so only a plain local target counts (`x.f = v` does *not*
/// assign `x`). Our [`LocalId`]s are SSA-unique, so identity is the right
/// comparison.
fn stmt_assigns_local(ir: &Ir, s: StmtId, local: LocalId) -> bool {
    match &ir[s] {
        Stmt::Assign { target, .. } => {
            matches!(ir[*target], Expr::Local { local: l } if l == local)
        }
        _ => ir
            .child_stmts(s)
            .iter()
            .any(|&b| block_assigns_local(ir, b, local)),
    }
}

/// Expression-target variant of [`stmt_assigns_local`]: does `s` contain an
/// `Assign` whose target is exactly the expression node `e`? (crashlink's
/// `_stmt_assigns_local(s, arr)` where `arr` is an arbitrary expression —
/// non-local expressions compare by identity there, [`ExprId`] here.)
fn stmt_assigns_expr(ir: &Ir, s: StmtId, e: ExprId) -> bool {
    match &ir[s] {
        Stmt::Assign { target, .. } => *target == e,
        _ => ir
            .child_stmts(s)
            .iter()
            .any(|&b| block_assigns_expr(ir, b, e)),
    }
}

fn block_assigns_expr(ir: &Ir, b: StmtId, e: ExprId) -> bool {
    ir.block(b).iter().any(|&s| stmt_assigns_expr(ir, s, e))
}

// ---------------------------------------------------------------------------
// IRLoopRerollOptimizer
// ---------------------------------------------------------------------------

/// `Assign{target: Local, value: (Cast)? Const::Int}` -> (local, value).
fn header_assign(ir: &Ir, s: StmtId) -> Option<(LocalId, i64)> {
    let Stmt::Assign { target, value } = ir[s] else {
        return None;
    };
    let target = match ir[target] {
        Expr::Local { local } => local,
        _ => return None,
    };
    let v = int_const(ir, strip_one_cast(ir, value))?;
    Some((target, v))
}

fn is_header(ir: &Ir, s: StmtId, elem: LocalId, value: i64) -> bool {
    matches!(header_assign(ir, s), Some((l, v)) if l == elem && v == value)
}

fn find_next_header(
    ir: &Ir,
    stmts: &[StmtId],
    start: usize,
    elem: LocalId,
    value: i64,
) -> Option<usize> {
    (start..stmts.len()).find(|&i| is_header(ir, stmts[i], elem, value))
}

/// crashlink's `_body_is_simple`: only assignments and side-effect
/// statements (no nested control flow); the element must actually be read.
/// Uses the narrow expression reader (enum reads don't count).
fn body_is_simple(ir: &Ir, body: &[StmtId], elem: LocalId) -> bool {
    let mut uses_elem = false;
    for &s in body {
        match &ir[s] {
            Stmt::Assign { target, value } => {
                if matches!(ir[*target], Expr::Local { local: l } if l == elem) {
                    return false;
                }
                if expr_reads_local(ir, *value, elem, false) {
                    uses_elem = true;
                }
                if let Expr::ArrayAccess { array, index, .. } = ir[*target] {
                    if expr_reads_local(ir, array, elem, false)
                        || expr_reads_local(ir, index, elem, false)
                    {
                        uses_elem = true;
                    }
                }
            }
            Stmt::Trace {
                msg, extra_args, ..
            } => {
                if expr_reads_local(ir, *msg, elem, false)
                    || extra_args
                        .iter()
                        .any(|&a| expr_reads_local(ir, a, elem, false))
                {
                    uses_elem = true;
                }
            }
            Stmt::Return { value } => {
                if value.is_some_and(|v| expr_reads_local(ir, v, elem, false)) {
                    uses_elem = true;
                }
            }
            Stmt::Expr { expr } => {
                if expr_reads_local(ir, *expr, elem, false) {
                    uses_elem = true;
                }
            }
            _ => return false,
        }
    }
    uses_elem
}

/// crashlink's `_exprs_equal`/`_stmts_equal`: structural equality over the
/// node kinds the reroll comparison recognizes.
fn reroll_expr_eq(ir: &Ir, a: ExprId, b: ExprId) -> bool {
    if a == b {
        return true;
    }
    match (&ir[a], &ir[b]) {
        (Expr::Const { value: x }, Expr::Const { value: y }) => x == y,
        (Expr::Local { local: x }, Expr::Local { local: y }) => x == y,
        (
            Expr::Arithmetic {
                op: o1,
                left: l1,
                right: r1,
                ..
            },
            Expr::Arithmetic {
                op: o2,
                left: l2,
                right: r2,
                ..
            },
        ) => o1 == o2 && reroll_expr_eq(ir, *l1, *l2) && reroll_expr_eq(ir, *r1, *r2),
        (
            Expr::Bool {
                op: o1,
                left: l1,
                right: r1,
            },
            Expr::Bool {
                op: o2,
                left: l2,
                right: r2,
            },
        ) => o1 == o2 && opt_expr_eq(ir, *l1, *l2) && opt_expr_eq(ir, *r1, *r2),
        (
            Expr::ArrayAccess {
                array: a1,
                index: i1,
                ..
            },
            Expr::ArrayAccess {
                array: a2,
                index: i2,
                ..
            },
        ) => reroll_expr_eq(ir, *a1, *a2) && reroll_expr_eq(ir, *i1, *i2),
        (
            Expr::Field {
                target: t1,
                name: n1,
                ..
            },
            Expr::Field {
                target: t2,
                name: n2,
                ..
            },
        ) => n1 == n2 && reroll_expr_eq(ir, *t1, *t2),
        (Expr::Cast { expr: e1, .. }, Expr::Cast { expr: e2, .. }) => {
            reroll_expr_eq(ir, *e1, *e2)
        }
        (
            Expr::Call {
                kind: k1,
                target: t1,
                args: a1,
                ..
            },
            Expr::Call {
                kind: k2,
                target: t2,
                args: a2,
                ..
            },
        ) => {
            k1 == k2
                && opt_expr_eq(ir, *t1, *t2)
                && a1.len() == a2.len()
                && a1.iter().zip(a2).all(|(x, y)| reroll_expr_eq(ir, *x, *y))
        }
        (Expr::New { ty: t1, args: a1 }, Expr::New { ty: t2, args: a2 }) => {
            t1 == t2
                && a1.len() == a2.len()
                && a1.iter().zip(a2).all(|(x, y)| reroll_expr_eq(ir, *x, *y))
        }
        (Expr::Ref { target: t1 }, Expr::Ref { target: t2 }) => reroll_expr_eq(ir, *t1, *t2),
        _ => false,
    }
}

fn opt_expr_eq(ir: &Ir, a: Option<ExprId>, b: Option<ExprId>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => reroll_expr_eq(ir, x, y),
        _ => false,
    }
}

fn reroll_stmt_eq(ir: &Ir, a: StmtId, b: StmtId) -> bool {
    if a == b {
        return true;
    }
    match (&ir[a], &ir[b]) {
        (
            Stmt::Assign {
                target: t1,
                value: v1,
            },
            Stmt::Assign {
                target: t2,
                value: v2,
            },
        ) => reroll_expr_eq(ir, *t1, *t2) && reroll_expr_eq(ir, *v1, *v2),
        (Stmt::Trace { msg: m1, .. }, Stmt::Trace { msg: m2, .. }) => {
            reroll_expr_eq(ir, *m1, *m2)
        }
        (Stmt::Return { value: v1 }, Stmt::Return { value: v2 }) => opt_expr_eq(ir, *v1, *v2),
        (Stmt::Expr { expr: e1 }, Stmt::Expr { expr: e2 }) => reroll_expr_eq(ir, *e1, *e2),
        _ => false,
    }
}

fn bodies_equal(ir: &Ir, a: &[StmtId], b: &[StmtId]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(&x, &y)| reroll_stmt_eq(ir, x, y))
}

/// `try_reroll` for `IRLoopRerollOptimizer`: on success returns
/// `(elem, start_value, header_count, body_len, consumed)`.
fn try_reroll(
    ir: &Ir,
    stmts: &[StmtId],
    start: usize,
) -> Option<(LocalId, i64, usize, usize, usize)> {
    let (elem, start_value) = header_assign(ir, stmts[start])?;
    let h1 = find_next_header(ir, stmts, start + 1, elem, start_value + 1)?;
    let body = &stmts[start + 1..h1];
    if body.is_empty() || !body_is_simple(ir, body, elem) {
        return None;
    }
    let body_len = body.len();
    let mut headers = vec![start, h1];
    loop {
        let expected_idx = headers[headers.len() - 1] + 1 + body_len;
        let expected_value = start_value + headers.len() as i64;
        if expected_idx >= stmts.len() {
            break;
        }
        if !is_header(ir, stmts[expected_idx], elem, expected_value) {
            break;
        }
        let next_body = &stmts[*headers.last().unwrap() + 1..expected_idx];
        if !bodies_equal(ir, body, next_body) {
            break;
        }
        headers.push(expected_idx);
    }
    if headers.len() < 2 {
        return None;
    }
    let last_header = *headers.last().unwrap();
    let run_end = last_header + 1 + body_len;
    let final_body = &stmts[last_header + 1..run_end];
    if final_body.len() != body_len || !bodies_equal(ir, body, final_body) {
        return None;
    }
    Some((
        elem,
        start_value,
        headers.len(),
        body_len,
        run_end - start,
    ))
}

/// Port of `IRLoopRerollOptimizer` (late loop slot, before the final
/// `ConstructorFolder`).
pub fn loop_reroll(ctx: &mut PassCtx) -> bool {
    let mut changed = false;
    let blocks: Vec<StmtId> = util::reachable_stmts(ctx.ir)
        .into_iter()
        .filter(|&s| matches!(ctx.ir[s], Stmt::Block(_)))
        .collect();
    for block in blocks {
        let mut stmts = ctx.ir.block(block).to_vec();
        if stmts.is_empty() {
            continue;
        }
        let mut out: Vec<StmtId> = Vec::with_capacity(stmts.len());
        let mut i = 0;
        while i < stmts.len() {
            if let Some((elem, start_value, count, body_len, consumed)) =
                try_reroll(ctx.ir, &stmts, i)
            {
                let elements: Vec<ExprId> = (0..count)
                    .map(|k| {
                        ctx.ir.push_expr(Expr::Const {
                            value: Const::Int((start_value + k as i64) as i32),
                        })
                    })
                    .collect();
                let array = ctx.ir.push_expr(Expr::ArrayLiteral {
                    elements,
                    container_ty: None,
                    recovered_elem: None,
                });
                let body_stmts = stmts[i + 1..i + 1 + body_len].to_vec();
                let body_blk = ctx.ir.push_stmt(Stmt::Block(body_stmts));
                let loop_stmt = ctx.ir.push_stmt(Stmt::ForEach {
                    elem,
                    array,
                    body: body_blk,
                    comment: None,
                });
                out.push(loop_stmt);
                i += consumed;
                changed = true;
                continue;
            }
            out.push(stmts[i]);
            i += 1;
        }
        *ctx.ir.block_mut(block) = out;
        stmts.clear();
    }
    changed
}

pub fn loop_reroll_gate(ctx: &PassCtx) -> bool {
    ctx.ir
        .stmts
        .iter()
        .any(|s| matches!(s, Stmt::Assign { .. }))
}

// ---------------------------------------------------------------------------
// IRUnrolledLoopRerollOptimizer
// ---------------------------------------------------------------------------

const MAX_PERIOD: usize = 64;
const MIN_COPIES: usize = 3;
const MIN_STATEMENTS: usize = 8;

/// A structural key that ignores integer constant values (crashlink's
/// `_shape`): `None` for node kinds the pass cannot enumerate.
fn shape_stmt(ir: &Ir, s: StmtId) -> Option<String> {
    match &ir[s] {
        Stmt::Block(list) => {
            let mut parts = String::from("block(");
            for (i, &c) in list.iter().enumerate() {
                if i > 0 {
                    parts.push(',');
                }
                parts.push_str(&shape_stmt(ir, c)?);
            }
            parts.push(')');
            Some(parts)
        }
        Stmt::Assign { target, value } => {
            Some(shape_node(ir, "IRAssign", &[*target, *value], ""))
        }
        Stmt::Conditional {
            cond,
            then_blk,
            else_blk,
        } => {
            let mut parts = shape_expr(ir, *cond)?;
            parts.push(',');
            parts.push_str(&shape_stmt(ir, *then_blk)?);
            parts.push(',');
            parts.push_str(&shape_stmt(ir, *else_blk)?);
            Some(format!("IRConditional({parts})"))
        }
        // IRWhileLoop is not in crashlink's `_CHILD_ATTRS`: unshapeable.
        Stmt::While { .. } => None,
        Stmt::Return { value } => match value {
            Some(v) => Some(shape_node(ir, "IRReturn", &[*v], "")),
            None => Some("IRReturn()".to_string()),
        },
        Stmt::Trace {
            msg, extra_args, ..
        } => {
            let mut ids = vec![*msg];
            ids.extend_from_slice(extra_args);
            Some(shape_node(ir, "IRTrace", &ids, ""))
        }
        Stmt::Expr { expr } => shape_expr(ir, *expr),
        // IRBreak/IRContinue are not in `_CHILD_ATTRS` either.
        Stmt::Break | Stmt::Continue { .. } => None,
        // Everything else has no enumerable shape for this pass.
        _ => None,
    }
}

fn shape_node(ir: &Ir, tag: &str, exprs: &[ExprId], extra: &str) -> String {
    let mut parts = String::new();
    for (i, &e) in exprs.iter().enumerate() {
        if i > 0 {
            parts.push(',');
        }
        parts.push_str(&shape_expr(ir, e).unwrap_or_else(|| "-".to_string()));
    }
    format!("{tag}[{extra}]({parts})")
}

fn shape_expr(ir: &Ir, e: ExprId) -> Option<String> {
    match &ir[e] {
        Expr::Const { value } => {
            if matches!(value, Const::Int(_)) {
                Some("int#".to_string())
            } else {
                Some(format!("const({value:?})"))
            }
        }
        Expr::Local { local } => Some(format!("local({})", ir[*local].name)),
        Expr::Arithmetic { op, left, right, .. } => {
            let mut parts = shape_expr(ir, *left)?;
            parts.push(',');
            parts.push_str(&shape_expr(ir, *right)?);
            Some(format!("IRArithmetic[{op:?}]({parts})"))
        }
        Expr::Bool { op, left, right } => {
            let mut parts = String::new();
            for e in [left, right] {
                let s = match e {
                    Some(e) => shape_expr(ir, *e)?,
                    None => "-".to_string(),
                };
                if !parts.is_empty() {
                    parts.push(',');
                }
                parts.push_str(&s);
            }
            Some(format!("IRBoolExpr[{op:?}]({parts})"))
        }
        Expr::ArrayAccess { array, index, .. } => {
            let mut parts = shape_expr(ir, *array)?;
            parts.push(',');
            parts.push_str(&shape_expr(ir, *index)?);
            Some(format!("IRArrayAccess({parts})"))
        }
        Expr::Field { target, name, .. } => {
            let inner = shape_expr(ir, *target)?;
            Some(format!("IRField[{name}]({inner})"))
        }
        Expr::Cast { expr, .. } => {
            let inner = shape_expr(ir, *expr)?;
            Some(format!("IRCast({inner})"))
        }
        Expr::Call { target, args, .. } => {
            let mut parts = String::new();
            parts.push_str(&match target {
                Some(t) => shape_expr(ir, *t)?,
                None => "-".to_string(),
            });
            for a in args {
                if !parts.is_empty() {
                    parts.push(',');
                }
                parts.push_str(&shape_expr(ir, *a)?);
            }
            Some(format!("IRCall({parts})"))
        }
        Expr::New { args, .. } => {
            let mut parts = String::new();
            for a in args {
                if !parts.is_empty() {
                    parts.push(',');
                }
                parts.push_str(&shape_expr(ir, *a)?);
            }
            Some(format!("IRNew({parts})"))
        }
        Expr::Ref { target } => {
            let inner = shape_expr(ir, *target)?;
            Some(format!("IRRef({inner})"))
        }
        Expr::ArrayLiteral { elements, .. } => {
            let mut parts = String::new();
            for a in elements {
                if !parts.is_empty() {
                    parts.push(',');
                }
                parts.push_str(&shape_expr(ir, *a)?);
            }
            Some(format!("IRArrayLiteral({parts})"))
        }
        Expr::StringConvert { value } => {
            let inner = shape_expr(ir, *value)?;
            Some(format!("IRStringConvert({inner})"))
        }
        // IRNeg/IRNot have no crashlink counterpart in `_CHILD_ATTRS`.
        Expr::Neg { .. } | Expr::Not { .. } => None,
        // No enumerable shape (mirrors crashlink's missing _CHILD_ATTRS entry
        // producing `TypeName[-]` — but only for nodes it knows; unknown kinds
        // yield None so runs break).
        _ => None,
    }
}

/// Collect the `ExprId`s of integer constants in `s`, in crashlink's
/// `_constants` traversal order.
fn collect_int_consts_stmt(ir: &Ir, s: StmtId, out: &mut Vec<ExprId>) {
    match &ir[s] {
        Stmt::Block(list) => {
            for &c in list {
                collect_int_consts_stmt(ir, c, out);
            }
        }
        Stmt::Assign { target, value } => {
            collect_int_consts_expr(ir, *target, out);
            collect_int_consts_expr(ir, *value, out);
        }
        Stmt::Expr { expr } => collect_int_consts_expr(ir, *expr, out),
        Stmt::Return { value } => {
            if let Some(v) = value {
                collect_int_consts_expr(ir, *v, out);
            }
        }
        Stmt::Throw { value } => collect_int_consts_expr(ir, *value, out),
        Stmt::Trace {
            msg, extra_args, ..
        } => {
            collect_int_consts_expr(ir, *msg, out);
            for &a in extra_args {
                collect_int_consts_expr(ir, a, out);
            }
        }
        Stmt::Conditional {
            cond,
            then_blk,
            else_blk,
        } => {
            collect_int_consts_expr(ir, *cond, out);
            collect_int_consts_stmt(ir, *then_blk, out);
            collect_int_consts_stmt(ir, *else_blk, out);
        }
        Stmt::While { cond, body, .. } => {
            collect_int_consts_expr(ir, *cond, out);
            collect_int_consts_stmt(ir, *body, out);
        }
        Stmt::RefSet { reference, value } => {
            collect_int_consts_expr(ir, *reference, out);
            collect_int_consts_expr(ir, *value, out);
        }
        _ => {}
    }
}

fn collect_int_consts_expr(ir: &Ir, e: ExprId, out: &mut Vec<ExprId>) {
    match &ir[e] {
        Expr::Const {
            value: Const::Int(_),
        } => out.push(e),
        Expr::Const { .. } => {}
        _ => {
            // Walk children in the same order `_CHILD_ATTRS` implies.
            for c in shape_children_expr(ir, e) {
                collect_int_consts_expr(ir, c, out);
            }
        }
    }
}

/// Children of an expression in crashlink's `_CHILD_ATTRS` order, or empty
/// for leaf/unlisted kinds.
fn shape_children_expr(ir: &Ir, e: ExprId) -> Vec<ExprId> {
    match &ir[e] {
        Expr::Arithmetic { left, right, .. } => vec![*left, *right],
        Expr::Bool { left, right, .. } => [left, right].into_iter().flatten().copied().collect(),
        Expr::ArrayAccess { array, index, .. } => vec![*array, *index],
        Expr::Field { target, .. } => vec![*target],
        Expr::Cast { expr, .. } => vec![*expr],
        Expr::Call { target, args, .. } => {
            let mut v = Vec::with_capacity(1 + args.len());
            if let Some(t) = target {
                v.push(*t);
            }
            v.extend_from_slice(args);
            v
        }
        Expr::New { args, .. } => args.clone(),
        Expr::Ref { target } => vec![*target],
        Expr::ArrayLiteral { elements, .. } => elements.clone(),
        Expr::StringConvert { value } => vec![*value],
        Expr::Neg { expr } | Expr::Not { expr } => vec![*expr],
        _ => Vec::new(),
    }
}

/// Whether every iteration of one unrolled loop comes from the same source
/// lines (crashlink's `_copies_share_source_lines`).
fn copies_share_source_lines(
    ctx: &PassCtx,
    stmts: &[StmtId],
    start: usize,
    period: usize,
    copies: usize,
) -> bool {
    let Some(debug) = ctx.func.debug_info.as_ref() else {
        return false;
    };
    let mut signatures: Vec<Vec<u32>> = Vec::with_capacity(copies);
    for k in 0..copies {
        let group = &stmts[start + k * period..start + (k + 1) * period];
        let mut signature = Vec::new();
        for &s in group {
            let mut lines: Vec<u32> = ctx
                .ir
                .stmt_src_op(s)
                .and_then(|op| debug.get(op as usize))
                .map(|&(_, line)| line as u32)
                .into_iter()
                .collect();
            lines.sort_unstable();
            // crashlink collects one entry per src op; approximate with the
            // single recorded op per statement (our stmt_src is per-statement).
            signature.extend(lines);
        }
        signatures.push(signature);
    }
    signatures.windows(2).all(|w| w[0] == w[1])
}

/// Replace int constants in `group`'s statements (in `_constants` order)
/// with induction expressions `elem*step+base` per `steps`.
fn rebuild_group(
    ctx: &mut PassCtx,
    group: &[StmtId],
    consts: &[ExprId],
    steps: &[i64],
    elem: LocalId,
) -> Vec<StmtId> {
    // Map each const ExprId to its replacement expression.
    let mut repl: std::collections::HashMap<ExprId, ExprId> = std::collections::HashMap::new();
    for (i, &c) in consts.iter().enumerate() {
        let step = steps[i];
        if step == 0 {
            continue;
        }
        let base = int_const(ctx.ir, c).unwrap_or(0);
        repl.insert(c, induction_expr(ctx, elem, base, step));
    }
    group.iter().map(|&s| rebuild_stmt(ctx, s, &repl)).collect()
}

fn induction_expr(ctx: &mut PassCtx, elem: LocalId, base: i64, step: i64) -> ExprId {
    let elem_e = ctx.ir.push_expr(Expr::Local { local: elem });
    let mut term = elem_e;
    if step != 1 {
        let step_e = ctx
            .ir
            .push_expr(Expr::Const {
                value: Const::Int(step as i32),
            });
        term = ctx.ir.push_expr(Expr::Arithmetic {
            op: crate::ir::ArithOp::Mul,
            left: term,
            right: step_e,
            step: false,
        });
    }
    if base != 0 {
        let base_e = ctx
            .ir
            .push_expr(Expr::Const {
                value: Const::Int(base as i32),
            });
        term = ctx.ir.push_expr(Expr::Arithmetic {
            op: crate::ir::ArithOp::Add,
            left: term,
            right: base_e,
            step: false,
        });
    }
    term
}

fn rebuild_expr(ctx: &mut PassCtx, e: ExprId, repl: &std::collections::HashMap<ExprId, ExprId>) -> ExprId {
    if let Some(&r) = repl.get(&e) {
        return r;
    }
    // Rebuild children in place on a clone so shared nodes aren't mutated.
    let mut ex = ctx.ir.exprs[e.0 as usize].clone();
    let children = shape_children_expr(ctx.ir, e);
    if children.is_empty() {
        return e;
    }
    // We must map children through the same accessor used for reads. Since
    // shape_children_expr mirrors expr_child order, rebuild via expr_child_mut.
    let mut i = 0;
    loop {
        let Some(slot) = util::expr_child_mut(&mut ex, i) else {
            break;
        };
        let c = *slot;
        *slot = rebuild_expr(ctx, c, repl);
        i += 1;
    }
    ctx.ir.push_expr(ex)
}

fn rebuild_stmt(ctx: &mut PassCtx, s: StmtId, repl: &std::collections::HashMap<ExprId, ExprId>) -> StmtId {
    match ctx.ir[s].clone() {
        Stmt::Block(list) => {
            let list = list.iter().map(|&c| rebuild_stmt(ctx, c, repl)).collect();
            ctx.ir.push_stmt(Stmt::Block(list))
        }
        other => {
            // Rebuild expression children; statement children (blocks) are
            // shared because `_rebuild` in crashlink copy.copy's the node and
            // shares child *expressions* but copies child *statements* only
            // for IRBlock. Our arena children are StmtIds; mirror by cloning
            // block children too.
            let mut st = other;
            // Rebuild expr operands via stmt_expr_mut slots.
            let mut i = 0;
            loop {
                let Some(slot) = util::stmt_expr_mut(&mut st, i) else {
                    break;
                };
                let c = *slot;
                *slot = rebuild_expr(ctx, c, repl);
                i += 1;
            }
            // Rebuild nested statement blocks (Conditional/While bodies etc.).
            // child_stmts order matches the stmt's block fields; rebuild each.
            let kids = ctx.ir.child_stmts(s);
            if !kids.is_empty() {
                let new_kids: Vec<StmtId> = kids.iter().map(|&k| rebuild_stmt(ctx, k, repl)).collect();
                assign_child_stmts(&mut st, &new_kids);
            }
            ctx.ir.push_stmt(st)
        }
    }
}

/// Replace the block children of `st` (in `child_stmts` order) with `kids`.
fn assign_child_stmts(st: &mut Stmt, kids: &[StmtId]) {
    match st {
        Stmt::Conditional {
            then_blk, else_blk, ..
        } => {
            *then_blk = kids[0];
            *else_blk = kids[1];
        }
        Stmt::While { body, .. } | Stmt::ForEach { body, .. } | Stmt::IntRange { body, .. } => {
            *body = kids[0];
        }
        Stmt::PrimitiveLoop { cond, body } => {
            *cond = kids[0];
            *body = kids[1];
        }
        Stmt::TryCatch {
            try_blk,
            catch_blk,
            extra_catches,
            ..
        } => {
            *try_blk = kids[0];
            *catch_blk = kids[1];
            for (i, (_, b)) in extra_catches.iter_mut().enumerate() {
                *b = kids[2 + i];
            }
        }
        Stmt::Switch { cases, default, .. } => {
            for (i, (_, b)) in cases.iter_mut().enumerate() {
                *b = kids[i];
            }
            *default = kids[cases.len()];
        }
        _ => {}
    }
}

/// `build_loop` for `IRUnrolledLoopRerollOptimizer`: returns the new
/// `Stmt::IntRange` id, or `None`.
fn build_unrolled_loop(
    ctx: &mut PassCtx,
    stmts: &[StmtId],
    start: usize,
    period: usize,
    copies: usize,
    used_names: &mut HashSet<Box<str>>,
) -> Option<StmtId> {
    let groups: Vec<&[StmtId]> = (0..copies)
        .map(|k| &stmts[start + k * period..start + (k + 1) * period])
        .collect();
    let mut constant_lists: Vec<Vec<ExprId>> = Vec::with_capacity(copies);
    for g in &groups {
        let mut v = Vec::new();
        for &s in g.iter() {
            collect_int_consts_stmt(ctx.ir, s, &mut v);
        }
        constant_lists.push(v);
    }
    let first_len = constant_lists[0].len();
    if constant_lists[1..]
        .iter()
        .any(|c| c.len() != first_len)
    {
        return None;
    }
    let mut steps: Vec<i64> = Vec::with_capacity(first_len);
    for pos in 0..first_len {
        let mut values: Vec<i64> = Vec::with_capacity(copies);
        for cl in &constant_lists {
            let e = cl[pos];
            values.push(int_const(ctx.ir, e)?);
        }
        let base = values[0];
        let step = values[1] - base;
        if !(0..copies).all(|k| values[k] - base == step * k as i64) {
            return None;
        }
        steps.push(step);
    }
    if !steps.iter().any(|&s| s != 0) {
        return None;
    }
    // Fresh induction local of type I32.
    let elem = fresh_induction_local(ctx, used_names);
    // Rebuild group 0's statements, replacing constants per `steps`.
    let body_stmts = rebuild_group(ctx, groups[0], &constant_lists[0], &steps, elem);
    let body_blk = ctx.ir.push_stmt(Stmt::Block(body_stmts));
    let zero = ctx.ir.push_expr(Expr::Const {
        value: Const::Int(0),
    });
    let end = ctx.ir.push_expr(Expr::Const {
        value: Const::Int(copies as i32),
    });
    Some(ctx.ir.push_stmt(Stmt::IntRange {
        elem,
        start: zero,
        end,
        body: body_blk,
        comment: None,
    }))
}

fn fresh_induction_local(ctx: &mut PassCtx, used: &mut HashSet<Box<str>>) -> LocalId {
    const BASES: [&str; 3] = ["i", "j", "k"];
    let mut suffix = 0u32;
    loop {
        for base in BASES {
            let name: Box<str> = if suffix == 0 {
                base.into()
            } else {
                format!("{base}{suffix}").into()
            };
            if !used.contains(&name) {
                used.insert(name.clone());
                return ctx.ir.push_local(Local {
                    name,
                    debug_name: None,
                    reg: u32::MAX,
                    version: 0,
                    ty: ctx.tt.i32,
                    defining_op: None,
                    flags: LocalFlags::default(),
                    array_elem: None,
                    native_elem: None,
                });
            }
        }
        suffix += 1;
    }
}

fn run_lengths(shapes: &[Option<String>]) -> Vec<usize> {
    let mut runs = vec![0usize; shapes.len() + 1];
    for i in (0..shapes.len()).rev() {
        runs[i] = if shapes[i].is_some() { runs[i + 1] + 1 } else { 0 };
    }
    runs
}

/// Port of `IRUnrolledLoopRerollOptimizer` (same pipeline slot as
/// [`loop_reroll`], immediately after it).
pub fn unrolled_loop_reroll(ctx: &mut PassCtx) -> bool {
    // Collect every local name in use so induction variables never shadow.
    let mut used: HashSet<Box<str>> = ctx.ir.locals.iter().map(|l| l.name.clone()).collect();
    for e in &ctx.ir.exprs {
        if let Expr::Local { local } = e {
            used.insert(ctx.ir[*local].name.clone());
        }
    }
    let mut changed = false;
    let blocks: Vec<StmtId> = util::reachable_stmts(ctx.ir)
        .into_iter()
        .filter(|&s| matches!(ctx.ir[s], Stmt::Block(_)))
        .collect();
    for block in blocks {
        let mut stmts = ctx.ir.block(block).to_vec();
        let mut shapes: Vec<Option<String>> = stmts.iter().map(|&s| shape_stmt(ctx.ir, s)).collect();
        let mut runs = run_lengths(&shapes);
        let mut start = 0usize;
        while start < stmts.len() {
            if let Some((consumed, loop_stmt)) =
                try_unrolled_reroll(ctx, &stmts, start, &shapes, runs[start], &mut used)
            {
                // Splice the loop in, mirroring crashlink's list rebuild.
                let mut new_stmts = stmts[..start].to_vec();
                new_stmts.push(loop_stmt);
                new_stmts.extend_from_slice(&stmts[start + consumed..]);
                stmts = new_stmts;
                let mut new_shapes = shapes[..start].to_vec();
                new_shapes.push(None);
                new_shapes.extend_from_slice(&shapes[start + consumed..]);
                shapes = new_shapes;
                runs = run_lengths(&shapes);
                changed = true;
            }
            start += 1;
        }
        *ctx.ir.block_mut(block) = stmts;
    }
    changed
}

/// `try_reroll` for `IRUnrolledLoopRerollOptimizer`.
fn try_unrolled_reroll(
    ctx: &mut PassCtx,
    stmts: &[StmtId],
    start: usize,
    shapes: &[Option<String>],
    run: usize,
    used: &mut HashSet<Box<str>>,
) -> Option<(usize, StmtId)> {
    let available = stmts.len() - start;
    if available < MIN_COPIES || run < MIN_COPIES {
        return None;
    }
    let max_period = MAX_PERIOD.min(run / MIN_COPIES);
    for period in 1..=max_period {
        let mut copies = 1usize;
        while (copies + 1) * period <= run
            && shapes[start + (copies - 1) * period..start + copies * period]
                == shapes[start + copies * period..start + (copies + 1) * period]
        {
            copies += 1;
        }
        if copies < MIN_COPIES || period * copies < MIN_STATEMENTS {
            continue;
        }
        if !copies_share_source_lines(ctx, stmts, start, period, copies) {
            continue;
        }
        if let Some(loop_stmt) = build_unrolled_loop(ctx, stmts, start, period, copies, used) {
            return Some((period * copies, loop_stmt));
        }
    }
    None
}

pub fn unrolled_loop_reroll_gate(ctx: &PassCtx) -> bool {
    ctx.ir
        .stmts
        .iter()
        .any(|s| matches!(s, Stmt::Assign { .. }))
}

// ---------------------------------------------------------------------------
// IRForEachLoopOptimizer / IRIntRangeLoopOptimizer
// ---------------------------------------------------------------------------

/// `idx = idx + 1` (optionally cast), with constant 1.
fn is_index_increment(ir: &Ir, s: StmtId, idx: LocalId) -> bool {
    let Stmt::Assign { target, value } = ir[s] else {
        return false;
    };
    if !matches!(ir[target], Expr::Local { local: l } if l == idx) {
        return false;
    }
    let e = strip_one_cast(ir, value);
    let Expr::Arithmetic {
        op: crate::ir::ArithOp::Add,
        left,
        right,
        ..
    } = ir[e]
    else {
        return false;
    };
    if !matches!(ir[left], Expr::Local { local: l } if l == idx) {
        return false;
    }
    int_const(ir, right) == Some(1)
}

/// `arr.length` or `arr.get_length()` on an `Array<Dynamic>` -> the array.
fn length_of(ctx: &PassCtx, e: ExprId) -> Option<ExprId> {
    match &ctx.ir[e] {
        Expr::Field { target, name, .. } if &**name == "length" => Some(*target),
        Expr::Call {
            kind: crate::ir::CallKind::Func,
            target: Some(t),
            args,
            ..
        } if args.len() == 1 => {
            if let Expr::Const {
                value: Const::Fun(f),
            } = ctx.ir[*t]
            {
                if util::full_func_name(ctx.code, f) == "hl.types.ArrayDyn.get_length" {
                    return Some(args[0]);
                }
            }
            None
        }
        _ => None,
    }
}

fn is_array_dyn(ctx: &PassCtx, e: ExprId) -> bool {
    let ty = ctx.ty(e);
    match &ctx.code[ty] {
        Type::Obj(o) => &*ctx.code[o.name] == "hl.types.ArrayDyn",
        _ => false,
    }
}

/// `(array, index)` of `arr[i]` or `arr.getDyn(i)` on an `Array<Dynamic>`.
fn element_read(ctx: &PassCtx, e: ExprId) -> Option<(ExprId, ExprId)> {
    match &ctx.ir[e] {
        Expr::ArrayAccess { array, index, .. } => Some((*array, *index)),
        Expr::Call {
            kind: crate::ir::CallKind::Method,
            target: Some(t),
            args,
            ..
        } if args.len() == 1 => {
            if let Expr::Field {
                target: arr,
                name,
                ..
            } = &ctx.ir[*t]
            {
                if &**name == "getDyn" && is_array_dyn(ctx, *arr) {
                    return Some((*arr, args[0]));
                }
            }
            None
        }
        _ => None,
    }
}

/// `try_convert` for `IRForEachLoopOptimizer`: returns
/// `(elem, idx, array, rest)` on success.
fn try_for_each(
    ctx: &mut PassCtx,
    _loop_stmt: StmtId,
    cond: ExprId,
    body: StmtId,
) -> Option<(LocalId, LocalId, ExprId, Vec<StmtId>)> {
    let Expr::Bool { op, left, right, .. } = ctx.ir[cond] else {
        return None;
    };
    let (idx, arr) = match op {
        crate::ir::BoolOp::Lt => {
            let l = util::as_local(ctx.ir, left?)?;
            let a = length_of(ctx, right?)?;
            (l, a)
        }
        crate::ir::BoolOp::Gt => {
            let r = util::as_local(ctx.ir, right?)?;
            let a = length_of(ctx, left?)?;
            (r, a)
        }
        _ => return None,
    };
    if ctx.is_user_local(idx) {
        return None;
    }
    let body_stmts = ctx.ir.block(body).to_vec();
    if body_stmts.len() < 2 {
        return None;
    }
    // Snapshot lowering: `snap = idx; idx++; elem = arr[snap];` vs plain
    // `elem = arr[idx]; idx++;`.
    let (access_index, access_stmt_idx, rest_start) = {
        let first = body_stmts[0];
        let second = body_stmts[1];
        let is_snap = body_stmts.len() >= 3
            && matches!(ctx.ir[first], Stmt::Assign { target, value } if {
                matches!(ctx.ir[target], Expr::Local { local: l } if l != idx)
                    && matches!(ctx.ir[value], Expr::Local { local: l } if l == idx)
            })
            && {
                let Stmt::Assign { target, .. } = ctx.ir[first] else {
                    unreachable!()
                };
                let Expr::Local { local: snap } = ctx.ir[target] else {
                    unreachable!()
                };
                !ctx.is_user_local(snap) && is_index_increment(ctx.ir, second, idx)
            };
        if is_snap {
            let Stmt::Assign { target, .. } = ctx.ir[first] else {
                unreachable!()
            };
            let Expr::Local { local: snap } = ctx.ir[target] else {
                unreachable!()
            };
            (snap, 2usize, 3usize)
        } else {
            if !is_index_increment(ctx.ir, second, idx) {
                return None;
            }
            (idx, 0usize, 2usize)
        }
    };
    let _ = access_stmt_idx;
    let access_stmt = body_stmts[access_stmt_idx];
    let Stmt::Assign {
        target: elem_target,
        value: access_value,
    } = ctx.ir[access_stmt]
    else {
        return None;
    };
    let Expr::Local { local: elem } = ctx.ir[elem_target] else {
        return None;
    };
    let Some((read_arr, read_idx)) = element_read(ctx, access_value) else {
        return None;
    };
    if read_arr != arr || util::as_local(ctx.ir, read_idx) != Some(access_index) {
        return None;
    }
    let rest = body_stmts[rest_start..].to_vec();
    for &s in &rest {
        if stmt_reads_local(ctx.ir, s, idx, true) {
            return None;
        }
        if access_index != idx && stmt_reads_local(ctx.ir, s, access_index, true) {
            return None;
        }
        if stmt_assigns_local(ctx.ir, s, elem) {
            return None;
        }
    }
    if let Some(al) = util::as_local(ctx.ir, arr) {
        for &s in &body_stmts {
            if stmt_assigns_local(ctx.ir, s, al) {
                return None;
            }
        }
    } else {
        for &s in &body_stmts {
            if stmt_assigns_expr(ctx.ir, s, arr) {
                return None;
            }
        }
    }
    Some((elem, idx, arr, rest))
}

/// Port of `IRForEachLoopOptimizer` (same late loop slot, after
/// [`unrolled_loop_reroll`]).
pub fn for_each_loop(ctx: &mut PassCtx) -> bool {
    let mut changed = false;
    loop {
        let mut made = false;
        let blocks: Vec<StmtId> = util::reachable_stmts(ctx.ir)
            .into_iter()
            .filter(|&s| matches!(ctx.ir[s], Stmt::Block(_)))
            .collect();
        for block in blocks {
            let stmts = ctx.ir.block(block).to_vec();
            let mut out: Vec<StmtId> = Vec::with_capacity(stmts.len());
            let mut i = 0;
            while i < stmts.len() {
                let s = stmts[i];
                let converted = match ctx.ir[s] {
                    Stmt::While { cond, body, .. } => try_for_each(ctx, s, cond, body),
                    _ => None,
                };
                if let Some((elem, idx, arr, rest)) = converted {
                    let body_blk = ctx.ir.push_stmt(Stmt::Block(rest));
                    let foreach = ctx.ir.push_stmt(Stmt::ForEach {
                        elem,
                        array: arr,
                        body: body_blk,
                        comment: None,
                    });
                    // Remove the closest preceding safe `idx = <const>` init.
                    let mut j = out.len();
                    while j > 0 {
                        j -= 1;
                        let prev = out[j];
                        if let Some((l, v)) = assign_local_target(ctx.ir, prev) {
                            if l == idx {
                                if int_const(ctx.ir, v).is_some()
                                    && !expr_reads_local(ctx.ir, v, idx, true)
                                {
                                    out.remove(j);
                                }
                                break;
                            }
                        }
                        if stmt_reads_local(ctx.ir, prev, idx, true) {
                            break;
                        }
                    }
                    // Inline a compiler-temp iterable used only by this loop.
                    if let Some(arr_local) = util::as_local(ctx.ir, arr) {
                        if !ctx.is_user_local(arr_local) {
                            let mut j = out.len();
                            while j > 0 {
                                j -= 1;
                                let prev = out[j];
                                let is_def = matches!(ctx.ir[prev], Stmt::Assign { target, .. } if {
                                    matches!(ctx.ir[target], Expr::Local { local: l } if l == arr_local)
                                });
                                if !is_def {
                                    continue;
                                }
                                let intervening = &out[j + 1..];
                                let body_blk_id = foreach; // body already built
                                let _ = body_blk_id;
                                let body_stmts: Vec<StmtId> =
                                    ctx.ir.block(body_blk_of(ctx.ir, foreach)).to_vec();
                                let reads_between = intervening
                                    .iter()
                                    .any(|&t| stmt_reads_local(ctx.ir, t, arr_local, true));
                                let writes_between = intervening
                                    .iter()
                                    .any(|&t| stmt_assigns_local(ctx.ir, t, arr_local));
                                let reads_body = body_stmts
                                    .iter()
                                    .any(|&t| stmt_reads_local(ctx.ir, t, arr_local, true));
                                let writes_body = body_stmts
                                    .iter()
                                    .any(|&t| stmt_assigns_local(ctx.ir, t, arr_local));
                                if reads_between || writes_between || reads_body || writes_body {
                                    break;
                                }
                                let Stmt::Assign { value, .. } = ctx.ir[prev] else {
                                    break;
                                };
                                if let Stmt::ForEach { array, .. } = &mut ctx.ir.stmts[foreach.0 as usize] {
                                    *array = value;
                                }
                                out.remove(j);
                                break;
                            }
                        }
                    }
                    out.push(foreach);
                    i += 1;
                    made = true;
                    changed = true;
                    continue;
                }
                out.push(s);
                i += 1;
            }
            *ctx.ir.block_mut(block) = out;
        }
        if !made {
            break;
        }
    }
    changed
}

fn assign_local_target(ir: &Ir, s: StmtId) -> Option<(LocalId, ExprId)> {
    util::assign_local_target(ir, s)
}

fn body_blk_of(ir: &Ir, foreach: StmtId) -> StmtId {
    match ir[foreach] {
        Stmt::ForEach { body, .. } => body,
        _ => unreachable!(),
    }
}

pub fn for_each_loop_gate(ctx: &PassCtx) -> bool {
    ctx.ir
        .stmts
        .iter()
        .any(|s| matches!(s, Stmt::While { .. }))
}

// ---------------------------------------------------------------------------
// IRIntRangeLoopOptimizer
// ---------------------------------------------------------------------------

fn header_has_boundary_op(ctx: &PassCtx, loop_stmt: StmtId) -> bool {
    // Collect op indices behind the loop's source ops. We approximate
    // crashlink's `loop.src_op_idxs` with the recorded provenance ops of the
    // loop statement and its condition/body blocks.
    let mut ops: Vec<u32> = Vec::new();
    collect_src_ops(ctx.ir, loop_stmt, &mut ops);
    ops.iter().any(|&i| {
        let Some(op) = ctx.func.ops.get(i as usize) else {
            return false;
        };
        // crashlink: `name in ("Field", "NullCheck", "ArraySize") or
        // name.startswith("Call")` over the loop's own src op indices.
        let name = op.name();
        name == "Field" || name == "NullCheck" || name == "ArraySize" || name.starts_with("Call")
    })
}

fn collect_src_ops(ir: &Ir, s: StmtId, out: &mut Vec<u32>) {
    if let Some(op) = ir.stmt_src_op(s) {
        out.push(op);
    }
    for e in ir.child_exprs(s) {
        if let Some(op) = ir.expr_src_op(e) {
            out.push(op);
        }
    }
    for &c in &ir.child_stmts(s) {
        collect_src_ops(ir, c, out);
    }
}

/// `try_convert` for `IRIntRangeLoopOptimizer`: returns
/// `(elem, idx, end, rest)`.
fn try_int_range(
    ctx: &mut PassCtx,
    cond: ExprId,
    body: StmtId,
    loop_stmt: StmtId,
) -> Option<(LocalId, LocalId, ExprId, Vec<StmtId>)> {
    let Expr::Bool { op, left, right, .. } = ctx.ir[cond] else {
        return None;
    };
    let (idx, end_expr) = match op {
        crate::ir::BoolOp::Lt => (util::as_local(ctx.ir, left?)?, right?),
        crate::ir::BoolOp::Gt => (util::as_local(ctx.ir, right?)?, left?),
        _ => return None,
    };
    if ctx.is_user_local(idx) {
        return None;
    }
    if header_has_boundary_op(ctx, loop_stmt) {
        return None;
    }
    let body_stmts = ctx.ir.block(body).to_vec();
    if body_stmts.len() < 2 {
        return None;
    }
    let first = body_stmts[0];
    let Stmt::Assign {
        target: elem_target,
        value: elem_value,
    } = ctx.ir[first]
    else {
        return None;
    };
    let Expr::Local { local: elem } = ctx.ir[elem_target] else {
        return None;
    };
    if elem == idx || !matches!(ctx.ir[elem_value], Expr::Local { local: l } if l == idx) {
        return None;
    }
    if !is_index_increment(ctx.ir, body_stmts[1], idx) {
        return None;
    }
    let rest = body_stmts[2..].to_vec();
    for &s in &rest {
        if stmt_reads_local(ctx.ir, s, idx, true) {
            return None;
        }
        if stmt_assigns_local(ctx.ir, s, elem) {
            return None;
        }
    }
    // The bound must be loop-invariant.
    for &s in &body_stmts {
        if let Some(el) = util::as_local(ctx.ir, end_expr) {
            if stmt_assigns_local(ctx.ir, s, el) {
                return None;
            }
        }
        if let Expr::Field { target, .. } = ctx.ir[end_expr] {
            if let Some(tl) = util::as_local(ctx.ir, target) {
                if stmt_assigns_local(ctx.ir, s, tl) {
                    return None;
                }
            }
        }
    }
    Some((elem, idx, end_expr, rest))
}

/// Port of `IRIntRangeLoopOptimizer` (same late loop slot, after
/// [`for_each_loop`]).
pub fn int_range_loop(ctx: &mut PassCtx) -> bool {
    let mut changed = false;
    loop {
        let mut made = false;
        let blocks: Vec<StmtId> = util::reachable_stmts(ctx.ir)
            .into_iter()
            .filter(|&s| matches!(ctx.ir[s], Stmt::Block(_)))
            .collect();
        for block in blocks {
            let stmts = ctx.ir.block(block).to_vec();
            let mut out: Vec<StmtId> = Vec::with_capacity(stmts.len());
            let mut i = 0;
            while i < stmts.len() {
                let s = stmts[i];
                let converted = match ctx.ir[s] {
                    Stmt::While { cond, body, .. } => try_int_range(ctx, cond, body, s),
                    _ => None,
                };
                if let Some((elem, idx, end, rest)) = converted {
                    let body_blk = ctx.ir.push_stmt(Stmt::Block(rest));
                    // `start` defaults to the index local; the preceding
                    // `idx = start` init is folded in below.
                    let idx_e = ctx.ir.push_expr(Expr::Local { local: idx });
                    let mut range = ctx.ir.push_stmt(Stmt::IntRange {
                        elem,
                        start: idx_e,
                        end,
                        body: body_blk,
                        comment: None,
                    });
                    // Find closest preceding `idx = expr` and adopt it as
                    // the range start, provided nothing between reads idx.
                    let mut j = out.len();
                    while j > 0 {
                        j -= 1;
                        let prev = out[j];
                        if let Some((l, v)) = assign_local_target(ctx.ir, prev) {
                            if l == idx {
                                if !expr_reads_local(ctx.ir, v, idx, true) {
                                    if let Stmt::IntRange { start, .. } =
                                        &mut ctx.ir.stmts[range.0 as usize]
                                    {
                                        *start = v;
                                    }
                                    out.remove(j);
                                }
                                break;
                            }
                        }
                        if stmt_reads_local(ctx.ir, prev, idx, true) {
                            break;
                        }
                    }
                    let _ = &mut range;
                    out.push(range);
                    i += 1;
                    made = true;
                    changed = true;
                    continue;
                }
                out.push(s);
                i += 1;
            }
            *ctx.ir.block_mut(block) = out;
        }
        if !made {
            break;
        }
    }
    changed
}

pub fn int_range_loop_gate(ctx: &PassCtx) -> bool {
    ctx.ir
        .stmts
        .iter()
        .any(|s| matches!(s, Stmt::While { .. }))
}
