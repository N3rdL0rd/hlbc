//! Switch-recovery passes, ported from crashlink's `decomp/opt/switches.py`:
//!
//! * [`int_switch`] — `IRIntSwitchOptimizer`: rebuild `switch (x)` from
//!   lowered chains of integer `==`/`!=` conditionals.
//! * [`enum_switch`] — `IREnumSwitchOptimizer`: turn switches on enum
//!   indices into switches on the enum value with constructor patterns.
//!
//! Pipeline slots (crashlink `IRFunction.optimizers`): `int_switch` runs in
//! the late string/switch slot (after `StringConcatFolder`, before
//! `TerminalValueInliner`); `enum_switch` runs at the very end, after
//! `ArrayGuardResidueEliminator`/`TypedCatchOptimizer` and before
//! `GuardClauseNormalizer`.

use std::collections::{HashMap, HashSet};

use hlbc::types::{RefType, Type};

use crate::ir::*;
use crate::opt::util;
use crate::opt::PassCtx;

fn int_const(ir: &Ir, e: ExprId) -> Option<i64> {
    match ir[e] {
        Expr::Const {
            value: Const::Int(v),
        } => Some(v as i64),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Shared small readers (crashlink's `_expr_reads_local`, `_stmt_reads_local`,
// `_stmt_assigns_local`, `_mentions`, `_mentions_outside`)
// ---------------------------------------------------------------------------

fn expr_reads(ir: &Ir, e: ExprId, local: LocalId) -> bool {
    if matches!(ir[e], Expr::Local { local: l } if l == local) {
        return true;
    }
    ir.child_expr_exprs(e)
        .into_iter()
        .any(|c| expr_reads(ir, c, local))
}

/// crashlink's `_mentions`: any local in `names` appears anywhere under `s`
/// (assignment targets count — `IRAssign.get_children` includes the target).
fn stmt_mentions_names(ir: &Ir, s: StmtId, names: &HashSet<LocalId>) -> bool {
    let mut stack = vec![s];
    let mut seen = HashSet::new();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        for e in ir.child_exprs(id) {
            if expr_mentions_names(ir, e, names) {
                return true;
            }
        }
        stack.extend(ir.child_stmts(id));
    }
    false
}

fn expr_mentions_names(ir: &Ir, e: ExprId, names: &HashSet<LocalId>) -> bool {
    if matches!(ir[e], Expr::Local { local: l } if names.contains(&l)) {
        return true;
    }
    ir.child_expr_exprs(e)
        .into_iter()
        .any(|c| expr_mentions_names(ir, c, names))
}

/// `_mentions_outside`: whether `name` appears under `root` outside
/// `excluded` (plus optional `extra_excluded`).
fn mentions_outside(
    ir: &Ir,
    root: StmtId,
    name: LocalId,
    excluded: &HashSet<StmtId>,
    excluded_exprs: &HashSet<ExprId>,
    extra_excluded: Option<StmtId>,
) -> bool {
    let mut ex = excluded.clone();
    if let Some(e) = extra_excluded {
        ex.insert(e);
    }
    let mut seen = HashSet::new();
    fn visit(
        ir: &Ir,
        s: StmtId,
        name: LocalId,
        ex: &HashSet<StmtId>,
        ex_exprs: &HashSet<ExprId>,
        seen: &mut HashSet<StmtId>,
    ) -> bool {
        if seen.contains(&s) || ex.contains(&s) {
            return false;
        }
        seen.insert(s);
        for e in ir.child_exprs(s) {
            if ex_exprs.contains(&e) {
                continue;
            }
            if expr_reads(ir, e, name) {
                return true;
            }
        }
        ir.child_stmts(s)
            .iter()
            .any(|&c| visit(ir, c, name, ex, ex_exprs, seen))
    }
    visit(ir, root, name, &ex, excluded_exprs, &mut seen)
}

/// Inverse of [`mentions_outside`]: `name` appears only inside `excluded`.
fn mentions_only_within(
    ir: &Ir,
    root: StmtId,
    name: LocalId,
    excluded: &HashSet<StmtId>,
    excluded_exprs: &HashSet<ExprId>,
) -> bool {
    !mentions_outside(ir, root, name, excluded, excluded_exprs, None)
}

// ---------------------------------------------------------------------------
// IRIntSwitchOptimizer
// ---------------------------------------------------------------------------

/// Equality of two [`CaseKey`]s for case lookup.
fn case_key_eq(a: &Const, b: &Const) -> bool {
    match (a, b) {
        (Const::Int(x), Const::Int(y)) => x == y,
        _ => a == b,
    }
}

fn find_case(cases: &[(Const, StmtId)], key: &Const) -> Option<usize> {
    cases.iter().position(|(k, _)| case_key_eq(k, key))
}

/// `try_int_switch`: walk a chain of `if (x == c) A else if ...` /
/// `if (x != c) rest else A` conditionals into a `Stmt::Switch`.
fn try_int_switch(ctx: &mut PassCtx, stmt: StmtId) -> Option<StmtId> {
    if !matches!(ctx.ir[stmt], Stmt::Conditional { .. }) {
        return None;
    }
    let mut cases: Vec<(Const, StmtId)> = Vec::new();
    let default: Option<StmtId>;
    let mut local: Option<LocalId> = None;
    let mut current = stmt;
    loop {
        let Stmt::Conditional {
            cond,
            then_blk,
            else_blk,
        } = ctx.ir[current]
        else {
            return None;
        };
        let Expr::Bool { op, left, right, .. } = ctx.ir[cond] else {
            return None;
        };
        if !matches!(op, BoolOp::Eq | BoolOp::Neq) {
            return None;
        }
        let (l, r) = (left?, right?);
        let (cand_local, cand_const) = match (&ctx.ir[l], &ctx.ir[r]) {
            (Expr::Local { local }, Expr::Const { value: Const::Int(_) }) => (*local, r),
            (Expr::Const { value: Const::Int(_) }, Expr::Local { local }) => (*local, l),
            _ => return None,
        };
        if let Some(prev) = local {
            if prev != cand_local {
                return None;
            }
        } else {
            local = Some(cand_local);
        }
        let val = int_const(ctx.ir, cand_const)? as i32;
        let (rest, case_body) = match op {
            BoolOp::Neq => (then_blk, else_blk),
            _ => (else_blk, then_blk),
        };
        let case_const = Const::Int(val);
        if find_case(&cases, &case_const).is_some() {
            return None;
        }
        cases.push((case_const, case_body));
        let rest_stmts = ctx.ir.block(rest).to_vec();
        if rest_stmts.len() == 1 && matches!(ctx.ir[rest_stmts[0]], Stmt::Conditional { .. }) {
            current = rest_stmts[0];
            continue;
        }
        default = Some(rest);
        break;
    }
    let local = local?;
    let n_cases = cases.len();
    if n_cases < 2 {
        return None;
    }
    let default = default.unwrap_or_else(|| ctx.ir.empty_block());
    let value_e = ctx.ir.push_expr(Expr::Local { local });
    Some(ctx.ir.push_stmt(Stmt::Switch {
        value: value_e,
        cases,
        default,
        case_aliases: vec![Vec::new(); n_cases],
        enum_patterns: Vec::new(),
    }))
}

/// Port of `IRIntSwitchOptimizer` (late string/switch slot).
pub fn int_switch(ctx: &mut PassCtx) -> bool {
    let mut changed = false;
    let blocks: Vec<StmtId> = util::reachable_stmts(ctx.ir)
        .into_iter()
        .filter(|&s| matches!(ctx.ir[s], Stmt::Block(_)))
        .collect();
    for block in blocks {
        loop {
            let stmts = ctx.ir.block(block).to_vec();
            let mut out: Vec<StmtId> = Vec::with_capacity(stmts.len());
            let mut made = false;
            for &s in &stmts {
                if let Some(sw) = try_int_switch(ctx, s) {
                    out.push(sw);
                    made = true;
                } else {
                    out.push(s);
                }
            }
            *ctx.ir.block_mut(block) = out;
            if !made {
                break;
            }
            changed = true;
        }
    }
    changed
}

pub fn int_switch_gate(ctx: &PassCtx) -> bool {
    ctx.ir
        .stmts
        .iter()
        .any(|s| matches!(s, Stmt::Conditional { .. }))
}

// ---------------------------------------------------------------------------
// IREnumSwitchOptimizer
// ---------------------------------------------------------------------------

/// `e.p0 == c && e.p1 == D` conjuncts of an `&&` chain, in evaluation order.
fn conjuncts(ir: &Ir, e: ExprId) -> Vec<ExprId> {
    if let Expr::Bool {
        op: BoolOp::And,
        left: Some(l),
        right: Some(r),
    } = ir[e]
    {
        let mut v = conjuncts(ir, l);
        v.extend(conjuncts(ir, r));
        v
    } else {
        vec![e]
    }
}

/// The `(read, const)` sides of an `==` comparison (const may be either side).
fn eq_sides(ir: &Ir, part: ExprId) -> Option<(ExprId, ExprId)> {
    let Expr::Bool {
        op: BoolOp::Eq,
        left,
        right,
    } = ir[part]
    else {
        return None;
    };
    let (l, r) = (left?, right?);
    if matches!(ir[r], Expr::Const { .. }) {
        Some((l, r))
    } else if matches!(ir[l], Expr::Const { .. }) {
        Some((r, l))
    } else {
        None
    }
}

/// A path into an enum value's payloads: `Local(e)` then `Param(n)` steps.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
enum PathSeg {
    Local(LocalId),
    Param(u32),
}

fn expr_path(ir: &Ir, e: ExprId) -> Option<Vec<PathSeg>> {
    match &ir[e] {
        Expr::Local { local } => Some(vec![PathSeg::Local(*local)]),
        Expr::EnumField { value, name, .. } => {
            let mut p = expr_path(ir, *value)?;
            let n = name.strip_prefix("param")?.parse::<u32>().ok()?;
            p.push(PathSeg::Param(n));
            Some(p)
        }
        _ => None,
    }
}

/// Whether two `RefType`s resolve to the same type definition (crashlink's
/// `x.get_type() is y.get_type()` — identity of the resolved definition).
fn same_type_def(ctx: &PassCtx, a: RefType, b: RefType) -> bool {
    match (&ctx.code[a], &ctx.code[b]) {
        (
            Type::Enum {
                name: n1,
                constructs: c1,
                ..
            },
            Type::Enum {
                name: n2,
                constructs: c2,
                ..
            },
        ) => n1 == n2 && c1 == c2,
        (Type::Obj(o1), Type::Obj(o2)) => o1.name == o2.name,
        (Type::Struct(o1), Type::Struct(o2)) => o1.name == o2.name,
        (Type::Abstract { name: n1 }, Type::Abstract { name: n2 }) => n1 == n2,
        _ => a == b,
    }
}

fn pattern_has_slot(p: &EnumPattern, slot: u32) -> bool {
    p.slots.iter().any(|(i, _)| *i == slot)
}

fn set_slot(p: &mut EnumPattern, slot: u32, value: EnumPatternSlot) {
    if let Some(entry) = p.slots.iter_mut().find(|(i, _)| *i == slot) {
        entry.1 = value;
    } else {
        p.slots.push((slot, value));
        p.slots.sort_by_key(|(i, _)| *i);
    }
}

/// Navigate a pattern tree: `path` is a sequence of `Param(n)` slot indices
/// (the leading `Local` segment is implicit — it selects the root).
fn pattern_at<'a>(root: &'a EnumPattern, path: &[PathSeg]) -> Option<&'a EnumPattern> {
    let mut cur = root;
    for seg in path {
        match seg {
            PathSeg::Param(n) => match cur.slot(*n) {
                Some(EnumPatternSlot::Pattern(p)) => cur = p,
                _ => return None,
            },
            PathSeg::Local(_) => return None,
        }
    }
    Some(cur)
}

fn pattern_at_mut<'a>(
    root: &'a mut EnumPattern,
    path: &[PathSeg],
) -> Option<&'a mut EnumPattern> {
    let mut cur = root;
    for seg in path {
        match seg {
            PathSeg::Param(n) => {
                let n = *n;
                match cur.slots.iter_mut().find(|(i, _)| *i == n) {
                    Some((_, EnumPatternSlot::Pattern(p))) => cur = p,
                    _ => return None,
                }
            }
            PathSeg::Local(_) => return None,
        }
    }
    Some(cur)
}

fn set_slot_at(root: &mut EnumPattern, path: &[PathSeg], slot: u32, value: EnumPatternSlot) {
    if let Some(pat) = pattern_at_mut(root, path) {
        set_slot(pat, slot, value);
    }
}

/// `_valid_field`: the slot of the `EnumField` expr `field_e` in `pattern`.
fn valid_field(ctx: &PassCtx, field_e: ExprId, pattern: &EnumPattern) -> Option<u32> {
    let Expr::EnumField {
        value,
        name,
        ty: field_ty,
        constructor,
    } = &ctx.ir[field_e]
    else {
        return None;
    };
    let (value, name, field_ty, constructor) = (*value, &**name, *field_ty, *constructor);
    if constructor != Some(pattern.constructor_index) {
        return None;
    }
    let fv_ty = util::expr_type(ctx.code, &ctx.tt, ctx.ir, value);
    if !same_type_def(ctx, fv_ty, pattern.enum_ty) {
        return None;
    }
    let slot = name.strip_prefix("param")?.parse::<u32>().ok()?;
    let Type::Enum { constructs, .. } = &ctx.code[pattern.enum_ty] else {
        return None;
    };
    let construct = constructs.get(pattern.constructor_index as usize)?;
    let param_ty = *construct.params.get(slot as usize)?;
    if !same_type_def(ctx, param_ty, field_ty) {
        return None;
    }
    Some(slot)
}

/// `_enum_read`: the `EnumField` a statement reads — `dst = e.paramN`,
/// `dst = cast(e.paramN)`, or a bare `e.paramN` in return/expr position.
/// Returns `(assign_target, field_expr)`.
fn enum_read(ir: &Ir, s: StmtId) -> Option<(Option<LocalId>, ExprId)> {
    let check = |e: ExprId| -> Option<ExprId> {
        let e = match ir[e] {
            Expr::Cast { expr, .. } => expr,
            _ => e,
        };
        matches!(ir[e], Expr::EnumField { .. }).then_some(e)
    };
    match ir[s] {
        Stmt::Assign { target, value } => {
            if let Expr::Local { local } = ir[target] {
                check(value).map(|f| (Some(local), f))
            } else {
                None
            }
        }
        Stmt::Return { value: Some(v) } => check(v).map(|f| (None, f)),
        Stmt::Expr { expr } => check(expr).map(|f| (None, f)),
        _ => None,
    }
}

/// `enum_read` restricted to reads of `value`'s payloads.
fn enum_read_of(ir: &Ir, s: StmtId, value: LocalId) -> Option<ExprId> {
    let (_, f) = enum_read(ir, s)?;
    let Expr::EnumField { value: fv, .. } = ir[f] else {
        return None;
    };
    matches!(ir[fv], Expr::Local { local: l } if l == value).then_some(f)
}

/// `parse_enum_match`: the constructor pattern a leading run of `parts`
/// tests — `enumIndex(e) == K` then payload comparisons with constants and
/// nested constructor tests, all reading payloads straight from `e`.
/// Returns `(value_local, root_pattern, used_parts)`.
fn parse_enum_match(
    ctx: &PassCtx,
    parts: &[ExprId],
) -> Option<(LocalId, EnumPattern, usize)> {
    let (read, konst) = eq_sides(ctx.ir, parts[0])?;
    let Expr::EnumIndex { value } = ctx.ir[read] else {
        return None;
    };
    let index = int_const(ctx.ir, konst)?;
    let Expr::Local { local: value_local } = ctx.ir[value] else {
        return None;
    };
    let value_ty = util::expr_type(ctx.code, &ctx.tt, ctx.ir, value);
    let Type::Enum { constructs, .. } = &ctx.code[value_ty] else {
        return None;
    };
    if index < 0 || index as usize >= constructs.len() {
        return None;
    }
    let mut root = EnumPattern {
        enum_ty: value_ty,
        constructor_index: index as u32,
        slots: Vec::new(),
    };
    // path (payload path from `e`) -> () ; we navigate `root` directly.
    let mut paths: HashMap<Vec<PathSeg>, ()> = HashMap::new();
    paths.insert(vec![PathSeg::Local(value_local)], ());
    let mut used = 1usize;
    for &part in &parts[1..] {
        let Some((read_e, const_e)) = eq_sides(ctx.ir, part) else {
            break;
        };
        if let Expr::EnumIndex { value: nested } = ctx.ir[read_e] {
            // Nested constructor test `enumIndex(e.paramN) == J`.
            let Some(key) = expr_path(ctx.ir, nested) else {
                break;
            };
            if key.len() < 2 {
                break;
            }
            let parent_path = &key[..key.len() - 1];
            if !paths.contains_key(parent_path) {
                break;
            }
            let Expr::EnumField {
                name,
                ty: field_ty,
                constructor,
                ..
            } = &ctx.ir[nested]
            else {
                break;
            };
            let (name, field_ty, constructor) = (&**name, *field_ty, *constructor);
            let Some(slot) = name
                .strip_prefix("param")
                .and_then(|n| n.parse::<u32>().ok())
            else {
                break;
            };
            let nested_ty = util::expr_type(ctx.code, &ctx.tt, ctx.ir, nested);
            let Type::Enum {
                constructs: nested_constructs,
                ..
            } = &ctx.code[nested_ty]
            else {
                break;
            };
            let Some(nested_index) = int_const(ctx.ir, const_e) else {
                break;
            };
            if nested_index < 0 || nested_index as usize >= nested_constructs.len() {
                break;
            }
            // The parent pattern is at `parent_path`; check constructor and
            // slot freedom there.
            let Some(parent_pat) = pattern_at(&root, parent_path) else {
                break;
            };
            if constructor != Some(parent_pat.constructor_index)
                || pattern_has_slot(parent_pat, slot)
            {
                break;
            }
            let child = EnumPattern {
                enum_ty: field_ty,
                constructor_index: nested_index as u32,
                slots: Vec::new(),
            };
            set_slot_at(
                &mut root,
                parent_path,
                slot,
                EnumPatternSlot::Pattern(Box::new(child)),
            );
            paths.insert(key.clone(), ());
            used += 1;
            continue;
        }
        // Literal payload comparison `e.paramN == const` (through a cast).
        let read_e = match ctx.ir[read_e] {
            Expr::Cast { expr, .. } => expr,
            _ => read_e,
        };
        let Expr::EnumField {
            value: field_value,
            name,
            constructor,
            ..
        } = &ctx.ir[read_e]
        else {
            break;
        };
        let (field_value, name, constructor) = (*field_value, &**name, *constructor);
        let Some(parent_path) = expr_path(ctx.ir, field_value) else {
            break;
        };
        if !paths.contains_key(&parent_path) {
            break;
        }
        let Some(slot) = name
            .strip_prefix("param")
            .and_then(|n| n.parse::<u32>().ok())
        else {
            break;
        };
        let Expr::Const { value: const_val } = &ctx.ir[const_e] else {
            break;
        };
        if !matches!(
            const_val,
            Const::Int(_) | Const::Float(_) | Const::Str(_) | Const::GlobalStr(_)
        ) {
            break;
        }
        let Some(parent_pat) = pattern_at(&root, &parent_path) else {
            break;
        };
        if constructor != Some(parent_pat.constructor_index)
            || pattern_has_slot(parent_pat, slot)
        {
            break;
        }
        set_slot_at(
            &mut root,
            &parent_path,
            slot,
            EnumPatternSlot::Literal(const_val.clone()),
        );
        used += 1;
    }
    if used > 1 || parts.len() == 1 {
        Some((value_local, root, used))
    } else {
        None
    }
}

/// `_literal_patterns`: `case C(0): return true; default: return false` —
/// a case that only returns whether the payloads equal constants.
fn literal_patterns(
    ctx: &mut PassCtx,
    body: StmtId,
    default: StmtId,
    value: LocalId,
    pattern: &mut EnumPattern,
) -> bool {
    let body_stmts = ctx.ir.block(body).to_vec();
    let default_stmts = ctx.ir.block(default).to_vec();
    if body_stmts.len() != 1 || default_stmts.len() != 1 {
        return false;
    }
    let (result, fallback) = (body_stmts[0], default_stmts[0]);
    let Stmt::Return {
        value: Some(result_v),
    } = ctx.ir[result]
    else {
        return false;
    };
    let Stmt::Return {
        value: Some(fallback_v),
    } = ctx.ir[fallback]
    else {
        return false;
    };
    if !matches!(
        ctx.ir[fallback_v],
        Expr::Const {
            value: Const::Bool(false)
        }
    ) {
        return false;
    }
    if !matches!(ctx.ir[result_v], Expr::Bool { .. }) {
        return false;
    }
    let mut tests: Vec<(u32, Const)> = Vec::new();
    fn collect(
        ctx: &PassCtx,
        expr: ExprId,
        value: LocalId,
        pattern: &EnumPattern,
        tests: &mut Vec<(u32, Const)>,
    ) -> bool {
        let Expr::Bool { op, left, right } = ctx.ir[expr] else {
            return false;
        };
        match op {
            BoolOp::And => {
                let (Some(l), Some(r)) = (left, right) else {
                    return false;
                };
                collect(ctx, l, value, pattern, tests) && collect(ctx, r, value, pattern, tests)
            }
            BoolOp::Eq => {
                let (Some(l), Some(r)) = (left, right) else {
                    return false;
                };
                let (read, konst) = if matches!(ctx.ir[r], Expr::Const { .. }) {
                    (l, r)
                } else if matches!(ctx.ir[l], Expr::Const { .. }) {
                    (r, l)
                } else {
                    return false;
                };
                let read = match ctx.ir[read] {
                    Expr::Cast { expr, .. } => expr,
                    _ => read,
                };
                let Expr::EnumField {
                    value: fv,
                    name,
                    ty: field_ty,
                    constructor,
                } = &ctx.ir[read]
                else {
                    return false;
                };
                let (fv, name, field_ty, constructor) = (*fv, &**name, *field_ty, *constructor);
                if !matches!(ctx.ir[fv], Expr::Local { local: l } if l == value) {
                    return false;
                }
                // Inline `_valid_field` against the root pattern.
                if constructor != Some(pattern.constructor_index) {
                    return false;
                }
                let fv_ty = util::expr_type(ctx.code, &ctx.tt, ctx.ir, fv);
                if !same_type_def(ctx, fv_ty, pattern.enum_ty) {
                    return false;
                }
                let Some(slot) = name
                    .strip_prefix("param")
                    .and_then(|n| n.parse::<u32>().ok())
                else {
                    return false;
                };
                let Type::Enum { constructs, .. } = &ctx.code[pattern.enum_ty] else {
                    return false;
                };
                let Some(param_ty) = constructs
                    .get(pattern.constructor_index as usize)
                    .and_then(|c| c.params.get(slot as usize))
                    .copied()
                else {
                    return false;
                };
                if !same_type_def(ctx, param_ty, field_ty) {
                    return false;
                }
                let Expr::Const { value: const_val } = &ctx.ir[konst] else {
                    return false;
                };
                if !matches!(
                    const_val,
                    Const::Int(_) | Const::Float(_) | Const::Str(_) | Const::GlobalStr(_)
                ) {
                    return false;
                }
                if pattern_has_slot(pattern, slot) || tests.iter().any(|(s, _)| *s == slot) {
                    return false;
                }
                tests.push((slot, const_val.clone()));
                true
            }
            _ => false,
        }
    }
    if !collect(ctx, result_v, value, pattern, &mut tests) {
        return false;
    }
    for (slot, konst) in tests {
        set_slot(pattern, slot, EnumPatternSlot::Literal(konst));
    }
    // `result.value = true` — replace the Bool node in place.
    ctx.ir.exprs[result_v.0 as usize] = Expr::Const {
        value: Const::Bool(true),
    };
    true
}

/// `_bind_expression_reads`: rewrite `e.paramN` reads inside a case body to
/// the pattern's binding local (crashlink sets `field.binding`; our IR has
/// no binding field, so the read becomes `Expr::Local{binding}`).
fn bind_expression_reads(
    ctx: &mut PassCtx,
    body: StmtId,
    value: LocalId,
    pattern: &mut EnumPattern,
) {
    // Collect unbound EnumField reads of `value`; stop at a reassignment of
    // `value` (later reads are of another value).
    let mut reads: Vec<ExprId> = Vec::new();
    let mut seen = HashSet::new();
    fn visit(
        ctx: &PassCtx,
        s: StmtId,
        value: LocalId,
        reads: &mut Vec<ExprId>,
        seen: &mut HashSet<StmtId>,
    ) -> bool {
        if !seen.insert(s) {
            return true;
        }
        if let Stmt::Assign { target, .. } = ctx.ir[s] {
            if matches!(ctx.ir[target], Expr::Local { local: l } if l == value) {
                return false;
            }
        }
        for e in ctx.ir.child_exprs(s) {
            collect_reads(ctx.ir, e, value, reads);
        }
        ctx.ir
            .child_stmts(s)
            .iter()
            .all(|&c| visit(ctx, c, value, reads, seen))
    }
    fn collect_reads(ir: &Ir, e: ExprId, value: LocalId, reads: &mut Vec<ExprId>) {
        if let Expr::EnumField { value: fv, .. } = ir[e] {
            if matches!(ir[fv], Expr::Local { local: l } if l == value) {
                reads.push(e);
            }
        }
        for c in ir.child_expr_exprs(e) {
            collect_reads(ir, c, value, reads);
        }
    }
    if !visit(ctx, body, value, &mut reads, &mut seen) {
        return;
    }
    for field_e in reads {
        // `_valid_field` against the *root* pattern: only top-level
        // `e.paramN` reads bind (nested `e.p0.p1` reads bind through their
        // inner `e.p0` field, which is itself collected).
        let Some(slot) = valid_field(ctx, field_e, pattern) else {
            continue;
        };
        let Expr::EnumField { ty, .. } = ctx.ir[field_e] else {
            continue;
        };
        let binding = match pattern.slot(slot) {
            None => {
                let b = fresh_binding(ctx, ty);
                set_slot(pattern, slot, EnumPatternSlot::Local(b));
                b
            }
            Some(EnumPatternSlot::Local(l))
                if ctx.ir[*l].flags.contains(LocalFlags::ENUM_BINDING) =>
            {
                *l
            }
            // A real local, nested pattern or literal already owns the slot.
            _ => continue,
        };
        // `field.binding = binding`: the read spells as the binding local.
        ctx.ir.exprs[field_e.0 as usize] = Expr::Local { local: binding };
    }
}

/// `_fresh_binding`: a new `enumParamN` local flagged as an enum binding.
fn fresh_binding(ctx: &mut PassCtx, ty: RefType) -> LocalId {
    let used: HashSet<Box<str>> = ctx.ir.locals.iter().map(|l| l.name.clone()).collect();
    let mut n = used.len();
    loop {
        let name: Box<str> = format!("enumParam{n}").into();
        if !used.contains(&name) {
            return ctx.ir.push_local(Local {
                name,
                debug_name: None,
                reg: u32::MAX,
                version: 0,
                ty,
                defining_op: None,
                flags: LocalFlags::ENUM_BINDING,
                array_elem: None,
                native_elem: None,
            });
        }
        n += 1;
    }
}

/// `_field_value`: the value a field binding stands for at `node` — the cast
/// around the read, if any.
fn field_value(ctx: &mut PassCtx, node: StmtId, binding: LocalId) -> ExprId {
    if let Stmt::Assign { value, .. } = ctx.ir[node] {
        if let Expr::Cast {
            target_ty,
            untyped,
            unsafe_,
            ..
        } = ctx.ir[value]
        {
            let inner = ctx.ir.push_expr(Expr::Local { local: binding });
            return ctx.ir.push_expr(Expr::Cast {
                target_ty,
                expr: inner,
                untyped,
                unsafe_,
            });
        }
    }
    ctx.ir.push_expr(Expr::Local { local: binding })
}

/// `_index_escapes`: follow tag definitions through joins; a write on one
/// arm kills only that arm. Returns whether `name` is read while still live.
fn index_escapes(
    ir: &Ir,
    root: StmtId,
    name: LocalId,
    definitions: &HashSet<StmtId>,
    excluded: &HashSet<StmtId>,
    excluded_exprs: &HashSet<ExprId>,
    dispatches: Option<&HashSet<StmtId>>,
) -> bool {
    fn visit_expr(
        ir: &Ir,
        e: ExprId,
        live: bool,
        name: LocalId,
        excluded_exprs: &HashSet<ExprId>,
    ) -> (bool, bool) {
        if excluded_exprs.contains(&e) {
            return (live, false);
        }
        (live, expr_reads(ir, e, name))
    }

    fn visit_stmt(
        ir: &Ir,
        node: StmtId,
        live: bool,
        name: LocalId,
        definitions: &HashSet<StmtId>,
        excluded: &HashSet<StmtId>,
        excluded_exprs: &HashSet<ExprId>,
        dispatches: Option<&HashSet<StmtId>>,
        memo: &mut HashMap<(StmtId, bool), (bool, bool)>,
    ) -> (bool, bool) {
        let key = (node, live);
        if let Some(&r) = memo.get(&key) {
            return r;
        }
        let result = if definitions.contains(&node) {
            (true, false)
        } else if excluded.contains(&node) {
            (live, false)
        } else {
            match &ir[node] {
                Stmt::Assign { target, value } => {
                    let (_, read) = visit_expr(ir, *value, live, name, excluded_exprs);
                    let end = live
                        && !matches!(ir[*target], Expr::Local { local: l } if l == name);
                    (end, read)
                }
                Stmt::Block(list) => {
                    let mut live = live;
                    let mut read = false;
                    for &c in list {
                        let (l2, r2) = visit_stmt(
                            ir, c, live, name, definitions, excluded, excluded_exprs, dispatches, memo,
                            );
                        live = l2;
                        read |= r2;
                    }
                    (live, read)
                }
                Stmt::Conditional {
                    cond,
                    then_blk,
                    else_blk,
                } => {
                    let (_, read_c) = visit_expr(ir, *cond, live, name, excluded_exprs);
                    let (l1, r1) = visit_stmt(
                        ir, *then_blk, live, name, definitions, excluded, excluded_exprs, dispatches, memo,
                        );
                    let (l2, r2) = visit_stmt(
                        ir, *else_blk, live, name, definitions, excluded, excluded_exprs, dispatches, memo,
                        );
                    (l1 || l2, read_c || r1 || r2)
                }
                Stmt::Switch {
                    value,
                    cases,
                    default,
                    ..
                } => {
                    let read_v = if dispatches.is_some_and(|d| d.contains(&node)) {
                        false
                    } else {
                        visit_expr(ir, *value, live, name, excluded_exprs).1
                    };
                    let mut read = read_v;
                    let mut any_end = false;
                    for b in cases.iter().map(|(_, b)| *b).chain([*default]) {
                        let (end, r) = visit_stmt(
                            ir, b, live, name, definitions, excluded, excluded_exprs, dispatches, memo,
                            );
                        any_end |= end;
                        read |= r;
                    }
                    (any_end, read)
                }
                Stmt::PrimitiveLoop { cond, body } if !live => {
                    // A tag defined in the body is still live at its end, so
                    // it flows around the back edge; that only matters if the
                    // next iteration reads it before redefining it.
                    let children = [*cond, *body];
                    let mut ends = Vec::with_capacity(2);
                    let mut read = false;
                    for c in children {
                        let (end, r) = visit_stmt(
                            ir, c, false, name, definitions, excluded, excluded_exprs, dispatches, memo,
                            );
                        ends.push(end);
                        read |= r;
                    }
                    let any_end = ends.iter().any(|&e| e);
                    if any_end {
                        for c in children {
                            read |= visit_stmt(
                                ir, c, true, name, definitions, excluded, excluded_exprs, dispatches, memo,
                                )
                            .1;
                        }
                    }
                    (any_end, read)
                }
                Stmt::While { cond, body, .. } => {
                    let (_, read_c) = visit_expr(ir, *cond, live, name, excluded_exprs);
                    let (end, read_b) = visit_stmt(
                        ir, *body, live, name, definitions, excluded, excluded_exprs, dispatches, memo,
                        );
                    (end, read_c || read_b)
                }
                Stmt::ForEach { array, body, .. } => {
                    let (_, read_c) = visit_expr(ir, *array, live, name, excluded_exprs);
                    let (end, read_b) = visit_stmt(
                        ir, *body, live, name, definitions, excluded, excluded_exprs, dispatches, memo,
                        );
                    (end, read_c || read_b)
                }
                Stmt::IntRange { start, end: e2, body, .. } => {
                    let (_, r1) = visit_expr(ir, *start, live, name, excluded_exprs);
                    let (_, r2) = visit_expr(ir, *e2, live, name, excluded_exprs);
                    let (end, rb) = visit_stmt(
                        ir, *body, live, name, definitions, excluded, excluded_exprs, dispatches, memo,
                        );
                    (end, r1 || r2 || rb)
                }
                Stmt::PrimitiveLoop { cond, body } => {
                    let (_, rc) = visit_stmt(
                        ir, *cond, live, name, definitions, excluded, excluded_exprs, dispatches, memo,
                        );
                    let (end, rb) = visit_stmt(
                        ir, *body, live, name, definitions, excluded, excluded_exprs, dispatches, memo,
                        );
                    (end, rc || rb)
                }
                _ => generic_visit(
                    ir, node, live, name, definitions, excluded, excluded_exprs, dispatches, memo,
                ),
            }
        };
        memo.insert(key, result);
        result
    }

    fn generic_visit(
        ir: &Ir,
        node: StmtId,
        live: bool,
        name: LocalId,
        definitions: &HashSet<StmtId>,
        excluded: &HashSet<StmtId>,
        excluded_exprs: &HashSet<ExprId>,
        dispatches: Option<&HashSet<StmtId>>,
        memo: &mut HashMap<(StmtId, bool), (bool, bool)>,
    ) -> (bool, bool) {
        // Unknown control structures cannot propagate a new tag fact past a
        // backedge or exception boundary. Expression children still observe
        // the incoming state normally.
        let mut read = false;
        let mut end_differs = false;
        for e in ir.child_exprs(node) {
            read |= visit_expr(ir, e, live, name, excluded_exprs).1;
        }
        let mut ends = Vec::new();
        for c in ir.child_stmts(node) {
            let (end, r) = visit_stmt(ir, c, live, name, definitions, excluded, excluded_exprs, dispatches, memo);
            ends.push(end);
            read |= r;
        }
        for &end in &ends {
            if end != live {
                end_differs = true;
            }
        }
        (live, read || end_differs)
    }

    let mut memo = HashMap::new();
    visit_stmt(ir, root, false, name, definitions, excluded, excluded_exprs, dispatches, &mut memo).1
}

/// `_private_block`: `block` is referenced exactly once from `root`.
fn private_block(ir: &Ir, root: StmtId, block: StmtId) -> bool {
    let mut incoming = 0usize;
    let mut seen = HashSet::new();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        for c in ir.child_stmts(id) {
            if c == block {
                incoming += 1;
            }
            stack.push(c);
        }
    }
    incoming == 1
}

/// `_is_parameter`: the local is one of the function's leading parameter
/// registers.
fn is_parameter(ctx: &PassCtx, local: LocalId) -> bool {
    let (Type::Fun(f) | Type::Method(f)) = &ctx.code[ctx.func.t] else {
        return false;
    };
    let n = f.args.len() as u32;
    ctx.ir[local].reg < n
}

/// `constructor_case`: map an int case key to `(constructor-name key,
/// pattern)` for an enum switch.
fn constructor_case(
    ctx: &PassCtx,
    case_val: &Const,
    enum_ty: RefType,
    n_constructs: usize,
) -> Option<(Const, EnumPattern)> {
    let Const::Int(v) = case_val else {
        return None;
    };
    let idx = *v;
    if idx < 0 || idx as usize >= n_constructs {
        return None;
    }
    let Type::Enum { constructs, .. } = &ctx.code[enum_ty] else {
        return None;
    };
    let name = constructs[idx as usize].name(ctx.code).to_string();
    Some((
        Const::GlobalStr(name.into()),
        EnumPattern {
            enum_ty,
            constructor_index: idx as u32,
            slots: Vec::new(),
        },
    ))
}

/// `_decision`: a test of an enum value's constructor at `start`:
/// `idx = enumIndex(v); if (idx == k)` or the index folded into the
/// condition. Returns `(assign, cond_stmt, value_local, index, success,
/// failure)`.
fn decision(
    ctx: &PassCtx,
    statements: &[StmtId],
    start: usize,
) -> Option<(Option<StmtId>, StmtId, LocalId, u32, StmtId, StmtId)> {
    if start >= statements.len() {
        return None;
    }
    let mut assignment: Option<StmtId> = None;
    let mut conditional = statements[start];
    let first = statements[start];
    if let Stmt::Assign { target, value } = ctx.ir[first] {
        if matches!(ctx.ir[target], Expr::Local { .. })
            && matches!(ctx.ir[value], Expr::EnumIndex { .. })
            && start + 1 < statements.len()
        {
            assignment = Some(first);
            conditional = statements[start + 1];
        }
    }
    let Stmt::Conditional {
        cond,
        then_blk,
        else_blk,
    } = ctx.ir[conditional]
    else {
        return None;
    };
    let Expr::Bool { op, left, right } = ctx.ir[cond] else {
        return None;
    };
    if !matches!(op, BoolOp::Eq | BoolOp::Neq) {
        return None;
    }
    let (Some(mut l), Some(mut r)) = (left, right) else {
        return None;
    };
    // `if isinstance(right, (IRLocal, IREnumIndex)): swap`
    if matches!(ctx.ir[r], Expr::Local { .. } | Expr::EnumIndex { .. }) {
        std::mem::swap(&mut l, &mut r);
    }
    if !matches!(ctx.ir[r], Expr::Const { value: Const::Int(_) }) {
        return None;
    }
    if let Some(a) = assignment {
        let tested = match ctx.ir[a] {
            Stmt::Assign { target, .. } => util::as_local(ctx.ir, target),
            _ => None,
        };
        if tested != util::as_local(ctx.ir, l) {
            return None;
        }
    }
    let index_expr = match assignment {
        Some(a) => match ctx.ir[a] {
            Stmt::Assign { value, .. } => value,
            _ => unreachable!(),
        },
        // No separate index assign: the non-constant operand of the
        // comparison is the `enumIndex` read itself (it cannot be `l` after
        // the swap — `l` may be either side).
        None => {
            if matches!(ctx.ir[l], Expr::EnumIndex { .. }) {
                l
            } else if matches!(ctx.ir[r], Expr::EnumIndex { .. }) {
                r
            } else {
                return None;
            }
        }
    };
    let Expr::EnumIndex { value } = ctx.ir[index_expr] else {
        return None;
    };
    let Expr::Local { local: value_local } = ctx.ir[value] else {
        return None;
    };
    let value_ty = util::expr_type(ctx.code, &ctx.tt, ctx.ir, value);
    let index = int_const(ctx.ir, r)?;
    let Type::Enum { constructs, .. } = &ctx.code[value_ty] else {
        return None;
    };
    if index < 0 || index as usize >= constructs.len() {
        return None;
    }
    let (success, failure) = match op {
        BoolOp::Neq => (else_blk, then_blk),
        _ => (then_blk, else_blk),
    };
    Some((assignment, conditional, value_local, index as u32, success, failure))
}

/// `_try_conjunction_switch`: `if (idx(e) == K && e.p0 == c && ...) A else B`
/// is the one-case switch it was compiled from.
fn try_conjunction_switch(
    ctx: &mut PassCtx,
    stmts: &[StmtId],
    start: usize,
) -> Option<(StmtId, usize)> {
    let stmt = stmts[start];
    let Stmt::Conditional {
        cond,
        then_blk,
        else_blk,
    } = ctx.ir[stmt]
    else {
        return None;
    };
    if !matches!(ctx.ir[cond], Expr::Bool { .. }) {
        return None;
    }
    let parts = conjuncts(ctx.ir, cond);
    let (value, mut root, used) = parse_enum_match(ctx, &parts)?;
    if parts.len() < 2 || used != parts.len() {
        return None;
    }
    let body = then_blk;
    let default = else_blk;
    if !literal_patterns(ctx, body, default, value, &mut root) {
        bind_expression_reads(ctx, body, value, &mut root);
    }
    let Type::Enum { constructs, .. } = &ctx.code[root.enum_ty] else {
        return None;
    };
    let name = constructs
        .get(root.constructor_index as usize)?
        .name(ctx.code)
        .to_string();
    let key = Const::GlobalStr(name.into());
    let value_e = ctx.ir.push_expr(Expr::Local { local: value });
    let sw = ctx.ir.push_stmt(Stmt::Switch {
        value: value_e,
        cases: vec![(key.clone(), body)],
        default,
        case_aliases: vec![Vec::new()],
        enum_patterns: vec![(key, root)],
    });
    Some((sw, 1))
}

/// `_try_enum_switch`: `idx = enumIndex(e); switch (idx) { case K: ... }`
/// becomes `switch (e) { case C: ... }` with payload bindings.
fn try_enum_switch(
    ctx: &mut PassCtx,
    stmts: &[StmtId],
    start: usize,
) -> Option<(StmtId, usize)> {
    if start >= stmts.len() {
        return None;
    }
    let stmt = stmts[start];
    let Stmt::Assign { target, value } = ctx.ir[stmt] else {
        return None;
    };
    let Expr::Local { local: idx_var } = ctx.ir[target] else {
        return None;
    };
    let Expr::EnumIndex { value: enum_value_e } = ctx.ir[value] else {
        return None;
    };
    let Expr::Local { local: enum_value } = ctx.ir[enum_value_e] else {
        return None;
    };
    if start + 1 >= stmts.len() {
        return None;
    }
    let next_stmt = stmts[start + 1];
    let Stmt::Switch {
        value: sw_val,
        cases,
        default,
        case_aliases,
        ..
    } = ctx.ir[next_stmt].clone()
    else {
        return None;
    };
    if !matches!(ctx.ir[sw_val], Expr::Local { local: l } if l == idx_var) {
        return None;
    }
    let enum_ty = util::expr_type(ctx.code, &ctx.tt, ctx.ir, enum_value_e);
    let Type::Enum { constructs, .. } = &ctx.code[enum_ty] else {
        return None;
    };
    let n_constructs = constructs.len();
    // `_index_escapes`: definitions = the EnumIndex assign removed here;
    // excluded = {} (crashlink passes an empty set); dispatches = {switch}.
    let mut definitions = HashSet::new();
    definitions.insert(stmt);
    let excluded: HashSet<StmtId> = HashSet::new();
    let dispatches: HashSet<StmtId> = [next_stmt].into_iter().collect();
    if index_escapes(
        ctx.ir,
        ctx.ir.root,
        idx_var,
        &definitions,
        &excluded,
        &HashSet::new(),
        Some(&dispatches),
    ) {
        return None;
    }

    let mut new_cases: Vec<(Const, StmtId)> = Vec::new();
    let mut new_aliases: Vec<Vec<Const>> = Vec::new();
    let mut patterns: Vec<(Const, EnumPattern)> = Vec::new();
    for (case_idx, (case_val, case_block)) in cases.iter().enumerate() {
        let Some((new_key, mut pattern)) =
            constructor_case(ctx, case_val, enum_ty, n_constructs)
        else {
            return None;
        };
        // Aliases of this case (`case A, B:`).
        let mut alias_keys: Vec<Const> = Vec::new();
        let mut alias_patterns: Vec<EnumPattern> = Vec::new();
        for alias in case_aliases.get(case_idx).cloned().unwrap_or_default() {
            let Some((ak, ap)) = constructor_case(ctx, &alias, enum_ty, n_constructs) else {
                return None;
            };
            alias_keys.push(ak);
            alias_patterns.push(ap);
        }
        // Scan the case body prefix for enum reads to bind into the pattern.
        let case_stmts = ctx.ir.block(*case_block).to_vec();
        let mut read_targets: HashSet<LocalId> = HashSet::new();
        for &node in &case_stmts {
            if let Some((Some(t), f)) = enum_read(ctx.ir, node) {
                if let Expr::EnumField { value: fv, .. } = ctx.ir[f] {
                    if matches!(ctx.ir[fv], Expr::Local { local: l } if l == enum_value) {
                        read_targets.insert(t);
                    }
                }
            }
        }
        let mut pending: HashSet<LocalId> = read_targets.clone();
        pending.insert(enum_value);
        let mut kept: Vec<StmtId> = Vec::new();
        let mut consumed: Vec<StmtId> = Vec::new();
        let mut position = 0usize;
        while position < case_stmts.len() {
            let node = case_stmts[position];
            let Some(field_e) = enum_read_of(ctx.ir, node, enum_value) else {
                // Not an enum read of `value`: keep only safe prefix assigns.
                if let Stmt::Assign { target, .. } = ctx.ir[node] {
                    if let Expr::Local { local: t } = ctx.ir[target] {
                        if !read_targets.contains(&t)
                            && !stmt_mentions_names(ctx.ir, node, &pending)
                        {
                            kept.push(node);
                            position += 1;
                            continue;
                        }
                    }
                }
                break;
            };
            let Some(slot) = valid_field(ctx, field_e, &pattern) else {
                break;
            };
            if pattern_has_slot(&pattern, slot) {
                break;
            }
            let Stmt::Assign { target, value } = ctx.ir[node] else {
                break;
            };
            let Expr::Local { local: node_target } = ctx.ir[target] else {
                break;
            };
            pending.remove(&node_target);
            if node_target == enum_value {
                break;
            }
            let has_cast = matches!(ctx.ir[value], Expr::Cast { .. });
            if has_cast
                || !private_block(ctx.ir, ctx.ir.root, *case_block)
                || mentions_outside(
                    ctx.ir,
                    ctx.ir.root,
                    node_target,
                    &HashSet::from([*case_block]),
                    &HashSet::new(),
                    None,
                )
            {
                let Expr::EnumField { ty: field_ty, .. } = ctx.ir[field_e] else {
                    break;
                };
                let binding = fresh_binding(ctx, field_ty);
                set_slot(&mut pattern, slot, EnumPatternSlot::Local(binding));
                let fv = field_value(ctx, node, binding);
                let target_e = ctx.ir.push_expr(Expr::Local { local: node_target });
                kept.push(ctx.ir.push_stmt(Stmt::Assign { target: target_e, value: fv }));
            } else {
                set_slot(&mut pattern, slot, EnumPatternSlot::Local(node_target));
            }
            consumed.push(node);
            position += 1;
        }
        kept.extend_from_slice(&case_stmts[position..]);
        let body_blk = ctx.ir.push_stmt(Stmt::Block(kept));
        // Field bindings belong to one constructor; a body shared by several
        // cases can only be recovered when it binds none.
        if !alias_keys.is_empty() && !consumed.is_empty() {
            return None;
        }
        if !literal_patterns(ctx, body_blk, default, enum_value, &mut pattern) {
            bind_expression_reads(ctx, body_blk, enum_value, &mut pattern);
        }
        new_cases.push((new_key.clone(), body_blk));
        new_aliases.push(alias_keys.clone());
        patterns.push((new_key, pattern));
        for (ak, ap) in alias_keys.into_iter().zip(alias_patterns) {
            patterns.push((ak, ap));
        }
    }
    // Aliases were already folded into `patterns`; `case_aliases` stays
    // aligned with `new_cases` for the renderer.
    let value_e = ctx.ir.push_expr(Expr::Local { local: enum_value });
    let sw = ctx.ir.push_stmt(Stmt::Switch {
        value: value_e,
        cases: new_cases,
        default,
        case_aliases: new_aliases,
        enum_patterns: patterns,
    });
    Some((sw, 2))
}

/// `_try_enum_tree`: nested `enumIndex` decision tree -> one switch.
fn try_enum_tree(
    ctx: &mut PassCtx,
    stmts: &[StmtId],
    start: usize,
) -> Option<(StmtId, usize)> {
    let (assignment, conditional, value, index, success, default) = decision(ctx, stmts, start)?;
    // The enum value expression: the EnumIndex's child.
    let index_expr = match assignment {
        Some(a) => match ctx.ir[a] {
            Stmt::Assign { value: v, .. } => v,
            _ => return None,
        },
        None => {
            let Stmt::Conditional { cond, .. } = ctx.ir[conditional] else {
                return None;
            };
            let Expr::Bool { left, right, .. } = ctx.ir[cond] else {
                return None;
            };
            let (Some(l), Some(r)) = (left, right) else {
                return None;
            };
            if matches!(ctx.ir[l], Expr::EnumIndex { .. }) {
                l
            } else if matches!(ctx.ir[r], Expr::EnumIndex { .. }) {
                r
            } else {
                return None;
            }
        }
    };
    let Expr::EnumIndex { value: value_e } = ctx.ir[index_expr] else {
        return None;
    };
    let value_ty = util::expr_type(ctx.code, &ctx.tt, ctx.ir, value_e);
    let mut root = EnumPattern {
        enum_ty: value_ty,
        constructor_index: index,
        slots: Vec::new(),
    };
    // facts: enum-value local -> path (Param steps) to its pattern in `root`.
    let mut facts: HashMap<LocalId, Vec<PathSeg>> = HashMap::new();
    facts.insert(value, Vec::new());
    // fields: (stmt, field_expr, pattern_path, slot)
    let mut fields: Vec<(StmtId, ExprId, Vec<PathSeg>, u32)> = Vec::new();
    // crashlink's `removed`: statement nodes (assignments, field reads) plus
    // the *condition expressions* of the decisions — the conditional
    // statements themselves stay visible so their other blocks still count
    // for escape/mention scans.
    let mut removed_stmts: Vec<StmtId> = Vec::new();
    let mut excluded_exprs: HashSet<ExprId> = HashSet::new();
    if let Stmt::Conditional { cond, .. } = ctx.ir[conditional] {
        excluded_exprs.insert(cond);
    }
    let mut indices: Vec<LocalId> = Vec::new();
    if let Some(a) = assignment {
        removed_stmts.push(a);
        if let Stmt::Assign { target, .. } = ctx.ir[a] {
            if let Some(l) = util::as_local(ctx.ir, target) {
                indices.push(l);
            }
        }
    }
    let mut intermediates: HashSet<LocalId> = HashSet::new();
    let mut seen_destinations: HashSet<LocalId> = HashSet::new();
    let mut seen_slots: HashSet<(Vec<PathSeg>, u32)> = HashSet::new();
    let mut current = success;
    let mut body_statements: Vec<StmtId>;
    loop {
        if !private_block(ctx.ir, ctx.ir.root, current) {
            return None;
        }
        let current_stmts = ctx.ir.block(current).to_vec();
        let mut position = 0usize;
        while position < current_stmts.len() {
            let node = current_stmts[position];
            let field_e = match enum_read(ctx.ir, node) {
                Some((_, f)) => {
                    let Expr::EnumField { value: fv, .. } = ctx.ir[f] else {
                        break;
                    };
                    let Expr::Local { local: l } = ctx.ir[fv] else {
                        break;
                    };
                    if !facts.contains_key(&l) {
                        break;
                    }
                    f
                }
                None => break,
            };
            let Expr::EnumField { value: fv, .. } = &ctx.ir[field_e] else {
                break;
            };
            let fv = *fv;
            let Expr::Local { local: fv_local } = ctx.ir[fv] else {
                break;
            };
            let Some(fact_path) = facts.get(&fv_local).cloned() else {
                break;
            };
            let Some(pat) = pattern_at(&root, &fact_path) else {
                break;
            };
            let Some(slot) = valid_field(ctx, field_e, pat) else {
                break;
            };
            if !seen_slots.insert((fact_path.clone(), slot)) {
                return None;
            }
            if let Stmt::Assign { target, .. } = ctx.ir[node] {
                let Some(t) = util::as_local(ctx.ir, target) else {
                    break;
                };
                if facts.contains_key(&t) || seen_destinations.contains(&t) {
                    return None;
                }
                seen_destinations.insert(t);
            }
            fields.push((node, field_e, fact_path.clone(), slot));
            removed_stmts.push(node);
            position += 1;
        }
        body_statements = current_stmts[position..].to_vec();
        let Some((nested_assign, nested_cond, nested_value, nested_index, nested_success, failure)) =
            decision(ctx, &current_stmts, position)
        else {
            break;
        };
        let test_length = if nested_assign.is_some() { 2 } else { 1 };
        if position + test_length != current_stmts.len()
            || !util::stmt_lists_eq(
                ctx.ir,
                &ctx.ir.block(default).to_vec(),
                &ctx.ir.block(failure).to_vec(),
                false,
            )
        {
            return None;
        }
        // The nested value must be a field we just extracted.
        let source = fields.iter().rev().find(|(n, _, _, _)| {
            matches!(ctx.ir[*n], Stmt::Assign { target, .. }
                if util::as_local(ctx.ir, target) == Some(nested_value))
        });
        let Some(&(_, _, ref src_path, src_slot)) = source else {
            return None;
        };
        let nested_value_ty = ctx.ir[nested_value].ty;
        // Install a nested pattern at (src_path, src_slot) and record the
        // path to it for `nested_value`.
        let mut child_path = src_path.clone();
        child_path.push(PathSeg::Param(src_slot));
        set_slot_at(
            &mut root,
            src_path,
            src_slot,
            EnumPatternSlot::Pattern(Box::new(EnumPattern {
                enum_ty: nested_value_ty,
                constructor_index: nested_index,
                slots: Vec::new(),
            })),
        );
        facts.insert(nested_value, child_path);
        intermediates.insert(nested_value);
        if let Stmt::Conditional { cond, .. } = ctx.ir[nested_cond] {
            excluded_exprs.insert(cond);
        }
        if let Some(na) = nested_assign {
            removed_stmts.push(na);
            if let Stmt::Assign { target, .. } = ctx.ir[na] {
                if let Some(l) = util::as_local(ctx.ir, target) {
                    indices.push(l);
                }
            }
        }
        current = nested_success;
    }
    let excluded: HashSet<StmtId> = removed_stmts.iter().copied().collect();
    for &name in &indices {
        let mut definitions = HashSet::new();
        for &n in &removed_stmts {
            if let Stmt::Assign { target, value: v } = ctx.ir[n] {
                if util::as_local(ctx.ir, target) == Some(name)
                    && matches!(ctx.ir[v], Expr::EnumIndex { .. })
                {
                    definitions.insert(n);
                }
            }
        }
        if index_escapes(
            ctx.ir,
            ctx.ir.root,
            name,
            &definitions,
            &excluded,
            &excluded_exprs,
            None,
        ) {
            return None;
        }
    }
    for &name in &intermediates {
        if !mentions_only_within(ctx.ir, ctx.ir.root, name, &excluded, &excluded_exprs) {
            return None;
        }
    }
    // An extraction before a nested check was observable on that check's
    // failure edge. Never defer a destination that is live on such an edge.
    let final_ids: HashSet<StmtId> = ctx
        .ir
        .block(current)
        .iter()
        .copied()
        .chain(body_statements.iter().copied())
        .collect();
    for &(node, _, ref path, _slot) in &fields {
        if let Stmt::Assign { target, .. } = ctx.ir[node] {
            if !final_ids.contains(&node) {
                if let Some(t) = util::as_local(ctx.ir, target) {
                    if !intermediates.contains(&t)
                        && mentions_outside(
                            ctx.ir,
                            ctx.ir.root,
                            t,
                            &excluded,
                            &excluded_exprs,
                            Some(current),
                        )
                    {
                        return None;
                    }
                }
            }
        }
        let _ = path;
    }
    // Materialize bindings.
    let mut bindings: Vec<StmtId> = Vec::new();
    for &(node, field_e, ref path, slot) in &fields {
        // Skip slots already bound to a nested pattern.
        let already_pattern = pattern_at(&root, path)
            .and_then(|p| p.slot(slot))
            .is_some_and(|s| matches!(s, EnumPatternSlot::Pattern(_)));
        if already_pattern {
            continue;
        }
        if let Stmt::Assign { target, value } = ctx.ir[node] {
            let Some(node_target) = util::as_local(ctx.ir, target) else {
                continue;
            };
            let has_cast = matches!(ctx.ir[value], Expr::Cast { .. });
            if !has_cast
                && private_block(ctx.ir, ctx.ir.root, current)
                && !mentions_outside(
                    ctx.ir,
                    ctx.ir.root,
                    node_target,
                    &excluded,
                    &excluded_exprs,
                    Some(current),
                )
            {
                set_slot_at(&mut root, path, slot, EnumPatternSlot::Local(node_target));
            } else {
                let Expr::EnumField { ty: field_ty, .. } = ctx.ir[field_e] else {
                    continue;
                };
                let binding = fresh_binding(ctx, field_ty);
                set_slot_at(&mut root, path, slot, EnumPatternSlot::Local(binding));
                let fv = field_value(ctx, node, binding);
                let target_e = ctx.ir.push_expr(Expr::Local { local: node_target });
                bindings.push(ctx.ir.push_stmt(Stmt::Assign { target: target_e, value: fv }));
            }
        }
    }
    let mut body_list = bindings;
    body_list.extend(body_statements);
    let body_blk = ctx.ir.push_stmt(Stmt::Block(body_list));
    if !literal_patterns(ctx, body_blk, default, value, &mut root) {
        bind_expression_reads(ctx, body_blk, value, &mut root);
    }
    let Type::Enum { constructs, .. } = &ctx.code[root.enum_ty] else {
        return None;
    };
    let name = constructs
        .get(root.constructor_index as usize)?
        .name(ctx.code)
        .to_string();
    let key = Const::GlobalStr(name.into());
    let value_e = ctx.ir.push_expr(Expr::Local { local: value });
    let sw = ctx.ir.push_stmt(Stmt::Switch {
        value: value_e,
        cases: vec![(key.clone(), body_blk)],
        default,
        case_aliases: vec![Vec::new()],
        enum_patterns: vec![(key, root)],
    });
    Some((sw, if assignment.is_some() { 2 } else { 1 }))
}

/// `_try_singleton_region`: unguarded reads of a single-construct enum's
/// payload become a one-case switch.
fn try_singleton_region(
    ctx: &mut PassCtx,
    stmts: &[StmtId],
    start: usize,
) -> Option<(StmtId, usize)> {
    let mut fields: Vec<(StmtId, ExprId, u32)> = Vec::new();
    let mut value: Option<LocalId> = None;
    let mut pattern: Option<EnumPattern> = None;
    let mut destinations: HashSet<LocalId> = HashSet::new();
    let mut consumed = 0usize;
    for &node in &stmts[start..] {
        let (field_e, is_assign, target_local) = match ctx.ir[node] {
            Stmt::Assign { target, value: v } => {
                let Some(t) = util::as_local(ctx.ir, target) else {
                    break;
                };
                (v, true, Some(t))
            }
            Stmt::Return { value: Some(v) } => (v, false, None),
            _ => break,
        };
        let Expr::EnumField {
            value: fv,
            name,
            ty: field_ty,
            constructor,
        } = &ctx.ir[field_e]
        else {
            break;
        };
        let (fv, name, field_ty, constructor) = (*fv, &**name, *field_ty, *constructor);
        let Expr::Local { local: fv_local } = ctx.ir[fv] else {
            break;
        };
        let fv_ty = util::expr_type(ctx.code, &ctx.tt, ctx.ir, fv);
        let Type::Enum {
            name: ename,
            constructs,
            ..
        } = &ctx.code[fv_ty]
        else {
            break;
        };
        // Anonymous singleton enums are HL closure environments.
        if ename.0 != 0 || constructs.len() != 1 {
            break;
        }
        if is_parameter(ctx, fv_local) {
            break;
        }
        if value.is_none() {
            value = Some(fv_local);
            pattern = Some(EnumPattern {
                enum_ty: fv_ty,
                constructor_index: 0,
                slots: Vec::new(),
            });
        }
        if Some(fv_local) != value || pattern.is_none() {
            break;
        }
        // `_valid_field` against the singleton root pattern.
        let pat = pattern.as_ref().unwrap();
        if constructor != Some(0) {
            break;
        }
        let fv_ty2 = util::expr_type(ctx.code, &ctx.tt, ctx.ir, fv);
        if !same_type_def(ctx, fv_ty2, pat.enum_ty) {
            break;
        }
        let Some(slot) = name
            .strip_prefix("param")
            .and_then(|n| n.parse::<u32>().ok())
        else {
            break;
        };
        let Some(param_ty) = constructs
            .first()
            .and_then(|c| c.params.get(slot as usize))
            .copied()
        else {
            break;
        };
        if !same_type_def(ctx, param_ty, field_ty) {
            break;
        }
        if is_assign {
            let t = target_local.unwrap();
            if Some(t) == value || destinations.contains(&t) {
                break;
            }
            destinations.insert(t);
        }
        fields.push((node, field_e, slot));
        consumed += 1;
        if !is_assign {
            break;
        }
    }
    if fields.is_empty() {
        return None;
    }
    let value = value?;
    let mut pattern = pattern?;
    let enum_ty = pattern.enum_ty;
    let mut body_stmts = Vec::new();
    for &(node, field_e, slot) in &fields {
        let binding = match pattern.slot(slot) {
            Some(EnumPatternSlot::Local(l)) => *l,
            _ => {
                let Expr::EnumField { ty, .. } = ctx.ir[field_e] else {
                    return None;
                };
                let b = fresh_binding(ctx, ty);
                set_slot(&mut pattern, slot, EnumPatternSlot::Local(b));
                b
            }
        };
        match ctx.ir[node] {
            Stmt::Assign { target, .. } => {
                let t = util::as_local(ctx.ir, target).unwrap();
                let target_e = ctx.ir.push_expr(Expr::Local { local: t });
                let value_e = ctx.ir.push_expr(Expr::Local { local: binding });
                body_stmts.push(ctx.ir.push_stmt(Stmt::Assign {
                    target: target_e,
                    value: value_e,
                }));
            }
            Stmt::Return { .. } => {
                let value_e = ctx.ir.push_expr(Expr::Local { local: binding });
                body_stmts.push(ctx.ir.push_stmt(Stmt::Return {
                    value: Some(value_e),
                }));
            }
            _ => return None,
        }
    }
    let body_blk = ctx.ir.push_stmt(Stmt::Block(body_stmts));
    let Type::Enum { constructs, .. } = &ctx.code[enum_ty] else {
        return None;
    };
    let name = constructs[0].name(ctx.code).to_string();
    let key = Const::GlobalStr(name.into());
    let default_blk = ctx.ir.empty_block();
    let value_e = ctx.ir.push_expr(Expr::Local { local: value });
    let sw = ctx.ir.push_stmt(Stmt::Switch {
        value: value_e,
        cases: vec![(key.clone(), body_blk)],
        default: default_blk,
        case_aliases: vec![Vec::new()],
        enum_patterns: vec![(key, pattern)],
    });
    Some((sw, consumed))
}

/// Port of `IREnumSwitchOptimizer` (very end of the pipeline).
pub fn enum_switch(ctx: &mut PassCtx) -> bool {
    let mut changed = false;
    let blocks: Vec<StmtId> = util::reachable_stmts(ctx.ir)
        .into_iter()
        .filter(|&s| matches!(ctx.ir[s], Stmt::Block(_)))
        .collect();
    for block in blocks {
        loop {
            let stmts = ctx.ir.block(block).to_vec();
            let mut out: Vec<StmtId> = Vec::with_capacity(stmts.len());
            let mut made = false;
            let mut i = 0;
            while i < stmts.len() {
                let m = try_enum_tree(ctx, &stmts, i)
                    .or_else(|| try_enum_switch(ctx, &stmts, i))
                    .or_else(|| try_conjunction_switch(ctx, &stmts, i))
                    .or_else(|| try_singleton_region(ctx, &stmts, i));
                if let Some((sw, consumed)) = m {
                    out.push(sw);
                    i += consumed;
                    made = true;
                } else {
                    out.push(stmts[i]);
                    i += 1;
                }
            }
            *ctx.ir.block_mut(block) = out;
            if !made {
                break;
            }
            changed = true;
        }
    }
    changed
}

pub fn enum_switch_gate(ctx: &PassCtx) -> bool {
    ctx.ir
        .exprs
        .iter()
        .any(|e| matches!(e, Expr::EnumIndex { .. } | Expr::EnumField { .. }))
}
