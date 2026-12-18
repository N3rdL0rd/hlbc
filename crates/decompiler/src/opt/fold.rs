//! Folding passes: constructors, enum constructors, anonymous objects, chained
//! assignments, post-increments, position infos, cast checks, interface-cache
//! conversions.

use std::collections::HashMap;
use std::mem::take;

use hlbc::opcodes::Opcode;
use hlbc::types::{Function, RefFun, RefType, Type};
use hlbc::Bytecode;
use hlbc::Resolve;

use super::util::*;
use super::PassCtx;
use crate::ir::*;

fn blocks_of(ir: &mut Ir) -> Vec<StmtId> {
    let mut blocks = Vec::new();
    walk_blocks(ir, |_, b| blocks.push(b));
    blocks
}

fn is_var_name(ir: &Ir, l: LocalId) -> bool {
    ir[l]
        .name
        .strip_prefix("var")
        .is_some_and(|r| !r.is_empty() && r.bytes().all(|b| b.is_ascii_digit()))
}

fn const_fun(ir: &Ir, e: ExprId) -> Option<RefFun> {
    match ir[e] {
        Expr::Const {
            value: Const::Fun(f),
        } => Some(f),
        _ => None,
    }
}

fn is_const(ir: &Ir, e: ExprId) -> bool {
    matches!(ir[e], Expr::Const { .. })
}

fn is_const_or_local(ir: &Ir, e: ExprId) -> bool {
    matches!(ir[e], Expr::Const { .. } | Expr::Local { .. })
}

/// The call a statement performs: a bare call, or a call assigned to a void
/// local.
fn call_of_stmt(ctx: &PassCtx, s: StmtId) -> Option<ExprId> {
    let e = match &ctx.ir[s] {
        Stmt::Expr { expr } => *expr,
        Stmt::Assign { target, value } => {
            let l = as_local(ctx.ir, *target)?;
            if !matches!(ctx.code[ctx.ir[l].ty], Type::Void) {
                return None;
            }
            *value
        }
        _ => return None,
    };
    matches!(ctx.ir[e], Expr::Call { .. }).then_some(e)
}

fn obj_name(ctx: &PassCtx, ty: RefType) -> Option<String> {
    ty.as_obj(ctx.code).map(|o| ctx.code[o.name].to_string())
}

fn is_alloc_type(ctx: &PassCtx, ty: RefType) -> bool {
    matches!(ctx.code[ty], Type::DynObj | Type::Virtual { .. })
}

fn str_const(ctx: &PassCtx, e: ExprId) -> Option<String> {
    match &ctx.ir[e] {
        Expr::Const {
            value: Const::Str(s),
        } => Some(ctx.code[*s].to_string()),
        Expr::Const {
            value: Const::GlobalStr(s),
        } => Some(s.to_string()),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Chained assignments
// ---------------------------------------------------------------------------

fn store_target_ok(ctx: &PassCtx, census: &Census, target: ExprId, temp: LocalId) -> bool {
    let Expr::Field { target: recv, .. } = ctx.ir[target] else {
        return false;
    };
    match &ctx.ir[recv] {
        Expr::Const { value } => matches!(value, Const::GlobalObj(_)),
        Expr::Local { local } => *local != temp && !census.address_taken(ctx.ir, *local),
        _ => false,
    }
}

fn consumer_ok(ctx: &PassCtx, consumer: StmtId, temp: LocalId) -> Option<ExprId> {
    let call = match &ctx.ir[consumer] {
        Stmt::Assign { target, value } => {
            as_local(ctx.ir, *target)?;
            *value
        }
        Stmt::Expr { expr } => *expr,
        _ => return None,
    };
    let Expr::Call { target, args, .. } = &ctx.ir[call] else {
        return None;
    };
    if let Some(t) = target {
        if !is_const_or_local(ctx.ir, *t) || is_local(ctx.ir, *t, temp) {
            return None;
        }
    }
    if args.iter().filter(|&&a| is_local(ctx.ir, a, temp)).count() != 1 {
        return None;
    }
    args.iter()
        .all(|&a| is_const_or_local(ctx.ir, a))
        .then_some(call)
}

fn try_fold_chain(ctx: &mut PassCtx, census: &Census, list: &[StmtId], start: usize) -> Option<(Vec<StmtId>, usize)> {
    let first = list[start];
    let (temp, first_val) = assign_local_target(ctx.ir, first)?;
    if !is_var_name(ctx.ir, temp)
        || census.address_taken(ctx.ir, temp)
        || census.reads_address_taken(ctx.ir, first_val)
    {
        return None;
    }
    let mut stores: Vec<StmtId> = Vec::new();
    let mut loads: Vec<StmtId> = Vec::new();
    let mut j = start + 1;
    while j < list.len() {
        let cand = list[j];
        let following = list.get(j + 1).copied();
        if let (Some((cl, cv)), Some(f)) = (assign_local_target(ctx.ir, cand), following) {
            if is_var_name(ctx.ir, cl)
                && is_const(ctx.ir, cv)
                && matches!(&ctx.ir[f], Stmt::Assign { target, .. }
                    if matches!(&ctx.ir[*target], Expr::Field { target: recv, .. } if is_local(ctx.ir, *recv, cl)))
            {
                loads.push(cand);
                j += 1;
                continue;
            }
        }
        match &ctx.ir[cand] {
            Stmt::Assign { target, value }
                if is_local(ctx.ir, *value, temp) && store_target_ok(ctx, census, *target, temp) =>
            {
                stores.push(cand);
                j += 1;
            }
            _ => break,
        }
    }
    if stores.is_empty() {
        return None;
    }
    let mut consumer = None;
    if stores.len() == 1 {
        let c = *list.get(j)?;
        let call = consumer_ok(ctx, c, temp)?;
        consumer = Some((c, call));
    }
    let expected = stores.len() as u32 + u32::from(consumer.is_some());
    if census.reads(temp) != expected || census.writes(temp) != 1 {
        return None;
    }
    let mut chain = first_val;
    let inner: &[StmtId] = if consumer.is_some() {
        &stores
    } else {
        &stores[..stores.len() - 1]
    };
    for &st in inner {
        let Stmt::Assign { target, .. } = ctx.ir[st] else {
            unreachable!()
        };
        chain = ctx.ir.push_expr(Expr::Store {
            target,
            value: chain,
        });
    }
    let consumed = 1 + loads.len() + stores.len() + usize::from(consumer.is_some());
    let mut replacement = loads;
    match consumer {
        None => {
            let last = *stores.last().unwrap();
            let Stmt::Assign { target, .. } = ctx.ir[last] else {
                unreachable!()
            };
            ctx.ir.stmts[last.0 as usize] = Stmt::Assign {
                target,
                value: chain,
            };
            replacement.push(last);
        }
        Some((c, call)) => {
            let arg_ids: Vec<ExprId> = match &ctx.ir.exprs[call.0 as usize] {
                Expr::Call { args, .. } => args.clone(),
                _ => Vec::new(),
            };
            for aid in arg_ids {
                let is_temp = matches!(
                    &ctx.ir.exprs[aid.0 as usize],
                    Expr::Local { local } if *local == temp
                );
                if is_temp {
                    if let Expr::Call { args, .. } = &mut ctx.ir.exprs[call.0 as usize] {
                        for a in args.iter_mut() {
                            if *a == aid {
                                *a = chain;
                            }
                        }
                    }
                }
            }
            replacement.push(c);
        }
    }
    Some((replacement, consumed))
}

/// Rebuild `a = b = c = 42` from a register stored to several places
/// (`IRChainAssignFolder`).
pub fn chain_assign_folder(ctx: &mut PassCtx) -> bool {
    let census = ctx.take_census();
    let mut changed = false;
    for b in blocks_of(ctx.ir) {
        let mut list = ctx.ir.block(b).to_vec();
        let mut i = 0;
        let mut local = false;
        while i < list.len() {
            match try_fold_chain(ctx, &census, &list, i) {
                Some((rep, consumed)) => {
                    let n = rep.len();
                    list.splice(i..i + consumed, rep);
                    i += n;
                    local = true;
                }
                None => i += 1,
            }
        }
        if local {
            *ctx.ir.block_mut(b) = list;
            changed = true;
        }
    }
    changed
}

// ---------------------------------------------------------------------------
// Constructor folding
// ---------------------------------------------------------------------------

fn ctor_args(ctx: &PassCtx, s: StmtId, instance: LocalId) -> Option<Vec<ExprId>> {
    let call = call_of_stmt(ctx, s)?;
    let Expr::Call {
        kind: CallKind::Func,
        target: Some(t),
        args,
        ..
    } = &ctx.ir[call]
    else {
        return None;
    };
    if !is_local(ctx.ir, *args.first()?, instance) {
        return None;
    }
    let f = const_fun(ctx.ir, *t)?;
    partial_func_name(ctx.code, f)
        .contains("__constructor__")
        .then(|| args[1..].to_vec())
}

fn new_of(ctx: &PassCtx, s: StmtId) -> Option<(LocalId, ExprId)> {
    let (l, v) = assign_local_target(ctx.ir, s)?;
    matches!(&ctx.ir[v], Expr::New { args, .. } if args.is_empty()).then_some((l, v))
}

fn set_new_args(ir: &mut Ir, new: ExprId, new_args: Vec<ExprId>) {
    if let Expr::New { args, .. } = &mut ir.exprs[new.0 as usize] {
        *args = new_args;
    }
}

fn ends_the_flow(ir: &Ir, b: StmtId) -> bool {
    stmts_of(ir, b)
        .last()
        .is_some_and(|&s| matches!(ir[s], Stmt::Return { .. } | Stmt::Throw { .. }))
}

fn fold_across_conditional(ctx: &mut PassCtx, b: StmtId) -> bool {
    let list = ctx.ir.block(b).to_vec();
    for (index, &s) in list.iter().enumerate() {
        let (arms, tested): (Vec<StmtId>, ExprId) = match ctx.ir[s].clone() {
            Stmt::Conditional {
                cond,
                then_blk,
                else_blk,
            } => (vec![then_blk, else_blk], cond),
            Stmt::Switch {
                value,
                cases,
                default,
                ..
            } => (
                cases.iter().map(|(_, b)| *b).chain([default]).collect(),
                value,
            ),
            _ => continue,
        };
        let live: Vec<StmtId> = arms
            .iter()
            .copied()
            .filter(|&a| !ends_the_flow(ctx.ir, a))
            .collect();
        if live.len() != 1 || arms.len() - live.len() < 1 {
            continue;
        }
        let arm = live[0];
        let arm_stmts = ctx.ir.block(arm).to_vec();
        for (k, &inner) in arm_stmts.iter().enumerate() {
            let Some((local, new)) = new_of(ctx, inner) else {
                continue;
            };
            if arm_stmts[k + 1..]
                .iter()
                .any(|&l| stmt_mentions(ctx.ir, l, local))
                || expr_mentions(ctx.ir, tested, local)
            {
                continue;
            }
            for j in index + 1..list.len() {
                if let Some(args) = ctor_args(ctx, list[j], local) {
                    set_new_args(ctx.ir, new, args);
                    inherit_src(ctx.ir, inner, list[j]);
                    ctx.ir.block_mut(arm).remove(k);
                    ctx.ir.block_mut(b)[j] = inner;
                    return true;
                }
                if stmt_mentions(ctx.ir, list[j], local) {
                    break;
                }
            }
            break;
        }
    }
    false
}

fn fold_string_alloc(ctx: &mut PassCtx, b: StmtId) -> bool {
    let list = ctx.ir.block(b).to_vec();
    if list.len() < 3 {
        return false;
    }
    for index in 0..list.len() - 2 {
        let Some((local, new)) = new_of(ctx, list[index]) else {
            continue;
        };
        let Expr::New { ty, .. } = ctx.ir[new] else {
            continue;
        };
        if obj_name(ctx, ty).as_deref() != Some("String") {
            continue;
        }
        let mut bytes = None;
        let mut length = None;
        for &w in &list[index + 1..index + 3] {
            if let Stmt::Assign { target, value } = ctx.ir[w] {
                if let Expr::Field {
                    target: recv, name, ..
                } = &ctx.ir[target]
                {
                    if is_local(ctx.ir, *recv, local) {
                        match &**name {
                            "bytes" => bytes = Some(value),
                            "length" => length = Some(value),
                            _ => {}
                        }
                    }
                }
            }
        }
        if let (Some(bs), Some(ln)) = (bytes, length) {
            set_new_args(ctx.ir, new, vec![bs, ln]);
            ctx.ir.block_mut(b).drain(index + 1..index + 3);
            return true;
        }
    }
    false
}

fn reads_a_field_of(ir: &Ir, s: StmtId, local: LocalId) -> bool {
    let Some((t, v)) = assign_local_target(ir, s) else {
        return false;
    };
    if t == local {
        return false;
    }
    matches!(&ir[strip_casts(ir, v)], Expr::Field { target, .. } if is_local(ir, *target, local))
}

/// `new X; X.__constructor__(x, args...)` -> `new X(args...)`
/// (`IRConstructorFolder`).
pub fn constructor_folder(ctx: &mut PassCtx) -> bool {
    let mut changed = false;
    let mut seen = Visited::default();
    let mut blocks = Vec::new();
    walk_blocks(ctx.ir, |_, b| {
        if seen.insert(b.0 as usize) {
            blocks.push(b);
        }
    });
    for b in blocks {
        while fold_across_conditional(ctx, b) || fold_string_alloc(ctx, b) {
            changed = true;
        }
        loop {
            let list = ctx.ir.block(b).to_vec();
            let mut out: Vec<StmtId> = Vec::with_capacity(list.len());
            let mut any = false;
            let mut i = 0;
            while i < list.len() {
                let s = list[i];
                if let Some((local, new)) = new_of(ctx, s) {
                    let mut aliases: Vec<StmtId> = Vec::new();
                    let mut folded = false;
                    for j in i + 1..list.len() {
                        let next = list[j];
                        if let Some(args) = ctor_args(ctx, next, local) {
                            set_new_args(ctx.ir, new, args);
                            inherit_src(ctx.ir, s, next);
                            out.extend(list[i + 1..j].iter().copied().filter(|x| !aliases.contains(x)));
                            out.push(s);
                            out.extend(aliases.iter().copied());
                            i = j + 1;
                            any = true;
                            folded = true;
                            break;
                        }
                        if let Stmt::Assign { target, value } = ctx.ir[next] {
                            if let Some(tl) = as_local(ctx.ir, target) {
                                if tl != local && is_local(ctx.ir, value, local) {
                                    aliases.push(next);
                                    continue;
                                }
                            }
                        }
                        if aliases.iter().any(|&a| {
                            assign_local_target(ctx.ir, a)
                                .is_some_and(|(al, _)| stmt_mentions(ctx.ir, next, al))
                        }) {
                            break;
                        }
                        if stmt_mentions(ctx.ir, next, local) && !reads_a_field_of(ctx.ir, next, local) {
                            break;
                        }
                    }
                    if folded {
                        continue;
                    }
                }
                out.push(s);
                i += 1;
            }
            if !any {
                break;
            }
            *ctx.ir.block_mut(b) = out;
            changed = true;
        }
    }
    changed
}

// ---------------------------------------------------------------------------
// Enum constructors
// ---------------------------------------------------------------------------

/// `t = EnumAlloc; t.param0 = a; ...` -> `t = Construct(a, ...)`
/// (`IREnumConstructorFolder`).
pub fn enum_constructor_folder(ctx: &mut PassCtx) -> bool {
    let mut changed = false;
    for b in blocks_of(ctx.ir) {
        let mut stmts = ctx.ir.block(b).to_vec();
        let mut out: Vec<StmtId> = Vec::with_capacity(stmts.len());
        let mut i = 0;
        let mut local_change = false;
        while i < stmts.len() {
            let s = stmts[i];
            let candidate = assign_local_target(ctx.ir, s).and_then(|(l, v)| match &ctx.ir[v] {
                Expr::EnumConstruct {
                    construct,
                    enum_ty,
                    args,
                } if args.is_empty() => Some((l, v, *construct, *enum_ty)),
                _ => None,
            });
            let Some((local, ec, construct, enum_ty)) = candidate else {
                out.push(s);
                i += 1;
                continue;
            };
            let nparams = match &ctx.code[enum_ty] {
                Type::Enum { constructs, .. } => constructs.get(construct.0).map_or(0, |c| c.params.len()),
                _ => 0,
            };
            if nparams == 0 {
                out.push(s);
                i += 1;
                continue;
            }
            // The allocation may wait for statements that do not touch it.
            let mut first = i + 1;
            while first < stmts.len() && !stmt_mentions(ctx.ir, stmts[first], local) {
                first += 1;
            }
            if first > i + 1 && first < stmts.len() {
                let moved: Vec<StmtId> = stmts[i + 1..first].to_vec();
                out.extend(moved.iter().copied());
                stmts.splice(i..first, std::iter::once(s));
                // `stmts[i]` is the allocation again; the independent ones were emitted.
            }
            let is_store = |ctx: &PassCtx, cand: StmtId, collected: &[Option<ExprId>]| -> Option<(usize, ExprId)> {
                let Stmt::Assign { target, value } = ctx.ir[cand] else {
                    return None;
                };
                let Expr::EnumField {
                    value: recv, name, ..
                } = &ctx.ir[target]
                else {
                    return None;
                };
                if !is_local(ctx.ir, *recv, local) {
                    return None;
                }
                let n: usize = name.strip_prefix("param")?.parse().ok()?;
                (n < nparams && collected[n].is_none()).then_some((n, value))
            };
            let mut collected: Vec<Option<ExprId>> = vec![None; nparams];
            let mut j = i + 1;
            let mut hoisted: Vec<StmtId> = Vec::new();
            loop {
                while j < stmts.len() {
                    match is_store(ctx, stmts[j], &collected) {
                        Some((n, v)) => {
                            collected[n] = Some(v);
                            j += 1;
                        }
                        None => break,
                    }
                }
                if collected.iter().all(Option::is_some) {
                    break;
                }
                let mut k = j;
                while k < stmts.len() && !stmt_mentions(ctx.ir, stmts[k], local) {
                    k += 1;
                }
                if k == j || k >= stmts.len() || is_store(ctx, stmts[k], &collected).is_none() {
                    break;
                }
                let between = &stmts[j..k];
                let ok = collected.iter().flatten().all(|&v| {
                    is_const(ctx.ir, v)
                        || as_local(ctx.ir, v)
                            .is_some_and(|vl| !between.iter().any(|&bs| stmt_mentions(ctx.ir, bs, vl)))
                });
                if !ok {
                    break;
                }
                hoisted.extend_from_slice(between);
                j = k;
            }
            if collected.iter().all(Option::is_some) {
                let new_args: Vec<ExprId> = collected.into_iter().flatten().collect();
                if let Expr::EnumConstruct { args, .. } = &mut ctx.ir.exprs[ec.0 as usize] {
                    *args = new_args;
                }
                out.extend(hoisted);
                out.push(s);
                i = j;
                local_change = true;
                continue;
            }
            out.push(s);
            i += 1;
        }
        if local_change {
            *ctx.ir.block_mut(b) = out;
            changed = true;
        }
    }
    changed
}

// ---------------------------------------------------------------------------
// Dynamic method initialisation
// ---------------------------------------------------------------------------

fn dynamic_methods(ctx: &PassCtx) -> Vec<String> {
    let mut names = Vec::new();
    let mut cur = ctx.func.regs.first().copied();
    let mut hops = 0;
    while let Some(t) = cur {
        hops += 1;
        let Some(obj) = t.as_obj(ctx.code) else {
            break;
        };
        if !obj.name(ctx.code).starts_with('$') {
            for field in obj.bindings.keys() {
                if let Some(f) = obj.fields.get(field.0) {
                    names.push(f.name(ctx.code).to_string());
                }
            }
        }
        cur = obj.super_;
        if hops > 64 {
            break;
        }
    }
    names
}

fn is_dynamic_init(ctx: &PassCtx, s: StmtId, methods: &[String]) -> bool {
    let Stmt::Conditional {
        cond,
        then_blk,
        else_blk,
    } = ctx.ir[s]
    else {
        return false;
    };
    if !block_empty(ctx.ir, else_blk) {
        return false;
    }
    let Expr::Bool {
        op: BoolOp::IsNull,
        left: Some(field),
        ..
    } = ctx.ir[cond]
    else {
        return false;
    };
    let Expr::Field { name, target, .. } = &ctx.ir[field] else {
        return false;
    };
    if !methods.iter().any(|m| m == &**name)
        || !as_local(ctx.ir, *target).is_some_and(|l| &*ctx.ir[l].name == "this")
    {
        return false;
    }
    match stmts_of(ctx.ir, then_blk) {
        [a] => matches!(ctx.ir[*a], Stmt::Assign { target, value }
            if expr_eq(ctx.ir, target, field, true) && expr_eq(ctx.ir, value, field, true)),
        [a, b2] => {
            let (Some((tl, tv)), Stmt::Assign { target, value }) =
                (assign_local_target(ctx.ir, *a), &ctx.ir[*b2])
            else {
                return false;
            };
            expr_eq(ctx.ir, tv, field, true)
                && expr_eq(ctx.ir, *target, field, true)
                && is_local(ctx.ir, *value, tl)
        }
        _ => false,
    }
}

/// Drop a constructor's `if (this.f == null) this.f = <method f>` prologue
/// (`IRDynamicMethodInitEliminator`).
pub fn dynamic_method_init_eliminator(ctx: &mut PassCtx) -> bool {
    if &*ctx.func.name(ctx.code) != "__constructor__" {
        return false;
    }
    let root = ctx.ir.root;
    if ctx.ir.block(root).is_empty() {
        return false;
    }
    let methods = dynamic_methods(ctx);
    if methods.is_empty() {
        return false;
    }
    let list = ctx.ir.block(root).to_vec();
    let kept: Vec<StmtId> = list
        .iter()
        .copied()
        .filter(|&s| !is_dynamic_init(ctx, s, &methods))
        .collect();
    if kept.len() == list.len() {
        return false;
    }
    *ctx.ir.block_mut(root) = kept;
    true
}

// ---------------------------------------------------------------------------
// Casts
// ---------------------------------------------------------------------------

fn is_base_type_check(ctx: &PassCtx, callee: ExprId) -> bool {
    const_fun(ctx.ir, callee).is_some_and(|f| full_func_name(ctx.code, f).contains("BaseType.check"))
}

/// `if (check(Class, v)) { x = v } else { x = null }` -> `x = Std.downcast(v, Class)`
/// (`IRDowncastRecovery`).
pub fn downcast_recovery(ctx: &mut PassCtx) -> bool {
    let mut changed = false;
    for b in blocks_of(ctx.ir) {
        for s in ctx.ir.block(b).to_vec() {
            let Stmt::Conditional {
                cond,
                then_blk,
                else_blk,
            } = ctx.ir[s]
            else {
                continue;
            };
            let Expr::Bool {
                op: op @ (BoolOp::IsTrue | BoolOp::IsFalse),
                left: Some(call),
                ..
            } = ctx.ir[cond]
            else {
                continue;
            };
            let Expr::Call {
                target: Some(callee),
                args,
                ..
            } = ctx.ir[call].clone()
            else {
                continue;
            };
            if !is_base_type_check(ctx, callee) || args.len() != 2 || !is_const(ctx.ir, args[0]) {
                continue;
            }
            let (selected, rejected) = if op == BoolOp::IsFalse {
                (else_blk, then_blk)
            } else {
                (then_blk, else_blk)
            };
            let (yes, no) = match (stmts_of(ctx.ir, selected), stmts_of(ctx.ir, rejected)) {
                ([y], [n]) => (*y, *n),
                _ => continue,
            };
            let (Stmt::Assign { target: yt, value: yv }, Stmt::Assign { target: nt, value: nv }) =
                (ctx.ir[yes].clone(), ctx.ir[no].clone())
            else {
                continue;
            };
            if !expr_eq(ctx.ir, yt, nt, false)
                || !matches!(ctx.ir[nv], Expr::Const { value: Const::Null })
            {
                continue;
            }
            let picked = match ctx.ir[yv] {
                Expr::Cast { expr, .. } => expr,
                _ => yv,
            };
            let value = args[1];
            let (Some(pl), Some(vl)) = (as_local(ctx.ir, picked), as_local(ctx.ir, value)) else {
                continue;
            };
            if pl != vl {
                continue;
            }
            let dc = ctx.ir.push_expr(Expr::Downcast {
                value,
                class_ref: args[0],
            });
            ctx.ir.stmts[s.0 as usize] = Stmt::Assign {
                target: yt,
                value: dc,
            };
            changed = true;
        }
    }
    changed
}

/// The class constant when `check` is
/// `if (!type.check(Class, temp) && temp != null) throw "Cast error"`.
fn checked_class(ctx: &PassCtx, check: StmtId, temp: LocalId) -> Option<ExprId> {
    let Stmt::Conditional { cond, then_blk, .. } = ctx.ir[check] else {
        return None;
    };
    let Expr::Bool {
        op: BoolOp::And,
        left: Some(l),
        right: Some(r),
    } = ctx.ir[cond]
    else {
        return None;
    };
    let [body] = stmts_of(ctx.ir, then_blk) else {
        return None;
    };
    let Stmt::Throw { value } = ctx.ir[*body] else {
        return None;
    };
    if str_const(ctx, value).as_deref() != Some("Cast error") {
        return None;
    }
    let Expr::Bool {
        op: BoolOp::IsFalse,
        left: Some(test),
        ..
    } = ctx.ir[l]
    else {
        return None;
    };
    let Expr::Bool {
        op: BoolOp::IsNotNull,
        left: Some(rl),
        ..
    } = ctx.ir[r]
    else {
        return None;
    };
    if !is_local(ctx.ir, rl, temp) {
        return None;
    }
    let Expr::Call {
        target: Some(callee),
        args,
        ..
    } = &ctx.ir[test]
    else {
        return None;
    };
    if args.len() != 2
        || !is_local(ctx.ir, args[1], temp)
        || !is_const(ctx.ir, args[0])
        || !is_base_type_check(ctx, *callee)
    {
        return None;
    }
    Some(args[0])
}

fn args_before_simple(ir: &Ir, args: &[ExprId]) -> bool {
    args.iter()
        .all(|&a| matches!(ir[a], Expr::Const { .. } | Expr::Local { .. } | Expr::PosInfos { .. }))
}

fn call_target_ok(ir: &Ir, target: Option<ExprId>) -> bool {
    target.is_none_or(|t| is_const_or_local(ir, t))
}

fn cast_fold_in_place(ctx: &mut PassCtx, census: &Census, list: &mut Vec<StmtId>, start: usize) -> bool {
    let check = list[start];
    let Stmt::Conditional {
        cond, else_blk, ..
    } = ctx.ir[check]
    else {
        return false;
    };
    if !block_empty(ctx.ir, else_blk) {
        return false;
    }
    let Expr::Bool {
        right: Some(r), ..
    } = ctx.ir[cond]
    else {
        return false;
    };
    let Expr::Bool {
        left: Some(value), ..
    } = ctx.ir[r]
    else {
        return false;
    };
    let Some(vl) = as_local(ctx.ir, value) else {
        return false;
    };
    if census.address_taken(ctx.ir, vl) {
        return false;
    }
    let Some(class_ref) = checked_class(ctx, check, vl) else {
        return false;
    };
    let value_expr = ctx.ir.push_expr(Expr::Local { local: vl });
    let replacement = ctx.ir.push_expr(Expr::ClassCast {
        value: value_expr,
        class_ref,
    });
    let tail: Vec<StmtId> = list[start + 1..].to_vec();
    let tail_ok = tail.iter().all(|&t| match &ctx.ir[t] {
        Stmt::Return { value: None } => true,
        Stmt::Expr { expr } => matches!(&ctx.ir[*expr], Expr::Cast { expr: inner, .. } if is_local(ctx.ir, *inner, vl)),
        _ => false,
    });
    if tail_ok {
        ctx.ir.stmts[check.0 as usize] = Stmt::Expr { expr: replacement };
        let mut new = vec![check];
        new.extend(tail.iter().copied().filter(|&t| matches!(ctx.ir[t], Stmt::Return { .. })));
        list.splice(start.., new);
        return true;
    }
    let Some(&user) = list.get(start + 1) else {
        return false;
    };
    if let Stmt::Assign { value: uv, .. } = ctx.ir[user] {
        let (inner, cast) = match ctx.ir[uv] {
            Expr::Cast { expr, .. } => (expr, Some(uv)),
            _ => (uv, None),
        };
        if is_local(ctx.ir, inner, vl) {
            match cast {
                Some(c) => {
                    if let Expr::Cast { expr, .. } = &mut ctx.ir.exprs[c.0 as usize] {
                        *expr = replacement;
                    }
                }
                None => {
                    if let Stmt::Assign { value, .. } = &mut ctx.ir.stmts[user.0 as usize] {
                        *value = replacement;
                    }
                }
            }
            list.remove(start);
            return true;
        }
    }
    let Some(call) = call_expr_of(ctx.ir, user) else {
        return false;
    };
    let Expr::Call { target, args, .. } = ctx.ir[call].clone() else {
        return false;
    };
    if !call_target_ok(ctx.ir, target) {
        return false;
    }
    for (pos, &arg) in args.iter().enumerate() {
        if let Expr::Cast { expr, .. } = ctx.ir[arg] {
            if is_local(ctx.ir, expr, vl) {
                if !args_before_simple(ctx.ir, &args[..pos]) {
                    return false;
                }
                if let Expr::Cast { expr, .. } = &mut ctx.ir.exprs[arg.0 as usize] {
                    *expr = replacement;
                }
                list.remove(start);
                return true;
            }
        }
    }
    false
}

fn call_expr_of(ir: &Ir, s: StmtId) -> Option<ExprId> {
    let e = match &ir[s] {
        Stmt::Assign { value, .. } => *value,
        Stmt::Expr { expr } => *expr,
        _ => return None,
    };
    matches!(ir[e], Expr::Call { .. }).then_some(e)
}

fn cast_fold(ctx: &mut PassCtx, census: &Census, list: &mut Vec<StmtId>, start: usize) -> bool {
    if cast_fold_in_place(ctx, census, list, start) {
        return true;
    }
    if start + 2 >= list.len() {
        return false;
    }
    let (assign, check, user) = (list[start], list[start + 1], list[start + 2]);
    let Some((temp, val)) = assign_local_target(ctx.ir, assign) else {
        return false;
    };
    if !is_var_name(ctx.ir, temp) || census.address_taken(ctx.ir, temp) {
        return false;
    }
    let Stmt::Conditional { else_blk, .. } = ctx.ir[check] else {
        return false;
    };
    if !block_empty(ctx.ir, else_blk) {
        return false;
    }
    let Some(class_ref) = checked_class(ctx, check, temp) else {
        return false;
    };
    let uses: u32 = list[start + 2..]
        .iter()
        .map(|&s| stmt_mentions_deep(ctx.ir, s, temp))
        .sum();
    if uses != 1 || stmt_mentions_deep(ctx.ir, user, temp) != 1 {
        return false;
    }
    let Some(call) = call_expr_of(ctx.ir, user) else {
        return false;
    };
    let Expr::Call { target, args, .. } = ctx.ir[call].clone() else {
        return false;
    };
    let replacement = ctx.ir.push_expr(Expr::ClassCast {
        value: val,
        class_ref,
    });
    for (pos, &arg) in args.iter().enumerate() {
        let (wrapper, inner) = match ctx.ir[arg] {
            Expr::Cast { expr, .. } => (Some(arg), expr),
            _ => (None, arg),
        };
        if !is_local(ctx.ir, inner, temp) {
            continue;
        }
        if !args_before_simple(ctx.ir, &args[..pos]) || !call_target_ok(ctx.ir, target) {
            return false;
        }
        match wrapper {
            Some(w) => {
                if let Expr::Cast { expr, .. } = &mut ctx.ir.exprs[w.0 as usize] {
                    *expr = replacement;
                }
            }
            None => {
                if let Expr::Call { args, .. } = &mut ctx.ir.exprs[call.0 as usize] {
                    args[pos] = replacement;
                }
            }
        }
        list.drain(start..start + 2);
        return true;
    }
    false
}

/// Fold `v = e; if (!check(Class, v) && v != null) throw "Cast error"; use(v)`
/// back into `use(cast(e, Class))` (`IRCastCheckRecovery`).
pub fn cast_check_recovery(ctx: &mut PassCtx) -> bool {
    let census = ctx.take_census();
    let mut changed = false;
    for b in blocks_of(ctx.ir) {
        let mut list = ctx.ir.block(b).to_vec();
        let mut i = 0;
        let mut local = false;
        while i + 1 < list.len() {
            if cast_fold(ctx, &census, &mut list, i) {
                local = true;
            } else {
                i += 1;
            }
        }
        if local {
            *ctx.ir.block_mut(b) = list;
            changed = true;
        }
    }
    changed
}

// ---------------------------------------------------------------------------
// Post-increment
// ---------------------------------------------------------------------------

fn same_place(ir: &Ir, a: ExprId, b: ExprId) -> bool {
    match (&ir[a], &ir[b]) {
        (Expr::Field { name: n1, target: t1, .. }, Expr::Field { name: n2, target: t2, .. }) => {
            n1 == n2 && as_local(ir, *t1).is_some() && as_local(ir, *t1) == as_local(ir, *t2)
        }
        (Expr::ArrayAccess { array: a1, index: i1, .. }, Expr::ArrayAccess { array: a2, index: i2, .. }) => {
            as_local(ir, *a1).is_some()
                && as_local(ir, *a1) == as_local(ir, *a2)
                && is_const_or_local(ir, *i1)
                && expr_eq(ir, *i1, *i2, false)
        }
        _ => false,
    }
}

fn order_free(ir: &Ir, user: StmtId, old: LocalId, field: ExprId) -> bool {
    fn expr_ok(ir: &Ir, e: ExprId, old: LocalId, field: ExprId) -> bool {
        if is_local(ir, e, old) {
            return true;
        }
        match &ir[e] {
            Expr::Field { name, .. } => {
                if matches!(&ir[field], Expr::Field { name: fname, .. } if fname == name) {
                    return false;
                }
            }
            Expr::ArrayAccess { .. } => {
                if matches!(ir[field], Expr::ArrayAccess { .. }) && same_place(ir, e, field) {
                    return false;
                }
            }
            Expr::Call { target, args, .. } => {
                let callee_ok = target.is_some_and(|t| match &ir[t] {
                    Expr::Field { name, target: recv, .. } => {
                        matches!(&**name, "getDyn" | "get") && as_local(ir, *recv).is_some()
                    }
                    _ => false,
                });
                if !(callee_ok && args.len() == 1) {
                    return false;
                }
                return args.iter().all(|&a| expr_ok(ir, a, old, field));
            }
            Expr::Local { .. } | Expr::Const { .. } | Expr::Arithmetic { .. } | Expr::Cast { .. } => {}
            _ => return false,
        }
        let mut i = 0;
        while let Some(c) = expr_child(&ir[e], i) {
            if !expr_ok(ir, c, old, field) {
                return false;
            }
            i += 1;
        }
        true
    }
    match &ir[user] {
        Stmt::Return { value: None } => false,
        Stmt::Return { value: Some(v) } => expr_ok(ir, *v, old, field),
        Stmt::Assign { target, value } => {
            if same_place(ir, *target, field)
                || !matches!(ir[*target], Expr::Local { .. } | Expr::Field { .. })
            {
                return false;
            }
            expr_ok(ir, *target, old, field) && expr_ok(ir, *value, old, field)
        }
        Stmt::Expr { expr } => expr_ok(ir, *expr, old, field),
        _ => false,
    }
}

/// Replace the one use of `old` below `e` by `with`; only through the shapes
/// the original handles.
fn replace_use_in(ir: &mut Ir, e: ExprId, old: LocalId, with: ExprId) -> bool {
    match ir[e].clone() {
        Expr::ArrayAccess { array, index, .. } => {
            if is_local(ir, index, old) {
                if let Expr::ArrayAccess { index, .. } = &mut ir.exprs[e.0 as usize] {
                    *index = with;
                }
                return true;
            }
            replace_use_in(ir, array, old, with) || replace_use_in(ir, index, old, with)
        }
        Expr::Arithmetic { left, right, .. } => {
            if is_local(ir, left, old) {
                if let Expr::Arithmetic { left, .. } = &mut ir.exprs[e.0 as usize] {
                    *left = with;
                }
                return true;
            }
            if is_local(ir, right, old) {
                if let Expr::Arithmetic { right, .. } = &mut ir.exprs[e.0 as usize] {
                    *right = with;
                }
                return true;
            }
            replace_use_in(ir, left, old, with) || replace_use_in(ir, right, old, with)
        }
        Expr::Call { args, .. } => {
            for (p, &a) in args.iter().enumerate() {
                if is_local(ir, a, old) {
                    if let Expr::Call { args, .. } = &mut ir.exprs[e.0 as usize] {
                        args[p] = with;
                    }
                    return true;
                }
            }
            false
        }
        Expr::Cast { expr, .. } => {
            if is_local(ir, expr, old) {
                if let Expr::Cast { expr, .. } = &mut ir.exprs[e.0 as usize] {
                    *expr = with;
                }
                return true;
            }
            replace_use_in(ir, expr, old, with)
        }
        _ => false,
    }
}

fn replace_use(ir: &mut Ir, user: StmtId, old: LocalId, with: ExprId) -> bool {
    match ir[user].clone() {
        Stmt::Return { value: Some(v) } => {
            if is_local(ir, v, old) {
                ir.stmts[user.0 as usize] = Stmt::Return { value: Some(with) };
                true
            } else {
                replace_use_in(ir, v, old, with)
            }
        }
        Stmt::Assign { target, value } => {
            if is_local(ir, value, old) {
                ir.stmts[user.0 as usize] = Stmt::Assign { target, value: with };
                true
            } else {
                replace_use_in(ir, value, old, with)
            }
        }
        _ => false,
    }
}

fn post_inc_fold(ctx: &mut PassCtx, census: &Census, list: &mut Vec<StmtId>, start: usize) -> bool {
    let read = list[start];
    let Some((temp, field)) = assign_local_target(ctx.ir, read) else {
        return false;
    };
    if !is_var_name(ctx.ir, temp)
        || !matches!(ctx.ir[field], Expr::Field { .. } | Expr::ArrayAccess { .. })
        || census.address_taken(ctx.ir, temp)
    {
        return false;
    }
    let mut position = start + 1;
    let mut old = temp;
    if let Some(&copy) = list.get(position) {
        if let Some((cl, cv)) = assign_local_target(ctx.ir, copy) {
            if is_var_name(ctx.ir, cl) && is_local(ctx.ir, cv, temp) && !census.address_taken(ctx.ir, cl) {
                old = cl;
                position += 1;
            }
        }
    }
    if position + 1 >= list.len() {
        return false;
    }
    let (store, user) = (list[position], list[position + 1]);
    let Stmt::Assign { target, value } = ctx.ir[store] else {
        return false;
    };
    let Expr::Arithmetic {
        op: op @ (ArithOp::Add | ArithOp::Sub),
        left,
        right,
        ..
    } = ctx.ir[value]
    else {
        return false;
    };
    if !same_place(ctx.ir, target, field)
        || !is_local(ctx.ir, left, temp)
        || !matches!(ctx.ir[right], Expr::Const { value: Const::Int(1) })
    {
        return false;
    }
    let rest = &list[position + 1..];
    let uses: u32 = rest.iter().map(|&s| stmt_mentions_deep(ctx.ir, s, old)).sum();
    if uses != 1 || stmt_mentions_deep(ctx.ir, user, old) != 1 {
        return false;
    }
    if old != temp && rest.iter().any(|&s| stmt_mentions(ctx.ir, s, temp)) {
        return false;
    }
    if !order_free(ctx.ir, user, old, field) {
        return false;
    }
    let delta = if op == ArithOp::Add { 1 } else { -1 };
    let repl = ctx.ir.push_expr(Expr::PostIncrement { target: field, delta });
    if !replace_use(ctx.ir, user, old, repl) {
        return false;
    }
    list.drain(start..=position);
    true
}

/// `t = this.pos; this.pos = t + 1; ... t ...` -> `... this.pos++ ...`
/// (`IRPostIncrementRecovery`).
pub fn post_increment_recovery(ctx: &mut PassCtx) -> bool {
    let census = ctx.take_census();
    let mut changed = false;
    for b in blocks_of(ctx.ir) {
        let mut list = ctx.ir.block(b).to_vec();
        let mut i = 0;
        let mut local = false;
        while i + 2 < list.len() {
            if post_inc_fold(ctx, &census, &mut list, i) {
                local = true;
            } else {
                i += 1;
            }
        }
        if local {
            *ctx.ir.block_mut(b) = list;
            changed = true;
        }
    }
    changed
}

// ---------------------------------------------------------------------------
// Position infos
// ---------------------------------------------------------------------------

const AUTO_FIELDS: [&str; 4] = ["fileName", "lineNumber", "className", "methodName"];

/// The `ObjectLiteral` of an auto-filled position (through casts), as
/// (field list, the argument as written).
fn pos_literal(ctx: &PassCtx, e: ExprId) -> Option<Vec<(PosField, PosValue)>> {
    let node = strip_casts(ctx.ir, e);
    let Expr::ObjectLiteral { fields } = &ctx.ir[node] else {
        return None;
    };
    if fields.len() != AUTO_FIELDS.len()
        || !AUTO_FIELDS
            .iter()
            .all(|n| fields.iter().any(|(f, _)| &**f == *n))
    {
        return None;
    }
    let mut out = Vec::new();
    for (name, v) in fields {
        let key = match &**name {
            "fileName" => PosField::FileName,
            "lineNumber" => PosField::LineNumber,
            "className" => PosField::ClassName,
            _ => PosField::MethodName,
        };
        let value = match &ctx.ir[*v] {
            Expr::Const {
                value: Const::Int(i),
            } => PosValue::Int(*i),
            Expr::Const { .. } => PosValue::Str(str_const(ctx, *v)?.into()),
            _ => return None,
        };
        out.push((key, value));
    }
    Some(out)
}

fn is_pos_infos_type(ctx: &PassCtx, ty: RefType) -> bool {
    let Type::Virtual { fields } = &ctx.code[ty] else {
        return false;
    };
    let names: Vec<String> = fields.iter().map(|f| ctx.code[f.name].to_string()).collect();
    let has = |n: &str| names.iter().any(|x| x == n);
    AUTO_FIELDS.iter().all(|n| has(n))
        && (names.len() == 4 || (names.len() == 5 && has("customParams")))
}

fn position_param(ctx: &PassCtx, call: ExprId) -> bool {
    let Expr::Call {
        target: Some(t),
        args,
        ..
    } = &ctx.ir[call]
    else {
        return false;
    };
    let ty = ctx.ty(*t);
    let Some(sig) = ty.as_fun(ctx.code) else {
        return false;
    };
    if args.is_empty() || sig.args.len() != args.len() {
        return false;
    }
    is_pos_infos_type(ctx, *sig.args.last().unwrap())
}

fn reg_mentioned(op: &Opcode, reg: u32) -> bool {
    format!("{op:?}").contains(&format!("Reg({reg})"))
}

fn function_reads_position(ctx: &PassCtx, f: RefFun, depth: u32) -> bool {
    if depth > 4 {
        return true;
    }
    let Some(func) = ctx.code.get(f).as_fn() else {
        return true;
    };
    let nargs = func.ty(ctx.code).args.len();
    if nargs == 0 {
        return true;
    }
    let reg = (nargs - 1) as u32;
    for op in &func.ops {
        if !reg_mentioned(op, reg) {
            continue;
        }
        let (dst, callee, args): (u32, RefFun, Vec<u32>) = match op {
            Opcode::Call1 { dst, fun, arg0 } => (dst.0, *fun, vec![arg0.0]),
            Opcode::Call2 { dst, fun, arg0, arg1 } => (dst.0, *fun, vec![arg0.0, arg1.0]),
            Opcode::Call3 { dst, fun, arg0, arg1, arg2 } => (dst.0, *fun, vec![arg0.0, arg1.0, arg2.0]),
            Opcode::Call4 { dst, fun, arg0, arg1, arg2, arg3 } => {
                (dst.0, *fun, vec![arg0.0, arg1.0, arg2.0, arg3.0])
            }
            Opcode::CallN { dst, fun, args } => (dst.0, *fun, args.iter().map(|r| r.0).collect()),
            _ => return true,
        };
        let only_last = args.last() == Some(&reg) && !args[..args.len() - 1].contains(&reg) && dst != reg;
        if !only_last || function_reads_position(ctx, callee, depth + 1) {
            return true;
        }
    }
    false
}

fn position_observed(ctx: &PassCtx, call: ExprId) -> bool {
    let Expr::Call {
        target: Some(t), ..
    } = &ctx.ir[call]
    else {
        return true;
    };
    match const_fun(ctx.ir, *t) {
        Some(f) => function_reads_position(ctx, f, 0),
        None => true,
    }
}

fn tag_pos(ctx: &mut PassCtx, call: ExprId, arg: ExprId) -> bool {
    let Some(fields) = pos_literal(ctx, arg) else {
        return false;
    };
    if !position_param(ctx, call) || position_observed(ctx, call) {
        return false;
    }
    let tagged = ctx.ir.push_expr(Expr::PosInfos {
        fields,
        original: arg,
    });
    if let Expr::Call { args, .. } = &mut ctx.ir.exprs[call.0 as usize] {
        *args.last_mut().unwrap() = tagged;
    }
    true
}

fn calls_in(ir: &Ir, stmts: &[StmtId]) -> Vec<ExprId> {
    let mut out = Vec::new();
    for &s in stmts {
        for k in reachable_from(ir, s) {
            walk_stmt_exprs(ir, k, &mut |e| {
                if matches!(ir[e], Expr::Call { .. }) {
                    out.push(e);
                }
            });
        }
    }
    out
}

/// Replace auto-filled `?pos:haxe.PosInfos` arguments by `PosInfos` nodes
/// (`IRPosInfosFolder`).
pub fn pos_infos_folder(ctx: &mut PassCtx) -> bool {
    let census = ctx.take_census();
    let mut changed = false;
    // 1. Literal passed straight to a call.
    for s in reachable_stmts(ctx.ir) {
        let mut calls = Vec::new();
        walk_stmt_exprs(ctx.ir, s, &mut |e| {
            if matches!(ctx.ir[e], Expr::Call { .. }) {
                calls.push(e);
            }
        });
        for c in calls {
            if position_param(ctx, c) {
                let Expr::Call { args, .. } = &ctx.ir[c] else {
                    continue;
                };
                let last = *args.last().unwrap();
                changed |= tag_pos(ctx, c, last);
            }
        }
    }
    // 2. `pos = {..}; f(a, pos)`: fold the literal into the one call reading it.
    for b in blocks_of(ctx.ir) {
        let mut list = ctx.ir.block(b).to_vec();
        let mut i = 0;
        let mut local = false;
        while i < list.len() {
            let s = list[i];
            let Some((tl, tv)) = assign_local_target(ctx.ir, s) else {
                i += 1;
                continue;
            };
            if pos_literal(ctx, tv).is_none() {
                i += 1;
                continue;
            }
            let calls = calls_in(ctx.ir, &list[i + 1..]);
            let call = calls.iter().copied().find(|&c| {
                matches!(&ctx.ir[c], Expr::Call { args, .. }
                    if args.last().is_some_and(|&l| is_local(ctx.ir, l, tl)))
            });
            let converted = if call.is_none() {
                calls.iter().find_map(|&c| match &ctx.ir[c] {
                    Expr::Call { args, .. } => args.last().copied().filter(|&l| {
                        matches!(&ctx.ir[l], Expr::Cast { expr, .. } if is_local(ctx.ir, *expr, tl))
                    }),
                    _ => None,
                })
            } else {
                None
            };
            let single_use = census.reads(tl) == 1 && census.writes(tl) == 1;
            if let (Some(cast), true) = (converted, single_use) {
                if let Expr::Cast { expr, .. } = &mut ctx.ir.exprs[cast.0 as usize] {
                    *expr = tv;
                }
                list.remove(i);
                local = true;
                continue;
            }
            if let Some(c) = call {
                if position_param(ctx, c) && single_use {
                    if !tag_pos(ctx, c, tv) {
                        let Expr::Call { target, .. } = &ctx.ir[c] else {
                            unreachable!()
                        };
                        if !target.is_some_and(|t| const_fun(ctx.ir, t).is_some()) {
                            i += 1;
                            continue;
                        }
                        if let Expr::Call { args, .. } = &mut ctx.ir.exprs[c.0 as usize] {
                            *args.last_mut().unwrap() = tv;
                        }
                    }
                    list.remove(i);
                    local = true;
                    continue;
                }
            }
            if pos_fold_into_cast(ctx, &census, b, &mut list, i) {
                local = true;
                continue;
            }
            i += 1;
        }
        if local {
            *ctx.ir.block_mut(b) = list;
            changed = true;
        }
    }
    changed
}

/// `a = {..}; [t = a;] b = (a : PosInfos)`: build the literal where it is
/// converted.
fn pos_fold_into_cast(ctx: &mut PassCtx, census: &Census, block: StmtId, list: &mut Vec<StmtId>, i: usize) -> bool {
    let stmt = list[i];
    let Some((tl, tv)) = assign_local_target(ctx.ir, stmt) else {
        return false;
    };
    // Registers of the catch variables of the `try` bodies `block` lies in.
    let mut trap: Vec<u32> = Vec::new();
    for s in reachable_stmts(ctx.ir) {
        if let Stmt::TryCatch {
            try_blk,
            catch_local: Some(l),
            ..
        } = ctx.ir[s]
        {
            if reachable_from(ctx.ir, try_blk).contains(&block) {
                trap.push(ctx.ir[l].reg);
            }
        }
    }
    let mut dead: Vec<usize> = Vec::new();
    if trap.contains(&ctx.ir[tl].reg) {
        dead.push(i);
    }
    let mut j = i + 1;
    while j < list.len() {
        match assign_local_target(ctx.ir, list[j]) {
            Some((l, v)) if trap.contains(&ctx.ir[l].reg) && is_local(ctx.ir, v, tl) => {
                dead.push(j);
                j += 1;
            }
            _ => break,
        }
    }
    let Some(&follower) = list.get(j) else {
        return false;
    };
    let Stmt::Assign { value, .. } = ctx.ir[follower] else {
        return false;
    };
    let Expr::Cast { expr, .. } = ctx.ir[value] else {
        return false;
    };
    if !is_local(ctx.ir, expr, tl) {
        return false;
    }
    if !dead.contains(&i) {
        if census.reads(tl) != 1 + dead.len() as u32 || census.writes(tl) != 1 {
            return false;
        }
    } else if list[j + 1..].iter().any(|&s| stmt_mentions(ctx.ir, s, tl)) {
        return false;
    }
    if let Expr::Cast { expr, .. } = &mut ctx.ir.exprs[value.0 as usize] {
        *expr = tv;
    }
    for &k in dead.iter().rev() {
        list.remove(k);
    }
    true
}

// ---------------------------------------------------------------------------
// Interface cache collapsing
// ---------------------------------------------------------------------------

struct Icc {
    continued: bool,
}

impl Icc {
    /// `stmts` without a trailing `continue`, remembered for re-adding.
    fn tail(&mut self, ir: &Ir, b: StmtId) -> Vec<StmtId> {
        let l = stmts_of(ir, b);
        if let Some(&last) = l.last() {
            if matches!(ir[last], Stmt::Continue { .. }) {
                self.continued = true;
                return l[..l.len() - 1].to_vec();
            }
        }
        l.to_vec()
    }
}

fn is_cache_slot(ctx: &PassCtx, obj: LocalId, name: &str) -> bool {
    let mut cur = Some(ctx.ir[obj].ty);
    let mut hops = 0;
    while let Some(t) = cur {
        let Some(o) = t.as_obj(ctx.code) else { break };
        if o.own_fields.iter().any(|f| &*f.name(ctx.code) == name) {
            return false;
        }
        cur = o.super_;
        hops += 1;
        if hops > 64 {
            break;
        }
    }
    name.starts_with("__hidden")
}

fn null_assign(ctx: &PassCtx, s: StmtId) -> Option<(ExprId, LocalId)> {
    let Stmt::Assign { target, value } = ctx.ir[s] else {
        return None;
    };
    let l = as_local(ctx.ir, target)?;
    matches!(ctx.ir[value], Expr::Const { value: Const::Null }).then_some((target, l))
}

/// `t = x.<cache>; if (t == null) { t = x; x.<cache> = t }` as the converted
/// value expression.
fn load_and_fill(ctx: &PassCtx, icc: &mut Icc, load: StmtId, fill: StmtId, temp: LocalId, source: LocalId) -> Option<ExprId> {
    let Stmt::Assign {
        target: lt,
        value: lv,
    } = ctx.ir[load]
    else {
        return None;
    };
    if as_local(ctx.ir, lt) != Some(temp) {
        return None;
    }
    let Expr::Field {
        target: recv,
        name,
        ty,
        ..
    } = &ctx.ir[lv]
    else {
        return None;
    };
    if !is_local(ctx.ir, *recv, source)
        || !matches!(ctx.code[*ty], Type::Virtual { .. })
        || !is_cache_slot(ctx, source, name)
    {
        return None;
    }
    let name = name.clone();
    let Stmt::Conditional {
        cond,
        then_blk,
        else_blk,
    } = ctx.ir[fill]
    else {
        return None;
    };
    let Expr::Bool {
        op: BoolOp::IsNull,
        left: Some(cl),
        ..
    } = ctx.ir[cond]
    else {
        return None;
    };
    if !is_local(ctx.ir, cl, temp) || !icc.tail(ctx.ir, else_blk).is_empty() {
        return None;
    }
    let inner = icc.tail(ctx.ir, then_blk);
    let [convert, store] = inner[..] else {
        return None;
    };
    let (cl2, cv) = assign_local_target(ctx.ir, convert)?;
    if as_local(ctx.ir, strip_casts(ctx.ir, cv)) != Some(source) {
        return None;
    }
    let Stmt::Assign {
        target: st,
        value: sv,
    } = ctx.ir[store]
    else {
        return None;
    };
    let Expr::Field {
        target: srecv,
        name: sname,
        ..
    } = &ctx.ir[st]
    else {
        return None;
    };
    (is_local(ctx.ir, *srecv, source) && *sname == name && is_local(ctx.ir, sv, cl2)).then_some(cv)
}

fn null_test(ctx: &PassCtx, cond: ExprId) -> Option<(BoolOp, LocalId)> {
    match ctx.ir[cond] {
        Expr::Bool {
            op: op @ (BoolOp::IsNull | BoolOp::IsNotNull),
            left: Some(l),
            ..
        } => Some((op, as_local(ctx.ir, l)?)),
        _ => None,
    }
}

fn icc_collapse(ctx: &PassCtx, icc: &mut Icc, s: StmtId) -> Option<Stmt> {
    let Stmt::Conditional {
        cond,
        then_blk,
        else_blk,
    } = ctx.ir[s]
    else {
        return None;
    };
    let (op, source) = null_test(ctx, cond)?;
    let mut null_arm = icc.tail(ctx.ir, then_blk);
    let mut value_arm = icc.tail(ctx.ir, else_blk);
    if op == BoolOp::IsNotNull {
        std::mem::swap(&mut null_arm, &mut value_arm);
    }
    if !(null_arm.len() == 1 && value_arm.len() == 2) {
        return None;
    }
    let (null_target, null_local) = null_assign(ctx, null_arm[0])?;
    let load = value_arm[0];
    let temp = assign_local_target(ctx.ir, load).map_or(null_local, |(l, _)| l);
    let value = load_and_fill(ctx, icc, load, value_arm[1], temp, source)?;
    Some(Stmt::Assign {
        target: null_target,
        value,
    })
}

fn icc_unused(ctx: &PassCtx, s: StmtId) -> bool {
    let Stmt::Conditional {
        cond,
        then_blk,
        else_blk,
    } = ctx.ir[s]
    else {
        return false;
    };
    let Some((op, source)) = null_test(ctx, cond) else {
        return false;
    };
    let (mut null_arm, mut value_arm) = (stmts_of(ctx.ir, then_blk), stmts_of(ctx.ir, else_blk));
    if op == BoolOp::IsNotNull {
        std::mem::swap(&mut null_arm, &mut value_arm);
    }
    let ([n0], [load, fill]) = (null_arm, value_arm) else {
        return false;
    };
    let Some((_, nl)) = null_assign(ctx, *n0) else {
        return false;
    };
    let Some((lt, lv)) = assign_local_target(ctx.ir, *load) else {
        return false;
    };
    if lt == nl {
        return false;
    }
    let Expr::Field {
        target: recv, name, ..
    } = &ctx.ir[lv]
    else {
        return false;
    };
    if !is_local(ctx.ir, *recv, source) || !is_cache_slot(ctx, source, name) {
        return false;
    }
    let Stmt::Conditional {
        cond: fc,
        then_blk: ft,
        else_blk: fe,
    } = ctx.ir[*fill]
    else {
        return false;
    };
    let Expr::Bool {
        op: BoolOp::IsNull,
        left: Some(fl),
        ..
    } = ctx.ir[fc]
    else {
        return false;
    };
    if !is_local(ctx.ir, fl, lt) || !block_empty(ctx.ir, fe) {
        return false;
    }
    let [convert, store] = stmts_of(ctx.ir, ft)[..] else {
        return false;
    };
    let (Some((cl, cv)), Stmt::Assign { target: st, value: sv }) =
        (assign_local_target(ctx.ir, convert), &ctx.ir[store])
    else {
        return false;
    };
    as_local(ctx.ir, strip_casts(ctx.ir, cv)) == Some(source)
        && matches!(&ctx.ir[*st], Expr::Field { target, name: sn, .. }
            if is_local(ctx.ir, *target, source) && sn == name)
        && is_local(ctx.ir, *sv, cl)
}

/// The conversion of an object that is then copied to variables the debug
/// info names.
fn icc_with_copies(ctx: &mut PassCtx, icc: &mut Icc, s: StmtId) -> Option<Vec<Stmt>> {
    let Stmt::Conditional {
        cond,
        then_blk,
        else_blk,
    } = ctx.ir[s]
    else {
        return None;
    };
    let (op, source) = null_test(ctx, cond)?;
    let mut null_arm = icc.tail(ctx.ir, then_blk);
    let mut value_arm = icc.tail(ctx.ir, else_blk);
    if op == BoolOp::IsNotNull {
        std::mem::swap(&mut null_arm, &mut value_arm);
    }
    if null_arm.is_empty() || value_arm.len() < 3 {
        return None;
    }
    let null_write = null_arm[0];
    let (load, fill) = (value_arm[0], *value_arm.last().unwrap());
    let copies = &value_arm[1..value_arm.len() - 1];
    let (_, null_local) = null_assign(ctx, null_write)?;
    let (temp, lv) = assign_local_target(ctx.ir, load)?;
    let Expr::Field {
        target: lrecv,
        name: lname,
        ty,
        ..
    } = ctx.ir[lv].clone()
    else {
        return None;
    };
    if !is_local(ctx.ir, lrecv, source)
        || !matches!(ctx.code[ty], Type::Virtual { .. })
        || !is_cache_slot(ctx, source, &lname)
    {
        return None;
    }
    let Stmt::Conditional {
        cond: fc,
        then_blk: ft,
        else_blk: fe,
    } = ctx.ir[fill]
    else {
        return None;
    };
    let Expr::Bool {
        op: BoolOp::IsNull,
        left: Some(fl),
        ..
    } = ctx.ir[fc]
    else {
        return None;
    };
    if !is_local(ctx.ir, fl, temp) || !icc.tail(ctx.ir, fe).is_empty() {
        return None;
    }
    let copied = |ctx: &PassCtx, list: &[StmtId]| -> Option<Vec<(LocalId, StmtId)>> {
        list.iter()
            .map(|&st| {
                let (l, v) = assign_local_target(ctx.ir, st)?;
                is_local(ctx.ir, v, temp).then_some((l, st))
            })
            .collect()
    };
    let outer = copied(ctx, copies)?;
    let inner_stmts = icc.tail(ctx.ir, ft);
    if inner_stmts.len() < 3 {
        return None;
    }
    match copied(ctx, &null_arm[1..]) {
        Some(nc) if !nc.is_empty() => {
            let a: Vec<_> = nc.iter().map(|x| x.0).collect();
            let b: Vec<_> = outer.iter().map(|x| x.0).collect();
            if a != b || null_local != temp {
                return None;
            }
        }
        _ => {
            if null_arm.len() > 1 {
                return None;
            }
        }
    }
    let (convert, store) = (inner_stmts[0], *inner_stmts.last().unwrap());
    let inner = copied(ctx, &inner_stmts[1..inner_stmts.len() - 1])?;
    if inner.iter().map(|x| x.0).collect::<Vec<_>>() != outer.iter().map(|x| x.0).collect::<Vec<_>>() {
        return None;
    }
    if !(null_local == temp || outer.iter().any(|x| x.0 == null_local)) {
        return None;
    }
    let (ct, cv) = assign_local_target(ctx.ir, convert)?;
    if ct != temp || as_local(ctx.ir, strip_casts(ctx.ir, cv)) != Some(source) {
        return None;
    }
    let Stmt::Assign {
        target: st,
        value: sv,
    } = ctx.ir[store]
    else {
        return None;
    };
    let ok = matches!(&ctx.ir[st], Expr::Field { target, name, .. }
        if is_local(ctx.ir, *target, source) && *name == lname)
        && is_local(ctx.ir, sv, temp);
    if !ok {
        return None;
    }
    let temp_target = ctx.ir.push_expr(Expr::Local { local: temp });
    let mut out = vec![Stmt::Assign {
        target: temp_target,
        value: cv,
    }];
    for (_, c) in outer {
        out.push(ctx.ir[c].clone());
    }
    Some(out)
}

/// Undo HL's conversion of an object to an interface through its hidden
/// cache field (`IRInterfaceCacheCollapser`).
pub fn interface_cache_collapser(ctx: &mut PassCtx) -> bool {
    let mut changed = false;
    for b in blocks_of(ctx.ir) {
        let stmts = ctx.ir.block(b).to_vec();
        let mut out: Vec<StmtId> = Vec::with_capacity(stmts.len());
        let mut local = false;
        let mut i = 0;
        while i < stmts.len() {
            let s = stmts[i];
            let mut icc = Icc { continued: false };
            let mut span = 1;
            let mut replacement: Option<Vec<Stmt>> = None;
            match ctx.ir[s] {
                Stmt::Conditional { .. } => {
                    if icc_unused(ctx, s) {
                        local = true;
                        i += 1;
                        continue;
                    }
                    if let Some(st) = icc_collapse(ctx, &mut icc, s) {
                        replacement = Some(vec![st]);
                    } else {
                        icc.continued = false;
                        replacement = icc_with_copies(ctx, &mut icc, s);
                    }
                }
                Stmt::Assign { target, value } => {
                    if let (Some(tl), Some(&next), Expr::Field { target: recv, .. }) =
                        (as_local(ctx.ir, target), stmts.get(i + 1), &ctx.ir[value])
                    {
                        if let Some(rl) = as_local(ctx.ir, *recv) {
                            if &*ctx.ir[rl].name == "this" {
                                if let Some(v) = load_and_fill(ctx, &mut icc, s, next, tl, rl) {
                                    replacement = Some(vec![Stmt::Assign { target, value: v }]);
                                    span = 2;
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
            match replacement {
                Some(new_stmts) => {
                    for st in new_stmts {
                        let id = ctx.ir.push_stmt(st);
                        inherit_src(ctx.ir, id, s);
                        out.push(id);
                    }
                    if icc.continued {
                        let c = ctx.ir.push_stmt(Stmt::Continue { synthetic: true });
                        out.push(c);
                    }
                    i += span;
                    local = true;
                }
                None => {
                    out.push(s);
                    i += 1;
                }
            }
        }
        if local {
            *ctx.ir.block_mut(b) = out;
            changed = true;
        }
    }
    changed
}

// ---------------------------------------------------------------------------
// Anonymous object literals
// ---------------------------------------------------------------------------

fn stmt_uses(ir: &Ir, s: StmtId, l: LocalId) -> bool {
    stmt_mentions_deep(ir, s, l) > 0
}

fn is_identifier(s: &str) -> bool {
    let mut c = s.chars();
    c.next().is_some_and(|f| f.is_alphabetic() || f == '_') && c.all(|x| x.is_alphanumeric() || x == '_')
}

fn sink_allocations(ctx: &mut PassCtx, list: &mut Vec<StmtId>) -> bool {
    let mut changed = false;
    let mut i = 0;
    while i < list.len() {
        let s = list[i];
        if let Some((local, new)) = new_of(ctx, s) {
            let Expr::New { ty, .. } = ctx.ir[new] else {
                unreachable!()
            };
            if is_alloc_type(ctx, ty) {
                let mut k = i + 1;
                while k < list.len() && !stmt_uses(ctx.ir, list[k], local) {
                    k += 1;
                }
                if k > i + 1 && k < list.len() {
                    let first_is_store = matches!(&ctx.ir[list[k]], Stmt::Assign { target, .. }
                        if matches!(&ctx.ir[*target], Expr::Field { target: recv, .. } if is_local(ctx.ir, *recv, local)));
                    let no_blocks = list[i + 1..k]
                        .iter()
                        .all(|&b| !matches!(ctx.ir[b], Stmt::Block(_)));
                    if first_is_store && no_blocks {
                        let moved = list.remove(i);
                        list.insert(k - 1, moved);
                        changed = true;
                        continue;
                    }
                }
            }
        }
        i += 1;
    }
    changed
}

type Store = (Box<str>, ExprId, Vec<(LocalId, ExprId)>);

fn temps_fold_into(
    ctx: &PassCtx,
    value: ExprId,
    temps: &[(LocalId, ExprId)],
    list: &[StmtId],
    store_idx: usize,
) -> bool {
    if temps.is_empty() {
        return true;
    }
    let defs: HashMap<LocalId, ExprId> = temps.iter().copied().collect();
    let mut order: Vec<LocalId> = Vec::new();
    let mut replaceable = true;
    fn walk(
        ir: &Ir,
        e: ExprId,
        parent: Option<ExprId>,
        defs: &HashMap<LocalId, ExprId>,
        order: &mut Vec<LocalId>,
        replaceable: &mut bool,
    ) {
        if let Some(l) = as_local(ir, e) {
            if let Some(&d) = defs.get(&l) {
                if let Some(p) = parent {
                    if !matches!(
                        ir[p],
                        Expr::Arithmetic { .. }
                            | Expr::Bool { .. }
                            | Expr::Call { .. }
                            | Expr::Field { .. }
                            | Expr::Cast { .. }
                            | Expr::ArrayAccess { .. }
                            | Expr::New { .. }
                            | Expr::EnumConstruct { .. }
                            | Expr::EnumField { .. }
                            | Expr::ArrayLiteral { .. }
                    ) {
                        *replaceable = false;
                    }
                }
                walk(ir, d, None, defs, order, replaceable);
                order.push(l);
                return;
            }
        }
        let mut i = 0;
        while let Some(c) = expr_child(&ir[e], i) {
            walk(ir, c, Some(e), defs, order, replaceable);
            i += 1;
        }
    }
    walk(ctx.ir, value, None, &defs, &mut order, &mut replaceable);
    if !replaceable || order != temps.iter().map(|t| t.0).collect::<Vec<_>>() {
        return false;
    }
    for &(local, _) in temps {
        for &later in &list[store_idx + 1..] {
            if let Some((t, v)) = assign_local_target(ctx.ir, later) {
                if t == local {
                    if expr_mentions(ctx.ir, v, local) {
                        return false;
                    }
                    break;
                }
            }
            if stmt_uses(ctx.ir, later, local) {
                return false;
            }
        }
    }
    true
}

fn substitute_temps(ctx: &mut PassCtx, value: ExprId, temps: &[(LocalId, ExprId)]) -> ExprId {
    let mut value = value;
    for &(local, expr) in temps.iter().rev() {
        value = substitute_local_unshared(ctx.ir, value, local, expr).0;
    }
    value
}

/// Replace the single use of `local` in statement `s` (assign / return /
/// throw / expression statement) by `with`.
fn substitute_use(ir: &mut Ir, s: StmtId, local: LocalId, with: ExprId) -> bool {
    let kinds_ok = matches!(
        ir[s],
        Stmt::Assign { .. } | Stmt::Return { .. } | Stmt::Throw { .. } | Stmt::Expr { .. }
    );
    if !kinds_ok {
        return false;
    }
    let skip_target = assign_local_target(ir, s).is_some();
    let mut done = false;
    let mut i = 0;
    while let Some(e) = stmt_expr(&ir[s], i) {
        if !(skip_target && i == 0) {
            let (n, k) = substitute_local(ir, e, local, with);
            if k > 0 {
                done = true;
                if n != e {
                    *stmt_expr_mut(&mut ir.stmts[s.0 as usize], i).unwrap() = n;
                }
            }
        }
        i += 1;
    }
    done
}

fn anon_try_fold(ctx: &mut PassCtx, list: &mut Vec<StmtId>, start: usize) -> Option<(StmtId, usize)> {
    let s = list[start];
    let (temp, new) = new_of(ctx, s)?;
    let Expr::New { ty, .. } = ctx.ir[new] else {
        return None;
    };
    if !is_alloc_type(ctx, ty) {
        return None;
    }
    let mut stores: Vec<Store> = Vec::new();
    let mut pending: Vec<(LocalId, ExprId)> = Vec::new();
    let mut aliases: Vec<StmtId> = Vec::new();
    let mut j = start + 1;
    let mut end = j;
    while j < list.len() {
        let st = list[j];
        if let Stmt::Assign { target, value } = ctx.ir[st] {
            if let Some(tl) = as_local(ctx.ir, target) {
                if is_local(ctx.ir, value, temp) && tl != temp && !is_var_name(ctx.ir, tl) && pending.is_empty() {
                    aliases.push(st);
                    j += 1;
                    continue;
                }
            }
            if let Expr::Field {
                target: recv, name, ..
            } = ctx.ir[target].clone()
            {
                if is_local(ctx.ir, recv, temp)
                    && !expr_mentions(ctx.ir, value, temp)
                    && stores.iter().all(|(n, _, _)| *n != name)
                {
                    if !temps_fold_into(ctx, value, &pending, list, j) {
                        break;
                    }
                    stores.push((name, value, take(&mut pending)));
                    j += 1;
                    end = j;
                    continue;
                }
            }
            if let Some(tl) = as_local(ctx.ir, target) {
                if is_var_name(ctx.ir, tl)
                    && tl != temp
                    && !expr_mentions(ctx.ir, value, temp)
                    && pending.iter().all(|(l, _)| *l != tl)
                {
                    pending.push((tl, value));
                    j += 1;
                    continue;
                }
            }
        }
        break;
    }
    j = end;
    if stores.is_empty() {
        return None;
    }
    let moved: Vec<StmtId> = list[start + 1..j]
        .iter()
        .copied()
        .filter(|x| aliases.contains(x))
        .collect();
    if !moved.is_empty() {
        let kept: Vec<StmtId> = list[start + 1..j]
            .iter()
            .copied()
            .filter(|x| !moved.contains(x))
            .collect();
        let n = moved.len();
        let mut repl = kept;
        repl.extend(moved);
        list.splice(start + 1..j, repl);
        j -= n;
    }
    let literal = ctx.ir.push_expr(Expr::ObjectLiteral { fields: Vec::new() });
    let mut commit = |ctx: &mut PassCtx, stores: Vec<Store>| {
        let fields: Vec<(Box<str>, ExprId)> = stores
            .into_iter()
            .map(|(n, v, t)| (n, substitute_temps(ctx, v, &t)))
            .collect();
        if let Expr::ObjectLiteral { fields: f } = &mut ctx.ir.exprs[literal.0 as usize] {
            *f = fields;
        }
    };
    if is_var_name(ctx.ir, temp)
        && j < list.len()
        && reads_deep(ctx.ir, list[j], temp) == 1
        && !list[j + 1..].iter().any(|&l| stmt_uses(ctx.ir, l, temp))
        && substitute_use(ctx.ir, list[j], temp, literal)
    {
        commit(ctx, stores);
        let consumer = list[j];
        inherit_src(ctx.ir, consumer, s);
        return Some((consumer, j - start + 1));
    }
    if matches!(ctx.code[ty], Type::DynObj) && stores.iter().all(|(n, _, _)| is_identifier(n)) {
        return None;
    }
    if let Type::Virtual { fields } = &ctx.code[ty] {
        let mut want: Vec<String> = fields.iter().map(|f| ctx.code[f.name].to_string()).collect();
        let mut have: Vec<String> = stores.iter().map(|(n, _, _)| n.to_string()).collect();
        want.sort();
        have.sort();
        if want != have {
            return None;
        }
    }
    commit(ctx, stores);
    let target = match ctx.ir[s] {
        Stmt::Assign { target, .. } => target,
        _ => unreachable!(),
    };
    ctx.ir.stmts[s.0 as usize] = Stmt::Assign {
        target,
        value: literal,
    };
    Some((s, j - start))
}

/// `t = {}; t.f1 = e1; ...; use(t)` -> `use({f1: e1, ...})`
/// (`IRAnonObjectLiteralOptimizer`).
pub fn anon_object_literal_optimizer(ctx: &mut PassCtx) -> bool {
    let mut changed = false;
    for b in blocks_of(ctx.ir) {
        let mut list = ctx.ir.block(b).to_vec();
        let mut local = sink_allocations(ctx, &mut list);
        loop {
            let mut out: Vec<StmtId> = Vec::with_capacity(list.len());
            let mut any = false;
            let mut i = 0;
            while i < list.len() {
                if let Some((consumer, consumed)) = anon_try_fold(ctx, &mut list, i) {
                    out.push(consumer);
                    i += consumed;
                    any = true;
                    continue;
                }
                out.push(list[i]);
                i += 1;
            }
            list = out;
            if !any {
                break;
            }
            local = true;
        }
        if local {
            *ctx.ir.block_mut(b) = list;
            changed = true;
        }
    }
    changed
}


// ---------------------------------------------------------------------------
// Default argument recovery
// (crashlink IRDefaultArgumentRecovery / IRNullableDefaultRecovery)
// ---------------------------------------------------------------------------

/// Registers an opcode reads (crashlink `_op_reads`: every register operand,
/// `dst` included for `Setref`/`Incr`/`Decr`; `EndTrap`'s operand is the trap
/// handler, not a register read).
fn op_read_regs(op: &Opcode, f: &mut impl FnMut(u32)) {
    use Opcode::*;
    let dst_is_read = matches!(op, Setref { .. } | Incr { .. } | Decr { .. });
    let dst = match op {
        Mov { dst, .. }
        | Int { dst, .. }
        | Float { dst, .. }
        | Bool { dst, .. }
        | Bytes { dst, .. }
        | String { dst, .. }
        | Null { dst }
        | Add { dst, .. }
        | Sub { dst, .. }
        | Mul { dst, .. }
        | SDiv { dst, .. }
        | UDiv { dst, .. }
        | SMod { dst, .. }
        | UMod { dst, .. }
        | Shl { dst, .. }
        | SShr { dst, .. }
        | UShr { dst, .. }
        | And { dst, .. }
        | Or { dst, .. }
        | Xor { dst, .. }
        | Neg { dst, .. }
        | Not { dst, .. }
        | Incr { dst }
        | Decr { dst }
        | Call0 { dst, .. }
        | Call1 { dst, .. }
        | Call2 { dst, .. }
        | Call3 { dst, .. }
        | Call4 { dst, .. }
        | CallN { dst, .. }
        | CallMethod { dst, .. }
        | CallThis { dst, .. }
        | CallClosure { dst, .. }
        | StaticClosure { dst, .. }
        | InstanceClosure { dst, .. }
        | VirtualClosure { dst, .. }
        | GetGlobal { dst, .. }
        | Field { dst, .. }
        | GetThis { dst, .. }
        | DynGet { dst, .. }
        | ToDyn { dst, .. }
        | ToSFloat { dst, .. }
        | ToUFloat { dst, .. }
        | ToInt { dst, .. }
        | SafeCast { dst, .. }
        | UnsafeCast { dst, .. }
        | ToVirtual { dst, .. }
        | GetI8 { dst, .. }
        | GetI16 { dst, .. }
        | GetMem { dst, .. }
        | GetArray { dst, .. }
        | New { dst }
        | ArraySize { dst, .. }
        | Type { dst, .. }
        | GetType { dst, .. }
        | GetTID { dst, .. }
        | Ref { dst, .. }
        | Unref { dst, .. }
        | MakeEnum { dst, .. }
        | EnumAlloc { dst, .. }
        | EnumIndex { dst, .. }
        | EnumField { dst, .. }
        | RefData { dst, .. }
        | RefOffset { dst, .. } => Some(dst.0),
        _ => None,
    };
    if dst_is_read {
        if let Some(d) = dst {
            f(d);
        }
    }
    match op {
        Mov { src, .. }
        | Neg { src, .. }
        | Not { src, .. }
        | SetGlobal { src, .. }
        | SetThis { src, .. }
        | ToDyn { src, .. }
        | ToSFloat { src, .. }
        | ToUFloat { src, .. }
        | ToInt { src, .. }
        | SafeCast { src, .. }
        | UnsafeCast { src, .. }
        | ToVirtual { src, .. }
        | GetType { src, .. }
        | GetTID { src, .. }
        | Ref { src, .. }
        | Unref { src, .. }
        | RefData { src, .. } => f(src.0),
        Add { a, b, .. }
        | Sub { a, b, .. }
        | Mul { a, b, .. }
        | SDiv { a, b, .. }
        | UDiv { a, b, .. }
        | SMod { a, b, .. }
        | UMod { a, b, .. }
        | Shl { a, b, .. }
        | SShr { a, b, .. }
        | UShr { a, b, .. }
        | And { a, b, .. }
        | Or { a, b, .. }
        | Xor { a, b, .. }
        | JSLt { a, b, .. }
        | JSGte { a, b, .. }
        | JSGt { a, b, .. }
        | JSLte { a, b, .. }
        | JULt { a, b, .. }
        | JUGte { a, b, .. }
        | JNotLt { a, b, .. }
        | JNotGte { a, b, .. }
        | JEq { a, b, .. }
        | JNotEq { a, b, .. } => {
            f(a.0);
            f(b.0);
        }
        Call1 { arg0, .. } => f(arg0.0),
        Call2 { arg0, arg1, .. } => {
            f(arg0.0);
            f(arg1.0);
        }
        Call3 {
            arg0, arg1, arg2, ..
        } => {
            f(arg0.0);
            f(arg1.0);
            f(arg2.0);
        }
        Call4 {
            arg0,
            arg1,
            arg2,
            arg3,
            ..
        } => {
            f(arg0.0);
            f(arg1.0);
            f(arg2.0);
            f(arg3.0);
        }
        CallN { args, .. }
        | CallMethod { args, .. }
        | CallThis { args, .. }
        | MakeEnum { args, .. } => args.iter().for_each(|r| f(r.0)),
        CallClosure { fun, args, .. } => {
            f(fun.0);
            args.iter().for_each(|r| f(r.0));
        }
        InstanceClosure { obj, .. } | VirtualClosure { obj, .. } | Field { obj, .. } => f(obj.0),
        DynGet { obj, .. } => f(obj.0),
        SetField { obj, src, .. } | DynSet { obj, src, .. } => {
            f(obj.0);
            f(src.0);
        }
        JTrue { cond, .. } | JFalse { cond, .. } => f(cond.0),
        JNull { reg, .. } | JNotNull { reg, .. } | Switch { reg, .. } | NullCheck { reg } => {
            f(reg.0)
        }
        Ret { ret } => f(ret.0),
        Throw { exc } | Rethrow { exc } | Trap { exc, .. } => f(exc.0),
        GetI8 { bytes, index, .. } | GetI16 { bytes, index, .. } | GetMem { bytes, index, .. } => {
            f(bytes.0);
            f(index.0);
        }
        GetArray { array, index, .. } => {
            f(array.0);
            f(index.0);
        }
        SetI8 {
            bytes, index, src, ..
        }
        | SetI16 {
            bytes, index, src, ..
        }
        | SetMem {
            bytes, index, src, ..
        } => {
            f(bytes.0);
            f(index.0);
            f(src.0);
        }
        SetArray {
            array, index, src, ..
        } => {
            f(array.0);
            f(index.0);
            f(src.0);
        }
        ArraySize { array, .. } => f(array.0),
        Setref { value, .. } => f(value.0),
        EnumIndex { value, .. } | EnumField { value, .. } => f(value.0),
        SetEnumField { value, src, .. } => {
            f(value.0);
            f(src.0);
        }
        RefOffset { reg, offset, .. } => {
            f(reg.0);
            f(offset.0);
        }
        Prefetch { value, .. } => f(value.0),
        Asm { reg, .. } => f(reg.0),
        _ => {}
    }
}

/// The register an opcode writes (`Setref` writes through `dst`, not to it).
fn op_write_reg(op: &Opcode) -> Option<u32> {
    use Opcode::*;
    if matches!(op, Setref { .. }) {
        return None;
    }
    match op {
        Mov { dst, .. }
        | Int { dst, .. }
        | Float { dst, .. }
        | Bool { dst, .. }
        | Bytes { dst, .. }
        | String { dst, .. }
        | Null { dst }
        | Add { dst, .. }
        | Sub { dst, .. }
        | Mul { dst, .. }
        | SDiv { dst, .. }
        | UDiv { dst, .. }
        | SMod { dst, .. }
        | UMod { dst, .. }
        | Shl { dst, .. }
        | SShr { dst, .. }
        | UShr { dst, .. }
        | And { dst, .. }
        | Or { dst, .. }
        | Xor { dst, .. }
        | Neg { dst, .. }
        | Not { dst, .. }
        | Incr { dst }
        | Decr { dst }
        | Call0 { dst, .. }
        | Call1 { dst, .. }
        | Call2 { dst, .. }
        | Call3 { dst, .. }
        | Call4 { dst, .. }
        | CallN { dst, .. }
        | CallMethod { dst, .. }
        | CallThis { dst, .. }
        | CallClosure { dst, .. }
        | StaticClosure { dst, .. }
        | InstanceClosure { dst, .. }
        | VirtualClosure { dst, .. }
        | GetGlobal { dst, .. }
        | Field { dst, .. }
        | GetThis { dst, .. }
        | DynGet { dst, .. }
        | ToDyn { dst, .. }
        | ToSFloat { dst, .. }
        | ToUFloat { dst, .. }
        | ToInt { dst, .. }
        | SafeCast { dst, .. }
        | UnsafeCast { dst, .. }
        | ToVirtual { dst, .. }
        | GetI8 { dst, .. }
        | GetI16 { dst, .. }
        | GetMem { dst, .. }
        | GetArray { dst, .. }
        | New { dst }
        | ArraySize { dst, .. }
        | Type { dst, .. }
        | GetType { dst, .. }
        | GetTID { dst, .. }
        | Ref { dst, .. }
        | Unref { dst, .. }
        | MakeEnum { dst, .. }
        | EnumAlloc { dst, .. }
        | EnumIndex { dst, .. }
        | EnumField { dst, .. }
        | RefData { dst, .. }
        | RefOffset { dst, .. } => Some(dst.0),
        _ => None,
    }
}

/// The default-load opcode operand of an `Int`/`Float`/`Bool` prologue load
/// (crashlink `default_arg_regs` result values).
#[derive(Debug, Clone, Copy)]
enum DefaultLoad {
    Int(i32),
    Float(f64),
    Bool(bool),
}

/// Parameter registers `func` gives a default value (crashlink
/// `default_arg_regs`): HL passes an optional basic-typed argument as an
/// `hl.Ref` and opens the function with `if (flag == null) v = false else
/// v = *flag` for each one, in order.
fn default_arg_loads(code: &Bytecode, func: &Function) -> HashMap<u32, DefaultLoad> {
    let arity = func.ty(code).args.len() as u32;
    let ops = &func.ops;
    let mut found: HashMap<u32, DefaultLoad> = HashMap::new();
    let mut i = 0usize;
    while i + 3 < ops.len() {
        let (test, load, skip, unref) = (&ops[i], &ops[i + 1], &ops[i + 2], &ops[i + 3]);
        let loaded = match load {
            Opcode::Int { dst, .. } | Opcode::Float { dst, .. } | Opcode::Bool { dst, .. } => {
                Some(dst.0)
            }
            _ => None,
        };
        // A default of a reference type (`s = ""`) is set in place, and comes
        // before or between the ones that open on a reference.
        if let (Opcode::JNotNull { reg, offset }, Some(loaded)) = (test, loaded) {
            if *offset == 2
                && reg.0 < arity
                && matches!(skip, Opcode::Mov { dst, src } | Opcode::ToDyn { dst, src }
                    if dst.0 == reg.0 && src.0 == loaded)
            {
                i += 3;
                continue;
            }
        }
        let ok = match (test, load, skip, unref) {
            (
                Opcode::JNotNull { reg, offset },
                Opcode::Int { dst: ldst, ptr },
                Opcode::JAlways { offset: soff },
                Opcode::Unref { src, dst },
            ) => {
                *offset == 2
                    && reg.0 < arity
                    && *soff == 1
                    && src.0 == reg.0
                    && dst.0 == ldst.0
                    && {
                        found.insert(reg.0, DefaultLoad::Int(code[*ptr]));
                        true
                    }
            }
            (
                Opcode::JNotNull { reg, offset },
                Opcode::Float { dst: ldst, ptr },
                Opcode::JAlways { offset: soff },
                Opcode::Unref { src, dst },
            ) => {
                *offset == 2
                    && reg.0 < arity
                    && *soff == 1
                    && src.0 == reg.0
                    && dst.0 == ldst.0
                    && {
                        found.insert(reg.0, DefaultLoad::Float(code[*ptr]));
                        true
                    }
            }
            (
                Opcode::JNotNull { reg, offset },
                Opcode::Bool { dst: ldst, value },
                Opcode::JAlways { offset: soff },
                Opcode::Unref { src, dst },
            ) => {
                *offset == 2
                    && reg.0 < arity
                    && *soff == 1
                    && src.0 == reg.0
                    && dst.0 == ldst.0
                    && {
                        found.insert(reg.0, DefaultLoad::Bool(*value));
                        true
                    }
            }
            _ => false,
        };
        if !ok {
            break;
        }
        i += 4;
    }
    // A default register read or written before its `Unref` pair is dead.
    let mut pending: std::collections::HashSet<u32> = found.keys().copied().collect();
    for op in &ops[i..] {
        if pending.is_empty() {
            break;
        }
        let mut hit = Vec::new();
        op_read_regs(op, &mut |r| {
            if pending.contains(&r) {
                hit.push(r);
            }
        });
        for reg in &hit {
            found.remove(reg);
        }
        for reg in hit {
            pending.remove(&reg);
        }
        if let Some(w) = op_write_reg(op) {
            pending.remove(&w);
        }
    }
    found
}

/// The defaults of an abstract method, which has none of its own: it is
/// declared with plain basic parameters, but the implementations that
/// override it take each optional one by reference and open with the check
/// giving the default (crashlink `overriding_default_arg_regs`).
fn overriding_default_arg_loads(
    code: &Bytecode,
    func: &Function,
) -> HashMap<u32, (RefFun, DefaultLoad)> {
    // An abstract method's body is `throw null`.
    if func.ops.len() != 2
        || !matches!(func.ops[0], Opcode::Null { .. })
        || !matches!(func.ops[1], Opcode::Throw { .. })
    {
        return HashMap::new();
    }
    // The `Obj` type that declares `func` as a prototype.
    let owner = code.types.iter().position(|t| {
        t.get_type_obj()
            .is_some_and(|obj| obj.protos.iter().any(|p| p.findex == func.findex))
    });
    let Some(owner) = owner else {
        return HashMap::new();
    };
    let name = partial_func_name(code, func.findex);
    let mut found: HashMap<u32, (RefFun, DefaultLoad)> = HashMap::new();
    for (ti, typ) in code.types.iter().enumerate() {
        let Some(obj) = typ.get_type_obj() else {
            continue;
        };
        if ti == owner {
            continue;
        }
        // Walk the super chain to see whether `typ` derives from `owner`.
        let mut cur = Some(ti);
        let mut hops = 0usize;
        while let Some(c) = cur {
            if c == owner {
                break;
            }
            hops += 1;
            if hops > 64 {
                cur = None;
                break;
            }
            let Some(cobj) = code.types.get(c).and_then(|t| t.get_type_obj()) else {
                cur = None;
                break;
            };
            match cobj.super_ {
                Some(s) if s.0 > 0 && s.0 < code.types.len() => cur = Some(s.0),
                _ => cur = None,
            }
        }
        if cur != Some(owner) {
            continue;
        }
        for proto in &obj.protos {
            if code[proto.name].as_str() != name {
                continue;
            }
            let Some(impl_) = proto.findex.as_fn(code) else {
                continue;
            };
            for (reg, load) in default_arg_loads(code, impl_) {
                if (1..16).contains(&reg) {
                    found.entry(reg).or_insert((proto.findex, load));
                }
            }
        }
    }
    found
}

/// `disasm.type_name`-equivalent names used for default-argument matching
/// (crashlink `optional_basic_name`/`nullable_basic_name` compare these).
fn crash_type_name(code: &Bytecode, ty: RefType) -> String {
    match &code.types[ty.0] {
        Type::Void => "Void".into(),
        Type::UI8 => "hl.UI8".into(),
        Type::UI16 => "hl.UI16".into(),
        Type::I32 => "I32".into(),
        Type::I64 => "hl.I64".into(),
        Type::F32 => "hl.F32".into(),
        Type::F64 => "hl.F64".into(),
        Type::Bool => "Bool".into(),
        Type::Bytes => "hl.Bytes".into(),
        Type::Dyn => "hl.Dynamic".into(),
        Type::Array => "hl.Array".into(),
        Type::Type => "hl.Type".into(),
        Type::DynObj => "hl.DynamicObj".into(),
        Type::Ref(inner) | Type::Null(inner) | Type::Packed(inner) => {
            crash_type_name(code, *inner)
        }
        Type::Obj(o) | Type::Struct(o) => {
            let n = code.get(o.name);
            if is_static_name(n.as_str()) {
                "hl.Dynamic".into()
            } else {
                destaticify_name(n.as_str())
            }
        }
        Type::Enum { name, .. } | Type::Abstract { name } => {
            let n = code.get(*name);
            if n.is_empty() {
                "hl.Dynamic".into()
            } else {
                destaticify_name(n.as_str())
            }
        }
        Type::Fun(f) | Type::Method(f) => {
            let args = f
                .args
                .iter()
                .map(|a| crash_type_name(code, *a))
                .collect::<Vec<_>>()
                .join(", ");
            format!("({args}) -> {}", crash_type_name(code, f.ret))
        }
        Type::Virtual { .. } => "hl.Dynamic".into(),
    }
}

/// `destaticify` (crashlink `core.py`): strip the `$` of a static class's last
/// segment and the `_Module.` prefix HL puts on private types.
fn destaticify_name(s: &str) -> String {
    let dot = s.rfind('.');
    let (path, class) = match dot {
        Some(i) => (&s[..i], &s[i + 1..]),
        None => ("", s),
    };
    let class = class.strip_prefix('$').unwrap_or(class);
    let path = if path.starts_with('_') && !path.contains('.') {
        ""
    } else {
        path
    };
    if path.is_empty() {
        class.to_string()
    } else {
        format!("{path}.{class}")
    }
}

/// Whether the last qualifier of `s` starts with `$` (a static storage object).
fn is_static_name(s: &str) -> bool {
    s.rsplit('.').next().is_some_and(|c| c.starts_with('$'))
}

/// `disasm.partial_func_name`: the last name segment of a function.
fn partial_func_name(code: &Bytecode, findex: RefFun) -> String {
    let name = code.get(findex).name(code);
    name.rsplit('.').next().unwrap_or("").to_string()
}

/// The basic type an optional parameter whose type is `ty` holds (an `hl.Ref`
/// or a `Null`), else `None` (crashlink `optional_basic_name`).
fn optional_basic_name(code: &Bytecode, ty: RefType) -> Option<String> {
    match &code.types[ty.0] {
        Type::Ref(inner) | Type::Null(inner) => Some(crash_type_name(code, *inner)),
        _ => None,
    }
}

/// The name of `ty`, or of the type a `Null<T>` wraps: what Haxe unifies the
/// value with (crashlink `nullable_basic_name`).
fn nullable_basic_name(code: &Bytecode, ty: RefType) -> String {
    let mut t = ty;
    if let Type::Null(inner) = &code.types[t.0] {
        t = *inner;
    }
    crash_type_name(code, t)
}

/// The `Const` a default-argument prologue's `load` writes (crashlink
/// `default_arg_value`).
fn default_arg_const(load: DefaultLoad) -> Const {
    match load {
        DefaultLoad::Bool(v) => Const::Bool(v),
        DefaultLoad::Int(i) => Const::Int(i),
        DefaultLoad::Float(f) => Const::Float(f),
    }
}

/// Local id of `e` when it is a plain local reference.
fn local_of(ir: &Ir, e: ExprId) -> Option<LocalId> {
    match ir[e] {
        Expr::Local { local } => Some(local),
        _ => None,
    }
}

/// `(cond, then, else)` parts of a conditional statement.
fn cond_parts(ir: &Ir, s: StmtId) -> Option<(ExprId, StmtId, StmtId)> {
    match ir[s] {
        Stmt::Conditional {
            cond,
            then_blk,
            else_blk,
        } => Some((cond, then_blk, else_blk)),
        _ => None,
    }
}

/// Statement list of a block id; an empty slice for non-blocks.
fn stmts_of<'a>(ir: &'a Ir, blk: StmtId) -> &'a [StmtId] {
    match &ir[blk] {
        Stmt::Block(list) => list,
        _ => &[],
    }
}

/// `s` assigns to local `l`; returns the value expression.
fn assign_to_local(ir: &Ir, s: StmtId, l: LocalId) -> Option<ExprId> {
    match &ir[s] {
        Stmt::Assign { target, value } if local_of(ir, *target) == Some(l) => Some(*value),
        _ => None,
    }
}

/// `e` is the `null` constant.
fn is_null_const(ir: &Ir, e: ExprId) -> bool {
    matches!(ir[e], Expr::Const { value: Const::Null })
}

/// `e` reads `<something>.value` (the ValueException payload).
fn is_value_field(ir: &Ir, e: ExprId) -> bool {
    matches!(&ir[e], Expr::Field { name, .. } if &**name == "value")
}

/// `e` with casts peeled (crashlink `_strip_casts`).
fn strip_casts(ir: &Ir, mut e: ExprId) -> ExprId {
    while let Expr::Cast { expr, .. } = ir[e] {
        e = expr;
    }
    e
}

/// `if (v == null) temp = null else { x = v; temp = new Ref(x); }` forwards
/// `v` itself (crashlink `_forwarded`). Returns the source local's expr.
fn forwarded_value(ir: &Ir, s: StmtId, temp: LocalId) -> Option<ExprId> {
    let (cond, _, _) = cond_parts(ir, s)?;
    let Expr::Bool {
        op: op @ (BoolOp::IsNull | BoolOp::IsNotNull),
        left: Some(left),
        ..
    } = &ir[cond]
    else {
        return None;
    };
    let source = local_of(ir, *left)?;
    let source_expr = *left;
    let (_, then_blk, else_blk) = cond_parts(ir, s)?;
    let (null_blk, value_blk) = match op {
        BoolOp::IsNull => (then_blk, else_blk),
        _ => (else_blk, then_blk),
    };
    let null_stmts = stmts_of(ir, null_blk);
    let value_stmts = stmts_of(ir, value_blk);
    if null_stmts.len() != 1 || value_stmts.len() != 2 {
        return None;
    }
    let temp_null = assign_to_local(ir, null_stmts[0], temp)?;
    if !is_null_const(ir, temp_null) {
        return None;
    }
    let (unbox_s, ref_s) = (value_stmts[0], value_stmts[1]);
    // `temp = new Ref(x)` where `x = <cast-stripped source>`.
    let ref_target = match &ir[ref_s] {
        Stmt::Assign { target, value } if local_of(ir, *target) == Some(temp) => {
            match &ir[*value] {
                Expr::RefNew { target: inner } => *inner,
                _ => return None,
            }
        }
        _ => return None,
    };
    let inner_local = local_of(ir, ref_target)?;
    let unbox_value = assign_to_local(ir, unbox_s, inner_local)?;
    if local_of(ir, strip_casts(ir, unbox_value)) != Some(source) {
        return None;
    }
    Some(source_expr)
}

/// Assign statements under `root` (including `root`), deduplicated
/// (crashlink `_writes_under`).
fn writes_under(ir: &Ir, root: StmtId) -> Vec<StmtId> {
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut stack = vec![root];
    while let Some(n) = stack.pop() {
        if !seen.insert(n) {
            continue;
        }
        if let Stmt::Assign { .. } = ir[n] {
            out.push(n);
        }
        stack.extend(ir.child_stmts(n));
    }
    out
}

/// Remove statements in `dropped` from every block under the whole IR
/// (crashlink `_drop`).
/// Remove statements in `dropped` from every block in the IR (crashlink
/// `_drop`). Every statement list lives in a `Stmt::Block` node, so collect
/// all block ids first, then filter each list.
fn drop_statements(ir: &mut Ir, dropped: &std::collections::HashSet<StmtId>) {
    if dropped.is_empty() {
        return;
    }
    let mut blocks = Vec::new();
    for i in 0..ir.stmts.len() {
        if matches!(ir.stmts[i], Stmt::Block(_)) {
            blocks.push(StmtId(i as u32));
        }
    }
    for b in blocks {
        if let Stmt::Block(list) = &mut ir.stmts[b.0 as usize] {
            list.retain(|x| !dropped.contains(x));
        }
    }
}

/// `v = K` / `v = p.get()` prologue-entry pieces (crashlink
/// `IRDefaultArgumentRecovery._prologue_entry`).
struct PrologueEntry {
    /// The parameter local the condition tested.
    param: LocalId,
    /// The two arm value locals (same register).
    values: [LocalId; 2],
    /// The default constant expression (`v = K` on the null arm).
    konst: ExprId,
    /// The trailing `x = v` copies shared by both arms.
    copies: Vec<StmtId>,
}

/// Match one `if (p == null) v = K else v = p.get()` prologue statement
/// (crashlink `_prologue_entry`).
fn prologue_entry(
    ir: &Ir,
    stmt: StmtId,
    regs: &std::collections::HashSet<u32>,
) -> Option<PrologueEntry> {
    let (cond, then_blk, else_blk) = cond_parts(ir, stmt)?;
    let Expr::Bool {
        op: op @ (BoolOp::IsNull | BoolOp::IsNotNull),
        left: Some(left),
        ..
    } = &ir[cond]
    else {
        return None;
    };
    let param = local_of(ir, *left)?;
    if !regs.contains(&ir[param].reg) {
        return None;
    }
    let (null_blk, read_blk) = match op {
        BoolOp::IsNull => (then_blk, else_blk),
        _ => (else_blk, then_blk),
    };
    let null_stmts = stmts_of(ir, null_blk);
    let read_stmts = stmts_of(ir, read_blk);
    if null_stmts.is_empty() || read_stmts.is_empty() {
        return None;
    }
    // First statement of each arm assigns to a local.
    let (given_target, given_value) = assign_parts(ir, null_stmts[0])?;
    let (read_target, read_value) = assign_parts(ir, read_stmts[0])?;
    let given_l = local_of(ir, given_target)?;
    let read_l = local_of(ir, read_target)?;
    // Trailing `x = v` copies must match in both arms.
    let copy_key = |s: StmtId, value: LocalId| -> Option<(LocalId, LocalId)> {
        let (t, v) = assign_parts(ir, s)?;
        let tl = local_of(ir, t)?;
        let vl = local_of(ir, v)?;
        (vl == value).then_some((tl, vl))
    };
    let mut given_copies = Vec::new();
    for &s in &null_stmts[1..] {
        given_copies.push(copy_key(s, given_l)?);
    }
    let mut read_copies = Vec::new();
    for &s in &read_stmts[1..] {
        read_copies.push(copy_key(s, read_l)?);
    }
    if given_copies != read_copies {
        return None;
    }
    // `copies`: each distinct copy once, in order.
    let mut copies = Vec::new();
    let mut seen: std::collections::HashSet<(LocalId, LocalId)> =
        std::collections::HashSet::new();
    for (&s, k) in null_stmts[1..].iter().zip(given_copies.iter()) {
        if seen.insert(*k) {
            copies.push(s);
        }
    }
    // `v = K` on the null arm, `v = p.get()` on the read arm.
    if !matches!(ir[given_value], Expr::Const { .. }) {
        return None;
    }
    if given_l != read_l || ir[given_l].reg != ir[read_l].reg {
        return None;
    }
    let is_refget = matches!(&ir[read_value], Expr::RefGet { reference }
        if local_of(ir, *reference) == Some(param));
    if !is_refget {
        return None;
    }
    Some(PrologueEntry {
        param,
        values: [given_l, read_l],
        konst: given_value,
        copies,
    })
}

/// `(target, value)` expr ids of a `Stmt::Assign`.
fn assign_parts(ir: &Ir, s: StmtId) -> Option<(ExprId, ExprId)> {
    match ir[s] {
        Stmt::Assign { target, value } => Some((target, value)),
        _ => None,
    }
}

/// `if (p == null) p = K` on a parameter (crashlink `_is_in_place_default`):
/// exactly one arm is non-empty, all its statements are assignments, and the
/// last writes the register the condition tested.
fn is_in_place_default(ir: &Ir, s: StmtId) -> bool {
    let Some((cond, then_blk, else_blk)) = cond_parts(ir, s) else {
        return false;
    };
    let Expr::Bool {
        op: op @ (BoolOp::IsNull | BoolOp::IsNotNull),
        left: Some(left),
        ..
    } = &ir[cond]
    else {
        return false;
    };
    let Some(param) = local_of(ir, *left) else {
        return false;
    };
    let _ = op;
    let arms: Vec<&[StmtId]> = [stmts_of(ir, then_blk), stmts_of(ir, else_blk)]
        .into_iter()
        .filter(|a| !a.is_empty())
        .collect();
    if arms.len() != 1 {
        return false;
    }
    let arm = arms[0];
    arm.iter().all(|&s| matches!(ir[s], Stmt::Assign { .. }))
        && assign_to_local(ir, *arm.last().unwrap(), param).is_some()
}

/// Strip the default-argument prologue statements and record
/// `ir.default_args` (crashlink `IRDefaultArgumentRecovery.optimize` +
/// `_strip_prologue`). Runs right after `BlockFlattener`.
pub fn default_argument_recovery(ctx: &mut PassCtx) -> bool {
    let mut regs: std::collections::HashSet<u32> =
        default_arg_loads(ctx.code, ctx.func).keys().copied().collect();
    regs.extend(overriding_default_arg_loads(ctx.code, ctx.func).keys().copied());
    if regs.is_empty() {
        return false;
    }
    let root = ctx.ir.root;
    let mut skipped = 0usize;
    let mut changed = false;
    loop {
        let head = {
            let list = ctx.ir.block(root);
            if list.len() <= skipped {
                break;
            }
            list[skipped]
        };
        if let Some(entry) = prologue_entry(ctx.ir, head, &regs) {
            let param_reg = ctx.ir[entry.param].reg;
            // Later splits of the register share the local's name.
            let old_names: std::collections::HashSet<Box<str>> = [entry.values[0], entry.values[1]]
                .iter()
                .map(|&v| ctx.ir[v].name.clone())
                .collect();
            let vreg = ctx.ir[entry.values[0]].reg;
            let param_name = ctx.ir[entry.param].name.clone();
            for local in ctx.ir.locals.iter_mut() {
                if local.reg == vreg && old_names.contains(&local.name) {
                    local.name = param_name.clone();
                }
            }
            for &v in &entry.values {
                ctx.ir.locals[v.0 as usize].name = param_name.clone();
            }
            ctx.ir.default_args.insert(param_reg, (entry.values[0], entry.konst));
            // Pop the entry, splice the copies in its place.
            let mut list = ctx.ir.block(root).to_vec();
            list.remove(skipped);
            for (k, &copy) in entry.copies.iter().enumerate() {
                list.insert(skipped + k, copy);
            }
            *ctx.ir.block_mut(root) = list;
            changed = true;
        } else if is_in_place_default(ctx.ir, head) {
            skipped += 1;
        } else {
            break;
        }
    }
    changed
}

/// Cheap gate for [`default_argument_recovery`]: the function must open with
/// the `JNotNull`/`Unref` default-load prologue.
pub fn default_argument_recovery_gate(ctx: &PassCtx) -> bool {
    let ops = &ctx.func.ops;
    ops.len() >= 4
        && matches!(ops[0], Opcode::JNotNull { .. })
        && matches!(ops[3], Opcode::Unref { .. })
}

// ---------------------------------------------------------------------------
// Nullable default recovery (crashlink IRNullableDefaultRecovery)
// ---------------------------------------------------------------------------

/// `IRNullableDefaultRecovery`: recover `= null` defaults — optional
/// parameters whose default is `null` arrive as a `Null<T>` local forwarded
/// through `if (v == null) temp = null else temp = new Ref(v.get())` at each
/// call. Near the end of the pipeline, before `PosInfosFolder`.
pub fn nullable_default_recovery(ctx: &mut PassCtx) -> bool {
    // Per-local: reads count and write statements (crashlink `_scan`).
    let mut reads: HashMap<LocalId, u32> = HashMap::new();
    let mut writes: HashMap<LocalId, Vec<StmtId>> = HashMap::new();
    for i in 0..ctx.ir.stmts.len() {
        let s = StmtId(i as u32);
        // Assign targets are writes, not reads (crashlink replaces children
        // with `[expr]`).
        if let Stmt::Assign { target, value } = ctx.ir[s] {
            if let Some(l) = local_of(ctx.ir, target) {
                writes.entry(l).or_default().push(s);
            }
            let mut stack = vec![value];
            while let Some(e) = stack.pop() {
                match ctx.ir[e] {
                    Expr::Local { local } => *reads.entry(local).or_insert(0) += 1,
                    _ => {}
                }
                let mut j = 0;
                while let Some(c) = expr_child(&ctx.ir[e], j) {
                    stack.push(c);
                    j += 1;
                }
            }
            continue;
        }
        if let Stmt::RefSet { reference, value } = ctx.ir[s] {
            // `r.set(v)`: both operands are reads.
            for e in [reference, value] {
                let mut stack = vec![e];
                while let Some(x) = stack.pop() {
                    if let Expr::Local { local } = ctx.ir[x] {
                        *reads.entry(local).or_insert(0) += 1;
                    }
                    let mut j = 0;
                    while let Some(c) = expr_child(&ctx.ir[x], j) {
                        stack.push(c);
                        j += 1;
                    }
                }
            }
            continue;
        }
        let mut stack: Vec<ExprId> = Vec::new();
        let mut j = 0;
        while let Some(e) = stmt_expr(&ctx.ir[s], j) {
            stack.push(e);
            j += 1;
        }
        while let Some(e) = stack.pop() {
            if let Expr::Local { local } = ctx.ir[e] {
                *reads.entry(local).or_insert(0) += 1;
            }
            let mut k = 0;
            while let Some(c) = expr_child(&ctx.ir[e], k) {
                stack.push(c);
                k += 1;
            }
        }
    }
    let mut rewritten: HashMap<LocalId, u32> = HashMap::new();
    let mut forwards: Vec<StmtId> = Vec::new();
    visit_calls(ctx, &writes, &mut rewritten, &mut forwards);
    // Drop locals whose every read was rewritten and whose writes are all
    // `RefNew`/`Const` producers.
    let mut dropped: std::collections::HashSet<StmtId> = std::collections::HashSet::new();
    for (local, count) in &rewritten {
        let defs = match writes.get(local) {
            Some(d) => d,
            None => continue,
        };
        if *count == reads.get(local).copied().unwrap_or(0)
            && defs.iter().all(|&d| {
                matches!(ctx.ir[d], Stmt::Assign { value, .. }
                    if matches!(ctx.ir[value], Expr::RefNew { .. } | Expr::Const { .. }))
            })
        {
            dropped.extend(defs.iter().copied());
        }
    }
    for &forward in &forwards {
        // The unboxed copy only feeds the reference: an anonymous temp holds
        // nothing past it, so the whole forward goes with its writes.
        let arms: Vec<StmtId> = cond_parts(ctx.ir, forward)
            .map(|(_, t, e)| {
                stmts_of(ctx.ir, t)
                    .iter()
                    .chain(stmts_of(ctx.ir, e).iter())
                    .copied()
                    .collect()
            })
            .unwrap_or_default();
        let copy = arms.iter().copied().find(|&s| {
            matches!(ctx.ir[s], Stmt::Assign { value, .. }
                if !matches!(ctx.ir[value], Expr::RefNew { .. } | Expr::Const { .. }))
        });
        if let Some(copy) = copy {
            if let Stmt::Assign { target, .. } = ctx.ir[copy] {
                if let Some(l) = local_of(ctx.ir, target) {
                    if is_var_name(ctx.ir, l)
                        && arms
                            .iter()
                            .all(|&s| s == copy || dropped.contains(&s))
                    {
                        dropped.insert(forward);
                    }
                }
            }
        }
    }
    if dropped.is_empty() {
        return false;
    }
    drop_statements(ctx.ir, &dropped);
    true
}

/// Cheap gate for [`nullable_default_recovery`]: needs a call somewhere.
pub fn nullable_default_recovery_gate(ctx: &PassCtx) -> bool {
    ctx.ir
        .exprs
        .iter()
        .any(|e| matches!(e, Expr::Call { .. }))
}

/// Visit every call in the IR, resolving its callee and rewriting optional
/// arguments (crashlink `_visit_calls` + `_pass_call`).
fn visit_calls(
    ctx: &mut PassCtx,
    writes: &HashMap<LocalId, Vec<StmtId>>,
    rewritten: &mut HashMap<LocalId, u32>,
    forwards: &mut Vec<StmtId>,
) {
    // Collect (call expr, enclosing block stmt list, index of the stmt) first.
    let mut work: Vec<(ExprId, Vec<StmtId>, usize)> = Vec::new();
    for i in 0..ctx.ir.stmts.len() {
        let s = StmtId(i as u32);
        if !matches!(ctx.ir[s], Stmt::Block(_)) {
            continue;
        }
        let list = ctx.ir.block(s).to_vec();
        for (j, &st) in list.iter().enumerate() {
            let mut calls = Vec::new();
            let mut stack = Vec::new();
            let mut k = 0;
            while let Some(e) = stmt_expr(&ctx.ir[st], k) {
                stack.push(e);
                k += 1;
            }
            while let Some(e) = stack.pop() {
                if let Expr::Call { .. } = ctx.ir[e] {
                    calls.push(e);
                }
                let mut m = 0;
                while let Some(c) = expr_child(&ctx.ir[e], m) {
                    stack.push(c);
                    m += 1;
                }
            }
            for c in calls {
                work.push((c, list.clone(), j));
            }
        }
    }
    for (call, stmts, j) in work {
        pass_call(ctx, call, &stmts, j, writes, rewritten, forwards);
    }
}

/// What `temp` passes at `stmts[j]` (crashlink `_passed_value`).
fn passed_value(
    ctx: &PassCtx,
    temp: LocalId,
    stmts: &[StmtId],
    j: usize,
    writes: &HashMap<LocalId, Vec<StmtId>>,
    forwards: &mut Vec<StmtId>,
) -> Option<ExprId> {
    let defs = writes.get(&temp)?;
    if defs.len() == 1 {
        if let Stmt::Assign { value, .. } = ctx.ir[defs[0]] {
            return Some(value);
        }
        return None;
    }
    for &prior in stmts[..j].iter().rev() {
        if let Some(v) = assign_to_local(ctx.ir, prior, temp) {
            return Some(v);
        }
        if matches!(ctx.ir[prior], Stmt::Conditional { .. }) {
            if let Some(fwd) = forwarded_value(ctx.ir, prior, temp) {
                forwards.push(prior);
                return Some(fwd);
            }
        }
        let under = writes_under(ctx.ir, prior);
        if defs.iter().any(|d| under.contains(d)) {
            return None;
        }
    }
    None
}

/// `(callee function findex, first argument register)` of a call
/// (crashlink `_callee`).
fn call_callee(ctx: &mut PassCtx, call: ExprId, writes: &HashMap<LocalId, Vec<StmtId>>) -> (Option<RefFun>, u32) {
    let Expr::Call {
        kind,
        target,
        dynamic_callee,
        ..
    } = &ctx.ir[call]
    else {
        return (None, 0);
    };
    if *dynamic_callee {
        return (None, 0);
    }
    let Some(t) = target else {
        // `this.m(...)`: method on the current object, args start at reg 1.
        return (None, 1);
    };
    match kind {
        CallKind::Closure => {
            // A local that holds one static function throughout.
            if let Some(l) = local_of(ctx.ir, *t) {
                let defs = writes.get(&l).map(|v| v.as_slice()).unwrap_or(&[]);
                if defs.len() == 1 {
                    if let Stmt::Assign { value, .. } = ctx.ir[defs[0]] {
                        if let Expr::Const {
                            value: Const::Fun(f),
                        } = ctx.ir[value]
                        {
                            return (Some(f), 0);
                        }
                    }
                }
            }
            (None, 0)
        }
        CallKind::Func => match &ctx.ir[*t] {
            Expr::Const {
                value: Const::Fun(f),
            } => (Some(*f), 0),
            Expr::Const {
                value: Const::GlobalObj(g),
            } => {
                // A static class's method accessed through its class object:
                // `Foo.m(x)` lowers to a call on the `$Foo` global whose type
                // is the method. Resolve through the global's type.
                let _ = g;
                (None, 0)
            }
            _ => (None, 0),
        },
        CallKind::Method | CallKind::This => {
            // `Expr::Field` target: walk the receiver type's proto chain.
            let Expr::Field { target: recv, name, .. } = &ctx.ir[*t] else {
                return (None, 1);
            };
            let recv_ty = ctx.ty(*recv);
            let fname = name.to_string();
            let mut cur = Some(recv_ty);
            let mut hops = 0;
            while let Some(c) = cur {
                hops += 1;
                if hops > 64 {
                    break;
                }
                match &ctx.code.types[c.0] {
                    Type::Obj(obj) | Type::Struct(obj) => {
                        for proto in &obj.protos {
                            if ctx.code[proto.name].as_str() == fname {
                                if let Some(f) = proto.findex.as_fn(ctx.code) {
                                    return (Some(f.findex), 1);
                                }
                                return (None, 1);
                            }
                        }
                        cur = obj.super_;
                    }
                    Type::Virtual { fields } => {
                        // An interface value: find an implementor declaring
                        // the method (crashlink `interface_of_virtual`).
                        let fname2 = fname.clone();
                        'outer: for cand in 0..ctx.code.types.len() {
                            let Some(cobj) = ctx.code.types[cand].get_type_obj() else {
                                continue;
                            };
                            let mut cur2 = Some(RefType(cand));
                            let mut h2 = 0;
                            while let Some(cc) = cur2 {
                                h2 += 1;
                                if h2 > 64 {
                                    break;
                                }
                                let Some(o2) = ctx.code.types[cc.0].get_type_obj() else {
                                    break;
                                };
                                if o2.protos.iter().any(|p| {
                                    ctx.code[p.name].as_str() == fname2.as_str()
                                }) {
                                    // Check the candidate actually implements
                                    // the interface (declares the field).
                                    let implements = fields.iter().any(|f| {
                                        let fname3: &str = &*ctx.code[f.name];
                                        o2.fields.iter().any(|of| {
                                            ctx.code[of.name].as_str() == fname3
                                        })
                                    });
                                    if implements {
                                        if let Some(p) = o2
                                            .protos
                                            .iter()
                                            .find(|p| ctx.code[p.name].as_str() == fname2.as_str())
                                        {
                                            if let Some(f) = p.findex.as_fn(ctx.code) {
                                                return (Some(f.findex), 1);
                                            }
                                        }
                                        break 'outer;
                                    }
                                }
                                cur2 = o2.super_;
                            }
                        }
                        return (None, 1);
                    }
                    _ => break,
                }
            }
            (None, 1)
        }
        CallKind::Native => (None, 0),
    }
}

/// `isOfType`/`check` std-call recognition is not needed here; this is the
/// per-call rewrite (crashlink `_pass_call`).
fn pass_call(
    ctx: &mut PassCtx,
    call: ExprId,
    stmts: &[StmtId],
    j: usize,
    writes: &HashMap<LocalId, Vec<StmtId>>,
    rewritten: &mut HashMap<LocalId, u32>,
    forwards: &mut Vec<StmtId>,
) {
    let (callee, first) = call_callee(ctx, call, writes);
    // `default_arg_regs(callee)` + `overriding_default_arg_regs(callee)`.
    let mut defaults: HashMap<u32, DefaultLoad> = HashMap::new();
    let mut callee_fun: Option<RefFun> = None;
    if let Some(f) = callee {
        if let Some(fun) = f.as_fn(ctx.code) {
            defaults = default_arg_loads(ctx.code, fun);
            for (reg, (_, load)) in overriding_default_arg_loads(ctx.code, fun) {
                defaults.entry(reg).or_insert(load);
            }
            callee_fun = Some(f);
        }
    }
    let abstract_ = callee_fun
        .and_then(|f| f.as_fn(ctx.code))
        .is_some_and(|f| {
            f.ops.len() == 2
                && matches!(f.ops[0], Opcode::Null { .. })
                && matches!(f.ops[1], Opcode::Throw { .. })
        });
    // Snapshot the args; mutate after.
    let Expr::Call { args, .. } = &ctx.ir[call] else {
        return;
    };
    let args = args.clone();
    let mut omitted: Vec<usize> = Vec::new();
    let mut nulls: HashMap<usize, ExprId> = HashMap::new();
    for (i, &arg) in args.iter().enumerate() {
        let load = defaults.get(&(i as u32 + first)).copied();
        if load.is_none() && !abstract_ {
            continue;
        }
        // `_passed_value` when the arg is a local temp.
        let mut value = arg;
        let mut arg_local: Option<LocalId> = None;
        if let Some(l) = local_of(ctx.ir, arg) {
            arg_local = Some(l);
            if let Some(v) = passed_value(ctx, l, stmts, j, writes, forwards) {
                value = v;
            }
        }
        if load.is_none() {
            // An abstract method nothing overrides has no default to name.
            if let Expr::RefNew { target } = ctx.ir[value] {
                if let Some(inner) = local_of(ctx.ir, target) {
                    let le = ctx.ir.push_expr(Expr::Local { local: inner });
                    set_call_arg(ctx.ir, call, i, le);
                    if let Some(al) = arg_local {
                        *rewritten.entry(al).or_insert(0) += 1;
                    }
                }
            } else if is_null_const(ctx.ir, value) {
                // No implementation reads it: spell a basic zero instead.
                let Some(f) = callee_fun else { continue };
                let Some(fun) = f.as_fn(ctx.code) else {
                    continue;
                };
                let param_idx = i + first as usize;
                let Some(param_ty) = fun.ty(ctx.code).args.get(param_idx).copied() else {
                    continue;
                };
                let basic = optional_basic_name(ctx.code, param_ty);
                let new_const = match basic.as_deref() {
                    Some("Bool") => Const::Bool(false),
                    Some("I32") => Const::Int(0),
                    _ => continue,
                };
                let e = ctx.ir.push_expr(Expr::Const { value: new_const });
                set_call_arg(ctx.ir, call, i, e);
                if let Some(al) = arg_local {
                    *rewritten.entry(al).or_insert(0) += 1;
                }
            }
            continue;
        }
        let load = load.unwrap();
        if let Expr::RefNew { target } = ctx.ir[value] {
            if let Some(inner) = local_of(ctx.ir, target) {
                // The callee reads through the reference on entry.
                let le = ctx.ir.push_expr(Expr::Local { local: inner });
                set_call_arg(ctx.ir, call, i, le);
            } else {
                continue;
            }
        } else if is_null_const(ctx.ir, value) {
            let e = ctx.ir.push_expr(Expr::Const {
                value: default_arg_const(load),
            });
            set_call_arg(ctx.ir, call, i, e);
            omitted.push(i);
            nulls.insert(i, value);
        } else if local_of(ctx.ir, value).is_some() {
            set_call_arg(ctx.ir, call, i, value);
        } else {
            continue;
        }
        if let Some(al) = arg_local {
            *rewritten.entry(al).or_insert(0) += 1;
        }
    }
    // Pop trailing omitted args.
    while let Some(&last) = omitted.last() {
        if last + 1 != ctx_call_arg_count(ctx.ir, call) {
            break;
        }
        omitted.pop();
        pop_call_arg(ctx.ir, call);
        if let Expr::Call { omitted_trailing, .. } = &mut ctx.ir.exprs[call.0 as usize] {
            *omitted_trailing += 1;
        }
    }
    // Restore skipped non-trailing nulls.
    if !nulls.is_empty() {
        if let Some(f) = callee_fun {
            if let Some(fun) = f.as_fn(ctx.code) {
                let fun_args = fun.ty(ctx.code).args.clone();
                let nargs = ctx_call_arg_count(ctx.ir, call);
                for (&i, &null_expr) in &nulls {
                    if i >= nargs || i + first as usize >= fun_args.len() {
                        continue;
                    }
                    let Some(wanted) = optional_basic_name(ctx.code, fun_args[i + first as usize])
                    else {
                        continue;
                    };
                    // A later bare null says nothing about which parameter it is for.
                    let mut later_null = false;
                    for k in (i + 1)..nargs {
                        let a = ctx_call_arg(ctx.ir, call, k);
                        let v = match local_of(ctx.ir, a) {
                            Some(l) => passed_value(ctx, l, stmts, j, writes, forwards)
                                .unwrap_or(a),
                            None => a,
                        };
                        if is_null_const(ctx.ir, v) {
                            later_null = true;
                            break;
                        }
                    }
                    if later_null {
                        continue;
                    }
                    let mut all_diff = true;
                    for k in (i + 1)..nargs {
                        let a = ctx_call_arg(ctx.ir, call, k);
                        let v = match local_of(ctx.ir, a) {
                            Some(l) => passed_value(ctx, l, stmts, j, writes, forwards)
                                .unwrap_or(a),
                            None => a,
                        };
                        let arg_nullable = nullable_basic_name(ctx.code, ctx.ty(v));
                        if arg_nullable == wanted {
                            all_diff = false;
                            break;
                        }
                        let pk = k + first as usize;
                        if pk < fun_args.len() {
                            if let Some(b) = optional_basic_name(ctx.code, fun_args[pk]) {
                                if b == wanted {
                                    all_diff = false;
                                    break;
                                }
                            }
                        }
                    }
                    if all_diff {
                        set_call_arg(ctx.ir, call, i, null_expr);
                    }
                }
            }
        }
    }
}

fn ctx_call_arg_count(ir: &Ir, call: ExprId) -> usize {
    match &ir[call] {
        Expr::Call { args, .. } => args.len(),
        _ => 0,
    }
}

fn ctx_call_arg(ir: &Ir, call: ExprId, i: usize) -> ExprId {
    match &ir[call] {
        Expr::Call { args, .. } => args[i],
        _ => unreachable!(),
    }
}

fn set_call_arg(ir: &mut Ir, call: ExprId, i: usize, value: ExprId) {
    if let Expr::Call { args, .. } = &mut ir.exprs[call.0 as usize] {
        args[i] = value;
    }
}

fn pop_call_arg(ir: &mut Ir, call: ExprId) {
    if let Expr::Call { args, .. } = &mut ir.exprs[call.0 as usize] {
        args.pop();
    }
}

// ---------------------------------------------------------------------------
// Typed catch recovery (crashlink IRTypedCatchOptimizer)
// ---------------------------------------------------------------------------

/// `basic_type_of_global` (crashlink `decomp/ir.py`): the primitive type
/// whose runtime type object lives in global `gindex`. HL boot code builds
/// these as `o = new hl.CoreType; o.__type__ = <type op>; SetGlobal g, o`,
/// so the global's `hl.BaseType` type hides the primitive; the initializer
/// is the only place that says which one it stands for.
fn basic_type_globals(code: &Bytecode) -> HashMap<usize, RefType> {
    let mut found: HashMap<usize, RefType> = HashMap::new();
    for fun in code.functions() {
        let Some(f) = fun.as_fn() else {
            continue;
        };
        let ops = &f.ops;
        if !ops.iter().any(|o| matches!(o, Opcode::SetGlobal { .. }))
            || !ops.iter().any(|o| matches!(o, Opcode::Type { .. }))
        {
            continue;
        }
        let mut type_regs: HashMap<u32, RefType> = HashMap::new();
        let mut holders: HashMap<u32, RefType> = HashMap::new();
        for op in ops {
            match op {
                Opcode::Type { dst, ty } => {
                    type_regs.insert(dst.0, *ty);
                }
                Opcode::SetField { obj, src, .. } => {
                    if let Some(t) = type_regs.get(&src.0) {
                        holders.insert(obj.0, *t);
                    }
                }
                Opcode::SetGlobal { global, src } => {
                    if let Some(t) = holders.get(&src.0) {
                        found.entry(global.0).or_insert(*t);
                    }
                }
                _ => {}
            }
        }
    }
    found
}

/// Working state for [`typed_catch_optimizer`] (crashlink `IRTtypedCatchOptimizer`
/// instance fields `_dispatch_aliases`/`_catch_all`).
struct TypedCatch<'a, 'b> {
    code: &'a Bytecode,
    ir: &'b mut Ir,
    basic_globals: HashMap<usize, RefType>,
    dispatch_aliases: std::collections::HashSet<LocalId>,
    catch_all: Option<Vec<StmtId>>,
}

impl<'a, 'b> TypedCatch<'a, 'b> {
    /// `destaticify(disasm.type_name(typ))` (crashlink `_type_name`).
    fn type_name(&self, ty: RefType) -> String {
        destaticify_name(crash_type_name(self.code, ty).as_str())
    }

    /// `Type` behind a class-object type (`$Foo` -> `Foo`); enum class
    /// objects have no dynamic Obj counterpart, so match the Enum by name
    /// (crashlink `_instance_type`).
    fn instance_type(&self, ty: RefType) -> RefType {
        let Some(obj) = self.code.types[ty.0].get_type_obj() else {
            return ty;
        };
        let is_static = is_static_name(self.code.get(obj.name).as_str());
        if !is_static {
            return ty;
        }
        if let Some(dyn_ty) = dynamic_of(self.code, ty) {
            return dyn_ty;
        }
        let want = self.type_name(ty);
        for (i, t) in self.code.types.iter().enumerate() {
            if matches!(t, Type::Enum { .. } | Type::Abstract { .. })
                && self.type_name(RefType(i)) == want
            {
                return RefType(i);
            }
        }
        ty
    }

    /// The `hl.BaseType` check for a `Const::Type` (crashlink
    /// `_is_basic_type_const`).
    fn is_basic_type_const(&self, e: ExprId) -> bool {
        let Expr::Const {
            value: Const::Type(ty, _),
        } = self.ir[e]
        else {
            return false;
        };
        matches!(&self.code.types[ty.0], Type::Obj(o) | Type::Struct(o)
            if destaticify_name(self.code.get(o.name).as_str()) == "hl.BaseType")
    }

    /// The type a class-object constant stands for (crashlink
    /// `_const_class_type`).
    fn const_class_type(&self, e: ExprId) -> Option<RefType> {
        let Expr::Const {
            value: Const::Type(ty, orig),
        } = self.ir[e]
        else {
            return None;
        };
        if self.is_basic_type_const(e) {
            let g = orig?;
            return self.basic_globals.get(&g.0).copied();
        }
        Some(ty)
    }

    /// `t = <std fn named want>(...)` as a statement (crashlink `_std_call`).
    fn std_call_stmt(&self, s: StmtId, want: &str) -> Option<ExprId> {
        let Stmt::Assign { target, value } = self.ir[s] else {
            return None;
        };
        if local_of(self.ir, target).is_none() {
            return None;
        }
        self.as_std_call(value, want)
    }

    /// `call` itself if it is a call of a std function named `want`
    /// (crashlink `_as_std_call`).
    fn as_std_call(&self, call: ExprId, want: &str) -> Option<ExprId> {
        let Expr::Call {
            kind: CallKind::Func,
            target: Some(t),
            ..
        } = &self.ir[call]
        else {
            return None;
        };
        let Expr::Const {
            value: Const::Fun(f),
        } = self.ir[*t]
        else {
            return None;
        };
        let fname = partial_func_name(self.code, f);
        if !(fname == want || fname.ends_with(&format!(".{want}"))) {
            return None;
        }
        // `resolve_file`: the function's first debug info file.
        let fun = f.as_fn(self.code)?;
        let (file_idx, _) = fun.debug_info.as_ref()?.first().copied()?;
        let path = self.code.debug_file(file_idx)?.replace('\\', "/");
        if !path.contains("/std/") {
            return None;
        }
        Some(call)
    }

    /// `cond` is `local == true` (crashlink `_is_true_cond`).
    fn is_true_cond(&self, cond: ExprId, local: LocalId) -> bool {
        matches!(&self.ir[cond], Expr::Bool {
            op: BoolOp::IsTrue,
            left: Some(l),
            ..
        } if local_of(self.ir, *l) == Some(local))
    }

    /// Consume a `t = <class object>` alias load (crashlink
    /// `_consume_type_alias`).
    fn consume_type_alias(&mut self, stmts: &[StmtId], i: usize) -> (Option<StmtId>, usize) {
        let s = stmts[i];
        if let Stmt::Assign { target, value } = self.ir[s] {
            if let Some(tl) = local_of(self.ir, target) {
                let is_class_obj = match &self.ir[value] {
                    Expr::Const {
                        value: Const::GlobalObj(g),
                    } => {
                        // The global's type is the class object type.
                        let gt = self.code[*g];
                        self.is_obj_type_name(gt)
                    }
                    Expr::Const {
                        value: Const::Type(ty, _),
                    } => self.is_obj_type_name(*ty),
                    _ => false,
                };
                if is_class_obj {
                    self.dispatch_aliases.insert(tl);
                    return (Some(s), i + 1);
                }
            }
        }
        (None, i)
    }

    /// Whether `ty` is an Obj/Struct whose raw name contains `$` or is
    /// `hl.BaseType` (crashlink `_consume_type_alias` predicate: the type
    /// constant's definition is an Obj named `*$*` or `hl.BaseType`).
    fn is_obj_type_name(&self, ty: RefType) -> bool {
        match &self.code.types[ty.0] {
            Type::Obj(o) | Type::Struct(o) => {
                let raw = self.code.get(o.name);
                raw.contains('$') || destructify(raw.as_str()) == "hl.BaseType"
            }
            _ => false,
        }
    }

    /// Match `t = X.check(e); if (t) ...` (crashlink `_match_check_pair`).
    /// Returns `(type, type_name, body, cond_stmt)`.
    fn match_check_pair(
        &self,
        assign: StmtId,
        cond: StmtId,
        e: LocalId,
        type_alias: Option<StmtId>,
    ) -> Option<(RefType, String, StmtId, StmtId)> {
        let call = self.std_call_stmt(assign, "check")?;
        let Expr::Call { args, .. } = &self.ir[call] else {
            return None;
        };
        if args.len() != 2 {
            return None;
        }
        let Stmt::Assign { target, .. } = self.ir[assign] else {
            return None;
        };
        let test_local = local_of(self.ir, target)?;
        let mut type_const = args[0];
        if let Some(alias) = type_alias {
            // `type_const is type_alias.target` -> the alias's target local.
            let Stmt::Assign {
                target: atarget, ..
            } = self.ir[alias]
            else {
                return None;
            };
            if local_of(self.ir, type_const) != local_of(self.ir, atarget) {
                return None;
            }
            // `type_const = type_alias.expr`
            if let Stmt::Assign { value, .. } = self.ir[alias] {
                type_const = value;
            }
        }
        if local_of(self.ir, args[1]) != Some(e) {
            return None;
        }
        let (ccond, then_blk, _) = cond_parts(self.ir, cond)?;
        if !self.is_true_cond(ccond, test_local) {
            return None;
        }
        let typ = self.const_class_type(type_const)?;
        Some((typ, self.type_name(typ), then_blk, cond))
    }

    /// The ValueException unwrap arm body parser (crashlink `_parse_unwrap`).
    /// Returns consumed statement count.
    fn parse_unwrap(
        &mut self,
        body: StmtId,
        e: LocalId,
        sub_arms: &mut Vec<(RefType, StmtId)>,
    ) -> Option<usize> {
        let stmts = stmts_of(self.ir, body).to_vec();
        if stmts.len() < 3 {
            return None;
        }
        // `ve = cast(e, haxe.ValueException)`
        let ve = {
            let Stmt::Assign { target, value } = self.ir[stmts[0]] else {
                return None;
            };
            let ve = local_of(self.ir, target)?;
            let Expr::Cast { expr, .. } = self.ir[value] else {
                return None;
            };
            if local_of(self.ir, expr) != Some(e) {
                return None;
            }
            // `cast.expr.get_type()` == haxe.ValueException: the cast's
            // target type names it.
            let Expr::Cast { target_ty, .. } = self.ir[value] else {
                return None;
            };
            if self.type_name(target_ty) != "haxe.ValueException" {
                return None;
            }
            ve
        };
        // Skip catch-register plumbing before the isOfType chain.
        let mut start = 1usize;
        let mut payload_local: Option<LocalId> = None;
        while start < stmts.len() {
            let s = stmts[start];
            let is_plumbing = match &self.ir[s] {
                Stmt::Assign { target, value } => {
                    local_of(self.ir, *target) == Some(e)
                        && (self.is_value_field_expr(*value, ve)
                            || is_null_const(self.ir, *value))
                }
                _ => false,
            };
            if !is_plumbing {
                break;
            }
            if let Stmt::Assign { value, .. } = self.ir[s] {
                payload_local = if self.is_value_field_expr(value, ve) {
                    Some(e)
                } else {
                    None
                };
            }
            start += 1;
        }
        self.parse_isotype_chain(&stmts, start, ve, sub_arms, payload_local)
    }

    /// `x.value` where `x` is local `ve` (crashlink `_is_value_field` scoped
    /// to the unwrap's exception local).
    fn is_value_field_expr(&self, e: ExprId, ve: LocalId) -> bool {
        matches!(&self.ir[e], Expr::Field { target, name, .. }
            if local_of(self.ir, *target) == Some(ve) && &**name == "value")
    }

    /// The isOfType sub-chain walker (crashlink `_parse_isotype_chain`).
    fn parse_isotype_chain(
        &mut self,
        stmts: &[StmtId],
        mut i: usize,
        ve: LocalId,
        sub_arms: &mut Vec<(RefType, StmtId)>,
        payload_local: Option<LocalId>,
    ) -> Option<usize> {
        loop {
            if i >= stmts.len() {
                return None;
            }
            let stmt = stmts[i];
            if let Stmt::Throw { value } = self.ir[stmt] {
                if local_of(self.ir, value) == Some(ve) {
                    return Some(i + 1);
                }
            }
            // Payload reload before each sub-test.
            if let Some(pl) = payload_local {
                if let Stmt::Assign { target, value } = self.ir[stmt] {
                    if local_of(self.ir, target) == Some(pl)
                        && self.is_value_field_expr(value, ve)
                    {
                        i += 1;
                        continue;
                    }
                }
            }
            let (type_alias, ni) = self.consume_type_alias(stmts, i);
            i = ni;
            if i + 1 >= stmts.len() {
                return None;
            }
            let assign = stmts[i];
            let Some(call) = self.std_call_stmt(assign, "isOfType") else {
                return None;
            };
            let Expr::Call { args, .. } = &self.ir[call] else {
                return None;
            };
            if args.len() != 2 {
                return None;
            }
            let Stmt::Assign { target, .. } = self.ir[assign] else {
                return None;
            };
            let test_local = local_of(self.ir, target)?;
            let mut type_const = args[1];
            if let Some(alias) = type_alias {
                let Stmt::Assign {
                    target: atarget, value: avalue, ..
                } = self.ir[alias]
                else {
                    return None;
                };
                if local_of(self.ir, args[1]) != local_of(self.ir, atarget) {
                    return None;
                }
                type_const = avalue;
            }
            // `field` arg: `ve.value` or the payload local.
            let field_ok = self.is_value_field_expr(args[0], ve)
                || (payload_local.is_some() && local_of(self.ir, args[0]) == payload_local);
            if !field_ok {
                return None;
            }
            let typ = self.const_class_type(type_const)?;
            let cond = stmts[i + 1];
            let Some((ccond, then_blk, else_blk)) = cond_parts(self.ir, cond) else {
                return None;
            };
            if self.is_true_cond(ccond, test_local) {
                sub_arms.push((typ, then_blk));
                let else_stmts = stmts_of(self.ir, else_blk).to_vec();
                if else_stmts.len() == 1 {
                    if let Stmt::Throw { value } = self.ir[else_stmts[0]] {
                        if local_of(self.ir, value) == Some(ve) {
                            return Some(i + 2);
                        }
                    }
                }
                if else_stmts.is_empty() {
                    i += 2;
                    continue;
                }
                let sub: &mut Vec<(RefType, StmtId)> = sub_arms;
                if self.parse_isotype_chain(&else_stmts, 0, ve, sub, payload_local)
                    != Some(else_stmts.len())
                {
                    return None;
                }
                return Some(i + 2);
            }
            // Guard variant: `if (!t) throw ve;` possibly `&&`-merged.
            if let Some(extra_types) =
                self.guard_extra_types(ccond, test_local, ve, payload_local)
            {
                let then_stmts = stmts_of(self.ir, then_blk).to_vec();
                if !(then_stmts.len() == 1
                    && matches!(self.ir[then_stmts[0]], Stmt::Throw { value }
                        if local_of(self.ir, value) == Some(ve)))
                {
                    return None;
                }
                // Final arm as a guard: arm body is the tail after the cond.
                let tail = self.ir.push_stmt(Stmt::Block(stmts[i + 2..].to_vec()));
                for extra in std::iter::once(typ).chain(extra_types) {
                    sub_arms.push((extra, tail));
                }
                return Some(stmts.len());
            }
            return None;
        }
    }

    /// For `!test` or `!test && !isOfType(ve.value, X) && ...`, the types X
    /// of the extra tests (crashlink `_guard_extra_types`).
    fn guard_extra_types(
        &mut self,
        cond: ExprId,
        test: LocalId,
        ve: LocalId,
        payload_local: Option<LocalId>,
    ) -> Option<Vec<RefType>> {
        fn negated(ir: &Ir, term: ExprId) -> Option<ExprId> {
            match &ir[term] {
                Expr::Bool {
                    op: BoolOp::IsFalse,
                    left: Some(l),
                    ..
                } => Some(*l),
                _ => None,
            }
        }
        // Flatten `&&` terms left to right.
        let mut terms: Vec<ExprId> = Vec::new();
        let mut todo: Vec<ExprId> = vec![cond];
        while let Some(term) = todo.pop() {
            if let Expr::Bool {
                op: BoolOp::And,
                left: Some(l),
                right: Some(r),
            } = &self.ir[term]
            {
                todo.push(*r);
                todo.push(*l);
            } else {
                terms.push(term);
            }
        }
        // `todo.pop()` is LIFO; Python pops(0) -> FIFO. Re-reverse to match.
        terms.reverse();
        let first_inner = terms.first().and_then(|&t| negated(self.ir, t));
        if local_of(self.ir, first_inner.unwrap_or(ExprId(u32::MAX))) != Some(test) {
            return None;
        }
        let mut types = Vec::new();
        for &term in &terms[1..] {
            let inner = negated(self.ir, term)?;
            let call = self.as_std_call(inner, "isOfType")?;
            let Expr::Call { args, .. } = &self.ir[call] else {
                return None;
            };
            if args.len() != 2 {
                return None;
            }
            let field_ok = self.is_value_field_expr(args[0], ve)
                || (payload_local.is_some() && local_of(self.ir, args[0]) == payload_local);
            if !field_ok {
                return None;
            }
            let typ = self.const_class_type(args[1])?;
            types.push(typ);
        }
        Some(types)
    }

    /// The dispatch-chain walkers (crashlink `_parse_check_chain`). Returns
    /// the index just past the terminal `throw e`.
    fn parse_check_chain(
        &mut self,
        stmts: &[StmtId],
        mut i: usize,
        e: LocalId,
        arms: &mut Vec<(RefType, StmtId)>,
        unwrap_arms: &mut Vec<(RefType, StmtId)>,
        depth: usize,
    ) -> Option<usize> {
        if depth > 256 {
            return None;
        }
        let mut flat_prev_terminates = true;
        let mut last_was_unwrap = false;
        loop {
            if i >= stmts.len() {
                // The dispatch ends without rethrowing: an empty
                // `catch (e:Dynamic)`.
                if !arms.is_empty() && self.catch_all.is_none() && flat_prev_terminates {
                    self.catch_all = Some(Vec::new());
                    return Some(stmts.len());
                }
                return None;
            }
            let stmt = stmts[i];
            if let Stmt::Throw { value } = self.ir[stmt] {
                if local_of(self.ir, value) == Some(e) {
                    return Some(i + 1);
                }
            }
            let start = i;
            let (type_alias, ni) = self.consume_type_alias(stmts, i);
            i = ni;
            let mut matched = None;
            if i + 1 < stmts.len() {
                matched = self.match_check_pair(stmts[i], stmts[i + 1], e, type_alias);
            }
            let Some((typ, tname, body, cond)) = matched else {
                // Neither a dispatch pair nor the terminal rethrow: the rest
                // of the chain is the `catch (e:Dynamic)` clause.
                if arms.is_empty()
                    || !flat_prev_terminates
                    || self.catch_all.is_some()
                    || self.std_call_stmt(stmts[i], "check").is_some()
                {
                    return None;
                }
                self.catch_all = Some(stmts[start..].to_vec());
                if let Some(alias) = type_alias {
                    if let Stmt::Assign { target, .. } = self.ir[alias] {
                        if let Some(tl) = local_of(self.ir, target) {
                            self.dispatch_aliases.remove(&tl);
                        }
                    }
                }
                return Some(stmts.len());
            };
            last_was_unwrap = tname == "haxe.ValueException";
            if tname == "haxe.ValueException" {
                if !unwrap_arms.is_empty() {
                    return None;
                }
                let body_stmts = stmts_of(self.ir, body).to_vec();
                let consumed = self.parse_unwrap(body, e, unwrap_arms)?;
                if consumed != body_stmts.len() {
                    return None;
                }
            } else {
                arms.push((typ, body));
            }
            let (_, _, else_blk) = cond_parts(self.ir, cond)?;
            let else_stmts = stmts_of(self.ir, else_blk).to_vec();
            if else_stmts.len() == 1 {
                if let Stmt::Throw { value } = self.ir[else_stmts[0]] {
                    if local_of(self.ir, value) == Some(e) {
                        return Some(i + 2);
                    }
                }
            }
            if else_stmts.is_empty() {
                // An unwrap arm ends in `throw ve` for every value no
                // sub-arm takes.
                flat_prev_terminates =
                    last_was_unwrap || self.terminates(&stmts_of(self.ir, body).to_vec());
                i += 2;
                continue;
            }
            if self.parse_check_chain(&else_stmts, 0, e, arms, unwrap_arms, depth + 1)
                != Some(else_stmts.len())
            {
                return None;
            }
            return Some(i + 2);
        }
    }

    /// `stmts` never falls through (crashlink `_terminates`).
    fn terminates(&self, stmts: &[StmtId]) -> bool {
        let Some(&last) = stmts.last() else {
            return false;
        };
        match &self.ir[last] {
            Stmt::Return { .. } | Stmt::Throw { .. } | Stmt::Break | Stmt::Continue { .. } => true,
            Stmt::Conditional {
                then_blk, else_blk, ..
            } => {
                self.terminates(stmts_of(self.ir, *then_blk))
                    && self.terminates(stmts_of(self.ir, *else_blk))
            }
            _ => false,
        }
    }

    /// `e` is `<x>.value` for any `x` (crashlink `_is_value_field`).
    fn is_value_field_any(&self, e: ExprId) -> bool {
        matches!(&self.ir[e], Expr::Field { name, .. } if &**name == "value")
    }

    /// True for exception types or subclasses (crashlink `_is_exception_type`).
    fn is_exception_type(&self, ty: RefType) -> bool {
        let mut defn = ty;
        for _ in 0..32 {
            let Some(obj) = self.code.types[defn.0].get_type_obj() else {
                return false;
            };
            // Type constants often carry the static counterpart ($Foo);
            // walk the instance class chain.
            if let Some(dyn_ty) = dynamic_of(self.code, defn) {
                defn = dyn_ty;
                continue;
            }
            let name = destaticify_name(self.code.get(obj.name).as_str());
            if name == "haxe.Exception" || name == "haxe.ValueException" {
                return true;
            }
            let Some(sup) = obj.super_ else {
                return false;
            };
            if sup.0 == 0 || sup.0 >= self.code.types.len() {
                return false;
            }
            defn = sup;
        }
        false
    }

    /// The `catch (e:Dynamic)` clause (crashlink `_make_catch_all`).
    fn make_catch_all(&mut self, stmts: &[StmtId], e: LocalId) -> Option<(LocalId, StmtId)> {
        let body = self.ir.push_stmt(Stmt::Block(stmts.to_vec()));
        // The body must not read the dispatch plumbing.
        if self.references_dispatch(body, e) {
            return None;
        }
        let dyn_idx = self
            .code
            .types
            .iter()
            .position(|t| matches!(t, Type::Dyn))?;
        // Fresh `e` local of Dyn type.
        let name = self.fresh_local_name("e");
        let local = self.ir.push_local(Local {
            name,
            debug_name: None,
            reg: u32::MAX,
            version: 0,
            ty: RefType(dyn_idx),
            defining_op: None,
            flags: LocalFlags::default(),
            array_elem: None,
            native_elem: None,
        });
        Some((local, body))
    }

    /// `(binding_local, body)` for one restored clause (crashlink
    /// `_make_clause`).
    fn make_clause(
        &mut self,
        typ: RefType,
        body: StmtId,
        e: LocalId,
        native: bool,
    ) -> Option<(LocalId, StmtId)> {
        let typ = self.instance_type(typ);
        let mut stmts = stmts_of(self.ir, body).to_vec();
        // Wrapped-value clauses can retain `e = ve.value` followed by a typed
        // cast; bind the typed result.
        if stmts.len() >= 2 {
            let (payload, binding) = (stmts[0], stmts[1]);
            let ok = match (&self.ir[payload], &self.ir[binding]) {
                (
                    Stmt::Assign { target: pt, value: pv },
                    Stmt::Assign { target: bt, value: bv },
                ) => {
                    local_of(self.ir, *pt) == Some(e)
                        && self.is_value_field_any(*pv)
                        && matches!(self.ir[*bv], Expr::Cast { expr, .. }
                            if local_of(self.ir, expr) == Some(e))
                        && local_of(self.ir, *bt).is_some()
                }
                _ => false,
            };
            if ok {
                stmts = stmts[1..].to_vec();
            }
        }
        let first = stmts.first().copied();
        if let Some(f) = first {
            if let Stmt::Assign { target, value } = self.ir[f] {
                if let Some(tl) = local_of(self.ir, target) {
                    let bound = match &self.ir[value] {
                        Expr::Cast { expr, .. } => {
                            (self.is_value_field_any(*expr) || local_of(self.ir, *expr) == Some(e))
                        }
                        _ => self.is_value_field_any(value),
                    };
                    if bound {
                        // `v = cast(ve.value, T)` / `v = ve.value` /
                        // `v = cast(e, T)` binds the caught value.
                        return Some(self.bind_clause(typ, tl, &stmts[1..]));
                    }
                }
            }
        }
        let idx = self
            .code
            .types
            .iter()
            .position(|t| std::ptr::eq(t, &self.code.types[typ.0]))
            .unwrap_or(typ.0);
        let _ = idx;
        if native {
            // Exception arms have no unwrap copy; when the body reads the
            // catch register inline, the clause binds `e` itself — but only
            // if the body never writes it.
            if self.assigns_local(body, e) || self.references_plumbing(body) {
                return None;
            }
            if self.references_local(body, e) {
                let stmts = stmts_of(self.ir, body).to_vec();
                return Some(self.bind_clause(typ, e, &stmts));
            }
            let name = self.fresh_local_name("e");
            let local = self.ir.push_local(Local {
                name,
                debug_name: None,
                reg: u32::MAX,
                version: 0,
                ty: typ,
                defining_op: None,
                flags: LocalFlags::default(),
                array_elem: None,
                native_elem: None,
            });
            return Some((local, body));
        }
        if self.references_dispatch(body, e) {
            return None;
        }
        let name = self.fresh_local_name("e");
        let local = self.ir.push_local(Local {
            name,
            debug_name: None,
            reg: u32::MAX,
            version: 0,
            ty: typ,
            defining_op: None,
            flags: LocalFlags::default(),
            array_elem: None,
            native_elem: None,
        });
        Some((local, body))
    }

    /// A catch binding is scoped storage, not a rename of a reused HL
    /// register (crashlink `_bind_clause`).
    fn bind_clause(&mut self, typ: RefType, source: LocalId, statements: &[StmtId]) -> (LocalId, StmtId) {
        let names: std::collections::HashSet<Box<str>> =
            self.ir.locals.iter().map(|l| l.name.clone()).collect();
        let base: Box<str> = {
            let n = &self.ir[source].name;
            if n.starts_with("var") {
                "caught".into()
            } else {
                n.clone()
            }
        };
        let mut name: Box<str> = base.clone();
        let mut suffix = 1u32;
        while names.contains(&name) {
            name = format!("{}{}", base, suffix).into_boxed_str();
            suffix += 1;
        }
        let binding = self.ir.push_local(Local {
            name,
            debug_name: None,
            reg: u32::MAX,
            version: 0,
            ty: typ,
            defining_op: None,
            flags: LocalFlags::default(),
            array_elem: None,
            native_elem: None,
        });
        // Clone the statements; `source` reads inside them bind to `binding`.
        let mut remap: HashMap<LocalId, LocalId> = HashMap::new();
        remap.insert(source, binding);
        let cloned = self.clone_stmts(statements, &mut remap);
        let body = self.ir.push_stmt(Stmt::Block(cloned));
        (binding, body)
    }

    /// Clone a statement list, remapping locals through `remap`
    /// (crashlink `_clone_value` over a statement list).
    fn clone_stmts(
        &mut self,
        stmts: &[StmtId],
        remap: &mut HashMap<LocalId, LocalId>,
    ) -> Vec<StmtId> {
        let mut out = Vec::with_capacity(stmts.len());
        for &s in stmts {
            out.push(self.clone_stmt(s, remap));
        }
        out
    }

    /// Deep-clone one statement (crashlink `_clone_value` on statements).
    fn clone_stmt(&mut self, s: StmtId, remap: &mut HashMap<LocalId, LocalId>) -> StmtId {
        match self.ir[s].clone() {
            Stmt::Block(list) => {
                let cloned = self.clone_stmts(&list, remap);
                self.ir.push_stmt(Stmt::Block(cloned))
            }
            Stmt::Assign { target, value } => {
                let t = self.clone_expr(target, remap);
                let v = self.clone_expr(value, remap);
                self.ir.push_stmt(Stmt::Assign { target: t, value: v })
            }
            Stmt::Conditional {
                cond,
                then_blk,
                else_blk,
            } => {
                let c = self.clone_expr(cond, remap);
                let t = self.clone_stmt(then_blk, remap);
                let e = self.clone_stmt(else_blk, remap);
                self.ir.push_stmt(Stmt::Conditional {
                    cond: c,
                    then_blk: t,
                    else_blk: e,
                })
            }
            Stmt::While { cond, body, comment } => {
                let c = self.clone_expr(cond, remap);
                let b = self.clone_stmt(body, remap);
                self.ir.push_stmt(Stmt::While {
                    cond: c,
                    body: b,
                    comment,
                })
            }
            Stmt::PrimitiveLoop { cond, body } => {
                let c = self.clone_stmt(cond, remap);
                let b = self.clone_stmt(body, remap);
                self.ir.push_stmt(Stmt::PrimitiveLoop { cond: c, body: b })
            }
            Stmt::ForEach {
                elem,
                array,
                body,
                comment,
            } => {
                let a = self.clone_expr(array, remap);
                let b = self.clone_stmt(body, remap);
                let e = self.remap_local(elem, remap);
                self.ir.push_stmt(Stmt::ForEach {
                    elem: e,
                    array: a,
                    body: b,
                    comment,
                })
            }
            Stmt::IntRange {
                elem,
                start,
                end,
                body,
                comment,
            } => {
                let st = self.clone_expr(start, remap);
                let en = self.clone_expr(end, remap);
                let b = self.clone_stmt(body, remap);
                let e = self.remap_local(elem, remap);
                self.ir.push_stmt(Stmt::IntRange {
                    elem: e,
                    start: st,
                    end: en,
                    body: b,
                    comment,
                })
            }
            Stmt::Break => self.ir.push_stmt(Stmt::Break),
            Stmt::Continue { synthetic } => {
                self.ir.push_stmt(Stmt::Continue { synthetic })
            }
            Stmt::Return { value } => {
                let v = value.map(|e| self.clone_expr(e, remap));
                self.ir.push_stmt(Stmt::Return { value: v })
            }
            Stmt::Throw { value } => {
                let v = self.clone_expr(value, remap);
                self.ir.push_stmt(Stmt::Throw { value: v })
            }
            Stmt::Trace {
                msg,
                pos,
                extra_args,
            } => {
                let m = self.clone_expr(msg, remap);
                let args: Vec<ExprId> = extra_args
                    .iter()
                    .map(|&a| self.clone_expr(a, remap))
                    .collect();
                self.ir.push_stmt(Stmt::Trace {
                    msg: m,
                    pos,
                    extra_args: args,
                })
            }
            Stmt::TryCatch {
                try_blk,
                catch_local,
                catch_blk,
                explicit_catch_type,
                extra_catches,
            } => {
                let t = self.clone_stmt(try_blk, remap);
                let c = self.clone_stmt(catch_blk, remap);
                let mut extras: Vec<(LocalId, StmtId)> = Vec::with_capacity(extra_catches.len());
                for &(l, b) in &extra_catches {
                    let nl = self.remap_local(l, remap);
                    let nb = self.clone_stmt(b, remap);
                    extras.push((nl, nb));
                }
                let cl = catch_local.map(|l| self.remap_local(l, remap));
                self.ir.push_stmt(Stmt::TryCatch {
                    try_blk: t,
                    catch_local: cl,
                    catch_blk: c,
                    explicit_catch_type,
                    extra_catches: extras,
                })
            }
            Stmt::Switch {
                value,
                cases,
                default,
                case_aliases,
                enum_patterns,
            } => {
                let v = self.clone_expr(value, remap);
                let cases2: Vec<(CaseKey, StmtId)> = cases
                    .iter()
                    .map(|(k, b)| (k.clone(), self.clone_stmt(*b, remap)))
                    .collect();
                let d = self.clone_stmt(default, remap);
                self.ir.push_stmt(Stmt::Switch {
                    value: v,
                    cases: cases2,
                    default: d,
                    case_aliases,
                    enum_patterns,
                })
            }
            Stmt::RefSet { reference, value } => {
                let r = self.clone_expr(reference, remap);
                let v = self.clone_expr(value, remap);
                self.ir.push_stmt(Stmt::RefSet {
                    reference: r,
                    value: v,
                })
            }
            Stmt::NativeStub { native } => self.ir.push_stmt(Stmt::NativeStub { native }),
            Stmt::Unlifted { op_index, dst_type } => {
                self.ir.push_stmt(Stmt::Unlifted { op_index, dst_type })
            }
            Stmt::Expr { expr } => {
                let e = self.clone_expr(expr, remap);
                self.ir.push_stmt(Stmt::Expr { expr: e })
            }
        }
    }

    /// Deep-clone one expression (crashlink `_clone_value` on expressions):
    /// clone the node, then recursively clone each child slot.
    fn clone_expr(&mut self, e: ExprId, remap: &mut HashMap<LocalId, LocalId>) -> ExprId {
        if let Expr::Local { local } = self.ir[e] {
            let l = self.remap_local(local, remap);
            return self.ir.push_expr(Expr::Local { local: l });
        }
        let new_e = self.ir.push_expr(self.ir[e].clone());
        let mut i = 0;
        loop {
            let c = match expr_child(&self.ir[new_e], i) {
                Some(c) => c,
                None => break,
            };
            let nc = self.clone_expr(c, remap);
            if let Some(slot) = expr_child_mut(&mut self.ir.exprs[new_e.0 as usize], i) {
                *slot = nc;
            }
            i += 1;
        }
        new_e
    }

    /// `local` through `remap` (crashlink `_clone_value` memoizes locals).
    fn remap_local(&mut self, l: LocalId, remap: &mut HashMap<LocalId, LocalId>) -> LocalId {
        if let Some(&n) = remap.get(&l) {
            return n;
        }
        // No remap: share the local (crashlink shares unlisted locals).
        l
    }

    /// A name not used by any local (for fresh catch bindings).
    fn fresh_local_name(&self, base: &str) -> Box<str> {
        let names: std::collections::HashSet<&str> =
            self.ir.locals.iter().map(|l| &*l.name).collect();
        if !names.contains(base) {
            return base.into();
        }
        let mut i = 1u32;
        loop {
            let cand = format!("{base}{i}");
            if !names.contains(cand.as_str()) {
                return cand.into_boxed_str();
            }
            i += 1;
        }
    }

    /// `stmt` or any descendant reads/writes `local` (crashlink
    /// `_references_local`).
    fn references_local(&self, s: StmtId, l: LocalId) -> bool {
        for st in reachable_from(self.ir, s) {
            let mut found = false;
            let mut j = 0;
            while let Some(e) = stmt_expr(&self.ir[st], j) {
                walk_expr(self.ir, e, &mut |x| {
                    if local_of(self.ir, x) == Some(l) {
                        found = true;
                    }
                });
                j += 1;
            }
            if found {
                return true;
            }
        }
        false
    }

    /// Dispatch plumbing other than the catch register itself (crashlink
    /// `_references_plumbing`).
    fn references_plumbing(&self, s: StmtId) -> bool {
        for st in reachable_from(self.ir, s) {
            let mut j = 0;
            while let Some(e) = stmt_expr(&self.ir[st], j) {
                let mut hit = false;
                walk_expr(self.ir, e, &mut |x| {
                    if hit {
                        return;
                    }
                    if self.is_value_field_any(x) {
                        hit = true;
                        return;
                    }
                    if let Expr::Local { local } = self.ir[x] {
                        let tn = self.type_name(self.ir[local].ty);
                        if tn == "haxe.ValueException" || tn == "haxe.Exception" {
                            hit = true;
                        }
                    }
                });
                if hit {
                    return true;
                }
                j += 1;
            }
        }
        false
    }

    /// stmt reads/writes the dispatch plumbing (crashlink
    /// `_references_dispatch`).
    fn references_dispatch(&self, s: StmtId, e: LocalId) -> bool {
        self.references_local(s, e) || self.references_plumbing(s)
    }

    /// `body` assigns to `local` anywhere (crashlink `_assigns_local`).
    fn assigns_local(&self, s: StmtId, l: LocalId) -> bool {
        for st in reachable_from(self.ir, s) {
            if let Stmt::Assign { target, .. } = self.ir[st] {
                if local_of(self.ir, target) == Some(l) {
                    return true;
                }
            }
        }
        false
    }

    /// Restore typed catches on one `TryCatch` statement; returns the
    /// continuation statements to splice after it (crashlink `_restore`).
    fn restore(&mut self, tc: StmtId) -> Vec<StmtId> {
        let (try_blk, catch_local, catch_blk, explicit_catch_type, extra_count) =
            match self.ir[tc] {
                Stmt::TryCatch {
                    try_blk,
                    catch_local,
                    catch_blk,
                    explicit_catch_type,
                    ref extra_catches,
                } => (
                    try_blk,
                    catch_local,
                    catch_blk,
                    explicit_catch_type,
                    extra_catches.len(),
                ),
                _ => return Vec::new(),
            };
        let _ = (try_blk, explicit_catch_type);
        let Some(e) = catch_local else {
            return Vec::new();
        };
        if extra_count != 0 {
            return Vec::new();
        }
        let stmts = stmts_of(self.ir, catch_blk).to_vec();
        self.dispatch_aliases.clear();
        self.catch_all = None;
        let mut arms: Vec<(RefType, StmtId)> = Vec::new();
        let mut unwrap_arms: Vec<(RefType, StmtId)> = Vec::new();
        let Some(consumed) = self.parse_check_chain(&stmts, 0, e, &mut arms, &mut unwrap_arms, 0)
        else {
            return Vec::new();
        };
        if arms.is_empty() {
            return Vec::new();
        }
        // haxe.Exception-subclass catch types never arrive wrapped in a
        // ValueException, so HL emits no isOfType sub-arm for them.
        let non_exc: Vec<RefType> = arms
            .iter()
            .map(|(t, _)| *t)
            .filter(|t| !self.is_exception_type(*t))
            .collect();
        let mut unwrap_names: Vec<String> = unwrap_arms.iter().map(|(t, _)| self.type_name(*t)).collect();
        let mut non_exc_names: Vec<String> = non_exc.iter().map(|t| self.type_name(*t)).collect();
        unwrap_names.sort();
        non_exc_names.sort();
        if unwrap_names != non_exc_names {
            return Vec::new();
        }
        let mut bodies_by_name: HashMap<String, StmtId> = HashMap::new();
        for (t, b) in &unwrap_arms {
            bodies_by_name.insert(self.type_name(*t), *b);
        }
        let mut clauses: Vec<(LocalId, StmtId)> = Vec::new();
        for (typ, native_body) in &arms {
            let clause = if self.is_exception_type(*typ) {
                self.make_clause(*typ, *native_body, e, true)
            } else {
                let name = self.type_name(*typ);
                let body = bodies_by_name.get(&name).copied().unwrap_or(*native_body);
                self.make_clause(*typ, body, e, false)
            };
            match clause {
                Some(c) => clauses.push(c),
                None => return Vec::new(),
            }
        }
        if let Some(catch_all_stmts) = self.catch_all.take() {
            match self.make_catch_all(&catch_all_stmts, e) {
                Some(c) => clauses.push(c),
                None => return Vec::new(),
            }
        }
        // No clause body or continuation may reference the dispatch aliases.
        let aliases: Vec<LocalId> = self.dispatch_aliases.iter().copied().collect();
        for alias in &aliases {
            for (_, body) in clauses.iter() {
                if self.references_local(*body, *alias) {
                    return Vec::new();
                }
            }
            for &s in &stmts[consumed.min(stmts.len())..] {
                if self.references_local(s, *alias) {
                    return Vec::new();
                }
            }
        }
        let Some((first_local, first_body)) = clauses.first().copied() else {
            return Vec::new();
        };
        if let Stmt::TryCatch {
            catch_local,
            catch_blk,
            extra_catches,
            ..
        } = &mut self.ir.stmts[tc.0 as usize]
        {
            *catch_local = Some(first_local);
            *catch_blk = first_body;
            *extra_catches = clauses[1..].to_vec();
        }
        stmts[consumed.min(stmts.len())..].to_vec()
    }

    /// Process children first, then restore (crashlink `_process_stmt`).
    fn process_stmt(&mut self, s: StmtId) -> Vec<StmtId> {
        match self.ir[s].clone() {
            Stmt::TryCatch {
                try_blk,
                catch_blk,
                extra_catches,
                ..
            } => {
                self.process_block(try_blk);
                self.process_block(catch_blk);
                for (_, extra) in extra_catches {
                    self.process_block(extra);
                }
                let trail = self.restore(s);
                let mut out = vec![s];
                out.extend(trail);
                out
            }
            Stmt::Conditional {
                then_blk, else_blk, ..
            } => {
                self.process_block(then_blk);
                self.process_block(else_blk);
                vec![s]
            }
            Stmt::While { body, .. } => {
                self.process_block(body);
                vec![s]
            }
            Stmt::PrimitiveLoop { cond, body } => {
                self.process_block(cond);
                self.process_block(body);
                vec![s]
            }
            Stmt::ForEach { body, .. } | Stmt::IntRange { body, .. } => {
                self.process_block(body);
                vec![s]
            }
            Stmt::Switch {
                cases, default, ..
            } => {
                for (_, blk) in cases {
                    self.process_block(blk);
                }
                self.process_block(default);
                vec![s]
            }
            _ => vec![s],
        }
    }

    fn process_block(&mut self, b: StmtId) {
        let list = match self.ir[b] {
            Stmt::Block(ref l) => l.clone(),
            _ => return,
        };
        let mut new_stmts = Vec::with_capacity(list.len());
        for s in list {
            new_stmts.extend(self.process_stmt(s));
        }
        if let Stmt::Block(l) = &mut self.ir.stmts[b.0 as usize] {
            *l = new_stmts;
        }
    }
}

/// The dynamic (instance) Obj counterpart of a static class type
/// (crashlink `Obj.dynamic` / `get_static_type` inverse).
fn dynamic_of(code: &Bytecode, static_ty: RefType) -> Option<RefType> {
    for (i, t) in code.types.iter().enumerate() {
        let Some(obj) = t.get_type_obj() else {
            continue;
        };
        if obj.global.0 == 0 {
            continue;
        }
        // `obj.global` indexes `code.globals` 1-based; the global's type is
        // the static class object type.
        if RefType(i) != static_ty
            && obj.global.0 <= code.globals.len()
            && code.globals[obj.global.0 - 1] == static_ty
        {
            return Some(RefType(i));
        }
    }
    None
}

/// `destaticify` spelled for a `&str` already (helper alias).
fn destructify(s: &str) -> String {
    destaticify_name(s)
}

/// Restore typed catch clauses from HL's dynamic dispatch lowering
/// (crashlink `IRTtypedCatchOptimizer`). Sits after
/// `ArrayGuardResidueEliminator`.
pub fn typed_catch_optimizer(ctx: &mut PassCtx) -> bool {
    // Cheap pre-check: a TryCatch whose catch block mentions `check` calls.
    let mut has_try = false;
    for s in &ctx.ir.stmts {
        if matches!(s, Stmt::TryCatch { .. }) {
            has_try = true;
            break;
        }
    }
    if !has_try {
        return false;
    }
    let basic_globals = basic_type_globals(ctx.code);
    let mut tc = TypedCatch {
        code: ctx.code,
        ir: ctx.ir,
        basic_globals,
        dispatch_aliases: std::collections::HashSet::new(),
        catch_all: None,
    };
    let root = tc.ir.root;
    tc.process_block(root);
    true
}

/// Cheap gate for [`typed_catch_optimizer`].
pub fn typed_catch_optimizer_gate(ctx: &PassCtx) -> bool {
    ctx.ir
        .stmts
        .iter()
        .any(|s| matches!(s, Stmt::TryCatch { .. }))
}
