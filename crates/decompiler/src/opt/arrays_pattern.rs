//! Low-level array/bytes allocation and access patterns, ported from
//! crashlink's `decomp/opt/arrays.py`:
//!
//! * [`native_array_alloc_optimizer`] — `IRNativeArrayAllocOptimizer`
//! * [`array_obj_wrapper_optimizer`] — `IRArrayObjWrapperOptimizer`
//! * [`native_map_alloc_optimizer`] — `IRNativeMapAllocOptimizer`
//! * [`bytes_alloc_optimizer`] — `IRBytesAllocOptimizer`
//! * [`array_pattern_optimizer`] — `IRArrayPatternOptimizer`
//!
//! Pipeline positions (see the `// slot:` comments in
//! [`crate::opt::pipeline`]): the first four sit in the slot after the
//! `TempAssignmentInliner` pairs; `array_pattern_optimizer` additionally has
//! a second, later slot.

use std::collections::{HashMap, HashSet};

use hlbc::types::{FunPtr, RefFun, RefType, Type};
use hlbc::{Bytecode, Resolve};

use super::util::*;
use super::PassCtx;
use crate::ir::*;

// Re-exported names used below that already exist in `util` keep their
// unqualified spelling via the glob import.

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

/// crashlink `_int_const_value`: the integer value of an `Expr::Const` int.
fn int_const_value(ir: &Ir, e: ExprId) -> Option<i64> {
    match ir[e] {
        Expr::Const {
            value: Const::Int(i),
        } => Some(i64::from(i)),
        _ => None,
    }
}

/// crashlink `_is_int_const(expr, value)`.
fn is_int_const(ir: &Ir, e: ExprId, value: i64) -> bool {
    int_const_value(ir, e) == Some(value)
}

/// crashlink `disasm.type_name`: the resolved name of a type's definition.
/// Variant names match crashlink's typedef `__name__`s (`U16`, `U8`,
/// `TypeType`, ...), which is what `_get_type_in_code` compares against.
fn type_display_name(code: &Bytecode, ty: RefType) -> String {
    type_display_name_at(code, &code[ty])
}

/// [`type_display_name`] on an already-resolved [`Type`].
fn type_display_name_at(code: &Bytecode, ty: &Type) -> String {
    match ty {
        Type::Obj(o) | Type::Struct(o) => code[o.name].to_string(),
        Type::Enum { name, .. } | Type::Abstract { name } => code[*name].to_string(),
        Type::Virtual { .. } => "Virtual".into(),
        Type::UI8 => "U8".into(),
        Type::UI16 => "U16".into(),
        Type::Type => "TypeType".into(),
        Type::Void => "Void".into(),
        Type::I32 => "I32".into(),
        Type::I64 => "I64".into(),
        Type::F32 => "F32".into(),
        Type::F64 => "F64".into(),
        Type::Bool => "Bool".into(),
        Type::Bytes => "Bytes".into(),
        Type::Dyn => "Dyn".into(),
        Type::Array => "Array".into(),
        Type::DynObj => "DynObj".into(),
        Type::Fun(_) => "Fun".into(),
        Type::Method(_) => "Method".into(),
        Type::Ref(_) => "Ref".into(),
        Type::Null(_) => "Null".into(),
        Type::Packed(_) => "Packed".into(),
    }
}

/// The `RefFun` a call target const names, when it is a `Const::Fun`.
fn call_target_fun(ir: &Ir, e: ExprId) -> Option<RefFun> {
    match ir[e] {
        Expr::Const {
            value: Const::Fun(f),
        } => Some(f),
        _ => None,
    }
}

/// crashlink `code.partial_func_name`: bare name of a function or native.
fn partial_fun_name(code: &Bytecode, f: RefFun) -> String {
    match code.get(f) {
        FunPtr::Native(n) => code[n.name].to_string(),
        FunPtr::Fun(fun) => {
            if fun.name.0 != 0 {
                return code[fun.name].to_string();
            }
            "<none>".into()
        }
    }
}

// crashlink defines `_ARRAY_WRAPPER_RE` but never uses it: the real check is
// `partial_func_name(func) in (None, "", "<none>")`.

/// crashlink `Function.resolve_file`: source file of `f`'s first debug entry.
fn func_file(code: &Bytecode, f: &hlbc::types::Function) -> Option<String> {
    let (file, _) = f.debug_info.as_ref()?.first()?;
    code.debug_file(*file).map(|s| s.to_string().replace('\\', "/"))
}

/// `code[ty]` is not `Dyn` (crashlink `elem_type.kind.value != Type.Kind.DYN.value`).
fn not_dyn(code: &Bytecode, ty: RefType) -> bool {
    !matches!(code[ty], Type::Dyn)
}

/// Whether `e` is a call to the `std` native `name` with `nargs` arguments.
/// Returns `(target_expr, args)` on match.
fn native_call<'a>(ctx: &'a PassCtx<'_>, e: ExprId, name: &str, nargs: usize) -> Option<(ExprId, &'a [ExprId])> {
    let Expr::Call {
        target: Some(t),
        args,
        ..
    } = &ctx.ir[e]
    else {
        return None;
    };
    if args.len() != nargs {
        return None;
    }
    let FunPtr::Native(n) = ctx.code.get(call_target_fun(ctx.ir, *t)?) else {
        return None;
    };
    if n.lib(ctx.code) != "std" || n.name(ctx.code) != name {
        return None;
    }
    Some((*t, args))
}

/// Whether `e` is a call to any native named `name`, regardless of library
/// or arity (crashlink's `_is_alloc_bytes`/`_is_alloc_array` name checks).
fn native_named_call(ctx: &PassCtx, e: ExprId, name: &str) -> Option<ExprId> {
    let Expr::Call { target: Some(t), .. } = &ctx.ir[e] else {
        return None;
    };
    let FunPtr::Native(n) = ctx.code.get(call_target_fun(ctx.ir, *t)?) else {
        return None;
    };
    if n.name(ctx.code) != name {
        return None;
    }
    Some(e)
}

/// Like [`native_call`] but with no library restriction — crashlink's
/// `_is_empty_array_alloc`/`_empty_array_elem_type` match any native named
/// `alloc_array`.
fn native_call_any_lib<'a>(
    ctx: &'a PassCtx<'_>,
    e: ExprId,
    name: &str,
    nargs: usize,
) -> Option<(ExprId, &'a [ExprId])> {
    let Expr::Call {
        target: Some(t),
        args,
        ..
    } = &ctx.ir[e]
    else {
        return None;
    };
    if args.len() != nargs {
        return None;
    }
    let FunPtr::Native(n) = ctx.code.get(call_target_fun(ctx.ir, *t)?) else {
        return None;
    };
    if n.name(ctx.code) != name {
        return None;
    }
    Some((*t, args))
}

/// The `RefType` a `Const` expression carries (crashlink `GLOBAL_OBJ` holding
/// a `Type` op result).
fn const_type_arg(ir: &Ir, e: ExprId) -> Option<RefType> {
    match ir[e] {
        Expr::Const {
            value: Const::Type(t, _),
        } => Some(t),
        _ => None,
    }
}

/// Whether `e`'s type is one of HL's `hl.types.ArrayBytes_*` impl classes.
fn is_array_bytes(ctx: &PassCtx, e: ExprId) -> bool {
    let ty = ctx.ty(e);
    ty.as_obj(ctx.code)
        .map(|o| ctx.code[o.name].to_string())
        .is_some_and(|n| n.starts_with("hl.types.ArrayBytes_"))
}

// `stmt_mentions` (deep, count-based) from `util` covers the
// `_reads_or_writes` / `_local_in_stmt` checks below.

/// Every `LocalId` an expression subtree mentions (crashlink `_collect_locals`).
fn expr_locals(ir: &Ir, e: ExprId, out: &mut HashSet<LocalId>) {
    if let Expr::Local { local } = ir[e] {
        out.insert(local);
    }
    let mut i = 0;
    while let Some(c) = expr_child(&ir[e], i) {
        expr_locals(ir, c, out);
        i += 1;
    }
}

fn expr_locals_set(ir: &Ir, e: ExprId) -> HashSet<LocalId> {
    let mut out = HashSet::new();
    expr_locals(ir, e, &mut out);
    out
}

/// The last expression assigned to `local` in `stmts[..end)` scanning
/// backwards — crashlink's `_DefsBefore.get`.
fn def_before(ir: &Ir, stmts: &[StmtId], end: usize, local: LocalId) -> Option<ExprId> {
    for &s in stmts[..end].iter().rev() {
        if let Some((l, v)) = assign_local_target(ir, s) {
            if l == local {
                return Some(v);
            }
        }
    }
    None
}

/// Resolve `e` through one level of local definitions (crashlink
/// `local_defs.get(x, x)`).
fn resolve_def(ir: &Ir, defs: &HashMap<LocalId, ExprId>, e: ExprId) -> ExprId {
    match as_local(ir, e) {
        Some(l) => defs.get(&l).copied().unwrap_or(e),
        None => e,
    }
}

/// Merge the source provenance of every consumed statement onto `to`,
/// earliest first (crashlink `.adopt(*stmts)`).
fn adopt_all(ir: &mut Ir, to: StmtId, from: &[StmtId]) {
    for &f in from {
        inherit_src(ir, to, f);
    }
}

/// Push an `Assign` statement writing `value` to `target`.
fn push_assign(ir: &mut Ir, target: ExprId, value: ExprId) -> StmtId {
    ir.push_stmt(Stmt::Assign { target, value })
}

/// `target` is the local `local` (crashlink `stmt.target == local` where the
/// target is an `IRLocal`).
fn target_is_local(ir: &Ir, target: ExprId, local: LocalId) -> bool {
    matches!(ir[target], Expr::Local { local: l } if l == local)
}

// ---------------------------------------------------------------------------
// IRNativeArrayAllocOptimizer
// ---------------------------------------------------------------------------

/// `Native.alloc_array(ty, size)` -> `new hl.NativeArray<T>(size)`
/// (`IRNativeArrayAllocOptimizer`). Slot: second in the array slot,
/// after `array_pattern_optimizer`.
pub fn native_array_alloc_optimizer(ctx: &mut PassCtx) -> bool {
    let mut changed = false;
    let blocks: Vec<StmtId> = reachable_stmts(ctx.ir)
        .into_iter()
        .filter(|&s| matches!(ctx.ir[s], Stmt::Block(_)))
        .collect();
    for b in blocks {
        let mut local_defs: HashMap<LocalId, ExprId> = HashMap::new();
        let list = stmts_of(ctx.ir, b).to_vec();
        for &s in &list {
            if let Some((l, v)) = assign_local_target(ctx.ir, s) {
                local_defs.insert(l, v);
            }
            let Stmt::Assign { target, value } = ctx.ir[s] else {
                continue;
            };
            let Some((_, args)) = native_call_any_lib(ctx, value, "alloc_array", 2) else {
                continue;
            };
            let (ty_arg, size_arg) = (args[0], args[1]);
            let ty_expr = resolve_def(ctx.ir, &local_defs, ty_arg);
            let Some(elem_ty) = const_type_arg(ctx.ir, ty_expr) else {
                continue;
            };
            let Expr::Local { local } = ctx.ir[target] else {
                continue;
            };
            let array_ty = ctx.ir[local].ty;
            ctx.ir.locals[local.0 as usize].native_elem = Some(elem_ty);
            ctx.ir.locals[local.0 as usize].flags.set(LocalFlags::NATIVE_ARRAY);
            ctx.ir.exprs[value.0 as usize] = Expr::NativeArrayNew {
                array_ty,
                elem_ty,
                size: size_arg,
            };
            changed = true;
        }
    }
    changed
}

/// Gate: a `Type` opcode must exist for an `alloc_array` type argument.
pub fn native_array_alloc_optimizer_gate(ctx: &PassCtx) -> bool {
    ctx.has_op(|o| matches!(o, hlbc::opcodes::Opcode::Type { .. }))
}

// ---------------------------------------------------------------------------
// IRArrayObjWrapperOptimizer
// ---------------------------------------------------------------------------

/// Whether `e` is a call to one of the `__std_N_anon` wrappers in
/// `hl/types/Array*.hx` (`_is_array_wrapper_call`).
fn is_array_wrapper_call(ctx: &PassCtx, e: ExprId) -> bool {
    let Expr::Call {
        target: Some(t),
        args,
        ..
    } = &ctx.ir[e]
    else {
        return false;
    };
    if args.len() != 1 {
        return false;
    }
    let Some(f) = call_target_fun(ctx.ir, *t) else {
        return false;
    };
    let FunPtr::Fun(fun) = ctx.code.get(f) else {
        return false;
    };
    // `partial_func_name` must be unnamed (None/""/"<none>").
    let partial = partial_fun_name(ctx.code, f);
    if !(partial.is_empty() || partial == "<none>") {
        return false;
    }
    func_file(ctx.code, fun).is_some_and(|p| p.contains("hl/types/Array"))
}

/// Whether `e` resolves to a zero-length array allocation
/// (`_is_empty_array_alloc`).
fn is_empty_array_alloc(
    ctx: &PassCtx,
    defs: &HashMap<LocalId, ExprId>,
    e: ExprId,
    seen: &mut HashSet<ExprId>,
) -> bool {
    if !seen.insert(e) {
        return false;
    }
    match &ctx.ir[e] {
        Expr::ArrayLiteral { elements, .. } => elements.is_empty(),
        Expr::Call { .. } => {
            if let Some((_, args)) = native_call_any_lib(ctx, e, "alloc_array", 2) {
                let size = resolve_def(ctx.ir, defs, args[1]);
                return is_int_const(ctx.ir, size, 0);
            }
            false
        }
        Expr::NativeArrayNew { size, .. } => {
            let size = resolve_def(ctx.ir, defs, *size);
            is_int_const(ctx.ir, size, 0)
        }
        Expr::Local { local } => {
            let Some(d) = defs.get(&local).copied() else {
                return false;
            };
            is_empty_array_alloc(ctx, defs, d, seen)
        }
        _ => false,
    }
}

/// Element type recovered from an empty-array alloc chain
/// (`_empty_array_elem_type`).
fn empty_array_elem_type(
    ctx: &PassCtx,
    defs: &HashMap<LocalId, ExprId>,
    e: ExprId,
    seen: &mut HashSet<ExprId>,
) -> Option<RefType> {
    if !seen.insert(e) {
        return None;
    }
    match ctx.ir[e] {
        Expr::NativeArrayNew { elem_ty, .. } => Some(elem_ty),
        Expr::Call { .. } => {
            let (_, args) = native_call_any_lib(ctx, e, "alloc_array", 2)?;
            let ty_arg = resolve_def(ctx.ir, defs, args[0]);
            const_type_arg(ctx.ir, ty_arg)
        }
        Expr::Local { local } => {
            let d = defs.get(&local).copied()?;
            empty_array_elem_type(ctx, defs, d, seen)
        }
        _ => None,
    }
}

/// crashlink `_invalidates` / `_takes_reference`: does `stmt` assign one of
/// `locals`, or take a `Ref`/`RefNew` whose target mentions one?
fn stmt_touches_ref_or_assign(ir: &Ir, s: StmtId, locals: &HashSet<LocalId>) -> bool {
    if let Some((l, _)) = assign_local_target(ir, s) {
        if locals.contains(&l) {
            return true;
        }
    }
    fn expr_takes_ref(ir: &Ir, e: ExprId, locals: &HashSet<LocalId>) -> bool {
        let hit = match &ir[e] {
            Expr::Ref { target } | Expr::RefNew { target } => {
                expr_locals_set(ir, *target).iter().any(|l| locals.contains(l))
            }
            _ => false,
        };
        hit || {
            let mut i = 0;
            let mut found = false;
            while let Some(c) = expr_child(&ir[e], i) {
                found |= expr_takes_ref(ir, c, locals);
                i += 1;
            }
            found
        }
    }
    let mut i = 0;
    while let Some(e) = stmt_expr(&ir[s], i) {
        if expr_takes_ref(ir, e, locals) {
            return true;
        }
        i += 1;
    }
    ir.child_stmts(s).iter().any(|&k| stmt_touches_ref_or_assign(ir, k, locals))
}

/// crashlink `_takes_reference`: `stmt` takes a `Ref`/`RefNew` on one of
/// `locals` (no assign-target check, unlike [`stmt_touches_ref_or_assign`]).
fn stmt_takes_ref(ir: &Ir, s: StmtId, locals: &HashSet<LocalId>) -> bool {
    fn expr_refs(ir: &Ir, e: ExprId, locals: &HashSet<LocalId>) -> bool {
        let hit = match &ir[e] {
            Expr::Ref { target } | Expr::RefNew { target } => {
                expr_locals_set(ir, *target).iter().any(|l| locals.contains(l))
            }
            _ => false,
        };
        hit || {
            let mut i = 0;
            let mut found = false;
            while let Some(c) = expr_child(&ir[e], i) {
                found |= expr_refs(ir, c, locals);
                i += 1;
            }
            found
        }
    }
    let mut i = 0;
    while let Some(e) = stmt_expr(&ir[s], i) {
        if expr_refs(ir, e, locals) {
            return true;
        }
        i += 1;
    }
    ir.child_stmts(s).iter().any(|&k| stmt_takes_ref(ir, k, locals))
}

/// crashlink `_reads_in_assign`: `stmt` reads `local` in its target's
/// array/index or in expr, ignoring a bare write to `local` itself.
fn assign_reads_local(ir: &Ir, s: StmtId, local: LocalId) -> bool {
    let Stmt::Assign { target, value } = ir[s] else {
        return false;
    };
    match ir[target] {
        Expr::ArrayAccess { array, index, .. } => {
            if expr_mentions(ir, index, local) || expr_mentions(ir, array, local) {
                return true;
            }
        }
        Expr::Field { target: base, .. } => {
            if expr_mentions(ir, base, local) {
                return true;
            }
        }
        _ => {
            if target_is_local(ir, target, local) {
                return expr_mentions(ir, value, local);
            }
        }
    }
    expr_mentions(ir, value, local)
}

/// crashlink `_stmt_reads`: `stmt` reads `local` anywhere, treating a bare
/// write to `local` itself as a read only via its RHS.
fn stmt_reads_local(ir: &Ir, s: StmtId, local: LocalId) -> bool {
    if matches!(ir[s], Stmt::Assign { .. }) {
        return assign_reads_local(ir, s, local);
    }
    let mut i = 0;
    while let Some(e) = stmt_expr(&ir[s], i) {
        if expr_mentions(ir, e, local) {
            return true;
        }
        i += 1;
    }
    ir.child_stmts(s).iter().any(|&k| stmt_reads_local(ir, k, local))
}

/// `_try_fold_array_literal`: find the `NativeArrayNew` alloc sizing
/// `arr_local` and the const-index stores populating it. Returns
/// `(values_in_index_order, consumed_stmt_indices)`.
fn try_fold_array_literal(
    ctx: &mut PassCtx,
    stmts: &[StmtId],
    call_idx: usize,
    arr_local: LocalId,
) -> Option<(Vec<ExprId>, Vec<usize>)> {
    // Backward scan for `arr_local = NativeArrayNew(..)`.
    let mut alloc_idx = None;
    let mut size: Option<i64> = None;
    for j in (0..call_idx).rev() {
        let s = stmts[j];
        let is_target =
            matches!(ctx.ir[s], Stmt::Assign { target, .. } if target_is_local(ctx.ir, target, arr_local));
        if !is_target {
            continue;
        }
        let Stmt::Assign { value, .. } = ctx.ir[s] else {
            return None;
        };
        let Expr::NativeArrayNew { size: se, .. } = ctx.ir[value] else {
            return None;
        };
        let Some(sz) = int_const_value(ctx.ir, se) else {
            return None;
        };
        size = Some(sz);
        alloc_idx = Some(j);
        break;
    }
    let alloc_idx = alloc_idx?;
    let size = size?;
    if size < 0 {
        return None;
    }
    let size = size as usize;

    // Forward scan for `arr_local[const_idx] = value` stores.
    let mut values: HashMap<usize, ExprId> = HashMap::new();
    let mut store_indices: Vec<usize> = Vec::new();
    for j in alloc_idx + 1..call_idx {
        let s = stmts[j];
        let Stmt::Assign { target, value } = ctx.ir[s] else {
            if stmt_mentions(ctx.ir, s, arr_local) {
                return None;
            }
            continue;
        };
        let is_store = match ctx.ir[target] {
            Expr::ArrayAccess { array, index, .. } => {
                target_is_local(ctx.ir, array, arr_local)
                    && matches!(ctx.ir[index], Expr::Const { value: Const::Int(_) })
            }
            _ => false,
        };
        if is_store {
            let Expr::ArrayAccess { index, .. } = ctx.ir[target] else {
                unreachable!()
            };
            let Some(idx) = int_const_value(ctx.ir, index) else {
                return None;
            };
            if idx < 0 {
                return None;
            }
            let idx = idx as usize;
            if values.contains_key(&idx) {
                return None;
            }
            values.insert(idx, value);
            store_indices.push(j);
            continue;
        }
        // A non-store statement that mentions the array at all is risky.
        if stmt_mentions(ctx.ir, s, arr_local) {
            return None;
        }
    }
    if values.len() != size || !(0..size).all(|i| values.contains_key(&i)) {
        return None;
    }
    // After the wrapper call `arr_local` must not be read in a way the fold
    // would drop.
    for &stmt in &stmts[call_idx + 1..] {
        if let Some((l, v)) = assign_local_target(ctx.ir, stmt) {
            if l == arr_local {
                if expr_mentions(ctx.ir, v, arr_local) {
                    return None;
                }
                break;
            }
        }
        if stmt_mentions(ctx.ir, stmt, arr_local) {
            return None;
        }
    }
    // Store values must be effect-free; their locals must not be invalidated
    // between the store and the call, nor have their address taken.
    for &si in &store_indices {
        let s = stmts[si];
        let Stmt::Assign { value, .. } = ctx.ir[s] else {
            return None;
        };
        if ctx.has_effects(value) {
            return None;
        }
        let deps = expr_locals_set(ctx.ir, value);
        if deps.is_empty() {
            continue;
        }
        for &mid in &stmts[si + 1..call_idx] {
            if stmt_touches_ref_or_assign(ctx.ir, mid, &deps) {
                return None;
            }
        }
        for &any in stmts {
            if stmt_takes_ref(ctx.ir, any, &deps) {
                return None;
            }
        }
    }
    // Move total, effect-free element temps into the literal.
    let mut consumed: Vec<usize> = vec![alloc_idx];
    consumed.extend_from_slice(&store_indices);
    let mut result_values: Vec<ExprId> = (0..size).map(|i| values[&i]).collect();
    for val in result_values.iter_mut() {
        if let Some((inlined, def_idx)) =
            try_inline_element_temp(ctx, stmts, *val, alloc_idx, call_idx, &consumed)
        {
            *val = inlined;
            consumed.push(def_idx);
        }
    }
    // Nothing unconsumed between alloc and call may have effects.
    for index in alloc_idx + 1..call_idx {
        if consumed.contains(&index) {
            continue;
        }
        let s = stmts[index];
        let Stmt::Assign { target, value } = ctx.ir[s] else {
            return None;
        };
        if !matches!(ctx.ir[target], Expr::Local { .. }) {
            return None;
        }
        if ctx.has_effects(value) {
            return None;
        }
    }
    Some((result_values, consumed))
}

/// `_try_inline_element_temp`: a single-use synthetic local defined between
/// the alloc and the call, read exactly once (by the folded store).
fn try_inline_element_temp(
    ctx: &mut PassCtx,
    stmts: &[StmtId],
    val: ExprId,
    alloc_idx: usize,
    call_idx: usize,
    already_consumed: &[usize],
) -> Option<(ExprId, usize)> {
    let temp = as_local(ctx.ir, val)?;
    let mut def_idx = None;
    for j in alloc_idx + 1..call_idx {
        let s = stmts[j];
        if let Some((l, _)) = assign_local_target(ctx.ir, s) {
            if l == temp {
                if def_idx.is_some() {
                    return None;
                }
                def_idx = Some(j);
            }
        }
    }
    let def_idx = def_idx?;
    let Stmt::Assign { value: def_expr, .. } = ctx.ir[stmts[def_idx]] else {
        return None;
    };
    if ctx.has_effects(def_expr) {
        return None;
    }
    // Read exactly once in the whole block (excluding the definition).
    let mut read_count = 0u32;
    for (j, &s) in stmts.iter().enumerate() {
        if j == def_idx {
            continue;
        }
        if stmt_reads_local(ctx.ir, s, temp) {
            read_count += 1;
        }
    }
    if read_count != 1 {
        return None;
    }
    let free_locals = expr_locals_set(ctx.ir, def_expr);
    for j in def_idx + 1..call_idx {
        if already_consumed.contains(&j) {
            continue;
        }
        if stmt_touches_ref_or_assign(ctx.ir, stmts[j], &free_locals) {
            return None;
        }
    }
    Some((def_expr, def_idx))
}

/// `visit_block` of `IRArrayObjWrapperOptimizer`: fold wrapper calls into
/// literals, drop consumed statements and bare wrapper calls. Returns whether
/// anything changed.
fn array_obj_wrapper_block(ctx: &mut PassCtx, b: StmtId) -> bool {
    let mut local_defs: HashMap<LocalId, ExprId> = HashMap::new();
    let mut drop: HashSet<usize> = HashSet::new();
    let mut changed = false;
    let list = stmts_of(ctx.ir, b).to_vec();
    for (i, &s) in list.iter().enumerate() {
        if let Some((l, v)) = assign_local_target(ctx.ir, s) {
            local_defs.insert(l, v);
        }
        let Stmt::Assign { target, value } = ctx.ir[s] else {
            continue;
        };
        if !is_array_wrapper_call(ctx, value) {
            continue;
        }
        let Expr::Call { args, .. } = &ctx.ir[value] else {
            continue;
        };
        let arg = args[0];
        if let Some(arr_local) = as_local(ctx.ir, arg) {
            if let Some((values, consumed)) = try_fold_array_literal(ctx, &list, i, arr_local) {
                drop.extend(consumed);
                changed = true;
                let container_ty = Some(ctx.ty(target));
                let elem = empty_array_elem_type(ctx, &local_defs, arg, &mut HashSet::new())
                    .filter(|&t| not_dyn(ctx.code, t));
                let elements: Vec<ExprId> =
                    values.iter().map(|&v| clone_expr(ctx.ir, v)).collect();
                let lit = ctx.ir.push_expr(Expr::ArrayLiteral {
                    elements,
                    container_ty,
                    recovered_elem: elem,
                });
                if let Stmt::Assign { value: slot, .. } = &mut ctx.ir.stmts[s.0 as usize] {
                    *slot = lit;
                }
            }
        } else {
            let mut seen = HashSet::new();
            if is_empty_array_alloc(ctx, &local_defs, arg, &mut seen) {
                changed = true;
                let container_ty = Some(ctx.ty(target));
                let elem = empty_array_elem_type(ctx, &local_defs, arg, &mut HashSet::new())
                    .filter(|&t| not_dyn(ctx.code, t));
                let lit = ctx.ir.push_expr(Expr::ArrayLiteral {
                    elements: Vec::new(),
                    container_ty,
                    recovered_elem: elem,
                });
                if let Stmt::Assign { value: slot, .. } = &mut ctx.ir.stmts[s.0 as usize] {
                    *slot = lit;
                }
            }
        }
    }
    // Drop consumed statements and bare wrapper calls.
    let mut new_list: Vec<StmtId> = Vec::with_capacity(list.len());
    for (i, &s) in list.iter().enumerate() {
        if drop.contains(&i) {
            continue;
        }
        if let Stmt::Expr { expr } = ctx.ir[s] {
            if is_array_wrapper_call(ctx, expr) {
                changed = true;
                continue;
            }
        }
        new_list.push(s);
    }
    if changed {
        *ctx.ir.block_mut(b) = new_list;
    }
    changed
}

/// Folds stdlib ArrayObj/ArrayDyn wrapper calls into Haxe array literals
/// (`IRArrayObjWrapperOptimizer`). Slot: third in the array slot.
pub fn array_obj_wrapper_optimizer(ctx: &mut PassCtx) -> bool {
    let blocks: Vec<StmtId> = reachable_stmts(ctx.ir)
        .into_iter()
        .filter(|&s| matches!(ctx.ir[s], Stmt::Block(_)))
        .collect();
    let mut changed = false;
    for b in blocks {
        if array_obj_wrapper_block(ctx, b) {
            changed = true;
        }
    }
    changed
}

/// Gate: any call expression that could be an array wrapper.
pub fn array_obj_wrapper_optimizer_gate(ctx: &PassCtx) -> bool {
    ctx.ir.exprs.iter().any(|e| {
        matches!(
            e,
            Expr::Call {
                target: Some(_),
                ..
            }
        )
    })
}

// ---------------------------------------------------------------------------
// IRNativeMapAllocOptimizer
// ---------------------------------------------------------------------------

/// crashlink `NATIVE_TO_CLASS`.
fn native_map_class(native_name: &str) -> Option<&'static str> {
    match native_name {
        "hballoc" => Some("hl.types.BytesMap"),
        "hialloc" => Some("hl.types.IntMap"),
        "hi64alloc" => Some("hl.types.Int64Map"),
        "hoalloc" => Some("hl.types.ObjectMap"),
        _ => None,
    }
}

/// `_map_alloc`: a no-arg `std` native call to a known map allocator.
/// Returns `(class_name, abstract_ty)`.
fn map_alloc(ctx: &PassCtx, e: ExprId) -> Option<(String, RefType)> {
    let Expr::Call {
        target: Some(t),
        args,
        ..
    } = &ctx.ir[e]
    else {
        return None;
    };
    if !args.is_empty() {
        return None;
    }
    let Some(f) = call_target_fun(ctx.ir, *t) else {
        return None;
    };
    let FunPtr::Native(n) = ctx.code.get(f) else {
        return None;
    };
    if n.lib(ctx.code) != "std" {
        return None;
    }
    let class = native_map_class(n.name(ctx.code).as_ref())?;
    let abstract_ty = n.ty(ctx.code).ret;
    Some((class.to_string(), abstract_ty))
}

/// Folds `Native.hballoc()` etc. into `new hl.types.XMap()`
/// (`IRNativeMapAllocOptimizer`). Slot: fourth in the array slot.
pub fn native_map_alloc_optimizer(ctx: &mut PassCtx) -> bool {
    let mut changed = false;
    let blocks: Vec<StmtId> = reachable_stmts(ctx.ir)
        .into_iter()
        .filter(|&s| matches!(ctx.ir[s], Stmt::Block(_)))
        .collect();
    for b in blocks {
        let list = stmts_of(ctx.ir, b).to_vec();
        for s in list {
            let Stmt::Assign { target, value } = ctx.ir[s] else {
                continue;
            };
            let Some((class_name, abstract_ty)) = map_alloc(ctx, value) else {
                continue;
            };
            if let Expr::Local { local } = ctx.ir[target] {
                ctx.ir.locals[local.0 as usize].flags.set(LocalFlags::NATIVE_MAP);
                ctx.ir
                    .native_map_class
                    .insert(local, class_name.clone().into_boxed_str());
            }
            ctx.ir.exprs[value.0 as usize] = Expr::NativeMapNew {
                abstract_ty,
                class_name: class_name.into_boxed_str(),
            };
            changed = true;
        }
    }
    changed
}

/// Gate: a `Call0` opcode.
pub fn native_map_alloc_optimizer_gate(ctx: &PassCtx) -> bool {
    ctx.has_op(|o| matches!(o, hlbc::opcodes::Opcode::Call0 { .. }))
}

// ---------------------------------------------------------------------------
// IRBytesAllocOptimizer
// ---------------------------------------------------------------------------

/// Folds `Native.alloc_bytes(n)` into `new hl.Bytes(n)`
/// (`IRBytesAllocOptimizer`). Slot: last in the array slot, after
/// `native_map_alloc_optimizer`.
pub fn bytes_alloc_optimizer(ctx: &mut PassCtx) -> bool {
    let mut changed = false;
    let blocks: Vec<StmtId> = reachable_stmts(ctx.ir)
        .into_iter()
        .filter(|&s| matches!(ctx.ir[s], Stmt::Block(_)))
        .collect();
    for b in blocks {
        let list = stmts_of(ctx.ir, b).to_vec();
        for s in list {
            let Stmt::Assign { value, .. } = ctx.ir[s] else {
                continue;
            };
            let Some((_, args)) = native_call(ctx, value, "alloc_bytes", 1) else {
                continue;
            };
            let Expr::Call { target: Some(t2), .. } = ctx.ir[value] else {
                continue;
            };
            let Some(f) = call_target_fun(ctx.ir, t2) else {
                continue;
            };
            let FunPtr::Native(n) = ctx.code.get(f) else {
                continue;
            };
            let bytes_ty = n.ty(ctx.code).ret;
            let size = args[0];
            ctx.ir.exprs[value.0 as usize] = Expr::BytesNew { bytes_ty, size };
            changed = true;
        }
    }
    changed
}

/// Gate: a `Call1` opcode.
pub fn bytes_alloc_optimizer_gate(ctx: &PassCtx) -> bool {
    ctx.has_op(|o| matches!(o, hlbc::opcodes::Opcode::Call1 { .. }))
}

// ---------------------------------------------------------------------------
// IRArrayPatternOptimizer
// ---------------------------------------------------------------------------

/// crashlink `_ALLOC_SHIFTS`.
fn alloc_shift(name: &str) -> Option<u32> {
    match name {
        "allocI32" | "allocF32" => Some(2),
        "allocF64" => Some(3),
        "allocUI16" => Some(1),
        _ => None,
    }
}

/// crashlink `_ALLOC_ELEM_TYPE_NAMES` -> `RefType` lookup (`_get_type_in_code`).
fn alloc_elem_type(ctx: &PassCtx, name: &str) -> Option<RefType> {
    let want = match name {
        "allocI32" => "I32",
        "allocF32" => "F32",
        "allocF64" => "F64",
        "allocUI16" => "U16",
        _ => return None,
    };
    ctx.code
        .types
        .iter()
        .enumerate()
        .find(|(_, t)| type_display_name_at(ctx.code, t) == want)
        .map(|(i, _)| RefType(i))
}

/// `_is_alloc_bytes`: `e` calls a native named `alloc_bytes` (any lib, any
/// arity — crashlink checks only the name).
fn is_alloc_bytes(ctx: &PassCtx, e: ExprId) -> bool {
    native_named_call(ctx, e, "alloc_bytes").is_some()
}

/// `_is_alloc_typed_array`: `e` calls one of HL's typed array alloc helpers.
fn alloc_typed_array(ctx: &PassCtx, e: ExprId) -> Option<&'static str> {
    let Expr::Call { target: Some(t), .. } = &ctx.ir[e] else {
        return None;
    };
    let Some(f) = call_target_fun(ctx.ir, *t) else {
        return None;
    };
    let FunPtr::Fun(_) = ctx.code.get(f) else {
        return None;
    };
    match partial_fun_name(ctx.code, f).as_str() {
        "allocI32" => Some("allocI32"),
        "allocF32" => Some("allocF32"),
        "allocF64" => Some("allocF64"),
        "allocUI16" => Some("allocUI16"),
        _ => None,
    }
}

/// `_is_alloc_array`: `e` calls a native named `alloc_array` (any lib, any
/// arity — crashlink checks only the name).
fn is_alloc_array(ctx: &PassCtx, e: ExprId) -> bool {
    native_named_call(ctx, e, "alloc_array").is_some()
}

/// `_is_arrayobj_anon`: `e` calls an `ArrayObj.hx` anonymous wrapper whose
/// return type names `ArrayObj`/`Array`.
fn is_arrayobj_anon(ctx: &PassCtx, e: ExprId) -> bool {
    let Expr::Call {
        target: Some(t), args, ..
    } = &ctx.ir[e]
    else {
        return false;
    };
    if args.len() != 1 {
        return false;
    }
    let Some(f) = call_target_fun(ctx.ir, *t) else {
        return false;
    };
    let FunPtr::Fun(fun) = ctx.code.get(f) else {
        return false;
    };
    let Some(file) = func_file(ctx.code, fun) else {
        return false;
    };
    if !file.contains("ArrayObj.hx") {
        return false;
    }
    let ret = fun.ty(ctx.code).ret;
    let name = type_display_name(ctx.code, ret);
    name.contains("ArrayObj") || name.contains("Array")
}

/// `_is_arraydyn_alloc`: `e` calls `ArrayDyn.alloc`.
fn is_arraydyn_alloc(ctx: &PassCtx, e: ExprId) -> bool {
    let Expr::Call {
        target: Some(t), ..
    } = &ctx.ir[e]
    else {
        return false;
    };
    let Some(f) = call_target_fun(ctx.ir, *t) else {
        return false;
    };
    let FunPtr::Fun(_) = ctx.code.get(f) else {
        return false;
    };
    let full = full_func_name(ctx.code, f);
    let name = if full.is_empty() || full == "<none>" {
        partial_fun_name(ctx.code, f)
    } else {
        full
    };
    name.ends_with("ArrayDyn.alloc")
}

// -- _rewrite_direct_bytes_accesses -----------------------------------------

/// Rewrite `arr.bytes[idx << n]` on a typed array to `arr[idx]`, in place.
/// Nested blocks are left to their own visit.
fn rewrite_direct_bytes_accesses(ctx: &mut PassCtx, s: StmtId) {
    let mut roots = Vec::new();
    let mut i = 0;
    while let Some(e) = stmt_expr(&ctx.ir[s], i) {
        roots.push(e);
        i += 1;
    }
    for root in roots {
        rewrite_bytes_in_expr(ctx, root);
    }
}

fn rewrite_bytes_in_expr(ctx: &mut PassCtx, e: ExprId) {
    let mut i = 0;
    while let Some(c) = expr_child(&ctx.ir[e], i) {
        rewrite_bytes_in_expr(ctx, c);
        i += 1;
    }
    let Expr::ArrayAccess {
        array,
        index,
        elem_ty,
        bytes_kind: _,
    } = ctx.ir[e]
    else {
        return;
    };
    let Expr::Field { target, name, .. } = &ctx.ir[array] else {
        return;
    };
    if &**name != "bytes" {
        return;
    }
    let target = *target;
    // `this.bytes` stays a field access.
    if matches!(ctx.ir[target], Expr::Local { local } if &*ctx.ir[local].name == "this") {
        return;
    }
    if !is_array_bytes(ctx, target) {
        return;
    }
    let Expr::Arithmetic {
        op: ArithOp::Shl,
        left,
        ..
    } = ctx.ir[index]
    else {
        return;
    };
    ctx.ir.exprs[e.0 as usize] = Expr::ArrayAccess {
        array: target,
        index: left,
        elem_ty,
        bytes_kind: None,
    };
}

// -- _try_eliminate_bytes_temp ------------------------------------------------

/// `_contains_local` by name: `node` still references a local named `name`.
fn stmt_has_local_name(ir: &Ir, s: StmtId, name: &str, seen: &mut HashSet<StmtId>) -> bool {
    if !seen.insert(s) {
        return false;
    }
    let mut i = 0;
    while let Some(e) = stmt_expr(&ir[s], i) {
        if expr_has_local_name(ir, e, name, &mut HashSet::new()) {
            return true;
        }
        i += 1;
    }
    match &ir[s] {
        Stmt::ForEach { elem, .. } | Stmt::IntRange { elem, .. } if &*ir[*elem].name == name => {
            return true;
        }
        Stmt::TryCatch {
            catch_local,
            extra_catches,
            ..
        } => {
            if catch_local.is_some_and(|l| &*ir[l].name == name)
                || extra_catches.iter().any(|(l, _)| &*ir[*l].name == name)
            {
                return true;
            }
        }
        _ => {}
    }
    ir.child_stmts(s)
        .iter()
        .any(|&k| stmt_has_local_name(ir, k, name, seen))
}

fn expr_has_local_name(ir: &Ir, e: ExprId, name: &str, seen: &mut HashSet<ExprId>) -> bool {
    if !seen.insert(e) {
        return false;
    }
    if matches!(&ir[e], Expr::Local { local } if &*ir[*local].name == name) {
        return true;
    }
    let mut i = 0;
    while let Some(c) = expr_child(&ir[e], i) {
        if expr_has_local_name(ir, c, name, seen) {
            return true;
        }
        i += 1;
    }
    false
}

/// `_find_temp_accesses` + `_replace_temp_accesses`: rewrite every
/// `temp[idx << n]` / `temp[idxTemp]` read under `s` (including nested
/// blocks, like crashlink's `get_children` walk) to `arr[idx]`.
/// Returns whether anything was rewritten.
fn rewrite_temp_accesses(
    ctx: &mut PassCtx,
    s: StmtId,
    temp_name: &str,
    arr_expr: ExprId,
    idx_temp_map: &HashMap<String, ExprId>,
) -> bool {
    let mut found = false;
    let mut roots = Vec::new();
    let mut i = 0;
    while let Some(e) = stmt_expr(&ctx.ir[s], i) {
        roots.push(e);
        i += 1;
    }
    for root in roots {
        let mut pairs = Vec::new();
        find_temp_accesses_expr(ctx, root, temp_name, arr_expr, idx_temp_map, &mut pairs);
        for (old, new) in pairs {
            replace_expr_in_stmt(ctx, s, old, new);
            found = true;
        }
    }
    for k in ctx.ir.child_stmts(s) {
        if rewrite_temp_accesses(ctx, k, temp_name, arr_expr, idx_temp_map) {
            found = true;
        }
    }
    found
}

/// `_find_temp_accesses` on one expression tree: `(access ExprId,
/// replacement ExprId)` pairs for `temp[idx << n]` or `temp[idxTemp]` reads.
fn find_temp_accesses_expr(
    ctx: &mut PassCtx,
    e: ExprId,
    temp_name: &str,
    arr_expr: ExprId,
    idx_temp_map: &HashMap<String, ExprId>,
    out: &mut Vec<(ExprId, ExprId)>,
) {
    if let Expr::ArrayAccess { array, index, .. } = ctx.ir[e] {
        let is_temp =
            matches!(&ctx.ir[array], Expr::Local { local } if &*ctx.ir[*local].name == temp_name);
        if is_temp {
            let mut replacement_index = None;
            match ctx.ir[index] {
                Expr::Arithmetic {
                    op: ArithOp::Shl,
                    left,
                    right,
                    ..
                } => {
                    if matches!(ctx.ir[right], Expr::Const { .. }) {
                        replacement_index = Some(left);
                    }
                }
                Expr::Local { local } => {
                    let lname = ctx.ir[local].name.to_string();
                    if let Some(&idx_expr) = idx_temp_map.get(&lname) {
                        replacement_index = Some(idx_expr);
                    }
                }
                _ => {}
            }
            if let Some(new_index) = replacement_index {
                let new_array = clone_expr(ctx.ir, arr_expr);
                let new_access = ctx.ir.push_expr(Expr::ArrayAccess {
                    array: new_array,
                    index: new_index,
                    elem_ty: None,
                    bytes_kind: None,
                });
                out.push((e, new_access));
            }
        }
    }
    let mut i = 0;
    while let Some(c) = expr_child(&ctx.ir[e], i) {
        find_temp_accesses_expr(ctx, c, temp_name, arr_expr, idx_temp_map, out);
        i += 1;
    }
}

/// Replace expression `old` inside statement `s` with `new`, anywhere in its
/// expression trees. Returns whether it was found.
fn replace_expr_in_stmt(ctx: &mut PassCtx, s: StmtId, old: ExprId, new: ExprId) -> bool {
    let mut i = 0;
    loop {
        let root = {
            let Some(slot) = stmt_expr_mut(&mut ctx.ir.stmts[s.0 as usize], i) else {
                break;
            };
            *slot
        };
        if replace_expr_in_tree(ctx, root, old, new) {
            return true;
        }
        i += 1;
    }
    false
}

/// Returns true if `old` was found (and replaced by the caller's slot logic).
fn replace_expr_in_tree(ctx: &mut PassCtx, e: ExprId, old: ExprId, new: ExprId) -> bool {
    let mut i = 0;
    loop {
        let child = {
            let node = &mut ctx.ir.exprs[e.0 as usize];
            expr_child_mut(node, i).copied()
        };
        let Some(c) = child else { break };
        if c == old {
            if let Some(slot) = expr_child_mut(&mut ctx.ir.exprs[e.0 as usize], i) {
                *slot = new;
            }
            return true;
        }
        if replace_expr_in_tree(ctx, c, old, new) {
            return true;
        }
        i += 1;
    }
    false
}

/// `_try_eliminate_bytes_temp`: `temp = expr.bytes` followed by uses of
/// `temp[idx << n]` rewritten to `expr[idx]`. Returns the new statement list.
fn try_eliminate_bytes_temp(
    ctx: &mut PassCtx,
    stmts: &[StmtId],
    start: usize,
) -> Option<Vec<StmtId>> {
    if start >= stmts.len() {
        return None;
    }
    let s0 = stmts[start];
    let Stmt::Assign { target, value } = ctx.ir[s0] else {
        return None;
    };
    let Some(temp) = as_local(ctx.ir, target) else {
        return None;
    };
    let Expr::Field { target: arr_target, name, .. } = &ctx.ir[value] else {
        return None;
    };
    if &**name != "bytes" {
        return None;
    }
    let mut arr_expr = *arr_target;
    // A String has no element access.
    let arr_ty = ctx.ty(arr_expr);
    if type_display_name(ctx.code, arr_ty) == "String" {
        return None;
    }
    // `this.bytes` collapses to `this.bytes[i]`, not `this[i]`.
    if matches!(ctx.ir[arr_expr], Expr::Local { local } if &*ctx.ir[local].name == "this") {
        arr_expr = value;
    }
    let temp_name = ctx.ir[temp].name.to_string();

    // Scan forward, rewriting every use.
    let mut idx_temp_map: HashMap<String, ExprId> = HashMap::new();
    let mut found_any = false;
    let mut end = stmts.len();
    let mut redefined_at: Option<usize> = None;
    for j in start + 1..stmts.len() {
        let use_stmt = stmts[j];
        // Track `idxTmp = idx << n` temps.
        if let Stmt::Assign { target: t, value: v } = ctx.ir[use_stmt] {
            if let Some(idx_tmp_local) = as_local(ctx.ir, t) {
                if let Expr::Arithmetic {
                    op: ArithOp::Shl,
                    left,
                    right,
                    ..
                } = ctx.ir[v]
                {
                    if matches!(ctx.ir[right], Expr::Const { .. }) {
                        idx_temp_map.insert(ctx.ir[idx_tmp_local].name.to_string(), left);
                    }
                }
            }
        }
        if rewrite_temp_accesses(ctx, use_stmt, &temp_name, arr_expr, &idx_temp_map) {
            // `new_use.adopt(stmt)` — the dropped def's provenance moves here.
            inherit_src(ctx.ir, use_stmt, s0);
            found_any = true;
        }
        // A top-level reassignment of `temp` ends its lifetime
        // (`use.target.name == temp.name`, IRLocal name equality).
        if let Stmt::Assign { target: t, .. } = ctx.ir[use_stmt] {
            if local_name(ctx.ir, t) == Some(temp_name.as_str()) {
                end = j + 1;
                redefined_at = Some(j);
                break;
            }
        }
    }
    if !found_any {
        return None;
    }
    // Every remaining reference to `temp` must have been rewritten.
    for j in start + 1..end {
        let checked = stmts[j];
        if Some(j) == redefined_at {
            // Check only the RHS (the write target is a write).
            if let Stmt::Assign { value, .. } = ctx.ir[checked] {
                if expr_has_local_name(ctx.ir, value, &temp_name, &mut HashSet::new()) {
                    return None;
                }
                continue;
            }
        }
        if stmt_has_local_name(ctx.ir, checked, &temp_name, &mut HashSet::new()) {
            return None;
        }
    }
    // Drop the definition statement.
    let mut out: Vec<StmtId> = Vec::with_capacity(stmts.len() - 1);
    out.extend_from_slice(&stmts[..start]);
    out.extend_from_slice(&stmts[start + 1..]);
    Some(out)
}

// -- _try_array_access ---------------------------------------------------------

/// `_array_from_length_expr`: resolve `arr.length` or a temp holding it.
/// Returns `(array_expr, length_assign_idx)`.
fn array_from_length_expr(
    ctx: &PassCtx,
    stmts: &[StmtId],
    start: usize,
    expr: ExprId,
) -> Option<(ExprId, usize)> {
    if let Expr::Field { target, name, .. } = &ctx.ir[expr] {
        if &**name == "length" {
            let target = *target;
            if matches!(ctx.ir[target], Expr::Local { .. }) {
                return Some((target, start));
            }
            // `this.field.length`: the array is the field access itself.
            if matches!(ctx.ir[target], Expr::Field { .. }) {
                return Some((target, start));
            }
        }
    }
    let Some(local) = as_local(ctx.ir, expr) else {
        return None;
    };
    // Look back up to 4 statements for `temp_reg = arr.length`.
    for j in (0..start).rev().take(4) {
        let prev = stmts[j];
        let Stmt::Assign { target: t, value: v } = ctx.ir[prev] else {
            continue;
        };
        let Some(tl) = as_local(ctx.ir, t) else {
            continue;
        };
        if !same_register(ctx.ir, tl, local) {
            continue;
        }
        if let Expr::Field { target: arr_t, name, .. } = &ctx.ir[v] {
            if &**name == "length" {
                return Some((*arr_t, j));
            }
        }
    }
    None
}

/// `_recover_constant_index`: find a `temp = const` before `start`.
fn recover_constant_index(
    ctx: &PassCtx,
    stmts: &[StmtId],
    start: usize,
    idx_local: LocalId,
    access_index: ExprId,
    value_local: LocalId,
) -> Option<i64> {
    let mut candidates: Vec<LocalId> = vec![idx_local, value_local];
    if let Expr::Arithmetic { left, .. } = ctx.ir[access_index] {
        if let Some(l) = as_local(ctx.ir, left) {
            candidates.push(l);
        }
    }
    for cand in candidates {
        if let Some(v) = const_loaded_for_local(ctx, stmts, start, cand) {
            return Some(v);
        }
    }
    None
}

/// `_const_loaded_for_local`: scan back up to 4 statements for `local = const`.
fn const_loaded_for_local(
    ctx: &PassCtx,
    stmts: &[StmtId],
    start: usize,
    local: LocalId,
) -> Option<i64> {
    for j in (0..start).rev().take(4) {
        let prev = stmts[j];
        let Stmt::Assign { target: t, value: v } = ctx.ir[prev] else {
            continue;
        };
        let Some(tl) = as_local(ctx.ir, t) else {
            continue;
        };
        if !same_register(ctx.ir, tl, local) {
            continue;
        }
        return int_const_value(ctx.ir, v);
    }
    None
}

/// `_try_array_access`: `if (idx >= arr.length) x = 0 else x = arr.bytes[idx<<2]`
/// -> `x = arr[idx]`. Returns `(new_assign, consumed=1, preceding_to_pop)`.
fn try_array_access(
    ctx: &mut PassCtx,
    stmts: &[StmtId],
    start: usize,
) -> Option<(StmtId, usize, usize)> {
    if start >= stmts.len() {
        return None;
    }
    let s = stmts[start];
    let Stmt::Conditional {
        cond,
        then_blk,
        else_blk,
    } = ctx.ir[s]
    else {
        return None;
    };
    let Expr::Bool { op, left, right, .. } = ctx.ir[cond] else {
        return None;
    };
    let (idx_expr, length_expr) = match op {
        BoolOp::Gte | BoolOp::UGte => (left?, right?),
        BoolOp::Lte => (right?, left?),
        _ => return None,
    };

    let mut const_idx: Option<i64> = int_const_value(ctx.ir, idx_expr);
    let idx_var: Option<LocalId> = as_local(ctx.ir, idx_expr);
    if const_idx.is_none() && idx_var.is_none() {
        return None;
    }

    let (arr_expr, length_assign_idx) = array_from_length_expr(ctx, stmts, start, length_expr)?;

    let then_list = stmts_of(ctx.ir, then_blk);
    let else_list = stmts_of(ctx.ir, else_blk);
    if then_list.len() != 1 || else_list.is_empty() {
        return None;
    }
    let then_assign = then_list[0];
    let else_assign = *else_list.last()?;
    let (Stmt::Assign { target: tt, value: tv }, Stmt::Assign { target: et, value: ev }) =
        (&ctx.ir[then_assign], &ctx.ir[else_assign])
    else {
        return None;
    };
    let (tt, tv, et, ev) = (*tt, *tv, *et, *ev);
    // then branch: `value = 0`.
    if !is_int_const(ctx.ir, tv, 0) {
        return None;
    }
    // Both branches assign the same local.
    let Some(value_local) = as_local(ctx.ir, tt) else {
        return None;
    };
    if !target_is_local(ctx.ir, et, value_local) {
        return None;
    }
    // else branch: `value = arr.bytes[idx << n]` or `value = temp[idx << n]`.
    let Expr::ArrayAccess { array, index, .. } = ctx.ir[ev] else {
        return None;
    };
    match &ctx.ir[array] {
        Expr::Field { target: arr_t, name, .. } => {
            if else_list.len() != 1 {
                return None;
            }
            if &**name != "bytes" || !expr_eq(ctx.ir, *arr_t, arr_expr, true) {
                return None;
            }
        }
        Expr::Local { local: bytes_local } => {
            if else_list.len() != 2 {
                return None;
            }
            // `t = arr.bytes` must be the second-to-last else statement.
            let bytes_load = else_list[else_list.len() - 2];
            let bytes_local = *bytes_local;
            let ok = matches!(&ctx.ir[bytes_load], Stmt::Assign { target: bt, value: bv }
                if target_is_local(ctx.ir, *bt, bytes_local)
                    && matches!(&ctx.ir[*bv], Expr::Field { target: ft, name: fn_, .. }
                        if &**fn_ == "bytes" && expr_eq(ctx.ir, *ft, arr_expr, true)));
            if !ok {
                return None;
            }
            // The bytes temp must be dead after the guard.
            for &s2 in &stmts[start + 1..] {
                if let Some((l, v)) = assign_local_target(ctx.ir, s2) {
                    if l == bytes_local {
                        if expr_mentions(ctx.ir, v, bytes_local) {
                            return None;
                        }
                        break;
                    }
                }
                if stmt_mentions(ctx.ir, s2, bytes_local) {
                    return None;
                }
            }
        }
        _ => return None,
    }
    // index must be `something << const` (any const; the shift is dropped).
    let Expr::Arithmetic {
        op: ArithOp::Shl,
        right: idx_right,
        ..
    } = ctx.ir[index]
    else {
        return None;
    };
    if !matches!(ctx.ir[idx_right], Expr::Const { .. }) {
        return None;
    }

    if const_idx.is_none() {
        const_idx = recover_constant_index(ctx, stmts, start, idx_var?, index, value_local);
        // A user-named index variable stays a variable index unless it is the
        // same register as the destination (compiler scratch reuse).
        if const_idx.is_some()
            && idx_var.is_some()
            && !is_temp(ctx.ir, idx_var.unwrap())
            && !same_register(ctx.ir, idx_var.unwrap(), value_local)
        {
            const_idx = None;
        }
    }

    let index_expr = if let Some(ci) = const_idx {
        ctx.ir.push_expr(Expr::Const {
            value: Const::Int(ci as i32),
        })
    } else {
        idx_expr
    };

    let new_access = ctx.ir.push_expr(Expr::ArrayAccess {
        array: arr_expr,
        index: index_expr,
        elem_ty: None,
        bytes_kind: None,
    });
    let new_assign = push_assign(ctx.ir, tt, new_access);
    // `new_assign.adopt(*stmts[first_consumed : start + 1])`
    adopt_all(ctx.ir, new_assign, &stmts[length_assign_idx..=start]);
    let preceding_to_pop = start - length_assign_idx;
    Some((new_assign, 1, preceding_to_pop))
}

// -- _try_array_dyn_literal ----------------------------------------------------

/// `_occurrences`: how many times `local` appears in the function.
fn occurrences(ctx: &PassCtx, local: LocalId) -> u32 {
    let mut n = 0u32;
    for s in reachable_stmts(ctx.ir) {
        n += stmt_mentions_deep(ctx.ir, s, local);
    }
    n
}

/// `_try_array_dyn_literal`: `target = ArrayDyn.alloc([...], true)` ->
/// `target = [...]`.
fn try_array_dyn_literal(
    ctx: &mut PassCtx,
    stmts: &[StmtId],
    start: usize,
) -> Option<(StmtId, usize)> {
    if start >= stmts.len() {
        return None;
    }
    let mut s = stmts[start];
    let mut held: Option<StmtId> = None;
    if let Stmt::Assign { target: ht, value: hv } = ctx.ir[s] {
        if as_local(ctx.ir, ht).is_some()
            && matches!(ctx.ir[hv], Expr::ArrayLiteral { .. })
            && start + 1 < stmts.len()
        {
            held = Some(s);
            s = stmts[start + 1];
        }
    }
    // (held may hold a non-empty literal; crashlink only requires the
    // alloc's first arg to be that same local.)
    let Stmt::Assign { target, value } = ctx.ir[s] else {
        return None;
    };
    if !is_arraydyn_alloc(ctx, value) {
        return None;
    }
    let Expr::Call { args, .. } = &ctx.ir[value] else {
        return None;
    };
    if args.len() != 2 {
        return None;
    }
    let (first_arg, second_arg) = (args[0], args[1]);
    let mut first_arg = first_arg;
    if let Some(h) = held {
        let Stmt::Assign { target: ht, value: hv } = ctx.ir[h] else {
            return None;
        };
        let Some(temp_local) = as_local(ctx.ir, ht) else {
            return None;
        };
        // `first_arg is temp` and temp occurs exactly twice (def + this read).
        if !target_is_local(ctx.ir, first_arg, temp_local) || occurrences(ctx, temp_local) != 2 {
            return None;
        }
        first_arg = hv;
    }
    if !matches!(ctx.ir[first_arg], Expr::ArrayLiteral { .. }) {
        return None;
    }
    // second_arg must be `true`.
    let mut true_ok = false;
    match ctx.ir[second_arg] {
        Expr::Const {
            value: Const::Bool(true),
        } => true_ok = true,
        Expr::Ref { target: rt } | Expr::RefNew { target: rt } => {
            if matches!(ctx.ir[rt], Expr::Const { value: Const::Bool(true) }) {
                true_ok = true;
            } else if matches!(ctx.ir[rt], Expr::Local { .. }) {
                // `RefNew(local)` where local was assigned `true` earlier.
                let ref_local = as_local(ctx.ir, rt).unwrap();
                for j in (0..start).rev() {
                    let prior = stmts[j];
                    if let Some((l, v)) = assign_local_target(ctx.ir, prior) {
                        if l == ref_local {
                            true_ok = matches!(ctx.ir[v], Expr::Const { value: Const::Bool(true) });
                            break;
                        }
                    }
                }
            }
        }
        _ => {}
    }
    if !true_ok {
        return None;
    }
    let new_assign = push_assign(ctx.ir, target, first_arg);
    // `.adopt(held, s)` — held first, then the alloc statement.
    if let Some(h) = held {
        adopt_all(ctx.ir, new_assign, &[h, s]);
        Some((new_assign, 2))
    } else {
        adopt_all(ctx.ir, new_assign, &[s]);
        Some((new_assign, 1))
    }
}

// -- _try_empty_array_dyn -------------------------------------------------------

/// `_is_empty_alloc_array`: `alloc_array(null-or-type, 0)`.
fn is_empty_alloc_array(
    ctx: &PassCtx,
    stmts: &[StmtId],
    end: usize,
    e: ExprId,
) -> bool {
    let e = if let Some(l) = as_local(ctx.ir, e) {
        def_before(ctx.ir, stmts, end, l).unwrap_or(e)
    } else {
        e
    };
    let Some((_, args)) = native_call(ctx, e, "alloc_array", 2) else {
        return false;
    };
    let (type_arg, size_arg) = (args[0], args[1]);
    let size_arg = if let Some(l) = as_local(ctx.ir, size_arg) {
        def_before(ctx.ir, stmts, end, l).unwrap_or(size_arg)
    } else {
        size_arg
    };
    if !is_int_const(ctx.ir, size_arg, 0) {
        return false;
    }
    let type_arg = if let Some(l) = as_local(ctx.ir, type_arg) {
        def_before(ctx.ir, stmts, end, l).unwrap_or(type_arg)
    } else {
        type_arg
    };
    matches!(
        &ctx.ir[type_arg],
        Expr::Const {
            value: Const::Null | Const::Type(..)
        }
    )
}

/// `_is_empty_arrayobj_anon`: `ArrayObj.anon(alloc_array(null, 0))`.
fn is_empty_arrayobj_anon(ctx: &PassCtx, stmts: &[StmtId], start: usize, e: ExprId) -> bool {
    if !is_arrayobj_anon(ctx, e) {
        return false;
    }
    let Expr::Call { args, .. } = &ctx.ir[e] else {
        return false;
    };
    if args.len() != 1 {
        return false;
    }
    is_empty_alloc_array(ctx, stmts, start, args[0])
}

/// `_try_empty_array_dyn`: `temp = []` or `temp = ArrayObj.anon(alloc_array(null,0))`
/// then `target = ArrayDyn.alloc(temp, true)` -> `target = []`.
/// Returns `(new_assign, consumed, preceding_to_pop)`.
fn try_empty_array_dyn(
    ctx: &mut PassCtx,
    stmts: &[StmtId],
    start: usize,
) -> Option<(StmtId, usize, usize)> {
    if start + 1 >= stmts.len() {
        return None;
    }
    let s0 = stmts[start];
    let Stmt::Assign { target, value: s0_expr } = ctx.ir[s0] else {
        return None;
    };
    let Some(temp) = as_local(ctx.ir, target) else {
        return None;
    };
    let s0_is_empty_literal = matches!(
        &ctx.ir[s0_expr],
        Expr::ArrayLiteral { elements, .. } if elements.is_empty()
    );
    if !(s0_is_empty_literal || is_empty_arrayobj_anon(ctx, stmts, start, s0_expr)) {
        return None;
    }
    let mut preceding_to_pop = 0usize;
    if let Expr::Call { args, .. } = &ctx.ir[s0_expr] {
        let backing_arg = args[0];
        if let Some(backing_local) = as_local(ctx.ir, backing_arg) {
            if start == 0 {
                return None;
            }
            let allocation = stmts[start - 1];
            let ok = matches!(ctx.ir[allocation], Stmt::Assign { target: at, value: av }
                if target_is_local(ctx.ir, at, backing_local)
                    && is_empty_alloc_array(ctx, stmts, start - 1, av));
            if !ok {
                return None;
            }
            // `backing` must not be used after `start`.
            for &later in &stmts[start + 1..] {
                if stmt_mentions(ctx.ir, later, backing_local) {
                    return None;
                }
            }
            preceding_to_pop = 1;
        }
    }
    // Scan forward for the `ArrayDyn.alloc` call (up to 3 statements).
    let mut alloc_idx: Option<usize> = None;
    let mut ref_defs: HashMap<LocalId, ExprId> = HashMap::new();
    let mut boilerplate_locals: HashSet<LocalId> = HashSet::new();
    for j in start + 1..stmts.len().min(start + 4) {
        let s = stmts[j];
        let Stmt::Assign { target: t, value: v } = ctx.ir[s] else {
            break;
        };
        let Some(tl) = as_local(ctx.ir, t) else {
            break;
        };
        match ctx.ir[v] {
            Expr::Const {
                value: Const::Bool(_),
            } => {
                ref_defs.insert(tl, v);
                boilerplate_locals.insert(tl);
                continue;
            }
            Expr::RefNew { .. } => {
                ref_defs.insert(tl, v);
                boilerplate_locals.insert(tl);
                continue;
            }
            _ => {}
        }
        if is_arraydyn_alloc(ctx, v) {
            alloc_idx = Some(j);
        }
        break;
    }
    let alloc_idx = alloc_idx?;
    let s1 = stmts[alloc_idx];
    let Stmt::Assign { target: s1_target, value: call } = ctx.ir[s1] else {
        return None;
    };
    let Expr::Call { args, .. } = &ctx.ir[call] else {
        return None;
    };
    if args.len() != 2 {
        return None;
    }
    let (first_arg, mut second_arg) = (args[0], args[1]);
    if let Some(l) = as_local(ctx.ir, second_arg) {
        if let Some(&def) = ref_defs.get(&l) {
            second_arg = def;
        }
    }
    if !target_is_local(ctx.ir, first_arg, temp) {
        return None;
    }
    // second_arg must be `true`.
    let mut true_ok = false;
    match ctx.ir[second_arg] {
        Expr::Const {
            value: Const::Bool(true),
        } => true_ok = true,
        Expr::Ref { target: rt } | Expr::RefNew { target: rt } => {
            if matches!(ctx.ir[rt], Expr::Const { value: Const::Bool(true) }) {
                true_ok = true;
            } else if matches!(ctx.ir[rt], Expr::Local { .. }) {
                let ref_local = as_local(ctx.ir, rt).unwrap();
                for j in (0..alloc_idx).rev() {
                    let prior = stmts[j];
                    if let Some((l, v)) = assign_local_target(ctx.ir, prior) {
                        if l == ref_local {
                            true_ok = matches!(ctx.ir[v], Expr::Const { value: Const::Bool(true) });
                            break;
                        }
                    }
                }
            }
        }
        _ => {}
    }
    if !true_ok {
        return None;
    }
    // `temp` and boilerplate locals must not be used later.
    for &later in &stmts[alloc_idx + 1..] {
        if stmt_mentions(ctx.ir, later, temp) {
            return None;
        }
        for &bl in &boilerplate_locals {
            if stmt_mentions(ctx.ir, later, bl) {
                return None;
            }
        }
    }
    let container_ty = Some(ctx.ty(s1_target));
    let lit = ctx.ir.push_expr(Expr::ArrayLiteral {
        elements: Vec::new(),
        container_ty,
        recovered_elem: None,
    });
    let new_assign = push_assign(ctx.ir, s1_target, lit);
    let consumed = alloc_idx - start + 1;
    let adopt_from = start - preceding_to_pop;
    adopt_all(ctx.ir, new_assign, &stmts[adopt_from..=alloc_idx]);
    Some((new_assign, consumed, preceding_to_pop))
}

// -- _try_write_bounds_guard ----------------------------------------------------

/// The debug name of the local `e` denotes, if any (crashlink `.name`).
fn local_name<'a>(ir: &'a Ir, e: ExprId) -> Option<&'a str> {
    match ir[e] {
        Expr::Local { local } => Some(&ir[local].name),
        _ => None,
    }
}

/// crashlink `IRLocal.__eq__`: same name and resolved type.
fn local_eq(ir: &Ir, a: ExprId, b: ExprId) -> bool {
    match (&ir[a], &ir[b]) {
        (Expr::Local { local: x }, Expr::Local { local: y }) => {
            ir[*x].name == ir[*y].name && ir[*x].ty == ir[*y].ty
        }
        _ => false,
    }
}

/// `_array_var_from_length_expr`: `arr` if `expr` is `arr.length`.
fn array_var_from_length_expr(ctx: &PassCtx, e: ExprId) -> Option<ExprId> {
    if let Expr::Field { target, name, .. } = &ctx.ir[e] {
        if &**name == "length" && matches!(ctx.ir[*target], Expr::Local { .. }) {
            return Some(*target);
        }
    }
    None
}

/// `_try_write_bounds_guard`: drop `if (C >= a.length) a.__expand(C)` before
/// an array write. Returns `1` if the guard was dropped.
fn try_write_bounds_guard(ctx: &mut PassCtx, stmts: &[StmtId], start: usize) -> Option<usize> {
    if start + 1 >= stmts.len() {
        return None;
    }
    let s = stmts[start];
    let Stmt::Conditional {
        cond,
        then_blk,
        else_blk,
        ..
    } = ctx.ir[s]
    else {
        return None;
    };
    let Expr::Bool { op, left, right, .. } = ctx.ir[cond] else {
        return None;
    };
    let (idx_expr, length_expr) = match op {
        BoolOp::Gte => (left?, right?),
        BoolOp::Lte => (right?, left?),
        _ => return None,
    };
    let arr_expr = array_var_from_length_expr(ctx, length_expr)?;
    let arr_name = local_name(ctx.ir, arr_expr)?;

    let then_list = stmts_of(ctx.ir, then_blk);
    let else_list = stmts_of(ctx.ir, else_blk);
    if then_list.len() != 1 || !else_list.is_empty() {
        return None;
    }
    let call_stmt = then_list[0];
    let Stmt::Expr { expr: call_expr } = ctx.ir[call_stmt] else {
        return None;
    };
    let Expr::Call {
        target: Some(ct),
        args,
        ..
    } = &ctx.ir[call_expr]
    else {
        return None;
    };
    let Some(f) = call_target_fun(ctx.ir, *ct) else {
        return None;
    };
    if partial_fun_name(ctx.code, f) != "__expand" {
        return None;
    }
    if args.len() != 2 {
        return None;
    }
    // `__expand` on `this` is the impl's own body — keep it.
    if local_name(ctx.ir, args[0]) == Some("this") {
        return None;
    }
    // `call_stmt.args[0] != arr_var`: IRLocal name+type equality.
    if !local_eq(ctx.ir, args[0], arr_expr) {
        return None;
    }
    // `_expr_eq(args[1], idx_expr)`: consts compare by value.
    if !expr_eq(ctx.ir, args[1], idx_expr, true) {
        return None;
    }

    let mut pos = start + 1;
    let mut bytes_temp_name: Option<String> = None;
    if pos < stmts.len() {
        let s2 = stmts[pos];
        if let Stmt::Assign { target: t, value: v } = ctx.ir[s2] {
            if let Some(_tl) = as_local(ctx.ir, t) {
                if let Expr::Field { target: ft, name, .. } = &ctx.ir[v] {
                    if &**name == "bytes"
                        && local_name(ctx.ir, *ft).is_some_and(|n| n == arr_name)
                    {
                        bytes_temp_name = Some(ctx.ir[_tl].name.to_string());
                        pos += 1;
                    }
                }
            }
        }
    }
    // Skip a bounded run of dead const->same-name-local stores.
    while pos < stmts.len() && pos + 1 < stmts.len() {
        let cur = stmts[pos];
        let nxt = stmts[pos + 1];
        let ok = match (&ctx.ir[cur], &ctx.ir[nxt]) {
            (
                Stmt::Assign { target: ct, value: cv },
                Stmt::Assign { target: nt, .. },
            ) => {
                matches!(&ctx.ir[*cv], Expr::Const { .. })
                    && local_name(ctx.ir, *ct).is_some()
                    && local_name(ctx.ir, *nt) == local_name(ctx.ir, *ct)
            }
            _ => false,
        };
        if ok {
            pos += 1;
        } else {
            break;
        }
    }
    // `idx << n` may be hoisted into a temp.
    let mut idx_temp_expr: Option<ExprId> = None;
    if pos < stmts.len() {
        let s3 = stmts[pos];
        if let Stmt::Assign { target: t, value: v } = ctx.ir[s3] {
            if let Some(_tl) = as_local(ctx.ir, t) {
                if let Expr::Arithmetic {
                    op: ArithOp::Shl,
                    left,
                    right,
                    ..
                } = ctx.ir[v]
                {
                    if expr_eq(ctx.ir, left, idx_expr, true)
                        && matches!(ctx.ir[right], Expr::Const { .. })
                    {
                        idx_temp_expr = Some(t);
                        pos += 1;
                    }
                }
            }
        }
    }
    if pos >= stmts.len() {
        return None;
    }
    let next_stmt = stmts[pos];
    let Stmt::Assign { target: access_target, .. } = ctx.ir[next_stmt] else {
        return None;
    };
    let Expr::ArrayAccess { array, index, .. } = ctx.ir[access_target] else {
        return None;
    };
    // High-level store: `a[idx]` (name equality, like crashlink).
    if let Some(aname) = local_name(ctx.ir, array) {
        if aname == arr_name {
            if !expr_eq(ctx.ir, index, idx_expr, true) {
                return None;
            }
        } else if let Some(bname) = &bytes_temp_name {
            if aname != bname {
                return None;
            }
            // `tmp[idx << n]` or `tmp[idxTemp]`.
            let ok = if let Some(ite) = idx_temp_expr {
                expr_eq(ctx.ir, index, ite, true)
            } else {
                matches!(ctx.ir[index], Expr::Arithmetic { op: ArithOp::Shl, left, right, .. }
                    if expr_eq(ctx.ir, left, idx_expr, true)
                        && matches!(ctx.ir[right], Expr::Const { .. }))
            };
            if !ok {
                return None;
            }
        } else {
            return None;
        }
    } else if let Expr::Field { target: ft, name, .. } = &ctx.ir[array] {
        // Low-level store: `a.bytes[idx << n]`.
        if &**name != "bytes" {
            return None;
        }
        if local_name(ctx.ir, *ft) != Some(arr_name) {
            return None;
        }
        let Expr::Arithmetic {
            op: ArithOp::Shl,
            left,
            right,
            ..
        } = ctx.ir[index]
        else {
            return None;
        };
        if !expr_eq(ctx.ir, left, idx_expr, true)
            || !matches!(ctx.ir[right], Expr::Const { .. })
        {
            return None;
        }
    } else {
        return None;
    }
    Some(1)
}

// -- _try_array_obj_literal -------------------------------------------------------

/// `_rewrap_casts`: `value` under the casts that box `stored`.
fn rewrap_casts(ctx: &mut PassCtx, stored: ExprId, value: ExprId) -> ExprId {
    let Expr::Cast {
        target_ty,
        untyped,
        unsafe_,
        expr,
    } = ctx.ir[stored]
    else {
        return value;
    };
    let inner = rewrap_casts(ctx, expr, value);
    ctx.ir.push_expr(Expr::Cast {
        target_ty,
        expr: inner,
        untyped,
        unsafe_,
    })
}

/// `_find_anon_call`: find an `ArrayObj.anon(arr_local)` call inside `node`.
fn find_anon_call(ctx: &PassCtx, s: StmtId, arr_local: LocalId) -> Option<ExprId> {
    let mut roots = Vec::new();
    let mut i = 0;
    while let Some(e) = stmt_expr(&ctx.ir[s], i) {
        roots.push(e);
        i += 1;
    }
    for root in roots {
        if let Some(found) = find_anon_call_expr(ctx, root, arr_local) {
            return Some(found);
        }
    }
    None
}

fn find_anon_call_expr(ctx: &PassCtx, e: ExprId, arr_local: LocalId) -> Option<ExprId> {
    if is_arrayobj_anon(ctx, e) {
        if let Expr::Call { args, .. } = &ctx.ir[e] {
            if let Some(l) = as_local(ctx.ir, args[0]) {
                if l == arr_local {
                    return Some(e);
                }
            }
        }
    }
    let mut i = 0;
    while let Some(c) = expr_child(&ctx.ir[e], i) {
        if let Some(found) = find_anon_call_expr(ctx, c, arr_local) {
            return Some(found);
        }
        i += 1;
    }
    None
}

/// `_try_array_obj_literal`: `arr = alloc_array/NativeArrayNew; stores;
/// use(ArrayObj.anon(arr))` -> `use([...])`.
/// Returns `(use_stmt, consumed)`.
fn try_array_obj_literal(
    ctx: &mut PassCtx,
    stmts: &[StmtId],
    start: usize,
) -> Option<(StmtId, usize)> {
    if start >= stmts.len() {
        return None;
    }
    let s = stmts[start];
    let Stmt::Assign { target, value } = ctx.ir[s] else {
        return None;
    };
    let Some(arr_local) = as_local(ctx.ir, target) else {
        return None;
    };
    if !(is_alloc_array(ctx, value) || matches!(ctx.ir[value], Expr::NativeArrayNew { .. })) {
        return None;
    }

    let mut values: Vec<ExprId> = Vec::new();
    let mut i = start + 1;
    while i < stmts.len() {
        let mut elem_expr: Option<ExprId> = None;
        let mut store_stmt: Option<StmtId> = None;
        let s1 = stmts[i];
        // `elem = expr; arr[k] = elem` (casts unwrapped for the name check).
        if let Stmt::Assign { target: e_t, value: e_v } = ctx.ir[s1] {
            if as_local(ctx.ir, e_t).is_some() && i + 1 < stmts.len() {
                let s2 = stmts[i + 1];
                if let Stmt::Assign { target: s2_t, value: s2_v } = ctx.ir[s2] {
                    if let Expr::ArrayAccess { array, index, .. } = ctx.ir[s2_t] {
                        if target_is_local(ctx.ir, array, arr_local)
                            && matches!(ctx.ir[index], Expr::Const { value: Const::Int(_) })
                        {
                            let mut stored = s2_v;
                            while let Expr::Cast { expr, .. } = ctx.ir[stored] {
                                stored = expr;
                            }
                            let stored_name = match ctx.ir[stored] {
                                Expr::Local { local } => Some(ctx.ir[local].name.to_string()),
                                _ => None,
                            };
                            let elem_name = match ctx.ir[e_t] {
                                Expr::Local { local } => Some(ctx.ir[local].name.to_string()),
                                _ => None,
                            };
                            if stored_name.is_some() && stored_name == elem_name {
                                elem_expr = Some(rewrap_casts(ctx, s2_v, e_v));
                                store_stmt = Some(s2);
                                i += 2;
                            }
                        }
                    }
                }
            }
        }
        if elem_expr.is_none() {
            // Bare store: `arr[k] = expr`.
            if let Stmt::Assign { target: s1_t, value: s1_v } = ctx.ir[s1] {
                if let Expr::ArrayAccess { array, index, .. } = ctx.ir[s1_t] {
                    if target_is_local(ctx.ir, array, arr_local)
                        && matches!(ctx.ir[index], Expr::Const { value: Const::Int(_) })
                    {
                        elem_expr = Some(s1_v);
                        store_stmt = Some(s1);
                        i += 1;
                    }
                }
            }
        }
        let (Some(elem), Some(store)) = (elem_expr, store_stmt) else {
            break;
        };
        let Stmt::Assign { target: st, .. } = ctx.ir[store] else {
            break;
        };
        let Expr::ArrayAccess { index, .. } = ctx.ir[st] else {
            break;
        };
        let idx = int_const_value(ctx.ir, index)? as usize;
        if idx != values.len() {
            break;
        }
        values.push(elem);
    }
    if values.is_empty() || i >= stmts.len() {
        return None;
    }
    let use_stmt = stmts[i];
    let anon_call = find_anon_call(ctx, use_stmt, arr_local)?;
    // The literal's container type is the anon function's return type.
    let Expr::Call { target: Some(at), .. } = ctx.ir[anon_call] else {
        return None;
    };
    let Some(f) = call_target_fun(ctx.ir, at) else {
        return None;
    };
    let FunPtr::Fun(fun) = ctx.code.get(f) else {
        return None;
    };
    let container_ty = fun.ty(ctx.code).ret;
    // Recovered element type from the alloc's `Type` argument.
    let recovered_elem = match &ctx.ir[value] {
        Expr::NativeArrayNew { elem_ty, .. } => Some(*elem_ty),
        Expr::Call { args, .. } => const_type_arg(ctx.ir, args[0]),
        _ => None,
    };
    let recovered_elem = recovered_elem.filter(|&t| not_dyn(ctx.code, t));
    let elements: Vec<ExprId> = values.iter().map(|&v| clone_expr(ctx.ir, v)).collect();
    let lit = ctx.ir.push_expr(Expr::ArrayLiteral {
        elements,
        container_ty: Some(container_ty),
        recovered_elem,
    });
    if !replace_expr_in_stmt(ctx, use_stmt, anon_call, lit) {
        return None;
    }
    adopt_all(ctx.ir, use_stmt, &stmts[start..i]);
    Some((use_stmt, i - start + 1))
}

// -- _parse_literal_stores -------------------------------------------------------

/// `_parse_literal_stores`: parse `bytes[idx << n] = value` stores.
/// Returns `(next_idx, shift, values)`.
fn parse_literal_stores(
    ctx: &mut PassCtx,
    stmts: &[StmtId],
    mut i: usize,
    bytes_local: LocalId,
) -> Option<(usize, u32, Vec<ExprId>)> {
    let mut known: HashMap<String, (i64, ExprId)> = HashMap::new();
    let mut pending: HashMap<String, ExprId> = HashMap::new();
    let mut defined: Vec<LocalId> = Vec::new();
    let mut values: Vec<ExprId> = Vec::new();
    let mut shift: Option<u32> = None;
    let source_names = source_names(ctx);

    fn int_value(ctx: &PassCtx, known: &HashMap<String, (i64, ExprId)>, e: ExprId) -> Option<i64> {
        match ctx.ir[e] {
            Expr::Const { .. } => int_const_value(ctx.ir, e),
            Expr::Local { local } => known.get(&*ctx.ir[local].name).map(|&(v, _)| v),
            Expr::Arithmetic {
                op: ArithOp::Add | ArithOp::Sub,
                left,
                right,
                ..
            } => {
                let l = int_value(ctx, known, left)?;
                let r = int_value(ctx, known, right)?;
                let is_add = matches!(ctx.ir[e], Expr::Arithmetic { op: ArithOp::Add, .. });
                Some(if is_add { l + r } else { l - r })
            }
            _ => None,
        }
    }

    while i < stmts.len() {
        let stmt = stmts[i];
        let Stmt::Assign { target, value } = ctx.ir[stmt] else {
            break;
        };
        if let Some(tl) = as_local(ctx.ir, target) {
            if tl == bytes_local {
                break;
            }
            let tname = ctx.ir[tl].name.to_string();
            if source_names.contains(&tname) {
                break;
            }
            let v = int_value(ctx, &known, value);
            pending.remove(&tname);
            known.remove(&tname);
            if let Some(v) = v {
                known.insert(tname.clone(), (v, value));
            } else if ctx.has_effects(value) && !pending.is_empty() {
                break;
            } else if expr_mentions(ctx.ir, value, bytes_local) {
                break;
            } else {
                pending.insert(tname.clone(), value);
            }
            defined.push(tl);
            i += 1;
            continue;
        }
        // Must be `bytes_var[idx << n] = value`.
        let is_bytes_store = match ctx.ir[target] {
            Expr::ArrayAccess { array, .. } => target_is_local(ctx.ir, array, bytes_local),
            _ => false,
        };
        if !is_bytes_store {
            break;
        }
        let Expr::ArrayAccess { index, .. } = ctx.ir[target] else {
            break;
        };
        let mut index = index;
        if let Some(il) = as_local(ctx.ir, index) {
            let iname = ctx.ir[il].name.to_string();
            if let Some(&pe) = pending.get(&iname) {
                index = pe;
                pending.remove(&iname);
            }
        }
        let Expr::Arithmetic {
            op: ArithOp::Shl,
            left,
            right,
            ..
        } = ctx.ir[index]
        else {
            break;
        };
        let Some(index_shift) = int_value(ctx, &known, right) else {
            break;
        };
        if int_value(ctx, &known, left) != Some(values.len() as i64) {
            break;
        }
        let index_shift = index_shift as u32;
        match shift {
            None => shift = Some(index_shift),
            Some(s) if s != index_shift => break,
            _ => {}
        }
        let mut element = value;
        if let Some(el) = as_local(ctx.ir, element) {
            let ename = ctx.ir[el].name.to_string();
            if let Some(&pe) = pending.get(&ename) {
                element = pe;
                pending.remove(&ename);
            } else if let Some(&(_, ke)) = known.get(&ename) {
                element = ke;
            }
        }
        if pending.values().any(|&e| ctx.has_effects(e)) {
            break;
        }
        values.push(element);
        i += 1;
    }
    let shift = shift?;
    if values.is_empty() {
        return None;
    }
    // Window temps must not be read after the window.
    for &local in &defined {
        for &later in &stmts[i + 1..] {
            if let Some((l, v)) = assign_local_target(ctx.ir, later) {
                if l == local {
                    if expr_mentions(ctx.ir, v, local) {
                        return None;
                    }
                    break;
                }
            }
            if stmt_mentions(ctx.ir, later, local) {
                return None;
            }
        }
    }
    Some((i, shift, values))
}

/// `_source_names`: names the debug info gives the function's variables.
fn source_names(ctx: &PassCtx) -> HashSet<String> {
    let mut names = HashSet::new();
    if let Some(assigns) = &ctx.func.assigns {
        for (name_ref, _) in assigns {
            let n = ctx.code[*name_ref].to_string();
            if !n.is_empty() && n != "<none>" {
                names.insert(n);
            }
        }
    }
    names
}

// -- _try_empty_typed_array_alloc ------------------------------------------------

/// `_try_empty_typed_array_alloc`: `bytes = alloc_bytes(0); arr = allocXXX(bytes,0)`
/// -> `arr = []`.
fn try_empty_typed_array_alloc(
    ctx: &mut PassCtx,
    stmts: &[StmtId],
    start: usize,
) -> Option<(StmtId, usize)> {
    if start >= stmts.len() {
        return None;
    }
    let alloc_stmt = stmts[start];
    let Stmt::Assign { target: bytes_target, value: alloc_expr } = ctx.ir[alloc_stmt]
    else {
        return None;
    };
    let Some(bytes_local) = as_local(ctx.ir, bytes_target) else {
        return None;
    };
    if !is_alloc_bytes(ctx, alloc_expr) {
        return None;
    }
    let Expr::Call { args, .. } = &ctx.ir[alloc_expr] else {
        return None;
    };
    if args.len() != 1 || !is_int_const(ctx.ir, args[0], 0) {
        return None;
    }
    // The wrap call is usually next, but harmless noise can sit between.
    let mut j = start + 1;
    while j < stmts.len() && j < start + 6 {
        let s = stmts[j];
        if let Stmt::Assign { target: t, value: v } = ctx.ir[s] {
            if as_local(ctx.ir, t).is_some() && !matches!(ctx.ir[v], Expr::Call { .. }) {
                j += 1;
                continue;
            }
        }
        break;
    }
    if j >= stmts.len() {
        return None;
    }
    let wrap_stmt = stmts[j];
    let Stmt::Assign { target: wrap_target, value: wrap_expr } = ctx.ir[wrap_stmt]
    else {
        return None;
    };
    if as_local(ctx.ir, wrap_target).is_none() {
        return None;
    }
    let Some(alloc_name) = alloc_typed_array(ctx, wrap_expr) else {
        return None;
    };
    let Expr::Call { args, .. } = &ctx.ir[wrap_expr] else {
        return None;
    };
    if args.len() != 2 {
        return None;
    }
    let (a0, a1) = (args[0], args[1]);
    let a0_local = as_local(ctx.ir, a0);
    if a0_local != Some(bytes_local) || !is_int_const(ctx.ir, a1, 0) {
        return None;
    }
    let container_ty = Some(ctx.ty(wrap_target));
    let elem_ty = alloc_elem_type(ctx, alloc_name);
    let lit = ctx.ir.push_expr(Expr::ArrayLiteral {
        elements: Vec::new(),
        container_ty,
        recovered_elem: elem_ty,
    });
    let new_assign = push_assign(ctx.ir, wrap_target, lit);
    adopt_all(ctx.ir, new_assign, &stmts[start..=j]);
    Some((new_assign, j - start + 1))
}

// -- _try_array_literal -----------------------------------------------------------

/// Whether recovering `arr_local`'s literal is worthwhile: it must have a
/// non-guard use after the allocation.
fn array_literal_is_worth_recovering(
    ctx: &PassCtx,
    arr_local: LocalId,
    stmts: &[StmtId],
    end_idx: usize,
) -> bool {
    fn only_guard_fields(ctx: &PassCtx, e: ExprId, arr_local: LocalId) -> bool {
        if target_is_local(ctx.ir, e, arr_local) {
            return false;
        }
        if let Expr::Field { target, name, .. } = &ctx.ir[e] {
            if target_is_local(ctx.ir, *target, arr_local)
                && (&**name == "length" || &**name == "bytes")
            {
                return true;
            }
        }
        let mut i = 0;
        while let Some(c) = expr_child(&ctx.ir[e], i) {
            if !only_guard_fields(ctx, c, arr_local) {
                return false;
            }
            i += 1;
        }
        true
    }
    for &stmt in &stmts[end_idx + 1..] {
        if !stmt_mentions(ctx.ir, stmt, arr_local) {
            continue;
        }
        if let Stmt::Conditional { cond, .. } = ctx.ir[stmt] {
            if only_guard_fields(ctx, cond, arr_local) {
                continue;
            }
        }
        return true;
    }
    false
}

/// `_try_array_literal`: `bytes = alloc_bytes(n); stores; arr = allocXXX(bytes,n)`
/// or `return allocXXX(bytes,n)` -> `arr = [v0..vn]` / `return [v0..vn]`.
fn try_array_literal(
    ctx: &mut PassCtx,
    stmts: &[StmtId],
    start: usize,
) -> Option<(StmtId, usize)> {
    if start >= stmts.len() {
        return None;
    }
    let stmt = stmts[start];
    let Stmt::Assign { target: bytes_target, value: alloc_expr } = ctx.ir[stmt]
    else {
        return None;
    };
    let Some(bytes_local) = as_local(ctx.ir, bytes_target) else {
        return None;
    };
    if !is_alloc_bytes(ctx, alloc_expr) {
        return None;
    }
    let (i, shift, values) = parse_literal_stores(ctx, stmts, start + 1, bytes_local)?;
    if i >= stmts.len() {
        return None;
    }
    let final_stmt = stmts[i];
    // `arr = alloc*(bytes, count)` or `return alloc*(bytes, count)`.
    let (call, return_target) = match ctx.ir[final_stmt] {
        Stmt::Assign { target: t, value: v } if matches!(ctx.ir[v], Expr::Call { .. }) => (v, Some(t)),
        Stmt::Return { value: Some(v) } if matches!(ctx.ir[v], Expr::Call { .. }) => (v, None),
        _ => return None,
    };
    let Some(alloc_name) = alloc_typed_array(ctx, call) else {
        return None;
    };
    if alloc_shift(alloc_name) != Some(shift) {
        return None;
    }
    let Expr::Call { args, .. } = &ctx.ir[call] else {
        return None;
    };
    if args.len() != 2 {
        return None;
    }
    let a0 = args[0];
    // `args[0]` only has to match when it is a local (name equality).
    if let Expr::Local { local: a0l } = ctx.ir[a0] {
        if ctx.ir[a0l].name != ctx.ir[bytes_local].name {
            return None;
        }
    }
    // Container type = the alloc function's return type.
    let Expr::Call { target: Some(ct), .. } = ctx.ir[call] else {
        return None;
    };
    let Some(f) = call_target_fun(ctx.ir, ct) else {
        return None;
    };
    let FunPtr::Fun(fun) = ctx.code.get(f) else {
        return None;
    };
    let container_ty = fun.ty(ctx.code).ret;
    let elem_ty = alloc_elem_type(ctx, alloc_name);
    let elements: Vec<ExprId> = values.iter().map(|&v| clone_expr(ctx.ir, v)).collect();
    let lit = ctx.ir.push_expr(Expr::ArrayLiteral {
        elements,
        container_ty: Some(container_ty),
        recovered_elem: elem_ty,
    });
    // If the only uses are constant-index reads / guards, keep low-level.
    if let Some(rt) = return_target {
        if let Some(rl) = as_local(ctx.ir, rt) {
            if !array_literal_is_worth_recovering(ctx, rl, stmts, i) {
                return None;
            }
        }
    }
    let consumed: Vec<StmtId> = stmts[start..=i].to_vec();
    let new_stmt = if let Some(rt) = return_target {
        push_assign(ctx.ir, rt, lit)
    } else {
        ctx.ir.push_stmt(Stmt::Return { value: Some(lit) })
    };
    adopt_all(ctx.ir, new_stmt, &consumed);
    Some((new_stmt, i - start + 1))
}

// -- driver ----------------------------------------------------------------------

/// `IRArrayPatternOptimizer`: the fixed-point block rewriter.
fn array_pattern_block(ctx: &mut PassCtx, b: StmtId) -> bool {
    let mut made_change = false;
    loop {
        // `block.statements` as crashlink sees it: matches always scan the
        // committed list; `temp_match` swaps in a full replacement mid-scan.
        let mut list = stmts_of(ctx.ir, b).to_vec();
        let mut new_statements: Vec<StmtId> = Vec::with_capacity(list.len());
        let mut i = 0usize;
        let mut changed_this_round = false;
        while i < list.len() {
            let stmt = list[i];
            if let Some((new_assign, consumed, preceding_to_pop)) = try_array_access(ctx, &list, i) {
                for _ in 0..preceding_to_pop {
                    new_statements.pop();
                }
                new_statements.push(new_assign);
                i += consumed;
                changed_this_round = true;
                continue;
            }
            if let Some((new_assign, consumed)) = try_empty_typed_array_alloc(ctx, &list, i) {
                new_statements.push(new_assign);
                i += consumed;
                changed_this_round = true;
                continue;
            }
            if let Some((new_stmt, consumed)) = try_array_literal(ctx, &list, i) {
                new_statements.push(new_stmt);
                i += consumed;
                changed_this_round = true;
                continue;
            }
            if let Some((use_stmt, consumed)) = try_array_obj_literal(ctx, &list, i) {
                new_statements.push(use_stmt);
                i += consumed;
                changed_this_round = true;
                continue;
            }
            if let Some((use_stmt, consumed, preceding_to_pop)) = try_empty_array_dyn(ctx, &list, i)
            {
                for _ in 0..preceding_to_pop {
                    new_statements.pop();
                }
                new_statements.push(use_stmt);
                i += consumed;
                changed_this_round = true;
                continue;
            }
            if let Some((use_stmt, consumed)) = try_array_dyn_literal(ctx, &list, i) {
                new_statements.push(use_stmt);
                i += consumed;
                changed_this_round = true;
                continue;
            }
            if let Some(consumed) = try_write_bounds_guard(ctx, &list, i) {
                i += consumed;
                changed_this_round = true;
                continue;
            }
            if let Some(new_full) = try_eliminate_bytes_temp(ctx, &list, i) {
                // The match reaches arbitrarily far ahead; the prefix before
                // `i` is unchanged, so carry on scanning the new list from the
                // same index (crashlink's comment: restarting made it cubic).
                list = new_full;
                changed_this_round = true;
                continue;
            }
            rewrite_direct_bytes_accesses(ctx, stmt);
            new_statements.push(stmt);
            i += 1;
        }
        // Commit the rebuilt list (crashlink's `while...else`).
        *ctx.ir.block_mut(b) = new_statements;
        if changed_this_round {
            made_change = true;
            continue;
        }
        break;
    }
    made_change
}

/// Recognise low-level HashLink array implementation patterns and rewrite
/// them into high-level Haxe array operations (`IRArrayPatternOptimizer`).
/// Runs unconditionally (no safe opcode gate). Slots: first and second
/// array-pattern positions in the pipeline.
pub fn array_pattern_optimizer(ctx: &mut PassCtx) -> bool {
    let blocks: Vec<StmtId> = reachable_stmts(ctx.ir)
        .into_iter()
        .filter(|&s| matches!(ctx.ir[s], Stmt::Block(_)))
        .collect();
    let mut changed = false;
    for b in blocks {
        if array_pattern_block(ctx, b) {
            changed = true;
        }
    }
    changed
}

/// Gate: runs unconditionally like crashlink (no `TARGET_OPCODES`).
pub fn array_pattern_optimizer_gate(_: &PassCtx) -> bool {
    true
}
