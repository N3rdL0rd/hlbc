//! Shared building blocks for the optimizer passes: arena traversal and
//! in-place rewriting, expression typing, the conservative side-effect
//! classifier, structural equality and the read census.

use hlbc::types::{FunPtr, RefFun, RefType, Type};
use hlbc::{Bytecode, Resolve};

use crate::ir::*;

// ---------------------------------------------------------------------------
// Known types
// ---------------------------------------------------------------------------

/// Indices of the primitive / well-known types of one bytecode image,
/// resolved once by scanning `code.types`. Missing entries fall back to
/// `Dyn` (or index 0), mirroring crashlink's `_get_type_in_code`.
#[derive(Debug, Clone, Copy)]
pub struct TypeTable {
    pub void: RefType,
    pub i32: RefType,
    pub f64: RefType,
    pub bool: RefType,
    pub bytes: RefType,
    pub dyn_: RefType,
    pub string: RefType,
    pub null: RefType,
    pub reference: RefType,
}

impl TypeTable {
    /// Scan `code.types` for the first occurrence of each well-known type.
    pub fn new(code: &Bytecode) -> Self {
        let mut found = [None::<usize>; 8];
        for (i, ty) in code.types.iter().enumerate() {
            let slot = match ty {
                Type::Void => 0,
                Type::I32 => 1,
                Type::F64 => 2,
                Type::Bool => 3,
                Type::Bytes => 4,
                Type::Dyn => 5,
                Type::Null(_) => 6,
                Type::Ref(_) => 7,
                _ => continue,
            };
            if found[slot].is_none() {
                found[slot] = Some(i);
            }
            if found.iter().all(Option::is_some) {
                break;
            }
        }
        let string = code
            .types
            .iter()
            .position(|t| matches!(t, Type::Obj(o) if &*code[o.name] == "String"));
        let dyn_ = RefType(found[5].unwrap_or(0));
        let get = |s: usize| RefType(found[s].unwrap_or(dyn_.0));
        TypeTable {
            void: RefType(found[0].unwrap_or(0)),
            i32: get(1),
            f64: get(2),
            bool: get(3),
            bytes: get(4),
            dyn_,
            string: RefType(string.unwrap_or(dyn_.0)),
            null: get(6),
            reference: get(7),
        }
    }
}

/// Whether `ty` is a float type.
pub fn is_float_ty(code: &Bytecode, ty: RefType) -> bool {
    matches!(code[ty], Type::F32 | Type::F64)
}

/// Whether `ty` is an integer type (including the small unsigned ones).
pub fn is_int_ty(code: &Bytecode, ty: RefType) -> bool {
    matches!(code[ty], Type::UI8 | Type::UI16 | Type::I32 | Type::I64)
}

fn is_numeric_ty(code: &Bytecode, ty: RefType) -> bool {
    is_float_ty(code, ty) || is_int_ty(code, ty)
}

/// The signature type of a function or native.
pub fn fun_type(code: &Bytecode, fun: RefFun) -> RefType {
    match code.get(fun) {
        FunPtr::Fun(f) => f.t,
        FunPtr::Native(n) => n.t,
    }
}

/// Fully qualified display name of a function (`Parent.name`) as crashlink's
/// `full_func_name` would print it, without the static `$` marker.
pub fn full_func_name(code: &Bytecode, fun: RefFun) -> String {
    match code.get(fun) {
        FunPtr::Fun(f) => {
            let name = f.name(code);
            match f.parent.and_then(|p| p.as_obj(code)) {
                Some(obj) => format!("{}.{}", obj.name(code).trim_start_matches('$'), name),
                None => name.to_string(),
            }
        }
        FunPtr::Native(n) => n.name(code).to_string(),
    }
}

/// Bare function name (`__constructor__`, `check`, ...).
pub fn partial_func_name(code: &Bytecode, fun: RefFun) -> String {
    match code.get(fun) {
        FunPtr::Fun(f) => f.name(code).to_string(),
        FunPtr::Native(n) => n.name(code).to_string(),
    }
}

/// Type of an expression, ported from `IRExpression.get_type`.
pub fn expr_type(code: &Bytecode, tt: &TypeTable, ir: &Ir, id: ExprId) -> RefType {
    let mut id = id;
    loop {
        return match &ir[id] {
            Expr::Local { local } => ir[*local].ty,
            Expr::Arithmetic { left, .. } => {
                id = *left;
                continue;
            }
            Expr::Neg { expr } | Expr::Not { expr } => {
                id = *expr;
                continue;
            }
            Expr::TypeOf { ty, .. } | Expr::TypeKind { ty, .. } => *ty,
            Expr::Store { value, .. } => {
                id = *value;
                continue;
            }
            Expr::PostIncrement { target, .. } => {
                id = *target;
                continue;
            }
            Expr::Call {
                kind,
                target,
                dynamic_callee,
                ..
            } => match (kind, target) {
                (CallKind::This, _) | (_, None) => tt.dyn_,
                _ if *dynamic_callee => tt.dyn_,
                (_, Some(t)) => {
                    let callee = expr_type(code, tt, ir, *t);
                    match callee.as_fun(code) {
                        Some(f) => f.ret,
                        None => tt.dyn_,
                    }
                }
            },
            Expr::InlineCall { ret, .. } => *ret,
            Expr::Bool { .. } | Expr::PrimitiveJump { .. } => tt.bool,
            Expr::Const { value } => match value {
                Const::Int(_) => tt.i32,
                Const::Float(_) => tt.f64,
                Const::Bool(_) => tt.bool,
                Const::Bytes(_) => tt.bytes,
                Const::Str(_) | Const::GlobalStr(_) => tt.string,
                Const::Null => tt.null,
                Const::Fun(f) => fun_type(code, *f),
                Const::GlobalObj(g) => code[*g],
                Const::Type(..) => RefType(code.types.iter().position(|t| matches!(t, Type::Type)).unwrap_or(tt.dyn_.0)),
            },
            Expr::Field { ty, .. } => *ty,
            Expr::BoundClosure { fun, .. } => fun_type(code, *fun),
            Expr::New { ty, .. } => *ty,
            Expr::NativeArrayNew { array_ty, .. } => *array_ty,
            Expr::NativeMapNew { abstract_ty, .. } => *abstract_ty,
            Expr::BytesNew { bytes_ty, .. } => *bytes_ty,
            Expr::Ternary { result_ty, .. } | Expr::NullCoalesce { result_ty, .. } => *result_ty,
            Expr::Cast { target_ty, .. } => *target_ty,
            Expr::ClassCast { .. } | Expr::Downcast { .. } => tt.dyn_,
            Expr::StringConvert { .. } => tt.string,
            Expr::ArrayLiteral { container_ty, .. } => container_ty.unwrap_or(tt.dyn_),
            Expr::PosInfos { original, .. } => {
                id = *original;
                continue;
            }
            Expr::ObjectLiteral { .. } => tt.dyn_,
            Expr::ArrayAccess {
                array,
                elem_ty,
                bytes_kind,
                ..
            } => {
                if let Some(t) = elem_ty {
                    *t
                } else if let Some(k) = bytes_kind {
                    let want = match k {
                        BytesKind::I32 => Type::I32,
                        BytesKind::F64 => Type::F64,
                        BytesKind::F32 => Type::F32,
                        BytesKind::UI8 => Type::UI8,
                        BytesKind::UI16 => Type::UI16,
                    };
                    RefType(code.types.iter().position(|t| *t == want).unwrap_or(tt.void.0))
                } else {
                    let at = expr_type(code, tt, ir, *array);
                    let name = at.as_obj(code).map(|o| code[o.name].to_string());
                    let want = match name.as_deref() {
                        Some("hl.types.ArrayBytes_Int") => Some(Type::I32),
                        Some("hl.types.ArrayBytes_Float") => Some(Type::F64),
                        Some("hl.types.ArrayBytes_Bool") => Some(Type::Bool),
                        Some("hl.types.ArrayBytes_hl_F32") | Some("hl.types.ArrayBytes_Single") => {
                            Some(Type::F32)
                        }
                        _ => None,
                    };
                    match want.and_then(|w| code.types.iter().position(|t| *t == w)) {
                        Some(i) => RefType(i),
                        None => tt.void,
                    }
                }
            }
            Expr::Ref { .. } => tt.void,
            Expr::RefNew { .. } => tt.reference,
            Expr::RefGet { reference } => {
                let rt = expr_type(code, tt, ir, *reference);
                match &code[rt] {
                    Type::Ref(inner) => *inner,
                    _ => rt,
                }
            }
            Expr::EnumConstruct { enum_ty, .. } => *enum_ty,
            Expr::EnumIndex { .. } => tt.i32,
            Expr::EnumField { ty, .. } => *ty,
            Expr::Unlifted { dst_type, .. } => dst_type.unwrap_or(tt.void),
        };
    }
}

// ---------------------------------------------------------------------------
// Slots: uniform access to the expression operands of statements/expressions
// ---------------------------------------------------------------------------

/// The `i`th direct child expression of `e` (same order as
/// [`Ir::child_expr_exprs`]).
pub fn expr_child(e: &Expr, i: usize) -> Option<ExprId> {
    Some(match e {
        Expr::Local { .. } | Expr::Const { .. } | Expr::NativeMapNew { .. } => return None,
        Expr::Unlifted { .. } | Expr::PrimitiveJump { .. } => return None,
        Expr::PosInfos { original, .. } => {
            if i == 0 {
                *original
            } else {
                return None;
            }
        }
        Expr::Arithmetic { left, right, .. } => match i {
            0 => *left,
            1 => *right,
            _ => return None,
        },
        Expr::Neg { expr }
        | Expr::Not { expr }
        | Expr::TypeOf { expr, .. }
        | Expr::TypeKind { expr, .. }
        | Expr::Cast { expr, .. } => {
            if i == 0 {
                *expr
            } else {
                return None;
            }
        }
        Expr::StringConvert { value } | Expr::EnumIndex { value } | Expr::EnumField { value, .. } => {
            if i == 0 {
                *value
            } else {
                return None;
            }
        }
        Expr::Ref { target }
        | Expr::RefNew { target }
        | Expr::PostIncrement { target, .. }
        | Expr::Field { target, .. } => {
            if i == 0 {
                *target
            } else {
                return None;
            }
        }
        Expr::RefGet { reference } => {
            if i == 0 {
                *reference
            } else {
                return None;
            }
        }
        Expr::BoundClosure { obj, .. } => {
            if i == 0 {
                *obj
            } else {
                return None;
            }
        }
        Expr::NativeArrayNew { size, .. } | Expr::BytesNew { size, .. } => {
            if i == 0 {
                *size
            } else {
                return None;
            }
        }
        Expr::Bool { left, right, .. } => match (left, right) {
            (Some(l), Some(r)) => match i {
                0 => *l,
                1 => *r,
                _ => return None,
            },
            (Some(x), None) | (None, Some(x)) => {
                if i == 0 {
                    *x
                } else {
                    return None;
                }
            }
            (None, None) => return None,
        },
        Expr::Store { target, value } => match i {
            0 => *target,
            1 => *value,
            _ => return None,
        },
        Expr::Call { target, args, .. } => {
            let mut i = i;
            if let Some(t) = target {
                if i == 0 {
                    return Some(*t);
                }
                i -= 1;
            }
            return args.get(i).copied();
        }
        Expr::New { args, .. }
        | Expr::EnumConstruct { args, .. }
        | Expr::InlineCall { args, .. } => return args.get(i).copied(),
        Expr::ArrayLiteral { elements, .. } => return elements.get(i).copied(),
        Expr::Ternary {
            cond,
            then_expr,
            else_expr,
            ..
        } => match i {
            0 => *cond,
            1 => *then_expr,
            2 => *else_expr,
            _ => return None,
        },
        Expr::NullCoalesce { value, default, .. } => match i {
            0 => *value,
            1 => *default,
            _ => return None,
        },
        Expr::ClassCast { value, class_ref } | Expr::Downcast { value, class_ref } => match i {
            0 => *value,
            1 => *class_ref,
            _ => return None,
        },
        Expr::ObjectLiteral { fields } => return fields.get(i).map(|(_, e)| *e),
        Expr::ArrayAccess { array, index, .. } => match i {
            0 => *array,
            1 => *index,
            _ => return None,
        },
    })
}

/// Mutable counterpart of [`expr_child`].
pub fn expr_child_mut(e: &mut Expr, i: usize) -> Option<&mut ExprId> {
    Some(match e {
        Expr::Local { .. } | Expr::Const { .. } | Expr::NativeMapNew { .. } => return None,
        Expr::Unlifted { .. } | Expr::PrimitiveJump { .. } => return None,
        Expr::PosInfos { original, .. } => {
            if i == 0 {
                original
            } else {
                return None;
            }
        }
        Expr::Arithmetic { left, right, .. } => match i {
            0 => left,
            1 => right,
            _ => return None,
        },
        Expr::Neg { expr }
        | Expr::Not { expr }
        | Expr::TypeOf { expr, .. }
        | Expr::TypeKind { expr, .. }
        | Expr::Cast { expr, .. } => {
            if i == 0 {
                expr
            } else {
                return None;
            }
        }
        Expr::StringConvert { value } | Expr::EnumIndex { value } | Expr::EnumField { value, .. } => {
            if i == 0 {
                value
            } else {
                return None;
            }
        }
        Expr::Ref { target }
        | Expr::RefNew { target }
        | Expr::PostIncrement { target, .. }
        | Expr::Field { target, .. } => {
            if i == 0 {
                target
            } else {
                return None;
            }
        }
        Expr::RefGet { reference } => {
            if i == 0 {
                reference
            } else {
                return None;
            }
        }
        Expr::BoundClosure { obj, .. } => {
            if i == 0 {
                obj
            } else {
                return None;
            }
        }
        Expr::NativeArrayNew { size, .. } | Expr::BytesNew { size, .. } => {
            if i == 0 {
                size
            } else {
                return None;
            }
        }
        Expr::Bool { left, right, .. } => match (left, right) {
            (Some(l), Some(r)) => match i {
                0 => l,
                1 => r,
                _ => return None,
            },
            (Some(x), None) | (None, Some(x)) => {
                if i == 0 {
                    x
                } else {
                    return None;
                }
            }
            (None, None) => return None,
        },
        Expr::Store { target, value } => match i {
            0 => target,
            1 => value,
            _ => return None,
        },
        Expr::Call { target, args, .. } => {
            let mut i = i;
            if let Some(t) = target {
                if i == 0 {
                    return Some(t);
                }
                i -= 1;
            }
            return args.get_mut(i);
        }
        Expr::New { args, .. }
        | Expr::EnumConstruct { args, .. }
        | Expr::InlineCall { args, .. } => return args.get_mut(i),
        Expr::ArrayLiteral { elements, .. } => return elements.get_mut(i),
        Expr::Ternary {
            cond,
            then_expr,
            else_expr,
            ..
        } => match i {
            0 => cond,
            1 => then_expr,
            2 => else_expr,
            _ => return None,
        },
        Expr::NullCoalesce { value, default, .. } => match i {
            0 => value,
            1 => default,
            _ => return None,
        },
        Expr::ClassCast { value, class_ref } | Expr::Downcast { value, class_ref } => match i {
            0 => value,
            1 => class_ref,
            _ => return None,
        },
        Expr::ObjectLiteral { fields } => return fields.get_mut(i).map(|(_, e)| e),
        Expr::ArrayAccess { array, index, .. } => match i {
            0 => array,
            1 => index,
            _ => return None,
        },
    })
}

/// The `i`th direct expression operand of a statement (same order as
/// [`Ir::child_exprs`]).
pub fn stmt_expr(s: &Stmt, i: usize) -> Option<ExprId> {
    Some(match s {
        Stmt::Block(_)
        | Stmt::Break
        | Stmt::Continue { .. }
        | Stmt::PrimitiveLoop { .. }
        | Stmt::TryCatch { .. }
        | Stmt::NativeStub { .. }
        | Stmt::Unlifted { .. } => return None,
        Stmt::Assign { target, value } | Stmt::RefSet { reference: target, value } => match i {
            0 => *target,
            1 => *value,
            _ => return None,
        },
        Stmt::Conditional { cond, .. } | Stmt::While { cond, .. } => {
            if i == 0 {
                *cond
            } else {
                return None;
            }
        }
        Stmt::ForEach { array, .. } => {
            if i == 0 {
                *array
            } else {
                return None;
            }
        }
        Stmt::IntRange { start, end, .. } => match i {
            0 => *start,
            1 => *end,
            _ => return None,
        },
        Stmt::Return { value } => {
            if i == 0 {
                return *value;
            } else {
                return None;
            }
        }
        Stmt::Throw { value } | Stmt::Switch { value, .. } | Stmt::Expr { expr: value } => {
            if i == 0 {
                *value
            } else {
                return None;
            }
        }
        Stmt::Trace {
            msg, extra_args, ..
        } => {
            if i == 0 {
                *msg
            } else {
                return extra_args.get(i - 1).copied();
            }
        }
    })
}

/// Mutable counterpart of [`stmt_expr`].
pub fn stmt_expr_mut(s: &mut Stmt, i: usize) -> Option<&mut ExprId> {
    Some(match s {
        Stmt::Block(_)
        | Stmt::Break
        | Stmt::Continue { .. }
        | Stmt::PrimitiveLoop { .. }
        | Stmt::TryCatch { .. }
        | Stmt::NativeStub { .. }
        | Stmt::Unlifted { .. } => return None,
        Stmt::Assign { target, value } | Stmt::RefSet { reference: target, value } => match i {
            0 => target,
            1 => value,
            _ => return None,
        },
        Stmt::Conditional { cond, .. } | Stmt::While { cond, .. } => {
            if i == 0 {
                cond
            } else {
                return None;
            }
        }
        Stmt::ForEach { array, .. } => {
            if i == 0 {
                array
            } else {
                return None;
            }
        }
        Stmt::IntRange { start, end, .. } => match i {
            0 => start,
            1 => end,
            _ => return None,
        },
        Stmt::Return { value } => {
            if i == 0 {
                return value.as_mut();
            } else {
                return None;
            }
        }
        Stmt::Throw { value } | Stmt::Switch { value, .. } | Stmt::Expr { expr: value } => {
            if i == 0 {
                value
            } else {
                return None;
            }
        }
        Stmt::Trace {
            msg, extra_args, ..
        } => {
            if i == 0 {
                msg
            } else {
                return extra_args.get_mut(i - 1);
            }
        }
    })
}

// ---------------------------------------------------------------------------
// Traversal
// ---------------------------------------------------------------------------

/// Growable bit set used for visited marks.
#[derive(Debug, Default, Clone)]
pub struct Visited(Vec<u64>);

impl Visited {
    /// Mark `i`; returns `true` if it was not marked before.
    pub fn insert(&mut self, i: usize) -> bool {
        let w = i / 64;
        if self.0.len() <= w {
            self.0.resize(w + 1, 0);
        }
        let bit = 1u64 << (i % 64);
        let fresh = self.0[w] & bit == 0;
        self.0[w] |= bit;
        fresh
    }
    /// Whether `i` is marked.
    pub fn contains(&self, i: usize) -> bool {
        self.0.get(i / 64).is_some_and(|w| w & (1u64 << (i % 64)) != 0)
    }
}

/// Visit every statement reachable from the root, parents before children,
/// siblings in source order. Children are read *after* `f` ran on the parent,
/// so statements `f` splices in are visited too. Statements shared between
/// parents (the lifter memoizes continuation blocks) are visited once.
pub fn walk_stmts(ir: &mut Ir, mut f: impl FnMut(&mut Ir, StmtId)) {
    let mut seen = Visited::default();
    let mut stack = vec![ir.root];
    while let Some(id) = stack.pop() {
        if !seen.insert(id.0 as usize) {
            continue;
        }
        f(ir, id);
        push_children_rev(ir, id, &mut stack);
    }
}

/// Like [`walk_stmts`] but only calls `f` on `Stmt::Block` nodes.
pub fn walk_blocks(ir: &mut Ir, mut f: impl FnMut(&mut Ir, StmtId)) {
    walk_stmts(ir, |ir, id| {
        if matches!(ir[id], Stmt::Block(_)) {
            f(ir, id)
        }
    })
}

/// Children-first traversal (post-order). `f` runs after all nested
/// statements were handled.
pub fn walk_stmts_post(ir: &mut Ir, mut f: impl FnMut(&mut Ir, StmtId)) {
    let mut seen = Visited::default();
    // (stmt, children_pushed)
    let mut stack = vec![(ir.root, false)];
    while let Some((id, expanded)) = stack.pop() {
        if expanded {
            f(ir, id);
            continue;
        }
        if !seen.insert(id.0 as usize) {
            continue;
        }
        stack.push((id, true));
        let mut kids = Vec::new();
        push_children_rev(ir, id, &mut kids);
        stack.extend(kids.into_iter().map(|k| (k, false)));
    }
}

fn push_children_rev(ir: &Ir, id: StmtId, out: &mut Vec<StmtId>) {
    match &ir[id] {
        Stmt::Block(list) => out.extend(list.iter().rev().copied()),
        Stmt::Conditional {
            then_blk, else_blk, ..
        } => {
            out.push(*else_blk);
            out.push(*then_blk);
        }
        Stmt::While { body, .. } | Stmt::ForEach { body, .. } | Stmt::IntRange { body, .. } => {
            out.push(*body)
        }
        Stmt::PrimitiveLoop { cond, body } => {
            out.push(*body);
            out.push(*cond);
        }
        Stmt::TryCatch {
            try_blk,
            catch_blk,
            extra_catches,
            ..
        } => {
            out.extend(extra_catches.iter().rev().map(|(_, b)| *b));
            out.push(*catch_blk);
            out.push(*try_blk);
        }
        Stmt::Switch { cases, default, .. } => {
            out.push(*default);
            out.extend(cases.iter().rev().map(|(_, b)| *b));
        }
        _ => {}
    }
}

/// All statements reachable from the root (deduplicated, pre-order).
pub fn reachable_stmts(ir: &Ir) -> Vec<StmtId> {
    let mut seen = Visited::default();
    let mut out = Vec::new();
    let mut stack = vec![ir.root];
    while let Some(id) = stack.pop() {
        if !seen.insert(id.0 as usize) {
            continue;
        }
        out.push(id);
        push_children_rev(ir, id, &mut stack);
    }
    out
}

/// Pre-order walk over the expression tree rooted at `e`.
pub fn walk_expr(ir: &Ir, e: ExprId, f: &mut impl FnMut(ExprId)) {
    f(e);
    let mut i = 0;
    while let Some(c) = expr_child(&ir[e], i) {
        walk_expr(ir, c, f);
        i += 1;
    }
}

/// Visit every expression operand tree of a statement (not nested blocks).
pub fn walk_stmt_exprs(ir: &Ir, s: StmtId, f: &mut impl FnMut(ExprId)) {
    let mut i = 0;
    while let Some(e) = stmt_expr(&ir[s], i) {
        walk_expr(ir, e, f);
        i += 1;
    }
}

/// Rewrite an expression tree in place, children first. `f` may return a
/// replacement for the node; the (possibly new) id of the root is returned.
pub fn rewrite_expr(
    ir: &mut Ir,
    e: ExprId,
    f: &mut impl FnMut(&mut Ir, ExprId) -> Option<ExprId>,
) -> ExprId {
    let mut i = 0;
    while let Some(c) = expr_child(&ir[e], i) {
        let n = rewrite_expr(ir, c, f);
        if n != c {
            if let Some(slot) = expr_child_mut(&mut ir.exprs[e.0 as usize], i) {
                *slot = n;
            }
        }
        i += 1;
    }
    f(ir, e).unwrap_or(e)
}

/// [`rewrite_expr`] applied to every expression operand of statement `s`.
/// Returns whether any operand was replaced at its root.
pub fn rewrite_stmt_exprs(
    ir: &mut Ir,
    s: StmtId,
    f: &mut impl FnMut(&mut Ir, ExprId) -> Option<ExprId>,
) -> bool {
    let mut changed = false;
    let mut i = 0;
    while let Some(e) = stmt_expr(&ir[s], i) {
        let n = rewrite_expr(ir, e, f);
        if n != e {
            if let Some(slot) = stmt_expr_mut(&mut ir.stmts[s.0 as usize], i) {
                *slot = n;
                changed = true;
            }
        }
        i += 1;
    }
    changed
}

/// Deep copy of an expression tree.
pub fn clone_expr(ir: &mut Ir, e: ExprId) -> ExprId {
    let mut node = ir[e].clone();
    let mut i = 0;
    while let Some(c) = expr_child(&node, i) {
        let n = clone_expr(ir, c);
        if let Some(slot) = expr_child_mut(&mut node, i) {
            *slot = n;
        }
        i += 1;
    }
    let id = ir.push_expr(node);
    if let Some(op) = ir.expr_src_op(e) {
        ir.set_expr_src_op(id, op);
    }
    id
}

/// Number of occurrences of `local` as a read inside the expression tree.
pub fn count_local(ir: &Ir, e: ExprId, local: LocalId) -> u32 {
    let mut n = 0;
    walk_expr(ir, e, &mut |x| {
        if matches!(ir[x], Expr::Local { local: l } if l == local) {
            n += 1;
        }
    });
    n
}

/// Whether the expression tree mentions `local`.
pub fn expr_mentions(ir: &Ir, e: ExprId, local: LocalId) -> bool {
    count_local(ir, e, local) > 0
}

/// Whether the expression is exactly the local `local`.
pub fn is_local(ir: &Ir, e: ExprId, local: LocalId) -> bool {
    matches!(ir[e], Expr::Local { local: l } if l == local)
}

/// The local an expression is, if it is a plain local read.
pub fn as_local(ir: &Ir, e: ExprId) -> Option<LocalId> {
    match ir[e] {
        Expr::Local { local } => Some(local),
        _ => None,
    }
}

/// Occurrences of `local` anywhere below `s`, including nested blocks and
/// assignment targets (crashlink's `_count_mentions`).
pub fn stmt_mentions_deep(ir: &Ir, s: StmtId, local: LocalId) -> u32 {
    let mut n = 0;
    let mut seen = Visited::default();
    let mut stack = vec![s];
    while let Some(id) = stack.pop() {
        if !seen.insert(id.0 as usize) {
            continue;
        }
        walk_stmt_exprs(ir, id, &mut |x| {
            if matches!(ir[x], Expr::Local { local: l } if l == local) {
                n += 1;
            }
        });
        match &ir[id] {
            Stmt::ForEach { elem, .. } | Stmt::IntRange { elem, .. } if *elem == local => n += 1,
            Stmt::TryCatch {
                catch_local,
                extra_catches,
                ..
            } => {
                if *catch_local == Some(local) {
                    n += 1;
                }
                n += extra_catches.iter().filter(|(l, _)| *l == local).count() as u32;
            }
            _ => {}
        }
        push_children_rev(ir, id, &mut stack);
    }
    n
}

/// Whether `s` (deeply) mentions `local`.
pub fn stmt_mentions(ir: &Ir, s: StmtId, local: LocalId) -> bool {
    stmt_mentions_deep(ir, s, local) > 0
}

/// Replace every read of `local` inside the tree `root` with `with` (the same
/// node is shared by all replaced positions, so callers replace exactly one
/// occurrence or clone beforehand). Skips address-taking contexts. Returns the
/// new root and the replacement count.
pub fn substitute_local(ir: &mut Ir, root: ExprId, local: LocalId, with: ExprId) -> (ExprId, u32) {
    if matches!(ir[root], Expr::Ref { .. } | Expr::RefNew { .. }) {
        return (root, 0);
    }
    if is_local(ir, root, local) {
        return (with, 1);
    }
    let mut count = 0;
    let mut i = 0;
    while let Some(c) = expr_child(&ir[root], i) {
        let (n, k) = substitute_local(ir, c, local, with);
        if k > 0 {
            count += k;
            if let Some(slot) = expr_child_mut(&mut ir.exprs[root.0 as usize], i) {
                *slot = n;
            }
        }
        i += 1;
    }
    (root, count)
}

/// Like [`substitute_local`] but never shares `with` between positions: the
/// first replaced position gets `with`, later ones get deep copies.
pub fn substitute_local_unshared(ir: &mut Ir, root: ExprId, local: LocalId, with: ExprId) -> (ExprId, u32) {
    fn go(ir: &mut Ir, root: ExprId, local: LocalId, with: ExprId, used: &mut u32) -> ExprId {
        if matches!(ir[root], Expr::Ref { .. } | Expr::RefNew { .. }) {
            return root;
        }
        if is_local(ir, root, local) {
            *used += 1;
            return if *used == 1 { with } else { clone_expr(ir, with) };
        }
        let mut i = 0;
        while let Some(c) = expr_child(&ir[root], i) {
            let n = go(ir, c, local, with, used);
            if n != c {
                if let Some(slot) = expr_child_mut(&mut ir.exprs[root.0 as usize], i) {
                    *slot = n;
                }
            }
            i += 1;
        }
        root
    }
    let mut used = 0;
    let n = go(ir, root, local, with, &mut used);
    (n, used)
}

/// Strip representation casts: `(T)(U)x` -> `x`.
pub fn strip_casts(ir: &Ir, mut e: ExprId) -> ExprId {
    while let Expr::Cast { expr, .. } = &ir[e] {
        e = *expr;
    }
    e
}

/// A local written by `Assign{target: Local}`.
pub fn assign_local_target(ir: &Ir, s: StmtId) -> Option<(LocalId, ExprId)> {
    match ir[s] {
        Stmt::Assign { target, value } => as_local(ir, target).map(|l| (l, value)),
        _ => None,
    }
}

/// `Stmt::Expr` wrapping a call, returning the call expression.
pub fn expr_stmt(ir: &Ir, s: StmtId) -> Option<ExprId> {
    match ir[s] {
        Stmt::Expr { expr } => Some(expr),
        _ => None,
    }
}

/// The statements of block `b`, or an empty slice if `b` is not a block.
pub fn stmts_of(ir: &Ir, b: StmtId) -> &[StmtId] {
    match &ir[b] {
        Stmt::Block(l) => l,
        _ => &[],
    }
}

/// Whether a block has no statements.
pub fn block_empty(ir: &Ir, b: StmtId) -> bool {
    stmts_of(ir, b).is_empty()
}

/// Whether `s` always leaves its block: `return`, `throw`, `break`, `continue`.
pub fn is_terminator(ir: &Ir, s: StmtId) -> bool {
    matches!(
        ir[s],
        Stmt::Return { .. } | Stmt::Throw { .. } | Stmt::Break | Stmt::Continue { .. }
    )
}

/// Copy the provenance of `from` onto `to` when `to` has none.
pub fn inherit_src(ir: &mut Ir, to: StmtId, from: StmtId) {
    if ir.stmt_src_op(to).is_none() {
        if let Some(op) = ir.stmt_src_op(from) {
            ir.set_stmt_src_op(to, op);
        }
    }
}

/// Lowest source opcode behind a statement subtree, if tracked. Falls back to
/// the defining op of assigned locals and unlifted op indices when the lifter
/// did not record provenance.
pub fn first_op(ir: &Ir, s: StmtId) -> Option<u32> {
    let mut best: Option<u32> = None;
    let mut seen = Visited::default();
    let mut stack = vec![s];
    while let Some(id) = stack.pop() {
        if !seen.insert(id.0 as usize) {
            continue;
        }
        let mut cand = ir.stmt_src_op(id);
        if cand.is_none() {
            cand = match &ir[id] {
                Stmt::Assign { target, .. } => match ir[*target] {
                    Expr::Local { local } => ir[local].defining_op,
                    _ => None,
                },
                Stmt::Unlifted { op_index, .. } => Some(*op_index),
                _ => None,
            };
        }
        if let Some(c) = cand {
            best = Some(best.map_or(c, |b| b.min(c)));
        }
        push_children_rev(ir, id, &mut stack);
    }
    best
}

// ---------------------------------------------------------------------------
// Conditions
// ---------------------------------------------------------------------------

/// Boolean literal an expression is, if it is one.
pub fn bool_const(ir: &Ir, e: ExprId) -> Option<bool> {
    match &ir[e] {
        Expr::Const {
            value: Const::Bool(b),
        } => Some(*b),
        _ => None,
    }
}

/// Invert a condition: structurally when possible (on a private copy of the
/// root so shared nodes are not disturbed), otherwise wrapped in `!`.
pub fn negate(code: &Bytecode, tt: &TypeTable, ir: &mut Ir, cond: ExprId) -> ExprId {
    let copy = shallow_copy_cond(ir, cond);
    let float = |ir: &Ir, e: ExprId| is_float_ty(code, expr_type(code, tt, ir, e));
    if ir.invert_cond(copy, &float) {
        copy
    } else {
        // `invert_cond` leaves the tree untouched on failure.
        match &ir[cond] {
            Expr::Not { expr } => *expr,
            Expr::Bool {
                op: BoolOp::Not,
                left: Some(l),
                ..
            } => *l,
            _ => ir.wrap_not(cond),
        }
    }
}

/// Invert a condition in place (when it is a structurally invertible
/// `Bool`), else return a wrapped negation; returns the id to use.
pub fn negate_in_place(code: &Bytecode, tt: &TypeTable, ir: &mut Ir, cond: ExprId) -> ExprId {
    let float = |ir: &Ir, e: ExprId| is_float_ty(code, expr_type(code, tt, ir, e));
    if ir.invert_cond(cond, &float) {
        cond
    } else {
        match &ir[cond] {
            Expr::Not { expr } => *expr,
            _ => ir.wrap_not(cond),
        }
    }
}

/// Copy a `Bool` condition node (and nested `And`/`Or` nodes, which
/// `invert_cond` rewrites recursively); operands are shared.
fn shallow_copy_cond(ir: &mut Ir, cond: ExprId) -> ExprId {
    match ir[cond].clone() {
        Expr::Bool {
            op: op @ (BoolOp::And | BoolOp::Or),
            left: Some(l),
            right: Some(r),
        } => {
            let l = shallow_copy_cond(ir, l);
            let r = shallow_copy_cond(ir, r);
            ir.push_expr(Expr::Bool {
                op,
                left: Some(l),
                right: Some(r),
            })
        }
        e @ Expr::Bool { .. } => ir.push_expr(e),
        _ => cond,
    }
}

/// Whether the `Bool` operator is a plain comparison / null test whose
/// inversion reads better than a `!` wrapper (see the Python's
/// materialization collapser).
pub fn is_comparison(op: BoolOp) -> bool {
    use BoolOp::*;
    matches!(
        op,
        Lt | Lte | Gt | Gte | Eq | Neq | IsNull | IsNotNull | ULt | UGte | NotLt | NotLte | NotGt | NotGte
    )
}

/// `Bool{op, left, right}` constructor.
pub fn mk_bool(ir: &mut Ir, op: BoolOp, left: Option<ExprId>, right: Option<ExprId>) -> ExprId {
    ir.push_expr(Expr::Bool { op, left, right })
}

/// Coerce any expression to a boolean expression (`IsTrue(e)` unless it
/// already is a `Bool`).
pub fn as_bool_expr(ir: &mut Ir, e: ExprId) -> ExprId {
    if matches!(ir[e], Expr::Bool { .. }) {
        e
    } else {
        mk_bool(ir, BoolOp::IsTrue, Some(e), None)
    }
}

// ---------------------------------------------------------------------------
// Side effects
// ---------------------------------------------------------------------------

/// Whether discarding or speculating the evaluation of `e` could change
/// behavior. Calls (including natives and indirect ones), allocation, checked
/// casts, and memory reads can throw; unknown node kinds fail closed.
pub fn has_effects(code: &Bytecode, tt: &TypeTable, ir: &Ir, e: ExprId) -> bool {
    match &ir[e] {
        Expr::Local { .. } => false,
        Expr::Const { value } => matches!(value, Const::GlobalObj(_)),
        Expr::Arithmetic { op, .. } => {
            if matches!(op, ArithOp::SDiv | ArithOp::UDiv | ArithOp::SMod | ArithOp::UMod) {
                return true;
            }
            if !is_numeric_ty(code, expr_type(code, tt, ir, e)) {
                return true;
            }
            children_have_effects(code, tt, ir, e)
        }
        Expr::Bool { .. } | Expr::Neg { .. } | Expr::Not { .. } => {
            children_have_effects(code, tt, ir, e)
        }
        _ => true,
    }
}

fn children_have_effects(code: &Bytecode, tt: &TypeTable, ir: &Ir, e: ExprId) -> bool {
    let mut i = 0;
    while let Some(c) = expr_child(&ir[e], i) {
        if has_effects(code, tt, ir, c) {
            return true;
        }
        i += 1;
    }
    false
}

/// Port of `_is_pure_numeric_cast_tree`: a lossless Int -> Float conversion
/// over pure operands is unobservable even though a general cast may throw.
pub fn is_pure_numeric_cast_tree(code: &Bytecode, tt: &TypeTable, ir: &Ir, e: ExprId) -> bool {
    if let Expr::Cast { expr, target_ty, .. } = &ir[e] {
        let src = expr_type(code, tt, ir, *expr);
        if !is_float_ty(code, *target_ty) || !is_int_ty(code, src) {
            return false;
        }
        return is_pure_numeric_cast_tree(code, tt, ir, *expr);
    }
    !has_effects(code, tt, ir, e)
}

// ---------------------------------------------------------------------------
// Structural equality
// ---------------------------------------------------------------------------

fn shallow_eq(a: &Expr, b: &Expr) -> bool {
    use Expr::*;
    match (a, b) {
        (Local { local: x }, Local { local: y }) => x == y,
        (
            Arithmetic { op: o1, step: s1, .. },
            Arithmetic { op: o2, step: s2, .. },
        ) => o1 == o2 && s1 == s2,
        (Neg { .. }, Neg { .. }) | (Not { .. }, Not { .. }) => true,
        (TypeOf { ty: x, .. }, TypeOf { ty: y, .. })
        | (TypeKind { ty: x, .. }, TypeKind { ty: y, .. }) => x == y,
        (Bool { op: o1, left: l1, right: r1 }, Bool { op: o2, left: l2, right: r2 }) => {
            o1 == o2 && l1.is_some() == l2.is_some() && r1.is_some() == r2.is_some()
        }
        (Const { value: x }, Const { value: y }) => x == y,
        (Store { .. }, Store { .. }) => true,
        (PostIncrement { delta: x, .. }, PostIncrement { delta: y, .. }) => x == y,
        (
            Call { kind: k1, target: t1, args: a1, .. },
            Call { kind: k2, target: t2, args: a2, .. },
        ) => k1 == k2 && t1.is_some() == t2.is_some() && a1.len() == a2.len(),
        (Field { field: f1, name: n1, .. }, Field { field: f2, name: n2, .. }) => f1 == f2 && n1 == n2,
        (BoundClosure { fun: x, .. }, BoundClosure { fun: y, .. }) => x == y,
        (New { ty: x, args: a1 }, New { ty: y, args: a2 }) => x == y && a1.len() == a2.len(),
        (NativeArrayNew { array_ty: a1, elem_ty: e1, .. }, NativeArrayNew { array_ty: a2, elem_ty: e2, .. }) => {
            a1 == a2 && e1 == e2
        }
        (NativeMapNew { abstract_ty: a1, class_name: c1 }, NativeMapNew { abstract_ty: a2, class_name: c2 }) => {
            a1 == a2 && c1 == c2
        }
        (BytesNew { bytes_ty: x, .. }, BytesNew { bytes_ty: y, .. }) => x == y,
        (Ternary { result_ty: x, .. }, Ternary { result_ty: y, .. })
        | (NullCoalesce { result_ty: x, .. }, NullCoalesce { result_ty: y, .. }) => x == y,
        (Cast { target_ty: x, untyped: u1, unsafe_: s1, .. }, Cast { target_ty: y, untyped: u2, unsafe_: s2, .. }) => {
            x == y && u1 == u2 && s1 == s2
        }
        (ClassCast { .. }, ClassCast { .. }) | (Downcast { .. }, Downcast { .. }) => true,
        (StringConvert { .. }, StringConvert { .. }) => true,
        (
            ArrayLiteral {
                elements: a1,
                container_ty: c1,
                recovered_elem: e1,
            },
            ArrayLiteral {
                elements: a2,
                container_ty: c2,
                recovered_elem: e2,
            },
        ) => a1.len() == a2.len() && c1 == c2 && e1 == e2,
        (PosInfos { fields: f1, .. }, PosInfos { fields: f2, .. }) => f1 == f2,
        (ObjectLiteral { fields: f1 }, ObjectLiteral { fields: f2 }) => {
            f1.len() == f2.len() && f1.iter().zip(f2).all(|(x, y)| x.0 == y.0)
        }
        (ArrayAccess { elem_ty: x, bytes_kind: k1, .. }, ArrayAccess { elem_ty: y, bytes_kind: k2, .. }) => {
            x == y && k1 == k2
        }
        (Ref { .. }, Ref { .. }) | (RefNew { .. }, RefNew { .. }) | (RefGet { .. }, RefGet { .. }) => true,
        (EnumConstruct { construct: c1, enum_ty: e1, args: a1 }, EnumConstruct { construct: c2, enum_ty: e2, args: a2 }) => {
            c1 == c2 && e1 == e2 && a1.len() == a2.len()
        }
        (EnumIndex { .. }, EnumIndex { .. }) => true,
        (EnumField { name: n1, ty: t1, .. }, EnumField { name: n2, ty: t2, .. }) => n1 == n2 && t1 == t2,
        (InlineCall { owner: o1, name: n1, args: a1, .. }, InlineCall { owner: o2, name: n2, args: a2, .. }) => {
            o1 == o2 && n1 == n2 && a1.len() == a2.len()
        }
        _ => false,
    }
}

fn conservative_kind(e: &Expr) -> bool {
    matches!(
        e,
        Expr::Local { .. }
            | Expr::Const { .. }
            | Expr::Arithmetic { .. }
            | Expr::Bool { .. }
            | Expr::Field { .. }
            | Expr::ArrayAccess { .. }
            | Expr::Call { .. }
            | Expr::Cast { .. }
            | Expr::Neg { .. }
            | Expr::Not { .. }
    )
}

/// Deep structural equality of two expression trees. Locals compare by
/// identity. With `conservative`, only the node kinds crashlink's
/// `_structurally_equal` recognizes are considered equal (no allocation,
/// stores, literals...), which is what the merging passes want.
pub fn expr_eq(ir: &Ir, a: ExprId, b: ExprId, conservative: bool) -> bool {
    if a == b {
        return true;
    }
    let (ea, eb) = (&ir[a], &ir[b]);
    if conservative && !(conservative_kind(ea) && conservative_kind(eb)) {
        return false;
    }
    if !shallow_eq(ea, eb) {
        return false;
    }
    let mut i = 0;
    loop {
        match (expr_child(ea, i), expr_child(eb, i)) {
            (None, None) => return true,
            (Some(x), Some(y)) => {
                if !expr_eq(ir, x, y, conservative) {
                    return false;
                }
            }
            _ => return false,
        }
        i += 1;
    }
}

/// Structural equality of two statements. `conservative` restricts it to the
/// shapes crashlink's `_structurally_equal` knows (assignments, returns,
/// throws, expression statements, plain jumps).
pub fn stmt_eq(ir: &Ir, a: StmtId, b: StmtId, conservative: bool) -> bool {
    if a == b {
        return true;
    }
    match (&ir[a], &ir[b]) {
        (Stmt::Assign { target: t1, value: v1 }, Stmt::Assign { target: t2, value: v2 }) => {
            expr_eq(ir, *t1, *t2, conservative) && expr_eq(ir, *v1, *v2, conservative)
        }
        (Stmt::Expr { expr: x }, Stmt::Expr { expr: y }) => expr_eq(ir, *x, *y, conservative),
        (Stmt::Throw { value: x }, Stmt::Throw { value: y }) => expr_eq(ir, *x, *y, conservative),
        (Stmt::Return { value: x }, Stmt::Return { value: y }) => match (x, y) {
            (Some(x), Some(y)) => expr_eq(ir, *x, *y, conservative),
            (None, None) => true,
            _ => false,
        },
        (Stmt::Break, Stmt::Break) => true,
        (Stmt::Continue { synthetic: x }, Stmt::Continue { synthetic: y }) => x == y,
        _ if conservative => false,
        (Stmt::Block(x), Stmt::Block(y)) => stmt_lists_eq(ir, x, y, false),
        (
            Stmt::Conditional { cond: c1, then_blk: t1, else_blk: e1 },
            Stmt::Conditional { cond: c2, then_blk: t2, else_blk: e2 },
        ) => {
            expr_eq(ir, *c1, *c2, false) && stmt_eq(ir, *t1, *t2, false) && stmt_eq(ir, *e1, *e2, false)
        }
        (Stmt::While { cond: c1, body: b1, .. }, Stmt::While { cond: c2, body: b2, .. }) => {
            expr_eq(ir, *c1, *c2, false) && stmt_eq(ir, *b1, *b2, false)
        }
        (Stmt::RefSet { reference: r1, value: v1 }, Stmt::RefSet { reference: r2, value: v2 }) => {
            expr_eq(ir, *r1, *r2, false) && expr_eq(ir, *v1, *v2, false)
        }
        _ => false,
    }
}

/// Pairwise [`stmt_eq`] over two statement lists.
pub fn stmt_lists_eq(ir: &Ir, a: &[StmtId], b: &[StmtId], conservative: bool) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| stmt_eq(ir, *x, *y, conservative))
}

// ---------------------------------------------------------------------------
// Read census
// ---------------------------------------------------------------------------

/// Read/write counts per local, plus which registers have their address
/// taken, computed in one sweep over everything reachable from the root.
#[derive(Debug, Clone, Default)]
pub struct Census {
    reads: Vec<u32>,
    writes: Vec<u32>,
    addr_regs: Vec<bool>,
}

impl Census {
    /// Sweep the IR once.
    pub fn build(ir: &Ir) -> Census {
        let mut c = Census {
            reads: vec![0; ir.locals.len()],
            writes: vec![0; ir.locals.len()],
            addr_regs: Vec::new(),
        };
        let max_reg = ir.locals.iter().map(|l| l.reg as usize + 1).max().unwrap_or(0);
        c.addr_regs = vec![false; max_reg];
        for s in reachable_stmts(ir) {
            c.stmt(ir, s);
        }
        c
    }

    fn stmt(&mut self, ir: &Ir, s: StmtId) {
        match &ir[s] {
            Stmt::Assign { target, value } => {
                if let Expr::Local { local } = ir[*target] {
                    self.writes[local.0 as usize] += 1;
                } else {
                    self.expr(ir, *target);
                }
                self.expr(ir, *value);
            }
            Stmt::ForEach { elem, array, .. } => {
                self.writes[elem.0 as usize] += 1;
                self.expr(ir, *array);
            }
            Stmt::IntRange { elem, start, end, .. } => {
                self.writes[elem.0 as usize] += 1;
                self.expr(ir, *start);
                self.expr(ir, *end);
            }
            Stmt::TryCatch {
                catch_local,
                extra_catches,
                ..
            } => {
                if let Some(l) = catch_local {
                    self.writes[l.0 as usize] += 1;
                }
                for (l, _) in extra_catches {
                    self.writes[l.0 as usize] += 1;
                }
            }
            _ => {
                let mut i = 0;
                while let Some(e) = stmt_expr(&ir[s], i) {
                    self.expr(ir, e);
                    i += 1;
                }
            }
        }
    }

    fn expr(&mut self, ir: &Ir, e: ExprId) {
        match &ir[e] {
            Expr::Local { local } => self.reads[local.0 as usize] += 1,
            Expr::Ref { target } | Expr::RefNew { target } => {
                if let Expr::Local { local } = ir[*target] {
                    self.addr_regs[ir[local].reg as usize] = true;
                }
                self.expr(ir, *target);
            }
            _ => {
                let mut i = 0;
                while let Some(c) = expr_child(&ir[e], i) {
                    self.expr(ir, c);
                    i += 1;
                }
            }
        }
    }

    /// Number of reads of `l`.
    pub fn reads(&self, l: LocalId) -> u32 {
        self.reads.get(l.0 as usize).copied().unwrap_or(0)
    }
    /// Number of writes to `l`.
    pub fn writes(&self, l: LocalId) -> u32 {
        self.writes.get(l.0 as usize).copied().unwrap_or(0)
    }
    /// Reads plus writes.
    pub fn mentions(&self, l: LocalId) -> u32 {
        self.reads(l) + self.writes(l)
    }
    /// Whether the storage of `l` has its address taken anywhere (every local
    /// of that register is protected, like crashlink's alias handling).
    pub fn address_taken(&self, ir: &Ir, l: LocalId) -> bool {
        self.addr_regs
            .get(ir[l].reg as usize)
            .copied()
            .unwrap_or(false)
    }
    /// Whether any read in `e` is of an address-taken local.
    pub fn reads_address_taken(&self, ir: &Ir, e: ExprId) -> bool {
        let mut hit = false;
        walk_expr(ir, e, &mut |x| {
            if let Expr::Local { local } = ir[x] {
                if self.address_taken(ir, local) {
                    hit = true;
                }
            }
        });
        hit
    }
}

/// Whether `l` is a compiler temp (`varN`, not named by debug info).
pub fn is_temp(ir: &Ir, l: LocalId) -> bool {
    let local = &ir[l];
    local.debug_name.is_none()
        && local
            .name
            .strip_prefix("var")
            .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
}

/// Whether two locals are the same storage in the same web (crashlink's
/// `same_register`).
pub fn same_register(ir: &Ir, a: LocalId, b: LocalId) -> bool {
    ir.local_web(a) == ir.local_web(b) && ir[a].reg == ir[b].reg
}

// ---------------------------------------------------------------------------
// Read sets
// ---------------------------------------------------------------------------

/// Dense set of locals (one bit per [`LocalId`]).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct LiveSet(Vec<u64>);

impl LiveSet {
    /// An empty set able to hold `n_locals` locals.
    pub fn new(n_locals: usize) -> Self {
        LiveSet(vec![0; n_locals.div_ceil(64).max(1)])
    }
    /// Add `l`.
    pub fn insert(&mut self, l: LocalId) {
        self.0[l.0 as usize / 64] |= 1 << (l.0 % 64);
    }
    /// Remove `l`.
    pub fn remove(&mut self, l: LocalId) {
        self.0[l.0 as usize / 64] &= !(1 << (l.0 % 64));
    }
    /// Membership test.
    pub fn contains(&self, l: LocalId) -> bool {
        self.0[l.0 as usize / 64] & (1 << (l.0 % 64)) != 0
    }
    /// In-place union.
    pub fn union(&mut self, o: &LiveSet) {
        for (a, b) in self.0.iter_mut().zip(&o.0) {
            *a |= *b;
        }
    }
    /// Whether every member of `self` is in `o`.
    pub fn is_subset(&self, o: &LiveSet) -> bool {
        self.0.iter().zip(&o.0).all(|(a, b)| a & !b == 0)
    }
    /// Whether the set is empty.
    pub fn is_empty(&self) -> bool {
        self.0.iter().all(|w| *w == 0)
    }
}

/// Collect the locals read by `s` and everything nested below it. A plain
/// local assignment target is a write, not a read.
pub fn stmt_reads_into(ir: &Ir, s: StmtId, out: &mut LiveSet) {
    for k in reachable_from(ir, s) {
        let skip = assign_local_target(ir, k).is_some();
        let mut i = 0;
        while let Some(e) = stmt_expr(&ir[k], i) {
            if !(skip && i == 0) {
                walk_expr(ir, e, &mut |x| {
                    if let Expr::Local { local } = ir[x] {
                        out.insert(local);
                    }
                });
            }
            i += 1;
        }
    }
}

/// Number of reads of `l` in `s` and below (assignment targets excluded).
pub fn reads_deep(ir: &Ir, s: StmtId, l: LocalId) -> u32 {
    let mut n = 0;
    for k in reachable_from(ir, s) {
        let skip = assign_local_target(ir, k).is_some();
        let mut i = 0;
        while let Some(e) = stmt_expr(&ir[k], i) {
            if !(skip && i == 0) {
                n += count_local(ir, e, l);
            }
            i += 1;
        }
    }
    n
}

/// Whether `s` (deeply) reads `l`.
pub fn reads_local_deep(ir: &Ir, s: StmtId, l: LocalId) -> bool {
    reads_deep(ir, s, l) > 0
}

/// All statements below (and including) `root`, deduplicated.
pub fn reachable_from(ir: &Ir, root: StmtId) -> Vec<StmtId> {
    let mut seen = Visited::default();
    let mut out = Vec::new();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !seen.insert(id.0 as usize) {
            continue;
        }
        out.push(id);
        stack.extend(ir.child_stmts(id));
    }
    out
}
