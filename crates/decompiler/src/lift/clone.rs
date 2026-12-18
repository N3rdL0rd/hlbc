//! Deep copies of statement/expression subtrees inside the arena, and the
//! loop-tail tidying the lifter applies to loop bodies.

use crate::ir::{Expr, ExprId, Ir, Stmt, StmtId, NO_SRC};

/// Rewrite every direct child expression of `e` through `f`.
pub(super) fn remap_expr(e: &mut Expr, f: &mut impl FnMut(ExprId) -> ExprId) {
    let opt = |x: &mut Option<ExprId>, f: &mut dyn FnMut(ExprId) -> ExprId| {
        if let Some(v) = x {
            *v = f(*v);
        }
    };
    match e {
        Expr::Local { .. } | Expr::Const { .. } | Expr::NativeMapNew { .. } | Expr::Unlifted { .. } => {}
        Expr::Arithmetic { left, right, .. } => {
            *left = f(*left);
            *right = f(*right);
        }
        Expr::Neg { expr }
        | Expr::Not { expr }
        | Expr::TypeOf { expr, .. }
        | Expr::TypeKind { expr, .. }
        | Expr::Cast { expr, .. } => *expr = f(*expr),
        Expr::Bool { left, right, .. } => {
            opt(left, f);
            opt(right, f);
        }
        Expr::Store { target, value } => {
            *target = f(*target);
            *value = f(*value);
        }
        Expr::PostIncrement { target, .. }
        | Expr::Ref { target }
        | Expr::RefNew { target }
        | Expr::Field { target, .. } => *target = f(*target),
        Expr::Call { target, args, .. } => {
            opt(target, f);
            for a in args {
                *a = f(*a);
            }
        }
        Expr::PrimitiveJump {
            left, right, cond, ..
        } => {
            opt(left, f);
            opt(right, f);
            opt(cond, f);
        }
        Expr::BoundClosure { obj, .. } => *obj = f(*obj),
        Expr::New { args, .. }
        | Expr::EnumConstruct { args, .. }
        | Expr::InlineCall { args, .. } => {
            for a in args {
                *a = f(*a);
            }
        }
        Expr::NativeArrayNew { size, .. } | Expr::BytesNew { size, .. } => *size = f(*size),
        Expr::Ternary {
            cond,
            then_expr,
            else_expr,
            ..
        } => {
            *cond = f(*cond);
            *then_expr = f(*then_expr);
            *else_expr = f(*else_expr);
        }
        Expr::NullCoalesce { value, default, .. } => {
            *value = f(*value);
            *default = f(*default);
        }
        Expr::ClassCast { value, class_ref } | Expr::Downcast { value, class_ref } => {
            *value = f(*value);
            *class_ref = f(*class_ref);
        }
        Expr::StringConvert { value } | Expr::EnumIndex { value } | Expr::EnumField { value, .. } => {
            *value = f(*value)
        }
        Expr::ArrayLiteral { elements, .. } => {
            for a in elements {
                *a = f(*a);
            }
        }
        Expr::PosInfos { original, .. } => *original = f(*original),
        Expr::ObjectLiteral { fields } => {
            for (_, a) in fields {
                *a = f(*a);
            }
        }
        Expr::ArrayAccess { array, index, .. } => {
            *array = f(*array);
            *index = f(*index);
        }
        Expr::RefGet { reference } => *reference = f(*reference),
    }
}

/// Copies subtrees of one [`Ir`]'s arenas; locals are shared, not copied.
pub(super) struct Cloner<'a> {
    pub ir: &'a mut Ir,
}

impl Cloner<'_> {
    /// Deep-copy an expression.
    pub fn expr(&mut self, id: ExprId) -> ExprId {
        let mut e = self.ir.exprs[id.0 as usize].clone();
        remap_expr(&mut e, &mut |c| self.expr(c));
        let new = self.ir.push_expr(e);
        if let Some(op) = self.ir.expr_src_op(id) {
            self.ir.set_expr_src_op(new, op);
        }
        // Lift-time per-expression attributes follow the copied node.
        if let Some(v) = self.ir.map_values.get(&id) {
            let v = v.clone();
            self.ir.map_values.insert(new, v);
        }
        if let Some(f) = self.ir.virtual_dispatch.get(&id) {
            let f = *f;
            self.ir.virtual_dispatch.insert(new, f);
        }
        new
    }

    /// Deep-copy a statement; for a block only its first `limit` statements.
    pub fn stmt_limited(&mut self, id: StmtId, limit: usize) -> StmtId {
        let mut s = self.ir.stmts[id.0 as usize].clone();
        match &mut s {
            Stmt::Block(list) => {
                list.truncate(limit);
                for c in list.iter_mut() {
                    *c = self.stmt(*c);
                }
            }
            Stmt::Assign { target, value } => {
                *target = self.expr(*target);
                *value = self.expr(*value);
            }
            Stmt::Conditional {
                cond,
                then_blk,
                else_blk,
            } => {
                *cond = self.expr(*cond);
                *then_blk = self.stmt(*then_blk);
                *else_blk = self.stmt(*else_blk);
            }
            Stmt::While { cond, body, .. } => {
                *cond = self.expr(*cond);
                *body = self.stmt(*body);
            }
            Stmt::PrimitiveLoop { cond, body } => {
                *cond = self.stmt(*cond);
                *body = self.stmt(*body);
            }
            Stmt::ForEach { array, body, .. } => {
                *array = self.expr(*array);
                *body = self.stmt(*body);
            }
            Stmt::IntRange {
                start, end, body, ..
            } => {
                *start = self.expr(*start);
                *end = self.expr(*end);
                *body = self.stmt(*body);
            }
            Stmt::Break | Stmt::Continue { .. } | Stmt::NativeStub { .. } | Stmt::Unlifted { .. } => {}
            Stmt::Return { value } => {
                if let Some(v) = value {
                    *v = self.expr(*v);
                }
            }
            Stmt::Throw { value } => *value = self.expr(*value),
            Stmt::Expr { expr } => *expr = self.expr(*expr),
            Stmt::Trace {
                msg, extra_args, ..
            } => {
                *msg = self.expr(*msg);
                for a in extra_args {
                    *a = self.expr(*a);
                }
            }
            Stmt::TryCatch {
                try_blk,
                catch_blk,
                extra_catches,
                ..
            } => {
                *try_blk = self.stmt(*try_blk);
                *catch_blk = self.stmt(*catch_blk);
                for (_, b) in extra_catches {
                    *b = self.stmt(*b);
                }
            }
            Stmt::Switch {
                value,
                cases,
                default,
                ..
            } => {
                *value = self.expr(*value);
                for (_, b) in cases {
                    *b = self.stmt(*b);
                }
                *default = self.stmt(*default);
            }
            Stmt::RefSet { reference, value } => {
                *reference = self.expr(*reference);
                *value = self.expr(*value);
            }
        }
        let new = self.ir.push_stmt(s);
        if let Some(op) = self.ir.stmt_src_op(id) {
            self.ir.set_stmt_src_op(new, op);
        }
        new
    }

    /// Deep-copy a statement.
    pub fn stmt(&mut self, id: StmtId) -> StmtId {
        self.stmt_limited(id, usize::MAX)
    }
}

/// Whether `block` ends in a `continue` the lifter synthesized.
fn ends_in_synthetic_continue(ir: &Ir, block: StmtId) -> bool {
    match ir.block(block).last() {
        Some(&last) => matches!(ir[last], Stmt::Continue { synthetic: true }),
        None => false,
    }
}

/// Whether running `block` can reach its end.
pub(super) fn falls_through(ir: &Ir, block: StmtId) -> bool {
    let Some(&last) = ir.block(block).last() else {
        return true;
    };
    match &ir[last] {
        Stmt::Return { .. } | Stmt::Throw { .. } | Stmt::Break | Stmt::Continue { .. } => false,
        Stmt::Block(_) => falls_through(ir, last),
        Stmt::Conditional {
            then_blk, else_blk, ..
        } => falls_through(ir, *then_blk) || falls_through(ir, *else_blk),
        _ => true,
    }
}

/// Tidy the lifter's synthetic `continue`s in the tail positions of a loop
/// body, where running off the end continues the loop anyway:
///
/// ```text
/// if (c) { a; continue; } b;   ->   if (c) { a; } else { b; }
/// ```
///
/// and a trailing synthetic `continue` is dropped. Recurses into the arms of
/// a trailing conditional and the cases of a trailing switch. Try blocks and
/// `continue`s from the source are left alone.
pub(super) fn fold_loop_tail(ir: &mut Ir, block: StmtId) {
    while ends_in_synthetic_continue(ir, block) {
        ir.block_mut(block).pop();
    }
    let len = ir.block(block).len();
    for i in 0..len {
        let stmt = ir.block(block)[i];
        if i == len - 1 {
            continue;
        }
        let Stmt::Conditional {
            then_blk, else_blk, ..
        } = ir[stmt].clone()
        else {
            continue;
        };
        let true_continues = ends_in_synthetic_continue(ir, then_blk);
        let false_continues = ends_in_synthetic_continue(ir, else_blk);
        if true_continues == false_continues {
            continue;
        }
        let other = if true_continues { else_blk } else { then_blk };
        if !falls_through(ir, other) {
            continue;
        }
        let tail: Vec<StmtId> = ir.block_mut(block).split_off(i + 1);
        ir.block_mut(other).extend(tail);
        break;
    }
    let Some(&last) = ir.block(block).last() else {
        return;
    };
    match ir[last].clone() {
        Stmt::Conditional {
            then_blk, else_blk, ..
        } => {
            fold_loop_tail(ir, then_blk);
            fold_loop_tail(ir, else_blk);
        }
        Stmt::Switch { cases, default, .. } => {
            for (_, b) in cases {
                fold_loop_tail(ir, b);
            }
            fold_loop_tail(ir, default);
        }
        _ => {}
    }
}

#[allow(dead_code)]
const _: u32 = NO_SRC;
