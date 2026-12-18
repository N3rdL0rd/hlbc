//! Opcode -> IR statement lifting (port of `_lift_ops_into_block`).

use std::ops::Range;

use hlbc::opcodes::Opcode;
use hlbc::types::{FunPtr, RefField, RefFun, RefType, Type as Ty};
use hlbc::Resolve;

use super::opinfo::{op_dst, op_write};
use super::{str_of, Lifter, NO_FIELD};
use crate::ir::{ArithOp, BytesKind, CallKind, Const, Expr, ExprId, LocalFlags, LocalId, Stmt, StmtId};

fn arith(op: &Opcode) -> Option<(ArithOp, u32, u32, u32)> {
    use Opcode::*;
    Some(match op {
        Add { dst, a, b } => (ArithOp::Add, dst.0, a.0, b.0),
        Sub { dst, a, b } => (ArithOp::Sub, dst.0, a.0, b.0),
        Mul { dst, a, b } => (ArithOp::Mul, dst.0, a.0, b.0),
        SDiv { dst, a, b } => (ArithOp::SDiv, dst.0, a.0, b.0),
        UDiv { dst, a, b } => (ArithOp::UDiv, dst.0, a.0, b.0),
        SMod { dst, a, b } => (ArithOp::SMod, dst.0, a.0, b.0),
        UMod { dst, a, b } => (ArithOp::UMod, dst.0, a.0, b.0),
        Shl { dst, a, b } => (ArithOp::Shl, dst.0, a.0, b.0),
        SShr { dst, a, b } => (ArithOp::SShr, dst.0, a.0, b.0),
        UShr { dst, a, b } => (ArithOp::UShr, dst.0, a.0, b.0),
        And { dst, a, b } => (ArithOp::And, dst.0, a.0, b.0),
        Or { dst, a, b } => (ArithOp::Or, dst.0, a.0, b.0),
        Xor { dst, a, b } => (ArithOp::Xor, dst.0, a.0, b.0),
        _ => return None,
    })
}

impl<'a> Lifter<'a> {
    /// The local `reg` held before the current op's debug-name split.
    fn src_local(&self, reg: u32) -> LocalId {
        if reg == self.snap_reg {
            self.snap_local
        } else {
            self.cur[reg as usize]
        }
    }

    pub(super) fn e(&mut self, e: Expr) -> ExprId {
        self.ir.push_expr(e)
    }

    pub(super) fn local_expr(&mut self, l: LocalId) -> ExprId {
        self.ir.push_expr(Expr::Local { local: l })
    }

    /// Read operand: the pre-op local of `reg`.
    fn src(&mut self, reg: u32) -> ExprId {
        let l = self.src_local(reg);
        self.local_expr(l)
    }

    /// Destination: the register's current (post-split) local.
    fn dst(&mut self, reg: u32) -> ExprId {
        let l = self.cur[reg as usize];
        self.local_expr(l)
    }

    fn konst(&mut self, c: Const) -> ExprId {
        self.e(Expr::Const { value: c })
    }

    fn assign(&mut self, out: &mut Vec<StmtId>, target: ExprId, value: ExprId) {
        let s = self.ir.push_stmt(Stmt::Assign { target, value });
        out.push(s);
    }

    fn assign_dst(&mut self, out: &mut Vec<StmtId>, dst: u32, value: ExprId) {
        let t = self.dst(dst);
        self.assign(out, t, value);
    }

    /// A call result: discarded for a void destination, assigned otherwise.
    fn emit_call(&mut self, out: &mut Vec<StmtId>, dst: u32, call: ExprId) {
        if self.is_void[dst as usize] {
            let s = self.ir.push_stmt(Stmt::Expr { expr: call });
            out.push(s);
        } else {
            self.assign_dst(out, dst, call);
        }
    }

    fn unlifted(&mut self, out: &mut Vec<StmtId>, idx: usize, dst: Option<u32>) {
        match dst {
            Some(d) => {
                let v = self.e(Expr::Unlifted {
                    op_index: idx as u32,
                    dst_type: Some(self.reg_ty(d)),
                });
                self.assign_dst(out, d, v);
            }
            None => {
                let s = self.ir.push_stmt(Stmt::Unlifted {
                    op_index: idx as u32,
                    dst_type: None,
                });
                out.push(s);
            }
        }
    }

    /// A field of an `Obj`/`Virtual` type: name (a synthesized one for the
    /// hidden interface slots) and type.
    fn data_field(&self, ty: RefType, idx: usize) -> Option<(Box<str>, RefType)> {
        let (name, t) = match &self.code.types[ty.0] {
            Ty::Virtual { fields } => {
                let f = fields.get(idx)?;
                (str_of(self.code, f.name), f.t)
            }
            other => {
                let f = other.get_type_obj()?.fields.get(idx)?;
                (str_of(self.code, f.name), f.t)
            }
        };
        let name: Box<str> = if name.is_empty() {
            format!("__hidden{idx}").into()
        } else {
            name.into()
        };
        Some((name, t))
    }

    fn fun_type(&self, fun: RefFun) -> RefType {
        match self.code.get(fun) {
            FunPtr::Fun(f) => f.t,
            FunPtr::Native(n) => n.t,
        }
    }

    /// Build the `obj.method` field a `CallMethod`/`CallThis`/`VirtualClosure`
    /// operand addresses: a vtable (`pindex`) slot on an `Obj`, a data field
    /// on a `Virtual`.
    fn method_field(&mut self, obj: ExprId, ty: RefType, idx: usize) -> Option<ExprId> {
        let (name, fty): (Box<str>, RefType) = match &self.code.types[ty.0] {
            Ty::Virtual { fields } => {
                let f = fields.get(idx)?;
                (str_of(self.code, f.name).into(), f.t)
            }
            other => {
                let mut cur = other.get_type_obj()?;
                let mut hops = 0;
                let proto = loop {
                    if let Some(p) = cur.protos.iter().find(|p| p.pindex as i64 == idx as i64) {
                        break p;
                    }
                    hops += 1;
                    let sup = cur.super_?;
                    if hops > self.code.types.len() {
                        return None;
                    }
                    cur = self.code.types[sup.0].get_type_obj()?;
                };
                (str_of(self.code, proto.name).into(), self.fun_type(proto.findex))
            }
        };
        Some(self.e(Expr::Field {
            target: obj,
            field: RefField(idx),
            name,
            ty: fty,
            dynamic: false,
        }))
    }

    /// `(null-check op, call op)` when the call's receiver was null-checked
    /// earlier in the block.
    fn receiver_check(&self, op: &Opcode, idx: usize, null_checked: &[(u32, u32)]) -> Option<(u32, u32)> {
        let receiver = match op {
            Opcode::CallMethod { args, .. } => args.first()?.0,
            Opcode::CallClosure { fun, .. } => fun.0,
            Opcode::Call1 { fun, arg0, .. }
            | Opcode::Call2 { fun, arg0, .. }
            | Opcode::Call3 { fun, arg0, .. }
            | Opcode::Call4 { fun, arg0, .. } => {
                if !self.is_method_callee(*fun) {
                    return None;
                }
                arg0.0
            }
            Opcode::CallN { fun, args, .. } => {
                if !self.is_method_callee(*fun) {
                    return None;
                }
                args.first()?.0
            }
            _ => return None,
        };
        let (check, _) = null_checked.iter().rev().find(|(r, _)| *r == receiver)?;
        Some((*check, idx as u32))
    }

    /// A non-static function: its first argument is a receiver.
    fn is_method_callee(&self, fun: RefFun) -> bool {
        matches!(self.code.get(fun), FunPtr::Fun(_)) && !self.img.is_bound(fun)
    }

    /// crashlink's `typeargs.value_type(code, ("r", findex, reg))`: the
    /// recovered value type of the map a register holds. [`None`] means the
    /// register's map type stayed erased.
    fn map_value(&self, reg: u32) -> Option<Box<str>> {
        let node = crate::typeargs::MapNode::Reg {
            findex: self.func.findex.0,
            reg: reg as usize,
            web: -1,
        };
        crate::typeargs::value_type(self.code, Some(&node)).map(Into::into)
    }

    /// `hl.Bytes` accessor kind from a `GetMem`/`SetMem` register type.
    fn bytes_mem_kind(&self, ty: RefType) -> Option<BytesKind> {
        match self.code.types[ty.0] {
            Ty::I32 => Some(BytesKind::I32),
            Ty::F32 => Some(BytesKind::F32),
            Ty::F64 => Some(BytesKind::F64),
            _ => None,
        }
    }

    /// Lift ops `range` of the function into `out` (the straight-line
    /// content of a block).
    pub(super) fn lift_ops(&mut self, range: Range<usize>, out: &mut Vec<StmtId>) {
        let mut null_checked: Vec<(u32, u32)> = Vec::new();
        for idx in range {
            let op = &self.ops[idx];
            let written = op_write(op);
            self.snap_reg = written.unwrap_or(u32::MAX);
            if let Some(w) = written {
                self.snap_local = self.cur[w as usize];
            }
            self.check_assign(idx);
            if matches!(op, Opcode::Label | Opcode::Nop) {
                continue;
            }
            let receiver_check = self.receiver_check(op, idx, &null_checked);
            if let Some(d) = op_dst(op) {
                null_checked.retain(|(r, _)| *r != d);
            }
            let prev = out.len();
            if let Opcode::NullCheck { reg } = op {
                null_checked.push((reg.0, idx as u32));
                continue;
            }
            self.lift_op(idx, op, receiver_check, out);
            if out.len() > prev {
                let stmt = *out.last().unwrap();
                self.ir.set_stmt_src_op(stmt, idx as u32);
                match self.ir[stmt].clone() {
                    Stmt::Assign { value, .. } => {
                        if !matches!(self.ir[value], Expr::Local { .. }) && self.ir.expr_src_op(value).is_none() {
                            self.ir.set_expr_src_op(value, idx as u32);
                        }
                    }
                    Stmt::Expr { expr } => self.ir.set_expr_src_op(expr, idx as u32),
                    _ => {}
                }
            }
            // Re-emit register aliases (`var b = a;` folded into one register).
            if let Some(aliases) = self.names.op_aliases.get(&(idx as u32)) {
                let aliases = aliases.clone();
                for (reg, alias) in aliases {
                    let src_local = self.cur[reg as usize];
                    let taken = (0..self.nregs).any(|i| {
                        i as u32 != reg && self.ir.locals[self.cur[i].0 as usize].name == alias
                    });
                    if taken {
                        continue;
                    }
                    let alias_local = self.new_local(reg, alias, None);
                    let target = self.local_expr(alias_local);
                    let value = self.local_expr(src_local);
                    self.assign(out, target, value);
                    if self.names.alias_takeover.contains(&(idx as u32, reg)) {
                        self.cur[reg as usize] = alias_local;
                    }
                }
            }
        }
    }

    fn lift_op(&mut self, idx: usize, op: &Opcode, rc: Option<(u32, u32)>, out: &mut Vec<StmtId>) {
        use Opcode::*;
        if let Some((aop, dst, a, b)) = arith(op) {
            let left = self.src(a);
            let right = self.src(b);
            let v = self.e(Expr::Arithmetic {
                op: aop,
                left,
                right,
                step: false,
            });
            self.assign_dst(out, dst, v);
            return;
        }
        match op {
            Int { dst, ptr } => {
                let c = self.konst(Const::Int(self.code.ints[ptr.0]));
                self.assign_dst(out, dst.0, c);
            }
            Float { dst, ptr } => {
                let c = self.konst(Const::Float(self.code.floats[ptr.0]));
                self.assign_dst(out, dst.0, c);
            }
            Bool { dst, value } => {
                let c = self.konst(Const::Bool(*value));
                self.assign_dst(out, dst.0, c);
            }
            Bytes { dst, ptr } => {
                let c = self.konst(Const::Bytes(*ptr));
                self.assign_dst(out, dst.0, c);
            }
            String { dst, ptr } => {
                let c = self.konst(Const::Str(*ptr));
                self.assign_dst(out, dst.0, c);
            }
            Null { dst } => {
                let c = self.konst(Const::Null);
                self.assign_dst(out, dst.0, c);
            }
            Call0 { dst, fun } => self.call_fun(out, dst.0, *fun, &[], rc),
            Call1 { dst, fun, arg0 } => self.call_fun(out, dst.0, *fun, &[arg0.0], rc),
            Call2 { dst, fun, arg0, arg1 } => self.call_fun(out, dst.0, *fun, &[arg0.0, arg1.0], rc),
            Call3 {
                dst,
                fun,
                arg0,
                arg1,
                arg2,
            } => self.call_fun(out, dst.0, *fun, &[arg0.0, arg1.0, arg2.0], rc),
            Call4 {
                dst,
                fun,
                arg0,
                arg1,
                arg2,
                arg3,
            } => self.call_fun(out, dst.0, *fun, &[arg0.0, arg1.0, arg2.0, arg3.0], rc),
            CallN { dst, fun, args } => {
                let regs: Vec<u32> = args.iter().map(|r| r.0).collect();
                self.call_fun(out, dst.0, *fun, &regs, rc)
            }
            CallClosure { dst, fun, args } => {
                let target = self.src(fun.0);
                let args: Vec<ExprId> = args.iter().map(|r| self.src(r.0)).collect();
                let dynamic_callee = matches!(self.code.types[self.reg_ty(fun.0).0], Ty::Dyn);
                let call = self.e(Expr::Call {
                    kind: CallKind::Closure,
                    target: Some(target),
                    args,
                    dynamic_callee,
                    receiver_checked: rc,
                    omitted_trailing: 0,
                });
                self.emit_call(out, dst.0, call);
            }
            CallMethod { dst, field, args } | CallThis { dst, field, args } => {
                let is_this = matches!(op, CallThis { .. });
                let (obj_reg, skip) = if is_this {
                    (0u32, 0usize)
                } else if let Some(first) = args.first() {
                    (first.0, 1)
                } else {
                    // A receiver-less CallMethod is malformed; keep it opaque.
                    self.unlifted(out, idx, if self.is_void[dst.0 as usize] { None } else { Some(dst.0) });
                    return;
                };
                let obj = self.src(obj_reg);
                let obj_ty = self.reg_ty(obj_reg);
                match self.method_field(obj, obj_ty, field.0) {
                    Some(target) => {
                        let margs: Vec<ExprId> = args[skip..].iter().map(|r| self.src(r.0)).collect();
                        let call = self.e(Expr::Call {
                            kind: CallKind::Method,
                            target: Some(target),
                            args: margs,
                            dynamic_callee: false,
                            receiver_checked: rc,
                            omitted_trailing: 0,
                        });
                        self.emit_call(out, dst.0, call);
                    }
                    None => self.unlifted(out, idx, if self.is_void[dst.0 as usize] { None } else { Some(dst.0) }),
                }
            }
            Mov { dst, src } => {
                let v = self.src(src.0);
                self.assign_dst(out, dst.0, v);
            }
            GetGlobal { dst, global } => {
                let v = match self.img.enum_global(global.0) {
                    Some((construct, enum_ty)) => self.e(Expr::EnumConstruct {
                        construct,
                        enum_ty,
                        args: Vec::new(),
                    }),
                    None => self.konst(Const::GlobalObj(*global)),
                };
                self.assign_dst(out, dst.0, v);
            }
            SetGlobal { global, src } => {
                // Enum singletons are rebuilt at each read: no effect to keep.
                if self.img.enum_global(global.0).is_some() {
                    return;
                }
                let value = self.src(src.0);
                let target = self.konst(Const::GlobalObj(*global));
                self.assign(out, target, value);
            }
            Field { dst, obj, field } => {
                let oty = self.reg_ty(obj.0);
                match self.data_field(oty, field.0) {
                    Some((name, ty)) => {
                        let target = self.src(obj.0);
                        let v = self.e(Expr::Field {
                            target,
                            field: *field,
                            name,
                            ty,
                            dynamic: false,
                        });
                        self.assign_dst(out, dst.0, v);
                    }
                    None => self.unlifted(out, idx, Some(dst.0)),
                }
            }
            GetThis { dst, field } => {
                let oty = self.reg_ty(0);
                match self.data_field(oty, field.0) {
                    Some((name, ty)) => {
                        let target = self.src(0);
                        let v = self.e(Expr::Field {
                            target,
                            field: *field,
                            name,
                            ty,
                            dynamic: false,
                        });
                        self.assign_dst(out, dst.0, v);
                    }
                    None => self.unlifted(out, idx, Some(dst.0)),
                }
            }
            SetThis { field, src } => {
                let oty = self.reg_ty(0);
                match self.data_field(oty, field.0) {
                    Some((name, ty)) => {
                        let value = self.src(src.0);
                        let target = self.src(0);
                        let f = self.e(Expr::Field {
                            target,
                            field: *field,
                            name,
                            ty,
                            dynamic: false,
                        });
                        self.assign(out, f, value);
                    }
                    None => self.unlifted(out, idx, None),
                }
            }
            SetField { obj, field, src } => {
                let oty = self.reg_ty(obj.0);
                match self.data_field(oty, field.0) {
                    Some((name, ty)) => {
                        let value = self.src(src.0);
                        let target = self.src(obj.0);
                        let f = self.e(Expr::Field {
                            target,
                            field: *field,
                            name,
                            ty,
                            dynamic: false,
                        });
                        self.assign(out, f, value);
                    }
                    None => self.unlifted(out, idx, None),
                }
            }
            New { dst } => {
                let v = self.e(Expr::New {
                    ty: self.reg_ty(dst.0),
                    args: Vec::new(),
                });
                if let Some(value) = self.map_value(dst.0) {
                    self.ir.map_values.insert(v, value);
                }
                self.assign_dst(out, dst.0, v);
            }
            ToSFloat { dst, src } | ToUFloat { dst, src } => {
                let src_local = self.src_local(src.0);
                if matches!(op, ToUFloat { .. }) {
                    self.ir.locals[src_local.0 as usize].flags.set(LocalFlags::UNSIGNED);
                }
                // The result has the destination's float kind (F32 for a Single).
                let dty = self.reg_ty(dst.0);
                let target_ty = if matches!(self.code.types[dty.0], Ty::F32) {
                    dty
                } else {
                    self.img.f64_ty
                };
                let expr = self.local_expr(src_local);
                let v = self.e(Expr::Cast {
                    target_ty,
                    expr,
                    untyped: false,
                    unsafe_: false,
                });
                self.assign_dst(out, dst.0, v);
            }
            ToDyn { dst, src } | ToVirtual { dst, src } | ToInt { dst, src } | SafeCast { dst, src } | UnsafeCast { dst, src } => {
                let expr = self.src(src.0);
                let v = self.e(Expr::Cast {
                    target_ty: self.reg_ty(dst.0),
                    expr,
                    untyped: false,
                    unsafe_: matches!(op, UnsafeCast { .. }),
                });
                // crashlink sets `map_value` on the casts that recover a map
                // value type: ToVirtual, SafeCast and UnsafeCast — not ToDyn
                // or ToInt.
                if matches!(op, ToVirtual { .. } | SafeCast { .. } | UnsafeCast { .. }) {
                    if let Some(value) = self.map_value(dst.0) {
                        self.ir.map_values.insert(v, value);
                    }
                }
                self.assign_dst(out, dst.0, v);
            }
            GetArray { dst, array, index } => {
                let (a, i) = (self.src(array.0), self.src(index.0));
                let v = self.e(Expr::ArrayAccess {
                    array: a,
                    index: i,
                    elem_ty: Some(self.reg_ty(dst.0)),
                    bytes_kind: None,
                });
                self.assign_dst(out, dst.0, v);
            }
            ArraySize { dst, array } => {
                let target = self.src(array.0);
                let v = self.e(Expr::Field {
                    target,
                    field: NO_FIELD,
                    name: "length".into(),
                    ty: self.img.i32_ty,
                    dynamic: false,
                });
                self.assign_dst(out, dst.0, v);
            }
            GetType { dst, src } => {
                let expr = self.src(src.0);
                let v = self.e(Expr::TypeOf {
                    expr,
                    ty: self.reg_ty(dst.0),
                });
                self.assign_dst(out, dst.0, v);
            }
            GetTID { dst, src } => {
                let expr = self.src(src.0);
                let v = self.e(Expr::TypeKind {
                    expr,
                    ty: self.reg_ty(dst.0),
                });
                self.assign_dst(out, dst.0, v);
            }
            Incr { dst } | Decr { dst } => {
                let left = self.src(dst.0);
                let right = self.konst(Const::Int(1));
                let v = self.e(Expr::Arithmetic {
                    op: if matches!(op, Incr { .. }) { ArithOp::Add } else { ArithOp::Sub },
                    left,
                    right,
                    step: true,
                });
                self.assign_dst(out, dst.0, v);
            }
            Neg { dst, src } => {
                let expr = self.src(src.0);
                let v = self.e(Expr::Neg { expr });
                self.assign_dst(out, dst.0, v);
            }
            Not { dst, src } => {
                let expr = self.src(src.0);
                let v = self.e(Expr::Not { expr });
                self.assign_dst(out, dst.0, v);
            }
            GetMem { dst, bytes, index } | GetI16 { dst, bytes, index } | GetI8 { dst, bytes, index } => {
                let kind = match op {
                    GetI16 { .. } => Some(BytesKind::UI16),
                    GetI8 { .. } => Some(BytesKind::UI8),
                    _ => self.bytes_mem_kind(self.reg_ty(dst.0)),
                };
                let (a, i) = (self.src(bytes.0), self.src(index.0));
                let v = self.e(Expr::ArrayAccess {
                    array: a,
                    index: i,
                    elem_ty: Some(self.reg_ty(dst.0)),
                    bytes_kind: kind,
                });
                self.assign_dst(out, dst.0, v);
            }
            SetMem { bytes, index, src } | SetI16 { bytes, index, src } | SetI8 { bytes, index, src } => {
                let kind = match op {
                    SetI16 { .. } => Some(BytesKind::UI16),
                    SetI8 { .. } => Some(BytesKind::UI8),
                    _ => self.bytes_mem_kind(self.reg_ty(src.0)),
                };
                let (a, i, value) = (self.src(bytes.0), self.src(index.0), self.src(src.0));
                let t = self.e(Expr::ArrayAccess {
                    array: a,
                    index: i,
                    elem_ty: Some(self.reg_ty(src.0)),
                    bytes_kind: kind,
                });
                self.assign(out, t, value);
            }
            SetArray { array, index, src } => {
                let (a, i, value) = (self.src(array.0), self.src(index.0), self.src(src.0));
                let t = self.e(Expr::ArrayAccess {
                    array: a,
                    index: i,
                    elem_ty: Some(self.reg_ty(src.0)),
                    bytes_kind: None,
                });
                self.assign(out, t, value);
            }
            DynSet { obj, field, src } => {
                let value = self.src(src.0);
                let target = self.src(obj.0);
                let f = self.e(Expr::Field {
                    target,
                    field: NO_FIELD,
                    name: str_of(self.code, *field).into(),
                    ty: self.reg_ty(src.0),
                    dynamic: true,
                });
                self.assign(out, f, value);
            }
            DynGet { dst, obj, field } => {
                let target = self.src(obj.0);
                let f = self.e(Expr::Field {
                    target,
                    field: NO_FIELD,
                    name: str_of(self.code, *field).into(),
                    ty: self.reg_ty(dst.0),
                    dynamic: true,
                });
                self.assign_dst(out, dst.0, f);
            }
            Type { dst, ty } => {
                let c = self.konst(Const::Type(*ty, None));
                self.assign_dst(out, dst.0, c);
            }
            Ref { dst, src } => {
                let target = self.src(src.0);
                let v = self.e(Expr::RefNew { target });
                self.assign_dst(out, dst.0, v);
            }
            Unref { dst, src } => {
                let reference = self.src(src.0);
                let v = self.e(Expr::RefGet { reference });
                self.assign_dst(out, dst.0, v);
            }
            Setref { dst, value } => {
                let reference = self.dst(dst.0);
                let value = self.src(value.0);
                let s = self.ir.push_stmt(Stmt::RefSet { reference, value });
                out.push(s);
            }
            StaticClosure { dst, fun } => {
                let c = self.konst(Const::Fun(*fun));
                self.assign_dst(out, dst.0, c);
            }
            InstanceClosure { dst, fun, obj } => {
                let target = self.src(obj.0);
                let anonymous = self.is_anonymous_function(*fun);
                let v = if anonymous {
                    self.e(Expr::BoundClosure { fun: *fun, obj: target })
                } else {
                    let name: Box<str> = match self.img.member_name(*fun) {
                        Some(n) => str_of(self.code, n).into(),
                        None => match self.code.get(*fun) {
                            FunPtr::Native(n) => str_of(self.code, n.name).into(),
                            FunPtr::Fun(_) => "<none>".into(),
                        },
                    };
                    self.e(Expr::Field {
                        target,
                        field: NO_FIELD,
                        name,
                        ty: self.reg_ty(dst.0),
                        dynamic: false,
                    })
                };
                self.assign_dst(out, dst.0, v);
            }
            VirtualClosure { dst, obj, field } => {
                let target = self.src(obj.0);
                let oty = self.reg_ty(obj.0);
                match self.method_field(target, oty, field.0 as usize) {
                    Some(f) => {
                        // Unlike InstanceClosure, this opcode means the
                        // original Haxe source resolved the closure through a
                        // statically-typed receiver that required virtual
                        // dispatch (e.g. the receiver was typed as a base
                        // class). The lifted local's type is the concrete
                        // allocated type, which would make the recompiled
                        // closure bind directly instead of virtually — record
                        // the declaring function so pseudo-rendering can widen
                        // the receiver's declared type back to where dispatch
                        // is virtual (crashlink `virtual_dispatch_fun`).
                        if let Some(obj_def) = self.code.types[oty.0].get_type_obj() {
                            if let Some(proto) =
                                crate::typeargs::proto_by_pindex(self.code, obj_def, RefField(field.0 as usize))
                            {
                                if let FunPtr::Fun(_) = self.code.get(proto.findex) {
                                    self.ir.virtual_dispatch.insert(f, proto.findex);
                                }
                            }
                        }
                        self.assign_dst(out, dst.0, f);
                    }
                    None => self.unlifted(out, idx, Some(dst.0)),
                }
            }
            EnumIndex { dst, value } => {
                let value = self.src(value.0);
                let v = self.e(Expr::EnumIndex { value });
                self.assign_dst(out, dst.0, v);
            }
            MakeEnum { dst, construct, args } => {
                let args: Vec<ExprId> = args.iter().map(|r| self.src(r.0)).collect();
                let v = self.e(Expr::EnumConstruct {
                    construct: *construct,
                    enum_ty: self.reg_ty(dst.0),
                    args,
                });
                self.assign_dst(out, dst.0, v);
            }
            EnumAlloc { dst, construct } => {
                let v = self.e(Expr::EnumConstruct {
                    construct: *construct,
                    enum_ty: self.reg_ty(dst.0),
                    args: Vec::new(),
                });
                self.assign_dst(out, dst.0, v);
            }
            EnumField {
                dst,
                value,
                construct,
                field,
            } => {
                let enum_ty = self.reg_ty(value.0);
                let param = match &self.code.types[enum_ty.0] {
                    Ty::Enum { constructs, .. } => constructs
                        .get(construct.0)
                        .and_then(|c| c.params.get(field.0))
                        .copied(),
                    _ => None,
                };
                match param {
                    Some(ty) => {
                        let value = self.src(value.0);
                        let v = self.e(Expr::EnumField {
                            value,
                            name: format!("param{}", field.0).into(),
                            ty,
                            constructor: Some(construct.0 as u32),
                        });
                        self.assign_dst(out, dst.0, v);
                    }
                    None => self.unlifted(out, idx, Some(dst.0)),
                }
            }
            SetEnumField { value, field, src } => {
                let enum_ty = self.reg_ty(value.0);
                // No construct operand: the only construct of a singleton enum,
                // else the first one with a parameter at this index.
                let param = match &self.code.types[enum_ty.0] {
                    Ty::Enum { constructs, .. } => {
                        let c = if constructs.len() == 1 {
                            constructs.first()
                        } else {
                            constructs.iter().find(|c| field.0 < c.params.len())
                        };
                        c.and_then(|c| c.params.get(field.0)).copied()
                    }
                    _ => None,
                };
                match param {
                    Some(ty) => {
                        let src_e = self.src(src.0);
                        let value = self.src(value.0);
                        let t = self.e(Expr::EnumField {
                            value,
                            name: format!("param{}", field.0).into(),
                            ty,
                            constructor: None,
                        });
                        self.assign(out, t, src_e);
                    }
                    None => self.unlifted(out, idx, None),
                }
            }
            _ => {
                let dst = op_dst(op);
                self.unlifted(out, idx, dst);
            }
        }
    }

    fn call_fun(&mut self, out: &mut Vec<StmtId>, dst: u32, fun: RefFun, args: &[u32], rc: Option<(u32, u32)>) {
        let target = self.konst(Const::Fun(fun));
        let args: Vec<ExprId> = args.iter().map(|&r| self.src(r)).collect();
        let call = self.e(Expr::Call {
            kind: CallKind::Func,
            target: Some(target),
            args,
            dynamic_callee: false,
            receiver_checked: rc,
            omitted_trailing: 0,
        });
        self.emit_call(out, dst, call);
    }
}
