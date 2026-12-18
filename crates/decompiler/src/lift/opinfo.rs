//! Operand queries over [`Opcode`]: which registers an op reads and writes,
//! and which ops steer control flow.

use hlbc::opcodes::Opcode;

/// The register named by the op's `dst` operand, if it has one. For `Setref`,
/// `Incr` and `Decr` this register is also read.
pub(crate) fn op_dst(op: &Opcode) -> Option<u32> {
    use Opcode::*;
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
        | Setref { dst, .. }
        | MakeEnum { dst, .. }
        | EnumAlloc { dst, .. }
        | EnumIndex { dst, .. }
        | EnumField { dst, .. }
        | RefData { dst, .. }
        | RefOffset { dst, .. } => Some(dst.0),
        _ => None,
    }
}

/// The register the op overwrites (`Setref` writes *through* its `dst`).
pub(crate) fn op_write(op: &Opcode) -> Option<u32> {
    if matches!(op, Opcode::Setref { .. }) {
        None
    } else {
        op_dst(op)
    }
}

/// Whether `dst` is also an input of the op.
fn dst_is_read(op: &Opcode) -> bool {
    matches!(
        op,
        Opcode::Setref { .. } | Opcode::Incr { .. } | Opcode::Decr { .. }
    )
}

/// Call `f` for each register the op reads (`dst` too for `Setref`/`Incr`/
/// `Decr`). `EndTrap`'s operand is the trap's exception register, not a read,
/// unless `endtrap` is set (the liveness solver counts it, like crashlink).
pub(crate) fn op_reads(op: &Opcode, endtrap: bool, mut f: impl FnMut(u32)) {
    use Opcode::*;
    if dst_is_read(op) {
        if let Some(d) = op_dst(op) {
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
        EndTrap { exc } => {
            if endtrap {
                f(exc.0)
            }
        }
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

/// Whether the op is a conditional jump (`JTrue`..`JNotEq`, not `JAlways`).
pub(crate) fn is_conditional(op: &Opcode) -> bool {
    use Opcode::*;
    matches!(
        op,
        JTrue { .. }
            | JFalse { .. }
            | JNull { .. }
            | JNotNull { .. }
            | JSLt { .. }
            | JSGte { .. }
            | JSGt { .. }
            | JSLte { .. }
            | JULt { .. }
            | JUGte { .. }
            | JNotLt { .. }
            | JNotGte { .. }
            | JEq { .. }
            | JNotEq { .. }
    )
}

/// Whether the op ends a block's straight-line content and is lifted through
/// control-flow handling rather than as a statement.
pub(crate) fn is_control_flow(op: &Opcode) -> bool {
    is_conditional(op)
        || matches!(
            op,
            Opcode::Switch { .. }
                | Opcode::Ret { .. }
                | Opcode::JAlways { .. }
                | Opcode::Throw { .. }
                | Opcode::Rethrow { .. }
                | Opcode::Trap { .. }
                | Opcode::EndTrap { .. }
        )
}

/// Whether the op is a plain arithmetic/bitwise op with `a`, `b` operands.
pub(crate) fn arith_operands(op: &Opcode) -> Option<(u32, u32, u32)> {
    use Opcode::*;
    match op {
        Add { dst, a, b }
        | Sub { dst, a, b }
        | Mul { dst, a, b }
        | SDiv { dst, a, b }
        | UDiv { dst, a, b }
        | SMod { dst, a, b }
        | UMod { dst, a, b }
        | Shl { dst, a, b }
        | SShr { dst, a, b }
        | UShr { dst, a, b }
        | And { dst, a, b }
        | Or { dst, a, b }
        | Xor { dst, a, b } => Some((dst.0, a.0, b.0)),
        _ => None,
    }
}
