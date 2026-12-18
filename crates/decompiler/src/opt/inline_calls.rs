//! Recovery of calls to inline functions, ported from crashlink's
//! `decomp/inline_calls.py` (with the `decomp/inlines.py` position finder and
//! `stdlib/inline.py`'s std table).
//!
//! Haxe copies an `inline` function's body into every caller. With default
//! dead-code elimination the function itself stays in the bytecode and
//! nothing calls it directly: it is a *template*. Its decompiled body, with
//! parameters as placeholders, is matched against the IR of other functions
//! and each copy is put back as [`Expr::InlineCall`] / [`Expr::Call`].
//!
//! Debug positions can't find the tiny ones (HL stamps every opcode with the
//! position of the last operand it evaluated, so an operation whose operands
//! are all substituted arguments carries the caller's line). Matching the
//! body works either way; positions only add confidence.
//!
//! Pipeline slot: `InlineCallRecovery`, at the very end of the pass list
//! (after `GuardClauseNormalizer`, before `PosInfosFolder`).

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};

use hlbc::opcodes::Opcode;
use hlbc::types::{FunPtr, Function, RefFun, RefString, RefType, Type};
use hlbc::{Bytecode, Resolve};
use rayon::prelude::*;

use super::util::*;
use super::PassCtx;
use crate::ir::*;
use crate::lift::{lift_with, ImageIndex, NO_FIELD};

// ---------------------------------------------------------------------------
// Constants (inline_calls.py / inlines.py)
// ---------------------------------------------------------------------------

/// Bodies larger than this (in opcodes) are not worth decompiling as templates.
const MAX_TEMPLATE_OPS: usize = 60;
/// A match needs this much structure unless debug positions confirm it.
const MIN_UNCONFIRMED_WEIGHT: i64 = 2;
/// Lines further apart than this within one site belong to different bodies.
const BODY_LINE_GAP: i64 = 12;
/// At most this many caller-positioned opcodes may sit between two parts of
/// one copy.
const MAX_ARGUMENT_OPS: i64 = 12;
/// Copies of a function to see before rebuilding it.
const MIN_REBUILD_COPIES: usize = 2;
/// Hosts larger than this aren't decompiled just to read a copy out of them.
const MAX_REBUILD_HOST_OPS: usize = 2000;

/// Methods the runtime or std library call by name, never through a Call opcode.
const CALLED_BY_NAME: &[&str] = &[
    "toString",
    "__string",
    "__compare",
    "__cast",
    "__get_field",
    "__set_field",
    "hashCode",
];

// ---------------------------------------------------------------------------
// Opcode operand tables (inlines.py `_reads`/`_writes`/`_jump_targets`/
// `_canonical`, driven by crashlink's opcodes.py kind table)
// ---------------------------------------------------------------------------

/// Operand kinds holding a value that can differ from call site to call site
/// (`_VALUE_KINDS`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ValKind {
    Int,
    Float,
    Str,
    Bytes,
    Bool,
}

impl ValKind {
    /// The kind string `_canonical` emits (must equal the opcodes.py kind).
    fn tag(self) -> &'static str {
        match self {
            ValKind::Int => "RefInt",
            ValKind::Float => "RefFloat",
            ValKind::Str => "RefString",
            ValKind::Bytes => "RefBytes",
            ValKind::Bool => "InlineBool",
        }
    }
}

/// One operand of an opcode, in declaration order.
#[derive(Clone)]
struct Operand {
    name: &'static str,
    /// Registers read by this operand (Reg or Regs).
    regs: Vec<u32>,
    /// Jump targets (`index + offset + 1`) for jump operands.
    jumps: Vec<i64>,
    /// Value-operand kind, when it is one.
    value: Option<ValKind>,
    /// The Ref* index of a value operand.
    index: usize,
    /// The resolved text of an Other operand (`str(operand.value)`).
    other: String,
}

impl Operand {
    fn reg(name: &'static str, r: u32) -> Operand {
        Operand {
            name,
            regs: vec![r],
            jumps: Vec::new(),
            value: None,
            index: 0,
            other: String::new(),
        }
    }
    fn regs(name: &'static str, rs: &[hlbc::types::Reg]) -> Operand {
        Operand {
            name,
            regs: rs.iter().map(|r| r.0).collect(),
            jumps: Vec::new(),
            value: None,
            index: 0,
            other: String::new(),
        }
    }
    fn value(name: &'static str, kind: ValKind, index: usize) -> Operand {
        Operand {
            name,
            regs: Vec::new(),
            jumps: Vec::new(),
            value: Some(kind),
            index,
            other: String::new(),
        }
    }
    /// A non-register, non-value, non-jump operand (`RefField`, `RefType`,
    /// `InlineInt`, ...): `str(operand.value)`.
    fn other(name: &'static str, text: String) -> Operand {
        Operand {
            name,
            regs: Vec::new(),
            jumps: Vec::new(),
            value: None,
            index: 0,
            other: text,
        }
    }
    fn jump(name: &'static str, targets: Vec<i64>) -> Operand {
        Operand {
            name,
            regs: Vec::new(),
            jumps: targets,
            value: None,
            index: 0,
            other: String::new(),
        }
    }
}

fn j1(index: usize, off: i32) -> i64 {
    index as i64 + off as i64 + 1
}
fn jn(index: usize, offs: &[i32]) -> Vec<i64> {
    offs.iter().map(|&o| j1(index, o)).collect()
}
fn idx(x: usize) -> String {
    x.to_string()
}

/// Every register operand an opcode reads (`dst` included for
/// Setref/Incr/Decr), mirroring crashlink's `_reads`.
fn op_reads(op: &Opcode, out: &mut Vec<u32>) {
    use Opcode::*;
    // `dst` is read only by these.
    match op {
        Setref { dst, .. } | Incr { dst } | Decr { dst } => out.push(dst.0),
        _ => {}
    }
    macro_rules! r {
        ($x:expr) => {
            out.push($x.0)
        };
    }
    macro_rules! rs {
        ($xs:expr) => {
            out.extend($xs.iter().map(|x| x.0))
        };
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
        | RefData { src, .. } => r!(src),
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
            r!(a);
            r!(b);
        }
        Call1 { arg0, .. } => r!(arg0),
        Call2 { arg0, arg1, .. } => {
            r!(arg0);
            r!(arg1);
        }
        Call3 {
            arg0, arg1, arg2, ..
        } => {
            r!(arg0);
            r!(arg1);
            r!(arg2);
        }
        Call4 {
            arg0,
            arg1,
            arg2,
            arg3,
            ..
        } => {
            r!(arg0);
            r!(arg1);
            r!(arg2);
            r!(arg3);
        }
        CallN { args, .. }
        | CallMethod { args, .. }
        | CallThis { args, .. }
        | MakeEnum { args, .. } => rs!(args),
        CallClosure { fun, args, .. } => {
            r!(fun);
            rs!(args);
        }
        InstanceClosure { obj, .. }
        | VirtualClosure { obj, .. }
        | Field { obj, .. }
        | DynGet { obj, .. } => r!(obj),
        SetField { obj, src, .. } | DynSet { obj, src, .. } => {
            r!(obj);
            r!(src);
        }
        JTrue { cond, .. } | JFalse { cond, .. } => r!(cond),
        JNull { reg, .. } | JNotNull { reg, .. } | Switch { reg, .. } | NullCheck { reg } => r!(reg),
        Ret { ret } => r!(ret),
        Throw { exc } | Rethrow { exc } | Trap { exc, .. } | EndTrap { exc } => r!(exc),
        GetI8 { bytes, index, .. }
        | GetI16 { bytes, index, .. }
        | GetMem { bytes, index, .. } => {
            r!(bytes);
            r!(index);
        }
        GetArray { array, index, .. } => {
            r!(array);
            r!(index);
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
            r!(bytes);
            r!(index);
            r!(src);
        }
        SetArray {
            array, index, src, ..
        } => {
            r!(array);
            r!(index);
            r!(src);
        }
        ArraySize { array, .. } => r!(array),
        Setref { value, .. } => r!(value),
        EnumIndex { value, .. } | EnumField { value, .. } => r!(value),
        SetEnumField { value, src, .. } => {
            r!(value);
            r!(src);
        }
        RefOffset { reg, offset, .. } => {
            r!(reg);
            r!(offset);
        }
        Prefetch { value, .. } => r!(value),
        Asm { reg, .. } => r!(reg),
        _ => {}
    }
}

fn reads_of(op: &Opcode) -> Vec<u32> {
    let mut out = Vec::new();
    op_reads(op, &mut out);
    out
}

/// The register an opcode overwrites (`Setref` writes *through* its `dst`).
fn op_write(op: &Opcode) -> Option<u32> {
    use Opcode::*;
    if matches!(op, Setref { .. }) {
        return None;
    }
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
    dst
}

/// The operands of `op` in declaration order, mirroring `op.df.items()` with
/// crashlink's opcodes.py kinds.
fn operands(op: &Opcode, index: usize) -> Vec<Operand> {
    use Opcode::*;
    let j = |off: hlbc::types::JumpOffset| vec![j1(index, off)];
    match op {
        Mov { dst, src } => vec![Operand::reg("dst", dst.0), Operand::reg("src", src.0)],
        Int { dst, ptr } => vec![
            Operand::reg("dst", dst.0),
            Operand::value("ptr", ValKind::Int, ptr.0),
        ],
        Float { dst, ptr } => vec![
            Operand::reg("dst", dst.0),
            Operand::value("ptr", ValKind::Float, ptr.0),
        ],
        Bool { dst, value } => vec![
            Operand::reg("dst", dst.0),
            Operand::value("value", ValKind::Bool, *value as usize),
        ],
        Bytes { dst, ptr } => vec![
            Operand::reg("dst", dst.0),
            Operand::value("ptr", ValKind::Bytes, ptr.0),
        ],
        String { dst, ptr } => vec![
            Operand::reg("dst", dst.0),
            Operand::value("ptr", ValKind::Str, ptr.0),
        ],
        Null { dst } => vec![Operand::reg("dst", dst.0)],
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
        | Xor { dst, a, b } => vec![
            Operand::reg("dst", dst.0),
            Operand::reg("a", a.0),
            Operand::reg("b", b.0),
        ],
        Neg { dst, src } | Not { dst, src } => {
            vec![Operand::reg("dst", dst.0), Operand::reg("src", src.0)]
        }
        Incr { dst } | Decr { dst } => vec![Operand::reg("dst", dst.0)],
        Call0 { dst, fun } => vec![
            Operand::reg("dst", dst.0),
            Operand::other("fun", idx(fun.0)),
        ],
        Call1 { dst, fun, arg0 } => vec![
            Operand::reg("dst", dst.0),
            Operand::other("fun", idx(fun.0)),
            Operand::reg("arg0", arg0.0),
        ],
        Call2 { dst, fun, arg0, arg1 } => vec![
            Operand::reg("dst", dst.0),
            Operand::other("fun", idx(fun.0)),
            Operand::reg("arg0", arg0.0),
            Operand::reg("arg1", arg1.0),
        ],
        Call3 {
            dst,
            fun,
            arg0,
            arg1,
            arg2,
        } => vec![
            Operand::reg("dst", dst.0),
            Operand::other("fun", idx(fun.0)),
            Operand::reg("arg0", arg0.0),
            Operand::reg("arg1", arg1.0),
            Operand::reg("arg2", arg2.0),
        ],
        Call4 {
            dst,
            fun,
            arg0,
            arg1,
            arg2,
            arg3,
        } => vec![
            Operand::reg("dst", dst.0),
            Operand::other("fun", idx(fun.0)),
            Operand::reg("arg0", arg0.0),
            Operand::reg("arg1", arg1.0),
            Operand::reg("arg2", arg2.0),
            Operand::reg("arg3", arg3.0),
        ],
        CallN { dst, fun, args } => vec![
            Operand::reg("dst", dst.0),
            Operand::other("fun", idx(fun.0)),
            Operand::regs("args", args),
        ],
        CallMethod { dst, field, args } | CallThis { dst, field, args } => vec![
            Operand::reg("dst", dst.0),
            Operand::other("field", idx(field.0)),
            Operand::regs("args", args),
        ],
        CallClosure { dst, fun, args } => vec![
            Operand::reg("dst", dst.0),
            Operand::reg("fun", fun.0),
            Operand::regs("args", args),
        ],
        StaticClosure { dst, fun } => vec![
            Operand::reg("dst", dst.0),
            Operand::other("fun", idx(fun.0)),
        ],
        InstanceClosure { dst, fun, obj } => vec![
            Operand::reg("dst", dst.0),
            Operand::other("fun", idx(fun.0)),
            Operand::reg("obj", obj.0),
        ],
        // hlbc reads the pindex operand as Reg; it is a field index, not a
        // register read (crashlink kinds it RefField).
        VirtualClosure { dst, obj, field } => vec![
            Operand::reg("dst", dst.0),
            Operand::reg("obj", obj.0),
            Operand::other("field", idx(field.0 as usize)),
        ],
        GetGlobal { dst, global } => vec![
            Operand::reg("dst", dst.0),
            Operand::other("global", idx(global.0)),
        ],
        SetGlobal { global, src } => vec![
            Operand::other("global", idx(global.0)),
            Operand::reg("src", src.0),
        ],
        Field { dst, obj, field } => vec![
            Operand::reg("dst", dst.0),
            Operand::reg("obj", obj.0),
            Operand::other("field", idx(field.0)),
        ],
        SetField { obj, field, src } => vec![
            Operand::reg("obj", obj.0),
            Operand::other("field", idx(field.0)),
            Operand::reg("src", src.0),
        ],
        GetThis { dst, field } => vec![
            Operand::reg("dst", dst.0),
            Operand::other("field", idx(field.0)),
        ],
        SetThis { field, src } => vec![
            Operand::other("field", idx(field.0)),
            Operand::reg("src", src.0),
        ],
        DynGet { dst, obj, field } => vec![
            Operand::reg("dst", dst.0),
            Operand::reg("obj", obj.0),
            Operand::value("field", ValKind::Str, field.0),
        ],
        DynSet { obj, field, src } => vec![
            Operand::reg("obj", obj.0),
            Operand::value("field", ValKind::Str, field.0),
            Operand::reg("src", src.0),
        ],
        JTrue { cond, offset } | JFalse { cond, offset } => vec![
            Operand::reg("cond", cond.0),
            Operand::jump("offset", j(*offset)),
        ],
        JNull { reg, offset } | JNotNull { reg, offset } => vec![
            Operand::reg("reg", reg.0),
            Operand::jump("offset", j(*offset)),
        ],
        JSLt { a, b, offset }
        | JSGte { a, b, offset }
        | JSGt { a, b, offset }
        | JSLte { a, b, offset }
        | JULt { a, b, offset }
        | JUGte { a, b, offset }
        | JNotLt { a, b, offset }
        | JNotGte { a, b, offset }
        | JEq { a, b, offset }
        | JNotEq { a, b, offset } => vec![
            Operand::reg("a", a.0),
            Operand::reg("b", b.0),
            Operand::jump("offset", j(*offset)),
        ],
        JAlways { offset } => vec![Operand::jump("offset", j(*offset))],
        ToDyn { dst, src }
        | ToSFloat { dst, src }
        | ToUFloat { dst, src }
        | ToInt { dst, src }
        | SafeCast { dst, src }
        | UnsafeCast { dst, src }
        | ToVirtual { dst, src }
        | GetType { dst, src }
        | GetTID { dst, src }
        | Ref { dst, src }
        | Unref { dst, src }
        | RefData { dst, src } => vec![Operand::reg("dst", dst.0), Operand::reg("src", src.0)],
        Label | Assert | Nop => Vec::new(),
        Ret { ret } => vec![Operand::reg("ret", ret.0)],
        Throw { exc } | Rethrow { exc } => vec![Operand::reg("exc", exc.0)],
        Switch { reg, offsets, end } => vec![
            Operand::reg("reg", reg.0),
            Operand::jump("offsets", jn(index, offsets)),
            Operand::jump("end", j(*end)),
        ],
        NullCheck { reg } => vec![Operand::reg("reg", reg.0)],
        Trap { exc, offset } => vec![
            Operand::reg("exc", exc.0),
            Operand::jump("offset", j(*offset)),
        ],
        EndTrap { exc } => vec![Operand::reg("exc", exc.0)],
        GetI8 { dst, bytes, index: ix }
        | GetI16 { dst, bytes, index: ix }
        | GetMem { dst, bytes, index: ix } => vec![
            Operand::reg("dst", dst.0),
            Operand::reg("bytes", bytes.0),
            Operand::reg("index", ix.0),
        ],
        GetArray { dst, array, index: ix } => vec![
            Operand::reg("dst", dst.0),
            Operand::reg("array", array.0),
            Operand::reg("index", ix.0),
        ],
        SetI8 {
            bytes,
            index: ix,
            src,
        }
        | SetI16 {
            bytes,
            index: ix,
            src,
        }
        | SetMem {
            bytes,
            index: ix,
            src,
        } => vec![
            Operand::reg("bytes", bytes.0),
            Operand::reg("index", ix.0),
            Operand::reg("src", src.0),
        ],
        SetArray {
            array,
            index: ix,
            src,
        } => vec![
            Operand::reg("array", array.0),
            Operand::reg("index", ix.0),
            Operand::reg("src", src.0),
        ],
        New { dst } => vec![Operand::reg("dst", dst.0)],
        ArraySize { dst, array } => vec![Operand::reg("dst", dst.0), Operand::reg("array", array.0)],
        Type { dst, ty } => vec![
            Operand::reg("dst", dst.0),
            Operand::other("ty", idx(ty.0)),
        ],
        Setref { dst, value } => vec![Operand::reg("dst", dst.0), Operand::reg("value", value.0)],
        MakeEnum { dst, construct, args } => vec![
            Operand::reg("dst", dst.0),
            Operand::other("construct", idx(construct.0)),
            Operand::regs("args", args),
        ],
        EnumAlloc { dst, construct } => vec![
            Operand::reg("dst", dst.0),
            Operand::other("construct", idx(construct.0)),
        ],
        EnumIndex { dst, value } => vec![Operand::reg("dst", dst.0), Operand::reg("value", value.0)],
        EnumField {
            dst,
            value,
            construct,
            field,
        } => vec![
            Operand::reg("dst", dst.0),
            Operand::reg("value", value.0),
            Operand::other("construct", idx(construct.0)),
            Operand::other("field", idx(field.0)),
        ],
        SetEnumField { value, field, src } => vec![
            Operand::reg("value", value.0),
            Operand::other("field", idx(field.0)),
            Operand::reg("src", src.0),
        ],
        RefOffset { dst, reg, offset } => vec![
            Operand::reg("dst", dst.0),
            Operand::reg("reg", reg.0),
            Operand::reg("offset", offset.0),
        ],
        Prefetch {
            value,
            field,
            mode,
        } => vec![
            Operand::reg("value", value.0),
            Operand::other("field", idx(field.0)),
            Operand::other("mode", mode.to_string()),
        ],
        Asm { mode, value, reg } => vec![
            Operand::other("mode", mode.to_string()),
            Operand::other("value", value.to_string()),
            Operand::reg("reg", reg.0),
        ],
    }
}

// ---------------------------------------------------------------------------
// Shared small helpers
// ---------------------------------------------------------------------------

/// `destaticify` from crashlink core.py.
fn destaticify(s: &str) -> String {
    let (path, class_name) = match s.rfind('.') {
        Some(i) => (&s[..i], &s[i + 1..]),
        None => ("", s),
    };
    let class_name = class_name.trim_start_matches('$');
    let path = if path.starts_with('_') && !path.contains('.') {
        ""
    } else {
        path
    };
    if path.is_empty() {
        class_name.to_string()
    } else {
        format!("{path}.{class_name}")
    }
}

fn str_of(code: &Bytecode, s: RefString) -> &str {
    code.strings.get(s.0).map(|s| &**s).unwrap_or("")
}

fn obj_name(code: &Bytecode, ty: RefType) -> String {
    ty.as_obj(code)
        .map(|o| o.name(code).to_string())
        .unwrap_or_default()
}

/// `is_static_name`: last qualifier of a name starts with `$`.
fn is_static_name(s: &str) -> bool {
    s.rsplit('.').next().is_some_and(|n| n.starts_with('$'))
}

/// `code.full_func_name`: `Owner.name` for members, the bare name otherwise,
/// `lib.name` for natives. Memberless functions report their (usually empty)
/// debug name, matching crashlink's `<none>` closely enough for path maths.
fn full_name(code: &Bytecode, fun: RefFun) -> String {
    match code.get(fun) {
        FunPtr::Native(n) => format!("{}.{}", n.lib(code), n.name(code)),
        FunPtr::Fun(f) => match f.parent {
            Some(p) => format!("{}.{}", obj_name(code, p), f.name(code)),
            None => f.name(code).to_string(),
        },
    }
}

/// Candidate source paths of `func`'s class, from its qualified name
/// (inlines.py `_class_paths`).
fn class_paths(code: &Bytecode, func: &Function) -> Vec<String> {
    let name = full_name(code, func.findex);
    if name == "<none>" || !name.contains('.') {
        return Vec::new();
    }
    let parts: Vec<String> = name
        .split('.')
        .take(name.split('.').count() - 1)
        .map(|p| p.trim_start_matches('$').to_string())
        .collect();
    let mut paths = Vec::new();
    // `pkg._Module.Type` is a private type of module `pkg/Module.hx`.
    for (i, part) in parts.iter().enumerate().take(parts.len().saturating_sub(1)) {
        if part.starts_with('_') {
            let mut segs: Vec<&str> = parts[..i].iter().map(|s| s.as_str()).collect();
            segs.push(&part[1..]);
            paths.push(format!("{}.hx", segs.join("/")));
            break;
        }
    }
    paths.push(format!("{}.hx", parts.join("/")));
    paths
}

// ---------------------------------------------------------------------------
// inlines.py: InlineFinder
// ---------------------------------------------------------------------------

/// `compiler` for the compiler's `?` file, `macro` for macro sources, else `source`.
fn file_kind(path: &str) -> &'static str {
    if path == "?" {
        "compiler"
    } else if path.contains("/macro/")
        || path.starts_with("macro/")
        || path
            .rsplit('/')
            .next()
            .is_some_and(|n| n == "Macro.hx" || n == "Macros.hx")
    {
        "macro"
    } else {
        "source"
    }
}

#[derive(Clone, Debug)]
struct InlineSite {
    findex: usize,
    /// Inclusive opcode range of the copy.
    end: usize,
    /// Debug file index and line span of the inlined function's own lines.
    file: usize,
    first_line: i64,
    last_line: i64,
    /// Opcodes of the copy, in order.
    ops: Vec<usize>,
    /// Registers the body reads before writing them (its arguments).
    inputs: Vec<u32>,
    /// The copy is the caller's entire code.
    whole_function: bool,
}

#[derive(Clone, Debug)]
struct InlinedFunction {
    file: usize,
    path: String,
    kind: &'static str,
    first_line: i64,
    last_line: i64,
    sites: Vec<InlineSite>,
    /// A function still in the bytecode whose own lines are these.
    real_name: Option<String>,
}

/// One canonical opcode of a shape: name plus ordered (operand, value) pairs.
type CanonOp = (String, Vec<(String, String)>);

#[derive(Clone, Debug)]
struct Shape {
    /// Members of this shape, in site order: (site, its constants in order).
    members: Vec<(InlineSite, Vec<(String, String)>)>,
    /// (index among the body's constants, where, distinct values) per-site.
    varying_constants: Vec<(usize, String, Vec<String>)>,
}

impl Shape {
    fn sites(&self) -> impl Iterator<Item = &InlineSite> {
        self.members.iter().map(|m| &m.0)
    }
}

struct InlineFinder<'a> {
    code: &'a Bytecode,
    files: Vec<String>,
    kinds: Vec<&'static str>,
    /// Every trailing run of path components -> file indices.
    by_suffix: HashMap<String, Vec<usize>>,
    homes: HashMap<usize, Option<usize>>,
    /// Functions whose home file matched their class path (not a guess).
    named_homes: HashSet<usize>,
    spans: Option<HashMap<usize, Vec<(i64, i64, String)>>>,
    found: Option<Vec<InlinedFunction>>,
    shapes: HashMap<(usize, i64), Vec<Shape>>,
}

impl<'a> InlineFinder<'a> {
    fn new(code: &'a Bytecode) -> Option<InlineFinder<'a>> {
        let files: Vec<String> = code
            .debug_files
            .as_ref()?
            .iter()
            .map(|f| f.to_string())
            .collect();
        let kinds: Vec<&'static str> = files.iter().map(|p| file_kind(p)).collect();
        let mut by_suffix: HashMap<String, Vec<usize>> = HashMap::new();
        for (index, path) in files.iter().enumerate() {
            let path = path.replace('\\', "/");
            let parts: Vec<&str> = path.split('/').collect();
            for i in 0..parts.len() {
                by_suffix
                    .entry(parts[i..].join("/"))
                    .or_default()
                    .push(index);
            }
        }
        Some(InlineFinder {
            code,
            files,
            kinds,
            by_suffix,
            homes: HashMap::new(),
            named_homes: HashSet::new(),
            spans: None,
            found: None,
            shapes: HashMap::new(),
        })
    }

    /// Debug file index holding `func`'s own code (`home_file`).
    fn home_file(&mut self, func: &Function) -> Option<usize> {
        let key = func.findex.0;
        if let Some(h) = self.homes.get(&key) {
            return *h;
        }
        let empty: Vec<(usize, usize)> = Vec::new();
        let refs: &[(usize, usize)] = func.debug_info.as_deref().unwrap_or(&empty);
        let mut home = None;
        if !refs.is_empty() {
            // File counts in first-seen order (Counter.most_common ties break
            // by first occurrence).
            let mut counts: Vec<(usize, usize)> = Vec::new();
            for &(f, _) in refs {
                match counts.iter_mut().find(|(k, _)| *k == f) {
                    Some(e) => e.1 += 1,
                    None => counts.push((f, 1)),
                }
            }
            let count_of = |counts: &[(usize, usize)], f: usize| -> usize {
                counts
                    .iter()
                    .find(|(k, _)| *k == f)
                    .map(|(_, c)| *c)
                    .unwrap_or(0)
            };
            // First item with the maximal count.
            let most_common = |items: &[usize], counts: &[(usize, usize)]| -> Option<usize> {
                let mut best: Option<usize> = None;
                let mut best_n = 0usize;
                for &f in items {
                    let n = count_of(counts, f);
                    if best.is_none() || n > best_n {
                        best = Some(f);
                        best_n = n;
                    }
                }
                best
            };
            for rel in class_paths(self.code, func) {
                let candidates = self.by_suffix.get(&rel).cloned().unwrap_or_default();
                let used: Vec<usize> = candidates
                    .iter()
                    .copied()
                    .filter(|f| count_of(&counts, *f) > 0)
                    .collect();
                if !used.is_empty() {
                    home = most_common(&used, &counts);
                    self.named_homes.insert(key);
                    break;
                }
                if candidates.len() == 1 {
                    home = candidates.first().copied();
                    self.named_homes.insert(key);
                    break;
                }
            }
            if home.is_none() {
                // Closures and oddly named types: the function returns from
                // its own code.
                let mut rets: Vec<(usize, usize)> = Vec::new();
                for (i, op) in func.ops.iter().enumerate() {
                    if matches!(op, Opcode::Ret { .. }) {
                        if let Some(&(f, _)) = refs.get(i) {
                            match rets.iter_mut().find(|(k, _)| *k == f) {
                                Some(e) => e.1 += 1,
                                None => rets.push((f, 1)),
                            }
                        }
                    }
                }
                let table = if rets.is_empty() { &counts } else { &rets };
                let keys: Vec<usize> = table.iter().map(|(f, _)| *f).collect();
                home = most_common(&keys, table);
            }
        }
        self.homes.insert(key, home);
        home
    }

    /// Split (file, line) positions into bodies: (file, first, last) spans
    /// whose lines are within BODY_LINE_GAP of each other (`_bodies`).
    fn bodies(positions: &[(usize, i64)]) -> Vec<(usize, i64, i64)> {
        let mut by_file: BTreeMap<usize, BTreeSet<i64>> = BTreeMap::new();
        for &(file, line) in positions {
            by_file.entry(file).or_default().insert(line);
        }
        let mut bodies = Vec::new();
        for (file, values) in by_file {
            let ordered: Vec<i64> = values.into_iter().collect();
            let mut first = ordered[0];
            let mut previous = ordered[0];
            for &line in &ordered[1..] {
                if line - previous > BODY_LINE_GAP {
                    bodies.push((file, first, previous));
                    first = line;
                }
                previous = line;
            }
            bodies.push((file, first, previous));
        }
        bodies
    }

    fn body_of(bodies: &[(usize, i64, i64)], file: usize, line: i64) -> (usize, i64, i64) {
        *bodies
            .iter()
            .find(|b| b.0 == file && b.1 <= line && line <= b.2)
            .expect("position outside every body")
    }

    /// The body `ops` mostly belong to (the one the caller inlined).
    fn outer(&self, func: &Function, ops: &[usize]) -> (usize, i64, i64) {
        let refs = func.debug_info.as_ref().expect("debug info");
        let positions: Vec<(usize, i64)> = ops
            .iter()
            .map(|&k| {
                let (f, l) = refs[k];
                (f, l as i64)
            })
            .collect();
        let bodies = Self::bodies(&positions);
        let mut weight: HashMap<(usize, i64, i64), usize> = HashMap::new();
        let mut first_op: HashMap<(usize, i64, i64), usize> = HashMap::new();
        for &k in ops {
            let (f, l) = refs[k];
            let body = Self::body_of(&bodies, f, l as i64);
            *weight.entry(body).or_insert(0) += 1;
            first_op.entry(body).or_insert(k);
        }
        *bodies
            .iter()
            .max_by_key(|b| {
                (
                    weight.get(*b).copied().unwrap_or(0),
                    std::cmp::Reverse(first_op.get(*b).copied().unwrap_or(usize::MAX)),
                )
            })
            .expect("no bodies")
    }

    /// The copies of inlined bodies in `func`, in opcode order (`sites`).
    fn sites(&mut self, func: &Function, same_file: Option<&HashSet<usize>>) -> Vec<InlineSite> {
        let Some(refs) = func.debug_info.as_ref() else {
            return Vec::new();
        };
        if refs.is_empty() {
            return Vec::new();
        }
        let home = self.home_file(func);
        let extra: HashSet<usize> = same_file.cloned().unwrap_or_default();
        let own = |k: usize| -> bool {
            refs.get(k).is_some_and(|&(f, _)| Some(f) == home) && !extra.contains(&k)
        };
        let mut runs: Vec<(usize, usize)> = Vec::new();
        let mut i = 0;
        while i < refs.len() {
            if own(i) {
                i += 1;
                continue;
            }
            let mut j = i;
            while j + 1 < refs.len() && !own(j + 1) {
                j += 1;
            }
            runs.push((i, j));
            i = j + 1;
        }
        if runs.is_empty() {
            return Vec::new();
        }
        // Join runs into copies: a later run continues the current copy when it
        // is the same body and reads a value the copy computed.
        let mut groups: Vec<Vec<(usize, usize)>> = vec![vec![runs[0]]];
        for &run in runs.iter().skip(1) {
            let group = groups.last_mut().unwrap();
            let last_end = group.last().unwrap().1;
            if run.0 as i64 - last_end as i64 - 1 <= MAX_ARGUMENT_OPS
                && self.continues(func, group, run)
            {
                group.push(run);
            } else {
                groups.push(vec![run]);
            }
        }
        let mut found = Vec::new();
        for group in &groups {
            let ops: Vec<usize> = group.iter().flat_map(|&(s, e)| s..=e).collect();
            let outer = self.outer(func, &ops);
            found.push(InlineSite {
                findex: func.findex.0,
                end: group.last().unwrap().1,
                file: outer.0,
                first_line: outer.1,
                last_line: outer.2,
                ops,
                inputs: Vec::new(),
                whole_function: group.iter().map(|&(s, e)| e - s + 1).sum::<usize>()
                    == func.ops.len(),
            });
        }
        self.fill_dataflow(func, &mut found);
        found
    }

    /// Whether `run` continues the copy `group` (`_continues`).
    fn continues(&self, func: &Function, group: &[(usize, usize)], run: (usize, usize)) -> bool {
        let group_ops: Vec<usize> = group.iter().flat_map(|&(s, e)| s..=e).collect();
        let run_ops: Vec<usize> = (run.0..=run.1).collect();
        let outer = self.outer(func, &group_ops);
        let run_outer = self.outer(func, &run_ops);
        if run_outer.0 != outer.0
            || run_outer.1 > outer.2 + BODY_LINE_GAP
            || run_outer.2 < outer.1 - BODY_LINE_GAP
        {
            return false;
        }
        // Values the copy has computed so far, still unchanged. Caller-positioned
        // opcodes in between can still be the body's own (an opcode takes the
        // position of the last operand it evaluated, often an argument): their
        // results count as the copy's when they read it.
        let mut live: HashSet<u32> = HashSet::new();
        for &k in &group_ops {
            if let Some(dst) = op_write(&func.ops[k]) {
                live.insert(dst);
            }
        }
        for k in (group.last().unwrap().1 + 1)..run.0 {
            let op = &func.ops[k];
            let Some(dst) = op_write(op) else { continue };
            let reads = reads_of(op);
            if reads.iter().any(|r| live.contains(r)) {
                live.insert(dst);
            } else {
                live.remove(&dst);
            }
        }
        for &k in &run_ops {
            let op = &func.ops[k];
            let reads = reads_of(op);
            if reads.iter().any(|r| live.contains(r)) {
                return true;
            }
            if let Some(dst) = op_write(op) {
                live.remove(&dst);
            }
        }
        false
    }

    /// Register inputs of each site (`_fill_dataflow`; the result registers
    /// `outputs` only fed crashlink's debug printout and are not kept).
    fn fill_dataflow(&self, func: &Function, sites: &mut [InlineSite]) {
        for site in sites.iter_mut() {
            let mut written: HashSet<u32> = HashSet::new();
            let mut inputs: Vec<u32> = Vec::new();
            for &k in &site.ops {
                for reg in reads_of(&func.ops[k]) {
                    if !written.contains(&reg) && !inputs.contains(&reg) {
                        inputs.push(reg);
                    }
                }
                if let Some(dst) = op_write(&func.ops[k]) {
                    written.insert(dst);
                }
            }
            site.inputs = inputs;
        }
    }

    /// Every inlined function copied into all functions, most copied first (`find`).
    fn find(&mut self) -> Vec<InlinedFunction> {
        if self.found.is_none() {
            self.found = Some(self.find_inner());
        }
        self.found.clone().unwrap()
    }

    fn find_inner(&mut self) -> Vec<InlinedFunction> {
        let funcs: Vec<&Function> = self.code.functions.iter().collect();
        let mut per_function: HashMap<usize, Vec<InlineSite>> = HashMap::new();
        for func in &funcs {
            let sites = self.sites(func, None);
            per_function.insert(func.findex.0, sites);
        }
        // A body inlined into another file can also be inlined into its own
        // file, where the file alone does not give it away: look for its lines
        // there too.
        let mut known: HashMap<usize, HashSet<i64>> = HashMap::new();
        for sites in per_function.values() {
            for site in sites {
                if !site.whole_function && self.kinds.get(site.file) == Some(&"source") {
                    if let Some(func) = self.code.get(RefFun(site.findex)).as_fn() {
                        if let Some(refs) = &func.debug_info {
                            for &k in &site.ops {
                                if let Some(&(f, l)) = refs.get(k) {
                                    if f == site.file {
                                        known.entry(site.file).or_default().insert(l as i64);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        for func in &funcs {
            let Some(home) = self.home_file(func) else { continue };
            let Some(lines) = known.get(&home) else { continue };
            let extra = Self::same_file_copies(func, home, lines);
            if !extra.is_empty() {
                let sites = self.sites(func, Some(&extra));
                per_function.insert(func.findex.0, sites);
            }
        }
        let mut by_file: HashMap<usize, Vec<InlineSite>> = HashMap::new();
        for sites in per_function.values() {
            for site in sites {
                by_file.entry(site.file).or_default().push(site.clone());
            }
        }
        // Sites of one file whose line spans overlap are one inlined function.
        let mut result = Vec::new();
        for (file, mut sites) in by_file {
            sites.sort_by_key(|s| (s.first_line, s.last_line));
            let mut group: Vec<InlineSite> = Vec::new();
            let mut end = -1i64;
            for site in sites {
                if !group.is_empty() && site.first_line > end {
                    result.push(self.inlined(file, std::mem::take(&mut group)));
                }
                end = end.max(site.last_line);
                group.push(site);
            }
            if !group.is_empty() {
                result.push(self.inlined(file, group));
            }
        }
        result.sort_by_key(|f| std::cmp::Reverse(f.sites.len()));
        result
    }

    /// Home-file opcodes of `func` on lines where copies in other files put an
    /// inlined body (`_same_file_copies`).
    fn same_file_copies(func: &Function, home: usize, body_lines: &HashSet<i64>) -> HashSet<usize> {
        let Some(refs) = &func.debug_info else {
            return HashSet::new();
        };
        let copies: HashSet<usize> = refs
            .iter()
            .enumerate()
            .filter(|(_, &(f, l))| f == home && body_lines.contains(&(l as i64)))
            .map(|(k, _)| k)
            .collect();
        if copies.is_empty() {
            return HashSet::new();
        }
        let positions: Vec<(usize, i64)> = copies
            .iter()
            .map(|&k| (home, refs[k].1 as i64))
            .collect();
        let clusters = Self::bodies(&positions);
        let own: Vec<i64> = refs
            .iter()
            .enumerate()
            .filter(|(k, &(f, _))| f == home && !copies.contains(k))
            .map(|(_, &(_, l))| l as i64)
            .collect();
        // `func` must also have code of its own away from those bodies.
        let has_own = own.iter().any(|&line| {
            !clusters
                .iter()
                .any(|&(_, first, last)| first - 2 <= line && line <= last + 2)
        });
        if !has_own {
            return HashSet::new();
        }
        copies
    }

    fn inlined(&mut self, file: usize, sites: Vec<InlineSite>) -> InlinedFunction {
        let first = sites.iter().map(|s| s.first_line).min().unwrap();
        let last = sites.iter().map(|s| s.last_line).max().unwrap();
        InlinedFunction {
            file,
            path: self.files[file].clone(),
            kind: self.kinds[file],
            first_line: first,
            last_line: last,
            sites,
            real_name: self.real_function_at(file, first, last),
        }
    }

    /// A function still in the bytecode whose own lines are [first, last]
    /// (give or take a line for its declaration and closing brace).
    fn real_function_at(&mut self, file: usize, first: i64, last: i64) -> Option<String> {
        if self.spans.is_none() {
            let mut real: HashMap<usize, Vec<(i64, i64, String)>> = HashMap::new();
            for func in &self.code.functions {
                let Some(refs) = &func.debug_info else {
                    continue;
                };
                if refs.is_empty() {
                    continue;
                }
                // Constructors also hold every field initialiser of the class.
                let Some(parent) = func.parent else { continue };
                let name = format!("{}.{}", obj_name(self.code, parent), func.name(self.code));
                if name.ends_with(".__constructor__") {
                    continue;
                }
                let Some(home) = self.home_file(func) else {
                    continue;
                };
                if !self.named_homes.contains(&func.findex.0) {
                    continue;
                }
                let own: Vec<i64> = refs
                    .iter()
                    .filter(|&&(f, _)| f == home)
                    .map(|&(_, l)| l as i64)
                    .collect();
                if !own.is_empty() {
                    real.entry(home).or_default().push((
                        *own.iter().min().unwrap(),
                        *own.iter().max().unwrap(),
                        name,
                    ));
                }
            }
            self.spans = Some(real);
        }
        self.spans.as_ref().and_then(|s| {
            s.get(&file).and_then(|list| {
                list.iter()
                    .find(|&&(lo, hi, _)| {
                        lo - 1 <= first && last <= hi + 1 && first - lo <= 2 && hi - last <= 2
                    })
                    .map(|(_, _, n)| n.clone())
            })
        })
    }

    /// Canonical form of a site: body opcodes with registers renamed by role,
    /// jumps as positions within the body, and per-site constants replaced by
    /// their kind (see `_canonical`).
    fn canonical(&self, site: &InlineSite) -> (Vec<CanonOp>, Vec<(String, String)>) {
        let func = self
            .code
            .get(RefFun(site.findex))
            .as_fn()
            .expect("site function");
        let position: HashMap<usize, usize> =
            site.ops.iter().enumerate().map(|(n, &k)| (k, n)).collect();
        let mut roles: HashMap<u32, String> = HashMap::new();
        for (i, &reg) in site.inputs.iter().enumerate() {
            roles.insert(reg, format!("in{i}"));
        }
        let mut temporaries = 0usize;
        let mut constants: Vec<(String, String)> = Vec::new();
        let mut seq: Vec<CanonOp> = Vec::new();
        for &k in &site.ops {
            let op = &func.ops[k];
            let mut operands_out: Vec<(String, String)> = Vec::new();
            for operand in operands(op, k) {
                if !operand.regs.is_empty() {
                    let mut names = Vec::new();
                    for reg in &operand.regs {
                        let role = roles.entry(*reg).or_insert_with(|| {
                            let r = format!("t{temporaries}");
                            temporaries += 1;
                            r
                        });
                        names.push(role.clone());
                    }
                    operands_out.push((
                        operand.name.to_string(),
                        format!("({})", names.join(",")),
                    ));
                } else if !operand.jumps.is_empty() {
                    let targets: Vec<String> = operand
                        .jumps
                        .iter()
                        .map(|&t| {
                            if t >= 0 {
                                if let Some(&p) = position.get(&(t as usize)) {
                                    return format!("@{p}");
                                }
                            }
                            if t > site.end as i64 {
                                "exit".to_string()
                            } else {
                                "caller".to_string()
                            }
                        })
                        .collect();
                    operands_out.push((
                        operand.name.to_string(),
                        format!("({})", targets.join(",")),
                    ));
                } else if let Some(kind) = operand.value {
                    constants.push((
                        format!("{}.{}", op.name(), operand.name),
                        self.constant_value(&operand),
                    ));
                    operands_out.push((operand.name.to_string(), kind.tag().to_string()));
                } else {
                    operands_out.push((operand.name.to_string(), operand.other.clone()));
                }
            }
            seq.push((op.name().to_string(), operands_out));
        }
        (seq, constants)
    }

    /// The resolved text of a value operand (see `_constant`).
    fn constant_value(&self, operand: &Operand) -> String {
        match operand.value {
            Some(ValKind::Int) => self
                .code
                .ints
                .get(operand.index)
                .map(|v| v.to_string())
                .unwrap_or_default(),
            Some(ValKind::Float) => self
                .code
                .floats
                .get(operand.index)
                .map(|v| format!("{v}"))
                .unwrap_or_default(),
            Some(ValKind::Bytes) => {
                // bytes pool: (data, offsets); entry i spans pos[i]..pos[i+1].
                let Some((data, pos)) = &self.code.bytes else {
                    return format!("Bytes({})", operand.index);
                };
                let start = pos.get(operand.index).copied().unwrap_or(0);
                let end = pos
                    .get(operand.index + 1)
                    .copied()
                    .unwrap_or(data.len());
                let (s, e) = (start.min(data.len()), end.min(data.len()).max(start.min(data.len())));
                format!("{:?}", &data[s..e])
            }
            Some(ValKind::Str) => str_of(self.code, RefString(operand.index)).to_string(),
            Some(ValKind::Bool) => {
                if operand.index == 1 {
                    "True"
                } else {
                    "False"
                }
                .to_string()
            }
            None => String::new(),
        }
    }

    /// Group the copies of `inlined` by body shape, most common first (`shapes`).
    fn shapes_of(&mut self, inlined: &InlinedFunction) -> Vec<Shape> {
        let key = (inlined.file, inlined.first_line);
        if let Some(s) = self.shapes.get(&key) {
            return s.clone();
        }
        // Groups in first-seen order, then stable sort by descending size.
        let mut order: Vec<Vec<CanonOp>> = Vec::new();
        let mut groups: HashMap<Vec<CanonOp>, usize> = HashMap::new();
        let mut members: Vec<Vec<(InlineSite, Vec<(String, String)>)>> = Vec::new();
        for site in &inlined.sites {
            let (key_ops, constants) = self.canonical(site);
            let gi = match groups.get(&key_ops) {
                Some(&i) => i,
                None => {
                    let i = order.len();
                    order.push(key_ops.clone());
                    groups.insert(key_ops, i);
                    members.push(Vec::new());
                    i
                }
            };
            members[gi].push((site.clone(), constants));
        }
        let mut items: Vec<(Vec<CanonOp>, Vec<(InlineSite, Vec<(String, String)>)>)> =
            order.into_iter().zip(members).collect();
        items.sort_by_key(|(_, v)| std::cmp::Reverse(v.len()));
        let shapes = items
            .into_iter()
            .map(|(_key, members)| {
                // Constants that differ per site.
                let n_constants = members.first().map(|m| m.1.len()).unwrap_or(0);
                let mut varying = Vec::new();
                for index in 0..n_constants {
                    let values: BTreeSet<String> = members
                        .iter()
                        .filter_map(|m| m.1.get(index).map(|(_, v)| v.clone()))
                        .collect();
                    if values.len() > 1 {
                        let where_ = members[0].1[index].0.clone();
                        varying.push((index, where_, values.into_iter().collect()));
                    }
                }
                Shape {
                    members,
                    varying_constants: varying,
                }
            })
            .collect::<Vec<_>>();
        self.shapes.insert(key, shapes.clone());
        shapes
    }
}

// ---------------------------------------------------------------------------
// inline_calls.py: templates and the index
// ---------------------------------------------------------------------------

/// One inline function, as a pattern to find its copies by.
struct InlineTemplate {
    /// The IR the body was decompiled into (parameters are locals by register).
    ir: Arc<Ir>,
    /// The function, or None when rebuilt from its copies.
    function: Option<RefFun>,
    /// The class the function is declared in (type index).
    owner: usize,
    name: String,
    /// The receiver is parameter 0.
    instance: bool,
    /// Declared argument types (`args`, receiver first for methods).
    param_types: Vec<RefType>,
    /// VM register -> parameter index.
    param_regs: HashMap<u32, usize>,
    /// The body: a returned expression, or statements (a Void function).
    expression: Option<ExprId>,
    statements: Vec<StmtId>,
    /// Debug (file, first line, last line) of the function's own code.
    span: Option<(usize, i64, i64)>,
    weight: i64,
    uses: HashMap<usize, u32>,
    /// Another template has the same body: a copy can't be attributed.
    ambiguous: bool,
}

impl InlineTemplate {
    fn root_stmt(&self) -> Option<StmtId> {
        self.statements.first().copied()
    }
    fn findex(&self) -> Option<usize> {
        self.function.map(|f| f.0)
    }
}

/// What a template's first node and a candidate must share to be worth matching
/// (`_node_key`).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
enum NodeKey {
    Variant(&'static str),
    Arith(u8),
    Neg,
    Not,
    Bool(BoolOp, BoolOp),
    Field(Box<str>),
    Assign(Box<NodeKey>),
    Call(CallKind, CallTarget),
    Const,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
enum CallTarget {
    Fun(usize),
    Field(Box<str>),
    None_,
}

/// Comparison operators and their operand-swapped forms.
fn swapped(op: BoolOp) -> BoolOp {
    use BoolOp::*;
    match op {
        Lt => Gt,
        Gt => Lt,
        Lte => Gte,
        Gte => Lte,
        _ => op,
    }
}

fn expr_node_key(ir: &Ir, e: ExprId) -> NodeKey {
    match &ir[e] {
        Expr::Arithmetic { op, .. } => NodeKey::Arith(*op as u8),
        Expr::Neg { .. } => NodeKey::Neg,
        Expr::Not { .. } => NodeKey::Not,
        Expr::Bool { op, .. } => {
            let s = swapped(*op);
            if (*op as u8) <= (s as u8) {
                NodeKey::Bool(*op, s)
            } else {
                NodeKey::Bool(s, *op)
            }
        }
        Expr::Field { name, .. } => NodeKey::Field(name.clone()),
        Expr::Call { kind, target, .. } => NodeKey::Call(
            *kind,
            target.and_then(|t| call_target_key(ir, t)).unwrap_or(CallTarget::None_),
        ),
        Expr::Const { .. } => NodeKey::Const,
        other => NodeKey::Variant(expr_variant(other)),
    }
}

fn call_target_key(ir: &Ir, e: ExprId) -> Option<CallTarget> {
    match &ir[e] {
        Expr::Const {
            value: Const::Fun(f),
        } => Some(CallTarget::Fun(f.0)),
        Expr::Field { name, .. } => Some(CallTarget::Field(name.clone())),
        _ => None,
    }
}

fn expr_variant(e: &Expr) -> &'static str {
    match e {
        Expr::Local { .. } => "IRLocal",
        Expr::Arithmetic { .. } => "IRArithmetic",
        Expr::Neg { .. } => "IRNeg",
        Expr::Not { .. } => "IRNot",
        Expr::TypeOf { .. } => "IRTypeOf",
        Expr::TypeKind { .. } => "IRTypeKind",
        Expr::Bool { .. } => "IRBoolExpr",
        Expr::Const { .. } => "IRConst",
        Expr::Store { .. } => "IRStoreExpr",
        Expr::PostIncrement { .. } => "IRPostIncrement",
        Expr::Call { .. } => "IRCall",
        Expr::PrimitiveJump { .. } => "IRPrimitiveJump",
        Expr::Field { .. } => "IRField",
        Expr::BoundClosure { .. } => "IRBoundClosure",
        Expr::New { .. } => "IRNew",
        Expr::NativeArrayNew { .. } => "IRNativeArrayNew",
        Expr::NativeMapNew { .. } => "IRNativeMapNew",
        Expr::BytesNew { .. } => "IRBytesNew",
        Expr::Ternary { .. } => "IRTernary",
        Expr::NullCoalesce { .. } => "IRNullCoalesce",
        Expr::Cast { .. } => "IRCast",
        Expr::ClassCast { .. } => "IRClassCast",
        Expr::Downcast { .. } => "IRDowncast",
        Expr::StringConvert { .. } => "IRStringConvert",
        Expr::ArrayLiteral { .. } => "IRArrayLiteral",
        Expr::PosInfos { .. } => "IRPosInfos",
        Expr::ObjectLiteral { .. } => "IRObjectLiteral",
        Expr::ArrayAccess { .. } => "IRArrayAccess",
        Expr::Unlifted { .. } => "IRUnliftedOpcode",
        Expr::Ref { .. } => "IRRef",
        Expr::RefNew { .. } => "IRRefNew",
        Expr::RefGet { .. } => "IRRefGet",
        Expr::EnumConstruct { .. } => "IREnumConstruct",
        Expr::EnumIndex { .. } => "IREnumIndex",
        Expr::EnumField { .. } => "IREnumField",
        Expr::InlineCall { .. } => "IRInlineCall",
    }
}

fn stmt_node_key(ir: &Ir, s: StmtId) -> NodeKey {
    match &ir[s] {
        Stmt::Assign { target, .. } => {
            // ("IRAssign", _node_key(target)): the target is a place.
            NodeKey::Assign(Box::new(match &ir[*target] {
                Expr::Field { name, .. } => NodeKey::Field(name.clone()),
                Expr::Local { .. } => NodeKey::Variant("IRLocal"),
                Expr::ArrayAccess { .. } => NodeKey::Variant("IRArrayAccess"),
                Expr::Const { .. } => NodeKey::Const,
                Expr::EnumField { .. } => NodeKey::Variant("IREnumField"),
                other => NodeKey::Variant(expr_variant(other)),
            }))
        }
        // A bare expression statement is the expression itself in crashlink's IR.
        Stmt::Expr { expr } => expr_node_key(ir, *expr),
        other => NodeKey::Variant(stmt_variant(other)),
    }
}

fn stmt_variant(s: &Stmt) -> &'static str {
    match s {
        Stmt::Block(_) => "IRBlock",
        Stmt::Assign { .. } => "IRAssign",
        Stmt::Conditional { .. } => "IRConditional",
        Stmt::While { .. } => "IRWhileLoop",
        Stmt::PrimitiveLoop { .. } => "IRPrimitiveLoop",
        Stmt::ForEach { .. } => "IRForEachLoop",
        Stmt::IntRange { .. } => "IRIntRangeLoop",
        Stmt::Break => "IRBreak",
        Stmt::Continue { .. } => "IRContinue",
        Stmt::Return { .. } => "IRReturn",
        Stmt::Throw { .. } => "IRThrow",
        Stmt::Trace { .. } => "IRTrace",
        Stmt::TryCatch { .. } => "IRTryCatch",
        Stmt::Switch { .. } => "IRSwitch",
        Stmt::RefSet { .. } => "IRRefSet",
        Stmt::NativeStub { .. } => "IRNativeStub",
        Stmt::Unlifted { .. } => "IRUnliftedOpcode",
        Stmt::Expr { .. } => "IRExpr",
    }
}

/// Every template of one bytecode image, by the kind of node its body starts with.
pub struct InlineIndex {
    templates: Vec<InlineTemplate>,
    by_findex: HashMap<usize, usize>,
    /// Rebuilt templates by the class they are declared in (type index).
    #[allow(dead_code)]
    rebuilt: HashMap<usize, Vec<usize>>,
    expressions: HashMap<NodeKey, Vec<usize>>,
    statements: HashMap<NodeKey, Vec<usize>>,
}

impl InlineIndex {
    fn new(mut templates: Vec<InlineTemplate>) -> InlineIndex {
        templates.sort_by_key(|t| std::cmp::Reverse(t.weight));
        let mut by_findex = HashMap::new();
        let mut rebuilt: HashMap<usize, Vec<usize>> = HashMap::new();
        for (i, t) in templates.iter().enumerate() {
            if let Some(f) = t.function {
                by_findex.insert(f.0, i);
            } else {
                rebuilt.entry(t.owner).or_default().push(i);
            }
        }
        let mut expressions: HashMap<NodeKey, Vec<usize>> = HashMap::new();
        let mut statements: HashMap<NodeKey, Vec<usize>> = HashMap::new();
        for (i, t) in templates.iter().enumerate() {
            if t.ambiguous {
                continue;
            }
            if let Some(e) = t.expression {
                expressions
                    .entry(expr_node_key(&t.ir, e))
                    .or_default()
                    .push(i);
            } else if let Some(s) = t.root_stmt() {
                statements
                    .entry(stmt_node_key(&t.ir, s))
                    .or_default()
                    .push(i);
            }
        }
        InlineIndex {
            templates,
            by_findex,
            rebuilt,
            expressions,
            statements,
        }
    }

    fn template(&self, i: usize) -> &InlineTemplate {
        &self.templates[i]
    }
}

// --- building the index -------------------------------------------------------

/// The templates of `code` (crashlink `inline_index`).
pub fn build(code: &Bytecode) -> InlineIndex {
    InlineIndex::new(build_templates(code))
}

/// Per-Bytecode cache of [`InlineIndex`], keyed by address like Python's
/// `id(code)` cache (the index holds no reference to `code`; a recycled
/// address could in theory collide, same caveat as upstream).
fn index_cache() -> &'static Mutex<HashMap<usize, Arc<InlineIndex>>> {
    static CACHE: OnceLock<Mutex<HashMap<usize, Arc<InlineIndex>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The templates of `code`, built once per image.
fn inline_index(code: &Bytecode) -> Arc<InlineIndex> {
    let key = code as *const Bytecode as usize;
    if let Some(idx) = index_cache().lock().unwrap().get(&key) {
        return idx.clone();
    }
    let index = Arc::new(build(code));
    index_cache()
        .lock()
        .unwrap()
        .insert(key, index.clone());
    index
}

/// Whether class output should declare `func` as `inline`
/// (crashlink `is_inline_template`).
pub fn is_inline_template(code: &Bytecode, func: &Function) -> bool {
    if collapsing_disabled() {
        return false;
    }
    let index = inline_index(code);
    index.by_findex.contains_key(&func.findex.0) && !is_std(code, func)
}

// Recursion guard: template bodies are decompiled with inline recovery
// disabled (see `_collapsing_disabled`), so the pass never re-enters itself.
thread_local! {
    static COLLAPSING_DEPTH: Cell<u32> = const { Cell::new(0) };
}

fn collapsing_disabled() -> bool {
    COLLAPSING_DEPTH.with(|d| d.get() > 0)
}

struct DepthGuard;
impl DepthGuard {
    fn enter() -> DepthGuard {
        COLLAPSING_DEPTH.with(|d| d.set(d.get() + 1));
        DepthGuard
    }
}
impl Drop for DepthGuard {
    fn drop(&mut self) {
        COLLAPSING_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    }
}

/// `(findex set, dispatched names)` — functions a Call or closure opcode
/// names, and method names reached by dispatch or by the runtime (`_called`).
fn called(code: &Bytecode) -> (HashSet<usize>, HashSet<String>) {
    let mut findexes: HashSet<usize> = HashSet::new();
    let mut names: HashSet<String> = CALLED_BY_NAME.iter().map(|s| s.to_string()).collect();
    for func in &code.functions {
        for op in &func.ops {
            let name = op.name();
            if matches!(
                name,
                "Call0" | "Call1" | "Call2" | "Call3" | "Call4" | "CallN" | "StaticClosure"
                    | "InstanceClosure"
            ) {
                let fun = match op {
                    Opcode::Call0 { fun, .. }
                    | Opcode::Call1 { fun, .. }
                    | Opcode::Call2 { fun, .. }
                    | Opcode::Call3 { fun, .. }
                    | Opcode::Call4 { fun, .. }
                    | Opcode::CallN { fun, .. }
                    | Opcode::StaticClosure { fun, .. }
                    | Opcode::InstanceClosure { fun, .. } => *fun,
                    _ => unreachable!(),
                };
                findexes.insert(fun.0);
                if matches!(op, Opcode::InstanceClosure { .. }) {
                    continue;
                }
            }
            match op {
                Opcode::CallMethod { field, args, .. } | Opcode::CallThis { field, args, .. } => {
                    let recv_reg = if matches!(op, Opcode::CallThis { .. }) {
                        Some(0)
                    } else {
                        args.first().map(|r| r.0)
                    };
                    if let Some(reg) = recv_reg {
                        let obj_ty = func.regs.get(reg as usize).copied().unwrap_or(RefType(0));
                        names.insert(dispatched_name(code, obj_ty, field.0));
                    }
                }
                Opcode::VirtualClosure { obj, field, .. } => {
                    let obj_ty = func.regs.get(obj.0 as usize).copied().unwrap_or(RefType(0));
                    names.insert(dispatched_name(code, obj_ty, field.0 as usize));
                }
                Opcode::DynGet { field, .. } | Opcode::DynSet { field, .. } => {
                    names.insert(str_of(code, *field).to_string());
                }
                _ => {}
            }
        }
    }
    findexes.insert(code.entrypoint.0);
    (findexes, names)
}

/// `_dispatched_name` -> `disasm._method_name_for_field`: resolve the method
/// name addressed by a CallMethod/CallThis/VirtualClosure `field` operand
/// (pindex on an Obj, data field index on a Virtual).
fn dispatched_name(code: &Bytecode, obj_ty: RefType, field_idx: usize) -> String {
    match code.types.get(obj_ty.0) {
        Some(Type::Virtual { fields }) => fields
            .get(field_idx)
            .map(|f| str_of(code, f.name).to_string())
            .unwrap_or_else(|| format!("field{field_idx}")),
        Some(other) => {
            let mut cur = other.get_type_obj();
            let mut hops = 0usize;
            loop {
                let Some(o) = cur else { break };
                if let Some(p) = o.protos.iter().find(|p| p.pindex as usize == field_idx) {
                    return str_of(code, p.name).to_string();
                }
                hops += 1;
                if hops > code.types.len() {
                    break;
                }
                cur = o
                    .super_
                    .and_then(|s| code.types.get(s.0))
                    .and_then(|t| t.get_type_obj());
            }
            format!("field{field_idx}")
        }
        None => format!("field{field_idx}"),
    }
}

/// `(class, method)` pairs a subclass overrides or that override a parent's
/// (`_overridden`); the class is a type index here.
fn overridden(code: &Bytecode) -> HashSet<(usize, String)> {
    let mut result = HashSet::new();
    for (ti, typ) in code.types.iter().enumerate() {
        let Some(obj) = typ.get_type_obj() else { continue };
        let Some(sup) = obj.super_ else { continue };
        if sup.0 >= code.types.len() {
            continue;
        }
        let own: HashSet<String> = obj
            .protos
            .iter()
            .map(|p| str_of(code, p.name).to_string())
            .collect();
        // Walk the super chain.
        let mut parent_idx = sup.0;
        let mut parent = code.types.get(sup.0).and_then(|t| t.get_type_obj());
        let mut seen: HashSet<usize> = HashSet::new();
        while let Some(p) = parent {
            if !seen.insert(parent_idx) {
                break;
            }
            for proto in &p.protos {
                let name = str_of(code, proto.name).to_string();
                if own.contains(&name) {
                    result.insert((parent_idx, name.clone()));
                    result.insert((ti, name));
                }
            }
            let Some(next) = p.super_ else { break };
            if next.0 >= code.types.len() {
                break;
            }
            parent_idx = next.0;
            parent = code.types.get(next.0).and_then(|t| t.get_type_obj());
        }
    }
    result
}

/// `disasm.is_std`: whether the function's home file is under `std`.
fn is_std(code: &Bytecode, func: &Function) -> bool {
    let Some(refs) = &func.debug_info else {
        return false;
    };
    if refs.is_empty() {
        return false;
    }
    // resolve_file uses the first opcode's file.
    code.debug_files
        .as_ref()
        .and_then(|files| files.get(refs[0].0))
        .is_some_and(|p| p.contains("std"))
}

/// `stdlib.inline.is_std_inline` table: std class path -> inline methods
/// (generated from the Haxe std; see crashlink `stdlib/inline.py`).
mod std_inline {
    /// (class path, methods) pairs; looked up linearly (small table).
    pub const TABLE: &[(&str, &[&str])] = &[
        ("Any", &["__promote", "toString"]),
        ("Array", &["filter", "iterator", "keyValueIterator", "map"]),
        ("DateTools", &["days", "delta", "hours", "makeUtc", "minutes", "seconds"]),
        ("IntIterator", &["hasNext", "new", "next"]),
        ("Lambda", &["flatMap", "flatten", "map", "mapi"]),
        ("Reflect", &["isFunction"]),
        ("Std", &["instance", "int", "is"]),
        ("String", &["__alloc__", "findChar", "fromUCS2"]),
        ("StringBuf", &["__add", "__expand", "get_length"]),
        ("StringTools", &[
            "_charAt", "contains", "endsWith", "fastCodeAt", "isEof", "iterator",
            "keyValueIterator", "ltrim", "rtrim", "startsWith", "trim", "unsafeCodeAt",
            "urlDecode", "urlEncode", "utf16CodePointAt",
        ]),
        ("Type", &["get_allTypes"]),
        ("UInt", &[
            "add", "addWithFloat", "and", "div", "divFloat", "floatDiv", "floatGt",
            "floatGte", "floatLt", "floatLte", "floatMod", "floatSub", "gtFloat",
            "gteFloat", "ltFloat", "lteFloat", "modFloat", "mul", "mulWithFloat",
            "negBits", "or", "postfixDecrement", "postfixIncrement",
            "prefixDecrement", "prefixIncrement", "shl", "shr", "sub", "subFloat",
            "toFloat", "toInt", "toString", "ushr", "xor",
        ]),
        ("UnicodeString", &["iterator", "keyValueIterator", "new"]),
        ("Xml", &[
            "ensureElementType", "firstChild", "get_nodeName", "get_nodeValue",
            "iterator", "set_nodeName", "set_nodeValue", "toString",
        ]),
        ("haxe.CallStack", &["asArray", "copy", "get", "get_length"]),
        ("haxe.DynamicAccess", &[
            "copy", "exists", "get", "iterator", "keyValueIterator", "keys", "new",
            "remove", "set",
        ]),
        ("haxe.EntryPoint.Lock", &["release", "wait"]),
        ("haxe.EntryPoint.Mutex", &["acquire", "release"]),
        ("haxe.EnumFlags", &["has", "new", "ofInt", "set", "setTo", "toInt", "unset"]),
        ("haxe.EnumTools", &[
            "createAll", "createByIndex", "createByName", "getConstructors", "getName",
        ]),
        ("haxe.EnumTools.EnumValueTools", &[
            "equals", "getIndex", "getName", "getParameters",
        ]),
        ("haxe.Exception", &["__shiftStack", "__unshiftStack"]),
        ("haxe.Int32", &[
            "add", "addInt", "clamp", "complement", "intShl", "intShr", "intSub",
            "mul", "mulInt", "negate", "or", "orInt", "postDecrement",
            "postIncrement", "preDecrement", "preIncrement", "shl", "shlInt",
            "shr", "shrInt", "sub", "subInt", "toFloat", "xor", "xorInt",
        ]),
        ("haxe.Int64", &[
            "add", "addInt", "and", "complement", "copy", "div", "divInt", "eq",
            "eqInt", "getHigh", "getLow", "get_high", "get_low", "get_val",
            "intDiv", "intGte", "intMod", "intSub", "is", "isInt64", "isNeg",
            "lt", "make", "mod", "modInt", "mul", "mulInt", "neg", "neq",
            "neqInt", "new", "ofInt", "or", "postDecrement", "postIncrement",
            "preDecrement", "preIncrement", "set_high", "set_low", "set_val",
            "shl", "shr", "sub", "subInt", "toInt", "ushr", "xor",
        ]),
        ("haxe.Int64.___Int64", &["new"]),
        ("haxe.Json", &["parse", "stringify"]),
        ("haxe.MainLoop", &["get_threadCount"]),
        ("haxe.MainLoop.MainEvent", &["call"]),
        ("haxe.NativeStackTrace", &["callStack", "saveStack"]),
        ("haxe.Rest", &[
            "get", "get_length", "iterator", "keyValueIterator", "new", "of",
            "toArray", "toString",
        ]),
        ("haxe.Timer", &["stamp"]),
        ("haxe.Ucs2", &[
            "charAt", "charCodeAt", "fromCharCode", "get_length", "indexOf",
            "lastIndexOf", "new", "split", "substr", "substring", "toLowerCase",
            "toNativeString", "toUpperCase",
        ]),
        ("haxe.Unserializer", &[
            "fastCharAt", "fastCharCodeAt", "fastLength", "fastSubstr", "get",
        ]),
        ("haxe.Unserializer.DefaultResolver", &["resolveClass", "resolveEnum"]),
        ("haxe.Unserializer.NullResolver", &["get_instance", "resolveClass", "resolveEnum"]),
        ("haxe.Utf8", &["addChar", "charCodeAt", "length", "sub", "toString", "validate"]),
        ("haxe.atomic.AtomicBool", &[
            "compareExchange", "exchange", "load", "new", "store", "toBool", "toInt",
        ]),
        ("haxe.atomic.AtomicInt", &[
            "add", "and", "compareExchange", "exchange", "load", "new", "or",
            "store", "sub", "xor",
        ]),
        ("haxe.crypto.Crc32", &["byte", "get", "new", "update"]),
        ("haxe.crypto.Hmac", &["doHash"]),
        ("haxe.crypto.Sha224", &[
            "Ch", "Gamma0", "Gamma1", "Maj", "ROTR", "SHR", "Sigma0", "Sigma1",
            "safeAdd",
        ]),
        ("haxe.crypto.Sha256", &[
            "Ch", "Gamma0256", "Gamma1256", "Maj", "R", "S", "Sigma0256",
            "Sigma1256", "safeAdd",
        ]),
        ("haxe.display.FsPath", &["new", "toString"]),
        ("haxe.display.Protocol.HaxeNotificationMethod", &["new"]),
        ("haxe.display.Protocol.HaxeRequestMethod", &["new"]),
        ("haxe.ds.ArraySort", &["compare"]),
        ("haxe.ds.BalancedTree", &["keyValueIterator"]),
        ("haxe.ds.BalancedTree.TreeNode", &["get_height"]),
        ("haxe.ds.GenericStack", &["add", "first", "isEmpty", "pop"]),
        ("haxe.ds.IntMap", &["keyValueIterator"]),
        ("haxe.ds.List", &["iterator", "keyValueIterator"]),
        ("haxe.ds.List.ListIterator", &["hasNext", "new", "next"]),
        ("haxe.ds.List.ListKeyValueIterator", &["hasNext", "new", "next"]),
        ("haxe.ds.List.ListNode", &[
            "create", "get_item", "get_next", "set_item", "set_next",
        ]),
        ("haxe.ds.ListSort", &["sort", "sortSingleLinked"]),
        ("haxe.ds.Map", &[
            "arrayWrite", "clear", "copy", "exists", "fromIntMap", "fromObjectMap",
            "fromStringMap", "get", "iterator", "keyValueIterator", "keys",
            "remove", "set", "toEnumValueMapMap", "toIntMap", "toObjectMap",
            "toString", "toStringMap",
        ]),
        ("haxe.ds.ReadOnlyArray", &["concat", "get", "get_length"]),
        ("haxe.ds.StringMap", &["keyValueIterator"]),
        ("haxe.ds.StringMap.StringMapKeysIterator", &["hasNext", "new", "next"]),
        ("haxe.ds.Vector", &[
            "blit", "copy", "fill", "fromArrayCopy", "fromData", "get",
            "get_length", "join", "map", "new", "set", "sort", "toArray",
            "toData",
        ]),
        ("haxe.format.JsonParser", &["nextChar", "parse", "parseNumber"]),
        ("haxe.format.JsonPrinter", &["add", "addChar", "ipad", "newl", "objString"]),
        ("haxe.io.ArrayBufferView", &[
            "fromData", "getData", "get_buffer", "get_byteLength", "get_byteOffset",
            "new", "sub", "subarray",
        ]),
        ("haxe.io.Bytes", &[
            "fastGet", "getData", "getUInt16", "out", "outRange", "readString",
            "setInt64", "setUInt16",
        ]),
        ("haxe.io.BytesBuffer", &[
            "add", "addByte", "addBytes", "addDouble", "addFloat", "addInt32",
            "addInt64", "addString", "get_length",
        ]),
        ("haxe.io.BytesData.BytesDataAbstract", &["get", "new", "set", "toBytes"]),
        ("haxe.io.BytesInput", &["get_length", "get_position"]),
        ("haxe.io.BytesOutput", &["get_length"]),
        ("haxe.io.Float32Array", &[
            "get", "getData", "get_length", "get_view", "new", "set", "sub",
            "subarray",
        ]),
        ("haxe.io.Float64Array", &[
            "get", "getData", "get_length", "get_view", "new", "set", "sub",
            "subarray",
        ]),
        ("haxe.io.Int32Array", &[
            "get", "getData", "get_length", "get_view", "new", "set", "sub",
            "subarray",
        ]),
        ("haxe.io.UInt16Array", &[
            "get", "getData", "get_length", "get_view", "new", "set", "sub",
            "subarray",
        ]),
        ("haxe.io.UInt32Array", &[
            "get", "getData", "get_length", "get_view", "new", "set", "sub",
            "subarray",
        ]),
        ("haxe.io.UInt8Array", &[
            "get", "getData", "get_length", "get_view", "new", "set", "sub",
            "subarray",
        ]),
        ("haxe.iterators.ArrayIterator", &["hasNext", "new", "next"]),
        ("haxe.iterators.ArrayKeyValueIterator", &["hasNext", "new", "next"]),
        ("haxe.iterators.DynamicAccessIterator", &["hasNext", "new", "next"]),
        ("haxe.iterators.DynamicAccessKeyValueIterator", &["hasNext", "new", "next"]),
        ("haxe.iterators.MapKeyValueIterator", &["hasNext", "new", "next"]),
        ("haxe.iterators.RestIterator", &["hasNext", "new", "next"]),
        ("haxe.iterators.RestKeyValueIterator", &["hasNext", "new", "next"]),
        ("haxe.iterators.StringIterator", &["hasNext", "new", "next"]),
        ("haxe.iterators.StringIteratorUnicode", &[
            "hasNext", "new", "next", "unicodeIterator",
        ]),
        ("haxe.iterators.StringKeyValueIterator", &["hasNext", "new", "next"]),
        ("haxe.iterators.StringKeyValueIteratorUnicode", &[
            "hasNext", "new", "next", "unicodeKeyValueIterator",
        ]),
        ("haxe.macro.Compiler", &["load"]),
        ("haxe.macro.ExampleJSGenerator", &["genExpr", "newline", "print"]),
        ("haxe.macro.ExprTools", &["opt", "opt2"]),
        ("haxe.macro.TypeTools", &["followWithAbstracts", "unify"]),
        ("haxe.xml.Access", &[
            "get_att", "get_elements", "get_has", "get_hasNode", "get_name",
            "get_node", "get_nodes", "get_x", "new",
        ]),
        ("haxe.xml.Parser", &["isValidChar"]),
        ("haxe.xml.Printer", &["newline", "write"]),
        ("hl.Api", &["rethrow"]),
        ("hl.Bytes", &[
            "fromAddress", "fromBytes", "getArray", "getF32", "getF64", "getI32",
            "getUI16", "getUI8", "new", "setF32", "setF64", "setI32", "setUI16",
            "setUI8", "toBytes",
        ]),
        ("hl.BytesAccess", &["blit", "get", "get_nullValue", "get_sizeBits", "set"]),
        ("hl.CArray", &["get", "get_length"]),
        ("hl.I64", &["compl", "implicitToInt", "toInt"]),
        ("hl.NativeArray", &["get", "getRef", "get_length", "new", "set", "sub"]),
        ("hl.NativeArray.NativeArrayIterator", &["hasNext", "new", "next"]),
        ("hl.NativeArray.NativeArrayKeyValueIterator", &["hasNext", "new", "next"]),
        ("hl.Ref", &["get", "make", "new", "offset", "set"]),
        ("hl.Type", &["get", "getDynamic", "getTypeName", "get_kind", "void"]),
        ("hl.types.ArrayDyn", &["get_length"]),
        ("hl.types.ArrayObj.ArrayObjIterator", &["new"]),
        ("hl.types.BytesMap", &["iterator", "new"]),
        ("hl.types.Int64Map", &["iterator", "new"]),
        ("hl.types.IntMap", &["iterator", "new"]),
        ("hl.types.ObjectMap", &["iterator", "new"]),
        ("sys.FileSystem", &["makeCompatiblePath"]),
        ("sys.Http", &["fileTransfert"]),
        ("sys.thread.EventLoop", &["__progress"]),
        ("sys.thread.Thread", &[
            "create", "createWithEventLoop", "readMessage", "runWithEventLoop",
            "sendMessage",
        ]),
    ];

    /// The alias a table path is also keyed by (`_aliases`): a module's
    /// secondary type drops the module segment (`haxe.ds.List.ListIterator`
    /// is also `haxe.ds.ListIterator`).
    fn alias(path: &str) -> Option<String> {
        let parts: Vec<&str> = path.split('.').collect();
        if parts.len() >= 2 && parts[parts.len() - 2].starts_with(|c: char| c.is_uppercase()) {
            let mut v: Vec<&str> = parts[..parts.len() - 2].to_vec();
            v.push(parts[parts.len() - 1]);
            Some(v.join("."))
        } else {
            None
        }
    }

    /// Candidate bytecode names of `class_name` (`is_std_inline`).
    fn candidates(class_name: &str) -> Vec<String> {
        let mut out = vec![class_name.to_string()];
        let parts: Vec<&str> = class_name.split('.').collect();
        if let Some(last) = parts.last() {
            if let Some(stripped) = last.strip_suffix("_Impl_") {
                let package: Vec<&str> = parts[..parts.len() - 1]
                    .iter()
                    .copied()
                    .filter(|p| !p.starts_with('_'))
                    .collect();
                let mut v = package;
                v.push(stripped);
                out.push(v.join("."));
            }
            if last.contains('_') {
                if let Some((head, _)) = last.rsplit_once('_') {
                    let mut v: Vec<&str> = parts[..parts.len() - 1].to_vec();
                    v.push(head);
                    out.push(v.join("."));
                }
            }
        }
        out
    }

    pub fn is_std_inline(class_name: &str, method: &str) -> bool {
        candidates(class_name).iter().any(|c| {
            TABLE.iter().any(|(path, methods)| {
                (*path == c || alias(path).as_deref() == Some(c.as_str()))
                    && methods.contains(&method)
            })
        })
    }
}

/// Decompile `func` to IR with the full pipeline (used for template bodies).
/// The depth guard keeps `InlineCallRecovery` itself from running inside.
fn decompile_ir(code: &Bytecode, func: &Function, image: &ImageIndex, tt: TypeTable) -> Option<Ir> {
    let _guard = DepthGuard::enter();
    let mut ir = lift_with(code, func, image);
    super::optimize_with(code, func, &mut ir, tt);
    Some(ir)
}

/// `(file, first line, last line)` of the function's own code (`_own_span`).
fn own_span(func: &Function) -> Option<(usize, i64, i64)> {
    let refs = func.debug_info.as_ref()?;
    if refs.is_empty() {
        return None;
    }
    // Most common file (first-seen order for ties).
    let mut counts: Vec<(usize, usize)> = Vec::new();
    for &(f, _) in refs {
        match counts.iter_mut().find(|(k, _)| *k == f) {
            Some(e) => e.1 += 1,
            None => counts.push((f, 1)),
        }
    }
    let mut best = counts[0];
    for &c in &counts[1..] {
        if c.1 > best.1 {
            best = c;
        }
    }
    let file = best.0;
    let lines: Vec<i64> = refs
        .iter()
        .filter(|&&(f, _)| f == file)
        .map(|&(_, l)| l as i64)
        .collect();
    Some((file, *lines.iter().min().unwrap(), *lines.iter().max().unwrap()))
}

// Nodes the body scan accepts, mirroring `_MATCHABLE` minus `IRAssign`
// (handled at statement level).
fn is_matchable_expr(e: &Expr) -> bool {
    matches!(
        e,
        Expr::Arithmetic { .. }
            | Expr::Bool { .. }
            | Expr::Field { .. }
            | Expr::ArrayAccess { .. }
            | Expr::Call { .. }
            | Expr::Cast { .. }
            | Expr::Neg { .. }
            | Expr::Not { .. }
            | Expr::Ternary { .. }
            | Expr::New { .. }
            | Expr::StringConvert { .. }
    )
}

/// `_WEIGHTED`: nodes that count as structure for MIN_UNCONFIRMED_WEIGHT.
fn is_weighted(e: &Expr) -> bool {
    matches!(
        e,
        Expr::Arithmetic { .. }
            | Expr::Bool { .. }
            | Expr::Field { .. }
            | Expr::Call { .. }
            | Expr::New { .. }
            | Expr::ArrayAccess { .. }
            | Expr::Ternary { .. }
            | Expr::Neg { .. }
            | Expr::Not { .. }
            | Expr::StringConvert { .. }
    )
}

/// `_node_effects`: effects of the node itself, not of its operands.
fn node_effects(code: &Bytecode, tt: &TypeTable, ir: &Ir, e: ExprId) -> bool {
    match &ir[e] {
        Expr::Field { .. } | Expr::ArrayAccess { .. } | Expr::Call { .. } | Expr::New { .. } => true,
        Expr::Arithmetic { op, .. } => {
            if matches!(
                op,
                ArithOp::SDiv | ArithOp::UDiv | ArithOp::SMod | ArithOp::UMod
            ) {
                return true;
            }
            let ty = expr_type(code, tt, ir, e);
            !(is_float_ty(code, ty) || is_int_ty(code, ty))
        }
        _ => false,
    }
}

/// A node id inside a template/candidate IR for the rebuild walk.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum RNode {
    S(StmtId),
    E(ExprId),
}

/// `_scan_body`: count weight and parameter uses; reject bodies with locals of
/// their own, control flow, or parameters written.
fn scan_body(code: &Bytecode, tt: &TypeTable, ir: &Ir, template: &mut InlineTemplate, node: RNode) -> bool {
    match node {
        RNode::E(e) => scan_expr(code, tt, ir, template, e),
        RNode::S(s) => scan_stmt(code, tt, ir, template, s),
    }
}

fn scan_expr(
    code: &Bytecode,
    tt: &TypeTable,
    ir: &Ir,
    template: &mut InlineTemplate,
    e: ExprId,
) -> bool {
    if let Expr::Local { local } = ir[e] {
        let l = &ir[local];
        return match template.param_regs.get(&l.reg) {
            Some(&idx) if ir.local_web(local).is_none() => {
                *template.uses.entry(idx).or_insert(0) += 1;
                true
            }
            _ => false,
        };
    }
    if is_weighted(&ir[e]) {
        template.weight += 1;
    }
    if matches!(ir[e], Expr::Const { .. }) {
        return true;
    }
    if !is_matchable_expr(&ir[e]) {
        return false;
    }
    for c in ir.child_expr_exprs(e) {
        if !scan_expr(code, tt, ir, template, c) {
            return false;
        }
    }
    true
}

fn scan_stmt(
    code: &Bytecode,
    tt: &TypeTable,
    ir: &Ir,
    template: &mut InlineTemplate,
    s: StmtId,
) -> bool {
    match &ir[s] {
        Stmt::Assign { target, value } => {
            if matches!(ir[*target], Expr::Local { .. }) {
                return false;
            }
            scan_expr(code, tt, ir, template, *target)
                && scan_expr(code, tt, ir, template, *value)
        }
        // A bare expression statement is the expression itself in crashlink's IR.
        Stmt::Expr { expr } => scan_expr(code, tt, ir, template, *expr),
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Template construction (crashlink `_template`, `_rebuilt_templates`,
// `_rebuild`, `_shape`)
// ---------------------------------------------------------------------------

/// `_argument_types`: declared types of a call's arguments (`args`, without a
/// method's receiver). Only `IRCall` has them.
fn argument_types(code: &Bytecode, ir: &Ir, e: ExprId) -> Vec<RefType> {
    let Expr::Call { kind, target, .. } = &ir[e] else {
        return Vec::new();
    };
    let Some(t) = *target else { return Vec::new() };
    let fun_type: Option<RefType> = match &ir[t] {
        Expr::Const {
            value: Const::Fun(f),
        } => Some(fun_type(code, *f)),
        Expr::Field { ty, .. } => ty.as_fun(code).map(|_| *ty),
        _ => None,
    };
    let Some(ft) = fun_type.and_then(|t| t.as_fun(code)) else {
        return Vec::new();
    };
    // A method call's `args` excludes the receiver, which is args[0] of the
    // signature; static field calls pass all args.
    let skip = if *kind == CallKind::Method { 1 } else { 0 };
    ft.args.iter().skip(skip).copied().collect()
}

/// `_assignable`: whether a value of type `value` can be passed for a
/// parameter of type `param`.
fn assignable(code: &Bytecode, value: RefType, param: RefType) -> bool {
    if value == param {
        return true;
    }
    let v = &code.types[value.0];
    let p = &code.types[param.0];
    if std::mem::discriminant(v) != std::mem::discriminant(p) {
        return matches!(p, Type::Dyn);
    }
    if v.get_type_obj().is_some() && p.get_type_obj().is_some() {
        // value's class must derive from param's class.
        let mut cur = value;
        let mut seen: HashSet<usize> = HashSet::new();
        loop {
            if cur == param {
                return true;
            }
            if !seen.insert(cur.0) {
                return false;
            }
            let Some(o) = cur.as_obj(code) else { return false };
            let Some(sup) = o.super_ else { return false };
            if sup.0 >= code.types.len() {
                return false;
            }
            cur = sup;
        }
    }
    true
}

/// `_template`: decompile `func` and turn it into a matchable template.
fn make_template(
    code: &Bytecode,
    func: &Function,
    owner: usize,
    name: &str,
    instance: bool,
    image: &ImageIndex,
    tt: TypeTable,
) -> Option<InlineTemplate> {
    let fun_type = func.t.as_fun(code)?;
    let arg_types: Vec<RefType> = fun_type.args.clone();
    // Default arguments: the copies substitute the defaults.
    if arg_types
        .iter()
        .any(|t| matches!(code.types.get(t.0), Some(Type::Ref(_) | Type::Null(_))))
    {
        return None;
    }
    let ir = Arc::new(decompile_ir(code, func, image, tt)?);
    if !ir.default_args.is_empty() {
        return None;
    }
    let mut statements: Vec<StmtId> = match &ir[ir.root] {
        Stmt::Block(list) => list.clone(),
        _ => Vec::new(),
    };
    if let Some(&last) = statements.last() {
        if matches!(ir[last], Stmt::Return { value: None }) {
            statements.pop();
        }
    }
    let mut expression = None;
    if statements.len() == 1 {
        if let Stmt::Return {
            value: Some(v),
        } = ir[statements[0]]
        {
            expression = Some(v);
            statements.clear();
        } else if matches!(ir[statements[0]], Stmt::Return { value: None }) {
            return None;
        }
    }
    if expression.is_none() {
        // Only field/array stores and calls survive as statements.
        if statements.is_empty()
            || !statements.iter().all(|&s| match &ir[s] {
                Stmt::Assign { target, .. } => !matches!(ir[*target], Expr::Local { .. }),
                Stmt::Expr { expr } => matches!(ir[*expr], Expr::Call { .. }),
                _ => false,
            })
        {
            return None;
        }
    }
    let mut template = InlineTemplate {
        ir: ir.clone(),
        function: Some(func.findex),
        owner,
        name: name.to_string(),
        instance,
        param_types: arg_types.clone(),
        param_regs: (0..arg_types.len()).map(|r| (r as u32, r)).collect(),
        expression,
        statements,
        span: own_span(func),
        weight: 0,
        uses: HashMap::new(),
        ambiguous: false,
    };
    if let Some(e) = template.expression {
        if !scan_body(code, &tt, &ir, &mut template, RNode::E(e)) {
            return None;
        }
    } else {
        for i in 0..template.statements.len() {
            let s = template.statements[i];
            if !scan_body(code, &tt, &ir, &mut template, RNode::S(s)) {
                return None;
            }
        }
    }
    if template.uses.keys().copied().collect::<HashSet<_>>()
        != (0..arg_types.len()).collect::<HashSet<_>>()
    {
        return None; // an unused parameter's argument can't be recovered
    }
    template.weight += template
        .uses
        .values()
        .map(|&n| n as i64 - 1)
        .sum::<i64>();
    if template.weight == 0 {
        return None;
    }
    Some(template)
}

/// `_rebuilt_templates`: templates for inline functions that no longer exist,
/// from the copies the debug positions find.
fn rebuilt_templates(
    code: &Bytecode,
    surviving: &[InlineTemplate],
    image: &ImageIndex,
    tt: TypeTable,
) -> Vec<InlineTemplate> {
    if code.debug_files.as_ref().is_none_or(|f| f.is_empty()) {
        return Vec::new();
    }
    let Some(mut finder) = InlineFinder::new(code) else {
        return Vec::new();
    };
    let found = finder.find();
    let owners = classes_by_path(code);
    let known: HashSet<(usize, i64)> = surviving
        .iter()
        .filter_map(|t| t.span.map(|(f, a, _)| (f, a)))
        .collect();
    // First pass, sequential: for every inlined function that can be rebuilt,
    // pick its rebuild site and host, and record the host's findex in
    // first-use order. The selection logic (shape, smallest site, host size
    // cap) is unchanged from the old single loop; the `names` dedup and the
    // `decompile_ir` calls move to the passes below.
    let mut jobs: Vec<RebuildJob> = Vec::new();
    let mut host_order: Vec<usize> = Vec::new();
    let mut host_seen: HashSet<usize> = HashSet::new();
    for inlined in &found {
        if inlined.kind != "source"
            || inlined.real_name.is_some()
            || known.contains(&(inlined.file, inlined.first_line))
        {
            continue;
        }
        let Some(owner) = owner_of(&owners, &inlined.path) else {
            continue;
        };
        let name = format!("inlineL{}", inlined.first_line);
        if inlined.sites.len() < MIN_REBUILD_COPIES {
            continue;
        }
        let shapes = finder.shapes_of(inlined);
        let Some(shape) = shapes.first() else { continue };
        let site = shape
            .sites()
            .min_by_key(|s| {
                code.get(RefFun(s.findex))
                    .as_fn()
                    .map(|f| f.ops.len())
                    .unwrap_or(0)
            })
            .expect("shape has sites");
        let findex = site.findex;
        match code.get(RefFun(findex)).as_fn() {
            Some(f) if f.ops.len() <= MAX_REBUILD_HOST_OPS => {}
            _ => continue,
        }
        if host_seen.insert(findex) {
            host_order.push(findex);
        }
        jobs.push(RebuildJob {
            owner,
            file: inlined.file,
            first_line: inlined.first_line,
            last_line: inlined.last_line,
            name,
            findex,
            body_ops: site.ops.iter().copied().collect(),
            varying: varying_constant_ops(code, site, shape),
        });
    }

    // Second pass: decompile each unique host once. These are independent
    // lift+optimize runs (the depth guard keeps InlineCallRecovery itself
    // out and the typeargs/arraytypes caches are per-thread), so they run in
    // parallel; results are merged in first-use order so the output matches
    // a sequential run. HLBC_NO_PARALLEL=1 forces the sequential path.
    let decompile_host = |findex: usize| -> Option<Ir> {
        let host = code.get(RefFun(findex)).as_fn().expect("filtered host");
        decompile_ir(code, host, image, tt)
    };
    let host_irs: Vec<Option<Ir>> = if std::env::var_os("HLBC_NO_PARALLEL").is_some() {
        host_order.iter().map(|&f| decompile_host(f)).collect()
    } else {
        host_order.par_iter().map(|&f| decompile_host(f)).collect()
    };
    let hosts: HashMap<usize, Option<Ir>> = host_order
        .iter()
        .copied()
        .zip(host_irs)
        .collect();

    // Third pass, sequential in `found` order: rebuild each template from
    // its host's IR, exactly as the old single loop did. The `names` dedup
    // happens here on success, matching the old loop's check timing.
    let mut names: HashSet<(usize, String)> = HashSet::new();
    let mut result = Vec::new();
    for job in &jobs {
        // A job pushed before an earlier same-(owner,name) job succeeded must
        // be skipped now, matching the old loop's `names` check timing.
        if names.contains(&(job.owner, job.name.clone())) {
            continue;
        }
        let Some(ir) = hosts.get(&job.findex).and_then(|o| o.as_ref()) else {
            continue;
        };
        let Some(mut template) = rebuild_template(
            code,
            ir,
            &job.body_ops,
            &job.varying,
            job.owner,
            &job.name,
            tt,
        ) else {
            continue;
        };
        template.span = Some((job.file, job.first_line, job.last_line));
        names.insert((job.owner, job.name.clone()));
        result.push(template);
    }
    result
}

/// One inlined function's rebuild inputs, picked in [`rebuilt_templates`]'s
/// first (sequential) pass so the host decompiles can run in parallel.
struct RebuildJob {
    owner: usize,
    file: usize,
    first_line: i64,
    last_line: i64,
    name: String,
    /// The host function whose decompiled IR holds the copy.
    findex: usize,
    /// Opcodes of the copy, in order (`site.ops`).
    body_ops: HashSet<usize>,
    /// Opcodes of `site` loading a constant other copies load differently.
    varying: HashSet<usize>,
}

/// `_varying_constant_ops`: opcodes of `site` loading a constant that other
/// copies of the same shape load differently. Counts constants the way
/// `InlineFinder._canonical` indexes them.
fn varying_constant_ops(code: &Bytecode, site: &InlineSite, shape: &Shape) -> HashSet<usize> {
    let varying: HashSet<usize> = shape
        .varying_constants
        .iter()
        .map(|(i, _, _)| *i)
        .collect();
    if varying.is_empty() {
        return HashSet::new();
    }
    let Some(func) = code.get(RefFun(site.findex)).as_fn() else {
        return HashSet::new();
    };
    let mut ops = HashSet::new();
    let mut position = 0usize;
    for &k in &site.ops {
        for operand in operands(&func.ops[k], k) {
            if operand.value.is_some() {
                if varying.contains(&position) {
                    ops.insert(k);
                }
                position += 1;
            }
        }
    }
    ops
}

/// The source op index of a node (`src_op_idxs`; our side table keeps the
/// primary one).
fn node_src_op(ir: &Ir, n: RNode) -> Option<u32> {
    match n {
        RNode::S(s) => ir.stmt_src_op(s),
        RNode::E(e) => ir.expr_src_op(e),
    }
}

/// `has_body`: the subtree has any in-body node (memoized).
fn has_body(
    ir: &Ir,
    n: RNode,
    body_ops: &HashSet<usize>,
    varying: &HashSet<usize>,
    contains: &mut HashMap<RNode, bool>,
) -> bool {
    if let Some(&v) = contains.get(&n) {
        return v;
    }
    let in_body = |ir: &Ir, n: RNode| -> bool {
        match node_src_op(ir, n) {
            Some(op) => body_ops.contains(&(op as usize)) && !varying.contains(&(op as usize)),
            None => false,
        }
    };
    let mut kids: Vec<RNode> = Vec::new();
    match n {
        RNode::S(s) => {
            for c in ir.child_stmts(s) {
                kids.push(RNode::S(c));
            }
            for e in ir.child_exprs(s) {
                kids.push(RNode::E(e));
            }
        }
        RNode::E(e) => {
            for c in ir.child_expr_exprs(e) {
                kids.push(RNode::E(c));
            }
        }
    }
    let v = in_body(ir, n) || kids.iter().any(|&k| has_body(ir, k, body_ops, varying, contains));
    contains.insert(n, v);
    v
}

/// `_rebuild`: a copy's body as a template — the one expression built from
/// `body_ops`, its other parts turned into parameters.
fn rebuild_template(
    code: &Bytecode,
    ir: &Ir,
    body_ops: &HashSet<usize>,
    varying: &HashSet<usize>,
    owner: usize,
    name: &str,
    tt: TypeTable,
) -> Option<InlineTemplate> {
    // Collect all nodes and parents.
    let mut parents: HashMap<RNode, Option<RNode>> = HashMap::new();
    let mut nodes: Vec<RNode> = Vec::new();
    let mut seen: HashSet<RNode> = HashSet::new();
    let mut pending: Vec<(RNode, Option<RNode>)> = Vec::new();
    if let Stmt::Block(list) = &ir[ir.root] {
        for &s in list.iter() {
            pending.push((RNode::S(s), None));
        }
    }
    while let Some((node, parent)) = pending.pop() {
        if !seen.insert(node) {
            continue;
        }
        parents.insert(node, parent);
        nodes.push(node);
        match node {
            RNode::S(s) => {
                for c in ir.child_stmts(s) {
                    pending.push((RNode::S(c), Some(node)));
                }
                for e in ir.child_exprs(s) {
                    pending.push((RNode::E(e), Some(node)));
                }
            }
            RNode::E(e) => {
                for c in ir.child_expr_exprs(e) {
                    pending.push((RNode::E(c), Some(node)));
                }
            }
        }
    }

    let in_body = |ir: &Ir, n: RNode| -> bool {
        match node_src_op(ir, n) {
            Some(op) => body_ops.contains(&(op as usize)) && !varying.contains(&(op as usize)),
            None => false,
        }
    };

    // Roots: topmost in-body expressions.
    let mut roots: Vec<RNode> = Vec::new();
    for &n in &nodes {
        let RNode::E(e) = n else { continue };
        if matches!(ir[e], Expr::Local { .. }) || !in_body(ir, n) {
            continue;
        }
        let mut node = n;
        while let Some(Some(p)) = parents.get(&node).copied() {
            if let RNode::E(pe) = p {
                if matches!(ir[pe], Expr::Local { .. }) || !in_body(ir, p) {
                    break;
                }
                node = p;
            } else {
                break;
            }
        }
        if !roots.contains(&node) {
            roots.push(node);
        }
    }
    if roots.len() != 1 {
        return None; // several statements: only expression bodies are rebuilt
    }
    let mut root = roots[0];
    // A conversion around the result is the caller's use of it.
    while let RNode::E(e) = root {
        if let Expr::Cast { expr, .. } = ir[e] {
            let inner = RNode::E(expr);
            if in_body(ir, inner) {
                root = inner;
                continue;
            }
        }
        break;
    }
    debug_assert!(matches!(root, RNode::E(_)));

    // Build the template expression recursively into a fresh arena.
    struct Ctx<'x> {
        code: &'x Bytecode,
        ir: &'x Ir,
        tt: TypeTable,
        body_ops: &'x HashSet<usize>,
        varying: &'x HashSet<usize>,
        contains: HashMap<RNode, bool>,
        root: RNode,
        params: Vec<RNode>,
        param_types: Vec<RefType>,
        by_local: HashMap<(Box<str>, u32), usize>,
        out: Ir,
        expr_map: HashMap<ExprId, ExprId>,
    }

    impl<'x> Ctx<'x> {
        fn has_body(&mut self, n: RNode) -> bool {
            let body_ops = self.body_ops;
            let varying = self.varying;
            has_body(self.ir, n, body_ops, varying, &mut self.contains)
        }
        /// `is_parameter`: locals always; constants loaded outside the body or
        /// differently per copy; anything without body ops.
        fn is_parameter(&mut self, n: RNode) -> bool {
            let RNode::E(e) = n else { return false };
            if matches!(self.ir[e], Expr::Local { .. }) {
                return true;
            }
            if matches!(self.ir[e], Expr::Const { .. }) {
                let op = self.ir.expr_src_op(e);
                return op.is_some_and(|o| self.varying.contains(&(o as usize)))
                    || (op.is_some() && !self.body_ops.contains(&(op.unwrap() as usize)));
            }
            !self.has_body(n)
        }
        fn parameter(&mut self, n: RNode, slot: Option<RefType>) -> Option<ExprId> {
            let RNode::E(e) = n else { return None };
            // Dedup key for locals: (name, reg).
            let key = match &self.ir[e] {
                Expr::Local { local } => {
                    let l = &self.ir[*local];
                    Some((l.name.clone(), l.reg))
                }
                _ => None,
            };
            let index = key
                .as_ref()
                .and_then(|k| self.by_local.get(k).copied())
                .unwrap_or_else(|| {
                    let i = self.params.len();
                    self.params.push(n);
                    // An untyped `null` takes the type of the argument it is
                    // passed as.
                    let mut typ = expr_type(self.code, &self.tt, self.ir, e);
                    if matches!(self.ir[e], Expr::Const { value: Const::Null }) {
                        if let Some(s) = slot {
                            typ = s;
                        }
                    }
                    self.param_types.push(typ);
                    if let Some(k) = key.clone() {
                        self.by_local.insert(k, i);
                    }
                    i
                });
            let typ = self.param_types[index];
            if typ.0 >= self.code.types.len() {
                return None;
            }
            // Fresh local `v{index}` in the output IR.
            let local = Local {
                name: format!("v{index}").into(),
                debug_name: None,
                reg: index as u32,
                version: 0,
                ty: typ,
                defining_op: None,
                flags: LocalFlags::default(),
                array_elem: None,
                native_elem: None,
            };
            let lid = self.out.push_local(local);
            Some(self.out.push_expr(Expr::Local { local: lid }))
        }

        /// Rebuild `n` into `out`; `slot` is the declared argument type when
        /// `n` sits in a call's `args` at a typed position.
        fn build(&mut self, n: RNode, slot: Option<RefType>) -> Option<RNode> {
            match n {
                RNode::S(s) => self.build_stmt(s).map(RNode::S),
                RNode::E(e) => {
                    if n != self.root && self.is_parameter(n) {
                        return self.parameter(n, slot).map(RNode::E);
                    }
                    self.build_expr(e).map(RNode::E)
                }
            }
        }

        fn build_stmt(&mut self, s: StmtId) -> Option<StmtId> {
            let new = match &self.ir[s] {
                Stmt::Assign { target, value } => {
                    let t = self.build(RNode::E(*target), None)?;
                    let v = self.build(RNode::E(*value), None)?;
                    let (RNode::E(t), RNode::E(v)) = (t, v) else { return None };
                    Stmt::Assign { target: t, value: v }
                }
                Stmt::Expr { expr } => {
                    let e = self.build(RNode::E(*expr), None)?;
                    let RNode::E(e) = e else { return None };
                    Stmt::Expr { expr: e }
                }
                _ => return None,
            };
            Some(self.out.push_stmt(new))
        }

        fn build_expr(&mut self, e: ExprId) -> Option<ExprId> {
            if let Some(&m) = self.expr_map.get(&e) {
                return Some(m);
            }
            let node = self.ir[e].clone();
            // Slots apply only to `IRCall.args` (`_argument_types`).
            let slots = argument_types(self.code, self.ir, e);
            let mut built: Vec<(usize, ExprId)> = Vec::new();
            let mut i = 0;
            while let Some(c) = expr_child(&node, i) {
                let slot = arg_slot(&node, i, &slots);
                let b = self.build(RNode::E(c), slot)?;
                let RNode::E(b) = b else { return None };
                built.push((i, b));
                i += 1;
            }
            let mut new_node = node;
            for (i, b) in built {
                if let Some(slot) = expr_child_mut(&mut new_node, i) {
                    *slot = b;
                }
            }
            let id = self.out.push_expr(new_node);
            if let Some(op) = self.ir.expr_src_op(e) {
                self.out.set_expr_src_op(id, op);
            }
            self.expr_map.insert(e, id);
            Some(id)
        }
    }

    /// The declared-type slot for the child at `expr_child` index `i` of a
    /// call node (position within `args`).
    fn arg_slot(node: &Expr, i: usize, slots: &[RefType]) -> Option<RefType> {
        let Expr::Call { target, args, .. } = node else {
            return None;
        };
        let base = usize::from(target.is_some());
        let pos = i.checked_sub(base)?;
        if pos < args.len() {
            slots.get(pos).copied()
        } else {
            None
        }
    }

    let mut cx = Ctx {
        code,
        ir,
        tt,
        body_ops,
        varying,
        contains: HashMap::new(),
        root,
        params: Vec::new(),
        param_types: Vec::new(),
        by_local: HashMap::new(),
        out: Ir::new(),
        expr_map: HashMap::new(),
    };

    let built = cx.build(root, None)?;
    let RNode::E(expression) = built else { return None };
    if !has_operation(&cx.out, expression) {
        // A lone constant is an `inline var`; a bare field chain is a receiver.
        return None;
    }
    // Scan the built body.
    let out_arc = Arc::new(cx.out);
    let param_types = cx.param_types;
    let mut template = InlineTemplate {
        ir: out_arc.clone(),
        function: None,
        owner,
        name: name.to_string(),
        instance: false,
        param_regs: (0..param_types.len()).map(|i| (i as u32, i)).collect(),
        param_types,
        expression: Some(expression),
        statements: Vec::new(),
        span: None,
        weight: 0,
        uses: HashMap::new(),
        ambiguous: false,
    };
    if !scan_body(code, &tt, &out_arc, &mut template, RNode::E(expression)) {
        return None;
    }
    if template.uses.keys().copied().collect::<HashSet<_>>()
        != (0..template.param_types.len()).collect::<HashSet<_>>()
    {
        return None;
    }
    template.weight += template
        .uses
        .values()
        .map(|&n| n as i64 - 1)
        .sum::<i64>();
    if template.weight <= 0 {
        return None;
    }
    Some(template)
}

/// `_has_operation`: the node itself is weighted (not IRField), or any
/// descendant is.
fn has_operation(ir: &Ir, e: ExprId) -> bool {
    if is_weighted(&ir[e]) && !matches!(ir[e], Expr::Field { .. }) {
        return true;
    }
    for c in ir.child_expr_exprs(e) {
        if has_operation(ir, c) {
            return true;
        }
    }
    false
}

/// `_classes_by_path`: classes by the path of the module that declares them.
fn classes_by_path(code: &Bytecode) -> HashMap<String, usize> {
    let mut result: HashMap<String, usize> = HashMap::new();
    for (ti, typ) in code.types.iter().enumerate() {
        let Some(obj) = typ.get_type_obj() else { continue };
        let name = obj.name(code);
        let parts: Vec<&str> = name.split('.').collect();
        let Some(last) = parts.last() else { continue };
        if last.starts_with('$')
            || last.ends_with("_Impl_")
            || parts[..parts.len() - 1].iter().any(|p| p.starts_with('_'))
        {
            continue;
        }
        result
            .entry(format!("{}.hx", parts.join("/")))
            .or_insert(ti);
    }
    result
}

/// `_owner_of`: the class declared at or above `path`.
fn owner_of(owners: &HashMap<String, usize>, path: &str) -> Option<usize> {
    let path = path.replace('\\', "/");
    let parts: Vec<&str> = path.split('/').collect();
    for i in 0..parts.len() {
        if let Some(&owner) = owners.get(&parts[i..].join("/")) {
            return Some(owner);
        }
    }
    None
}

/// `_shape`: text identifying a body up to its parameters.
fn shape(template: &InlineTemplate) -> String {
    let names: HashMap<u32, String> = template
        .param_regs
        .iter()
        .map(|(&reg, &index)| (reg, format!("${index}")))
        .collect();
    fn text(ir: &Ir, e: ExprId, names: &HashMap<u32, String>, out: &mut String) {
        match &ir[e] {
            Expr::Local { local } => {
                let l = &ir[*local];
                out.push_str(names.get(&l.reg).map(|s| s.as_str()).unwrap_or("?"));
            }
            Expr::Const { value } => {
                out.push_str("const(");
                out.push_str(&format!("{value:?}"));
                out.push(')');
            }
            other => {
                out.push_str(expr_variant(other));
                out.push_str(&shape_attrs(other));
                out.push('(');
                let mut first = true;
                for c in ir.child_expr_exprs(e) {
                    if !first {
                        out.push(',');
                    }
                    first = false;
                    text(ir, c, names, out);
                }
                out.push(')');
            }
        }
    }
    /// The `op`/`field_name`/`call_type` attributes `_shape` appends.
    fn shape_attrs(e: &Expr) -> String {
        match e {
            Expr::Arithmetic { op, .. } => format!(".{op:?}"),
            Expr::Bool { op, .. } => format!(".{op:?}"),
            Expr::Field { name, .. } => format!(".{name}"),
            Expr::Call { kind, .. } => format!(".{kind:?}"),
            _ => String::new(),
        }
    }
    fn stmt_text(ir: &Ir, s: StmtId, names: &HashMap<u32, String>, out: &mut String) {
        out.push_str(stmt_variant(&ir[s]));
        out.push('(');
        let mut first = true;
        for e in ir.child_exprs(s) {
            if !first {
                out.push(',');
            }
            first = false;
            expr_text(ir, e, names, out);
        }
        for c in ir.child_stmts(s) {
            if !first {
                out.push(',');
            }
            first = false;
            stmt_text(ir, c, names, out);
        }
        out.push(')');
    }
    fn expr_text(ir: &Ir, e: ExprId, names: &HashMap<u32, String>, out: &mut String) {
        text(ir, e, names, out);
    }
    let types: Vec<String> = template.param_types.iter().map(|t| t.0.to_string()).collect();
    let mut body = String::new();
    if let Some(e) = template.expression {
        text(&template.ir, e, &names, &mut body);
    } else {
        for (i, &s) in template.statements.iter().enumerate() {
            if i > 0 {
                body.push(';');
            }
            stmt_text(&template.ir, s, &names, &mut body);
        }
    }
    format!("{}|{}", types.join(","), body)
}

fn build_templates(code: &Bytecode) -> Vec<InlineTemplate> {
    let image = ImageIndex::build(code);
    let tt = TypeTable::new(code);
    let (called_fns, dispatched) = called(code);
    let overridden = overridden(code);
    // `_method_registry`: findex -> (owner type index, name, instance).
    let mut registry: HashMap<usize, (usize, String, bool)> = HashMap::new();
    for (ti, typ) in code.types.iter().enumerate() {
        let Some(obj) = typ.get_type_obj() else { continue };
        let obj_name_s = obj.name(code).to_string();
        let obj_static = is_static_name(&obj_name_s);
        for proto in &obj.protos {
            if code.get(proto.findex).as_fn().is_some() {
                registry.insert(
                    proto.findex.0,
                    (ti, str_of(code, proto.name).to_string(), true),
                );
            }
        }
        for (field, findex) in &obj.bindings {
            if code.get(*findex).as_fn().is_some() {
                if let Some(f) = obj.fields.get(field.0) {
                    registry.insert(
                        findex.0,
                        (ti, str_of(code, f.name).to_string(), !obj_static),
                    );
                }
            }
        }
    }
    // The expensive step: decompile each surviving candidate's body through
    // the full lift+optimize pipeline to a template. Candidates are filtered
    // in registry order; `make_template` calls are independent (the pipeline's
    // depth guard keeps InlineCallRecovery itself out, and per-thread type
    // analyses are rebuilt per worker), so they run in parallel and the
    // results are merged in the same order — the output is identical to a
    // sequential run. HLBC_NO_PARALLEL=1 forces the sequential path.
    let mut templates: Vec<InlineTemplate> = Vec::new();
    let mut candidates: Vec<(usize, usize, String, bool)> = Vec::new();
    for (findex, (owner, name, instance)) in &registry {
        if called_fns.contains(findex)
            || dispatched.contains(name)
            || name == "__constructor__"
            || overridden.contains(&(*owner, name.clone()))
        {
            continue;
        }
        let Some(func) = code.get(RefFun(*findex)).as_fn() else {
            continue;
        };
        if func.ops.len() > MAX_TEMPLATE_OPS {
            continue;
        }
        // The std keeps methods nothing calls for reflection; its sources say
        // which ones are inline.
        if is_std(code, func)
            && !std_inline::is_std_inline(&destaticify(&obj_name(code, RefType(*owner))), name)
        {
            continue;
        }
        candidates.push((*findex, *owner, name.clone(), *instance));
    }
    let build_one = |c: &(usize, usize, String, bool)| {
        let (findex, owner, name, instance) = (c.0, c.1, &c.2, c.3);
        let func = code.get(RefFun(findex)).as_fn().expect("filtered candidate");
        make_template(code, func, owner, name, instance, &image, tt)
    };
    let built: Vec<Option<InlineTemplate>> = if std::env::var_os("HLBC_NO_PARALLEL").is_some() {
        candidates.iter().map(build_one).collect()
    } else {
        candidates.par_iter().map(build_one).collect()
    };
    templates.extend(built.into_iter().flatten());
    templates.extend(rebuilt_templates(code, &templates, &image, tt));
    // Mark duplicates by shape.
    let mut by_shape: HashMap<String, Vec<usize>> = HashMap::new();
    for (i, t) in templates.iter().enumerate() {
        by_shape.entry(shape(t)).or_default().push(i);
    }
    for same in by_shape.values() {
        if same.len() > 1 {
            for &i in same {
                templates[i].ambiguous = true;
            }
        }
    }
    templates
}

// ---------------------------------------------------------------------------
// Matching (crashlink `_Match`, `_effectful`, `_assignable`)
// ---------------------------------------------------------------------------

struct Matcher<'a> {
    code: &'a Bytecode,
    tt: TypeTable,
    template: &'a InlineTemplate,
    tir: &'a Ir,
    env: HashMap<usize, ExprId>,
    /// In evaluation order: index of each effectful argument, -1 for body effects.
    events: Vec<i64>,
}

impl<'a> Matcher<'a> {
    fn new(code: &'a Bytecode, tt: TypeTable, template: &'a InlineTemplate) -> Matcher<'a> {
        Matcher {
            code,
            tt,
            template,
            tir: &*template.ir,
            env: HashMap::new(),
            events: Vec::new(),
        }
    }

    /// `node()`: match template node `p` against target node `t`, recording
    /// when the body's own effects happen.
    fn node(&mut self, t_ir: &Ir, p: RNode, t: RNode) -> bool {
        match (p, t) {
            (RNode::E(pe), RNode::E(te)) => {
                if let Expr::Local { local } = self.tir[pe] {
                    let reg = self.tir[local].reg;
                    let Some(&idx) = self.template.param_regs.get(&reg) else {
                        return false;
                    };
                    return self.bind(t_ir, idx, te);
                }
                if !self.node_inner(t_ir, p, t) {
                    return false;
                }
                // Body's own effect happens after its operands.
                if node_effects(self.code, &self.tt, self.tir, pe) {
                    self.events.push(-1);
                }
                true
            }
            (RNode::S(ps), RNode::S(_)) => {
                if !self.node_inner(t_ir, p, t) {
                    return false;
                }
                // IRAssign always counts as a body effect; an expression
                // statement's effect was recorded by its own node() call.
                if matches!(self.tir[ps], Stmt::Assign { .. }) {
                    self.events.push(-1);
                }
                true
            }
            _ => false,
        }
    }

    fn node_inner(&mut self, t_ir: &Ir, p: RNode, t: RNode) -> bool {
        match (p, t) {
            (RNode::E(pe), RNode::E(te)) => self.expr_node(t_ir, pe, te),
            (RNode::S(ps), RNode::S(ts)) => self.stmt_node(t_ir, ps, ts),
            _ => false,
        }
    }

    fn stmt_node(&mut self, t_ir: &Ir, ps: StmtId, ts: StmtId) -> bool {
        match (&self.tir[ps], &t_ir[ts]) {
            (
                Stmt::Assign {
                    target: pt,
                    value: pv,
                },
                Stmt::Assign {
                    target: tt_,
                    value: tv,
                },
            ) => {
                self.node(t_ir, RNode::E(*pt), RNode::E(*tt_))
                    && self.node(t_ir, RNode::E(*pv), RNode::E(*tv))
            }
            (Stmt::Expr { expr: pe }, Stmt::Expr { expr: te }) => {
                // The expression itself is the statement node in crashlink's IR;
                // match it with full node() semantics (param locals bind).
                self.node(t_ir, RNode::E(*pe), RNode::E(*te))
            }
            _ => false,
        }
    }

    fn expr_node(&mut self, t_ir: &Ir, pe: ExprId, te: ExprId) -> bool {
        let p = &self.tir[pe];
        let t = &t_ir[te];
        if std::mem::discriminant(p) != std::mem::discriminant(t) {
            return false;
        }
        match (p, t) {
            (Expr::Const { value: pv }, Expr::Const { value: tv }) => pv == tv,
            (
                Expr::Arithmetic {
                    op: po,
                    left: pl,
                    right: pr,
                    step: ps,
                },
                Expr::Arithmetic {
                    op: to,
                    left: tl,
                    right: tr,
                    step: ts,
                },
            ) => {
                po == to
                    && ps == ts
                    && self.node(t_ir, RNode::E(*pl), RNode::E(*tl))
                    && self.node(t_ir, RNode::E(*pr), RNode::E(*tr))
            }
            (
                Expr::Bool {
                    op: po,
                    left: pl,
                    right: pr,
                },
                Expr::Bool {
                    op: to,
                    left: tl,
                    right: tr,
                },
            ) => {
                if po == to
                    && self.node_opt(t_ir, *pl, *tl)
                    && self.node_opt(t_ir, *pr, *tr)
                {
                    return true;
                }
                swapped(*po) == *to
                    && pl.is_some()
                    && pr.is_some()
                    && self.node_opt(t_ir, *pl, *tr)
                    && self.node_opt(t_ir, *pr, *tl)
            }
            (
                Expr::Field {
                    name: pn,
                    target: pt,
                    ..
                },
                Expr::Field {
                    name: tn,
                    target: tt_,
                    ..
                },
            ) => pn == tn && self.node(t_ir, RNode::E(*pt), RNode::E(*tt_)),
            (
                Expr::ArrayAccess {
                    array: pa,
                    index: pi,
                    ..
                },
                Expr::ArrayAccess {
                    array: ta,
                    index: ti,
                    ..
                },
            ) => {
                self.node(t_ir, RNode::E(*pa), RNode::E(*ta))
                    && self.node(t_ir, RNode::E(*pi), RNode::E(*ti))
            }
            (
                Expr::Call {
                    kind: pk,
                    target: pt,
                    args: pa,
                    ..
                },
                Expr::Call {
                    kind: tk,
                    target: tt_,
                    args: ta,
                    ..
                },
            ) => {
                pk == tk
                    && pa.len() == ta.len()
                    && self.node_opt(t_ir, *pt, *tt_)
                    && pa.iter()
                        .zip(ta.iter())
                        .all(|(&x, &y)| self.node(t_ir, RNode::E(x), RNode::E(y)))
            }
            (
                Expr::Cast {
                    target_ty: pt,
                    expr: pe2,
                    ..
                },
                Expr::Cast {
                    target_ty: tt_,
                    expr: te2,
                    ..
                },
            ) => pt == tt_ && self.node(t_ir, RNode::E(*pe2), RNode::E(*te2)),
            (Expr::Neg { expr: pe2 }, Expr::Neg { expr: te2 })
            | (Expr::Not { expr: pe2 }, Expr::Not { expr: te2 }) => {
                self.node(t_ir, RNode::E(*pe2), RNode::E(*te2))
            }
            (
                Expr::Ternary {
                    cond: pc,
                    then_expr: pt,
                    else_expr: pe2,
                    ..
                },
                Expr::Ternary {
                    cond: tc,
                    then_expr: tt_,
                    else_expr: te2,
                    ..
                },
            ) => {
                self.node(t_ir, RNode::E(*pc), RNode::E(*tc))
                    && self.node(t_ir, RNode::E(*pt), RNode::E(*tt_))
                    && self.node(t_ir, RNode::E(*pe2), RNode::E(*te2))
            }
            (Expr::New { ty: pt, args: pa }, Expr::New { ty: tt_, args: ta }) => {
                pt == tt_
                    && pa.len() == ta.len()
                    && pa.iter()
                        .zip(ta.iter())
                        .all(|(&x, &y)| self.node(t_ir, RNode::E(x), RNode::E(y)))
            }
            (
                Expr::StringConvert { value: pv },
                Expr::StringConvert { value: tv },
            ) => self.node(t_ir, RNode::E(*pv), RNode::E(*tv)),
            _ => false,
        }
    }

    fn node_opt(&mut self, t_ir: &Ir, p: Option<ExprId>, t: Option<ExprId>) -> bool {
        match (p, t) {
            (None, None) => true,
            (Some(p), Some(t)) => self.node(t_ir, RNode::E(p), RNode::E(t)),
            _ => false,
        }
    }

    fn bind(&mut self, t_ir: &Ir, index: usize, te: ExprId) -> bool {
        if let Some(&bound) = self.env.get(&index) {
            return expr_eq(t_ir, bound, te, true);
        }
        let value_ty = expr_type(self.code, &self.tt, t_ir, te);
        let param_ty = self.template.param_types[index];
        if !assignable(self.code, value_ty, param_ty) {
            return false;
        }
        self.env.insert(index, te);
        if effectful(self.code, &self.tt, t_ir, te) {
            self.events.push(index as i64);
        }
        true
    }

    /// The call evaluates each argument once, in parameter order, before the
    /// body; the copy evaluated them where the body read them (`valid`).
    fn valid(&self) -> bool {
        let n_params = self.template.param_types.len() as i64;
        let mut last = -1i64;
        for &event in &self.events {
            if event < 0 {
                last = n_params;
            } else {
                let e = event as usize;
                if event < last || self.template.uses.get(&e).copied().unwrap_or(0) > 1 {
                    return false;
                }
                last = event;
            }
        }
        true
    }
}

/// `_effectful`: whether evaluating `expr` once instead of where the body read
/// it could be observed.
fn effectful(code: &Bytecode, tt: &TypeTable, ir: &Ir, e: ExprId) -> bool {
    has_effects(code, tt, ir, e) && !is_pure_numeric_cast_tree(code, tt, ir, e)
}

// ---------------------------------------------------------------------------
// The pass (crashlink `IRInlineCallRecovery`)
// ---------------------------------------------------------------------------

/// Puts copies of inline functions back as calls
/// (`IRInlineCallRecovery`, pipeline slot at the very end).
pub fn inline_call_recovery(ctx: &mut PassCtx) -> bool {
    if collapsing_disabled() {
        return false;
    }
    let _guard = DepthGuard::enter();
    let code = ctx.code;
    let func = ctx.func;
    let tt = ctx.tt;
    let index = inline_index(code);
    if index.templates.is_empty() {
        return false;
    }
    let own = func.findex.0;
    let positions = func.debug_info.clone();
    let ir = &mut *ctx.ir;
    let mut changed = false;

    // Collect every Block statement (pre-order: parents before children).
    let mut blocks: Vec<StmtId> = Vec::new();
    {
        let mut stack = vec![ir.root];
        while let Some(id) = stack.pop() {
            if let Stmt::Block(_) = ir[id] {
                blocks.push(id);
            }
            let kids = ir.child_stmts(id);
            for c in kids.into_iter().rev() {
                stack.push(c);
            }
        }
    }

    for blk in blocks {
        if !matches!(ir[blk], Stmt::Block(_)) {
            continue;
        }
        // Take the statement list out to satisfy the borrow checker.
        let stmts = match &mut ir.stmts[blk.0 as usize] {
            Stmt::Block(list) => std::mem::take(list),
            _ => unreachable!(),
        };
        let mut result: Vec<StmtId> = Vec::new();
        let mut i = 0;
        while i < stmts.len() {
            // Try statement-level templates.
            let key = stmt_node_key(ir, stmts[i]);
            let mut replaced = false;
            if let Some(cands) = index.statements.get(&key) {
                for &ti in cands {
                    let template = index.template(ti);
                    let n = template.statements.len();
                    if template.findex() == Some(own) || i + n > stmts.len() {
                        continue;
                    }
                    let mut m = Matcher::new(code, tt, template);
                    let mut ok = true;
                    for (j, &ps) in template.statements.iter().enumerate() {
                        if !m.node(ir, RNode::S(ps), RNode::S(stmts[i + j])) {
                            ok = false;
                            break;
                        }
                    }
                    if ok && m.valid() {
                        let nodes: Vec<RNode> =
                            stmts[i..i + n].iter().map(|&s| RNode::S(s)).collect();
                        let accept = if template.function.is_some()
                            && template.weight >= MIN_UNCONFIRMED_WEIGHT
                        {
                            true
                        } else {
                            positioned(ir, &m, template, &nodes, positions.as_deref())
                        };
                        if accept {
                            if let Some(call_e) = build_call(ir, code, tt, template, &m) {
                                // adopt(): the new statement carries the union of
                                // the replaced statements' source ops; our side
                                // table keeps the primary (lowest) one.
                                let op = stmts[i..i + n]
                                    .iter()
                                    .filter_map(|&s| ir.stmt_src_op(s))
                                    .min();
                                let call_stmt = ir.push_stmt(Stmt::Expr { expr: call_e });
                                if let Some(op) = op {
                                    ir.set_stmt_src_op(call_stmt, op);
                                    ir.set_expr_src_op(call_e, op);
                                }
                                result.push(call_stmt);
                                i += n;
                                replaced = true;
                                changed = true;
                                break;
                            }
                        }
                    }
                }
            }
            if replaced {
                continue;
            }
            let s = stmts[i];
            rewrite_stmt_children(ir, code, &index, tt, own, s, positions.as_deref());
            result.push(s);
            i += 1;
        }
        if let Stmt::Block(list) = &mut ir.stmts[blk.0 as usize] {
            *list = result;
        }
    }
    changed
}

/// `_positioned`: whether an opcode of the copy (not of its arguments) sits on
/// the template's own lines.
fn positioned(
    ir: &Ir,
    m: &Matcher,
    template: &InlineTemplate,
    nodes: &[RNode],
    positions: Option<&[(usize, usize)]>,
) -> bool {
    let Some((file, first, last)) = template.span else {
        return false;
    };
    let Some(positions) = positions else {
        return false;
    };
    let arguments: HashSet<ExprId> = m.env.values().copied().collect();
    let mut pending: Vec<RNode> = nodes.to_vec();
    while let Some(node) = pending.pop() {
        match node {
            RNode::S(s) => {
                if let Some(op) = ir.stmt_src_op(s) {
                    if positioned_op(positions, op as usize, file, first, last) {
                        return true;
                    }
                }
                for c in ir.child_stmts(s) {
                    pending.push(RNode::S(c));
                }
                for e in ir.child_exprs(s) {
                    pending.push(RNode::E(e));
                }
            }
            RNode::E(e) => {
                if arguments.contains(&e) {
                    continue;
                }
                if let Some(op) = ir.expr_src_op(e) {
                    if positioned_op(positions, op as usize, file, first, last) {
                        return true;
                    }
                }
                for c in ir.child_expr_exprs(e) {
                    pending.push(RNode::E(c));
                }
            }
        }
    }
    false
}

fn positioned_op(
    positions: &[(usize, usize)],
    op: usize,
    file: usize,
    first: i64,
    last: i64,
) -> bool {
    positions
        .get(op)
        .is_some_and(|&(f, l)| f == file && first <= l as i64 && (l as i64) <= last)
}

/// `_rewrite_children` for a statement: rewrite every expression operand, but
/// for an `IRAssign` whose target is a place (IRField/IRArrayAccess) only
/// rewrite what the place is read from.
fn rewrite_stmt_children(
    ir: &mut Ir,
    code: &Bytecode,
    index: &InlineIndex,
    tt: TypeTable,
    own: usize,
    s: StmtId,
    positions: Option<&[(usize, usize)]>,
) {
    if let Stmt::Assign { target, value } = &ir.stmts[s.0 as usize] {
        if matches!(ir[*target], Expr::Field { .. } | Expr::ArrayAccess { .. }) {
            // A store's destination stays a place; only what it is read from
            // can become a call. The assigned value rewrites as usual.
            let t = *target;
            let v = *value;
            rewrite_expr_children(ir, code, index, tt, own, t, positions);
            let nv = rewrite_expr(ir, code, index, tt, own, v, positions);
            if let Stmt::Assign { value, .. } = &mut ir.stmts[s.0 as usize] {
                *value = nv;
            }
            return;
        }
    }
    // All statements: rewrite every direct expression child.
    let mut i = 0;
    loop {
        let Some(e) = stmt_expr(&ir[s], i) else { break };
        let ne = rewrite_expr(ir, code, index, tt, own, e, positions);
        if ne != e {
            if let Some(slot) = stmt_expr_mut(&mut ir.stmts[s.0 as usize], i) {
                *slot = ne;
            }
        }
        i += 1;
    }
}

/// `_rewrite`: try expression templates at `e`, else rewrite children.
fn rewrite_expr(
    ir: &mut Ir,
    code: &Bytecode,
    index: &InlineIndex,
    tt: TypeTable,
    own: usize,
    e: ExprId,
    positions: Option<&[(usize, usize)]>,
) -> ExprId {
    if matches!(ir[e], Expr::Local { .. } | Expr::Const { .. }) {
        return e;
    }
    let key = expr_node_key(ir, e);
    if let Some(cands) = index.expressions.get(&key) {
        for &ti in cands {
            let template = index.template(ti);
            if template.findex() == Some(own) {
                continue;
            }
            let Some(pe) = template.expression else { continue };
            let mut m = Matcher::new(code, tt, template);
            if !m.node(ir, RNode::E(pe), RNode::E(e)) {
                continue;
            }
            if !m.valid() {
                continue;
            }
            let accept = if template.function.is_some() && template.weight >= MIN_UNCONFIRMED_WEIGHT {
                true
            } else {
                positioned(ir, &m, template, &[RNode::E(e)], positions)
            };
            if !accept {
                continue;
            }
            if let Some(call) = build_call(ir, code, tt, template, &m) {
                // adopt(expr): the call carries the matched expression's op.
                if let Some(op) = ir.expr_src_op(e) {
                    ir.set_expr_src_op(call, op);
                }
                // Arguments can hold further copies.
                rewrite_expr_children(ir, code, index, tt, own, call, positions);
                // Method calls: rewrite the receiver inside the field target.
                if let Expr::Call {
                    kind: CallKind::Method,
                    target: Some(t),
                    ..
                } = ir[call]
                {
                    if let Expr::Field { target: inner, .. } = ir[t] {
                        let ni = rewrite_expr(ir, code, index, tt, own, inner, positions);
                        if let Expr::Field { target, .. } = &mut ir.exprs[t.0 as usize] {
                            *target = ni;
                        }
                    }
                }
                return call;
            }
        }
    }
    rewrite_expr_children(ir, code, index, tt, own, e, positions);
    e
}

/// `_rewrite_children` for an expression node.
fn rewrite_expr_children(
    ir: &mut Ir,
    code: &Bytecode,
    index: &InlineIndex,
    tt: TypeTable,
    own: usize,
    e: ExprId,
    positions: Option<&[(usize, usize)]>,
) {
    let mut i = 0;
    loop {
        let Some(c) = expr_child(&ir[e], i) else { break };
        let nc = rewrite_expr(ir, code, index, tt, own, c, positions);
        if nc != c {
            if let Some(slot) = expr_child_mut(&mut ir.exprs[e.0 as usize], i) {
                *slot = nc;
            }
        }
        i += 1;
    }
}

/// `_call`: build the call expression for a match.
fn build_call(
    ir: &mut Ir,
    code: &Bytecode,
    tt: TypeTable,
    template: &InlineTemplate,
    m: &Matcher,
) -> Option<ExprId> {
    let n = template.param_types.len();
    let mut args = Vec::with_capacity(n);
    for i in 0..n {
        args.push(*m.env.get(&i)?);
    }
    if let Some(fun) = template.function {
        let f = code.get(fun).as_fn()?;
        if template.instance {
            // Method call: target is `args[0].name` field.
            let target = ir.push_expr(Expr::Field {
                target: args[0],
                field: NO_FIELD,
                name: template.name.clone().into(),
                ty: f.t,
                dynamic: false,
            });
            return Some(ir.push_expr(Expr::Call {
                kind: CallKind::Method,
                target: Some(target),
                args: args[1..].to_vec(),
                dynamic_callee: false,
                receiver_checked: None,
                omitted_trailing: 0,
            }));
        }
        let callee = ir.push_expr(Expr::Const {
            value: Const::Fun(fun),
        });
        return Some(ir.push_expr(Expr::Call {
            kind: CallKind::Func,
            target: Some(callee),
            args,
            dynamic_callee: false,
            receiver_checked: None,
            omitted_trailing: 0,
        }));
    }
    // Rebuilt template: IRInlineCall.
    let owner_name = destaticify(&obj_name(code, RefType(template.owner)));
    let ret = template
        .expression
        .map(|e| expr_type(code, &tt, &template.ir, e))
        .unwrap_or(tt.dyn_);
    Some(ir.push_expr(Expr::InlineCall {
        owner: owner_name.into(),
        name: template.name.clone().into(),
        args,
        ret,
    }))
}

/// Cheap gate: run only at top level (not inside a template decompile).
pub fn inline_call_recovery_gate(ctx: &PassCtx) -> bool {
    !collapsing_disabled() && !ctx.ir.stmts.is_empty()
}
