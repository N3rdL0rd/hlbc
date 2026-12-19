//! Lift a function's opcodes into a canonical control-flow graph.
//!
//! Port of `crashlink.equivalence.lift`. Everything that does not change what
//! the function does is removed here, so that two functions that differ only
//! in layout get the same graph:
//!
//! - blocks that only jump are threaded away and straight-line blocks are
//!   merged;
//! - a conditional jump is rewritten onto one of a pair of complementary
//!   predicates, and its two successors are ordered by that predicate (true
//!   edge first), so `if (a < b)` laid out as a jump-if-not-less looks the
//!   same as the jump-if-less form;
//! - blocks are numbered by a depth-first walk that follows successors in
//!   that order.
//!
//! # `Block::ops` representation
//!
//! `ops` stores **cloned [`Opcode`]s** (the typed `hlbc::Opcode` enum), not
//! op indices into `func.ops`. Rationale: `build.rs` runs a per-variant
//! `match` over every opcode (crashlink `Builder.run_op`), so keeping the
//! typed enum avoids a second decode pass and keeps register/constant fields
//! directly accessible. The cost is one clone per retained op; ops are small
//! (a few words plus `Vec`s only on call/enum variants) and the alternative
//! (indices + re-borrowing `func.ops`) would couple `Lifted` to the source
//! `Function` lifetime. Constant-pool references (`RefInt`, `RefString`, …)
//! stay image-relative, exactly as in crashlink where `op.df["ptr"].resolve(code)`
//! is resolved against the image at build time.

use std::collections::{HashMap, HashSet};

use hlbc::opcodes::Opcode;
use hlbc::types::RefType;
use hlbc::Bytecode;

use crate::names::{is_int_like, Namer};

/// Opcodes that end a block when seen as the last op of a raw segment.
/// crashlink `CONDITIONALS`.
const CONDITIONALS: &[&str] = &[
    "JTrue", "JFalse", "JNull", "JNotNull", "JSLt", "JSGte", "JSGt", "JSLte", "JULt", "JUGte",
    "JNotLt", "JNotGte", "JEq", "JNotEq",
];

/// crashlink `TERMINATORS` = CONDITIONALS ∪ {JAlways, Switch, Ret, Throw,
/// Rethrow, Trap, EndTrap}.
fn is_terminator(name: &str) -> bool {
    matches!(
        name,
        "JTrue" | "JFalse" | "JNull" | "JNotNull" | "JSLt" | "JSGte" | "JSGt" | "JSLte" | "JULt"
            | "JUGte" | "JNotLt" | "JNotGte" | "JEq" | "JNotEq" | "JAlways" | "Switch" | "Ret"
            | "Throw" | "Rethrow" | "Trap" | "EndTrap"
    )
}

/// Opcodes with no observable effect that are dropped from block bodies.
/// crashlink `INERT`.
fn is_inert(name: &str) -> bool {
    matches!(name, "Label" | "Nop" | "Prefetch")
}

/// Opcodes whose only effect is the register they write. crashlink `PURE_OPS`.
fn is_pure(name: &str) -> bool {
    matches!(
        name,
        "Mov" | "Int" | "Float" | "Bool" | "Bytes" | "String" | "Null" | "Neg" | "Not" | "Incr"
            | "Decr" | "Add" | "Sub" | "Mul" | "SDiv" | "UDiv" | "SMod" | "UMod" | "Shl" | "SShr"
            | "UShr" | "And" | "Or" | "Xor" | "StaticClosure" | "InstanceClosure" | "GetGlobal"
            | "Type" | "GetType" | "GetTID" | "ToDyn" | "ToSFloat" | "ToUFloat" | "ToInt"
            | "ToVirtual" | "UnsafeCast"
    )
}

/// The function uses something the canonicaliser cannot model soundly.
/// Port of crashlink's `Unsupported` exception.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unsupported(pub String);

impl std::fmt::Display for Unsupported {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for Unsupported {}

/// How a block ends. `succs` are block ids, ordered canonically.
/// Port of crashlink `Term`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Term {
    /// One of "ret", "throw", "rethrow", "jump", "cond", "switch", "trap".
    /// Kept as `&'static str` (not an enum) so `build.rs`/`digest.rs` can
    /// compare against crashlink's literal kind strings directly.
    pub kind: &'static str,
    /// Registers the terminator reads (return value, thrown exception,
    /// condition operands, switch selector).
    pub regs: Vec<u32>,
    /// Condition predicate for `kind == "cond"`: one of "true", "null", "eq",
    /// "slt", "ult", "lt", "lte", "ugte" (crashlink `_normalise_cond` output).
    pub pred: &'static str,
    /// The jump is taken when the predicate is *false* (only meaningful before
    /// canonical ordering; `lift` always emits `negated = false` on `cond`
    /// terms, like crashlink).
    pub negated: bool,
    /// Successor block ids, canonically ordered (cond: predicate-true edge
    /// first unless decided otherwise by layout).
    pub succs: Vec<u32>,
}

impl Term {
    fn new(kind: &'static str) -> Self {
        Term {
            kind,
            regs: Vec::new(),
            pred: "",
            negated: false,
            succs: Vec::new(),
        }
    }
}

/// A basic block of the lifted CFG.
/// Port of crashlink `Block`.
#[derive(Debug, Clone)]
pub struct Block {
    /// Opcode index (into the original `func_ops`) where this block starts.
    /// Retained for debugging/diagnostics; canonical identity is the block's
    /// position in `Lifted::blocks`.
    pub start: u32,
    /// Non-terminator, non-inert opcodes of the block (cloned `Opcode`s).
    pub ops: Vec<Opcode>,
    pub term: Term,
    /// The block ends in an `EndTrap` (closes a trap region).
    pub ends_trap: bool,
}

impl Block {
    fn new(start: u32) -> Self {
        Block {
            start,
            ops: Vec::new(),
            term: Term::new("ret"),
            ends_trap: false,
        }
    }
}

/// The protected region of one `Trap`. Port of crashlink `TrapInfo`.
#[derive(Debug, Clone, Default)]
pub struct TrapInfo {
    /// Blocks that run while the handler is installed.
    pub region: HashSet<u32>,
    /// Registers the handler reads that the region writes: which value it sees
    /// depends on where the exception was raised.
    pub needed: HashSet<u32>,
}

/// The lifted, canonical CFG of one function.
/// Port of crashlink `Lifted`.
#[derive(Debug)]
pub struct Lifted {
    /// In canonical order; block 0 is the entry.
    pub blocks: Vec<Block>,
    /// Canonical ids of each block's distinct predecessors, ascending.
    pub preds: Vec<Vec<u32>>,
    /// By the id of the block that ends in the `Trap`.
    pub traps: HashMap<u32, TrapInfo>,
}

// ---------------------------------------------------------------------------
// uses_defs
// ---------------------------------------------------------------------------

/// Registers an opcode reads and writes, as `(uses, defs)` of register indices.
///
/// Port of crashlink `uses_defs`. `Reg` fields are uses except `dst`, which is
/// a def — except `Incr`/`Decr` (read+write) and `Setref` (dst is the
/// reference written through, i.e. a use). `Regs` fields (call/enum arg
/// lists) are all uses.
pub fn uses_defs(op: &Opcode) -> (Vec<u32>, Vec<u32>) {
    let mut uses = Vec::new();
    let mut defs = Vec::new();
    match op {
        Opcode::Mov { dst, src }
        | Opcode::ToDyn { dst, src }
        | Opcode::ToSFloat { dst, src }
        | Opcode::ToUFloat { dst, src }
        | Opcode::ToInt { dst, src }
        | Opcode::SafeCast { dst, src }
        | Opcode::UnsafeCast { dst, src }
        | Opcode::ToVirtual { dst, src }
        | Opcode::GetType { dst, src }
        | Opcode::GetTID { dst, src }
        | Opcode::Ref { dst, src }
        | Opcode::Unref { dst, src }
        | Opcode::Neg { dst, src }
        | Opcode::Not { dst, src } => {
            uses.push(src.0);
            defs.push(dst.0);
        }
        Opcode::Int { dst, .. }
        | Opcode::Float { dst, .. }
        | Opcode::Bool { dst, .. }
        | Opcode::Bytes { dst, .. }
        | Opcode::String { dst, .. }
        | Opcode::Null { dst }
        | Opcode::New { dst }
        | Opcode::EnumAlloc { dst, .. } => {
            defs.push(dst.0);
        }
        Opcode::Incr { dst } | Opcode::Decr { dst } => {
            uses.push(dst.0);
            defs.push(dst.0);
        }
        Opcode::Setref { dst, value } => {
            // `dst` is the reference written through (a use); `value` is read.
            uses.push(dst.0);
            uses.push(value.0);
        }
        Opcode::Add { dst, a, b }
        | Opcode::Sub { dst, a, b }
        | Opcode::Mul { dst, a, b }
        | Opcode::SDiv { dst, a, b }
        | Opcode::UDiv { dst, a, b }
        | Opcode::SMod { dst, a, b }
        | Opcode::UMod { dst, a, b }
        | Opcode::Shl { dst, a, b }
        | Opcode::SShr { dst, a, b }
        | Opcode::UShr { dst, a, b }
        | Opcode::And { dst, a, b }
        | Opcode::Or { dst, a, b }
        | Opcode::Xor { dst, a, b } => {
            uses.push(a.0);
            uses.push(b.0);
            defs.push(dst.0);
        }
        Opcode::Call0 { dst, .. } => {
            defs.push(dst.0);
        }
        Opcode::Call1 { dst, arg0, .. } => {
            uses.push(arg0.0);
            defs.push(dst.0);
        }
        Opcode::Call2 { dst, arg0, arg1, .. } => {
            uses.push(arg0.0);
            uses.push(arg1.0);
            defs.push(dst.0);
        }
        Opcode::Call3 { dst, arg0, arg1, arg2, .. } => {
            uses.push(arg0.0);
            uses.push(arg1.0);
            uses.push(arg2.0);
            defs.push(dst.0);
        }
        Opcode::Call4 { dst, arg0, arg1, arg2, arg3, .. } => {
            uses.push(arg0.0);
            uses.push(arg1.0);
            uses.push(arg2.0);
            uses.push(arg3.0);
            defs.push(dst.0);
        }
        Opcode::CallN { dst, args, .. }
        | Opcode::MakeEnum { dst, args, .. } => {
            uses.extend(args.iter().map(|r| r.0));
            defs.push(dst.0);
        }
        Opcode::CallMethod { dst, args, .. } | Opcode::CallThis { dst, args, .. } => {
            uses.extend(args.iter().map(|r| r.0));
            defs.push(dst.0);
        }
        Opcode::CallClosure { dst, fun, args } => {
            uses.push(fun.0);
            uses.extend(args.iter().map(|r| r.0));
            defs.push(dst.0);
        }
        Opcode::StaticClosure { dst, .. } => {
            defs.push(dst.0);
        }
        Opcode::InstanceClosure { dst, obj, .. } => {
            uses.push(obj.0);
            defs.push(dst.0);
        }
        Opcode::VirtualClosure { dst, obj, field } => {
            uses.push(obj.0);
            uses.push(field.0);
            defs.push(dst.0);
        }
        Opcode::GetGlobal { dst, .. } => {
            defs.push(dst.0);
        }
        Opcode::SetGlobal { src, .. } => {
            uses.push(src.0);
        }
        Opcode::Field { dst, obj, .. } | Opcode::EnumField { dst, value: obj, .. } => {
            // `EnumField`'s object register is named `value` in hlbc.
            uses.push(obj.0);
            defs.push(dst.0);
        }
        Opcode::SetField { obj, src, .. }
        | Opcode::SetEnumField { value: obj, src, .. }
        | Opcode::DynSet { obj, src, .. } => {
            uses.push(obj.0);
            uses.push(src.0);
        }
        Opcode::SetThis { src, .. } => {
            uses.push(src.0);
        }
        Opcode::GetThis { dst, .. } => {
            defs.push(dst.0);
        }
        Opcode::DynGet { dst, obj, .. } => {
            uses.push(obj.0);
            defs.push(dst.0);
        }
        Opcode::JTrue { cond, .. } | Opcode::JFalse { cond, .. } => {
            uses.push(cond.0);
        }
        Opcode::JNull { reg, .. }
        | Opcode::JNotNull { reg, .. }
        | Opcode::JSLt { a: reg, .. }
        | Opcode::JSGte { a: reg, .. }
        | Opcode::JSGt { a: reg, .. }
        | Opcode::JSLte { a: reg, .. }
        | Opcode::JULt { a: reg, .. }
        | Opcode::JUGte { a: reg, .. }
        | Opcode::JNotLt { a: reg, .. }
        | Opcode::JNotGte { a: reg, .. }
        | Opcode::JEq { a: reg, .. }
        | Opcode::JNotEq { a: reg, .. } => {
            // Only the first operand here; the second `b` is handled below —
            // this arm can't bind both, so do it explicitly.
            uses.push(reg.0);
            if let Some(b) = op_second_reg(op) {
                uses.push(b);
            }
        }
        Opcode::JAlways { .. } | Opcode::Label | Opcode::Nop | Opcode::Assert => {}
        Opcode::Ret { ret } => {
            uses.push(ret.0);
        }
        Opcode::Throw { exc } | Opcode::Rethrow { exc } => {
            uses.push(exc.0);
        }
        Opcode::Switch { reg, .. } => {
            uses.push(reg.0);
        }
        Opcode::NullCheck { reg } => {
            uses.push(reg.0);
        }
        Opcode::Trap { exc, .. } | Opcode::EndTrap { exc } => {
            uses.push(exc.0);
        }
        Opcode::GetI8 { dst, bytes, index }
        | Opcode::GetI16 { dst, bytes, index }
        | Opcode::GetMem { dst, bytes, index }
        | Opcode::GetArray { dst, array: bytes, index } => {
            uses.push(bytes.0);
            uses.push(index.0);
            defs.push(dst.0);
        }
        Opcode::SetI8 { bytes, index, src }
        | Opcode::SetI16 { bytes, index, src }
        | Opcode::SetMem { bytes, index, src }
        | Opcode::SetArray { array: bytes, index, src } => {
            uses.push(bytes.0);
            uses.push(index.0);
            uses.push(src.0);
        }
        Opcode::ArraySize { dst, array } => {
            uses.push(array.0);
            defs.push(dst.0);
        }
        Opcode::Type { dst, .. } => {
            defs.push(dst.0);
        }
        Opcode::EnumIndex { dst, value } => {
            uses.push(value.0);
            defs.push(dst.0);
        }
        Opcode::RefData { dst, src } => {
            uses.push(src.0);
            defs.push(dst.0);
        }
        Opcode::RefOffset { dst, reg, offset } => {
            uses.push(reg.0);
            uses.push(offset.0);
            defs.push(dst.0);
        }
        Opcode::Prefetch { value, .. } => {
            uses.push(value.0);
        }
        Opcode::Asm { reg, .. } => {
            uses.push(reg.0);
        }
    }
    (uses, defs)
}

/// Second register operand of a two-register conditional jump (`b`).
fn op_second_reg(op: &Opcode) -> Option<u32> {
    match op {
        Opcode::JSLt { b, .. }
        | Opcode::JSGte { b, .. }
        | Opcode::JSGt { b, .. }
        | Opcode::JSLte { b, .. }
        | Opcode::JULt { b, .. }
        | Opcode::JUGte { b, .. }
        | Opcode::JNotLt { b, .. }
        | Opcode::JNotGte { b, .. }
        | Opcode::JEq { b, .. }
        | Opcode::JNotEq { b, .. } => Some(b.0),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// condition normalisation
// ---------------------------------------------------------------------------

/// `(predicate, operands, negated)` with `negated` meaning the jump is taken
/// when it is false. Port of crashlink `_normalise_cond`.
///
/// `regs` is the function's register type table (`func.regs`); a register's
/// type index is `regs[reg].0`.
fn normalise_cond(
    op: &Opcode,
    namer: &Namer,
    code: &Bytecode,
    regs: &[RefType],
) -> (&'static str, [u32; 2], bool) {
    let kind_of = |r: u32| namer.kind_of(code, regs[r as usize].0);
    match op {
        Opcode::JTrue { cond, .. } => ("true", [cond.0, 0], false),
        Opcode::JFalse { cond, .. } => ("true", [cond.0, 0], true),
        Opcode::JNull { reg, .. } => ("null", [reg.0, 0], false),
        Opcode::JNotNull { reg, .. } => ("null", [reg.0, 0], true),
        Opcode::JEq { a, b, .. } => ("eq", [a.0, b.0], false),
        Opcode::JNotEq { a, b, .. } => ("eq", [a.0, b.0], true),
        other => {
            let (name, a, b) = match other {
                Opcode::JSLt { a, b, .. }
                | Opcode::JSGte { a, b, .. }
                | Opcode::JSGt { a, b, .. }
                | Opcode::JSLte { a, b, .. }
                | Opcode::JULt { a, b, .. }
                | Opcode::JUGte { a, b, .. }
                | Opcode::JNotLt { a, b, .. }
                | Opcode::JNotGte { a, b, .. } => (other.name(), a.0, b.0),
                _ => unreachable!("not a conditional jump"),
            };
            let ints = is_int_like(kind_of(a));
            // (predicate, operands, negated); operand order matters.
            let (pred, ops, neg): (&'static str, [u32; 2], bool) = if ints {
                match name {
                    "JSLt" => ("slt", [a, b], false),
                    "JSGte" => ("slt", [a, b], true),
                    "JSGt" => ("slt", [b, a], false),
                    "JSLte" => ("slt", [b, a], true),
                    "JULt" => ("ult", [a, b], false),
                    "JUGte" => ("ult", [a, b], true),
                    "JNotLt" => ("slt", [a, b], true),
                    "JNotGte" => ("slt", [a, b], false),
                    _ => unreachable!(),
                }
            } else {
                // Without a total order the negation of `a < b` is not `a >= b`
                // (NaN, uncomparable dynamics), so only operand swaps are
                // folded and negation stays explicit.
                match name {
                    "JSLt" => ("lt", [a, b], false),
                    "JSGt" => ("lt", [b, a], false),
                    "JSGte" => ("lte", [b, a], false),
                    "JSLte" => ("lte", [a, b], false),
                    "JNotLt" => ("lt", [a, b], true),
                    "JNotGte" => ("lte", [b, a], true),
                    "JULt" => ("ult", [a, b], false),
                    "JUGte" => ("ugte", [a, b], false),
                    _ => unreachable!(),
                }
            };
            (pred, ops, neg)
        }
    }
}

/// An int constant as its register holds it (signed for I32/I64, masked for
/// U8/U16). Port of crashlink `_int_value`.
fn int_value(value: i64, kind: u8) -> i64 {
    match kind {
        3 => {
            // I32
            let v = value as u32 as i32;
            v as i64
        }
        4 => value, // I64: already 64-bit
        1 => (value & 0xFF) as i64,   // U8
        2 => (value & 0xFFFF) as i64, // U16
        _ => value,
    }
}

/// A register fact: "null", "nonnull" or an int constant.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Fact {
    Null,
    NonNull,
    Int(i64),
}

/// What is known about registers at the end of a block.
/// Port of crashlink `_facts`: only facts that follow from the block's own
/// opcodes are kept.
fn facts(
    ops: &[Opcode],
    code: &Bytecode,
    address_taken: &HashSet<u32>,
    regs: &[RefType],
    namer: &Namer,
) -> HashMap<u32, Fact> {
    let mut facts: HashMap<u32, Fact> = HashMap::new();
    let kind_of = |r: u32| namer.kind_of(code, regs[r as usize].0);
    for op in ops {
        let name = op.name();
        let (_u, defs) = uses_defs(op);
        for d in defs {
            facts.remove(&d);
        }
        let dst = op_dst(op);
        let Some(dst) = dst else { continue };
        if address_taken.contains(&dst) {
            continue;
        }
        match name {
            "Null" => {
                facts.insert(dst, Fact::Null);
            }
            "String" | "Bytes" | "StaticClosure" | "InstanceClosure" | "VirtualClosure" | "New"
            | "EnumAlloc" | "MakeEnum" | "Type" => {
                facts.insert(dst, Fact::NonNull);
            }
            "ToDyn" => {
                if let Opcode::ToDyn { src, .. } = op {
                    // boxing a basic value makes a fresh, non-null dynamic
                    if matches!(kind_of(src.0), 1 | 2 | 3 | 4 | 5 | 6 | 7) {
                        facts.insert(dst, Fact::NonNull);
                    }
                }
            }
            "Bool" => {
                if let Opcode::Bool { value, .. } = op {
                    facts.insert(dst, Fact::Int(*value as i64));
                }
            }
            "Int" => {
                if let Opcode::Int { ptr, .. } = op {
                    let raw = code.ints[ptr.0] as i64;
                    facts.insert(dst, Fact::Int(int_value(raw, kind_of(dst))));
                }
            }
            "Mov" => {
                if let Opcode::Mov { src, .. } = op {
                    if !address_taken.contains(&src.0) {
                        if let Some(f) = facts.get(&src.0).copied() {
                            facts.insert(dst, f);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    facts
}

/// The `dst` register of an opcode, if it has one.
fn op_dst(op: &Opcode) -> Option<u32> {
    match op {
        Opcode::Mov { dst, .. }
        | Opcode::Int { dst, .. }
        | Opcode::Float { dst, .. }
        | Opcode::Bool { dst, .. }
        | Opcode::Bytes { dst, .. }
        | Opcode::String { dst, .. }
        | Opcode::Null { dst }
        | Opcode::Add { dst, .. }
        | Opcode::Sub { dst, .. }
        | Opcode::Mul { dst, .. }
        | Opcode::SDiv { dst, .. }
        | Opcode::UDiv { dst, .. }
        | Opcode::SMod { dst, .. }
        | Opcode::UMod { dst, .. }
        | Opcode::Shl { dst, .. }
        | Opcode::SShr { dst, .. }
        | Opcode::UShr { dst, .. }
        | Opcode::And { dst, .. }
        | Opcode::Or { dst, .. }
        | Opcode::Xor { dst, .. }
        | Opcode::Neg { dst, .. }
        | Opcode::Not { dst, .. }
        | Opcode::Incr { dst }
        | Opcode::Decr { dst }
        | Opcode::Call0 { dst, .. }
        | Opcode::Call1 { dst, .. }
        | Opcode::Call2 { dst, .. }
        | Opcode::Call3 { dst, .. }
        | Opcode::Call4 { dst, .. }
        | Opcode::CallN { dst, .. }
        | Opcode::CallMethod { dst, .. }
        | Opcode::CallThis { dst, .. }
        | Opcode::CallClosure { dst, .. }
        | Opcode::StaticClosure { dst, .. }
        | Opcode::InstanceClosure { dst, .. }
        | Opcode::VirtualClosure { dst, .. }
        | Opcode::GetGlobal { dst, .. }
        | Opcode::Field { dst, .. }
        | Opcode::GetThis { dst, .. }
        | Opcode::DynGet { dst, .. }
        | Opcode::ToDyn { dst, .. }
        | Opcode::ToSFloat { dst, .. }
        | Opcode::ToUFloat { dst, .. }
        | Opcode::ToInt { dst, .. }
        | Opcode::SafeCast { dst, .. }
        | Opcode::UnsafeCast { dst, .. }
        | Opcode::ToVirtual { dst, .. }
        | Opcode::GetI8 { dst, .. }
        | Opcode::GetI16 { dst, .. }
        | Opcode::GetMem { dst, .. }
        | Opcode::GetArray { dst, .. }
        | Opcode::New { dst }
        | Opcode::ArraySize { dst, .. }
        | Opcode::Type { dst, .. }
        | Opcode::GetType { dst, .. }
        | Opcode::GetTID { dst, .. }
        | Opcode::Ref { dst, .. }
        | Opcode::Unref { dst, .. }
        | Opcode::MakeEnum { dst, .. }
        | Opcode::EnumAlloc { dst, .. }
        | Opcode::EnumIndex { dst, .. }
        | Opcode::EnumField { dst, .. }
        | Opcode::RefData { dst, .. }
        | Opcode::RefOffset { dst, .. } => Some(dst.0),
        _ => None,
    }
}

/// Whether the jump is certainly taken (Some(true)) or certainly not
/// (Some(false)), if the facts settle it. Port of crashlink `_decide`.
fn decide(pred: &str, operands: &[u32], negated: bool, facts: &HashMap<u32, Fact>, bits: u32) -> Option<bool> {
    let known: Vec<Option<Fact>> = operands.iter().map(|r| facts.get(r).copied()).collect();
    let base: Option<bool> = match pred {
        "null" => match known[0] {
            Some(Fact::Null) => Some(true),
            Some(Fact::NonNull) => Some(false),
            _ => None,
        },
        "true" => match known[0] {
            Some(Fact::Int(v)) => Some(v != 0),
            _ => None,
        },
        "eq" => match (known[0], known[1]) {
            (Some(Fact::Int(x)), Some(Fact::Int(y))) => Some(x == y),
            (Some(Fact::Null), Some(Fact::NonNull)) | (Some(Fact::NonNull), Some(Fact::Null)) => {
                Some(false)
            }
            _ => None,
        },
        "slt" | "ult" => {
            if let (Some(Fact::Int(x)), Some(Fact::Int(y))) = (known[0], known[1]) {
                if bits != 0 {
                    let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
                    let xu = (x as u64) & mask;
                    let yu = (y as u64) & mask;
                    Some(if pred == "slt" { x < y } else { xu < yu })
                } else {
                    None
                }
            } else {
                None
            }
        }
        _ => None,
    };
    base.map(|b| b != negated)
}

// ---------------------------------------------------------------------------
// dead pure-value elimination
// ---------------------------------------------------------------------------

/// Remove pure opcodes whose result nothing reads, so a block that only
/// computed such values is empty and can be threaded away like any other.
/// Port of crashlink `_drop_dead_values`.
fn drop_dead_values(
    raw: &mut HashMap<u32, Block>,
    successors: &HashMap<u32, Vec<u32>>,
    address_taken: &HashSet<u32>,
    cond_regs: &HashMap<u32, Vec<u32>>,
) {
    let mut use_: HashMap<u32, HashSet<u32>> = HashMap::with_capacity(raw.len());
    let mut defs: HashMap<u32, HashSet<u32>> = HashMap::with_capacity(raw.len());
    for (start, block) in raw.iter() {
        let mut u = HashSet::new();
        let mut d = HashSet::new();
        for op in &block.ops {
            let (ou, od) = uses_defs(op);
            for r in ou {
                if !d.contains(&r) {
                    u.insert(r);
                }
            }
            d.extend(od);
        }
        for r in block.term.regs.iter().chain(cond_regs.get(start).into_iter().flatten()) {
            if !d.contains(r) {
                u.insert(*r);
            }
        }
        use_.insert(*start, u);
        defs.insert(*start, d);
    }
    // Backward liveness over `successors` (raw ids, not yet resolved).
    let mut live_in: HashMap<u32, HashSet<u32>> = raw.keys().map(|s| (*s, HashSet::new())).collect();
    loop {
        let mut changed = false;
        for start in raw.keys() {
            let mut out: HashSet<u32> = HashSet::new();
            if let Some(succs) = successors.get(start) {
                for s in succs {
                    if let Some(li) = live_in.get(s) {
                        out.extend(li.iter().copied());
                    }
                }
            }
            let d = &defs[start];
            let mut new_set = use_[start].clone();
            for r in out {
                if !d.contains(&r) {
                    new_set.insert(r);
                }
            }
            if new_set != live_in[start] {
                live_in.insert(*start, new_set);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    for (start, block) in raw.iter_mut() {
        let mut live: HashSet<u32> = HashSet::new();
        live.extend(block.term.regs.iter().copied());
        if let Some(cr) = cond_regs.get(start) {
            live.extend(cr.iter().copied());
        }
        if let Some(succs) = successors.get(start) {
            for s in succs {
                if let Some(li) = live_in.get(s) {
                    live.extend(li.iter().copied());
                }
            }
        }
        let mut kept: Vec<Opcode> = Vec::with_capacity(block.ops.len());
        for op in block.ops.iter().rev() {
            let name = op.name();
            let (ou, od) = uses_defs(op);
            if is_pure(name)
                && !od.is_empty()
                && od.iter().all(|r| !live.contains(r) && !address_taken.contains(r))
            {
                continue;
            }
            for r in od {
                live.remove(&r);
            }
            live.extend(ou);
            kept.push(op.clone());
        }
        kept.reverse();
        block.ops = kept;
    }
}

// ---------------------------------------------------------------------------
// lift
// ---------------------------------------------------------------------------

/// Lift `func_ops` into a canonical CFG.
///
/// `regs` is the function's register type table (`func.regs`); `namer` is the
/// image namer (its `kind_of` resolves register types for condition
/// normalisation and fact tracking). `code` is the image the ops belong to
/// (needed to resolve `Int` constant values and type kinds).
pub fn lift(
    code: &Bytecode,
    func_ops: &[Opcode],
    regs: &[RefType],
    namer: &Namer,
) -> Result<Lifted, Unsupported> {
    let ops = func_ops;
    let count = ops.len();
    if count == 0 {
        return Err(Unsupported("empty function".into()));
    }

    // -- split into raw blocks ------------------------------------------------
    // Leader targets are `i + 1 + offset` in opcode-index space; `i64` holds
    // the possibly-negative result before it is range-checked.
    let mut leaders: HashSet<i64> = HashSet::new();
    leaders.insert(0);
    for (i, op) in ops.iter().enumerate() {
        let name = op.name();
        match op {
            Opcode::JTrue { offset, .. }
            | Opcode::JFalse { offset, .. }
            | Opcode::JNull { offset, .. }
            | Opcode::JNotNull { offset, .. }
            | Opcode::JSLt { offset, .. }
            | Opcode::JSGte { offset, .. }
            | Opcode::JSGt { offset, .. }
            | Opcode::JSLte { offset, .. }
            | Opcode::JULt { offset, .. }
            | Opcode::JUGte { offset, .. }
            | Opcode::JNotLt { offset, .. }
            | Opcode::JNotGte { offset, .. }
            | Opcode::JEq { offset, .. }
            | Opcode::JNotEq { offset, .. }
            | Opcode::JAlways { offset }
            | Opcode::Trap { offset, .. } => {
                leaders.insert(i as i64 + *offset as i64 + 1);
            }
            Opcode::Switch { offsets, .. } => {
                for offset in offsets {
                    leaders.insert(i as i64 + *offset as i64 + 1);
                }
            }
            _ => {}
        }
        if is_terminator(name) && i + 1 < count {
            leaders.insert((i + 1) as i64);
        }
    }
    if leaders.iter().any(|&t| t < 0 || t > count as i64) {
        return Err(Unsupported("jump outside the function".into()));
    }
    leaders.remove(&(count as i64));
    let mut starts: Vec<u32> = leaders
        .into_iter()
        .map(|t| t as u32)
        .collect();
    starts.sort_unstable();
    starts.dedup();

    // `pending_cond[start]` = (pred, operands, negated, target, fall) for a
    // `cond` block; `decided[start]` = Some(taken) once facts settle it.
    struct CondInfo {
        pred: &'static str,
        /// Operand registers, trimmed to the predicate's arity: "true" and
        /// "null" take one, the comparisons take two (crashlink tuples).
        operands: Vec<u32>,
        negated: bool,
        target: u32,
        fall: u32,
    }

    let mut raw: HashMap<u32, Block> = HashMap::new();
    let mut pending_cond: HashMap<u32, CondInfo> = HashMap::new();
    let mut decided: HashMap<u32, Option<bool>> = HashMap::new();
    let address_taken: HashSet<u32> = ops
        .iter()
        .filter_map(|op| match op {
            Opcode::Ref { src, .. } => Some(src.0),
            _ => None,
        })
        .collect();

    for (n, &start) in starts.iter().enumerate() {
        let start = start as usize;
        let end = if n + 1 < starts.len() { starts[n + 1] as usize } else { count };
        let mut block = Block::new(start as u32);
        let mut last: Option<&Opcode> = None;
        let mut last_index = end - 1;
        for i in start..end {
            let op = &ops[i];
            if is_terminator(op.name()) {
                last = Some(op);
                last_index = i;
                break;
            }
            if is_inert(op.name()) {
                continue;
            }
            if matches!(op.name(), "Asm" | "Catch" | "RefData" | "RefOffset") {
                return Err(Unsupported(format!("opcode {}", op.name())));
            }
            block.ops.push(op.clone());
        }
        let nxt = end;
        if last.is_none() {
            if nxt < count {
                block.term = Term {
                    kind: "jump",
                    regs: Vec::new(),
                    pred: "",
                    negated: false,
                    succs: vec![nxt as u32],
                };
            } else {
                return Err(Unsupported("falls off the end".into()));
            }
        } else {
            let last = last.unwrap();
            let name = last.name();
            let (target, fall): (i64, usize) = match last {
                Opcode::JTrue { offset, .. }
                | Opcode::JFalse { offset, .. }
                | Opcode::JNull { offset, .. }
                | Opcode::JNotNull { offset, .. }
                | Opcode::JSLt { offset, .. }
                | Opcode::JSGte { offset, .. }
                | Opcode::JSGt { offset, .. }
                | Opcode::JSLte { offset, .. }
                | Opcode::JULt { offset, .. }
                | Opcode::JUGte { offset, .. }
                | Opcode::JNotLt { offset, .. }
                | Opcode::JNotGte { offset, .. }
                | Opcode::JEq { offset, .. }
                | Opcode::JNotEq { offset, .. }
                | Opcode::JAlways { offset }
                | Opcode::Trap { offset, .. } => {
                    (last_index as i64 + 1 + *offset as i64, last_index + 1)
                }
                _ => (-1, last_index + 1),
            };
            let fall = fall as u32;
            if CONDITIONALS.contains(&name) {
                let (pred, operands, negated) = normalise_cond(last, namer, code, regs);
                // crashlink keeps the operand tuple at the predicate's arity.
                let operands: Vec<u32> = if matches!(pred, "true" | "null") {
                    vec![operands[0]]
                } else {
                    operands.to_vec()
                };
                let f = facts(&block.ops, code, &address_taken, regs, namer);
                if pred == "eq" {
                    let f0 = f.get(&operands[0]);
                    let f1 = f.get(&operands[1]);
                    if matches!(f0, Some(Fact::Null)) || matches!(f1, Some(Fact::Null)) {
                        // `x == null` is a test for null, however it was written.
                        let other = if matches!(f0, Some(Fact::Null)) {
                            operands[1]
                        } else {
                            operands[0]
                        };
                        let bits = kind_bits(namer.kind_of(code, regs[other as usize].0));
                        decided.insert(
                            start as u32,
                            decide("null", &[other], negated, &f, bits),
                        );
                        pending_cond.insert(
                            start as u32,
                            CondInfo {
                                pred: "null",
                                operands: vec![other],
                                negated,
                                target: target as u32,
                                fall,
                            },
                        );
                        block.term = Term {
                            kind: "cond",
                            regs: Vec::new(),
                            pred: "",
                            negated: false,
                            succs: Vec::new(),
                        };
                        raw.insert(start as u32, block);
                        continue;
                    }
                }
                let bits = kind_bits(namer.kind_of(code, regs[operands[0] as usize].0));
                decided.insert(start as u32, decide(pred, &operands, negated, &f, bits));
                pending_cond.insert(
                    start as u32,
                    CondInfo {
                        pred,
                        operands,
                        negated,
                        target: target as u32,
                        fall,
                    },
                );
                block.term = Term {
                    kind: "cond",
                    regs: Vec::new(),
                    pred: "",
                    negated: false,
                    succs: Vec::new(),
                };
            } else {
                match name {
                    "JAlways" => {
                        block.term = Term {
                            kind: "jump",
                            regs: Vec::new(),
                            pred: "",
                            negated: false,
                            succs: vec![target as u32],
                        };
                    }
                    "Ret" => {
                        if let Opcode::Ret { ret } = last {
                            block.term = Term {
                                kind: "ret",
                                regs: vec![ret.0],
                                pred: "",
                                negated: false,
                                succs: Vec::new(),
                            };
                        }
                    }
                    "Throw" | "Rethrow" => {
                        let exc = match last {
                            Opcode::Throw { exc } | Opcode::Rethrow { exc } => exc.0,
                            _ => 0,
                        };
                        block.term = Term {
                            kind: if name == "Throw" { "throw" } else { "rethrow" },
                            regs: vec![exc],
                            pred: "",
                            negated: false,
                            succs: Vec::new(),
                        };
                    }
                    "EndTrap" => {
                        block.ends_trap = true;
                        block.term = Term {
                            kind: "jump",
                            regs: Vec::new(),
                            pred: "",
                            negated: false,
                            succs: vec![fall],
                        };
                    }
                    "Trap" => {
                        if let Opcode::Trap { exc, .. } = last {
                            block.term = Term {
                                kind: "trap",
                                regs: vec![exc.0],
                                pred: "",
                                negated: false,
                                succs: vec![fall, target as u32],
                            };
                        }
                    }
                    "Switch" => {
                        if let Opcode::Switch { reg, offsets, .. } = last {
                            let mut succs: Vec<u32> = offsets
                                .iter()
                                .map(|o| {
                                    if *o == 0 {
                                        last_index as u32 + 1
                                    } else {
                                        (last_index as i64 + 1 + *o as i64) as u32
                                    }
                                })
                                .collect();
                            // default: execution continues after the switch
                            succs.push(last_index as u32 + 1);
                            block.term = Term {
                                kind: "switch",
                                regs: vec![reg.0],
                                pred: "",
                                negated: false,
                                succs,
                            };
                        }
                    }
                    _ => {}
                }
            }
        }
        raw.insert(start as u32, block);
    }

    // raw successor lists keyed by raw start id (for drop_dead_values).
    let mut raw_succs: HashMap<u32, Vec<u32>> = HashMap::new();
    for (start, block) in raw.iter() {
        if block.term.kind == "cond" {
            let c = &pending_cond[start];
            raw_succs.insert(*start, vec![c.target, c.fall]);
        } else {
            raw_succs.insert(*start, block.term.succs.clone());
        }
    }
    if !ops.iter().any(|op| op.name() == "Trap") {
        // a handler reads registers the body wrote, which liveness over
        // normal edges misses
        let cond_regs: HashMap<u32, Vec<u32>> = pending_cond
            .iter()
            .map(|(s, c)| (*s, c.operands.clone()))
            .collect();
        drop_dead_values(&mut raw, &raw_succs, &address_taken, &cond_regs);
    }

    // -- thread empty jump-only blocks ----------------------------------------
    fn is_empty(b: &Block) -> bool {
        b.ops.is_empty() && b.term.kind == "jump" && !b.ends_trap
    }

    // `raw` is a local map; resolve needs it. Rust closures can't easily
    // borrow it mutably/immutably across calls, so we inline the walk.
    // resolve(target): follow jump-only empty blocks.
    // Returns the resolved raw id (may be outside `raw`, e.g. `count`).
    // We keep `raw` ids as u32; targets stored in terms are u32 raw ids at
    // this stage (leader values cast to u32). Out-of-range targets were
    // already rejected at leader collection for jump targets of leaders;
    // `resolve` may still walk to a target that was never a leader only if
    // an empty block points there — impossible, since every term succ was
    // itself a leader. But `fall`/`nxt` can equal `count` (block id space is
    // opcode indices, not block ids). We handle that by treating any id
    // not in `raw` as a terminal "outside" id.

    // NOTE: at this stage term.succs hold *raw block start ids* (leader
    // values), not opcode indices — every succ was inserted as a leader.
    // `count`-valued succs cannot appear: "jump" succs come from jump
    // targets (leaders) or fall-through `nxt` (leader only when < count;
    // `nxt == count` returns Unsupported). Switch default is
    // `last_index + 1` which is < count or the switch was last → but then
    // `last_index+1 == count`... crashlink allows it because switch's
    // default is `count` which resolves to "outside raw" and reach() only
    // follows ids in raw. We must permit succ ids not in raw.

    // Implement resolve as a small helper over `raw`.
    fn resolve_in(raw: &HashMap<u32, Block>, mut target: u32) -> u32 {
        let mut seen: HashSet<u32> = HashSet::new();
        while let Some(b) = raw.get(&target) {
            if !is_empty(b) || seen.contains(&target) {
                break;
            }
            seen.insert(target);
            target = b.term.succs[0];
        }
        target
    }

    // successors(start): resolved, canonically ordered raw ids.
    let mut succ_cache: HashMap<u32, Vec<u32>> = HashMap::new();
    for &start in raw.keys() {
        let block = &raw[&start];
        let succs: Vec<u32> = if block.term.kind == "cond" {
            let c = &pending_cond[&start];
            let t = resolve_in(&raw, c.target);
            let f = resolve_in(&raw, c.fall);
            if let Some(&d) = decided.get(&start).and_then(|o| o.as_ref()) {
                // decided: both edges collapse to the taken one.
                let pick = if d { t } else { f };
                vec![pick, pick]
            } else if c.negated {
                vec![f, t]
            } else {
                vec![t, f]
            }
        } else {
            block
                .term
                .succs
                .iter()
                .map(|&s| resolve_in(&raw, s))
                .collect()
        };
        succ_cache.insert(start, succs);
    }

    // Rebuild terms with resolved, canonically ordered successors.
    for (start, block) in raw.iter_mut() {
        let succs = succ_cache[&start].clone();
        if block.term.kind == "cond" {
            let c = &pending_cond[start];
            if succs[0] == succs[1] {
                block.term = Term {
                    kind: "jump",
                    regs: Vec::new(),
                    pred: "",
                    negated: false,
                    succs: vec![succs[0]],
                };
            } else {
                block.term = Term {
                    kind: "cond",
                    regs: c.operands.clone(),
                    pred: c.pred,
                    negated: false,
                    succs,
                };
            }
        } else {
            block.term.succs = succs;
        }
    }

    let entry = resolve_in(&raw, 0);
    if !raw.contains_key(&entry) {
        return Err(Unsupported("bad entry".into()));
    }

    // -- reachable set and predecessor counts ---------------------------------
    // Returns (order, preds) where preds counts each *distinct* successor
    // edge source once per edge into the target (dedup per source via the
    // `dict.fromkeys` in Python).
    fn reach(raw: &HashMap<u32, Block>, entry: u32) -> (Vec<u32>, HashMap<u32, u32>) {
        let mut order: Vec<u32> = Vec::new();
        let mut seen: HashSet<u32> = HashSet::new();
        let mut stack = vec![entry];
        let mut preds: HashMap<u32, u32> = HashMap::new();
        preds.insert(entry, 1); // the function entry counts as a predecessor
        while let Some(cur) = stack.pop() {
            if !seen.insert(cur) {
                continue;
            }
            order.push(cur);
            if let Some(b) = raw.get(&cur) {
                // distinct successors, in order (dict.fromkeys semantics)
                let mut distinct: Vec<u32> = Vec::new();
                for &s in &b.term.succs {
                    if !distinct.contains(&s) {
                        distinct.push(s);
                    }
                }
                for s in distinct {
                    *preds.entry(s).or_insert(0) += 1;
                    stack.push(s);
                }
            }
        }
        (order, preds)
    }

    fn merge_blocks(raw: &mut HashMap<u32, Block>, entry: u32) {
        // Merge straight-line chains.
        loop {
            let (order, preds) = reach(raw, entry);
            let mut merged = false;
            for &a in &order {
                let block = match raw.get(&a) {
                    Some(b) => b,
                    None => continue,
                };
                if block.term.kind != "jump" || block.ends_trap {
                    continue;
                }
                let b = block.term.succs[0];
                if b == a || b == entry || preds.get(&b).copied().unwrap_or(0) != 1 || !raw.contains_key(&b) {
                    continue;
                }
                // merge b into a
                let nxt = raw.remove(&b).unwrap();
                let block = raw.get_mut(&a).unwrap();
                block.ops.extend(nxt.ops);
                block.term = nxt.term;
                block.ends_trap = nxt.ends_trap;
                merged = true;
                break;
            }
            if !merged {
                break;
            }
        }
        // Merge blocks that are copies of each other (twin dedup).
        loop {
            let (order, _preds) = reach(raw, entry);
            // key -> first start seen
            let mut seen_blocks: HashMap<OpTermKey, u32> = HashMap::new();
            let mut merged = false;
            for &start in &order {
                if start == entry {
                    // entry is keyed by a unique marker; use a dedicated key.
                    seen_blocks.insert(OpTermKey::entry(), start);
                    continue;
                }
                let Some(block) = raw.get(&start) else { continue };
                let key = OpTermKey::of(block);
                if let Some(&twin) = seen_blocks.get(&key) {
                    // redirect all succs equal to `start` to `twin`
                    for other in raw.values_mut() {
                        for s in other.term.succs.iter_mut() {
                            if *s == start {
                                *s = twin;
                            }
                        }
                    }
                    raw.remove(&start);
                    merged = true;
                    break;
                }
                seen_blocks.insert(key, start);
            }
            if !merged {
                break;
            }
        }
    }

    merge_blocks(&mut raw, entry);

    // A condition on a value built in the blocks just merged in can now be
    // decided.
    loop {
        let (order, _) = reach(&raw, entry);
        let mut again = false;
        for &start in &order {
            let block = match raw.get(&start) {
                Some(b) => b,
                None => continue,
            };
            if block.term.kind != "cond" {
                continue;
            }
            let term = &block.term;
            let f = facts(&block.ops, code, &address_taken, regs, namer);
            let bits = kind_bits(namer.kind_of(code, regs[term.regs[0] as usize].0));
            if let Some(taken) = decide(term.pred, &term.regs, false, &f, bits) {
                let succ = if taken { term.succs[0] } else { term.succs[1] };
                let block = raw.get_mut(&start).unwrap();
                block.term = Term {
                    kind: "jump",
                    regs: Vec::new(),
                    pred: "",
                    negated: false,
                    succs: vec![succ],
                };
                again = true;
            }
        }
        if again {
            merge_blocks(&mut raw, entry);
        } else {
            break;
        }
    }

    // -- a materialized boolean folded back into its comparison --------------
    // (crashlink `_fold_materialized`; see lift.py for the full rationale.)
    fn fold_materialized(
        raw: &mut HashMap<u32, Block>,
        entry: u32,
        address_taken: &HashSet<u32>,
    ) -> bool {
        let (reachable, _) = reach(raw, entry);
        // preds_of: distinct predecessor sets over reachable blocks.
        let mut preds_of: HashMap<u32, HashSet<u32>> =
            reachable.iter().map(|&s| (s, HashSet::new())).collect();
        for &s in &reachable {
            let Some(sb) = raw.get(&s) else { continue };
            let succs = sb.term.succs.clone();
            let mut distinct: Vec<u32> = Vec::new();
            for t in succs {
                if !distinct.contains(&t) {
                    distinct.push(t);
                }
            }
            for t in distinct {
                if let Some(set) = preds_of.get_mut(&t) {
                    set.insert(s);
                }
            }
        }
        for &c in &reachable {
            let (cterm_kind, cterm_succs, cterm_regs, cterm_pred, c_ends_trap) = {
                let Some(cb) = raw.get(&c) else { continue };
                (
                    cb.term.kind,
                    cb.term.succs.clone(),
                    cb.term.regs.clone(),
                    cb.term.pred,
                    cb.ends_trap,
                )
            };
            if c_ends_trap
                || cterm_kind != "cond"
                || cterm_succs.len() != 2
                || cterm_succs[0] == cterm_succs[1]
            {
                continue;
            }
            // Each arm must be a single `Bool` store of the same register to
            // opposite constants, jumping to a common join.
            let mut arms: Vec<(u32, bool, u32)> = Vec::with_capacity(2);
            let mut ok = true;
            for &arm_start in &cterm_succs {
                let arm = match raw.get(&arm_start) {
                    Some(a) => a,
                    None => {
                        ok = false;
                        break;
                    }
                };
                if arm.ends_trap
                    || arm.ops.len() != 1
                    || arm.term.kind != "jump"
                    || arm.term.succs.len() != 1
                {
                    ok = false;
                    break;
                }
                match &arm.ops[0] {
                    Opcode::Bool { dst, value } => {
                        arms.push((dst.0, *value, arm.term.succs[0]));
                    }
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok
                || arms[0].0 != arms[1].0
                || arms[0].1 == arms[1].1
                || arms[0].2 != arms[1].2
            {
                continue;
            }
            let (reg, join) = (arms[0].0, arms[0].2);
            if address_taken.contains(&reg)
                || join == c
                || join == cterm_succs[0]
                || join == cterm_succs[1]
            {
                continue;
            }
            let p0 = preds_of.get(&cterm_succs[0]);
            let p1 = preds_of.get(&cterm_succs[1]);
            let only_c = |p: Option<&HashSet<u32>>| {
                matches!(p, Some(s) if s.len() == 1 && s.contains(&c))
            };
            if !only_c(p0) || !only_c(p1) {
                continue;
            }
            let pj = preds_of.get(&join);
            let join_preds_ok = matches!(pj, Some(s) if s.len() == 2
                && s.contains(&cterm_succs[0])
                && s.contains(&cterm_succs[1]));
            if !join_preds_ok {
                continue;
            }
            let jb = match raw.get(&join) {
                Some(j) => j,
                None => continue,
            };
            if jb.ends_trap
                || jb.term.kind != "cond"
                || jb.term.pred != "true"
                || jb.term.regs != [reg]
            {
                continue;
            }
            // The join may negate the materialized value once before
            // branching on it; that flips which successor each arm reaches.
            let mut negate = false;
            if !jb.ops.is_empty() {
                let single_not = jb.ops.len() == 1
                    && matches!(&jb.ops[0],
                        Opcode::Not { dst, src }
                            if dst.0 == reg && src.0 == reg);
                if !single_not {
                    continue;
                }
                negate = true;
            }
            let (s_true, s_false) = (jb.term.succs[0], jb.term.succs[1]);
            let mut via = [0u32; 2];
            for (i, &(_r, value, _j)) in arms.iter().enumerate() {
                let value = if negate { !value } else { value };
                via[i] = if value { s_true } else { s_false };
            }
            let cblock = raw.get_mut(&c).unwrap();
            if via[0] == via[1] {
                cblock.term = Term {
                    kind: "jump",
                    regs: Vec::new(),
                    pred: "",
                    negated: false,
                    succs: vec![via[0]],
                };
            } else {
                cblock.term = Term {
                    kind: "cond",
                    regs: cterm_regs,
                    pred: cterm_pred,
                    negated: false,
                    succs: vec![via[0], via[1]],
                };
            }
            raw.remove(&cterm_succs[0]);
            raw.remove(&cterm_succs[1]);
            raw.remove(&join);
            return true;
        }
        false
    }

    while fold_materialized(&mut raw, entry, &address_taken) {}

    // -- final DFS renumber + predecessor lists -------------------------------
    // Python pushes successors reversed so the first successor is visited
    // first (stack is LIFO).
    let mut order: Vec<u32> = Vec::new();
    let mut seen_ids: HashSet<u32> = HashSet::new();
    let mut stack = vec![entry];
    while let Some(cur) = stack.pop() {
        // A successor id with no block (e.g. a switch default past the last
        // opcode) is malformed input; it is rejected at remap below.
        if !raw.contains_key(&cur) {
            continue;
        }
        if !seen_ids.insert(cur) {
            continue;
        }
        order.push(cur);
        if let Some(b) = raw.get(&cur) {
            for &s in b.term.succs.iter().rev() {
                stack.push(s);
            }
        }
    }
    // `index`: raw start id -> canonical position.
    let mut index: HashMap<u32, u32> = HashMap::with_capacity(order.len());
    for (i, &start) in order.iter().enumerate() {
        index.insert(start, i as u32);
    }
    let mut blocks: Vec<Block> = Vec::with_capacity(order.len());
    for &start in &order {
        let mut b = raw.remove(&start).unwrap();
        for s in b.term.succs.iter_mut() {
            match index.get(s) {
                Some(&ni) => *s = ni,
                None => return Err(Unsupported("jump outside the function".into())),
            }
        }
        blocks.push(b);
    }
    // preds: distinct canonical predecessor ids per block, ascending.
    let mut preds_list: Vec<HashSet<u32>> = vec![HashSet::new(); blocks.len()];
    for (i, b) in blocks.iter().enumerate() {
        let mut distinct: Vec<u32> = Vec::new();
        for &s in &b.term.succs {
            if !distinct.contains(&s) {
                distinct.push(s);
            }
        }
        for s in distinct {
            preds_list[s as usize].insert(i as u32);
        }
    }
    let preds: Vec<Vec<u32>> = preds_list
        .into_iter()
        .map(|mut s| {
            let mut v: Vec<u32> = s.drain().collect();
            v.sort_unstable();
            v
        })
        .collect();
    let lifted = Lifted { blocks, preds, traps: HashMap::new() };
    let mut lifted = lifted;
    lifted.traps = trap_regions(&lifted);
    Ok(lifted)
}

// ---------------------------------------------------------------------------
// liveness / trap regions / reducibility
// ---------------------------------------------------------------------------

/// Kind tag -> operand bit width for `_decide` (`{3: 32, 4: 64}` in Python).
fn kind_bits(kind: u8) -> u32 {
    match kind {
        3 => 32, // I32
        4 => 64, // I64
        _ => 0,
    }
}

/// Key for twin-block dedup: serialised ops + term fields + ends_trap.
/// `entry` blocks get a unique marker so they never merge with anything.
#[derive(PartialEq, Eq, Hash)]
struct OpTermKey {
    ops: Vec<Vec<u8>>,
    kind: &'static str,
    regs: Vec<u32>,
    pred: &'static str,
    negated: bool,
    succs: Vec<u32>,
    ends_trap: bool,
    entry: bool,
}

impl OpTermKey {
    fn entry() -> Self {
        OpTermKey {
            ops: Vec::new(),
            kind: "",
            regs: Vec::new(),
            pred: "",
            negated: false,
            succs: Vec::new(),
            ends_trap: false,
            entry: true,
        }
    }

    fn of(block: &Block) -> Self {
        // Debug formatting covers every field (the opcode `write` encoding
        // skips `InlineBool`, which would make `Bool true`/`Bool false`
        // blocks compare equal).
        let ops: Vec<Vec<u8>> = block
            .ops
            .iter()
            .map(|op| format!("{op:?}").into_bytes())
            .collect();
        OpTermKey {
            ops,
            kind: block.term.kind,
            regs: block.term.regs.clone(),
            pred: block.term.pred,
            negated: block.term.negated,
            succs: block.term.succs.clone(),
            ends_trap: block.ends_trap,
            entry: false,
        }
    }
}

/// Registers live on entry to and on exit from each block, and those each
/// block writes. Port of crashlink `liveness`.
pub fn liveness(lifted: &Lifted) -> (Vec<HashSet<u32>>, Vec<HashSet<u32>>, Vec<HashSet<u32>>) {
    let blocks = &lifted.blocks;
    let n = blocks.len();
    let mut use_: Vec<HashSet<u32>> = vec![HashSet::new(); n];
    let mut defs: Vec<HashSet<u32>> = vec![HashSet::new(); n];
    for (i, block) in blocks.iter().enumerate() {
        for op in &block.ops {
            let (u, d) = uses_defs(op);
            for r in u {
                if !defs[i].contains(&r) {
                    use_[i].insert(r);
                }
            }
            defs[i].extend(d);
        }
        for &r in &block.term.regs {
            if !defs[i].contains(&r) {
                use_[i].insert(r);
            }
        }
    }
    let mut live_in: Vec<HashSet<u32>> = vec![HashSet::new(); n];
    let mut live_out: Vec<HashSet<u32>> = vec![HashSet::new(); n];
    loop {
        let mut changed = false;
        for i in (0..n).rev() {
            let mut out: HashSet<u32> = HashSet::new();
            for &s in &blocks[i].term.succs {
                out.extend(live_in[s as usize].iter().copied());
            }
            let mut new_set = use_[i].clone();
            for &r in &out {
                if !defs[i].contains(&r) {
                    new_set.insert(r);
                }
            }
            live_out[i] = out;
            if new_set != live_in[i] {
                live_in[i] = new_set;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    (live_in, live_out, defs)
}

/// For each `Trap`: the blocks it protects and the registers its handler
/// needs that they write. Port of crashlink `trap_regions`.
pub fn trap_regions(lifted: &Lifted) -> HashMap<u32, TrapInfo> {
    let blocks = &lifted.blocks;
    let (live_in, _live_out, defs) = liveness(lifted);
    let mut infos: HashMap<u32, TrapInfo> = HashMap::new();
    for (trap_id, block) in blocks.iter().enumerate() {
        if block.term.kind != "trap" {
            continue;
        }
        let trap_id = trap_id as u32;
        let body = block.term.succs[0];
        let handler = block.term.succs[1];
        let mut region: HashSet<u32> = HashSet::new();
        let mut written: HashSet<u32> = HashSet::new();
        let mut seen: HashSet<(u32, u32)> = HashSet::new();
        let mut stack: Vec<(u32, u32)> = vec![(body, 0)];
        while let Some((cur, mut depth)) = stack.pop() {
            if !seen.insert((cur, depth)) {
                continue;
            }
            region.insert(cur);
            written.extend(defs[cur as usize].iter().copied());
            let cb = &blocks[cur as usize];
            if cb.ends_trap {
                if depth == 0 {
                    continue;
                }
                depth -= 1;
            }
            if cb.term.kind == "trap" {
                stack.push((cb.term.succs[0], depth + 1));
                stack.push((cb.term.succs[1], depth));
            } else {
                for &s in &cb.term.succs {
                    stack.push((s, depth));
                }
            }
        }
        let mut needed: HashSet<u32> = live_in[handler as usize].clone();
        needed.remove(&block.term.regs[0]);
        needed = needed.intersection(&written).copied().collect();
        infos.insert(trap_id, TrapInfo { region, needed });
    }
    infos
}

/// Every edge that goes back in reverse post-order must lead to a block that
/// dominates its source. The facts carried into a loop header are only
/// valid then. Port of crashlink `check_reducible` (build.py).
///
/// `order` is a reverse post-order of the canonical block ids (see
/// `rpo`); `lifted.preds` supplies predecessor lists.
pub fn check_reducible(lifted: &Lifted, order: &[u32]) -> Result<(), Unsupported> {
    if order.is_empty() {
        return Ok(());
    }
    let n = lifted.blocks.len();
    // position[b] = index in `order` (usize::MAX if absent — can't happen).
    let mut position = vec![usize::MAX; n];
    for (i, &b) in order.iter().enumerate() {
        position[b as usize] = i;
    }
    let entry = order[0];
    let mut idom = vec![u32::MAX; n];
    idom[entry as usize] = entry;

    // intersect(a, b): walk idom chains by position.
    fn intersect(
        mut a: u32,
        mut b: u32,
        position: &[usize],
        idom: &[u32],
    ) -> u32 {
        while a != b {
            while position[a as usize] > position[b as usize] {
                a = idom[a as usize];
            }
            while position[b as usize] > position[a as usize] {
                b = idom[b as usize];
            }
        }
        a
    }

    let mut changed = true;
    while changed {
        changed = false;
        for &b in &order[1..] {
            let done: Vec<u32> = lifted.preds[b as usize]
                .iter()
                .copied()
                .filter(|&p| idom[p as usize] != u32::MAX)
                .collect();
            if done.is_empty() {
                continue;
            }
            let mut new = done[0];
            for &p in &done[1..] {
                new = intersect(p, new, &position, &idom);
            }
            if idom[b as usize] != new {
                idom[b as usize] = new;
                changed = true;
            }
        }
    }
    for &b in order {
        for &s in &lifted.blocks[b as usize].term.succs {
            if position[s as usize] <= position[b as usize] {
                // back edge (or self-loop): s must dominate b.
                let mut walk = b;
                while walk != s && walk != idom[walk as usize] {
                    walk = idom[walk as usize];
                }
                if walk != s {
                    return Err(Unsupported("irreducible control flow".into()));
                }
            }
        }
    }
    Ok(())
}

/// Reverse post-order of the canonical blocks, following successors in
/// order (crashlink `rpo` in build.py). Iterative; block 0 is the entry.
pub fn rpo(lifted: &Lifted) -> Vec<u32> {
    let n = lifted.blocks.len();
    let mut seen: HashSet<u32> = HashSet::new();
    let mut post: Vec<u32> = Vec::with_capacity(n);
    // (node, next successor index) stack frames.
    let mut stack: Vec<(u32, usize)> = vec![(0, 0)];
    seen.insert(0);
    while let Some((node, i)) = stack.pop() {
        let succs = &lifted.blocks[node as usize].term.succs;
        if i < succs.len() {
            stack.push((node, i + 1));
            let s = succs[i];
            if seen.insert(s) {
                stack.push((s, 0));
            }
        } else {
            post.push(node);
        }
    }
    post.reverse();
    post
}
