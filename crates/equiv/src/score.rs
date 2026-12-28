//! Opcode-line scoring and project comparison.
//!
//! Port of `tools/diff_opcodes.py`: per-function opcode similarity (via a
//! faithful `difflib.SequenceMatcher.ratio` port) plus behavioural-signature
//! classification using [`crate::signature`]. `compare_projects` is the
//! drop-in replacement for `diff_opcodes.compare_project` / the scoring core
//! of `tools/score_server.py`.
//!
//! # Operand normalization note
//!
//! `func_asm_lines` in Python renders each instruction as `"OP . operand ..."`
//! where operands are resolved through crashlink's `ResolvableVarInt` classes
//! (`strRef`, `intRef`, `floatRef`, `fIndex`, `tIndex`, `gIndex`, `bytesRef`,
//! `Reg`). hlbc's typed [`Opcode`] enum resolves the same way: `Reg`,
//! constant-pool refs, `RefFun`, `RefType`, `RefGlobal`, `RefField`,
//! `RefEnumConstruct`, jumps, and inline values. Resolution goes through
//! [`hlbc::index`] (`type_name`, `full_func_name`, `findex_fun`) instead of
//! crashlink's `disasm.type_name`/`SearchIndex` helpers.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::path::Path;

use hlbc::index::{findex_fun, full_func_name, type_name, SearchIndex};
use hlbc::opcodes::Opcode;
use hlbc::types::{FunPtr, Function, RefGlobal, Type};
use hlbc::Bytecode;
use hlbc::Resolve;
use rayon::prelude::*;
use serde::Serialize;

use crate::signature::{Signature, Signer};

/// Top-level package/class names excluded from game stats even though they
/// live under `deadcells/src/game` — generated project tooling / module glue.
pub const TOOLING_CLASSES: &[&str] = &["import"];

// ---------------------------------------------------------------------------
// Operand / opcode-line rendering
// ---------------------------------------------------------------------------

fn fmt_fun_ref(code: &Bytecode, f: &mut String, fun: hlbc::types::RefFun) {
    match findex_fun(code, fun.0) {
        Some(fp) => f.push_str(&full_func_name(code, fp)),
        None => {
            let _ = write!(f, "f{}", fun.0);
        }
    }
}

fn fmt_ty(code: &Bytecode, f: &mut String, t: hlbc::types::RefType) {
    f.push_str(&type_name(code, code.get(t)));
}

fn fmt_global(code: &Bytecode, f: &mut String, g: RefGlobal) {
    // crashlink: gIndex.resolve -> global type; type_name(code, ty)
    match code.globals.get(g.0) {
        Some(tref) => {
            f.push_str("global[");
            f.push_str(&type_name(code, code.get(*tref)));
            f.push_str("]");
        }
        None => {
            let _ = write!(f, "global[{}]", g.0);
        }
    }
}

fn fmt_field(code: &Bytecode, f: &mut String, field: hlbc::types::RefField) {
    // RefField is a flattened field index; without a receiver type we cannot
    // fully resolve, so emit the raw index (matches crashlink's fieldRef
    // which also needs `obj` context — `_fmt_operand` prints `str(val)`).
    let _ = code;
    let _ = write!(f, "field#{}", field.0);
}

fn fmt_enum_construct(code: &Bytecode, f: &mut String, ec: hlbc::types::RefEnumConstruct) {
    // Enum construct refs index into the enum's construct list; without the
    // enum type we scan the type table for a construct at this index
    // (best effort — matches crashlink only when names are unique).
    for t in &code.types {
        if let Type::Enum { constructs, .. } = t {
            if let Some(c) = constructs.get(ec.0) {
                f.push_str(&c.name(code).to_string());
                return;
            }
        }
    }
    let _ = write!(f, "construct#{}", ec.0);
}

fn fmt_bytes(code: &Bytecode, f: &mut String, b: hlbc::types::RefBytes) {
    if let Some((data, offsets)) = &code.bytes {
        if b.0 < offsets.len() {
            let start = offsets[b.0];
            let end = offsets.get(b.0 + 1).copied().unwrap_or(data.len());
            if start <= end && end <= data.len() {
                // Python repr(bytes) is `b'...'`; approximate with a stable
                // rendering — SequenceMatcher only needs cross-image equality.
                f.push_str("b'");
                for &byte in &data[start..end] {
                    let _ = write!(f, "\\x{:02x}", byte);
                }
                f.push('\'');
                return;
            }
        }
    }
    let _ = write!(f, "bytes#{}", b.0);
}

fn fmt_string(code: &Bytecode, f: &mut String, s: hlbc::types::RefString) {
    // Python repr(str) — single-quoted. We emit the raw resolved string;
    // identical strings resolve identically across images.
    let v = code.get(s);
    f.push('\'');
    f.push_str(&v);
    f.push('\'');
}

/// Append resolved operands for one opcode, matching crashlink's
/// `op.df.values()` ordering (field declaration order), separated by ". ".
fn fmt_operands(code: &Bytecode, op: &Opcode, out: &mut String) {
    let mut parts: Vec<String> = Vec::new();
    macro_rules! preg {
        ($r:expr) => {{
            let mut s = String::new();
            let _ = write!(s, "r{}", $r.0);
            parts.push(s);
        }};
    }
    macro_rules! pregs {
        ($r:expr) => {
            for reg in $r.iter() {
                preg!(*reg);
            }
        };
    }
    macro_rules! pfun {
        ($r:expr) => {{
            let mut s = String::new();
            fmt_fun_ref(code, &mut s, $r);
            parts.push(s);
        }};
    }
    macro_rules! pty {
        ($r:expr) => {{
            let mut s = String::new();
            fmt_ty(code, &mut s, $r);
            parts.push(s);
        }};
    }
    macro_rules! pglob {
        ($r:expr) => {{
            let mut s = String::new();
            fmt_global(code, &mut s, $r);
            parts.push(s);
        }};
    }
    macro_rules! pfield {
        ($r:expr) => {{
            let mut s = String::new();
            fmt_field(code, &mut s, $r);
            parts.push(s);
        }};
    }
    macro_rules! pstr {
        ($r:expr) => {{
            let mut s = String::new();
            fmt_string(code, &mut s, $r);
            parts.push(s);
        }};
    }
    macro_rules! pint {
        ($r:expr) => {
            parts.push(code.get($r).to_string())
        };
    }
    macro_rules! pfloat {
        ($r:expr) => {
            parts.push(code.get($r).to_string())
        };
    }
    macro_rules! pbytes {
        ($r:expr) => {{
            let mut s = String::new();
            fmt_bytes(code, &mut s, $r);
            parts.push(s);
        }};
    }
    macro_rules! pjump {
        ($r:expr) => {
            parts.push($r.to_string())
        };
    }
    macro_rules! pinl {
        ($r:expr) => {
            parts.push($r.to_string())
        };
    }
    macro_rules! pbool {
        ($r:expr) => {
            parts.push($r.to_string())
        };
    }
    macro_rules! pconstruct {
        ($r:expr) => {{
            let mut s = String::new();
            fmt_enum_construct(code, &mut s, $r);
            parts.push(s);
        }};
    }

    match op {
        Opcode::Mov { dst, src } => {
            preg!(*dst);
            preg!(*src);
        }
        Opcode::Int { dst, ptr } => {
            preg!(*dst);
            pint!(*ptr);
        }
        Opcode::Float { dst, ptr } => {
            preg!(*dst);
            pfloat!(*ptr);
        }
        Opcode::Bool { dst, value } => {
            preg!(*dst);
            pbool!(*value);
        }
        Opcode::Bytes { dst, ptr } => {
            preg!(*dst);
            pbytes!(*ptr);
        }
        Opcode::String { dst, ptr } => {
            preg!(*dst);
            pstr!(*ptr);
        }
        Opcode::Null { dst } => preg!(*dst),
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
            preg!(*dst);
            preg!(*a);
            preg!(*b);
        }
        Opcode::Neg { dst, src } | Opcode::Not { dst, src } => {
            preg!(*dst);
            preg!(*src);
        }
        Opcode::Incr { dst } | Opcode::Decr { dst } => preg!(*dst),
        Opcode::Call0 { dst, fun }
        | Opcode::StaticClosure { dst, fun } => {
            preg!(*dst);
            pfun!(*fun);
        }
        Opcode::Call1 { dst, fun, arg0 } => {
            preg!(*dst);
            pfun!(*fun);
            preg!(*arg0);
        }
        Opcode::Call2 {
            dst,
            fun,
            arg0,
            arg1,
        } => {
            preg!(*dst);
            pfun!(*fun);
            preg!(*arg0);
            preg!(*arg1);
        }
        Opcode::Call3 {
            dst,
            fun,
            arg0,
            arg1,
            arg2,
        } => {
            preg!(*dst);
            pfun!(*fun);
            preg!(*arg0);
            preg!(*arg1);
            preg!(*arg2);
        }
        Opcode::Call4 {
            dst,
            fun,
            arg0,
            arg1,
            arg2,
            arg3,
        } => {
            preg!(*dst);
            pfun!(*fun);
            preg!(*arg0);
            preg!(*arg1);
            preg!(*arg2);
            preg!(*arg3);
        }
        Opcode::CallN { dst, fun, args } => {
            preg!(*dst);
            pfun!(*fun);
            pregs!(args);
        }
        Opcode::CallMethod { dst, field, args } => {
            preg!(*dst);
            pfield!(*field);
            pregs!(args);
        }
        Opcode::CallThis { dst, field, args } => {
            preg!(*dst);
            pfield!(*field);
            pregs!(args);
        }
        Opcode::CallClosure { dst, fun, args } => {
            preg!(*dst);
            preg!(*fun);
            pregs!(args);
        }
        Opcode::InstanceClosure { dst, fun, obj } => {
            preg!(*dst);
            pfun!(*fun);
            preg!(*obj);
        }
        Opcode::VirtualClosure { dst, obj, field } => {
            preg!(*dst);
            preg!(*obj);
            preg!(*field);
        }
        Opcode::GetGlobal { dst, global } => {
            preg!(*dst);
            pglob!(*global);
        }
        Opcode::SetGlobal { global, src } => {
            pglob!(*global);
            preg!(*src);
        }
        Opcode::Field { dst, obj, field } => {
            preg!(*dst);
            preg!(*obj);
            pfield!(*field);
        }
        Opcode::SetField { obj, field, src } => {
            preg!(*obj);
            pfield!(*field);
            preg!(*src);
        }
        Opcode::GetThis { dst, field } => {
            preg!(*dst);
            pfield!(*field);
        }
        Opcode::SetThis { field, src } => {
            pfield!(*field);
            preg!(*src);
        }
        Opcode::DynGet { dst, obj, field } => {
            preg!(*dst);
            preg!(*obj);
            pstr!(*field);
        }
        Opcode::DynSet { obj, field, src } => {
            preg!(*obj);
            pstr!(*field);
            preg!(*src);
        }
        Opcode::JTrue { cond, offset }
        | Opcode::JFalse { cond, offset }
        | Opcode::JNull { reg: cond, offset }
        | Opcode::JNotNull { reg: cond, offset } => {
            preg!(*cond);
            pjump!(*offset);
        }
        Opcode::JSLt { a, b, offset }
        | Opcode::JSGte { a, b, offset }
        | Opcode::JSGt { a, b, offset }
        | Opcode::JSLte { a, b, offset }
        | Opcode::JULt { a, b, offset }
        | Opcode::JUGte { a, b, offset }
        | Opcode::JNotLt { a, b, offset }
        | Opcode::JNotGte { a, b, offset }
        | Opcode::JEq { a, b, offset }
        | Opcode::JNotEq { a, b, offset } => {
            preg!(*a);
            preg!(*b);
            pjump!(*offset);
        }
        Opcode::JAlways { offset } => pjump!(*offset),
        Opcode::ToDyn { dst, src }
        | Opcode::ToSFloat { dst, src }
        | Opcode::ToUFloat { dst, src }
        | Opcode::ToInt { dst, src }
        | Opcode::SafeCast { dst, src }
        | Opcode::UnsafeCast { dst, src }
        | Opcode::ToVirtual { dst, src } => {
            preg!(*dst);
            preg!(*src);
        }
        Opcode::Label | Opcode::Assert | Opcode::Nop => {}
        Opcode::Ret { ret } | Opcode::Throw { exc: ret } | Opcode::Rethrow { exc: ret } => {
            preg!(*ret)
        }
        Opcode::Switch {
            reg,
            offsets,
            end,
        } => {
            preg!(*reg);
            for o in offsets {
                pjump!(*o);
            }
            pjump!(*end);
        }
        Opcode::NullCheck { reg } => preg!(*reg),
        Opcode::Trap { exc, offset } => {
            preg!(*exc);
            pjump!(*offset);
        }
        Opcode::EndTrap { exc } => preg!(*exc),
        Opcode::GetI8 { dst, bytes, index }
        | Opcode::GetI16 { dst, bytes, index }
        | Opcode::GetMem { dst, bytes, index } => {
            preg!(*dst);
            preg!(*bytes);
            preg!(*index);
        }
        Opcode::GetArray { dst, array, index } => {
            preg!(*dst);
            preg!(*array);
            preg!(*index);
        }
        Opcode::SetI8 { bytes, index, src }
        | Opcode::SetI16 { bytes, index, src }
        | Opcode::SetMem { bytes, index, src } => {
            preg!(*bytes);
            preg!(*index);
            preg!(*src);
        }
        Opcode::SetArray { array, index, src } => {
            preg!(*array);
            preg!(*index);
            preg!(*src);
        }
        Opcode::New { dst } => preg!(*dst),
        Opcode::ArraySize { dst, array } => {
            preg!(*dst);
            preg!(*array);
        }
        Opcode::Type { dst, ty } => {
            preg!(*dst);
            pty!(*ty);
        }
        Opcode::GetType { dst, src } | Opcode::GetTID { dst, src } => {
            preg!(*dst);
            preg!(*src);
        }
        Opcode::Ref { dst, src } | Opcode::Unref { dst, src } => {
            preg!(*dst);
            preg!(*src);
        }
        Opcode::Setref { dst, value } => {
            preg!(*dst);
            preg!(*value);
        }
        Opcode::MakeEnum {
            dst,
            construct,
            args,
        } => {
            preg!(*dst);
            pconstruct!(*construct);
            pregs!(args);
        }
        Opcode::EnumAlloc { dst, construct } => {
            preg!(*dst);
            pconstruct!(*construct);
        }
        Opcode::EnumIndex { dst, value } => {
            preg!(*dst);
            preg!(*value);
        }
        Opcode::EnumField {
            dst,
            value,
            construct,
            field,
        } => {
            preg!(*dst);
            preg!(*value);
            pconstruct!(*construct);
            pfield!(*field);
        }
        Opcode::SetEnumField { value, field, src } => {
            preg!(*value);
            pfield!(*field);
            preg!(*src);
        }
        Opcode::RefData { dst, src } => {
            preg!(*dst);
            preg!(*src);
        }
        Opcode::RefOffset { dst, reg, offset } => {
            preg!(*dst);
            preg!(*reg);
            preg!(*offset);
        }
        Opcode::Prefetch {
            value,
            field,
            mode,
        } => {
            preg!(*value);
            pfield!(*field);
            pinl!(*mode);
        }
        Opcode::Asm { mode, value, reg } => {
            pinl!(*mode);
            pinl!(*value);
            // crashlink df order: mode, value, reg (reg is a Reg operand).
            preg!(*reg);
        }
    }

    for (i, part) in parts.iter().enumerate() {
        if i > 0 {
            out.push_str(". ");
        }
        out.push_str(part);
    }
}

/// Opcode text with resolved operands, one instruction per line.
///
/// Mirrors `diff_opcodes.func_asm_lines`: `"OP"` plus each `op.df.values()`
/// operand rendered by `_fmt_operand`, joined with `". "`.
pub fn func_asm_lines(code: &Bytecode, func: &Function) -> Vec<String> {
    let mut lines = Vec::with_capacity(func.ops.len());
    let mut buf = String::new();
    for op in &func.ops {
        buf.clear();
        buf.push_str(op.name());
        fmt_operands(code, op, &mut buf);
        lines.push(buf.clone());
    }
    lines
}

// ---------------------------------------------------------------------------
// difflib.SequenceMatcher.ratio port
// ---------------------------------------------------------------------------

/// Python `difflib.SequenceMatcher(None, a, b).ratio()`.
///
/// Faithful port of the CPython algorithm with `autojunk=True`, `isjunk=None`.
/// Returns `2*M / (len(a)+len(b))`; `1.0` when both are empty (handled by the
/// caller formula since total==0 -> NaN, so we special-case).
pub fn score(a_lines: &[String], b_lines: &[String]) -> f64 {
    score_blocks(a_lines, b_lines, &matching_blocks(a_lines, b_lines))
}

/// `score` given precomputed matching blocks (from [`matching_blocks`]).
pub(crate) fn score_blocks(
    a_lines: &[String],
    b_lines: &[String],
    blocks: &[(usize, usize, usize)],
) -> f64 {
    let matches: usize = blocks.iter().map(|m| m.2).sum();
    let total = a_lines.len() + b_lines.len();
    if total == 0 {
        1.0
    } else {
        2.0 * matches as f64 / total as f64
    }
}

/// `SequenceMatcher.get_matching_blocks` summed over sizes. Omits the
/// trailing `(len(a), len(b), 0)` dummy — its size is 0.
/// `pub(crate)` so `score_one` can compute the blocks once and reuse them for
/// both the score and the unified diff (avoids running SequenceMatcher twice).
pub(crate) fn matching_blocks(a: &[String], b: &[String]) -> Vec<(usize, usize, usize)> {
    // autojunk: with isjunk=None, bjunk is empty. Elements appearing > 1% of
    // b (when len(b) >= 200) are "popular": excluded from b2j (so they can't
    // seed matches) but NOT treated as junk in the extension loops
    // (find_longest_match uses bjunk only).
    let n = b.len();
    let popular_cutoff = if n >= 200 { n / 100 + 1 } else { usize::MAX };
    let mut bjunk_count: HashMap<&str, usize> = HashMap::new();
    for s in b {
        *bjunk_count.entry(s.as_str()).or_default() += 1;
    }
    let bjunk: HashSet<&str> = HashSet::new();

    // b2j: element -> sorted indices, skipping popular elements.
    let mut b2j: HashMap<&str, Vec<usize>> = HashMap::new();
    for (j, s) in b.iter().enumerate() {
        if bjunk_count.get(s.as_str()).copied().unwrap_or(0) <= popular_cutoff {
            b2j.entry(s.as_str()).or_default().push(j);
        }
    }

    let mut queue: Vec<(usize, usize, usize, usize)> = vec![(0, a.len(), 0, b.len())];
    let mut blocks: Vec<(usize, usize, usize)> = Vec::new();

    while let Some((alo, ahi, blo, bhi)) = queue.pop() {
        let (i, j, k) = find_longest_match(a, b, &b2j, &bjunk, alo, ahi, blo, bhi);
        if k > 0 {
            blocks.push((i, j, k));
            if alo < i && blo < j {
                queue.push((alo, i, blo, j));
            }
            if i + k < ahi && j + k < bhi {
                queue.push((i + k, ahi, j + k, bhi));
            }
        }
    }

    blocks.sort_unstable();
    blocks
}

/// Port of `SequenceMatcher.find_longest_match` for `isjunk=None, autojunk`.
fn find_longest_match(
    a: &[String],
    b: &[String],
    b2j: &HashMap<&str, Vec<usize>>,
    bjunk: &HashSet<&str>,
    alo: usize,
    ahi: usize,
    blo: usize,
    bhi: usize,
) -> (usize, usize, usize) {
    let (mut besti, mut bestj, mut bestsize) = (alo, blo, 0usize);
    let mut j2len: HashMap<usize, usize> = HashMap::new();

    for i in alo..ahi {
        let mut newj2len: HashMap<usize, usize> = HashMap::new();
        if let Some(js) = b2j.get(a[i].as_str()) {
            for &j in js {
                if j < blo {
                    continue;
                }
                if j >= bhi {
                    break;
                }
                // Python: j2len.get(j-1, 0). For j==0 that's j2len.get(-1)=0.
                let prev = if j == 0 { 0 } else { j2len.get(&(j - 1)).copied().unwrap_or(0) };
                let k = prev + 1;
                newj2len.insert(j, k);
                if k > bestsize {
                    besti = i + 1 - k;
                    bestj = j + 1 - k;
                    bestsize = k;
                }
            }
        }
        j2len = newj2len;
    }

    // Extend best by non-junk on each end.
    while besti > alo
        && bestj > blo
        && !bjunk.contains(b[bestj - 1].as_str())
        && a[besti - 1] == b[bestj - 1]
    {
        besti -= 1;
        bestj -= 1;
        bestsize += 1;
    }
    while besti + bestsize < ahi
        && bestj + bestsize < bhi
        && !bjunk.contains(b[bestj + bestsize].as_str())
        && a[besti + bestsize] == b[bestj + bestsize]
    {
        bestsize += 1;
    }

    // Suck up matching junk on each side.
    while besti > alo
        && bestj > blo
        && bjunk.contains(b[bestj - 1].as_str())
        && a[besti - 1] == b[bestj - 1]
    {
        besti -= 1;
        bestj -= 1;
        bestsize += 1;
    }
    while besti + bestsize < ahi
        && bestj + bestsize < bhi
        && bjunk.contains(b[bestj + bestsize].as_str())
        && a[besti + bestsize] == b[bestj + bestsize]
    {
        bestsize += 1;
    }

    (besti, bestj, bestsize)
}

// ---------------------------------------------------------------------------
// Signatures
// ---------------------------------------------------------------------------

/// `diff_opcodes.signature_of`: behavioural signature of `func`, ignoring
/// positions (source file/line) as the Python tool does.
pub fn signature_of(code: &Bytecode, func: &Function, strict: bool) -> Signature {
    Signer::new(code, strict, true).signature(func)
}

/// Signatures for many functions of one image. Reuses one [`Signer`] so
/// shared callees are memoised (crashlink caches a signer per image).
pub struct Signatures<'a> {
    signer: Signer<'a>,
}

impl<'a> Signatures<'a> {
    pub fn new(code: &'a Bytecode, strict: bool) -> Self {
        Signatures {
            signer: Signer::new(code, strict, true),
        }
    }

    pub fn signature(&self, func: &Function) -> Signature {
        self.signer.signature(func)
    }
}

/// `diff_opcodes.is_equivalent`.
pub fn is_equivalent(
    original: &Bytecode,
    orig_func: &Function,
    recompiled: &Bytecode,
    recomp_func: &Function,
    strict: bool,
) -> bool {
    signature_of(original, orig_func, strict)
        .matches(&signature_of(recompiled, recomp_func, strict))
}

// ---------------------------------------------------------------------------
// Per-function comparison
// ---------------------------------------------------------------------------

/// Result of comparing one original function against the recompiled image.
/// Field names/values mirror the dict `diff_opcodes._compare_function`
/// returns, so JSON output is compatible.
#[derive(Debug, Clone, Serialize)]
pub struct FunctionResult {
    /// "matched" | "partial" | "equivalent" | "missing"
    pub status: String,
    /// Similarity, or 1.0 if proven. The numeric score alone is not proof.
    pub score: f64,
    pub orig_ops: usize,
    pub recomp_ops: usize,
    /// "proven" | "skipped" | "unsupported" | "different" | "missing"
    #[serde(skip_serializing_if = "Option::is_none")]
    pub equivalence: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub signature_reason: Option<String>,
}

impl FunctionResult {
    fn missing(orig_ops: usize) -> Self {
        Self {
            status: "missing".into(),
            score: 0.0,
            orig_ops,
            recomp_ops: 0,
            equivalence: Some("missing".into()),
            signature_reason: None,
        }
    }
}

/// Resolve exactly one bytecode function by full name. Native-only names and
/// collisions have no usable pairing.
pub fn unique_function<'a>(
    code: &'a Bytecode,
    index: &SearchIndex,
    name: &str,
) -> Option<&'a Function> {
    index.find_unique(code, name)?.as_fn()
}

/// Compare one original function against the recompiled image.
///
/// `orig_func` is the resolved original `Function`; `recomp_func` is the
/// same-named function in the recompiled image (`None` -> "missing").
/// `orig_signer`/`recomp_signer` share signature memoisation across calls.
#[allow(clippy::too_many_arguments)]
pub fn compare_function(
    original: &Bytecode,
    orig_func: &Function,
    recompiled: &Bytecode,
    recomp_func: Option<&Function>,
    orig_signer: &Signer<'_>,
    recomp_signer: &Signer<'_>,
    use_equivalence: bool,
) -> FunctionResult {
    compare_pair(
        original,
        orig_func,
        recompiled,
        recomp_func,
        use_equivalence.then_some((orig_signer, recomp_signer)),
    )
}

fn compare_pair(
    original: &Bytecode,
    orig_func: &Function,
    recompiled: &Bytecode,
    recomp_func: Option<&Function>,
    signers: Option<(&Signer<'_>, &Signer<'_>)>,
) -> FunctionResult {
    let Some(recomp_func) = recomp_func else {
        return FunctionResult::missing(orig_func.ops.len());
    };

    let a = func_asm_lines(original, orig_func);
    let b = func_asm_lines(recompiled, recomp_func);
    let identical = a == b;
    let mut result = FunctionResult {
        status: "partial".into(),
        score: if identical { 1.0 } else { score(&a, &b) },
        orig_ops: a.len(),
        recomp_ops: b.len(),
        equivalence: None,
        signature_reason: None,
    };

    let Some((orig_signer, recomp_signer)) = signers else {
        result.equivalence = Some("skipped".into());
        return result;
    };

    let orig_sig = orig_signer.signature(orig_func);
    let recomp_sig = recomp_signer.signature(recomp_func);
    if orig_sig.matches(&recomp_sig) {
        result.status = if identical { "matched" } else { "equivalent" }.into();
        result.score = 1.0;
        result.equivalence = Some("proven".into());
    } else if orig_sig.digest.is_none() || recomp_sig.digest.is_none() {
        result.equivalence = Some("unsupported".into());
        let mut reasons = Vec::new();
        if orig_sig.digest.is_none() {
            reasons.push(format!(
                "original: {}",
                orig_sig.reason.as_deref().unwrap_or("?")
            ));
        }
        if recomp_sig.digest.is_none() {
            reasons.push(format!(
                "recompiled: {}",
                recomp_sig.reason.as_deref().unwrap_or("?")
            ));
        }
        result.signature_reason = Some(reasons.join("; "));
    } else {
        result.equivalence = Some("different".into());
    }
    result
}

// ---------------------------------------------------------------------------
// Whole-project comparison
// ---------------------------------------------------------------------------

/// Options for [`compare_projects`], mirroring `diff_opcodes.compare_project`
/// keyword arguments.
pub struct CompareOptions<'a> {
    /// `strict` signatures (ignore throwing checks when false; Python
    /// `--relaxed` maps to `strict=false`).
    pub strict: bool,
    /// Check behavioural signatures. Disabling this reports similarity only.
    pub use_equivalence: bool,
    /// Optional filter on original function names (e.g. game-only).
    pub name_filter: Option<&'a dyn Fn(&str) -> bool>,
}

impl Default for CompareOptions<'static> {
    /// Defaults matching the Python CLI: strict signatures, equivalence on.
    fn default() -> Self {
        CompareOptions {
            strict: true,
            use_equivalence: true,
            name_filter: None,
        }
    }
}

/// Aggregate counts over a [`ProjectReport`], mirroring
/// `diff_opcodes.print_summary`.
#[derive(Debug, Clone, Serialize)]
pub struct ProjectSummary {
    pub total: usize,
    pub matched: usize,
    pub exact: usize,
    pub equivalent: usize,
    pub missing: usize,
    pub partial: usize,
    pub unsupported: usize,
    pub different: usize,
    pub avg_score: f64,
}

/// Full-project comparison report.
#[derive(Debug, Clone, Serialize)]
pub struct ProjectReport {
    /// name -> per-function result (same shape as `compare_project`'s dict).
    pub results: HashMap<String, FunctionResult>,
    pub summary: ProjectSummary,
}

/// Compare every original function name against the recompiled image.
///
/// Uses rayon over functions (replaces `multiprocessing.Pool`). Both images
/// are shared by reference; per-image [`Signer`]s are cloned into workers so
/// signature memoisation is shared.
pub fn compare_projects(
    original: &Bytecode,
    recompiled: &Bytecode,
    opts: CompareOptions<'_>,
) -> ProjectReport {
    let recomp_idx = SearchIndex::build(recompiled);

    // Report each original bytecode function name once. A collision has no
    // unique original body, even if one of the names belongs to a native.
    let mut names = HashMap::new();
    for f in &original.functions {
        let name = full_func_name(original, FunPtr::Fun(f));
        if opts.name_filter.map_or(true, |filter| filter(&name)) {
            names
                .entry(name)
                .and_modify(|found| *found = None)
                .or_insert(Some(f));
        }
    }
    for n in &original.natives {
        if let Some(found) = names.get_mut(&full_func_name(original, FunPtr::Native(n))) {
            *found = None;
        }
    }

    let signers = opts.use_equivalence.then(|| {
        (
            Signer::new(original, opts.strict, true),
            Signer::new(recompiled, opts.strict, true),
        )
    });
    let signers = signers.as_ref().map(|(orig, recomp)| (orig, recomp));

    let results: HashMap<String, FunctionResult> = names
        .into_par_iter()
        .map(|(name, orig_fun)| {
            let Some(orig_fun) = orig_fun else {
                return (name, FunctionResult::missing(0));
            };
            let recomp_fun = unique_function(recompiled, &recomp_idx, &name);
            let r = compare_pair(original, orig_fun, recompiled, recomp_fun, signers);
            (name, r)
        })
        .collect();

    let total = results.len();
    let (mut exact, mut equivalent, mut missing, mut partial, mut unsupported, mut different) =
        (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    let mut score_sum = 0.0f64;
    for r in results.values() {
        score_sum += r.score;
        match r.status.as_str() {
            "matched" => exact += 1,
            "equivalent" => equivalent += 1,
            "missing" => missing += 1,
            "partial" => partial += 1,
            _ => {}
        }
        match r.equivalence.as_deref() {
            Some("unsupported") => unsupported += 1,
            Some("different") => different += 1,
            _ => {}
        }
    }
    ProjectReport {
        results,
        summary: ProjectSummary {
            total,
            matched: exact + equivalent,
            exact,
            equivalent,
            missing,
            partial,
            unsupported,
            different,
            avg_score: if total > 0 {
                score_sum / total as f64
            } else {
                0.0
            },
        },
    }
}

// ---------------------------------------------------------------------------
// score_server.py single-function protocol (score_one / variant_pairs)
// ---------------------------------------------------------------------------

/// Verdict strings used by `score_server.py` / `score_fast.py` output.
pub mod verdict {
    pub const EQUIVALENT: &str = "EQUIVALENT";
    pub const DIFFERENT: &str = "DIFFERENT";
    pub const MISSING: &str = "MISSING";
    pub const ERROR: &str = "ERROR";
}

/// Result of `score_server.py`'s `score_one`: one name scored against a
/// (possibly differently-named) function in the recompiled image.
#[derive(Debug, Clone, Serialize)]
pub struct ScoreOneResult {
    pub name: String,
    /// Raw opcode similarity, independent of the verdict.
    pub score: f64,
    pub verdict: String,
    pub orig_ops: usize,
    pub recomp_ops: usize,
    /// "original" | "recompiled" | "variants" when verdict is MISSING.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub missing_in: Option<String>,
    /// Present when the caller requested a unified diff (`want_diff`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub diff: Option<String>,
    /// Recompiled-side name when it differs from `name` (variant scoring).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recomp_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// `score_server.py`'s `Scorer.score_one`, minus transport.
///
/// `name` is the original-image function name; `recomp_name` optionally maps
/// it to a different recompiled-image name (variant scoring). `want_diff`
/// fills `diff` with a unified diff of the opcode lines (n=2 context, same
/// as Python's `difflib.unified_diff(..., n=2)`).
///
/// Verdict logic (Python):
///   - no unique bytecode function in either image -> MISSING
///   - signature proves equivalence -> EQUIVALENT
///   - otherwise -> DIFFERENT, even when the raw opcode score is 1.0
pub fn score_one(
    original: &Bytecode,
    orig_idx: &SearchIndex,
    code: &Bytecode,
    idx: &SearchIndex,
    name: &str,
    recomp_name: Option<&str>,
    want_diff: bool,
    orig_signer: &Signer<'_>,
    recomp_signer: &Signer<'_>,
) -> ScoreOneResult {
    score_pair(
        original,
        orig_idx,
        code,
        idx,
        name,
        recomp_name,
        want_diff,
        Some((orig_signer, recomp_signer)),
    )
}

/// Score opcode similarity without making an equivalence claim.
pub fn score_one_opcodes(
    original: &Bytecode,
    orig_idx: &SearchIndex,
    code: &Bytecode,
    idx: &SearchIndex,
    name: &str,
    recomp_name: Option<&str>,
    want_diff: bool,
) -> ScoreOneResult {
    score_pair(
        original, orig_idx, code, idx, name, recomp_name, want_diff, None,
    )
}

#[allow(clippy::too_many_arguments)]
fn score_pair(
    original: &Bytecode,
    orig_idx: &SearchIndex,
    code: &Bytecode,
    idx: &SearchIndex,
    name: &str,
    recomp_name: Option<&str>,
    want_diff: bool,
    signers: Option<(&Signer<'_>, &Signer<'_>)>,
) -> ScoreOneResult {
    let Some(orig_fun) = unique_function(original, orig_idx, name) else {
        return ScoreOneResult {
            name: name.to_string(),
            score: 0.0,
            verdict: verdict::MISSING.into(),
            orig_ops: 0,
            recomp_ops: 0,
            missing_in: Some("original".into()),
            diff: None,
            recomp_name: None,
            error: None,
        };
    };
    let Some(recomp_fun) = unique_function(code, idx, recomp_name.unwrap_or(name)) else {
        return ScoreOneResult {
            name: name.to_string(),
            score: 0.0,
            verdict: verdict::MISSING.into(),
            orig_ops: orig_fun.ops.len(),
            recomp_ops: 0,
            missing_in: Some("recompiled".into()),
            diff: None,
            recomp_name: None,
            error: None,
        };
    };
    let oa = func_asm_lines(original, orig_fun);
    let rb = func_asm_lines(code, recomp_fun);
    // Compute SequenceMatcher blocks once and reuse for score + diff.
    let (s, diff) = if oa == rb {
        (1.0, want_diff.then(String::new))
    } else {
        let blocks = matching_blocks(&oa, &rb);
        (
            score_blocks(&oa, &rb, &blocks),
            want_diff.then(|| unified_diff_blocks(&oa, &rb, &blocks, "orig", "rec", 2)),
        )
    };
    let proven = signers.is_some_and(|(orig_signer, recomp_signer)| {
        orig_signer
            .signature(orig_fun)
            .matches(&recomp_signer.signature(recomp_fun))
    });
    let v = if proven {
        verdict::EQUIVALENT
    } else {
        verdict::DIFFERENT
    };
    ScoreOneResult {
        name: name.to_string(),
        score: s,
        verdict: v.into(),
        orig_ops: oa.len(),
        recomp_ops: rb.len(),
        missing_in: None,
        diff,
        recomp_name: recomp_name
            .filter(|&recomp_name| recomp_name != name)
            .map(String::from),
        error: None,
    }
}

/// `score_server.py`'s `variant_pairs`: for each original name, yield
/// `(name, Some(recomp_name))` for every `name__vN` sibling in the recomp
/// image, or `(name, None)` when there are no numbered variants.
///
/// `VARIANT_NAME` regex: `(.+)__v([0-9]+)` fullmatch.
pub fn variant_pairs<'a>(
    names: &[&'a str],
    recomp_idx: &SearchIndex,
    code: &Bytecode,
) -> Vec<(&'a str, Option<String>)> {
    // stem(name): strip `__vN` suffix semantics per Python:
    //   owner.method -> owner.stem? Actually Python stems the METHOD name:
    //   `name.rpartition(".")` -> (owner, ".", method); for `__constructor__`
    //   it maps to `owner.replace("$","") + ".new"`.
    fn stem(name: &str) -> String {
        let mut it = name.rsplitn(2, '.');
        let method = it.next().unwrap_or("");
        let owner = it.next().unwrap_or("");
        if method == "__constructor__" {
            format!("{}.new", owner.replace('$', ""))
        } else {
            name.to_string()
        }
    }

    // Collect variant matches: full recomp name matching `(.+)__v(\d+)`.
    let mut matches: HashMap<String, Vec<(u64, String)>> = HashMap::new();
    // SearchIndex doesn't expose all names; iterate functions ourselves.
    for fun in code.functions() {
        let full = full_func_name(code, fun);
        if let Some((base, num)) = parse_variant_name(&full) {
            matches.entry(base).or_default().push((num, full));
        }
    }
    let _ = recomp_idx;

    let mut stems: HashSet<String> = HashSet::new();
    for name in names {
        stems.insert(stem(name));
    }

    let mut out = Vec::new();
    for name in names {
        let key = stem(name);
        if let Some(siblings) = matches.get(&key) {
            let mut sibs = siblings.clone();
            sibs.sort_unstable();
            sibs.dedup();
            for (_, full) in sibs {
                out.push((*name, Some(full)));
            }
        } else {
            out.push((*name, None));
        }
    }
    out
}

/// `(.+)__v([0-9]+)` fullmatch -> (base, number).
fn parse_variant_name(full: &str) -> Option<(String, u64)> {
    let idx = full.rfind("__v")?;
    let (base, numstr) = full.split_at(idx);
    let numstr = &numstr[3..]; // skip "__v"
    if base.is_empty() || numstr.is_empty() || !numstr.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    // `__v` must be at a "word" boundary per regex `.+` (any chars) — fine.
    numstr.parse::<u64>().ok().map(|n| (base.to_string(), n))
}

/// Minimal unified diff (Python `difflib.unified_diff(a, b, lineterm="",
/// n=context)`), sufficient for the `diff` field of score responses.
///
/// Renders `--- fromfile` / `+++ tofile` headers and `@@` hunks over the
/// opcode lines using our SequenceMatcher port for matching blocks.
pub fn unified_diff(
    a: &[String],
    b: &[String],
    fromfile: &str,
    tofile: &str,
    context: usize,
) -> String {
    unified_diff_blocks(a, b, &matching_blocks(a, b), fromfile, tofile, context)
}

/// [`unified_diff`] given precomputed matching blocks (from
/// [`matching_blocks`]) — avoids re-running SequenceMatcher when the caller
/// already computed them for scoring.
pub(crate) fn unified_diff_blocks(
    a: &[String],
    b: &[String],
    blocks: &[(usize, usize, usize)],
    fromfile: &str,
    tofile: &str,
    context: usize,
) -> String {
    enum Op {
        Equal(usize, usize, usize),          // a_start, len (b derived)
        Change(usize, usize, usize, usize),  // a_start,a_end,b_start,b_end
    }

    // Matching blocks -> ops, tracking a/b positions.
    let mut ops: Vec<Op> = Vec::new();
    let (mut ai, mut bi) = (0usize, 0usize);
    for &(i, j, k) in blocks {
        if i > ai || j > bi {
            ops.push(Op::Change(ai, i, bi, j));
        }
        if k > 0 {
            ops.push(Op::Equal(i, j, k));
        }
        ai = i + k;
        bi = j + k;
    }
    if ai < a.len() || bi < b.len() {
        ops.push(Op::Change(ai, a.len(), bi, b.len()));
    }

    // Annotate each op with its a/b start positions.
    // Equal(apos, alen, bpos); Change already carries positions.
    // We rebuild with positions.
    let mut positioned: Vec<(char, usize, usize, usize, usize)> = Vec::new();
    // (tag, a_start, a_end, b_start, b_end)
    let (mut apos, mut bpos) = (0usize, 0usize);
    for op in &ops {
        match *op {
            Op::Equal(ai_, _, len) => {
                positioned.push((' ', ai_, ai_ + len, bpos, bpos + len));
                apos = ai_ + len;
                bpos += len;
            }
            Op::Change(as_, ae, bs_, be) => {
                positioned.push(('-', as_, ae, bs_, be));
                apos = ae;
                bpos = be;
            }
        }
    }
    let _ = apos;

    // Group changes into hunks: a hunk spans from `context` lines before the
    // first change to `context` lines after the last, merging changes whose
    // equal gap is <= 2*context.
    // Expand each Change into - and + lines; Equal into context lines.
    // Simpler: build a flat list of output lines with positions, then find
    // change positions and window them.
    struct L {
        tag: char,
        a: usize, // 1-based line no in a (0 if none)
        b: usize,
        text: String,
    }
    let mut lines: Vec<L> = Vec::new();
    for &(tag, as_, ae, bs, be) in &positioned {
        if tag == ' ' {
            for t in 0..(ae - as_) {
                lines.push(L {
                    tag: ' ',
                    a: as_ + t + 1,
                    b: bs + t + 1,
                    text: a[as_ + t].clone(),
                });
            }
        } else {
            for t in as_..ae {
                lines.push(L {
                    tag: '-',
                    a: t + 1,
                    b: 0,
                    text: a[t].clone(),
                });
            }
            for t in bs..be {
                lines.push(L {
                    tag: '+',
                    a: 0,
                    b: t + 1,
                    text: b[t].clone(),
                });
            }
        }
    }

    // Find indices of change lines.
    let change_idx: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter(|(_, l)| l.tag != ' ')
        .map(|(i, _)| i)
        .collect();
    if change_idx.is_empty() {
        return String::new();
    }

    // Group change indices into hunks where gaps (in line space) allow
    // context overlap: merge when next_change - prev_change <= 2*context + 1.
    let mut hunks: Vec<(usize, usize)> = Vec::new(); // line-index ranges [lo,hi)
    let mut cur_lo = change_idx[0].saturating_sub(context);
    let mut cur_hi = (change_idx[0] + context + 1).min(lines.len());
    for &ci in &change_idx[1..] {
        let lo = ci.saturating_sub(context);
        let hi = (ci + context + 1).min(lines.len());
        if lo <= cur_hi {
            cur_hi = cur_hi.max(hi);
        } else {
            hunks.push((cur_lo, cur_hi));
            cur_lo = lo;
            cur_hi = hi;
        }
    }
    hunks.push((cur_lo, cur_hi));

    let mut out = String::new();
    let _ = writeln!(out, "--- {}", fromfile);
    let _ = writeln!(out, "+++ {}", tofile);
    for (lo, hi) in hunks {
        let slice = &lines[lo..hi];
        let a_start = slice.iter().find(|l| l.a > 0).map(|l| l.a).unwrap_or(0);
        let a_count = slice.iter().filter(|l| l.tag != '+').count();
        let b_start = slice.iter().find(|l| l.b > 0).map(|l| l.b).unwrap_or(0);
        let b_count = slice.iter().filter(|l| l.tag != '-').count();
        let _ = writeln!(out, "@@ -{},{} +{},{} @@", a_start, a_count, b_start, b_count);
        for l in slice {
            let _ = writeln!(out, "{}{}", l.tag, l.text);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Game-function filtering helpers
// ---------------------------------------------------------------------------

/// `diff_opcodes.top_level_name`: `'$Class.method'` or `'pack.Class.method'`
/// -> `'Class'` or `'pack'`.
pub fn top_level_name(func_name: &str) -> &str {
    let name = func_name.strip_prefix('$').unwrap_or(func_name);
    name.split('.').next().unwrap_or(name)
}

/// `diff_opcodes.is_game_function`.
pub fn is_game_function(func_name: &str, game_names: &HashSet<String>) -> bool {
    game_names.contains(top_level_name(func_name))
}

/// `diff_opcodes.game_top_level_names`: derive top-level names from source
/// directory entries. `src_dirs` are the directories that correspond to
/// `deadcells/src/game` (and, when `include_windows`, `deadcells/src/windows`).
///
/// Returns the set of top-level names minus [`TOOLING_CLASSES`].
pub fn game_top_level_names(src_dirs: &[&Path], include_windows: bool) -> HashSet<String> {
    let mut names = HashSet::new();
    for root in src_dirs {
        let Ok(rd) = std::fs::read_dir(root) else { continue };
        for entry in rd.flatten() {
            let name = entry.file_name();
            let Some(name) = name.to_str() else { continue };
            if name.starts_with('.') {
                continue;
            }
            let is_dir = entry.file_type().map(|t| t.is_dir()).unwrap_or(false);
            if is_dir {
                names.insert(name.to_string());
            } else if name.ends_with(".hx") {
                names.insert(name.trim_end_matches(".hx").to_string());
            }
        }
    }
    let _ = include_windows; // caller includes the windows dir in src_dirs
    for t in TOOLING_CLASSES {
        names.remove(*t);
    }
    names
}
