//! Build the value graph a function is summarised as: its terms, and their
//! construction from lifted ops.
//!
//! Port of `crashlink.equivalence.build`. Execute a lifted function symbolically
//! into a value graph.
//!
//! Registers become SSA values (phis at joins, built on demand), memory is a
//! single chain of effects, and each opcode is classified:
//!
//! - pure values (constants, arithmetic, conversions, loads) are shared by
//!   structure, so a `Mov`, a re-materialised constant or the order of
//!   independent pure computations leaves no trace;
//! - effects (calls, stores, allocations, and the checks that may throw) are
//!   ordered along the chain;
//! - loads read the chain as it stands, so they never move across a store.
//!
//! Loads and stores dereference their object, which faults on null. That is an
//! observable effect, so it is recorded as a `nullcheck` guard unless the
//! object is already known to be non-null on every path (it was allocated, is a
//! constant, or was checked before). `strict = false` (relaxed) drops the
//! guards, asserting equivalence only for executions in which no check fails.

use std::collections::{HashMap, HashSet};

use hlbc::opcodes::Opcode;
use hlbc::types::{Function, Type};
use hlbc::{Bytecode, Resolve};

use crate::digest::{Attr, BuiltView, GraphView, TermView};
use crate::lift::{uses_defs, Block, Lifted, Unsupported};
use crate::names::{is_closure_ctx_name, FLOAT_KINDS, INT_KINDS, VOID_KIND, Namer};

// ============================================================================
// terms
//
// The value graph a function is summarised as.
//
// A node is either a pure value (equal operands give an equal node, so they are
// shared), an effect (unique: it happens once, in order, and carries the effect
// before it), or a phi (the value a variable has on entry to a join). Nothing
// here knows about opcodes.
// ============================================================================

/// A register number, or the memory chain. `MEM` is the "mem" var; registers
/// are `Var::Reg(r)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Var {
    Reg(u32),
    Mem,
}

const MEM: Var = Var::Mem;
/// The virtual block id of the entry state (crashlink `START = -1`).
const START: u32 = u32::MAX;

/// Width (in bits) of integer kinds whose arithmetic is folded, by kind tag.
fn width_of(kind: u8) -> Option<u32> {
    match kind {
        3 => Some(32), // I32
        4 => Some(64), // I64
        _ => None,
    }
}

fn is_int_kind(kind: u8) -> bool {
    INT_KINDS.contains(&kind)
}
/// Canonical string key for an attr tuple, for hash-consing (Attr isn't Hash).
fn attr_key(attrs: &[Attr]) -> String {
    let mut s = String::new();
    for a in attrs {
        match a {
            Attr::Str(v) => {
                s.push('S');
                s.push_str(&v.len().to_string());
                s.push(':');
                s.push_str(v.as_str());
            }
            Attr::Int(v) => {
                s.push('I');
                s.push_str(&v.to_string());
            }
            Attr::Bool(v) => {
                s.push('B');
                s.push_str(if *v { "1" } else { "0" });
            }
            Attr::Float(v) => {
                s.push('F');
                s.push_str(&v.to_bits().to_string());
            }
            Attr::Tuple(items) => {
                s.push('T');
                s.push_str(&attr_key(items));
            }
        }
        s.push('|');
    }
    s
}
fn is_float_kind(kind: u8) -> bool {
    FLOAT_KINDS.contains(&kind)
}

// -- optional by-ref parameters -------------------------------------------------------------
//
// A parameter declared with a default (`x:Bool = false`) is passed as a `Ref` cell: a caller
// that omits it passes `Null`, one that passes the literal default passes a fresh cell holding
// the constant. The callee's prologue is `JNotNull rP,+2; <const> rX; JAlways +1; Unref rX,rP`.
// When the incoming reference is read nowhere else, both spellings leave the same value in the
// callee's value register, so passing `Null` is equivalent to passing a reference to a cell
// holding exactly the default.
//
// Two normalisations apply that fact, both conservative:
//
// - `Builder::normalise_optional_refs` rewrites, before cells are traced, a `Ref` whose
//   destination is used only as the argument of one direct call into a `Null`, when the cell's
//   last write is the callee's default. The reference register then holds null and the source
//   register is no longer address-taken, so both spellings build the same graph.
// - `Builder::normalise_optional_args` does the same at build time for references whose cell
//   write is still pending, replacing the argument node by `null` and dropping the write when
//   nothing can observe the cell.

/// The `(kind, attrs)` a constant opcode produces in the value graph, or `None`.
fn default_value_key(
    op: &Opcode,
    code: &Bytecode,
    namer: &Namer,
    regs: &[hlbc::types::RefType],
) -> Option<(String, Vec<Attr>)> {
    let dst = match op {
        Opcode::Bool { dst, .. }
        | Opcode::Int { dst, .. }
        | Opcode::Float { dst, .. }
        | Opcode::Null { dst }
        | Opcode::String { dst, .. } => *dst,
        _ => return None,
    };
    let desc = namer.type_index(code, regs[dst.0 as usize].0);
    match op {
        Opcode::Bool { value, .. } => Some((
            "int".to_string(),
            vec![Attr::Str(desc.into()), Attr::Int(*value as i64)],
        )),
        Opcode::Int { ptr, .. } => {
            let raw = code.get(*ptr) as i64;
            let kind = namer.kind_of(code, regs[dst.0 as usize].0);
            Some((
                "int".to_string(),
                vec![Attr::Str(desc.into()), Attr::Int(normal_int(raw, kind))],
            ))
        }
        Opcode::Float { ptr, .. } => {
            let value = float_literal(code.get(*ptr), namer.kind_of(code, regs[dst.0 as usize].0))?;
            Some((
                "float".to_string(),
                vec![Attr::Str(desc.into()), Attr::Str(repr_float(value).into())],
            ))
        }
        Opcode::Null { .. } => Some(("null".to_string(), Vec::new())),
        Opcode::String { ptr, .. } => {
            let s = code.get(*ptr).to_string();
            Some(("str".to_string(), vec![Attr::Str(s.into())]))
        }
        _ => unreachable!(),
    }
}

/// One node of the value graph.
#[derive(Debug)]
pub struct Node {
    pub kind: String,
    pub attrs: Vec<Attr>,
    /// Child node ids (resolve through [`Graph::find`] at use).
    pub args: Vec<u32>,
    pub nonnull: bool,
    pub ty: String,
    /// For `phi` nodes: the block it belongs to.
    pub block: u32,
    /// For `phi` nodes: the variable it merges.
    pub var: Option<Var>,
}

/// The value graph: nodes plus the alias/consing tables.
pub struct Graph {
    pub nodes: Vec<Node>,
    /// `(kind, attrs-key, arg ids)` -> node id, for pure nodes only. The attrs
    /// are serialised to a string key because `Attr` is not `Hash`/`Eq` (f64).
    consed: HashMap<(String, String, Vec<u32>), u32>,
    /// node id -> target id, for aliases (phi that always takes one value).
    alias: HashMap<u32, u32>,
}

impl Graph {
    pub fn new() -> Self {
        Graph {
            nodes: Vec::new(),
            consed: HashMap::new(),
            alias: HashMap::new(),
        }
    }

    fn new_node(
        &mut self,
        kind: &str,
        attrs: Vec<Attr>,
        args: Vec<u32>,
        nonnull: bool,
        ty: &str,
    ) -> u32 {
        let id = self.nodes.len() as u32;
        self.nodes.push(Node {
            kind: kind.to_string(),
            attrs,
            args,
            nonnull,
            ty: ty.to_string(),
            block: u32::MAX,
            var: None,
        });
        id
    }

    /// A shared pure node: identical `(kind, attrs, args)` return the same id.
    pub fn pure(
        &mut self,
        kind: &str,
        attrs: Vec<Attr>,
        args: Vec<u32>,
        nonnull: bool,
        ty: &str,
    ) -> u32 {
        let arg_ids: Vec<u32> = args.iter().map(|&a| self.find(a)).collect();
        let key = (kind.to_string(), attr_key(&attrs), arg_ids.clone());
        if let Some(&id) = self.consed.get(&key) {
            return id;
        }
        let id = self.new_node(kind, attrs, arg_ids, nonnull, ty);
        self.consed.insert(key, id);
        id
    }

    /// Reads are ordered against stores, not checks. Only strip their memory
    /// input: memory phis, throwing casts and catch histories must retain checks.
    pub fn strip_nullchecks_from_pure(&mut self) {
        for i in 0..self.nodes.len() {
            if !matches!(self.nodes[i].kind.as_str(), "load" | "cellread" | "global") {
                continue;
            }
            let Some(&arg) = self.nodes[i].args.last() else { continue };
            let mut mem = self.find(arg);
            while matches!(self.nodes[mem as usize].kind.as_str(), "nullcheck" | "nullchecks") {
                mem = self.find(self.nodes[mem as usize].args[0]);
            }
            *self.nodes[i].args.last_mut().unwrap() = mem;
        }
    }

    /// A unique effect node: never shared.
    pub fn effect(
        &mut self,
        kind: &str,
        attrs: Vec<Attr>,
        args: Vec<u32>,
        nonnull: bool,
        ty: &str,
    ) -> u32 {
        self.new_node(kind, attrs, args, nonnull, ty)
    }

    /// A phi node for `var` at `block`.
    pub fn phi(&mut self, block: u32, var: Var, ty: &str) -> u32 {
        let id = self.new_node("phi", Vec::new(), Vec::new(), false, ty);
        self.nodes[id as usize].block = block;
        self.nodes[id as usize].var = Some(var);
        id
    }

    /// Resolve aliases to the canonical node id.
    pub fn find(&self, mut id: u32) -> u32 {
        while let Some(&t) = self.alias.get(&id) {
            id = t;
        }
        id
    }

    pub fn alias(&mut self, id: u32, target: u32) {
        self.alias.insert(id, target);
    }

    /// Replace phis whose operands all come down to one other value.
    /// Port of `Graph.simplify_phis` — iterative fixpoint, no recursion.
    pub fn simplify_phis(&mut self) {
        loop {
            let phis: Vec<u32> = (0..self.nodes.len() as u32)
                .filter(|&i| self.nodes[i as usize].kind == "phi")
                .collect();
            if phis.is_empty() {
                return;
            }
            let phi_index: HashMap<u32, usize> =
                phis.iter().enumerate().map(|(i, &p)| (p, i)).collect();
            let n = phis.len();
            let mut sets: Vec<HashSet<u32>> = vec![HashSet::new(); n];
            loop {
                let mut changed = false;
                for (pi, &pid) in phis.iter().enumerate() {
                    if self.alias.contains_key(&pid) {
                        continue;
                    }
                    let args = self.nodes[pid as usize].args.clone();
                    let mut acc: HashSet<u32> = HashSet::new();
                    for op in args {
                        let op = self.find(op);
                        if self.nodes[op as usize].kind == "phi" {
                            if let Some(&oi) = phi_index.get(&op) {
                                acc.extend(sets[oi].iter().copied());
                            }
                        } else {
                            acc.insert(op);
                        }
                    }
                    if acc != sets[pi] {
                        sets[pi] = acc;
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
            let mut did_alias = false;
            for (pi, &pid) in phis.iter().enumerate() {
                if self.alias.contains_key(&pid) {
                    continue;
                }
                if sets[pi].len() == 1 {
                    let only = *sets[pi].iter().next().unwrap();
                    self.alias(pid, only);
                    did_alias = true;
                }
            }
            if !did_alias {
                return;
            }
        }
    }
}

impl GraphView for Graph {
    fn find(&self, id: u32) -> u32 {
        Graph::find(self, id)
    }
    fn kind(&self, id: u32) -> &str {
        &self.nodes[id as usize].kind
    }
    fn attrs(&self, id: u32) -> &[Attr] {
        &self.nodes[id as usize].attrs
    }
    fn args(&self, id: u32) -> &[u32] {
        &self.nodes[id as usize].args
    }
    fn ty(&self, id: u32) -> &str {
        &self.nodes[id as usize].ty
    }
    fn block(&self, id: u32) -> u32 {
        self.nodes[id as usize].block
    }
}

// ============================================================================
// build
// ============================================================================

/// Natives whose second argument is an out-parameter.
fn is_out_only(callee: &[String]) -> bool {
    matches!(
        (callee.first().map(String::as_str), callee.get(1).map(String::as_str)),
        (Some("native"), Some("std.itos")) | (Some("native"), Some("std.ftos"))
    )
}

/// Wrapper types whose `length` field is the array length, beside the
/// `ArrayBytes_` ones. crashlink `ARRAY_LENGTH_FIELDS`.
fn is_array_length_field(desc: &str) -> bool {
    desc == "obj:hl.types.ArrayObj" || desc.starts_with("obj:hl.types.ArrayBytes_")
}

/// Kinds `hl_is_dynamic` accepts (plus `HNULL`, kind 19): values represented
/// as a pointer/vdynamic, for which a null check short-circuits before any
/// type test. crashlink kind numbering: DYN=9 FUN=10 OBJ=11 ARRAY=12
/// VIRTUAL=15 DYNOBJ=16 ABSTRACT=17 ENUM=18 NULL=19.
fn is_dynamic_kind(kind: u8) -> bool {
    matches!(kind, 9 | 10 | 11 | 12 | 15 | 16 | 17 | 18 | 19)
}

/// `sdesc` is `Null(<num>)` and `dst_kind` is a numeric kind: a `SafeCast`
/// between them cannot throw (`hl_dyn_cast*` recurse on the static nullable
/// payload type and never reach `invalid_cast`).
fn null_num_to_num(sdesc: &str, dst_kind: u8) -> bool {
    if !(is_int_kind(dst_kind) || is_float_kind(dst_kind)) {
        return false;
    }
    let Some(inner) = sdesc.strip_prefix("Null(").and_then(|s| s.strip_suffix(')')) else {
        return false;
    };
    // The inner descriptor must itself be a numeric type.
    matches!(
        inner,
        "I32" | "I64" | "U8" | "U16" | "F32" | "F64" | "Bool"
    )
}

/// `haxe.PosInfos` value, as the compiler builds it for an omitted `?pos`.
fn is_pos_infos(desc: &str) -> bool {
    desc.starts_with("virt{")
        && desc.contains("fileName:")
        && desc.contains("lineNumber:")
        && desc.contains("methodName:")
}

const POS_FIELDS: [&str; 4] = ["fileName", "lineNumber", "className", "methodName"];

/// How a pending field was set.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum FieldHow {
    Enum(u32),
    Dyn(String),
    Field(String),
}

/// The name part of a pending field key: an enum index or a name string.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum PendingName {
    Int(u32),
    Str(String),
}

/// The key of a pending object's field.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct PendingKey {
    how: FieldHow,
    name: PendingName,
}

/// An object that has been allocated and filled in but not yet used.
#[derive(Debug)]
struct Pending {
    kind: String,
    fields: HashMap<PendingKey, u32>,
    /// For an enum allocation: how many fields its construct takes, when known.
    arity: Option<usize>,
}

/// The result of building one function.
pub struct Built {
    pub graph: Graph,
    pub lifted: Lifted,
    /// Memory-chain node at each block's exit (canonical block order).
    pub exit_mem: Vec<u32>,
    /// Value-graph operands of each block's terminator.
    pub term_nodes: Vec<Vec<u32>>,
    pub unstable: bool,
    // digest-facing views (materialised once at build end)
    terms: Vec<TermView>,
    preds_view: Vec<Vec<u32>>,
}

impl BuiltView for Built {
    fn graph(&self) -> &dyn GraphView {
        &self.graph
    }
    fn terms(&self) -> &[TermView] {
        &self.terms
    }
    fn preds(&self) -> &[Vec<u32>] {
        &self.preds_view
    }
    fn exit_mem(&self) -> &[u32] {
        &self.exit_mem
    }
    fn term_nodes(&self) -> &[Vec<u32>] {
        &self.term_nodes
    }
}

fn wrap(value: i64, width: u32) -> i64 {
    if width >= 64 {
        return value;
    }
    let mask = (1u64 << width) - 1;
    let v = (value as u64) & mask;
    let sign = 1u64 << (width - 1);
    if v & sign != 0 {
        (v | !mask) as i64
    } else {
        v as i64
    }
}

fn normal_int(value: i64, kind: u8) -> i64 {
    match kind {
        3 | 4 => wrap(value, width_of(kind).unwrap_or(32)),
        1 => value & 0xFF,
        2 => value & 0xFFFF,
        _ => value,
    }
}

// ---------------------------------------------------------------------------
// liveness (port of crashlink `lift.liveness`, kept private to build)
// ---------------------------------------------------------------------------

/// Registers live on exit from each block.
/// Port of crashlink `liveness(lifted)[1]`.
fn live_out(lifted: &Lifted) -> Vec<HashSet<u32>> {
    let n = lifted.blocks.len();
    let mut use_: Vec<HashSet<u32>> = vec![HashSet::new(); n];
    let mut defs: Vec<HashSet<u32>> = vec![HashSet::new(); n];
    for (i, block) in lifted.blocks.iter().enumerate() {
        let mut d = HashSet::new();
        for op in &block.ops {
            let (u, dd) = uses_defs(op);
            for r in u {
                if !d.contains(&r) {
                    use_[i].insert(r);
                }
            }
            d.extend(dd);
        }
        for &r in &block.term.regs {
            if !d.contains(&r) {
                use_[i].insert(r);
            }
        }
        defs[i] = d;
    }
    let mut live_in: Vec<HashSet<u32>> = vec![HashSet::new(); n];
    let mut out: Vec<HashSet<u32>> = vec![HashSet::new(); n];
    let mut changed = true;
    while changed {
        changed = false;
        for i in (0..n).rev() {
            let mut o: HashSet<u32> = HashSet::new();
            for &s in &lifted.blocks[i].term.succs {
                o.extend(live_in[s as usize].iter().copied());
            }
            let mut new_set = use_[i].clone();
            for &r in &o {
                if !defs[i].contains(&r) {
                    new_set.insert(r);
                }
            }
            out[i] = o;
            if new_set != live_in[i] {
                live_in[i] = new_set;
                changed = true;
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Builder
// ---------------------------------------------------------------------------

struct Builder<'a> {
    code: &'a Bytecode,
    func: &'a Function,
    lifted: Lifted,
    namer: &'a Namer,
    strict: bool,
    ignore_positions: bool,

    g: Graph,
    nblocks: usize,
    reg_desc: Vec<String>,
    reg_kind: Vec<u8>,

    /// Per-block SSA state: var -> node. `cur[START]` is the entry state.
    cur: HashMap<u32, HashMap<Var, u32>>,
    /// preds[block], with a virtual START predecessor prepended at index 0.
    /// Stored as i64 so START (=u32::MAX) fits as a sentinel.
    preds: Vec<Vec<i64>>,
    sealed: HashSet<u32>,
    /// block -> var -> phi node id awaiting fill on seal.
    incomplete: HashMap<u32, HashMap<Var, u32>>,
    unprocessed_preds: Vec<usize>,
    facts_out: HashMap<u32, HashSet<u32>>,
    edge_facts: HashMap<(u32, u32), HashSet<u32>>,
    facts: HashSet<u32>,
    reducible: bool,
    has_setglobal: bool,

    /// register -> cell index (address-taken registers live in memory).
    cells: HashMap<u32, u32>,
    /// cell index -> register.
    cell_reg: HashMap<u32, u32>,
    /// cell index -> node currently pending write.
    cell_pending: HashMap<u32, u32>,
    /// node id -> pending object.
    pending: HashMap<u32, Pending>,

    live_out: Vec<HashSet<u32>>,
    exit_mem: Vec<Option<u32>>,
    term_nodes: Vec<Vec<u32>>,
    undef: u32,

    /// block -> trap ids whose region contains it.
    enclosing: HashMap<u32, Vec<u32>>,
    /// trap_id -> memory nodes at each effect point in the region.
    trap_mems: HashMap<u32, Vec<u32>>,
    /// trap_id -> reg -> list of (mem, value) writes inside the region.
    trap_writes: HashMap<u32, HashMap<u32, Vec<(u32, u32)>>>,
    processed: HashSet<u32>,
    /// handler block -> trap block id.
    handler_of: HashMap<u32, u32>,
    /// block -> cells whose address was taken in it or a block reaching it.
    ref_reach: Vec<HashSet<u32>>,
    /// Cells whose address may already have been taken at this instruction.
    addressed: HashSet<u32>,
    /// findex -> param index -> default constant key for by-ref optional params.
    opt_defaults: HashMap<usize, HashMap<usize, Option<(String, Vec<Attr>)>>>,
    /// Call, argument position, pending value and expected default, checked after sealing.
    deferred_calls: Vec<(u32, usize, u32, (String, Vec<Attr>))>,
}

impl<'a> Builder<'a> {
    fn new(
        code: &'a Bytecode,
        func: &'a Function,
        lifted: Lifted,
        namer: &'a Namer,
        strict: bool,
        ignore_positions: bool,
    ) -> Result<Self, Unsupported> {
        let nblocks = lifted.blocks.len();
        let reg_desc: Vec<String> = func
            .regs
            .iter()
            .map(|t| namer.type_index(code, t.0))
            .collect();
        let reg_kind: Vec<u8> = func
            .regs
            .iter()
            .map(|t| namer.kind_of(code, t.0))
            .collect();

        let mut preds: Vec<Vec<i64>> = lifted
            .preds
            .iter()
            .map(|p| p.iter().map(|&x| x as i64).collect())
            .collect();
        // preds[0] gets a virtual START predecessor.
        preds[0].insert(0, START as i64);

        let has_setglobal = lifted
            .blocks
            .iter()
            .any(|b| b.ops.iter().any(|op| matches!(op, Opcode::SetGlobal { .. })));

        let live_out = live_out(&lifted);

        let mut b = Builder {
            code,
            func,
            lifted,
            namer,
            strict,
            ignore_positions,
            g: Graph::new(),
            nblocks,
            reg_desc,
            reg_kind,
            cur: HashMap::new(),
            preds,
            sealed: HashSet::new(),
            incomplete: HashMap::new(),
            unprocessed_preds: Vec::new(),
            facts_out: HashMap::new(),
            edge_facts: HashMap::new(),
            facts: HashSet::new(),
            reducible: false,
            has_setglobal,
            cells: HashMap::new(),
            cell_reg: HashMap::new(),
            cell_pending: HashMap::new(),
            pending: HashMap::new(),
            live_out,
            exit_mem: vec![None; nblocks],
            term_nodes: vec![Vec::new(); nblocks],
            undef: 0,
            enclosing: HashMap::new(),
            trap_mems: HashMap::new(),
            trap_writes: HashMap::new(),
            processed: HashSet::new(),
            handler_of: HashMap::new(),
            ref_reach: Vec::new(),
            addressed: HashSet::new(),
            opt_defaults: HashMap::new(),
            deferred_calls: Vec::new(),
        };
        b.unprocessed_preds = b.preds.iter().map(|p| p.len()).collect();
        b.cur.insert(START, HashMap::new());
        b.undef = b.g.pure("undef", Vec::new(), Vec::new(), false, "");
        for (trap_id, info) in &b.lifted.traps {
            for &member in &info.region {
                b.enclosing.entry(member).or_default().push(*trap_id);
            }
            b.trap_mems.insert(*trap_id, Vec::new());
            let mut tw = HashMap::new();
            for &r in &info.needed {
                tw.insert(r, Vec::new());
            }
            b.trap_writes.insert(*trap_id, tw);
        }
        for (block_id, block) in b.lifted.blocks.iter().enumerate() {
            if block.term.kind == "trap" && block.term.succs.len() >= 2 {
                b.handler_of.insert(block.term.succs[1], block_id as u32);
            }
        }
        b.normalise_optional_refs();
        b.find_cells();
        b.find_ref_reach();
        b.find_handlers()?;
        Ok(b)
    }

    // -- setup -----------------------------------------------------------------

    fn find_cells(&mut self) {
        for block in &self.lifted.blocks {
            for op in &block.ops {
                if let Opcode::Ref { src, .. } = op {
                    let r = src.0;
                    if !self.cells.contains_key(&r) {
                        let idx = self.cells.len() as u32;
                        self.cells.insert(r, idx);
                        self.cell_reg.insert(idx, r);
                    }
                }
            }
        }
    }

    fn find_ref_reach(&mut self) {
        let n = self.nblocks;
        let mut here: Vec<HashSet<u32>> = vec![HashSet::new(); n];
        for (i, block) in self.lifted.blocks.iter().enumerate() {
            for op in &block.ops {
                if let Opcode::Ref { src, .. } = op {
                    if let Some(&c) = self.cells.get(&src.0) {
                        here[i].insert(c);
                    }
                }
            }
        }
        let mut reach = here.clone();
        let mut changed = true;
        while changed {
            changed = false;
            for i in 0..n {
                for &s in &self.lifted.blocks[i].term.succs {
                    let s = s as usize;
                    if s >= n {
                        continue;
                    }
                    let add: Vec<u32> = reach[i].difference(&reach[s]).copied().collect();
                    if !add.is_empty() {
                        reach[s].extend(add);
                        changed = true;
                    }
                }
            }
        }
        self.ref_reach = reach;
    }

    fn find_handlers(&self) -> Result<(), Unsupported> {
        for block in &self.lifted.blocks {
            if block.term.kind == "trap" {
                let handler = block.term.succs[1] as usize;
                if self.lifted.preds[handler].len() != 1 {
                    return Err(Unsupported(
                        "a catch handler with several entries".into(),
                    ));
                }
            }
        }
        Ok(())
    }

    /// The argument registers of a direct call opcode (`arg0..` / `args`).
    fn call_arg_regs(op: &Opcode) -> Vec<u32> {
        match op {
            Opcode::CallN { args, .. } => args.iter().map(|r| r.0).collect(),
            Opcode::Call0 { .. } => Vec::new(),
            Opcode::Call1 { arg0, .. } => vec![arg0.0],
            Opcode::Call2 { arg0, arg1, .. } => vec![arg0.0, arg1.0],
            Opcode::Call3 { arg0, arg1, arg2, .. } => vec![arg0.0, arg1.0, arg2.0],
            Opcode::Call4 { arg0, arg1, arg2, arg3, .. } => {
                vec![arg0.0, arg1.0, arg2.0, arg3.0]
            }
            _ => Vec::new(),
        }
    }

    /// Per parameter index, the `(kind, attrs)` of the default constant, when the callee's
    /// prologue for it is exactly the optional-argument shape and the incoming reference is
    /// read nowhere else. Memoized per callee.
    fn optional_defaults(
        &mut self,
        findex: usize,
    ) -> HashMap<usize, Option<(String, Vec<Attr>)>> {
        if let Some(cached) = self.opt_defaults.get(&findex) {
            return cached.clone();
        }
        let mut result: HashMap<usize, Option<(String, Vec<Attr>)>> = HashMap::new();
        if let Some(hlbc::types::FunPtr::Fun(target)) = hlbc::index::findex_fun(self.code, findex) {
            let ops = &target.ops;
            let nparams = self
                .code
                .get(target.t)
                .get_type_fun()
                .map(|f| f.args.len())
                .unwrap_or(0);
            let op_uses: Vec<_> = ops.iter().map(uses_defs).collect();
            // Only leading default diamonds run before any effect that might observe
            // the reference. Moreover, a later jump must not bypass a null guard.
            for (diamond, chunk) in ops.chunks_exact(4).enumerate() {
                let [Opcode::JNotNull { reg, offset: 2 }, konst, Opcode::JAlways { offset: 1 }, Opcode::Unref { src, dst }] =
                    chunk
                else {
                    break;
                };
                let k = reg.0 as usize;
                let Some(ty) = target.regs.get(k) else { break };
                if k >= nparams || src != reg || !matches!(self.code.get(*ty), Type::Ref(_)) {
                    break;
                }
                if !matches!(
                    konst,
                    Opcode::Bool { dst: d, .. }
                        | Opcode::Int { dst: d, .. }
                        | Opcode::Float { dst: d, .. }
                        | Opcode::Null { dst: d }
                        | Opcode::String { dst: d, .. }
                        if d == dst
                ) {
                    break;
                }

                let i = diamond * 4;
                if op_uses.iter().enumerate().any(|(j, (uses, defs))| {
                    // A later definition need not dominate another use of the parameter.
                    (uses.contains(&reg.0) && j != i && j != i + 3)
                        || (defs.contains(&reg.0) && j <= i + 3)
                }) || ops.iter().enumerate().skip(i + 4).any(|(j, op)| {
                    Self::jumps_into_prologue(op, j, i + 3)
                }) {
                    continue;
                }

                result.insert(k, default_value_key(konst, self.code, self.namer, &target.regs));
            }
        }
        self.opt_defaults.insert(findex, result.clone());
        result
    }

    fn jumps_into_prologue(op: &Opcode, index: usize, prologue_end: usize) -> bool {
        let enters = |offset: i64| index as i64 + 1 + offset <= prologue_end as i64;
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
            | Opcode::Trap { offset, .. } => enters(*offset as i64),
            Opcode::Switch { offsets, end, .. } => {
                enters(*end as i64) || offsets.iter().any(|&offset| enters(offset as i64))
            }
            _ => false,
        }
    }

    /// Rewrite `Ref dst=rR, src=rC` to `Null dst=rR` when `rR` is used only as arguments of one
    /// direct call whose every position it fills is a defaulted optional parameter equal to the
    /// constant last written to `rC`. Runs before `find_cells`, so a source register left with
    /// no references stays an ordinary SSA register.
    fn normalise_optional_refs(&mut self) {
        // Every definition and use of every register, for the single-def/single-use checks.
        let mut defs_of: HashMap<u32, Vec<(usize, usize)>> = HashMap::new();
        let mut uses_of: HashMap<u32, Vec<(usize, usize)>> = HashMap::new();
        let mut ref_counts = HashMap::<u32, usize>::new();
        for (b, block) in self.lifted.blocks.iter().enumerate() {
            for (j, op) in block.ops.iter().enumerate() {
                if let Opcode::Ref { src, .. } = op {
                    *ref_counts.entry(src.0).or_default() += 1;
                }
                let (u, d) = uses_defs(op);
                for r in d {
                    defs_of.entry(r).or_default().push((b, j));
                }
                for r in u {
                    uses_of.entry(r).or_default().push((b, j));
                }
            }
            for &r in &block.term.regs {
                uses_of.entry(r).or_default().push((b, usize::MAX));
            }
        }
        for b in 0..self.lifted.blocks.len() {
            for j in 0..self.lifted.blocks[b].ops.len() {
                let op = self.lifted.blocks[b].ops[j].clone();
                let (r_r, r_c) = match op {
                    Opcode::Ref { dst, src } if dst != src => (dst.0, src.0),
                    _ => continue,
                };
                if ref_counts[&r_c] != 1 || defs_of.get(&r_r).map(Vec::len) != Some(1) {
                    continue;
                }
                // The reference must be consumed by exactly one call in this block.
                let mut call_pos: Vec<(usize, usize)> = Vec::new();
                let mut ok = true;
                for &(bu, ju) in uses_of.get(&r_r).map(Vec::as_slice).unwrap_or(&[]) {
                    if bu != b || ju == usize::MAX {
                        ok = false;
                        break;
                    }
                    let cop = &self.lifted.blocks[b].ops[ju];
                    if !matches!(
                        cop,
                        Opcode::Call0 { .. }
                            | Opcode::Call1 { .. }
                            | Opcode::Call2 { .. }
                            | Opcode::Call3 { .. }
                            | Opcode::Call4 { .. }
                            | Opcode::CallN { .. }
                    ) {
                        ok = false;
                        break;
                    }
                    let positions: Vec<usize> = Self::call_arg_regs(cop)
                        .iter()
                        .enumerate()
                        .filter(|(_, &r)| r == r_r)
                        .map(|(k, _)| k)
                        .collect();
                    if positions.is_empty() {
                        ok = false;
                        break;
                    }
                    call_pos.extend(positions.into_iter().map(|k| (ju, k)));
                }
                let unique_calls: HashSet<usize> = call_pos.iter().map(|&(ju, _)| ju).collect();
                if !ok || unique_calls.len() != 1 {
                    continue;
                }
                let ju = *unique_calls.iter().next().unwrap();
                // `Ref` takes an address, not a snapshot. The call sees intervening writes.
                let cell_defs = defs_of.get(&r_c).map(Vec::as_slice).unwrap_or(&[]);
                if ju <= j || cell_defs.iter().any(|&(bd, jd)| bd == b && j < jd && jd < ju) {
                    continue;
                }
                let call_op = self.lifted.blocks[b].ops[ju].clone();
                let findex = match call_op {
                    Opcode::Call0 { fun, .. }
                    | Opcode::Call1 { fun, .. }
                    | Opcode::Call2 { fun, .. }
                    | Opcode::Call3 { fun, .. }
                    | Opcode::Call4 { fun, .. }
                    | Opcode::CallN { fun, .. } => fun.0,
                    _ => continue,
                };
                let defaults = self.optional_defaults(findex);
                if defaults.is_empty() {
                    continue;
                }
                let mut positions: Vec<usize> =
                    call_pos.iter().filter(|&&(cj, _)| cj == ju).map(|&(_, k)| k).collect();
                positions.sort_unstable();
                positions.dedup();
                if positions.iter().any(|&k| !defaults.contains_key(&k)) {
                    continue;
                }
                // The cell's content is the last write to rC before the Ref, in this block.
                let mut const_op: Option<Opcode> = None;
                for jj in (0..j).rev() {
                    let (_, d) = uses_defs(&self.lifted.blocks[b].ops[jj]);
                    if d.contains(&r_c) {
                        const_op = Some(self.lifted.blocks[b].ops[jj].clone());
                        break;
                    }
                }
                let Some(konst) = const_op else { continue };
                let Some(konst_dst) = (match &konst {
                    Opcode::Bool { dst, .. }
                    | Opcode::Int { dst, .. }
                    | Opcode::Float { dst, .. }
                    | Opcode::Null { dst }
                    | Opcode::String { dst, .. } => Some(*dst),
                    _ => None,
                }) else {
                    continue;
                };
                if konst_dst.0 != r_c {
                    continue;
                }
                let Some(key) = default_value_key(&konst, self.code, self.namer, &self.func.regs)
                else {
                    continue;
                };
                if positions
                    .iter()
                    .any(|&k| defaults.get(&k).and_then(|o| o.as_ref()) != Some(&key))
                {
                    continue;
                }
                // Every use of the reference register is an argument of this call; rewrite the
                // reference into a null so the call spells the omitted argument.
                if let Opcode::Ref { dst, .. } = op {
                    self.lifted.blocks[b].ops[j] = Opcode::Null { dst };
                }
            }
        }
    }

    /// Capture the pending SSA value before emitting the call flushes cell writes.
    fn optional_arg_candidates(
        &mut self,
        findex: usize,
        args: &[u32],
    ) -> Vec<(usize, u32, (String, Vec<Attr>))> {
        if self.cell_pending.is_empty() {
            return Vec::new();
        }
        let defaults = self.optional_defaults(findex);
        self.optional_arg_candidates_with(args, &defaults)
    }

    /// For virtual calls, `defaults` is the intersection across all implementations.
    fn optional_arg_candidates_with(
        &self,
        args: &[u32],
        defaults: &HashMap<usize, Option<(String, Vec<Attr>)>>,
    ) -> Vec<(usize, u32, (String, Vec<Attr>))> {
        if self.cell_pending.is_empty() || defaults.is_empty() {
            return Vec::new();
        }
        args.iter()
            .enumerate()
            .filter_map(|(k, &arg)| {
                let expected = defaults.get(&k)?.as_ref()?;
                let reference = &self.g.nodes[self.g.find(arg) as usize];
                if reference.kind != "ref" {
                    return None;
                }
                let cell = reference.attrs.first()?.as_int()? as u32;
                let pending = *self.cell_pending.get(self.cell_reg.get(&cell)?)?;
                Some((k, pending, expected.clone()))
            })
            .collect()
    }

    fn defer_optional_args(
        &mut self,
        call_node: u32,
        candidates: Vec<(usize, u32, (String, Vec<Attr>))>,
    ) {
        self.deferred_calls.extend(
            candidates
                .into_iter()
                .map(|(k, pending, expected)| (call_node, k, pending, expected)),
        );
    }

    /// Inspect sealed SSA only. Raw register writes do not prove a cell's value.
    /// Dead writes, if any, are removed after considering all remaining observers.
    fn finish_optional_args(&mut self) {
        let mut null = None;
        for (call, k, pending, (kind, attrs)) in std::mem::take(&mut self.deferred_calls) {
            let value = &self.g.nodes[self.g.find(pending) as usize];
            if value.args.is_empty() && value.kind == kind && value.attrs == attrs {
                let null = *null.get_or_insert_with(|| {
                    self.g.pure("null", Vec::new(), Vec::new(), false, "")
                });
                self.g.nodes[call as usize].args[1 + k] = null;
            }
        }
    }

    /// The cell writes a read of cell `cell` can observe: walk the memory chain
    /// backwards from `mem`, stopping at the first write of `cell` on each path
    /// (earlier writes are shadowed for this read). Returns the set of write
    /// node ids found plus whether a history root (`entrymem`, `excmem`,
    /// `catchmem`, `undef`) can be reached before any write, meaning the read
    /// may see the cell's initial content. `writes` holds every `cellwrite`
    /// node of the cell; nodes of other cells are ordinary effects and the walk
    /// continues through them.
    ///
    /// The walk visits each node once: the first-write set of a node is a pure
    /// function of the node, and a cycle contributes nothing new (its members'
    /// writes are reachable through the cycle's entry edges).
    fn first_cell_writes(
        &self,
        mem: u32,
        writes: &HashSet<u32>,
    ) -> (HashSet<u32>, bool) {
        let mut found: HashSet<u32> = HashSet::new();
        let mut initial = false;
        let mut seen: HashSet<u32> = HashSet::new();
        let mut stack: Vec<u32> = vec![mem];
        while let Some(n) = stack.pop() {
            let f = self.g.find(n);
            if !seen.insert(f) {
                continue;
            }
            if writes.contains(&f) {
                found.insert(f);
                continue;
            }
            let node = &self.g.nodes[f as usize];
            match node.kind.as_str() {
                "entrymem" | "excmem" | "undef" => initial = true,
                "catchmem" => {
                    // A handler can see any protected history, including a partial
                    // effect. Keep reachable writes but do not forward through it.
                    initial = true;
                    stack.extend(node.args.iter().copied());
                }
                "phi" => {
                    if node.var == Some(Var::Mem) {
                        stack.extend(node.args.iter().copied());
                    } else {
                        // A non-memory phi cannot sit on the memory chain; if
                        // one does, its operands are values we cannot order —
                        // treat the read as possibly initial.
                        initial = true;
                    }
                }
                _ => {
                    if node.args.is_empty() {
                        initial = true;
                    } else {
                        stack.push(node.args[0]);
                    }
                }
            }
        }
        (found, initial)
    }

    /// Splice memory-chain nodes out: everywhere `drops` maps a node to the
    /// memory before it, that memory takes its place. `drops` keys and values
    /// are canonical node ids; a dropped node's own input may be another
    /// dropped node, so inputs are chased first.
    fn splice_mem_nodes(&mut self, drops: &HashMap<u32, u32>) {
        if drops.is_empty() {
            return;
        }
        let mut final_mem: HashMap<u32, u32> = HashMap::with_capacity(drops.len());
        let mut chain = Vec::new();
        for &w in drops.keys() {
            let mut m = w;
            while let Some(&input) = drops.get(&m) {
                if let Some(&root) = final_mem.get(&m) {
                    m = root;
                    break;
                }
                chain.push(m);
                m = self.g.find(input);
            }
            final_mem.extend(chain.drain(..).map(|id| (id, m)));
        }
        let resolved: Vec<u32> = (0..self.g.nodes.len() as u32).map(|i| self.g.find(i)).collect();
        for n in self.g.nodes.iter_mut() {
            for a in n.args.iter_mut() {
                if let Some(&m) = final_mem.get(&resolved[*a as usize]) {
                    *a = m;
                }
            }
        }
        for m in self.exit_mem.iter_mut() {
            if let Some(mm) = m {
                if let Some(&r) = final_mem.get(&self.g.find(*mm)) {
                    *mm = r;
                }
            }
        }
        for nodes in self.term_nodes.iter_mut() {
            for nd in nodes.iter_mut() {
                if let Some(&r) = final_mem.get(&self.g.find(*nd)) {
                    *nd = r;
                }
            }
        }
        for mems in self.trap_mems.values_mut() {
            for m in mems.iter_mut() {
                if let Some(&r) = final_mem.get(&self.g.find(*m)) {
                    *m = r;
                }
            }
        }
    }

    /// Dead cell-write elimination and read-after-write collapse.
    ///
    /// Forward non-escaping cell reads from an unambiguous write, and remove
    /// writes no remaining observer can see. Any use of a ref other than a
    /// direct `Unref` may retain or change its cell, including a call.
    fn normalise_dead_cells(&mut self) {
        // Pass 1: index writes, reads, refs and unref loads per cell.
        let mut writes: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut reads: HashMap<u32, Vec<(u32, u32)>> = HashMap::new(); // cell -> [(node, mem)]
        let mut direct_unrefs = HashSet::new();
        let mut ref_cells: HashMap<u32, u32> = HashMap::new(); // ref node -> cell
        for (i, n) in self.g.nodes.iter().enumerate() {
            let id = i as u32;
            match n.kind.as_str() {
                "cellwrite" | "cellread" | "ref" => {
                    if let Some(c) = n.attrs.first().and_then(Attr::as_int) {
                        match n.kind.as_str() {
                            "cellwrite" => writes.entry(c as u32).or_default().push(id),
                            "cellread" => reads.entry(c as u32).or_default().push((id, n.args[0])),
                            _ => {
                                ref_cells.insert(id, c as u32);
                            }
                        };
                    }
                }
                "load" => {
                    if n.attrs.first().and_then(Attr::as_str) == Some("Unref") && n.args.len() >= 2
                    {
                        let rv = self.g.find(n.args[0]);
                        if self.g.nodes[rv as usize].kind == "ref" {
                            if let Some(c) = self.g.nodes[rv as usize]
                                .attrs
                                .first()
                                .and_then(Attr::as_int)
                            {
                                reads.entry(c as u32).or_default().push((id, n.args[1]));
                                direct_unrefs.insert(id);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        if writes.is_empty() {
            return;
        }
        // Pass 2: a direct Unref is the only use known not to mutate or retain a ref.
        let mut escape = HashSet::new();
        let mut check = |node| {
            if let Some(&cell) = ref_cells.get(&self.g.find(node)) {
                escape.insert(cell);
            }
        };
        for (i, n) in self.g.nodes.iter().enumerate() {
            if !direct_unrefs.contains(&(i as u32)) {
                n.args.iter().copied().for_each(&mut check);
            }
        }
        self.term_nodes.iter().flatten().copied().for_each(check);

        // Pass 3: per cell, find dead writes and collapsible reads.
        let mut aliases: Vec<(u32, u32)> = Vec::new();
        let mut drops: HashMap<u32, u32> = HashMap::new(); // write node -> mem in
        for (&cell, wlist) in &writes {
            if escape.contains(&cell) {
                continue;
            }
            let wc: HashSet<u32> = wlist.iter().copied().collect();
            let mut alive: HashSet<u32> = HashSet::new();
            // Whether a write's stored value can stand in for a read of it:
            // pending (unmaterialised) objects must not be pulled into the
            // graph by an alias.
            let usable = |w: u32| -> Option<u32> {
                let v = self.g.find(self.g.nodes[w as usize].args[1]);
                if self.pending.contains_key(&v) {
                    None
                } else {
                    Some(v)
                }
            };
            // Direct and reference reads may forward when all paths meet the same write.
            for &(rnode, mem) in reads.get(&cell).into_iter().flatten() {
                let (found, initial) = self.first_cell_writes(mem, &wc);
                if !initial && found.len() == 1 {
                    let w = *found.iter().next().unwrap();
                    if let Some(v) = usable(w) {
                        aliases.push((rnode, v));
                        continue;
                    }
                }
                alive.extend(found);
            }
            for &w in wlist {
                if !alive.contains(&w) {
                    drops.insert(w, self.g.nodes[w as usize].args[0]);
                }
            }
        }
        // Apply: alias collapsed reads first so the write scan below sees the
        // final graph, then splice dead writes out of the memory chain.
        for (r, v) in aliases {
            self.g.alias(r, v);
        }
        self.splice_mem_nodes(&drops);
    }

    /// Merge each maximal run of consecutive `nullcheck` effects on a block's
    /// memory chain into one `nullchecks` effect.
    ///
    /// Every check only throws the same null-access error and has no other
    /// effect, so a run throws iff any checked value is null, regardless of
    /// order; the digest ignores the operand order of `nullchecks`. Runs must
    /// be truly adjacent on the chain — an effect between two checks keeps
    /// them apart, because that effect may observe or throw first.
    ///
    /// Must run after `strip_nullchecks_from_pure`, so the only remaining
    /// references to the run's nodes are the chain itself, `exit_mem` and
    /// `trap_mems`.
    fn merge_nullcheck_runs(&mut self) {
        for (b, tail) in self.exit_mem.iter().enumerate() {
            // A handler can observe register writes between successive guards.
            if self.enclosing.contains_key(&(b as u32)) {
                continue;
            }
            let Some(mut cur) = *tail else { continue };
            let mut chain = Vec::new();
            loop {
                let id = self.g.find(cur);
                let node = &self.g.nodes[id as usize];
                if node.block != b as u32 || node.kind == "phi" {
                    break;
                }
                chain.push(id);
                cur = node.args[0];
            }
            chain.reverse();
            let mut i = 0;
            while i < chain.len() {
                let start = i;
                while i < chain.len() && self.g.nodes[chain[i] as usize].kind == "nullcheck" {
                    i += 1;
                }
                if i - start > 1 {
                    let mut args = vec![self.g.nodes[chain[start] as usize].args[0]];
                    for &id in &chain[start..i] {
                        args.extend_from_slice(&self.g.nodes[id as usize].args[1..]);
                    }
                    let merged = self.g.effect("nullchecks", Vec::new(), args, false, "");
                    // Successor effects and memory phis can also point at the tail.
                    self.g.alias(chain[i - 1], merged);
                }
                i += 1;
            }
        }
    }

    // -- SSA variable access (Braun et al.) -------------------------------------

    fn write(&mut self, var: Var, block: u32, node: u32) {
        self.cur.entry(block).or_default().insert(var, node);
    }

    fn read(&mut self, var: Var, block: u32) -> u32 {
        if let Some(&local) = self.cur.get(&block).and_then(|m| m.get(&var)) {
            return local;
        }
        self.read_rec(var, block)
    }

    fn var_ty(&self, var: Var) -> String {
        match var {
            Var::Mem => String::new(),
            Var::Reg(r) => self.reg_desc[r as usize].clone(),
        }
    }

    /// Predecessors of `block`, including the virtual START sentinel
    /// (`u32::MAX`) for block 0's entry edge. `read`/`fill` resolve START to
    /// `undef` via `read_rec`.
    fn preds_of(&self, block: u32) -> Vec<u32> {
        self.preds
            .get(block as usize)
            .map(|p| {
                p.iter()
                    .filter(|&&x| x >= 0)
                    .map(|&x| if x == START as i64 { START } else { x as u32 })
                    .collect()
            })
            .unwrap_or_default()
    }

    fn read_rec(&mut self, var: Var, block: u32) -> u32 {
        let value = if block == START {
            self.undef
        } else if !self.sealed.contains(&block) {
            let ty = self.var_ty(var);
            let phi = self.g.phi(block, var, &ty);
            self.incomplete
                .entry(block)
                .or_default()
                .insert(var, phi);
            phi
        } else {
            let preds = self.preds_of(block);
            if preds.len() == 1 {
                self.read(var, preds[0])
            } else {
                let ty = self.var_ty(var);
                let phi = self.g.phi(block, var, &ty);
                self.write(var, block, phi);
                self.fill(phi, var, block);
                phi
            }
        };
        self.write(var, block, value);
        value
    }

    fn fill(&mut self, phi: u32, var: Var, block: u32) {
        let preds = self.preds_of(block);
        let mut args = Vec::with_capacity(preds.len());
        for p in preds {
            args.push(self.read(var, p));
        }
        self.g.nodes[phi as usize].args = args;
        self.tag_bool_phi(phi, var, block);
    }

    /// A phi of opposite Bool constants from the two arms of one comparison is
    /// that comparison as a value. Port of `_tag_bool_phi`.
    fn tag_bool_phi(&mut self, phi: u32, var: Var, block: u32) {
        let Var::Reg(reg) = var else { return };
        if self.cells.contains_key(&reg) {
            return;
        }
        let real_preds = self.preds_of(block);
        if real_preds.len() != 2 || real_preds.contains(&START) {
            return;
        }
        let mut values: HashMap<u32, bool> = HashMap::new();
        let mut cond: Option<u32> = None;
        for &p in &real_preds {
            let arm = &self.lifted.blocks[p as usize];
            if arm.ops.len() != 1 {
                return;
            }
            let Opcode::Bool { dst, value } = &arm.ops[0] else {
                return;
            };
            if dst.0 != reg {
                return;
            }
            values.insert(p, *value);
            let real_pp = self.preds_of(p);
            if real_pp.len() != 1 || real_pp[0] == START {
                return;
            }
            match cond {
                None => cond = Some(real_pp[0]),
                Some(c) if c == real_pp[0] => {}
                _ => return,
            }
        }
        let Some(cond_block) = cond else { return };
        if values.get(&real_preds[0]) == values.get(&real_preds[1]) {
            return;
        }
        let cterm = &self.lifted.blocks[cond_block as usize].term;
        if cterm.kind != "cond" || cterm.pred.starts_with("effect:") || cterm.succs.len() != 2 {
            return;
        }
        let succ_set: HashSet<u32> = cterm.succs.iter().copied().collect();
        let pred_set: HashSet<u32> = real_preds.iter().copied().collect();
        if succ_set != pred_set {
            return;
        }
        let operands = self
            .term_nodes
            .get(cond_block as usize)
            .cloned()
            .unwrap_or_default();
        if operands.len() != cterm.regs.len() || operands.is_empty() {
            return;
        }
        let first_succ_val = values.get(&cterm.succs[0]).copied().unwrap_or(false);
        let negated = !first_succ_val;
        let phi_ty = self.g.nodes[phi as usize].ty.clone();
        let pred = cterm.pred.to_string();
        let node = self.g.pure(
            "predbool",
            vec![Attr::Str(pred.into()), Attr::Bool(negated)],
            operands,
            false,
            &phi_ty,
        );
        self.g.alias(phi, node);
    }

    fn seal(&mut self, block: u32) {
        self.sealed.insert(block);
        if let Some(vars) = self.incomplete.remove(&block) {
            for (var, phi) in vars {
                self.fill(phi, var, block);
            }
        }
    }

    // -- helpers used by opcode semantics ----------------------------------------

    fn reg(&mut self, r: u32, b: u32, lazy_ok: bool) -> u32 {
        if let Some(&cell) = self.cells.get(&r) {
            if let Some(&node) = self.cell_pending.get(&r) {
                return node;
            }
            let mem = self.read(MEM, b);
            let desc = self.reg_desc[r as usize].clone();
            return self.g.pure(
                "cellread",
                vec![Attr::Int(cell as i64), Attr::Str(desc.clone().into())],
                vec![mem],
                false,
                &desc,
            );
        }
        let raw = self.read(Var::Reg(r), b);
        let node = self.g.find(raw);
        if self.pending.contains_key(&node) && !lazy_ok {
            return self.materialise(node, b);
        }
        node
    }

    // -- objects that nothing has seen yet ---------------------------------------

    fn lazy(&mut self, kind: &str, attrs: Vec<Attr>, ty: &str) -> u32 {
        let node = self.g.effect("lazy", attrs, Vec::new(), true, ty);
        self.pending.insert(
            node,
            Pending {
                kind: kind.to_string(),
                fields: HashMap::new(),
                arity: None,
            },
        );
        node
    }

    fn materialise(&mut self, lazy: u32, b: u32) -> u32 {
        let info = self.pending.remove(&lazy).expect("materialise non-pending");
        let mut fields = info.fields;
        if self.ignore_positions && is_dynamic_pos_infos(&fields) {
            let marker = self.g.pure("position", Vec::new(), Vec::new(), false, "");
            for key in [
                PendingKey {
                    how: FieldHow::Dyn("fileName".into()),
                    name: PendingName::Str("fileName".into()),
                },
                PendingKey {
                    how: FieldHow::Dyn("lineNumber".into()),
                    name: PendingName::Str("lineNumber".into()),
                },
            ] {
                fields.insert(key, marker);
            }
        }
        if info.kind == "enumalloc" {
            if let Some(arity) = info.arity {
                let mut enum_fields: HashMap<u32, u32> = HashMap::new();
                let mut all_enum = true;
                for (k, &v) in &fields {
                    match (&k.how, &k.name) {
                        (FieldHow::Enum(_), PendingName::Int(i)) => {
                            enum_fields.insert(*i, v);
                        }
                        (FieldHow::Enum(_), _) => {
                            all_enum = false;
                        }
                        _ => {
                            all_enum = false;
                        }
                    }
                }
                if all_enum && enum_fields.len() == fields.len() {
                    let complete = enum_fields.len() == arity as usize
                        && (0..arity as u32).all(|i| enum_fields.contains_key(&i));
                    if complete {
                        let lazy_attrs = self.g.nodes[lazy as usize].attrs.clone();
                        let lazy_ty = self.g.nodes[lazy as usize].ty.clone();
                        let args: Vec<u32> = (0..arity as u32)
                            .map(|i| enum_fields[&i])
                            .collect();
                        let real = self.effect_full(b, "makeenum", lazy_attrs, args, true, &lazy_ty);
                        self.g.alias(lazy, real);
                        self.facts.insert(real);
                        return real;
                    }
                }
            }
        }
        let lazy_attrs = self.g.nodes[lazy as usize].attrs.clone();
        let lazy_ty = self.g.nodes[lazy as usize].ty.clone();
        // A fresh object's identity depends on the allocation site in the
        // memory chain. Two unrelated allocations must not hash as one value.
        let real = self.effect_full(b, &info.kind, lazy_attrs, Vec::new(), true, &lazy_ty);
        self.g.alias(lazy, real);
        self.facts.insert(real);
        // Emit field stores in crashlink's sorted order.
        let mut items: Vec<(PendingKey, u32)> = fields.into_iter().collect();
        items.sort_by(|a, b| {
            let ka = &a.0;
            let kb = &b.0;
            how_rank(&ka.how)
                .cmp(&how_rank(&kb.how))
                .then_with(|| match (&ka.name, &kb.name) {
                    (PendingName::Int(x), PendingName::Int(y)) => x.cmp(y),
                    (PendingName::Int(_), PendingName::Str(_)) => std::cmp::Ordering::Less,
                    (PendingName::Str(_), PendingName::Int(_)) => std::cmp::Ordering::Greater,
                    (PendingName::Str(x), PendingName::Str(y)) => x.cmp(y),
                })
        });
        for (key, value) in items {
            let (attrs, effect_kind): (Vec<Attr>, &str) = match (&key.how, &key.name) {
                (FieldHow::Enum(_), PendingName::Int(i)) => {
                    (vec![Attr::Int(*i as i64)], "SetEnumField")
                }
                (FieldHow::Dyn(s), _) => (vec![Attr::Str(s.clone().into())], "DynSet"),
                (FieldHow::Field(s), _) => (
                    vec![
                        Attr::Str(s.clone().into()),
                        Attr::Str(lazy_ty.clone().into()),
                    ],
                    "SetField",
                ),
                _ => continue,
            };
            self.effect(b, effect_kind, attrs, vec![real, value]);
        }
        real
    }

    fn flush(&mut self, b: u32) {
        let term = self.lifted.blocks[b as usize].term.kind;
        let protected = self.enclosing.contains_key(&b);
        let leaves = term == "ret" || (!protected && matches!(term, "throw" | "rethrow"));
        let mut cell_keys: Vec<u32> = self.cell_pending.keys().copied().collect();
        cell_keys.sort_unstable_by_key(|r| self.cells[r]);
        for r in cell_keys {
            // `r` is a register; cell_pending is keyed by register.
            if !leaves {
                let cell = self.cells[&r];
                let in_live = self.live_out[b as usize].contains(&r);
                let in_reach = self.ref_reach[b as usize].contains(&cell);
                if !self.lifted.traps.is_empty() || in_live || in_reach {
                    self.flush_cell(r, b);
                }
            }
        }
        self.cell_pending.clear();
        let mut live: HashSet<u32> = self.live_out[b as usize].clone();
        live.extend(self.lifted.blocks[b as usize].term.regs.iter().copied());
        let mut pending_ids: Vec<u32> = self.pending.keys().copied().collect();
        pending_ids.sort_unstable();
        for node_id in pending_ids {
            if !self.pending.contains_key(&node_id) {
                continue;
            }
            // holders: registers r (int) whose current value resolves to node
            let mut holders: Vec<u32> = Vec::new();
            if let Some(state) = self.cur.get(&b) {
                for (&var, &v) in state {
                    if let Var::Reg(r) = var {
                        if self.g.find(v) == node_id {
                            holders.push(r);
                        }
                    }
                }
            }
            if holders.iter().any(|r| live.contains(r)) {
                self.materialise(node_id, b);
            } else {
                self.pending.remove(&node_id);
            }
        }
    }

    fn put(&mut self, r: u32, b: u32, node: u32) {
        if self.cells.contains_key(&r) {
            let node = self.g.find(node);
            let node = if self.pending.contains_key(&node) {
                self.materialise(node, b)
            } else {
                node
            };
            self.cell_pending.insert(r, node);
            if self.enclosing.contains_key(&b) {
                self.flush_cell(r, b);
            }
        } else {
            let enclosing: Vec<u32> = self
                .enclosing
                .get(&b)
                .cloned()
                .unwrap_or_default()
                .into_iter()
                .filter(|t| {
                    self.trap_writes
                        .get(t)
                        .map(|m| m.contains_key(&r))
                        .unwrap_or(false)
                })
                .collect();
            let mut node = node;
            if !enclosing.is_empty() && self.pending.contains_key(&self.g.find(node)) {
                let f = self.g.find(node);
                node = self.materialise(f, b);
            }
            self.write(Var::Reg(r), b, node);
            for trap_id in enclosing {
                let mem = self.read(MEM, b);
                let writes = self.trap_writes.get_mut(&trap_id).unwrap().get_mut(&r).unwrap();
                // Distinguish pure assignments with identical memory histories.
                let site = self.g.pure(
                    "catchwrite",
                    vec![Attr::Int(b as i64), Attr::Int(writes.len() as i64)],
                    vec![mem],
                    false,
                    "",
                );
                writes.push((site, node));
            }
        }
    }

    fn effect(&mut self, b: u32, kind: &str, attrs: Vec<Attr>, args: Vec<u32>) -> u32 {
        self.effect_full(b, kind, attrs, args, false, "")
    }

    fn effect_full(
        &mut self,
        b: u32,
        kind: &str,
        attrs: Vec<Attr>,
        args: Vec<u32>,
        nonnull: bool,
        ty: &str,
    ) -> u32 {
        if kind != "cellwrite" && !self.cell_pending.is_empty() {
            // An escaped reference or a phi can hide the cell from direct operands.
            if self.enclosing.contains_key(&b)
                || matches!(kind, "call" | "callmethod" | "callclosure" | "Setref" | "compare")
            {
                self.flush_cells(b, true);
            } else {
                for &arg in &args {
                    let found = &self.g.nodes[self.g.find(arg) as usize];
                    if found.kind == "ref" {
                        let cell = found.attrs[0].as_int().unwrap() as u32;
                        self.flush_cell(self.cell_reg[&cell], b);
                    }
                }
            }
        }
        let mem = self.read(MEM, b);
        if kind != "cellwrite" {
            if let Some(traps) = self.enclosing.get(&b) {
                for trap_id in traps {
                    self.trap_mems.get_mut(trap_id).unwrap().push(mem);
                }
            }
        }
        let mut full_args = Vec::with_capacity(1 + args.len());
        full_args.push(mem);
        full_args.extend(args);
        let node = self.g.effect(kind, attrs, full_args, nonnull, ty);
        self.g.nodes[node as usize].block = b;
        self.write(MEM, b, node);
        node
    }

    fn flush_cells(&mut self, b: u32, addressed_only: bool) {
        let mut regs: Vec<_> = self.cell_pending.keys().copied().filter(|r| {
            !addressed_only || !self.lifted.traps.is_empty() || self.addressed.contains(&self.cells[r])
        }).collect();
        // Writes to distinct cells commute; register numbers are an allocation detail.
        regs.sort_unstable_by_key(|r| self.cells[r]);
        for reg in regs {
            self.flush_cell(reg, b);
        }
    }

    /// `r` is the register whose cell is being written.
    fn flush_cell(&mut self, r: u32, b: u32) {
        if let Some(pending) = self.cell_pending.remove(&r) {
            let cell = self.cells[&r];
            self.effect(b, "cellwrite", vec![Attr::Int(cell as i64)], vec![pending]);
        }
    }

    fn known_nonnull(&mut self, node: u32) -> bool {
        let node = self.g.find(node);
        if self.g.nodes[node as usize].nonnull || self.facts.contains(&node) {
            return true;
        }
        if self.g.nodes[node as usize].kind == "phi" {
            let mut seen = HashSet::new();
            return self.phi_nonnull(node, &mut seen);
        }
        false
    }

    fn phi_nonnull(&mut self, phi: u32, seen: &mut HashSet<u32>) -> bool {
        if seen.contains(&phi) {
            return false;
        }
        let args = self.g.nodes[phi as usize].args.clone();
        if args.is_empty() {
            return false;
        }
        let block = self.g.nodes[phi as usize].block;
        if block == u32::MAX || block as usize >= self.nblocks {
            return false;
        }
        let preds = self.preds_of(block);
        if preds.len() != args.len() {
            return false;
        }
        seen.insert(phi);
        for (p, a) in preds.iter().zip(args.iter()) {
            if !self.known_on_edge(*p, block, *a, seen) {
                return false;
            }
        }
        true
    }

    fn known_on_edge(&mut self, pred: u32, succ: u32, node: u32, seen: &mut HashSet<u32>) -> bool {
        let node = self.g.find(node);
        if self.g.nodes[node as usize].nonnull {
            return true;
        }
        let facts = self
            .edge_facts
            .get(&(pred, succ))
            .or_else(|| self.facts_out.get(&pred))
            .cloned()
            .unwrap_or_default();
        if facts.contains(&node) {
            return true;
        }
        if self.g.nodes[node as usize].kind == "phi" {
            return self.phi_nonnull(node, seen);
        }
        false
    }

    fn guard(&mut self, b: u32, node: u32) {
        if !self.strict || self.known_nonnull(node) {
            return;
        }
        self.effect(b, "nullcheck", Vec::new(), vec![node]);
        let f = self.g.find(node);
        self.facts.insert(f);
    }


    fn const_int(&self, node: u32) -> Option<i64> {
        let node = &self.g.nodes[self.g.find(node) as usize];
        if node.kind == "int" {
            return node.attrs.get(1)?.as_int();
        }
        None
    }

    fn const_float(&self, node: u32) -> Option<f64> {
        let node = &self.g.nodes[self.g.find(node) as usize];
        if node.kind != "float" {
            return None;
        }
        match node.attrs.get(1)? {
            Attr::Str(s) => s.as_str().parse().ok(),
            Attr::Float(f) => Some(*f),
            _ => None,
        }
    }

    // -- arithmetic -------------------------------------------------------------

    /// `node` as constant + sum of coefficient * atom, in wrapping arithmetic.
    fn lin(&self, node: u32, desc: &str, constant: Option<i64>) -> (i64, HashMap<u32, i64>) {
        if let Some(c) = constant {
            return (c, HashMap::new());
        }
        let node = self.g.find(node);
        let n = &self.g.nodes[node as usize];
        if n.kind == "lin" && n.ty == desc {
            let (Attr::Int(base), Attr::Tuple(items)) = (&n.attrs[1], &n.attrs[2]) else {
                unreachable!("invalid linear expression");
            };
            let mut coeffs = HashMap::with_capacity(items.len());
            for (&atom, item) in n.args.iter().zip(items) {
                let coeff = coeffs.entry(self.g.find(atom)).or_insert(0i64);
                // Distinct atoms may have since aliased to the same value.
                *coeff = coeff.wrapping_add(item.as_int().unwrap());
            }
            return (*base, coeffs);
        }
        (0, HashMap::from([(node, 1)]))
    }

    fn linear_arith(
        &mut self,
        name: &str,
        desc: &str,
        width: u32,
        a: u32,
        b: u32,
        ca: Option<i64>,
        cb: Option<i64>,
    ) -> Option<u32> {
        let (konst, coeffs) = match name {
            "Mul" | "Shl" => {
                let (atom, constant, scale) = match name {
                    "Shl" => (a, ca, 1i64 << Self::shift_count(cb?, width)?),
                    _ if ca.is_some() => (b, cb, ca?),
                    _ => (a, ca, cb?),
                };
                let (base, mut coeffs) = self.lin(atom, desc, constant);
                for coeff in coeffs.values_mut() {
                    *coeff = coeff.wrapping_mul(scale);
                }
                (base.wrapping_mul(scale), coeffs)
            }
            "Add" | "Sub" => {
                let sign: i64 = if name == "Add" { 1 } else { -1 };
                let (const_a, mut coeffs) = self.lin(a, desc, ca);
                let (const_b, coeffs_b) = self.lin(b, desc, cb);
                for (atom, coefficient) in coeffs_b {
                    let coeff = coeffs.entry(atom).or_default();
                    *coeff = coeff.wrapping_add(sign.wrapping_mul(coefficient));
                }
                (const_a.wrapping_add(sign.wrapping_mul(const_b)), coeffs)
            }
            _ => return None,
        };
        let konst = wrap(konst, width);
        let mut ordered: Vec<_> = coeffs
            .into_iter()
            .filter_map(|(atom, coeff)| {
                let coeff = wrap(coeff, width);
                (coeff != 0).then_some((atom, coeff))
            })
            .collect();
        match ordered.as_slice() {
            [] => return Some(self.g.pure(
                "int",
                vec![Attr::Str(desc.into()), Attr::Int(konst)],
                Vec::new(),
                false,
                desc,
            )),
            [(atom, 1)] if konst == 0 && self.g.nodes[*atom as usize].ty == desc => {
                return Some(*atom);
            }
            _ => {}
        }
        ordered.sort_unstable_by_key(|&(atom, _)| atom);
        let (atom_args, coeff_attrs) = ordered
            .into_iter()
            .map(|(atom, coeff)| (atom, Attr::Int(coeff)))
            .unzip();
        let attrs = vec![
            Attr::Str(desc.into()),
            Attr::Int(konst),
            Attr::Tuple(coeff_attrs),
        ];
        Some(self.g.pure("lin", attrs, atom_args, false, desc))
    }

    fn shift_count(value: i64, width: u32) -> Option<u32> {
        // Check the full count before narrowing, including counts in I64 registers.
        (0..i64::from(width)).contains(&value).then_some(value as u32)
    }

    fn fold(name: &str, a: i64, b: i64, width: u32) -> Option<i64> {
        let unsigned = |value: i64| (value as u64) & (u64::MAX >> (64 - width));
        let value = match name {
            "And" => a & b,
            "Or" => a | b,
            "Xor" => a ^ b,
            // HashLink defines division by zero as zero and wraps MIN / -1.
            "SDiv" => if b == 0 { 0 } else { a.wrapping_div(b) },
            "SMod" => if b == 0 { 0 } else { a.wrapping_rem(b) },
            // HLC casts to unsigned int even for I64; the JIT uses the register width.
            "UDiv" if width == 32 => (a as u32).checked_div(b as u32).unwrap_or(0) as i64,
            "UMod" if width == 32 => (a as u32).checked_rem(b as u32).unwrap_or(0) as i64,
            "SShr" => a >> Self::shift_count(b, width)?,
            "UShr" => (unsigned(a) >> Self::shift_count(b, width)?) as i64,
            _ => return None,
        };
        Some(wrap(value, width))
    }

    fn arith(&mut self, name: &str, kind: u8, desc: &str, a: u32, b: u32) -> u32 {
        if is_float_kind(kind) {
            if let Some(folded) = self.fold_float(name, kind, desc, a, Some(b)) {
                return folded;
            }
            return self.g.pure(name, vec![Attr::Str(desc.into())], vec![a, b], false, desc);
        }
        let a_typed = self.g.nodes[self.g.find(a) as usize].ty == desc;
        let b_ty = &self.g.nodes[self.g.find(b) as usize].ty;
        let b_typed = b_ty == desc;
        let ca = a_typed.then(|| self.const_int(a)).flatten();
        // An I64 shift can take an I32 count. Do not narrow the count itself.
        let shift_i32 = b_ty == "I32" && matches!(name, "Shl" | "SShr" | "UShr");
        let cb = (b_typed || shift_i32).then(|| self.const_int(b)).flatten();
        if let Some(width) = width_of(kind) {
            if let Some(linear) = self.linear_arith(name, desc, width, a, b, ca, cb) {
                return linear;
            }
            if let (Some(x), Some(y)) = (ca, cb) {
                if let Some(folded) = Self::fold(name, x, y, width) {
                    return self.g.pure(
                        "int",
                        vec![Attr::Str(desc.into()), Attr::Int(folded)],
                        Vec::new(),
                        false,
                        desc,
                    );
                }
            }
            if a_typed && cb == Some(0) && matches!(name, "Or" | "Xor" | "SShr" | "UShr") {
                return a;
            }
            if b_typed && ca == Some(0) && matches!(name, "Or" | "Xor") {
                return b;
            }
        } else if is_int_kind(kind)
            && a_typed
            && cb == Some(0)
            && matches!(name, "Add" | "Sub" | "Or" | "Xor")
        {
            return a;
        }
        self.g.pure(name, vec![Attr::Str(desc.into())], vec![a, b], false, desc)
    }

    fn convert_const(
        &mut self,
        name: &str,
        src: u32,
        src_kind: u8,
        dst_kind: u8,
        dst_desc: &str,
    ) -> Option<u32> {
        if name == "ToInt" && is_float_kind(src_kind) && matches!(dst_kind, 3 | 4) {
            let n = self.const_float(src)?.trunc();
            // The JIT uses a 32-bit conversion even for an I64 destination.
            // Only nonnegative I32 results agree with a direct signed I64 cast.
            let min = if dst_kind == 3 { f64::from(i32::MIN) } else { 0.0 };
            if n >= min && n <= f64::from(i32::MAX) {
                return Some(self.g.pure(
                    "int",
                    vec![Attr::Str(dst_desc.into()), Attr::Int(n as i64)],
                    Vec::new(),
                    false,
                    dst_desc,
                ));
            }
            return None;
        }
        let value = match (name, src_kind, dst_kind) {
            // Go straight to F32: an I64 can round incorrectly via F64.
            ("ToSFloat", 1..=4, 5) => f64::from(self.const_int(src)? as f32),
            ("ToSFloat", 1..=4, 6) => self.const_int(src)? as f64,
            // In the JIT this opcode calls uint_to_double(unsigned int).
            ("ToUFloat", 1..=3, 6) => f64::from(self.const_int(src)? as u32),
            _ => return None,
        };
        Some(self.g.pure(
            "float",
            vec![Attr::Str(dst_desc.into()), Attr::Str(repr_float(value).into())],
            Vec::new(),
            false,
            dst_desc,
        ))
    }

    fn fold_float(&mut self, name: &str, kind: u8, desc: &str, a: u32, b: Option<u32>) -> Option<u32> {
        let constant = |node| {
            let n = &self.g.nodes[self.g.find(node) as usize];
            (n.ty == desc).then(|| self.const_float(node)).flatten()
        };
        let x = constant(a)?;
        let value = match (name, b) {
            // The JIT subtracts from +0; HLC uses unary minus. They disagree for +0.
            ("Neg", None) if x != 0.0 && is_float_kind(kind) => -x,
            (name, Some(b)) => {
                let y = constant(b)?;
                if kind == 5 {
                    let (x, y) = (x as f32, y as f32);
                    f64::from(match name {
                        "Add" => x + y,
                        "Sub" => x - y,
                        "Mul" => x * y,
                        "SDiv" if y != 0.0 => x / y,
                        _ => return None,
                    })
                } else if kind == 6 {
                    match name {
                        "Add" => x + y,
                        "Sub" => x - y,
                        "Mul" => x * y,
                        "SDiv" if y != 0.0 => x / y,
                        _ => return None,
                    }
                } else {
                    return None;
                }
            }
            _ => return None,
        };
        // The literal spelling loses the NaN payload and sign.
        if value.is_nan() {
            return None;
        }
        Some(self.g.pure(
            "float",
            vec![Attr::Str(desc.into()), Attr::Str(repr_float(value).into())],
            Vec::new(),
            false,
            desc,
        ))
    }

    fn boxed_int(&mut self, node: u32) -> Option<u32> {
        let found = self.g.find(node);
        let n = &self.g.nodes[found as usize];
        if n.kind == "ToDyn" {
            if let Some(a) = n.attrs.first() {
                if let Attr::Str(s) = a {
                    if s.as_str() == "I32" {
                        return n.args.first().copied();
                    }
                }
            }
        }
        None
    }

    fn text_of(&mut self, text: u32, length: u32, desc: &str) -> Option<u32> {
        let raw = self.g.find(text);
        let size = self.g.find(length);
        let raw_kind = self.g.nodes[raw as usize].kind.clone();
        let size_kind = self.g.nodes[size as usize].kind.clone();
        if (raw_kind == "itos" || raw_kind == "ftos")
            && size_kind == format!("{}len", raw_kind)
        {
            let raw_arg = self.g.nodes[raw as usize].args.first().copied()?;
            let size_arg = self.g.nodes[size as usize].args.first().copied()?;
            if self.g.find(raw_arg) == self.g.find(size_arg) {
                let kind = if raw_kind == "itos" { "int" } else { "float" };
                return Some(self.to_text(raw_arg, kind, desc));
            }
        }
        None
    }

    fn to_text(&mut self, number: u32, kind: &str, desc: &str) -> u32 {
        if kind == "int" {
            if let Some(v) = self.const_int(number) {
                return self.g.pure(
                    "str",
                    vec![Attr::Str(v.to_string().into())],
                    Vec::new(),
                    true,
                    desc,
                );
            }
        }
        self.g.pure(
            "tostring",
            vec![Attr::Str(kind.into())],
            vec![number],
            true,
            desc,
        )
    }

    fn concat(&mut self, a: u32, b: u32, desc: &str) -> u32 {
        let mut parts: Vec<u32> = Vec::new();
        for operand in [a, b] {
            let operand = self.g.find(operand);
            if self.g.nodes[operand as usize].kind == "concat" {
                parts.extend(self.g.nodes[operand as usize].args.clone());
            } else {
                parts.push(operand);
            }
        }
        let mut merged: Vec<u32> = Vec::new();
        for part in parts {
            let part = self.g.find(part);
            if let Some(&last) = merged.last() {
                let last = self.g.find(last);
                if self.g.nodes[last as usize].kind == "str"
                    && self.g.nodes[part as usize].kind == "str"
                {
                    let ls = self.g.nodes[last as usize].attrs[0].as_str().unwrap_or("").to_string();
                    let ps = self.g.nodes[part as usize].attrs[0].as_str().unwrap_or("").to_string();
                    let joined = format!("{}{}", ls, ps);
                    let nn = self.g.pure(
                        "str",
                        vec![Attr::Str(joined.into())],
                        Vec::new(),
                        true,
                        desc,
                    );
                    *merged.last_mut().unwrap() = nn;
                    continue;
                }
            }
            merged.push(part);
        }
        let kept: Vec<u32> = merged
            .into_iter()
            .filter(|&p| {
                !(self.g.nodes[p as usize].kind == "str"
                    && self.g.nodes[p as usize].attrs[0].as_str() == Some(""))
            })
            .collect();
        if kept.is_empty() {
            return self.g.pure(
                "str",
                vec![Attr::Str("".into())],
                Vec::new(),
                true,
                desc,
            );
        }
        if kept.len() == 1 {
            let only = kept[0];
            let on = self.g.find(only);
            if self.g.nodes[on as usize].nonnull && self.g.nodes[on as usize].ty == desc {
                return only;
            }
            return self.g.pure("concat", Vec::new(), vec![only], false, desc);
        }
        self.g.pure("concat", Vec::new(), kept, true, desc)
    }
}

fn float_literal(value: f64, kind: u8) -> Option<f64> {
    // JIT loads literal -0 as +0; text formatting loses NaN payloads.
    if value.is_nan() || value.to_bits() == (-0.0f64).to_bits() {
        return None;
    }
    Some(if kind == 5 { value as f32 as f64 } else { value })
}

// repr(float) for float constant attrs: Python repr semantics — shortest
// round-trip. Rust's {} for f64 also produces shortest round-trip.
fn repr_float(v: f64) -> String {
    if v == v.trunc() && v.is_finite() && v.abs() < 1e16 {
        format!("{:.1}", v)
    } else {
        format!("{}", v)
    }
}

/// crashlink sorts pending fields by the `how` string: "dyn" < "enum" < "field".
fn how_rank(h: &FieldHow) -> u8 {
    match h {
        FieldHow::Dyn(_) => 0,
        FieldHow::Enum(_) => 1,
        FieldHow::Field(_) => 2,
    }
}

impl<'a> Builder<'a> {
    // -- call args --------------------------------------------------------------

    fn call_args(&mut self, op: &Opcode, b: u32) -> Vec<u32> {
        // crashlink `_call_args`: "args" list if present else arg0..arg4.
        let regs: Vec<u32> = match op {
            Opcode::CallN { args, .. }
            | Opcode::CallMethod { args, .. }
            | Opcode::CallThis { args, .. }
            | Opcode::CallClosure { args, .. }
            | Opcode::MakeEnum { args, .. } => args.iter().map(|r| r.0).collect(),
            Opcode::Call0 { .. } => Vec::new(),
            Opcode::Call1 { arg0, .. } => vec![arg0.0],
            Opcode::Call2 { arg0, arg1, .. } => vec![arg0.0, arg1.0],
            Opcode::Call3 { arg0, arg1, arg2, .. } => vec![arg0.0, arg1.0, arg2.0],
            Opcode::Call4 { arg0, arg1, arg2, arg3, .. } => {
                vec![arg0.0, arg1.0, arg2.0, arg3.0]
            }
            _ => Vec::new(),
        };
        regs.iter().map(|&r| self.reg(r, b, false)).collect()
    }

    fn type_of(&self, reg: u32) -> &Type {
        &self.code.types[self.func.regs[reg as usize].0]
    }

    fn construct_arity(&self, enum_reg: u32, construct: usize) -> Option<usize> {
        let ty = &self.code.types[self.func.regs[enum_reg as usize].0];
        if let Type::Enum { constructs, .. } = ty {
            if construct < constructs.len() {
                return Some(constructs[construct].params.len());
            }
        }
        None
    }

    fn construct(&mut self, enum_reg: u32, construct: usize) -> (String, String) {
        let ty = &self.code.types[self.func.regs[enum_reg as usize].0];
        if let Type::Enum { name, constructs, .. } = ty {
            if construct < constructs.len() {
                let cname = constructs[construct].name(self.code).to_string();
                let ename_raw = self.code.get(*name).to_string();
                let mut construct_name = cname;
                if name.is_null() || is_closure_ctx_name(&ename_raw) {
                    construct_name = "Ctx".to_string();
                }
                let t = self.namer.type_(self.code, ty);
                return (t, construct_name);
            }
        }
        self.namer.unstable.store(true, std::sync::atomic::Ordering::Relaxed);
        ("?".to_string(), construct.to_string())
    }

    // -- handler state ----------------------------------------------------------

    /// What the handler of a trap sees on entry. `trap_id` is the id of the
    /// block that ends in the `Trap` (key of `lifted.traps` and of
    /// `handler_of`'s values).
    fn handler_state(&mut self, trap_id: u32) -> Result<HashMap<Var, u32>, Unsupported> {
        let info = match self.lifted.traps.get(&trap_id) {
            Some(i) => i.clone(),
            None => return Err(Unsupported("unknown trap".into())),
        };
        if !info.region.iter().all(|r| self.processed.contains(r)) {
            return Err(Unsupported(
                "a catch handler that runs before its protected block".into(),
            ));
        }
        let mut state: HashMap<Var, u32> = HashMap::new();
        // mems: dedup by canonical id, preserving order.
        let mut seen = HashSet::new();
        let mut mems: Vec<u32> = Vec::new();
        for m in self.trap_mems.get(&trap_id).cloned().unwrap_or_default() {
            let fm = self.g.find(m);
            if seen.insert(fm) {
                mems.push(fm);
            }
        }
        state.insert(
            MEM,
            if mems.is_empty() {
                self.g.pure("excmem", vec![Attr::Int(trap_id as i64)], Vec::new(), false, "")
            } else {
                self.g.pure(
                    "catchmem",
                    vec![Attr::Int(trap_id as i64)],
                    mems,
                    false,
                    "",
                )
            },
        );
        let mut needed: Vec<u32> = info.needed.iter().copied().collect();
        needed.sort();
        for r in needed {
            if self.cells.contains_key(&r) {
                continue;
            }
            let desc = self.reg_desc[r as usize].clone();
            let mut pairs: Vec<u32> = Vec::new();
            let mem_here = self.read(MEM, trap_id);
            let val_here = self.read(Var::Reg(r), trap_id);
            pairs.push(mem_here);
            pairs.push(val_here);
            if let Some(writes) = self.trap_writes.get(&trap_id).and_then(|m| m.get(&r)) {
                for &(m, v) in writes {
                    pairs.push(m);
                    pairs.push(v);
                }
            }
            let node = self.g.pure(
                "catchval",
                vec![Attr::Str(desc.clone().into())],
                pairs,
                false,
                &desc,
            );
            state.insert(Var::Reg(r), node);
        }
        Ok(state)
    }

    // -- driving -----------------------------------------------------------------

    fn process(&mut self, b: u32) -> Result<(), Unsupported> {
        let block: Block = self.lifted.blocks[b as usize].clone();
        let handler = self.handler_of.get(&b).copied();
        let init = match handler {
            Some(id) => self.handler_state(id)?,
            None => HashMap::new(),
        };
        self.cur.insert(b, init);
        let preds = &self.preds[b as usize];
        let mut known = preds.iter().filter_map(|&p| {
            let p = p as u32;
            self.edge_facts.get(&(p, b)).or_else(|| self.facts_out.get(&p))
        });
        self.facts = known.next().cloned().unwrap_or_default();
        let mut count = 1;
        for facts in known {
            self.facts.retain(|id| facts.contains(id));
            count += 1;
        }
        // Multiple-entry cycles need facts from every incoming edge.
        if !self.reducible && count != preds.len() {
            self.facts.clear();
        }
        self.cell_pending.clear();
        // A temporary reused for a future Ref is private until its address
        // is taken. Include loop back edges, and stay conservative in traps.
        self.addressed.clear();
        if !self.cells.is_empty() && self.lifted.traps.is_empty() {
            for &pred in &self.lifted.preds[b as usize] {
                self.addressed.extend(&self.ref_reach[pred as usize]);
            }
        }
        if let Some(id) = handler {
            let reg = self.lifted.blocks[id as usize].term.regs[0];
            let exc = self.g.pure("exc", vec![Attr::Int(id as i64)], Vec::new(), true, &self.reg_desc[reg as usize]);
            self.put(reg, b, exc);
        }
        if b == 0 {
            // Entry state: cell registers seeded from START.
            let start = self.cur.get(&START).cloned().unwrap_or_default();
            let mut regs: Vec<u32> = self.cells.keys().copied().collect();
            regs.sort_by_key(|r| self.cells[r]);
            for r in regs {
                if let Some(&v) = start.get(&Var::Reg(r)) {
                    self.cell_pending.insert(r, v);
                }
            }
        }
        for op in &block.ops {
            self.run_op(op, b)?;
        }
        let term = &block.term;
        let mut nodes: Vec<u32> = Vec::new();
        match term.kind {
            "ret" | "throw" | "rethrow" => {
                let reg = term.regs[0];
                if term.kind != "ret" || self.reg_kind[reg as usize] != VOID_KIND {
                    nodes.push(self.reg(reg, b, false));
                }
            }
            "cond" => {
                for &r in &term.regs {
                    nodes.push(self.reg(r, b, false));
                }
                if term.pred.starts_with("effect:") {
                    self.effect(b, "compare", vec![Attr::Str(term.pred.into())], nodes.clone());
                }
            }
            "switch" => {
                nodes.push(self.reg(term.regs[0], b, false));
            }
            _ => {}
        }
        self.flush(b);
        let exit_mem = self.read(MEM, b);
        self.exit_mem[b as usize] = Some(exit_mem);
        if term.kind == "throw" || term.kind == "rethrow" {
            let traps = self.enclosing.get(&b).cloned().unwrap_or_default();
            for trap_id in traps {
                let mem = self.read(MEM, b);
                self.trap_mems.entry(trap_id).or_default().push(mem);
            }
        }
        self.processed.insert(b);
        self.term_nodes[b as usize] = nodes.clone();
        self.facts_out.insert(b, self.facts.clone());
        // Edge facts for cond terminators.
        if term.kind == "cond" && term.succs.len() == 2 && term.succs[0] != term.succs[1] {
            let mut tested: Vec<u32> = Vec::new();
            if term.pred == "null" && !nodes.is_empty() {
                tested.push(nodes[0]);
            } else if term.pred == "eq" && nodes.len() == 2 {
                for (i, &nd) in nodes.iter().enumerate() {
                    if self.g.nodes[self.g.find(nd) as usize].kind == "null" {
                        tested.push(nodes[1 - i]);
                    }
                }
            }
            for nd in tested {
                let nid = self.g.find(nd);
                let mut f0 = self.facts.clone();
                f0.remove(&nid);
                self.edge_facts.insert((b, term.succs[0]), f0);
                let mut f1 = self.facts.clone();
                f1.insert(nid);
                self.edge_facts.insert((b, term.succs[1]), f1);
            }
        }
        // Decrement unprocessed preds of successors; seal when all processed.
        let mut succs_seen = HashSet::new();
        for &s in &term.succs {
            if !succs_seen.insert(s) {
                continue;
            }
            if let Some(cnt) = self.unprocessed_preds.get_mut(s as usize) {
                *cnt = cnt.saturating_sub(1);
                if *cnt == 0 {
                    self.seal(s);
                }
            }
        }
        Ok(())
    }
}

// is_dynamic_pos_infos needs access to PendingKey; define as free fn.
fn is_dynamic_pos_infos(fields: &HashMap<PendingKey, u32>) -> bool {
    let mut names: HashSet<&str> = HashSet::new();
    for k in fields.keys() {
        match &k.how {
            FieldHow::Dyn(s) => {
                names.insert(s.as_str());
            }
            _ => return false,
        }
    }
    let required: HashSet<&str> = POS_FIELDS.iter().copied().collect();
    let allowed: HashSet<&str> = required
        .iter()
        .copied()
        .chain(std::iter::once("customParams"))
        .collect();
    required.is_subset(&names) && names.is_subset(&allowed)
}

impl<'a> Builder<'a> {
    /// Port of crashlink `Builder.run_op` — one case per opcode family.
    fn run_op(&mut self, op: &Opcode, b: u32) -> Result<(), Unsupported> {
        let name = op.name();
        match op {
            Opcode::Mov { dst, src } => {
                let v = self.reg(src.0, b, true);
                self.put(dst.0, b, v);
            }
            Opcode::Int { dst, ptr } => {
                let value = self.code.get(*ptr) as i64;
                let kind = self.reg_kind[dst.0 as usize];
                let desc = self.reg_desc[dst.0 as usize].clone();
                let v = normal_int(value, kind);
                let node = self.g.pure(
                    "int",
                    vec![Attr::Str(desc.clone().into()), Attr::Int(v)],
                    Vec::new(),
                    false,
                    &desc,
                );
                self.put(dst.0, b, node);
            }
            Opcode::Bool { dst, value } => {
                let desc = self.reg_desc[dst.0 as usize].clone();
                let node = self.g.pure(
                    "int",
                    vec![Attr::Str(desc.clone().into()), Attr::Int(*value as i64)],
                    Vec::new(),
                    false,
                    &desc,
                );
                self.put(dst.0, b, node);
            }
            Opcode::Float { dst, ptr } => {
                let value = float_literal(self.code.get(*ptr), self.reg_kind[dst.0 as usize])
                    .ok_or_else(|| Unsupported("backend-dependent floating-point literal".into()))?;
                let desc = self.reg_desc[dst.0 as usize].clone();
                let node = self.g.pure(
                    "float",
                    vec![Attr::Str(desc.clone().into()), Attr::Str(repr_float(value).into())],
                    Vec::new(),
                    false,
                    &desc,
                );
                self.put(dst.0, b, node);
            }
            Opcode::String { dst, ptr } => {
                let s = self.code.get(*ptr).to_string();
                let desc = self.reg_desc[dst.0 as usize].clone();
                let node = self.g.pure(
                    "str",
                    vec![Attr::Str(s.into())],
                    Vec::new(),
                    true,
                    &desc,
                );
                self.put(dst.0, b, node);
            }
            Opcode::Bytes { dst, ptr } => {
                // RefBytes indexes the (data, positions) pool; extract the slice.
                let bytes_repr = match &self.code.bytes {
                    Some((data, pos)) => {
                        let start = pos.get(ptr.0).copied().unwrap_or(0);
                        let end = pos.get(ptr.0 + 1).copied().unwrap_or(data.len());
                        format!("{:?}", &data[start.min(end)..end.min(data.len())])
                    }
                    None => String::new(),
                };
                let desc = self.reg_desc[dst.0 as usize].clone();
                let node = self.g.pure(
                    "bytes",
                    vec![Attr::Str(bytes_repr.into())],
                    Vec::new(),
                    true,
                    &desc,
                );
                self.put(dst.0, b, node);
            }
            Opcode::Null { dst } => {
                let node = self.g.pure("null", Vec::new(), Vec::new(), false, "");
                self.put(dst.0, b, node);
            }
            Opcode::Add { dst, a, b: bb }
            | Opcode::Sub { dst, a, b: bb }
            | Opcode::Mul { dst, a, b: bb }
            | Opcode::SDiv { dst, a, b: bb }
            | Opcode::UDiv { dst, a, b: bb }
            | Opcode::SMod { dst, a, b: bb }
            | Opcode::UMod { dst, a, b: bb }
            | Opcode::Shl { dst, a, b: bb }
            | Opcode::SShr { dst, a, b: bb }
            | Opcode::UShr { dst, a, b: bb }
            | Opcode::And { dst, a, b: bb }
            | Opcode::Or { dst, a, b: bb }
            | Opcode::Xor { dst, a, b: bb } => {
                let d = dst.0 as usize;
                let kind = self.reg_kind[d];
                let desc = self.reg_desc[d].clone();
                let av = self.reg(a.0, b, false);
                let bv = self.reg(bb.0, b, false);
                let node = self.arith(name, kind, &desc, av, bv);
                self.put(dst.0, b, node);
            }
            Opcode::Incr { dst } | Opcode::Decr { dst } => {
                let d = dst.0 as usize;
                let kind = self.reg_kind[d];
                let desc = self.reg_desc[d].clone();
                if kind != 3 {
                    let cur = self.reg(dst.0, b, false);
                    let node = self.g.pure(name, vec![Attr::Str(desc.clone().into())], vec![cur], false, &desc);
                    self.put(dst.0, b, node);
                    return Ok(());
                }
                let one = self.g.pure(
                    "int",
                    vec![Attr::Str(desc.clone().into()), Attr::Int(1)],
                    Vec::new(),
                    false,
                    &desc,
                );
                let cur = self.reg(dst.0, b, false);
                let an = if matches!(op, Opcode::Incr { .. }) { "Add" } else { "Sub" };
                let node = self.arith(an, kind, &desc, cur, one);
                self.put(dst.0, b, node);
            }
            Opcode::Neg { dst, src } => {
                let d = dst.0 as usize;
                let kind = self.reg_kind[d];
                let desc = self.reg_desc[d].clone();
                let sv = self.reg(src.0, b, false);
                let node = if width_of(kind).is_some() {
                    let zero = self.g.pure(
                        "int",
                        vec![Attr::Str(desc.clone().into()), Attr::Int(0)],
                        Vec::new(),
                        false,
                        &desc,
                    );
                    self.arith("Sub", kind, &desc, zero, sv)
                } else {
                    match self.fold_float("Neg", kind, &desc, sv, None) {
                        Some(f) => f,
                        None => self.g.pure("Neg", vec![Attr::Str(desc.clone().into())], vec![sv], false, &desc),
                    }
                };
                self.put(dst.0, b, node);
            }
            Opcode::Not { dst, src } => {
                let d = dst.0 as usize;
                let dst_desc = self.reg_desc[d].clone();
                let dst_kind = self.reg_kind[d];
                let sv = self.reg(src.0, b, false);
                let sf = self.g.find(sv);
                let node = if self.g.nodes[sf as usize].kind == "predbool" && dst_kind == 7 {
                    let attrs = self.g.nodes[sf as usize].attrs.clone();
                    let args = self.g.nodes[sf as usize].args.clone();
                    let negated = !attrs.get(1).and_then(|a| match a { Attr::Bool(v) => Some(*v), _ => None }).unwrap_or(false);
                    self.g.pure(
                        "predbool",
                        vec![attrs[0].clone(), Attr::Bool(negated)],
                        args,
                        false,
                        &dst_desc,
                    )
                } else if self.g.nodes[sf as usize].kind == "Not" && dst_kind == 7 {
                    self.g.nodes[sf as usize].args[0]
                } else {
                    self.g.pure("Not", Vec::new(), vec![sv], false, &dst_desc)
                };
                self.put(dst.0, b, node);
            }
            Opcode::ToDyn { dst, src }
            | Opcode::ToSFloat { dst, src }
            | Opcode::ToUFloat { dst, src }
            | Opcode::ToInt { dst, src }
            | Opcode::ToVirtual { dst, src } => {
                let src_reg = src.0 as usize;
                let dst_reg = dst.0 as usize;
                let ddesc = self.reg_desc[dst_reg].clone();
                let attrs: Vec<Attr> = if matches!(op, Opcode::ToDyn { .. }) {
                    vec![Attr::Str(self.reg_desc[src_reg].clone().into())]
                } else {
                    vec![
                        Attr::Str(self.reg_desc[src_reg].clone().into()),
                        Attr::Str(ddesc.clone().into()),
                    ]
                };
                let src_node = self.reg(src.0, b, false);
                let converted = if self.g.nodes[self.g.find(src_node) as usize].ty == self.reg_desc[src_reg] {
                    self.convert_const(name, src_node, self.reg_kind[src_reg], self.reg_kind[dst_reg], &ddesc)
                } else {
                    None
                };
                let boxes_value = matches!(op, Opcode::ToDyn { .. })
                    && is_int_kind(self.reg_kind[src_reg])
                    || (matches!(op, Opcode::ToDyn { .. })
                        && is_float_kind(self.reg_kind[src_reg]));
                let node = match converted {
                    Some(c) => c,
                    // `hl_to_virtual` returns null for null before it looks at any type.
                    None if matches!(op, Opcode::ToVirtual { .. })
                        && self.g.nodes[self.g.find(src_node) as usize].kind == "null" => src_node,
                    None if self.strict && matches!(op, Opcode::ToVirtual { .. }) => {
                        self.effect_full(b, name, attrs, vec![src_node], false, &ddesc)
                    }
                    None => self.g.pure(name, attrs, vec![src_node], boxes_value, &ddesc),
                };
                self.put(dst.0, b, node);
            }
            Opcode::SafeCast { dst, src } | Opcode::UnsafeCast { dst, src } => {
                let src_reg = src.0 as usize;
                let dst_reg = dst.0 as usize;
                let sdesc = self.reg_desc[src_reg].clone();
                let ddesc = self.reg_desc[dst_reg].clone();
                let sv = self.reg(src.0, b, false);
                let inner = self.g.find(sv);
                // `UnsafeCast` compiles to a bare register move in the JIT
                // (`case OUnsafeCast: op_mov`): it never checks and never
                // converts, so the destination register holds the source
                // value unchanged. The static types that differ live on the
                // registers, not on the value.
                let node = if matches!(op, Opcode::UnsafeCast { .. }) {
                    sv
                } else if sdesc == ddesc {
                    sv
                } else if self.g.nodes[inner as usize].kind == "ToDyn"
                    && self.g.nodes[inner as usize].attrs.first().and_then(|a| a.as_str()) == Some(ddesc.as_str())
                {
                    self.g.nodes[inner as usize].args[0]
                } else if self.g.nodes[inner as usize].kind == "null"
                    && is_dynamic_kind(self.reg_kind[src_reg])
                    && is_dynamic_kind(self.reg_kind[dst_reg])
                {
                    // `SafeCast` of the null constant yields null for every
                    // (dynamic) source and target type: `hl_dyn_cast*`
                    // returns the null result before any type check. This
                    // holds in relaxed mode too, where the cast cannot throw
                    // by assumption.
                    sv
                } else if !self.strict {
                    self.g.pure(
                        "cast",
                        vec![
                            Attr::Str(name.into()),
                            Attr::Str(sdesc.clone().into()),
                            Attr::Str(ddesc.clone().into()),
                        ],
                        vec![sv],
                        false,
                        &ddesc,
                    )
                } else if null_num_to_num(&sdesc, self.reg_kind[dst_reg]) {
                    // `SafeCast` from `Null(<num>)` to a numeric type cannot
                    // throw: `hl_dyn_casti/i64/f/d` recurse on the static
                    // `tparam` and bottom out in the numeric case, reading
                    // the payload (null -> 0) without `invalid_cast`. With no
                    // observable effect it is a pure, consed node, so two
                    // spellings of the same check merge.
                    self.g.pure(
                        "safecast",
                        vec![
                            Attr::Str(sdesc.clone().into()),
                            Attr::Str(ddesc.clone().into()),
                        ],
                        vec![sv],
                        false,
                        &ddesc,
                    )
                } else {
                    self.effect_full(
                        b,
                        "safecast",
                        vec![Attr::Str(sdesc.clone().into()), Attr::Str(ddesc.clone().into())],
                        vec![sv],
                        false,
                        &ddesc,
                    )
                };
                self.put(dst.0, b, node);
            }
            Opcode::Type { dst, ty } => {
                let ddesc = self.reg_desc[dst.0 as usize].clone();
                let tname = self.namer.type_index(self.code, ty.0);
                let node = self.g.pure(
                    "type",
                    vec![Attr::Str(tname.into())],
                    Vec::new(),
                    true,
                    &ddesc,
                );
                self.put(dst.0, b, node);
            }
            Opcode::GetType { dst, src } | Opcode::GetTID { dst, src } => {
                let ddesc = self.reg_desc[dst.0 as usize].clone();
                let sv = self.reg(src.0, b, false);
                if matches!(op, Opcode::GetTID { .. }) {
                    self.guard(b, sv);
                }
                let node = self.g.pure(name, Vec::new(), vec![sv], false, &ddesc);
                self.put(dst.0, b, node);
            }
            Opcode::GetGlobal { dst, global } => {
                let ddesc = self.reg_desc[dst.0 as usize].clone();
                let reference = self.namer.global_(self.code, global.0);
                let node = if reference.first().map(String::as_str) == Some("str") {
                    self.g.pure(
                        "str",
                        vec![Attr::Str(reference.get(1).cloned().unwrap_or_default().into())],
                        Vec::new(),
                        true,
                        &ddesc,
                    )
                } else if self.has_setglobal {
                    let mem = self.read(MEM, b);
                    self.g.pure(
                        "global",
                        global_attrs(&reference),
                        vec![mem],
                        false,
                        &ddesc,
                    )
                } else {
                    self.g.pure("global", global_attrs(&reference), Vec::new(), true, &ddesc)
                };
                self.put(dst.0, b, node);
            }
            Opcode::SetGlobal { global, src } => {
                let reference = self.namer.global_(self.code, global.0);
                let sv = self.reg(src.0, b, false);
                self.effect(b, "SetGlobal", global_attrs(&reference), vec![sv]);
            }
            Opcode::Field { dst, obj, field } => {
                self.field_load(b, dst.0, Some(obj.0), *field, false)?;
            }
            Opcode::GetThis { dst, field } => {
                self.field_load(b, dst.0, None, *field, false)?;
            }
            Opcode::SetField { obj, field, src } => {
                self.field_store(b, Some(obj.0), *field, src.0, false)?;
            }
            Opcode::SetThis { field, src } => {
                self.field_store(b, None, *field, src.0, false)?;
            }
            Opcode::DynGet { dst, obj, field } => {
                let ddesc = self.reg_desc[dst.0 as usize].clone();
                let ov = self.reg(obj.0, b, false);
                self.guard(b, ov);
                let fname = self.code.get(*field).to_string();
                let mem = self.read(MEM, b);
                let node = self.g.pure(
                    "load",
                    vec![
                        Attr::Str("DynGet".into()),
                        Attr::Str(fname.into()),
                        Attr::Str(ddesc.clone().into()),
                    ],
                    vec![ov, mem],
                    false,
                    &ddesc,
                );
                self.put(dst.0, b, node);
            }
            Opcode::DynSet { obj, field, src } => {
                let ov = self.reg(obj.0, b, true);
                let fname = self.code.get(*field).to_string();
                let sv = self.reg(src.0, b, false);
                if self.pending.contains_key(&ov) {
                    let key = PendingKey {
                        how: FieldHow::Dyn(fname.clone()),
                        name: PendingName::Str(fname.clone()),
                    };
                    self.pending.get_mut(&ov).unwrap().fields.insert(key, sv);
                } else {
                    self.guard(b, ov);
                    self.effect(b, "DynSet", vec![Attr::Str(fname.into())], vec![ov, sv]);
                }
            }
            Opcode::EnumField { dst, value, construct, field } => {
                let ddesc = self.reg_desc[dst.0 as usize].clone();
                let vv = self.reg(value.0, b, false);
                self.guard(b, vv);
                let cname = self.construct(value.0, construct.0);
                let attrs = vec![
                    Attr::Str("EnumField".into()),
                    Attr::Str(ddesc.clone().into()),
                    Attr::Tuple(vec![
                        Attr::Str(cname.0.into()),
                        Attr::Str(cname.1.into()),
                    ]),
                    Attr::Int(field.0 as i64),
                ];
                let mem = self.read(MEM, b);
                let node = self.g.pure("load", attrs, vec![vv, mem], false, &ddesc);
                self.put(dst.0, b, node);
            }
            Opcode::EnumIndex { dst, value } => {
                let ddesc = self.reg_desc[dst.0 as usize].clone();
                let vv = self.reg(value.0, b, false);
                self.guard(b, vv);
                let mem = self.read(MEM, b);
                let node = self.g.pure(
                    "load",
                    vec![Attr::Str("EnumIndex".into()), Attr::Str(ddesc.clone().into())],
                    vec![vv, mem],
                    false,
                    &ddesc,
                );
                self.put(dst.0, b, node);
            }
            Opcode::SetEnumField { value, field, src } => {
                let vv = self.reg(value.0, b, true);
                let sv = self.reg(src.0, b, false);
                if self.pending.contains_key(&vv) {
                    let key = PendingKey {
                        how: FieldHow::Enum(0),
                        name: PendingName::Int(field.0 as u32),
                    };
                    self.pending.get_mut(&vv).unwrap().fields.insert(key, sv);
                } else {
                    self.guard(b, vv);
                    self.effect(b, "SetEnumField", vec![Attr::Int(field.0 as i64)], vec![vv, sv]);
                }
            }
            Opcode::GetArray { dst, array, index }
            | Opcode::GetI8 { dst, bytes: array, index }
            | Opcode::GetI16 { dst, bytes: array, index }
            | Opcode::GetMem { dst, bytes: array, index } => {
                let ddesc = self.reg_desc[dst.0 as usize].clone();
                let av = self.reg(array.0, b, false);
                self.guard(b, av);
                let iv = self.reg(index.0, b, false);
                let mem = self.read(MEM, b);
                let node = self.g.pure(
                    "load",
                    vec![Attr::Str(name.into()), Attr::Str(ddesc.clone().into())],
                    vec![av, iv, mem],
                    false,
                    &ddesc,
                );
                self.put(dst.0, b, node);
            }
            Opcode::SetArray { array, index, src }
            | Opcode::SetI8 { bytes: array, index, src }
            | Opcode::SetI16 { bytes: array, index, src }
            | Opcode::SetMem { bytes: array, index, src } => {
                let av = self.reg(array.0, b, false);
                self.guard(b, av);
                let iv = self.reg(index.0, b, false);
                let sv = self.reg(src.0, b, false);
                self.effect(b, name, Vec::new(), vec![av, iv, sv]);
            }
            Opcode::ArraySize { dst, array } => {
                let ddesc = self.reg_desc[dst.0 as usize].clone();
                let av = self.reg(array.0, b, false);
                self.guard(b, av);
                let mem = self.read(MEM, b);
                let node = self.g.pure(
                    "load",
                    vec![Attr::Str("ArraySize".into()), Attr::Str(ddesc.clone().into())],
                    vec![av, mem],
                    false,
                    &ddesc,
                );
                self.put(dst.0, b, node);
            }
            Opcode::Ref { dst, src } => {
                let cell = self.cells[&src.0];
                self.addressed.insert(cell);
                let ddesc = self.reg_desc[dst.0 as usize].clone();
                let node = self.g.pure(
                    "ref",
                    vec![Attr::Int(cell as i64)],
                    Vec::new(),
                    true,
                    &ddesc,
                );
                self.put(dst.0, b, node);
            }
            Opcode::Unref { dst, src } => {
                let ddesc = self.reg_desc[dst.0 as usize].clone();
                let rv = self.reg(src.0, b, false);
                self.guard(b, rv);
                let rf = &self.g.nodes[self.g.find(rv) as usize];
                if rf.kind == "ref" {
                    let cell = rf.attrs[0].as_int().unwrap() as u32;
                    self.flush_cell(self.cell_reg[&cell], b);
                } else {
                    self.flush_cells(b, false);
                }
                let mem = self.read(MEM, b);
                let node = self.g.pure(
                    "load",
                    vec![Attr::Str("Unref".into()), Attr::Str(ddesc.clone().into())],
                    vec![rv, mem],
                    false,
                    &ddesc,
                );
                self.put(dst.0, b, node);
            }
            Opcode::Setref { dst, value } => {
                let rv = self.reg(dst.0, b, false);
                self.guard(b, rv);
                let vv = self.reg(value.0, b, false);
                self.effect(b, "Setref", Vec::new(), vec![rv, vv]);
            }
            Opcode::New { dst } => {
                let ddesc = self.reg_desc[dst.0 as usize].clone();
                let node = self.lazy("new", vec![Attr::Str(ddesc.clone().into())], &ddesc);
                self.put(dst.0, b, node);
            }
            Opcode::EnumAlloc { dst, construct } => {
                let ddesc = self.reg_desc[dst.0 as usize].clone();
                let cname = self.construct(dst.0, construct.0);
                let node = self.lazy("enumalloc", vec![Attr::Tuple(vec![Attr::Str(cname.0.into()), Attr::Str(cname.1.into())])], &ddesc);
                let arity = self.construct_arity(dst.0, construct.0);
                self.pending.get_mut(&node).unwrap().arity = arity;
                self.put(dst.0, b, node);
            }
            Opcode::MakeEnum { dst, construct, args } => {
                let ddesc = self.reg_desc[dst.0 as usize].clone();
                let cname = self.construct(dst.0, construct.0);
                let arg_nodes: Vec<u32> = args.iter().map(|r| self.reg(r.0, b, false)).collect();
                let node = self.lazy("enumalloc", vec![Attr::Tuple(vec![Attr::Str(cname.0.into()), Attr::Str(cname.1.into())])], &ddesc);
                {
                    let p = self.pending.get_mut(&node).unwrap();
                    p.arity = Some(arg_nodes.len());
                    for (i, &av) in arg_nodes.iter().enumerate() {
                        let key = PendingKey {
                            how: FieldHow::Enum(i as u32),
                            name: PendingName::Int(i as u32),
                        };
                        p.fields.insert(key, av);
                    }
                }
                self.put(dst.0, b, node);
            }
            Opcode::Call0 { dst, fun }
            | Opcode::Call1 { dst, fun, .. }
            | Opcode::Call2 { dst, fun, .. }
            | Opcode::Call3 { dst, fun, .. }
            | Opcode::Call4 { dst, fun, .. }
            | Opcode::CallN { dst, fun, .. } => {
                self.call_op(op, b, dst.0, *fun)?;
            }
            Opcode::CallMethod { dst, field, args } | Opcode::CallThis { dst, field, args } => {
                self.call_method_op(b, dst.0, *field, args, name == "CallThis")?;
            }
            Opcode::CallClosure { dst, fun, args } => {
                let ddesc = self.reg_desc[dst.0 as usize].clone();
                let fv = self.reg(fun.0, b, false);
                let arg_nodes: Vec<u32> = args.iter().map(|r| self.reg(r.0, b, false)).collect();
                let node = if let Some((target, bound)) = self.closure_target(fv, 0) {
                    let mut all = arg_nodes;
                    if let Some(obj) = bound {
                        all.insert(0, obj);
                    }
                    self.effect_full(b, "call", vec![target.clone()], all, false, &ddesc)
                } else {
                    self.guard(b, fv);
                    let mut all = vec![fv];
                    all.extend(arg_nodes);
                    self.effect_full(b, "callclosure", Vec::new(), all, false, &ddesc)
                };
                self.put(dst.0, b, node);
            }
            Opcode::StaticClosure { dst, fun } => {
                let ddesc = self.reg_desc[dst.0 as usize].clone();
                let callee = self.namer.function(self.code, fun.0);
                let node = self.g.pure(
                    "sclosure",
                    callee_attrs(&callee),
                    Vec::new(),
                    true,
                    &ddesc,
                );
                self.put(dst.0, b, node);
            }
            Opcode::InstanceClosure { dst, fun, obj } => {
                let ddesc = self.reg_desc[dst.0 as usize].clone();
                let callee = self.namer.function(self.code, fun.0);
                let ov = self.reg(obj.0, b, false);
                let node = self.g.pure(
                    "iclosure",
                    callee_attrs(&callee),
                    vec![ov],
                    true,
                    &ddesc,
                );
                self.put(dst.0, b, node);
            }
            Opcode::VirtualClosure { dst, obj, field } => {
                let ddesc = self.reg_desc[dst.0 as usize].clone();
                let obj_reg = obj.0;
                let ov = self.reg(obj.0, b, false);
                self.guard(b, ov);
                let method = self.namer.method(self.code, self.type_of(obj_reg), field.0 as i32);
                let odesc = self.reg_desc[obj_reg as usize].clone();
                let node = self.g.pure(
                    "vclosure",
                    vec![Attr::Str(method.into()), Attr::Str(odesc.into())],
                    vec![ov],
                    true,
                    &ddesc,
                );
                self.put(dst.0, b, node);
            }
            Opcode::NullCheck { reg } => {
                let rv = self.reg(reg.0, b, false);
                self.guard(b, rv);
            }
            Opcode::Assert => {
                self.effect(b, "assert", Vec::new(), Vec::new());
            }
            Opcode::Throw { .. } | Opcode::Rethrow { .. } | Opcode::Ret { .. }
            | Opcode::Trap { .. } | Opcode::EndTrap { .. } | Opcode::Switch { .. } => {
                return Err(Unsupported(format!("terminator {} inside a block", name)));
            }
            _ => return Err(Unsupported(format!("opcode {}", name))),
        }
        Ok(())
    }

    fn field_load(&mut self, b: u32, dst: u32, obj_reg: Option<u32>, field: hlbc::types::RefField, _this: bool) -> Result<(), Unsupported> {
        let ddesc = self.reg_desc[dst as usize].clone();
        let (oreg, ov) = match obj_reg {
            Some(r) => (r, self.reg(r, b, false)),
            None => (0, self.reg(0, b, false)),
        };
        if obj_reg.is_none() {
            // `this` of an instance method is never null.
        } else {
            self.guard(b, ov);
        }
        let oty = self.type_of(oreg);
        let fname = self.namer.field(self.code, oty, field.0);
        let odesc = self.reg_desc[oreg as usize].clone();
        let known = self.g.find(ov);
        // String length fast path.
        if fname == "length" && odesc == "obj:String" {
            if self.g.nodes[known as usize].kind == "str" {
                let text = self.g.nodes[known as usize].attrs[0]
                    .as_str()
                    .unwrap_or("")
                    .to_string();
                let len = text.encode_utf16().count() as i64;
                let node = self.g.pure(
                    "int",
                    vec![Attr::Str(ddesc.clone().into()), Attr::Int(len)],
                    Vec::new(),
                    false,
                    &ddesc,
                );
                self.put(dst, b, node);
                return Ok(());
            }
        }
        if fname == "length" && is_array_length_field(&odesc) {
            let mem = self.read(MEM, b);
            let node = self.g.pure(
                "load",
                vec![
                    Attr::Str("ArraySize".into()),
                    Attr::Str(ddesc.clone().into()),
                ],
                vec![ov, mem],
                false,
                &ddesc,
            );
            self.put(dst, b, node);
            return Ok(());
        }
        let mem = self.read(MEM, b);
        let node = self.g.pure(
            "load",
            vec![
                Attr::Str("Field".into()),
                Attr::Str(fname.into()),
                Attr::Str(odesc.into()),
                Attr::Str(ddesc.clone().into()),
            ],
            vec![ov, mem],
            false,
            &ddesc,
        );
        self.put(dst, b, node);
        Ok(())
    }

    fn field_store(&mut self, b: u32, obj_reg: Option<u32>, field: hlbc::types::RefField, src: u32, _this: bool) -> Result<(), Unsupported> {
        let (oreg, ov) = match obj_reg {
            Some(r) => (r, self.reg(r, b, true)),
            None => (0, self.reg(0, b, true)),
        };
        let of = self.g.find(ov);
        if !self.pending.contains_key(&of) {
            if obj_reg.is_some() {
                self.guard(b, ov);
            }
        }
        let oty = self.type_of(oreg);
        let fname = self.namer.field(self.code, oty, field.0);
        let odesc = self.reg_desc[oreg as usize].clone();
        let mut value = self.reg(src, b, false);
        if self.ignore_positions
            && (fname == "fileName" || fname == "lineNumber")
            && is_pos_infos(&odesc)
        {
            value = self.g.pure("position", Vec::new(), Vec::new(), false, "");
        }
        if self.pending.contains_key(&of) {
            let key = PendingKey {
                how: FieldHow::Field(fname.clone()),
                name: PendingName::Str(fname.clone()),
            };
            self.pending.get_mut(&of).unwrap().fields.insert(key, value);
        } else {
            self.effect(
                b,
                "SetField",
                vec![Attr::Str(fname.into()), Attr::Str(odesc.into())],
                vec![ov, value],
            );
        }
        Ok(())
    }

    // A join is a direct call only if all arms bind the same receiver and target.
    fn closure_target(&self, id: u32, depth: usize) -> Option<(&Attr, Option<u32>)> {
        if depth > 8 {
            return None;
        }
        let node = &self.g.nodes[self.g.find(id) as usize];
        match node.kind.as_str() {
            "sclosure" => Some((&node.attrs[0], None)),
            "iclosure" => Some((&node.attrs[0], Some(self.g.find(node.args[0])))),
            "phi" => {
                let (&first, rest) = node.args.split_first()?;
                let target = self.closure_target(first, depth + 1)?;
                rest.iter().all(|&a| self.closure_target(a, depth + 1) == Some(target)).then_some(target)
            }
            _ => None,
        }
    }

    fn call_op(&mut self, op: &Opcode, b: u32, dst: u32, fun: hlbc::types::RefFun) -> Result<(), Unsupported> {
        let ddesc = self.reg_desc[dst as usize].clone();
        let args = self.call_args(op, b);
        let callee = self.namer.function(self.code, fun.0);
        // OUT_ONLY natives: itos/ftos write length through a ref out-param.
        if is_out_only(&callee) && args.len() == 2 {
            let out = self.g.find(args[1]);
            if self.g.nodes[out as usize].kind == "ref" {
                if let Some(a) = self.g.nodes[out as usize].attrs.first() {
                    if let Some(cell) = a.as_int() {
                        let cell = cell as u32;
                        if let Some(&reg) = self.cell_reg.get(&cell) {
                            let shape = if callee.get(1).map(String::as_str) == Some("std.itos") {
                                "itos"
                            } else {
                                "ftos"
                            };
                            let number = args[0];
                            let cell_desc = self.reg_desc[reg as usize].clone();
                            let len_node = self.g.pure(
                                &format!("{}len", shape),
                                Vec::new(),
                                vec![number],
                                false,
                                &cell_desc,
                            );
                            self.cell_pending.insert(reg, len_node);
                            let text = self.g.pure(
                                shape,
                                Vec::new(),
                                vec![number],
                                true,
                                &ddesc,
                            );
                            self.put(dst, b, text);
                            return Ok(());
                        }
                    }
                }
            }
        }
        // $String.__alloc__ folding.
        if callee.first().map(String::as_str) == Some("fn")
            && callee.get(1).map(String::as_str) == Some("$String.__alloc__")
            && args.len() == 2
        {
            if let Some(text) = self.text_of(args[0], args[1], &ddesc) {
                self.put(dst, b, text);
                return Ok(());
            }
        }
        // $Std.string on a boxed int.
        if callee.first().map(String::as_str) == Some("fn")
            && callee.get(1).map(String::as_str) == Some("$Std.string")
            && args.len() == 1
        {
            if let Some(boxed) = self.boxed_int(args[0]) {
                let node = self.to_text(boxed, "int", &ddesc);
                self.put(dst, b, node);
                return Ok(());
            }
        }
        // $String.__add__ concatenation.
        if callee.first().map(String::as_str) == Some("fn")
            && callee.get(1).map(String::as_str) == Some("$String.__add__")
            && args.len() == 2
        {
            let node = self.concat(args[0], args[1], &ddesc);
            self.put(dst, b, node);
            return Ok(());
        }
        // hl.types.ArrayDyn.get_length.
        if callee.first().map(String::as_str) == Some("fn")
            && callee.get(1).map(String::as_str) == Some("hl.types.ArrayDyn.get_length")
            && args.len() == 1
        {
            // receiver type check: arg0's reg desc is ArrayDyn.
            let is_arraydyn = Self::call_arg_regs(op)
                .first()
                .map(|&r| {
                    let d = &self.reg_desc[r as usize];
                    d == "obj:hl.types.ArrayDyn" || d == "Null(obj:hl.types.ArrayDyn)"
                })
                .unwrap_or(false);
            if is_arraydyn {
                self.guard(b, args[0]);
                let mem = self.read(MEM, b);
                let node = self.g.pure(
                    "load",
                    vec![Attr::Str("ArraySize".into()), Attr::Str(ddesc.clone().into())],
                    vec![args[0], mem],
                    false,
                    &ddesc,
                );
                self.put(dst, b, node);
                return Ok(());
            }
        }
        let deferred = self.optional_arg_candidates(fun.0, &args);
        let node = self.effect_full(b, "call", callee_attrs(&callee), args, false, &ddesc);
        self.defer_optional_args(node, deferred);
        self.put(dst, b, node);
        Ok(())
    }

    fn call_method_op(&mut self, b: u32, dst: u32, field: hlbc::types::RefField, args_regs: &[hlbc::types::Reg], is_this: bool) -> Result<(), Unsupported> {
        let ddesc = self.reg_desc[dst as usize].clone();
        let mut args: Vec<u32> = args_regs.iter().map(|r| self.reg(r.0, b, false)).collect();
        if is_this {
            args.insert(0, self.reg(0, b, false));
        }
        let obj_reg = if is_this { 0 } else { args_regs[0].0 };
        if !is_this {
            self.guard(b, args[0]);
        }
        // Resolve the receiver type and every implementation *before* any
        // mutable call: `type_of` borrows `self`, and `method_impls` locates the
        // type by pointer identity inside `code.types`, so the `&Type` must stay
        // the one borrowed from the image (never a clone).
        let impls: Vec<usize> = {
            let oty = self.type_of(obj_reg);
            self.namer.method_impls(self.code, oty, field.0 as i32)
        };
        let mut default_maps: Vec<HashMap<usize, Option<(String, Vec<Attr>)>>> = Vec::new();
        for findex in &impls {
            default_maps.push(self.optional_defaults(*findex));
        }
        let merged = merge_optional_defaults(&default_maps);
        let deferred = self.optional_arg_candidates_with(&args, &merged);
        let oty = self.type_of(obj_reg);
        let direct = if impls.len() == 1 {
            self.namer.devirtualise(self.code, oty, field.0 as i32)
        } else {
            None
        };
        let node = if let Some(direct) = direct {
            self.effect_full(b, "call", callee_attrs(&direct), args, false, &ddesc)
        } else {
            let method = self.namer.method(self.code, oty, field.0 as i32);
            let odesc = self.reg_desc[obj_reg as usize].clone();
            self.effect_full(
                b,
                "callmethod",
                vec![Attr::Str(method.into()), Attr::Str(odesc.into())],
                args,
                false,
                &ddesc,
            )
        };
        self.defer_optional_args(node, deferred);
        self.put(dst, b, node);
        Ok(())
    }
}

/// The optional-argument defaults every candidate implementation agrees on:
/// a parameter position qualifies only when each map has the same default key
/// there. Used for virtual calls, where the receiver's dynamic type decides
/// which prologue actually runs; for a devirtualised call the impl list holds
/// a single function and this is just its defaults.
fn merge_optional_defaults(
    maps: &[HashMap<usize, Option<(String, Vec<Attr>)>>],
) -> HashMap<usize, Option<(String, Vec<Attr>)>> {
    let mut out: HashMap<usize, Option<(String, Vec<Attr>)>> = HashMap::new();
    if maps.is_empty() {
        return out;
    }
    let keys: HashSet<usize> = maps.iter().flat_map(|m| m.keys().copied()).collect();
    'outer: for k in keys {
        let Some(first) = maps[0].get(&k) else { continue };
        for m in &maps[1..] {
            if m.get(&k) != Some(first) {
                continue 'outer;
            }
        }
        out.insert(k, first.clone());
    }
    out
}

fn callee_attrs(callee: &[String]) -> Vec<Attr> {
    // crashlink attrs = the tuple (tag, payload...). We emit a Tuple attr to
    // preserve structure, OR a joined string. digest encodes Attr::Tuple
    // structurally; Python encodes the tuple structurally too. Use Tuple.
    vec![Attr::Tuple(
        callee.iter().map(|s| Attr::Str(s.clone().into())).collect(),
    )]
}

fn global_attrs(reference: &[String]) -> Vec<Attr> {
    vec![Attr::Tuple(
        reference.iter().map(|s| Attr::Str(s.clone().into())).collect(),
    )]
}

// ============================================================================
// driver
// ============================================================================

/// Blocks in an order where every block follows the predecessors that do not
/// reach it by a back edge, and a catch handler follows every block of the
/// region it protects. Port of crashlink `processing_order`.
fn processing_order(lifted: &Lifted, order: &[u32]) -> Result<Vec<u32>, Unsupported> {
    let position: HashMap<u32, usize> = order.iter().enumerate().map(|(i, &b)| (b, i)).collect();
    // edges: forward edges only, plus region -> handler edges.
    let mut edges: HashMap<u32, HashSet<u32>> = order.iter().map(|&b| (b, HashSet::new())).collect();
    for &b in order {
        for &s in &lifted.blocks[b as usize].term.succs {
            if position.get(&s).copied().unwrap_or(0) > position[&b] {
                edges.get_mut(&b).unwrap().insert(s);
            }
        }
    }
    for (trap_id, info) in &lifted.traps {
        let handler = lifted.blocks[*trap_id as usize].term.succs[1];
        for &member in &info.region {
            if member != handler {
                edges.get_mut(&member).unwrap().insert(handler);
            }
        }
    }
    let mut indegree: HashMap<u32, usize> = order.iter().map(|&b| (b, 0)).collect();
    for &b in order {
        for &s in edges.get(&b).unwrap() {
            *indegree.get_mut(&s).unwrap() += 1;
        }
    }
    let mut ready: Vec<u32> = order
        .iter()
        .copied()
        .filter(|b| indegree[b] == 0)
        .collect();
    ready.sort_by_key(|b| position[b]);
    let mut result = Vec::with_capacity(order.len());
    while !ready.is_empty() {
        // pop smallest position (ready kept sorted)
        let b = ready.remove(0);
        result.push(b);
        let mut succs: Vec<u32> = edges.get(&b).unwrap().iter().copied().collect();
        succs.sort_by_key(|s| position[s]);
        for s in succs {
            let d = indegree.get_mut(&s).unwrap();
            *d -= 1;
            if *d == 0 {
                // insert keeping sorted by position
                let pos = position[&s];
                let idx = ready.iter().position(|r| position[r] > pos).unwrap_or(ready.len());
                ready.insert(idx, s);
            }
        }
    }
    if result.len() != order.len() {
        return Err(Unsupported(
            "a catch handler entangled with the block it protects".into(),
        ));
    }
    Ok(result)
}

/// Build the value graph for `func` in `code`.
///
/// Port of crashlink `build`. `lifted` is the canonical CFG from
/// [`crate::lift::lift`]; `namer` supplies stable names; `strict` enables the
/// null-check guards (relaxed mode drops them); `ignore_positions` treats
/// `haxe.PosInfos` file/line as non-behavioural.
pub fn build(
    code: &Bytecode,
    func: &Function,
    lifted: Lifted,
    namer: &Namer,
    strict: bool,
    ignore_positions: bool,
) -> Result<Built, Unsupported> {
    let mut builder = Builder::new(code, func, lifted, namer, strict, ignore_positions)?;

    // Control-flow order first (immutable borrow of builder.lifted ends here).
    let order = crate::lift::rpo(&builder.lifted);
    builder.reducible = crate::lift::check_reducible(&builder.lifted, &order).is_ok();
    let proc_order = processing_order(&builder.lifted, &order)?;

    // Entry state: parameters, then the memory chain.
    let signature = code.get(func.t);
    let nparams = match signature {
        Type::Fun(f) | Type::Method(f) => f.args.len(),
        _ => 0,
    };
    for i in 0..nparams {
        let desc = builder.reg_desc[i].clone();
        let node = builder.g.pure(
            "param",
            vec![Attr::Int(i as i64), Attr::Str(desc.clone().into())],
            Vec::new(),
            false,
            &desc,
        );
        builder.write(Var::Reg(i as u32), START, node);
    }
    let entrymem = builder.g.pure("entrymem", Vec::new(), Vec::new(), false, "");
    builder.write(MEM, START, entrymem);
    // virtual start edge consumed
    if let Some(cnt) = builder.unprocessed_preds.get_mut(0) {
        *cnt = cnt.saturating_sub(1);
    }
    builder.facts_out.insert(START, HashSet::new());
    if builder.unprocessed_preds.get(0).copied().unwrap_or(0) == 0 {
        builder.seal(0);
    }
    for b in proc_order {
        builder.process(b)?;
    }
    builder.g.simplify_phis();
    builder.finish_optional_args();
    builder.normalise_dead_cells();
    builder.g.strip_nullchecks_from_pure();
    builder.merge_nullcheck_runs();
    builder.g.simplify_phis();
    let mut exit_mem = builder.exit_mem.into_iter().collect::<Option<Vec<_>>>()
        .ok_or_else(|| Unsupported("unprocessed block".into()))?;
    crate::sccp::canonicalise(
        &mut builder.g,
        &mut builder.lifted,
        &mut exit_mem,
        &mut builder.term_nodes,
    )?;

    // Materialise Built.
    let terms: Vec<TermView> = builder
        .lifted
        .blocks
        .iter()
        .map(|blk| TermView {
            kind: blk.term.kind.to_string(),
            pred: blk.term.pred.to_string(),
            succs: blk.term.succs.clone(),
        })
        .collect();
    let preds_view: Vec<Vec<u32>> = builder
        .lifted
        .preds
        .iter()
        .map(|p| p.clone())
        .collect();
    let unstable = namer.unstable.load(std::sync::atomic::Ordering::Relaxed);

    Ok(Built {
        graph: builder.g,
        lifted: builder.lifted,
        exit_mem,
        term_nodes: builder.term_nodes,
        unstable,
        terms,
        preds_view,
    })
}
