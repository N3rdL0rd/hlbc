//! Canonical behavioural digest of a lifted value graph.
//!
//! Port of `crashlink.equivalence.digest`. Computes a stable BLAKE2b-256 hex
//! digest over the canonical form of a function's value graph: phi colour
//! refinement (iterative, not recursive) followed by a structural hash of every
//! block terminator and memory chain. Equivalent functions digest identically
//! regardless of register allocation, jump layout, or constant-pool numbering.
//!
//! # Integration contract (INTEGRATE)
//!
//! This module is written against small view traits so it compiles before
//! `crate::build`/`crate::lift` land. `crate::build::Built` should implement
//! [`BuiltView`] and its `Graph`/`Node` should implement [`GraphView`]; node
//! attribute tuples should use [`Attr`]. `TermView` mirrors `lift::Term`'s
//! `kind`/`pred`/`succs` fields. See each trait's docs for the exact shape.

use std::collections::{HashMap, HashSet};

use blake2::digest::consts::U32;
use blake2::{Blake2b, Digest};
use hlbc::Str;

/// Kinds whose children are order-insensitive (Python `_DIGEST_COMMUTATIVE`).
const COMMUTATIVE: [&str; 5] = ["Add", "Mul", "And", "Or", "Xor"];

/// One element of a node's attribute tuple, mirroring the arbitrary objects
/// crashlink stores in `Node.attrs` (strings, ints, bools, floats, nested
/// tuples). `crate::build` should produce these so digest can canonicalise
/// them without knowing build's internal representation.
///
/// INTEGRATE: if `build.rs` defines its own attr type, either alias it to this
/// enum or map it in the `GraphView::attrs` implementation.
#[derive(Clone, Debug, PartialEq)]
pub enum Attr {
    /// A string (names, type descriptors, repr'd numbers, digests).
    Str(Str),
    /// An integer (constants, coefficients, indices).
    Int(i64),
    Bool(bool),
    /// A float. Canonicalised like Python `repr(float)`: NaN collapses to one
    /// value, `-0.0` stays distinct from `0.0`.
    Float(f64),
    /// A nested attribute tuple.
    Tuple(Vec<Attr>),
}

impl Attr {
    pub(crate) fn as_str(&self) -> Option<&str> {
        match self {
            Attr::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
    pub(crate) fn as_int(&self) -> Option<i64> {
        match self {
            Attr::Int(i) => Some(*i),
            _ => None,
        }
    }
    /// The `lin` node's coefficient tuple: `Attr::Tuple` of `Attr::Int`.
    pub(crate) fn as_int_tuple(&self) -> Option<&[Attr]> {
        match self {
            Attr::Tuple(v) => Some(v),
            _ => None,
        }
    }
}

/// Read-only view of the value graph a function was built into.
///
/// Implemented by `crate::build::Graph` (INTEGRATE). All ids are `u32` node
/// indices; `find` resolves alias/phi-forwarding to the canonical node.
pub trait GraphView {
    /// Resolve an aliased node id to its canonical target (crashlink
    /// `Graph.find`). Idempotent; canonical ids return themselves.
    fn find(&self, id: u32) -> u32;
    /// Kind token of a canonical node: `"phi"`, `"int"`, `"call"`, `"lin"`,
    /// `"catchmem"`, `"catchval"`, `"predbool"`, `"lazy"`, etc.
    fn kind(&self, id: u32) -> &str;
    /// The node's attribute tuple (canonical ids only — call [`Self::find`]
    /// first).
    fn attrs(&self, id: u32) -> &[Attr];
    /// Child node ids (unresolved; apply [`Self::find`] to each).
    fn args(&self, id: u32) -> &[u32];
    /// Type descriptor string, e.g. `"obj:hl.types.ArrayObj"` (phi colour
    /// input and `predbool` typing).
    fn ty(&self, id: u32) -> &str;
    /// Block index for `phi` nodes.
    fn block(&self, id: u32) -> u32;
}

/// Canonical view of one lifted block's terminator (what digest reads).
/// Mirrors `lift::Term`'s `kind`/`pred`/`succs`.
#[derive(Clone, Debug)]
pub struct TermView {
    /// `"ret"`, `"throw"`, `"rethrow"`, `"jump"`, `"cond"`, `"switch"`, `"trap"`.
    pub kind: String,
    /// Predicate token for `cond` blocks (`"eq"`, `"lt"`, ...), empty otherwise.
    pub pred: String,
    /// Successor block ids, canonically ordered.
    pub succs: Vec<u32>,
}

/// Read-only view of a built function: the graph plus the per-block data
/// digest records. Implemented by `crate::build::Built` (INTEGRATE).
pub trait BuiltView {
    fn graph(&self) -> &dyn GraphView;
    /// One [`TermView`] per lifted block, in canonical block order.
    fn terms(&self) -> &[TermView];
    /// `lifted.preds`: canonical predecessor ids per block (used by `render`).
    fn preds(&self) -> &[Vec<u32>];
    /// `built.exit_mem`: the memory-chain node at each block's exit.
    fn exit_mem(&self) -> &[u32];
    /// `built.term_nodes`: value-graph operands of each block's terminator.
    fn term_nodes(&self) -> &[Vec<u32>];
}

/// The function could not be canonicalised soundly. Never panics.
#[derive(Clone, Debug)]
pub struct Unsupported(pub String);

impl std::fmt::Display for Unsupported {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Unsupported {}

fn unsupported(msg: impl Into<String>) -> Unsupported {
    Unsupported(msg.into())
}

// ---------------------------------------------------------------------------
// canonical byte encoding + BLAKE2b-256
// ---------------------------------------------------------------------------

fn enc_u32(b: &mut Vec<u8>, v: u32) {
    b.extend_from_slice(&v.to_le_bytes());
}
fn enc_i64(b: &mut Vec<u8>, v: i64) {
    b.extend_from_slice(&v.to_le_bytes());
}
fn enc_str(b: &mut Vec<u8>, s: &str) {
    enc_u32(b, s.len() as u32);
    b.extend_from_slice(s.as_bytes());
}
fn enc_hash(b: &mut Vec<u8>, h: &[u8; 32]) {
    b.extend_from_slice(h);
}

fn enc_attr(b: &mut Vec<u8>, a: &Attr) {
    match a {
        Attr::Str(s) => {
            b.push(0);
            enc_str(b, s.as_str());
        }
        Attr::Int(i) => {
            b.push(1);
            enc_i64(b, *i);
        }
        Attr::Bool(v) => {
            b.push(2);
            b.push(*v as u8);
        }
        Attr::Float(f) => {
            b.push(3);
            // Canonicalise NaN (all NaN reprs are "nan" in Python) while keeping
            // -0.0 distinct from 0.0, matching repr(float).
            let bits = if f.is_nan() {
                f64::NAN.to_bits()
            } else {
                f.to_bits()
            };
            b.extend_from_slice(&bits.to_le_bytes());
        }
        Attr::Tuple(items) => {
            b.push(4);
            enc_u32(b, items.len() as u32);
            for it in items {
                enc_attr(b, it);
            }
        }
    }
}

fn enc_attrs(b: &mut Vec<u8>, attrs: &[Attr]) {
    enc_u32(b, attrs.len() as u32);
    for a in attrs {
        enc_attr(b, a);
    }
}

/// BLAKE2b-256 of `data`.
fn blake256(data: &[u8]) -> [u8; 32] {
    let mut h = Blake2b::<U32>::new();
    h.update(data);
    h.finalize().into()
}

fn hex32(h: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(64);
    for &byte in h.iter() {
        s.push(HEX[(byte >> 4) as usize] as char);
        s.push(HEX[(byte & 0xf) as usize] as char);
    }
    s
}

// ---------------------------------------------------------------------------
// digester: iterative post-order hash of one node
// ---------------------------------------------------------------------------

struct Digester<'a> {
    g: &'a dyn GraphView,
    colors: &'a HashMap<u32, [u8; 32]>,
    memo: HashMap<u32, [u8; 32]>,
}

impl<'a> Digester<'a> {
    fn node_hash(&self, kind: &str, attrs: &[Attr], children: &[[u8; 32]]) -> [u8; 32] {
        let mut b = Vec::with_capacity(64 + children.len() * 32);
        b.extend_from_slice(b"NODE");
        enc_str(&mut b, kind);
        enc_attrs(&mut b, attrs);
        enc_u32(&mut b, children.len() as u32);
        for c in children {
            enc_hash(&mut b, c);
        }
        blake256(&b)
    }

    /// Hash `root` (a node id, resolved internally). Iterative post-order so
    /// deep graphs cannot overflow the stack.
    fn run(&mut self, root: u32) -> Result<[u8; 32], Unsupported> {
        let g = self.g;
        let colors = self.colors;
        let root = g.find(root);
        let mut stack: Vec<(u32, bool)> = vec![(root, false)];
        let mut active: HashSet<u32> = HashSet::new();
        while let Some((node0, expanded)) = stack.pop() {
            let node = g.find(node0);
            if self.memo.contains_key(&node) {
                continue;
            }
            let kind = g.kind(node);
            if kind == "phi" {
                let c = *colors
                    .get(&node)
                    .ok_or_else(|| unsupported("phi without a colour"))?;
                self.memo.insert(node, c);
                continue;
            }
            if kind == "lazy" {
                return Err(unsupported("an object that was never emitted"));
            }
            if expanded {
                active.remove(&node);
                // Children digests, in argument order.
                let args = g.args(node);
                let mut children: Vec<[u8; 32]> = Vec::with_capacity(args.len());
                for &a in args {
                    let a = g.find(a);
                    match self.memo.get(&a) {
                        Some(&h) => children.push(h),
                        None => {
                            return Err(unsupported("unmemoised graph child"));
                        }
                    }
                }
                let attrs = g.attrs(node);
                let hash = if kind == "lin" {
                    // attrs = (desc, const, coeffs): terms are a set.
                    let desc = attrs
                        .first()
                        .and_then(Attr::as_str)
                        .ok_or_else(|| unsupported("malformed lin node"))?;
                    let konst = attrs
                        .get(1)
                        .and_then(Attr::as_int)
                        .ok_or_else(|| unsupported("malformed lin node"))?;
                    let coeff_attrs = attrs
                        .get(2)
                        .and_then(Attr::as_int_tuple)
                        .ok_or_else(|| unsupported("malformed lin node"))?;
                    if coeff_attrs.len() != children.len() {
                        return Err(unsupported("malformed lin node"));
                    }
                    let mut pairs: Vec<(i64, [u8; 32])> = coeff_attrs
                        .iter()
                        .map(|a| a.as_int().unwrap_or(0))
                        .zip(children.iter().copied())
                        .collect();
                    pairs.sort_by(|x, y| x.0.cmp(&y.0).then_with(|| x.1.cmp(&y.1)));
                    let mut b = Vec::with_capacity(96 + pairs.len() * 40);
                    b.extend_from_slice(b"LIN");
                    enc_str(&mut b, desc);
                    enc_i64(&mut b, konst);
                    enc_u32(&mut b, pairs.len() as u32);
                    for (c, h) in &pairs {
                        enc_i64(&mut b, *c);
                        enc_hash(&mut b, h);
                    }
                    blake256(&b)
                } else if kind == "catchmem" {
                    // One of these histories: dedup + sort.
                    children.sort();
                    children.dedup();
                    let mut b = Vec::with_capacity(32 + children.len() * 32);
                    b.extend_from_slice(b"CATCHMEM");
                    enc_u32(&mut b, children.len() as u32);
                    for c in &children {
                        enc_hash(&mut b, c);
                    }
                    blake256(&b)
                } else if kind == "catchval" {
                    // (history, value) pairs sorted by both.
                    if children.len() % 2 != 0 {
                        return Err(unsupported("malformed catchval node"));
                    }
                    let mut pairs: Vec<([u8; 32], [u8; 32])> = children
                        .chunks_exact(2)
                        .map(|p| (p[0], p[1]))
                        .collect();
                    pairs.sort();
                    let mut b = Vec::with_capacity(32 + pairs.len() * 64);
                    b.extend_from_slice(b"CATCHVAL");
                    enc_u32(&mut b, pairs.len() as u32);
                    for (m, v) in &pairs {
                        enc_hash(&mut b, m);
                        enc_hash(&mut b, v);
                    }
                    blake256(&b)
                } else if kind == "nullchecks" {
                    // args[0] is the memory chain; the merged null checks
                    // commute (each only throws the same null-access error),
                    // so their order is not behaviour.
                    if children.len() > 2 {
                        children[1..].sort();
                    }
                    self.node_hash(kind, attrs, &children)
                } else {
                    let is_eq_predbool = kind == "predbool"
                        && attrs.first().and_then(Attr::as_str) == Some("eq");
                    if is_eq_predbool || COMMUTATIVE.contains(&kind) {
                        children.sort();
                    }
                    self.node_hash(kind, attrs, &children)
                };
                self.memo.insert(node, hash);
                continue;
            }
            // Unexpanded visit.
            if active.contains(&node) {
                return Err(unsupported("a value defined in terms of itself"));
            }
            active.insert(node);
            stack.push((node, true));
            for &a in g.args(node) {
                let a = g.find(a);
                if !self.memo.contains_key(&a) {
                    stack.push((a, false));
                }
            }
        }
        self.memo
            .get(&root)
            .copied()
            .ok_or_else(|| unsupported("root was not hashed"))
    }
}

// ---------------------------------------------------------------------------
// phi colour refinement + digest
// ---------------------------------------------------------------------------

/// Compute the canonical behavioural digest of `built`.
///
/// `header` is an opaque canonical token describing the signature context
/// (version, strictness, position handling, and the function's type name);
/// it is hashed as the first record so different contexts never collide.
/// Returns the 64-char lowercase hex BLAKE2b-256 digest.
pub fn digest<B: BuiltView + ?Sized>(built: &B, header: &str) -> Result<String, Unsupported> {
    let g = built.graph();
    let terms = built.terms();
    let exit_mem = built.exit_mem();
    let term_nodes = built.term_nodes();
    if exit_mem.len() != terms.len() || term_nodes.len() != terms.len() {
        return Err(unsupported("built block data is inconsistent"));
    }

    // Roots: every block's exit memory and terminator operands.
    let mut roots: Vec<u32> = Vec::with_capacity(exit_mem.len() * 2);
    for &m in exit_mem {
        roots.push(m);
    }
    for nodes in term_nodes {
        roots.extend_from_slice(nodes);
    }

    // Collect every phi reachable from the roots (they alone take part in
    // colour refinement).
    let mut seen: HashSet<u32> = HashSet::new();
    let mut phis: Vec<u32> = Vec::new();
    let mut stack: Vec<u32> = roots.iter().map(|&r| g.find(r)).collect();
    while let Some(node) = stack.pop() {
        if !seen.insert(node) {
            continue;
        }
        if g.kind(node) == "phi" {
            phis.push(node);
        }
        for &a in g.args(node) {
            stack.push(g.find(a));
        }
    }
    phis.sort_unstable();

    // Initial colours: one per (block, type) pair.
    let mut colors: HashMap<u32, [u8; 32]> = HashMap::with_capacity(phis.len());
    for &p in &phis {
        let mut b = Vec::with_capacity(32);
        b.extend_from_slice(b"PHI0");
        enc_u32(&mut b, g.block(p));
        enc_str(&mut b, g.ty(p));
        colors.insert(p, blake256(&b));
    }
    let mut count = colors.values().collect::<HashSet<_>>().len();

    // Iterate colour refinement until the partition stops changing.
    loop {
        let mut d = Digester {
            g,
            colors: &colors,
            memo: HashMap::new(),
        };
        let mut fresh: HashMap<u32, [u8; 32]> = HashMap::with_capacity(phis.len());
        for &p in &phis {
            // new colour = H(old colour, digests of this phi's operands)
            let mut b = Vec::with_capacity(96 + g.args(p).len() * 32);
            b.extend_from_slice(b"PHI1");
            enc_hash(&mut b, &colors[&p]);
            let args = g.args(p);
            enc_u32(&mut b, args.len() as u32);
            for &a in args {
                let h = d.run(a)?;
                enc_hash(&mut b, &h);
            }
            fresh.insert(p, blake256(&b));
        }
        let fresh_count = fresh.values().collect::<HashSet<_>>().len();
        colors = fresh;
        if fresh_count == count {
            break;
        }
        count = fresh_count;
    }

    // Final pass: hash every block record.
    let mut d = Digester {
        g,
        colors: &colors,
        memo: HashMap::new(),
    };
    let mut records = Vec::with_capacity(256);
    records.extend_from_slice(b"RECORDS");
    enc_str(&mut records, header);
    for (b, term) in terms.iter().enumerate() {
        records.extend_from_slice(b"BLK");
        enc_u32(&mut records, b as u32);
        enc_str(&mut records, &term.kind);
        enc_str(&mut records, &term.pred);
        enc_u32(&mut records, term.succs.len() as u32);
        for &s in &term.succs {
            enc_u32(&mut records, s);
        }
        let ops = &term_nodes[b];
        let mut op_hashes: Vec<[u8; 32]> = Vec::with_capacity(ops.len());
        for &n in ops {
            op_hashes.push(d.run(n)?);
        }
        // `eq` predicates are symmetric: operand order is not behaviour.
        if term.pred == "eq" {
            op_hashes.sort();
        }
        enc_u32(&mut records, op_hashes.len() as u32);
        for h in &op_hashes {
            enc_hash(&mut records, h);
        }
        let exit = d.run(exit_mem[b])?;
        enc_hash(&mut records, &exit);
    }
    // Sorted set of final phi colours (dedup'd, order-independent).
    let mut phi_final: Vec<[u8; 32]> = Vec::with_capacity(phis.len());
    {
        // Recompute each phi's final colour exactly as the last refinement did.
        // We must use a digester bound to the FINAL colours; `d` already is.
        for &p in &phis {
            let mut b = Vec::with_capacity(96 + g.args(p).len() * 32);
            b.extend_from_slice(b"PHI1");
            enc_hash(&mut b, &colors[&p]);
            let args = g.args(p);
            enc_u32(&mut b, args.len() as u32);
            for &a in args {
                let h = d.run(a)?;
                enc_hash(&mut b, &h);
            }
            phi_final.push(blake256(&b));
        }
    }
    phi_final.sort();
    phi_final.dedup();
    records.extend_from_slice(b"PHIS");
    enc_u32(&mut records, phi_final.len() as u32);
    for h in &phi_final {
        enc_hash(&mut records, h);
    }
    Ok(hex32(&blake256(&records)))
}

// ---------------------------------------------------------------------------
// explain / render — readable canonical form for diffing
// ---------------------------------------------------------------------------

/// Python-`repr`-ish rendering of an attribute tuple, for `render`.
/// Slightly simplified: strings print bare (no quotes), matching crashlink's
/// `.replace("'", "")` quote-stripping.
fn fmt_attr(a: &Attr, out: &mut String) {
    match a {
        Attr::Str(s) => out.push_str(s.as_str()),
        Attr::Int(i) => out.push_str(&i.to_string()),
        Attr::Bool(v) => out.push_str(if *v { "True" } else { "False" }),
        Attr::Float(f) => {
            // Python repr(float): shortest round-trip with `.0` for integral
            // values. Rust `{:?}` matches for common cases.
            out.push_str(&format!("{:?}", f));
        }
        Attr::Tuple(items) => {
            out.push('(');
            for (i, it) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                fmt_attr(it, out);
            }
            if items.len() == 1 {
                out.push(',');
            }
            out.push(')');
        }
    }
}

fn fmt_attrs(attrs: &[Attr]) -> String {
    if attrs.is_empty() {
        return String::new();
    }
    let mut s = String::from("(");
    for (i, a) in attrs.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        fmt_attr(a, &mut s);
    }
    if attrs.len() == 1 {
        s.push(',');
    }
    s.push(')');
    s
}

/// Replace runs of >=32 lowercase hex chars with their first 6 chars, so the
/// long digests embedded in attributes don't swamp the diff output.
fn shorten_hex(s: &str) -> String {
    let is_hex = |c: char| c.is_ascii_hexdigit() && !c.is_ascii_uppercase();
    let mut out = String::with_capacity(s.len());
    let mut chars = s.char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        if is_hex(c) {
            // Measure the maximal run of lowercase-hex chars starting here.
            let start = i;
            let mut end = i + c.len_utf8();
            while let Some(&(j, c2)) = chars.peek() {
                if is_hex(c2) {
                    end = j + c2.len_utf8();
                    chars.next();
                } else {
                    break;
                }
            }
            if end - start >= 32 {
                out.push_str(&s[start..start + 6]);
            } else {
                out.push_str(&s[start..end]);
            }
        } else {
            out.push(c);
        }
    }
    out
}

const SIMPLE_KINDS: [&str; 9] = [
    "int", "str", "float", "null", "param", "global", "type", "entrymem", "excmem",
];
// NOTE: Python's list also has "exc" and "undef"; kept for parity.
const SIMPLE_KINDS2: [&str; 2] = ["exc", "undef"];

/// Render the canonical form of `built` as indented text, for diffing two
/// functions. `limit` bounds `show` recursion depth (crashlink `render`).
pub fn render<B: BuiltView + ?Sized>(built: &B, limit: usize) -> String {
    let g = built.graph();
    let terms = built.terms();
    let preds = built.preds();
    let exit_mem = built.exit_mem();
    let term_nodes = built.term_nodes();

    let mut lines: Vec<String> = Vec::new();
    for (b, term) in terms.iter().enumerate() {
        let mut names: HashMap<u32, String> = HashMap::new();

        // `show(node, depth)` — recursive but depth-capped by `limit`.
        fn show(
            g: &dyn GraphView,
            names: &mut HashMap<u32, String>,
            id: u32,
            depth: usize,
            limit: usize,
        ) -> String {
            let node = g.find(id);
            if let Some(n) = names.get(&node) {
                return n.clone();
            }
            let kind = g.kind(node);
            if kind == "phi" {
                return format!("phi[b{}:{}]", g.block(node), g.ty(node));
            }
            if SIMPLE_KINDS.contains(&kind) || SIMPLE_KINDS2.contains(&kind) {
                return format!("{}{}", kind, fmt_attrs(g.attrs(node)));
            }
            if depth > limit {
                return "...".to_string();
            }
            let inner = g
                .args(node)
                .iter()
                .map(|&a| show(g, names, a, depth + 1, limit))
                .collect::<Vec<_>>()
                .join(", ");
            format!("{}{}({})", kind, fmt_attrs(g.attrs(node)), inner)
        }

        // Walk the memory chain for this block.
        let mut chain: Vec<u32> = Vec::new();
        let mut node = g.find(exit_mem[b]);
        while !matches!(g.kind(node), "phi" | "entrymem" | "excmem") {
            chain.push(node);
            let args = g.args(node);
            if args.is_empty() {
                break;
            }
            node = g.find(args[0]);
        }
        chain.reverse();

        let preds_str = preds
            .get(b)
            .map(|p| {
                p.iter()
                    .map(|x| x.to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            })
            .unwrap_or_default();
        lines.push(format!("b{}: preds=[{}]", b, preds_str));
        for (i, &e) in chain.iter().enumerate() {
            names.insert(e, format!("@{}", i));
            let eargs = g.args(e);
            let argstr = eargs[1.min(eargs.len())..]
                .iter()
                .map(|&a| show(g, &mut names, a, 0, limit))
                .collect::<Vec<_>>()
                .join(", ");
            lines.push(format!(
                "    @{} = {}{}({})",
                i,
                g.kind(e),
                fmt_attrs(g.attrs(e)),
                argstr
            ));
        }
        let operands = term_nodes[b]
            .iter()
            .map(|&n| show(g, &mut names, n, 0, limit))
            .collect::<Vec<_>>()
            .join(", ");
        lines.push(format!(
            "    -> {} {} ({}) {:?}",
            term.kind, term.pred, operands, term.succs
        ));
    }
    shorten_hex(&lines.join("\n"))
}

/// Readable rendering of the canonical form a signature is computed from.
/// `type_index` is the namer's canonical name for the function's type
/// (crashlink `explain`'s `type:` header line).
pub fn explain<B: BuiltView + ?Sized>(built: &B, type_index: &str, depth: usize) -> String {
    format!("type: {}\n{}", type_index, render(built, depth))
}
