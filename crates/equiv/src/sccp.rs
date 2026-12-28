//! Propagate facts through SSA, then remove dead edges and their phi inputs.

use crate::build::{Graph, Node};
use crate::digest::Attr;
use crate::lift::{Lifted, Term, Unsupported};

const DEAD: usize = usize::MAX;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Const {
    Int(u32, i64),    // width and normalised value
    Float(bool, u64), // F32 flag and f64 bits (preserves the sign of zero)
    Null,
}

impl Const {
    fn float(single: bool, value: f64) -> Self {
        let value = if value.is_nan() {
            f64::NAN // Only IEEE predicates, not NaN payloads, consume this lattice.
        } else if single {
            f64::from(value as f32)
        } else {
            value
        };
        Self::Float(single, value.to_bits())
    }
}

fn width(desc: &str) -> Option<u32> {
    match desc {
        "Bool" => Some(1),
        "U8" => Some(8),
        "U16" => Some(16),
        "I32" => Some(32),
        "I64" => Some(64),
        _ => None,
    }
}

fn leaf(node: &Node) -> Option<Const> {
    match (node.kind.as_str(), node.attrs.as_slice()) {
        ("null", []) => Some(Const::Null),
        ("int", [Attr::Str(desc), Attr::Int(value)]) => {
            let w = width(desc.as_str())?;
            let value = match w {
                1 if matches!(*value, 0 | 1) => *value,
                8 => i64::from(*value as u8),
                16 => i64::from(*value as u16),
                32 => i64::from(*value as i32),
                64 => *value,
                _ => return None,
            };
            Some(Const::Int(w, value))
        }
        ("float", [Attr::Str(desc), value]) => {
            let single = match desc.as_str() {
                "F32" => true,
                "F64" => false,
                _ => return None,
            };
            let value = match value {
                Attr::Str(s) => s.as_str().parse().ok()?,
                Attr::Float(v) => *v,
                _ => return None,
            };
            Some(Const::float(single, value))
        }
        _ => None,
    }
}

#[derive(Clone, Copy, Default)]
struct Fact {
    value: Option<Const>,
    nonnull: bool,
}

fn pred(name: &str, operands: &[Fact]) -> Option<bool> {
    match (name, operands) {
        ("true", [a]) => match a.value? {
            Const::Int(_, x) => Some(x != 0),
            _ => None,
        },
        ("null", [a]) if a.value == Some(Const::Null) => Some(true),
        ("null", [a]) if a.nonnull => Some(false),
        ("eq", [a, b]) if a.value == Some(Const::Null) => {
            if b.value == Some(Const::Null) {
                Some(true)
            } else {
                b.nonnull.then_some(false)
            }
        }
        ("eq", [a, b]) if b.value == Some(Const::Null) => a.nonnull.then_some(false),
        ("eq" | "slt" | "ult" | "lt" | "lte", [a, b]) => match (a.value?, b.value?) {
            (Const::Int(w, x), Const::Int(v, y)) if w == v => match name {
                "eq" => Some(x == y),
                // The JIT uses signed CMP8/CMP16 for narrow signed comparisons;
                // the C backend can compare unsigned storage instead.
                "slt" if w >= 32 => Some(x < y),
                // hl2c's unsigned comparison casts to 32 bits, unlike the I64 JIT.
                "ult" if w <= 32 => {
                    let mask = u64::MAX >> (64 - w);
                    Some((x as u64 & mask) < (y as u64 & mask))
                }
                _ => None,
            },
            (Const::Float(p, x), Const::Float(q, y)) if p == q => {
                let (x, y) = (f64::from_bits(x), f64::from_bits(y));
                match name {
                    "eq" => Some(x == y),
                    "lt" => Some(x < y),
                    "lte" => Some(x <= y),
                    _ => None,
                }
            }
            _ => None,
        },
        _ => None,
    }
}

fn eval_int(name: &str, w: u32, x: i64, y: i64) -> Option<i64> {
    let value = match name {
        "Add" => x.wrapping_add(y),
        "Sub" => x.wrapping_sub(y),
        "Mul" => x.wrapping_mul(y),
        "And" => x & y,
        "Or" => x | y,
        "Xor" => x ^ y,
        "SDiv" | "SMod" if y == 0 => 0,
        "SDiv" => x.wrapping_div(y),
        "SMod" => x.wrapping_rem(y),
        // hl2c casts to 32-bit unsigned here, unlike the JIT's I64 operation.
        "UDiv" | "UMod" if w == 32 => {
            let (x, y) = (x as u32, y as u32);
            if y == 0 {
                0
            } else if name == "UDiv" {
                i64::from(x / y)
            } else {
                i64::from(x % y)
            }
        }
        "Shl" | "SShr" | "UShr" if (0..i64::from(w)).contains(&y) => match name {
            "Shl" => x.wrapping_shl(y as u32),
            "SShr" => x >> y,
            _ => ((x as u64 & (u64::MAX >> (64 - w))) >> y) as i64,
        },
        _ => return None,
    };
    Some(if w == 32 {
        i64::from(value as i32)
    } else {
        value
    })
}

fn eval_node(node: &Node, get: impl Fn(u32) -> Fact) -> Option<Const> {
    let name = node.kind.as_str();
    if name == "phi" {
        let (&first, rest) = node.args.split_first()?;
        let first = get(first).value?;
        return rest
            .iter()
            .all(|&a| get(a).value == Some(first))
            .then_some(first);
    }
    match (name, node.attrs.as_slice(), node.args.as_slice()) {
        ("Not", [], [x]) if node.ty == "Bool" => match get(*x).value? {
            Const::Int(1, x) => Some(Const::Int(1, i64::from(x == 0))),
            _ => None,
        },
        ("predbool", [Attr::Str(name), Attr::Bool(negated)], args) => {
            let mut operands = [Fact::default(); 2];
            let operands = operands.get_mut(..args.len())?;
            for (fact, &arg) in operands.iter_mut().zip(args) {
                *fact = get(arg);
            }
            pred(name.as_str(), operands).map(|v| Const::Int(1, i64::from(v != *negated)))
        }
        ("lin", [Attr::Str(desc), Attr::Int(base), Attr::Tuple(coeffs)], args)
            if coeffs.len() == args.len() =>
        {
            let w = width(desc.as_str())?;
            if w < 32 {
                return None;
            }
            let mut total = *base;
            for (coeff, &arg) in coeffs.iter().zip(args) {
                let Const::Int(aw, value) = get(arg).value? else {
                    return None;
                };
                if w != aw {
                    return None;
                }
                total = total.wrapping_add(coeff.as_int()?.wrapping_mul(value));
            }
            Some(Const::Int(
                w,
                if w == 32 {
                    i64::from(total as i32)
                } else {
                    total
                },
            ))
        }
        ("Neg", [Attr::Str(desc)], [x]) => match get(*x).value? {
            Const::Float(single, bits) if desc.as_str() == (if single { "F32" } else { "F64" }) => {
                let value = f64::from_bits(bits);
                // The JIT can use subtraction from +0 rather than a sign flip.
                (value != 0.0 && !value.is_nan()).then(|| Const::float(single, -value))
            }
            _ => None,
        },
        (name, [Attr::Str(desc)], [a, b]) => match (get(*a).value?, get(*b).value?) {
            (Const::Int(w, x), Const::Int(v, y))
                if w >= 32
                    && width(desc.as_str()) == Some(w)
                    && (w == v || (v >= 32 && matches!(name, "Shl" | "SShr" | "UShr"))) =>
            {
                eval_int(name, w, x, y).map(|r| Const::Int(w, r))
            }
            (Const::Float(p, x), Const::Float(q, y))
                if p == q && desc.as_str() == (if p { "F32" } else { "F64" }) =>
            {
                let (x, y) = (f64::from_bits(x), f64::from_bits(y));
                // Run at the actual operand precision (in particular for division).
                macro_rules! eval {
                    ($x:expr, $y:expr) => {{
                        let (x, y) = ($x, $y);
                        match name {
                            "Add" => x + y,
                            "Sub" => x - y,
                            "Mul" => x * y,
                            "SDiv" if y != 0.0 => x / y,
                            _ => return None,
                        }
                    }};
                }
                let result = if p {
                    f64::from(eval!(x as f32, y as f32))
                } else {
                    eval!(x, y)
                };
                (!result.is_nan()).then(|| Const::float(p, result))
            }
            _ => None,
        },
        _ => None,
    }
}

fn facts(g: &Graph) -> Vec<Fact> {
    let mut facts: Vec<_> = g
        .nodes
        .iter()
        .map(|node| Fact {
            value: leaf(node),
            nonnull: node.nonnull,
        })
        .collect();
    // A proof only grows from independent leaves. In particular a cyclic phi
    // can't assume itself constant or non-null to prove the same fact.
    loop {
        let mut changed = false;
        for (id, node) in g.nodes.iter().enumerate() {
            if g.find(id as u32) != id as u32 {
                continue;
            }
            let get = |a| facts[g.find(a) as usize];
            let value = facts[id].value.or_else(|| eval_node(node, get));
            let nonnull = facts[id].nonnull
                || (node.kind == "phi"
                    && !node.args.is_empty()
                    && node.args.iter().all(|&a| get(a).nonnull));
            changed |= value != facts[id].value || nonnull != facts[id].nonnull;
            facts[id] = Fact { value, nonnull };
        }
        if !changed {
            return facts;
        }
    }
}

fn decide(
    g: &Graph,
    facts: &[Fact],
    term: &Term,
    block: usize,
    count: usize,
    nodes: &[u32],
) -> Option<bool> {
    let mut result = None;
    let mut operands = [Fact::default(); 2];
    let operands = operands.get_mut(..nodes.len())?;
    for i in 0..count {
        for (fact, &id) in operands.iter_mut().zip(nodes) {
            let mut id = g.find(id);
            let node = &g.nodes[id as usize];
            if node.kind == "phi" && node.block as usize == block {
                id = g.find(*node.args.get(i)?);
            }
            *fact = facts[id as usize];
        }
        let taken = pred(term.pred, operands)? != term.negated;
        if result.is_some_and(|first| first != taken) {
            return None;
        }
        result = Some(taken);
    }
    result
}

fn simplify_phis(g: &mut Graph) {
    // Graph::simplify_phis also collapses cycles with a common non-phi leaf,
    // but equal incoming edges can select a *multi-valued* phi directly.
    for id in 0..g.nodes.len() as u32 {
        let node = &g.nodes[id as usize];
        if node.kind == "phi" && g.find(id) == id {
            if let Some((&first, rest)) = node.args.split_first() {
                let source = g.find(first);
                if source != id && rest.iter().all(|&arg| g.find(arg) == source) {
                    g.alias(id, source);
                }
            }
        }
    }
    g.simplify_phis();
}

fn rebuild(
    g: &mut Graph,
    lifted: &mut Lifted,
    exit_mem: &mut Vec<u32>,
    term_nodes: &mut Vec<Vec<u32>>,
    order: &[usize],
    mut new_id: Vec<usize>,
    origin: &[u32],
) -> Result<(), Unsupported> {
    let mut preds = vec![Vec::new(); order.len()];
    for (new, &old) in order.iter().enumerate() {
        for succ in &mut lifted.blocks[old].term.succs {
            let target = new_id[*succ as usize];
            *succ = target as u32;
            if preds[target].last() != Some(&(new as u32)) {
                preds[target].push(new as u32);
            }
        }
    }
    let mut slots = vec![None; order.len()];
    for node in &mut g.nodes {
        if node.kind != "phi" || node.block == u32::MAX {
            continue;
        }
        let old = node.block as usize;
        let new = new_id[old];
        if new == DEAD {
            node.block = u32::MAX;
            node.args.clear();
            continue;
        }
        node.block = new as u32;
        let entry = usize::from(old == 0);
        let old_preds = &lifted.preds[old];
        if node.args.len() != old_preds.len() + entry {
            return Err(Unsupported(
                "SCCP phi has inconsistent predecessor slots".into(),
            ));
        }
        if slots[new].is_none() {
            let mut indices = Vec::with_capacity(preds[new].len() + entry);
            if old == 0 {
                indices.push(0);
            }
            for &p in &preds[new] {
                let p = origin[order[p as usize]];
                let i = old_preds
                    .binary_search(&p)
                    .map_err(|_| Unsupported("SCCP edge has no original phi input".into()))?;
                indices.push(i + entry);
            }
            slots[new] = Some(indices);
        }
        let indices = slots[new].as_ref().unwrap();
        if !indices.iter().copied().eq(0..node.args.len()) {
            node.args = indices.iter().map(|&i| node.args[i]).collect();
        }
    }
    // Place all live entries in their canonical slots without cloning block ops.
    for i in 0..new_id.len() {
        while new_id[i] != DEAD && new_id[i] != i {
            let dest = new_id[i];
            lifted.blocks.swap(i, dest);
            exit_mem.swap(i, dest);
            term_nodes.swap(i, dest);
            new_id.swap(i, dest);
        }
    }
    lifted.blocks.truncate(order.len());
    exit_mem.truncate(order.len());
    term_nodes.truncate(order.len());
    lifted.preds = preds;
    Ok(())
}

pub(crate) fn canonicalise(
    g: &mut Graph,
    lifted: &mut Lifted,
    exit_mem: &mut Vec<u32>,
    term_nodes: &mut Vec<Vec<u32>>,
) -> Result<(), Unsupported> {
    if !lifted.traps.is_empty()
        || lifted
            .blocks
            .iter()
            .any(|b| b.ends_trap || b.term.kind == "trap")
    {
        return Ok(());
    }
    let n = lifted.blocks.len();
    if n == 0 || lifted.preds.len() != n || exit_mem.len() != n || term_nodes.len() != n {
        return Err(Unsupported("SCCP block data is inconsistent".into()));
    }
    simplify_phis(g);
    loop {
        let n = lifted.blocks.len();
        let eligible = |term: &Term| {
            term.kind == "cond" && term.succs.len() == 2 && term.succs[0] != term.succs[1]
        };
        let mut changed = false;
        if lifted.blocks.iter().any(|b| eligible(&b.term)) {
            let facts = facts(g);
            for (b, block) in lifted.blocks.iter_mut().enumerate() {
                let term = &mut block.term;
                if eligible(term) {
                    let count = lifted.preds[b].len() + usize::from(b == 0);
                    if let Some(taken) = decide(g, &facts, term, b, count, &term_nodes[b]) {
                        let target = term.succs[usize::from(!taken)];
                        term.kind = "jump";
                        term.regs.clear();
                        term.pred = "";
                        term.negated = false;
                        term.succs.truncate(1);
                        term.succs[0] = target;
                        term_nodes[b].clear();
                        changed = true;
                    }
                }
            }
        }
        let mut anchored = vec![false; n];
        for (id, node) in g.nodes.iter().enumerate() {
            if node.kind == "phi" && node.block != u32::MAX && g.find(id as u32) == id as u32 {
                anchored[node.block as usize] = true;
            }
        }
        let mut stack = vec![0];
        let mut order = Vec::with_capacity(n);
        let mut new_id = vec![DEAD; n];
        let mut origin: Vec<_> = (0..n as u32).collect();
        while let Some(b) = stack.pop() {
            if new_id[b] != DEAD {
                continue;
            }
            new_id[b] = order.len();
            order.push(b);
            // Forward only through a successor that already had one predecessor
            // before pruning. Newly single-entry joins need their phis rebuilt first.
            while lifted.blocks[b].term.kind == "jump" {
                let &[target] = lifted.blocks[b].term.succs.as_slice() else {
                    break;
                };
                let t = target as usize;
                if new_id[t] != DEAD
                    || lifted.preds[t].as_slice() != [origin[b]]
                    || !lifted.blocks[t].ops.is_empty()
                    || anchored[t]
                {
                    break;
                }
                // Even an empty block's terminator can materialise a value or
                // flush a write. Its exit memory must travel with the terminator.
                let (left, right) = lifted.blocks.split_at_mut(b.max(t));
                std::mem::swap(&mut left[b.min(t)].term, &mut right[0].term);
                term_nodes.swap(b, t);
                exit_mem[b] = exit_mem[t];
                origin[b] = target;
                changed = true;
            }
            stack.extend(
                lifted.blocks[b]
                    .term
                    .succs
                    .iter()
                    .rev()
                    .map(|&s| s as usize),
            );
        }
        if !changed && order.len() == n {
            return Ok(());
        }
        rebuild(g, lifted, exit_mem, term_nodes, &order, new_id, &origin)?;
        simplify_phis(g);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build::Var;
    use crate::lift::Block;

    fn block(kind: &'static str, pred: &'static str, succs: &[u32]) -> Block {
        Block {
            start: 0,
            ops: Vec::new(),
            term: Term {
                kind,
                regs: Vec::new(),
                pred,
                negated: false,
                succs: succs.to_vec(),
            },
            ends_trap: false,
        }
    }

    fn cfg(blocks: Vec<Block>, preds: Vec<Vec<u32>>) -> Lifted {
        Lifted {
            blocks,
            preds,
            traps: Default::default(),
        }
    }

    fn int(g: &mut Graph, value: i64) -> u32 {
        g.pure(
            "int",
            vec![Attr::Str("I32".into()), Attr::Int(value)],
            Vec::new(),
            false,
            "I32",
        )
    }

    #[test]
    fn forwarded_branch_rethreads_both_live_phi_inputs_and_retains_effects() {
        let mut g = Graph::new();
        let memory = g.effect("entrymem", vec![], vec![], false, "");
        let effect = g.effect("call", vec![], vec![memory], false, "");
        let param = g.pure("param", vec![], vec![], false, "Dyn");
        let null = g.pure("null", vec![], vec![], false, "");
        let zero = int(&mut g, 0);
        let a = int(&mut g, 9);
        let b = int(&mut g, 10);
        let dead = int(&mut g, 11);
        let phi = g.phi(4, Var::Reg(0), "I32");
        g.nodes[phi as usize].args = vec![dead, a, b];
        let mut lifted = cfg(
            vec![
                block("cond", "true", &[1, 2]),
                block("jump", "", &[4]),
                block("cond", "effect:JEq", &[4, 3]),
                block("jump", "", &[4]),
                block("ret", "", &[]),
            ],
            vec![vec![], vec![0], vec![0], vec![2], vec![1, 2, 3]],
        );
        let mut exit = vec![memory, memory, effect, effect, effect];
        let mut terms = vec![vec![zero], vec![], vec![param, null], vec![], vec![phi]];

        canonicalise(&mut g, &mut lifted, &mut exit, &mut terms).unwrap();
        assert_eq!(lifted.blocks[0].term.succs, [1, 2]);
        assert_eq!(lifted.preds[1], [0, 2]);
        assert_eq!(lifted.blocks[0].term.pred, "effect:JEq");
        assert_eq!(terms, [vec![param, null], vec![phi], vec![]]);
        assert_eq!(g.nodes[phi as usize].args, [a, b]);
        assert_eq!(exit[0], effect);
        canonicalise(&mut g, &mut lifted, &mut exit, &mut terms).unwrap();
        assert_eq!(g.nodes[phi as usize].args, [a, b]);
    }

    #[test]
    fn entry_phi_includes_initial_edge_even_when_backedge_always_takes_branch() {
        let mut g = Graph::new();
        let mem = g.effect("entrymem", vec![], vec![], false, "");
        let zero = int(&mut g, 0);
        let one = int(&mut g, 1);
        let phi = g.phi(0, Var::Reg(0), "I32");
        g.nodes[phi as usize].args = vec![zero, one];
        let mut lifted = cfg(
            vec![
                block("cond", "true", &[1, 2]),
                block("jump", "", &[0]),
                block("ret", "", &[]),
            ],
            vec![vec![1], vec![0], vec![0]],
        );
        let mut exit = vec![mem; 3];
        let mut terms = vec![vec![phi], vec![], vec![zero]];
        canonicalise(&mut g, &mut lifted, &mut exit, &mut terms).unwrap();
        assert_eq!(lifted.blocks[0].term.succs, [1, 2]);
        assert_eq!(g.nodes[phi as usize].args, [zero, one]);
    }

    #[test]
    fn numeric_predicates_do_not_treat_unsigned_storage_as_signed() {
        let a = Fact {
            value: Some(Const::Int(8, 255)),
            nonnull: false,
        };
        let b = Fact {
            value: Some(Const::Int(8, 1)),
            nonnull: false,
        };
        assert_eq!(pred("slt", &[a, b]), None);
        assert_eq!(pred("ult", &[a, b]), Some(false));
        let a = Fact {
            value: Some(Const::Int(64, 1 << 32)),
            nonnull: false,
        };
        let b = Fact {
            value: Some(Const::Int(64, 1)),
            nonnull: false,
        };
        assert_eq!(pred("ult", &[a, b]), None);
        let a = Fact {
            value: Some(Const::float(true, 16_777_216.0)),
            nonnull: false,
        };
        let b = Fact {
            value: Some(Const::float(true, 16_777_217.0)),
            nonnull: false,
        };
        assert_eq!(pred("eq", &[a, b]), Some(true));
        let nan = Fact {
            value: Some(Const::float(true, f64::NAN)),
            nonnull: false,
        };
        assert_eq!(pred("eq", &[nan, nan]), Some(false));
        assert!(Const::float(true, -0.0) != Const::float(true, 0.0));
    }
}
