//! String-related optimizer passes, ported from crashlink's
//! `decomp/opt/strings.py`:
//!
//! * [`global_string_optimizer`] — `IRGlobalStringOptimizer`
//! * [`string_int_concat_optimizer`] — `IRStringIntConcatOptimizer`
//! * [`string_alloc_optimizer`] — `IRStringAllocOptimizer`
//! * [`string_alloc_inliner`] — `IRStringAllocInliner`
//! * [`trace_optimizer`] — `IRTraceOptimizer`
//! * [`string_concat_folder`] — `IRStringConcatFolder`
//!
//! Pipeline positions (see the `// slot:` comments in [`crate::opt::pipeline`]):
//! the first two sit in the top condition group after `ChainAssignFolder`,
//! the alloc pair after the first `TempAssignmentInliner` pair, the concat
//! folder near the late string slot, and the trace optimizer in the trace
//! slot before `AnonObjectLiteralOptimizer`.

use std::collections::{HashMap, HashSet};

use hlbc::types::{RefFun, RefGlobal, RefType, Type};
use hlbc::opcodes::Opcode;
use hlbc::{Bytecode, Resolve};

use super::util::*;
use super::PassCtx;
use crate::ir::*;

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

/// `code.const_str(g)`: the value of an initialized global constant `String`.
fn global_str_value(code: &Bytecode, global: RefGlobal) -> Option<Box<str>> {
    let idx = *code.globals_initializers.get(&global)?;
    let def = code.constants.as_ref()?.get(idx)?;
    let obj = code[def.global].as_obj(code)?;
    if &*obj.name(code) != "String" || obj.fields.len() != 2 {
        return None;
    }
    let field = obj.fields.first()?;
    if !matches!(code[field.t], Type::Bytes) {
        return None;
    }
    let v = *def.fields.first()?;
    code.strings.get(v).map(|s| s.to_string().into_boxed_str())
}

/// `partial_func_name` of a `Const::Fun` target expression.
fn fun_const(ir: &Ir, e: ExprId) -> Option<RefFun> {
    match ir[e] {
        Expr::Const {
            value: Const::Fun(f),
        } => Some(f),
        _ => None,
    }
}

/// Source file of `f` (first debug entry), like crashlink's `resolve_file`.
fn func_file(code: &Bytecode, f: &hlbc::types::Function) -> Option<String> {
    let (file, _) = f.debug_info.as_ref()?.first()?;
    code.debug_file(*file).map(|s| s.to_string().replace('\\', "/"))
}

/// Merge the provenance of `from` onto `to`, keeping the lowest source op.
fn adopt_stmt(ir: &mut Ir, to: StmtId, from: &[StmtId]) {
    let mut best = ir.stmt_src_op(to);
    for &f in from {
        if let Some(op) = ir.stmt_src_op(f) {
            best = Some(best.map_or(op, |b| b.min(op)));
        }
    }
    if let Some(op) = best {
        ir.set_stmt_src_op(to, op);
    }
}

/// `IRLocal.__eq__`: same name and same resolved type.
fn local_eq(ir: &Ir, a: LocalId, b: LocalId) -> bool {
    ir[a].name == ir[b].name && ir[a].ty == ir[b].ty
}

/// `_expr_contains_local`: whether `e`'s tree reads a local equal to `local`
/// (`==` semantics: name and type).
fn expr_contains_local(ir: &Ir, e: ExprId, local: LocalId) -> bool {
    let mut seen: HashSet<u64> = HashSet::new();
    let mut stack = vec![e];
    while let Some(x) = stack.pop() {
        if !seen.insert((x.0 as u64) << 1 | 1) {
            continue;
        }
        if let Expr::Local { local: l } = ir[x] {
            if local_eq(ir, l, local) {
                return true;
            }
            continue;
        }
        let mut i = 0;
        while let Some(c) = expr_child(&ir[x], i) {
            stack.push(c);
            i += 1;
        }
    }
    false
}

/// `_reads_local` for statements: whether `s` or anything nested reads
/// `local` (`==` semantics). Writing the local is not a read; reading
/// through it (field/element store) is.
fn stmt_reads_local_eq(ir: &Ir, s: StmtId, local: LocalId) -> bool {
    match &ir[s] {
        Stmt::Assign { target, value } => {
            if expr_contains_local(ir, *value, local) {
                return true;
            }
            if as_local(ir, *target).is_some() {
                return false;
            }
            expr_contains_local(ir, *target, local)
        }
        _ => {
            // Recurse over every child statement and expression.
            let (children, _) = stmt_children(ir, s);
            for c in children {
                match c {
                    Node::Stmt(cs) => {
                        if stmt_reads_local_eq(ir, cs, local) {
                            return true;
                        }
                    }
                    Node::Expr(ce) => {
                        if expr_contains_local(ir, ce, local) {
                            return true;
                        }
                    }
                    Node::Local(l) => {
                        if local_eq(ir, l, local) {
                            return true;
                        }
                    }
                }
            }
            false
        }
    }
}

// ---------------------------------------------------------------------------
// IRGlobalStringOptimizer
// ---------------------------------------------------------------------------

/// Turn every `GetGlobal` constant-object read that resolves to a `String`
/// into `Const::GlobalStr` (`IRGlobalStringOptimizer`). Pipeline slot: top
/// condition group, right after `ChainAssignFolder`.
pub fn global_string_optimizer(ctx: &mut PassCtx) -> bool {
    let mut changed = false;
    let globals: Vec<(ExprId, RefGlobal)> = ctx
        .ir
        .exprs
        .iter()
        .enumerate()
        .filter_map(|(i, e)| match e {
            Expr::Const {
                value: Const::GlobalObj(g),
            } => Some((ExprId(i as u32), *g)),
            _ => None,
        })
        .collect();
    for (e, g) in globals {
        if let Some(s) = global_str_value(ctx.code, g) {
            ctx.ir.exprs[e.0 as usize] = Expr::Const {
                value: Const::GlobalStr(s),
            };
            changed = true;
        }
    }
    changed
}

/// Gate: any `GetGlobal` constant-object read.
pub fn global_string_optimizer_gate(ctx: &PassCtx) -> bool {
    ctx.ir
        .exprs
        .iter()
        .any(|e| matches!(e, Expr::Const { value: Const::GlobalObj(_) }))
}

// ---------------------------------------------------------------------------
// Mention index + scoped lifetime
//
// Ports of crashlink's `IRMentionIndex` and `_ScopedLocalLifetime`
// (decomp/opt/inliner.py), needed by `IRStringIntConcatOptimizer`.
// ---------------------------------------------------------------------------

/// A node in the mention-index traversal.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Node {
    Stmt(StmtId),
    Expr(ExprId),
    /// A bare local mention (loop element, catch binding, enum pattern
    /// binding) — recorded as a read, owning no subtree.
    Local(LocalId),
}

impl Node {
    /// Arena-disambiguated key: the three id spaces are disjoint.
    fn key(self) -> u64 {
        match self {
            Node::Stmt(s) => (s.0 as u64) << 32,
            Node::Expr(e) => ((e.0 as u64) << 32) | 1,
            Node::Local(l) => ((l.0 as u64) << 32) | 2,
        }
    }
}

/// Children of a statement in mention order, plus `(local, is_read)` events
/// recorded before them (loop elements and catch bindings are plain `IRLocal`
/// children in crashlink — reads; an assign-to-local target is the special
/// write case).
fn stmt_children(ir: &Ir, s: StmtId) -> (Vec<Node>, Vec<(LocalId, bool)>) {
    let mut children = Vec::new();
    let mut events = Vec::new();
    match &ir[s] {
        Stmt::Block(list) => children.extend(list.iter().map(|&c| Node::Stmt(c))),
        Stmt::Assign { target, value } => {
            if let Some(l) = as_local(ir, *target) {
                events.push((l, false));
                children.push(Node::Expr(*value));
            } else {
                children.push(Node::Expr(*target));
                children.push(Node::Expr(*value));
            }
        }
        Stmt::Conditional {
            cond,
            then_blk,
            else_blk,
        } => {
            children.push(Node::Expr(*cond));
            children.push(Node::Stmt(*then_blk));
            children.push(Node::Stmt(*else_blk));
        }
        Stmt::While { cond, body, .. } => {
            children.push(Node::Expr(*cond));
            children.push(Node::Stmt(*body));
        }
        Stmt::PrimitiveLoop { cond, body } => {
            children.push(Node::Stmt(*cond));
            children.push(Node::Stmt(*body));
        }
        Stmt::ForEach { elem, array, body, .. } => {
            events.push((*elem, true));
            children.push(Node::Expr(*array));
            children.push(Node::Stmt(*body));
        }
        Stmt::IntRange {
            elem, start, end, body, ..
        } => {
            events.push((*elem, true));
            children.push(Node::Expr(*start));
            children.push(Node::Expr(*end));
            children.push(Node::Stmt(*body));
        }
        Stmt::Return { value } => {
            if let Some(v) = value {
                children.push(Node::Expr(*v));
            }
        }
        Stmt::Throw { value } => children.push(Node::Expr(*value)),
        Stmt::Trace {
            msg, extra_args, ..
        } => {
            children.push(Node::Expr(*msg));
            children.extend(extra_args.iter().map(|&e| Node::Expr(e)));
        }
        Stmt::TryCatch {
            try_blk,
            catch_local,
            catch_blk,
            extra_catches,
            ..
        } => {
            // crashlink inserts the main catch local at the front as a plain
            // (read) mention; extra catch locals are not children at all.
            if let Some(l) = catch_local {
                events.push((*l, true));
            }
            children.push(Node::Stmt(*try_blk));
            children.push(Node::Stmt(*catch_blk));
            children.extend(extra_catches.iter().map(|(_, b)| Node::Stmt(*b)));
        }
        Stmt::Switch {
            value,
            cases,
            default,
            enum_patterns,
            ..
        } => {
            // crashlink order: value, default, case bodies, enum patterns.
            children.push(Node::Expr(*value));
            children.push(Node::Stmt(*default));
            for (_, blk) in cases {
                children.push(Node::Stmt(*blk));
            }
            for (_, pat) in enum_patterns {
                collect_pattern_locals(pat, &mut children);
            }
        }
        Stmt::RefSet { reference, value } => {
            children.push(Node::Expr(*reference));
            children.push(Node::Expr(*value));
        }
        Stmt::Expr { expr } => children.push(Node::Expr(*expr)),
        Stmt::Break
        | Stmt::Continue { .. }
        | Stmt::NativeStub { .. }
        | Stmt::Unlifted { .. } => {}
    }
    (children, events)
}

/// Binding locals of an enum pattern, depth-first (crashlink's pattern
/// children are its slot values: locals, nested patterns, literals).
fn collect_pattern_locals(pat: &EnumPattern, out: &mut Vec<Node>) {
    for (_, slot) in &pat.slots {
        match slot {
            EnumPatternSlot::Local(l) => out.push(Node::Local(*l)),
            EnumPatternSlot::Literal(_) => {}
            EnumPatternSlot::Pattern(p) => collect_pattern_locals(p, out),
        }
    }
}

/// Child expressions of an expression node.
fn expr_children(ir: &Ir, e: ExprId) -> Vec<ExprId> {
    let mut out = Vec::new();
    let mut i = 0;
    while let Some(c) = expr_child(&ir[e], i) {
        out.push(c);
        i += 1;
    }
    out
}

/// Every mention of a local in evaluation order, plus per-node mention
/// spans. `unreliable` marks trees the index cannot describe (shared blocks,
/// unlifted opcodes).
struct MentionIndex {
    /// node key -> (enter tick, exit tick, first mention, end of mentions)
    nodes: HashMap<u64, (u32, u32, usize, usize)>,
    /// block stmt key -> first mention position of each of its statements
    starts: HashMap<u64, Vec<usize>>,
    mentions: Vec<LocalId>,
    is_read: Vec<bool>,
    by_name: HashMap<Box<str>, Vec<usize>>,
    by_reg: HashMap<u32, Vec<usize>>,
    reads_by_name: HashMap<Box<str>, Vec<usize>>,
    reads_by_reg: HashMap<u32, Vec<usize>>,
    writes_by_name: HashMap<Box<str>, Vec<usize>>,
    writes_by_reg: HashMap<u32, Vec<usize>>,
    unreliable: bool,
}

enum Frame {
    Stmt {
        id: StmtId,
        children: Vec<Node>,
        cursor: usize,
        entered: u32,
        first: usize,
        starts: Option<Vec<usize>>,
    },
    Expr {
        id: ExprId,
        children: Vec<ExprId>,
        cursor: usize,
        entered: u32,
        first: usize,
    },
}

impl MentionIndex {
    /// Build the index, skipping the given statement/expression subtrees.
    fn build(ir: &Ir, skipped_stmts: &HashSet<StmtId>, skipped_exprs: &HashSet<ExprId>) -> Self {
        let mut idx = MentionIndex {
            nodes: HashMap::new(),
            starts: HashMap::new(),
            mentions: Vec::new(),
            is_read: Vec::new(),
            by_name: HashMap::new(),
            by_reg: HashMap::new(),
            reads_by_name: HashMap::new(),
            reads_by_reg: HashMap::new(),
            writes_by_name: HashMap::new(),
            writes_by_reg: HashMap::new(),
            unreliable: false,
        };
        let mut tick: u32 = 0;
        let mut stack: Vec<Frame> = Vec::new();

        enum Next {
            Child(Node),
            PopStmt {
                id: StmtId,
                entered: u32,
                first: usize,
                starts: Option<Vec<usize>>,
            },
            PopExpr {
                id: ExprId,
                entered: u32,
                first: usize,
            },
        }

        fn enter_stmt(
            ir: &Ir,
            idx: &mut MentionIndex,
            stack: &mut Vec<Frame>,
            tick: &mut u32,
            id: StmtId,
            skipped: &HashSet<StmtId>,
        ) {
            if skipped.contains(&id) {
                return;
            }
            // Only a *block* re-entered after being indexed marks the tree
            // unreliable (crashlink checks `isinstance(node, IRBlock)`); other
            // shared nodes are simply traversed again.
            if matches!(ir[id], Stmt::Block(_)) && idx.nodes.contains_key(&Node::Stmt(id).key()) {
                idx.unreliable = true;
                return;
            }
            let entered = *tick;
            *tick += 1;
            let first = idx.mentions.len();
            if matches!(ir[id], Stmt::Unlifted { .. }) {
                idx.unreliable = true;
            }
            let (children, events) = stmt_children(ir, id);
            for (l, read) in events {
                idx.record(ir, l, read);
            }
            let is_block = matches!(ir[id], Stmt::Block(_));
            stack.push(Frame::Stmt {
                id,
                children,
                cursor: 0,
                entered,
                first,
                starts: is_block.then(Vec::new),
            });
        }

        fn enter_expr(
            ir: &Ir,
            idx: &mut MentionIndex,
            stack: &mut Vec<Frame>,
            tick: &mut u32,
            id: ExprId,
            skipped: &HashSet<ExprId>,
        ) {
            if skipped.contains(&id) {
                return;
            }
            if let Expr::Local { local } = ir[id] {
                idx.record(ir, local, true);
                return;
            }
            let entered = *tick;
            *tick += 1;
            let first = idx.mentions.len();
            if matches!(ir[id], Expr::Unlifted { .. }) {
                idx.unreliable = true;
            }
            let children = expr_children(ir, id);
            stack.push(Frame::Expr {
                id,
                children,
                cursor: 0,
                entered,
                first,
            });
        }

        fn enter_node(
            ir: &Ir,
            idx: &mut MentionIndex,
            stack: &mut Vec<Frame>,
            tick: &mut u32,
            node: Node,
            skipped_stmts: &HashSet<StmtId>,
            skipped_exprs: &HashSet<ExprId>,
        ) {
            match node {
                Node::Stmt(s) => enter_stmt(ir, idx, stack, tick, s, skipped_stmts),
                Node::Expr(e) => enter_expr(ir, idx, stack, tick, e, skipped_exprs),
                Node::Local(l) => idx.record(ir, l, true),
            }
        }

        enter_stmt(ir, &mut idx, &mut stack, &mut tick, ir.root, skipped_stmts);

        loop {
            let next = {
                let Some(frame) = stack.last_mut() else {
                    break;
                };
                match frame {
                    Frame::Stmt {
                        id,
                        children,
                        cursor,
                        entered,
                        first,
                        starts,
                    } => {
                        if *cursor < children.len() {
                            let child = children[*cursor];
                            *cursor += 1;
                            if let Some(st) = starts {
                                st.push(idx.mentions.len());
                            }
                            Next::Child(child)
                        } else {
                            Next::PopStmt {
                                id: *id,
                                entered: *entered,
                                first: *first,
                                starts: starts.take(),
                            }
                        }
                    }
                    Frame::Expr {
                        id,
                        children,
                        cursor,
                        entered,
                        first,
                    } => {
                        if *cursor < children.len() {
                            let c = children[*cursor];
                            *cursor += 1;
                            Next::Child(Node::Expr(c))
                        } else {
                            Next::PopExpr {
                                id: *id,
                                entered: *entered,
                                first: *first,
                            }
                        }
                    }
                }
            };
            match next {
                Next::Child(node) => {
                    enter_node(
                        ir,
                        &mut idx,
                        &mut stack,
                        &mut tick,
                        node,
                        skipped_stmts,
                        skipped_exprs,
                    );
                }
                Next::PopStmt {
                    id,
                    entered,
                    first,
                    starts,
                } => {
                    let end = idx.mentions.len();
                    idx.nodes
                        .insert(Node::Stmt(id).key(), (entered, tick, first, end));
                    if let Some(st) = starts {
                        idx.starts.insert(Node::Stmt(id).key(), st);
                    }
                    stack.pop();
                }
                Next::PopExpr {
                    id,
                    entered,
                    first,
                } => {
                    let end = idx.mentions.len();
                    idx.nodes
                        .insert(Node::Expr(id).key(), (entered, tick, first, end));
                    stack.pop();
                }
            }
        }
        idx
    }

    fn record(&mut self, ir: &Ir, local: LocalId, read: bool) {
        let pos = self.mentions.len();
        self.mentions.push(local);
        self.is_read.push(read);
        let name = ir[local].name.clone();
        let reg = ir[local].reg;
        self.by_name.entry(name.clone()).or_default().push(pos);
        if read {
            self.reads_by_name.entry(name).or_default().push(pos);
        } else {
            self.writes_by_name.entry(name).or_default().push(pos);
        }
        // crashlink buckets by `reg_idx` only when it is not None.
        if reg != u32::MAX {
            self.by_reg.entry(reg).or_default().push(pos);
            if read {
                self.reads_by_reg.entry(reg).or_default().push(pos);
            } else {
                self.writes_by_reg.entry(reg).or_default().push(pos);
            }
        }
    }

    /// Whether `inner` sits in `node`'s subtree.
    fn contains(&self, node: Node, inner: Node) -> bool {
        match (self.nodes.get(&node.key()), self.nodes.get(&inner.key())) {
            (Some(o), Some(i)) => o.0 <= i.0 && i.0 < o.1,
            _ => false,
        }
    }

    /// Whether `node`'s subtree reads `local`'s storage anywhere. True when
    /// `node` is unknown to the index.
    fn may_read(
        &self,
        node: Node,
        local: LocalId,
        ir: &Ir,
        aliases: &dyn Fn(LocalId, LocalId) -> bool,
    ) -> bool {
        let Some(info) = self.nodes.get(&node.key()) else {
            return true;
        };
        self.first_in(local, info.2, info.3, ir, aliases, true).is_some()
    }

    /// (first mention, end of mentions, first mention of each statement).
    fn span(&self, block: StmtId) -> Option<(usize, usize, &[usize])> {
        let key = Node::Stmt(block).key();
        let info = self.nodes.get(&key)?;
        let starts = self.starts.get(&key)?;
        Some((info.2, info.3, starts))
    }

    /// First read of `local`'s storage numbered in `[low, high)`.
    fn first_read(
        &self,
        local: LocalId,
        low: usize,
        high: usize,
        ir: &Ir,
        aliases: &dyn Fn(LocalId, LocalId) -> bool,
    ) -> Option<usize> {
        self.first_in(local, low, high, ir, aliases, true)
    }

    /// First write overwriting `local`'s storage numbered in `[low, high)`.
    fn first_write(&self, local: LocalId, low: usize, high: usize, ir: &Ir) -> Option<usize> {
        let name = &ir[local].name;
        let reg = ir[local].reg;
        let mut lists = vec![self.writes_by_name.get(&**name)];
        if reg != u32::MAX {
            lists.push(self.writes_by_reg.get(&reg));
        }
        let mut best: Option<usize> = None;
        for positions in lists.into_iter().flatten() {
            let at = positions.partition_point(|&p| p < low);
            if at < positions.len()
                && positions[at] < high
                && best.is_none_or(|b| positions[at] < b)
            {
                best = Some(positions[at]);
            }
        }
        best
    }

    /// First mention of `local`'s storage numbered in `[low, high)`.
    fn first_mention(
        &self,
        local: LocalId,
        low: usize,
        high: usize,
        ir: &Ir,
        aliases: &dyn Fn(LocalId, LocalId) -> bool,
    ) -> Option<usize> {
        self.first_in(local, low, high, ir, aliases, false)
    }

    fn first_in(
        &self,
        local: LocalId,
        low: usize,
        high: usize,
        ir: &Ir,
        aliases: &dyn Fn(LocalId, LocalId) -> bool,
        reads_only: bool,
    ) -> Option<usize> {
        let name = &ir[local].name;
        let reg = ir[local].reg;
        let by_name = if reads_only {
            &self.reads_by_name
        } else {
            &self.by_name
        };
        let by_reg = if reads_only {
            &self.reads_by_reg
        } else {
            &self.by_reg
        };
        let mut lists = vec![by_name.get(&**name)];
        if reg != u32::MAX {
            lists.push(by_reg.get(&reg));
        }
        let mut best: Option<usize> = None;
        for positions in lists.into_iter().flatten() {
            let mut at = positions.partition_point(|&p| p < low);
            while at < positions.len()
                && positions[at] < high
                && best.is_none_or(|b| positions[at] < b)
            {
                if aliases(self.mentions[positions[at]], local) {
                    best = Some(positions[at]);
                    break;
                }
                at += 1;
            }
        }
        best
    }

    /// Whether a read of `local`'s storage happens anywhere but inside
    /// `block`.
    fn read_outside(
        &self,
        block: StmtId,
        local: LocalId,
        ir: &Ir,
        aliases: &dyn Fn(LocalId, LocalId) -> bool,
    ) -> bool {
        let (inside_lo, inside_hi) = self
            .nodes
            .get(&Node::Stmt(block).key())
            .map(|i| (i.2, i.3))
            .unwrap_or((0, 0));
        self.first_in(local, 0, inside_lo, ir, aliases, true).is_some()
            || self
                .first_in(local, inside_hi, self.mentions.len(), ir, aliases, true)
                .is_some()
    }
}

/// `_ScopedLocalLifetime`: prove a value dead at a straight-line kill.
/// Storage identity includes register aliases introduced by debug naming.
struct ScopedLocalLifetime<'a> {
    ir: &'a Ir,
    root: StmtId,
    index: Option<MentionIndex>,
}

/// `aliases(left, right)`: same name or same register storage.
fn lifetime_aliases(ir: &Ir, left: LocalId, right: LocalId) -> bool {
    ir[left].name == ir[right].name || same_register(ir, left, right)
}

/// `kills(target, local)`: writing `target` overwrites `local`'s storage,
/// whichever web of the register it starts.
fn lifetime_kills(ir: &Ir, target: LocalId, local: LocalId) -> bool {
    ir[target].name == ir[local].name
        || (ir[target].reg != u32::MAX && ir[target].reg == ir[local].reg)
}

/// Whether `node`'s subtree contains `target` (statement identity), with
/// memoization like crashlink's `contains` fallback.
fn node_contains(
    lt: &ScopedLocalLifetime,
    node: Node,
    target: StmtId,
    cache: &mut HashMap<u64, bool>,
) -> bool {
    if let Node::Stmt(s) = node {
        if s == target {
            return true;
        }
    }
    let key = node.key();
    if let Some(&v) = cache.get(&key) {
        return v;
    }
    cache.insert(key, false);
    let (children, _) = match node {
        Node::Stmt(s) => stmt_children(lt.ir, s),
        Node::Expr(e) => (
            expr_children(lt.ir, e).into_iter().map(Node::Expr).collect(),
            Vec::new(),
        ),
        Node::Local(_) => (Vec::new(), Vec::new()),
    };
    let hit = children.iter().any(|&c| node_contains(lt, c, target, cache));
    if hit {
        cache.insert(key, true);
    }
    hit
}

impl<'a> ScopedLocalLifetime<'a> {
    fn build(ir: &'a Ir, root: StmtId, indexed: bool) -> Self {
        let index = if indexed {
            let built = MentionIndex::build(ir, &HashSet::new(), &HashSet::new());
            (!built.unreliable).then_some(built)
        } else {
            None
        };
        ScopedLocalLifetime { ir, root, index }
    }

    fn aliases(&self, left: LocalId, right: LocalId) -> bool {
        lifetime_aliases(self.ir, left, right)
    }

    fn kills(&self, target: LocalId, local: LocalId) -> bool {
        lifetime_kills(self.ir, target, local)
    }

    /// `reads(node, local, excluded)`: whether `node`'s subtree reads
    /// `local`'s storage.
    fn reads(&self, node: Node, local: LocalId, excluded: Option<StmtId>) -> bool {
        let mut seen: HashSet<u64> = HashSet::new();
        let mut stack = vec![node];
        let aliases = |a: LocalId, b: LocalId| self.aliases(a, b);
        while let Some(node) = stack.pop() {
            if let Node::Stmt(s) = node {
                if Some(s) == excluded {
                    continue;
                }
            }
            if !seen.insert(node.key()) {
                continue;
            }
            if let Some(tree) = &self.index {
                if !tree.may_read(node, local, self.ir, &aliases) {
                    continue;
                }
            }
            match node {
                Node::Stmt(s) => {
                    if matches!(self.ir[s], Stmt::Unlifted { .. }) {
                        return true;
                    }
                    if let Stmt::Block(_) = self.ir[s] {
                        if self.index.is_some() && excluded.is_none() {
                            if self.chain_dead(&[(s, 0)], local) {
                                continue;
                            }
                            return true;
                        }
                        for st in stmts_of(self.ir, s).to_vec() {
                            if self.reads(Node::Stmt(st), local, excluded) {
                                return true;
                            }
                            if let Some((t, _)) = assign_local_target(self.ir, st) {
                                if self.kills(t, local) {
                                    return false;
                                }
                            }
                        }
                        continue;
                    }
                    // Bare local children (loop element, catch binding,
                    // enum pattern bindings) are reads, in child order
                    // ahead of the statement/expression children.
                    let (children, events) = stmt_children(self.ir, s);
                    for (l, read) in events {
                        if read && self.aliases(l, local) {
                            return true;
                        }
                    }
                    stack.extend(children);
                }
                Node::Expr(e) => {
                    if matches!(self.ir[e], Expr::Unlifted { .. }) {
                        return true;
                    }
                    if let Expr::Local { local: l } = self.ir[e] {
                        if self.aliases(l, local) {
                            return true;
                        }
                        continue;
                    }
                    stack.extend(expr_children(self.ir, e).into_iter().map(Node::Expr));
                }
                Node::Local(l) => {
                    if self.aliases(l, local) {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// `_chain_spans`: per-segment (end of mentions, per-statement starts)
    /// from the index.
    fn chain_spans(
        &self,
        segments: &[(StmtId, usize)],
    ) -> Option<Vec<(StmtId, usize, usize, &[usize])>> {
        let tree = self.index.as_ref()?;
        let mut out = Vec::new();
        for &(block, start) in segments {
            let (_, end, starts) = tree.span(block)?;
            if start < starts.len() {
                out.push((block, start, end, starts));
            }
        }
        Some(out)
    }

    /// `_chain_reads`: whether any statement of the continuation reads
    /// `local`.
    fn chain_reads(&self, segments: &[(StmtId, usize)], local: LocalId) -> bool {
        let aliases = |a: LocalId, b: LocalId| self.aliases(a, b);
        let Some(spans) = self.chain_spans(segments) else {
            return segments.iter().any(|&(b, start)| {
                stmts_of(self.ir, b)[start..]
                    .iter()
                    .any(|&s| self.reads(Node::Stmt(s), local, None))
            });
        };
        let tree = self.index.as_ref().unwrap();
        for (block, start, end, starts) in spans {
            let list = stmts_of(self.ir, block);
            let mut cursor = starts[start];
            while let Some(found) = tree.first_read(local, cursor, end, self.ir, &aliases) {
                let at = starts.partition_point(|&x| x <= found) - 1;
                if self.reads(Node::Stmt(list[at]), local, None) {
                    return true;
                }
                cursor = if at + 1 < starts.len() {
                    starts[at + 1]
                } else {
                    end
                };
            }
        }
        false
    }

    /// `_chain_dead`: whether a direct overwrite of `local` comes before any
    /// statement that reads it, going through the continuation in order.
    fn chain_dead(&self, segments: &[(StmtId, usize)], local: LocalId) -> bool {
        let aliases = |a: LocalId, b: LocalId| self.aliases(a, b);
        let Some(spans) = self.chain_spans(segments) else {
            for &(b, start) in segments {
                for &s in &stmts_of(self.ir, b)[start..] {
                    if self.reads(Node::Stmt(s), local, None) {
                        return false;
                    }
                    if let Some((t, _)) = assign_local_target(self.ir, s) {
                        if self.kills(t, local) {
                            return true;
                        }
                    }
                }
            }
            return true;
        };
        let tree = self.index.as_ref().unwrap();
        for (block, start, end, starts) in spans {
            let list = stmts_of(self.ir, block);
            // Only a statement of this list that is itself an assignment to
            // the storage overwrites it.
            let mut kill_end: Option<usize> = None;
            let mut probe = starts[start];
            while let Some(written) = tree.first_write(local, probe, end, self.ir) {
                let at = starts.partition_point(|&x| x <= written) - 1;
                let stmt = list[at];
                if starts[at] == written
                    && matches!(self.ir[stmt], Stmt::Assign { .. })
                    && assign_local_target(self.ir, stmt)
                        .is_some_and(|(t, _)| self.kills(t, local))
                {
                    kill_end = Some(if at + 1 < starts.len() {
                        starts[at + 1]
                    } else {
                        end
                    });
                    break;
                }
                // Whatever else this statement writes is nested in it, not a
                // direct overwrite.
                probe = if at + 1 < starts.len() {
                    starts[at + 1]
                } else {
                    end
                };
            }
            let mut cursor = starts[start];
            let bound = kill_end.unwrap_or(end);
            while let Some(found) = tree.first_read(local, cursor, bound, self.ir, &aliases) {
                let at = starts.partition_point(|&x| x <= found) - 1;
                if self.reads(Node::Stmt(list[at]), local, None) {
                    return false;
                }
                cursor = if at + 1 < starts.len() {
                    starts[at + 1]
                } else {
                    end
                };
            }
            if kill_end.is_some() {
                return true;
            }
        }
        true
    }

    /// `dead_after(block, index, local)`: whether `local` holds nothing a
    /// later statement reads after the statement at `index` of `block`.
    fn dead_after(&self, block: StmtId, index: usize, local: LocalId) -> bool {
        let mut found = false;
        let mut visited: HashSet<u64> = HashSet::new();
        let mut contains_cache: HashMap<u64, bool> = HashMap::new();
        // (node, continuation segments, hazardous flag)
        let mut stack: Vec<(Node, Vec<(StmtId, usize)>, bool)> =
            vec![(Node::Stmt(self.root), Vec::new(), false)];

        while let Some((node, cont, hazardous)) = stack.pop() {
            // `contains(node)`: does `block` sit in `node`'s subtree?
            let contains = match &self.index {
                Some(tree) => tree.contains(node, Node::Stmt(block)),
                None => node_contains(self, node, block, &mut contains_cache),
            };
            if !contains {
                continue;
            }
            if !visited.insert(node.key()) {
                // A shared node on a second path fails closed.
                return false;
            }
            match node {
                Node::Stmt(s) if s == block => {
                    found = true;
                    let mut segs = vec![(block, index + 1)];
                    segs.extend(cont.iter().copied());
                    if hazardous || !self.chain_dead(&segs, local) {
                        return false;
                    }
                }
                Node::Stmt(s) => match &self.ir[s] {
                    Stmt::TryCatch {
                        try_blk,
                        catch_blk,
                        extra_catches,
                        ..
                    } => {
                        let handled = self.reads(Node::Stmt(*catch_blk), local, None)
                            || extra_catches
                                .iter()
                                .any(|(_, b)| self.reads(Node::Stmt(*b), local, None))
                            || self.chain_reads(&cont, local);
                        let (children, _) = stmt_children(self.ir, s);
                        for c in children.into_iter().rev() {
                            let child_haz = hazardous
                                || (handled && matches!(c, Node::Stmt(cb) if cb == *try_blk));
                            stack.push((c, cont.clone(), child_haz));
                        }
                    }
                    Stmt::PrimitiveLoop { .. }
                    | Stmt::While { .. }
                    | Stmt::ForEach { .. }
                    | Stmt::IntRange { .. } => {
                        let (children, _) = stmt_children(self.ir, s);
                        for c in children.into_iter().rev() {
                            stack.push((c, cont.clone(), true));
                        }
                    }
                    Stmt::Block(list) => {
                        // Only a statement holding `block` can fail; its
                        // continuation is the rest of this block.
                        for (pos, st) in list.iter().enumerate().rev() {
                            let mut segs = vec![(s, pos + 1)];
                            segs.extend(cont.iter().copied());
                            stack.push((Node::Stmt(*st), segs, hazardous));
                        }
                    }
                    _ => {
                        let (children, _) = stmt_children(self.ir, s);
                        for c in children.into_iter().rev() {
                            stack.push((c, cont.clone(), hazardous));
                        }
                    }
                },
                Node::Expr(e) => {
                    for c in expr_children(self.ir, e).into_iter().rev() {
                        stack.push((Node::Expr(c), cont.clone(), hazardous));
                    }
                }
                Node::Local(_) => {}
            }
        }
        found
    }
}

// ---------------------------------------------------------------------------
// IRStringIntConcatOptimizer
// ---------------------------------------------------------------------------

/// One `ref = &cell; conv = itos/ftos(x, ref); s = String.__alloc__(conv,
/// *ref)` triple.
#[derive(Clone, Copy)]
struct ConcatCandidate {
    block: StmtId,
    index: usize,
    reference: StmtId,
    conversion: StmtId,
    allocation: StmtId,
    scratch: [LocalId; 3],
}

/// `_collect_ids`: every statement/expression node in `s`'s subtree.
fn collect_ids_stmt(ir: &Ir, s: StmtId, stmts: &mut HashSet<StmtId>, exprs: &mut HashSet<ExprId>) {
    if !stmts.insert(s) {
        return;
    }
    let (children, _) = stmt_children(ir, s);
    for c in children {
        match c {
            Node::Stmt(cs) => collect_ids_stmt(ir, cs, stmts, exprs),
            Node::Expr(ce) => collect_ids_expr(ir, ce, stmts, exprs),
            Node::Local(_) => {}
        }
    }
}

fn collect_ids_expr(ir: &Ir, e: ExprId, stmts: &mut HashSet<StmtId>, exprs: &mut HashSet<ExprId>) {
    if !exprs.insert(e) {
        return;
    }
    for c in expr_children(ir, e) {
        collect_ids_expr(ir, c, stmts, exprs);
    }
}

/// Recover numeric string conversions without dropping the count write
/// (`IRStringIntConcatOptimizer`). Pipeline slot: top condition group, after
/// `IRGlobalStringOptimizer`.
pub fn string_int_concat_optimizer(ctx: &mut PassCtx) -> bool {
    let ir = &*ctx.ir;
    let root = ir.root;

    // One sweep over the whole tree: bail on unlifted opcodes, count node
    // occurrences, collect ref nodes and triple candidates.
    let mut stmt_occ: HashMap<u32, u32> = HashMap::new();
    let mut expr_occ: HashMap<u32, u32> = HashMap::new();
    let mut references: Vec<ExprId> = Vec::new();
    let mut candidates: Vec<(StmtId, usize, StmtId, StmtId, StmtId)> = Vec::new();
    let mut saw_unlifted = false;

    let mut pending: Vec<Node> = vec![Node::Stmt(root)];
    let mut seen: HashSet<u64> = HashSet::new();
    while let Some(node) = pending.pop() {
        match node {
            Node::Stmt(s) => {
                *stmt_occ.entry(s.0).or_default() += 1;
            }
            Node::Expr(e) => {
                *expr_occ.entry(e.0).or_default() += 1;
            }
            Node::Local(_) => {}
        }
        if !seen.insert(node.key()) {
            continue;
        }
        match node {
            Node::Stmt(s) => {
                if matches!(ir[s], Stmt::Unlifted { .. }) {
                    saw_unlifted = true;
                }
                let (children, _) = stmt_children(ir, s);
                pending.extend(children);
                if let Stmt::Block(list) = &ir[s] {
                    // Scan for the triple inside this block.
                    let mut i = 2;
                    while i < list.len() {
                        let (reference, conversion, allocation) =
                            (list[i - 2], list[i - 1], list[i]);
                        if concat_candidate(ir, ctx.code, reference, conversion, allocation)
                            .is_some()
                        {
                            candidates.push((s, i, reference, conversion, allocation));
                        }
                        i += 1;
                    }
                }
            }
            Node::Expr(e) => {
                if matches!(ir[e], Expr::Unlifted { .. }) {
                    saw_unlifted = true;
                }
                let (Expr::Ref { target } | Expr::RefNew { target }) = ir[e] else {
                    pending.extend(expr_children(ir, e).into_iter().map(Node::Expr));
                    continue;
                };
                if matches!(ir[target], Expr::Local { .. }) {
                    references.push(e);
                }
                pending.extend(expr_children(ir, e).into_iter().map(Node::Expr));
            }
            Node::Local(_) => {}
        }
    }
    if saw_unlifted {
        return false;
    }

    let lifetime = ScopedLocalLifetime::build(ir, root, true);

    // Filter candidates: unique nodes, distinct scratch storage.
    let mut prefiltered: Vec<ConcatCandidate> = Vec::new();
    for (block, index, reference, conversion, allocation) in candidates {
        let Stmt::Assign {
            value: reference_expr, ..
        } = ir[reference]
        else {
            continue;
        };
        if stmt_occ.get(&reference.0) != Some(&1)
            || stmt_occ.get(&conversion.0) != Some(&1)
            || stmt_occ.get(&allocation.0) != Some(&1)
            || expr_occ.get(&reference_expr.0) != Some(&1)
        {
            continue;
        }
        let Some((ref_local, _)) = assign_local_target(ir, reference) else {
            continue;
        };
        let Some((conv_local, _)) = assign_local_target(ir, conversion) else {
            continue;
        };
        let Some((alloc_local, _)) = assign_local_target(ir, allocation) else {
            continue;
        };
        let cell = match ir[reference_expr] {
            Expr::Ref { target } | Expr::RefNew { target } => as_local(ir, target),
            _ => None,
        };
        let Some(cell) = cell else { continue };
        // scratch = (reference target, conversion target, ref cell local)
        let scratch = [ref_local, conv_local, cell];
        // Distinct storage is essential.
        let mut clash = false;
        for (pos, &left) in scratch.iter().enumerate() {
            for &right in scratch[pos + 1..].iter().chain([alloc_local].iter()) {
                if lifetime.aliases(left, right) {
                    clash = true;
                }
            }
        }
        if clash {
            continue;
        }
        prefiltered.push(ConcatCandidate {
            block,
            index,
            reference,
            conversion,
            allocation,
            scratch,
        });
    }

    // A cell register is often shared by several conversions; iterate because
    // rejecting one conversion puts its reads back.
    loop {
        let mut ignorable_stmts: HashSet<StmtId> = HashSet::new();
        let mut ignorable_exprs: HashSet<ExprId> = HashSet::new();
        for c in &prefiltered {
            for s in [c.reference, c.conversion, c.allocation] {
                collect_ids_stmt(ir, s, &mut ignorable_stmts, &mut ignorable_exprs);
            }
        }
        let mentions = MentionIndex::build(ir, &ignorable_stmts, &ignorable_exprs);
        let aliases = |a: LocalId, b: LocalId| lifetime.aliases(a, b);
        let alive: Vec<ConcatCandidate> = prefiltered
            .iter()
            .copied()
            .filter(|c| {
                c.scratch.iter().all(|&local| {
                    scratch_dead(
                        &lifetime,
                        &mentions,
                        c.block,
                        c.index,
                        local,
                        &ignorable_stmts,
                        &ignorable_exprs,
                        &aliases,
                    )
                })
            })
            .collect();
        if alive.len() == prefiltered.len() {
            break;
        }
        prefiltered = alive;
    }
    let mut private: Vec<ConcatCandidate> = prefiltered;

    // Every address of scratch storage must belong to another proven private
    // conversion; iterate to a fixed point.
    while !private.is_empty() {
        let owned: HashSet<u32> = private
            .iter()
            .map(|c| match ir[c.reference] {
                Stmt::Assign { value, .. } => value.0,
                _ => 0,
            })
            .collect();
        let kept: Vec<ConcatCandidate> = private
            .iter()
            .copied()
            .filter(|c| {
                let scratch = c.scratch;
                !references.iter().any(|&r| {
                    if owned.contains(&r.0) {
                        return false;
                    }
                    let (Expr::Ref { target } | Expr::RefNew { target }) = ir[r] else {
                        return false;
                    };
                    let Some(rt) = as_local(ir, target) else {
                        return false;
                    };
                    scratch.iter().any(|&local| lifetime.aliases(rt, local))
                })
            })
            .collect();
        if kept.len() == private.len() {
            break;
        }
        private = kept;
    }

    if private.is_empty() {
        return false;
    }

    // Plan the rewrites while the shared borrow of the IR is still live.
    // (block, allocation stmt, its call expr for provenance, the removed
    // conversion call expr for provenance, the StringConvert operand,
    // reference stmt, conversion stmt)
    let plan: Vec<(StmtId, StmtId, ExprId, ExprId, ExprId, StmtId, StmtId)> = private
        .iter()
        .filter_map(|c| {
            let Stmt::Assign {
                value: conv_value, ..
            } = ir[c.conversion]
            else {
                return None;
            };
            let Expr::Call { args: cargs, .. } = &ir[conv_value] else {
                return None;
            };
            let native_arg0 = *cargs.first()?;
            let Stmt::Assign {
                value: alloc_value, ..
            } = ir[c.allocation]
            else {
                return None;
            };
            Some((
                c.block,
                c.allocation,
                alloc_value,
                conv_value,
                native_arg0,
                c.reference,
                c.conversion,
            ))
        })
        .collect();

    // Apply: rewrite each allocation into StringConvert(arg0) and remove the
    // reference/conversion statements.
    let mut changed = false;
    let mut removals: HashMap<u32, (StmtId, HashSet<StmtId>)> = HashMap::new();
    for (block, allocation, alloc_value, conv_value, native_arg0, reference, conversion) in plan {
        // allocation.expr = StringConvert(native.args[0]); crashlink adopts
        // both removed call expressions' provenance (the lower op wins).
        let new_expr = ctx.ir.push_expr(Expr::StringConvert { value: native_arg0 });
        let op = [alloc_value, conv_value]
            .into_iter()
            .filter_map(|e| ctx.ir.expr_src_op(e))
            .min();
        if let Some(op) = op {
            ctx.ir.set_expr_src_op(new_expr, op);
        }
        if let Stmt::Assign { value, .. } = &mut ctx.ir.stmts[allocation.0 as usize] {
            *value = new_expr;
        }
        adopt_stmt(ctx.ir, allocation, &[reference, conversion]);
        removals
            .entry(block.0)
            .or_insert_with(|| (block, HashSet::new()))
            .1
            .insert(reference);
        removals.get_mut(&block.0).unwrap().1.insert(conversion);
        changed = true;
    }
    for (_, (block, removed)) in removals {
        let list = stmts_of(ctx.ir, block).to_vec();
        let new: Vec<StmtId> = list.into_iter().filter(|s| !removed.contains(s)).collect();
        if let Stmt::Block(l) = &mut ctx.ir.stmts[block.0 as usize] {
            *l = new;
        }
    }
    changed
}

/// Check the `ref = &cell; conv = itos/ftos(x, ref); alloc = String.__alloc__
/// (conv, *cell)` triple at `list[i-2..=i]`.
fn concat_candidate(
    ir: &Ir,
    code: &Bytecode,
    reference: StmtId,
    conversion: StmtId,
    allocation: StmtId,
) -> Option<()> {
    let (ref_local, ref_expr) = assign_local_target(ir, reference)?;
    let (conv_local, conv_expr) = assign_local_target(ir, conversion)?;
    let (_, alloc_expr) = assign_local_target(ir, allocation)?;

    // ref = &cell / new Ref(cell)
    let cell = match ir[ref_expr] {
        Expr::Ref { target } | Expr::RefNew { target } => as_local(ir, target)?,
        _ => return None,
    };

    // conv = std.itos/ftos(x, &cell): a native call with 2 args, second the
    // ref local itself.
    let Expr::Call {
        kind: CallKind::Native,
        target: Some(ct),
        args: cargs,
        ..
    } = &ir[conv_expr]
    else {
        return None;
    };
    let Expr::Const {
        value: Const::Fun(nf),
    } = ir[*ct]
    else {
        return None;
    };
    let hlbc::types::FunPtr::Native(nat) = code.get(nf) else {
        return None;
    };
    if &*code[nat.lib] != "std" {
        return None;
    }
    let name = &*code[nat.name];
    if name != "itos" && name != "ftos" {
        return None;
    }
    if cargs.len() != 2 {
        return None;
    }
    if as_local(ir, cargs[0]).is_none() {
        return None;
    }
    if as_local(ir, cargs[1]) != Some(ref_local) {
        return None;
    }

    // alloc = $String.__alloc__(conv, *cell)
    let Expr::Call {
        kind: CallKind::Func,
        target: Some(at),
        args: aargs,
        ..
    } = &ir[alloc_expr]
    else {
        return None;
    };
    let af = fun_const(ir, *at)?;
    // crashlink requires the target to resolve to a `Function`, not a native.
    if !matches!(code.get(af), hlbc::types::FunPtr::Fun(_))
        || full_func_name(code, af) != "$String.__alloc__"
        || aargs.len() != 2
    {
        return None;
    }
    if as_local(ir, aargs[0]) != Some(conv_local) {
        return None;
    }
    if as_local(ir, aargs[1]) != Some(cell) {
        return None;
    }
    Some(())
}

/// `_scratch_dead`: whether `local` holds nothing a later statement reads
/// after the conversion at `index` of `block`.
fn scratch_dead(
    lifetime: &ScopedLocalLifetime,
    mentions: &MentionIndex,
    block: StmtId,
    index: usize,
    local: LocalId,
    ignorable_stmts: &HashSet<StmtId>,
    ignorable_exprs: &HashSet<ExprId>,
    aliases: &dyn Fn(LocalId, LocalId) -> bool,
) -> bool {
    if lifetime.dead_after(block, index, local) {
        return true;
    }
    let ir = lifetime.ir;

    // `mentioned_in`: does `node`'s subtree mention `local`, skipping
    // ignorable subtrees?
    fn mentioned_in(
        ir: &Ir,
        node: Node,
        local: LocalId,
        ignorable_stmts: &HashSet<StmtId>,
        ignorable_exprs: &HashSet<ExprId>,
        aliases: &dyn Fn(LocalId, LocalId) -> bool,
    ) -> bool {
        let mut seen: HashSet<u64> = HashSet::new();
        let mut stack = vec![node];
        while let Some(n) = stack.pop() {
            match n {
                Node::Stmt(s) => {
                    if ignorable_stmts.contains(&s) || !seen.insert(n.key()) {
                        continue;
                    }
                    if matches!(ir[s], Stmt::Unlifted { .. }) {
                        return true;
                    }
                    let (children, _) = stmt_children(ir, s);
                    stack.extend(children);
                }
                Node::Expr(e) => {
                    if ignorable_exprs.contains(&e) || !seen.insert(n.key()) {
                        continue;
                    }
                    if matches!(ir[e], Expr::Unlifted { .. }) {
                        return true;
                    }
                    if let Expr::Local { local: l } = ir[e] {
                        if aliases(l, local) {
                            return true;
                        }
                        continue;
                    }
                    stack.extend(expr_children(ir, e).into_iter().map(Node::Expr));
                }
                Node::Local(l) => {
                    if aliases(l, local) {
                        return true;
                    }
                }
            }
        }
        false
    }

    // Code other than this block's own that reads the register.
    if mentions.read_outside(block, local, ir, aliases) {
        return false;
    }
        let statements = stmts_of(ir, block);
        let Some((first, end, starts)) = mentions.span(block) else {
            return false;
        };
    let after = if index + 1 < starts.len() {
        starts[index + 1]
    } else {
        end
    };
    if mentions
        .first_mention(local, after, end, ir, aliases)
        .is_some()
    {
        return false;
    }
        let found = mentions.first_mention(local, first, after, ir, aliases);
    let mentioning = found.map(|f| starts.partition_point(|&x| x <= f) - 1);
    for (position, &stmt) in statements[..=index].iter().enumerate() {
        if let Some((t, value)) = assign_local_target(ir, stmt) {
            if aliases(t, local) {
                return !mentioned_in(
                    ir,
                    Node::Expr(value),
                    local,
                    ignorable_stmts,
                    ignorable_exprs,
                    aliases,
                );
            }
        }
        if Some(position) == mentioning {
            return false;
        }
    }
    true
}

/// Gate: any `Ref`/`RefNew` of a local.
pub fn string_int_concat_optimizer_gate(ctx: &PassCtx) -> bool {
    ctx.ir
        .exprs
        .iter()
        .any(|e| matches!(e, Expr::Ref { .. } | Expr::RefNew { .. }))
}

// ---------------------------------------------------------------------------
// IRStringAllocOptimizer
// ---------------------------------------------------------------------------

/// `disasm.type_name`-lite: whether `ty` names `String`.
fn is_string_ty(ctx: &PassCtx, ty: RefType) -> bool {
    ty == ctx.tt.string
        || matches!(&ctx.code[ty], Type::Obj(o) if &*o.name(ctx.code) == "String")
}

/// `func._user_reg_indices`: registers named by debug assigns.
fn user_reg_indices(ctx: &PassCtx) -> HashSet<u32> {
    let mut regs = HashSet::new();
    let Some(assigns) = &ctx.func.assigns else {
        return regs;
    };
    for (_, pos) in assigns {
        let val = *pos as i64 - 1;
        if val >= 0 {
            if let Some(op) = ctx.func.ops.get(val as usize) {
                if let Some(reg) = op_dst_reg(op) {
                    regs.insert(reg);
                }
            }
        }
    }
    regs
}

/// `dst` register of an opcode, mirroring crashlink's `df["dst"]` (same
/// variant list as `lift::opinfo::op_dst`, which is private to the lifter).
fn op_dst_reg(op: &Opcode) -> Option<u32> {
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

/// Fold inlined `String.__alloc__(bytes, length)` bodies back into a call
/// (`IRStringAllocOptimizer`). Pipeline slot: after the first
/// `TempAssignmentInliner` pair.
pub fn string_alloc_optimizer(ctx: &mut PassCtx) -> bool {
    // Find String.__alloc__.
    let mut alloc_func: Option<RefFun> = None;
    for f in ctx.code.functions() {
        let Some(fun) = f.as_fn() else { continue };
        if partial_func_name(ctx.code, fun.findex) == "__alloc__"
            && func_file(ctx.code, fun).is_some_and(|p| p.contains("/std/hl/_std/String.hx"))
        {
            alloc_func = Some(fun.findex);
            break;
        }
    }
    let Some(alloc_f) = alloc_func else {
        return false;
    };
    // Don't fold inside __alloc__ itself.
    if ctx.func.findex == alloc_f {
        return false;
    }

    let mut changed = false;
    let blocks: Vec<StmtId> = reachable_stmts(ctx.ir)
        .into_iter()
        .filter(|&s| matches!(ctx.ir[s], Stmt::Block(_)))
        .collect();
    for b in blocks {
        changed |= string_alloc_block(ctx, b, alloc_f);
    }
    changed
}

fn string_alloc_block(ctx: &mut PassCtx, b: StmtId, alloc_f: RefFun) -> bool {
    let list = stmts_of(ctx.ir, b).to_vec();
    let mut remove: HashSet<usize> = HashSet::new();
    let mut i = 0;
    while i < list.len() {
        let stmt = list[i];
        let local = match_new_string(ctx, stmt);
        if let Some(local) = local {
            let mut bytes_idx: Option<usize> = None;
            let mut len_idx: Option<usize> = None;
            let mut j = i + 1;
            while j < list.len() {
                let nxt = list[j];
                if bytes_idx.is_none() && match_bytes_assign(ctx, nxt, local).is_some() {
                    bytes_idx = Some(j);
                    j += 1;
                    continue;
                }
                if bytes_idx.is_some()
                    && len_idx.is_none()
                    && match_length_assign(ctx, nxt, local).is_some()
                {
                    len_idx = Some(j);
                    break;
                }
                if statement_touches_local(ctx, nxt, local) {
                    break;
                }
                j += 1;
            }
            if let (Some(bi), Some(li)) = (bytes_idx, len_idx) {
                let bytes_expr = match_bytes_assign(ctx, list[bi], local).unwrap();
                let length_expr = match_length_assign(ctx, list[li], local).unwrap();
                // Moving the call to the allocation site evaluates its
                // arguments earlier; safe only if no free local of the bytes
                // or length expression is reassigned in between.
                let mut free: HashSet<Box<str>> = HashSet::new();
                collect_local_names(ctx.ir, bytes_expr, &mut free);
                collect_local_names(ctx.ir, length_expr, &mut free);
                free.remove(&*ctx.ir[local].name);
                let mut safe = true;
                for &k in &list[i + 1..li] {
                    if stmt_reassigns_name(ctx.ir, k, &free) {
                        safe = false;
                        break;
                    }
                }
                if safe {
                    let target = ctx.ir.push_expr(Expr::Const {
                        value: Const::Fun(alloc_f),
                    });
                    let call = ctx.ir.push_expr(Expr::Call {
                        kind: CallKind::Func,
                        target: Some(target),
                        args: vec![bytes_expr, length_expr],
                        dynamic_callee: false,
                        receiver_checked: None,
                        omitted_trailing: 0,
                    });
                    if let Stmt::Assign { value, .. } =
                        &mut ctx.ir.stmts[stmt.0 as usize]
                    {
                        *value = call;
                    }
                    adopt_stmt(ctx.ir, stmt, &[list[bi], list[li]]);
                    remove.insert(bi);
                    remove.insert(li);
                    i = li + 1;
                    continue;
                }
            }
        }
        i += 1;
    }
    if !remove.is_empty() {
        let new: Vec<StmtId> = list
            .iter()
            .enumerate()
            .filter_map(|(k, &s)| (!remove.contains(&k)).then_some(s))
            .collect();
        if let Stmt::Block(l) = &mut ctx.ir.stmts[b.0 as usize] {
            *l = new;
        }
    }
    !remove.is_empty()
}

/// `var s = new String()` with no ctor args.
fn match_new_string(ctx: &PassCtx, s: StmtId) -> Option<LocalId> {
    let (local, value) = assign_local_target(ctx.ir, s)?;
    match &ctx.ir[value] {
        Expr::New { ty, args } if args.is_empty() && is_string_ty(ctx, *ty) => Some(local),
        _ => None,
    }
}

/// `s.bytes = expr` -> the value expression (`stmt.target.target == local`
/// is name+type equality in crashlink).
fn match_bytes_assign(ctx: &PassCtx, s: StmtId, local: LocalId) -> Option<ExprId> {
    match &ctx.ir[s] {
        Stmt::Assign { target, value } => match &ctx.ir[*target] {
            Expr::Field {
                target: base,
                name,
                ..
            } if &**name == "bytes"
                && as_local(ctx.ir, *base).is_some_and(|b| local_eq(ctx.ir, b, local)) =>
            {
                Some(*value)
            }
            _ => None,
        },
        _ => None,
    }
}

/// `s.length = expr` -> the value expression.
fn match_length_assign(ctx: &PassCtx, s: StmtId, local: LocalId) -> Option<ExprId> {
    match &ctx.ir[s] {
        Stmt::Assign { target, value } => match &ctx.ir[*target] {
            Expr::Field {
                target: base,
                name,
                ..
            } if &**name == "length"
                && as_local(ctx.ir, *base).is_some_and(|b| local_eq(ctx.ir, b, local)) =>
            {
                Some(*value)
            }
            _ => None,
        },
        _ => None,
    }
}

/// `_statement_touches_local`: crashlink checks only Assign / Return / Call /
/// bare-expression statements.
fn statement_touches_local(ctx: &PassCtx, s: StmtId, local: LocalId) -> bool {
    match &ctx.ir[s] {
        Stmt::Assign { target, value } => {
            expr_contains_local(ctx.ir, *target, local)
                || expr_contains_local(ctx.ir, *value, local)
        }
        Stmt::Return { value } => {
            value.is_some_and(|v| expr_contains_local(ctx.ir, v, local))
        }
        Stmt::Expr { expr } => match &ctx.ir[*expr] {
            Expr::Call { target, args, .. } => {
                target.is_some_and(|t| expr_contains_local(ctx.ir, t, local))
                    || args.iter().any(|&a| expr_contains_local(ctx.ir, a, local))
            }
            _ => expr_contains_local(ctx.ir, *expr, local),
        },
        _ => false,
    }
}

/// `_collect_free_locals`: names of all locals read by `expr`.
fn collect_local_names(ir: &Ir, e: ExprId, out: &mut HashSet<Box<str>>) {
    walk_expr(ir, e, &mut |x| {
        if let Expr::Local { local } = ir[x] {
            out.insert(ir[local].name.clone());
        }
    });
}

/// `_stmt_reassigns_any`: `s` (deeply) assigns a local whose name is in
/// `names`.
fn stmt_reassigns_name(ir: &Ir, s: StmtId, names: &HashSet<Box<str>>) -> bool {
    reachable_from(ir, s).iter().any(|&d| {
        matches!(ir[d], Stmt::Assign { target, .. }
            if as_local(ir, target).is_some_and(|t| names.contains(&ir[t].name)))
    })
}

/// Gate: any `New` expression.
pub fn string_alloc_optimizer_gate(ctx: &PassCtx) -> bool {
    ctx.ir
        .exprs
        .iter()
        .any(|e| matches!(e, Expr::New { .. }))
}

// ---------------------------------------------------------------------------
// IRStringAllocInliner
// ---------------------------------------------------------------------------

/// Inline single-use `String.__alloc__` results into their consumer
/// (`IRStringAllocInliner`). Pipeline slot: after the alloc optimizer.
pub fn string_alloc_inliner(ctx: &mut PassCtx) -> bool {
    let mut changed = false;
    let blocks: Vec<StmtId> = reachable_stmts(ctx.ir)
        .into_iter()
        .filter(|&s| matches!(ctx.ir[s], Stmt::Block(_)))
        .collect();
    for b in blocks {
        changed |= string_alloc_inline_block(ctx, b);
    }
    changed
}

fn string_alloc_inline_block(ctx: &mut PassCtx, b: StmtId) -> bool {
    let mut changed = false;
    loop {
        let list = stmts_of(ctx.ir, b).to_vec();
        let mut new_stmts: Vec<StmtId> = Vec::with_capacity(list.len());
        let mut i = 0;
        let mut folded = false;
        while i < list.len() {
            if let Some((stmt, consumed)) = try_fold_alloc(ctx, &list, i) {
                new_stmts.push(stmt);
                i += consumed;
                folded = true;
                continue;
            }
            new_stmts.push(list[i]);
            i += 1;
        }
        if !folded {
            break;
        }
        changed = true;
        if let Stmt::Block(l) = &mut ctx.ir.stmts[b.0 as usize] {
            *l = new_stmts;
        }
    }
    changed
}

/// `temp = String.__alloc__(...); use(temp)` -> `use(String.__alloc__(...))`.
fn try_fold_alloc(ctx: &mut PassCtx, statements: &[StmtId], start: usize) -> Option<(StmtId, usize)> {
    if start + 1 >= statements.len() {
        return None;
    }
    let assign = statements[start];
    let (temp, alloc_expr) = assign_local_target(ctx.ir, assign)?;
    if !is_alloc_call(ctx, alloc_expr) {
        return None;
    }
    let use_stmt = statements[start + 1];
    if !alloc_reads_local(ctx.ir, use_stmt, temp) {
        return None;
    }
    // The temp must be dead after the use (the use itself is excluded).
    if alloc_read_after(ctx.ir, &statements[start + 2..], temp) {
        return None;
    }
    // Inline the call into the use.
    let value = clone_expr(ctx.ir, alloc_expr);
    let new_stmt = alloc_substitute(ctx.ir, use_stmt, temp, value);
    adopt_stmt(ctx.ir, new_stmt, &[assign, use_stmt]);
    Some((new_stmt, 2))
}

/// `__alloc__` static call (any class — crashlink checks only the name).
fn is_alloc_call(ctx: &PassCtx, e: ExprId) -> bool {
    let Expr::Call {
        kind: CallKind::Func,
        target: Some(t),
        ..
    } = &ctx.ir[e]
    else {
        return false;
    };
    fun_const(ctx.ir, *t).is_some_and(|f| partial_func_name(ctx.code, f) == "__alloc__")
}

/// `_reads_local`: crashlink's arm list — Assign (target or value),
/// Return, Call, Trace(msg).
fn alloc_reads_local(ir: &Ir, s: StmtId, local: LocalId) -> bool {
    match &ir[s] {
        Stmt::Assign { target, value } => {
            expr_contains_local(ir, *target, local) || expr_contains_local(ir, *value, local)
        }
        Stmt::Return { value } => {
            value.is_some_and(|v| expr_contains_local(ir, v, local))
        }
        Stmt::Expr { expr } => match &ir[*expr] {
            Expr::Call { target, args, .. } => {
                target.is_some_and(|t| expr_contains_local(ir, t, local))
                    || args.iter().any(|&a| expr_contains_local(ir, a, local))
            }
            _ => false,
        },
        Stmt::Trace { msg, .. } => expr_contains_local(ir, *msg, local),
        _ => false,
    }
}

/// `_read_after`: whether anything in `stmts` reads `local` before it is
/// redefined.
fn alloc_read_after(ir: &Ir, stmts: &[StmtId], local: LocalId) -> bool {
    for &s in stmts {
        if alloc_reads_local(ir, s, local) {
            return true;
        }
        if let Some((t, _)) = assign_local_target(ir, s) {
            if local_eq(ir, t, local) {
                return false;
            }
        }
    }
    false
}

/// `_substitute`: rebuild the consuming statement with the call in place of
/// `local` inside call arguments (crashlink replaces only inside `IRCall`s).
fn alloc_substitute(ir: &mut Ir, stmt: StmtId, local: LocalId, value: ExprId) -> StmtId {
    fn replace(ir: &mut Ir, e: ExprId, local: LocalId, value: ExprId) -> ExprId {
        if let Expr::Local { local: l } = ir[e] {
            if local_eq(ir, l, local) {
                return value;
            }
            return e;
        }
        // Rebuild only calls, recursing into their argument list — crashlink's
        // `replace` does not descend into other expression shapes.
        let node = ir[e].clone();
        if let Expr::Call {
            kind,
            target,
            args,
            dynamic_callee,
            receiver_checked,
            omitted_trailing,
        } = node
        {
            let new_args: Vec<ExprId> = args
                .into_iter()
                .map(|a| replace(ir, a, local, value))
                .collect();
            let id = ir.push_expr(Expr::Call {
                kind,
                target,
                args: new_args,
                dynamic_callee,
                receiver_checked,
                omitted_trailing,
            });
            if let Some(op) = ir.expr_src_op(e) {
                ir.set_expr_src_op(id, op);
            }
            id
        } else {
            e
        }
    }

    match ir[stmt].clone() {
        Stmt::Assign { target, value: v } => {
            let nv = replace(ir, v, local, value);
            ir.push_stmt(Stmt::Assign { target, value: nv })
        }
        Stmt::Return { value: Some(v) } => {
            let nv = replace(ir, v, local, value);
            ir.push_stmt(Stmt::Return { value: Some(nv) })
        }
        Stmt::Return { value: None } => stmt,
        Stmt::Trace {
            msg,
            pos,
            extra_args,
        } => {
            let nm = replace(ir, msg, local, value);
            ir.push_stmt(Stmt::Trace {
                msg: nm,
                pos,
                extra_args,
            })
        }
        Stmt::Expr { expr } => {
            let ne = replace(ir, expr, local, value);
            ir.push_stmt(Stmt::Expr { expr: ne })
        }
        _ => stmt,
    }
}

/// Gate: any `Call` expression.
pub fn string_alloc_inliner_gate(ctx: &PassCtx) -> bool {
    ctx.ir
        .exprs
        .iter()
        .any(|e| matches!(e, Expr::Call { .. }))
}

// ---------------------------------------------------------------------------
// IRTraceOptimizer
// ---------------------------------------------------------------------------

/// `func._user_reg_indices`: registers named by debug assigns.
fn trace_user_regs(ctx: &PassCtx) -> HashSet<u32> {
    user_reg_indices(ctx)
}

/// `IRLocal._is_temp`: a register the compiler introduced, not a source
/// variable.
fn is_temp_local(ir: &Ir, user_regs: &HashSet<u32>, l: LocalId) -> bool {
    let reg = ir[l].reg;
    reg != u32::MAX && !user_regs.contains(&reg)
}

/// Position metadata literal: a plain value where possible.
#[derive(Clone)]
enum PosLit {
    Str(Box<str>),
    Int(i32),
}

/// Collapse `haxe.Log.trace` lowering back into `trace(...)` calls
/// (`IRTraceOptimizer`). Pipeline slot: trace slot, before
/// `AnonObjectLiteralOptimizer`.
pub fn trace_optimizer(ctx: &mut PassCtx) -> bool {
    let user_regs = trace_user_regs(ctx);
    let blocks: Vec<StmtId> = reachable_stmts(ctx.ir)
        .into_iter()
        .filter(|&s| matches!(ctx.ir[s], Stmt::Block(_)))
        .collect();
    let mut changed = false;
    for b in blocks {
        // Repeat until the block stops changing (crashlink's `while
        // made_change` loop).
        loop {
            let list = stmts_of(ctx.ir, b).to_vec();
            let mut action: Option<BlockAction> = None;
            for (idx, &stmt) in list.iter().enumerate() {
                match &ctx.ir[stmt] {
                    Stmt::Conditional { .. } => {
                        if let Some(bc) = try_branched_trace(ctx, &list, idx, &user_regs) {
                            action = Some(BlockAction::Branched(bc));
                            break;
                        }
                    }
                    Stmt::Expr { .. } => {
                        // A bare call statement: Stmt::Expr wrapping a Call.
                        let Some(e) = expr_stmt(ctx.ir, stmt) else {
                            continue;
                        };
                        if !matches!(ctx.ir[e], Expr::Call { .. }) {
                            continue;
                        }
                        if let Some((trace_stmt, consumed)) =
                            match_trace_call(ctx, &list, idx, &user_regs)
                        {
                            action = Some(BlockAction::Simple {
                                idx,
                                trace_stmt,
                                consumed,
                            });
                            break;
                        }
                    }
                    _ => {}
                }
            }
            let Some(act) = action else { break };
            changed = true;
            match act {
                BlockAction::Simple {
                    idx,
                    trace_stmt,
                    consumed,
                } => {
                    let list = stmts_of(ctx.ir, b).to_vec();
                    let mut adopted: Vec<StmtId> = consumed.iter().map(|&k| list[k]).collect();
                    adopted.sort_by_key(|s| s.0);
                    adopt_stmt(ctx.ir, trace_stmt, &adopted);
                    let mut new: Vec<StmtId> = Vec::with_capacity(list.len());
                    for (k, &s) in list.iter().enumerate() {
                        if k == idx {
                            new.push(trace_stmt);
                        } else if !consumed.contains(&k) {
                            new.push(s);
                        }
                    }
                    if let Stmt::Block(l) = &mut ctx.ir.stmts[b.0 as usize] {
                        *l = new;
                    }
                }
                BlockAction::Branched(bc) => apply_branched_trace(ctx, b, bc),
            }
        }
    }
    changed
}

enum BlockAction {
    /// Replace `list[idx]` (a bare trace call) with `trace_stmt`, consuming
    /// `consumed` statement indices.
    Simple {
        idx: usize,
        trace_stmt: StmtId,
        consumed: HashSet<usize>,
    },
    /// Collapse a trace hoisted out of an if/else (`_collapse_branched`).
    Branched(BranchedCollapse),
}

/// Everything `_try_branched_trace` proves, applied by [`apply_branched_trace`].
struct BranchedCollapse {
    /// Index of the `Stmt::Conditional` in the outer block.
    idx: usize,
    then_blk: StmtId,
    else_blk: StmtId,
    /// Branch statements kept before the appended trace.
    true_tail: Vec<StmtId>,
    false_tail: Vec<StmtId>,
    msg_true: ExprId,
    msg_false: ExprId,
    pos_true: HashMap<String, PosLit>,
    pos_false: HashMap<String, PosLit>,
    /// How many statements after the conditional the merged call consumed.
    consumed_after: usize,
    /// Statements whose provenance folds into the conditional.
    adopted: Vec<StmtId>,
}

// -- matching -------------------------------------------------------------

/// `_match_trace_call`: build the `Stmt::Trace` for the call at `idx`, plus
/// the indices it consumes.
fn match_trace_call(
    ctx: &mut PassCtx,
    stmts: &[StmtId],
    idx: usize,
    user_regs: &HashSet<u32>,
) -> Option<(StmtId, HashSet<usize>)> {
    let code = ctx.code;
    let ir = &*ctx.ir;
    let call_stmt = stmts[idx];
    let call_expr = expr_stmt(ir, call_stmt)?;
    let Expr::Call { target, args, .. } = &ir[call_expr] else {
        return None;
    };
    if args.len() != 2 {
        return None;
    }
    let callee_defs = trace_callee_defs(code, ir, user_regs, stmts, idx, *target)?;
    let (alloc_idx, pos_targets, alias_defs) =
        resolve_pos_object(code, ir, user_regs, stmts, idx, args[1])?;
    let (fields, field_defs) = collect_pos_fields(ir, stmts, alloc_idx + 1, idx, &pos_targets);
    if !fields.contains_key("fileName") || !fields.contains_key("lineNumber") {
        return None;
    }

    let mut consumed: HashSet<usize> = [idx, alloc_idx]
        .into_iter()
        .chain(callee_defs)
        .chain(alias_defs)
        .chain(field_defs)
        .collect();

    let mut extra_args: Vec<ExprId> = Vec::new();
    let mut fields = fields;
    if let Some(custom) = fields.remove("customParams") {
        let (extras, custom_defs) =
            resolve_custom_params(code, ir, user_regs, stmts, alloc_idx, idx, custom)?;
        extra_args = extras;
        consumed.extend(custom_defs);
        // The argument array is built from throwaway temporaries that now
        // have no reader left.
        sweep_dead_scaffold(code, ir, user_regs, stmts, alloc_idx, idx, &mut consumed);
    }

    let mut pos_info: HashMap<String, PosLit> = HashMap::new();
    for (name, val) in &fields {
        pos_info.insert(name.clone(), literal_value(code, ir, stmts, alloc_idx, idx, *val)?);
    }
    if !is_generated_position(&pos_info) {
        // An explicit position: `trace(msg)` would print the call site's own.
        return None;
    }
    let (msg, msg_def) = resolve_msg(ir, user_regs, stmts, idx, args[0], &consumed);
    if let Some(d) = msg_def {
        consumed.insert(d);
    }

    // `trace(...)` re-reads `haxe.Log.trace` at the call site: collapsing
    // across a rebind would call the wrong function.
    let lo = *consumed.iter().min()?;
    for &k in &stmts[lo..idx] {
        if let Stmt::Assign { target, .. } = ir[k] {
            if let Expr::Field { name, .. } = &ir[target] {
                if &**name == "trace" {
                    return None;
                }
            }
        }
    }
    // The position object must be dead after the call.
    for &t in &pos_targets {
        if let Some(l) = as_local(ir, t) {
            if is_live(code, ir, user_regs, stmts, idx, l, &consumed) {
                return None;
            }
        }
    }

    let pos = pos_map_to_vec(&pos_info);
    let trace_stmt = ctx.ir.push_stmt(Stmt::Trace {
        msg,
        pos,
        extra_args,
    });
    Some((trace_stmt, consumed))
}

/// `_is_log_class`: the expression names `haxe.Log`'s class object. Accepts
/// both the `Const::Type` and `Const::GlobalObj` spellings of a class ref.
fn is_log_class(code: &Bytecode, ir: &Ir, e: ExprId) -> bool {
    let t: Option<RefType> = match &ir[e] {
        Expr::Const {
            value: Const::Type(ty, _),
        } => Some(*ty),
        Expr::Const {
            value: Const::GlobalObj(g),
        } => Some(code[*g]),
        _ => None,
    };
    t.and_then(|t| t.as_obj(code))
        .is_some_and(|o| o.name(code).contains("haxe.$Log"))
}

/// `_find_def`: index of the nearest assignment to `local` before `before`
/// (`==` semantics).
fn find_def(stmts: &[StmtId], ir: &Ir, before: usize, local: LocalId) -> Option<usize> {
    for k in (0..before).rev() {
        let s = stmts[k];
        if let Some((t, _)) = assign_local_target(ir, s) {
            if local_eq(ir, t, local) {
                return Some(k);
            }
        }
    }
    None
}

/// `_trace_callee_defs`: indices of the statements that materialize
/// `haxe.Log.trace`, or None if `target` is not that function.
fn trace_callee_defs(
    code: &Bytecode,
    ir: &Ir,
    user_regs: &HashSet<u32>,
    stmts: &[StmtId],
    before: usize,
    target: Option<ExprId>,
) -> Option<HashSet<usize>> {
    let t = target?;
    match &ir[t] {
        Expr::Field { target: base, name, .. } if &**name == "trace" => {
            if is_log_class(code, ir, *base) {
                return Some(HashSet::new());
            }
            if let Some(b) = as_local(ir, *base) {
                if is_temp_local(ir, user_regs, b) {
                    if let Some(bi) = find_def(stmts, ir, before, b) {
                        if let Stmt::Assign { value, .. } = ir[stmts[bi]] {
                            if is_log_class(code, ir, value) {
                                return Some([bi].into_iter().collect());
                            }
                        }
                    }
                }
            }
            None
        }
        Expr::Local { local } if is_temp_local(ir, user_regs, *local) => {
            let fi = find_def(stmts, ir, before, *local)?;
            let Stmt::Assign { value, .. } = ir[stmts[fi]] else {
                return None;
            };
            let mut inner = trace_callee_defs(code, ir, user_regs, stmts, fi, Some(value))?;
            inner.insert(fi);
            Some(inner)
        }
        _ => None,
    }
}

/// `_is_pos_alloc`: the allocation of trace's implicit position argument,
/// either an untyped DynObj or a PosInfos virtual.
fn is_pos_alloc(code: &Bytecode, ir: &Ir, e: ExprId) -> bool {
    let Expr::New { ty, .. } = &ir[e] else {
        return false;
    };
    match &code[*ty] {
        Type::DynObj => true,
        Type::Virtual { fields } => ["fileName", "lineNumber"]
            .iter()
            .all(|n| fields.iter().any(|f| &*f.name(code) == *n)),
        _ => false,
    }
}

/// `_resolve_pos_object`: follow the position argument back to its
/// allocation. Returns the allocation index, every local the object is
/// reachable through, and the indices of the alias assignments walked.
fn resolve_pos_object(
    code: &Bytecode,
    ir: &Ir,
    user_regs: &HashSet<u32>,
    stmts: &[StmtId],
    before: usize,
    expr: ExprId,
) -> Option<(usize, Vec<ExprId>, HashSet<usize>)> {
    let mut alias_defs: HashSet<usize> = HashSet::new();
    let mut targets: Vec<ExprId> = Vec::new();
    let mut e = expr;
    let mut before = before;
    loop {
        match &ir[e] {
            Expr::Cast { expr: inner, .. } => {
                e = *inner;
                continue;
            }
            Expr::Local { local } if is_temp_local(ir, user_regs, *local) => {
                targets.push(e);
                let di = find_def(stmts, ir, before, *local)?;
                let Stmt::Assign { value, .. } = ir[stmts[di]] else {
                    return None;
                };
                if is_pos_alloc(code, ir, value) {
                    return Some((di, targets, alias_defs));
                }
                match &ir[value] {
                    Expr::Cast { .. } | Expr::Local { .. } => {
                        alias_defs.insert(di);
                        before = di;
                        e = value;
                        continue;
                    }
                    _ => return None,
                }
            }
            _ => return None,
        }
    }
}

/// `_collect_pos_fields`: field assignments to the position object between
/// `start` and `end` (`==` semantics on the base).
fn collect_pos_fields(
    ir: &Ir,
    stmts: &[StmtId],
    start: usize,
    end: usize,
    targets: &[ExprId],
) -> (HashMap<String, ExprId>, HashSet<usize>) {
    let tset: HashSet<LocalId> = targets.iter().filter_map(|&t| as_local(ir, t)).collect();
    let mut fields = HashMap::new();
    let mut defs = HashSet::new();
    for k in start..end {
        let s = stmts[k];
        if let Stmt::Assign { target, value } = ir[s] {
            if let Expr::Field {
                target: base, name, ..
            } = &ir[target]
            {
                if as_local(ir, *base).is_some_and(|b| {
                    tset.iter().any(|&t| local_eq(ir, b, t))
                }) {
                    fields.insert(name.to_string(), value);
                    defs.insert(k);
                }
            }
        }
    }
    (fields, defs)
}

/// `_literal_value`: reduce position metadata to plain values where
/// possible. Returns None for values this IR cannot represent in
/// [`PosValue`] (crashlink keeps the expression; we must bail instead —
/// every required field is checked for constness downstream anyway).
fn literal_value(
    code: &Bytecode,
    ir: &Ir,
    stmts: &[StmtId],
    start: usize,
    end: usize,
    expr: ExprId,
) -> Option<PosLit> {
    match &ir[expr] {
        Expr::Const { value } => const_to_poslit(code, value),
        Expr::Local { local } => {
            if let Some(di) = find_def(stmts, ir, end, *local) {
                if di >= start {
                    if let Stmt::Assign { value, .. } = ir[stmts[di]] {
                        if let Expr::Const { value: c } = &ir[value] {
                            return const_to_poslit(code, c);
                        }
                    }
                }
            }
            None
        }
        _ => None,
    }
}

/// A [`Const`] payload as position metadata.
fn const_to_poslit(code: &Bytecode, c: &Const) -> Option<PosLit> {
    Some(match c {
        Const::Str(r) => PosLit::Str(code[*r].to_string().into_boxed_str()),
        Const::GlobalStr(s) => PosLit::Str(s.clone()),
        Const::Int(i) => PosLit::Int(*i),
        Const::Bool(b) => PosLit::Int(*b as i32),
        _ => return None,
    })
}

/// `_is_generated_position`: every field a constant, a string but for the
/// line.
fn is_generated_position(pos_info: &HashMap<String, PosLit>) -> bool {
    matches!(pos_info.get("lineNumber"), Some(PosLit::Int(_)))
        && ["fileName", "className", "methodName"]
            .iter()
            .all(|n| matches!(pos_info.get(*n), Some(PosLit::Str(_))))
}

/// `_is_array_dyn_alloc`: `ArrayDyn.alloc(...)` call.
fn is_array_dyn_alloc(code: &Bytecode, ir: &Ir, e: ExprId) -> bool {
    let Expr::Call { args, target, .. } = &ir[e] else {
        return false;
    };
    if args.is_empty() {
        return false;
    }
    let Some(f) = target.and_then(|t| fun_const(ir, t)) else {
        return false;
    };
    full_func_name(code, f).ends_with("ArrayDyn.alloc")
}

/// `_resolve_custom_params`: recover `trace(msg, a, b)`'s extra arguments
/// from the customParams array HL builds for them.
fn resolve_custom_params(
    code: &Bytecode,
    ir: &Ir,
    _user_regs: &HashSet<u32>,
    stmts: &[StmtId],
    start: usize,
    end: usize,
    expr: ExprId,
) -> Option<(Vec<ExprId>, HashSet<usize>)> {
    let mut consumed = HashSet::new();
    let mut e = expr;
    let mut before = end;
    loop {
        match &ir[e] {
            Expr::Cast { expr: inner, .. } => {
                e = *inner;
                continue;
            }
            Expr::ArrayLiteral { elements, .. } => {
                return Some((elements.clone(), consumed));
            }
            Expr::Local { local } => {
                let di = find_def(stmts, ir, before, *local)?;
                if di <= start {
                    return None;
                }
                let Stmt::Assign { value, .. } = ir[stmts[di]] else {
                    return None;
                };
                consumed.insert(di);
                before = di;
                e = value;
                continue;
            }
            _ if is_array_dyn_alloc(code, ir, e) => {
                let Expr::Call { args, .. } = &ir[e] else {
                    return None;
                };
                e = args[0];
                continue;
            }
            _ => return None,
        }
    }
}

/// `_SCAFFOLD_EXPRS`: expression shapes HL emits while materializing
/// trace's argument array.
fn is_scaffold_expr(ir: &Ir, e: ExprId) -> bool {
    matches!(
        ir[e],
        Expr::Const { .. }
            | Expr::Cast { .. }
            | Expr::Local { .. }
            | Expr::RefNew { .. }
            | Expr::ArrayLiteral { .. }
    )
}

/// `_sweep_dead_scaffold`: consume window temporaries that no surviving
/// statement reads.
fn sweep_dead_scaffold(
    code: &Bytecode,
    ir: &Ir,
    user_regs: &HashSet<u32>,
    stmts: &[StmtId],
    start: usize,
    end: usize,
    consumed: &mut HashSet<usize>,
) {
    // A temp can only be seen dead once its own consumers are consumed, so
    // repeat until the window stops shrinking.
    loop {
        let mut changed = false;
        for k in start + 1..end {
            if consumed.contains(&k) {
                continue;
            }
            let s = stmts[k];
            let Some((t, v)) = assign_local_target(ir, s) else {
                continue;
            };
            if !is_temp_local(ir, user_regs, t) || !is_scaffold_expr(ir, v) {
                continue;
            }
            if is_live(code, ir, user_regs, stmts, k, t, consumed) {
                continue;
            }
            consumed.insert(k);
            changed = true;
        }
        if !changed {
            break;
        }
    }
}

/// `_is_live`: whether the value assigned at `def_idx` still has a reader.
fn is_live(
    code: &Bytecode,
    ir: &Ir,
    user_regs: &HashSet<u32>,
    stmts: &[StmtId],
    def_idx: usize,
    local: LocalId,
    consumed: &HashSet<usize>,
) -> bool {
    for k in def_idx + 1..stmts.len() {
        if consumed.contains(&k) {
            continue;
        }
        if let Some(t) = scan_local(code, ir, user_regs, stmts[k], local) {
            return t;
        }
    }
    false
}

/// `_scan_local`: first interaction `stmt` has with `local`, in execution
/// order. `Some(true)`: read before any redefinition. `Some(false)`:
/// redefined without being read. `None`: untouched.
fn scan_local(
    code: &Bytecode,
    ir: &Ir,
    user_regs: &HashSet<u32>,
    s: StmtId,
    local: LocalId,
) -> Option<bool> {
    match &ir[s] {
        Stmt::Assign { target, value } => {
            if expr_contains_local(ir, *value, local) {
                return Some(true);
            }
            if let Some(t) = as_local(ir, *target) {
                return if local_eq(ir, t, local) {
                    Some(false)
                } else {
                    None
                };
            }
            // Storing through the local (field or element write) reads it.
            if expr_contains_local(ir, *target, local) {
                Some(true)
            } else {
                None
            }
        }
        Stmt::Block(list) => {
            for &c in list {
                if let Some(t) = scan_local(code, ir, user_regs, c, local) {
                    return Some(t);
                }
            }
            None
        }
        Stmt::Conditional {
            cond,
            then_blk,
            else_blk,
        } => {
            if expr_contains_local(ir, *cond, local) {
                return Some(true);
            }
            let tt = scan_local(code, ir, user_regs, *then_blk, local);
            let ff = scan_local(code, ir, user_regs, *else_blk, local);
            if tt == Some(true) || ff == Some(true) {
                return Some(true);
            }
            // Only a redefinition on every path can be relied on.
            if tt == Some(false) && ff == Some(false) {
                return Some(false);
            }
            None
        }
        Stmt::While { cond, body, .. } => {
            if expr_contains_local(ir, *cond, local) {
                return Some(true);
            }
            // A zero-trip loop redefines nothing, so the body can only add
            // reads: only an actual read counts (a kill is not guaranteed).
            if scan_local(code, ir, user_regs, *body, local) == Some(true) {
                Some(true)
            } else {
                None
            }
        }
        Stmt::PrimitiveLoop { cond, body } => {
            // The condition is a block evaluated each iteration: `_reads_local`
            // over it counts any read (a kill there is not guaranteed).
            if stmt_reads_local_eq(ir, *cond, local) {
                return Some(true);
            }
            if scan_local(code, ir, user_regs, *body, local) == Some(true) {
                Some(true)
            } else {
                None
            }
        }
        _ => {
            // Switches, try/catch, for-loops and anything else carrying
            // blocks: non-block children evaluated before them are reads,
            // and a redefinition inside one arm is not guaranteed to happen,
            // so it never counts as a kill.
            let children = ir.child_stmts(s);
            let nested: Vec<StmtId> = children
                .iter()
                .copied()
                .filter(|&c| matches!(ir[c], Stmt::Block(_)))
                .collect();
            // Non-block children: expression children plus bare local
            // mentions (loop element, catch binding, pattern bindings).
            let mut i = 0;
            while let Some(e) = stmt_expr(&ir[s], i) {
                if expr_contains_local(ir, e, local) {
                    return Some(true);
                }
                i += 1;
            }
            for l in stmt_child_locals(ir, s) {
                if local_eq(ir, l, local) {
                    return Some(true);
                }
            }
            if !nested.is_empty() {
                return if nested
                    .iter()
                    .any(|&b| scan_local(code, ir, user_regs, b, local) == Some(true))
                {
                    Some(true)
                } else {
                    None
                };
            }
            // No nested blocks: a deep read is the only possible interaction.
            if stmt_reads_local_eq(ir, s, local) {
                Some(true)
            } else {
                None
            }
        }
    }
}

/// Bare local children of `s` that crashlink's `get_children` exposes as
/// plain `IRLocal` nodes (loop element, main catch binding, enum pattern
/// bindings). Extra-catch locals are not children in crashlink either.
fn stmt_child_locals(ir: &Ir, s: StmtId) -> Vec<LocalId> {
    match &ir[s] {
        Stmt::ForEach { elem, .. } | Stmt::IntRange { elem, .. } => vec![*elem],
        Stmt::TryCatch { catch_local, .. } => catch_local.iter().copied().collect(),
        Stmt::Switch { enum_patterns, .. } => {
            let mut out = Vec::new();
            for (_, pat) in enum_patterns {
                pattern_locals(pat, &mut out);
            }
            out
        }
        _ => Vec::new(),
    }
}

/// Locals bound by an enum pattern, depth-first.
fn pattern_locals(pat: &EnumPattern, out: &mut Vec<LocalId>) {
    for (_, slot) in &pat.slots {
        match slot {
            EnumPatternSlot::Local(l) => out.push(*l),
            EnumPatternSlot::Literal(_) => {}
            EnumPatternSlot::Pattern(p) => pattern_locals(p, out),
        }
    }
}

/// `_resolve_msg`: inline the compiler temp holding the traced value when
/// its only role is to carry that value into the call.
fn resolve_msg(
    ir: &Ir,
    user_regs: &HashSet<u32>,
    stmts: &[StmtId],
    idx: usize,
    msg: ExprId,
    consumed: &HashSet<usize>,
) -> (ExprId, Option<usize>) {
    let Some(l) = as_local(ir, msg) else {
        return (msg, None);
    };
    if !is_temp_local(ir, user_regs, l) {
        return (msg, None);
    }
    let Some(di) = find_def(stmts, ir, idx, l) else {
        return (msg, None);
    };
    // Everything between the definition and the call must belong to the
    // trace scaffolding.
    if (di + 1..idx).any(|k| !consumed.contains(&k)) {
        return (msg, None);
    }
    let Stmt::Assign { value, .. } = ir[stmts[di]] else {
        return (msg, None);
    };
    (value, Some(di))
}

// -- branch-merged calls ----------------------------------------------------

/// `_collapse_branched` matcher: a trace whose call was hoisted out of an
/// if/else.
fn try_branched_trace(
    ctx: &PassCtx,
    stmts: &[StmtId],
    idx: usize,
    user_regs: &HashSet<u32>,
) -> Option<BranchedCollapse> {
    let code = ctx.code;
    let ir = &*ctx.ir;
    let Stmt::Conditional {
        then_blk, else_blk, ..
    } = ir[stmts[idx]]
    else {
        return None;
    };
    let true_stmts = stmts_of(ir, then_blk).to_vec();
    let false_stmts = stmts_of(ir, else_blk).to_vec();

    let (true_tail, fun_t, temp_t, pos_t) = match_trace_prep(code, ir, &true_stmts)?;
    let (false_tail, fun_f, temp_f, pos_f) = match_trace_prep(code, ir, &false_stmts)?;
    if !local_eq(ir, fun_t, fun_f) || !local_eq(ir, temp_t, temp_f) {
        return None;
    }

    let mut j = idx + 1;
    let mut shared_pos: HashMap<String, PosLit> = HashMap::new();
    while j < stmts.len() {
        let s = stmts[j];
        if let Stmt::Assign { target, value } = ir[s] {
            if let Expr::Field {
                target: base, name, ..
            } = &ir[target]
            {
                if as_local(ir, *base).is_some_and(|b| local_eq(ir, b, temp_t)) {
                    if let Expr::Const { value: c } = &ir[value] {
                        if let Some(lit) = const_to_poslit(code, c) {
                            shared_pos.insert(name.to_string(), lit);
                            j += 1;
                            continue;
                        }
                    }
                }
            }
        }
        break;
    }
    if j >= stmts.len() {
        return None;
    }

    let call_stmt = stmts[j];
    let Some(call_expr) = expr_stmt(ir, call_stmt) else {
        return None;
    };
    let Expr::Call { target, args, .. } = &ir[call_expr] else {
        return None;
    };
    if args.len() != 2 {
        return None;
    }
    let last_arg = args[1];
    let is_our_var = as_local(ir, last_arg).is_some_and(|l| local_eq(ir, l, temp_t))
        || matches!(&ir[last_arg], Expr::Cast { expr, .. }
            if as_local(ir, *expr).is_some_and(|l| local_eq(ir, l, temp_t)));
    if !is_our_var {
        return None;
    }

    let Some(te) = *target else {
        return None;
    };
    let target_ok = as_local(ir, te).is_some_and(|l| local_eq(ir, l, fun_t))
        || trace_callee_defs(code, ir, user_regs, stmts, j, Some(te)).is_some();
    if !target_ok {
        return None;
    }

    let msg_arg = args[0];
    let mut msg_true = msg_arg;
    let mut msg_false = msg_arg;
    if let Some(l) = as_local(ir, msg_arg) {
        if let Some(v) = resolve_local_value(ir, &true_stmts, l) {
            msg_true = v;
        }
        if let Some(v) = resolve_local_value(ir, &false_stmts, l) {
            msg_false = v;
        }
    }

    let mut final_t = pos_t;
    final_t.extend(shared_pos.iter().map(|(k, v)| (k.clone(), v.clone())));
    let mut final_f = pos_f;
    final_f.extend(shared_pos);

    Some(BranchedCollapse {
        idx,
        then_blk,
        else_blk,
        true_tail,
        false_tail,
        msg_true,
        msg_false,
        pos_true: final_t,
        pos_false: final_f,
        consumed_after: j - idx,
        adopted: stmts[idx + 1..=j].to_vec(),
    })
}

/// `_match_trace_prep`: match a branch that ends with the position-object
/// setup but has no call of its own. Returns (statements before the pattern,
/// fun local, temp local, position info).
fn match_trace_prep(
    code: &Bytecode,
    ir: &Ir,
    stmts: &[StmtId],
) -> Option<(Vec<StmtId>, LocalId, LocalId, HashMap<String, PosLit>)> {
    let mut new_idx = None;
    let mut temp_local = None;
    for (k, &s) in stmts.iter().enumerate() {
        if let Some((t, v)) = assign_local_target(ir, s) {
            if is_pos_alloc(code, ir, v) {
                new_idx = Some(k);
                temp_local = Some(t);
                break;
            }
        }
    }
    let (new_idx, temp_local) = new_idx.zip(temp_local)?;

    // The `fun = ...trace` assign is the nearest local=Field assign before
    // the allocation.
    let mut fun_local = None;
    for k in (0..new_idx).rev() {
        let s = stmts[k];
        if let Some((t, v)) = assign_local_target(ir, s) {
            if let Expr::Field { name, .. } = &ir[v] {
                if &**name == "trace" {
                    fun_local = Some(t);
                }
                break;
            }
        }
    }
    let fun_local = fun_local?;

    let mut pos_info: HashMap<String, PosLit> = HashMap::new();
    let mut aliases: Vec<LocalId> = vec![temp_local];
    let mut j = new_idx + 1;
    while j < stmts.len() {
        let s = stmts[j];
        if let Stmt::Assign { target, value } = ir[s] {
            // Field assigns on any alias of the position object.
            if let Expr::Field {
                target: base, name, ..
            } = &ir[target]
            {
                let base_local = as_local(ir, *base);
                if base_local.is_some_and(|b| aliases.iter().any(|&a| local_eq(ir, a, b))) {
                    if let Expr::Const { value: c } = &ir[value] {
                        let lit = const_to_poslit(code, c)?;
                        pos_info.insert(name.to_string(), lit);
                        j += 1;
                        continue;
                    }
                }
            }
            // The branch may end by casting the built object into the local
            // the hoisted call reads from.
            if let Some(tl) = as_local(ir, target) {
                if let Expr::Cast { expr: inner, .. } = &ir[value] {
                    if as_local(ir, *inner)
                        .is_some_and(|b| aliases.iter().any(|&a| local_eq(ir, a, b)))
                    {
                        aliases.push(tl);
                        j += 1;
                        continue;
                    }
                }
            }
        }
        break;
    }
    if j != stmts.len() {
        return None;
    }

    Some((stmts[..new_idx].to_vec(), fun_local, *aliases.last()?, pos_info))
}

/// `_resolve_local_value`: the most recent assignment to `local` within
/// `stmts`, searching from the end.
fn resolve_local_value(ir: &Ir, stmts: &[StmtId], local: LocalId) -> Option<ExprId> {
    for &s in stmts.iter().rev() {
        if let Some((t, v)) = assign_local_target(ir, s) {
            if local_eq(ir, t, local) {
                return Some(v);
            }
        }
    }
    None
}

/// Apply a [`BranchedCollapse`]: rewrite both branch tails and drop the
/// shared position-field assigns + hoisted call.
fn apply_branched_trace(ctx: &mut PassCtx, b: StmtId, bc: BranchedCollapse) {
    let ir = &*ctx.ir;
    let old_true = stmts_of(ir, bc.then_blk).to_vec();
    let old_false = stmts_of(ir, bc.else_blk).to_vec();
    let true_trace = ctx.ir.push_stmt(Stmt::Trace {
        msg: bc.msg_true,
        pos: pos_map_to_vec(&bc.pos_true),
        extra_args: Vec::new(),
    });
    let false_trace = ctx.ir.push_stmt(Stmt::Trace {
        msg: bc.msg_false,
        pos: pos_map_to_vec(&bc.pos_false),
        extra_args: Vec::new(),
    });
    adopt_stmt(ctx.ir, true_trace, &old_true[bc.true_tail.len()..]);
    adopt_stmt(ctx.ir, false_trace, &old_false[bc.false_tail.len()..]);

    let mut new_true = bc.true_tail.clone();
    new_true.push(true_trace);
    let mut new_false = bc.false_tail.clone();
    new_false.push(false_trace);
    if let Stmt::Block(l) = &mut ctx.ir.stmts[bc.then_blk.0 as usize] {
        *l = new_true;
    }
    if let Stmt::Block(l) = &mut ctx.ir.stmts[bc.else_blk.0 as usize] {
        *l = new_false;
    }

    // The conditional adopts the consumed statements' provenance.
    let cond_stmt = stmts_of(ctx.ir, b).get(bc.idx).copied();
    if let Some(c) = cond_stmt {
        adopt_stmt(ctx.ir, c, &bc.adopted);
    }
    let list = stmts_of(ctx.ir, b).to_vec();
    let mut new: Vec<StmtId> = list[..=bc.idx].to_vec();
    new.extend_from_slice(&list[bc.idx + 1 + bc.consumed_after..]);
    if let Stmt::Block(l) = &mut ctx.ir.stmts[b.0 as usize] {
        *l = new;
    }
}

/// `pos_info` map -> the `Vec<(PosField, PosValue)>` `Stmt::Trace` stores.
fn pos_map_to_vec(map: &HashMap<String, PosLit>) -> Vec<(PosField, PosValue)> {
    let mut keys: Vec<&String> = map.keys().collect();
    keys.sort();
    keys.into_iter()
        .map(|k| {
            let v = match map.get(k).unwrap() {
                PosLit::Str(s) => PosValue::Str(s.clone()),
                PosLit::Int(i) => PosValue::Int(*i),
            };
            (pos_field(k), v)
        })
        .collect()
}

fn pos_field(name: &str) -> PosField {
    match name {
        "fileName" => PosField::FileName,
        "lineNumber" => PosField::LineNumber,
        "className" => PosField::ClassName,
        "methodName" => PosField::MethodName,
        other => PosField::Custom(other.into()),
    }
}

/// Gate: any conditional or expression statement (cheap).
pub fn trace_optimizer_gate(ctx: &PassCtx) -> bool {
    ctx.ir
        .stmts
        .iter()
        .any(|s| matches!(s, Stmt::Conditional { .. } | Stmt::Expr { .. }))
}

// ---------------------------------------------------------------------------
// IRStringConcatFolder
// ---------------------------------------------------------------------------

/// Fold chained string-concat temporaries into a single inline expression
/// (`IRStringConcatFolder`). Pipeline slot: late string slot.
pub fn string_concat_folder(ctx: &mut PassCtx) -> bool {
    let blocks: Vec<StmtId> = reachable_stmts(ctx.ir)
        .into_iter()
        .filter(|&s| matches!(ctx.ir[s], Stmt::Block(_)))
        .collect();
    let mut changed = false;
    for b in blocks {
        // Repeat until the block stops changing.
        loop {
            let list = stmts_of(ctx.ir, b).to_vec();
            let mut new_statements: Vec<StmtId> = Vec::with_capacity(list.len());
            let mut i = 0;
            let mut folded = false;
            while i < list.len() {
                if let Some((folded_stmts, consumed, absorbed)) =
                    try_fold_concat_temp(ctx, &list, i)
                {
                    if !absorbed.is_empty() {
                        new_statements.retain(|s| !absorbed.contains(s));
                    }
                    new_statements.extend(folded_stmts);
                    i += consumed;
                    folded = true;
                    continue;
                }
                new_statements.push(list[i]);
                i += 1;
            }
            if !folded {
                break;
            }
            changed = true;
            if let Stmt::Block(l) = &mut ctx.ir.stmts[b.0 as usize] {
                *l = new_statements;
            }
        }
    }
    changed
}

/// `_try_fold_concat_temp`: fold `temp = init; temp = __add__(temp, x); ...
/// use(temp)` into a single expression at the use site.
fn try_fold_concat_temp(
    ctx: &mut PassCtx,
    statements: &[StmtId],
    start: usize,
) -> Option<(Vec<StmtId>, usize, HashSet<StmtId>)> {
    if start >= statements.len() {
        return None;
    }
    let first = statements[start];
    let (temp, init_expr) = assign_local_target(ctx.ir, first)?;
    if !is_string_expr(ctx, init_expr) {
        return None;
    }

    // Collect the chain of `temp = String.__add__(temp, rhs)` assignments,
    // stepping over the pure temp definitions that feed them.
    let mut live: HashMap<Box<str>, (usize, ExprId)> = HashMap::new();
    let mut used_defs: HashSet<usize> = HashSet::new();
    // The first appended value is computed before the chain opens, so the
    // run of pure temp definitions leading up to it counts as chain input.
    let mut prelude = start as isize - 1;
    while prelude >= 0 {
        let s = statements[prelude as usize];
        if !is_movable(ctx, s) {
            break;
        }
        let (t, v) = assign_local_target(ctx.ir, s)?;
        live.entry(ctx.ir[t].name.clone()).or_insert((prelude as usize, v));
        prelude -= 1;
    }
    let mut parts: Vec<ExprId> = vec![resolve_part(ctx, init_expr, &mut live, &mut used_defs)];

    let mut i = start + 1;
    while i < statements.len() {
        let stmt = statements[i];
        if let Some((t, v)) = assign_local_target(ctx.ir, stmt) {
            if local_eq(ctx.ir, t, temp) {
                if !is_string_add_with_temp(ctx, v, temp) {
                    break;
                }
                let Expr::Call { args, .. } = &ctx.ir[v] else {
                    break;
                };
                if args.len() != 2 || expr_contains_local(ctx.ir, args[1], temp) {
                    break;
                }
                parts.push(resolve_part(ctx, args[1], &mut live, &mut used_defs));
                i += 1;
                continue;
            }
        }
        if concat_stmt_reads_local(ctx, stmt, temp)
            || concat_stmt_assigns_local(ctx, stmt, temp)
        {
            break;
        }
        // A temp definition feeding the chain is normally required to be
        // side-effect free. A *read* (field/array access) that can throw is
        // different: its temp is resolved into the very next chain link,
        // which evaluates it at exactly the same point — so it may be
        // absorbed rather than treated as a chain break.
        let mut absorbable = false;
        if !is_movable(ctx, stmt) {
            if let Some((t, v)) = assign_local_target(ctx.ir, stmt) {
                absorbable = is_var_temp_name(&ctx.ir[t].name)
                    && is_absorbable_read_def(ctx, v)
                    && read_reaches_next_add(ctx, statements, i, temp, t);
            }
            if !absorbable {
                break;
            }
        }
        let (t, v) = assign_local_target(ctx.ir, stmt)?;
        live.insert(ctx.ir[t].name.clone(), (i, v));
        i += 1;
    }

    if parts.len() == 1 {
        return None; // No concat happened.
    }
    let add_f = find_string_add(ctx)?;

    // Find the single use of `temp` after the chain.
    let mut use_idx: Option<usize> = None;
    let mut tail_part: Option<ExprId> = None;
    for j in i..statements.len() {
        let stmt = statements[j];
        // A statement that overwrites the temp without reading its old value
        // ends the chain's lifetime.
        if concat_stmt_assigns_local(ctx, stmt, temp) && !concat_value_reads_local(ctx, stmt, temp)
        {
            break;
        }
        if concat_stmt_reads_local(ctx, stmt, temp) {
            if use_idx.is_some() {
                return None;
            }
            match &ctx.ir[stmt] {
                Stmt::Trace { msg, .. } if is_local_eq(ctx.ir, *msg, temp) => {
                    use_idx = Some(j);
                }
                Stmt::Trace { msg, .. } if is_string_add_with_temp(ctx, *msg, temp) => {
                    use_idx = Some(j);
                    let Expr::Call { args, .. } = &ctx.ir[*msg] else {
                        return None;
                    };
                    tail_part = Some(resolve_part(ctx, args[1], &mut live, &mut used_defs));
                }
                Stmt::Assign { value, .. } if is_local_eq(ctx.ir, *value, temp) => {
                    use_idx = Some(j);
                }
                Stmt::Assign { value, .. } if is_string_add_with_temp(ctx, *value, temp) => {
                    use_idx = Some(j);
                    let Expr::Call { args, .. } = &ctx.ir[*value] else {
                        return None;
                    };
                    tail_part = Some(resolve_part(ctx, args[1], &mut live, &mut used_defs));
                }
                Stmt::Expr { expr } if matches!(ctx.ir[*expr], Expr::Call { .. }) => {
                    // Any single consumer works — `Sys.println(s)` and
                    // `return s` end just as many chains as `trace(s)`.
                    use_idx = Some(j);
                }
                Stmt::Assign { .. } | Stmt::Return { .. } | Stmt::Trace { .. } => {
                    use_idx = Some(j);
                }
                _ => return None,
            }
        } else if use_idx.is_none() && is_movable(ctx, stmt) {
            let (t, v) = assign_local_target(ctx.ir, stmt)?;
            live.insert(ctx.ir[t].name.clone(), (j, v));
        } else if use_idx.is_none() {
            // The fold replaces everything up to the use: a statement that
            // is not a movable definition would be dropped, or reordered
            // against the chain.
            return None;
        }
    }

    let use_idx = use_idx?;
    let use_stmt = statements[use_idx];
    let mut all_parts = parts;
    if let Some(t) = tail_part {
        all_parts.push(t);
    }
    let folded = fold_concat(ctx, &all_parts, add_f);
    // Moving the reads to the use site is only faithful while nothing in
    // the window reassigns what they read.
    if window_rebinds_reads(ctx, folded, statements, start, use_idx, &used_defs) {
        return None;
    }

    let new_use = if tail_part.is_some() {
        match &ctx.ir[use_stmt] {
            Stmt::Trace {
                pos, extra_args, ..
            } => ctx.ir.push_stmt(Stmt::Trace {
                msg: folded,
                pos: pos.clone(),
                extra_args: extra_args.clone(),
            }),
            Stmt::Assign { target, .. } => {
                let target = *target;
                ctx.ir.push_stmt(Stmt::Assign {
                    target,
                    value: folded,
                })
            }
            _ => return None,
        }
    } else {
        substitute_use(ctx, use_stmt, temp, folded)?
    };

    // Definitions the fold absorbed disappear; the rest keep their order,
    // and only those with a reader left are worth emitting.
    let mut live_sorted: Vec<(usize, ExprId)> = live.values().copied().collect();
    live_sorted.sort_by_key(|x| x.0);
    let mut surviving: Vec<StmtId> = Vec::new();
    for (index, _) in live_sorted {
        if used_defs.contains(&index) || !(start <= index && index < use_idx) {
            continue;
        }
        let def_stmt = statements[index];
        let Some((dt, _)) = assign_local_target(ctx.ir, def_stmt) else {
            continue;
        };
        if read_after(ctx, statements, use_idx, dt) || concat_value_reads_local(ctx, new_use, dt) {
            surviving.push(def_stmt);
        }
    }
    let mut used_sorted: Vec<usize> = used_defs.iter().copied().collect();
    used_sorted.sort_unstable();
    let mut adopted: Vec<StmtId> = statements[start..=use_idx].to_vec();
    adopted.extend(used_sorted.iter().map(|&u| statements[u]));
    adopt_stmt(ctx.ir, new_use, &adopted);
    let absorbed: HashSet<StmtId> = used_sorted
        .iter()
        .filter(|&&u| u < start)
        .map(|&u| statements[u])
        .collect();
    surviving.push(new_use);
    Some((surviving, use_idx - start + 1, absorbed))
}

/// The expression is exactly the local `local` (`==` semantics).
fn is_local_eq(ir: &Ir, e: ExprId, local: LocalId) -> bool {
    as_local(ir, e).is_some_and(|l| local_eq(ir, l, local))
}

/// `_resolve_part`: substitute the temps an appended value reads with their
/// live values.
fn resolve_part(
    ctx: &mut PassCtx,
    e: ExprId,
    live: &mut HashMap<Box<str>, (usize, ExprId)>,
    used_defs: &mut HashSet<usize>,
) -> ExprId {
    if let Expr::Local { local } = ctx.ir[e] {
        if let Some(&(index, value)) = live.get(&ctx.ir[local].name) {
            used_defs.insert(index);
            return resolve_part(ctx, value, live, used_defs);
        }
        return e;
    }
    match &ctx.ir[e] {
        Expr::Call { .. } => {
            let node = ctx.ir[e].clone();
            let Expr::Call {
                kind,
                target,
                args,
                dynamic_callee,
                receiver_checked,
                omitted_trailing,
            } = node
            else {
                unreachable!()
            };
            let new_args: Vec<ExprId> = args
                .into_iter()
                .map(|a| resolve_part(ctx, a, live, used_defs))
                .collect();
            let id = ctx.ir.push_expr(Expr::Call {
                kind,
                target,
                args: new_args,
                dynamic_callee,
                receiver_checked,
                omitted_trailing,
            });
            if let Some(op) = ctx.ir.expr_src_op(e) {
                ctx.ir.set_expr_src_op(id, op);
            }
            id
        }
        Expr::StringConvert { .. } => {
            let Expr::StringConvert { value } = ctx.ir[e] else {
                unreachable!()
            };
            let nv = resolve_part(ctx, value, live, used_defs);
            let id = ctx.ir.push_expr(Expr::StringConvert { value: nv });
            if let Some(op) = ctx.ir.expr_src_op(e) {
                ctx.ir.set_expr_src_op(id, op);
            }
            id
        }
        Expr::Cast { .. } => {
            let Expr::Cast {
                target_ty,
                expr,
                untyped,
                unsafe_,
            } = ctx.ir[e]
            else {
                unreachable!()
            };
            let ne = resolve_part(ctx, expr, live, used_defs);
            let id = ctx.ir.push_expr(Expr::Cast {
                target_ty,
                expr: ne,
                untyped,
                unsafe_,
            });
            if let Some(op) = ctx.ir.expr_src_op(e) {
                ctx.ir.set_expr_src_op(id, op);
            }
            id
        }
        _ => e,
    }
}

/// `_substitute_use`: rebuild the consuming statement with the folded
/// string in place.
fn substitute_use(
    ctx: &mut PassCtx,
    stmt: StmtId,
    temp: LocalId,
    value: ExprId,
) -> Option<StmtId> {
    fn replace(ctx: &mut PassCtx, e: ExprId, temp: LocalId, value: ExprId) -> ExprId {
        if is_local_eq(ctx.ir, e, temp) {
            return value;
        }
        let node = ctx.ir[e].clone();
        match node {
            Expr::Call {
                kind,
                target,
                args,
                dynamic_callee,
                receiver_checked,
                omitted_trailing,
            } => {
                let new_args: Vec<ExprId> = args
                    .into_iter()
                    .map(|a| replace(ctx, a, temp, value))
                    .collect();
                let id = ctx.ir.push_expr(Expr::Call {
                    kind,
                    target,
                    args: new_args,
                    dynamic_callee,
                    receiver_checked,
                    omitted_trailing,
                });
                if let Some(op) = ctx.ir.expr_src_op(e) {
                    ctx.ir.set_expr_src_op(id, op);
                }
                id
            }
            Expr::StringConvert { .. } => {
                let Expr::StringConvert { value: v } = ctx.ir[e] else {
                    unreachable!()
                };
                let nv = replace(ctx, v, temp, value);
                let id = ctx.ir.push_expr(Expr::StringConvert { value: nv });
                if let Some(op) = ctx.ir.expr_src_op(e) {
                    ctx.ir.set_expr_src_op(id, op);
                }
                id
            }
            Expr::Cast { .. } => {
                let Expr::Cast {
                    target_ty,
                    expr,
                    untyped,
                    unsafe_,
                } = ctx.ir[e]
                else {
                    unreachable!()
                };
                let ne = replace(ctx, expr, temp, value);
                let id = ctx.ir.push_expr(Expr::Cast {
                    target_ty,
                    expr: ne,
                    untyped,
                    unsafe_,
                });
                if let Some(op) = ctx.ir.expr_src_op(e) {
                    ctx.ir.set_expr_src_op(id, op);
                }
                id
            }
            _ => e,
        }
    }

    match &ctx.ir[stmt] {
        Stmt::Trace {
            msg,
            pos,
            extra_args,
        } => {
            if !is_local_eq(ctx.ir, *msg, temp) {
                return None;
            }
            let (pos, extra_args) = (pos.clone(), extra_args.clone());
            Some(ctx.ir.push_stmt(Stmt::Trace {
                msg: value,
                pos,
                extra_args,
            }))
        }
        Stmt::Assign { target, value: v } => {
            if expr_contains_local(ctx.ir, *target, temp) {
                return None;
            }
            let (target, v) = (*target, *v);
            let nv = replace(ctx, v, temp, value);
            Some(ctx.ir.push_stmt(Stmt::Assign {
                target,
                value: nv,
            }))
        }
        Stmt::Return { value: Some(v) } => {
            let v = *v;
            let nv = replace(ctx, v, temp, value);
            Some(ctx.ir.push_stmt(Stmt::Return { value: Some(nv) }))
        }
        Stmt::Expr { expr } if matches!(ctx.ir[*expr], Expr::Call { .. }) => {
            let e = *expr;
            let ne = replace(ctx, e, temp, value);
            Some(ctx.ir.push_stmt(Stmt::Expr { expr: ne }))
        }
        _ => None,
    }
}

/// `_value_reads_local`: whether `stmt` consumes `local`'s current value.
fn concat_value_reads_local(ctx: &PassCtx, s: StmtId, local: LocalId) -> bool {
    match &ctx.ir[s] {
        Stmt::Assign { target, value } => {
            if expr_contains_local(ctx.ir, *value, local) {
                return true;
            }
            if as_local(ctx.ir, *target).is_some() {
                return false;
            }
            expr_contains_local(ctx.ir, *target, local)
        }
        _ => concat_stmt_reads_local(ctx, s, local),
    }
}

/// `_window_rebinds_reads`: whether anything in the window reassigns what
/// the folded expression reads.
fn window_rebinds_reads(
    ctx: &PassCtx,
    expr: ExprId,
    statements: &[StmtId],
    start: usize,
    use_idx: usize,
    used_defs: &HashSet<usize>,
) -> bool {
    let mut locals_read: HashSet<Box<str>> = HashSet::new();
    walk_expr(ctx.ir, expr, &mut |x| {
        if let Expr::Local { local } = ctx.ir[x] {
            locals_read.insert(ctx.ir[local].name.clone());
        }
    });
    for index in start..use_idx {
        if used_defs.contains(&index) {
            continue;
        }
        let stmt = statements[index];
        if let Some((t, _)) = assign_local_target(ctx.ir, stmt) {
            if locals_read.contains(&ctx.ir[t].name) {
                return true;
            }
        }
    }
    false
}

/// `_read_after`: whether anything past `idx` still consumes `local` before
/// it is reset.
fn read_after(ctx: &PassCtx, statements: &[StmtId], idx: usize, local: LocalId) -> bool {
    for &s in &statements[idx + 1..] {
        if concat_value_reads_local(ctx, s, local) {
            return true;
        }
        if let Some((t, _)) = assign_local_target(ctx.ir, s) {
            if local_eq(ctx.ir, t, local) {
                return false;
            }
        }
    }
    false
}

/// `_has_effects` for the concat folder: crashlink special-cases
/// `StringConvert` of a primitive (a pure formatting step).
fn concat_has_effects(ctx: &PassCtx, e: ExprId) -> bool {
    if let Expr::StringConvert { value } = ctx.ir[e] {
        let ty = expr_type(ctx.code, &ctx.tt, ctx.ir, value);
        let primitive = matches!(
            ctx.code[ty],
            Type::UI8 | Type::UI16 | Type::I32 | Type::I64 | Type::F32 | Type::F64 | Type::Bool
        );
        return !primitive || concat_has_effects(ctx, value);
    }
    ctx.has_effects(e)
}

/// `_is_absorbable_read_def`: whether `e` defines a temp whose only
/// observable behavior is a potentially-throwing read over pure operands.
fn is_absorbable_read_def(ctx: &PassCtx, e: ExprId) -> bool {
    let mut expr = e;
    // Unwrap pure wrappers (casts/string-converts of primitives).
    loop {
        match &ctx.ir[expr] {
            Expr::Cast { expr: inner, .. } => expr = *inner,
            Expr::StringConvert { value } => expr = *value,
            _ => break,
        }
    }
    match &ctx.ir[expr] {
        Expr::Field { target, .. } => {
            // A static field read targets a TYPE constant, which
            // `has_effects` conservatively flags; the type object is always
            // live, so only the field read itself matters here.
            if matches!(ctx.ir[*target], Expr::Const { value: Const::GlobalObj(_) }) {
                return true;
            }
            !concat_has_effects(ctx, *target)
        }
        Expr::ArrayAccess { array, index, .. } => {
            !concat_has_effects(ctx, *array) && !concat_has_effects(ctx, *index)
        }
        _ => false,
    }
}

/// `_read_reaches_next_add`: whether the value of `read_temp` reaches the
/// next `temp = String.__add__(temp, ...)` link through only pure wrapper
/// defs in between.
fn read_reaches_next_add(
    ctx: &PassCtx,
    statements: &[StmtId],
    i: usize,
    temp: LocalId,
    read_temp: LocalId,
) -> bool {
    let mut wrappers: HashMap<Box<str>, ExprId> = HashMap::new();
    let mut j = i + 1;
    while j < statements.len() {
        let nxt = statements[j];
        if let Some((t, v)) = assign_local_target(ctx.ir, nxt) {
            if local_eq(ctx.ir, t, temp) {
                if !is_string_add_with_temp(ctx, v, temp) {
                    return false;
                }
                let Expr::Call { args, .. } = &ctx.ir[v] else {
                    return false;
                };
                if args.len() != 2 {
                    return false;
                }
                return unwrap_reads(ctx, args[1], &wrappers, read_temp);
            }
            // An intermediate statement must be a pure wrapper of a temp.
            if !is_pure_wrapper(ctx, v) {
                return false;
            }
            wrappers.insert(ctx.ir[t].name.clone(), v);
            j += 1;
            continue;
        }
        return false;
    }
    false
}

/// `_unwrap_reads`: whether `expr` reads `target`, resolving wrapper temps
/// via `wrappers`.
fn unwrap_reads(
    ctx: &PassCtx,
    e: ExprId,
    wrappers: &HashMap<Box<str>, ExprId>,
    target: LocalId,
) -> bool {
    if expr_contains_local(ctx.ir, e, target) {
        return true;
    }
    if let Expr::Local { local } = ctx.ir[e] {
        if let Some(&w) = wrappers.get(&ctx.ir[local].name) {
            return unwrap_reads(ctx, w, wrappers, target);
        }
    }
    let mut i = 0;
    while let Some(c) = expr_child(&ctx.ir[e], i) {
        if unwrap_reads(ctx, c, wrappers, target) {
            return true;
        }
        i += 1;
    }
    // Unwrap StringConvert/Cast explicitly (their operand is also a child,
    // so this is belt-and-braces like crashlink).
    match &ctx.ir[e] {
        Expr::StringConvert { value } => unwrap_reads(ctx, *value, wrappers, target),
        Expr::Cast { expr, .. } => unwrap_reads(ctx, *expr, wrappers, target),
        _ => false,
    }
}

/// `_is_pure_wrapper`: whether `e` only re-wraps a single temp/local read —
/// a cast or a primitive string-convert.
fn is_pure_wrapper(ctx: &PassCtx, e: ExprId) -> bool {
    let mut expr = e;
    loop {
        match &ctx.ir[expr] {
            Expr::Cast { expr: inner, .. } => expr = *inner,
            Expr::StringConvert { value } => expr = *value,
            _ => break,
        }
    }
    matches!(ctx.ir[expr], Expr::Local { .. } | Expr::Const { .. })
}

/// `_is_movable`: whether folding may evaluate the chain's parts past `s`.
fn is_movable(ctx: &PassCtx, s: StmtId) -> bool {
    let Some((t, v)) = assign_local_target(ctx.ir, s) else {
        return false;
    };
    if !is_var_temp_name(&ctx.ir[t].name) {
        return false;
    }
    !concat_has_effects(ctx, v)
}

/// `name` is `var` followed by digits (crashlink's `name.startswith("var")
/// and name[3:].isdigit()`).
fn is_var_temp_name(name: &str) -> bool {
    name.strip_prefix("var")
        .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
}

/// `_is_string_expr`: whether `e` can open or extend a string-concat chain.
fn is_string_expr(ctx: &PassCtx, e: ExprId) -> bool {
    match &ctx.ir[e] {
        Expr::Const {
            value: Const::Str(_) | Const::GlobalStr(_),
        } => true,
        Expr::Local { .. } => true,
        Expr::StringConvert { .. } => true,
        Expr::Call { .. } => is_string_add(ctx, e),
        _ => false,
    }
}

/// `_is_string_add`: a call to `__add__` (any class — crashlink checks only
/// the name).
fn is_string_add(ctx: &PassCtx, e: ExprId) -> bool {
    let Expr::Call { target, .. } = &ctx.ir[e] else {
        return false;
    };
    let Some(f) = target.and_then(|t| fun_const(ctx.ir, t)) else {
        return false;
    };
    partial_func_name(ctx.code, f) == "__add__"
}

/// `_is_string_add_with_temp`: `__add__(temp, rhs)` (`==` semantics).
fn is_string_add_with_temp(ctx: &PassCtx, e: ExprId, temp: LocalId) -> bool {
    if !is_string_add(ctx, e) {
        return false;
    }
    let Expr::Call { args, .. } = &ctx.ir[e] else {
        return false;
    };
    args.len() == 2 && is_local_eq(ctx.ir, args[0], temp)
}

/// `_fold_concat`: build a left-associative `String.__add__` chain.
fn fold_concat(ctx: &mut PassCtx, parts: &[ExprId], add_f: RefFun) -> ExprId {
    let target = ctx.ir.push_expr(Expr::Const {
        value: Const::Fun(add_f),
    });
    let mut result = parts[0];
    for &part in &parts[1..] {
        result = ctx.ir.push_expr(Expr::Call {
            kind: CallKind::Func,
            target: Some(target),
            args: vec![result, part],
            dynamic_callee: false,
            receiver_checked: None,
            omitted_trailing: 0,
        });
    }
    result
}

/// `_string_add_func`: locate `String.__add__` in the bytecode.
fn find_string_add(ctx: &PassCtx) -> Option<RefFun> {
    ctx.code.functions().find_map(|f| {
        let fun = f.as_fn()?;
        if partial_func_name(ctx.code, fun.findex) == "__add__"
            && func_file(ctx.code, fun).is_some_and(|p| p.contains("String.hx"))
        {
            Some(fun.findex)
        } else {
            None
        }
    })
}

/// `_statement_assigns_local`: whether `s` (or anything nested) assigns to
/// `local` (`==` semantics).
fn concat_stmt_assigns_local(ctx: &PassCtx, s: StmtId, local: LocalId) -> bool {
    for d in reachable_from(ctx.ir, s) {
        if let Stmt::Assign { target, .. } = ctx.ir[d] {
            if as_local(ctx.ir, target).is_some_and(|t| local_eq(ctx.ir, t, local)) {
                return true;
            }
        }
    }
    false
}

/// `_statement_reads_local`: whether `s` reads `local` (`==` semantics;
/// crashlink's arm list).
fn concat_stmt_reads_local(ctx: &PassCtx, s: StmtId, local: LocalId) -> bool {
    match &ctx.ir[s] {
        Stmt::Assign { target, value } => {
            expr_contains_local(ctx.ir, *target, local)
                || expr_contains_local(ctx.ir, *value, local)
        }
        Stmt::Return { value } => {
            value.is_some_and(|v| expr_contains_local(ctx.ir, v, local))
        }
        Stmt::Expr { expr } => match &ctx.ir[*expr] {
            Expr::Call { target, args, .. } => {
                target.is_some_and(|t| expr_contains_local(ctx.ir, t, local))
                    || args.iter().any(|&a| expr_contains_local(ctx.ir, a, local))
            }
            _ => false,
        },
        Stmt::Trace { msg, .. } => expr_contains_local(ctx.ir, *msg, local),
        Stmt::Conditional { cond, .. } | Stmt::While { cond, .. } => {
            expr_contains_local(ctx.ir, *cond, local)
        }
        Stmt::PrimitiveLoop { cond, .. } => stmt_reads_local_eq(ctx.ir, *cond, local),
        Stmt::Switch { value, .. } => expr_contains_local(ctx.ir, *value, local),
        _ => false,
    }
}

/// Gate: any call expression (the fold needs `__add__` calls).
pub fn string_concat_folder_gate(ctx: &PassCtx) -> bool {
    ctx.ir
        .exprs
        .iter()
        .any(|e| matches!(e, Expr::Call { .. }))
}
