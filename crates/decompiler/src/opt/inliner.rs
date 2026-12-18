//! Inlining and copy-propagation optimizers, ported from crashlink's
//! `decomp/opt/inliner.py`:
//!
//! * [`primitive_jump_lifter`] — `IRPrimitiveJumpLifter`
//! * [`condition_inliner`] — `IRConditionInliner`
//! * [`temp_inliner_conservative`], [`temp_inliner_aggressive`],
//!   [`temp_inliner_past_kills`], [`temp_inliner_move_reads`],
//!   [`temp_inliner_final`] — `IRTempAssignmentInliner` (one per flag combo
//!   the pipeline uses)
//! * [`terminal_value_inliner`] — `IRTerminalValueInliner`
//! * [`copy_prop_optimizer`] — `IRCopyPropOptimizer`
//!
//! # Faithfulness notes
//!
//! Crashlink's `IRLocal.__eq__` compares name+type, not identity, so all
//! "is this the same local" tests go through [`local_eq`]; register/storage
//! tests use [`same_register`] / [`local_kills`] mirroring
//! `_ScopedLocalLifetime.aliases`/`kills`.
//!
//! Crashlink's `_ScopedLocalLifetime` and `IRMentionIndex` are only ever used
//! unindexed in this file, so the indexed fast paths are not ported; the
//! plain recursive scans are semantically identical.

use std::collections::{HashMap, HashSet};

use hlbc::opcodes::Opcode;
use hlbc::Resolve;

use super::util::*;
use super::PassCtx;
use crate::ir::*;

// ---------------------------------------------------------------------------
// Local identity (crashlink IRLocal `==`, `same_register`, `kills`)
// ---------------------------------------------------------------------------

/// Crashlink `IRLocal.__eq__`: same name and same type (register ignored).
fn local_eq(ir: &Ir, a: LocalId, b: LocalId) -> bool {
    a == b || (ir[a].name == ir[b].name && ir[a].ty == ir[b].ty)
}

/// `expr == local` for an expression that may be a local read.
fn expr_is_local(ir: &Ir, e: ExprId, l: LocalId) -> bool {
    matches!(ir[e], Expr::Local { local } if local_eq(ir, local, l))
}

/// `expr == target` where `target` is an assignment target expression:
/// local targets compare by [`local_eq`], everything else by node identity
/// (crashlink's `IRExpression.__eq__` is identity for non-locals).
fn expr_eq_target(ir: &Ir, e: ExprId, target: ExprId) -> bool {
    match (&ir[target], &ir[e]) {
        (Expr::Local { local: t }, Expr::Local { local: l }) => local_eq(ir, *t, *l),
        _ => e == target,
    }
}

/// `_ScopedLocalLifetime.aliases`: reads of either name or same-web register.
fn local_aliases(ir: &Ir, a: LocalId, b: LocalId) -> bool {
    ir[a].name == ir[b].name || same_register(ir, a, b)
}

/// `_ScopedLocalLifetime.kills`: a write ends the value whichever web of the
/// register it starts (name or register equality, no web check).
fn local_kills(ir: &Ir, target: LocalId, local: LocalId) -> bool {
    ir[target].name == ir[local].name || ir[target].reg == ir[local].reg
}

/// A `LocalId` read inside an expression counts when it is [`local_eq`].
fn expr_has_local(ir: &Ir, e: ExprId, local: LocalId) -> bool {
    let mut found = false;
    walk_expr(ir, e, &mut |x| {
        if expr_is_local(ir, x, local) {
            found = true;
        }
    });
    found
}

/// Count [`local_eq`] occurrences of `local` in an expression tree.
fn count_expr_local(ir: &Ir, e: ExprId, local: LocalId) -> u32 {
    let mut n = 0;
    walk_expr(ir, e, &mut |x| {
        if expr_is_local(ir, x, local) {
            n += 1;
        }
    });
    n
}

/// Crashlink `_expr_contains_local`: `expr == local` or any child contains it.
fn expr_contains_local(ir: &Ir, e: ExprId, local: LocalId) -> bool {
    expr_has_local(ir, e, local)
}

// ---------------------------------------------------------------------------
// Statement walkers
// ---------------------------------------------------------------------------

/// `_stmt_contains_local`: does `s` (deeply) read `local` (`local_eq`).
fn stmt_contains_local(ir: &Ir, s: StmtId, local: LocalId) -> bool {
    let mut found = false;
    let mut seen = Visited::default();
    let mut stack = vec![s];
    while let Some(id) = stack.pop() {
        if !seen.insert(id.0 as usize) {
            continue;
        }
        let mut j = 0;
        while let Some(e) = stmt_expr(&ir[id], j) {
            if expr_contains_local(ir, e, local) {
                found = true;
                break;
            }
            j += 1;
        }
        if found {
            break;
        }
        // Binding locals (ForEach/IntRange elem, TryCatch catch vars).
        match &ir[id] {
            Stmt::ForEach { elem, .. } | Stmt::IntRange { elem, .. } => {
                if local_eq(ir, *elem, local) {
                    found = true;
                    break;
                }
            }
            Stmt::TryCatch {
                catch_local,
                extra_catches,
                ..
            } => {
                if catch_local.is_some_and(|l| local_eq(ir, l, local))
                    || extra_catches.iter().any(|(l, _)| local_eq(ir, *l, local))
                {
                    found = true;
                    break;
                }
            }
            _ => {}
        }
        stack.extend(ir.child_stmts(id));
    }
    found
}

/// `_stmt_contains_local_read`: crashlink's version is structurally identical
/// to `_stmt_contains_local` (the assign branch falls through to the same
/// child walk), so this aliases [`stmt_contains_local`].
fn stmt_contains_local_read(ir: &Ir, s: StmtId, local: LocalId) -> bool {
    stmt_contains_local(ir, s, local)
}

/// `_stmt_reassigns_any`: does `s` (deeply) assign a local whose name or
/// `reg:N` key is in `names`, or store through a field named `field:F`?
fn stmt_reassigns_any(ir: &Ir, s: StmtId, names: &HashSet<String>) -> bool {
    for k in reachable_from(ir, s) {
        let Stmt::Assign { target, .. } = ir[k] else {
            continue;
        };
        match &ir[target] {
            Expr::Local { local } => {
                let l = &ir[*local];
                if names.contains(&*l.name) || names.contains(&format!("reg:{}", l.reg)) {
                    return true;
                }
            }
            Expr::Field { name, .. } => {
                if names.contains(&format!("field:{name}")) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

/// `_is_local_redefined`: `local` (or a same-register web) is assigned anywhere
/// in `stmts`, including catch bindings.
fn local_redefined_in(ir: &Ir, stmts: &[StmtId], local: LocalId) -> bool {
    for &s in stmts {
        for k in reachable_from(ir, s) {
            match &ir[k] {
                Stmt::Assign { target, .. } => {
                    if let Expr::Local { local: t } = ir[*target] {
                        if local_eq(ir, t, local) || same_register(ir, t, local) {
                            return true;
                        }
                    }
                }
                Stmt::TryCatch {
                    catch_local,
                    extra_catches,
                    ..
                } => {
                    let bound = catch_local.iter().chain(extra_catches.iter().map(|(l, _)| l));
                    for &l in bound {
                        if local_eq(ir, l, local) || same_register(ir, l, local) {
                            return true;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    false
}

/// `_count_local_reads`: read occurrences of `local` (`local_eq`) in `s`,
/// recursing into nested blocks once each. `first` early-exits once that
/// many reads were found (crashlink's `_first` parameter).
fn count_reads_stmt(ir: &Ir, s: StmtId, local: LocalId, first: u32) -> u32 {
    fn go(ir: &Ir, s: StmtId, local: LocalId, first: u32, seen: &mut Visited, out: &mut u32) {
        if *out >= first && first > 0 {
            return;
        }
        match &ir[s] {
            Stmt::Block(list) => {
                if !seen.insert(s.0 as usize) {
                    return;
                }
                for &sub in list {
                    go(ir, sub, local, first, seen, out);
                    if first > 0 && *out >= first {
                        return;
                    }
                }
            }
            Stmt::Assign { target, value } => {
                // Non-local targets still read their operands; a plain local
                // target is the write.
                if !matches!(ir[*target], Expr::Local { .. }) {
                    *out += count_expr_local(ir, *target, local);
                }
                *out += count_expr_local(ir, *value, local);
            }
            Stmt::Expr { expr } => *out += count_expr_local(ir, *expr, local),
            Stmt::Return { value } => {
                if let Some(v) = value {
                    *out += count_expr_local(ir, *v, local);
                }
                // No block children.
                return;
            }
            Stmt::Conditional { cond, .. } | Stmt::While { cond, .. } => {
                *out += count_expr_local(ir, *cond, local);
            }
            Stmt::Switch { value, .. } => *out += count_expr_local(ir, *value, local),
            _ => {
                // Remaining statements: every expression child plus the
                // binding locals crashlink exposes through get_children.
                let mut i = 0;
                while let Some(e) = stmt_expr(&ir[s], i) {
                    *out += count_expr_local(ir, e, local);
                    i += 1;
                }
                match &ir[s] {
                    Stmt::ForEach { elem, .. } | Stmt::IntRange { elem, .. } => {
                        if local_eq(ir, *elem, local) {
                            *out += 1;
                        }
                    }
                    Stmt::TryCatch {
                        catch_local,
                        extra_catches,
                        ..
                    } => {
                        if let Some(l) = catch_local {
                            if local_eq(ir, *l, local) {
                                *out += 1;
                            }
                        }
                        *out += extra_catches
                            .iter()
                            .filter(|(l, _)| local_eq(ir, *l, local))
                            .count() as u32;
                    }
                    _ => {}
                }
            }
        }
        // Recurse into child blocks (all non-assign/expr/return kinds).
        for child in ir.child_stmts(s) {
            if matches!(ir[child], Stmt::Block(_)) {
                go(ir, child, local, first, seen, out);
                if first > 0 && *out >= first {
                    return;
                }
            }
        }
    }
    let mut seen = Visited::default();
    let mut out = 0;
    go(ir, s, local, first, &mut seen, &mut out);
    out
}

/// `_count_local_reads` on an expression (crashlink routes expressions to
/// `_count_expr_local`).
fn count_reads_expr(ir: &Ir, e: ExprId, local: LocalId) -> u32 {
    count_expr_local(ir, e, local)
}

// ---------------------------------------------------------------------------
// `_ScopedLocalLifetime` (unindexed: the only mode crashlink uses here)
// ---------------------------------------------------------------------------

/// Prove a value dead at a straight-line kill, retaining uncertain exits.
/// Port of `_ScopedLocalLifetime` without the optional mention index.
struct Lifetime<'a> {
    ir: &'a Ir,
}

impl<'a> Lifetime<'a> {
    fn new(ir: &'a Ir) -> Self {
        Lifetime { ir }
    }

    /// `reads(node, local, excluded)`: whether `node`'s subtree reads
    /// `local`'s storage. `node` may be a statement or an expression root.
    fn reads_stmt(&self, node: StmtId, local: LocalId, excluded: Option<StmtId>) -> bool {
        let mut seen_s = Visited::default();
        let mut seen_e = Visited::default();
        self.reads_stmt_go(node, local, excluded, &mut seen_s, &mut seen_e)
    }

    fn reads_expr(&self, node: ExprId, local: LocalId) -> bool {
        let mut seen_s = Visited::default();
        let mut seen_e = Visited::default();
        self.reads_expr_go(node, local, &mut seen_s, &mut seen_e)
    }

    fn reads_stmt_go(
        &self,
        node: StmtId,
        local: LocalId,
        excluded: Option<StmtId>,
        seen_s: &mut Visited,
        seen_e: &mut Visited,
    ) -> bool {
        let ir = self.ir;
        if Some(node) == excluded || !seen_s.insert(node.0 as usize) {
            return false;
        }
        match &ir[node] {
            Stmt::Unlifted { .. } => return true,
            Stmt::Assign { target, value } => {
                if matches!(ir[*target], Expr::Local { .. }) {
                    // Plain-local target: only the RHS is read.
                    return self.reads_expr_go(*value, local, seen_s, seen_e);
                }
                return self.reads_expr_go(*target, local, seen_s, seen_e)
                    || self.reads_expr_go(*value, local, seen_s, seen_e);
            }
            Stmt::Block(list) => {
                for &sub in list {
                    if self.reads_stmt_go(sub, local, excluded, seen_s, seen_e) {
                        return true;
                    }
                    // A direct overwrite ends this value's lifetime in a
                    // straight-line list: later reads belong to the new value.
                    if let Stmt::Assign { target, .. } = ir[sub] {
                        if let Expr::Local { local: t } = ir[target] {
                            if local_kills(ir, t, local) {
                                return false;
                            }
                        }
                    }
                }
                return false;
            }
            _ => {}
        }
        // Every other statement: expression operands then child statements.
        let mut i = 0;
        while let Some(e) = stmt_expr(&ir[node], i) {
            if self.reads_expr_go(e, local, seen_s, seen_e) {
                return true;
            }
            i += 1;
        }
        match &ir[node] {
            Stmt::ForEach { elem, .. } | Stmt::IntRange { elem, .. } => {
                // The element binding is a write in this IR; crashlink's
                // IRLocal child would count as a read, but a binding cannot
                // read the temp's old value — keep the write semantics.
                let _ = elem;
            }
            Stmt::TryCatch {
                catch_local,
                extra_catches,
                ..
            } => {
                // Catch bindings are writes too; skip them.
                let _ = (catch_local, extra_catches);
            }
            _ => {}
        }
        for child in ir.child_stmts(node) {
            if self.reads_stmt_go(child, local, excluded, seen_s, seen_e) {
                return true;
            }
        }
        false
    }

    fn reads_expr_go(
        &self,
        node: ExprId,
        local: LocalId,
        seen_s: &mut Visited,
        seen_e: &mut Visited,
    ) -> bool {
        let ir = self.ir;
        if !seen_e.insert(node.0 as usize) {
            return false;
        }
        match &ir[node] {
            Expr::Local { local: l } => return local_aliases(ir, *l, local),
            Expr::Unlifted { .. } => return true,
            _ => {}
        }
        let mut i = 0;
        while let Some(c) = expr_child(&ir[node], i) {
            if self.reads_expr_go(c, local, seen_s, seen_e) {
                return true;
            }
            i += 1;
        }
        false
    }

    /// `dead_in(remaining, local)`: going through `remaining` in order, a
    /// direct overwrite of `local` comes before any statement that reads it.
    fn dead_in_list(&self, remaining: &[StmtId], local: LocalId) -> bool {
        for &stmt in remaining {
            if self.reads_stmt(stmt, local, None) {
                return false;
            }
            if let Stmt::Assign { target, .. } = self.ir[stmt] {
                if let Expr::Local { local: t } = self.ir[target] {
                    if local_kills(self.ir, t, local) {
                        return true;
                    }
                }
            }
        }
        true
    }

    /// `dead_after(block, index, local)`: the value is dead after
    /// `block.statements[index]` along every continuation that reaches it.
    fn dead_after(&self, block: StmtId, index: usize, local: LocalId) -> bool {
        let mut found = false;
        let mut visited = Visited::default();
        let mut contains_cache: HashMap<StmtId, bool> = HashMap::new();
        let root = self.ir.root;
        self.dead_after_visit(
            root,
            &Continuation::new(),
            false,
            block,
            index,
            local,
            &mut found,
            &mut visited,
            &mut contains_cache,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn dead_after_visit(
        &self,
        node: StmtId,
        continuation: &Continuation,
        hazardous: bool,
        block: StmtId,
        index: usize,
        local: LocalId,
        found: &mut bool,
        visited: &mut Visited,
        contains_cache: &mut HashMap<StmtId, bool>,
    ) -> bool {
        let ir = self.ir;
        if !self.node_contains(node, block, contains_cache) {
            return true;
        }
        if !visited.insert(node.0 as usize) {
            return false;
        }
        if node == block {
            *found = true;
            let mut segs = vec![(block, index + 1)];
            segs.extend(continuation.segments.iter().copied());
            return !hazardous && self.chain_dead(&segs, local);
        }
        if let Stmt::TryCatch {
            try_blk,
            catch_blk,
            extra_catches,
            ..
        } = &ir[node]
        {
            // The guarded body can be left for a handler mid-way: a hazard
            // only if either the handlers or the continuation read `local`.
            let (try_blk, catch_blk) = (*try_blk, *catch_blk);
            let mut handled = self.chain_reads(&continuation.segments, local);
            if !handled {
                handled = self.reads_stmt(catch_blk, local, None)
                    || extra_catches
                        .iter()
                        .any(|(_, h)| self.reads_stmt(*h, local, None));
            }
            let mut ok = true;
            for child in ir.child_stmts(node) {
                let haz = hazardous || (handled && child == try_blk);
                if !self.dead_after_visit(
                    child, continuation, haz, block, index, local, found, visited, contains_cache,
                ) {
                    ok = false;
                    break;
                }
            }
            return ok;
        }
        let hazardous = hazardous
            || matches!(
                ir[node],
                Stmt::PrimitiveLoop { .. }
                    | Stmt::While { .. }
                    | Stmt::ForEach { .. }
                    | Stmt::IntRange { .. }
            );
        if let Stmt::Block(list) = &ir[node] {
            // Only the statement holding `block` can fail; its continuation
            // is the rest of this block.
            for (pos, &stmt) in list.iter().enumerate() {
                if self.node_contains(stmt, block, contains_cache) {
                    let mut segs = vec![(node, pos + 1)];
                    segs.extend(continuation.segments.iter().copied());
                    let child_cont = Continuation { segments: segs };
                    if !self.dead_after_visit(
                        stmt,
                        &child_cont,
                        hazardous,
                        block,
                        index,
                        local,
                        found,
                        visited,
                        contains_cache,
                    ) {
                        return false;
                    }
                }
            }
            return true;
        }
        for child in ir.child_stmts(node) {
            if !self.dead_after_visit(
                child,
                continuation,
                hazardous,
                block,
                index,
                local,
                found,
                visited,
                contains_cache,
            ) {
                return false;
            }
        }
        true
    }

    /// Iterative `contains` (block inside node's subtree) with memoization.
    fn node_contains(
        &self,
        node: StmtId,
        block: StmtId,
        cache: &mut HashMap<StmtId, bool>,
    ) -> bool {
        if node == block {
            return true;
        }
        if let Some(&v) = cache.get(&node) {
            return v;
        }
        // Explicit stack DFS; `open` marks nodes on the current path so a
        // re-entrant node reads as false (cycle safety), matching the
        // Python version's memoized search.
        let mut open: HashSet<StmtId> = HashSet::new();
        let mut stack: Vec<(StmtId, Vec<StmtId>, usize)> = vec![(node, self.ir.child_stmts(node), 0)];
        open.insert(node);
        cache.insert(node, false);
        let mut result = false;
        enum Act {
            Hit,
            Descend(StmtId),
            Pop,
        }
        while !stack.is_empty() {
            let act = {
                let top = stack.last_mut().unwrap();
                let mut act = Act::Pop;
                while top.2 < top.1.len() {
                    let child = top.1[top.2];
                    top.2 += 1;
                    if child == block {
                        act = Act::Hit;
                        break;
                    }
                    if let Some(&v) = cache.get(&child) {
                        if v {
                            act = Act::Hit;
                            break;
                        }
                        continue;
                    }
                    if open.contains(&child) {
                        continue;
                    }
                    act = Act::Descend(child);
                    break;
                }
                act
            };
            match act {
                Act::Hit => {
                    result = true;
                    break;
                }
                Act::Descend(child) => {
                    cache.insert(child, false);
                    open.insert(child);
                    stack.push((child, self.ir.child_stmts(child), 0));
                }
                Act::Pop => {
                    // Children exhausted without a hit.
                    let (nid, _, _) = stack.pop().unwrap();
                    open.remove(&nid);
                }
            }
        }
        // Propagate the hit to every node still on the stack (they all
        // contain `block` through the child that led here).
        if result {
            for (nid, _, _) in &stack {
                cache.insert(*nid, true);
            }
        }
        cache.insert(node, result);
        result
    }

    /// `_chain_dead` unindexed: a direct overwrite of `local` comes before
    /// any read through the continuation segments.
    fn chain_dead(&self, segments: &[(StmtId, usize)], local: LocalId) -> bool {
        for &(blk, start) in segments {
            let list = self.ir.block(blk);
            for &stmt in &list[start.min(list.len())..] {
                if self.reads_stmt(stmt, local, None) {
                    return false;
                }
                if let Stmt::Assign { target, .. } = self.ir[stmt] {
                    if let Expr::Local { local: t } = self.ir[target] {
                        if local_kills(self.ir, t, local) {
                            return true;
                        }
                    }
                }
            }
        }
        true
    }

    /// `_chain_reads` unindexed: any statement of the continuation reads
    /// `local`.
    fn chain_reads(&self, segments: &[(StmtId, usize)], local: LocalId) -> bool {
        for &(blk, start) in segments {
            let list = self.ir.block(blk);
            for &stmt in &list[start.min(list.len())..] {
                if self.reads_stmt(stmt, local, None) {
                    return true;
                }
            }
        }
        false
    }

    /// `dead_in` over continuation segments (crashlink
    /// `_Continuation.after(...)` flattened).
    fn dead_in_continuation(&self, continuation: &Continuation, local: LocalId) -> bool {
        for &(blk, start) in &continuation.segments {
            let list = self.ir.block(blk);
            for &stmt in &list[start.min(list.len())..] {
                if self.reads_stmt(stmt, local, None) {
                    return false;
                }
                if let Stmt::Assign { target, .. } = self.ir[stmt] {
                    if let Expr::Local { local: t } = self.ir[target] {
                        if local_kills(self.ir, t, local) {
                            return true;
                        }
                    }
                }
            }
        }
        true
    }
}

/// What runs after a statement: the rest of its block, then the rest of each
/// enclosing block (crashlink `_Continuation`). Segments are
/// (block, start-index) pairs, innermost first.
#[derive(Clone, Default)]
struct Continuation {
    segments: Vec<(StmtId, usize)>,
}

impl Continuation {
    fn new() -> Self {
        Continuation { segments: Vec::new() }
    }

    /// `_Continuation.after(statements, start, rest)`.
    fn after(blk: StmtId, start: usize, rest: &Continuation) -> Continuation {
        let mut segments = Vec::with_capacity(rest.segments.len() + 1);
        segments.push((blk, start));
        segments.extend_from_slice(&rest.segments);
        Continuation { segments }
    }
}

// ---------------------------------------------------------------------------
// Shared per-pass analyses
// ---------------------------------------------------------------------------

/// Resolved debug names + register set used by every `_is_user_local` here.
struct UserInfo {
    /// Raw `assigns` names (`name_ref.resolve(code)`), unsource-transformed.
    names: HashSet<String>,
    /// Registers named by debug info somewhere in the function.
    regs: HashSet<u32>,
    /// `(op_index, reg)` pairs a debug assign names at that op
    /// (`_op_assigns` keys), for the scoped `varN` check.
    named_ops: HashSet<(u32, u32)>,
    /// `func.has_debug && func.assigns.is_some()` — without debug info every
    /// `_is_user_local` returns false (crashlink leaves the sets empty).
    has_debug: bool,
}

impl UserInfo {
    fn build(ctx: &PassCtx) -> UserInfo {
        let mut names = HashSet::new();
        let mut regs = HashSet::new();
        let mut named_ops = HashSet::new();
        let has_debug = ctx.func.assigns.as_ref().is_some_and(|a| !a.is_empty());
        if !has_debug {
            return UserInfo {
                names,
                regs,
                named_ops,
                has_debug,
            };
        }
        for local in &ctx.ir.locals {
            if local.debug_name.is_some() {
                regs.insert(local.reg);
            }
        }
        if let Some(assigns) = &ctx.func.assigns {
            for (name_ref, pos) in assigns {
                names.insert(ctx.code.get(*name_ref).to_string());
                let val = *pos as i64 - 1;
                if val >= 0 {
                    if let Some(op) = ctx.func.ops.get(val as usize) {
                        if let Some(reg) = op_dst_reg(op) {
                            regs.insert(reg);
                            named_ops.insert((val as u32, reg));
                        }
                    }
                }
            }
        }
        UserInfo {
            names,
            regs,
            named_ops,
            has_debug,
        }
    }

    /// `local.name in user_variable_names` (raw resolved assign names).
    fn name_is_user(&self, ir: &Ir, l: LocalId) -> bool {
        self.names.contains(&*ir[l].name)
    }

    /// IRTempAssignmentInliner's `_is_user_local`: exact name, or a
    /// `name`+digits disambiguation of one.
    fn is_user_temp(&self, ir: &Ir, l: LocalId) -> bool {
        if !self.has_debug {
            return false;
        }
        let name = &*ir[l].name;
        if self.names.contains(name) {
            return true;
        }
        self.names.iter().any(|n| {
            name.len() > n.len()
                && name.starts_with(&**n)
                && name[n.len()..].bytes().all(|b| b.is_ascii_digit())
        })
    }

    /// ConditionInliner/CopyProp `_is_user_local`: name match, or a `varN`
    /// temp whose register is user-named and which is genuinely scoped
    /// (`is_scoped_user_temp`: its own defining op names the register).
    fn is_user_scoped(&self, ir: &Ir, l: LocalId) -> bool {
        if !self.has_debug {
            return false;
        }
        let local = &ir[l];
        if self.names.contains(&*local.name) {
            return true;
        }
        let Some(rest) = local.name.strip_prefix("var") else {
            return false;
        };
        if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
        let Ok(idx) = rest.parse::<u32>() else {
            return false;
        };
        if !self.regs.contains(&idx) {
            return false;
        }
        // Scoped check: the temp's own defining op must name its register.
        match local.defining_op {
            Some(op) => self.named_ops.contains(&(op, local.reg)),
            None => false,
        }
    }
}

/// Destination register of an opcode (the `dst` field), mirroring
/// `lift::opinfo::op_dst` which is private to the lifter.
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

/// Address-taken storage (`_address_taken_sets`): names and registers of
/// locals whose address is taken by `Ref`/`RefNew` anywhere in the IR.
#[derive(Default)]
struct AddrSets {
    names: HashSet<Box<str>>,
    regs: HashSet<u32>,
}

impl AddrSets {
    fn build(ir: &Ir) -> AddrSets {
        let mut sets = AddrSets::default();
        for s in reachable_stmts(ir) {
            let mut i = 0;
            while let Some(e) = stmt_expr(&ir[s], i) {
                walk_expr(ir, e, &mut |x| {
                    if let Expr::Ref { target } | Expr::RefNew { target } = ir[x] {
                        if let Expr::Local { local } = ir[target] {
                            sets.names.insert(ir[local].name.clone());
                            sets.regs.insert(ir[local].reg);
                        }
                    }
                });
                i += 1;
            }
        }
        sets
    }

    fn is_taken(&self, ir: &Ir, l: LocalId) -> bool {
        self.names.contains(&*ir[l].name) || self.regs.contains(&ir[l].reg)
    }

    /// `_reads_address_taken`: the expression reads a local whose storage is
    /// address-taken somewhere.
    fn reads_taken(&self, ir: &Ir, e: ExprId) -> bool {
        let mut hit = false;
        walk_expr(ir, e, &mut |x| {
            if let Expr::Local { local } = ir[x] {
                if self.is_taken(ir, local) {
                    hit = true;
                }
            }
        });
        hit
    }
}

/// `_is_preheader_copy`: the statement is one of the leading `Mov`s before
/// the first `Label` — a loop preheader copy.
fn is_preheader_copy(ctx: &PassCtx, s: StmtId) -> bool {
    let ops = &ctx.func.ops;
    let mut leading = 0usize;
    while leading < ops.len() && matches!(ops[leading], Opcode::Mov { .. }) {
        leading += 1;
    }
    if !(leading > 0 && leading < ops.len() && matches!(ops[leading], Opcode::Label)) {
        return false;
    }
    ctx.ir
        .stmt_src_op(s)
        .is_some_and(|op| (op as usize) < leading)
}

// ---------------------------------------------------------------------------
// 1. IRPrimitiveJumpLifter
// ---------------------------------------------------------------------------

/// `IRPrimitiveJumpLifter`: lift the `IRPrimitiveJump` ending a primitive
/// loop's condition block into an `Expr::Bool` exit condition.
///
/// Pipeline slot: after `EnumConstructorFolder` (`// slot: PrimitiveJumpLifter`).
pub fn primitive_jump_lifter(ctx: &mut PassCtx) -> bool {
    // Collect primitive loops first; ids are stable under expr pushes.
    let mut loops = Vec::new();
    walk_stmts(ctx.ir, |ir, s| {
        if matches!(ir[s], Stmt::PrimitiveLoop { .. }) {
            loops.push(s);
        }
    });
    let mut changed = false;
    for loop_id in loops {
        let Stmt::PrimitiveLoop { cond, .. } = ctx.ir[loop_id] else {
            continue;
        };
        let list = ctx.ir.block(cond).to_vec();
        let Some(&last) = list.last() else {
            continue;
        };
        let expr = match &ctx.ir[last] {
            Stmt::Expr { expr } => *expr,
            _ => continue,
        };
        let (op_index, left, right, operand, exit_on_true) = match &ctx.ir[expr] {
            Expr::PrimitiveJump {
                op_index,
                left,
                right,
                cond,
                exit_on_true,
            } => (*op_index, *left, *right, *cond, *exit_on_true),
            _ => continue,
        };
        let op = ctx.func.ops.get(op_index as usize);
        let Some(op) = op else { continue };
        let (bool_op, unary) = match op {
            Opcode::JTrue { .. } => (BoolOp::IsTrue, true),
            Opcode::JFalse { .. } => (BoolOp::IsFalse, true),
            Opcode::JNull { .. } => (BoolOp::IsNull, true),
            Opcode::JNotNull { .. } => (BoolOp::IsNotNull, true),
            Opcode::JSLt { .. } => (BoolOp::Lt, false),
            Opcode::JSGte { .. } => (BoolOp::Gte, false),
            Opcode::JSGt { .. } => (BoolOp::Gt, false),
            Opcode::JSLte { .. } => (BoolOp::Lte, false),
            Opcode::JULt { .. } => (BoolOp::ULt, false),
            Opcode::JUGte { .. } => (BoolOp::UGte, false),
            Opcode::JNotLt { .. } => (BoolOp::NotLt, false),
            Opcode::JNotGte { .. } => (BoolOp::NotGte, false),
            Opcode::JEq { .. } => (BoolOp::Eq, false),
            Opcode::JNotEq { .. } => (BoolOp::Neq, false),
            _ => continue,
        };
        let (l, r) = if unary {
            let Some(c) = operand else { continue };
            (Some(c), None)
        } else {
            let (Some(a), Some(b)) = (left, right) else {
                continue;
            };
            (Some(a), Some(b))
        };
        let bool_expr = mk_bool(ctx.ir, bool_op, l, r);
        ctx.ir.set_expr_src_op(bool_expr, op_index);
        if !exit_on_true {
            // `IRBoolExpr.invert()`: structural inversion of the fresh node.
            let code = ctx.code;
            let tt = ctx.tt;
            let float = |ir: &Ir, e: ExprId| is_float_ty(code, expr_type(code, &tt, ir, e));
            if !ctx.ir.invert_cond(bool_expr, &float) {
                // Should not happen for these ops; wrap defensively.
                let wrapped = ctx.ir.wrap_not(bool_expr);
                if let Stmt::Expr { expr: slot } = &mut ctx.ir.stmts[last.0 as usize] {
                    *slot = wrapped;
                }
                changed = true;
                continue;
            }
        }
        if let Stmt::Expr { expr: slot } = &mut ctx.ir.stmts[last.0 as usize] {
            *slot = bool_expr;
        }
        changed = true;
    }
    changed
}

/// Gate for [`primitive_jump_lifter`].
pub fn primitive_jump_lifter_gate(ctx: &PassCtx) -> bool {
    ctx.ir.exprs.iter().any(|e| matches!(e, Expr::PrimitiveJump { .. }))
}

// ---------------------------------------------------------------------------
// 2. IRCopyPropOptimizer
// ---------------------------------------------------------------------------

/// `varN` syntactic temp name (crashlink `_is_synthetic_temp`).
fn is_var_name(ir: &Ir, l: LocalId) -> bool {
    ir[l]
        .name
        .strip_prefix("var")
        .is_some_and(|r| !r.is_empty() && r.bytes().all(|b| b.is_ascii_digit()))
}

/// `IRCopyPropOptimizer`: propagate `user = temp` copies introduced by
/// switch/conditional merges (and plain sequential copies) into later reads.
///
/// Pipeline slot: after `LoopTailContinueFolder`
/// (`// slot: CopyPropOptimizer`).
pub fn copy_prop_optimizer(ctx: &mut PassCtx) -> bool {
    let users = UserInfo::build(ctx);
    let addr = AddrSets::build(ctx.ir);
    let mut changed = false;
    let mut blocks = Vec::new();
    walk_blocks(ctx.ir, |_, b| blocks.push(b));
    for b in blocks {
        let list = ctx.ir.block(b).to_vec();
        for (i, &stmt) in list.iter().enumerate() {
            // (temp_local_expr, user_local) when this stmt establishes
            // `user = temp` on every path.
            let copy = match &ctx.ir[stmt] {
                Stmt::Conditional { .. } | Stmt::Switch { .. } => common_copy(ctx.ir, &users, stmt),
                Stmt::Assign { target, value } => {
                    let (Some(user), Some(temp)) = (as_local(ctx.ir, *target), as_local(ctx.ir, *value))
                    else {
                        continue;
                    };
                    // `user = temp`: target user-named, source a non-user temp
                    // or a syntactic `varN`.
                    if addr.is_taken(ctx.ir, user) || addr.is_taken(ctx.ir, temp) {
                        continue;
                    }
                    if !(users.is_user_scoped(ctx.ir, user)
                        && (!users.is_user_scoped(ctx.ir, temp) || is_var_name(ctx.ir, temp)))
                    {
                        continue;
                    }
                    Some((temp, user))
                }
                _ => continue,
            };
            let Some((temp, user)) = copy else { continue };
            let repl_expr = ctx.ir.push_expr(Expr::Local { local: user });
            for &later in &list[i + 1..] {
                if writes_copy_local(ctx.ir, later, temp, user) {
                    break;
                }
                replace_local_shallow(ctx.ir, later, temp, repl_expr);
            }
            changed = true;
        }
    }
    changed
}

/// Gate for [`copy_prop_optimizer`].
pub fn copy_prop_optimizer_gate(ctx: &PassCtx) -> bool {
    ctx.ir.stmts.iter().any(|s| {
        matches!(s, Stmt::Assign { .. } | Stmt::Conditional { .. } | Stmt::Switch { .. })
    })
}

/// `_common_copy`: `(temp, user)` when every branch ends with the same
/// `user = temp` assignment.
fn common_copy(ir: &Ir, users: &UserInfo, stmt: StmtId) -> Option<(LocalId, LocalId)> {
    let mut branches: Vec<StmtId> = Vec::new();
    match &ir[stmt] {
        Stmt::Conditional {
            then_blk, else_blk, ..
        } => {
            branches.push(*then_blk);
            branches.push(*else_blk);
        }
        Stmt::Switch { cases, default, .. } => {
            branches.extend(cases.iter().map(|(_, b)| *b));
            branches.push(*default);
        }
        _ => return None,
    }
    let mut copy: Option<(LocalId, LocalId)> = None;
    for branch in branches {
        let last = last_significant_stmt(ir, branch)?;
        let (user, temp_expr) = assign_local_target(ir, last)?;
        let Some(temp_l) = as_local(ir, temp_expr) else {
            return None;
        };
        // Assignment direction must be `user = temp`: exactly one side is
        // user-named.
        let current = if users.is_user_scoped(ir, user) && !users.is_user_scoped(ir, temp_l) {
            (temp_l, user)
        } else if users.is_user_scoped(ir, temp_l) && !users.is_user_scoped(ir, user) {
            (user, temp_l)
        } else {
            return None;
        };
        match copy {
            None => copy = Some(current),
            Some(c) if c == current => {}
            _ => return None,
        }
    }
    copy
}

/// `_last_significant_statement`: last non-`Return` statement of a block.
fn last_significant_stmt(ir: &Ir, block: StmtId) -> Option<StmtId> {
    stmts_of(ir, block)
        .iter()
        .rev()
        .find(|&&s| !matches!(ir[s], Stmt::Return { .. }))
        .copied()
}

/// `_writes_copy_local`: a write on any branch invalidates the equality.
fn writes_copy_local(ir: &Ir, stmt: StmtId, temp: LocalId, user: LocalId) -> bool {
    for k in reachable_from(ir, stmt) {
        if let Stmt::Assign { target, .. } = ir[k] {
            if let Expr::Local { local } = ir[target] {
                if local_eq(ir, local, temp) || local_eq(ir, local, user)
                    || same_register(ir, local, temp)
                    || same_register(ir, local, user)
                {
                    return true;
                }
            }
        }
    }
    false
}

/// `_replace_local_shallow`: replace reads of `target` at the top-level
/// expression slots of `stmt` only.
fn replace_local_shallow(ir: &mut Ir, stmt: StmtId, target: LocalId, replacement: ExprId) -> bool {
    let mut changed = false;
    // Handle each covered slot explicitly (mirrors the Python's per-kind
    // field writes, including which slots exist). Clone the stmt first so
    // the operand ids outlive the mutable calls below.
    match ir[stmt].clone() {
        Stmt::Assign { target: t, value } => {
            if !matches!(ir[t], Expr::Local { local } if local_eq(ir, local, target)) {
                let (n, ch) = replace_local_in_expr(ir, t, target, replacement);
                if ch {
                    if let Stmt::Assign { target: ts, .. } = &mut ir.stmts[stmt.0 as usize] {
                        *ts = n;
                    }
                    changed = true;
                }
            }
            let (n, ch) = replace_local_in_expr(ir, value, target, replacement);
            if ch {
                if let Stmt::Assign { value: vs, .. } = &mut ir.stmts[stmt.0 as usize] {
                    *vs = n;
                }
                changed = true;
            }
        }
        Stmt::Expr { expr } => {
            let (n, ch) = replace_local_in_expr(ir, expr, target, replacement);
            if ch {
                if let Stmt::Expr { expr: es } = &mut ir.stmts[stmt.0 as usize] {
                    *es = n;
                }
                changed = true;
            }
        }
        Stmt::Return { value } => {
            if let Some(v) = value {
                let (n, ch) = replace_local_in_expr(ir, v, target, replacement);
                if ch {
                    if let Stmt::Return { value: vs } = &mut ir.stmts[stmt.0 as usize] {
                        *vs = Some(n);
                    }
                    changed = true;
                }
            }
        }
        Stmt::Conditional { cond, .. } | Stmt::While { cond, .. } => {
            let (n, ch) = replace_local_in_expr(ir, cond, target, replacement);
            if ch {
                match &mut ir.stmts[stmt.0 as usize] {
                    Stmt::Conditional { cond: cs, .. } | Stmt::While { cond: cs, .. } => *cs = n,
                    _ => {}
                }
                changed = true;
            }
        }
        Stmt::Switch { value, .. } => {
            let (n, ch) = replace_local_in_expr(ir, value, target, replacement);
            if ch {
                if let Stmt::Switch { value: vs, .. } = &mut ir.stmts[stmt.0 as usize] {
                    *vs = n;
                }
                changed = true;
            }
        }
        _ => {}
    }
    changed
}

/// `_replace_local_in_expr`: copy-prop substitution inside an expression,
/// covering only the node kinds crashlink handles.
fn replace_local_in_expr(
    ir: &mut Ir,
    e: ExprId,
    target: LocalId,
    replacement: ExprId,
) -> (ExprId, bool) {
    if expr_is_local(ir, e, target) {
        return (replacement, true);
    }
    let mut changed = false;
    // Only the kinds crashlink's `_replace_local_in_expr` descends into.
    let descend = matches!(
        ir[e],
        Expr::Arithmetic { .. }
            | Expr::Bool { .. }
            | Expr::Field { .. }
            | Expr::Cast { .. }
            | Expr::ArrayAccess { .. }
            | Expr::EnumIndex { .. }
            | Expr::EnumField { .. }
            | Expr::EnumConstruct { .. }
    ) || matches!(ir[e], Expr::Call { .. });
    if !descend {
        return (e, false);
    }
    // Call: args only (target untouched, like crashlink).
    if matches!(ir[e], Expr::Call { .. }) {
        let n_args = match &ir[e] {
            Expr::Call { args, .. } => args.len(),
            _ => 0,
        };
        // Child index of args[i]: target occupies index 0 when present.
        let has_target = matches!(&ir[e], Expr::Call { target: Some(_), .. });
        for i in 0..n_args {
            let ci = i + has_target as usize;
            let c = match expr_child(&ir[e], ci) {
                Some(c) => c,
                None => continue,
            };
            let (n, ch) = replace_local_in_expr(ir, c, target, replacement);
            if ch {
                if let Some(slot) = expr_child_mut(&mut ir.exprs[e.0 as usize], ci) {
                    *slot = n;
                }
                changed = true;
            }
        }
        return (e, changed);
    }
    let mut i = 0;
    while let Some(c) = expr_child(&ir[e], i) {
        let (n, ch) = replace_local_in_expr(ir, c, target, replacement);
        if ch {
            if let Some(slot) = expr_child_mut(&mut ir.exprs[e.0 as usize], i) {
                *slot = n;
            }
            changed = true;
        }
        i += 1;
    }
    (e, changed)
}

// ---------------------------------------------------------------------------
// 3. IRTerminalValueInliner
// ---------------------------------------------------------------------------

/// `IRTerminalValueInliner`: fold `temp = expr; return/throw temp` into the
/// terminal statement for compiler temporaries.
///
/// Pipeline slots: `// slot: ... TerminalValueInliner` (two instances).
pub fn terminal_value_inliner(ctx: &mut PassCtx) -> bool {
    let users = UserInfo::build(ctx);
    let addr = AddrSets::build(ctx.ir);
    let mut changed = false;
    let mut blocks = Vec::new();
    walk_blocks(ctx.ir, |_, b| blocks.push(b));
    for b in blocks {
        loop {
            let list = ctx.ir.block(b).to_vec();
            let mut folded = false;
            for i in 0..list.len().saturating_sub(1) {
                let stmt = list[i];
                let nxt = list[i + 1];
                let Stmt::Assign { target, value: expr } = ctx.ir[stmt] else {
                    continue;
                };
                let Some(temp) = as_local(ctx.ir, target) else {
                    continue;
                };
                if users.names.contains(&*ctx.ir[temp].name) || addr.is_taken(ctx.ir, temp) {
                    continue;
                }
                let value_slot: Option<usize> = match &ctx.ir[nxt] {
                    Stmt::Return { value: Some(_) } => Some(0),
                    Stmt::Throw { .. } => Some(0),
                    _ => None,
                };
                if value_slot.is_none() {
                    continue;
                }
                // `return c ? a : b` keeps its join block: don't fold a
                // ternary into a return.
                if matches!(ctx.ir[expr], Expr::Ternary { .. })
                    && matches!(ctx.ir[nxt], Stmt::Return { .. })
                {
                    continue;
                }
                // Direct `return temp` / `throw temp`.
                let cur_value = match &ctx.ir[nxt] {
                    Stmt::Return { value } => *value,
                    Stmt::Throw { value } => Some(*value),
                    _ => None,
                };
                let Some(cur) = cur_value else { continue };
                let done = if expr_eq_target(ctx.ir, cur, target) {
                    set_stmt_value(ctx.ir, nxt, expr);
                    true
                } else {
                    subst_leftmost(ctx.ir, nxt, temp, expr)
                };
                if !done {
                    continue;
                }
                inherit_src(ctx.ir, nxt, stmt);
                // Remove the assignment: mark by swapping with last then
                // truncating is wrong for order; rebuild below instead.
                ctx.ir.block_mut(b).remove(i);
                folded = true;
                changed = true;
                break;
            }
            if !folded {
                break;
            }
        }
    }
    changed
}

/// Gate for [`terminal_value_inliner`].
pub fn terminal_value_inliner_gate(ctx: &PassCtx) -> bool {
    ctx.ir.stmts.iter().any(|s| {
        matches!(s, Stmt::Return { value: Some(_) } | Stmt::Throw { .. })
    }) && ctx.ir.stmts.iter().any(|s| matches!(s, Stmt::Assign { .. }))
}

/// Set the value operand of a Return/Throw statement.
fn set_stmt_value(ir: &mut Ir, s: StmtId, v: ExprId) {
    match &mut ir.stmts[s.0 as usize] {
        Stmt::Return { value } => *value = Some(v),
        Stmt::Throw { value } => *value = v,
        _ => {}
    }
}

/// `_subst_leftmost`: fold into the leftmost operand of an arithmetic chain
/// (or arg0 of a const-target call), copying only the modified spine.
fn subst_leftmost(ir: &mut Ir, stmt: StmtId, local: LocalId, replacement: ExprId) -> bool {
    let cur = match &ir[stmt] {
        Stmt::Return { value: Some(v) } => *v,
        Stmt::Throw { value } => *value,
        _ => return false,
    };
    if count_expr_local(ir, cur, local) != 1 {
        return false;
    }
    // Descend the first-evaluated spine.
    let mut spine: Vec<ExprId> = Vec::new();
    let mut node = cur;
    while !expr_is_local(ir, node, local) {
        match &ir[node] {
            Expr::Arithmetic { left, .. } => {
                spine.push(node);
                node = *left;
            }
            Expr::Call {
                target: Some(t),
                args,
                ..
            } if !args.is_empty() && matches!(ir[*t], Expr::Const { .. }) => {
                spine.push(node);
                node = args[0];
            }
            _ => return false,
        }
    }
    // Rebuild the spine with shallow copies (crashlink `copy.copy`).
    let mut result = replacement;
    for &parent in spine.iter().rev() {
        let mut node_copy = ir[parent].clone();
        match &mut node_copy {
            Expr::Arithmetic { left, .. } => *left = result,
            Expr::Call { args, .. } => {
                let mut new_args = args.clone();
                new_args[0] = result;
                if let Expr::Call { args: a, .. } = &mut node_copy {
                    *a = new_args;
                }
            }
            _ => unreachable!(),
        }
        result = ir.push_expr(node_copy);
    }
    set_stmt_value(ir, stmt, result);
    true
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// 4. IRConditionInliner
// ---------------------------------------------------------------------------

/// `IRConditionInliner`: fold `temp = expr; if/while x = temp/return temp/...`
/// into the consumer for compiler temporaries, including inside `Expr::Bool`
/// conditions.
///
/// Pipeline slots: after `ChainAssignFolder`, and again after the second
/// `SelfAssignOptimizer` (`// slot: ... ConditionInliner`).
pub fn condition_inliner(ctx: &mut PassCtx) -> bool {
    let users = UserInfo::build(ctx);
    let addr = AddrSets::build(ctx.ir);
    let mut try_blocks: Option<HashSet<StmtId>> = None;
    let mut outer_loops: Option<HashMap<StmtId, Option<StmtId>>> = None;
    let mut mentions: Option<MentionIndex> = None;
    let mut changed = false;
    // Pre-order like crashlink's `visit`: a block's own statements are
    // folded before the blocks nested inside them are visited. Shared
    // blocks are visited once.
    let mut blocks = Vec::new();
    walk_blocks(ctx.ir, |_, b| blocks.push(b));
    for b in blocks {
        changed |= condition_inliner_block(
            ctx,
            &users,
            &addr,
            b,
            &mut try_blocks,
            &mut outer_loops,
            &mut mentions,
        );
    }
    changed
}

/// Gate for [`condition_inliner`]: an assignment followed in its block by a
/// conditional, loop, assignment, return or bare expression statement.
pub fn condition_inliner_gate(ctx: &PassCtx) -> bool {
    reachable_stmts(ctx.ir).iter().any(|&s| {
        let Stmt::Block(list) = &ctx.ir[s] else {
            return false;
        };
        list.windows(2).any(|w| {
            matches!(ctx.ir[w[0]], Stmt::Assign { .. })
                && matches!(
                    ctx.ir[w[1]],
                    Stmt::Conditional { .. }
                        | Stmt::While { .. }
                        | Stmt::Assign { .. }
                        | Stmt::Return { .. }
                        | Stmt::Expr { .. }
                )
        })
    })
}

/// `_visit_block_pass`: one scan of block `b`'s statement list.
#[allow(clippy::too_many_arguments)]
fn condition_inliner_block(
    ctx: &mut PassCtx,
    users: &UserInfo,
    addr: &AddrSets,
    b: StmtId,
    try_blocks: &mut Option<HashSet<StmtId>>,
    outer_loops: &mut Option<HashMap<StmtId, Option<StmtId>>>,
    mentions: &mut Option<MentionIndex>,
) -> bool {
    let mut new_statements: Vec<StmtId> = Vec::new();
    let mut changed = false;
    let list = ctx.ir.block(b).to_vec();
    let mut i = 0usize;
    while i < list.len() {
        let current_stmt = list[i];
        let mut inlined_something = false;

        let assign = match &ctx.ir[current_stmt] {
            Stmt::Assign { target, value } => Some((*target, *value)),
            _ => None,
        };
        if let Some((target, expr_to_inline)) = assign {
            let assigned_local = as_local(ctx.ir, target);
            let peek = list.get(i + 1).copied();
            let move_only = ctx.has_effects(expr_to_inline);
            let addr_blocked = assigned_local.is_some_and(|l| {
                addr.is_taken(ctx.ir, l) || addr.reads_taken(ctx.ir, expr_to_inline)
            });
            // A non-local target never matches a condition/return consumer;
            // keep it (crashlink still walks it, but no rule fires).
            if assigned_local.is_none()
                || addr_blocked
                || (move_only
                    && !(matches!(peek.map(|p| &ctx.ir[p]), Some(Stmt::Conditional { .. }))
                        && is_movable_read(ctx, expr_to_inline)))
            {
                new_statements.push(current_stmt);
                i += 1;
                continue;
            }
            let local = assigned_local.unwrap();
            // User variables and preheader copies are never folded away; an
            // update in place (`x = x - 1`) reads the storage it writes.
            if users.is_user_scoped(ctx.ir, local)
                || is_preheader_copy(ctx, current_stmt)
                || Lifetime::new(ctx.ir).reads_expr(expr_to_inline, local)
            {
                new_statements.push(current_stmt);
                i += 1;
                continue;
            }

            if i + 1 < list.len() {
                let next_stmt = list[i + 1];
                // Copy the operand fields up front so `ctx.ir` can be
                // mutated inside the arms.
                enum Next {
                    Conditional {
                        cond: ExprId,
                        then_blk: StmtId,
                        else_blk: StmtId,
                    },
                    While {
                        cond: ExprId,
                        body: StmtId,
                    },
                    Assign {
                        target: ExprId,
                        value: ExprId,
                    },
                    Return {
                        value: Option<ExprId>,
                    },
                    ExprStmt {
                        expr: ExprId,
                    },
                    Other,
                }
                let next = match &ctx.ir[next_stmt] {
                    Stmt::Conditional {
                        cond,
                        then_blk,
                        else_blk,
                    } => Next::Conditional {
                        cond: *cond,
                        then_blk: *then_blk,
                        else_blk: *else_blk,
                    },
                    Stmt::While { cond, body, .. } => Next::While {
                        cond: *cond,
                        body: *body,
                    },
                    Stmt::Assign { target, value } => Next::Assign {
                        target: *target,
                        value: *value,
                    },
                    Stmt::Return { value } => Next::Return { value: *value },
                    Stmt::Expr { expr } => Next::ExprStmt { expr: *expr },
                    _ => Next::Other,
                };
                match next {
                    Next::Conditional {
                        cond,
                        then_blk,
                        else_blk,
                    } => {
                        let used_outside = cond_local_used_outside(
                            ctx.ir,
                            local,
                            &[then_blk, else_blk],
                            &list[i + 2..],
                        );
                        if cond_reassigns_local(ctx.ir, local, &[then_blk, else_blk]) {
                            new_statements.push(current_stmt);
                            i += 1;
                            continue;
                        }
                        if move_only && used_outside {
                            new_statements.push(current_stmt);
                            i += 1;
                            continue;
                        }
                        if expr_eq_target(ctx.ir, cond, target) {
                            if used_outside && !is_safe_to_duplicate(ctx, expr_to_inline, local) {
                                new_statements.push(current_stmt);
                                i += 1;
                                continue;
                            }
                            set_cond(ctx.ir, next_stmt, expr_to_inline);
                            if used_outside {
                                new_statements.push(current_stmt);
                            }
                            inherit_src(ctx.ir, next_stmt, current_stmt);
                            new_statements.push(next_stmt);
                            i += 2;
                            inlined_something = true;
                        } else if matches!(ctx.ir[cond], Expr::Bool { .. }) {
                            if used_outside && !is_safe_to_duplicate(ctx, expr_to_inline, local) {
                                new_statements.push(current_stmt);
                                i += 1;
                                continue;
                            }
                            if let Some(modified) =
                                try_inline_into_boolexpr(ctx.ir, cond, target, expr_to_inline)
                            {
                                set_cond(ctx.ir, next_stmt, modified);
                                if used_outside {
                                    new_statements.push(current_stmt);
                                }
                                inherit_src(ctx.ir, next_stmt, current_stmt);
                                new_statements.push(next_stmt);
                                i += 2;
                                inlined_something = true;
                            }
                        }
                    }
                    Next::While { cond, body } => {
                        if !inlined_something {
                            let used_outside =
                                cond_local_used_outside(ctx.ir, local, &[body], &list[i + 2..]);
                            // A loop body rewriting an operand the condition
                            // reads makes inlining unsound (`for (i in 0...t)`).
                            let mut reassigned_in_branch =
                                cond_reassigns_local(ctx.ir, local, &[body]);
                            reassigned_in_branch = reassigned_in_branch
                                || loop_body_writes_operand(ctx.ir, body, expr_to_inline);
                            if reassigned_in_branch {
                                new_statements.push(current_stmt);
                                i += 1;
                                continue;
                            }
                            let loop_cost = has_loop_condition_cost(ctx, expr_to_inline);
                            if expr_eq_target(ctx.ir, cond, target) {
                                if (used_outside
                                    && !is_safe_to_duplicate(ctx, expr_to_inline, local))
                                    || loop_cost
                                {
                                    new_statements.push(current_stmt);
                                    i += 1;
                                    continue;
                                }
                                set_cond(ctx.ir, next_stmt, expr_to_inline);
                                if used_outside {
                                    new_statements.push(current_stmt);
                                }
                                inherit_src(ctx.ir, next_stmt, current_stmt);
                                new_statements.push(next_stmt);
                                i += 2;
                                inlined_something = true;
                            } else if matches!(ctx.ir[cond], Expr::Bool { .. }) {
                                if (used_outside
                                    && !is_safe_to_duplicate(ctx, expr_to_inline, local))
                                    || loop_cost
                                {
                                    new_statements.push(current_stmt);
                                    i += 1;
                                    continue;
                                }
                                if let Some(modified) = try_inline_into_boolexpr(
                                    ctx.ir, cond, target, expr_to_inline,
                                ) {
                                    set_cond(ctx.ir, next_stmt, modified);
                                    if used_outside {
                                        new_statements.push(current_stmt);
                                    }
                                    inherit_src(ctx.ir, next_stmt, current_stmt);
                                    new_statements.push(next_stmt);
                                    i += 2;
                                    inlined_something = true;
                                }
                            }
                        }
                    }
                    Next::Assign {
                        target: n_target,
                        value: n_value,
                    } if !inlined_something => {
                        // `used_outside`: is `local` read after `next_stmt`,
                        // before a write that ends this value?
                        let mut used_outside = false;
                        let consumer_kills = as_local(ctx.ir, n_target)
                            .is_some_and(|t| local_kills(ctx.ir, t, local));
                        if !consumer_kills {
                            for &s in &list[i + 2..] {
                                if stmt_contains_local_read(ctx.ir, s, local) {
                                    used_outside = true;
                                    break;
                                }
                                if let Stmt::Assign { target: t, .. } = &ctx.ir[s] {
                                    if let Expr::Local { local: tl } = ctx.ir[*t] {
                                        if local_kills(ctx.ir, tl, local) {
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                        // In a loop, the next iteration reads whatever the
                        // body leaves behind.
                        if !used_outside {
                            used_outside = read_elsewhere_in_loop(
                                ctx.ir,
                                b,
                                local,
                                &[current_stmt, next_stmt],
                                outer_loops,
                            );
                        }
                        // A block hands its values on: a try body/handler
                        // leaves its result for the code after the statement,
                        // an update in place is a variable, or `v = tmp` is a
                        // compiler alias of a user variable.
                        if !used_outside
                            && (try_blocks
                                .get_or_insert_with(|| handler_blocks(ctx.ir))
                                .contains(&b)
                                || expr_contains_local(ctx.ir, expr_to_inline, local)
                                || (expr_eq_target(ctx.ir, n_value, target)
                                    && as_local(ctx.ir, n_target)
                                        .is_some_and(|t| users.is_user_scoped(ctx.ir, t))))
                            && read_beyond(ctx.ir, local, next_stmt, mentions)
                            && !as_local(ctx.ir, n_target)
                                .is_some_and(|t| local_kills(ctx.ir, t, local))
                        {
                            used_outside =
                                !Lifetime::new(ctx.ir).dead_after(b, i + 1, local);
                        }
                        if used_outside && !is_safe_to_duplicate(ctx, expr_to_inline, local) {
                            new_statements.push(current_stmt);
                            i += 1;
                            continue;
                        }
                        if let Some(modified_rhs) =
                            try_inline_into_generic_expr(ctx.ir, n_value, target, expr_to_inline)
                        {
                            set_assign_value(ctx.ir, next_stmt, modified_rhs);
                            if used_outside {
                                new_statements.push(current_stmt);
                            }
                            inherit_src(ctx.ir, next_stmt, current_stmt);
                            new_statements.push(next_stmt);
                            i += 2;
                            inlined_something = true;
                        }
                    }
                    Next::Return { value } if !inlined_something => {
                        if let Some(cur) = value {
                            if expr_eq_target(ctx.ir, cur, target) {
                                set_stmt_value(ctx.ir, next_stmt, expr_to_inline);
                                inherit_src(ctx.ir, next_stmt, current_stmt);
                                new_statements.push(next_stmt);
                                i += 2;
                                inlined_something = true;
                            } else if let Some(modified) = try_inline_into_generic_expr(
                                ctx.ir, cur, target, expr_to_inline,
                            ) {
                                set_stmt_value(ctx.ir, next_stmt, modified);
                                inherit_src(ctx.ir, next_stmt, current_stmt);
                                new_statements.push(next_stmt);
                                i += 2;
                                inlined_something = true;
                            }
                        }
                    }
                    Next::ExprStmt { expr } if !inlined_something => {
                        if let Some(modified) =
                            try_inline_into_generic_expr(ctx.ir, expr, target, expr_to_inline)
                        {
                            // `modified_next_expr.adopt(current_stmt, next_stmt)`:
                            // the replacement may be a new root (`expr_to_inline`
                            // itself); write it back into the statement slot.
                            if let Stmt::Expr { expr: slot } =
                                &mut ctx.ir.stmts[next_stmt.0 as usize]
                            {
                                *slot = modified;
                            }
                            inherit_src(ctx.ir, next_stmt, current_stmt);
                            new_statements.push(next_stmt);
                            i += 2;
                            inlined_something = true;
                        }
                    }
                    // Guarded arms above don't count toward exhaustivity;
                    // `inlined_something` is always false here.
                    Next::Assign { .. } | Next::Return { .. } | Next::ExprStmt { .. } => {}
                    Next::Other => {}
                }
            }
        }

        if !inlined_something {
            new_statements.push(current_stmt);
            i += 1;
        } else {
            changed = true;
        }
    }

    if changed {
        *ctx.ir.block_mut(b) = new_statements;
    }
    changed
}

/// `_handler_blocks`: bodies of try statements and their handlers — the
/// blocks whose last values are read by the code after the statement.
fn handler_blocks(ir: &Ir) -> HashSet<StmtId> {
    let mut found = HashSet::new();
    let mut pending = vec![ir.root];
    let mut seen = Visited::default();
    while let Some(node) = pending.pop() {
        if !seen.insert(node.0 as usize) {
            continue;
        }
        if let Stmt::TryCatch {
            try_blk,
            catch_blk,
            extra_catches,
            ..
        } = &ir[node]
        {
            found.insert(*try_blk);
            found.insert(*catch_blk);
            found.extend(extra_catches.iter().map(|(_, h)| *h));
        }
        pending.extend(ir.child_stmts(node));
    }
    found
}

/// `_is_movable_read`: a plain field/element read whose only effect is
/// throwing; its operands must be equally quiet.
fn is_movable_read(ctx: &PassCtx, e: ExprId) -> bool {
    match &ctx.ir[e] {
        Expr::Field { target, .. } => !ctx.has_effects(*target),
        Expr::ArrayAccess { array, index, .. } => {
            !ctx.has_effects(*array) && !ctx.has_effects(*index)
        }
        _ => false,
    }
}

/// `_is_safe_to_duplicate`: re-evaluating `expr` after `assigned_local`'s
/// storage changed would read the new value; also requires no observable
/// effects.
fn is_safe_to_duplicate(ctx: &PassCtx, expr: ExprId, assigned_local: LocalId) -> bool {
    let lifetime = Lifetime::new(ctx.ir);
    if lifetime.reads_expr(expr, assigned_local) {
        return false;
    }
    !ctx.has_effects(expr)
}

/// `_has_loop_condition_cost`: folding `expr` into a while condition would
/// re-run real work every iteration.
fn has_loop_condition_cost(ctx: &PassCtx, expr: ExprId) -> bool {
    match &ctx.ir[expr] {
        Expr::Const { .. } | Expr::Local { .. } => false,
        Expr::Arithmetic { .. } | Expr::Cast { .. } | Expr::Neg { .. } => true,
        Expr::Field { target, .. } => has_loop_condition_cost(ctx, *target),
        Expr::ArrayAccess { array, index, .. } => {
            has_loop_condition_cost(ctx, *array) || has_loop_condition_cost(ctx, *index)
        }
        Expr::Not { .. } | Expr::TypeKind { .. } => {
            let mut i = 0;
            while let Some(c) = expr_child(&ctx.ir[expr], i) {
                if has_loop_condition_cost(ctx, c) {
                    return true;
                }
                i += 1;
            }
            false
        }
        _ => true,
    }
}

/// `_local_used_outside_condition`: `local` is read in the conditional's
/// branches/body or in `later` statements (a top-level write kills it).
fn cond_local_used_outside(
    ir: &Ir,
    local: LocalId,
    blocks: &[StmtId],
    later: &[StmtId],
) -> bool {
    for &blk in blocks {
        for &s in stmts_of(ir, blk) {
            if stmt_contains_local_read(ir, s, local) {
                return true;
            }
        }
    }
    for &s in later {
        if stmt_contains_local_read(ir, s, local) {
            return true;
        }
        // A top-level write to the register kills the value; later reads
        // belong to the new value.
        if let Stmt::Assign { target, .. } = &ir[s] {
            if let Expr::Local { local: t } = ir[*target] {
                if local_kills(ir, t, local) {
                    break;
                }
            }
        }
    }
    false
}

/// `_local_reassigned_in_conditional`: a branch/body assigns `local` itself
/// (name equality, like crashlink).
fn cond_reassigns_local(ir: &Ir, local: LocalId, blocks: &[StmtId]) -> bool {
    fn walk_stmt(ir: &Ir, s: StmtId, local: LocalId) -> bool {
        if let Stmt::Assign { target, .. } = &ir[s] {
            if let Expr::Local { local: t } = ir[*target] {
                if ir[t].name == ir[local].name {
                    return true;
                }
            }
        }
        // `IRBlock` children iterate their statements; other statement
        // children recurse directly (crashlink's `walk`).
        ir.child_stmts(s).iter().any(|&c| {
            if matches!(ir[c], Stmt::Block(_)) {
                stmts_of(ir, c).iter().any(|&sub| walk_stmt(ir, sub, local))
            } else {
                walk_stmt(ir, c, local)
            }
        })
    }
    blocks.iter().any(|&blk| {
        stmts_of(ir, blk).iter().any(|&s| walk_stmt(ir, s, local))
    })
}

/// `_loop_body_writes_operand`: the loop body assigns a local `expr` reads.
fn loop_body_writes_operand(ir: &Ir, body: StmtId, expr: ExprId) -> bool {
    let mut names: HashSet<Box<str>> = HashSet::new();
    walk_expr(ir, expr, &mut |x| {
        if let Expr::Local { local } = ir[x] {
            names.insert(ir[local].name.clone());
        }
    });
    if names.is_empty() {
        return false;
    }
    let mut pending = vec![body];
    let mut seen = Visited::default();
    while let Some(node) = pending.pop() {
        if !seen.insert(node.0 as usize) {
            continue;
        }
        if let Stmt::Assign { target, .. } = &ir[node] {
            if let Expr::Local { local: t } = ir[*target] {
                if names.contains(&*ir[t].name) {
                    return true;
                }
            }
        }
        pending.extend(ir.child_stmts(node));
    }
    false
}

/// `_read_elsewhere_in_loop`: whether `local` is read, outside `skip`,
/// anywhere in the outermost loop containing `block`.
fn read_elsewhere_in_loop(
    ir: &Ir,
    block: StmtId,
    local: LocalId,
    skip: &[StmtId],
    outer_loops: &mut Option<HashMap<StmtId, Option<StmtId>>>,
) -> bool {
    fn is_loop(ir: &Ir, s: StmtId) -> bool {
        matches!(
            ir[s],
            Stmt::While { .. }
                | Stmt::PrimitiveLoop { .. }
                | Stmt::ForEach { .. }
                | Stmt::IntRange { .. }
        )
    }

        // Each block's outermost loop is learned for the whole function in one
        // walk; a block made since is searched for.
        let map = outer_loops.get_or_insert_with(|| {
            let mut map = HashMap::new();
            // (node, enclosing loop); `push_children_rev_local` already yields
            // children in pop order = source order, so the first occurrence
            // in tree order wins.
            let mut walk: Vec<(StmtId, Option<StmtId>)> = vec![(ir.root, None)];
            while let Some((node, enclosing)) = walk.pop() {
                if matches!(ir[node], Stmt::Block(_)) {
                    map.entry(node).or_insert(enclosing);
                }
                let inner = match enclosing {
                    Some(e) => Some(e),
                    None if is_loop(ir, node) => Some(node),
                    None => None,
                };
                let mut kids = Vec::new();
                push_children_rev_local(ir, node, &mut kids);
                for k in kids {
                    walk.push((k, inner));
                }
            }
            map
        });
    let loop_id = match map.get(&block) {
        Some(l) => *l,
        None => find_enclosing_loop(ir, block),
    };
    let Some(loop_id) = loop_id else {
        return false;
    };

    // Only locals compare structurally; every other node is skipped by
    // identity (`StmtId` equality stands in for `is`).
    let skip_ids: HashSet<StmtId> = skip.iter().copied().collect();

    fn reads(ir: &Ir, node: StmtId, local: LocalId, skip_ids: &HashSet<StmtId>) -> bool {
        if skip_ids.contains(&node) {
            return false;
        }
        match &ir[node] {
            Stmt::Assign { target, value } => {
                // A compound target still reads `local` to compute the
                // containing object / index; a plain local target is a pure
                // redefinition. `_expr_contains_local` compares locals by
                // name+type only (no `same_register`).
                if !matches!(ir[*target], Expr::Local { .. })
                    && expr_contains_local(ir, *target, local)
                {
                    return true;
                }
                expr_contains_local(ir, *value, local)
            }
            _ => {
                // Expression operands, then child statements (crashlink's
                // `get_children` yields both; expression leaves match
                // `node == local or node.same_register(local)`).
                let mut i = 0;
                while let Some(e) = stmt_expr(&ir[node], i) {
                    if expr_reads_local(ir, e, local) {
                        return true;
                    }
                    i += 1;
                }
                ir.child_stmts(node)
                    .iter()
                    .any(|&c| reads(ir, c, local, skip_ids))
            }
        }
    }
    reads(ir, loop_id, local, &skip_ids)
}

/// `find` fallback: the outermost loop containing `block`, searched from the
/// root (used only for blocks created after the map was built).
fn find_enclosing_loop(ir: &Ir, block: StmtId) -> Option<StmtId> {
    fn is_loop(ir: &Ir, s: StmtId) -> bool {
        matches!(
            ir[s],
            Stmt::While { .. }
                | Stmt::PrimitiveLoop { .. }
                | Stmt::ForEach { .. }
                | Stmt::IntRange { .. }
        )
    }
    fn find(ir: &Ir, node: StmtId, enclosing: Option<StmtId>, block: StmtId) -> Option<StmtId> {
        if node == block {
            return enclosing;
        }
        let inner = match enclosing {
            Some(e) => Some(e),
            None if is_loop(ir, node) => Some(node),
            None => None,
        };
        for child in ir.child_stmts(node) {
            if let Some(f) = find(ir, child, inner, block) {
                return Some(f);
            }
        }
        None
    }
    find(ir, ir.root, None, block)
}

/// `expr == local or expr.same_register(local)` for an `Expr::Local` read.
fn expr_reads_local(ir: &Ir, e: ExprId, local: LocalId) -> bool {
    match &ir[e] {
        Expr::Local { local: l } => local_eq(ir, *l, local) || same_register(ir, *l, local),
        Expr::Unlifted { .. } => true,
        _ => {
            let mut i = 0;
            while let Some(c) = expr_child(&ir[e], i) {
                if expr_reads_local(ir, c, local) {
                    return true;
                }
                i += 1;
            }
            false
        }
    }
}

/// `push_children_rev` is private to `util`; replicate the child order used
/// by the outer-loop map (source order reversed for stack pushes).
fn push_children_rev_local(ir: &Ir, id: StmtId, out: &mut Vec<StmtId>) {
    match &ir[id] {
        Stmt::Block(list) => out.extend(list.iter().rev().copied()),
        Stmt::Conditional {
            then_blk, else_blk, ..
        } => {
            out.push(*else_blk);
            out.push(*then_blk);
        }
        Stmt::While { body, .. } | Stmt::ForEach { body, .. } | Stmt::IntRange { body, .. } => {
            out.push(*body)
        }
        Stmt::PrimitiveLoop { cond, body } => {
            out.push(*body);
            out.push(*cond);
        }
        Stmt::TryCatch {
            try_blk,
            catch_blk,
            extra_catches,
            ..
        } => {
            out.extend(extra_catches.iter().rev().map(|(_, b)| *b));
            out.push(*catch_blk);
            out.push(*try_blk);
        }
        Stmt::Switch { cases, default, .. } => {
            out.push(*default);
            out.extend(cases.iter().rev().map(|(_, b)| *b));
        }
        _ => {}
    }
}

/// `_read_beyond`: whether `local` is read anywhere other than by
/// `consumer`, using the function-wide mention census (counts only shrink
/// during the pass, so a count of one proves nothing else reads it).
fn read_beyond(
    ir: &Ir,
    local: LocalId,
    _consumer: StmtId,
    mentions: &mut Option<MentionIndex>,
) -> bool {
    let index = mentions.get_or_insert_with(|| MentionIndex::build(ir));
    if index.unreliable {
        return true;
    }
    let name = &*ir[local].name;
    let mut reads = index.reads_by_name.get(name).copied().unwrap_or(0);
    reads = reads.max(
        index
            .reads_by_reg
            .get(&ir[local].reg)
            .copied()
            .unwrap_or(0),
    );
    reads > 1
}

/// `IRMentionIndex` reduced to what `_read_beyond` needs: read counts per
/// local name and per register, plus the `unreliable` flag. Built once per
/// pass run like crashlink's lazily-cached index.
struct MentionIndex {
    unreliable: bool,
    reads_by_name: HashMap<Box<str>, u32>,
    reads_by_reg: HashMap<u32, u32>,
}

impl MentionIndex {
    /// Count reads per local name and per register. Like crashlink's
    /// `IRMentionIndex`, shared subtrees are walked once per occurrence
    /// (mentions multiply); a block reachable twice marks the index
    /// `unreliable`, as does any unlifted opcode.
    fn build(ir: &Ir) -> MentionIndex {
        let mut index = MentionIndex {
            unreliable: false,
            reads_by_name: HashMap::new(),
            reads_by_reg: HashMap::new(),
        };
        let mut done_blocks: HashSet<StmtId> = HashSet::new();
        let mut stack = vec![ir.root];
        while let Some(node) = stack.pop() {
            if matches!(ir[node], Stmt::Block(_)) && !done_blocks.insert(node) {
                index.unreliable = true;
            }
            if matches!(ir[node], Stmt::Unlifted { .. }) {
                index.unreliable = true;
            }
            // Record mentions: a plain local assignment target is a write,
            // everything else is walked as reads.
            match &ir[node] {
                Stmt::Assign { target, value } => {
                    if !matches!(ir[*target], Expr::Local { .. }) {
                        index.expr_reads(ir, *target);
                    }
                    index.expr_reads(ir, *value);
                }
                _ => {
                    let mut i = 0;
                    while let Some(e) = stmt_expr(&ir[node], i) {
                        index.expr_reads(ir, e);
                        i += 1;
                    }
                }
            }
            let mut kids = Vec::new();
            push_children_rev_local(ir, node, &mut kids);
            stack.extend(kids);
        }
        index
    }

    fn expr_reads(&mut self, ir: &Ir, e: ExprId) {
        walk_expr(ir, e, &mut |x| {
            if let Expr::Local { local } = ir[x] {
                *self.reads_by_name.entry(ir[local].name.clone()).or_insert(0) += 1;
                *self.reads_by_reg.entry(ir[local].reg).or_insert(0) += 1;
            }
            if matches!(ir[x], Expr::Unlifted { .. }) {
                self.unreliable = true;
            }
        });
    }
}

/// `_try_inline_into_boolexpr`: substitute `expr_to_inline` for `target`
/// inside a `Bool` condition's left/right operands.
fn try_inline_into_boolexpr(
    ir: &mut Ir,
    bool_expr: ExprId,
    target: ExprId,
    expr_to_inline: ExprId,
) -> Option<ExprId> {
    let Expr::Bool { left, right, .. } = ir[bool_expr] else {
        return None;
    };
    let mut new_left = left;
    let mut new_right = right;
    let mut modified = false;

    if let Some(l) = left {
        if expr_eq_target(ir, l, target) {
            new_left = Some(expr_to_inline);
            modified = true;
        } else {
            let inlined = try_inline_into_generic_expr(ir, l, target, expr_to_inline);
            if let Some(n) = inlined {
                new_left = Some(n);
                modified = true;
            }
        }
    }
    if let Some(r) = right {
        if expr_eq_target(ir, r, target) {
            new_right = Some(expr_to_inline);
            modified = true;
        } else {
            let inlined = try_inline_into_generic_expr(ir, r, target, expr_to_inline);
            if let Some(n) = inlined {
                new_right = Some(n);
                modified = true;
            }
        }
    }

    if modified {
        if let Expr::Bool { left, right, .. } = &mut ir.exprs[bool_expr.0 as usize] {
            *left = new_left;
            *right = new_right;
        }
        return Some(bool_expr);
    }
    None
}

/// `_try_inline_into_generic_expr`: substitute `expr_to_inline` for `target`
/// inside the expression kinds crashlink handles (arithmetic, bool, call,
/// cast, field). Mutates in place; returns the (same) root on change.
fn try_inline_into_generic_expr(
    ir: &mut Ir,
    current_expr: ExprId,
    target: ExprId,
    expr_to_inline: ExprId,
) -> Option<ExprId> {
    if expr_eq_target(ir, current_expr, target) {
        return Some(expr_to_inline);
    }
    match &ir[current_expr] {
        Expr::Arithmetic { .. } => {
            let (l, r) = match &ir[current_expr] {
                Expr::Arithmetic { left, right, .. } => (*left, *right),
                _ => unreachable!(),
            };
            let mut made_change = false;
            let mut new_left = l;
            let mut new_right = r;
            if let Some(n) = try_inline_into_generic_expr(ir, l, target, expr_to_inline) {
                new_left = n;
                made_change = true;
            }
            if let Some(n) = try_inline_into_generic_expr(ir, r, target, expr_to_inline) {
                new_right = n;
                made_change = true;
            }
            if made_change {
                if let Expr::Arithmetic { left, right, .. } =
                    &mut ir.exprs[current_expr.0 as usize]
                {
                    *left = new_left;
                    *right = new_right;
                }
                return Some(current_expr);
            }
            None
        }
        Expr::Bool { .. } => try_inline_into_boolexpr(ir, current_expr, target, expr_to_inline),
        Expr::Call { .. } => {
            // Snapshot the arg count first.
            let n_args = match &ir[current_expr] {
                Expr::Call { args, .. } => args.len(),
                _ => unreachable!(),
            };
            let mut made_change = false;
            let mut new_args: Vec<ExprId> = Vec::with_capacity(n_args);
            for i in 0..n_args {
                let arg = match &ir[current_expr] {
                    Expr::Call { args, .. } => args[i],
                    _ => unreachable!(),
                };
                match try_inline_into_generic_expr(ir, arg, target, expr_to_inline) {
                    Some(n) => {
                        new_args.push(n);
                        made_change = true;
                    }
                    None => new_args.push(arg),
                }
            }
            // The callee expression itself only accepts const/local/field/
            // none replacements (crashlink's isinstance guard).
            let mut new_target = match &ir[current_expr] {
                Expr::Call { target: t, .. } => *t,
                _ => unreachable!(),
            };
            if let Some(t) = new_target {
                if let Some(n) = try_inline_into_generic_expr(ir, t, target, expr_to_inline) {
                    let ok = matches!(
                        ir[n],
                        Expr::Const { .. } | Expr::Local { .. } | Expr::Field { .. }
                    );
                    if ok {
                        new_target = Some(n);
                        made_change = true;
                    }
                }
            }
            if made_change {
                if let Expr::Call { target: t, args, .. } =
                    &mut ir.exprs[current_expr.0 as usize]
                {
                    *t = new_target;
                    *args = new_args;
                }
                return Some(current_expr);
            }
            None
        }
        Expr::Cast { expr, .. } => {
            let inner = *expr;
            if let Some(n) = try_inline_into_generic_expr(ir, inner, target, expr_to_inline) {
                if let Expr::Cast { expr, .. } = &mut ir.exprs[current_expr.0 as usize] {
                    *expr = n;
                }
                return Some(current_expr);
            }
            None
        }
        Expr::Field { target: t, .. } => {
            let inner = *t;
            if let Some(n) = try_inline_into_generic_expr(ir, inner, target, expr_to_inline) {
                if let Expr::Field { target: ts, .. } =
                    &mut ir.exprs[current_expr.0 as usize]
                {
                    *ts = n;
                }
                return Some(current_expr);
            }
            None
        }
        _ => None,
    }
}

/// Set the condition operand of a `Conditional`/`While` statement.
fn set_cond(ir: &mut Ir, s: StmtId, cond: ExprId) {
    match &mut ir.stmts[s.0 as usize] {
        Stmt::Conditional { cond: c, .. } | Stmt::While { cond: c, .. } => *c = cond,
        _ => {}
    }
}

/// Set the value of an `Assign` statement.
fn set_assign_value(ir: &mut Ir, s: StmtId, value: ExprId) {
    if let Stmt::Assign { value: v, .. } = &mut ir.stmts[s.0 as usize] {
        *v = value;
    }
}

use hlbc::types::{RefType, Type};

// ---------------------------------------------------------------------------
// 4. IRTempAssignmentInliner (all five flag combinations)
// ---------------------------------------------------------------------------

/// Which `IRTempAssignmentInliner` instance this is (crashlink passes the
/// flags to the constructor; the pipeline uses five combinations).
#[derive(Clone, Copy, PartialEq, Eq)]
enum TempMode {
    /// `aggressive=False, past_kills=False, move_into_reads=False, final=False`
    Conservative,
    /// `aggressive=True`
    Aggressive,
    /// `aggressive=True, past_kills=True`
    PastKills,
    /// `aggressive=False, move_into_reads=True`
    MoveReads,
    /// `aggressive=False, move_into_reads=True, final=True`
    Final,
}

impl TempMode {
    fn aggressive(self) -> bool {
        matches!(self, TempMode::Aggressive | TempMode::PastKills)
    }
    fn past_kills(self) -> bool {
        self == TempMode::PastKills
    }
    fn move_into_reads(self) -> bool {
        matches!(self, TempMode::MoveReads | TempMode::Final)
    }
    fn final_(self) -> bool {
        self == TempMode::Final
    }
}

/// `_NARROW_NUMERIC_KINDS`: `Type.kind` values (== type-table indices) whose
/// declared type must survive inlining: U8 U16 I64 F32.
const NARROW_NUMERIC_KINDS: [usize; 4] = [1, 2, 4, 5];

/// `_WHOLE_FUNCTION_SCAN_LIMIT`: IR nodes above which the relaxed loop-temp
/// inlining does not scan the whole function per temp.
const WHOLE_FUNCTION_SCAN_LIMIT: usize = 4000;

/// How [`TempInliner::try_adjacent_inline`] resolved.
#[derive(Clone, Copy, PartialEq, Eq)]
enum AdjOutcome {
    /// Assignment kept; examine the next statement normally.
    Keep,
    /// `statements[i + 1]` was folded; run `_census_resume`.
    Resume,
    /// Definition kept and both statements consumed.
    Skip2,
}

fn ty_is_dyn(code: &hlbc::Bytecode, ty: RefType) -> bool {
    matches!(code[ty], Type::Dyn)
}

fn ty_is_null(code: &hlbc::Bytecode, ty: RefType) -> bool {
    matches!(code[ty], Type::Null(_))
}

fn ty_is_obj(code: &hlbc::Bytecode, ty: RefType) -> bool {
    matches!(code[ty], Type::Obj(_) | Type::Struct(_))
}

/// One `IRTempAssignmentInliner` instance: mode flags plus the lazily built
/// read census (`_ReadCensus`) and per-pass caches.
struct TempInliner<'a> {
    code: &'a hlbc::Bytecode,
    func: &'a hlbc::types::Function,
    tt: TypeTable,
    users: UserInfo,
    addr: AddrSets,
    mode: TempMode,
    /// `func.func.has_debug && func.func.assigns` non-empty — the `final`
    /// mode's extra gates.
    has_debug_assigns: bool,
    census: Option<ReadCensus>,
    /// Statements flagged `_no_user_inline`.
    no_user_inline: HashSet<StmtId>,
    function_size: Option<usize>,
}

/// `_ReadCensus`: read counts keyed by the `(name, ty)` identity
/// `IRLocal.__eq__`/`local_eq` uses. `by_name`/`by_reg` sharing is answered
/// by scanning `ir.locals` (crashlink indexes IRLocal objects; equivalent
/// because `local_eq` is name+type and register sharing is `local.reg`).
#[derive(Default)]
struct ReadCensus {
    counts: HashMap<(Box<str>, usize), i64>,
}

impl ReadCensus {
    fn key(ir: &Ir, l: LocalId) -> (Box<str>, usize) {
        (ir[l].name.clone(), ir[l].ty.0)
    }

    fn get(&self, ir: &Ir, l: LocalId) -> u32 {
        self.counts
            .get(&Self::key(ir, l))
            .copied()
            .unwrap_or(0)
            .max(0) as u32
    }

    fn add(&mut self, ir: &Ir, l: LocalId, step: i64) {
        *self.counts.entry(Self::key(ir, l)).or_insert(0) += step;
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CensusPart {
    All,
    Direct,
    Nested,
}

impl<'a> TempInliner<'a> {
    fn new(ctx: &PassCtx<'a>, mode: TempMode) -> Self {
        let has_debug_assigns = ctx.func.assigns.as_ref().is_some_and(|a| !a.is_empty());
        TempInliner {
            code: ctx.code,
            func: ctx.func,
            tt: ctx.tt,
            users: UserInfo::build(ctx),
            addr: AddrSets::build(ctx.ir),
            mode,
            has_debug_assigns,
            census: None,
            no_user_inline: HashSet::new(),
            function_size: None,
        }
    }

    /// `optimize()`: drop any stale census, then visit the root block.
    fn run(&mut self, ir: &mut Ir) -> bool {
        self.census = None;
        let root = ir.root;
        self.visit_block(ir, root, false, Continuation::new(), false)
    }

    // -- small predicates -------------------------------------------------

    /// `_is_user_local` (the IRTempAssignmentInliner version).
    fn is_user_local(&self, ir: &Ir, l: LocalId) -> bool {
        self.users.is_user_temp(ir, l)
    }

    fn is_address_taken(&self, ir: &Ir, l: LocalId) -> bool {
        self.addr.is_taken(ir, l)
    }

    fn reads_address_taken(&self, ir: &Ir, e: ExprId) -> bool {
        self.addr.reads_taken(ir, e)
    }

    /// `_use_is_speculative`: substituting into `stmt` could evaluate the
    /// expression on paths where it previously did not run.
    fn use_is_speculative(&self, ir: &Ir, s: StmtId) -> bool {
        matches!(
            ir[s],
            Stmt::Conditional { .. }
                | Stmt::While { .. }
                | Stmt::PrimitiveLoop { .. }
                | Stmt::ForEach { .. }
                | Stmt::IntRange { .. }
                | Stmt::Switch { .. }
        )
    }

    /// `_is_loop_body_block`: `child` is the body block of a loop statement.
    fn is_loop_body_block(&self, ir: &Ir, parent: StmtId, child: StmtId) -> bool {
        match &ir[parent] {
            Stmt::While { body, .. }
            | Stmt::ForEach { body, .. }
            | Stmt::IntRange { body, .. }
            | Stmt::PrimitiveLoop { body, .. } => *body == child,
            _ => false,
        }
    }

    /// `_is_hazard_block`: `child` is a loop body or a try/catch arm.
    fn is_hazard_block(&self, ir: &Ir, parent: StmtId, child: StmtId) -> bool {
        if self.is_loop_body_block(ir, parent, child) {
            return true;
        }
        if let Stmt::TryCatch {
            try_blk,
            catch_blk,
            extra_catches,
            ..
        } = &ir[parent]
        {
            return child == *try_blk
                || child == *catch_blk
                || extra_catches.iter().any(|(_, b)| *b == child);
        }
        false
    }

    // -- expression helpers -------------------------------------------------

    /// `_expr_operands`: the expressions `expr` is built from, in evaluation
    /// order (crashlink's explicit per-node-type dispatch == `expr_child`).
    fn expr_operands(&self, ir: &Ir, e: ExprId) -> Vec<ExprId> {
        let mut out = Vec::new();
        let mut i = 0;
        while let Some(c) = expr_child(&ir[e], i) {
            out.push(c);
            i += 1;
        }
        out
    }

    /// `_count_expr_occurrences`: like [`count_expr_local`] but
    /// never descends into `Ref`/`RefNew` (address-of is storage identity).
    fn count_expr_occurrences(&self, ir: &Ir, e: ExprId, local: LocalId) -> u32 {
        if matches!(ir[e], Expr::Ref { .. } | Expr::RefNew { .. }) {
            return 0;
        }
        if expr_is_local(ir, e, local) {
            return 1;
        }
        self.expr_operands(ir, e)
            .iter()
            .map(|&c| self.count_expr_occurrences(ir, c, local))
            .sum()
    }

    /// `_first_evaluated_occurrence`: `local` sits at the position `expr`'s
    /// evaluation order reaches first.
    fn first_evaluated_occurrence(
        &self,
        ir: &Ir,
        e: ExprId,
        local: LocalId,
        moved_ops: &HashSet<u32>,
    ) -> bool {
        if expr_is_local(ir, e, local) {
            return true;
        }
        if matches!(ir[e], Expr::Ref { .. } | Expr::RefNew { .. }) {
            return false;
        }
        let checked = self.receiver_checked_before(ir, e, moved_ops);
        for child in self.expr_operands(ir, e) {
            if expr_contains_local(ir, child, local) {
                return self.first_evaluated_occurrence(ir, child, local, moved_ops);
            }
            if Some(child) == checked {
                continue;
            }
            if has_effects(self.code, &self.tt, ir, child) || self.reads_address_taken(ir, child) {
                return false;
            }
        }
        false
    }

    /// `_receiver_checked_before`: the receiver of call `expr` if its null
    /// check preceded every opcode in `moved_ops`.
    fn receiver_checked_before(
        &self,
        ir: &Ir,
        e: ExprId,
        moved_ops: &HashSet<u32>,
    ) -> Option<ExprId> {
        if moved_ops.is_empty() {
            return None;
        }
        let Expr::Call {
            kind,
            target,
            args,
            receiver_checked,
            ..
        } = &ir[e]
        else {
            return None;
        };
        let (check, call) = (*receiver_checked)?;
        if !moved_ops.iter().all(|&op| check < op && op < call) {
            return None;
        }
        match kind {
            CallKind::Func => args.first().copied(),
            CallKind::Method | CallKind::Closure => *target,
            _ => None,
        }
    }

    /// `_movable_single_occurrence`.
    fn movable_single_occurrence(
        &self,
        ir: &Ir,
        e: ExprId,
        local: LocalId,
        moved_ops: &HashSet<u32>,
    ) -> bool {
        self.count_expr_occurrences(ir, e, local) == 1
            && self.first_evaluated_occurrence(ir, e, local, moved_ops)
    }

    /// `_null_checked_before`: a `NullCheck` of `reg` precedes every opcode
    /// in `moved_ops`, with straight-line code from the check to the first.
    fn null_checked_before(&self, reg: u32, moved_ops: &HashSet<u32>) -> bool {
        if moved_ops.is_empty() {
            return false;
        }
        let ops = &self.func.ops;
        let Some(&first) = moved_ops.iter().min() else {
            return false;
        };
        if first as usize > ops.len() {
            return false;
        }
        let mut idx = first as usize;
        while idx > 0 {
            idx -= 1;
            let op = &ops[idx];
            if matches!(op, Opcode::NullCheck { reg: r } if r.0 == reg) {
                return true;
            }
            // A jump or its target ends the straight line; a write to the
            // register makes an earlier check apply to another value.
            if matches!(op, Opcode::Label | Opcode::Switch { .. } | Opcode::Trap { .. })
                || op_is_jump(op)
            {
                return false;
            }
            if op_dst_reg(op) == Some(reg) {
                return false;
            }
        }
        false
    }

    /// `_is_throw_capable_read`: a read that may throw must never migrate
    /// into a context that runs on fewer executions than it came from.
    fn is_throw_capable_read(&self, ir: &Ir, e: ExprId) -> bool {
        match &ir[e] {
            Expr::Field { target, .. } => {
                // `Class.field`: a static read off the class global cannot
                // be null or throw.
                !matches!(
                    ir[*target],
                    Expr::Const {
                        value: Const::GlobalObj(_)
                    }
                )
            }
            Expr::ArrayAccess { .. } => true,
            Expr::Cast { expr, .. }
            | Expr::Neg { expr }
            | Expr::Not { expr }
            | Expr::TypeOf { expr, .. }
            | Expr::TypeKind { expr, .. } => self.is_throw_capable_read(ir, *expr),
            Expr::StringConvert { value } => self.is_throw_capable_read(ir, *value),
            _ => false,
        }
    }

    /// `_has_nontrivial_computation`: duplicating `expr` would re-execute
    /// real work rather than just re-reading a field chain.
    fn has_nontrivial_computation(&self, ir: &Ir, e: ExprId) -> bool {
        match &ir[e] {
            Expr::Const { .. } | Expr::Local { .. } => false,
            Expr::Arithmetic { .. } | Expr::Cast { .. } | Expr::Neg { .. } => true,
            Expr::Field { target, .. } => self.has_nontrivial_computation(ir, *target),
            Expr::ArrayAccess { array, index, .. } => {
                // `a[i]` on an Array object is the bounds-checked read:
                // every copy recompiles to its own check and branch.
                let at = expr_type(self.code, &self.tt, ir, *array);
                if ty_is_obj(self.code, at) {
                    return true;
                }
                self.has_nontrivial_computation(ir, *array)
                    || self.has_nontrivial_computation(ir, *index)
            }
            Expr::TypeOf { expr, .. }
            | Expr::TypeKind { expr, .. }
            | Expr::Not { expr } => self.has_nontrivial_computation(ir, *expr),
            _ => true,
        }
    }

    /// `is_safe_to_inline_conservatively`: moving (never duplicating) into
    /// the sole, immediately-following use preserves evaluation count and
    /// order, so read-like expressions fold too.
    fn safe_to_inline_conservatively(&self, ir: &Ir, e: ExprId) -> bool {
        if let Expr::Cast {
            target_ty, expr, ..
        } = &ir[e]
        {
            // A boxing cast (to Dyn or Null) is a pure representation change.
            if ty_is_dyn(self.code, *target_ty) || ty_is_null(self.code, *target_ty) {
                return self.safe_to_inline_conservatively(ir, *expr);
            }
            // A cast of the null literal cannot fail.
            if matches!(ir[*expr], Expr::Const { value: Const::Null }) {
                return true;
            }
        }
        match &ir[e] {
            Expr::Const { .. } | Expr::Local { .. } => true,
            Expr::Cast { .. } if is_pure_numeric_cast_tree(self.code, &self.tt, ir, e) => true,
            // Pure reads: field and array element access; operands must
            // themselves be effect-free.
            Expr::Field { target, .. } => !has_effects(self.code, &self.tt, ir, *target),
            Expr::ArrayAccess { array, index, .. } => {
                !has_effects(self.code, &self.tt, ir, *array)
                    && !has_effects(self.code, &self.tt, ir, *index)
            }
            // Flat arithmetic (both operands leaves) enables compound
            // assignment detection; nested arithmetic is excluded.
            Expr::Arithmetic { left, right, .. } => {
                if has_effects(self.code, &self.tt, ir, e) {
                    return false;
                }
                matches!(ir[*left], Expr::Const { .. } | Expr::Local { .. })
                    && matches!(ir[*right], Expr::Const { .. } | Expr::Local { .. })
            }
            Expr::Neg { expr } | Expr::Not { expr } => {
                self.safe_to_inline_conservatively(ir, *expr)
            }
            Expr::StringConvert { value } => self.safe_to_inline_conservatively(ir, *value),
            _ => false,
        }
    }

    /// `is_safe_to_inline_aggressively`: only expressions with no
    /// observable effects may be duplicated into every use.
    fn safe_to_inline_aggressively(&self, ir: &Ir, e: ExprId) -> bool {
        !has_effects(self.code, &self.tt, ir, e)
    }

    /// `_is_effect_free`: evaluation neither writes memory nor calls out.
    /// May still throw, so it can move across other effect-free code but
    /// never across a call, allocation or store.
    fn is_effect_free(&self, ir: &Ir, e: ExprId) -> bool {
        match &ir[e] {
            Expr::Const { .. } | Expr::Local { .. } => true,
            Expr::Arithmetic { .. }
            | Expr::Bool { .. }
            | Expr::Field { .. }
            | Expr::ArrayAccess { .. }
            | Expr::Cast { .. }
            | Expr::Neg { .. }
            | Expr::Not { .. }
            | Expr::TypeOf { .. }
            | Expr::TypeKind { .. }
            | Expr::Ternary { .. }
            | Expr::NullCoalesce { .. } => self
                .expr_operands(ir, e)
                .iter()
                .all(|&c| self.is_effect_free(ir, c)),
            _ => false,
        }
    }

    /// `_evaluation_steps`: sub-expressions evaluated in order, flagged
    /// `true` when they run only under a condition. `None` for kinds whose
    /// evaluation order is not modelled.
    fn evaluation_steps(&self, ir: &Ir, e: ExprId) -> Option<Vec<(ExprId, bool)>> {
        match &ir[e] {
            Expr::Bool {
                op: BoolOp::And | BoolOp::Or,
                left,
                right,
            } => {
                let (Some(l), Some(r)) = (*left, *right) else {
                    return None;
                };
                Some(vec![(l, false), (r, true)])
            }
            Expr::Ternary {
                cond,
                then_expr,
                else_expr,
                ..
            } => Some(vec![(*cond, false), (*then_expr, true), (*else_expr, true)]),
            Expr::Arithmetic { .. }
            | Expr::Bool { .. }
            | Expr::Field { .. }
            | Expr::ArrayAccess { .. }
            | Expr::Cast { .. }
            | Expr::Neg { .. }
            | Expr::Not { .. }
            | Expr::TypeOf { .. }
            | Expr::TypeKind { .. }
            | Expr::Call { .. } => Some(
                self.expr_operands(ir, e)
                    .into_iter()
                    .map(|c| (c, false))
                    .collect(),
            ),
            _ => None,
        }
    }

    /// `_reaches_unconditionally`: `temp` is evaluated whenever `expr` is,
    /// and everything evaluated before reaching it is effect-free.
    fn reaches_unconditionally(&self, ir: &Ir, e: ExprId, temp: LocalId) -> bool {
        if expr_is_local(ir, e, temp) {
            return true;
        }
        let Some(steps) = self.evaluation_steps(ir, e) else {
            return false;
        };
        for (child, conditional) in steps {
            if expr_contains_local(ir, child, temp) {
                return !conditional && self.reaches_unconditionally(ir, child, temp);
            }
            if !self.is_effect_free(ir, child) {
                return false;
            }
        }
        false
    }

    /// `_is_returned_join`: `t = c ? a : b; return t` keeps its join block.
    fn is_returned_join(&self, ir: &Ir, s: StmtId, temp: LocalId, e: ExprId) -> bool {
        let is_temp_value = match &ir[s] {
            Stmt::Return { value: Some(v) } => expr_is_local(ir, *v, temp),
            _ => false,
        };
        if !is_temp_value {
            return false;
        }
        matches!(ir[e], Expr::Ternary { .. } | Expr::NullCoalesce { .. })
            || matches!(
                ir[e],
                Expr::Bool {
                    op: BoolOp::And | BoolOp::Or,
                    ..
                }
            )
    }

    /// `_pure_move_ok`: an effect-free `expr` can move into the single,
    /// unconditionally evaluated read of `temp` in `stmt`.
    fn pure_move_ok(&self, ir: &Ir, s: StmtId, temp: LocalId, e: ExprId) -> bool {
        if !self.is_effect_free(ir, e) || count_reads_stmt(ir, s, temp, 1) != 1 {
            return false;
        }
        // The temp's declared type keeps narrow numeric kinds from being
        // retyped by literals once inlined.
        let ty = expr_type(self.code, &self.tt, ir, e);
        if NARROW_NUMERIC_KINDS.contains(&ty.0) {
            return false;
        }
        match &ir[s] {
            Stmt::Assign { target, value } => {
                match &ir[*target] {
                    Expr::Local { .. } => {}
                    Expr::Field { target: obj, .. } => {
                        if !self.is_effect_free(ir, *obj)
                            || expr_contains_local(ir, *obj, temp)
                        {
                            return false;
                        }
                    }
                    Expr::ArrayAccess { array, index, .. } => {
                        if !self.is_effect_free(ir, *array)
                            || !self.is_effect_free(ir, *index)
                            || expr_contains_local(ir, *target, temp)
                        {
                            return false;
                        }
                    }
                    _ => return false,
                }
                self.reaches_unconditionally(ir, *value, temp)
            }
            Stmt::Conditional { cond, .. } => self.reaches_unconditionally(ir, *cond, temp),
            Stmt::Switch { value, .. } => self.reaches_unconditionally(ir, *value, temp),
            Stmt::Return { value } => match value {
                Some(v) => self.reaches_unconditionally(ir, *v, temp),
                None => false,
            },
            Stmt::Throw { value } => self.reaches_unconditionally(ir, *value, temp),
            Stmt::Expr { expr } => self.reaches_unconditionally(ir, *expr, temp),
            _ => false,
        }
    }

    /// `_call_move_ok`: `stmt` reads `temp` exactly once from an expression
    /// built only from consts, locals and arithmetic — moving a call into it
    /// preserves evaluation order and count.
    fn call_move_ok(&self, ir: &Ir, s: StmtId, temp: LocalId) -> bool {
        let Stmt::Assign { target, value } = &ir[s] else {
            return false;
        };
        match &ir[*target] {
            // A local destination just has to be independent of the call.
            Expr::Local { local } => {
                if self.is_address_taken(ir, *local) {
                    return false;
                }
            }
            Expr::Field { target: obj, .. } => {
                if !self.destination_ok(ir, *obj, temp) {
                    return false;
                }
            }
            Expr::ArrayAccess { array, index, .. } => {
                if !self.destination_ok(ir, *array, temp)
                    || !self.destination_ok(ir, *index, temp)
                {
                    return false;
                }
            }
            _ => return false,
        }
        let mut count = 0u32;
        self.call_move_walk(ir, *value, temp, &mut count) && count == 1
    }

    /// `destination_ok` inside `_call_move_ok`.
    fn destination_ok(&self, ir: &Ir, e: ExprId, temp: LocalId) -> bool {
        match &ir[e] {
            Expr::Const { .. } => true,
            Expr::Local { local } => {
                !local_eq(ir, *local, temp) && !self.is_address_taken(ir, *local)
            }
            _ => false,
        }
    }

    fn call_move_walk(&self, ir: &Ir, e: ExprId, temp: LocalId, count: &mut u32) -> bool {
        if expr_is_local(ir, e, temp) {
            *count += 1;
            return true;
        }
        match &ir[e] {
            Expr::Const { .. } => true,
            Expr::Local { local } => !self.is_address_taken(ir, *local),
            Expr::Arithmetic { left, right, .. } => {
                !has_effects(self.code, &self.tt, ir, e)
                    && self.call_move_walk(ir, *left, temp, count)
                    && self.call_move_walk(ir, *right, temp, count)
            }
            Expr::NativeArrayNew { size, .. } => self.call_move_walk(ir, *size, temp, count),
            _ => false,
        }
    }

    /// `_movable_into_array_index`: `arr[temp] = v` with `arr` a local —
    /// a store evaluates and null-checks its array, then the index, then
    /// the value.
    fn movable_into_array_index(
        &self,
        ir: &Ir,
        s: StmtId,
        temp: LocalId,
        moved_ops: &HashSet<u32>,
    ) -> bool {
        let Stmt::Assign { target, value } = &ir[s] else {
            return false;
        };
        let Expr::ArrayAccess { array, index, .. } = &ir[*target] else {
            return false;
        };
        let Expr::Local { local: arr } = &ir[*array] else {
            return false;
        };
        if local_eq(ir, *arr, temp)
            || self.is_address_taken(ir, *arr)
            || self.count_expr_occurrences(ir, *value, temp) != 0
            || expr_contains_local(ir, *array, temp)
            || !self.movable_single_occurrence(ir, *index, temp, moved_ops)
        {
            return false;
        }
        self.null_checked_before(ir[*arr].reg, moved_ops)
    }

    /// `_movable_into_trace`: `trace(msg, extras...)` evaluates its
    /// arguments left to right after `haxe.Log.trace` was null-checked.
    fn movable_into_trace(
        &self,
        ir: &Ir,
        s: StmtId,
        temp: LocalId,
        moved_ops: &HashSet<u32>,
    ) -> bool {
        let Stmt::Trace {
            msg, extra_args, ..
        } = &ir[s]
        else {
            return false;
        };
        // crashlink reads the closure register off `stmt.src_op_idxs`
        // (the `CallClosure` ops the trace came from). The Rust IR keeps a
        // single provenance op per statement; use it when it is a
        // `CallClosure`, else scan backwards for the nearest one.
        let Some(closure) = self.trace_closure_reg(ir, s) else {
            return false;
        };
        if !self.null_checked_before(closure, moved_ops) {
            return false;
        }
        let mut args: Vec<ExprId> = Vec::with_capacity(1 + extra_args.len());
        args.push(*msg);
        args.extend_from_slice(extra_args);
        let total: u32 = args
            .iter()
            .map(|&a| self.count_expr_occurrences(ir, a, temp))
            .sum();
        if total != 1 {
            return false;
        }
        for &arg in &args {
            if expr_contains_local(ir, arg, temp) {
                return self.first_evaluated_occurrence(ir, arg, temp, moved_ops);
            }
            if has_effects(self.code, &self.tt, ir, arg) || self.reads_address_taken(ir, arg) {
                return false;
            }
        }
        true
    }

    /// The `fun` register of the `CallClosure` op behind a `Trace`
    /// statement (crashlink scans `stmt.src_op_idxs` for `CallClosure`).
    fn trace_closure_reg(&self, ir: &Ir, s: StmtId) -> Option<u32> {
        let ops = &self.func.ops;
        let check = |idx: usize| -> Option<u32> {
            match ops.get(idx) {
                Some(Opcode::CallClosure { fun, .. }) => Some(fun.0),
                _ => None,
            }
        };
        let op = ir.stmt_src_op(s)? as usize;
        if let Some(r) = check(op) {
            return Some(r);
        }
        let mut idx = op;
        loop {
            if let Some(r) = check(idx) {
                return Some(r);
            }
            if idx == 0 {
                return None;
            }
            idx -= 1;
        }
    }

    /// `_movable_read_position_ok`: broader sibling of `_call_move_ok` for
    /// read positions it doesn't cover.
    fn movable_read_position_ok(
        &self,
        ir: &Ir,
        s: StmtId,
        temp: LocalId,
        moved_ops: &HashSet<u32>,
    ) -> bool {
        match &ir[s] {
            Stmt::Assign { target, value } => {
                if let Expr::Field { target: obj, .. } = &ir[*target] {
                    // `temp.a.b = v`: a store evaluates its object before
                    // its value.
                    if !expr_contains_local(ir, *value, temp)
                        && self.movable_single_occurrence(ir, *obj, temp, moved_ops)
                    {
                        return true;
                    }
                    // `o.f = g(temp)`: an object held in a local or
                    // constant is fixed whatever the value's evaluation does.
                    let obj_ok = match &ir[*obj] {
                        Expr::Const { .. } => true,
                        Expr::Local { local } => {
                            !local_eq(ir, *local, temp) && !self.is_address_taken(ir, *local)
                        }
                        _ => false,
                    };
                    if !obj_ok {
                        return false;
                    }
                    return self.movable_single_occurrence(ir, *value, temp, moved_ops);
                }
                if matches!(ir[*target], Expr::ArrayAccess { .. }) {
                    return self.movable_into_array_index(ir, s, temp, moved_ops);
                }
                match &ir[*target] {
                    Expr::Local { local } => {
                        if local_eq(ir, *local, temp) {
                            return false;
                        }
                    }
                    _ => return false,
                }
                self.movable_single_occurrence(ir, *value, temp, moved_ops)
            }
            Stmt::Conditional { cond, .. } | Stmt::While { cond, .. } => {
                self.movable_single_occurrence(ir, *cond, temp, moved_ops)
            }
            Stmt::Switch { value, .. } => {
                self.movable_single_occurrence(ir, *value, temp, moved_ops)
            }
            Stmt::Return { value } => match value {
                Some(v) => self.movable_single_occurrence(ir, *v, temp, moved_ops),
                None => false,
            },
            Stmt::Throw { value } => {
                self.movable_single_occurrence(ir, *value, temp, moved_ops)
            }
            Stmt::Trace { .. } => self.movable_into_trace(ir, s, temp, moved_ops),
            Stmt::Expr { expr } => self.movable_single_occurrence(ir, *expr, temp, moved_ops),
            _ => false,
        }
    }

    /// `_reads_in_body`: whether a control-flow `stmt` reads `local` inside
    /// a branch, case or loop body rather than in the subject it evaluates
    /// up front.
    fn reads_in_body(&self, ir: &Ir, s: StmtId, local: LocalId) -> bool {
        if !self.use_is_speculative(ir, s) {
            return false;
        }
        let mut subjects: Vec<ExprId> = Vec::new();
        match &ir[s] {
            Stmt::Conditional { cond, .. } | Stmt::While { cond, .. } => subjects.push(*cond),
            Stmt::Switch { value, .. } => subjects.push(*value),
            Stmt::ForEach { array, .. } => subjects.push(*array),
            Stmt::IntRange { start, end, .. } => {
                subjects.push(*start);
                subjects.push(*end);
            }
            _ => {}
        }
        let in_subjects: u32 = subjects
            .iter()
            .map(|&e| count_reads_expr(ir, e, local))
            .sum();
        count_reads_stmt(ir, s, local, 0) > in_subjects
    }

    // -- census --------------------------------------------------------------

    /// `_read_census`: lazily build the whole-function read census.
    fn ensure_census(&mut self, ir: &Ir) {
        if self.census.is_none() {
            let mut census = ReadCensus::default();
            Self::census_statement(ir, ir.root, 1, CensusPart::All, &mut census);
            self.census = Some(census);
        }
    }

    /// `_census_expr`: add (or with a negative `step`, take away) the reads
    /// in `e`. Counts every occurrence, shared nodes included — matching
    /// crashlink's operand walk which has no visited set.
    fn census_expr(&self, ir: &Ir, e: ExprId, census: &mut ReadCensus, step: i64) {
        if let Expr::Local { local } = ir[e] {
            census.add(ir, local, step);
            return;
        }
        for c in self.expr_operands(ir, e) {
            self.census_expr(ir, c, census, step);
        }
    }

    /// `_census_statement`.
    fn census_statement(
        ir: &Ir,
        root: StmtId,
        step: i64,
        parts: CensusPart,
        census: &mut ReadCensus,
    ) {
        // (stmt, is_root); blocks are expanded once each.
        let mut seen = Visited::default();
        let mut pending: Vec<(StmtId, bool)> = vec![(root, true)];
        while let Some((stmt, is_root)) = pending.pop() {
            if matches!(ir[stmt], Stmt::Block(_)) {
                if !seen.insert(stmt.0 as usize) {
                    continue;
                }
                if let Stmt::Block(list) = &ir[stmt] {
                    for &child in list.iter().rev() {
                        pending.push((child, false));
                    }
                }
                continue;
            }
            if !is_root || parts != CensusPart::Nested {
                Self::census_own(ir, stmt, census, step);
            }
            if !is_root || parts != CensusPart::Direct {
                for child in ir.child_stmts(stmt) {
                    if matches!(ir[child], Stmt::Block(_)) {
                        pending.push((child, false));
                    }
                }
            }
        }
    }

    /// `_census_own`: the reads in `stmt`'s own expressions, not in the
    /// blocks under it.
    fn census_own(ir: &Ir, s: StmtId, census: &mut ReadCensus, step: i64) {
        match &ir[s] {
            Stmt::Assign { target, value } => {
                // A plain local target is the write; anything else reads.
                if !matches!(ir[*target], Expr::Local { .. }) {
                    let mut stack = vec![*target];
                    while let Some(e) = stack.pop() {
                        if let Expr::Local { local } = ir[e] {
                            census.add(ir, local, step);
                            continue;
                        }
                        let mut i = 0;
                        while let Some(c) = expr_child(&ir[e], i) {
                            stack.push(c);
                            i += 1;
                        }
                    }
                }
                let mut stack = vec![*value];
                while let Some(e) = stack.pop() {
                    if let Expr::Local { local } = ir[e] {
                        census.add(ir, local, step);
                        continue;
                    }
                    let mut i = 0;
                    while let Some(c) = expr_child(&ir[e], i) {
                        stack.push(c);
                        i += 1;
                    }
                }
            }
            _ => {
                // Every other statement: all direct expression operands
                // (conditions, values, call args, ...).
                let mut i = 0;
                while let Some(e) = stmt_expr(&ir[s], i) {
                    let mut stack = vec![e];
                    while let Some(x) = stack.pop() {
                        if let Expr::Local { local } = ir[x] {
                            census.add(ir, local, step);
                            continue;
                        }
                        let mut j = 0;
                        while let Some(c) = expr_child(&ir[x], j) {
                            stack.push(c);
                            j += 1;
                        }
                    }
                    i += 1;
                }
            }
        }
    }

    /// `_census_moved`: `replaced` reads of `temp` became copies of
    /// `replacement`.
    fn census_moved(&mut self, ir: &Ir, temp: LocalId, replacement: ExprId, replaced: u32) {
        if self.census.is_none() {
            return;
        }
        if replaced < 1 {
            self.census = None;
            return;
        }
        // Count the replacement's operand locals first (needs &self for
        // expr_operands), then apply to the census.
        let mut operand_counts: HashMap<(Box<str>, usize), i64> = HashMap::new();
        {
            let mut stack = vec![replacement];
            while let Some(e) = stack.pop() {
                if let Expr::Local { local } = ir[e] {
                    *operand_counts
                        .entry(ReadCensus::key(ir, local))
                        .or_insert(0) += 1;
                    continue;
                }
                for c in self.expr_operands(ir, e) {
                    stack.push(c);
                }
            }
        }
        let census = self.census.as_mut().unwrap();
        census.add(ir, temp, -(replaced as i64));
        for (key, count) in operand_counts {
            // `count * replaced` reads of each local under this key. Apply
            // once per member local the key covers: the key IS (name, ty),
            // so find a representative local id for `add` — `add` only uses
            // the key, so any local with that key works; keep a map.
            // Simpler: store counts keyed already; apply directly.
            *census.counts.entry(key).or_insert(0) += count * replaced as i64;
        }
    }

    /// `_census_forwarded`: a `temp = expr` definition moved into the one
    /// statement that read `temp`; the slot's change is what
    /// [`Self::census_resume`] accounts for.
    fn census_forwarded(&mut self, ir: &Ir, statements: &[StmtId], i: usize, new_statements: &[StmtId]) {
        if self.census.is_none() {
            return;
        }
        let moved = statements[i];
        let (temp, moved_expr) = match &ir[moved] {
            Stmt::Assign { target, value } => match as_local(ir, *target) {
                Some(t) => (t, *value),
                None => {
                    self.census = None;
                    return;
                }
            },
            _ => {
                self.census = None;
                return;
            }
        };
        // Take the census out so `self.expr_operands` can run while it is
        // mutated; it goes back before returning.
        let mut census = self.census.take().unwrap();
        census.add(ir, temp, -1);
        Self::census_leaves_slot(ir, statements, i, &mut census);
        // `moved.expr` turns up in the use: count its reads.
        let mut stack = vec![moved_expr];
        while let Some(e) = stack.pop() {
            if let Expr::Local { local } = ir[e] {
                census.add(ir, local, 1);
                continue;
            }
            for c in self.expr_operands(ir, e) {
                stack.push(c);
            }
        }
        if let Some(&last) = new_statements.last() {
            Self::census_statement(ir, last, 1, CensusPart::Direct, &mut census);
        }
        self.census = Some(census);
    }

    /// `_census_resume`: the statement emitted before the dropped one takes
    /// its slot.
    fn census_resume(
        &mut self,
        ir: &Ir,
        statements: &mut Vec<StmtId>,
        new_statements: &mut Vec<StmtId>,
        i: usize,
    ) -> usize {
        if self.census.is_some() {
            if let Some(&last) = new_statements.last() {
                let mut census = self.census.take().unwrap();
                Self::census_leaves_slot(ir, statements, i, &mut census);
                Self::census_statement(ir, last, 1, CensusPart::Direct, &mut census);
                self.census = Some(census);
            }
        }
        self.resume_after_drop(statements, new_statements, i)
    }

    /// `_census_leaves_slot`: `statements[i]` is about to be replaced. A
    /// statement that also stands in another slot shares its blocks with
    /// that one, and only loses its own expressions.
    fn census_leaves_slot(
        ir: &Ir,
        statements: &[StmtId],
        i: usize,
        census: &mut ReadCensus,
    ) {
        let gone = statements[i];
        let elsewhere = statements.iter().enumerate().any(|(k, &o)| k != i && o == gone);
        let parts = if elsewhere {
            CensusPart::Direct
        } else {
            CensusPart::All
        };
        Self::census_statement(ir, gone, -1, parts, census);
    }

    /// `_census_rebuilt`: a block's statement list was replaced by the one
    /// built from it.
    fn census_rebuilt(&mut self, ir: &Ir, old: &[StmtId], new: &[StmtId]) {
        let Some(census) = self.census.as_mut() else {
            return;
        };
        let mut before: HashMap<StmtId, u32> = HashMap::new();
        let mut after: HashMap<StmtId, u32> = HashMap::new();
        for &s in old {
            *before.entry(s).or_insert(0) += 1;
        }
        for &s in new {
            *after.entry(s).or_insert(0) += 1;
        }
        let mut keys: HashSet<StmtId> = before.keys().copied().collect();
        keys.extend(after.keys().copied());
        for key in keys {
            let was = before.get(&key).copied().unwrap_or(0);
            let now = after.get(&key).copied().unwrap_or(0);
            if was == now {
                continue;
            }
            // Each standing counts its own expressions; the blocks under
            // it, once.
            let delta = now as i64 - was as i64;
            Self::census_statement(ir, key, delta, CensusPart::Direct, census);
            if (was > 0) != (now > 0) {
                Self::census_statement(
                    ir,
                    key,
                    if now > 0 { 1 } else { -1 },
                    CensusPart::Nested,
                    census,
                );
            }
        }
    }

    /// `_read_only_in`: every read of `local`'s storage in the whole
    /// function is inside `stmt`, so nothing after it reads the value.
    fn read_only_in(&mut self, ir: &mut Ir, s: StmtId, local: LocalId) -> bool {
        self.ensure_census(ir);
        let total = self.census.as_ref().unwrap().get(ir, local);
        if total == 0 || count_reads_stmt(ir, s, local, total) != total {
            return false;
        }
        // Any other local sharing the name or the register that is still
        // read counts as a read of the same storage (crashlink's
        // `by_name`/`by_reg` union).
        let name = ir[local].name.clone();
        for i in 0..ir.locals.len() {
            let other = LocalId(i as u32);
            if other == local {
                continue;
            }
            if !(ir[other].name == name || same_register(ir, other, local)) {
                continue;
            }
            if self.census.as_ref().unwrap().get(ir, other) > 0 {
                return false;
            }
        }
        true
    }

    /// `_read_only_by`: `stmt` is a plain statement holding every read of
    /// `local` in the whole function.
    fn read_only_by(&mut self, ir: &mut Ir, s: StmtId, local: LocalId) -> bool {
        if matches!(
            ir[s],
            Stmt::Conditional { .. }
                | Stmt::TryCatch { .. }
                | Stmt::Switch { .. }
                | Stmt::PrimitiveLoop { .. }
                | Stmt::While { .. }
                | Stmt::ForEach { .. }
                | Stmt::IntRange { .. }
        ) {
            return false;
        }
        if self.use_is_speculative(ir, s) {
            return false;
        }
        self.ensure_census(ir);
        let total = self.census.as_ref().unwrap().get(ir, local);
        total == count_reads_stmt(ir, s, local, 0)
    }

    /// `_resume_after_drop`: `statements[i]` was folded into
    /// `statements[i + 1]`, which is examined next; the statement emitted
    /// before it is examined again first.
    fn resume_after_drop(
        &self,
        statements: &mut Vec<StmtId>,
        new_statements: &mut Vec<StmtId>,
        i: usize,
    ) -> usize {
        if let Some(last) = new_statements.pop() {
            statements[i] = last;
            i
        } else {
            i + 1
        }
    }

    /// `_is_pure_copy_kill`: `stmt` is a bare `temp = temp`.
    fn is_pure_copy_kill(&self, ir: &Ir, s: StmtId, temp: LocalId) -> bool {
        let Stmt::Assign { target, value } = &ir[s] else {
            return false;
        };
        let target_is = match &ir[*target] {
            Expr::Local { local } => local_eq(ir, *local, temp) || same_register(ir, *local, temp),
            _ => false,
        };
        let value_is = match &ir[*value] {
            Expr::Local { local } => local_eq(ir, *local, temp) || same_register(ir, *local, temp),
            _ => false,
        };
        target_is && value_is
    }

    /// `_collect_free_locals`: names of all locals read within `expr`,
    /// including the `field:`/`reg:` keys `_stmt_reassigns_any` matches.
    fn collect_free_locals(&self, ir: &Ir, e: ExprId) -> HashSet<String> {
        let mut names = HashSet::new();
        let mut stack = vec![e];
        while let Some(x) = stack.pop() {
            match &ir[x] {
                Expr::Local { local } => {
                    names.insert(ir[*local].name.to_string());
                    names.insert(format!("reg:{}", ir[*local].reg));
                }
                Expr::Field { target, name, .. } => {
                    names.insert(format!("field:{name}"));
                    stack.push(*target);
                }
                _ => {
                    for c in self.expr_operands(ir, x) {
                        stack.push(c);
                    }
                }
            }
        }
        names
    }

    /// `_provably_loop_fresh`: dropping `temp`'s definition is safe even
    /// though `block` is (or is nested in) a loop body.
    fn provably_loop_fresh(
        &mut self,
        ir: &mut Ir,
        block: StmtId,
        def_index: usize,
        temp: LocalId,
        continuation: &Continuation,
    ) -> bool {
        let statements = ir.block(block).to_vec();
        let lifetime = Lifetime::new(ir);
        if def_index + 2 == statements.len() {
            if statements[..def_index]
                .iter()
                .any(|&s| lifetime.reads_stmt(s, temp, None))
            {
                return false;
            }
            // `block` need not be the loop body itself: what follows the
            // conditional may still read the temp.
            let mut segs = vec![(block, def_index + 2)];
            segs.extend_from_slice(&continuation.segments);
            let cont = Continuation { segments: segs };
            return lifetime.dead_in_continuation(&cont, temp);
        }
        let define = statements[def_index];
        let Stmt::Assign { value: def_expr, .. } = ir[define] else {
            return false;
        };
        // A copy of another local is left alone.
        if as_local(ir, def_expr).is_some() {
            return false;
        }
        // A value computed from a local this block also writes is a
        // snapshot; a block that updates a counter keeps the strict rule.
        let read_names = self.collect_free_locals(ir, def_expr);
        let counts = statements.iter().any(|&s| {
            if let Stmt::Assign { target, value } = &ir[s] {
                if let (Expr::Local { local: t }, Expr::Arithmetic { left, right, .. }) =
                    (&ir[*target], &ir[*value])
                {
                    return expr_is_local(ir, *left, *t)
                        && matches!(ir[*right], Expr::Const { .. });
                }
            }
            false
        });
        for (position, &stmt) in statements.iter().enumerate() {
            if let Stmt::Assign { target, .. } = &ir[stmt] {
                if let Expr::Local { local: t } = &ir[*target] {
                    if read_names.contains(&*ir[*t].name) && (position > def_index || counts) {
                        return false;
                    }
                }
            }
        }
        // Python `statements[def_index + 2:]` clamps past the end; `.get`
        // yields an empty slice for the same semantics.
        if !lifetime.dead_in_list(statements.get(def_index + 2..).unwrap_or(&[]), temp) {
            return false;
        }
        if self.function_size(ir) > WHOLE_FUNCTION_SCAN_LIMIT {
            return false;
        }
        !lifetime.reads_stmt(ir.root, temp, None)
    }

    fn function_size(&mut self, ir: &Ir) -> usize {
        if let Some(n) = self.function_size {
            return n;
        }
        let mut size = 0usize;
        let mut stack = vec![ir.root];
        let mut seen = Visited::default();
        while let Some(id) = stack.pop() {
            if !seen.insert(id.0 as usize) {
                continue;
            }
            size += 1;
            if size > WHOLE_FUNCTION_SCAN_LIMIT {
                break;
            }
            stack.extend(ir.child_stmts(id));
        }
        self.function_size = Some(size);
        size
    }

    /// `_widened_dyn_read`: a cast out of a Dynamic temp that was filled
    /// from a statically typed value — substituting the value would leave
    /// a cast of a value that already has the type.
    fn widened_dyn_read(&self, ir: &Ir, cast: ExprId, target: LocalId, replacement: ExprId) -> bool {
        let Expr::Cast { expr, target_ty, .. } = &ir[cast] else {
            return false;
        };
        if !expr_is_local(ir, *expr, target) || !ty_is_dyn(self.code, ir[target].ty) {
            return false;
        }
        let value_ty = expr_type(self.code, &self.tt, ir, replacement);
        !ty_is_dyn(self.code, value_ty) && *target_ty == value_ty
    }

    // -- substitution ---------------------------------------------------------

    /// `_substitute_in_expr`: recursively substitute `target` with
    /// `replacement` inside an expression. Only the node kinds crashlink
    /// handles are descended into (Store/PostIncrement/PosInfos/
    /// ObjectLiteral/ClassCast/Downcast/InlineCall children are not covered
    /// here; they are only reached via statement-level `get_children`).
    fn substitute_in_expr(
        &mut self,
        ir: &mut Ir,
        e: ExprId,
        target: LocalId,
        replacement: ExprId,
    ) -> (ExprId, bool) {
        if expr_is_local(ir, e, target) {
            return (replacement, true);
        }
        // Ref/RefNew denote storage: even another equal-valued local would
        // point at a different cell.
        if matches!(ir[e], Expr::Ref { .. } | Expr::RefNew { .. }) {
            return (e, false);
        }
        if matches!(ir[e], Expr::Cast { .. })
            && self.widened_dyn_read(ir, e, target, replacement)
        {
            return (e, false);
        }
        let descend = matches!(
            ir[e],
            Expr::Arithmetic { .. }
                | Expr::Bool { .. }
                | Expr::Call { .. }
                | Expr::Field { .. }
                | Expr::Cast { .. }
                | Expr::ArrayAccess { .. }
                | Expr::New { .. }
                | Expr::RefGet { .. }
                | Expr::BoundClosure { .. }
                | Expr::EnumConstruct { .. }
                | Expr::EnumIndex { .. }
                | Expr::EnumField { .. }
                | Expr::StringConvert { .. }
                | Expr::Neg { .. }
                | Expr::Not { .. }
                | Expr::TypeOf { .. }
                | Expr::TypeKind { .. }
                | Expr::ArrayLiteral { .. }
                | Expr::NativeArrayNew { .. }
                | Expr::BytesNew { .. }
        );
        if !descend {
            return (e, false);
        }
        let mut changed = false;
        let mut i = 0;
        while let Some(c) = expr_child(&ir[e], i) {
            let (n, ch) = self.substitute_in_expr(ir, c, target, replacement);
            if ch {
                if let Some(slot) = expr_child_mut(&mut ir.exprs[e.0 as usize], i) {
                    *slot = n;
                }
                changed = true;
            }
            i += 1;
        }
        (e, changed)
    }

    /// Statement-level expression substitution covering every expression
    /// kind `get_children` exposes. Used only for `Stmt::Expr` roots,
    /// matching crashlink's `_substitute_in_statement` `IRExpression`
    /// branch which walks `get_children` (including Store/PostIncrement/
    /// PosInfos/ObjectLiteral children the expr-level walk skips).
    fn substitute_stmt_expr(
        &mut self,
        ir: &mut Ir,
        e: ExprId,
        target: LocalId,
        replacement: ExprId,
    ) -> (ExprId, bool) {
        if expr_is_local(ir, e, target) {
            return (replacement, true);
        }
        if matches!(ir[e], Expr::Ref { .. } | Expr::RefNew { .. }) {
            return (e, false);
        }
        if matches!(ir[e], Expr::Cast { .. })
            && self.widened_dyn_read(ir, e, target, replacement)
        {
            return (e, false);
        }
        let mut changed = false;
        let mut i = 0;
        while let Some(c) = expr_child(&ir[e], i) {
            let (n, ch) = self.substitute_stmt_expr(ir, c, target, replacement);
            if ch {
                if let Some(slot) = expr_child_mut(&mut ir.exprs[e.0 as usize], i) {
                    *slot = n;
                }
                changed = true;
            }
            i += 1;
        }
        (e, changed)
    }

    /// `_substitute_in_statement`: recursively substitute inside a
    /// statement. `in_block` enables the "stop after a direct reassignment
    /// of `target`" rule inside block statement lists.
    fn substitute_in_stmt(
        &mut self,
        ir: &mut Ir,
        s: StmtId,
        target: LocalId,
        replacement: ExprId,
        in_block: bool,
        seen: &mut Visited,
    ) -> bool {
        if !seen.insert(s.0 as usize) {
            return false;
        }
        let mut made_change = false;
        // `Stmt::Expr` roots use the wide walk (crashlink's IRExpression
        // branch iterates get_children, covering every expression kind).
        if let Stmt::Expr { expr } = ir[s] {
            let (n, ch) = self.substitute_stmt_expr(ir, expr, target, replacement);
            if ch {
                if let Stmt::Expr { expr: es } = &mut ir.stmts[s.0 as usize] {
                    *es = n;
                }
                made_change = true;
            }
        } else {
            let mut i = 0;
            while let Some(e) = stmt_expr(&ir[s], i) {
                // `Assign` target equal to `target` is the write, not a read.
                let skip = i == 0
                    && matches!(ir[s], Stmt::Assign { target: t, .. }
                        if matches!(&ir[t], Expr::Local { local: tl }
                            if local_eq(ir, *tl, target)));
                if !skip {
                    let (n, ch) = self.substitute_in_expr(ir, e, target, replacement);
                    if ch {
                        if let Some(slot) = stmt_expr_mut(&mut ir.stmts[s.0 as usize], i) {
                            *slot = n;
                        }
                        made_change = true;
                    }
                }
                i += 1;
            }
        }
        // Recurse into child blocks; a direct reassignment of `target`
        // inside a sub-block ends the substitution for the rest of that
        // block's statement list.
        for child in ir.child_stmts(s) {
            if !matches!(ir[child], Stmt::Block(_)) || !seen.insert(child.0 as usize) {
                continue;
            }
            let list = ir.block(child).to_vec();
            for sub in list {
                if !seen.insert(sub.0 as usize) {
                    continue;
                }
                if self.substitute_in_stmt(ir, sub, target, replacement, in_block, seen) {
                    made_change = true;
                }
                if in_block {
                    if let Stmt::Assign { target: t, .. } = &ir[sub] {
                        if let Expr::Local { local: tl } = &ir[*t] {
                            if local_eq(ir, *tl, target) || same_register(ir, *tl, target) {
                                break;
                            }
                        }
                    }
                }
            }
        }
        made_change
    }

    /// `_substitute_in_statement` entry point (fresh visited set).
    fn substitute_in_statement(
        &mut self,
        ir: &mut Ir,
        s: StmtId,
        target: LocalId,
        replacement: ExprId,
    ) -> bool {
        let mut seen = Visited::default();
        self.substitute_in_stmt(ir, s, target, replacement, false, &mut seen)
    }

    // -- the two block visitors ----------------------------------------------

    /// `_visit_block_conservative` / `_visit_block_aggressive` dispatch.
    fn visit_block(
        &mut self,
        ir: &mut Ir,
        block: StmtId,
        inside_loop_body: bool,
        continuation: Continuation,
        hazardous: bool,
    ) -> bool {
        if self.mode.aggressive() {
            self.visit_block_aggressive(ir, block, inside_loop_body, continuation, hazardous)
        } else {
            self.visit_block_conservative(ir, block, inside_loop_body, continuation, hazardous)
        }
    }

    /// `_visit_block_conservative` (also used by the `move_into_reads` and
    /// `final` instances — they differ only in flags).
    fn visit_block_conservative(
        &mut self,
        ir: &mut Ir,
        block: StmtId,
        inside_loop_body: bool,
        continuation: Continuation,
        hazardous: bool,
    ) -> bool {
        let mut changed = false;
        if ir.block(block).is_empty() {
            return false;
        }
        let mut new_statements: Vec<StmtId> = Vec::new();
        let mut i = 0usize;
        let mut statements = ir.block(block).to_vec();
        while i < statements.len() {
            let current_stmt = statements[i];
            let mut inlined = false;

            let assign = match &ir[current_stmt] {
                Stmt::Assign { target, value } => as_local(ir, *target).map(|t| (t, *value)),
                _ => None,
            };
            if let Some((temp_local, expr_to_inline)) = assign {
                if self.is_address_taken(ir, temp_local)
                    || self.reads_address_taken(ir, expr_to_inline)
                {
                    new_statements.push(current_stmt);
                    i += 1;
                    continue;
                }

                // `user_local_reuse`: a debug-named register reused by the
                // compiler for an unrelated, short-lived value.
                let mut reuse_expr = expr_to_inline;
                while let Expr::Cast { expr, .. } = ir[reuse_expr] {
                    reuse_expr = expr;
                }
                let user_local_reuse = self.is_user_local(ir, temp_local)
                    && !matches!(ir[reuse_expr], Expr::Local { .. })
                    && !self.has_nontrivial_computation(ir, reuse_expr)
                    && !inside_loop_body
                    && i + 2 == statements.len();

                let allow = !self.is_user_local(ir, temp_local)
                    || (user_local_reuse
                        && i + 1 < statements.len()
                        && !self.no_user_inline.contains(&statements[i + 1]));

                if allow {
                    let pure_move = self.mode.final_()
                        && self.has_debug_assigns
                        && i + 1 < statements.len()
                        && self.pure_move_ok(ir, statements[i + 1], temp_local, expr_to_inline);

                    // `skip` mirrors the Python's `continue` paths that keep
                    // the assignment and move to the next statement.
                    let mut skip = false;
                    if !pure_move && !self.safe_to_inline_conservatively(ir, expr_to_inline) {
                        // Anything not cleared above (a call/allocation, or
                        // a read `_has_observable_effects` flags
                        // defensively) can still be *moved* — not
                        // duplicated — into an adjacent single use.
                        let moved_ops: HashSet<u32> =
                            ir.stmt_src_op(current_stmt).into_iter().collect();
                        let provably_fresh = inside_loop_body
                            && self.provably_loop_fresh(
                                ir,
                                block,
                                i,
                                temp_local,
                                &continuation,
                            );
                        let can_move = (!inside_loop_body || provably_fresh)
                            && i + 1 < statements.len()
                            && (self.call_move_ok(ir, statements[i + 1], temp_local)
                                || (self.mode.move_into_reads()
                                    && self.movable_read_position_ok(
                                        ir,
                                        statements[i + 1],
                                        temp_local,
                                        &moved_ops,
                                    )));
                        if !can_move {
                            skip = true;
                        }
                    }
                    if !skip
                        && (is_preheader_copy_ops(self.func, ir, current_stmt)
                            || (i + 1 < statements.len()
                                && self.is_returned_join(
                                    ir,
                                    statements[i + 1],
                                    temp_local,
                                    expr_to_inline,
                                )))
                    {
                        skip = true;
                    }
                    if !skip && Lifetime::new(ir).reads_expr(expr_to_inline, temp_local) {
                        skip = true;
                    }
                    if !skip && i + 1 < statements.len() {
                        let next_stmt = statements[i + 1];
                        // A read that can throw must not migrate into a
                        // context that executes on fewer paths.
                        if !pure_move
                            && self.is_throw_capable_read(ir, expr_to_inline)
                            && self.use_is_speculative(ir, next_stmt)
                        {
                            // Keep the assignment: the read may throw and
                            // the use runs on fewer paths.
                        } else {
                            match self.try_adjacent_inline(
                                ir,
                                block,
                                i,
                                current_stmt,
                                temp_local,
                                expr_to_inline,
                                inside_loop_body,
                                hazardous,
                                &continuation,
                                &mut statements,
                            ) {
                                AdjOutcome::Keep => {}
                                AdjOutcome::Resume => {
                                    i = self.census_resume(
                                        ir,
                                        &mut statements,
                                        &mut new_statements,
                                        i,
                                    );
                                    inlined = true;
                                    changed = true;
                                }
                                AdjOutcome::Skip2 => {
                                    let n = statements[i + 1];
                                    new_statements.push(current_stmt);
                                    new_statements.push(n);
                                    i += 2;
                                    inlined = true;
                                    changed = true;
                                }
                            }
                        }
                    }
                }
            }

            // Forward-inline a single-use, pure temp to its sole later use.
            if !inlined {
                let eligible = (!inside_loop_body
                    || (self.mode.final_() && self.has_debug_assigns))
                    && match &ir[current_stmt] {
                        Stmt::Assign { target, .. } => as_local(ir, *target)
                            .is_some_and(|t| !self.is_user_local(ir, t)),
                        _ => false,
                    };
                if eligible {
                    inlined = self.forward_inline_single_use(
                        ir,
                        block,
                        i,
                        &mut new_statements,
                        &continuation,
                        hazardous,
                    );
                    if inlined {
                        changed = true;
                        self.census_forwarded(ir, &statements, i, &new_statements);
                        if let Some(last) = new_statements.pop() {
                            statements[i] = last;
                        } else {
                            statements.remove(i);
                        }
                    }
                }
            }

            if !inlined {
                new_statements.push(current_stmt);
                i += 1;
            }
        }

        // Rebuild the block's statement list, then fix the census.
        let old = std::mem::replace(ir.block_mut(block), new_statements.clone());
        self.census_rebuilt(ir, &old, &new_statements);

        // Recurse into child blocks with continuations.
        let final_list = ir.block(block).to_vec();
        for (idx, &stmt) in final_list.iter().enumerate() {
            let child_continuation = Continuation::after(block, idx + 1, &continuation);
            for child in ir.child_stmts(stmt) {
                if matches!(ir[child], Stmt::Block(_)) {
                    changed |= self.visit_block(
                        ir,
                        child,
                        inside_loop_body || self.is_loop_body_block(ir, stmt, child),
                        child_continuation.clone(),
                        hazardous || self.is_hazard_block(ir, stmt, child),
                    );
                }
            }
        }
        changed
    }

    /// The adjacent-statement inline attempt inside
    /// [`Self::visit_block_conservative`]. Tells the caller how to advance:
    /// `Keep` leaves the assignment in place; `Resume` folded
    /// `statements[i + 1]` into `statements[i]`'s slot (the caller runs
    /// `_census_resume`); `Skip2` kept the definition and consumed both
    /// statements.
    #[allow(clippy::too_many_arguments)]
    fn try_adjacent_inline(
        &mut self,
        ir: &mut Ir,
        block: StmtId,
        i: usize,
        current_stmt: StmtId,
        temp_local: LocalId,
        expr_to_inline: ExprId,
        inside_loop_body: bool,
        hazardous: bool,
        continuation: &Continuation,
        statements: &mut Vec<StmtId>,
    ) -> AdjOutcome {
        let next_stmt = statements[i + 1];
        let pure_copy_kill = self.is_pure_copy_kill(ir, next_stmt, temp_local);
        // `t = e; v = t - x` with `v` on t's register: the read comes first
        // and the store ends the temp's value.
        let rebinds = match &ir[next_stmt] {
            Stmt::Assign { target: t, .. } => match &ir[*t] {
                Expr::Local { local: tl } => {
                    local_eq(ir, *tl, temp_local) || same_register(ir, *tl, temp_local)
                }
                _ => false,
            },
            _ => false,
        };
        // A store to a field the expression reads is still exact when the
        // temp is the first thing its right-hand side evaluates.
        let mut free_locals = self.collect_free_locals(ir, expr_to_inline);
        free_locals.remove(&*ir[temp_local].name.to_string());
        if let Stmt::Assign { target: t, value } = &ir[next_stmt] {
            if let Expr::Field { name, .. } = &ir[*t] {
                let is_temp_expr = expr_is_local(ir, *value, temp_local)
                    || matches!(
                        &ir[*value],
                        Expr::Arithmetic { left, .. } if expr_is_local(ir, *left, temp_local)
                    );
                if is_temp_expr {
                    free_locals.remove(&format!("field:{name}"));
                }
            }
            // `t = f(x); x = t` is `x = f(x)`: the whole expression is read
            // before the store.
            if let Expr::Local { local: tl } = &ir[*t] {
                if expr_is_local(ir, *value, temp_local) && !local_eq(ir, *tl, temp_local) {
                    free_locals.remove(&*ir[*tl].name.to_string());
                    free_locals.remove(&format!("reg:{}", ir[*tl].reg));
                }
            }
        }
        let nontrivial = self.has_nontrivial_computation(ir, expr_to_inline);
        let loop_fresh =
            inside_loop_body && self.provably_loop_fresh(ir, block, i, temp_local, continuation);
        let reads_next = count_reads_stmt(ir, next_stmt, temp_local, 0);
        let cond_ok = stmt_contains_local(ir, next_stmt, temp_local)
            // A loop condition re-runs every iteration; real work hoisted
            // into it would run once per iteration instead of once.
            && !(matches!(ir[next_stmt], Stmt::While { .. } | Stmt::PrimitiveLoop { .. })
                && nontrivial)
            && !(nontrivial && ((inside_loop_body && !loop_fresh) || reads_next > 1))
            && !(matches!(ir[expr_to_inline], Expr::Field { .. }) && reads_next > 1)
            && (pure_copy_kill
                || rebinds
                || !local_redefined_in(ir, &[next_stmt], temp_local))
            && !stmt_reassigns_any(ir, next_stmt, &free_locals);
        if !cond_ok {
            return AdjOutcome::Keep;
        }
        // `_provably_loop_fresh` overrides the hazard/continuation check
        // when it already proved the value can't survive to a later
        // iteration.
        let later_uses = if rebinds || (inside_loop_body && loop_fresh) {
            false
        } else {
            (hazardous && !self.read_only_by(ir, next_stmt, temp_local))
                || !(self.read_only_in(ir, next_stmt, temp_local) || {
                    let mut segs = vec![(block, i + 2)];
                    segs.extend_from_slice(&continuation.segments);
                    let cont = Continuation { segments: segs };
                    Lifetime::new(ir).dead_in_continuation(&cont, temp_local)
                })
        };
        if later_uses {
            return AdjOutcome::Keep;
        }
        if pure_copy_kill {
            // Replace the whole `temp = temp` with `temp = expr`.
            if let Stmt::Assign { value, .. } = &mut ir.stmts[next_stmt.0 as usize] {
                *value = expr_to_inline;
            }
            inherit_src(ir, next_stmt, current_stmt);
            self.census_moved(ir, temp_local, expr_to_inline, 1);
            // The caller runs `_census_resume` like the substitute path.
            return AdjOutcome::Resume;
        }
        let reads_before = if self.census.is_some() {
            count_reads_stmt(ir, next_stmt, temp_local, 0)
        } else {
            0
        };
        // Nothing else reads the temp, so inside a loop no later iteration
        // can need the definition kept either.
        let sole_reader = self.mode.final_()
            && self.has_debug_assigns
            && self.read_only_by(ir, next_stmt, temp_local);
        let substituted =
            self.substitute_in_statement(ir, next_stmt, temp_local, expr_to_inline);
        if !substituted {
            return AdjOutcome::Keep;
        }
        if self.census.is_some() {
            let after = count_reads_stmt(ir, next_stmt, temp_local, 0);
            self.census_moved(
                ir,
                temp_local,
                expr_to_inline,
                reads_before.saturating_sub(after),
            );
        }
        if inside_loop_body
            && !sole_reader
            && !self.provably_loop_fresh(ir, block, i, temp_local, continuation)
        {
            // Keep the definition: the value may still be live next
            // iteration. Both statements are emitted; the caller advances
            // past them.
            return AdjOutcome::Skip2;
        }
        inherit_src(ir, next_stmt, current_stmt);
        // If this inline merged a user variable into a conditional, the
        // resulting statement is a synthetic merge — don't let it become a
        // target for further user-var inlining.
        if self.is_user_local(ir, temp_local) {
            self.no_user_inline.insert(next_stmt);
        }
        AdjOutcome::Resume
    }

    /// `_forward_inline_single_use`: move a single-use, pure temp
    /// assignment forward to its sole later use in the same block.
    #[allow(clippy::too_many_arguments)]
    fn forward_inline_single_use(
        &mut self,
        ir: &mut Ir,
        block: StmtId,
        i: usize,
        new_statements: &mut Vec<StmtId>,
        continuation: &Continuation,
        hazardous: bool,
    ) -> bool {
        let statements = ir.block(block).to_vec();
        let current_stmt = statements[i];
        let Stmt::Assign {
            target,
            value: expr,
        } = ir[current_stmt]
        else {
            return false;
        };
        let Some(temp) = as_local(ir, target) else {
            return false;
        };

        // The expression must be pure: we move it across intervening
        // statements, so it cannot have observable effects. With debug
        // info (`final` mode) a value built from memory reads may also
        // move, but only across plain local assignments of effect-free
        // values.
        let mut reads_memory = false;
        if has_effects(self.code, &self.tt, ir, expr)
            && !is_pure_numeric_cast_tree(self.code, &self.tt, ir, expr)
        {
            if !(self.mode.final_()
                && self.has_debug_assigns
                && self.is_effect_free(ir, expr)
                && !self.reads_address_taken(ir, expr))
            {
                return false;
            }
            reads_memory = true;
        } else if self.is_throw_capable_read(ir, expr) {
            return false;
        }
        if Lifetime::new(ir).reads_expr(expr, temp) {
            return false;
        }

        let mut free_vars = self.collect_free_locals(ir, expr);
        free_vars.remove(&*ir[temp].name.to_string());
        let temp_keys: HashSet<String> = [
            ir[temp].name.to_string(),
            format!("reg:{}", ir[temp].reg),
        ]
        .into_iter()
        .collect();

        // Scan forward for the sole use; only the window up to and
        // including that use must be clean straight-line code.
        let mut use_idx: Option<usize> = None;
        let mut j = i + 1;
        while j < statements.len() {
            let s = statements[j];
            if reads_memory {
                if !stmt_contains_local(ir, s, temp) {
                    let ok = match &ir[s] {
                        Stmt::Assign { target: t, value } => match &ir[*t] {
                            Expr::Local { local: tl } => {
                                !self.is_address_taken(ir, *tl)
                                    && self.is_effect_free(ir, *value)
                                    && !self.reads_address_taken(ir, *value)
                            }
                            _ => false,
                        },
                        _ => false,
                    };
                    if !ok {
                        return false;
                    }
                }
            } else {
                let plain = match &ir[s] {
                    Stmt::Assign { target, .. } => matches!(
                        ir[*target],
                        Expr::Local { .. } | Expr::Field { .. } | Expr::ArrayAccess { .. }
                    ),
                    Stmt::Expr { expr: e } => !has_effects(self.code, &self.tt, ir, *e),
                    _ => false,
                };
                if !plain {
                    return false;
                }
            }
            // A write to the temp itself ends its lifetime: a read is the
            // use we're looking for; a blind overwrite means the value was
            // never consumed.
            if stmt_reassigns_any(ir, s, &temp_keys) {
                if stmt_contains_local(ir, s, temp) {
                    if use_idx.is_some() {
                        return false;
                    }
                    use_idx = Some(j);
                    break;
                }
                return false;
            }
            // Intervening writes to a free variable of the inlined
            // expression would change what it reads at the use site.
            if !free_vars.is_empty() && stmt_reassigns_any(ir, s, &free_vars) {
                return false;
            }
            if stmt_contains_local(ir, s, temp) {
                if use_idx.is_some() {
                    return false;
                }
                use_idx = Some(j);
                break;
            }
            j += 1;
        }
        let Some(use_idx) = use_idx else {
            return false;
        };
        let use_stmt = statements[use_idx];
        // Exactly one read at the use site.
        if count_reads_stmt(ir, use_stmt, temp, 1) != 1 {
            return false;
        }
        if reads_memory
            && (self.is_returned_join(ir, use_stmt, temp, expr)
                || !self.pure_move_ok(ir, use_stmt, temp, expr))
        {
            return false;
        }
        // The use may write the temp itself only when the read is its own
        // RHS — `temp = f(temp)` becomes `temp = f(expr)`.
        if local_redefined_in(ir, &[use_stmt], temp)
            && !self.use_rebinds_temp_rhs(ir, use_stmt, temp)
        {
            return false;
        }
        // A pure expression can move into a conditional's condition
        // (evaluated unconditionally), but not into a branch/loop body or
        // switch case.
        if self.use_is_speculative(ir, use_stmt)
            && !(matches!(ir[use_stmt], Stmt::Conditional { .. })
                && match &ir[use_stmt] {
                    Stmt::Conditional { cond, .. } => expr_contains_local(ir, *cond, temp),
                    _ => false,
                })
        {
            return false;
        }
        // No reuse of the register after the use.
        if hazardous {
            // A loop body or try arm may carry the value to another reader:
            // the move is exact only when the read being replaced is the
            // only one in the whole function.
            if !(self.mode.final_()
                && self.has_debug_assigns
                && (self.read_only_by(ir, use_stmt, temp)
                    || self.read_only_in(ir, use_stmt, temp)))
            {
                return false;
            }
        } else {
            let mut segs = vec![(block, use_idx + 1)];
            segs.extend_from_slice(&continuation.segments);
            let cont = Continuation { segments: segs };
            if !Lifetime::new(ir).dead_in_continuation(&cont, temp) {
                return false;
            }
        }
        if !self.substitute_in_statement(ir, use_stmt, temp, expr) {
            return false;
        }
        inherit_src(ir, use_stmt, current_stmt);
        // The caller drops the definition; every statement between it and
        // the use stays. Emit the use statement for the caller to splice.
        new_statements.push(use_stmt);
        true
    }

    /// The use statement writes `temp` and reads it in its own RHS
    /// (`temp = f(temp)`).
    fn use_rebinds_temp_rhs(&self, ir: &Ir, s: StmtId, temp: LocalId) -> bool {
        match &ir[s] {
            Stmt::Assign { target: t, value } => match &ir[*t] {
                Expr::Local { local: tl } => {
                    (local_eq(ir, *tl, temp) || same_register(ir, *tl, temp))
                        && expr_contains_local(ir, *value, temp)
                }
                _ => false,
            },
            _ => false,
        }
    }

    /// `_visit_block_aggressive` (also `past_kills`).
    fn visit_block_aggressive(
        &mut self,
        ir: &mut Ir,
        block: StmtId,
        inside_loop_body: bool,
        continuation: Continuation,
        hazardous: bool,
    ) -> bool {
        let mut changed = false;
        let mut made_change_in_pass = true;
        while made_change_in_pass {
            made_change_in_pass = false;
            let mut statements_to_remove: Vec<StmtId> = Vec::new();
            let stmts_snapshot = ir.block(block).to_vec();
            for i in 0..stmts_snapshot.len() {
                let stmt = stmts_snapshot[i];
                let Some(temp_local) = (match &ir[stmt] {
                    Stmt::Assign { target, .. } => as_local(ir, *target),
                    _ => None,
                }) else {
                    continue;
                };
                if self.is_user_local(ir, temp_local) || self.is_address_taken(ir, temp_local) {
                    continue;
                }
                if is_preheader_copy_ops(self.func, ir, stmt) {
                    continue;
                }
                let expr_to_inline = match &ir[stmt] {
                    Stmt::Assign { value, .. } => *value,
                    _ => continue,
                };
                if self.reads_address_taken(ir, expr_to_inline) {
                    continue;
                }
                if !self.safe_to_inline_aggressively(ir, expr_to_inline) {
                    continue;
                }
                if Lifetime::new(ir).reads_expr(expr_to_inline, temp_local) {
                    continue;
                }
                // Remaining statements, bounded by the first top-level
                // write to the register (a write ends this value whichever
                // web it starts; its RHS still reads the old value).
                let mut remaining: Vec<StmtId> = stmts_snapshot[i + 1..].to_vec();
                for (j, &s) in remaining.iter().enumerate() {
                    if let Stmt::Assign { target: t, .. } = &ir[s] {
                        if let Expr::Local { local: tl } = &ir[*t] {
                            if local_kills(ir, *tl, temp_local) {
                                remaining.truncate(j + 1);
                                break;
                            }
                        }
                    }
                }
                let mut must_keep_assign = false;
                let mut boundary_stmt: Option<StmtId> = None;
                if self.mode.past_kills() {
                    // A top-level reassign is a guaranteed kill: substitute
                    // up to and including it. A nested redefinition only
                    // kills on some paths, so stop before it and keep the
                    // assignment.
                    for (j, &s) in remaining.iter().enumerate() {
                        if local_redefined_in(ir, &[s], temp_local) {
                            let is_top_level_kill = match &ir[s] {
                                Stmt::Assign { target: t, .. } => match &ir[*t] {
                                    Expr::Local { local: tl } => {
                                        local_eq(ir, *tl, temp_local)
                                            || same_register(ir, *tl, temp_local)
                                    }
                                    _ => false,
                                },
                                _ => false,
                            };
                            if is_top_level_kill {
                                remaining.truncate(j + 1);
                            } else {
                                remaining.truncate(j);
                                must_keep_assign = true;
                                // A conditional/switch subject is evaluated
                                // before any branch can redefine the temp.
                                if matches!(ir[s], Stmt::Conditional { .. } | Stmt::Switch { .. }) {
                                    boundary_stmt = Some(s);
                                }
                            }
                            break;
                        }
                    }
                } else if local_redefined_in(ir, &remaining, temp_local) {
                    continue;
                }
                // Free variables of the inlined expression.
                let mut free_vars = self.collect_free_locals(ir, expr_to_inline);
                free_vars.remove(&*ir[temp_local].name.to_string());
                // Every remaining statement that reads `temp_local` before
                // it is redefined.
                let use_indices: Vec<usize> = remaining
                    .iter()
                    .enumerate()
                    .filter(|(_, &s)| stmt_contains_local(ir, s, temp_local))
                    .map(|(j, _)| j)
                    .collect();
                // The boundary subject can still be substituted into even
                // though the branches can't.
                let mut boundary_subject: Option<ExprId> = None;
                if let Some(bs) = boundary_stmt {
                    let subject = match &ir[bs] {
                        Stmt::Conditional { cond, .. } => Some(*cond),
                        Stmt::Switch { value, .. } => Some(*value),
                        _ => None,
                    };
                    if let Some(subj) = subject {
                        let free_blocked = !free_vars.is_empty()
                            && remaining
                                .iter()
                                .any(|&s| stmt_reassigns_any(ir, s, &free_vars));
                        if expr_contains_local(ir, subj, temp_local) && !free_blocked {
                            boundary_subject = Some(subj);
                        }
                    }
                }
                if use_indices.is_empty() && boundary_subject.is_none() {
                    continue;
                }
                // Inlining duplicates `expr_to_inline`'s computation into
                // every use site; keep the temp once there's more than one
                // use of a nontrivial computation.
                let mut total_uses: u32 = use_indices
                    .iter()
                    .map(|&j| count_reads_stmt(ir, remaining[j], temp_local, 0))
                    .sum();
                if let Some(subj) = boundary_subject {
                    total_uses += count_reads_expr(ir, subj, temp_local);
                }
                if total_uses > 1 && self.has_nontrivial_computation(ir, expr_to_inline) {
                    continue;
                }
                // A while-loop condition re-evaluates on every iteration.
                if self.has_nontrivial_computation(ir, expr_to_inline)
                    && use_indices.iter().any(|&j| {
                        matches!(&ir[remaining[j]], Stmt::While { cond, .. }
                            if count_expr_local(ir, *cond, temp_local) > 0)
                    })
                {
                    continue;
                }
                // Moving real computation into a branch or loop body
                // relocates it in the bytecode.
                if self.has_nontrivial_computation(ir, expr_to_inline)
                    && use_indices
                        .iter()
                        .any(|&j| self.reads_in_body(ir, remaining[j], temp_local))
                {
                    continue;
                }
                // If a free variable is reassigned between the definition
                // and a use, substituting there would read the new value.
                let mut blocked = false;
                if !free_vars.is_empty() {
                    for &ui in &use_indices {
                        if (0..=ui).any(|k| stmt_reassigns_any(ir, remaining[k], &free_vars)) {
                            blocked = true;
                            break;
                        }
                    }
                }
                if blocked {
                    continue;
                }
                let mut any_substituted = false;
                let mut substituted_into: Vec<StmtId> = Vec::new();
                for &subsequent_stmt in &remaining {
                    if self.substitute_in_statement(ir, subsequent_stmt, temp_local, expr_to_inline)
                    {
                        any_substituted = true;
                        substituted_into.push(subsequent_stmt);
                    }
                }
                if let (Some(subj), Some(bs)) = (boundary_subject, boundary_stmt) {
                    let (new_subject, changed_sub) =
                        self.substitute_in_expr(ir, subj, temp_local, expr_to_inline);
                    if changed_sub {
                        match &mut ir.stmts[bs.0 as usize] {
                            Stmt::Conditional { cond, .. } => *cond = new_subject,
                            Stmt::Switch { value, .. } => *value = new_subject,
                            _ => {}
                        }
                        any_substituted = true;
                        substituted_into.push(bs);
                    }
                }
                if !any_substituted {
                    continue;
                }
                made_change_in_pass = true;
                changed = true;
                // Prove this definition's value dead rather than counting
                // reads from every later reuse of its VM register.
                let lifetime_dead = !hazardous && {
                    let mut segs = vec![(block, i + 1)];
                    segs.extend_from_slice(&continuation.segments);
                    let cont = Continuation { segments: segs };
                    Lifetime::new(ir).dead_in_continuation(&cont, temp_local)
                };
                if !inside_loop_body && !must_keep_assign && lifetime_dead {
                    // Every site the expression got inlined into inherits
                    // the dropped statement's opcode provenance.
                    for &t in &substituted_into {
                        inherit_src(ir, t, stmt);
                    }
                    statements_to_remove.push(stmt);
                }
            }
            if !statements_to_remove.is_empty() {
                let removed: HashSet<StmtId> = statements_to_remove.iter().copied().collect();
                ir.block_mut(block).retain(|s| !removed.contains(s));
            }
        }
        // Recurse into child blocks.
        let final_list = ir.block(block).to_vec();
        for (idx, &stmt) in final_list.iter().enumerate() {
            let child_continuation = Continuation::after(block, idx + 1, &continuation);
            for child in ir.child_stmts(stmt) {
                if matches!(ir[child], Stmt::Block(_)) {
                    changed |= self.visit_block(
                        ir,
                        child,
                        inside_loop_body || self.is_loop_body_block(ir, stmt, child),
                        child_continuation.clone(),
                        hazardous || self.is_hazard_block(ir, stmt, child),
                    );
                }
            }
        }
        changed
    }
}

/// Whether an opcode is a control-flow jump for `_null_checked_before`
/// (any `offset`-carrying conditional/unconditional jump; `RefOffset`'s
/// offset is a field offset, not a jump, and `Switch`/`Trap` are matched
/// separately).
fn op_is_jump(op: &Opcode) -> bool {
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
            | JAlways { .. }
    )
}

/// `_is_preheader_copy` without `PassCtx` (the inliner owns `func`/`ir`).
fn is_preheader_copy_ops(func: &hlbc::types::Function, ir: &Ir, s: StmtId) -> bool {
    let ops = &func.ops;
    let mut leading = 0usize;
    while leading < ops.len() && matches!(ops[leading], Opcode::Mov { .. }) {
        leading += 1;
    }
    if !(leading > 0 && leading < ops.len() && matches!(ops[leading], Opcode::Label)) {
        return false;
    }
    ir.stmt_src_op(s).is_some_and(|op| (op as usize) < leading)
}

// -- public pass entry points -----------------------------------------------

fn temp_inliner_run(ctx: &mut PassCtx, mode: TempMode) -> bool {
    let mut inliner = TempInliner::new(ctx, mode);
    inliner.run(ctx.ir)
}

/// `IRTempAssignmentInliner(aggressive=False)` — conservative mode: only
/// inline `temp = expr` into the immediately following statement's use.
///
/// Pipeline slot: after the second `ConstructorFolder`
/// (`// slot: TempAssignmentInliner conservative`).
pub fn temp_inliner_conservative(ctx: &mut PassCtx) -> bool {
    temp_inliner_run(ctx, TempMode::Conservative)
}

/// Gate for [`temp_inliner_conservative`].
pub fn temp_inliner_conservative_gate(ctx: &PassCtx) -> bool {
    ctx.ir.stmts.iter().any(|s| {
        matches!(s, Stmt::Assign { target, .. } if matches!(ctx.ir[*target], Expr::Local { .. }))
    })
}

/// `IRTempAssignmentInliner(aggressive=True)` — safe expressions into all
/// subsequent uses until redefinition.
///
/// Pipeline slot: with [`temp_inliner_conservative`].
pub fn temp_inliner_aggressive(ctx: &mut PassCtx) -> bool {
    temp_inliner_run(ctx, TempMode::Aggressive)
}

/// Gate for [`temp_inliner_aggressive`].
pub fn temp_inliner_aggressive_gate(ctx: &PassCtx) -> bool {
    temp_inliner_conservative_gate(ctx)
}

/// `IRTempAssignmentInliner(aggressive=True, past_kills=True)` — a later
/// redefinition bounds the substitution range instead of blocking.
///
/// Pipeline slot: after the array-pattern slots
/// (`// slot: TempAssignmentInliner past_kills`).
pub fn temp_inliner_past_kills(ctx: &mut PassCtx) -> bool {
    temp_inliner_run(ctx, TempMode::PastKills)
}

/// Gate for [`temp_inliner_past_kills`].
pub fn temp_inliner_past_kills_gate(ctx: &PassCtx) -> bool {
    temp_inliner_conservative_gate(ctx)
}

/// `IRTempAssignmentInliner(aggressive=False, move_into_reads=True)` — also
/// move a call into a single read position of the next statement.
///
/// Pipeline slot: after `IRArrayPatternOptimizer`
/// (`// slot: TempAssignmentInliner move_reads`).
pub fn temp_inliner_move_reads(ctx: &mut PassCtx) -> bool {
    temp_inliner_run(ctx, TempMode::MoveReads)
}

/// Gate for [`temp_inliner_move_reads`].
pub fn temp_inliner_move_reads_gate(ctx: &PassCtx) -> bool {
    temp_inliner_conservative_gate(ctx)
}

/// `IRTempAssignmentInliner(aggressive=False, move_into_reads=True,
/// final=True)` — the pass that runs after every pattern recovery; only it
/// folds effect-free memory reads and single-use temps inside loops.
///
/// Pipeline slot: last (`// slot: TempAssignmentInliner final`).
pub fn temp_inliner_final(ctx: &mut PassCtx) -> bool {
    temp_inliner_run(ctx, TempMode::Final)
}

/// Gate for [`temp_inliner_final`].
pub fn temp_inliner_final_gate(ctx: &PassCtx) -> bool {
    temp_inliner_conservative_gate(ctx)
}
