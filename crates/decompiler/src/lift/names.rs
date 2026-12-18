//! Local naming: debug-name assignment, SSA-style splitting and register webs.
//!
//! Port of crashlink's `_build_assign_map`, `_name_locals`, `_split_local`,
//! `_check_assign` and `_build_webs`.

use std::collections::{HashMap, HashSet};

use hlbc::opcodes::Opcode;
use hlbc::types::Type;

use super::opinfo::{arith_operands, op_dst, op_reads, op_write};
use super::util::Bits;
use super::{str_of, Lifter};
use crate::ir::{Local, LocalFlags, LocalId};

/// Ops that build a value from a register they also overwrite (`x = f(x)`):
/// a debug name on one starts a variable, where `x++` only updates one.
fn is_fresh_value_op(op: &Opcode) -> bool {
    matches!(
        op,
        Opcode::Call0 { .. }
            | Opcode::Call1 { .. }
            | Opcode::Call2 { .. }
            | Opcode::Call3 { .. }
            | Opcode::Call4 { .. }
            | Opcode::CallN { .. }
            | Opcode::CallMethod { .. }
            | Opcode::CallThis { .. }
            | Opcode::CallClosure { .. }
            | Opcode::Field { .. }
            | Opcode::GetArray { .. }
    )
}

/// All naming-related analysis state of one lift.
#[derive(Default)]
pub(super) struct Names {
    /// Op index -> (register, debug name) pairs naming the value it defines.
    pub op_assigns: HashMap<u32, Vec<(u32, Box<str>)>>,
    /// Op index -> extra names for the same register (`var b = a` folded away).
    pub op_aliases: HashMap<u32, Vec<(u32, Box<str>)>>,
    /// `(op, register)` whose alias is the variable the code goes on with.
    pub alias_takeover: HashSet<(u32, u32)>,
    /// Registers some debug assign names.
    pub user_reg: Vec<bool>,
    /// Earliest op naming each register (`-1` for parameters).
    pub first_assign: Vec<Option<i64>>,
    /// Per register, its `(op, is_read)` events in op order (reads of an op
    /// before its write).
    pub events: Vec<Vec<(u32, bool)>>,
    /// Ops binding an anonymous closure to a captured value.
    pub anon_closure_ops: Vec<u32>,
    pub untracked: Vec<Option<bool>>,
    /// Definition op / entry pseudo-definition -> web.
    pub web_of_def: HashMap<u32, i64>,
    pub web_locals: HashMap<i64, LocalId>,
    pub web_names: HashMap<i64, u32>,
    pub web_numbers: HashSet<u32>,
    /// Anonymous local name -> registers locals of that name belong to.
    pub owners: HashMap<Box<str>, Vec<u32>>,
    pub owners_seen: usize,
    /// Registers read by some op (excluding its `dst`).
    pub read_any: Vec<bool>,
    /// Every local name handed out so far.
    pub used: HashSet<Box<str>>,
    /// Next suffix to try per base name (names only ever get taken).
    pub suffix_hint: HashMap<Box<str>, u32>,
}

/// Parse `varN`.
fn anon_number(name: &str) -> Option<Option<u64>> {
    let digits = name.strip_prefix("var")?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some(digits.parse().ok())
}

/// A stable `u32` for a (possibly negative) web id.
pub(super) fn web_key(web: i64) -> u32 {
    if web >= 0 {
        web as u32
    } else {
        0x8000_0000 + (-web - 1) as u32
    }
}

impl<'a> Lifter<'a> {
    /// A local's source name, renamed when it would shadow the first segment
    /// of a qualified type path.
    fn source_name(&self, name: &str) -> Box<str> {
        if name == "_" {
            "_arg".into()
        } else if self.img.is_package_root(name) {
            format!("{name}_").into()
        } else {
            name.into()
        }
    }

    pub(super) fn assign_pos(&self, i: usize) -> i64 {
        // Negative positions were stored sign-extended.
        self.func.assigns.as_ref().map_or(0, |a| a[i].1 as isize as i64)
    }

    fn has_debug_assigns(&self) -> bool {
        self.func.assigns.as_ref().map_or(false, |a| !a.is_empty())
    }

    /// The debug assigns naming the parameters, in order (indices into the
    /// function's `assigns`).
    fn param_assigns(&self, has_this: bool) -> Vec<usize> {
        let assigns = self.func.assigns.as_deref().unwrap_or(&[]);
        let candidates: Vec<usize> = (0..assigns.len()).filter(|&i| self.assign_pos(i) <= 0).collect();
        if let Some(fun) = self.code.types[self.func.t.0].get_type_fun() {
            let count = fun.args.len().saturating_sub(has_this as usize);
            let at_start: Vec<usize> = candidates
                .iter()
                .copied()
                .filter(|&i| self.assign_pos(i) == 0)
                .collect();
            if candidates.len() > count && at_start.len() == count {
                return at_start;
            }
        }
        candidates
    }

    /// Whether the first parameter of a static function is a receiver the
    /// debug info doesn't name (an abstract's `_Impl_` methods, a `dynamic`
    /// method's default body).
    fn takes_unnamed_receiver(&self, named: usize) -> bool {
        let Some(fun) = self.code.types[self.func.t.0].get_type_fun() else {
            return false;
        };
        if fun.args.is_empty() || named != fun.args.len() - 1 {
            return false;
        }
        if self.owner.ends_with("_Impl_") {
            return true;
        }
        self.first_arg_is_owner(fun.args[0])
    }

    fn first_arg_is_owner(&self, arg: hlbc::types::RefType) -> bool {
        match self.code.types[arg.0].get_type_obj() {
            Some(obj) => str_of(self.code, obj.name) == self.owner,
            None => false,
        }
    }

    pub(super) fn is_instance_method(&self) -> bool {
        self.img.is_proto(self.func.findex)
    }

    pub(super) fn has_this_ops(&self) -> bool {
        self.ops
            .iter()
            .any(|op| matches!(op, Opcode::SetThis { .. } | Opcode::GetThis { .. }))
    }

    // ---- register events -------------------------------------------------

    /// Build the per-register read/write timelines and other op indexes.
    pub(super) fn index_ops(&mut self) {
        let n = self.nregs;
        let mut events: Vec<Vec<(u32, bool)>> = vec![Vec::new(); n];
        let mut read_any = vec![false; n];
        let mut anon = Vec::new();
        let mut reads: Vec<u32> = Vec::new();
        for (idx, op) in self.ops.iter().enumerate() {
            reads.clear();
            op_reads(op, false, |r| reads.push(r));
            reads.sort_unstable();
            reads.dedup();
            for &r in &reads {
                if let Some(e) = events.get_mut(r as usize) {
                    e.push((idx as u32, true));
                }
            }
            if let Some(w) = op_write(op) {
                if let Some(e) = events.get_mut(w as usize) {
                    e.push((idx as u32, false));
                }
            }
            let dst = op_dst(op);
            op_reads(op, true, |r| {
                let simple_dst = dst == Some(r)
                    && matches!(
                        op,
                        Opcode::Setref { .. } | Opcode::Incr { .. } | Opcode::Decr { .. }
                    );
                if !simple_dst {
                    if let Some(f) = read_any.get_mut(r as usize) {
                        *f = true;
                    }
                }
            });
            if let Opcode::InstanceClosure { fun, .. } = op {
                if self.is_anonymous_function(*fun) {
                    anon.push(idx as u32);
                }
            }
        }
        self.names.events = events;
        self.names.read_any = read_any;
        self.names.anon_closure_ops = anon;
        self.names.untracked = vec![None; n];
    }

    /// An actual function (not a native) with neither a method nor a field name.
    pub(super) fn is_anonymous_function(&self, fun: hlbc::types::RefFun) -> bool {
        self.img.member_name(fun).is_none() && self.code_fun_is_function(fun)
    }

    fn code_fun_is_function(&self, fun: hlbc::types::RefFun) -> bool {
        use hlbc::Resolve;
        self.code.get(fun).is_fun()
    }

    /// Whether `reg` is read after `op` before it is next overwritten.
    pub(super) fn read_after(&self, reg: u32, op: i64) -> bool {
        let Some(timeline) = self.names.events.get(reg as usize) else {
            return false;
        };
        let at = timeline.partition_point(|e| (e.0 as i64) <= op);
        at < timeline.len() && timeline[at].1
    }

    /// Whether `reg` is captured by value by an anonymous closure in
    /// `[since, op)`: bound as its receiver, or stored into its context enum.
    pub(super) fn captured_before(&self, reg: u32, op: u32, since: u32) -> bool {
        let anon = &self.names.anon_closure_ops;
        let first = anon.partition_point(|&i| i < since);
        if first >= anon.len() || anon[first] >= op {
            return false;
        }
        // (context register, registers stored into it)
        let mut contexts: Vec<(u32, Vec<u32>)> = Vec::new();
        for idx in since..op {
            match &self.ops[idx as usize] {
                Opcode::EnumAlloc { dst, .. } => {
                    contexts.retain(|c| c.0 != dst.0);
                    contexts.push((dst.0, Vec::new()));
                }
                Opcode::SetEnumField { value, src, .. } => {
                    if let Some(c) = contexts.iter_mut().find(|c| c.0 == value.0) {
                        c.1.push(src.0);
                    }
                }
                Opcode::InstanceClosure { obj, fun, .. } => {
                    let receiver = obj.0;
                    let in_ctx = contexts
                        .iter()
                        .find(|c| c.0 == receiver)
                        .map_or(false, |c| c.1.contains(&reg));
                    if receiver != reg && !in_ctx {
                        continue;
                    }
                    if self.is_anonymous_function(*fun) {
                        return true;
                    }
                }
                _ => {}
            }
        }
        false
    }

    /// Whether `reg` is written again, after its first debug-named
    /// definition, by an op that isn't itself a debug-named assignment.
    pub(super) fn has_untracked_reuse(&mut self, reg: u32) -> bool {
        if let Some(Some(v)) = self.names.untracked.get(reg as usize) {
            return *v;
        }
        let v = self.scan_untracked_reuse(reg);
        if let Some(slot) = self.names.untracked.get_mut(reg as usize) {
            *slot = Some(v);
        }
        v
    }

    fn scan_untracked_reuse(&self, reg: u32) -> bool {
        let Some(Some(first)) = self.names.first_assign.get(reg as usize).copied() else {
            return false;
        };
        if first < 0 {
            return false;
        }
        for idx in (first as usize + 1)..self.ops.len() {
            let op = &self.ops[idx];
            if matches!(op, Opcode::Setref { .. }) {
                continue;
            }
            if op_dst(op) != Some(reg) {
                continue;
            }
            let named_here = self
                .names
                .op_assigns
                .get(&(idx as u32))
                .map_or(false, |l| l.iter().any(|(r, _)| *r == reg));
            if !named_here && !(self.is_continuation_write(op) || self.is_copy_back(idx)) {
                return true;
            }
        }
        false
    }

    /// `x = t` right after the op that computed `t` from `x`.
    pub(super) fn is_copy_back(&self, idx: usize) -> bool {
        let Opcode::Mov { dst, src } = &self.ops[idx] else {
            return false;
        };
        if idx == 0 {
            return false;
        }
        let before = &self.ops[idx - 1];
        if op_write(before) != Some(src.0) {
            return false;
        }
        let mut found = false;
        op_reads(before, false, |r| found |= r == dst.0);
        found
    }

    /// `i++`, `i = i + k`: a write that continues the register's variable.
    pub(super) fn is_continuation_write(&self, op: &Opcode) -> bool {
        if matches!(op, Opcode::Incr { .. } | Opcode::Decr { .. }) {
            return true;
        }
        if let Some((dst, a, b)) = arith_operands(op) {
            return a == dst || b == dst;
        }
        false
    }

    // ---- assign map ------------------------------------------------------

    pub(super) fn build_assign_map(&mut self) {
        let n = self.nregs;
        self.names.user_reg = vec![false; n];
        self.names.first_assign = vec![None; n];
        if !self.has_debug_assigns() {
            return;
        }
        let is_instance = self.is_instance_method();
        let param_start = if is_instance || self.has_this_ops() { 1 } else { 0 };
        let param_set: HashSet<usize> = self.param_assigns(param_start == 1).into_iter().collect();
        let assigns = self.func.assigns.as_ref().unwrap();
        let mut param_idx = 0u32;
        let mut seen_names: HashMap<u32, Vec<Box<str>>> = HashMap::new();
        for (ai, (name_ref, _)) in assigns.iter().enumerate() {
            let val = self.assign_pos(ai) - 1;
            if val < 0 {
                if !param_set.contains(&ai) {
                    continue;
                }
                let reg = param_start + param_idx;
                param_idx += 1;
                if (reg as usize) < n {
                    self.names.user_reg[reg as usize] = true;
                }
                continue;
            }
            let Some(op) = self.ops.get(val as usize) else {
                continue;
            };
            let Some(reg) = op_dst(op) else { continue };
            if reg as usize >= n {
                continue;
            }
            let name = self.source_name(str_of(self.code, *name_ref));
            self.names.user_reg[reg as usize] = true;
            let mut reads_reg = false;
            op_reads(op, false, |r| reads_reg |= r == reg);
            let seen = seen_names.entry(reg).or_default();
            if reads_reg
                && self.names.first_assign[reg as usize].is_some()
                && !seen.contains(&name)
                && !is_fresh_value_op(op)
            {
                // An update in place is not the first write of a variable.
                continue;
            }
            if !seen.contains(&name) {
                seen.push(name.clone());
            }
            let val = val as u32;
            let list = self.names.op_assigns.entry(val).or_default();
            match list.iter().find(|(r, _)| *r == reg) {
                None => list.push((reg, name)),
                Some((_, existing)) if **existing != *name => {
                    self.names.op_aliases.entry(val).or_default().push((reg, name));
                }
                _ => {}
            }
            let first = &mut self.names.first_assign[reg as usize];
            if first.map_or(true, |f| (val as i64) < f) {
                *first = Some(val as i64);
            }
        }
        // An alias whose name later writes the register while the original
        // name never does is the variable the code goes on with.
        let mut takeover = Vec::new();
        for (&val, aliases) in &self.names.op_aliases {
            for (reg, alias) in aliases {
                let primary = self.names.op_assigns[&val]
                    .iter()
                    .find(|(r, _)| r == reg)
                    .map(|(_, n)| n.clone())
                    .unwrap();
                let mut alias_later = false;
                let mut primary_later = false;
                for (&v, names) in &self.names.op_assigns {
                    if v > val {
                        for (r, n) in names {
                            if r == reg {
                                alias_later |= n == alias;
                                primary_later |= *n == primary;
                            }
                        }
                    }
                }
                if alias_later && !primary_later {
                    takeover.push((val, *reg));
                }
            }
        }
        self.names.alias_takeover.extend(takeover);
    }

    /// Whether `reg` only stages a value for the variable's own register: a
    /// reassignment builds its value in a fresh register and copies it over.
    fn is_staging_register(&self, name: &str, reg: u32, op_index: usize, reg_assigns: &[Vec<Box<str>>]) -> bool {
        let is_home = |other: u32| {
            other != reg && reg_assigns.get(other as usize).map_or(false, |l| l.iter().any(|n| &**n == name))
        };
        if !(0..self.nregs as u32).any(is_home) {
            return false;
        }
        self.ops[op_index + 1..].iter().any(|op| {
            matches!(op, Opcode::Mov { dst, src } if src.0 == reg && is_home(dst.0))
        })
    }

    // ---- name_locals -----------------------------------------------------

    pub(super) fn name_locals(&mut self) {
        let n = self.nregs;
        let mut reg_assigns: Vec<Vec<Box<str>>> = vec![Vec::new(); n];
        let is_instance = self.is_instance_method();
        let has_this_ops = self.has_this_ops();
        let is_ctor_wrapper = self
            .img
            .member_name(self.func.findex)
            .map_or(false, |s| str_of(self.code, s) == "__constructor__");
        let has_this = is_instance || has_this_ops || is_ctor_wrapper;
        let mut has_dynamic_receiver = false;
        if self.has_debug_assigns() {
            let assigns = self.func.assigns.as_ref().unwrap();
            for (ai, (name_ref, _)) in assigns.iter().enumerate() {
                let val = self.assign_pos(ai) - 1;
                if val < 0 {
                    continue;
                }
                let Some(op) = self.ops.get(val as usize) else { continue };
                let Some(reg) = op_dst(op) else { continue };
                if reg as usize >= n {
                    continue;
                }
                let name = self.source_name(str_of(self.code, *name_ref));
                if self.is_staging_register(&name, reg, val as usize, &reg_assigns) {
                    continue;
                }
                if !reg_assigns[reg as usize].contains(&name) {
                    reg_assigns[reg as usize].push(name);
                }
            }
            let mut param_start = if has_this { 1u32 } else { 0 };
            let candidates = self.param_assigns(has_this);
            let mut param_count: Option<usize> = None;
            if let Some(fun) = self.code.types[self.func.t.0].get_type_fun() {
                param_count = Some(fun.args.len().saturating_sub(has_this as usize));
                let mut raw: Vec<&str> = candidates
                    .iter()
                    .map(|&i| str_of(self.code, assigns[i].0))
                    .collect();
                raw.sort_unstable();
                raw.dedup();
                if !has_this && self.takes_unnamed_receiver(raw.len()) {
                    param_start = 1;
                    param_count = Some(raw.len());
                    has_dynamic_receiver = !self.owner.ends_with("_Impl_");
                }
            }
            let mut seen_param_names: Vec<Box<str>> = Vec::new();
            let mut param_idx = 0u32;
            for &ai in &candidates {
                if param_count.map_or(false, |c| param_idx as usize >= c) {
                    break;
                }
                let name = self.source_name(str_of(self.code, assigns[ai].0));
                if seen_param_names.contains(&name) {
                    continue;
                }
                let reg = param_start + param_idx;
                if reg as usize >= n {
                    break;
                }
                if !reg_assigns[reg as usize].contains(&name) {
                    reg_assigns[reg as usize].push(name.clone());
                }
                self.names.first_assign[reg as usize] = Some(-1);
                seen_param_names.push(name);
                param_idx += 1;
            }
        }
        for i in 0..n {
            if matches!(self.code.types[self.func.regs[i].0], Type::Void)
                && !reg_assigns[i].iter().any(|s| &**s == "voidReg")
            {
                reg_assigns[i].push("voidReg".into());
            }
        }

        // A register used as an anonymous temporary before the first
        // debug-named assignment that names it keeps its `varN` name there.
        let mut first_def: Vec<Option<usize>> = vec![None; n];
        for (idx, op) in self.ops.iter().enumerate() {
            if let Some(d) = op_dst(op) {
                if let Some(slot) = first_def.get_mut(d as usize) {
                    if slot.is_none() {
                        *slot = Some(idx);
                    }
                }
            }
        }
        for i in 0..n {
            if reg_assigns[i].is_empty() {
                continue;
            }
            if let Some(named_op) = self.names.first_assign[i] {
                if named_op > 0 && first_def[i].map_or(false, |d| (d as i64) < named_op) {
                    continue;
                }
            }
            let mut name: Box<str> = reg_assigns[i][0].clone();
            if &*name == "this" && i != 0 {
                name = "this_".into();
            }
            self.ir.locals[self.cur[i].0 as usize].name = name;
        }

        // The same debug name on several registers.
        let mut groups: Vec<(Box<str>, Vec<u32>)> = Vec::new();
        {
            let mut index: HashMap<Box<str>, usize> = HashMap::new();
            for i in 0..n {
                let name = self.ir.locals[self.cur[i].0 as usize].name.clone();
                match index.get(&name) {
                    Some(&g) => groups[g].1.push(i as u32),
                    None => {
                        index.insert(name.clone(), groups.len());
                        groups.push((name, vec![i as u32]));
                    }
                }
            }
        }
        let first_key = |s: &Self, r: u32| s.names.first_assign[r as usize].unwrap_or(i64::MAX);
        for (name, mut regs) in groups {
            if regs.len() <= 1 {
                continue;
            }
            let mut ordered = regs.clone();
            ordered.sort_by_key(|&r| first_key(self, r));
            let mut split = 0;
            for k in 1..ordered.len() {
                let r = ordered[k];
                let start = self.names.first_assign[r as usize];
                if let Some(start) = start {
                    if start > 0 && ordered[..k].iter().any(|&e| self.captured_before(e, start as u32, 0)) {
                        split += 1;
                        let new_name: Box<str> = format!("{name}{split}").into();
                        self.ir.locals[self.cur[r as usize].0 as usize].name = new_name.clone();
                        for assigned in self.names.op_assigns.values_mut() {
                            for (rr, nn) in assigned.iter_mut() {
                                if *rr == r && **nn == *name {
                                    *nn = new_name.clone();
                                }
                            }
                        }
                        regs.retain(|&x| x != r);
                    }
                }
            }
            if regs.len() <= 1 {
                continue;
            }
            let mut typed: Vec<(usize, Vec<u32>)> = Vec::new();
            for &r in &regs {
                let t = self.func.regs[r as usize].0;
                match typed.iter_mut().find(|(k, _)| *k == t) {
                    Some((_, l)) => l.push(r),
                    None => typed.push((t, vec![r])),
                }
            }
            let reuse = {
                let mut any = false;
                for &r in &regs {
                    if self.has_untracked_reuse(r) {
                        any = true;
                        break;
                    }
                }
                any
            };
            let mut ordered = regs.clone();
            ordered.sort_by_key(|&r| first_key(self, r));
            if typed.len() <= 1 && !reuse {
                let param_regs: Vec<u32> = ordered
                    .iter()
                    .copied()
                    .filter(|&r| self.names.first_assign[r as usize] == Some(-1))
                    .collect();
                if let Some(&p0) = param_regs.first() {
                    let mut suffix = 1;
                    for &r in &ordered {
                        if r == p0 {
                            continue;
                        }
                        self.ir.locals[self.cur[r as usize].0 as usize].name = format!("{name}{suffix}").into();
                        suffix += 1;
                    }
                    continue;
                }
                let mut suffix = 1;
                for k in 1..ordered.len() {
                    let r = ordered[k];
                    if let Some(start) = self.names.first_assign[r as usize] {
                        if ordered[..k].iter().any(|&e| self.read_after(e, start)) {
                            self.ir.locals[self.cur[r as usize].0 as usize].name =
                                format!("{name}{suffix}").into();
                            suffix += 1;
                        }
                    }
                }
                continue;
            }
            let first_type = self.func.regs[ordered[0] as usize].0;
            let mut suffix = 1;
            for &r in &ordered[1..] {
                if self.func.regs[r as usize].0 != first_type {
                    self.ir.locals[self.cur[r as usize].0 as usize].name = format!("{name}{suffix}").into();
                    suffix += 1;
                }
            }
        }

        if !has_this && !has_dynamic_receiver {
            if let Some(fun) = self.code.types[self.func.t.0].get_type_fun() {
                if !fun.args.is_empty()
                    && !self.owner.contains('$')
                    && !self.owner.ends_with("_Impl_")
                {
                    has_dynamic_receiver = self.first_arg_is_owner(fun.args[0]);
                }
            }
        }
        if n > 0 {
            let l0 = &mut self.ir.locals[self.cur[0].0 as usize];
            if &*l0.name == "var0" && (has_this || has_dynamic_receiver) {
                l0.name = "this".into();
            }
        }
        self.names.used = self.ir.locals.iter().map(|l| l.name.clone()).collect();
    }

    // ---- local creation / splitting -------------------------------------

    /// Allocate a fresh local for `reg` (no register-current update).
    pub(super) fn new_local(&mut self, reg: u32, name: Box<str>, defining_op: Option<u32>) -> LocalId {
        let version = self.versions[reg as usize];
        self.versions[reg as usize] += 1;
        self.names.used.insert(name.clone());
        self.ir.push_local(Local {
            name,
            debug_name: None,
            reg,
            version,
            ty: self.func.regs[reg as usize],
            defining_op,
            flags: LocalFlags::default(),
            array_elem: None,
            native_elem: None,
        })
    }

    /// A name `base` (or `base` + a number) no local has used, nor another
    /// register's anonymous name.
    pub(super) fn fresh_name(&mut self, base: &str, reg: u32) -> String {
        self.refresh_owners();
        let mut name = base.to_string();
        if self.names.used.contains(&*name) || self.anonymous_name_taken(&name, reg) {
            let mut suffix = self.names.suffix_hint.get(base).copied().unwrap_or(1);
            loop {
                name = format!("{base}{suffix}");
                suffix += 1;
                if !self.names.used.contains(&*name) && !self.anonymous_name_taken(&name, reg) {
                    break;
                }
            }
            self.names.suffix_hint.insert(base.into(), suffix);
        }
        name
    }

    pub(super) fn refresh_owners(&mut self) {
        for i in self.names.owners_seen..self.ir.locals.len() {
            let l = &self.ir.locals[i];
            if anon_number(&l.name).is_some() {
                let list = self.names.owners.entry(l.name.clone()).or_default();
                if !list.contains(&l.reg) {
                    list.push(l.reg);
                }
            }
        }
        self.names.owners_seen = self.ir.locals.len();
    }

    /// Whether `name` is an anonymous name (`var91`) that belongs to another
    /// register. Call [`Self::refresh_owners`] first.
    pub(super) fn anonymous_name_taken(&self, name: &str, reg: u32) -> bool {
        let Some(number) = anon_number(name) else {
            return false;
        };
        if let Some(number) = number {
            if number != reg as u64
                && (number < self.nregs as u64
                    || (number <= u32::MAX as u64 && self.names.web_numbers.contains(&(number as u32))))
            {
                return true;
            }
        }
        self.names
            .owners
            .get(name)
            .map_or(false, |regs| regs.iter().any(|&r| r != reg))
    }

    /// Split `reg` into a new local named `name` (made unique), making it the
    /// register's current local.
    pub(super) fn split_local(
        &mut self,
        reg: u32,
        name: &str,
        defining_op: Option<u32>,
        avoid_same_reg: bool,
        fresh: bool,
    ) -> LocalId {
        self.refresh_owners();
        let reg_type = self.func.regs[reg as usize];
        let mut included: Vec<LocalId> = Vec::new();
        for i in 0..self.nregs as u32 {
            if i == reg {
                continue;
            }
            let l = self.cur[i as usize];
            if self.ir.locals[l.0 as usize].ty != reg_type || self.has_untracked_reuse(i) {
                included.push(l);
            }
        }
        if avoid_same_reg {
            included.push(self.cur[reg as usize]);
        }
        let mut extra_names: Vec<Box<str>> = Vec::new();
        if fresh {
            for l in &self.ir.locals {
                if l.reg == reg {
                    extra_names.push(l.name.clone());
                }
            }
        }
        if let Some(op) = defining_op {
            for i in 0..self.nregs as u32 {
                if i == reg {
                    continue;
                }
                if &*self.ir.locals[self.cur[i as usize].0 as usize].name == name
                    && (self.read_after(i, op as i64) || self.captured_before(i, op, 0))
                {
                    extra_names.push(name.into());
                }
            }
        }
        let taken = |s: &Self, cand: &str| {
            included.iter().any(|l| &*s.ir.locals[l.0 as usize].name == cand)
                || extra_names.iter().any(|n| &**n == cand)
                || s.anonymous_name_taken(cand, reg)
        };
        let mut cand: String = name.to_string();
        let mut suffix = 1;
        if taken(self, &cand) {
            suffix = self.names.suffix_hint.get(name).copied().unwrap_or(1);
            loop {
                cand = format!("{name}{suffix}");
                suffix += 1;
                if !taken(self, &cand) {
                    break;
                }
            }
            self.names.suffix_hint.insert(name.into(), suffix);
        }
        let id = self.new_local(reg, cand.into(), defining_op);
        self.ir.locals[id.0 as usize].debug_name = Some(name.into());
        self.cur[reg as usize] = id;
        self.cache.clear();
        id
    }

    // ---- check_assign ----------------------------------------------------

    /// Split locals at op `idx` where the debug info or the register's reuse
    /// requires it. Only the register the op writes can change.
    pub(super) fn check_assign(&mut self, idx: usize) {
        if self.enter_web(idx) {
            return;
        }
        let op = &self.ops[idx];
        let mut new_reg: Option<u32> = None;
        let mut prior_name: Option<Box<str>> = None;
        if let Opcode::New { dst } = op {
            new_reg = Some(dst.0);
            prior_name = Some(self.ir.locals[self.cur[dst.0 as usize].0 as usize].name.clone());
        }
        self.check_assign_inner(idx);
        if let Some(r) = new_reg {
            let name = self.ir.locals[self.cur[r as usize].0 as usize].name.clone();
            if self.new_defined.get(r as usize) && Some(&name) == prior_name.as_ref() {
                self.split_local(r, &name, Some(idx as u32), true, false);
            }
            self.new_defined.set(r as usize);
        }
    }

    fn check_assign_inner(&mut self, idx: usize) {
        let op_idx = idx as u32;
        if let Some(list) = self.names.op_assigns.get(&op_idx) {
            let list = list.clone();
            for (reg, name) in list {
                let current = self.cur[reg as usize];
                let (cur_name, cur_debug, cur_def) = {
                    let l = &self.ir.locals[current.0 as usize];
                    (l.name.clone(), l.debug_name.clone(), l.defining_op)
                };
                if self.captured_before(reg, op_idx, cur_def.unwrap_or(0)) {
                    self.split_local(reg, &name, Some(op_idx), true, true);
                } else if cur_name != name && cur_debug.as_deref() != Some(&*name) {
                    self.split_local(reg, &name, Some(op_idx), false, false);
                }
            }
            return;
        }
        let op = &self.ops[idx];
        let Some(reg) = op_dst(op) else { return };
        if matches!(op, Opcode::Setref { .. }) {
            return;
        }
        let current = self.cur[reg as usize];
        let default_name = format!("var{reg}");
        if *self.ir.locals[current.0 as usize].name != *default_name
            && !self.is_continuation_write(op)
            && !self.is_copy_back(idx)
        {
            self.split_local(reg, &default_name, Some(op_idx), false, false);
        }
    }

    // ---- webs ------------------------------------------------------------

    /// Switch the register op `idx` writes to its web's local.
    fn enter_web(&mut self, idx: usize) -> bool {
        let Some(&web) = self.names.web_of_def.get(&(idx as u32)) else {
            return false;
        };
        let reg = op_write(&self.ops[idx]).expect("web definitions write a register");
        let local = match self.names.web_locals.get(&web) {
            Some(&l) => l,
            None => {
                let number = self.names.web_names[&web];
                let current = self.cur[reg as usize];
                let l = &self.ir.locals[current.0 as usize];
                let local = if number == reg && l.defining_op.is_none() && *l.name == *format!("var{reg}") {
                    self.ir.locals[current.0 as usize].defining_op = Some(idx as u32);
                    current
                } else {
                    self.new_local(reg, format!("var{number}").into(), Some(idx as u32))
                };
                self.ir.set_local_web(local, web_key(web));
                self.names.web_locals.insert(web, local);
                local
            }
        };
        self.cur[reg as usize] = local;
        true
    }

    /// Split each compiler temporary's register into webs (see crashlink's
    /// `_build_webs`).
    pub(super) fn build_webs(&mut self) {
        let ops = self.ops;
        let n = self.nregs;
        if ops.is_empty() || self.cfg.entry().is_none() {
            return;
        }
        let nargs = self
            .code
            .types[self.func.t.0]
            .get_type_fun()
            .map_or(0, |f| f.args.len());
        let mut eligible = Bits::new(n);
        for r in nargs..n {
            if !matches!(self.code.types[self.func.regs[r].0], Type::Void) {
                eligible.set(r);
            }
        }
        let mut named_regs: Vec<bool> = (0..n)
            .map(|r| eligible.get(r) && self.names.user_reg[r])
            .collect();
        let is_call = |op: &Opcode| {
            matches!(
                op,
                Opcode::Call0 { .. }
                    | Opcode::Call1 { .. }
                    | Opcode::Call2 { .. }
                    | Opcode::Call3 { .. }
                    | Opcode::Call4 { .. }
                    | Opcode::CallN { .. }
            )
        };
        let mut readers: Vec<Vec<u32>> = vec![Vec::new(); n];
        for (i, op) in ops.iter().enumerate() {
            op_reads(op, false, |r| {
                if let Some(l) = readers.get_mut(r as usize) {
                    l.push(i as u32);
                }
            });
        }
        let out_param = |i: usize| {
            let Some(refreg) = op_dst(&ops[i]) else { return false };
            readers[refreg as usize].iter().all(|&k| {
                let k = k as usize;
                k > 0
                    && is_call(&ops[k])
                    && matches!(&ops[k - 1], Opcode::Ref { .. })
                    && op_write(&ops[k - 1]) == Some(refreg)
            })
        };
        let mut handlers: Vec<(usize, Vec<u32>)> = Vec::new();
        for (i, op) in ops.iter().enumerate() {
            match op {
                Opcode::Ref { src, .. } => {
                    if !out_param(i) {
                        eligible.clear(src.0 as usize);
                    }
                }
                Opcode::Trap { exc, offset } => {
                    eligible.clear(exc.0 as usize);
                    let handler = (i as i64 + *offset as i64 + 1).max(0) as usize;
                    let mut written: Vec<u32> = Vec::new();
                    for k in (i + 1)..handler.min(ops.len()) {
                        if let Some(w) = op_write(&ops[k]) {
                            if !written.contains(&w) {
                                written.push(w);
                            }
                        }
                    }
                    handlers.push((handler, written));
                }
                _ => {}
            }
        }
        if eligible.0.iter().all(|&w| w == 0) {
            return;
        }

        let nodes = self.cfg.nodes();
        let nn = nodes.len();
        let words = eligible.0.len();
        // Liveness of eligible registers at each block entry.
        let mut uses = vec![0u64; nn * words];
        let mut defs = vec![0u64; nn * words];
        for (ni, node) in nodes.iter().enumerate() {
            let (u, d) = (ni * words, ni * words);
            for idx in node.ops() {
                let op = &ops[idx];
                op_reads(op, false, |r| {
                    let r = r as usize;
                    if r < n && eligible.get(r) && defs[d + r / 64] >> (r % 64) & 1 == 0 {
                        uses[u + r / 64] |= 1 << (r % 64);
                    }
                });
                if let Some(w) = op_write(op) {
                    let w = w as usize;
                    if w < n && eligible.get(w) {
                        defs[d + w / 64] |= 1 << (w % 64);
                    }
                }
            }
        }
        let mut live_in = uses.clone();
        let mut changed = true;
        while changed {
            changed = false;
            for ni in (0..nn).rev() {
                for w in 0..words {
                    let mut out = 0u64;
                    for e in nodes[ni].edges() {
                        out |= live_in[e.target.0 as usize * words + w];
                    }
                    let new = uses[ni * words + w] | (out & !defs[ni * words + w]);
                    if new != live_in[ni * words + w] {
                        live_in[ni * words + w] = new;
                        changed = true;
                    }
                }
            }
        }
        // A try body's writes that the handler can read keep one local.
        for (handler, written) in &handlers {
            let node = nodes.binary_search_by(|nd| nd.ops().start.cmp(handler)).ok();
            for &w in written {
                let w = w as usize;
                if w >= n {
                    continue;
                }
                let live = node.map_or(true, |ni| live_in[ni * words + w / 64] >> (w % 64) & 1 != 0);
                if live {
                    eligible.clear(w);
                }
            }
        }
        if eligible.0.iter().all(|&w| w == 0) {
            return;
        }
        for r in 0..n {
            if !eligible.get(r) {
                named_regs[r] = false;
            }
        }

        // Compact slot per eligible register so per-edge state merges iterate
        // the eligible set, not every register.
        let mut elig_pos = vec![usize::MAX; n];
        let mut elig_list: Vec<u32> = Vec::new();
        for r in 0..n {
            if eligible.get(r) {
                elig_pos[r] = elig_list.len();
                elig_list.push(r as u32);
            }
        }
        let e = elig_list.len();

        // Union-find over definition ids: op index >= 0, entry pseudo-defs
        // are encoded as `!r` for register `r` (so `NONE` stays `i64::MIN`).
        const NONE: i64 = i64::MIN;
        let entry = self.cfg.entry().unwrap();
        let mut state_in: Vec<Option<Vec<i64>>> = vec![None; nn];
        let mut init = vec![NONE; e];
        for (slot, &r) in elig_list.iter().enumerate() {
            init[slot] = !(r as i64);
        }
        let mut uf = UnionFind::new();
        for &r in &elig_list {
            uf.ensure(!(r as i64));
        }
        state_in[entry.0 as usize] = Some(init);
        let mut read_webs: Vec<i64> = Vec::new();
        let mut continued: Vec<(i64, Vec<i64>)> = Vec::new();
        let mut pending = vec![entry.0 as usize];
        while let Some(ni) = pending.pop() {
            let mut state = state_in[ni].clone().unwrap();
            for k in nodes[ni].ops() {
                let op = &ops[k];
                op_reads(op, false, |r| {
                    let r = r as usize;
                    if r < n {
                        let slot = elig_pos[r];
                        if slot != usize::MAX && state[slot] != NONE {
                            read_webs.push(state[slot]);
                        }
                    }
                });
                if let Some(w) = op_write(op) {
                    let w = w as usize;
                    if w < n {
                        let slot = elig_pos[w];
                        if slot != usize::MAX {
                            if named_regs[w] && state[slot] != NONE && self.is_continuation_write(op) {
                                match continued.iter_mut().find(|(i, _)| *i == k as i64) {
                                    Some((_, s)) => {
                                        if !s.contains(&state[slot]) {
                                            s.push(state[slot])
                                        }
                                    }
                                    None => continued.push((k as i64, vec![state[slot]])),
                                }
                            }
                            state[slot] = k as i64;
                            uf.find(k as i64);
                        }
                    }
                }
            }
            for edge in nodes[ni].edges() {
                let si = edge.target.0 as usize;
                match &mut state_in[si] {
                    None => {
                        state_in[si] = Some(state.clone());
                        pending.push(si);
                    }
                    Some(target) => {
                        let mut grew = false;
                        for slot in 0..e {
                            let holder = state[slot];
                            if holder == NONE {
                                continue;
                            }
                            if target[slot] == NONE {
                                target[slot] = holder;
                                grew = true;
                            } else {
                                let r = elig_list[slot] as usize;
                                if live_in[si * words + r / 64] >> (r % 64) & 1 != 0
                                    && uf.union(target[slot], holder)
                                {
                                    grew = true;
                                }
                            }
                        }
                        if grew {
                            pending.push(si);
                        }
                    }
                }
            }
        }

        let read_roots: HashSet<i64> = read_webs.iter().map(|&w| uf.find(w)).collect();
        let entry_read: HashSet<i64> = elig_list
            .iter()
            .map(|&r| uf.find(!(r as i64)))
            .filter(|w| read_roots.contains(w))
            .collect();
        for &r in &elig_list {
            let r = r as usize;
            if named_regs[r] && entry_read.contains(&uf.find(!(r as i64))) {
                named_regs[r] = false;
            }
        }
        let defs_idx: Vec<i64> = {
            let mut v: Vec<i64> = uf.keys().iter().copied().filter(|&i| i >= 0).collect();
            v.sort_unstable();
            v
        };
        let mut variable_webs: HashSet<i64> = HashSet::new();
        for &idx in &defs_idx {
            if let Some(r) = op_write(&ops[idx as usize]) {
                let r = r as usize;
                if r < n
                    && named_regs[r]
                    && self
                        .names
                        .op_assigns
                        .get(&(idx as u32))
                        .map_or(false, |l| l.iter().any(|(rr, _)| *rr as usize == r))
                {
                    variable_webs.insert(uf.find(idx));
                }
            }
        }
        let mut grew = true;
        while grew {
            grew = false;
            for (idx, sources) in &continued {
                if variable_webs.contains(&uf.find(*idx)) {
                    continue;
                }
                if let Some(&src) = sources.iter().find(|&&s| variable_webs.contains(&uf.find(s))) {
                    uf.union(*idx, src);
                    variable_webs = variable_webs.iter().map(|&w| uf.find(w)).collect();
                    variable_webs.insert(uf.find(*idx));
                    grew = true;
                }
            }
        }
        let mut next_name = n as u32;
        let mut named_first = vec![false; n];
        for &idx in &defs_idx {
            let Some(r) = op_write(&ops[idx as usize]) else { continue };
            let r = r as usize;
            if r >= n {
                continue;
            }
            let web = uf.find(idx);
            if self.names.user_reg[r] && (!named_regs[r] || variable_webs.contains(&web)) {
                continue;
            }
            self.names.web_of_def.insert(idx as u32, web);
            if self.names.web_names.contains_key(&web) {
                continue;
            }
            let entry_web = uf.find(!(r as i64));
            if web == entry_web || (!named_first[r] && !entry_read.contains(&entry_web)) {
                self.names.web_names.insert(web, r as u32);
                named_first[r] = true;
            } else {
                self.names.web_names.insert(web, next_name);
                next_name += 1;
            }
        }
        self.names.web_numbers = self.names.web_names.values().copied().collect();
        for &r in &elig_list {
            let r = r as usize;
            if self.names.user_reg[r] {
                continue;
            }
            let entry_web = uf.find(!(r as i64));
            if entry_read.contains(&entry_web) {
                let local = self.cur[r];
                self.names.web_locals.insert(entry_web, local);
                self.ir.set_local_web(local, web_key(entry_web));
            }
        }
    }
}

/// Union-find keeping the smaller id as representative.
struct UnionFind {
    parent: HashMap<i64, i64>,
    keys: Vec<i64>,
}

impl UnionFind {
    fn new() -> Self {
        Self {
            parent: HashMap::new(),
            keys: Vec::new(),
        }
    }

    /// Register `id` as its own root if unseen; never clobbers a parent link.
    fn ensure(&mut self, id: i64) {
        if !self.parent.contains_key(&id) {
            self.parent.insert(id, id);
            self.keys.push(id);
        }
    }

    /// All ids ever touched, in insertion order.
    fn keys(&self) -> &[i64] {
        &self.keys
    }

    fn find(&mut self, x: i64) -> i64 {
        self.ensure(x);
        let mut root = x;
        while self.parent[&root] != root {
            root = self.parent[&root];
        }
        let mut cur = x;
        while self.parent[&cur] != root {
            let next = self.parent[&cur];
            self.parent.insert(cur, root);
            cur = next;
        }
        root
    }

    fn union(&mut self, a: i64, b: i64) -> bool {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra == rb {
            return false;
        }
        self.parent.insert(ra.max(rb), ra.min(rb));
        true
    }
}
