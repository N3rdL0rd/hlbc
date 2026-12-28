//! Image-independent names for the things an opcode refers to. If a reference
//! has no stable name, the fallback carries its raw index and marks the namer
//! unstable so the enclosing function is not signed.

use std::borrow::Cow;
use std::collections::{hash_map::Entry, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use crate::lift::uses_defs;
use hlbc::index::{findex_fun, function_owner, type_kind_name};
use hlbc::opcodes::Opcode;
use hlbc::types::{FunPtr, Function, ObjField, ObjProto, Type, TypeObj};
use hlbc::{Bytecode, Resolve};

/// Kinds whose values are integers of some width, as opposed to floats, objects
/// or dynamic values, using crashlink's `Type.Kind` numbering.
pub const INT_KINDS: &[u8] = &[1, 2, 3, 4, 7];
pub const FLOAT_KINDS: &[u8] = &[5, 6];
pub const VOID_KIND: u8 = 0;

/// The `Type.Kind` tag for a [`Type`], matching crashlink's `TYPEDEFS` order.
pub fn kind_of_type(ty: &Type) -> u8 {
    match ty {
        Type::Void => 0,
        Type::UI8 => 1,
        Type::UI16 => 2,
        Type::I32 => 3,
        Type::I64 => 4,
        Type::F32 => 5,
        Type::F64 => 6,
        Type::Bool => 7,
        Type::Bytes => 8,
        Type::Dyn => 9,
        Type::Fun(_) => 10,
        Type::Obj(_) => 11,
        Type::Array => 12,
        Type::Type => 13,
        Type::Ref(_) => 14,
        Type::Virtual { .. } => 15,
        Type::DynObj => 16,
        Type::Abstract { .. } => 17,
        Type::Enum { .. } => 18,
        Type::Null(_) => 19,
        Type::Method(_) => 20,
        Type::Struct(_) => 21,
        Type::Packed(_) => 22,
    }
}

/// Whether a dotted name ends in the capture-context enum name the renderer
/// gives an anonymous closure's context (`__ClosureCtx_` plus its type index).
pub fn is_closure_ctx_name(name: &str) -> bool {
    let last = name.rsplit('.').next().unwrap_or(name).trim_start_matches('$');
    last.strip_prefix("__ClosureCtx_")
        .is_some_and(|digits| !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()))
}

fn destatic(name: &str) -> Cow<'_, str> {
    match name.rsplit_once('.') {
        Some((head, last)) if last.starts_with('$') => {
            Cow::Owned(format!("{head}.{}", last.trim_start_matches('$')))
        }
        _ => Cow::Borrowed(name.trim_start_matches('$')),
    }
}

fn public_spelling(name: &str) -> Option<Cow<'_, str>> {
    let (module, last) = name.rsplit_once('.')?;
    let (pkg, module) = module.rsplit_once('.').unwrap_or(("", module));
    if !module.starts_with('_') || module.len() == 1 {
        return None;
    }
    Some(if pkg.is_empty() {
        Cow::Borrowed(last)
    } else {
        Cow::Owned(format!("{pkg}.{last}"))
    })
}

#[derive(Default)]
struct TypeNames {
    acyclic: HashMap<usize, String>,
    roots: HashMap<usize, String>,
}

#[derive(Default)]
struct TypeWalk {
    active: HashMap<usize, usize>,
    labels: HashMap<usize, usize>,
    backrefs: usize,
}

#[derive(Clone)]
struct MethodTargets {
    base: Option<usize>,
    implementations: Arc<[usize]>,
}

struct SlotName<'a> {
    owner: &'a str,
    name: &'a str,
    occurrence: usize,
}

type SlotNames = Arc<HashMap<usize, String>>;
type SlotCache = RwLock<HashMap<usize, SlotNames>>;

fn qualified_slot(owner: &str, name: &str, occurrence: usize) -> String {
    format!("{owner}::{name}#{occurrence}")
}

/// Immutable image metadata and shared, context-independent query caches.
pub(crate) struct NameIndex {
    type_names: HashSet<String>,
    type_indices: HashMap<usize, usize>,
    children: HashMap<usize, Vec<usize>>,
    types: RwLock<TypeNames>,
    methods: RwLock<HashMap<(usize, i32), MethodTargets>>,
    fields: SlotCache,
    method_names: SlotCache,
    global_owners: HashMap<usize, Vec<usize>>,
    globals: OnceLock<HashMap<usize, Vec<String>>>,
}

impl NameIndex {
    pub(crate) fn new(code: &Bytecode) -> Self {
        let mut type_names = HashSet::new();
        let mut private = HashMap::<String, String>::new();
        let mut type_indices = HashMap::new();
        let mut children: HashMap<usize, Vec<usize>> = HashMap::new();
        let mut global_owners: HashMap<usize, Vec<usize>> = HashMap::new();
        for (i, ty) in code.types.iter().enumerate() {
            let global = match ty {
                Type::Obj(obj) | Type::Struct(obj) => obj.global.0,
                Type::Enum { global, .. } => global.0,
                _ => 0,
            };
            if global != 0 && global <= code.globals.len() {
                global_owners.entry(global - 1).or_default().push(i);
            }
            let name = match ty {
                Type::Obj(obj) | Type::Struct(obj) => {
                    type_indices.insert(ty as *const Type as usize, i);
                    if let Some(sup) = obj.super_ {
                        children.entry(sup.0).or_default().push(i);
                    }
                    obj.name
                }
                Type::Abstract { name } | Type::Enum { name, .. } => *name,
                Type::Virtual { .. } => {
                    type_indices.insert(ty as *const Type as usize, i);
                    continue;
                }
                _ => continue,
            };
            let Some(raw) = code.strings.get(name.0) else { continue };
            let name = destatic(raw.as_str());
            if let Some(public) = public_spelling(&name) {
                match private.entry(public.into_owned()) {
                    Entry::Vacant(entry) => { entry.insert(name.to_string()); }
                    Entry::Occupied(entry) if entry.get() != name.as_ref() => {
                        type_names.insert(entry.key().clone());
                    }
                    Entry::Occupied(_) => {}
                }
            }
            type_names.insert(name.into_owned());
        }
        Self {
            type_names,
            type_indices,
            children,
            types: RwLock::default(),
            methods: RwLock::default(),
            fields: RwLock::default(),
            method_names: RwLock::default(),
            global_owners,
            globals: OnceLock::new(),
        }
    }
}

/// Stable names for one bytecode image. Queries must use the same, unmodified
/// image used at construction. The digest callback signs unnamed functions.
pub struct Namer {
    pub unstable: AtomicBool,
    function_digest: Box<dyn Fn(&Function) -> String + Send + Sync>,
    index: Arc<NameIndex>,
}

impl Namer {
    pub fn new<F>(code: &Bytecode, function_digest: F) -> Self
    where
        F: Fn(&Function) -> String + Send + Sync + 'static,
    {
        Self::with_index(Arc::new(NameIndex::new(code)), function_digest)
    }

    pub(crate) fn with_index<F>(index: Arc<NameIndex>, function_digest: F) -> Self
    where
        F: Fn(&Function) -> String + Send + Sync + 'static,
    {
        Self { unstable: AtomicBool::new(false), function_digest: Box::new(function_digest), index }
    }

    /// Omit a private module segment only if its public spelling is unclaimed
    /// by a public type or by a private type from another module.
    pub fn canonical_type(&self, name: &str) -> String {
        self.canonical(name).into_owned()
    }

    fn canonical<'a>(&self, name: &'a str) -> Cow<'a, str> {
        match public_spelling(name) {
            Some(public) if !self.index.type_names.contains(destatic(&public).as_ref()) => public,
            _ => Cow::Borrowed(name),
        }
    }

    /// Name recursive types by their position in the current structural walk,
    /// never by their type-table index. Only acyclic names are reusable within
    /// a different root's walk; completed recursive subgraphs get local labels.
    pub fn type_index(&self, code: &Bytecode, index: usize) -> String {
        self.type_index_walk(code, index, &mut TypeWalk::default())
    }

    fn type_index_walk(&self, code: &Bytecode, index: usize, walk: &mut TypeWalk) -> String {
        let depth = walk.active.len();
        {
            let cache = self.index.types.read().unwrap();
            if let Some(text) = cache.acyclic.get(&index).or_else(|| {
                if depth == 0 { cache.roots.get(&index) } else { None }
            }) {
                return text.clone();
            }
        }
        if let Some(active) = walk.active.get(&index) {
            walk.backrefs += 1;
            return format!("rec^{}", depth - 1 - active);
        }
        if let Some(label) = walk.labels.get(&index) {
            walk.backrefs += 1;
            return format!("#{label}");
        }
        let before = walk.backrefs;
        walk.active.insert(index, depth);
        let text = self.describe_type(code, &code.types[index], |i| self.type_index_walk(code, i, walk));
        walk.active.remove(&index);
        if before == walk.backrefs {
            self.index.types.write().unwrap().acyclic.insert(index, text.clone());
        } else if depth == 0 {
            self.index.types.write().unwrap().roots.insert(index, text.clone());
        } else {
            let label = walk.labels.len();
            walk.labels.insert(index, label);
            return format!("#{label}={text}");
        }
        text
    }

    pub fn type_(&self, code: &Bytecode, ty: &Type) -> String {
        self.describe_type(code, ty, |i| self.type_index(code, i))
    }

    fn describe_type(&self, code: &Bytecode, ty: &Type, mut name_index: impl FnMut(usize) -> String) -> String {
        match ty {
            Type::Obj(obj) | Type::Struct(obj) => {
                format!("obj:{}", self.canonical(obj.name(code).as_str()))
            }
            Type::Enum { name, .. } if name.is_null() => "enum:__ClosureCtx".to_string(),
            Type::Enum { name, .. } => {
                let name = code.get(*name);
                if is_closure_ctx_name(name.as_str()) {
                    "enum:__ClosureCtx".to_string()
                } else {
                    format!("enum:{}", self.canonical(name.as_str()))
                }
            }
            Type::Abstract { name } => format!("abs:{}", self.canonical(code.get(*name).as_str())),
            Type::Fun(fun) | Type::Method(fun) => {
                let args: Vec<_> = fun.args.iter().map(|arg| name_index(arg.0)).collect();
                format!("fun({})->{}", args.join(","), name_index(fun.ret.0))
            }
            Type::Ref(inner) => format!("Ref({})", name_index(inner.0)),
            Type::Null(inner) => format!("Null({})", name_index(inner.0)),
            Type::Packed(inner) => format!("Packed({})", name_index(inner.0)),
            Type::Virtual { fields } => {
                // Assign recursive labels in name order, not field-table order.
                let mut fields: Vec<_> = fields.iter().map(|f| (code.strings[f.name.0].as_str(), f.t.0)).collect();
                fields.sort_by_key(|&(name, _)| name);
                // Duplicate names cannot identify a slot: retain their relative
                // order rather than sort by image-local type index.
                let items: Vec<_> = fields.into_iter().map(|(name, i)| format!("{name}:{}", name_index(i))).collect();
                format!("virt{{{}}}", items.join(","))
            }
            other => type_kind_name(other).to_string(),
        }
    }

    pub fn kind_of(&self, code: &Bytecode, index: usize) -> u8 {
        kind_of_type(&code.types[index])
    }

    /// A callee's qualified name, or its body digest for a lifted closure.
    pub fn function(&self, code: &Bytecode, findex: usize) -> Vec<String> {
        match findex_fun(code, findex) {
            None => {
                self.unstable.store(true, Ordering::Relaxed);
                vec!["fn?".to_string(), findex.to_string()]
            }
            Some(FunPtr::Native(n)) => vec!["native".to_string(), format!("{}.{}", n.lib(code), n.name(code))],
            Some(FunPtr::Fun(fun)) => {
                if let Some((owner, name, is_proto)) = function_owner(code, findex) {
                    if !name.rsplit('.').next().unwrap_or(name).starts_with("__anon_") {
                        let owner_name = self.canonical(code.strings[owner.name.0].as_str());
                        let mut proto_count = 0;
                        let mut proto_ordinal = 0;
                        for proto in &owner.protos {
                            if code.strings[proto.name.0].as_str() == name {
                                if proto.findex.0 == findex {
                                    proto_ordinal = proto_count;
                                }
                                proto_count += 1;
                            }
                        }
                        let mut binding_count = 0;
                        let mut binding_ordinal = 0;
                        if !owner.bindings.is_empty() {
                            let selected = if is_proto { None } else {
                                hlbc::index::image_index(code).field(findex).map(|(_, slot)| slot)
                            };
                            if let Some(fields) = object_fields(code, owner) {
                                for slot in owner.bindings.keys() {
                                    if fields.get(slot.0).is_some_and(|f| code.strings[f.name.0].as_str() == name) {
                                        binding_count += 1;
                                        if selected.is_some_and(|s| slot.0 < s) {
                                            binding_ordinal += 1;
                                        }
                                    }
                                }
                            }
                        }
                        let qualified = if proto_count + binding_count > 1 {
                            let (kind, ordinal) = if is_proto { ("proto", proto_ordinal) } else { ("binding", binding_ordinal) };
                            qualified_slot(&format!("{owner_name}:{kind}"), name, ordinal)
                        } else {
                            format!("{owner_name}.{name}")
                        };
                        return vec!["fn".to_string(), qualified];
                    }
                }
                vec!["anon".to_string(), (self.function_digest)(fun)]
            }
        }
    }

    /// The function run by a method call when the slot cannot be overridden.
    pub fn devirtualise(&self, code: &Bytecode, obj_type: &Type, field: i32) -> Option<Vec<String>> {
        let targets = self.method_targets(code, obj_type, field)?;
        let base = targets.base?;
        if targets.implementations.as_ref() != [base] {
            return None;
        }
        Some(self.function(code, base))
    }

    /// Every implementation of the vtable slot on this receiver or its subclasses.
    pub fn method_impls(&self, code: &Bytecode, obj_type: &Type, field: i32) -> Vec<usize> {
        self.method_targets(code, obj_type, field)
            .map_or_else(Vec::new, |targets| targets.implementations.to_vec())
    }

    fn method_targets(&self, code: &Bytecode, obj_type: &Type, field: i32) -> Option<MethodTargets> {
        if field < 0 { return None; }
        let &root = self.index.type_indices.get(&(obj_type as *const Type as usize))?;
        let key = (root, field);
        if let Some(targets) = self.index.methods.read().unwrap().get(&key) {
            return Some(targets.clone());
        }
        let base = method_proto(code, obj_type.as_obj()?, field).map(|proto| proto.findex.0);
        let mut out = Vec::new();
        let mut seen_functions = HashSet::new();
        if let Some(base) = base {
            out.push(base);
            seen_functions.insert(base);
        }
        let mut seen_types = HashSet::new();
        let mut stack = vec![root];
        while let Some(ti) = stack.pop() {
            if !seen_types.insert(ti) { continue; }
            let obj = code.types[ti].as_obj().expect("indexed object type");
            // The inherited root target is the only one not necessarily
            // declared in this subtree. Visit local overrides by slot.
            for proto in obj.protos.iter().filter(|p| p.pindex == field) {
                if seen_functions.insert(proto.findex.0) { out.push(proto.findex.0); }
            }
            stack.extend(self.index.children.get(&ti).into_iter().flatten().copied());
        }
        let targets = MethodTargets { base, implementations: out.into() };
        self.index.methods.write().unwrap().insert(key, targets.clone());
        Some(targets)
    }

    fn disambiguate(&self, slots: HashMap<usize, SlotName<'_>>) -> SlotNames {
        let mut counts = HashMap::<&str, usize>::new();
        for slot in slots.values() {
            *counts.entry(slot.name).or_default() += 1;
        }
        Arc::new(slots.into_iter().map(|(i, slot)| {
            let name = if counts[slot.name] > 1 {
                qualified_slot(&self.canonical(slot.owner), slot.name, slot.occurrence)
            } else {
                slot.name.to_string()
            };
            (i, name)
        }).collect())
    }

    fn slot_names(&self, code: &Bytecode, ty: &Type, methods: bool) -> Option<SlotNames> {
        let cache = if methods { &self.index.method_names } else { &self.index.fields };
        let index = self.index.type_indices.get(&(ty as *const Type as usize)).copied();
        if let Some(cached) = index.and_then(|i| cache.read().unwrap().get(&i).cloned()) {
            return Some(cached);
        }
        let mut slots = HashMap::new();
        match ty {
            Type::Obj(obj) | Type::Struct(obj) if methods => {
                for obj in hierarchy(code, obj)? {
                    let owner = code.strings.get(obj.name.0)?.as_str();
                    let mut local = HashMap::<&str, usize>::new();
                    for p in obj.protos.iter().filter(|p| p.pindex >= 0) {
                        let name = code.strings.get(p.name.0)?.as_str();
                        let occurrence = local.entry(name).or_default();
                        slots.entry(p.pindex as usize).or_insert(SlotName { owner, name, occurrence: *occurrence });
                        *occurrence += 1;
                    }
                }
            }
            Type::Obj(obj) | Type::Struct(obj) => {
                for obj in hierarchy(code, obj)?.into_iter().rev() {
                    let owner = code.strings.get(obj.name.0)?.as_str();
                    append_fields(code, owner, declared_fields(obj), &mut slots)?;
                }
            }
            Type::Virtual { fields } if !methods => append_fields(code, "virtual", fields, &mut slots)?,
            _ => return None,
        }
        let names = self.disambiguate(slots);
        if let Some(i) = index {
            cache.write().unwrap().insert(i, names.clone());
        }
        Some(names)
    }

    /// The name addressed by a method operand (a vtable slot, not a data field).
    pub fn method(&self, code: &Bytecode, obj_type: &Type, field: i32) -> String {
        if let Ok(slot) = usize::try_from(field) {
            let methods = !matches!(obj_type, Type::Virtual { .. });
            if let Some(name) = self.slot_names(code, obj_type, methods).and_then(|names| names.get(&slot).cloned()) {
                return name;
            }
        }
        self.unstable.store(true, Ordering::Relaxed);
        format!("field{field}")
    }

    /// The name addressed by a flattened data field operand.
    pub fn field(&self, code: &Bytecode, obj_type: &Type, field: usize) -> String {
        self.slot_names(code, obj_type, false)
            .and_then(|names| names.get(&field).cloned())
            .unwrap_or_else(|| {
                self.unstable.store(true, Ordering::Relaxed);
                format!("field{field}")
            })
    }

    /// The entry point and its leading opcodes, which always run once and in order.
    /// Haxe 4.3 follows type registration with an early return, so later branches do
    /// not matter unless one jumps back into the leading opcodes.
    fn startup<'a>(&self, code: &'a Bytecode) -> Option<(&'a Function, &'a [Opcode])> {
        use Opcode::*;
        let Some(FunPtr::Fun(entry)) = findex_fun(code, code.entrypoint.0) else { return None };
        let jump = |op: &Opcode| match op {
            JTrue { offset, .. } | JFalse { offset, .. } | JNull { offset, .. } | JNotNull { offset, .. } |
            JSLt { offset, .. } | JSGte { offset, .. } | JSGt { offset, .. } | JSLte { offset, .. } |
            JULt { offset, .. } | JUGte { offset, .. } | JNotLt { offset, .. } | JNotGte { offset, .. } |
            JEq { offset, .. } | JNotEq { offset, .. } | JAlways { offset } | Trap { offset, .. } => Some(*offset),
            _ => None,
        };
        let ops = &entry.ops;
        let end = ops.iter().position(|op| jump(op).is_some() || matches!(op, Switch { .. })).unwrap_or(ops.len());
        let returns = ops.iter().enumerate()
            .any(|(i, op)| jump(op).is_some_and(|offset| i as i64 + 1 + i64::from(offset) < end as i64));
        (!returns).then_some((entry, &ops[..end]))
    }

    /// Class objects no type points at, named by the startup call that registers
    /// them. An interface has no holder type for its class object, and neither has
    /// a core type such as Float.
    fn class_globals(&self, code: &Bytecode) -> HashMap<usize, Vec<String>> {
        enum Value { Type(String), Bytes(String), New(Vec<String>), Class(Vec<String>) }
        let mut result = HashMap::new();
        let Some((entry, ops)) = self.startup(code) else { return result };
        let aliased: HashSet<u32> = entry.ops.iter().filter_map(|op| match op {
            Opcode::Ref { src, .. } => Some(src.0),
            _ => None,
        }).collect();
        let calls = |fun: usize, name: &str| function_owner(code, fun)
            .is_some_and(|(owner, method, _)| method == name && owner.name(code).as_str() == "$Type");
        let reg_type = |reg: u32| entry.regs.get(reg as usize).copied();
        let mut known = HashMap::<u32, Value>::new();
        let mut stored = HashMap::<u32, Vec<usize>>::new();
        for op in ops {
            let mut value = None;
            match op {
                Opcode::Type { ty, .. } => value = Some(Value::Type(self.type_index(code, ty.0))),
                Opcode::String { ptr, .. } => {
                    value = code.strings.get(ptr.0).map(|s| Value::Bytes(s.to_string()));
                }
                Opcode::New { dst } => {
                    value = reg_type(dst.0).map(|t| Value::New(vec![self.type_index(code, t.0)]));
                }
                Opcode::Mov { src, .. } | Opcode::SafeCast { src, .. } => {
                    if let Some(Value::Class(token)) = known.get(&src.0) {
                        value = Some(Value::Class(token.clone()));
                    }
                }
                Opcode::Call3 { fun, arg0, arg1, arg2, .. } if calls(fun.0, "initClass") => {
                    if let (Some(Value::Type(class)), Some(Value::Type(instance)), Some(Value::Bytes(name))) =
                        (known.get(&arg0.0), known.get(&arg1.0), known.get(&arg2.0))
                    {
                        value = Some(Value::Class(vec!["class".into(), class.clone(), instance.clone(), name.clone()]));
                    }
                }
                Opcode::SetField { obj, field, src } => {
                    let names = reg_type(obj.0).and_then(|t| code.types.get(t.0))
                        .filter(|ty| ty.as_obj().is_some())
                        .and_then(|ty| self.slot_names(code, ty, false));
                    if names.is_some_and(|n| n.get(&field.0).is_some_and(|s| s == "__type__")) {
                        let described = match known.get(&src.0) {
                            Some(Value::Type(ty)) => Some(ty.clone()),
                            _ => None,
                        };
                        if let Some(Value::New(token)) = known.get_mut(&obj.0) {
                            token.truncate(1);
                            // An unknown type leaves the object without an identity.
                            match described {
                                Some(ty) => token.push(ty),
                                None => token.clear(),
                            }
                        }
                    }
                }
                Opcode::SetGlobal { global, src } => match known.get(&src.0) {
                    Some(Value::Class(token)) => { result.insert(global.0, token.clone()); }
                    Some(Value::New(_)) => stored.entry(src.0).or_default().push(global.0),
                    _ => {}
                },
                Opcode::Call2 { fun, arg0, arg1, .. } if calls(fun.0, "register") => {
                    if let (Some(Value::Bytes(name)), Some(Value::New(token))) = (known.get(&arg0.0), known.get(&arg1.0)) {
                        if let [class, described] = token.as_slice() {
                            for global in stored.get(&arg1.0).into_iter().flatten() {
                                result.insert(*global, vec!["coretype".into(), class.clone(), described.clone(), name.clone()]);
                            }
                        }
                    }
                }
                _ => {}
            }
            for reg in uses_defs(op).1 {
                known.remove(&reg);
                stored.remove(&reg);
                if let Some(value) = value.take().filter(|_| !aliased.contains(&reg)) {
                    known.insert(reg, value);
                }
            }
        }
        result
    }

    /// Recover only straight-line startup writes. The compiler assigns enum
    /// globals in first-use order, not in constructor order.
    fn enum_globals(&self, code: &Bytecode) -> HashMap<usize, Vec<String>> {
        use Opcode::*;
        let mut result = HashMap::new();
        let Some((entry, ops)) = self.startup(code) else { return result };
        for (i, header) in ops.windows(4).enumerate() {
            let [Type { dst: a, .. }, Type { dst: b, ty },
                 Call2 { dst, fun, arg0, arg1 }, Field { dst: array, obj, field }] = header else { continue };
            if a == b || a != arg0 || b != arg1 || obj != dst { continue; }
            let Some(hlbc::Type::Enum { constructs, .. }) = code.types.get(ty.0) else { continue };
            let Some((owner, "initEnum", _)) = function_owner(code, fun.0) else { continue };
            if owner.name(code).as_str() != "$Type" { continue; }
            let Some(class) = entry.regs.get(obj.0 as usize).and_then(|t| code.types.get(t.0)) else { continue };
            let Some(names) = self.slot_names(code, class, false) else { continue };
            if class.as_obj().is_none() || names.get(&field.0).map(std::string::String::as_str) != Some("__evalues__") { continue; }
            let desc = self.type_index(code, ty.0);
            if desc == "enum:__ClosureCtx" { continue; }
            for group in ops[i + 4..].chunks_exact(4) {
                let [Int { dst: index, ptr }, GetArray { dst: value, array: source, index: key },
                     SafeCast { dst: cast, src }, SetGlobal { global, src: stored }] = group else { break };
                if array != source || array == index || index != key || value != src || cast != stored
                    || entry.regs.get(cast.0 as usize) != Some(ty) || code.globals.get(global.0) != Some(ty) { break; }
                let Some(&tag) = code.ints.get(ptr.0) else { break };
                let Some(ctor) = constructs.get(tag as usize) else { break };
                if ctor.params.is_empty() {
                    result.insert(global.0, vec!["enum".into(), desc.clone(), tag.to_string(), ctor.name(code).to_string()]);
                }
                if array == value || array == cast { break; }
            }
        }
        result
    }

    fn global_names(&self, code: &Bytecode) -> HashMap<usize, Vec<String>> {
        let mut constants = HashMap::new();
        for constant in code.constants.as_deref().unwrap_or_default() {
            constants.entry(constant.global.0).and_modify(|c| *c = None).or_insert(Some(constant));
        }
        let mut startup = self.enum_globals(code);
        startup.extend(self.class_globals(code));
        let mut writes = HashMap::new();
        for op in code.functions.iter().flat_map(|f| &f.ops) {
            if let Opcode::SetGlobal { global, .. } = op {
                *writes.entry(global.0).or_insert(0usize) += 1;
            }
        }
        let mut candidates = HashMap::new();
        for (index, ty) in code.globals.iter().enumerate() {
            let mut owners: Vec<_> = self.index.global_owners.get(&index).into_iter().flatten()
                .map(|&i| self.type_index(code, i)).filter(|s| s != "enum:__ClosureCtx").collect();
            owners.sort_unstable();
            let Some(ty_def) = code.types.get(ty.0) else { continue };
            let token = match constants.get(&index) {
                Some(Some(constant)) => {
                    let Some(items) = self.constant_items(code, ty_def, &constant.fields) else { continue };
                    if let Some(text) = string_literal(code, ty_def, &items) {
                        vec!["str".to_string(), text.to_string()]
                    } else {
                        let mut items = items;
                        items.sort_unstable();
                        let mut token = vec!["const".to_string(), self.type_index(code, ty.0), format!("{items:?}")];
                        token.append(&mut owners);
                        token
                    }
                }
                None if owners.is_empty() && writes.get(&index) == Some(&1) => {
                    let Some(token) = startup.remove(&index) else { continue };
                    token
                }
                None if !owners.is_empty() => {
                    let mut token = vec!["global".to_string(), self.type_index(code, ty.0)];
                    token.append(&mut owners);
                    token
                }
                _ => continue,
            };
            // Equal initial contents need not mean the same mutable cell.
            candidates.entry(token).and_modify(|g| *g = None).or_insert(Some(index));
        }
        candidates.into_iter().filter_map(|(token, index)| {
            let i = index?;
            if token[0] == "str" && writes.contains_key(&i) { return None; }
            Some((i, token))
        }).collect()
    }

    fn constant_items(
        &self, code: &Bytecode, ty: &Type, indices: &[usize],
    ) -> Option<Vec<(String, &'static str, String)>> {
        let fields = object_fields(code, ty.as_obj()?)?;
        if fields.len() != indices.len() { return None; }
        let slots = self.slot_names(code, ty, false)?;
        fields.iter().zip(indices).enumerate().map(|(slot, (field, &index))| {
            let ty = code.types.get(field.t.0)?;
            let value = match ty {
                Type::I32 | Type::UI8 | Type::UI16 | Type::I64 => code.ints.get(index)?.to_string(),
                Type::F32 | Type::F64 => format!("{:016x}", code.floats.get(index)?.to_bits()),
                Type::Bytes => code.strings.get(index)?.to_string(),
                _ => return None,
            };
            Some((slots.get(&slot)?.clone(), type_kind_name(ty), value))
        }).collect()
    }

    /// Name a global by its unique holder or a supported constant initializer.
    pub fn global_(&self, code: &Bytecode, gindex: usize) -> Vec<String> {
        if let Some(token) = self.index.globals.get_or_init(|| self.global_names(code)).get(&gindex) {
            return token.clone();
        }
        self.unstable.store(true, Ordering::Relaxed);
        let desc = code.globals.get(gindex)
            .filter(|ty| ty.0 < code.types.len())
            .map_or_else(|| "?".to_string(), |ty| self.type_index(code, ty.0));
        vec!["global?".to_string(), desc, gindex.to_string()]
    }
}

fn ancestors<'a>(code: &'a Bytecode, obj: &'a TypeObj) -> impl Iterator<Item = &'a TypeObj> {
    std::iter::successors(Some(obj), |obj| code.types.get(obj.super_?.0)?.as_obj())
        .take(code.types.len() + 1)
}

fn method_proto<'a>(code: &'a Bytecode, obj: &'a TypeObj, field: i32) -> Option<&'a ObjProto> {
    if field < 0 { return None; }
    ancestors(code, obj).find_map(|obj| obj.protos.iter().find(|p| p.pindex == field))
}

fn hierarchy<'a>(code: &'a Bytecode, mut obj: &'a TypeObj) -> Option<Vec<&'a TypeObj>> {
    let mut out = Vec::new();
    for _ in 0..=code.types.len() {
        out.push(obj);
        let Some(parent) = obj.super_ else { return Some(out) };
        obj = code.types.get(parent.0)?.as_obj()?;
    }
    None
}

fn declared_fields(obj: &TypeObj) -> &[ObjField] {
    if obj.own_fields.is_empty() && obj.super_.is_none() {
        &obj.fields
    } else {
        &obj.own_fields
    }
}

fn object_fields<'a>(code: &'a Bytecode, obj: &'a TypeObj) -> Option<Cow<'a, [ObjField]>> {
    if !obj.fields.is_empty() { return Some(Cow::Borrowed(&obj.fields)); }
    if obj.super_.is_none() { return Some(Cow::Borrowed(&obj.own_fields)); }
    // In-memory fixtures may not have run the loader's flattening pass.
    Some(Cow::Owned(hierarchy(code, obj)?.into_iter().rev()
        .flat_map(declared_fields).cloned().collect()))
}

fn append_fields<'a>(
    code: &'a Bytecode, owner: &'a str, fields: &[ObjField], slots: &mut HashMap<usize, SlotName<'a>>,
) -> Option<()> {
    let mut local = HashMap::<&str, usize>::new();
    for field in fields {
        let name = code.strings.get(field.name.0)?.as_str();
        let occurrence = local.entry(name).or_default();
        slots.insert(slots.len(), SlotName { owner, name, occurrence: *occurrence });
        *occurrence += 1;
    }
    Some(())
}

fn string_literal<'a>(code: &Bytecode, ty: &Type, items: &'a [(String, &str, String)]) -> Option<&'a str> {
    let [bytes, length] = items else { return None };
    if ty.as_obj()?.name(code).as_str() == "String"
        && bytes.0 == "bytes" && bytes.1 == "Bytes"
        && length.0 == "length" && length.1 == "I32"
        && length.2.parse::<usize>().ok()? == bytes.2.encode_utf16().count()
    {
        Some(&bytes.2)
    } else {
        None
    }
}

pub fn reg_kind(namer: &Namer, code: &Bytecode, func: &Function, reg: usize) -> u8 {
    namer.kind_of(code, func.regs[reg].0)
}

pub fn is_int_like(kind: u8) -> bool {
    INT_KINDS.contains(&kind)
}

pub fn is_float_like(kind: u8) -> bool {
    FLOAT_KINDS.contains(&kind)
}

/// The qualified name of a function, or `None` if it has no proto or binding.
pub fn optional_name(code: &Bytecode, func: &FunPtr<'_>) -> Option<String> {
    match func {
        FunPtr::Native(n) => Some(format!("{}.{}", n.lib(code), n.name(code))),
        FunPtr::Fun(f) => function_owner(code, f.findex.0)
            .map(|(owner, name, _)| format!("{}.{name}", owner.name(code))),
    }
}
