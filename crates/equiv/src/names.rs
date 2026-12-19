//! Image-independent names for the things an opcode refers to.
//!
//! Port of `crashlink.equivalence.names`. Two bytecode images number their types,
//! functions, globals and fields differently even when they come from the same
//! program. A signature can only be compared across images if every reference is
//! replaced by something that does not depend on the numbering: a name, or,
//! where a thing has no name, a description of what it is. Whenever no stable
//! description exists the name carries the raw index and is marked `unstable`;
//! such a signature is only ever equal to one from an image that numbers things
//! the same way, which keeps the comparison sound.

use std::collections::{HashMap, HashSet};

use hlbc::index::{
    const_str, findex_fun, full_func_name, proto_by_pindex, resolve_fields, type_kind_name,
};
use hlbc::types::{FunPtr, Function, Type};
use hlbc::{Bytecode, Resolve};

/// Kinds whose values are integers of some width, as opposed to floats, objects
/// or dynamic values. crashlink `Type.Kind` numbering: VOID=0, U8=1, U16=2,
/// I32=3, I64=4, F32=5, F64=6, BOOL=7, BYTES=8, DYN=9, FUN=10, OBJ=11, ARRAY=12,
/// TYPETYPE=13, REF=14, VIRTUAL=15, DYNOBJ=16, ABSTRACT=17, ENUM=18, NULL=19,
/// METHOD=20, STRUCT=21, PACKED=22.
pub const INT_KINDS: &[u8] = &[1, 2, 3, 4, 7]; // U8 U16 I32 I64 Bool
pub const FLOAT_KINDS: &[u8] = &[5, 6]; // F32 F64
pub const VOID_KIND: u8 = 0;

/// The `Type.Kind` tag for a [`Type`], matching crashlink's `TYPEDEFS` order.
/// crashlink stores the kind as a serialised int on `Type`; hlbc's `Type` enum
/// carries the same information in its variant, so we derive the tag here.
/// Note: `Type::Struct` shares crashlink's `Obj` definition class in the
/// TYPEDEFS list under kind 21 — we follow the enum's own numbering exactly as
/// `type_kind_name` does.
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
    let last = name.rsplit('.').next().unwrap_or(name);
    let last = last.trim_start_matches('$');
    let bytes = last.as_bytes();
    let prefix = b"__ClosureCtx_";
    if !last.starts_with("__ClosureCtx_") {
        return false;
    }
    let digits = &bytes[prefix.len()..];
    !digits.is_empty() && digits.iter().all(|b| b.is_ascii_digit())
}

/// Strip the static marker `$` from the last dotted segment of a name.
fn destatic(name: &str) -> String {
    match name.rfind('.') {
        Some(dot) => {
            let (head, last) = name.split_at(dot + 1);
            format!("{}{}", head, last.trim_start_matches('$'))
        }
        None => name.trim_start_matches('$').to_string(),
    }
}

/// Stable names for the references of one bytecode image.
///
/// `function_digest` is called for functions that have no name (lifted
/// closures): it must return a digest of the function's body, e.g. from the
/// equivalence `signature` machinery. `Arc` is used so a `Namer` can be shared
/// cheaply across rayon workers; interior caches are behind a lock.
pub struct Namer {
    /// The image being named. Kept as a raw pointer-free `Arc<Bytecode>`? No —
    /// callers pass `&Bytecode`; we store nothing and take `code` per call like
    /// crashlink does via `self.code`. To keep the API ergonomic we store the
    /// reference's lifetime via a borrowed pointer is unsound; instead callers
    /// pass `&Bytecode` to every method (matching crashlink's `namer.code`
    /// usage in lift.py which reaches for `namer.code` directly).
    /// Set when a name had to fall back to a raw index. Interior-mutable so
    /// `&self` methods can record it (crashlink mutates `namer.unstable` from
    /// `&self`-equivalent call sites).
    pub unstable: std::sync::atomic::AtomicBool,

    function_digest: Box<dyn Fn(&Function) -> String + Send + Sync>,

    // Per-image caches, filled lazily on first use.
    inner: std::sync::OnceLock<Inner>,
}

struct Inner {
    /// type index -> canonical type description (crashlink `_types`).
    types: std::sync::Mutex<HashMap<usize, String>>,
    /// type indices currently being resolved (recursion guard).
    active: std::sync::Mutex<HashSet<usize>>,
    /// gindex -> children Obj type indices (crashlink `_children`, keyed by
    /// type index of the super). We store `(super_tindex, child_tindex)` pairs
    /// flattened for a simple adjacency walk; see `subclasses`.
    children: Option<HashMap<usize, Vec<usize>>>,
    /// All raw + destatic'd type names in the image (crashlink `_type_names`).
    type_names: HashSet<String>,
    /// type index -> owning TypeObj index for subclass lookup.
    index_of: HashMap<usize, usize>,
}

impl Namer {
    /// `code` is used once at construction to harvest `_type_names`.
    pub fn new<F>(code: &Bytecode, function_digest: F) -> Self
    where
        F: Fn(&Function) -> String + Send + Sync + 'static,
    {
        let mut type_names = HashSet::new();
        for ty in &code.types {
            let name = match ty {
                Type::Obj(obj) => Some(obj.name(code).to_string()),
                Type::Struct(obj) => Some(obj.name(code).to_string()),
                Type::Abstract { name } => Some(code.get(*name).to_string()),
                Type::Enum { name, .. } => Some(code.get(*name).to_string()),
                _ => None,
            };
            if let Some(raw) = name {
                type_names.insert(raw.clone());
                type_names.insert(destatic(&raw));
            }
        }
        // `_children`: map super type index -> child Obj type indices.
        let mut children: HashMap<usize, Vec<usize>> = HashMap::new();
        let index_of: HashMap<usize, usize> = HashMap::new();
        for (ti, ty) in code.types.iter().enumerate() {
            let obj = match ty {
                Type::Obj(o) | Type::Struct(o) => Some(o),
                _ => None,
            };
            if let Some(obj) = obj {
        // `_children`: crashlink keys subclasses by the identity of the super
        // `Obj` definition; in hlbc the `TypeObj` is inline in `Type`, so the
        // super `RefType.0` *is* the type index we key by.
                if let Some(sup) = obj.super_ {
                    // Resolve super RefType -> its type index (RefType.0 is the
                    // index into code.types).
                    children.entry(sup.0).or_default().push(ti);
                }
            }
        }
        Self {
            unstable: std::sync::atomic::AtomicBool::new(false),
            function_digest: Box::new(function_digest),
            inner: std::sync::OnceLock::from(Inner {
                types: std::sync::Mutex::new(HashMap::new()),
                active: std::sync::Mutex::new(HashSet::new()),
                children: Some(children),
                type_names,
                index_of,
            }),
        }
    }

    fn inner(&self) -> &Inner {
        self.inner.get().expect("Namer inner not initialised")
    }

    /// A type name with a private module segment dropped, when that is provably
    /// the same type: `pkg._Mod.Name` is the private `Name` of module `Mod`, the
    /// same declaration spelled `pkg.Name` when it is public in its own module.
    /// The segment is dropped only when the stripped name denotes no other type
    /// in this image, so a private and a public type of one short name in one
    /// image are never merged.
    pub fn canonical_type(&self, name: &str) -> String {
        let parts: Vec<&str> = name.split('.').collect();
        if parts.len() >= 2 {
            let penultimate = parts[parts.len() - 2];
            if penultimate.starts_with('_') && penultimate.len() > 1 {
                let stripped = format!(
                    "{}.{}",
                    parts[..parts.len() - 2].join("."),
                    parts[parts.len() - 1]
                );
                // crashlink: ".".join([*parts[:-2], parts[-1]]) — when there are
                // exactly 2 parts this is just the last segment.
                let stripped = if parts.len() == 2 {
                    parts[parts.len() - 1].to_string()
                } else {
                    stripped
                };
                if !self.inner().type_names.contains(&stripped)
                    && !self.inner().type_names.contains(&destatic(&stripped))
                {
                    return stripped;
                }
            }
        }
        name.to_string()
    }

    // -- types ----------------------------------------------------------------

    /// `code.types[index]` described canonically; recursive types yield
    /// `rec@<index>`.
    pub fn type_index(&self, code: &Bytecode, index: usize) -> String {
        if let Some(cached) = self.inner().types.lock().unwrap().get(&index) {
            return cached.clone();
        }
        {
            let mut active = self.inner().active.lock().unwrap();
            if !active.insert(index) {
                return format!("rec@{index}");
            }
        }
        let text = self.type_(code, &code.types[index]);
        self.inner().active.lock().unwrap().remove(&index);
        self.inner()
            .types
            .lock()
            .unwrap()
            .insert(index, text.clone());
        text
    }

    /// Describe a [`Type`] canonically (crashlink `Namer.type`).
    pub fn type_(&self, code: &Bytecode, ty: &Type) -> String {
        match ty {
            Type::Obj(obj) => format!("obj:{}", self.canonical_type(&obj.name(code).to_string())),
            // crashlink `Struct(Obj)` IS an `Obj` subclass, so `isinstance(defn,
            // Obj)` is true and Struct renders exactly like Obj.
            Type::Struct(obj) => {
                format!("obj:{}", self.canonical_type(&obj.name(code).to_string()))
            }
            Type::Enum { name, .. } => {
                let raw = code.get(*name).to_string();
                // An anonymous capture context has no name in the original
                // (its name index reads whatever string sits first in the
                // table), and the renderer's spelling carries its type index,
                // which differs between images. One token for all of them.
                if name.is_null() || is_closure_ctx_name(&raw) {
                    "enum:__ClosureCtx".to_string()
                } else {
                    format!("enum:{}", self.canonical_type(&raw))
                }
            }
            Type::Abstract { name } => {
                format!("abs:{}", self.canonical_type(&code.get(*name).to_string()))
            }
            Type::Fun(fun) => {
                let args: Vec<String> = fun
                    .args
                    .iter()
                    .map(|a| self.type_index(code, a.0))
                    .collect();
                format!("fun({})->{}", args.join(","), self.type_index(code, fun.ret.0))
            }
            // crashlink `Method(Fun)` IS a `Fun` subclass, so it takes the Fun
            // branch and renders `fun(args)->ret` identically.
            Type::Method(fun) => {
                let args: Vec<String> = fun
                    .args
                    .iter()
                    .map(|a| self.type_index(code, a.0))
                    .collect();
                format!("fun({})->{}", args.join(","), self.type_index(code, fun.ret.0))
            }
            Type::Ref(inner) => format!("Ref({})", self.type_index(code, inner.0)),
            Type::Null(inner) => format!("Null({})", self.type_index(code, inner.0)),
            Type::Packed(inner) => format!("Packed({})", self.type_index(code, inner.0)),
            Type::Virtual { fields } => {
                let mut items: Vec<String> = fields
                    .iter()
                    .map(|f| {
                        format!(
                            "{}:{}",
                            f.name(code),
                            self.type_index(code, f.t.0)
                        )
                    })
                    .collect();
                items.sort();
                format!("virt{{{}}}", items.join(","))
            }
            other => type_kind_name(other).to_string(),
        }
    }

    /// The kind tag of a type-table entry (crashlink `kind_of`).
    pub fn kind_of(&self, code: &Bytecode, index: usize) -> u8 {
        kind_of_type(&code.types[index])
    }

    // -- functions ------------------------------------------------------------

    /// A callee: its name if it has one, else the signature of its body (a
    /// lifted closure). Returns the token tuple flattened to owned strings —
    /// callers that need the tuple shape can split on the first element; we
    /// return `(tag, payload...)` as a `Vec<String>`-free fixed form:
    /// `(String, String)` where the second is empty for single-token results.
    /// To keep crashlink's exact tuple semantics we return a small enum-free
    /// representation: `Vec<String>` matching the Python tuple.
    pub fn function(&self, code: &Bytecode, findex: usize) -> Vec<String> {
        let Some(target) = findex_fun(code, findex) else {
            self.unstable.store(true, std::sync::atomic::Ordering::Relaxed);
            return vec!["fn?".to_string(), findex.to_string()];
        };
        if let FunPtr::Native(_) = target {
            return vec!["native".to_string(), full_func_name(code, target)];
        }
        let name = full_func_name(code, target);
        let name = match name.rfind('.') {
            Some(dot) => {
                let (owner, meth) = name.split_at(dot);
                format!("{}.{}", self.canonical_type(owner), &meth[1..])
            }
            None => name,
        };
        // `__anon_N` is what decompiled output calls a lifted closure; the
        // original has no name for it, so a closure is always identified by
        // what it does.
        let last = name.rsplit('.').next().unwrap_or(&name);
        if name != "<none>" && !last.starts_with("__anon_") {
            return vec!["fn".to_string(), name];
        }
        let digest = (self.function_digest)(target.as_fn().expect("FunPtr::Fun"));
        vec!["anon".to_string(), digest]
    }

    /// Every class below `defn`'s type in the image (crashlink `_subclasses`).
    /// Iterative DFS over the children adjacency; `defn` is identified by the
    /// type index of the `TypeObj` that owns it — since hlbc inlines TypeObj
    /// into `Type`, we find the index by scanning `code.types` for the Obj
    /// whose name+super match is overkill; instead callers pass the type index.
    /// This helper takes the *type index* of the Obj definition.
    fn subclasses(&self, _code: &Bytecode, defn_tindex: usize) -> Vec<usize> {
        let inner = self.inner();
        let Some(children) = &inner.children else {
            return Vec::new();
        };
        let mut out = Vec::new();
        let mut stack: Vec<usize> = children.get(&defn_tindex).cloned().unwrap_or_default();
        while let Some(ti) = stack.pop() {
            out.push(ti);
            if let Some(more) = children.get(&ti) {
                stack.extend(more.iter().copied());
            }
        }
        out
    }

    /// The function a method call on `obj_type` runs, if no class below it
    /// overrides the method (crashlink `devirtualise`). `obj_type` is the
    /// receiver's [`Type`]; `field` is the vtable `pindex`.
    pub fn devirtualise(
        &self,
        code: &Bytecode,
        obj_type: &Type,
        field: i32,
    ) -> Option<Vec<String>> {
        let obj = match obj_type {
            Type::Obj(o) | Type::Struct(o) => o,
            _ => return None,
        };
        let proto = proto_by_pindex(code, obj, field)?;
        let proto_name = proto.name(code).to_string();
        let proto_findex = proto.findex.0;
        // Find this obj's own type index for the children walk. We locate the
        // TypeObj by pointer identity within code.types.
        let defn_tindex = code
            .types
            .iter()
            .position(|t| match t {
                Type::Obj(o) | Type::Struct(o) => std::ptr::eq(o, obj),
                _ => false,
            })
            .unwrap_or(usize::MAX);
        if defn_tindex != usize::MAX {
            for sub_ti in self.subclasses(code, defn_tindex) {
                if let Type::Obj(sub) | Type::Struct(sub) = &code.types[sub_ti] {
                    for other in &sub.protos {
                        if other.name(code).as_str() == proto_name
                            && other.findex.0 != proto_findex
                        {
                            return None;
                        }
                    }
                }
            }
        }
        Some(self.function(code, proto_findex))
    }

    /// Every function a method call on `obj_type` could run: the proto resolved
    /// on `obj_type` itself and on every class below it (crashlink's
    /// `_subclasses` walk used by `devirtualise`, but returning all candidates
    /// rather than giving up when one differs). `field` is the vtable `pindex`.
    /// Empty when `obj_type` is not an object type or the method is unknown.
    pub fn method_impls(&self, code: &Bytecode, obj_type: &Type, field: i32) -> Vec<usize> {
        let obj = match obj_type {
            Type::Obj(o) | Type::Struct(o) => o,
            _ => return Vec::new(),
        };
        let defn_tindex = code
            .types
            .iter()
            .position(|t| match t {
                Type::Obj(o) | Type::Struct(o) => std::ptr::eq(o, obj),
                _ => false,
            });
        let Some(defn_tindex) = defn_tindex else {
            return Vec::new();
        };
        let mut out: Vec<usize> = Vec::new();
        let mut seen: HashSet<usize> = HashSet::new();
        let mut stack = vec![defn_tindex];
        stack.extend(self.subclasses(code, defn_tindex));
        while let Some(ti) = stack.pop() {
            let (Type::Obj(o) | Type::Struct(o)) = &code.types[ti] else {
                continue;
            };
            if let Some(proto) = proto_by_pindex(code, o, field) {
                if seen.insert(proto.findex.0) {
                    out.push(proto.findex.0);
                }
            }
        }
        out
    }

    /// The name a CallMethod/CallThis `field` operand addresses on a receiver
    /// of `obj_type` (crashlink `method`).
    pub fn method(&self, code: &Bytecode, obj_type: &Type, field: i32) -> String {
        match obj_type {
            Type::Obj(obj) | Type::Struct(obj) => {
                if let Some(proto) = proto_by_pindex(code, obj, field) {
                    return proto.name(code).to_string();
                }
            }
            Type::Virtual { fields } => {
                if field >= 0 && (field as usize) < fields.len() {
                    return fields[field as usize].name(code).to_string();
                }
            }
            _ => {}
        }
        self.unstable.store(true, std::sync::atomic::Ordering::Relaxed);
        format!("field{field}")
    }

    /// The name a Field/GetThis `field` operand addresses on `obj_type`
    /// (crashlink `field`).
    pub fn field(&self, code: &Bytecode, obj_type: &Type, field: usize) -> String {
        match obj_type {
            Type::Obj(obj) | Type::Struct(obj) => {
                let fields = resolve_fields(code, obj);
                if let Some(f) = fields.get(field) {
                    return f.name(code).to_string();
                }
            }
            Type::Virtual { fields } => {
                if let Some(f) = fields.get(field) {
                    return f.name(code).to_string();
                }
            }
            _ => {}
        }
        self.unstable.store(true, std::sync::atomic::Ordering::Relaxed);
        format!("field{field}")
    }

    // -- globals --------------------------------------------------------------

    /// A global: a string constant by its text, a constant object by its
    /// contents, a class or enum holder by its type (crashlink `global_`).
    /// `gindex` indexes `code.globals` / `code.types` via the global's RefType.
    ///
    /// Returns the token tuple as a `Vec<String>`: `("str", text)`,
    /// `("const", desc, repr)`, `("global", desc)`, or `("global?", desc,
    /// gindex)`.
    pub fn global_(&self, code: &Bytecode, gindex: usize) -> Vec<String> {
        // crashlink: `code.global_types[gindex]` is a tIndex; hlbc stores
        // `globals: Vec<RefType>` where RefType.0 is the type index.
        let Some(global_ty) = code.globals.get(gindex) else {
            self.unstable.store(true, std::sync::atomic::Ordering::Relaxed);
            return vec![
                "global?".to_string(),
                "?".to_string(),
                gindex.to_string(),
            ];
        };
        let desc = self.type_index(code, global_ty.0);
        let ty = code.get(*global_ty);
        let defn_obj = ty.get_type_obj();

        // `initialized_globals`: crashlink resolves constants into per-global
        // dicts. hlbc stores `globals_initializers: HashMap<RefGlobal, usize>`
        // mapping to `constants[ci]` whose `fields` are constant-pool indices.
        // We reconstruct the same `(name -> value)` items crashlink builds.
        let initial = code
            .globals_initializers
            .iter()
            .find(|(rg, _)| rg.0 == gindex)
            .map(|(_, &ci)| {
                code.constants
                    .as_ref()
                    .and_then(|cs| cs.get(ci))
                    .map(|c| (ci, c))
            });

        if let Some(Some((_ci, cdef))) = initial.as_ref() {
            // String constant fast path.
            if let Some(obj) = defn_obj {
                if obj.name(code).as_str() == "String" {
                    if let Ok(s) = const_str(code, gindex) {
                        return vec!["str".to_string(), s];
                    }
                }
            }
            // Constant object contents: resolve each field's value the way
            // crashlink's `init_globals` does.
            if let Some(obj) = defn_obj {
                let fields = resolve_fields(code, obj);
                let mut items: Vec<(String, String)> = Vec::new();
                for (i, &pool_idx) in cdef.fields.iter().enumerate() {
                    let Some(f) = fields.get(i) else { break };
                    let fname = f.name(code).to_string();
                    let fty = code.get(f.t);
                    let value = match fty {
                        Type::I32 | Type::UI8 | Type::UI16 | Type::I64 => code
                            .ints
                            .get(pool_idx)
                            .map(|v| v.to_string())
                            .unwrap_or_else(|| pool_idx.to_string()),
                        Type::F32 | Type::F64 => code
                            .floats
                            .get(pool_idx)
                            .map(|v| {
                                // crashlink repr() of a Python float.
                                let v = *v;
                                if v.fract() == 0.0 && v.is_finite() {
                                    format!("{v:.1}")
                                } else {
                                    format!("{v}")
                                }
                            })
                            .unwrap_or_else(|| pool_idx.to_string()),
                        Type::Bytes => code
                            .strings
                            .get(pool_idx)
                            .map(|s| format!("b{:?}", s.as_str()))
                            .unwrap_or_else(|| pool_idx.to_string()),
                        _ => pool_idx.to_string(),
                    };
                    items.push((fname, value));
                }
                items.sort();
                // crashlink `repr(items)` of sorted (k, _plain(v)) pairs.
                let repr = format!("{:?}", items);
                return vec!["const".to_string(), desc, repr];
            }
        } else if matches!(ty, Type::Obj(_) | Type::Struct(_) | Type::Enum { .. } | Type::Abstract { .. }) {
            return vec!["global".to_string(), desc];
        }
        self.unstable.store(true, std::sync::atomic::Ordering::Relaxed);
        vec!["global?".to_string(), desc, gindex.to_string()]
    }
}

/// crashlink `reg_kind`: the kind tag of the type of register `reg`.
pub fn reg_kind(namer: &Namer, code: &Bytecode, func: &Function, reg: usize) -> u8 {
    namer.kind_of(code, func.regs[reg].0)
}

/// Whether a kind tag denotes an integer-like value.
pub fn is_int_like(kind: u8) -> bool {
    INT_KINDS.contains(&kind)
}

/// Whether a kind tag denotes a float value.
pub fn is_float_like(kind: u8) -> bool {
    FLOAT_KINDS.contains(&kind)
}

/// crashlink `optional_name`: the full function name, or `None` for "<none>".
pub fn optional_name(code: &Bytecode, func: &FunPtr<'_>) -> Option<String> {
    let name = full_func_name(code, *func);
    if name == "<none>" {
        None
    } else {
        Some(name)
    }
}
