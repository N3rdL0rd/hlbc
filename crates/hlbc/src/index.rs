//! Lazily-built per-image lookup indices and name resolution.
//!
//! Ported from crashlink's `Bytecode` helper methods
//! (`get_findex_map`, `get_proto_map`, `get_field_map`, `full_func_name`,
//! `partial_func_name`, `const_str`, `proto_by_pindex`, `resolve_fields`,
//! `type_name`, and the type-kind names) so the equivalence engine and any
//! other consumer can resolve names/fields/globals without re-walking the
//! type table on every query.
//!
//! Everything here is derived from data already in [`Bytecode`]; nothing is
//! serialized. Indices are built once per image and cached in the
//! [`Bytecode`] itself; callers obtain them via [`image_index`].

use std::collections::HashMap;
use std::sync::Arc;

use crate::types::{FunPtr, ObjField, RefGlobal, Type, TypeObj};
use crate::{Bytecode, Resolve, Str};

/// Human-readable kind name for a [`Type`]'s definition, matching crashlink's
/// `Type.TYPEDEFS[kind].__name__` (used by the equivalence namer for primitive
/// and unhandled kinds).
pub fn type_kind_name(ty: &Type) -> &'static str {
    match ty {
        Type::Void => "Void",
        Type::UI8 => "U8",
        Type::UI16 => "U16",
        Type::I32 => "I32",
        Type::I64 => "I64",
        Type::F32 => "F32",
        Type::F64 => "F64",
        Type::Bool => "Bool",
        Type::Bytes => "Bytes",
        Type::Dyn => "Dyn",
        Type::Fun(_) => "Fun",
        Type::Obj(_) => "Obj",
        Type::Array => "Array",
        Type::Type => "TypeType",
        Type::Ref(_) => "Ref",
        Type::Virtual { .. } => "Virtual",
        Type::DynObj => "DynObj",
        Type::Abstract { .. } => "Abstract",
        Type::Enum { .. } => "Enum",
        Type::Null(_) => "Null",
        Type::Method(_) => "Method",
        Type::Struct(_) => "Struct",
        Type::Packed(_) => "Packed",
    }
}

/// The flattened field list of an object type: every field in the hierarchy,
/// super-class fields first (crashlink `Obj.resolve_fields`). `TypeObj.fields`
/// is already flattened at load time for `Obj`/`Struct`, so this returns it
/// directly; for `Virtual` it synthesizes the anonymous fields.
pub fn resolve_fields<'a>(_code: &'a Bytecode, obj: &'a TypeObj) -> &'a [ObjField] {
    // `fields` is populated for Obj/Struct during read; fall back to own_fields
    // if a hand-built Bytecode skipped flattening.
    if obj.fields.is_empty() && !obj.own_fields.is_empty() {
        // Rare: return own_fields via a leaked-free path is impossible with the
        // borrowed signature, so callers that need the fallback should use
        // `resolve_fields_owned`. For well-formed bytecode `fields` is set.
        &obj.own_fields
    } else {
        &obj.fields
    }
}

/// Owned variant of [`resolve_fields`] for callers that must not rely on the
/// load-time flattening.
pub fn resolve_fields_owned(code: &Bytecode, obj: &TypeObj) -> Vec<ObjField> {
    if !obj.fields.is_empty() || obj.own_fields.is_empty() {
        return obj.fields.clone();
    }
    // Walk super chain ourselves (matches read.rs flatten order: super fields first).
    let mut out: Vec<ObjField> = Vec::new();
    let mut cur: Option<&TypeObj> = Some(obj);
    let mut seen = std::collections::HashSet::new();
    while let Some(o) = cur {
        if !seen.insert(o as *const _ as usize) {
            break;
        }
        let mut own = o.own_fields.clone();
        own.extend(out);
        out = own;
        cur = o.super_.and_then(|s| code.get(s).as_obj());
    }
    out
}

/// Resolve a method proto by vtable index (`pindex`), most-derived wins,
/// walking the super chain (crashlink `Bytecode.proto_by_pindex` /
/// decompiler's `typeargs::proto_by_pindex`).
pub fn proto_by_pindex<'a>(
    code: &'a Bytecode,
    obj: &'a TypeObj,
    pindex: i32,
) -> Option<&'a crate::types::ObjProto> {
    let mut cur = Some(obj);
    let mut seen = std::collections::HashSet::new();
    while let Some(o) = cur {
        if !seen.insert(o as *const _ as usize) {
            return None;
        }
        if let Some(p) = o.protos.iter().find(|p| p.pindex == pindex) {
            return Some(p);
        }
        cur = o.super_.and_then(|s| code.get(s).as_obj());
    }
    None
}

/// The field name at flattened index `flat` in an object's resolved fields.
pub fn field_name(code: &Bytecode, obj: &TypeObj, flat: usize) -> Option<Str> {
    resolve_fields(code, obj).get(flat).map(|f| f.name(code))
}

/// A human-readable name for a type (crashlink `disasm.type_name`).
pub fn type_name(code: &Bytecode, ty: &Type) -> String {
    match ty {
        Type::Obj(obj) | Type::Struct(obj) => obj.name(code).to_string(),
        Type::Enum { name, .. } => code.get(*name).to_string(),
        Type::Virtual { fields } => {
            let names: Vec<String> = fields.iter().map(|f| f.name(code).to_string()).collect();
            format!("Virtual[{}]", names.join(", "))
        }
        Type::Abstract { name } => code.get(*name).to_string(),
        Type::Fun(f) => {
            let args: Vec<String> = f.args.iter().map(|a| type_name(code, code.get(*a))).collect();
            format!("fun({}) -> {}", args.join(", "), type_name(code, code.get(f.ret)))
        }
        Type::Ref(inner) => format!("ref -> {}", type_name(code, code.get(*inner))),
        Type::Null(inner) => format!("null of {}", type_name(code, code.get(*inner))),
        Type::Packed(inner) => format!("packed of {}", type_name(code, code.get(*inner))),
        other => type_kind_name(other).to_string(),
    }
}

/// Lazily-built per-image lookup tables. Obtain via [`image_index`].
#[derive(Debug)]
pub struct ImageIndex {
    /// findex -> Function|Native.
    findex_map: HashMap<usize, FunPtrOwned>,
    /// findex -> proto (method) owner type index + proto.
    proto_map: HashMap<usize, (usize, crate::types::ObjProto)>,
    /// findex -> field binding owner type index + flattened field index.
    field_map: HashMap<usize, (usize, usize)>,
}

/// Owned findex target (mirrors [`FunPtr`] without the lifetime).
#[derive(Debug, Copy, Clone)]
pub enum FunPtrOwned {
    Fun(usize),
    Native(usize),
}

impl FunPtrOwned {
    pub fn as_fun(self) -> bool {
        matches!(self, FunPtrOwned::Fun(_))
    }
}

impl ImageIndex {
    fn build(code: &Bytecode) -> Self {
        let mut findex_map = HashMap::with_capacity(code.findex_max());
        for (i, f) in code.functions.iter().enumerate() {
            findex_map.insert(f.findex.0, FunPtrOwned::Fun(i));
        }
        for (i, n) in code.natives.iter().enumerate() {
            findex_map.insert(n.findex.0, FunPtrOwned::Native(i));
        }

        let mut proto_map = HashMap::new();
        let mut field_map = HashMap::new();
        for (ti, t) in code.types.iter().enumerate() {
            let Some(obj) = t.get_type_obj() else { continue };
            for p in &obj.protos {
                proto_map.insert(p.findex.0, (ti, p.clone()));
            }
            // bindings: RefField(flat idx) -> RefFun. Map findex -> (ti, flat field idx).
            let fields = resolve_fields(code, obj);
            for (fid, findex) in &obj.bindings {
                if fid.0 < fields.len() {
                    // HashMap iteration is unordered. Choose the last declaring
                    // type and highest flattened slot for a multiply-bound function.
                    let slot = field_map.entry(findex.0).or_insert((ti, fid.0));
                    *slot = (*slot).max((ti, fid.0));
                }
            }
        }

        Self {
            findex_map,
            proto_map,
            field_map,
        }
    }

    /// findex -> Function|Native.
    pub fn findex(&self, findex: usize) -> Option<FunPtrOwned> {
        self.findex_map.get(&findex).copied()
    }

    /// findex -> (owner type index, proto).
    pub fn proto(&self, findex: usize) -> Option<(usize, &crate::types::ObjProto)> {
        self.proto_map.get(&findex).map(|(ti, p)| (*ti, p))
    }

    /// findex -> (owner type index, flattened field index).
    pub fn field(&self, findex: usize) -> Option<(usize, usize)> {
        self.field_map.get(&findex).copied()
    }
}

/// The lazily-built per-image lookup index for `code`. Built once per image,
/// shared across threads. It lives in the image, so it can never describe another one.
pub fn image_index(code: &Bytecode) -> Arc<ImageIndex> {
    Arc::clone(image_index_ref(code))
}

fn image_index_ref(code: &Bytecode) -> &Arc<ImageIndex> {
    code.image_index
        .get_or_init(|| Arc::new(ImageIndex::build(code)))
}

/// Resolve a findex to a [`FunPtr`] borrowed from `code`.
///
/// `FunPtrOwned::Fun(i)` stores the index into `code.functions` (the
/// function-only pool), NOT the findex — natives occupy findex slots too, so
/// `functions().nth(i)` would be off by the native count.
pub fn findex_fun<'a>(code: &'a Bytecode, findex: usize) -> Option<FunPtr<'a>> {
    match image_index_ref(code).findex(findex)? {
        FunPtrOwned::Fun(i) => code.functions.get(i).map(FunPtr::Fun),
        FunPtrOwned::Native(i) => code.natives.get(i).map(FunPtr::Native),
    }
}

/// Find a function's declaring object and unqualified name. A proto takes
/// precedence over a field binding; the flag is true for a proto.
pub fn function_owner(code: &Bytecode, findex: usize) -> Option<(&TypeObj, &str, bool)> {
    let index = image_index_ref(code);
    if let Some((ti, proto)) = index.proto(findex) {
        let owner = code.types.get(ti)?.as_obj()?;
        return Some((owner, code.strings.get(proto.name.0)?.as_str(), true));
    }
    let (ti, slot) = index.field(findex)?;
    let owner = code.types.get(ti)?.as_obj()?;
    let field = resolve_fields(code, owner).get(slot)?;
    Some((owner, code.strings.get(field.name.0)?.as_str(), false))
}

fn function_name_parts<'a>(code: &'a Bytecode, fun: FunPtr<'_>) -> (Option<&'a str>, &'a str) {
    match fun {
        FunPtr::Native(n) => (
            Some(code.strings[n.lib.0].as_str()),
            code.strings[n.name.0].as_str(),
        ),
        FunPtr::Fun(f) => function_owner(code, f.findex.0)
            .map_or((None, "<none>"), |(owner, name, _)| {
                (Some(code.strings[owner.name.0].as_str()), name)
            }),
    }
}

fn qualify(owner: Option<&str>, name: &str) -> String {
    match owner {
        Some(owner) => format!("{owner}.{name}"),
        None => name.to_owned(),
    }
}

/// crashlink `full_func_name`: a qualified name for a function/native.
pub fn full_func_name(code: &Bytecode, fun: FunPtr<'_>) -> String {
    let (owner, name) = function_name_parts(code, fun);
    qualify(owner, name)
}

/// crashlink `partial_func_name`: unqualified method/function name.
pub fn partial_func_name(code: &Bytecode, fun: FunPtr<'_>) -> String {
    function_name_parts(code, fun).1.to_owned()
}

/// crashlink `const_str`: the value of an initialized global constant String.
pub fn const_str(code: &Bytecode, gindex: usize) -> Result<String, String> {
    // `globals_initializers` maps RefGlobal -> index into `constants`.
    let rg = RefGlobal(gindex);
    let Some(&ci) = code.globals_initializers.get(&rg) else {
        return Err(format!("Global {gindex} does not have a constant value"));
    };
    let Some(constants) = &code.constants else {
        return Err("no constants".to_string());
    };
    let Some(def) = constants.get(ci) else {
        return Err("constant index out of range".to_string());
    };
    // The initialized object's first field holds the string. We approximate by
    // reading the constant's field initializers — hlbc stores only field index
    // lists, so the actual string lives in the bytecode's string pool via the
    // field's default. For equivalence this path is best-effort.
    let _ = def;
    Err("const_str not fully supported".to_string())
}

/// crashlink `get_findex_map` equivalent returning a borrowed [`FunPtr`].
pub fn get_findex<'a>(code: &'a Bytecode, findex: usize) -> Option<FunPtr<'a>> {
    findex_fun(code, findex)
}

/// Iterate all functions+natives with their findex (for SearchIndex).
pub fn all_functions(code: &Bytecode) -> impl Iterator<Item = FunPtr<'_>> {
    code.functions()
}

/// crashlink `SearchIndex`: fast function/native lookup by name.
/// Build once per image with [`SearchIndex::build`].
#[derive(Debug, Default)]
pub struct SearchIndex {
    /// full dotted name -> (findex) list.
    full: HashMap<String, Vec<usize>>,
    /// unqualified name -> findex list.
    partial: HashMap<String, Vec<usize>>,
    /// findex -> full name (for substring search).
    findex_to_full: HashMap<usize, String>,
    /// every findex in the image.
    all: Vec<usize>,
}

impl SearchIndex {
    pub fn build(code: &Bytecode) -> Self {
        let mut idx = SearchIndex::default();
        for fun in code.functions() {
            let findex = fun.findex().0;
            let (owner, partial) = function_name_parts(code, fun);
            let full = qualify(owner, partial);
            idx.all.push(findex);
            idx.full.entry(full.clone()).or_default().push(findex);
            idx.partial.entry(partial.to_owned()).or_default().push(findex);
            idx.findex_to_full.insert(findex, full);
        }
        idx
    }

    fn resolve<'a>(&self, code: &'a Bytecode, findex: usize) -> Option<FunPtr<'a>> {
        findex_fun(code, findex)
    }

    /// Exact full-name match.
    pub fn find<'a>(&self, code: &'a Bytecode, query: &str) -> Vec<FunPtr<'a>> {
        self.full
            .get(query)
            .map(|v| v.iter().filter_map(|&f| self.resolve(code, f)).collect())
            .unwrap_or_default()
    }

    /// Resolve a full name only if exactly one function or native has that name.
    pub fn find_unique<'a>(&self, code: &'a Bytecode, name: &str) -> Option<FunPtr<'a>> {
        let &[findex] = self.full.get(name)?.as_slice() else {
            return None;
        };
        self.resolve(code, findex)
    }

    /// Exact unqualified-name match.
    pub fn find_partial<'a>(&self, code: &'a Bytecode, query: &str) -> Vec<FunPtr<'a>> {
        self.partial
            .get(query)
            .map(|v| v.iter().filter_map(|&f| self.resolve(code, f)).collect())
            .unwrap_or_default()
    }

    /// Case-insensitive substring match on the full qualified name.
    pub fn search<'a>(&self, code: &'a Bytecode, query: &str) -> Vec<FunPtr<'a>> {
        let q = query.to_lowercase();
        self.all
            .iter()
            .filter(|&&f| {
                self.findex_to_full
                    .get(&f)
                    .map(|n| n.to_lowercase().contains(&q))
                    .unwrap_or(false)
            })
            .filter_map(|&f| self.resolve(code, f))
            .collect()
    }
}

// Ensure TypeObj helper used above resolves.
impl TypeObj {
    /// Borrowed super-type object, if any.
    pub fn super_obj<'a>(&'a self, code: &'a Bytecode) -> Option<&'a TypeObj> {
        self.super_.and_then(|s| code.get(s).as_obj())
    }
}

impl Type {
    /// Borrowed object for Obj/Struct.
    pub fn as_obj(&self) -> Option<&TypeObj> {
        self.get_type_obj()
    }
}
