//! Class rendering: the [`decompile_class_text`] and [`decompile_enum_text`]
//! entry points — class/interface/abstract headers, `@:` metadata, static +
//! instance fields (with property accessors and recovered generics), every
//! method, and enum declarations, sharing one [`ImageCaches`].
//!
//! Port of crashlink's `pseudo/classes.py::_class_body`/`_enum_pseudo`/
//! `_interface_pseudo`, `pseudo/members.py`'s `_implements_clause`/
//! `_stored_property`/`_field_declaration`/`_implemented_properties` and
//! `pseudo/hierarchy.py`'s override/dynamic detection, on top of
//! `decomp/function.py::IRClass::gather_fields`/`gather_methods`.
//!
//! Not ported: static-field initializer recovery (`static_field_inits`),
//! hxbit `Serializable` member filtering, and per-method default-argument
//! recovery inside interface signatures (see the per-site comments).

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};

use hlbc::opcodes::Opcode;
use hlbc::types::{EnumConstruct, FunPtr, Native, RefFun, RefString, RefType, Type, TypeObj};
use hlbc::{Bytecode, Resolve};

use crate::ir::Ir;
use crate::opt::arraytypes::{boxed_element_annotation, erased_array_slots, ArraySlot};
use crate::recovery::{self, ImageInfo, InterfaceInfo};
use crate::render::decompile_function_with;
use crate::render::types::type_name;
use crate::render::{Ctx, ImageCaches, Out};
use crate::typeargs;

// ---------------------------------------------------------------------------
// Name helpers (mirrors the private helpers of render/expr.rs and types.rs)
// ---------------------------------------------------------------------------

/// `destaticify`: strip the `$` of a static class's last segment and the
/// `_Module.` prefix HL puts on private types.
fn destaticify(s: &str) -> String {
    let (path, class) = s.rsplit_once('.').unwrap_or(("", s));
    let class = class.strip_prefix('$').unwrap_or(class);
    let path = if path.starts_with('_') && !path.contains('.') {
        ""
    } else {
        path
    };
    if path.is_empty() {
        class.to_string()
    } else {
        format!("{path}.{class}")
    }
}

/// Whether the last qualifier of `s` starts with `$` (a static storage object).
fn is_static_name(s: &str) -> bool {
    s.rsplit('.').next().is_some_and(|c| c.starts_with('$'))
}

/// A usable Haxe identifier: keywords and `this` get a trailing underscore.
fn ident(name: &str) -> String {
    const HAXE_KEYWORDS: &[&str] = &[
        "abstract", "break", "case", "cast", "catch", "class", "continue", "default", "do",
        "dynamic", "else", "enum", "extends", "extern", "false", "final", "for", "function",
        "if", "implements", "import", "in", "inline", "interface", "macro", "new", "null",
        "operator", "overload", "override", "package", "private", "public", "return", "static",
        "super", "switch", "this", "throw", "true", "try", "typedef", "untyped", "using", "var",
        "while",
    ];
    if HAXE_KEYWORDS.contains(&name) || name == "this" || name.is_empty() {
        format!("{name}_")
    } else {
        name.to_string()
    }
}

/// Bytecode string of a `RefString`, tolerating the empty-name index.
fn str_of<'a>(code: &'a Bytecode, s: RefString) -> &'a str {
    // `Resolve<RefString>::get` substitutes "<none>" for the empty index and
    // clones; index the pool directly so empty names stay "".
    code.strings.get(s.0).map(|s| &**s).unwrap_or("")
}

/// The `code.types` index of the slot holding `obj` (crashlink `id(obj)`
/// lookups keyed by type index).
fn ti_of_obj<'a>(img: &ImageInfo, code: &'a Bytecode, obj: &TypeObj) -> Option<usize> {
    img.obj_index
        .get(&(obj as *const TypeObj as usize))
        .copied()
        .or_else(|| {
            code.types.iter().position(|t| {
                t.get_type_obj()
                    .is_some_and(|o| std::ptr::eq(o, obj))
            })
        })
}

/// `obj` and its ancestors, root first (crashlink `_chain`; recovery's
/// `chain` is private).
fn obj_chain<'a>(code: &'a Bytecode, obj: &'a TypeObj) -> Vec<&'a TypeObj> {
    let mut out: Vec<&'a TypeObj> = Vec::new();
    let mut cur = Some(obj);
    while let Some(o) = cur {
        if out.iter().any(|seen| std::ptr::eq(*seen, o)) {
            break;
        }
        out.push(o);
        cur = o
            .super_
            .filter(|s| s.0 != 0)
            .and_then(|s| code.types[s.0].get_type_obj());
    }
    out.reverse();
    out
}

/// `obj`'s super class chain, nearest first (crashlink `_ancestors`).
fn obj_ancestors<'a>(code: &'a Bytecode, obj: &'a TypeObj) -> Vec<&'a TypeObj> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let mut cur = obj
        .super_
        .filter(|s| s.0 != 0)
        .and_then(|s| code.types[s.0].get_type_obj());
    while let Some(o) = cur {
        if !seen.insert(o as *const TypeObj as usize) {
            break;
        }
        out.push(o);
        cur = o
            .super_
            .filter(|s| s.0 != 0)
            .and_then(|s| code.types[s.0].get_type_obj());
    }
    out
}

// ---------------------------------------------------------------------------
// Metadata (`pseudo/naming.py`'s `_rtti_*` on top of `recovery::Meta`)
// ---------------------------------------------------------------------------

/// `_rtti_type_meta`: `@a @b(1) ` for the runtime metadata of the type
/// registered as `name`.
fn type_meta(code: &Bytecode, owner: &TypeObj) -> String {
    recovery::metadata_for_class(code, owner)
        .map(|m| recovery::render_entries(&m.type_))
        .unwrap_or_default()
}

/// `_rtti_member_meta`: runtime metadata of a field (`static == false`) or
/// static field (`static == true`) of the class `owner` (either half).
/// `member` is the bare member name; constructors look up `_`.
fn member_meta(code: &Bytecode, owner: Option<&TypeObj>, member: &str, is_static: bool) -> String {
    let Some(owner) = owner else { return String::new() };
    let Some(meta) = recovery::metadata_for_class(code, owner) else {
        return String::new();
    };
    let key = if !is_static && (member == "new" || member == "__constructor__") {
        "_"
    } else {
        member
    };
    let table = if is_static { &meta.statics } else { &meta.fields };
    table
        .get(key)
        .map(recovery::render_entries)
        .unwrap_or_default()
}

/// `@:struct ` for a class the image stores as a struct (crashlink
/// `_struct_meta`): the type-table slot holding `obj` is `Type::Struct`.
fn struct_meta(img: &ImageInfo, code: &Bytecode, obj: &TypeObj) -> &'static str {
    match ti_of_obj(img, code, obj) {
        Some(ti) if matches!(code.types[ti], Type::Struct(_)) => "@:struct ",
        _ => "",
    }
}

// ---------------------------------------------------------------------------
// Interfaces (`_implements_clause`, `_interface_pseudo`, `_stored_property`,
// `_implemented_properties`, `_interface_properties`)
// ---------------------------------------------------------------------------

/// `_implements_clause`: ` implements I` for each interface the class is
/// registered as implementing, minus ones another of them extends.
/// `hxbit.Serializable` is left out: its macro regenerates the members it
/// requires on recompile, and the serializable member filtering is not
/// ported (crashlink's non-module `keep_serializable == false` path).
fn implements_clause(code: &Bytecode, img: &ImageInfo, dynamic: Option<&TypeObj>) -> String {
    let Some(dynamic) = dynamic else { return String::new() };
    let implemented = recovery::interface_impls(code, dynamic);
    if implemented.is_empty() {
        return String::new();
    }
    // Implied ancestors: every interface another implemented one extends.
    let mut implied: HashSet<usize> = HashSet::new();
    for &i in &implemented {
        for a in img.interfaces[i].ancestors(&img.interfaces) {
            implied.insert(a);
        }
    }
    let mut out = String::new();
    for &i in &implemented {
        let itf = &img.interfaces[i];
        if implied.contains(&i) || itf.name == "hxbit.Serializable" {
            continue;
        }
        out.push_str(&format!(" implements {}", destaticify(&itf.name)));
    }
    out
}

thread_local! {
    /// Per-`Bytecode` set of property names structures reach through
    /// `get_X`/`set_X` accessors (crashlink `structure_property_kinds`,
    /// unioned over every virtual type).
    static STRUCTURE_PROPS: RefCell<HashMap<usize, HashSet<String>>> = RefCell::new(HashMap::new());
}

/// Names `X` for which some `Virtual` type has both a field `X` and
/// `get_X`/`set_X` DynGet accessors in the image — i.e. `X` is a property
/// with storage. Port of the union half of crashlink
/// `disasm.structure_property_kinds` (the per-type half of
/// `structure_accessors` in calls.rs is private there).
fn structure_property_names(code: &Bytecode) -> HashSet<String> {
    let key = code as *const Bytecode as usize;
    if let Some(hit) = STRUCTURE_PROPS.with(|c| c.borrow().get(&key).cloned()) {
        return hit;
    }
    let mut found: HashSet<String> = HashSet::new();
    for func in code.functions() {
        let FunPtr::Fun(f) = func else { continue };
        for op in &f.ops {
            let Opcode::DynGet { obj, field, .. } = op else { continue };
            let reg_ty = f.regs.get(obj.0 as usize).copied().unwrap_or(RefType(0));
            let Type::Virtual { fields } = &code.types[reg_ty.0] else {
                continue;
            };
            let accessor = str_of(code, *field);
            if !(accessor.starts_with("get_") || accessor.starts_with("set_")) {
                continue;
            }
            let names: HashSet<&str> = fields.iter().map(|f| str_of(code, f.name)).collect();
            if names.contains(accessor) || !names.contains(&accessor[4..]) {
                continue;
            }
            found.insert(accessor[4..].to_string());
        }
    }
    STRUCTURE_PROPS.with(|c| {
        c.borrow_mut().insert(key, found.clone());
    });
    found
}

/// Proto names declared anywhere in `obj`'s chain (crashlink's
/// `{proto.name for obj in _chain(dynamic) for proto in obj.protos}`).
fn chain_proto_names<'a>(code: &'a Bytecode, obj: &'a TypeObj) -> HashSet<&'a str> {
    obj_chain(code, obj)
        .into_iter()
        .flat_map(|o| o.protos.iter().map(|p| str_of(code, p.name)))
        .collect()
}

/// `_stored_property`: `(get, set)`/`(get, null)` access for a field that is
/// a property with storage (`@:isVar var x(get, set)`), or `""`.
fn stored_property(code: &Bytecode, dynamic: Option<&TypeObj>, name: &str) -> String {
    let Some(dynamic) = dynamic else { return String::new() };
    if !structure_property_names(code).contains(name) {
        return String::new();
    }
    let methods = chain_proto_names(code, dynamic);
    let get = methods.contains(&format!("get_{name}").as_str());
    if !get {
        return String::new();
    }
    let set = methods.contains(&format!("set_{name}").as_str());
    format!("(get, {})", if set { "set" } else { "null" })
}

/// `_field_declaration`: `{meta}@:isVar public var name(access): T;` or
/// `{meta}public var name: T;`.
fn field_declaration(
    code: &Bytecode,
    dynamic: Option<&TypeObj>,
    name: &str,
    annotation: &str,
    meta: &str,
) -> String {
    let access = stored_property(code, dynamic, name);
    if access.is_empty() {
        format!("{meta}public var {name}: {annotation};")
    } else {
        format!("{meta}@:isVar public var {name}{access}: {annotation};")
    }
}

/// `_interface_properties`: interface fields that are properties without
/// storage — `name -> (has a setter, type)`. A field an implementor stores
/// is rendered plain on both sides.
fn interface_properties(
    code: &Bytecode,
    itf: &InterfaceInfo,
) -> Vec<(String, bool, RefType)> {
    let Type::Virtual { fields } = &code.types[itf.virtual_ti] else {
        return Vec::new();
    };
    let names: HashSet<&str> = fields.iter().map(|f| str_of(code, f.name)).collect();
    let mut found = Vec::new();
    for member in fields {
        let name = str_of(code, member.name).to_string();
        let mty = member.t;
        if matches!(code.types[mty.0], Type::Fun(_) | Type::Method(_)) {
            continue;
        }
        // Stored by any implementor (its flattened fields include inherited).
        let stored = itf.implementors.iter().any(|&imp_ti| {
            code.types[imp_ti]
                .get_type_obj()
                .is_some_and(|o| o.fields.iter().any(|f| str_of(code, f.name) == name))
        });
        if stored {
            continue;
        }
        let setter = names.contains(&format!("set_{name}").as_str());
        found.push((name, setter, mty));
    }
    found
}

/// `_implemented_properties`: declarations of the storage-less properties
/// the class's interfaces require, in the first class of the chain
/// implementing them (crashlink emits them on the class that first
/// implements each interface).
fn implemented_properties(
    code: &Bytecode,
    img: &ImageInfo,
    ctx: &Ctx,
    dynamic: Option<&TypeObj>,
) -> Vec<String> {
    let Some(dynamic) = dynamic else { return Vec::new() };
    // Interfaces implemented by strict ancestors are inherited, not redeclared.
    let mut inherited: HashSet<usize> = HashSet::new();
    for anc in obj_ancestors(code, dynamic) {
        for &i in &recovery::interface_impls(code, anc) {
            inherited.insert(i);
        }
    }
    let methods = chain_proto_names(code, dynamic);
    let mut lines = Vec::new();
    let mut declared: HashSet<String> = HashSet::new();
    for &i in &recovery::interface_impls(code, dynamic) {
        if inherited.contains(&i) {
            continue;
        }
        let itf = &img.interfaces[i];
        for (name, setter, ty) in interface_properties(code, itf) {
            if !declared.insert(name.clone()) {
                continue;
            }
            let ann = type_name(ctx, ty);
            lines.push(format!(
                "public var {name}(get, {}): {ann};",
                if setter { "set" } else { "never" }
            ));
            if !methods.contains(&format!("get_{name}").as_str()) {
                lines.push(format!(
                    "function get_{name}(): {ann} {{ throw \"get_{name}: inline, not in the bytecode\"; }}"
                ));
            }
        }
    }
    lines
}

// ---------------------------------------------------------------------------
// Enum rendering (`_enum_pseudo`)
// ---------------------------------------------------------------------------

/// `disasm.enum_construct_name`: the one constructor of an anonymous capture
/// context has no name; it gets `Ctx` (a name Haxe accepts).
fn enum_construct_name(code: &Bytecode, enum_name_idx: usize, constructs: &[EnumConstruct], index: usize) -> String {
    let construct = &constructs[index];
    if enum_name_idx == 0 && construct.name.0 == 0 {
        return "Ctx".to_string();
    }
    let n = str_of(code, construct.name);
    if n.is_empty() {
        "Ctx".to_string()
    } else {
        n.to_string()
    }
}

/// `_enum_pseudo`: a Haxe `enum` declaration for the `Type::Enum` at type
/// index `ty`.
///
/// `tt` is the image's [`crate::opt::util::TypeTable`] (shared by bulk
/// callers); a standalone call builds one.
pub fn decompile_enum_text(code: &Bytecode, ty: RefType) -> String {
    decompile_enum_text_tt(code, ty, crate::opt::util::TypeTable::new(code))
}

/// [`decompile_enum_text`] with a caller-provided type table.
pub fn decompile_enum_text_tt(code: &Bytecode, ty: RefType, tt: crate::opt::util::TypeTable) -> String {
    let Type::Enum {
        name,
        global,
        constructs,
    } = &code.types[ty.0]
    else {
        return String::new();
    };
    let (name, global, constructs) = (*name, *global, constructs.clone());
    // `type_name` only consults `ctx.code`/`ctx.ty`; a stand-in function/IR
    // is safe (same trick as `decompile_class_text`).
    let dummy_func = hlbc::types::Function {
        t: RefType(0),
        findex: RefFun(0),
        regs: Vec::new(),
        ops: Vec::new(),
        debug_info: None,
        assigns: None,
        name: RefString(0),
        parent: None,
    };
    let dummy_ir = Ir::default();
    let ctx = Ctx::new(code, &dummy_func, &dummy_ir, tt);
    enum_pseudo(code, &ctx, ty.0, name, global, &constructs, None)
}

/// `_enum_pseudo` with the type-table index known (anonymous enums need it
/// for `__ClosureCtx_{i}` and the erased-array slot keys).
fn enum_pseudo(
    code: &Bytecode,
    ctx: &Ctx,
    ti: usize,
    name: RefString,
    _global: hlbc::types::RefGlobal,
    constructs: &[EnumConstruct],
    name_override: Option<&str>,
) -> String {
    let enum_name = match name_override {
        Some(n) => n.to_string(),
        None => {
            if name.0 != 0 {
                destaticify(str_of(code, name))
            } else {
                // `ti` is this enum's `code.types` index — crashlink's
                // `type_index_of`.
                format!("__ClosureCtx_{ti}")
            }
        }
    };
    // `@:` metadata registered under the enum's raw name.
    let meta = if name.0 != 0 {
        recovery::metadata_for_name(code, str_of(code, name))
    } else {
        None
    };
    let type_meta = meta
        .as_ref()
        .map(|m| recovery::render_entries(&m.type_))
        .unwrap_or_default();
    let mut lines = vec![format!("{type_meta}enum {enum_name} {{")];
    let slots = erased_array_slots(code);
    for (index, construct) in constructs.iter().enumerate() {
        let cname = enum_construct_name(code, name.0, constructs, index);
        let member_meta = meta
            .as_ref()
            .and_then(|m| m.fields.get(&cname))
            .map(recovery::render_entries)
            .unwrap_or_default();
        let mut params = Vec::new();
        for (i, pty) in construct.params.iter().enumerate() {
            // An erased `Array<T>` parameter typed by the arrays the image
            // builds the constructor with.
            let elem = slots.get(&ArraySlot::Enum(ti, index, i)).copied();
            let ptype_name = match elem {
                Some(e) => format!("Array<{}>", boxed_element_annotation(code, e)),
                None => type_name(ctx, *pty),
            };
            params.push(format!("arg{i}: {ptype_name}"));
        }
        if params.is_empty() {
            lines.push(format!("    {member_meta}{cname};"));
        } else {
            lines.push(format!("    {member_meta}{cname}({});", params.join(", ")));
        }
    }
    lines.push("}".to_string());
    lines.join("\n")
}

// ---------------------------------------------------------------------------
// Member classification
// ---------------------------------------------------------------------------

/// Whether `fun` touches the implicit `this` register (crashlink's
/// `has_this`: constructors, or any `GetThis`/`SetThis` op).
fn uses_this(fun: &hlbc::types::Function) -> bool {
    fun.ops
        .iter()
        .any(|op| matches!(op, Opcode::GetThis { .. } | Opcode::SetThis { .. }))
}

/// Whether `fun` should render as an instance member (no `static` prefix).
///
/// - `is_proto`: reached through the half's `protos` (virtual dispatch slot).
/// - `is_bound`: reached through the half's `bindings` (function-valued
///   field). On the static half these are static methods — except functions
///   that are really instance-shaped: a proto also listed as a binding, the
///   `__constructor__`, or a function whose first register is its owner type
///   (`Function::is_method`, which also covers `_Impl_` extension bindings
///   whose first parameter is the extended value).
fn is_instance_member(
    code: &Bytecode,
    fun: &hlbc::types::Function,
    is_proto: bool,
    is_bound: bool,
) -> bool {
    if is_proto {
        return true;
    }
    if !is_bound {
        return uses_this(fun);
    }
    fun.is_method() || &*fun.name(code) == "__constructor__"
}

// ---------------------------------------------------------------------------
// Fields
// ---------------------------------------------------------------------------

/// Names of the fields of `obj` that `bindings` turn into functions; those
/// slots are methods, not `var` declarations (crashlink `gather_fields`).
fn bound_field_names(code: &Bytecode, obj: &TypeObj) -> HashSet<String> {
    let mut names = HashSet::new();
    for fid in obj.bindings.keys() {
        if let Some(field) = obj.fields.get(fid.0) {
            names.insert(str_of(code, field.name).to_string());
        }
    }
    names
}

/// Index of `field` in the flattened `obj.fields` list (parent fields first,
/// own fields last), for the `__hidden{index}` fallback name of unnamed
/// slots (crashlink `_obj_field_name`).
fn flat_field_index(obj: &TypeObj, field: &hlbc::types::ObjField) -> usize {
    obj.fields
        .iter()
        .position(|f| std::ptr::eq(f, field))
        .unwrap_or(0)
}

/// Whether a field is a nameless compiler slot (an unnamed `Virtual` or
/// `Abstract`-typed field, e.g. HL's per-interface dispatch cache) that
/// source cannot declare.
fn is_hidden_field(code: &Bytecode, name: &str, ty: RefType) -> bool {
    name.is_empty()
        && matches!(code.get(ty), Type::Virtual { .. } | Type::Abstract { .. })
}

/// crashlink `interfaces.refine` for a field: when the field's map node was
/// recovered as holding a specific interface, the declaration spells the
/// interface instead of the erased shape. `interface_at` wants
/// `(declaring-class ti, own-field slot)`; the flattened `owner.fields`
/// index is mapped back to its declaring class by walking the chain
/// root-first (parent fields come first).
fn field_interface_name(code: &Bytecode, img: &ImageInfo, owner: &TypeObj, field_name: &str) -> Option<String> {
    let flat = owner.fields.iter().position(|f| str_of(code, f.name) == field_name)?;
    // `obj_chain` is root-first; each class contributes its `own_fields`.
    let mut acc = 0usize;
    let mut found: Option<(&TypeObj, usize)> = None;
    for o in obj_chain(code, owner) {
        if flat < acc + o.own_fields.len() {
            found = Some((o, flat - acc));
            break;
        }
        acc += o.own_fields.len();
    }
    let (declaring, own_idx) = found?;
    let dti = ti_of_obj(img, code, declaring)?;
    let node = recovery::NodeKey(3, dti as u32, own_idx as u32);
    let itf_idx = recovery::interface_at(code, node)?;
    Some(destaticify(&img.interfaces[itf_idx].name))
}

/// Refine a field's rendered annotation the way `_class_body` does:
/// `refine_map(value_type(field_node))`, then the recovered interface name,
/// then the erased-`Array<Dynamic>` element recovery is skipped (it needs
/// `recover_methods_element_types`, which class rendering doesn't run).
fn field_annotation(
    code: &Bytecode,
    img: &ImageInfo,
    ctx: &Ctx,
    owner_ti: Option<usize>,
    owner: &TypeObj,
    name: &str,
    ty: RefType,
) -> String {
    let mut ann = type_name(ctx, ty);
    if let Some(oti) = owner_ti {
        let node = typeargs::field_node(code, RefType(oti), name);
        ann = typeargs::refine_map(&ann, typeargs::value_type(code, node.as_ref()).as_deref());
    }
    if let Some(iface) = field_interface_name(code, img, owner, name) {
        ann = iface;
    }
    ann
}

/// `var name: Type;` / `static var name: Type;` lines for one class half's
/// own fields, skipping binding-backed function slots and hidden slots.
/// Returns whether anything was emitted.
#[allow(clippy::too_many_arguments)]
fn render_fields(
    code: &Bytecode,
    img: &ImageInfo,
    ctx: &Ctx,
    obj: &TypeObj,
    owner_ti: Option<usize>,
    dynamic: Option<&TypeObj>,
    meta_owner: Option<&TypeObj>,
    is_static: bool,
    out: &mut Out,
) -> bool {
    let bound = bound_field_names(code, obj);
    let mut any = false;
    for field in &obj.own_fields {
        let raw = str_of(code, field.name);
        if bound.contains(raw) || is_hidden_field(code, raw, field.t) {
            continue;
        }
        let fallback;
        let name = if raw.is_empty() {
            fallback = format!("__hidden{}", flat_field_index(obj, field));
            fallback.as_str()
        } else {
            raw
        };
        let mut ann = field_annotation(code, img, ctx, owner_ti, obj, name, field.t);
        // crashlink `generic.slot_in`: a slot that is a type parameter of
        // the class renders as the parameter name, not its erased type.
        if let Some(slot_ty) = typeargs::class_generic_slot_in(
            code,
            dynamic.unwrap_or(obj),
            &typeargs::cg_field_slot(dynamic.unwrap_or(obj), name),
        ) {
            ann = slot_ty;
        }
        // `@:packed` on Packed-typed fields (crashlink `_class_body`).
        let packed = matches!(code.get(field.t), Type::Packed(_));
        let meta = member_meta(code, meta_owner, name, is_static)
            + if packed { "@:packed " } else { "" };
        if is_static {
            // Static fields: `public static var name: T;` (initializer
            // recovery is not ported).
            out.line(&format!(
                "{meta}public static var {}: {ann};",
                ident(name)
            ));
        } else {
            out.line(&field_declaration(code, dynamic, name, &ann, &meta));
        }
        any = true;
    }
    any
}

// ---------------------------------------------------------------------------
// Methods
// ---------------------------------------------------------------------------

/// A class member awaiting rendering: its `findex`, whether it is an
/// instance member, and the bare member name (for `@:` member metadata).
struct Member {
    fun: RefFun,
    is_instance: bool,
    /// Bare member name (`__constructor__` for constructors, `_new` for
    /// abstract constructors) — the `meta.fields`/`meta.statics` key.
    member_name: String,
}

/// Collect the methods of one class half: `protos` (virtual dispatch slots)
/// and `bindings` (functions bound to fields — constructors and, on the
/// static half, static methods), deduplicated by `findex` with protos
/// winning, mirroring crashlink's `gather_methods`.
fn gather_members(
    code: &Bytecode,
    obj: &TypeObj,
    seen: &mut HashSet<usize>,
    out: &mut Vec<Member>,
) {
    let mut push = |fun: RefFun, is_proto: bool, is_bound: bool| {
        let Some(f) = fun.as_fn(code) else { return };
        if !seen.insert(fun.0) {
            return;
        }
        let member_name = {
            let n = str_of(code, f.name);
            if n.is_empty() || n == "<none>" {
                // Binding-backed members take the field name.
                obj.bindings
                    .iter()
                    .find(|(_, v)| **v == fun)
                    .and_then(|(fid, _)| obj.fields.get(fid.0))
                    .map(|f| str_of(code, f.name).to_string())
                    .unwrap_or_else(|| n.to_string())
            } else {
                n.to_string()
            }
        };
        out.push(Member {
            fun,
            is_instance: is_instance_member(code, f, is_proto, is_bound),
            member_name,
        });
    };
    for proto in &obj.protos {
        push(proto.findex, true, false);
    }
    let mut bound: Vec<RefFun> = obj.bindings.values().copied().collect();
    bound.sort_by_key(|f| f.0);
    for fun in bound {
        push(fun, false, true);
    }
}

/// Render one function's decompiled text as a class member: `static `
/// prefix for static members, `__constructor__` renamed to `new`, abstract
/// constructors (`_new`) renamed to `new`, and the `@:` member-metadata
/// prefix on the signature line. Every line is re-indented under the class
/// body (the function renderer emits at indent 0).
fn render_member_text(
    code: &Bytecode,
    caches: &ImageCaches,
    m: &Member,
    meta: &str,
    abstract_ctor: bool,
    force_instance: bool,
    out: &mut Out,
) {
    let FunPtr::Fun(fun) = code.get(m.fun) else {
        return;
    };
    let abs_inst = is_abstract_instance(code, fun);
    // Abstract instance methods take the value as leading argument: render
    // with `parent` pointing at register 0's type so `is_method()` (and the
    // `this` parameter skip) applies. `containing_obj` then resolves a
    // non-Obj parent to `None`, which only drops override/dynamic keywords
    // crashlink also suppresses for abstract members.
    let mut owned_func;
    let func: &hlbc::types::Function = if abstract_ctor || abs_inst {
        owned_func = fun.clone();
        if owned_func.regs.first().is_some() {
            owned_func.parent = Some(owned_func.regs[0]);
        }
        &owned_func
    } else {
        fun
    };
    let mut text = decompile_function_with(code, func, caches);
    if abs_inst {
        // crashlink renames the leading value parameter's local to `this`;
        // our lifter named it synthetically (`var0`, ...). Learn the name
        // from a throwaway lift and substitute it in the rendered text.
        let this_name = abstract_this_name(code, caches, fun);
        if let Some(old) = this_name {
            if old != "this" {
                text = replace_word(&text, &old, "this");
            }
        }
    }
    let is_ctor = &*fun.name(code) == "__constructor__" || abstract_ctor;
    let is_instance = m.is_instance || force_instance;
    let mut first = true;
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        // Member markers (`static `, `__constructor__`/`_new` -> `new`,
        // metadata) apply to the signature line only.
        let mut owned;
        let rendered = if first {
            first = false;
            let trimmed = line.trim_start();
            // `__constructor__`/`_new` may carry modifiers (`inline function
            // __constructor__`): match them as words, not prefixes.
            let is_ctor_header = is_ctor
                && trimmed
                    .split(|c: char| !(c.is_alphanumeric() || c == '_'))
                    .any(|w| w == "__constructor__" || w == "_new");
            let mut body: String;
            if is_ctor_header {
                body = String::with_capacity(line.len() + 8);
                if !is_instance {
                    body.push_str("static ");
                }
                let replaced = trimmed
                    .replacen("__constructor__", "new", 1)
                    .replacen("_new", "new", 1);
                body.push_str(&replaced);
            } else if !is_instance
                && trimmed
                    .split(|c: char| c == '(' || c == ' ')
                    .any(|w| w == "function")
            {
                // `function` may carry modifiers (`inline function`); `static`
                // still leads the declaration.
                body = String::with_capacity(line.len() + 7);
                body.push_str("static ");
                body.push_str(line);
            } else {
                body = line.to_string();
            }
            // `@:` member metadata prefixes the declaration.
            if !meta.is_empty() {
                owned = String::with_capacity(meta.len() + body.len());
                owned.push_str(meta);
                owned.push_str(body.trim_start());
                owned.as_str()
            } else {
                owned = body;
                owned.as_str()
            }
        } else {
            line
        };
        out.line(rendered);
    }
}

/// The rendered local name of register 0 in `fun`'s lifted IR — the name an
/// abstract instance method's leading value parameter got (`var0`, ...).
/// Used to substitute `this` after rendering (crashlink renames the local).
fn abstract_this_name(code: &Bytecode, caches: &ImageCaches, fun: &hlbc::types::Function) -> Option<String> {
    if fun.t.as_fun(code).is_none() {
        return None;
    }
    let mut ir = crate::lift::lift_with(code, fun, &caches.image);
    crate::opt::optimize_with(code, fun, &mut ir, caches.tt);
    ir.locals
        .iter()
        .find(|l| l.version == 0 && l.reg == 0)
        .map(|l| l.name.to_string())
}

/// Replace whole-word occurrences of `from` with `to` (ASCII identifiers).
fn replace_word(text: &str, from: &str, to: &str) -> String {
    if from.is_empty() || from == to {
        return text.to_string();
    }
    let bytes = text.as_bytes();
    let f = from.as_bytes();
    let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < bytes.len() {
        if i + f.len() <= bytes.len() && &bytes[i..i + f.len()] == f {
            let before_ok = i == 0 || !is_ident(bytes[i - 1]);
            let after = i + f.len();
            let after_ok = after >= bytes.len() || !is_ident(bytes[after]);
            if before_ok && after_ok {
                out.push_str(to);
                i = after;
                continue;
            }
        }
        // Copy one UTF-8 char.
        let len = utf8_len(bytes[i]);
        out.push_str(&text[i..i + len]);
        i += len;
    }
    out
}

fn utf8_len(b: u8) -> usize {
    if b < 0x80 {
        1
    } else if b >> 5 == 0b110 {
        2
    } else if b >> 4 == 0b1110 {
        3
    } else {
        4
    }
}

/// Whether `fun` is an instance method of an abstract (`abstracts.
/// abstract_of_function` + membership in `instance`, minus the constructor).
fn is_abstract_instance(code: &Bytecode, fun: &hlbc::types::Function) -> bool {
    let Some(ai) = recovery::abstract_of_function(code, fun) else {
        return false;
    };
    let img = recovery::image(code);
    let abs = &img.abstracts[ai];
    abs.instance.contains(&fun.findex)
        && abs.constructor != Some(fun.findex)
}

/// Render a native bound to a class field as a signature stub; natives have
/// no bytecode body to decompile.
fn render_native_stub(code: &Bytecode, ctx: &Ctx, n: &Native, is_instance: bool, out: &mut Out) {
    let name = ident(&str_of(code, n.name).to_string());
    let (args, ret) = n
        .t
        .as_fun(code)
        .map(|f| (f.args.clone(), f.ret))
        .unwrap_or_default();
    let params = args
        .iter()
        .enumerate()
        .map(|(i, t)| format!("arg{i}: {}", type_name(ctx, *t)))
        .collect::<Vec<_>>()
        .join(", ");
    let ret = if ret.is_void() {
        String::new()
    } else {
        format!(": {}", type_name(ctx, ret))
    };
    let static_prefix = if is_instance { "" } else { "static " };
    out.line(&format!("{static_prefix}function {name}({params}){ret};"));
}

// ---------------------------------------------------------------------------
// Interface rendering (`_interface_pseudo`)
// ---------------------------------------------------------------------------

/// `_interface_pseudo`: an interface declaration from the type its values
/// have — a member per virtual field, `function` for function-typed ones.
fn interface_pseudo(
    code: &Bytecode,
    img: &ImageInfo,
    ctx: &Ctx,
    itf: &InterfaceInfo,
    class_name: &str,
    out: &mut Out,
) {
    let dynamic_names = recovery::dynamic_members(code, itf.virtual_ti);
    // Member names inherited from parent interfaces are not redeclared.
    let mut inherited: HashSet<String> = HashSet::new();
    for &p in &itf.parents {
        for f in virtual_field_names(code, img.interfaces[p].virtual_ti) {
            inherited.insert(f);
        }
    }
    let mut header = format!("interface {class_name}");
    for &p in &itf.parents {
        header.push_str(&format!(" extends {}", destaticify(&img.interfaces[p].name)));
    }
    header.push_str(" {");
    // `_rtti_type_meta` prefixes the declaration.
    out.line(&format!("{}{}", type_meta_of_interface(code, itf), header));
    out.indent();

    let Type::Virtual { fields } = &code.types[itf.virtual_ti] else {
        out.dedent();
        out.line("}");
        return;
    };
    let props = interface_properties(code, itf);
    let prop_names: HashSet<&str> = props.iter().map(|(n, _, _)| n.as_str()).collect();
    for member in fields {
        let member_name = str_of(code, member.name);
        if inherited.contains(member_name) {
            continue;
        }
        let mty = member.t;
        let meta = interface_member_meta(code, itf, member_name);
        let is_fun = matches!(code.types[mty.0], Type::Fun(_) | Type::Method(_));
        if is_fun {
            let f = match &code.types[mty.0] {
                Type::Fun(f) | Type::Method(f) => f,
                _ => unreachable!(),
            };
            let params = f
                .args
                .iter()
                .enumerate()
                .map(|(i, a)| format!("a{i}: {}", type_name(ctx, *a)))
                .collect::<Vec<_>>()
                .join(", ");
            let ret = type_name(ctx, f.ret);
            let kw = if dynamic_names.iter().any(|n| n == member_name) {
                "dynamic "
            } else {
                ""
            };
            out.line(&format!("{meta}{kw}function {member_name}({params}): {ret};"));
        } else {
                let ann = type_name(ctx, mty);
                if prop_names.contains(member_name) {
                    let (_, setter, _) = props.iter().find(|(n, _, _)| n == member_name).unwrap();
                    out.line(&format!(
                        "{meta}var {member_name}(get, {}): {ann};",
                        if *setter { "set" } else { "never" }
                    ));
                } else {
                    // A stored property on an implementor keeps its access.
                    let access = itf
                        .implementors
                        .iter()
                        .filter_map(|&ti| code.types[ti].get_type_obj())
                        .find_map(|o| {
                            let a = stored_property(code, Some(o), member_name);
                            (!a.is_empty()).then_some(a)
                        })
                        .unwrap_or_default();
                    if access.is_empty() {
                        out.line(&format!("{meta}var {member_name}: {ann};"));
                    } else {
                        out.line(&format!("{meta}var {member_name}{access}: {ann};"));
                    }
                }
        }
    }
    out.dedent();
    out.line("}");
}

/// Field names of a `Type::Virtual` type index.
fn virtual_field_names(code: &Bytecode, virtual_ti: usize) -> Vec<String> {
    match &code.types[virtual_ti] {
        Type::Virtual { fields } => fields.iter().map(|f| str_of(code, f.name).to_string()).collect(),
        _ => Vec::new(),
    }
}

/// `_rtti_type_meta` for an interface: metadata registered under the
/// interface's name.
fn type_meta_of_interface(code: &Bytecode, itf: &InterfaceInfo) -> String {
    recovery::metadata_for_name(code, &itf.name)
        .map(|m| recovery::render_entries(&m.type_))
        .unwrap_or_default()
}

/// `_rtti_member_meta` for an interface member: `meta.fields[member]` of the
/// metadata registered under the interface's name.
fn interface_member_meta(code: &Bytecode, itf: &InterfaceInfo, member: &str) -> String {
    recovery::metadata_for_name(code, &itf.name)
        .and_then(|m| m.fields.get(member).map(recovery::render_entries))
        .unwrap_or_default()
}

// ---------------------------------------------------------------------------
// Anonymous closure helpers (`_prepare_closures`'s emitted `__anon_N`s)
// ---------------------------------------------------------------------------

/// Collect anonymous functions referenced by a rendered class body: every
/// `Const::Fun`/`BoundClosure` in the members' IRs whose function has no
/// member name (crashlink `_collect_anonymous_functions`, transitively).
fn collect_anonymous(code: &Bytecode, members: &[Member], caches: &ImageCaches) -> Vec<RefFun> {
    let mut found: Vec<RefFun> = Vec::new();
    let mut seen: HashSet<usize> = HashSet::new();
    let mut pending: Vec<hlbc::types::Function> = Vec::new();
    for m in members {
        if let FunPtr::Fun(f) = code.get(m.fun) {
            pending.push(f.clone());
        }
    }
    while let Some(func) = pending.pop() {
        let mut ir = crate::lift::lift_with(code, &func, &caches.image);
        crate::opt::optimize_with(code, &func, &mut ir, caches.tt);
        // `anonymous_fun_refs` walks reachable statements for `Const::Fun`/
        // `BoundClosure` values (crashlink `_collect_anonymous_functions`).
        for fun in crate::render::calls::anonymous_fun_refs(code, &ir) {
            if seen.insert(fun.0) {
                found.push(fun);
                if let FunPtr::Fun(f) = code.get(fun) {
                    pending.push(f.clone());
                }
            }
        }
    }
    found.sort_by_key(|f| f.0);
    found
}

/// Render the `__anon_{findex}` helper declarations crashlink emits for
/// anonymous closures a class references but didn't inline. Each renders
/// `private static function __anon_N(...)` via the normal function
/// renderer with the name overridden textually.
fn render_anon_helpers(
    code: &Bytecode,
    caches: &ImageCaches,
    anon: &[RefFun],
    methods_text: &str,
    out: &mut Out,
) {
    for &fun in anon {
        let FunPtr::Fun(f) = code.get(fun) else { continue };
        // Adapter stubs whose signature isn't a `TypeFun` would panic in
        // `render_function` (`func.ty()`); they have no body worth
        // declaring anyway.
        if f.t.as_fun(code).is_none() {
            continue;
        }
        let text = decompile_function_with(code, f, caches);
        let mut first = true;
        for line in text.lines() {
            if line.trim().is_empty() {
                continue;
            }
            if first {
                first = false;
                let trimmed = line.trim_start();
                // `function f123(` or `function <anon>(` → `private static
                // function __anon_{findex}(`. The function renderer names
                // unnamed functions `f{findex}`.
                // The signature may read `static function`, `function`, or
                // carry modifiers; normalize to `private static function
                // __anon_{findex}(...)`.
                if let Some(pos) = trimmed.find("function ") {
                    let rest = &trimmed[pos + "function ".len()..];
                    let fname_end = rest.find('(').unwrap_or(rest.len());
                    out.line(&format!(
                        "private static function __anon_{}{}",
                        fun.0, &rest[fname_end..]
                    ));
                } else {
                    out.line(&format!("private static {trimmed}"));
                }
            } else {
                out.line(line);
            }
        }
        let _ = methods_text;
        out.line("");
    }
}

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

/// Decompile a whole class: interface/abstract/class header with recovered
/// `@:` metadata, `implements` clauses and generic parameters, static +
/// instance fields (property accessors included), interface-required
/// property stubs, every method, anonymous-closure helpers, and deferred
/// anonymous enum declarations, sharing one [`ImageCaches`].
///
/// Accepts either half of a class pair: a dynamic (`Type::Obj`) type picks up
/// its static counterpart through [`TypeObj::get_static_type`]; a static
/// (`$Name`) type renders its own members plus the instance half found by
/// scanning for the dynamic type whose global resolves back to it. Enum
/// types (`Type::Enum`) are algebraic data — use [`decompile_enum_text`].
pub fn decompile_class_text(code: &Bytecode, obj: &TypeObj) -> String {
    let caches = ImageCaches::build(code);
    let img = recovery::image(code);

    // Normalize to (dynamic, static) halves like crashlink's `_obj_pair`.
    // `get_static_type` resolves the class global; it only counts as the
    // static half when it really is a `$`-named storage object. Which half
    // `obj` is is told by its own name: static storage objects end in `$Name`.
    let static_of = |o: &TypeObj| {
        o.get_static_type(code)
            .filter(|st| is_static_name(str_of(code, st.name)))
    };
    let (dynamic, static_half) = if is_static_name(str_of(code, obj.name)) {
        // `obj` is the static half: find the dynamic type whose static
        // counterpart is `obj`.
        let dyn_obj = code.types.iter().find_map(|t| {
            let o = t.get_type_obj()?;
            if is_static_name(str_of(code, o.name)) {
                return None;
            }
            static_of(o)
                .filter(|st| std::ptr::eq(*st, obj))
                .map(|_| o)
        });
        (dyn_obj, Some(obj))
    } else {
        (Some(obj), static_of(obj))
    };
    let primary = dynamic.unwrap_or(obj);
    let class_name = destaticify(str_of(code, primary.name));

    // A context for `type_name` on signatures; the type renderer only
    // consults `ctx.code`/`ctx.ty`, never `func`/`ir`, so an empty
    // function/IR stand-in is safe.
    let dummy_func = hlbc::types::Function {
        t: RefType(0),
        findex: RefFun(0),
        regs: Vec::new(),
        ops: Vec::new(),
        debug_info: None,
        assigns: None,
        name: RefString(0),
        parent: None,
    };
    let dummy_ir = Ir::default();
    let ctx = Ctx::new(code, &dummy_func, &dummy_ir, caches.tt);

    // Interfaces render as `interface`, not `class` (crashlink `_class_body`
    // early-returns `_interface_pseudo`).
    if let Some(ii) = recovery::interface_of(code, primary) {
        let mut out = Out::new();
        let itf = img.interfaces[ii].clone();
        interface_pseudo(code, &img, &ctx, &itf, &class_name, &mut out);
        return out.buf;
    }

    // Abstract recovery: the declaration line is replaced by
    // `abstract Name(T) from T to T` (crashlink `abstract.header`).
    let abstract_idx = recovery::abstract_of(code, primary);
    let abs_info = abstract_idx.map(|i| img.abstracts[i].clone());

    // Header: `{type_meta}{struct_meta}class {name}{<params>}` — or the
    // abstract header which replaces it entirely (crashlink keeps only
    // `private` + abstract.header, dropping type/struct meta).
    let mut header = if let Some(abs) = &abs_info {
        let _ = abs;
        String::new() // filled below once `underlying` is rendered
    } else {
        let mut h = String::new();
        h.push_str(&type_meta(code, primary));
        h.push_str(struct_meta(&img, code, primary));
        h.push_str(&format!("class {class_name}"));
        // Class-generic parameters (`class Box<T>`).
        if let Some(d) = dynamic {
            let params = typeargs::class_generic_params(code, d);
            if !params.is_empty() {
                h.push_str(&format!("<{}>", params.join(", ")));
            }
        }
        h
    };
    if let Some(abs) = &abs_info {
        let underlying = abs
            .underlying
            .map(|t| type_name(&ctx, t))
            .unwrap_or_else(|| "Dynamic".to_string());
        // `abstract.header(code, None)`: `abstract Declared(U) from U to U`
        // — the declared name, not the class's (module is always None here).
        header = format!(
            "abstract {}({underlying}) from {underlying} to {underlying}",
            abs.declared
        );
    }
    // `extends` + recovered super type arguments.
    if let Some(d) = dynamic {
        if let Some(sup) = d.super_ {
            if let Some(so) = sup.as_obj(code) {
                let sn = destaticify(str_of(code, so.name));
                if !sn.is_empty() && sn != class_name {
                    header.push_str(&format!(" extends {sn}"));
                    let sargs = typeargs::class_generic_supers(code, d);
                    if !sargs.is_empty() {
                        header.push_str(&format!("<{}>", sargs.join(", ")));
                    }
                }
            }
        }
    }
    header.push_str(&implements_clause(code, &img, dynamic));
    header.push_str(" {");

    // Gather members of both halves before rendering so anonymous closures
    // can be collected for helper emission.
    let mut members: Vec<Member> = Vec::new();
    let mut seen: HashSet<usize> = HashSet::new();
    if let Some(dyn_obj) = dynamic {
        gather_members(code, dyn_obj, &mut seen, &mut members);
    }
    if let Some(st) = static_half {
        gather_members(code, st, &mut seen, &mut members);
    }

    // Anonymous enums this class's rendered body references are declared
    // before the header (crashlink `deferred_enums`). Collected after the
    // body renders; emitted by prepending.
    let mut body = Out::new();

    // Fields: static half first, then instance fields (crashlink emits
    // `static_fields` before `fields`). Meta owner is the dynamic half for
    // both (crashlink `_rtti_member_meta(code, ir_class.dynamic, ...)`).
    let meta_owner = dynamic.or(static_half);
    let mut fields_done = false;
    if let Some(st) = static_half {
        let sti = ti_of_obj(&img, code, st);
        fields_done |= render_fields(
            code, &img, &ctx, st, sti, dynamic, meta_owner, true, &mut body,
        );
    }
    if let Some(dyn_obj) = dynamic {
        let dti = ti_of_obj(&img, code, dyn_obj);
        fields_done |= render_fields(
            code, &img, &ctx, dyn_obj, dti, dynamic, meta_owner, false, &mut body,
        );
    }
    if fields_done {
        body.line("");
    }

    // Interface-required property stubs (`_implemented_properties`).
    let props = implemented_properties(code, &img, &ctx, dynamic);
    if !props.is_empty() {
        for line in &props {
            body.line(line);
        }
        body.line("");
    }

    // Abstract properties (`abstract.properties` block).
    if let Some(abs) = &abs_info {
        if !abs.properties.is_empty() {
            for prop in &abs.properties {
                let read = if prop.getter.is_some() { "get" } else { "never" };
                let write = if prop.setter.is_some() { "set" } else { "never" };
                let ann = type_name(&ctx, prop.ty);
                body.line(&format!(
                    "public var {}({read}, {write}): {ann};",
                    ident(&prop.name)
                ));
            }
            body.line("");
        }
    }

    // Methods: statics first, then instance methods (crashlink
    // `static_methods` + `methods` order). `@:` member metadata prefixes
    // each signature; abstract constructors render as `new`.
    let mut need_sep = false;
    for want_static in [true, false] {
        for m in members.iter().filter(|m| m.is_instance != want_static) {
            if need_sep {
                body.line("");
            }
            need_sep = true;
            let meta = member_meta(code, meta_owner, &m.member_name, !m.is_instance);
            let abstract_ctor = abs_info
                .as_ref()
                .is_some_and(|a| a.constructor == Some(m.fun));
            let force_instance = !abstract_ctor
                && code
                    .get(m.fun)
                    .as_fn()
                    .is_some_and(|f| is_abstract_instance(code, f));
            match code.get(m.fun) {
                FunPtr::Fun(_) => render_member_text(
                    code,
                    &caches,
                    m,
                    &meta,
                    abstract_ctor,
                    force_instance,
                    &mut body,
                ),
                FunPtr::Native(n) => {
                    render_native_stub(code, &ctx, n, m.is_instance, &mut body);
                }
            }
        }
    }

    // Anonymous closure helpers (`__anon_{findex}` private statics) for
    // closures the members reference but didn't inline.
    let anon = collect_anonymous(code, &members, &caches);
    if !anon.is_empty() {
        let methods_text = body.buf.clone();
        let mut helpers = Out::new();
        render_anon_helpers(code, &caches, &anon, &methods_text, &mut helpers);
        if !helpers.buf.trim().is_empty() {
            body.line("");
            for line in helpers.buf.lines() {
                body.line(line);
            }
        }
    }

    // Deferred anonymous enums: `__ClosureCtx_N` names still referenced by
    // the rendered body get their `enum` declaration before the header.
    let mut deferred: Vec<usize> = Vec::new();
    {
        let text = format!("{}{}", body.buf, header);
        let mut idx = 0usize;
        while let Some(at) = text[idx..].find("__ClosureCtx_") {
            let start = idx + at + "__ClosureCtx_".len();
            let digits: String = text[start..]
                .chars()
                .take_while(|c| c.is_ascii_digit())
                .collect();
            if let Ok(n) = digits.parse::<usize>() {
                if !deferred.contains(&n) {
                    deferred.push(n);
                }
            }
            idx = start + digits.len();
        }
    }
    deferred.sort_unstable();

    let mut out_buf = String::new();
    for &ti in &deferred {
        if let Type::Enum { name, global, constructs } = code.types[ti].clone() {
            let text = enum_pseudo(
                code,
                &ctx,
                ti,
                name,
                global,
                &constructs,
                Some(&format!("__ClosureCtx_{ti}")),
            );
            out_buf.push_str(&text);
            out_buf.push_str("\n\n");
        }
    }
    out_buf.push_str(&header);
    out_buf.push('\n');
    // Member lines are emitted at indent 0 by the function renderer; the
    // class body indents them one level (blank lines stay blank).
    let body_text = body.buf.trim_end().to_string();
    for line in body_text.lines() {
        if line.trim().is_empty() {
            out_buf.push('\n');
        } else {
            out_buf.push_str("    ");
            out_buf.push_str(line);
            out_buf.push('\n');
        }
    }
    out_buf.push_str("}\n");
    out_buf
}
