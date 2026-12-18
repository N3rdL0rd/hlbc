//! Call rendering: `Expr::Call` for every [`CallKind`], the `_call_args`
//! argument machinery (PosInfos elision, per-parameter casts, `hl.Ref`
//! handling, optional-argument omission), and the std/constructor/instance
//! rewrites crashlink applies to call targets.
//!
//! Port of crashlink `pseudo/render.py`'s `IRCall` branch, `_call_args`,
//! `_elided_position`, `_rewrite_constructor_call`, `_try_instance_method_call`,
//! `_is_super_call`, `_containing_class_*`, `pseudo/naming.py`'s std-call
//! naming, `pseudo/closures.py`'s `_is_lambda_text`, `pseudo/casts.py`'s
//! dynamic-cast helpers, and `stdlib/natives.py`/`stdlib/private.py` tables.
//!
//! Deliberate degradations (infrastructure not yet ported): abstract-member
//! calls (`abstracts` module), `_calls_into_another_class` erased-array casts,
//! callee default-argument substitution, `_null_guarded_ref_source`, and
//! `_cast_erased_array` all fall back to the plain `callee(args)` rendering.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};

use hlbc::opcodes::Opcode;
use hlbc::types::{FunPtr, RefType, Type};
use hlbc::Resolve;

use crate::ir::{CallKind, Const, Expr, ExprId, LocalId, PosValue, Stmt, StmtId};
use crate::opt::util::{expr_type, strip_casts};
use crate::typeargs;

use super::expr::render_expr;
use super::{Ctx, Out};

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

/// `core.destaticify`: strip the static `$` marker and a leading-`_` module.
fn destaticify(s: &str) -> String {
    let (path, name) = match s.rfind('.') {
        Some(i) => (&s[..i], &s[i + 1..]),
        None => ("", s),
    };
    let name = name.strip_prefix('$').unwrap_or(name);
    let path = if path.starts_with('_') && !path.contains('.') {
        ""
    } else {
        path
    };
    if path.is_empty() {
        name.to_string()
    } else {
        format!("{path}.{name}")
    }
}

/// Bytecode string table lookup.
fn str_of(code: &hlbc::Bytecode, s: hlbc::types::RefString) -> &str {
    code.strings.get(s.0).map(|s| s.as_str()).unwrap_or("")
}

/// Escape a string for a quoted literal (port of `disasm._escape_str`);
/// `extra` names additional characters to backslash-escape.
fn escape_str(s: &str, extra: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if extra.contains(c) => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{{{:x}}}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// Render `e` into a scratch string.
fn scratch(ctx: &Ctx, e: ExprId) -> String {
    let mut o = Out::new();
    render_expr(ctx, e, &mut o);
    o.buf
}

/// crashlink's `strip` removes span markers; our renderer emits none.
fn strip(s: &str) -> &str {
    s.trim()
}

fn starts_cast(s: &str) -> bool {
    strip(s).starts_with("cast ") || strip(s).starts_with("(cast ")
}

// ---------------------------------------------------------------------------
// Function naming
// ---------------------------------------------------------------------------

/// `code.full_func_name`: `Owner.member` via the proto/binding maps;
/// `lib.name` for natives; `<none>` when unattached.
fn full_func_name(code: &hlbc::Bytecode, fun: hlbc::types::RefFun) -> String {
    match code.get(fun) {
        FunPtr::Native(n) => format!("{}.{}", code.get(n.lib), code.get(n.name)),
        FunPtr::Fun(_) => {
            for t in &code.types {
                let Some(obj) = t.get_type_obj() else { continue };
                for p in &obj.protos {
                    if p.findex == fun {
                        return format!("{}.{}", obj.name(code), code.get(p.name));
                    }
                }
                for (fid, findex) in &obj.bindings {
                    if *findex == fun {
                        if let Some(field) = obj.fields.get(fid.0) {
                            return format!("{}.{}", obj.name(code), code.get(field.name));
                        }
                    }
                }
            }
            "<none>".to_string()
        }
    }
}

/// `code.partial_func_name`: the member name only (`<none>` when unattached).
fn partial_func_name(code: &hlbc::Bytecode, fun: hlbc::types::RefFun) -> String {
    match code.get(fun) {
        FunPtr::Native(n) => code.get(n.name).to_string(),
        FunPtr::Fun(_) => {
            for t in &code.types {
                let Some(obj) = t.get_type_obj() else { continue };
                for p in &obj.protos {
                    if p.findex == fun {
                        return code.get(p.name).to_string();
                    }
                }
                for (fid, findex) in &obj.bindings {
                    if *findex == fun {
                        if let Some(field) = obj.fields.get(fid.0) {
                            return code.get(field.name).to_string();
                        }
                    }
                }
            }
            "<none>".to_string()
        }
    }
}

/// `_func_name_parts`: `(class_name, method_name)` for `Class.method`-shaped
/// functions, `None` for free functions.
fn func_name_parts(code: &hlbc::Bytecode, fun: hlbc::types::RefFun) -> Option<(String, String)> {
    let name = partial_func_name(code, fun);
    if !name.is_empty() && name != "<none>" && name.contains('.') {
        let (c, m) = name.rsplit_once('.').unwrap();
        return Some((c.to_string(), m.to_string()));
    }
    let full = full_func_name(code, fun);
    if !full.is_empty() && full != "<none>.<none>" && full.contains('.') {
        let (c, m) = full.rsplit_once('.').unwrap();
        return Some((destaticify(c), m.to_string()));
    }
    None
}

/// `func.resolve_file`: the file of the function's first debug op.
fn func_file(code: &hlbc::Bytecode, fun: hlbc::types::RefFun) -> Option<String> {
    let hlbc::types::Function { debug_info, .. } = match code.get(fun) {
        FunPtr::Fun(f) => f,
        FunPtr::Native(_) => return None,
    };
    let (file, _) = debug_info.as_ref()?.first()?;
    code.debug_file(*file).map(|s| s.to_string())
}

/// `_is_std_function`: the function's first debug file lives under `/std/`.
fn is_std_function(code: &hlbc::Bytecode, fun: hlbc::types::RefFun) -> bool {
    func_file(code, fun)
        .map(|p| p.replace('\\', "/").contains("/std/"))
        .unwrap_or(false)
}

/// `_is_constructor_call`: the function is a `__constructor__` member.
fn is_constructor_call(code: &hlbc::Bytecode, fun: hlbc::types::RefFun) -> bool {
    func_name_parts(code, fun)
        .map(|(_, m)| m == "__constructor__")
        .unwrap_or(false)
}

/// `_std_call_name`: the Haxe-qualified name of a std function
/// (`Std.random`), `None` for synthetic `__`-helpers and non-std functions.
fn std_call_name(code: &hlbc::Bytecode, fun: hlbc::types::RefFun) -> Option<String> {
    if !is_std_function(code, fun) {
        return None;
    }
    let full = full_func_name(code, fun);
    if full.is_empty() || full == "<none>.<none>" || !full.contains('.') {
        return None;
    }
    let (class_name, method_name) = full.rsplit_once('.').unwrap();
    let class_name = destaticify(class_name);
    let class_name = class_name.trim_start_matches('$');
    if method_name.starts_with("__") && method_name != "__init__" {
        return None;
    }
    Some(format!("{class_name}.{method_name}"))
}

/// `_std_func_name`: unique identifier for a std function rendered as an
/// extern stub (`StdFuncs.__std_12_foo`).
fn std_func_name(code: &hlbc::Bytecode, fun: hlbc::types::RefFun) -> String {
    let base = {
        let b = partial_func_name(code, fun);
        if b.is_empty() || b == "<none>" {
            "anon".to_string()
        } else {
            b
        }
    };
    let base = base.replace(['<', '>', '.'], "_");
    format!("__std_{}_{}", fun.0, base)
}

/// `_std_property_accessor_name`: `get_X`/`set_X` std accessors collapse to
/// the property `X`.
fn std_property_accessor_name(
    code: &hlbc::Bytecode,
    fun: hlbc::types::RefFun,
    remaining_args: usize,
) -> Option<String> {
    let parts = func_name_parts(code, fun)?;
    let name = parts.1;
    let prop = if name.starts_with("get_") && remaining_args == 0 {
        &name[4..]
    } else if name.starts_with("set_") && remaining_args == 1 {
        &name[4..]
    } else {
        return None;
    };
    if prop.is_empty() || !is_std_function(code, fun) {
        return None;
    }
    Some(prop.to_string())
}

/// `disasm.type_name` reduced to the definition name used by the alloc
/// checks (`hl.types.ArrayObj` etc.).
fn type_def_name(code: &hlbc::Bytecode, ty: RefType) -> String {
    match &code.types[ty.0] {
        Type::Obj(o) | Type::Struct(o) => o.name(code).to_string(),
        Type::Enum { name, .. } | Type::Abstract { name } => code.get(*name).to_string(),
        Type::Array => "hl.types.Array".to_string(),
        Type::DynObj => "hl.types.DynamicObj".to_string(),
        _ => String::new(),
    }
}

/// `_is_arrayobj_alloc_call`: anonymous `ArrayObj.alloc(arr)` factory.
fn is_arrayobj_alloc_call(code: &hlbc::Bytecode, fun: hlbc::types::RefFun, nargs: usize) -> bool {
    let path = match func_file(code, fun) {
        Some(p) => p.replace('\\', "/"),
        None => return false,
    };
    if !path.contains("ArrayObj.hx") {
        return false;
    }
    let FunPtr::Fun(f) = code.get(fun) else {
        return false;
    };
    let Some(sig) = code.types[f.t.0].get_type_fun() else {
        return false;
    };
    if sig.args.len() != 1 || nargs != 1 {
        return false;
    }
    type_def_name(code, sig.ret).contains("ArrayObj")
}

/// `_is_string_alloc_call`: `String.__alloc__(bytes, length)`.
fn is_string_alloc_call(code: &hlbc::Bytecode, fun: hlbc::types::RefFun, nargs: usize) -> bool {
    let path = match func_file(code, fun) {
        Some(p) => p.replace('\\', "/"),
        None => return false,
    };
    if !path.contains("String.hx") {
        return false;
    }
    if partial_func_name(code, fun) != "__alloc__" {
        return false;
    }
    let FunPtr::Fun(f) = code.get(fun) else {
        return false;
    };
    let Some(sig) = code.types[f.t.0].get_type_fun() else {
        return false;
    };
    sig.args.len() == 2 && nargs == 2
}

// ---------------------------------------------------------------------------
// Containing class / super-call analysis
// ---------------------------------------------------------------------------

/// `_method_registry` entry: `(type index of the declaring Obj/Struct,
/// member name, is_instance)`.
type RegistryEntry = (usize, String, bool);

thread_local! {
    /// findex -> registry entry, cached per `Bytecode` (keyed by address).
    static METHOD_REGISTRY: RefCell<HashMap<usize, HashMap<u32, RegistryEntry>>> =
        RefCell::new(HashMap::new());
}

fn is_static_obj(code: &hlbc::Bytecode, obj: &hlbc::types::TypeObj) -> bool {
    obj.name(code)
        .rsplit('.')
        .next()
        .is_some_and(|n| n.starts_with('$'))
}

/// Build (or fetch) the findex -> (obj, member, is_instance) registry,
/// port of `pseudo/naming.py::_method_registry`.
fn method_registry(code: &hlbc::Bytecode) -> HashMap<u32, RegistryEntry> {
    let key = code as *const hlbc::Bytecode as usize;
    if let Some(r) = METHOD_REGISTRY.with(|m| m.borrow().get(&key).cloned()) {
        return r;
    }
    let mut registry = HashMap::new();
    for (idx, t) in code.types.iter().enumerate() {
        let obj = match t {
            Type::Obj(o) | Type::Struct(o) => o,
            _ => continue,
        };
        for p in &obj.protos {
            if matches!(code.get(p.findex), FunPtr::Fun(_)) {
                registry.insert(p.findex.0 as u32, (idx, code.get(p.name).to_string(), true));
            }
        }
        for (fid, findex) in &obj.bindings {
            if matches!(code.get(*findex), FunPtr::Fun(_)) {
                if let Some(field) = obj.fields.get(fid.0) {
                    registry.insert(
                        findex.0 as u32,
                        (idx, code.get(field.name).to_string(), !is_static_obj(code, obj)),
                    );
                }
            }
        }
    }
    METHOD_REGISTRY.with(|m| m.borrow_mut().insert(key, registry.clone()));
    registry
}

/// The dynamic (instance) half of a static Obj: the Obj whose
/// `get_static_type` resolves back to it.
fn dynamic_counterpart(code: &hlbc::Bytecode, static_idx: usize) -> Option<usize> {
    for (idx, t) in code.types.iter().enumerate() {
        let obj = match t {
            Type::Obj(o) | Type::Struct(o) => o,
            _ => continue,
        };
        if is_static_obj(code, obj) {
            continue;
        }
        if let Some(st) = obj.get_static_type(code) {
            if let Some(so) = code.types[static_idx].get_type_obj() {
                if std::ptr::eq(st, so) {
                    return Some(idx);
                }
            }
        }
    }
    None
}

/// `_containing_class_for`: the (dynamic-preferred) Obj type index declaring
/// `ctx.func`, or `None` for free functions / non-instance non-ctor members.
fn containing_obj_idx(ctx: &Ctx) -> Option<usize> {
    let registry = method_registry(ctx.code);
    let (idx, name, is_instance) = registry.get(&(ctx.func.findex.0 as u32))?;
    let (idx, name, is_instance) = (*idx, name.clone(), *is_instance);
    if !is_instance && name != "__constructor__" {
        return None;
    }
    let obj = ctx.code.types[idx].get_type_obj()?;
    if is_static_obj(ctx.code, obj) {
        dynamic_counterpart(ctx.code, idx).or(Some(idx))
    } else {
        Some(idx)
    }
}

/// `_containing_class_name`: destaticified name of the containing class.
fn containing_class_name(ctx: &Ctx) -> Option<String> {
    let idx = containing_obj_idx(ctx)?;
    let obj = ctx.code.types[idx].get_type_obj()?;
    Some(destaticify(obj.name(ctx.code).as_str()))
}

/// `_is_constructor`: the function being rendered is a `__constructor__`.
fn is_constructor(ctx: &Ctx) -> bool {
    partial_func_name(ctx.code, ctx.func.findex) == "__constructor__"
}

/// `_is_super_call`: `class_name` is a strict ancestor of the containing
/// class.
fn is_super_call(ctx: &Ctx, class_name: &str) -> bool {
    let Some(idx) = containing_obj_idx(ctx) else {
        return false;
    };
    let mut cur = ctx.code.types[idx].get_type_obj().and_then(|o| o.super_);
    let mut hops = 0;
    while let Some(t) = cur {
        hops += 1;
        if hops > 64 {
            break;
        }
        let obj = match ctx.ty(t) {
            Type::Obj(o) | Type::Struct(o) => o,
            _ => break,
        };
        if destaticify(obj.name(ctx.code).as_str()) == class_name {
            return true;
        }
        cur = obj.super_;
    }
    false
}

// ---------------------------------------------------------------------------
// `_needs_receiver_parens` / `_is_lambda_text`
// ---------------------------------------------------------------------------

/// Whether `text` has an operator outside brackets and strings, so
/// `text.member` would bind to its last operand.
fn needs_receiver_parens(text: &str) -> bool {
    let text = strip(text);
    if text.starts_with('-')
        || text.starts_with('!')
        || text.starts_with('~')
        || text.starts_with("cast ")
        || text.starts_with("new ")
    {
        return true;
    }
    // Blank out string literals, then look for ` op ` at bracket depth 0.
    let mut cleaned = String::with_capacity(text.len());
    let mut depth = 0i32;
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' | '\'' => {
                cleaned.push(' ');
                let mut esc = false;
                for c2 in chars.by_ref() {
                    if esc {
                        esc = false;
                    } else if c2 == '\\' {
                        esc = true;
                    } else if c2 == c {
                        break;
                    }
                }
            }
            '(' | '[' | '{' => {
                depth += 1;
                cleaned.push(c);
            }
            ')' | ']' | '}' => {
                depth -= 1;
                cleaned.push(c);
            }
            _ if depth == 0 => cleaned.push(c),
            _ => cleaned.push(' '),
        }
    }
    let is_op = |c: char| "-+*/%<>=!&|^?:".contains(c);
    let b: Vec<char> = cleaned.chars().collect();
    let mut i = 0;
    while i + 1 < b.len() {
        if b[i].is_whitespace() {
            let mut j = i + 1;
            while j < b.len() && is_op(b[j]) {
                j += 1;
            }
            if j > i + 1 && j < b.len() && b[j].is_whitespace() {
                let op: String = b[i + 1..j].iter().collect();
                if op == "->" || op == "is" || op.chars().all(is_op) {
                    return true;
                }
            }
            i = j.max(i + 1);
        } else {
            i += 1;
        }
    }
    false
}

/// `_is_lambda_text`: rendered `(args) -> body`, `name -> body`, or
/// `function(...)`.
fn is_lambda_text(rendered: &str) -> bool {
    let s = strip(rendered);
    if s.starts_with("function(") {
        return true;
    }
    if let Some(rest) = s.strip_prefix('(') {
        if let Some(close) = rest.find(')') {
            return rest[close + 1..].trim_start().starts_with("->");
        }
        return false;
    }
    let mut end = 0;
    for (i, c) in s.char_indices() {
        if c.is_alphanumeric() || c == '_' {
            end = i + c.len_utf8();
        } else {
            break;
        }
    }
    end > 0 && s[end..].trim_start().starts_with("->")
}

// ---------------------------------------------------------------------------
// structure accessors (`disasm.structure_accessors`)
// ---------------------------------------------------------------------------

thread_local! {
    /// Per-`Bytecode` cache: virtual type index -> property -> accessors.
    static STRUCTURE_ACCESSORS: RefCell<
        HashMap<usize, HashMap<usize, HashMap<String, HashSet<&'static str>>>>,
    > = RefCell::new(HashMap::new());
}

/// Port of `disasm.structure_accessors`: DynGet ops on Virtual receivers that
/// read/write `get_X`/`set_X` where `X` is a real field name.
fn structure_accessors(
    code: &hlbc::Bytecode,
) -> HashMap<usize, HashMap<String, HashSet<&'static str>>> {
    let key = code as *const hlbc::Bytecode as usize;
    if let Some(m) = STRUCTURE_ACCESSORS.with(|c| c.borrow().get(&key).cloned()) {
        return m;
    }
    let mut found: HashMap<usize, HashMap<String, HashSet<&'static str>>> = HashMap::new();
    for func in code.functions() {
        let FunPtr::Fun(f) = func else { continue };
        for op in &f.ops {
            let Opcode::DynGet { obj, field, .. } = op else {
                continue;
            };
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
            found
                .entry(reg_ty.0)
                .or_default()
                .entry(accessor[4..].to_string())
                .or_default()
                .insert(if accessor.starts_with("get_") { "get" } else { "set" });
        }
    }
    STRUCTURE_ACCESSORS.with(|c| c.borrow_mut().insert(key, found.clone()));
    found
}

/// `disasm.structure_accessor_name`: the property a `get_X`/`set_X` call on a
/// structure accesses, when the structure has `X` but no such member.
fn structure_accessor_name(
    code: &hlbc::Bytecode,
    target_ty: RefType,
    accessor: &str,
    args: usize,
) -> Option<String> {
    if !matches!(&code.types[target_ty.0], Type::Virtual { .. }) {
        return None;
    }
    if !(accessor.starts_with("get_") || accessor.starts_with("set_")) {
        return None;
    }
    let want = if accessor.starts_with("set_") { 1 } else { 0 };
    if args != want {
        return None;
    }
    let prop = accessor[4..].to_string();
    let accessors = structure_accessors(code);
    let kinds = accessors.get(&target_ty.0)?.get(&prop)?;
    let kind = if accessor.starts_with("get_") { "get" } else { "set" };
    if kinds.contains(kind) {
        Some(prop)
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// `_call_args`
// ---------------------------------------------------------------------------

/// `_elided_position`: `file:line` of a trailing `?pos:haxe.PosInfos`
/// argument that names the enclosing function itself.
fn elided_position(ctx: &Ctx, arg: ExprId) -> Option<String> {
    let Expr::PosInfos { fields, .. } = &ctx.ir[arg] else {
        return None;
    };
    let value_of = |name: &str| -> Option<&PosValue> {
        fields.iter().find_map(|(f, v)| if f.as_str() == name { Some(v) } else { None })
    };
    let full = full_func_name(ctx.code, ctx.func.findex);
    let (owner, method) = match full.rsplit_once('.') {
        Some((o, m)) => (o.to_string(), m.to_string()),
        None => (String::new(), full),
    };
    let expected_class = destaticify(&owner).replace("._", ".");
    let expected_class = expected_class.trim_start_matches('$').to_string();
    let expected_class_raw = destaticify(&owner);
    let expected_method = if method == "__constructor__" {
        "new".to_string()
    } else {
        method
    };
    let class_ok = match value_of("className") {
        Some(PosValue::Str(s)) => {
            let c = s.as_ref();
            c == expected_class
                || c == expected_class_raw
                || c == expected_class_raw.trim_start_matches('$')
        }
        _ => false,
    };
    if !class_ok {
        return None;
    }
    let method_ok = match value_of("methodName") {
        Some(PosValue::Str(s)) => s.as_ref() == expected_method,
        _ => false,
    };
    if !method_ok {
        return None;
    }
    let file = match value_of("fileName") {
        Some(PosValue::Str(s)) => s.to_string(),
        _ => return None,
    };
    let line = match value_of("lineNumber") {
        Some(PosValue::Int(i)) => *i,
        _ => return None,
    };
    Some(format!("{file}:{line}"))
}

/// `_widens_typed_array`: `cast x : Array<Dynamic>` where `x` converts a
/// typed array to the erased `ArrayDyn`.
fn widens_typed_array(ctx: &Ctx, e: ExprId) -> bool {
    let Expr::Cast { target_ty, expr, .. } = &ctx.ir[e] else {
        return false;
    };
    type_def_name(ctx.code, *target_ty) == "hl.types.ArrayDyn"
        && type_def_name(ctx.code, expr_type(ctx.code, &ctx.tt, ctx.ir, *expr))
            == "hl.types.ArrayObj"
}

/// `_cast_pushed`: the pushed value of `ArrayObj.push`, cast where the
/// structure/array types differ (the `_local_types`-dependent branches
/// degrade to no cast).
fn cast_pushed(ctx: &Ctx, call: ExprId, rendered: &str) -> String {
    if starts_cast(rendered) {
        return rendered.to_string();
    }
    let Expr::Call { args, .. } = &ctx.ir[call] else {
        return rendered.to_string();
    };
    if args.len() < 2 {
        return rendered.to_string();
    }
    let into = strip_casts(ctx.ir, args[0]);
    let pushed = strip_casts(ctx.ir, args[1]);
    if matches!(&ctx.ir[into], Expr::Field { .. })
        && matches!(&ctx.ir[pushed], Expr::ObjectLiteral { .. })
    {
        return format!("cast {rendered}");
    }
    let Expr::Local { local: into_local } = &ctx.ir[into] else {
        return rendered.to_string();
    };
    let pushed_ty = expr_type(ctx.code, &ctx.tt, ctx.ir, pushed);
    let pushed_is_obj_or_virtual = matches!(
        ctx.ty(pushed_ty),
        Type::Obj(_) | Type::Struct(_) | Type::Virtual { .. }
    );
    if !pushed_is_obj_or_virtual {
        return rendered.to_string();
    }
    let into_local_ref = &ctx.ir.locals[into_local.0 as usize];
    if let Some(elem) = into_local_ref.array_elem {
        let elem_is_virtual = matches!(ctx.ty(elem), Type::Virtual { .. });
        let pushed_is_virtual = matches!(ctx.ty(pushed_ty), Type::Virtual { .. });
        if elem_is_virtual && pushed_is_virtual && elem != pushed_ty {
            return format!("cast {rendered}");
        }
    }
    rendered.to_string()
}

/// `_literal_type_annotation`: the `Array<T>` an array literal's bytecode
/// records, `None` when unknown/erased.
fn literal_type_annotation(ctx: &Ctx, e: ExprId) -> Option<String> {
    let Expr::ArrayLiteral {
        elements,
        recovered_elem,
        ..
    } = &ctx.ir[e]
    else {
        return None;
    };
    let elem = (*recovered_elem)?;
    let ann = typeargs::haxe_annotation(ctx.code, elem);
    if ann == "Dynamic" {
        return None;
    }
    if ann != "Array<Dynamic>" {
        return Some(format!("Array<{ann}>"));
    }
    if elements.is_empty()
        || !elements
            .iter()
            .all(|el| matches!(&ctx.ir[*el], Expr::ArrayLiteral { .. }))
    {
        return None;
    }
    let mut inner = HashSet::new();
    for el in elements {
        inner.insert(literal_type_annotation(ctx, *el));
    }
    if inner.len() == 1 {
        inner.into_iter().next().flatten()
    } else {
        None
    }
}

/// `_ascribe_literal_for_dynamic`: an array literal to a Dynamic parameter
/// gets its recorded `Array<T>` ascription.
fn ascribe_literal_for_dynamic(ctx: &Ctx, arg: ExprId, rendered: &str) -> String {
    let Expr::ArrayLiteral {
        elements,
        recovered_elem,
        ..
    } = &ctx.ir[arg]
    else {
        return rendered.to_string();
    };
    if elements.is_empty() {
        return rendered.to_string();
    }
    let Some(elem) = recovered_elem else {
        return rendered.to_string();
    };
    // `_array_literal_ascription` covers the erased-outer case; anything it
    // would ascribe itself is left alone.
    let elem_ann = typeargs::haxe_annotation(ctx.code, *elem);
    if elem_ann == "Array<Dynamic>" {
        return rendered.to_string();
    }
    match literal_type_annotation(ctx, arg) {
        Some(a) => format!("({rendered} : {a})"),
        None => rendered.to_string(),
    }
}

/// `_checked_dynamic_cast`: the annotation a checked `Dyn -> T` conversion
/// needs spelled out.
fn checked_dynamic_cast(ctx: &Ctx, e: ExprId) -> Option<String> {
    let Expr::Cast {
        target_ty,
        expr,
        untyped,
        unsafe_,
    } = &ctx.ir[e]
    else {
        return None;
    };
    if *untyped || *unsafe_ {
        return None;
    }
    let inner_ty = expr_type(ctx.code, &ctx.tt, ctx.ir, *expr);
    if !matches!(ctx.ty(inner_ty), Type::Dyn) {
        return None;
    }
    // `(cast (v : Dynamic))` ascribes, doesn't box: an inner checked cast of a
    // nullable-basic value means the outer cast converts `v` itself.
    if let Expr::Cast {
        expr: boxed,
        untyped: bu,
        unsafe_: bs,
        ..
    } = &ctx.ir[*expr]
    {
        if !*bu && !*bs {
            if let Expr::Cast { expr: operand, .. } = &ctx.ir[*boxed] {
                let bt = expr_type(ctx.code, &ctx.tt, ctx.ir, *operand);
                if matches!(
                    ctx.ty(bt),
                    Type::I32 | Type::I64 | Type::F32 | Type::F64 | Type::Bool | Type::UI8 | Type::UI16
                ) {
                    return None;
                }
            }
        }
    }
    let target = *target_ty;
    match ctx.ty(target) {
        Type::Null(inner) => {
            let basic = matches!(
                ctx.ty(*inner),
                Type::I32 | Type::I64 | Type::F32 | Type::F64 | Type::Bool | Type::UI8 | Type::UI16
            );
            if !basic {
                return None;
            }
        }
        Type::Obj(_) | Type::Struct(_) | Type::Enum { .. } | Type::Fun(_) | Type::Method(_) => {}
        _ => return None,
    }
    if type_def_name(ctx.code, target) == "hl.types.ArrayObj" {
        return None;
    }
    let ann = typeargs::haxe_annotation(ctx.code, target);
    if ann == "Dynamic" {
        None
    } else {
        Some(ann)
    }
}

/// `_spell_dynamic_cast`: `(cast v : T)` for a checked conversion out of
/// Dynamic not already written as a cast.
fn spell_dynamic_cast(ctx: &Ctx, e: ExprId, text: &str) -> String {
    let Some(annotation) = checked_dynamic_cast(ctx, e) else {
        return text.to_string();
    };
    let plain = strip(text);
    if plain.starts_with("cast") || plain.starts_with("(cast") {
        return text.to_string();
    }
    let simple = plain
        .chars()
        .all(|c| c.is_alphanumeric() || c == '_' || c == '.')
        || (plain.starts_with('(') && plain.ends_with(')'));
    let operand = if simple {
        text.to_string()
    } else {
        format!("({text})")
    };
    format!("(cast {operand} : {annotation})")
}

/// `optional_basic_name`: the basic type an optional (`hl.Ref`/`Null`)
/// parameter holds.
fn optional_basic_name(code: &hlbc::Bytecode, ty: RefType) -> Option<String> {
    match &code.types[ty.0] {
        Type::Ref(inner) | Type::Null(inner) => Some(crash_type_name(code, *inner)),
        _ => None,
    }
}

/// `nullable_basic_name`: the type a `Null<T>` unwraps to.
fn nullable_basic_name(code: &hlbc::Bytecode, ty: RefType) -> String {
    let mut t = ty;
    if let Type::Null(inner) = &code.types[t.0] {
        t = *inner;
    }
    crash_type_name(code, t)
}

/// `disasm.type_name`-style names used for the optional-argument comparisons.
fn crash_type_name(code: &hlbc::Bytecode, ty: RefType) -> String {
    match &code.types[ty.0] {
        Type::Void => "Void".into(),
        Type::UI8 => "hl.UI8".into(),
        Type::UI16 => "hl.UI16".into(),
        Type::I32 => "I32".into(),
        Type::I64 => "hl.I64".into(),
        Type::F32 => "hl.F32".into(),
        Type::F64 => "hl.F64".into(),
        Type::Bool => "Bool".into(),
        Type::Bytes => "hl.Bytes".into(),
        Type::Dyn => "hl.Dynamic".into(),
        Type::Array => "hl.Array".into(),
        Type::Type => "hl.Type".into(),
        Type::DynObj => "hl.DynamicObj".into(),
        Type::Ref(inner) | Type::Null(inner) | Type::Packed(inner) => crash_type_name(code, *inner),
        Type::Fun(f) | Type::Method(f) => {
            let args = f
                .args
                .iter()
                .map(|a| crash_type_name(code, *a))
                .collect::<Vec<_>>()
                .join(", ");
            format!("({args}) -> {}", crash_type_name(code, f.ret))
        }
        Type::Obj(o) | Type::Struct(o) => o.name(code).to_string(),
        Type::Enum { name, .. } | Type::Abstract { name } => code.get(*name).to_string(),
        Type::Virtual { .. } => "Virtual".into(),
    }
}

/// `_ENUM_ABSTRACT_PARAMS`: std functions with enum-abstract parameters that
/// need a `cast` on the literal argument.
const ENUM_ABSTRACT_PARAMS: &[(&str, &[usize])] = &[
    ("hl.Format.decodeJPG", &[6]),
    ("hl.Format.decodePNG", &[6]),
    ("sys.ssl.Digest.make", &[1]),
    ("hl.UI.dialog", &[2]),
];

/// Collect statements reachable from `root` (blocks, branches, loops,
/// switches, try/catch).
fn walk_stmts(ctx: &Ctx, root: StmtId, out: &mut Vec<StmtId>) {
    let mut stack = vec![root];
    let mut seen = HashSet::new();
    while let Some(s) = stack.pop() {
        if !seen.insert(s) {
            continue;
        }
        out.push(s);
        match &ctx.ir[s] {
            Stmt::Block(list) => stack.extend(list.iter().copied()),
            Stmt::Conditional { then_blk, else_blk, .. } => {
                stack.push(*then_blk);
                stack.push(*else_blk);
            }
            Stmt::While { body, .. }
            | Stmt::PrimitiveLoop { body, .. }
            | Stmt::ForEach { body, .. }
            | Stmt::IntRange { body, .. } => stack.push(*body),
            Stmt::Switch { cases, default, .. } => {
                stack.extend(cases.iter().map(|(_, b)| *b));
                stack.push(*default);
            }
            Stmt::TryCatch {
                try_blk,
                catch_blk,
                extra_catches,
                ..
            } => {
                stack.push(*try_blk);
                stack.push(*catch_blk);
                stack.extend(extra_catches.iter().map(|(_, b)| *b));
            }
            _ => {}
        }
    }
}

/// The single `Expr` written to `local` when exactly one assignment exists in
/// the function (the `_writes_to == 1` approximation of crashlink's
/// `_find_defining_assignment`/`_null_guarded_ref_source` lookups).
fn single_assign_to(ctx: &Ctx, local: LocalId) -> Option<ExprId> {
    let mut stmts = Vec::new();
    walk_stmts(ctx, ctx.ir.root, &mut stmts);
    let mut found: Option<ExprId> = None;
    let mut count = 0usize;
    for s in stmts {
        if let Stmt::Assign { target, value } = &ctx.ir[s] {
            if matches!(&ctx.ir[*target], Expr::Local { local: l } if *l == local) {
                count += 1;
                found = Some(*value);
            }
        }
    }
    if count == 1 {
        found
    } else {
        None
    }
}

/// `_call_args`: render the argument list of the call `call`, skipping the
/// first `skip` IR args. Returns the joined args with the
/// `/* pos: file:line */` comment attached to the last kept argument when a
/// PosInfos arg was elided.
pub(crate) fn render_call_args(ctx: &Ctx, call: ExprId, skip: usize) -> String {
    let Expr::Call {
        target,
        args,
        omitted_trailing,
        ..
    } = &ctx.ir[call]
    else {
        return String::new();
    };
    let (target, args, omitted_trailing) = (*target, args.clone(), *omitted_trailing);

    let mut call_args: Vec<ExprId> = args.iter().skip(skip.min(args.len())).copied().collect();
    let mut rendered: Vec<String> = call_args
        .iter()
        .map(|&a| {
            if widens_typed_array(ctx, a) {
                format!("(cast {} : Array<Dynamic>)", scratch(ctx, a))
            } else {
                scratch(ctx, a)
            }
        })
        .collect();

    // Elide a trailing `?pos` argument naming this very function.
    let mut pos_comment = String::new();
    if let Some(last) = call_args.last().copied() {
        if let Some(pos) = elided_position(ctx, last) {
            call_args.pop();
            rendered.pop();
            pos_comment = format!("/* pos: {pos} */");
        }
    }

    let signature = target.and_then(|t| {
        let ty = expr_type(ctx.code, &ctx.tt, ctx.ir, t);
        ctx.ty(ty).get_type_fun().cloned()
    });
    let Some(sig) = signature else {
        return join_args(rendered, &pos_comment);
    };
    // Parameters line up with the arguments from the end of the full list.
    let offset = sig.args.len() as isize - args.len() as isize - omitted_trailing as isize
        + skip as isize;
    if offset < 0 {
        return join_args(rendered, &pos_comment);
    }
    let offset = offset as usize;
    let params: Vec<RefType> = sig
        .args
        .get(offset..offset + call_args.len())
        .unwrap_or(&[])
        .to_vec();
    let param_at = |i: usize| params.get(i).copied();

    let target_fun = target.and_then(|t| match &ctx.ir[t] {
        Expr::Const {
            value: Const::Fun(f),
        } => Some(*f),
        _ => None,
    });
    let target_is_std = target_fun.is_some_and(|f| is_std_function(ctx.code, f));

    // Enum-abstract std parameters take literal values only through `cast`.
    if let Some(f) = target_fun {
        let full = full_func_name(ctx.code, f).replace('$', "");
        for (name, positions) in ENUM_ABSTRACT_PARAMS {
            if *name != full {
                continue;
            }
            for &position in *positions {
                if position >= offset {
                    let index = position - offset;
                    if index < rendered.len() && !starts_cast(&rendered[index]) {
                        rendered[index] = format!("cast {}", rendered[index]);
                    }
                }
            }
        }
    }

    // A structure local passed to a Dynamic parameter of a non-std function.
    if target_fun.is_some() && !target_is_std {
        {
            for (i, &arg) in call_args.iter().enumerate() {
                let Some(pt) = param_at(i) else { break };
                if !matches!(ctx.ty(pt), Type::Dyn) {
                    continue;
                }
                let stripped = strip_casts(ctx.ir, arg);
                let Expr::Local { local } = &ctx.ir[stripped] else {
                    continue;
                };
                let lty = ctx.ir.locals[local.0 as usize].ty;
                if matches!(ctx.ty(lty), Type::Virtual { .. }) && !starts_cast(&rendered[i]) {
                    rendered[i] = format!("cast {}", rendered[i]);
                }
            }
        }
    }

    // `hl.types.ArrayObj.push`: cast the pushed value on type mismatch.
    if let Some(f) = target_fun {
        if full_func_name(ctx.code, f) == "hl.types.ArrayObj.push" && args.len() == 2 && skip <= 1 {
            let idx = 1 - skip;
            if idx < rendered.len() {
                rendered[idx] = cast_pushed(ctx, call, &rendered[idx]);
            }
        }
        // `hl.types.ArrayObj.concat` needs `_local_types` — skipped.
    }

    // Type-variable unification: arguments sharing `T` must agree.
    if let Some(f) = target_fun {
        let vars = typeargs::type_variables(ctx.code, f);
        if !vars.is_empty() {
            let mut grouped: HashMap<usize, Vec<usize>> = HashMap::new();
            for (position, variable) in vars {
                if position >= offset && position - offset < call_args.len() {
                    grouped.entry(variable).or_default().push(position - offset);
                }
            }
            for positions in grouped.values() {
                if positions.len() <= 1 {
                    continue;
                }
                let mut kinds = HashSet::new();
                for &p in positions {
                    let stripped = strip_casts(ctx.ir, call_args[p]);
                    let ty = expr_type(ctx.code, &ctx.tt, ctx.ir, stripped);
                    if matches!(ctx.ty(ty), Type::Obj(_) | Type::Struct(_)) {
                        kinds.insert(typeargs::haxe_annotation(ctx.code, ty));
                    }
                }
                if kinds.len() > 1 {
                    let p0 = positions[0];
                    rendered[p0] = format!("({} : Dynamic)", rendered[p0]);
                } else if strip(&rendered[positions[0]]) != "null"
                    && positions.iter().any(|&p| strip(&rendered[p]) == "null")
                {
                    let stripped = strip_casts(ctx.ir, call_args[positions[0]]);
                    let ty = expr_type(ctx.code, &ctx.tt, ctx.ir, stripped);
                    let basic = typeargs::haxe_annotation(ctx.code, ty);
                    if matches!(basic.as_str(), "Int" | "Float" | "Bool") {
                        rendered[positions[0]] =
                            format!("({} : Null<{basic}>)", rendered[positions[0]]);
                    }
                }
            }
        }
    }

    // Object literal with more fields than a Virtual parameter declares.
    for (i, &arg) in call_args.iter().enumerate() {
        let Some(pt) = param_at(i) else { break };
        let Type::Virtual { fields } = ctx.ty(pt) else {
            continue;
        };
        let stripped = strip_casts(ctx.ir, arg);
        let Expr::ObjectLiteral { fields: lit_fields } = &ctx.ir[stripped] else {
            continue;
        };
        let declared: HashSet<&str> = fields.iter().map(|f| str_of(ctx.code, f.name)).collect();
        let extra = lit_fields.iter().any(|(n, _)| !declared.contains(n.as_ref()));
        if extra {
            rendered[i] = format!("cast ({})", rendered[i]);
        }
    }

    // Dynamic parameters: literal ascription + checked dynamic casts.
    for (i, &arg) in call_args.iter().enumerate() {
        let Some(pt) = param_at(i) else { break };
        if !matches!(ctx.ty(pt), Type::Dyn) {
            continue;
        }
        rendered[i] = ascribe_literal_for_dynamic(ctx, arg, &rendered[i]);
        let Some(_annotation) = checked_dynamic_cast(ctx, arg) else {
            continue;
        };
        let target_ty = expr_type(ctx.code, &ctx.tt, ctx.ir, arg);
        let dup = call_args.iter().enumerate().any(|(j, &other)| {
            j != i
                && expr_type(ctx.code, &ctx.tt, ctx.ir, strip_casts(ctx.ir, other)) == target_ty
        });
        if checked_dynamic_cast(ctx, arg).is_some_and(|a| a.contains('<')) && dup {
            continue;
        }
        rendered[i] = spell_dynamic_cast(ctx, arg, &rendered[i]);
    }

    // `hl.Ref` handling.
    for (i, &arg) in call_args.iter().enumerate() {
        let Some(pt) = param_at(i) else { break };
        let arg_ty = expr_type(ctx.code, &ctx.tt, ctx.ir, arg);
        if !matches!(ctx.ty(arg_ty), Type::Ref(_)) {
            continue;
        }
        let mut made = arg;
        if let Expr::Local { local } = &ctx.ir[arg] {
            let local = *local;
            if let Some(v) = single_assign_to(ctx, local) {
                if matches!(&ctx.ir[v], Expr::RefNew { .. }) {
                    made = v;
                }
            }
        }
        if matches!(&ctx.ir[made], Expr::RefNew { .. }) && matches!(ctx.ty(pt), Type::Ref(_)) {
            if let Expr::RefNew { target: inner } = &ctx.ir[made] {
                rendered[i] = scratch(ctx, *inner);
                continue;
            }
        }
        if !matches!(ctx.ty(pt), Type::Ref(_)) {
            rendered[i] = format!("{}.get()", rendered[i]);
        }
    }

    // Trailing `null` for an optional (`Ref`) parameter is omitted.
    let through_dynamic =
        target.is_some_and(|t| matches!(&ctx.ir[t], Expr::Field { dynamic: true, .. }));
    while !rendered.is_empty() && !through_dynamic {
        let last_idx = rendered.len() - 1;
        let last_arg = call_args[last_idx];
        let is_null_ref = matches!(&ctx.ir[last_arg], Expr::Const { value: Const::Null })
            && param_at(last_idx).is_some_and(|p| matches!(ctx.ty(p), Type::Ref(_)));
        if !is_null_ref {
            break;
        }
        rendered.pop();
    }

    // Interior omitted optional arguments.
    let n = rendered.len();
    let mut kept: Vec<String> = Vec::with_capacity(n);
    for i in 0..n {
        let arg = call_args[i];
        let drop_it = !through_dynamic
            && matches!(&ctx.ir[arg], Expr::Const { value: Const::Null })
            && param_at(i).is_some_and(|p| matches!(ctx.ty(p), Type::Ref(_)))
            && !(i + 1..n).any(|j| {
                matches!(&ctx.ir[call_args[j]], Expr::Const { value: Const::Null })
            })
            && (i + 1..n).all(|j| {
                let Some(lp) = param_at(i) else { return true };
                let basic = optional_basic_name(ctx.code, lp);
                let arg_ty = expr_type(ctx.code, &ctx.tt, ctx.ir, call_args[j]);
                basic.as_deref() != Some(nullable_basic_name(ctx.code, arg_ty).as_str())
            })
            && (i + 1..n).all(|j| {
                let (Some(ap), Some(bp)) = (param_at(i), param_at(j)) else {
                    return true;
                };
                optional_basic_name(ctx.code, ap) != optional_basic_name(ctx.code, bp)
            });
        if !drop_it {
            kept.push(rendered[i].clone());
        }
    }
    join_args(kept, &pos_comment)
}

/// `_with_comment`: attach the pos comment after the last rendered arg.
fn join_args(mut rendered: Vec<String>, pos_comment: &str) -> String {
    if pos_comment.is_empty() {
        return rendered.join(", ");
    }
    if rendered.is_empty() {
        return pos_comment.to_string();
    }
    let last = rendered.pop().unwrap();
    rendered.push(format!("{last} {pos_comment}"));
    rendered.join(", ")
}

// ---------------------------------------------------------------------------
// String concatenation (`String.__add__` chains)
// ---------------------------------------------------------------------------

/// `_flatten_string_concat`: operands of a `String.__add__` chain.
fn flatten_string_concat(ctx: &Ctx, e: ExprId, out: &mut Vec<ExprId>) -> bool {
    let is_add = matches!(&ctx.ir[e], Expr::Call { args, .. } if args.len() == 2)
        && target_is_std_add(ctx, e);
    if !is_add {
        return false;
    }
    let Expr::Call { args, .. } = &ctx.ir[e] else {
        return false;
    };
    let (l, r) = (args[0], args[1]);
    if !flatten_string_concat(ctx, l, out) {
        out.push(l);
    }
    if !flatten_string_concat(ctx, r, out) {
        out.push(r);
    }
    true
}

fn target_is_std_add(ctx: &Ctx, e: ExprId) -> bool {
    let Expr::Call { target, .. } = &ctx.ir[e] else {
        return false;
    };
    let Some(t) = *target else { return false };
    let Expr::Const {
        value: Const::Fun(f),
    } = &ctx.ir[t]
    else {
        return false;
    };
    is_std_function(ctx.code, *f) && partial_func_name(ctx.code, *f) == "__add__"
}

/// One classified concat operand: literal text or a value to interpolate.
enum ConcatPart {
    Lit(String),
    Val { text: String, is_local: bool },
}

/// `_render_string_concat`: a `String.__add__` chain as `a + b + c` or a
/// `'...${x}...'` interpolation.
fn render_string_concat(ctx: &Ctx, call: ExprId) -> Option<String> {
    let mut operands = Vec::new();
    if !flatten_string_concat(ctx, call, &mut operands) || operands.len() < 2 {
        return None;
    }
    let anchored = operands.iter().any(|&o| {
        matches!(&ctx.ir[o], Expr::Const { value: Const::Str(_) })
    });
    let typed_concat = anchored
        || operands
            .iter()
            .any(|&o| !matches!(&ctx.ir[o], Expr::StringConvert { .. }));

    let mut parts: Vec<ConcatPart> = Vec::new();
    let mut interp_count = 0usize;
    let mut started = false;
    for (index, &operand) in operands.iter().enumerate() {
        if let Expr::Const {
            value: Const::Str(s),
        } = &ctx.ir[operand]
        {
            parts.push(ConcatPart::Lit(str_of(ctx.code, *s).to_string()));
            started = true;
            continue;
        }
        let mut operand = operand;
        if typed_concat {
            if let Expr::StringConvert { value } = &ctx.ir[operand] {
                operand = *value;
            }
        }
        if anchored
            && !started
            && matches!(&ctx.ir[operand], Expr::Const { .. })
            && !matches!(&ctx.ir[operand], Expr::Const { value: Const::Str(_) })
        {
            let oty = expr_type(ctx.code, &ctx.tt, ctx.ir, operand);
            if !matches!(ctx.ty(oty), Type::F32 | Type::F64) {
                let text = scratch(ctx, operand);
                let following = operands.get(index + 1).copied();
                let followed_by_str = following.is_some_and(|f| {
                    matches!(&ctx.ir[f], Expr::Const { value: Const::Str(_) })
                });
                if followed_by_str {
                    parts.push(ConcatPart::Val {
                        text,
                        is_local: matches!(&ctx.ir[operand], Expr::Local { .. }),
                    });
                    interp_count += 1;
                    continue;
                }
                parts.push(ConcatPart::Lit(text));
                started = true;
                continue;
            }
        }
        let mut simple = scratch(ctx, operand);
        if matches!(&ctx.ir[operand], Expr::Arithmetic { .. } | Expr::Bool { .. }) {
            simple = format!("({simple})");
        }
        parts.push(ConcatPart::Val {
            text: simple,
            is_local: matches!(&ctx.ir[operand], Expr::Local { .. }),
        });
        interp_count += 1;
    }

    let starts_with_literal = matches!(parts.first(), Some(ConcatPart::Lit(_)));
    let braced_escape = parts.iter().any(|p| match p {
        ConcatPart::Val { text, .. } => {
            text.contains('\\') || text.contains('{') || text.contains('}')
        }
        _ => false,
    });
    if interp_count >= 2 && starts_with_literal && !braced_escape {
        return Some(render_interpolated(&parts));
    }
    let rendered: Vec<String> = parts
        .iter()
        .map(|p| match p {
            ConcatPart::Lit(s) => format!("\"{}\"", escape_str(s, "\"")),
            ConcatPart::Val { text, .. } => text.clone(),
        })
        .collect();
    Some(rendered.join(" + "))
}

/// `_render_interpolated`: `'lit${v}lit'` single-quoted interpolation.
fn render_interpolated(parts: &[ConcatPart]) -> String {
    let mut out = String::from("'");
    for (index, part) in parts.iter().enumerate() {
        match part {
            ConcatPart::Lit(text) => {
                out.push_str(&escape_str(text, "'").replace('$', "$$"));
            }
            ConcatPart::Val { text, is_local } => {
                let following = parts.get(index + 1);
                let merges = following.is_some_and(|p| match p {
                    ConcatPart::Lit(t) => {
                        t.chars()
                            .next()
                            .is_some_and(|c| c.is_alphanumeric() || c == '_')
                    }
                    _ => false,
                });
                let simple = is_ident_simple(text);
                if *is_local && simple && !merges {
                    out.push('$');
                    out.push_str(text.trim());
                } else {
                    out.push_str("${");
                    out.push_str(text);
                    out.push('}');
                }
            }
        }
    }
    out.push('\'');
    out
}

fn is_ident_simple(s: &str) -> bool {
    let s = s.trim();
    !s.is_empty()
        && s.chars()
            .next()
            .is_some_and(|c| c.is_alphabetic() || c == '_')
        && s.chars().all(|c| c.is_alphanumeric() || c == '_')
}

// ---------------------------------------------------------------------------
// Constructor / instance-method rewrites
// ---------------------------------------------------------------------------

/// `_rewrite_constructor_call`: `__constructor__(new X())` -> `new X()`,
/// `__constructor__(this)` inside a ctor -> `super(...)` or nothing.
fn rewrite_constructor_call(ctx: &Ctx, call: ExprId) -> Option<String> {
    let Expr::Call {
        target, args, ..
    } = &ctx.ir[call]
    else {
        return None;
    };
    if args.is_empty() {
        return None;
    }
    let t = (*target)?;
    let Expr::Const {
        value: Const::Fun(f),
    } = &ctx.ir[t]
    else {
        return None;
    };
    let f = *f;
    let (ctor_class_name, _) = func_name_parts(ctx.code, f)?;
    let ctor_class_name = ctor_class_name.trim_start_matches('$').to_string();
    let arg = args[0];

    if matches!(&ctx.ir[arg], Expr::New { .. }) {
        return Some(scratch(ctx, arg));
    }

    if let Expr::Local { local } = &ctx.ir[arg] {
        let local = *local;
        if let Some(v) = single_assign_to(ctx, local) {
            if let Expr::New { ty, .. } = &ctx.ir[v] {
                let new_type_name = destaticify(type_def_name(ctx.code, *ty).as_str());
                if new_type_name == ctor_class_name {
                    return Some(String::new());
                }
            }
        }
        let lname = ctx.ir.locals[local.0 as usize].name.as_ref();
        if (lname == "this" || lname == "var0") && is_constructor(ctx) {
            if let Some(idx) = containing_obj_idx(ctx) {
                if let Some(sup) = ctx.code.types[idx].get_type_obj().and_then(|o| o.super_) {
                    if let Type::Obj(o) | Type::Struct(o) = ctx.ty(sup) {
                        let super_name = destaticify(o.name(ctx.code).as_str());
                        if ctor_class_name == super_name {
                            let rest: Vec<String> =
                                args[1..].iter().map(|&a| scratch(ctx, a)).collect();
                            return Some(format!("super({})", rest.join(", ")));
                        }
                    }
                }
            }
            return Some(String::new());
        }
    }
    None
}

/// `_try_instance_method_call`: `Type.method(recv, args...)` ->
/// `recv.method(args...)` (or `super.method` for ancestor calls).
fn try_instance_method_call(ctx: &Ctx, fun: hlbc::types::RefFun, first_arg: ExprId) -> Option<String> {
    let (class_name, method_name) = func_name_parts(ctx.code, fun)?;
    let full = full_func_name(ctx.code, fun);
    let raw_owner = full
        .rsplit_once('.')
        .map(|(o, _)| o.rsplit('.').next().unwrap_or(o))
        .unwrap_or("");
    if raw_owner.starts_with('$') && !is_std_function(ctx.code, fun) {
        return None;
    }
    let class_name = class_name.trim_start_matches('$').to_string();

    let FunPtr::Fun(f) = ctx.code.get(fun) else {
        return None;
    };
    let Some(sig) = ctx.code.types[f.t.0].get_type_fun() else {
        return None;
    };
    let first_param = sig.args.first()?;
    let first_param_name = destaticify(type_def_name(ctx.code, *first_param).as_str());
    if first_param_name != class_name {
        return None;
    }

    let mut method = method_name.clone();
    if matches!(&ctx.ir[first_arg], Expr::Local { local } if ctx.ir.locals[local.0 as usize].name.as_ref() == "this")
        && is_super_call(ctx, &class_name)
    {
        method = format!("super.{method}");
    }

    let mut arg_expr_str = scratch(ctx, first_arg);
    if let Expr::Cast { target_ty, expr, .. } = &ctx.ir[first_arg] {
        let inner_ty = expr_type(ctx.code, &ctx.tt, ctx.ir, *expr);
        if matches!(ctx.ty(inner_ty), Type::Dyn)
            && matches!(ctx.ty(*target_ty), Type::Obj(_) | Type::Struct(_))
        {
            // crashlink `_try_instance_method_call`: the erased map value
            // type recovered for this cast refines the annotation.
            let ann = typeargs::refine_map(
                &typeargs::haxe_annotation(ctx.code, *target_ty),
                ctx.ir.map_values.get(&first_arg).map(|s| s.as_ref()),
            );
            arg_expr_str = format!("({arg_expr_str} : {ann})");
        }
    }
    if needs_receiver_parens(&arg_expr_str) {
        arg_expr_str = format!("({arg_expr_str})");
    }
    Some(format!("{arg_expr_str}.{method}"))
}

// ---------------------------------------------------------------------------
// `_call_needs_private_access` / std natives
// ---------------------------------------------------------------------------

fn is_private_std_member(class_name: &str, member_name: &str) -> bool {
    if member_name.starts_with("__") {
        return true;
    }
    let class_name = class_name.trim_start_matches('$');
    if let Some((_, members)) = PRIVATE_STD_MEMBERS.iter().find(|(path, _)| *path == class_name) {
        return members.contains(&member_name);
    }
    let simple = class_name.rsplit('.').next().unwrap_or(class_name);
    for name in [simple, simple.split('_').next().unwrap_or(simple)] {
        let mut found = false;
        for (path, members) in PRIVATE_STD_MEMBERS {
            if path.rsplit('.').next() == Some(name) {
                found = true;
                if members.contains(&member_name) {
                    return true;
                }
            }
        }
        if found {
            return false;
        }
    }
    false
}

/// `_call_needs_private_access`: a direct std call to a private member.
fn call_needs_private_access(code: &hlbc::Bytecode, fun: hlbc::types::RefFun) -> bool {
    if !is_std_function(code, fun) {
        return false;
    }
    let Some((class_name, method_name)) = func_name_parts(code, fun) else {
        return false;
    };
    is_private_std_member(&class_name, &method_name)
}

/// `_std_native_api`: `(type, method, is_static, is_public)` for a native
/// that implements a std API.
fn std_native_api(
    code: &hlbc::Bytecode,
    n: &hlbc::types::Native,
) -> Option<(&'static str, &'static str, bool, bool)> {
    let lib = code.get(n.lib).to_string();
    let name = code.get(n.name).to_string();
    STD_NATIVES
        .binary_search_by(|(l, n2, ..)| (*l, *n2).cmp(&(lib.as_str(), name.as_str())))
        .ok()
        .map(|i| {
            let (_, _, ty, meth, st, pub_) = STD_NATIVES[i];
            (ty, meth, st, pub_)
        })
}

// ---------------------------------------------------------------------------
// `render_call`
// ---------------------------------------------------------------------------

/// Render an `Expr::Call` node to Haxe source.
pub(crate) fn render_call(ctx: &Ctx, call: ExprId, out: &mut Out) {
    let Expr::Call {
        kind,
        target,
        args,
        dynamic_callee,
        ..
    } = &ctx.ir[call]
    else {
        render_expr(ctx, call, out);
        return;
    };
    let (kind, target, dynamic_callee) = (*kind, *target, *dynamic_callee);
    let nargs = args.len();

    // Constant function/native target: the full rewrite chain.
    if let Some(t) = target {
        if let Expr::Const {
            value: Const::Fun(f),
        } = &ctx.ir[t]
        {
            let f = *f;
            match ctx.code.get(f) {
                FunPtr::Fun(_) => {
                    if let Some(text) = render_std_call(ctx, call, f) {
                        out.raw(&text);
                        return;
                    }
                    if is_constructor_call(ctx.code, f) {
                        if let Some(s) = rewrite_constructor_call(ctx, call) {
                            if s.is_empty() {
                                return;
                            }
                            out.raw(&s);
                            return;
                        }
                    }
                    if !args.is_empty() {
                        if let Some(instance) = try_instance_method_call(ctx, f, args[0]) {
                            let rest = &args[1..];
                            let full = full_func_name(ctx.code, f);
                            if instance.ends_with(".blit")
                                && full.starts_with("hl.types.Array")
                                && rest.len() == 4
                            {
                                let recv =
                                    instance[..instance.len() - ".blit".len()].to_string();
                                let mut blit_args: Vec<String> =
                                    rest.iter().map(|&a| scratch(ctx, a)).collect();
                                if !starts_cast(&blit_args[1]) {
                                    blit_args[1] = format!("cast {}", blit_args[1]);
                                }
                                let blit_class = if full.starts_with("hl.types.ArrayDyn.") {
                                    "hl.types.ArrayDyn"
                                } else {
                                    "hl.types.ArrayBase"
                                };
                                out.raw(&format!(
                                    "(cast {recv} : {blit_class}).blit({})",
                                    blit_args.join(", ")
                                ));
                                return;
                            }
                            if let Some(prop) =
                                std_property_accessor_name(ctx.code, f, rest.len())
                            {
                                let obj_str = instance
                                    .rsplit_once('.')
                                    .map(|(o, _)| o)
                                    .unwrap_or("");
                                if rest.is_empty() {
                                    let ret_ty = call_ret_ty(ctx, call);
                                    if matches!(
                                        ctx.ty(ret_ty),
                                        Type::Obj(_) | Type::Struct(_)
                                    ) && type_def_name(ctx.code, ret_ty)
                                        .starts_with("hl.types.Array")
                                    {
                                        let ann =
                                            typeargs::haxe_annotation(ctx.code, ret_ty);
                                        out.raw(&format!("(cast {obj_str}.{prop} : {ann})"));
                                    } else {
                                        out.raw(&format!("{obj_str}.{prop}"));
                                    }
                                } else {
                                    out.raw(&format!(
                                        "{obj_str}.{prop} = {}",
                                        scratch(ctx, rest[0])
                                    ));
                                }
                                return;
                            }
                            let inner = render_call_args(ctx, call, 1);
                            let rendered_call = format!("{instance}({inner})");
                            if call_needs_private_access(ctx.code, f) {
                                out.raw(&format!("(@:privateAccess {rendered_call})"));
                            } else {
                                out.raw(&rendered_call);
                            }
                            return;
                        }
                    }
                    if is_arrayobj_alloc_call(ctx.code, f, nargs) {
                        let arg_str = scratch(ctx, args[0]);
                        if containing_class_name(ctx).as_deref() == Some("hl.types.ArrayObj") {
                            out.raw(&format!("alloc({arg_str})"));
                        } else {
                            out.raw(&format!("cast hl.types.ArrayObj.alloc({arg_str})"));
                        }
                        return;
                    }
                    if is_string_alloc_call(ctx.code, f, nargs) {
                        let b = scratch(ctx, args[0]);
                        let l = scratch(ctx, args[1]);
                        if containing_class_name(ctx).as_deref() == Some("String") {
                            out.raw(&format!("__alloc__({b}, {l})"));
                        } else {
                            out.raw(&format!("(@:privateAccess String.__alloc__({b}, {l}))"));
                        }
                        return;
                    }
                    // Generic `Class.method(args)` / std-name / stub.
                    let callee = if let Some(name) = std_call_name(ctx.code, f) {
                        if name.contains('.') {
                            let (call_class, call_method) = name.rsplit_once('.').unwrap();
                            if containing_class_name(ctx).as_deref() == Some(call_class) {
                                call_method.to_string()
                            } else {
                                name
                            }
                        } else {
                            name
                        }
                    } else if is_std_function(ctx.code, f) {
                        format!("StdFuncs.{}", std_func_name(ctx.code, f))
                    } else {
                        fun_const_name(ctx, f)
                    };
                    let inner = render_call_args(ctx, call, 0);
                    emit_result(ctx, call, &callee, &inner, f, out);
                    return;
                }
                FunPtr::Native(n) => {
                    render_native_call(ctx, call, n, out);
                    return;
                }
            }
        }
    }

    // Generic path: `callee(args)`.
    let Some(t) = target else {
        if kind == CallKind::This {
            let inner = render_call_args(ctx, call, 0);
            out.raw(&format!("this.unknownMethod({inner})"));
            return;
        }
        let inner = render_call_args(ctx, call, 0);
        out.raw(&format!("/* call without target */({inner})"));
        return;
    };

    // Array getDyn/setDyn -> index syntax; structure property accessors.
    if let Expr::Field {
        target: recv,
        name,
        ..
    } = &ctx.ir[t]
    {
        let recv_ty = expr_type(ctx.code, &ctx.tt, ctx.ir, *recv);
        if has_array_access(ctx.code, recv_ty) {
            let fname = name.as_ref();
            if (fname == "getDyn" || fname == "get") && nargs == 1 {
                out.raw(&format!("{}[{}]", scratch(ctx, *recv), scratch(ctx, args[0])));
                return;
            }
            if (fname == "setDyn" || fname == "set") && nargs == 2 {
                out.raw(&format!(
                    "{}[{}] = {}",
                    scratch(ctx, *recv),
                    scratch(ctx, args[0]),
                    scratch(ctx, args[1])
                ));
                return;
            }
        }
        if let Some(prop) = structure_accessor_name(ctx.code, recv_ty, name.as_ref(), nargs) {
            let obj = scratch(ctx, *recv);
            if nargs == 0 {
                out.raw(&format!("{obj}.{prop}"));
            } else {
                out.raw(&format!("{obj}.{prop} = {}", scratch(ctx, args[0])));
            }
            return;
        }
    }

    // Callee text.
    let mut callee_str = scratch(ctx, t);
    let target_ty = expr_type(ctx.code, &ctx.tt, ctx.ir, t);

    if strip(&callee_str) == "null" {
        let params = args
            .iter()
            .map(|&a| typeargs::haxe_annotation(ctx.code, expr_type(ctx.code, &ctx.tt, ctx.ir, a)))
            .collect::<Vec<_>>()
            .join(", ");
        let ret = typeargs::haxe_annotation(ctx.code, call_ret_ty(ctx, call));
        callee_str = format!("(null : ({params}) -> {ret})");
    } else if dynamic_callee && !matches!(ctx.ty(target_ty), Type::Dyn) {
        callee_str = format!("({callee_str} : Dynamic)");
    } else if kind == CallKind::Closure {
        callee_str = spell_dynamic_cast(ctx, t, &callee_str);
    }

    let inner = render_call_args(ctx, call, 0);

    let call_name = target
        .and_then(|t| match &ctx.ir[t] {
            Expr::Const {
                value: Const::Fun(f),
            } => {
                let full = full_func_name(ctx.code, *f);
                let partial = partial_func_name(ctx.code, *f);
                if full.contains('.') {
                    Some(full)
                } else if !partial.is_empty() && partial != "<none>" {
                    Some(partial)
                } else {
                    None
                }
            }
            _ => None,
        })
        .unwrap_or_default();

    if call_name.contains("ArrayBase.alloc") {
        out.raw(&format!("cast {callee_str}({inner})"));
        return;
    }
    if call_name == "hl.UI.loop" {
        out.raw(&format!("(cast {callee_str}({inner}) : Int)"));
        return;
    }
    if call_name.ends_with("ArrayDyn.alloc") && nargs == 2 {
        let mut value = scratch(ctx, args[0]);
        let source_ty = expr_type(ctx.code, &ctx.tt, ctx.ir, args[0]);
        if typeargs::haxe_annotation(ctx.code, source_ty).starts_with("Array<") {
            value = format!("(@:privateAccess (cast {value} : hl.types.ArrayDyn).array)");
        }
        let mut flag = scratch(ctx, args[1]);
        let flag_ty = expr_type(ctx.code, &ctx.tt, ctx.ir, args[1]);
        if matches!(ctx.ty(flag_ty), Type::Ref(_)) {
            flag = format!("({flag}).get()");
        }
        out.raw(&format!("cast {callee_str}({value}, {flag})"));
        return;
    }

    // A private method read through a field: the callee carries the
    // `@:privateAccess` wrapper; move it onto the call.
    if matches!(&ctx.ir[t], Expr::Field { .. })
        && callee_str.starts_with("(@:privateAccess ")
        && callee_str.ends_with(')')
    {
        let inner_callee = &callee_str["(@:privateAccess ".len()..callee_str.len() - 1];
        out.raw(&format!("(@:privateAccess {inner_callee}({inner}))"));
        return;
    }

    if is_lambda_text(&callee_str) {
        callee_str = format!("({callee_str})");
    } else if kind == CallKind::Closure
        && callee_str.starts_with("new ")
        && ctx.ty(target_ty).get_type_fun().is_some()
    {
        let ann = typeargs::haxe_annotation(ctx.code, target_ty);
        callee_str = format!("({callee_str} : {ann})");
    }
    out.raw(&format!("{callee_str}({inner})"));
}

/// The call's result type.
fn call_ret_ty(ctx: &Ctx, call: ExprId) -> RefType {
    expr_type(ctx.code, &ctx.tt, ctx.ir, call)
}

/// `fun_const_name`: the spelling expr.rs uses for `Const::Fun` values.
fn fun_const_name(ctx: &Ctx, fun: hlbc::types::RefFun) -> String {
    match ctx.code.get(fun) {
        FunPtr::Fun(f) => {
            let name = str_of(ctx.code, f.name);
            if name.is_empty() || name == "<none>" {
                return format!("__anon_{}", fun.0);
            }
            if name.contains('.') {
                return name.to_string();
            }
            if let Some(p) = f.parent.and_then(|p| p.as_obj(ctx.code)) {
                let owner = destaticify(str_of(ctx.code, p.name));
                if !owner.is_empty() {
                    return format!("{owner}.{name}");
                }
            }
            name.to_string()
        }
        FunPtr::Native(n) => str_of(ctx.code, n.name).to_string(),
    }
}

/// Shared tail for `Const::Fun` calls: `callee(args)` plus the
/// `ArrayBase.alloc`/`hl.UI.loop`/private-access wrappers.
fn emit_result(
    ctx: &Ctx,
    _call: ExprId,
    callee: &str,
    inner: &str,
    f: hlbc::types::RefFun,
    out: &mut Out,
) {
    let full = full_func_name(ctx.code, f);
    let call_name = if full.contains('.') { full } else { partial_func_name(ctx.code, f) };
    if call_name.contains("ArrayBase.alloc") {
        out.raw(&format!("cast {callee}({inner})"));
        return;
    }
    if call_name == "hl.UI.loop" {
        out.raw(&format!("(cast {callee}({inner}) : Int)"));
        return;
    }
    let mut result = format!("{callee}({inner})");
    // `@:privateAccess` only when the call renders as a real qualified name
    // (not a `StdFuncs` stub) and the member is private.
    if std_call_name(ctx.code, f).is_some() && call_needs_private_access(ctx.code, f) {
        result = format!("(@:privateAccess {result})");
    }
    out.raw(&result);
}

/// `render_call`'s std-call rewrite chain (`String.__add__`,
/// `Reflect._makeVarArgs`, `hl.BaseType.check`, array push/pop/get_length).
fn render_std_call(ctx: &Ctx, call: ExprId, f: hlbc::types::RefFun) -> Option<String> {
    let Expr::Call { args, .. } = &ctx.ir[call] else {
        return None;
    };
    let partial = partial_func_name(ctx.code, f);

    if partial == "__add__" && args.len() == 2 {
        if full_func_name(ctx.code, f) == "$Std.__add__" {
            let mut operands = Vec::new();
            for &a in args {
                let mut text = scratch(ctx, a);
                let aty = expr_type(ctx.code, &ctx.tt, ctx.ir, a);
                if !matches!(ctx.ty(aty), Type::Dyn) {
                    text = format!("({text} : Dynamic)");
                }
                operands.push(text);
            }
            return Some(format!("({} + {})", operands[0], operands[1]));
        }
        if let Some(s) = render_string_concat(ctx, call) {
            return Some(s);
        }
    }
    if full_func_name(ctx.code, f) == "$Reflect._makeVarArgs" && args.len() == 1 {
        return Some(format!("Reflect.makeVarArgs({})", scratch(ctx, args[0])));
    }
    if full_func_name(ctx.code, f) == "hl.BaseType.check" && args.len() == 2 {
        let cls = scratch(ctx, args[0]);
        return Some(format!("Std.isOfType({}, {cls})", scratch(ctx, args[1])));
    }
    if partial == "get_length" && args.len() == 1 {
        // `get_length` renders as the `.length` property, not a call.
        return Some(format!("{}.length", scratch(ctx, args[0])));
    }
    if (partial == "push" || partial == "pop") && !args.is_empty() {
        if let Some(instance) = try_instance_method_call(ctx, f, args[0]) {
            if partial == "push" {
                let inner = render_call_args(ctx, call, 1);
                let arg_str = if args.len() == 2 {
                    cast_pushed(ctx, call, &inner)
                } else {
                    inner
                };
                return Some(format!("{instance}({arg_str})"));
            }
            // `pop` takes no rest args.
            return Some(format!("{instance}()"));
        }
    }
    None
}

/// Native call rendering (`Const::Fun` findex resolving to a `Native`).
fn render_native_call(ctx: &Ctx, call: ExprId, n: &hlbc::types::Native, out: &mut Out) {
    let Expr::Call { args, .. } = &ctx.ir[call] else {
        return;
    };
    let callee = str_of(ctx.code, n.name).to_string();
    let mut arg_strs: Vec<String> = match ctx.ty(n.t).get_type_fun() {
        Some(fun) if fun.args.len() == args.len() => args
            .iter()
            .zip(fun.args.iter())
            .map(|(&a, &pt)| {
                let v = scratch(ctx, a);
                if matches!(ctx.ty(pt), Type::Bytes) {
                    let aty = expr_type(ctx.code, &ctx.tt, ctx.ir, a);
                    if type_def_name(ctx.code, aty) == "String" {
                        return format!("(@:privateAccess ({v}).bytes)");
                    }
                }
                v
            })
            .collect(),
        _ => args.iter().map(|&a| scratch(ctx, a)).collect(),
    };
    if let Some((owner, method, is_static, is_public)) = std_native_api(ctx.code, n) {
        let key = format!("{owner}.{method}");
        for (name, positions) in ENUM_ABSTRACT_PARAMS {
            if *name != key {
                continue;
            }
            for &pos in *positions {
                if pos < arg_strs.len() && !starts_cast(&arg_strs[pos]) {
                    arg_strs[pos] = format!("cast {}", arg_strs[pos]);
                }
            }
        }
        let call_text = if is_static {
            Some(format!("{owner}.{method}({})", arg_strs.join(", ")))
        } else if !arg_strs.is_empty() {
            let recv = arg_strs[0].clone();
            let recv = if recv
                .chars()
                .all(|c| c.is_alphanumeric() || c == '_' || c == '.')
            {
                recv
            } else {
                format!("({recv})")
            };
            Some(format!("{recv}.{method}({})", arg_strs[1..].join(", ")))
        } else {
            None
        };
        if let Some(ct) = call_text {
            if key == "hl.UI.loop" {
                out.raw(&format!("(cast {ct} : Int)"));
                return;
            }
            if is_public {
                out.raw(&ct);
            } else {
                out.raw(&format!("(@:privateAccess {ct})"));
            }
            return;
        }
    }
    out.raw(&format!("{callee}({})", arg_strs.join(", ")));
}

// ---------------------------------------------------------------------------
// `_has_array_access`
// ---------------------------------------------------------------------------

/// `_has_array_access`: the type is a concrete `hl.types.Array*` (not the
/// erased `ArrayBase`/`ArrayAccess` bases).
fn has_array_access(code: &hlbc::Bytecode, ty: RefType) -> bool {
    let name = type_def_name(code, ty);
    name.starts_with("hl.types.Array") && name != "hl.types.ArrayBase" && name != "hl.types.ArrayAccess"
}
/// `(lib, native) -> (type, method, is_static, is_public)`, port of
/// crashlink `stdlib/natives.py` `STD_NATIVES` (sorted for binary search).
static STD_NATIVES: &[(&str, &str, &str, &str, bool, bool)] = &[
    ("?std", "alloc_carray", "hl.CArray", "alloc_carray", true, false),
    ("?std", "carray_get", "hl.CArray", "getIndex", true, false),
    ("?std", "carray_length", "hl.CArray", "getLen", true, false),
    ("?std", "mem_compact", "hl.Api", "compact", true, true),
    ("?std", "sys_check_reload", "hl.Api", "checkReload", true, true),
    ("?std", "sys_has_debugger", "hl.Api", "hasDebugger", true, true),
    ("?std", "thread_get_name", "sys.thread.Thread", "get_name", true, false),
    ("?std", "thread_set_name", "sys.thread.Thread", "set_name", true, false),
    ("?ui", "ui_get_clipboard_text", "hl.UI", "_getClipboardText", true, false),
    ("?ui", "ui_set_clipboard_text", "hl.UI", "_setClipboardText", true, false),
    ("fmt", "compute_mikkt_tangents", "hl.Format.Mikktspace", "_compute", true, false),
    ("fmt", "deflate_bound", "haxe.zip.Compress", "deflate_bound", true, false),
    ("fmt", "deflate_buffer", "haxe.zip.Compress", "deflate_buffer", true, false),
    ("fmt", "deflate_init", "haxe.zip.Compress", "deflate_init", true, false),
    ("fmt", "digest", "hl.Format", "digest", true, true),
    ("fmt", "dxt_decode", "hl.Format", "decodeDXT", true, true),
    ("fmt", "img_scale", "hl.Format", "scaleImage", true, true),
    ("fmt", "inflate_buffer", "haxe.zip.Uncompress", "inflate_buffer", true, false),
    ("fmt", "inflate_init", "haxe.zip.Uncompress", "inflate_init", true, false),
    ("fmt", "jpg_decode", "hl.Format", "decodeJPG", true, true),
    ("fmt", "png_decode", "hl.Format", "decodePNG", true, true),
    ("fmt", "zip_end", "haxe.zip.Uncompress", "zip_end", true, false),
    ("fmt", "zip_flush_mode", "haxe.zip.Uncompress", "zip_flush_mode", true, false),
    ("ssl", "cert_add_der", "sys.ssl.Certificate", "cert_add_der", true, false),
    ("ssl", "cert_add_pem", "sys.ssl.Certificate", "cert_add_pem", true, false),
    ("ssl", "cert_get_altnames", "sys.ssl.Certificate", "cert_get_altnames", true, false),
    ("ssl", "cert_get_issuer", "sys.ssl.Certificate", "cert_get_issuer", true, false),
    ("ssl", "cert_get_next", "sys.ssl.Certificate", "cert_get_next", true, false),
    ("ssl", "cert_get_notafter", "sys.ssl.Certificate", "cert_get_notafter", true, false),
    ("ssl", "cert_get_notbefore", "sys.ssl.Certificate", "cert_get_notbefore", true, false),
    ("ssl", "cert_get_subject", "sys.ssl.Certificate", "cert_get_subject", true, false),
    ("ssl", "cert_load_defaults", "sys.ssl.Certificate", "cert_load_defaults", true, false),
    ("ssl", "cert_load_file", "sys.ssl.Certificate", "cert_load_file", true, false),
    ("ssl", "cert_load_path", "sys.ssl.Certificate", "cert_load_path", true, false),
    ("ssl", "conf_new", "sys.ssl.Context.Config", "conf_new", true, false),
    ("ssl", "dgst_make", "sys.ssl.Digest", "dgst_make", true, false),
    ("ssl", "dgst_sign", "sys.ssl.Digest", "dgst_sign", true, false),
    ("ssl", "dgst_verify", "sys.ssl.Digest", "dgst_verify", true, false),
    ("ssl", "key_from_der", "sys.ssl.Key", "key_from_der", true, false),
    ("ssl", "key_from_pem", "sys.ssl.Key", "key_from_pem", true, false),
    ("ssl", "ssl_init", "sys.ssl.Lib", "ssl_init", true, false),
    ("ssl", "ssl_new", "sys.ssl.Context", "ssl_new", true, false),
    ("std", "__init__", "hl.Profile", "__init__", true, false),
    ("std", "alloc_bytes", "hl.Bytes", "alloc", true, false),
    ("std", "alloc_enum_dyn", "hl.Type", "allocEnum", false, true),
    ("std", "alloc_obj", "hl.Type", "allocObject", false, true),
    ("std", "array_blit", "hl.NativeArray", "blit", false, true),
    ("std", "array_type", "hl.NativeArray", "getType", false, true),
    ("std", "atomic_add32", "hl.Atomics", "add32", true, true),
    ("std", "atomic_and32", "hl.Atomics", "and32", true, true),
    ("std", "atomic_compare_exchange32", "hl.Atomics", "compareExchange32", true, true),
    ("std", "atomic_compare_exchange_ptr", "hl.Atomics", "compareExchangePtr", true, true),
    ("std", "atomic_exchange32", "hl.Atomics", "exchange32", true, true),
    ("std", "atomic_exchange_ptr", "hl.Atomics", "exchangePtr", true, true),
    ("std", "atomic_load32", "hl.Atomics", "load32", true, true),
    ("std", "atomic_load_ptr", "hl.Atomics", "loadPtr", true, true),
    ("std", "atomic_or32", "hl.Atomics", "or32", true, true),
    ("std", "atomic_store32", "hl.Atomics", "store32", true, true),
    ("std", "atomic_store_ptr", "hl.Atomics", "storePtr", true, true),
    ("std", "atomic_sub32", "hl.Atomics", "sub32", true, true),
    ("std", "atomic_xor32", "hl.Atomics", "xor32", true, true),
    ("std", "blocking", "hl.Gc", "blocking", true, true),
    ("std", "breakpoint", "hl.Api", "breakPoint", true, true),
    ("std", "bsort_f64", "hl.Bytes", "sortF64", false, true),
    ("std", "bsort_i32", "hl.Bytes", "sortI32", false, true),
    ("std", "bytes_address", "hl.Bytes", "get_address", true, false),
    ("std", "bytes_blit", "hl.Bytes", "blit", false, true),
    ("std", "bytes_compare", "hl.Bytes", "compare", false, true),
    ("std", "bytes_compare16", "hl.Bytes", "compare16", false, true),
    ("std", "bytes_fill", "hl.Bytes", "fill", false, true),
    ("std", "bytes_find", "hl.Bytes", "find", false, true),
    ("std", "bytes_from_address", "hl.Bytes", "from_address", true, false),
    ("std", "bytes_offset", "hl.Bytes", "offset", false, true),
    ("std", "bytes_subtract", "hl.Bytes", "subtract", false, true),
    ("std", "call_method", "hl.Api", "callMethod", true, true),
    ("std", "call_stack_raw", "haxe.NativeStackTrace", "callStackRaw", true, false),
    ("std", "condition_acquire", "sys.thread.Condition", "acquire", false, true),
    ("std", "condition_alloc", "sys.thread.Condition", "alloc", true, false),
    ("std", "condition_broadcast", "sys.thread.Condition", "broadcast", false, true),
    ("std", "condition_release", "sys.thread.Condition", "release", false, true),
    ("std", "condition_signal", "sys.thread.Condition", "signal", false, true),
    ("std", "condition_try_acquire", "sys.thread.Condition", "tryAcquire", false, true),
    ("std", "condition_wait", "sys.thread.Condition", "wait", false, true),
    ("std", "date_from_string", "Date", "date_from_string", true, false),
    ("std", "date_from_time", "Date", "date_from_time", true, false),
    ("std", "date_get_inf", "Date", "date_get_inf", true, false),
    ("std", "date_get_time", "Date", "date_get_time", true, false),
    ("std", "date_get_utc_inf", "Date", "date_get_utc_inf", true, false),
    ("std", "date_new", "Date", "date_new", true, false),
    ("std", "date_now", "Date", "date_now", true, false),
    ("std", "date_to_string", "Date", "date_to_string", true, false),
    ("std", "deque_alloc", "sys.thread.Deque", "alloc", true, false),
    ("std", "dyn_compare", "Reflect", "compare", true, true),
    ("std", "enum_parameters", "Type", "_enumParameters", true, false),
    ("std", "exception_stack", "haxe.NativeStackTrace", "exceptionStack", true, true),
    ("std", "exception_stack_raw", "haxe.NativeStackTrace", "exceptionStackRaw", true, false),
    ("std", "field_name", "hl.Profile", "getFieldName", true, true),
    ("std", "file_close", "sys.io.FileInput", "file_close", true, false),
    ("std", "file_contents", "sys.io.File", "file_contents", true, false),
    ("std", "file_eof", "sys.io.FileInput", "file_eof", true, false),
    ("std", "file_flush", "sys.io.FileOutput", "file_flush", true, false),
    ("std", "file_open", "sys.io.File", "file_open", true, false),
    ("std", "file_read", "sys.io.FileInput", "file_read", true, false),
    ("std", "file_read_char", "sys.io.FileInput", "file_read_char", true, false),
    ("std", "file_seek", "sys.io.FileInput", "file_seek", true, false),
    ("std", "file_stderr", "Sys", "file_stderr", true, false),
    ("std", "file_stdin", "Sys", "file_stdin", true, false),
    ("std", "file_stdout", "Sys", "file_stdout", true, false),
    ("std", "file_tell", "sys.io.FileInput", "file_tell", true, false),
    ("std", "file_write", "sys.io.FileOutput", "file_write", true, false),
    ("std", "file_write_char", "sys.io.FileOutput", "file_write_char", true, false),
    ("std", "fun_compare", "Reflect", "compareMethods", true, true),
    ("std", "gc_dump_memory", "hl.Gc", "_dump", true, false),
    ("std", "gc_enable", "hl.Gc", "enable", true, true),
    ("std", "gc_get_flags", "hl.Gc", "_get_flags", true, false),
    ("std", "gc_major", "hl.Gc", "major", true, true),
    ("std", "gc_set_flags", "hl.Gc", "_set_flags", true, false),
    ("std", "gc_stats", "hl.Gc", "_stats", true, false),
    ("std", "get_closure_value", "hl.Api", "getClosureValue", true, true),
    ("std", "get_global_bits", "hl.Profile", "get_globalBits", true, false),
    ("std", "get_thread_bits", "hl.Profile", "get_threadBits", true, false),
    ("std", "get_virtual_value", "hl.Api", "getVirtualValue", true, true),
    ("std", "hash", "hl.Bytes", "hash", false, false),
    ("std", "hballoc", "hl.types.BytesMap", "alloc", true, false),
    ("std", "hbclear", "hl.types.BytesMap", "clear", false, true),
    ("std", "hbexists", "hl.types.BytesMap", "exists", false, true),
    ("std", "hbget", "hl.types.BytesMap", "get", false, true),
    ("std", "hbkeys", "hl.types.BytesMap", "keysArray", false, true),
    ("std", "hbremove", "hl.types.BytesMap", "remove", false, true),
    ("std", "hbset", "hl.types.BytesMap", "set", false, true),
    ("std", "hbvalues", "hl.types.BytesMap", "valuesArray", false, true),
    ("std", "hi64alloc", "hl.types.Int64Map", "alloc", true, false),
    ("std", "hi64clear", "hl.types.Int64Map", "clear", false, true),
    ("std", "hi64exists", "hl.types.Int64Map", "exists", false, true),
    ("std", "hi64get", "hl.types.Int64Map", "get", false, true),
    ("std", "hi64keys", "hl.types.Int64Map", "keysArray", false, true),
    ("std", "hi64remove", "hl.types.Int64Map", "remove", false, true),
    ("std", "hi64set", "hl.types.Int64Map", "set", false, true),
    ("std", "hi64values", "hl.types.Int64Map", "valuesArray", false, true),
    ("std", "hialloc", "hl.types.IntMap", "alloc", true, false),
    ("std", "hiclear", "hl.types.IntMap", "clear", false, true),
    ("std", "hiexists", "hl.types.IntMap", "exists", false, true),
    ("std", "higet", "hl.types.IntMap", "get", false, true),
    ("std", "hikeys", "hl.types.IntMap", "keysArray", false, true),
    ("std", "hiremove", "hl.types.IntMap", "remove", false, true),
    ("std", "hiset", "hl.types.IntMap", "set", false, true),
    ("std", "hivalues", "hl.types.IntMap", "valuesArray", false, true),
    ("std", "hoalloc", "hl.types.ObjectMap", "alloc", true, false),
    ("std", "hoclear", "hl.types.ObjectMap", "clear", false, true),
    ("std", "hoexists", "hl.types.ObjectMap", "exists", false, true),
    ("std", "hoget", "hl.types.ObjectMap", "get", false, true),
    ("std", "hokeys", "hl.types.ObjectMap", "keysArray", false, true),
    ("std", "horemove", "hl.types.ObjectMap", "remove", false, true),
    ("std", "hoset", "hl.types.ObjectMap", "set", false, true),
    ("std", "host_local", "sys.net.Host", "host_local", true, false),
    ("std", "host_resolve", "sys.net.Host", "host_resolve", true, false),
    ("std", "host_reverse", "sys.net.Host", "host_reverse", true, false),
    ("std", "host_to_string", "sys.net.Host", "host_to_string", true, false),
    ("std", "hovalues", "hl.types.ObjectMap", "valuesArray", false, true),
    ("std", "is_prim_loaded", "hl.Api", "isPrimLoaded", true, true),
    ("std", "lock_create", "sys.thread.Lock", "lock_create", true, false),
    ("std", "lock_release", "sys.thread.Lock", "lock_release", true, false),
    ("std", "lock_wait", "sys.thread.Lock", "lock_wait", true, false),
    ("std", "make_closure", "hl.Api", "makeClosure", true, true),
    ("std", "make_var_args", "hl.Api", "makeVarArgs", true, true),
    ("std", "math_abs", "Math", "abs", true, true),
    ("std", "math_acos", "Math", "acos", true, true),
    ("std", "math_asin", "Math", "asin", true, true),
    ("std", "math_atan", "Math", "atan", true, true),
    ("std", "math_atan2", "Math", "atan2", true, true),
    ("std", "math_ceil", "Math", "ceil", true, true),
    ("std", "math_cos", "Math", "cos", true, true),
    ("std", "math_exp", "Math", "exp", true, true),
    ("std", "math_fceil", "Math", "fceil", true, true),
    ("std", "math_ffloor", "Math", "ffloor", true, true),
    ("std", "math_floor", "Math", "floor", true, true),
    ("std", "math_fround", "Math", "fround", true, true),
    ("std", "math_isfinite", "Math", "isFinite", true, true),
    ("std", "math_isnan", "Math", "isNaN", true, true),
    ("std", "math_log", "Math", "log", true, true),
    ("std", "math_pow", "Math", "pow", true, true),
    ("std", "math_round", "Math", "round", true, true),
    ("std", "math_sin", "Math", "sin", true, true),
    ("std", "math_sqrt", "Math", "sqrt", true, true),
    ("std", "math_tan", "Math", "tan", true, true),
    ("std", "mutex_acquire", "sys.thread.Mutex", "acquire", false, true),
    ("std", "mutex_alloc", "sys.thread.Mutex", "alloc", true, true),
    ("std", "mutex_release", "sys.thread.Mutex", "release", false, true),
    ("std", "mutex_try_acquire", "sys.thread.Mutex", "tryAcquire", false, true),
    ("std", "no_closure", "hl.Api", "noClosure", true, true),
    ("std", "obj_copy", "Reflect", "copy", true, true),
    ("std", "obj_delete_field", "hl.Api", "deleteField", true, true),
    ("std", "obj_fields", "Reflect", "getObjectFields", true, false),
    ("std", "obj_get_field", "hl.Api", "getField", true, true),
    ("std", "obj_has_field", "hl.Api", "hasField", true, true),
    ("std", "obj_set_field", "hl.Api", "setField", true, true),
    ("std", "parse_float", "hl.Bytes", "parseFloat", false, true),
    ("std", "parse_int", "hl.Bytes", "parseInt", false, true),
    ("std", "process_close", "sys.io.Process", "_close", true, false),
    ("std", "process_exit", "sys.io.Process", "_exit", true, false),
    ("std", "process_kill", "sys.io.Process", "_kill", true, false),
    ("std", "process_pid", "sys.io.Process", "_pid", true, false),
    ("std", "process_run", "sys.io.Process", "_run", true, false),
    ("std", "ptr_compare", "hl.Api", "comparePointer", true, true),
    ("std", "regexp_match", "EReg", "regexp_match", true, false),
    ("std", "regexp_matched_pos", "EReg", "regexp_matched_pos", true, false),
    ("std", "regexp_new_options", "EReg", "regexp_new_options", true, false),
    ("std", "rnd_float", "Std", "rnd_float", true, false),
    ("std", "rnd_init_system", "Std", "rnd_sys", true, false),
    ("std", "rnd_int", "Std", "rnd_int", true, false),
    ("std", "semaphore_acquire", "sys.thread.Semaphore", "acquire", false, true),
    ("std", "semaphore_alloc", "sys.thread.Semaphore", "alloc", true, false),
    ("std", "semaphore_release", "sys.thread.Semaphore", "release", false, true),
    ("std", "semaphore_try_acquire", "sys.thread.Semaphore", "tryAcquire", false, true),
    ("std", "set_error_handler", "hl.Api", "setErrorHandler", true, true),
    ("std", "socket_accept", "sys.net.Socket", "socket_accept", true, false),
    ("std", "socket_bind", "sys.net.Socket", "socket_bind", true, false),
    ("std", "socket_close", "sys.net.Socket", "socket_close", true, false),
    ("std", "socket_connect", "sys.net.Socket", "socket_connect", true, false),
    ("std", "socket_fd_size", "sys.net.Socket", "socket_fd_size", true, false),
    ("std", "socket_host", "sys.net.Socket", "socket_host", true, false),
    ("std", "socket_init", "sys.net.Socket", "socket_init", true, false),
    ("std", "socket_listen", "sys.net.Socket", "socket_listen", true, false),
    ("std", "socket_new", "sys.net.Socket", "socket_new", true, false),
    ("std", "socket_peer", "sys.net.Socket", "socket_peer", true, false),
    ("std", "socket_recv_from", "sys.net.UdpSocket", "socket_recv_from", true, false),
    ("std", "socket_select", "sys.net.Socket", "socket_select", true, false),
    ("std", "socket_send_to", "sys.net.UdpSocket", "socket_send_to", true, false),
    ("std", "socket_set_blocking", "sys.net.Socket", "socket_set_blocking", true, false),
    ("std", "socket_set_broadcast", "sys.net.UdpSocket", "socket_set_broadcast", true, false),
    ("std", "socket_set_fast_send", "sys.net.Socket", "socket_set_fast_send", true, false),
    ("std", "socket_set_timeout", "sys.net.Socket", "socket_set_timeout", true, false),
    ("std", "socket_shutdown", "sys.net.Socket", "socket_shutdown", true, false),
    ("std", "sys_args", "Sys", "sys_args", true, false),
    ("std", "sys_command", "Sys", "sys_command", true, false),
    ("std", "sys_cpu_time", "Sys", "cpuTime", true, true),
    ("std", "sys_create_dir", "sys.FileSystem", "sys_create_dir", true, false),
    ("std", "sys_delete", "sys.FileSystem", "sys_delete", true, false),
    ("std", "sys_env", "Sys", "sys_env", true, false),
    ("std", "sys_exe_path", "Sys", "sys_exe_path", true, false),
    ("std", "sys_exists", "sys.FileSystem", "sys_exists", true, false),
    ("std", "sys_exit", "Sys", "exit", true, true),
    ("std", "sys_full_path", "sys.FileSystem", "sys_full_path", true, false),
    ("std", "sys_get_char", "Sys", "getChar", true, true),
    ("std", "sys_get_cwd", "Sys", "get_cwd", true, false),
    ("std", "sys_get_env", "Sys", "get_env", true, false),
    ("std", "sys_hl_file", "Sys", "sys_hl_file", true, false),
    ("std", "sys_is64", "hl.Api", "is64", true, true),
    ("std", "sys_is_dir", "sys.FileSystem", "sys_is_dir", true, false),
    ("std", "sys_print", "Sys", "sys_print", true, false),
    ("std", "sys_profile_event", "hl.Profile", "sys_profile_event", true, false),
    ("std", "sys_put_env", "Sys", "put_env", true, false),
    ("std", "sys_read_dir", "sys.FileSystem", "sys_read_dir", true, false),
    ("std", "sys_remove_dir", "sys.FileSystem", "sys_remove_dir", true, false),
    ("std", "sys_rename", "sys.FileSystem", "sys_rename", true, false),
    ("std", "sys_set_cwd", "Sys", "set_cwd", true, false),
    ("std", "sys_set_time_locale", "Sys", "set_time_locale", true, false),
    ("std", "sys_sleep", "Sys", "sleep", true, true),
    ("std", "sys_stat", "sys.FileSystem", "sys_stat", true, false),
    ("std", "sys_string", "Sys", "sys_string", true, false),
    ("std", "sys_time", "Sys", "time", true, true),
    ("std", "sys_utf8_path", "Sys", "sys_utf8_path", true, false),
    ("std", "tls_alloc", "sys.thread.Tls", "tls_alloc", true, false),
    ("std", "tls_get", "sys.thread.Tls", "tls_get", true, false),
    ("std", "tls_set", "sys.thread.Tls", "tls_set", true, false),
    ("std", "track_count", "hl.Profile", "track_count", true, false),
    ("std", "track_entry", "hl.Profile", "track_entry", true, false),
    ("std", "track_get_bits", "hl.Profile", "track_get_bits", true, false),
    ("std", "track_lock", "hl.Profile", "track_lock", true, false),
    ("std", "track_reset", "hl.Profile", "reset", true, true),
    ("std", "track_set_bits", "hl.Profile", "track_set_bits", true, false),
    ("std", "track_set_depth", "hl.Profile", "setMaxDepth", true, true),
    ("std", "type_args_count", "hl.Type", "getArgsCount", false, true),
    ("std", "type_enum_eq", "Type", "enumEq", true, true),
    ("std", "type_enum_fields", "hl.Type", "getEnumFields", false, true),
    ("std", "type_enum_values", "hl.Type", "getEnumValues", false, true),
    ("std", "type_get_global", "hl.Type", "getGlobal", false, true),
    ("std", "type_instance_fields", "hl.Type", "getInstanceFields", false, true),
    ("std", "type_name", "hl.Type", "getNameBytes", false, false),
    ("std", "type_safe_cast", "hl.Type", "safeCast", false, true),
    ("std", "type_set_global", "hl.Type", "setGlobal", false, true),
    ("std", "type_super", "hl.Type", "getSuper", false, true),
    ("std", "ucs2_lower", "hl.Bytes", "ucs2Lower", false, false),
    ("std", "ucs2_upper", "hl.Bytes", "ucs2Upper", false, false),
    ("std", "ucs2length", "hl.Bytes", "ucs2Length", false, true),
    ("std", "url_decode", "hl.Bytes", "urlDecode", false, false),
    ("std", "url_encode", "hl.Bytes", "urlEncode", false, false),
    ("std", "utf16_to_utf8", "hl.Bytes", "utf16ToUtf8", false, true),
    ("std", "utf8_to_utf16", "hl.Bytes", "utf8ToUtf16", false, true),
    ("std", "value_cast", "hl.Api", "safeCast", true, true),
    ("std", "value_to_string", "hl.Bytes", "fromValue", true, true),
    ("ui", "ui_button_new", "hl.UI.Button", "button_new", true, false),
    ("ui", "ui_choose_file", "hl.UI", "_chooseFile", true, false),
    ("ui", "ui_close_console", "hl.UI", "closeConsole", true, true),
    ("ui", "ui_dialog", "hl.UI", "_dialog", true, false),
    ("ui", "ui_init", "hl.UI", "init", true, false),
    ("ui", "ui_loop", "hl.UI", "loop", true, true),
    ("ui", "ui_sentinel_is_paused", "hl.UI.Sentinel", "is_paused", true, false),
    ("ui", "ui_sentinel_pause", "hl.UI.Sentinel", "_pause", true, false),
    ("ui", "ui_sentinel_tick", "hl.UI.Sentinel", "_tick", true, false),
    ("ui", "ui_start_sentinel", "hl.UI.Sentinel", "create_sentinel", true, false),
    ("ui", "ui_stop_loop", "hl.UI", "stopLoop", true, true),
    ("ui", "ui_win_destroy", "hl.UI.Window", "win_destroy", true, false),
    ("ui", "ui_win_set_enable", "hl.UI.Window", "win_set_enable", true, false),
    ("ui", "ui_win_set_text", "hl.UI.Window", "win_set_text", true, false),
    ("ui", "ui_winlog_new", "hl.UI.WinLog", "winlog_new", true, false),
    ("ui", "ui_winlog_set_text", "hl.UI.WinLog", "winlog_set_text", true, false),
    ("uv", "close_handle", "hl.uv.Handle", "close_handle", true, false),
    ("uv", "default_loop", "hl.uv.Loop", "default_loop", true, false),
    ("uv", "fs_start_wrap", "hl.uv.Fs", "fs_start_wrap", true, false),
    ("uv", "fs_stop_wrap", "hl.uv.Fs", "fs_stop_wrap", true, false),
    ("uv", "loop_alive", "hl.uv.Loop", "alive", false, true),
    ("uv", "loop_close", "hl.uv.Loop", "close", false, true),
    ("uv", "run", "hl.uv.Loop", "run", false, true),
    ("uv", "stop", "hl.uv.Loop", "stop", false, true),
    ("uv", "stream_listen", "hl.uv.Stream", "stream_listen", true, false),
    ("uv", "stream_read_start", "hl.uv.Stream", "stream_read_start", true, false),
    ("uv", "stream_read_stop", "hl.uv.Stream", "stream_read_stop", true, false),
    ("uv", "stream_write", "hl.uv.Stream", "stream_write", true, false),
    ("uv", "tcp_accept_wrap", "hl.uv.Tcp", "tcp_accept_wrap", true, false),
    ("uv", "tcp_bind_wrap", "hl.uv.Tcp", "tcp_bind_wrap", true, false),
    ("uv", "tcp_connect_wrap", "hl.uv.Tcp", "tcp_connect_wrap", true, false),
    ("uv", "tcp_init_wrap", "hl.uv.Tcp", "tcp_init_wrap", true, false),
    ("uv", "tcp_nodelay_wrap", "hl.uv.Tcp", "tcp_nodelay_wrap", true, false),
];

/// `type path -> private members`, port of crashlink
/// `stdlib/private.py` `PRIVATE_STD_MEMBERS`.
static PRIVATE_STD_MEMBERS: &[(&str, &[&str])] = &[
    ("Date", &["date_from_string", "date_from_time", "date_get_inf", "date_get_time", "date_get_utc_inf", "date_new", "date_now", "date_to_string", "fromInt", "t"]),
    ("EReg", &["escapeRegExpRe", "global", "last", "len", "p", "r", "regexp_match", "regexp_matched_pos", "regexp_new_options"]),
    ("IntIterator", &["max", "min"]),
    ("Reflect", &["_makeVarArgs", "getObjectFields"]),
    ("Std", &["__add__", "__init__", "rnd", "rnd_float", "rnd_int", "rnd_sys", "toStringDepth"]),
    ("String", &["__add__", "__alloc__", "__compare", "__string", "bytes", "call_toString", "findChar", "fromUCS2", "fromUTF8", "toUtf8"]),
    ("StringBuf", &["__add", "__expand", "b", "get_length", "pos", "size"]),
    ("Sys", &["__init__", "file_stderr", "file_stdin", "file_stdout", "getPath", "get_cwd", "get_env", "makePath", "put_env", "set_cwd", "set_time_locale", "sys_args", "sys_command", "sys_env", "sys_exe_path", "sys_hl_file", "sys_print", "sys_program_path", "sys_string", "sys_utf8_path", "utf8Path"]),
    ("Type", &["_enumParameters", "allTypes", "get_allTypes", "init", "initClass", "initEnum", "register"]),
    ("UInt", &["add", "addWithFloat", "and", "div", "divFloat", "equalsFloat", "equalsInt", "floatDiv", "floatGt", "floatGte", "floatLt", "floatLte", "floatMod", "floatSub", "gt", "gtFloat", "gte", "gteFloat", "lt", "ltFloat", "lte", "lteFloat", "mod", "modFloat", "mul", "mulWithFloat", "negBits", "notEqualsFloat", "notEqualsInt", "or", "postfixDecrement", "postfixIncrement", "prefixDecrement", "prefixIncrement", "shl", "shr", "sub", "subFloat", "toFloat", "toInt", "toString", "ushr", "xor"]),
    ("Xml", &["attributeMap", "children", "ensureElementType", "new"]),
    ("haxe.Exception", &["__exceptionMessage", "__exceptionStack", "__nativeException", "__nativeStack", "__previousException", "__shiftStack", "__skipStack", "__unshiftStack", "caught", "get_message", "get_native", "get_previous", "get_stack", "thrown", "unwrap"]),
    ("haxe.Int64", &["MASK", "addInt", "complement", "divInt", "eqInt", "get_high", "get_low", "get_val", "intDiv", "intGte", "intMod", "intSub", "lt", "modInt", "mulInt", "neqInt", "new", "postDecrement", "postIncrement", "preDecrement", "preIncrement", "set_high", "set_low", "set_val", "subInt", "val"]),
    ("haxe.MainLoop", &["tick"]),
    ("haxe.NativeStackTrace", &["callStackRaw", "exceptionStackRaw", "resolveSymbol"]),
    ("haxe.Resource", &["__init__", "content"]),
    ("haxe.ds.IntMap", &["h"]),
    ("haxe.ds.List", &["h", "q"]),
    ("haxe.ds.StringMap", &["h"]),
    ("haxe.ds.StringMap.StringMapKeysIterator", &["arr", "length", "pos"]),
    ("haxe.ds.Vector", &["get_length"]),
    ("haxe.format.JsonParser", &["doParse", "invalidChar", "invalidNumber", "new", "nextChar", "parseNumber", "parseRec", "parseString", "pos", "str"]),
    ("haxe.io.Bytes", &["alignBuffer", "b", "new", "out", "outRange"]),
    ("haxe.io.BytesBuffer", &["__add", "__expand", "b", "get_length", "pos", "size"]),
    ("haxe.io.BytesInput", &["b", "len", "pos", "totlen"]),
    ("haxe.io.FPHelper", &["helper", "i64tmp"]),
    ("haxe.zip.Compress", &["deflate_bound", "deflate_buffer", "deflate_init", "done", "read", "s"]),
    ("haxe.zip.Uncompress", &["done", "inflate_buffer", "inflate_init", "read", "s", "zip_end", "zip_flush_mode"]),
    ("hl.Bytes", &["alloc", "from_address", "get_address", "hash", "ucs2Lower", "ucs2Upper", "urlDecode", "urlEncode"]),
    ("hl.BytesAccess", &["get_nullValue", "get_sizeBits"]),
    ("hl.CArray", &["alloc_carray", "get", "getIndex", "getLen", "get_length"]),
    ("hl.Format.Mikktspace", &["_compute"]),
    ("hl.Gc", &["_dump", "_get_flags", "_set_flags", "_stats", "get_flags", "set_flags"]),
    ("hl.I64", &["add", "and", "compl", "decr", "div", "eq", "gt", "gte", "implicitToInt", "incr", "lt", "lte", "mod", "mul", "neg", "or", "pdecr", "pincr", "shl", "shr", "sub", "ushr", "xor"]),
    ("hl.NativeArray", &["get", "get_length", "set"]),
    ("hl.NativeArray.NativeArrayIterator", &["arr", "length", "pos"]),
    ("hl.NativeArray.NativeArrayKeyValueIterator", &["arr", "length", "pos"]),
    ("hl.Profile", &["BUFSIZE", "KINDS", "__init__", "buf", "get_globalBits", "get_threadBits", "resolveSymbol", "resolve_symbol", "set_globalBits", "set_threadBits", "sys_profile_event", "track_count", "track_entry", "track_get_bits", "track_init", "track_lock", "track_set_bits"]),
    ("hl.Type", &["getNameBytes", "get_kind"]),
    ("hl.UI", &["__init__", "_chooseFile", "_dialog", "_getClipboardText", "_setClipboardText", "chooseFile", "init"]),
    ("hl.UI.Button", &["button_new"]),
    ("hl.UI.Sentinel", &["_pause", "_tick", "create_sentinel", "get_pause", "is_paused", "set_pause"]),
    ("hl.UI.WinLog", &["winlog_new", "winlog_set_text"]),
    ("hl.UI.Window", &["h", "win_destroy", "win_set_enable", "win_set_text"]),
    ("hl.types.ArrayBase", &["__cast", "isArrayObj"]),
    ("hl.types.ArrayBytes", &["__expand", "bytes", "size"]),
    ("hl.types.ArrayBytes.BytesIterator", &["a"]),
    ("hl.types.ArrayDyn", &["__cast", "__compare", "__get_field", "allowReinterpret", "array", "get_length"]),
    ("hl.types.ArrayDyn.ArrayDynIterator", &["a"]),
    ("hl.types.ArrayObj", &["__expand", "array"]),
    ("hl.types.ArrayObj.ArrayObjIterator", &["arr"]),
    ("hl.types.BytesMap", &["alloc"]),
    ("hl.types.Int64Map", &["alloc"]),
    ("hl.types.IntMap", &["alloc"]),
    ("hl.types.ObjectMap", &["alloc"]),
    ("hl.uv.Fs", &["fs_start_wrap", "fs_stop_wrap"]),
    ("hl.uv.Handle", &["close_handle", "new"]),
    ("hl.uv.Loop", &["default_loop", "loopEvent"]),
    ("hl.uv.Stream", &["stream_listen", "stream_read_start", "stream_read_stop", "stream_write"]),
    ("hl.uv.Tcp", &["tcp_accept_wrap", "tcp_bind_wrap", "tcp_connect_wrap", "tcp_init_wrap", "tcp_nodelay_wrap"]),
    ("sys.FileSystem", &["makeCompatiblePath", "sys_create_dir", "sys_delete", "sys_exists", "sys_full_path", "sys_is_dir", "sys_read_dir", "sys_remove_dir", "sys_rename", "sys_stat"]),
    ("sys.db.Mysql", &["INIT_DONE"]),
    ("sys.db.Mysql.MysqlConnection", &["close_wrap", "connect_wrap", "escape_wrap", "h", "new", "request_wrap", "select_db_wrap", "setConvFuns"]),
    ("sys.db.Mysql.MysqlResultSet", &["cache", "get_length", "get_nfields", "new", "r", "result_get", "result_get_fields_names", "result_get_float", "result_get_int", "result_get_length", "result_get_nfields", "result_next"]),
    ("sys.db.Sqlite.SqliteConnection", &["c"]),
    ("sys.db.Sqlite.SqliteResultSet", &["cache", "doNext", "get_length", "get_nfields", "names", "r"]),
    ("sys.io.File", &["file_contents", "file_open"]),
    ("sys.io.FileInput", &["__f", "file_close", "file_eof", "file_read", "file_read_char", "file_seek", "file_tell", "new"]),
    ("sys.io.FileOutput", &["__f", "file_flush", "file_write", "file_write_char", "new"]),
    ("sys.io.Process", &["_close", "_exit", "_kill", "_pid", "_run", "isWin", "p"]),
    ("sys.io.Process.Stdin", &["_stdin_close", "_stdin_write", "buf", "p"]),
    ("sys.io.Process.Stdout", &["_stderr_read", "_stdout_read", "buf", "out", "p"]),
    ("sys.net.Host", &["host_local", "host_resolve", "host_reverse", "host_to_string"]),
    ("sys.net.Socket", &["__init__", "__s", "curTmpSize", "h", "init", "ip", "makeArray", "outArray", "socket_accept", "socket_bind", "socket_close", "socket_connect", "socket_fd_size", "socket_host", "socket_init", "socket_listen", "socket_new", "socket_peer", "socket_select", "socket_set_blocking", "socket_set_fast_send", "socket_set_timeout", "socket_shutdown", "sothers", "sread", "swrite", "tmp", "tmpSize"]),
    ("sys.net.Socket.SocketInput", &["sock", "socket_recv", "socket_recv_char"]),
    ("sys.net.Socket.SocketOutput", &["sock", "socket_send", "socket_send_char"]),
    ("sys.net.UdpSocket", &["socket_recv_from", "socket_send_to", "socket_set_broadcast"]),
    ("sys.ssl.Certificate", &["__h", "__x", "cert_add_der", "cert_add_pem", "cert_get_altnames", "cert_get_issuer", "cert_get_next", "cert_get_notafter", "cert_get_notbefore", "cert_get_subject", "cert_load_defaults", "cert_load_file", "cert_load_path", "get_altNames", "get_commonName", "get_notAfter", "get_notBefore", "new"]),
    ("sys.ssl.Context", &["ssl_new"]),
    ("sys.ssl.Context.Config", &["conf_new"]),
    ("sys.ssl.Digest", &["dgst_make", "dgst_sign", "dgst_verify"]),
    ("sys.ssl.Key", &["__k", "key_from_der", "key_from_pem", "new"]),
    ("sys.ssl.Lib", &["__init__", "ssl_init"]),
    ("sys.ssl.Socket", &["altSNIContexts", "buildConfig", "caCert", "conf", "handshakeDone", "hostname", "isBlocking", "ownCert", "ownKey", "sniCallback", "ssl"]),
    ("sys.ssl.Socket.SocketInput", &["__s"]),
    ("sys.ssl.Socket.SocketOutput", &["__s"]),
    ("sys.thread.Condition", &["alloc"]),
    ("sys.thread.Deque", &["alloc"]),
    ("sys.thread.Lock", &["deque", "handle", "lock_create", "lock_release", "lock_wait"]),
    ("sys.thread.Semaphore", &["alloc"]),
    ("sys.thread.Thread", &["get_events", "get_name", "set_name"]),
    ("sys.thread.Thread.HaxeThread", &["UID", "__init__", "createHandle", "currentHandle", "dropThread", "handle", "id", "mainThread", "threads", "threadsMutex"]),
    ("sys.thread.Tls", &["get_value", "set_value", "tls_alloc", "tls_get", "tls_set"]),
];


// ---------------------------------------------------------------------------
// Closure / lambda rendering (port of `pseudo/closures.py` + the
// `IRBoundClosure` and anonymous `IRConst(Function)` branches of
// `pseudo/render.py`, fed by `pseudo/classes.py::_prepare_closures`)
// ---------------------------------------------------------------------------
//
// crashlink decompiles each anonymous function once per class render, then
// attaches shared tables (`_inline_closure_bodies`, `_helper_irs`,
// `_optional_adapters`, `_return_adapters`, `_ctx_closure_bodies`) so a bound
// closure renders as the lambda it came from. We do the same lazily: each
// `RefFun` is lifted + optimized once (cached per `Bytecode`), then
// classified into the shapes the renderers below consume.
//
// Deliberate degradations vs crashlink:
// * `IRBoundClosure.captures` has no IR field, so `_hoist_closure_contexts`
//   cannot rewrite the tree; only the direct `EnumConstruct` context case of
//   `_context_bind` is ported (the optimizer may inline the construct into
//   the `obj` operand).
// * `_find_capture_boxes`/`_unboxed_captures`/`_collapse_adapter_guards` are
//   IR rewrites that live in the optimizer, not the renderer.
// * `__anon_N` helper *declarations* are emitted by the class renderer; the
//   bodies are exposed through [`closure_helper_text`] for that purpose.

/// Marker crashlink uses for capture-context parameter reads inside a helper
/// body (`_CTX_MARK` = `"\x00"`).
const CTX_MARK: char = '\u{0}';

/// One decompiled anonymous function, classified the way
/// `_prepare_closures` classifies it.
pub(crate) struct ClosureHelper {
    /// `_closure_inline_body` / `_closure_context_body`:
    /// `(param names, rendered body)`; `ctx_body` has `\x00N\x00` placeholders
    /// for capture-context reads.
    inline_body: Option<(Vec<String>, String)>,
    ctx_body: Option<(Vec<String>, String)>,
    /// `_void_return_adapter`: the helper only calls its first parameter
    /// with the rest and returns nothing.
    void_return_adapter: bool,
    /// The optimized IR + function, kept for `_forwarded_bind` and
    /// `_inline_block_closure`.
    ir: crate::ir::Ir,
    func: hlbc::types::Function,
    tt: crate::opt::util::TypeTable,
}

thread_local! {
    /// Per-`Bytecode` `(ImageIndex, TypeTable)` for helper lifting.
    static HELPER_IMAGE: RefCell<HashMap<usize, (std::rc::Rc<crate::lift::ImageIndex>, crate::opt::util::TypeTable)>> =
        RefCell::new(HashMap::new());
    /// Decompiled anonymous functions by `(code ptr, findex)`.
    static CLOSURE_HELPERS: RefCell<HashMap<(usize, usize), std::rc::Rc<ClosureHelper>>> =
        RefCell::new(HashMap::new());
    /// Reentrancy guard: a helper body can reference another anonymous
    /// function; a cycle would recurse forever.
    static HELPER_BUSY: RefCell<HashSet<(usize, usize)>> = RefCell::new(HashSet::new());
    /// crashlink `_bind_head`: suppress anonymous inlining while rendering
    /// the head function of a `.bind`.
    static BIND_HEAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn helper_image(
    code: &hlbc::Bytecode,
) -> (std::rc::Rc<crate::lift::ImageIndex>, crate::opt::util::TypeTable) {
    let key = code as *const hlbc::Bytecode as usize;
    HELPER_IMAGE.with(|c| {
        if let Some(hit) = c.borrow().get(&key) {
            return hit.clone();
        }
        let image = std::rc::Rc::new(crate::lift::ImageIndex::build(code));
        let tt = crate::opt::util::TypeTable::new(code);
        c.borrow_mut().insert(key, (image.clone(), tt));
        (image, tt)
    })
}

/// The decompiled + classified anonymous function `findex`, or `None` when
/// `findex` does not resolve to a `Function` or is currently being built.
pub(crate) fn closure_helper(
    code: &hlbc::Bytecode,
    findex: usize,
) -> Option<std::rc::Rc<ClosureHelper>> {
    let key = (code as *const hlbc::Bytecode as usize, findex);
    if let Some(hit) = CLOSURE_HELPERS.with(|c| c.borrow().get(&key).cloned()) {
        return Some(hit);
    }
    if !HELPER_BUSY.with(|b| b.borrow_mut().insert(key)) {
        return None;
    }
    let result = (|| {
        let FunPtr::Fun(func) = code.get(hlbc::types::RefFun(findex)) else {
            return None;
        };
        let (image, tt) = helper_image(code);
        let mut ir = crate::lift::lift_with(code, func, &image);
        crate::opt::optimize_with(code, func, &mut ir, tt);
        Some(std::rc::Rc::new(build_closure_helper(code, func.clone(), ir, tt)))
    })();
    HELPER_BUSY.with(|b| {
        b.borrow_mut().remove(&key);
    });
    if let Some(h) = &result {
        CLOSURE_HELPERS.with(|c| {
            c.borrow_mut().insert(key, h.clone());
        });
    }
    result
}

/// Whether `fun` is an anonymous function: a real `Function` with no method
/// or bound-field name (crashlink `_collect_anonymous_functions`).
pub(crate) fn is_anonymous_fun(code: &hlbc::Bytecode, fun: hlbc::types::RefFun) -> bool {
    matches!(code.get(fun), FunPtr::Fun(_)) && {
        let name = partial_func_name(code, fun);
        name.is_empty() || name == "<none>"
    }
}


/// Haxe keywords that can't be identifiers (same table expr.rs carries).
const LAMBDA_KEYWORDS: &[&str] = &[
    "abstract", "break", "case", "cast", "catch", "class", "continue", "default", "do", "dynamic",
    "else", "enum", "extends", "extern", "false", "final", "for", "function", "if", "implements",
    "import", "in", "inline", "interface", "macro", "new", "null", "operator", "overload",
    "override", "package", "private", "public", "return", "static", "super", "switch", "this",
    "throw", "true", "try", "typedef", "untyped", "using", "var", "while",
];

/// A usable identifier for a lambda parameter / helper local name.
fn ident_name(name: &str) -> String {
    if LAMBDA_KEYWORDS.contains(&name) || name == "this" || name.is_empty() {
        format!("{name}_")
    } else {
        name.to_string()
    }
}

/// The `TypeFun` signature of a function ref.
fn fun_sig<'a>(
    code: &'a hlbc::Bytecode,
    fun: hlbc::types::RefFun,
) -> Option<&'a hlbc::types::TypeFun> {
    match code.get(fun) {
        FunPtr::Fun(f) => f.t.as_fun(code),
        FunPtr::Native(n) => n.t.as_fun(code),
    }
}

/// `disasm._is_pos_infos`: a `Virtual` whose fields are the auto position
/// fields (fileName/lineNumber/className/methodName, optional customParams).
fn is_pos_infos_ty(code: &hlbc::Bytecode, ty: RefType) -> bool {
    let Type::Virtual { fields } = &code[ty] else {
        return false;
    };
    const AUTO: [&str; 4] = ["fileName", "lineNumber", "className", "methodName"];
    let names: Vec<&str> = fields.iter().map(|f| str_of(code, f.name)).collect();
    AUTO.iter().all(|n| names.contains(n))
        && (names.len() == 4 || (names.len() == 5 && names.contains(&"customParams")))
}

/// The version-0 locals bound to registers `0..nargs`, in register order —
/// crashlink's `helper_ir.locals[:len(signature.args)]`.
fn param_names(ir: &crate::ir::Ir, nargs: usize) -> Option<Vec<String>> {
    let mut names: Vec<Option<String>> = vec![None; nargs];
    for l in &ir.locals {
        if l.version == 0 && (l.reg as usize) < nargs {
            names[l.reg as usize] = Some(l.name.to_string());
        }
    }
    names.into_iter().collect()
}

/// Statements of the helper's root block, minus a trailing bare `return;`.
fn helper_statements(ir: &crate::ir::Ir) -> Vec<StmtId> {
    let mut stmts = ir.block(ir.root).to_vec();
    if let Some(&last) = stmts.last() {
        if matches!(ir[last], Stmt::Return { value: None }) {
            stmts.pop();
        }
    }
    stmts
}

/// Render one statement of a helper IR into a single line of text (the
/// `_generate_statements([stmt], ..., 0)` of `_closure_inline_body`).
fn render_helper_stmt(ctx: &Ctx, stmt: StmtId) -> Option<String> {
    let mut out = Out::new();
    super::stmt::render_stmt(ctx, stmt, &mut out);
    let text = out.buf;
    if text.lines().count() != 1 {
        return None;
    }
    let line = text.lines().next()?.trim().to_string();
    let body = line.strip_suffix(';').unwrap_or(&line).trim().to_string();
    if body.is_empty() {
        return None;
    }
    Some(body)
}

/// `_closure_inline_body`: `(param names, rendered body)` when the helper is
/// a single expression that can stand in expression position.
fn closure_inline_body(
    code: &hlbc::Bytecode,
    func: &hlbc::types::Function,
    ir: &crate::ir::Ir,
    tt: crate::opt::util::TypeTable,
) -> Option<(Vec<String>, String)> {
    let statements = helper_statements(ir);
    if statements.len() != 1 {
        return None;
    }
    // `() -> throw x` is typed Dynamic, not the Void function it was.
    if matches!(ir[statements[0]], Stmt::Throw { .. }) {
        return None;
    }
    let sig = func.t.as_fun(code)?;
    let mut names = param_names(ir, sig.args.len())?;
    // A lambda cannot declare a parameter named `this`.
    for (i, n) in names.iter_mut().enumerate() {
        if n == "this" {
            *n = format!("arg{i}");
        }
    }
    // A position parameter is filled in by the compiler.
    if let Some(last) = sig.args.last() {
        if is_pos_infos_ty(code, *last) {
            if let Some(n) = names.last_mut() {
                let inner = n.strip_prefix('?').unwrap_or(n).to_string();
                *n = format!("?{inner}");
            }
        }
    }
    let first = statements[0];
    // A store into a local of its own needs the `var` a block gives it.
    if let Stmt::Assign { target, .. } = ir[first] {
        if let Expr::Local { local } = ir[target] {
            let lname = &ir.locals[local.0 as usize].name;
            if !names.iter().any(|n| {
                n.strip_prefix('?')
                    .unwrap_or(n)
                    .split(" = ")
                    .next()
                    .unwrap_or(n)
                    == lname.as_ref()
            }) {
                return None;
            }
        }
    }
    let hctx = Ctx::new(code, func, ir, tt);
    // Default arguments render as `name = default`.
    for (reg, (value_local, konst)) in &ir.default_args {
        let idx = *reg as usize;
        if idx < names.len() {
            let vname = ir.locals[value_local.0 as usize].name.to_string();
            let mut tmp = Out::new();
            render_expr(&hctx, *konst, &mut tmp);
            names[idx] = format!("{vname} = {}", tmp.buf);
        }
    }
    let mut body = render_helper_stmt(&hctx, first)?;
    // A `trace(...)` statement form ends in a position comment that would
    // swallow the rest of the line.
    if let Stmt::Trace { .. } = ir[first] {
        if let Some(at) = body.rfind(" // {") {
            body = body[..at].trim_end().to_string();
        }
    }
    if let Stmt::Return { value: Some(v) } = ir[first] {
        if let Some(rest) = body.strip_prefix("return ") {
            body = rest.to_string();
        } else {
            let mut tmp = Out::new();
            render_expr(&hctx, v, &mut tmp);
            body = tmp.buf;
        }
    }
    if body.contains('\n') {
        return None;
    }
    Some((names, body))
}

/// The context parameter's local name when `func`'s first parameter is an
/// anonymous (name index 0) enum — crashlink's `_ctx_param_name`.
fn ctx_param_name(code: &hlbc::Bytecode, func: &hlbc::types::Function, ir: &crate::ir::Ir) -> Option<String> {
    let sig = func.t.as_fun(code)?;
    let first = *sig.args.first()?;
    match code.get(first) {
        Type::Enum { name, .. } if name.0 == 0 => {}
        _ => return None,
    }
    ir.locals
        .iter()
        .find(|l| l.version == 0 && l.reg == 0)
        .map(|l| {
            // A lambda cannot declare `this`; crashlink renames it `arg0`.
            if l.name.as_ref() == "this" {
                "arg0".to_string()
            } else {
                l.name.to_string()
            }
        })
}

/// `_closure_context_body`: like [`closure_inline_body`] but the first
/// parameter is an anonymous capture context whose `paramN` reads become
/// `\x00N\x00` placeholders for the creating function to substitute.
fn closure_context_body(
    code: &hlbc::Bytecode,
    func: &hlbc::types::Function,
    ir: &crate::ir::Ir,
    tt: crate::opt::util::TypeTable,
) -> Option<(Vec<String>, String)> {
    let ctx_name = ctx_param_name(code, func, ir)?;
    // crashlink renders the body with `_ctx_param` set so `EnumField` reads
    // on the context local become placeholders; our renderer emits
    // `Type.enumParameters(<ctx>)[N]`, substituted textually below.
    let (params, body) = closure_inline_body(code, func, ir, tt)?;
    let substituted = substitute_ctx_reads(&body, &ctx_name)?;
    // The context itself must not be used beyond those reads.
    if word_boundary_contains(&substituted, &ctx_name) {
        return None;
    }
    Some((params, substituted))
}

/// Replace `Type.enumParameters(<ctx>)[N]` reads in `body` with
/// `\x00N\x00` placeholders. `None` when a read survives unsubstituted.
fn substitute_ctx_reads(body: &str, ctx: &str) -> Option<String> {
    let needle = format!("Type.enumParameters({ctx})");
    if !body.contains(&needle) {
        return Some(body.to_string());
    }
    let mut out = String::with_capacity(body.len());
    let mut rest = body;
    loop {
        let Some(at) = rest.find(&needle) else {
            out.push_str(rest);
            break;
        };
        let before = &rest[..at];
        let after = &rest[at + needle.len()..];
        // `(Type.enumParameters(ctx)[N] : T)` — the `(` sits in `before`.
        let wrapped = before.trim_end().ends_with('(');
        let open_paren_len = if wrapped { before.trim_end().len() - before.trim_end().strip_suffix('(').unwrap().len() } else { 0 };
        let _ = open_paren_len;
        // `[N]` must follow the needle directly (the needle already ends
        // with the call's `)`).
        let after_trim = after.trim_start();
        if !after_trim.starts_with('[') {
            out.push_str(rest);
            break;
        }
        let bracket_pad = after.len() - after_trim.len();
        let digits: String = after_trim[1..]
            .chars()
            .take_while(|c| c.is_ascii_digit())
            .collect();
        if digits.is_empty() {
            return None;
        }
        let idx: usize = digits.parse().ok()?;
        let tail = &after_trim[1 + digits.len()..];
        let Some(close_rel) = tail.find(']') else {
            return None;
        };
        let mut consumed = bracket_pad + 1 + digits.len() + close_rel + 1;
        if wrapped {
            // Expect ` : T)` — balance parens inside the type.
            let t = tail[close_rel + 1..].trim_start();
            if !t.starts_with(':') {
                return None;
            }
            let t = &t[1..];
            let mut depth = 1i32;
            let mut i = 0usize;
            let bytes = t.as_bytes();
            while i < bytes.len() {
                match bytes[i] {
                    b'(' | b'<' | b'[' | b'{' => depth += 1,
                    b')' | b'>' | b']' | b'}' => {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                    _ => {}
                }
                i += 1;
            }
            if depth != 0 {
                return None;
            }
            // consumed covers `[N]` + ` : T)`.
            consumed += (tail.len() - t.len()) + i + 1;
            // Drop the `(` from `before`.
            let keep = before.trim_end();
            let keep = keep.strip_suffix('(').unwrap_or(keep);
            out.push_str(keep);
        } else {
            out.push_str(before);
        }
        out.push(CTX_MARK);
        out.push_str(&idx.to_string());
        out.push(CTX_MARK);
        rest = &after[consumed..];
    }
    Some(out)
}

/// `_lambda_text`: `(params) -> body`, block form when the helper returns
/// Void and the body is a plain expression.
fn lambda_text(
    params: &[String],
    body: &str,
    ret: RefType,
    code: &hlbc::Bytecode,
) -> String {
    let joined = params.join(", ");
    let text = format!("({joined}) -> {body}");
    if !matches!(code.get(ret), Type::Void) {
        return text;
    }
    let plain = body.trim();
    if plain.starts_with('{')
        || plain.starts_with("throw ")
        || plain.starts_with("return ")
        || plain.contains('\n')
    {
        return text;
    }
    format!("({joined}) -> {{ {body}; }}")
}

/// Whether `fun`'s signature returns Void (for [`lambda_text`]).
fn fun_ret_ty(code: &hlbc::Bytecode, fun: hlbc::types::RefFun) -> Option<RefType> {
    fun_sig(code, fun).map(|s| s.ret)
}

/// `_inline_closure`: render a captured closure as the lambda it came from.
fn inline_closure(
    ctx: &Ctx,
    fun: hlbc::types::RefFun,
    obj: ExprId,
    extra_arg_count: usize,
) -> Option<String> {
    let code = ctx.code;
    let helper = closure_helper(code, fun.0)?;
    let (params, body) = helper.inline_body.as_ref()?;
    if params.is_empty() || params.len() - 1 != extra_arg_count {
        return None;
    }
    let obj_str = strip(&scratch(ctx, obj)).to_string();
    let mut body = body.clone();
    if strip(&params[0]) != obj_str {
        // The captured local is named differently here (a shadowing `var r`
        // became `r1`): rename the body's uses of the old name.
        let old = strip(&params[0]).to_string();
        let param_names: Vec<String> = params
            .iter()
            .map(|p| strip(p).split(" = ").next().unwrap_or(p).trim_start_matches('?').to_string())
            .collect();
        if !old.chars().all(|c| c.is_alphanumeric() || c == '_')
            || obj_str == "this"
            || param_names[1..].contains(&old)
            || param_names.contains(&obj_str)
            || word_boundary_contains(&body, &obj_str)
            || word_boundary_contains(&body, &format!("var {old}"))
        {
            return None;
        }
        body = replace_word(&body, &old, &obj_str);
    }
    let ret = fun_ret_ty(code, fun)?;
    Some(lambda_text(&params[1..], &body, ret, code))
}

/// `_inline_anonymous`: a capture-free anonymous function reference renders
/// as its lambda.
fn inline_anonymous(ctx: &Ctx, fun: hlbc::types::RefFun) -> Option<String> {
    if BIND_HEAD.with(|b| b.get()) {
        return None;
    }
    let helper = closure_helper(ctx.code, fun.0)?;
    let (params, body) = helper.inline_body.as_ref()?;
    let ret = fun_ret_ty(ctx.code, fun)?;
    Some(lambda_text(params, body, ret, ctx.code))
}

/// Whether `body` contains `word` at an identifier boundary.
fn word_boundary_contains(text: &str, word: &str) -> bool {
    if word.is_empty() {
        return false;
    }
    let bytes = text.as_bytes();
    let w = word.as_bytes();
    let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut i = 0;
    while i + w.len() <= bytes.len() {
        if &bytes[i..i + w.len()] == w {
            let before_ok = i == 0 || !is_ident(bytes[i - 1]);
            let after = i + w.len();
            let after_ok = after >= bytes.len() || !is_ident(bytes[after]);
            if before_ok && after_ok {
                return true;
            }
        }
        i += 1;
    }
    false
}

/// Replace whole-word occurrences of `from` with `to` (ASCII identifiers).
fn replace_word(text: &str, from: &str, to: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let bytes = text.as_bytes();
    let f = from.as_bytes();
    let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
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
        let ch_len = utf8_len(bytes[i]);
        out.push_str(&text[i..i + ch_len]);
        i += ch_len;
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

// ---------------------------------------------------------------------------
// Adapter classification (`_void_return_adapter`, `_forwarded_bind`,
// `_closure_adapter`, `_context_bind`, `_inline_block_closure`)
// ---------------------------------------------------------------------------

/// `_void_return_adapter`: whether a helper only calls its first parameter
/// with the others and returns nothing (null). Used for `fun.bind`-shaped
/// wrappers the source wrote as a plain function value.
fn void_return_adapter(code: &hlbc::Bytecode, func: &hlbc::types::Function, ir: &crate::ir::Ir) -> bool {
    let Some(sig) = func.t.as_fun(code) else {
        return false;
    };
    if sig.args.is_empty() {
        return false;
    }
    let mut statements = helper_statements(ir);
    // A trailing `return;`/`return null;` is dropped.
    if let Some(&last) = statements.last() {
        let drop = match ir[last] {
            Stmt::Return { value: None } => true,
            Stmt::Return { value: Some(v) } => {
                matches!(ir[v], Expr::Const { value: Const::Null })
            }
            _ => false,
        };
        if drop {
            statements.pop();
        }
    }
    if statements.len() != 1 {
        return false;
    }
    // `return f(args)` or a bare `f(args)` statement.
    let call = match ir[statements[0]] {
        Stmt::Return { value: Some(v) } => v,
        Stmt::Expr { expr } => expr,
        _ => return false,
    };
    let (t, args) = match &ir[call] {
        Expr::Call {
            target: Some(t), args, ..
        } => (*t, args.clone()),
        _ => return false,
    };
    void_call_shape(code, func, ir, t, &args)
}

fn void_call_shape(
    code: &hlbc::Bytecode,
    func: &hlbc::types::Function,
    ir: &crate::ir::Ir,
    target: ExprId,
    args: &[ExprId],
) -> bool {
    let Some(sig) = func.t.as_fun(code) else {
        return false;
    };
    let Some(names) = param_names(ir, sig.args.len()) else {
        return false;
    };
    if names.is_empty() {
        return false;
    }
    let Expr::Local { local } = ir[target] else {
        return false;
    };
    if ir.locals[local.0 as usize].name.as_ref() != names[0] {
        return false;
    }
    args.len() + 1 == names.len()
        && args.iter().enumerate().all(|(i, &a)| {
            matches!(ir[a], Expr::Local { local } if ir.locals[local.0 as usize].name.as_ref() == names[i + 1])
        })
}

/// `_written_after`: whether the local `obj` is assigned after the statement
/// containing `expr` in the function (a lambda would see the new value, a
/// `bind` captures the old one).
fn written_after(ctx: &Ctx, expr: ExprId, obj: LocalId) -> bool {
    // Find the statement (in render order) that contains `expr`, then look
    // for a later `Assign`/`Store` writing `obj`.
    let mut order = Vec::new();
    collect_stmt_order(ctx.ir, ctx.ir.root, &mut order);
    let mut seen_expr = false;
    for s in order {
        if !seen_expr {
            if stmt_contains_expr(ctx.ir, s, expr) {
                seen_expr = true;
            }
            continue;
        }
        if stmt_writes_local(ctx.ir, s, obj) {
            return true;
        }
    }
    false
}

/// Statements of the function in render (DFS source) order.
fn collect_stmt_order(ir: &crate::ir::Ir, root: StmtId, out: &mut Vec<StmtId>) {
    let mut stack = vec![root];
    let mut seen = HashSet::new();
    while let Some(s) = stack.pop() {
        if !seen.insert(s) {
            continue;
        }
        out.push(s);
        let mut kids = ir.child_stmts(s);
        kids.reverse();
        stack.extend(kids);
    }
}

/// Whether `s` contains `e` among its expressions (deep).
fn stmt_contains_expr(ir: &crate::ir::Ir, s: StmtId, e: ExprId) -> bool {
    let mut stack = vec![s];
    let mut seen = HashSet::new();
    while let Some(st) = stack.pop() {
        if !seen.insert(st) {
            continue;
        }
        for ex in ir.child_exprs(st) {
            let mut estack = vec![ex];
            let mut eseen = HashSet::new();
            while let Some(x) = estack.pop() {
                if x == e {
                    return true;
                }
                if eseen.insert(x) {
                    estack.extend(ir.child_expr_exprs(x));
                }
            }
        }
        stack.extend(ir.child_stmts(st));
    }
    false
}

/// Whether `s` writes local `l` (Assign target, Store target, RefSet...).
fn stmt_writes_local(ir: &crate::ir::Ir, s: StmtId, l: LocalId) -> bool {
    match ir[s] {
        Stmt::Assign { target, .. } => expr_is_local(ir, target, l),
        Stmt::RefSet { reference, .. } => expr_is_local(ir, reference, l),
        _ => {
            // Nested statements (a write inside a block still counts).
            ir.child_stmts(s).iter().any(|&c| stmt_writes_local(ir, c, l))
        }
    }
}

fn expr_is_local(ir: &crate::ir::Ir, e: ExprId, l: LocalId) -> bool {
    match ir[e] {
        Expr::Local { local } => local == l,
        Expr::Store { target, .. } => expr_is_local(ir, target, l),
        _ => false,
    }
}

/// crashlink `_is_static_function`: `(full_func_name).owner` ends in `$`.
fn is_static_function_name(code: &hlbc::Bytecode, fun: hlbc::types::RefFun) -> bool {
    let full = full_func_name(code, fun);
    let owner = full.rsplit_once('.').map(|(o, _)| o).unwrap_or("");
    owner.rsplit('.').next().unwrap_or(owner).starts_with('$')
}

/// `_instance_method`: the instance method a call invokes directly (its
/// first argument is the receiver), `None` for statics/abstract members.
fn instance_method_call(ir: &crate::ir::Ir, code: &hlbc::Bytecode, call: ExprId) -> Option<hlbc::types::RefFun> {
    let Expr::Call {
        kind: CallKind::Func,
        target: Some(t),
        ..
    } = ir[call]
    else {
        return None;
    };
    let Expr::Const {
        value: Const::Fun(f),
    } = ir[t]
    else {
        return None;
    };
    if is_static_function_name(code, f) {
        return None;
    }
    // Abstract instance-member exclusion (`abstract.instance`).
    if let FunPtr::Fun(func) = code.get(f) {
        if let Some(ai) = crate::recovery::abstract_of_function(code, func) {
            let img = crate::recovery::image(code);
            let abs = &img.abstracts[ai];
            if !abs.instance.contains(&f) {
                return None;
            }
        }
    }
    Some(f)
}

/// `_forwarded_callee`: the callee text of a forwarded call — `Type.new`
/// for a constructor, the (abstract-aware) static function name otherwise.
fn forwarded_callee(
    ctx: &Ctx,
    helper: &ClosureHelper,
    call: ExprId,
) -> Option<String> {
    let code = ctx.code;
    let hctx = Ctx::new(code, &helper.func, &helper.ir, helper.tt);
    match helper.ir[call] {
        Expr::New { ty, .. } => {
            let tn = super::types::type_name(&hctx, ty);
            Some(format!("{tn}.new"))
        }
        Expr::Call {
            kind: CallKind::Func,
            target: Some(t),
            ..
        } => {
            let Expr::Const {
                value: Const::Fun(f),
            } = helper.ir[t]
            else {
                return None;
            };
            let FunPtr::Fun(func) = code.get(f) else {
                return None;
            };
            // Abstract members render through the abstract's name.
            if let Some(ai) = crate::recovery::abstract_of_function(code, func) {
                let img = ctx.recovery();
                let abs = &img.abstracts[ai];
                let aref = abstract_ref(ctx, abs);
                if Some(f) == abs.constructor {
                    return Some(format!("{aref}.new"));
                }
                if !abs.instance.contains(&f) {
                    return Some(format!(
                        "{aref}.{}",
                        partial_func_name(code, f)
                    ));
                }
                return None;
            }
            if is_static_function_name(code, f) {
                // `_expression_to_haxe(call.target)`: the function's own name.
                let mut tmp = Out::new();
                render_expr(&hctx, t, &mut tmp);
                return Some(tmp.buf);
            }
            None
        }
        _ => None,
    }
}

/// `_abstract_ref`: how `ctx`'s function names `abs` — unqualified within
/// its module, qualified elsewhere.
fn abstract_ref(ctx: &Ctx, abs: &crate::recovery::AbstractInfo) -> String {
    // The caller's module: its own abstract's module, else the module of
    // its full name.
    let caller_module = crate::recovery::abstract_of_function(ctx.code, ctx.func)
        .map(|ai| ctx.recovery().abstracts[ai].module())
        .unwrap_or_else(|| {
            crate::opt::util::full_func_name(ctx.code, ctx.func.findex)
                .rsplit_once('.')
                .map(|(o, _)| o.to_string())
                .unwrap_or_default()
        });
    if caller_module == abs.module() {
        abs.name().to_string()
    } else {
        abs.path.clone()
    }
}

/// `_forwarded_bind`: `Class.function.bind(..)` when the helper a bound
/// closure runs only forwards its parameters to that function.
fn forwarded_bind(ctx: &Ctx, _fun: hlbc::types::RefFun, obj_str: &str, helper: &ClosureHelper) -> Option<String> {
    let code = ctx.code;
    let func = &helper.func;
    let ir = &helper.ir;
    let Some(sig) = func.t.as_fun(code) else {
        return None;
    };
    let names = param_names(ir, sig.args.len())?;
    if names.is_empty() {
        return None;
    }
    let statements = helper_statements(ir);
    // A trailing bare `return;` is dropped (helper_statements already does).
    if statements.len() != 1 {
        return None;
    }
    // The single statement is `return call` or a bare call statement.
    let call = match ir[statements[0]] {
        Stmt::Return { value: Some(v) } => v,
        Stmt::Expr { expr } => expr,
        _ => return None,
    };
    let args: Vec<ExprId> = match &ir[call] {
        Expr::Call { args, .. } => args.clone(),
        Expr::New { args, .. } => args.clone(),
        _ => return None,
    };
    if args.is_empty() {
        // `f()` forwards nothing — crashlink requires `args` non-empty? It
        // checks `args is None or any(not IRLocal)`; empty list passes, but
        // `names.count(bound)!=1` fails since bound isn't used. Keep parity.
    }
    let arg_names: Vec<String> = args
        .iter()
        .map(|&a| match ir[a] {
            Expr::Local { local } => Some(ir.locals[local.0 as usize].name.to_string()),
            _ => None,
        })
        .collect::<Option<_>>()?;
    let bound = &names[0];
    let unbound = &names[1..];
    if arg_names.iter().filter(|n| *n == bound).count() != 1 {
        return None;
    }
    if arg_names.iter().filter(|n| n.as_str() != bound).cloned().collect::<Vec<_>>() != unbound.to_vec() {
        return None;
    }
    let mut slots: Vec<String> = arg_names
        .iter()
        .map(|n| {
            if n == bound {
                obj_str.to_string()
            } else {
                "_".to_string()
            }
        })
        .collect();
    while slots.len() > 1 && slots.last().is_some_and(|s| s == "_") {
        slots.pop();
    }
    // Receiver-is-bound-value instance method: `obj.method.bind()`.
    if arg_names.first().is_some_and(|n| n == bound) {
        if let Some(method) = instance_method_call(ir, code, call) {
            let receiver = if is_lambda_text(obj_str) {
                format!("({obj_str})")
            } else {
                obj_str.to_string()
            };
            return Some(format!(
                "{receiver}.{}.bind()",
                partial_func_name(code, method)
            ));
        }
    }
    let callee = forwarded_callee(ctx, helper, call)?;
    Some(format!("{callee}.bind({})", slots.join(", ")))
}

/// `_closure_adapter`: the captured function itself when the bound helper
/// only forwards to it — Haxe re-adapts the function value when the result
/// is recompiled, so source wrote the function.
///
/// `obj_ty` is the bound object's expression type (the captured function's
/// type), `helper` the decompiled bound function.
fn closure_adapter(
    ctx: &Ctx,
    fun: hlbc::types::RefFun,
    obj: ExprId,
    obj_str: &str,
    helper: Option<&ClosureHelper>,
) -> Option<String> {
    let code = ctx.code;
    let Some(helper) = helper else {
        return None;
    };
    // `_return_adapters`: helper only calls param0 with the rest, returns
    // nothing — the source wrote the function value itself.
    if helper.void_return_adapter {
        return Some(obj_str.to_string());
    }
    let (params, body) = helper.inline_body.as_ref()?;
    if params.is_empty() {
        return None;
    }
    // Nothing is converted when the captured and helper signatures agree —
    // the source wrote the lambda that calls it. crashlink compares the
    // `disasm.type_name`s of the captured Fun's args/ret against the
    // helper's args[1:]/ret.
    let captured = expr_type(ctx.code, &ctx.tt, ctx.ir, obj);
    let helper_ty = fun_ret_ty(code, fun).map(|_| ());
    let _ = helper_ty;
    if let (Some(captured_fun), Some(helper_sig)) = (
        captured.as_fun(code),
        fun_sig(code, fun),
    ) {
        let same_args = captured_fun.args.len() + 1 == helper_sig.args.len()
            && captured_fun
                .args
                .iter()
                .zip(helper_sig.args.iter().skip(1))
                .all(|(a, b)| a == b);
        let same_ret = captured_fun.ret == helper_sig.ret;
        if same_args && same_ret {
            return None;
        }
    }
    // The body must be exactly `<p0>(<p1>, <p2>, ...)` where each forwarded
    // parameter may be wrapped in `cast(pN, Int|Float|Bool)`.
    if !forwarded_body_matches(strip(body), params) {
        return None;
    }
    Some(obj_str.to_string())
}

/// Whether `body` is `<p0>(arg, ...)` with each arg the bare parameter or
/// `cast(param, Int|Float|Bool)` (crashlink's forwarded-args fullmatch).
fn forwarded_body_matches(body: &str, params: &[String]) -> bool {
    let p0 = strip(&params[0]);
    let Some(open) = body.find('(') else {
        return false;
    };
    if strip(&body[..open]) != p0 {
        return false;
    }
    if !body.ends_with(')') {
        return false;
    }
    let inner = &body[open + 1..body.len() - 1];
    let args: Vec<&str> = split_top_commas(inner);
    if args.len() != params.len() - 1 {
        return false;
    }
    args.iter().zip(params[1..].iter()).all(|(a, p)| {
        let p = strip(p);
        let a = strip(a);
        a == p
            || (a.starts_with(&format!("cast({p}, "))
                && a.ends_with(')')
                && matches!(
                    a[p.len() + 6..a.len() - 1].trim(),
                    "Int" | "Float" | "Bool"
                ))
    })
}

/// Split a parameter/argument list on top-level commas (crashlink
/// `_split_params`).
fn split_top_commas(text: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut depth = 0i32;
    let mut start = 0usize;
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'(' | b'<' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth -= 1,
            b'>' if i > 0 && bytes[i - 1] != b'-' => depth -= 1,
            b',' if depth == 0 => {
                parts.push(text[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    let last = text[start..].trim();
    if !last.is_empty() {
        parts.push(last);
    }
    parts
}

/// `_context_bind`: `f.bind(a, _)` for a closure over a capture context
/// whose body only calls what the context holds with what it holds and its
/// own parameters. `obj` is the bound object's expression (an anonymous
/// `EnumConstruct` context or a local holding one).
fn context_bind(
    ctx: &Ctx,
    _fun: hlbc::types::RefFun,
    obj: ExprId,
    helper: &ClosureHelper,
) -> Option<String> {
    let (params, body) = helper.ctx_body.as_ref()?;
    // `body` is the rendered single-expression body with `\x00N\x00`
    // placeholders for the context's `paramN` reads.
    let body = strip(body);
    if body.contains('\n') || body.contains('"') || body.contains('\'') || !body.ends_with(')') {
        return None;
    }
    // Split `callee(inner)` at the matching open paren.
    let mut depth = 0i32;
    let mut at = None;
    for (i, c) in body.char_indices().rev() {
        match c {
            ')' => depth += 1,
            '(' => {
                depth -= 1;
                if depth == 0 {
                    at = Some(i);
                    break;
                }
            }
            _ => {}
        }
    }
    let at = at?;
    if depth != 0 {
        return None;
    }
    let callee = &body[..at];
    let inner = &body[at + 1..body.len() - 1];
    if callee.is_empty()
        || !callee
            .chars()
            .all(|c| c.is_alphanumeric() || matches!(c, '_' | '.' | '$' | CTX_MARK) || c.is_ascii_digit())
    {
        return None;
    }
    // The captured expressions: the `EnumConstruct` args of the context.
    // crashlink requires `context` be an `IREnumConstruct` of an anonymous
    // enum; our optimizer may leave it as a local — resolve single assigns.
    let context = resolve_context_construct(ctx, obj)?;
    let Expr::EnumConstruct { enum_ty, ref args, .. } = ctx.ir[context] else {
        return None;
    };
    match ctx.ty(enum_ty) {
        Type::Enum { name, .. } if name.0 == 0 => {}
        _ => return None,
    }
    // The arguments are evaluated before the closure is made, in call order:
    // values whose evaluation could be told apart from that order are not
    // rebound. More than one non-trivial argument disqualifies.
    let impure = args
        .iter()
        .filter(|&&a| !matches!(ctx.ir[a], Expr::Local { .. } | Expr::Const { .. }))
        .count();
    if impure > 1 {
        return None;
    }
    let captured: Vec<String> = args.iter().map(|&a| scratch(ctx, a)).collect();
    // Walk callee/args; `\x00N\x00` placeholders take captured[N], a bare
    // parameter name of the helper takes `_`.
    let mut used: Vec<usize> = Vec::new();
    let mut unbound = params[1..].iter();
    let mut slots: Vec<String> = Vec::new();
    let arguments = if inner.trim().is_empty() {
        Vec::new()
    } else {
        split_top_commas(inner)
    };
    for argument in arguments {
        let argument = strip(argument);
        if let Some(idx) = ctx_placeholder(argument) {
            used.push(idx);
            slots.push(captured.get(idx).cloned().unwrap_or_default());
            continue;
        }
        let param = unbound.next();
        if let Some(p) = param {
            if argument == strip(p) {
                slots.push("_".to_string());
                continue;
            }
        }
        return None;
    }
    if unbound.next().is_some() {
        return None;
    }
    // The callee may itself start with a placeholder (`<ctx 0>.process`).
    let receiver;
    if let Some((idx, plen)) = ctx_placeholder_prefix(callee) {
        used.push(idx);
        if idx >= captured.len() {
            return None;
        }
        let mut r = captured[idx].clone();
        r.push_str(&callee[plen..]);
        receiver = if is_lambda_text(&r) {
            format!("({r})")
        } else {
            r
        };
    } else if callee.contains(CTX_MARK) {
        return None;
    } else {
        receiver = callee.to_string();
    }
    let mut used_sorted = used.clone();
    used_sorted.sort_unstable();
    used_sorted.dedup();
    if used_sorted != (0..captured.len()).collect::<Vec<_>>() || slots.iter().any(|s| s.is_empty()) {
        return None;
    }
    while slots.last().is_some_and(|s| s == "_") {
        slots.pop();
    }
    Some(format!("{receiver}.bind({})", slots.join(", ")))
}

/// The `EnumConstruct` context expression `obj` resolves to: itself, or the
/// single assignment to the local `obj` names.
fn resolve_context_construct(ctx: &Ctx, obj: ExprId) -> Option<ExprId> {
    if matches!(ctx.ir[obj], Expr::EnumConstruct { .. }) {
        return Some(obj);
    }
    let Expr::Local { local } = ctx.ir[obj] else {
        return None;
    };
    single_assign_to(ctx, local).filter(|&v| matches!(ctx.ir[v], Expr::EnumConstruct { .. }))
}

/// `\x00N\x00` whole-string placeholder -> index.
fn ctx_placeholder(s: &str) -> Option<usize> {
    let inner = s.strip_prefix(CTX_MARK)?.strip_suffix(CTX_MARK)?;
    if inner.is_empty() || !inner.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    inner.parse().ok()
}


/// Index of the `\x00N\x00` placeholder `s` starts with.
fn ctx_placeholder_prefix(s: &str) -> Option<(usize, usize)> {
    if !s.starts_with(CTX_MARK) {
        return None;
    }
    let rest = &s[CTX_MARK.len_utf8()..];
    let digits_len = rest.chars().take_while(|c| c.is_ascii_digit()).count();
    if digits_len == 0 {
        return None;
    }
    let digits = &rest[..digits_len];
    let after = &rest[digits_len..];
    if !after.starts_with(CTX_MARK) {
        return None;
    }
    let idx: usize = digits.parse().ok()?;
    Some((idx, CTX_MARK.len_utf8() + digits_len + CTX_MARK.len_utf8()))
}

/// `_inline_block_closure`: a closure over `this` (or a plain local) whose
/// body takes several statements, as the block lambda `function(...) { ... }`.
fn inline_block_closure(
    ctx: &Ctx,
    _fun: hlbc::types::RefFun,
    obj_str: &str,
    extra_arg_count: usize,
    helper: &ClosureHelper,
) -> Option<String> {
    let code = ctx.code;
    let obj_name = strip(obj_str);
    if !(obj_name == "this" || obj_name.chars().all(|c| c.is_alphanumeric() || c == '_')) {
        return None;
    }
    let func = &helper.func;
    let ir = &helper.ir;
    let sig = func.t.as_fun(code)?;
    if sig.args.len() != extra_arg_count + 1 {
        return None;
    }
    let names = param_names(ir, sig.args.len())?;
    if names.is_empty() {
        return None;
    }
    // The bound parameter must never be assigned inside the helper.
    let bound_name = &names[0];
    let mut stack = vec![ir.root];
    let mut seen = HashSet::new();
    while let Some(s) = stack.pop() {
        if !seen.insert(s) {
            continue;
        }
        if let Stmt::Assign { target, .. } = ir[s] {
            if matches!(ir[target], Expr::Local { local } if ir.locals[local.0 as usize].name.as_ref() == bound_name.as_str()) {
                return None;
            }
        }
        stack.extend(ir.child_stmts(s));
    }
    // Render the whole helper and extract the body between the signature
    // line's `{` and the final `}` (crashlink parses `_generate_function_pseudo`
    // output the same way).
    let hctx = Ctx::new(code, func, ir, helper.tt);
    let mut out = Out::new();
    super::stmt::render_function(&hctx, ir, &mut out);
    let text = out.buf;
    let lines: Vec<&str> = text.lines().collect();
    let open_at = lines.iter().position(|l| {
        l.trim_end().ends_with('{') && l.contains("function ")
    })?;
    if lines.last().map(|l| l.trim()) != Some("}") {
        return None;
    }
    // Parse the header's parameter list and return type.
    let header = lines[open_at];
    let (params_part, returns) = function_header(header)?;
    let parts = split_top_commas(params_part);
    let declared: Vec<String> = parts
        .iter()
        .map(|p| p.split(':').next().unwrap_or("").trim().to_string())
        .collect();
    if declared.len() != extra_arg_count + 1 {
        return None;
    }
    if obj_name != "this" && strip(&declared[0]) != obj_name {
        return None;
    }
    // Body lines: strip the signature's base indent + 4 spaces.
    let base = lines[open_at].len() - lines[open_at].trim_start().len() + 4;
    let mut body_lines = Vec::new();
    for line in &lines[open_at + 1..lines.len() - 1] {
        if line.starts_with(&" ".repeat(base)) {
            body_lines.push(&line[base..]);
        } else {
            body_lines.push(line.trim_start());
        }
    }
    let inner = body_lines.join("\n");
    // `this` substitution: when the bound object is `this`, the helper's
    // first parameter name is replaced by `this` throughout the body.
    let inner = if obj_name == "this" {
        replace_word(&inner, strip(&declared[0]), "this")
    } else {
        inner
    };
    // Lambda params keep their types unless the type is a structure
    // (contains `{`), which a lambda parameter can't spell.
    let params = declared[1..]
        .iter()
        .zip(parts[1..].iter())
        .map(|(name, part)| {
            if part.contains('{') {
                name.clone()
            } else {
                strip(part).to_string()
            }
        })
        .collect::<Vec<_>>()
        .join(", ");
    let ret = match returns {
        Some(r) if !r.is_empty() && r != "Void" => format!(": {r}"),
        _ => String::new(),
    };
    let indented = inner
        .lines()
        .map(|l| if l.is_empty() { String::new() } else { format!("    {l}") })
        .collect::<Vec<_>>()
        .join("\n");
    Some(format!("function({params}){ret} {{\n{indented}\n}}"))
}

/// `_function_header`: the parameter list and return type of a rendered
/// `function name(params): ret {` line.
fn function_header(line: &str) -> Option<(&str, Option<&str>)> {
    let open = line.find("function ")?;
    let paren = line[open..].find('(')? + open;
    // Balance to the matching `)`.
    let mut depth = 0i32;
    let mut close = None;
    for (i, c) in line.char_indices().skip(paren) {
        match c {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    close = Some(i);
                    break;
                }
            }
            _ => {}
        }
    }
    let close = close?;
    if !line.trim_end().ends_with('{') {
        return None;
    }
    let params = &line[paren + 1..close];
    let rest = line[close + 1..].trim_end();
    let rest = rest.strip_suffix('{').unwrap_or(rest).trim();
    let returns = rest.strip_prefix(':').map(|r| r.trim());
    if !rest.is_empty() && !rest.starts_with(':') {
        return None;
    }
    Some((params, returns))
}

/// Build the [`ClosureHelper`] for an already-lifted anonymous function.
fn build_closure_helper(
    code: &hlbc::Bytecode,
    func: hlbc::types::Function,
    ir: crate::ir::Ir,
    tt: crate::opt::util::TypeTable,
) -> ClosureHelper {
    // A helper whose first parameter is an anonymous capture context gets a
    // placeholder-substituted body; otherwise the plain inline body.
    let ctx_body = closure_context_body(code, &func, &ir, tt);
    let inline_body = if ctx_body.is_none() {
        closure_inline_body(code, &func, &ir, tt)
    } else {
        None
    };
    ClosureHelper {
        inline_body,
        ctx_body,
        void_return_adapter: void_return_adapter(code, &func, &ir),
        ir,
        func,
        tt,
    }
}

/// `Expr::BoundClosure` rendering: the lambda/block-bind forms crashlink
/// recovers, falling back to `(f).bind(o)`.
pub(crate) fn render_bound_closure(
    ctx: &Ctx,
    e: ExprId,
    fun: hlbc::types::RefFun,
    obj: ExprId,
    out: &mut Out,
) {
    let code = ctx.code;
    let obj_str = strip(&scratch(ctx, obj)).to_string();
    let helper = closure_helper(code, fun.0);
    let text = BIND_HEAD
        .with(|b| {
            b.set(true);
            let r = (|| {
                // crashlink `_bound_closure_haxe`: adapters first, then the
                // lambda inliners, then `_inline_block_closure`, then the
                // forwarded/context `.bind` forms.
                if let Some(h) = helper.as_deref() {
                    if let Some(t) = closure_adapter(ctx, fun, obj, &obj_str, Some(h)) {
                        return Some(t);
                    }
                    if let Some(t) = forwarded_bind(ctx, fun, &obj_str, h) {
                        return Some(t);
                    }
                    if let Some(t) = context_bind(ctx, fun, obj, h) {
                        return Some(t);
                    }
                    let sig_args = fun_sig(code, fun).map(|s| s.args.len()).unwrap_or(0);
                    let extra = sig_args.saturating_sub(1);
                    if !written_after(ctx, e, bound_obj_local(ctx, obj)) {
                        if let Some(t) = inline_closure(ctx, fun, obj, extra) {
                            return Some(t);
                        }
                        if let Some(t) = inline_block_closure(ctx, fun, &obj_str, extra, h) {
                            return Some(t);
                        }
                    }
                }
                None
            })();
            b.set(false);
            r
        })
        .unwrap_or_else(|| {
            let f = fun_value_name(ctx, fun);
            format!("({f}).bind({obj_str})")
        });
    if is_lambda_text(&text) {
        out.write(format_args!("({text})"));
    } else {
        out.raw(&text);
    }
}

/// The local a bound-closure object expression names, when it is a plain
/// local read (for `_written_after`).
fn bound_obj_local(ctx: &Ctx, obj: ExprId) -> LocalId {
    match ctx.ir[obj] {
        Expr::Local { local } => local,
        _ => LocalId(u32::MAX),
    }
}

/// Names a `Const::Fun`/`BoundClosure` function value the way crashlink's
/// `IRConst(Function)` branch does: qualified member name, std name, inlined
/// lambda for capture-free anonymous functions, else `__anon_<findex>`.
pub(crate) fn fun_value_name(ctx: &Ctx, fun: hlbc::types::RefFun) -> String {
    let code = ctx.code;
    let FunPtr::Fun(func) = code.get(fun) else {
        // A native used as a value: `Native.<name>`.
        return match code.get(fun) {
            FunPtr::Native(n) => format!("Native.{}", str_of(code, n.name)),
            FunPtr::Fun(_) => unreachable!(),
        };
    };
    let name = partial_func_name(code, fun);
    let name = if name.is_empty() || name == "<none>" {
        None
    } else {
        Some(name)
    };
    let is_std = is_std_function(code, fun);
    if let Some(n) = &name {
        if n.contains('.') && !is_std {
            return n.clone();
        }
        if is_std && !n.contains('.') {
            // A std static used as a value is named through its class when
            // the full name has a `$`-static owner segment.
            let full = full_func_name(code, fun);
            if full
                .rsplit_once('.')
                .map(|(o, _)| o.rsplit('.').next().unwrap_or(o).starts_with('$'))
                .unwrap_or(false)
            {
                if let Some(std_name) = std_call_name(code, fun) {
                    if std_name.contains('.') {
                        return std_name;
                    }
                }
            }
        }
    }
    if !is_std {
        if let Some((class_name, method_name)) = func_name_parts(code, fun) {
            if let Some(sig) = func.t.as_fun(code) {
                if let Some(first) = sig.args.first() {
                    let first_name = destaticify(&type_def_name(code, *first));
                    let is_static_member = full_func_name(code, fun)
                        .rsplit_once('.')
                        .map(|(o, _)| o.rsplit('.').next().unwrap_or(o).starts_with('$'))
                        .unwrap_or(false);
                    if first_name == class_name && !is_static_member {
                        if let Some(receiver) = find_receiver_local(ctx, &class_name) {
                            return format!("{receiver}.{method_name}");
                        }
                    }
                }
            }
            return format!("{class_name}.{method_name}");
        }
    }
    if let (Some(n), true) = (&name, is_std) {
        if !n.contains('.') {
            if let Some(std_name) = std_call_name(code, fun) {
                if std_name.contains('.') {
                    return std_name;
                }
            }
        }
    }
    if let Some(n) = name {
        return n;
    }
    // Anonymous function used as a value: inline lambda or `__anon_N`.
    if let Some(lambda) = inline_anonymous(ctx, fun) {
        return lambda;
    }
    format!("__anon_{}", fun.0)
}

/// crashlink `_find_receiver_local`: a local of `class_name` assigned in the
/// function, used to qualify a bare method name read as a value.
fn find_receiver_local(ctx: &Ctx, class_name: &str) -> Option<String> {
    let mut found = None;
    let mut order = Vec::new();
    collect_stmt_order(ctx.ir, ctx.ir.root, &mut order);
    for s in order {
        if let Stmt::Assign { target, .. } = ctx.ir[s] {
            if let Expr::Local { local } = ctx.ir[target] {
                let l = &ctx.ir.locals[local.0 as usize];
                if let Some(o) = ctx.ty(l.ty).get_type_obj() {
                    if destaticify(str_of(ctx.code, o.name)) == class_name {
                        found = Some(ident_name(&l.name));
                        break;
                    }
                }
            }
        }
    }
    found
}

/// Render an anonymous function still referenced as `__anon_N` the way
/// crashlink emits it: `static function __anon_N(params): ret { body }`.
/// Returns `None` when the helper inlined everywhere (no declaration
/// needed) or cannot be decompiled.
pub(crate) fn closure_helper_text(code: &hlbc::Bytecode, fun: hlbc::types::RefFun) -> Option<String> {
    let helper = closure_helper(code, fun.0)?;
    let hctx = Ctx::new(code, &helper.func, &helper.ir, helper.tt);
    let mut out = Out::new();
    super::stmt::render_function(&hctx, &helper.ir, &mut out);
    Some(out.buf)
}

/// The anonymous `RefFun`s still referenced by `ir` that would render as
/// `__anon_N` (crashlink `_collect_anonymous_functions`), for helper
/// declaration emission.
pub(crate) fn anonymous_fun_refs(code: &hlbc::Bytecode, ir: &crate::ir::Ir) -> Vec<hlbc::types::RefFun> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let mut stack: Vec<StmtId> = vec![ir.root];
    let mut sseen = HashSet::new();
    while let Some(s) = stack.pop() {
        if !sseen.insert(s) {
            continue;
        }
        for e in ir.child_exprs(s) {
            let mut estack = vec![e];
            let mut eseen = HashSet::new();
            while let Some(x) = estack.pop() {
                if !eseen.insert(x) {
                    continue;
                }
                match ir[x] {
                    Expr::Const {
                        value: Const::Fun(f),
                    } => {
                        if is_anonymous_fun(code, f) && seen.insert(f) {
                            out.push(f);
                        }
                    }
                    Expr::BoundClosure { fun: f, .. } => {
                        if is_anonymous_fun(code, f) && seen.insert(f) {
                            out.push(f);
                        }
                    }
                    _ => {}
                }
                estack.extend(ir.child_expr_exprs(x));
            }
        }
        stack.extend(ir.child_stmts(s));
    }
    out
}

