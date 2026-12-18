//! Type-name rendering: `RefType` → Haxe source spelling.
//!
//! Port of the type half of `hlbc`'s old `render.rs` `type_name`, which
//! follows crashlink's `disasm.type_name` + `type_to_haxe` and
//! `recovery.typeargs.haxe_annotation`: primitives map to their Haxe
//! spellings, named objects/structs/enums/abstracts keep their
//! (destaticified) qualified name plus the recovered `<...>` of a generic
//! user class ([`crate::typeargs::haxe_annotation`]), wrappers
//! (`Ref`/`Null`/`Packed`) unwrap or spell out, and erased shapes degrade to
//! `Dynamic`.

use std::fmt::Write as _;

use hlbc::types::{RefType, Type};
use hlbc::Bytecode;

use crate::typeargs;

use super::Ctx;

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

/// The bytecode string of a `RefString`, tolerating out-of-range indices.
fn str_of<'a>(code: &'a Bytecode, s: hlbc::types::RefString) -> &'a str {
    // `Resolve<RefString>::get` clones; index the pool directly instead so
    // out-of-range/empty indices yield "" rather than "<none>".
    code.strings.get(s.0).map(|s| &**s).unwrap_or("")
}

/// Type name of a value stored in a static class object.
fn named_type_name(code: &Bytecode, name: hlbc::types::RefString) -> String {
    let n = str_of(code, name);
    if n.is_empty() {
        "Dynamic".into()
    } else if is_static_name(n) {
        "Dynamic".into()
    } else {
        destaticify(n)
    }
}

/// Index of an anonymous enum (`name` index 0, i.e. a closure capture
/// context) in `code.types`: crashlink's `_enum_name` uses `type_index_of`,
/// the position in the type table. Anonymous enums are the only ones with a
/// zero name index, so we locate ours by `global`/`constructs` equality and
/// take its position.
fn anonymous_enum_index(code: &Bytecode, global: hlbc::types::RefGlobal, constructs: &[hlbc::types::EnumConstruct]) -> usize {
    code.types
        .iter()
        .position(|t| {
            matches!(t, Type::Enum { name, global: g, constructs: c }
                if name.0 == 0 && *g == global && c == constructs)
        })
        .unwrap_or(0)
}

/// Render `(A, B) -> R` for a [`hlbc::types::TypeFun`].
fn fun_type_name(ctx: &Ctx, args: &[RefType], ret: RefType, active: &mut Vec<usize>) -> String {
    let mut out = String::from("(");
    for (i, a) in args.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(&type_name_rec(ctx, *a, active));
    }
    let _ = write!(out, ") -> {}", type_name_rec(ctx, ret, active));
    out
}

/// Render an anonymous structure type as a Haxe structure literal
/// (`{ var x: T; }`), as crashlink's `_haxe_annotation` does for `Virtual`.
fn virtual_type_name(ctx: &Ctx, fields: &[hlbc::types::ObjField], active: &mut Vec<usize>) -> String {
    if fields.is_empty() {
        return "{}".into();
    }
    let mut out = String::from("{ ");
    for f in fields {
        let _ = write!(
            out,
            "var {}: {}; ",
            str_of(ctx.code, f.name),
            type_name_rec(ctx, f.t, active)
        );
    }
    out.push('}');
    out
}

/// Haxe source name of a type: primitives mapped, classes/structs/enums
/// destaticified (with recovered generics), wrappers spelled out, erased
/// shapes as `Dynamic`.
pub(crate) fn type_name(ctx: &Ctx, ty: RefType) -> String {
    type_name_rec(ctx, ty, &mut Vec::new())
}

/// `type_name` carrying the set of type-table indices currently being
/// rendered. A type that transitively contains itself — a `function` type
/// whose signature mentions its own `Fun`, or a `Ref`/`Null`/`Packed` cycle —
/// would otherwise recurse forever; crashlink's `_haxe_annotation` renders the
/// re-entrant type as `Dynamic`, and so do we.
fn type_name_rec(ctx: &Ctx, ty: RefType, active: &mut Vec<usize>) -> String {
    if active.contains(&ty.0) {
        return "Dynamic".into();
    }
    active.push(ty.0);
    let out = type_name_match(ctx, ty, active);
    active.pop();
    out
}

fn type_name_match(ctx: &Ctx, ty: RefType, active: &mut Vec<usize>) -> String {
    match ctx.ty(ty) {
        Type::Void => "Void".into(),
        Type::UI8 => "hl.UI8".into(),
        Type::UI16 => "hl.UI16".into(),
        Type::I32 => "Int".into(),
        Type::I64 => "hl.I64".into(),
        Type::F32 => "Single".into(),
        Type::F64 => "Float".into(),
        Type::Bool => "Bool".into(),
        Type::Bytes => "hl.Bytes".into(),
        Type::Dyn | Type::DynObj => "Dynamic".into(),
        // Untyped native array (not `Array<Dynamic>`: that is `ArrayObj`).
        Type::Array => "hl.NativeArray<Dynamic>".into(),
        Type::Type => "hl.Type".into(),
        Type::Ref(inner) => format!("hl.Ref<{}>", type_name_rec(ctx, *inner, active)),
        Type::Null(inner) => format!("Null<{}>", type_name_rec(ctx, *inner, active)),
        Type::Packed(inner) => type_name_rec(ctx, *inner, active),
        Type::Obj(_) | Type::Struct(_) => {
            // `type_to_haxe` + `generic_arguments`: erased std shapes get
            // their `Array<Dynamic>`/`Map<Dynamic>` spellings and user
            // classes keep the `<...>` their type arguments were recovered
            // to. Static halves stay `Dynamic`.
            let n = match ctx.ty(ty) {
                Type::Obj(o) | Type::Struct(o) => str_of(ctx.code, o.name),
                _ => "",
            };
            if n.is_empty() || is_static_name(n) {
                "Dynamic".into()
            } else {
                typeargs::haxe_annotation(ctx.code, ty)
            }
        }
        Type::Enum {
            name,
            global,
            constructs,
        } => {
            if name.0 == 0 {
                // Anonymous capture context: no global name exists.
                let index = anonymous_enum_index(ctx.code, *global, constructs);
                format!("__ClosureCtx_{index}")
            } else {
                named_type_name(ctx.code, *name)
            }
        }
        Type::Abstract { .. } => typeargs::haxe_annotation(ctx.code, ty),
        Type::Fun(f) => fun_type_name(ctx, &f.args, f.ret, active),
        Type::Method(f) => fun_type_name(ctx, &f.args, f.ret, active),
        Type::Virtual { fields } => virtual_type_name(ctx, fields, active),
    }
}
