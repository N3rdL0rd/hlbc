//! Expression rendering: every [`Expr`] variant to Haxe source, with
//! precedence-aware parenthesization (port of crashlink's
//! `_expression_to_haxe` / `_expr_to_haxe_with_precedence` and the existing
//! monolithic `render.rs` port).

use hlbc::types::{RefType, Type};
use hlbc::Bytecode;

use crate::ir::{ArithOp, BoolOp, BytesKind, Const, Expr, ExprId, LocalId, PosValue};
use crate::opt::util::expr_type;
use crate::typeargs;

use super::calls::{render_call, render_bound_closure, fun_value_name};
use super::types::type_name;
use super::{Ctx, Out};

// ---------------------------------------------------------------------------
// Name / literal helpers
// ---------------------------------------------------------------------------

/// `destaticify`: strip the `$` of a static class's last segment and the
/// `_Module.` prefix HL puts on private types.
fn destaticify(s: &str) -> String {
    let (path, class) = match s.rsplit_once('.') {
        Some((p, c)) => (p, c),
        None => ("", s),
    };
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
fn str_of(code: &Bytecode, s: hlbc::types::RefString) -> &str {
    code.strings.get(s.0).map(|s| s.as_str()).unwrap_or("")
}

/// Escape a string for a `"..."` literal (port of disasm._escape_str).
fn escape_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '"' => out.push_str("\\\""),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{{{:x}}}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

/// A float literal that stays a Float in Haxe (`1` alone is an Int).
fn float_lit(v: f64) -> String {
    if v.is_nan() {
        "Math.NaN".into()
    } else if v == f64::INFINITY {
        "Math.POSITIVE_INFINITY".into()
    } else if v == f64::NEG_INFINITY {
        "Math.NEGATIVE_INFINITY".into()
    } else {
        let s = format!("{v}");
        if s.contains(['.', 'e', 'E']) || s == "inf" || s == "-inf" {
            s
        } else {
            format!("{s}.0")
        }
    }
}

/// Base64-encode bytes for `haxe.crypto.Base64.decode`.
fn base64(data: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b = [chunk[0], *chunk.get(1).unwrap_or(&0), *chunk.get(2).unwrap_or(&0)];
        let n = ((b[0] as u32) << 16) | ((b[1] as u32) << 8) | b[2] as u32;
        out.push(T[(n >> 18) as usize & 63] as char);
        out.push(T[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 { T[(n >> 6) as usize & 63] as char } else { '=' });
        out.push(if chunk.len() > 2 { T[n as usize & 63] as char } else { '=' });
    }
    out
}

/// The byte string `RefBytes` indexes into the bytecode bytes pool.
fn bytes_of<'a>(code: &'a Bytecode, r: hlbc::types::RefBytes) -> Option<&'a [u8]> {
    let (data, pos) = code.bytes.as_ref()?;
    let start = *pos.get(r.0)?;
    let end = pos.get(r.0 + 1).copied().unwrap_or(data.len());
    data.get(start..end)
}

/// `unlifted op N` comment text shared by expr/stmt fallbacks.
fn unlifted_comment(ctx: &Ctx, op_index: u32) -> String {
    match ctx.func.ops.get(op_index as usize) {
        Some(op) => {
            let pos = op_index as i32;
            format!(
                "/* unlifted op {}: {} {} */",
                op_index,
                op.name(),
                op.display(ctx.code, ctx.func, pos, 0)
            )
        }
        None => format!("/* unlifted op {op_index} */"),
    }
}

// ---------------------------------------------------------------------------
// Precedence
// ---------------------------------------------------------------------------

/// Haxe operator precedence (higher binds tighter); crashlink's table.
fn op_prec(sym: &str) -> u8 {
    match sym {
        "||" => 1,
        "&&" => 2,
        // Haxe binds the bitwise operators tighter than the comparisons, and
        // gives &, |, ^ one tier, left to right.
        "==" | "!=" | "<" | "<=" | ">" | ">=" => 3,
        "|" | "^" | "&" => 4,
        "<<" | ">>" | ">>>" => 7,
        "+" | "-" => 8,
        "*" | "/" => 9,
        // `%` binds tighter than `*` and `/`.
        "%" => 10,
        _ => 10,
    }
}

/// Whether `e` needs parens as an operand of a parent operator `parent_sym`
/// (crashlink's `_expr_to_haxe_with_precedence`): lower-precedence children
/// bind incorrectly; on the right, same-tier children of non-associative ops
/// (`-`, `/`, `%`), float arithmetic, and mixed bitwise ops (`a & (b | c)`)
/// also need parens.
fn expr_needs_parens(ctx: &Ctx, e: ExprId, parent_sym: &str, is_right: bool) -> bool {
    let parent_prec = op_prec(parent_sym);
    match &ctx.ir[e] {
        Expr::Arithmetic { op, .. } => {
            let sym = op.symbol();
            let child = op_prec(sym);
            child < parent_prec
                || (is_right
                    && child == parent_prec
                    && (matches!(parent_sym, "-" | "/" | "%")
                        || matches!(sym, "-" | "/" | "%")
                        || is_float_expr(ctx, e)))
                || (is_right
                    && matches!(parent_sym, "&" | "|" | "^")
                    && matches!(sym, "&" | "|" | "^")
                    && sym != parent_sym)
        }
        Expr::Bool { op, .. } => {
            let sym = match op {
                BoolOp::And => "&&",
                BoolOp::Or => "||",
                _ => return false,
            };
            op_prec(sym) < parent_prec
        }
        Expr::Ternary { .. } | Expr::NullCoalesce { .. } => parent_prec > 0,
        _ => false,
    }
}

/// Whether `e` has a float type (used for the non-associativity of float
/// arithmetic under a same-tier parent).
fn is_float_expr(ctx: &Ctx, e: ExprId) -> bool {
    matches!(ctx.code[expr_type(ctx.code, &ctx.tt, ctx.ir, e)], Type::F32 | Type::F64)
}

/// Render `e` into `out`, parenthesizing it when it would bind incorrectly
/// under a parent operator `parent_sym`.
fn expr_operand(ctx: &Ctx, e: ExprId, parent_sym: &str, is_right: bool, out: &mut Out) {
    if expr_needs_parens(ctx, e, parent_sym, is_right) {
        out.raw("(");
        render_expr(ctx, e, out);
        out.raw(")");
    } else {
        render_expr(ctx, e, out);
    }
}

/// Render `e` into a scratch buffer and return the text — used where the
/// text itself decides the wrapping (unary operands, comparison operands).
fn render_scratch(ctx: &Ctx, e: ExprId) -> String {
    let mut tmp = Out::new();
    render_expr(ctx, e, &mut tmp);
    tmp.buf
}

/// Operand of a unary `!`/`-`: parenthesize compound expressions.
fn unary_operand(ctx: &Ctx, e: ExprId, bang: bool, out: &mut Out) {
    let inner = render_scratch(ctx, e);
    let complex = matches!(
        &ctx.ir[e],
        Expr::Arithmetic { .. }
            | Expr::Bool { .. }
            | Expr::Ternary { .. }
            | Expr::NullCoalesce { .. }
            | Expr::Store { .. }
    ) || inner.contains(" && ")
        || inner.contains(" || ")
        || inner.contains(" == ")
        || inner.contains(" != ")
        || inner.contains(" < ")
        || inner.contains(" > ");
    if complex || (!bang && inner.starts_with('-')) {
        out.raw("(");
        out.raw(&inner);
        out.raw(")");
    } else {
        out.raw(&inner);
    }
}

/// Operand of a comparison: parens around comparisons/logic/casts (Haxe's
/// comparisons are left-associative).
fn paren_comparison_operand(ctx: &Ctx, e: ExprId, out: &mut Out) {
    let rendered = render_scratch(ctx, e);
    let is_cmp = matches!(
        &ctx.ir[e],
        Expr::Bool {
            op: BoolOp::Eq
                | BoolOp::Neq
                | BoolOp::Lt
                | BoolOp::Lte
                | BoolOp::Gt
                | BoolOp::Gte
                | BoolOp::ULt
                | BoolOp::UGte
                | BoolOp::NotLt
                | BoolOp::NotLte
                | BoolOp::NotGt
                | BoolOp::NotGte
                | BoolOp::And
                | BoolOp::Or,
            ..
        }
    );
    if is_cmp
        || rendered.contains(" && ")
        || rendered.contains(" || ")
        || rendered.starts_with("cast ")
    {
        out.raw("(");
        out.raw(&rendered);
        out.raw(")");
    } else {
        out.raw(&rendered);
    }
}

/// `a = b = value` for a chain of assignment expressions, without the outer
/// parentheses (crashlink's `_store_chain`).
fn store_text(ctx: &Ctx, e: ExprId, out: &mut Out) {
    match &ctx.ir[e] {
        Expr::Store { target, value } => {
            render_expr(ctx, *target, out);
            out.raw(" = ");
            if matches!(&ctx.ir[*value], Expr::Store { .. }) {
                store_text(ctx, *value, out);
            } else {
                render_expr(ctx, *value, out);
            }
        }
        _ => render_expr(ctx, e, out),
    }
}

// ---------------------------------------------------------------------------
// Constants / names
// ---------------------------------------------------------------------------

/// Rendered name of a local (`this` is not a valid parameter/local name).
fn local_name(ctx: &Ctx, l: LocalId) -> String {
    let name = &ctx.ir[l].name;
    ident(name)
}


/// The class-name text of a `Const::GlobalObj` (`$Foo` -> `Foo`), or
/// `untyped $globalN()` for globals without a class.
fn global_obj_name(ctx: &Ctx, g: hlbc::types::RefGlobal) -> String {
    let ty = ctx.code.globals.get(g.0).copied().unwrap_or(RefType(0));
    match ctx.code.types.get(ty.0).and_then(|t| t.get_type_obj()) {
        Some(o) => destaticify(str_of(ctx.code, o.name)),
        None => "untyped $()".into(),
    }
}

/// Static-owner name of a global's type, for `GlobalObj` reads/writes.
fn global_name(ctx: &Ctx, g: hlbc::types::RefGlobal) -> String {
    let ty = ctx.code.globals.get(g.0).copied().unwrap_or(RefType(0));
    match ctx.code.types.get(ty.0).and_then(|t| t.get_type_obj()) {
        Some(o) => destaticify(str_of(ctx.code, o.name)),
        None => format!("global{}", g.0),
    }
}

/// Render a [`Const`] literal.
fn const_text(ctx: &Ctx, value: &Const, out: &mut Out) {
    match value {
        Const::Int(i) => out.write(format_args!("{i}")),
        Const::Float(f) => out.raw(&float_lit(*f)),
        Const::Bool(b) => out.raw(if *b { "true" } else { "false" }),
        Const::Str(s) => out.write(format_args!("\"{}\"", escape_str(str_of(ctx.code, *s)))),
        Const::GlobalStr(s) => out.write(format_args!("\"{}\"", escape_str(s))),
        Const::Null => out.raw("null"),
        Const::Fun(f) => out.raw(&fun_value_name(ctx, *f)),
        Const::GlobalObj(g) => out.raw(&global_obj_name(ctx, *g)),
        Const::Type(t, _) => match &ctx.code.types[t.0] {
            Type::Obj(o) | Type::Struct(o) => out.raw(&destaticify(str_of(ctx.code, o.name))),
            Type::Enum { name, .. } | Type::Abstract { name } => {
                out.raw(&destaticify(str_of(ctx.code, *name)))
            }
            _ => out.raw("null"),
        },
        Const::Bytes(b) => match bytes_of(ctx.code, *b) {
            Some(data) => out.write(format_args!(
                "haxe.crypto.Base64.decode(\"{}\")",
                base64(data)
            )),
            None => out.raw("new hl.Bytes(0)"),
        },
    }
}

// ---------------------------------------------------------------------------
// Field / enum access
// ---------------------------------------------------------------------------


/// `field_text` plus the `virtual_dispatch` widening: a `VirtualClosure`
/// field keeps the base class that declared the method as the receiver's
/// static type so the recompiled closure dispatches virtually (crashlink
/// `_virtual_receiver_static_types` applied at the field site).
fn field_text_dispatch(
    ctx: &Ctx,
    target: ExprId,
    name: &str,
    dynamic: bool,
    dispatch_fun: Option<hlbc::types::RefFun>,
    out: &mut Out,
) {
    // A static class object read through a local/const spells `Class.field`.
    if let Expr::Const {
        value: Const::GlobalObj(g),
    } = &ctx.ir[target]
    {
        out.raw(&global_name(ctx, *g));
        out.raw(".");
        out.raw(name);
        return;
    }
    if let Expr::Local { local } = &ctx.ir[target] {
        let ty = ctx.ir[*local].ty;
        if let Some(o) = ctx.code.types[ty.0].get_type_obj() {
            let n = str_of(ctx.code, o.name);
            if is_static_name(n) {
                out.raw(&destaticify(n));
                out.raw(".");
                out.raw(name);
                return;
            }
        }
    }
    let base = if matches!(&ctx.ir[target], Expr::Local { .. }) {
        render_scratch(ctx, target)
    } else {
        let t = render_scratch(ctx, target);
        if t.contains(' ') || (t.contains('(') && !t.starts_with('(')) {
            format!("({t})")
        } else {
            t
        }
    };
    if dynamic {
        out.write(format_args!("({base} : Dynamic).{name}"));
    } else if let Some(base_name) = dispatch_fun
        .and_then(|f| base_class_for_virtual_method(ctx, f))
        .filter(|b| *b != "Dynamic")
    {
        // The closure must bind through the base that declares the method:
        // `(recv : Base).method` keeps virtual dispatch where the concrete
        // receiver type would bind directly.
        out.write(format_args!("({base} : {base_name}).{name}"));
    } else {
        out.write(format_args!("{base}.{name}"));
    }
}

/// crashlink `_base_class_for_virtual_method`: when `fun` overrides a method,
/// the destaticified name of the nearest ancestor class declaring it.
fn base_class_for_virtual_method(ctx: &Ctx, fun: hlbc::types::RefFun) -> Option<String> {
    // The class `fun` belongs to and its method name, via the proto/binding
    // tables (crashlink `_func_name_parts`).
    let (class_name, method_name) = {
        let mut found = None;
        'outer: for t in &ctx.code.types {
            let Some(obj) = t.get_type_obj() else { continue };
            for p in &obj.protos {
                if p.findex == fun {
                    found = Some((
                        destaticify(str_of(ctx.code, obj.name)),
                        str_of(ctx.code, p.name).to_string(),
                    ));
                    break 'outer;
                }
            }
            for (fid, findex) in &obj.bindings {
                if *findex == fun {
                    if let Some(field) = obj.fields.get(fid.0) {
                        found = Some((
                            destaticify(str_of(ctx.code, obj.name)),
                            str_of(ctx.code, field.name).to_string(),
                        ));
                        break 'outer;
                    }
                }
            }
        }
        found?
    };
    // Find the type named `class_name`; crashlink prefers the dynamic half
    // of a static/dynamic pair (`obj.is_static → obj.dynamic`).
    let mut obj = ctx
        .code
        .types
        .iter()
        .filter_map(|t| t.get_type_obj())
        .filter(|o| destaticify(str_of(ctx.code, o.name)) == class_name)
        .min_by_key(|o| is_static_name(str_of(ctx.code, o.name)) as usize)?;
    // Walk superclasses; the first declaring `method_name` is the base.
    let mut hops = 0;
    loop {
        hops += 1;
        if hops > ctx.code.types.len() {
            return None;
        }
        let sup = obj.super_?;
        let sup_ty = match ctx.ty(sup) {
            Type::Obj(o) | Type::Struct(o) => o,
            _ => return None,
        };
        let mut cur = sup_ty;
        // `check_obj`: crashlink prefers the dynamic half of a static
        // superclass — the non-static Obj of the same destaticified name.
        if is_static_name(str_of(ctx.code, cur.name)) {
            let sn = destaticify(str_of(ctx.code, cur.name));
            if let Some(dyn_obj) = ctx.code.types.iter().find_map(|t| {
                let o = t.get_type_obj()?;
                (!is_static_name(str_of(ctx.code, o.name))
                    && destaticify(str_of(ctx.code, o.name)) == sn)
                    .then_some(o)
            }) {
                cur = dyn_obj;
            }
        }
        for p in &cur.protos {
            if str_of(ctx.code, p.name) == method_name {
                return Some(destaticify(str_of(ctx.code, sup_ty.name)));
            }
        }
        obj = cur;
    }
}

/// Enum-parameter field read (`paramN` of an enum value).
fn enum_field_text(ctx: &Ctx, value: ExprId, name: &str, ty: RefType, out: &mut Out) {
    let idx = name
        .strip_prefix("param")
        .and_then(|s| s.parse::<usize>().ok());
    let v = render_scratch(ctx, value);
    let Some(i) = idx else {
        // A named enum field that isn't a parameter: plain access.
        out.write(format_args!("({v} : Dynamic).{name}"));
        return;
    };
    let raw = format!("Type.enumParameters({v})[{i}]");
    let ann = type_name(ctx, ty);
    if ann == "Dynamic" || ann.contains("Dynamic") {
        out.raw(&raw);
    } else {
        out.write(format_args!("({raw} : {ann})"));
    }
}

// ---------------------------------------------------------------------------
// Bool expressions
// ---------------------------------------------------------------------------

/// Render an [`Expr::Bool`]: comparisons, null/true tests, `!`, `&&`, `||`.
fn bool_expr(ctx: &Ctx, op: BoolOp, left: Option<ExprId>, right: Option<ExprId>, out: &mut Out) {
    match op {
        BoolOp::True => return out.raw("true"),
        BoolOp::False => return out.raw("false"),
        BoolOp::NotLt | BoolOp::NotLte | BoolOp::NotGt | BoolOp::NotGte => {
            let sym = op.symbol();
            let (Some(l), Some(r)) = (left, right) else {
                return out.raw(&unlifted_comment(ctx, u32::MAX));
            };
            out.raw("!(");
            expr_operand(ctx, l, sym, false, out);
            out.raw(" ");
            out.raw(sym);
            out.raw(" ");
            expr_operand(ctx, r, sym, true, out);
            out.raw(")");
            return;
        }
        BoolOp::ULt | BoolOp::UGte => {
            let sym = op.symbol();
            let (Some(l), Some(r)) = (left, right) else {
                return out.raw(&unlifted_comment(ctx, u32::MAX));
            };
            // I64 unsigned compares flip the sign bit (crashlink port).
            let lt = expr_type(ctx.code, &ctx.tt, ctx.ir, l);
            if matches!(ctx.code[lt], Type::I64) {
                let lv = render_scratch(ctx, l);
                let rv = render_scratch(ctx, r);
                let sign = "((1 : hl.I64) << 63)";
                out.write(format_args!(
                    "(({lv} : hl.I64) ^ {sign}) {sym} (({rv} : hl.I64) ^ {sign})"
                ));
                return;
            }
            let lv = render_scratch(ctx, l);
            let rv = render_scratch(ctx, r);
            out.write(format_args!("({lv} : UInt) {sym} ({rv} : UInt)"));
            return;
        }
        BoolOp::IsNull | BoolOp::IsNotNull => {
            let Some(l) = left else {
                return out.raw(&unlifted_comment(ctx, u32::MAX));
            };
            let inner = render_scratch(ctx, l);
            let sym = if op == BoolOp::IsNull { "==" } else { "!=" };
            out.write(format_args!("{inner} {sym} null"));
            return;
        }
        BoolOp::IsTrue => {
            let Some(l) = left else { return out.raw("true") };
            render_expr(ctx, l, out);
            return;
        }
        BoolOp::IsFalse => {
            let Some(l) = left else { return out.raw("false") };
            out.raw("!");
            unary_operand(ctx, l, true, out);
            return;
        }
        BoolOp::Not => {
            let Some(l) = left else { return out.raw("false") };
            let inner = render_scratch(ctx, l);
            out.write(format_args!("!({inner})"));
            return;
        }
        BoolOp::And | BoolOp::Or => {
            let sym = if op == BoolOp::And { "&&" } else { "||" };
            let (Some(l), Some(r)) = (left, right) else {
                return out.raw(&unlifted_comment(ctx, u32::MAX));
            };
            expr_operand(ctx, l, sym, false, out);
            out.raw(" ");
            out.raw(sym);
            out.raw(" ");
            expr_operand(ctx, r, sym, true, out);
            return;
        }
        _ => {}
    }
    // Comparisons: Eq Neq Lt Lte Gt Gte.
    let sym = op.symbol();
    let (Some(l), Some(r)) = (left, right) else {
        return out.raw(&unlifted_comment(ctx, u32::MAX));
    };
    // Constant on the left swaps sides for the symmetric ops (crashlink).
    let (l, r, sym) = if matches!(&ctx.ir[l], Expr::Const { .. })
        && !matches!(&ctx.ir[r], Expr::Const { .. })
    {
        let swapped = match op {
            BoolOp::Eq => "==",
            BoolOp::Neq => "!=",
            BoolOp::Lt => ">",
            BoolOp::Lte => ">=",
            BoolOp::Gt => "<",
            BoolOp::Gte => "<=",
            _ => sym,
        };
        (r, l, swapped)
    } else {
        (l, r, sym)
    };
    // Comparison operands that are themselves comparisons need parens.
    paren_comparison_operand(ctx, l, out);
    out.raw(" ");
    out.raw(sym);
    out.raw(" ");
    paren_comparison_operand(ctx, r, out);
}

// ---------------------------------------------------------------------------
// Entry points
// ---------------------------------------------------------------------------

/// Render an expression with no parent context.
pub(crate) fn render_expr(ctx: &Ctx, e: ExprId, out: &mut Out) {
    render_expr_prec(ctx, e, out, 0);
}

/// Render an expression, parenthesizing it when its operator binds looser
/// than `parent_prec` would allow (crashlink's
/// `_expr_to_haxe_with_precedence`).
pub(crate) fn render_expr_prec(ctx: &Ctx, e: ExprId, out: &mut Out, parent_prec: u8) {
    // Ternary/coalesce bind looser than every binary operator; `parent_prec`
    // is the caller's tier so they parenthesize themselves.
    let _ = parent_prec;
    match &ctx.ir[e] {
        Expr::Local { local } => {
            // `render_subs` write-side: a local rewritten by an unlifted
            // subscript store renders its substituted form at read sites.
            if let Some(s) = super::stmt::render_sub(ctx, *local) {
                out.raw(&s);
            } else {
                out.raw(&local_name(ctx, *local));
            }
        }
        Expr::Const { value } => const_text(ctx, value, out),
        Expr::Arithmetic {
            op,
            left,
            right,
            step: _,
        } => {
            let sym = op.symbol();
            // The I64/unsigned rewrites need the operand text.
            let lt = render_scratch(ctx, *left);
            let rt = render_scratch(ctx, *right);
            let lt = if expr_needs_parens(ctx, *left, sym, false) {
                format!("({lt})")
            } else {
                lt
            };
            let rt = if expr_needs_parens(ctx, *right, sym, true) {
                format!("({rt})")
            } else {
                rt
            };
            // I64 division/modulo and unsigned ops need explicit typing.
            let ty = expr_type(ctx.code, &ctx.tt, ctx.ir, e);
            match ctx.ty(ty) {
                Type::I64 => match op {
                    ArithOp::SDiv | ArithOp::SMod => {
                        out.write(format_args!(
                            "Std.int(({lt} : hl.I64) {sym} ({rt} : hl.I64))"
                        ));
                        return;
                    }
                    ArithOp::UDiv | ArithOp::UMod => {
                        let q = if *op == ArithOp::UDiv { "q" } else { "r" };
                        out.write(format_args!(
                            "(function(a:hl.I64, b:hl.I64):hl.I64 {{ var q:hl.I64 = 0; var r:hl.I64 = 0; \
                             var sign:hl.I64 = (1 : hl.I64) << 63; \
                             if (b != (0 : hl.I64)) {{ if (b < (0 : hl.I64)) {{ \
                             q = (a ^ sign) >= (b ^ sign) ? (1 : hl.I64) : (0 : hl.I64); r = a - q * b; \
                             }} else {{ q = ((a >>> 1) / b) << 1; r = a - q * b; \
                             if ((r ^ sign) >= (b ^ sign)) {{ q++; r -= b; }} }} }} \
                             return {q}; }})( {lt}, {rt} )"
                        ));
                        return;
                    }
                    _ => {}
                },
                Type::I32 | Type::I64 | Type::UI8 | Type::UI16 => match op {
                    ArithOp::SDiv => {
                        out.write(format_args!("Std.int(({lt} : Int) {sym} ({rt} : Int))"));
                        return;
                    }
                    ArithOp::SMod => {
                        out.write(format_args!("(({lt} : Int) {sym} ({rt} : Int))"));
                        return;
                    }
                    ArithOp::UDiv | ArithOp::UMod => {
                        out.write(format_args!("(({lt} : UInt) {sym} ({rt} : UInt))"));
                        return;
                    }
                    _ => {}
                },
                _ => {}
            }
            out.write(format_args!("{lt} {sym} {rt}"));
        }
        Expr::Neg { expr } => {
            out.raw("-");
            unary_operand(ctx, *expr, false, out);
        }
        Expr::Not { expr } => {
            out.raw("!");
            unary_operand(ctx, *expr, true, out);
        }
        Expr::TypeOf { expr, .. } => {
            let inner = render_scratch(ctx, *expr);
            out.write(format_args!("hl.Type.getDynamic({inner})"));
        }
        Expr::TypeKind { expr, .. } => {
            let inner = render_scratch(ctx, *expr);
            out.write(format_args!("cast ({inner}).kind"));
        }
        Expr::Bool { op, left, right } => bool_expr(ctx, *op, *left, *right, out),
        Expr::Store { target, value } => {
            out.raw("(");
            render_expr(ctx, *target, out);
            out.raw(" = ");
            // `a = b = value` chains render flat (crashlink `_store_chain`).
            if matches!(&ctx.ir[*value], Expr::Store { .. }) {
                store_text(ctx, *value, out);
            } else {
                render_expr(ctx, *value, out);
            }
            out.raw(")");
        }
        Expr::PostIncrement { target, delta } => {
            let t = render_scratch(ctx, *target);
            if *delta >= 0 {
                out.write(format_args!("{t}++"));
            } else {
                out.write(format_args!("{t}--"));
            }
        }
        Expr::Call { .. } => render_call(ctx, e, out),
        Expr::PrimitiveJump { op_index, .. } => out.raw(&unlifted_comment(ctx, *op_index)),
        Expr::Field {
            target,
            name,
            dynamic,
            ..
        } => field_text_dispatch(
            ctx,
            *target,
            name,
            *dynamic,
            ctx.ir.virtual_dispatch.get(&e).copied(),
            out,
        ),
        Expr::BoundClosure { fun, obj } => {
            render_bound_closure(ctx, e, *fun, *obj, out);
        }
        Expr::New { ty, args } => {
            if matches!(ctx.ty(*ty), Type::DynObj) {
                out.raw("{}");
                return;
            }
            // crashlink `IRNew`: `new {refine_map(type_to_haxe(name),
            // map_value)}{generic_arguments}(args)` — the recovered map value
            // type turns `new Map<Dynamic>` into `new Map<K,V>`.
            let tn = typeargs::refine_map(
                &type_name(ctx, *ty),
                ctx.ir.map_values.get(&e).map(|s| s.as_ref()),
            );
            if args.is_empty() {
                out.write(format_args!("new {tn}"));
            } else {
                let inner = args
                    .iter()
                    .map(|&a| render_scratch(ctx, a))
                    .collect::<Vec<_>>()
                    .join(", ");
                out.write(format_args!("new {tn}({inner})"));
            }
        }
        Expr::NativeArrayNew {
            array_ty: _,
            elem_ty,
            size,
        } => {
            let et = type_name(ctx, *elem_ty);
            let s = render_scratch(ctx, *size);
            out.write(format_args!("new hl.NativeArray<{et}>({s})"));
        }
        Expr::NativeMapNew {
            abstract_ty: _,
            class_name,
        } => out.write(format_args!("new {class_name}()")),
        Expr::BytesNew { bytes_ty: _, size } => {
            let s = render_scratch(ctx, *size);
            out.write(format_args!("new hl.Bytes({s})"));
        }
        Expr::Ternary {
            cond,
            then_expr,
            else_expr,
            ..
        } => {
            // Parenthesize a compound condition so it reads against the `?`.
            let c = render_scratch(ctx, *cond);
            let c = if expr_needs_parens(ctx, *cond, "?", false) {
                format!("({c})")
            } else {
                c
            };
            out.raw("(");
            out.raw(&c);
            out.raw(" ? ");
            render_expr(ctx, *then_expr, out);
            out.raw(" : ");
            render_expr(ctx, *else_expr, out);
            out.raw(")");
        }
        Expr::NullCoalesce { value, default, .. } => {
            let v = render_scratch(ctx, *value);
            let d = render_scratch(ctx, *default);
            if v == "null" {
                // `null` is never a basic value, so the default is the whole expression.
                out.raw(&d);
            } else {
                out.write(format_args!("({v} ?? {d})"));
            }
        }
        Expr::Cast {
            target_ty,
            expr,
            untyped,
            unsafe_: _,
        } => {
            let inner = render_scratch(ctx, *expr);
            if *untyped {
                out.write(format_args!("cast ({inner})"));
            } else {
                // `IRCast.map_value`: an erased map cast keeps the recovered
                // value type in its annotation.
                let ann = typeargs::refine_map(
                    &type_name(ctx, *target_ty),
                    ctx.ir.map_values.get(&e).map(|s| s.as_ref()),
                );
                out.write(format_args!("cast({inner}, {ann})"));
            }
        }
        Expr::ClassCast { value, class_ref } => {
            let v = render_scratch(ctx, *value);
            let c = render_scratch(ctx, *class_ref);
            out.write(format_args!("cast({v}, {c})"));
        }
        Expr::Downcast { value, class_ref } => {
            let v = render_scratch(ctx, *value);
            let c = render_scratch(ctx, *class_ref);
            out.write(format_args!("Std.downcast({v}, {c})"));
        }
        Expr::StringConvert { value } => {
            let v = render_scratch(ctx, *value);
            out.write(format_args!("Std.string({v})"));
        }
        Expr::ArrayLiteral {
            elements,
            container_ty,
            recovered_elem: _,
        } => {
            let inner = elements
                .iter()
                .map(|&e| render_scratch(ctx, e))
                .collect::<Vec<_>>()
                .join(", ");
            let lit = format!("[{inner}]");
            match container_ty {
                Some(t) if !matches!(ctx.ty(*t), Type::Dyn | Type::Void) => {
                    out.write(format_args!("({lit} : {})", type_name(ctx, *t)));
                }
                _ => out.raw(&lit),
            }
        }
        Expr::PosInfos { fields, .. } => {
            // Rendered explicitly only when not elided at a call site.
            let mut parts = Vec::new();
            for (f, v) in fields {
                let vs = match v {
                    PosValue::Str(s) => format!("\"{}\"", escape_str(s)),
                    PosValue::Int(i) => i.to_string(),
                };
                parts.push(format!("{}: {vs}", f.as_str()));
            }
            out.write(format_args!("?pos:haxe.PosInfos({{{}}})", parts.join(", ")));
        }
        Expr::ObjectLiteral { fields } => {
            if fields.is_empty() {
                out.raw("{}");
                return;
            }
            let inner = fields
                .iter()
                .map(|(k, e)| format!("{k}: {}", render_scratch(ctx, *e)))
                .collect::<Vec<_>>()
                .join(", ");
            out.write(format_args!("{{ {inner} }}"));
        }
        Expr::ArrayAccess {
            array,
            index,
            elem_ty: _,
            bytes_kind,
        } => {
            let a = render_scratch(ctx, *array);
            let i = render_scratch(ctx, *index);
            match bytes_kind {
                Some(k) => {
                    let m = match k {
                        BytesKind::UI8 => "getUI8",
                        BytesKind::UI16 => "getUI16",
                        BytesKind::I32 => "getI32",
                        BytesKind::F32 => "getF32",
                        BytesKind::F64 => "getF64",
                    };
                    out.write(format_args!("{a}.{m}({i})"));
                }
                None => out.write(format_args!("{a}[{i}]")),
            }
        }
        Expr::Unlifted { op_index, .. } => out.raw(&unlifted_comment(ctx, *op_index)),
        Expr::Ref { target } => render_expr(ctx, *target, out),
        Expr::RefNew { target } => {
            let t = render_scratch(ctx, *target);
            out.write(format_args!("new hl.Ref({t})"));
        }
        Expr::RefGet { reference } => {
            let r = render_scratch(ctx, *reference);
            out.write(format_args!("{r}.get()"));
        }
        Expr::EnumConstruct {
            construct,
            enum_ty,
            args,
        } => {
            let cname = match &ctx.code.types[enum_ty.0] {
                Type::Enum {
                    name, constructs, ..
                } => {
                    let en = destaticify(str_of(ctx.code, *name));
                    let cn = constructs
                        .get(construct.0)
                        .map(|c| str_of(ctx.code, c.name).to_string())
                        .filter(|s| !s.is_empty() && s != "<none>")
                        .unwrap_or_else(|| format!("C{}", construct.0));
                    if en.is_empty() {
                        cn
                    } else {
                        format!("{en}.{cn}")
                    }
                }
                _ => str_of(
                    ctx.code,
                    ctx.code.types[enum_ty.0]
                        .get_type_obj()
                        .map(|o| o.name)
                        .unwrap_or(hlbc::types::RefString(0)),
                )
                .to_string(),
            };
            if args.is_empty() {
                out.raw(&cname);
            } else {
                let inner = args
                    .iter()
                    .map(|&a| render_scratch(ctx, a))
                    .collect::<Vec<_>>()
                    .join(", ");
                out.write(format_args!("{cname}({inner})"));
            }
        }
        Expr::EnumIndex { value } => {
            let v = render_scratch(ctx, *value);
            out.write(format_args!("Type.enumIndex({v})"));
        }
        Expr::EnumField {
            value,
            name,
            ty,
            constructor: _,
        } => enum_field_text(ctx, *value, name, *ty, out),
        Expr::InlineCall { owner, name, args, .. } => {
            let inner = args
                .iter()
                .map(|&a| render_scratch(ctx, a))
                .collect::<Vec<_>>()
                .join(", ");
            out.write(format_args!("{owner}.{name}({inner})"));
        }
    }
}
