//! Statement and block rendering: signatures, `var` declarations, control
//! flow (`if`/`while`/`for`/`switch`/`try`), and the comment-only fallbacks
//! for unlifted opcodes and native stubs.
//!
//! Port of the statement half of crashlink's `pseudo/render.py` (`_gen` /
//! `_generate_statements`), plus the `PrimitiveLoop`/do-while handling the
//! old monolithic `render.rs` carried.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};

use hlbc::opcodes::Opcode;
use hlbc::types::{RefType, Type};
use hlbc::Bytecode;
use hlbc::Resolve;

use crate::ir::{
    ArithOp, BoolOp, BytesKind, Const, EnumPattern, EnumPatternSlot, Expr, ExprId, Ir, LocalId,
    PosValue, Stmt, StmtId,
};
use crate::opt::util::{expr_type, full_func_name, is_float_ty};

use super::expr::render_expr;
use super::locals::{dead_pure_temps, has_this, plan as plan_locals, render_local_decls};
use super::types::type_name;
use super::{Ctx, Out};
use crate::opt::inline_calls::is_inline_template;
use crate::typeargs;

// ---------------------------------------------------------------------------
// Small shared helpers (kept local: the sibling modules keep theirs private)
// ---------------------------------------------------------------------------

/// Haxe keywords that can't be used as identifiers (same table the other
/// render modules carry).
const HAXE_KEYWORDS: &[&str] = &[
    "abstract", "break", "case", "cast", "catch", "class", "continue", "default", "do", "dynamic",
    "else", "enum", "extends", "extern", "false", "final", "for", "function", "if", "implements",
    "import", "in", "inline", "interface", "macro", "new", "null", "operator", "overload",
    "override", "package", "private", "public", "return", "static", "super", "switch", "this",
    "throw", "true", "try", "typedef", "untyped", "using", "var", "while",
];

/// A usable Haxe identifier: keywords and `this` get a trailing underscore.
fn ident(name: &str) -> String {
    if HAXE_KEYWORDS.contains(&name) || name == "this" || name.is_empty() {
        format!("{name}_")
    } else {
        name.to_string()
    }
}

/// The bytecode string of a `RefString`, tolerating out-of-range indices.
fn str_of(code: &Bytecode, s: hlbc::types::RefString) -> &str {
    code.strings.get(s.0).map(|s| s.as_str()).unwrap_or("")
}

/// Escape a string for a `"..."` literal.
fn escape_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{{{:x}}}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

/// Rendered name of a local (`this` is not a valid identifier).
fn local_name(ctx: &Ctx, l: LocalId) -> String {
    ident(&ctx.ir[l].name)
}

/// A float literal that stays a Float in Haxe (`1` alone is an Int) — same
/// spelling as expr.rs's `float_lit`.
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

/// The entry [`LocalId`] of `reg` (version 0), if the lifter made one.
fn entry_local(ir: &Ir, reg: u32) -> Option<LocalId> {
    ir.locals
        .iter()
        .position(|l| l.reg == reg && l.version == 0)
        .map(|i| LocalId(i as u32))
}

/// Whether `a` and the assign-target `b` denote the same place: locals by
/// identity, everything else by rendered text (crashlink compares rendered
/// strings too).
fn expr_eq_target(ctx: &Ctx, a: ExprId, b: ExprId) -> bool {
    match (&ctx.ir[a], &ctx.ir[b]) {
        (Expr::Local { local: x }, Expr::Local { local: y }) => x == y,
        _ => {
            let mut ta = Out::new();
            render_expr(ctx, a, &mut ta);
            let mut tb = Out::new();
            render_expr(ctx, b, &mut tb);
            ta.buf == tb.buf
        }
    }
}

/// Whether `e` reads local `l` anywhere inside it.
fn expr_reads_local(ir: &Ir, e: ExprId, l: LocalId) -> bool {
    if matches!(&ir[e], Expr::Local { local } if *local == l) {
        return true;
    }
    ir.child_expr_exprs(e)
        .iter()
        .any(|&c| expr_reads_local(ir, c, l))
}

/// Whether `s` (or anything nested in it) is/contains a `Continue`.
fn stmt_contains_continue(ir: &Ir, s: StmtId) -> bool {
    match &ir[s] {
        Stmt::Continue { .. } => true,
        _ => ir.child_stmts(s).iter().any(|&c| stmt_contains_continue(ir, c)),
    }
}

// ---------------------------------------------------------------------------
// Condition helpers
// ---------------------------------------------------------------------------

/// Render `e` to a scratch string (for the text-inspecting folds).
fn scratch(ctx: &Ctx, e: ExprId) -> String {
    let mut tmp = Out::new();
    render_expr(ctx, e, &mut tmp);
    tmp.buf
}

/// The inverted form of a [`Expr::Bool`] condition, mirroring
/// `_inverted_bool_expr_to_haxe`: ordered comparisons on floats keep an
/// explicit `!(...)` (NaN makes all four ordered comparisons false, so they
/// are not complements), everything else flips to its complement.
///
/// Returns `None` for non-`Bool` expressions; callers fall back to
/// `!(expr)`.
fn inverted_cond(ctx: &Ctx, e: ExprId) -> Option<String> {
    let Expr::Bool { op, left, right } = &ctx.ir[e] else {
        return None;
    };
    use BoolOp::*;
    match op {
        Eq => Some(format!(
            "{} != {}",
            scratch(ctx, (*left)?),
            scratch(ctx, (*right)?)
        )),
        Neq => Some(format!(
            "{} == {}",
            scratch(ctx, (*left)?),
            scratch(ctx, (*right)?)
        )),
        Lt | Lte | Gt | Gte => {
            let floaty = [*left, *right]
                .into_iter()
                .flatten()
                .any(|x| is_float_ty(ctx.code, expr_type(ctx.code, &ctx.tt, ctx.ir, x)));
            let (l, r) = (scratch(ctx, (*left)?), scratch(ctx, (*right)?));
            let sym = op.symbol();
            if floaty {
                Some(format!("!({l} {sym} {r})"))
            } else {
                let inv = match op {
                    Lt => ">=",
                    Lte => ">",
                    Gt => "<=",
                    _ => "<",
                };
                Some(format!("{l} {inv} {r}"))
            }
        }
        ULt | UGte => {
            // Unsigned comparisons flip between their two forms.
            let (l, r) = (scratch(ctx, (*left)?), scratch(ctx, (*right)?));
            let inv = if *op == ULt { ">=" } else { "<" };
            Some(format!("({l} : UInt) {inv} ({r} : UInt)"))
        }
        NotLt => Some(format!(
            "{} < {}",
            scratch(ctx, (*left)?),
            scratch(ctx, (*right)?)
        )),
        NotLte => Some(format!(
            "{} <= {}",
            scratch(ctx, (*left)?),
            scratch(ctx, (*right)?)
        )),
        NotGt => Some(format!(
            "{} > {}",
            scratch(ctx, (*left)?),
            scratch(ctx, (*right)?)
        )),
        NotGte => Some(format!(
            "{} >= {}",
            scratch(ctx, (*left)?),
            scratch(ctx, (*right)?)
        )),
        IsNull => Some(format!("{} != null", scratch(ctx, (*left)?))),
        IsNotNull => Some(format!("{} == null", scratch(ctx, (*left)?))),
        IsTrue => Some(format!("!({})", scratch(ctx, (*left)?))),
        IsFalse => (*left).map(|l| scratch(ctx, l)),
        True => Some("false".into()),
        False => Some("true".into()),
        Not => (*left).map(|l| scratch(ctx, l)),
        And | Or => {
            let (l, r) = ((*left)?, (*right)?);
            let li = inverted_cond(ctx, l)?;
            let ri = inverted_cond(ctx, r)?;
            let sym = if *op == And { "||" } else { "&&" };
            Some(format!("({li} {sym} {ri})"))
        }
    }
}

/// Render a condition, negated: the structural inverse when one exists,
/// `!(cond)` otherwise.
fn render_negated(ctx: &Ctx, e: ExprId, out: &mut Out) {
    if let Some(text) = inverted_cond(ctx, e) {
        out.raw(&text);
    } else {
        out.raw("!(");
        render_expr(ctx, e, out);
        out.raw(")");
    }
}

// ---------------------------------------------------------------------------
// Jump-condition rendering (PrimitiveLoop fallback)
// ---------------------------------------------------------------------------

/// The comparison a conditional-jump opcode performs, as `(symbol, negate)`.
/// `negate` marks opcodes whose jump condition is already the complement
/// (`JNotLt` jumps when `!(a < b)`).
fn jump_cmp(op: &Opcode) -> Option<(&'static str, bool)> {
    use Opcode::*;
    Some(match op {
        JSLt { .. } => ("<", false),
        JSGte { .. } => (">=", false),
        JSGt { .. } => (">", false),
        JSLte { .. } => ("<=", false),
        JULt { .. } => ("<", false),
        JUGte { .. } => (">=", false),
        JNotLt { .. } => ("<", true),
        JNotGte { .. } => (">=", true),
        JEq { .. } => ("==", false),
        JNotEq { .. } => ("!=", false),
        _ => return None,
    })
}

/// Whether `e` is itself a comparison/logic/cast expression — operands of a
/// rendered comparison need parens in that case (Haxe comparisons are
/// left-associative).
fn is_cmp_like(ctx: &Ctx, e: ExprId) -> bool {
    match &ctx.ir[e] {
        Expr::Bool {
            op:
                BoolOp::Eq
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
        | Expr::Cast { .. } => true,
        _ => {
            let t = scratch(ctx, e);
            t.contains(" && ") || t.contains(" || ") || t.starts_with("cast ")
        }
    }
}

/// Render one operand of a comparison, parenthesized when needed.
fn cmp_operand(ctx: &Ctx, e: ExprId, out: &mut Out) {
    if is_cmp_like(ctx, e) {
        out.raw("(");
        render_expr(ctx, e, out);
        out.raw(")");
    } else {
        render_expr(ctx, e, out);
    }
}

/// Render `l sym r`, wrapped in `!(...)` when `neg` asks for the complement.
fn render_cmp(ctx: &Ctx, l: ExprId, sym: &str, r: ExprId, neg: bool, out: &mut Out) {
    if neg {
        out.raw("!(");
    }
    cmp_operand(ctx, l, out);
    out.raw(" ");
    out.raw(sym);
    out.raw(" ");
    cmp_operand(ctx, r, out);
    if neg {
        out.raw(")");
    }
}

/// Render the *jump-taken* condition of a [`Expr::PrimitiveJump`]: what the
/// jump tests, before `exit_on_true` is folded in by the caller. Returns
/// `false` for unconditional or unrecognized jumps.
fn render_jump_taken(ctx: &Ctx, jump: ExprId, out: &mut Out) -> bool {
    let Expr::PrimitiveJump {
        op_index,
        left,
        right,
        cond,
        ..
    } = ctx.ir[jump]
    else {
        return false;
    };
    let Some(op) = ctx.func.ops.get(op_index as usize) else {
        return false;
    };
    use Opcode::*;
    match op {
        JTrue { .. } | JFalse { .. } => {
            let Some(c) = cond else { return false };
            // JTrue jumps on `cond`, JFalse on `!cond`.
            if matches!(op, JFalse { .. }) {
                out.raw("!(");
                render_expr(ctx, c, out);
                out.raw(")");
            } else {
                render_expr(ctx, c, out);
            }
        }
        JNull { .. } | JNotNull { .. } => {
            let Some(c) = cond else { return false };
            let inner = scratch(ctx, c);
            // JNull jumps on `== null`, JNotNull on `!= null`.
            out.write(format_args!(
                "{inner} {} null",
                if matches!(op, JNull { .. }) { "==" } else { "!=" }
            ));
        }
        _ => {
            let Some((sym, op_neg)) = jump_cmp(op) else {
                return false;
            };
            let (Some(l), Some(r)) = (left, right) else {
                return false;
            };
            render_cmp(ctx, l, sym, r, op_neg, out);
        }
    }
    true
}

/// The continuation condition of a [`Stmt::PrimitiveLoop`]: `while` keeps
/// looping while the jump does *not* fire — the complement of the
/// jump-taken condition, whichever edge exits (`exit_on_true` only picks
/// which side of the jump leaves the loop).
fn render_primitive_cont(ctx: &Ctx, jump: ExprId, out: &mut Out) -> bool {
    if !matches!(ctx.ir[jump], Expr::PrimitiveJump { .. }) {
        return false;
    }
    let mut tmp = Out::new();
    if !render_jump_taken(ctx, jump, &mut tmp) {
        return false;
    }
    out.raw("!(");
    out.raw(&tmp.buf);
    out.raw(")");
    true
}

// ---------------------------------------------------------------------------
// Statement rendering
// ---------------------------------------------------------------------------

/// `if (c) { t } else { e }`, with crashlink's collapses: break/continue
/// guard simplifications, empty-then inversion, trailing control-flow
/// flattening, and `else if` chains.
fn render_cond(ctx: &Ctx, cond: ExprId, then_blk: StmtId, else_blk: StmtId, out: &mut Out) {
    let then_stmts = ctx.ir.block(then_blk);
    let else_stmts = ctx.ir.block(else_blk);
    if then_stmts.is_empty() && else_stmts.is_empty() {
        return;
    }

    let single_is = |blk: StmtId, pred: &dyn Fn(&Stmt) -> bool| -> bool {
        let s = ctx.ir.block(blk);
        s.len() == 1 && pred(&ctx.ir[s[0]])
    };
    let is_continue = |s: &Stmt| matches!(s, Stmt::Continue { .. });
    let is_break = |s: &Stmt| matches!(s, Stmt::Break);

    // `if (c) { continue; } else { break; }` → `if (!c) { break; }`, and the
    // mirrored form (crashlink's guard simplification).
    if single_is(then_blk, &is_continue) && single_is(else_blk, &is_break) {
        out.raw("if (");
        render_negated(ctx, cond, out);
        out.raw(") {\n");
        out.indent();
        out.line("break;");
        out.dedent();
        out.line("}");
        return;
    }
    if single_is(then_blk, &is_break) && single_is(else_blk, &is_continue) {
        out.raw("if (");
        render_expr(ctx, cond, out);
        out.raw(") {\n");
        out.indent();
        out.line("break;");
        out.dedent();
        out.line("}");
        return;
    }
    if then_stmts.is_empty() {
        // Flip: `if (!c) { else-body }`.
        out.raw("if (");
        render_negated(ctx, cond, out);
        out.raw(") {\n");
        out.indent();
        render_block(ctx, else_blk, out);
        out.dedent();
        out.line("}");
        return;
    }
    render_if_arm(ctx, cond, then_blk, else_blk, out, "if");
}

/// One `if`/`else if` arm plus its tail: writes `if (cond) { then }` (or
/// `} else if (cond) { then }` when `head` is `"} else if"`), then the
/// `else`/`else if`/flat tail per crashlink's rules.
fn render_if_arm(
    ctx: &Ctx,
    cond: ExprId,
    then_blk: StmtId,
    else_blk: StmtId,
    out: &mut Out,
    head: &str,
) {
    out.raw(head);
    out.raw(" (");
    render_expr(ctx, cond, out);
    out.raw(") {\n");
    out.indent();
    render_block(ctx, then_blk, out);
    out.dedent();

    let else_stmts = ctx.ir.block(else_blk);
    if else_stmts.is_empty() {
        out.line("}");
        return;
    }
    // A then-branch ending in break/continue/return makes the else dead on
    // that path: crashlink renders the else statements flat, no `else`.
    let then_stmts = ctx.ir.block(then_blk);
    // An empty then-block has no terminator: fall through to the else arm.
    let cf = then_stmts
        .last()
        .map(|&s| {
            matches!(
                ctx.ir[s],
                Stmt::Break | Stmt::Continue { .. } | Stmt::Return { .. }
            )
        })
        .unwrap_or(false);
    if cf {
        out.line("}");
        render_block(ctx, else_blk, out);
        return;
    }
    // `else if` when the else arm is a lone conditional; the chain recurses
    // so deeper `else if`s and their own cf-flattening keep working.
    if else_stmts.len() == 1 {
        if let Stmt::Conditional {
            cond: c2,
            then_blk: t2,
            else_blk: e2,
        } = ctx.ir[else_stmts[0]]
        {
            render_if_arm(ctx, c2, t2, e2, out, "} else if");
            return;
        }
    }
    out.line("} else {");
    out.indent();
    render_block(ctx, else_blk, out);
    out.dedent();
    out.line("}");
}

/// `while (true) { ...; if (c) break; }` tail detection for do-while
/// recovery: returns the (inverted) tail condition text and the body length
/// excluding the tail statement.
fn do_while_tail(ctx: &Ctx, body: StmtId) -> Option<(String, usize)> {
    let stmts = ctx.ir.block(body);
    let last = *stmts.last()?;
    match &ctx.ir[last] {
        Stmt::Conditional {
            cond,
            then_blk,
            else_blk,
        } => {
            let t = ctx.ir.block(*then_blk);
            let f = ctx.ir.block(*else_blk);
            let t_break = t.len() == 1 && matches!(ctx.ir[t[0]], Stmt::Break);
            let f_empty = f.is_empty();
            if t_break && f_empty {
                let inv = inverted_cond(ctx, *cond)
                    .unwrap_or_else(|| format!("!({})", scratch(ctx, *cond)));
                return Some((inv, stmts.len() - 1));
            }
            None
        }
        _ => None,
    }
}

/// `PrimitiveLoop`: the pre-lifting loop shape. A condition block holding a
/// single `Bool`/`PrimitiveJump` expression becomes `while (cond) { body }`;
/// anything else falls back to crashlink's labeled blocks (the jump renders
/// as an `/* unlifted op */` comment via expr.rs).
fn render_primitive_loop(ctx: &Ctx, cond: StmtId, body: StmtId, out: &mut Out) {
    let cond_stmts = ctx.ir.block(cond);
    if let [single] = cond_stmts {
        if let Stmt::Expr { expr } = ctx.ir[*single] {
            match &ctx.ir[expr] {
                Expr::Bool { .. } => {
                    // The Bool is the *jump-taken* condition (what
                    // `convert_primitive` negates into the While cond).
                    out.raw("while (");
                    render_negated(ctx, expr, out);
                    out.raw(") {\n");
                    out.indent();
                    render_block(ctx, body, out);
                    out.dedent();
                    out.line("}");
                    return;
                }
                Expr::PrimitiveJump { .. } => {
                    let mut tmp = Out::new();
                    if render_primitive_cont(ctx, expr, &mut tmp) {
                        out.raw("while (");
                        out.raw(&tmp.buf);
                        out.raw(") {\n");
                        out.indent();
                        render_block(ctx, body, out);
                        out.dedent();
                        out.line("}");
                        return;
                    }
                }
                _ => {}
            }
        }
    }
    // Fallback (crashlink): labeled blocks; the PrimitiveJump inside renders
    // as an `/* unlifted op */` comment via expr.rs.
    out.line("// Primitive loop (condition first, then body)");
    out.line("{ // Condition block");
    out.indent();
    render_block(ctx, cond, out);
    out.dedent();
    out.line("}");
    out.line("{ // Body block");
    out.indent();
    render_block(ctx, body, out);
    out.dedent();
    out.line("}");
}

// ---------------------------------------------------------------------------
// render_subs (crashlink `_gen`'s substitution table)
// ---------------------------------------------------------------------------
//
// `var b = a;` followed by reads of `b` renders those reads as `a` — the
// compiler's copy is not source. crashlink stores `(rendered_text,
// free_locals)` per local name and clears entries whose dependencies are
// redefined or that contain calls. Our version keys by [`LocalId`] and
// stores the source [`ExprId`] plus its free locals; the text is rendered
// lazily by `render_sub` so expr.rs can substitute at `Expr::Local` sites.

thread_local! {
    /// Active substitution table for the function being rendered.
    static RENDER_SUBS: RefCell<HashMap<LocalId, SubEntry>> = RefCell::new(HashMap::new());
}

/// One `render_subs` entry: the expression a local aliases and the locals
/// that expression reads (its "free locals" — redefine one and the
/// substitution dies). The rendered text is produced lazily by
/// [`render_sub`] so expr.rs can substitute at `Expr::Local` sites.
#[derive(Clone)]
pub(crate) struct SubEntry {
    pub expr: ExprId,
    pub free: HashSet<LocalId>,
}

/// crashlink `_is_simple_render_expr`: bare locals only — constants are
/// excluded because duplicating them into several uses lets Haxe's own
/// compiler constant-fold arithmetic the bytecode computed at runtime.
fn is_simple_render_expr(ctx: &Ctx, e: ExprId) -> bool {
    matches!(ctx.ir[e], Expr::Local { .. })
}

/// crashlink `_is_single_use_render_expr`: locals and constants, for the
/// one-read `varN` temporaries.
fn is_single_use_render_expr(ctx: &Ctx, e: ExprId) -> bool {
    matches!(ctx.ir[e], Expr::Local { .. } | Expr::Const { .. })
}

/// Locals read anywhere inside `e` (crashlink `_free_locals_in_expr` —
/// locals only, through casts too since `_strip_casts` precedes).
fn expr_free_locals(ir: &crate::ir::Ir, e: ExprId, out: &mut HashSet<LocalId>) {
    match &ir[e] {
        Expr::Local { local } => {
            out.insert(*local);
        }
        Expr::Cast { expr, .. } => expr_free_locals(ir, *expr, out),
        _ => {
            for c in ir.child_expr_exprs(e) {
                expr_free_locals(ir, c, out);
            }
        }
    }
}

/// The substitution for `l`, rendered — `None` when no entry survives.
/// expr.rs's `Expr::Local` arm calls this before printing the name.
pub(crate) fn render_sub(ctx: &Ctx, l: LocalId) -> Option<String> {
    RENDER_SUBS.with(|subs| {
        let entry = subs.borrow().get(&l)?.clone();
        let mut out = Out::new();
        render_expr(ctx, entry.expr, &mut out);
        Some(out.buf)
    })
}

/// crashlink `_contains_call`: any call in the statement's own expression
/// children or in bare-expression child statements.
fn stmt_contains_call(ctx: &Ctx, s: StmtId) -> bool {
    let mut exprs = Vec::new();
    for c in ctx.ir.child_exprs(s) {
        exprs.push(c);
    }
    // Bare-expression child statements count too (crashlink walks
    // `IRExpression` children of blocks one level deep).
    for c in ctx.ir.child_stmts(s) {
        if let Stmt::Expr { expr } = ctx.ir[c] {
            exprs.push(expr);
        }
    }
    let mut stack = exprs;
    while let Some(e) = stack.pop() {
        if matches!(ctx.ir[e], Expr::Call { .. }) {
            return true;
        }
        stack.extend(ctx.ir.child_expr_exprs(e));
    }
    false
}

/// crashlink `_redefined_locals`: locals a statement writes — assign
/// targets, the base of array/field writes, and `&`-taken locals.
fn stmt_redefined_locals(ctx: &Ctx, s: StmtId, out: &mut HashSet<LocalId>) {
    match &ctx.ir[s] {
        Stmt::Assign { target, .. } => {
            let mut t = *target;
            loop {
                match ctx.ir[t] {
                    Expr::Local { local } => {
                        out.insert(local);
                        break;
                    }
                    Expr::ArrayAccess { array, .. } => {
                        // `arr[i] = v` mutates the array local.
                        let mut a = array;
                        loop {
                            match ctx.ir[a] {
                                Expr::Local { local } => {
                                    out.insert(local);
                                    break;
                                }
                                Expr::Field { target: inner, .. } => a = inner,
                                Expr::Cast { expr, .. } => a = expr,
                                _ => break,
                            }
                        }
                        break;
                    }
                    Expr::Field { target: inner, .. } => {
                        // `o.f = v` mutates the object local.
                        let mut a = inner;
                        loop {
                            match ctx.ir[a] {
                                Expr::Local { local } => {
                                    out.insert(local);
                                    break;
                                }
                                Expr::Cast { expr, .. } => a = expr,
                                _ => break,
                            }
                        }
                        break;
                    }
                    Expr::Cast { expr, .. } => t = expr,
                    _ => break,
                }
            }
        }
        Stmt::RefSet { reference, .. } => {
            // `ref.set(v)` can write through to the local.
            let mut r = *reference;
            loop {
                match ctx.ir[r] {
                    Expr::Local { local } => {
                        out.insert(local);
                        break;
                    }
                    Expr::Cast { expr, .. } => r = expr,
                    _ => break,
                }
            }
        }
        _ => {}
    }
    for c in ctx.ir.child_stmts(s) {
        stmt_redefined_locals(ctx, c, out);
    }
}

/// Per-statement subs bookkeeping (crashlink `_gen`'s tail): invalidate
/// entries the statement redefines, clear all on calls, then register a
/// simple `local = local` copy.
fn subs_step(ctx: &Ctx, s: StmtId) {
    let mut redefined = HashSet::new();
    stmt_redefined_locals(ctx, s, &mut redefined);
    RENDER_SUBS.with(|subs| {
        let mut map = subs.borrow_mut();
        map.retain(|l, e| !redefined.contains(l) && e.free.is_disjoint(&redefined));
    });
    if stmt_contains_call(ctx, s) {
        RENDER_SUBS.with(|subs| subs.borrow_mut().clear());
    }
    if let Stmt::Assign { target, value } = ctx.ir[s] {
        if let Expr::Local { local: tl } = ctx.ir[target] {
            // `half = var7`: the source reads `half`; printing its reads as
            // the compiler temp it was copied from only loses the name.
            let mut registerable = is_simple_render_expr(ctx, value);
            if !registerable
                && matches!(ctx.ir[value], Expr::Local { local: vl } if is_var_temp_name_pub(&ctx.ir[vl].name))
                && !is_var_temp_name_pub(&ctx.ir[tl].name)
            {
                registerable = false;
            }
            if !registerable && is_single_use_render_expr(ctx, value) {
                // varN temp read exactly once may still substitute.
                let name = &*ctx.ir[tl].name;
                let anon = name
                    .strip_prefix("var")
                    .is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()));
                if anon {
                    // reads==1 && writes==1 && no source redefined before use
                    // approximated: single-use temps almost always qualify;
                    // keep the cheap checks.
                    registerable = true;
                }
            }
            if registerable {
                let mut free = HashSet::new();
                expr_free_locals(ctx.ir, value, &mut free);
                free.remove(&tl);
                if !free.contains(&tl) {
                    RENDER_SUBS.with(|subs| {
                        subs.borrow_mut().insert(
                            tl,
                            SubEntry {
                                expr: value,
                                free,
                            },
                        );
                    });
                }
            }
        }
    }
}

/// `varN` compiler-temporary check shared with locals.rs.
fn is_var_temp_name_pub(name: &str) -> bool {
    name.strip_prefix("var")
        .is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))
}


/// Strip `Expr::Cast` wrappers (crashlink `_strip_casts`).
fn strip_casts_e(ctx: &Ctx, mut e: ExprId) -> ExprId {
    while let Expr::Cast { expr, .. } = ctx.ir[e] {
        e = expr;
    }
    e
}

/// The declared Haxe type of local `l` (crashlink `_local_types.get(name)`).
fn declared_local_type<'a>(ctx: &'a Ctx<'a>, l: LocalId) -> &'a str {
    ctx.declared
        .local_types
        .get(&l)
        .map(|s| s.as_str())
        .unwrap_or("")
}

/// crashlink `_is_struct_type`: structure/anonymous-struct spellings.
fn is_struct_ann(s: &str) -> bool {
    s.starts_with('{') || s.starts_with("CrashlinkStructs.")
}

/// crashlink `_is_map_read`: a `map.get(k)`/`pop`/`first`/`last` call on a
/// std map/list — the container holds values erased.
fn is_map_read(ctx: &Ctx, e: ExprId) -> bool {
    let Expr::Call {
        target: Some(tgt), ..
    } = ctx.ir[e]
    else {
        return false;
    };
    let Expr::Const {
        value: Const::Fun(f),
    } = ctx.ir[tgt]
    else {
        return false;
    };
    let name = full_func_name(ctx.code, f);
    name.starts_with("haxe.ds.")
        && matches!(
            name.rsplit('.').next().unwrap_or(""),
            "get" | "pop" | "first" | "last"
        )
}

/// crashlink `_called_return_is_typed`: the callee declares an `Array<T>`
/// result whose element type was recovered.
fn called_return_is_typed(ctx: &Ctx, e: ExprId) -> bool {
    let Expr::Call {
        target: Some(tgt), ..
    } = ctx.ir[e]
    else {
        return false;
    };
    let Expr::Const {
        value: Const::Fun(f),
    } = ctx.ir[tgt]
    else {
        return false;
    };
    crate::opt::arraytypes::function_return_elem_type(ctx.code, &ctx.tt, f).is_some()
}

/// crashlink `_erased_array_into_typed`: `cast` an `Array<Dynamic>` value
/// before it lands in a typed `Array<T>` declaration.
fn erased_array_into_typed(ctx: &Ctx, value_str: &str, value: ExprId) -> String {
    // `(cast x : Array<Dynamic>)` ascribes the erased type; the declaration's
    // own type is the target — unwrap to `cast x`.
    let trimmed = value_str.trim();
    if let Some(inner) = trimmed
        .strip_prefix("(cast ")
        .and_then(|s| s.strip_suffix(")"))
        .and_then(|s| s.rsplit_once(" : "))
    {
        if inner.1.trim() == "Array<Dynamic>" {
            return format!("cast {}", inner.0.trim());
        }
    }
    let outer = value;
    let mut v = value;
    while let Expr::Cast { expr, .. } = ctx.ir[v] {
        v = expr;
    }
    let outer_ann = typeargs::haxe_annotation(ctx.code, expr_type(ctx.code, &ctx.tt, ctx.ir, outer));
    if matches!(ctx.ir[v], Expr::NullCoalesce { .. }) && outer_ann == "Array<Dynamic>" {
        return if trimmed.starts_with("cast ") {
            value_str.to_string()
        } else {
            format!("cast {value_str}")
        };
    }
    if trimmed.starts_with("cast ") {
        return value_str.to_string();
    }
    if !matches!(
        ctx.ir[v],
        Expr::Call { .. } | Expr::EnumField { .. } | Expr::Local { .. } | Expr::Field { .. } | Expr::ArrayAccess { .. }
    ) {
        return value_str.to_string();
    }
    if let Expr::Local { local } = ctx.ir[v] {
        let l = &ctx.ir[local];
        if l.array_elem.is_some() && !l.flags.contains(crate::ir::LocalFlags::ENUM_BINDING) {
            return value_str.to_string();
        }
    }
    if outer_ann != "Array<Dynamic>" {
        return value_str.to_string();
    }
    if outer != v && !(matches!(ctx.ir[v], Expr::Call { .. }) && is_map_read(ctx, v)) {
        // A cast of something else already says what it is.
        return value_str.to_string();
    }
    if matches!(ctx.ir[v], Expr::Call { .. })
        && called_return_is_typed(ctx, v)
        && !is_map_read(ctx, v)
    {
        return value_str.to_string();
    }
    format!("cast {value_str}")
}

/// `target = value;` with crashlink's statement-level folds: raw-global
/// writes (`untyped $g(v)`), `hl.Bytes` element stores (`setUI16` etc.),
/// `x++`/`x--`, `x op= y`, and the `x = x` self-assign elision.
fn render_assign(ctx: &Ctx, target: ExprId, value: ExprId, out: &mut Out) {
    // Raw HL globals (`SetGlobal` artifacts) have no source-level name.
    if let Expr::Const {
        value: Const::GlobalObj(g),
    } = ctx.ir[target]
    {
        let mut v = Out::new();
        render_expr(ctx, value, &mut v);
        out.line(&format!("untyped ${}({});", g.0, v.buf));
        return;
    }
    // `hl.Bytes` has no `@:arrayAccess` setter beyond `setUI8`: wider
    // element writes need the explicit `bytes.setX(idx, value)` form.
    if let Expr::ArrayAccess {
        array,
        index,
        bytes_kind: Some(k),
        ..
    } = ctx.ir[target]
    {
        let m = match k {
            BytesKind::UI8 => "setUI8",
            BytesKind::UI16 => "setUI16",
            BytesKind::I32 => "setI32",
            BytesKind::F32 => "setF32",
            BytesKind::F64 => "setF64",
        };
        let mut a = Out::new();
        render_expr(ctx, array, &mut a);
        let mut i = Out::new();
        render_expr(ctx, index, &mut i);
        let mut v = Out::new();
        render_expr(ctx, value, &mut v);
        out.line(&format!("{}.{}({}, {});", a.buf, m, i.buf, v.buf));
        return;
    }

    let mut t = Out::new();
    render_expr(ctx, target, &mut t);
    let mut target_text = t.buf;

    // -- crashlink assign-statement casts (render.py ~L2745-2905) ---------
    let copied = strip_casts_e(ctx, value);
    let mut v = Out::new();
    render_expr(ctx, value, &mut v);
    let mut value_str = v.buf;
    let value_plain = value_str.trim().to_string();

    // Local <- Local: struct->struct and Virtual->typed copies.
    if let (Expr::Local { local: tl }, Expr::Local { local: sl }) = (&ctx.ir[target], &ctx.ir[copied]) {
        let tt_ = declared_local_type(ctx, *tl);
        let st_ = declared_local_type(ctx, *sl);
        if tt_ != st_
            && is_struct_ann(tt_)
            && is_struct_ann(st_)
            && !value_plain.starts_with("cast ")
        {
            value_str = format!("cast {value_str}");
        } else {
            let src_ty = expr_type(ctx.code, &ctx.tt, ctx.ir, copied);
            if matches!(ctx.ty(src_ty), Type::Virtual { .. })
                && !tt_.is_empty()
                && tt_ != "Dynamic"
                && !is_struct_ann(tt_)
                && !value_plain.starts_with("cast ")
                && !value_plain.starts_with("(cast ")
            {
                value_str = format!("cast {value_str}");
            }
        }
        // Boxed basic value <-> typed array local copy.
        let to_t = declared_local_type(ctx, *tl);
        let from_t = declared_local_type(ctx, *sl);
        if (to_t.starts_with("Array<")) != (from_t.starts_with("Array<"))
            && (to_t.starts_with("Array<") || from_t.starts_with("Null<"))
            && to_t != "Dynamic" && !to_t.is_empty()
            && from_t != "Dynamic" && !from_t.is_empty()
            && !value_str.trim_start().starts_with("cast ")
        {
            value_str = format!("cast {value_str}");
        }
    }
    // Field target casts.
    if let Expr::Field { target: ft, name: fname, .. } = &ctx.ir[target] {
        // Erased ArrayObj into a field whose element type was recovered.
        if let Expr::Local { local: sl } = &ctx.ir[copied] {
            let slocal = &ctx.ir[*sl];
            if slocal.array_elem.is_none()
                && type_name(ctx, slocal.ty) == "hl.types.ArrayObj"
                && !value_str.trim_start().starts_with("cast ")
            {
                let owner_ty = expr_type(ctx.code, &ctx.tt, ctx.ir, *ft);
                let mut cur_obj = match ctx.ty(owner_ty) {
                    Type::Obj(o) | Type::Struct(o) => Some(o),
                    _ => None,
                };
                let mut recovered: Option<RefType> = None;
                let mut first = true;
                let mut seen = HashSet::new();
                while let Some(co) = cur_obj {
                    if !first && !seen.insert(co as *const _ as usize) {
                        break;
                    }
                    seen.insert(co as *const _ as usize);
                    first = false;
                    let key_cls = ctx.code.get(co.name).to_string();
                    let key = (Box::<str>::from(key_cls.as_str()), Box::<str>::from(fname.as_ref()));
                    if let Some(&elem) = ctx.ir.field_elems.get(&key) {
                        recovered = Some(elem);
                        break;
                    }
                    cur_obj = co
                        .super_
                        .and_then(|s| ctx.code.types.get(s.0))
                        .and_then(|t| match t {
                            Type::Obj(o) | Type::Struct(o) => Some(o),
                            _ => None,
                        });
                }
                let inherited = recovered.is_none()
                    && cur_obj.is_none();
                let _ = inherited;
                if let Some(elem) = recovered {
                    let ann = typeargs::haxe_annotation(ctx.code, elem);
                    if ann != "Dynamic" {
                        value_str = format!("cast {value_str}");
                    }
                }
            }
            // Erased map parameter stored into a field.
            if ctx.declared.erased_map_params.contains(sl)
                && !value_str.trim_start().starts_with("cast ")
            {
                value_str = format!("cast {value_str}");
            }
        }
        // A structure's erased array field stored into a class field.
        if let Expr::Field { target: vt, .. } = &ctx.ir[copied] {
            let vbase_ty = expr_type(ctx.code, &ctx.tt, ctx.ir, *vt);
            if matches!(ctx.ty(vbase_ty), Type::Virtual { .. })
                && type_name(ctx, expr_type(ctx.code, &ctx.tt, ctx.ir, copied)) == "hl.types.ArrayObj"
                && !value_str.trim_start().starts_with("cast ")
            {
                value_str = format!("cast {value_str}");
            }
        }
    }
    // Erased array into a typed local declaration.
    if let Expr::Local { local: tl } = ctx.ir[target] {
        let tlocal = &ctx.ir[tl];
        let dt = declared_local_type(ctx, tl);
        let typed_array = tlocal.array_elem.is_some()
            || (dt != "Array<Dynamic>" && dt != "Dynamic" && dt.starts_with("Array<"));
        if typed_array {
            value_str = erased_array_into_typed(ctx, &value_str, value);
        }
        // Method value into `Array<Dynamic>` local.
        if matches!(ctx.ir[copied], Expr::Field { .. } | Expr::Local { .. } | Expr::BoundClosure { .. }) {
            let cty = expr_type(ctx.code, &ctx.tt, ctx.ir, copied);
            if matches!(ctx.ty(cty), Type::Fun(_) | Type::Method(_))
                && dt.contains("Array<Dynamic>")
            {
                let plain = value_str.trim();
                if plain.chars().all(|c| c.is_alphanumeric() || c == '_' || c == '.') {
                    value_str = format!("cast {value_str}");
                }
            }
        }
        // Map `get` into a differently-declared local.
        if matches!(ctx.ir[copied], Expr::Call { .. }) && is_map_read(ctx, copied) {
            let is_typed_map = dt.starts_with("haxe.ds.")
                && dt.contains("Map<")
                && !dt.ends_with("Dynamic>");
            if is_typed_map {
                let plain = value_str.trim();
                if !plain.starts_with("cast ") && !plain.starts_with("(cast ") {
                    value_str = format!("cast {value_str}");
                }
            }
        }
    }
    // `NativeArray<{..}>` element stores need a cast when the stored type
    // differs from the element structure.
    if let Expr::ArrayAccess { array, .. } = &ctx.ir[target] {
        if let Expr::Local { local: al } = &ctx.ir[*array] {
            let dt = declared_local_type(ctx, *al);
            if dt.starts_with("hl.NativeArray<{") && dt.ends_with("}>") {
                let elem = &dt["hl.NativeArray<".len()..dt.len() - 1];
                let stored_ty = match &ctx.ir[copied] {
                    Expr::Local { local: sl } => {
                        let s = declared_local_type(ctx, *sl);
                        if s.is_empty() {
                            typeargs::haxe_annotation(ctx.code, expr_type(ctx.code, &ctx.tt, ctx.ir, copied))
                        } else {
                            s.to_string()
                        }
                    }
                    _ => typeargs::haxe_annotation(ctx.code, expr_type(ctx.code, &ctx.tt, ctx.ir, copied)),
                };
                let plain = value_str.trim();
                if stored_ty != elem && !plain.starts_with("cast ") && !plain.starts_with("(cast ") {
                    value_str = format!("cast {value_str}");
                }
            }
        }
    }

    // -- privateAccess ----------------------------------------------------
    let mut access = "";
    {
        let u = target_text.trim();
        if u.starts_with("(@:privateAccess ") && u.ends_with(')') {
            access = "@:privateAccess ";
            target_text = u["(@:privateAccess ".len()..u.len() - 1].to_string();
        } else if let Expr::Field { name: fname, target: ft, .. } = &ctx.ir[target] {
            let tn = expr_type(ctx.code, &ctx.tt, ctx.ir, *ft);
            let owner = type_name(ctx, tn);
            if (fname.as_ref() == "length" && owner == "String")
                || (fname.as_ref() == "host" && owner == "sys.net.Host")
                || (fname.as_ref() == "ip" && owner == "sys.net.Host")
            {
                access = "@:privateAccess ";
            }
        }
    }
    let value_plain = value_str.trim().to_string();

    // `x++`/`x--` and `x op= y` folds (crashlink's Assign branch).
    if let Expr::Arithmetic {
        op,
        left,
        right,
        step,
    } = ctx.ir[value]
    {
        if expr_eq_target(ctx, left, target) {
            if step
                && matches!(ctx.ir[right], Expr::Const { value: Const::Int(1) })
                && matches!(op, ArithOp::Add | ArithOp::Sub)
            {
                let sym = if op == ArithOp::Add { "++" } else { "--" };
                out.line(&format!("{access}{target_text}{sym};"));
                return;
            }
            let compound = match op {
                ArithOp::Add => Some("+="),
                ArithOp::Sub => Some("-="),
                ArithOp::Mul => Some("*="),
                ArithOp::And => Some("&="),
                ArithOp::Or => Some("|="),
                ArithOp::Xor => Some("^="),
                ArithOp::Shl => Some("<<="),
                ArithOp::SShr => Some(">>="),
                ArithOp::UShr => Some(">>>="),
                // SDiv/SMod/UDiv/UMod excluded: Haxe `/`/`%` differ from HL's.
                _ => None,
            };
            if let Some(sym) = compound {
                if !matches!(op, ArithOp::SDiv | ArithOp::SMod | ArithOp::UDiv | ArithOp::UMod) {
                    let mut r = Out::new();
                    render_expr(ctx, right, &mut r);
                    out.line(&format!("{access}{target_text} {sym} {};", r.buf));
                    return;
                }
            }
        }
    }

    if value_plain == target_text.trim() {
        return; // `x = x`: nothing to say
    }
    out.line(&format!("{access}{target_text} = {value_str};"));
}

/// Render a block's statements into `out`. Nested [`Stmt::Block`] children
/// are flattened into the parent (crashlink's `_gen` splices `IRBlock`
/// contents rather than emitting braces); a `Block` reached any other way
/// still renders its own `{ ... }` via [`render_stmt`].
pub(crate) fn render_block(ctx: &Ctx, block: StmtId, out: &mut Out) {
    for &s in ctx.ir.block(block).to_vec().iter() {
        match ctx.ir[s] {
            Stmt::Block(_) => render_block(ctx, s, out),
            _ => {
                render_stmt(ctx, s, out);
                subs_step(ctx, s);
            }
        }
    }
}

/// The enum type a `switch` dispatches on, when the scrutinee (or an
/// `EnumIndex`'s operand) resolves to [`Type::Enum`].
fn switch_enum_ty(ctx: &Ctx, value: ExprId) -> Option<RefType> {
    let cand = match &ctx.ir[value] {
        Expr::EnumIndex { value: inner } => *inner,
        _ => value,
    };
    let t = match &ctx.ir[cand] {
        Expr::Local { local } => ctx.ir[*local].ty,
        _ => expr_type(ctx.code, &ctx.tt, ctx.ir, cand),
    };
    match ctx.ty(t) {
        Type::Enum { .. } => Some(t),
        _ => None,
    }
}

/// `EnumName.Constructor` for enum switch labels and patterns — qualified
/// like [`Expr::EnumConstruct`]'s rendering, since the enum usually lives in
/// another module. Anonymous capture contexts (`name` index 0) and nameless
/// constructors spell as `Ctx`, matching crashlink.
fn enum_construct_name(ctx: &Ctx, enum_ty: RefType, index: usize) -> String {
    if let Type::Enum {
        name,
        constructs,
        ..
    } = ctx.ty(enum_ty)
    {
        let en_raw = str_of(ctx.code, *name);
        // destaticify: strip a leading `$` on the last path segment.
        let en = en_raw
            .rsplit_once('.')
            .map(|(p, last)| {
                let last = last.strip_prefix('$').unwrap_or(last);
                format!("{p}.{last}")
            })
            .unwrap_or_else(|| en_raw.strip_prefix('$').unwrap_or(en_raw).to_string());
        let anon = en_raw.is_empty() || en_raw == "<none>";
        let cn_raw = constructs
            .get(index)
            .map(|c| str_of(ctx.code, c.name))
            .unwrap_or("");
        // crashlink: an anonymous enum's nameless constructor is `Ctx`; a
        // named constructor keeps its name.
        let cn = if anon && (cn_raw.is_empty() || cn_raw == "<none>") {
            "Ctx".to_string()
        } else if cn_raw.is_empty() || cn_raw == "<none>" {
            format!("C{index}")
        } else {
            cn_raw.to_string()
        };
        if anon {
            cn
        } else {
            format!("{en}.{cn}")
        }
    } else {
        format!("C{index}")
    }
}

/// Render a proven [`EnumPattern`] as a case label (`Ctor(a, _, B(x))`).
fn enum_pattern_text(ctx: &Ctx, pattern: &EnumPattern) -> String {
    let name = enum_construct_name(ctx, pattern.enum_ty, pattern.constructor_index as usize);
    let Type::Enum { constructs, .. } = ctx.ty(pattern.enum_ty) else {
        return name;
    };
    let arity = constructs
        .get(pattern.constructor_index as usize)
        .map_or(0, |c| c.params.len());
    let mut params = Vec::with_capacity(arity);
    for i in 0..arity {
        // A `Dynamic` payload slot lets a whole-number float print as an Int.
        let is_dyn = constructs
            .get(pattern.constructor_index as usize)
            .and_then(|c| c.params.get(i))
            .is_some_and(|t| matches!(ctx.ty(*t), Type::Dyn));
        match pattern.slot(i as u32) {
            Some(EnumPatternSlot::Local(l)) => params.push(local_name(ctx, *l)),
            Some(EnumPatternSlot::Literal(c)) => params.push(pattern_literal(ctx, c, is_dyn)),
            Some(EnumPatternSlot::Pattern(p)) => params.push(enum_pattern_text(ctx, p)),
            None => params.push("_".into()),
        }
    }
    if params.is_empty() {
        name
    } else {
        format!("{name}({})", params.join(", "))
    }
}

/// A literal inside an enum pattern: whole-number floats against a `Dynamic`
/// payload print as Ints (crashlink strips the `.0`).
fn pattern_literal(ctx: &Ctx, c: &Const, is_dyn_param: bool) -> String {
    if is_dyn_param {
        if let Const::Float(f) = c {
            if f.fract() == 0.0 && f.is_finite() && f.abs() < 9.0e15 {
                return format!("{f:.1}");
            }
        }
    }
    const_text(ctx, c)
}

/// The [`EnumPattern`] proven for case key `key`, if any.
fn pattern_for<'a>(enum_patterns: &'a [(Const, EnumPattern)], key: &Const) -> Option<&'a EnumPattern> {
    enum_patterns.iter().find(|(k, _)| k == key).map(|(_, p)| p)
}

/// Whether the cases of an enum switch cover every constructor — crashlink's
/// `_switch_is_exhaustive`. Non-enum switches are never "exhaustive" here.
fn switch_is_exhaustive(
    ctx: &Ctx,
    enum_ty: Option<RefType>,
    cases: &[(Const, StmtId)],
    case_aliases: &[Vec<Const>],
    enum_patterns: &[(Const, EnumPattern)],
) -> bool {
    let Some(t) = enum_ty else { return false };
    let Type::Enum { constructs, .. } = ctx.ty(t) else {
        return false;
    };
    let n = constructs.len();
    if n == 0 {
        return true;
    }
    let mut covered = vec![false; n];
    let mark = |key: &Const, covered: &mut Vec<bool>| {
        match key {
            Const::Int(i) => {
                if *i >= 0 && (*i as usize) < n {
                    covered[*i as usize] = true;
                }
            }
            Const::Str(s) => {
                let name = str_of(ctx.code, *s);
                if let Some(i) = constructs
                    .iter()
                    .position(|c| str_of(ctx.code, c.name) == name)
                {
                    covered[i] = true;
                }
            }
            _ => {}
        }
    };
    for (key, _) in cases {
        mark(key, &mut covered);
    }
    for aliases in case_aliases {
        for k in aliases {
            mark(k, &mut covered);
        }
    }
    // A proven pattern covers its constructor too.
    for (_, p) in enum_patterns {
        let i = p.constructor_index as usize;
        if i < n {
            covered[i] = true;
        }
    }
    covered.iter().all(|&c| c)
}

/// A switch case label: the proven enum pattern when present, an enum
/// constructor name for int/str keys on enum switches, else the literal.
fn case_label(ctx: &Ctx, key: &Const, enum_ty: Option<RefType>, patterns: &[(Const, EnumPattern)]) -> String {
    if let Some(p) = pattern_for(patterns, key) {
        return enum_pattern_text(ctx, p);
    }
    if let Some(t) = enum_ty {
        if let Type::Enum { constructs, .. } = ctx.ty(t) {
            // Int index into the constructor table.
            if let Const::Int(i) = key {
                if *i >= 0 && (*i as usize) < constructs.len() {
                    return enum_construct_name(ctx, t, *i as usize);
                }
            }
            // A string naming a constructor.
            if let Const::Str(s) = key {
                let name = str_of(ctx.code, *s);
                if let Some(i) = constructs
                    .iter()
                    .position(|c| str_of(ctx.code, c.name) == name)
                {
                    return enum_construct_name(ctx, t, i);
                }
            }
        }
    }
    const_text(ctx, key)
}

/// Render a [`Const`] case key (crashlink's `case_key`): ints bare, strings
/// quoted, everything else through its literal spelling.
fn const_text(ctx: &Ctx, key: &Const) -> String {
    match key {
        Const::Int(i) => i.to_string(),
        Const::Float(f) => float_lit(*f),
        Const::Bool(b) => b.to_string(),
        Const::Str(s) => format!("\"{}\"", escape_str(str_of(ctx.code, *s))),
        Const::GlobalStr(s) => format!("\"{}\"", escape_str(s)),
        Const::Null => "null".into(),
        Const::Fun(f) => {
            let n = f.name(ctx.code);
            if n.is_empty() { "null".into() } else { n.to_string() }
        }
        Const::GlobalObj(g) => format!("global{}", g.0),
        Const::Type(t, _) => type_name(ctx, *t),
        Const::Bytes(_) => "0".into(),
    }
}

/// Write a closing `}` line, with an optional trailing `// comment` —
/// crashlink appends `stmt.comment` to the statement's last line.
fn close_line(out: &mut Out, comment: &Option<Box<str>>) {
    match comment {
        Some(c) if !c.is_empty() => out.line(&format!("}} // {c}")),
        _ => out.line("}"),
    }
}

/// crashlink `_null_guarded_copy`: returns (target, source) when the
/// conditional is `v = x == null ? null : x`-shaped.
fn null_guarded_copy(ctx: &Ctx, cond: ExprId, then_blk: StmtId, else_blk: StmtId) -> Option<(ExprId, ExprId)> {
    let Expr::Bool {
        op,
        left: Some(l),
        right: None,
        ..
    } = ctx.ir[cond]
    else {
        return None;
    };
    if !matches!(op, BoolOp::IsNull | BoolOp::IsNotNull) {
        return None;
    }
    let Expr::Local { local: cond_local } = ctx.ir[l] else {
        return None;
    };
    let (null_blk, copy_blk) = if op == BoolOp::IsNull {
        (then_blk, else_blk)
    } else {
        (else_blk, then_blk)
    };
    let null_stmts = ctx.ir.block(null_blk).to_vec();
    let copy_stmts = ctx.ir.block(copy_blk).to_vec();
    let [nulled] = null_stmts.as_slice() else { return None };
    let [copied] = copy_stmts.as_slice() else { return None };
    let (Stmt::Assign { target: nt, value: nv }, Stmt::Assign { target: ct, value: cv }) =
        (&ctx.ir[*nulled], &ctx.ir[*copied])
    else {
        return None;
    };
    if nt != ct {
        return None;
    }
    if !matches!(ctx.ir[*nv], Expr::Const { value: Const::Null }) {
        return None;
    }
    if !matches!(ctx.ir[*cv], Expr::BoundClosure { .. }) {
        return None;
    }
    // The bound closure must render as just the local's name.
    let mut tmp = Out::new();
    render_expr(ctx, *cv, &mut tmp);
    let lname = ctx.ir[cond_local].name.as_ref();
    if tmp.buf.trim() != ident(lname) {
        return None;
    }
    // `v = <local expr>`: the source is the condition's local read.
    Some((*ct, l))
}

thread_local! {
    static DEAD_PURE: RefCell<HashSet<LocalId>> = RefCell::new(HashSet::new());
}

/// Whether `target` is a dead pure temporary (never read, every write
/// pure) — its assign renders nothing. Computed once per function.
fn dead_pure_target(ctx: &Ctx, target: ExprId) -> bool {
    if let Expr::Local { local } = ctx.ir[target] {
        DEAD_PURE.with(|d| {
            let mut set = d.borrow_mut();
            if set.is_empty() {
                *set = dead_pure_temps(ctx);
            }
            set.contains(&local)
        })
    } else {
        false
    }
}

/// Render one statement (a [`StmtId`] into the [`Stmt`] arena).
pub(crate) fn render_stmt(ctx: &Ctx, s: StmtId, out: &mut Out) {
    match &ctx.ir[s] {
        Stmt::Block(_) => {
            // Flattened by render_block; a direct hit renders the same way.
            render_block(ctx, s, out);
        }
        Stmt::Assign { target, value } => {
            // Dead pure temporaries are never assigned either (crashlink
            // `_dead_pure_temps` skips their statements entirely).
            if !dead_pure_target(ctx, *target) {
                render_assign(ctx, *target, *value, out);
            }
        }
        Stmt::Expr { expr } => {
            let mut tmp = Out::new();
            render_expr(ctx, *expr, &mut tmp);
            let text = tmp.buf;
            if text.is_empty() {
                return;
            }
            // Comment-only expressions (`/* unlifted op */`) get no `;`.
            if text.starts_with("/*") && text.ends_with("*/") {
                out.line(&text);
            } else {
                out.line(&format!("{text};"));
            }
        }
        Stmt::Conditional {
            cond,
            then_blk,
            else_blk,
        } => {
            if let Some((t, v)) = null_guarded_copy(ctx, *cond, *then_blk, *else_blk) {
                render_assign(ctx, t, v, out);
            } else {
                render_cond(ctx, *cond, *then_blk, *else_blk, out);
            }
        }
        Stmt::While { cond, body, comment } => {
            // do-while recovery: `while (true) { ...; if (c) break; }`.
            let mut rendered_do = false;
            if matches!(ctx.ir[*cond], Expr::Bool { op: BoolOp::True, .. }) {
                if let Some((tail_cond, body_end)) = do_while_tail(ctx, *body) {
                    // An earlier `continue` would skip the tail test in a
                    // do-while; only fold when none exists before it.
                    let body_stmts = ctx.ir.block(*body);
                    let safe = !body_stmts[..body_end]
                        .iter()
                        .any(|&s| stmt_contains_continue(ctx.ir, s));
                    if safe {
                        out.line("do {");
                        out.indent();
                        for &s in &body_stmts[..body_end] {
                            render_stmt(ctx, s, out);
                        }
                        out.dedent();
                        out.line(&format!("}} while ({tail_cond});"));
                        rendered_do = true;
                    }
                }
            }
            if !rendered_do {
                out.raw("while (");
                render_expr(ctx, *cond, out);
                out.raw(") {\n");
                out.indent();
                render_block(ctx, *body, out);
                out.dedent();
                close_line(out, comment);
            } else if let Some(c) = comment {
                out.line(&format!("// {c}"));
            }
        }
        Stmt::PrimitiveLoop { cond, body } => render_primitive_loop(ctx, *cond, *body, out),
        Stmt::ForEach {
            elem,
            array,
            body,
            comment,
        } => {
            // crashlink ForEach refinements (render.py ~L3210-3400):
            // * erased/dynamic array sources are cast to `Array<Elem>`;
            // * array-literal sources bind a `<elem>_src` temp (rerolled
            //   loops — an all-consecutive-Int literal — iterate directly);
            // * reads through a Dynamic source mark names for downstream.
            let e = local_name(ctx, *elem);
            // Strip casts to find the source kind.
            let mut src = *array;
            while let Expr::Cast { expr, .. } = ctx.ir[src] {
                src = expr;
            }
            // Element annotation evidence: the source local's declared
            // `Array<T>` element or its `array_elem` recovery.
            let src_elem_ann = |l: LocalId| -> Option<String> {
                let local = &ctx.ir[l];
                if let Some(e) = local.array_elem {
                    let a = typeargs::haxe_annotation(ctx.code, e);
                    if a != "Dynamic" {
                        return Some(a);
                    }
                }
                let dt = declared_local_type(ctx, l);
                dt.strip_prefix("Array<")
                    .and_then(|r| r.strip_suffix('>'))
                    .filter(|inner| *inner != "Dynamic")
                    .map(|s| s.to_string())
            };
            let array_text: String;
            match &ctx.ir[src] {
                Expr::Local { local: sl } => {
                    let local = &ctx.ir[*sl];
                    let sname = type_name(ctx, local.ty);
                    let erased = sname == "hl.types.ArrayObj"
                        || sname == "hl.types.ArrayDyn"
                        || sname == "hl.types.ArrayBase"
                        || sname == "Dynamic"
                        || matches!(ctx.ty(local.ty), Type::Dyn | Type::DynObj);
                    let mut a = Out::new();
                    render_expr(ctx, *array, &mut a);
                    if erased {
                        // `(cast arr : Array<T>)` where T is the recovered
                        // element; an unknown element stays `Array<Dynamic>`.
                        let elem = src_elem_ann(*sl).unwrap_or_else(|| "Dynamic".into());
                        if elem != "Dynamic" {
                            a.buf = format!("(cast {} : Array<{elem}>)", a.buf);
                        }
                    }
                    array_text = a.buf;
                }
                Expr::ArrayLiteral { elements, .. } => {
                    // Rerolled loops iterate `[c0..cn]` directly; anything
                    // else binds `elem_src` so the literal evaluates once.
                    let rerolled = !elements.is_empty()
                        && elements.iter().all(|&e| matches!(ctx.ir[e], Expr::Const { value: Const::Int(_) }))
                        && {
                            let vals: Vec<i32> = elements
                                .iter()
                                .map(|&e| match ctx.ir[e] {
                                    Expr::Const { value: Const::Int(v) } => v,
                                    _ => 0,
                                })
                                .collect();
                            vals.windows(2).all(|w| w[1] == w[0] + 1)
                        };
                    if rerolled {
                        let mut a = Out::new();
                        render_expr(ctx, *array, &mut a);
                        array_text = a.buf;
                    } else {
                        let src_name = format!("{}_src", e);
                        let mut lit = Out::new();
                        render_expr(ctx, *array, &mut lit);
                        out.line(&format!("var {src_name} = {};", lit.buf));
                        array_text = src_name;
                    }
                }
                _ => {
                    let mut a = Out::new();
                    render_expr(ctx, *array, &mut a);
                    array_text = a.buf;
                }
            }
            out.line(&format!("for ({e} in {array_text}) {{"));
            out.indent();
            render_block(ctx, *body, out);
            out.dedent();
            close_line(out, comment);
        }
        Stmt::IntRange {
            elem,
            start,
            end,
            body,
            comment,
        } => {
            let e = local_name(ctx, *elem);
            let mut s = Out::new();
            render_expr(ctx, *start, &mut s);
            let mut en = Out::new();
            render_expr(ctx, *end, &mut en);
            out.line(&format!("for ({e} in {}...{}) {{", s.buf, en.buf));
            out.indent();
            render_block(ctx, *body, out);
            out.dedent();
            close_line(out, comment);
        }
        Stmt::Break => out.line("break;"),
        Stmt::Continue { .. } => out.line("continue;"),
        Stmt::Return { value } => match value {
            Some(v) => {
                let ty = expr_type(ctx.code, &ctx.tt, ctx.ir, *v);
                if matches!(ctx.ty(ty), Type::Void) {
                    out.line("return;");
                } else {
                    let mut tmp = Out::new();
                    render_expr(ctx, *v, &mut tmp);
                    out.line(&format!("return {};", tmp.buf));
                }
            }
            None => out.line("return;"),
        },
        Stmt::Throw { value } => {
            let mut tmp = Out::new();
            render_expr(ctx, *value, &mut tmp);
            out.line(&format!("throw {};", tmp.buf));
        }
        Stmt::Trace {
            msg,
            pos,
            extra_args,
        } => {
            let mut args = Vec::with_capacity(extra_args.len() + 1);
            let mut m = Out::new();
            render_expr(ctx, *msg, &mut m);
            args.push(m.buf);
            for &a in extra_args {
                let mut t = Out::new();
                render_expr(ctx, a, &mut t);
                args.push(t.buf);
            }
            let pos_str = pos
                .iter()
                .map(|(k, v)| {
                    let vs = match v {
                        PosValue::Str(s) => format!("\"{}\"", escape_str(s)),
                        PosValue::Int(i) => i.to_string(),
                    };
                    format!("{}: {vs}", k.as_str())
                })
                .collect::<Vec<_>>()
                .join(", ");
            out.line(&format!("trace({}); // {{ {pos_str} }}", args.join(", ")));
        }
        Stmt::TryCatch {
            try_blk,
            catch_local,
            catch_blk,
            explicit_catch_type: _,
            extra_catches,
        } => {
            out.line("try {");
            out.indent();
            render_block(ctx, *try_blk, out);
            out.dedent();
            // crashlink always writes the type: an untyped `catch (e)` is
            // `haxe.Exception` since Haxe 4.1, not Dynamic.
            let (cname, cty) = match catch_local {
                Some(l) => {
                    let ty = ctx.ir[*l].ty;
                    let n = &ctx.ir[*l].name;
                    let n = if n.is_empty() { "e".into() } else { local_name(ctx, *l) };
                    (n, type_name(ctx, ty))
                }
                None => ("e".to_string(), "Dynamic".to_string()),
            };
            out.line(&format!("}} catch ({cname}:{cty}) {{"));
            out.indent();
            render_block(ctx, *catch_blk, out);
            out.dedent();
            for (l, blk) in extra_catches {
                let ty = ctx.ir[*l].ty;
                out.line(&format!(
                    "}} catch ({}:{}) {{",
                    local_name(ctx, *l),
                    type_name(ctx, ty)
                ));
                out.indent();
                render_block(ctx, *blk, out);
                out.dedent();
            }
            out.line("}");
        }
        Stmt::Switch {
            value,
            cases,
            default,
            case_aliases,
            enum_patterns,
        } => {
            let mut v = Out::new();
            render_expr(ctx, *value, &mut v);
            out.line(&format!("switch ({}) {{", v.buf));
            out.indent();
            let enum_ty = switch_enum_ty(ctx, *value);
            for (i, (key, blk)) in cases.iter().enumerate() {
                let mut keys = vec![case_label(ctx, key, enum_ty, enum_patterns)];
                if let Some(extra) = case_aliases.get(i) {
                    keys.extend(
                        extra
                            .iter()
                            .map(|k| case_label(ctx, k, enum_ty, enum_patterns)),
                    );
                }
                out.line(&format!("case {}:", keys.join(", ")));
                out.indent();
                render_block(ctx, *blk, out);
                out.dedent();
            }
            let d = ctx.ir.block(*default);
            // An empty default still prints for a non-exhaustive enum switch:
            // Haxe rejects the switch without it (crashlink's rule).
            let need_default = !d.is_empty()
                || cases.is_empty()
                || (enum_ty.is_some()
                    && !switch_is_exhaustive(ctx, enum_ty, cases, case_aliases, enum_patterns));
            if need_default {
                out.line("default:");
                out.indent();
                render_block(ctx, *default, out);
                out.dedent();
            }
            out.dedent();
            out.line("}");
        }
        Stmt::RefSet { reference, value } => {
            let mut r = Out::new();
            render_expr(ctx, *reference, &mut r);
            let mut v = Out::new();
            render_expr(ctx, *value, &mut v);
            out.line(&format!("{}.set({});", r.buf, v.buf));
        }
        Stmt::NativeStub { native } => {
            // The qualified name of the function this stub stands for
            // (crashlink's `full_func_name`), else the native's own name.
            let fname = crate::opt::util::full_func_name(ctx.code, ctx.func.findex);
            let text = if !fname.is_empty() && fname != "<none>" {
                fname
            } else {
                let n = native.name(ctx.code);
                if n.is_empty() { "?".into() } else { n.to_string() }
            };
            out.line(&format!("// native stub: {text}"));
        }
        Stmt::Unlifted { op_index, .. } => {
            let text = match ctx.func.ops.get(*op_index as usize) {
                Some(op) => format!(
                    "// UNLIFTED OPCODE {}: {} {}",
                    op_index,
                    op.name(),
                    op.display(ctx.code, ctx.func, *op_index as i32, 0)
                ),
                None => format!("// UNLIFTED OPCODE {op_index}"),
            };
            out.line(&text);
        }
    }
}

// ---------------------------------------------------------------------------
// Signature helpers (crashlink pseudo/hierarchy.py ports, scoped to what the
// signature renderer needs)
// ---------------------------------------------------------------------------

/// The `Obj` a function is a member of: `func.parent` resolved, instance
/// half preferred (`TypeObj::get_static_type` gives the `$` half; the
/// parent ref itself is the type the method belongs to).
fn containing_obj<'a>(code: &'a hlbc::Bytecode, func: &'a hlbc::types::Function) -> Option<&'a hlbc::types::TypeObj> {
    let parent = func.parent?;
    match code.types.get(parent.0) {
        Some(Type::Obj(o) | Type::Struct(o)) => {
            let n = o.name(code).to_string();
            // crashlink's `containing.dynamic` is the instance half; the `$`
            // static half has no dynamic methods to speak of.
            let last = n.rsplit('.').next().unwrap_or(n.as_str());
            if last.starts_with('$') {
                None
            } else {
                Some(o)
            }
        }
        _ => None,
    }
}

/// crashlink `_ancestors`: `obj`'s super class chain (Obj halves only).
fn obj_ancestors<'a>(code: &'a hlbc::Bytecode, obj: &'a hlbc::types::TypeObj) -> Vec<&'a hlbc::types::TypeObj> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let mut cur = obj.super_.and_then(|s| code.types.get(s.0)).and_then(|t| match t {
        Type::Obj(o) | Type::Struct(o) => Some(o),
        _ => None,
    });
    while let Some(o) = cur {
        if !seen.insert(o as *const _ as usize) {
            break;
        }
        out.push(o);
        cur = o.super_.and_then(|s| code.types.get(s.0)).and_then(|t| match t {
            Type::Obj(p) | Type::Struct(p) => Some(p),
            _ => None,
        });
    }
    out
}

/// crashlink `_declared_methods`: proto names plus (non-static) binding
/// field names.
fn declared_methods(code: &hlbc::Bytecode, obj: &hlbc::types::TypeObj) -> HashSet<String> {
    let mut names: HashSet<String> = obj
        .protos
        .iter()
        .map(|p| code.get(p.name).to_string())
        .collect();
    // `obj.is_static` in crashlink is the `$` half; a TypeObj reached through
    // `parent`/super chain here is the instance half — bindings count.
    for (field, _) in &obj.bindings {
        if let Some(f) = code.types.get(field.0).and_then(|t| match t {
            Type::Ref(inner) => code.types.get(inner.0),
            _ => None,
        }) {
            let _ = f;
        }
        // Field names resolve through the type's field table; simpler: the
        // field index points into `obj.fields`/`own_fields` of *some* obj —
        // crashlink resolves `binding.field` against the obj. Approximate
        // with the field's name via `ObjField` lookup on this obj first.
        let fname = obj
            .fields
            .get(field.0)
            .or_else(|| obj.own_fields.get(field.0))
            .map(|f| code.get(f.name).to_string());
        if let Some(n) = fname {
            names.insert(n);
        }
    }
    names
}

/// crashlink `_ancestor_declares`.
fn ancestor_declares(code: &hlbc::Bytecode, obj: Option<&hlbc::types::TypeObj>, method_name: &str) -> bool {
    let Some(obj) = obj else { return false };
    obj_ancestors(code, obj)
        .iter()
        .any(|p| declared_methods(code, p).contains(method_name))
}

/// crashlink `_is_dynamic_method`: `func` is the default body of one of
/// `obj`'s `dynamic` methods (a binding whose findex is this function).
fn is_dynamic_method(_code: &hlbc::Bytecode, obj: Option<&hlbc::types::TypeObj>, func: &hlbc::types::Function) -> bool {
    let Some(obj) = obj else { return false };
    obj.bindings.values().any(|&f| f == func.findex)
}

/// crashlink `_method_overrides`.
fn method_overrides(code: &hlbc::Bytecode, obj: Option<&hlbc::types::TypeObj>, method_name: &str) -> bool {
    ancestor_declares(code, obj, method_name)
}

/// crashlink `_erased_parameters` (the common cases): parameter indices an
/// ancestor's same-named method/field declares `Dyn`, plus parameters of
/// implemented interfaces whose member signature erases them. Returns
/// (erased indices, narrowed index->type).
fn erased_parameters(
    ctx: &Ctx,
    obj: Option<&hlbc::types::TypeObj>,
    method_name: &str,
) -> (HashSet<usize>, HashMap<usize, String>) {
    let code = ctx.code;
    let mut erased: HashSet<usize> = HashSet::new();
    let narrowed: HashMap<usize, String> = HashMap::new();
    let Some(obj) = obj else { return (erased, narrowed) };
    for parent in obj_ancestors(code, obj) {
        // Protos (methods) with this name: Fun args after the receiver.
        for proto in &parent.protos {
            if code.get(proto.name) != method_name {
                continue;
            }
            let Some(f) = proto.findex.as_fn(code) else { continue };
            let Some(sig) = f.t.as_fun(code) else { continue };
            for (i, arg) in sig.args.iter().enumerate().skip(1) {
                if matches!(code.types[arg.0], Type::Dyn) {
                    erased.insert(i);
                }
            }
        }
        // Fields with this name: Fun args (no receiver skip).
        for field in &parent.fields {
            if code.get(field.name) != method_name {
                continue;
            }
            if let Type::Fun(f) | Type::Method(f) = &code.types[field.t.0] {
                for (i, arg) in f.args.iter().enumerate() {
                    if matches!(code.types[arg.0], Type::Dyn) {
                        erased.insert(i);
                    }
                }
            }
        }
    }
    // Implemented interfaces: members of the interface's virtual type whose
    // signature erases a parameter.
    for itf in crate::recovery::interface_impls(code, obj) {
        {
            let virtual_ti = ctx.recovery().interfaces[itf].virtual_ti;
            if let Type::Virtual { fields } = &code.types[virtual_ti] {
                for member in fields {
                    if code.get(member.name) != method_name {
                        continue;
                    }
                    if let Type::Fun(f) | Type::Method(f) = &code.types[member.t.0] {
                        for (i, arg) in f.args.iter().enumerate() {
                            if matches!(code.types[arg.0], Type::Dyn) && !narrowed.contains_key(&i) {
                                erased.insert(i);
                            }
                        }
                    }
                }
            }
        }
    }
    let _ = narrowed;
    (erased, narrowed)
}

/// Render a whole function: `function name(args): Ret {`, `var`
/// declarations, the body, `}`. The `static`/`public`/member-name prefix is
/// the caller's concern (class.rs adds it); constructors render as `new`.
pub(crate) fn render_function(ctx: &Ctx, ir: &Ir, out: &mut Out) {
    let code = ctx.code;
    let func = ctx.func;
    let is_ctor = func.name(code) == "__constructor__";
    // `this` is register 0 of an instance member; constructors keep it as a
    // real parameter (`new(this, ...)`), matching the old renderer.
    let skip_this = has_this(ctx) && !is_ctor && func.is_method();

    // The declared-type plan must exist before anything reads
    // `ctx.declared`; `Ctx` arrives immutable, so render through a copy
    // that carries it (crashlink fills `_local_types` in
    // `_generate_function_pseudo_mapped` before `_gen`).
    let mut ctx2 = super::Ctx::new(code, func, ir, ctx.tt);
    ctx2.declared = plan_locals(&ctx2);
    // Signature-level facts (crashlink `_generate_function_pseudo_mapped`).
    // All `ctx.declared` reads below go through `ctx2` directly; the shared
    // `ctx` borrow is only taken once signature planning is done.

    let fname = if is_ctor {
        "new".to_string()
    } else {
        let n = func.name(code);
        if n.is_empty() || n == "<none>" {
            format!("f{}", func.findex.0)
        } else {
            n.to_string()
        }
    };

    // Signature-level facts (crashlink `_generate_function_pseudo_mapped`).
    let obj = containing_obj(code, func);
    let _is_instance = func.is_method() && !is_ctor;
    let method_name = func.name(code).to_string();
    let overrides = !is_ctor && method_overrides(code, obj, &method_name);
    let dynamic_kw = !is_ctor && is_dynamic_method(code, obj, func);
    let inline_kw = !is_ctor && is_inline_template(code, func);
    let (erased_idx, _narrowed) = if is_ctor {
        (HashSet::new(), HashMap::new())
    } else {
        erased_parameters(&ctx2, obj, &method_name)
    };
    // Erased interface-map parameters are declared `Dynamic` too — our
    // `erased_parameters` covers Dyn args; `erased_map_params` additionally
    // marks haxe.ds map-typed ones for the assign-side casts.
    let mut erased_map_params: HashSet<LocalId> = HashSet::new();
    let mut generic_array_params: HashSet<LocalId> = HashSet::new();
    let mut dynamic_names: HashSet<LocalId> = HashSet::new();

    let fun = func.ty(code);
    let mut params = Vec::with_capacity(fun.args.len());
    for (i, &arg_ty) in fun.args.iter().enumerate() {
        if skip_this && i == 0 {
            continue;
        }
        // Parameter names come from the version-0 local of the register,
        // falling back to `argN`.
        let pname = entry_local(ir, i as u32)
            .map(|l| ident(&ir[l].name))
            .unwrap_or_else(|| format!("arg{i}"));
        // Erased parameters get the `?name` optional marker when they have
        // a default (crashlink `param_marker`); default arguments render as
        // `name: T = v`.
        let local = entry_local(ir, i as u32);
        let erased = erased_idx.contains(&i);
        let mut ann = type_name(&ctx2, arg_ty);
        // Refine the parameter's annotation through the declared-type plan
        // and recovered element types, as crashlink does for locals.
        if let Some(l) = local {
            if erased {
                ann = "Dynamic".into();
            }
            if let Some(t) = ctx2.declared.local_types.get(&l) {
                // A parameter declared `Array<Tn>` of a type variable keeps
                // the variable form (generic_array_params); erased map
                // params stay `Map<Dynamic>`.
                if t.starts_with("Array<") && t.contains('T') {
                    generic_array_params.insert(l);
                }
                if t.contains("Map<Dynamic") || t.contains("IMap<Dynamic") {
                    erased_map_params.insert(l);
                }
                ann = t.clone();
            }
            if ann == "Dynamic" {
                dynamic_names.insert(l);
            }
        }
        // `ir.param_elem` refines an erased `Array<Dynamic>` parameter.
        if let Some(Some(elem)) = ir.param_elem.get(i) {
            if ann == "Array<Dynamic>" || ann == "hl.types.ArrayObj" || ann == "hl.types.ArrayDyn" {
                let elem_ann = typeargs::haxe_annotation(code, *elem);
                ann = format!("Array<{elem_ann}>");
            }
        }
        let marker = if erased { "?" } else { "" };
        let mut p = format!("{marker}{pname}: {ann}");
        // Default argument: `ir.default_args` maps the param register to
        // (local, default expr); render ` = v`.
        if let Some((_, default_expr)) = ir.default_args.get(&(i as u32)) {
            let mut d = Out::new();
            render_expr(&ctx2, *default_expr, &mut d);
            p.push_str(" = ");
            p.push_str(&d.buf);
        }
        params.push(p);
    }
    ctx2.declared.erased_params = erased_idx
        .iter()
        .filter_map(|&i| entry_local(ir, i as u32))
        .collect();
    ctx2.declared.erased_map_params = erased_map_params;
    ctx2.declared.generic_array_params = generic_array_params;
    ctx2.declared.dynamic_names = dynamic_names;
    ctx2.declared.free_return = typeargs::return_variable(code, func.findex).is_some()
        && !is_ctor
        && !matches!(ctx2.ty(fun.ret), Type::Void);

    let ctx = &ctx2;

    // `override`/`dynamic`/`inline` precede `function` (crashlink order:
    // access static override inline dynamic — `public` is class.rs's).
    let mut header = String::new();
    if overrides {
        header.push_str("override ");
    }
    if dynamic_kw {
        header.push_str("dynamic ");
    }
    if inline_kw {
        header.push_str("inline ");
    }

    out.raw(&header);
    out.raw("function ");
    out.raw(&ident(&fname));
    out.raw("(");
    out.raw(&params.join(", "));
    out.raw(")");
    // Constructors (`new`) carry no return annotation; `Void` functions omit
    // it as well.
    if !is_ctor && !matches!(ctx.ty(fun.ret), Type::Void) {
        let mut ret_ann = type_name(ctx, fun.ret);
        // Free return variable: a type variable no parameter has — annotate
        // with the variable name so callers can infer it.
        if let Some(t) = return_type_refinement(ctx, fun.ret) {
            ret_ann = t;
        }
        out.raw(": ");
        out.raw(&ret_ann);
    }
    out.line(" {");

    out.indent();
    render_local_decls(ctx, out);
    render_block(ctx, ir.root, out);
    out.dedent();
    out.line("}");
}

/// crashlink `_return_annotation`'s cheap half: when the return type is an
/// erased `Map<Dynamic>`/`Array<..>` the recovered value type refines it.
/// Kept conservative — only `typeargs::refine_map` on the declared name.
fn return_type_refinement(ctx: &Ctx, ret: RefType) -> Option<String> {
    let ann = type_name(ctx, ret);
    if ann.contains("Map<Dynamic") || ann.contains("IMap<Dynamic") {
        let node = typeargs::MapNode::Ret {
            findex: ctx.func.findex.0,
        };
        let v = typeargs::value_type(ctx.code, Some(&node));
        let refined = typeargs::refine_map(&ann, v.as_deref());
        if refined != ann {
            return Some(refined);
        }
    }
    None
}
