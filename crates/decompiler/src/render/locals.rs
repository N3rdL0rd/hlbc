//! Local variable declarations, ported from crashlink's `pseudo/locals.py`
//! `_collect_locals`/`_plan_declarations` and the declaration half of
//! `pseudo/render.py`.
//!
//! The IR gives every SSA-ish value its own [`LocalId`], so unlike crashlink
//! (which merged declarations by *name*) this pass decides per local whether
//! it needs a top-level `var` and groups same-typed locals into merged
//! `var a, b: T;` lines.
//!
//! A local needs a declaration when it is *observable* outside the syntax
//! that binds it:
//!
//! * parameters (`reg` inside `func.ty` args, register 0 being `this` for
//!   instance members) and `this` itself never get one, nor do void
//!   registers and `voidReg` temps;
//! * `for`/`for...in` elements, `catch` bindings and enum-pattern bindings
//!   are declared by their own syntax — unless the same [`LocalId`] is also
//!   assigned in the IR or read outside the binding's scope (register
//!   reuse);
//! * every other local that is read or written anywhere gets a `var`.
//!
//! Writes are [`Stmt::Assign`] / [`Expr::Store`] / [`Expr::PostIncrement`]
//! targets that are `Expr::Local`, plus the implicit bindings above. Reads
//! are every `Expr::Local` reached through an expression position (a write
//! target that is itself `Expr::Local` is not a read — its value expression
//! still reads whatever it mentions).

use std::collections::{HashMap, HashSet};

use hlbc::opcodes::Opcode;
use hlbc::types::Type;
use hlbc::Resolve;

use super::types::type_name;
use super::{Ctx, DeclaredTypes, Out};
use crate::ir::{
    ArithOp, Const, EnumPattern, EnumPatternSlot, Expr, ExprId, Local, LocalFlags, LocalId, Stmt,
    StmtId,
};
use crate::opt::util::{expr_type, full_func_name};
use crate::typeargs;

/// Haxe keywords that can't be used as identifiers (same table the
/// signature renderer uses for parameter names).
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

/// Whether `func`'s register 0 is an implicit `this`: an instance member
/// (a class `protos` or `bindings` entry), a constructor, or a function
/// using `GetThis`/`SetThis` — crashlink's `has_this`.
///
/// `Ctx` carries no [`crate::lift::ImageIndex`], so membership is
/// recovered by scanning the image's object types — the same information
/// `ImageIndex::is_proto`/`is_bound` cache. `stmt`'s signature renderer
/// shares this helper so parameters and declarations agree on `this`.
pub(crate) fn has_this(ctx: &Ctx) -> bool {
    let code = ctx.code;
    if ctx.func.name(code) == "__constructor__" {
        return true;
    }
    let findex = ctx.func.findex.0;
    let is_member = code.types.iter().any(|t| {
        t.get_type_obj().is_some_and(|o| {
            o.protos.iter().any(|p| p.findex.0 == findex)
                || o.bindings.values().any(|f| f.0 == findex)
        })
    });
    is_member
        || ctx
            .func
            .ops
            .iter()
            .any(|op| matches!(op, Opcode::GetThis { .. } | Opcode::SetThis { .. }))
}

/// Read/write/binding facts collected by one IR walk.
#[derive(Default)]
struct Uses {
    /// Total `Expr::Local` reads.
    reads: Vec<u32>,
    /// Reads performed while the local's own binding construct enclosed
    /// the read site.
    bound_reads: Vec<u32>,
    /// Explicit writes (`Assign`/`Store`/`PostIncrement` local targets).
    assigned: Vec<bool>,
    /// Bound by at least one `for`/`catch`/enum-pattern construct.
    bound: Vec<bool>,
}

impl Uses {
    fn new(n: usize) -> Self {
        Uses {
            reads: vec![0; n],
            bound_reads: vec![0; n],
            assigned: vec![false; n],
            bound: vec![false; n],
        }
    }

    #[inline]
    fn read(&mut self, l: LocalId, bound: bool) {
        let i = l.0 as usize;
        self.reads[i] += 1;
        if bound {
            self.bound_reads[i] += 1;
        }
    }

    #[inline]
    fn assign(&mut self, l: LocalId) {
        self.assigned[l.0 as usize] = true;
    }

    #[inline]
    fn bind(&mut self, l: LocalId) {
        self.bound[l.0 as usize] = true;
    }

    /// Reads that happened outside the local's own binding scope.
    #[inline]
    fn read_outside(&self, l: LocalId) -> bool {
        let i = l.0 as usize;
        self.reads[i] > self.bound_reads[i]
    }
}

/// Collect every [`LocalId`] bound by `pattern` slots (recursing into
/// nested patterns).
fn pattern_bindings(pattern: &EnumPattern, out: &mut Vec<LocalId>) {
    for (_, slot) in &pattern.slots {
        match slot {
            EnumPatternSlot::Local(l) => out.push(*l),
            EnumPatternSlot::Pattern(p) => pattern_bindings(p, out),
            EnumPatternSlot::Literal(_) => {}
        }
    }
}

/// Walk the IR rooted at `root`, filling `uses`. `bound` is the stack of
/// [`LocalId`]s whose binding construct encloses the current position;
/// reads inside their scope count as bound reads.
fn scan(ctx: &Ctx, root: StmtId, uses: &mut Uses) {
    scan_stmt(ctx, root, uses, &mut Vec::new());
}

fn scan_stmt(ctx: &Ctx, s: StmtId, uses: &mut Uses, bound: &mut Vec<LocalId>) {
    match &ctx.ir[s] {
        Stmt::Block(list) => {
            for &child in list {
                scan_stmt(ctx, child, uses, bound);
            }
        }
        Stmt::Assign { target, value } => {
            // An `Expr::Local` target is a write; anything else is read
            // (its receiver/index expressions are ordinary reads).
            if let Expr::Local { local } = ctx.ir[*target] {
                uses.assign(local);
            } else {
                scan_expr(ctx, *target, uses, bound);
            }
            scan_expr(ctx, *value, uses, bound);
        }
        Stmt::Conditional {
            cond,
            then_blk,
            else_blk,
        } => {
            scan_expr(ctx, *cond, uses, bound);
            scan_stmt(ctx, *then_blk, uses, bound);
            scan_stmt(ctx, *else_blk, uses, bound);
        }
        Stmt::While { cond, body, .. } => {
            scan_expr(ctx, *cond, uses, bound);
            scan_stmt(ctx, *body, uses, bound);
        }
        Stmt::PrimitiveLoop { cond, body } => {
            scan_stmt(ctx, *cond, uses, bound);
            scan_stmt(ctx, *body, uses, bound);
        }
        Stmt::ForEach {
            elem,
            array,
            body,
            ..
        } => {
            // The array is evaluated before the element binding exists.
            scan_expr(ctx, *array, uses, bound);
            uses.bind(*elem);
            bound.push(*elem);
            scan_stmt(ctx, *body, uses, bound);
            bound.pop();
        }
        Stmt::IntRange {
            elem,
            start,
            end,
            body,
            ..
        } => {
            scan_expr(ctx, *start, uses, bound);
            scan_expr(ctx, *end, uses, bound);
            uses.bind(*elem);
            bound.push(*elem);
            scan_stmt(ctx, *body, uses, bound);
            bound.pop();
        }
        Stmt::Break | Stmt::Continue { .. } => {}
        Stmt::Return { value } => {
            if let Some(v) = value {
                scan_expr(ctx, *v, uses, bound);
            }
        }
        Stmt::Throw { value } => scan_expr(ctx, *value, uses, bound),
        Stmt::Trace {
            msg,
            extra_args, ..
        } => {
            scan_expr(ctx, *msg, uses, bound);
            for &a in extra_args {
                scan_expr(ctx, a, uses, bound);
            }
        }
        Stmt::TryCatch {
            try_blk,
            catch_local,
            catch_blk,
            extra_catches,
            ..
        } => {
            scan_stmt(ctx, *try_blk, uses, bound);
            // Each catch binding scopes only its own handler block — the
            // handlers are sibling scopes, not nested.
            if let Some(l) = catch_local {
                uses.bind(*l);
                bound.push(*l);
                scan_stmt(ctx, *catch_blk, uses, bound);
                bound.pop();
            } else {
                scan_stmt(ctx, *catch_blk, uses, bound);
            }
            for (l, blk) in extra_catches {
                uses.bind(*l);
                bound.push(*l);
                scan_stmt(ctx, *blk, uses, bound);
                bound.pop();
            }
        }
        Stmt::Switch {
            value,
            cases,
            default,
            case_aliases,
            enum_patterns,
            ..
        } => {
            scan_expr(ctx, *value, uses, bound);
            for (i, (key, blk)) in cases.iter().enumerate() {
                // A pattern binds inside the body of every key that owns
                // it: the case key itself plus its aliases (which share
                // this body).
                let mut locals = Vec::new();
                for k in std::iter::once(key).chain(case_aliases.get(i).into_iter().flatten()) {
                    if let Some((_, pattern)) = enum_patterns.iter().find(|(pk, _)| pk == k) {
                        pattern_bindings(pattern, &mut locals);
                    }
                }
                let pushed = locals.len();
                for l in locals {
                    uses.bind(l);
                    bound.push(l);
                }
                scan_stmt(ctx, *blk, uses, bound);
                for _ in 0..pushed {
                    bound.pop();
                }
            }
            scan_stmt(ctx, *default, uses, bound);
        }
        Stmt::RefSet { reference, value } => {
            scan_expr(ctx, *reference, uses, bound);
            scan_expr(ctx, *value, uses, bound);
        }
        Stmt::NativeStub { .. } | Stmt::Unlifted { .. } => {}
        Stmt::Expr { expr } => scan_expr(ctx, *expr, uses, bound),
    }
}

/// Read-side walk of an expression. `bound` lists the enclosing binding
/// constructs; a [`LocalId`] read while one of them encloses the read
/// counts as a bound read.
fn scan_expr(ctx: &Ctx, e: ExprId, uses: &mut Uses, bound: &mut Vec<LocalId>) {
    match &ctx.ir[e] {
        Expr::Local { local } => {
            uses.read(*local, bound.contains(local));
        }
        Expr::Arithmetic { left, right, .. } => {
            scan_expr(ctx, *left, uses, bound);
            scan_expr(ctx, *right, uses, bound);
        }
        Expr::Bool { op: _, left, right } => {
            // Unary forms carry no operands.
            for e in [*left, *right].into_iter().flatten() {
                scan_expr(ctx, e, uses, bound);
            }
        }
        Expr::Neg { expr }
        | Expr::Not { expr }
        | Expr::TypeOf { expr, .. }
        | Expr::TypeKind { expr, .. }
        | Expr::Cast { expr, .. }
        | Expr::StringConvert { value: expr }
        | Expr::EnumIndex { value: expr }
        | Expr::RefGet { reference: expr }
        | Expr::Ref { target: expr }
        | Expr::RefNew { target: expr } => scan_expr(ctx, *expr, uses, bound),
        Expr::ClassCast { value, class_ref } | Expr::Downcast { value, class_ref } => {
            scan_expr(ctx, *value, uses, bound);
            scan_expr(ctx, *class_ref, uses, bound);
        }
        Expr::Const { .. } | Expr::Unlifted { .. } | Expr::NativeMapNew { .. } => {}
        Expr::Store { target, value } => {
            // A local target is a write; anything else reads its parts.
            if let Expr::Local { local } = ctx.ir[*target] {
                uses.assign(local);
            } else {
                scan_expr(ctx, *target, uses, bound);
            }
            scan_expr(ctx, *value, uses, bound);
        }
        Expr::PostIncrement { target, .. } => {
            // `x++` reads and writes its target.
            if let Expr::Local { local } = ctx.ir[*target] {
                uses.assign(local);
                uses.read(local, bound.contains(&local));
            } else {
                scan_expr(ctx, *target, uses, bound);
            }
        }
        Expr::Call {
            target, args, ..
        } => {
            if let Some(t) = target {
                scan_expr(ctx, *t, uses, bound);
            }
            for &a in args {
                scan_expr(ctx, a, uses, bound);
            }
        }
        Expr::PrimitiveJump {
            left, right, cond, ..
        } => {
            for e in [*left, *right, *cond].into_iter().flatten() {
                scan_expr(ctx, e, uses, bound);
            }
        }
        Expr::Field { target, .. } => scan_expr(ctx, *target, uses, bound),
        Expr::BoundClosure { obj, .. } => scan_expr(ctx, *obj, uses, bound),
        Expr::New { args, .. } | Expr::EnumConstruct { args, .. } | Expr::InlineCall { args, .. } => {
            for &a in args {
                scan_expr(ctx, a, uses, bound);
            }
        }
        Expr::NativeArrayNew { size, .. } | Expr::BytesNew { size, .. } => {
            scan_expr(ctx, *size, uses, bound);
        }
        Expr::Ternary {
            cond,
            then_expr,
            else_expr,
            ..
        } => {
            scan_expr(ctx, *cond, uses, bound);
            scan_expr(ctx, *then_expr, uses, bound);
            scan_expr(ctx, *else_expr, uses, bound);
        }
        Expr::NullCoalesce { value, default, .. } => {
            scan_expr(ctx, *value, uses, bound);
            scan_expr(ctx, *default, uses, bound);
        }
        Expr::ArrayLiteral { elements, .. } => {
            for &el in elements {
                scan_expr(ctx, el, uses, bound);
            }
        }
        Expr::PosInfos { original, .. } => scan_expr(ctx, *original, uses, bound),
        Expr::ObjectLiteral { fields } => {
            for (_, f) in fields {
                scan_expr(ctx, *f, uses, bound);
            }
        }
        Expr::ArrayAccess { array, index, .. } => {
            scan_expr(ctx, *array, uses, bound);
            scan_expr(ctx, *index, uses, bound);
        }
        Expr::EnumField { value, .. } => scan_expr(ctx, *value, uses, bound),
    }
}

/// Whether `l` is a function parameter or `this`: the version-0 local of a
/// register covered by `func.ty` args. Register 0 is `this` for instance
/// members, but it is an argument either way, so the same range check
/// covers both; a `this`-named local on a later register (register reuse)
/// is filtered by name at the call site.
fn is_param_or_this(ctx: &Ctx, l: &Local) -> bool {
    let n = ctx.func.ty(ctx.code).args.len() as u32;
    l.version == 0 && l.reg < n
}

/// Render the top-level `var` declarations for `ctx`'s function at the
/// current indent. Called by [`super::stmt::render_function`] right after
/// the signature line.
///
/// Locals are grouped by rendered type name — groups ordered by their
/// first member's [`LocalId`] — and merged into `var a, b: T;` lines.
/// Single locals still carry the annotation, matching crashlink's
/// always-annotated declarations.
pub(crate) fn render_local_decls(ctx: &Ctx, out: &mut Out) {
    let ir = ctx.ir;
    if ir.locals.is_empty() {
        return;
    }

    // `this` and the parameters are skipped per-local below via
    // `is_param_or_this` / the `this` name check.
    let mut uses = Uses::new(ir.locals.len());
    scan(ctx, ir.root, &mut uses);
    let dead = dead_pure_temps(ctx);

    // Group declaration candidates by rendered type name. The declared
    // type comes from the plan (`ctx.declared.local_types`); locals the
    // plan skipped (pure for/catch/pattern bindings) fall back to their
    // signature type, which `needs` filters out anyway.
    let mut groups: HashMap<String, Vec<LocalId>> = HashMap::new();
    for (i, local) in ir.locals.iter().enumerate() {
        let l = LocalId(i as u32);
        // Dead pure temporaries are never declared (crashlink
        // `_plan_declarations` skips them).
        if dead.contains(&l) {
            continue;
        }
        // Parameters and `this` are bound by the signature.
        if is_param_or_this(ctx, local) {
            continue;
        }
        // The implicit `this` local of an instance member is register 0,
        // already covered by `is_param_or_this` (reg 0 < args.len()); a
        // `this` local on a register past the args is still `this`.
        if &*local.name == "this" {
            continue;
        }
        // Void registers and `voidReg` temps carry no value.
        if matches!(ctx.ty(local.ty), Type::Void) || &*local.name == "voidReg" {
            continue;
        }
        // A local only ever bound by `for`/`catch`/pattern syntax needs no
        // `var` — unless it is explicitly assigned or read outside that
        // binding (register reuse), in which case it does.
        let needs = uses.read_outside(l) || (uses.assigned[i] && !uses.bound[i]);
        if !needs {
            continue;
        }
        // crashlink demotes the erased array base (`hl.types.ArrayBase`,
        // `hl.types.ArrayAccess`) to `Dynamic`: it cannot hold an
        // `Array<T>` in Haxe.
        let ty = ctx
            .declared
            .local_types
            .get(&l)
            .cloned()
            .unwrap_or_else(|| type_name(ctx, local.ty));
        let ty = if ty == "hl.types.ArrayBase" || ty == "hl.types.ArrayAccess" {
            "Dynamic".to_string()
        } else {
            ty
        };
        groups.entry(ty).or_default().push(l);
    }
    if groups.is_empty() {
        return;
    }

    // Emit groups ordered by their earliest member, locals by id.
    let mut types: Vec<(u32, String)> = groups
        .iter()
        .map(|(ty, locals)| (locals.iter().map(|l| l.0).min().unwrap(), ty.clone()))
        .collect();
    types.sort_by_key(|(l, _)| *l);
    for (_, ty) in types {
        let locals = &groups[&ty];
        let names: Vec<String> = locals
            .iter()
            .map(|&l| ident(&ir.locals[l.0 as usize].name))
            .collect();
        out.line(&format!("var {}: {ty};", names.join(", ")));
    }
}

// ===========================================================================
// Declared-type planning (crashlink `_collect_locals` / `_map_values_stored` /
// `_tag_map_allocations` and the `_local_types` refinements of
// `_generate_function_pseudo_mapped`)
// ===========================================================================
//
// crashlink keys everything by *name*; our lifter already splits register
// reuse into distinct [`LocalId`]s, so the same analysis runs per local and
// the name-merge step only fires where two locals still share a debug name.

/// `disasm.type_name` reduced to the raw definition name `_is_std_private_type`
/// and friends compare against (no destaticify, no Haxe mapping).
fn raw_type_name(code: &hlbc::Bytecode, ty: hlbc::types::RefType) -> String {
    match &code.types[ty.0] {
        Type::Obj(o) | Type::Struct(o) => o.name(code).to_string(),
        Type::Virtual { fields } => {
            let names: Vec<String> = fields.iter().map(|f| code.get(f.name).to_string()).collect();
            format!("Virtual[{}]", names.join(", "))
        }
        Type::Enum { name, .. } => code.get(*name).to_string(),
        Type::Void => "Void".into(),
        Type::UI8 => "UI8".into(),
        Type::UI16 => "UI16".into(),
        Type::I32 => "I32".into(),
        Type::I64 => "I64".into(),
        Type::F32 => "F32".into(),
        Type::F64 => "F64".into(),
        Type::Bool => "Bool".into(),
        Type::Bytes => "Bytes".into(),
        Type::Dyn => "Dyn".into(),
        Type::Fun(_) | Type::Method(_) => "Fun".into(),
        Type::Array => "Array".into(),
        Type::Type => "TypeType".into(),
        Type::Ref(_) => "Ref".into(),
        Type::DynObj => "DynObj".into(),
        Type::Abstract { name } => code.get(*name).to_string(),
        Type::Null(_) => "Null".into(),
        Type::Packed(_) => "Packed".into(),
    }
}

/// Bytecode names of the std types that can own a private nested type —
/// crashlink's `STD_TYPES` keys (`stdlib/types.py`), which are the same
/// names `recovery::STD_TYPES` lists.
const STD_TYPE_NAMES: &[&str] = &[
    "Any", "Array", "ArrayAccess", "Bool", "Class", "Date", "DateTools", "Dynamic", "EReg",
    "Enum", "EnumValue", "Float", "IMap", "Int", "IntIterator", "Iterable", "Iterator",
    "KeyValueIterable", "KeyValueIterator", "Lambda", "List", "Map", "Math", "Null", "Reflect",
    "Single", "Std", "String", "StringBuf", "StringTools", "Sys", "SysError", "Type", "UInt",
    "UnicodeString", "ValueType", "Void", "Xml", "XmlType",
];

/// crashlink `_is_std_private_type`: a type the std declares `private` in
/// another type's module — the bytecode names it `pkg._Module.Name`, and
/// source outside that module can't name it.
fn is_std_private_type(code: &hlbc::Bytecode, ty: hlbc::types::RefType) -> bool {
    let name = raw_type_name(code, ty);
    if !STD_TYPE_NAMES.contains(&name.as_str()) {
        return false;
    }
    // `\._[^.]+\.[^.]+$`: a `._Module.Type` tail on the qualified name.
    let bytes = name.as_bytes();
    let n = bytes.len();
    // Find the last two dots; the segment between them must start with '_'.
    let Some(last_dot) = name.rfind('.') else { return false };
    let Some(prev_dot) = name[..last_dot].rfind('.') else { return false };
    name[prev_dot + 1..last_dot].starts_with('_')
        && last_dot + 1 < n
        && bytes[last_dot + 1].is_ascii_uppercase()
        && n > 0
}

/// `disasm.boxed_element_annotation`: the element type of an `Array<T>`
/// that is an `ArrayObj` — a basic value stored there is boxed, which
/// `Null<T>` says.
fn boxed_element_annotation(code: &hlbc::Bytecode, ty: hlbc::types::RefType) -> String {
    let ann = typeargs::haxe_annotation(code, ty);
    if matches!(ann.as_str(), "Int" | "Float" | "Bool" | "Single") {
        format!("Null<{ann}>")
    } else {
        ann
    }
}

/// crashlink `_declared_local_type`: the `var` annotation a local gets
/// before the map/array refinements.
fn declared_local_type(ctx: &Ctx, id: LocalId) -> String {
    let code = ctx.code;
    let l = &ctx.ir[id];
    if let Some(elem) = l.native_elem {
        let elem_ann = typeargs::haxe_annotation(code, elem);
        return format!("hl.NativeArray<{elem_ann}>");
    }
    // `native_map_class` is a per-LocalId side table on `Ir`.
    if let Some(class) = ctx.ir.native_map_class.get(&id) {
        return class.to_string();
    }
    if let Some(elem) = l.array_elem {
        let elem_ann = boxed_element_annotation(code, elem);
        return format!("Array<{elem_ann}>");
    }
    let mut ann = typeargs::haxe_annotation(code, l.ty);
    if l.flags.contains(LocalFlags::UNSIGNED) && ann == "Int" {
        ann = "UInt".into();
    }
    if is_std_private_type(code, l.ty) {
        return "Dynamic".into();
    }
    ann
}

/// crashlink `_collect_locals`'s name-merge: two locals sharing a name
/// with `Null<T>`/`T` spellings keep the nullable one; any other conflict
/// degrades the name to `Dynamic`.
fn merge_type_name(known: &str, new: &str) -> String {
    if known == new {
        return known.to_string();
    }
    fn bare(s: &str) -> &str {
        s.strip_prefix("Null<").and_then(|r| r.strip_suffix('>')).unwrap_or(s)
    }
    if bare(known) == bare(new) {
        // One name that is `Null<T>` here and `T` there is the nullable one.
        if known.starts_with("Null<") {
            known.to_string()
        } else {
            new.to_string()
        }
    } else {
        "Dynamic".into()
    }
}

/// crashlink `_type_family` — what kind of thing a declared type is,
/// ignoring how it is refined (`Null<Int>` and `Int` are both numbers,
/// `Array<A>` and `Array<B>` are both arrays). Used only to detect the
/// same-name/different-kind case `_separate_unrelated_same_names` handles;
/// our lifter already disambiguates names, so this is a defensive merge.
#[allow(dead_code)]
fn type_family(type_name: &str) -> &str {
    let mut inner = type_name;
    while let Some(rest) = inner.strip_prefix("Null<").and_then(|r| r.strip_suffix('>')) {
        inner = rest;
    }
    if inner == "Int" || inner == "UInt" {
        return "integer";
    }
    if inner == "Float" || inner == "Single" {
        return "float";
    }
    inner.split('<').next().unwrap_or(inner)
}

/// `_alloc_element_type` of crashlink's `_collect_locals` BytesAccess upgrade.
fn alloc_element_type(func_name: &str) -> &'static str {
    if func_name.contains("allocF64") {
        "Float"
    } else if func_name.contains("allocF32") {
        "Single"
    } else {
        // allocUI16 / allocI32 / everything else.
        "Int"
    }
}

/// Whether `e` (through casts) is an `Expr::Local`.
fn stripped_local(ir: &crate::ir::Ir, mut e: ExprId) -> Option<LocalId> {
    loop {
        match ir[e] {
            Expr::Cast { expr, .. } => e = expr,
            Expr::Local { local } => return Some(local),
            _ => return None,
        }
    }
}

/// Every expression node belonging to `s` itself (not nested statements),
/// mirroring crashlink's `_expressions_of`: the statement's own expression
/// children, then each expression's subtree.
fn stmt_own_exprs(ctx: &Ctx, s: StmtId, out: &mut Vec<ExprId>) {
    let mut pending: Vec<ExprId> = ctx.ir.child_exprs(s);
    // `Stmt::Expr`/`Assign` targets are already covered by `child_exprs`;
    // crashlink also treats a bare-expression statement as an expression.
    let mut seen = HashSet::new();
    while let Some(e) = pending.pop() {
        if !seen.insert(e) {
            continue;
        }
        out.push(e);
        pending.extend(ctx.ir.child_expr_exprs(e));
    }
}

/// crashlink `_map_values_stored`: the value type each map local is given
/// by the values stored into it (`m.set(k, v)`), plus copy propagation.
/// Keyed by [`LocalId`] (crashlink used names; our locals are already
/// split). `known` seeds per-local recovered value types
/// (`typeargs::value_type` of the register node).
fn map_values_stored(ctx: &Ctx, known: &HashMap<LocalId, Option<String>>) -> HashMap<LocalId, Option<String>> {
    let code = ctx.code;
    let ir = ctx.ir;
    let mut stored: HashMap<LocalId, HashSet<String>> = HashMap::new();
    let mut copies: Vec<(LocalId, LocalId)> = Vec::new();
    let mut read_from: HashSet<LocalId> = HashSet::new();

    // Statement walk (all descendants).
    let mut pending: Vec<StmtId> = vec![ir.root];
    let mut seen_stmt = HashSet::new();
    while let Some(s) = pending.pop() {
        if !seen_stmt.insert(s) {
            continue;
        }
        pending.extend(ir.child_stmts(s));
        // Copy edges: `t = <field/array read>` marks read_from; `t = u`
        // and `t = u.copy()` are map copies.
        if let Stmt::Assign { target, value } = ir[s] {
            if let Some(t) = stripped_local(ir, target) {
                // Strip casts on the value.
                let mut v = value;
                while let Expr::Cast { expr, .. } = ir[v] {
                    v = expr;
                }
                match &ir[v] {
                    Expr::Field { .. } | Expr::ArrayAccess { .. } => {
                        read_from.insert(t);
                    }
                    Expr::Local { local } if *local != t => {
                        copies.push((t, *local));
                    }
                    Expr::Call { args, .. }
                        if args.len() == 1
                            && is_map_copy_call(ctx, v) =>
                    {
                        let mut src = args[0];
                        while let Expr::Cast { expr, .. } = ir[src] {
                            src = expr;
                        }
                        if let Some(l) = stripped_local(ir, src) {
                            copies.push((t, l));
                        }
                    }
                    _ => {}
                }
            }
        }
        // `Map.set` calls in this statement's own expressions.
        let mut exprs = Vec::new();
        stmt_own_exprs(ctx, s, &mut exprs);
        for node in exprs {
            let Expr::Call {
                target: Some(tgt),
                args,
                ..
            } = &ir[node]
            else {
                continue;
            };
            let tgt = *tgt;
            let args = args.as_slice();
            if args.len() != 3 {
                continue;
            }
            let Expr::Const {
                value: Const::Fun(f),
            } = &ir[tgt]
            else {
                continue;
            };
            let name = full_func_name(code, *f);
            if !(name.starts_with("haxe.ds.") && name.ends_with("Map.set")) {
                continue;
            }
            let mut receiver = args[0];
            while let Expr::Cast { expr, .. } = ir[receiver] {
                receiver = expr;
            }
            let mut value = args[2];
            while let Expr::Cast { expr, .. } = ir[value] {
                value = expr;
            }
            let Some(recv) = stripped_local(ir, receiver) else {
                continue;
            };
            let vty = expr_type(code, &ctx.tt, ir, value);
            let mut found = if matches!(code.types[vty.0], Type::Dyn) {
                "?".to_string()
            } else {
                typeargs::haxe_annotation(code, vty)
            };
            if found == "Array<Dynamic>" {
                // An array stored as a value carries the element type its
                // allocation or declaration recovered.
                let elem = match &ir[value] {
                    Expr::ArrayLiteral { recovered_elem, .. } => *recovered_elem,
                    Expr::Local { local } => ir[*local].array_elem,
                    _ => None,
                };
                if let Some(elem) = elem {
                    let ann = typeargs::haxe_annotation(code, elem);
                    if ann != "Dynamic" {
                        found = format!("Array<{}>", boxed_element_annotation(code, elem));
                    }
                }
            }
            stored.entry(recv).or_default().insert(found);
        }
    }

    let mut values: HashMap<LocalId, Option<String>> = HashMap::new();
    for (name, found) in &stored {
        let single = if found.len() == 1 {
            found.iter().next().unwrap()
        } else {
            continue;
        };
        if *single == "?" || read_from.contains(name) {
            continue;
        }
        values.insert(*name, Some(single.clone()));
    }
    // A copy holds what its source does (fixed-point over `copies`).
    let mut trusted: HashMap<LocalId, String> = known
        .iter()
        .filter_map(|(k, v)| v.clone().map(|s| (*k, s)))
        .collect();
    for (k, v) in &values {
        if let Some(s) = v {
            trusted.insert(*k, s.clone());
        }
    }
    for _ in 0..copies.len() {
        let mut changed = false;
        for &(copy, source) in &copies {
            for (a, b) in [(copy, source), (source, copy)] {
                if !values.contains_key(&a) || values[&a].is_none() {
                    if let Some(t) = trusted.get(&b) {
                        values.insert(a, Some(t.clone()));
                        trusted.insert(a, t.clone());
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    values
}

/// Whether call expr `e` invokes a `*.Map.copy` std function (1 arg).
fn is_map_copy_call(ctx: &Ctx, e: ExprId) -> bool {
    let Expr::Call {
        target: Some(tgt),
        args,
        ..
    } = &ctx.ir[e]
    else {
        return false;
    };
    let tgt = *tgt;
    let args = args.as_slice();
    if args.len() != 1 {
        return false;
    }
    let Expr::Const {
        value: Const::Fun(f),
    } = &ctx.ir[tgt]
    else {
        return false;
    };
    full_func_name(ctx.code, *f).ends_with("Map.copy")
}

// ---------------------------------------------------------------------------
// Literal array types (crashlink casts.py `_literal_array_types` /
// `_literal_element_types` / `_propagate_nested_array_types`)
// ---------------------------------------------------------------------------

/// `Array<T>` annotation a literal's own elements imply, or `None`.
fn literal_type_annotation(ctx: &Ctx, expr: ExprId) -> Option<String> {
    let Expr::ArrayLiteral {
        elements,
        recovered_elem,
        ..
    } = &ctx.ir[expr]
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
    if elements.is_empty() || !elements.iter().all(|&e| matches!(ctx.ir[e], Expr::ArrayLiteral { .. })) {
        return None;
    }
    let mut inner = HashSet::new();
    for &e in elements.iter() {
        inner.insert(literal_type_annotation(ctx, e)?);
    }
    if inner.len() != 1 {
        return None;
    }
    Some(format!("Array<{}>", inner.into_iter().next().unwrap()))
}

/// crashlink `_literal_array_types`: `Array<T>` named by the literal a
/// local is assigned (only where all agree). Also `ArrayObj.push` of a
/// literal into a local.
fn literal_array_types(ctx: &Ctx) -> HashMap<LocalId, String> {
    let ir = ctx.ir;
    let mut found: HashMap<LocalId, HashSet<String>> = HashMap::new();
    let mut pending: Vec<StmtId> = vec![ir.root];
    let mut seen = HashSet::new();
    while let Some(s) = pending.pop() {
        if !seen.insert(s) {
            continue;
        }
        pending.extend(ir.child_stmts(s));
        let mut exprs = Vec::new();
        stmt_own_exprs(ctx, s, &mut exprs);
        for e in exprs {
            // `ArrayObj.push(arr, [lit])` names the receiver's element type.
            if let Expr::Call {
                target: Some(tgt),
                args,
                ..
            } = &ir[e]
            {
                if args.len() == 2 {
                    if let Expr::Const {
                        value: Const::Fun(f),
                    } = &ir[*tgt]
                    {
                        if full_func_name(ctx.code, *f) == "hl.types.ArrayObj.push" {
                            let recv = strip_casts_id(ir, args[0]);
                            let pushed = strip_casts_id(ir, args[1]);
                            if let Expr::Local { local: recv_l } = ir[recv] {
                                if let Expr::ArrayLiteral { .. } = ir[pushed] {
                                    if let Some(ann) = literal_type_annotation(ctx, pushed) {
                                        found
                                            .entry(recv_l)
                                            .or_default()
                                            .insert(format!("Array<{ann}>"));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if let Stmt::Assign { target, value } = ir[s] {
            if let Expr::Local { local } = ir[target] {
                if let Expr::ArrayLiteral { .. } = ir[value] {
                    if let Some(ann) = literal_type_annotation(ctx, value) {
                        // An empty literal says nothing of its own.
                        let empty = matches!(ir[value], Expr::ArrayLiteral { ref elements, .. } if elements.is_empty());
                        if !empty {
                            found.entry(local).or_default().insert(ann);
                        }
                    }
                }
            }
        }
    }
    found
        .into_iter()
        .filter_map(|(l, types)| {
            if types.len() == 1 && !types.contains("") {
                types.into_iter().next().map(|t| (l, t))
            } else {
                None
            }
        })
        .collect()
}

/// crashlink `_literal_element_types`: element types the literals
/// assigned to each local hold; disagreeing/empty literals contribute "?".
fn literal_element_types(ctx: &Ctx) -> HashMap<LocalId, HashSet<String>> {
    let ir = ctx.ir;
    let mut found: HashMap<LocalId, HashSet<String>> = HashMap::new();
    let mut pending: Vec<StmtId> = vec![ir.root];
    let mut seen = HashSet::new();
    while let Some(s) = pending.pop() {
        if !seen.insert(s) {
            continue;
        }
        pending.extend(ir.child_stmts(s));
        if let Stmt::Assign { target, value } = ir[s] {
            if let (Expr::Local { local }, Expr::ArrayLiteral { elements, .. }) = (&ir[target], &ir[value]) {
                let kinds: HashSet<String> = elements
                    .iter()
                    .map(|&e| typeargs::haxe_annotation(ctx.code, expr_type(ctx.code, &ctx.tt, ir, e)))
                    .collect();
                found
                    .entry(*local)
                    .or_default()
                    .insert(if kinds.len() == 1 { kinds.into_iter().next().unwrap() } else { "?".into() });
            }
        }
    }
    found
}

/// `strip_casts` over [`ExprId`] (opt::util's version is importable; this
/// keeps locals.rs self-contained for the expr-side strips used above).
fn strip_casts_id(ir: &crate::ir::Ir, mut e: ExprId) -> ExprId {
    while let Expr::Cast { expr, .. } = ir[e] {
        e = expr;
    }
    e
}

/// crashlink `_propagate_nested_array_types`: a local read out of an array
/// of arrays is the inner array; an inner array typed by its own uses says
/// what the erased outer one holds.
fn propagate_nested_array_types(ctx: &Ctx, local_types: &mut HashMap<LocalId, String>, literal_arrays: &HashMap<LocalId, String>) {
    let ir = ctx.ir;
    let mut links: Vec<(LocalId, LocalId, bool)> = Vec::new(); // (target, source, element of source)
    let mut pending: Vec<StmtId> = vec![ir.root];
    let mut seen = HashSet::new();
    while let Some(s) = pending.pop() {
        if !seen.insert(s) {
            continue;
        }
        pending.extend(ir.child_stmts(s));
        let Stmt::Assign { target, value } = ir[s] else { continue };
        let Expr::Local { local: target_l } = ir[target] else { continue };
        let source = strip_casts_id(ir, value);
        let backing = match ir[source] {
            Expr::ArrayAccess { array, .. } => {
                let mut b = strip_casts_id(ir, array);
                // `.array` backing field of ArrayObj/ArrayDyn.
                if let Expr::Field { target: inner, name, .. } = &ir[b] {
                    if name.as_ref() == "array" {
                        b = strip_casts_id(ir, *inner);
                    }
                }
                Some(b)
            }
            _ => None,
        };
        if let Some(b) = backing {
            if let Expr::Local { local: bl } = ir[b] {
                links.push((target_l, bl, true));
                continue;
            }
        }
        if let Expr::Local { local: sl } = ir[source] {
            links.push((target_l, sl, false));
        }
    }
    let mut held: HashMap<LocalId, String> = HashMap::new();
    for _ in 0..links.len() + 1 {
        let mut changed = false;
        for &(target, source, element) in &links {
            let of_source = held
                .get(&source)
                .cloned()
                .or_else(|| literal_arrays.get(&source).cloned())
                .or_else(|| local_types.get(&source).cloned())
                .unwrap_or_default();
            // crashlink: element case fullmatches `Array<(Array<.+>)>`
            // (the inner array type); plain case fullmatches `(Array<.+>)`.
            let inner = if element {
                of_source
                    .strip_prefix("Array<Array<")
                    .and_then(|r| r.strip_suffix(">>"))
                    .map(|s| format!("Array<{s}>"))
            } else {
                of_source
                    .strip_prefix("Array<")
                    .and_then(|r| r.strip_suffix('>'))
                    .map(|s| format!("Array<{s}>"))
            };
            let Some(inner) = inner else { continue };
            if inner == "Array<Dynamic>" {
                continue;
            }
            if held.get(&target) != Some(&inner) {
                held.insert(target, inner);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    for (target, ann) in held {
        if local_types.get(&target).map_or("", |s| s.as_str()) == "Array<Dynamic>" {
            local_types.insert(target, ann);
        }
    }
    // The other way round: an inner array typed by its own uses says what
    // the erased outer one holds.
    for &(target, source, element) in &links {
        let inner_type = local_types.get(&target).cloned().unwrap_or_default();
        if element
            && local_types.get(&source).map_or("", |s| s.as_str()) == "Array<Array<Dynamic>>"
            && inner_type.starts_with("Array<")
            && inner_type != "Array<Dynamic>"
        {
            local_types.insert(source, format!("Array<{inner_type}>"));
        }
    }
}

// ---------------------------------------------------------------------------
// Dead pure temporaries (crashlink `_dead_pure_temps` / `_is_pure_render_expr`)
// ---------------------------------------------------------------------------

/// crashlink `_is_pure_render_expr`: evaluating `e` can have no effect
/// worth keeping — locals, plain constants, and arithmetic/logic over them.
/// Division/modulo can trap on a zero divisor; stepped arithmetic mutates.
pub(crate) fn is_pure_render_expr(ir: &crate::ir::Ir, e: ExprId) -> bool {
    match &ir[e] {
        Expr::Local { .. } => true,
        Expr::Const { value } => matches!(
            value,
            Const::Int(_) | Const::Float(_) | Const::Bool(_) | Const::Str(_) | Const::Null
        ),
        Expr::Arithmetic {
            op,
            left,
            right,
            step,
        } => {
            !step
                && !matches!(
                    op,
                    ArithOp::SDiv | ArithOp::UDiv | ArithOp::SMod | ArithOp::UMod
                )
                && is_pure_render_expr(ir, *left)
                && is_pure_render_expr(ir, *right)
        }
        Expr::Bool { left, right, .. } => {
            left.is_none_or(|l| is_pure_render_expr(ir, l))
                && right.is_none_or(|r| is_pure_render_expr(ir, r))
        }
        Expr::Neg { expr } | Expr::Not { expr } => is_pure_render_expr(ir, *expr),
        _ => false,
    }
}

/// crashlink `_dead_pure_temps`: anonymous (`varN`) temporaries never read
/// whose every write is pure — the dead caches/initializers lifting leaves.
/// Declaring or assigning them would allocate a register that recompiles to
/// a store nothing loads.
pub(crate) fn dead_pure_temps(ctx: &Ctx) -> HashSet<LocalId> {
    let ir = ctx.ir;
    // reads/writes per local (Assign-local targets are writes; every other
    // Local occurrence — including a write's non-local target parts — reads).
    let mut reads = vec![0u32; ir.locals.len()];
    let mut writes = vec![0u32; ir.locals.len()];
    let mut pure_writes: HashMap<LocalId, bool> = HashMap::new();

    // Expr-side walk for reads (a Local target of Assign/Store is a write).
    fn expr_reads(ir: &crate::ir::Ir, e: ExprId, reads: &mut [u32], writes: &mut [u32], pure: &mut HashMap<LocalId, bool>) {
        match &ir[e] {
            Expr::Local { local } => reads[local.0 as usize] += 1,
            Expr::Store { target, value } => {
                if let Expr::Local { local } = ir[*target] {
                    writes[local.0 as usize] += 1;
                } else {
                    expr_reads(ir, *target, reads, writes, pure);
                }
                expr_reads(ir, *value, reads, writes, pure);
            }
            Expr::PostIncrement { target, .. } => {
                // reads and writes its target.
                expr_reads(ir, *target, reads, writes, pure);
                if let Expr::Local { local } = ir[*target] {
                    writes[local.0 as usize] += 1;
                }
            }
            _ => {
                for c in ir.child_expr_exprs(e) {
                    expr_reads(ir, c, reads, writes, pure);
                }
            }
        }
    }
    fn stmt_walk(
        ctx: &Ctx,
        s: StmtId,
        reads: &mut [u32],
        writes: &mut [u32],
        pure: &mut HashMap<LocalId, bool>,
    ) {
        let ir = ctx.ir;
        match &ir[s] {
            Stmt::Block(list) => {
                for &c in list {
                    stmt_walk(ctx, c, reads, writes, pure);
                }
            }
            Stmt::Assign { target, value } => {
                if let Expr::Local { local } = ir[*target] {
                    writes[local.0 as usize] += 1;
                    let p = is_pure_render_expr(ir, *value);
                    pure
                        .entry(local)
                        .and_modify(|v| *v &= p)
                        .or_insert(p);
                } else {
                    expr_reads(ir, *target, reads, writes, pure);
                }
                expr_reads(ir, *value, reads, writes, pure);
            }
            _ => {
                for c in ir.child_exprs(s) {
                    expr_reads(ir, c, reads, writes, pure);
                }
                for c in ir.child_stmts(s) {
                    stmt_walk(ctx, c, reads, writes, pure);
                }
            }
        }
    }
    stmt_walk(ctx, ir.root, &mut reads, &mut writes, &mut pure_writes);

    let mut out = HashSet::new();
    for (i, l) in ir.locals.iter().enumerate() {
        let name = &*l.name;
        let anon = name.strip_prefix("var").is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()));
        if !anon {
            continue;
        }
        let id = LocalId(i as u32);
        if reads[i] == 0 && writes[i] >= 1 && pure_writes.get(&id).copied().unwrap_or(false) {
            out.insert(id);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// The plan itself
// ---------------------------------------------------------------------------

/// Build the function's [`DeclaredTypes`]: per-local declared annotations
/// (crashlink `_collect_locals` + the `_local_types` refinements), the
/// recovered map value types, and the set of locals declared `Dynamic`.
///
/// Runs before rendering; `render_local_decls` and the statement renderer
/// read the result through `ctx.declared`.
pub(crate) fn plan(ctx: &Ctx) -> DeclaredTypes {
    let code = ctx.code;
    let ir = ctx.ir;
    let mut declared = DeclaredTypes::default();

    // -- _collect_locals: base type per local, merged by name -------------
    let mut uses = Uses::new(ir.locals.len());
    scan(ctx, ir.root, &mut uses);

    // Names several locals share merge to one declared type (crashlink's
    // name-keyed `locals` dict); with unique names this is the identity.
    let mut by_name: HashMap<&str, Vec<LocalId>> = HashMap::new();
    for (i, _) in ir.locals.iter().enumerate() {
        by_name.entry(&ir.locals[i].name).or_default().push(LocalId(i as u32));
    }
    let mut local_types: HashMap<LocalId, String> = HashMap::new();
    for (_, ids) in &by_name {
        let mut merged: Option<String> = None;
        for &id in ids {
            // Locals declared by their own syntax (for/catch/pattern) and
            // never explicitly assigned are not `var`-declared — crashlink
            // leaves them out of `_local_types` entirely.
            let i = id.0 as usize;
            if uses.bound[i] && !uses.assigned[i] {
                continue;
            }
            let t = declared_local_type(ctx, id);
            merged = Some(match merged {
                None => t,
                Some(m) => merge_type_name(&m, &t),
            });
        }
        if let Some(t) = merged {
            for &id in ids {
                local_types.insert(id, t.clone());
            }
        }
    }

    // -- BytesAccess<T> upgrade for ArrayBase.alloc* ----------------------
    // Raw hl.Bytes temporaries feeding `ArrayBase.alloc*` become
    // `hl.BytesAccess<T>` so typed stores recompile — unless the same local
    // is also used as a raw `hl.Bytes` buffer (explicit get/set accessor
    // calls, i.e. `ArrayAccess` nodes carrying `bytes_kind`).
    let mut raw_bytes_required: HashSet<LocalId> = HashSet::new();
    {
        let mut pending: Vec<ExprId> = Vec::new();
        let mut stack: Vec<StmtId> = vec![ir.root];
        let mut seen = HashSet::new();
        while let Some(s) = stack.pop() {
            if !seen.insert(s) {
                continue;
            }
            stack.extend(ir.child_stmts(s));
            stmt_own_exprs(ctx, s, &mut pending);
            while let Some(e) = pending.pop() {
                if let Expr::ArrayAccess {
                    array,
                    bytes_kind: Some(_),
                    ..
                } = ir[e]
                {
                    let mut a = array;
                    while let Expr::Cast { expr, .. } = ir[a] {
                        a = expr;
                    }
                    if let Expr::Local { local } = ir[a] {
                        raw_bytes_required.insert(local);
                    }
                }
                pending.extend(ir.child_expr_exprs(e));
            }
        }
    }
    {
        // `x = ArrayBase.alloc*(x, ...)` upgrades x's declared type.
        let mut pending: Vec<StmtId> = vec![ir.root];
        let mut seen = HashSet::new();
        while let Some(s) = pending.pop() {
            if !seen.insert(s) {
                continue;
            }
            pending.extend(ir.child_stmts(s));
            let Stmt::Assign { target, value } = ir[s] else { continue };
            if !matches!(ir[target], Expr::Local { .. }) {
                continue;
            }
            // The call must be the assigned value.
            let Expr::Call {
                target: Some(tgt),
                args,
                ..
            } = &ir[value]
            else {
                continue;
            };
            let args = args.as_slice();
            if args.is_empty() {
                continue;
            }
            let Expr::Const {
                value: Const::Fun(f),
            } = &ir[*tgt]
            else {
                continue;
            };
            let fname = full_func_name(code, *f);
            if !fname.contains("ArrayBase.alloc") {
                continue;
            }
            // The *first argument* local is the buffer being allocated into.
            if let Some(buf) = stripped_local(ir, args[0]) {
                if local_types.get(&buf).map_or("", |s| s.as_str()) == "hl.Bytes"
                    && !raw_bytes_required.contains(&buf)
                {
                    let elem = alloc_element_type(&fname);
                    local_types.insert(buf, format!("hl.BytesAccess<{elem}>"));
                }
            }
        }
    }

    // -- _map_values_stored + per-local refine_map -------------------------
    // Seed `known` with each local's register-node value type where the
    // register isn't shared by several names (crashlink `names_by_reg`).
    let mut names_by_reg: HashMap<u32, HashSet<&str>> = HashMap::new();
    for l in &ir.locals {
        if !is_var_temp_name(&l.name) {
            names_by_reg.entry(l.reg).or_default().insert(&l.name);
        }
    }
    let findex = ctx.func.findex.0;
    let mut known: HashMap<LocalId, Option<String>> = HashMap::new();
    for (i, l) in ir.locals.iter().enumerate() {
        let id = LocalId(i as u32);
        if l.reg as usize >= ctx.func.regs.len() {
            continue;
        }
        if names_by_reg.get(&l.reg).map_or(0, |s| s.len()) > 1 {
            continue;
        }
        let node = typeargs::MapNode::Reg {
            findex,
            reg: l.reg as usize,
            web: -1,
        };
        known.insert(id, typeargs::value_type(code, Some(&node)));
    }
    let stored = map_values_stored(ctx, &known);

    // -- per-local refinements (crashlink `_generate_function_pseudo_mapped`) -
    let literal_arrays = literal_array_types(ctx);
    let literal_elements = literal_element_types(ctx);
    // webs_by_reg: several variables can share one register and so its
    // recovered element type; what a literal assigned to this one holds is
    // evidence of its own.
    let mut webs_by_reg: HashMap<u32, HashSet<Option<u32>>> = HashMap::new();
    for (i, l) in ir.locals.iter().enumerate() {
        webs_by_reg
            .entry(l.reg)
            .or_default()
            .insert(ir.local_web(LocalId(i as u32)));
    }

    let mut map_values: HashMap<LocalId, Option<String>> = HashMap::new();
    let mut local_interfaces: HashMap<LocalId, HashSet<Option<String>>> = HashMap::new();

    for (i, l) in ir.locals.iter().enumerate() {
        let id = LocalId(i as u32);
        let Some(base) = local_types.get(&id).cloned() else {
            continue;
        };
        // Map value refinement.
        let shared_reg = names_by_reg.get(&l.reg).map_or(0, |s| s.len()) > 1;
        let held_value = if shared_reg {
            stored.get(&id).cloned().flatten()
        } else {
            known
                .get(&id)
                .cloned()
                .flatten()
                .or_else(|| stored.get(&id).cloned().flatten())
        };
        let specific = stored.get(&id).cloned().flatten();
        let held_value = match (held_value, specific) {
            (Some(h), Some(s)) => Some(more_specific_value(&h, &s)),
            (h, s) => h.or(s),
        };
        let refined = typeargs::refine_map(&base, held_value.as_deref());
        local_types.insert(id, refined);
        map_values.insert(id, held_value);

        // Array element refinement.
        let proposed = typeargs::element_type(code, ctx.func.findex, l.reg as usize);
        let held = literal_elements.get(&id);
        let multi_web = webs_by_reg.get(&l.reg).is_some_and(|w| w.len() > 1);
        let var_temp = is_var_temp_name(&l.name);
        // A compiler temporary reused for unrelated values is one name over
        // several webs: what the register held elsewhere says nothing of this
        // one. `held` disagreeing with `proposed` (and not just "?") blocks
        // the refinement too.
        let held_disagrees = held.is_some_and(|h| {
            h.len() == 1
                && !h.contains("?")
                && proposed.as_deref() != h.iter().next().map(|s| s.as_str())
        });
        if proposed.is_some()
            && !shared_reg
            && !(var_temp && multi_web)
            && !held_disagrees
        {
            let cur = local_types.get(&id).cloned().unwrap_or_default();
            local_types.insert(id, typeargs::refine_array(&cur, proposed.as_deref()));
        }
        if let Some(lit) = literal_arrays.get(&id) {
            // The literal's `Array<T>` names the element type.
            let elem = lit
                .strip_prefix("Array<")
                .and_then(|r| r.strip_suffix('>'))
                .map(|s| s.to_string());
            let cur = local_types.get(&id).cloned().unwrap_or_default();
            local_types.insert(id, typeargs::refine_array(&cur, elem.as_deref()));
        }

        // Interface recovery: only when the register's declared type still
        // matches the signature's (crashlink compares `regs[reg]` to
        // `local.get_type()`).
        if l.reg as usize >= ctx.func.regs.len() || ctx.func.regs[l.reg as usize] != l.ty {
            local_interfaces.entry(id).or_default().insert(None);
            continue;
        }
        let interface = crate::recovery::local_interface(code, findex, l.reg, None);
        local_interfaces
            .entry(id)
            .or_default()
            .insert(interface.map(|i| interface_name(ctx, i)));
    }
    // A name several registers share is declared once: only as what they
    // all are. (LocalIds don't share names in practice; the check is per
    // name for parity.)
    let mut by_name_ifaces: HashMap<&str, HashSet<Option<String>>> = HashMap::new();
    for (id, set) in &local_interfaces {
        by_name_ifaces
            .entry(&ir.locals[id.0 as usize].name)
            .or_default()
            .extend(set.iter().cloned());
    }
    for (name, found) in by_name_ifaces {
        let mut only = found.iter();
        if found.len() == 1 {
            if let Some(Some(only_name)) = only.next() {
                // Apply to every local of that name.
                for (i, l) in ir.locals.iter().enumerate() {
                    if &*l.name != name {
                        continue;
                    }
                    let id = LocalId(i as u32);
                    let ann = typeargs::refine_map(&only_name.clone(), map_values.get(&id).and_then(|v| v.clone()).as_deref());
                    local_types.insert(id, ann);
                }
            }
        }
    }

    propagate_nested_array_types(ctx, &mut local_types, &literal_arrays);

    // -- declared_dynamic: names declared `Dynamic` -------------------------
    for (id, t) in &local_types {
        if t == "Dynamic" {
            declared.declared_dynamic.insert(*id);
        }
    }

    declared.local_types = local_types;
    declared.map_values = map_values;
    declared
}

/// `varN` compiler-temporary name check (crashlink `re.fullmatch(r"var\d+",
/// name)`).
fn is_var_temp_name(name: &str) -> bool {
    name.strip_prefix("var")
        .is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))
}

/// The Haxe name of interface `i` in the image's interface table
/// (`disasm.type_to_haxe(interface.name)`).
fn interface_name(ctx: &Ctx, i: usize) -> String {
    ctx.recovery()
        .interfaces
        .get(i)
        .map(|info| info.name.clone())
        .unwrap_or_else(|| "Dynamic".into())
}

/// crashlink `_more_specific_value`: the map value type to declare — what
/// the arrays stored through `set` name for their elements over the
/// whole-image web's erased `Array<Dynamic>`.
fn more_specific_value(held: &str, stored: &str) -> String {
    if held != stored {
        let erased = |s: &str| {
            let mut rest = s;
            let mut opens = 0;
            while let Some(r) = rest.strip_prefix("Array<") {
                opens += 1;
                rest = r;
            }
            opens > 0
                && rest.strip_prefix("Dynamic").is_some_and(|r| !r.is_empty() && r.chars().all(|c| c == '>'))
        };
        if erased(held)
            && held.matches("Array<").count() == stored.matches("Array<").count()
        {
            return stored.to_string();
        }
        return held.to_string();
    }
    stored.to_string()
}
