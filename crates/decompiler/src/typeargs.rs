//! Recovery of erased type arguments: a function's own type parameters, the
//! element type of erased `Array<T>` registers, the value type of erased
//! `haxe.ds` maps, which erased arrays parameters/locals hold, and which
//! parameters are optional.
//!
//! Ported from crashlink's `recovery/typeargs.py` (HashLink erases generic
//! type arguments at runtime; the compiler still leaves evidence in the
//! opcode stream: unchecked casts, boxed stores, field reads). All analysis
//! here runs on raw [`Bytecode`]/[`Function`] opcodes — the same inputs the
//! Python module used — so results are per `(function, register)` and callers
//! map their IR locals back through `Local::reg`.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeSet, HashMap, HashSet};

use rayon::prelude::*;

use hlbc::types::{FunPtr, RefFun, RefType, Reg, Type, TypeFun, TypeObj};
use hlbc::opcodes::Opcode;
use hlbc::{Bytecode, Resolve};

use crate::ir::{Expr, ExprId, Ir, LocalId};

// ===========================================================================
// small helpers (opcode fields, names, type names)
// ===========================================================================

/// Name of an opcode variant, matching crashlink's `op.op` strings.
fn op_name(op: &Opcode) -> &'static str {
    match op {
        Opcode::Mov { .. } => "Mov",
        Opcode::Int { .. } => "Int",
        Opcode::Float { .. } => "Float",
        Opcode::Bool { .. } => "Bool",
        Opcode::Bytes { .. } => "Bytes",
        Opcode::String { .. } => "String",
        Opcode::Null { .. } => "Null",
        Opcode::Add { .. } => "Add",
        Opcode::Sub { .. } => "Sub",
        Opcode::Mul { .. } => "Mul",
        Opcode::SDiv { .. } => "SDiv",
        Opcode::UDiv { .. } => "UDiv",
        Opcode::SMod { .. } => "SMod",
        Opcode::UMod { .. } => "UMod",
        Opcode::Shl { .. } => "Shl",
        Opcode::SShr { .. } => "SShr",
        Opcode::UShr { .. } => "UShr",
        Opcode::And { .. } => "And",
        Opcode::Or { .. } => "Or",
        Opcode::Xor { .. } => "Xor",
        Opcode::Neg { .. } => "Neg",
        Opcode::Not { .. } => "Not",
        Opcode::Incr { .. } => "Incr",
        Opcode::Decr { .. } => "Decr",
        Opcode::Call0 { .. } => "Call0",
        Opcode::Call1 { .. } => "Call1",
        Opcode::Call2 { .. } => "Call2",
        Opcode::Call3 { .. } => "Call3",
        Opcode::Call4 { .. } => "Call4",
        Opcode::CallN { .. } => "CallN",
        Opcode::CallMethod { .. } => "CallMethod",
        Opcode::CallThis { .. } => "CallThis",
        Opcode::CallClosure { .. } => "CallClosure",
        Opcode::StaticClosure { .. } => "StaticClosure",
        Opcode::InstanceClosure { .. } => "InstanceClosure",
        Opcode::VirtualClosure { .. } => "VirtualClosure",
        Opcode::GetGlobal { .. } => "GetGlobal",
        Opcode::SetGlobal { .. } => "SetGlobal",
        Opcode::Field { .. } => "Field",
        Opcode::SetField { .. } => "SetField",
        Opcode::GetThis { .. } => "GetThis",
        Opcode::SetThis { .. } => "SetThis",
        Opcode::DynGet { .. } => "DynGet",
        Opcode::DynSet { .. } => "DynSet",
        Opcode::JTrue { .. } => "JTrue",
        Opcode::JFalse { .. } => "JFalse",
        Opcode::JNull { .. } => "JNull",
        Opcode::JNotNull { .. } => "JNotNull",
        Opcode::JSLt { .. } => "JSLt",
        Opcode::JSGte { .. } => "JSGte",
        Opcode::JSGt { .. } => "JSGt",
        Opcode::JSLte { .. } => "JSLte",
        Opcode::JULt { .. } => "JULt",
        Opcode::JUGte { .. } => "JUGte",
        Opcode::JNotLt { .. } => "JNotLt",
        Opcode::JNotGte { .. } => "JNotGte",
        Opcode::JEq { .. } => "JEq",
        Opcode::JNotEq { .. } => "JNotEq",
        Opcode::JAlways { .. } => "JAlways",
        Opcode::ToDyn { .. } => "ToDyn",
        Opcode::ToSFloat { .. } => "ToSFloat",
        Opcode::ToUFloat { .. } => "ToUFloat",
        Opcode::ToInt { .. } => "ToInt",
        Opcode::SafeCast { .. } => "SafeCast",
        Opcode::UnsafeCast { .. } => "UnsafeCast",
        Opcode::ToVirtual { .. } => "ToVirtual",
        Opcode::Label => "Label",
        Opcode::Ret { .. } => "Ret",
        Opcode::Throw { .. } => "Throw",
        Opcode::Rethrow { .. } => "Rethrow",
        Opcode::Switch { .. } => "Switch",
        Opcode::NullCheck { .. } => "NullCheck",
        Opcode::Trap { .. } => "Trap",
        Opcode::EndTrap { .. } => "EndTrap",
        Opcode::GetI8 { .. } => "GetI8",
        Opcode::GetI16 { .. } => "GetI16",
        Opcode::GetMem { .. } => "GetMem",
        Opcode::GetArray { .. } => "GetArray",
        Opcode::SetI8 { .. } => "SetI8",
        Opcode::SetI16 { .. } => "SetI16",
        Opcode::SetMem { .. } => "SetMem",
        Opcode::SetArray { .. } => "SetArray",
        Opcode::New { .. } => "New",
        Opcode::ArraySize { .. } => "ArraySize",
        Opcode::Type { .. } => "Type",
        Opcode::GetType { .. } => "GetType",
        Opcode::GetTID { .. } => "GetTID",
        Opcode::Ref { .. } => "Ref",
        Opcode::Unref { .. } => "Unref",
        Opcode::Setref { .. } => "Setref",
        Opcode::MakeEnum { .. } => "MakeEnum",
        Opcode::EnumAlloc { .. } => "EnumAlloc",
        Opcode::EnumIndex { .. } => "EnumIndex",
        Opcode::EnumField { .. } => "EnumField",
        Opcode::SetEnumField { .. } => "SetEnumField",
        Opcode::Assert => "Assert",
        Opcode::RefData { .. } => "RefData",
        Opcode::RefOffset { .. } => "RefOffset",
        Opcode::Nop => "Nop",
        Opcode::Prefetch { .. } => "Prefetch",
        Opcode::Asm { .. } => "Asm",
    }
}

/// The register an opcode writes, mirroring crashlink's `df["dst"]`.
fn op_dst(op: &Opcode) -> Option<Reg> {
    Some(match op {
        Opcode::Mov { dst, .. }
        | Opcode::Int { dst, .. }
        | Opcode::Float { dst, .. }
        | Opcode::Bool { dst, .. }
        | Opcode::Bytes { dst, .. }
        | Opcode::String { dst, .. }
        | Opcode::Null { dst }
        | Opcode::Add { dst, .. }
        | Opcode::Sub { dst, .. }
        | Opcode::Mul { dst, .. }
        | Opcode::SDiv { dst, .. }
        | Opcode::UDiv { dst, .. }
        | Opcode::SMod { dst, .. }
        | Opcode::UMod { dst, .. }
        | Opcode::Shl { dst, .. }
        | Opcode::SShr { dst, .. }
        | Opcode::UShr { dst, .. }
        | Opcode::And { dst, .. }
        | Opcode::Or { dst, .. }
        | Opcode::Xor { dst, .. }
        | Opcode::Neg { dst, .. }
        | Opcode::Not { dst, .. }
        | Opcode::Incr { dst }
        | Opcode::Decr { dst }
        | Opcode::Call0 { dst, .. }
        | Opcode::Call1 { dst, .. }
        | Opcode::Call2 { dst, .. }
        | Opcode::Call3 { dst, .. }
        | Opcode::Call4 { dst, .. }
        | Opcode::CallN { dst, .. }
        | Opcode::CallMethod { dst, .. }
        | Opcode::CallThis { dst, .. }
        | Opcode::CallClosure { dst, .. }
        | Opcode::StaticClosure { dst, .. }
        | Opcode::InstanceClosure { dst, .. }
        | Opcode::VirtualClosure { dst, .. }
        | Opcode::GetGlobal { dst, .. }
        | Opcode::Field { dst, .. }
        | Opcode::GetThis { dst, .. }
        | Opcode::DynGet { dst, .. }
        | Opcode::ToDyn { dst, .. }
        | Opcode::ToSFloat { dst, .. }
        | Opcode::ToUFloat { dst, .. }
        | Opcode::ToInt { dst, .. }
        | Opcode::SafeCast { dst, .. }
        | Opcode::UnsafeCast { dst, .. }
        | Opcode::ToVirtual { dst, .. }
        | Opcode::GetI8 { dst, .. }
        | Opcode::GetI16 { dst, .. }
        | Opcode::GetMem { dst, .. }
        | Opcode::GetArray { dst, .. }
        | Opcode::New { dst }
        | Opcode::ArraySize { dst, .. }
        | Opcode::Type { dst, .. }
        | Opcode::GetType { dst, .. }
        | Opcode::GetTID { dst, .. }
        | Opcode::Ref { dst, .. }
        | Opcode::Unref { dst, .. }
        | Opcode::MakeEnum { dst, .. }
        | Opcode::EnumAlloc { dst, .. }
        | Opcode::EnumIndex { dst, .. }
        | Opcode::EnumField { dst, .. }
        | Opcode::RefData { dst, .. }
        | Opcode::RefOffset { dst, .. } => *dst,
        _ => return None,
    })
}

/// The register an opcode reads as `src` (single-source ops).
fn op_src(op: &Opcode) -> Option<Reg> {
    Some(match op {
        Opcode::Mov { src, .. }
        | Opcode::Neg { src, .. }
        | Opcode::Not { src, .. }
        | Opcode::ToDyn { src, .. }
        | Opcode::ToSFloat { src, .. }
        | Opcode::ToUFloat { src, .. }
        | Opcode::ToInt { src, .. }
        | Opcode::SafeCast { src, .. }
        | Opcode::UnsafeCast { src, .. }
        | Opcode::ToVirtual { src, .. }
        | Opcode::Unref { src, .. }
        | Opcode::GetType { src, .. }
        | Opcode::GetTID { src, .. }
        | Opcode::RefData { src, .. }
        | Opcode::EnumIndex { value: src, .. }
        | Opcode::SetGlobal { src, .. }
        | Opcode::SetThis { src, .. }
        | Opcode::Ref { src, .. } => *src,
        _ => return None,
    })
}

/// Argument registers of a call, receiver included (`CallThis` reads it from
/// register 0), mirroring crashlink's `_call_args`.
fn call_args(op: &Opcode) -> Option<Vec<Reg>> {
    match op {
        Opcode::Call0 { .. } => Some(Vec::new()),
        Opcode::Call1 { arg0, .. } => Some(vec![*arg0]),
        Opcode::Call2 { arg0, arg1, .. } => Some(vec![*arg0, *arg1]),
        Opcode::Call3 { arg0, arg1, arg2, .. } => Some(vec![*arg0, *arg1, *arg2]),
        Opcode::Call4 {
            arg0, arg1, arg2, arg3, ..
        } => Some(vec![*arg0, *arg1, *arg2, *arg3]),
        Opcode::CallN { args, .. } => Some(args.clone()),
        Opcode::CallMethod { args, .. } => Some(args.clone()),
        Opcode::CallThis { args, .. } => {
            let mut out = Vec::with_capacity(args.len() + 1);
            out.push(Reg(0));
            out.extend_from_slice(args);
            Some(out)
        }
        _ => None,
    }
}

fn is_call(op: &Opcode) -> bool {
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
    )
}

/// Type of a register (bounds-checked).
fn reg_ty(func: &hlbc::types::Function, reg: Reg) -> Option<RefType> {
    func.regs.get(reg.0 as usize).copied()
}

/// Resolve a `RefFun` to its function, if it is one (not a native).
fn as_function<'a>(code: &'a Bytecode, fun: RefFun) -> Option<&'a hlbc::types::Function> {
    code.get(fun).as_fn()
}

/// `hlbc`'s `TypeObj.fields` is already flattened (parents first), so this is
/// a direct index — crashlink's `_field_name` chain walk collapses to it.
fn field_name(code: &Bytecode, obj: &hlbc::types::TypeObj, flat: usize) -> Option<String> {
    obj.fields.get(flat).map(|f| code.get(f.name).to_string())
}

/// The signature (`TypeFun`) of a function type ref.
fn fun_sig<'a>(code: &'a Bytecode, t: RefType) -> Option<&'a TypeFun> {
    t.as_fun(code)
}

/// Name of a type's definition, ported from `disasm.type_name`.
fn type_name(code: &Bytecode, ty: &Type) -> String {
    match ty {
        Type::Obj(obj) | Type::Struct(obj) => obj.name(code).to_string(),
        Type::Virtual { fields } => {
            let names: Vec<String> = fields.iter().map(|f| code.get(f.name).to_string()).collect();
            format!("Virtual[{}]", names.join(", "))
        }
        Type::Enum { name, .. } => {
            let n = code.get(*name);
            if !n.is_empty() {
                n.to_string()
            } else {
                // Anonymous capture context; crashlink names it by type index.
                match code.types.iter().position(|t| std::ptr::eq(t, ty)) {
                    Some(i) => format!("__ClosureCtx_{i}"),
                    None => "__ClosureCtx".to_string(),
                }
            }
        }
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
        Type::Fun(_) => "Fun".into(),
        Type::Array => "Array".into(),
        Type::Type => "TypeType".into(),
        Type::Ref(_) => "Ref".into(),
        Type::DynObj => "DynObj".into(),
        Type::Abstract { name } => code.get(*name).to_string(),
        Type::Null(_) => "Null".into(),
        Type::Method(_) => "Method".into(),
        Type::Packed(_) => "Packed".into(),
    }
}

/// Whether a type's last name component starts with `$` (static class half).
fn is_static_name(name: &str) -> bool {
    name.rsplit('.').next().is_some_and(|c| c.starts_with('$'))
}

/// crashlink `destaticify`: strip the `$` and a leading `_Module.` prefix.
fn destaticify(s: &str) -> String {
    let (path, class) = match s.rfind('.') {
        Some(i) => (&s[..i], &s[i + 1..]),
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

/// `disasm.type_to_haxe` (name-based half), plus the typedef-name inputs
/// `type_name` produces.
fn type_to_haxe(name: &str) -> String {
    if is_static_name(name) {
        return "Dynamic".into();
    }
    match name {
        "I32" => return "Int".into(),
        "F64" => return "Float".into(),
        "F32" => return "Single".into(),
        "U16" | "UI16" => return "hl.UI16".into(),
        "Bytes" => return "hl.Bytes".into(),
        "Dyn" | "DynObj" | "Fun" | "Null" => return "Dynamic".into(),
        "TypeType" => return "hl.Type".into(),
        "hl.Class" => return "Class<Dynamic>".into(),
        "hl.BaseType" => return "Dynamic".into(),
        "Array" => return "hl.NativeArray<Dynamic>".into(),
        _ => {}
    }
    if let Some(suffix) = name.strip_prefix("hl.types.ArrayBytes_") {
        let element = match suffix {
            "Int" => "Int",
            "Float" => "Float",
            "Bool" => "Bool",
            "hl_F32" | "Single" => "Single",
            "hl_UI16" => "hl.UI16",
            _ => "Dynamic",
        };
        return format!("Array<{element}>");
    }
    if name == "hl.types.ArrayObj" || name == "hl.types.ArrayDyn" {
        return "Array<Dynamic>".into();
    }
    if name == "haxe.ds.StringMap" || name == "haxe.ds.IntMap" {
        return format!("{name}<Dynamic>");
    }
    if name == "haxe.ds.ObjectMap" || name == "haxe.ds.EnumValueMap" {
        return format!("{name}<Dynamic,Dynamic>");
    }
    if let Some(params) = std_generic_params(name) {
        return format!(
            "{name}<{}>",
            std::iter::repeat("Dynamic")
                .take(params)
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    destaticify(name)
}

/// `disasm._STD_GENERIC_PARAMS`.
fn std_generic_params(name: &str) -> Option<usize> {
    Some(match name {
        "haxe.ds.BalancedTree" => 2,
        "haxe.ds.GenericCell"
        | "haxe.ds.GenericStack"
        | "haxe.ds.List"
        | "haxe.ds.Option"
        | "haxe.ds.TreeNode"
        | "haxe.IMap"
        | "haxe.iterators.ArrayIterator"
        | "haxe.iterators.ArrayKeyValueIterator"
        | "haxe.iterators.DynamicAccessIterator"
        | "haxe.iterators.DynamicAccessKeyValueIterator"
        | "hl.NativeArrayIterator"
        | "hl.NativeArrayKeyValueIterator"
        | "hl.types.ArrayObjIterator"
        | "hl.types.BytesIterator"
        | "sys.thread.Deque"
        | "sys.thread.Tls" => 1,
        "haxe.ds.Either" | "haxe.iterators.MapKeyValueIterator" => 2,
        _ => return None,
    })
}

/// `disasm._haxe_annotation` reduced to what type-argument recovery needs:
/// wrappers, erased arrays/maps and user classes. Virtual structures render
/// `Dynamic` (shape alone doesn't establish a source-level interface);
/// positions aren't special-cased; recursive-struct naming is the renderer's.
pub fn haxe_annotation(code: &Bytecode, ty: RefType) -> String {
    haxe_annotation_inner(code, ty, &mut HashSet::new())
}

fn haxe_annotation_inner(code: &Bytecode, ty: RefType, active: &mut HashSet<usize>) -> String {
    if !active.insert(ty.0) {
        return "Dynamic".into();
    }
    let out = match &code.types[ty.0] {
        Type::Fun(f) => {
            let args: Vec<String> = f
                .args
                .iter()
                .map(|a| haxe_annotation_inner(code, *a, active))
                .collect();
            let params = if args.is_empty() {
                "Void".to_string()
            } else {
                format!("({})", args.join(", "))
            };
            format!("{params} -> {}", haxe_annotation_inner(code, f.ret, active))
        }
        Type::Method(f) => {
            let _ = f;
            // hlbc folds Method into Fun's TypeFun; `type_name` reports
            // "Method" only for the typedef name. Keep parity with `Fun`.
            let f = match &code.types[ty.0] {
                Type::Method(f) | Type::Fun(f) => f,
                _ => unreachable!(),
            };
            let args: Vec<String> = f
                .args
                .iter()
                .map(|a| haxe_annotation_inner(code, *a, active))
                .collect();
            let params = if args.is_empty() {
                "Void".to_string()
            } else {
                format!("({})", args.join(", "))
            };
            format!("{params} -> {}", haxe_annotation_inner(code, f.ret, active))
        }
        Type::Packed(inner) => haxe_annotation_inner(code, *inner, active),
        Type::Ref(inner) => format!("hl.Ref<{}>", haxe_annotation_inner(code, *inner, active)),
        Type::Null(inner) => format!("Null<{}>", haxe_annotation_inner(code, *inner, active)),
        Type::Virtual { .. } => "Dynamic".into(),
        Type::Abstract { name } => {
            let n = code.get(*name).to_string();
            match n.as_str() {
                "ui_sentinel" => "hl.UI.Sentinel".into(),
                "uv_loop" => "hl.uv.Loop".into(),
                _ => format!("hl.Abstract<\"{n}\">"),
            }
        }
        Type::I64 => "hl.I64".into(),
        Type::UI8 => "hl.UI8".into(),
        other => {
            let name = type_name(code, other);
            if matches!(other, Type::Obj(_) | Type::Struct(_)) {
                let rendered = type_to_haxe(&name);
                format!("{rendered}{}", generic_arguments(code, ty))
            } else {
                type_to_haxe(&name)
            }
        }
    };
    active.remove(&ty.0);
    out
}

// ===========================================================================
// class generics: `recovery.typeargs.class_generics` + `disasm.generic_arguments`
// ===========================================================================
//
// HL erases a generic class's type arguments (`class Box<T> { var v:T }`
// stores `v` as `Dyn`), but the source still writes `Box<Int>` at every
// reference. crashlink recovers the parameters from opcode evidence: an
// unchecked cast of a slot read pins the type argument the view instantiates
// the class with, a parameter stored into / returned from a slot pins the
// slot to that parameter, and an override narrowing a `Dynamic` parameter
// adds evidence too. `generic_arguments` renders the recovered `<...>`;
// `haxe_annotation` calls it for every user-class type.
//
// Keys are `TypeObj` addresses where crashlink used `id(obj)`; result maps
// are keyed by the class's `code.types` index. This table is deliberately
// NOT part of [`Analysis`]: `haxe_annotation` (and therefore
// `generic_arguments`) runs *inside* `Analysis::new`'s scans, so reaching
// back into `with_analysis` would recurse. It gets its own per-thread cache
// keyed by `Bytecode` pointer, like [`CACHE`].

/// A place a generic class's type parameter is read or written
/// (crashlink `("field", owner, name)` / `("ret", owner, method)` /
/// `("arg", owner, method, index)`). `name`/`method` are bare member names.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum CGSlot {
    Field { owner: usize, name: String },
    Ret { owner: usize, method: String },
    Arg { owner: usize, method: String, index: u32 },
}

/// What a type parameter is inside a class body: another parameter's name,
/// a concrete `RefType`, or `None` for `Dynamic` (crashlink `ScopeEntry`).
#[derive(Debug, Clone)]
pub enum CGEntry {
    Name(String),
    Ty(RefType),
    Dyn,
}

/// crashlink `ClassGenerics`, keyed by class type index (`code.types`).
#[derive(Debug, Default)]
struct ClassGenerics {
    /// class ti -> type parameters it declares (pids).
    declared: HashMap<usize, Vec<usize>>,
    /// class ti -> what each in-scope pid is in its body.
    scope: HashMap<usize, HashMap<usize, CGEntry>>,
    /// class ti -> type arguments of its `extends` clause.
    supers: HashMap<usize, Vec<CGEntry>>,
    /// class ti -> type arguments of a reference to it (`None` -> `Dynamic`).
    args: HashMap<usize, Vec<Option<RefType>>>,
    /// slot -> type parameter.
    slots: HashMap<CGSlot, usize>,
    /// pid -> type parameter name.
    names: HashMap<usize, String>,
    /// `TypeObj` address -> first `code.types` index holding it.
    obj_ti: HashMap<usize, usize>,
}

fn cg_name(number: usize) -> String {
    if number == 0 {
        "T".to_string()
    } else {
        format!("T{number}")
    }
}

/// crashlink `_parent`: the `TypeObj` of `obj`'s superclass.
fn cg_parent<'a>(code: &'a Bytecode, obj: &'a TypeObj) -> Option<&'a TypeObj> {
    obj.super_
        .and_then(|s| code.types.get(s.0))
        .and_then(|t| t.get_type_obj())
}

/// crashlink `_chain`: `obj` and its ancestors, root first.
fn cg_chain<'a>(code: &'a Bytecode, obj: &'a TypeObj) -> Vec<&'a TypeObj> {
    let mut chain: Vec<&TypeObj> = Vec::new();
    let mut cur = Some(obj);
    while let Some(o) = cur {
        if chain.iter().any(|c| std::ptr::eq(*c, o)) {
            break;
        }
        chain.push(o);
        cur = cg_parent(code, o);
    }
    chain.reverse();
    chain
}

fn cg_is_dyn(code: &Bytecode, ty: RefType) -> bool {
    matches!(code.get(ty), Type::Dyn)
}

fn cg_obj_id(obj: &TypeObj) -> usize {
    obj as *const TypeObj as usize
}

/// crashlink `method_root`: the topmost class of `obj`'s chain declaring
/// `name`.
fn cg_method_root<'a>(code: &'a Bytecode, obj: &'a TypeObj, name: &str) -> Option<&'a TypeObj> {
    cg_chain(code, obj)
        .into_iter()
        .find(|c| cg_declares_method(code, c, name))
}

/// crashlink `_declares_method`: a proto or a function-typed own field
/// named `name`.
fn cg_declares_method(code: &Bytecode, obj: &TypeObj, name: &str) -> bool {
    obj.protos
        .iter()
        .any(|p| code.get(p.name).to_string() == name)
        || obj.own_fields.iter().any(|f| {
            code.get(f.name).to_string() == name
                && matches!(code.get(f.t), Type::Fun(_) | Type::Method(_))
        })
}

/// The signature (`TypeFun`, receiver included) of the method `obj` itself
/// declares as `name` (crashlink `_method_types`).
fn cg_method_types<'a>(code: &'a Bytecode, obj: &TypeObj, name: &str) -> Option<&'a TypeFun> {
    for proto in &obj.protos {
        if code.get(proto.name).to_string() == name {
            let f = proto.findex.as_fn(code)?;
            return f.t.as_fun(code);
        }
    }
    for (fid, findex) in &obj.bindings {
        // `binding.field` indexes the flattened field list (crashlink's
        // `resolve_fields`); `member in obj.fields` means any flattened
        // field here.
        let Some(field) = obj.fields.get(fid.0) else {
            continue;
        };
        if code.get(field.name).to_string() == name {
            let f = findex.as_fn(code)?;
            return f.t.as_fun(code);
        }
    }
    None
}

/// crashlink `_field_owner`: the class declaring flattened field `flat` of
/// `obj`, walking `obj` up (own fields counted per class).
fn cg_field_owner<'a>(code: &'a Bytecode, obj: &'a TypeObj, flat: usize) -> Option<&'a TypeObj> {
    let mut seen = 0usize;
    let mut cur = Some(obj);
    while let Some(o) = cur {
        seen += o.own_fields.len();
        if flat < seen {
            return Some(o);
        }
        cur = cg_parent(code, o);
    }
    None
}

/// crashlink `_user_classes`: non-static, non-std class objects.
fn cg_user_classes<'a>(code: &'a Bytecode) -> Vec<&'a TypeObj> {
    let mut out = Vec::new();
    for t in &code.types {
        let Some(obj) = t.get_type_obj() else { continue };
        let name = obj.name(code);
        if name.rsplit('.').next().is_some_and(|c| c.starts_with('$')) {
            continue;
        }
        if !is_static_obj(code, obj) && !is_std_class_obj(code, obj) {
            out.push(obj);
        }
    }
    out
}

/// crashlink `_compute_class_generics`'s `root_of`: the method-root class
/// ti of `name` in `ti`'s chain, cached in `roots`.
fn cg_root_ti(
    code: &Bytecode,
    owners: &HashMap<usize, &TypeObj>,
    obj_ti: &HashMap<usize, usize>,
    roots: &mut HashMap<(usize, String), Option<usize>>,
    ti: usize,
    name: &str,
) -> Option<usize> {
    let key = (ti, name.to_string());
    if let Some(r) = roots.get(&key) {
        return *r;
    }
    let r = owners
        .get(&ti)
        .copied()
        .and_then(|o| cg_method_root(code, o, name))
        .and_then(|o| obj_ti.get(&cg_obj_id(o)).copied());
    roots.insert(key, r);
    r
}

/// crashlink `recovery.typeargs._compute_class_generics`.
fn compute_class_generics(code: &Bytecode) -> ClassGenerics {
    // `pseudo.naming._method_registry` shape, same as `Analysis`'s: findex ->
    // (owner class ti, bare member name, is_instance). Protos are instance
    // methods; bindings take `!is_static`.
    let mut obj_ti: HashMap<usize, usize> = HashMap::new();
    for (i, t) in code.types.iter().enumerate() {
        if let Some(o) = t.get_type_obj() {
            obj_ti.entry(cg_obj_id(o)).or_insert(i);
        }
    }
    let mut registry: HashMap<usize, (usize, String, bool)> = HashMap::new();
    for (ti, t) in code.types.iter().enumerate() {
        let Some(obj) = t.get_type_obj() else { continue };
        let is_static = is_static_obj(code, obj);
        for p in &obj.protos {
            if as_function(code, p.findex).is_some() {
                registry.insert(p.findex.0, (ti, code.get(p.name).to_string(), !is_static));
            }
        }
        for (fid, findex) in &obj.bindings {
            if as_function(code, *findex).is_some() {
                if let Some(field) = obj.fields.get(fid.0) {
                    registry.insert(
                        findex.0,
                        (ti, code.get(field.name).to_string(), !is_static),
                    );
                }
            }
        }
    }

    let users = cg_user_classes(code);
    let user_tis: HashSet<usize> = users
        .iter()
        .filter_map(|o| obj_ti.get(&cg_obj_id(o)).copied())
        .collect();
    // owners: class ti -> &TypeObj for every class-like type (crashlink
    // `owners` held only users; `slot[1] not in owners` filtered to
    // user-owned slots — `user_tis` does that directly).
    let mut owners: HashMap<usize, &TypeObj> = HashMap::new();
    for (i, t) in code.types.iter().enumerate() {
        if let Some(o) = t.get_type_obj() {
            owners.entry(i).or_insert(o);
        }
    }

    // slot -> [(view class ti, type argument, read through `this`)]
    let mut evidence: HashMap<CGSlot, Vec<(usize, RefType, bool)>> = HashMap::new();
    // (view ti, slot): a read through `this` that isn't cast.
    let mut uncast: HashSet<(usize, CGSlot)> = HashSet::new();
    // (view ti, method name) -> method-root class ti.
    let mut roots: HashMap<(usize, String), Option<usize>> = HashMap::new();

    // `read_slot`: the class slot an op reads -> (view ti, slot, receiver).
    #[allow(clippy::too_many_arguments)]
    fn read_slot(
        code: &Bytecode,
        registry: &HashMap<usize, (usize, String, bool)>,
        user_tis: &HashSet<usize>,
        obj_ti: &HashMap<usize, usize>,
        roots: &mut HashMap<(usize, String), Option<usize>>,
        owners: &HashMap<usize, &TypeObj>,
        func: &hlbc::types::Function,
        op: &Opcode,
    ) -> Option<(usize, CGSlot, Reg)> {
        let mut receiver: Option<Reg> = None;
        let mut method: Option<String> = None;
        match op {
            Opcode::Field { obj, field, .. } => {
                receiver = Some(*obj);
                let r = receiver?;
                let view = code.get(reg_ty(func, r)?).get_type_obj()?;
                let view_ti = *obj_ti.get(&cg_obj_id(view))?;
                if !user_tis.contains(&view_ti) {
                    return None;
                }
                let fields = &view.fields;
                let index = field.0;
                if index >= fields.len() || !cg_is_dyn(code, fields[index].t) {
                    return None;
                }
                let owner = cg_field_owner(code, view, index)?;
                let owner_ti = *obj_ti.get(&cg_obj_id(owner))?;
                if !user_tis.contains(&owner_ti) {
                    return None;
                }
                let fname = code.get(fields[index].name).to_string();
                return Some((
                    view_ti,
                    CGSlot::Field {
                        owner: owner_ti,
                        name: fname,
                    },
                    r,
                ));
            }
            Opcode::GetThis { field, .. } => {
                let r = Reg(0);
                let view = code.get(reg_ty(func, r)?).get_type_obj()?;
                let view_ti = *obj_ti.get(&cg_obj_id(view))?;
                if !user_tis.contains(&view_ti) {
                    return None;
                }
                let fields = &view.fields;
                let index = field.0;
                if index >= fields.len() || !cg_is_dyn(code, fields[index].t) {
                    return None;
                }
                let owner = cg_field_owner(code, view, index)?;
                let owner_ti = *obj_ti.get(&cg_obj_id(owner))?;
                if !user_tis.contains(&owner_ti) {
                    return None;
                }
                let fname = code.get(fields[index].name).to_string();
                return Some((
                    view_ti,
                    CGSlot::Field {
                        owner: owner_ti,
                        name: fname,
                    },
                    r,
                ));
            }
            _ => {}
        }
        if matches!(
            op,
            Opcode::Call1 { .. }
                | Opcode::Call2 { .. }
                | Opcode::Call3 { .. }
                | Opcode::Call4 { .. }
                | Opcode::CallN { .. }
        ) {
            let fun = match op {
                Opcode::Call1 { fun, .. }
                | Opcode::Call2 { fun, .. }
                | Opcode::Call3 { fun, .. }
                | Opcode::Call4 { fun, .. }
                | Opcode::CallN { fun, .. } => *fun,
                _ => unreachable!(),
            };
            let entry = registry.get(&fun.0)?;
            if !entry.2 {
                return None;
            }
            receiver = call_args(op)?.first().copied();
            method = Some(entry.1.clone());
        } else if matches!(op, Opcode::CallMethod { .. } | Opcode::CallThis { .. }) {
            receiver = call_args(op)?.first().copied();
            let r = receiver?;
            let view = code.get(reg_ty(func, r)?).get_type_obj()?;
            if !user_tis.contains(obj_ti.get(&cg_obj_id(view))?) {
                return None;
            }
            let field = match op {
                Opcode::CallMethod { field, .. } | Opcode::CallThis { field, .. } => *field,
                _ => unreachable!(),
            };
            let proto = proto_by_pindex(code, view, field)?;
            method = Some(code.get(proto.name).to_string());
        } else {
            return None;
        }
        let method = method?;
        let r = receiver?;
        let view = code.get(reg_ty(func, r)?).get_type_obj()?;
        let view_ti = *obj_ti.get(&cg_obj_id(view))?;
        if !user_tis.contains(&view_ti) {
            return None;
        }
        let root_ti = cg_root_ti(code, owners, obj_ti, roots, view_ti, &method)?;
        if !user_tis.contains(&root_ti) {
            return None;
        }
        let root = owners.get(&root_ti).copied()?;
        let signature = cg_method_types(code, root, &method)?;
        if !cg_is_dyn(code, signature.ret) {
            return None;
        }
        Some((
            view_ti,
            CGSlot::Ret {
                owner: root_ti,
                method,
            },
            r,
        ))
    }

    // `stored_slot`: the slot of its own class a method's op stores into ->
    // (slot, source register).
    fn stored_slot(
        code: &Bytecode,
        user_tis: &HashSet<usize>,
        obj_ti: &HashMap<usize, usize>,
        this_obj: &TypeObj,
        op: &Opcode,
    ) -> Option<(CGSlot, Reg)> {
        let (flat, src) = match op {
            Opcode::SetThis { field, src } => (field.0, *src),
            Opcode::SetField { obj, field, src } if obj.0 == 0 => (field.0, *src),
            _ => return None,
        };
        let fields = &this_obj.fields;
        if flat >= fields.len() || !cg_is_dyn(code, fields[flat].t) {
            return None;
        }
        let owner = cg_field_owner(code, this_obj, flat)?;
        let owner_ti = *obj_ti.get(&cg_obj_id(owner))?;
        if !user_tis.contains(&owner_ti) {
            return None;
        }
        let fname = code.get(fields[flat].name).to_string();
        Some((
            CGSlot::Field {
                owner: owner_ti,
                name: fname,
            },
            src,
        ))
    }

    // `is_foreign`: the value a register holds at op `i` couldn't be of a
    // type parameter.
    fn is_foreign(
        code: &Bytecode,
        func: &hlbc::types::Function,
        targets: &HashSet<usize>,
        i: usize,
        reg: Reg,
    ) -> bool {
        let Some(t) = func.regs.get(reg.0 as usize).copied() else {
            return true;
        };
        if !cg_is_dyn(code, t) {
            return true;
        }
        let ops = &func.ops;
        let mut j = i as i64 - 1;
        while j >= 0 {
            let ju = j as usize;
            if targets.contains(&(ju + 1)) {
                break;
            }
            let writer = &ops[ju];
            if op_dst(writer).is_some_and(|d| d == reg) {
                if matches!(writer, Opcode::ToDyn { .. } | Opcode::GetArray { .. }) {
                    return true;
                }
                if let Some(args) = call_args(writer) {
                    // An empty arg list can't be the erased-array call.
                    let Some(&first) = args.first() else {
                        return false;
                    };
                    if let Some(rt) = func.regs.get(first.0 as usize).copied() {
                        if let Some(o) = code.get(rt).get_type_obj() {
                            return obj_name(code, rt)
                                .is_some_and(|n| n.starts_with("hl.types.Array"));
                        }
                    }
                }
                return false;
            }
            j -= 1;
        }
        false
    }

    // (class ti, slot): a value a class's own methods store into a slot
    // that a type parameter couldn't hold.
    let mut foreign: HashSet<(usize, CGSlot)> = HashSet::new();
    // (method slot, field slot): a parameter a method stores into a field,
    // or the field it returns.
    let mut aliases: Vec<(CGSlot, CGSlot)> = Vec::new();
    // slot -> [(view ti, type)]: reads converted with a checked cast.
    let mut checked: HashMap<CGSlot, Vec<(usize, RefType)>> = HashMap::new();

    for func in &code.functions {
        let ops = &func.ops;
        let mut targets: HashSet<usize> = HashSet::new();
        for (i, op) in ops.iter().enumerate() {
            match op {
                Opcode::JTrue { offset, .. }
                | Opcode::JFalse { offset, .. }
                | Opcode::JNull { offset, .. }
                | Opcode::JNotNull { offset, .. }
                | Opcode::JSLt { offset, .. }
                | Opcode::JSGte { offset, .. }
                | Opcode::JSGt { offset, .. }
                | Opcode::JSLte { offset, .. }
                | Opcode::JULt { offset, .. }
                | Opcode::JUGte { offset, .. }
                | Opcode::JNotLt { offset, .. }
                | Opcode::JNotGte { offset, .. }
                | Opcode::JEq { offset, .. }
                | Opcode::JNotEq { offset, .. }
                | Opcode::JAlways { offset }
                | Opcode::Trap { offset, .. } => {
                    let k = i as i64 + *offset as i64 + 1;
                    if k >= 0 {
                        targets.insert(k as usize);
                    }
                }
                Opcode::Switch { offsets, end, .. } => {
                    targets.insert(i + 1);
                    for o in offsets {
                        let k = i as i64 + *o as i64 + 1;
                        if k >= 0 {
                            targets.insert(k as usize);
                        }
                    }
                    let k = i as i64 + *end as i64 + 1;
                    if k >= 0 {
                        targets.insert(k as usize);
                    }
                }
                _ => {}
            }
        }
        let this_ti = func
            .regs
            .first()
            .and_then(|t| code.get(*t).get_type_obj())
            .and_then(|o| obj_ti.get(&cg_obj_id(o)).copied());
        let this_obj = this_ti.and_then(|ti| owners.get(&ti).copied());
        let entry = registry.get(&func.findex.0).cloned();
        let is_method =
            this_ti.is_some_and(|ti| entry.as_ref().is_some_and(|(oti, _, inst)| *inst && *oti == ti));
        // crashlink `owns_this`: an instance method, or a `__constructor__`
        // binding (constructors are bound on the static half).
        let owns_this =
            is_method || entry.as_ref().is_some_and(|(_, n, _)| n == "__constructor__");
        // crashlink: the `("ret", root, method)` slot this method's `Dynamic`
        // return stands for.
        let mut returned: Option<CGSlot> = None;
        if is_method {
            if let (Some((_, ref mname, _)), Some(ti)) = (entry.as_ref(), this_ti) {
                let root_ti = cg_root_ti(code, &owners, &obj_ti, &mut roots, ti, mname);
                if let Some(rt) = root_ti {
                    if let Some(root) = owners.get(&rt).copied() {
                        if let Some(sig) = cg_method_types(code, root, mname) {
                            if cg_is_dyn(code, sig.ret) {
                                returned = Some(CGSlot::Ret {
                                    owner: rt,
                                    method: mname.clone(),
                                });
                            }
                        }
                    }
                }
            }
        }
        for (i, op) in ops.iter().enumerate() {
            if owns_this {
                if let Some(o) = this_obj {
                    if let Some((slot, src)) = stored_slot(code, &user_tis, &obj_ti, o, op) {
                        // A parameter stored as it came in is the type of
                        // the field it fills.
                        if is_method {
                            if let Some((_, ref mname, _)) = entry {
                                let param = src.0 as usize;
                                if let Some(fun_type) = func.t.as_fun(code) {
                                    if param >= 1
                                        && param < fun_type.args.len()
                                        && !ops[..i]
                                            .iter()
                                            .any(|w| op_dst(w).is_some_and(|d| d == src))
                                    {
                                        if let Some(rt) = this_ti.and_then(|ti| {
                                            cg_root_ti(code, &owners, &obj_ti, &mut roots, ti, mname)
                                        }) {
                                            aliases.push((
                                                CGSlot::Arg {
                                                    owner: rt,
                                                    method: mname.clone(),
                                                    index: (param - 1) as u32,
                                                },
                                                slot,
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                    } else if let Opcode::Ret { ret } = op {
                        if let Some(slot) = returned.clone() {
                            let given = *ret;
                            if let Some(fun_type) = func.t.as_fun(code) {
                                let g = given.0 as usize;
                                if g >= 1
                                    && g < fun_type.args.len()
                                    && !ops[..i]
                                        .iter()
                                        .any(|w| op_dst(w).is_some_and(|d| d == given))
                                {
                                    if let Some((_, ref mname, _)) = entry {
                                        if let Some(rt) = this_ti.and_then(|ti| {
                                            cg_root_ti(code, &owners, &obj_ti, &mut roots, ti, mname)
                                        }) {
                                            aliases.push((
                                                slot.clone(),
                                                CGSlot::Arg {
                                                    owner: rt,
                                                    method: mname.clone(),
                                                    index: (g - 1) as u32,
                                                },
                                            ));
                                        }
                                    }
                                }
                            }
                            // What a method returns straight from one of its
                            // class's fields has the field's type.
                            for k in (0..i).rev() {
                                if targets.contains(&(k + 1)) {
                                    break;
                                }
                                let writer = &ops[k];
                                if op_dst(writer).is_some_and(|d| d == given) {
                                    if let Some((_vti, vslot, vrecv)) = read_slot(
                                        code,
                                        &registry,
                                        &user_tis,
                                        &obj_ti,
                                        &mut roots,
                                        &owners,
                                        func,
                                        writer,
                                    ) {
                                        if matches!(vslot, CGSlot::Field { .. }) && vrecv.0 == 0 {
                                            aliases.push((slot.clone(), vslot));
                                        }
                                    }
                                    break;
                                }
                            }
                        }
                    }
                    // A value a class's own methods store into a slot that a
                    // type parameter couldn't hold.
                    if let Some((slot, src)) = stored_slot(code, &user_tis, &obj_ti, o, op) {
                        if is_foreign(code, func, &targets, i, src) {
                            if let Some(oti) = this_ti {
                                foreign.insert((oti, slot));
                            }
                        }
                    }
                }
            }
            let Some(dst) = op_dst(op) else { continue };
            let Some((view_ti, slot, receiver)) = read_slot(
                code,
                &registry,
                &user_tis,
                &obj_ti,
                &mut roots,
                &owners,
                func,
                op,
            ) else {
                continue;
            };
            let through_this = owns_this && receiver.0 == 0;
            // A cast of `dst` before the next write/branch.
            let mut cast: Option<(bool, RefType)> = None;
            for j in (i + 1)..ops.len() {
                if targets.contains(&j) {
                    break;
                }
                let later = &ops[j];
                match later {
                    Opcode::UnsafeCast { src, dst: cdst }
                    | Opcode::SafeCast { src, dst: cdst } => {
                        if *src == dst {
                            if let Some(t) = reg_ty(func, *cdst) {
                                cast = Some((matches!(later, Opcode::UnsafeCast { .. }), t));
                            }
                            break;
                        }
                    }
                    _ => {
                        if op_dst(later).is_some_and(|d| d == dst) {
                            break;
                        }
                    }
                }
            }
            if let Some((is_unsafe, cast_ty)) = cast {
                if !cg_is_dyn(code, cast_ty) {
                    if is_unsafe {
                        evidence
                            .entry(slot)
                            .or_default()
                            .push((view_ti, cast_ty, through_this));
                    } else {
                        checked.entry(slot).or_default().push((view_ti, cast_ty));
                    }
                }
            } else if through_this {
                uncast.insert((view_ti, slot));
            }
        }
    }

    // An override narrowing a parameter its root declares `Dynamic`.
    for obj in &users {
        let Some(&oti) = obj_ti.get(&cg_obj_id(obj)) else { continue };
        let mut methods: Vec<(String, Option<&hlbc::types::Function>)> = obj
            .protos
            .iter()
            .map(|p| (code.get(p.name).to_string(), p.findex.as_fn(code)))
            .collect();
        for (fid, findex) in &obj.bindings {
            if let Some(field) = obj.fields.get(fid.0) {
                methods.push((code.get(field.name).to_string(), findex.as_fn(code)));
            }
        }
        for (name, f) in methods {
            let Some(f) = f else { continue };
            let Some(root) = cg_method_root(code, obj, &name) else { continue };
            let Some(&rt) = obj_ti.get(&cg_obj_id(root)) else { continue };
            if rt == oti || !user_tis.contains(&rt) {
                continue;
            }
            let Some(root_sig) = cg_method_types(code, root, &name) else { continue };
            let Some(own_sig) = f.t.as_fun(code) else { continue };
            if own_sig.args.len() != root_sig.args.len() {
                continue;
            }
            for index in 1..own_sig.args.len() {
                let arg = own_sig.args[index];
                if cg_is_dyn(code, root_sig.args[index]) && !cg_is_dyn(code, arg) {
                    evidence
                        .entry(CGSlot::Arg {
                            owner: rt,
                            method: name.clone(),
                            index: (index - 1) as u32,
                        })
                        .or_default()
                        .push((oti, arg, true));
                }
            }
        }
    }

    // children: parent class ti -> child class tis.
    let mut children: HashMap<usize, Vec<usize>> = HashMap::new();
    for obj in &users {
        let Some(&cti) = obj_ti.get(&cg_obj_id(obj)) else { continue };
        if let Some(p) = cg_parent(code, obj) {
            if let Some(&pti) = obj_ti.get(&cg_obj_id(p)) {
                children.entry(pti).or_default().push(cti);
            }
        }
    }
    fn subtree(start: usize, children: &HashMap<usize, Vec<usize>>) -> HashSet<usize> {
        let mut found = HashSet::new();
        let mut pending = vec![start];
        while let Some(c) = pending.pop() {
            if found.insert(c) {
                if let Some(ch) = children.get(&c) {
                    pending.extend(ch.iter().copied());
                }
            }
        }
        found
    }

    // Deterministic order: chain length, then ti.
    let mut order: Vec<(&TypeObj, usize)> = users
        .iter()
        .filter_map(|o| obj_ti.get(&cg_obj_id(o)).map(|ti| (*o, *ti)))
        .collect();
    order.sort_by_key(|(o, ti)| (cg_chain(code, o).len(), *ti));

    let mut failed: HashSet<CGSlot> = HashSet::new();
    let result = loop {
        let mut result = ClassGenerics::default();
        result.obj_ti = obj_ti.clone();
        let mut retry: HashSet<CGSlot> = HashSet::new();
        // Group each owner's evidenced slots into type parameters.
        // owner ti -> [(pid, combined view ti -> type)]
        let mut owned: HashMap<usize, Vec<(usize, HashMap<usize, RefType>)>> = HashMap::new();
        let mut pid_slots: HashMap<usize, Vec<CGSlot>> = HashMap::new();
        let mut next_pid = 0usize;
        let mut ev_slots: Vec<CGSlot> = evidence.keys().cloned().collect();
        ev_slots.sort();
        for slot in ev_slots {
            if failed.contains(&slot) {
                continue;
            }
            let owner = match &slot {
                CGSlot::Field { owner, .. }
                | CGSlot::Ret { owner, .. }
                | CGSlot::Arg { owner, .. } => *owner,
            };
            if !user_tis.contains(&owner) {
                continue;
            }
            let mut views: HashMap<usize, RefType> = HashMap::new();
            let mut conflict = false;
            for (view, typ, _) in evidence.get(&slot).map(Vec::as_slice).unwrap_or(&[]) {
                match views.entry(*view) {
                    std::collections::hash_map::Entry::Vacant(e) => {
                        e.insert(*typ);
                    }
                    std::collections::hash_map::Entry::Occupied(e) => {
                        if *e.get() != *typ {
                            conflict = true;
                        }
                    }
                }
            }
            for (view, typ) in checked.get(&slot).into_iter().flatten() {
                match views.entry(*view) {
                    std::collections::hash_map::Entry::Vacant(e) => {
                        e.insert(*typ);
                    }
                    std::collections::hash_map::Entry::Occupied(e) => {
                        if *e.get() != *typ {
                            conflict = true;
                        }
                    }
                }
            }
            if conflict {
                retry.insert(slot);
                continue;
            }
            let groups = owned.entry(owner).or_default();
            let mut placed = false;
            for (pid, combined) in groups.iter_mut() {
                if views.iter().all(|(v, t)| combined.get(v) == Some(t)) {
                    for (v, t) in &views {
                        combined.insert(*v, *t);
                    }
                    pid_slots.entry(*pid).or_default().push(slot.clone());
                    placed = true;
                    break;
                }
            }
            if !placed {
                let pid = next_pid;
                next_pid += 1;
                pid_slots.entry(pid).or_default().push(slot.clone());
                groups.push((pid, views));
            }
        }
        if !retry.is_empty() {
            failed.extend(retry.iter().cloned());
            continue;
        }
        for (pid, slots) in &pid_slots {
            for slot in slots {
                result.slots.insert(slot.clone(), *pid);
            }
        }
        // Propagate aliases to a fixpoint.
        loop {
            let mut changed = false;
            for (method_slot, field_slot) in &aliases {
                if failed.contains(field_slot) || failed.contains(method_slot) {
                    continue;
                }
                match (result.slots.get(field_slot), result.slots.get(method_slot)) {
                    (Some(&fs), None) => {
                        result.slots.insert(method_slot.clone(), fs);
                        changed = true;
                    }
                    (None, Some(&ms)) => {
                        result.slots.insert(field_slot.clone(), ms);
                        changed = true;
                    }
                    _ => {}
                }
            }
            if !changed {
                break;
            }
        }

        fn agreed(
            pid: usize,
            among: &HashSet<usize>,
            pid_slots: &HashMap<usize, Vec<CGSlot>>,
            evidence: &HashMap<CGSlot, Vec<(usize, RefType, bool)>>,
        ) -> (Option<RefType>, bool) {
            let mut value: Option<RefType> = None;
            for slot in pid_slots.get(&pid).map(Vec::as_slice).unwrap_or(&[]) {
                for (view, typ, _) in evidence.get(slot).map(Vec::as_slice).unwrap_or(&[]) {
                    if among.contains(view) {
                        match value {
                            None => value = Some(*typ),
                            Some(v) if v == *typ => {}
                            _ => return (None, false),
                        }
                    }
                }
            }
            (value, true)
        }

        for (obj, oti) in &order {
            let oti = *oti;
            let parent_ti = cg_parent(code, obj)
                .and_then(|p| obj_ti.get(&cg_obj_id(p)).copied());
            let inherited: Vec<usize> = parent_ti
                .and_then(|p| result.declared.get(&p).cloned())
                .unwrap_or_default();
            let mut scope: HashMap<usize, CGEntry> = parent_ti
                .and_then(|p| result.scope.get(&p).cloned())
                .unwrap_or_default();
            let mut forwarded: Vec<usize> = Vec::new();
            if !inherited.is_empty() {
                let below = subtree(oti, &children);
                let mut closed: HashMap<usize, Option<RefType>> = HashMap::new();
                let mut needs_open = false;
                for &pid in &inherited {
                    let (mut value, ok) = agreed(pid, &below, &pid_slots, &evidence);
                    if ok && value.is_none() {
                        // Nothing below reads the slot: the class takes the
                        // one type every read of it elsewhere agrees on,
                        // which a `Dynamic` argument would not unify with.
                        let everywhere: HashSet<usize> = pid_slots
                            .get(&pid)
                            .map(|slots| {
                                slots
                                    .iter()
                                    .flat_map(|s| {
                                        evidence
                                            .get(s)
                                            .map(Vec::as_slice)
                                            .unwrap_or(&[])
                                            .iter()
                                            .map(|(v, _, _)| *v)
                                    })
                                    .collect()
                            })
                            .unwrap_or_default();
                        let (wide, wide_ok) = agreed(pid, &everywhere, &pid_slots, &evidence);
                        if wide_ok {
                            value = wide;
                        }
                    }
                    closed.insert(pid, value);
                    if !ok {
                        needs_open = true;
                    } else if value.is_some()
                        && pid_slots.get(&pid).is_some_and(|slots| {
                            slots.iter().any(|s| {
                                below.iter().any(|v| uncast.contains(&(*v, s.clone())))
                            })
                        })
                    {
                        needs_open = true;
                    }
                }
                if needs_open {
                    forwarded = inherited.clone();
                    result.supers.insert(
                        oti,
                        inherited
                            .iter()
                            .map(|pid| scope.get(pid).cloned().unwrap_or(CGEntry::Dyn))
                            .collect(),
                    );
                } else {
                    result.supers.insert(
                        oti,
                        inherited
                            .iter()
                            .map(|pid| match closed.get(pid) {
                                Some(Some(t)) => CGEntry::Ty(*t),
                                _ => CGEntry::Dyn,
                            })
                            .collect(),
                    );
                    for (pid, v) in closed {
                        scope.insert(
                            pid,
                            match v {
                                Some(t) => CGEntry::Ty(t),
                                None => CGEntry::Dyn,
                            },
                        );
                    }
                }
            }
            let mut own: Vec<usize> = pid_slots
                .iter()
                .filter(|(_, slots)| {
                    slots.first().is_some_and(|s| match s {
                        CGSlot::Field { owner, .. }
                        | CGSlot::Ret { owner, .. }
                        | CGSlot::Arg { owner, .. } => *owner == oti,
                    })
                })
                .map(|(pid, _)| *pid)
                .collect();
            own.sort_unstable();
            for (k, &pid) in own.iter().enumerate() {
                let pname = cg_name(forwarded.len() + k);
                result.names.insert(pid, pname.clone());
                scope.insert(pid, CGEntry::Name(pname));
            }
            let mut declared = forwarded.clone();
            declared.extend(own.iter().copied());
            result.scope.insert(oti, scope);
            for &pid in &declared {
                if pid_slots.get(&pid).is_some_and(|slots| {
                    slots.iter().any(|s| foreign.contains(&(oti, s.clone())))
                }) {
                    for slot in pid_slots.get(&pid).into_iter().flatten() {
                        retry.insert(slot.clone());
                    }
                }
            }
            if !declared.is_empty() {
                result.declared.insert(oti, declared.clone());
                let mut args = Vec::new();
                let among: HashSet<usize> = HashSet::from([oti]);
                for &pid in &declared {
                    let (value, ok) = agreed(pid, &among, &pid_slots, &evidence);
                    if !ok {
                        for slot in pid_slots.get(&pid).into_iter().flatten() {
                            retry.insert(slot.clone());
                        }
                    }
                    args.push(value);
                }
                result.args.insert(oti, args);
            }
        }
        if retry.is_empty() {
            break result;
        }
        failed.extend(retry.iter().cloned());
    };
    result
}

thread_local! {
    /// Per-thread `code._class_generics` cache, keyed by `Bytecode`
    /// pointer (same scheme as [`CACHE`]).
    static CG_CACHE: RefCell<HashMap<usize, std::rc::Rc<ClassGenerics>>> =
        RefCell::new(HashMap::new());
}

fn class_generics(code: &Bytecode) -> std::rc::Rc<ClassGenerics> {
    CG_CACHE.with(|c| {
        let ptr = code as *const Bytecode as usize;
        if let Some(hit) = c.borrow().get(&ptr) {
            return hit.clone();
        }
        let cg = std::rc::Rc::new(compute_class_generics(code));
        c.borrow_mut().insert(ptr, cg.clone());
        cg
    })
}

/// `disasm.generic_arguments`: the `<...>` a reference to a generic user
/// class is written with, else `""`. The class's recovered type arguments
/// render through [`haxe_annotation`] (`Dynamic` for `None`).
fn generic_arguments(code: &Bytecode, ty: RefType) -> String {
    let Some(obj) = code.get(ty).get_type_obj() else {
        return String::new();
    };
    let oid = cg_obj_id(obj);
    let cg = class_generics(code);
    let Some(&ti) = cg.obj_ti.get(&oid) else {
        return String::new();
    };
    let Some(args) = cg.args.get(&ti) else {
        return String::new();
    };
    let rendered: Vec<String> = args
        .iter()
        .map(|a| match a {
            None => "Dynamic".to_string(),
            Some(t) => haxe_annotation(code, *t),
        })
        .collect();
    format!("<{}>", rendered.join(", "))
}

// ---------------------------------------------------------------------------
// Public accessors for class-declaration rendering (render/class.rs)
// ---------------------------------------------------------------------------

/// The class's declared type-parameter names for its `class Name<T, ...>`
/// header (crashlink `ClassGenerics.params`). Empty when `obj` declares no
/// type parameters.
pub fn class_generic_params(code: &Bytecode, obj: &TypeObj) -> Vec<String> {
    let cg = class_generics(code);
    let Some(&ti) = cg.obj_ti.get(&cg_obj_id(obj)) else {
        return Vec::new();
    };
    cg.declared
        .get(&ti)
        .map(|pids| {
            pids.iter()
                .map(|pid| cg.names.get(pid).cloned().unwrap_or_else(|| cg_name(*pid)))
                .collect()
        })
        .unwrap_or_default()
}

/// The type arguments of `obj`'s `extends` clause, rendered for the header's
/// `extends Super<A, B>` (crashlink `generic.supers` + `_scope_text`). Empty
/// when there is no recovered super-argument list.
pub fn class_generic_supers(code: &Bytecode, obj: &TypeObj) -> Vec<String> {
    let cg = class_generics(code);
    let Some(&ti) = cg.obj_ti.get(&cg_obj_id(obj)) else {
        return Vec::new();
    };
    cg.supers
        .get(&ti)
        .map(|entries| entries.iter().map(|e| cg_entry_text(code, e)).collect())
        .unwrap_or_default()
}

/// What a class-body slot is inside `obj`'s body, as a rendered type, when it
/// is a type parameter (crashlink `ClassGenerics.slot_in` + `_scope_text`).
/// `slot` is a [`CGSlot`]; returns `None` when the slot isn't a type
/// parameter in `obj`'s scope.
pub fn class_generic_slot_in(
    code: &Bytecode,
    obj: &TypeObj,
    slot: &CGSlot,
) -> Option<String> {
    let cg = class_generics(code);
    let pid = *cg.slots.get(slot)?;
    let &ti = cg.obj_ti.get(&cg_obj_id(obj))?;
    let scope = cg.scope.get(&ti)?;
    scope.get(&pid).map(|e| cg_entry_text(code, e))
}

/// Render a [`CGEntry`] to its Haxe type-parameter text (`_scope_text`).
fn cg_entry_text(code: &Bytecode, e: &CGEntry) -> String {
    match e {
        CGEntry::Name(n) => n.clone(),
        CGEntry::Ty(t) => haxe_annotation(code, *t),
        CGEntry::Dyn => "Dynamic".to_string(),
    }
}

/// The [`CGSlot`] for a field, for [`class_generic_slot_in`]
/// (crashlink `("field", id(owner), name)`).
pub fn cg_field_slot(owner: &TypeObj, field_name: &str) -> CGSlot {
    CGSlot::Field {
        owner: cg_obj_id(owner),
        name: field_name.to_string(),
    }
}

/// The [`CGSlot`] for a method's return, for [`class_generic_slot_in`]
/// (crashlink `("ret", id(owner), method)`).
pub fn cg_ret_slot(owner: &TypeObj, method_name: &str) -> CGSlot {
    CGSlot::Ret {
        owner: cg_obj_id(owner),
        method: method_name.to_string(),
    }
}

/// The [`CGSlot`] for a method's `index`-th argument, for
/// [`class_generic_slot_in`] (crashlink `("arg", id(owner), method, index)`).
pub fn cg_arg_slot(owner: &TypeObj, method_name: &str, index: u32) -> CGSlot {
    CGSlot::Arg {
        owner: cg_obj_id(owner),
        method: method_name.to_string(),
        index,
    }
}

// ===========================================================================
// shared per-image analysis cache
// ===========================================================================

/// Per function: parameter variables (signature arg index -> variable
/// number), the return variable (`None` if it doesn't return one), and the
/// fields each variable's constraint `T:{var field:Type}` names.
type Variables = (
    HashMap<usize, usize>,
    Option<usize>,
    HashMap<usize, HashMap<String, (RefType, bool)>>,
);

/// A map-flow node: register (split by register web when reused), return, or
/// object field.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum MapNode {
    /// (`findex`, reg, web). `web` is -1 for an unsplit register or the
    /// parameter web, -2 when the web is unknown, else a web id.
    Reg { findex: usize, reg: usize, web: i64 },
    /// A function's return value.
    Ret { findex: usize },
    /// An object field slot: (owner Obj type index, field's own index).
    Field { owner: usize, slot: usize },
}

struct Analysis {
    variables: HashMap<usize, Variables>,
    elements: HashMap<(usize, usize), String>,
    /// `compute_values` is the expensive whole-image scan; run it lazily on
    /// first `value_type` so analyses that never need map values skip it.
    map_values: std::sync::OnceLock<HashMap<MapNode, String>>,
    enum_params: HashSet<(usize, usize)>,
    /// findex -> (owner Obj type index, member name, is_instance) — crashlink's
    /// `_method_registry`, derived from `TypeObj` protos/bindings.
    method_registry: HashMap<usize, (usize, String, bool)>,
    /// Cached `full_func_name` / `partial_func_name` per findex.
    full_names: HashMap<usize, String>,
    partial_names: HashMap<usize, String>,
}

thread_local! {
    /// Analyses are expensive (whole-image scans); cache per `Bytecode`.
    /// Keyed by pointer: `Bytecode` isn't `Arc`, so a `Weak` can't hold it;
    /// the entry is rebuilt whenever the pointer differs.
    static CACHE: RefCell<Option<(usize, Analysis)>> = const { RefCell::new(None) };
    /// Depth of `compute_*` scans running on this thread. A nested
    /// `Analysis::new` reached from inside a scan (rayon work-stealing can
    /// surface one) runs its scans sequentially, bounding recursion.
    static ANALYSIS_DEPTH: Cell<u32> = const { Cell::new(0) };
}

/// True while a `compute_*` scan is already running on this thread.
fn scan_nested() -> bool {
    ANALYSIS_DEPTH.with(|d| d.get() > 0)
}

/// RAII depth marker for [`ANALYSIS_DEPTH`].
struct ScanDepth;

impl ScanDepth {
    fn enter() -> ScanDepth {
        ANALYSIS_DEPTH.with(|d| d.set(d.get() + 1));
        ScanDepth
    }
}

impl Drop for ScanDepth {
    fn drop(&mut self) {
        let _ = ANALYSIS_DEPTH.try_with(|d| d.set(d.get().saturating_sub(1)));
    }
}

fn with_analysis<R>(code: &Bytecode, f: impl FnOnce(&Analysis) -> R) -> R {
    let ptr = code as *const Bytecode as usize;
    let cached = CACHE.with(|c| c.borrow().as_ref().is_some_and(|(p, _)| *p == ptr));
    if !cached {
        // Build outside the cache borrow: `Analysis::new` runs whole-image
        // scans that must not hold (or re-enter) the `RefCell`.
        let analysis = Analysis::new(code);
        CACHE.with(|c| {
            let mut slot = c.borrow_mut();
            // A nested build may have won the race; analyses of the same
            // `Bytecode` are identical, so either entry is fine.
            if slot.as_ref().map(|(p, _)| *p) != Some(ptr) {
                *slot = Some((ptr, analysis));
            }
        });
    }
    CACHE.with(|c| f(&c.borrow().as_ref().unwrap().1))
}

impl Analysis {
    fn new(code: &Bytecode) -> Analysis {
        let mut a = Analysis {
            variables: HashMap::new(),
            elements: HashMap::new(),
            map_values: std::sync::OnceLock::new(),
            enum_params: HashSet::new(),
            method_registry: HashMap::new(),
            full_names: HashMap::new(),
            partial_names: HashMap::new(),
        };
        a.build_names(code);
        a.build_method_registry(code);
        a.variables = compute_variables(code, &a.full_names, &a.partial_names);
        a.elements = compute_elements(code, &a.full_names);
        a.enum_params = enum_parameters(code);
        a
    }

    /// Cache the two name forms per findex in one pass over `code.types`
    /// (first match wins, protos before bindings within each type — the same
    /// order the per-findex scans used), then fill natives and `<none>`.
    fn build_names(&mut self, code: &Bytecode) {
        for t in &code.types {
            let Some(obj) = t.get_type_obj() else { continue };
            let owner = obj.name(code);
            for p in &obj.protos {
                if !matches!(code.get(p.findex), FunPtr::Fun(_)) {
                    continue;
                }
                let member = || code.get(p.name).to_string();
                self.partial_names
                    .entry(p.findex.0)
                    .or_insert_with(member);
                self.full_names.entry(p.findex.0).or_insert_with(|| {
                    format!("{}.{}", owner, code.get(p.name))
                });
            }
            for (fid, findex) in &obj.bindings {
                if !matches!(code.get(*findex), FunPtr::Fun(_)) {
                    continue;
                }
                let Some(field) = obj.fields.get(fid.0) else { continue };
                let member = || code.get(field.name).to_string();
                self.partial_names
                    .entry(findex.0)
                    .or_insert_with(member);
                self.full_names.entry(findex.0).or_insert_with(|| {
                    format!("{}.{}", owner, code.get(field.name))
                });
            }
        }
        for i in 0..code.findex_max() {
            if self.full_names.contains_key(&i) {
                continue;
            }
            match code.get(RefFun(i)) {
                FunPtr::Native(n) => {
                    self.full_names
                        .insert(i, format!("{}.{}", code.get(n.lib), code.get(n.name)));
                    self.partial_names.insert(i, code.get(n.name).to_string());
                }
                _ => {
                    self.full_names.insert(i, "<none>".to_string());
                    self.partial_names.insert(i, "<none>".to_string());
                }
            }
        }
    }

    /// `_method_registry`: findex -> (Obj type index, member name,
    /// is_instance). Protos are instance methods; bindings are not.
    fn build_method_registry(&mut self, code: &Bytecode) {
        for (ti, t) in code.types.iter().enumerate() {
            let Some(obj) = t.get_type_obj() else { continue };
            let is_static = is_static_obj(code, obj);
            for p in &obj.protos {
                if as_function(code, p.findex).is_some() {
                    self.method_registry.insert(
                        p.findex.0,
                        (ti, code.get(p.name).to_string(), !is_static),
                    );
                }
            }
            for (fid, findex) in &obj.bindings {
                if as_function(code, *findex).is_some() {
                    if let Some(field) = obj.fields.get(fid.0) {
                        self.method_registry.insert(
                            findex.0,
                            (ti, code.get(field.name).to_string(), !is_static),
                        );
                    }
                }
            }
        }
    }
}

/// `Obj.is_static`: the `$`-prefixed name half.
fn is_static_obj(code: &Bytecode, obj: &hlbc::types::TypeObj) -> bool {
    is_static_name(&obj.name(code))
}

/// crashlink `_is_std_class_obj`, approximated with `TypeObj::is_from_std`
/// plus the explicit memberless-class name check for `Math`.
fn is_std_class_obj(code: &Bytecode, obj: &hlbc::types::TypeObj) -> bool {
    if destaticify(&obj.name(code)) == "Math" {
        return true;
    }
    obj.is_from_std(code)
}

// ---------------------------------------------------------------------------
// union-find over usize keys
// ---------------------------------------------------------------------------

fn uf_find(parent: &mut HashMap<usize, usize>, mut x: usize) -> usize {
    let mut root = x;
    while let Some(&p) = parent.get(&root) {
        if p == root {
            break;
        }
        root = p;
    }
    while let Some(&p) = parent.get(&x) {
        if p == x || p == root {
            break;
        }
        parent.insert(x, root);
        x = p;
    }
    parent.entry(x).or_insert(x);
    root
}

fn uf_union(parent: &mut HashMap<usize, usize>, a: usize, b: usize) {
    let ra = uf_find(parent, a);
    let rb = uf_find(parent, b);
    parent.insert(ra, rb);
}

// ===========================================================================
// generics: a function's own type parameters
// ===========================================================================

/// crashlink `_evidence`: True if the register a call reads was filled by a
/// conversion made for a type variable (boxing or cast, non-Dynamic result).
/// For an `Array<T>` parameter it is a cast of a typed array to it.
fn evidence(
    code: &Bytecode,
    caller: &hlbc::types::Function,
    op_index: usize,
    reg: Reg,
    array: bool,
) -> bool {
    let mut current = reg.0 as usize;
    let mut i = op_index;
    while i > 0 {
        i -= 1;
        let w = &caller.ops[i];
        let Some(dst) = op_dst(w) else { continue };
        if dst.0 as usize != current {
            continue;
        }
        if let Opcode::Mov { src, .. } = w {
            // The conversion filled the register this copy was made from.
            current = src.0 as usize;
            continue;
        }
        if array {
            let Opcode::SafeCast { src, .. } = w else { return false };
            let Some(t) = reg_ty(caller, *src) else { return false };
            return matches!(
                obj_name(code, t).as_deref(),
                Some(
                    "hl.types.ArrayObj"
                        | "hl.types.ArrayBytes_Int"
                        | "hl.types.ArrayBytes_Float"
                        | "hl.types.ArrayBytes_Bool"
                        | "hl.types.ArrayBytes_hl_F32"
                        | "hl.types.ArrayBytes_hl_UI16"
                )
            );
        }
        return matches!(op_name(w), "ToDyn" | "SafeCast");
    }
    false
}

/// crashlink `_array_name`: name of an Obj type, if it is one.
fn obj_name(code: &Bytecode, index: RefType) -> Option<String> {
    match code.get(index) {
        Type::Obj(obj) => Some(obj.name(code).to_string()),
        _ => None,
    }
}

/// crashlink `_returned_parameter`.
fn returned_parameter(
    func: &hlbc::types::Function,
    parameters: &[usize],
) -> Option<usize> {
    let mut returned: Option<usize> = None;
    for op in &func.ops {
        if let Opcode::Ret { ret } = op {
            let r = ret.0 as usize;
            if returned.is_some_and(|p| p != r) {
                return None;
            }
            returned = Some(r);
        }
    }
    let reg = returned?;
    if !parameters.contains(&reg) {
        return None;
    }
    // The parameter must never be written.
    for op in &func.ops {
        if op_dst(op).is_some_and(|d| d.0 as usize == reg) {
            return None;
        }
    }
    Some(reg)
}

/// crashlink `_result_is_cast`.
fn result_is_cast(caller: &hlbc::types::Function, op_index: usize) -> bool {
    let Some(dst) = op_dst(&caller.ops[op_index]) else {
        return false;
    };
    if op_index + 1 >= caller.ops.len() {
        return false;
    }
    matches!(&caller.ops[op_index + 1], Opcode::SafeCast { src, .. } if *src == dst)
}

/// crashlink `_result_is_unsafely_cast`.
fn result_is_unsafely_cast(caller: &hlbc::types::Function, op_index: usize) -> bool {
    let Some(dst) = op_dst(&caller.ops[op_index]) else {
        return false;
    };
    if op_index + 1 >= caller.ops.len() {
        return false;
    }
    matches!(&caller.ops[op_index + 1], Opcode::UnsafeCast { src, .. } if *src == dst)
}

/// crashlink `_constrained_fields`: typed fields a body reads/writes on each
/// Dynamic parameter (a `T:{var field:Type}` constraint).
fn constrained_fields(
    code: &Bytecode,
    func: &hlbc::types::Function,
    params: &[usize],
) -> HashMap<usize, HashMap<String, (RefType, bool)>> {
    let mut fields: HashMap<usize, HashMap<String, (RefType, bool)>> = HashMap::new();
    let written: HashSet<usize> = func
        .ops
        .iter()
        .filter_map(op_dst)
        .map(|d| d.0 as usize)
        .collect();
    for op in &func.ops {
        let (reg, typ, stored) = match op {
            Opcode::DynGet { obj, dst, .. } => (*obj, reg_ty(func, *dst), false),
            Opcode::DynSet { obj, src, .. } => (*obj, reg_ty(func, *src), true),
            _ => continue,
        };
        let Some(typ) = typ else { continue };
        let r = reg.0 as usize;
        if !params.contains(&r) || written.contains(&r) {
            continue;
        }
        if matches!(code.get(typ), &Type::Dyn) {
            continue;
        }
        let field = match op {
            Opcode::DynGet { field, .. } | Opcode::DynSet { field, .. } => *field,
            _ => unreachable!(),
        };
        let name = code.get(field).to_string();
        let entry = fields.entry(r).or_default();
        let known = entry.get(&name).copied();
        entry.insert(name, (typ, stored || known.is_some_and(|(_, w)| w)));
    }
    fields
}

/// crashlink `_compute_variables`.
fn compute_variables(
    code: &Bytecode,
    full_names: &HashMap<usize, String>,
    partial_names: &HashMap<usize, String>,
) -> HashMap<usize, Variables> {
    // callers_of: findex -> [(caller findex, op index)] — the CALL/CALL_VIRTUAL
    // subset of crashlink's xref index.
    let mut callers: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
    for func in &code.functions {
        for (i, op) in func.ops.iter().enumerate() {
            let findex = match op {
                Opcode::Call0 { fun, .. }
                | Opcode::Call1 { fun, .. }
                | Opcode::Call2 { fun, .. }
                | Opcode::Call3 { fun, .. }
                | Opcode::Call4 { fun, .. }
                | Opcode::CallN { fun, .. } => Some(fun.0),
                Opcode::CallMethod { field, args, .. } | Opcode::CallThis { field, args, .. } => {
                    let recv = if matches!(op, Opcode::CallThis { .. }) {
                        Some(Reg(0))
                    } else {
                        args.first().copied()
                    };
                    recv.and_then(|r| {
                        reg_ty(func, r).and_then(|t| {
                            if let Type::Obj(obj) = code.get(t) {
                                proto_by_pindex(code, obj, *field).map(|p| p.findex.0)
                            } else {
                                None
                            }
                        })
                    })
                }
                _ => None,
            };
            if let Some(f) = findex {
                callers.entry(f).or_default().push((func.findex.0, i));
            }
        }
    }

    fn name_of<'a>(names: &'a HashMap<usize, String>, f: RefFun) -> &'a str {
        names.get(&f.0).map(|s| s.as_str()).unwrap_or("<none>")
    }

    let scan = |func: &hlbc::types::Function| -> Option<(usize, Variables)> {
        let Some(sig) = fun_sig(code, func.t) else {
            return None;
        };
        // A constructor's type variables are its class's, not its own.
        if name_of(partial_names, func.findex) == "__constructor__" {
            return None;
        }
        let arrays: HashSet<usize> = sig
            .args
            .iter()
            .enumerate()
            .filter(|(_, a)| obj_name(code, **a).as_deref() == Some("hl.types.ArrayDyn"))
            .map(|(i, _)| i)
            .collect();
        let returns_dyn = matches!(code.get(sig.ret), Type::Dyn);
        let dyn_params: Vec<usize> = sig
            .args
            .iter()
            .enumerate()
            .filter(|(i, a)| matches!(code.get(**a), Type::Dyn) || arrays.contains(i))
            .map(|(i, _)| i)
            .collect();
        if dyn_params.is_empty() && !returns_dyn {
            return None;
        }
        let mut parent: HashMap<usize, usize> = dyn_params.iter().map(|&i| (i, i)).collect();

        let mut evidenced: HashSet<usize> = HashSet::new();
        let mut result_cast = false;
        let mut free_cast = false;
        let returned = if returns_dyn {
            returned_parameter(func, &dyn_params)
        } else {
            None
        };
        if let Some(calls) = callers.get(&func.findex.0) {
            for &(caller_findex, op_index) in calls {
                let Some(caller) = as_function(code, RefFun(caller_findex)) else {
                    continue;
                };
                let op = &caller.ops[op_index];
                let Some(args) = call_args(op) else { continue };
                if args.len() != sig.args.len() {
                    continue;
                }
                let reg_type = |p: usize| -> Option<RefType> { reg_ty(caller, args[p]) };
                let fed: Vec<usize> = dyn_params
                    .iter()
                    .copied()
                    .filter(|&p| {
                        reg_type(p).is_some_and(|t| !matches!(code.get(t), Type::Dyn))
                            && evidence(code, caller, op_index, args[p], arrays.contains(&p))
                    })
                    .collect();
                for &p in &fed {
                    evidenced.insert(p);
                    for &q in &dyn_params {
                        if reg_type(q) == reg_type(p) {
                            uf_union(&mut parent, q, p);
                        }
                    }
                }
                result_cast |= returned.is_some() && result_is_cast(caller, op_index);
                free_cast |= returns_dyn && result_is_unsafely_cast(caller, op_index);
            }
        }
        let constrained = constrained_fields(code, func, &dyn_params);
        evidenced.extend(constrained.keys().copied());
        let mut roots: HashSet<usize> = evidenced
            .iter()
            .map(|&e| uf_find(&mut parent, e))
            .collect();
        if result_cast {
            if let Some(r) = returned {
                roots.insert(uf_find(&mut parent, r));
            }
        }
        if roots.is_empty() && !free_cast {
            return None;
        }
        let mut groups: HashMap<usize, usize> = HashMap::new();
        let mut numbered: HashMap<usize, usize> = HashMap::new();
        for &p in &dyn_params {
            let r = uf_find(&mut parent, p);
            if roots.contains(&r) {
                let next = groups.len();
                let g = *groups.entry(r).or_insert(next);
                numbered.insert(p, g);
            }
        }
        let returned_variable = if let Some(r) = returned {
            numbered.get(&r).copied()
        } else if free_cast {
            Some(groups.len())
        } else {
            None
        };
        let mut constraints: HashMap<usize, HashMap<String, (RefType, bool)>> = HashMap::new();
        for (&p, named) in &constrained {
            if let Some(&n) = numbered.get(&p) {
                constraints.entry(n).or_default().extend(named.iter().map(|(k, v)| (k.clone(), *v)));
            }
        }
        Some((
            func.findex.0,
            (numbered, returned_variable, constraints),
        ))
    };

    let nested = scan_nested();
    let _depth = ScanDepth::enter();
    let scanned: Vec<(usize, Variables)> = if nested {
        code.functions.iter().filter_map(&scan).collect()
    } else {
        code.functions
            .par_iter()
            .filter_map(|f| {
                let _g = ScanDepth::enter();
                scan(f)
            })
            .collect()
    };
    scanned.into_iter().collect()
}

/// crashlink `type_variables`: signature arg index (receiver included) of
/// each type-variable parameter -> variable number.
pub fn type_variables(code: &Bytecode, func: RefFun) -> HashMap<usize, usize> {
    with_analysis(code, |a| {
        a.variables
            .get(&func.0)
            .map(|(m, _, _)| m.clone())
            .unwrap_or_default()
    })
}

/// crashlink `return_variable`: the type variable a function returns
/// unchanged, when it returns one of its parameters.
pub fn return_variable(code: &Bytecode, func: RefFun) -> Option<usize> {
    with_analysis(code, |a| a.variables.get(&func.0).and_then(|(_, r, _)| *r))
}

/// crashlink `constraints`: per type variable, the typed fields its body
/// uses: name -> (type, written).
pub fn constraints(
    code: &Bytecode,
    func: RefFun,
) -> HashMap<usize, HashMap<String, (RefType, bool)>> {
    with_analysis(code, |a| {
        a.variables
            .get(&func.0)
            .map(|(_, _, c)| c.clone())
            .unwrap_or_default()
    })
}

// ===========================================================================
// enumparams: parameters that hold an `Enum<T>`
// ===========================================================================

/// crashlink `_is_enum_object`: a global typed with an enum's static class.
fn is_enum_object(code: &Bytecode, global_index: usize, enum_names: &HashSet<String>) -> bool {
    let Some(&g) = code.globals.get(global_index) else { return false };
    let Type::Obj(obj) = code.get(g) else { return false };
    // `is_static` in crashlink = global index > 0.
    if obj.global.0 == 0 {
        return false;
    }
    let name = obj.name(code);
    enum_names.contains(&name.replace('$', ""))
}

/// crashlink `_enum_parameters`: (callee findex, arg position) pairs where
/// every direct call passes an enum runtime object. Only Call1..CallN count
/// (crashlink's match excludes CallMethod/CallThis/Call0).
fn enum_parameters(code: &Bytecode) -> HashSet<(usize, usize)> {
    let enum_names: HashSet<String> = code
        .types
        .iter()
        .filter_map(|t| match t {
            Type::Enum { name, .. } => Some(code.get(*name).to_string().replace('$', "")),
            _ => None,
        })
        .collect();
    let scan = |func: &hlbc::types::Function| {
        let mut enum_args = HashSet::new();
        let mut other_args = HashSet::new();
        let mut last_def: HashMap<usize, &Opcode> = HashMap::new();
        for op in &func.ops {
            let args: Option<(usize, Vec<Reg>)> = match op {
                Opcode::Call1 { fun, arg0, .. } => Some((fun.0, vec![*arg0])),
                Opcode::Call2 { fun, arg0, arg1, .. } => {
                    Some((fun.0, vec![*arg0, *arg1]))
                }
                Opcode::Call3 { fun, arg0, arg1, arg2, .. } => {
                    Some((fun.0, vec![*arg0, *arg1, *arg2]))
                }
                Opcode::Call4 {
                    fun,
                    arg0,
                    arg1,
                    arg2,
                    arg3,
                    ..
                } => Some((fun.0, vec![*arg0, *arg1, *arg2, *arg3])),
                Opcode::CallN { fun, args, .. } => Some((fun.0, args.clone())),
                _ => None,
            };
            if let Some((callee, args)) = args {
                for (position, reg) in args.iter().enumerate() {
                    let source = last_def.get(&(reg.0 as usize));
                    let key = (callee, position);
                    let is_enum = source.is_some_and(|s| {
                        matches!(s, Opcode::GetGlobal { global, .. }
                            if is_enum_object(code, global.0, &enum_names))
                    });
                    if is_enum {
                        enum_args.insert(key);
                    } else {
                        other_args.insert(key);
                    }
                }
            }
            if let Some(d) = op_dst(op) {
                last_def.insert(d.0 as usize, op);
            }
        }
        (enum_args, other_args)
    };
    let nested = scan_nested();
    let _depth = ScanDepth::enter();
    let scanned: Vec<(HashSet<(usize, usize)>, HashSet<(usize, usize)>)> = if nested {
        code.functions.iter().map(&scan).collect()
    } else {
        code.functions
            .par_iter()
            .map(|f| {
                let _g = ScanDepth::enter();
                scan(f)
            })
            .collect()
    };
    let mut enum_args = HashSet::new();
    let mut other_args = HashSet::new();
    for (f_enum, f_other) in scanned {
        enum_args.extend(f_enum);
        other_args.extend(f_other);
    }
    enum_args.difference(&other_args).copied().collect()
}

/// crashlink `is_enum_parameter`: whether every direct call of `findex`
/// passes an enum runtime object as argument `position`.
pub fn is_enum_parameter(code: &Bytecode, findex: usize, position: usize) -> bool {
    with_analysis(code, |a| a.enum_params.contains(&(findex, position)))
}

// ===========================================================================
// arrayelems: element type of an erased `Array<T>` in a register
// ===========================================================================

const ERASED_ARRAYS: [&str; 2] = ["hl.types.ArrayObj", "hl.types.ArrayDyn"];

fn is_array_type(code: &Bytecode, t: RefType) -> bool {
    match code.get(t) {
        Type::Obj(o) => ERASED_ARRAYS.contains(&&*o.name(code)),
        _ => false,
    }
}

fn is_array_obj(code: &Bytecode, t: RefType) -> bool {
    match code.get(t) {
        Type::Obj(o) => &*o.name(code) == "hl.types.ArrayObj",
        _ => false,
    }
}

/// crashlink `element_name`: the annotation of a register's type when it can
/// name an array element type, else `None`.
fn element_name(code: &Bytecode, ty: RefType) -> Option<String> {
    match code.get(ty) {
        Type::Void
        | Type::UI8
        | Type::UI16
        | Type::I32
        | Type::I64
        | Type::F32
        | Type::F64
        | Type::Bool
        | Type::Dyn
        | Type::Bytes
        | Type::Array
        | Type::Type
        | Type::DynObj
        | Type::Ref(_)
        | Type::Null(_)
        | Type::Packed(_) => return None,
        _ => {}
    }
    if is_array_obj(code, ty) || is_array_dyn(code, ty) {
        return None;
    }
    let ann = haxe_annotation(code, ty);
    if ann == "Dynamic" {
        None
    } else {
        Some(ann)
    }
}

fn is_array_dyn(code: &Bytecode, t: RefType) -> bool {
    match code.get(t) {
        Type::Obj(o) => &*o.name(code) == "hl.types.ArrayDyn",
        _ => false,
    }
}

/// `last_writer`: the last op before `at` writing `reg`.
fn last_writer<'a>(ops: &'a [Opcode], reg: usize, before: usize) -> Option<&'a Opcode> {
    let mut i = before;
    while i > 0 {
        i -= 1;
        if op_dst(&ops[i]).is_some_and(|d| d.0 as usize == reg) {
            return Some(&ops[i]);
        }
    }
    None
}

/// crashlink `stored_name`: annotation a stored value gives the element type.
fn stored_name(
    code: &Bytecode,
    func: &hlbc::types::Function,
    reg: Reg,
    at: usize,
) -> Option<String> {
    let typ = reg_ty(func, reg)?;
    if let Some(annotation) = element_name(code, typ) {
        if let Type::Obj(o) = code.get(typ) {
            let trusted = last_writer(&func.ops, reg.0 as usize, at)
                .is_some_and(|w| matches!(w, Opcode::UnsafeCast { .. }));
            if o.super_.is_some() && !trusted {
                return None;
            }
        }
        return Some(annotation);
    }
    if matches!(code.get(typ), &Type::Dyn) {
        if let Some(Opcode::ToDyn { src, .. }) = last_writer(&func.ops, reg.0 as usize, at) {
            if let Some(source) = reg_ty(func, *src) {
                if matches!(
                    code.get(source),
                    Type::I32 | Type::F32 | Type::F64 | Type::Bool
                ) {
                    return Some(format!("Null<{}>", haxe_annotation(code, source)));
                }
            }
        }
    }
    None
}

/// crashlink `followed_conversion`: the conversion a `Mov` chain starting at
/// the value produced by op `at` (register `reg`) ends in, if any.
fn followed_conversion<'a>(ops: &'a [Opcode], at: usize, reg: Reg) -> Option<&'a Opcode> {
    let mut current = reg;
    for nxt in ops.iter().skip(at + 1) {
        if let Opcode::Mov { src, dst } = nxt {
            if *src == current {
                current = *dst;
                continue;
            }
        }
        if op_src(nxt) == Some(current) {
            return match nxt {
                Opcode::UnsafeCast { .. } | Opcode::ToVirtual { .. } | Opcode::SafeCast { .. } => {
                    Some(nxt)
                }
                _ => None,
            };
        }
        return None;
    }
    None
}

/// crashlink `_from_std_array_code`: the op makes an array by the std's own
/// code (returns the element type its caller names).
fn from_std_array_code(code: &Bytecode, full_names: &HashMap<usize, String>, op: &Opcode) -> bool {
    match op {
        Opcode::New { .. } | Opcode::Null { .. } | Opcode::Type { .. } => return true,
        _ => {}
    }
    let Some(fun) = (match op {
        Opcode::Call0 { fun, .. }
        | Opcode::Call1 { fun, .. }
        | Opcode::Call2 { fun, .. }
        | Opcode::Call3 { fun, .. }
        | Opcode::Call4 { fun, .. }
        | Opcode::CallN { fun, .. } => Some(*fun),
        _ => None,
    }) else {
        return false;
    };
    if as_function(code, fun).is_none() {
        return true; // native: crashlink returns True for non-Function
    }
    let name = full_names.get(&fun.0).map(|s| s.as_str()).unwrap_or("<none>");
    name.starts_with("hl.types.") || name == "<none>"
}

/// crashlink `_compute_elements`: (findex, reg) -> element annotation.
fn compute_elements(
    code: &Bytecode,
    full_names: &HashMap<usize, String>,
) -> HashMap<(usize, usize), String> {
    let array_types: HashSet<usize> = code
        .types
        .iter()
        .enumerate()
        .filter(|(_, t)| match t {
            Type::Obj(o) => ERASED_ARRAYS.contains(&&*o.name(code)),
            _ => false,
        })
        .map(|(i, _)| i)
        .collect();
    if array_types.is_empty() {
        return HashMap::new();
    }
    let scan = |func: &hlbc::types::Function| -> HashMap<(usize, usize), String> {
        let mut out = HashMap::new();
        let regs = &func.regs;
        if !regs.iter().any(|r| array_types.contains(&r.0)) {
            return out;
        }
        let mut parent: HashMap<usize, usize> = HashMap::new();
        let mut evidence_map: HashMap<usize, HashSet<String>> = HashMap::new();
        let mut nested: Vec<(usize, usize)> = Vec::new();
        let mut backing: HashMap<usize, usize> = HashMap::new();
        let mut poisoned: HashSet<usize> = HashSet::new();
        let ops = &func.ops;

        // Registers that something other than a copy also writes.
        let mut reused: HashSet<usize> = HashSet::new();
        for op in ops {
            if let Some(d) = op_dst(op) {
                let r = d.0 as usize;
                if op_name(op) != "Mov"
                    && regs.get(r).is_some_and(|t| array_types.contains(&t.0))
                {
                    reused.insert(r);
                }
            }
        }

        for (index, op) in ops.iter().enumerate() {
            let name = op_name(op);
            if let Some(written) = op_dst(op) {
                let wr = written.0 as usize;
                if regs.get(wr).is_some_and(|t| array_types.contains(&t.0))
                    && name != "Mov"
                    && name != "SafeCast"
                    && name != "UnsafeCast"
                    && !from_std_array_code(code, full_names, op)
                {
                    poisoned.insert(wr);
                }
            }
            match op {
                Opcode::Mov { dst, src } => {
                    let (d, s) = (dst.0 as usize, src.0 as usize);
                    if regs.get(d).is_some_and(|t| array_types.contains(&t.0))
                        && regs.get(s).is_some_and(|t| array_types.contains(&t.0))
                        && !reused.contains(&d)
                    {
                        uf_union(&mut parent, d, s);
                    }
                }
                Opcode::Field { dst, obj, field } => {
                    let (d, o) = (dst.0 as usize, obj.0 as usize);
                    if regs.get(o).is_some_and(|t| array_types.contains(&t.0)) {
                        if let Some(Type::Obj(owner)) = regs.get(o).map(|t| code.get(*t)) {
                            if field_name(code, &owner, field.0).as_deref() == Some("array") {
                                backing.insert(d, o);
                            }
                        }
                    }
                }
                Opcode::GetArray { dst, array, .. } => {
                    let a = array.0 as usize;
                    if let Some(&owner) = backing.get(&a) {
                        let Some(follow) = followed_conversion(ops, index, *dst) else {
                            continue;
                        };
                        let fdst = op_dst(follow).unwrap();
                        if regs
                            .get(fdst.0 as usize)
                            .is_some_and(|t| array_types.contains(&t.0))
                            && matches!(
                                follow,
                                Opcode::SafeCast { .. } | Opcode::UnsafeCast { .. }
                            )
                        {
                            nested.push((owner, fdst.0 as usize));
                            continue;
                        }
                        if matches!(follow, Opcode::SafeCast { .. }) {
                            continue;
                        }
                        if let Some(ann) = reg_ty(func, fdst).and_then(|t| element_name(code, t)) {
                            evidence_map.entry(owner).or_default().insert(ann);
                        }
                    }
                }
                Opcode::SetArray { array, src, .. } => {
                    let a = array.0 as usize;
                    if let Some(&owner) = backing.get(&a) {
                        if let Some(stored) = stored_name(code, func, *src, index) {
                            evidence_map.entry(owner).or_default().insert(stored);
                        }
                    }
                }
                _ if is_call(op) => {
                    let Some(args) = call_args(op) else { continue };
                    if args.is_empty() {
                        continue;
                    }
                    if !regs
                        .get(args[0].0 as usize)
                        .is_some_and(|t| array_types.contains(&t.0))
                    {
                        continue;
                    }
                    let callee = match op {
                        Opcode::Call0 { fun, .. }
                        | Opcode::Call1 { fun, .. }
                        | Opcode::Call2 { fun, .. }
                        | Opcode::Call3 { fun, .. }
                        | Opcode::Call4 { fun, .. }
                        | Opcode::CallN { fun, .. } => Some(*fun),
                        _ => None,
                    };
                    let cname = callee
                        .and_then(|f| full_names.get(&f.0))
                        .map(|s| s.as_str())
                        .unwrap_or("");
                    let mut value_at = None;
                    if (cname == "hl.types.ArrayObj.push" || cname == "hl.types.ArrayObj.unshift")
                        && args.len() >= 2
                    {
                        value_at = Some(args[1]);
                    } else if cname == "hl.types.ArrayObj.insert" && args.len() >= 3 {
                        value_at = Some(args[2]);
                    }
                    if let Some(v) = value_at {
                        if let Some(stored) = stored_name(code, func, v, index) {
                            evidence_map
                                .entry(args[0].0 as usize)
                                .or_default()
                                .insert(stored);
                        }
                    } else if (cname == "hl.types.ArrayObj.pop" || cname == "hl.types.ArrayObj.shift")
                        && op_dst(op).is_some()
                    {
                        if let Some(follow) = followed_conversion(ops, index, op_dst(op).unwrap()) {
                            let fdst = op_dst(follow).unwrap();
                            if regs
                                .get(fdst.0 as usize)
                                .is_some_and(|t| array_types.contains(&t.0))
                            {
                                nested.push((args[0].0 as usize, fdst.0 as usize));
                            } else if let Some(popped) =
                                reg_ty(func, fdst).and_then(|t| element_name(code, t))
                            {
                                evidence_map
                                    .entry(args[0].0 as usize)
                                    .or_default()
                                    .insert(popped);
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        let solve = |parent: &mut HashMap<usize, usize>,
                     evidence: &HashMap<usize, HashSet<String>>|
         -> HashMap<usize, HashSet<String>> {
            let mut solved: HashMap<usize, HashSet<String>> = HashMap::new();
            for (reg, names) in evidence {
                let root = uf_find(parent, *reg);
                solved
                    .entry(root)
                    .or_default()
                    .extend(names.iter().cloned());
            }
            solved
        };
        let mut solved = solve(&mut parent, &evidence_map);
        let unrefinable: HashSet<usize> = poisoned
            .iter()
            .map(|r| uf_find(&mut parent, *r))
            .collect();
        for _ in 0..3 {
            for &(outer, inner) in &nested {
                let inner_root = uf_find(&mut parent, inner);
                if let Some(names) = solved.get(&inner_root) {
                    if names.len() == 1 {
                        let ann = format!("Array<{}>", names.iter().next().unwrap());
                        evidence_map.entry(outer).or_default().insert(ann);
                    }
                }
            }
            solved = solve(&mut parent, &evidence_map);
        }
        for &reg in parent.keys().copied().collect::<Vec<_>>().iter() {
            let root = uf_find(&mut parent, reg);
            if let Some(names) = solved.get(&root) {
                if names.len() == 1
                    && regs.get(reg).is_some_and(|t| array_types.contains(&t.0))
                    && !unrefinable.contains(&root)
                {
                    out.insert((func.findex.0, reg), names.iter().next().unwrap().clone());
                }
            }
        }
        out
    };

    let nested = scan_nested();
    let _depth = ScanDepth::enter();
    let scanned: Vec<HashMap<(usize, usize), String>> = if nested {
        code.functions.iter().map(&scan).collect()
    } else {
        code.functions
            .par_iter()
            .map(|f| {
                let _g = ScanDepth::enter();
                scan(f)
            })
            .collect()
    };
    let mut result = HashMap::new();
    for part in scanned {
        result.extend(part);
    }
    result
}

/// crashlink `element_type`: the element annotation of the `ArrayObj` in
/// register `reg` of `func`, if its reads agree on one.
pub fn element_type(code: &Bytecode, func: RefFun, reg: usize) -> Option<String> {
    with_analysis(code, |a| a.elements.get(&(func.0, reg)).cloned())
}

/// Whether `s` fullmatches crashlink's `(Array<)+Dynamic>+`.
fn erased_array_ann(s: &str) -> bool {
    let mut rest = s;
    let mut opens = 0usize;
    while let Some(r) = rest.strip_prefix("Array<") {
        opens += 1;
        rest = r;
    }
    if opens == 0 {
        return false;
    }
    rest.strip_prefix("Dynamic")
        .is_some_and(|r| !r.is_empty() && r.chars().all(|c| c == '>'))
}

/// crashlink `refine_array`: `Array<Dynamic>` (each array of arrays nested)
/// with the recovered element type.
pub fn refine_array(annotation: &str, element: Option<&str>) -> String {
    let Some(element) = element else {
        return annotation.to_string();
    };
    if !erased_array_ann(annotation) {
        return annotation.to_string();
    }
    let refined = format!("Array<{element}>");
    if refined.matches("Array<").count() == annotation.matches("Array<").count() {
        refined
    } else {
        annotation.to_string()
    }
}

// ===========================================================================
// arrayflavor / optionalparams
// ===========================================================================

/// crashlink `array_flavor`: which erased array register `reg` holds.
pub fn array_flavor(
    code: &Bytecode,
    func: &hlbc::types::Function,
    reg: usize,
) -> Option<&'static str> {
    let typ = reg_ty(func, Reg(reg as u32))?;
    match code.get(typ) {
        Type::Obj(o) => {
            let n = o.name(code);
            if n == "hl.types.ArrayObj" {
                Some("obj")
            } else if n == "hl.types.ArrayDyn" {
                Some("dyn")
            } else if n.starts_with("hl.types.ArrayBytes_") {
                Some("bytes")
            } else {
                None
            }
        }
        Type::Array => Some("native"),
        _ => None,
    }
}

/// crashlink `OptionalParameter`.
#[derive(Debug, Clone)]
pub struct OptionalParameter {
    /// Index into the signature's args, receiver included.
    pub index: usize,
    /// "ref" | "boxed" | "reference".
    pub shape: &'static str,
    /// The parameter type as the erased signature renders it.
    pub annotation: String,
    /// The type of the value it carries.
    pub value_annotation: String,
    /// That value's nullable spelling.
    pub nullable_annotation: String,
    /// The leading null-test prologue loads a constant.
    pub has_default: bool,
    /// Op index of the default load, if any.
    pub default_op_index: Option<usize>,
}

fn ty_kind_is_basic(code: &Bytecode, t: RefType) -> bool {
    matches!(
        code.get(t),
        Type::UI8 | Type::UI16 | Type::I32 | Type::I64 | Type::F32 | Type::F64 | Type::Bool
    )
}

/// crashlink `optional_parameters`.
pub fn optional_parameters(
    code: &Bytecode,
    func: &hlbc::types::Function,
) -> HashMap<usize, OptionalParameter> {
    let Some(sig) = fun_sig(code, func.t) else {
        return HashMap::new();
    };
    let arity = sig.args.len();
    // (shape, value_ann, nullable_ann, declared_ann)
    let mut shapes: HashMap<usize, (&'static str, String, String, String)> = HashMap::new();
    for idx in 0..arity {
        let arg = sig.args[idx];
        let declared = haxe_annotation(code, arg);
        match code.get(arg) {
            Type::Ref(inner) => {
                let value = haxe_annotation(code, *inner);
                let nullable = if ty_kind_is_basic(code, *inner) {
                    format!("Null<{value}>")
                } else {
                    value.clone()
                };
                shapes.insert(idx, ("ref", value, nullable, declared));
            }
            Type::Null(inner) => {
                let value = haxe_annotation(code, *inner);
                shapes.insert(idx, ("boxed", value, declared.clone(), declared));
            }
            _ => {
                shapes.insert(idx, ("reference", declared.clone(), declared.clone(), declared));
            }
        }
    }
    let ops = &func.ops;
    let mut found: HashMap<usize, usize> = HashMap::new();
    let mut index = 0usize;
    while index < ops.len() {
        let Opcode::JNotNull { reg, offset } = &ops[index] else {
            break;
        };
        if *offset != 2 {
            break;
        }
        let param = reg.0 as usize;
        if param >= arity || found.contains_key(&param) {
            break;
        }
        if shapes.get(&param).is_some_and(|s| s.0 == "ref") {
            if index + 3 >= ops.len() {
                break;
            }
            let (load, skip, unref) = (&ops[index + 1], &ops[index + 2], &ops[index + 3]);
            let loaded = op_dst(load);
            let ok = matches!(
                load,
                Opcode::Int { .. } | Opcode::Float { .. } | Opcode::Bool { .. }
            ) && loaded.is_some_and(|d| d != *reg)
                && matches!(skip, Opcode::JAlways { offset: o } if *o == 1)
                && matches!(unref, Opcode::Unref { src, dst }
                    if *src == *reg && Some(*dst) == loaded);
            if !ok {
                break;
            }
            found.insert(param, index + 1);
            index += 4;
        } else {
            if index + 2 >= ops.len() {
                break;
            }
            let (load, convert) = (&ops[index + 1], &ops[index + 2]);
            let loaded = op_dst(load);
            let ok = matches!(
                load,
                Opcode::Int { .. }
                    | Opcode::Float { .. }
                    | Opcode::Bool { .. }
                    | Opcode::String { .. }
                    | Opcode::GetGlobal { .. }
            ) && loaded.is_some_and(|d| d != *reg)
                && matches!(convert,
                    Opcode::Mov { dst, src } | Opcode::ToDyn { dst, src }
                    if *dst == *reg && Some(*src) == loaded);
            if !ok {
                break;
            }
            found.insert(param, index + 1);
            index += 3;
        }
    }
    let mut result = HashMap::new();
    for idx in 0..arity {
        let (shape, value, nullable, declared) = shapes[&idx].clone();
        if shape == "ref" || found.contains_key(&idx) {
            result.insert(
                idx,
                OptionalParameter {
                    index: idx,
                    shape,
                    annotation: declared,
                    value_annotation: value,
                    nullable_annotation: nullable,
                    has_default: found.contains_key(&idx),
                    default_op_index: found.get(&idx).copied(),
                },
            );
        }
    }
    result
}

// ===========================================================================
// mapargs: value type of erased `haxe.ds` maps
// ===========================================================================

/// Class name -> index of the value type among its (erased) type arguments.
pub const MAP_VALUE_ARGUMENT: &[(&str, usize)] = &[
    ("haxe.ds.IntMap", 0),
    ("haxe.ds.StringMap", 0),
    ("haxe.ds.ObjectMap", 1),
    ("haxe.ds.EnumValueMap", 1),
    ("haxe.ds.List", 0),
];

/// `haxe.IMap` members whose types don't mention `V` structurally.
const IMAP_MEMBERS: [&str; 8] = [
    "get", "set", "exists", "remove", "keys", "copy", "toString", "clear",
];

/// Ops that write a register with the value of another: they bring no map.
fn is_copying_op(op: &Opcode) -> bool {
    matches!(
        op,
        Opcode::Mov { .. }
            | Opcode::ToDyn { .. }
            | Opcode::ToVirtual { .. }
            | Opcode::UnsafeCast { .. }
            | Opcode::SafeCast { .. }
            | Opcode::ToSFloat { .. }
            | Opcode::ToUFloat { .. }
            | Opcode::ToInt { .. }
    )
}

fn map_value_position(name: &str) -> Option<usize> {
    MAP_VALUE_ARGUMENT
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, p)| *p)
}

fn is_map_named(name: &str) -> bool {
    map_value_position(name).is_some()
}

/// crashlink `refine_map`: the declaration of a map with its recovered value
/// type.
pub fn refine_map(annotation: &str, value: Option<&str>) -> String {
    let Some(value) = value else {
        return annotation.to_string();
    };
    // `(haxe.(Constraints.)?IMap)<Dynamic,\s*Dynamic>` fullmatch.
    for prefix in ["haxe.IMap<Dynamic,", "haxe.Constraints.IMap<Dynamic,"] {
        if let Some(rest) = annotation.strip_prefix(prefix) {
            if rest.trim_start() == "Dynamic>" {
                let name_end = annotation.find('<').unwrap();
                return format!("{}<Dynamic, {value}>", &annotation[..name_end]);
            }
        }
    }
    if annotation.starts_with("Array<") && annotation.ends_with('>') {
        let inner = refine_map(&annotation[6..annotation.len() - 1], Some(value));
        return format!("Array<{inner}>");
    }
    for (name, position) in MAP_VALUE_ARGUMENT {
        let erased = if *position == 0 {
            format!("{name}<Dynamic>")
        } else {
            format!("{name}<Dynamic,Dynamic>")
        };
        if annotation == erased {
            return if *position == 0 {
                format!("{name}<{value}>")
            } else {
                format!("{name}<Dynamic,{value}>")
            };
        }
    }
    annotation.to_string()
}

/// crashlink `_owner_slot`: (owner Obj type index, field's own index) of a
/// flattened field slot. `hlbc`'s `fields` is flattened root-first.
fn owner_slot(code: &Bytecode, obj_ty: RefType, flat: usize) -> Option<(usize, usize)> {
    let mut chain = Vec::new();
    let mut cur = Some(obj_ty);
    let mut seen = HashSet::new();
    while let Some(t) = cur {
        if !seen.insert(t.0) {
            break;
        }
        chain.push(t);
        cur = match code.get(t) {
            Type::Obj(o) | Type::Struct(o) => o.super_,
            _ => None,
        };
    }
    chain.reverse();
    let mut offset = 0usize;
    for t in chain {
        let Some(o) = (match code.get(t) {
            Type::Obj(o) | Type::Struct(o) => Some(o),
            _ => None,
        }) else {
            continue;
        };
        let n = o.own_fields.len();
        if flat < offset + n {
            let owner = code.types.iter().position(|tt| {
                matches!(tt, Type::Obj(x) | Type::Struct(x) if std::ptr::eq(x, o))
            });
            return owner.map(|i| (i, flat - offset));
        }
        offset += n;
    }
    None
}

/// crashlink `field_node`: the map node of an object's field.
pub fn field_node(code: &Bytecode, owner: RefType, name: &str) -> Option<MapNode> {
    let obj = match code.get(owner) {
        Type::Obj(o) | Type::Struct(o) => o,
        _ => return None,
    };
    for (slot, member) in obj.fields.iter().enumerate() {
        if code.get(member.name) == name {
            return Some(MapNode::Field {
                owner: owner.0,
                slot,
            });
        }
    }
    None
}

/// Jump opcodes for `_register_webs` successors.
fn is_jump(op: &Opcode) -> bool {
    matches!(
        op,
        Opcode::JTrue { .. }
            | Opcode::JFalse { .. }
            | Opcode::JNull { .. }
            | Opcode::JNotNull { .. }
            | Opcode::JSLt { .. }
            | Opcode::JSGte { .. }
            | Opcode::JSGt { .. }
            | Opcode::JSLte { .. }
            | Opcode::JULt { .. }
            | Opcode::JUGte { .. }
            | Opcode::JNotLt { .. }
            | Opcode::JNotGte { .. }
            | Opcode::JEq { .. }
            | Opcode::JNotEq { .. }
    )
}

fn jump_offset(op: &Opcode) -> i64 {
    match op {
        Opcode::JTrue { offset, .. }
        | Opcode::JFalse { offset, .. }
        | Opcode::JNull { offset, .. }
        | Opcode::JNotNull { offset, .. }
        | Opcode::JSLt { offset, .. }
        | Opcode::JSGte { offset, .. }
        | Opcode::JSGt { offset, .. }
        | Opcode::JSLte { offset, .. }
        | Opcode::JULt { offset, .. }
        | Opcode::JUGte { offset, .. }
        | Opcode::JNotLt { offset, .. }
        | Opcode::JNotGte { offset, .. }
        | Opcode::JEq { offset, .. }
        | Opcode::JNotEq { offset, .. }
        | Opcode::Trap { offset, .. } => *offset as i64,
        _ => 0,
    }
}

/// Registers an opcode reads (over-approximation is fine: webs only split
/// on writes).
fn op_reads(op: &Opcode) -> Vec<Reg> {
    let mut out = Vec::new();
    match op {
        Opcode::Mov { src, .. }
        | Opcode::Neg { src, .. }
        | Opcode::Not { src, .. }
        | Opcode::ToDyn { src, .. }
        | Opcode::ToSFloat { src, .. }
        | Opcode::ToUFloat { src, .. }
        | Opcode::ToInt { src, .. }
        | Opcode::SafeCast { src, .. }
        | Opcode::UnsafeCast { src, .. }
        | Opcode::ToVirtual { src, .. }
        | Opcode::Unref { src, .. }
        | Opcode::GetType { src, .. }
        | Opcode::GetTID { src, .. }
        | Opcode::RefData { src, .. }
        | Opcode::EnumIndex { value: src, .. }
        | Opcode::SetGlobal { src, .. }
        | Opcode::SetThis { src, .. }
        | Opcode::Ref { src, .. } => out.push(*src),
        Opcode::Add { a, b, .. }
        | Opcode::Sub { a, b, .. }
        | Opcode::Mul { a, b, .. }
        | Opcode::SDiv { a, b, .. }
        | Opcode::UDiv { a, b, .. }
        | Opcode::SMod { a, b, .. }
        | Opcode::UMod { a, b, .. }
        | Opcode::Shl { a, b, .. }
        | Opcode::SShr { a, b, .. }
        | Opcode::UShr { a, b, .. }
        | Opcode::And { a, b, .. }
        | Opcode::Or { a, b, .. }
        | Opcode::Xor { a, b, .. }
        | Opcode::JSLt { a, b, .. }
        | Opcode::JSGte { a, b, .. }
        | Opcode::JSGt { a, b, .. }
        | Opcode::JSLte { a, b, .. }
        | Opcode::JULt { a, b, .. }
        | Opcode::JUGte { a, b, .. }
        | Opcode::JNotLt { a, b, .. }
        | Opcode::JNotGte { a, b, .. }
        | Opcode::JEq { a, b, .. }
        | Opcode::JNotEq { a, b, .. } => {
            out.push(*a);
            out.push(*b);
        }
        Opcode::Call1 { arg0, .. } => out.push(*arg0),
        Opcode::Call2 { arg0, arg1, .. } => {
            out.push(*arg0);
            out.push(*arg1);
        }
        Opcode::Call3 { arg0, arg1, arg2, .. } => {
            out.push(*arg0);
            out.push(*arg1);
            out.push(*arg2);
        }
        Opcode::Call4 {
            arg0, arg1, arg2, arg3, ..
        } => {
            out.push(*arg0);
            out.push(*arg1);
            out.push(*arg2);
            out.push(*arg3);
        }
        Opcode::CallN { args, .. }
        | Opcode::CallMethod { args, .. }
        | Opcode::CallClosure { args, .. }
        | Opcode::MakeEnum { args, .. } => out.extend(args.iter().copied()),
        Opcode::CallThis { args, .. } => {
            out.push(Reg(0));
            out.extend(args.iter().copied());
        }
        Opcode::InstanceClosure { obj, .. } | Opcode::VirtualClosure { obj, .. } => {
            out.push(*obj)
        }
        Opcode::SetField { obj, src, .. } => {
            out.push(*obj);
            out.push(*src);
        }
        Opcode::Field { obj, .. } => out.push(*obj),
        Opcode::GetThis { .. } => out.push(Reg(0)),
        Opcode::DynGet { obj, .. } => out.push(*obj),
        Opcode::DynSet { obj, src, .. } => {
            out.push(*obj);
            out.push(*src);
        }
        Opcode::JTrue { cond, .. }
        | Opcode::JFalse { cond, .. }
        | Opcode::JNull { reg: cond, .. }
        | Opcode::JNotNull { reg: cond, .. }
        | Opcode::NullCheck { reg: cond } => out.push(*cond),
        Opcode::Ret { ret } => out.push(*ret),
        Opcode::Throw { exc } | Opcode::Rethrow { exc } => out.push(*exc),
        Opcode::Switch { reg, .. } => out.push(*reg),
        Opcode::Trap { exc, .. } | Opcode::EndTrap { exc } => out.push(*exc),
        Opcode::GetI8 { bytes, index, .. }
        | Opcode::GetI16 { bytes, index, .. }
        | Opcode::GetMem { bytes, index, .. } => {
            out.push(*bytes);
            out.push(*index);
        }
        Opcode::ArraySize { array, .. } => out.push(*array),
        Opcode::GetArray { array, index, .. } => {
            out.push(*array);
            out.push(*index);
        }
        Opcode::SetI8 { bytes, index, .. }
        | Opcode::SetI16 { bytes, index, .. }
        | Opcode::SetMem { bytes, index, .. } => {
            out.push(*bytes);
            out.push(*index);
        }
        Opcode::SetArray { array, index, src } => {
            out.push(*array);
            out.push(*index);
            out.push(*src);
        }
        Opcode::EnumField { value, .. } | Opcode::SetEnumField { value, .. } => out.push(*value),
        Opcode::SetEnumField { src, .. } => out.push(*src),
        Opcode::Setref { dst, value } => {
            out.push(*dst);
            out.push(*value);
        }
        Opcode::RefOffset { reg, offset, .. } => {
            out.push(*reg);
            out.push(*offset);
        }
        Opcode::Prefetch { value, .. } => out.push(*value),
        Opcode::Incr { dst } | Opcode::Decr { dst } => out.push(*dst),
        Opcode::Asm { reg, .. } => {
            if reg.0 > 0 {
                out.push(Reg(reg.0 - 1));
            }
        }
        _ => {}
    }
    out
}

/// crashlink `_register_webs`: split registers by what they hold over their
/// life. Returns (def_web, read_web).
fn register_webs(
    func: &hlbc::types::Function,
    registers: &HashSet<usize>,
) -> (HashMap<(usize, usize), i64>, HashMap<(usize, usize), i64>) {
    let ops = &func.ops;
    let count = ops.len();
    let mut successors: Vec<Vec<usize>> = Vec::with_capacity(count);
    for (i, op) in ops.iter().enumerate() {
        let following: Vec<usize> = match op {
            Opcode::Ret { .. } | Opcode::Throw { .. } | Opcode::Rethrow { .. } => vec![],
            Opcode::JAlways { offset } => {
                let k = i as i64 + *offset as i64 + 1;
                if k >= 0 && (k as usize) < count {
                    vec![k as usize]
                } else {
                    vec![]
                }
            }
            Opcode::Switch { offsets, end, .. } => {
                let mut v = vec![i + 1];
                v.extend(
                    offsets
                        .iter()
                        .map(|o| i as i64 + *o as i64 + 1)
                        .filter(|&k| k >= 0 && (k as usize) < count)
                        .map(|k| k as usize),
                );
                let k = i as i64 + *end as i64 + 1;
                if k >= 0 && (k as usize) < count {
                    v.push(k as usize);
                }
                v
            }
            _ if is_jump(op) || matches!(op, Opcode::Trap { .. }) => {
                let off = jump_offset(op);
                [i + 1, (i as i64 + off + 1).max(0) as usize]
                    .into_iter()
                    .filter(|&k| k >= 0 && (k as usize) < count)
                    .map(|k| k as usize)
                    .collect()
            }
            _ => {
                if i + 1 < count {
                    vec![i + 1]
                } else {
                    vec![]
                }
            }
        };
        successors.push(following);
    }
    // dataflow: state = reg -> set of defining op indices (-1 = param)
    type State = HashMap<usize, BTreeSet<i64>>;
    let mut states: Vec<Option<State>> = vec![None; count];
    if count > 0 {
        let entry: State = registers
            .iter()
            .map(|&r| (r, BTreeSet::from([-1i64])))
            .collect();
        states[0] = Some(entry);
    }
    let mut pending: Vec<usize> = if count > 0 { vec![0] } else { vec![] };
    let mut queued: HashSet<usize> = if count > 0 { HashSet::from([0]) } else { HashSet::new() };
    while let Some(i) = pending.pop() {
        queued.remove(&i);
        let Some(state) = states[i].clone() else { continue };
        let out = if let Some(w) = op_dst(&ops[i]).map(|d| d.0 as usize) {
            if registers.contains(&w) {
                let mut o = state.clone();
                o.insert(w, BTreeSet::from([i as i64]));
                o
            } else {
                state.clone()
            }
        } else {
            state.clone()
        };
        for &k in &successors[i] {
            match &mut states[k] {
                None => states[k] = Some(out.clone()),
                Some(before) => {
                    let mut merged = before.clone();
                    for &reg in registers {
                        let mut s = before.get(&reg).cloned().unwrap_or_default();
                        if let Some(extra) = out.get(&reg) {
                            s.extend(extra.iter().copied());
                        }
                        merged.insert(reg, s);
                    }
                    if merged == *before {
                        continue;
                    }
                    *before = merged;
                }
            }
            if queued.insert(k) {
                pending.push(k);
            }
        }
    }
    // union-find over definition indices (i64 keys: -1 = param web)
    let mut parent: HashMap<i64, i64> = HashMap::new();
    fn find(p: &mut HashMap<i64, i64>, mut x: i64) -> i64 {
        let mut root = x;
        while let Some(&pp) = p.get(&root) {
            if pp == root {
                break;
            }
            root = pp;
        }
        while let Some(&pp) = p.get(&x) {
            if pp == x || pp == root {
                break;
            }
            p.insert(x, root);
            x = pp;
        }
        p.entry(x).or_insert(x);
        root
    }
    let mut reads: HashMap<(usize, usize), i64> = HashMap::new();
    for (i, op) in ops.iter().enumerate() {
        let Some(state) = &states[i] else { continue };
        for reg in op_reads(op) {
            let r = reg.0 as usize;
            if !registers.contains(&r) {
                continue;
            }
            let defs: Vec<i64> = state
                .get(&r)
                .map(|s| s.iter().copied().collect())
                .unwrap_or_default();
            for &other in defs.iter().skip(1) {
                let a = find(&mut parent, other);
                let b = find(&mut parent, defs[0]);
                parent.insert(a, b);
            }
            if let Some(&first) = defs.first() {
                reads.insert((i, r), first);
            }
        }
    }
    let mut def_web: HashMap<(usize, usize), i64> = HashMap::new();
    for (i, op) in ops.iter().enumerate() {
        if let Some(w) = op_dst(op) {
            let wr = w.0 as usize;
            if registers.contains(&wr) {
                def_web.insert((wr, i), find(&mut parent, i as i64));
            }
        }
    }
    let read_web: HashMap<(usize, usize), i64> = reads
        .into_iter()
        .map(|(k, d)| (k, find(&mut parent, d)))
        .collect();
    (def_web, read_web)
}

fn is_virtual_imap(code: &Bytecode, ty: RefType) -> bool {
    let Type::Virtual { fields } = code.get(ty) else {
        return false;
    };
    let names: HashSet<String> = fields.iter().map(|f| code.get(f.name).to_string()).collect();
    let has_get_keys = names.iter().any(|n| n == "get" || n == "keys");
    names.iter().all(|n| IMAP_MEMBERS.contains(&n.as_str())) && has_get_keys
}

fn is_list_node(code: &Bytecode, t: RefType) -> bool {
    match code.get(t) {
        Type::Obj(o) => &*o.name(code) == "haxe.ds._List.ListNode",
        _ => false,
    }
}

fn is_haxe_list(code: &Bytecode, t: RefType) -> bool {
    match code.get(t) {
        Type::Obj(o) => &*o.name(code) == "haxe.ds.List",
        _ => false,
    }
}

/// crashlink `_boxed_by_to_dyn`: the last writer of `reg` before `index` is
/// a `ToDyn`.
fn boxed_by_to_dyn(func: &hlbc::types::Function, index: usize, reg: Reg) -> bool {
    let mut i = index;
    while i > 0 {
        i -= 1;
        if op_dst(&func.ops[i]).is_some_and(|d| d == reg) {
            return matches!(func.ops[i], Opcode::ToDyn { .. });
        }
    }
    false
}

/// crashlink `value_type`: the recovered value type (annotation) of the map
/// at `node`.
pub fn value_type(code: &Bytecode, node: Option<&MapNode>) -> Option<String> {
    let node = node?;
    // Phase 1 (under the analysis borrow): if `map_values` is already
    // computed, answer directly; otherwise clone the input tables so the
    // expensive scan can run with no `RefCell` borrow held.
    let inputs = with_analysis(code, |a| {
        if a.map_values.get().is_some() {
            return None;
        }
        Some((
            a.method_registry.clone(),
            a.full_names.clone(),
            a.partial_names.clone(),
            a.variables.clone(),
        ))
    });
    let Some((registry, full_names, partial_names, variables)) = inputs else {
        return with_analysis(code, |a| {
            a.map_values.get().and_then(|m| m.get(node).cloned())
        });
    };
    // Phase 2: no borrow held while `compute_values` scans the whole image.
    let values = compute_values(code, &registry, &full_names, &partial_names, &variables);
    with_analysis(code, |a| {
        let _ = a.map_values.set(values);
        a.map_values.get().and_then(|m| m.get(node).cloned())
    })
}

/// `value_name` for `_compute_values`: annotation of a register's type,
/// skipping Dyn/Void and unwrapping Null for the kind check only.
fn map_value_name(code: &Bytecode, ty: RefType) -> Option<String> {
    let mut t = code.get(ty);
    if let Type::Null(inner) = t {
        t = code.get(*inner);
    }
    if matches!(t, Type::Dyn | Type::Void) {
        return None;
    }
    Some(haxe_annotation(code, ty))
}

/// Union-find over MapNode.
fn node_find(p: &mut HashMap<MapNode, MapNode>, n: MapNode) -> MapNode {
    let mut root = n.clone();
    while let Some(nx) = p.get(&root) {
        if *nx == root {
            break;
        }
        root = nx.clone();
    }
    let mut cur = n;
    while let Some(nx) = p.get(&cur).cloned() {
        if nx == cur || nx == root {
            break;
        }
        p.insert(cur.clone(), root.clone());
        cur = nx;
    }
    p.entry(root.clone()).or_insert_with(|| root.clone());
    root
}

fn node_union(p: &mut HashMap<MapNode, MapNode>, a: MapNode, b: MapNode) {
    let ra = node_find(p, a);
    let rb = node_find(p, b);
    p.insert(ra, rb);
}

/// One function's slice of the map-value scan. Union edges are recorded, not
/// applied, so per-function scans can run in parallel; the merge replays them
/// in `code.functions`/op order, reproducing the sequential union-find exactly.
struct ValuePart {
    unions: Vec<(MapNode, MapNode)>,
    evidence: HashMap<MapNode, HashSet<String>>,
    /// (outer node, inner map's *type* index, inner map's node)
    nested: Vec<(MapNode, RefType, MapNode)>,
    poisoned: Vec<MapNode>,
    webs: (usize, HashMap<usize, HashSet<i64>>),
}

/// crashlink `_compute_values`.
fn compute_values(
    code: &Bytecode,
    _registry: &HashMap<usize, (usize, String, bool)>,
    full_names: &HashMap<usize, String>,
    partial_names: &HashMap<usize, String>,
    variables: &HashMap<usize, Variables>,
) -> HashMap<MapNode, String> {
    let map_types: HashSet<usize> = code
        .types
        .iter()
        .enumerate()
        .filter(|(_, t)| match t {
            Type::Obj(o) | Type::Struct(o) => is_map_named(&o.name(code)),
            _ => false,
        })
        .map(|(i, _)| i)
        .collect();
    if map_types.is_empty() {
        return HashMap::new();
    }
    let array_types: HashSet<usize> = code
        .types
        .iter()
        .enumerate()
        .filter(|(_, t)| match t {
            Type::Obj(o) => matches!(&*o.name(code), "hl.types.ArrayObj" | "hl.types.ArrayDyn"),
            _ => false,
        })
        .map(|(i, _)| i)
        .collect();
    let imap_types: HashSet<usize> = code
        .types
        .iter()
        .enumerate()
        .filter(|(i, _)| is_virtual_imap(code, RefType(*i)))
        .map(|(i, _)| i)
        .collect();
    let node_types: HashSet<usize> = code
        .types
        .iter()
        .enumerate()
        .filter(|(i, _)| is_list_node(code, RefType(*i)))
        .map(|(i, _)| i)
        .collect();
    let mut holders = map_types.clone();
    holders.extend(&array_types);
    holders.extend(&imap_types);
    holders.extend(&node_types);

    let nested_scan = scan_nested();
    let _depth = ScanDepth::enter();
    let scan = |func: &hlbc::types::Function| -> ValuePart {
        let mut unions: Vec<(MapNode, MapNode)> = Vec::new();
        let mut evidence: HashMap<MapNode, HashSet<String>> = HashMap::new();
        // (outer node, inner map's *type* index, inner map's node)
        let mut nested: Vec<(MapNode, RefType, MapNode)> = Vec::new();
        let mut poisoned: Vec<MapNode> = Vec::new();
        let findex = func.findex.0;
        let regs = &func.regs;
        let is_holder = |r: Reg| -> bool {
            regs.get(r.0 as usize)
                .is_some_and(|t| holders.contains(&t.0))
        };
        let is_map_reg = |r: Reg| -> bool {
            regs.get(r.0 as usize)
                .is_some_and(|t| map_types.contains(&t.0) || imap_types.contains(&t.0))
        };

        // Registers holding a map read from several slots: split by web.
        let mut loaded: HashMap<usize, HashSet<(u8, usize, usize)>> = HashMap::new();
        for (at, op) in func.ops.iter().enumerate() {
            let Some(made) = op_dst(op) else { continue };
            if !is_holder(made) {
                continue;
            }
            match op {
                Opcode::Field { obj, field, .. } => {
                    loaded
                        .entry(made.0 as usize)
                        .or_default()
                        .insert((0, obj.0 as usize, field.0));
                }
                Opcode::GetThis { field, .. } => {
                    loaded
                        .entry(made.0 as usize)
                        .or_default()
                        .insert((0, 0, field.0));
                }
                _ if !is_copying_op(op) => {
                    loaded
                        .entry(made.0 as usize)
                        .or_default()
                        .insert((1, at, 0));
                }
                _ => {}
            }
        }
        let reused: HashSet<usize> = loaded
            .iter()
            .filter(|(_, origins)| origins.len() > 1)
            .map(|(r, _)| *r)
            .collect();
        let (def_web, read_web) = if reused.is_empty() {
            (HashMap::new(), HashMap::new())
        } else {
            register_webs(func, &reused)
        };
        let mut reg_webs: HashMap<usize, HashSet<i64>> = HashMap::new();
        for (&(r, _), &w) in &def_web {
            reg_webs.entry(r).or_default().insert(w);
        }
        let here = std::cell::Cell::new(0usize);
        let reg_node = |reg: Reg| -> MapNode {
            let r = reg.0 as usize;
            if !reused.contains(&r) {
                MapNode::Reg {
                    findex,
                    reg: r,
                    web: -1,
                }
            } else {
                MapNode::Reg {
                    findex,
                    reg: r,
                    web: read_web.get(&(here.get(), r)).copied().unwrap_or(-2),
                }
            }
        };
        let dst_node = |reg: Reg| -> MapNode {
            let r = reg.0 as usize;
            if !reused.contains(&r) {
                MapNode::Reg {
                    findex,
                    reg: r,
                    web: -1,
                }
            } else {
                MapNode::Reg {
                    findex,
                    reg: r,
                    web: def_web.get(&(r, here.get())).copied().unwrap_or(-2),
                }
            }
        };

        let ret_holder = fun_sig(code, func.t).is_some_and(|s| holders.contains(&s.ret.0));

        for (index, op) in func.ops.iter().enumerate() {
            here.set(index);
            match op {
                Opcode::Mov { dst, src } => {
                    if is_map_reg(*dst) && is_map_reg(*src) {
                        unions.push((dst_node(*dst), reg_node(*src)));
                    }
                }
                Opcode::ToDyn { dst, src } => {
                    if is_map_reg(*src) {
                        unions.push((dst_node(*dst), reg_node(*src)));
                    }
                }
                Opcode::Ret { ret } => {
                    if ret_holder {
                        unions.push((MapNode::Ret { findex }, reg_node(*ret)));
                    }
                }
                Opcode::ToVirtual { dst, src } => {
                    if regs.get(dst.0 as usize).is_some_and(|t| imap_types.contains(&t.0))
                        && regs.get(src.0 as usize).is_some_and(|t| map_types.contains(&t.0))
                    {
                        unions.push((dst_node(*dst), reg_node(*src)));
                    }
                }
                Opcode::GetArray { dst, array, .. } => {
                    // element is dst, or the UnsafeCast dst right after.
                    let (element, element_node) =
                        if let Some(Opcode::UnsafeCast { src, dst: cdst }) =
                            func.ops.get(index + 1)
                        {
                            if *src == *dst {
                                (*cdst, dst_node(*cdst))
                            } else {
                                (*dst, dst_node(*dst))
                            }
                        } else {
                            (*dst, dst_node(*dst))
                        };
                    if regs
                        .get(element.0 as usize)
                        .is_some_and(|t| map_types.contains(&t.0))
                    {
                        unions.push((reg_node(*array), element_node));
                    }
                }
                Opcode::SetArray { array, src, .. } => {
                    let element = *src;
                    if regs
                        .get(element.0 as usize)
                        .is_some_and(|t| map_types.contains(&t.0))
                    {
                        unions.push((reg_node(*array), reg_node(element)));
                    }
                }
                Opcode::Field { dst, obj, field } => {
                    // List node `item` read evidence + node-value flow.
                    if let Some(t) = regs.get(obj.0 as usize).copied() {
                        if node_types.contains(&t.0) || is_haxe_list(code, t) {
                            let member = match code.get(t) {
                                Type::Obj(o) | Type::Struct(o) => o
                                    .fields
                                    .get(field.0)
                                    .map(|f| code.get(f.name).to_string())
                                    .unwrap_or_default(),
                                _ => String::new(),
                            };
                            if member == "item" {
                                if let Some(Opcode::UnsafeCast { src, dst: cdst }) =
                                    func.ops.get(index + 1)
                                {
                                    if *src == *dst {
                                        if let Some(ct) = reg_ty(func, *cdst) {
                                            if let Some(ann) = map_value_name(code, ct) {
                                                evidence
                                                    .entry(reg_node(*obj))
                                                    .or_default()
                                                    .insert(ann);
                                            }
                                        }
                                    }
                                }
                            } else if regs
                                .get(dst.0 as usize)
                                .is_some_and(|t| node_types.contains(&t.0))
                            {
                                unions.push((reg_node(*obj), dst_node(*dst)));
                            }
                        }
                    }
                    field_op(
                        code,
                        func,
                        &holders,
                        &mut unions,
                        &mut poisoned,
                        &reg_node,
                        &dst_node,
                        op,
                    );
                }
                Opcode::GetThis { dst, field } => {
                    let _ = (dst, field);
                    field_op(
                        code,
                        func,
                        &holders,
                        &mut unions,
                        &mut poisoned,
                        &reg_node,
                        &dst_node,
                        op,
                    );
                }
                Opcode::SetField { obj, field, src } => {
                    let _ = (obj, field, src);
                    field_op(
                        code,
                        func,
                        &holders,
                        &mut unions,
                        &mut poisoned,
                        &reg_node,
                        &dst_node,
                        op,
                    );
                }
                Opcode::SetThis { field, src } => {
                    let _ = (field, src);
                    field_op(
                        code,
                        func,
                        &holders,
                        &mut unions,
                        &mut poisoned,
                        &reg_node,
                        &dst_node,
                        op,
                    );
                }
                _ if is_call(op) => {
                    call_op(
                        code,
                        func,
                        &imap_types,
                        &map_types,
                        &array_types,
                        &holders,
                        full_names,
                        partial_names,
                        variables,
                        &mut unions,
                        &mut evidence,
                        &mut nested,
                        &reg_node,
                        &dst_node,
                        index,
                        op,
                    );
                }
                _ => {}
            }
        }

        ValuePart {
            unions,
            evidence,
            nested,
            poisoned,
            webs: (findex, reg_webs),
        }
    };

    let parts: Vec<ValuePart> = if nested_scan {
        code.functions.iter().map(&scan).collect()
    } else {
        code.functions
            .par_iter()
            .map(|f| {
                let _g = ScanDepth::enter();
                scan(f)
            })
            .collect()
    };
    // Merge in `code.functions` order: replaying the recorded union edges in
    // this order reproduces the sequential scan's union-find exactly.
    let mut parent: HashMap<MapNode, MapNode> = HashMap::new();
    let mut evidence: HashMap<MapNode, HashSet<String>> = HashMap::new();
    let mut nested: Vec<(MapNode, RefType, MapNode)> = Vec::new();
    let mut poisoned: Vec<MapNode> = Vec::new();
    let mut webs_of: Vec<(usize, HashMap<usize, HashSet<i64>>)> = Vec::new();
    for part in parts {
        for (a, b) in part.unions {
            node_union(&mut parent, a, b);
        }
        for (node, names) in part.evidence {
            evidence.entry(node).or_default().extend(names);
        }
        nested.extend(part.nested);
        poisoned.extend(part.poisoned);
        webs_of.push(part.webs);
    }

    // Iterative nested-map refinement (4 rounds like crashlink).
    let solve = |extra: &[(MapNode, String)],
                 parent: &mut HashMap<MapNode, MapNode>,
                 evidence: &HashMap<MapNode, HashSet<String>>|
     -> HashMap<MapNode, HashSet<String>> {
        let mut solved: HashMap<MapNode, HashSet<String>> = HashMap::new();
        for (node, names) in evidence {
            let root = node_find(parent, node.clone());
            solved
                .entry(root)
                .or_default()
                .extend(names.iter().cloned());
        }
        for (node, name) in extra {
            let root = node_find(parent, node.clone());
            solved.entry(root).or_default().insert(name.clone());
        }
        solved
    };

    let mut extra: Vec<(MapNode, String)> = Vec::new();
    for _ in 0..4 {
        let solved = solve(&extra, &mut parent, &evidence);
        let mut found: HashMap<MapNode, HashMap<bool, HashSet<String>>> = HashMap::new();
        for (node, inner_ty, inner) in &nested {
            let inner_root = node_find(&mut parent, inner.clone());
            let names = solved.get(&inner_root);
            let annotation = map_value_name(code, *inner_ty)
                .unwrap_or_else(|| haxe_annotation(code, *inner_ty));
            let value = names.and_then(|n| {
                if n.len() == 1 {
                    n.iter().next().cloned()
                } else {
                    None
                }
            });
            let refined = refine_map(&annotation, value.as_deref());
            found.entry(node.clone())
                .or_default()
                .entry(refined != annotation)
                .or_default()
                .insert(refined);
        }
        let mut updated: Vec<(MapNode, String)> = Vec::new();
        for (node, kinds) in &found {
            if let Some(names) = kinds.get(&true).or_else(|| kinds.get(&false)) {
                for n in names {
                    updated.push((node.clone(), n.clone()));
                }
            }
        }
        updated.sort();
        updated.dedup();
        if updated == extra {
            break;
        }
        extra = updated;
    }
    let solved = solve(&extra, &mut parent, &evidence);
    let unrefinable: HashSet<MapNode> = poisoned
        .iter()
        .map(|n| node_find(&mut parent, n.clone()))
        .collect();
    let mut result: HashMap<MapNode, String> = HashMap::new();
    for node in parent.keys().cloned().collect::<Vec<_>>() {
        let root = node_find(&mut parent, node.clone());
        if let Some(names) = solved.get(&root) {
            if names.len() == 1 && !unrefinable.contains(&root) {
                result.insert(node, names.iter().next().unwrap().clone());
            }
        }
    }
    // A reused register answers for the whole register where all webs agree.
    for (findex, reg_webs) in &webs_of {
        for (reg, web_ids) in reg_webs {
            let parts: Vec<MapNode> = web_ids
                .iter()
                .map(|&w| MapNode::Reg {
                    findex: *findex,
                    reg: *reg,
                    web: w,
                })
                .collect();
            let agreed: HashSet<&String> = parts.iter().filter_map(|p| result.get(p)).collect();
            let unknown = parts.iter().any(|p| !result.contains_key(p));
            if agreed.len() == 1 && !unknown {
                result.insert(
                    MapNode::Reg {
                        findex: *findex,
                        reg: *reg,
                        web: -1,
                    },
                    agreed.iter().next().unwrap().to_string(),
                );
            }
        }
    }
    result
}

/// crashlink's Field/GetThis/SetField/SetThis branch of `_compute_values`.
#[allow(clippy::too_many_arguments)]
fn field_op(
    code: &Bytecode,
    func: &hlbc::types::Function,
    holders: &HashSet<usize>,
    unions: &mut Vec<(MapNode, MapNode)>,
    poisoned: &mut Vec<MapNode>,
    reg_node: &dyn Fn(Reg) -> MapNode,
    dst_node: &dyn Fn(Reg) -> MapNode,
    op: &Opcode,
) {
    let regs = &func.regs;
    let (obj_reg, reg, is_write, field) = match op {
        Opcode::Field { obj, dst, field, .. } => (*obj, *dst, false, *field),
        Opcode::GetThis { dst, field } => (Reg(0), *dst, false, *field),
        Opcode::SetField { obj, src, field, .. } => (*obj, *src, true, *field),
        Opcode::SetThis { src, field } => (Reg(0), *src, true, *field),
        _ => return,
    };
    if !regs
        .get(reg.0 as usize)
        .is_some_and(|t| holders.contains(&t.0))
    {
        return;
    }
    let owner_ty = regs.get(obj_reg.0 as usize).copied();
    // Read off a structure: its declared field type cannot be refined.
    if matches!(op, Opcode::Field { .. }) {
        if let Some(t) = owner_ty {
            if matches!(code.get(t), Type::Virtual { .. }) {
                poisoned.push(dst_node(reg));
            }
        }
    }
    let Some(oty) = owner_ty else { return };
    let Some((owner, slot)) = owner_slot(code, oty, field.0) else {
        return;
    };
    let node = MapNode::Field { owner, slot };
    let other = if is_write {
        reg_node(reg)
    } else {
        dst_node(reg)
    };
    unions.push((node, other));
}

/// `proto_by_pindex`: resolve a method proto by vtable index walking up the
/// super chain (most-derived wins).
pub fn proto_by_pindex(
    code: &Bytecode,
    obj: &hlbc::types::TypeObj,
    pindex: hlbc::types::RefField,
) -> Option<hlbc::types::ObjProto> {
    let mut cur = Some(obj);
    let mut seen = HashSet::new();
    while let Some(o) = cur {
        if !seen.insert(o as *const _ as usize) {
            return None;
        }
        for p in &o.protos {
            if p.pindex == pindex.0 as i32 {
                return Some(p.clone());
            }
        }
        cur = o.super_.and_then(|s| match code.get(s) {
            Type::Obj(next) | Type::Struct(next) => Some(next),
            _ => None,
        });
    }
    None
}

/// crashlink's Call branch of `_compute_values`.
#[allow(clippy::too_many_arguments)]
fn call_op(
    code: &Bytecode,
    func: &hlbc::types::Function,
    imap_types: &HashSet<usize>,
    map_types: &HashSet<usize>,
    array_types: &HashSet<usize>,
    holders: &HashSet<usize>,
    full_names: &HashMap<usize, String>,
    partial_names: &HashMap<usize, String>,
    variables: &HashMap<usize, Variables>,
    unions: &mut Vec<(MapNode, MapNode)>,
    evidence: &mut HashMap<MapNode, HashSet<String>>,
    nested: &mut Vec<(MapNode, RefType, MapNode)>,
    reg_node: &dyn Fn(Reg) -> MapNode,
    dst_node: &dyn Fn(Reg) -> MapNode,
    index: usize,
    op: &Opcode,
) {
    let regs = &func.regs;
    let is_holder = |r: Reg| -> bool {
        regs.get(r.0 as usize)
            .is_some_and(|t| holders.contains(&t.0))
    };
    let Some(args) = call_args(op) else { return };
    if args.is_empty() {
        return;
    }
    fn name_of<'a>(names: &'a HashMap<usize, String>, f: RefFun) -> &'a str {
        names.get(&f.0).map(|s| s.as_str()).unwrap_or("<none>")
    }
    // CallMethod/CallThis on a Virtual imap: `get` evidence, then skip.
    if matches!(op, Opcode::CallMethod { .. } | Opcode::CallThis { .. }) {
        let receiver = args[0];
        if let Some(t) = reg_ty(func, receiver) {
            if let Type::Virtual { fields } = code.get(t) {
                if imap_types.contains(&t.0) {
                    if let Opcode::CallMethod { field, .. } | Opcode::CallThis { field, .. } = op {
                        let member = fields.get(field.0).map(|f| code.get(f.name).to_string());
                        if member.as_deref() == Some("get") {
                            if let (Some(d), Some(Opcode::UnsafeCast { src, dst: cdst })) = (
                                op_dst(op),
                                func.ops.get(index + 1),
                            ) {
                                if *src == d {
                                    if let Some(ct) = reg_ty(func, *cdst) {
                                        if let Some(ann) = map_value_name(code, ct) {
                                            evidence
                                                .entry(reg_node(receiver))
                                                .or_default()
                                                .insert(ann);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    return;
                }
            }
        }
    }
    // Resolve callee findex.
    let callee: Option<RefFun> = match op {
        Opcode::Call0 { fun, .. }
        | Opcode::Call1 { fun, .. }
        | Opcode::Call2 { fun, .. }
        | Opcode::Call3 { fun, .. }
        | Opcode::Call4 { fun, .. }
        | Opcode::CallN { fun, .. } => Some(*fun),
        Opcode::CallMethod { field, .. } | Opcode::CallThis { field, .. } => {
            let receiver = args[0];
            reg_ty(func, receiver).and_then(|t| {
                if let Type::Obj(obj) = code.get(t) {
                    proto_by_pindex(code, obj, *field).map(|p| p.findex)
                } else {
                    None
                }
            })
        }
        _ => None,
    };
    let Some(callee) = callee else { return };
    if as_function(code, callee).is_none() {
        return;
    }
    let cname = name_of(full_names, callee);
    if cname.starts_with("hl.types.Array")
        && regs
            .get(args[0].0 as usize)
            .is_some_and(|t| array_types.contains(&t.0))
    {
        for &reg in args.iter().skip(1) {
            if is_holder(reg) {
                unions.push((reg_node(args[0]), reg_node(reg)));
            }
        }
        if let Some(d) = op_dst(op) {
            if is_holder(d) {
                unions.push((reg_node(args[0]), dst_node(d)));
            }
        }
    } else if !cname.starts_with("haxe.ds.") {
        for (position, &reg) in args.iter().enumerate() {
            if is_holder(reg) {
                unions.push((
                    reg_node(reg),
                    MapNode::Reg {
                        findex: callee.0,
                        reg: position,
                        web: -1,
                    },
                ));
            }
        }
        if let Some(d) = op_dst(op) {
            if is_holder(d) {
                unions.push((dst_node(d), MapNode::Ret { findex: callee.0 }));
            }
        }
        // Type-variable grouping at this call (same data `type_variables` /
        // `return_variable` expose, read straight from the analysis tables so
        // this scan never re-enters `with_analysis`).
        let mut by_variable: HashMap<usize, Vec<MapNode>> = HashMap::new();
        if let Some((var_map, returned_var, _)) = variables.get(&callee.0) {
            for (&position, &variable) in var_map {
                if position < args.len() {
                    by_variable
                        .entry(variable)
                        .or_default()
                        .push(reg_node(args[position]));
                }
            }
            if let (Some(rv), Some(d)) = (*returned_var, op_dst(op)) {
                by_variable.entry(rv).or_default().push(dst_node(d));
            }
        }
        for group in by_variable.values() {
            for other in group.iter().skip(1) {
                unions.push((group[0].clone(), other.clone()));
            }
        }
    }
    // Map receiver method evidence.
    if regs
        .get(args[0].0 as usize)
        .is_some_and(|t| map_types.contains(&t.0))
    {
        let method = name_of(partial_names, callee);
        let node = reg_node(args[0]);
        if method == "set" && args.len() == 3 {
            let value = args[2];
            let boxed = boxed_by_to_dyn(func, index, value)
                || regs
                    .get(value.0 as usize)
                    .is_some_and(|t| array_types.contains(&t.0));
            if boxed {
                if let Some(t) = reg_ty(func, value) {
                    if let Some(ann) = map_value_name(code, t) {
                        evidence.entry(node).or_default().insert(ann);
                    }
                }
            }
        } else if method == "copy" {
            if let Some(d) = op_dst(op) {
                if is_holder(d) {
                    unions.push((node, dst_node(d)));
                }
            }
        } else if method == "get" {
            if let (Some(d), Some(Opcode::UnsafeCast { src, dst: cdst })) =
                (op_dst(op), func.ops.get(index + 1))
            {
                if *src == d {
                    if regs
                        .get(cdst.0 as usize)
                        .is_some_and(|t| map_types.contains(&t.0))
                    {
                        // Map of maps: inner map's own type refines this one's.
                        if let Some(inner_ty) = reg_ty(func, *cdst) {
                            nested.push((node, inner_ty, dst_node(*cdst)));
                        }
                    } else if let Some(t) = reg_ty(func, *cdst) {
                        if let Some(ann) = map_value_name(code, t) {
                            evidence.entry(node).or_default().insert(ann);
                        }
                    }
                }
            }
        }
    }
}

// ===========================================================================
// IR-facing entry point
// ===========================================================================

/// Recovered type arguments for one register/local.
#[derive(Debug, Clone, Default)]
pub struct TypeArgs {
    /// Element annotation of an erased `Array<T>` register
    /// (`Array<Dynamic>` refined by `element_type`).
    pub array_elem: Option<String>,
    /// Value annotation of an erased `haxe.ds` map register/return/field.
    pub map_value: Option<String>,
    /// The `RefType` the map value was recovered from, when the node carried
    /// one. Erased generics have no `RefType` of their own, so this is the
    /// recovered *value* type's index, not a `Map<K,V>` type.
    pub map_value_ty: Option<RefType>,
    /// Key type: erased map keys are `Dynamic` in HL signatures and crashlink
    /// recovers no key evidence — always `None` today.
    pub map_key: Option<RefType>,
}

fn reg_type_args(code: &Bytecode, func: &hlbc::types::Function, reg: usize) -> TypeArgs {
    TypeArgs {
        array_elem: element_type(code, func.findex, reg),
        map_value: value_type(
            code,
            Some(&MapNode::Reg {
                findex: func.findex.0,
                reg,
                web: -1,
            }),
        ),
        map_value_ty: None,
        map_key: None,
    }
}

/// crashlink `recovery.typeargs` entry point adapted to our IR: recover the
/// type arguments evidenced for the value `expr` denotes. Only plain local
/// reads (through casts/`!`/`-`) resolve to a VM register; anything else
/// yields `None`.
pub fn recover_type_args(
    code: &Bytecode,
    func: &hlbc::types::Function,
    ir: &Ir,
    expr_or_local: ExprId,
) -> Option<TypeArgs> {
    let mut e = expr_or_local;
    loop {
        match &ir.exprs[e.0 as usize] {
            Expr::Local { local } => {
                let reg = ir.locals[local.0 as usize].reg as usize;
                return Some(reg_type_args(code, func, reg));
            }
            Expr::Cast { expr, .. } | Expr::Not { expr } | Expr::Neg { expr } => e = *expr,
            _ => return None,
        }
    }
}

/// Local-id variant of [`recover_type_args`].
pub fn recover_local_type_args(
    code: &Bytecode,
    func: &hlbc::types::Function,
    ir: &Ir,
    local: LocalId,
) -> Option<TypeArgs> {
    let reg = ir.locals[local.0 as usize].reg as usize;
    Some(reg_type_args(code, func, reg))
}
