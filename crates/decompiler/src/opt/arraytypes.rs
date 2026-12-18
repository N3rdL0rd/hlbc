//! Recovery of erased `Array<T>` element types from usage.
//!
//! Port of crashlink's `decomp/opt/arraytypes.py` (plus the bytecode-level
//! helpers it needs from `disasm.py` and `recovery/typeargs.py`, which have no
//! `hlbc` equivalent): `erased_array_slots`, `is_arrayobj_alloc`,
//! `_haxe_annotation` (reduced) and `type_variables`.
//!
//! HL types every object array as `hl.types.ArrayObj` / `ArrayDyn`, so the
//! bytecode carries no element-type info and declarations render
//! `Array<Dynamic>`. This module recovers the element type from how the array
//! is *used* (element reads, element stores, array-literal allocation),
//! propagates it through field<->parameter assignments and call sites, and
//! applies it to local/param/field declarations so the recompiled source
//! produces a typed array (`ArrayObj`) instead of `ArrayDyn`.
//!
//! Unlike crashlink there is no `IRClass`/`IRFunction` object: the IR is the
//! per-function arena [`Ir`]. Cross-function caches that crashlink hangs off
//! `Bytecode` (`_global_field_elem_types`, `_global_return_elem_types`,
//! `_global_param_elem_types`, `_erased_array_slots`, the type-variable
//! tables) live in `thread_local`s keyed by the `Bytecode` pointer, since
//! `hlbc::Bytecode` is immutable and not reference-counted.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use hlbc::opcodes::Opcode;
use hlbc::types::{FunPtr, Function, RefFun, RefType, Type, TypeFun};
use hlbc::{Bytecode, Resolve};

use crate::ir::*;
use crate::lift::{lift_with, ImageIndex};
use crate::opt::util::{self, TypeTable};

// ---------------------------------------------------------------------------
// Type-name helpers
// ---------------------------------------------------------------------------

/// Type names that represent element-type-erased object arrays.
const ERASED_ARRAY_TYPES: [&str; 2] = ["hl.types.ArrayObj", "hl.types.ArrayDyn"];

/// The resolved name of an object type (`typ.definition.name` in crashlink),
/// [`None`] for non-object types.
fn array_type_name(code: &Bytecode, typ: RefType) -> Option<String> {
    code[typ].get_type_obj().map(|o| o.name(code).to_string())
}

/// Whether `ty` is `hl.types.ArrayObj` exactly (not `ArrayDyn`): the erased
/// form of `Array<T>` for a non-basic `T`.
fn is_array_obj_ty(code: &Bytecode, ty: RefType) -> bool {
    matches!(code[ty], Type::Obj(_)) && array_type_name(code, ty).as_deref() == Some("hl.types.ArrayObj")
}

/// crashlink `_is_erased_array`: whether `e`'s type is an erased object array.
/// `ArrayBase` counts only for a plain local (the `slice`/`concat` results).
fn is_erased_array(code: &Bytecode, tt: &TypeTable, ir: &Ir, e: ExprId) -> bool {
    let name = array_type_name(code, util::expr_type(code, tt, ir, e));
    name.as_deref().is_some_and(|n| ERASED_ARRAY_TYPES.contains(&n))
        || (name.as_deref() == Some("hl.types.ArrayBase") && matches!(ir[e], Expr::Local { .. }))
}

/// crashlink `_strip_cast` (delegates to the shared helper).
/// [`is_erased_array`] for a local without materializing an expression.
fn local_is_erased_array(code: &Bytecode, _tt: &TypeTable, ir: &Ir, local: LocalId) -> bool {
    let ty = ir[local].ty;
    let name = array_type_name(code, ty);
    name.as_deref().is_some_and(|n| ERASED_ARRAY_TYPES.contains(&n))
        || (name.as_deref() == Some("hl.types.ArrayBase"))
}

fn strip_cast(ir: &Ir, e: ExprId) -> ExprId {
    util::strip_casts(ir, e)
}

// ---------------------------------------------------------------------------
// Small expression queries
// ---------------------------------------------------------------------------

/// crashlink `_uniform_element_type`: the shared element type if all elements
/// have the same non-erased type, else [`None`].
fn uniform_element_type(code: &Bytecode, tt: &TypeTable, ir: &Ir, elements: &[ExprId]) -> Option<RefType> {
    let mut et: Option<RefType> = None;
    for &elem in elements {
        let t = util::expr_type(code, tt, ir, elem);
        let name = array_type_name(code, t);
        if name.as_deref().is_some_and(|n| ERASED_ARRAY_TYPES.contains(&n))
            || is_uninformative(code, t)
        {
            return None;
        }
        match et {
            None => et = Some(t),
            Some(prev) if prev == t => {}
            _ => return None,
        }
    }
    et
}

/// crashlink `_class_name_of`: the Haxe class name of `e`'s type, if an Obj.
fn class_name_of(code: &Bytecode, tt: &TypeTable, ir: &Ir, e: ExprId) -> Option<String> {
    array_type_name(code, util::expr_type(code, tt, ir, e))
}

/// crashlink `_called_function`: the function a direct `f(...)` call invokes.
fn called_function(code: &Bytecode, ir: &Ir, e: ExprId) -> Option<RefFun> {
    if let Expr::Call {
        kind: CallKind::Func,
        target: Some(t),
        ..
    } = &ir[e]
    {
        if let Expr::Const {
            value: Const::Fun(f),
        } = &ir[*t]
        {
            if code.get(*f).as_fn().is_some() {
                return Some(*f);
            }
        }
    }
    None
}

/// crashlink `_is_uninformative`: Dynamic/void element "evidence" says nothing.
///
/// `Array<Dynamic>` is already what an unrecovered array renders as, and HL
/// reads erased elements as Dyn all the time (any `arr[i]` feeding a Dynamic
/// temp). Recording that would overwrite, or block, the concrete type the
/// same array yields at a site where the compiler did type the element —
/// leaving one declaration narrowed and another not. An element that is an
/// erased array of its own would need its own element type; one that is an
/// `Array<Dynamic>` (ArrayDyn) is exactly that.
fn is_uninformative(code: &Bytecode, elem_type: RefType) -> bool {
    if is_array_obj_ty(code, elem_type) {
        return true;
    }
    // DYN / VOID / NULL kinds.
    match &code[elem_type] {
        Type::Dyn | Type::Void => true,
        Type::Null(inner) => is_uninformative(code, *inner),
        Type::Ref(inner) | Type::Packed(inner) => is_uninformative(code, *inner),
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Image-level caches (crashlink hangs these off `Bytecode`; `hlbc::Bytecode`
// is immutable, so they are keyed by the image pointer in a thread_local).
// ---------------------------------------------------------------------------

fn code_key(code: &Bytecode) -> usize {
    code as *const Bytecode as usize
}

/// crashlink `code._global_field_elem_types`: `(class, field) -> elem type`.
type FieldElemCache = HashMap<(Box<str>, Box<str>), RefType>;

thread_local! {
    static FIELD_ELEMS: RefCell<HashMap<usize, Rc<RefCell<FieldElemCache>>>> =
        RefCell::new(HashMap::new());
    /// crashlink `code._global_return_elem_types`: findex -> recovered type.
    static RETURN_ELEMS: RefCell<HashMap<usize, HashMap<usize, Option<RefType>>>> =
        RefCell::new(HashMap::new());
    /// crashlink `code._global_param_elem_types`: findex -> per-arg types.
    static PARAM_ELEMS: RefCell<HashMap<usize, HashMap<usize, Vec<Option<RefType>>>>> =
        RefCell::new(HashMap::new());
    /// crashlink `code._erased_array_slots`.
    static ERASED_SLOTS: RefCell<HashMap<usize, Rc<HashMap<ArraySlot, RefType>>>> =
        RefCell::new(HashMap::new());
    /// crashlink `code._class_generics`-free type-variable tables:
    /// findex -> (param position -> variable number).
    static TYPE_VARIABLES: RefCell<HashMap<usize, HashMap<usize, HashMap<usize, usize>>>> =
        RefCell::new(HashMap::new());
}

/// The per-image field-element cache shared by every function of `code`.
fn field_elem_cache(code: &Bytecode) -> Rc<RefCell<FieldElemCache>> {
    FIELD_ELEMS.with(|m| {
        m.borrow_mut()
            .entry(code_key(code))
            .or_insert_with(|| Rc::new(RefCell::new(HashMap::new())))
            .clone()
    })
}

fn with_field_elems<R>(code: &Bytecode, f: impl FnOnce(&mut FieldElemCache) -> R) -> R {
    let cache = field_elem_cache(code);
    let mut guard = cache.borrow_mut();
    f(&mut guard)
}

fn get_field_elem(code: &Bytecode, cls: &str, field: &str) -> Option<RefType> {
    FIELD_ELEMS.with(|m| {
        m.borrow()
            .get(&code_key(code))
            .and_then(|c| c.borrow().get(&(cls.into(), field.into())).copied())
    })
}

fn set_field_elem(code: &Bytecode, cls: &str, field: &str, elem: RefType) {
    with_field_elems(code, |c| {
        c.insert((cls.into(), field.into()), elem);
    });
}

// ---------------------------------------------------------------------------
// crashlink `disasm.erased_array_slots`
// ---------------------------------------------------------------------------

/// A place an erased array is stored into or passed through whose type says
/// only `ArrayObj` (crashlink `ArraySlot`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ArraySlot {
    /// `("field", virtual-type-index, field-name)`
    Field(usize, Box<str>),
    /// `("enum", enum-type-index, construct-index, param-index)`
    Enum(usize, usize, usize),
    /// `("arg", function-type-index, arg-index)`
    Arg(usize, usize),
    /// `("closure", closure-findex, param-index)`
    Closure(usize, usize),
}

/// crashlink `disasm.erased_array_slots`: the element type of the erased
/// arrays (`ArrayObj`) each structural slot holds.
///
/// Those types say only `ArrayObj`; the `T` of the `Array<T>` survives in the
/// `alloc_array(T, n)` that built each array stored into the slot. Only arrays
/// allocated in straight-line code before the store count; arrays of another
/// provenance are silent, and slots whose stores disagree stay erased.
pub fn erased_array_slots(code: &Bytecode) -> Rc<HashMap<ArraySlot, RefType>> {
    if let Some(hit) = ERASED_SLOTS.with(|m| m.borrow().get(&code_key(code)).cloned()) {
        return hit;
    }
    let result = compute_erased_array_slots(code);
    let result = Rc::new(result);
    ERASED_SLOTS.with(|m| {
        m.borrow_mut().insert(code_key(code), result.clone());
    });
    result
}

fn reg_ty(_code: &Bytecode, func: &hlbc::types::Function, r: hlbc::types::Reg) -> RefType {
    func.regs.get(r.0 as usize).copied().unwrap_or(RefType(0))
}

fn compute_erased_array_slots(code: &Bytecode) -> HashMap<ArraySlot, RefType> {
    let mut found: HashMap<ArraySlot, Option<RefType>> = HashMap::new();
    // closure findex -> (function-type index, receiver offset)
    let mut closures: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
    let mut wrappers: HashMap<usize, bool> = HashMap::new();
    // enum params built from another slot's array take its element type.
    let mut linked: Vec<(ArraySlot, ArraySlot)> = Vec::new();

    macro_rules! record {
        ($key:expr, $elem:expr) => {{
            let key = $key;
            if let Some(elem) = $elem {
                match found.get(&key) {
                    Some(&prev) if prev == Some(elem) => {}
                    Some(_) => {
                        found.insert(key, None);
                    }
                    None => {
                        found.insert(key, Some(elem));
                    }
                }
            }
        }};
    }

    for func in &code.functions {
        let ops = &func.ops;
        // Jump targets: straight-line state is cleared at each.
        let mut targets: HashSet<usize> = HashSet::new();
        for (i, op) in ops.iter().enumerate() {
            let offs: &[i32] = match op {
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
                | Opcode::Trap { offset, .. } => std::slice::from_ref(offset),
                Opcode::Switch { offsets, end, .. } => {
                    // handled below
                    let _ = (offsets, end);
                    &[]
                }
                _ => &[],
            };
            for &off in offs {
                if let Ok(t) = usize::try_from(i as i64 + 1 + off as i64) {
                    targets.insert(t);
                }
            }
            if let Opcode::Switch { offsets, end, .. } = op {
                for &off in offsets.iter().chain(std::iter::once(end)) {
                    if let Ok(t) = usize::try_from(i as i64 + 1 + off as i64) {
                        targets.insert(t);
                    }
                }
            }
        }

        // Per register: a `Type` value, a native array of that element type,
        // or an ArrayObj backed by one.
        let mut types: HashMap<u32, RefType> = HashMap::new();
        let mut natives: HashMap<u32, RefType> = HashMap::new();
        let mut arrays: HashMap<u32, RefType> = HashMap::new();
        let mut loaded: HashMap<u32, ArraySlot> = HashMap::new();
        let mut objects: HashMap<u32, HashMap<String, Option<RefType>>> = HashMap::new();

        for (i, op) in ops.iter().enumerate() {
            if targets.contains(&i) {
                types.clear();
                natives.clear();
                arrays.clear();
                loaded.clear();
            }
            match op {
                Opcode::SetField { obj, field, src } => {
                    if let Type::Virtual { fields } = &code[reg_ty(code, func, *obj)] {
                        if let Some(member) = fields.get(field.0) {
                            if is_array_obj_ty(code, member.t) {
                                record!(
                                    ArraySlot::Field(reg_ty(code, func, *obj).0, member.name(code).to_string().into()),
                                    arrays.get(&src.0).copied()
                                );
                            }
                        }
                    }
                    continue;
                }
                Opcode::DynSet { obj, field, src } => {
                    if let Some(fields) = objects.get_mut(&obj.0) {
                        fields.insert(code[*field].to_string(), arrays.get(&src.0).copied());
                    }
                }
                Opcode::MakeEnum {
                    dst,
                    construct,
                    args,
                } => {
                    // The enum type is the *result* register's type.
                    if let Type::Enum { constructs, .. } = &code[reg_ty(code, func, *dst)] {
                        if let Some(c) = constructs.get(construct.0) {
                            for (index, arg) in args.iter().enumerate() {
                                if let Some(&p) = c.params.get(index) {
                                    if is_array_obj_ty(code, p) {
                                        let key = ArraySlot::Enum(
                                            reg_ty(code, func, *dst).0,
                                            construct.0,
                                            index,
                                        );
                                        record!(key.clone(), arrays.get(&arg.0).copied());
                                        if let Some(src_slot) = loaded.get(&arg.0) {
                                            linked.push((key, src_slot.clone()));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                Opcode::CallClosure { fun, args, .. } => {
                    if let Some(sig) = code[reg_ty(code, func, *fun)].get_type_fun() {
                        for (index, arg) in args.iter().enumerate() {
                            if let Some(&p) = sig.args.get(index) {
                                if is_array_obj_ty(code, p) {
                                    record!(
                                        ArraySlot::Arg(reg_ty(code, func, *fun).0, index),
                                        arrays.get(&arg.0).copied()
                                    );
                                }
                            }
                        }
                    }
                }
                Opcode::StaticClosure { dst, fun } | Opcode::InstanceClosure { dst, fun, .. } => {
                    let is_instance = matches!(op, Opcode::InstanceClosure { .. });
                    if code[reg_ty(code, func, *dst)].get_type_fun().is_some() {
                        closures
                            .entry(fun.0)
                            .or_default()
                            .push((reg_ty(code, func, *dst).0, if is_instance { 1 } else { 0 }));
                    }
                    if let Opcode::InstanceClosure { obj, .. } = op {
                        // `f.bind(array)`: the bound value is the function's first parameter.
                        record!(
                            ArraySlot::Closure(fun.0, 0),
                            arrays.get(&obj.0).copied()
                        );
                    }
                }
                Opcode::ToVirtual { dst, src } => {
                    if let Type::Virtual { fields } = &code[reg_ty(code, func, *dst)] {
                        if let Some(obj_fields) = objects.get(&src.0) {
                            for member in fields {
                                let field_name = member.name(code).to_string();
                                if let Some(&elem) = obj_fields.get(&field_name) {
                                    if is_array_obj_ty(code, member.t) {
                                        record!(
                                            ArraySlot::Field(reg_ty(code, func, *dst).0, field_name.into()),
                                            elem
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
                _ => {}
            }

            // Every other op: update the per-register value tables.
            let Some(reg) = op_dst_reg(op) else { continue };

            // Which table the new value lands in (crashlink `held`/`value`).
            #[derive(Clone, Copy, PartialEq)]
            enum Held {
                Types,
                Natives,
                Arrays,
            }
            let mut held: Option<(Held, RefType)> = None;
            match op {
                Opcode::Type { ty, .. } => {
                    held = Some((Held::Types, *ty));
                }
                Opcode::Mov { src, .. } => {
                    let s = src.0;
                    if let Some(&v) = types.get(&s) {
                        held = Some((Held::Types, v));
                    } else if let Some(&v) = natives.get(&s) {
                        held = Some((Held::Natives, v));
                    } else if let Some(&v) = arrays.get(&s) {
                        held = Some((Held::Arrays, v));
                    }
                }
                Opcode::Call1 { fun, arg0, .. } | Opcode::Call2 { fun, arg0, .. } => {
                    let callee = code.get(*fun);
                    if matches!(op, Opcode::Call2 { .. })
                        && matches!(callee, FunPtr::Native(_))
                        && callee.name(code) == "alloc_array"
                    {
                        if let Some(&v) = types.get(&arg0.0) {
                            held = Some((Held::Natives, v));
                        }
                    } else if matches!(op, Opcode::Call1 { .. }) {
                        if let Some(&v) = natives.get(&arg0.0) {
                            let index = fun.0;
                            let is_wrap = *wrappers
                                .entry(index)
                                .or_insert_with(|| is_arrayobj_alloc(code, *fun));
                            if is_wrap {
                                held = Some((Held::Arrays, v));
                            }
                        }
                    }
                }
                _ => {}
            }
            // Kill the register in every table, then store the new value.
            types.remove(&reg);
            natives.remove(&reg);
            arrays.remove(&reg);
            loaded.remove(&reg);
            if let Opcode::Field { obj, field, .. } = op {
                if let Type::Virtual { fields } = &code[reg_ty(code, func, *obj)] {
                    if let Some(member) = fields.get(field.0) {
                        if is_array_obj_ty(code, member.t) {
                            loaded.insert(
                                reg,
                                ArraySlot::Field(reg_ty(code, func, *obj).0, member.name(code).to_string().into()),
                            );
                        }
                    }
                }
            }
            objects.remove(&reg);
            if let Some((which, value)) = held {
                match which {
                    Held::Types => types.insert(reg, value),
                    Held::Natives => natives.insert(reg, value),
                    Held::Arrays => arrays.insert(reg, value),
                };
            }
            if matches!(op, Opcode::New { .. }) && matches!(code[reg_ty(code, func, hlbc::types::Reg(reg))], Type::DynObj) {
                objects.insert(reg, HashMap::new());
            }
        }
    }

    for (key, source) in linked {
        if !found.contains_key(&key) {
            if let Some(&Some(elem)) = found.get(&source) {
                found.insert(key, Some(elem));
            }
        }
    }
    // A closure's parameter takes what calls through its function type pass
    // (past a bound receiver).
    let mut passed: HashMap<usize, Vec<(usize, Option<RefType>)>> = HashMap::new();
    for (key, elem) in &found {
        if let ArraySlot::Arg(sig, index) = key {
            passed.entry(*sig).or_default().push((*index, *elem));
        }
    }
    for (findex, made) in &closures {
        for (signature, offset) in made {
            if let Some(entries) = passed.get(signature) {
                for (index, elem) in entries {
                    let key = ArraySlot::Closure(*findex, index + offset);
                    match (found.get(&key), elem) {
                        (Some(&prev), Some(e)) if prev == Some(*e) => {}
                        (Some(_), Some(_)) => {
                            found.insert(key, None);
                        }
                        (None, Some(e)) => {
                            found.insert(key, Some(*e));
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    let mut result = HashMap::new();
    for (key, elem) in found {
        let Some(elem) = elem else { continue };
        // Dynamic (`[1, "a"]`) says nothing a plain `Array<Dynamic>` wouldn't,
        // and an array of erased arrays would need its inner element type too.
        if matches!(code[elem], Type::Dyn | Type::Void) {
            continue;
        }
        if is_array_obj_ty(code, elem) {
            continue;
        }
        result.insert(key, elem);
    }
    result
}

/// `dst` register of an opcode, mirroring crashlink's `df["dst"]` presence
/// check (every op with a `dst` field, `Setref` included).
fn op_dst_reg(op: &Opcode) -> Option<u32> {
    use Opcode::*;
    Some(match op {
        Mov { dst, .. }
        | Int { dst, .. }
        | Float { dst, .. }
        | Bool { dst, .. }
        | Bytes { dst, .. }
        | String { dst, .. }
        | Null { dst }
        | Add { dst, .. }
        | Sub { dst, .. }
        | Mul { dst, .. }
        | SDiv { dst, .. }
        | UDiv { dst, .. }
        | SMod { dst, .. }
        | UMod { dst, .. }
        | Shl { dst, .. }
        | SShr { dst, .. }
        | UShr { dst, .. }
        | And { dst, .. }
        | Or { dst, .. }
        | Xor { dst, .. }
        | Neg { dst, .. }
        | Not { dst, .. }
        | Incr { dst }
        | Decr { dst }
        | Call0 { dst, .. }
        | Call1 { dst, .. }
        | Call2 { dst, .. }
        | Call3 { dst, .. }
        | Call4 { dst, .. }
        | CallN { dst, .. }
        | CallMethod { dst, .. }
        | CallThis { dst, .. }
        | CallClosure { dst, .. }
        | StaticClosure { dst, .. }
        | InstanceClosure { dst, .. }
        | VirtualClosure { dst, .. }
        | GetGlobal { dst, .. }
        | Field { dst, .. }
        | GetThis { dst, .. }
        | DynGet { dst, .. }
        | ToDyn { dst, .. }
        | ToSFloat { dst, .. }
        | ToUFloat { dst, .. }
        | ToInt { dst, .. }
        | SafeCast { dst, .. }
        | UnsafeCast { dst, .. }
        | ToVirtual { dst, .. }
        | GetI8 { dst, .. }
        | GetI16 { dst, .. }
        | GetMem { dst, .. }
        | GetArray { dst, .. }
        | New { dst }
        | ArraySize { dst, .. }
        | Type { dst, .. }
        | GetType { dst, .. }
        | GetTID { dst, .. }
        | Ref { dst, .. }
        | Unref { dst, .. }
        | Setref { dst, .. }
        | MakeEnum { dst, .. }
        | EnumAlloc { dst, .. }
        | EnumIndex { dst, .. }
        | EnumField { dst, .. }
        | RefData { dst, .. }
        | RefOffset { dst, .. } => dst.0,
        _ => return None,
    })
}

/// crashlink `disasm.is_arrayobj_alloc`: `hl.types.ArrayObj.alloc(native)` —
/// the exact factory that installs a native array as an Array's backing
/// storage and sizes it, so the Array's elements are the native array's.
fn is_arrayobj_alloc(code: &Bytecode, fun: RefFun) -> bool {
    let Some(func) = code.get(fun).as_fn() else {
        return false;
    };
    let ops = &func.ops;
    // Signature: one array argument, ArrayObj return.
    let ret = func.ret(code);
    let Some(ret_obj) = ret.get_type_obj() else {
        return false;
    };
    if func.args(code).len() != 1
        || !matches!(code[func.args(code)[0]], Type::Array)
        || ret_obj.name(code) != "hl.types.ArrayObj"
    {
        return false;
    }
    // Body: New, SetField, ArraySize, SetField, Ret.
    let names = [
        matches!(ops.first(), Some(Opcode::New { .. })),
        matches!(ops.get(1), Some(Opcode::SetField { .. })),
        matches!(ops.get(2), Some(Opcode::ArraySize { .. })),
        matches!(ops.get(3), Some(Opcode::SetField { .. })),
        matches!(ops.get(4), Some(Opcode::Ret { .. })),
    ];
    if ops.len() != 5 || names.iter().any(|&b| !b) {
        return false;
    }
    let (Opcode::New { dst: obj, .. }, Opcode::SetField { obj: o1, field: f1, src: s1 },
     Opcode::ArraySize { dst: size, array }, Opcode::SetField { obj: o2, field: f2, src: s2 },
     Opcode::Ret { ret: rv }) =
        (&ops[0], &ops[1], &ops[2], &ops[3], &ops[4])
    else {
        return false;
    };
    let obj_reg = obj.0;
    if obj_reg == 0 || *size == hlbc::types::Reg(0) || *size == *obj {
        return false;
    }
    // `func.regs[obj]` must be the ArrayObj return type.
    if reg_ty(code, func, *obj) != func.ty(code).ret {
        return false;
    }
    let Some(fields) = ret_obj.fields.get(f1.0) else { return false };
    let backing = fields;
    if *o1 != *obj || *s1 != hlbc::types::Reg(0) {
        return false;
    }
    if backing.name(code) != "array" || !matches!(code[backing.t], Type::Array) {
        return false;
    }
    if *array != hlbc::types::Reg(0) {
        return false;
    }
    let Some(length) = ret_obj.fields.get(f2.0) else { return false };
    if *o2 != *obj || *s2 != *size {
        return false;
    }
    length.name(code) == "length" && matches!(code[length.t], Type::I32) && *rv == *obj
}

// ---------------------------------------------------------------------------
// Element-type recovery over the arena IR
// ---------------------------------------------------------------------------

/// crashlink `_returned_elem_type`: the element type of the erased array
/// `value` evaluates to.
fn returned_elem_type(
    code: &Bytecode,
    tt: &TypeTable,
    ir: &mut Ir,
    value: ExprId,
) -> Option<RefType> {
    let value = strip_cast(ir, value);
    if let Expr::ArrayLiteral { elements, recovered_elem, .. } = &ir[value] {
        if let Some(t) = recovered_elem {
            return Some(*t);
        }
        return uniform_element_type(code, tt, ir, elements);
    }
    if let Some(f) = called_function(code, ir, value) {
        return function_return_elem_type(code, tt, f);
    }
    array_element_type(code, tt, ir, value)
}

/// crashlink `_array_element_type`: the recovered element type of the array
/// `expr` denotes (a local or a field).
pub(crate) fn array_element_type(
    code: &Bytecode,
    tt: &TypeTable,
    ir: &Ir,
    expr: ExprId,
) -> Option<RefType> {
    let expr = strip_cast(ir, expr);
    match &ir[expr] {
        Expr::Local { local } => ir[*local].array_elem,
        Expr::Field { target, name, .. } => {
            if let Some(cls) = class_name_of(code, tt, ir, *target) {
                let key = (cls.into_boxed_str(), name.clone());
                if let Some(&t) = ir.field_elems.get(&key) {
                    return Some(t);
                }
                return get_field_elem(code, &key.0, name);
            }
            // A structure's array field: typed by the arrays the image stores
            // into it (crashlink `("field", id(structure), name)` slot).
            let ty = util::expr_type(code, tt, ir, *target);
            if matches!(code[ty], Type::Virtual { .. }) {
                if let Some(slot) = erased_array_slots(code).get(&ArraySlot::Field(ty.0, name.clone())) {
                    return Some(*slot);
                }
            }
            None
        }
        _ => None,
    }
}

/// crashlink `function_return_elem_type`: the element type of the erased
/// array `func` returns, recovered from its return statements.
///
/// Computed from the function alone (and cached), so a caller in a class
/// decompiled before the callee's gets the same answer as the callee's own
/// declaration. `[]` returns say nothing; disagreeing ones leave the type
/// erased.
pub fn function_return_elem_type(code: &Bytecode, tt: &TypeTable, fun: RefFun) -> Option<RefType> {
    let findex = fun.0;
    if let Some(hit) = RETURN_ELEMS.with(|m| m.borrow().get(&code_key(code)).and_then(|c| c.get(&findex).copied())) {
        return hit;
    }
    // A recursive call sees no evidence yet.
    RETURN_ELEMS.with(|m| {
        m.borrow_mut()
            .entry(code_key(code))
            .or_default()
            .insert(findex, None);
    });
    let Some(func) = code.get(fun).as_fn() else {
        return None;
    };
    // `[]` returns say nothing; non-erased returns say nothing.
    let ret_name = array_type_name(code, func.ty(code).ret);
    if !ret_name.as_deref().is_some_and(|n| ERASED_ARRAY_TYPES.contains(&n)) || func.ops.is_empty() {
        return None;
    }
    // A closure is lifted to a helper whose locals get no recovery of their
    // own; a typed return would not match what its body declares.
    let partial = util::partial_func_name(code, fun);
    if partial.is_empty() || partial == "<none>" {
        return None;
    }
    // Lift the callee on demand (crashlink `IRFunction(code, func)`).
    let image = ImageIndex::build(code);
    let mut ir = lift_with(code, func, &image);
    let mut visited = HashSet::new();
    let root = ir.root;
    let global_cache = field_elem_cache(code);
    {
        let mut gc = global_cache.borrow_mut();
        walk_block(code, tt, &mut ir, root, &mut visited, &mut gc);
        recover_wrapper_element_types(code, tt, &mut ir, root, &mut gc);
    }
    // Collect return statements.
    let mut found: Vec<RefType> = Vec::new();
    let mut pending: Vec<StmtId> = vec![ir.root];
    let mut seen: HashSet<StmtId> = HashSet::new();
    while let Some(node) = pending.pop() {
        if !seen.insert(node) {
            continue;
        }
        if let Stmt::Return { value: Some(v) } = ir[node] {
            if let Some(elem) = returned_elem_type(code, tt, &mut ir, v) {
                if !is_uninformative(code, elem) {
                    found.push(elem);
                }
            }
        }
        // `get_children` in crashlink order: nested statements (blocks and
        // expression-owned statements do not exist in our IR, so child
        // statements cover it).
        pending.extend(ir.child_stmts(node));
    }
    let result = if !found.is_empty() && found.iter().all(|&t| t == found[0]) {
        Some(found[0])
    } else {
        None
    };
    RETURN_ELEMS.with(|m| {
        m.borrow_mut()
            .entry(code_key(code))
            .or_default()
            .insert(findex, result);
    });
    result
}

/// crashlink `function_param_elem_types`: the element type of each erased
/// array parameter of `func` (indexed like its arguments), recovered from the
/// arguments its direct callers pass, in any class, or, without any, from
/// what calls through the function type of the closures made of it pass.
///
/// Only the callers are lifted, on demand (and cached), so a callee in a
/// class rendered before or without its callers gets the same answer as the
/// callers' evidence. Callers that disagree, or pass nothing informative
/// (`[]`, a Dynamic array), leave the parameter erased.
pub fn function_param_elem_types(code: &Bytecode, tt: &TypeTable, fun: RefFun) -> Vec<Option<RefType>> {
    let findex = fun.0;
    if let Some(hit) = PARAM_ELEMS.with(|m| {
        m.borrow()
            .get(&code_key(code))
            .and_then(|c| c.get(&findex).cloned())
    }) {
        return hit;
    }
    let Some(func) = code.get(fun).as_fn() else {
        return Vec::new();
    };
    let nargs = func.args(code).len();
    let mut result = vec![None; nargs];
    PARAM_ELEMS.with(|m| {
        m.borrow_mut()
            .entry(code_key(code))
            .or_default()
            .insert(findex, result.clone());
    });
    // Only ArrayObj (Array<T> of a non-basic T) is erased; an ArrayDyn
    // parameter is already Array<Dynamic>.
    let erased: Vec<usize> = (0..nargs)
        .filter(|&i| {
            let arg = func.args(code)[i];
            array_type_name(code, arg).as_deref() == Some("hl.types.ArrayObj")
        })
        .collect();
    if erased.is_empty() {
        return result;
    }
    let image = ImageIndex::build(code);
    let mut evidence: HashMap<usize, Vec<RefType>> = erased.iter().map(|&i| (i, Vec::new())).collect();
    for caller in callers_of(code, fun) {
        if caller.ops.is_empty() {
            continue;
        }
        let mut ir = lift_with(code, caller, &image);
        let mut visited = HashSet::new();
        let root = ir.root;
        {
            let gc = field_elem_cache(code);
            let mut gcm = gc.borrow_mut();
            walk_block(code, tt, &mut ir, root, &mut visited, &mut gcm);
            recover_wrapper_element_types(code, tt, &mut ir, root, &mut gcm);
        }
        for call in calls_in_block(code, tt, &ir, ir.root) {
            if called_function(code, &ir, call).map(|f| f.0) != Some(findex) {
                continue;
            }
            let args = call_args(&ir, call);
            for &i in &erased {
                if i < args.len() {
                    if let Some(elem) = returned_elem_type(code, tt, &mut ir, args[i]) {
                        if !is_uninformative(code, elem) {
                            evidence.get_mut(&i).unwrap().push(elem);
                        }
                    }
                }
            }
        }
    }
    let slots = erased_array_slots(code);
    for &i in &erased {
        let found = &evidence[&i];
        if !found.is_empty() && found.iter().all(|&t| t == found[0]) {
            result[i] = Some(found[0]);
        } else if found.is_empty() {
            // A closure's parameter: typed by what calls through its function
            // type pass.
            result[i] = slots.get(&ArraySlot::Closure(findex, i)).copied();
        }
    }
    PARAM_ELEMS.with(|m| {
        m.borrow_mut()
            .entry(code_key(code))
            .or_default()
            .insert(findex, result.clone());
    });
    result
}

/// crashlink `code.callers_map().get(findex)`: the functions calling `fun`,
/// each once, in function order.
fn callers_of<'a>(code: &'a Bytecode, fun: RefFun) -> Vec<&'a hlbc::types::Function> {
    let mut out: Vec<&hlbc::types::Function> = Vec::new();
    for caller in &code.functions {
        let mut seen_here: HashSet<usize> = HashSet::new();
        for op in &caller.ops {
            let target = match op {
                Opcode::Call0 { fun, .. }
                | Opcode::Call1 { fun, .. }
                | Opcode::Call2 { fun, .. }
                | Opcode::Call3 { fun, .. }
                | Opcode::Call4 { fun, .. }
                | Opcode::CallN { fun, .. } => Some(*fun),
                _ => None,
            };
            if let Some(t) = target {
                if t == fun && seen_here.insert(t.0) {
                    out.push(caller);
                    break;
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// crashlink `_calls_in_block` / `_collect_calls`
// ---------------------------------------------------------------------------

/// crashlink `_calls_in_block`: the calls made by the block's statements
/// (nested blocks included).
fn calls_in_block(code: &Bytecode, tt: &TypeTable, ir: &Ir, block: StmtId) -> Vec<ExprId> {
    let mut calls = Vec::new();
    for &stmt in ir.block(block) {
        collect_calls_stmt(code, tt, ir, stmt, &mut calls);
        for child in ir.child_stmts(stmt) {
            if matches!(ir[child], Stmt::Block(_)) {
                calls.extend(calls_in_block(code, tt, ir, child));
            }
        }
    }
    calls
}

/// crashlink `_collect_calls`: the calls the statement itself evaluates (in
/// its value, condition, scrutinee or returned expression — not those of the
/// blocks nested in it).
pub(crate) fn collect_calls_stmt(code: &Bytecode, tt: &TypeTable, ir: &Ir, stmt: StmtId, out: &mut Vec<ExprId>) {
    let _ = code;
    let _ = tt;
    // `stmt` itself is never an expression in our IR; crashlink's
    // `isinstance(stmt, IRExpression)` case does not arise.
    let mut i = 0;
    while let Some(e) = ir.child_exprs(stmt).get(i).copied() {
        collect_calls_expr(ir, e, out);
        i += 1;
    }
}

/// crashlink `_collect_calls_expr`.
fn collect_calls_expr(ir: &Ir, e: ExprId, out: &mut Vec<ExprId>) {
    if matches!(ir[e], Expr::Call { .. }) {
        out.push(e);
    }
    let mut i = 0;
    while let Some(c) = util::expr_child(&ir[e], i) {
        collect_calls_expr(ir, c, out);
        i += 1;
    }
}

/// The arguments of a call expression, mirroring crashlink's `call.args`
/// (receiver included for `CallMethod`/`CallThis`-style lowered calls, i.e.
/// every operand the callee signature does not see as `this`).
fn call_args(ir: &Ir, call: ExprId) -> Vec<ExprId> {
    match &ir[call] {
        Expr::Call { args, .. } => args.clone(),
        _ => Vec::new(),
    }
}

// ---------------------------------------------------------------------------
// crashlink `_walk_block` / `_walk_statement` and the record_* helpers
// ---------------------------------------------------------------------------

/// crashlink `_walk_block`: visit every statement of `block`, recording
/// element-type evidence into `ir` and `global_cache`.
fn walk_block(
    code: &Bytecode,
    tt: &TypeTable,
    ir: &mut Ir,
    block: StmtId,
    visited: &mut HashSet<StmtId>,
    global_cache: &mut FieldElemCache,
) {
    if !visited.insert(block) {
        return;
    }
    let stmts = ir.block(block).to_vec();
    for stmt in stmts {
        walk_statement(code, tt, ir, stmt, visited, global_cache);
    }
}

/// crashlink `_record_array_source`: record `elem_type` for the array that
/// `expr` denotes (a local or a field).
fn record_array_source(
    code: &Bytecode,
    tt: &TypeTable,
    ir: &mut Ir,
    expr: ExprId,
    elem_type: Option<RefType>,
    global_cache: &mut FieldElemCache,
) {
    let Some(elem_type) = elem_type else { return };
    if is_uninformative(code, elem_type) {
        return;
    }
    let expr = strip_cast(ir, expr);
    match &ir[expr] {
        Expr::Local { local } => {
            let local = *local;
            if is_erased_array(code, tt, ir, expr) && ir[local].array_elem.is_none() {
                local_mut(ir, local).array_elem = Some(elem_type);
            }
        }
        Expr::Field { target, name, .. } => {
            let (target, name) = (*target, name.clone());
            let arr_ty = util::expr_type(code, tt, ir, expr);
            let arr_name = array_type_name(code, arr_ty);
            if !arr_name.as_deref().is_some_and(|n| ERASED_ARRAY_TYPES.contains(&n)) {
                return;
            }
            let Some(cls) = class_name_of(code, tt, ir, target) else {
                return;
            };
            // A field holding an ArrayDyn is declared `Array<Dynamic>` (or
            // `Array<T>` of a generic class): what one user does with it says
            // nothing about the others.
            if arr_name.as_deref() == Some("hl.types.ArrayDyn") {
                return;
            }
            let key = (cls.into_boxed_str(), name.clone());
            let previous = global_cache.get(&key).copied();
            let joined = match previous {
                None => elem_type,
                Some(prev) => join_class_types(code, prev, elem_type),
            };
            global_cache.insert(key.clone(), joined);
            // Keep the per-IR view in sync (crashlink stores on the shared
            // `IRField` nodes; ours are per-expression).
            ir.field_elems.entry(key).or_insert(joined);
        }
        _ => {}
    }
}

/// Write a field element type to both the per-IR table and the image-wide
/// cache (crashlink writes `global_cache.setdefault`, i.e. first-wins).
fn set_field_elem_both(code: &Bytecode, ir: &mut Ir, cls: &str, field: &str, elem: RefType) {
    let key = (cls.into(), field.into());
    ir.field_elems.entry(key.clone()).or_insert(elem);
    with_field_elems(code, |c| {
        c.entry(key).or_insert(elem);
    });
}

/// crashlink `_class_chain`: `typ` and its superclasses, nearest first
/// (empty when it is not a class).
fn class_chain(code: &Bytecode, typ: RefType) -> Vec<RefType> {
    let mut chain = Vec::new();
    let mut seen: HashSet<usize> = HashSet::new();
    let mut current = Some(typ);
    while let Some(t) = current {
        let Some(obj) = code[t].get_type_obj() else { break };
        // `id(current.definition)` in crashlink: identity of the TypeObj.
        // Approximate with the RefType index of the *type* (two types sharing
        // one TypeObj would still differ; types are interned in practice).
        if !seen.insert(t.0) {
            break;
        }
        chain.push(t);
        current = obj.super_.filter(|s| s.0 < code.types.len());
    }
    chain
}

/// crashlink `_join_class_types`: the element type that holds both: the
/// nearer one when it is also a superclass of the other, else their nearest
/// common superclass, else the later one (the old behaviour).
fn join_class_types(code: &Bytecode, a: RefType, b: RefType) -> RefType {
    if a == b {
        return b;
    }
    let chain_a = class_chain(code, a);
    let chain_b = class_chain(code, b);
    if chain_a.is_empty() || chain_b.is_empty() {
        return b;
    }
    let in_b: HashSet<usize> = chain_b.iter().map(|t| t.0).collect();
    for &t in &chain_a {
        if in_b.contains(&t.0) {
            return t;
        }
    }
    b
}

/// crashlink `_walk_statement`.
fn walk_statement(
    code: &Bytecode,
    tt: &TypeTable,
    ir: &mut Ir,
    stmt: StmtId,
    visited: &mut HashSet<StmtId>,
    global_cache: &mut FieldElemCache,
) {
    match ir[stmt].clone() {
        Stmt::Assign { target, value } => {
            // Element read: `x = arr[i]` — the access's type is the element type.
            if let Expr::ArrayAccess { array, .. } = &ir[value] {
                let array = *array;
                let elem_type = Some(util::expr_type(code, tt, ir, value));
                record_array_source(code, tt, ir, array, elem_type, global_cache);
            }
            // A call's result carries the element type its callee returns.
            let stripped = strip_cast(ir, value);
            if let Some(f) = called_function(code, ir, stripped) {
                if matches!(ir[target], Expr::Local { .. } | Expr::Field { .. }) {
                    let elem = function_return_elem_type(code, tt, f);
                    record_array_source(code, tt, ir, target, elem, global_cache);
                }
            }
            // Element write: `arr[i] = v` — v's type is the element type.
            if let Expr::ArrayAccess { array, .. } = &ir[target] {
                let array = *array;
                let val = strip_cast(ir, value);
                let value_type = Some(util::expr_type(code, tt, ir, val));
                record_array_source(code, tt, ir, array, value_type, global_cache);
            }
            // Array literal assigned to a local or field: recover elem type
            // from the allocation site's own type or the literal's elements.
            if matches!(ir[target], Expr::Local { .. } | Expr::Field { .. }) {
                if let Expr::ArrayLiteral { elements, recovered_elem, .. } = &ir[value] {
                    if is_erased_array(code, tt, ir, target) {
                        if let Some(t) = *recovered_elem {
                            record_array_source(code, tt, ir, target, Some(t), global_cache);
                        } else if !elements.is_empty() {
                            // Only infer when ALL elements share the same
                            // non-erased type — a mixed literal is genuinely
                            // Array<Dynamic>.
                            let et = uniform_element_type(code, tt, ir, &elements);
                            if let Some(et) = et {
                                record_array_source(code, tt, ir, target, Some(et), global_cache);
                            }
                        }
                    }
                }
            }
        }
        Stmt::ForEach { elem, array, .. } => {
            // `for (x in arr)` reads every element into x.
            let elem_ty = ir[elem].ty;
            let array = strip_cast(ir, array);
            record_array_source(code, tt, ir, array, Some(elem_ty), global_cache);
        }
        _ => {}
    }
    record_cast_element_reads(code, tt, ir, stmt, global_cache);
    record_element_pushes(code, tt, ir, stmt, global_cache);
    for child in ir.child_stmts(stmt) {
        if matches!(ir[child], Stmt::Block(_)) {
            walk_block(code, tt, ir, child, visited, global_cache);
        }
    }
}

// ---------------------------------------------------------------------------
// crashlink `_record_element_pushes` / `_record_cast_element_reads`
// ---------------------------------------------------------------------------

/// `arr.push(v)`: v's type is the element type, as for `arr[i] = v`
/// (crashlink `_record_element_pushes`).
fn record_element_pushes(
    code: &Bytecode,
    tt: &TypeTable,
    ir: &mut Ir,
    stmt: StmtId,
    global_cache: &mut FieldElemCache,
) {
    let mut calls = Vec::new();
    collect_calls_stmt(code, tt, ir, stmt, &mut calls);
    for call in calls {
        let Some(f) = called_function(code, ir, call) else { continue };
        let Expr::Call { args, .. } = &ir[call] else { continue };
        if args.len() != 2 {
            continue;
        }
        if !matches!(
            util::full_func_name(code, f).as_str(),
            "hl.types.ArrayObj.push" | "hl.types.ArrayObj.unshift"
        ) {
            continue;
        }
        let value = strip_cast(ir, args[1]);
        let value_type = util::expr_type(code, tt, ir, value);
        // A bound closure's own type is its lifted function's, with the
        // environment.
        if matches!(code[value_type], Type::Fun(_) | Type::Method(_)) {
            continue;
        }
        let array = strip_cast(ir, args[0]);
        record_array_source(code, tt, ir, array, Some(value_type), global_cache);
    }
}

/// `(T)arr[i]` and `(T)arr.pop()`: the cast says what type the erased element
/// is used as (crashlink `_record_cast_element_reads`).
fn record_cast_element_reads(
    code: &Bytecode,
    tt: &TypeTable,
    ir: &mut Ir,
    stmt: StmtId,
    global_cache: &mut FieldElemCache,
) {
    // `pending` walks the statement's expression trees only (crashlink skips
    // IRBlock children; nested blocks are handled by `_walk_statement`).
    let mut pending: Vec<ExprId> = Vec::new();
    let mut i = 0;
    while let Some(e) = ir.child_exprs(stmt).get(i).copied() {
        pending.push(e);
        i += 1;
    }
    // For `Stmt::Expr` the expression itself is the root; for others the
    // child exprs cover it. crashlink pushes the statement and iterates
    // get_children, which yields expressions *and* blocks; blocks are skipped.
    while let Some(node) = pending.pop() {
        match &ir[node] {
            // `arr[i](x)`: the called element's own type is the evidence.
            Expr::Call { target: Some(t), .. } => {
                if let Expr::ArrayAccess { array, .. } = &ir[*t] {
                    let array = *array;
                    let elem_type = Some(util::expr_type(code, tt, ir, *t));
                    record_array_source(code, tt, ir, array, elem_type, global_cache);
                }
            }
            _ => {}
        }
        // `f(arr[i].x)`: a field access whose target is an array read.
        if let Expr::Field { target, .. } = &ir[node] {
            if let Expr::ArrayAccess { array, .. } = &ir[*target] {
                let array = *array;
                let elem_type = Some(util::expr_type(code, tt, ir, *target));
                record_array_source(code, tt, ir, array, elem_type, global_cache);
            }
        }
        if let Expr::Cast { expr: src, .. } = &ir[node] {
            let src = *src;
            let mut array: Option<ExprId> = None;
            if let Expr::ArrayAccess { array: a, .. } = &ir[src] {
                array = Some(*a);
            } else if let Expr::Call {
                kind: CallKind::Func,
                target: Some(t),
                args,
                ..
            } = &ir[src]
            {
                if let Expr::Const {
                    value: Const::Fun(f),
                } = &ir[*t]
                {
                    if code.get(*f).as_fn().is_some()
                        && matches!(
                            util::full_func_name(code, *f).as_str(),
                            n if ELEMENT_READ_METHODS.contains(&n)
                        )
                        && !args.is_empty()
                    {
                        array = Some(args[0]);
                    }
                }
            }
            if let Some(array) = array {
                let cast_type = Some(util::expr_type(code, tt, ir, node));
                let array = strip_cast(ir, array);
                record_array_source(code, tt, ir, array, cast_type, global_cache);
            }
        }
        let children = ir.child_expr_exprs(node);
        pending.extend(children);
    }
}

/// Methods whose result is one element of the receiver array
/// (crashlink `_ELEMENT_READ_METHODS`).
const ELEMENT_READ_METHODS: [&str; 8] = [
    "hl.types.ArrayObj.pop",
    "hl.types.ArrayObj.shift",
    "hl.types.ArrayObj.first",
    "hl.types.ArrayObj.last",
    "hl.types.ArrayDyn.pop",
    "hl.types.ArrayDyn.shift",
    "hl.types.ArrayDyn.first",
    "hl.types.ArrayDyn.last",
];

// ---------------------------------------------------------------------------
// crashlink `_array_origin` / `_propagate_array_assignments`
// ---------------------------------------------------------------------------

/// crashlink `_array_origin`: the array `expr` shares an element type with —
/// itself, or the receiver of a `copy()`/`slice()`-style call.
fn array_origin(code: &Bytecode, _tt: &TypeTable, ir: &Ir, expr: ExprId) -> ExprId {
    let mut expr = strip_cast(ir, expr);
    loop {
        let next = match &ir[expr] {
            Expr::Call {
                kind: CallKind::Func,
                target: Some(t),
                args,
                ..
            } if !args.is_empty() => {
                if let Expr::Const {
                    value: Const::Fun(f),
                } = &ir[*t]
                {
                    if code.get(*f).as_fn().is_some()
                        && matches!(
                            util::full_func_name(code, *f).as_str(),
                            n if ELEMENT_PRESERVING_METHODS.contains(&n)
                        )
                    {
                        Some(strip_cast(ir, args[0]))
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            _ => None,
        };
        match next {
            Some(n) => expr = n,
            None => return expr,
        }
    }
}

/// Array methods whose result has the receiver's element type
/// (crashlink `_ELEMENT_PRESERVING_METHODS`).
const ELEMENT_PRESERVING_METHODS: [&str; 10] = [
    "hl.types.ArrayObj.copy",
    "hl.types.ArrayObj.slice",
    "hl.types.ArrayObj.concat",
    "hl.types.ArrayObj.splice",
    "hl.types.ArrayObj.filter",
    "hl.types.ArrayDyn.copy",
    "hl.types.ArrayDyn.slice",
    "hl.types.ArrayDyn.concat",
    "hl.types.ArrayDyn.splice",
    "hl.types.ArrayDyn.filter",
];

/// crashlink `_propagate_array_assignments`: array copies constrain both
/// ends, including reads and writes of fields.
///
/// Keep field identities class-qualified: a method can access arrays on
/// several unrelated classes, and static owners retain their `$` prefix.
pub(crate) fn propagate_array_assignments(
    code: &Bytecode,
    tt: &TypeTable,
    ir: &mut Ir,
    block: StmtId,
    visited: &mut HashSet<StmtId>,
    global_cache: &mut FieldElemCache,
) {
    if !visited.insert(block) {
        return;
    }
    let stmts = ir.block(block).to_vec();
    for stmt in stmts {
        if let Stmt::Assign { target, value } = ir[stmt] {
            let tgt = strip_cast(ir, target);
            let src = array_origin(code, tt, ir, value);
            if is_erased_array(code, tt, ir, tgt) && is_erased_array(code, tt, ir, src) {
                let src_elem = array_element_type(code, tt, ir, src);
                let tgt_elem = array_element_type(code, tt, ir, tgt);
                match (src_elem, tgt_elem) {
                    (Some(se), None) => {
                        record_array_source(code, tt, ir, tgt, Some(se), global_cache)
                    }
                    (None, Some(te)) => {
                        record_array_source(code, tt, ir, src, Some(te), global_cache)
                    }
                    _ => {}
                }
            }
        }
        for child in ir.child_stmts(stmt) {
            if matches!(ir[child], Stmt::Block(_)) {
                propagate_array_assignments(code, tt, ir, child, visited, global_cache);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// crashlink `_propagate_call_sites` / `_share_type_variable_elements`
// ---------------------------------------------------------------------------

/// crashlink `_is_instance_method`.
fn is_instance_method(ir: &Ir) -> bool {
    ir.locals.first().is_some_and(|l| &*l.name == "this")
}

/// crashlink `_propagate_call_sites` / `_propagate_calls_in_stmt`.
///
/// `methods` maps a function's partial name and findex to its IR; argument
/// and parameter element types flow both ways between caller and callee.
pub(crate) fn propagate_call_sites(
    code: &Bytecode,
    tt: &TypeTable,
    methods: &mut [(RefFun, &Function, &mut Ir)],
    block: StmtId,
    ir_idx: usize,
    visited: &mut HashSet<StmtId>,
) {
    if !visited.insert(block) {
        return;
    }
    let stmts = methods[ir_idx].2.block(block).to_vec();
    for stmt in stmts {
        propagate_calls_in_stmt(code, tt, methods, ir_idx, stmt, visited);
        let children = methods[ir_idx].2.child_stmts(stmt);
        for child in children {
            if matches!(methods[ir_idx].2[child], Stmt::Block(_)) {
                propagate_call_sites(code, tt, methods, child, ir_idx, visited);
            }
        }
    }
}

fn propagate_calls_in_stmt(
    code: &Bytecode,
    tt: &TypeTable,
    methods: &mut [(RefFun, &Function, &mut Ir)],
    ir_idx: usize,
    stmt: StmtId,
    _visited: &mut HashSet<StmtId>,
) {
    let mut calls = Vec::new();
    {
        let ir = &*methods[ir_idx].2;
        collect_calls_stmt(code, tt, ir, stmt, &mut calls);
    }
    for call in calls {
        // Resolve the callee IR and whether args[0] is a lowered receiver.
        let mut callee_idx: Option<usize> = None;
        let mut func_callee: Option<RefFun> = None;
        {
            let ir = &*methods[ir_idx].2;
            if let Expr::Call { kind, target, .. } = &ir[call] {
                match kind {
                    CallKind::Func => {
                        if let Some(t) = target {
                            if let Expr::Const {
                                value: Const::Fun(f),
                            } = &ir[*t]
                            {
                                if code.get(*f).as_fn().is_some() {
                                    func_callee = Some(*f);
                                    callee_idx =
                                        methods.iter().position(|(ff, _, _)| *ff == *f);
                                }
                            }
                        }
                    }
                    CallKind::Method => {
                        // The receiver is the field's target; the callee is
                        // found by the field's name (crashlink
                        // `name_to_irfunc`).
                        if let Some(t) = target {
                            if let Expr::Field { name, .. } = &ir[*t] {
                                let pname = name.to_string();
                                callee_idx = methods.iter().position(|(_, func, _)| {
                                    util::partial_func_name(code, func.findex) == pname
                                });
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        // crashlink `_share_type_variable_elements` (FUNC calls only).
        if let Some(f) = func_callee {
            share_type_variable_elements(code, tt, methods, ir_idx, call, f);
        }
        let Some(ci) = callee_idx else { continue };
        // Copy out what we need before splitting the method list.
        let is_instance = is_instance_method(&*methods[ci].2);
        let caller_func: &Function = methods[ir_idx].1;
        let callee_func: &Function = methods[ci].1;
        // For FUNC calls to instance methods, args[0] is the receiver too
        // (CallThis/CallMethod lower to FUNC with the receiver as first arg).
        let skip_args = if func_callee.is_some() && is_instance { 1 } else { 0 };
        let start_arg = if is_instance { 1 } else { 0 };
        let args: Vec<ExprId> = {
            let ir = &*methods[ir_idx].2;
            match &ir[call] {
                Expr::Call { args, .. } => args.clone(),
                _ => Vec::new(),
            }
        };
        let iter_args = &args[skip_args.min(args.len())..];
        for (k, &arg) in iter_args.iter().enumerate() {
            // Signature-argument index (receiver included): `this` is slot 0
            // of an instance method, so positions shift by one.
            let i = start_arg + k;
            // Split the method list so caller and callee IRs are both mutable.
            let (caller_m, callee_m) = if ir_idx < ci {
                let (a, b) = methods.split_at_mut(ci);
                (&mut *a[ir_idx].2, &mut *b[0].2)
            } else {
                let (a, b) = methods.split_at_mut(ir_idx);
                (&mut *b[0].2, &mut *a[ci].2)
            };
            // Forward: arg has elem type -> set callee param.
            let arg_elem = array_element_type(code, tt, &*caller_m, arg)
                .or_else(|| param_elem_of_local(code, caller_func, caller_m, arg));
            if arg_elem.is_some() && i < callee_m.param_elem.len() {
                if callee_m.param_elem[i].is_none() && param_is_erased_array(code, callee_func, i) {
                    callee_m.param_elem[i] = arg_elem;
                }
            }
            // Reverse: the parameter also constrains local and field args.
            if i < callee_m.param_elem.len() {
                let param_elem = callee_m.param_elem[i];
                if param_elem.is_some() && is_erased_array(code, tt, &*caller_m, arg) {
                    match &caller_m[arg] {
                        Expr::Local { local } => {
                            let l = *local;
                            if caller_m[l].array_elem.is_none() {
                                local_mut(caller_m, l).array_elem = param_elem;
                            }
                        }
                        Expr::Field { target, name, .. } => {
                            let (target, name) = (*target, name.clone());
                            if let Some(cls) = class_name_of(code, tt, &*caller_m, target) {
                                set_field_elem_both(code, caller_m, &cls, &name, param_elem.unwrap());
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }
}

/// The signature-slot element type of a parameter local: `local`'s register
/// is the argument index (registers are allocated one per argument).
fn param_elem_of_local(code: &Bytecode, func: &Function, ir: &Ir, arg: ExprId) -> Option<RefType> {
    let Expr::Local { local } = ir[arg] else { return None };
    let l = &ir[local];
    let nargs = func.args(code).len();
    if (l.reg as usize) < nargs {
        return ir.param_elem.get(l.reg as usize).copied().flatten();
    }
    None
}

fn param_is_erased_array(code: &Bytecode, func: &Function, i: usize) -> bool {
    func.args(code)
        .get(i)
        .is_some_and(|&a| array_type_name(code, a).as_deref() == Some("hl.types.ArrayObj"))
}

/// crashlink `_share_type_variable_elements`: arrays passed for `Array<T>`
/// parameters of one type variable have the one element type: an array whose
/// element type is unknown takes the type of another that has it.
fn share_type_variable_elements(
    code: &Bytecode,
    tt: &TypeTable,
    methods: &mut [(RefFun, &Function, &mut Ir)],
    ir_idx: usize,
    call: ExprId,
    callee_fun: RefFun,
) {
    let Some(callee_func) = code.get(callee_fun).as_fn() else { return };
    let vars = type_variables(code, callee_fun);
    if vars.is_empty() {
        return;
    }
    let args: Vec<ExprId> = {
        let ir = &*methods[ir_idx].2;
        match &ir[call] {
            Expr::Call { args, .. } => args.clone(),
            _ => Vec::new(),
        }
    };
    let arg_count = args.len();
    // Groups of call arguments sharing one type variable.
    let mut groups: HashMap<usize, Vec<ExprId>> = HashMap::new();
    for (&position, &number) in &vars {
        if position < arg_count {
            groups
                .entry(number)
                .or_default()
                .push(strip_cast(&*methods[ir_idx].2, args[position]));
        }
    }
    // First informative element type per group.
    let mut known_per_group: HashMap<usize, RefType> = HashMap::new();
    for (&number, gargs) in &groups {
        for &arg in gargs {
            let elem = match &methods[ir_idx].2[arg] {
                Expr::ArrayLiteral { elements, recovered_elem, .. } => {
                    recovered_elem.or_else(|| {
                        uniform_element_type(code, tt, &*methods[ir_idx].2, &elements)
                    })
                }
                _ => array_element_type(code, tt, &*methods[ir_idx].2, arg),
            };
            match elem {
                Some(e) if !is_uninformative(code, e) => {
                    known_per_group.insert(number, e);
                    break;
                }
                _ => {}
            }
        }
    }
    for (&number, known) in &known_per_group {
        // An array of unknown element type among typed ones doesn't unify
        // with them: wrap it in an untyped cast to the signature type.
        for (&position, &var_number) in &vars {
            if var_number != number || position >= arg_count {
                continue;
            }
            let arg = strip_cast(&*methods[ir_idx].2, args[position]);
            let boring = matches!(
                methods[ir_idx].2[arg],
                Expr::Local { .. }
                    | Expr::Field { .. }
                    | Expr::ArrayLiteral { .. }
                    | Expr::Const { .. }
            );
            if boring || !is_erased_array(code, tt, &*methods[ir_idx].2, arg) {
                continue;
            }
            let has_elem = array_element_type(code, tt, &*methods[ir_idx].2, arg)
                .is_some();
            if has_elem {
                continue;
            }
            // `IRCast(signature.args[position], arg)` with `untyped = True`.
            if let Some(&target_ty) = callee_func.args(code).get(position) {
                let new_cast = methods[ir_idx].2.push_expr(Expr::Cast {
                    target_ty,
                    expr: arg,
                    untyped: true,
                    unsafe_: false,
                });
                let call_expr = methods[ir_idx].2.exprs[call.0 as usize].clone();
                if let Expr::Call { args, .. } = &mut methods[ir_idx].2.exprs[call.0 as usize] {
                    let _ = call_expr;
                    args[position] = new_cast;
                }
            }
        }
        // Record the shared element type on every erased argument.
        if let Some(gargs) = groups.get(&number) {
            for &arg in gargs {
                if !is_erased_array(code, tt, &*methods[ir_idx].2, arg) {
                    continue;
                }
                match &methods[ir_idx].2[arg] {
                    Expr::Local { local } => {
                        let l = *local;
                        if methods[ir_idx].2[l].array_elem.is_none() {
                            local_mut(&mut methods[ir_idx].2, l).array_elem = Some(*known);
                        }
                    }
                    Expr::Field { target, name, .. } => {
                        let (target, name) = (*target, name.clone());
                        if let Some(cls) = class_name_of(code, tt, &*methods[ir_idx].2, target) {
                            set_field_elem_both(
                                code,
                                &mut *methods[ir_idx].2,
                                &cls,
                                &name,
                                *known,
                            );
                        }
                    }
                    _ => {}
                }
            }
        }
    }
}

/// Mutable access to a local (`Ir` implements only `Index`).
fn local_mut(ir: &mut Ir, l: LocalId) -> &mut Local {
    &mut ir.locals[l.0 as usize]
}

/// `Dyn` as a `RefType`, for the `_get_type_in_code(code, "Dyn")` fallbacks.
fn dyn_ty(code: &Bytecode) -> RefType {
    code
        .types
        .iter()
        .position(|t| matches!(t, Type::Dyn))
        .map(RefType)
        .unwrap_or(RefType(0))
}

/// crashlink `_recover_wrapper_element_types`: forward allocation-site
/// evidence, not a reused backing local's type.
///
/// Definitions are snapshots of the value at each assignment. Control-flow
/// boundaries discard them rather than guessing a reaching branch/iteration.
/// A public array declaration is narrowed only when every assignment agrees.
fn recover_wrapper_element_types(
    code: &Bytecode,
    tt: &TypeTable,
    ir: &mut Ir,
    block: StmtId,
    global_cache: &mut FieldElemCache,
) {
    // Locals referenced through `&x` / `new hl.Ref(x)`: their register's
    // native-array definition must not be overwritten by a later alias.
    let mut referenced: HashSet<LocalId> = HashSet::new();
    for stmt in deep_stmts(ir, block) {
        let mut exprs = Vec::new();
        let mut i = 0;
        while let Some(e) = ir.child_exprs(stmt).get(i).copied() {
            exprs.push(e);
            i += 1;
        }
        let mut stack = exprs;
        while let Some(x) = stack.pop() {
            match &ir[x] {
                Expr::Ref { target } | Expr::RefNew { target } => {
                    if let Expr::Local { local } = &ir[*target] {
                        referenced.insert(*local);
                    }
                }
                _ => {}
            }
            stack.extend(ir.child_expr_exprs(x));
        }
    }

    let mut evidence: HashMap<LocalId, Option<RefType>> = HashMap::new();
    let mut fields: HashMap<(Box<str>, Box<str>), Option<RefType>> = HashMap::new();
    // Two allocations that disagree about the element type force Dynamic; an
    // allocation that simply carries no element type is silence.
    let mut conflicted: HashSet<LocalId> = HashSet::new();
    let mut conflicted_fields: HashSet<(Box<str>, Box<str>)> = HashSet::new();
    let mut candidates: HashSet<LocalId> = HashSet::new();
    let mut field_candidates: HashSet<(Box<str>, Box<str>)> = HashSet::new();
    let mut visited: HashSet<StmtId> = HashSet::new();

    fn same_register(ir: &Ir, a: LocalId, b: LocalId) -> bool {
        match (ir.local_web(a), ir.local_web(b)) {
            (Some(x), Some(y)) => x == y,
            _ => ir[a].reg == ir[b].reg,
        }
    }

    fn walk(
        code: &Bytecode,
        tt: &TypeTable,
        ir: &mut Ir,
        current: StmtId,
        visited: &mut HashSet<StmtId>,
        definitions: &mut HashMap<LocalId, RefType>,
        evidence: &mut HashMap<LocalId, Option<RefType>>,
        fields: &mut HashMap<(Box<str>, Box<str>), Option<RefType>>,
        conflicted: &mut HashSet<LocalId>,
        conflicted_fields: &mut HashSet<(Box<str>, Box<str>)>,
        candidates: &mut HashSet<LocalId>,
        field_candidates: &mut HashSet<(Box<str>, Box<str>)>,
        referenced: &HashSet<LocalId>,
        global_cache: &mut FieldElemCache,
    ) {
        if !visited.insert(current) {
            return;
        }
        let stmts = ir.block(current).to_vec();
        for stmt in stmts {
            if let Stmt::Assign { target, value } = ir[stmt] {
                let source = value;
                let mut elem_type: Option<RefType> = None;
                let wrapper = is_arrayobj_alloc_expr(code, tt, ir, source);
                let allocation = matches!(ir[source], Expr::ArrayLiteral { .. }) || wrapper;
                if wrapper {
                    if let Expr::Call { args, .. } = &ir[source] {
                        if let Some(&arg0) = args.first() {
                            match &ir[arg0] {
                                Expr::NativeArrayNew { elem_ty, .. } => {
                                    elem_type = Some(*elem_ty);
                                }
                                Expr::Local { local } => {
                                    elem_type = definitions.get(local).copied();
                                }
                                _ => {}
                            }
                        }
                    }
                } else if let Expr::ArrayLiteral { elements, recovered_elem, .. } = &ir[source] {
                    elem_type = recovered_elem.or_else(|| {
                        uniform_element_type(code, tt, ir, elements)
                    });
                }
                match &ir[target] {
                    Expr::Local { local } => {
                        let local = *local;
                        if is_erased_array(code, tt, ir, target) {
                            if allocation {
                                candidates.insert(local);
                            }
                            if let Some(et) = elem_type {
                                match evidence.get(&local) {
                                    Some(&prev) if prev != Some(et) => {
                                        conflicted.insert(local);
                                    }
                                    _ => {}
                                }
                                evidence.insert(local, Some(et));
                            }
                        }
                        // Kill aliases of the VM register as well as this IR name.
                        let mut native_type: Option<RefType> = None;
                        match &ir[source] {
                            Expr::NativeArrayNew { elem_ty, .. } => {
                                native_type = Some(*elem_ty);
                            }
                            Expr::Local { local: src } => {
                                native_type = definitions.get(src).copied();
                            }
                            _ => {}
                        }
                        let keys: Vec<LocalId> = definitions
                            .keys()
                            .copied()
                            .filter(|&p| p == local || same_register(ir, p, local))
                            .collect();
                        for p in keys {
                            definitions.remove(&p);
                        }
                        if let Some(nt) = native_type {
                            let referenced_alias = referenced.iter().any(|&r| {
                                r == local || same_register(ir, r, local)
                            });
                            if !referenced_alias {
                                definitions.insert(local, nt);
                            }
                        }
                    }
                    Expr::Field { target: ftarget, name, .. } => {
                        if is_erased_array(code, tt, ir, target) {
                            if let Some(cls) = class_name_of(code, tt, ir, *ftarget) {
                                let key = (cls.into_boxed_str(), name.clone());
                                if allocation {
                                    field_candidates.insert(key.clone());
                                }
                                if let Some(et) = elem_type {
                                    match fields.get(&key) {
                                        Some(&prev) if prev != Some(et) => {
                                            conflicted_fields.insert(key.clone());
                                        }
                                        _ => {}
                                    }
                                    fields.insert(key, Some(et));
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            let children: Vec<StmtId> = ir.child_stmts(stmt)
                .into_iter()
                .filter(|&c| matches!(ir[c], Stmt::Block(_)))
                .collect();
            if !children.is_empty() {
                definitions.clear();
                for child in children {
                    walk(
                        code, tt, ir, child, visited, definitions, evidence, fields,
                        conflicted, conflicted_fields, candidates, field_candidates,
                        referenced, global_cache,
                    );
                }
            }
        }
    }

    let mut definitions: HashMap<LocalId, RefType> = HashMap::new();
    walk(
        code, tt, ir, block, &mut visited, &mut definitions, &mut evidence, &mut fields,
        &mut conflicted, &mut conflicted_fields, &mut candidates, &mut field_candidates,
        &referenced, global_cache,
    );
    for &local in &candidates {
        if conflicted.contains(&local) {
            local_mut(ir, local).array_elem = Some(dyn_ty(code));
        } else if let Some(Some(et)) = evidence.get(&local) {
            local_mut(ir, local).array_elem = Some(*et);
        }
    }
    for key in &field_candidates {
        if conflicted_fields.contains(key) {
            global_cache.insert(key.clone(), dyn_ty(code));
            continue;
        }
        let Some(Some(et)) = fields.get(key) else { continue };
        let et = *et;
        let previous = global_cache.get(key).copied();
        match previous {
            None => {
                global_cache.insert(key.clone(), et);
            }
            Some(p) if p == et => {}
            Some(_) => {
                global_cache.insert(key.clone(), dyn_ty(code));
            }
        }
    }
}

/// crashlink `_is_arrayobj_alloc` on an IR expression: a call of the exact
/// factory that installs and sizes its backing array.
fn is_arrayobj_alloc_expr(code: &Bytecode, _tt: &TypeTable, ir: &Ir, expr: ExprId) -> bool {
    if let Expr::Call {
        kind: CallKind::Func,
        target: Some(t),
        args,
        ..
    } = &ir[expr]
    {
        if args.len() != 1 {
            return false;
        }
        if let Expr::Const {
            value: Const::Fun(f),
        } = &ir[*t]
        {
            return is_arrayobj_alloc(code, *f);
        }
    }
    false
}

// ---------------------------------------------------------------------------
// crashlink `_recover_native_local_types` / `_recover_param_elem_types` /
// `recover_closure_param_elem_types`
// ---------------------------------------------------------------------------

/// All descendant statements of `root`, including those nested in child
/// blocks (crashlink `node.get_children()` traversal).
fn deep_stmts(ir: &Ir, root: StmtId) -> Vec<StmtId> {
    let mut out = Vec::new();
    let mut pending = vec![root];
    let mut seen = HashSet::new();
    while let Some(node) = pending.pop() {
        if !seen.insert(node) {
            continue;
        }
        out.push(node);
        pending.extend(ir.child_stmts(node));
    }
    out
}

/// crashlink `_recover_native_local_types`: a register declaration must cover
/// every native-array value assigned to it.
///
/// Allocation metadata belongs to the expression, not a reused register. A
/// backing-field read has erased element type; mixing it with a typed alloc
/// must not leave the allocation's narrower type on the shared declaration.
pub(crate) fn recover_native_local_types(code: &Bytecode, _tt: &TypeTable, ir: &mut Ir) {
    let mut evidence: HashMap<LocalId, Option<RefType>> = HashMap::new();
    let mut targets: HashMap<LocalId, LocalId> = HashMap::new();
    for stmt in deep_stmts(ir, ir.root) {
        if let Stmt::Assign { target, value } = ir[stmt] {
            if let Expr::Local { local } = ir[target] {
                let local = local;
                // `local.get_type().kind == ARRAY`: hl.NativeArray has kind
                // ARRAY in crashlink; our `Type::Array` is the erased array
                // kind — native arrays carry `hl.NativeArray` class types, so
                // check the type name instead.
                let ty = ir[local].ty;
                let is_array = matches!(code[ty], Type::Array)
                    || array_type_name(code, ty)
                        .is_some_and(|n| n.starts_with("hl.NativeArray") || n == "hl.types.Array");
                if is_array {
                    let elem_type = match &ir[value] {
                        Expr::NativeArrayNew { elem_ty, .. } => Some(*elem_ty),
                        _ => None,
                    };
                    match evidence.get(&local) {
                        None => {
                            evidence.insert(local, elem_type);
                        }
                        Some(&prev) if prev != elem_type => {
                            evidence.insert(local, None);
                        }
                        _ => {}
                    }
                    targets.insert(local, local);
                }
            }
        }
    }
    for (key, local) in targets {
        let elem = evidence[&key].unwrap_or_else(|| dyn_ty(code));
        local_mut(ir, local).native_elem = Some(elem);
    }
}

/// crashlink `_recover_param_elem_types`: erased array parameters take the
/// element type their callers (in any class) pass.
pub(crate) fn recover_param_elem_types(code: &Bytecode, tt: &TypeTable, func: &Function, ir: &mut Ir) {
    let elems = function_param_elem_types(code, tt, func.findex);
    // Size `param_elem` like the signature (receiver included).
    let nargs = func.args(code).len();
    if ir.param_elem.len() < nargs {
        ir.param_elem.resize(nargs, None);
    }
    for (i, &elem) in elems.iter().enumerate() {
        if let Some(elem) = elem {
            if i < ir.param_elem.len() {
                ir.param_elem[i] = Some(elem);
            }
            // Apply to every local of the parameter's register (crashlink
            // writes `ir_func.locals[i]`, the register's current local).
            for l in 0..ir.locals.len() {
                let local = LocalId(l as u32);
                if ir[local].reg as usize == i && local_is_erased_array(code, tt, ir, local)
                    && ir[local].array_elem.is_none()
                {
                    local_mut(ir, local).array_elem = Some(elem);
                }
            }
        }
    }
}

/// crashlink `recover_closure_param_elem_types`: a lifted closure's erased
/// array parameters, typed by what calls through its function type pass, and
/// the locals they are copied into. Fields keep what their own classes
/// recovered.
pub(crate) fn recover_closure_param_elem_types(code: &Bytecode, tt: &TypeTable, func: &Function, ir: &mut Ir) {
    recover_param_elem_types(code, tt, func, ir);
    if ir.locals.iter().any(|l| l.array_elem.is_some()) {
        let gc = field_elem_cache(code);
        let mut gcm = gc.borrow_mut();
        let mut visited = HashSet::new();
        propagate_array_assignments(code, tt, ir, ir.root, &mut visited, &mut gcm);
    }
}

// ---------------------------------------------------------------------------
// crashlink `_recover_pushed_element_types` / `_share_same_named_elements`
// ---------------------------------------------------------------------------

/// crashlink `_recover_pushed_element_types`: `arr.push(v)`: v's type is the
/// element type, when every value stored through the array's name has one and
/// the same non-erased type.
pub(crate) fn recover_pushed_element_types(code: &Bytecode, tt: &TypeTable, ir: &mut Ir) {
    let mut stored: HashMap<String, Vec<Option<String>>> = HashMap::new();
    let mut locals_by_name: HashMap<String, Vec<LocalId>> = HashMap::new();
    let mut sample: HashMap<String, RefType> = HashMap::new();
    for stmt in deep_stmts(ir, ir.root) {
        // Collect every expression of the statement (calls live inside them).
        let mut exprs = Vec::new();
        let mut i = 0;
        while let Some(e) = ir.child_exprs(stmt).get(i).copied() {
            exprs.push(e);
            i += 1;
        }
        // Also `Stmt::Expr`'s own expression is covered by child_exprs.
        let mut all_exprs = Vec::new();
        for e in exprs {
            let mut stack = vec![e];
            while let Some(x) = stack.pop() {
                all_exprs.push(x);
                stack.extend(ir.child_expr_exprs(x));
            }
        }
        for e in all_exprs {
            if let Expr::Local { local } = ir[e] {
                let local = local;
                // `_is_erased_array(node)`: check via a synthetic expr is
                // wasteful; test the local's type name directly.
                let ty = ir[local].ty;
                let erased = array_type_name(code, ty)
                    .is_some_and(|n| ERASED_ARRAY_TYPES.contains(&n.as_str()))
                    || (array_type_name(code, ty).as_deref() == Some("hl.types.ArrayBase"));
                if erased {
                    locals_by_name
                        .entry(ir[local].name.to_string())
                        .or_default()
                        .push(local);
                }
            }
            if let Expr::Call {
                kind: CallKind::Func,
                target: Some(t),
                args,
                ..
            } = &ir[e]
            {
                if let Expr::Const {
                    value: Const::Fun(f),
                } = &ir[*t]
                {
                    if code.get(*f).as_fn().is_some()
                        && element_write_method_arg_count(code, *f) == Some(args.len())
                    {
                        let array = strip_cast(ir, args[0]);
                        if let Expr::Local { local } = ir[array] {
                            let local = local;
                            let written = strip_cast(ir, *args.last().unwrap());
                            let kinds = stored
                                .entry(ir[local].name.to_string())
                                .or_default();
                            // A bound closure's own type still takes the
                            // environment it was bound to.
                            let written_type = if matches!(ir[written], Expr::BoundClosure { .. }) {
                                None
                            } else {
                                Some(util::expr_type(code, tt, ir, written))
                            };
                            match written_type {
                                Some(wt) if !is_uninformative(code, wt) => {
                                    kinds.push(Some(haxe_annotation(code, wt)));
                                    sample
                                        .entry(ir[local].name.to_string())
                                        .or_insert(wt);
                                }
                                _ => kinds.push(None),
                            }
                        }
                    }
                }
            }
        }
    }
    for (name, kinds) in stored {
        let unique: HashSet<&Option<String>> = kinds.iter().collect();
        if unique.len() != 1 || kinds[0].is_none() {
            continue;
        }
        if let Some(&elem) = sample.get(&name) {
            if let Some(locals) = locals_by_name.get(&name) {
                for &local in locals {
                    if ir[local].array_elem.is_none() {
                        local_mut(ir, local).array_elem = Some(elem);
                    }
                }
            }
        }
    }
}

/// crashlink `_ELEMENT_WRITE_METHODS` lookup: `ArrayObj.{push,unshift}` -> 2,
/// `insert` -> 3.
fn element_write_method_arg_count(code: &Bytecode, f: RefFun) -> Option<usize> {
    match util::full_func_name(code, f).as_str() {
        "hl.types.ArrayObj.push" | "hl.types.ArrayObj.unshift" => Some(2),
        "hl.types.ArrayObj.insert" => Some(3),
        _ => None,
    }
}

/// crashlink `_share_same_named_elements`: one source variable can lift to
/// several locals (a register reused, a split); they share one declaration,
/// so an element type any of them recovered holds for the ones without
/// evidence.
pub(crate) fn share_same_named_elements(code: &Bytecode, _tt: &TypeTable, ir: &mut Ir) {
    let mut by_name: HashMap<String, Vec<LocalId>> = HashMap::new();
    for stmt in deep_stmts(ir, ir.root) {
        let mut exprs = Vec::new();
        let mut i = 0;
        while let Some(e) = ir.child_exprs(stmt).get(i).copied() {
            exprs.push(e);
            i += 1;
        }
        let mut stack = exprs;
        while let Some(x) = stack.pop() {
            if let Expr::Local { local } = ir[x] {
                let local = local;
                let ty = ir[local].ty;
                let erased = array_type_name(code, ty)
                    .is_some_and(|n| ERASED_ARRAY_TYPES.contains(&n.as_str()))
                    || (array_type_name(code, ty).as_deref() == Some("hl.types.ArrayBase"));
                if erased {
                    by_name
                        .entry(ir[local].name.to_string())
                        .or_default()
                        .push(local);
                }
            }
            stack.extend(ir.child_expr_exprs(x));
        }
    }
    for (_, group) in by_name {
        let elems: Vec<RefType> = group.iter().filter_map(|&l| ir[l].array_elem).collect();
        if elems.is_empty() || !elems.iter().all(|&t| t == elems[0]) {
            continue;
        }
        let elem = elems[0];
        for &local in &group {
            if ir[local].array_elem.is_none() {
                local_mut(ir, local).array_elem = Some(elem);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// crashlink `recover_array_element_types` equivalents
// ---------------------------------------------------------------------------

/// crashlink `recover_array_element_types` for one function's IR: walk the
/// block, recover wrapper/pushed/same-named element types, then propagate
/// field copies and call sites. `methods` must contain every function whose
/// IR participates in call-site propagation (at least this one).
///
/// Returns nothing; results land in `ir.locals[*].array_elem`,
/// `ir.param_elem`, `ir.field_elems` and the image-wide field cache.
pub fn recover_function_element_types(
    code: &Bytecode,
    tt: &TypeTable,
    func: &Function,
    ir: &mut Ir,
    methods: &mut [(RefFun, &Function, &mut Ir)],
) {
    let _ = (func, methods);
    // Phase 1: per-function evidence (crashlink's first loop).
    {
        let gc = field_elem_cache(code);
        let mut gcm = gc.borrow_mut();
        let mut visited = HashSet::new();
        walk_block(code, tt, ir, ir.root, &mut visited, &mut gcm);
        recover_wrapper_element_types(code, tt, ir, ir.root, &mut gcm);
        recover_pushed_element_types(code, tt, ir);
        share_same_named_elements(code, tt, ir);
    }
    // Phase 2: native + param element types for this function.
    recover_native_local_types(code, tt, ir);
    recover_param_elem_types(code, tt, func, ir);
    // Phase 3: fixed-point propagation across methods (caller does this via
    // `recover_methods_element_types`; single-function callers get the local
    // parts only).
}

/// crashlink `recover_array_element_types(ir_class)`: recover element types
/// for every method of a class to a fixed point.
///
/// `methods` are `(findex, function, ir)` triples — every method of the
/// class. Field results are written into each IR's `field_elems` and the
/// image-wide cache; collect them with [`field_elem_types`].
pub fn recover_methods_element_types(
    code: &Bytecode,
    tt: &TypeTable,
    methods: &mut [(RefFun, &Function, &mut Ir)],
) {
    // Phase 1 per method.
    for (_, func, ir) in methods.iter_mut() {
        let gc = field_elem_cache(code);
        let mut gcm = gc.borrow_mut();
        let mut visited = HashSet::new();
        let root = (*ir).root;
        walk_block(code, tt, &mut **ir, root, &mut visited, &mut gcm);
        recover_wrapper_element_types(code, tt, &mut **ir, root, &mut gcm);
        recover_pushed_element_types(code, tt, &mut **ir);
        share_same_named_elements(code, tt, &mut **ir);
        recover_native_local_types(code, tt, &mut **ir);
        recover_param_elem_types(code, tt, func, &mut **ir);
    }
    // Phase 2: fixed point over field copies and call sites (crashlink's
    // `while True` loop: `len(global_cache) + locals with elem`).
    let mut previous_count = usize::MAX;
    loop {
        let recovered_count = {
            let gc = field_elem_cache(code);
            let gcm = gc.borrow();
            let mut n = gcm.len();
            for (_, _, ir) in methods.iter() {
                n += ir.locals.iter().filter(|l| l.array_elem.is_some()).count();
            }
            n
        };
        if recovered_count == previous_count {
            break;
        }
        previous_count = recovered_count;
        for i in 0..methods.len() {
            let root = methods[i].2.root;
            {
                let gc = field_elem_cache(code);
                let mut gcm = gc.borrow_mut();
                let mut visited = HashSet::new();
                propagate_array_assignments(code, tt, &mut *methods[i].2, root, &mut visited, &mut gcm);
            }
            let mut visited2 = HashSet::new();
            propagate_call_sites(code, tt, methods, root, i, &mut visited2);
        }
    }
}

/// The recovered field element types of one class's methods: `(class, field)
/// -> elem type`, filtered to the given owner names (crashlink
/// `ir_class.field_elem_types`).
pub fn field_elem_types(
    code: &Bytecode,
    owners: &[&str],
) -> HashMap<(Box<str>, Box<str>), RefType> {
    with_field_elems(code, |c| {
        c.iter()
            .filter(|((owner, _), _)| owners.contains(&owner.as_ref()))
            .map(|(k, v)| (k.clone(), *v))
            .collect()
    })
}

// ---------------------------------------------------------------------------
// crashlink `recovery.typeargs.type_variables` (the part
// `_share_type_variable_elements` needs)
// ---------------------------------------------------------------------------

/// crashlink `typeargs.type_variables`: map the index (into the function's
/// argument types, receiver included) of each parameter that is a type
/// variable to the number of its variable.
pub fn type_variables(code: &Bytecode, fun: RefFun) -> HashMap<usize, usize> {
    let findex = fun.0;
    if let Some(hit) = TYPE_VARIABLES.with(|m| {
        m.borrow()
            .get(&code_key(code))
            .and_then(|c| c.get(&findex).cloned())
    }) {
        return hit;
    }
    let result = compute_type_variables(code).remove(&findex).unwrap_or_default();
    TYPE_VARIABLES.with(|m| {
        m.borrow_mut()
            .entry(code_key(code))
            .or_default()
            .insert(findex, result.clone());
    });
    result
}

/// crashlink `_compute_variables`: per function, (param position -> variable
/// number). See `typeargs.py` for the full semantics: a parameter that any
/// call feeds through a boxing/cast conversion is a type variable; the
/// parameters one call gives the same type at are the same variable.
fn compute_type_variables(code: &Bytecode) -> HashMap<usize, HashMap<usize, usize>> {
    // Call sites: callee findex -> [(caller Function, op index, arg regs)].
    let mut call_sites: HashMap<usize, Vec<(&hlbc::types::Function, usize, Vec<hlbc::types::Reg>)>> =
        HashMap::new();
    for caller in &code.functions {
        for (i, op) in caller.ops.iter().enumerate() {
            if let Some((fun, args)) = call_op_args(op) {
                call_sites.entry(fun.0).or_default().push((caller, i, args));
            }
        }
    }
    let mut result: HashMap<usize, HashMap<usize, usize>> = HashMap::new();
    for func in code.functions() {
        let Some(f) = func.as_fn() else { continue };
        // A constructor's type variables are its class's, not its own.
        if util::partial_func_name(code, f.findex) == "__constructor__" {
            continue;
        }
        let signature = f.ty(code);
        // `ArrayDyn` parameters and Dynamic parameters/returns are candidates.
        let arrays: HashSet<usize> = signature
            .args
            .iter()
            .enumerate()
            .filter(|(_, a)| array_type_name(code, **a).as_deref() == Some("hl.types.ArrayDyn"))
            .map(|(i, _)| i)
            .collect();
        let returns_dyn = is_dyn_ty(code, signature.ret);
        let dyn_params: Vec<usize> = signature
            .args
            .iter()
            .enumerate()
            .filter(|(i, a)| is_dyn_ty(code, **a) || arrays.contains(i))
            .map(|(i, _)| i)
            .collect();
        if dyn_params.is_empty() && !returns_dyn {
            continue;
        }
        let mut parent: HashMap<usize, usize> = dyn_params.iter().map(|&i| (i, i)).collect();
        fn find(parent: &mut HashMap<usize, usize>, mut i: usize) -> usize {
            loop {
                let p = *parent.get(&i).unwrap_or(&i);
                if p == i {
                    return i;
                }
                let gp = *parent.get(&p).unwrap_or(&p);
                parent.insert(i, gp);
                i = gp;
            }
        }
        let mut evidenced: HashSet<usize> = HashSet::new();
        let mut result_cast = false;
        let mut free_cast = false;
        let returned = if is_dyn_ty(code, signature.ret) {
            returned_parameter(f, &dyn_params)
        } else {
            None
        };
        if let Some(sites) = call_sites.get(&f.findex.0) {
            for &(caller, op_index, ref args) in sites {
                if args.len() != signature.args.len() {
                    continue;
                }
                let reg_ty_at = |p: usize| -> Option<RefType> {
                    args.get(p).and_then(|r| caller.regs.get(r.0 as usize)).copied()
                };
                let fed: Vec<usize> = dyn_params
                    .iter()
                    .copied()
                    .filter(|&p| {
                        match (args.get(p), reg_ty_at(p)) {
                            (Some(&r), Some(rt)) => {
                                !is_dyn_ty(code, rt)
                                    && evidence_op(code, caller, op_index, r.0, arrays.contains(&p))
                            }
                            _ => false,
                        }
                    })
                    .collect();
                for &p in &fed {
                    evidenced.insert(p);
                    for &q in &dyn_params {
                        if reg_ty_at(p) == reg_ty_at(q) {
                            let rp = find(&mut parent, p);
                            let rq = find(&mut parent, q);
                            parent.insert(rq, rp);
                        }
                    }
                }
                result_cast = result_cast
                    || (returned.is_some() && result_is_cast(caller, op_index));
                free_cast =
                    free_cast || (returns_dyn && result_is_unsafely_cast(caller, op_index));
            }
        }
        let constrained = constrained_fields(code, f, &dyn_params);
        for k in constrained.keys() {
            evidenced.insert(*k);
        }
        // Roots: the union-find roots of evidenced params.
        let mut parent_snapshot = parent.clone();
        let mut roots: HashSet<usize> = HashSet::new();
        for &p in &evidenced {
            roots.insert(find(&mut parent_snapshot, p));
        }
        if result_cast {
            if let Some(r) = returned {
                roots.insert(find(&mut parent_snapshot, r));
            }
        }
        if roots.is_empty() && !free_cast {
            continue;
        }
        // Number the roots in dyn_params order.
        let mut root_numbers: HashMap<usize, usize> = HashMap::new();
        let mut snap = parent.clone();
        for &p in &dyn_params {
            let r = find(&mut snap, p);
            if roots.contains(&r) && !root_numbers.contains_key(&r) {
                let n = root_numbers.len();
                root_numbers.insert(r, n);
            }
        }
        let mut numbered: HashMap<usize, usize> = HashMap::new();
        let mut snap = parent.clone();
        for &p in &dyn_params {
            let r = find(&mut snap, p);
            if let Some(&n) = root_numbers.get(&r) {
                numbered.insert(p, n);
            }
        }
        let returned_variable = match returned.and_then(|r| numbered.get(&r).copied()) {
            Some(v) => Some(v),
            None => {
                if free_cast && returned.is_none() {
                    Some(root_numbers.len())
                } else {
                    None
                }
            }
        };
        let _ = returned_variable;
        result.insert(f.findex.0, numbered);
    }
    result
}

fn is_dyn_ty(code: &Bytecode, ty: RefType) -> bool {
    match &code[ty] {
        Type::Dyn => true,
        Type::Null(inner) | Type::Ref(inner) | Type::Packed(inner) => is_dyn_ty(code, *inner),
        _ => false,
    }
}

/// crashlink `_call_args`: argument registers of a call, receiver included.
fn call_op_args(op: &Opcode) -> Option<(RefFun, Vec<hlbc::types::Reg>)> {
    use Opcode::*;
    Some(match op {
        Call0 { fun, .. } => (*fun, Vec::new()),
        Call1 { fun, arg0, .. } => (*fun, vec![*arg0]),
        Call2 { fun, arg0, arg1, .. } => (*fun, vec![*arg0, *arg1]),
        Call3 { fun, arg0, arg1, arg2, .. } => (*fun, vec![*arg0, *arg1, *arg2]),
        Call4 { fun, arg0, arg1, arg2, arg3, .. } => (*fun, vec![*arg0, *arg1, *arg2, *arg3]),
        CallN { fun, args, .. } => (*fun, args.clone()),
        // CallMethod/CallThis address the callee through a field index, not
        // a RefFun; type_variables only consumes direct calls.
        _ => return None,
    })
}

fn returned_parameter(func: &hlbc::types::Function, parameters: &[usize]) -> Option<usize> {
    let mut returned = HashSet::new();
    for op in &func.ops {
        if let Opcode::Ret { ret } = op {
            returned.insert(ret.0);
        }
    }
    if returned.len() != 1 {
        return None;
    }
    let reg = *returned.iter().next().unwrap() as usize;
    if !parameters.contains(&reg) {
        return None;
    }
    // Any op writing `reg` disqualifies it.
    for op in &func.ops {
        if let Some(d) = op_dst_reg(op) {
            if d as usize == reg {
                return None;
            }
        }
    }
    Some(reg)
}

/// crashlink `_result_is_cast`: the call's result is cast straight away.
fn result_is_cast(caller: &hlbc::types::Function, op_index: usize) -> bool {
    let Some(Opcode::Call0 { dst, .. }
        | Opcode::Call1 { dst, .. }
        | Opcode::Call2 { dst, .. }
        | Opcode::Call3 { dst, .. }
        | Opcode::Call4 { dst, .. }
        | Opcode::CallN { dst, .. }
        | Opcode::CallMethod { dst, .. }
        | Opcode::CallThis { dst, .. }
        | Opcode::CallClosure { dst, .. }) = caller.ops.get(op_index)
    else {
        return false;
    };
    match caller.ops.get(op_index + 1) {
        Some(Opcode::SafeCast { src, .. }) => src.0 == dst.0,
        _ => false,
    }
}

/// crashlink `_result_is_unsafely_cast`.
fn result_is_unsafely_cast(caller: &hlbc::types::Function, op_index: usize) -> bool {
    let Some(Opcode::Call0 { dst, .. }
        | Opcode::Call1 { dst, .. }
        | Opcode::Call2 { dst, .. }
        | Opcode::Call3 { dst, .. }
        | Opcode::Call4 { dst, .. }
        | Opcode::CallN { dst, .. }
        | Opcode::CallMethod { dst, .. }
        | Opcode::CallThis { dst, .. }
        | Opcode::CallClosure { dst, .. }) = caller.ops.get(op_index)
    else {
        return false;
    };
    match caller.ops.get(op_index + 1) {
        Some(Opcode::UnsafeCast { src, .. }) => src.0 == dst.0,
        _ => false,
    }
}

/// crashlink `_evidence`: the register a call reads was filled by a
/// conversion made for a type variable (boxing or cast to non-Dynamic; for
/// an `Array<T>` parameter, a cast of a typed array to it).
fn evidence_op(
    code: &Bytecode,
    caller: &hlbc::types::Function,
    op_index: usize,
    reg: u32,
    array: bool,
) -> bool {
    let mut current = reg;
    let mut i = op_index as i64 - 1;
    while i >= 0 {
        let writer = &caller.ops[i as usize];
        if op_dst_reg(writer) == Some(current) {
            match writer {
                Opcode::Mov { src, .. } => {
                    // The conversion filled the register this copy was made from.
                    current = src.0;
                }
                _ => {
                    if array {
                        // A cast of a typed array to ArrayDyn.
                        return match writer {
                            Opcode::SafeCast { src, .. } => caller
                                .regs
                                .get(src.0 as usize)
                                .is_some_and(|&t| array_cast_name(code, t)),
                            _ => false,
                        };
                    }
                    // A boxing or a cast whose result isn't Dynamic.
                    return match writer {
                        Opcode::ToDyn { .. } | Opcode::SafeCast { .. } => {
                            let d = op_dst_reg(writer).unwrap();
                            !caller
                                .regs
                                .get(d as usize)
                                .is_some_and(|&t| is_dyn_ty(code, t))
                        }
                        _ => false,
                    };
                }
            }
        }
        i -= 1;
    }
    false
}

fn array_cast_name(code: &Bytecode, ty: RefType) -> bool {
    matches!(
        array_type_name(code, ty).as_deref(),
        Some(
            "hl.types.ArrayObj"
                | "hl.types.ArrayBytes_Int"
                | "hl.types.ArrayBytes_Float"
                | "hl.types.ArrayBytes_Bool"
                | "hl.types.ArrayBytes_hl_F32"
                | "hl.types.ArrayBytes_hl_UI16"
        )
    )
}

fn constrained_fields(
    code: &Bytecode,
    func: &hlbc::types::Function,
    params: &[usize],
) -> HashMap<usize, HashMap<String, (RefType, bool)>> {
    let mut fields: HashMap<usize, HashMap<String, (RefType, bool)>> = HashMap::new();
    let written: HashSet<u32> = func
        .ops
        .iter()
        .filter_map(|op| op_dst_reg(op))
        .collect();
    for op in &func.ops {
        let (reg, name_ref, typ, stored) = match op {
            Opcode::DynGet { obj, field, dst, .. } => (*obj, *field, func.regs.get(dst.0 as usize).copied(), false),
            Opcode::DynSet { obj, field, src, .. } => (*obj, *field, func.regs.get(src.0 as usize).copied(), true),
            _ => continue,
        };
        let Some(typ) = typ else { continue };
        if params.contains(&(reg.0 as usize))
            && !written.contains(&reg.0)
            && !is_dyn_ty(code, typ)
        {
            let name = code[name_ref].to_string();
            let entry = fields.entry(reg.0 as usize).or_default();
            let prev = entry.get(&name).copied();
            entry.insert(name, (typ, stored || prev.is_some_and(|(_, w)| w)));
        }
    }
    fields
}

// ---------------------------------------------------------------------------
// crashlink `disasm._haxe_annotation` (reduced) and `boxed_element_annotation`
// ---------------------------------------------------------------------------

/// crashlink `disasm._haxe_annotation` (reduced): render a type as a Haxe
/// annotation.
///
/// Drops crashlink's generic-argument recovery (`class_generics`), structure
/// accessor/optional-member analysis, recursive typedefs and `PosInfos`/
/// trace-callback special cases — none of which the element-type comparisons
/// in this module depend on.
/// crashlink `slot` inside `_haxe_annotation`: an erased `Array<T>` with a
/// recovered `T` renders `Array<T>` (boxed basics as `Null<T>`).
fn slot(code: &Bytecode, slots: &HashMap<ArraySlot, RefType>, key: ArraySlot, typ: RefType) -> String {
    let elem = if is_array_obj_ty(code, typ) {
        slots.get(&key).copied()
    } else {
        None
    };
    match elem {
        None => render(code, slots, typ),
        Some(e) => {
            let rendered = render(code, slots, e);
            if matches!(rendered.as_str(), "Int" | "Float" | "Bool" | "Single") {
                format!("Array<Null<{rendered}>>")
            } else {
                format!("Array<{rendered}>")
            }
        }
    }
}

pub(crate) fn haxe_annotation(code: &Bytecode, typ: RefType) -> String {
    let slots = erased_array_slots(code);
    render_with_slots(code, &slots, typ, &mut HashSet::new())
}

fn render_with_slots(
    code: &Bytecode,
    slots: &HashMap<ArraySlot, RefType>,
    typ: RefType,
    active: &mut HashSet<usize>,
) -> String {
    if !active.insert(typ.0) {
        return "Dynamic".to_string();
    }
    let out = render_inner(code, slots, typ, active);
    active.remove(&typ.0);
    out
}

fn render_inner(
    code: &Bytecode,
    slots: &HashMap<ArraySlot, RefType>,
    typ: RefType,
    active: &mut HashSet<usize>,
) -> String {
    match &code[typ] {
        Type::Fun(fun) | Type::Method(fun) => render_fun(code, slots, fun, active),
        Type::Packed(inner) => render_with_slots(code, slots, *inner, active),
        Type::Ref(inner) => format!("hl.Ref<{}>", render_with_slots(code, slots, *inner, active)),
        Type::Null(inner) => format!("Null<{}>", render_with_slots(code, slots, *inner, active)),
        Type::Virtual { fields } => {
            // Anonymous structure, fields in layout order.
            let mut members = Vec::new();
            for f in fields {
                let name = f.name(code).to_string();
                let fty = f.t;
                let rendered = slot(code, slots, ArraySlot::Field(typ.0, name.clone().into()), fty);
                members.push(format!("var {name}: {rendered};"));
            }
            if members.is_empty() {
                "{}".to_string()
            } else {
                format!("{{ {} }}", members.join(" "))
            }
        }
        Type::Abstract { name } => {
            let name = code[*name].to_string();
            let known = match name.as_str() {
                "ui_sentinel" => Some("hl.UI.Sentinel"),
                "uv_loop" => Some("hl.uv.Loop"),
                _ => None,
            };
            known.map(str::to_string).unwrap_or_else(|| format!("hl.Abstract<\"{name}\">"))
        }
        Type::Enum { name, constructs, .. } => {
            let _ = constructs;
            format!("enum {}", code[*name])
        }
        Type::I64 => "hl.I64".to_string(),
        Type::UI8 => "hl.UI8".to_string(),
        _ => {
            let name = array_type_name(code, typ).unwrap_or_else(|| type_name_fallback(code, typ));
            type_to_haxe(&name)
        }
    }
}

fn render_fun(
    code: &Bytecode,
    slots: &HashMap<ArraySlot, RefType>,
    fun: &TypeFun,
    active: &mut HashSet<usize>,
) -> String {
    let args: Vec<String> = fun
        .args
        .iter()
        .enumerate()
        .map(|(i, &a)| {
            // `Array<T>` parameters of a function type get their slot.
            slot(code, slots, ArraySlot::Arg(0, i), a)
        })
        .collect();
    let params = if args.is_empty() {
        "Void".to_string()
    } else {
        args.join(", ")
    };
    let ret = render_with_slots(code, slots, fun.ret, active);
    format!("({params} -> {ret})")
}

fn render(code: &Bytecode, slots: &HashMap<ArraySlot, RefType>, typ: RefType) -> String {
    render_with_slots(code, slots, typ, &mut HashSet::new())
}

/// crashlink `type_name`: the definition's name for objects, else the
/// definition kind name.
fn type_name_fallback(code: &Bytecode, typ: RefType) -> String {
    if let Some(obj) = code[typ].get_type_obj() {
        return obj.name(code).to_string();
    }
    match &code[typ] {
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
        Type::Fun(_) | Type::Method(_) => "Fun",
        Type::Array => "Array",
        Type::Type => "TypeType",
        Type::Ref(_) => "Ref",
        Type::Virtual { .. } => "Virtual",
        Type::DynObj => "DynObj",
        Type::Abstract { .. } => "Abstract",
        Type::Enum { .. } => "Enum",
        Type::Null(_) => "Null",
        Type::Struct(_) => "Struct",
        Type::Packed(_) => "Packed",
        // `get_type_obj` above already returned for Obj/Struct.
        Type::Obj(_) => unreachable!(),
    }
    .to_string()
}

/// crashlink `type_to_haxe` (the parts relevant to element types).
fn type_to_haxe(name: &str) -> String {
    let mapping = |n: &str| -> Option<&'static str> {
        Some(match n {
            "I32" => "Int",
            "F64" => "Float",
            "F32" => "Single",
            "U16" | "UI16" => "hl.UI16",
            "Bytes" => "hl.Bytes",
            "Dyn" | "DynObj" | "Fun" => "Dynamic",
            "TypeType" => "hl.Type",
            "hl.Class" => "Class<Dynamic>",
            "hl.BaseType" => "Dynamic",
            "Array" => "hl.NativeArray<Dynamic>",
            "Function" | "Native" | "Null" => "Dynamic",
            _ => return None,
        })
    };
    if let Some(t) = name.strip_prefix("hl.types.ArrayBytes_") {
        let element = match t {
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
        return "Array<Dynamic>".to_string();
    }
    if name == "haxe.ds.StringMap" || name == "haxe.ds.IntMap" {
        return format!("{name}<Dynamic>");
    }
    if name == "haxe.ds.ObjectMap" || name == "haxe.ds.EnumValueMap" {
        return format!("{name}<Dynamic,Dynamic>");
    }
    if let Some(t) = mapping(name) {
        return t.to_string();
    }
    // `destaticify`: strip a leading `$` (static-class marker).
    name.trim_start_matches('$').to_string()
}

/// crashlink `disasm.boxed_element_annotation`: the element type of an
/// `Array<T>` that is an `ArrayObj`: a basic value stored there is boxed,
/// which `Null<T>` says.
pub(crate) fn boxed_element_annotation(code: &Bytecode, typ: RefType) -> String {
    let annotation = haxe_annotation(code, typ);
    if matches!(annotation.as_str(), "Int" | "Float" | "Bool" | "Single") {
        format!("Null<{annotation}>")
    } else {
        annotation
    }
}
