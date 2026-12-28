use std::path::Path;
use std::sync::atomic::Ordering;

use hlbc::opcodes::Opcode;
use hlbc::types::{
    ConstantDef, FunPtr, Function, ObjField, ObjProto, RefField, RefFun, RefGlobal, RefInt,
    RefString, RefType, Reg, Type, TypeFun, TypeObj,
};
use hlbc::Bytecode;
use hlbc_equiv::names::{optional_name, Namer};
use hlbc_equiv::Signer;

fn load() -> Bytecode {
    Bytecode::from_file(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/Branch.hl"))
        .unwrap()
}

fn string(code: &mut Bytecode, name: &str) -> RefString {
    let index = code.strings.len();
    code.strings.push(name.into());
    RefString(index)
}

fn ty(code: &mut Bytecode, ty: Type) -> RefType {
    let index = code.types.len();
    code.types.push(ty);
    RefType(index)
}

fn object(code: &mut Bytecode, name: &str, parent: Option<RefType>) -> RefType {
    let name = string(code, name);
    ty(
        code,
        Type::Obj(TypeObj {
            name,
            super_: parent,
            global: RefGlobal(0),
            own_fields: Vec::new(),
            protos: Vec::new(),
            bindings: Default::default(),
            fields: Vec::new(),
        }),
    )
}

fn obj_mut(code: &mut Bytecode, index: RefType) -> &mut TypeObj {
    code.types[index.0].get_type_obj_mut().unwrap()
}

fn function(code: &mut Bytecode, name: RefString, owner: Option<RefType>) -> RefFun {
    let result = ty(code, Type::I32);
    let signature = ty(
        code,
        Type::Fun(TypeFun {
            args: Vec::new(),
            ret: result,
        }),
    );
    let findex = RefFun(code.findex_max() + code.functions.len());
    let ptr = RefInt(code.ints.len());
    code.ints.push(42);
    code.functions.push(Function {
        t: signature,
        findex,
        regs: vec![result],
        ops: vec![
            Opcode::Int { dst: Reg(0), ptr },
            Opcode::Ret { ret: Reg(0) },
        ],
        debug_info: None,
        assigns: None,
        name,
        parent: owner,
    });
    findex
}

fn proto(code: &mut Bytecode, owner: RefType, name: &str, slot: i32, fun: RefFun) {
    let name = string(code, name);
    obj_mut(code, owner).protos.push(ObjProto {
        name,
        findex: fun,
        pindex: slot,
    });
}

fn namer(code: &Bytecode) -> Namer {
    Namer::new(code, |_| panic!("unexpected anonymous function"))
}

fn recursive_virtual(pad_and_reverse: bool, self_edge: bool) -> (Bytecode, RefType, RefType) {
    let mut code = load();
    if pad_and_reverse {
        ty(&mut code, Type::Void);
    }
    let first = string(&mut code, "first");
    let last = string(&mut code, "last");
    let root = ty(&mut code, Type::Void);
    let inner_index = RefType(code.types.len());
    let inner = ty(
        &mut code,
        Type::Null(if self_edge { inner_index } else { root }),
    );
    let mut fields = vec![
        ObjField {
            name: first,
            t: inner,
        },
        ObjField {
            name: last,
            t: inner,
        },
    ];
    if pad_and_reverse {
        fields.reverse();
    }
    code.types[root.0] = Type::Virtual { fields };
    (code, root, inner)
}

#[test]
fn recursive_types_follow_back_edges_and_ignore_table_numbering() {
    let (left, left_root, left_inner) = recursive_virtual(false, false);
    let (right, right_root, right_inner) = recursive_virtual(true, false);
    let (changed, changed_root, _) = recursive_virtual(false, true);
    let left_names = namer(&left);
    let right_names = namer(&right);
    // Cache opposite roots first. Expanding a type while another is active
    // must not reuse a name produced for that type as a top-level root.
    let left_inner = left_names.type_index(&left, left_inner.0);
    let right_root = right_names.type_index(&right, right_root.0);
    let left_root = left_names.type_index(&left, left_root.0);
    assert_eq!(left_root, right_root);
    assert_eq!(left_inner, right_names.type_index(&right, right_inner.0));
    assert_ne!(
        left_root,
        namer(&changed).type_index(&changed, changed_root.0)
    );
}

#[test]
fn private_modules_cannot_both_claim_a_public_name() {
    let mut code = load();
    let a = object(&mut code, "parity._First.Item", None);
    let ast = object(&mut code, "parity._First.$Item", None);
    let isolated = namer(&code);
    assert_eq!(isolated.type_index(&code, a.0), "obj:parity.Item");
    assert_eq!(isolated.type_index(&code, ast.0), "obj:parity.$Item");
    drop(isolated);
    let b = object(&mut code, "parity._Second.Item", None);
    let names = namer(&code);
    assert_eq!(names.type_index(&code, a.0), "obj:parity._First.Item");
    assert_eq!(names.type_index(&code, ast.0), "obj:parity._First.$Item");
    assert_ne!(names.type_index(&code, a.0), names.type_index(&code, b.0));
}

#[test]
fn vtable_overrides_follow_the_slot_even_when_renamed() {
    let mut code = load();
    let base = object(&mut code, "parity.Base", None);
    let child = object(&mut code, "parity.Child", Some(base));
    let leaf = object(&mut code, "parity.Leaf", Some(child));
    let f = function(&mut code, RefString(0), None);
    let g = function(&mut code, RefString(0), None);
    let h = function(&mut code, RefString(0), None);
    proto(&mut code, base, "original", 0, f);
    proto(&mut code, base, "other", 1, h);
    proto(&mut code, child, "renamed", 0, g);
    proto(&mut code, child, "other", 2, g);
    let names = namer(&code);
    let base_ty = &code.types[base.0];
    let leaf_ty = &code.types[leaf.0];
    assert!(names.devirtualise(&code, base_ty, 0).is_none());
    assert_eq!(names.method(&code, leaf_ty, 0), "renamed");
    let mut targets = names.method_impls(&code, base_ty, 0);
    targets.sort_unstable();
    assert_eq!(targets, vec![f.0, g.0]);
    assert_eq!(names.method_impls(&code, leaf_ty, 0), vec![g.0]);
    assert_eq!(
        names.devirtualise(&code, base_ty, 1),
        Some(vec!["fn".into(), "parity.Base.other".into()])
    );
    assert_eq!(names.method(&code, leaf_ty, 1), "parity.Base::other#0");
    assert_eq!(names.method(&code, leaf_ty, 2), "parity.Child::other#0");
    assert!(!names.unstable.load(Ordering::Relaxed));
}

#[test]
fn flattened_fields_keep_inherited_slots_and_distinguish_shadowed_names() {
    let mut code = load();
    let base = object(&mut code, "parity.Fields", None);
    let child = object(&mut code, "parity.FieldsChild", Some(base));
    let duplicate = object(&mut code, "parity.DuplicateFields", Some(child));
    let int = ty(&mut code, Type::I32);
    let inherited = string(&mut code, "inherited");
    let own = string(&mut code, "own");
    obj_mut(&mut code, base).own_fields.push(ObjField {
        name: inherited,
        t: int,
    });
    obj_mut(&mut code, child)
        .own_fields
        .push(ObjField { name: own, t: int });
    obj_mut(&mut code, duplicate).own_fields.push(ObjField {
        name: inherited,
        t: int,
    });
    let names = namer(&code);
    assert_eq!(names.field(&code, &code.types[child.0], 0), "inherited");
    assert_eq!(names.field(&code, &code.types[child.0], 1), "own");
    assert_eq!(
        names.field(&code, &code.types[duplicate.0], 0),
        "parity.Fields::inherited#0"
    );
    assert_eq!(
        names.field(&code, &code.types[duplicate.0], 2),
        "parity.DuplicateFields::inherited#0"
    );
    assert!(!names.unstable.load(Ordering::Relaxed));
}

#[test]
fn callee_uses_wire_ownership_over_convenience_function_name() {
    let mut code = load();
    let owner = object(&mut code, "parity._Module.Class", None);
    let alias = string(&mut code, "binding");
    let named = function(&mut code, alias, Some(owner));
    let anonymous = function(&mut code, alias, Some(owner));
    let typed = function(&mut code, alias, Some(owner));
    proto(&mut code, owner, "method", 0, named);
    proto(&mut code, owner, "__anon_13", 1, typed);
    let int = ty(&mut code, Type::I32);
    obj_mut(&mut code, owner).fields.push(ObjField {
        name: alias,
        t: int,
    });
    obj_mut(&mut code, owner)
        .bindings
        .insert(RefField(0), named);
    let names = Namer::new(&code, |_| "body".to_string());
    assert_eq!(
        names.function(&code, named.0),
        ["fn", "parity.Class.method"]
    );
    assert_eq!(names.function(&code, anonymous.0), ["anon", "body"]);
    assert_eq!(names.function(&code, typed.0), ["anon", "body"]);
    let raw = hlbc::index::findex_fun(&code, named.0).unwrap();
    assert_eq!(
        optional_name(&code, &raw).as_deref(),
        Some("parity._Module.Class.method")
    );
    let unbound = hlbc::index::findex_fun(&code, anonymous.0).unwrap();
    assert!(optional_name(&code, &unbound).is_none());
}

#[test]
fn unnamed_and_rendered_capture_contexts_have_the_same_type_name() {
    let mut code = load();
    let rendered = string(&mut code, "parity.$__ClosureCtx_712");
    let unrelated = string(&mut code, "parity.__ClosureCtx_User");
    let indices = [RefString(0), rendered, unrelated].map(|name| {
        ty(
            &mut code,
            Type::Enum {
                name,
                global: RefGlobal(0),
                constructs: Vec::new(),
            },
        )
    });
    let names = namer(&code);
    let [unnamed, rendered, unrelated] = indices.map(|t| names.type_index(&code, t.0));
    assert_eq!(unnamed, rendered);
    assert_ne!(unnamed, unrelated);
}

#[test]
fn duplicate_proto_names_are_stable_but_distinguish_direct_callees() {
    let mut code = load();
    let owner = object(&mut code, "parity.Callees", None);
    let first = function(&mut code, RefString(0), None);
    let second = function(&mut code, RefString(0), None);
    proto(&mut code, owner, "read", -1, first);
    proto(&mut code, owner, "read", -1, second);
    let names = namer(&code);
    assert_eq!(
        names.function(&code, first.0),
        ["fn", "parity.Callees:proto::read#0"]
    );
    assert_eq!(
        names.function(&code, second.0),
        ["fn", "parity.Callees:proto::read#1"]
    );
    assert!(!names.unstable.load(Ordering::Relaxed));
}

#[test]
fn a_global_holder_uses_declaring_owner_and_survives_global_renumbering() {
    let make = |reordered: bool| {
        let mut code = load();
        let storage = object(&mut code, "parity.Storage", None);
        let owner = object(&mut code, "parity.Owner", None);
        let first = code.globals.len();
        code.globals.extend([storage, storage]);
        let holder = first + reordered as usize;
        obj_mut(&mut code, owner).global = RefGlobal(holder + 1);
        (code, holder, first + (!reordered) as usize)
    };
    let (left, holder, other) = make(false);
    let (right, moved, _) = make(true);
    let left_names = namer(&left);
    let token = left_names.global_(&left, holder);
    assert_eq!(token, ["global", "obj:parity.Storage", "obj:parity.Owner"]);
    assert_eq!(token, namer(&right).global_(&right, moved));
    assert!(!left_names.unstable.load(Ordering::Relaxed));
    assert_eq!(left_names.global_(&left, other)[0], "global?");
    assert!(left_names.unstable.load(Ordering::Relaxed));
}

#[test]
fn constant_globals_resolve_pool_values_without_merging_duplicate_cells() {
    let make = |kind: Type, padding: bool, duplicate: bool| {
        let mut code = load();
        let storage = object(&mut code, "parity.ConstantStorage", None);
        let name = string(&mut code, "value");
        let t = ty(&mut code, kind);
        obj_mut(&mut code, storage)
            .own_fields
            .push(ObjField { name, t });
        if padding {
            code.ints.push(0);
        }
        let pool = code.ints.len();
        code.ints.extend([7, 7]);
        let index = code.globals.len();
        let mut add = |slot| {
            let global = RefGlobal(code.globals.len());
            code.globals.push(storage);
            code.constants
                .get_or_insert_with(Vec::new)
                .push(ConstantDef {
                    global,
                    fields: vec![slot],
                });
        };
        add(pool);
        if duplicate {
            add(pool + 1);
        }
        (code, index)
    };
    let (known, i) = make(Type::I32, false, false);
    let (renumbered, j) = make(Type::I32, true, false);
    let token = namer(&known).global_(&known, i);
    assert_eq!(token[0], "const");
    assert_eq!(token, namer(&renumbered).global_(&renumbered, j));
    let (duplicate, i) = make(Type::I32, false, true);
    let names = namer(&duplicate);
    assert_eq!(names.global_(&duplicate, i)[0], "global?");
    assert_eq!(names.global_(&duplicate, i + 1)[0], "global?");
    assert!(names.unstable.load(Ordering::Relaxed));
    let (unknown, i) = make(Type::Dyn, false, false);
    assert_eq!(namer(&unknown).global_(&unknown, i)[0], "global?");
}

#[test]
fn written_string_global_is_not_inlined_as_a_literal() {
    let make = |written: bool| {
        let mut code = load();
        let ty_string = object(&mut code, "String", None);
        let ty_bytes = ty(&mut code, Type::Bytes);
        let ty_length = ty(&mut code, Type::I32);
        let bytes = string(&mut code, "bytes");
        let length = string(&mut code, "length");
        obj_mut(&mut code, ty_string).own_fields.extend([
            ObjField {
                name: bytes,
                t: ty_bytes,
            },
            ObjField {
                name: length,
                t: ty_length,
            },
        ]);
        let text = "parity!literal";
        let text_pool = string(&mut code, text);
        let length_pool = code.ints.len();
        code.ints.push(text.len() as i32);
        let global = RefGlobal(code.globals.len());
        code.globals.push(ty_string);
        code.constants
            .get_or_insert_with(Vec::new)
            .push(ConstantDef {
                global,
                fields: vec![text_pool.0, length_pool],
            });
        if written {
            let t = ty(
                &mut code,
                Type::Fun(TypeFun {
                    args: vec![ty_string],
                    ret: ty_string,
                }),
            );
            function(&mut code, RefString(0), None);
            let writer = code.functions.last_mut().unwrap();
            writer.t = t;
            writer.regs = vec![ty_string];
            writer.ops = vec![
                Opcode::SetGlobal {
                    global,
                    src: Reg(0),
                },
                Opcode::Ret { ret: Reg(0) },
            ];
        }
        (code, global.0)
    };
    let (read_only, i) = make(false);
    assert_eq!(
        namer(&read_only).global_(&read_only, i),
        ["str", "parity!literal"]
    );
    let (written, i) = make(true);
    let names = namer(&written);
    assert_eq!(names.global_(&written, i)[0], "global?");
    assert!(names.unstable.load(Ordering::Relaxed));
}

#[test]
fn enum_singletons_use_the_initializer_tag_not_the_global_number() {
    let mut code = Bytecode::default();
    string(&mut code, "");
    let owner = object(&mut code, "$Type", None);
    let init = function(&mut code, RefString(0), Some(owner));
    proto(&mut code, owner, "initEnum", -1, init);
    let class = object(&mut code, "Enum", None);
    let values = string(&mut code, "__evalues__");
    let array = ty(&mut code, Type::Array);
    obj_mut(&mut code, class).own_fields.push(ObjField {
        name: values,
        t: array,
    });
    let name = string(&mut code, "Side");
    let constructs = ["Left", "Right"].map(|s| hlbc::types::EnumConstruct {
        name: string(&mut code, s),
        params: Vec::new(),
    });
    let side = ty(
        &mut code,
        Type::Enum {
            name,
            global: RefGlobal(0),
            constructs: constructs.into(),
        },
    );
    code.globals.extend([side, side]);
    code.entrypoint = function(&mut code, RefString(0), None);
    let type_reg = ty(&mut code, Type::Type);
    let int = ty(&mut code, Type::I32);
    let dyn_reg = ty(&mut code, Type::Dyn);
    let entry = code.functions.last_mut().unwrap();
    entry.regs = vec![type_reg, type_reg, class, array, int, dyn_reg, side];
    entry.ops = vec![
        Opcode::Type {
            dst: Reg(0),
            ty: class,
        },
        Opcode::Type {
            dst: Reg(1),
            ty: side,
        },
        Opcode::Call2 {
            dst: Reg(2),
            fun: init,
            arg0: Reg(0),
            arg1: Reg(1),
        },
        Opcode::Field {
            dst: Reg(3),
            obj: Reg(2),
            field: RefField(0),
        },
    ];
    for index in [1, 0] {
        let ptr = RefInt(code.ints.len());
        code.ints.push(1 - index as i32);
        entry.ops.extend([
            Opcode::Int { dst: Reg(4), ptr },
            Opcode::GetArray {
                dst: Reg(5),
                array: Reg(3),
                index: Reg(4),
            },
            Opcode::SafeCast {
                dst: Reg(6),
                src: Reg(5),
            },
            Opcode::SetGlobal {
                global: RefGlobal(index),
                src: Reg(6),
            },
        ]);
    }
    assert_eq!(
        namer(&code).global_(&code, 0),
        ["enum", "enum:Side", "1", "Right"]
    );
    assert_eq!(
        namer(&code).global_(&code, 1),
        ["enum", "enum:Side", "0", "Left"]
    );
    // An early return after registration, as Haxe 4.3 emits, leaves both identities intact.
    let branch = |offset| Opcode::JNull {
        reg: Reg(6),
        offset,
    };
    code.functions.last_mut().unwrap().ops.push(branch(0));
    assert_eq!(
        namer(&code).global_(&code, 0),
        ["enum", "enum:Side", "1", "Right"]
    );
    // A jump back into it does not.
    *code.functions.last_mut().unwrap().ops.last_mut().unwrap() = branch(-5);
    assert_eq!(namer(&code).global_(&code, 0)[0], "global?");
    code.functions.last_mut().unwrap().ops.pop();
    code.functions
        .last_mut()
        .unwrap()
        .ops
        .push(Opcode::SetGlobal {
            global: RefGlobal(0),
            src: Reg(6),
        });
    assert_eq!(namer(&code).global_(&code, 0)[0], "global?");
}

#[test]
fn recursive_anonymous_callees_do_not_get_signatures() {
    let mut code = load();
    let owner = object(&mut code, "parity.Closures", None);
    let recursive = function(&mut code, RefString(0), None);
    let control = function(&mut code, RefString(0), None);
    proto(&mut code, owner, "__anon_1", -1, recursive);
    proto(&mut code, owner, "__anon_2", -1, control);
    let fun = code
        .functions
        .iter_mut()
        .find(|f| f.findex == recursive)
        .unwrap();
    fun.ops[0] = Opcode::Call0 {
        dst: Reg(0),
        fun: recursive,
    };
    let signer = Signer::new(&code, true, true);
    let get = |i: RefFun| match hlbc::index::findex_fun(&code, i.0).unwrap() {
        FunPtr::Fun(f) => f,
        FunPtr::Native(_) => panic!("expected bytecode function"),
    };
    let result = signer.signature(get(recursive));
    assert_eq!(result.reason.as_deref(), Some("recursive lifted closure"));
    assert!(result.digest.is_none());
    assert!(signer.signature(get(control)).digest.is_some());
}

/// Startup that registers an interface class object and a core type.
fn registration(edit: impl FnOnce(&mut Vec<Opcode>)) -> (Bytecode, usize, usize) {
    let mut code = Bytecode::default();
    string(&mut code, "");
    let owner = object(&mut code, "$Type", None);
    let init = function(&mut code, RefString(0), Some(owner));
    let register = function(&mut code, RefString(0), Some(owner));
    proto(&mut code, owner, "initClass", -1, init);
    proto(&mut code, owner, "register", -1, register);
    let type_reg = ty(&mut code, Type::Type);
    let bytes = ty(&mut code, Type::Bytes);
    let double = ty(&mut code, Type::F64);
    let class = object(&mut code, "Class", None);
    let described = string(&mut code, "__type__");
    obj_mut(&mut code, class).own_fields.push(ObjField {
        name: described,
        t: type_reg,
    });
    let shape = object(&mut code, "$Shape", Some(class));
    let area = string(&mut code, "area");
    let instance = ty(
        &mut code,
        Type::Virtual {
            fields: vec![ObjField {
                name: area,
                t: double,
            }],
        },
    );
    let name = string(&mut code, "demo.Shape");
    let float = string(&mut code, "Float");
    let first = code.globals.len();
    code.globals.extend([shape, class]);
    code.entrypoint = function(&mut code, RefString(0), None);
    let entry = code.functions.last_mut().unwrap();
    entry.regs = vec![type_reg, type_reg, bytes, class, shape, double, class];
    entry.ops = vec![
        Opcode::Type { dst: Reg(0), ty: shape },
        Opcode::Type { dst: Reg(1), ty: instance },
        Opcode::String { dst: Reg(2), ptr: name },
        Opcode::Call3 { dst: Reg(3), fun: init, arg0: Reg(0), arg1: Reg(1), arg2: Reg(2) },
        Opcode::SafeCast { dst: Reg(4), src: Reg(3) },
        Opcode::SetGlobal { global: RefGlobal(first), src: Reg(4) },
        Opcode::New { dst: Reg(6) },
        Opcode::Type { dst: Reg(0), ty: double },
        Opcode::SetField { obj: Reg(6), field: RefField(0), src: Reg(0) },
        Opcode::SetGlobal { global: RefGlobal(first + 1), src: Reg(6) },
        Opcode::String { dst: Reg(2), ptr: float },
        Opcode::Call2 { dst: Reg(5), fun: register, arg0: Reg(2), arg1: Reg(6) },
    ];
    edit(&mut entry.ops);
    (code, first, first + 1)
}

#[test]
fn class_objects_without_a_holder_are_named_by_startup_registration() {
    let (code, class, core) = registration(|_| {});
    let names = namer(&code);
    assert_eq!(
        names.global_(&code, class),
        ["class", "obj:$Shape", "virt{area:F64}", "demo.Shape"]
    );
    assert_eq!(
        names.global_(&code, core),
        ["coretype", "obj:Class", "F64", "Float"]
    );
    assert!(!names.unstable.load(Ordering::Relaxed));
}

#[test]
fn startup_registration_needs_the_registered_object() {
    let unnamed = |pick: fn(usize, usize) -> usize, edit: fn(&mut Vec<Opcode>)| {
        let (code, class, core) = registration(edit);
        assert_eq!(namer(&code).global_(&code, pick(class, core))[0], "global?");
    };
    unnamed(|class, _| class, |ops| ops[4] = Opcode::Null { dst: Reg(4) });
    unnamed(|class, _| class, |ops| ops.insert(4, Opcode::New { dst: Reg(3) }));
    unnamed(|class, _| class, |ops| ops[2] = Opcode::Null { dst: Reg(2) });
    unnamed(|class, _| class, |ops| ops.insert(2, Opcode::JAlways { offset: 0 }));
    unnamed(|_, core| core, |ops| ops[8] = Opcode::Null { dst: Reg(0) });
    unnamed(|_, core| core, |ops| ops.insert(10, Opcode::New { dst: Reg(6) }));
}
