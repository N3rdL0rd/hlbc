use hlbc::opcodes::Opcode::{self, *};
use hlbc::types::{Reg, TypeFun};
use hlbc::{Bytecode, Function, RefFloat, RefInt, RefType, Type};
use hlbc_equiv::{signature, Signature};

fn sign(regs: Vec<Type>, params: usize, mut ops: Vec<Opcode>) -> Signature {
    let mut code = Bytecode::default();
    code.ints = vec![0, 1];
    code.floats = vec![-0.0, f64::NAN];
    code.types = regs;
    let ret = RefType(code.types.len());
    code.types.push(Type::I32);
    let t = RefType(code.types.len());
    code.types.push(Type::Fun(TypeFun {
        args: (0..params).map(RefType).collect(),
        ret,
    }));
    ops.push(Ret {
        ret: Reg(ret.0 as u32),
    });
    let function = Function {
        t,
        findex: Default::default(),
        regs: (0..=ret.0).map(RefType).collect(),
        ops,
        debug_info: None,
        assigns: None,
        name: Default::default(),
        parent: None,
    };
    signature(&code, &function, true, true)
}

#[test]
fn equality_can_invert_the_edges_but_not_the_dynamic_operands() {
    let run = |op, no, yes| {
        sign(
            vec![Type::Dyn, Type::Dyn],
            2,
            vec![
                op,
                Int {
                    dst: Reg(2),
                    ptr: RefInt(no),
                },
                Ret { ret: Reg(2) },
                Int {
                    dst: Reg(2),
                    ptr: RefInt(yes),
                },
            ],
        )
    };
    let eq = run(
        JEq {
            a: Reg(0),
            b: Reg(1),
            offset: 2,
        },
        0,
        1,
    );
    let ne = JNotEq {
        a: Reg(0),
        b: Reg(1),
        offset: 2,
    };
    assert!(eq.matches(&run(ne.clone(), 1, 0)));
    assert!(!eq.matches(&run(ne, 0, 1)));
    assert!(!eq.matches(&run(
        JNotEq {
            a: Reg(1),
            b: Reg(0),
            offset: 2
        },
        1,
        0
    )));
}

#[test]
fn an_unused_type_or_virtual_conversion_can_still_throw() {
    let zero = Int {
        dst: Reg(2),
        ptr: RefInt(0),
    };
    for (source, target, conversion) in [
        (
            Type::Type,
            Type::I32,
            GetTID {
                dst: Reg(1),
                src: Reg(0),
            },
        ),
        (
            Type::Dyn,
            Type::Virtual { fields: vec![] },
            ToVirtual {
                dst: Reg(1),
                src: Reg(0),
            },
        ),
    ] {
        let regs = vec![source, target];
        let read = sign(regs.clone(), 1, vec![conversion, zero.clone()]);
        let omitted = sign(regs, 1, vec![zero.clone()]);
        assert!(read.digest.is_some() && omitted.digest.is_some());
        assert!(!read.matches(&omitted));
    }
}

#[test]
fn converting_null_to_a_virtual_has_no_effect() {
    let regs = vec![Type::Dyn, Type::Virtual { fields: vec![] }];
    let null = Null { dst: Reg(0) };
    let zero = Int {
        dst: Reg(2),
        ptr: RefInt(0),
    };
    let convert = ToVirtual {
        dst: Reg(1),
        src: Reg(0),
    };
    let converted = sign(regs.clone(), 0, vec![null.clone(), convert, zero.clone()]);
    let omitted = sign(regs, 0, vec![null, zero]);
    assert!(converted.digest.is_some());
    assert!(converted.matches(&omitted));
}

#[test]
fn fresh_allocations_keep_their_identity_in_the_effect_chain() {
    // Comparing two separately allocated objects is not a self-comparison.
    let run = |other| {
        sign(
            vec![Type::DynObj, Type::DynObj],
            0,
            vec![
                New { dst: Reg(0) },
                New { dst: Reg(1) },
                JNotEq {
                    a: Reg(0),
                    b: Reg(other),
                    offset: 2,
                },
                Int {
                    dst: Reg(2),
                    ptr: RefInt(0),
                },
                Ret { ret: Reg(2) },
                Int {
                    dst: Reg(2),
                    ptr: RefInt(1),
                },
            ],
        )
    };
    let same = run(0);
    let distinct = run(1);
    assert!(same.digest.is_some() && distinct.digest.is_some());
    assert!(!same.matches(&distinct));
}

#[test]
fn increment_is_not_full_width_i64_addition() {
    let run = |op| {
        sign(
            vec![Type::I64, Type::I64, Type::F64],
            1,
            vec![
                Int {
                    dst: Reg(1),
                    ptr: RefInt(1),
                },
                op,
                ToSFloat {
                    dst: Reg(2),
                    src: Reg(0),
                },
                ToInt {
                    dst: Reg(3),
                    src: Reg(2),
                },
            ],
        )
    };
    let inc = run(Incr { dst: Reg(0) });
    let add = run(Add {
        dst: Reg(0),
        a: Reg(0),
        b: Reg(1),
    });
    assert!(inc.digest.is_some() && add.digest.is_some());
    assert!(!inc.matches(&add));
}

#[test]
fn backend_dependent_float_pool_values_never_prove_equality() {
    for ptr in [RefFloat(0), RefFloat(1)] {
        let result = sign(
            vec![Type::F64],
            0,
            vec![
                Float { dst: Reg(0), ptr },
                ToInt {
                    dst: Reg(1),
                    src: Reg(0),
                },
            ],
        );
        assert!(result.digest.is_none());
        assert!(!result.matches(&result));
    }
}
