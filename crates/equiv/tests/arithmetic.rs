use hlbc::opcodes::Opcode::{self, *};
use hlbc::types::{Reg, TypeFun};
use hlbc::{Bytecode, Function, RefFloat, RefInt, RefType, Type};
use hlbc_equiv::signature;

const I64: RefType = RefType(0);
const F32: RefType = RefType(1);
const F64: RefType = RefType(2);

fn digest(
    regs: &[RefType],
    ret: Reg,
    ints: &[i32],
    floats: &[f64],
    mut ops: Vec<Opcode>,
) -> std::string::String {
    let mut code = Bytecode::default();
    code.ints = ints.to_vec();
    code.floats = floats.to_vec();
    code.types = vec![
        Type::I64,
        Type::F32,
        Type::F64,
        Type::Fun(TypeFun {
            args: vec![],
            ret: regs[ret.0 as usize],
        }),
    ];
    ops.push(Ret { ret });
    let func = Function {
        t: RefType(3),
        findex: Default::default(),
        regs: regs.to_vec(),
        ops,
        debug_info: None,
        assigns: None,
        name: Default::default(),
        parent: None,
    };
    let signed = signature(&code, &func, true, false);
    signed
        .digest
        .unwrap_or_else(|| panic!("{:?}", signed.reason))
}

#[test]
fn signed_i64_division_of_min_preserves_the_sign() {
    let (x, y) = (Reg(0), Reg(1));
    let ops = vec![
        Int {
            dst: x,
            ptr: RefInt(0),
        },
        Int {
            dst: y,
            ptr: RefInt(1),
        },
        Shl { dst: x, a: x, b: y },
        Int {
            dst: y,
            ptr: RefInt(2),
        },
        SDiv { dst: x, a: x, b: y },
    ];
    let expected = vec![
        Int {
            dst: x,
            ptr: RefInt(0),
        },
        Int {
            dst: y,
            ptr: RefInt(1),
        },
        Shl { dst: x, a: x, b: y },
        Neg { dst: x, src: x },
    ];
    assert_eq!(
        digest(&[I64, I64], x, &[1, 63, 2], &[], ops),
        digest(&[I64, I64], x, &[1, 62], &[], expected),
    );
}

#[test]
fn large_i64_shift_count_does_not_alias_an_unrelated_result() {
    let (x, y) = (Reg(0), Reg(1));
    let ops = vec![
        Int {
            dst: x,
            ptr: RefInt(0),
        },
        Int {
            dst: y,
            ptr: RefInt(1),
        },
        Shl { dst: y, a: x, b: y },
        Shl { dst: x, a: x, b: y },
    ];
    assert_ne!(
        digest(&[I64, I64], x, &[1, 32], &[], ops),
        digest(
            &[I64],
            x,
            &[0],
            &[],
            vec![Int {
                dst: x,
                ptr: RefInt(0)
            }]
        ),
    );
}

#[test]
fn i64_unsigned_division_does_not_assume_the_jit_width() {
    let (x, y) = (Reg(0), Reg(1));
    let shl = |count| {
        digest(
            &[I64, I64],
            x,
            &[1, count],
            &[],
            vec![
                Int {
                    dst: x,
                    ptr: RefInt(0),
                },
                Int {
                    dst: y,
                    ptr: RefInt(1),
                },
                Shl { dst: x, a: x, b: y },
            ],
        )
    };
    let division = digest(
        &[I64, I64],
        x,
        &[1, 32, 2],
        &[],
        vec![
            Int {
                dst: x,
                ptr: RefInt(0),
            },
            Int {
                dst: y,
                ptr: RefInt(1),
            },
            Shl { dst: x, a: x, b: y },
            Int {
                dst: y,
                ptr: RefInt(2),
            },
            UDiv { dst: x, a: x, b: y },
        ],
    );
    // 2^32 / 2 is 2^31 in the JIT and 0 under HLC's unsigned cast.
    assert_ne!(division, shl(31));
}

#[test]
fn i64_to_f32_rounds_directly() {
    let (x, shift, midpoint, out) = (Reg(0), Reg(1), Reg(2), Reg(3));
    let ops = vec![
        Int {
            dst: x,
            ptr: RefInt(0),
        },
        Int {
            dst: shift,
            ptr: RefInt(1),
        },
        Shl {
            dst: x,
            a: x,
            b: shift,
        },
        Int {
            dst: midpoint,
            ptr: RefInt(0),
        },
        Int {
            dst: shift,
            ptr: RefInt(2),
        },
        Shl {
            dst: midpoint,
            a: midpoint,
            b: shift,
        },
        Add {
            dst: x,
            a: x,
            b: midpoint,
        },
        Int {
            dst: midpoint,
            ptr: RefInt(0),
        },
        Add {
            dst: x,
            a: x,
            b: midpoint,
        },
        ToSFloat { dst: out, src: x },
    ];
    let actual = digest(&[I64, I64, I64, F32], out, &[1, 62, 38], &[], ops);
    let literal = |value| {
        digest(
            &[F32],
            x,
            &[],
            &[value],
            vec![Float {
                dst: x,
                ptr: RefFloat(0),
            }],
        )
    };
    assert_eq!(actual, literal(((1u64 << 62) + (1u64 << 39)) as f64));
    assert_ne!(actual, literal((1u64 << 62) as f64));
}

#[test]
fn float_negation_of_zero_does_not_merge_with_negative_zero() {
    let (x, y) = (Reg(0), Reg(1));
    assert_ne!(
        digest(
            &[F64],
            x,
            &[],
            &[0.0],
            vec![
                Float {
                    dst: x,
                    ptr: RefFloat(0)
                },
                Neg { dst: x, src: x },
            ]
        ),
        digest(
            &[F64, F64],
            x,
            &[],
            &[0.0, -1.0],
            vec![
                Float {
                    dst: x,
                    ptr: RefFloat(0)
                },
                Float {
                    dst: y,
                    ptr: RefFloat(1)
                },
                Mul { dst: x, a: x, b: y },
            ]
        ),
    );
}
