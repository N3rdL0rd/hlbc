use std::path::Path;

use hlbc::opcodes::Opcode::{self, *};
use hlbc::types::{Function, RefFloat, RefFun, RefInt, RefType, Reg, Type, TypeFun};
use hlbc::Bytecode;
use hlbc_equiv::signature;

struct Fixture {
    code: Bytecode,
    caller: Function,
    callee: usize,
    int: RefType,
    reference: RefType,
    dyn_: RefType,
}

impl Fixture {
    fn new(args: &[Type]) -> Self {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/OptionalArg.hl");
        let mut code = Bytecode::from_file(path).expect("optional argument fixture");
        let mut caller = code.entrypoint().clone();
        let callee = code
            .functions
            .iter()
            .position(|f| f.name(&code).as_str() == "g")
            .expect("callee g");
        code.ints = vec![0, 7, 8, 9];
        let int = add_type(&mut code, Type::I32);
        let reference = add_type(&mut code, Type::Ref(int));
        let dyn_ = add_type(&mut code, Type::Dyn);
        let args = args
            .iter()
            .map(|ty| match ty {
                Type::I32 => int,
                Type::Dyn => dyn_,
                _ => unreachable!(),
            })
            .collect();
        caller.t = add_type(&mut code, Type::Fun(TypeFun { args, ret: int }));
        caller.debug_info = None;
        caller.assigns = None;
        let mut fixture = Self {
            code,
            caller,
            callee,
            int,
            reference,
            dyn_,
        };
        fixture.set_callee(
            reference,
            &[reference, int],
            [default_prologue().as_slice(), &[ret(1)]].concat(),
        );
        fixture
    }

    fn set_callee(&mut self, param: RefType, regs: &[RefType], ops: Vec<Opcode>) {
        let ty = add_type(
            &mut self.code,
            Type::Fun(TypeFun {
                args: vec![param],
                ret: self.int,
            }),
        );
        let f = &mut self.code.functions[self.callee];
        f.t = ty;
        f.regs = regs.to_vec();
        f.ops = ops;
        f.debug_info = None;
        f.assigns = None;
    }

    fn callee(&self) -> RefFun {
        self.code.functions[self.callee].findex
    }

    fn sign(&self, regs: &[RefType], ops: Vec<Opcode>) -> std::string::String {
        let mut caller = self.caller.clone();
        caller.regs = regs.to_vec();
        caller.ops = ops;
        let result = signature(&self.code, &caller, true, true);
        result
            .digest
            .unwrap_or_else(|| panic!("signature rejected: {:?}", result.reason))
    }
}

fn add_type(code: &mut Bytecode, ty: Type) -> RefType {
    let index = RefType(code.types.len());
    code.types.push(ty);
    index
}

fn int(dst: u32, ptr: usize) -> Opcode {
    Int {
        dst: Reg(dst),
        ptr: RefInt(ptr),
    }
}

fn ret(reg: u32) -> Opcode {
    Ret { ret: Reg(reg) }
}

fn address(dst: u32, src: u32) -> Opcode {
    Ref {
        dst: Reg(dst),
        src: Reg(src),
    }
}

fn default_prologue() -> [Opcode; 4] {
    [
        JNotNull {
            reg: Reg(0),
            offset: 2,
        },
        int(1, 1),
        JAlways { offset: 1 },
        Unref {
            dst: Reg(1),
            src: Reg(0),
        },
    ]
}

#[test]
fn ref_argument_observes_a_write_after_address_is_taken() {
    let f = Fixture::new(&[]);
    let sign = |arg, value| {
        f.sign(
            &[f.int, f.reference, f.int],
            vec![
                int(0, 1),
                arg,
                int(0, value),
                Call1 {
                    dst: Reg(2),
                    fun: f.callee(),
                    arg0: Reg(1),
                },
                ret(2),
            ],
        )
    };
    let omitted = sign(Null { dst: Reg(1) }, 2);
    assert_eq!(sign(address(1, 0), 1), omitted);
    assert_ne!(sign(address(1, 0), 2), omitted);
}

#[test]
fn cell_writes_before_a_call_do_not_depend_on_register_numbers() {
    let f = Fixture::new(&[]);
    // Constants 8 and 9 sit at pool indices 2 and 3.
    let sign = |first: u32, second: u32, values: [usize; 2]| {
        let call = |arg: u32| Call1 {
            dst: Reg(4),
            fun: f.callee(),
            arg0: Reg(arg),
        };
        f.sign(
            &[f.int, f.int, f.reference, f.reference, f.int],
            vec![
                int(first, values[0]),
                int(second, values[1]),
                address(2, first),
                address(3, second),
                call(2),
                call(3),
                ret(4),
            ],
        )
    };
    assert_eq!(sign(0, 1, [2, 3]), sign(1, 0, [2, 3]));
    assert_ne!(sign(0, 1, [2, 3]), sign(1, 0, [3, 2]));
}

#[test]
fn another_reference_can_change_the_default_before_the_call() {
    let f = Fixture::new(&[]);
    let sign = |arg| {
        f.sign(
            &[f.int, f.reference, f.reference, f.int],
            vec![
                int(0, 1),
                address(1, 0),
                arg,
                int(3, 2),
                Setref {
                    dst: Reg(1),
                    value: Reg(3),
                },
                Call1 {
                    dst: Reg(3),
                    fun: f.callee(),
                    arg0: Reg(2),
                },
                ret(3),
            ],
        )
    };
    assert_ne!(sign(address(2, 0)), sign(Null { dst: Reg(2) }));
}

#[test]
fn optional_guard_does_not_hide_conditional_parameter_reuse() {
    let mut f = Fixture::new(&[]);
    let mut callee = default_prologue().to_vec();
    callee.extend([
        int(2, 1),
        JEq {
            a: Reg(1),
            b: Reg(2),
            offset: 1,
        },
        Null { dst: Reg(0) },
        JNull {
            reg: Reg(0),
            offset: 1,
        },
        int(1, 3),
        ret(1),
    ]);
    f.set_callee(f.reference, &[f.reference, f.int, f.int], callee);
    let sign = |arg| {
        f.sign(
            &[f.int, f.reference, f.int],
            vec![
                int(0, 1),
                arg,
                Call1 {
                    dst: Reg(2),
                    fun: f.callee(),
                    arg0: Reg(1),
                },
                ret(2),
            ],
        )
    };
    assert_ne!(sign(address(1, 0)), sign(Null { dst: Reg(1) }));
}

#[test]
fn a_branch_into_the_optional_diamond_can_bypass_the_null_guard() {
    let mut f = Fixture::new(&[]);
    let mut callee = vec![JAlways { offset: 3 }];
    callee.extend(default_prologue());
    callee.push(ret(1));
    f.set_callee(f.reference, &[f.reference, f.int], callee);
    let sign = |arg| {
        f.sign(
            &[f.int, f.reference, f.int],
            vec![
                int(0, 1),
                arg,
                Call1 {
                    dst: Reg(2),
                    fun: f.callee(),
                    arg0: Reg(1),
                },
                ret(2),
            ],
        )
    };
    assert_ne!(sign(address(1, 0)), sign(Null { dst: Reg(1) }));
}

#[test]
fn optional_default_keys_use_the_float_register_precision() {
    let mut f = Fixture::new(&[]);
    let float = add_type(&mut f.code, Type::F32);
    let reference = add_type(&mut f.code, Type::Ref(float));
    f.code.floats = vec![16777217.0, 16777216.0, 16777218.0];
    f.set_callee(
        reference,
        &[reference, float, f.int],
        vec![
            JNotNull {
                reg: Reg(0),
                offset: 2,
            },
            Float {
                dst: Reg(1),
                ptr: RefFloat(0),
            },
            JAlways { offset: 1 },
            Unref {
                dst: Reg(1),
                src: Reg(0),
            },
            ToInt {
                dst: Reg(2),
                src: Reg(1),
            },
            ret(2),
        ],
    );
    let sign = |arg, value| {
        f.sign(
            &[float, reference, f.int],
            vec![
                Float {
                    dst: Reg(0),
                    ptr: RefFloat(value),
                },
                arg,
                Call1 {
                    dst: Reg(2),
                    fun: f.callee(),
                    arg0: Reg(1),
                },
                ret(2),
            ],
        )
    };
    let omitted = sign(Null { dst: Reg(1) }, 0);
    assert_eq!(sign(address(1, 0), 1), omitted);
    assert_ne!(sign(address(1, 0), 2), omitted);
}

#[test]
fn arithmetic_overwriting_one_phi_input_does_not_recover_the_old_constant() {
    let f = Fixture::new(&[Type::I32]);
    let sign = |arg| {
        f.sign(
            &[f.int, f.int, f.int, f.reference, f.int],
            vec![
                int(1, 0),
                JSLt {
                    a: Reg(0),
                    b: Reg(1),
                    offset: 3,
                },
                int(1, 1),
                Incr { dst: Reg(1) },
                JAlways { offset: 1 },
                int(1, 1),
                Mov {
                    dst: Reg(2),
                    src: Reg(1),
                },
                arg,
                Call1 {
                    dst: Reg(4),
                    fun: f.callee(),
                    arg0: Reg(3),
                },
                Add {
                    dst: Reg(4),
                    a: Reg(4),
                    b: Reg(1),
                },
                ret(4),
            ],
        )
    };
    assert_ne!(sign(address(3, 2)), sign(Null { dst: Reg(3) }));
}

#[test]
fn a_temporary_before_the_first_ref_is_not_observable_by_an_earlier_call() {
    let f = Fixture::new(&[]);
    let sign = |before, passed, after| {
        let call = Call1 {
            dst: Reg(2),
            fun: f.callee(),
            arg0: Reg(1),
        };
        f.sign(
            &[f.int, f.reference, f.int],
            vec![
                int(0, before),
                Null { dst: Reg(1) },
                call.clone(),
                int(0, passed),
                address(1, 0),
                call.clone(),
                int(0, after),
                call,
                ret(2),
            ],
        )
    };
    assert_eq!(sign(1, 2, 3), sign(0, 2, 3));
    assert_ne!(sign(1, 2, 3), sign(1, 0, 3));
    assert_ne!(sign(1, 2, 3), sign(1, 2, 0));
}

#[test]
fn calls_can_write_through_a_reference() {
    let mut f = Fixture::new(&[]);
    f.set_callee(
        f.reference,
        &[f.reference, f.int],
        vec![
            int(1, 2),
            Setref {
                dst: Reg(0),
                value: Reg(1),
            },
            ret(1),
        ],
    );
    let sign = |result| {
        f.sign(
            &[f.int, f.reference, f.int, f.int],
            vec![
                int(0, 1),
                address(1, 0),
                Call1 {
                    dst: Reg(2),
                    fun: f.callee(),
                    arg0: Reg(1),
                },
                int(3, 1),
                ret(result),
            ],
        )
    };
    assert_ne!(sign(0), sign(3));
}

#[test]
fn unref_through_phi_can_observe_a_pending_write() {
    let f = Fixture::new(&[Type::I32]);
    let sign = |value| {
        f.sign(
            &[f.int, f.int, f.int, f.reference, f.int],
            vec![
                int(1, 1),
                int(2, 3),
                JSLt {
                    a: Reg(0),
                    b: Reg(1),
                    offset: 2,
                },
                address(3, 1),
                JAlways { offset: 1 },
                address(3, 2),
                int(1, value),
                Unref {
                    dst: Reg(4),
                    src: Reg(3),
                },
                ret(4),
            ],
        )
    };
    assert_ne!(sign(1), sign(2));
}

#[test]
fn catch_can_observe_an_address_taken_register_through_a_reference() {
    let f = Fixture::new(&[Type::Dyn]);
    let sign = |value| {
        f.sign(
            &[f.dyn_, f.int, f.reference, f.dyn_, f.int],
            vec![
                int(1, 1),
                address(2, 1),
                int(4, 0),
                Trap {
                    exc: Reg(3),
                    offset: 4,
                },
                int(1, value),
                NullCheck { reg: Reg(0) },
                EndTrap { exc: Reg(3) },
                ret(4),
                Unref {
                    dst: Reg(4),
                    src: Reg(2),
                },
                ret(4),
            ],
        )
    };
    assert_ne!(sign(2), sign(3));
}

#[test]
fn splicing_consecutive_dead_writes_preserves_the_preceding_effect() {
    let mut f = Fixture::new(&[]);
    // The call has no access to either local cell. In strict mode it still belongs
    // to the memory history, including when two dead writes follow it.
    let ty = add_type(
        &mut f.code,
        Type::Fun(TypeFun {
            args: vec![],
            ret: f.int,
        }),
    );
    let target = &mut f.code.functions[f.callee];
    target.t = ty;
    target.regs = vec![f.int];
    target.ops = vec![int(0, 0), ret(0)];
    let call = || Call0 {
        dst: Reg(4),
        fun: f.callee(),
    };
    let regs = [f.int, f.int, f.reference, f.reference, f.int];
    let two_calls = f.sign(&regs, vec![call(), call(), ret(4)]);
    assert_eq!(
        f.sign(
            &regs,
            vec![
                call(),
                int(0, 1),
                int(1, 2),
                address(2, 0),
                address(3, 1),
                call(),
                ret(4)
            ]
        ),
        two_calls,
    );
    assert_ne!(f.sign(&regs, vec![call(), ret(4)]), two_calls);
}
