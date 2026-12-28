use std::path::Path;

use hlbc::opcodes::Opcode::{self, *};
use hlbc::types::{RefField, RefType, Reg};
use hlbc::Bytecode;
use hlbc_equiv::lift::{lift, Lifted};
use hlbc_equiv::names::Namer;

fn image() -> Bytecode {
    Bytecode::from_file(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/Branch.hl"))
        .expect("load Branch.hl")
}

fn lifted(code: &Bytecode, ops: &[Opcode], regs: &[RefType]) -> Lifted {
    lift(code, ops, regs, &Namer::new(code, |_| Default::default())).expect("lift")
}

fn bool_diamond(on_false: u32, on_true: u32) -> [Opcode; 7] {
    [
        JTrue {
            cond: Reg(0),
            offset: 2,
        },
        Bool {
            dst: Reg(1),
            value: false,
        },
        JAlways { offset: 1 },
        Bool {
            dst: Reg(1),
            value: true,
        },
        JTrue {
            cond: Reg(1),
            offset: 1,
        },
        Ret { ret: Reg(on_false) },
        Ret { ret: Reg(on_true) },
    ]
}

#[test]
fn materialized_bool_is_only_removed_if_not_read_after_the_branch() {
    let mut code = image();
    let b = RefType(code.types.len());
    code.types.push(hlbc::types::Type::Bool);
    let regs = [b; 3];

    let live = lifted(&code, &bool_diamond(2, 1), &regs);
    for value in [true, false] {
        assert!(live
            .blocks
            .iter()
            .flat_map(|b| &b.ops)
            .any(|op| matches!(op, Bool { dst: Reg(1), value: written } if *written == value)));
    }

    let fused = lifted(&code, &bool_diamond(2, 0), &regs);
    let [taken, fallthrough] = fused.blocks[0].term.succs.as_slice() else {
        panic!("expected the original comparison")
    };
    assert_eq!(fused.blocks[0].term.regs, [0]);
    assert_eq!(fused.blocks[*taken as usize].term.regs, [0]);
    assert_eq!(fused.blocks[*fallthrough as usize].term.regs, [2]);
    assert!(!fused
        .blocks
        .iter()
        .flat_map(|b| &b.ops)
        .any(|op| matches!(op, Bool { .. })));
}

#[test]
fn ref_write_invalidates_a_constant_guard() {
    use hlbc::types::Type;
    let mut code = image();
    let b = RefType(code.types.len());
    let reference = RefType(code.types.len() + 1);
    code.types.extend([Type::Bool, Type::Ref(b)]);
    let cfg = lifted(
        &code,
        &[
            Bool {
                dst: Reg(1),
                value: false,
            },
            Ref {
                dst: Reg(2),
                src: Reg(1),
            },
            Setref {
                dst: Reg(2),
                value: Reg(0),
            },
            JTrue {
                cond: Reg(1),
                offset: 1,
            },
            Ret { ret: Reg(0) },
            Ret { ret: Reg(1) },
        ],
        &[b, b, reference],
    );
    assert_eq!(cfg.blocks[0].term.kind, "cond");
    assert_eq!(cfg.blocks[0].term.regs, [1]);
}

#[test]
fn materialized_bool_can_still_be_read_by_a_handler() {
    use hlbc::types::Type;
    let mut code = image();
    let b = RefType(code.types.len());
    let dyn_ref = RefType(code.types.len() + 1);
    code.types.extend([Type::Bool, Type::Dyn]);
    let cfg = lifted(
        &code,
        &[
            Trap {
                exc: Reg(5),
                offset: 10,
            },
            JTrue {
                cond: Reg(0),
                offset: 2,
            },
            Bool {
                dst: Reg(1),
                value: false,
            },
            JAlways { offset: 1 },
            Bool {
                dst: Reg(1),
                value: true,
            },
            JTrue {
                cond: Reg(1),
                offset: 2,
            },
            NullCheck { reg: Reg(3) },
            JAlways { offset: 1 },
            NullCheck { reg: Reg(4) },
            EndTrap { exc: Reg(1) },
            Ret { ret: Reg(2) },
            Ret { ret: Reg(1) },
        ],
        &[b, b, b, dyn_ref, dyn_ref, dyn_ref],
    );
    assert!(cfg.traps[&0].needed.contains(&1));
}

#[test]
fn a_catch_that_shares_normal_flow_gets_an_exception_only_edge() {
    use hlbc::types::Type;
    let mut code = image();
    let dyn_ref = RefType(code.types.len());
    code.types.push(Type::Dyn);
    let cfg = lifted(
        &code,
        &[
            Trap {
                exc: Reg(0),
                offset: 3,
            },
            NullCheck { reg: Reg(0) },
            EndTrap { exc: Reg(1) },
            JAlways { offset: 0 },
            Ret { ret: Reg(0) },
        ],
        &[dyn_ref],
    );
    let normal = cfg.blocks[0].term.succs[0] as usize;
    let exceptional = cfg.blocks[0].term.succs[1] as usize;
    let destination = cfg.blocks[normal].term.succs[0] as usize;
    assert_eq!(cfg.preds[exceptional], [0]);
    assert_eq!(cfg.blocks[exceptional].term.succs, [destination as u32]);
    assert_eq!(cfg.preds[destination], [normal as u32, exceptional as u32]);
}

#[test]
fn an_outer_catch_tracks_an_inner_traps_exception_register() {
    use hlbc::types::Type;
    let mut code = image();
    let dyn_ref = RefType(code.types.len());
    code.types.push(Type::Dyn);
    let cfg = lifted(
        &code,
        &[
            Trap {
                exc: Reg(0),
                offset: 5,
            },
            Trap {
                exc: Reg(1),
                offset: 2,
            },
            EndTrap { exc: Reg(1) },
            JAlways { offset: 1 },
            NullCheck { reg: Reg(2) },
            EndTrap { exc: Reg(1) },
            Ret { ret: Reg(1) },
        ],
        &[dyn_ref; 3],
    );
    assert!(cfg.traps[&0].needed.contains(&1));
}

#[test]
fn dead_value_filter_keeps_the_implicit_receiver_write() {
    let code = image();
    let obj = RefType(
        code.types
            .iter()
            .position(|ty| matches!(ty, hlbc::types::Type::Obj(_)))
            .unwrap(),
    );
    let cfg = lifted(
        &code,
        &[
            Mov {
                dst: Reg(0),
                src: Reg(1),
            },
            SetThis {
                field: RefField(0),
                src: Reg(2),
            },
            Ret { ret: Reg(1) },
        ],
        &[obj; 3],
    );
    assert!(matches!(
        &cfg.blocks[0].ops[..],
        [
            Mov {
                dst: Reg(0),
                src: Reg(1)
            },
            SetThis { .. }
        ]
    ));
}

#[test]
fn dead_results_do_not_remove_virtual_conversion_or_type_dereference() {
    use hlbc::types::Type;
    let mut code = image();
    let base = code.types.len();
    code.types.extend([
        Type::Dyn,
        Type::Virtual { fields: Vec::new() },
        Type::Type,
        Type::I32,
    ]);
    let cfg = lifted(
        &code,
        &[
            ToVirtual {
                dst: Reg(1),
                src: Reg(0),
            },
            GetTID {
                dst: Reg(3),
                src: Reg(2),
            },
            Mov {
                dst: Reg(4),
                src: Reg(0),
            },
            Ret { ret: Reg(0) },
        ],
        &[
            RefType(base),
            RefType(base + 1),
            RefType(base + 2),
            RefType(base + 3),
            RefType(base),
        ],
    );
    assert!(matches!(
        &cfg.blocks[0].ops[..],
        [ToVirtual { .. }, GetTID { .. }]
    ));
}

#[test]
fn an_unused_dynamic_comparison_keeps_its_effect_and_operand_order() {
    use hlbc::types::Type;
    let mut code = image();
    let dyn_ref = RefType(code.types.len());
    code.types.push(Type::Dyn);
    let cfg = lifted(
        &code,
        &[
            JSGt {
                a: Reg(1),
                b: Reg(0),
                offset: 0,
            },
            Ret { ret: Reg(0) },
        ],
        &[dyn_ref; 2],
    );
    let term = &cfg.blocks[0].term;
    assert_eq!(term.pred, "effect:JSGt");
    assert_eq!(term.regs, [1, 0]);
    assert_eq!(term.succs, [1, 1]);
}

#[test]
fn reentering_a_trap_without_popping_is_unsupported() {
    use hlbc::types::Type;
    let mut code = image();
    let dyn_ref = RefType(code.types.len());
    code.types.push(Type::Dyn);
    let bad = lift(
        &code,
        &[
            Label,
            Trap {
                exc: Reg(0),
                offset: 1,
            },
            JAlways { offset: -3 },
            Ret { ret: Reg(0) },
        ],
        &[dyn_ref],
        &Namer::new(&code, |_| Default::default()),
    );
    assert_eq!(
        bad.unwrap_err().0,
        "a loop re-enters a trap without leaving it"
    );
}
