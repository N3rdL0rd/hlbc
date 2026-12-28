use hlbc::index::SearchIndex;
use hlbc::opcodes::Opcode;
use hlbc::types::{
    Function, ObjField, ObjProto, RefField, RefFun, RefGlobal, RefString, RefType, Reg, Type,
    TypeFun, TypeObj,
};
use hlbc::{Bytecode, Str};
use hlbc_equiv::score::{
    compare_projects, score_one, score_one_opcodes, verdict, CompareOptions, ScoreOneResult,
};
use hlbc_equiv::Signer;

const NAME: &str = "$Fixture.identity";

fn identity(ty: RefType, copies: usize, with_nop: bool) -> Bytecode {
    let mut image = Bytecode::default();
    image.version = 4;
    image.constants = Some(Vec::new());
    image.strings = ["", "$Fixture", "identity", "alias"]
        .into_iter()
        .map(Str::from)
        .collect();
    image.types = vec![
        Type::I32,
        Type::Bool,
        Type::Fun(TypeFun {
            args: vec![ty],
            ret: ty,
        }),
        Type::Obj(TypeObj {
            name: RefString(1),
            super_: None,
            global: RefGlobal(0),
            own_fields: vec![ObjField {
                name: RefString(3),
                t: RefType(2),
            }],
            protos: (0..copies)
                .map(|i| ObjProto {
                    name: RefString(2),
                    findex: RefFun(i),
                    pindex: -1,
                })
                .collect(),
            bindings: [(RefField(0), RefFun(0))].into(),
            fields: Vec::new(),
        }),
    ];
    let mut ops = Vec::new();
    if with_nop {
        ops.push(Opcode::Nop);
    }
    ops.push(Opcode::Ret { ret: Reg(0) });
    image.functions = (0..copies)
        .map(|i| Function {
            t: RefType(2),
            findex: RefFun(i),
            regs: vec![ty],
            ops: ops.clone(),
            debug_info: None,
            assigns: None,
            name: RefString(0),
            parent: None,
        })
        .collect();
    let mut wire = Vec::new();
    image.serialize(&mut wire).unwrap();
    Bytecode::deserialize(wire.as_slice()).unwrap()
}

fn single(original: &Bytecode, candidate: &Bytecode, recomp_name: Option<&str>) -> ScoreOneResult {
    score_one(
        original,
        &SearchIndex::build(original),
        candidate,
        &SearchIndex::build(candidate),
        NAME,
        recomp_name,
        true,
        &Signer::new(original, true, true),
        &Signer::new(candidate, true, true),
    )
}

#[test]
fn identical_opcode_text_does_not_prove_identical_signatures() {
    let ints = identity(RefType(0), 1, false);
    let bools = identity(RefType(1), 1, false);
    let result = compare_projects(&ints, &bools, CompareOptions::default());
    assert_eq!(result.summary.matched, 0);
    assert_eq!(result.results[NAME].status, "partial");
    assert_eq!(
        result.results[NAME].equivalence.as_deref(),
        Some("different")
    );
    assert_eq!(result.results[NAME].score, 1.0);

    let result = single(&ints, &bools, None);
    assert_eq!(result.verdict, verdict::DIFFERENT);
    assert_eq!(result.score, 1.0);
    assert_eq!(result.diff.as_deref(), Some(""));
}

#[test]
fn only_proof_counts_even_in_an_opcode_only_pass() {
    let ints = identity(RefType(0), 1, false);
    let padded = identity(RefType(0), 1, true);
    assert_eq!(
        compare_projects(&ints, &ints, CompareOptions::default()).results[NAME].status,
        "matched"
    );
    assert_eq!(single(&ints, &ints, None).verdict, verdict::EQUIVALENT);
    assert_eq!(
        compare_projects(&ints, &padded, CompareOptions::default()).results[NAME].status,
        "equivalent"
    );
    let padded_score = single(&ints, &padded, None);
    assert_eq!(padded_score.verdict, verdict::EQUIVALENT);
    assert!(padded_score.score < 1.0);

    let result = compare_projects(
        &ints,
        &ints,
        CompareOptions {
            use_equivalence: false,
            ..CompareOptions::default()
        },
    );
    assert_eq!(result.summary.matched, 0);
    assert_eq!(result.results[NAME].equivalence.as_deref(), Some("skipped"));
    let index = SearchIndex::build(&ints);
    let diagnostic = score_one_opcodes(&ints, &index, &ints, &index, NAME, None, false);
    assert_eq!(diagnostic.verdict, verdict::DIFFERENT);
    assert_eq!(diagnostic.score, 1.0);
}

#[test]
fn names_must_pair_exactly_and_unambiguously() {
    let ints = identity(RefType(0), 1, false);
    let ambiguous = identity(RefType(0), 2, false);
    for (a, b, missing_in) in [
        (&ints, &ambiguous, "recompiled"),
        (&ambiguous, &ints, "original"),
    ] {
        let report = compare_projects(a, b, CompareOptions::default());
        assert_eq!(report.results[NAME].status, "missing");
        assert_eq!(single(a, b, None).missing_in.as_deref(), Some(missing_in));
    }
    for name in [
        "$fixture.identity",
        "identity",
        "$Fixture.ident",
        "$Fixture.alias",
    ] {
        let result = single(&ints, &ints, Some(name));
        assert_eq!(result.verdict, verdict::MISSING);
        assert_eq!(result.missing_in.as_deref(), Some("recompiled"));
    }
}
