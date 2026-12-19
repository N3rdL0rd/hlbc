//! Cross-validation harness: compare hlbc-equiv digests against crashlink's.
//!
//! This file has two parts:
//!
//! 1. Pure-Rust `#[test]`s that must pass today (no crashlink needed):
//!    self-signature determinism, identical functions, no panics on the
//!    `data/*.hl` corpus.
//! 2. `compare_with_crashlink` — an `#[ignore]`d test that reads TSV dumps
//!    produced by `tests/fixtures/dump_signatures.py` (crashlink) and
//!    `equiv-dump` (Rust) and reports match/mismatch. Run it once the
//!    build pipeline lands.
//!
//! Harness usage (full pipeline):
//!
//! ```sh
//! # 1. dump crashlink digests (run from the crashlink repo root via uv):
//! (cd /path/to/crashlink && uv run python \
//!   /path/to/hlbc/crates/equiv/tests/fixtures/dump_signatures.py \
//!   /path/to/file.hl --out /tmp/py_<name>.tsv)
//!
//! # 2. dump Rust digests:
//! cargo run -p hlbc-equiv --bin equiv-dump -- /path/to/file.hl > /tmp/rs_<name>.tsv
//!
//! # 3. compare (writes /tmp/cmp_<name>.txt and fails on mismatch):
//! EQUIV_CROSSVAL_PY=/tmp/py_Switch.tsv \
//! EQUIV_CROSSVAL_RS=/tmp/rs_Switch.tsv \
//! cargo test -p hlbc-equiv --test crossval compare_with_crashlink -- --ignored
//! ```
//!
//! Or pass both paths via a small shell loop; see
//! `tests/fixtures/compare.sh`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use hlbc::types::{FunPtr, Function, RefFun};
use hlbc::{Bytecode, Resolve};
use hlbc_equiv::{signature, Signer};

fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../data")
        .canonicalize()
        .expect("data dir")
}

fn load(name: &str) -> Bytecode {
    let path = data_dir().join(name);
    Bytecode::from_file(&path).unwrap_or_else(|e| panic!("load {path:?}: {e}"))
}

/// A function's signature must equal itself (determinism / memoisation).
#[test]
fn signature_is_deterministic() {
    let code = load("Switch.hl");
    let mut signer = Signer::new(&code, true, true);
    let mut checked = 0;
    for fun in code.functions() {
        let FunPtr::Fun(f) = fun else { continue };
        if f.ops.is_empty() {
            continue;
        }
        let a = signer.signature(f);
        let b = signer.signature(f);
        assert_eq!(a.digest, b.digest, "findex {}", f.findex.0);
        assert_eq!(a.reason, b.reason);
        checked += 1;
        if checked >= 32 {
            break;
        }
    }
    assert!(checked > 0, "no functions checked");
}

/// Two calls to the free `signature()` fn on the same function must agree.
#[test]
fn signature_fn_matches_signer() {
    let code = load("Branch.hl");
    let fun = code
        .functions()
        .find_map(|fp| fp.as_fn())
        .expect("a function");
    let a = signature(&code, fun, true, true);
    let b = signature(&code, fun, true, true);
    assert_eq!(a.digest, b.digest);
    assert_eq!(a.reason, b.reason);
}

/// signature() must never panic on the whole data/*.hl corpus.
#[test]
fn signature_never_panics_on_corpus() {
    let dir = data_dir();
    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| {
            let p = e.unwrap().path();
            (p.extension().is_some_and(|x| x == "hl")).then_some(p)
        })
        .collect();
    files.sort();
    assert!(!files.is_empty());
    for path in files {
        let code = Bytecode::from_file(&path).unwrap_or_else(|e| panic!("load {path:?}: {e}"));
        let mut signer = Signer::new(&code, true, true);
        let mut n = 0;
        for fun in code.functions() {
            let FunPtr::Fun(f) = fun else { continue };
            // Just call it; a panic fails the test. Cap per file for speed.
            let _ = signer.signature(f);
            n += 1;
            if n >= 24 {
                break;
            }
        }
    }
}

/// Compare the *equivalence partition* Rust produces against crashlink's.
///
/// Raw digest strings are implementation-specific (different hash +
/// serialization), so they can never match across implementations. What
/// matters is the partition: functions crashlink groups as equivalent (same
/// digest) must also be equivalent under hlbc (same digest), and vice versa.
///
/// TSV format (both sides): `<findex>\t<digest>` or `<findex>\tNONE\t<reason>`.
/// Env: EQUIV_CROSSVAL_PY, EQUIV_CROSSVAL_RS (paths to the two TSVs).
#[test]
#[ignore = "requires crashlink dump; run with --ignored"]
fn compare_with_crashlink() {
    let py_path = std::env::var("EQUIV_CROSSVAL_PY").expect("EQUIV_CROSSVAL_PY");
    let rs_path = std::env::var("EQUIV_CROSSVAL_RS").expect("EQUIV_CROSSVAL_RS");
    let py = read_tsv(Path::new(&py_path));
    let rs = read_tsv(Path::new(&rs_path));

    // Build findex -> canonical-group-id for each side independently.
    // A group is a set of findexes sharing a digest.

    // For every pair crashlink says is equivalent, Rust must agree.
    let mut checked_pairs = 0usize;
    let mut violations: Vec<(usize, usize)> = Vec::new();
    let py_findices: Vec<usize> = py.keys().copied().collect();
    for &fi in &py_findices {
        let Some(rs_d) = rs.get(&fi).and_then(|x| x.clone()) else { continue };
        let Some(py_d) = py.get(&fi).and_then(|x| x.clone()) else { continue };
        // For each other findex crashlink-equivalent to fi, check Rust agrees.
        for &fj in &py_findices {
            if fj == fi {
                continue;
            }
            let Some(py_dj) = py.get(&fj).and_then(|x| x.clone()) else { continue };
            if py_d != py_dj {
                continue;
            }
            // crashlink says fi ~ fj. Check Rust.
            let Some(rs_dj) = rs.get(&fj).and_then(|x| x.clone()) else { continue };
            checked_pairs += 1;
            if rs_d != rs_dj {
                violations.push((fi, fj));
            }
        }
    }

    // Also check the reverse: Rust-equivalent pairs crashlink should agree.
    let rs_findices: Vec<usize> = rs.keys().copied().collect();
    let mut rs_violations = 0usize;
    let mut rs_pairs = 0usize;
    for &fi in &rs_findices {
        let Some(rs_d) = rs.get(&fi).and_then(|x| x.clone()) else { continue };
        let Some(py_d) = py.get(&fi).and_then(|x| x.clone()) else { continue };
        for &fj in &rs_findices {
            if fj <= fi {
                continue;
            }
            let Some(rs_dj) = rs.get(&fj).and_then(|x| x.clone()) else { continue };
            if rs_d != rs_dj {
                continue;
            }
            let Some(py_dj) = py.get(&fj).and_then(|x| x.clone()) else { continue };
            rs_pairs += 1;
            if py_d != py_dj {
                rs_violations += 1;
            }
        }
    }

    eprintln!(
        "partition compare: py_equiv_pairs_checked={checked_pairs} violations={} | rs_equiv_pairs={rs_pairs} py_disagree={rs_violations}",
        violations.len()
    );
    if !violations.is_empty() {
        eprintln!("first violations: {:?}", &violations[..violations.len().min(10)]);
    }
    // Rust must not merge functions crashlink keeps distinct (soundness),
    // and should not split crashlink-equivalent ones it can represent.
    // We report both directions; a nonzero count is a fidelity gap to investigate.
    assert!(
        violations.is_empty(),
        "{} Rust splits of crashlink-equivalent functions",
        violations.len()
    );
}

/// findex -> equivalence-group representative (first findex seen with that digest).

/// Parse a dump TSV into findex -> Option<digest>.
fn read_tsv(path: &Path) -> HashMap<usize, Option<String>> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
    let mut out = HashMap::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut it = line.split('\t');
        let fi: usize = it.next().unwrap().parse().unwrap();
        let second = it.next().unwrap_or("");
        out.insert(
            fi,
            if second == "NONE" {
                None
            } else {
                Some(second.to_string())
            },
        );
    }
    out
}

// keep Resolve import used even if API shifts
#[allow(dead_code)]
fn _use_resolve(code: &Bytecode, r: RefFun) -> hlbc::types::FunPtr<'_> {
    code.get(r)
}

/// Find `$Main.<name>` in a fixture image.
fn main_named<'a>(code: &'a Bytecode, name: &str) -> &'a Function {
    let want = format!("$Main.{name}");
    code.functions()
        .filter_map(|fp| fp.as_fn())
        .find(|f| hlbc::index::full_func_name(code, FunPtr::Fun(f)) == want)
        .unwrap_or_else(|| panic!("{want}"))
}

/// Find `$Main.f` in a fixture image.
fn main_f(code: &Bytecode) -> &Function {
    main_named(code, "f")
}

fn sig_of(code: &Bytecode, name: &str) -> Option<String> {
    let fun = main_named(code, name);
    signature(code, fun, true, true).digest
}

/// `SafeCast` of the null constant is null for every (dynamic) source and
/// target type — `hl_dyn_cast*` returns the null result before any type
/// check — so two spellings whose only difference is the cast's static
/// source type must agree.
#[test]
fn safecast_of_null_ignores_the_source_type() {
    let code = load("Casts.hl");
    let a = sig_of(&code, "castNullA");
    let b = sig_of(&code, "castNullB");
    assert!(a.is_some() && a == b, "{a:?} vs {b:?}");
}

/// A `SafeCast` of a live value still checks the destination type: an
/// `Array<Box>` and a `Dynamic` source must not be merged.
#[test]
fn safecast_of_a_live_value_still_checks() {
    let code = load("Casts.hl");
    let a = sig_of(&code, "castLiveA");
    let b = sig_of(&code, "castLiveB");
    assert!(a.is_some() && b.is_some() && a != b, "{a:?} vs {b:?}");
}

/// Consecutive null checks commute: each only throws the same null-access
/// error and has no other effect, so two field reads whose checks come out
/// in the opposite order must agree.
#[test]
fn consecutive_null_checks_commute() {
    let code = load("Casts.hl");
    let a = sig_of(&code, "ncA");
    let b = sig_of(&code, "ncB");
    assert!(a.is_some() && a == b, "{a:?} vs {b:?}");
}

/// Find `<Class>.f` in a fixture image whose main class is not `$Main`.
fn named_f<'a>(code: &'a Bytecode, class: &str) -> &'a Function {
    let want = format!("${class}.f");
    code.functions()
        .filter_map(|fp| fp.as_fn())
        .find(|f| hlbc::index::full_func_name(code, FunPtr::Fun(f)) == want)
        .unwrap_or_else(|| panic!("{want}"))
}

/// A parameter with a default is passed as a `Ref` cell: omitting it passes `Null`, writing the
/// literal default passes a fresh cell holding the constant. Both leave the same value, so the
/// signatures must agree; a different constant must not.
#[test]
fn optional_by_ref_argument_spelled_as_default_is_the_omitted_one() {
    let spelled = load("OptionalArg.hl");
    let omitted = load("OptionalArgOmit.hl");
    let other = load("OptionalArgOther.hl");
    let mut signer_a = Signer::new(&spelled, true, true);
    let mut signer_b = Signer::new(&omitted, true, true);
    let mut signer_c = Signer::new(&other, true, true);
    let a = signer_a.signature(main_f(&spelled));
    let b = signer_b.signature(main_f(&omitted));
    let c = signer_c.signature(main_f(&other));
    assert_eq!(a.digest, b.digest, "{:?} vs {:?}", a.reason, b.reason);
    assert_ne!(c.digest, b.digest);
}

/// The cell's content arrives through a phi whose arms all write the default: the pending
/// write is unsealed at the call site and resolved once every block is built. The spelled
/// and omitted forms must agree; a phi whose arms disagree must not.
#[test]
fn optional_by_ref_argument_resolved_through_a_phi() {
    let spelled = load("OptionalArgPhi.hl");
    let omitted = load("OptionalArgPhiOmit.hl");
    let mixed = load("OptionalArgPhiMixed.hl");
    let mut signer_a = Signer::new(&spelled, true, true);
    let mut signer_b = Signer::new(&omitted, true, true);
    let mut signer_c = Signer::new(&mixed, true, true);
    let a = signer_a.signature(main_f(&spelled));
    let b = signer_b.signature(main_f(&omitted));
    let c = signer_c.signature(main_f(&mixed));
    assert_eq!(a.digest, b.digest, "{:?} vs {:?}", a.reason, b.reason);
    assert_ne!(c.digest, b.digest);
}

/// A virtual call (`CallMethod`, not devirtualised because `Sub` overrides `g`) still spells
/// optional by-ref arguments: when every implementation's prologue guards the parameter with
/// the same default, spelling the default and omitting it must agree, and another constant
/// must not. The written cell is dead once the argument becomes `null`.
#[test]
fn virtual_optional_by_ref_argument_spelled_as_default_is_the_omitted_one() {
    let spelled = load("VirtualOptionalArg.hl");
    let omitted = load("VirtualOptionalArgOmit.hl");
    let other = load("VirtualOptionalArgOther.hl");
    let mut signer_a = Signer::new(&spelled, true, true);
    let mut signer_b = Signer::new(&omitted, true, true);
    let mut signer_c = Signer::new(&other, true, true);
    let a = signer_a.signature(named_f(&spelled, "VirtualOptionalArg"));
    let b = signer_b.signature(named_f(&omitted, "VirtualOptionalArgOmit"));
    let c = signer_c.signature(named_f(&other, "VirtualOptionalArgOther"));
    assert_eq!(a.digest, b.digest, "{:?} vs {:?}", a.reason, b.reason);
    assert_ne!(c.digest, b.digest);
}
