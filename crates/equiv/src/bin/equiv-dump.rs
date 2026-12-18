//! Dump hlbc_equiv::signature digests for functions of a .hl/.dat file.
//!
//! Rust counterpart of tests/fixtures/dump_signatures.py. Prints one line
//! per function to stdout:
//!
//!     <findex> <digest|NONE> [<reason>]
//!
//! Usage:
//!   cargo run -p hlbc-equiv --bin equiv-dump -- <bytecode> [--max N] [--all] [--strict 0|1] [--ignore-positions 0|1]

use std::process::ExitCode;

use hlbc::types::RefFun;
use hlbc::Bytecode;
use hlbc_equiv::signature;

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let path = match args.next() {
        Some(p) => p,
        None => {
            eprintln!("usage: equiv-dump <bytecode> [--max N] [--all] [--strict 0|1] [--ignore-positions 0|1]");
            return ExitCode::from(2);
        }
    };
    let mut max: usize = 0;
    let mut all = false;
    let mut strict = true;
    let mut ignore_positions = true;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--max" => max = args.next().and_then(|v| v.parse().ok()).unwrap_or(0),
            "--all" => all = true,
            "--strict" => strict = args.next().map(|v| v != "0").unwrap_or(true),
            "--ignore-positions" => {
                ignore_positions = args.next().map(|v| v != "0").unwrap_or(true)
            }
            other => {
                eprintln!("unknown arg: {other}");
                return ExitCode::from(2);
            }
        }
    }

    let code = match Bytecode::from_file(&path) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("failed to read {path}: {e}");
            return ExitCode::FAILURE;
        }
    };

    // Mirror dump_signatures.py sampling: without --all/--max, take every
    // ceil(n/64)-th function capped at 64.
    let mut findexes: Vec<usize> = (0..code.findex_max()).collect();
    if !all {
        if max == 0 {
            let step = (findexes.len() / 64).max(1);
            findexes = findexes.into_iter().step_by(step).take(64).collect();
        } else {
            findexes.truncate(max);
        }
    }

    let mut signer = hlbc_equiv::Signer::new(&code, strict, ignore_positions);
    let mut n_ok = 0usize;
    let mut n_none = 0usize;
    for fi in findexes {
        let rf = RefFun(fi);
        let Some(fun) = rf.as_fn(&code) else { continue };
        let sig = signer.signature(fun);
        match sig.digest {
            Some(d) => {
                n_ok += 1;
                println!("{fi}\t{d}");
            }
            None => {
                n_none += 1;
                let reason = sig.reason.unwrap_or_else(|| "?".into());
                let reason = reason.replace('\t', " ").replace('\n', " ");
                println!("{fi}\tNONE\t{reason}");
            }
        }
    }
    eprintln!("# ok={n_ok} none={n_none}");
    ExitCode::SUCCESS
}
