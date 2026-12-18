#!/usr/bin/env python3
"""Dump crashlink.equivalence.signature digests for functions of a .hl/.dat file.

Usage:
    uv run python dump_signatures.py <bytecode-file> [--max N] [--all] [--out FILE]

Prints one line per function:
    <findex> <digest|NONE> [<reason>]

findex is the function's public findex (what hlbc's `RefFun.0` holds).
"""

import argparse
import os
import sys
from pathlib import Path

# crashlink repo root (contains the `crashlink` package). Override with
# CRASHLINK_REPO if the checkout lives elsewhere.
_crashlink = Path(
    os.environ.get("CRASHLINK_REPO", "/home/nerd/code/crashlink")
).resolve()
sys.path.insert(0, str(_crashlink))

from crashlink.core import Bytecode  # noqa: E402
from crashlink.equivalence import signature  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--max", type=int, default=0, help="max functions to sign (0 = all)")
    ap.add_argument("--all", action="store_true", help="sign every function (slow on hlboot)")
    ap.add_argument("--out", help="write TSV to file instead of stdout")
    ap.add_argument("--strict", type=int, default=1)
    ap.add_argument("--ignore-positions", type=int, default=1)
    args = ap.parse_args()

    code = Bytecode.from_path(args.path, init_globals=False)
    funcs = list(code.functions)
    if not args.all and args.max == 0:
        # deterministic sample: every ceil(len/64)-th function, capped at 64
        step = max(1, len(funcs) // 64)
        funcs = funcs[::step][:64]
    elif args.max:
        funcs = funcs[: args.max]

    out = open(args.out, "w") if args.out else sys.stdout
    for f in funcs:
        s = signature(
            code,
            f,
            strict=bool(args.strict),
            ignore_positions=bool(args.ignore_positions),
        )
        if s.digest:
            out.write(f"{f.findex.value}\t{s.digest}\n")
        else:
            reason = (s.reason or "?").replace("\t", " ").replace("\n", " ")
            out.write(f"{f.findex.value}\tNONE\t{reason}\n")
    if args.out:
        out.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
