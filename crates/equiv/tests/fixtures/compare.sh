#!/usr/bin/env bash
# Cross-validate hlbc-equiv digests against crashlink's on data/*.hl.
#
# Usage: bash crates/equiv/tests/fixtures/compare.sh [file.hl ...]
# Defaults to all data/*.hl. Requires:
#   - crashlink repo at ../crashlink (uv project) — adjust CRASHLINK below.
#   - hlbc-equiv build pipeline landed (signature() returning digests).
#
# Writes TSVs to /tmp/equiv_crossval/ and prints a summary per file.

set -u
CRASHLINK="${CRASHLINK:-/home/nerd/code/crashlink}"
DUMPER="$(cd "$(dirname "$0")" && pwd)/dump_signatures.py"
DATA="$(cd "$(dirname "$0")/../../../data" && pwd)"
OUT=/tmp/equiv_crossval
mkdir -p "$OUT"

if [ "$#" -gt 0 ]; then
    FILES=("$@")
else
    FILES=("$DATA"/*.hl)
fi

total_both=0; total_match=0; total_mismatch=0
for f in "${FILES[@]}"; do
    name=$(basename "$f" .hl)
    py="$OUT/py_$name.tsv"; rs="$OUT/rs_$name.tsv"
    echo "== $name"
    (cd "$CRASHLINK" && uv run python "$DUMPER" "$f" --out "$py") || { echo "  py dump failed"; continue; }
    cargo run -q -p hlbc-equiv --bin equiv-dump -- "$f" > "$rs" 2>"$OUT/err_$name.txt" \
        || { echo "  rs dump failed"; cat "$OUT/err_$name.txt"; continue; }
    EQUIV_CROSSVAL_PY="$py" EQUIV_CROSSVAL_RS="$rs" \
        cargo test -q -p hlbc-equiv --test crossval compare_with_crashlink -- --ignored \
        > "$OUT/cmp_$name.txt" 2>&1
    tail -2 "$OUT/cmp_$name.txt" | sed 's/^/  /'
done
echo "done; TSVs in $OUT"
