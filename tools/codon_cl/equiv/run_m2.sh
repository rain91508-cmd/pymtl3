#!/bin/bash
# run_m2.sh - the M2 end-to-end run of EQUIV_PLAN.md: the SeqMulCL
# pair (valid/ready handshake, data-dependent latency, N=11).
# Generates the reference LLVM IR, runs the model TB and the
# differential gates, proves the correct pair (UNSAT / exit 0),
# and shows the broken fixture failing with a replayed
# counterexample (SAT / exit 3).
#
# Environment overrides: same as run_m1.sh.
set -u
cd "$(dirname "$0")"
PY=${PY:-$HOME/gem5/venv/bin/python}
PYMTL3=${PYMTL3:-$HOME/gem5/pymtl3_submodule}
Z3PATH=${Z3PATH:-/Local/chenpeng/codon-ir-test/z3deps}
CLANG=${CLANG:-/Local/chenpeng/codon-ir-test/cvenv/bin/python -m ziglang cc}
export PYTHONPATH=$PYMTL3:$Z3PATH:.

echo "== generate reference LLVM IR =="
$CLANG -O1 -emit-llvm -S mul_ref.c -o mul_ref.ll || exit 1

echo "== model testbench =="
$PY mul_tb.py || exit 1

echo "== differential gates =="
$PY test_mul.py || exit 1

echo "== correct pair (expect EQUIVALENT, exit 0) =="
$PY check_equiv.py --schema mul_pair.json
rc_good=$?

echo "== broken fixture (expect COUNTEREXAMPLE, exit 3) =="
$PY check_equiv.py --schema mul_pair.json \
    --model-module mul_broken_cl --model-class SeqMulBrokenCL \
    --model-dir . --replay
rc_bad=$?

echo "run_m2: good=$rc_good (want 0), broken=$rc_bad (want 3)"
[ "$rc_good" -eq 0 ] && [ "$rc_bad" -eq 3 ]
