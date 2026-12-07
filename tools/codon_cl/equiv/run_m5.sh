#!/bin/bash
# run_m5.sh - the FTQ pair run (FTQ Part 2): FTQCL against its
# abstract step-shaped C reference (ftq_ref.c), at the proof
# configuration cfg_ftq_entries=4, cfg_max_threads=1. Runs the
# two differential gates (reference vs simulator; extracted
# TIR vs simulator), proves the directed-sequence family with
# full same-cycle concurrency (ftq_check_seq.py, all payloads
# symbolic; must be UNSAT / exit 0 for every sequence), shows
# the planted-bug fixture failing with a replayed
# counterexample (ftq_broken_cl: the insert gate lost its
# same-cycle squash conjunct, F-07; must be SAT / exit 3 on
# squash_races), and runs the symbolic-op proof under the
# ruled transaction model (one primary op + an independent
# squash flag per cycle) at a regression-sized bound for the
# good model (exit 0) and the broken fixture (exit 3,
# replayed). The unbounded coupling invariant is a separately
# ruled step and is NOT part of this run.
#
# The -fno-vectorize/-fno-slp-vectorize/-fno-unroll-loops
# flags are load-bearing, as in run_m3.sh: plain -O1 lowers
# ftq_ref.c's clearing loops to llvm.memset (covered) and can
# vectorize the queue shifts into IR the restricted encoder
# does not cover.
#
# Environment overrides: as run_m3.sh (PY, PYMTL3, O3,
# Z3PATH, CLANG), plus:
#   QUICK    if set (run_all.sh --quick): the symbolic-op
#            proof runs at L=2; every gate and the
#            broken-fixture controls still run
#
# Duration note: the directed legs finish in minutes; the
# symbolic-op legs are the long pole at FTQ width (the
# merged-state tick over 113 fields makes each cycle past
# the first take tens of minutes; the full L=4 good-model
# leg is a multi-hour run). The directed family carries the
# depth (7-13 cycles, full concurrency); the symbolic legs
# carry op-choice exhaustiveness at short length.
set -u
cd "$(dirname "$0")"
PY=${PY:-$HOME/gem5/venv/bin/python}
PYMTL3=${PYMTL3:-$HOME/gem5/pymtl3_submodule}
O3=${O3:-$HOME/gem5/src/cpu/pyo3/pymtl3}
Z3PATH=${Z3PATH:-/Local/chenpeng/codon-ir-test/z3deps}
CLANG=${CLANG:-/Local/chenpeng/codon-ir-test/cvenv/bin/python -m ziglang cc}
export PYTHONPATH=$PYMTL3:$O3:$Z3PATH:.

echo "== generate reference LLVM IR =="
$CLANG -O1 -fno-vectorize -fno-slp-vectorize -fno-unroll-loops \
    -emit-llvm -S ftq_ref.c -o ftq_ref.ll || exit 1

echo "== differential gate: abstract reference vs simulator =="
$PY test_ftq_ref.py || exit 1

echo "== differential gate: TIR vs simulator (entries=4) =="
mkdir -p /Local/chenpeng/codon-ir-test/ftq-e4
FTQ_ENTRIES=4 $PY test_ftq_tir.py || exit 1

echo "== directed sequences (expect all EQUIVALENT, exit 0) =="
$PY ftq_check_seq.py
rc_good=$?

echo "== broken fixture (expect COUNTEREXAMPLE, exit 3) =="
$PY ftq_check_seq.py --model-module o3.ftq_broken_cl --replay
rc_bad=$?

sym_cycles=4
[ -n "${QUICK:-}" ] && sym_cycles=2
echo "== symbolic-op proof, good model, L=$sym_cycles (expect EQUIVALENT, exit 0) =="
$PY ftq_check_sym.py --cycles $sym_cycles
rc_sym=$?

echo "== symbolic-op proof, broken fixture, L=4 (expect COUNTEREXAMPLE, exit 3) =="
$PY ftq_check_sym.py --cycles 4 --model-module o3.ftq_broken_cl --replay
rc_sym_bad=$?

echo "run_m5: good=$rc_good (want 0), broken=$rc_bad (want 3), sym=$rc_sym (want 0), sym_broken=$rc_sym_bad (want 3)"
[ "$rc_good" -eq 0 ] && [ "$rc_bad" -eq 3 ] && [ "$rc_sym" -eq 0 ] && [ "$rc_sym_bad" -eq 3 ]
