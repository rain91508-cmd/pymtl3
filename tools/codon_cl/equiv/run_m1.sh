#!/bin/bash
# run_m1.sh - the M1 end-to-end run of EQUIV_PLAN.md: generate the
# reference LLVM IR, run the differential gates (C7), prove the
# correct pair (must be UNSAT / exit 0), and show the broken fixture
# failing with a replayed counterexample (must be SAT / exit 3).
#
# Environment overrides:
#   PY       python with pymtl3        (default: ~/gem5/venv/bin/python)
#   PYMTL3   pymtl3 repo root          (default: ~/gem5/pymtl3_submodule)
#   Z3PATH   dir with the z3 module    (default: /Local/chenpeng/codon-ir-test/z3deps)
#   CLANG    clang-like compiler       (default: the ziglang cc on whss5;
#                                       any clang -O1 -emit-llvm works)
set -u
cd "$(dirname "$0")"
PY=${PY:-$HOME/gem5/venv/bin/python}
PYMTL3=${PYMTL3:-$HOME/gem5/pymtl3_submodule}
Z3PATH=${Z3PATH:-/Local/chenpeng/codon-ir-test/z3deps}
CLANG=${CLANG:-/Local/chenpeng/codon-ir-test/cvenv/bin/python -m ziglang cc}
export PYTHONPATH=$PYMTL3:$Z3PATH:.

echo "== generate reference LLVM IR =="
$CLANG -O1 -emit-llvm -S accum_ref.c -o accum_ref.ll || exit 1

echo "== differential gates =="
$PY test_differential.py || exit 1

echo "== correct pair (expect EQUIVALENT, exit 0) =="
$PY check_equiv.py
rc_good=$?

echo "== broken fixture (expect COUNTEREXAMPLE, exit 3) =="
$PY check_equiv.py --model-module accum_broken_cl \
    --model-class PulseAccumBrokenCL --model-dir . --replay
rc_bad=$?

echo "run_m1: good=$rc_good (want 0), broken=$rc_bad (want 3)"
[ "$rc_good" -eq 0 ] && [ "$rc_bad" -eq 3 ]
