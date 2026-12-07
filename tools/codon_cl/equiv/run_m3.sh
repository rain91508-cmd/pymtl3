#!/bin/bash
# run_m3.sh - the M3 end-to-end run of EQUIV_PLAN.md: StorageManagerCL
# against its abstract step-shaped C reference. Generates the
# reference LLVM IR, runs the two differential gates (reference vs
# simulator; TIR vs simulator), proves the fixed-sequence family
# (must be UNSAT / exit 0 for every sequence), shows the
# planted-bug fixture failing with a replayed counterexample
# (must be SAT / exit 3), and runs the symbolic-op proof
# (M3-2 (b)) at a regression-sized bound: L=3 for the good model
# (exit 0), L=2 for the broken fixture (exit 3, replayed). It
# finishes with the unbounded proof: the reachable-state
# invariant gate (test_sm_inv.py) and the inductive step
# (check_ind.py) as a 7-op x 5-qlen grid of cells, all UNSAT
# (exit 0), plus the alloc cell against the broken fixture as
# the negative control (exit 3). Bounded L>3 unrolling is
# superseded by the inductive proof.
#
# The -fno-vectorize/-fno-slp-vectorize/-fno-unroll-loops flags are
# load-bearing: plain -O1 vectorizes and unrolls sm_ref.c's
# next_ptr reconstruction loops into peeled remainder loops whose
# IR the restricted encoder does not cover.
#
# Environment overrides:
#   PY       python with pymtl3        (default: ~/gem5/venv/bin/python)
#   PYMTL3   pymtl3 repo root          (default: ~/gem5/pymtl3_submodule)
#   O3       o3 pymtl3 root            (default: ~/gem5/src/cpu/pyo3/pymtl3)
#   Z3PATH   dir with the z3 module    (default: /Local/chenpeng/codon-ir-test/z3deps)
#   CLANG    clang-like compiler       (default: the ziglang cc on whss5)
#   QUICK    if set (run_all.sh --quick): the symbolic-op proof
#            runs at L=2 and the inductive grid at qlen=2 only;
#            every gate and broken-fixture control still runs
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
    -emit-llvm -S sm_ref.c -o sm_ref.ll || exit 1

echo "== differential gate: abstract reference vs simulator =="
$PY test_sm_ref.py || exit 1

echo "== differential gate: TIR vs simulator =="
$PY test_sm_tir.py || exit 1

echo "== fixed sequences (expect all EQUIVALENT, exit 0) =="
$PY check_seq.py
rc_good=$?

echo "== broken fixture (expect COUNTEREXAMPLE, exit 3) =="
$PY check_seq.py --model-module sm_broken_cl --model-dir . --replay
rc_bad=$?

sym_cycles=3
[ -n "${QUICK:-}" ] && sym_cycles=2
echo "== symbolic-op proof, good model, L=$sym_cycles (expect EQUIVALENT, exit 0) =="
$PY check_sym.py --cycles $sym_cycles
rc_sym=$?

echo "== symbolic-op proof, broken fixture, L=2 (expect COUNTEREXAMPLE, exit 3) =="
$PY check_sym.py --cycles 2 --model-module sm_broken_cl --model-dir . --replay
rc_sym_bad=$?

echo "== invariant gate: coupling invariant on reachable states =="
$PY test_sm_inv.py
rc_inv=$?

qlens="0 1 2 3 4"
[ -n "${QUICK:-}" ] && qlens="2"
ncells=$((7 * $(echo $qlens | wc -w)))
echo "== inductive step: 7 ops x queue lengths [$qlens] (expect all PROVEN, exit 0) =="
ind_dir=$(mktemp -d)
for q in $qlens; do
  for op in idle alloc pop release write clear reset; do
    ( $PY check_ind.py --op "$op" --qlen "$q" \
        > "$ind_dir/$op.$q.log" 2>&1; echo $? > "$ind_dir/$op.$q.rc" ) &
  done
  wait
done
rc_ind=0
for f in "$ind_dir"/*.rc; do
  [ "$(cat "$f")" -eq 0 ] || rc_ind=1
done
echo "inductive cells: $(grep -l 'PROVEN FOR ALL LENGTHS' "$ind_dir"/*.log | wc -l)/$ncells proven (logs in $ind_dir)"

echo "== inductive negative control: broken fixture, alloc qlen=2 (expect COUNTEREXAMPLE, exit 3) =="
$PY check_ind.py --op alloc --qlen 2 --model-module sm_broken_cl --model-dir .
rc_ind_bad=$?

echo "run_m3: good=$rc_good (want 0), broken=$rc_bad (want 3), sym=$rc_sym (want 0), sym_broken=$rc_sym_bad (want 3), inv=$rc_inv (want 0), ind=$rc_ind (want 0), ind_broken=$rc_ind_bad (want 3)"
[ "$rc_good" -eq 0 ] && [ "$rc_bad" -eq 3 ] && [ "$rc_sym" -eq 0 ] && [ "$rc_sym_bad" -eq 3 ] && [ "$rc_inv" -eq 0 ] && [ "$rc_ind" -eq 0 ] && [ "$rc_ind_bad" -eq 3 ]
