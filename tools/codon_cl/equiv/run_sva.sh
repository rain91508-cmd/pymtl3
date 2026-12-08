#!/bin/bash
# run_sva.sh - the SVA program suite (pymtl3_sva_design.md,
# Stages 0-4): the property DSL for the codon_cl equiv flow,
# exercised end to end on StorageManagerCL. Legs:
#
#   test_sva_eval.py     the concrete evaluator over hand
#                        traces (every v1 operator, the
#                        disable-iff and pending discipline)
#   test_sva_sm.py       Stage 1: P1/P2 over the M3 corpus,
#                        harvest census validation, emission
#   test_sva_monitor.py  Stage 2: the TIR monitors against
#                        the concrete evaluator, per cycle
#   test_sva_proof.py    Stage 2: bounded proofs (directed +
#                        symbolic L=3), planted violations
#                        with replays, the Assume machinery
#   test_sva_inv.py      Stage 3: the generated monitor
#                        clauses on reachable states
#   test_sva_ind.py      Stage 3: P1/P2 and P3-under-A1
#                        proven for all lengths on the
#                        7-op x 5-qlen grid, with planted-
#                        violation controls
#   test_sva_stage4.py   Stage 4: contracts (context rule;
#                        the sm_boundary contract proven in
#                        all three layers, its Require shown
#                        load-bearing), probes (checker
#                        observations, layer stripping),
#                        fragment discipline, emission
#
# Every leg checks its own expected verdicts (proofs must be
# UNSAT, planted violations must be SAT and replay) and exits
# 0 on PASS; this script aggregates the exit codes.
#
# Environment overrides: as run_m3.sh (PY, PYMTL3, O3,
# Z3PATH), plus:
#   QUICK    if set (run_all.sh --quick): the two inductive
#            grid legs run at qlen=2 only; every other gate,
#            including all planted-violation controls and the
#            bounded proofs, runs in full
#
# Duration note: the full suite is dominated by the
# inductive grids (Stage 3 ~65 min, the Stage 4 contract
# grid ~15 min); the other legs take ~15 min together.
set -u
cd "$(dirname "$0")"
PY=${PY:-$HOME/gem5/venv/bin/python}
PYMTL3=${PYMTL3:-$HOME/gem5/pymtl3_submodule}
O3=${O3:-$HOME/gem5/src/cpu/pyo3/pymtl3}
Z3PATH=${Z3PATH:-/Local/chenpeng/codon-ir-test/z3deps}
export PYTHONPATH=$PYMTL3:$O3:$Z3PATH:.

qflag=""
[ -n "${QUICK:-}" ] && qflag="--quick"

echo "== evaluator gates (expect PASS, exit 0) =="
$PY test_sva_eval.py
rc_eval=$?

echo "== Stage 1 PoC gates (expect PASS, exit 0) =="
$PY test_sva_sm.py
rc_sm=$?

echo "== monitor differential gate (expect PASS, exit 0) =="
$PY test_sva_monitor.py
rc_mon=$?

echo "== bounded proof gates (expect PASS, exit 0) =="
$PY test_sva_proof.py
rc_proof=$?

echo "== monitor-clause reachable gate (expect PASS, exit 0) =="
$PY test_sva_inv.py
rc_inv=$?

echo "== inductive gates (expect PASS, exit 0) =="
$PY test_sva_ind.py $qflag
rc_ind=$?

echo "== Stage 4 gates (expect PASS, exit 0) =="
$PY test_sva_stage4.py $qflag
rc_s4=$?

echo "run_sva: eval=$rc_eval, sm=$rc_sm, monitor=$rc_mon, proof=$rc_proof, inv=$rc_inv, ind=$rc_ind, stage4=$rc_s4 (all want 0)"
[ "$rc_eval" -eq 0 ] && [ "$rc_sm" -eq 0 ] && [ "$rc_mon" -eq 0 ] && [ "$rc_proof" -eq 0 ] && [ "$rc_inv" -eq 0 ] && [ "$rc_ind" -eq 0 ] && [ "$rc_s4" -eq 0 ]
