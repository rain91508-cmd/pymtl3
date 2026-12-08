#!/bin/bash
# run_all.sh - the M4 regression entry point for the codon_cl
# equivalence checker (EQUIV_PLAN.md): runs the M1, M2, M3 and M5
# suites in order, then the SVA suite (run_sva.sh), and reports
# one verdict. Every leg inside the
# suites checks its expected verdict itself (correct pairs must
# prove, exit 0; broken fixtures must produce a replayed
# counterexample, exit 3 - a broken fixture going UNSAT fails
# its suite), so this wrapper only has to aggregate suite exit
# codes. All suites run even if an early one fails.
#
# Usage: ./run_all.sh [--quick]
#   --quick   keep every differential gate and every broken-
#             fixture control, but run the two long proof legs
#             at reduced depth (symbolic-op proof at L=2, the
#             inductive grid at qlen=2 only): ~3.5 min, not ~7.
#             The SVA suite follows the same convention: its
#             inductive grid legs run at qlen=2 only.
#
# Dependency resolution - first hit wins, every choice is
# printed before the run, and each can be forced by setting
# the variable in the environment:
#   PY       python with pymtl3:
#            $PY -> ~/gem5/venv/bin/python -> python3
#   PYMTL3   pymtl3 repo root:
#            $PYMTL3 -> derived from this script's location
#            (tools/codon_cl/equiv) -> ~/gem5/pymtl3_submodule
#   O3       o3 pymtl3 root (M3's block tests):
#            $O3 -> ~/gem5/src/cpu/pyo3/pymtl3
#   Z3PATH   directory holding the z3 module: unneeded when
#            $PY imports z3 itself; else $Z3PATH -> the whss5
#            overlay /Local/chenpeng/codon-ir-test/z3deps; if
#            neither works the run stops with instructions
#   CLANG    clang-like compiler for the reference IR:
#            $CLANG -> clang on PATH -> ziglang via the whss5
#            cvenv python
set -u
cd "$(dirname "$0")"
HERE=$PWD

QUICK=${QUICK:-}
if [ "${1:-}" = "--quick" ]; then QUICK=1; fi
export QUICK

fail() { echo "run_all: PREFLIGHT FAIL: $*" >&2; exit 2; }

# --- PY ------------------------------------------------------
if [ -z "${PY:-}" ]; then
  if [ -x "$HOME/gem5/venv/bin/python" ]; then
    PY=$HOME/gem5/venv/bin/python; py_src="gem5 venv"
  else
    PY=$(command -v python3) || fail "no python3 on PATH; set PY"
    py_src="PATH"
  fi
else py_src="env"; fi
"$PY" -c 'import pymtl3' 2>/dev/null \
  || fail "PY=$PY cannot import pymtl3; set PY to a python that can"

# --- PYMTL3 --------------------------------------------------
if [ -z "${PYMTL3:-}" ]; then
  cand=$(cd "$HERE/../../.." && pwd)
  if [ -f "$cand/tools/codon_cl/gen_engine.py" ]; then
    PYMTL3=$cand; pymtl3_src="script location"
  elif [ -d "$HOME/gem5/pymtl3_submodule" ]; then
    PYMTL3=$HOME/gem5/pymtl3_submodule; pymtl3_src="gem5 default"
  else
    fail "cannot locate the pymtl3 repo; set PYMTL3"
  fi
else pymtl3_src="env"; fi

# --- O3 ------------------------------------------------------
if [ -z "${O3:-}" ]; then
  if [ -d "$HOME/gem5/src/cpu/pyo3/pymtl3" ]; then
    O3=$HOME/gem5/src/cpu/pyo3/pymtl3; o3_src="gem5 default"
  else
    fail "cannot locate the o3 pymtl3 root; set O3"
  fi
else o3_src="env"; fi
[ -d "$O3" ] || fail "O3=$O3 is not a directory"

# --- Z3PATH --------------------------------------------------
if [ -n "${Z3PATH:-}" ]; then
  z3_src="env"
elif "$PY" -c 'import z3' 2>/dev/null; then
  Z3PATH=$HERE; z3_src="z3 importable by PY (no overlay needed)"
elif [ -d /Local/chenpeng/codon-ir-test/z3deps ]; then
  Z3PATH=/Local/chenpeng/codon-ir-test/z3deps; z3_src="whss5 overlay"
else
  fail "z3 is not importable by PY=$PY and no overlay found; \
install z3-solver for that python or set Z3PATH"
fi

# --- CLANG ---------------------------------------------------
if [ -n "${CLANG:-}" ]; then
  clang_src="env"
elif command -v clang >/dev/null 2>&1; then
  CLANG=clang; clang_src="PATH"
elif [ -x /Local/chenpeng/codon-ir-test/cvenv/bin/python ]; then
  CLANG="/Local/chenpeng/codon-ir-test/cvenv/bin/python -m ziglang cc"
  clang_src="whss5 ziglang"
else
  fail "no clang on PATH and no ziglang fallback; set CLANG"
fi

export PY PYMTL3 O3 Z3PATH CLANG

echo "run_all: dependency resolution"
echo "  PY     = $PY ($py_src)"
echo "  PYMTL3 = $PYMTL3 ($pymtl3_src)"
echo "  O3     = $O3 ($o3_src)"
echo "  Z3PATH = $Z3PATH ($z3_src)"
echo "  CLANG  = $CLANG ($clang_src)"
[ -n "$QUICK" ] && echo "  MODE   = quick (reduced proof depth)"

# --- suites --------------------------------------------------
overall=0
summary=""
for m in 1 2 3 5; do
  t0=$SECONDS
  echo "================ M$m suite ================"
  if ./run_m$m.sh; then st=PASS; else st=FAIL; overall=1; fi
  summary="$summary M$m=$st($((SECONDS - t0))s)"
done

t0=$SECONDS
echo "================ SVA suite ================"
if ./run_sva.sh; then st=PASS; else st=FAIL; overall=1; fi
summary="$summary SVA=$st($((SECONDS - t0))s)"

echo "run_all:$summary -> $([ $overall -eq 0 ] && echo PASS || echo FAIL)"
exit $overall
