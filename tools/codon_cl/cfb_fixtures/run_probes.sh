#!/bin/bash
# CFB probe runner (checked-in fixtures for the cfg bundle
# program, B-0): generate one engine per root, report problems.
# The probes are the §1 feasibility evidence of
# cfgbundle_pricing.md: BundleMidReplaceCL and SMCL are EXPECTED
# to generate clean and fail their builds (the replace trap and
# the callable-field trap) - this runner only generates, and the
# recorded outcomes are in the pricing.
# Usage: run_probes.sh <mod:Class> [<mod:Class> ...]
set -u
H=$HOME
FIX=$H/gem5/pymtl3_submodule/tools/codon_cl/cfb_fixtures
GEN=$H/gem5/pymtl3_submodule/tools/codon_cl/gen_engine.py
PY=$H/gem5/venv/bin/python
export PYTHONPATH=$FIX:$H/gem5/pymtl3_submodule:$H/gem5/src/cpu/pyo3/pymtl3
cd /tmp
for spec in "$@"; do
  mod=${spec%%:*}; cls=${spec##*:}
  d=/tmp/cfb_fixtures_out/${mod}__${cls}
  mkdir -p "$d"
  timeout 600 $PY $GEN --module "$mod" --class "$cls" \
    --out "$d/engine.codon" --fields "$d/fields.json" \
    --report "$d/report.txt" --map "$d/map.json" > "$d/gen.log" 2>&1
  rc=$?
  probs=$(grep -o '[0-9]* problem(s)' "$d/report.txt" 2>/dev/null | head -1)
  echo "== $cls rc=$rc ${probs:-NO-REPORT}"
done
