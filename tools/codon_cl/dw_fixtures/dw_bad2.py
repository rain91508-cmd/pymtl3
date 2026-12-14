"""Negative fixture 2: a declared-wide leaf at a position the
export grammar cannot carry (a Dict value). The port must
surface as a named generation problem (the export audit's
declared-wide ERROR) - never the BT-4f silent skip."""
import os
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Dict

from pymtl3 import CalleeIfcCL, Component

from dw_model import Int


@dataclass
class DictResp:
    table: Dict[str, Int[512]] = field(default_factory=dict)


class Bad2CL(Component):
    def construct(s):
        s._state = 0

        def _deliver(resp):
            s._state = len(resp.table)

        s.deliver = CalleeIfcCL(method=_deliver, rdy=lambda: True)


def main():
    work = sys.argv[1] if len(sys.argv) > 1 else "/tmp/dw_bad2"
    os.makedirs(work, exist_ok=True)
    here = os.path.dirname(os.path.abspath(__file__))
    g = subprocess.run(
        [sys.executable,
         os.path.expanduser(
             "~/gem5/pymtl3_submodule/tools/codon_cl/"
             "gen_engine.py"),
         "--module", "dw_bad2", "--class", "Bad2CL",
         "--out", os.path.join(work, "e.codon"),
         "--fields", os.path.join(work, "f.json"),
         "--report", os.path.join(work, "r.txt"),
         "--map", os.path.join(work, "m.json")],
        capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": here}, cwd=work)
    report = ""
    rp = os.path.join(work, "r.txt")
    if os.path.exists(rp):
        report = open(rp).read()
    named = "declared-wide" in report or "declared-wide" in (
        g.stdout + g.stderr)
    refused = g.returncode != 0
    ok = refused and named
    print(f"  {'PASS' if ok else 'FAIL'} wide leaf on internal "
          f"port is a named problem: refused={refused} "
          f"named={named}")
    if not ok:
        print("--- report ---")
        print(report[:2000])
        print("--- stdout/stderr tail ---")
        print((g.stdout + g.stderr)[-1000:])
    print(f"dw_bad2: {0 if ok else 1} failure(s)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
