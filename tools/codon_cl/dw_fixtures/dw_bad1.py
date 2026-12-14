"""Negative fixture 1: declared widths that cannot be
honored must fail loudly, in two distinct ways.

Case A (this module's import): the width expression names
something the defining module does not bind. Python itself
evaluates the annotation subscript at class creation, so
the failure is a NameError at import - the width never
reaches the translator in a dishonored form.

Case B (dw_bad1b): the expression evaluates, but not to a
positive int. The translator's fold must raise
DeclaredWidthError and generation must fail with it named.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    fails = 0
    # Case A: importing dw_bad1_model must raise NameError.
    p = subprocess.run(
        [sys.executable, "-c", "import dw_bad1_model"],
        capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": HERE})
    ok = p.returncode != 0 and "NameError" in p.stderr \
        and "NoSuchParam" in p.stderr
    print(f"  {'PASS' if ok else 'FAIL'} case A NameError at "
          f"import: rc={p.returncode}")
    fails += 0 if ok else 1
    # Case B: generation of dw_bad1b must fail, naming
    # DeclaredWidthError.
    work = sys.argv[1] if len(sys.argv) > 1 else "/tmp/dw_bad1"
    os.makedirs(work, exist_ok=True)
    g = subprocess.run(
        [sys.executable,
         os.path.expanduser(
             "~/gem5/pymtl3_submodule/tools/codon_cl/"
             "gen_engine.py"),
         "--module", "dw_bad1b", "--class", "Bad1bCL",
         "--out", os.path.join(work, "e.codon"),
         "--fields", os.path.join(work, "f.json"),
         "--report", os.path.join(work, "r.txt"),
         "--map", os.path.join(work, "m.json")],
        capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": HERE}, cwd=work)
    blob = g.stdout + g.stderr
    ok = g.returncode != 0 and "DeclaredWidthError" in blob
    print(f"  {'PASS' if ok else 'FAIL'} case B "
          f"DeclaredWidthError at generation: rc={g.returncode}")
    if not ok:
        print(blob[-1500:])
    fails += 0 if ok else 1
    print(f"dw_bad1: {fails} failure(s)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
