"""C10ext fixture driver: the constant-bound name
container (cycle10_record.md section 4).

Generates + builds c10ext_model.ProbeCL and checks:

  1. generation reports 0 problems (the tracker's
     resolution lets the membership arm lower all four
     _mem_skip tests);
  2. the engine text carries NO verbatim `in _mem_skip`
     / `not in _mem_skip` test, and the == or-chain form
     is present (the tests were lowered, not emitted);
  3. the codon build succeeds;
  4. classify() agrees with the Python model over the
     full matrix: uop_type in {None} U {every member},
     squashed in {False, True}. The Python side is the
     model's own semantics - in Python the name IS the
     tuple, so any divergence is the lowering's.

Run: c10ext_fixture.py [workdir]
Exit status 0 = all checks pass.
"""
import ctypes
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
GEN = os.path.expanduser(
    "~/gem5/pymtl3_submodule/tools/codon_cl/gen_engine.py")
CODON = "/Local/chenpeng/codon-test/codon/bin/codon"
FAILS = []


def check(name, got, want):
    ok = got == want
    print(f"  {'PASS' if ok else 'FAIL'} {name}: got {got!r} "
          f"want {want!r}")
    if not ok:
        FAILS.append(name)


def main():
    work = sys.argv[1] if len(sys.argv) > 1 else "/tmp/c10ext_fixture"
    os.makedirs(work, exist_ok=True)
    eng = os.path.join(work, "engine.codon")
    fields = os.path.join(work, "fields.json")
    env = dict(os.environ)
    env["PYTHONPATH"] = HERE + ":" + env.get("PYTHONPATH", "")
    g = subprocess.run(
        [sys.executable, GEN, "--module", "c10ext_model",
         "--class", "ProbeCL", "--out", eng, "--fields", fields,
         "--report", os.path.join(work, "report.txt"),
         "--map", os.path.join(work, "map.json")],
        capture_output=True, text=True, env=env, cwd=work)
    rep = open(os.path.join(work, "report.txt")).read()
    check("generation 0 problems", "0 problem(s)" in rep, True)
    if g.returncode != 0 or "0 problem(s)" not in rep:
        print(rep[:3000])
        print(g.stdout[-1500:], g.stderr[-1500:])
        return 1
    txt = open(eng).read()
    check("no verbatim name-container test",
          "in _mem_skip" in txt, False)
    check("lowered == chain present", "uop_type ==" in txt, True)
    so = os.path.join(work, "engine.so")
    b = subprocess.run([CODON, "build", "-release", "-o", so, eng],
                       capture_output=True, text=True, cwd=work)
    check("codon build", b.returncode, 0)
    if b.returncode != 0:
        print(b.stdout[-2500:], b.stderr[-2500:])
        return 1

    # ---------- Python reference ----------
    sys.path.insert(0, HERE)
    from pymtl3 import DefaultPassGroup
    from c10ext_model import ProbeCL

    py = ProbeCL()
    py.apply(DefaultPassGroup())
    py.sim_reset()

    # ---------- compiled side ----------
    lib = ctypes.CDLL(so)
    I = ctypes.c_int64

    def sym(name, restype, argtypes):
        f = getattr(lib, name)
        f.restype = restype
        f.argtypes = argtypes
        return f

    eng_create = sym("eng_create", I, [])
    eng_reset = sym("eng_reset", None, [I])
    eng_load = sym("eng_load", None, [I, I, I])
    eng_classify = sym("eng_classify", I, [I])

    h = eng_create()
    eng_reset(h)

    # uop_code: -1 = None; 0..6 = the MemUopType values
    # (NONE, STA, STD, LDA, AMO, SC, FP).
    for code in (-1, 0, 1, 2, 3, 4, 5, 6):
        for squashed in (0, 1):
            eng_load(h, code, squashed)
            py.load(uop_code=code, squashed=bool(squashed))
            check(f"classify(code={code},squashed={squashed})",
                  eng_classify(h), py.classify())

    print(f"c10ext_fixture: {len(FAILS)} failure(s)")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
