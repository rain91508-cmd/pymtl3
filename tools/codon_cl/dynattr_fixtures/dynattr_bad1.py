"""SM negative fixture driver (Arm T): the in-body getattr
in dynattr_bad1_model - resolvable before the elimination -
must now make generation REFUSE with OUT_OF_DIALECT naming
the getattr call, never a silent resolved rewrite.

Run: dynattr_bad1.py [workdir]
Exit status 0 = the refusal happened as designed.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
GEN = os.path.expanduser(
    "~/gem5/pymtl3_submodule/tools/codon_cl/gen_engine.py")
FAILS = []


def check(name, got, want):
    ok = got == want
    print(f"  {'PASS' if ok else 'FAIL'} {name}: got {got!r} "
          f"want {want!r}")
    if not ok:
        FAILS.append(name)


def main():
    work = sys.argv[1] if len(sys.argv) > 1 else "/tmp/dynattr_bad1"
    os.makedirs(work, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = HERE + ":" + env.get("PYTHONPATH", "")
    rep_path = os.path.join(work, "report.txt")
    g = subprocess.run(
        [sys.executable, GEN, "--module", "dynattr_bad1_model",
         "--class", "DynBadCL",
         "--out", os.path.join(work, "engine.codon"),
         "--fields", os.path.join(work, "fields.json"),
         "--report", rep_path,
         "--map", os.path.join(work, "map.json")],
        capture_output=True, text=True, env=env, cwd=work)
    rep = open(rep_path).read()
    check("generation refused (problems present)",
          "0 problem(s)" in rep, False)
    check("refusal is OUT_OF_DIALECT", "OUT_OF_DIALECT" in rep, True)
    check("refusal names getattr", "getattr" in rep, True)
    check("generator exit code is the refusal code",
          g.returncode, 2)
    if FAILS:
        print(rep[:3000])
        print(g.stdout[-1000:], g.stderr[-1000:])
    print(f"dynattr_bad1: {len(FAILS)} failure(s)")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
