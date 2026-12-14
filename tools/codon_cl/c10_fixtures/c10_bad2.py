"""C10 negative fixture driver (mask arm): a plain-int
(1 << 128) - 1 mask must make generation REFUSE with a
C10 mask ERROR in the report - never an elision to
all-ones (which would drop the bits above 64 that the
Python mask preserves).

Run: c10_bad2.py [workdir]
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
    work = sys.argv[1] if len(sys.argv) > 1 else "/tmp/c10_bad2"
    os.makedirs(work, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = HERE + ":" + env.get("PYTHONPATH", "")
    rep_path = os.path.join(work, "report.txt")
    subprocess.run(
        [sys.executable, GEN, "--module", "c10_bad2_model",
         "--class", "Bad2CL",
         "--out", os.path.join(work, "engine.codon"),
         "--fields", os.path.join(work, "fields.json"),
         "--report", rep_path,
         "--map", os.path.join(work, "map.json")],
        capture_output=True, text=True, env=env, cwd=work)
    rep = open(rep_path).read()
    check("generation refused (problems present)",
          "0 problem(s)" in rep, False)
    check("refusal names the C10 mask context",
          "C10 mask" in rep, True)
    print(f"c10_bad2: {len(FAILS)} failure(s)")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
