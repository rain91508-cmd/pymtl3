"""Pattern-A retirement negative fixture driver: the direct
object.__setattr__ back-reference declaration in
backref_bad1_model must make generation REFUSE with
OUT_OF_DIALECT naming the pattern-A declaration - never a
silently supported wiring (the retired apparatus) and never
a silent drop. The DYNAMIC-CONSTRUCT census must list the
site as unallowlisted (the allowlist retired with the
apparatus).

Run: backref_bad1.py [workdir]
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
    work = sys.argv[1] if len(sys.argv) > 1 else "/tmp/backref_bad1"
    os.makedirs(work, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = HERE + ":" + env.get("PYTHONPATH", "")
    rep_path = os.path.join(work, "report.txt")
    g = subprocess.run(
        [sys.executable, GEN, "--module", "backref_bad1_model",
         "--class", "BackRefBad1CL",
         "--out", os.path.join(work, "engine.codon"),
         "--fields", os.path.join(work, "fields.json"),
         "--report", rep_path,
         "--map", os.path.join(work, "map.json")],
        capture_output=True, text=True, env=env, cwd=work)
    rep = open(rep_path).read()
    err = g.stderr
    check("generation refused (problems present)",
          "0 problem(s)" in rep, False)
    check("refusal is OUT_OF_DIALECT", "OUT_OF_DIALECT" in rep, True)
    check("refusal names the pattern-A declaration",
          "pattern-A back-reference declaration" in rep, True)
    check("refusal names the target member",
          "'_peer'" in rep, True)
    check("generator exit code is the refusal code",
          g.returncode, 2)
    check("exactly one construct warning",
          err.count("DYNAMIC-CONSTRUCT WARNING:"), 1)
    check("no allowlisted injection line",
          err.count("DYNAMIC-CONSTRUCT ALLOWLISTED:"), 0)
    check("census counts",
          "DYNAMIC-CONSTRUCT CENSUS for BackRefBad1CL: 1 flagged "
          "(1 unallowlisted)" in err, True)
    if FAILS:
        print(rep[:3000])
        print("STDERR:", err[-2000:])
    print(f"backref_bad1: {len(FAILS)} failure(s)")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
