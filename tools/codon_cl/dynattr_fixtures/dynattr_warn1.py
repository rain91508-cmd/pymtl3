"""SM flagging fixture driver: generating DynWarnCL must
SUCCEED (0 problems - construct-time dynamic forms are
warnings, not refusals) while stderr carries exactly one
DYNAMIC-CONSTRUCT WARNING naming the planted site and a
DYNAMIC-CONSTRUCT CENSUS summary listing it - the flag list
is the future elimination queue.

Run: dynattr_warn1.py [workdir]
Exit status 0 = the flag fired as designed.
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
    work = sys.argv[1] if len(sys.argv) > 1 else "/tmp/dynattr_warn1"
    os.makedirs(work, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = HERE + ":" + env.get("PYTHONPATH", "")
    rep_path = os.path.join(work, "report.txt")
    g = subprocess.run(
        [sys.executable, GEN, "--module", "dynattr_warn1_model",
         "--class", "DynWarnCL",
         "--out", os.path.join(work, "engine.codon"),
         "--fields", os.path.join(work, "fields.json"),
         "--report", rep_path,
         "--map", os.path.join(work, "map.json")],
        capture_output=True, text=True, env=env, cwd=work)
    rep = open(rep_path).read()
    err = g.stderr
    check("generation clean (0 problems)", "0 problem(s)" in rep, True)
    check("generator exit code", g.returncode, 0)
    check("exactly one construct warning",
          err.count("DYNAMIC-CONSTRUCT WARNING:"), 1)
    check("warning names the form", "getattr() in construct() of "
          "DynWarnCL" in err, True)
    check("warning names the model file",
          "dynattr_warn1_model.py" in err, True)
    check("census summary present",
          "DYNAMIC-CONSTRUCT CENSUS for DynWarnCL: 1 flagged "
          "(1 unallowlisted, 0 allowlisted" in err, True)
    check("census lists the site", "census: " in err and
          "getattr() in construct() of DynWarnCL" in err, True)
    if FAILS:
        print(rep[:2000])
        print("STDERR:", err[-2000:])
    print(f"dynattr_warn1: {len(FAILS)} failure(s)")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
