"""SM flagging fixture driver: generating DynWarn2CL must
SUCCEED (0 problems) with ZERO unallowlisted construct
warnings and exactly ONE allowlisted back-reference
injection line naming _sb_ref, listed in the census.

Run: dynattr_warn2.py [workdir]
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
    work = sys.argv[1] if len(sys.argv) > 1 else "/tmp/dynattr_warn2"
    os.makedirs(work, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = HERE + ":" + env.get("PYTHONPATH", "")
    rep_path = os.path.join(work, "report.txt")
    g = subprocess.run(
        [sys.executable, GEN, "--module", "dynattr_warn2_model",
         "--class", "DynWarn2CL",
         "--out", os.path.join(work, "engine.codon"),
         "--fields", os.path.join(work, "fields.json"),
         "--report", rep_path,
         "--map", os.path.join(work, "map.json")],
        capture_output=True, text=True, env=env, cwd=work)
    rep = open(rep_path).read()
    err = g.stderr
    check("generation clean (0 problems)", "0 problem(s)" in rep, True)
    check("generator exit code", g.returncode, 0)
    check("zero unallowlisted warnings",
          err.count("DYNAMIC-CONSTRUCT WARNING:"), 0)
    check("exactly one allowlisted injection line",
          err.count("DYNAMIC-CONSTRUCT ALLOWLISTED:"), 1)
    check("allowlisted line names the member",
          "object.__setattr__(_sb_ref) in construct() of "
          "DynWarn2CL" in err, True)
    check("census counts",
          "DYNAMIC-CONSTRUCT CENSUS for DynWarn2CL: 1 flagged "
          "(0 unallowlisted, 1 allowlisted" in err, True)
    check("census lists the injection as allowlisted",
          "[allowlisted back-reference injection: _sb_ref]"
          in err, True)
    if FAILS:
        print(rep[:2000])
        print("STDERR:", err[-2000:])
    print(f"dynattr_warn2: {len(FAILS)} failure(s)")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
