"""Dict elimination fixture driver (Route E): the converted list forms in dict_ok1_model must generate SUCCESSFULLY with a zero DICT-CONSTRUCT census.

Run: dict_ok1.py [workdir]
Exit status 0 = the fixture behaved as designed.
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
    work = sys.argv[1] if len(sys.argv) > 1 else "/tmp/dict_ok1"
    os.makedirs(work, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = HERE + ":" + env.get("PYTHONPATH", "")
    rep_path = os.path.join(work, "report.txt")
    g = subprocess.run(
        [sys.executable, GEN, "--module", "dict_ok1_model",
         "--class", "DictOk1CL",
         "--out", os.path.join(work, "engine.codon"),
         "--fields", os.path.join(work, "fields.json"),
         "--report", rep_path,
         "--map", os.path.join(work, "map.json")],
        capture_output=True, text=True, env=env, cwd=work)
    rep = open(rep_path).read() if os.path.exists(rep_path) else ""
    check("generation succeeded", g.returncode, 0)
    check("census is zero",
          "DICT-CONSTRUCT CENSUS for DictOk1CL: 0 flagged"
          in g.stderr, True)
    if FAILS:
        print(rep[:3000])
        print(g.stdout[-1000:], g.stderr[-1000:])
        return 1
    print("dict_ok1: fixture OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
