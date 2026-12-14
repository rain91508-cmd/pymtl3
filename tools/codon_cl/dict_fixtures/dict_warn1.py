"""Dict elimination fixture driver (Route E): the module-constant table and the construct dict state in dict_warn1_model must generate SUCCESSFULLY with both forms on the DICT-CONSTRUCT census.

Run: dict_warn1.py [workdir]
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
    work = sys.argv[1] if len(sys.argv) > 1 else "/tmp/dict_warn1"
    os.makedirs(work, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = HERE + ":" + env.get("PYTHONPATH", "")
    rep_path = os.path.join(work, "report.txt")
    g = subprocess.run(
        [sys.executable, GEN, "--module", "dict_warn1_model",
         "--class", "DictWarn1CL",
         "--out", os.path.join(work, "engine.codon"),
         "--fields", os.path.join(work, "fields.json"),
         "--report", rep_path,
         "--map", os.path.join(work, "map.json")],
        capture_output=True, text=True, env=env, cwd=work)
    rep = open(rep_path).read() if os.path.exists(rep_path) else ""
    check("generation succeeded", g.returncode, 0)
    check("census ran", "DICT-CONSTRUCT CENSUS" in g.stderr, True)
    check("module table censused",
          "module-constant dict table _TABLE" in g.stderr, True)
    check("construct dict state censused",
          "dict-typed state field _state_map" in g.stderr, True)
    if FAILS:
        print(rep[:3000])
        print(g.stdout[-1000:], g.stderr[-1000:])
        return 1
    print("dict_warn1: fixture OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
