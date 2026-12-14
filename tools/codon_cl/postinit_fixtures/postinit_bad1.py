"""Post-init negative fixture driver (PI arm): the
InitVar form - __post_init__ taking arguments beyond
self - must make generation REFUSE with a post-init
wiring ERROR in the report, never a guessed wiring
or a silent skip.

Run: postinit_bad1.py [workdir]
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
    work = sys.argv[1] if len(sys.argv) > 1 else "/tmp/pi_bad1"
    os.makedirs(work, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = HERE + ":" + env.get("PYTHONPATH", "")
    rep_path = os.path.join(work, "report.txt")
    subprocess.run(
        [sys.executable, GEN, "--module", "postinit_bad1_model",
         "--class", "Bad1CL",
         "--out", os.path.join(work, "engine.codon"),
         "--fields", os.path.join(work, "fields.json"),
         "--report", rep_path,
         "--map", os.path.join(work, "map.json")],
        capture_output=True, text=True, env=env, cwd=work)
    rep = open(rep_path).read()
    check("generation refused (problems present)",
          "0 problem(s)" in rep, False)
    check("refusal names the post-init wiring context",
          "post-init wiring" in rep, True)
    check("refusal names __post_init__",
          "__post_init__" in rep, True)
    print(f"postinit_bad1: {len(FAILS)} failure(s)")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
