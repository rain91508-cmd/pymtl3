"""Source-order wiring fixture driver (WIRING-ORDER arm).

Generates + builds wiring_model.WiringTopCL and checks,
against the Python model run of the same operations:

  1. generation reports 0 problems;
  2. engine text: in WiringTopCL._init_state, every
     loop-harvested binding (the owner's _px_wr_* and
     _px_wr2_* method lines) sits AFTER both child
     constructions (self.owner = OwnerCL() and
     self.sink = SinkCL()) - the negative control for
     the placeholder shape: no _px_ binding may precede
     the callee's construction line;
  3. the codon build succeeds;
  4. the compiled run: loop-wired writes (both loop
     shapes), the named-connect write, and the readback
     total through the named connect all match Python -
     the writes land in the constructed (ticking)
     sink's rows, not the __init__ placeholder's.

The translator under test is $WIRING_GEN when set,
else the in-tree gen_engine.py - the negative control
runs this same driver against the pre-fix translator
and must FAIL (check 2, and the compiled run faults
on the placeholder's empty rows).

Run: wiring_fixture.py [workdir]
Exit status 0 = all checks pass.
"""
import ctypes
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
GEN = os.environ.get(
    "WIRING_GEN",
    os.path.expanduser(
        "~/gem5/pymtl3_submodule/tools/codon_cl/gen_engine.py"))
CODON = "/Local/chenpeng/codon-test/codon/bin/codon"
FAILS = []


def check(name, got, want):
    ok = got == want
    print(f"  {'PASS' if ok else 'FAIL'} {name}: got {got!r} "
          f"want {want!r}")
    if not ok:
        FAILS.append(name)


def main():
    work = sys.argv[1] if len(sys.argv) > 1 else "/tmp/wiring_fixture"
    os.makedirs(work, exist_ok=True)
    eng = os.path.join(work, "engine.codon")
    fields = os.path.join(work, "fields.json")
    env = dict(os.environ)
    env["PYTHONPATH"] = HERE + ":" + env.get("PYTHONPATH", "")
    g = subprocess.run(
        [sys.executable, GEN, "--module", "wiring_model",
         "--class", "WiringTopCL", "--out", eng,
         "--fields", fields,
         "--report", os.path.join(work, "report.txt"),
         "--map", os.path.join(work, "map.json")],
        capture_output=True, text=True, env=env, cwd=work)
    rep = open(os.path.join(work, "report.txt")).read()
    check("generation 0 problems", "0 problem(s)" in rep, True)
    if g.returncode != 0 or "0 problem(s)" not in rep:
        print(rep[:3000])
        print(g.stdout[-1500:], g.stderr[-1500:])
        return 1
    lines = open(eng).read().splitlines()
    # WiringTopCL._init_state's extent.
    start = next(i for i, ln in enumerate(lines)
                 if ln.startswith("class WiringTopCL"))
    body = []
    for i in range(start, len(lines)):
        if i > start and lines[i].startswith("class "):
            break
        body.append(lines[i])

    def pos(pred):
        return next((i for i, ln in enumerate(body) if pred(ln)),
                    -1)

    p_owner = pos(lambda ln: "self.owner = OwnerCL()" in ln)
    p_sink = pos(lambda ln: "self.sink = SinkCL()" in ln)
    check("owner construction present", p_owner >= 0, True)
    check("callee construction present", p_sink >= 0, True)
    binds = [(i, ln) for i, ln in enumerate(body)
             if "_px_wr" in ln and ".method = " in ln
             and ".rdy.method" not in ln]
    check("loop-harvested bindings present", len(binds), 5)
    bad = [ln.strip() for i, ln in binds
           if i < p_owner or i < p_sink]
    check("all bindings after both constructions", bad, [])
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
    from wiring_model import WiringTopCL

    py = WiringTopCL()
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
    eng_fire = sym("eng_fire", I, [I, I, I])
    eng_fire2 = sym("eng_fire2", I, [I, I, I])
    eng_fire_named = sym("eng_fire_named", I, [I, I])
    eng_total = sym("eng_total", I, [I])

    h = eng_create()
    eng_reset(h)

    for k, v in ((0, 5), (1, 7), (2, -3), (0, 2)):
        check(f"fire({k},{v}) [loop 1]",
              eng_fire(h, k, v), py.fire(k, v))
    for k, v in ((0, 10), (1, 1)):
        check(f"fire2({k},{v}) [loop 2, getattr]",
              eng_fire2(h, k, v), py.fire2(k, v))
    check("fire_named(4) [named connect]",
          eng_fire_named(h, 4), py.fire_named(4))
    check("total [readback via named connect]",
          eng_total(h), py.total())

    print(f"wiring_fixture: {len(FAILS)} failure(s)")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
