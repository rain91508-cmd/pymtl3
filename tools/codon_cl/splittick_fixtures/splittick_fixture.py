"""Split-tick fixture driver (T2 arm).

Generates + builds splittick_model.SplitTickCL and checks:

  1. generation reports 0 problems;
  2. the engine text carries the split at the seam:
     tick_ff_inst loops over SCHED_FF and SCHED_FLIP
     only, tick_update_inst over SCHED_UPDATE only,
     tick_inst over all three, SCHED_FLIP is non-empty,
     and the eng_tick_ff / eng_tick_update exports sit
     beside the standing eng_tick;
  3. the codon build succeeds;
  4. composition: a 6-cycle scripted run (injections
     between ticks) read at cycle boundaries agrees
     across the Python model, a compiled instance
     driven by the monolithic eng_tick, and a compiled
     instance driven by the split halves - and with
     the hand-derived boundary table;
  5. the seam position, on the split instance: after
     eng_tick_ff the ff phase has run and the update
     phase has not; a delivery injected at the seam is
     consumed by THIS cycle's update phase and by the
     NEXT tick's ff phase, and by no earlier consumer
     (cycle2133_pricing section 4, requirements
     (i)-(v));
  6. the shape guard: _split_tick_halves refuses a
     schedules dict missing a phase or carrying an
     extra one (SplitTickShape), and returns the
     (ff, flip) / (update) halves for the exact
     three-phase shape.  No real root can present a
     non-conforming shape - build_schedules produces
     exactly the three phases or generation has
     already refused - so the refusal is exercised
     here at the guard itself.

Run: splittick_fixture.py [workdir]
Exit status 0 = all checks pass.
"""
import ctypes
import importlib.util
import os
import re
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


def _def_body(txt, name):
    i = txt.index(f"def {name}(h: int):")
    j = txt.find("\ndef ", i + 1)
    return txt[i:] if j < 0 else txt[i:j]


def main():
    work = sys.argv[1] if len(sys.argv) > 1 else "/tmp/st_fixture"
    os.makedirs(work, exist_ok=True)
    eng = os.path.join(work, "engine.codon")
    fields = os.path.join(work, "fields.json")
    env = dict(os.environ)
    env["PYTHONPATH"] = HERE + ":" + env.get("PYTHONPATH", "")
    g = subprocess.run(
        [sys.executable, GEN, "--module", "splittick_model",
         "--class", "SplitTickCL", "--out", eng,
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
    txt = open(eng).read()
    ff_body = _def_body(txt, "tick_ff_inst")
    upd_body = _def_body(txt, "tick_update_inst")
    tick_body = _def_body(txt, "tick_inst")
    check("tick_ff_inst loops",
          ("SCHED_FF" in ff_body, "SCHED_FLIP" in ff_body,
           "SCHED_UPDATE" in ff_body), (True, True, False))
    check("tick_update_inst loops",
          ("SCHED_FF" in upd_body, "SCHED_FLIP" in upd_body,
           "SCHED_UPDATE" in upd_body), (False, False, True))
    check("tick_inst loops",
          ("SCHED_FF" in tick_body, "SCHED_FLIP" in tick_body,
           "SCHED_UPDATE" in tick_body), (True, True, True))
    m = re.search(r"SCHED_FLIP: List\[int\] = \[(.*?)\]", txt)
    check("SCHED_FLIP non-empty",
          bool(m and m.group(1).strip()), True)
    check("split exports present",
          ("def eng_tick_ff(h: int):" in txt,
           "def eng_tick_update(h: int):" in txt,
           "def eng_tick(h: int):" in txt), (True, True, True))
    so = os.path.join(work, "engine.so")
    b = subprocess.run([CODON, "build", "-release", "-o", so, eng],
                       capture_output=True, text=True, cwd=work)
    check("codon build", b.returncode, 0)
    if b.returncode != 0:
        print(b.stdout[-2500:], b.stderr[-2500:])
        return 1

    # ---------- the scripted boundary run ----------
    # (inject before tick k, or None) for k in 0..5.
    script = [None, None, 7, None, 9, None]
    want_bounds = [(1, 0, 0), (2, 0, 0), (3, 7, 7),
                   (4, 7, 7), (5, 9, 9), (6, 9, 9)]

    # ---------- Python reference ----------
    sys.path.insert(0, HERE)
    from pymtl3 import DefaultPassGroup
    from splittick_model import SplitTickCL

    py = SplitTickCL()
    py.apply(DefaultPassGroup())
    py.sim_reset()
    py_bounds = []
    for inj in script:
        if inj is not None:
            py.inject(inj)
        py.sim_tick()
        py_bounds.append((py.read_count(), py.read_ff_saw(),
                          py.read_inbox()))
    check("python boundary sequence", py_bounds, want_bounds)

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
    eng_tick = sym("eng_tick", None, [I])
    eng_tick_ff = sym("eng_tick_ff", None, [I])
    eng_tick_update = sym("eng_tick_update", None, [I])
    eng_inject = sym("eng_inject", I, [I, I])
    eng_read_count = sym("eng_read_count", I, [I])
    eng_read_ff_saw = sym("eng_read_ff_saw", I, [I])
    eng_read_inbox = sym("eng_read_inbox", I, [I])
    eng_read_seen = sym("eng_read_seen", I, [I])
    eng_read_seen_prev = sym("eng_read_seen_prev", I, [I])

    def bounds(h):
        return (eng_read_count(h), eng_read_ff_saw(h),
                eng_read_inbox(h))

    # Instance A: the monolithic tick.
    ha = eng_create()
    eng_reset(ha)
    a_bounds = []
    for inj in script:
        if inj is not None:
            eng_inject(ha, inj)
        eng_tick(ha)
        a_bounds.append(bounds(ha))
    check("eng_tick boundary sequence", a_bounds, want_bounds)

    # Instance B: the split halves compose to the same run.
    hb = eng_create()
    eng_reset(hb)
    b_bounds = []
    for inj in script:
        if inj is not None:
            eng_inject(hb, inj)
        eng_tick_ff(hb)
        eng_tick_update(hb)
        b_bounds.append(bounds(hb))
    check("split boundary sequence", b_bounds, want_bounds)

    # ---------- the seam position (fresh instance) ----------
    hc = eng_create()
    eng_reset(hc)
    eng_tick_ff(hc)
    check("seam: ff ran (count)", eng_read_count(hc), 1)
    check("seam: ff sampled old inbox", eng_read_ff_saw(hc), 0)
    check("seam: update not run (seen)",
          eng_read_seen(hc), 0)
    check("seam: delivery at the seam", eng_inject(hc, 7), 7)
    check("seam: delivery alone moves nothing",
          eng_read_seen(hc), 0)
    eng_tick_update(hc)
    check("seam: this cycle's update consumed it",
          eng_read_seen(hc), 701)
    check("seam: this cycle's ff did not see it",
          eng_read_ff_saw(hc), 0)
    eng_tick_ff(hc)
    check("seam: next tick's ff consumed it",
          eng_read_ff_saw(hc), 7)
    check("seam: ff latched last cycle's seen",
          eng_read_seen_prev(hc), 701)
    check("seam: update pending again", eng_read_seen(hc), 701)
    eng_tick_update(hc)
    check("seam: cycle 2 update settles", eng_read_seen(hc), 702)

    # ---------- the shape guard ----------
    spec = importlib.util.spec_from_file_location(
        "gen_engine_mod", GEN)
    ge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ge)

    def refuses(schedules):
        try:
            ge._split_tick_halves(schedules, "FixtureCL")
        except ge.SplitTickShape:
            return True
        return False

    check("guard refuses a missing phase",
          refuses({"ff": [], "update": []}), True)
    check("guard refuses an extra phase",
          refuses({"ff": [], "flip": [], "update": [],
                   "extra": []}), True)
    check("guard halves the three-phase shape",
          ge._split_tick_halves(
              {"ff": [1], "flip": [2], "update": [3]},
              "FixtureCL"),
          (("ff", "flip"), ("update",)))

    print(f"splittick_fixture: {len(FAILS)} failure(s)")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
