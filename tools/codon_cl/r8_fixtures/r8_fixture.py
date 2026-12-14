"""R-8 fixture driver: proves the R-8a mechanisms on the
fixture tree (r8_model.RootCL) against the Python model.

Differentials, all against the Python reference run of the
same scenario:
  1. Backdoor key form (eng_bd_*_has/_get/_set) vs the
     Python dicts directly - presence included (absent key:
     has = 0, get = 0, the total form).
  2. Backdoor address forms: scalar (_state_ticks) and
     array-of-scalars (_state_hist) read/written through
     the returned host addresses, observed both ways.
  3. Host callback: ext_req served by a Python callback
     through the @llvm trampoline; the callback RE-ENTERS
     the engine mid-go through the backdoor exports and
     the address form (the pricing's re-entrant case), and
     go's return values match the Python run whose handler
     reads the dict directly.

Run: r8_fixture.py [workdir]  (generates + builds there)
Exit status 0 = all differentials pass.
"""
import ctypes
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
GEN = os.path.join(HERE, "..", "gen_engine.py")
CODON = "/Local/chenpeng/codon-test/codon/bin/codon"
FAILS = []


def check(name, got, want):
    ok = got == want
    print(f"  {'PASS' if ok else 'FAIL'} {name}: got {got!r} "
          f"want {want!r}")
    if not ok:
        FAILS.append(name)


def main():
    work = sys.argv[1] if len(sys.argv) > 1 else "/tmp/r8_fixture"
    os.makedirs(work, exist_ok=True)
    eng = os.path.join(work, "engine.codon")
    fields = os.path.join(work, "fields.json")
    env = dict(os.environ)
    env["PYTHONPATH"] = HERE + ":" + env.get("PYTHONPATH", "")
    g = subprocess.run(
        [sys.executable, GEN, "--module", "r8_model",
         "--class", "RootCL", "--out", eng, "--fields", fields,
         "--report", os.path.join(work, "report.txt"),
         "--map", os.path.join(work, "map.json"),
         "--backdoor-manifest",
         os.path.join(HERE, "r8_fixture_manifest.json")],
        capture_output=True, text=True, env=env, cwd=work)
    rep = open(os.path.join(work, "report.txt")).read()
    check("generation 0 problems", "0 problem(s)" in rep, True)
    if g.returncode != 0:
        print(g.stdout[-2000:], g.stderr[-2000:])
        return 1
    so = os.path.join(work, "engine.so")
    b = subprocess.run([CODON, "build", "-release", "-o", so, eng],
                       capture_output=True, text=True, cwd=work)
    check("codon build", b.returncode, 0)
    if b.returncode != 0:
        print(b.stdout[-2000:], b.stderr[-2000:])
        return 1
    meta = json.load(open(fields))
    bd = {r["field"]: r for r in meta["backdoor"]}
    check("backdoor entries", sorted(bd),
          ["_state_hist", "_state_table", "_state_ticks"])
    hc = {r["port"]: r for r in meta["host_callbacks"]}
    check("host callback ports", sorted(hc), ["ext_req"])
    check("host callback skipped", meta["host_callbacks_skipped"],
          [])

    # ---------- Python reference ----------
    sys.path.insert(0, HERE)
    from pymtl3 import DefaultPassGroup
    from r8_model import RootCL, Resp

    py = RootCL()
    py.apply(DefaultPassGroup())
    py.sim_reset()
    py_log = []

    def py_handler(req):
        # Direct reads of the model's own state - the
        # reference the backdoor is checked against.
        d = py.leaf._state_table[0]
        present = req.addr in d
        py_log.append((req.addr, present, d.get(req.addr, 0),
                       py._state_ticks))
        return Resp(data=d.get(req.addr, 0), ok=present)

    py.ext_req.method = py_handler
    py.ext_req.rdy.method = lambda: True

    # ---------- compiled side ----------
    lib = ctypes.CDLL(so)

    def sym(name, restype, argtypes):
        f = getattr(lib, name)
        f.restype = restype
        f.argtypes = argtypes
        return f

    I = ctypes.c_int64
    eng_create = sym("eng_create", I, [])
    eng_reset = sym("eng_reset", None, [I])
    eng_tick = sym("eng_tick", None, [I])
    eng_put = sym("eng_put", None, [I, I, I, I])
    eng_read = sym("eng_read", I, [I, I, I])
    eng_go = sym("eng_go", I, [I, I])
    has = sym(bd["_state_table"]["symbols"]["has"], I, [I, I, I])
    get = sym(bd["_state_table"]["symbols"]["get"], I, [I, I, I])
    bset = sym(bd["_state_table"]["symbols"]["set"], None,
               [I, I, I, I])
    addr_hist = sym(bd["_state_hist"]["symbols"]["addr"], I,
                    [I, I])
    addr_ticks = sym(bd["_state_ticks"]["symbols"]["addr"], I,
                     [I])

    h = eng_create()
    eng_reset(h)
    cy_log = []

    CB = ctypes.CFUNCTYPE(I, I, I, ctypes.c_void_p)
    CBR = ctypes.CFUNCTYPE(I, ctypes.c_void_p)

    def cy_handler(addr, size, out):
        # Re-entrant: backdoor + address-form reads of the
        # engine WHILE eng_go is on the stack.
        present = has(h, 0, addr)
        val = get(h, 0, addr)
        ticks = ctypes.c_int64.from_address(
            addr_ticks(h)).value
        cy_log.append((addr, bool(present), val, ticks))
        words = (ctypes.c_int64 * 2).from_address(out)
        words[0] = val
        words[1] = present
        return 0

    def cy_rdy(out):
        (ctypes.c_int64 * 1).from_address(out)[0] = 1
        return 0

    cb = CB(cy_handler)
    cbr = CBR(cy_rdy)
    setter = sym(hc["ext_req"]["setter"], None, [I, I])
    rdy_setter = sym(hc["ext_req"]["rdy_setter"], None, [I, I])
    setter(h, ctypes.cast(cb, ctypes.c_void_p).value)
    rdy_setter(h, ctypes.cast(cbr, ctypes.c_void_p).value)

    # ---------- the shared scenario ----------
    for (idx, k, v) in ((0, 7, 111), (0, 9, 222), (1, 7, 333)):
        py.put(idx, k, v)
        eng_put(h, idx, k, v)
    for _ in range(3):
        py.sim_tick()
        eng_tick(h)

    print("backdoor key-form differential (presence incl.):")
    for idx in (0, 1):
        for key in (7, 9, 42):
            d = py.leaf._state_table[idx]
            check(f"has[{idx}][{key}]", has(h, idx, key),
                  1 if key in d else 0)
            check(f"get[{idx}][{key}]", get(h, idx, key),
                  d.get(key, 0))
            check(f"model read[{idx}][{key}]",
                  eng_read(h, idx, key), d.get(key, -1))
    print("backdoor set, observed through the model:")
    bset(h, 0, 42, 777)
    py.leaf._state_table[0][42] = 777
    check("read after bd set", eng_read(h, 0, 42), 777)
    check("get after bd set", get(h, 0, 42), 777)

    print("address forms:")
    check("ticks via address",
          ctypes.c_int64.from_address(addr_ticks(h)).value,
          py._state_ticks)
    a2 = addr_hist(h, 2)
    ctypes.c_int64.from_address(a2).value = 999
    check("hist[2] host write observed at the address",
          ctypes.c_int64.from_address(addr_hist(h, 2)).value,
          999)
    check("hist[0] model write observed at the address",
          ctypes.c_int64.from_address(addr_hist(h, 0)).value,
          py.leaf._state_hist[0])

    print("host callback + re-entrant backdoor reads:")
    for v, want in ((7, 1111), (42, 1777), (55, 0)):
        check(f"go({v}) compiled", eng_go(h, v), want)
        check(f"go({v}) python", py.go(v), want)
    check("callback re-entrant log == python handler log",
          cy_log, py_log)

    print(f"r8_fixture: {len(FAILS)} failure(s)")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
