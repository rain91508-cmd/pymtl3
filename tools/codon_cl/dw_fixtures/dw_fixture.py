"""Declared-width mechanism fixture driver.

Generates + builds dw_model.SinkCL and checks, against the
Python model run of the same operations:

  1. generation reports 0 problems;
  2. eng_deliver's signature carries the response's data
     field as 8 int64 limbs (resp_data_w0..w7);
  3. the codon build succeeds;
  4. a delivered 512-bit line (every byte distinct, then an
     all-ones line) reads back limb-for-limb through the
     state carriers - the whole value survived the ABI, the
     dataclass, and both List[Int[512]] carriers;
  5. the extraction method's mixed returns (0 / shift-mask
     over the carrier) match Python;
  6. dataclass returns project per-limb (eng_make_data_w*)
     and match Python, for both construction shapes (literal
     0 and a plain-int local);
  7. the reseed store ([0] * n into a List[Int[512]] field
     inside a method) zeroes the carriers.

Run: dw_fixture.py [workdir]
Exit status 0 = all checks pass.
"""
import ctypes
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
GEN = os.path.expanduser(
    "~/gem5/pymtl3_submodule/tools/codon_cl/gen_engine.py")
CODON = "/Local/chenpeng/codon-test/codon/bin/codon"
FAILS = []
MASK = (1 << 64) - 1


def check(name, got, want):
    ok = got == want
    print(f"  {'PASS' if ok else 'FAIL'} {name}: got {got!r} "
          f"want {want!r}")
    if not ok:
        FAILS.append(name)


def limbs(v):
    return [(v >> (64 * i)) & MASK for i in range(8)]


def main():
    work = sys.argv[1] if len(sys.argv) > 1 else "/tmp/dw_fixture"
    os.makedirs(work, exist_ok=True)
    eng = os.path.join(work, "engine.codon")
    fields = os.path.join(work, "fields.json")
    env = dict(os.environ)
    env["PYTHONPATH"] = HERE + ":" + env.get("PYTHONPATH", "")
    g = subprocess.run(
        [sys.executable, GEN, "--module", "dw_model",
         "--class", "SinkCL", "--out", eng, "--fields", fields,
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
    m = re.search(r"def eng_deliver\(([^)]*)\)", txt)
    check("eng_deliver exists", m is not None, True)
    sig = m.group(1) if m else ""
    ws = [p for p in sig.split(",") if "_w" in p]
    check("eng_deliver wide limbs", len(ws), 8)
    print(f"     eng_deliver({sig})")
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
    from dw_model import LineResp, SinkCL

    py = SinkCL()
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
    eng_deliver = sym("eng_deliver", None, [I] + [I] * 10)
    eng_word = sym("eng_word", I, [I, I])
    eng_peek = sym("eng_peek", I, [I, I])
    eng_reseed = sym("eng_reseed", None, [I])
    mk = {}
    for nm in ("data_w0", "data_w7", "ok", "txn"):
        mk[nm] = sym(f"eng_make_{nm}", I, [I, I])

    h = eng_create()
    eng_reset(h)

    def deliver(value, ok, txn):
        args = limbs(value) + [1 if ok else 0, txn]
        eng_deliver(h, *args)
        py.deliver(LineResp(data=value, ok=ok, txn=txn))

    v1 = int.from_bytes(bytes(range(64)), "little")
    deliver(v1, True, 0)
    for i in range(8):
        check(f"word({i}) distinct-bytes line",
              eng_word(h, i) & MASK, limbs(v1)[i])
        check(f"word({i}) python agrees",
              py.word(i) & MASK, limbs(v1)[i])
    v2 = (1 << 512) - 1
    deliver(v2, True, 0)
    for i in (0, 7):
        check(f"word({i}) all-ones line",
              eng_word(h, i) & MASK, MASK)
    check("peek(0)", eng_peek(h, 0) & MASK, v2 & 0xFFFFFFFF)
    check("peek(32)", eng_peek(h, 32) & MASK,
          (v2 >> 256) & 0xFFFFFFFF)
    check("peek python agrees", py.peek(32) & MASK,
          (v2 >> 256) & 0xFFFFFFFF)

    r = py.make(True)
    check("make(True) data_w0", mk["data_w0"](h, 1) & MASK, 0)
    check("make(True) ok", mk["ok"](h, 1), 1)
    check("make(True) txn", mk["txn"](h, 1), r.txn)
    r = py.make(False)
    check("make(False) data_w0", mk["data_w0"](h, 0) & MASK,
          r.data & MASK)
    check("make(False) data_w7", mk["data_w7"](h, 0) & MASK,
          (r.data >> 448) & MASK)
    check("make(False) ok", mk["ok"](h, 0), 1 if r.ok else 0)

    eng_reseed(h)
    check("word(0) after reseed", eng_word(h, 0) & MASK, 0)

    # The hw shape: an untyped local born from a wide
    # extraction BinOp inside a loop body, used in an int
    # context - born narrowed (the engine text carries the
    # int(...) at the birth) and value-exact.
    src_txt = open(os.path.join(work, "engine.codon")).read()
    check("hw birth narrowed", "hw = int(" in src_txt, True)
    eng_hw_of = sym("eng_hw_of", I, [I, I])
    deliver(v1, True, 0)
    hw = (v1 >> 16) & 0xFFFF
    check("hw_of(0)", eng_hw_of(h, 0) & MASK, (hw & 0x3) + hw)

    print(f"dw_fixture: {len(FAILS)} failure(s)")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
