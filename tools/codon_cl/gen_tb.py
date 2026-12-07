"""gen_tb.py - differential harness for the GENERATED engine.

Drives the PyMTL3 model and the Codon-generated engine (libgenengine.so)
in lockstep with the same stimulus (DESIGN.md Grill 10a):

  - TB-visible outputs compared every tick;
  - full state compared through the generated field table (Grill 11a)
    at checkpoints, including the MANDATORY checkpoint immediately
    after reset (Grill 14a');
  - --no-compare runs the engine standalone through the same stimulus
    (the Grill 10 user amendment: compare is an option, on or off).

Usage: python gen_tb.py [--no-compare]
"""

import ctypes
import json
import sys
import time

from pymtl3 import DefaultPassGroup

from accum_cl import PulseAccumCL

NBITS = 8
SEQ = [10, 20, 200, 100, 5]

meta = json.load(open("fields.json"))
assert meta.get("fields_mode") == "all", (
    "gen_tb does full-state compares: generate with "
    "--fields-mode all (interface mode would compare nothing)")
FIELDS = meta["fields"]

lib = ctypes.CDLL("./libgenengine.so")
lib.eng_create.restype = ctypes.c_int64
lib.eng_read_field.restype = ctypes.c_int64
lib.eng_push_rdy.restype = ctypes.c_int64
lib.eng_read_rdy.restype = ctypes.c_int64
lib.eng_read_0.restype = ctypes.c_int64
lib.eng_read_1.restype = ctypes.c_int64
lib.eng_num_fields.restype = ctypes.c_int64


def engine_state(h):
    return {f["name"]: lib.eng_read_field(h, f["fid"]) for f in FIELDS}


def pymtl_state(dut):
    out = {}
    for f in FIELDS:
        v = getattr(dut, f["name"])
        out[f["name"]] = int(v)
    return out


def compare_state(h, dut, when):
    got, ref = engine_state(h), pymtl_state(dut)
    assert got == ref, f"state mismatch {when}:\n  engine={got}\n  pymtl3={ref}"
    print(f"  state compare OK ({when}): {got}")


def main():
    compare = "--no-compare" not in sys.argv

    h = lib.eng_create()
    lib.eng_configure(h, NBITS)
    lib.eng_reset(h)
    assert lib.eng_num_fields() == len(FIELDS)

    if compare:
        dut = PulseAccumCL(nbits=NBITS)
        dut.apply(DefaultPassGroup())
        dut.sim_reset()
        print("post-reset checkpoint (mandatory, Grill 14a'):")
        compare_state(h, dut, "after reset")
        assert dut.read() == (lib.eng_read_0(h), lib.eng_read_1(h)) == (0, 0)

        for i, val in enumerate(SEQ):
            assert dut.push.rdy()
            assert lib.eng_push_rdy(h) == 1
            dut.push(val)
            lib.eng_push(h, val)
            dut.sim_tick()
            lib.eng_tick(h)
            dut.sim_tick()
            lib.eng_tick(h)
            ref = dut.read()
            got = (lib.eng_read_0(h), lib.eng_read_1(h))
            print(f"push #{i}: val={val} pymtl3={ref} engine={got}")
            assert got == ref, f"engine {got} != pymtl3 {ref}"
            compare_state(h, dut, f"after push #{i}")
        print(f"GENERATED ENGINE DIFFERENTIAL PASS: {len(SEQ)} pushes, "
              f"final={ref}")

        n = 100_000
        t0 = time.perf_counter()
        for _ in range(n):
            dut.sim_tick()
        t1 = time.perf_counter()
        for _ in range(n):
            lib.eng_tick(h)
        t2 = time.perf_counter()
        print(f"pymtl3 sim_tick: {n / (t1 - t0):,.0f} ticks/s")
        print(f"engine eng_tick: {n / (t2 - t1):,.0f} ticks/s "
              f"(incl. ctypes call)")
    else:
        for i, val in enumerate(SEQ):
            assert lib.eng_push_rdy(h) == 1
            lib.eng_push(h, val)
            lib.eng_tick(h)
            lib.eng_tick(h)
            print(f"push #{i}: val={val} engine="
                  f"{(lib.eng_read_0(h), lib.eng_read_1(h))}")
        print(f"STANDALONE (compare OFF) DONE: final state "
              f"{engine_state(h)}")
        n = 100_000
        t0 = time.perf_counter()
        for _ in range(n):
            lib.eng_tick(h)
        t1 = time.perf_counter()
        print(f"engine eng_tick: {n / (t1 - t0):,.0f} ticks/s "
              f"(incl. ctypes call)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
