# test_sm_ref.py - sequence differential gate for sm_ref.c:
# random legal op sequences driven on the PyMTL3 StorageManagerCL
# (schema configuration) and on the compiled C reference in
# lockstep; every observation compared every cycle.
#
# Convention per cycle: issue the op (record its return), tick,
# sample the read interfaces. An alloc whose rdy is low is not
# issued (treated as idle), matching the checker's discipline.

import ctypes
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BT = os.path.expanduser(
    "~/gem5/src/cpu/pyo3/pymtl3/o3-block-tests/StorageManager")
sys.path.insert(0, BT)

from conftest import make_storage_manager  # noqa: E402

IDLE, ALLOC, POP, RELEASE, WRITE, CLEAR, RESET = range(7)
NAMES = ["idle", "alloc", "pop", "release", "write", "clear", "reset"]
NOBS = 17


def build_ref():
    so = os.path.join(HERE, "libsmref.so")
    subprocess.run(
        ["gcc", "-shared", "-fPIC", "-O2", "-o", so,
         os.path.join(HERE, "sm_ref.c")], check=True)
    lib = ctypes.CDLL(so)
    i64 = ctypes.c_int64
    lib.sm_ref_init.argtypes = [ctypes.POINTER(i64)]
    lib.sm_ref_step.argtypes = [ctypes.POINTER(i64), i64, i64, i64,
                                ctypes.POINTER(i64)]
    return lib


class Ref:
    def __init__(self, lib):
        i64 = ctypes.c_int64
        self.lib = lib
        self.st = (i64 * 14)()
        self.obs = (i64 * NOBS)()
        lib.sm_ref_init(self.st)

    def step(self, op, data, idx):
        self.lib.sm_ref_step(self.st, op, data, idx, self.obs)
        return list(self.obs)


def make_dut():
    return make_storage_manager(
        depth=4, num_threads=1, entry_factory=lambda: 0,
        support_squash_at_idx=False,
        cfg_max_write_entries_per_cycle=1)


def dut_observe(dut, ret):
    oldest = dut.get_oldest(0)
    obs = [ret,
           1 if oldest is not None else 0,
           oldest if oldest is not None else 0]
    obs += [dut.get_by_index(i) for i in range(4)]
    obs += [dut.next_ptr(i) for i in range(4)]
    obs += [dut.head(0), dut.tail(0), dut.free_head(),
            dut.count(0),
            1 if dut.is_empty(0) else 0,
            1 if dut.is_full() else 0]
    return obs


def dut_apply(dut, op, data, idx):
    """Issue one op; returns (effective_op, call_return)."""
    if op == ALLOC:
        if not dut.alloc.rdy():
            return IDLE, 0
        return ALLOC, dut.alloc(0, data)
    if op == POP:
        dut.pop_front(0)
        return POP, 0
    if op == RELEASE:
        dut.release_head(0)
        return RELEASE, 0
    if op == WRITE:
        dut.write_entry(idx, data)
        return WRITE, 0
    if op == CLEAR:
        dut.clear(0)
        return CLEAR, 0
    if op == RESET:
        dut.reset_storage(0)
        return RESET, 0
    return IDLE, 0


def run_seq(lib, seq, verbose=False):
    dut = make_dut()
    ref = Ref(lib)
    for cyc, (op, data, idx) in enumerate(seq):
        eff, ret = dut_apply(dut, op, data, idx)
        robs = ref.step(eff, data, idx)
        dut.sim_tick()
        dobs = dut_observe(dut, ret)
        if dobs != robs:
            print(f"MISMATCH cycle {cyc} op {NAMES[eff]} "
                  f"data={data} idx={idx}")
            print(f"  dut: {dobs}")
            print(f"  ref: {robs}")
            print(f"  seq so far: {seq[:cyc + 1]}")
            return False
        if verbose:
            print(f"  c{cyc} {NAMES[eff]:7s} ret={ret} obs={dobs}")
    return True


def main():
    lib = build_ref()
    rng = random.Random(20261201)
    datas = [0, 1, 2, 3, 7, 42, 255, 2**63 - 1]

    directed = [
        # fill to full, then a refused alloc, then drain
        [(ALLOC, 10, 0), (ALLOC, 20, 0), (ALLOC, 30, 0),
         (ALLOC, 40, 0), (ALLOC, 50, 0), (POP, 0, 0), (POP, 0, 0),
         (POP, 0, 0), (POP, 0, 0), (POP, 0, 0)],
        # release/reuse: freed slot returns at free head
        [(ALLOC, 1, 0), (ALLOC, 2, 0), (RELEASE, 0, 0),
         (ALLOC, 3, 0), (POP, 0, 0), (POP, 0, 0)],
        # clear reverses the freed chain into the free order
        [(ALLOC, 1, 0), (ALLOC, 2, 0), (ALLOC, 3, 0), (CLEAR, 0, 0),
         (ALLOC, 4, 0), (ALLOC, 5, 0), (ALLOC, 6, 0)],
        # reset after partial fill
        [(ALLOC, 9, 0), (ALLOC, 8, 0), (RESET, 0, 0),
         (ALLOC, 7, 0), (ALLOC, 6, 0)],
        # write to a free slot, then alloc over it; write live slot
        [(WRITE, 77, 2), (ALLOC, 5, 0), (ALLOC, 6, 0),
         (WRITE, 66, 0), (POP, 0, 0), (WRITE, 55, 1)],
        # empty-machine no-ops
        [(POP, 0, 0), (RELEASE, 0, 0), (CLEAR, 0, 0),
         (RESET, 0, 0), (ALLOC, 1, 0)],
    ]
    for i, seq in enumerate(directed):
        if not run_seq(lib, seq):
            print(f"DIRECTED {i} FAILED")
            return 1
    print(f"directed: {len(directed)} sequences OK")

    n_seq, n_cyc = 2000, 14
    weights = [1, 4, 2, 2, 2, 1, 1]
    for s in range(n_seq):
        seq = []
        for _ in range(n_cyc):
            op = rng.choices(range(7), weights)[0]
            seq.append((op, rng.choice(datas), rng.randrange(4)))
        if not run_seq(lib, seq):
            print(f"RANDOM sequence {s} FAILED")
            return 1
    print(f"random: {n_seq} sequences x {n_cyc} cycles OK")
    print("SM REF GATE PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
