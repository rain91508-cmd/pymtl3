# test_ftq_ref.py - differential gate for the FTQ abstract
# reference (M3-3(a) discipline): the compiled ftq_ref.c,
# driven in lockstep with the PyMTL3 FTQCL simulator
# (entries=4, threads=1) on directed + random legal op
# streams with FULL same-cycle concurrency, every one of
# the 19 observations compared every cycle. No proof is
# attempted against the reference until this gate is green.

import ctypes
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.expanduser(
    "~/gem5/src/cpu/pyo3/pymtl3/o3-block-tests/FTQ"))

from conftest import make_ftq, make_ftq_insert_req, make_pop_head_req  # noqa: E402

DEPTH = 4
NSTATE, NOBS = 65, 19
PROBES = [0x1000, 0x1018, 0x1030, 0x2000, 0x5000]


def build_ref():
    so = os.path.join(HERE, "ftq_ref.so")
    subprocess.run(["gcc", "-shared", "-fPIC", "-O1",
                    os.path.join(HERE, "ftq_ref.c"), "-o", so],
                   check=True)
    lib = ctypes.CDLL(so)
    i64 = ctypes.c_int64
    lib.ftq_ref_init.argtypes = [ctypes.POINTER(i64)]
    lib.ftq_ref_step.argtypes = [ctypes.POINTER(i64),
                                 ctypes.POINTER(i64),
                                 ctypes.POINTER(i64), i64, i64,
                                 ctypes.POINTER(i64)]
    return lib


class Ref:
    def __init__(self, lib):
        i64 = ctypes.c_int64
        self.lib = lib
        self.st = (i64 * NSTATE)()
        lib.ftq_ref_init(self.st)

    def step(self, cyc):
        i64 = ctypes.c_int64
        ins = (i64 * 11)(*req_vec(cyc["ins"]))
        bac = (i64 * 11)(*req_vec(cyc["bac"]))
        flags = (1 if cyc["ins"] else 0) | (2 if cyc["bac"] else 0) \
            | (4 if cyc["pop"] else 0) | (8 if cyc["squash"] else 0) \
            | (16 if cyc["reset"] else 0) | (32 if cyc["inv"] else 0) \
            | (64 if cyc["adv"] else 0) | (128 if cyc["preset"] else 0)
        obs = (i64 * NOBS)()
        self.lib.ftq_ref_step(self.st, ins, bac, flags,
                              cyc["probe"], obs)
        return list(obs)


def req_vec(r):
    if r is None:
        return [0] * 11
    return [0, r["start"], r["end"], r["pred"], 1 if r["isbr"] else 0,
            r["tk"], r["ts"], r["bb"] if r["bb"] is not None else 0,
            1 if r["bb"] is not None else 0, r["wb"], r["sv"]]


def sim_req(r):
    return make_ftq_insert_req(
        ftq_tid=0, ftq_start_pc=r["start"], ftq_end_pc=r["end"],
        ftq_pred_target=r["pred"], ftq_is_branch=r["isbr"],
        ftq_term_kind=r["tk"], ftq_term_slot=r["ts"],
        ftq_bb_idx=r["bb"], ftq_window_base=r["wb"],
        ftq_slots_valid=r["sv"])


def sim_observe(dut, probe):
    bits, seq = dut.get_sq_flush(0)
    cov = dut.bb_idx_covering_pc(0, probe)
    pk = dut.ftq_peek_peek(0)
    obs = [dut.size(0), int(dut.is_empty(0)), int(dut.is_full(0)),
           int(dut.is_ready(0)), int(dut.is_head_ready(0)),
           dut.num_free_entries(0), bits, seq,
           -1 if cov is None else cov,
           1 if pk is not None else 0]
    if pk is not None:
        obs += [-1 if pk.ft_bb_idx is None else pk.ft_bb_idx,
                pk.start_pc, pk.end_pc, pk.pred_target,
                int(pk.is_branch), pk.term_kind, pk.term_slot,
                pk.window_base, pk.slots_valid]
    else:
        obs += [0] * 9
    return obs


def issue_sim(dut, cyc):
    if cyc["ins"] is not None:
        dut.insert(0, sim_req(cyc["ins"]))
    if cyc["bac"] is not None:
        dut.bac_to_ftq(sim_req(cyc["bac"]))
    if cyc["pop"]:
        dut.pop_head(make_pop_head_req(tid=0, ft_end_pc=0))
    if cyc["squash"]:
        dut.squash(0)
    if cyc["reset"]:
        dut.reset_state(0)
    if cyc["inv"]:
        dut.invalidate_ifc(0)
    if cyc["adv"]:
        dut.ftq_peek_advance(0)
    if cyc["preset"]:
        dut.ftq_peek_reset(0)


def run_seq(lib, seq, tag):
    dut = make_ftq(cfg_ftq_entries=DEPTH)
    ref = Ref(lib)
    for c, cyc in enumerate(seq):
        issue_sim(dut, cyc)
        robs = ref.step(cyc)
        dut.sim_tick()
        sobs = sim_observe(dut, cyc["probe"])
        if robs != sobs:
            print(f"REF MISMATCH {tag} cycle {c}: {cyc}")
            for i, (a, b) in enumerate(zip(robs, sobs)):
                if a != b:
                    print(f"  obs[{i}]: ref {a} != sim {b}")
            print(f"  seq: {seq[:c + 1]}")
            return False
    return True


def R(start, end=None, bb=1, **kw):
    r = {"start": start, "end": start + 0x20 if end is None else end,
         "pred": start + 0x20 if end is None else end, "isbr": True,
         "tk": 1, "ts": 0, "bb": bb, "wb": start, "sv": 1}
    r.update(kw)
    return r


def C(ins=None, bac=None, pop=False, squash=False, reset=False,
      inv=False, adv=False, preset=False, probe=0x1000):
    return {"ins": ins, "bac": bac, "pop": pop, "squash": squash,
            "reset": reset, "inv": inv, "adv": adv,
            "preset": preset, "probe": probe}


DIRECTED = [
    [C(ins=R(0x1000, bb=3)), C(), C(ins=R(0x2000, bb=4)), C(pop=True),
     C(adv=True), C(pop=True), C()],
    [C(ins=R(0x1000, bb=3)), C(ins=R(0x2000, bb=4)), C(squash=True),
     C(), C(ins=R(0x3000, bb=5)), C()],
    # squash races: same-cycle insert dropped, pop suppressed
    [C(ins=R(0x1000, bb=3)), C(ins=R(0x2000, bb=4), squash=True), C(),
     C(ins=R(0x1000, bb=3)), C(pop=True, squash=True), C()],
    # invalidate gates inserts until a reset revives
    [C(ins=R(0x1000, bb=3)), C(inv=True), C(ins=R(0x2000, bb=4)), C(),
     C(reset=True), C(ins=R(0x2000, bb=4)), C()],
    # cursor walk: advance to tail, park, append re-seats
    [C(ins=R(0x1000, bb=0)), C(ins=R(0x2000, bb=1)),
     C(ins=R(0x3000, bb=2)), C(adv=True), C(adv=True), C(adv=True),
     C(adv=True), C(ins=R(0x4000, bb=3)), C(pop=True), C(adv=True),
     C(preset=True), C(pop=True, adv=True), C()],
    # fill to capacity, refusal, pop frees for next cycle only
    [C(ins=R(0x1000, bb=0)), C(ins=R(0x1100, bb=1)),
     C(ins=R(0x1200, bb=2)), C(ins=R(0x1300, bb=3)),
     C(ins=R(0x1400, bb=4)), C(ins=R(0x1400, bb=4), pop=True),
     C(ins=R(0x1400, bb=4)), C()],
    # bac port + covering walk with overlapping ranges
    [C(bac=R(0x1000, end=0x1040, bb=7)), C(bac=R(0x1010, bb=8)),
     C(probe=0x1018), C(probe=0x1030), C(pop=True, probe=0x1018),
     C(squash=True), C()],
]


def random_cycle(rng, dut):
    cyc = C(probe=rng.choice(PROBES))
    which = rng.random()
    req = None
    if which < 0.42:
        start = rng.choice([0x1000, 0x1010, 0x2000, 0x3000])
        req = R(start, end=start + rng.choice([0x20, 0x40]),
                bb=rng.choice([None, 0, 1, 2, 5, 15]),
                isbr=rng.random() < 0.7,
                tk=rng.choice([0, 1, 2]), ts=rng.choice([-1, 0, 3]),
                wb=start, sv=rng.choice([0, 1, 4]))
    if req is not None and rng.random() < 0.5 and dut.insert.rdy():
        cyc["ins"] = req
    elif req is not None and dut.bac_to_ftq.rdy():
        cyc["bac"] = req
    if rng.random() < 0.30 and dut.pop_head.rdy() \
            and dut.sm.peek_front(0) is not None:
        cyc["pop"] = True
    if rng.random() < 0.12 and dut.squash.rdy(0):
        cyc["squash"] = True
    if rng.random() < 0.05 and dut.reset_state.rdy(0):
        cyc["reset"] = True
    if rng.random() < 0.08 and dut.invalidate_ifc.rdy(0):
        cyc["inv"] = True
    cyc["adv"] = rng.random() < 0.25
    cyc["preset"] = rng.random() < 0.08
    return cyc


def run_random(lib, rng, trial):
    dut = make_ftq(cfg_ftq_entries=DEPTH)
    ref = Ref(lib)
    seq = []
    for c in range(14):
        cyc = random_cycle(rng, dut)
        seq.append(cyc)
        issue_sim(dut, cyc)
        robs = ref.step(cyc)
        dut.sim_tick()
        sobs = sim_observe(dut, cyc["probe"])
        if robs != sobs:
            print(f"REF MISMATCH random{trial} cycle {c}: {cyc}")
            for i, (a, b) in enumerate(zip(robs, sobs)):
                if a != b:
                    print(f"  obs[{i}]: ref {a} != sim {b}")
            print(f"  seq: {seq}")
            return False
    return True


def main():
    lib = build_ref()
    for i, seq in enumerate(DIRECTED):
        if not run_seq(lib, seq, f"directed{i}"):
            print("FTQ REF GATE FAIL (directed)")
            return 1
    rng = random.Random(20261203)
    for trial in range(2000):
        if not run_random(lib, rng, trial):
            print(f"FTQ REF GATE FAIL (random trial {trial})")
            return 1
    print("FTQ REF GATE PASS: 7 directed + 2000 random x 14 "
          "cycles, 19 observations/cycle")
    return 0


if __name__ == "__main__":
    sys.exit(main())
