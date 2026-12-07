# test_sm_tir.py - gate A for M3: the TIR extracted from the
# translator's generated Codon for StorageManagerCL, executed
# concretely, must agree with the PyMTL3 simulator on every
# observation of every cycle of directed and random op sequences
# (the same corpus shape as test_sm_ref.py).

import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.expanduser(
    "~/gem5/src/cpu/pyo3/pymtl3/o3-block-tests/StorageManager"))

import extract  # noqa: E402
import gen_extract  # noqa: E402
import tir  # noqa: E402
from test_sm_ref import (ALLOC, CLEAR, IDLE, NAMES, POP, RELEASE,  # noqa: E402
                         RESET, WRITE, dut_apply, dut_observe,
                         make_dut)

PARAMS = {"cfg_depth": 4, "cfg_num_threads": 1,
          "cfg_support_squash_at_idx": 0,
          "cfg_max_write_entries_per_cycle": 1}
MODEL_DIR = os.path.expanduser("~/gem5/src/cpu/pyo3/pymtl3")


def obs_value(v):
    if isinstance(v, tir.OptVal):
        return (1 if v.present else 0), (v.value if v.present else 0)
    return None, v


class TirSM:
    def __init__(self, ir):
        self.ir = ir
        self.ex = tir.Executor(symbolic=False)
        self.fields = ir.initial_fields()

    def _call(self, ifc, kind, args):
        out = extract.call_method(self.ex, self.ir,
                                  [(self.fields, True)], ifc, kind, args)
        assert len(out) == 1, f"{ifc}.{kind} forked concretely: {len(out)}"
        self.fields, _, ret = out[0]
        return ret

    def apply(self, op, data, idx):
        if op == ALLOC:
            if not self._call('alloc', 'rdy', []):
                return IDLE, 0
            return ALLOC, self._call('alloc', 'method', [0, data])
        if op == POP:
            self._call('pop_front', 'method', [0])
            return POP, 0
        if op == RELEASE:
            self._call('release_head', 'method', [0])
            return RELEASE, 0
        if op == WRITE:
            self._call('write_entry', 'method', [idx, data])
            return WRITE, 0
        if op == CLEAR:
            self._call('clear', 'method', [0])
            return CLEAR, 0
        if op == RESET:
            self._call('reset_storage', 'method', [0])
            return RESET, 0
        return IDLE, 0

    def tick(self):
        fields_list, _ = extract.run_tick(self.ex, self.ir,
                                          [self.fields], False)
        assert len(fields_list) == 1, \
            f"tick forked concretely: {len(fields_list)}"
        self.fields = fields_list[0]

    def observe(self, ret):
        present, oldest = obs_value(self._call('get_oldest', 'method', [0]))
        obs = [ret, present, oldest]
        for i in range(4):
            _, v = obs_value(self._call('get_by_index', 'method', [i]))
            obs.append(v)
        obs += [self._call('next_ptr', 'method', [i]) for i in range(4)]
        obs += [self._call('head', 'method', [0]),
                self._call('tail', 'method', [0]),
                self._call('free_head', 'method', []),
                self._call('count', 'method', [0]),
                1 if self._call('is_empty', 'method', [0]) else 0,
                1 if self._call('is_full', 'method', []) else 0]
        return obs


def run_seq(ir, seq):
    dut = make_dut()
    tsm = TirSM(ir)
    for cyc, (op, data, idx) in enumerate(seq):
        eff, ret = dut_apply(dut, op, data, idx)
        teff, tret = tsm.apply(op, data, idx)
        if (eff, ret) != (teff, tret):
            print(f"CALL MISMATCH cycle {cyc}: dut {(eff, ret)} "
                  f"tir {(teff, tret)} seq {seq[:cyc + 1]}")
            return False
        dut.sim_tick()
        tsm.tick()
        dobs = dut_observe(dut, ret)
        tobs = tsm.observe(tret)
        if dobs != tobs:
            print(f"OBS MISMATCH cycle {cyc} op {NAMES[eff]} "
                  f"data={data} idx={idx}")
            print(f"  dut: {dobs}")
            print(f"  tir: {tobs}")
            print(f"  seq so far: {seq[:cyc + 1]}")
            return False
    return True


def main():
    ir = gen_extract.extract("o3.storage_manager_cl", "StorageManagerCL",
                             PARAMS, MODEL_DIR)
    print(f"extracted: {len(ir.fields)} fields, "
          f"{len(ir.interfaces)} interfaces, {len(ir.helpers)} helpers")

    rng = random.Random(20261201)
    datas = [0, 1, 2, 3, 7, 42, 255, 2**63 - 1]
    directed = [
        [(ALLOC, 10, 0), (ALLOC, 20, 0), (ALLOC, 30, 0),
         (ALLOC, 40, 0), (ALLOC, 50, 0), (POP, 0, 0), (POP, 0, 0),
         (POP, 0, 0), (POP, 0, 0), (POP, 0, 0)],
        [(ALLOC, 1, 0), (ALLOC, 2, 0), (RELEASE, 0, 0),
         (ALLOC, 3, 0), (POP, 0, 0), (POP, 0, 0)],
        [(ALLOC, 1, 0), (ALLOC, 2, 0), (ALLOC, 3, 0), (CLEAR, 0, 0),
         (ALLOC, 4, 0), (ALLOC, 5, 0), (ALLOC, 6, 0)],
        [(ALLOC, 9, 0), (ALLOC, 8, 0), (RESET, 0, 0),
         (ALLOC, 7, 0), (ALLOC, 6, 0)],
        [(WRITE, 77, 2), (ALLOC, 5, 0), (ALLOC, 6, 0),
         (WRITE, 66, 0), (POP, 0, 0), (WRITE, 55, 1)],
        [(POP, 0, 0), (RELEASE, 0, 0), (CLEAR, 0, 0),
         (RESET, 0, 0), (ALLOC, 1, 0)],
    ]
    for i, seq in enumerate(directed):
        if not run_seq(ir, seq):
            print(f"DIRECTED {i} FAILED")
            return 1
    print(f"directed: {len(directed)} sequences OK")

    n_seq, n_cyc = 400, 14
    weights = [1, 4, 2, 2, 2, 1, 1]
    for s in range(n_seq):
        seq = [(rng.choices(range(7), weights)[0],
                rng.choice(datas), rng.randrange(4))
               for _ in range(n_cyc)]
        if not run_seq(ir, seq):
            print(f"RANDOM sequence {s} FAILED")
            return 1
    print(f"random: {n_seq} sequences x {n_cyc} cycles OK")
    print("SM TIR GATE PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
