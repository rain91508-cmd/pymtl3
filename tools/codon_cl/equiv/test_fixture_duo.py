# test_fixture_duo.py - the Part 1 gate for the FTQ dialect
# extension: the TIR extracted from the translator's generated
# Codon for the two-class fixture (fixture_duo_cl.py), executed
# concretely, must agree with the PyMTL3 simulator on every
# observation of every cycle of directed and random sequences.
# This is the test_sm_tir gate shape, at fixture scale: records
# as tuples, subcomponent paths, multi-class schedules.

import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import extract  # noqa: E402
import gen_extract  # noqa: E402
import tir  # noqa: E402
from fixture_duo_cl import DuoReq, DuoRootCL  # noqa: E402
from pymtl3 import DefaultPassGroup  # noqa: E402

SCRATCH = "/Local/chenpeng/codon-ir-test/duo"
IDLE, SUBMIT = 0, 1
NAMES = {IDLE: "idle", SUBMIT: "submit"}


def make_dut():
    dut = DuoRootCL(cfg_depth=4)
    dut.apply(DefaultPassGroup())
    dut.sim_reset()
    return dut


def norm_note(v):
    """Optional[int] observation -> (present, value)."""
    if isinstance(v, tir.OptVal):
        return (1 if v.present else 0), (v.value if v.present else 0)
    if v is None:
        return 0, 0
    return 1, v


class TirDuo:
    def __init__(self, ir):
        self.ir = ir
        self.ex = tir.Executor(symbolic=False)
        self.fields = ir.initial_fields()

    def _call(self, ifc, kind, args):
        out = extract.call_method(self.ex, self.ir,
                                  [(self.fields, True)], ifc, kind, args)
        assert len(out) == 1, f"{ifc}.{kind} forked concretely"
        self.fields, _, ret = out[0]
        return ret

    def apply(self, op, lo, hi):
        if op == SUBMIT:
            if not self._call('submit', 'rdy', []):
                return IDLE, 0
            # a record argument is a tuple of its leaves
            return SUBMIT, self._call('submit', 'method', [(lo, hi)])
        return IDLE, 0

    def tick(self):
        fields_list, _ = extract.run_tick(self.ex, self.ir,
                                          [self.fields], False)
        assert len(fields_list) == 1, "tick forked concretely"
        self.fields = fields_list[0]

    def observe(self):
        span = self._call('head_span', 'method', [])
        note = norm_note(self._call('head_note', 'method', []))
        return [span, note, self._call('count', 'method', [])]


def dut_apply(dut, op, lo, hi):
    if op == SUBMIT:
        if not dut.submit.rdy():
            return IDLE, 0
        return SUBMIT, dut.submit(DuoReq(lo=lo, hi=hi))
    return IDLE, 0


def dut_observe(dut):
    return [dut.head_span(), norm_note(dut.head_note()), dut.count()]


def run_seq(ir, seq):
    dut = make_dut()
    td = TirDuo(ir)
    for cyc, (op, lo, hi) in enumerate(seq):
        eff, ret = dut_apply(dut, op, lo, hi)
        teff, tret = td.apply(op, lo, hi)
        if (eff, bool(ret)) != (teff, bool(tret)):
            print(f"CALL MISMATCH cycle {cyc}: dut {(eff, ret)} "
                  f"tir {(teff, tret)} seq {seq[:cyc + 1]}")
            return False
        dut.sim_tick()
        td.tick()
        dobs, tobs = dut_observe(dut), td.observe()
        if dobs != tobs:
            print(f"OBS MISMATCH cycle {cyc} op {NAMES[eff]} "
                  f"lo={lo} hi={hi}")
            print(f"  dut: {dobs}")
            print(f"  tir: {tobs}")
            print(f"  seq: {seq[:cyc + 1]}")
            return False
    return True


def main():
    ir = gen_extract.extract("fixture_duo_cl", "DuoRootCL",
                             {"cfg_depth": 4}, ".", scratch=SCRATCH)
    directed = [
        [(SUBMIT, 3, 10)],
        [(SUBMIT, 3, 10), (IDLE, 0, 0), (SUBMIT, 5, 5)],
        [(SUBMIT, 0, 1), (SUBMIT, 2, 9), (SUBMIT, 4, 4),
         (SUBMIT, 7, 8), (SUBMIT, 1, 100), (IDLE, 0, 0),
         (SUBMIT, 50, 51)],
        [(SUBMIT, 9, 9)] * 6,
    ]
    for seq in directed:
        if not run_seq(ir, seq):
            print("FIXTURE DUO GATE FAIL (directed)")
            return 1
    rng = random.Random(20261203)
    vals = [0, 1, 2, 3, 7, 42, 255, 1 << 40]
    for trial in range(300):
        seq = []
        for _ in range(12):
            op = rng.choice([IDLE, SUBMIT, SUBMIT, SUBMIT])
            seq.append((op, rng.choice(vals), rng.choice(vals)))
        if not run_seq(ir, seq):
            print(f"FIXTURE DUO GATE FAIL (random trial {trial})")
            return 1
    print("FIXTURE DUO GATE PASS: 4 directed + 300 random x 12 cycles")
    return 0


if __name__ == "__main__":
    sys.exit(main())
