# test_ftq_tir.py - Part 1 spot-check for the FTQ dialect
# extension: the TIR extracted from the translator's generated
# Codon for FTQCL, executed concretely, must agree with the
# PyMTL3 simulator on every observation of every cycle of
# directed and random op sequences (the test_sm_tir gate shape,
# at FTQ scale). Passing this gate is what makes the extraction
# a faithful model of FTQ, not merely a successful parse.
#
# Legal-op discipline (as in the checkers): insert only when
# rdy, pop_head only on a non-empty queue (the model raises on
# an empty pop - a caller bug, outside the compared envelope).

import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.expanduser(
    "~/gem5/src/cpu/pyo3/pymtl3/o3-block-tests/FTQ"))

import extract  # noqa: E402
import gen_extract  # noqa: E402
import tir  # noqa: E402
from conftest import make_ftq, make_ftq_insert_req, make_pop_head_req  # noqa: E402

ENTRIES = int(os.environ.get("FTQ_ENTRIES", "8"))
SCRATCH = os.environ.get(
    "FTQ_SCRATCH",
    "/Local/chenpeng/codon-ir-test/ftq-post-set" if ENTRIES == 8
    else f"/Local/chenpeng/codon-ir-test/ftq-e{ENTRIES}")
PARAMS = {"cfg_ftq_entries": ENTRIES, "cfg_max_threads": 1}
MODEL_DIR = os.path.expanduser("~/gem5/src/cpu/pyo3/pymtl3")

IDLE, INSERT, POP, SQUASH, RESET = 0, 1, 2, 3, 4
NAMES = {IDLE: "idle", INSERT: "insert", POP: "pop",
         SQUASH: "squash", RESET: "reset"}


ABSENT = ("absent",)


def norm(v, ir):
    """Normalize an observation value from either side into a
    comparable tree: an Optional is its payload when present and
    the ABSENT sentinel when not (the sim spells absence as a
    plain None, the TIR as an absent OptVal); a record (TIR tuple
    or sim dataclass) is the tuple of its normalized leaves."""
    if isinstance(v, tir.OptVal):
        return norm(v.value, ir) if v.present else ABSENT
    if v is None:
        return ABSENT
    if isinstance(v, tuple):
        return tuple(norm(x, ir) for x in v)
    if hasattr(v, "__dataclass_fields__"):
        return tuple(norm(getattr(v, f), ir)
                     for f in v.__dataclass_fields__)
    return v


class TirFTQ:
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

    def req_tuple(self, vals):
        leaves = self.ir.records['FTQInsertReq']
        dflt = {'ftq_tid': 0, 'ftq_start_pc': 0, 'ftq_end_pc': 0,
                'ftq_pred_target': 0, 'ftq_is_branch': False,
                'ftq_term_kind': 0, 'ftq_term_slot': -1,
                'ftq_bb_idx': None, 'ftq_window_base': 0,
                'ftq_slots_valid': 0}
        dflt.update(vals)
        return tuple(dflt[k] for k in leaves)

    def apply(self, op, vals):
        if op == INSERT:
            if not self._call('insert', 'rdy', []):
                return IDLE, 0
            r = self._call('insert', 'method',
                           [0, self.req_tuple(vals)])
            return INSERT, r
        if op == POP:
            req = tuple(vals[k] for k in self.ir.records['PopHeadReq'])
            self._call('pop_head', 'method', [req])
            return POP, 0
        if op == SQUASH:
            if not self._call('squash', 'rdy', [0]):
                return IDLE, 0
            self._call('squash', 'method', [0])
            return SQUASH, 0
        if op == RESET:
            if not self._call('reset_state', 'rdy', [0]):
                return IDLE, 0
            self._call('reset_state', 'method', [0])
            return RESET, 0
        return IDLE, 0

    def tick(self):
        fields_list, _ = extract.run_tick(self.ex, self.ir,
                                          [self.fields], False)
        assert len(fields_list) == 1, "tick forked concretely"
        self.fields = fields_list[0]

    def observe(self):
        obs = [self._call('size', 'method', [0]),
               self._call('is_empty', 'method', [0]),
               self._call('is_full', 'method', [0]),
               self._call('is_ready', 'method', [0]),
               self._call('is_head_ready', 'method', [0]),
               self._call('num_free_entries', 'method', [0]),
               norm(self._call('get_sq_flush', 'method', [0]), self.ir),
               norm(self._call('bb_idx_covering_pc', 'method',
                               [0, 0x1000]), self.ir),
               norm(self._call('ftq_peek_peek', 'method', [0]), self.ir)]
        return obs


def dut_apply(dut, op, vals):
    if op == INSERT:
        req = make_ftq_insert_req(**vals)
        if not dut.insert.rdy():
            return IDLE, 0
        return INSERT, dut.insert(0, req)
    if op == POP:
        dut.pop_head(make_pop_head_req(**vals))
        return POP, 0
    if op == SQUASH:
        if not dut.squash.rdy(0):
            return IDLE, 0
        dut.squash(0)
        return SQUASH, 0
    if op == RESET:
        if not dut.reset_state.rdy(0):
            return IDLE, 0
        dut.reset_state(0)
        return RESET, 0
    return IDLE, 0


def dut_observe(dut, ir):
    return [dut.size(0), dut.is_empty(0), dut.is_full(0),
            dut.is_ready(0), dut.is_head_ready(0),
            dut.num_free_entries(0),
            norm(dut.get_sq_flush(0), ir),
            norm(dut.bb_idx_covering_pc(0, 0x1000), ir),
            norm(dut.ftq_peek_peek(0), ir)]


def run_seq(ir, seq):
    dut = make_ftq(cfg_ftq_entries=ENTRIES)
    tf = TirFTQ(ir)
    for cyc, (op, vals) in enumerate(seq):
        if op == POP and (dut.size(0) == 0
                          or dut.ftq_peek_peek(0) is None):
            # pop_head asserts on the SM peek view at call time;
            # right after a squash the count can still read
            # nonzero while the peek head is unseated (the SRAM
            # bubble), so size alone is not the precondition.
            op = IDLE
        try:
            eff, ret = dut_apply(dut, op, vals)
        except AssertionError as e:
            print(f"SIM RAISED at cycle {cyc} op {NAMES[op]}: {e}")
            print(f"  seq: {seq[:cyc + 1]}")
            raise
        teff, tret = tf.apply(op, vals)
        if eff != teff or norm(ret, ir) != norm(tret, ir):
            print(f"CALL MISMATCH cycle {cyc}: dut {(eff, ret)} "
                  f"tir {(teff, tret)} seq {seq[:cyc + 1]}")
            return False
        dut.sim_tick()
        tf.tick()
        dobs, tobs = dut_observe(dut, ir), tf.observe()
        if dobs != tobs:
            print(f"OBS MISMATCH cycle {cyc} op {NAMES[eff]} vals={vals}")
            for i, (a, b) in enumerate(zip(dobs, tobs)):
                if a != b:
                    print(f"  obs[{i}]: dut {a} != tir {b}")
            print(f"  seq: {seq[:cyc + 1]}")
            return False
    return True


def ins(start, end, bb):
    return {'ftq_tid': 0, 'ftq_start_pc': start, 'ftq_end_pc': end,
            'ftq_pred_target': end, 'ftq_is_branch': True,
            'ftq_term_kind': 1, 'ftq_term_slot': 0, 'ftq_bb_idx': bb,
            'ftq_window_base': start, 'ftq_slots_valid': 1}


def main():
    ir = gen_extract.extract("o3.ftq_cl", "FTQCL", PARAMS, MODEL_DIR,
                             scratch=SCRATCH)
    pop = {'tid': 0, 'ft_end_pc': 0x1020}
    directed = [
        [(INSERT, ins(0x1000, 0x1020, 3))],
        [(INSERT, ins(0x1000, 0x1020, 3)), (POP, pop)],
        [(INSERT, ins(0x1000, 0x1020, 3)),
         (INSERT, ins(0x2000, 0x2020, None)), (SQUASH, {}),
         (INSERT, ins(0x3000, 0x3020, 5)), (POP, pop), (POP, pop)],
        [(INSERT, ins(0x1000 + 0x100 * i, 0x1020 + 0x100 * i, i))
         for i in range(8)] + [(POP, pop)] * 3 + [(RESET, {})],
        [(INSERT, ins(0x1000, 0x1020, 3)), (RESET, {}),
         (INSERT, ins(0x4000, 0x4020, 1)), (POP, pop)],
    ]
    for seq in directed:
        if not run_seq(ir, seq):
            print("FTQ TIR GATE FAIL (directed)")
            return 1
    rng = random.Random(20261203)
    pcs = [0x1000, 0x2000, 0x3000, 0x4000]
    for trial in range(200):
        seq = []
        for _ in range(14):
            op = rng.choice([IDLE, INSERT, INSERT, INSERT, POP,
                             SQUASH, RESET])
            if op == INSERT:
                pc = rng.choice(pcs)
                seq.append((INSERT, ins(pc, pc + 0x20,
                                        rng.choice([None, 0, 1, 7]))))
            elif op == POP:
                seq.append((POP, pop))
            else:
                seq.append((op, {}))
        if not run_seq(ir, seq):
            print(f"FTQ TIR GATE FAIL (random trial {trial})")
            return 1
    print("FTQ TIR GATE PASS: 5 directed + 200 random x 14 cycles, "
          "9 observations/cycle")
    return 0


if __name__ == "__main__":
    sys.exit(main())
