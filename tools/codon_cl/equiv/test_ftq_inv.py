# test_ftq_inv.py - the reachable-state gate for the FTQ
# coupling invariant (ftq_invariant.py): every clause group
# must hold at every cycle boundary of directed and random
# sequences, with the extracted TIR and the compiled
# abstract reference (ftq_ref.c via ctypes) in lockstep
# under full same-cycle concurrency (the test_ftq_ref
# discipline). An invariant that fails on a reachable state
# is wrong, not weak - this gate runs before the inductive
# step (ftq_check_ind.py) relies on any clause.

import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.expanduser(
    "~/gem5/src/cpu/pyo3/pymtl3/o3-block-tests/FTQ"))

import z3  # noqa: E402

import ftq_check_seq  # noqa: E402
import ftq_invariant  # noqa: E402
import gen_extract  # noqa: E402
import test_ftq_ref  # noqa: E402
import tir  # noqa: E402
from test_ftq_tir import MODEL_DIR, TirFTQ  # noqa: E402

PARAMS = {"cfg_ftq_entries": 4, "cfg_max_threads": 1}
SCRATCH = "/Local/chenpeng/codon-ir-test/ftq-e4"
PROBES = test_ftq_ref.PROBES


class TirFTQFull(TirFTQ):
    """TirFTQ extended to the full concurrent op set, issued
    in ftq_check_seq.issue_cycle's port order; each element
    is issued only on its rdy, and the effective cycle (what
    the reference must step) is returned."""

    def _req(self, r):
        return self.req_tuple({
            'ftq_tid': 0, 'ftq_start_pc': r["start"],
            'ftq_end_pc': r["end"], 'ftq_pred_target': r["pred"],
            'ftq_is_branch': r["isbr"], 'ftq_term_kind': r["tk"],
            'ftq_term_slot': r["ts"], 'ftq_bb_idx': r["bb"],
            'ftq_window_base': r["wb"], 'ftq_slots_valid': r["sv"]})

    def issue(self, cyc, ref_qlen):
        eff = test_ftq_ref.C(probe=cyc["probe"])
        if cyc["ins"] is not None and self._call('insert', 'rdy', []):
            self._call('insert', 'method', [0, self._req(cyc["ins"])])
            eff["ins"] = cyc["ins"]
        if cyc["bac"] is not None \
                and self._call('bac_to_ftq', 'rdy', []):
            self._call('bac_to_ftq', 'method', [self._req(cyc["bac"])])
            eff["bac"] = cyc["bac"]
        if cyc["pop"] and ref_qlen > 0 \
                and self._call('pop_head', 'rdy', []):
            self._call('pop_head', 'method', [(0, 0)])
            eff["pop"] = True
        if cyc["squash"] and self._call('squash', 'rdy', [0]):
            self._call('squash', 'method', [0])
            eff["squash"] = True
        if cyc["reset"] and self._call('reset_state', 'rdy', [0]):
            self._call('reset_state', 'method', [0])
            eff["reset"] = True
        if cyc["inv"] and self._call('invalidate_ifc', 'rdy', [0]):
            self._call('invalidate_ifc', 'method', [0])
            eff["inv"] = True
        if cyc["adv"]:
            self._call('ftq_peek_advance', 'method', [0])
            eff["adv"] = True
        if cyc["preset"]:
            self._call('ftq_peek_reset', 'method', [0])
            eff["preset"] = True
        return eff


def check_boundary(ex, tf, ref, groups, ctx, failures):
    zfields = {k: ftq_check_seq.sym_value(ex, v)
               for k, v in tf.fields.items()}
    zref = [z3.BitVecVal(v, 64) for v in ref.st]
    for g in groups:
        val = z3.simplify(ftq_invariant.CLAUSES[g](zfields, zref))
        if not z3.is_true(val):
            failures.append((g, ctx))
            print(f"INVARIANT FAIL: clause {g} at {ctx}")
            print(f"  ref st: {list(ref.st)}")
            f = tf.fields
            print(f"  next_count={f['sm._next_count']} "
                  f"head={f['sm._next_head']} tail={f['sm._next_tail']} "
                  f"free_head={f['sm._next_free_head']} "
                  f"nxt={f['sm._next_nxt_ptr']}")
            print(f"  peek_head={f['sm._next_peek_head']} "
                  f"parked={f['sm._next_peek_parked']} "
                  f"ftq state=({f['_state_ftq_count']},"
                  f"{f['_state_ftq_status']}) "
                  f"next=({f['_next_ftq_count']},"
                  f"{f['_next_ftq_status']}) "
                  f"inv={f['_pending_invalidate']} "
                  f"flush state=({f['_state_sq_flush_bits']},"
                  f"{f['_state_sq_flush_seq']}) "
                  f"next=({f['_next_sq_flush_bits']},"
                  f"{f['_next_sq_flush_seq']})")
            print(f"  upd_count={f['sm._next_data_upd_count']} "
                  f"state_data={f['sm._state_data']}")
            return False
    return True


def run_seq(ir, lib, seq, ex, groups, failures, tag):
    tf = TirFTQFull(ir)
    ref = test_ftq_ref.Ref(lib)
    if not check_boundary(ex, tf, ref, groups, f"{tag} initial",
                          failures):
        return False
    for cyc_i, cyc in enumerate(seq):
        eff = tf.issue(cyc, ref.st[48])
        ref.step(eff)
        tf.tick()
        if not check_boundary(ex, tf, ref, groups,
                              f"{tag} cycle {cyc_i} eff "
                              f"ins={eff['ins'] is not None} "
                              f"bac={eff['bac'] is not None} "
                              f"pop={eff['pop']} sq={eff['squash']} "
                              f"rst={eff['reset']} inv={eff['inv']} "
                              f"adv={eff['adv']} pre={eff['preset']}",
                              failures):
            print(f"  seq so far: {seq[:cyc_i + 1]}")
            return False
    return True


def random_cycle(rng):
    cyc = test_ftq_ref.C(probe=rng.choice(PROBES))
    req = None
    if rng.random() < 0.42:
        start = rng.choice([0x1000, 0x1010, 0x2000, 0x3000])
        req = test_ftq_ref.R(
            start, end=start + rng.choice([0x20, 0x40]),
            bb=rng.choice([None, 0, 1, 2, 5, 15]),
            isbr=rng.random() < 0.7, tk=rng.choice([0, 1, 2]),
            ts=rng.choice([-1, 0, 3]), wb=start,
            sv=rng.choice([0, 1, 4]))
    if req is not None:
        if rng.random() < 0.5:
            cyc["ins"] = req
        else:
            cyc["bac"] = req
    cyc["pop"] = rng.random() < 0.30
    cyc["squash"] = rng.random() < 0.12
    cyc["reset"] = rng.random() < 0.05
    cyc["inv"] = rng.random() < 0.08
    cyc["adv"] = rng.random() < 0.25
    cyc["preset"] = rng.random() < 0.08
    return cyc


def main():
    ir = gen_extract.extract("o3.ftq_cl", "FTQCL", PARAMS,
                             MODEL_DIR, scratch=SCRATCH)
    lib = test_ftq_ref.build_ref()
    ex = tir.Executor(symbolic=True)
    groups = list(ftq_invariant.CLAUSES)
    failures = []
    for i, seq in enumerate(test_ftq_ref.DIRECTED):
        if not run_seq(ir, lib, seq, ex, groups, failures,
                       f"directed {i}"):
            return 1
    print(f"directed: {len(test_ftq_ref.DIRECTED)} sequences OK "
          f"(all {len(groups)} clause groups)")
    n_seq = int(os.environ.get("FTQ_INV_RANDOM", "400"))
    rng = random.Random(20261203)
    for s in range(n_seq):
        seq = [random_cycle(rng) for _ in range(14)]
        if not run_seq(ir, lib, seq, ex, groups, failures,
                       f"random {s}"):
            return 1
    print(f"random: {n_seq} sequences x 14 cycles OK")
    print("FTQ INVARIANT GATE PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
