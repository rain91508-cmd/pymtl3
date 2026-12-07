# test_sm_inv.py - the reachable-state gate for the coupling
# invariant (sm_invariant.py): every clause group must hold at
# every cycle boundary of directed and random op sequences, with
# the TIR model and the compiled abstract reference in lockstep.
# An invariant that fails on a reachable state is wrong, not
# weak - this gate runs before the inductive proof (check_ind.py)
# relies on any clause.

import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.expanduser(
    "~/gem5/src/cpu/pyo3/pymtl3/o3-block-tests/StorageManager"))

import z3  # noqa: E402

import check_seq  # noqa: E402
import gen_extract  # noqa: E402
import sm_invariant  # noqa: E402
import tir  # noqa: E402
from test_sm_ref import (ALLOC, CLEAR, POP, RELEASE, RESET,  # noqa: E402
                         WRITE, Ref, build_ref)
from test_sm_tir import PARAMS, MODEL_DIR, TirSM  # noqa: E402


def check_boundary(ex, tsm, ref, groups, ctx, failures):
    zfields = check_seq.sym_fields(ex, tsm.fields)
    zref = [z3.BitVecVal(v, 64) for v in ref.st]
    for g in groups:
        val = z3.simplify(sm_invariant.CLAUSES[g](zfields, zref))
        if not z3.is_true(val):
            failures.append((g, ctx, str(val)[:120]))
            return False
    return True


def run_seq(ir, lib, seq, ex, groups, failures, tag):
    tsm = TirSM(ir)
    ref = Ref(lib)
    if not check_boundary(ex, tsm, ref, groups,
                          f"{tag} initial", failures):
        return False
    for cyc, (op, data, idx) in enumerate(seq):
        eff, _ret = tsm.apply(op, data, idx)
        ref.step(eff, data, idx)
        tsm.tick()
        if not check_boundary(ex, tsm, ref, groups,
                              f"{tag} cycle {cyc} op {eff}",
                              failures):
            return False
    return True


def main():
    ir = gen_extract.extract("o3.storage_manager_cl",
                             "StorageManagerCL", PARAMS, MODEL_DIR)
    lib = build_ref()
    ex = tir.Executor(symbolic=True)
    groups = list(sm_invariant.CLAUSES)
    failures = []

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
        if not run_seq(ir, lib, seq, ex, groups, failures,
                       f"directed {i}"):
            break
    if failures:
        for g, ctx, val in failures:
            print(f"INVARIANT FAIL: clause {g} at {ctx}: {val}")
        return 1
    print(f"directed: {len(directed)} sequences OK "
          f"(all {len(groups)} clause groups)")

    rng = random.Random(20261201)
    datas = [0, 1, 2, 3, 7, 42, 255, 2**63 - 1]
    weights = [1, 4, 2, 2, 2, 1, 1]
    n_seq, n_cyc = 400, 14
    for s in range(n_seq):
        seq = [(rng.choices(range(7), weights)[0],
                rng.choice(datas), rng.randrange(4))
               for _ in range(n_cyc)]
        if not run_seq(ir, lib, seq, ex, groups, failures,
                       f"random {s}"):
            break
    if failures:
        for g, ctx, val in failures:
            print(f"INVARIANT FAIL: clause {g} at {ctx}: {val}")
        return 1
    print(f"random: {n_seq} sequences x {n_cyc} cycles OK")
    print("SM INVARIANT GATE PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
