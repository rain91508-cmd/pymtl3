# test_sva_inv.py - the reachable-state gate for the Stage 3
# monitor clauses (sva_invariant.py): every generated clause
# group must hold at every cycle boundary of directed and
# random op sequences, with the TIR model (and its compiled
# monitors) and the compiled abstract reference in lockstep -
# the test_sm_inv.py discipline, one level up. A clause that
# fails on a reachable state is wrong, not weak: this gate
# runs before sva_ind.py relies on any clause.
#
# Two evaluations per boundary, both must pass:
#   direct - the clause content read in plain values: age is
#     min(cycles, window); bad is 0 (the PoC properties hold
#     on reachable states - Stages 1/2); and for every
#     provenance lag, the monitor's history row equals the
#     cycle row of the boundary state it was sampled from
#     (field leaves against the snapshot, the effective op
#     and pop_accepted against the recorded cycle, the
#     disable bit against the evaluator over that cycle's
#     row).
#   formula - sva_invariant's own formula builder, evaluated
#     over the same snapshots (ghosts = the actual past
#     boundary states, ghost refs = the actual past reference
#     states), must simplify to True. This guards the exact
#     artifact the proof consumes, not a paraphrase of it.
#
# The bundle gated here is the inductive PoC bundle (the two
# Asserts of sva_sm_model.py; covers are bounded-only). The
# Assume bundle's structural clauses are gated too, minus
# mon_bad: an Assume's bad == 0 is an environment hypothesis,
# not a reachable-state truth (a pop issued on an empty queue
# is a perfectly reachable cycle), so for that bundle bad is
# reported, not required.

import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import z3  # noqa: E402

import check_seq  # noqa: E402
import gen_extract  # noqa: E402
import sva_check  # noqa: E402
import sva_compile  # noqa: E402
import sva_eval  # noqa: E402
import sva_extract  # noqa: E402
import sva_invariant  # noqa: E402
import tir  # noqa: E402
from test_sm_ref import build_ref, Ref  # noqa: E402
from test_sm_tir import MODEL_DIR, PARAMS as TIR_PARAMS, TirSM  # noqa: E402
from test_sva_sm import COUNT_KEY, DIRECTED, INPUTS  # noqa: E402
from test_sva_sm import PARAMS as SVA_PARAMS  # noqa: E402

FAILED = []


def check(name, cond, extra=""):
    if cond:
        print(f"  ok {name}")
    else:
        print(f"  FAIL {name} {extra}")
        FAILED.append(name)


def snapshot(fields):
    return {k: (list(v) if isinstance(v, list) else v)
            for k, v in fields.items()}


def run_seq(ir, bundle, minv, lib, seq, ex, tag, failures,
            require_bad=True):
    tsm = TirSM(ir)
    ref = Ref(lib)
    bounds = [(snapshot(tsm.fields), list(ref.st))]
    effs = []
    rows = []
    n = len(seq)

    def boundary(t):
        fields = tsm.fields
        for p in minv.props:
            age = fields[p.age_field]
            if age != min(t, p.window):
                failures.append(
                    (f"{tag} boundary {t}", p.label, 'age',
                     min(t, p.window), age))
                return False
            if require_bad and fields[p.bad_field] != 0:
                failures.append(
                    (f"{tag} boundary {t}", p.label, 'bad',
                     0, fields[p.bad_field]))
                return False
            for lag in range(0, p.window - 1):
                if lag >= age:
                    continue
                src = t - 1 - lag
                src_fields = bounds[src][0]
                for k in p.leaf_keys:
                    got = fields[sva_invariant.hist_name(
                        p, k, lag)]
                    if k == 'op':
                        want = effs[src]
                    elif k in INPUTS:
                        want = rows[src][k]
                    else:
                        want = sva_check.field_leaf_value(
                            src_fields, k)
                    if got != want:
                        failures.append(
                            (f"{tag} boundary {t}", p.label,
                             f'hist[{k}] lag {lag}', want, got))
                        return False
                dv = fields[sva_invariant.dis_name(p, lag)]
                want_d = 0
                if p.record.disable is not None:
                    want_d = 1 if sva_eval.eval_expr(
                        p.record.disable, rows, src) != 0 else 0
                if dv != want_d:
                    failures.append(
                        (f"{tag} boundary {t}", p.label,
                         f'dis lag {lag}', want_d, dv))
                    return False
        # the formula itself, over the same snapshots
        zfields = check_seq.sym_fields(ex, fields)
        zref = [z3.BitVecVal(v, 64) for v in ref.st]
        ghosts, grefs = [], []
        for j in range(1, minv.max_window):
            src = max(0, t - j)
            ghosts.append(check_seq.sym_fields(
                ex, bounds[src][0]))
            grefs.append([z3.BitVecVal(v, 64)
                          for v in bounds[src][1]])
        groups = list(minv.CLAUSES)
        if not require_bad:
            groups.remove('mon_bad')
        val = z3.simplify(minv.formula(zfields, zref, ghosts,
                                       grefs, groups))
        if not z3.is_true(val):
            failures.append(
                (f"{tag} boundary {t}", 'formula', str(val)[:100],
                 'True', ''))
            return False
        return True

    if not boundary(0):
        return False
    for cyc, (op, data, idx) in enumerate(seq):
        pre = snapshot(tsm.fields)
        eff, _ret = tsm.apply(op, data, idx)
        ref.step(eff, data, idx)
        tsm.tick()
        inputs = sva_check.sm_inputs(pre, eff, tsm.fields,
                                     tsm.ex)
        fields, _cond = sva_check.run_steps(
            tsm.ex, ir, bundle, tsm.fields, True, pre, inputs)
        tsm.fields = fields
        effs.append(eff)
        rows.append({"op": eff, COUNT_KEY: pre['_next_count'][0],
                     "pop_accepted": inputs['pop_accepted']})
        bounds.append((snapshot(tsm.fields), list(ref.st)))
        if not boundary(cyc + 1):
            return False
    return True


def gate_bundle(name, records, lib, seqs, ex, require_bad):
    bundle = sva_compile.compile_records(records)
    ir = gen_extract.extract("o3.storage_manager_cl",
                             "StorageManagerCL", TIR_PARAMS,
                             MODEL_DIR)
    bundle.augment(ir)
    minv = sva_invariant.MonitorInvariant(bundle, INPUTS)
    print(f"  bundle {name}: windows "
          f"{[(p.label, p.window) for p in minv.props]}, "
          f"ghosts {minv.n_ghosts}")
    failures = []
    for i, seq in enumerate(seqs):
        if not run_seq(ir, bundle, minv, lib, seq, ex,
                       f"{name} seq {i}", failures, require_bad):
            break
    for f in failures[:5]:
        print(f"    CLAUSE FAIL {f}")
    check(f"{name}: clauses hold at every boundary "
          f"({len(seqs)} sequences)", not failures,
          f"{len(failures)} failure(s)")
    return not failures


def main():
    ir0 = gen_extract.extract("o3.storage_manager_cl",
                              "StorageManagerCL", TIR_PARAMS,
                              MODEL_DIR)
    census = sva_extract.census_of(ir0)
    top, records = sva_extract.harvest(
        "sva_sm_model", "StorageManagerSVA", dict(SVA_PARAMS),
        HERE, census=census, inputs=INPUTS)
    lib = build_ref()
    ex = tir.Executor(symbolic=True)

    rng = random.Random(20261201)
    datas = [0, 1, 2, 3, 7, 42, 255, 2**63 - 1]
    weights = [1, 4, 2, 2, 2, 1, 1]
    seqs = list(DIRECTED)
    for _ in range(400):
        seqs.append([(rng.choices(range(7), weights)[0],
                      rng.choice(datas), rng.randrange(4))
                     for _ in range(14)])
    print(f"  corpus: {len(seqs)} sequences "
          f"(6 directed + 400 random x 14)")

    asserts = [r for r in records if r.kind == 'assert']
    gate_bundle("poc (P1+P2)", asserts, lib, seqs, ex, True)

    # the Assume bundle's structural clauses (bad excluded -
    # an environment hypothesis, not a reachable truth)
    import sva  # noqa: E402

    def resolve(rec):
        return sva_extract.resolve_records(
            [(rec, "")], census, INPUTS, top=top)[0]

    count = sva.fld(top, "_next_count", 0)
    op = sva.inp("op")
    stmt = lambda: sva.I(op == 2).implies(sva.I(count > 0))  # noqa: E731
    a1 = resolve(sva.PropertyRecord("assume", stmt(),
                                    label="pop_assume"))
    p3 = resolve(sva.PropertyRecord(
        "assert", stmt(), label="pop_issued_needs_count"))
    gate_bundle("assume (A1+P3)", [a1, p3], lib, seqs, ex,
                False)

    print()
    if FAILED:
        print(f"SVA INVARIANT GATE FAILED: {FAILED}")
        return 1
    print("SVA INVARIANT GATE PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
