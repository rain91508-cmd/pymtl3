# test_sva_ind.py - the Stage 3 proof gates
# (pymtl3_sva_design.md, Stage 3): the SM SVA properties,
# proved for ALL lengths by induction over the model
# coupling invariant conjoined with the generated monitor
# clauses (sva_invariant.py / sva_ind.py).
#
#   A. PoC grid: P1 (pop_needs_count) and P2
#      (reset_empties_next) - every (op, qlen) cell of the
#      check_ind grid shape, 7 ops x 5 qlens at depth 4 /
#      1 thread, must be UNSAT (observations equal, model
#      invariant preserved, both bads stay 0, monitor
#      clauses preserved). The base case runs inside every
#      cell call.
#   B. Assume grid: P3 (an issued pop implies count > 0)
#      under A1 (the same statement as an Assume) - every
#      cell UNSAT, and the Assume legality filter must
#      actually bite somewhere (a filter that never removes
#      a path is not evidence the machinery works).
#   C. Negative controls - the soundness guards:
#      C1. P3 WITHOUT A1 must be refused: cell (pop, qlen 0)
#          SAT of kind BAD, and the witness replays
#          concretely (a pop on an empty queue violates it
#          at cycle 0).
#      C2. P1' (an accepted pop implies count > 1) must be
#          refused: cell (pop, qlen 1) SAT of kind BAD; the
#          witness (pre-state count 1, step op pop) replays
#          as [alloc, pop] with the evaluator naming cycle 1.
#      C3. P2' (reset implies count == 0 after ##2) must be
#          refused: cell (idle, qlen 1) SAT of kind BAD; the
#          witness's history (reset two cycles back, an
#          alloc since, count back to 1) replays as the
#          trace the witness describes, with the evaluator
#          naming the reset's cycle.
#      A false property that comes back UNSAT here is a
#      soundness bug in the clause generation (or a vacuous
#      seed - sva_ind refuses those separately), not a pass.
#   D. Fragment discipline: records using Within / GotoRep /
#      Until must be refused loudly (SvaError) on the
#      inductive path, as the monitor compiler refuses them.
#
# Exit 0 and a PASS line iff every gate holds. The grid is
# the long pole; per-cell times are printed as they land.

import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import check_seq  # noqa: E402
import sva  # noqa: E402
import sva_ind  # noqa: E402
from sva import SvaError  # noqa: E402
from test_sm_ref import ALLOC, IDLE, POP, RESET  # noqa: E402
from test_sva_sm import run_trace  # noqa: E402
import sva_eval  # noqa: E402
import sva_invariant  # noqa: E402

OPS = check_seq.OPS
FAILED = []


def check(name, cond, extra=""):
    if cond:
        print(f"  ok {name}")
    else:
        print(f"  FAIL {name} {extra}")
        FAILED.append(name)


def grid(schema, ref, which, expect_filtered=False,
         qlens=range(5)):
    ir, bundle, minv, base_keys = sva_ind.build_bundle(
        schema, which)
    cells = []
    total_filtered = 0
    t_all = time.time()
    for opname in OPS:
        for qlen in qlens:
            t0 = time.time()
            status, kind, model, wit, stats = \
                sva_ind.run_inductive_sva(
                    schema, ir, ref, bundle, minv, base_keys,
                    only_op=opname, only_qlen=qlen)
            dt = time.time() - t0
            total_filtered += stats['filtered']
            cells.append((opname, qlen, status, kind, dt))
            print(f"    cell {which} op={opname} qlen={qlen}: "
                  f"{status} {kind or ''} [{dt:.1f}s filtered="
                  f"{stats['filtered']}]", flush=True)
    bad = [c for c in cells if c[2] != 'UNSAT']
    check(f"{which}: grid UNSAT ({len(cells)} cells)",
          not bad, f"failing cells: {bad}")
    if expect_filtered:
        check(f"{which}: the Assume filter removed paths "
              "somewhere (non-vacuous)", total_filtered > 0,
              f"total filtered {total_filtered}")
    print(f"    grid {which}: {time.time() - t_all:.1f}s "
          f"total, filtered paths {total_filtered}")
    return not bad


def main():
    # --quick (run_sva.sh under run_all --quick): the grids
    # shrink to qlen=2 only - the run_m3.sh QUICK convention;
    # the negative controls and fragment discipline still run
    # in full.
    quick = '--quick' in sys.argv
    qlens = [2] if quick else range(5)
    with open(os.path.join(HERE, "sm_pair.json")) as f:
        schema = json.load(f)
    ref = check_seq.RefEncoder(
        os.path.join(HERE, schema['reference']['llvm_ir']),
        schema['reference']['step'])

    print("== A. PoC grid: P1 + P2 for all lengths ==")
    grid(schema, ref, 'poc', qlens=qlens)

    print("== B. Assume grid: P3 under A1 ==")
    # The filter-bites evidence lives in the (pop, qlen 0)
    # cell (Stage 3 record); in --quick mode that cell is not
    # in the grid, so the check is only made in full mode.
    grid(schema, ref, 'p3', expect_filtered=not quick,
         qlens=qlens)

    print("== C. negative controls ==")
    # C1: P3 without its Assume, at (pop, qlen 0)
    ir, bundle, minv, base_keys = sva_ind.build_bundle(
        schema, 'p3_noassume')
    status, kind, model, wit, _st = sva_ind.run_inductive_sva(
        schema, ir, ref, bundle, minv, base_keys,
        only_op='pop', only_qlen=0)
    check("C1: P3 alone refused at (pop, qlen 0)",
          status == 'SAT' and kind and
          kind.startswith('BAD'), f"{status} {kind}")
    if status == 'SAT':
        sva_ind.describe_witness(kind, model, wit)
        rec = bundle.props[0].record
        ev = sva_eval.check_record(rec, run_trace([(POP, 0, 0)]))
        check("C1: witness replays - violated at cycle 0",
              ev["status"] == "violated" and ev["start"] == 0,
              str(ev))

    # C2: P1' at (pop, qlen 1)
    ir, bundle, minv, base_keys = sva_ind.build_bundle(
        schema, 'p1_bad')
    status, kind, model, wit, _st = sva_ind.run_inductive_sva(
        schema, ir, ref, bundle, minv, base_keys,
        only_op='pop', only_qlen=1)
    check("C2: P1' refused at (pop, qlen 1)",
          status == 'SAT' and kind and
          kind.startswith('BAD'), f"{status} {kind}")
    if status == 'SAT':
        sva_ind.describe_witness(kind, model, wit)
        op_c, data_c, idx_c, fields, rstate, ghosts, \
            grefs, _minv = wit
        cnt = sva_ind._long(model, fields['_next_count'][0])
        check("C2: witness pre-state count is 1", cnt == 1,
              f"count {cnt}")
        rec = bundle.props[0].record
        seq = [(ALLOC, 7, 0)] * cnt + [(POP, 0, 0)]
        ev = sva_eval.check_record(rec, run_trace(seq))
        check("C2: witness replays - violated at the pop cycle",
              ev["status"] == "violated" and ev["start"] == cnt,
              str(ev))

    # C3: P2' at (idle, qlen 1)
    ir, bundle, minv, base_keys = sva_ind.build_bundle(
        schema, 'p2_bad')
    status, kind, model, wit, _st = sva_ind.run_inductive_sva(
        schema, ir, ref, bundle, minv, base_keys,
        only_op='idle', only_qlen=1)
    check("C3: P2' refused at (idle, qlen 1)",
          status == 'SAT' and kind and
          kind.startswith('BAD'), f"{status} {kind}")
    if status == 'SAT':
        sva_ind.describe_witness(kind, model, wit)
        op_c, data_c, idx_c, fields, rstate, ghosts, \
            grefs, _minv = wit
        p = bundle.props[0]
        cnt = sva_ind._long(model, fields['_next_count'][0])
        op_lag0 = sva_ind._long(model, fields[
            sva_invariant.hist_name(p, 'op', 0)])
        op_lag1 = sva_ind._long(model, fields[
            sva_invariant.hist_name(p, 'op', 1)])
        g2_cnt = sva_ind._long(model, ghosts[1]['_next_count'][0])
        g1_cnt = sva_ind._long(model, ghosts[0]['_next_count'][0])
        print(f"    witness: count={cnt} lag0 op={op_lag0} "
              f"lag1 op={op_lag1} G2 count={g2_cnt} "
              f"G1 count={g1_cnt}")
        check("C3: witness history is reset-then-alloc, "
              "count back to 1",
              op_lag1 == RESET and op_lag0 == ALLOC and
              cnt == 1 and g1_cnt == 0,
              f"lag1 {op_lag1} lag0 {op_lag0} count {cnt} "
              f"G1 {g1_cnt}")
        rec = p.record
        seq = ([(ALLOC, 7, 0)] * g2_cnt
               + [(op_lag1, 0, 0), (op_lag0, 0, 0),
                  (IDLE, 0, 0)])
        ev = sva_eval.check_record(rec, run_trace(seq))
        check("C3: witness replays - violated at the reset "
              "cycle", ev["status"] == "violated" and
              ev["start"] == g2_cnt, str(ev))

    print("== D. fragment discipline ==")
    import sva_compile  # noqa: E402
    import sva_extract  # noqa: E402
    import gen_extract  # noqa: E402
    from test_sm_tir import MODEL_DIR, PARAMS as TIR_PARAMS
    ir0 = gen_extract.extract("o3.storage_manager_cl",
                              "StorageManagerCL", TIR_PARAMS,
                              MODEL_DIR)
    census = sva_extract.census_of(ir0)
    top, _recs = sva_extract.harvest(
        "sva_sm_model", "StorageManagerSVA",
        dict(schema['model']['params'],
             cfg_entry_factory=lambda: 0),
        HERE, census=census, inputs=sva_ind.INPUTS)
    count = sva.fld(top, "_next_count", 0)
    op = sva.inp("op")

    def resolved(rec):
        return sva_extract.resolve_records(
            [(rec, "")], census, sva_ind.INPUTS, top=top)[0]

    bad_records = {
        'Within': sva.PropertyRecord(
            "assert",
            sva.S(op == RESET).within(sva.S(count == 0)),
            label="within_bad"),
        'GotoRep': sva.PropertyRecord(
            "assert",
            sva.S(op == ALLOC).goto_rep(2).implies(
                sva.I(count > 0)),
            label="goto_bad"),
        'Until': sva.PropertyRecord(
            "assume",
            sva.I(count > 0).until(sva.I(op == RESET)),
            label="until_bad"),
    }
    for name, rec in bad_records.items():
        try:
            b = sva_compile.compile_records([resolved(rec)])
            sva_invariant.MonitorInvariant(b, sva_ind.INPUTS)
            check(f"D: {name} refused loudly", False,
                  "compiled without an error")
        except SvaError as e:
            check(f"D: {name} refused loudly", True)
            print(f"    {name}: {e}")

    print()
    if FAILED:
        print(f"SVA INDUCTIVE GATE FAILED: {len(FAILED)} "
              f"check(s): {FAILED}")
        return 1
    print("SVA INDUCTIVE GATE PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
