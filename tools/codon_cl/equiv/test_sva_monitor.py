# test_sva_monitor.py - the Stage 2 differential gate
# (pymtl3_sva_design.md, the ftq_bb_cover pattern): the TIR
# monitors compiled by sva_compile.py must agree with the
# concrete evaluator (sva_eval.py, the semantics of record)
# on every cycle of the M3 corpus - the six directed
# sequences of test_sva_sm.DIRECTED plus 400 random sequences
# of 14 cycles, the test_sm_tir.py corpus shape.
#
# Per cycle and per property, over the prefix ending at that
# cycle:
#   Assert/Assume: the monitor's sticky bad must equal "some
#     attempt starting at s <= t FAILS on the prefix" (the
#     evaluator's fail verdict is sound and, in the compiled
#     fragment, stable under prefix extension - so prefix-fail
#     is exactly the monitor's business).
#   Cover: the monitor's hit pulse must equal "some attempt
#     starting at s <= t ENDS at t on the prefix", and the
#     sticky hit must equal the prefix-OR of the pulses.
# And per sequence: the final bad / sticky hit must equal
# sva_eval.check_record's violated / hit verdict on the whole
# trace. Zero disagreements are required - a single one means
# the monitor is not the evaluator, and no proof through it
# is believed.
#
# Exit 0 and a PASS line iff the gate holds.

import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import gen_extract  # noqa: E402
import sva  # noqa: E402
import sva_check  # noqa: E402
import sva_compile  # noqa: E402
import sva_eval  # noqa: E402
import sva_extract  # noqa: E402
from test_sm_ref import POP  # noqa: E402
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


def disabled_of(rec, trace):
    dis = set()
    if rec.disable is not None:
        for c in range(len(trace)):
            if sva_eval.eval_expr(rec.disable, trace, c) != 0:
                dis.add(c)
    return dis


def ref_bad(rec, trace, t):
    """1 iff some attempt of the record starting at s <= t
    fails on the prefix trace[:t+1]."""
    prefix = trace[:t + 1]
    ctx = sva_eval._Ctx(prefix, disabled_of(rec, prefix))
    for s in range(t + 1):
        if s in ctx.dis:
            continue
        r, _ = sva_eval.eval_prop(rec.prop, ctx, s)
        if r == "fail":
            return 1
    return 0


def ref_hit_at(rec, trace, t):
    """1 iff some attempt of a cover starting at s <= t ends
    exactly at t on the prefix trace[:t+1]."""
    prefix = trace[:t + 1]
    ctx = sva_eval._Ctx(prefix, disabled_of(rec, prefix))
    prop = rec.prop
    for s in range(t + 1):
        if s in ctx.dis:
            continue
        if isinstance(prop, sva.SeqProp):
            if t in sva_eval.seq_ends(prop.seq, ctx, s):
                return 1
        elif isinstance(prop, sva.BProp):
            if s == t and sva_eval.eval_expr(prop.expr, prefix, s) != 0:
                return 1
    return 0


def snapshot(fields):
    return {k: (list(v) if isinstance(v, list) else v)
            for k, v in fields.items()}


def main():
    ir0 = gen_extract.extract("o3.storage_manager_cl",
                              "StorageManagerCL", TIR_PARAMS,
                              MODEL_DIR)
    census = sva_extract.census_of(ir0)
    _top, records = sva_extract.harvest(
        "sva_sm_model", "StorageManagerSVA", dict(SVA_PARAMS),
        HERE, census=census, inputs=INPUTS)
    bundle = sva_compile.compile_records(records)
    ir = gen_extract.extract("o3.storage_manager_cl",
                             "StorageManagerCL", TIR_PARAMS,
                             MODEL_DIR)
    bundle.augment(ir)
    print(f"  monitors: {[(p.label, p.window) for p in bundle.props]}")

    rng = random.Random(20261201)
    datas = [0, 1, 2, 3, 7, 42, 255, 2**63 - 1]
    weights = [1, 4, 2, 2, 2, 1, 1]
    seqs = list(DIRECTED)
    for _ in range(400):
        seqs.append([(rng.choices(range(7), weights)[0],
                      rng.choice(datas), rng.randrange(4))
                     for _ in range(14)])

    disagreements = []
    n_cycles = 0
    for si, seq in enumerate(seqs):
        tsm = TirSM(ir)
        trace = []
        sticky = {p.label: 0 for p in bundle.props
                  if p.kind == 'cover'}
        for (op, data, idx) in seq:
            pre_fields = snapshot(tsm.fields)
            pre_count = pre_fields['_next_count'][0]
            eff, _ret = tsm.apply(op, data, idx)
            tsm.tick()
            post_fields = tsm.fields
            inputs = sva_check.sm_inputs(pre_fields, eff,
                                         post_fields, tsm.ex)
            fields, _cond = sva_check.run_steps(
                tsm.ex, ir, bundle, post_fields, True,
                pre_fields, inputs)
            tsm.fields = fields
            post_count = post_fields['_next_count'][0]
            trace.append({
                "op": eff,
                COUNT_KEY: pre_count,
                "pop_accepted": 1 if (eff == POP
                                      and post_count == pre_count - 1)
                else 0,
            })
            t = len(trace) - 1
            n_cycles += 1
            for cprop in bundle.props:
                rec = cprop.record
                if cprop.kind == 'cover':
                    want = ref_hit_at(rec, trace, t)
                    got = fields[cprop.hit_field]
                    sticky[cprop.label] |= want
                    if got != want:
                        disagreements.append(
                            (si, t, cprop.label, 'hit', want, got))
                    got_s = fields[cprop.hitsticky_field]
                    if got_s != sticky[cprop.label]:
                        disagreements.append(
                            (si, t, cprop.label, 'hitsticky',
                             sticky[cprop.label], got_s))
                else:
                    want = ref_bad(rec, trace, t)
                    got = fields[cprop.bad_field]
                    if got != want:
                        disagreements.append(
                            (si, t, cprop.label, 'bad', want, got))
        for cprop in bundle.props:
            res = sva_eval.check_record(cprop.record, trace)
            if cprop.kind == 'cover':
                want = 1 if res["status"] == "hit" else 0
                got = tsm.fields[cprop.hitsticky_field]
            else:
                want = 1 if res["status"] == "violated" else 0
                got = tsm.fields[cprop.bad_field]
            if got != want:
                disagreements.append(
                    (si, len(trace), cprop.label, 'final', want, got))
    print(f"  corpus: {len(seqs)} sequences, {n_cycles} cycles, "
          f"{len(bundle.props)} properties")
    for d in disagreements[:10]:
        print(f"    disagreement: seq {d[0]} cycle {d[1]} "
              f"{d[2]} {d[3]}: evaluator {d[4]} monitor {d[5]}")
    check("zero monitor/evaluator disagreements",
          not disagreements, f"{len(disagreements)} total")

    print()
    if FAILED:
        print(f"SVA MONITOR GATE FAILED: {FAILED}")
        return 1
    print("SVA MONITOR GATE PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
