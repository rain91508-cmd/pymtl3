# test_sva_proof.py - the Stage 2 proof gates for the SVA
# monitors on StorageManagerCL (pymtl3_sva_design.md):
#
#   A. Directed layer (check_seq.run_sequence with sva): the
#      pair verdict stays UNSAT on all six sm_pair.json
#      sequences, P1 (pop_needs_count) and P2
#      (reset_empties_next) are PROVEN (assert verdict UNSAT)
#      on each, and each antecedent Cover is COVERED on at
#      least one sequence (the vacuity discipline).
#   B. Symbolic layer (check_sym.run_symbolic with sva) at
#      L=3 - the run_m3.sh full symbolic bound: pair UNSAT,
#      P1 and P2 PROVEN over ALL op sequences of length 3,
#      both covers COVERED.
#   C. Planted violations (directed): P1' (an accepted pop
#      implies count > 1) on [alloc, pop] and P2' (reset
#      implies count == 0 after ##2) on
#      [alloc, reset, alloc, idle] must come back SAT, and
#      each witness must replay in the PyMTL3 simulator with
#      the concrete evaluator naming the failing cycle.
#   D. Assume machinery: P3 (an issued pop implies count > 0)
#      is false on its own - SAT on [pop, alloc, pop], and
#      SAT symbolically at L=3 - but PROVEN once A1 (the same
#      statement as an Assume) is conjoined, in both layers;
#      A1 itself reports VIOLATED on the offending inputs and
#      HOLDS on the legal sequence [alloc, pop].
#
# Exit 0 and a PASS line iff every gate holds.

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import check_seq  # noqa: E402
import check_sym  # noqa: E402
import gen_extract  # noqa: E402
import sva  # noqa: E402
import sva_compile  # noqa: E402
import sva_eval  # noqa: E402
import sva_extract  # noqa: E402
from sva_sm_model import OP_RESET  # noqa: E402
from test_sm_ref import (ALLOC, CLEAR, IDLE, POP, RELEASE,  # noqa: E402
                         RESET, WRITE)
from test_sm_tir import MODEL_DIR, PARAMS as TIR_PARAMS  # noqa: E402
from test_sva_sm import INPUTS, PARAMS as SVA_PARAMS  # noqa: E402
from test_sva_sm import run_trace  # noqa: E402

OP_BY_NAME = {'idle': IDLE, 'alloc': ALLOC, 'pop': POP,
              'release': RELEASE, 'write': WRITE, 'clear': CLEAR,
              'reset': RESET}
SYM_L = 3  # the run_m3.sh full symbolic bound

FAILED = []


def check(name, cond, extra=""):
    if cond:
        print(f"  ok {name}")
    else:
        print(f"  FAIL {name} {extra}")
        FAILED.append(name)


def fresh_ir():
    return gen_extract.extract("o3.storage_manager_cl",
                               "StorageManagerCL", TIR_PARAMS,
                               MODEL_DIR)


def props_by_label(res, idx):
    return {pr['label']: pr for pr in res[idx]}


def main():
    with open(os.path.join(HERE, "sm_pair.json")) as f:
        schema = json.load(f)
    mm = schema['model']['module']
    mc = schema['model']['class']
    ref = check_seq.RefEncoder(
        os.path.join(HERE, schema['reference']['llvm_ir']),
        schema['reference']['step'])

    ir0 = fresh_ir()
    census = sva_extract.census_of(ir0)
    top, records = sva_extract.harvest(
        "sva_sm_model", "StorageManagerSVA", dict(SVA_PARAMS),
        HERE, census=census, inputs=INPUTS)

    def bundle_of(recs):
        b = sva_compile.compile_records(recs)
        ir = fresh_ir()
        b.augment(ir)
        return ir, b

    def resolve(rec):
        return sva_extract.resolve_records(
            [(rec, "")], census, INPUTS, top=top)[0]

    count = sva.fld(top, "_next_count", 0)
    op = sva.inp("op")

    # ---------- A. directed proofs ------------------------------
    print("== A. directed layer: P1/P2 proven, covers hit ==")
    ir, bundle = bundle_of(records)
    covered = {"reset_seen": False, "pop_accepted_seen": False}
    for seq in schema['sequences']:
        res = check_seq.run_sequence(schema, ir, ref, seq['ops'],
                                     mm, mc, sva=bundle)
        props = props_by_label(res, 3)
        check(f"{seq['name']}: pair UNSAT", res[0] == 'UNSAT',
              res[0])
        check(f"{seq['name']}: P1 proven",
              props['pop_needs_count']['status'] == 'UNSAT',
              str(props.get('pop_needs_count')))
        check(f"{seq['name']}: P2 proven",
              props['reset_empties_next']['status'] == 'UNSAT',
              str(props.get('reset_empties_next')))
        for lbl in covered:
            if props[lbl]['status'] == 'COVERED':
                covered[lbl] = True
    check("reset_seen covered on >= 1 directed sequence",
          covered["reset_seen"])
    check("pop_accepted_seen covered on >= 1 directed sequence",
          covered["pop_accepted_seen"])

    # ---------- B. symbolic proofs at L=3 ------------------------
    print(f"== B. symbolic layer at L={SYM_L}: P1/P2 proven ==")
    ir, bundle = bundle_of(records)
    res = check_sym.run_symbolic(schema, ir, ref, SYM_L,
                                 sva=bundle)
    props = props_by_label(res, 4)
    check("symbolic pair UNSAT", res[0] == 'UNSAT', res[0])
    check("symbolic P1 proven",
          props['pop_needs_count']['status'] == 'UNSAT',
          str(props.get('pop_needs_count')))
    check("symbolic P2 proven",
          props['reset_empties_next']['status'] == 'UNSAT',
          str(props.get('reset_empties_next')))
    check("symbolic reset_seen covered",
          props['reset_seen']['status'] == 'COVERED',
          str(props.get('reset_seen')))
    check("symbolic pop_accepted_seen covered",
          props['pop_accepted_seen']['status'] == 'COVERED',
          str(props.get('pop_accepted_seen')))

    # ---------- C. planted violations ----------------------------
    print("== C. planted violations: SAT + simulator replay ==")
    p1_bad = resolve(sva.PropertyRecord(
        "assert",
        sva.I(sva.inp("pop_accepted")).implies(sva.I(count > 1)),
        label="pop_gt1_planted"))
    ir, bundle = bundle_of([p1_bad])
    res = check_seq.run_sequence(schema, ir, ref,
                                 ['alloc', 'pop'], mm, mc,
                                 sva=bundle)
    pr = props_by_label(res, 3)['pop_gt1_planted']
    check("P1' (accepted pop implies count > 1) is SAT",
          pr['status'] == 'SAT', str(pr))
    if pr['status'] == 'SAT':
        w = pr['inputs']
        seq = [(ALLOC, w[0][0], w[0][1]), (POP, w[1][0], w[1][1])]
        ev = sva_eval.check_record(p1_bad, run_trace(seq))
        check("P1' witness replays: violated at cycle 1",
              ev["status"] == "violated" and ev["start"] == 1,
              str(ev))

    p2_bad = resolve(sva.PropertyRecord(
        "assert",
        sva.S(op == OP_RESET).implies(
            sva.S(count == 0).delay(2)),
        label="reset_empties_2_planted"))
    ir, bundle = bundle_of([p2_bad])
    res = check_seq.run_sequence(
        schema, ir, ref, ['alloc', 'reset', 'alloc', 'idle'],
        mm, mc, sva=bundle)
    pr = props_by_label(res, 3)['reset_empties_2_planted']
    check("P2' (reset implies count == 0 after ##2) is SAT",
          pr['status'] == 'SAT', str(pr))
    if pr['status'] == 'SAT':
        w = pr['inputs']
        names = ['alloc', 'reset', 'alloc', 'idle']
        seq = [(OP_BY_NAME[names[c]], w[c][0], w[c][1])
               for c in range(4)]
        ev = sva_eval.check_record(p2_bad, run_trace(seq))
        check("P2' witness replays: violated at cycle 1",
              ev["status"] == "violated" and ev["start"] == 1,
              str(ev))

    # ---------- D. the Assume machinery --------------------------
    print("== D. Assume: P3 only provable under A1 ==")
    stmt = lambda: sva.I(op == POP).implies(sva.I(count > 0))  # noqa: E731
    a1 = resolve(sva.PropertyRecord("assume", stmt(),
                                    label="pop_assume"))
    p3 = resolve(sva.PropertyRecord("assert", stmt(),
                                    label="pop_issued_needs_count"))

    ir, bundle = bundle_of([p3])
    res = check_seq.run_sequence(schema, ir, ref,
                                 ['pop', 'alloc', 'pop'], mm, mc,
                                 sva=bundle)
    pr = props_by_label(res, 3)['pop_issued_needs_count']
    check("P3 alone is SAT on [pop, alloc, pop]",
          pr['status'] == 'SAT', str(pr))
    if pr['status'] == 'SAT':
        w = pr['inputs']
        names = ['pop', 'alloc', 'pop']
        seq = [(OP_BY_NAME[names[c]], w[c][0], w[c][1])
               for c in range(3)]
        ev = sva_eval.check_record(p3, run_trace(seq))
        check("P3 witness replays: violated at cycle 0",
              ev["status"] == "violated" and ev["start"] == 0,
              str(ev))

    ir, bundle = bundle_of([a1, p3])
    res = check_seq.run_sequence(schema, ir, ref,
                                 ['pop', 'alloc', 'pop'], mm, mc,
                                 sva=bundle)
    props = props_by_label(res, 3)
    check("under A1: P3 proven on [pop, alloc, pop]",
          props['pop_issued_needs_count']['status'] == 'UNSAT',
          str(props))
    check("A1 itself VIOLATED on [pop, alloc, pop]",
          props['pop_assume']['status'] == 'VIOLATED', str(props))
    res = check_seq.run_sequence(schema, ir, ref,
                                 ['alloc', 'pop'], mm, mc,
                                 sva=bundle)
    props = props_by_label(res, 3)
    check("on [alloc, pop]: A1 HOLDS",
          props['pop_assume']['status'] == 'HOLDS', str(props))
    check("on [alloc, pop]: P3 proven",
          props['pop_issued_needs_count']['status'] == 'UNSAT',
          str(props))

    ir, bundle = bundle_of([p3])
    res = check_sym.run_symbolic(schema, ir, ref, SYM_L, sva=bundle)
    pr = props_by_label(res, 4)['pop_issued_needs_count']
    check(f"symbolic L={SYM_L}: P3 alone is SAT",
          pr['status'] == 'SAT', str(pr))
    if pr['status'] == 'SAT':
        opnames, w = pr['witness']
        seq = [(OP_BY_NAME[opnames[c]], w[c][0], w[c][1])
               for c in range(SYM_L)]
        ev = sva_eval.check_record(p3, run_trace(seq))
        check("symbolic P3 witness replays: violated",
              ev["status"] == "violated", str(ev))

    ir, bundle = bundle_of([a1, p3])
    res = check_sym.run_symbolic(schema, ir, ref, SYM_L,
                                 sva=bundle)
    props = props_by_label(res, 4)
    check(f"symbolic L={SYM_L}: under A1, P3 proven",
          props['pop_issued_needs_count']['status'] == 'UNSAT',
          str(props))
    check(f"symbolic L={SYM_L}: A1 VIOLATED (non-vacuous)",
          props['pop_assume']['status'] == 'VIOLATED', str(props))

    print()
    if FAILED:
        print(f"SVA PROOF GATE FAILED: {len(FAILED)} check(s): "
              f"{FAILED}")
        return 1
    print("SVA PROOF GATE PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
