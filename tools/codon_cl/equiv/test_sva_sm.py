# test_sva_sm.py - gates 2, 3 and 4 of the SVA program
# (Stages 0+1) on the StorageManagerCL proof of concept:
#
#   gate 2 - P1 (pop_needs_count) and P2 (reset_empties_next)
#     evaluate clean over the M3 differential corpus (the six
#     directed sequences of test_sm_ref.py plus a random run),
#     both antecedent covers hit, and each property catches a
#     planted violation at the exact cycle.
#   gate 3 - the harvester collects the four registered
#     properties from the elaborated instance with every leaf
#     validated against the extracted census; a bogus field
#     path, an out-of-range index and an undeclared input are
#     each rejected with a CensusError naming the offender.
#   gate 4 - the two assertions emit as SVA with their labels,
#     |-> / |=> and the disable iff; the text is printed for
#     eyeball verification.
#
# Exit 0 and a PASS line iff every gate holds.

import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import gen_extract  # noqa: E402
import sva  # noqa: E402
import sva_emit  # noqa: E402
import sva_eval  # noqa: E402
import sva_extract  # noqa: E402
from sva_sm_model import OP_POP, OP_RESET  # noqa: E402
from test_sm_ref import (ALLOC, CLEAR, IDLE, POP, RELEASE, RESET,  # noqa: E402
                         WRITE, dut_apply)

PARAMS = {"cfg_depth": 4, "cfg_num_threads": 1,
          "cfg_support_squash_at_idx": 0,
          "cfg_max_write_entries_per_cycle": 1,
          "cfg_entry_factory": lambda: 0}
MODEL_DIR = os.path.expanduser("~/gem5/src/cpu/pyo3/pymtl3")
INPUTS = {"op", "pop_accepted"}
COUNT_KEY = "_next_count[0]"

FAILED = []


def check(name, cond, extra=""):
    if cond:
        print(f"  ok {name}")
    else:
        print(f"  FAIL {name} {extra}")
        FAILED.append(name)


def make_dut():
    return sva_extract.instantiate(
        "sva_sm_model", "StorageManagerSVA", dict(PARAMS), HERE)


def run_trace(seq):
    """Drive one op sequence; return the per-cycle leaf trace
    in the convention documented in sva_sm_model.py."""
    dut = make_dut()
    tr = []
    for op, data, idx in seq:
        pre = dut._next_count[0]
        eff, _ret = dut_apply(dut, op, data, idx)
        dut.sim_tick()
        post = dut._next_count[0]
        tr.append({
            "op": eff,
            COUNT_KEY: pre,
            "pop_accepted": 1 if (eff == POP and post == pre - 1) else 0,
        })
    return tr


# The six directed sequences of test_sm_ref.py's gate.
DIRECTED = [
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


def main():
    assert (POP, RESET) == (OP_POP, OP_RESET), "op code drift"

    # ---------- gate 3a: census + harvest -------------------------
    print("== gate 3: harvest and census validation ==")
    with open(os.path.join(HERE, "sm_pair.json")) as f:
        schema = json.load(f)
    ir = gen_extract.extract(
        schema["model"]["module"], schema["model"]["class"],
        schema["model"]["params"], MODEL_DIR)
    census = sva_extract.census_of(ir)
    print(f"  census: {len(census)} fields")
    top, records = sva_extract.harvest(
        "sva_sm_model", "StorageManagerSVA", dict(PARAMS), HERE,
        census=census, inputs=INPUTS)
    labels = [r.label for r in records]
    check("harvest collects all four properties",
          labels == ["pop_needs_count", "reset_empties_next",
                     "reset_seen", "pop_accepted_seen"], str(labels))
    by_label = {r.label: r for r in records}

    # ---------- gate 3b: bogus leaves are rejected -----------------
    def expect_census_error(name, rec):
        try:
            sva_extract.resolve_records([(rec, "")], census, INPUTS,
                                        top=top)
            check(name, False, "no error raised")
        except sva_extract.CensusError as e:
            check(name, True)
            print(f"      rejected: {e}")

    bogus = sva.PropertyRecord(
        "assert", sva.I(sva.fld(top, "_no_such_field") == 0),
        label="bogus_field")
    expect_census_error("bogus field path rejected", bogus)
    bogus = sva.PropertyRecord(
        "assert", sva.I(sva.fld(top, "_state_count", 7) == 0),
        label="bogus_index")
    expect_census_error("out-of-range index rejected", bogus)
    bogus = sva.PropertyRecord(
        "assert", sva.I(sva.inp("no_such_input") == 0),
        label="bogus_input")
    expect_census_error("undeclared input rejected", bogus)
    bogus = sva.PropertyRecord(
        "assert", sva.I(sva.fld(top, "_state_count") == 0),
        label="bogus_unindexed")
    expect_census_error("unindexed list field rejected", bogus)

    # ---------- gate 2: clean evaluation over the corpus -----------
    print("== gate 2: properties over the M3 corpus ==")
    rng = random.Random(20261201)
    datas = [0, 1, 2, 3, 7, 42, 255, 2**63 - 1]
    weights = [1, 4, 2, 2, 2, 1, 1]
    seqs = list(DIRECTED)
    for _ in range(500):
        seqs.append([(rng.choices(range(7), weights)[0],
                      rng.choice(datas), rng.randrange(4))
                     for _ in range(14)])
    cover_hits = {"reset_seen": 0, "pop_accepted_seen": 0}
    violations = []
    n_cycles = 0
    for i, seq in enumerate(seqs):
        tr = run_trace(seq)
        n_cycles += len(tr)
        for res in sva_eval.evaluate(records, tr):
            if res["kind"] == "assert":
                if res["status"] not in ("ok", "pending"):
                    violations.append((i, res, seq))
            elif res["label"] in cover_hits and res["status"] == "hit":
                cover_hits[res["label"]] += 1
    print(f"  corpus: {len(seqs)} sequences, {n_cycles} cycles")
    check("no assertion violated anywhere on the corpus",
          not violations,
          f"first: {violations[0]}" if violations else "")
    check("reset antecedent covered", cover_hits["reset_seen"] > 0,
          str(cover_hits))
    check("pop_accepted antecedent covered",
          cover_hits["pop_accepted_seen"] > 0, str(cover_hits))

    # ---------- gate 2b: planted violations --------------------------
    print("== gate 2b: planted violations ==")
    # P1: claim an accepted pop on an empty queue.
    tr = run_trace(DIRECTED[5])  # starts with a pop on empty
    cyc = next(c for c, row in enumerate(tr)
               if row["op"] == POP and row[COUNT_KEY] == 0
               and row["pop_accepted"] == 0)
    bad = [dict(r) for r in tr]
    bad[cyc]["pop_accepted"] = 1
    res = sva_eval.check_record(by_label["pop_needs_count"], bad)
    check("P1 catches the planted accepted-pop-from-empty",
          res["status"] == "violated" and res["start"] == cyc,
          f"{res} (cycle {cyc})")
    res = sva_eval.check_record(by_label["pop_needs_count"], tr)
    check("P1 clean on the undoctored trace",
          res["status"] == "ok", str(res))
    # P2: claim a nonzero count the cycle after a reset.
    tr = run_trace(DIRECTED[3])  # reset_partial
    cyc = next(c for c, row in enumerate(tr) if row["op"] == RESET)
    bad = [dict(r) for r in tr]
    bad[cyc + 1][COUNT_KEY] = 1
    res = sva_eval.check_record(by_label["reset_empties_next"], bad)
    check("P2 catches the planted post-reset count",
          res["status"] == "violated" and res["start"] == cyc,
          f"{res} (reset at {cyc})")
    res = sva_eval.check_record(by_label["reset_empties_next"], tr)
    check("P2 clean on the undoctored trace",
          res["status"] == "ok", str(res))

    # ---------- gate 4: SVA emission ----------------------------------
    print("== gate 4: SVA emission ==")
    text = sva_emit.emit(records, "StorageManagerCL")
    print(text)
    check("P1 emitted with label and |->",
          "pop_needs_count: assert property" in text
          and "|->" in text)
    check("P2 emitted with label and |=>",
          "reset_empties_next: assert property" in text
          and "|=>" in text)
    check("disable iff emitted", "disable iff" in text)
    check("covers emitted",
          "reset_seen: cover property" in text
          and "pop_accepted_seen: cover property" in text)

    print()
    if FAILED:
        print(f"SVA SM POC FAILED: {len(FAILED)} check(s): {FAILED}")
        return 1
    print("SVA SM POC PASS (gates 2, 3, 4)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
