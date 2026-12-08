# test_sva_stage4.py - the Stage 4 gates (pymtl3_sva_design.md,
# Stage 4): contracts, probes, and the fragment discipline
# carried through the new paths.
#
#   0. The contract context rule, unit level: Require/Ensure
#      outside a Contract register as Assume/Assert with no
#      contract tag; inside a Contract they carry its name;
#      an explicit-host Contract works outside construct().
#   A. A contract on StorageManagerCL ("sm_boundary"):
#      Require env_pop_legal (the environment issues a pop
#      only on a nonempty queue) and Ensure
#      pop_always_accepted (an issued pop always consumes an
#      entry). The Require is violated on the concrete trace
#      [pop] (non-vacuous). The Ensure is FALSE alone - SAT
#      directed and symbolic, witness replayed - and PROVEN
#      once the Require is conjoined: directed, symbolic at
#      L=3, and on the Stage 3 inductive grid (35 cells,
#      sva_ind 'contract' bundle), with the Assume filter
#      biting somewhere. The dependence control on the grid:
#      the Ensure alone ('contract_noenv') is refused at
#      (pop, qlen 0), SAT of kind BAD.
#   B. Probes: head_idx (layer "DV") over the internal field
#      _next_head[0] on StorageManagerProbed. (i) The probe
#      appears in check_seq's output as a probe observation:
#      series [-1, 0, 0] over [alloc, alloc, pop], agreeing
#      with the concrete evaluation over a simulator trace.
#      (ii) head_idx_valid (head is -1 or a valid slot index),
#      written over prb("head_idx"), is PROVEN directed and
#      symbolic at L=3. (iii) Stripping layer "DV" at harvest
#      makes the property's harvest fail with a CensusError
#      naming the probe and the layer; enabling "DV" works;
#      stripping is silent for records that never reference
#      the probe. Nested probes and duplicate probe names are
#      refused at harvest.
#   C. Fragment discipline through the Stage 4 paths: a
#      Within Ensure and an Until Require, both contract-
#      tagged, are refused loudly by the monitor compiler /
#      invariant generator, exactly as untagged records are.
#   D. Emission: the contract's terms emit grouped under a
#      contract comment (Require as assume, Ensure as
#      assert); contract-less records emit with no contract
#      comment (the Stage 1 output shape is unchanged).
#
# --quick (run_sva.sh under run_all --quick): the inductive
# grid shrinks to qlen=2, as in test_sva_ind.py --quick;
# every other gate runs in full.
#
# Exit 0 and a PASS line iff every gate holds.

import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import z3  # noqa: E402

import check_seq  # noqa: E402
import check_sym  # noqa: E402
import gen_extract  # noqa: E402
import sva  # noqa: E402
import sva_compile  # noqa: E402
import sva_emit  # noqa: E402
import sva_eval  # noqa: E402
import sva_extract  # noqa: E402
import sva_ind  # noqa: E402
import sva_invariant  # noqa: E402
from pymtl3 import Component, DefaultPassGroup, InPort, Bits1  # noqa: E402
from sva import SvaError  # noqa: E402
from test_sm_ref import ALLOC, POP, dut_apply  # noqa: E402
from test_sm_tir import MODEL_DIR, PARAMS as TIR_PARAMS  # noqa: E402
from test_sva_sm import INPUTS, PARAMS as SVA_PARAMS  # noqa: E402
from test_sva_sm import run_trace  # noqa: E402

OPS = check_seq.OPS
OP_BY_NAME = {'idle': 0, 'alloc': 1, 'pop': 2, 'release': 3,
              'write': 4, 'clear': 5, 'reset': 6}
SYM_L = 3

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


def by_label(res, idx):
    return {pr['label']: pr for pr in res[idx]}


def signed(v):
    if isinstance(v, z3.ExprRef):
        v = z3.simplify(v)
        if not isinstance(v, z3.BitVecNumRef):
            return v
        k = v.as_long()
    else:
        k = int(v)
    return k - (1 << 64) if k >= (1 << 63) else k


# ------------------------------------------------------------------
# 0. the context rule
# ------------------------------------------------------------------

class _CtxOutside(Component):
    def construct(s):
        s.x = InPort(Bits1)
        sva.Require(sva.I(sva.inp("a") == 1), label="req_outside")
        sva.Ensure(sva.I(sva.inp("a") == 1), label="ens_outside")


class _CtxInside(Component):
    def construct(s):
        s.x = InPort(Bits1)
        with sva.Contract("ctx_contract"):
            sva.Require(sva.I(sva.inp("a") == 1), label="req_inside")
            sva.Ensure(sva.I(sva.inp("a") == 1), label="ens_inside")


def section_context():
    print("== 0. contract context rule ==")
    for cls, want in [
            (_CtxOutside, [("assume", "req_outside", None),
                           ("assert", "ens_outside", None)]),
            (_CtxInside, [("assume", "req_inside", "ctx_contract"),
                          ("assert", "ens_inside", "ctx_contract")])]:
        dut = cls()
        dut.apply(DefaultPassGroup())
        got = [(r.kind, r.label, r.contract)
               for r, _ in sva_extract.collect(dut)]
        check(f"{cls.__name__}: Require->assume, Ensure->assert, "
              "tag as declared", got == want, str(got))
    dut = _CtxOutside()
    dut.apply(DefaultPassGroup())
    with sva.Contract("harness_contract", host=dut):
        sva.Require(sva.I(sva.inp("b") == 1), label="req_host")
    got = [(r.kind, r.label, r.contract)
           for r, _ in sva_extract.collect(dut)]
    check("explicit-host Contract registers on the host",
          ("assume", "req_host", "harness_contract") in got,
          str(got))
    try:
        with sva.Contract("no_host"):
            pass
        check("Contract without a host outside construct() "
              "raises", False, "no error")
    except SvaError:
        check("Contract without a host outside construct() "
              "raises", True)


# ------------------------------------------------------------------
# A. the SM contract
# ------------------------------------------------------------------

def section_contract(schema, ref, census, quick):
    print("== A. contract sm_boundary on StorageManagerCL ==")
    top, records = sva_extract.harvest(
        "sva_sm_contract", "StorageManagerContract",
        dict(SVA_PARAMS), HERE, census=census, inputs=INPUTS)
    got = [(r.kind, r.label, r.contract) for r in records]
    check("harvest: Require/Ensure with the contract tag",
          got == [("assume", "env_pop_legal", "sm_boundary"),
                  ("assert", "pop_always_accepted", "sm_boundary")],
          str(got))
    req = records[0]
    ens = records[1]

    # The Require is a real obligation: violated by [pop].
    ev = sva_eval.check_record(req, run_trace([(POP, 0, 0)]))
    check("Require VIOLATED on the concrete trace [pop]",
          ev["status"] == "violated" and ev["start"] == 0, str(ev))
    ev = sva_eval.check_record(
        req, run_trace([(ALLOC, 1, 0), (POP, 0, 0)]))
    check("Require holds on [alloc, pop]",
          ev["status"] == "ok", str(ev))

    def bundle_of(recs):
        b = sva_compile.compile_records(recs)
        ir = fresh_ir()
        b.augment(ir)
        return ir, b

    # Dependence, directed: the Ensure alone is SAT on [pop].
    ir, b = bundle_of([ens])
    res = check_seq.run_sequence(schema, ir, ref, ['pop'],
                                 schema['model']['module'],
                                 schema['model']['class'], sva=b)
    pr = by_label(res, 3)['pop_always_accepted']
    check("directed: Ensure alone is SAT on [pop]",
          pr['status'] == 'SAT', str(pr))
    if pr['status'] == 'SAT':
        w = pr['inputs']
        ev = sva_eval.check_record(
            ens, run_trace([(POP, w[0][0], w[0][1])]))
        check("directed: Ensure witness replays, violated at "
              "cycle 0", ev["status"] == "violated"
              and ev["start"] == 0, str(ev))
    # With the Require conjoined: proven; the Require's own
    # verdict tracks the environment's behaviour.
    ir, b = bundle_of(records)
    mm, mc = schema['model']['module'], schema['model']['class']
    res = check_seq.run_sequence(schema, ir, ref,
                                 ['pop', 'alloc', 'pop'], mm, mc,
                                 sva=b)
    p = by_label(res, 3)
    check("directed [pop, alloc, pop]: Ensure proven under "
          "the Require",
          p['pop_always_accepted']['status'] == 'UNSAT', str(p))
    check("directed [pop, alloc, pop]: Require VIOLATED",
          p['env_pop_legal']['status'] == 'VIOLATED', str(p))
    res = check_seq.run_sequence(schema, ir, ref,
                                 ['alloc', 'pop'], mm, mc, sva=b)
    p = by_label(res, 3)
    check("directed [alloc, pop]: Ensure proven",
          p['pop_always_accepted']['status'] == 'UNSAT', str(p))
    check("directed [alloc, pop]: Require HOLDS",
          p['env_pop_legal']['status'] == 'HOLDS', str(p))

    # Dependence, symbolic at L=3.
    ir, b = bundle_of([ens])
    res = check_sym.run_symbolic(schema, ir, ref, SYM_L, sva=b)
    pr = by_label(res, 4)['pop_always_accepted']
    check(f"symbolic L={SYM_L}: Ensure alone is SAT",
          pr['status'] == 'SAT', str(pr))
    if pr['status'] == 'SAT':
        opnames, w = pr['witness']
        seq = [(OP_BY_NAME[opnames[c]], w[c][0], w[c][1])
               for c in range(SYM_L)]
        ev = sva_eval.check_record(ens, run_trace(seq))
        check("symbolic: Ensure witness replays, violated",
              ev["status"] == "violated", str(ev))
    ir, b = bundle_of(records)
    res = check_sym.run_symbolic(schema, ir, ref, SYM_L, sva=b)
    p = by_label(res, 4)
    check(f"symbolic L={SYM_L}: Ensure proven under the "
          "Require", p['pop_always_accepted']['status'] == 'UNSAT',
          str(p))
    check(f"symbolic L={SYM_L}: Require VIOLATED (non-vacuous)",
          p['env_pop_legal']['status'] == 'VIOLATED', str(p))

    # Inductive grid, reusing the Stage 3 driver.
    ir, bundle, minv, base_keys = sva_ind.build_bundle(
        schema, 'contract')
    qlens = [2] if quick else range(5)
    cells, total_filtered = [], 0
    for opname in OPS:
        for qlen in qlens:
            t0 = time.time()
            status, kind, model, wit, stats = \
                sva_ind.run_inductive_sva(
                    schema, ir, ref, bundle, minv, base_keys,
                    only_op=opname, only_qlen=qlen)
            total_filtered += stats['filtered']
            cells.append((opname, qlen, status, kind))
            print(f"    cell contract op={opname} qlen={qlen}: "
                  f"{status} {kind or ''} "
                  f"[{time.time() - t0:.1f}s filtered="
                  f"{stats['filtered']}]", flush=True)
    bad = [c for c in cells if c[2] != 'UNSAT']
    check(f"inductive grid: contract proven ({len(cells)} "
          "cells UNSAT)", not bad, f"failing: {bad}")
    if not quick:
        check("inductive grid: the Require filter removed "
              "paths somewhere (non-vacuous)",
              total_filtered > 0, f"total {total_filtered}")
    # Dependence control: no Require -> refused at (pop, 0).
    ir, bundle, minv, base_keys = sva_ind.build_bundle(
        schema, 'contract_noenv')
    status, kind, model, wit, _st = sva_ind.run_inductive_sva(
        schema, ir, ref, bundle, minv, base_keys,
        only_op='pop', only_qlen=0)
    check("inductive control: Ensure alone refused at "
          "(pop, qlen 0)", status == 'SAT' and kind
          and kind.startswith('BAD'), f"{status} {kind}")
    if status == 'SAT':
        sva_ind.describe_witness(kind, model, wit)
        ev = sva_eval.check_record(ens, run_trace([(POP, 0, 0)]))
        check("inductive control: witness replays - violated "
              "at cycle 0", ev["status"] == "violated"
              and ev["start"] == 0, str(ev))


# ------------------------------------------------------------------
# B. probes
# ------------------------------------------------------------------

def section_probes(schema, ref, census):
    print("== B. probes: head_idx (layer DV) ==")
    top, records, probes = sva_extract.harvest_all(
        "sva_sm_contract", "StorageManagerProbed",
        dict(SVA_PARAMS), HERE, census=census, inputs=INPUTS)
    check("harvest: the probe is collected with its layer",
          [(p.name, p.layer) for p in probes]
          == [("head_idx", "DV")], str(probes))
    check("resolution substitutes the probe (no probe leaf "
          "remains)", '"probe"' not in json.dumps(
              sva.to_dict(records[0])),
          json.dumps(sva.to_dict(records[0]))[:120])

    # (i) probe observations in the checker's output.
    ir = fresh_ir()
    res = check_seq.run_sequence(
        schema, ir, ref, ['alloc', 'alloc', 'pop'],
        schema['model']['module'], schema['model']['class'],
        probes=probes)
    check("probe run: pair still UNSAT", res[0] == 'UNSAT',
          res[0])
    pr = res[3][0]
    check("probe result is tagged as a probe observation",
          pr['name'] == 'head_idx' and pr['layer'] == 'DV'
          and pr['kind'] == 'probe', str({k: pr[k] for k in
                                          ('name', 'layer',
                                           'kind')}))
    series = [[signed(v) for v in s] for s in pr['series']]
    check("probe series over [alloc, alloc, pop] is "
          "[-1, 0, 0]", [-1, 0, 0] in series, str(series))
    # The same values from the concrete simulator trace.
    dut = sva_extract.instantiate(
        "sva_sm_contract", "StorageManagerProbed",
        dict(SVA_PARAMS), HERE)
    tr = []
    for op, data, idx in [(ALLOC, 10, 0), (ALLOC, 20, 0),
                          (POP, 0, 0)]:
        pre_head = dut._next_head[0]
        pre_cnt = dut._next_count[0]
        eff, _ret = dut_apply(dut, op, data, idx)
        dut.sim_tick()
        post_cnt = dut._next_count[0]
        tr.append({"op": eff, "_next_head[0]": pre_head,
                   "_next_count[0]": pre_cnt,
                   "pop_accepted": 1 if (eff == POP
                                         and post_cnt == pre_cnt - 1)
                   else 0})
    vals = [sva_eval.eval_expr(probes[0].expr, tr, c)
            for c in range(len(tr))]
    check("concrete probe values agree: [-1, 0, 0]",
          vals == [-1, 0, 0], str(vals))

    # (ii) the property over the probe is proven.
    def bundle_of(recs):
        b = sva_compile.compile_records(recs)
        ir = fresh_ir()
        b.augment(ir)
        return ir, b

    ir, b = bundle_of(records)
    mm, mc = schema['model']['module'], schema['model']['class']
    for seq in (['alloc', 'alloc', 'pop'], ['pop'],
                ['alloc', 'reset', 'alloc']):
        res = check_seq.run_sequence(schema, ir, ref, seq, mm,
                                     mc, sva=b)
        st = by_label(res, 3)['head_idx_valid']['status']
        check(f"directed {seq}: head_idx_valid proven",
              st == 'UNSAT', st)
    res = check_sym.run_symbolic(schema, ir, ref, SYM_L, sva=b)
    st = by_label(res, 4)['head_idx_valid']['status']
    check(f"symbolic L={SYM_L}: head_idx_valid proven",
          st == 'UNSAT', st)

    # (iii) layer stripping.
    try:
        sva_extract.harvest_all(
            "sva_sm_contract", "StorageManagerProbed",
            dict(SVA_PARAMS), HERE, census=census, inputs=INPUTS,
            layers={"SIM"})
        check("stripping layer DV fails the harvest", False,
              "no error raised")
    except sva_extract.CensusError as e:
        msg = str(e)
        check("stripping layer DV fails the harvest, naming "
              "the probe and the layer",
              "head_idx" in msg and "DV" in msg, msg)
    _t, _r, p_ok = sva_extract.harvest_all(
        "sva_sm_contract", "StorageManagerProbed",
        dict(SVA_PARAMS), HERE, census=census, inputs=INPUTS,
        layers={"DV"})
    check("harvest with DV enabled succeeds",
          [p.name for p in p_ok] == ["head_idx"], str(p_ok))
    # Stripping is silent when nothing references the probe:
    # resolve the PoC records against a table where head_idx
    # is stripped - they never mention it.
    _top_poc, poc_records = sva_extract.harvest(
        "sva_sm_model", "StorageManagerSVA", dict(SVA_PARAMS),
        HERE, census=census, inputs=INPUTS)
    try:
        sva_extract.resolve_records(
            [(poc_records[0], "")], census, INPUTS,
            stripped_probes={"head_idx": "DV"},
            enabled_layers={"SIM"})
        check("stripping is silent for unreferencing records",
              True)
    except sva_extract.CensusError as e:
        check("stripping is silent for unreferencing records",
              False, str(e))
    # Nested probes and duplicate names are refused.
    nested = sva.ProbeRecord("outer", sva.prb("inner"))
    try:
        sva_extract.probe_tables([(nested, "")], census, INPUTS)
        check("a probe over a probe is refused", False,
              "no error raised")
    except SvaError as e:
        check("a probe over a probe is refused",
              "nested" in str(e), str(e))
    dup = [sva.ProbeRecord("head_idx", sva.Const(0)),
           sva.ProbeRecord("head_idx", sva.Const(1))]
    try:
        sva_extract.probe_tables([(dup[0], ""), (dup[1], "")],
                                 census, INPUTS)
        check("duplicate probe names are refused", False,
              "no error raised")
    except SvaError as e:
        check("duplicate probe names are refused",
              "duplicate" in str(e), str(e))


# ------------------------------------------------------------------
# C. fragment discipline through the Stage 4 paths
# ------------------------------------------------------------------

def section_fragment(census, top):
    print("== C. fragment discipline (contract-tagged) ==")

    def resolve(rec):
        return sva_extract.resolve_records(
            [(rec, "")], census, INPUTS, top=top)[0]

    count = sva.fld(top, "_next_count", 0)
    op = sva.inp("op")
    cases = {
        'Within Ensure': sva.PropertyRecord(
            "assert", sva.S(op == 6).within(sva.S(count == 0)),
            label="within_ensure", contract="sm_boundary"),
        'Until Require': sva.PropertyRecord(
            "assume", sva.I(count > 0).until(sva.I(op == 6)),
            label="until_require", contract="sm_boundary"),
    }
    for name, rec in cases.items():
        try:
            b = sva_compile.compile_records([resolve(rec)])
            sva_invariant.MonitorInvariant(b, INPUTS)
            check(f"C: {name} refused loudly", False,
                  "compiled without an error")
        except SvaError as e:
            check(f"C: {name} refused loudly", True)
            print(f"    {name}: {e}")


# ------------------------------------------------------------------
# D. emission grouping
# ------------------------------------------------------------------

def section_emit(census):
    print("== D. emission grouping ==")
    _top, records = sva_extract.harvest(
        "sva_sm_contract", "StorageManagerContract",
        dict(SVA_PARAMS), HERE, census=census, inputs=INPUTS)
    text = sva_emit.emit(records, "StorageManagerCL")
    check("contract terms grouped under a contract comment",
          "// contract sm_boundary" in text)
    check("Require emits as assume property",
          "env_pop_legal: assume property" in text)
    check("Ensure emits as assert property",
          "pop_always_accepted: assert property" in text)
    _t2, poc = sva_extract.harvest(
        "sva_sm_model", "StorageManagerSVA", dict(SVA_PARAMS),
        HERE, census=census, inputs=INPUTS)
    text2 = sva_emit.emit(poc, "StorageManagerCL")
    check("contract-less records emit with no contract "
          "comment (Stage 1 shape unchanged)",
          "contract" not in text2)


def main():
    quick = '--quick' in sys.argv
    with open(os.path.join(HERE, "sm_pair.json")) as f:
        schema = json.load(f)
    ref = check_seq.RefEncoder(
        os.path.join(HERE, schema['reference']['llvm_ir']),
        schema['reference']['step'])
    census = sva_extract.census_of(fresh_ir())

    section_context()
    section_contract(schema, ref, census, quick)
    section_probes(schema, ref, census)
    _top, _recs = sva_extract.harvest(
        "sva_sm_model", "StorageManagerSVA", dict(SVA_PARAMS),
        HERE, census=census, inputs=INPUTS)
    section_fragment(census, _top)
    section_emit(census)

    print()
    if FAILED:
        print(f"SVA STAGE 4 GATE FAILED: {len(FAILED)} "
              f"check(s): {FAILED}")
        return 1
    print("SVA STAGE 4 GATE PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
