#!/usr/bin/env python3
"""sva_ind.py - the Stage 3 inductive proof for SVA
properties on the M3 pair (pymtl3_sva_design.md, Stage 3):
the StorageManagerCL properties compiled to TIR monitors
(sva_compile.py) are proved for ALL op-sequence lengths at
the schema configuration, by induction over the coupling
invariant of check_ind.py conjoined with the generated
monitor clauses of sva_invariant.py.

    base: the reset state satisfies the model invariant and
          the monitor clauses (concrete check; at reset the
          provenance clauses are vacuous - age is 0 - and
          bad is 0).
    step: from ANY state satisfying model invariant +
          monitor clauses, one symbolic-op cycle (check_ind's
          issue/tick/step/observe machinery, plus the monitor
          steps of Stage 2) produces equal observations, a
          state pair satisfying the model invariant again,
          monitor clauses again (post-state ghosts are the
          pre-step state and the shifted pre-state ghosts),
          and every Assert monitor's bad still 0.

Assume records are the step's per-cycle legality: a path
whose cycle makes an Assume monitor's bad become 1 is
outside the assumed environment and is filtered from the
step (counted in the run's stats, never silently), exactly
as check_ind's `legal` filters out-of-range writes. All
verdicts for a bundle carrying Assumes are therefore
conditional on the assumed environment - the same claim the
bounded layers make. A bundle WITHOUT Assumes adds no
filter, and its OBS/INV legs are the pair's unconditional
ones plus the monitor obligations.

The step's seed is checked SAT before any proof is
attempted: an infeasible invariant+clauses+chain assumption
would make every UNSAT vacuous, so INFEASIBLE is a checker
alarm (exit 2), never a proof. The planted-violation
controls (test_sva_ind.py) are the second guard: a false
property must come back SAT here.

Covers are bounded-only by design (Stage 2): they are
excluded from the inductive bundle, with a note printed.

Exit status: 0 = proven for all lengths, 3 = counterexample
(SAT) or base fail, 2 = infeasible seed / usage failure.
"""

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import z3

import check_equiv
import check_ind
import check_seq
import check_sym
import extract
import sm_invariant
import sva
import sva_check
import sva_compile
import sva_extract
import sva_invariant
import tir

OPS = check_seq.OPS
DEPTH = check_seq.DEPTH
NSTATE = check_seq.NSTATE
REF_INIT_STATE = check_seq.REF_INIT_STATE
_and = check_seq._and
_infeasible = check_sym._infeasible
ref_step_multi = check_sym.ref_step_multi
merge_all = check_sym.merge_all

INPUTS = {'op', 'pop_accepted'}


def run_inductive_sva(schema, ir, ref, bundle, minv, base_keys,
                      only_op=None, only_qlen=None):
    """One inductive step (or, with only_op/only_qlen, one
    grid cell of it) for the monitor bundle. Returns
    (status, kind, model, witness, stats): status is UNSAT
    (the cell is proven), SAT (counterexample of the given
    kind: OBS / INV / BAD:<label> / MON / ENVELOPE via ...),
    BASE_FAIL, or INFEASIBLE (vacuous seed)."""
    ex = tir.Executor(symbolic=True)
    initial = ir.initial_fields()
    stats = {'filtered': 0, 'ghost_audits': 0}

    # --- base case ---
    base_fields = check_seq.sym_fields(ex, initial)
    base_ref = [z3.BitVecVal(v, 64) for v in REF_INIT_STATE]
    if not z3.is_true(z3.simplify(
            sm_invariant.inv_formula(base_fields, base_ref))):
        return ('BASE_FAIL', 'model', None, None, stats)
    pad = [base_fields] * minv.n_ghosts
    pad_ref = [base_ref] * minv.n_ghosts
    if not z3.is_true(z3.simplify(
            minv.formula(base_fields, base_ref, pad, pad_ref))):
        return ('BASE_FAIL', 'monitor', None, None, stats)
    print("  base: model invariant and monitor clauses hold "
          "at reset", flush=True)

    # --- seed: an arbitrary state satisfying model invariant
    # + monitor clauses + the provenance chain ---
    fields = check_ind.sym_init_fields(ex, initial)
    rstate = [z3.BitVec(f'r_{i}', 64) for i in range(NSTATE)]
    chain_cond, audits, ghosts, grefs = sva_invariant.ghost_chain(
        ex, ir, minv, fields, rstate, sva_check.sm_inputs,
        base_keys)
    stats['ghost_audits'] = len(audits)
    inv0 = _and(sm_invariant.inv_formula(fields, rstate),
                minv.formula(fields, rstate, ghosts, grefs),
                chain_cond)
    if only_qlen is not None:
        inv0 = _and(inv0, rstate[8] == only_qlen,
                    rstate[13] == DEPTH - only_qlen)
    seed = z3.Solver()
    seed.add(inv0)
    if seed.check() != z3.sat:
        return ('INFEASIBLE', None, None, None, stats)
    op_c, data_c, idx_c = (z3.BitVec('op_0', 64),
                           z3.BitVec('data_0', 64),
                           z3.BitVec('idx_0', 64))
    legal = _and(op_c >= 0, op_c <= 6,
                 z3.Implies(op_c == OPS['write'],
                            _and(idx_c >= 0, idx_c < DEPTH)))
    entries = [{'fields': fields, 'cond': inv0,
                'ref_state': rstate, 'ref_cond': True,
                'obs': [], 'ret': None, 'robs': None,
                'pre_fields': fields, 'pre_ref': rstate,
                'ghosts': ghosts, 'grefs': grefs}]
    wit = (op_c, data_c, idx_c, fields, rstate, ghosts, grefs,
           minv)
    step_audits = list(audits)
    nxt = []
    branches = [(n, c) for n, c in OPS.items()
                if only_op is None or n == only_op]
    for e in entries:
        for opname, opcode in branches:
            t_branch = time.time()
            bc = _and(e['cond'], op_c == opcode)
            if _infeasible(bc):
                continue
            drop_mark = len(ex.dropped)
            issued = []
            if opname == 'alloc':
                rdy_out = extract.call_method(
                    ex, ir, [(e['fields'], bc)], 'alloc', 'rdy',
                    [])
                for f, cc, rdy in rdy_out:
                    tr = ex.truth(rdy)
                    tc = _and(cc, tr)
                    if not _infeasible(tc):
                        for f2, c2, ret in extract.call_method(
                                ex, ir, [(f, tc)], 'alloc',
                                'method', [ex.const(0), data_c]):
                            issued.append((f2, c2, OPS['alloc'],
                                           ret))
                    nc = _and(cc, z3.Not(tr)
                              if not isinstance(tr, bool)
                              else (not tr))
                    if not _infeasible(nc):
                        issued.append((f, nc, OPS['idle'],
                                       ex.const(0)))
            elif opname == 'idle':
                issued.append((e['fields'], bc, OPS['idle'],
                               ex.const(0)))
            else:
                ifc, args = {
                    'pop': ('pop_front', [ex.const(0)]),
                    'release': ('release_head', [ex.const(0)]),
                    'write': ('write_entry', [idx_c, data_c]),
                    'clear': ('clear', [ex.const(0)]),
                    'reset': ('reset_storage', [ex.const(0)]),
                }[opname]
                for f, cc, _ret in extract.call_method(
                        ex, ir, [(e['fields'], bc)], ifc,
                        'method', args):
                    issued.append((f, cc, OPS[opname],
                                   ex.const(0)))
            for f, cc, ref_op, ret in issued:
                tf, tc_list = extract.run_tick(ex, ir, [f],
                                               reset=False,
                                               conds=[cc])
                for f2, c_tick in zip(tf, tc_list):
                    cond2 = c_tick
                    if _infeasible(cond2):
                        continue
                    # the cycle's monitor steps (Stage 2's
                    # integration: pre-issue row, effective op,
                    # post-tick state)
                    inputs = sva_check.sm_inputs(
                        e['fields'], ref_op, f2, ex)
                    f2, cond2 = sva_check.run_steps(
                        ex, ir, bundle, f2, cond2, e['fields'],
                        inputs)
                    if _infeasible(cond2):
                        continue
                    # Assume legality filter: paths whose
                    # cycle breaks an Assume leave the assumed
                    # environment - counted, never silent.
                    keep = True
                    for ap in bundle.props:
                        if ap.kind != 'assume':
                            continue
                        bad_t = _and(cond2,
                                     f2[ap.bad_field] != 0)
                        s_bad = z3.Solver()
                        s_bad.add(bad_t)
                        if s_bad.check() == z3.sat:
                            stats['filtered'] += 1
                            cond2 = _and(cond2,
                                         f2[ap.bad_field] == 0)
                            if _infeasible(cond2):
                                keep = False
                                break
                    if not keep:
                        continue
                    rs, robs, rcond = ref_step_multi(
                        ref, e['ref_state'], ref_op, data_c, idx_c,
                        _and(legal, cond2))
                    nxt.append({
                        'fields': f2, 'cond': cond2, 'ret': ret,
                        'ref_state': rs,
                        'ref_cond': _and(e['ref_cond'], rcond),
                        'obs': e['obs'],
                        'robs': robs + [z3.BitVecVal(1, 64)] * DEPTH,
                        'pre_fields': e['pre_fields'],
                        'pre_ref': e['pre_ref'],
                        'ghosts': e['ghosts'],
                        'grefs': e['grefs']})
            for d in ex.dropped[drop_mark:]:
                step_audits.append((bc, d, opname))
            print(f"  branch {opname}: executed "
                  f"[{time.time() - t_branch:.1f}s]", flush=True)
    entries = merge_all(nxt)
    if not entries:
        if stats['filtered']:
            # Every path of this cell was filtered by an
            # Assume: the cell's op is environment-illegal
            # from every invariant state of the cell (e.g.
            # pop at qlen 0 under A1). The step is vacuous
            # for this cell - proven, under the assumption,
            # with nothing to check.
            print("  step: all paths filtered by the Assume "
                  "legality (vacuous cell)", flush=True)
            return ('UNSAT', 'VACUOUS', None, None, stats)
        raise AssertionError("all paths died in the step cycle")
    drop_mark = len(ex.dropped)
    observed = []
    for e in entries:
        for e3, dobs in check_seq.dut_observe(ex, ir, e):
            e3['ref_state'] = e['ref_state']
            e3['ref_cond'] = e['ref_cond']
            e3['obs'] = e['obs'] + [(dobs, e['robs'])]
            observed.append(e3)
    for d in ex.dropped[drop_mark:]:
        step_audits.append((inv0, d, 'observe'))
    entries = merge_all(observed)
    print(f"  step: {len(entries)} entr"
          f"{'y' if len(entries) == 1 else 'ies'} after merge",
          flush=True)

    # --- audit the dropped paths (check_ind's discipline):
    # each must be infeasible under its context plus legality.
    for bc, d, where in step_audits:
        solver = z3.Solver()
        solver.add(_and(bc, legal, d))
        if solver.check() == z3.sat:
            return ('SAT', f'ENVELOPE via {where}',
                    solver.model(), wit, stats)
    if step_audits:
        print(f"  audit: {len(step_audits)} dropped path(s), "
              "all infeasible under the invariant", flush=True)

    # --- final checks: observations, model invariant,
    # per-Assert bad, monitor clauses ---
    for e in entries:
        terms = []
        for dobs, robs in e['obs']:
            terms.extend(d != r for d, r in zip(dobs, robs))
        checks = [('OBS', z3.Or(*terms)),
                  ('INV', z3.Not(sm_invariant.inv_formula(
                      e['fields'], e['ref_state'])))]
        for p in minv.props:
            if p.kind == 'assert':
                checks.append((f'BAD:{p.label}',
                               e['fields'][p.bad_field] != 0))
        post_ghosts = ([e['pre_fields']] + list(e['ghosts'])
                       )[:minv.n_ghosts]
        post_grefs = ([e['pre_ref']] + list(e['grefs'])
                      )[:minv.n_ghosts]
        checks.append(('MON', z3.Not(minv.formula(
            e['fields'], e['ref_state'], post_ghosts,
            post_grefs))))
        for kind, extra in checks:
            solver = z3.Solver()
            solver.add(_and(e['cond'], e['ref_cond'], legal,
                            extra))
            if solver.check() == z3.sat:
                return ('SAT', kind, solver.model(), wit, stats)
    return ('UNSAT', None, None, None, stats)


def _long(model, v):
    if isinstance(v, tir.OptVal):
        v = v.value
    n = model.eval(v, model_completion=True).as_long()
    return n - (1 << 64) if n >= (1 << 63) else n


def describe_witness(kind, model, wit):
    op_c, data_c, idx_c, fields, rstate, ghosts, grefs, \
        minv = wit
    opname = {v: k for k, v in OPS.items()}[_long(model, op_c)]
    print(f"  step counterexample ({kind}): op={opname} "
          f"data={_long(model, data_c)} "
          f"idx={_long(model, idx_c)}")
    print(f"    ref qlen={_long(model, rstate[8])} "
          f"dut _next_count={_long(model, fields['_next_count'][0])}")
    for p in minv.props:
        rows = {}
        for lag in range(p.window):
            rows[lag] = {
                k: _long(model, fields[
                    sva_invariant.hist_name(p, k, lag)])
                for k in p.leaf_keys}
        print(f"    monitor {p.label}: age="
              f"{_long(model, fields[p.age_field])} bad="
              f"{_long(model, fields[p.bad_field])} rows={rows}")
    for j, g in enumerate(ghosts):
        print(f"    ghost G{j + 1}: _next_count="
              f"{_long(model, g['_next_count'][0])}")


# ----------------------------------------------------------------------
# Bundles
# ----------------------------------------------------------------------

def build_bundle(schema, which):
    """Extract the model, harvest/resolve the records of the
    requested bundle, compile the assert/assume monitors and
    augment a fresh IR. Returns (ir, bundle, minv,
    base_keys)."""
    mm = schema['model']['module']
    mc = schema['model']['class']
    ir0 = check_equiv.extract_ir(schema, mm, mc, None)
    census = sva_extract.census_of(ir0)
    base_keys = list(census)
    from test_sva_sm import PARAMS as SVA_PARAMS
    top, records = sva_extract.harvest(
        'sva_sm_model', 'StorageManagerSVA', dict(SVA_PARAMS),
        HERE, census=census, inputs=INPUTS)

    def resolve(rec):
        return sva_extract.resolve_records(
            [(rec, "")], census, INPUTS, top=top)[0]

    count = sva.fld(top, "_next_count", 0)
    op = sva.inp("op")
    if which == 'poc':
        recs = [r for r in records if r.kind == 'assert']
        n_cover = len(records) - len(recs)
        if n_cover:
            print(f"  note: {n_cover} cover(s) excluded from "
                  "the inductive bundle (bounded only)")
    elif which == 'p1_bad':
        recs = [resolve(sva.PropertyRecord(
            "assert",
            sva.I(sva.inp("pop_accepted")).implies(
                sva.I(count > 1)),
            label="pop_gt1_planted"))]
    elif which == 'p2_bad':
        recs = [resolve(sva.PropertyRecord(
            "assert",
            sva.S(op == 6).implies(sva.S(count == 0).delay(2)),
            label="reset_empties_2_planted"))]
    elif which in ('contract', 'contract_noenv'):
        # Stage 4: the sm_boundary contract on
        # StorageManagerContract - Require env_pop_legal (an
        # Assume) and Ensure pop_always_accepted (an Assert).
        # 'contract' carries both terms; 'contract_noenv'
        # drops the Require, the dependence control (the
        # Ensure alone must be refused at (pop, qlen 0)).
        _top_c, crecs = sva_extract.harvest(
            'sva_sm_contract', 'StorageManagerContract',
            dict(SVA_PARAMS), HERE, census=census, inputs=INPUTS)
        if which == 'contract':
            recs = crecs
        else:
            recs = [r for r in crecs if r.kind == 'assert']
    elif which in ('p3', 'p3_noassume'):
        stmt = lambda: sva.I(op == OPS['pop']).implies(  # noqa: E731
            sva.I(count > 0))
        p3 = resolve(sva.PropertyRecord(
            "assert", stmt(), label="pop_issued_needs_count"))
        if which == 'p3':
            a1 = resolve(sva.PropertyRecord(
                "assume", stmt(), label="pop_assume"))
            recs = [a1, p3]
        else:
            recs = [p3]
    else:
        raise sva.SvaError(f"unknown bundle {which!r}")
    bundle = sva_compile.compile_records(recs)
    ir = check_equiv.extract_ir(schema, mm, mc, None)
    bundle.augment(ir)
    minv = sva_invariant.MonitorInvariant(bundle, INPUTS)
    return ir, bundle, minv, base_keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--schema',
                    default=os.path.join(HERE, 'sm_pair.json'))
    ap.add_argument('--bundle', default='poc',
                    choices=['poc', 'p1_bad', 'p2_bad', 'p3',
                             'p3_noassume', 'contract',
                             'contract_noenv'])
    ap.add_argument('--op', choices=list(OPS))
    ap.add_argument('--qlen', type=int, choices=range(DEPTH + 1))
    a = ap.parse_args()
    with open(a.schema) as f:
        schema = json.load(f)
    ir, bundle, minv, base_keys = build_bundle(schema, a.bundle)
    ll = os.path.join(HERE, schema['reference']['llvm_ir'])
    ref = check_seq.RefEncoder(ll, schema['reference']['step'])
    t0 = time.time()
    status, kind, model, wit, stats = run_inductive_sva(
        schema, ir, ref, bundle, minv, base_keys,
        only_op=a.op, only_qlen=a.qlen)
    dt = time.time() - t0
    scope = f"bundle={a.bundle}"
    if a.op:
        scope += f", op={a.op}"
    if a.qlen is not None:
        scope += f", qlen={a.qlen}"
    if status == 'UNSAT':
        print(f"PROVEN FOR ALL LENGTHS: SM SVA monitors "
              f"({scope}) [{dt:.1f}s, filtered="
              f"{stats['filtered']}]")
        return 0
    if status == 'BASE_FAIL':
        print(f"BASE FAIL ({kind}): the invariant does not "
              "hold at reset")
        return 3
    if status == 'INFEASIBLE':
        print("INFEASIBLE SEED: the invariant + monitor "
              "clauses + chain assumption is unsatisfiable - "
              "a vacuous proof would follow; refusing")
        return 2
    describe_witness(kind, model, wit)
    print(f"  [{dt:.1f}s]")
    return 3


if __name__ == '__main__':
    raise SystemExit(main())
