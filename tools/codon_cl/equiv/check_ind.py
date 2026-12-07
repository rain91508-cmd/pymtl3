#!/usr/bin/env python3
"""check_ind.py - the inductive proof for the M3 pair (option
(a), ruled 2026-12-02): StorageManagerCL vs its abstract
reference, for ALL op-sequence lengths at the schema
configuration, replacing the bounded unrolling of check_sym.py.

    base: the reset state satisfies the coupling invariant
          (sm_invariant.py) - a concrete check.
    step: from ANY state pair satisfying the invariant, one
          symbolic-op cycle (the same issue/tick/step/observe
          machinery as check_sym, run for exactly one cycle)
          produces equal observations and a state pair that
          satisfies the invariant again.

Both UNSAT -> equivalence for every sequence length at the
configuration, by induction. A SAT step is a counterexample
state: either the invariant is too weak (the state is
unreachable - strengthen sm_invariant.py) or the pair genuinely
diverges from an invariant state. --diagnose (default on SAT)
re-runs the witness state through the concrete TIR executor and
the encoded reference to tell encoding artifacts from real
divergences.

The invariant is first validated on reachable states by
test_sm_inv.py; this checker never has to trust it blindly -
the base case pins it to the reset state, and the step pins
observable behavior at every cycle, so a wrong-but-inductive
invariant still proves the real claim for reachable states.

Exit status: 0 = proven for all lengths, 3 = step
counterexample (SAT).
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
import check_seq
import check_sym
import extract
import sm_invariant
import tir

OPS = check_seq.OPS
DEPTH = check_seq.DEPTH
NSTATE = check_seq.NSTATE
REF_INIT_STATE = check_seq.REF_INIT_STATE
_and = check_seq._and
_infeasible = check_sym._infeasible
ref_step_multi = check_sym.ref_step_multi
merge_all = check_sym.merge_all

# construct-time constants in this configuration, not state:
# the pair logger's gate is bool(cfg_pair_tag) and the schema
# does not pass a tag
_CONST_FIELDS = {'_pair_on', '_pair_tag'}


def sym_init_fields(ex, initial):
    """Fresh symbolic values for every state field; cfg values
    and construct-time constants keep their initial values.
    Fields the invariant fixes to one value in every invariant
    state (the pending counts, the disabled peek port's pins)
    also keep their initial values: quantifying over them would
    only multiply the tick's forks over tests the invariant
    already decides."""
    out = {}
    for k, v in initial.items():
        if k.startswith('cfg_') or k.startswith('_cfg_') \
                or k in _CONST_FIELDS \
                or (k.startswith('_pending_')
                    and k.endswith('_count')) \
                or k in ('_next_peek_head', '_next_peek_parked') \
                or isinstance(v, (tir.FactoryVal, str)):
            out[k] = check_seq.sym_fields(ex, {k: v})[k]
        elif isinstance(v, tir.OptVal):
            out[k] = tir.OptVal(z3.Bool(f's_{k}_p'),
                                z3.BitVec(f's_{k}_v', 64))
        elif isinstance(v, tuple):
            elems = []
            for i, e in enumerate(v):
                if isinstance(e, tir.OptVal):
                    elems.append(tir.OptVal(
                        z3.Bool(f's_{k}_{i}_p'),
                        z3.BitVec(f's_{k}_{i}_v', 64)))
                elif isinstance(e, bool):
                    elems.append(z3.Bool(f's_{k}_{i}'))
                else:
                    elems.append(z3.BitVec(f's_{k}_{i}', 64))
            out[k] = tuple(elems)
        elif isinstance(v, bool):
            out[k] = z3.Bool(f's_{k}')
        else:
            out[k] = z3.BitVec(f's_{k}', 64)
    return out


def run_inductive(schema, ir, ref, only_op=None, only_qlen=None):
    ex = tir.Executor(symbolic=True)
    initial = ir.initial_fields()

    # --- base case ---
    base_fields = check_seq.sym_fields(ex, initial)
    base_ref = [z3.BitVecVal(v, 64) for v in REF_INIT_STATE]
    base_val = z3.simplify(sm_invariant.inv_formula(base_fields,
                                                    base_ref))
    if not z3.is_true(base_val):
        return ('BASE_FAIL', None, None, None)
    print("  base: invariant holds at reset", flush=True)

    # --- one symbolic cycle from an arbitrary invariant state ---
    fields = sym_init_fields(ex, initial)
    rstate = [z3.BitVec(f'r_{i}', 64) for i in range(NSTATE)]
    inv0 = sm_invariant.inv_formula(fields, rstate)
    if only_qlen is not None:
        # case split on the queue length: with the length
        # concrete, the chain walks' exit tests become
        # decidable at simplify level on most paths
        inv0 = _and(inv0, rstate[8] == only_qlen,
                    rstate[13] == DEPTH - only_qlen)
    op_c, data_c, idx_c = (z3.BitVec('op_0', 64),
                           z3.BitVec('data_0', 64),
                           z3.BitVec('idx_0', 64))
    legal = _and(op_c >= 0, op_c <= 6,
                 z3.Implies(op_c == OPS['write'],
                            _and(idx_c >= 0, idx_c < DEPTH)))
    entries = [{'fields': fields, 'cond': inv0,
                'ref_state': rstate, 'ref_cond': True,
                'obs': [], 'ret': None, 'robs': None}]
    audits = []   # (branch cond, dropped-path cond, op name)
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
                    ex, ir, [(e['fields'], bc)], 'alloc', 'rdy', [])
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
                # seed the tick with the branch condition (which
                # carries the invariant) so fork pruning inside
                # _compute_next can use it; the returned condition
                # already includes cc
                tf, tc_list = extract.run_tick(ex, ir, [f],
                                               reset=False,
                                               conds=[cc])
                for f2, c_tick in zip(tf, tc_list):
                    cond2 = c_tick
                    if _infeasible(cond2):
                        continue
                    rs, robs, rcond = ref_step_multi(
                        ref, e['ref_state'], ref_op, data_c, idx_c,
                        _and(legal, cond2))
                    nxt.append({
                        'fields': f2, 'cond': cond2, 'ret': ret,
                        'ref_state': rs,
                        'ref_cond': _and(e['ref_cond'], rcond),
                        'obs': e['obs'],
                        'robs': robs + [z3.BitVecVal(1, 64)] * DEPTH})
            for d in ex.dropped[drop_mark:]:
                audits.append((bc, d, opname))
            print(f"  branch {opname}: executed "
                  f"[{time.time() - t_branch:.1f}s]", flush=True)
    entries = merge_all(nxt)
    if not entries:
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
        audits.append((inv0, d, 'observe'))
    entries = merge_all(observed)
    print(f"  step: {len(entries)} entr"
          f"{'y' if len(entries) == 1 else 'ies'} after merge",
          flush=True)

    # --- audit the paths the executor dropped as out-of-envelope
    # (tir._DeadPath): each must be infeasible under the branch
    # condition (which carries the invariant) plus legality,
    # or the model can genuinely leave its envelope from an
    # invariant state.
    for bc, d, opname in audits:
        solver = z3.Solver()
        solver.add(_and(bc, legal, d))
        if solver.check() == z3.sat:
            return ('SAT', f'ENVELOPE via {opname}',
                    solver.model(),
                    (op_c, data_c, idx_c, fields, rstate))
    if audits:
        print(f"  audit: {len(audits)} dropped path(s), all "
              f"infeasible under the invariant", flush=True)

    # --- final checks: observations, then invariant ---
    for e in entries:
        terms = []
        for dobs, robs in e['obs']:
            terms.extend(d != r for d, r in zip(dobs, robs))
        for kind, extra in (
                ('OBS', z3.Or(*terms)),
                ('INV', z3.Not(sm_invariant.inv_formula(
                    e['fields'], e['ref_state'])))):
            solver = z3.Solver()
            solver.add(_and(e['cond'], e['ref_cond'], legal, extra))
            if solver.check() == z3.sat:
                return ('SAT', kind, solver.model(),
                        (op_c, data_c, idx_c, fields, rstate))
    return ('UNSAT', None, None, None)


def _long(model, v):
    n = model.eval(v, model_completion=True).as_long()
    return n - (1 << 64) if n >= (1 << 63) else n


def describe_witness(kind, model, wit):
    op_c, data_c, idx_c, fields, rstate = wit
    opname = {v: k for k, v in OPS.items()}[_long(model, op_c)]
    print(f"  step counterexample ({kind}): op={opname} "
          f"data={_long(model, data_c)} idx={_long(model, idx_c)}")
    print(f"    ref state: {[_long(model, v) for v in rstate]}")
    f = fields
    print(f"    dut _next_head={_long(model, f['_next_head'][0])} "
          f"_next_tail={_long(model, f['_next_tail'][0])} "
          f"_next_count={_long(model, f['_next_count'][0])} "
          f"_next_free_head={_long(model, f['_next_free_head'])}")
    print(f"    dut _next_nxt_ptr="
          f"{[_long(model, v) for v in f['_next_nxt_ptr']]}")
    print(f"    dut _state_data="
          f"{[_long(model, ov.value) for ov in f['_state_data']]} "
          f"upd_count={_long(model, f['_next_data_upd_count'])}")
    uc = _long(model, f['_next_data_upd_count'])
    if 0 <= uc <= 8:
        print(f"    dut upd idx="
              f"{[_long(model, v) for v in f['_next_data_upd_idx'][:uc]]} "
              f"val="
              f"{[_long(model, ov.value) for ov in f['_next_data_upd_val'][:uc]]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--schema',
                    default=os.path.join(HERE, 'sm_pair.json'))
    ap.add_argument('--model-module')
    ap.add_argument('--model-class')
    ap.add_argument('--model-dir')
    ap.add_argument('--op', choices=list(OPS),
                    help='prove the step for this op only (the '
                         'seven per-op steps together are the '
                         'full step)')
    ap.add_argument('--qlen', type=int, choices=range(DEPTH + 1),
                    help='prove the step for this queue length '
                         'only (the five lengths together are '
                         'the full step)')
    a = ap.parse_args()
    with open(a.schema) as f:
        schema = json.load(f)
    mm = a.model_module or schema['model']['module']
    mc = a.model_class or schema['model']['class']
    ir = check_equiv.extract_ir(schema, mm, mc, a.model_dir)
    ll = os.path.join(HERE, schema['reference']['llvm_ir'])
    ref = check_seq.RefEncoder(ll, schema['reference']['step'])
    t0 = time.time()
    status, kind, model, wit = run_inductive(schema, ir, ref,
                                             only_op=a.op,
                                             only_qlen=a.qlen)
    dt = time.time() - t0
    if status == 'UNSAT':
        scope = "inductive step"
        if a.op:
            scope += f", op={a.op}"
        if a.qlen is not None:
            scope += f", qlen={a.qlen}"
        if not a.op and a.qlen is None:
            scope += ", one symbolic cycle"
        print(f"PROVEN FOR ALL LENGTHS: StorageManagerCL == "
              f"abstract reference at depth {DEPTH} "
              f"({scope}) [{dt:.1f}s]")
        return 0
    if status == 'BASE_FAIL':
        print("BASE FAIL: the invariant does not hold at reset")
        return 3
    describe_witness(kind, model, wit)
    print(f"  [{dt:.1f}s]")
    return 3


if __name__ == '__main__':
    raise SystemExit(main())
