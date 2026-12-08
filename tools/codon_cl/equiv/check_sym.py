#!/usr/bin/env python3
"""check_sym.py - the M3-2(b) symbolic-op-sequence proof.

Where check_seq.py fixes the op sequence and symbolizes only the
payloads, this checker symbolizes the OPERATION ITSELF: each cycle
takes a fresh symbolic op code (idle/alloc/pop/release/write/
clear/reset), a symbolic payload and a symbolic index, and the
proof covers every op sequence of length L at the schema
configuration (depth 4, one thread) - which, per the M3-2 ruling,
is exhaustive for this configuration: every behavior of the block
manifests within ~10 ops.

The mechanism is the ruled one: NEVER fork per op across cycles.
Within a cycle the driver branches on op_c == k to issue each
concrete op (the TIR and the C reference both need a concrete op
to execute), steps the reference per branch with the branch's
full path condition seeded as the encoder assumption (so its
internal branches over the merged state still decide), and at
the cycle boundary merges every entry back into one: fields,
reference state and observations merge fieldwise as If-chains
over the mutually exclusive branch conditions (check_seq's
_merge_value), and the accumulated reference condition merges as
the Or of (branch cond AND branch ref cond). The merged state's
values are If-chains over the op history; the next cycle's
execution forks on them internally and the boundary merge
collapses the forks again, so the entry count stays at one.

An op whose rdy is low is a no-op in both implementations (the
alloc branch splits on rdy exactly as in check_seq, stepping the
reference with IDLE on the not-ready continuation). Legality:
op codes in [0, 6]; a write's index in [0, DEPTH).

Exit status: 0 = equivalent for all length-L op sequences
(UNSAT), 3 = counterexample (SAT) - the per-cycle op/payload
witness is printed and, with --replay, re-run in the real
PyMTL3 model against the compiled reference.
"""

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import z3

import c_encode
import check_equiv
import check_seq
import extract
import sva_check
import tir

OPS = check_seq.OPS
DEPTH = check_seq.DEPTH
NSTATE = check_seq.NSTATE
NOBS = check_seq.NOBS
REF_INIT_STATE = check_seq.REF_INIT_STATE
_and = check_seq._and
_merge_value = check_seq._merge_value


def _infeasible(cond):
    if isinstance(cond, bool):
        return not cond
    return c_encode._infeasible(cond)


def ref_step_multi(ref, state, op, data, idx, assume):
    """One reference step from a possibly merged (If-chain) state.
    The encoder may return several paths when a branch over the
    merged state stays undecided even under the assumption; the
    paths partition the assumption's space, so merging their
    state/obs slots as If-chains over the path conditions is
    exact. Returns (state, obs, Or-of-path-conds)."""
    ref.n_steps = getattr(ref, 'n_steps', 0) + 1
    obs_seed = {i: z3.BitVec(f'obs_seed_y{ref.n_steps}_{i}', 64)
                for i in range(NOBS)}
    init = {'state': {i: v for i, v in enumerate(state)},
            'obs': obs_seed}
    paths = ref.enc.encode_entry(
        ref.step_name,
        [c_encode.Ptr('state'), z3.BitVecVal(op, 64), data, idx,
         c_encode.Ptr('obs')], init, assume)
    if len(paths) == 1:
        p = paths[0]
        return ([z3.simplify(p.mem['state'][i]) for i in range(NSTATE)],
                [z3.simplify(p.mem['obs'][i]) for i in range(NOBS)],
                p.cond)
    pairs_s = [[(p.cond, p.mem['state'][i]) for p in paths]
               for i in range(NSTATE)]
    pairs_o = [[(p.cond, p.mem['obs'][i]) for p in paths]
               for i in range(NOBS)]
    cond = z3.simplify(z3.Or(*[p.cond for p in paths]))
    return ([z3.simplify(_merge_value(pr)) for pr in pairs_s],
            [z3.simplify(_merge_value(pr)) for pr in pairs_o],
            cond)


def merge_all(entries):
    """Merge every entry of a cycle into one (see the module
    docstring). Falls back to the unmerged list if a field value
    kind cannot merge - correctness first, speed second."""
    if len(entries) <= 1:
        return entries
    try:
        pairs = [(e['cond'], e) for e in entries]
        merged = dict(entries[0])
        merged['cond'] = z3.simplify(z3.Or(*[e['cond']
                                             for e in entries]))
        merged['fields'] = {
            k: _merge_value([(c, e['fields'][k]) for c, e in pairs])
            for k in entries[0]['fields']}
        merged['ref_state'] = [
            _merge_value([(c, e['ref_state'][j]) for c, e in pairs])
            for j in range(NSTATE)]
        merged['ref_cond'] = z3.simplify(z3.Or(*[
            _and(e['cond'], e['ref_cond']) for e in entries]))
        merged['ret'] = _merge_value([(c, e['ret']) for c, e in pairs])
        merged['robs'] = [
            _merge_value([(c, e['robs'][j]) for c, e in pairs])
            for j in range(len(entries[0]['robs']))]
        # The observation history merges too: earlier cycles are
        # already-merged values shared by every entry (they
        # collapse via the identical-value shortcut); the current
        # cycle's pair is where observe-forks actually differ.
        merged['obs'] = [
            ([_merge_value([(c, e['obs'][ci][0][j])
                            for c, e in pairs])
              for j in range(len(entries[0]['obs'][ci][0]))],
             [_merge_value([(c, e['obs'][ci][1][j])
                            for c, e in pairs])
              for j in range(len(entries[0]['obs'][ci][1]))])
            for ci in range(len(entries[0]['obs']))]
        return [merged]
    except Exception:
        return entries


def _sva_verdicts(entries, bundle, legal, xs, n, op_by_code):
    """Property verdicts over the symbolic layer's final
    entries (model-only observations; the reference carries
    no monitor). Same query forms as check_seq._sva_verdicts;
    witnesses are (opnames, per-cycle (data, idx) payloads)."""
    out = []
    for cprop in bundle.props:
        status, witness = None, None
        for e in entries:
            base = _and(e['cond'], e['ref_cond'], legal)
            if cprop.kind == 'cover':
                q = _and(base, *sva_check.assume_terms(
                    e['fields'], bundle),
                    e['fields'][cprop.hitsticky_field] != 0)
                want = 'COVERED'
            elif cprop.kind == 'assume':
                q = _and(base, e['fields'][cprop.bad_field] != 0)
                want = 'VIOLATED'
            else:
                q = _and(base, *sva_check.assume_terms(
                    e['fields'], bundle),
                    e['fields'][cprop.bad_field] != 0)
                want = 'SAT'
            s = z3.Solver()
            s.add(q)
            if s.check() == z3.sat:
                m = s.model()

                def _long(v):
                    k = m.eval(v, model_completion=True).as_long()
                    return (k - (1 << 64) if k >= (1 << 63)
                            else k)
                opnames = [op_by_code[_long(xs[c][0])]
                           for c in range(n)]
                inputs = {c: (_long(xs[c][1]), _long(xs[c][2]))
                          for c in range(n)}
                status, witness = want, (opnames, inputs)
                break
        if status is None:
            status = {'cover': 'NOT-COVERED', 'assume': 'HOLDS',
                      'assert': 'UNSAT'}[cprop.kind]
        out.append({'label': cprop.label, 'kind': cprop.kind,
                    'status': status, 'witness': witness})
    return out


def run_symbolic(schema, ir, ref, n_cycles, sva=None):
    ex = tir.Executor(symbolic=True)
    fields0 = check_seq.sym_fields(ex, ir.initial_fields())
    xs = {c: (z3.BitVec(f'op_{c}', 64), z3.BitVec(f'data_{c}', 64),
              z3.BitVec(f'idx_{c}', 64)) for c in range(n_cycles)}
    legal = True
    entries = [{'fields': fields0, 'cond': True,
                'ref_state': [z3.BitVecVal(v, 64)
                              for v in REF_INIT_STATE],
                'ref_cond': True, 'obs': [], 'ret': None,
                'robs': None}]
    op_by_code = {v: k for k, v in OPS.items()}
    for c in range(n_cycles):
        op_c, data_c, idx_c = xs[c]
        legal = _and(legal, op_c >= 0, op_c <= 6,
                     z3.Implies(op_c == OPS['write'],
                                _and(idx_c >= 0, idx_c < DEPTH)))
        nxt = []
        for e in entries:
            for opname, opcode in OPS.items():
                bc = _and(e['cond'], op_c == opcode)
                if _infeasible(bc):
                    continue
                # --- issue the op on this branch ---
                issued = []   # (fields, cond, ref_op, ret)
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
                # --- tick, step the reference per branch ---
                for f, cc, ref_op, ret in issued:
                    tf, tc_list = extract.run_tick(ex, ir, [f],
                                                   reset=False)
                    for f2, c_tick in zip(tf, tc_list):
                        cond2 = _and(cc, c_tick)
                        if _infeasible(cond2):
                            continue
                        if sva is not None:
                            inputs = sva_check.sm_inputs(
                                e['fields'], ref_op, f2, ex)
                            f2, cond2 = sva_check.run_steps(
                                ex, ir, sva, f2, cond2,
                                e['fields'], inputs)
                        rs, robs, rcond = ref_step_multi(
                            ref, e['ref_state'], ref_op, data_c,
                            idx_c, _and(legal, cond2))
                        nxt.append({
                            'fields': f2, 'cond': cond2, 'ret': ret,
                            'ref_state': rs,
                            'ref_cond': _and(e['ref_cond'], rcond),
                            'obs': e['obs'],
                            'robs': robs + [z3.BitVecVal(1, 64)] * DEPTH})
        entries = merge_all(nxt)
        if not entries:
            raise AssertionError(f"all paths died at cycle {c}")
        # --- observe on the merged entry/entries ---
        observed = []
        for e in entries:
            for e3, dobs in check_seq.dut_observe(ex, ir, e):
                e3['ref_state'] = e['ref_state']
                e3['ref_cond'] = e['ref_cond']
                e3['obs'] = e['obs'] + [(dobs, e['robs'])]
                observed.append(e3)
        entries = merge_all(observed)
        print(f"  cycle {c}: {len(entries)} entr"
              f"{'y' if len(entries) == 1 else 'ies'} after merge",
              flush=True)
    # --- property verdicts (present only with sva) ---
    prop_results = (_sva_verdicts(entries, sva, legal, xs,
                                  n_cycles, op_by_code)
                    if sva is not None else None)
    _extra = (prop_results,) if sva is not None else ()

    # --- final check ---
    for e in entries:
        terms = []
        for dobs, robs in e['obs']:
            terms.extend(d != r for d, r in zip(dobs, robs))
        violation = _and(e['cond'], e['ref_cond'], legal,
                         z3.Or(*terms))
        solver = z3.Solver()
        solver.add(violation)
        if solver.check() == z3.sat:
            m = solver.model()

            def _long(v):
                n = m.eval(v, model_completion=True).as_long()
                return n - (1 << 64) if n >= (1 << 63) else n

            opnames = [op_by_code[_long(xs[c][0])]
                       for c in range(n_cycles)]
            inputs = {c: (_long(xs[c][1]), _long(xs[c][2]))
                      for c in range(n_cycles)}
            first = None
            for c, (dobs, robs) in enumerate(e['obs']):
                dv = [_long(d) for d in dobs]
                rv = [_long(r) for r in robs]
                if dv != rv:
                    first = (c, dv, rv)
                    break
            return ('SAT', opnames, inputs, first) + _extra
    return ('UNSAT', None, None, None) + _extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--schema',
                    default=os.path.join(HERE, 'sm_pair.json'))
    ap.add_argument('--model-module')
    ap.add_argument('--model-class')
    ap.add_argument('--model-dir')
    ap.add_argument('--cycles', type=int)
    ap.add_argument('--replay', action='store_true')
    ap.add_argument('--sva', action='store_true',
                    help='also check the SM SVA properties '
                         '(sva_sm_model.StorageManagerSVA) '
                         'through their TIR monitors')
    a = ap.parse_args()
    with open(a.schema) as f:
        schema = json.load(f)
    mm = a.model_module or schema['model']['module']
    mc = a.model_class or schema['model']['class']
    n_cycles = a.cycles or schema.get('symbolic', {}).get(
        'cycles', 10)
    ir = check_equiv.extract_ir(schema, mm, mc, a.model_dir)
    bundle = None
    if a.sva:
        import sva_compile
        import sva_extract
        census = sva_extract.census_of(ir)
        params = dict(schema['model']['params'])
        params['cfg_entry_factory'] = lambda: 0
        _, records = sva_extract.harvest(
            'sva_sm_model', 'StorageManagerSVA', params, HERE,
            census=census, inputs={'op', 'pop_accepted'})
        bundle = sva_compile.compile_records(records)
        bundle.augment(ir)
    ll = os.path.join(HERE, schema['reference']['llvm_ir'])
    ref = check_seq.RefEncoder(ll, schema['reference']['step'])
    t0 = time.time()
    res = run_symbolic(schema, ir, ref, n_cycles, sva=bundle)
    status, opnames, inputs, first = res[:4]
    dt = time.time() - t0
    sva_worst = False
    if len(res) > 4:
        for pr in res[4]:
            print(f"  SVA {pr['kind']} {pr['label']}: "
                  f"{pr['status']}")
            if pr['status'] == 'SAT':
                sva_worst = True
    if status == 'UNSAT':
        print(f"EQUIVALENT: all op sequences of length {n_cycles} "
              f"at depth {DEPTH} (all payloads and indices) "
              f"[{dt:.1f}s]")
        return 3 if sva_worst else 0
    in_str = ', '.join(
        f"c{c}: {opnames[c]} data={inputs[c][0]} idx={inputs[c][1]}"
        for c in range(n_cycles))
    print(f"COUNTEREXAMPLE: {in_str}")
    if first is not None:
        c, dv, rv = first
        print(f"  first mismatch at cycle {c} ({opnames[c]}):")
        print(f"    dut obs: {dv}")
        print(f"    ref obs: {rv}")
    if a.replay:
        cyc, dobs, robs = check_seq.replay(
            schema, opnames, inputs, mm, mc, a.model_dir)
        if cyc is None:
            print("  REPLAY: no mismatch?! (TIR/simulator "
                  "divergence)")
        else:
            print(f"  REPLAY in PyMTL3 model: mismatch at cycle "
                  f"{cyc}")
            print(f"    dut obs: {dobs}")
            print(f"    ref obs: {robs}")
    return 3


if __name__ == '__main__':
    raise SystemExit(main())
