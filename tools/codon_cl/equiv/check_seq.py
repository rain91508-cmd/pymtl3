# check_seq.py - the sequence miter for M3 (EQUIV_PLAN.md M3-2
# ruling: fixed op sequences as the on-ramp, symbolic ops as the
# target). For each sequence in the schema:
#
#   the op at each cycle is FIXED; the payload data (and the
#   write_entry index) are symbolic. The DUT (TIR extracted from
#   the translator's generated Codon) and the C reference
#   (sm_ref.c, encoded step by step with its state carried in the
#   encoder's flat memory) run in lockstep; after every cycle the
#   17 observations of the SM convention (see sm_ref.c) plus the
#   four get_by_index presence flags must agree.
#
#   exists data/idx: some cycle's observations differ
#
# UNSAT per sequence -> the sequence is proved for all payloads
# (exit 0 if every sequence is UNSAT). SAT -> counterexample:
# the per-cycle payloads are printed and, with --replay, re-run
# through the real PyMTL3 model and the compiled reference to
# confirm the mismatch is real. Exit 3.
#
# The rdy discipline matches the concrete gates: an alloc whose
# rdy is low is not issued (the reference steps an idle instead).
# Legality: a write_entry index is symbolic but constrained to
# the slot range; every other op is always issuable.

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import z3

import c_encode
import check_equiv
import extract
import sva_check
import tir

HERE = os.path.dirname(os.path.abspath(__file__))

OPS = {'idle': 0, 'alloc': 1, 'pop': 2, 'release': 3,
       'write': 4, 'clear': 5, 'reset': 6}
DEPTH = 4
NSTATE = 14
NOBS = 17
REF_INIT_STATE = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4]


def _and(*conds):
    out = None
    for c in conds:
        if isinstance(c, bool):
            if not c:
                return False
            continue
        out = c if out is None else z3.And(out, c)
    return True if out is None else out


def _feasible(cond):
    if isinstance(cond, bool):
        return cond
    return not z3.is_false(z3.simplify(cond))


def _bv(b):
    if isinstance(b, bool):
        return z3.BitVecVal(1 if b else 0, 64)
    if isinstance(b, z3.BoolRef):
        return z3.If(b, z3.BitVecVal(1, 64), z3.BitVecVal(0, 64))
    if isinstance(b, z3.BitVecRef):
        return b if b.size() == 64 else z3.ZeroExt(64 - b.size(), b)
    return z3.BitVecVal(int(b), 64)


def _simp(v):
    if isinstance(v, tir.OptVal):
        return tir.OptVal(z3.simplify(v.present), z3.simplify(v.value))
    if isinstance(v, (tir.FactoryVal, str, bool, int)):
        return v
    if isinstance(v, tuple):
        return tuple(_simp(x) for x in v)
    return z3.simplify(v)


def sym_fields(ex, initial):
    out = {}
    for k, v in initial.items():
        if isinstance(v, tir.OptVal):
            out[k] = tir.OptVal(ex.const(v.present), ex.const(v.value))
        elif isinstance(v, tuple):
            out[k] = tuple(
                tir.OptVal(ex.const(e.present), ex.const(e.value))
                if isinstance(e, tir.OptVal) else ex.const(e)
                for e in v)
        elif isinstance(v, (tir.FactoryVal, str)):
            out[k] = v
        else:
            out[k] = ex.const(v)
    return out


class RefEncoder:
    def __init__(self, ll_path, step_name):
        with open(ll_path) as f:
            self.enc = c_encode.Encoder(c_encode.parse_module(f.read()))
        self.step_name = step_name

    def step(self, state, op, data, idx, assume=None):
        # The obs cell is seeded with fresh unconstrained values:
        # sm_ref_step writes all 17 slots every call, and if that
        # ever stopped being true the unwritten slot would surface
        # as a spurious counterexample, never a silent pass. The
        # seed also gives the cell a known extent, which the
        # encoder's symbolic-slot stores require.
        # `assume` is the schema legality accumulated so far; it
        # seeds the path condition so branch pruning can see
        # through the If-chains a symbolic-slot store leaves in
        # state slots it cannot actually touch.
        self.n_steps = getattr(self, 'n_steps', 0) + 1
        obs_seed = {i: z3.BitVec(f'obs_seed_{self.n_steps}_{i}', 64)
                    for i in range(NOBS)}
        init = {'state': {i: v for i, v in enumerate(state)},
                'obs': obs_seed}
        paths = self.enc.encode_entry(
            self.step_name,
            [c_encode.Ptr('state'), z3.BitVecVal(op, 64), data, idx,
             c_encode.Ptr('obs')], init, assume)
        assert len(paths) == 1, f"reference step encoded to {len(paths)} paths"
        p = paths[0]
        new_state = [z3.simplify(p.mem['state'][i]) for i in range(NSTATE)]
        obs = [z3.simplify(p.mem['obs'][i]) for i in range(NOBS)]
        return new_state, obs, p.cond


def _vkey(v):
    """Structural identity key for a TIR value, O(1) on huge
    symbolic terms. z3 hash-conses ASTs within a context, so a
    term's AST id identifies its structure exactly. The previous
    repr()-based keys pretty-printed the whole term tree on every
    comparison - 88% of a profiled 2-cycle symbolic run - and
    their cost grew with the terms, which was the checker's
    superlinear blow-up."""
    if hasattr(v, 'get_id'):
        return ('z', v.get_id())
    if isinstance(v, tir.OptVal):
        return ('o', _vkey(v.present), _vkey(v.value))
    if isinstance(v, tir.FactoryVal):
        return ('f', _vkey(v.value))
    if isinstance(v, tuple):
        return ('t', tuple(_vkey(x) for x in v))
    return ('p', type(v).__name__, v)


def _fields_key(fields):
    return tuple(sorted((k, _vkey(v)) for k, v in fields.items()))


def _merge_ret(pairs):
    """Merge the return values of a forking read whose paths all
    left the state unchanged: pairs are (cond, value) with
    mutually exclusive conds; the merged value selects by cond.
    OptVals merge componentwise."""
    if len(pairs) == 1:
        return pairs[0][1]
    vals = [v for _, v in pairs]
    if all(isinstance(v, tir.OptVal) for v in vals):
        return tir.OptVal(
            _merge_ret([(c, v.present) for c, v in pairs]),
            _merge_ret([(c, v.value) for c, v in pairs]))
    if all(isinstance(v, tuple) for v in vals) \
            and len({len(v) for v in vals}) == 1:
        return tuple(_merge_ret([(c, v[i]) for c, v in pairs])
                     for i in range(len(vals[0])))
    acc = _bv_coerce(vals[-1])
    for c, v in reversed(pairs[:-1]):
        acc = z3.If(c, _bv_coerce(v), acc)
    return acc


def dut_observe(ex, ir, entry):
    """Sample the read interfaces on an entry's post-tick state.
    Returns a list of (entry, obs) pairs. A read can fork when it
    consults the pending-update buffer holding a symbolic write
    index (get_by_index after a write cycle); SM's reads never
    modify state, so forked results with identical fields are
    merged back into one entry with an If-selected value instead
    of multiplying entries. obs is the 17 SM-convention values
    plus the four get_by_index presence flags."""
    partials = [{'fields': entry['fields'], 'cond': entry['cond'],
                 'obs': [entry['ret']], 'presents': []}]

    def expand(partials, ifc, args, decode):
        out = []
        for p in partials:
            results = extract.call_method(
                ex, ir, [(p['fields'], p['cond'])], ifc,
                'method', args)
            groups = {}
            for f, c, ret in results:
                groups.setdefault(_fields_key(f), []).append((f, c, ret))
            for group in groups.values():
                f0 = group[0][0]
                cond = group[0][1]
                for _, c, _ in group[1:]:
                    cond = z3.Or(cond, c)
                ret = _merge_ret([(c, r) for _, c, r in group])
                q = dict(p, fields=f0, cond=cond,
                         obs=list(p['obs']),
                         presents=list(p['presents']))
                decode(q, ret)
                out.append(q)
        return out

    partials = expand(
        partials, 'get_oldest', [ex.const(0)],
        lambda q, r: q['obs'].extend([_bv(r.present), r.value]))
    for i in range(DEPTH):
        def dec(q, r):
            q['obs'].append(r.value)
            q['presents'].append(_bv(r.present))
        partials = expand(partials, 'get_by_index', [ex.const(i)], dec)
    for i in range(DEPTH):
        partials = expand(partials, 'next_ptr', [ex.const(i)],
                          lambda q, r: q['obs'].append(r))
    partials = expand(partials, 'head', [ex.const(0)],
                      lambda q, r: q['obs'].append(r))
    partials = expand(partials, 'tail', [ex.const(0)],
                      lambda q, r: q['obs'].append(r))
    partials = expand(partials, 'free_head', [],
                      lambda q, r: q['obs'].append(r))
    partials = expand(partials, 'count', [ex.const(0)],
                      lambda q, r: q['obs'].append(r))
    partials = expand(partials, 'is_empty', [ex.const(0)],
                      lambda q, r: q['obs'].append(_bv(ex.truth(r))))
    partials = expand(partials, 'is_full', [],
                      lambda q, r: q['obs'].append(_bv(ex.truth(r))))
    return [(dict(entry, fields=p['fields'], cond=p['cond']),
             p['obs'] + p['presents']) for p in partials]


def _bv_coerce(v):
    """Bools into the BitVec 0/1 convention for a mixed merge
    (the same coercion as tir.Executor._bv_coerce): a record
    leaf can be a Python bool or a z3 Bool on one path and a
    BitVec on another."""
    if isinstance(v, bool):
        return z3.BitVecVal(1 if v else 0, 64)
    if isinstance(v, z3.BoolRef):
        return z3.If(v, z3.BitVecVal(1, 64), z3.BitVecVal(0, 64))
    return v


def _zero_like(v):
    """A zero value with v's shape, for the absent side of an
    Optional merge (the const(None) payload 0 cannot merge
    with a record tuple; the payload is unobservable because
    the merged present selects against it)."""
    if isinstance(v, tir.OptVal):
        inner = _zero_like(v.value) \
            if isinstance(v.value, (tuple, tir.OptVal)) \
            else z3.BitVecVal(0, 64)
        return tir.OptVal(z3.BitVecVal(0, 64), inner)
    if isinstance(v, tuple):
        return tuple(_zero_like(x) for x in v)
    return z3.BitVecVal(0, 64)


def _merge_value(pairs):
    """Fieldwise merge of one value across forked entries: pairs
    are (cond, value) with mutually exclusive conds covering the
    parent condition. Identical values collapse; z3 values merge
    as an If-chain; OptVals and tuples merge componentwise.
    Anything else raises, and the caller keeps the entries
    unmerged rather than approximating."""
    vals = [v for _, v in pairs]
    if all(_vkey(v) == _vkey(vals[0]) for v in vals):
        return vals[0]
    if all(isinstance(v, tir.OptVal) for v in vals):
        payloads = [v.value for v in vals]
        tpl = next((x for x in payloads if isinstance(x, tuple)),
                   None)
        if tpl is not None:
            payloads = [x if isinstance(x, tuple)
                        else _zero_like(tpl) for x in payloads]
        return tir.OptVal(
            _merge_value([(c, v.present) for c, v in pairs]),
            _merge_value([(c, x) for (c, _), x
                          in zip(pairs, payloads)]))
    if all(isinstance(v, tuple) for v in vals) \
            and len({len(v) for v in vals}) == 1:
        return tuple(_merge_value([(c, v[i]) for c, v in pairs])
                     for i in range(len(vals[0])))
    acc = _bv_coerce(vals[-1])
    for c, v in reversed(pairs[:-1]):
        acc = z3.If(c, _bv_coerce(v), acc)
    return z3.simplify(acc)


def merge_entries(entries):
    """Cycle-boundary state merging (the M3-2(b) mechanism,
    already needed by the fixed sequences once a symbolic write
    index forks the DUT): entries that share a reference
    trajectory are merged into one entry whose fields and
    observations select by path condition. Forked path conditions
    from a single root are mutually exclusive, so the If-chain
    merge is exact, and the entry count stays at the number of
    distinct reference trajectories (one, unless an alloc's rdy
    genuinely splits)."""
    if len(entries) <= 1:
        return entries
    groups = {}
    for e in entries:
        key = (tuple(_vkey(v) for v in e['ref_state']),
               _vkey(e['ref_cond']))
        groups.setdefault(key, []).append(e)
    out = []
    for group in groups.values():
        if len(group) == 1:
            out.append(group[0])
            continue
        try:
            pairs = [(e['cond'], e) for e in group]
            merged = dict(group[0])
            merged['cond'] = z3.simplify(
                z3.Or(*[e['cond'] for e in group]))
            merged['fields'] = {
                k: _merge_value([(c, e['fields'][k]) for c, e in pairs])
                for k in group[0]['fields']}
            obs = []
            for ci in range(len(group[0]['obs'])):
                robs = group[0]['obs'][ci][1]
                if any(tuple(_vkey(x) for x in e['obs'][ci][1])
                       != tuple(_vkey(x) for x in robs)
                       for e in group):
                    raise ValueError("reference obs diverge in group")
                dobs = [_merge_value(
                    [(c, e['obs'][ci][0][oi]) for c, e in pairs])
                    for oi in range(len(robs))]
                obs.append((dobs, robs))
            merged['obs'] = obs
            if 'probe_obs' in group[0]:
                # Probe observations are model-only per-cycle
                # values; merge them with the same If-selection
                # as the fields they were sampled from.
                merged['probe_obs'] = [
                    [_merge_value(
                        [(c, e['probe_obs'][ci][pi])
                         for c, e in pairs])
                     for pi in range(len(group[0]['probe_obs'][ci]))]
                    for ci in range(len(group[0]['probe_obs']))]
            out.append(merged)
        except Exception:
            out.extend(group)
    return out


def _witness_inputs(m, xs, n):
    def _long(v):
        k = m.eval(v, model_completion=True).as_long()
        return k - (1 << 64) if k >= (1 << 63) else k
    return {c: (_long(xs[c][0]), _long(xs[c][1]))
            for c in range(n)}


def _sva_verdicts(entries, bundle, legal, xs, n):
    """Property verdicts over a sequence's final entries
    (model-only observations; the reference carries no
    monitor). For an Assert: SAT of (entry condition,
    reference condition, legality, every Assume clean,
    bad != 0) is a violation, with the payload witness. For
    an Assume: SAT of bad != 0 (without the Assume
    conjunction) reports a path outside the assumed
    environment. For a Cover: SAT of the sticky hit under
    the Assume conjunction is coverage."""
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
                status, witness = want, _witness_inputs(
                    s.model(), xs, n)
                break
        if status is None:
            status = {'cover': 'NOT-COVERED', 'assume': 'HOLDS',
                      'assert': 'UNSAT'}[cprop.kind]
        out.append({'label': cprop.label, 'kind': cprop.kind,
                    'status': status, 'inputs': witness})
    return out


def run_sequence(schema, ir, ref, ops, model_module, model_class,
                 sva=None, probes=None):
    """Run one directed op sequence. With sva (a compiled
    monitor bundle), property verdicts are appended to the
    result tuple. With probes (resolved ProbeRecords from
    sva_extract), per-cycle probe observations are appended
    after them: one result dict per probe, {'name', 'layer',
    'kind': 'probe', 'series': [per-entry [per-cycle value]]} -
    model-only observations, never compared against the
    reference."""
    ex = tir.Executor(symbolic=True)
    fields0 = sym_fields(ex, ir.initial_fields())
    n = len(ops)
    xs = {c: (z3.BitVec(f'data_{c}', 64), z3.BitVec(f'idx_{c}', 64))
          for c in range(n)}
    legal = True
    entries = [{'fields': fields0, 'cond': True,
                'ref_state': [z3.BitVecVal(v, 64) for v in REF_INIT_STATE],
                'ref_cond': True, 'obs': [], 'ret': None}]
    if probes is not None:
        for e in entries:
            e['probe_obs'] = []
    for c, opname in enumerate(ops):
        data_c, idx_c = xs[c]
        if opname == 'write':
            legal = _and(legal, idx_c >= 0, idx_c < DEPTH)
        nxt = []
        for e in entries:
            # --- issue the op (method phase) ---
            issued = []   # (fields, cond, ref_op, ret)
            if opname == 'alloc':
                rdy_out = extract.call_method(
                    ex, ir, [(e['fields'], e['cond'])], 'alloc', 'rdy', [])
                for f, cc, rdy in rdy_out:
                    tr = ex.truth(rdy)
                    tc = _and(cc, tr)
                    if _feasible(tc):
                        for f2, c2, ret in extract.call_method(
                                ex, ir, [(f, tc)], 'alloc', 'method',
                                [ex.const(0), data_c]):
                            issued.append((f2, c2, OPS['alloc'], ret))
                    nc = _and(cc, z3.Not(tr) if not isinstance(tr, bool)
                              else (not tr))
                    if _feasible(nc):
                        issued.append((f, nc, OPS['idle'], ex.const(0)))
            elif opname == 'idle':
                issued.append((e['fields'], e['cond'], OPS['idle'],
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
                        ex, ir, [(e['fields'], e['cond'])], ifc,
                        'method', args):
                    issued.append((f, cc, OPS[opname], ex.const(0)))
            # --- tick, step the reference, observe ---
            for f, cc, ref_op, ret in issued:
                # The reference step depends only on the parent
                # entry and the issued op, not on how the DUT tick
                # forks: encode it once per issued op.
                rs, robs, rcond = ref.step(e['ref_state'], ref_op,
                                           data_c, idx_c, legal)
                robs = robs + [z3.BitVecVal(1, 64)] * DEPTH
                ref_cond2 = _and(e['ref_cond'], rcond)
                tf, tc_list = extract.run_tick(ex, ir, [f], reset=False)
                for f2, c_tick in zip(tf, tc_list):
                    cond2 = _and(cc, c_tick)
                    if not _feasible(cond2):
                        continue
                    if sva is not None or probes is not None:
                        # The cycle's monitor steps: leaf row
                        # from the pre-issue state, the issued
                        # op, and the post-tick state. Probe
                        # values are sampled from the same
                        # pre-issue state and inputs.
                        inputs = sva_check.sm_inputs(
                            e['fields'], ref_op, f2, ex)
                        if sva is not None:
                            f2, cond2 = sva_check.run_steps(
                                ex, ir, sva, f2, cond2, e['fields'],
                                inputs)
                    e2 = dict(e, fields=f2, cond=cond2, ret=ret)
                    if probes is not None:
                        e2['probe_obs'] = e['probe_obs'] + [
                            sva_check.probe_row(
                                ex, probes, e['fields'], inputs)]
                    for e3, dobs in dut_observe(ex, ir, e2):
                        e3['ref_state'] = rs
                        e3['ref_cond'] = ref_cond2
                        e3['obs'] = e['obs'] + [(dobs, robs)]
                        nxt.append(e3)
        entries = merge_entries(nxt)
        if not entries:
            raise AssertionError(f"sequence died at cycle {c}")
    # --- property verdicts (present only with sva) ---
    prop_results = (_sva_verdicts(entries, sva, legal, xs, n)
                    if sva is not None else None)
    _extra = (prop_results,) if sva is not None else ()
    if probes is not None:
        probe_results = [
            {'name': p.name, 'layer': p.layer, 'kind': 'probe',
             'series': [[row[pi] for row in e['probe_obs']]
                        for e in entries]}
            for pi, p in enumerate(probes)]
        _extra = _extra + (probe_results,)

    # --- final check ---
    for e in entries:
        terms = []
        for ci, (dobs, robs) in enumerate(e['obs']):
            for oi, (d, r) in enumerate(zip(dobs, robs)):
                if isinstance(d, z3.ExprRef) and isinstance(r, z3.ExprRef) \
                        and d.sort() != r.sort():
                    raise AssertionError(
                        f"obs sort mismatch at cycle {ci} component "
                        f"{oi}: dut {d.sort()} {d!r:.100} vs "
                        f"ref {r.sort()} {r!r:.100}")
                terms.append(d != r)
        violation = _and(e['cond'], e['ref_cond'], legal, z3.Or(*terms))
        solver = z3.Solver()
        solver.add(violation)
        if solver.check() == z3.sat:
            m = solver.model()

            def _long(v):
                n = m.eval(v, model_completion=True).as_long()
                return n - (1 << 64) if n >= (1 << 63) else n

            inputs = {c: (_long(xs[c][0]), _long(xs[c][1]))
                      for c in range(n)}
            first = None
            for c, (dobs, robs) in enumerate(e['obs']):
                dv = [_long(d) for d in dobs]
                rv = [_long(r) for r in robs]
                if dv != rv:
                    first = (c, dv, rv)
                    break
            return ('SAT', inputs, first) + _extra
    return ('UNSAT', None, None) + _extra


def replay(schema, ops, inputs, model_module, model_class,
           model_dir):
    """Re-run a counterexample sequence in the real PyMTL3 model
    under test and the compiled C reference (the test_sm_ref
    harness drives both). The DUT is the model the checker just
    extracted - NOT test_sm_ref.make_dut(), which always builds
    the pristine o3 model and would "replay" a broken fixture's
    counterexample against the wrong model."""
    sys.path.insert(0, HERE)
    if model_dir:
        sys.path.insert(0, os.path.abspath(model_dir))
    import importlib

    import test_sm_ref
    lib = test_sm_ref.build_ref()
    seq = [(OPS[op], inputs[c][0], inputs[c][1])
           for c, op in enumerate(ops)]
    cls = getattr(importlib.import_module(model_module),
                  model_class)
    params = dict(schema['model']['params'])
    params['cfg_entry_factory'] = lambda: 0
    dut = cls(**params)
    from pymtl3 import DefaultPassGroup
    dut.apply(DefaultPassGroup())
    dut.sim_reset()
    ref = test_sm_ref.Ref(lib)
    for cyc, (op, data, idx) in enumerate(seq):
        eff, ret = test_sm_ref.dut_apply(dut, op, data, idx)
        robs = ref.step(eff, data, idx)
        dut.sim_tick()
        dobs = test_sm_ref.dut_observe(dut, ret)
        if dobs != robs:
            return cyc, dobs, robs
    return None, None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--schema', default=os.path.join(HERE, 'sm_pair.json'))
    ap.add_argument('--model-module')
    ap.add_argument('--model-class')
    ap.add_argument('--model-dir')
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
    ref = RefEncoder(ll, schema['reference']['step'])
    worst = 0
    for seq in schema['sequences']:
        t0 = time.time()
        res = run_sequence(schema, ir, ref, seq['ops'], mm, mc,
                           sva=bundle)
        status, inputs, first = res[:3]
        print(f"  [{time.time() - t0:.1f}s]", flush=True)
        if len(res) > 3:
            for pr in res[3]:
                print(f"  SVA {pr['kind']} {pr['label']}: "
                      f"{pr['status']}")
                if pr['status'] == 'SAT':
                    worst = 3
        if status == 'UNSAT':
            print(f"EQUIVALENT: sequence {seq['name']} "
                  f"({len(seq['ops'])} cycles, all payloads)")
            continue
        worst = 3
        in_str = ', '.join(f"c{c}: data={inputs[c][0]} idx={inputs[c][1]}"
                           for c in sorted(inputs))
        print(f"COUNTEREXAMPLE: sequence {seq['name']}: {in_str}")
        if first is not None:
            c, dv, rv = first
            print(f"  first mismatch at cycle {c} ({seq['ops'][c]}):")
            print(f"    dut obs: {dv}")
            print(f"    ref obs: {rv}")
        if a.replay:
            cyc, dobs, robs = replay(schema, seq['ops'], inputs,
                                     mm, mc, a.model_dir)
            if cyc is None:
                print("  REPLAY: no mismatch?! (TIR/simulator divergence)")
            else:
                print(f"  REPLAY in PyMTL3 model: mismatch at cycle {cyc}")
                print(f"    dut obs: {dobs}")
                print(f"    ref obs: {robs}")
    return worst


if __name__ == '__main__':
    raise SystemExit(main())
