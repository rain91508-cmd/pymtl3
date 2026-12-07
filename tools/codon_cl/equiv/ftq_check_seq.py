# ftq_check_seq.py - the directed-sequence miter for the FTQ
# pair (Part 2). For each sequence in ftq_pair.json:
#
#   the op SET at each cycle is fixed (full same-cycle
#   concurrency: insert/bac, pop, squash, reset, invalidate,
#   peek_advance, peek_reset in any combination); every
#   request payload is symbolic. The DUT (TIR extracted from
#   the translator's generated Codon at entries=4) and the C
#   reference (ftq_ref.c, encoded step by step) run in
#   lockstep; after every cycle the 19 observations of the
#   ftq_ref.c convention must agree.
#
#   exists payloads: some cycle's observations differ
#
# UNSAT per sequence -> proved for all payloads (exit 0 if
# every sequence is UNSAT). SAT -> counterexample, replayed
# in the simulator with --replay. Exit 3.
#
# Issue discipline matches the concrete gates: an element
# whose rdy is low on a path is not issued on that path (the
# reference steps without it); rdy is evaluated sequentially
# in port order, so a plain insert correctly suppresses a
# same-cycle bac (their rdy are mutually exclusive). A pop
# is issued only on paths where the reference queue is
# nonempty (the model's pop asserts on an empty head view -
# a caller bug, outside the envelope).

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import z3

import c_encode
import check_equiv
import check_seq
import extract
import tir

HERE = os.path.dirname(os.path.abspath(__file__))
_and = check_seq._and
_feasible = check_seq._feasible
_bv = check_seq._bv

DEPTH = 4
NSTATE = 65
NOBS = 19
# ftq_ref_init: all zero except status = VALID (slot 52)
REF_INIT_STATE = [0] * 52 + [1] + [0] * 12

F_INS, F_BAC, F_POP, F_SQUASH = 1, 2, 4, 8
F_RESET, F_INV, F_ADV, F_PRESET = 16, 32, 64, 128


class RefEncoder:
    def __init__(self, ll_path, step_name):
        with open(ll_path) as f:
            self.enc = c_encode.Encoder(c_encode.parse_module(f.read()))
        self.step_name = step_name
        self.n_steps = 0

    def step(self, state, ins, bac, flags, probe, assume=None):
        self.n_steps += 1
        n = self.n_steps
        obs_seed = {i: z3.BitVec(f'fobs_seed_{n}_{i}', 64)
                    for i in range(NOBS)}
        init = {'state': {i: v for i, v in enumerate(state)},
                'ins': {i: v for i, v in enumerate(ins)},
                'bac': {i: v for i, v in enumerate(bac)},
                'obs': obs_seed}
        paths = self.enc.encode_entry(
            self.step_name,
            [c_encode.Ptr('state'), c_encode.Ptr('ins'),
             c_encode.Ptr('bac'), z3.BitVecVal(flags, 64), probe,
             c_encode.Ptr('obs')], init, assume)
        if len(paths) == 1:
            p = paths[0]
            new_state = [z3.simplify(p.mem['state'][i])
                         for i in range(NSTATE)]
            obs = [z3.simplify(p.mem['obs'][i]) for i in range(NOBS)]
            return new_state, obs, p.cond
        # ftq_ref.c has payload-dependent control flow (the
        # covering walk's exit, the peek dispatch): the encoder
        # forks where sm_ref.c (branchless) did not. The paths
        # are mutually exclusive and cover the input, so merge
        # them back into one trajectory, If-selecting every
        # state and obs cell by path condition -- the same
        # merge the DUT side does at cycle boundaries.
        pairs = [(p.cond, p) for p in paths]
        new_state = [check_seq._merge_value(
            [(c, p.mem['state'][i]) for c, p in pairs])
            for i in range(NSTATE)]
        obs = [check_seq._merge_value(
            [(c, p.mem['obs'][i]) for c, p in pairs])
            for i in range(NOBS)]
        rcond = pairs[0][0]
        for c, _ in pairs[1:]:
            rcond = z3.Or(rcond, c)
        return new_state, obs, z3.simplify(rcond)


def sym_value(ex, v):
    """check_seq.sym_fields, generalized: FTQ's initial state
    nests records inside OptVals inside lists (sm._state_data
    is a tuple of OptVal(record-tuple)), so the conversion
    recurses through tuples and OptVal payloads."""
    if isinstance(v, tir.OptVal):
        return tir.OptVal(ex.const(v.present), sym_value(ex, v.value))
    if isinstance(v, tuple):
        return tuple(sym_value(ex, e) for e in v)
    if isinstance(v, (tir.FactoryVal, str)):
        return v
    return ex.const(v)


def sym_req(ex, tag):
    """One symbolic insert request: (TIR record tuple, ref
    vector, legality conditions)."""
    g = lambda n: z3.BitVec(f'{tag}_{n}', 64)  # noqa: E731
    start, end, pred, wb = g('start'), g('end'), g('pred'), g('wb')
    isbr = z3.Bool(f'{tag}_isbr')
    tk, ts, sv = g('tk'), g('ts'), g('sv')
    bb_pres = z3.Bool(f'{tag}_bb_pres')
    bb_val = g('bb')
    legal = _and(tk >= 0, tk < 4, ts >= -1, ts < 8,
                 sv >= 0, sv < 8,
                 z3.Implies(bb_pres, _and(bb_val >= 0, bb_val < 16)))
    # FTQInsertReq leaf order (ir.records['FTQInsertReq']):
    # tid, start, end, pred, is_branch, term_kind, term_slot,
    # bb_idx (Optional), window_base, slots_valid
    tup = (ex.const(0), start, end, pred, isbr, tk, ts,
           tir.OptVal(bb_pres, bb_val), wb, sv)
    vec = [ex.const(0), start, end, pred, _bv(isbr), tk, ts,
           bb_val, _bv(bb_pres), wb, sv]
    return tup, vec, legal


def _not(ex, tr):
    return z3.Not(tr) if not isinstance(tr, bool) else (not tr)


def issue_cycle(ex, ir, entry, spec, syms):
    """Issue one cycle's op set on the DUT side, forking per
    element rdy. Returns [(fields, cond, flags)] with flags
    the effective op set the reference must step."""
    partials = [(entry['fields'], entry['cond'], 0)]

    def elem(partials, ifc, args, rdy_args, bit):
        out = []
        for f, c, fl in partials:
            if rdy_args is None:
                for f2, c2, _ in extract.call_method(
                        ex, ir, [(f, c)], ifc, 'method', args):
                    out.append((f2, c2, fl | bit))
                continue
            for f1, c1, rdy in extract.call_method(
                    ex, ir, [(f, c)], ifc, 'rdy', rdy_args):
                tr = ex.truth(rdy)
                tc = _and(c1, tr)
                if _feasible(tc):
                    for f2, c2, _ in extract.call_method(
                            ex, ir, [(f1, tc)], ifc, 'method', args):
                        out.append((f2, c2, fl | bit))
                nc = _and(c1, _not(ex, tr))
                if _feasible(nc):
                    out.append((f1, nc, fl))
        return out

    z = ex.const(0)
    if spec.get('ins'):
        partials = elem(partials, 'insert', [z, syms['ins'][0]],
                        [], F_INS)
    if spec.get('bac'):
        partials = elem(partials, 'bac_to_ftq', [syms['bac'][0]],
                        [], F_BAC)
    if spec.get('pop'):
        # legality fork on the reference queue length, then
        # the port's own rdy (one-slot pending)
        out = []
        for f, c, fl in partials:
            qpos = _and(c, entry['ref_state'][48] > 0)
            if _feasible(qpos):
                out.extend(elem([(f, qpos, fl)], 'pop_head',
                                [(z, ex.const(0))], [], F_POP))
            qzero = _and(c, entry['ref_state'][48] == 0)
            if _feasible(qzero):
                out.append((f, qzero, fl))
        partials = out
    if spec.get('squash'):
        partials = elem(partials, 'squash', [z], [z], F_SQUASH)
    if spec.get('reset'):
        partials = elem(partials, 'reset_state', [z], [z], F_RESET)
    if spec.get('inv'):
        partials = elem(partials, 'invalidate_ifc', [z], [z], F_INV)
    if spec.get('adv'):
        partials = elem(partials, 'ftq_peek_advance', [z], None,
                        F_ADV)
    if spec.get('preset'):
        partials = elem(partials, 'ftq_peek_reset', [z], None,
                        F_PRESET)
    return partials


def _bv64(v):
    """Normalize an observation leaf to BitVec(64): record
    leaves arrive as Python bool/int on concrete-ish paths
    and as z3 terms on symbolic ones."""
    if isinstance(v, bool):
        return z3.BitVecVal(1 if v else 0, 64)
    if isinstance(v, int):
        return z3.BitVecVal(v & (1 << 64) - 1, 64)
    if isinstance(v, z3.BoolRef):
        return _bv(v)
    return v


def _obs_if(pres, val, absent):
    if isinstance(pres, bool):
        return val if pres else absent
    if isinstance(pres, z3.BitVecRef):
        pres = pres != 0
    return z3.If(pres, _bv64(val), _bv64(absent))


def _present_bv(pres):
    """An Optional's present flag as a 0/1 BitVec observation:
    presents arrive as Python bools, z3 Bools, or BitVec 0/1
    depending on which merge produced them."""
    if isinstance(pres, bool):
        return z3.BitVecVal(1 if pres else 0, 64)
    if isinstance(pres, z3.BoolRef):
        return _bv(pres)
    return pres


def dut_observe(ex, ir, entry, probe):
    """Sample the FTQ read interfaces on an entry's post-tick
    state, in the ftq_ref.c 19-wide convention. Forked reads
    are merged exactly as in check_seq.dut_observe."""
    partials = [{'fields': entry['fields'], 'cond': entry['cond'],
                 'obs': []}]

    def expand(partials, ifc, args, decode, canon=None):
        out = []
        for p in partials:
            results = extract.call_method(
                ex, ir, [(p['fields'], p['cond'])], ifc,
                'method', args)
            if canon is not None:
                results = [(f, c, canon(r)) for f, c, r in results]
            groups = {}
            for f, c, ret in results:
                groups.setdefault(
                    check_seq._fields_key(f), []).append((f, c, ret))
            for group in groups.values():
                f0 = group[0][0]
                cond = group[0][1]
                for _, c, _ in group[1:]:
                    cond = z3.Or(cond, c)
                ret = check_seq._merge_ret(
                    [(c, r) for _, c, r in group])
                q = dict(p, fields=f0, cond=cond, obs=list(p['obs']))
                decode(q, ret)
                out.append(q)
        return out

    z = ex.const(0)
    neg1 = z3.BitVecVal(-1, 64)
    zero = z3.BitVecVal(0, 64)
    partials = expand(partials, 'size', [z],
                      lambda q, r: q['obs'].append(r))
    partials = expand(partials, 'is_empty', [z],
                      lambda q, r: q['obs'].append(_bv(ex.truth(r))))
    partials = expand(partials, 'is_full', [z],
                      lambda q, r: q['obs'].append(_bv(ex.truth(r))))
    partials = expand(partials, 'is_ready', [z],
                      lambda q, r: q['obs'].append(_bv(ex.truth(r))))
    partials = expand(partials, 'is_head_ready', [z],
                      lambda q, r: q['obs'].append(_bv(ex.truth(r))))
    partials = expand(partials, 'num_free_entries', [z],
                      lambda q, r: q['obs'].append(r))

    def dec_flush(q, r):
        q['obs'].extend([r[0], r[1]])
    partials = expand(partials, 'get_sq_flush', [z], dec_flush)

    def dec_cover(q, r):
        q['obs'].append(_obs_if(r.present, _bv64(r.value), neg1))
    partials = expand(partials, 'bb_idx_covering_pc', [z, probe],
                      dec_cover)

    def canon_peek(r):
        # The generated peek returns a bare record tuple on
        # the present path and OptVal(absent, 0) on the absent
        # path; neither merges with the other. Canonicalize
        # both to OptVal(present, tuple) - the absent payload
        # is unobservable (dec_peek masks every leaf by
        # present), so a zero tuple stands in for it.
        zero9 = (tir.OptVal(ex.z3.BoolVal(False), ex.const(0)),
                 0, 0, 0, 0, 0, 0, 0, 0)
        if isinstance(r, tir.OptVal):
            v = r.value if isinstance(r.value, tuple) else zero9
            return tir.OptVal(r.present, v)
        if isinstance(r, tuple):
            return tir.OptVal(ex.z3.BoolVal(True), r)
        return tir.OptVal(ex.z3.BoolVal(False), zero9)

    def dec_peek(q, r):
        pres = r.present
        q['obs'].append(_present_bv(pres))
        if isinstance(r.value, tuple):
            leaves = list(r.value)
        else:
            leaves = [zero] * 9
        for i, leaf in enumerate(leaves):
            if isinstance(leaf, tir.OptVal):
                v = _obs_if(leaf.present, _bv64(leaf.value), neg1)
            else:
                v = _bv64(leaf)
            q['obs'].append(_obs_if(pres, v, zero))
    partials = expand(partials, 'ftq_peek_peek', [z], dec_peek,
                      canon_peek)
    return [(dict(entry, fields=p['fields'], cond=p['cond']),
             p['obs']) for p in partials]


def run_sequence(schema, ir, ref, seq):
    ex = tir.Executor(symbolic=True)
    fields0 = {k: sym_value(ex, v)
               for k, v in ir.initial_fields().items()}
    cycles = seq['cycles']
    syms = {}
    legal = True
    for c, spec in enumerate(cycles):
        s = {}
        if spec.get('ins'):
            s['ins'] = sym_req(ex, f'ins_{c}')
            legal = _and(legal, s['ins'][2])
        if spec.get('bac'):
            s['bac'] = sym_req(ex, f'bac_{c}')
            legal = _and(legal, s['bac'][2])
        syms[c] = s
    entries = [{'fields': fields0, 'cond': True,
                'ref_state': [z3.BitVecVal(v, 64)
                              for v in REF_INIT_STATE],
                'ref_cond': True, 'obs': [], 'ret': None}]
    for c, spec in enumerate(cycles):
        probe = ex.const(spec.get('probe', 0x1000))
        ins_vec = syms[c]['ins'][1] if 'ins' in syms[c] \
            else [ex.const(0)] * 11
        bac_vec = syms[c]['bac'][1] if 'bac' in syms[c] \
            else [ex.const(0)] * 11
        nxt = []
        for e in entries:
            for f, cc, flags in issue_cycle(ex, ir, e, spec,
                                            syms[c]):
                rs, robs, rcond = ref.step(e['ref_state'], ins_vec,
                                           bac_vec, flags, probe,
                                           legal)
                ref_cond2 = _and(e['ref_cond'], rcond)
                tf, tc_list = extract.run_tick(ex, ir, [f],
                                               reset=False)
                for f2, c_tick in zip(tf, tc_list):
                    cond2 = _and(cc, c_tick)
                    if not _feasible(cond2):
                        continue
                    e2 = dict(e, fields=f2, cond=cond2)
                    for e3, dobs in dut_observe(ex, ir, e2, probe):
                        e3['ref_state'] = rs
                        e3['ref_cond'] = ref_cond2
                        e3['obs'] = e['obs'] + [(dobs, robs)]
                        nxt.append(e3)
        entries = check_seq.merge_entries(nxt)
        if not entries:
            raise AssertionError(f"sequence died at cycle {c}")
    for e in entries:
        terms = []
        for ci, (dobs, robs) in enumerate(e['obs']):
            for oi, (d, r) in enumerate(zip(dobs, robs)):
                if isinstance(d, z3.ExprRef) \
                        and isinstance(r, z3.ExprRef) \
                        and d.sort() != r.sort():
                    raise AssertionError(
                        f"obs sort mismatch at cycle {ci} "
                        f"component {oi}: dut {d.sort()} vs "
                        f"ref {r.sort()}")
                terms.append(d != r)
        violation = _and(e['cond'], e['ref_cond'], legal,
                         z3.Or(*terms))
        solver = z3.Solver()
        solver.add(violation)
        if solver.check() == z3.sat:
            m = solver.model()

            def _long(v):
                if isinstance(v, bool):
                    return int(v)
                n = m.eval(v, model_completion=True).as_long()
                return n - (1 << 64) if n >= (1 << 63) else n

            def _bool(v):
                return bool(z3.is_true(
                    m.eval(v, model_completion=True)))

            inputs = {}
            for c, s in syms.items():
                d = {}
                for name, (tup, vec, _) in s.items():
                    d[name] = {
                        'start': _long(tup[1]), 'end': _long(tup[2]),
                        'pred': _long(tup[3]), 'isbr': _bool(tup[4]),
                        'tk': _long(tup[5]), 'ts': _long(tup[6]),
                        'bb': _long(tup[7].value)
                        if _bool(tup[7].present) else None,
                        'wb': _long(tup[8]), 'sv': _long(tup[9])}
                inputs[c] = d
            first = None
            for ci, (dobs, robs) in enumerate(e['obs']):
                dv = [_long(d) for d in dobs]
                rv = [_long(r) for r in robs]
                if dv != rv:
                    first = (ci, dv, rv)
                    break
            return ('SAT', inputs, first)
    return ('UNSAT', None, None)


def replay(schema, seq, inputs, model_module, model_class,
           model_dir):
    """Re-run a counterexample in the real PyMTL3 model under
    test and the compiled reference (test_ftq_ref drives
    both, with the simulator's own rdy discipline deciding
    the effective op set)."""
    sys.path.insert(0, HERE)
    if model_dir:
        sys.path.insert(0, os.path.abspath(model_dir))
    sys.path.insert(0, os.path.expanduser(
        "~/gem5/src/cpu/pyo3/pymtl3/o3-block-tests/FTQ"))
    import importlib

    import test_ftq_ref
    lib = test_ftq_ref.build_ref()
    ref = test_ftq_ref.Ref(lib)
    cls = getattr(importlib.import_module(model_module),
                  model_class)
    dut = cls(**dict(schema['model']['params']))
    from pymtl3 import DefaultPassGroup
    dut.apply(DefaultPassGroup())
    dut.sim_reset()
    for c, spec in enumerate(seq['cycles']):
        cyc = test_ftq_ref.C(probe=spec.get('probe', 0x1000))
        for name, key in (('ins', 'ins'), ('bac', 'bac')):
            if spec.get(key) and c in inputs and name in inputs[c]:
                cyc[key] = inputs[c][name]
        # the simulator's own discipline decides effectiveness
        if cyc['ins'] is not None and not dut.insert.rdy():
            cyc['ins'] = None
        if cyc['bac'] is not None and not dut.bac_to_ftq.rdy():
            cyc['bac'] = None
        cyc['pop'] = bool(spec.get('pop')) \
            and dut.sm.peek_front(0) is not None
        cyc['squash'] = bool(spec.get('squash'))
        cyc['reset'] = bool(spec.get('reset'))
        cyc['inv'] = bool(spec.get('inv'))
        cyc['adv'] = bool(spec.get('adv'))
        cyc['preset'] = bool(spec.get('preset'))
        test_ftq_ref.issue_sim(dut, cyc)
        robs = ref.step(cyc)
        dut.sim_tick()
        sobs = test_ftq_ref.sim_observe(dut, cyc['probe'])
        if robs != sobs:
            return c, sobs, robs
    return None, None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--schema',
                    default=os.path.join(HERE, 'ftq_pair.json'))
    ap.add_argument('--model-module')
    ap.add_argument('--model-class')
    ap.add_argument('--model-dir')
    ap.add_argument('--replay', action='store_true')
    a = ap.parse_args()
    with open(a.schema) as f:
        schema = json.load(f)
    mm = a.model_module or schema['model']['module']
    mc = a.model_class or schema['model']['class']
    ir = check_equiv.extract_ir(schema, mm, mc, a.model_dir)
    ll = os.path.join(HERE, schema['reference']['llvm_ir'])
    ref = RefEncoder(ll, schema['reference']['step'])
    worst = 0
    for seq in schema['sequences']:
        t0 = time.time()
        status, inputs, first = run_sequence(schema, ir, ref, seq)
        print(f"  [{time.time() - t0:.1f}s]", flush=True)
        if status == 'UNSAT':
            print(f"EQUIVALENT: sequence {seq['name']} "
                  f"({len(seq['cycles'])} cycles, all payloads)")
            continue
        worst = 3
        print(f"COUNTEREXAMPLE: sequence {seq['name']}")
        if first is not None:
            c, dv, rv = first
            print(f"  first mismatch at cycle {c}:")
            print(f"    dut obs: {dv}")
            print(f"    ref obs: {rv}")
        if a.replay:
            cyc, sobs, robs = replay(schema, seq, inputs, mm, mc,
                                     a.model_dir)
            if cyc is None:
                print("  REPLAY: no mismatch?! "
                      "(TIR/simulator divergence)")
            else:
                print(f"  REPLAY in PyMTL3 model: mismatch at "
                      f"cycle {cyc}")
                print(f"    sim obs: {sobs}")
                print(f"    ref obs: {robs}")
    return worst


if __name__ == '__main__':
    raise SystemExit(main())
