# ftq_check_sym.py - the symbolic-op miter for the FTQ pair,
# in check_sym's shape, under the ruled transaction model
# (grill (c), 2026-12-03):
#
#   each cycle issues ONE primary op - idle, insert, bac,
#   pop, invalidate, peek_advance, peek_reset, reset_state -
#   chosen symbolically, plus an independent symbolic squash
#   flag; request payloads are symbolic; the probe pc is
#   fixed. The F-07 squash-drops-insert and D14
#   squash-suppresses-pop contracts are inside the envelope;
#   reset races and advance x pop suppression ride the
#   directed sequences (ftq_check_seq.py).
#
#   exists op sequence + payloads (length L): some cycle's
#   observations differ between DUT and reference
#
# States merge at every cycle boundary (merge_all, from
# check_sym): one entry survives per cycle, its fields and
# reference state If-selected over the cycle's forks. An op
# whose rdy is low, and a pop on an empty queue, act as
# no-ops on that path, in both model and reference.
# UNSAT -> proved for all sequences of length L (exit 0);
# SAT -> counterexample, replayed with --replay (exit 3).

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import z3

import check_equiv
import check_seq
import extract
import ftq_check_seq as fseq
import tir

HERE = os.path.dirname(os.path.abspath(__file__))
_and = check_seq._and
_feasible = check_seq._feasible
_merge_value = check_seq._merge_value

NSTATE = fseq.NSTATE
NOBS = fseq.NOBS
PROBE = 0x1000

# primary op codes
OP_IDLE, OP_INS, OP_BAC, OP_POP = 0, 1, 2, 3
OP_INV, OP_ADV, OP_PRESET, OP_RESET = 4, 5, 6, 7
PRIMARY_SPEC = {
    OP_IDLE: {}, OP_INS: {'ins': 1}, OP_BAC: {'bac': 1},
    OP_POP: {'pop': 1}, OP_INV: {'inv': 1}, OP_ADV: {'adv': 1},
    OP_PRESET: {'preset': 1}, OP_RESET: {'reset': 1},
}


def _simp(v):
    """Simplify a merged value before it enters the next
    cycle: at FTQ width the unsimplified If-chains make every
    later fork-feasibility simplify pay for the whole merge
    history. OptVals and tuples simplify componentwise."""
    if isinstance(v, tir.OptVal):
        return tir.OptVal(_simp(v.present), _simp(v.value))
    if isinstance(v, tuple):
        return tuple(_simp(x) for x in v)
    if isinstance(v, z3.ExprRef):
        return z3.simplify(v)
    return v


def merge_groups(cyc):
    """Group entries by reference trajectory and merge only
    within a group (check_seq.merge_entries' discipline):
    the tick forks of ONE variant merge into small If-chains,
    but distinct variants keep separate entries with
    single-path fields, instead of one entry whose every
    field is an If-chain over all variants. Entry count per
    cycle is then the number of distinct reference
    trajectories, and per-entry tick cost stays near the
    directed checker's."""
    from check_seq import _vkey
    groups = {}
    for e in cyc:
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
            m = dict(group[0])
            m['cond'] = z3.simplify(
                z3.Or(*[e['cond'] for e in group]))
            m['fields'] = {
                k: _simp(_merge_value([(c, e['fields'][k])
                                       for c, e in pairs]))
                for k in group[0]['fields']}
            m['robs'] = [
                _merge_value([(c, e['robs'][j])
                              for c, e in pairs])
                for j in range(NOBS)]
            out.append(m)
        except Exception:
            out.extend(group)
    return out


def dedup_entries(entries):
    """Collapse entries that reached the same (reference
    state, DUT fields, current ref obs) by different paths:
    conditions Or together and the observation histories
    merge by condition selection, which preserves the
    violation condition exactly (a mismatch is reachable in
    the merged entry iff it was reachable in either source).
    Without this the grouped checker's entry count grows
    ~x14 per cycle; with it, entries that differ only in
    payload history collapse."""
    from check_seq import _vkey
    groups = {}
    for e in entries:
        key = (tuple(_vkey(v) for v in e['ref_state']),
               _vkey(e['ref_cond']),
               tuple(_vkey(v) for v in e['fields'].values()),
               tuple(_vkey(v) for v in e['robs']))
        groups.setdefault(key, []).append(e)
    out = []
    for group in groups.values():
        if len(group) == 1:
            out.append(group[0])
            continue
        try:
            pairs = [(e['cond'], e) for e in group]
            m = dict(group[0])
            m['cond'] = z3.simplify(
                z3.Or(*[e['cond'] for e in group]))
            obs = []
            for ci in range(len(group[0]['obs'])):
                dobs = [_merge_value(
                    [(c, e['obs'][ci][0][oi]) for c, e in pairs])
                    for oi in range(NOBS)]
                robs = [_merge_value(
                    [(c, e['obs'][ci][1][oi]) for c, e in pairs])
                    for oi in range(NOBS)]
                obs.append((dobs, robs))
            m['obs'] = obs
            out.append(m)
        except Exception:
            out.extend(group)
    return out


def merge_all(entries):
    """check_sym.merge_all, FTQ widths: collapse a cycle's
    entries into one, If-selecting fields, reference state
    and the whole observation history by path condition.
    Falls back to the unmerged list if a value kind cannot
    merge."""
    if len(entries) <= 1:
        return entries
    try:
        pairs = [(e['cond'], e) for e in entries]
        merged = dict(entries[0])
        merged['cond'] = z3.simplify(
            z3.Or(*[e['cond'] for e in entries]))
        merged['fields'] = {
            k: _simp(_merge_value([(c, e['fields'][k])
                                   for c, e in pairs]))
            for k in entries[0]['fields']}
        merged['ref_state'] = [
            _simp(_merge_value([(c, e['ref_state'][j])
                                for c, e in pairs]))
            for j in range(NSTATE)]
        merged['ref_cond'] = z3.simplify(z3.Or(*[
            _and(e['cond'], e['ref_cond']) for e in entries]))
        merged['ret'] = _merge_value(
            [(c, e['ret']) for c, e in pairs])
        merged['robs'] = [
            _merge_value([(c, e['robs'][j]) for c, e in pairs])
            for j in range(NOBS)]
        merged['obs'] = [
            ([_merge_value([(c, e['obs'][ci][0][j])
                            for c, e in pairs])
              for j in range(NOBS)],
             [_merge_value([(c, e['obs'][ci][1][j])
                            for c, e in pairs])
              for j in range(NOBS)])
            for ci in range(len(entries[0]['obs']))]
        return [merged]
    except Exception:
        return entries


def run_symbolic(schema, ir, ref, n_cycles):
    ex = tir.Executor(symbolic=True)
    fields0 = {k: fseq.sym_value(ex, v)
               for k, v in ir.initial_fields().items()}
    # COI trimming (ruled 2026-12-03 (b)): fields outside
    # the observation closure (coi.field_closure) cannot
    # influence any observation or closure field, so their
    # carried values are re-pinned to the reset values at
    # every cycle boundary. For FTQ these are the 18 perf
    # counters and the 4 SM pair-logging fields.
    import coi
    _closure, coi_outside, _S = coi.field_closure(ir, [
        'insert', 'bac_to_ftq', 'pop_head', 'squash',
        'reset_state', 'invalidate_ifc', 'ftq_peek_advance',
        'ftq_peek_reset', 'size', 'is_empty', 'is_full',
        'is_ready', 'is_head_ready', 'num_free_entries',
        'get_sq_flush', 'ftq_peek_peek', 'ftq_peek_valid',
        'bb_idx_covering_pc'])
    print(f'  COI: {len(coi_outside)} of {len(ir.fields)} '
          f'fields outside the closure, re-pinned per cycle')
    ops = [z3.BitVec(f'op_{c}', 64) for c in range(n_cycles)]
    sqs = [z3.Bool(f'squash_{c}') for c in range(n_cycles)]
    reqs = [fseq.sym_req(ex, f'req_{c}') for c in range(n_cycles)]
    legal = True
    for c in range(n_cycles):
        legal = _and(legal, ops[c] >= 0, ops[c] < 8, reqs[c][2])
    entries = [{'fields': fields0, 'cond': True,
                'ref_state': [z3.BitVecVal(v, 64)
                              for v in fseq.REF_INIT_STATE],
                'ref_cond': True, 'obs': [],
                'ret': ex.const(0), 'robs': None}]
    probe = ex.const(PROBE)
    for c in range(n_cycles):
        req_tup, req_vec, _ = reqs[c]
        syms = {'ins': (req_tup, req_vec, True),
                'bac': (req_tup, req_vec, True)}
        nxt = []
        for e in entries:
            cyc = []
            for v in range(8):
                for sq in (False, True):
                    cond = _and(e['cond'], ops[c] == v,
                                sqs[c] if sq else z3.Not(sqs[c]))
                    if not _feasible(cond):
                        continue
                    spec = dict(PRIMARY_SPEC[v])
                    if sq:
                        spec['squash'] = 1
                    e1 = dict(e, cond=cond)
                    for f, cc, flags in fseq.issue_cycle(
                            ex, ir, e1, spec, syms):
                        ins_vec = req_vec if flags & fseq.F_INS \
                            else [ex.const(0)] * 11
                        bac_vec = req_vec if flags & fseq.F_BAC \
                            else [ex.const(0)] * 11
                        rs, robs, rcond = ref.step(
                            e['ref_state'], ins_vec, bac_vec,
                            flags, probe, legal)
                        ref_cond2 = _and(e['ref_cond'], rcond)
                        tf, tc_list = extract.run_tick(
                            ex, ir, [f], reset=False)
                        for f2, c_tick in zip(tf, tc_list):
                            cond2 = _and(cc, c_tick)
                            if not _feasible(cond2):
                                continue
                            cyc.append(dict(
                                e, fields=f2, cond=cond2,
                                ref_state=rs, ref_cond=ref_cond2,
                                robs=robs))
            # Observe once per reference-trajectory group
            # (merge_groups), not once per variant and not
            # once over a fully merged state: reads over a
            # group's fields yield the merge of the group's
            # reads, and distinct variants keep separate,
            # cheap entries.
            for m in merge_groups(cyc):
                for e4, dobs in fseq.dut_observe(ex, ir, m, probe):
                    e4['obs'] = m['obs'] + [(dobs, m['robs'])]
                    nxt.append(e4)
        for e in nxt:
            for f in coi_outside:
                e['fields'][f] = fields0[f]
        entries = dedup_entries(nxt)
        if not entries:
            raise AssertionError(f"all paths died at cycle {c}")
        print(f"  cycle {c}: {len(entries)} entr"
              f"{'y' if len(entries) == 1 else 'ies'}",
              flush=True)
    for e in entries:
        terms = []
        for ci, (dobs, robs) in enumerate(e['obs']):
            for d, r in zip(dobs, robs):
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
            specs = []
            for c in range(n_cycles):
                v = _long(ops[c])
                sq = _bool(sqs[c])
                spec = dict(PRIMARY_SPEC[v])
                if sq:
                    spec['squash'] = 1
                spec['probe'] = PROBE
                specs.append(spec)
                tup = reqs[c][0]
                req = {
                    'start': _long(tup[1]), 'end': _long(tup[2]),
                    'pred': _long(tup[3]), 'isbr': _bool(tup[4]),
                    'tk': _long(tup[5]), 'ts': _long(tup[6]),
                    'bb': _long(tup[7].value)
                    if _bool(tup[7].present) else None,
                    'wb': _long(tup[8]), 'sv': _long(tup[9])}
                d = {}
                if v == OP_INS:
                    d['ins'] = req
                elif v == OP_BAC:
                    d['bac'] = req
                inputs[c] = d
            first = None
            for ci, (dobs, robs) in enumerate(e['obs']):
                dv = [_long(d) for d in dobs]
                rv = [_long(r) for r in robs]
                if dv != rv:
                    first = (ci, dv, rv)
                    break
            return ('SAT', {'cycles': specs}, inputs, first)
    return ('UNSAT', None, None, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--schema',
                    default=os.path.join(HERE, 'ftq_pair.json'))
    ap.add_argument('--cycles', type=int, default=6)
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
    ref = fseq.RefEncoder(ll, schema['reference']['step'])
    t0 = time.time()
    status, seq, inputs, first = run_symbolic(schema, ir, ref,
                                              a.cycles)
    print(f"  [{time.time() - t0:.1f}s]", flush=True)
    if status == 'UNSAT':
        print(f"EQUIVALENT: all (primary + squash) sequences of "
              f"length {a.cycles}, all payloads")
        return 0
    print(f"COUNTEREXAMPLE at length {a.cycles}: {seq}")
    if first is not None:
        c, dv, rv = first
        print(f"  first mismatch at cycle {c}:")
        print(f"    dut obs: {dv}")
        print(f"    ref obs: {rv}")
    if a.replay:
        cyc, sobs, robs = fseq.replay(schema, seq, inputs, mm, mc,
                                      a.model_dir)
        if cyc is None:
            print("  REPLAY: no mismatch?! "
                  "(TIR/simulator divergence)")
        else:
            print(f"  REPLAY in PyMTL3 model: mismatch at "
                  f"cycle {cyc}")
            print(f"    sim obs: {sobs}")
            print(f"    ref obs: {robs}")
    return 3


if __name__ == '__main__':
    raise SystemExit(main())
