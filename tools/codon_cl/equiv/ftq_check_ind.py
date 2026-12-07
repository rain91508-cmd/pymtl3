#!/usr/bin/env python3
"""ftq_check_ind.py - the inductive step checker for the FTQ
pair (Stage B of the FTQ invariant program, ruled
2026-12-03: Stage A+B as one step, Stage C waits for these
numbers).

    base: the reset state satisfies the coupling invariant
          (ftq_invariant.py) - a concrete check.
    step: from ANY state pair satisfying the invariant
          (plus the cell's case split), one cycle of the
          cell's primary op (the ruled (c) shape via
          ftq_check_seq.issue_cycle) produces equal
          observations and a state pair satisfying the
          invariant again.

This program runs the BASE case and individual PROBE cells
only (--op/--qlen/--cursor). The full step grid (Stage C)
is a separate ruling that waits for the probe cells'
per-cell costs measured here.

Cheap-family extension (2026-12-04, ruled after Stage B):
the op set also carries 'reset' (reset_state alone),
'squash' (the independent squash flag, no primary op) and
'adv' (ftq_peek_advance alone) - the control/cursor ops
whose ticks do not write payload or chain, probed at
qlen2 to price a control-and-cursor family grid. The
specs ride ftq_check_seq.issue_cycle's existing element
handling (F_RESET / F_SQUASH / F_ADV); no request payload
is needed for any of them.

Tractability, built in from the start (SM's fixes):
invariant-fixed fields keep their initial values in
sym_init_fields (every pending count/slot/flag the
pending clause fixes); the 22 COI out-of-closure fields
keep their reset values (coi.field_closure - they cannot
influence any observation or closure field); the cell
splits on qlen (and cursor mode where named); run_tick is
seeded with the invariant via conds= so fork pruning can
use it. Executor-dropped paths are audited: a dropped path
feasible under the invariant is an ENVELOPE verdict, not
a silent pass.

Exit status: 0 = base + cell proven (UNSAT), 3 = SAT
(counterexample, kind OBS / INV / ENVELOPE) or BASE_FAIL.
"""

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import z3  # noqa: E402

import check_equiv  # noqa: E402
import check_seq  # noqa: E402
import coi  # noqa: E402
import extract  # noqa: E402
import ftq_bb_cover  # noqa: E402
import ftq_check_seq as fseq  # noqa: E402
import ftq_invariant  # noqa: E402
import tir  # noqa: E402

_and = check_seq._and
_feasible = check_seq._feasible
NSTATE = fseq.NSTATE
REF_INIT_STATE = fseq.REF_INIT_STATE

CALLED_IFCS = [
    'insert', 'bac_to_ftq', 'pop_head', 'squash',
    'reset_state', 'invalidate_ifc', 'ftq_peek_advance',
    'ftq_peek_reset', 'size', 'is_empty', 'is_full',
    'is_ready', 'is_head_ready', 'num_free_entries',
    'get_sq_flush', 'ftq_peek_peek', 'ftq_peek_valid',
    'bb_idx_covering_pc']

# fields the pending clause fixes at the boundary: their
# initial values are the only invariant values, so they
# are not quantified over (SM's sym_init_fields rule).
_PINNED = {'_pending_insert', '_pending_bac_insert',
           '_pending_pop_tid', '_pending_squash',
           '_pending_reset_state'}

# -------------------------------------------------------
# Witness dump (diagnosis extension, 2026-12-04): on a SAT
# cell, print the satisfying model in readable form - the
# mismatched observation(s), the pre-state on both sides,
# and whether the model actually satisfies the invariant
# and the cell's split facts (the H3 check). Diagnosis
# only; no verdict logic changes.
# -------------------------------------------------------
OBS_NAMES = ['size', 'is_empty', 'is_full', 'is_ready',
             'is_head_ready', 'num_free_entries',
             'sq_flush_bits', 'sq_flush_seq', 'bb_cover',
             'peek_valid', 'peek_bb', 'peek_start_pc',
             'peek_end_pc', 'peek_pred_target',
             'peek_is_branch', 'peek_term_kind',
             'peek_term_slot', 'peek_window_base',
             'peek_slots_valid']
REF_LEAF_NAMES = ['tid', 'start_pc', 'end_pc', 'pred_target',
                  'is_branch', 'term_kind', 'term_slot',
                  'bb_val', 'bb_present', 'valid',
                  'window_base', 'slots_valid']
REF_TAIL_NAMES = {48: 'qlen', 49: 'cursor_pos',
                  50: 'cursor_mode', 51: 'ftq_count',
                  52: 'ftq_status', 53: 'flush_bits',
                  54: 'flush_seq', 55: 'pend_squash',
                  56: 'pend_reset', 57: 'pend_pop',
                  58: 'pend_ins_took', 59: 'pend_bac_took',
                  60: 'pend_inv_applies', 61: 'flush_pend_valid',
                  62: 'flush_pend_bits', 63: 'flush_pend_seq',
                  64: 'inv_flag'}

_WIT_PRE_KEYS = [
    'sm._next_head', 'sm._next_tail', 'sm._next_count',
    'sm._next_free_head', 'sm._next_nxt_ptr',
    'sm._next_peek_head', 'sm._next_peek_parked',
    'sm._state_head', 'sm._state_tail', 'sm._state_count',
    'sm._state_free_head', 'sm._state_nxt_ptr',
    'sm._state_peek_head', 'sm._state_peek_parked',
    'sm._state_data', 'sm._next_data_upd_count',
    'sm._next_data_upd_idx', 'sm._next_data_upd_val',
    '_state_ftq_count', '_state_ftq_status',
    '_state_sq_flush_bits', '_state_sq_flush_seq',
    '_next_ftq_count', '_next_ftq_status',
    '_next_sq_flush_bits', '_next_sq_flush_seq',
    '_pending_invalidate', '_pending_insert',
    '_pending_bac_insert', '_pending_pop_tid',
    '_pending_squash', '_pending_reset_state']
_WIT_POST_KEYS = [
    'sm._next_head', 'sm._next_tail', 'sm._next_count',
    'sm._next_free_head', 'sm._next_nxt_ptr',
    'sm._next_peek_head', 'sm._next_peek_parked',
    'sm._next_data_upd_count', '_next_ftq_count',
    '_next_ftq_status', '_next_sq_flush_bits',
    '_next_sq_flush_seq', '_pending_invalidate']


def _ev(m, v):
    """Evaluate a TIR/z3 value under solver model m into a
    plain readable Python value."""
    if isinstance(v, tir.OptVal):
        return {'present': _ev(m, v.present),
                'value': _ev(m, v.value)}
    if isinstance(v, tuple):
        return [_ev(m, e) for e in v]
    if isinstance(v, bool):
        return v
    if isinstance(v, int):
        return v
    if isinstance(v, (tir.FactoryVal, str)):
        return repr(v)
    if z3.is_bool(v):
        return z3.is_true(m.eval(v, model_completion=True))
    if isinstance(v, z3.BitVecRef):
        return m.eval(v, model_completion=True).as_signed_long()
    return str(v)


def _ev_fields(m, fields, keys):
    out = {}
    for k in keys:
        if k in fields:
            out[k] = _ev(m, fields[k])
    for k in sorted(fields):
        if k.startswith('sm._pending_') \
                and k.endswith('_count'):
            out[k] = _ev(m, fields[k])
    return out


def _print_ref_state(tag, rv):
    print(f'  {tag}:')
    for p in range(4):
        ent = {REF_LEAF_NAMES[j]: rv[p * 12 + j]
               for j in range(12)}
        print(f'    entry[{p}]: {ent}')
    tail = {REF_TAIL_NAMES[i]: rv[i] for i in range(48, 65)}
    print(f'    tail: {tail}')


def dump_witness(m, kind, e, fields_pre, rstate_pre):
    print(f'=== WITNESS DUMP kind={kind} ===', flush=True)
    print('  assumed-fact checks under the model:')
    print('    pre-state invariant:',
          _ev(m, ftq_invariant.inv_formula(fields_pre,
                                           rstate_pre)))
    for gname, gfn in ftq_invariant.CLAUSES.items():
        print(f'    pre clause {gname}:',
              _ev(m, gfn(fields_pre, rstate_pre)))
    print('    entry cond:', _ev(m, e['cond']),
          ' ref_cond:', _ev(m, e['ref_cond']))
    print('  observation comparison (post-step):')
    for ci, (dobs, robs) in enumerate(e['obs']):
        for oi, (d, r) in enumerate(zip(dobs, robs)):
            dv, rv = _ev(m, d), _ev(m, r)
            mark = '  <-- MISMATCH' if dv != rv else ''
            print(f'    obs[{oi}] {OBS_NAMES[oi]}: '
                  f'DUT={dv} REF={rv}{mark}')
    rv_pre = [_ev(m, v) for v in rstate_pre]
    _print_ref_state('REF pre-state', rv_pre)
    print('  DUT pre-state fields:')
    for k, v in _ev_fields(m, fields_pre,
                           _WIT_PRE_KEYS).items():
        print(f'    {k} = {v}')
    rv_post = [_ev(m, v) for v in e['ref_state']]
    _print_ref_state('REF post-state', rv_post)
    print('  post-state invariant clauses under the model:')
    for gname, gfn in ftq_invariant.CLAUSES.items():
        print(f'    post clause {gname}:',
              _ev(m, gfn(e['fields'], e['ref_state'])))
    print('  DUT post-state fields:')
    for k, v in _ev_fields(m, e['fields'],
                           _WIT_POST_KEYS).items():
        print(f'    {k} = {v}')
    print('=== END WITNESS DUMP ===', flush=True)


def _fresh_entry(tag):
    """A fresh symbolic FTQEntry record tuple."""
    g = lambda n: z3.BitVec(f'{tag}_{n}', 64)  # noqa: E731
    return (g('tid'), g('start'), g('end'), g('pred'),
            z3.Bool(f'{tag}_isbr'), g('tk'), g('ts'),
            tir.OptVal(z3.Bool(f'{tag}_bbp'), g('bb')),
            z3.Bool(f'{tag}_valid'), g('wb'), g('sv'))


def _fresh(tag, v):
    if isinstance(v, tir.OptVal):
        if isinstance(v.value, tuple):
            payload = tuple(_fresh(f'{tag}_{i}', e)
                            for i, e in enumerate(v.value))
        else:
            payload = z3.BitVec(f'{tag}_v', 64)
        return tir.OptVal(z3.Bool(f'{tag}_p'), payload)
    if isinstance(v, tuple):
        return tuple(_fresh(f'{tag}_{i}', e)
                     for i, e in enumerate(v))
    if isinstance(v, bool):
        return z3.Bool(tag)
    if isinstance(v, (tir.FactoryVal, str)):
        return v
    return z3.BitVec(tag, 64)


def sym_init_fields(ex, initial, outside):
    out = {}
    for k, v in initial.items():
        keep = k in outside or k in _PINNED \
            or 'cfg' in k \
            or isinstance(v, (tir.FactoryVal, str)) \
            or (('_pending_' in k) and k.endswith('_count'))
        if keep:
            out[k] = fseq.sym_value(ex, v)
        elif k == 'sm._next_data_upd_val':
            # the initial payloads are absent placeholders
            # (int 0); the real payload type is FTQEntry
            out[k] = tuple(
                tir.OptVal(z3.Bool(f's_updv_{i}_p'),
                           _fresh_entry(f's_updv_{i}'))
                for i in range(9))
        else:
            out[k] = _fresh(f's_{k}', v)
    return out


def base_case(ir):
    ex = tir.Executor(symbolic=True)
    fields0 = {k: fseq.sym_value(ex, v)
               for k, v in ir.initial_fields().items()}
    ref0 = [z3.BitVecVal(v, 64) for v in REF_INIT_STATE]
    val = z3.simplify(ftq_invariant.inv_formula(fields0, ref0))
    return z3.is_true(val)


def _step_entries(ex, ir, ref, entry, spec, syms, legal, qlen,
                  cursor_mode, op, probe, t0, tag=''):
    """One issue -> ref-step -> tick -> observe pass from the
    entry's seed condition (run_cell's step body, factored
    out 2026-12-06 so the bb_cover COI slice can run the
    same pass from a sliced seed). Returns (entries,
    audits); issue audits carry the entry's own seed as
    their base condition."""
    audits = []

    def mark():
        return len(ex.dropped)

    m = mark()
    partials = fseq.issue_cycle(ex, ir, entry, spec, syms)
    for d in ex.dropped[m:]:
        audits.append((entry['cond'], d, f'issue {op}'))
    print(f"  {tag}issue: {len(partials)} partial(s) "
          f"[{time.time() - t0:.1f}s]", flush=True)
    ins_vec = syms['ins'][1] if 'ins' in syms else [ex.const(0)] * 11
    nxt = []
    for f, cc, flags in partials:
        # the encoder's assume is a pruning seed only; the
        # invariant travels in cc and the final check, as in
        # ftq_check_seq.run_sequence. The seed must carry
        # the cell's ref-state splits (qlen, cursor mode):
        # ftq_ref's loops are bounded by st[48], which is a
        # free variable here, and without the split they
        # unroll past the encoder's block-visit bound. The
        # full invariant as seed made the pruner drop every
        # path, so the seed is exactly these split facts.
        seed = _and(legal, entry['ref_state'][48] == qlen)
        if cursor_mode is not None:
            seed = _and(seed, entry['ref_state'][50] == cursor_mode)
        rs, robs, rcond = ref.step(entry['ref_state'], ins_vec,
                                   [ex.const(0)] * 11, flags,
                                   probe, seed)
        ref_cond2 = _and(True, rcond)
        m = mark()
        tf, tc_list = extract.run_tick(ex, ir, [f], reset=False,
                                       conds=[cc])
        for d in ex.dropped[m:]:
            audits.append((cc, d, f'tick {op}'))
        for f2, c_tick in zip(tf, tc_list):
            cond2 = _and(cc, c_tick)
            if not _feasible(cond2):
                continue
            e2 = dict(entry, fields=f2, cond=cond2)
            m = mark()
            for e3, dobs in fseq.dut_observe(ex, ir, e2, probe):
                e3['ref_state'] = rs
                e3['ref_cond'] = ref_cond2
                e3['obs'] = entry['obs'] + [(dobs, robs)]
                nxt.append(e3)
            for d in ex.dropped[m:]:
                audits.append((cond2, d, 'observe'))
    entries = check_seq.merge_entries(nxt)
    print(f"  {tag}step: {len(entries)} entr"
          f"{'y' if len(entries) == 1 else 'ies'} after merge "
          f"[{time.time() - t0:.1f}s]", flush=True)
    return entries, audits


# -------------------------------------------------------
# bb_cover COI slice (2026-12-06, ruled). The bb_cover
# observation (obs[8], bb_idx_covering_pc) is the adv
# cell's wall under every formulation tried: monolithic
# > 3,520 s unfinished, case-split on the covering entry
# > 6,296 s on case entry0 alone. Both asserted the FULL
# invariant plus the full step facts. The slice rebuilds
# the query from a sliced seed: the dependency cone of
# the bb_cover mismatch (coi summaries: the covering
# method's ret deps, closed over the step's drivers) and
# only the invariant conjuncts that touch the cone. The
# sliced pass runs the same issue/tick/observe pipeline
# from the sliced seed, so its condition carries the
# sliced invariant plus its own step facts and nothing
# else. Weaker seed -> less pruning -> the sliced pass's
# behaviors cover the main pass's, so a sliced UNSAT
# proves the main query's bb_cover too. A sliced SAT is
# believed only if its witness satisfies the FULL
# invariant (checked under the model); otherwise the
# slice is inconclusive and the case-split check in the
# main pass decides, exactly as before.
#
# Soundness guard (mandatory): after the sliced pass
# builds its bb_cover terms, their z3 ASTs are walked
# and every field atom they mention must lie in the
# static cone. An atom outside the cone means the cone
# computation missed a read; the sliced query is then
# aborted and reported, never silently widened, and no
# verdict is taken from it.
#
# Repairs landed with the dedicated-term ruling
# (2026-12-06), after the first slice run aborted on
# this audit: (1) the reference side of the query is
# ftq_bb_cover's dedicated term, not the encoder's
# obs[8] (whose atom set is the whole ref state by
# construction); (2) the cone closure in _bb_cone also
# absorbs the pipeline drivers' cond_deps - coi gained
# a path-condition summary for the dependence that
# path merging creates (the audit's two DUT fields,
# sm._next_peek_head / _next_peek_parked, enter the
# built term through merged conditions, not through
# the covering method's reads); (3) _sliced_inv
# widens the cones to a fixpoint with its own conjunct
# selection, so the cones describe the sliced seed's
# atoms exactly (the cursor clause's seated conjunct
# carries the peek fields into the seed itself).
# -------------------------------------------------------
_OP_IFCS = {'ins': ['insert'], 'pop': ['pop_head'],
            'reset': ['reset_state'], 'squash': ['squash'],
            'adv': ['ftq_peek_advance']}
# ref slots the covering computation reads (ftq_ref.c
# obs[8]): qlen (48) and, per queue position, start (1),
# end (2), bb_val (7), bb_present (8). For the ops whose
# cells run here the step maps those slots identically
# (adv/reset/squash touch no entry slot; the audit below
# verifies the built term stays inside this set).
_REF_BB_SLOTS = {48} | {p * 12 + j for p in range(4)
                        for j in (1, 2, 7, 8)}


def _bb_cone(ir, S, op):
    """Static dependency cone of the bb_cover mismatch in
    pre-state field atoms: coi ret_deps of
    bb_idx_covering_pc, closed over the step's drivers
    (tick blocks; the cell op's issue method; any
    dut_observe read that actually writes - the pure
    observations write nothing today, but the inclusion
    is data-driven, not assumed). Returns (cone, seed).

    The closure runs TWO rules to a joint fixpoint. The
    write rule (above) is value dependence. The cond rule
    absorbs every pipeline driver's cond_deps (coi's
    path-condition summary): the checker builds the
    observed terms by merging the forked paths of the
    issue, the tick and the observe reads (merge_entries
    / _merge_ret If-chains over the full path
    conditions), so a built term mentions every field
    read by any branch condition along those executions -
    e.g. the SM tick's _compute_next branches on the
    peek cursor (sm._next_peek_head / _next_peek_parked)
    in its peek-advance step, although neither the
    covering method nor any write to a walk field reads
    them. The 2026-12-06 slice audit found exactly those
    two fields in the built term, outside the write-only
    cone; the cond rule is the mechanism-level fix (the
    covering method's own ret_deps was never wrong - the
    dependence enters through the merged conditions, a
    class the summaries did not represent)."""
    fns = coi.function_table(ir)
    seed = set()
    for kind in ('method', 'rdy'):
        key = f'ifc:bb_idx_covering_pc:{kind}'
        if key in S.ret:
            seed |= {a[1] for a in S.ret[key] if a[0] == 'f'}
    drivers = []
    for phase in ir.blocks:
        for i in range(len(ir.blocks[phase])):
            drivers.append(f'blk:{phase}:{i}')
    op_ifcs = _OP_IFCS.get(op, [])
    for name in list(op_ifcs) + CALLED_IFCS:
        key = f'ifc:{name}:method'
        if key in fns and (name in op_ifcs
                           or S.writes.get(key)):
            drivers.append(key)
    cond_drivers = list(drivers)
    for name in CALLED_IFCS:
        key = f'ifc:{name}:method'
        if key in fns and key not in cond_drivers:
            cond_drivers.append(key)
    cone = set(seed)
    changed = True
    while changed:
        changed = False
        for key in drivers:
            for f, atoms in S.writes[key].items():
                if f in cone:
                    add = {a[1] for a in atoms if a[0] == 'f'}
                    if not add <= cone:
                        cone |= add
                        changed = True
        for key in cond_drivers:
            add = coi.cond_fields(S, key)
            if not add <= cone:
                cone |= add
                changed = True
    return cone, seed


def _atom_classifier(field_names):
    """Map a free-symbol name to its atom: ('f', field) for
    the s_<field>... initial-field symbols (longest field
    name wins; the sm._next_data_upd_val payloads ride
    s_updv_* names), ('r', slot) for r_<i> ref symbols,
    ('dc', name) for the executor's don't-care symbols
    (fresh unconstrained values, not field reads), and
    ('?', name) for anything else."""
    names = sorted(field_names, key=len, reverse=True)

    def classify(name):
        if name.startswith('_dc_'):
            return ('dc', name)
        if name.startswith('r_') and name[2:].isdigit():
            return ('r', int(name[2:]))
        if name.startswith('s_'):
            rest = name[2:]
            if rest.startswith('updv_'):
                return ('f', 'sm._next_data_upd_val')
            for fn in names:
                if rest == fn or rest.startswith(fn + '_'):
                    return ('f', fn)
        return ('?', name)

    return classify


def _term_atoms(v, classify):
    """Every free-variable atom a z3 term mentions. This
    z3 build hash-conses ASTs, so get_id() is an exact
    identity key among live terms and the seen-set is a
    sound traversal memo."""
    out = set()
    seen = set()
    stack = [v]
    while stack:
        e = stack.pop()
        if not isinstance(e, z3.ExprRef):
            continue
        i = e.get_id()
        if i in seen:
            continue
        seen.add(i)
        if z3.is_const(e) \
                and e.decl().kind() == z3.Z3_OP_UNINTERPRETED:
            out.add(classify(e.decl().name()))
        else:
            stack.extend(e.children())
    return out


def _flatten_and(e, out):
    if z3.is_app(e) and e.decl().kind() == z3.Z3_OP_AND:
        for c in e.children():
            _flatten_and(c, out)
    else:
        out.append(e)
    return out


def _sliced_inv(fields, rstate, cone_f, cone_r, classify):
    """The invariant restricted to the conjuncts touching
    the cone: per clause group, flatten the top-level And
    and keep a conjunct WHOLE iff one of its atoms lies in
    the cone - or is unclassifiable (never drop what
    cannot be classified). Returns (formula, stats,
    cone_f, cone_r) with stats {group: (kept, total)}.

    The cones are widened to a fixpoint with the
    selection before returning: a kept conjunct is kept
    whole, so every atom it mentions is an atom of the
    sliced seed - and the seed's conditions are merged
    into the built observation terms (the same
    path-merging that motivates coi's cond_deps), so a
    cone that does not describe the seed's own atoms
    cannot account for the terms. The 2026-12-06 audit
    hit this too: the cursor clause's seated conjunct is
    kept for its chain atoms and mentions
    sm._next_peek_head / _next_peek_parked. Each round
    adds the selected formula's atoms to the cones and
    re-selects (selection is monotone in the cones), so
    the returned cones are exactly the atoms the sliced
    seed mentions."""
    cone_f, cone_r = set(cone_f), set(cone_r)
    while True:
        kept = []
        stats = {}
        for gname, gfn in ftq_invariant.CLAUSES.items():
            parts = _flatten_and(gfn(fields, rstate), [])
            k = 0
            for c in parts:
                at = _term_atoms(c, classify)
                hit = any(a[0] == '?'
                          or (a[0] == 'f' and a[1] in cone_f)
                          or (a[0] == 'r' and a[1] in cone_r)
                          for a in at)
                if hit:
                    kept.append(c)
                    k += 1
            stats[gname] = (k, len(parts))
        formula = _and(*kept) if kept else True
        at = _term_atoms(formula, classify)
        new_f = {a[1] for a in at if a[0] == 'f'} - cone_f
        new_r = {a[1] for a in at if a[0] == 'r'} - cone_r
        if not new_f and not new_r:
            return formula, stats, cone_f, cone_r
        cone_f |= new_f
        cone_r |= new_r


def run_cell(schema, ir, ref, op, qlen, cursor_mode,
             bb_audit_only=False):
    t0 = time.time()
    ex = tir.Executor(symbolic=True)
    initial = ir.initial_fields()
    _closure, outside, S = coi.field_closure(ir, CALLED_IFCS)
    fields = sym_init_fields(ex, initial, set(outside))
    rstate = [z3.BitVec(f'r_{i}', 64) for i in range(NSTATE)]
    inv0 = ftq_invariant.inv_formula(fields, rstate)
    inv0 = _and(inv0, rstate[48] == qlen)
    if cursor_mode is not None:
        inv0 = _and(inv0, rstate[50] == cursor_mode)
    spec = {}
    syms = {}
    legal = True
    if op == 'ins':
        spec = {'ins': True}
        syms = {'ins': fseq.sym_req(ex, 'req_0')}
        legal = syms['ins'][2]
    elif op == 'pop':
        spec = {'pop': True}
    elif op == 'reset':
        # reset_state as the cycle's only op
        spec = {'reset': True}
    elif op == 'squash':
        # the independent squash flag, no primary op
        spec = {'squash': True}
    elif op == 'adv':
        # ftq_peek_advance as the cycle's only op
        spec = {'adv': True}
    probe = ex.const(0x1000)

    # ---- bb_cover COI slice: the sliced pass runs FIRST
    # so its query gets the run's full remaining budget.
    classify = _atom_classifier(fields.keys())
    cone_f, seed_f = _bb_cone(ir, S, op)
    cone_r = set(_REF_BB_SLOTS)
    sliced_inv, slice_stats, cone_f, cone_r = _sliced_inv(
        fields, rstate, cone_f, cone_r, classify)
    scond = _and(sliced_inv, rstate[48] == qlen)
    if cursor_mode is not None:
        scond = _and(scond, rstate[50] == cursor_mode)
    print(f"  slice: cone {len(cone_f)} fields (seed "
          f"{len(seed_f)}), ref slots {len(cone_r)}; kept "
          f"conjuncts: " + ', '.join(
              f'{g} {k}/{n}' for g, (k, n)
              in slice_stats.items()), flush=True)
    sentry = {'fields': fields, 'cond': scond,
              'ref_state': rstate, 'ref_cond': True, 'obs': []}
    sentries, sdrops = _step_entries(
        ex, ir, ref, sentry, spec, syms, legal, qlen,
        cursor_mode, op, probe, t0, tag='slice ')
    print(f"  slice: {len(sdrops)} dropped path(s) in the "
          f"sliced pass (its own audits are not run; the "
          f"main pass audits the true paths)", flush=True)
    # bb_slice: 'UNSAT' (slice proves obs[8]) / 'SAT' is
    # returned directly / 'INCONCLUSIVE' (audit failure,
    # spurious-witness SAT, or no sliced entries - the
    # main pass's dedicated-term check then decides
    # obs[8]).
    bb_slice = 'INCONCLUSIVE'
    slice_t = 0.0
    if not sentries:
        print("  slice: no entries - inconclusive",
              flush=True)
        sentries = []
    # Term-atom audit over BOTH bb_cover terms: the DUT's
    # encoder term and the DEDICATED reference term
    # (ftq_bb_cover.ref_bb_cover over the entry's
    # post-step ref state - it replaces the encoder's
    # obs[8] in every bb_cover query in this checker,
    # 2026-12-06). The audit's cones are the widened
    # fixpoint cones from _sliced_inv.
    audit_ok = bool(sentries)
    for e in sentries:
        d8 = e['obs'][-1][0][8]
        r8 = ftq_bb_cover.ref_bb_cover(e['ref_state'], probe)
        at = _term_atoms(d8, classify) \
            | _term_atoms(r8, classify)
        bad = sorted(a for a in at
                     if (a[0] == 'f' and a[1] not in cone_f)
                     or (a[0] == 'r' and a[1] not in cone_r)
                     or a[0] == '?')
        ndc = sum(1 for a in at if a[0] == 'dc')
        if bad:
            print(f"  slice AUDIT FAIL: bb_cover term atoms "
                  f"outside the cone: {bad} - sliced query "
                  f"aborted, no verdict taken from it",
                  flush=True)
            audit_ok = False
            break
        print(f"  slice audit: bb_cover terms mention "
              f"{len(at)} atoms, all in cone ({ndc} "
              f"don't-care)", flush=True)
    all_unsat = False
    if audit_ok and bb_audit_only:
        print("  slice: audit passed; sliced query "
              "skipped (--bb-audit-only) - the main pass "
              "decides obs[8] with the dedicated term",
              flush=True)
    elif audit_ok:
        all_unsat = True
        for e in sentries:
            d8 = e['obs'][-1][0][8]
            r8 = ftq_bb_cover.ref_bb_cover(e['ref_state'],
                                           probe)
            tq = time.time()
            solver = z3.Solver()
            solver.add(_and(e['cond'], e['ref_cond'], legal,
                            d8 != r8))
            print(f"  check slice OBS obs[8] bb_cover "
                  f"(sliced monolithic, dedicated ref "
                  f"term): running [{tq - t0:.1f}s elapsed]",
                  flush=True)
            res = solver.check()
            dtq = time.time() - tq
            slice_t += dtq
            print(f"  check slice OBS obs[8] bb_cover: "
                  f"{res} [{dtq:.1f}s]", flush=True)
            if res == z3.sat:
                m = solver.model()
                if _ev(m, ftq_invariant.inv_formula(
                        fields, rstate)) is True:
                    kind = 'OBS obs[8] bb_cover'
                    dump_witness(m, kind, e, fields, rstate)
                    return ('SAT', kind, time.time() - t0)
                print("  slice SAT but the witness "
                      "violates the full invariant - slice "
                      "inconclusive, the main pass's "
                      "dedicated-term check decides",
                      flush=True)
                all_unsat = False
                break
            if res != z3.unsat:
                print(f"  slice: solver returned {res} - "
                      f"inconclusive", flush=True)
                all_unsat = False
                break
    if all_unsat:
        bb_slice = 'UNSAT'
    if bb_slice == 'UNSAT':
        print("  slice: obs[8] bb_cover PROVEN by the "
              "sliced query", flush=True)

    entry = {'fields': fields, 'cond': inv0,
             'ref_state': rstate, 'ref_cond': True, 'obs': []}
    entries, audits = _step_entries(
        ex, ir, ref, entry, spec, syms, legal, qlen,
        cursor_mode, op, probe, t0)
    if not entries:
        return ('DEAD', None, time.time() - t0)
    # ---- check phase, instrumented (2026-12-05): per-check
    # timings and solver-query counts, flushed as each check
    # completes, so a timeout kill still yields the audit /
    # OBS / INV split. Timers only - no verdict logic changes.
    # OBS is split per observation since 2026-12-06 (below).
    t_check = time.time()
    nq = 0
    audit_t = 0.0
    audit_slowest = 0.0
    for ai, (bc, d, where) in enumerate(audits):
        tq = time.time()
        solver = z3.Solver()
        solver.add(_and(bc, legal, d))
        res = solver.check()
        nq += 1
        dtq = time.time() - tq
        audit_t += dtq
        audit_slowest = max(audit_slowest, dtq)
        print(f"  check audit[{ai}] ({where}): {res} "
              f"[{dtq:.1f}s]", flush=True)
        if res == z3.sat:
            dump_witness(solver.model(),
                         f'ENVELOPE via {where}', entry,
                         fields, rstate)
            return ('SAT', f'ENVELOPE via {where}',
                    time.time() - t0)
    if audits:
        print(f"  audit: {len(audits)} dropped path(s), all "
              f"infeasible under the invariant "
              f"[total {audit_t:.1f}s, slowest path "
              f"{audit_slowest:.1f}s, {nq} queries]",
              flush=True)
    obs_t = slice_t
    inv_t = 0.0
    # OBS split per observation (2026-12-06, ruled): one
    # solver query per observation mismatch instead of the
    # single Or over all of them. The claim is identical -
    # OBS passes iff every per-observation query is UNSAT,
    # and together the 19 UNSATs are exactly the monolithic
    # UNSAT - but each query carries only its own output's
    # cone, so cheap observations close fast and an
    # expensive one is isolated and named. obs[14]
    # peek_is_branch (the term whose garbage-witness class
    # the bool-slot strengthening deleted, and the monolithic
    # OBS-UNSAT's presumed wall) runs LAST, so a timeout on
    # it still yields the other 18 verdicts. The merged
    # entry above is built once, as before; only the check
    # loop is restructured.
    # bb_cover (obs[8]): decided by the COI slice above
    # when it proves UNSAT. Otherwise the main pass decides
    # it with a single query, FIRST in the entry's check
    # order, against the DEDICATED reference term
    # (ftq_bb_cover.ref_bb_cover over the entry's
    # post-step ref state; 2026-12-06, ruled): the
    # encoder's obs[8] - a load chaining through the
    # step's may-alias store history, merged over the
    # step's > 1,019 forked paths - was the wall under
    # the monolithic query (> 3,520 s) and under the
    # case split on the covering entry (> 6,296 s on case
    # entry0; that split is superseded and removed: it
    # simplified only the reference's selection, which
    # the dedicated term now IS - a small first-covering
    # walk over the covering slots, differentially
    # validated against the compiled C and the encoder).
    # The entry's cond carries the FULL invariant, so
    # this query is the full-assertion form; the sliced
    # form runs only in the slice pass above, and only
    # when its term-atom audit passes.
    HARD_OBS = 14
    BB_COVER = 8
    for ei, e in enumerate(entries):
        obs_items = []
        for dobs, robs in e['obs']:
            for oi, (d, r) in enumerate(zip(dobs, robs)):
                if oi == BB_COVER:
                    r = ftq_bb_cover.ref_bb_cover(
                        e['ref_state'], probe)
                obs_items.append((oi, d != r))
        bb_terms = [t for oi, t in obs_items if oi == BB_COVER]
        if bb_slice == 'UNSAT':
            print(f"  check entry[{ei}] OBS obs[8] "
                  f"bb_cover: unsat (COI slice) [0.0s]",
                  flush=True)
        elif len(bb_terms) == 1:
            tq = time.time()
            solver = z3.Solver()
            solver.add(_and(e['cond'], e['ref_cond'],
                            legal, z3.Or(bb_terms[0])))
            res = solver.check()
            nq += 1
            dtq = time.time() - tq
            obs_t += dtq
            print(f"  check entry[{ei}] OBS obs[8] "
                  f"bb_cover (dedicated ref term): {res} "
                  f"[{dtq:.1f}s]", flush=True)
            if res == z3.sat:
                kind = 'OBS obs[8] bb_cover'
                dump_witness(solver.model(), kind, e,
                             fields, rstate)
                return ('SAT', kind, time.time() - t0)
        # the remaining observations in the established
        # order: natural order (state observations, then
        # the peek block), obs[14] moved last; obs[8] is
        # handled above (its dedicated-term query is kept
        # in this loop as a fallback if an entry ever
        # carries other than exactly one obs pair).
        rest = [(oi, t) for oi, t in obs_items
                if oi != BB_COVER
                or (bb_slice != 'UNSAT' and len(bb_terms) != 1)]
        rest.sort(key=lambda it: it[0] == HARD_OBS)
        for oi, term in rest:
            tq = time.time()
            solver = z3.Solver()
            solver.add(_and(e['cond'], e['ref_cond'], legal,
                            z3.Or(term)))
            res = solver.check()
            nq += 1
            dtq = time.time() - tq
            obs_t += dtq
            print(f"  check entry[{ei}] OBS obs[{oi}] "
                  f"{OBS_NAMES[oi]}: {res} [{dtq:.1f}s]",
                  flush=True)
            if res == z3.sat:
                kind = f'OBS obs[{oi}] {OBS_NAMES[oi]}'
                dump_witness(solver.model(), kind, e,
                             fields, rstate)
                return ('SAT', kind, time.time() - t0)
        tq = time.time()
        solver = z3.Solver()
        solver.add(_and(e['cond'], e['ref_cond'], legal,
                        z3.Not(ftq_invariant.inv_formula(
                            e['fields'], e['ref_state']))))
        res = solver.check()
        nq += 1
        dtq = time.time() - tq
        inv_t += dtq
        print(f"  check entry[{ei}] INV: {res} "
              f"[{dtq:.1f}s]", flush=True)
        if res == z3.sat:
            dump_witness(solver.model(), 'INV', e,
                         fields, rstate)
            return ('SAT', 'INV', time.time() - t0)
    print(f"  check split: audit {audit_t:.1f}s / OBS "
          f"{obs_t:.1f}s / INV {inv_t:.1f}s / {nq} queries "
          f"[check total {time.time() - t_check:.1f}s]",
          flush=True)
    return ('UNSAT', None, time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--schema',
                    default=os.path.join(HERE, 'ftq_pair.json'))
    ap.add_argument('--op', choices=['idle', 'ins', 'pop',
                                     'reset', 'squash', 'adv'])
    ap.add_argument('--qlen', type=int, choices=range(5))
    ap.add_argument('--cursor',
                    choices=['seated', 'unseated', 'parked'])
    ap.add_argument('--base-only', action='store_true')
    ap.add_argument('--bb-audit-only', action='store_true',
                    help='run the bb_cover slice pass for '
                         'its term-atom audit only; the '
                         'main pass decides obs[8] with '
                         'the dedicated ref term')
    a = ap.parse_args()
    with open(a.schema) as fh:
        schema = json.load(fh)
    ir = check_equiv.extract_ir(schema, schema['model']['module'],
                                schema['model']['class'],
                                schema['model'].get('dir'))
    if not base_case(ir):
        print("BASE FAIL: the invariant does not hold at reset")
        return 3
    print("  base: invariant holds at reset", flush=True)
    if a.base_only:
        return 0
    ll = os.path.join(HERE, schema['reference']['llvm_ir'])
    ref = fseq.RefEncoder(ll, schema['reference']['step'])
    cmode = {'seated': 1, 'unseated': 0, 'parked': 2}.get(a.cursor)
    status, kind, dt = run_cell(schema, ir, ref, a.op, a.qlen,
                                cmode,
                                bb_audit_only=a.bb_audit_only)
    cell = f"op={a.op} qlen={a.qlen} cursor={a.cursor}"
    if status == 'UNSAT':
        print(f"CELL PROVEN (UNSAT): {cell} [{dt:.1f}s]")
        return 0
    print(f"CELL {status}: {cell} kind={kind} [{dt:.1f}s]")
    return 3


if __name__ == '__main__':
    raise SystemExit(main())
