# ftq_adv_reach.py - reachability search for the adv@qlen2
# SAT diagnosis (2026-12-04). Diagnosis tooling only.
#
# Drives the concrete TIR machine (test_ftq_inv's TirFTQFull)
# and the compiled C reference in lockstep over directed and
# randomized op streams, and at every cycle boundary records
# the reference tail vector (st[48..64]) and the coupled DUT
# features. A target spec (JSON: {"slots": {"49": 1, ...},
# "entries": {"0": {"1": 4096, ...}}}) is matched against
# every boundary; the first matching trace is printed.
# Also prints the census of reachable tail vectors at
# qlen==2 / cursor SEATED boundaries, so a witness tail can
# be compared against what the machine actually reaches.
#
# Usage: ftq_adv_reach.py target.json [n_random_seqs]

import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import gen_extract  # noqa: E402
import test_ftq_inv  # noqa: E402
import test_ftq_ref  # noqa: E402
from test_ftq_tir import MODEL_DIR  # noqa: E402

PARAMS = {"cfg_ftq_entries": 4, "cfg_max_threads": 1}
SCRATCH = "/Local/chenpeng/codon-ir-test/ftq-e4"


def boundary_state(tf, ref):
    st = [int(x) for x in ref.st]
    f = tf.fields
    dut = {
        'next_count': int(f['sm._next_count'][0]),
        'head': int(f['sm._next_head'][0]),
        'tail': int(f['sm._next_tail'][0]),
        'free_head': int(f['sm._next_free_head']),
        'nxt': [int(x) for x in f['sm._next_nxt_ptr']],
        'peek_head': int(f['sm._next_peek_head'][0]),
        'peek_parked': bool(f['sm._next_peek_parked'][0]),
        'upd_count': int(f['sm._next_data_upd_count']),
        'state_count': int(f['_state_ftq_count'][0]),
        'state_status': int(f['_state_ftq_status'][0]),
        'next_ftq_count': int(f['_next_ftq_count'][0]),
        'next_ftq_status': int(f['_next_ftq_status'][0]),
        'inv': bool(f['_pending_invalidate'][0]),
    }
    return st, dut


def matches(st, target):
    for k, v in target.get('slots', {}).items():
        if st[int(k)] != v:
            return False
    for p, leaves in target.get('entries', {}).items():
        base = int(p) * 12
        for j, v in leaves.items():
            if st[base + int(j)] != v:
                return False
    return True


BOOL_AUDIT = {'checked': 0, 'violations': []}


def audit_bool_slots(st, tag, ci):
    """At a boundary, every queue entry's bool slots
    (4 is_branch, 8 bb_present, 9 valid) must be in {0,1}
    if the machine is reachable-only - count violations."""
    BOOL_AUDIT['checked'] += 1
    for p in range(st[48]):
        for j in (4, 8, 9):
            v = st[p * 12 + j]
            if v not in (0, 1):
                BOOL_AUDIT['violations'].append(
                    (tag, ci, p, j, v))


def run_seq(ir, lib, seq, target, census, tag):
    tf = test_ftq_inv.TirFTQFull(ir)
    ref = test_ftq_ref.Ref(lib)
    st, dut = boundary_state(tf, ref)
    audit_bool_slots(st, tag, -1)
    if matches(st, target):
        return (tag, -1, [], st, dut)
    for ci, cyc in enumerate(seq):
        eff = tf.issue(cyc, ref.st[48])
        ref.step(eff)
        tf.tick()
        st, dut = boundary_state(tf, ref)
        audit_bool_slots(st, tag, ci)
        if st[48] == 2 and st[50] == 1:
            census[tuple(st[48:65])] = \
                census.get(tuple(st[48:65]), 0) + 1
        if matches(st, target):
            return (tag, ci, seq[:ci + 1], st, dut)
    return None


def biased_cycle(rng, phase):
    """Phase 0: build toward qlen 2 and seat the cursor.
    Phase 1: lag-producing ops that can hold qlen==2."""
    cyc = test_ftq_ref.C(probe=rng.choice(test_ftq_ref.PROBES))
    if phase == 0:
        start = rng.choice([0x1000, 0x2000, 0x3000])
        req = test_ftq_ref.R(
            start, end=start + rng.choice([0x20, 0x40]),
            bb=rng.choice([None, 0, 1, 2, 5, 15]),
            isbr=rng.random() < 0.7, tk=rng.choice([0, 1, 2]),
            ts=rng.choice([-1, 0, 3]), wb=start,
            sv=rng.choice([0, 1, 4]))
        if rng.random() < 0.7:
            if rng.random() < 0.5:
                cyc['ins'] = req
            else:
                cyc['bac'] = req
        if rng.random() < 0.5:
            cyc['adv'] = True
        if rng.random() < 0.15:
            cyc['inv'] = True
        return cyc
    r = rng.random()
    if r < 0.30:
        # insert + pop in one cycle (delay line gets both)
        start = rng.choice([0x1000, 0x2000])
        cyc['ins'] = test_ftq_ref.R(
            start, bb=rng.choice([None, 0, 3, 15]),
            tk=rng.choice([0, 1, 2]), ts=rng.choice([-1, 0, 3]),
            sv=rng.choice([0, 1, 4]))
        cyc['pop'] = True
    elif r < 0.45:
        cyc['pop'] = True
        start = rng.choice([0x1000, 0x2000])
        cyc['bac'] = test_ftq_ref.R(
            start, bb=rng.choice([None, 0, 3, 15]),
            tk=rng.choice([0, 1, 2]), ts=rng.choice([-1, 0, 3]),
            sv=rng.choice([0, 1, 4]))
    elif r < 0.58:
        cyc['inv'] = True
    elif r < 0.71:
        cyc['adv'] = True
    elif r < 0.80:
        cyc['preset'] = True
    elif r < 0.90:
        cyc['pop'] = True
    return cyc


def main():
    with open(sys.argv[1]) as fh:
        target = json.load(fh)
    n_rand = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
    ir = gen_extract.extract("o3.ftq_cl", "FTQCL", PARAMS,
                             MODEL_DIR, scratch=SCRATCH)
    lib = test_ftq_ref.build_ref()
    census = {}
    hit = None
    for i, seq in enumerate(test_ftq_ref.DIRECTED):
        hit = run_seq(ir, lib, seq, target, census,
                      f'directed{i}')
        if hit:
            break
    if not hit:
        rng = random.Random(20261204)
        for s in range(n_rand):
            seq = [test_ftq_inv.random_cycle(rng)
                   for _ in range(14)]
            hit = run_seq(ir, lib, seq, target, census,
                          f'random{s}')
            if hit:
                break
    if not hit:
        rng = random.Random(777)
        for s in range(n_rand):
            n0 = rng.choice([2, 3, 4])
            seq = [biased_cycle(rng, 0) for _ in range(n0)] \
                + [biased_cycle(rng, 1)
                   for _ in range(rng.choice([1, 2, 3, 5]))]
            hit = run_seq(ir, lib, seq, target, census,
                          f'biased{s}')
            if hit:
                break
    print(f'bool-slot audit: {BOOL_AUDIT["checked"]} boundaries '
          f'checked, {len(BOOL_AUDIT["violations"])} violations')
    for v in BOOL_AUDIT['violations'][:10]:
        print(f'  violation: {v}')
    print(f'census: {len(census)} distinct reachable tail '
          f'vectors at qlen==2 & SEATED, '
          f'{sum(census.values())} boundaries')
    both = [vec for vec in census
            if vec[60 - 48] == 1 and vec[61 - 48] == 1]
    print(f'census vectors with pend_inv_applies==1 and '
          f'flush_pend_valid==1: {len(both)}')
    for vec, n in sorted(census.items()):
        print(f'  tail[48:65]={list(vec)} x{n}')
    if hit:
        tag, ci, trace, st, dut = hit
        print(f'FOUND: {tag} boundary after cycle {ci}')
        print(f'  ref st: {st}')
        print(f'  dut: {dut}')
        print(f'  trace: {trace}')
        return 0
    print('NOT FOUND: no searched boundary matches the target')
    return 1


if __name__ == '__main__':
    sys.exit(main())
