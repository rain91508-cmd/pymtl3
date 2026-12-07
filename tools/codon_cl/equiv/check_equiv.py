# check_equiv.py - the miter and solver driver of EQUIV_PLAN.md
# (components C1 + C5), generalized at M2.
#
# Reads a per-pair schema (component C1), builds the counterexample
# formula of EQUIV_PLAN section 1 for a single transaction, and
# asks Z3:
#
#   exists inputs: NOT (done at some t in [1, N] AND output at the
#                       first such t == R(inputs))
#
# The transaction driver is handshake-faithful: after the reset
# tick it waits for the input interface's rdy before calling it
# (bounded by N), then ticks up to N times, sampling the
# done-with-result interface on a CLONE of the state at every tick
# (calling result() consumes it, so sampling must not consume the
# main line). A path violates the property when no sampled tick has
# done with the reference outputs - which also makes "done never
# arrives within N" a counterexample (a liveness failure), as it
# should be.
#
# UNSAT -> bounded equivalence proved (exit 0).
# SAT   -> counterexample; the input values are printed and, with
#          --replay, re-run through the real PyMTL3 model to
#          confirm the mismatch is real (component C6). Exit 3.
#
# Schema transaction block:
#   "call":           input interface name (e.g. "push")
#   "done_interface": output interface name (e.g. "result")
#   "inputs":         [{"name": ..., "width": ...}, ...] in call
#                     order; the C entry takes the same inputs in
#                     the same order, then the model's first
#                     parameter value (e.g. nbits), then one
#                     out-pointer per output.
#   "outputs":        [name, ...]
#   "n_cycles":       N, the bound (justified per pair: worst-case
#                     latency of done over the input domain)
#
# Usage:
#   python3 check_equiv.py [--schema accum_pair.json]
#                          [--model-module M --model-class C
#                           --model-dir D] [--replay]
# The reference LLVM IR named by the schema must exist (generate it
# with any clang: clang -O1 -emit-llvm -S ref.c -o ref.ll; the
# run_m*.sh scripts do this with the zig cc available on whss5).

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import z3

import c_encode
import extract
import gen_extract
import tir

HERE = os.path.dirname(os.path.abspath(__file__))


def model_dir_of(schema, override=None):
    d = override or schema['model'].get('dir', '.')
    return d if os.path.isabs(d) else os.path.normpath(os.path.join(HERE, d))


def extract_ir(schema, model_module, model_class, model_dir=None):
    """Default route (user direction, 2026-12-01): reuse the Codon
    translator's generated model. The direct extractor remains
    available via the schema's "extractor": "direct" and is kept as
    a cross-check in the differential gates."""
    md = model_dir_of(schema, model_dir)
    if schema.get('extractor', 'gen_engine') == 'gen_engine':
        return gen_extract.extract(model_module, model_class,
                                   dict(schema['model']['params']), md)
    if md not in sys.path:
        sys.path.insert(0, md)
    return extract.extract(model_module, model_class,
                           dict(schema['model']['params']))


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


def build_dut_paths(schema, model_module, model_class, xs, model_dir=None):
    """Symbolically run one transaction. xs: {input_name: z3 value}.
    Returns a list of paths; each path is
    {'cond': final path condition,
     'obs':  [(cond_t, done_expr, outputs_tuple_or_None), ...]}
    with one observation per tick t = 1..N after the input call."""
    txn = schema['transaction']
    n = txn['n_cycles']
    ex = tir.Executor(symbolic=True)
    ir = extract_ir(schema, model_module, model_class, model_dir)
    fields = {k: ex.const(v) for k, v in ir.initial_fields().items()}

    # Reset tick.
    states, conds = extract.run_tick(ex, ir, [fields], reset=True)
    live = [{'fields': f, 'cond': c, 'pushed': False, 'obs': []}
            for f, c in zip(states, conds)]

    # Input phase: wait for rdy (bounded), then call. States that
    # never become ready stay unpushed and can never show done.
    # Conditions are threaded exactly: run_tick returns tick-local
    # branch conditions, which are And-ed onto the carried condition.
    args = [xs[i['name']] for i in txn['inputs']]
    for _ in range(n + 1):
        if all(p['pushed'] for p in live):
            break
        nxt = []
        for p in live:
            if p['pushed']:
                nxt.append(p)
                continue
            rdy_out = extract.call_method(
                ex, ir, [(p['fields'], p['cond'])], txn['call'], 'rdy', [])
            for f, c, rdy in rdy_out:
                tr = ex.truth(rdy)
                # Ready continuation: call under cond And c, rdy.
                cc = _and(c, tr)
                if _feasible(cc):
                    called = extract.call_method(
                        ex, ir, [(f, cc)], txn['call'], 'method', args)
                    for f2, c2, _ in called:
                        nxt.append(dict(p, fields=f2, cond=c2,
                                        pushed=True, obs=p['obs']))
                # Not-ready continuation: tick and retry.
                nc = _and(c, z3.Not(tr) if not isinstance(tr, bool)
                          else (not tr))
                if _feasible(nc):
                    tf, tc = extract.run_tick(ex, ir, [f], reset=False)
                    for f3, c3 in zip(tf, tc):
                        cc3 = _and(nc, c3)
                        if _feasible(cc3):
                            nxt.append(dict(p, fields=f3, cond=cc3,
                                            pushed=False, obs=p['obs']))
        live = nxt

    # Run phase: tick, sampling done on a clone each tick.
    for _t in range(n):
        nxt = []
        for p in live:
            if not p['pushed']:
                nxt.append(dict(p, obs=p['obs'] + [
                    (p['cond'], ex.const(False), None)]))
                continue
            tf, tc = extract.run_tick(ex, ir, [p['fields']], reset=False)
            for f, c_tick in zip(tf, tc):
                base = _and(p['cond'], c_tick)
                if not _feasible(base):
                    continue
                rdy_out = extract.call_method(
                    ex, ir, [(f, base)], txn['done_interface'], 'rdy', [])
                for f2, c2, rdy in rdy_out:
                    tr = ex.truth(rdy)
                    if isinstance(tr, bool) and not tr:
                        nxt.append(dict(p, fields=f, cond=c2,
                                        obs=p['obs'] + [(c2, tr, None)]))
                    else:
                        got = extract.call_method(
                            ex, ir, [(f2, c2)], txn['done_interface'],
                            'method', [])
                        for _f3, c3, ret in got:
                            nxt.append(dict(
                                p, fields=f, cond=c3,
                                obs=p['obs'] + [(c3, tr, ret)]))
        live = nxt
    return live


def build_ref(schema, xs):
    """Encode the C reference entry on the symbolic inputs.
    Returns (cond, [output exprs in schema order])."""
    txn = schema['transaction']
    ll = os.path.join(HERE, schema['reference']['llvm_ir'])
    params = schema['model']['params']
    first_param = next(iter(params.values()))
    ptrs = [c_encode.Ptr(f"out_{name}") for name in txn['outputs']]
    args = [xs[i['name']] for i in txn['inputs']]
    args.append(z3.BitVecVal(first_param, 64))
    args.extend(ptrs)
    paths = c_encode.encode_file(ll, schema['reference']['entry'], args)
    assert len(paths) == 1, f"reference encoded to {len(paths)} paths"
    p = paths[0]
    outs = [p.mem[ptr.cell][0] for ptr in ptrs]
    return p.cond, outs


def check(schema, model_module, model_class, model_dir=None):
    txn = schema['transaction']
    xs = {i['name']: z3.BitVec(i['name'], i['width'])
          for i in txn['inputs']}
    paths = build_dut_paths(schema, model_module, model_class, xs,
                            model_dir)
    rcond, routs = build_ref(schema, xs)
    for p in paths:
        terms = []
        for _c, done, outs in p['obs']:
            if outs is None:
                terms.append(z3.Not(done))
            else:
                eq = z3.And(*[o == r for o, r in zip(outs, routs)])
                terms.append(z3.Not(z3.And(done, eq)))
        violation = z3.And(p['cond'], rcond, *terms)
        solver = z3.Solver()
        solver.add(violation)
        if solver.check() == z3.sat:
            m = solver.model()

            def _long(e):
                v = m.eval(e, model_completion=True)
                assert z3.is_bv_value(v), f"model value not concrete: {v}"
                return v.as_long()

            inputs = {name: _long(v) for name, v in xs.items()}
            ref = [_long(r) for r in routs]
            first_done = None
            for t, (_c, done, outs) in enumerate(p['obs'], start=1):
                if z3.is_true(m.eval(done, model_completion=True)):
                    first_done = (t, [_long(o) for o in outs]
                                  if outs is not None else None)
                    break
            return ('SAT', inputs, {'ref': ref, 'first_done': first_done})
    return ('UNSAT', None, None)


def replay(schema, model_module, model_class, inputs, model_dir=None):
    """Component C6: re-run the counterexample inputs in the real
    PyMTL3 model. Returns (done, outputs_tuple_or_None, t_done)."""
    txn = schema['transaction']
    md = model_dir_of(schema, model_dir)
    if md not in sys.path:
        sys.path.insert(0, md)
    import importlib
    from pymtl3 import DefaultPassGroup
    cls = getattr(importlib.import_module(model_module), model_class)
    dut = cls(**schema['model']['params'])
    dut.apply(DefaultPassGroup())
    dut.sim_reset()
    call = getattr(dut, txn['call'])
    done_ifc = getattr(dut, txn['done_interface'])
    args = [inputs[i['name']] for i in txn['inputs']]
    for _ in range(txn['n_cycles'] + 1):
        if call.rdy():
            break
        dut.sim_tick()
    assert call.rdy(), "input never became ready in replay"
    call(*args)
    for t in range(1, txn['n_cycles'] + 1):
        dut.sim_tick()
        if done_ifc.rdy():
            return True, tuple(done_ifc()), t
    return False, None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--schema',
                    default=os.path.join(HERE, 'accum_pair.json'))
    ap.add_argument('--model-module')
    ap.add_argument('--model-class')
    ap.add_argument('--model-dir')
    ap.add_argument('--replay', action='store_true')
    a = ap.parse_args()
    with open(a.schema) as f:
        schema = json.load(f)
    mm = a.model_module or schema['model']['module']
    mc = a.model_class or schema['model']['class']
    status, inputs, detail = check(schema, mm, mc, a.model_dir)
    n = schema['transaction']['n_cycles']
    if status == 'UNSAT':
        print(f"EQUIVALENT: {mc} vs {schema['reference']['entry']} - no "
              f"counterexample within N={n} cycles (UNSAT)")
        return 0
    in_str = ', '.join(f"{k}={v}" for k, v in inputs.items())
    fd = detail['first_done']
    if fd is None:
        dut_str = "done never asserted"
    else:
        dut_str = f"done at t={fd[0]} with outputs {tuple(fd[1])}"
    print(f"COUNTEREXAMPLE: inputs {in_str}: DUT {dut_str}, "
          f"reference={tuple(detail['ref'])}")
    if a.replay:
        rdone, got, t = replay(schema, mm, mc, inputs, a.model_dir)
        print(f"REPLAY in PyMTL3 model: done={rdone} at t={t} "
              f"result={got} (reference {tuple(detail['ref'])})")
    return 3


if __name__ == '__main__':
    raise SystemExit(main())
