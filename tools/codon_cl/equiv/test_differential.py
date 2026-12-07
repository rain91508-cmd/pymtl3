# test_differential.py - the validation gates of EQUIV_PLAN.md
# (component C7) for the M1 slice, plus counterexample replay (C6):
#
#   Gate A: the TIR extracted from the translator's generated Codon
#           (gen_extract, the primary route) vs the real PyMTL3
#           simulator, over a random operation stream (push / tick /
#           result-consume / reset), comparing the full field state
#           after every operation.
#   Gate A2: the two extraction routes cross-checked - gen_extract
#           (from gen_engine's output) vs the direct source
#           extractor, in lockstep over the same op stream.
#   Gate B: the C encoder vs the compiled C reference, over random
#           inputs (encoder evaluated on concrete inputs).
#   Gate C: the checker on the deliberately broken model must return
#           SAT, and its counterexample must replay as a real
#           mismatch in the PyMTL3 model.
#
# Run via run_m1.sh (sets PYTHONPATH incl. the z3 overlay and
# generates accum_ref.ll first). Exits nonzero on any failure.

import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEMO_DIR = os.path.normpath(os.path.join(HERE, '..', 'demo'))
sys.path.insert(0, HERE)
sys.path.insert(0, DEMO_DIR)

import z3

from pymtl3 import DefaultPassGroup

import c_encode
import check_equiv
import extract
import gen_extract
import tir
from accum_cl import PulseAccumCL

NBITS = 8
SCHEMA = {
    'model': {'module': 'accum_cl', 'class': 'PulseAccumCL',
              'dir': '../demo', 'params': {'nbits': NBITS}},
    'reference': {'entry': 'accum_txn', 'llvm_ir': 'accum_ref.ll',
                  'source': 'accum_ref.c'},
    'transaction': {'call': 'push', 'done_interface': 'result',
                    'inputs': [{'name': 'val', 'width': 64}],
                    'outputs': ['total', 'count'], 'n_cycles': 2},
}


def gate_a(trials=400, seed=20261201):
    rng = random.Random(seed)
    ex = tir.Executor(symbolic=False)
    ir = gen_extract.extract('accum_cl', 'PulseAccumCL', {'nbits': NBITS},
                             DEMO_DIR)

    dut = PulseAccumCL(nbits=NBITS)
    dut.apply(DefaultPassGroup())
    dut.sim_reset()

    states, _ = extract.run_tick(ex, ir, [ir.initial_fields()], reset=True)
    assert len(states) == 1
    tfields = states[0]

    def fields_of_sim():
        return {k: getattr(dut, k) for k in ir.fields}

    def compare(step):
        sf = fields_of_sim()
        for k in ir.fields:
            assert sf[k] == tfields[k], \
                f"gate A step {step}: field {k}: sim={sf[k]} tir={tfields[k]}"

    compare('reset')
    for step in range(trials):
        op = rng.choice(['push', 'tick', 'tick', 'result', 'tick'])
        if op == 'push':
            rdy_sim = bool(dut.push.rdy())
            out = extract.call_method(ex, ir, [(tfields, True)], 'push', 'rdy', [])
            assert out[0][2] == rdy_sim, f"gate A step {step}: push rdy mismatch"
            if rdy_sim:
                v = rng.randrange(0, 512)
                dut.push(v)
                out = extract.call_method(ex, ir, [(tfields, True)],
                                          'push', 'method',
                                          [ex.const(v)])
                tfields = out[0][0]
        elif op == 'tick':
            dut.sim_tick()
            states, _ = extract.run_tick(ex, ir, [tfields], reset=False)
            assert len(states) == 1
            tfields = states[0]
        else:  # result
            rdy_sim = bool(dut.result.rdy())
            out = extract.call_method(ex, ir, [(tfields, True)],
                                      'result', 'rdy', [])
            assert out[0][2] == rdy_sim, f"gate A step {step}: result rdy mismatch"
            if rdy_sim:
                got = dut.result()
                out = extract.call_method(ex, ir, [(tfields, True)],
                                          'result', 'method', [])
                assert tuple(out[0][2]) == tuple(got), \
                    f"gate A step {step}: result {out[0][2]} != sim {got}"
                tfields = out[0][0]
        compare(step)
    print(f"GATE A PASS: TIR vs PyMTL3 simulator, {trials} random ops, "
          "full state compared after every op")


def _eval_bv(e):
    return z3.simplify(e).as_long()


def gate_b(trials=200, seed=7):
    rng = random.Random(seed)
    harness = r'''
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include "accum_ref.c"
int main(int argc, char **argv) {
    uint64_t v = strtoull(argv[1], NULL, 10);
    uint64_t t, c;
    accum_txn(v, 8, &t, &c);
    printf("%llu %llu\n", (unsigned long long)t, (unsigned long long)c);
    return 0;
}
'''
    import tempfile
    work = tempfile.mkdtemp(prefix='equiv_gate_b_')
    with open(os.path.join(work, 'main.c'), 'w') as f:
        f.write(harness)
    exe = os.path.join(work, 'ref_harness')
    subprocess.run(['gcc', '-O2', '-I', HERE, '-o', exe,
                    os.path.join(work, 'main.c')], check=True)
    for i in range(trials):
        v = rng.choice([rng.randrange(0, 256), rng.randrange(0, 1 << 32),
                        rng.randrange(0, 1 << 64)])
        out = subprocess.run([exe, str(v)], capture_output=True,
                             text=True, check=True).stdout.split()
        exp = (int(out[0]), int(out[1]))
        _, routs = check_equiv.build_ref(
            SCHEMA, {'val': z3.BitVecVal(v, 64)})
        got = tuple(_eval_bv(r) for r in routs)
        assert got == exp, f"gate B: x={v}: encoder {got} != compiled C {exp}"
    print(f"GATE B PASS: C encoder vs compiled C reference, {trials} random inputs")


def gate_a2(trials=400, seed=99):
    """Cross-check the two extraction routes in lockstep: identical
    field states and interface results after every operation."""
    rng = random.Random(seed)
    ex = tir.Executor(symbolic=False)
    ir_g = gen_extract.extract('accum_cl', 'PulseAccumCL',
                               {'nbits': NBITS}, DEMO_DIR)
    ir_d = extract.extract('accum_cl', 'PulseAccumCL', {'nbits': NBITS})
    assert set(ir_g.fields) == set(ir_d.fields), \
        f"field sets differ: gen={sorted(ir_g.fields)} direct={sorted(ir_d.fields)}"
    fg, _ = extract.run_tick(ex, ir_g, [ir_g.initial_fields()], reset=True)
    fd, _ = extract.run_tick(ex, ir_d, [ir_d.initial_fields()], reset=True)
    fg, fd = fg[0], fd[0]
    for step in range(trials):
        op = rng.choice(['push', 'tick', 'tick', 'result', 'tick'])
        if op == 'push':
            rg = extract.call_method(ex, ir_g, [(fg, True)], 'push', 'rdy', [])
            rd = extract.call_method(ex, ir_d, [(fd, True)], 'push', 'rdy', [])
            assert rg[0][2] == rd[0][2], f"gate A2 step {step}: push rdy differs"
            if rg[0][2]:
                v = rng.randrange(0, 512)
                fg = extract.call_method(ex, ir_g, [(fg, True)],
                                         'push', 'method', [ex.const(v)])[0][0]
                fd = extract.call_method(ex, ir_d, [(fd, True)],
                                         'push', 'method', [ex.const(v)])[0][0]
        elif op == 'tick':
            fg = extract.run_tick(ex, ir_g, [fg], reset=False)[0][0]
            fd = extract.run_tick(ex, ir_d, [fd], reset=False)[0][0]
        else:
            rg = extract.call_method(ex, ir_g, [(fg, True)], 'result', 'rdy', [])
            rd = extract.call_method(ex, ir_d, [(fd, True)], 'result', 'rdy', [])
            assert rg[0][2] == rd[0][2], f"gate A2 step {step}: result rdy differs"
            if rg[0][2]:
                og = extract.call_method(ex, ir_g, [(fg, True)],
                                         'result', 'method', [])
                od = extract.call_method(ex, ir_d, [(fd, True)],
                                         'result', 'method', [])
                assert og[0][2] == od[0][2], f"gate A2 step {step}: result differs"
                fg, fd = og[0][0], od[0][0]
        for k in ir_g.fields:
            assert fg[k] == fd[k], \
                f"gate A2 step {step}: field {k}: gen={fg[k]} direct={fd[k]}"
    print(f"GATE A2 PASS: gen_engine-route TIR vs direct-route TIR, "
          f"{trials} random ops in lockstep")


def gate_c():
    status, inputs, detail = check_equiv.check(
        SCHEMA, 'accum_broken_cl', 'PulseAccumBrokenCL', HERE)
    assert status == 'SAT', f"gate C: broken model returned {status}, expected SAT"
    done, got, _t = check_equiv.replay(
        SCHEMA, 'accum_broken_cl', 'PulseAccumBrokenCL', inputs, HERE)
    # reference for any single push: (x & mask, 1); the broken model
    # returns count 0, so a replayed mismatch must be visible.
    ref = tuple(detail['ref'])
    assert ref == (inputs['val'] & ((1 << NBITS) - 1), 1), ref
    assert done and got is not None and tuple(got) != ref, \
        f"gate C: counterexample {inputs} did not replay as a mismatch: {got} vs {ref}"
    print(f"GATE C PASS: broken model -> SAT ({inputs}), replayed mismatch "
          f"in PyMTL3: result={got} vs reference={ref}")


if __name__ == '__main__':
    gate_a()
    gate_a2()
    gate_b()
    gate_c()
    print("ALL DIFFERENTIAL GATES PASS")
