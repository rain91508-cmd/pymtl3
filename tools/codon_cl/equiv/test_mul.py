# test_mul.py - the validation gates (EQUIV_PLAN.md C7) for the
# M2 pair, mirroring test_differential.py:
#
#   Gate MA: gen-route TIR vs the PyMTL3 simulator over a random
#            multi-transaction op stream (push when rdy / tick /
#            result-consume), full field state compared after
#            every op - including busy periods where push is not
#            ready and done arrives at data-dependent ticks.
#   Gate MB: the C encoder vs the compiled C reference (mul_txn)
#            over random inputs.
#   Gate MC: the checker on the deliberately broken multiplier
#            must return SAT, and its counterexample must replay
#            as a real mismatch in the PyMTL3 model.
#
# Run via run_m2.sh. Exits nonzero on any failure.

import os
import random
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import z3

from pymtl3 import DefaultPassGroup

import check_equiv
import extract
import gen_extract
import tir
from mul_cl import SeqMulCL

NBITS = 8
SCHEMA = {
    'model': {'module': 'mul_cl', 'class': 'SeqMulCL', 'dir': '.',
              'params': {'nbits': NBITS}},
    'reference': {'entry': 'mul_txn', 'llvm_ir': 'mul_ref.ll',
                  'source': 'mul_ref.c'},
    'transaction': {'call': 'push', 'done_interface': 'result',
                    'inputs': [{'name': 'a', 'width': 64},
                               {'name': 'b', 'width': 64}],
                    'outputs': ['product'], 'n_cycles': 11},
}


def gate_ma(ops=600, seed=1234):
    rng = random.Random(seed)
    ex = tir.Executor(symbolic=False)
    ir = gen_extract.extract('mul_cl', 'SeqMulCL', {'nbits': NBITS}, HERE)
    dut = SeqMulCL(nbits=NBITS)
    dut.apply(DefaultPassGroup())
    dut.sim_reset()
    states, _ = extract.run_tick(ex, ir, [ir.initial_fields()], reset=True)
    tf = states[0]

    def compare(step):
        for k in ir.fields:
            sv = getattr(dut, k)
            assert sv == tf[k], \
                f"gate MA step {step}: field {k}: sim={sv} tir={tf[k]}"

    compare('reset')
    done_ticks = set()
    for step in range(ops):
        op = rng.choice(['push', 'tick', 'tick', 'tick', 'result'])
        if op == 'push':
            rdy_sim = bool(dut.push.rdy())
            out = extract.call_method(ex, ir, [(tf, True)], 'push', 'rdy', [])
            assert out[0][2] == rdy_sim, \
                f"gate MA step {step}: push rdy sim={rdy_sim} tir={out[0][2]}"
            if rdy_sim:
                a, b = rng.randrange(512), rng.randrange(512)
                dut.push(a, b)
                tf = extract.call_method(
                    ex, ir, [(tf, True)], 'push', 'method',
                    [ex.const(a), ex.const(b)])[0][0]
        elif op == 'tick':
            dut.sim_tick()
            tf = extract.run_tick(ex, ir, [tf], reset=False)[0][0]
            if dut.result.rdy():
                done_ticks.add(step)
        else:
            rdy_sim = bool(dut.result.rdy())
            out = extract.call_method(ex, ir, [(tf, True)],
                                      'result', 'rdy', [])
            assert out[0][2] == rdy_sim, \
                f"gate MA step {step}: result rdy mismatch"
            if rdy_sim:
                got = dut.result()
                out = extract.call_method(ex, ir, [(tf, True)],
                                          'result', 'method', [])
                assert tuple(out[0][2]) == tuple(got), \
                    f"gate MA step {step}: result {out[0][2]} != sim {got}"
                tf = out[0][0]
        compare(step)
    print(f"GATE MA PASS: mul TIR vs PyMTL3 simulator, {ops} random ops "
          f"across transactions, full state compared")


def _eval_bv(e):
    return z3.simplify(e).as_long()


def gate_mb(trials=200, seed=11):
    rng = random.Random(seed)
    harness = r'''
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include "mul_ref.c"
int main(int argc, char **argv) {
    uint64_t a = strtoull(argv[1], NULL, 10);
    uint64_t b = strtoull(argv[2], NULL, 10);
    uint64_t p;
    mul_txn(a, b, 8, &p);
    printf("%llu\n", (unsigned long long)p);
    return 0;
}
'''
    work = tempfile.mkdtemp(prefix='equiv_gate_mb_')
    with open(os.path.join(work, 'main.c'), 'w') as f:
        f.write(harness)
    exe = os.path.join(work, 'ref_harness')
    subprocess.run(['gcc', '-O2', '-I', HERE, '-o', exe,
                    os.path.join(work, 'main.c')], check=True)
    for _ in range(trials):
        a = rng.choice([rng.randrange(0, 256), rng.randrange(0, 1 << 32),
                        rng.randrange(0, 1 << 64)])
        b = rng.choice([rng.randrange(0, 256), rng.randrange(0, 1 << 32),
                        rng.randrange(0, 1 << 64)])
        out = subprocess.run([exe, str(a), str(b)], capture_output=True,
                             text=True, check=True).stdout.split()
        exp = int(out[0])
        _, routs = check_equiv.build_ref(
            SCHEMA, {'a': z3.BitVecVal(a, 64), 'b': z3.BitVecVal(b, 64)})
        got = _eval_bv(routs[0])
        assert got == exp, f"gate MB: ({a},{b}): encoder {got} != C {exp}"
    print(f"GATE MB PASS: mul C encoder vs compiled C, {trials} random inputs")


def gate_mc():
    status, inputs, detail = check_equiv.check(
        SCHEMA, 'mul_broken_cl', 'SeqMulBrokenCL', HERE)
    assert status == 'SAT', \
        f"gate MC: broken multiplier returned {status}, expected SAT"
    done, got, _t = check_equiv.replay(
        SCHEMA, 'mul_broken_cl', 'SeqMulBrokenCL', inputs, HERE)
    ref = tuple(detail['ref'])
    assert done and got is not None and tuple(got) != ref, \
        f"gate MC: counterexample {inputs} did not replay as a " \
        f"mismatch: {got} vs {ref}"
    print(f"GATE MC PASS: broken multiplier -> SAT ({inputs}), replayed "
          f"mismatch in PyMTL3: result={got} vs reference={ref}")


if __name__ == '__main__':
    gate_ma()
    gate_mb()
    gate_mc()
    print("ALL M2 DIFFERENTIAL GATES PASS")
