# mul_tb.py - plain PyMTL3 testbench for SeqMulCL (mul_cl.py).
#
# Checks: handshake (push not rdy while busy / result pending),
# products against Python's *, and data-dependent latency: the tick
# at which done arrives must grow with the multiplier's bit length
# (b=0 -> tick 3, b=1 -> tick 4, b=255 -> tick 11 at nbits=8).
#
# Run: PYTHONPATH=<pymtl3 repo>:<this dir> python mul_tb.py

import random

from pymtl3 import DefaultPassGroup

from mul_cl import SeqMulCL

NBITS = 8
MAX_TICKS = 20


def run_txn(dut, a, b):
    """One transaction; returns (product, ticks_until_done)."""
    assert dut.push.rdy(), "unit not ready for a new transaction"
    dut.push(a, b)
    assert not dut.push.rdy(), "push still rdy while pending/busy"
    for t in range(1, MAX_TICKS + 1):
        dut.sim_tick()
        if dut.result.rdy():
            got = dut.result()
            assert not dut.result.rdy(), "done not cleared by result()"
            return got[0], t
    raise AssertionError(f"no done within {MAX_TICKS} ticks for ({a}, {b})")


def main():
    dut = SeqMulCL(nbits=NBITS)
    dut.apply(DefaultPassGroup())
    dut.sim_reset()
    assert not dut.result.rdy()

    directed = [(0, 0), (0, 255), (255, 0), (1, 1), (3, 5),
                (200, 100), (255, 255), (17, 1), (17, 2), (17, 128)]
    ticks = {}
    for a, b in directed:
        prod, t = run_txn(dut, a, b)
        assert prod == a * b, f"{a}*{b}: got {prod}, want {a * b}"
        ticks[b] = t
        print(f"mul: {a} * {b} = {prod} (done at tick {t})")
    assert ticks[0] == 3, ticks
    assert ticks[1] == 4, ticks
    assert ticks[2] == 5, ticks
    assert ticks[128] == 11, ticks
    assert ticks[255] == 11, ticks
    assert ticks[0] < ticks[255], "latency is not data-dependent!"

    rng = random.Random(4)
    for _ in range(100):
        a, b = rng.randrange(256), rng.randrange(256)
        prod, t = run_txn(dut, a, b)
        assert prod == a * b, f"{a}*{b}: got {prod}"
        assert 3 <= t <= 11, f"done at tick {t} outside [3, 11]"
    print("MUL PASS: directed + 100 random, latency data-dependent "
          f"(b=0 @{ticks[0]}, b=255 @{ticks[255]})")


if __name__ == '__main__':
    main()
