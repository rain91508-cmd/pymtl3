"""Demo testbench for PulseAccumCL.

TB pattern per the pymtl3-modeling skill: apply(DefaultPassGroup()),
sim_reset(), drive CalleeIfcCL methods between sim_tick()s, check
results through the read() callee method. Self-checking: raises
AssertionError on any mismatch, prints DEMO PASS on success.
"""

from pymtl3 import DefaultPassGroup

from accum_cl import PulseAccumCL

NBITS = 8
MASK = (1 << NBITS) - 1
SEQ = [10, 20, 200, 100, 5]  # sums past 255 on purpose: checks wrap


def run_demo():
    dut = PulseAccumCL(nbits=NBITS)
    dut.apply(DefaultPassGroup())
    dut.sim_reset()

    total, count = dut.read()
    assert (total, count) == (0, 0), f"after reset: {(total, count)}"
    assert not dut.result.rdy(), "done asserted right after reset"

    expected_total = 0
    for i, val in enumerate(SEQ):
        assert dut.push.rdy(), f"push not rdy before push #{i}"
        dut.push(val)
        dut.sim_tick()  # tick 1: @update_once computes next_*
        assert not dut.result.rdy(), f"done too early after push #{i}"
        dut.sim_tick()  # tick 2: @update_ff commits next_* -> state_*
        expected_total = (expected_total + val) & MASK
        assert dut.result.rdy(), f"done missing after push #{i}"
        res = dut.result()
        assert res == (expected_total, i + 1), f"result {res} after push #{i}"
        assert not dut.result.rdy(), "done not cleared by result()"
        total, count = dut.read()
        print(
            f"push #{i}: val={val:3d} -> total={total:3d} count={count} "
            f"(expected total={expected_total:3d})"
        )
        assert total == expected_total, f"total {total} != {expected_total}"
        assert count == i + 1, f"count {count} != {i + 1}"

    print(f"DEMO PASS: {len(SEQ)} pushes, final total={total}, count={count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_demo())
