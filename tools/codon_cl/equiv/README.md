# equiv/ — bounded transaction equivalence (EQUIV_PLAN.md)

Implementation of the equivalence plan in `../EQUIV_PLAN.md`:
a C functional reference vs a PyMTL3 CL model, single transaction
per reset, completion through the model's own done-with-result
output interface (Q4 ruling), outputs compared at done within
N cycles, proved with Z3 over a shared transition IR.

M1 status (2026-12-01): the demo pair below is proven end to end.
M2 status (2026-12-01): the SeqMulCL pair is proven end to end -
see "The M2 pair" below; run it with `bash run_m2.sh`.

## The M1 pair

- The model is the translator demo itself: `../demo/accum_cl.py`
  PulseAccumCL, which carries the `result` done-with-result
  interface (rdy = a commit is waiting; calling it returns
  `(total, count)` and clears the indication). The demo TB asserts
  the handshake.
- `accum_ref.c` — the C functional reference (restricted dialect);
  entry `accum_txn(val, nbits, &total, &count)`: one push into a
  fresh accumulator.
- `accum_pair.json` — the per-pair schema (Q6 ruling): model,
  parameters, reference entry, N=2, extractor route.
- `accum_broken_cl.py` — negative fixture: a copy of the demo model
  with a planted bug (count never increments). The checker must
  fail on it.

## The M2 pair

- `mul_cl.py` — SeqMulCL, a parameterized sequential shift-add
  multiplier: `push(a, b)` is accepted only when rdy (not pending,
  not busy, no unconsumed result); one multiplier bit is consumed
  per tick; `result` asserts done at tick bitlen(b) + 3 — latency
  is data-dependent (t in [3, 11] at nbits=8). `mul_tb.py` is its
  PyMTL3 testbench (handshake, products, latency spread).
- `mul_ref.c` — the C reference, entry
  `mul_txn(a, b, nbits, &product)`. It masks the inputs to nbits
  exactly as the model's push does, so the proof covers full
  64-bit input words rather than a pre-restricted domain.
- `mul_pair.json` — the pair schema: two inputs, one output,
  N=11. The bound is tight: at N=10 the checker returns a
  liveness counterexample (b=255: done never asserted) that
  replays as not-done in the PyMTL3 model.
- `mul_broken_cl.py` — negative fixture (mcand shifts by 2);
  `test_mul.py` — the M2 gates MA/MB/MC, mirroring
  test_differential.py.

The M2 work generalized `check_equiv.py`: multi-input schemas,
a handshake-faithful driver (wait for the input rdy, bounded),
and per-cycle done sampling on cloned states — the
exists-t<=N encoding, where M1's fixed-latency sampling was a
special case. "Done never arrives within N" is a counterexample,
as it should be.

## The M3 pair

StorageManagerCL (gem5's o3 CL storage allocator) against an
abstract C reference, at the schema configuration in
`sm_pair.json` (depth 4, 1 thread, FTQ mode, caps 1/cycle). The
transaction is an operation sequence, not a single call: one op
per cycle (alloc / pop / release / write / clear / reset / idle),
observations compared every cycle.

- `sm_ref.c` — the abstract reference (M3-3 ruling): state is two
  order arrays (queue order, free order) + per-slot data; one
  `sm_ref_step(state, op, data, idx, obs)` call per cycle. The
  allocated index is observable, so the reference reproduces the
  model's allocation order exactly (free-list head; freed entries
  re-enter at the head; clear/reset free the chain head-to-tail,
  so it lands reversed). All locals are int64_t so the IR stays
  in the encoder's subset.
- `test_sm_ref.py` — differential gate: the compiled reference vs
  the PyMTL3 simulator, 6 directed + 2,000 random sequences x 14
  cycles, all 17 observations compared every cycle.
- `test_sm_tir.py` — the same corpus shape against the TIR
  executor (list state unrolled to per-slot scalars per M3-1;
  symbolic-index reads are muxes, writes per-slot conditional
  updates).
- `check_seq.py` — the fixed-sequence checker (M3-2 on-ramp):
  the six directed sequences of `sm_pair.json` with symbolic
  payloads and write indices; all six EQUIVALENT. `--replay`
  re-runs a counterexample in the PyMTL3 simulator.
- `check_sym.py` — the symbolic-op checker (M3-2(b)): the op is
  a symbolic input per cycle; DUT state, reference state and
  observations merge fieldwise at each cycle boundary. L=3 is
  proven EQUIVALENT (125 s after two optimization rounds —
  structural merge keys instead of repr(), a branchless
  scalarized reference, an incremental pruning solver in the
  encoder, memoized fork feasibility in the executor; see
  EQUIV_PLAN.md section 7). Per-cycle cost still grows ~4–5×
  with the merged formulas; the unbounded proof below
  supersedes larger L.
- `sm_invariant.py` + `test_sm_inv.py` — the coupling
  invariant between the model's live boundary state (the
  `_next_*` fields; observable data is `_state_data` folded
  with the same-cycle update list) and the reference's order
  arrays, in eight clause groups; the gate checks every group
  at every boundary of 6 directed + 400 random sequences.
- `check_ind.py` — the inductive step: from an arbitrary
  invariant state, one symbolic cycle preserves the invariant
  and the cycle's observations. Run as a grid of 7 ops × 5
  queue lengths (`--op`, `--qlen`); all 35 cells PROVEN, so
  with the base case StorageManagerCL equals its reference
  for all sequence lengths at depth 4. The broken fixture's
  alloc cell is the negative control (SAT). Paths the
  executor drops as out-of-envelope are audited infeasible
  under the invariant.
- `sm_broken_cl.py` — negative fixture: the alloc commit
  prepends the new entry at the queue head instead of appending
  at the tail (the queue becomes a stack). SAT on every sequence,
  replayed in the simulator.

Generate `sm_ref.ll` with `-fno-vectorize -fno-slp-vectorize
-fno-unroll-loops` (see run_m3.sh): plain -O1 vectorizes the
reference's reconstruction loops into shapes outside the
encoder's subset.

## The M5 pair (FTQ)

FTQCL (composed: an FTQ front end over a StorageManagerCL,
record payloads) against an abstract step-shaped reference,
at cfg_ftq_entries=4, cfg_max_threads=1.

- `ftq_ref.c` — the abstract reference: order-array queue
  of 12-slot records, peek cursor as (position, mode), two
  latency domains (SM-domain views land one tick after
  issue, FTQ-domain count/status/flush one tick later) via
  a one-deep delay line. `test_ftq_ref.py` is its
  differential gate against the simulator under full
  same-cycle concurrency (7 directed + 2,000 random
  sequences × 14 cycles, 19 observations/cycle).
- `test_ftq_tir.py` — the extraction gate: concrete TIR
  vs the simulator at the proof configuration.
- `ftq_check_seq.py` + `ftq_pair.json` — the directed
  proof: 7 sequences with full same-cycle concurrency and
  all payloads symbolic; all EQUIVALENT. The planted-bug
  fixture lives in the o3 package (`o3/ftq_broken_cl.py`:
  the plain-insert apply gate loses its same-cycle squash
  conjunct, F-07) — SAT on squash_races, replayed.
- `ftq_check_sym.py` — the symbolic-op layer under the
  ruled shape (one primary op + an independent squash flag
  per cycle). Built and running, but cost-limited at FTQ
  width: cycles past the first take tens of minutes over
  the merged state, so no multi-cycle symbolic verdict is
  claimed; the directed family is the completed bounded
  proof. `run_m5.sh` runs the whole pair.

## Components

- `gen_extract.py` (C3, primary route) — extraction by REUSE of
  the Codon translator: gen_engine.py does the heavy lifting of
  converting a CL model into restricted Codon Python, and this
  module consumes its generated artifacts (`gen_engine.codon`,
  `gen_report.txt` — gated on "0 problem(s)") and translates the
  generated model — typed fields, methods, `blk_*` block
  functions, `SCHED_*` schedule lists — into TIR. It does not
  import gen_engine internals, which are under active
  development elsewhere; the artifacts are the same interface
  gen_tb.py consumes.
- `extract.py` (C3, cross-check route) — the direct extractor
  (elaborate the PyMTL3 model, translate bodies from source).
  Kept so the two routes validate each other (gate A2 below).
- `tir.py` (C4) — the transition IR and its path-splitting executor
  (concrete for differential testing, symbolic over z3 for proofs).
  Out-of-dialect constructs raise DialectError, never a guess.
- `c_encode.py` (C2) — restricted LLVM-IR subset encoder: symbolic
  execution of the reference entry over a flat slot memory model.
- `check_equiv.py` (C1+C5+C6) — the miter: UNSAT (exit 0) proves
  the pair; SAT (exit 3) prints a counterexample and, with
  `--replay`, re-runs it in the real PyMTL3 model.
- `test_differential.py` (C7) — the gates that must pass before an
  UNSAT is called a proof: gate A, gen-route TIR vs the PyMTL3
  simulator (random op stream, full state compared); gate A2, the
  two extraction routes in lockstep; gate B, the C encoder vs the
  compiled C reference (random inputs); gate C, the broken fixture
  returning SAT with a replayable counterexample.

## Running

The regression entry point (M4) runs all three suites and
reports one verdict:

```sh
bash run_all.sh           # full: ~7 min
bash run_all.sh --quick   # every gate and broken-fixture
                          # control, reduced proof depth: ~3.5 min
```

`run_all.sh` resolves its dependencies before running -
python with pymtl3, the pymtl3 repo (derived from the
script's own location first), the o3 root, z3, and a
clang-like compiler - prints each choice and where it came
from, and stops with instructions if one cannot be satisfied;
every choice can be forced with the environment variables
documented in the script. The individual suites still run
standalone:

```sh
bash run_m1.sh   # env overrides documented in the script
bash run_m2.sh
bash run_m3.sh
```

Expected: all gates pass; the correct pairs report EQUIVALENT
(UNSAT); the broken fixtures report counterexamples (M1: x=0, DUT
result (0, 0) vs reference (0, 1)) that replay in the PyMTL3 model.
Every leg checks its expected verdict, so a suite fails if a
broken fixture ever proves EQUIVALENT.

Scope limits: single component (no subcomponents), signed 64-bit
integer fields, the LLVM subset the -O1 references actually use;
the M3 proof is stated for its schema configuration (depth 4,
one thread), not for StorageManagerCL at arbitrary parameters.
