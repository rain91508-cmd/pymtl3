# EQUIV_PLAN — Bounded transaction equivalence: C functional reference vs PyMTL3 model

Status: RULED, 2026-12-01. All ten open questions (section 8) were
grilled one at a time and ruled by the user; the rulings are recorded
in place and folded into the body where they change it. Nothing here
is implemented yet, except the feasibility proofs noted in section 2.
Current phase: the demo CL model end-to-end (M1, then M2).

## 1. Goal and ruled scope

Prove, for a PyMTL3 model, that it implements a C/C++ functional
reference model, in this exact sense (ruled by the user, 2026-12-01):

- Completion is by handshake: the DUT asserts a done condition
  (valid && ready, or an explicit done signal). Per the Q4 ruling,
  the model itself must provide an output interface that indicates
  done together with the result to compare against the reference;
  done is not declared externally in the schema.
- Input model: a single transaction per reset.
- Equivalence scope: external transaction outputs only. Internal
  state is never compared directly.
- The proof is bounded: the transaction must complete within N cycles.

Formal property, for symbolic transaction input x in the legal domain D,
reference result R(x), DUT output O(x, t) and done(x, t):

    forall x in D: exists t in [1, N]: done(x, t) and O(x, t) = R(x)

Equivalently, the solver is asked for a counterexample:
exists x in D with no completion within N cycles, or a completion whose
output differs from R(x). UNSAT = bounded equivalence proved;
SAT = a concrete counterexample transaction.

Standing direction (user, 2026-12-01): every PyMTL3 model must be
compile-able by Codon through the translator (tools/codon_cl/gen_engine.py).
Codon never runs on the .py model directly (it cannot import pymtl3);
compile-ability means: the model is in the translator dialect and
gen_engine.py generates an engine that Codon builds.

## 2. Feasibility already proven (2026-12-01, whss5 scratch)

Scratch: /Local/chenpeng/codon-ir-test/ (not in the repo).

- PulseAccumCL (demo/accum_cl.py): gen_engine.py reports 0 problems,
  emits gen_engine.codon (176 lines); codon build --llvm emits
  gen_engine.ll (26,217 lines, 461 functions, including eng_tick,
  eng_push, PulseAccumCL_up_compute, PulseAccumCL_up_commit); the
  shared library also builds.
- Codon directly on accum_cl.py fails at the import line:
  no module named pymtl3. The translator path is the only path.
- A C functional reference for the demo (c_ref/accum_ref.c, untimed:
  drops the pending/next staging and the 2-tick latency, keeps the
  transaction result) validates against the demo testbench stimulus
  (pushes 10, 20, 200, 100, 5 at 8 bits -> total=79, count=5) and
  emits clean LLVM IR (accum_ref.ll, 633 lines, 5 functions) via
  zig cc -emit-llvm (no clang exists on whss5; ziglang 0.17.1 in a
  /Local venv provides the Clang/LLVM front end).

## 3. Architecture

    C reference --- Clang/zig cc ---> clean LLVM IR --- subset encoder ---+
                                                                          |
    PyMTL3 model - elaborate -> fields / schedules / block bodies         +--> TIR
                 - extractor (extends gen_engine front end) ->            |    (typed BitVec
                    transition equations (S_next, O) = F(S, I) -----------+    expressions)
                                                                          |
                                              unroll N cycles, miter -----+
                                                                          v
                                                              Z3 / Bitwuzla
                                            UNSAT = proved; SAT = counterexample,
                                            replayed in C executable, PyMTL3
                                            simulator, and Codon engine

Key asymmetry: LLVM is used where LLVM is clean (the restricted C
reference: a few pure SSA functions), and not where it is not (the
Codon engine IR is ~26k lines of runtime/GC with the model behind an
opaque handle). PyMTL3 extraction happens at the elaborated-model
level, where signal widths, state, and scheduling are explicit.

Alternatives considered and set aside as the primary route:
- Alive2 on the two LLVM IRs: a per-function refinement checker; it
  cannot state the exists-t<=N handshake property, its poison/undef
  semantics do not match Bits semantics, and the Codon runtime
  dominates the DUT-side IR.
- A general ESBMC-on-LLVM-IR: a multi-year verifier project whose
  hardest sub-problem (modeling the Codon runtime and heap) is
  exactly what this plan avoids. A restricted-subset IR encoder for
  the C side only (section 5, component C2) keeps the useful part.

## 4. Restrictions (the shared dialect)

One transaction schema per verified pair (input struct, output
struct, done condition, bound N), declared in one place (open
question Q6). Both sides are restricted; anything outside the subset
is rejected with a located diagnostic, in the style gen_engine.py
already uses, never silently modeled.

Common:
- Fixed-width unsigned integers only (BitsN on the PyMTL3 side,
  uintN_t on the C side); wrapping arithmetic; no float in v1.
- No heap allocation, no recursion, no function pointers, no I/O,
  deterministic behavior only.
- Loops only with static bounds (unrollable).
- Division/modulo only by a constant nonzero divisor (Q7 ruling).
- Variable-index state arrays are out in v1 (constant-index is in);
  they return at M3, designed against the Q9 block (Q7 ruling).

C side, additionally:
- No pointer arithmetic or aliasing: state passed as a single struct
  pointer; arrays fixed-size with constant indices.
- Single entry function R(x) -> y; no signed-overflow reliance
  (unsigned wrap semantics only); no external calls.

PyMTL3 side, additionally:
- The existing Codon translator dialect (enforced by gen_engine.py).
- Single clock and single synchronous reset in v1.
- State is exactly the set of fields written at the clock edge
  (the ff schedule the translator already computes).

## 5. Components

- C1 Transaction schema: a small declaration (Python or YAML) naming
  the reference entry, the DUT model class and parameters, the input
  and output fields, the done condition, and N.
- C2 C-side encoder: reads the reference LLVM IR (-O1, mem2reg),
  inlines the call tree from the entry function, unrolls static
  loops, and emits TIR expressions over the input fields. Rejects
  any instruction or call outside the subset (heap, variable-index
  memory, intrinsics other than a whitelist).
- C3 PyMTL3 extractor: extends the gen_engine front end (elaborate,
  read fields/schedules, extract block and method bodies) with a new
  back end emitting, per model, combinational equations and
  next-state equations in TIR, instead of only Codon source.
- C4 TIR: typed bitvector expression IR (constants; input/state/wire
  references; arithmetic, logical, comparison, concat/extract,
  zero/sign extension, truncation, shifts; ite; next-state bindings).
  Explicit width and signedness on every node. Independent of both
  PyMTL3 objects and LLVM values.
- C5 Miter and solver back end: builds S_0 (reset state) ... S_N,
  holds the transaction input constant unless the harness changes it,
  encodes the done-capture (first t with done set), and asks the
  solver for the counterexample formula of section 1. Z3 first;
  Bitwuzla as an alternate back end behind the same interface.
- C6 Counterexample replay: decodes a SAT assignment into a concrete
  transaction, runs it through the C executable, the PyMTL3
  simulator, and the compiled Codon engine, and reports the first
  divergence (cycle, signal, values). A counterexample that does not
  replay is an encoder bug and is reported as such.
- C7 Validation gates (must pass before any UNSAT is called a proof):
  (a) extractor differential: TIR transition function vs the real
      PyMTL3 simulator, random states/inputs, outputs and full state
      compared every tick;
  (b) same differential against the Codon engine (native speed, far
      more coverage on large models);
  (c) C-encoder differential: TIR evaluation of R vs the compiled C
      reference on random inputs.

## 6. Role of Codon (the tool)

Codon is deliberately outside the proof chain: no UNSAT verdict
depends on the Codon compiler, its runtime, or its LLVM IR.

- Dialect gate: Codon compile-ability through the translator is the
  standing enforcement that a model is inside the restricted subset.
- Shared front end: the extractor (C3) reuses gen_engine.py, the
  Codon translator, for elaboration, extraction, and diagnostics.
- Fast third implementation: the compiled Codon engine is the
  high-coverage differential partner (gate b) and the third replay
  target (C6).
- Library reuse: the Codon install ships libcodonc.so with compiler
  and JIT headers (codon/compiler/engine.h, jit.h, 0.20.8); the
  harness may embed it to compile and execute engines in-process
  instead of shelling out to the CLI. libcodonrt.so is already linked
  by every engine build.
- Not reused: Codon IR (CIR) as the extraction level. It is typed,
  but it describes the generated imperative engine (tick loop, handle
  object), a representation that has already discarded the update /
  clock-edge structure the extractor needs; it is also an internal,
  version-unstable API. Kept as a fallback if source-level typing
  becomes a blocker (Q8).

## 7. Milestones

M1 IMPLEMENTED AND GREEN, 2026-12-01 (tools/codon_cl/equiv/, see its
README.md): PulseAccumCL - the demo model itself, which now
carries the Q4 done-with-result interface in ../demo/accum_cl.py -
is proven equivalent to the
accum_txn C reference at N=2 - UNSAT for the correct pair, SAT with
a replayed counterexample (x=0: result (0, 0) vs reference (0, 1))
for the planted-bug fixture. All C7 gates pass: TIR vs the PyMTL3
simulator (400 random ops, full state compared), the two
extraction routes in lockstep (gate A2), C encoder vs the compiled
C reference (200 random inputs), broken-fixture SAT + replay. Run
with equiv/run_m1.sh. M1 slice limits: single component,
64-bit fields with model-level masking, the LLVM subset the -O1
reference uses. The model also still passes the Codon translator
(0 problems) and the generated engine builds with eng_result_* -
the standing compile-ability rule holds for the new fixture.

- M1 PulseAccumCL end-to-end (the demo is the fixture; per the Q4
  ruling it first gains a done-with-result output interface, since as
  written it has none): schema for one push transaction; C3 emits its
  transition equations;
  C2 encodes accum_run from accum_ref.ll; C5 returns UNSAT at N=2;
  a deliberately broken variant (e.g. count not incremented) returns
  SAT and the counterexample replays (C6). All gates (C7) green on
  the fixture.
- M2 A second, parameterized model with a real valid/ready handshake
  and data-dependent latency (completion cycle varies with input),
  proving the exists-t<=N encoding is doing real work.
- M3 Next phase, after the demo CL work: one real gem5 CL block with
  its C functional reference, including the extractor coverage it
  forces. Which block is chosen when that phase opens (Q9 ruling).
  BLOCK CHOSEN 2026-12-01 (user): StorageManagerCL (o3/storage_manager_cl.py),
  standalone configuration. The proof configuration is carried in
  the pair schema's model.params - cfg_depth (the storage size;
  power of 2, small, e.g. 4), cfg_num_threads=1 and the
  cfg_max_*_per_cycle caps - the same mechanism as nbits in the
  M1/M2 schemas; the proof is stated for that configuration.
  SM SEMANTICS AS PINNED from the model (2026-12-01, for the M3-3
  reference; schema config: depth 4, 1 thread, FTQ mode
  cfg_support_squash_at_idx=False, peek port off, caps 1/cycle,
  one op per cycle): INVALID=-1; reset free order is 0,1,2,3.
  alloc pops the free-list head and appends at the thread tail
  (count+1); its returned index is computed at call time by
  walking the live free list past this cycle's reservations.
  pop_front and release_head are the same transition in this
  config: free the head entry, push it at the free-list HEAD,
  freshen its data slot, count-1 (pop_front returns None - the
  value is observed via get_oldest before the pop). Freed slots
  always re-enter at the free-list head, one at a time; clear and
  reset walk the thread chain head-to-tail pushing each entry at
  the free-list head, so the freed chain lands REVERSED ahead of
  the previous free list, all data slots freshened. (squash_to,
  BPU mode only, differs: it appends the freed chain in order in
  O(1).) write_entry overwrites any slot's data at the commit.
  Data writes land at the commit tick; an allocated slot's data
  is the alloc's data, a freed slot's data is the fresh entry
  (0 in the int configuration). nxt_ptr is fully determined by
  the thread-queue order and the free order, so the abstract
  reference (two order arrays + data) determines every
  observation, including next_ptr and free_head.
  Prerequisites cleared 2026-12-01: SM generates 0 problems with
  truthful types (default entry payload is now a concrete int;
  translator refuses incompletely-typed fields/exports and warns
  by name on the standalone factory call). The three M3 unknowns
  named at the time - array state in the TIR (Q7 revisit), a
  transaction shape for a buffered multi-interface block, and a C
  functional reference - were ruled as M3-1/M3-2/M3-3 in section 8
  and resolved in the implementation; see the M3 IMPLEMENTED note
  below.
- M4 Regression integration: equivalence checks join the codon_cl
  tooling as a repeatable command; broken-model fixtures prove the
  checker can fail.

M2 IMPLEMENTED AND GREEN, 2026-12-01: SeqMulCL (equiv/mul_cl.py), a
parameterized sequential shift-add multiplier with a real
valid/ready input handshake (push rdy = not pending, not busy, no
unconsumed result) and data-dependent latency - done at tick
bitlen(b) + 3, i.e. t in [3, 11] for nbits=8 - is proven equivalent
to mul_txn at N=11 (UNSAT). The miter was generalized accordingly:
multi-input schemas, a wait-for-rdy input phase, and per-cycle
done sampling on cloned states (the exists-t<=N encoding). The
bound is tight: at N=10 the checker returns a liveness
counterexample (b=255, done never asserted) that replays as
done=False in the PyMTL3 model. The planted-bug fixture (mcand
shifts by 2) returns SAT (a=213, b=3: 1065 vs 639) with replay.
(The witness was a=238, b=3 until the M3 work made the executor's
integer domain signed 64-bit; the counterexample is replay-verified
in both forms.)
Gates: MA (gen-route TIR vs simulator, 600 random ops across
transactions), MB (encoder vs compiled C, 200 inputs), MC (broken
SAT + replay); the M1 run stays green on the generalized checker.
One domain lesson, now in mul_ref.c: the reference masks its
inputs to nbits exactly as the model's push does, so the proof
covers full 64-bit input words. Run with equiv/run_m2.sh.

M3 IMPLEMENTED, 2026-12-01 (fixed-sequence family green;
symbolic-op proof in progress): StorageManagerCL at the schema
configuration (depth 4, 1 thread, FTQ mode) against the abstract
step-shaped reference equiv/sm_ref.c (M3-3 ruling): the reference
state is two order arrays + per-slot data, one sm_ref_step call
per cycle, and the checker carries the encoded state across
cycles - an extension of the encoder's M1/M2 single-stateless-call
use. Differential gates before any proof: test_sm_ref.py
(compiled reference vs the PyMTL3 simulator: 6 directed + 2,000
random sequences x 14 cycles, all 17 observations compared every
cycle) and test_sm_tir.py (TIR vs simulator over the same corpus
shape). TIR array support per M3-1: list state is unrolled to
per-slot scalar fields as the translator's fields.json presents
them; a symbolic-index read is a mux over slots, a write updates
every slot conditionally; the executor's integer domain is signed
64-bit in both modes (SM's INVALID=-1 sentinel requires it). The
C encoder grew what this reference's shape forced: seeded state
cells carried across calls, parallel phi evaluation at block
heads (clang's canonical loop form pairs a k phi with a k+1 phi
whose incoming value is the k phi itself; sequential evaluation
reads the updated register and skips an iteration), symbolic-slot
loads/stores over seeded extents, memmove, and solver-grade
branch pruning seeded with the schema's legality constraints
(a symbolic-slot store leaves If-chains in state slots it cannot
touch, and only the legality assumption lets pruning see through
them). The fixed-sequence checker (equiv/check_seq.py) drives
the six directed sequences of equiv/sm_pair.json with symbolic
payloads and write indices, comparing the 17-value observation
vector plus the get_by_index presence flags every cycle: all six
EQUIVALENT (fill_drain, release_reuse, clear_reversed,
reset_partial, write_slots, churn). The planted-bug fixture
(equiv/sm_broken_cl.py - the alloc commit prepends the new entry
at the queue head instead of appending it at the tail) returns
SAT on every sequence, and the counterexample replays in the
PyMTL3 simulator. Run with equiv/run_m3.sh (verdict line at the
end of this section).
The reference IR must be generated with -fno-vectorize
-fno-slp-vectorize -fno-unroll-loops: plain -O1 vectorizes the
next_ptr reconstruction loops into peeled remainder loops outside
the encoder's subset. The symbolic-op proof (M3-2(b),
equiv/check_sym.py: the op itself is a symbolic input per cycle;
DUT state, reference state and observations merge fieldwise as
If-chains at each cycle boundary, so the entry count stays one).
First verdict, 2026-12-01: L=3 EQUIVALENT - all op sequences of
length 3 at depth 4, all payloads and indices, in 8,803 s. The
per-cycle cost grows steeply with the merged formulas (cycle 0
under a minute, cycle 1 ~46 min, cycle 2 ~100 min; the final
solver check itself took seconds), so L=10 is impractical
without optimizing the symbolic execution. Two optimization
rounds followed. (1) The merge/grouping code keyed values by
repr(), pretty-printing whole term trees per comparison - a
cProfile run attributed 88% of runtime to the z3 printer;
structural keys (z3 AST ids; terms are hash-consed) replaced
them: L=2 2,800 s -> 34.9 s, L=3 8,803 s -> 223.7 s. (2) A
second profile showed the cost had moved into the machinery
itself: ~51% solver-backed branch pruning inside the C encoder
(~12.7k fresh solves per run), ~14% simplify in the TIR
executor's fork feasibility. Three landings: the reference
(sm_ref.c) was rewritten branchless and scalarized - named
scalars and conditional moves instead of array scans, so its
IR carries 71 selects and 8 branches where it had 24 branches
(its differential gate re-validates it); the encoder prunes
through ONE incremental solver per encode (each conjunct
registered once behind an activation literal, checks via
check_assumptions) instead of a fresh solver per branch point;
the executor memoizes fork feasibility on (path, test) AST ids
- with the cache HOLDING both terms, since an AST id is only
unique among live ASTs and a stale verdict once pruned real
paths (both broken fixtures went UNSAT before that fix).
Encoder gaps the new IR flushed out, all fixed: i1 logic
binops (with lazy op dispatch - the eager table crashed on
Bool operands), switch terminators, `icmp samesign`, and
sext i1 -> i64 modeled as zext (a gated decrement compiles to
count + sext(live); the miscount made clear/reset sequences
fail before the fix). After round (2): L=2 EQUIVALENT in
27.0 s, L=3 in 125.2 s, run_m3.sh green end to end including
symbolic legs (good=0, broken=3, sym=0, sym_broken=3). The
growth law is unchanged - the merged terms still grow ~4-5x
per cycle - so unrolling remains the wrong road to L=10: the
old-code L=10 run launched 2026-12-02 was still inside cycle 5
after ~3.5 h (cycles 0-4: 35 s, 35 s, ~3 min, ~10 min, ~56 min).
Closing all lengths took the inductive route, RULED (a)
2026-12-02 and recorded at the end of this section. Two executor bugs the M3 work flushed out, both fixed:
a forking helper called in assign position returned the last
sibling path's value on every path (the caller's locals dict was
shared across result paths), and a raise on a solver-infeasible
path (a dead fork reaching alloc's no-free raise on an rdy-true
continuation, an artifact of merged If-chain states) now drops
the path instead of aborting the run, while a raise on a feasible
path still stops it.

INDUCTIVE ROUTE IMPLEMENTED AND GREEN, 2026-12-02 (ruled (a)
the same day, after the L=10 unrolling run was killed at the
user's go-ahead ~4.2 h into cycle 5 with no verdict).
sm_invariant.py states the coupling invariant over the model's
LIVE cycle-boundary state - which is the _next_* field set, not
_state_* (callee reads consult _next_*; _state_* lags a tick
and is overwritten by the ff phase before any use; observable
data is _state_data overridden by the same-cycle update list -
there is no _next_data array) - in eight clause groups:
queue_chain and free_chain (the link chains from _next_head /
_next_free_head enumerate the reference's queue / free order
arrays; tail and count agree), counts (0 <= qlen <= depth;
flen = depth - qlen), partition (queued and free positions
hold distinct slots), data (each slot's observable data - the
update list folded newest-first over _state_data - is present
and equals the reference's), pending (every pending count is
zero at a boundary), upd (update count in range; entries below
the count carry slot indices and present values), peek_pins
(the disabled peek port's pins). test_sm_inv.py gates the
invariant on reachable states: 6 directed + 400 random
sequences x 14 cycles, every group at every boundary, PASS.
check_ind.py proves the base case (the invariant holds at
reset) and the step: from an arbitrary invariant state, one
symbolic cycle preserves the invariant and the cycle's 21
observations. The step runs as a grid of 7 ops x 5 queue
lengths - 35/35 cells UNSAT on 2026-12-02, each ~13-27 s -
with every path the executor drops audited infeasible under
the invariant (a drop the invariant cannot excuse would be a
SAT of kind ENVELOPE). The negative control - the broken
fixture's alloc cell at qlen 2 - is SAT with the planted bug's
signature (head/tail/link divergence after one alloc). Two
defects the step flushed out, both fixed in the invariant: its
data fold applied the update list oldest-first where the model
scans newest-first (invisible on reachable states, whose
update lists never repeat an index), and update entries with
out-of-range indices are never matched by the read scan but
ARE applied by the commit as negative-index writes, so the
upd clause now excludes them. Machinery the route needed in
the executor and drivers: a symbolic-mode out-of-range state
list write kills the path (tir._DeadPath) for the caller to
audit, instead of crashing; run_tick accepts the entry
condition so the tick executes seeded with the invariant; the
step pins the fields the invariant fixes to one value
(pending counts, peek pins) to constants rather than
quantifying over them, and splits on the queue length, which
together took the step from no-branch-finished-in-an-hour to
tens of seconds per cell. run_m3.sh runs the full suite
including the invariant gate, the 35 cells and the negative
control: good=0, broken=3, sym=0, sym_broken=3, inv=0, ind=0,
ind_broken=3. With base and step proven, StorageManagerCL is
equivalent to its abstract reference for ALL op-sequence
lengths at the schema configuration; the bounded proofs are
subsumed.

M4 IMPLEMENTED AND GREEN, 2026-12-02 (ruled (b): unified
command plus portable dependency resolution; CI wiring into
the repo's package workflow was left out as a separate
decision). equiv/run_all.sh is the single regression entry
point: it resolves PY / PYMTL3 / O3 / Z3PATH / CLANG by
override, then auto-detection, then the whss5 defaults -
PYMTL3 derived from the script's own location first, z3
skipped as an overlay when the chosen python imports it,
clang falling back to ziglang - prints the resolution table,
and stops in preflight with instructions when a dependency
cannot be satisfied (verified: a PY that cannot import
pymtl3 fails preflight, exit 2). It then runs the M1, M2 and
M3 suites in order - each suite already checks every leg
against its expected verdict, so a broken fixture proving
EQUIVALENT fails its suite - and aggregates one summary line.
--quick keeps every differential gate and broken-fixture
control and reduces only the two long proof legs (symbolic-op
proof at L=2, the inductive grid at qlen=2). Verified on
whss5: --quick PASS in ~3.4 min (M1 3 s, M2 10 s, M3 190 s);
the full run PASSes in ~6.8 min (M3 393 s at full depth).
With M4, the plan's milestones M1-M4 are all landed; the
equivalence checker is a repeatable command in the codon_cl
tooling, and its fixtures prove it can fail.

M5 - the FTQ pair (2026-12-03, FTQ Part 2; Part 1 was the
extraction machinery: records as tuples, one level of
subcomponents, keyword/defaulted calls, dead-try
elimination, call-free chained comparisons, concrete
short-circuit semantics). FTQCL at the proof configuration
cfg_ftq_entries=4, cfg_max_threads=1 (113 fields, 19
interfaces, 67 helpers extracted) against an abstract
step-shaped C reference (equiv/ftq_ref.c: order-array
queue of 12-slot records, peek cursor as (position, mode),
two latency domains - SM-domain views land one tick after
issue, FTQ-domain count/status/flush one tick later - and a
one-deep delay line carrying each cycle's issued ops into
the next cycle's FTQ-domain apply). Semantics pinned from
the model before the reference was written
(ftq_semantics.md); the differential gate caught and fixed
two reference defects (pop reseat on an emptied queue;
invalidate deferred, not dropped, behind a same-cycle
squash/reset) and now passes 7 directed + 2,000 random
sequences x 14 cycles at 19 observations/cycle under full
same-cycle concurrency. Directed-sequence proof
(equiv/ftq_check_seq.py, full concurrency, all payloads
symbolic): all 7 sequences EQUIVALENT. Planted-bug fixture
(o3/ftq_broken_cl.py: the plain-insert apply gate loses its
same-cycle squash conjunct, F-07): SAT on squash_races,
first mismatch at cycle 3, replayed in the simulator.
Symbolic-op proof (equiv/ftq_check_sym.py) under the ruled
transaction shape (section 8, FTQ-1): built and running -
cycle 0 merges to one entry and checks clean, but the
merged-state tick at FTQ width makes each later cycle take
tens of minutes, so no multi-cycle symbolic verdict is
claimed; the directed family is the completed bounded
proof, and cone-of-influence trimming (section 9) is the
named cure for the symbolic layer's cost. Twelve
value-shape fixes landed in the shared machinery on the
way (tuple/OptVal merge normalization in tir.py and
check_seq.py, don't-care leaf reads on absent Optionals,
llvm.memset and operand-attribute coverage in
c_encode.py, check_seq._bv accepting BitVec presents -
the last one caught by the M3 regression re-run). Fold-in:
equiv/run_m5.sh, wired into run_all.sh; full regression
re-verified green after the Part 2 machinery changes
(M1, M2 exact verdicts; M3 all seven legs exact; M5 gates
and directed legs green). The unbounded coupling
invariant for FTQ is a separately ruled step, not part of
M5.

M5 addendum - trimming and invariant pricing
(2026-12-03). The FTQ unbounded invariant was grilled and
RULED (b): cone-of-influence trimming first, re-baseline
the symbolic layer, then price the invariant against the
trimmed cost. Trimming landed (equiv/coi.py: summary-
based dataflow slicing over the TIR; ftq_check_sym.py
re-pins fields outside the observation closure at each
cycle boundary): 22 of 113 carried fields fall outside
(18 perf counters, 4 SM pair-logging fields); the other
91 are genuinely in the cone. Re-pinning alone did not
move the cost. Grouped merging (merge within a reference
trajectory, observe per group) made cycles complete
(~2 min each through cycle 2) where the fully-merged
design never finished cycle 1, but the entry frontier
grows ~x14 per cycle (14, 198, 2,800, 38,816 entries)
and dedup collapsed nothing; the grouped L=4 run was
killed at the user's word after 481:55 CPU-minutes with
no verdict (the final check over 38,816 entries never
returned). Trimming moves the bottleneck rather than
shrinking it: no multi-cycle symbolic verdict is
claimed for FTQ at any bound. The invariant is priced
in ftq_invariant_pricing.md: Stage A the invariant
itself (7 clause groups - SM's queue_chain / counts /
payload / upd / pending transplanted and widened to
12-slot records, plus the new ftq_lag two-latency-domain
clause, the cursor-position clause, and the
deferred-invalidate flag clause) with its reachable-
state gate; Stage B three probe step cells to measure
per-cell cost under the invariant; Stage C the full
step grid (200-400 cells, planning range 10-100
core-hours), to be ruled only with Stage B's numbers
in hand. The invariant itself remains unruled.

M5 addendum 2 - Stages A+B landed (2026-12-04, ruled
as one step; Stage C waits). Step 0: FTQ extraction and
the TIR gate re-verified PASS at entries=4 against the
current gen_engine (BL-1..BL-4 + R-0/R-1 era) - the
translator's moves did not break the pair. Stage A:
ftq_invariant.py (8 clause groups: queue_chain, counts,
payload, upd, pending, ftq_lag, cursor, inv_flag) with
test_ftq_inv.py's reachable-state gate - PASS, 7
directed + 400 random sequences x 14 cycles under full
concurrency, all groups at every boundary, NO clause
defect found (0 of the budgeted 2-4 strengthening
rounds needed; two builder-form bugs fixed on the way:
sort-aware update-list fold, and one _bb normalizer for
the bb_idx leaf's three forms). Base case PASS. Stage
B: ftq_check_ind.py (COI re-pinning, invariant-pinning,
qlen/cursor splits, dropped-path ENVELOPE audit) ran
the three probe cells: idle@qlen0 PROVEN (UNSAT) in
2,652 s; ins@qlen1 TIMEOUT at the ~2 h cap, no verdict;
pop@qlen2 (cursor seated) TIMEOUT at the ~2 h cap, no
verdict. The pricing's 1-3 min/cell assumption missed
by ~25-100x: even the cheapest cell costs 44 min, and
the pinning did not bring per-cell cost into range.
Stage C recomputed from B's numbers: >=150-300
core-hours at the most charitable per-cell cost,
>=400-800 at the demonstrated ins/pop lower bound -
not a routine grid run; it needs a new ruling with
these numbers in hand. No shared machinery was
modified, so no regression re-run was triggered.

M5 addendum 3 - route (a) repair + cheap-family probe
(2026-12-04). The R-program's presentation change
(gen_engine R-5 era) made sm._next_data_upd_idx plain
List[int] (was List[Optional[int]]), which crashed the
invariant's payload/upd clauses (.present reads) and
with it the Stage A gate. Repair RULED route (a) and
landed, confined to ftq_invariant.py: the upd hit is
cnt > k and idx == i over the plain-int index (sound:
a recorded index is always a real slot 0..3, the -1
sentinel never equals one); the upd clause's own
.present reads fixed the same way. Full audit against
the current fields.json found no other stale spots
(the upd VALUE side is unchanged, still
List[Optional[FTQEntry]]). Gate re-PASSED in full
(7 directed + 400 random x 14 cycles, all 8 groups),
twice - gen_engine moved again mid-run (2324e976 to
63e2aead) and the gate plus base case were re-verified
under the final md5. Cheap-family probe (cells via
ftq_check_ind.py, extended with reset/squash/adv ops):
reset@qlen2 PROVEN in 800 s (the one genuinely cheap
cell; empty post-state, no flush capture);
idle@qlen0 RE-PROVEN against the repaired formula in
4,897 s; squash@qlen2 TIMEOUT at the 2 h cap, never
reached the merge - the flush capture plus clear walk
is tick-walled, same class as ins/pop, despite the
empty post-state; adv@qlen2 (cursor seated) SAT, kind
OBS, in 2,077 s - an observation mismatch from an
invariant state, NOT diagnosed (no witness extracted).
The gate passes on reachable states with advances
included, so the first hypothesis is an invariant
state the gate never reaches (a strengthening
question), ahead of a model/reference divergence or a
seeding artifact; the adv diagnosis needs its own
ruling. Family read: the six-op control/cursor family
(~50 cells) cannot complete as posed - squash is
tick-walled and adv is SAT-blocked. The demonstrably
proven core is {idle, reset}: 10 cells at ~7-16
core-hours on measured rates; inv plausibly joins by
shape (unmeasured); preset is adv-class (unmeasured).

M5 addendum 4 - adv SAT diagnosis (2026-12-04, RULED
and done; diagnosis only, nothing strengthened). The
adv@qlen2-seated witness: exactly one mismatching
observation, obs[14] peek_is_branch - DUT 1 vs ref
-4432426694367269647 (garbage). Classification H1:
the invariant is loose on the REFERENCE side. The
payload clause couples entry bool leaves by truth
value only, so a ref entry's bool slots may be any
nonzero garbage; ftq_ref.c reads slots 8/9 only as C
conditions but copies slot 4 (is_branch) RAW into
obs[14] - the only raw bool-slot read in the
reference. Reachability evidence (new tool
ftq_adv_reach.py, concrete TIR machine + compiled
reference in lockstep): over 26,090 reachable
boundaries every queue entry's slots 4/8/9 are in
{0,1} (structural - append_entry is the only writer
and writes 0/1); the witness's garbage tail
combination was searched for directly and never
occurs. H3 excluded by the dump: the SAT model's
pre-state satisfies all 8 clause groups and the cell
splits - what the cell assumed is too weak, exactly.
The implied strengthening (STATED, not applied,
awaiting ruling): in the payload clause, for each
queue position p < qlen, require ref slots p*12+4,
p*12+8, p*12+9 in {0,1} (slot 4 load-bearing; 8/9
same-kind hygiene; positions only, beyond-qlen slots
are never read before append overwrites them). The
exposure is shared by every op whose post-step peek
lands on an entry (idle at qlen>0, pop, preset, ins);
idle@qlen0 was immune only because an empty queue has
no entries. Priced cost of applying: trivial formula
growth, gate re-run minutes, adv cell re-run
~2,030 s - under one core-hour plus the gate.

M5 addendum 5 - bool-slot strengthening applied
(2026-12-04, RULED and landed). ftq_invariant.py's
payload clause now requires, per queue position
p < qlen, ref slots p*12+4 (is_branch), p*12+8
(bb_present), p*12+9 (valid) in {0,1}; positions
beyond qlen unconstrained; no other clause touched.
Stage A gate re-PASSED in full with the strengthened
payload (7 directed + 400 random x 14 cycles, all 8
groups); base case holds (re-verified under successive
gen_engine md5s as the translator moved during the
day). BUT the adv@qlen2-seated re-run TIMED OUT at
the 2 h cap: merge unchanged (877 s), then the
dropped-path audit + OBS/INV check phase ran past
the cap without returning - against the weak
invariant the same cell's checks took ~1,119 s. The
{0,1} disjunctions are formula-trivial but
solver-expensive: they ride every check query and
the audit multiplies them. The addendum-4 estimate
("under one core-hour") was wrong on the check side,
corrected here. The run did not separate whether the
OBS check or the INV-preservation check is the wall
(the checker logs no per-check split in the audit
phase). Preservation status, precisely: idle/reset
PROVEN verdicts stand (proved from the weaker
invariant's larger state set); the gate shows the
new clause holds on reachable states concretely; the
witness class is closed by construction; but NO op
has yet been proven to preserve the strengthened
invariant symbolically - adv would have been the
first and it timed out in the checks. Next question
if adv is pursued: instrument the check phase
(audit vs OBS vs INV split) and re-price.

M5 addendum 6 - adv check-phase split (2026-12-05,
RULED and done). ftq_check_ind.py now times every
check-phase solver query (audit per path, OBS and INV
per entry, closing split line; instrumentation inert -
reset@qlen2 re-ran to the same PROVEN verdict). The
split is exact: for adv@qlen2-seated the audit is
EMPTY (0 dropped paths - never the wall); the OBS
check on the single merged entry ran past the 2 h
cap and never returned; the INV check never started,
so adv's preservation cost under the strengthened
invariant is STILL unmeasured. Mechanism: under the
weak invariant OBS was SAT and the solver stopped at
the garbage-is_branch witness after ~1,130 s of check
time; the strengthening deletes exactly that witness
class, converting OBS into a full UNSAT proof whose
case space the per-position {0,1} disjunctions
multiply - measured > 7,200 s, > 6x the SAT time, no
bound in sight. By-product, the first split ever
measured for a proven cell: reset@qlen2 = OBS 4 s,
INV 490 s (INV is reset's wall, 99% of its check
cost). Attack candidates, STATED not applied:
(1) per-observation OBS split - the OBS query is one
Or over 19 mismatches; 19 per-observation UNSAT
queries isolate the expensive term (almost surely
peek_is_branch) and let the other 18 close fast;
small checker change, adv plausibly minutes to ~1 h;
(2) check-time case split on the bool-slot
assignments the peek path reads (2-8 sub-queries at
qlen2, each disjunction-free); (3) clause-slicing INV
by COI write-set - now second in line, since INV is
not adv's wall (but reset's 490 s says INV cannot be
assumed cheap; any adv attack must budget an INV
measurement after OBS falls). Family implication:
every peek-reading cell (adv, preset, pop, idle at
qlen >= 1) faces an OBS-UNSAT of the same character -
until an OBS attack lands and is measured on adv,
such cells price as merge ~900 s + OBS-UNSAT
(> 7,200 s lower bound) + INV (unmeasured): not
priceable as a grid. Non-peek cells are unaffected.

M5 addendum 7 - OBS per-observation split (2026-12-06,
RULED and done). ftq_check_ind.py's OBS is now 19
per-observation queries over the once-merged entry
(peek_is_branch ordered last); reset@qlen2 sanity
reproduced PROVEN (split OBS 29.5 s vs 4.0 s
monolithic - per-query re-assertion overhead, same
order, irrelevant next to INV 544.9 s). adv@qlen2
TIMED OUT at the 2 h cap again, but the wall MOVED
and the standing hypothesis BROKE: the 8 state
observations (size, is_empty, is_full, is_ready,
is_head_ready, num_free_entries, sq_flush_bits,
sq_flush_seq) all closed UNSAT at 87-241 s each
(1,239 s total); obs[8] bb_cover (bb_idx_covering_pc
at the probe PC) then ran > 3,520 s unfinished.
peek_is_branch was never reached - the presumption
that it was the hard term is RETIRED until measured.
bb_cover differs in kind: it walks every queue entry,
comparing the probe PC against per-entry start/end
ranges and selecting the covering entry's bb index -
it reads the payload PC ranges of ALL entries, where
the closed observations read counts/flags/flush only.
Whether bb_cover is UNSAT-expensive or hides a
second SAT witness class is unknown; the query never
returned. adv's INV cost under the strengthened
invariant is unmeasured for the third consecutive
run. Three runs, three walls: OBS-SAT witness ->
monolithic OBS-UNSAT -> bb_cover. Next attack, if
ruled: aim at bb_cover alone - case split on which
entry covers the probe (qlen+1 sub-queries) or
COI-slice the query to the PC-range fields. Family:
preset, pop, idle at qlen >= 1 all read bb_cover the
same way and should be presumed to carry a term of
this character; the 8 state observations (~90-240 s
each at qlen2) are the floor OBS price of any
qlen >= 1 cell under the strengthened invariant.

M5 addendum 8 - bb_cover case split (2026-12-06,
RULED and done; it did NOT crack bb_cover). obs[8]
is now 5 sub-queries over the post-step ref state
(case entry<p> = post-qlen > p, entry p covers, no
entry < p covers; case none = nothing covers),
mirroring ftq_ref.c's first-covering-entry selection
exactly; together they are the monolithic query.
reset@qlen2 sanity reproduced PROVEN (all 5
sub-queries 0.0 s at post-qlen 0). adv@qlen2: merge
843 s, audit empty, then case entry0 ALONE ran
> 6,296 s to the cap - 0 of 5 cases closed, the
other 18 observations never started, INV unmeasured
for the fourth consecutive run. Structural read
(stated as a read, not a measurement): the case
conditions live on the REFERENCE state and simplify
only the reference's selection; the DUT side of the
mismatch term still computes bb_idx_covering_pc
through the model's own covering walk over its SM
slot chain, coupled to the ref order only through
the invariant - if the cost is proving the two
walks agree, the split was aimed at the wrong side's
walk. Whether case entry0 hides a second SAT
witness class remains unknown (non-return excludes
nothing). The one named attack not yet tried: COI-
slice the bb_cover query to the PC-range fields,
where a useful slice must cut the DUT-side walk's
cone, not just the reference's. Four runs at adv,
four walls: OBS-SAT witness -> monolithic OBS-UNSAT
-> bb_cover monolithic -> bb_cover case entry0. No
peek-reading cell is priceable as proven; the
proven core {idle@qlen0, reset} stands.

M5 addendum 9 - bb_cover COI slice (2026-12-06,
RULED and done; ABORTED on its own soundness guard,
no sliced verdict taken). The slice: cone 82 of 91
fields (the tick folds every pending buffer into the
post-step update list, so the honest one-step cone
is wide), 115 of 149 invariant conjuncts kept (the
walk's structural core - queue_chain, counts,
payload, upd - stays whole; pending/ftq_lag/cursor/
inv_flag mostly dropped). The mandatory term-atom
audit FAILED on the adv-shaped state: the built
bb_cover terms mention 79 atoms, 50 outside the
cone. Two causes, different in kind: (DUT, 2 fields)
sm._next_peek_head / _next_peek_parked - the
covering term's control flow consults the peek
cursor and coi's summary for the covering method
does not carry them into ret_deps (a nameable
static-cone gap, exactly what the audit exists to
catch); (REF, 48 of 65 slots - the encoded term
mentions ALL 65) this is the ENCODER's cone, not
the C semantics': one ref step forks > 1,019 paths,
every path condition mentions all 65 slots, and the
obs[8] value is a load chaining through the
may-alias store history (~54 slots) - the merged
ref term is an If-chain over those conditions and
cannot be sliced at the level the invariant is
written, whatever the DUT side does. Controls: the
planted-mismatch control failed AT THE AUDIT STAGE
(never reached its query - no soundness positive on
an adv-shaped state); reset@qlen2 reproduced PROVEN
and there the slice genuinely decided obs[8] (at
reset the bb terms are constants, 0 atoms, audit
clean). adv was NOT run - the controls did not both
pass and the ruled experiment is exactly what the
audit aborted. Re-priced read: the slicing premise
fails at the TERM level for a non-empty queue; the
bottleneck was never only the asserted invariant's
size. A repaired attack fixes, in order: the ref
term's breadth (a restructured encoding for obs[8]
- e.g. a dedicated covering term built directly
over the ref state, the way the invariant builds
its coupling terms - a bigger change than any
checker-side slice), then the coi peek-field gap
(small; a widened cone must be justified field by
field, not fitted from the audit's output). Five
runs at adv, five walls; this one names the
deepest cause yet: the reference encoding's term
breadth, not a query formulation.

M5 addendum 10 - dedicated ref bb_cover term + coi
gap closed (2026-12-06, RULED and done). (1) New
equiv/ftq_bb_cover.py: the reference's covering scan
built directly over the post-step ref slot terms - a
nested-If walk over positions reading only 17 slots
(start/end/bb_val/bb_present per position + qlen),
mirroring ftq_ref.c exactly (first covering entry,
signed comparisons, absent bb still breaks the scan,
-1 when nothing covers). Differentially validated
against BOTH the encoder's obs[8] and the compiled C
reference on 4,871 concrete checks, ZERO
disagreements (hand-built edge pairs incl. INT64_MIN/
MAX and boundary probes, 2,600 random-walk steps, 77
adv-shaped). (2) The coi gap's mechanism, measured:
the covering method's own summary was never wrong -
the dependence enters through PATH CONDITIONS, a
class coi's summaries never represented (value
dependence only): the sliced seed's kept conjuncts
and the tick's fork conditions (peek-advance,
pop-reseat) embed the peek fields into every merged
term. Fix: coi.py gains a third summary, cond_deps
(fork-decision dependence, parameter-substituted at
call sites); field_closure deliberately does not
absorb it (verified unchanged: 94 fields, outside 22,
identical). The checker's cone widened honestly to
90 fields / 60 ref slots (kept conjuncts 128 of 149 -
the slice's discount over the full invariant is far
smaller than the original slice promised); post-fix
term-atom audit PASSES (76 atoms, 0 outside).
Controls both pass: reset@qlen2 PROVEN (854 s; the
slice decided obs[8]); planted mismatch SAT (164.5 s)
against the sliced form; directed regressions all
EQUIVALENT. (3) adv re-run TIMEOUT at the 2 h cap
again: merge 2,050 s, then the bb_cover query with
the dedicated term under the FULL invariant consumed
~5,150 s without a verdict; INV unmeasured for the
fifth consecutive run. Standing explanation, now
with both ref-side formulations exhausted: the
remaining cost is the AGREEMENT PROOF itself - the
DUT walks its SM slot chain under the tick's fork
conditions, the solver must show that walk agrees
with the reference scan over every full-invariant
state. One well-posed lever remains untested on adv:
the sliced-assertion query (audit-clean now, planted
control passed against it) - but at 128/149 conjuncts
kept, its expected discount is small. Six runs at
adv, six walls; the proven core {idle@qlen0, reset}
stands, reset re-proven under the current checker.

M5 addendum 11 - adv sliced-assertion run
(2026-12-06, RULED and done; TIMEOUT - the checker-
side attack line on adv is EXHAUSTED). The sliced
query (dedicated term, audit-clean cone, 128/149
conjuncts) ran ~6,097 s to the cap without a
verdict - observably no faster than any prior
formulation (monolithic > 3,520 s, case entry0
> 6,296 s, dedicated/full ~5,150 s; all bounds, no
verdicts). Weakening the asserted invariant did not
move the query. Six formulations of the bb_cover
decision at qlen2-seated, zero returns; the planted
control proves the machinery CAN decide this query
family when a witness exists (SAT 164.5 s), so the
open question is only hard-UNSAT vs hard-to-find
witness, and the standing explanation is
formulation-independent: the agreement proof itself.
adv's INV is unmeasured for the sixth consecutive
run. Housekeeping: an orphaned duplicate adv
process from the case-split era was found at launch
(8:14 CPU-hours burned unmonitored; its twin was
the process killed and reported at the time) - it
was killed in this run's first minute and no cell
processes remain. DISPOSITION, awaiting the user's
ruling: (a) invariant-side - split the cell by
invariant-state cases, or carry walk-agreement as a
lemma clause proven at the chain-mutating steps
(ins/pop) so adv inherits it; a research step whose
own cells are tick-walled; (b) solver-side -
Bitwuzla (Q5, never built), portfolio, tactics;
unbuilt, unpriced, speculative; (c) RECOMMENDED by
the run's analysis: close the cursor family at the
directed + gate level (adv is covered concretely by
the directed layer, the 2,000-random reference
differential, and the invariant gate) with the
inductive adv cell documented as an open limitation,
like the ins/pop tick wall. If the inductive
cursor-family proof is ever resumed, enter through
(a), not a seventh query formulation.

M5 addendum 12 - cursor family CLOSED at the
directed + gate level (2026-12-07, RULED (c)). The
cursor family (adv, and by inheritance the
bb_cover-exposed cells preset / pop / idle at
qlen >= 1) is closed at the level where it is fully
covered concretely: the directed layer (7 sequences
EQUIVALENT, full concurrency), the reference
differential (2,000 random x 14 cycles), and the
invariant reachable-state gate (400 random x 14
cycles, all 8 clause groups, strengthened payload
included). The inductive adv cell remains an open,
documented limitation - six query formulations
returned no verdict, and the blocker is the
walk-agreement proof over the full invariant state,
not a suspected divergence: every concrete check in
the program agrees. The proven step cells stand:
idle@qlen0 and reset@qlen2 under the strengthened
invariant (proved from the weaker invariant's larger
state set, so they cover the strengthened one's).
No further 2 h runs on adv. If the inductive
cursor-family proof is ever resumed, the entry is
(a) the invariant-side lemma route (walk-agreement
carried as a clause proven at the chain-mutating
steps), per addendum 11 - not a seventh query
formulation, and not the solver-side route (b),
which stays unbuilt and unruled. Stage C (the full
step grid, >= 150-300 core-hours) remains unruled
and is NOT implied by this closure: the grid as
designed cannot complete (ins/pop/squash
tick-walled, cursor family closed at gate level),
so any future Stage C ruling would be for a reduced
grid over the provable cells.

M5 addendum 13 - the SVA program (2026-12-07/08,
user "go with the plan"; design of record
pymtl3_sva_design.md in the staging area). A
Zaozi-style SVA property system for PyMTL3 CL
models, built on this flow and now COMPLETE
(Stages 0-4). Properties are declared in the
model's construct() with Assert / Assume / Cover
over a sequence/property AST; a checker-side
harvester validates the leaves against the
extracted TIR census (a Python assert in model
source is dropped by the extractor - these are
not); ONE semantics, the concrete evaluator,
serves three discharge layers: simulation
checking, bounded directed + symbolic proofs
through a monitor synthesized in TIR after
extraction (the existing checkers run unchanged;
an Assert is a model-only bad == 0 observation),
and all-lengths inductive proofs through
property-generic generated clauses (monitor bad /
age / history-provenance over ghost states) with
Assumes carried as a per-cycle legality filter.
A native-SVA bind-file emitter covers the RTL
path. Headline results, all on StorageManagerCL:
P1 (pop needs count) and P2 (reset empties next)
proven at ALL lengths (35/35 inductive cells
each); P3 proven under its Assume A1 at all
lengths (35/35, the (pop, qlen 0) cell vacuous
under the filter); the Stage 4 contract
sm_boundary - Require: a pop is issued only on a
nonempty queue; Ensure: an issued pop is always
accepted - proven at all lengths under the
Require (35/35 cells) and REFUTED without it at
every layer, so the dependence is demonstrated,
not asserted. Contracts are grouping + boundary
roles over the Assume/Assert machinery;
assume/guarantee COMPOSITION was not built and
is out of scope for this flow (no composition
theorem). Layer-bound probes expose internal
fields as model-only observations and as property
leaves; stripping a referenced probe's layer
fails the harvest with a named error. Fragment
limits, fail-loud everywhere: the monitor
compiler refuses Within, GotoRep, NonConsecRep,
Eventually, Until, and PropNot (no finite
decision window), and multi-clock, unbounded
ranges, and inductive liveness do not map under
Q7. Bookkeeping: run_sva.sh runs all seven SVA
gates and is wired into run_all.sh as its own
leg (quick mode shrinks only the two inductive
grids, to qlen=2); run_all.sh --quick is green
WITH the leg (M1/M2/M3/M5 at expected verdicts,
SVA=PASS). The M3 factory baseline break found
during Stage 0+1 (a Callable-annotated field
falling out of the modeled-state subset) was
fixed equiv-side in gen_extract.py. Open, by
the design's own record: FTQCL as the second
target (priced at FTQ prices, not attempted),
the refused fragment, and composition.

## 8. Questions and rulings (all ruled 2026-12-01)

- Q1 Model class for v1 extraction: RULED (a) CL FIRST, 2026-12-01.
  The v1 extractor targets CL models in the translator dialect
  (methods, @update_once, ff/flip/update schedules — the PulseAccumCL /
  gem5 O3 CL world); the TIR is defined over fields and method
  transactions. RTL-style extraction (@update / @update_ff over Bits
  signals), if ever needed, is a second front end into the same TIR.
- Q2 Extraction level: RULED (a) SOURCE-LEVEL EXTRACTION, 2026-12-01.
  The extractor extends gen_engine: elaborate, reuse its field/schedule
  extraction and block/method body parsing, new back end emitting TIR
  equations. RTLIR and Verilog+Yosys are blocked for CL models (neither
  representation carries method/field/schedule behavior) and reopen
  only if RTL models enter scope.
  REVISED 2026-12-01 (user): the reuse is at the artifact level -
  gen_engine.py does the heavy lifting of converting the CL model
  into restricted Codon Python, and gen_extract.py consumes its
  generated artifacts (gen_engine.codon + gen_report.txt, gated on
  0 problems), the same interface gen_tb.py consumes; gen_engine
  internals are not imported. The direct source-level extractor
  remains as an independent cross-check route (gate A2).
- Q3 C-side encoding route: RULED (a) OWN RESTRICTED LLVM-IR SUBSET
  ENCODER, 2026-12-01. It composes with the TIR miter and is
  differential-validated per gate C7(c). CBMC/ESBMC as the whole
  verifier (would force a DUT-as-C translation and lose the custom
  miter) and hand-written SMT per reference (a duplicate implementation
  per reference) are both rejected.
- Q4 Done condition: RULED (b) MODEL-PROVIDED, with the user
  amendment, 2026-12-01: the model must have an output interface to
  indicate done, together with the result to compare with. Schema-
  declared done over observable events and fixed-latency-only are
  both rejected. Consequence: a model without such an interface is
  not verifiable until it grows one; PulseAccumCL as written has
  none, so M1 starts by adding one to the fixture.
- Q5 Solver order: RULED (a) Z3 PRIMARY, 2026-12-01. Bitwuzla stays
  an alternate behind the same SMT-LIB interface; swapping the
  primary later is a configuration change, not a redesign. Portfolio
  execution by default is rejected (regression reproducibility).
- Q6 Where the schema and the bound N live: RULED (a) PER-PAIR
  SCHEMA FILE, 2026-12-01. Declarative, checked in and reviewed like
  code, co-located with the pair (this repo for the demo fixture,
  gem5 for real blocks); the tool owns the format. The schema names
  the C entry, the model class and parameters, the input mapping,
  which model output interface is the done-with-result interface
  (per Q4), and N. Annotations in the model and command-line-only
  are both rejected.
- Q7 Dialect v1 exclusions: RULED (a) THE PACKAGE LINE, 2026-12-01.
  Division/modulo only with a constant nonzero divisor; single
  clock only; no float; variable-index state arrays out for v1
  (constant-index in), revisited at M3 against the Q9 block.
- Q8 CIR fallback: RULED (a) DEFER WITH A NAMED TRIGGER, 2026-12-01.
  CIR is investigated only if the extractor hits a typing/resolution
  blocker that the translator typing demonstrably cannot solve. No
  CIR work is scheduled before that trigger fires.
- Q9 First real block: RULED DEMO CL FIRST, 2026-12-01. The current
  phase is the demo CL model end-to-end (M1, then the M2 handshake
  fixture); gem5 CL is the next phase, and which gem5 block (FTQCL
  was the leading candidate) is chosen when that phase opens, not
  now. No gem5 block is in the current phase scope.
- Q10 Where the code lives: RULED (a) tools/codon_cl/equiv/ IN THIS
  REPO, 2026-12-01, beside gen_engine.py and gen_tb.py. The gem5 side
  holds only per-pair schema files when the gem5 phase opens. A new
  top-level tool directory and placement in the gem5 repo are both
  rejected.
- M3-1 TIR array state (Q7 revisit, for StorageManagerCL): RULED
  (a) UNROLLED SCALARS WITH MUX ACCESS, 2026-12-01. List state is
  kept as depth-many scalar fields, exactly as the translator's
  fields.json presents it; a read with index i is a mux over the
  slots, a write updates every slot conditionally. One executor
  serves the concrete and symbolic domains; cost is linear in the
  schema's depth per access. Z3 array theory (b) is not taken now
  and stays available if a later pair needs much larger depths;
  index concretization (c) is rejected as unsound (input-indexed
  reads).
- M3-2 Transaction shape for SM: RULED (b) SYMBOLIC OPS, BOUNDED
  LENGTH, with (a') FIXED SEQUENCES as the on-ramp, 2026-12-01.
  SM is a FIFO: a single write+read (the originally posed (a),
  withdrawn) tests a buffer slot, not the queue. The transaction
  is an operation sequence; each cycle's op is a symbolic input
  (alloc / pop / release / clear / write / idle) with symbolic
  payloads, states merged at each cycle boundary (never forked
  per op), and an op whose rdy is low acting as a no-op in both
  model and reference. At the schema configuration (depth 4, one
  thread) every behavior of the block manifests within ~10 ops,
  so the bounded proof is exhaustive for that configuration.
  On-ramp: directed fixed sequences with symbolic data (fill to
  full, FIFO drain order, release+reuse, clear+refill) - also the
  differential-gate corpus for the reference; if op merging blows
  up in the solver, the fixed-sequence family still stands as a
  finished M3.
- M3-3 C functional reference for SM: RULED (a) ABSTRACT,
  INDEPENDENTLY STRUCTURED, STEP-SHAPED, DIFFERENTIALLY
  VALIDATED, 2026-12-01. A small C queue model (per-thread ordered
  contents as a plain array, free set carrying the model's
  allocation-order rule, the checker's rdy/no-op discipline),
  exposed as one step(state, op, data, idx, obs...) call per
  cycle with the checker carrying the encoded state across
  cycles - an extension of the encoder's M1/M2 single-stateless-
  call use, in the restricted subset (flat arrays, no hidden
  globals). The allocated index is observable, so the reference
  must reproduce the allocation order exactly (free list popped
  at its head; freed chains appended) - that rule is pinned from
  the spec and model before the reference is written. Gate before
  any proof: random legal op sequences (the M3-2 on-ramp corpus,
  extended randomly) run on the compiled reference and the PyMTL3
  simulator, every observation compared every cycle.
  Transliteration of the CL algorithm (b) is rejected - it would
  certify transcription, not semantics; the RTL model as
  reference (c) is rejected for M3 - it needs the deferred RTL
  front end and merges two programs.

- **FTQ-1 (ruled 2026-12-03, FTQ pair transaction shape)
  (c) one primary op + an independent squash flag.**
  FTQ's ports can fire concurrently and the apply pass
  arbitrates (a squash drops a same-cycle insert - the
  F-07 stale-entry contract with BAC - and suppresses a
  same-cycle pop, D14), so the symbolic layer's per-cycle
  shape decides whether the arbitration itself is proven.
  (a) One op per cycle: the arbitration never fires
  symbolically. (b) Full concurrency in the symbolic
  layer: unpriced branching at entries=4 with 11-leaf
  records. (c) RULED: the symbolic layer carries one
  primary op per cycle (idle, insert, bac, pop,
  invalidate, peek_advance, peek_reset, reset_state) plus
  an independent concurrent squash flag - the F-07 and
  D14 contracts are inside the symbolic envelope - while
  the directed-sequence layer carries full concurrency
  anyway (reset races, advance x pop suppression). Proof
  configuration entries=4 / threads=1 rides in the schema
  (Q6), as do the observations: the TIR gate's set plus
  bb_idx_covering_pc at a fixed probe pc.

## 9. Risks

- Extractor fidelity is the central risk: a wrong schedule, reset,
  or pending-clearing model proves equivalence of the wrong machine.
  Mitigation is C7: proofs are not reported until the differentials
  pass, and counterexamples must replay (C6).
- Solver scale: unrolling costs N x state size; multipliers and wide
  state will stress Z3. Mitigations (later, as needed): cone-of-
  influence trimming to output-relevant state, per-block rather than
  per-system proofs.
- LLVM version drift between the Codon-bundled LLVM and the zig/cc
  front end affects only the C-side encoder input; the encoder
  rejects what it does not recognize instead of guessing.
