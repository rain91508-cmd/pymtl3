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
