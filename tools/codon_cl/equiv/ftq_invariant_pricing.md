# FTQ unbounded invariant — pricing against the trimmed cost

Written 2026-12-03, discharging ruling (b) on the FTQ
unbounded invariant grill: trim first (cone-of-influence),
re-baseline the symbolic layer's cost with it, then price
the invariant against the trimmed cost. The invariant
itself is NOT ruled by this document; it prices the work
so it can be.

## 1. The trimmed re-baseline (measured, final)

COI trimming landed in ftq_check_sym.py (equiv/coi.py):
summary-based dataflow slicing over the TIR; fields
outside the observation closure are re-pinned to their
reset values at every cycle boundary.

- Closure: 22 of the 113 carried fields fall outside —
  the 18 perf counters and the 4 SM pair-logging fields.
  The other 91 carried fields are genuinely in the cone:
  no lagging `_state_*` queue field falls outside (the
  two-latency-domain structure reads them all).
- Re-pinning alone did not move the cost: the pinned-only
  run sat in cycle 1 past 11 CPU-minutes and was killed
  when the grouped restructuring superseded it.
- Grouped merging (merge only within a reference
  trajectory, observe per group) made cycles complete
  (~2 min/cycle through cycle 2) where the fully-merged
  design never finished cycle 1 — but the entry frontier
  grows ~x14 per cycle: 14, 198, 2,800, 38,816 entries.
  Dedup over (ref_state, fields, obs history) collapsed
  nothing: the entries genuinely differ in
  payload-bearing fields.
- The grouped L=4 run was killed at the user's word on
  2026-12-03 after 481:55 CPU-minutes with no verdict:
  cycles 0–3 generated their entries and the final
  violation check over 38,816 entries' observation
  histories never returned.

Verdict of the re-baseline: trimming is sound and stays,
but it moves the bottleneck rather than shrinking it.
The symbolic layer's cost at FTQ width is the payload
terms in the 91 closure fields, and neither field-count
trimming (19%) nor frontier restructuring bounds it.
No multi-cycle symbolic verdict is claimed for FTQ, at
any bound, from any run. (A grouped L=2 run was never
attempted; its final check would face 198 entries and
might complete, but a 2-cycle symbolic verdict adds
little over the directed family, which already covers
7 sequences of 7–13 cycles with full concurrency.)

## 2. What the invariant is

A coupling invariant between FTQ's flattened live state
(the `_next_*` boundary set, 113 fields) and the abstract
reference state (65 slots), in the SM shape
(sm_invariant.py: one builder, named clause groups,
reachable-state gate, then base + step in check_ind.py).
Clause groups, transplanted vs new:

Transplanted from SM's invariant, widened to 12-slot
record payloads:
- queue_chain: SM queue order (head/tail/nxt_ptr walk)
  equals the reference queue order; free chain is the
  complement in allocation order.
- counts/partition: qlen, free count, slot partition.
- payload: each queue position's stored entry leaves
  equal the reference entry's 12 slots (incl. the
  bb present/value split, valid=True).
- upd: observable data = `_state_data` overridden by
  the `_next_data_upd` list, newest-first (SM's clause,
  same shape; FTQ's write capacity is 2/cycle).
- pending: at a boundary every pending buffer is empty
  (counts 0, slots None) — the step starts post-tick.

New for FTQ (the two hard clauses):
- ftq_lag: the two latency domains. The FTQ-domain
  `_state_ftq_count`, `_state_ftq_status` and the
  visible `_state_sq_flush_*` record equal the
  reference's delayed FTQ-domain values, and the
  reference's one-deep delay line (issued ops not yet
  FTQ-applied) equals the difference between the DUT's
  `_next_*` (already applied) and `_state_*` (not yet
  visible) FTQ-domain values.
- cursor: the SM peek cursor (peek_head slot +
  parked flag) equals the reference cursor (mode,
  position), where position is the queue-order index
  of the peek_head slot — a derived quantity, not a
  stored field on the DUT side.
- inv_flag: the persistent deferred-invalidate flag
  (reference st[64]) equals the DUT's unconsumed
  `_pending_invalidate` state at the boundary.

Plus the base case (reset state satisfies the
invariant — expected trivial, as SM's was) and the
observation clause (invariant implies all 19
observations equal — discharged inside the step
checker's OBS verdict, as in SM).

## 3. Cost anchors (all measured on whss5)

- SM step cells (65-field state, scalar payloads):
  13–27 s per (op x qlen) cell, 35 cells, all proven;
  negative control SAT in 7.4 s.
- FTQ directed sequences (concrete ops, symbolic
  payloads, up to 13 cycles): 0.6–9.4 s per sequence.
  Per-tick executor cost on a single path is not the
  problem.
- FTQ merged-state tick (no invariant, no case split):
  cycle 1 never finished in 28:55. This is the cost the
  invariant's pinning and case splits must beat, and
  the reason the pricing is staged with a probe.
- FTQ grouped entries: per-entry tick is seconds; the
  explosion is in entry count, which the inductive
  shape does not have — it starts from ONE symbolic
  state per cell.

## 4. The price

Stage A — invariant + reachable-state gate.
Build ftq_invariant.py (7 clause groups over 113 DUT
fields and 65 reference slots) and test_ftq_inv.py
(6 directed + random sequences x 14 cycles against the
simulator-driven boundary state, the SM gate's shape).
SM's gate caught 2 invariant defects before any step
ran; FTQ's two new clauses (ftq_lag, cursor) should be
expected to need the same iteration — budget 2–4
strengthening rounds, each found by the gate, not the
solver. Effort: the largest single piece of the
program; comparable to SM's invariant + gate plus the
two new clauses. No solver risk in this stage (the
gate is concrete).

Stage B — probe cells (prices Stage C empirically).
check_ind.py analog for FTQ with the SM tractability
fixes built in from the start: COI re-pinning (22
fields), invariant-fixed fields pinned to constants,
case splits. Run exactly 3 probe cells first:
idle@qlen0 (cheapest shape), ins@qlen1, pop@qlen2
with cursor seated. Their per-cell times, times the
grid size below, give Stage C's real price before it
is ruled. Compute: hours at most. This stage also
flushes the ENVELOPE question (executor-dropped paths
under the invariant) at FTQ width.

Stage C — the full step grid.
Cell axes: primary op (8, ruled (c) shape, squash as
the independent flag where it interacts: ins, pop,
inv) x qlen (0–4) x cursor mode (seated / unseated /
parked, pruned by qlen) x status (VALID / INVALID,
only splits the insert gates). After pruning,
200–400 cells. Per-cell cost is the open variable
Stage B measures: bounded below by SM's ~20 s scaled
by payload width (record payloads are 12-wide vs
SM's scalar — a 3–10x factor is the honest planning
range, i.e. 1–3 min/cell), bounded above by the
unpinned merged tick (>29 min) if the pinning fails
to bite. Planning total: 10–100 core-hours, parallel
across whss5's 16 cores (SM's grid ran as independent
per-cell processes), i.e. roughly 1–6 h wall at the
planning range — or a Stage B result that says the
pinning does not bite, in which case Stage C is not
worth ruling and the honest close is the directed
layer plus this pricing.

Negative control included in Stage C's price: the
planted-bug fixture (o3/ftq_broken_cl.py) must go SAT
on the ins+squash cell, as SM's did on alloc@qlen2.

## 5. Recommendation

Rule Stage A + B as one step (invariant, gate, probe
cells, report the measured per-cell cost). Rule Stage
C only with Stage B's numbers in hand. This keeps the
open-ended part of the price — per-cell solver cost at
FTQ width under the invariant — measured before it is
committed, which is what ruling (b) bought.

## Stage A+B results (2026-12-03, ruled as one step)

Step 0 (precondition): FTQ TIR gate at entries=4 PASS
against the current gen_engine (which has moved through
BL-1..BL-4 + R-0/R-1 since Part 2) — extraction and the
concrete differential are intact.

Stage A — invariant + reachable-state gate: DONE.
ftq_invariant.py carries the 8 clause groups as priced
(queue_chain, counts incl. partition, payload, upd,
pending, ftq_lag, cursor, inv_flag; the free chain is
enumerated inside queue_chain/counts, since the
reference has no free order to couple to). The gate
(test_ftq_inv.py, TIR + compiled reference in lockstep,
full concurrency) PASSES: 7 directed + 400 random
sequences x 14 cycles, every clause group at every
boundary. No clause defect was found — the invariant as
priced was right on reachable states at the first full
run. Two builder-form bugs were found and fixed on the
way (neither is a clause defect): the update-list fold
must merge leaves sort-aware (bool leaves and the
Optional bb leaf cannot go through a numeric z3.If),
and the bb_idx leaf arrives in three forms — OptVal in
symbolic fields, plain int / None in concrete TIR
fields — now normalized by one helper.

Base case: the invariant holds at reset (checked by
ftq_check_ind.py before every cell).

Stage B — probe cells (ftq_check_ind.py, one symbolic
cycle from an invariant state, COI re-pinning and
invariant-pinning built in):
- idle @ qlen0: PROVEN (UNSAT), 2,652 s. The tick and
  merge took 168 s; the rest was the dropped-path audit
  and the OBS / INV solver checks over the merged
  entry.
- ins @ qlen1: TIMEOUT — killed at the ~2 h cap
  (1:59 CPU) with no verdict, still in the step phase
  (its 2 issue partials never reached the merge).
- pop @ qlen2, cursor SEATED: TIMEOUT — killed at the
  ~2 h cap (1:59 CPU) with no verdict, still in the
  step phase (22 issue partials; the per-partial tick
  at FTQ width is the cost).
Two checker-seeding lessons from the bring-up: the
reference encoder's assume seed must be exactly the
cell's ref-state split facts (qlen, cursor mode) — the
full invariant as seed made its pruner drop every
path, and no split at all unrolls ftq_ref's loops past
the encoder's block-visit bound.

Stage C price, recomputed from these numbers: the
planning range assumed 1–3 min/cell. The cheapest cell
in the grid (idle on an empty queue) measured 44 min,
and the two non-trivial probes did not finish in
2 h each. At 200–400 cells that is >= 150–300
core-hours under the most charitable assumption (every
cell costs like idle@qlen0), and >= 400–800 core-hours
at the demonstrated ins/pop lower bound — roughly
10–50 h wall on whss5's 16 cores if every cell
finished, which two of three probes did not. The
invariant pinning did NOT bring per-cell cost into the
planned range (a ~25–100x miss). Stage C as designed
is therefore not a routine grid run; it waits for a
new ruling with these numbers in hand, exactly as the
Stage A+B ruling provided.

## Cheap-family probe (2026-12-04) — BLOCKED before any cell

Ruled after Stage B: probe reset@qlen2, squash@qlen2
and adv@qlen2-seated — the control/cursor ops whose
ticks do not write payload or chain — to price a
control-and-cursor family grid (idle + reset + squash
+ adv + preset + inv across qlens).

Extension landed, confined to ftq_check_ind.py:
--op now also accepts reset ({'reset': True}), squash
({'squash': True}, the independent flag with no
primary op) and adv ({'adv': True}); the specs ride
issue_cycle's existing F_RESET / F_SQUASH / F_ADV
element handling, no request payload needed. Concrete
sanity through the same issue/spec path at qlen2
(two concrete inserts, then one op cycle; reference
stepped with the flags byte issue_cycle computed):
- reset: flags = 16 (exactly F_RESET); ref qlen
  2 -> 0; DUT post-tick peek invalid. OK.
- squash: flags = 8 (exactly F_SQUASH); ref qlen
  2 -> 0; DUT post-tick peek invalid. OK.
- adv: flags = 64 (exactly F_ADV); ref cursor
  UNSEATED -> SEATED(1) (mode 1, pos 1); DUT post-tick
  peek = the second entry (bb 5, start 0x2000). OK.

Probe outcome: NO cell verdicts. Every cell dies in
base_case, before the step: ftq_invariant.payload's
_obs_entry raises AttributeError ('BitVecNumRef' has
no attribute 'present') on sm._next_data_upd_idx.
Root cause is a translator presentation change that
landed AFTER Stage B (gen_engine md5 2324e976, the
R-5-era landing; file mtime 2026-12-04 16:38 whss5):
the Stage B artifact presented the field as
List[Optional[int]] (each element carried a #present
companion field), the current artifact presents it as
List[int]. The model source never changed — SM
declares the list [INVALID] * N (plain ints, -1
sentinel) and compares entries with == idx directly;
the new presentation matches the model, the old one
was an inference the R-program has since corrected.
_obs_entry was written against the Optional
presentation (hit = cnt > k and idx.present and
idx.value == i), so the invariant now crashes on any
current field set — and test_ftq_inv.py, the Stage A
gate, crashes identically at its initial boundary.
The directed layer is unaffected (the sanity cycles
above ran through issue_cycle + RefEncoder + run_tick
+ dut_observe today without issue).

Repair routes, for a ruling: (a) re-express the upd
hit for the plain-int presentation in
ftq_invariant._obs_entry — hit = cnt > k and
idx == i, sound because a recorded index is always a
real slot 0..3 and the -1 sentinel never equals one —
then re-run the Stage A gate (it must re-PASS) before
any cell; or (b) shim the presentation inside
ftq_check_ind.py only, which would leave the gate
broken and the invariant file stale — not
recommended. Until (a) is ruled and the gate
re-validated, the family grid cannot be priced from
measurement: the Stage B anchors (idle 2,652 s;
ins/pop > 2 h) stand, and the probe spent no
core-hours on cells (each attempt died in
extraction/base within ~2 min).

## Route (a) repair + cheap-family results (2026-12-04)

Ruled by the user 2026-12-04: repair via route (a),
re-gate, then run the probe. gen_engine md5 at start
2324e976..., at end 63e2aead... - it moved mid-run
(parallel chat); the gate was re-run against the
final md5 (below).

THE REPAIR (ftq_invariant.py only, md5 069c1070...):
- _obs_entry: the upd hit is now cnt > k and
  idx == i over the plain-int index (was cnt > k and
  idx.present and idx.value == i).
- upd clause: a SECOND stale spot, same field, same
  kind - entries below the count now require
  0 <= idx < DEPTH (was idx.present and
  0 <= idx.value < DEPTH); the clause's header
  comment updated to match.
- Audit of every other presentation-sensitive read
  against the current artifact's fields.json: NONE
  other. Verified, not assumed:
  sm._next_data_upd_val is still
  List[Optional[FTQEntry]] (#present companions and
  record leaves present), sm._state_data still
  Optional, _pending_insert / _pending_bac_insert /
  _pending_pop_tid still carry #present companions,
  and every other field the invariant reads is plain
  int/bool as before.

RE-GATE: FTQ INVARIANT GATE PASS - 7 directed + 400
random x 14 cycles, all 8 clause groups at every
boundary - run TWICE: under gen_engine 2324e976...
(before the cells) and again under the final
63e2aead... after the md5 moved; PASS both times.
Base case holds under the repaired formula (also
re-checked under the final md5).

IDLE@QLEN0 RE-PROOF (the Stage B verdict was against
the old formula/artifact): PROVEN (UNSAT), 4,896.5 s.
Phases: issue 1 partial [0.3 s]; tick+merge 173.1 s;
the dropped-path audit + OBS/INV checks took the
remaining ~4,723 s. Stage B's original run was
2,652 s; this run launched four cells in parallel
(Stage B ran three) on the current artifact - the
verdict is re-established on the repaired formula
either way.

CHEAP-FAMILY CELLS (launched in parallel with idle;
2 h cap each):
- reset@qlen2: PROVEN (UNSAT), 800.0 s. Merge
  105.3 s; checks ~695 s. The one genuinely cheap
  cell - its post-state is the empty queue.
- adv@qlen2, cursor seated: SAT, kind OBS, 2,077.0 s.
  Merge 913.1 s; the OBS check returned a mismatching
  observation ~1,164 s later. Not a timeout, and NOT
  fixed here: the checker reports the kind only, no
  witness was extracted. The gate passes on reachable
  states under full concurrency, advances included,
  so the first hypothesis is an invariant state the
  gate never reaches (the step quantifies over ALL
  invariant states) - a strengthening question -
  ahead of a model/reference divergence or a
  cell-seeding artifact. Diagnosis is a separate
  ruling's work; until it lands, the cursor family
  cannot be priced as provable at any cost.
- squash@qlen2: TIMEOUT at the 2 h cap, killed by
  PID; never reached the merge (>2 h in the tick
  phase on 1 issue partial). Squash is NOT cheap:
  the flush capture + clear walk over a symbolic
  queue is tick-walled, the same class as ins/pop,
  despite the empty post-state (reset, which skips
  the capture, merged in 105 s).

FAMILY GRID READ. The control-and-cursor family as
posed (idle + reset + squash + adv + preset + inv x
qlen 0-4, cursor splits x3 for adv/preset) is ~50
cells (5+5+5+5+15+15). Measured per-cell cost:
reset 0.22 h; idle 0.74 h (Stage B) to 1.36 h (this
run); adv 0.58 h to a SAT (blocked on diagnosis, not
cost); squash >2 h, unfinished. inv is unmeasured
(idle-class by shape: it writes no queue state);
preset is unmeasured (adv-class path). If every cell
finished at idle's cost the family would total
~37-68 core-hours - inside Stage C's >=150-300
core-hour envelope. But the grid as posed cannot
complete today: squash is tick-walled like the
structural ops, and adv is SAT-blocked. What is
demonstrably provable now is the {idle, reset} core:
10 cells at ~7-16 core-hours on measured rates, with
inv plausibly joining it (15 cells). Verdict: the
family is cheaper than Stage C where it works, but
the six-op "cheap family" does not exist - it is a
two-op proven core, one SAT-blocked op (adv), one
tick-walled op (squash), and two unmeasured ops
(preset, inv). Pricing a family grid run before the
adv diagnosis would repeat the Stage C mistake.

## adv SAT diagnosis (2026-12-04)

The adv@qlen2 (cursor seated) SAT/OBS was diagnosed
under its own ruling. Verdict: H1 - the invariant
admits a reference state the machine never reaches.
Not a model/reference divergence (H2), not a checker
seeding artifact (H3). Diagnosis only; nothing was
strengthened or fixed.

WITNESS (ftq_check_ind.py gained a witness dump,
diagnosis extension only; cell re-run on the current
artifact, gen_engine md5 287dabc1..., base case
re-verified first: SAT again in 2,032 s). Exactly one
observation mismatches: obs[14] peek_is_branch,
DUT=1 vs REF=-4432426694367269647. The pre-state
satisfies the full invariant under the satisfying
model (all 8 clause groups True, entry cond and
ref_cond True - the H3 check), with qlen=2, cursor
SEATED at position 0; the step advances the cursor
to position 1 and the peeked entry is queue entry 1,
whose reference is_branch slot (st[1*12+4]) is
-4432426694367269647 - a raw 64-bit value, not 0/1.
The DUT's coupled leaf is the bool True, observed
as 1. Every other observation, including all other
peek leaves of the same entry, matches.

ROOT CAUSE. The payload clause couples the entry
bool leaves by truth value only (_entry_eq:
_truth(leaf) == (ref slot != 0)), so a queue entry's
is_branch / bb_present / valid reference slots may
be any nonzero garbage. ftq_ref.c reads slot 8
(bb_present) only as a C condition and never reads
slot 9 (valid), but obs[14] copies slot 4 (is_branch)
RAW: obs[14] = st[pbase + 4] (ftq_ref.c:272). It is
the only raw bool-slot read in the reference, and
obs[14] is the only mismatching observation - the
signature matches exactly.

REACHABILITY EVIDENCE (ftq_adv_reach.py: the concrete
TIR machine + compiled reference in lockstep, 7
directed + 1,200 random + biased qlen2/seated streams,
26,090 boundaries): (a) bool-slot audit - at every
boundary, every queue entry's slots 4/8/9 are in
{0,1}: 0 violations in 26,090 boundaries. This is
structural, not sampled luck: append_entry is the
only writer of entry slots, copying req[4]/req[8]
(both 0/1 on the symbolic and concrete sides) and
setting slot 9 := 1; pop shifts entries wholesale;
init zeroes. (b) The witness's delay-line/cursor
tail combination (qlen 2, pos 0, SEATED, status 1,
pend_pop=1, pend_ins_took=1, pend_inv_applies=1,
flush_pend_valid=1, inv_flag 0) was searched for
directly: NOT FOUND. The census of 215 distinct
reachable tail vectors at qlen==2 & SEATED (2,342
boundaries) contains zero vectors with
pend_inv_applies=1 and flush_pend_valid=1 (a boundary
with flush_pend_valid=1 comes from a squash cycle,
whose delay-line resolution forces pend_inv_applies
=0), and reachable ftq_count / flush_seq stay in
single digits against the witness's
2313652156365242367 / 20567810402701462. Those tail
loosenesses are benign here - ftq_lag equates the
DUT's count/status/flush fields to expressions in
the same slots, so the garbage cancels and obs[0..7]
matched - but the is_branch looseness does not
cancel, because the two sides read it differently
(bool vs raw word).

THE MISSING CLAUSE (stated, NOT applied). In the
payload clause's entry coupling, for each queue
position p (0 <= p < qlen): the reference entry's
bool slots are boolean-valued -
r[p*12 + 4] in {0,1} (is_branch; load-bearing - the
only raw read), and for same-kind hygiene
r[p*12 + 8] in {0,1} (bb_present) and
r[p*12 + 9] in {0,1} (valid). Queue positions only:
slots beyond qlen are never read before an append
overwrites them with 0/1 values. The clause lives in
payload, shared by every cell, so one strengthening
covers the whole grid - the same exposure exists for
any op whose post-step peek lands on an entry (idle
at qlen>0, pop, preset, ins); idle@qlen0 was immune
only because an empty queue has no entries.

COST OF APPLYING (estimate). Formula growth is
trivial (<= 12 Or(==0, ==1) terms). Re-validation:
Stage A gate re-run (test_ftq_inv.py, minutes at
Stage A rates; the audit above shows the clause
holds on reachable states, so the gate should pass
unchanged), base case (seconds), adv@qlen2 cell
re-run ~2,030 s at the measured rate. Total under
one core-hour plus the gate.

ADV STRENGTHENING APPLIED (2026-12-04, ruled by the
user: "Apply the strengthening, re-gate, re-run
adv"). The missing clause above was applied to
ftq_invariant.py exactly as stated, nothing more: in
the payload clause, for each queue position p
(0 <= p < qlen), ref slots r[p*12+4] (is_branch),
r[p*12+8] (bb_present) and r[p*12+9] (valid) are now
required in {0,1}, with a comment recording the
reason (ftq_ref.c reads slot 4 raw; bool slots are
boolean-valued in every reachable state). Positions
>= qlen stay unconstrained. No other clause changed.
ftq_invariant.py md5 after the edit: 068a0454...
(identical staging and whss5).

GEN_ENGINE MOVED THROUGHOUT (parallel chat landing
translator stages): start of this job 3c9503d8..., by
gate completion 99e0131b..., end 57e63183.... Each
verdict below names the md5 its artifact was
extracted under; the base case was re-verified under
each successive md5.

STAGE A GATE: FTQ INVARIANT GATE PASS - 7 directed +
400 random x 14 cycles, all 8 clause groups at every
boundary, the strengthened payload included.
Extracted under gen_engine 3c9503d8... (the md5
current when the gate launched; the move to
99e0131b... landed during or just after the run).
No clause failed; nothing was adjusted.

BASE CASE: invariant (strengthened) holds at reset -
verified under 99e0131b... before the cell launch
and re-verified under the final 57e63183... after
it. PASS both times.

ADV@QLEN2 (cursor seated) RE-RUN: TIMEOUT at the
2 h cap, killed by PID (536889). NOT a verdict.
Phases as logged: base holds; issue 1 partial
[0.3 s]; step 1 entry after merge [877.2 s]; the
dropped-path audit + OBS/INV check phase then ran
past the cap (117:19 CPU at the last check, ~2 h
13 min wall) without returning. Artifact extracted
under gen_engine 99e0131b.... Contrast with the
diagnosis run of the same cell against the WEAK
invariant: SAT/OBS in 2,032 s total (merge 913 s,
checks ~1,119 s). The merge cost is unchanged; the
check phase is what blew up - the strengthened
payload's per-position {0,1} disjunctions ride every
OBS/INV query over the merged entry, and the audit
multiplies those queries. So the estimate in the
previous section ("re-run ~2,030 s, under one
core-hour") was wrong on the check side: the
strengthening is formula-trivial but solver-
expensive in the check phase, at least for this
cell's single merged entry. Whether the OBS check
alone (the part that produced the original SAT) is
cheap and the INV-preservation check is the wall -
or vice versa - was not separated by this run; the
checker logs no per-check split in the audit phase.
That separation, and any re-price of the cursor
family, is the next question if adv is pursued.

PRESERVATION STATUS (stated precisely). The
idle/reset PROVEN verdicts stand as-is: their step
proofs assumed the WEAKER invariant, whose state set
covers the strengthened one's, so preservation of
the weaker invariant from the larger set implies it
from the smaller. The gate shows the new bool-slot
clause holds on reachable states concretely (400
random x 14 cycles, full concurrency). But NO op
has yet been PROVEN to preserve the strengthened
invariant symbolically: the adv cell - which would
have been the first such proof - timed out in the
check phase, so adv's preservation of the new clause
is open, and preservation under the other ops
(ins/pop/bac/preset/inv/squash) remains unproven
until their cells run. The witness class itself is
closed by construction (the gate + the reachability
audit + the clause's form); what is missing is the
per-op inductive preservation proof at this cost.

ADV CHECK-PHASE SPLIT (2026-12-05, ruled by the user:
"Instrument the check phase, re-run adv").
ftq_check_ind.py's check phase now times every solver
query and flushes each result as it completes -
per-path audit lines (index, origin, result, time)
plus an audit total / slowest-path summary, per-entry
OBS and INV lines, and a closing split line (audit /
OBS / INV totals + query count). Timers only; no
verdict logic changed. ftq_check_ind.py md5 after the
edit: 99c0f10c... (identical staging and whss5).

SANITY (instrumentation must not move verdicts).
Base case: PASS (gen_engine 57e63183...). reset@qlen2
re-run: CELL PROVEN (UNSAT), 594.0 s total - the same
verdict as pre-instrumentation (800 s; the difference
is machine variance / contention, not the timers).
Its split, the first ever measured: issue 0.3 s;
tick+merge 100.0 s; audit 0 dropped paths, 0.0 s;
OBS 4.0 s; INV 490.0 s; 2 solver queries; check total
494.0 s. For reset the INV check is 99% of check cost
and the audit is empty.

ADV@QLEN2 (cursor seated) RE-RUN: TIMEOUT at the 2 h
cap, killed by PID (1804963). NOT a verdict. Artifact
extracted under gen_engine 09dd57f5... (it had moved
from 57e63183... since the sanity run; the cell's own
base case re-verified the strengthened invariant
under 09dd57f5... before the step, and gen_engine
was still 09dd57f5... at the kill). Phases: base
holds; issue 1 partial [0.3 s]; step 1 entry after
merge [898.6 s]; the check phase then ran the full
7,200 s cap with ZERO completed checks - no audit
line, no OBS line, no split line in the log.

WHICH CHECK IS THE WALL: THE OBS CHECK. The audit is
empty for this cell (0 dropped paths - the diagnosis
run's log went from the step line straight to the
OBS witness dump, and this run flushed no audit line
in 7,200 s), so the check phase entered the OBS
query for the single merged entry and never returned;
the INV check never started. Mechanism: under the
WEAK invariant this same OBS query was SAT - the
solver stopped at the first model (the garbage
is_branch witness) after ~1,130 s of check time
(diagnosis run: 2,032 s total, 902 s merge). The
strengthening deletes exactly that witness class,
converting the query into a full UNSAT proof over
the merged entry, with the payload clause's
per-position {0,1} disjunctions multiplying the case
space the solver must close out. Measured: OBS-UNSAT
> 7,200 s and unfinished, i.e. > 6x the weak-invariant
OBS-SAT time with no bound in sight. The INV cost
for adv under the strengthened invariant remains
UNMEASURED - it was never reached (reset's INV was
490 s against a 4 s OBS, so INV cannot be assumed
cheap once OBS falls).

RE-PRICED READ + ATTACK CANDIDATES (stated, NOT
applied - a further ruling owns any of them):
(1) Per-observation OBS split: the OBS query is one
Or over all 19 observation mismatches; splitting it
into 19 per-observation UNSAT queries isolates the
expensive term (almost surely peek_is_branch, the
one whose witness class was deleted) and lets the
rest close fast. Small checker change (loop
restructure inside the instrumented block); adv
re-run plausibly minutes to ~1 h; if one observation
is still hard it is named exactly.
(2) Check-time case split on the strengthened
disjunctions: keep the single ~900 s merge, then run
the OBS query per assignment of the few bool slots
the peek path reads (2-8 sub-queries at qlen2), each
free of disjunctions. Cost: one merge + 2^k x
per-case OBS.
(3) Clause-slicing the INV check by COI write-set:
still the named attack for INV, but it is now SECOND
in line - INV is not adv's wall, OBS is; any adv
attack must budget an INV measurement after OBS
falls.
(4) The audit needs no attack for this cell (0
paths); whether other cells drop paths at qlen > 0
is unmeasured.
IMPLICATION FOR THE FAMILY: every cell whose weak-
invariant OBS would have closed on the deleted
garbage-bool witness - the peek-reading cells
(adv, preset, pop, idle at qlen >= 1, per the
diagnosis section) - now faces an OBS-UNSAT of the
same character. Until candidate (1) or (2) lands and
is measured on adv, price each such cell as merge
~900 s + OBS-UNSAT (lower bound > 7,200 s) + INV
(unmeasured): NOT priceable as a grid. Cells whose
post-step peek reads no raw entry slot (reset: OBS
4 s) are unaffected. adv's preservation of the
strengthened clause remains open - this run did not
even reach the INV check that would prove it.

OBS PER-OBSERVATION SPLIT (2026-12-06, ruled by the
user: "Split OBS per-observation, re-run adv").
ftq_check_ind.py's OBS check is restructured: the
merged post-step entry is built ONCE (merge cost
paid once, as before), then each of the 19
observations gets its own solver query - invariant +
step facts + that observation's mismatch - timed and
flushed individually. The claim is unchanged: OBS
passes iff all 19 queries are UNSAT, which is
exactly the monolithic UNSAT. Query order is natural
except obs[14] peek_is_branch, moved LAST so a
timeout on it still yields the other 18 verdicts;
the first SAT stops the cell and names the
observation in the verdict kind. ftq_check_ind.py
md5 after the edit: 46c64b26... (identical staging
and whss5). gen_engine.py was 1327135d... at the
reset launch, at the adv launch, and at the adv
kill - it did not move during this program; both
cells' base cases verified the strengthened
invariant under it.

SANITY (the split must not move verdicts).
reset@qlen2: CELL PROVEN (UNSAT), 752.7 s total -
the same verdict as the monolithic checker (594 s
instrumented run; variance). Phases: merge 178.3 s;
split OBS 29.5 s over 19 queries (all UNSAT; the 8
state observations 1.6-8.0 s each, the 11 peek /
bb_cover observations 0.0-0.1 s each - reset's
post-step peek reads no entry); INV 544.9 s; 20
queries; check total 574.4 s. The split OBS total
is ~7x the monolithic 4.0 s - per-query re-assertion
overhead - same order, and irrelevant next to INV.
The split is verdict-faithful.

ADV@QLEN2 (cursor seated) RE-RUN: TIMEOUT at the
2 h total cap, killed by PID (2574470, confirmed
dead; the killer was pre-armed at launch for
7,140 s). NOT a verdict - but the split converted
the previous run's zero-information timeout into a
per-observation map. Phases: base holds; issue 1
partial [0.4 s]; step 1 entry after merge
[1,139.2 s] (prior run 898.6 s; contention /
variance); audit 0 dropped paths (no audit lines,
as before). OBS, in run order:
  obs[0]  size             UNSAT    240.8 s
  obs[1]  is_empty         UNSAT    167.6 s
  obs[2]  is_full          UNSAT    146.4 s
  obs[3]  is_ready         UNSAT     86.8 s
  obs[4]  is_head_ready    UNSAT    120.8 s
  obs[5]  num_free_entries UNSAT    159.6 s
  obs[6]  sq_flush_bits    UNSAT    159.2 s
  obs[7]  sq_flush_seq     UNSAT    157.9 s
  obs[8]  bb_cover         RUNNING at the cap:
                           >= ~3,520 s, no verdict
  obs[9..13, 15..18] peek_*  never started
  obs[14] peek_is_branch     never started
  INV                        never started
OBS partial total (8 of 19): 1,239.1 s. The cap hit
DURING obs[8] bb_cover (bb_idx_covering_pc at the
probe PC): it started at ~2,380 s elapsed and had
run ~3,520 s when the kill fired at 7,140 s.

WHAT THE SPLIT BOUGHT - AND WHAT IT REFUTED. The
wall moved and the hypothesis broke: peek_is_branch
was NOT measured at all (it never ran), and the
presumption that it was the expensive term is now
unsupported - the first hard term in run order is
bb_cover, at > 3,520 s and unfinished, already
> 2.8x the eight closed observations combined. The
monolithic OBS-UNSAT (> 7,200 s) is consistent with
ONE hard term of this size inside the Or, not with
19 uniformly hard ones: eight observations now have
exact UNSAT prices (87-241 s each - expensive in
absolute terms, ~40-60x reset's per-observation
cost, but closed). bb_cover's cone is the natural
suspect for the difference: bb_idx_covering_pc
walks every queue entry comparing the probe PC
against per-entry start/end ranges and selects the
covering entry's bb index - it reads the payload
PC ranges of ALL entries at qlen2, where the eight
closed observations read counts, flags, and flush
state only. Whether bb_cover is UNSAT-expensive or
hiding a second SAT witness class is UNKNOWN - the
query never returned. adv's INV cost under the
strengthened invariant remains UNMEASURED for the
third consecutive run.

RE-PRICED READ (stated, NOT applied - a further
ruling owns any of these):
(1) bb_cover is now the named front of the OBS
problem for adv. The next attack, if any, should be
aimed at it alone: e.g. a check-time case split on
WHICH entry covers the probe (qlen+1 sub-queries:
entry p covers / none covers), each fixing the
selection the covering walk makes; or COI-slicing
the bb_cover query to the PC-range fields. Until
one is measured, bb_cover prices as > 3,520 s with
no bound.
(2) The peek observations (obs[9..18], incl.
peek_is_branch) are UNPRICED for adv - the
strengthening-era assumption that peek_is_branch is
the hard term should be retired until measured. On
reset they are all ~0.1 s, but reset's peek is
empty; no peek-reading cell has priced them yet.
(3) adv cell lower bound with the split now stands
at: merge ~0.9-1.15k s + OBS >= 4,760 s (1,239
closed + > 3,520 open, 11 queries unpriced) + INV
(unmeasured) - still NOT priceable as proven, but
the unknown is now localized to bb_cover + the peek
block + INV, not "OBS" as a whole.
(4) Family implication: preset and pop also advance
or move the peek over a seated queue and read
bb_cover the same way, and idle at qlen >= 1 keeps
the same covering walk - every peek-reading cell
should be presumed to carry a bb_cover term of
this character until one is measured. The eight
state observations (~90-240 s each at qlen2) are
the floor price of ANY qlen >= 1 cell's OBS under
the strengthened invariant, split or not.
adv's preservation of the strengthened clause
remains open: three runs, three different walls
(monolithic OBS-SAT witness; monolithic OBS-UNSAT;
bb_cover), and the INV check has still never been
reached for this cell.

--------------------------------------------------
BB_COVER CASE SPLIT (2026-12-06, ruled and landed)

The attack from the OBS-split section's item (1),
first half: obs[8] bb_cover in ftq_check_ind.py is
no longer one query. It is a case split over which
entry the reference's covering scan selects, and it
runs FIRST in each entry's check order (before the
other 18 observations), so it gets the full
remaining cap. ftq_ref.c's scan (ftq_ref_step,
Observations) walks the queue in position order and
takes the FIRST entry with start_pc <= probe_pc <
end_pc (signed int64 comparisons), breaking there;
obs[8] is that entry's bb_val when its bb is
present, else -1, and -1 when nothing covers. The
cases, stated over the POST-step ref state (the
state the observations are computed from; position
p is the same entry on both sides by the queue
coupling):
  case entry<p> (0 <= p < 4): post qlen > p, entry p
    covers, and no entry at position < p covers -
    i.e. the scan selects position p;
  case none: no in-queue entry covers.
Post qlen <= 4 (counts clause), so exactly one case
holds of any post-step ref state: the qlen+1
sub-queries partition the state space and together
are exactly the monolithic bb_cover query, but each
fixes the selection. Each sub-query asserts the
invariant + step facts + its case condition + the
bb_cover mismatch, is timed and flushed
individually, and the first SAT stops the cell and
names its case. No COI slicing or other
restructuring in this run - the case split is the
only change, so its effect is measurable.
ftq_check_ind.py md5 c299b225... (identical staging
<-> whss5); ftq_invariant.py unchanged at
068a0454....

SANITY: reset@qlen2 reproduced CELL PROVEN (UNSAT),
494.3 s total (check split: audit 0.0 s / OBS
16.5 s / INV 378.1 s, 24 queries). Its bb_cover
sub-queries: entry0/entry1/entry2/entry3/none all
UNSAT at 0.0 s each (post-qlen 0 - the case
conditions collapse trivially; the monolithic query
was ~0 s here too). The split does not change
reset's verdict; adv proceeded.

ADV@QLEN2 SEATED: TIMEOUT at the 2 h total cap
(pre-armed killer at 7,140 s; python PID 2814538
confirmed dead). gen_engine md5 1327135d... at
launch, at the sanity run, and at the kill - it did
not move during this program; the base case
verified the strengthened invariant under it before
the step. Phases: base holds; issue 1 partial
[0.2 s]; step merge 843.4 s (last run: 1,139 s -
variance); audit 0 dropped paths. Then:

  bb_cover case entry0: RUNNING AT CAP -
    >= 6,296 s (7,140 - 843.4), no verdict.
  bb_cover cases entry1/entry2/entry3/none:
    never started.
  the other 18 observations: never started (bb_cover
    runs first by design this run).
  INV: never started - adv's INV cost under the
    strengthened invariant is now unmeasured for
    the FOURTH consecutive run.

RE-PRICED READ:
(1) The case split did NOT crack bb_cover. Its
first case alone - "the scan selects queue
position 0", the simplest selection at qlen2 -
consumed the entire post-merge cap, > 6,296 s,
against the monolithic query's > 3,520 s observed
lower bound last run. Zero of the five cases
closed. Fixing the reference-side selection does
not collapse the query's difficulty.
(2) A structural read (stated as a read, not a
measurement): the case conditions are stated over
the REFERENCE state and simplify only the
reference side's selection. The DUT side of the
mismatch term still computes bb_idx_covering_pc
through the model's own covering walk over its SM
slot chain, coupled to the ref order only through
the invariant - the case split never touches that
cone. If the cost lives in proving the two walks
agree, the split was aimed at the wrong side's
walk.
(3) Whether bb_cover hides a second SAT witness
class in case entry0 remains UNKNOWN: the sub-query
never returned, so neither an UNSAT proof nor a
witness exists for it. (A hard-to-find witness is
not excluded by non-return - the weak-invariant
OBS SAT took ~1,130 s to surface its witness.)
(4) What remains unpriced in adv: bb_cover cases
entry1/entry2/entry3/none; the peek block (obs[9..
18] incl. peek_is_branch - still never measured
for a peek-reading cell); INV. Priced from the
prior run and unchanged: merge ~0.85-1.15k s, the
8 state observations 87-241 s each at qlen2.
(5) Family: preset, pop and idle at qlen >= 1 all
read bb_cover the same way and must still be
presumed to carry a term of this character - now
under BOTH formulations (monolithic > 3,520 s;
case-entry0 > 6,296 s). bb_cover has no closed
bound at qlen2 under either. The one named attack
not yet tried is COI-slicing the bb_cover query to
the PC-range fields - and per (2), a useful slice
would have to cut the DUT-side walk's cone, not
just the reference's. Until one lands and is
measured, no peek-reading cell is priceable as
proven; the proven core {idle@qlen0, reset} stands,
with reset re-verified under this run's checker.
Four runs at adv, four walls: OBS-SAT witness;
monolithic OBS-UNSAT; bb_cover monolithic;
bb_cover case entry0.

BB_COVER COI SLICE (2026-12-06, ruled and landed;
the slice is ABORTED on its own soundness guard - no
sliced verdict exists for adv, and none was taken)

The ruled attack: slice the bb_cover QUERY to the
cone the mismatch term depends on. Landed in
ftq_check_ind.py (the step pass factored out so a
second, sliced pass can run from a sliced seed):
(1) static cone from coi summaries - ret_deps of
bb_idx_covering_pc (19 seed fields: the SM chain
head/count, the data update list, _state_data, the
pending get buffers), closed over the step's drivers
(tick blocks, the cell op's issue method, any
observe read that writes - none do). Cone: 82 of
the 91 in-cone fields, for adv and reset alike -
the tick folds every pending buffer into the
post-step update list, so the honest one-step cone
is wide. (2) Sliced invariant: per clause group,
keep a conjunct whole iff one of its atoms touches
the cone - kept 115 of 149: queue_chain 18/18,
counts 38/38, payload 44/44, upd 11/11 (the walk's
whole structural core stays), pending 0/16 (those
conjuncts are constant-true under the boundary
pinning - they were never load-bearing in the
query), ftq_lag 2/16, cursor 1/4, inv_flag 1/2.
Ref cone: the 17 slots the C covering computation
reads (qlen + start/end/bb_val/bb_present per
position). (3) The sliced pass re-runs issue/tick/
observe from the sliced seed (adv: 1 entry, merge
936.8 s, 0 dropped paths - same shape as the main
pass), then the mandatory TERM-ATOM AUDIT walks the
built bb_cover terms' ASTs and requires every field
atom to lie in the cone.

THE AUDIT FAILED on the adv-shaped state, and per
the ruling the sliced query was aborted - the cone
was NOT widened and no verdict was taken from the
slice. The terms mention 79 atoms; 50 lie outside
the cone, on BOTH sides:
- DUT (2 fields): sm._next_peek_head and
  sm._next_peek_parked. The built covering term
  reads the peek cursor fields (its control flow
  consults them); coi's summary for the covering
  method does not carry them into ret_deps - a
  nameable gap in the static cone, exactly the
  failure mode the audit exists to catch.
- REF (48 of 65 slots; with the 17 in-cone slots
  the encoded term mentions ALL 65): this is the
  encoder's cone, not the C semantics'. A probe of
  one ref step (adv flags, splits seed) shows the
  mechanism: the encoder forks > 1,019 paths for
  the step, EVERY path condition mentions all 65
  slots, and on the paths where obs[8] is not a
  constant its value is a load whose expression
  chains through the may-alias store history
  (~54 slots: every entry column, plus the flush/
  delay-line slots whose stores may alias the
  load's address). The merged ref term is an
  If-chain over those path conditions, so its atom
  set is the whole ref state - the reference side
  of the term cannot be sliced at the level the
  invariant is written, whatever the DUT side
  does.

CONTROLS. (b) The planted-mismatch control FAILED
at the audit stage: it never reached the planted
query, because the audit fires first. The slice
therefore has no soundness positive on an
adv-shaped state - neither a proof nor a planted
counterexample. (a) reset@qlen2 with the slice in
place reproduced CELL PROVEN (1,288.8 s): at
reset the bb terms are constants (post-step queue
empty; the audit found 0 atoms), the sliced query
closed UNSAT in 0.0 s and decided obs[8] for the
cell; the rest of the cell is unchanged (OBS
14.2 s total, INV 1,065.9 s - the slow end of
reset's INV range, on a shared machine). The
shipped checker is fail-safe throughout: audit
failure or a spurious-witness slice SAT falls
back to the case-split check, and a slice SAT is
believed only when its witness satisfies the FULL
invariant. gen_engine md5 c3afd321... at the start
and end of this program (it had moved from
1327135d... since the case-split run; the base
case was re-verified under c3afd321... in every
run). ftq_invariant.py untouched (068a0454...).

THE ADV RUN WAS NOT RUN. The controls did not
both pass, and the ruled experiment - the sliced
bb_cover query on adv - is precisely what the
audit aborted; an adv run would only re-run the
case-split fallback into the known > 6,296 s
wall.

RE-PRICED READ. (1) The slice machinery works and
is cheap where the terms are honest (reset), but
for bb_cover on a non-empty queue the slicing
premise fails at the term level: the bottleneck
was never only the asserted invariant's size -
the TERM itself, as encoded on the ref side,
mentions everything. Dropping 34 conjuncts was
never given the chance to matter. (2) What a
repaired attack would have to fix first, in
order: the ref term's breadth (the encoder's
path explosion and may-alias load chains - e.g.
a per-path or otherwise restructured ref obs
encoding for obs[8], a much bigger change than
any checker-side slice); the coi summary gap for
the two peek fields (small, but a widened cone
must be justified field by field, not patched
from the audit's output - that would be fitting
the cone to one term instance). (3) Unpriced in
adv, unchanged: bb_cover (no closed bound under
monolithic, case-split, or - now - slice
formulations), the peek block, INV. Five runs at
adv, five walls: OBS-SAT witness; monolithic
OBS-UNSAT; bb_cover monolithic; bb_cover case
entry0; the COI slice's audit. The proven core
{idle@qlen0, reset} stands, reset re-verified
under this run's checker.

## DEDICATED REF BB_COVER TERM (2026-12-06, ruled)

Ruled repair, in the order the COI-slice post-mortem
prescribed: (1) a dedicated reference bb_cover term
built directly over the ref state, replacing the
encoder's obs[8] in the bb_cover query only; (2) the
coi peek-field gap closed in the summarizer's
mechanism. Then controls, then adv. Confinement held:
ftq_bb_cover.py (new), coi.py, ftq_check_ind.py only;
ftq_invariant.py untouched (068a0454...);
c_encode.py, ftq_ref.c, gen_engine.py, the model
untouched. gen_engine md5 3bcb8ec1... at the start
of this program, c82f0f36... at the reset control,
the adv launch, and the end (the base case was
re-verified under c82f0f36... in both runs).

THE DEDICATED TERM (equiv/ftq_bb_cover.py, md5
e0b4fe83...). ref_bb_cover(rstate, probe) builds
ftq_ref.c's obs[8] scan directly over the post-step
ref slot terms: a nested-If walk over positions
3 -> 0; per position it reads only start_pc (+1),
end_pc (+2), bb_val (+7), bb_present (+8), plus
qlen (slot 48) - 17 slots in all (the same set the
slice always called _REF_BB_SLOTS). Covers is
qlen > p AND start <= probe < end (z3 BitVec <= is
signed, matching C int64_t); the first covering
position in queue order wins; its value is bb_val
when bb_present != 0, else -1; a covering entry
with an absent bb still breaks the scan (no
fall-through to a later covering entry); -1 when
nothing covers; positions >= qlen never selected.
The post-step slot terms still come from the
encoder's step; what changed is that the observation
FUNCTION is no longer encoder-evaluated through its
> 1,019 forked paths and may-alias store history.

DIFFERENTIAL VALIDATION - PASS, before any cell:
dedicated term == encoder obs[8] term == compiled
C reference obs[8] on 4,871 concrete checks, zero
disagreements (~148 s wall): 435 hand-built
(state, probe) pairs (qlen 0-4 x entry shifts;
overlapping ranges; an empty range start == end; a
bb-absent entry spanning negative PCs; INT64_MIN /
INT64_MAX entries and probes; boundary probes at
start-1 / start / start+1 / end-1 / end / end+1);
2,600 random-walk steps (10 seeds x 260 cycles,
full-concurrency random ops, the encoder's
post-state checked == the compiled C post-state at
every step; 77 adv-shaped steps - adv flag with
post-state qlen 2 and cursor SEATED); 1,836
multi-probe pairs over sampled post-states.

THE COI GAP - DIAGNOSIS. The covering method's own
summary was never wrong: bb_idx_covering_pc's TIR
body and its callees (SM count / head /
get_by_index / next_ptr) mention neither peek
field. The dependence enters through PATH
CONDITIONS, a dependence class the summarizer did
not represent at all (its summaries carried value
dependence only: ret_deps, write_deps). Two
carriers, both measured on an adv-shaped sliced
entry (diagnostic run, pre-fix cones):
(i) the sliced SEED itself - the cursor clause's
seated conjunct (cursor[3]) is kept whole because
it touches cone chain fields, and it mentions
sm._next_peek_head, sm._next_peek_parked, r_49,
r_50; kept payload conjuncts likewise mention
every leaf of the coupled entries, and kept
ftq_lag / inv_flag conjuncts mention r_52, r_55,
r_56, r_60, r_64. The seed condition is embedded
into every built term by the checker's path
merging: the merged entry's cond and its d8 term
carry the SAME 70 atoms, including both peek
fields and 41 ref slots outside the old 17-slot
ref cone.
(ii) the tick's own fork conditions - SM
_compute_next's peek-advance step (5b) and its
pop-reseat branch on the peek cursor; those branch
tests ride into the built terms through the same
merging (c_tick path conditions).
Atom census of that entry, against the pre-fix
cones (82 fields / 17 ref slots): d8 (DUT) 75
atoms pre-merge, 70 merged - outside: the 2 peek
fields + 41 ref slots; encoder r8: 65 atoms (ALL
65 ref slots) - 48 outside; dedicated term: 17
atoms, 0 outside even the pre-fix cone.

THE FIX (coi.py md5 0d126a60... -> b070a693...;
ftq_check_ind.py 4cdc1725... -> 44a29fdc...).
coi gained a third summary, cond_deps: for every
function, the field atoms its execution's FORK
decisions may depend on - its own if tests plus,
per call site, the callee's cond atoms with
parameter atoms substituted by the actual argument
deps. It is the dependence path merging creates,
stated once, for every function - not a field list
for this method. field_closure deliberately does
NOT absorb cond_deps (its question is value
influence across a boundary, where a branch on an
outside field matters only if it guards a write
to a closure field - already in write_deps);
verified unchanged: closure 94 fields, outside 22,
identical list. In the checker, _bb_cone's joint
fixpoint gained the matching cond rule (absorb the
cond fields of all pipeline drivers: tick blocks,
the op's issue method, all CALLED_IFCS methods):
cone 82 -> 88 fields, now including all four peek
fields (cond[helper:sm._compute_next] names
_next_peek_head / _next_peek_parked directly).
And _sliced_inv now widens the cones to a fixpoint
with its own conjunct selection (each round adds
the selected formula's atoms and re-selects;
selection is monotone), so the cones describe the
sliced seed's atoms exactly: post-fix cones 90
fields / 60 ref slots; kept conjuncts -
queue_chain 18/18, counts 38/38, payload 44/44,
upd 11/11, pending 0/16 (constant-true under
boundary pinning, as before), ftq_lag 11/16 (was
2/16), cursor 4/4 (was 1/4), inv_flag 2/2 (was
1/2). The sliced invariant is thereby much closer
to the full invariant - the honest price of making
the cone account for the seed's own atoms.
POST-FIX AUDIT: on the adv sliced entry, the
bb_cover terms (DUT term + dedicated term) mention
76 atoms, 0 outside the widened cones - measured
twice, in the planted-control harness and in the
shipped adv run's own slice pass. The slice is
sound now, and the shipped checker uses it the
same fail-safe way as before (a slice SAT counts
only when its witness satisfies the full
invariant).

CONTROLS - BOTH PASS.
(a) reset@qlen2, shipped checker, default mode:
CELL PROVEN, 854.0 s. The slice decided obs[8]
(audit 16 atoms, clean; sliced query UNSAT 0.0 s);
OBS total 15.8 s; INV 623.4 s.
(b) planted mismatch, against the sliced form:
the audit passed first (above), then the bb_cover
query with the dedicated term perturbed (+1)
returned SAT in 164.5 s, as required (sliced tick
1,000.8 s; whole harness 1,322.5 s).
Regression: ftq_check_seq.py - all 7 directed
sequences EQUIVALENT. The Stage A gate is
untouched by construction (coi.py is not among its
inputs) and was not re-run.

ADV@QLEN2, CURSOR SEATED - TIMEOUT AT THE 2 H
CAP, NO VERDICT. Run with --bb-audit-only (the
slice pass runs for its audit; the main pass
decides obs[8] with the dedicated term under the
FULL invariant): base case holds; slice pass tick
915.7 s, audit passed in-run (76 atoms, all in
cone); main pass issue done at 1,066.1 s elapsed,
merge at 2,050.3 s (tick ~984 s). The check phase
then consumed the remaining ~5,150 s to the cap
(killed by PID at 7,200 s) without printing a
verdict line. The first check in the entry's order
is the bb_cover dedicated-term query; the envelope
audit was empty (0 dropped paths) in every prior
adv run and is not separately timed ahead of the
first check, so the time is attributed to the
bb_cover query itself, with that caveat. The other
18 observations were not reached; adv's INV cost
under the strengthened invariant is unmeasured for
the fifth consecutive run.

RE-PRICED READ. (1) What the dedicated term
bought: the reference side's breadth is eliminated
as a factor - 17 atoms against the encoder term's
65, differentially validated, and the COI slice is
repaired end to end (sound audit, planted control,
reset proving through it). The coi mechanism gap
is closed generally: path-condition dependence is
now a summarizer concept, not a patch. (2) What
it did not buy: the full-assertion bb_cover query
still does not close. With the ref term minimal,
the remaining cost is the agreement proof itself -
the DUT computes bb_cover by walking its SM slot
chain under the tick's fork conditions, and the
solver must show that walk agrees with the
reference scan over every state the full invariant
admits, on the merged entry. The case-split
post-mortem's structural read - the split fixed
only the reference's selection - is now the
standing explanation, with both ref-side
formulations exhausted (selection split, minimal
term). (3) The sliced query is the one untested
lever this program deliberately did not pull on
adv (audit-only mode): the audit passes and the
planted control passed against the sliced form,
so a sliced-assertion adv run is now well-posed -
but note the widened slice keeps 128 of 149
conjuncts, so its discount over the full invariant
is far smaller than the original slice promised.
(4) Family: preset, pop, and idle@qlen >= 1
inherit the dedicated term and the repaired slice
unchanged - their ref obs[8] is the 17-slot walk
and their slice audits should pass the same way -
but their merges, their full-assertion bb_cover
queries, and their INVs face the same
agreement-proof wall; nothing in this program
reprices them downward. (5) Still unpriced in
adv: bb_cover (no closed bound under monolithic,
case-split, sliced-audit, or dedicated-term
formulations), the peek block obs[9..18] for a
peek-reading cell, INV. Six runs at adv, six
walls. The proven core {idle@qlen0, reset@qlen2}
stands; reset re-proven under this program's
checker and gen_engine c82f0f36....

## ADV SLICED-ASSERTION RUN (2026-12-06, ruled)

The last untested lever from the dedicated-term
program, pulled: adv@qlen2, cursor seated, shipped
checker (44a29fdc...) in DEFAULT mode - obs[8]
decided by the sliced-assertion query in the slice
pass, not audit-only. No code changes (confinement
held; the only write is this section).
ftq_invariant.py verified 068a0454...; gen_engine
c1802f77... at start AND end (the interface-only
census change does not affect extraction: FTQ
still extracts at 113 fields / 19 interfaces,
test_ftq_tir.py PASS under this md5 - verified by
the parent before the run, base re-verified
in-run below).

CONTROL: reset@qlen2 was already run in exactly
this mode (shipped checker, default mode) in the
previous program - CELL PROVEN, 854.0 s, the
slice deciding obs[8] (audit 16 atoms clean;
sliced query UNSAT 0.0 s), OBS 15.8 s, INV
623.4 s. Cited, not re-run, per the brief.

RUN ACCOUNTING (whss5, PID 3150839, launched
11:55:24 CST, killed by PID at the 2 h cap,
7,218 s elapsed, confirmed dead; full log
/tmp/ftq_adv_sliced.log): base case holds
(invariant holds at reset, under c1802f77...).
Slice pass: cone 90 fields (seed 19) / 60 ref
slots; kept conjuncts queue_chain 18/18, counts
38/38, payload 44/44, upd 11/11, pending 0/16,
ftq_lag 11/16, cursor 4/4, inv_flag 2/2 (128 of
149, as shipped). Slice issue 3.7 s; slice step
merge 955.7 s (audit-only run: 915.7 s); 0
dropped paths in the sliced pass. TERM-ATOM
AUDIT PASSED IN-RUN: bb_cover terms mention 76
atoms, all in cone, 0 don't-care - the stop
condition did not trigger and no fallback was
entered.

THE SLICED QUERY: started at 1,121.4 s elapsed;
ran ~6,097 s to the kill WITHOUT A VERDICT.
Headline comparison (all no-verdict lower bounds
on a bb_cover decision at qlen2, cursor seated):
monolithic (encoder term, full invariant)
> 3,520 s of check time; case-split entry0
> 6,296 s; dedicated term under the full
invariant ~5,150 s; sliced assertions + dedicated
term > 6,097 s. The bounds come from runs with
different caps and are not a strict ranking, but
the sliced formulation is observably no faster
than any prior one: weakening the asserted
invariant from 149 to 128 conjuncts did not move
the query. The main pass never started (the
checker proceeds only after the slice query
returns); the other 18 observations were not
run; adv's INV cost under the strengthened
invariant is unmeasured for the SIXTH
consecutive run. CELL: TIMEOUT at the 2 h cap,
killed inside the sliced bb_cover query.

HOUSEKEEPING: at launch, an orphaned adv
process from the case-split era was found on
whss5 (PID 2814541, started 03:41 CST, 8:14
CPU-hours burned, running the pre-dedicated-term
checker; adjacent PID to that run's reported
kill, 2814538 - evidently a duplicate launch
whose twin was killed and reported while this
one survived unmonitored). Killed by PID in
this run's first minute; the ruled run's first
~50 s (extraction, base) shared the machine
with it, immaterial to every number above. No
cell processes remain.

CLOSING RE-PRICE. The checker-side attack line
on adv is EXHAUSTED. Six formulations of the
bb_cover query - monolithic, per-observation
split, case split on the covering entry, COI
slice (aborted on its own audit), dedicated ref
term under full assertions, dedicated term under
sliced assertions - and not one has ever
returned a verdict on an adv-shaped state; the
planted-mismatch control proves the machinery
CAN decide this query family when a witness
exists (sliced SAT in 164.5 s), so the open
question remains only whether the strengthened
query is a hard UNSAT or hides a hard-to-find
witness. The standing explanation is unchanged
and now formulation-independent: the cost is the
agreement proof itself, the DUT's SM-chain walk
under the tick's fork conditions against the
reference scan, over the invariant's state space.
What remains is not another query formulation:
(a) INVARIANT-SIDE - split the cell by
invariant-state cases, or carry the walk
agreement as a lemma clause in the invariant
itself, proven at the chain-mutating steps
(ins/pop) so adv inherits it; a research step,
not a run, and ins/pop are themselves
tick-walled, so the lemma's own cells are not
priced cheap either. (b) SOLVER-SIDE - a second
solver behind the SMT-LIB interface (Q5's
Bitwuzla alternate, never built), a parallel
portfolio, or tactic tuning for this term shape;
unbuilt and unpriced, speculative. (c) CLOSE
the cursor family at the directed + gate level:
adv's behavior is covered concretely by the
directed layer (7 sequences EQUIVALENT), the
reference differential (2,000 random x 14
cycles, full concurrency) and the invariant
gate (400 random x 14 cycles, all 8 clause
groups at every boundary); the inductive adv
cell stays open as a documented limitation,
like the ins/pop tick wall. Recommendation:
(c) - stop spending 2 h runs on adv; if the
inductive cursor-family proof is ever resumed,
enter through (a), not through a seventh query
formulation. The proven core {idle@qlen0,
reset@qlen2} stands. Stage C (>= 150-300
core-hours) still needs a new ruling with Stage
B's numbers; this run does not change that
price.

## CURSOR FAMILY CLOSED AT DIRECTED + GATE LEVEL (2026-12-07, RULED)

Disposition (c) is ruled. The cursor family (adv;
by inheritance the bb_cover-exposed cells preset,
pop, idle at qlen >= 1) is closed at the level
where it is fully covered concretely: the directed
layer (7 sequences EQUIVALENT under full
concurrency), the reference differential (2,000
random x 14 cycles), and the invariant
reachable-state gate (400 random x 14 cycles, all
8 clause groups, strengthened payload included).
The inductive adv cell stays open as a documented
limitation: six query formulations returned no
verdict, the blocker is the walk-agreement proof
over the full invariant state, and no concrete
check in the program disagrees - this is a proof-
cost limitation, not a suspected divergence.
Proven step cells: idle@qlen0, reset@qlen2 (proved
from the weaker invariant's larger state set, so
they cover the strengthened invariant's). No
further runs on adv. Resume entry, if ever: the
invariant-side lemma route (walk-agreement carried
as a clause proven at the chain-mutating steps) -
not a seventh query formulation; the solver-side
route (Bitwuzla / portfolio / tactics) stays
unbuilt and unruled. Stage C remains unruled; the
grid as originally designed cannot complete
(ins/pop/squash tick-walled, cursor family closed
at gate level), so any future Stage C ruling would
be for a reduced grid over the provable cells.
run_m5.sh is unchanged by this closure: its header
already scopes the unbounded invariant out of the
run; its legs are the gates, the directed family,
and the bounded symbolic layer.
