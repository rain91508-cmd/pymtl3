# Codon-compiled PyMTL3 interpretation — ruled design

Status: Grills 1–14 ruled 2026-11-29. Generator BUILT and proven on the
demo 2026-11-29 (user's go-ahead): `gen_engine.py` elaborates
PulseAccumCL and emits `gen_engine.codon` (182 lines) + `fields.json`;
Codon compiles it to `libgenengine.so`; `gen_tb.py` differential PASSES
(post-reset full-state checkpoint + per-push output and full-state
compares, wrap case included), standalone mode (compare OFF) passes,
two instances at nbits=8/4 run independently from one `.so`, and a
field-table poke (100 then push 5 → 105) verifies the write path.
Tick rate on the demo: ~3.8–4.4M/s generated engine vs ~0.53–0.57M/s
PyMTL3 in the same runs (~7–8x, per-tick fixed costs dominate at this
size; whss5 load varies between runs).

Generator v2 (2026-11-30, user-directed "fix all identified issue on
the translator side"): the full frontier the FTQ first contact exposed
is implemented — hierarchy mirroring with recursive subcomponents
(Grill 2), CallerIfcCL → direct subcomponent method calls, white-box
subcomponent chains, per-thread/container fields (Grill 6), dataclass
mirroring with Optional payloads, construct-local helper extraction
(Grill 8), and the clk/reset net-writer kernel classification. On the
real FTQCL the report went 53 → 51 (clk/reset fix) → **2 problems,
both model-side**: a try/except in `pop_head_method` (ftq_cl.py:552–
562) and a reset-coverage hole the v2 check caught that v1 missed —
`_state_perf_ftq_term_no_target` is `+=`-written by `up_ftq` but never
assigned in its reset arm, unlike every sibling perf counter (a real
model bug, the model's call to fix). With those two fixed in a scratch
copy only (repo untouched), FTQ generates a 4,274-line engine that
Codon builds cleanly, and a lockstep differential against PyMTL3
passes: post-reset checkpoint, insert / bac_to_ftq insert (including
a `bb_idx=None` entry) / pop_head / squash, comparing size, fullness,
SM head/tail/count, and the full peek head entry each step.
Reconfiguration is verified separately: `eng_configure(4, 1)` makes
the engine fill at 4 entries, matching a 4-entry PyMTL3 model.
Remaining NOT_IMPLEMENTED gaps (all reported as located diagnostics,
exercised by the `accum_bad2.py` fixture): BitsN-typed fields, dict-
typed state fields, module-level (non-closure) helper functions, and
f-strings in print position.

v2 judgment calls, named per practice:
- Root scalar parameters are **runtime bindings**, never folded into
  generated code: the elaborated defaults are only create-time
  defaults that `eng_configure` may override (Grill 7b). A sub-plan's
  literal bindings fold only when they trace to construct constants
  or the sub's own signature defaults; a parent-param passthrough
  (`cfg_depth=cfg_ftq_entries`) stays a runtime expression. (The
  first v2 build folded root defaults — the demo's post-reset
  checkpoint caught `_cfg_nbits` stuck at the default 32 under an
  nbits=8 configure.)
- Dataclass field types are refined by constructor/attribute write
  flows, because annotations can lie: `FTQHeadEntry.ft_bb_idx` is
  annotated `int` but holds `None` for entries with no BB row (the
  model's own roundtrip test proves it), so the mirror types it
  `Optional[int]`; the annotation is only the starting evidence.
- The field table (Grill 11) is int-only: str/float leaves (config
  tags, tap labels) get no leaf — they are not per-tick checkable
  state in this ABI.
- Reset coverage counts AugAssign (`+=`) writes as writes; v1
  counted only direct assignments and missed the FTQ perf counter
  above.

Generator judgment calls, named per practice:
- Reset coverage (14) is defined over fields written by @update_ff
  blocks. Fields written only by @update_once/methods are combinational
  staging (re-derived/consumed each cycle, validity carried by valid
  flags) and are not coverage-required.
- The first coverage implementation had a hole: it walked the whole
  `if s.reset:` node, so elif/else arms (which run when reset is NOT
  asserted) counted as reset assignments. A negative test (reset arm
  gutted) exposed it; fixed to walk only the true arm, after which the
  generator refuses the gutted model naming `_state_count`.
- Extracted bodies pass through `ast.unparse`, which normalizes
  redundant parentheses per Python precedence; Codon shares Python's
  precedence, and the differential (including the masking/wrap case)
  confirms the emitted form is semantically identical.
Scope of the build: CL only (Grill 13); RTL remains the TODO.

## Premise (Grill 1)

The model is authored and maintained **only** in PyMTL3 terms. Elaboration
stays in CPython/PyMTL3. Codon compiles only the interpretation part:
the tick loop, the schedules, block bodies, methods, and reachable helpers —
**mechanically lowered per design** at elaboration time (option b). The
lowering machinery is an **extractor + seam rewriter** (AST-based, reusing
PyMTL3's own block parse), not a general AST→Codon compiler: for CL bodies
in the restricted dialect, most text passes through; the rewrites are the
enumerated PyMTL3 seams (root `s` rebinding, Bits/bitstruct ops, interface
call resolution, print/assert/raise).

## Rulings

1. **Lowering (b).** Per-design mechanical lowering; extractor + seam
   rewriter. No hand transcription; the PyMTL3 model is the only source
   of truth.
2. **State layout (a).** Mirror the hierarchy: one generated Codon class
   per PyMTL3 component class; instances nest as fields; attribute paths
   survive with only the root `s` rebound.
3. **Bits (a).** `BitsN` → `UInt[N]` for **every** N (Codon `Int[N]`/
   `UInt[N]` are LLVM arbitrary-width ints; probe-verified on whss5:
   128-bit wrap arithmetic, 512-bit shifts, truncating conversion,
   sign-extension). No generator masks for Bits fields — truncation is
   the type's conversion behavior. Plain-`int` fields → `Int[64]`.
4. **Methods (a).** Methods stay methods: callee methods become Codon
   methods on the mirrored class; caller-interface calls are rewritten to
   direct calls on the bound instance (bindings from elaboration);
   `rdy()` stays a separate method. TB-facing methods get generated
   `@export` wrappers.
5. **Bitstructs (a).** A bitstruct is its packed `UInt[total_width]`
   (its actual PyMTL3 identity). Field reads → shift/mask; field writes →
   mask-and-insert read-modify-write, offsets from elaboration.
6. **Containers (a).** `List`→`List`, `Dict`→`Dict` 1:1, element types
   restricted to scalars / `UInt[N]` / mirrored classes. Block code whose
   result depends on dict iteration order is out of the dialect.
7. **Parameters (b).** Scalar parameters are runtime fields set via a
   generated configure export (one engine serves all scalar configs of a
   design). Widths and class shapes are baked (forced by the type
   system). The generator must catch a parameter that secretly shapes a
   type and bake it.
8. **Helpers (a).** Module-level helper functions reachable from block
   bodies are extracted transitively, if pure over dialect types. An
   impure / out-of-dialect reachable function is a **generation error
   naming the call site** — never a silent bridge fallback.
9. **Instances (a).** Handle-based: a create/configure export returns an
   opaque handle; every export takes the handle first. One `.so` hosts
   any number of instances of its design.
10. **Qualification (a, amended).** A generated lockstep differential
    harness (PyMTL3 vs engine, same TB stimulus) qualifies an engine:
    TB-visible outputs compared every tick, full state at checkpoints
    and end of run, plus a mandatory checkpoint immediately after reset
    (see 14). Qualified engines run standalone; lockstep remains a debug
    mode. **User amendment: the compare is enable/disable via an option**
    — same stimulus runs with compare on or off, no artifact change.
11. **TB state access (a).** The generator enumerates a field table
    (path → ID, width, container addressing) and exports generic
    read/write-by-ID (wide values in 64-bit words). The generated TB
    shim resolves white-box attribute paths to IDs, so existing TBs run
    unchanged; the differential's state compare walks the same table.
12. **print/assert/raise (a, amended).** All three are preserved and
    rewritten. **User amendment: print enablement is controlled
    explicitly by the model** (a model-level flag on the ordinary
    state/parameter path). The generator has no print flag of its own
    and strips nothing.
13. **Scope (b, phased — user amendment).** CL + RTL are both in scope.
    **CL is the first implementation step; RTL (double-buffered signals,
    real flip schedule) is a recorded TODO**, not part of the first build.
14. **Initialization (a′ — user's proposal).** Strict reset
    initialization: **no construct()-state snapshot**. The dialect
    requires every state field to be assigned in some reset branch; the
    generator runs a coverage check and refuses with uncovered fields
    named. Reset on the engine is the model's own schedule run with
    reset asserted (PyMTL3 semantics: reset does not restore
    construct-time values). Non-computable preload data (e.g. file
    images) enters via TB field-table writes (11), not via create/reset.
    Rationale: a snapshot is per-elaboration data and cannot cover
    runtime-parameter-dependent initial state (7); reset code reads
    runtime parameters naturally.

## Dialect summary (what a compilable CL model may use)

- State: scalars (`int`, `bool`, `float`), `BitsN`, bitstructs, `List`/
  `Dict` per (6), nested component instances per (2). All state fields
  assigned under reset (14).
- Blocks: `@update_once` / `@update_ff` (CL semantics, plain assignment),
  callee/caller methods per (4). RTL `@update` blocks: TODO (13).
- Bodies: ordinary arithmetic/control flow; Bits ops rewritten per (3);
  helper calls per (8); print/assert/raise per (12). No dict-iteration-
  order dependence (6); no dynamic toolkit (getattr, lambda rebinding,
  dict-shaped state).

## Diagnostics (added 2026-11-29, user's request)

The generator collects ALL translation problems (never fails on the
first) and prints a report (also written to `gen_report.txt`); any
problem refuses generation with exit code 2. Each entry carries the
category, model file:line range, the enclosing construct, the
offending source text, and a concrete fix or the DESIGN.md ruling it
comes from. Categories:

- `OUT_OF_DIALECT` — the model must change (getattr/dynamic calls,
  lambdas in bodies, try/global/yield, reset-coverage violations).
- `NOT_IMPLEMENTED` — legal per the rulings, a gap in this build of
  the generator (Bits fields, containers, helper extraction,
  subcomponent chains, f-string rewriting).
- `ERROR` — dangling references (unknown `s.<attr>`, unbound
  interface method) and PyMTL3 elaboration failure, which is caught
  and wrapped as a diagnostic (with PyMTL3's own file:line report)
  instead of crashing the generator; the AST-only checks still run,
  so a model that fails elaboration gets its other problems reported
  too.

Emission is per-statement and produces `gen_engine.map.json`
(generated line → model file:line + construct) for tracing Codon
compiler errors back to the model. Verified: clean demo reports
0 problems; the reset-gutted model reports the uncovered field with
its write site and the existing reset arms; a kitchen-sink fixture
(`accum_bad2.py`, six planted problems) reports all six plus the
elaboration failure. One bug found by this testing: synthesized
lambda-rdy `Return` nodes carried no source location and crashed
the line-map emitter — an earlier run masked it by testing against
a stale `.so`; fixed (location borrowed from the lambda) and the
clean path re-verified end-to-end against a freshly built engine.

## Development records

The design above is the tool's contract. The records of the
program that applied this tool to the gem5 pyo3 CL model and
pyisa (the full-sweep fix program, the F1/F2 work, and the
pyisa static backend) live in the gem5 repo at
`src/cpu/pyo3/tools/codon_cl/PROGRAM.md`.

## Open implementation order (first build)

1. Generator: elaborate in CPython → emit Codon engine (classes,
   schedules from PyMTL3's `_sched`, extracted blocks/methods/helpers,
   field table, handle ABI, configure export, reset-coverage check).
2. TB shim + differential harness with compare toggle (10, 11).
3. Prove on the PulseAccumCL demo (replacing the hand-written
   `engine.py`), then on a real gem5 CL block model.
4. TODO: RTL support (13).
