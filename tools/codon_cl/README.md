# codon_cl — Codon compilation of PyMTL3 CL models

Translate a PyMTL3 CL model's **interpretation** (tick loop, schedules,
blocks, methods) to native code with Codon, while the model itself
stays written purely in PyMTL3 and elaboration stays in CPython.
The design was settled in a 14-grill series; the rulings and the
dialect contract live in `DESIGN.md`.

## Layout

- `gen_engine.py` — the **translator**. Elaborates the model with
  stock PyMTL3, reads the elaborated schedule/fields, extracts block
  and method bodies from the model's own source, and emits a Codon
  engine (`gen_engine.codon`) plus a field table (`fields.json`) and
  a line map (`gen_engine.map.json`). Anything it cannot translate is
  collected into a located diagnostics report (`gen_report.txt`):
  `OUT_OF_DIALECT` (model must change), `NOT_IMPLEMENTED` (legal per
  the design, a gap in this build), `ERROR` (dangling references,
  elaboration failure). Any problem refuses generation (exit 2).
  PyMTL3 itself is never modified; the translator is a downstream
  consumer of the elaborated design.
- `gen_tb.py` — the **interrogator**. Differential harness: drives a
  PyMTL3 golden model and the compiled engine in lockstep through the
  same stimulus, compares outputs every tick and full state (via the
  field table) at checkpoints, including a mandatory post-reset
  checkpoint. `--no-compare` runs the engine standalone.
- `DESIGN.md` — the ruled design (Grills 1–14), the dialect summary,
  and the generator's judgment calls.
- `demo/` — the proof fixture: `accum_cl.py` (PulseAccumCL, the demo
  model), `accum_tb.py` (its plain PyMTL3 TB), `accum_bad2.py`
  (diagnostics fixture with six planted translation problems).

## Usage

Generation and translation need no testbench — only the model class
and its construct parameters:

```sh
cd demo
PYTHONPATH=~/gem5/pymtl3_submodule:. ~/gem5/venv/bin/python \
  ../gen_engine.py --module accum_cl --class PulseAccumCL \
  --param nbits=8
/Local/chenpeng/codon-test/codon/bin/codon build \
  -o libgenengine.so gen_engine.codon
```

Interrogation (differential, then standalone):

```sh
PYTHONPATH=~/gem5/pymtl3_submodule:. ~/gem5/venv/bin/python \
  ../gen_tb.py            # lockstep compare against PyMTL3
PYTHONPATH=~/gem5/pymtl3_submodule:. ~/gem5/venv/bin/python \
  ../gen_tb.py --no-compare
```

Generated artifacts (`gen_engine.codon`, `fields.json`,
`gen_report.txt`, `gen_engine.map.json`, `libgenengine.so`) land in
the working directory and are build products, not sources.

## Status

Proven end-to-end on the demo model (differential pass, multi-instance
handle ABI, runtime parameters, field-table pokes, standalone mode).

Generator v2 (2026-11-30) implements the full frontier the first real
model exposed: recursive subcomponents with hierarchy mirroring,
CallerIfcCL → direct calls, white-box subcomponent chains, container
fields, dataclass mirroring with Optional payloads, and construct-
local helper extraction. Applied to the real `o3.ftq_cl` FTQCL (with
its StorageManagerCL subcomponent), the translator reports exactly
**2 problems, both model-side**: a try/except in `pop_head_method`
and a reset-coverage hole (`_state_perf_ftq_term_no_target` is
`+=`-written by `up_ftq` but never reset — a genuine model bug the
check caught). With those two fixed in a scratch copy only, the FTQ
generates a ~4,300-line engine that Codon builds cleanly and that
passes a lockstep differential against PyMTL3 (insert, bac_to_ftq
insert, pop_head, squash; size/fullness, SM head/tail/count, and the
peek head entry compared each step), and `eng_configure` re-
parameterization is verified (a 4-entry configuration fills at 4).
Remaining NOT_IMPLEMENTED gaps, all reported as located diagnostics:
BitsN-typed fields, dict-typed state fields, module-level helper
functions, f-strings in print position. Scope of this build: CL
only — RTL support is the recorded TODO in DESIGN.md (Grill 13).
