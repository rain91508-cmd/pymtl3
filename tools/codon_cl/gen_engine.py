"""gen_engine.py - the Codon engine generator (v2: hierarchy build).

Implements the ruled design in DESIGN.md:

  Elaborate the PyMTL3 model in CPython (unchanged), then mechanically
  lower ONLY the interpretation part to a Codon source file:

    - one mirrored Codon class per component class, instances nested
      as fields, field names exact (Grill 2a); subcomponents are
      translated recursively, specialized by their instantiation
      kwargs (scalar kwargs stay runtime expressions over the parent's
      parameters; non-scalar kwargs such as an entry factory are
      generation-time bindings);
    - state layout: scalars, BitsN (Grill 3, UInt[N]), lists/dicts
      (Grill 6), dataclasses mirrored as Codon classes, Optional[T]
      for None-able state, tuples;
    - construct() initialization is emitted statement-by-statement
      (in order) as a generated _init_state() so field initializers,
      construct-level loops and dependent initializers keep their
      exact semantics; configure() re-runs it with new scalar
      parameters (Grill 7b);
    - blocks extracted from construct()'s AST: @update_once/@update_ff
      closures become free functions over their own component's
      mirrored class (Grill 1b); schedules come from the elaborated
      dut._sched across the whole hierarchy (ff -> flip -> update),
      emitted as List[int] block-id lists + dispatch;
    - CalleeIfcCL method/rdy closures become methods on the mirrored
      class (Grill 4a); CallerIfcCL ports become direct method calls
      on the subcomponent (the //= connection is the wiring);
    - construct-local helpers become methods on the mirrored class
      (Grill 8); module-level dataclass constructors and enum/class
      constants referenced from bodies are constant-folded at
      generation time;
    - construct locals captured by interpretation closures are
      promoted to fields (closure capture is by reference; a field
      is the faithful mirror);
    - handle-based @export ABI: eng_create/configure/reset/tick,
      per-interface method + rdy exports (dataclass arguments and
      returns are flattened leaf-by-leaf), and a field table with
      generic read/write-by-ID exports over leaf scalar paths
      (Grills 9a, 11a);
    - reset-coverage check (Grill 14a'): every field written by an
      @update_ff block must be assigned in a reset arm.

  Diagnostics: anything that cannot be translated is COLLECTED (not
  raised one at a time) and reported with the model file, line range,
  the offending source text, the enclosing construct, and a category:

    OUT_OF_DIALECT   the model uses something the ruled dialect
                     excludes - the designer must change the model.
    NOT_IMPLEMENTED  the construct is legal per DESIGN.md but this
                     build of the generator does not lower it yet -
                     a generator gap, not a model bug.
    ERROR            the model references something that does not
                     exist (unknown attribute, dangling interface...).

  If any diagnostic exists, no engine is emitted and the exit code
  is 2. A per-statement line map (gen line -> model file:line) is
  written next to the engine for tracing Codon compiler errors back.

Usage:
  python gen_engine.py --module accum_cl --class PulseAccumCL \
      --param nbits=8 --out gen_engine.codon --fields fields.json \
      [--report gen_report.txt] [--map gen_engine.map.json]
"""

import argparse
import ast
import copy
import dataclasses as dc_mod
import enum as enum_mod
import importlib
import inspect
import json
import os
import re
import sys

from pymtl3 import CalleeIfcCL, Component, DefaultPassGroup

OUT_OF_DIALECT = "OUT_OF_DIALECT"
NOT_IMPLEMENTED = "NOT_IMPLEMENTED"
ERROR = "ERROR"
WARNING = "WARNING"

BUILTINS_OK = {"int", "bool", "abs", "min", "max", "len", "range",
               "print", "str", "float", "enumerate", "zip", "sum",
               "reversed", "sorted", "list", "dict", "set", "tuple"}
DYNAMIC_CALLS = {"getattr", "setattr", "delattr", "eval", "exec",
                 "open", "isinstance", "type", "globals", "locals",
                 "vars", "hasattr"}
CONTAINER_METHODS = {"append", "extend", "pop", "get", "keys",
                     "values", "items", "clear", "copy", "index",
                     "count", "remove", "insert", "update", "setdefault"}
EXCEPTION_NAMES = {"Exception", "RuntimeError", "ValueError",
                   "IndexError", "KeyError", "AssertionError",
                   "TypeError", "ZeroDivisionError", "StopIteration",
                   "NotImplementedError", "AttributeError",
                   "ArithmeticError", "OverflowError"}

# ----------------------------------------------------------------------
# Types. A Type is a tuple:
#   ("int",) ("bool",) ("str",) ("float",) ("none",) ("unknown",)
#   ("bits", n) ("list", T) ("dict", K, V) ("optional", T)
#   ("dataclass", name) ("component", plan_key) ("tuple", (T, ...))
#   ("callable",)  -- a method/helper/port reference (not state)
# ----------------------------------------------------------------------

INT = ("int",)
BOOL = ("bool",)
STR = ("str",)
FLOAT = ("float",)
NONE_T = ("none",)
UNKNOWN = ("unknown",)

# R-0: maximum if/elif branches in one emitted field-table
# dispatch function. Codon 0.20.8 represents each elif as a
# nested if and recurses over the nesting; at the default
# 8 MiB stack the recursion overflows at ~4,900 branches
# (measured in BL-4: 4,875 branches build, 4,900 segfault,
# and the real StoreSet engine builds under an unlimited
# stack) - a genuine upstream compiler bug on legal emitted
# code. Tables larger than this are emitted as a range
# dispatch over part functions of at most FIELD_CHAIN_MAX
# branches each (~5x margin under the measured threshold).
FIELD_CHAIN_MAX = 1000


def codon_type(t):
    k = t[0]
    if k in ("int", "bool", "str", "float"):
        return k
    if k == "bits":
        return f"UInt[{t[1]}]"
    if k == "vecvalue":
        return f"Int[{t[1]}]"
    if k == "list":
        return f"List[{codon_type(t[1])}]"
    if k == "dict":
        return f"Dict[{codon_type(t[1])}, {codon_type(t[2])}]"
    if k == "optional":
        return f"Optional[{codon_type(t[1])}]"
    if k in ("dataclass", "component"):
        return t[1]
    if k == "tuple":
        return "Tuple[" + ", ".join(codon_type(e) for e in t[1]) + "]"
    if k == "callable":
        args, ret = t[1]
        return (f"Callable[[{', '.join(codon_type(a) for a in args)}], "
                f"{codon_type(ret)}]")
    return "int"  # unknown defaults to int (CL convention)


def zero_value(t):
    k = t[0]
    if k == "int":
        return "0"
    if k == "bool":
        return "False"
    if k == "str":
        return '""'
    if k == "float":
        return "0.0"
    if k == "bits":
        return f"UInt[{t[1]}](0)"
    if k == "vecvalue":
        return f"Int[{t[1]}](0)"
    if k == "list":
        return "[]"
    if k == "dict":
        return "{}"
    if k == "optional":
        return "None"
    if k in ("dataclass", "component"):
        return f"{t[1]}()"
    if k == "tuple":
        return "(" + ", ".join(zero_value(e) for e in t[1]) + ")"
    return "0"


def unify(a, b):
    """Unify two inferred types; UNKNOWN if irreconcilable."""
    if a == b:
        return a
    if a == UNKNOWN:
        return b
    if b == UNKNOWN:
        return a
    if a == NONE_T:
        return b if b[0] == "optional" else ("optional", b)
    if b == NONE_T:
        return a if a[0] == "optional" else ("optional", a)
    if a[0] == "optional" and b[0] != "optional":
        return ("optional", unify(a[1], b)) \
            if unify(a[1], b) != UNKNOWN else UNKNOWN
    if b[0] == "optional" and a[0] != "optional":
        return unify(b, a)
    if a[0] == "optional" and b[0] == "optional":
        u = unify(a[1], b[1])
        return ("optional", u) if u != UNKNOWN else UNKNOWN
    if a[0] == "duck" or b[0] == "duck":
        # R-3: a duck type (one parameter evidenced with two or
        # more dataclass shapes) unions with a dataclass member
        # and with another duck; against any other shape it
        # dissolves to UNKNOWN - a duck never widens into a
        # container or scalar shape.
        names = set()
        for t in (a, b):
            if t[0] == "duck":
                names |= set(t[1])
            elif t[0] == "dataclass":
                names.add(t[1])
            else:
                return UNKNOWN
        return ("duck", tuple(sorted(names)))
    if {a, b} == {INT, BOOL}:
        return INT
    if a[0] == "list" and b[0] == "list":
        u = unify(a[1], b[1])
        return ("list", u) if u != UNKNOWN else UNKNOWN
    if a[0] == "tuple" and b[0] == "tuple" and len(a[1]) == len(b[1]):
        us = [unify(x, y) for x, y in zip(a[1], b[1])]
        return ("tuple", tuple(us)) if UNKNOWN not in us else UNKNOWN
    return UNKNOWN


def _declared_wins(decl, new):
    """REM-5 (mechanism C): repair a unify result against a
    dataclass field's DECLARED type. unify collapses
    {int, bool} to int, but bool is not a small int in Codon:
    the merged result must not move a field off its declared
    scalar. Where the declared type and the merged type
    differ only in that a bool leaf became int (or, in the
    direction unify's arm makes unreachable today, an int
    leaf became bool), the declared leaf wins. Every other
    widening stands: int -> Optional[int] (the FTQHeadEntry
    roundtrip) is a property of the merged type's wrapper,
    not of the leaf, and the walk below preserves it - it
    repairs scalar leaves only, descending list / tuple /
    dict structure and Optional wrappers in step with the
    declared type, and leaves any shape it cannot align
    untouched."""
    if decl == BOOL and new == INT:
        return BOOL
    if decl == INT and new == BOOL:
        return INT
    if decl[0] == "optional":
        if new[0] == "optional":
            return ("optional", _declared_wins(decl[1], new[1]))
        return new
    if new[0] == "optional" and decl in (BOOL, INT):
        inner = _declared_wins(decl, new[1])
        return ("optional", inner) if inner in (BOOL, INT) else new
    if decl[0] == "list" and new[0] == "list":
        return ("list", _declared_wins(decl[1], new[1]))
    if decl[0] == "tuple" and new[0] == "tuple" \
            and len(decl[1]) == len(new[1]):
        return ("tuple", tuple(
            _declared_wins(d, n) for d, n in zip(decl[1], new[1])))
    if decl[0] == "dict" and new[0] == "dict":
        return ("dict", _declared_wins(decl[1], new[1]),
                _declared_wins(decl[2], new[2]))
    return new


def _deopt_type(t):
    """REM-6 (mechanism G): the type with every Optional
    wrapper along tuple positions removed - the element type
    itself at an Optional position, recursively inside tuple
    elements. Wrappers anywhere else (a List[Optional[X]]
    element, a bare Optional return) are NOT tuple positions
    and keep their shape: only a tuple's elements are
    re-represented by the mechanism-G conversion."""
    if t[0] == "optional":
        return _deopt_type(t[1])
    if t[0] == "tuple":
        return ("tuple", tuple(_deopt_type(e) for e in t[1]))
    return t


def _contains_optional(t):
    if t[0] == "optional":
        return True
    if t[0] == "tuple":
        return any(_contains_optional(e) for e in t[1])
    if t[0] == "list":
        return _contains_optional(t[1])
    if t[0] == "dict":
        return _contains_optional(t[1]) or _contains_optional(t[2])
    if t[0] == "callable":
        return any(_contains_optional(a) for a in t[1][0]) \
            or _contains_optional(t[1][1])
    return False


def _zero_safe(t):
    """REM-6 (mechanism G): a type whose zero value is a
    plain scalar (or a tuple of such) - the only shapes a
    sentinel return may stand in for a None element. A
    dataclass / list / dict zero is a real container or
    object whose fields a caller could read under the wrong
    discriminant branch, so those positions never convert."""
    if t[0] in ("int", "bool", "float", "bits"):
        return True
    if t[0] == "tuple":
        return all(_zero_safe(e) for e in t[1])
    return False


def type_complete(t):
    """True when a type carries no UNKNOWN/NONE part anywhere.
    A partially-known type (e.g. a dict whose value type never
    resolved) must not be accepted as a field type: emission
    would silently default the unknown part to int."""
    if t in (UNKNOWN, NONE_T):
        return False
    k = t[0]
    if k in ("list", "optional"):
        return type_complete(t[1])
    if k == "dict":
        return type_complete(t[1]) and type_complete(t[2])
    if k == "tuple":
        # A None slot in a tuple is a determined shape (the slot
        # is always None), unlike an UNKNOWN part.
        return all(e == NONE_T or type_complete(e) for e in t[1])
    if k == "duck":
        # A duck type's member names are concrete dataclass
        # names by construction (they come from dataclass-typed
        # call-site evidence); nothing inside is unresolved.
        return len(t[1]) >= 2
    return True


def type_name(t):
    """Honest rendering of a Type for diagnostics: unknown parts
    print as 'unknown'. (codon_type would print int for them -
    the misstatement the export check exists to prevent.)"""
    k = t[0]
    if k in ("int", "bool", "str", "float", "unknown"):
        return k
    if k == "none":
        return "None"
    if k == "bits":
        return f"Bits[{t[1]}]"
    if k == "list":
        return f"List[{type_name(t[1])}]"
    if k == "dict":
        return f"Dict[{type_name(t[1])}, {type_name(t[2])}]"
    if k == "optional":
        return f"Optional[{type_name(t[1])}]"
    if k in ("dataclass", "component"):
        return t[1]
    if k == "duck":
        return "|".join(t[1])
    if k == "tuple":
        return "Tuple[" + ", ".join(type_name(e) for e in t[1]) + "]"
    if k == "callable":
        return "callable"
    return k


def _has_duck(t):
    """True when a duck type (R-3) occurs anywhere in t."""
    k = t[0]
    if k == "duck":
        return True
    if k in ("list", "optional"):
        return _has_duck(t[1])
    if k == "dict":
        return _has_duck(t[1]) or _has_duck(t[2])
    if k == "tuple":
        return any(_has_duck(e) for e in t[1])
    if k == "callable":
        return any(_has_duck(e) for e in t[1][0]) or _has_duck(t[1][1])
    return False


def _none_checked(stmts, name):
    """True when a statement list tests `name is None` or
    `name is not None` anywhere: the body itself branches on
    the parameter's None-ness."""
    for st in stmts:
        for n in ast.walk(st):
            if isinstance(n, ast.Compare) and len(n.ops) == 1 \
                    and isinstance(n.ops[0], (ast.Is, ast.IsNot)):
                sides = [n.left] + list(n.comparators)
                if any(isinstance(x, ast.Name) and x.id == name
                       for x in sides) and any(
                        isinstance(x, ast.Constant)
                        and x.value is None for x in sides):
                    return True
    return False


def _param_ann(t, dflt=None, body=None, name=None):
    """The emitted annotation for one signature parameter. A
    duck type (R-3) names no single Codon class: the parameter
    is emitted UNANNOTATED and Codon instantiates the generic
    parameter per call-site type - the typing the model's
    duck-typed helper relies on (probe-verified).

    A parameter the model defaults to None AND whose body
    branches on its None-ness is Optional in Codon whatever
    its use-evidence type is (R-3 in-stage find): the bare
    annotation (List[int] = None) makes Codon type the
    parameter from its default, and the body's None-checked
    uses then fail realization ('List[int]' does not match
    'NoneType' inside unwrap) - BTB's tgts_src. With the
    Optional[...] annotation the same body narrows and
    builds (probe-verified). The wrap is conditioned on the
    None-check because the bare shape is also load-bearing:
    a parameter the body stores raw (SM's reset tid, into an
    int tuple slot and an Optional sink, its None semantics
    consumed downstream) builds bare and breaks wrapped."""
    if _has_duck(t):
        # A duck at the top of the type (R-3) or inside a
        # container (REM-3, mechanism K: a parameter whose
        # call evidence spans several dataclass shapes at the
        # same structural position - MMU's _lru_victim
        # entries, List[_TLBEntry] at some sites and
        # List[_MMUTCEntry] at others) names no single Codon
        # class anywhere: the parameter is emitted
        # unannotated and Codon instantiates it per call
        # site. Duck-carrying types reach emission only on
        # plain callables - _check_duck_sigs refuses them in
        # interface signatures, stored fields and returns,
        # where a concrete shape is owed.
        return ""
    if dflt is not None and isinstance(dflt, ast.Constant) \
            and dflt.value is None and t[0] != "optional" \
            and t not in (UNKNOWN, NONE_T) and type_complete(t) \
            and body is not None and name is not None \
            and _none_checked(body, name):
        return f": Optional[{codon_type(t)}]"
    return f": {codon_type(t)}"


def _ret_ann(t):
    """The emitted return annotation; empty for a void return
    and for a duck return (unannotated, as _param_ann)."""
    if t == NONE_T or t[0] == "duck":
        return ""
    return f" -> {codon_type(t)}"


def _int_like(t):
    return t[0] in ("int", "bool", "bits")


def exportable_arg(t, dcs, caps=None):
    """True when the export ABI can carry an argument of this type:
    the emitter flattens scalars, dataclasses (recursively),
    optionals and tuples into int parameters. A list is carriable
    only with a proven capacity tree (step A: caps, from the
    dataclass's default instance - see Translator._dc_list_caps).
    Anything else - a dict, an unproven list, or a type with an
    unknown part - falls through to a bare int parameter while the
    body keeps the real type."""
    k = t[0]
    if k in ("int", "bool", "str", "float", "bits"):
        return True
    if k == "dataclass":
        dc = dcs.get(t[1])
        if dc is None:
            return False
        sub = caps[1] if caps and caps[0] == "dc" else {}
        return all(exportable_arg(ft, dcs, sub.get(fname))
                   for fname, ft, *_ in dc.fields)
    if k == "optional":
        sub = caps[1] if caps and caps[0] == "opt" else None
        return exportable_arg(t[1], dcs, sub)
    if k == "tuple":
        subs = caps[1] if caps and caps[0] == "tuple" \
            else [None] * len(t[1])
        return all(exportable_arg(e, dcs, s)
                   for e, s in zip(t[1], subs))
    if k == "list":
        return caps is not None and caps[0] == "list" \
            and exportable_arg(t[1], dcs, caps[2])
    return False


def exportable_ret_v1(t, dcs):
    """The pre-A+B return grammar, kept for the emitter's dispatch:
    shapes exportable here go through the original projection code
    so their generated exports stay byte-identical."""
    if t == NONE_T:
        return True
    k = t[0]
    if k in ("int", "bool", "bits"):
        return True
    if k == "tuple":
        return all(e == NONE_T or _int_like(e) for e in t[1])
    if k == "dataclass":
        dc = dcs.get(t[1])
        return dc is not None and all(
            _int_like(ft) or (ft[0] == "optional" and _int_like(ft[1]))
            for _, ft, *_ in dc.fields)
    if k == "optional":
        inner = t[1]
        if inner[0] == "dataclass":
            return exportable_ret_v1(inner, dcs)
        return _int_like(inner)
    return False


def exportable_ret(t, dcs):
    """True when the export ABI can carry a return of this type.
    The A+B grammar (export_abi_pricing.md): the v1 shapes, plus -
    recursively, at any nested position - dataclass fields and
    tuple elements that are themselves dataclasses or tuples, and
    str leaves (projected as length + per-char exports). Optional of a
    tuple stays refused: the one in-tree case (BAC
    get_pending_squash) carries a None-typed element, and the
    shape has no other consumer. Dicts, floats, unknowns and
    callables stay refused everywhere."""
    return _exportable_ret(t, dcs, False)


def _exportable_ret(t, dcs, nested):
    if t == NONE_T:
        return True
    k = t[0]
    if k in ("int", "bool", "bits"):
        return True
    if k == "str":
        return nested
    if k == "tuple":
        return all(e == NONE_T or _exportable_ret(e, dcs, True)
                   for e in t[1])
    if k == "list":
        # Step A: returns need no capacity proof - the projection
        # carries the runtime length plus indexed element exports.
        return _exportable_ret(t[1], dcs, True)
    if k == "dataclass":
        dc = dcs.get(t[1])
        return dc is not None and all(
            _exportable_ret(ft, dcs, True) for _, ft, *_ in dc.fields)
    if k == "optional":
        inner = t[1]
        if inner[0] == "dataclass":
            return _exportable_ret(inner, dcs, nested)
        if inner[0] == "str":
            return nested
        return _int_like(inner)
    return False


def value_type(v):
    """Type of an elaborated Python value."""
    if isinstance(v, bool):
        return BOOL
    if isinstance(v, int):
        return INT
    if isinstance(v, str):
        return STR
    if isinstance(v, float):
        return FLOAT
    if v is None:
        return NONE_T
    tn = type(v).__name__
    if tn.startswith("Bits"):
        try:
            return ("bits", int(tn[4:]))
        except ValueError:
            return UNKNOWN
    if isinstance(v, (list, tuple)):
        elem = NONE_T
        seen = False
        for e in v:
            et = value_type(e)
            if et != NONE_T:
                elem = et if not seen else unify(elem, et)
                seen = True
        if not seen:
            elem = UNKNOWN
        if any(e is None for e in v) and elem[0] != "optional":
            # A list that holds None in some slots is Optional-elem,
            # even when no concrete element was seen ([None] * n).
            elem = ("optional", elem)
        return ("list", elem) if isinstance(v, list) \
            else ("tuple", tuple(value_type(e) for e in v))
    if isinstance(v, dict):
        kt, vt = UNKNOWN, UNKNOWN
        for kk, vv in v.items():
            kt = unify(kt, value_type(kk)) if kt != UNKNOWN \
                else value_type(kk)
            vt = unify(vt, value_type(vv)) if vt != UNKNOWN \
                else value_type(vv)
        return ("dict", kt, vt)
    if dc_mod.is_dataclass(v):
        return ("dataclass", type(v).__name__)
    if isinstance(v, Component):
        return ("component", type(v).__name__)
    return UNKNOWN


# ----------------------------------------------------------------------
# Diagnostics
# ----------------------------------------------------------------------

class Diagnostics:
    def __init__(self):
        self.items = []
        self.warnings = []

    def _item(self, category, info, node, context, message):
        if info is not None and node is not None:
            line = info.model_line(node)
            end = info.model_line(node, end=True)
            src = info.source_text(line, end, node)
            file = info.file_of(node)
        elif info is not None:
            line, end, src, file = None, None, "", info.file
        else:
            line, end, src, file = None, None, "", "<unknown>"
        return {
            "category": category, "file": file, "line": line,
            "end_line": end, "context": context,
            "message": message, "source": src}

    def add(self, category, info, node, context, message):
        self.items.append(
            self._item(category, info, node, context, message))

    def add_warning(self, info, node, context, message):
        """A warning never refuses generation and never counts
        as a problem: it names a defect the generated artifact
        carries (e.g. an engine that will not build standalone)
        while the artifact itself remains usable - parent
        instantiation, extraction, differential testing."""
        self.warnings.append(
            self._item(WARNING, info, node, context, message))

    def __len__(self):
        return len(self.items)

    def render(self, cls_name, file):
        counts = {}
        for d in self.items:
            counts[d["category"]] = counts.get(d["category"], 0) + 1
        head = (f"TRANSLATION REPORT for {cls_name} ({file})\n"
                f"{len(self.items)} problem(s): " +
                ", ".join(f"{c}={n}" for c, n in sorted(counts.items())))
        if not self.items:
            body = head + "\nno problems - model is translatable\n"
        else:
            out = [head, ""]
            order = {ERROR: 0, OUT_OF_DIALECT: 1, NOT_IMPLEMENTED: 2}
            for d in sorted(self.items,
                            key=lambda d: (order[d["category"]],
                                           d["line"] or 0)):
                loc = d["file"] if d["line"] is None \
                    else f"{d['file']}:{d['line']}"
                if d["end_line"] and d["end_line"] != d["line"]:
                    loc += f"-{d['end_line']}"
                out.append(f"[{d['category']}] {loc} ({d['context']})")
                for ln in d["source"].splitlines():
                    out.append(f"    {ln}")
                out.append(f"    -> {d['message']}")
                out.append("")
            body = "\n".join(out)
        if self.warnings:
            sec = [f"{len(self.warnings)} warning(s):", ""]
            for d in self.warnings:
                loc = d["file"] if d["line"] is None \
                    else f"{d['file']}:{d['line']}"
                if d["end_line"] and d["end_line"] != d["line"]:
                    loc += f"-{d['end_line']}"
                sec.append(f"[WARNING] {loc} ({d['context']})")
                for ln in d["source"].splitlines():
                    sec.append(f"    {ln}")
                sec.append(f"    -> {d['message']}")
                sec.append("")
            body += "\n" + "\n".join(sec)
        return body


# ----------------------------------------------------------------------
# AST helpers
# ----------------------------------------------------------------------

def names_in(node):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def loaded_names(node):
    return {n.id for n in ast.walk(node)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}


def assigned_names(node):
    out = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            out.add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.add(n.name)
        elif isinstance(n, ast.ExceptHandler) and n.name:
            out.add(n.name)
    return out


def literal_const(v, depth=0):
    """A module-level value the emitter can fold inline: a scalar,
    or a flat tuple/list of scalars."""
    if isinstance(v, (bool, int, float, str)):
        return True
    if depth < 2 and isinstance(v, (tuple, list)):
        return all(literal_const(e, depth + 1) for e in v)
    return False


def literal_node(v):
    if isinstance(v, tuple):
        return ast.Tuple(elts=[literal_node(e) for e in v],
                         ctx=ast.Load())
    if isinstance(v, list):
        return ast.List(elts=[literal_node(e) for e in v],
                        ctx=ast.Load())
    if isinstance(v, enum_mod.Enum):
        # An enum member's repr is not Codon syntax; fold to the
        # underlying scalar (the _try_fold discipline: int()
        # strips IntEnum - a plain literal, not the member).
        v = v.value
    return ast.Constant(value=v)


_vecvalue_field_cache = {}


def _field_is_vecvalue(cls, fname):
    """V-2.5c: does cls's source annotation for fname fold
    to the VecValue alias? The runtime field type is the
    plain int the alias names (the alias is erased), so the
    answer reads the class's source annotation - the same
    declaration read as DataclassInfo's _fold_vec_alias.
    Cached per (module, class, field); any failure reads as
    False (the plain literal stands)."""
    key = (cls.__module__, cls.__qualname__, fname)
    if key in _vecvalue_field_cache:
        return _vecvalue_field_cache[key]
    ok = False
    try:
        import inspect
        tree = ast.parse(inspect.getsource(cls))
        cdef = next(n for n in tree.body
                    if isinstance(n, ast.ClassDef))
        mod = sys.modules.get(cls.__module__)
        for node in cdef.body:
            if isinstance(node, ast.AnnAssign) \
                    and isinstance(node.target, ast.Name) \
                    and node.target.id == fname:
                t = annotation_type(ast.unparse(node.annotation))
                ok = _fold_vec_alias(t, mod)[0] == "vecvalue"
                break
    except Exception:
        ok = False
    _vecvalue_field_cache[key] = ok
    return ok


def _literalize_value(v, depth=0):
    """Dialect text for an elaborated value, or None when the
    value cannot be written as a literal: scalars, None, enum
    members (folded to their values, as literal_node does),
    lists / tuples / dicts of literalizable values, and
    dataclass instances written as constructor calls over
    their fields' literalized values (the mirror __init__
    takes exactly those fields, by name)."""
    if v is None:
        return "None"
    if isinstance(v, enum_mod.Enum):
        return _literalize_value(v.value, depth)
    if isinstance(v, bool):
        return repr(v)
    if isinstance(v, float):
        return repr(v) if repr(v) not in ("inf", "-inf", "nan") \
            else None
    if isinstance(v, (int, str)):
        return repr(v)
    if depth > 8:
        return None
    if isinstance(v, list):
        parts = [_literalize_value(e, depth + 1) for e in v]
        if any(p is None for p in parts):
            return None
        return "[" + ", ".join(parts) + "]"
    if isinstance(v, tuple):
        parts = [_literalize_value(e, depth + 1) for e in v]
        if any(p is None for p in parts):
            return None
        if len(parts) == 1:
            return f"({parts[0]},)"
        return "(" + ", ".join(parts) + ")"
    if isinstance(v, dict):
        parts = []
        for kk, vv in v.items():
            kt = _literalize_value(kk, depth + 1)
            vt = _literalize_value(vv, depth + 1)
            if kt is None or vt is None:
                return None
            parts.append(f"{kt}: {vt}")
        return "{" + ", ".join(parts) + "}"
    if dc_mod.is_dataclass(v) and not isinstance(v, type):
        parts = []
        for f in dc_mod.fields(v):
            fv = getattr(v, f.name)
            txt = _literalize_value(fv, depth + 1)
            if txt is None:
                return None
            if isinstance(fv, int) and not isinstance(fv, bool) \
                    and _field_is_vecvalue(type(v), f.name):
                # V-2.5c: an int literal does not realize
                # against the mirror's Int[VLEN] parameter
                # (the V-0 default arm's nested form); the
                # literal carries the width explicitly.
                txt = f"Int[{_vec_width()}]({txt})"
            parts.append(f"{f.name}={txt}")
        return f"{type(v).__name__}({', '.join(parts)})"
    return None


def _const_scalar_t(v):
    """The Type of a materializable constant's scalar content,
    or None when the value is not a plain scalar (bool, int,
    float, str, bits) the Dict/Set annotation can name."""
    t = value_type(v)
    return t if t[0] in ("bool", "int", "float", "str", "bits") \
        else None


def _materializable_const(obj):
    """REM-4 (mechanism D): a module-level value the engine can
    materialize as a Dict/Set literal: a non-empty dict or set
    whose keys/values are foldable scalars of one type each.
    Anything else (empty, heterogeneous, non-scalar content)
    keeps the verbatim-name behaviour."""
    if isinstance(obj, dict):
        if not obj:
            return False
        kts = {_const_scalar_t(k) for k in obj}
        vts = {_const_scalar_t(v) for v in obj.values()}
        return None not in kts and None not in vts \
            and len(kts) == 1 and len(vts) == 1 \
            and all(literal_const(k) and literal_const(v)
                    for k, v in obj.items())
    if isinstance(obj, (set, frozenset)):
        if not obj:
            return False
        ets = {_const_scalar_t(e) for e in obj}
        return None not in ets and len(ets) == 1 \
            and all(literal_const(e) for e in obj)
    return False


def _const_ann(v):
    """The Codon annotation for a materialized constant."""
    if isinstance(v, dict):
        kt = _const_scalar_t(next(iter(v)))
        vt = _const_scalar_t(next(iter(v.values())))
        return f"Dict[{codon_type(kt)}, {codon_type(vt)}]"
    et = _const_scalar_t(next(iter(v)))
    return f"Set[{codon_type(et)}]"


def _const_text(v):
    """The literal text for a materialized constant (set
    elements sorted by their text: a set's iteration order is
    not a contract)."""
    if isinstance(v, dict):
        return _literalize_value(v)
    parts = sorted(_literalize_value(e) for e in v)
    return "{" + ", ".join(parts) + "}"


def bind_type_env(tgt, t, env):
    """Bind a comprehension/for target's names to type t in env,
    unpacking tuple targets positionally."""
    if isinstance(tgt, ast.Name):
        env[tgt.id] = t
    elif isinstance(tgt, (ast.Tuple, ast.List)):
        elems = t[1] if t[0] == "tuple" else ()
        for i, e in enumerate(tgt.elts):
            bind_type_env(
                e, elems[i] if i < len(elems) else UNKNOWN, env)


def s_field_of(target):
    """Field name if target is s.<f>, s.<f>[...], or s.<f>.<sub>."""
    n = target
    while isinstance(n, (ast.Subscript, ast.Attribute)):
        if isinstance(n, ast.Attribute) \
                and isinstance(n.value, ast.Name) and n.value.id == "s":
            return n.attr
        n = n.value
    return None


def _walk_own(roots):
    """Walk root nodes without entering nested function or
    lambda scopes (their params are their own). A lone callable
    passed as [node] is walked through its body; a def appearing
    among several roots (a construct's statement list carries
    the closure defs themselves, enumerated separately as their
    own bodies) is not entered."""
    own = roots[0] if len(roots) == 1 and isinstance(
        roots[0], (ast.FunctionDef, ast.AsyncFunctionDef,
                   ast.Lambda)) else None
    stack = list(roots)
    while stack:
        n = stack.pop()
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef,
                          ast.Lambda)) and n is not own:
            continue
        yield n
        stack.extend(ast.iter_child_nodes(n))


def _s_field_target(target):
    """Field name if target is exactly s.<f> (a whole-field
    store), else None."""
    if isinstance(target, ast.Attribute) \
            and isinstance(target.value, ast.Name) \
            and target.value.id == "s":
        return target.attr
    return None


def _whole_param_stores(roots, pname):
    """Fields s.<f> that the roots store the parameter pname
    into whole (s.<f> = pname)."""
    out = set()
    for n in _walk_own(roots):
        if isinstance(n, ast.Assign) and len(n.targets) == 1 \
                and isinstance(n.value, ast.Name) \
                and n.value.id == pname:
            f = _s_field_target(n.targets[0])
            if f is not None:
                out.add(f)
    return out


def _bundle_slot_reads(bodies, fields, src_node, pname):
    """The field side of the S-B2 fatal conjunction, over every
    body of one plan (each body is a list of root nodes). The
    family starts as the fields the parameter is stored whole
    into and grows by whole-field moves between family fields
    (the pending->state commit). The conjunction holds when
    every store to a family field is None, the parameter itself
    (in its own callee), or a family move; at least one None
    store exists (the seed); and some family field is
    attribute-read downstream - directly (s.<f>.<attr>) or via a
    plain local alias (x = s.<f>; x.<attr>) in the same body.
    Returns the attribute-read family fields, or an empty set
    when the conjunction does not hold."""
    fam = set(fields)
    changed = True
    while changed:
        changed = False
        for roots in bodies:
            for n in _walk_own(roots):
                if isinstance(n, ast.Assign) and len(n.targets) == 1 \
                        and isinstance(n.value, ast.Attribute):
                    f = _s_field_target(n.targets[0])
                    g = _s_field_target(n.value)
                    if f is not None and g in fam and f not in fam:
                        fam.add(f)
                        changed = True
    none_seen = False
    for roots in bodies:
        for n in _walk_own(roots):
            if isinstance(n, ast.Assign):
                for tgt in n.targets:
                    f = _s_field_target(tgt)
                    if f is None or f not in fam:
                        continue
                    v = n.value
                    if isinstance(v, ast.Constant) and v.value is None:
                        none_seen = True
                    elif isinstance(v, ast.Name) and v.id == pname \
                            and roots == [src_node]:
                        pass  # the store under examination
                    elif _s_field_target(v) in fam:
                        pass  # a move between family fields
                    else:
                        return set()
            elif isinstance(n, ast.AugAssign):
                if _s_field_target(n.target) in fam:
                    return set()
    if not none_seen:
        return set()
    read = set()
    for roots in bodies:
        aliases = {}
        for n in _walk_own(roots):
            if isinstance(n, ast.Assign) and len(n.targets) == 1 \
                    and isinstance(n.targets[0], ast.Name):
                g = _s_field_target(n.value)
                if g in fam:
                    aliases[n.targets[0].id] = g
        for n in _walk_own(roots):
            if isinstance(n, ast.Attribute):
                g = _s_field_target(n.value)
                if g in fam:
                    read.add(g)
                elif isinstance(n.value, ast.Name) \
                        and n.value.id in aliases:
                    read.add(aliases[n.value.id])
    return read


def s_attr_write_lines(block_node):
    """field -> [line offsets] for writes to s.<field> in a block."""
    out = {}
    for n in ast.walk(block_node):
        if isinstance(n, (ast.Assign, ast.AugAssign)):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            for t in targets:
                f = s_field_of(t)
                if f:
                    out.setdefault(f, []).append(n.lineno)
    return out


def s_attrs_assigned(node):
    out = set()
    for n in ast.walk(node):
        if isinstance(n, (ast.Assign, ast.AugAssign)):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            for t in targets:
                f = s_field_of(t)
                if f:
                    out.add(f)
    return out


def reset_arm_info(block_node):
    """[(if_node, covered_fields)] for each `if s.reset:` arm.

    Only the If's true arm counts: the orelse (elif/else) arms run
    when reset is NOT asserted (hole caught by the negative test).
    """
    out = []
    for n in ast.walk(block_node):
        if isinstance(n, ast.If):
            t = n.test
            if (isinstance(t, ast.Attribute) and t.attr == "reset"
                    and isinstance(t.value, ast.Name) and t.value.id == "s"):
                cov = set()
                for stmt in n.body:
                    cov |= s_attrs_assigned(stmt)
                out.append((n, cov))
    return out


class RenameS(ast.NodeTransformer):
    """Rename the closure variable `s` (used for methods -> `self`)."""

    def __init__(self, new):
        self.new = new

    def visit_Name(self, node):
        if node.id == "s":
            node.id = self.new
        return node


def indent(text, prefix):
    return "\n".join(prefix + line if line.strip() else line
                     for line in text.splitlines())


def is_s_attr(node, attr=None):
    return isinstance(node, ast.Attribute) \
        and isinstance(node.value, ast.Name) and node.value.id == "s" \
        and (attr is None or node.attr == attr)


def _s_chain(node):
    """The attribute chain of an s-rooted access as a tuple
    (("iq", "int_iq") for s.iq.int_iq; () for bare s), else None."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name) and node.id == "s":
        return tuple(reversed(parts))
    return None


def _is_backref_call(node):
    """An object.__setattr__(target, "name", value) call - the
    pattern-A back-reference declaration shape."""
    return isinstance(node, ast.Call) and len(node.args) == 3 \
        and isinstance(node.func, ast.Attribute) \
        and node.func.attr == "__setattr__" \
        and isinstance(node.func.value, ast.Name) \
        and node.func.value.id == "object" \
        and isinstance(node.args[1], ast.Constant) \
        and isinstance(node.args[1].value, str)


def _kw(call_node):
    return [(k.arg, k.value) for k in call_node.keywords if k.arg]


def _is_elab_expr(stmt):
    """An elaboration-only statement: s.add_constraints(...) and kin.
    These order PyMTL3's schedule; the engine's schedule comes from
    dut._sched, so they have no interpretation meaning."""
    return isinstance(stmt, ast.Expr) \
        and isinstance(stmt.value, ast.Call) \
        and isinstance(stmt.value.func, ast.Attribute) \
        and is_s_attr(stmt.value.func) \
        and stmt.value.func.attr in ("add_constraints",)


class _StripElab(ast.NodeTransformer):
    def _clean(self, node):
        self.generic_visit(node)
        for attr in ("body", "orelse"):
            stmts = getattr(node, attr, None)
            if isinstance(stmts, list):
                kept = [s for s in stmts if not _is_elab_expr(s)]
                setattr(node, attr, kept if kept else [ast.Pass()])
        return node

    visit_If = _clean
    visit_For = _clean
    visit_While = _clean
    visit_Try = _clean


# Calls whose evaluation only builds an elaboration value or a
# loop bound: M (the dialect's constraint constructor - the same
# name the stripped sink's own arguments are built from) and the
# pure sequence builtins.
_ELAB_PURE_CALLS = ("M", "range", "len", "enumerate", "zip")


def _elab_pure(expr):
    """An expression whose evaluation has no effect beyond
    building an elaboration value: reads, arithmetic, and calls
    to M or the pure loop builtins only - no method calls, no
    walrus, no yield, no lambda."""
    for node in ast.walk(expr):
        if isinstance(node, ast.Call):
            if not (isinstance(node.func, ast.Name)
                    and node.func.id in _ELAB_PURE_CALLS):
                return False
        elif isinstance(node, (ast.Yield, ast.YieldFrom, ast.Await,
                               ast.NamedExpr, ast.Lambda)):
            return False
    return True


def _elab_dead_stmts(stmts):
    """Dead-flow slice for the _init_state replay (R-4): the
    id()s of construct statements whose only effect is building
    a value an elaboration-only statement (_is_elab_expr)
    consumes. _StripElab removes the add_constraints call
    itself, but the statements that BUILD its argument list -
    the list's [] init, the loops appending M(...) < M(...)
    terms over a callee array (s.getReg[gi][gs], whose mirror
    is per-element methods), the guard If - are ordinary init
    statements and replay verbatim, carrying names the engine
    does not have. The slice is a greatest fixpoint over
    candidate statements (sinks; append/extend Exprs on a plain
    name; Assign/AnnAssign/AugAssign to plain names with an
    _elab_pure RHS; If/For/While whose body and orelse are all
    dead and whose header is _elab_pure, a For's target names
    dead-valued too) and dead-valued names (names whose every
    load sits in a dead statement; a name loaded under a nested
    function/lambda is never dead-valued - a live closure could
    read the local). An append's argument is not purity-checked:
    it is a constraint expression by the same token that makes
    the sink itself strippable. Anything unclassified is live,
    and a name loaded by any live statement keeps its whole
    producer chain live, so simultaneous removal of the dead
    set cannot change what live statements observe."""
    loads = {}

    def walk(node, cur, poisoned):
        if isinstance(node, ast.stmt):
            cur = node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.Lambda)):
            poisoned = True
        if isinstance(node, ast.Name) \
                and isinstance(node.ctx, ast.Load):
            loads.setdefault(node.id, []).append((cur, poisoned))
        for ch in ast.iter_child_nodes(node):
            walk(ch, cur, poisoned)

    by_id = {}
    for s in stmts:
        walk(s, None, False)
        for node in ast.walk(s):
            if isinstance(node, ast.stmt):
                by_id[id(node)] = node
    sinks = {sid for sid, s in by_id.items() if _is_elab_expr(s)}
    if not sinks:
        return set()

    def targets_of(s):
        if isinstance(s, ast.Assign):
            return list(s.targets)
        if isinstance(s, (ast.AnnAssign, ast.AugAssign)):
            return [s.target]
        return []

    def is_candidate(s):
        if _is_elab_expr(s):
            return True
        if isinstance(s, ast.Expr) \
                and isinstance(s.value, ast.Call) \
                and isinstance(s.value.func, ast.Attribute) \
                and s.value.func.attr in ("append", "extend") \
                and isinstance(s.value.func.value, ast.Name):
            return True
        if isinstance(s, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            tgts = targets_of(s)
            return bool(tgts) and all(isinstance(t, ast.Name)
                                      for t in tgts)
        return isinstance(s, (ast.If, ast.For, ast.While))

    dead = {sid for sid, s in by_id.items() if is_candidate(s)}
    valued = set()
    for sid in dead:
        s = by_id[sid]
        if _is_elab_expr(s):
            for node in ast.walk(s):
                if isinstance(node, ast.Name) \
                        and isinstance(node.ctx, ast.Load):
                    valued.add(node.id)
        for t in targets_of(s):
            if isinstance(t, ast.Name):
                valued.add(t.id)
        if isinstance(s, ast.Expr) and isinstance(s.value, ast.Call) \
                and isinstance(s.value.func, ast.Attribute) \
                and isinstance(s.value.func.value, ast.Name):
            valued.add(s.value.func.value.id)
        if isinstance(s, ast.For):
            for node in ast.walk(s.target):
                if isinstance(node, ast.Name):
                    valued.add(node.id)

    changed = True
    while changed:
        changed = False
        for name in list(valued):
            occ = loads.get(name, ())
            if any(p for _, p in occ) or \
                    any(id(st) not in dead for st, _ in occ):
                valued.discard(name)
                changed = True
        for sid in list(dead):
            s = by_id[sid]
            if _is_elab_expr(s):
                continue
            drop = False
            if isinstance(s, ast.Expr):
                drop = s.value.func.value.id not in valued
            elif isinstance(s, (ast.Assign, ast.AnnAssign,
                                ast.AugAssign)):
                rhs = s.value
                drop = any(t.id not in valued
                           for t in targets_of(s)) \
                    or (rhs is not None and not _elab_pure(rhs))
            elif isinstance(s, (ast.If, ast.While)):
                drop = any(id(x) not in dead
                           for x in s.body + s.orelse) \
                    or not _elab_pure(s.test)
            elif isinstance(s, ast.For):
                drop = any(id(x) not in dead
                           for x in s.body + s.orelse) \
                    or not _elab_pure(s.iter) \
                    or any(node.id not in valued
                           for node in ast.walk(s.target)
                           if isinstance(node, ast.Name))
            if drop:
                dead.discard(sid)
                changed = True
    return dead


def _strip_dead_subs(orig, dup, dead_ids):
    """Remove, from a deep copy of an init statement, the
    sub-statements _elab_dead_stmts marked dead (a constraint
    append inside an otherwise live loop, say), pairing copy
    nodes with originals by parallel walk - the _g_surgeried
    pattern. Emptied statement lists get a Pass, as _StripElab
    leaves them."""
    copies = {}

    def pair(a, b):
        copies[id(a)] = b
        for ca, cb in zip(ast.iter_child_nodes(a),
                          ast.iter_child_nodes(b)):
            pair(ca, cb)

    pair(orig, dup)
    dead_copies = {id(copies[o]) for o in dead_ids if o in copies}
    if not dead_copies:
        return dup
    for node in ast.walk(dup):
        for attr in ("body", "orelse", "finalbody"):
            sub = getattr(node, attr, None)
            if isinstance(sub, list) and sub:
                kept = [x for x in sub if id(x) not in dead_copies]
                if len(kept) != len(sub):
                    setattr(node, attr, kept if kept else [ast.Pass()])
    return dup


def _optional_wrap(inner_type, elt):
    """Build the AST for Optional[<inner>](<elt>)."""
    tmpl = ast.parse(f"Optional[{codon_type(inner_type)}](__elt__)",
                     mode="eval").body

    class Sub(ast.NodeTransformer):
        def visit_Name(self, node):
            if node.id == "__elt__":
                return elt
            return node

    return Sub().visit(tmpl)


def _provable_fill(stmts):
    """The None-seed-then-fill factory shape, proven at the
    statement level (BL-3, M5). A body has the shape when ALL of
    the following hold:

      * a local v is seeded `v = [None] * B` (either operand
        order) at a top-level statement;
      * a LATER top-level statement is exactly
        `for i in range(B): v[i] = <fill>` - a single subscript
        store, the loop bound textually the seed's bound (ast
        dump equality), no orelse;
      * the local occurs NOWHERE else in the body: not in the
        seed's bound, not in the fill expression, not read,
        written, passed or returned by any other statement (no
        escape, no partial observation);
      * every Return in the body returns v, and every Return
        sits in a top-level statement at or after the fill loop.

    Then every slot of the returned list has been overwritten
    before the value can escape, and the list's element type
    is the fill's type - not Optional[fill]. Returns
    (seed_idx, loop_idx, local, bound, fill, var, store_pos)
    with node references into `stmts`, or None; store_pos is
    None for the strict shape above.

    R-3 adds a general shape: the fill loop's body may carry
    other statements around the ONE top-level store (FreeList's
    _make_free_list computes the row before storing it). The
    proof obligations are the same - the store is a top-level
    loop-body statement (unconditional), the loop variable is
    never rebound inside the loop, no break/continue/return
    cuts the iteration short, and the local occurs nowhere
    else (inside the loop: only as the store's base) - so
    every index in range(bound) is still written exactly
    once, in order, before the value escapes."""
    seed = None
    for i, st in enumerate(stmts):
        if isinstance(st, ast.Assign) and len(st.targets) == 1 \
                and isinstance(st.targets[0], ast.Name):
            v = st.value
            bound = None
            if isinstance(v, ast.BinOp) \
                    and isinstance(v.op, ast.Mult):
                for cand, other in ((v.left, v.right),
                                    (v.right, v.left)):
                    if isinstance(cand, ast.List) \
                            and len(cand.elts) == 1 \
                            and isinstance(cand.elts[0], ast.Constant) \
                            and cand.elts[0].value is None:
                        bound = other
                        break
            if bound is not None:
                seed = (i, st.targets[0].id, bound)
                break
    if seed is None:
        return None
    sidx, local, bound = seed
    loop = None
    for j in range(sidx + 1, len(stmts)):
        st = stmts[j]
        if isinstance(st, ast.For) \
                and isinstance(st.target, ast.Name) \
                and not st.orelse \
                and isinstance(st.iter, ast.Call) \
                and isinstance(st.iter.func, ast.Name) \
                and st.iter.func.id == "range" \
                and len(st.iter.args) == 1 and not st.iter.keywords \
                and ast.dump(st.iter.args[0]) == ast.dump(bound) \
                and len(st.body) == 1 \
                and isinstance(st.body[0], ast.Assign) \
                and len(st.body[0].targets) == 1 \
                and isinstance(st.body[0].targets[0], ast.Subscript) \
                and isinstance(st.body[0].targets[0].value, ast.Name) \
                and st.body[0].targets[0].value.id == local \
                and isinstance(st.body[0].targets[0].slice, ast.Name) \
                and st.body[0].targets[0].slice.id == st.target.id:
            loop = (j, st.target.id, st.body[0].value)
            break
    if loop is None:
        return _provable_fill_general(stmts, sidx, local, bound)
    lidx, var, fill = loop
    if any(isinstance(n, ast.Name) and n.id == local
           for n in ast.walk(fill)):
        return None
    allowed = {id(stmts[sidx].targets[0]),
               id(stmts[lidx].body[0].targets[0].value)}
    returns = 0
    for i, st in enumerate(stmts):
        for n in ast.walk(st):
            if isinstance(n, ast.Return):
                if i < lidx:
                    return None
                if not (isinstance(n.value, ast.Name)
                        and n.value.id == local):
                    return None
                allowed.add(id(n.value))
                returns += 1
    if not returns:
        return None
    for st in stmts:
        for n in ast.walk(st):
            if isinstance(n, ast.Name) and n.id == local \
                    and id(n) not in allowed:
                return None
    return (sidx, lidx, local, bound, fill, var, None)


def _provable_fill_general(stmts, sidx, local, bound):
    """The R-3 general provable-fill shape (see _provable_fill):
    same seed, same escape census, but the fill loop's body
    carries other statements around its one top-level store.
    Returns the same 7-tuple with store_pos set, or None."""
    for lidx in range(sidx + 1, len(stmts)):
        loop = stmts[lidx]
        if not isinstance(loop, ast.For) or loop.orelse \
                or not isinstance(loop.target, ast.Name):
            continue
        var = loop.target.id
        if not (isinstance(loop.iter, ast.Call)
                and isinstance(loop.iter.func, ast.Name)
                and loop.iter.func.id == "range"
                and len(loop.iter.args) == 1
                and not loop.iter.keywords
                and ast.dump(loop.iter.args[0]) == ast.dump(bound)):
            continue
        stores = [(k, st.value) for k, st in enumerate(loop.body)
                  if isinstance(st, ast.Assign)
                  and len(st.targets) == 1
                  and isinstance(st.targets[0], ast.Subscript)
                  and isinstance(st.targets[0].value, ast.Name)
                  and st.targets[0].value.id == local
                  and isinstance(st.targets[0].slice, ast.Name)
                  and st.targets[0].slice.id == var]
        if len(stores) != 1:
            continue
        store_pos, fill = stores[0]
        store_base = loop.body[store_pos].targets[0].value
        # No early exit and no rebinding of the loop variable:
        # every index is visited and stored exactly once.
        cut = False
        for n in ast.walk(loop):
            if isinstance(n, (ast.Break, ast.Continue, ast.Return)):
                cut = True
                break
            if isinstance(n, ast.Name) and n.id == var \
                    and isinstance(n.ctx, ast.Store) \
                    and n is not loop.target:
                cut = True
                break
        if cut:
            continue
        if any(isinstance(n, ast.Name) and n.id == local
               for n in ast.walk(fill)):
            continue
        # Escape census: outside the loop, the strict rule
        # (seed target and Return values only); inside the
        # loop, the local may occur only as the store's base.
        allowed = {id(stmts[sidx].targets[0]), id(store_base)}
        returns = 0
        ok = True
        for i, st in enumerate(stmts):
            if i == lidx:
                for n in ast.walk(st):
                    if isinstance(n, ast.Name) and n.id == local \
                            and id(n) not in allowed:
                        ok = False
                continue
            for n in ast.walk(st):
                if isinstance(n, ast.Return):
                    if i < lidx or not (
                            isinstance(n.value, ast.Name)
                            and n.value.id == local):
                        ok = False
                    else:
                        allowed.add(id(n.value))
                        returns += 1
                elif isinstance(n, ast.Name) and n.id == local \
                        and id(n) not in allowed:
                    ok = False
        if not ok or not returns:
            continue
        return (sidx, lidx, local, bound, fill, var, store_pos)
    return None


# ----------------------------------------------------------------------
# Model analysis: parse one component class's construct() once
# ----------------------------------------------------------------------

_INFO_CACHE = {}


def _deco_names(node):
    names = set()
    for d in node.decorator_list:
        if isinstance(d, ast.Name):
            names.add(d.id)
        elif isinstance(d, ast.Attribute):
            names.add(d.attr)
        elif isinstance(d, ast.Call):
            f = d.func
            if isinstance(f, ast.Name):
                names.add(f.id)
            elif isinstance(f, ast.Attribute):
                names.add(f.attr)
    return names


def _nested_assign_stmts(stmt):
    """Assign/AugAssign nodes nested inside a compound statement,
    without descending into nested function/class definitions."""
    out = []

    def rec(node):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef,
                                  ast.ClassDef, ast.Lambda)):
                continue
            if isinstance(child, (ast.Assign, ast.AugAssign)):
                out.append(child)
            rec(child)

    rec(stmt)
    return out


def _nested_func_defs(stmt):
    """FunctionDef nodes nested inside a compound statement,
    without descending into nested function/class definitions."""
    out = []

    def rec(node):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.AsyncFunctionDef,
                                  ast.ClassDef, ast.Lambda)):
                continue
            if isinstance(child, ast.FunctionDef):
                out.append(child)
                continue
            rec(child)

    rec(stmt)
    return out


def _is_super_construct_call(stmt):
    """True for an expression statement `super().construct(...)`."""
    if not isinstance(stmt, ast.Expr):
        return False
    call = stmt.value
    if not isinstance(call, ast.Call):
        return False
    func = call.func
    if not isinstance(func, ast.Attribute) or func.attr != "construct":
        return False
    inner = func.value
    return isinstance(inner, ast.Call) \
        and isinstance(inner.func, ast.Name) \
        and inner.func.id == "super"


def _chain_of(node):
    """(base, segments) for an s-rooted or local-rooted attribute
    chain. base is ("s",) or ("name", id); segments are
    ("attr", name) / ("sub", ("lit", n) | ("name", id))."""
    segs = []
    while True:
        if isinstance(node, ast.Attribute):
            segs.append(("attr", node.attr))
            node = node.value
        elif isinstance(node, ast.Subscript):
            sl = node.slice
            if isinstance(sl, ast.Constant) \
                    and isinstance(sl.value, int):
                segs.append(("sub", ("lit", sl.value)))
            elif isinstance(sl, ast.Name):
                segs.append(("sub", ("name", sl.id)))
            else:
                return None
            node = node.value
        elif isinstance(node, ast.Name):
            segs.reverse()
            return (("s",) if node.id == "s" else ("name", node.id)), segs
        else:
            return None


def _callee_chain_parts(func):
    """Unwind a call target s.<hop...>.<F>[i]... (optionally with a
    trailing .rdy) to (hops, array_name, [slice nodes], rdy), where
    hops are the attribute hops from s to the component owning the
    callee array F. None for any other shape."""
    rdy = False
    node = func
    if isinstance(node, ast.Attribute) and node.attr == "rdy":
        rdy = True
        node = node.value
    slices = []
    while isinstance(node, ast.Subscript):
        slices.append(node.slice)
        node = node.value
    if not slices:
        return None
    slices.reverse()
    hops = []
    while isinstance(node, ast.Attribute):
        hops.append(node.attr)
        node = node.value
    if not (isinstance(node, ast.Name) and node.id == "s") \
            or not hops:
        return None
    hops.reverse()
    return (hops[:-1], hops[-1], slices, rdy)


def _substitute_names(node, bindings):
    """Replace free Name loads in an arbitrary expression with
    the binding nodes (deep-copied). A name bound anywhere inside
    the expression (assignment, comprehension target, lambda or
    def parameter) is local there and left alone - the expression
    analogue of ModelInfo._substitute, which only accepts whole
    function nodes."""
    bound = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            bound.add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.Lambda)):
            for a in list(n.args.args) + list(n.args.kwonlyargs):
                bound.add(a.arg)
            if isinstance(n, ast.FunctionDef):
                bound.add(n.name)
    todo = {k: v for k, v in bindings.items() if k not in bound}
    if not todo:
        return

    class Sub(ast.NodeTransformer):
        def visit_Name(self, n):
            if isinstance(n.ctx, ast.Load) and n.id in todo:
                return copy.deepcopy(todo[n.id])
            return n

    Sub().visit(node)


def _substitute_index_var(node, var, idx):
    """Fold a component-list element call template for element
    idx: replace free loads of the comprehension variable with
    the literal index (the gentime fold, gap-2 discipline).
    Returns None when the variable is rebound anywhere inside
    the expression (a nested comprehension / lambda / assignment
    target) - substitution would capture the wrong binding, so
    the list is not classified."""

    def binds(n):
        if isinstance(n, ast.Name) and n.id == var \
                and isinstance(n.ctx, ast.Store):
            return True
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef,
                          ast.Lambda)):
            a = n.args
            names = [x.arg for x in a.args] + [x.arg
                                               for x in a.kwonlyargs]
            if a.vararg:
                names.append(a.vararg.arg)
            if a.kwarg:
                names.append(a.kwarg.arg)
            return var in names
        return False

    if any(binds(n) for n in ast.walk(node)):
        return None

    class Sub(ast.NodeTransformer):
        def visit_Name(self, n):
            if n.id == var and isinstance(n.ctx, ast.Load):
                return ast.Constant(value=idx)
            return n

    return Sub().visit(node)


def _fstring_var_pattern(node, var):
    """(prefix, suffix) when node is an f-string of constant text
    around exactly one formatted load of var - the dynamic
    registration name of a loop-built element,
    f"<prefix>{<var>}<suffix>" - else None. A format spec or a
    conversion makes the name something other than the plain
    gentime fold of the variable, and does not match."""
    if not isinstance(node, ast.JoinedStr):
        return None
    pre, suf, seen = [], [], False
    for part in node.values:
        if isinstance(part, ast.Constant) \
                and isinstance(part.value, str):
            (suf if seen else pre).append(part.value)
        elif isinstance(part, ast.FormattedValue) \
                and isinstance(part.value, ast.Name) \
                and part.value.id == var \
                and part.format_spec is None \
                and part.conversion == -1:
            if seen:
                return None
            seen = True
        else:
            return None
    if not seen:
        return None
    return ("".join(pre), "".join(suf))


def _clist_subscript(node, lists):
    """The component-list name when node is a subscript directly
    on s.<name> with <name> a classified component list; else
    None."""
    if isinstance(node, ast.Subscript) and is_s_attr(node.value) \
            and node.value.attr in lists:
        return node.value.attr
    return None


def _clist_body_index(stmts):
    """(nodes, parents, inside, bound_names) over a statement
    list: every node by id, its parent, the ids inside a nested
    scope (def / lambda / class / comprehension - a name occurring
    there is not the body's own local), and the names such scopes
    bind in the body's own scope."""
    nodes, parents = {}, {}

    def index(node, parent):
        nodes[id(node)] = node
        if parent is not None:
            parents[id(node)] = parent
        for ch in ast.iter_child_nodes(node):
            index(ch, node)

    for st in stmts:
        index(st, None)
    inside, bound_names = set(), set()

    def mark(node, in_bar):
        for ch in ast.iter_child_nodes(node):
            bar = in_bar or isinstance(
                ch, (ast.FunctionDef, ast.AsyncFunctionDef,
                     ast.Lambda, ast.ClassDef, ast.ListComp,
                     ast.SetComp, ast.DictComp, ast.GeneratorExp))
            if bar:
                inside.add(id(ch))
                if not in_bar and isinstance(
                        ch, (ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)):
                    bound_names.add(ch.name)
            mark(ch, bar)

    for st in stmts:
        mark(st, False)
    return nodes, parents, inside, bound_names


def _clist_alias_analysis(stmts, params, lists):
    """Element aliases (T2-b): a local bound by a plain assignment
    to a component-list element reference (x = s.<F>[<idx>]) and
    used only as the base of attribute accesses (x.<method>(...),
    x.<field>) is an alias for the element, not a value: the
    assignment is dropped and each use is rewritten to the element
    reference itself, after which the ordinary literal-index /
    dispatcher forms apply.

    Qualification is strict - the mechanism never guesses. A name
    qualifies only when it is not a parameter, every store of it
    in the body is one of the alias assignments, it never occurs
    inside a nested scope, every load is immediately consumed by
    an attribute, and the flow simulation below finds every load
    governed by an alias assignment whose index expression's free
    names are not rebound between the assignment and the load.
    Returns (drop, load_subs, exempt): the qualifying assignment
    statements' ids, {load id: governing subscript node}, and the
    qualifying assignments' subscript ids (the Scanner's exemption
    set). A name that fails any rule is absent from all three -
    its subscripts keep the ordinary refused outcome, so the
    exemption and the rewrite agree by construction."""
    if not lists:
        return set(), {}, set()
    nodes, parents, inside, bound_names = _clist_body_index(stmts)
    cands = {}
    for n in nodes.values():
        if id(n) in inside:
            continue
        if isinstance(n, ast.Assign) and len(n.targets) == 1 \
                and isinstance(n.targets[0], ast.Name) \
                and _clist_subscript(n.value, lists) is not None:
            cands.setdefault(n.targets[0].id, []).append(n)
    if not cands:
        return set(), {}, set()
    cand_assign_ids = {id(a) for assigns in cands.values()
                       for a in assigns}
    cand_target_ids = {id(a.targets[0]) for assigns in cands.values()
                       for a in assigns}

    def free_names(expr):
        return {n.id for n in ast.walk(expr)
                if isinstance(n, ast.Name)
                and isinstance(n.ctx, ast.Load)}

    names = set()
    for name in cands:
        if name in params or name in bound_names:
            continue
        ok = True
        for n in nodes.values():
            if not (isinstance(n, ast.Name) and n.id == name):
                continue
            if id(n) in inside:
                ok = False
                break
            if isinstance(n.ctx, (ast.Store, ast.Del)):
                if id(n) not in cand_target_ids:
                    ok = False
                    break
            elif isinstance(n.ctx, ast.Load):
                p = parents.get(id(n))
                if not (isinstance(p, ast.Attribute) and p.value is n):
                    ok = False
                    break
        if ok:
            names.add(name)
    if not names:
        return set(), {}, set()

    load_subs = {}
    failed = set()

    def expr_check(e, active, stale):
        for n in ast.walk(e):
            if id(n) in inside or not isinstance(n, ast.Name):
                continue
            if isinstance(n.ctx, ast.Load) and n.id in names:
                if n.id in active and n.id not in stale:
                    load_subs[id(n)] = active[n.id]
                else:
                    failed.add(n.id)
            elif isinstance(n.ctx, ast.Store):
                for x in list(active):
                    if n.id in free_names(active[x]):
                        stale.add(x)

    def walk_children(node, active, stale):
        for _f, v in ast.iter_fields(node):
            if isinstance(v, list) and v and all(
                    isinstance(x, ast.stmt) for x in v):
                stale.update(visit_list(v, active, stale))
            elif isinstance(v, list):
                for x in v:
                    if isinstance(x, ast.AST):
                        visit_node(x, active, stale)
            elif isinstance(v, ast.AST):
                visit_node(v, active, stale)

    def visit_node(node, active, stale):
        if isinstance(node, ast.stmt):
            visit_stmt(node, active, stale)
        elif isinstance(node, ast.expr):
            expr_check(node, active, stale)
        elif isinstance(node, ast.AST):
            walk_children(node, active, stale)

    def visit_list(stmts2, active, stale):
        active = dict(active)
        stale = set(stale)
        for st in stmts2:
            visit_stmt(st, active, stale)
        return stale

    def visit_stmt(st, active, stale):
        if id(st) in inside:
            return
        if id(st) in cand_assign_ids:
            name = st.targets[0].id
            expr_check(st.value, active, stale)
            if name in names:
                active[name] = st.value
                stale.discard(name)
            return
        if isinstance(st, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            # Python evaluates the value before the target binds.
            if st.value is not None:
                expr_check(st.value, active, stale)
            targets = st.targets if isinstance(st, ast.Assign) \
                else [st.target]
            for t in targets:
                expr_check(t, active, stale)
            return
        walk_children(st, active, stale)

    visit_list(stmts, {}, set())
    good = names - failed
    drop = {id(a) for name in good for a in cands[name]}
    exempt = {id(a.value) for name in good for a in cands[name]}
    load_subs = {lid: sub for lid, sub in load_subs.items()
                 if nodes[lid].id in good}
    return drop, load_subs, exempt


def _apply_clist_aliases(stmts, drop, load_subs):
    """Apply _clist_alias_analysis to a body copy: replace every
    governed alias load with a copy of its governing subscript
    (its parent is the consuming attribute, by qualification) and
    drop the alias assignment statements from their lists."""
    nodes, parents = {}, {}

    def index(node, parent):
        nodes[id(node)] = node
        if parent is not None:
            parents[id(node)] = parent
        for ch in ast.iter_child_nodes(node):
            index(ch, node)

    for st in stmts:
        index(st, None)
    for lid, sub in load_subs.items():
        node = nodes.get(lid)
        parent = parents.get(lid)
        if node is not None and isinstance(parent, ast.Attribute) \
                and parent.value is node:
            parent.value = copy.deepcopy(sub)
    for n in list(nodes.values()):
        for _f, v in ast.iter_fields(n):
            if isinstance(v, list) and v and all(
                    isinstance(x, ast.stmt) for x in v):
                nv = [x for x in v if id(x) not in drop]
                if len(nv) != len(v):
                    v[:] = nv
    return [st for st in stmts if id(st) not in drop]


def _clist_iter_loops(stmts, lists):
    """Direct iteration over a component list (T2-b):
    for <x> in s.<F>: ... - the loop variable is an element alias
    bound by the iteration itself. Returns {id(for node): list
    name} for the loops that qualify: target a plain name, no
    orelse, and the name occurs nowhere in the body outside this
    loop's own subtree (the unrolling deletes the variable, so a
    use after the loop - where Python would still see the last
    element - cannot be honoured), is never stored inside the
    body, never occurs in a nested scope, and every load is
    immediately consumed by an attribute. A loop that fails any
    rule is absent - its iteration keeps the ordinary refused
    outcome, so the Scanner's exemption and the rewrite agree."""
    if not lists:
        return {}
    nodes, parents, inside, _bound = _clist_body_index(stmts)
    out = {}
    for n in nodes.values():
        if not isinstance(n, ast.For) or id(n) in inside or n.orelse:
            continue
        if not (is_s_attr(n.iter) and n.iter.attr in lists):
            continue
        if not isinstance(n.target, ast.Name):
            continue
        x = n.target.id
        own = {id(m) for m in ast.walk(n)}
        ok = True
        for m in nodes.values():
            if not (isinstance(m, ast.Name) and m.id == x):
                continue
            if id(m) not in own or id(m) in inside:
                ok = False
                break
            if m is n.target:
                continue
            if isinstance(m.ctx, (ast.Store, ast.Del)):
                ok = False
                break
            p = parents.get(id(m))
            if not (isinstance(p, ast.Attribute) and p.value is m):
                ok = False
                break
        if ok:
            out[id(n)] = n.iter.attr
    return out


def _clist_dyn_getattr(node, dyn_map):
    """(list name, index expr) when node is
    getattr(s, f"<pre>{<expr>}<suf>") and (pre, suf) is the
    dynamic registration pattern recorded for a classified
    component list - the name is an alias of the element. Any
    other dynamic name does not match: in particular the
    dynamic-name interface family has no component-list record
    and never resolves here."""
    if not isinstance(node, ast.Call) or node.keywords \
            or len(node.args) != 2:
        return None
    if not (isinstance(node.func, ast.Name)
            and node.func.id == "getattr"):
        return None
    if not (isinstance(node.args[0], ast.Name)
            and node.args[0].id == "s"):
        return None
    js = node.args[1]
    if not isinstance(js, ast.JoinedStr):
        return None
    pre, suf, idx = [], [], None
    for part in js.values:
        if isinstance(part, ast.Constant) \
                and isinstance(part.value, str):
            (suf if idx is not None else pre).append(part.value)
        elif isinstance(part, ast.FormattedValue) \
                and part.format_spec is None \
                and part.conversion == -1:
            if idx is not None:
                return None
            idx = part.value
        else:
            return None
    if idx is None:
        return None
    pat = ("".join(pre), "".join(suf))
    for lname, dyn in dyn_map.items():
        if dyn == pat:
            return (lname, idx)
    return None


def _subst_iter_var(node, var, sub):
    """Replace the iteration variable's attribute-consumed loads
    in an unrolled iteration body with the literal element
    reference (qualification has already established that every
    load of var is the base of an attribute)."""

    class Sub(ast.NodeTransformer):
        def visit_Attribute(self, n):
            if isinstance(n.value, ast.Name) and n.value.id == var:
                n.value = copy.deepcopy(sub)
            return self.generic_visit(n)

    return Sub().visit(node)


def _ref_key(ref):
    """A canonical key for an interface method/rdy ref, for
    comparing refs across plans (lambda refs carry AST nodes,
    which compare by structure, not identity)."""
    if ref is None:
        return None
    if ref[0] == "fn":
        return ("fn", ref[1])
    return (ref[0], ast.dump(ref[1]))


def _ref_node(info, ref):
    """The AST node carrying a method/rdy ref's signature: the
    construct-local def for a 'fn' ref, the lambda itself for a
    'lambda' ref (R-1 - a lambda's parameters and defaults are
    its declaration surface); None for any other ref kind."""
    if ref is None:
        return None
    if ref[0] == "fn":
        return info.closures.get(ref[1])
    if ref[0] == "lambda":
        return ref[1]
    return None


def _resolve_callee_chain(plan, func):
    """(target plan, array name, [slice nodes], rdy, array record)
    when func reaches a callee interface array of a subcomponent
    (or of the plan itself) by an s-rooted subscripted chain; else
    None."""
    parts = _callee_chain_parts(func)
    if parts is None:
        return None
    hops, name, slices, rdy = parts
    cur = plan
    for hop in hops:
        cur = cur.sub_plans.get(hop) if cur is not None else None
        if cur is None:
            return None
    arr = cur.callee_arrays.get(name)
    if arr is None or len(slices) != len(arr["counts"]):
        return None
    return (cur, name, slices, rdy, arr)


def _resolve_component_chain(plan, func):
    """(owner plan, list name, slice node, method, rdy, hops) when
    func is s.<hops>.<F>[<slice>].<method> - optionally with a
    trailing .rdy() - where F is a component list of the plan the
    hops reach; else None. hops are the attribute hops from s to
    and including F."""
    rdy = False
    node = func
    if isinstance(node, ast.Attribute) and node.attr == "rdy":
        rdy = True
        node = node.value
    if not isinstance(node, ast.Attribute):
        return None
    method = node.attr
    sub = node.value
    if not isinstance(sub, ast.Subscript):
        return None
    hops = []
    base = sub.value
    while isinstance(base, ast.Attribute):
        hops.append(base.attr)
        base = base.value
    if not (isinstance(base, ast.Name) and base.id == "s") \
            or not hops:
        return None
    hops.reverse()
    cur = plan
    for hop in hops[:-1]:
        cur = cur.sub_plans.get(hop) if cur is not None else None
        if cur is None:
            return None
    if hops[-1] not in cur.component_lists:
        return None
    return (cur, hops[-1], sub.slice, method, rdy, hops)


def _resolve_lowered_component_chain(plan, func):
    """(owner plan, list name, index, method, rdy, hops) when func
    is s.<hops>.<F>_<i>.<method> - optionally with a trailing
    .rdy() - the form visit_Attribute's subscript lowering
    produces from s.<hops>.<F>[i].<method> before visit_Call sees
    the call. hops are the attribute hops from s to the owner,
    not including the element attribute."""
    rdy = False
    node = func
    if isinstance(node, ast.Attribute) and node.attr == "rdy":
        rdy = True
        node = node.value
    if not isinstance(node, ast.Attribute):
        return None
    method = node.attr
    elem_node = node.value
    if not isinstance(elem_node, ast.Attribute):
        return None
    hops = []
    base = elem_node.value
    while isinstance(base, ast.Attribute):
        hops.append(base.attr)
        base = base.value
    if not (isinstance(base, ast.Name) and base.id == "s"):
        return None
    hops.reverse()
    cur = plan
    for hop in hops:
        cur = cur.sub_plans.get(hop) if cur is not None else None
        if cur is None:
            return None
    for lname, lst in cur.component_lists.items():
        if elem_node.attr in lst["elements"]:
            return (cur, lname,
                    lst["elements"].index(elem_node.attr),
                    method, rdy, hops)
    return None


def _list_subscript_owner(plan, sub):
    """(owner plan, list name, hops) when sub is s.<hops>.<F>[...]
    with F a component list of the plan the hops reach; else
    None."""
    hops = []
    base = sub.value
    while isinstance(base, ast.Attribute):
        hops.append(base.attr)
        base = base.value
    if not (isinstance(base, ast.Name) and base.id == "s") \
            or not hops:
        return None
    hops.reverse()
    cur = plan
    for hop in hops[:-1]:
        cur = cur.sub_plans.get(hop) if cur is not None else None
        if cur is None:
            return None
    if hops[-1] not in cur.component_lists:
        return None
    return (cur, hops[-1], hops)


def _chain_ast(segs, idx_expr=None):
    """An s-rooted AST expression from interface-array chain
    segments; a ("var",) subscript takes idx_expr."""
    expr = ast.Name(id="s", ctx=ast.Load())
    for kind, val in segs:
        if kind == "attr":
            expr = ast.Attribute(value=expr, attr=val, ctx=ast.Load())
        else:
            sl = idx_expr if val == ("var",) else ast.Constant(
                value=val[1])
            expr = ast.Subscript(value=expr, slice=sl, ctx=ast.Load())
    return expr


def _is_ifc_stmt(plan, stmt):
    """A construct statement that only declares or wires an
    interface array (nothing to emit: the wiring is resolved at
    generation time)."""
    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 \
            and is_s_attr(stmt.targets[0]) \
            and (stmt.targets[0].attr in plan.ifc_arrays
                 or stmt.targets[0].attr
                 in plan.info.callee_array_decls):
        return True
    if isinstance(stmt, ast.AugAssign) \
            and isinstance(stmt.op, ast.FloorDiv) \
            and isinstance(stmt.target, ast.Subscript) \
            and is_s_attr(stmt.target.value) \
            and stmt.target.value.attr in plan.ifc_arrays:
        return True
    if isinstance(stmt, ast.For) and stmt.body and all(
            _is_ifc_stmt(plan, s2) for s2 in stmt.body):
        return True
    if isinstance(stmt, ast.If) and stmt.body and all(
            _is_ifc_stmt(plan, s2)
            for s2 in stmt.body + stmt.orelse):
        return True
    return False


def _callback_sig(plan, fname):
    """The (arg types, return type) of a callback field's target
    method, when the holder's signature is fully determined; the
    field is then emitted in function form. None when the
    signature is not (yet) complete - the field keeps the
    holder-reference form."""
    cb = plan.callback_fields.get(fname)
    if cb is None:
        return None
    holder, method = cb
    sig = holder.helper_sigs.get(method) or holder.method_sigs.get(method)
    if sig is None:
        return None
    args, ret = sig
    if not all(type_complete(a) for a in args) \
            or not type_complete(ret):
        return None
    return (tuple(args), ret)


def _attach_shape(node):
    """(field, [param names in value order]) if the class method
    node is a pure attach - its body, past an optional docstring,
    is the single assignment s.<field> = <param> or
    s.<field> = (<param>, ...) - else None."""
    body = list(node.body)
    if body and isinstance(body[0], ast.Expr) \
            and isinstance(body[0].value, ast.Constant) \
            and isinstance(body[0].value.value, str):
        body = body[1:]
    if len(body) != 1 or not isinstance(body[0], ast.Assign) \
            or len(body[0].targets) != 1 \
            or not is_s_attr(body[0].targets[0]):
        return None
    params = [a.arg for a in node.args.args]
    val = body[0].value
    if isinstance(val, ast.Name) and val.id in params:
        return (body[0].targets[0].attr, [val.id])
    if isinstance(val, ast.Tuple) and val.elts and all(
            isinstance(e, ast.Name) and e.id in params
            for e in val.elts):
        return (body[0].targets[0].attr, [e.id for e in val.elts])
    return None


def _setattr_decl_name(plan, stmt):
    """If stmt is the setattr statement that declared one of the
    plan's subcomponents, its attribute name; else None."""
    if not isinstance(stmt, ast.Expr) \
            or not isinstance(stmt.value, ast.Call):
        return None
    call = stmt.value
    if len(call.args) != 3 or not isinstance(call.args[1], ast.Constant) \
            or not isinstance(call.args[1].value, str):
        return None
    name = call.args[1].value
    decl = plan.info.subcomponents.get(name)
    if decl is not None and decl[2] is stmt:
        return name
    return None


def _is_caller_call(node):
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
        and node.func.id == "CallerIfcCL"


class ModelInfo:
    @classmethod
    def for_class(cls, klass):
        if klass not in _INFO_CACHE:
            _INFO_CACHE[klass] = cls(klass)
        return _INFO_CACHE[klass]

    def __init__(self, cls):
        self.cls = cls
        self.cls_name = cls.__name__
        self.module = sys.modules[cls.__module__]
        self.file = inspect.getsourcefile(cls)
        with open(self.file) as f:
            self.file_lines = f.read().splitlines()
        src_lines, self.class_start = inspect.getsourcelines(cls)
        tree = ast.parse("".join(src_lines))
        class_node = next(n for n in tree.body
                          if isinstance(n, ast.ClassDef))

        # Class-level constants (INVALID = -1 style; note -1 parses
        # as UnaryOp(USub, Constant), not a plain Constant).
        self.constants = {}
        for stmt in class_node.body:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 \
                    and isinstance(stmt.targets[0], ast.Name):
                v = stmt.value
                if isinstance(v, ast.UnaryOp) \
                        and isinstance(v.op, (ast.USub, ast.UAdd)) \
                        and isinstance(v.operand, ast.Constant) \
                        and isinstance(v.operand.value, (int, float)):
                    val = -v.operand.value if isinstance(v.op, ast.USub) \
                        else v.operand.value
                    self.constants[stmt.targets[0].id] = val
                elif isinstance(v, ast.Constant) \
                        and isinstance(v.value, (int, bool, str)):
                    self.constants[stmt.targets[0].id] = v.value

        construct = next((n for n in class_node.body
                          if isinstance(n, ast.FunctionDef)
                          and n.name == "construct"), None)
        self.construct = construct
        self.construct_stmts = list(construct.body) if construct \
            else []

        args = construct.args if construct is not None else None
        self.params = []        # (name, default_text or None)
        if args is not None:
            defaults = [None] * (len(args.args) - len(args.defaults)) \
                + list(args.defaults)
            for a, d in zip(args.args[1:], defaults[1:]):
                self.params.append(
                    (a.arg, ast.unparse(d) if d is not None else None))
            # Positional-or-keyword + kwonly params (SM uses plain
            # ones).
            for a, d in zip(args.kwonlyargs, args.kw_defaults):
                self.params.append(
                    (a.arg, ast.unparse(d) if d is not None else None))
        self.param_names = {p for p, _ in self.params}

        # Inheritance (Grill-fix 2026-11-30, cluster 1): plain class
        # methods, class-level blocks, and a construct that delegates
        # via super().construct(...) all live on base classes. Collect
        # qualifying bases (same package tree, source available; the
        # PyMTL3 library's own Component never qualifies).
        self._origin = {}
        self.bases = []
        top = cls.__module__.split(".")[0] if cls.__module__ else ""
        for base in cls.__mro__[1:]:
            if base is Component or base is object:
                continue
            bmod = base.__module__ or ""
            if top == "pymtl3" or not bmod \
                    or (bmod != cls.__module__
                        and bmod.split(".")[0] != top):
                continue
            try:
                inspect.getsourcefile(base)
            except Exception:
                continue
            self.bases.append(ModelInfo.for_class(base))
        # Constants: bases as fallback, own class wins (already set).
        for binfo in reversed(self.bases):
            for k, v in binfo.constants.items():
                self.constants.setdefault(k, v)
        # super().construct(...) delegation: the effective construct
        # is the base's statements followed by the subclass's own.
        self._super_call = None
        for stmt in self.construct_stmts:
            if _is_super_construct_call(stmt):
                self._super_call = stmt
                break
        if self._super_call is not None:
            for binfo in self.bases:
                if binfo.construct is not None:
                    merged = list(binfo.construct_stmts)
                    for stmt in merged:
                        self._note_origin(stmt, binfo)
                    merged += [s for s in self.construct_stmts
                               if s is not self._super_call]
                    self.construct_stmts = merged
                    if not self.params and binfo.params:
                        self.params = list(binfo.params)
                        self.param_names = set(binfo.param_names)
                    break

        self.fields = []        # (name, Assign stmt) in construct order
        self.port_fields = {}   # name -> stmt (InPort/OutPort)
        self.field_nodes = {}
        self.blocks = {}        # name -> (kind, FunctionDef)
        self.closures = {}      # name -> FunctionDef
        self.interfaces = {}    # ifc -> (method_ref, rdy_ref, stmt)
        self.caller_ports = {}  # name -> stmt
        self.connections = {}   # caller -> (sub_attr, callee_name)
        self.port_wirings = []  # (target chain, value chain, stmt):
                                # //= statements whose target is a
                                # SUBcomponent's port (parent-declared
                                # wiring, B4) - recorded raw; the
                                # Translator's resolve_wired_callers
                                # decides which are caller-port
                                # wirings and where they land
        self.ifc_array_decls = {}  # name -> raw interface-array decl
        self.callee_array_decls = {}  # name -> raw callee-array decl
        self.component_list_decls = {}  # name -> raw component-list
                                      # decl (T2): {"elt", "var",
                                      # "bound", "factory", "stmt"};
                                      # the loop shape (T2-b) adds
                                      # "loop_stmt" and "dyn"
        self.subcomponents = {}  # attr -> (cls_name, Call node, stmt)
        self.construct_imports = {}  # name -> object bound by an
        # import statement inside construct (rider P)
        self.subcomponent_candidates = {}  # attr -> [(cls_name, Call, stmt)]
        # Only for attrs assigned >= 2 distinct component classes
        # (config-selected subcomponents, T1); _build_plan selects
        # the candidate matching the elaborated instance's class.
        self.helper_aliases = {}  # attr -> closure name
        self.block_regs = set()  # attrs assigned a block closure
        self.class_blocks = {}   # name -> (kind, FunctionDef), class-level
        self.class_candidates = {}  # name -> FunctionDef, plain methods

        # Class-level definitions (own class, then bases in MRO
        # order; nearer definitions win). Block-decorated defs are
        # blocks; everything else is a plain-method CANDIDATE - it is
        # promoted into self.closures only when interpretation code
        # actually reaches it (Translator._promote_class_methods), so
        # TB-only methods like line_trace are never analyzed.
        for stmt in class_node.body:
            if not isinstance(stmt, ast.FunctionDef) \
                    or stmt.name == "construct":
                continue
            decos = _deco_names(stmt)
            if "update_ff" in decos:
                self.class_blocks.setdefault(
                    stmt.name, ("update_ff", stmt))
            elif "update_once" in decos or "update" in decos:
                self.class_blocks.setdefault(
                    stmt.name, ("update_once", stmt))
            else:
                self.class_candidates.setdefault(stmt.name, stmt)
        for binfo in self.bases:
            for name, (kind, node) in binfo.class_blocks.items():
                if name not in self.class_blocks \
                        and name not in self.class_candidates:
                    self.class_blocks[name] = (kind, node)
                    self._note_origin(node, binfo)
            for name, node in binfo.class_candidates.items():
                if name not in self.class_candidates \
                        and name not in self.class_blocks:
                    self.class_candidates[name] = node
                    self._note_origin(node, binfo)
        for name, (kind, node) in self.class_blocks.items():
            self.blocks.setdefault(name, (kind, node))

        self._collect_construct_imports()

        for stmt in self.construct_stmts:
            if isinstance(stmt, ast.FunctionDef):
                decos = {d.id for d in stmt.decorator_list
                         if isinstance(d, ast.Name)}
                if "update_once" in decos:
                    self.blocks[stmt.name] = ("update_once", stmt)
                elif "update_ff" in decos:
                    self.blocks[stmt.name] = ("update_ff", stmt)
                else:
                    self.closures[stmt.name] = stmt
            elif isinstance(stmt, ast.Assign):
                self._classify_assign(stmt)
            elif isinstance(stmt, ast.AugAssign):
                self._classify_augassign(stmt)
            elif isinstance(stmt, (ast.If, ast.For, ast.While,
                                   ast.Try)):
                # Fields and wiring assigned inside compound
                # construct statements (config-dependent branches,
                # per-port loops) register exactly like top-level
                # ones; _init_state emission still walks the
                # original statements.
                for sub in _nested_assign_stmts(stmt):
                    if isinstance(sub, ast.Assign):
                        self._classify_assign(sub)
                    else:
                        self._classify_augassign(sub)
                for sub in _nested_func_defs(stmt):
                    decos = {d.id for d in sub.decorator_list
                             if isinstance(d, ast.Name)}
                    if "update_once" in decos:
                        self.blocks[sub.name] = ("update_once", sub)
                    elif "update_ff" in decos:
                        self.blocks[sub.name] = ("update_ff", sub)
                    else:
                        self.closures[sub.name] = sub

        # setattr declarations of children and ports:
        # setattr(s, "name", ChildCL(...)) under any alias of s,
        # at any construct nesting depth.
        self._find_setattr_decls()

        # Parent-injected back-references (Sweep Grill 2 pattern A,
        # ruled (a) 2026-11-30): `object.__setattr__(child, "_x",
        # s.<ref>)` in construct declares a back-reference field on
        # the child, filled by the parent at build time - PyMTL3
        # forbids the plain assignment, so the setattr IS the
        # declaration. Recognized shapes: a direct s-chain target,
        # or a loop variable ranging over a tuple of s-chains.
        # Recorded as (target_chain, name, value_chain), chains
        # relative to this component.
        self.backrefs = []
        self._find_backrefs(self.construct_stmts, {})

        # Construct locals (for captured-local promotion): names
        # assigned anywhere in construct outside nested functions.
        self.local_assigns = {}
        for stmt in self.construct_stmts:
            if isinstance(stmt, ast.FunctionDef):
                continue
            for n in ast.walk(stmt):
                if isinstance(n, ast.Assign):
                    for t in n.targets:
                        if isinstance(t, ast.Name):
                            self.local_assigns.setdefault(
                                t.id, []).append(n)
                elif isinstance(n, (ast.For, ast.comprehension)):
                    for nm in assigned_names(n.target):
                        self.local_assigns.setdefault(nm, [])

        # Factory method=/rdy= bindings: method=_make_foo(args) calls
        # a construct-local factory whose returned closure is the
        # real method. Resolve each to a synthetic closure with the
        # factory's parameters substituted by the call-site arguments
        # (constants and plain names only - the capture is a
        # generation-time value). Unresolvable factories degrade to
        # the existing "bad" ref diagnostic.
        self.factories = {}
        self._resolve_factory_refs()
        self.extract_callee_arrays()
        self.extract_component_lists()

    def _find_backrefs(self, stmts, loop_vars):
        for stmt in stmts:
            if isinstance(stmt, ast.For) \
                    and isinstance(stmt.target, ast.Name) \
                    and isinstance(stmt.iter, (ast.Tuple, ast.List)):
                chains, ok = [], True
                for elt in stmt.iter.elts:
                    ch = _s_chain(elt)
                    if ch is None:
                        ok = False
                        break
                    chains.append(ch)
                if ok:
                    lv = dict(loop_vars)
                    lv[stmt.target.id] = chains
                    self._find_backrefs(stmt.body, lv)
                    self._find_backrefs(stmt.orelse, loop_vars)
                    continue
                self._find_backrefs(stmt.body, loop_vars)
                self._find_backrefs(stmt.orelse, loop_vars)
            elif isinstance(stmt, ast.If):
                self._find_backrefs(stmt.body, loop_vars)
                self._find_backrefs(stmt.orelse, loop_vars)
            elif isinstance(stmt, ast.Expr):
                self._match_backref(stmt.value, loop_vars)

    def _match_backref(self, node, loop_vars):
        if not isinstance(node, ast.Call) or len(node.args) != 3:
            return
        f = node.func
        if not (isinstance(f, ast.Attribute) and f.attr == "__setattr__"
                and isinstance(f.value, ast.Name)
                and f.value.id == "object"):
            return
        target, name_node, value = node.args
        if not (isinstance(name_node, ast.Constant)
                and isinstance(name_node.value, str)):
            return
        vchain = _s_chain(value)
        if vchain is None:
            return
        tchain = _s_chain(target)
        if tchain is not None:
            self.backrefs.append((tchain, name_node.value, vchain))
        elif isinstance(target, ast.Name) and target.id in loop_vars:
            for ch in loop_vars[target.id]:
                self.backrefs.append((ch, name_node.value, vchain))

    def _resolve_factory_refs(self):
        used = set()
        for ifc, (mref, rref, stmt) in list(self.interfaces.items()):
            resolved = []
            for kind, ref in (("method", mref), ("rdy", rref)):
                if ref is not None and ref[0] == "factory":
                    new_ref = self._resolve_factory(ifc, kind, ref[1])
                    if new_ref is not None:
                        used.add(ref[1].func.id)
                        resolved.append(new_ref)
                        continue
                    resolved.append(("bad", ref[1]))
                    continue
                resolved.append(ref)
            self.interfaces[ifc] = (resolved[0], resolved[1], stmt)
        for name in used:
            if name in self.closures:
                self.factories[name] = self.closures.pop(name)

    def _resolve_factory(self, ifc, kind, call):
        import copy as _copy
        fname = call.func.id
        fnode = self.closures.get(fname)
        if fnode is None or call.keywords and \
                any(k.arg is None for k in call.keywords):
            return None
        if any(isinstance(a, ast.Starred) for a in call.args):
            return None
        params = [a.arg for a in fnode.args.args] \
            + [a.arg for a in fnode.args.kwonlyargs]
        defaults = {}
        da = fnode.args.defaults
        for a, d in zip(fnode.args.args[len(fnode.args.args)
                                        - len(da):], da):
            defaults[a.arg] = d
        for a, d in zip(fnode.args.kwonlyargs, fnode.args.kw_defaults):
            if d is not None:
                defaults[a.arg] = d
        bindings = {}
        for name, val in zip(params, call.args):
            bindings[name] = val
        for kw in call.keywords:
            bindings[kw.arg] = kw.value
        for name in params:
            if name not in bindings:
                if name not in defaults:
                    return None
                bindings[name] = defaults[name]
        for val in bindings.values():
            if isinstance(val, ast.Constant):
                continue
            if isinstance(val, ast.Name):
                continue
            if isinstance(val, ast.Attribute):
                root = val
                while isinstance(root, ast.Attribute):
                    root = root.value
                if isinstance(root, ast.Name) and root.id != "s":
                    continue
            return None
        inner_defs = [n for n in fnode.body
                      if isinstance(n, ast.FunctionDef)]
        returns = [n.value for n in ast.walk(fnode)
                   if isinstance(n, ast.Return) and n.value is not None]
        if not returns:
            return None
        if len(inner_defs) == 1 and all(
                isinstance(r, ast.Name) and r.id == inner_defs[0].name
                for r in returns):
            inner = _copy.deepcopy(inner_defs[0])
            synth = f"{fname}__{ifc}" + ("__rdy" if kind == "rdy"
                                        else "")
            if synth in self.closures:
                return None
            inner.name = synth
            self._substitute(inner, bindings)
            self.closures[synth] = inner
            return ("fn", synth)
        lambdas = [r for r in returns if isinstance(r, ast.Lambda)]
        if len(lambdas) == len(returns) and len(lambdas) == 1:
            lam = _copy.deepcopy(lambdas[0])
            self._substitute(lam, bindings)
            return ("lambda", lam)
        return None

    @staticmethod
    def _substitute(node, bindings):
        """Replace free Name nodes in a factory's inner function with
        the call-site argument nodes. A name bound anywhere inside
        the inner function (parameter, assignment, loop target,
        nested def) is a local there, not the captured factory
        parameter, and is left alone - matching Python semantics."""
        import copy as _copy
        bound = set()
        args = node.args
        for a in list(args.args) + list(args.kwonlyargs):
            bound.add(a.arg)
        if args.vararg:
            bound.add(args.vararg.arg)
        if args.kwarg:
            bound.add(args.kwarg.arg)
        for n in ast.walk(node):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                bound.add(n.id)
            elif isinstance(n, ast.FunctionDef):
                bound.add(n.name)
                for a in list(n.args.args) + list(n.args.kwonlyargs):
                    bound.add(a.arg)
        todo = {k: v for k, v in bindings.items() if k not in bound}
        if not todo:
            return

        class Sub(ast.NodeTransformer):
            def visit_Name(self, n):
                if isinstance(n.ctx, ast.Load) and n.id in todo:
                    return _copy.deepcopy(todo[n.id])
                return n

        Sub().visit(node)

    def _register_subcomponent(self, attr, cls_name, val, stmt):
        """Record an s.<attr> = <Component>(...) declaration. When
        an attribute is assigned >= 2 DISTINCT component classes
        (a config-selected subcomponent, e.g. BPU's cpred_l2),
        keep every candidate: _build_plan selects the one matching
        the elaborated instance's class. The dict entry stays the
        last-assigned candidate, which is also the fallback when
        no instance (or no match) is available."""
        prev = self.subcomponents.get(attr)
        if prev is not None and prev[0] != cls_name:
            cands = self.subcomponent_candidates.get(attr)
            if cands is None:
                cands = self.subcomponent_candidates[attr] = [prev]
            if all(c[0] != cls_name for c in cands):
                cands.append((cls_name, val, stmt))
        self.subcomponents[attr] = (cls_name, val, stmt)

    def _classify_setattr(self, name, val, stmt):
        """Register a setattr(s, name, val) declaration the way
        _classify_assign registers the direct assignment form."""
        if isinstance(val, ast.Call) \
                and isinstance(val.func, ast.Name):
            if val.func.id == "CalleeIfcCL":
                kw = {k.arg: k.value for k in val.keywords}
                self.interfaces[name] = (
                    self._ref(kw.get("method")),
                    self._ref(kw.get("rdy")), stmt)
                return
            if val.func.id == "CallerIfcCL":
                self.caller_ports[name] = stmt
                return
            cls = self._callable_class(val.func)
            if cls is not None and issubclass(cls, Component):
                self._register_subcomponent(name, cls.__name__,
                                            val, stmt)

    def _find_setattr_decls(self):
        aliases = {"s"}

        def rec(node):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                 ast.ClassDef, ast.Lambda)):
                return
            if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                    and isinstance(node.targets[0], ast.Name) \
                    and isinstance(node.value, ast.Name) \
                    and node.value.id == "s":
                aliases.add(node.targets[0].id)
            if isinstance(node, ast.Expr) \
                    and isinstance(node.value, ast.Call):
                call = node.value
                is_setattr = (
                    isinstance(call.func, ast.Name)
                    and call.func.id == "setattr") or (
                    isinstance(call.func, ast.Attribute)
                    and call.func.attr == "__setattr__")
                if is_setattr and len(call.args) == 3 \
                        and isinstance(call.args[0], ast.Name) \
                        and call.args[0].id in aliases \
                        and isinstance(call.args[1], ast.Constant) \
                        and isinstance(call.args[1].value, str):
                    self._classify_setattr(call.args[1].value,
                                           call.args[2], node)
            for ch in ast.iter_child_nodes(node):
                rec(ch)

        for stmt in self.construct_stmts:
            rec(stmt)

    def _classify_assign(self, stmt):
        """Register one s.<attr> = ... construct assignment as an
        interface, caller port, subcomponent, block/helper alias, or
        state field. Used for top-level assignments and for ones
        nested in compound construct statements alike."""
        if len(stmt.targets) != 1 \
                or not isinstance(stmt.targets[0], ast.Attribute) \
                or not isinstance(stmt.targets[0].value, ast.Name) \
                or stmt.targets[0].value.id != "s":
            return
        attr = stmt.targets[0].attr
        val = stmt.value
        if isinstance(val, ast.Call) \
                and isinstance(val.func, ast.Name) \
                and val.func.id in ("InPort", "OutPort"):
            self.port_fields[attr] = stmt
        if isinstance(val, ast.Call) \
                and isinstance(val.func, ast.Name) \
                and val.func.id == "CalleeIfcCL":
            kw = {k.arg: k.value for k in val.keywords}
            self.interfaces[attr] = (
                self._ref(kw.get("method")),
                self._ref(kw.get("rdy")), stmt)
        elif isinstance(val, ast.Call) \
                and isinstance(val.func, ast.Name) \
                and val.func.id == "CallerIfcCL":
            self.caller_ports[attr] = stmt
        elif isinstance(val, ast.Call) \
                and self._callable_class(val.func) is not None \
                and issubclass(self._callable_class(val.func),
                               Component):
            sub_cls = self._callable_class(val.func)
            self._register_subcomponent(attr, sub_cls.__name__,
                                        val, stmt)
        elif isinstance(val, ast.Name) and val.id in self.blocks:
            self.block_regs.add(attr)
        elif isinstance(val, ast.Name) and val.id in self.closures:
            self.helper_aliases[attr] = val.id
        elif isinstance(val, ast.Attribute) \
                and isinstance(val.value, ast.Name) \
                and val.value.id == "s" \
                and val.attr in self.class_candidates:
            self.helper_aliases[attr] = val.attr
        elif attr not in self.field_nodes:
            self.fields.append((attr, stmt))
            self.field_nodes[attr] = stmt

    def extract_ifc_arrays(self):
        """Interface arrays (M3): an s.<F> assigned a list of
        CallerIfcCL interfaces in construct and wired element-wise
        with //= in construct is wiring, not state. Record the raw
        declaration (count expression, guards, wiring chains); the
        Plan resolves counts and targets against its bindings."""
        if getattr(self, "_ifc_extracted", False):
            return
        self._ifc_extracted = True
        decls, locals_, wiring = {}, {}, []

        def rec(node, loop_var, loop_bound, guards):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                 ast.ClassDef, ast.Lambda)):
                return
            if isinstance(node, ast.For) \
                    and isinstance(node.target, ast.Name):
                bound = None
                it = node.iter
                if isinstance(it, ast.Call) \
                        and isinstance(it.func, ast.Name) \
                        and it.func.id == "range" and it.args:
                    bound = it.args[0]
                for ch in node.body:
                    rec(ch, node.target.id, bound, guards)
                for ch in node.orelse:
                    rec(ch, loop_var, loop_bound, guards)
                return
            if isinstance(node, ast.If):
                for ch in node.body:
                    rec(ch, loop_var, loop_bound, guards + [node.test])
                for ch in node.orelse:
                    rec(ch, loop_var, loop_bound, guards)
                return
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                t = node.targets[0]
                if isinstance(t, ast.Name) \
                        and isinstance(node.value, (ast.Tuple, ast.List)):
                    chains = [_chain_of(e) for e in node.value.elts]
                    if chains and all(c and c[0] == ("s",)
                                      for c in chains):
                        locals_[t.id] = [c[1] for c in chains]
                if isinstance(t, ast.Attribute) \
                        and isinstance(t.value, ast.Name) \
                        and t.value.id == "s":
                    v, cnt, ok = node.value, None, False
                    if isinstance(v, ast.ListComp) \
                            and len(v.generators) == 1 \
                            and _is_caller_call(v.elt):
                        it = v.generators[0].iter
                        if isinstance(it, ast.Call) \
                                and isinstance(it.func, ast.Name) \
                                and it.func.id == "range" and it.args:
                            cnt, ok = it.args[0], True
                    elif isinstance(v, ast.List) and v.elts and all(
                            _is_caller_call(e) for e in v.elts):
                        cnt, ok = ("litcount", len(v.elts)), True
                    if ok:
                        decls[t.attr] = {"count": cnt, "guards": guards}
            if isinstance(node, ast.AugAssign) \
                    and isinstance(node.op, ast.FloorDiv) \
                    and isinstance(node.target, ast.Subscript) \
                    and is_s_attr(node.target.value):
                sl = node.target.slice
                spec = None
                if isinstance(sl, ast.Constant) \
                        and isinstance(sl.value, int):
                    spec = ("lit", sl.value)
                elif isinstance(sl, ast.Name) \
                        and loop_var is not None and sl.id == loop_var:
                    spec = ("loop", loop_bound)
                ch = _chain_of(node.value)
                if spec is not None and ch is not None:
                    wiring.append((node.target.value.attr, spec, ch))
            for ch in ast.iter_child_nodes(node):
                rec(ch, loop_var, loop_bound, guards)

        for stmt in self.construct_stmts:
            rec(stmt, None, None, [])
        for name, d in decls.items():
            w = [(spec, ch) for (f2, spec, ch) in wiring if f2 == name]
            if w:
                d = dict(d)
                d["wiring"] = w
                d["locals"] = locals_
                self.ifc_array_decls[name] = d

    def _component_call(self, node):
        """The Component subclass a call node constructs, or None."""
        if not isinstance(node, ast.Call):
            return None
        cls = self._callable_class(node.func)
        if isinstance(cls, type) and issubclass(cls, Component):
            return cls
        return None

    def extract_component_lists(self):
        """Component lists (T2): an s.<F> assigned a list of
        component instances built by a visible per-element
        construction call - a construct-local factory returning a
        list comprehension / literal list of component calls, or
        such a comprehension / list assigned directly - is a fixed
        collection of child components, not state. The Fetch loop
        shape (T2-b) - a construct loop that constructs each
        element into a local, optionally registers it by a
        f-string setattr over the loop variable, and appends it
        to s.<F> - reduces to the same declaration: the loop is
        the factory, spread over statements. Record the raw
        declaration (element call template, loop variable, range
        bound, factory name); the Plan resolves the count and the
        per-element bindings against the elaborated instance
        (Translator._resolve_component_lists). A list whose
        per-element call nodes cannot be recovered (built from
        pre-built variables, returned by an opaque helper) is not
        recorded - the mechanism never guesses."""
        if getattr(self, "_clist_extracted", False):
            return
        self._clist_extracted = True

        def elt_shape(value):
            """(var, bound, elt) for a component-list expression:
            var is the comprehension variable (None for a literal
            list), bound the range-bound expression (or
            ("litcount", n)), elt the element call template (or
            the list of per-element calls). None otherwise."""
            if isinstance(value, ast.ListComp) \
                    and len(value.generators) == 1:
                gen = value.generators[0]
                it = gen.iter
                if not isinstance(gen.target, ast.Name) or gen.ifs:
                    return None
                if not (isinstance(it, ast.Call)
                        and isinstance(it.func, ast.Name)
                        and it.func.id == "range"
                        and len(it.args) == 1):
                    return None
                if self._component_call(value.elt) is not None:
                    return (gen.target.id, it.args[0], value.elt)
                return None
            if isinstance(value, ast.List) and value.elts and all(
                    self._component_call(e) is not None
                    for e in value.elts):
                return (None, ("litcount", len(value.elts)),
                        list(value.elts))
            return None

        def loop_shape(node):
            """(list name, decl) when node is the Fetch loop shape:
            for <v> in range(<bound>): <local> = <Cls>(...) -
            optionally setattr(s, f"<pre>{<v>}<suf>", <local>) -
            s.<L>.append(<local>), with no other statements in the
            loop body. The setattr, when present, must name the
            element by the gentime-foldable f-string over the loop
            variable (its (prefix, suffix) is recorded as the
            list's dynamic-name pattern); a setattr of the element
            under any other name, a second construction, or any
            further statement makes the loop something else -
            its statements could not all be the declaration, and
            the shape is not recorded."""
            if not isinstance(node, ast.For) or node.orelse \
                    or not isinstance(node.target, ast.Name):
                return None
            var = node.target.id
            it = node.iter
            if not (isinstance(it, ast.Call)
                    and isinstance(it.func, ast.Name)
                    and it.func.id == "range" and len(it.args) == 1):
                return None
            local = elt = dyn = app = None
            for st in node.body:
                if isinstance(st, ast.Assign) \
                        and len(st.targets) == 1 \
                        and isinstance(st.targets[0], ast.Name) \
                        and self._component_call(st.value) is not None:
                    if elt is not None:
                        return None
                    local, elt = st.targets[0].id, st.value
                elif isinstance(st, ast.Expr) \
                        and isinstance(st.value, ast.Call) \
                        and isinstance(st.value.func, ast.Name) \
                        and st.value.func.id == "setattr" \
                        and len(st.value.args) == 3 \
                        and isinstance(st.value.args[0], ast.Name) \
                        and st.value.args[0].id == "s" \
                        and isinstance(st.value.args[2], ast.Name) \
                        and st.value.args[2].id == local:
                    d = _fstring_var_pattern(st.value.args[1], var)
                    if d is None or dyn is not None:
                        return None
                    dyn = d
                elif isinstance(st, ast.Expr) \
                        and isinstance(st.value, ast.Call) \
                        and isinstance(st.value.func, ast.Attribute) \
                        and st.value.func.attr == "append" \
                        and is_s_attr(st.value.func.value) \
                        and len(st.value.args) == 1 \
                        and isinstance(st.value.args[0], ast.Name) \
                        and st.value.args[0].id == local:
                    if app is not None:
                        return None
                    app = st.value.func.value.attr
                else:
                    return None
            if elt is None or app is None:
                return None
            return app, {"elt": elt, "var": var, "bound": it.args[0],
                         "factory": None, "stmt": node,
                         "loop_stmt": node, "dyn": dyn}

        def rec(node):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                 ast.ClassDef, ast.Lambda)):
                return
            if isinstance(node, ast.For):
                got = loop_shape(node)
                if got is not None:
                    lname, decl = got
                    if lname not in self.component_list_decls:
                        self.component_list_decls[lname] = decl
            if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                    and is_s_attr(node.targets[0]):
                name = node.targets[0].attr
                if name not in self.component_list_decls:
                    value, factory = node.value, None
                    shape = elt_shape(value)
                    if shape is None and isinstance(value, ast.Call) \
                            and isinstance(value.func, ast.Name) \
                            and value.func.id in self.closures \
                            and not value.args and not value.keywords:
                        # A construct-local factory: dig into its
                        # body for the returned list expression.
                        fnode = self.closures[value.func.id]
                        body = list(fnode.body)
                        if body and isinstance(body[0], ast.Expr) \
                                and isinstance(body[0].value,
                                               ast.Constant) \
                                and isinstance(body[0].value.value,
                                               str):
                            body = body[1:]
                        if len(body) == 1 \
                                and isinstance(body[0], ast.Return) \
                                and body[0].value is not None:
                            shape = elt_shape(body[0].value)
                            if shape is not None:
                                factory = value.func.id
                    if shape is not None:
                        var, bound, elt = shape
                        self.component_list_decls[name] = {
                            "elt": elt, "var": var, "bound": bound,
                            "factory": factory, "stmt": node}
            for ch in ast.iter_child_nodes(node):
                rec(ch)

        for stmt in self.construct_stmts:
            rec(stmt)

    def extract_callee_arrays(self):
        """Callee interface arrays (gap-2): an s.<F> assigned a list
        of CalleeIfcCL interfaces in construct - a comprehension
        over range(...) (one or two dimensions) or a literal list -
        is a family of callee ports, not state. Record the raw
        declaration (dimension variables and bounds, the element
        CalleeIfcCL call template, guard Ifs); the Plan resolves
        counts and registers one interface per element, named
        <F>_<i> or <F>_<i>_<j> - the names the setattr form used
        to synthesize."""
        if getattr(self, "_callee_extracted", False):
            return
        self._callee_extracted = True

        def is_callee_call(node):
            return isinstance(node, ast.Call) \
                and isinstance(node.func, ast.Name) \
                and node.func.id == "CalleeIfcCL"

        def range_dim(gen):
            it = gen.iter
            if isinstance(it, ast.Call) \
                    and isinstance(it.func, ast.Name) \
                    and it.func.id == "range" and len(it.args) == 1 \
                    and isinstance(gen.target, ast.Name) \
                    and not gen.ifs:
                return (gen.target.id, it.args[0])
            return None

        def match(value):
            """(dims, elt_call or elt_calls) for a callee-array
            list expression, else None. dims entries are
            (var_name, bound_expr) or ("litcount", n)."""
            if isinstance(value, ast.ListComp) \
                    and len(value.generators) == 1:
                d0 = range_dim(value.generators[0])
                if d0 is None:
                    return None
                elt = value.elt
                if is_callee_call(elt):
                    return ([d0], elt)
                if isinstance(elt, ast.ListComp) \
                        and len(elt.generators) == 1:
                    d1 = range_dim(elt.generators[0])
                    if d1 is not None and is_callee_call(elt.elt):
                        return ([d0, d1], elt.elt)
                return None
            if isinstance(value, ast.List) and value.elts \
                    and all(is_callee_call(e) for e in value.elts):
                return ([("litcount", len(value.elts))],
                        list(value.elts))
            return None

        def rec(node, guards):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                 ast.ClassDef, ast.Lambda)):
                return
            if isinstance(node, ast.If):
                for ch in node.body:
                    rec(ch, guards + [node.test])
                for ch in node.orelse:
                    rec(ch, guards)
                return
            if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                    and is_s_attr(node.targets[0]):
                m = match(node.value)
                if m is not None:
                    name = node.targets[0].attr
                    if name not in self.callee_array_decls:
                        self.callee_array_decls[name] = {
                            "dims": m[0], "elt": m[1],
                            "guards": guards, "stmt": node}
            for ch in ast.iter_child_nodes(node):
                rec(ch, guards)

        for stmt in self.construct_stmts:
            rec(stmt, [])

    def _classify_augassign(self, stmt):
        if isinstance(stmt.op, ast.FloorDiv) \
                and isinstance(stmt.target, ast.Attribute) \
                and isinstance(stmt.target.value, ast.Name) \
                and stmt.target.value.id == "s" \
                and isinstance(stmt.value, ast.Attribute) \
                and isinstance(stmt.value.value, ast.Attribute) \
                and isinstance(stmt.value.value.value, ast.Name) \
                and stmt.value.value.value.id == "s":
            self.connections[stmt.target.attr] = (
                stmt.value.value.attr, stmt.value.attr)
            return
        if isinstance(stmt.op, ast.FloorDiv):
            tchain = _s_chain(stmt.target)
            vchain = _s_chain(stmt.value)
            if tchain is not None and vchain is not None \
                    and len(tchain) >= 2 and len(vchain) >= 1:
                # B4: a wiring declared on a descendant's port -
                # s.<sub...>.<port> //= s.<...>. Recorded raw
                # (signals and interface-array elements also
                # match the shape); resolution in the Translator
                # keeps only caller-port targets it can land.
                self.port_wirings.append((tchain, vchain, stmt))

    def module_names(self):
        """Names visible to this class's bodies: its own module's
        namespace plus every qualifying base class's module (bodies
        inherited from a base resolve names where they were
        written)."""
        if not hasattr(self, "_module_names"):
            names = set()
            for info in [self] + self.bases:
                names |= set(info.module.__dict__)
                for b in info.bases:
                    names |= set(b.module.__dict__)
            self._module_names = names
        return self._module_names

    def module_lookup(self, name, default=None):
        if name in self.module.__dict__:
            return self.module.__dict__[name]
        for binfo in self.bases:
            if name in binfo.module.__dict__:
                return binfo.module.__dict__[name]
        return default

    def merged_namespace(self):
        ns = {}
        for binfo in reversed(self.bases):
            ns.update(binfo.module.__dict__)
        ns.update(self.module.__dict__)
        return ns

    def _collect_construct_imports(self):
        """Rider P: names bound by import statements INSIDE
        construct (e.g. IEW's `from .phys_reg_file_cl import
        PhysRegFileCL` immediately before the construction).
        _callable_class resolves a construction's callee name only
        through the module __dict__ and the bases' modules, so a
        class imported in construct was invisible: the assignment
        fell through to a state field and the child never became
        a subcomponent - no plan, and its schedule entries had
        nothing to bind to. Resolve each bound name here, against
        this class's own package for relative imports; a failed
        resolution is skipped (the name stays unresolvable,
        exactly as before). The walk covers the merged construct
        body, so imports in a base's construct are collected by
        the subclass that merges it as well."""
        for stmt in self.construct_stmts:
            for node in ast.walk(stmt):
                if isinstance(node, ast.ImportFrom):
                    mod_name = "." * node.level + (node.module or "")
                    try:
                        mod = importlib.import_module(
                            mod_name,
                            package=self.module.__package__)
                    except Exception:
                        continue
                    for alias in node.names:
                        if alias.name == "*":
                            continue
                        obj = getattr(mod, alias.name, None)
                        if obj is not None:
                            self.construct_imports[
                                alias.asname or alias.name] = obj
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        try:
                            mod = importlib.import_module(alias.name)
                        except Exception:
                            continue
                        if alias.asname:
                            self.construct_imports[alias.asname] = mod
                        else:
                            top = alias.name.split(".")[0]
                            self.construct_imports.setdefault(
                                top, sys.modules.get(top, mod))

    def _callable_class(self, func_node):
        if isinstance(func_node, ast.Name):
            obj = self.module.__dict__.get(func_node.id)
            if isinstance(obj, type):
                return obj
            # Names in merged base-construct statements resolve in
            # the base's module.
            for binfo in self.bases:
                obj = binfo.module.__dict__.get(func_node.id)
                if isinstance(obj, type):
                    return obj
            # Rider P: a name bound by an import inside construct
            # (this class's collection walks the merged body; the
            # bases' own collections cover their unmerged path).
            obj = self.construct_imports.get(func_node.id)
            if isinstance(obj, type):
                return obj
            for binfo in self.bases:
                obj = binfo.construct_imports.get(func_node.id)
                if isinstance(obj, type):
                    return obj
            return None
        if isinstance(func_node, ast.Attribute):
            base = self._callable_class(func_node.value) \
                if isinstance(func_node.value, ast.Name) else None
            if base is not None:
                return getattr(base, func_node.attr, None)
            obj = self.module.__dict__.get(
                func_node.value.id) if isinstance(func_node.value,
                                                  ast.Name) else None
            if obj is not None:
                return getattr(obj, func_node.attr, None)
        return None

    @staticmethod
    def _ref(node):
        if node is None:
            return None
        if isinstance(node, ast.Name):
            return ("fn", node.id)
        if isinstance(node, ast.Lambda):
            return ("lambda", node)
        if isinstance(node, ast.Attribute) \
                and isinstance(node.value, ast.Name) \
                and node.value.id == "s":
            # method=s._foo: a plain class method (cluster 1 ruling).
            return ("fn", node.attr)
        if isinstance(node, ast.Call) \
                and isinstance(node.func, ast.Name):
            # method=_make_foo(...): a construct-local factory whose
            # returned closure is the method (resolved post-pass).
            return ("factory", node)
        return ("bad", node)

    def model_line(self, node, end=False):
        rel = node.end_lineno if end else node.lineno
        origin = self._origin.get(id(node))
        start = origin[0] if origin else self.class_start
        return start + rel - 1

    def source_text(self, line, end=None, node=None):
        end = end or line
        origin = self._origin.get(id(node)) if node is not None \
            else None
        lines = origin[1] if origin else self.file_lines
        return "\n".join(lines[line - 1:end])

    def file_of(self, node):
        origin = self._origin.get(id(node)) if node is not None \
            else None
        return origin[2] if origin else self.file

    def _note_origin(self, node, other):
        """Record that node's source lives in another ModelInfo's
        file (inherited construct statements, base-class methods),
        so diagnostics and the line map point at the defining file."""
        origin = (other.class_start, other.file_lines, other.file)
        for n in ast.walk(node):
            self._origin[id(n)] = origin


# ----------------------------------------------------------------------
# Dataclass analysis
# ----------------------------------------------------------------------

def _fstring_escape(text, delim):
    """Escape literal f-string text for hand emission under the
    chosen delimiter: backslashes, braces (doubled), the
    delimiter itself, and control characters."""
    out = []
    for ch in text:
        if ch == "\\":
            out.append("\\\\")
        elif ch == "{":
            out.append("{{")
        elif ch == "}":
            out.append("}}")
        elif delim is not None and ch == delim:
            out.append("\\" + delim)
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif ord(ch) < 32 or ord(ch) == 127:
            out.append("\\x%02x" % ord(ch))
        else:
            out.append(ch)
    return "".join(out)


def _fstring_spec_text(spec, delim):
    """The body of a FormattedValue's format spec (itself a
    JoinedStr): literal parts escaped as f-string text, nested
    formatted values emitted recursively."""
    out = []
    for p in spec.values:
        if isinstance(p, ast.Constant):
            out.append(_fstring_escape(str(p.value), delim))
        elif isinstance(p, ast.FormattedValue):
            out.append(_fstring_value_text(p, delim))
    return "".join(out)


def _fstring_value_text(p, delim):
    s = "{" + ast.unparse(p.value)
    if p.conversion and p.conversion != -1:
        s += "!" + chr(p.conversion)
    if p.format_spec is not None:
        s += ":" + _fstring_spec_text(p.format_spec, delim)
    return s + "}"


def _emit_fstring(node):
    """Hand-emit one JoinedStr with a delimiter Codon's
    pre-PEP-701 f-string grammar accepts: '"' when any literal
    part or formatted expression carries a single quote, else
    '\''. None when a formatted expression contains the chosen
    delimiter itself (no safe hand emission; the in-tree
    census has no such case)."""
    needs_dq = False
    for p in ast.walk(node):
        if isinstance(p, ast.Constant) and "'" in str(p.value):
            needs_dq = True
        elif isinstance(p, ast.FormattedValue) \
                and "'" in ast.unparse(p.value):
            needs_dq = True
    delim = '"' if needs_dq else "'"
    for p in ast.walk(node):
        if isinstance(p, ast.FormattedValue) \
                and delim in ast.unparse(p.value):
            return None
    out = ["f", delim]
    for p in node.values:
        if isinstance(p, ast.Constant):
            out.append(_fstring_escape(str(p.value), delim))
        elif isinstance(p, ast.FormattedValue):
            out.append(_fstring_value_text(p, delim))
    out.append(delim)
    return "".join(out)


def _fstring_unsafe(node):
    """A JoinedStr is unsafe (B1) when CPython 3.12's unparser
    keeps the '\'' delimiter while some formatted expression's
    unparsed form contains a single quote (a subscript key or a
    string literal): the result is a PEP-701 f-string, legal
    Python >= 3.12 and a syntax error to Codon, whose f-string
    grammar is pre-PEP-701. When a literal part carries a
    single quote the unparser already switches to '"' and the
    text is Codon-legal, so the check reads the delimiter the
    unparser actually chose."""
    u = ast.unparse(node)
    if not (u.startswith("f'") or u.startswith("F'")):
        return False
    return any(
        isinstance(p, ast.FormattedValue)
        and "'" in ast.unparse(p.value)
        for p in ast.walk(node))


def _unparse_stmt(st):
    """Unparse one emitted body statement. A statement carrying
    an unsafe JoinedStr (B1) goes through a placeholder splice:
    each unsafe f-string is replaced by a unique placeholder
    name before unparse and the hand-emitted f-string is
    spliced back into the unparsed text, so every other part
    of the statement is byte-identical to plain unparse.
    Statements without an unsafe f-string return plain
    ast.unparse unchanged."""
    if not any(isinstance(n, ast.JoinedStr) and _fstring_unsafe(n)
               for n in ast.walk(st)):
        return ast.unparse(st)
    repl = {}

    class _Sub(ast.NodeTransformer):
        def visit_JoinedStr(self, node):
            if _fstring_unsafe(node):
                text = _emit_fstring(node)
                if text is not None:
                    key = f"__codon_fstr_{len(repl)}__"
                    repl[key] = text
                    return ast.Name(id=key, ctx=ast.Load())
            return self.generic_visit(node)

    st = _Sub().visit(copy.deepcopy(st))
    if not repl:
        return ast.unparse(st)
    text = ast.unparse(st)
    for k, v in repl.items():
        text = text.replace(k, v)
    return text


def _unquote_fwd(text):
    """A quoted forward reference in INNER position: the
    string's content is the annotation it names. ast.unparse
    renders a string annotation with its quotes, so
    Optional["MemUopType"] arrives as Optional['MemUopType']
    and the Optional arm's slice is the quoted name - which
    classifies UNKNOWN, losing the declared shape entirely
    (COMPANION link 5: FUCompleteBundle's
    Optional["MemUopType"] fell back to the bare int = None
    fiction). Only the inner position unquotes: a WHOLE
    annotation that is a quoted name stays UNKNOWN, as at
    baseline - FUOperandReq's uop_type: "MemUopType" is
    typed by producer evidence (Optional[int]), and
    declaring it from the name alone would anchor the field
    to the bare scalar its None default contradicts."""
    text = text.strip()
    if len(text) >= 2 and text[0] in "'\"" \
            and text[-1] == text[0]:
        try:
            inner = ast.literal_eval(text)
        except Exception:
            inner = None
        if isinstance(inner, str):
            return inner
    return text


def annotation_type(text):
    text = text.strip()
    simple = {"int": INT, "bool": BOOL, "str": STR, "float": FLOAT}
    if text in simple:
        return simple[text]
    if text in ("List", "list"):
        return ("list", UNKNOWN)
    if text in ("Dict", "dict"):
        return ("dict", UNKNOWN, UNKNOWN)
    if text in ("Tuple", "tuple"):
        # A bare tuple annotation names no element types and no
        # arity: the dialect's tuple kind carrying a single
        # UNKNOWN element (the c5 bare-List/Dict precedent - the
        # kind is preserved; the unknown part yields no
        # field-table leaves and defaults at emission). Before
        # this arm the fall-through below classified it
        # ("dataclass", "tuple") and dc_leaves died on the
        # lookup (the MMUCL crash, mmu_cl.py _WalkState).
        return ("tuple", (UNKNOWN,))
    if text in ("Set", "set", "FrozenSet", "frozenset",
                "Any", "object"):
        # The dialect has no set type at all, and Any/object
        # name no shape: UNKNOWN is the honest classification
        # (the quoted-forward-reference precedent - the field is
        # skipped by the field-table walk, never resolved as a
        # phantom dataclass). The pyisa-seam payload fields
        # (inst: Any / inst: object) classify here.
        return UNKNOWN
    if text.startswith("Optional[") and text.endswith("]"):
        inner = annotation_type(
            _unquote_fwd(text[len("Optional["):-1]))
        return ("optional", inner) if inner != UNKNOWN else UNKNOWN
    if text.startswith("List[") and text.endswith("]"):
        inner = annotation_type(
            _unquote_fwd(text[len("List["):-1]))
        return ("list", inner) if inner != UNKNOWN else UNKNOWN
    if text.startswith("Tuple[") and text.endswith("]"):
        inner = text[len("Tuple["):-1]
        parts, depth, last = [], 0, 0
        for i, ch in enumerate(inner):
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
            elif ch == "," and depth == 0:
                parts.append(inner[last:i])
                last = i + 1
        parts.append(inner[last:])
        ts = [annotation_type(p) for p in parts]
        if ts and UNKNOWN not in ts:
            return ("tuple", tuple(ts))
        return UNKNOWN
    if text.startswith("Dict[") and text.endswith("]"):
        inner = text[len("Dict["):-1]
        depth, split = 0, None
        for i, ch in enumerate(inner):
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
            elif ch == "," and depth == 0:
                split = i
                break
        if split is not None:
            k = annotation_type(inner[:split])
            v = annotation_type(inner[split + 1:])
            if k != UNKNOWN and v != UNKNOWN:
                return ("dict", k, v)
        return UNKNOWN
    if text.replace("_", "").isalnum():
        return ("dataclass", text)
    return UNKNOWN


def _resolve_whole_quoted(text, module):
    """B10: a WHOLE annotation that is a quoted name (a genuine
    forward reference - the class is defined later in the same
    module) classifies as the dataclass it names, but only when
    the name, read in the defining module's own namespace,
    resolves to a dataclass class. A quoted name resolving to
    anything else (an Enum - the FUOperandReq uop_type
    precedent, a scalar, an unknown name) keeps the baseline
    UNKNOWN: those fields are typed by producer evidence, and
    declaring them from the name alone would anchor them
    wrong. Returns the Type or None."""
    if module is None:
        return None
    inner = _unquote_fwd(text)
    if inner == text.strip():
        return None
    if not inner.replace("_", "").isalnum():
        return None
    obj = module.__dict__.get(inner)
    if isinstance(obj, type) and dc_mod.is_dataclass(obj):
        return ("dataclass", inner)
    if inner == "VecBits" and isinstance(obj, type) \
            and hasattr(obj, "get_element") \
            and hasattr(obj, "set_element"):
        # V-0: pyisa's VecBits is a plain class, not a
        # dataclass, so the arm above misses it - but a
        # quoted "VecBits" field is the vector value type,
        # materialized in engines by the translator's own
        # mirror (see _vecbits_mirror_lines).  The duck
        # check keeps the exception to the one class that
        # carries the element surface.
        return ("dataclass", "VecBits")
    return None


def _enum_scalar_type(obj):
    """The compiled representation of an Enum class's members: the
    scalar type of their values, or None when obj is not an Enum
    class with uniform scalar values. Stage F's fold unwraps a
    member ACCESS to its .value literal; a member stored into a
    field lands as exactly that value."""
    if not (isinstance(obj, type) and issubclass(obj, enum_mod.Enum)):
        return None
    vals = [m.value for m in obj]
    if not vals:
        return None
    if all(isinstance(v, bool) for v in vals):
        return BOOL
    if all(isinstance(v, int) for v in vals):
        return INT
    if all(isinstance(v, str) for v in vals):
        return STR
    return None


def _fold_enum_field_type(t, module):
    """S-B2 rider 2 (plain-Enum field materialization): a dataclass
    field whose declared type names a plain Enum (or an Optional
    of one) is typed by the enum's VALUE type - the stage-F fold's
    field-surface dual. Without the fold the field classifies as
    ("dataclass", name) and the mirror emits the enum's name with
    no definition anywhere (an Enum is not a dataclass, so no
    DataclassInfo materializes it) and the engine cannot build:
    IQIssueReq.uop_type: Optional[MemUopType] was the proven
    instance. Resolution reads the name the model itself declared,
    in the home module's namespace - a declaration read, not an
    inference across components."""
    if module is None or not isinstance(t, tuple):
        return t
    if len(t) == 2 and t[0] == "dataclass":
        st = _enum_scalar_type(module.__dict__.get(t[1]))
        return st if st is not None else t
    if len(t) == 2 and t[0] == "optional":
        inner = _fold_enum_field_type(t[1], module)
        if inner != t[1]:
            return ("optional", inner)
    return t


# The checked-in configuration's VLEN (pyisa's
# isa_config), used when no generated static-ISA tables
# module has been imported into this process.  The tables
# module's SB_VLEN - the same config value, carried
# through the abi stamp - wins whenever one is loaded.
_VEC_VLEN_FALLBACK = 128
_vec_width_cache = None


def _vec_width():
    """VLEN for compiled-land vector widths (the VecBits
    mirror's Int width, the VecValue fold's width).  Sourced
    from a loaded generated static-ISA tables module's
    SB_VLEN (pyisa's isa_config value via the abi stamp);
    two loaded tables modules that disagree refuse
    generation - a width is a configuration fact, not a
    per-engine choice.  With no tables module loaded, the
    checked-in configuration's value is the fallback."""
    global _vec_width_cache
    if _vec_width_cache is not None:
        return _vec_width_cache
    found = None
    for mod in list(sys.modules.values()):
        if mod is None:
            continue
        if not getattr(mod, "__name__", "").endswith(
                "static_isa_tables"):
            continue
        v = getattr(mod, "SB_VLEN", None)
        if isinstance(v, int) and not isinstance(v, bool):
            if found is not None and found != v:
                raise RuntimeError(
                    "gen_engine: static-ISA tables modules "
                    f"disagree on SB_VLEN ({found} vs {v})")
            found = v
    _vec_width_cache = found if found is not None \
        else _VEC_VLEN_FALLBACK
    return _vec_width_cache


def _fold_vec_alias(t, module):
    """V-0: a dataclass field annotated with the VecValue
    alias (compute_result_ifc's name for a full vector
    value - a plain int in Python land) is typed
    ("vecvalue", VLEN): the mirror emits Int[VLEN], so the
    compiled dialect arm's lane assembly lands in a field
    wide enough to hold it (an i64 field would truncate
    the assembly's high lane silently).  Resolution reads
    the name in the defining module's namespace and checks
    it IS the int alias - a declaration read, like the
    enum fold beside it."""
    if module is None or not isinstance(t, tuple):
        return t
    if len(t) == 2 and t[0] == "dataclass" and t[1] == "VecValue":
        if module.__dict__.get("VecValue") is int:
            return ("vecvalue", _vec_width())
        return t
    if len(t) == 2 and t[0] == "optional":
        inner = _fold_vec_alias(t[1], module)
        if inner != t[1]:
            return ("optional", inner)
    return t


def _vec_call_fold_module(module):
    """V-2.5c: the VecValue CALL form - source `VecValue(x)`
    is the widening conversion the alias names (int(x) in
    Python land); its compiled form is the Int[VLEN]
    conversion. The fold applies only where the name in
    the body's home module IS the int alias - the same
    declaration read as _fold_vec_alias."""
    return module is not None \
        and module.__dict__.get("VecValue") is int


# The VecBits mirror (V-0): the compiled form of pyisa's
# VecBits, emitted into an engine ahead of the dataclasses
# when a reachable dataclass carries a VecBits field.  The
# shape is the probe-verified one (an Int[VLEN] value plus
# the vlen/sew the Python class carries; element access is
# the shift/mask algebra over the value).  Widths come
# from _vec_width() - the configuration of record, never
# a literal at a use site.
_VECBITS_MIRROR = '''
class VecBits:
    _value: Int[{W}]
    _vlen: int
    _sew: int

    def __init__(self, value: Int[{W}] = Int[{W}](0), vlen: int = {W}, sew: int = 8):
        self._value = value
        self._vlen = vlen
        self._sew = sew

    def get_element(self, i: int, sew: Optional[int] = None) -> int:
        s = self._sew if sew is None else sew
        return int((self._value >> (i * s)) & Int[{W}]((1 << s) - 1))

    def set_element(self, i: int, val: int, sew: Optional[int] = None):
        s = self._sew if sew is None else sew
        mask = (1 << s) - 1
        self._value = (self._value & ~(Int[{W}](mask) << (i * s))) | (Int[{W}](val & mask) << (i * s))

    @property
    def value(self) -> Int[{W}]:
        return self._value

    @value.setter
    def value(self, v: Int[{W}]):
        self._value = v

    def to_list(self, sew: Optional[int] = None) -> List[int]:
        s = self._sew if sew is None else sew
        return [self.get_element(i, s) for i in range(self._vlen // s)]

    @staticmethod
    def from_list(elements: List[int], vlen: int = {W}, sew: int = 8) -> VecBits:
        vb = VecBits(Int[{W}](0), vlen, sew)
        for i in range(len(elements)):
            if i * sew < vlen:
                vb.set_element(i, elements[i], sew)
        return vb

    def __int__(self) -> int:
        return int(self._value)

    def __eq__(self, other: VecBits) -> bool:
        return self._value == other._value and self._vlen == other._vlen

'''


def _vecbits_mirror_lines(width):
    return _VECBITS_MIRROR.replace("{W}", str(width)).splitlines()


class DataclassInfo:
    def __init__(self, cls):
        self.cls = cls
        self.name = cls.__name__
        self.module = sys.modules[cls.__module__]
        self.file = inspect.getsourcefile(cls)
        with open(self.file) as f:
            self.file_lines = f.read().splitlines()
        src_lines, self.class_start = inspect.getsourcelines(cls)
        tree = ast.parse("".join(src_lines))
        class_node = next(n for n in tree.body
                          if isinstance(n, ast.ClassDef))
        self.fields = []        # (name, Type, default_text or None)
        self.factory_fields = set()  # names whose default came
                                # from a default_factory (BL-2 M1)
        self.python_only_fields = set()  # names whose field()
                                # metadata carries the
                                # codon_cl_python_only marker (S-A):
                                # the Python dataclass carries the
                                # field, the generated mirror drops
                                # it (emission sites consult this
                                # set; analysis keeps the field).
        self.methods = {}       # name -> FunctionDef (plain methods)
        defaults = {}
        for stmt in class_node.body:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 \
                    and isinstance(stmt.targets[0], ast.Name):
                defaults[stmt.targets[0].id] = stmt.value
        for stmt in class_node.body:
            if isinstance(stmt, ast.AnnAssign) \
                    and isinstance(stmt.target, ast.Name):
                name = stmt.target.id
                ann_text = ast.unparse(stmt.annotation)
                t = annotation_type(ann_text)
                if t == UNKNOWN:
                    # B10: a whole-quoted forward reference to a
                    # dataclass resolves in the defining module's
                    # namespace; anything else stays UNKNOWN.
                    t = _resolve_whole_quoted(
                        ann_text, self.module) or UNKNOWN
                t = _fold_enum_field_type(t, self.module)
                t = _fold_vec_alias(t, self.module)
                dnode = stmt.value if stmt.value is not None \
                    else defaults.get(name)
                dtext = None
                if dnode is not None:
                    if isinstance(dnode, ast.Call) \
                            and isinstance(dnode.func, ast.Name) \
                            and dnode.func.id == "field":
                        # A field(...) declaration: the old code
                        # stored repr(Field(...)) here, which the
                        # mirror emitted verbatim as the __init__
                        # default - Codon that cannot parse (the
                        # standing PL2Cache/FreeList defect). Emit
                        # the factory call (or the plain default)
                        # instead, so the mirror's default is the
                        # value Python would produce.
                        kws = {k.arg: k.value for k in dnode.keywords}
                        if "metadata" in kws:
                            # S-A python-only marker: a field
                            # declared field(...,
                            # metadata={"codon_cl_python_only":
                            # True}) is Python-land state (e.g.
                            # InstSnapshot.pyisa_inst, the live
                            # pyisa back-reference) with no
                            # compiled form. The mirror drops it;
                            # without the marker an Any-typed field
                            # would emit as an int slot whose None
                            # default Codon cannot realize.
                            try:
                                md = eval(compile(
                                    ast.Expression(kws["metadata"]),
                                    "<dcmeta>", "eval"),
                                    dict(self.module.__dict__))
                            except Exception:
                                md = None
                            if isinstance(md, dict) and md.get(
                                    "codon_cl_python_only"):
                                self.python_only_fields.add(name)
                        if "default_factory" in kws:
                            self.factory_fields.add(name)
                            fsrc = ast.unparse(kws["default_factory"])
                            if fsrc == "list":
                                dtext = "[]"
                            elif fsrc == "dict":
                                dtext = "{}"
                            else:
                                dtext = self._factory_default_text(
                                    kws["default_factory"])
                        elif "default" in kws or dnode.args:
                            vnode = kws.get("default", dnode.args[0]
                                            if dnode.args else None)
                            try:
                                dtext = repr(eval(
                                    compile(ast.Expression(vnode),
                                            "<dc>", "eval"),
                                    dict(self.module.__dict__)))
                            except Exception:
                                dtext = None
                    else:
                        try:
                            dtext = repr(eval(
                                compile(ast.Expression(dnode),
                                        "<dc>", "eval"),
                                dict(self.module.__dict__)))
                        except Exception:
                            dtext = None
                self.fields.append((name, t, dtext))
            elif isinstance(stmt, ast.FunctionDef):
                decos = {d.id if isinstance(d, ast.Name) else
                         getattr(d, "attr", "") for d in
                         stmt.decorator_list}
                if "classmethod" in decos or "staticmethod" in decos:
                    continue
                if stmt.name in ("to_dict", "from_dict"):
                    continue
                self.methods[stmt.name] = stmt

    def _factory_default_text(self, fnode):
        """BL-2 (M1): the mirror default for a
        field(default_factory=...) field is the CONSTRUCTED
        VALUE, never the factory's source text: the source
        names the interface module's params module (P), which
        the engine does not define ("no module named 'P'" at
        build). The factories in the dialect's reach are
        closed forms - scalar fills, None fills and
        default-instance fills over params constants - so
        evaluate the factory in the home module's namespace
        (the grounding the plain-default branch above and the
        export-ABI capacity proof both use) and literalize
        the value. A factory that cannot be evaluated, or a
        value that cannot be literalized, yields None - the
        standing zero_value fallback in emit_dataclass -
        never the verbatim source."""
        try:
            fac = eval(compile(ast.Expression(fnode), "<dcfac>",
                               "eval"),
                       dict(self.module.__dict__))
            return _literalize_value(fac())
        except Exception:
            return None

    def model_line(self, node, end=False):
        rel = node.end_lineno if end else node.lineno
        return self.class_start + rel - 1

    def source_text(self, line, end=None, node=None):
        end = end or line
        return "\n".join(self.file_lines[line - 1:end])

    def file_of(self, node):
        return self.file

    def module_names(self):
        return set(self.module.__dict__)

    def module_lookup(self, name, default=None):
        return self.module.__dict__.get(name, default)

    def merged_namespace(self):
        return dict(self.module.__dict__)


class ModuleFuncInfo:
    """Source adapter for one module that defines module-level
    helper functions (cluster 4): the Diagnostics-facing surface
    (file / lines / namespace) over the module's full source,
    with an index of its top-level function definitions."""

    def __init__(self, module):
        self.module = module
        self.file = inspect.getsourcefile(module)
        with open(self.file) as f:
            text = f.read()
        self.file_lines = text.splitlines()
        tree = ast.parse(text)
        self.funcs = {}
        for n in tree.body:
            if isinstance(n, ast.FunctionDef):
                self.funcs[n.name] = n

    def model_line(self, node, end=False):
        return node.end_lineno if end else node.lineno

    def source_text(self, line, end=None, node=None):
        end = end or line
        return "\n".join(self.file_lines[line - 1:end])

    def file_of(self, node):
        return self.file

    def module_names(self):
        return set(self.module.__dict__)

    def module_lookup(self, name, default=None):
        return self.module.__dict__.get(name, default)

    def merged_namespace(self):
        return dict(self.module.__dict__)


# ----------------------------------------------------------------------
# Translator: plans per component class (specialized by instantiation)
# ----------------------------------------------------------------------

class Plan:
    def __init__(self, tr, info, instance, bindings, gentime, path):
        self.tr = tr
        self.info = info
        self.cls_name = info.cls_name
        self.instance = instance
        self.bindings = bindings      # param -> ("literal", value) |
                                      #          ("expr", text)
        self.gentime = gentime        # param -> ("factory", dc_name)
        entry = gentime.get("cfg_entry_factory")
        self.entry_type = entry[1] if entry else None
        suffix = f"__{self.entry_type}" if self.entry_type else ""
        self.key = self.cls_name + suffix  # Codon class name
        self.path = path              # "" for root, ".sm" etc.
        self.field_types = {}         # name -> Type (state fields)
        self.no_fold_params = set()   # construct params whose literal
                                      # binding must NOT fold into
                                      # this plan's _init_state body:
                                      # component-list child plans
                                      # whose binding for the param
                                      # varies per element (T2) - the
                                      # value arrives through the
                                      # _init_state argument instead
        self.locked = set()           # fields whose type came from a value
        self.decl_locked = set()      # fields whose type came from a
                                      # construct-local factory helper's
                                      # annotated return (B7 T-b): the
                                      # declaration outranks append
                                      # evidence, as it outranks the
                                      # elaborated value at plan build
        self.dropped_fields = set()   # fields bound to gentime params
        self.promoted = {}            # captured local name -> Type
        self.sub_plans = {}           # attr -> Plan
        self.site_bindings = {}       # attr -> (bindings, gentime)
                                      # recorded for EVERY subcompo-
                                      # nent site of this plan (S1,
                                      # sibling plan-sharing stage
                                      # 2): the site's own construct
                                      # bindings, kept even when the
                                      # site shares another
                                      # instance's plan - acted-on
                                      # sites are delivered from
                                      # this store, and stage G
                                      # consumes it for guarded
                                      # sites
        self.sibling_live = set()     # attrs whose plan-sharing
                                      # pair was acted on (S1): the
                                      # site receives its recorded
                                      # bindings at init emission
                                      # instead of the shared plan's
        self.site_stmts = {}          # attr -> the construct
                                      # Assign node of the site
                                      # (post candidate selection):
                                      # the emitter's guarded
                                      # surgery (G) locates a site
                                      # inside its guard statements
                                      # by this node's identity
        self.guarded_live = set()     # attrs whose plan-sharing
                                      # pair was acted on under a
                                      # construct-time guard (G,
                                      # sibling plan-sharing stage
                                      # 3): a subset of sibling_live
                                      # whose delivery happens
                                      # inside the replayed guard
                                      # instead of at the top level
        self.guarded_off = set()      # attrs whose guarded site
                                      # shares a plan but whose
                                      # instance is absent from
                                      # this tree (the guard is off
                                      # at elaboration): no pair is
                                      # acted on and no warning
                                      # exists, but the emitter
                                      # still delivers the site
                                      # under its replayed guard
                                      # from its recorded bindings -
                                      # the verbatim kwargs
                                      # construction it replaces is
                                      # not compilable in any tree
        self.helper_sigs = {}         # name -> ([arg Types], ret Type)
        self.ifc_arrays = {}          # name -> resolved interface array
        self.callee_arrays = {}       # name -> resolved callee array:
                                      # {"counts": (n, ...), "elements":
                                      #  {idx_tuple: interface name}}
        self.component_lists = {}     # name -> resolved component
                                      # list (T2): {"count", "child",
                                      # "elements": [attr names],
                                      # "bindings": [(bindings,
                                      # gentime) per element],
                                      # "factory": name or None}
        self.ifc_forms = {}           # name -> {"method"} / {"rdy"} used
        self.method_sigs = {}         # ifc -> ([arg Types], ret Type)
        self.rdy_sigs = {}            # ifc -> ([arg Types], ret Type)
        self.covered_fields = []
        self.backref_fields = {}      # name -> target Plan (pattern A)
        self.aliases = {}             # name -> [hops from s] (cluster 6):
                                      # construct re-exports of a
                                      # subcomponent's (or own) port
        self.backref_wiring = []      # (chain, name, value_chain):
                                      # setattr declarations this
                                      # plan makes on its descendants
        self.backref_tuples = {}      # name -> Type: attach fields
                                      # holding a tuple of components
        self.attach_wiring = []       # (owner_chain, method, field,
                                      # [value chains]): attach calls
                                      # this plan makes in construct
        self.callback_fields = {}     # name -> (holder Plan, method):
                                      # fields holding a callable that
                                      # lives elsewhere in the tree
        self.callback_wiring = []     # (child attr, field, owner
                                      # chain): wirings this plan's
                                      # _init_state must emit
        self.callback_stmts = {}      # (sub attr, field) -> owner
                                      # chain: direct construct
                                      # assignments of callback fields
        self.caller_sigs = {}         # caller port -> ([arg
                                      # Types], ret Type): argument
                                      # types harvested from the
                                      # plan's own call sites by
                                      # Inference (BL-3, M7)
        self.unwired_callers = {}     # caller port -> ([arg
                                      # Types], ret Type): ports
                                      # the elaborated tree leaves
                                      # unwired in this tree; the
                                      # Emitter gives each a
                                      # placeholder (BL-3, M7)
        self.wired_callers = {}       # caller port -> ([arg
                                      # Types], ret Type): ports a
                                      # PARENT (or higher ancestor)
                                      # wires in this tree; the
                                      # Emitter gives each a proxy
                                      # the declaring plan's
                                      # _init_state binds (B4)
        self.port_binding_stmts = {}  # id(//= stmt) -> (owner
                                      # plan, lhs chain, port, rhs
                                      # chain, callee, has_rdy):
                                      # parent-declared caller
                                      # wirings THIS plan declares,
                                      # resolved by
                                      # resolve_wired_callers (B4)

    def all_bodies(self):
        """(context, FunctionDef) for blocks, methods, helpers."""
        out = []
        for name, (kind, node) in self.info.blocks.items():
            out.append((f"block {name}", node))
        seen = set()
        for ifc, (mref, rref, _) in self.info.interfaces.items():
            for ref in (mref, rref):
                if ref and ref[0] == "fn" and ref[1] not in seen \
                        and ref[1] in self.info.closures:
                    seen.add(ref[1])
                    out.append((f"method {ref[1]}", self.info.closures[ref[1]]))
        for name, node in self.info.closures.items():
            if name not in seen:
                out.append((f"helper {name}", node))
        return out

    def helpers(self):
        used = set()
        for ifc, (mref, rref, _) in self.info.interfaces.items():
            for ref in (mref, rref):
                if ref and ref[0] == "fn":
                    used.add(ref[1])
        return {n: node for n, node in self.info.closures.items()
                if n not in used}


class Translator:
    def __init__(self, root_cls, root_params):
        self.diags = Diagnostics()
        self.infos = {}               # cls_name -> ModelInfo
        self.plans = {}               # key -> Plan
        self._wired_bindings = {}     # id(owner plan) -> set of
                                      # caller-port names a resolved
                                      # parent-declared wiring binds
                                      # (B4, resolve_wired_callers)
        self.dataclasses = {}         # name -> DataclassInfo
        self.dc_classes = {}          # name -> class obj
        self.module_helpers = {}      # (module, fn) -> {node, info,
                                      #  emit}  (cluster 4)
        self.module_sigs = {}         # (module, fn) -> ([args], ret)
        self.module_consts = {}       # (module, name) -> {value,
                                      #  emit, ann, text} (REM-4 D)
        self.str_interns = {}         # (dc, field) -> {values,
                                      #  emit, open, used} (REM-4 A)
        self._modfunc_infos = {}      # module name -> ModuleFuncInfo
        self._plain_class_verdicts = {}  # name -> bool (mirrorable)
        self._caps_cache = {}         # dc name -> cap tree or None
        self._caps_type_cache = {}    # type tuple -> cap tree or None
        self.inf = None               # Inference, set by the driver
        self.root_cls = root_cls
        self.root_params = root_params
        self.root_plan = None         # set by build_root

    # -- registries -----------------------------------------------------

    def get_info(self, cls):
        if cls.__name__ not in self.infos:
            info = ModelInfo.for_class(cls)
            self.infos[cls.__name__] = info
            # Dataclasses named by inherited bodies live in the
            # bases' modules.
            for binfo in info.bases:
                self.scan_module_dataclasses(binfo)
        return self.infos[cls.__name__]

    def register_dataclass(self, cls):
        name = cls.__name__
        if name not in self.dataclasses:
            self.dc_classes[name] = cls
            self.dataclasses[name] = DataclassInfo(cls)
            for _, t, _ in self.dataclasses[name].fields:
                self._register_type_class(
                    t, self.dataclasses[name].module)
        return self.dataclasses[name]

    def _is_mirror_class(self, obj):
        """A class the mirror can carry as a dataclass: a real
        @dataclass, or a plain class whose attribute surface is
        exactly its annotated fields (class-level defaults, no
        __init__) - e.g. FUAllocReq. Anything else (dynamic
        attribute sets, hand-written __init__) stays unregistered."""
        if not isinstance(obj, type):
            return False
        if dc_mod.is_dataclass(obj):
            return True
        verdict = self._plain_class_verdicts.get(obj.__name__)
        if verdict is None:
            try:
                info = DataclassInfo(obj)
                verdict = bool(info.fields) \
                    and "__init__" not in info.methods
            except Exception:
                verdict = False
            self._plain_class_verdicts[obj.__name__] = verdict
        return verdict

    def _register_type_class(self, t, home_module=None):
        if t[0] == "dataclass":
            # Resolve the class object from any known module.
            if t[1] not in self.dc_classes:
                for info in self.infos.values():
                    obj = info.module_lookup(t[1])
                    if self._is_mirror_class(obj):
                        self.register_dataclass(obj)
                        break
            if t[1] not in self.dc_classes \
                    and home_module is not None:
                # BL-2 (M1b): a dataclass named by another
                # dataclass's fields resolves in that dataclass's
                # home module - the namespace the annotation was
                # written in. Dataclass modules are never infos,
                # so the search above cannot see them: CommitInfo
                # (named by BackwardCtrlBus.commit_info, defined
                # beside it in backward_ctrl_ifc) stayed
                # unregistered and the mirror named a class the
                # engine never defined.
                obj = home_module.__dict__.get(t[1])
                if self._is_mirror_class(obj):
                    self.register_dataclass(obj)
        elif t[0] in ("list", "optional"):
            self._register_type_class(t[1], home_module)
        elif t[0] == "dict":
            self._register_type_class(t[1], home_module)
            self._register_type_class(t[2], home_module)
        elif t[0] == "tuple":
            for e in t[1]:
                self._register_type_class(e, home_module)

    # -- export-ABI list capacities (step A) ---------------------------
    #
    # A List[X] argument crosses the boundary as a fixed-capacity flat
    # array plus a count. The capacity is PROVEN from elaboration: the
    # length of the list in the dataclass's own default instance (the
    # same grounding the field table's instance walk uses), checked
    # uniformly for nested lists. A zero-length or missing default
    # proves nothing, and a dataclass containing any unprovable list
    # field is itself unprovable as an argument. Cap trees:
    #   ("list", cap, elem_caps) / ("dc", {fname: caps}) /
    #   ("tuple", [caps]) / ("opt", caps) / None (no list inside).

    _UNPROVABLE = object()

    def _caps_for_type(self, t):
        """Cap tree for a boundary type, from default instances."""
        if t in self._caps_type_cache:
            return self._caps_type_cache[t]
        caps = None
        if t[0] == "dataclass":
            caps = self._dc_list_caps(t[1])
        elif t[0] == "optional":
            sub = self._caps_for_type(t[1])
            caps = ("opt", sub) if sub is not None else None
        elif t[0] == "tuple":
            subs = [self._caps_for_type(e) for e in t[1]]
            if any(s is self._UNPROVABLE for s in subs):
                caps = self._UNPROVABLE
            elif any(s is not None for s in subs):
                caps = ("tuple", subs)
        elif t[0] == "list":
            caps = self._UNPROVABLE  # bare list: no default instance
        if caps is self._UNPROVABLE:
            caps = None
            self._caps_type_cache[t] = None
            return None
        self._caps_type_cache[t] = caps
        return caps

    def _caps_for_param(self, plan, node, name, t):
        """Cap tree for one interface-method argument. Lists
        carried inside a dataclass prove their capacity from
        the dataclass's default instance (_caps_for_type); a
        BARE list parameter has no default instance, and
        _caps_for_type leaves it unproven. Its capacity is
        proven instead from the method body's own storage
        anchor (B8): an element-wise write of the parameter
        into an s.<field> whose declared type equals the
        parameter's type - the field's elaborated length in
        this generation is the capacity, the same ground
        truth the dataclass doctrine reads from a default
        instance. No anchor, or anchors that disagree, leaves
        the parameter unproven and the export audit's refusal
        stands. The case that priced this: Commit's
        interrupt_in(pending: List[bool]) - the body stores
        pending[_tid] into _pending_interrupt[_tid], whose
        elaborated length is the generation's MaxThreads."""
        caps = self._caps_for_type(t)
        if caps is not None or t[0] != "list" \
                or plan is None or node is None \
                or plan.instance is None:
            return caps
        anchors = set()
        for n in ast.walk(node):
            if isinstance(n, ast.Assign) and len(n.targets) == 1 \
                    and isinstance(n.targets[0], ast.Subscript) \
                    and is_s_attr(n.targets[0].value):
                fld = n.targets[0].value.attr
                if plan.field_types.get(fld) != t:
                    continue
                for m in ast.walk(n.value):
                    if isinstance(m, ast.Subscript) \
                            and isinstance(m.value, ast.Name) \
                            and m.value.id == name:
                        anchors.add(fld)
        found = {}
        for fld in sorted(anchors):
            val = getattr(plan.instance, fld, None)
            if isinstance(val, list) and len(val) > 0:
                c = self._list_caps(t, val, frozenset())
                if c is not None and c is not self._UNPROVABLE:
                    found[repr(c)] = c
        if len(found) == 1:
            return next(iter(found.values()))
        return None

    def _dc_list_caps(self, dcname, _seen=frozenset()):
        if dcname in self._caps_cache:
            return self._caps_cache[dcname]
        if dcname in _seen:
            return None
        info = self.dataclasses.get(dcname)
        if info is None or info.cls is None:
            self._caps_cache[dcname] = None
            return None
        try:
            inst = info.cls()
        except Exception:
            self._caps_cache[dcname] = None
            return None
        out = {}
        seen = _seen | {dcname}
        for fname, ftype, _ in info.fields:
            c = self._field_caps(ftype, getattr(inst, fname, None), seen)
            if c is self._UNPROVABLE:
                self._caps_cache[dcname] = None
                return None
            if c is not None:
                out[fname] = c
        caps = ("dc", out) if out else None
        self._caps_cache[dcname] = caps
        return caps

    def _field_caps(self, t, val, seen):
        """Cap tree for one field, given its default-instance value."""
        if t[0] == "list":
            return self._list_caps(t, val, seen)
        if t[0] == "dataclass":
            c = self._dc_list_caps(t[1], seen)
            if c is None and self._dc_has_list(t[1], seen):
                return self._UNPROVABLE
            return c
        if t[0] == "optional":
            c = self._field_caps(t[1], val, seen)
            if c is self._UNPROVABLE or c is None:
                return c
            return ("opt", c)
        if t[0] == "tuple":
            if not isinstance(val, tuple) or len(val) != len(t[1]):
                return self._UNPROVABLE if self._type_has_list(t) else None
            subs = [self._field_caps(e, v, seen)
                    for e, v in zip(t[1], val)]
            if any(s is self._UNPROVABLE for s in subs):
                return self._UNPROVABLE
            if any(s is not None for s in subs):
                return ("tuple", subs)
            return None
        return None

    def _list_caps(self, t, val, seen):
        if not isinstance(val, list) or len(val) == 0:
            return self._UNPROVABLE
        et = t[1]
        if et[0] == "list":
            inner = set()
            for v in val:
                if not isinstance(v, list):
                    return self._UNPROVABLE
                inner.add(len(v))
            if len(inner) != 1 or 0 in inner:
                return self._UNPROVABLE
            sub = self._list_caps(et, val[0], seen)
            if sub is self._UNPROVABLE:
                return self._UNPROVABLE
            return ("list", len(val), sub)
        if et[0] == "dataclass":
            sub = self._dc_list_caps(et[1], seen)
            if sub is None and self._dc_has_list(et[1], seen):
                return self._UNPROVABLE
            return ("list", len(val), sub)
        if et[0] == "optional":
            sub = self._field_caps(et[1], None, seen) \
                if et[1][0] == "dataclass" else None
            if sub is self._UNPROVABLE:
                return self._UNPROVABLE
            return ("list", len(val), ("opt", sub) if sub else None)
        if et[0] == "tuple":
            subs = []
            for e in et[1]:
                if self._type_has_list(e):
                    return self._UNPROVABLE
                subs.append(None)
            return ("list", len(val), None)
        return ("list", len(val), None)

    def _type_has_list(self, t):
        if t[0] == "list":
            return True
        if t[0] in ("optional",):
            return self._type_has_list(t[1])
        if t[0] == "tuple":
            return any(self._type_has_list(e) for e in t[1])
        if t[0] == "dataclass":
            return self._dc_has_list(t[1], frozenset())
        return False

    def _dc_has_list(self, dcname, seen):
        if dcname in seen:
            return False
        info = self.dataclasses.get(dcname)
        if info is None:
            return False
        seen = seen | {dcname}
        return any(self._type_has_list(ft) or
                   (ft[0] == "dataclass" and self._dc_has_list(ft[1], seen))
                   for _, ft, _ in info.fields)

    def scan_module_dataclasses(self, info):
        for obj in info.module.__dict__.values():
            if isinstance(obj, type) and dc_mod.is_dataclass(obj):
                self.register_dataclass(obj)

    # -- module-level helpers (cluster 4) ------------------------------

    def modfunc_info(self, module):
        name = module.__name__
        if name not in self._modfunc_infos:
            try:
                self._modfunc_infos[name] = ModuleFuncInfo(module)
            except Exception:
                self._modfunc_infos[name] = None
        return self._modfunc_infos[name]

    def module_func_key(self, obj, home_module):
        """Resolve a live namespace object to a module-helper key
        (defining module, function name), or None. Only plain
        functions defined in the home module's own source tree
        qualify - the translator needs their source, in the
        model's own package directory; library and foreign-tree
        functions (the pyisa seam included) stay refused."""
        if not inspect.isfunction(obj):
            return None
        defmod = sys.modules.get(obj.__module__ or "")
        if defmod is None:
            return None
        info = self.modfunc_info(defmod)
        if info is None:
            return None
        node = info.funcs.get(obj.__name__)
        if node is None:
            return None
        try:
            first = obj.__code__.co_firstlineno
        except Exception:
            return None
        # A decorated def's code object starts at its first
        # decorator line, above the AST node's def line.
        start = node.lineno - len(node.decorator_list)
        if not (start <= first <= (node.end_lineno or first)):
            return None
        try:
            home_file = inspect.getsourcefile(home_module)
        except Exception:
            return None
        top = os.path.dirname(os.path.abspath(home_file))
        for _ in range(max(home_module.__name__.count(".") - 1, 0)):
            top = os.path.dirname(top)
        if os.path.commonpath([os.path.abspath(info.file), top]) \
                != top:
            return None
        return (defmod.__name__, obj.__name__)

    @staticmethod
    def _helper_defaults_ok(info, node):
        """A helper's defaults cross into the emitted signature:
        only literals and scalar module constants are carried."""
        for d in list(node.args.defaults) + \
                [d for d in node.args.kw_defaults if d is not None]:
            if isinstance(d, ast.Constant):
                continue
            if isinstance(d, ast.UnaryOp) \
                    and isinstance(d.op, (ast.USub, ast.UAdd)) \
                    and isinstance(d.operand, ast.Constant):
                continue
            if isinstance(d, ast.Name):
                v = info.module_lookup(d.id)
                if isinstance(v, (int, float, bool, str)):
                    continue
            return False
        return True

    def collect_module_helpers(self):
        """Cluster-4 ruling (2026-12-01, (a) translator-side):
        module-level pure functions reachable from interpretation
        code are extracted as helpers (DESIGN.md Grill 8), under
        the same dialect scan as every other helper. Reachability
        starts from every plan body and dataclass method and
        closes transitively over helper bodies; a called name
        resolves through the namespace of the module the calling
        body was written in, exactly as Python resolves it."""
        work = []
        for plan in self.plans.values():
            for _, node in plan.all_bodies():
                work.append((node, plan.info))
            # REM-4 (mechanism M): reachability also starts from
            # the construct statements and the recorded binding
            # expressions - a module function referenced there in
            # VALUE position (an entry factory passed by bare
            # name: RAS's cfg_entry_factory=_ckpt_entry) is a
            # genuine use the engine must materialize, exactly
            # as a called one is.
            for stmt in plan.info.construct_stmts:
                work.append((stmt, plan.info))
            site_bindings = list(plan.bindings.values())
            for bindings, _g in plan.site_bindings.values():
                site_bindings += list(bindings.values())
            for lst in plan.component_lists.values():
                for bindings, _g in lst["bindings"]:
                    site_bindings += list(bindings.values())
            for b in site_bindings:
                if b[0] == "expr":
                    try:
                        enode = ast.parse(b[1], mode="eval")
                    except SyntaxError:
                        continue
                    work.append((enode, plan.info))
        for dc in self.dataclasses.values():
            for node in dc.methods.values():
                work.append((node, dc))
        seen = set()
        while work:
            node, home = work.pop()
            if id(node) in seen:
                continue
            seen.add(id(node))
            for n in ast.walk(node):
                if isinstance(n, ast.Call) \
                        and isinstance(n.func, ast.Name):
                    cand = [n.func.id]
                elif isinstance(n, ast.Name) \
                        and isinstance(n.ctx, ast.Load):
                    # REM-4 (mechanism M): a bare name in value
                    # position referencing a module function is
                    # reachability too (see above) - the Call arm
                    # alone left such names unregistered, so the
                    # emitter had no mh_ name to rewrite them to.
                    cand = [n.id]
                else:
                    continue
                for fname in cand:
                    obj = home.module_lookup(fname)
                    key = self.module_func_key(obj, home.module)
                    if key is None or key in self.module_helpers:
                        continue
                    dinfo = self.modfunc_info(sys.modules[key[0]])
                    dnode = dinfo.funcs[key[1]]
                    if not self._helper_defaults_ok(dinfo, dnode):
                        continue
                    # Dataclasses the helper's module names (its
                    # own or imported there) join the mirror: a
                    # helper may construct or consume types no
                    # component module ever imports.
                    self.scan_module_dataclasses(dinfo)
                    rec = {"node": dnode, "info": dinfo}
                    # S-C: the seam's declared forms. A def
                    # carrying @codon_cl_extern("sym") is an
                    # extern declaration: its signature is its
                    # annotations (the def IS the declaration),
                    # its body (a Python-land ctypes forwarder)
                    # is never walked, scanned, or translated -
                    # the Emitter renders a Codon @C declaration
                    # for the symbol. A def carrying
                    # @codon_cl_python_only exists only in
                    # Python-land: its return is seeded from its
                    # annotation and the Emitter renders a stub
                    # returning that type's zero value; its body
                    # is likewise never walked or scanned.
                    decos = _deco_names(dnode)
                    sig = ([UNKNOWN] * len(dnode.args.args),
                           NONE_T)
                    if "codon_cl_extern" in decos:
                        sym = None
                        for d in dnode.decorator_list:
                            f = d.func if isinstance(d, ast.Call) \
                                else None
                            if f is not None \
                                    and ((isinstance(f, ast.Name)
                                          and f.id == "codon_cl_extern")
                                         or (isinstance(f, ast.Attribute)
                                             and f.attr
                                             == "codon_cl_extern")) \
                                    and d.args \
                                    and isinstance(d.args[0],
                                                   ast.Constant) \
                                    and isinstance(d.args[0].value, str):
                                sym = d.args[0].value
                        if sym is not None:
                            rec["extern"] = sym
                            args = [annotation_type(ast.unparse(
                                        a.annotation))
                                    if a.annotation is not None
                                    else UNKNOWN
                                    for a in dnode.args.args]
                            args += [annotation_type(ast.unparse(
                                        a.annotation))
                                     if a.annotation is not None
                                     else UNKNOWN
                                     for a in dnode.args.kwonlyargs]
                            ret = annotation_type(ast.unparse(
                                dnode.returns)) \
                                if dnode.returns is not None \
                                else NONE_T
                            sig = (args, ret)
                    elif "codon_cl_python_only" in decos:
                        rec["python_only"] = True
                        # V-1 (link 8, R2): the raising form -
                        # @codon_cl_python_only("message") makes
                        # the compiled stub raise AssertionError
                        # with that message instead of returning
                        # the zero value: a named loud boundary
                        # for a def whose Python body performs
                        # work compiled land cannot serve (the
                        # vec dest copy), never a silent zero.
                        for d in dnode.decorator_list:
                            f = d.func if isinstance(d, ast.Call) \
                                else None
                            if f is not None \
                                    and ((isinstance(f, ast.Name)
                                          and f.id
                                          == "codon_cl_python_only")
                                         or (isinstance(f, ast.Attribute)
                                             and f.attr
                                             == "codon_cl_python_only")) \
                                    and d.args \
                                    and isinstance(d.args[0],
                                                   ast.Constant) \
                                    and isinstance(d.args[0].value, str):
                                rec["python_only_raise"] = \
                                    d.args[0].value
                        if dnode.returns is not None:
                            sig = (sig[0], annotation_type(
                                ast.unparse(dnode.returns)))
                    else:
                        # COMPANION (link 4, T-ann): a plain
                        # helper's parameter annotations are
                        # declarations, exactly as the declared
                        # forms above treat theirs (and as
                        # _declared_ret already treats a plain
                        # def's return annotation in
                        # process_body). A parameter whose
                        # annotation parses to a complete type is
                        # seeded with it here, and the slot is
                        # recorded declared: Inference.
                        # _record_args never merges call-site
                        # evidence into a declared slot, so
                        # harvest cannot move it. The case that
                        # priced this: _make_direct_fault_info's
                        # fault_addr, declared int at both ends
                        # (the call site passes int; FaultInfo.
                        # fault_addr is int), harvested BOOL
                        # because the sole call site's argument
                        # is an `or` fallback, which expr_type
                        # types BOOL by its BoolOp arm. An
                        # annotation that does not parse
                        # complete declares nothing - the slot
                        # stays harvest's, exactly as before.
                        args = list(sig[0])
                        declared = set()
                        for i, a in enumerate(dnode.args.args):
                            if a.annotation is None:
                                continue
                            t = annotation_type(
                                ast.unparse(a.annotation))
                            if type_complete(t):
                                args[i] = t
                                declared.add(i)
                        if declared:
                            rec["declared_params"] = declared
                            sig = (args, sig[1])
                    self.module_helpers[key] = rec
                    self.module_sigs[key] = sig
                    if "extern" not in rec \
                            and "python_only" not in rec:
                        work.append((dnode, dinfo))
        used = {}
        for key in sorted(self.module_helpers):
            rec = self.module_helpers[key]
            if "extern" in rec:
                # An extern's emit name is its C symbol: call
                # sites rewrite to it and the declaration is
                # emitted under it (see Emitter).
                used[rec["extern"]] = key
                rec["emit"] = rec["extern"]
                continue
            base = "mh_" + re.sub(
                r"\W", "_", key[0].rsplit(".", 1)[-1]) \
                + "_" + key[1]
            name, i = base, 2
            while name in used:
                name = f"{base}_{i}"
                i += 1
            used[name] = key
            rec["emit"] = name

    def collect_module_consts(self):
        """REM-4 (mechanism D): module-level dict/set constants
        whose keys/values are foldable scalars are MATERIALIZED
        in the engine. Scalar module constants fold inline at
        every use (Rewriter.visit_Name); a dict constant (MMU's
        _SIZE_SHIFT/_SIZE_LEVEL, subscripted at a dozen body
        sites) has no inline form the fold can substitute, so
        the name survived verbatim into engines that never
        define it. The harvest walks the same surface helper
        reachability walks - plan bodies, construct statements,
        binding expressions, helper bodies, dataclass methods;
        a Load name resolving in its home module to a non-empty
        dict or set with homogeneous foldable-scalar keys/values
        is registered, and the Emitter defines it once, before
        every consumer, under an mc_ name in the mh_ convention.
        Constants never referenced stay unmaterialized, and a
        constant whose shape is not materializable (empty,
        heterogeneous, non-scalar content) keeps today's
        verbatim behaviour."""
        found = {}

        def consider(node, module):
            for n in ast.walk(node):
                if not (isinstance(n, ast.Name)
                        and isinstance(n.ctx, ast.Load)):
                    continue
                key = (module.__name__, n.id)
                if key in found or key in self.module_consts:
                    continue
                obj = module.__dict__.get(n.id, _MISSING)
                if _materializable_const(obj):
                    found[key] = obj

        for plan in self.plans.values():
            for _, node in plan.all_bodies():
                consider(node, plan.info.module)
            for stmt in plan.info.construct_stmts:
                consider(stmt, plan.info.module)
            site_bindings = list(plan.bindings.values())
            for bindings, _g in plan.site_bindings.values():
                site_bindings += list(bindings.values())
            for lst in plan.component_lists.values():
                for bindings, _g in lst["bindings"]:
                    site_bindings += list(bindings.values())
            for b in site_bindings:
                if b[0] == "expr":
                    try:
                        enode = ast.parse(b[1], mode="eval")
                    except SyntaxError:
                        continue
                    consider(enode, plan.info.module)
        for rec in self.module_helpers.values():
            consider(rec["node"], rec["info"].module)
        for dc in self.dataclasses.values():
            for node in dc.methods.values():
                consider(node, dc.module)
        used = {}
        for key in sorted(found):
            base = "mc_" + re.sub(
                r"\W", "_", key[0].rsplit(".", 1)[-1]) \
                + "_" + key[1]
            name, i = base, 2
            while name in used:
                name = f"{base}_{i}"
                i += 1
            used[name] = key
            v = found[key]
            self.module_consts[key] = {
                "value": v, "emit": name,
                "ann": _const_ann(v), "text": _const_text(v)}

    # -- REM-4 (mechanism A): str-field interning -------------------

    def str_intern(self, dc_name, fname):
        """The intern entry for one str dataclass field: the
        closed set of values the translated tree assigns to,
        constructs with, or compares against the field - plus
        the field's default - harvested by _str_harvest_group.
        The export ABI is int-only, so a str argument crosses
        as a code and the wrapper reconstructs the string
        through the emitted table (Emitter._flatten_arg); the
        code assignment IS the table (index into the sorted
        value list the engine carries). A field whose set
        cannot be closed - a value flows in that is neither a
        resolvable literal nor a carrier of the field itself -
        is open, and the export check refuses it by name rather
        than emitting an int the body would read as a string."""
        key = (dc_name, fname)
        ent = self.str_interns.get(key)
        if ent is not None:
            return ent
        ent = {"values": set(), "open": None, "emit": None,
               "used": False}
        self.str_interns[key] = ent
        dc = self.dataclasses.get(dc_name)
        if dc is None:
            ent["open"] = f"dataclass {dc_name} is not registered"
            return ent
        for n, _t, dtext in dc.fields:
            if n == fname and dtext:
                try:
                    dv = ast.literal_eval(dtext)
                except Exception:
                    dv = None
                if isinstance(dv, str):
                    ent["values"].add(dv)
        groups = []
        for plan in self.plans.values():
            bodies = [(node, plan.info.module)
                      for _, node in plan.all_bodies()]
            bodies += [(st, plan.info.module)
                       for st in plan.info.construct_stmts]
            groups.append(bodies)
        helpers_by_module = {}
        for rec in self.module_helpers.values():
            helpers_by_module.setdefault(
                rec["info"].module, []).append(rec["node"])
        for module, nodes in helpers_by_module.items():
            groups.append([(n, module) for n in nodes])
        for d2 in self.dataclasses.values():
            groups.append([(n, d2.module)
                           for n in d2.methods.values()])
        for bodies in groups:
            self._str_harvest_group(bodies, dc_name, fname, ent)
        if ent["open"] is None:
            ent["values"] = sorted(ent["values"])
            ent["emit"] = f"INTERN_{dc_name}_{fname}"
        return ent

    def _str_harvest_group(self, bodies, dc_name, fname, ent):
        """One carrier group for the str-field harvest: a plan's
        bodies, one module's helpers, or one dataclass's
        methods. Carriers - locals, parameters and component
        fields that hold the field's own values - are computed
        to a fixpoint with literal-value tracking for plain
        locals; then assignments to the field or a carrier,
        constructions of the dataclass, and comparisons against
        the field or a carrier are collected. A literal compared
        against a bare local NAMED fname is also collected (the
        model's own helper parameters are named for the field -
        MMU's _fence_in_scope form): collection only, so the
        name heuristic can widen a table but never refuse a
        field. Open-marking stays on proven flows."""
        funcs = {}
        for node, _m in bodies:
            if isinstance(node, ast.FunctionDef):
                funcs[node.name] = node
        state = {id(node): {"carriers": set(), "locals": {}}
                 for node, _m in bodies}
        carrier_attrs = set()
        returns_carrier = set()

        def is_field_expr(e):
            return isinstance(e, ast.Attribute) and e.attr == fname

        def is_carrier_expr(e, st):
            if is_field_expr(e):
                return True
            if isinstance(e, ast.Name):
                return e.id in st["carriers"]
            if isinstance(e, ast.Attribute) \
                    and isinstance(e.value, ast.Name) \
                    and e.value.id == "s":
                return e.attr in carrier_attrs
            if isinstance(e, ast.Call) \
                    and isinstance(e.func, ast.Name):
                return e.func.id in returns_carrier
            return False

        def resolve(e, module, st):
            if isinstance(e, ast.Constant):
                if isinstance(e.value, str):
                    return ("lit", {e.value})
                if e.value is None:
                    return ("none", None)
                return ("open", None)
            if isinstance(e, ast.Name):
                if e.id in st["carriers"]:
                    return ("flow", None)
                lv = st["locals"].get(e.id, _MISSING)
                if lv is not _MISSING:
                    return ("lit", lv) if lv is not None \
                        else ("open", None)
                obj = module.__dict__.get(e.id, _MISSING) \
                    if module is not None else _MISSING
                if isinstance(obj, str):
                    return ("lit", {obj})
                return ("open", None)
            if isinstance(e, ast.Attribute):
                if e.attr == fname:
                    return ("flow", None)
                if isinstance(e.value, ast.Name) \
                        and e.value.id == "s" \
                        and e.attr in carrier_attrs:
                    return ("flow", None)
                if module is not None:
                    try:
                        v = eval(compile(ast.Expression(e),
                                         "<strh>", "eval"),
                                 dict(module.__dict__))
                    except Exception:
                        v = _MISSING
                    if isinstance(v, str):
                        return ("lit", {v})
                return ("open", None)
            if isinstance(e, (ast.Tuple, ast.List, ast.Set)):
                out = set()
                flow = False
                for elt in e.elts:
                    k, vs = resolve(elt, module, st)
                    if k == "lit":
                        out |= vs
                    elif k == "open":
                        return ("open", None)
                    else:
                        flow = True
                if out:
                    return ("lit", out)
                return ("flow", None) if flow else ("none", None)
            if isinstance(e, ast.Call):
                if isinstance(e.func, ast.Name) \
                        and e.func.id in returns_carrier:
                    return ("flow", None)
                return ("open", None)
            return ("open", None)

        def dict_compare_values(e, module):
            """V-1: a comparison against a module-level
            constant dict - the generated seam tables'
            membership / subscript / .get() idiom - enumerates
            the field's candidate values exactly: the dict's
            str keys for a bare table, its str values for a
            subscript or .get() read. Returns None when e does
            not resolve to such a dict."""
            obj = _MISSING
            want_values = False
            base = None
            if isinstance(e, (ast.Name, ast.Attribute)):
                base = e
            elif isinstance(e, ast.Subscript):
                want_values = True
                base = e.value
            elif isinstance(e, ast.Call) \
                    and isinstance(e.func, ast.Attribute) \
                    and e.func.attr == "get":
                want_values = True
                base = e.func.value
            if isinstance(base, ast.Name):
                obj = module.__dict__.get(base.id, _MISSING) \
                    if module is not None else _MISSING
            elif isinstance(base, ast.Attribute) \
                    and module is not None:
                try:
                    obj = eval(compile(ast.Expression(base),
                                       "<strh>", "eval"),
                               dict(module.__dict__))
                except Exception:
                    obj = _MISSING
            if not isinstance(obj, dict):
                return None
            if want_values:
                return {v for v in obj.values()
                        if isinstance(v, str)}
            return {k for k in obj if isinstance(k, str)}

        def bind_target(t, value, module, st):
            """Carrier/literal bookkeeping for one assignment
            target; returns True when group state changed."""
            changed = False
            if isinstance(t, (ast.Tuple, ast.List)) \
                    and isinstance(value, (ast.Tuple, ast.List)) \
                    and len(t.elts) == len(value.elts):
                for te, ve in zip(t.elts, value.elts):
                    changed |= bind_target(te, ve, module, st)
                return changed
            if isinstance(t, ast.Name):
                if is_carrier_expr(value, st):
                    if t.id not in st["carriers"]:
                        st["carriers"].add(t.id)
                        changed = True
                else:
                    k, vs = resolve(value, module, st)
                    cur = st["locals"].get(t.id, _MISSING)
                    if k == "lit":
                        if cur is _MISSING:
                            st["locals"][t.id] = set(vs)
                            changed = True
                        elif cur is not None \
                                and not vs <= cur:
                            st["locals"][t.id] = cur | vs
                            changed = True
                    elif k == "open" and cur is not None:
                        st["locals"][t.id] = None
                        changed = True
                return changed
            if isinstance(t, ast.Attribute) \
                    and isinstance(t.value, ast.Name) \
                    and t.value.id == "s":
                if is_carrier_expr(value, st) \
                        and t.attr not in carrier_attrs:
                    carrier_attrs.add(t.attr)
                    changed = True
                return changed
            return changed

        # -- carrier fixpoint ------------------------------------
        for _ in range(24):
            changed = False
            for node, module in bodies:
                st = state[id(node)]
                for sub in ast.walk(node):
                    if isinstance(sub, (ast.Assign, ast.AnnAssign,
                                        ast.AugAssign)):
                        value = sub.value
                        if value is None:
                            continue
                        targets = sub.targets \
                            if isinstance(sub, ast.Assign) \
                            else [sub.target]
                        for t in targets:
                            changed |= bind_target(
                                t, value, module, st)
                    elif isinstance(sub, ast.Call) \
                            and isinstance(sub.func, ast.Name) \
                            and sub.func.id in funcs:
                        callee = funcs[sub.func.id]
                        cst = state[id(callee)]
                        params = [a.arg for a in
                                  callee.args.args]
                        for i, arg in enumerate(sub.args):
                            if i >= len(params):
                                break
                            pseudo = ast.Name(id=params[i],
                                              ctx=ast.Store())
                            changed |= bind_target(
                                pseudo, arg, module, cst)
                    elif isinstance(sub, ast.Return) \
                            and sub.value is not None \
                            and isinstance(node, ast.FunctionDef) \
                            and is_carrier_expr(sub.value, st):
                        if node.name not in returns_carrier:
                            returns_carrier.add(node.name)
                            changed = True
            if not changed:
                break

        # -- collection ------------------------------------------
        def mark_open(e, module):
            if ent["open"] is None:
                ent["open"] = (
                    f"a value flows into {dc_name}.{fname} from "
                    f"{ast.unparse(e)[:48]!r} "
                    f"({module.__name__}:"
                    f"{getattr(e, 'lineno', '?')})")

        dc_index = {n: i for i, (n, _t, _d)
                    in enumerate(self.dataclasses[dc_name].fields)}
        for node, module in bodies:
            st = state[id(node)]
            for sub in ast.walk(node):
                if isinstance(sub, (ast.Assign, ast.AnnAssign,
                                    ast.AugAssign)):
                    value = sub.value
                    if value is None:
                        continue
                    targets = sub.targets \
                        if isinstance(sub, ast.Assign) \
                        else [sub.target]
                    for t in targets:
                        if is_field_expr(t) \
                                or is_carrier_expr(t, st):
                            k, vs = resolve(value, module, st)
                            if k == "lit":
                                ent["values"] |= vs
                            elif k == "open":
                                mark_open(value, module)
                elif isinstance(sub, ast.Call):
                    fn = sub.func
                    is_dc = (isinstance(fn, ast.Name)
                             and fn.id == dc_name) or \
                        (isinstance(fn, ast.Attribute)
                         and fn.attr == dc_name)
                    if is_dc:
                        for kw in sub.keywords:
                            if kw.arg == fname:
                                k, vs = resolve(kw.value,
                                                module, st)
                                if k == "lit":
                                    ent["values"] |= vs
                                elif k == "open":
                                    mark_open(kw.value, module)
                        idx = dc_index[fname]
                        if len(sub.args) > idx:
                            k, vs = resolve(sub.args[idx],
                                            module, st)
                            if k == "lit":
                                ent["values"] |= vs
                            elif k == "open":
                                mark_open(sub.args[idx], module)
                elif isinstance(sub, ast.Compare):
                    sides = [sub.left] + list(sub.comparators)
                    for a, b in zip(sides, sides[1:]):
                        fa = is_carrier_expr(a, st)
                        fb = is_carrier_expr(b, st)
                        if fa != fb:
                            other = b if fa else a
                            k, vs = resolve(other, module, st)
                            if k == "lit":
                                ent["values"] |= vs
                            elif k == "open":
                                dv = dict_compare_values(
                                    other, module)
                                if dv is not None:
                                    ent["values"] |= dv
                                else:
                                    mark_open(other, module)
                        else:
                            for side, other in ((a, b), (b, a)):
                                if isinstance(side, ast.Name) \
                                        and side.id == fname:
                                    k, vs = resolve(other,
                                                    module, st)
                                    if k == "lit":
                                        ent["values"] |= vs

    # -- alias resolution (cluster 6) ------------------------------------

    def _expand_alias_chain(self, plan, chain):
        """Expand a construct chain (attribute hops from s) to a
        fully expanded alias chain when it bottoms out at an
        interface or caller port of the reached component, else
        None. Sub-plans resolved their own aliases during their
        _build_plan, so a hop landing on a sub-alias splices that
        sub's already-expanded chain."""
        cur = plan
        out = []
        hops = list(chain)
        i = 0
        while i < len(hops):
            hop = hops[i]
            last = i == len(hops) - 1
            if hop in cur.aliases:
                if not last:
                    return None
                out.extend(cur.aliases[hop])
                return out
            if hop in cur.info.interfaces or hop in cur.info.caller_ports:
                if not last:
                    return None
                out.append(hop)
                return out
            sub = cur.sub_plans.get(hop)
            if sub is None:
                return None
            out.append(hop)
            cur = sub
            i += 1
        return None

    def _resolve_aliases(self, plan):
        """A construct assignment s.<name> = s.<chain> whose chain
        bottoms out at a port is wiring, not a data field: the
        parent re-exports the subcomponent's interface under its
        own name. Record it as an alias; the name leaves field
        typing, init emission declares nothing for it, body uses
        rewrite to the chain, and a root alias gains forwarding
        exports."""
        for name, stmt in plan.info.fields:
            if name in plan.aliases or name in plan.dropped_fields:
                continue
            chain = []
            n = stmt.value
            while isinstance(n, ast.Attribute):
                chain.append(n.attr)
                n = n.value
            if not chain or not (isinstance(n, ast.Name)
                                 and n.id == "s"):
                continue
            chain.reverse()
            full = self._expand_alias_chain(plan, chain)
            if full is not None:
                plan.aliases[name] = full
                plan.field_types.pop(name, None)

    # -- plan construction ------------------------------------------------

    def build_root(self, dut):
        info = self.get_info(self.root_cls)
        self.scan_module_dataclasses(info)
        bindings = {}
        for name, dtext in info.params:
            # Root scalar params are RUNTIME (Grill 7b): the value
            # here is only the create-time default eng_configure may
            # override, so it must never fold into generated code.
            # ("runtime", v) carries the default for signatures and
            # typing without claiming generation-time constancy.
            if name in self.root_params:
                bindings[name] = ("runtime", self.root_params[name])
            elif dtext is not None:
                v = self._eval_default(info, dtext)
                bindings[name] = ("runtime", v) if v is not self._FAIL \
                    else ("expr", dtext)
            else:
                bindings[name] = ("expr", name)
        plan = Plan(self, info, dut, bindings, {}, "")
        self.plans[plan.key] = plan
        self.root_plan = plan
        self._build_plan(plan)
        self.promote_cross_component()
        return plan

    _FAIL = object()

    def _eval_default(self, info, text):
        try:
            return eval(text, info.merged_namespace())
        except Exception:
            return self._FAIL

    def _build_plan(self, plan):
        info, inst = plan.info, plan.instance
        # Field types from elaborated values.
        for name, stmt in info.fields:
            val = stmt.value
            if isinstance(val, ast.Name) and val.id in plan.gentime:
                plan.dropped_fields.add(name)
                continue
            if inst is not None and hasattr(inst, name):
                t = value_type(getattr(inst, name))
                decl = None
                if isinstance(val, ast.Call) \
                        and isinstance(val.func, ast.Name) \
                        and val.func.id in info.closures:
                    decl = Inference._declared_ret(
                        info.closures[val.func.id])
                if decl is not None:
                    t = decl
                    plan.decl_locked.add(name)
                plan.field_types[name] = t
                if t not in (UNKNOWN, NONE_T):
                    plan.locked.add(name)
                self._register_type_class(t)
            else:
                plan.field_types[name] = UNKNOWN
        # Subcomponents (recursive).
        for attr, (sub_name, call_node, stmt) in info.subcomponents.items():
            sub_inst = getattr(inst, attr, None) if inst is not None \
                else None
            cands = info.subcomponent_candidates.get(attr)
            if cands and sub_inst is not None:
                # Config-selected subcomponent (T1): choose the
                # candidate whose class is the elaborated
                # instance's actual class. The selection cannot
                # disagree with the runtime object, by construction.
                # With no instance or no match, the last-assigned
                # candidate above stands (today's behaviour); the
                # unselected classes are never planned in this tree.
                actual = type(sub_inst).__name__
                for c_name, c_call, c_stmt in cands:
                    if c_name == actual:
                        sub_name, call_node, stmt = \
                            c_name, c_call, c_stmt
                        break
            sub_cls = info._callable_class(call_node.func)
            sub_info = self.get_info(sub_cls)
            self.scan_module_dataclasses(sub_info)
            bindings, gentime = {}, {}
            pos = [a for a in call_node.args]
            kw = {k.arg: k.value for k in call_node.keywords}
            sub_param_names = [p for p, _ in sub_info.params]
            for i, a in enumerate(pos):
                if i < len(sub_param_names):
                    kw[sub_param_names[i]] = a
            for pname, dtext in sub_info.params:
                if pname in kw:
                    b = self._bind_kwarg(plan, kw[pname])
                    if b[0] == "gentime":
                        gentime[pname] = b[1]
                    else:
                        bindings[pname] = b
                elif dtext is not None:
                    v = self._eval_default(sub_info, dtext)
                    bindings[pname] = ("literal", v) if v is not self._FAIL \
                        else ("expr", dtext)
            sub = Plan(self, sub_info, sub_inst, bindings, gentime,
                       plan.path + "." + attr)
            # S1 (sibling plan-sharing program, stage 2): record
            # every site's own bindings on the parent plan before
            # a key hit can discard them - unconditionally,
            # guarded sites included, because stage G consumes
            # the same store.
            plan.site_bindings[attr] = (bindings, gentime)
            plan.site_stmts[attr] = stmt
            if sub.key in self.plans:
                existing = self.plans[sub.key]
                if not self._sibling_act(plan, attr, stmt, sub,
                                         existing) \
                        and not self._sibling_act_guarded(
                                plan, attr, stmt, sub, existing):
                    # Not acted on: the S3 guard (stage 1) names
                    # the silent share, and this site's emission
                    # proceeds exactly as before. A site whose
                    # instance is absent (its guard is off in this
                    # tree) has nothing to warn about, but G still
                    # delivers it under the replayed guard.
                    if sub.instance is None \
                            and self._guard_chain(plan, stmt):
                        plan.guarded_off.add(attr)
                    self._warn_sibling_bindings(plan, attr,
                                                call_node, sub,
                                                existing)
                sub = existing
            else:
                if sub_inst is None and inst is not None:
                    # The attribute is absent from the elaborated
                    # instance: a config-guarded subcomponent whose
                    # guard is off in this tree. The plan still
                    # mirrors the source structure (the emitter
                    # declares and constructs the child; the model's
                    # bodies guard at runtime), so it needs an
                    # instance to type its fields from. Construct a
                    # default instance of the selected class as a
                    # typing oracle: bindings above still come from
                    # the real call site, and only types are read
                    # from the oracle. If the class cannot be
                    # constructed bare, the plan keeps instance
                    # None, as before.
                    try:
                        oracle = sub_cls()
                        oracle.apply(DefaultPassGroup())
                        sub.instance = oracle
                    except Exception:
                        pass
                self.plans[sub.key] = sub
                self._build_plan(sub)
            plan.sub_plans[attr] = sub
        self._promote_class_methods(plan)
        self._find_promoted(plan)
        # Back-references (pattern A): the subtree exists now, so
        # resolve each declared setattr to the child's plan and the
        # target's plan. Plans are shared by class key, so a field
        # declared under one parent is carried by every plan of that
        # class (it simply stays None where no parent injects it -
        # the same value the Python getattr default yields there).
        for chain, name, vchain in info.backrefs:
            child = plan
            for a in chain:
                child = child.sub_plans.get(a) if child else None
            val = plan
            for a in vchain:
                val = val.sub_plans.get(a) if val else None
            if child is not None and val is not None:
                child.backref_fields[name] = val
                plan.backref_wiring.append((chain, name, vchain))
        self._register_attach_wiring(plan)
        self._register_callbacks(plan)
        # Port aliases (cluster 6): resolve last - the subtree and
        # every sub-plan's own aliases exist by now.
        self._resolve_aliases(plan)
        self._resolve_factory_ifcs(plan)
        self._resolve_callee_arrays(plan)
        self._resolve_component_lists(plan)
        self._resolve_ifc_arrays(plan)

    # -- S3 guard: sibling plan-sharing -------------------------------
    # First stage of the sibling plan-sharing program (audit:
    # sibling_pricing.md). A plan's key is its class name plus the
    # cfg_entry_factory gentime suffix; bindings are NOT part of
    # the key, so a second named instance of a class silently
    # inherits the first instance's plan - its own bindings are
    # computed in _build_plan's subcomponent loop and discarded at
    # the key hit. The guard compares the discarded bindings
    # against the plan's, BY VALUE, and warns (E' class: never
    # refuses; generation proceeds exactly as before). The full
    # fix is the S1+D+G program; this stage ends the silence and
    # builds the comparison it reuses.

    def _plan_parent(self, plan):
        """The plan in whose construct `plan` was built, found by
        path (a plan is registered before its subtree is built, so
        the parent is always present when a child site is
        processed). None for the root plan."""
        if not plan.path:
            return None
        parent_path = plan.path.rpartition(".")[0]
        for p in self.plans.values():
            if p.path == parent_path:
                return p
        return None

    def _param_value(self, plan, name, depth=0):
        """The value of plan's own construct parameter `name`. The
        binding was classified in plan's parent's construct scope
        (root parameters carry their runtime value directly)."""
        b = plan.bindings.get(name)
        if b is None:
            return self._FAIL
        if b[0] in ("literal", "runtime"):
            return b[1]
        if b[0] != "expr" or depth > 24:
            return self._FAIL
        parent = self._plan_parent(plan)
        if parent is None:
            # A root parameter bound by its default text: the
            # text is a default expression in the root's module.
            try:
                return eval(b[1], dict(plan.info.merged_namespace()))
            except Exception:
                return self._FAIL
        return self._binding_value(parent, b, depth + 1)

    def _binding_value(self, scope, binding, depth=0):
        """The value a subcomponent site's binding delivers.
        `scope` is the plan in whose construct the binding was
        written: literal/runtime bindings carry their value; an
        expr is source text over scope's own parameters, evaluated
        with those parameters' values (recursively, via
        _param_value) over scope's module namespace. _FAIL when
        any step is indeterminable (the text loads a construct
        local, a gentime value, or an unbound name) - the caller
        treats such a parameter as uncomparable, never as
        differing."""
        kind, payload = binding
        if kind in ("literal", "runtime"):
            return payload
        if kind != "expr" or scope is None or depth > 24:
            return self._FAIL
        env = dict(scope.info.merged_namespace())
        for name in scope.bindings:
            v = self._param_value(scope, name, depth + 1)
            if v is not self._FAIL:
                env[name] = v
        try:
            return eval(payload, env)
        except Exception:
            return self._FAIL

    @staticmethod
    def _fmt_binding_value(v):
        r = repr(v)
        return r if len(r) <= 60 else r[:57] + "..."

    def _sibling_diffs(self, parent, site, existing):
        """The differences between a key-hit site's bindings and
        the shared plan's, compared BY EVALUATED VALUE, as
        (param, kind, plan text, site text) rows. Kind is
        "value" (value-classified at both sites and the evaluated
        values differ), "gentime" (gentime at both sites,
        payloads differ), or "cross" (classified differently at
        the two sites, or present at only one).
        Expression-text differences whose values coincide (BTB's
        cfg_ways / cfg_num_banks at BPU defaults) do not appear.
        A value that cannot be determined makes its parameter
        uncomparable, never differing. Component-list elements
        never reach here - their bindings are compared in
        _resolve_component_lists (T2)."""

        def cls_of(plan_, pname):
            # A parameter's classification at one site: a value
            # binding, a gentime binding, or (for a parameter the
            # site never classified) absent.
            if pname in plan_.bindings:
                return ("value", plan_.bindings[pname])
            if pname in plan_.gentime:
                return ("gentime", plan_.gentime[pname])
            return None

        diffs = []
        for pname in list(site.bindings) + list(site.gentime) + [
                p for p in list(existing.bindings)
                + list(existing.gentime)
                if p not in site.bindings and p not in site.gentime]:
            sc = cls_of(site, pname)
            ec = cls_of(existing, pname)
            if sc == ec:
                continue
            if sc is not None and ec is not None \
                    and sc[0] == "value" and ec[0] == "value":
                sv = self._binding_value(parent, sc[1])
                ev = self._binding_value(
                    self._plan_parent(existing), ec[1])
                if sv is self._FAIL or ev is self._FAIL:
                    continue
                try:
                    differ = bool(sv != ev)
                except Exception:
                    differ = repr(sv) != repr(ev)
                if differ:
                    diffs.append((pname, "value",
                                  self._fmt_binding_value(ev),
                                  self._fmt_binding_value(sv)))
            elif sc is not None and ec is not None \
                    and sc[0] == "gentime" and ec[0] == "gentime":
                # Gentime bindings compare by payload (factory
                # identity): the cfg_entry_factory entry type is
                # part of the plan key, but any other factory /
                # lambda parameter that differs across a key hit
                # is the same silent share.
                diffs.append((pname, "gentime",
                              self._fmt_binding_value(ec[1]),
                              self._fmt_binding_value(sc[1])))
            else:
                # Classified differently at the two sites - a
                # value at one, a gentime factory at the other
                # (a Name-passed entry factory does not split the
                # plan key the way a lambda factory does), or
                # present at only one: the two instances were not
                # delivered the same binding.
                def desc(c):
                    if c is None:
                        return "absent"
                    return f"{c[0]} {c[1]!r}"
                diffs.append((pname, "cross", desc(ec), desc(sc)))
        return diffs

    def _warn_sibling_bindings(self, parent, attr, call_node, site,
                               existing):
        """S3 guard (sibling plan-sharing program, stage 1): warn
        on a key-hit site whose bindings differ in value from the
        shared plan's - the site silently runs with the plan's
        bindings. Only a site whose instance exists in this tree
        can warn: a config-guarded site whose guard is off has no
        instance to silence (BPU's l2 under the default config).
        Identical-value siblings (IEW's IQ clusters, Scoreboard
        x11) stay silent by the same value test. Sites the S1
        stage acts on never reach here - their warning retired
        with the delivery."""
        if site.instance is None:
            return
        diffs = self._sibling_diffs(parent, site, existing)
        if not diffs:
            return
        detail = ", ".join(
            f"{p} (plan: {ev}, this site: {sv})"
            for p, _kind, ev, sv in diffs)
        self.diags.add_warning(
            parent.info, call_node, f"{parent.cls_name}.construct",
            f"subcomponent {attr!r} ({site.cls_name}) at "
            f"{site.path} shares the plan built for the instance "
            f"at {existing.path or '<root>'}, but its construct "
            f"bindings differ in value: {detail}. One "
            f"{site.cls_name} plan serves both instances, so this "
            f"instance silently runs with the plan's bindings "
            f"(plan-sharing bindings defect; S3 guard - generation "
            f"is unchanged, the fix is the S1+D+G program)")

    def _sibling_act(self, parent, attr, stmt, site, existing):
        """S1 acted-on test for a plan-key hit (sibling
        plan-sharing program, stage 2). The pair is acted on -
        the site is marked live on the parent (its recorded
        bindings are delivered at init emission), every
        textually differing parameter joins the shared plan's
        no_fold_params (its body reads the value from the
        _init_state argument instead of the folded literal), and
        the S3 warning retires - iff ALL of:
        (i) the site has an instance in this tree and every
            differing parameter is value-classified at both
            sites. A gentime or cross-classified difference
            blocks the pair - above all cfg_entry_factory: a
            factory is called, not read, its identity already
            shapes the plan key, and it cannot ride the
            _init_state arguments (stage F, if ever ruled, is
            its fix);
        (ii) the site takes the init arm: its assignment is a
            top-level statement of the parent's construct. A
            guarded site's delivery is stage G's;
        (iii) the field-type gate passes for the site's
            instance (_elem_types_match, the T2-a gate): a
            parameter that changes a field type cannot be
            no-folded, because the Codon class is baked from
            the first instance.
        A pair that is not acted on keeps today's emission
        bit-for-bit and keeps its S3 warning. The no-fold set
        is driven by TEXTUAL binding difference (the T2-a
        test), while the decision is driven by the value diff:
        once a pair is acted on, every parameter whose binding
        tuple differs must not fold - including parameters
        whose values the evaluator could not compare, whose
        own text the init arm now delivers. All plan building
        completes in build_root before the Emitter reads
        no_fold_params (once, at emit_init_stmts), so acting
        here, incrementally at the key hit, needs no post-pass
        and no recompute."""
        if site.instance is None:
            return False
        diffs = self._sibling_diffs(parent, site, existing)
        if not diffs:
            return False
        if any(kind != "value" for _p, kind, _e, _s in diffs):
            return False
        if not (isinstance(stmt, ast.Assign)
                and any(stmt is s
                        for s in parent.info.construct_stmts)):
            return False
        if not self._elem_types_match(existing, site.instance):
            return False
        for p in set(site.bindings) | set(existing.bindings):
            if site.bindings.get(p) != existing.bindings.get(p):
                existing.no_fold_params.add(p)
        parent.sibling_live.add(attr)
        return True

    def _guard_chain(self, parent, stmt):
        """The chain of ast.If nodes enclosing a construct
        statement, outermost first, when the statement is
        reachable from the parent's top-level construct
        statements by descending through If bodies and orelse
        branches ONLY - or None when it is not (a top-level
        statement itself yields the empty chain). The emitter's
        guarded delivery (G) replays exactly this chain, so a
        site enclosed by anything else (a For, a While, a
        function body) is not G-deliverable: its guard cannot
        be replayed by descending the top-level statements the
        emitter walks."""
        found = None

        def rec(node, chain):
            nonlocal found
            if found is not None:
                return
            if node is stmt:
                found = chain
                return
            if isinstance(node, ast.If):
                for s2 in node.body:
                    rec(s2, chain + [node])
                for s2 in node.orelse:
                    rec(s2, chain + [node])

        for top in parent.info.construct_stmts:
            rec(top, [])
            if found is not None:
                break
        return found

    def _sibling_act_guarded(self, parent, attr, stmt, site,
                             existing):
        """G acted-on test for a plan-key hit at a GUARDED site
        (sibling plan-sharing program, stage 3 - the program's
        final stage). S1's test (ii) reserves guarded sites for
        this stage: the site's assignment is nested inside
        construct-time conditionals, so its delivery cannot be
        the top-level init arm - the emitter delivers it inside
        the replayed guard (the same condition expressions the
        model wrote), as construction + per-site _init_state
        built from the recorded site bindings. The pair is
        acted on iff S1's tests (i) and (iii) hold - the site
        has an instance in this tree, every differing parameter
        is value-classified at both sites (a gentime or
        cross-classified difference blocks the pair, above all
        cfg_entry_factory), and the field-type gate passes
        (_g_types_match: the T2-a gate with the component-list
        correction its docstring records) -
        and the site is reachable by If-descent alone
        (_guard_chain): the emitter replays exactly that chain,
        so any other enclosure keeps the warning and today's
        emission bit-for-bit. Acted on: the same consequences
        as S1 - every textually differing parameter joins the
        shared plan's no_fold_params, the site is marked live
        (sibling_live, so any fold path that reaches it
        delivers the recorded bindings) and guarded_live (the
        guarded surgery's target set) - and the S3 warning
        retires. The no-fold registration is performed HERE,
        at the key hit: the S1+D pricing provision that guarded
        sites' parameters would already sit in no_fold_params
        was not in the landed S1 code (its test (ii) returns
        before the registration loop), so G registers them
        itself as part of acting."""
        if site.instance is None:
            return False
        diffs = self._sibling_diffs(parent, site, existing)
        if not diffs:
            return False
        if any(kind != "value" for _p, kind, _e, _s in diffs):
            return False
        chain = self._guard_chain(parent, stmt)
        if not chain:
            return False
        if not self._g_types_match(existing, site.instance):
            return False
        for p in set(site.bindings) | set(existing.bindings):
            if site.bindings.get(p) != existing.bindings.get(p):
                existing.no_fold_params.add(p)
        parent.sibling_live.add(attr)
        parent.guarded_live.add(attr)
        return True

    def _g_types_match(self, sub, inst):
        """The field-type gate for a guarded pair (G): the T2-a
        gate (_elem_types_match) with one correction the
        flagship pair forces. The unmodified gate compares raw
        elaborated value types for every field, but a field the
        plan has classified as a component list is not carried
        in the plan's field types at all - component-list
        resolution deletes it (the elements are separate
        sub-plans, gated per element by T2's own resolution) -
        so the comparison reads the plan side as UNKNOWN and
        refuses EVERY pair whose child holds a component list,
        BTBv2CL's banks above all, for a reason unrelated to
        the differing parameters. Here a component-list field
        is compared structurally instead: the site instance's
        element count must equal the plan's resolved count (a
        differing count IS a structural difference - the shared
        plan declares exactly the plan instance's elements).
        Every other field compares exactly as the T2-a gate
        compares it."""
        info = sub.info
        for name, stmt in info.fields:
            val = stmt.value
            if isinstance(val, ast.Name) and val.id in sub.gentime:
                continue
            if name in sub.component_lists:
                if not hasattr(inst, name):
                    return False
                try:
                    n = len(getattr(inst, name))
                except TypeError:
                    return False
                if n != sub.component_lists[name]["count"]:
                    return False
                continue
            if hasattr(inst, name):
                t = value_type(getattr(inst, name))
                decl = None
                if isinstance(val, ast.Call) \
                        and isinstance(val.func, ast.Name) \
                        and val.func.id in info.closures:
                    decl = Inference._declared_ret(
                        info.closures[val.func.id])
                if decl is not None:
                    t = decl
            else:
                t = UNKNOWN
            if t != sub.field_types.get(name, UNKNOWN):
                return False
        return True

    def _register_attach_wiring(self, plan):
        """Attach methods (M4): a construct call
        s.<chain>.<attach>(<s-chains>) to a pure-attach class method
        declares a back-reference field on the chain's plan, filled
        by the caller at build time - the method-call form of
        pattern A (BAC wires the FTQ into the BPU this way, O3Core
        wires the forward-progress views)."""

        def rec(node):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                 ast.ClassDef, ast.Lambda)):
                return
            if isinstance(node, ast.Expr) \
                    and isinstance(node.value, ast.Call) \
                    and isinstance(node.value.func, ast.Attribute):
                call = node.value
                ch = _s_chain(call.func)
                if ch and len(ch) >= 2 and not call.keywords:
                    owner = self._resolve_sub_chain(plan, ch[:-1])
                    cand = owner.info.class_candidates.get(ch[-1]) \
                        if owner is not None else None
                    shape = _attach_shape(cand) if cand else None
                    if shape is not None:
                        field, names = shape
                        params = [a.arg for a in cand.args.args[1:]]
                        pos = {p: i for i, p in enumerate(params)}
                        chains, ok = [], True
                        for nm in names:
                            if pos.get(nm) is None \
                                    or pos[nm] >= len(call.args):
                                ok = False
                                break
                            ach = _s_chain(call.args[pos[nm]])
                            if ach is None:
                                ok = False
                                break
                            chains.append(ach)
                        targets = [self._chain_target_plan(plan, c)
                                   for c in chains] if ok else []
                        if ok and all(t is not None for t in targets):
                            if len(targets) == 1:
                                owner.backref_fields[field] = targets[0]
                            else:
                                owner.backref_tuples[field] = (
                                    "optional", ("tuple", tuple(
                                        ("component", t.key)
                                        for t in targets)))
                            owner.field_types.pop(field, None)
                            plan.attach_wiring.append(
                                (tuple(ch[:-1]), ch[-1], field, chains))
            for sub in ast.iter_child_nodes(node):
                rec(sub)

        for stmt in plan.info.construct_stmts:
            rec(stmt)

    def _resolve_callback_source(self, plan, text):
        """Resolve a callback source expression written in plan's
        construct: a bare name (a construct-local closure of plan)
        or an s-chain ending in a method/interface name, with an
        optional trailing .method. Returns (holder plan, method,
        owner chain from plan) or None."""
        if text in plan.info.closures:
            return (plan, text, ())
        try:
            node = ast.parse(text, mode="eval").body
        except SyntaxError:
            return None
        ch = _s_chain(node)
        if not ch:
            return None
        if ch[-1] == "method" and len(ch) >= 2:
            ch = ch[:-1]
            if len(ch) == 1:
                if ch[0] in plan.info.interfaces:
                    return (plan, ch[0], ())
                if ch[0] in plan.info.caller_ports \
                        and ch[0] in plan.info.connections:
                    # A bound caller port handed down: the callable
                    # is the connected callee's interface method
                    # (IEW passes its lsq_execute_store_data.method
                    # to ReadOperandMem; the holder is the LSQ).
                    sub_attr, callee = plan.info.connections[ch[0]]
                    holder = plan.sub_plans.get(sub_attr)
                    if holder is not None \
                            and callee in holder.info.interfaces:
                        return (holder, callee, (sub_attr,))
                return None
            owner = self._resolve_sub_chain(plan, ch[:-1])
            if owner is not None and ch[-1] in owner.info.interfaces:
                return (owner, ch[-1], tuple(ch[:-1]))
            return None
        if len(ch) == 1:
            if ch[0] in plan.info.interfaces:
                return (plan, ch[0], ())
            if ch[0] in plan.info.class_candidates:
                plan.info.closures[ch[0]] = \
                    plan.info.class_candidates[ch[0]]
                return (plan, ch[0], ())
            return None
        owner = self._resolve_sub_chain(plan, ch[:-1])
        if owner is None:
            return None
        if ch[-1] in owner.info.interfaces or ch[-1] in owner.info.closures:
            return (owner, ch[-1], tuple(ch[:-1]))
        if ch[-1] in owner.info.class_candidates:
            owner.info.closures[ch[-1]] = \
                owner.info.class_candidates[ch[-1]]
            return (owner, ch[-1], tuple(ch[:-1]))
        return None

    def _register_callbacks(self, plan):
        # Shape A: a cfg parameter stored into a field of the child,
        # whose binding in this plan is a callback source.
        for attr, sub in plan.sub_plans.items():
            for fname, stmt in sub.info.fields:
                if fname in sub.callback_fields:
                    continue
                if not isinstance(stmt, ast.Assign) \
                        or not isinstance(stmt.value, ast.Name):
                    continue
                b = sub.bindings.get(stmt.value.id)
                if b is None or b[0] != "expr":
                    continue
                res = self._resolve_callback_source(plan, b[1])
                if res is None:
                    continue
                holder, method, ochain = res
                sub.callback_fields[fname] = (holder, method)
                sub.backref_fields[fname] = holder
                sub.field_types.pop(fname, None)
                plan.callback_wiring.append((attr, fname, ochain))
        # Shape B: a direct construct assignment
        # s.<sub>.<field> = <callback source chain>.
        for stmt in plan.info.construct_stmts:
            if not isinstance(stmt, ast.Assign) \
                    or len(stmt.targets) != 1:
                continue
            tgt = stmt.targets[0]
            if not isinstance(tgt, ast.Attribute) \
                    or not isinstance(tgt.value, ast.Attribute) \
                    or not isinstance(tgt.value.value, ast.Name) \
                    or tgt.value.value.id != "s":
                continue
            sub = plan.sub_plans.get(tgt.value.attr)
            if sub is None \
                    or tgt.attr not in {f for f, _ in sub.info.fields} \
                    or tgt.attr in sub.callback_fields:
                continue
            ch = _s_chain(stmt.value)
            if not ch:
                continue
            text = "s." + ".".join(ch)
            res = self._resolve_callback_source(plan, text)
            if res is None:
                continue
            holder, method, ochain = res
            sub.callback_fields[tgt.attr] = (holder, method)
            sub.backref_fields[tgt.attr] = holder
            sub.field_types.pop(tgt.attr, None)
            plan.callback_stmts[(tgt.value.attr, tgt.attr)] = ochain

    # -- unwired caller ports (BL-3, M7) --------------------------------

    def _caller_port_uses(self, plan):
        """Caller ports of the plan that its bodies actually use
        (a call, an .rdy() call, or a .method/.rdy.method read) -
        the uses that emit verbatim into the engine and so name
        an attribute the class must carry."""
        used = set()
        ports = set(plan.info.caller_ports)
        if not ports:
            return used
        for _ctx, node in plan.all_bodies():
            for n in ast.walk(node):
                if isinstance(n, ast.Attribute) \
                        and is_s_attr(n) and n.attr in ports:
                    used.add(n.attr)
        return used

    def _caller_ret_evidence(self, plan, name, bodies):
        """The return type a caller port's calls must carry, from
        the call sites' own contexts: a discarded call (a bare
        statement) is None; a call returned from a body with a
        known signature, or assigned into a typed field, carries
        that type; a call consumed by an unpack assignment
        carries a Tuple of its elements' own downstream types,
        and a call assigned into a typed local's field carries
        the field's declared type (T2 placeholder completion);
        any other value-consuming use (an arithmetic operand, an
        argument, a condition) is the dialect's int. NONE_T when
        every site discards the value."""
        parents = {}
        sites = []
        for node in bodies:
            for n in ast.walk(node):
                for ch in ast.iter_child_nodes(n):
                    parents[id(ch)] = n
            for n in ast.walk(node):
                if isinstance(n, ast.Call) \
                        and isinstance(n.func, ast.Attribute) \
                        and is_s_attr(n.func) \
                        and n.func.attr == name:
                    sites.append((n, node))
        if not sites:
            return NONE_T
        evidence = None
        used_value = False
        for call, body in sites:
            p = parents.get(id(call))
            if p is None or isinstance(p, ast.Expr):
                continue
            used_value = True
            if isinstance(p, ast.Return):
                for table in (plan.helper_sigs, plan.method_sigs):
                    for k, (_a, r) in table.items():
                        if plan.info.closures.get(k) is body \
                                and r != NONE_T \
                                and type_complete(r):
                            evidence = r
            elif isinstance(p, ast.Assign) \
                    and len(p.targets) == 1:
                tgt = p.targets[0]
                if is_s_attr(tgt):
                    t = plan.field_types.get(tgt.attr, UNKNOWN)
                    if type_complete(t):
                        evidence = t
                elif isinstance(tgt, ast.Tuple):
                    t = self._caller_unpack_evidence(
                        plan, tgt, body, parents)
                    if t is not None:
                        evidence = t
                elif isinstance(tgt, ast.Attribute):
                    env = self._caller_local_env(plan, body)
                    t = self._caller_local_field_type(
                        plan, tgt, env)
                    if t is not None and type_complete(t):
                        evidence = t
            if evidence is not None:
                break
        if evidence is not None:
            return evidence
        return INT if used_value else NONE_T

    def _dc_field_type(self, dc_name, field):
        """A dataclass field's refined declared type, from the
        Inference registry; UNKNOWN when unregistered."""
        if self.inf is None:
            return UNKNOWN
        return self.inf.dc_field_types.get(dc_name, {}).get(
            field, UNKNOWN)

    def _caller_dc_of(self, plan, env, expr):
        """The dataclass name a value expression carries, per
        the evidence env; None when not evidenced."""
        t = self._caller_shallow_type(plan, env, expr)
        if t[0] == "optional":
            t = t[1]
        return t[1] if t[0] == "dataclass" else None

    def _caller_shallow_type(self, plan, env, expr):
        """A value expression's type from declared/in-plan
        evidence only (an s-field's or attribute's declared
        type, a local's env type, a list subscript's element,
        a call's harvested return). Else UNKNOWN - no guesses."""
        if is_s_attr(expr):
            return plan.field_types.get(expr.attr, UNKNOWN)
        if isinstance(expr, ast.Name):
            return env.get(expr.id, UNKNOWN)
        if isinstance(expr, ast.Attribute):
            dc = self._caller_dc_of(plan, env, expr.value)
            if dc is None:
                return UNKNOWN
            return self._dc_field_type(dc, expr.attr)
        if isinstance(expr, ast.Subscript):
            t = self._caller_shallow_type(plan, env, expr.value)
            if t[0] == "optional":
                t = t[1]
            return t[1] if t[0] == "list" else UNKNOWN
        if isinstance(expr, ast.Call) and is_s_attr(expr.func):
            for table in (plan.helper_sigs, plan.method_sigs):
                if expr.func.attr in table:
                    return Inference._sig_ret(
                        table[expr.func.attr][1])
            return UNKNOWN
        return UNKNOWN

    def _caller_local_env(self, plan, body):
        """Name -> Type for one body's parameters (typed by
        the enclosing function's harvested signature) and
        simply assigned locals (typed by the value's shallow
        evidence; two passes let assignment chains resolve)."""
        env = {}
        sig = None
        for table in (plan.helper_sigs, plan.method_sigs):
            for k, s in table.items():
                if plan.info.closures.get(k) is body:
                    sig = s
                    break
            if sig is not None:
                break
        if sig is not None and isinstance(body, ast.FunctionDef):
            params = [a.arg for a in body.args.args]
            if params and params[0] == "s":
                params = params[1:]
            for nm, t in zip(params, sig[0]):
                env[nm] = t
        assigns = [n for n in ast.walk(body)
                   if isinstance(n, ast.Assign)
                   and len(n.targets) == 1
                   and isinstance(n.targets[0], ast.Name)]
        for _ in range(2):
            for node in assigns:
                t = self._caller_shallow_type(plan, env,
                                              node.value)
                if t != UNKNOWN:
                    env[node.targets[0].id] = t
        return env

    def _caller_local_field_type(self, plan, target, env):
        """The declared type of a <local>.<field> assignment
        target, via the receiver's evidenced dataclass; None
        when the receiver's dataclass is unevidenced."""
        dc = self._caller_dc_of(plan, env, target.value)
        if dc is None:
            return None
        return self._dc_field_type(dc, target.attr)

    def _caller_store_type(self, plan, target, env):
        """The type a value stored into an assignment target
        must carry (a field's declared type, a typed container
        slot's element type); None when undeclared."""
        if is_s_attr(target):
            return plan.field_types.get(target.attr, UNKNOWN)
        if isinstance(target, ast.Attribute):
            return self._caller_local_field_type(plan, target,
                                                 env)
        if isinstance(target, ast.Subscript):
            t = self._caller_shallow_type(plan, env, target.value)
            if t[0] == "optional":
                t = t[1]
            return t[1] if t[0] == "list" else None
        return None

    def _caller_unpack_evidence(self, plan, target, body,
                                parents):
        """Tuple evidence for a call consumed by an unpack
        assignment (a, b = s.port(...)): each element's type
        from that name's own downstream uses in the same body -
        a store into a typed field/slot carries the declared
        type; a boolean-position use (an if/while/ternary test,
        through and/or/not) is bool; else the dialect's int.
        Conflicting declared types void the arm."""
        elts = target.elts
        if not elts or any(not isinstance(e, ast.Name)
                           for e in elts):
            return None
        env = self._caller_local_env(plan, body)
        out = []
        for elt in elts:
            declared = set()
            bool_use = False
            for n in ast.walk(body):
                if not (isinstance(n, ast.Name) and n.id == elt.id
                        and isinstance(n.ctx, ast.Load)):
                    continue
                p = parents.get(id(n))
                cur = n
                while isinstance(p, ast.BoolOp) or (
                        isinstance(p, ast.UnaryOp)
                        and isinstance(p.op, ast.Not)):
                    cur = p
                    p = parents.get(id(cur))
                if isinstance(p, (ast.If, ast.While, ast.IfExp)) \
                        and p.test is cur:
                    bool_use = True
                    continue
                if isinstance(p, ast.Assign) and p.value is n \
                        and len(p.targets) == 1:
                    t = self._caller_store_type(
                        plan, p.targets[0], env)
                    if t is not None and type_complete(t):
                        declared.add(t)
            if len(declared) > 1:
                return None
            if declared:
                out.append(next(iter(declared)))
            elif bool_use:
                out.append(BOOL)
            else:
                out.append(INT)
        return ("tuple", tuple(out))

    def _caller_declared_type(self, plan, name):
        """B9a: the return type a caller port DECLARES, read
        from its CallerIfcCL statement's Type= keyword - a
        declaration outranks call-site evidence (the T-ann /
        REM-3 discipline: resolve_unwired_callers built the
        placeholder's signature from evidence alone and never
        consulted the declaration, so a port declared
        Type=<dataclass> whose result is consumed by attribute
        reads got the int default). Type= naming a registered
        dataclass - or a complete annotation over registered
        dataclasses, the B9b List[...] form - is the
        placeholder's return type. Type=None, an absent Type=,
        an incomplete annotation, or a dataclass name this
        tree never materializes leaves the evidence path in
        charge (None here)."""
        stmt = plan.info.caller_ports.get(name)
        if stmt is None:
            return None
        call = None
        for n in ast.walk(stmt):
            if isinstance(n, ast.Call) \
                    and isinstance(n.func, ast.Name) \
                    and n.func.id == "CallerIfcCL":
                call = n
                break
        if call is None:
            return None
        kw = {k.arg: k.value for k in call.keywords}
        tnode = kw.get("Type")
        if tnode is None:
            return None
        if isinstance(tnode, ast.Constant) and tnode.value is None:
            return None
        t = annotation_type(ast.unparse(tnode))
        if not type_complete(t):
            return None
        # Every dataclass the annotation names must be one
        # this tree can materialize: register from the port's
        # home module (the namespace the declaration was
        # written in), then require the registry to carry it.
        self._register_type_class(t, plan.info.module)
        names = set()

        def collect(tt):
            if tt[0] == "dataclass":
                names.add(tt[1])
            elif tt[0] in ("list", "optional"):
                collect(tt[1])
            elif tt[0] == "dict":
                collect(tt[1])
                collect(tt[2])
            elif tt[0] == "tuple":
                for e in tt[1]:
                    collect(e)

        collect(t)
        if any(nm not in self.dataclasses for nm in names):
            return None
        return t

    def resolve_unwired_callers(self):
        """BL-3 (M7): a caller port the elaborated tree leaves
        unwired is dropped from the class mirror today while
        its call sites emit verbatim - the engine then fails
        its build on an attribute the class does not have,
        with no word at generation time (TlbiController's
        lsq_tlbi_inv, CacheCtrl's four ports, MMU's
        translate_result). The elaborated instance is the
        wiring evidence - PyMTL3 resolves every connect into
        it: a port whose method port is still None after
        elaboration is unwired IN THIS TREE (ports bound
        inside the component's own construct - connections,
        aliases - are wired by construction and never reach
        this test). An unwired port that the bodies use gets
        a placeholder from the Emitter: a callable object
        whose call and rdy() raise, matching PyMTL3's
        unconnected-call behaviour, and whose .method /
        .rdy.method read None, so the model's own wired-tests
        (port.rdy.method is None - ITLB's mem_read guard)
        read exactly as they do in Python. One E'-class
        warning per plan names every such port: the silent
        loss of a declared interface must never happen again,
        and a port wired by a parent in another tree is
        unaffected - the placeholder exists only where this
        tree leaves the port unwired."""
        for plan in self.plans.values():
            info = plan.info
            if not info.caller_ports:
                continue
            used = self._caller_port_uses(plan)
            unwired = []
            for name in info.caller_ports:
                if name in info.connections \
                        or name in plan.aliases:
                    continue
                if name not in used:
                    continue
                inst = plan.instance
                if inst is not None:
                    port = getattr(inst, name, None)
                    if port is not None:
                        m = getattr(getattr(port, "method", None),
                                    "method", None)
                        if m is not None:
                            continue  # wired in this tree
                unwired.append(name)
            if not unwired:
                continue
            bodies = [node for _ctx, node in plan.all_bodies()]
            for name in unwired:
                cargs, _r = plan.caller_sigs.get(name,
                                                 ([], NONE_T))
                ret = self._caller_declared_type(plan, name)
                if ret is None:
                    ret = self._caller_ret_evidence(plan, name,
                                                    bodies)
                plan.unwired_callers[name] = (cargs, ret)
            names = ", ".join(sorted(unwired))
            self.diags.add_warning(
                info, info.caller_ports[sorted(unwired)[0]],
                f"caller port {sorted(unwired)[0]}",
                f"caller port(s) {names} of {info.cls_name} are "
                f"not connected in this tree: the class mirror "
                f"carries a placeholder for each - calling it "
                f"(or its rdy()) raises, and its .method / "
                f".rdy.method read None, matching PyMTL3's "
                f"unconnected-port behaviour. At baseline the "
                f"mirror dropped the port(s) silently and the "
                f"generated engine could not build. Wire the "
                f"port(s) in a parent to give them real "
                f"targets.")

    # -- wired caller ports (B4) ---------------------------------------
    #
    # A caller port wired by a PARENT (s.<sub>.<port> //=
    # s.<other>.<callee> in the parent's construct - the model's
    # normal wiring style) was recorded nowhere the owner's plan
    # could see: the owner got no port object at all, so the
    # body's call, its .rdy() call and its .rdy.method wired-test
    # all emitted verbatim against a missing attribute and the
    # engine could not build (generation stayed silent - the
    # elaborated-instance test in resolve_unwired_callers saw the
    # port as wired and skipped it). The fix is (T-b) proxy
    # materialization: the owner carries one port object for the
    # port (the BL-3 placeholder's shape plus a target slot);
    # the DECLARING plan's _init_state binds the slot to the
    # ultimate callee's bound method at the //= statement, so
    # the call, the rdy() call and the wired-test all land
    # verbatim. PyMTL3 method nets resolve transitively, so a
    # value chain that lands on another caller port is chased
    # through that port's own wiring to the ultimate callee
    # (probe-verified against the fork: pass-through and
    # owner-forwarded chains read the callee's method/rdy
    # exactly). A wiring whose chase leaves the declaring plan's
    # subtree, or that no recorded statement declares, is left
    # exactly as before (no object) - never a guessed target.

    def _resolve_port_chain(self, plan, chain):
        """Resolve an s-chain written in plan's construct whose
        last element must be a caller port: walk subcomponent
        hops, splicing alias chains as _resolve_chain_ifc does.
        Returns (owner plan, resolved sub chain from plan, port
        name) or None."""
        cur = plan
        hops = list(chain)
        resolved = []
        i = 0
        guard = 0
        while i < len(hops):
            guard += 1
            if guard > 64:
                return None
            hop = hops[i]
            if hop in cur.aliases:
                hops = hops[:i] + list(cur.aliases[hop]) \
                    + hops[i + 1:]
                continue
            if i == len(hops) - 1:
                if hop in cur.info.caller_ports:
                    return (cur, tuple(resolved), hop)
                return None
            sub = cur.sub_plans.get(hop)
            if sub is None:
                return None
            resolved.append(hop)
            cur = sub
            i += 1
        return None

    def _resolve_value_chain(self, plan, chain, depth=0):
        """Resolve an s-chain written in plan's construct to the
        ultimate callee it names: the chain bottoms out at a
        callee interface, or at a caller port whose own wiring
        is chased (see _chase_caller_port). Returns (holder
        plan, resolved sub chain from plan, callee name,
        has_rdy) or None."""
        if len(chain) == 1:
            name = chain[0]
            if name in plan.info.interfaces:
                return (plan, (), name,
                        plan.info.interfaces[name][1] is not None)
            return None
        cur = plan
        hops = list(chain)
        resolved = []
        i = 0
        guard = 0
        while i < len(hops):
            guard += 1
            if guard > 64:
                return None
            hop = hops[i]
            if hop in cur.aliases:
                hops = hops[:i] + list(cur.aliases[hop]) \
                    + hops[i + 1:]
                continue
            if i == len(hops) - 1:
                if hop in cur.info.interfaces:
                    return (cur, tuple(resolved), hop,
                            cur.info.interfaces[hop][1] is not None)
                if hop in cur.info.caller_ports:
                    return self._chase_caller_port(
                        plan, tuple(resolved), cur, hop, depth)
                return None
            sub = cur.sub_plans.get(hop)
            if sub is None:
                return None
            resolved.append(hop)
            cur = sub
            i += 1
        return None

    def _chase_caller_port(self, root_plan, prefix, holder, name,
                           depth):
        """The ultimate callee behind the caller port `name` of
        plan `holder`, reached from root_plan by the resolved
        sub chain `prefix`. The port's own wiring is either its
        owner's declared connection (the IEW shape: the owner
        forwards its port to its own subcomponent's callee) or
        a parent-declared wiring some plan in root_plan's
        subtree (root_plan itself included) declares for it.
        Returns the _resolve_value_chain tuple, re-rooted at
        root_plan, or None when the chase would leave
        root_plan's subtree (an uncle branch a downward chain
        cannot name)."""
        if depth > 8:
            return None
        if name in holder.info.connections:
            sub_attr, callee = holder.info.connections[name]
            sub = holder.sub_plans.get(sub_attr)
            if sub is not None and callee in sub.info.interfaces:
                return (sub, prefix + (sub_attr,), callee,
                        sub.info.interfaces[callee][1] is not None)
            return None
        found = self._find_declared_wiring(holder, name)
        if found is None:
            return None
        dplan, dvchain = found
        if dplan is root_plan:
            return self._resolve_value_chain(root_plan, dvchain,
                                             depth + 1)
        rel = self._chain_to_descendant(root_plan, dplan)
        if rel is None:
            return None
        val = self._resolve_value_chain(dplan, dvchain, depth + 1)
        if val is None:
            return None
        hplan, hchain, callee, has_rdy = val
        return (hplan, rel + hchain, callee, has_rdy)

    def _find_declared_wiring(self, owner, name):
        """(declaring plan, value chain) of a recorded
        parent-declared wiring whose target resolves to the
        caller port (owner, name), or None. First match wins -
        the S3 plan-sharing caveat applies as it does to
        backrefs: plans are shared by class key, so the wiring
        is a property of the owner's class in this tree."""
        for dplan in self.plans.values():
            for tchain, vchain, _stmt in dplan.info.port_wirings:
                tgt = self._resolve_port_chain(dplan, tchain)
                if tgt is not None and tgt[0] is owner \
                        and tgt[2] == name:
                    return (dplan, vchain)
        return None

    def _chain_to_descendant(self, plan, target):
        """The sub-attr chain from plan down to the descendant
        plan `target` (identity), or None. Depth-first, first
        match - the chain is structural (the shared class's
        shape), as with backref wiring."""
        if plan is target:
            return ()
        for attr, sub in plan.sub_plans.items():
            rel = self._chain_to_descendant(sub, target)
            if rel is not None:
                return (attr,) + rel
        return None

    def resolve_wired_callers(self):
        """B4: give every ancestor-wired caller port a proxy.
        Phase 1 resolves each plan's recorded parent-declared
        wirings (top-level construct statements only - a nested
        wiring keeps today's behaviour exactly) to a binding
        the declaring plan's _init_state emits. Phase 2 marks
        the ports: a caller port the bodies use, that this
        tree's elaborated instance shows wired (the
        resolve_unwired_callers test), that no own-construct
        connection or alias covers, and that a resolved binding
        names, carries a proxy with the same signature the
        unwired placeholder would have harvested."""
        for plan in self.plans.values():
            info = plan.info
            if not info.port_wirings:
                continue
            top = {id(s) for s in info.construct_stmts}
            for tchain, vchain, stmt in info.port_wirings:
                if id(stmt) not in top:
                    continue
                tgt = self._resolve_port_chain(plan, tchain)
                if tgt is None:
                    continue
                owner, lhs_chain, port = tgt
                val = self._resolve_value_chain(plan, vchain)
                if val is None:
                    continue
                _holder, rhs_chain, callee, has_rdy = val
                plan.port_binding_stmts[id(stmt)] = (
                    owner, lhs_chain, port, rhs_chain, callee,
                    has_rdy)
                self._wired_bindings.setdefault(id(owner),
                                                set()).add(port)
        for plan in self.plans.values():
            info = plan.info
            if not info.caller_ports:
                continue
            bound = self._wired_bindings.get(id(plan), set())
            if not bound:
                continue
            used = self._caller_port_uses(plan)
            bodies = None
            for name in info.caller_ports:
                if name not in bound or name not in used:
                    continue
                if name in info.connections \
                        or name in plan.aliases \
                        or name in plan.unwired_callers:
                    continue
                inst = plan.instance
                wired = False
                if inst is not None:
                    port = getattr(inst, name, None)
                    if port is not None:
                        m = getattr(getattr(port, "method", None),
                                    "method", None)
                        wired = m is not None
                if not wired:
                    continue
                if bodies is None:
                    bodies = [node for _ctx, node
                              in plan.all_bodies()]
                cargs, _r = plan.caller_sigs.get(name,
                                                 ([], NONE_T))
                ret = self._caller_declared_type(plan, name)
                if ret is None:
                    ret = self._caller_ret_evidence(plan, name,
                                                    bodies)
                plan.wired_callers[name] = (cargs, ret)

    # -- interface arrays (M3) ------------------------------------------

    def _binding_int(self, plan, expr):
        if isinstance(expr, ast.Constant) and isinstance(expr.value, int):
            return expr.value
        name = None
        if isinstance(expr, ast.Name):
            name = expr.id
        elif isinstance(expr, ast.Attribute) \
                and isinstance(expr.value, ast.Name) \
                and expr.value.id == "s":
            name = expr.attr
        if name is not None:
            b = plan.bindings.get(name)
            if b is not None and isinstance(b[1], int):
                return b[1]
            v = plan.info.constants.get(name)
            if isinstance(v, int):
                return v
        return None

    def _guard_ok(self, plan, test):
        if isinstance(test, ast.Constant):
            return bool(test.value)
        if isinstance(test, ast.Name) or (
                isinstance(test, ast.Attribute)
                and isinstance(test.value, ast.Name)
                and test.value.id == "s"):
            v = self._binding_int(plan, test)
            if v is not None:
                return bool(v)
            name = test.id if isinstance(test, ast.Name) else test.attr
            b = plan.bindings.get(name)
            return bool(b[1]) if b is not None else False
        if isinstance(test, ast.Compare) and len(test.ops) == 1 \
                and isinstance(test.ops[0], (ast.Eq, ast.NotEq)):
            lv = self._binding_int(plan, test.left)
            rv = self._binding_int(plan, test.comparators[0])
            if lv is not None and rv is not None:
                return (lv == rv) == isinstance(test.ops[0], ast.Eq)
        return False

    def _guard_value(self, plan, test, _depth=0):
        """The definitive boolean value of a construct guard for
        this plan, or None when not determinable: literals, plan
        bindings, comparisons and boolean combinations over
        generation-time integers, and s-fields whose defining
        assignment is itself such an expression (a derived config
        flag, e.g. s.cfg_has_int = cfg_num_int_regs > 0)."""
        if isinstance(test, ast.Constant):
            if isinstance(test.value, (bool, int)):
                return bool(test.value)
            return None
        if isinstance(test, ast.UnaryOp) \
                and isinstance(test.op, ast.Not):
            v = self._guard_value(plan, test.operand, _depth)
            return None if v is None else not v
        if isinstance(test, ast.BoolOp):
            vals = [self._guard_value(plan, v, _depth)
                    for v in test.values]
            if isinstance(test.op, ast.And):
                if any(v is False for v in vals):
                    return False
                return True if all(v is True for v in vals) else None
            if any(v is True for v in vals):
                return True
            return False if all(v is False for v in vals) else None
        if isinstance(test, ast.Compare) and len(test.ops) == 1:
            lv = self._gentime_int(plan, test.left)
            rv = self._gentime_int(plan, test.comparators[0])
            if lv is None or rv is None:
                return None
            op = test.ops[0]
            if isinstance(op, ast.Eq):
                return lv == rv
            if isinstance(op, ast.NotEq):
                return lv != rv
            if isinstance(op, ast.Lt):
                return lv < rv
            if isinstance(op, ast.LtE):
                return lv <= rv
            if isinstance(op, ast.Gt):
                return lv > rv
            if isinstance(op, ast.GtE):
                return lv >= rv
            return None
        v = self._binding_int(plan, test)
        if v is not None:
            return bool(v)
        if _depth < 2 and is_s_attr(test):
            stmt = plan.info.field_nodes.get(test.attr)
            if stmt is not None:
                return self._guard_value(plan, stmt.value, _depth + 1)
        return None

    def _expand_ifc_chain(self, decl, base, segs, i):
        out = []
        if base[0] == "name":
            elems = decl["locals"].get(base[1])
            if elems is None or i >= len(elems):
                return None
            out.extend(elems[i])
            if not segs or segs[0][0] != "sub":
                return None
            segs = segs[1:]
        elif base[0] != "s":
            return None
        for sgi in segs:
            if sgi[0] == "sub" and sgi[1][0] == "name":
                out.append(("sub", ("lit", i)))
            else:
                out.append(sgi)
        return out

    def _gentime_int(self, plan, expr, _depth=0):
        """The integer value of a generation-time expression:
        literals, names / s-attributes bound by the plan (following
        field indirection: s._cfg_x = <param expr>), class
        constants, and integer arithmetic over those. None when
        not determinable."""
        if isinstance(expr, ast.Constant) \
                and isinstance(expr.value, int) \
                and not isinstance(expr.value, bool):
            return expr.value
        if isinstance(expr, ast.UnaryOp) \
                and isinstance(expr.op, ast.USub):
            v = self._gentime_int(plan, expr.operand, _depth)
            return -v if v is not None else None
        if isinstance(expr, ast.BinOp) and isinstance(
                expr.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv,
                          ast.Mod)):
            l = self._gentime_int(plan, expr.left, _depth)
            r = self._gentime_int(plan, expr.right, _depth)
            if l is None or r is None:
                return None
            if isinstance(expr.op, ast.Add):
                return l + r
            if isinstance(expr.op, ast.Sub):
                return l - r
            if isinstance(expr.op, ast.Mult):
                return l * r
            if r == 0:
                return None
            if isinstance(expr.op, ast.FloorDiv):
                return l // r
            return l % r
        v = self._binding_int(plan, expr)
        if v is not None:
            return v
        if _depth < 2 and is_s_attr(expr):
            stmt = plan.info.field_nodes.get(expr.attr)
            if stmt is not None and isinstance(
                    stmt.value, (ast.Name, ast.Attribute,
                                 ast.Constant, ast.BinOp)):
                return self._gentime_int(plan, stmt.value, _depth + 1)
        return None

    def _runtime_written_fields(self, info):
        """The s-attributes rebound (Assign/AugAssign) in any of
        the class's runtime bodies - update blocks, construct-
        local defs and factories, plain class methods. A field
        NOT in this set is bound once, in construct, and never
        rebound afterwards: a construction-time constant, whose
        captured-by-value and read-through-s meanings coincide.
        Cached on the info; computed from extracted bodies only,
        which are complete before any plan is built."""
        cached = getattr(info, "_runtime_written", None)
        if cached is not None:
            return cached
        written = set()
        bodies = [node for _, node in info.blocks.values()]
        bodies += list(info.closures.values())
        bodies += list(info.factories.values())
        bodies += list(info.class_candidates.values())
        for node in bodies:
            written |= s_attrs_assigned(node)
        info._runtime_written = written
        return written

    def _factory_s_arg_ok(self, plan, expr):
        """T1 admissibility of an s-rooted factory argument: the
        expression is a single s.<attr> naming a declared field
        of the class that is bound in construct and never rebound
        in any runtime body (a cfg field - e.g. FUPool's
        s.cfg_fu_opclasses_int, built from a construct parameter
        by a construct-local helper and read-only thereafter).
        Substituting it leaves a field read in the synthetic
        closure, which returns the very object the Python
        closure captured, because the field is never rebound.
        A runtime state field (rebound in a block or method),
        a method name, an undeclared attribute, or a deeper
        s-rooted chain is NOT admissible and keeps refusing -
        the mechanism never substitutes a guess."""
        if not is_s_attr(expr):
            return False
        info = plan.info
        if expr.attr not in info.field_nodes:
            return False
        return expr.attr not in self._runtime_written_fields(info)

    def _fold_gentime(self, plan, expr):
        """Fold a factory call-site argument to a Constant when it
        is a generation-time integer expression; return the
        expression unchanged when it is already admissible to
        factory substitution (a constant, a plain name, a non-s
        attribute, or - T1 - an s-rooted cfg field per
        _factory_s_arg_ok); None when neither."""
        v = self._gentime_int(plan, expr)
        if v is not None:
            return ast.Constant(value=v)
        if isinstance(expr, (ast.Constant, ast.Name)):
            return expr
        if isinstance(expr, ast.Attribute):
            root = expr
            while isinstance(root, ast.Attribute):
                root = root.value
            if isinstance(root, ast.Name) and root.id != "s":
                return expr
            if self._factory_s_arg_ok(plan, expr):
                return expr
        return None

    def _fold_factory_call(self, plan, call):
        args = []
        for a in call.args:
            f = self._fold_gentime(plan, a)
            if f is None:
                return None
            args.append(f)
        kws = []
        for k in call.keywords:
            if k.arg is None:
                return None
            f = self._fold_gentime(plan, k.value)
            if f is None:
                return None
            kws.append(ast.keyword(arg=k.arg, value=f))
        call.args, call.keywords = args, kws
        return call

    def _resolve_factory_for(self, plan, info, ename, kind, call):
        """ModelInfo._resolve_factory, plan-side: the factory def
        may already have been consumed into info.factories by an
        earlier plan, and a synthetic closure already registered
        under this element's name (same name => same literal
        bindings, which the element name encodes) is reused."""
        fname = call.func.id
        synth = f"{fname}__{ename}" + ("__rdy" if kind == "rdy"
                                       else "")
        known = getattr(info, "_callee_synths", None)
        if known is None:
            known = info._callee_synths = set()
        if synth in known:
            return ("fn", synth)
        fnode = info.closures.get(fname)
        if fnode is None:
            fnode = info.factories.get(fname)
        if fnode is None or (call.keywords and any(
                k.arg is None for k in call.keywords)):
            return None
        if any(isinstance(a, ast.Starred) for a in call.args):
            return None
        params = [a.arg for a in fnode.args.args] \
            + [a.arg for a in fnode.args.kwonlyargs]
        defaults = {}
        da = fnode.args.defaults
        for a, d in zip(fnode.args.args[len(fnode.args.args)
                                        - len(da):], da):
            defaults[a.arg] = d
        for a, d in zip(fnode.args.kwonlyargs, fnode.args.kw_defaults):
            if d is not None:
                defaults[a.arg] = d
        bindings = {}
        for name, val in zip(params, call.args):
            bindings[name] = val
        for kw in call.keywords:
            bindings[kw.arg] = kw.value
        for name in params:
            if name not in bindings:
                if name not in defaults:
                    return None
                bindings[name] = defaults[name]
        for val in bindings.values():
            if isinstance(val, ast.Constant):
                continue
            if isinstance(val, ast.Name):
                continue
            if isinstance(val, ast.Attribute):
                root = val
                while isinstance(root, ast.Attribute):
                    root = root.value
                if isinstance(root, ast.Name) and root.id != "s":
                    continue
                if isinstance(root, ast.Name) and root.id == "s" \
                        and self._factory_s_arg_ok(plan, val):
                    # T1: an s-rooted cfg field substitutes as a
                    # field read in the synthetic closure.
                    continue
            return None
        inner_defs = [n for n in fnode.body
                      if isinstance(n, ast.FunctionDef)]
        # The factory's OWN returns only: a plain ast.walk would
        # also collect the inner method's returns, and the check
        # below would fail for every factory whose method returns
        # a value.
        returns = []

        def _own(n):
            for ch in ast.iter_child_nodes(n):
                if isinstance(ch, (ast.FunctionDef,
                                   ast.AsyncFunctionDef, ast.Lambda)):
                    continue
                if isinstance(ch, ast.Return):
                    if ch.value is not None:
                        returns.append(ch.value)
                    continue
                _own(ch)

        _own(fnode)
        if not returns:
            return None
        if len(inner_defs) == 1 and all(
                isinstance(r, ast.Name) and r.id == inner_defs[0].name
                for r in returns):
            # Factory-body locals the inner def captures (plain
            # single-name assignments outside the inner def, e.g.
            # _base = _cls_to_base[cls_name]) are replayed at the
            # head of the synthetic body: the specialization must
            # carry the factory's own computation, or the captured
            # names are unknown in it. Any other factory-body
            # statement shape is outside the mechanism.
            prefix = []
            for st in fnode.body:
                if st is inner_defs[0] \
                        or isinstance(st, ast.Return):
                    continue
                if isinstance(st, ast.Assign) \
                        and len(st.targets) == 1 \
                        and isinstance(st.targets[0], ast.Name):
                    prefix.append(copy.deepcopy(st))
                    continue
                return None
            inner = copy.deepcopy(inner_defs[0])
            if synth in info.closures:
                return None
            inner.name = synth
            if prefix:
                inner.body = prefix + inner.body
            ModelInfo._substitute(inner, bindings)
            info.closures[synth] = inner
            known.add(synth)
            return ("fn", synth)
        if any(isinstance(st, ast.Assign) for st in fnode.body):
            return None
        lambdas = [r for r in returns if isinstance(r, ast.Lambda)]
        if len(lambdas) == len(returns) and len(lambdas) == 1:
            lam = copy.deepcopy(lambdas[0])
            ModelInfo._substitute(lam, bindings)
            return ("lambda", lam)
        return None

    def _callee_counts(self, plan, name, decl):
        """The element counts of a callee-array declaration for
        this plan: from the elaborated instance (ground truth),
        cross-checked against counts resolved from the plan's
        bindings; either source alone suffices, disagreement or
        indeterminacy does not classify."""
        dims = decl["dims"]
        if dims and dims[0][0] == "litcount":
            return (dims[0][1],)
        from_inst = None
        inst = plan.instance
        if inst is not None and hasattr(inst, name):
            cur = [getattr(inst, name)]
            counts, ok = [], True
            for _ in dims:
                if not all(isinstance(x, list) for x in cur):
                    ok = False
                    break
                lens = {len(x) for x in cur}
                if len(lens) != 1:
                    ok = False
                    break
                counts.append(lens.pop())
                cur = [e for x in cur for e in x]
            if ok and all(isinstance(e, CalleeIfcCL) for e in cur):
                from_inst = tuple(counts)
        from_bind = []
        for var, bound in dims:
            c = self._gentime_int(plan, bound)
            if c is None:
                from_bind = None
                break
            from_bind.append(c)
        if from_bind is not None:
            from_bind = tuple(from_bind)
        if from_inst is not None and from_bind is not None \
                and from_inst != from_bind:
            return None
        counts = from_inst if from_inst is not None else from_bind
        if counts is None or any(c <= 0 or c > 64 for c in counts):
            return None
        return counts

    def _callee_elem_refs(self, plan, decl, idx, ename):
        """(method_ref, rdy_ref, factory names used) for one
        callee-array element: the comprehension variables in the
        element's CalleeIfcCL call are substituted by the
        element's literal indices, gentime factory arguments are
        folded, and factory-made refs resolve to synthetic
        closures. None when any ref is unresolvable."""
        info = plan.info
        dims = decl["dims"]
        if dims and dims[0][0] == "litcount":
            template, bindings = decl["elt"][idx[0]], {}
        else:
            template = decl["elt"]
            bindings = {var: ast.Constant(value=k)
                        for (var, _), k in zip(dims, idx)}
        call = copy.deepcopy(template)
        if bindings:
            for k in call.keywords:
                _substitute_names(k.value, bindings)
        kw = {k.arg: k.value for k in call.keywords}
        out, used = [], set()
        for kind in ("method", "rdy"):
            node = kw.get(kind)
            ref = info._ref(node) if node is not None else None
            if ref is not None and ref[0] == "factory":
                fcall = ref[1]
                if self._fold_factory_call(plan, fcall) is None:
                    return None
                ref = self._resolve_factory_for(
                    plan, info, ename, kind, fcall)
                if ref is None:
                    return None
                used.add(fcall.func.id)
            if ref is not None and ref[0] == "bad":
                return None
            out.append(ref)
        return (out[0], out[1], used)

    def _resolve_factory_ifcs(self, plan):
        """T1: retry factory-made method=/rdy= refs on direct
        interfaces that extraction-time resolution degraded to
        "bad" because a call-site argument is rooted at s.
        Extraction has no plan, so it cannot tell a cfg field
        from a state field; with this plan built, _fold_gentime
        admits an s-rooted argument that names a construct-bound
        field (_factory_s_arg_ok) and _resolve_factory_for - the
        gap-2 plan-side specialization - synthesizes the closure
        exactly as for literal arguments. A ref that still does
        not resolve keeps its "bad" form and its diagnostic,
        unchanged. A factory consumed by a successful retry
        moves from closures to factories, mirroring
        ModelInfo._resolve_factory_refs, so its body is no
        longer scanned as a plain helper (the source of the
        inner def's unknown-parameter problems)."""
        info = plan.info
        used = set()
        for ifc, (mref, rref, stmt) in list(info.interfaces.items()):
            resolved, changed = [], False
            for kind, ref in (("method", mref), ("rdy", rref)):
                if ref is not None and ref[0] == "bad" \
                        and isinstance(ref[1], ast.Call) \
                        and isinstance(ref[1].func, ast.Name) \
                        and (ref[1].func.id in info.closures
                             or ref[1].func.id in info.factories):
                    call = copy.deepcopy(ref[1])
                    if self._fold_factory_call(plan, call) \
                            is not None:
                        new_ref = self._resolve_factory_for(
                            plan, info, ifc, kind, call)
                        if new_ref is not None:
                            used.add(ref[1].func.id)
                            resolved.append(new_ref)
                            changed = True
                            continue
                resolved.append(ref)
            if changed:
                info.interfaces[ifc] = (resolved[0], resolved[1],
                                        stmt)
        for name in used:
            if name in info.closures:
                info.factories[name] = info.closures.pop(name)

    def _resolve_callee_arrays(self, plan):
        """Callee interface arrays (gap-2): when a callee-array
        declaration's guards hold for this plan and its dimension
        counts resolve, register one interface per element under
        the name the setattr form synthesized - <F>_<i> /
        <F>_<i>_<j> - with factory-made method/rdy refs
        specialized per element. The array name leaves the plan's
        field types: the family is interface surface, not state.
        Anything unresolvable is not classified and keeps its
        field problems - the mechanism never guesses."""
        info = plan.info
        if not info.callee_array_decls:
            return
        import itertools
        for name, decl in info.callee_array_decls.items():
            if name not in plan.field_types \
                    or name in plan.callee_arrays:
                continue
            gvals = [self._guard_value(plan, g)
                     for g in decl["guards"]]
            if any(v is False for v in gvals):
                # The declaration's guard is definitively off for
                # this plan (e.g. an unconfigured register class):
                # the array does not exist here. It is wiring, not
                # state, so the field drops rather than reporting
                # an element-type problem for an absent family.
                plan.dropped_fields.add(name)
                continue
            if not all(v is True for v in gvals):
                continue
            counts = self._callee_counts(plan, name, decl)
            if counts is None:
                continue
            elems, used, ok = {}, set(), True
            for idx in itertools.product(*(range(c) for c in counts)):
                ename = name + "".join(f"_{k}" for k in idx)
                got = self._callee_elem_refs(plan, decl, idx, ename)
                if got is None or got[0] is None:
                    ok = False
                    break
                elems[idx] = (ename, got[0], got[1])
                used |= got[2]
            if not ok:
                continue
            for idx, (ename, mref, rref) in elems.items():
                cur = info.interfaces.get(ename)
                if cur is not None and (
                        _ref_key(cur[0]) != _ref_key(mref)
                        or _ref_key(cur[1]) != _ref_key(rref)):
                    ok = False
                    break
            if not ok:
                continue
            for idx, (ename, mref, rref) in elems.items():
                if ename not in info.interfaces:
                    info.interfaces[ename] = (mref, rref, decl["stmt"])
            for fname in used:
                if fname in info.closures:
                    info.factories[fname] = info.closures.pop(fname)
            plan.callee_arrays[name] = {
                "counts": counts,
                "elements": {idx: ename
                             for idx, (ename, _, _) in elems.items()}}
            del plan.field_types[name]

    def _call_bindings(self, parent_plan, sub_info, call_node):
        """(bindings, gentime) for one component construction call,
        classified exactly as _build_plan classifies a named
        subcomponent's call; (None, None) when the call carries a
        **kwargs expansion, which no binding discipline covers."""
        if any(k.arg is None for k in call_node.keywords):
            return None, None
        bindings, gentime = {}, {}
        pos = list(call_node.args)
        kw = {k.arg: k.value for k in call_node.keywords}
        names = [p for p, _ in sub_info.params]
        for i, a in enumerate(pos):
            if i < len(names):
                kw[names[i]] = a
        for pname, dtext in sub_info.params:
            if pname in kw:
                b = self._bind_kwarg(parent_plan, kw[pname])
                if b[0] == "gentime":
                    gentime[pname] = b[1]
                else:
                    bindings[pname] = b
            elif dtext is not None:
                v = self._eval_default(sub_info, dtext)
                bindings[pname] = ("literal", v) if v is not self._FAIL \
                    else ("expr", dtext)
        return bindings, gentime

    def _elem_types_match(self, sub, inst):
        """The T2 verification gate: an element instance's field
        types, computed exactly as _build_plan computes the
        representative element's, must equal the shared plan's -
        an element whose differing bindings change its structure
        refuses classification in this parent rather than emitting
        against a plan that does not describe it."""
        info = sub.info
        for name, stmt in info.fields:
            val = stmt.value
            if isinstance(val, ast.Name) and val.id in sub.gentime:
                continue
            if hasattr(inst, name):
                t = value_type(getattr(inst, name))
                decl = None
                if isinstance(val, ast.Call) \
                        and isinstance(val.func, ast.Name) \
                        and val.func.id in info.closures:
                    decl = Inference._declared_ret(
                        info.closures[val.func.id])
                if decl is not None:
                    t = decl
            else:
                t = UNKNOWN
            if t != sub.field_types.get(name, UNKNOWN):
                return False
        return True

    def _resolve_component_lists(self, plan):
        """Component lists (T2-a): when a component-list
        declaration's elaborated value is a list of components of
        the declared element class, the count cross-checks against
        the folded range bound, and every element instance's field
        types match the representative element's plan (the
        verification gate), register one sub-plan per element
        under <F>_<i> - ordinary sub-plans, so lifecycle, schedule
        ownership (F3 pass 0) and emission flow unchanged - and
        record the list as wiring in plan.component_lists. The
        plan is built ONCE per (parent plan, element class) from
        element 0; per-element difference is confined to the
        _init_state arguments, emitted per element site from this
        plan's own per-element bindings (the one place the
        plan-sharing bindings defect would bite). Anything
        unresolvable is not classified and keeps its field type
        and its schedule warnings - the mechanism never guesses."""
        info = plan.info
        if not info.component_list_decls:
            return
        for name, decl in info.component_list_decls.items():
            if name not in plan.field_types \
                    or name in plan.component_lists:
                continue
            inst = plan.instance
            elems = getattr(inst, name, None) \
                if inst is not None else None
            if not isinstance(elems, (list, tuple)) or not elems:
                continue
            if not all(isinstance(e, Component) for e in elems):
                continue
            elt = decl["elt"]
            templates = elt if isinstance(elt, list) \
                else [elt] * len(elems)
            if len(templates) != len(elems):
                continue
            cls0 = info._callable_class(templates[0].func)
            if cls0 is None or not all(type(e) is cls0
                                       for e in elems):
                continue
            bound = decl["bound"]
            if isinstance(bound, tuple):
                if bound[1] != len(elems):
                    continue
            else:
                want = self._gentime_int(plan, bound)
                if want is not None and want != len(elems):
                    continue
            sub_info = self.get_info(cls0)
            self.scan_module_dataclasses(sub_info)
            all_bindings, ok = [], True
            for i, tpl in enumerate(templates):
                call = copy.deepcopy(tpl)
                if decl["var"] is not None:
                    call = _substitute_index_var(
                        call, decl["var"], i)
                    if call is None:
                        ok = False
                        break
                b, g = self._call_bindings(plan, sub_info, call)
                if b is None:
                    ok = False
                    break
                all_bindings.append((b, g))
            if not ok:
                continue
            bindings0, gentime0 = all_bindings[0]
            if any(g != gentime0 for _, g in all_bindings):
                # Gentime (factory) bindings are part of the
                # plan's identity (its entry type is in the key);
                # elements that differ in them are not one list.
                continue
            before = set(self.plans)
            sub = Plan(self, sub_info, elems[0], bindings0, gentime0,
                       plan.path + "." + f"{name}_0")
            created = False
            if sub.key in self.plans:
                sub = self.plans[sub.key]
            else:
                self.plans[sub.key] = sub
                created = True
                self._build_plan(sub)
            if not all(self._elem_types_match(sub, e) for e in elems):
                if created:
                    # Roll back the subtree this resolution built:
                    # an unreferenced plan would still be scanned
                    # and would report its problems in this tree.
                    # Nothing built earlier can reference the new
                    # plans (references are fixed when a plan is
                    # built, and this subtree did not exist then);
                    # a later sibling that needs one rebuilds it.
                    for k in [k for k in self.plans
                              if k not in before]:
                        del self.plans[k]
                continue
            # The shared plan's _init_state body must read a
            # parameter from its argument, not from a folded
            # literal, whenever a per-element binding for it
            # differs from the plan's own binding - whether the
            # elements differ among themselves or the plan was
            # first built from another instance's bindings (the
            # plan-sharing bindings defect, at body level): the
            # per-element sites pass the right value, and the body
            # now uses it. (Boundary: such a parameter must not
            # feed a generation-time fold inside the child's
            # bodies - the in-tree differing parameters,
            # cfg_bank_id / cfg_tid, are pure stored values.)
            for b, _g in all_bindings:
                for p in set(b) | set(sub.bindings):
                    if b.get(p) != sub.bindings.get(p):
                        sub.no_fold_params.add(p)
            for i in range(len(elems)):
                plan.sub_plans[f"{name}_{i}"] = sub
            plan.component_lists[name] = {
                "count": len(elems), "child": sub,
                "elements": [f"{name}_{i}" for i in range(len(elems))],
                "bindings": all_bindings,
                "factory": decl["factory"],
                "loop_stmt": decl.get("loop_stmt"),
                "dyn": decl.get("dyn")}
            del plan.field_types[name]

    def _resolve_ifc_arrays(self, plan):
        info = plan.info
        if not info.ifc_array_decls:
            info.extract_ifc_arrays()
        for name, decl in info.ifc_array_decls.items():
            if name not in plan.field_types or name in plan.ifc_arrays:
                continue
            if not all(self._guard_ok(plan, g) for g in decl["guards"]):
                continue
            cnt = decl["count"]
            count = cnt[1] if isinstance(cnt, tuple) \
                else self._binding_int(plan, cnt)
            if count is None or count <= 0 or count > 64:
                continue
            arms, ok = [None] * count, True
            for spec, ch in decl["wiring"]:
                base, segs = ch
                if spec[0] == "lit":
                    targets = [(spec[1], segs)]
                else:
                    if self._binding_int(plan, spec[1]) != count:
                        ok = False
                        break
                    targets = [(i, segs) for i in range(count)]
                for i, sg in targets:
                    if i >= count:
                        ok = False
                        break
                    chain = self._expand_ifc_chain(decl, base, sg, i)
                    if chain is None:
                        ok = False
                        break
                    if arms[i] is not None and arms[i] != chain:
                        ok = False
                        break
                    arms[i] = chain
                if not ok:
                    break
            if not ok or any(a is None for a in arms):
                continue
            norm = [tuple(("sub", ("var",)) if s == ("sub", ("lit", i))
                          else s for s in arm)
                    for i, arm in enumerate(arms)]
            if all(n == norm[0] for n in norm):
                plan.ifc_arrays[name] = {
                    "kind": "pass", "template": list(norm[0]),
                    "count": count}
            else:
                plan.ifc_arrays[name] = {
                    "kind": "dispatch", "arms": arms, "count": count}
            del plan.field_types[name]

    def _promote_class_methods(self, plan):
        """Cluster-1 ruling (2026-11-30): plain class methods - the
        model's own or inherited - are helpers when interpretation
        code reaches them: an s.<name>() call, an interface
        method=/rdy= binding, or a construct alias assignment.
        Promotion moves the candidate into info.closures, the
        registry every later pass already consults; it is monotonic
        across plans sharing the info. Unreached candidates (TB-only
        methods such as line_trace) are never analyzed."""
        info = plan.info
        if not info.class_candidates:
            return

        def promote(name):
            if name in info.class_candidates \
                    and name not in info.closures:
                info.closures[name] = info.class_candidates[name]
                return True
            return False

        for ifc, (mref, rref, _) in info.interfaces.items():
            for ref in (mref, rref):
                if ref and ref[0] == "fn":
                    promote(ref[1])
        for target in info.helper_aliases.values():
            promote(target)
        try:
            work = [node for _, node in plan.all_bodies()]
        except KeyError:
            work = [node for _, node in info.blocks.values()] \
                + list(info.closures.values())
        # R-1: a lambda callee's body is a body too - a class
        # method only it references (Bimodal's _do_chkpt_write,
        # reached solely from the chkpt_write lambda) must be
        # promoted exactly as if an fn body referenced it.
        for ifc, (mref, rref, _) in info.interfaces.items():
            for ref in (mref, rref):
                if ref and ref[0] == "lambda":
                    work.append(ref[1])
        seen = set()
        while work:
            node = work.pop()
            if id(node) in seen:
                continue
            seen.add(id(node))
            for n in ast.walk(node):
                if isinstance(n, ast.Call) \
                        and isinstance(n.func, ast.Attribute) \
                        and isinstance(n.func.value, ast.Name) \
                        and n.func.value.id == "s" \
                        and promote(n.func.attr):
                    work.append(info.closures[n.func.attr])

    def _resolve_sub_chain(self, plan, chain):
        """Walk a chain of subcomponent attributes; None if any hop
        is not a subcomponent of the plan reached so far."""
        cur = plan
        for el in chain:
            cur = cur.sub_plans.get(el)
            if cur is None:
                return None
        return cur

    def _chain_target_plan(self, plan, chain):
        """The plan an s-chain's value denotes: walk subcomponents,
        with a final back-reference hop allowed."""
        cur = plan
        for i, el in enumerate(chain):
            if el in cur.sub_plans:
                cur = cur.sub_plans[el]
                continue
            if i == len(chain) - 1 and el in cur.backref_fields:
                return cur.backref_fields[el]
            return None
        return cur

    def promote_cross_component(self):
        changed = True
        while changed:
            changed = False
            for plan in list(self.plans.values()):
                try:
                    bodies = [node for _, node in plan.all_bodies()]
                except KeyError:
                    continue
                for node in bodies:
                    local_tgt = {}
                    for n in ast.walk(node):
                        if isinstance(n, ast.Assign) \
                                and len(n.targets) == 1 \
                                and isinstance(n.targets[0], ast.Name):
                            ch = _s_chain(n.value)
                            if ch:
                                tgt = self._chain_target_plan(plan, ch)
                                if tgt is not None:
                                    local_tgt[n.targets[0].id] = tgt
                    for n in ast.walk(node):
                        if not isinstance(n, ast.Attribute):
                            continue
                        owner = None
                        if isinstance(n.value, ast.Name) \
                                and n.value.id in local_tgt:
                            owner = local_tgt[n.value.id]
                        else:
                            ch = _s_chain(n)
                            if ch and len(ch) >= 2:
                                owner = self._resolve_sub_chain(
                                    plan, ch[:-1])
                        if owner is not None \
                                and n.attr in owner.info.class_candidates \
                                and n.attr not in owner.info.closures:
                            owner.info.closures[n.attr] = \
                                owner.info.class_candidates[n.attr]
                            self._promote_class_methods(owner)
                            changed = True

    def _bind_kwarg(self, parent_plan, node):
        """Classify one subcomponent instantiation kwarg value."""
        if isinstance(node, ast.Lambda):
            body = node.body
            if isinstance(body, ast.Call) and isinstance(body.func,
                                                         ast.Name):
                obj = parent_plan.info.module_lookup(body.func.id)
                if self._is_mirror_class(obj):
                    self.register_dataclass(obj)
                    return ("gentime", ("factory", obj.__name__))
            return ("gentime", ("lambda", None))
        if isinstance(node, ast.Constant):
            return ("literal", node.value)
        if isinstance(node, ast.Name) and node.id in parent_plan.bindings:
            b = parent_plan.bindings[node.id]
            if b[0] == "literal":
                return b  # a true generation-time constant
            # Runtime/expr parent param: pass the parent's own
            # _init_state argument through by name.
            return ("expr", node.id)
        if isinstance(node, ast.Name):
            # Stage F: a factory passed by bare Name gets the
            # classification the Lambda form of the same factory
            # already gets - resolved-product identity. Placed
            # after the parent-bindings arm: a construct parameter
            # shadows a module global in Python, and the parameter
            # must win. Resolution failure of any kind falls
            # through to the expr form - the S3 warning stands,
            # never a wrong split.
            dc = self._named_factory_dc(parent_plan.info, node.id)
            if dc is not None:
                self.register_dataclass(dc)
                return ("gentime", ("factory", dc.__name__))
        return ("expr", ast.unparse(node))

    def _named_factory_dc(self, info, name):
        """The product dataclass of a module-level factory
        function referenced by bare name in info's module, or
        None. The function must resolve in the module namespace
        and every Return in its def must call the same single
        mirror (dataclass) class - the in-tree shape
        (ras_cl._ckpt_entry, indirect_pred_cl._ckpt_entry).
        The construction must be a DEFAULT construction (no
        args, no kwargs): the gentime fold emits a default
        construction of the product, so a factory whose
        product carries argument values (Entry(tag=3)) is not
        faithfully foldable and stays unclassified - the
        runtime delivery form serves it instead. Anything
        else stays unclassified too."""
        import types as _types
        obj = info.module_lookup(name)
        if not isinstance(obj, _types.FunctionType):
            return None
        mod = sys.modules.get(obj.__module__)
        path = getattr(mod, "__file__", None)
        if not path:
            return None
        try:
            tree = ast.parse(open(path).read())
        except Exception:
            return None
        for fn in tree.body:
            if isinstance(fn, ast.FunctionDef) and fn.name == name:
                prods = set()
                for n in ast.walk(fn):
                    if isinstance(n, ast.Return) \
                            and isinstance(n.value, ast.Call) \
                            and isinstance(n.value.func, ast.Name):
                        o = mod.__dict__.get(n.value.func.id)
                        if self._is_mirror_class(o):
                            if n.value.args or n.value.keywords:
                                return None
                            prods.add(o)
                if len(prods) == 1:
                    return prods.pop()
                return None
        return None

    def _find_promoted(self, plan):
        info = plan.info
        module_names = info.module_names()
        candidates = set(info.local_assigns) | set(info.param_names)
        promoted = set()
        for ctx, node in plan.all_bodies():
            args = {a.arg for a in node.args.args} | \
                   {a.arg for a in node.args.kwonlyargs}
            free = loaded_names(node) - assigned_names(node) - args \
                - BUILTINS_OK - module_names - {"s"}
            promoted |= free & candidates
        # BL-3: a parameter's own None-guard rebind assignment
        # (`if cfg is None: cfg = lambda: 0`) is not an ordinary
        # local assignment for typing purposes: its contribution
        # is _param_type's, which applies it only when the value
        # can actually be None (unbound, or bound to None). When
        # a parent bound the parameter by an expression naming a
        # real value (RAS's _ckpt_entry for the SM child), the
        # rebind is dead code, and counting its type here would
        # type the capture by the child's fallback instead of
        # the parent's factory.
        rebind_assigns = set()
        for stmt in info.construct_stmts:
            if isinstance(stmt, ast.If) \
                    and isinstance(stmt.test, ast.Compare) \
                    and len(stmt.test.ops) == 1 \
                    and isinstance(stmt.test.ops[0], ast.Is) \
                    and isinstance(stmt.test.left, ast.Name) \
                    and stmt.test.left.id in info.param_names \
                    and len(stmt.test.comparators) == 1 \
                    and isinstance(stmt.test.comparators[0],
                                   ast.Constant) \
                    and stmt.test.comparators[0].value is None:
                for sub in stmt.body:
                    if isinstance(sub, ast.Assign) and any(
                            isinstance(tg, ast.Name)
                            and tg.id == stmt.test.left.id
                            for tg in sub.targets):
                        rebind_assigns.add(id(sub))
        for name in sorted(promoted):
            if name in plan.gentime:
                continue  # references are rewritten to the binding
            t = UNKNOWN
            for anode in info.local_assigns.get(name, []):
                if id(anode) in rebind_assigns:
                    continue
                t = unify(t, self._construct_rhs_type(plan, anode.value))
            if name in info.param_names:
                t = unify(t, self._param_type(plan, name))
            plan.promoted[name] = t

    def _callback_param_holder(self, plan, name):
        for fname, (holder, _m) in plan.callback_fields.items():
            stmt = dict(plan.info.fields).get(fname)
            if isinstance(stmt, ast.Assign) \
                    and isinstance(stmt.value, ast.Name) \
                    and stmt.value.id == name:
                return holder
        return None

    def _param_type(self, plan, name):
        holder = self._callback_param_holder(plan, name)
        if holder is not None:
            for fname in plan.callback_fields:
                stmt = dict(plan.info.fields).get(fname)
                if isinstance(stmt, ast.Assign) \
                        and isinstance(stmt.value, ast.Name) \
                        and stmt.value.id == name:
                    sig = _callback_sig(plan, fname)
                    if sig is not None:
                        return ("optional", ("callable", sig))
            return ("component", holder.key)
        b = plan.bindings.get(name)
        v = self._FAIL
        from_binding = False
        if b and b[0] in ("literal", "runtime"):
            v = b[1]
            from_binding = True
        if v is self._FAIL:
            dtext = dict(plan.info.params).get(name)
            if dtext:
                v = self._eval_default(plan.info, dtext)
        if v is not self._FAIL:
            # BL-3: the elaborated value the construct actually
            # receives is the typing evidence. A callable value
            # (an entry factory passed as a parameter) types as
            # a callable by its product; a None value defers to
            # the construct's own None-guard rebind, which is
            # the model's declaration of the effective type.
            # These arms apply only when the value IS what the
            # construct receives: a literal/runtime binding, or
            # the default of a parameter nobody bound. An
            # ("expr", ...) binding means a PARENT supplied the
            # value by expression - the child's own default is
            # not evidence for it (RAS's ckpt_sram factory is
            # the parent's module function, not SM's lambda: 0
            # default), so expr bindings keep the plain
            # value_type-of-default behaviour.
            if from_binding or b is None:
                if callable(v):
                    return self._callable_value_type(v)
                t = value_type(v)
                if t == NONE_T:
                    rt = self._none_guard_rebind_type(plan, name)
                    if rt is not None:
                        return ("optional", rt)
                return t
            # REM-4 (mechanism N): an ("expr", ...) binding's
            # DELIVERED value - the parent's expression evaluated
            # in the parent's scope, via _param_value, the same
            # evaluated-value evidence S3 compares sites by - is
            # the typing evidence for a callable delivery: an
            # entry factory passed by expression (RAS's
            # _ckpt_entry for its SM child) types the parameter
            # by its real product, not by the child's own
            # default. SM's lambda: 0 fallback is the standalone
            # placeholder (its own comment says so); typing the
            # embedded field from it left the field int and the
            # parent's factory unassignable. Non-callable
            # deliveries keep the value_type-of-default behaviour
            # below: their defaults are honest evidence, and no
            # in-tree shape distinguishes them.
            ev = self._param_value(plan, name)
            if ev is not self._FAIL and callable(ev):
                t = self._callable_value_type(ev)
                if v is None or self._none_guard_rebind_type(
                        plan, name) is not None:
                    # The construct's own default is None (with
                    # its None-guard rebind): _init_state still
                    # admits None for this parameter, so the
                    # delivered callable is carried as an
                    # Optional, exactly as the standalone
                    # None-bound arm carries its rebind type.
                    return ("optional", t)
                return t
            return value_type(v)
        return INT

    def _callable_value_type(self, v):
        """Type of an elaborated callable value: a zero-argument
        callable whose return type is the type of its product,
        the product obtained by calling it - the elaborated
        value IS the evidence (BL-3). A product that cannot be
        obtained or typed leaves the return UNKNOWN; the
        callable shape itself is determinate, and no scalar is
        guessed in its place."""
        try:
            prod = v()
        except Exception:
            return ("callable", ([], UNKNOWN))
        return ("callable", ([], value_type(prod)))

    def _none_guard_rebind_type(self, plan, name):
        """BL-3: `if <param> is None: <param> = <expr>` in
        construct is the model's own declaration of the
        parameter's effective type - the type of <expr>,
        determined from construct evidence by
        _construct_rhs_type. Returns that type, or None when
        the construct carries no such guard for this parameter
        (or the expression's type is not fully determined)."""
        busy = getattr(self, "_rebind_busy", None)
        if busy is None:
            busy = self._rebind_busy = set()
        if name in busy:
            return None
        busy.add(name)
        try:
            for stmt in plan.info.construct_stmts:
                if not isinstance(stmt, ast.If):
                    continue
                t = stmt.test
                if not (isinstance(t, ast.Compare)
                        and len(t.ops) == 1
                        and isinstance(t.ops[0], ast.Is)
                        and isinstance(t.left, ast.Name)
                        and t.left.id == name
                        and len(t.comparators) == 1
                        and isinstance(t.comparators[0], ast.Constant)
                        and t.comparators[0].value is None):
                    continue
                for sub in stmt.body:
                    if isinstance(sub, ast.Assign) \
                            and len(sub.targets) == 1 \
                            and isinstance(sub.targets[0], ast.Name) \
                            and sub.targets[0].id == name:
                        rt = self._construct_rhs_type(plan,
                                                      sub.value)
                        if rt != UNKNOWN and type_complete(rt) \
                                and not (rt[0] == "callable"
                                         and rt[1][1] == UNKNOWN):
                            return rt
            return None
        finally:
            busy.discard(name)

    def _construct_rhs_type(self, plan, node):
        if isinstance(node, ast.Constant):
            return value_type(node.value)
        if isinstance(node, ast.Name) \
                and node.id in plan.info.param_names:
            return self._param_type(plan, node.id)
        if isinstance(node, ast.List):
            elem = UNKNOWN
            for e in node.elts:
                elem = unify(elem, self._construct_rhs_type(plan, e))
            return ("list", elem)
        if isinstance(node, ast.Tuple):
            parts = [self._construct_rhs_type(plan, e)
                     for e in node.elts]
            if any(p == UNKNOWN for p in parts):
                return UNKNOWN
            return ("tuple", tuple(parts))
        if isinstance(node, ast.Attribute) \
                and isinstance(node.value, ast.Name):
            # A module constant read (P.NumPhysIntRegs in a
            # None-guard rebind - R-3): resolve the name through
            # the home module's namespace; a literal value is
            # the rebind's evidence, as a Constant would be.
            obj = plan.info.module_lookup(node.value.id)
            if obj is not None:
                try:
                    v = getattr(obj, node.attr)
                except Exception:
                    v = None
                if literal_const(v):
                    return value_type(v)
            return UNKNOWN
        if isinstance(node, ast.BinOp) and isinstance(
                node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div,
                          ast.FloorDiv, ast.Mod)):
            lt = self._construct_rhs_type(plan, node.left)
            rt = self._construct_rhs_type(plan, node.right)
            if isinstance(node.op, ast.Mult):
                if lt[0] == "list":
                    return lt
                if rt[0] == "list":
                    return rt
            if lt == INT and rt == INT:
                return INT
            return UNKNOWN
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in plan.info.closures:
            return UNKNOWN  # helper return; inference fills it later
        if isinstance(node, ast.Lambda):
            # A construct-local default factory (the
            # cfg_entry_factory = lambda: 0 shape): the
            # callable's product type is its body expression's
            # type (BL-3).
            bt = self._construct_rhs_type(plan, node.body)
            if bt == UNKNOWN:
                return UNKNOWN
            return ("callable", ([], bt))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            obj = plan.info.module_lookup(node.func.id)
            if isinstance(obj, type) and dc_mod.is_dataclass(obj):
                return ("dataclass", node.func.id)
        if isinstance(node, (ast.BoolOp, ast.Compare)):
            return BOOL
        if isinstance(node, ast.UnaryOp) and isinstance(node.op,
                                                        ast.Not):
            return BOOL
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id == "bool":
            return BOOL
        return UNKNOWN


# ----------------------------------------------------------------------
# Type inference (fixpoint over all plans and dataclasses)
# ----------------------------------------------------------------------

class Inference:
    def __init__(self, tr):
        self.tr = tr
        self.changed = False
        self.dc_sigs = {}   # dc name -> {method: ([args], ret)}
        self.dc_field_types = {}  # dc name -> {field: refined Type}
        self.bare_tuple_elem = {}  # (dc name, field) -> element Type
                               # evidenced by writes to a field
                               # declared with a bare `tuple`
                               # annotation (R-5, f2); an UNKNOWN
                               # entry is poisoned (conflicting
                               # evidence) and never converts
        self.converted_dc_fields = {}  # (dc name, field) -> elem
                               # Type for bare-tuple fields
                               # re-represented as lists at
                               # emission (R-5, f2); the Rewriter
                               # consults this set
        self._cur_home = None  # ModuleFuncInfo of the helper body
                               # being processed, if any
        self._cur_dc = None    # dataclass whose method body is
                               # being processed, if any
        self.fill_proofs = set()  # id()s of function nodes whose
                               # None-seed-then-fill shape is proven
                               # (BL-3, M5): the Emitter rewrites
                               # their seed+fill into a comprehension
                               # to match the reconciled return type
        self.tuple_conv = {}   # id(node) -> (original ret Type,
                               # de-Optional'd ret Type) for
                               # callables whose tuple return is
                               # re-represented with sentinel
                               # elements (REM-6, mechanism G):
                               # the signature tables carry the
                               # new type and the Rewriter rewrites
                               # the body's None elements to the
                               # sentinel zero of the element type
        self._no_evidence_defaults = []  # (plan, table, key, node,
                               # arg index, param name) for params
                               # _default_int_pass typed by the
                               # no-evidence int fallback (S-B2
                               # rider 3's raw material)
        self._no_evidence_seen = set()  # (id(node), param name)
        self._declared_def_slots = {}  # (id(table), key) -> {slot}

    # -- signature bookkeeping -------------------------------------------

    @staticmethod
    def _declared_ret(node):
        """The function's declared return type, when its annotation
        parses to a complete type (M1: the model declares the type
        at the producing site; the translator reads the declaration).
        Incomplete or absent annotations leave inference in charge."""
        if getattr(node, "returns", None) is None:
            return None
        t = annotation_type(ast.unparse(node.returns))
        return t if type_complete(t) else None

    def _callback_call_type(self, node, plan, locals_):
        if plan is None or not is_s_attr(node.func):
            return None
        cb = plan.callback_fields.get(node.func.attr)
        if cb is None:
            return None
        _holder, method = cb
        synth = ast.Call(
            func=ast.Attribute(value=node.func, attr=method),
            args=node.args, keywords=node.keywords)
        return self._call_type(synth, plan, locals_)

    def _callee_array_call_type(self, node, plan, locals_):
        """Type a call reaching a callee-array element through an
        s-rooted subscripted chain (s.<sub>.<F>[i]... or the plan's
        own <F>[i]...), by recording the arguments on the element's
        signature - the addressed element for literal indices,
        every element for a variable index (all elements share the
        factory, hence the signature)."""
        got = _resolve_callee_chain(plan, node.func)
        if got is None:
            return None
        tplan, name, slices, rdy, arr = got
        if rdy:
            return BOOL
        elems = arr["elements"]
        if all(isinstance(sl, ast.Constant)
               and isinstance(sl.value, int) for sl in slices):
            idx = tuple(sl.value for sl in slices)
            targets = [elems[idx]] if idx in elems else []
        else:
            targets = [elems[k] for k in sorted(elems)]
        if not targets:
            return None
        ret = None
        for ename in targets:
            mref = tplan.info.interfaces[ename][0]
            mnode = _ref_node(tplan.info, mref)
            if mnode is not None:
                self._record_args(
                    tplan.method_sigs, ename,
                    mnode, plan, locals_,
                    list(node.args), _kw(node))
                ret = tplan.method_sigs[ename][1]
        return Inference._sig_ret(ret) if ret is not None else UNKNOWN

    def _ifc_call_type(self, node, plan, locals_):
        """Type an interface-array call by typing the call of its
        wired target (arm 0 for a dispatch array: sibling instances
        share the interface signature)."""
        func = node.func
        sub, rdy = None, False
        if isinstance(func, ast.Subscript):
            sub = func
        elif isinstance(func, ast.Attribute) and func.attr == "rdy" \
                and isinstance(func.value, ast.Subscript):
            sub, rdy = func.value, True
        if sub is None or not is_s_attr(sub.value) \
                or sub.value.attr not in plan.ifc_arrays:
            return None
        if rdy:
            return BOOL
        arr = plan.ifc_arrays[sub.value.attr]
        segs = arr["template"] if arr["kind"] == "pass" else arr["arms"][0]
        target = ast.Call(func=_chain_ast(segs, sub.slice),
                          args=node.args, keywords=node.keywords)
        return self._call_type(target, plan, locals_)

    def _sig(self, table, key, node):
        if key not in table:
            nargs = len(node.args.args) - 1 \
                if node.args.args and node.args.args[0].arg in ("s", "self") \
                else len(node.args.args)
            table[key] = ([UNKNOWN] * nargs, NONE_T)
            self.changed = True
            if isinstance(node, ast.Lambda):
                self._seed_lambda_args(table[key][0], node)
            elif isinstance(node, ast.FunctionDef):
                # B8/B14 (the T-ann precedent extended to
                # construct-local defs): a def's parameter
                # annotations are declarations, exactly as the
                # COMPANION link-4 arm treats a module helper's.
                # A parameter whose annotation parses to a
                # complete type is seeded with it and the slot is
                # recorded declared, so _record_args never merges
                # call-site evidence into it. The cases that
                # priced this: _interrupt_in_method's pending
                # (List[bool] declared; no in-tree caller, so
                # harvest defaulted the parameter to int while
                # the body subscripted it) and
                # _assemble_resolve's _divert_sink
                # (Optional[List[BranchResolve]] declared; the
                # append evidence alone typed it List[int]).
                args = table[key][0]
                off = len(node.args.args) - nargs
                declared = set()
                for i, a in enumerate(node.args.args[off:]):
                    if i >= len(args) or a.annotation is None:
                        continue
                    t = annotation_type(ast.unparse(a.annotation))
                    if type_complete(t):
                        args[i] = t
                        declared.add(i)
                if declared:
                    self._declared_def_slots[(id(table), key)] \
                        = declared
        args, ret = table[key]
        if ret == NONE_T and getattr(node, "returns", None) is not None:
            t = annotation_type(ast.unparse(node.returns))
            if t != UNKNOWN:
                table[key] = (args, t)
                self.changed = True
        return table[key]

    @staticmethod
    def _sig_ret(t):
        """A signature's recorded return read as CALL EVIDENCE
        (R-3). A signature is seeded with return NONE_T, so
        NONE_T at a call site means 'not yet typed' as often
        as 'returns nothing' - and the two are indistinguishable
        there. Used as a value's type, NONE_T is poison: it
        unifies into Optional[...] and the widening sticks to
        the caller's locals, then to every parameter and field
        they flow into, for the whole fixpoint (the BTB bank's
        _next_lru: a local bound from a not-yet-processed
        helper's call, rebound from a typed call, carried
        Optional[int] into the LRU row and the field, whose
        _init_state construction then mismatched at build).
        A caller of a not-yet-typed or void callee learns
        nothing: UNKNOWN. (The module-helper call path has
        carried this guard since its landing; R-3 makes it
        uniform at every signature-return read.)"""
        return UNKNOWN if t == NONE_T else t

    @staticmethod
    def _seed_lambda_args(args, lam):
        """R-1: a lambda callee's declared evidence - parameter
        annotations, and literal defaults - seeds its signature
        at creation, before any call-site or forwarding evidence
        arrives. (A def declares its return the same way, read
        in _sig; a lambda's parameters are its only declaration
        surface.)"""
        argnodes = list(lam.args.args)
        off = 1 if argnodes and argnodes[0].arg in ("s", "self") else 0
        defaults = list(lam.args.defaults)
        dstart = len(argnodes) - len(defaults)
        for i, a in enumerate(argnodes[off:]):
            if i >= len(args):
                break
            t = UNKNOWN
            if a.annotation is not None:
                t = annotation_type(ast.unparse(a.annotation))
            if t == UNKNOWN:
                di = i + off - dstart
                if 0 <= di < len(defaults) \
                        and isinstance(defaults[di], ast.Constant):
                    t = value_type(defaults[di].value)
            if t != UNKNOWN:
                args[i] = t

    def _unify_into(self, cur, new):
        u = unify(cur, new)
        if u == UNKNOWN and cur not in (UNKNOWN, NONE_T):
            return cur  # conflicting evidence: keep the concrete type
        if u != cur:
            self.changed = True
            return u
        return cur

    @staticmethod
    def _duck_names(t):
        """The dataclass name set a type contributes to a duck
        merge: a dataclass contributes itself, a duck its set,
        an Optional either (one None call site does not change
        which shapes a parameter is used with); anything else
        contributes nothing."""
        if t[0] == "dataclass":
            return {t[1]}
        if t[0] == "duck":
            return set(t[1])
        if t[0] == "optional":
            return Inference._duck_names(t[1])
        return None

    @staticmethod
    def _duck_merge(cur, new):
        """Merge two evidence types whose only difference is
        dataclass shapes at the same structural position into
        a duck-carrying type, or return None. The scalar case
        is R-3's (two shapes for one parameter merge into a
        duck). REM-3 (mechanism K) adds the container case: a
        list whose ELEMENT evidence spans two shapes (MMU's
        _lru_victim entries - List[_TLBEntry] at the DTLB /
        ITLB sites, List[_MMUTCEntry] at the MMUTC sites)
        merges into a list of the duck, rather than unifying
        to UNKNOWN - which _unify_into then settled by
        keeping the first shape and silently dropping the
        second family's evidence, pinning the parameter to
        one family's element type and rejecting the other
        family's calls at build."""
        cn = Inference._duck_names(cur)
        nn = Inference._duck_names(new)
        if cn is not None and nn is not None:
            if cn == nn:
                return None
            duck = ("duck", tuple(sorted(cn | nn)))
            if cur[0] == "optional" or new[0] == "optional":
                duck = ("optional", duck)
            return duck
        if cur[0] == "list" and new[0] == "list":
            inner = Inference._duck_merge(cur[1], new[1])
            if inner is not None:
                return ("list", inner)
        return None

    def _merge_arg(self, cur, new):
        """Record one call-site argument type (R-3). Two
        DIFFERENT dataclass shapes for one parameter are not a
        conflict for first-wins to settle (the _cell_need
        mix-up: BTB's _wants_slot is called with a window
        record at some sites and an install at others, and the
        first-recorded shape silently claimed the signature):
        they merge into a duck type - validated at the end of
        inference (_check_duck_sigs) and emitted unannotated.
        Everything else keeps the standing unify-into rule."""
        duck = Inference._duck_merge(cur, new)
        if duck is not None:
            if duck != cur:
                self.changed = True
            return duck
        return self._unify_into(cur, new)

    def _declared_slot(self, table, key, i):
        """COMPANION (link 4, T-ann): True when slot i of a
        module helper's signature was seeded from the def's
        parameter annotation at collection (rec
        ["declared_params"]). A declared slot outranks harvest:
        _record_args keeps the declaration and never merges
        call-site evidence into it. Only module_sigs carries
        collection-time declarations; every other table answers
        False."""
        if table is self.tr.module_sigs:
            rec = self.tr.module_helpers.get(key)
            return rec is not None \
                and i in rec.get("declared_params", ())
        # B8/B14: construct-local defs carry their declarations
        # in _sig's seed store (see _sig).
        return i in self._declared_def_slots.get((id(table), key), ())

    def _record_args(self, table, key, node, plan, locals_, arg_nodes,
                     kw_nodes=None):
        args, _ = self._sig(table, key, node)
        if kw_nodes:
            # Keyword placement pairs names with _sig's slots,
            # which exclude a leading receiver (REM-2; the one
            # callee kind whose slots carry every parameter -
            # module helpers - folds its keywords in _call_type
            # and passes kw_nodes=None).
            names = self._arg_names(node, True)
            for kname, knode in kw_nodes:
                if kname in names:
                    arg_nodes = list(arg_nodes)
                    idx = names.index(kname)
                    while len(arg_nodes) <= idx:
                        arg_nodes.append(None)
                    arg_nodes[idx] = knode
        for i, a in enumerate(arg_nodes):
            if a is not None and i < len(args):
                t = self.expr_type(a, plan, locals_)
                if not self._declared_slot(table, key, i):
                    args[i] = self._merge_arg(args[i], t)
                # Reverse flow: passing s.<field> to a callable whose
                # parameter type is (or becomes) known types the field.
                if plan is not None and is_s_attr(a) \
                        and args[i] != UNKNOWN:
                    self._field_write(plan, a.attr, args[i], elem=False)
                # B7 (T-c) completion: the same reverse flow for a
                # plain local list passed to a callable - the
                # callee's appends land in the caller's object, so
                # the parameter's known list type is the local's
                # type too (an Optional wrapper on the parameter
                # is the parameter's own None default, not the
                # local's). Without it a divert-sink local keeps
                # an UNKNOWN element in the caller's body, a
                # None-seeded list written from the sink keeps a
                # NONE_T element, and the R-5 unwrap at a later
                # append of the seeded list's elements never
                # engages (Commit's _sink / _companion pair).
                if isinstance(a, ast.Name) and args[i] != UNKNOWN:
                    lt = args[i][1] if args[i][0] == "optional" \
                        else args[i]
                    cur = locals_.get(a.id, UNKNOWN)
                    if cur[0] == "list" and lt[0] == "list":
                        new = unify(cur, lt)
                        if new != UNKNOWN and new != cur:
                            locals_[a.id] = new
                            self.changed = True

    # -- expression typing -------------------------------------------------

    def expr_type(self, node, plan, locals_):
        if node is None:
            return NONE_T
        if isinstance(node, ast.Constant):
            return value_type(node.value)
        if isinstance(node, ast.Name):
            if node.id in locals_:
                return locals_[node.id]
            home = self._cur_home
            if home is None and plan is not None:
                home = plan.info
            if home is None and self._cur_dc is not None:
                home = self.tr.dataclasses.get(self._cur_dc)
            if home is not None \
                    and node.id in home.module_names():
                obj = home.module_lookup(node.id)
                if literal_const(obj):
                    return value_type(obj)
            if plan is not None:
                if node.id in plan.promoted:
                    return plan.promoted[node.id]
                if node.id in plan.info.param_names:
                    return plan._param_type(node.id) \
                        if hasattr(plan, "_param_type") else INT
                if node.id in self.tr.dataclasses:
                    return ("dataclass", node.id)
            return UNKNOWN
        if isinstance(node, ast.Attribute):
            return self._attr_type(node, plan, locals_)
        if isinstance(node, ast.Subscript):
            bt = self.expr_type(node.value, plan, locals_)
            if isinstance(node.slice, ast.Slice):
                return bt  # a slice of a sequence is the sequence
            if bt[0] == "list":
                return bt[1]
            if bt[0] == "dict":
                return bt[2]
            if bt[0] == "tuple":
                if isinstance(node.slice, ast.Constant) \
                        and isinstance(node.slice.value, int) \
                        and 0 <= node.slice.value < len(bt[1]):
                    return bt[1][node.slice.value]
                u = UNKNOWN
                for e in bt[1]:
                    u = unify(u, e)
                return u
            if bt[0] == "optional":
                inner = ("subscript",)  # placeholder, handled below
                t = (bt[1][0],) + bt[1][1:] if False else bt[1]
                if t[0] == "list":
                    return t[1]
                if t[0] == "dict":
                    return t[2]
            if bt[0] == "str":
                return STR
            return UNKNOWN
        if isinstance(node, ast.Call):
            return self._call_type(node, plan, locals_)
        if isinstance(node, ast.BinOp):
            lt = self.expr_type(node.left, plan, locals_)
            rt = self.expr_type(node.right, plan, locals_)
            if isinstance(node.op, ast.Mult) and lt[0] == "list":
                return lt
            if isinstance(node.op, ast.Add) and lt[0] == "list" \
                    and rt[0] == "list":
                return lt
            if lt[0] in ("int", "bool") and rt[0] in ("int", "bool"):
                return INT
            if lt == STR and rt == STR:
                return STR
            return INT if lt != UNKNOWN or rt != UNKNOWN else UNKNOWN
        if isinstance(node, (ast.BoolOp, ast.Compare)):
            return BOOL
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.Not):
                return BOOL
            return self.expr_type(node.operand, plan, locals_)
        if isinstance(node, ast.IfExp):
            return unify(self.expr_type(node.body, plan, locals_),
                         self.expr_type(node.orelse, plan, locals_))
        if isinstance(node, ast.JoinedStr):
            return STR
        if isinstance(node, ast.Tuple):
            return ("tuple", tuple(self.expr_type(e, plan, locals_)
                                   for e in node.elts))
        if isinstance(node, ast.List):
            elem = UNKNOWN
            for e in node.elts:
                elem = unify(elem, self.expr_type(e, plan, locals_))
            return ("list", elem)
        if isinstance(node, ast.Dict):
            # Strict: a key or value whose type never resolved
            # makes the dict UNKNOWN. unify() drops UNKNOWN, so a
            # heterogeneous dict would otherwise be mistyped by
            # whichever value happened to resolve.
            kt, vt = UNKNOWN, UNKNOWN
            for k in node.keys:
                if k is not None:
                    et = self.expr_type(k, plan, locals_)
                    if et == UNKNOWN:
                        return UNKNOWN
                    kt = unify(kt, et)
            for v in node.values:
                et = self.expr_type(v, plan, locals_)
                if et == UNKNOWN:
                    return UNKNOWN
                vt = unify(vt, et)
            if kt == UNKNOWN or vt == UNKNOWN:
                return UNKNOWN
            return ("dict", kt, vt)
        if isinstance(node, (ast.ListComp, ast.GeneratorExp,
                             ast.DictComp)):
            env = self._comp_env(node, plan, locals_)
            if isinstance(node, ast.DictComp):
                return ("dict",
                        self.expr_type(node.key, plan, env),
                        self.expr_type(node.value, plan, env))
            # A generator expression is typed by its materialization:
            # the Rewriter emits every genexp as a list comprehension
            # (every consumer in the dialect - sum, tuple, list,
            # assignment - fully materializes it).
            return ("list", self.expr_type(node.elt, plan, env))
        return UNKNOWN

    def _comp_env(self, node, plan, locals_):
        """locals_ extended with a comprehension's loop variables,
        chained: each generator's iter is typed in the env the
        previous generators built."""
        env = dict(locals_)
        for gen in node.generators:
            bind_type_env(gen.target,
                          self._iter_elem_type(gen.iter, plan, env),
                          env)
        return env

    def _iter_elem_type(self, node, plan, env):
        """Element type of an iterable expression: range yields
        ints, enumerate yields (int, elem), zip yields a tuple of
        the sources' elements; otherwise from the iterable's own
        type."""
        if isinstance(node, ast.Call) \
                and isinstance(node.func, ast.Name):
            fn = node.func.id
            if fn == "range":
                return INT
            if fn == "enumerate" and node.args:
                return ("tuple", (INT, self._iter_elem_type(
                    node.args[0], plan, env)))
            if fn == "zip" and node.args:
                return ("tuple", tuple(
                    self._iter_elem_type(a, plan, env)
                    for a in node.args))
            if fn == "reversed" and node.args:
                return self._iter_elem_type(node.args[0], plan, env)
        return self._elem_of_type(self.expr_type(node, plan, env))

    @staticmethod
    def _elem_of_type(t):
        if t[0] == "list":
            return t[1]
        if t[0] == "dict":
            return t[1]
        if t[0] == "tuple":
            u = UNKNOWN
            for e in t[1]:
                u = unify(u, e)
            return u
        if t[0] == "str":
            return STR
        if t[0] == "optional":
            return Inference._elem_of_type(t[1])
        return UNKNOWN

    def _attr_type(self, node, plan, locals_):
        if plan is not None and is_s_attr(node):
            a = node.attr
            if a in plan.field_types:
                return plan.field_types[a]
            if a in plan.component_lists:
                return ("list", ("component",
                                 plan.component_lists[a]
                                 ["child"].key))
            if a in plan.info.constants:
                return value_type(plan.info.constants[a])
            if a in plan.sub_plans:
                return ("component", plan.sub_plans[a].key)
            if a in plan.backref_fields:
                return ("component", plan.backref_fields[a].key)
            if a in plan.backref_tuples:
                return plan.backref_tuples[a]
            return UNKNOWN
        if plan is not None and isinstance(node.value, ast.Attribute) \
                and is_s_attr(node.value):
            sub = plan.sub_plans.get(node.value.attr)
            if sub is not None:
                if node.attr in sub.field_types:
                    return sub.field_types[node.attr]
                if node.attr in sub.component_lists:
                    return ("list", ("component",
                                     sub.component_lists[node.attr]
                                     ["child"].key))
                if node.attr in sub.info.constants:
                    return value_type(sub.info.constants[node.attr])
                if node.attr in sub.backref_fields:
                    return ("component",
                            sub.backref_fields[node.attr].key)
                if node.attr in sub.backref_tuples:
                    return sub.backref_tuples[node.attr]
                return UNKNOWN
        bt = self.expr_type(node.value, plan, locals_)
        if bt[0] == "dataclass":
            dc = self.tr.dataclasses.get(bt[1])
            if dc:
                for fname, ft, _ in dc.fields:
                    if fname == node.attr:
                        return ft
            return UNKNOWN
        if bt[0] == "component":
            sub = self.tr.plans.get(bt[1])
            if sub is not None:
                if node.attr in sub.field_types:
                    return sub.field_types[node.attr]
                if node.attr in sub.component_lists:
                    return ("list", ("component",
                                     sub.component_lists[node.attr]
                                     ["child"].key))
                if node.attr in sub.sub_plans:
                    return ("component", sub.sub_plans[node.attr].key)
                if node.attr in sub.backref_fields:
                    return ("component",
                            sub.backref_fields[node.attr].key)
                if node.attr in sub.backref_tuples:
                    return sub.backref_tuples[node.attr]
            return UNKNOWN
        if bt[0] == "optional":
            inner = bt[1]
            if inner[0] == "dataclass":
                dc = self.tr.dataclasses.get(inner[1])
                if dc:
                    for fname, ft, _ in dc.fields:
                        if fname == node.attr:
                            return ft
            return UNKNOWN
        if bt[0] == "duck":
            # A field read on a duck-typed value (R-3): every
            # member shape must carry the field; the read's
            # type is the members' declared field types
            # unified (UNKNOWN when a member lacks it or they
            # disagree - _check_duck_sigs names the callable).
            out = None
            for name in bt[1]:
                dc = self.tr.dataclasses.get(name)
                ft = None
                if dc is not None:
                    for fname, dft, _ in dc.fields:
                        if fname == node.attr:
                            ft = dft
                            break
                if ft is None:
                    return UNKNOWN
                out = ft if out is None else unify(out, ft)
            return out if out is not None else UNKNOWN
        return UNKNOWN

    def _call_type(self, node, plan, locals_):
        func = node.func
        if plan is not None and plan.ifc_arrays:
            t = self._ifc_call_type(node, plan, locals_)
            if t is not None:
                return t
        if plan is not None:
            t = self._callee_array_call_type(node, plan, locals_)
            if t is not None:
                return t
        if plan is not None and plan.callback_fields:
            t = self._callback_call_type(node, plan, locals_)
            if t is not None:
                return t
        args = list(node.args) + [k.value for k in node.keywords]
        if isinstance(func, ast.Name):
            fn = func.id
            if fn == "int":
                return INT
            if fn == "VecValue" and len(node.args) == 1 \
                    and not node.keywords:
                # V-2.5c: the VecValue call form types as the
                # folded alias type when the name resolves to
                # the int alias in the body's module or in a
                # dataclass's module of this program (the
                # Rewriter emits the Int[VLEN] conversion).
                mods = [plan.info.module] if plan is not None \
                    else []
                mods += [dc.module for dc in
                         self.tr.dataclasses.values()]
                if any(_vec_call_fold_module(m) for m in mods):
                    return ("vecvalue", _vec_width())
            if fn == "bool":
                return BOOL
            if fn == "str":
                return STR
            if fn == "len":
                return INT
            if fn == "sum":
                return INT
            if fn in ("tuple", "list") and len(node.args) == 1 \
                    and isinstance(node.args[0],
                                   (ast.ListComp, ast.GeneratorExp)):
                # The Rewriter drops the wrapper and materializes
                # the comprehension as a list; type it as such.
                return self.expr_type(node.args[0], plan, locals_)
            if fn in ("tuple", "list") and len(node.args) == 1:
                # list(range(n)) is a list of ints (BTB's
                # _make_lru_row: its return was inferred int
                # because this call typed UNKNOWN and the
                # signature fell to the convention); list(x)
                # over a list keeps the list's type (BL-3).
                a0 = node.args[0]
                if isinstance(a0, ast.Call) \
                        and isinstance(a0.func, ast.Name) \
                        and a0.func.id == "range":
                    return ("list", INT)
                at = self.expr_type(a0, plan, locals_)
                if at[0] == "list":
                    return at
            if fn in ("getattr", "hasattr") and len(node.args) >= 2:
                v = self.resolve_introspection(node, plan, locals_)
                if v is not None:
                    return v[1]
            if fn in ("min", "max") and args:
                t = UNKNOWN
                for a in args:
                    t = unify(t, self.expr_type(a, plan, locals_))
                return t if t != UNKNOWN else INT
            if fn in self.tr.dataclasses:
                dc = self.tr.dataclasses[fn]
                fnames = [n for n, _, _ in dc.fields]
                for i, a in enumerate(node.args):
                    if i < len(fnames):
                        self._refine_dc_field(
                            fn, fnames[i],
                            self.expr_type(a, plan, locals_))
                        self._note_bare_tuple_evidence(
                            fn, fnames[i], a, plan, locals_)
                for kw in node.keywords:
                    if kw.arg:
                        self._refine_dc_field(
                            fn, kw.arg,
                            self.expr_type(kw.value, plan, locals_))
                        self._note_bare_tuple_evidence(
                            fn, kw.arg, kw.value, plan, locals_)
                return ("dataclass", fn)
            if plan is not None and fn in plan.info.closures:
                self._record_args(plan.helper_sigs, fn,
                                  plan.info.closures[fn], plan, locals_,
                                  list(node.args), _kw(node))
                return Inference._sig_ret(plan.helper_sigs[fn][1])
            if plan is not None and fn in plan.gentime:
                return ("dataclass", plan.entry_type) \
                    if plan.entry_type else UNKNOWN
            key = self._module_helper_key(fn, plan)
            if key is not None:
                rec = self.tr.module_helpers[key]
                arg_nodes = list(node.args)
                names = [a.arg for a in rec["node"].args.args] + \
                    [a.arg for a in rec["node"].args.kwonlyargs]
                for kw in node.keywords:
                    if kw.arg in names:
                        idx = names.index(kw.arg)
                        while len(arg_nodes) <= idx:
                            arg_nodes.append(None)
                        arg_nodes[idx] = kw.value
                self._record_args(self.tr.module_sigs, key,
                                  rec["node"], plan, locals_,
                                  arg_nodes, None)
                ret = self.tr.module_sigs[key][1]
                # A not-yet-typed callee reports UNKNOWN, never
                # NONE_T (see Inference._sig_ret).
                return Inference._sig_ret(ret)
            if plan is not None:
                # A call through a callable-typed construct
                # parameter or promoted capture (the SM's
                # cfg_entry_factory() inside _make_fresh_entry):
                # the call's type is the callable's product
                # (BL-3).
                pt = None
                if fn in plan.promoted:
                    pt = plan.promoted[fn]
                elif fn in plan.info.param_names:
                    pt = self.tr._param_type(plan, fn)
                if pt is not None:
                    if pt[0] == "optional":
                        pt = pt[1]
                    if pt[0] == "callable":
                        return pt[1][1]
            return UNKNOWN
        if isinstance(func, ast.Attribute):
            if plan is not None and is_s_attr(func):
                a = func.attr
                if a in plan.aliases:
                    resolved = self._resolve_chain_ifc(
                        plan, plan.aliases[a])
                    if resolved is not None:
                        tplan, ifc = resolved
                        mref = tplan.info.interfaces[ifc][0]
                        mnode = _ref_node(tplan.info, mref)
                        if mnode is not None:
                            self._record_args(
                                tplan.method_sigs, ifc,
                                mnode, plan,
                                locals_, list(node.args), _kw(node))
                            return Inference._sig_ret(
                                tplan.method_sigs[ifc][1])
                    return UNKNOWN
                if a in plan.info.connections:
                    sub_attr, callee = plan.info.connections[a]
                    sub = plan.sub_plans.get(sub_attr)
                    if sub is not None \
                            and callee in sub.info.interfaces:
                        mref = sub.info.interfaces[callee][0]
                        mnode = _ref_node(sub.info, mref)
                        if mnode is not None:
                            self._record_args(
                                sub.method_sigs, callee,
                                mnode, plan,
                                locals_, list(node.args), _kw(node))
                            return Inference._sig_ret(
                                sub.method_sigs[callee][1])
                    return UNKNOWN
                if a in plan.info.interfaces:
                    # Calling one's own callee method (a block
                    # driving an interface the component itself
                    # provides): record the argument types on the
                    # method's own signature.
                    mref = plan.info.interfaces[a][0]
                    mnode = _ref_node(plan.info, mref)
                    if mnode is not None:
                        self._record_args(
                            plan.method_sigs, a,
                            mnode, plan,
                            locals_, list(node.args), _kw(node))
                        return Inference._sig_ret(plan.method_sigs[a][1])
                    return UNKNOWN
                if a in plan.info.helper_aliases:
                    hn = plan.info.helper_aliases[a]
                    if hn in plan.info.closures:
                        self._record_args(plan.helper_sigs, hn,
                                          plan.info.closures[hn], plan,
                                          locals_, list(node.args),
                                          _kw(node))
                        return Inference._sig_ret(plan.helper_sigs[hn][1])
                    return UNKNOWN
                if a in plan.info.closures:
                    self._record_args(plan.helper_sigs, a,
                                      plan.info.closures[a], plan,
                                      locals_, list(node.args), _kw(node))
                    return Inference._sig_ret(plan.helper_sigs[a][1])
                if a in plan.dropped_fields and plan.entry_type:
                    return ("dataclass", plan.entry_type)
                if a in plan.info.caller_ports:
                    # A call on the component's own caller port:
                    # harvest the argument types onto the port's
                    # signature (BL-3, M7 - the unwired-port
                    # placeholder's contract; a wired port's
                    # calls are rewritten to their target before
                    # emission and never consult this).
                    ent = plan.caller_sigs.get(a)
                    cargs = list(ent[0]) if ent else []
                    for i, an in enumerate(node.args):
                        t = self.expr_type(an, plan, locals_)
                        if i < len(cargs):
                            cargs[i] = self._unify_into(cargs[i], t)
                        else:
                            cargs.append(t)
                    plan.caller_sigs[a] = (
                        cargs, ent[1] if ent else NONE_T)
                    return Inference._sig_ret(plan.caller_sigs[a][1])
                if a in plan.field_types:
                    # A call through a callable-typed field:
                    # the product type (BL-3).
                    ft = plan.field_types[a]
                    if ft[0] == "optional":
                        ft = ft[1]
                    if ft[0] == "callable":
                        return ft[1][1]
                return UNKNOWN
            if plan is not None and isinstance(func.value, ast.Attribute) \
                    and is_s_attr(func.value):
                sub = plan.sub_plans.get(func.value.attr)
                if sub is not None and func.attr in sub.info.interfaces:
                    mref = sub.info.interfaces[func.attr][0]
                    mnode = _ref_node(sub.info, mref)
                    if mnode is not None:
                        self._record_args(
                            sub.method_sigs, func.attr,
                            mnode, plan, locals_,
                            list(node.args), _kw(node))
                        return Inference._sig_ret(
                            sub.method_sigs[func.attr][1])
                    return UNKNOWN
                if sub is not None and func.attr in sub.info.closures:
                    self._record_args(
                        sub.helper_sigs, func.attr,
                        sub.info.closures[func.attr], plan, locals_,
                        list(node.args), _kw(node))
                    return Inference._sig_ret(
                        sub.helper_sigs[func.attr][1])
                return UNKNOWN
            bt = self.expr_type(func.value, plan, locals_)
            if bt[0] == "optional":
                bt = bt[1]
            if bt[0] == "dataclass":
                dc = self.tr.dataclasses.get(bt[1])
                if dc and func.attr in dc.methods:
                    table = self.dc_sigs.setdefault(bt[1], {})
                    self._record_args(table, func.attr,
                                      dc.methods[func.attr], plan,
                                      locals_, list(node.args), _kw(node))
                    return Inference._sig_ret(table[func.attr][1])
                return UNKNOWN
            if bt[0] == "duck":
                # A method call on a duck-typed value (R-3):
                # record the arguments into every member's
                # method signature and unify the returns; a
                # member without the method makes the call
                # untypable here (_check_duck_sigs names it).
                rets = []
                for name in bt[1]:
                    dc = self.tr.dataclasses.get(name)
                    if dc is None or func.attr not in dc.methods:
                        return UNKNOWN
                    table = self.dc_sigs.setdefault(name, {})
                    self._record_args(table, func.attr,
                                      dc.methods[func.attr], plan,
                                      locals_, list(node.args),
                                      _kw(node))
                    rets.append(Inference._sig_ret(
                        self._sig(table, func.attr,
                                  dc.methods[func.attr])[1]))
                out = NONE_T
                for r in rets:
                    out = r if out == NONE_T else unify(out, r)
                return out
            if bt[0] == "component":
                # A method call on a component-typed expression
                # (a subcomponent reached through a component-list
                # field element, e.g. an interface array's wired
                # target s.mid.banks[i].ping(...)): record against
                # the target plan's interface signature, exactly as
                # the s.<sub>.<method> branch does.
                sub = self.tr.plans.get(bt[1])
                if sub is not None and func.attr in sub.info.interfaces:
                    mref = sub.info.interfaces[func.attr][0]
                    mnode = _ref_node(sub.info, mref)
                    if mnode is not None:
                        self._record_args(
                            sub.method_sigs, func.attr,
                            mnode, plan, locals_,
                            list(node.args), _kw(node))
                        return Inference._sig_ret(
                            sub.method_sigs[func.attr][1])
                if sub is not None and func.attr in sub.info.closures:
                    self._record_args(
                        sub.helper_sigs, func.attr,
                        sub.info.closures[func.attr], plan, locals_,
                        list(node.args), _kw(node))
                    return Inference._sig_ret(
                        sub.helper_sigs[func.attr][1])
                return UNKNOWN
            if bt[0] == "list":
                if func.attr == "pop":
                    return bt[1]
                return NONE_T
            if bt[0] == "dict":
                if func.attr == "get":
                    t = bt[2]
                    if len(args) >= 2:
                        t = unify(t, self.expr_type(args[1], plan,
                                                     locals_))
                    return t
                if func.attr == "pop":
                    return bt[2]
                return NONE_T
            return UNKNOWN
        return UNKNOWN

    def _module_helper_key(self, fn, plan):
        """The registered module-helper key a bare-name call in the
        body currently being processed resolves to, if any. The
        resolution home is the module the body was written in: the
        helper's own defining module inside a helper body, the
        component's module inside a plan body, the dataclass's
        module inside a dataclass method."""
        home = self._cur_home
        if home is None and plan is not None:
            home = plan.info
        if home is None and self._cur_dc is not None:
            home = self.tr.dataclasses.get(self._cur_dc)
        if home is None:
            return None
        obj = home.module_lookup(fn)
        key = self.tr.module_func_key(obj, home.module)
        return key if key in self.tr.module_helpers else None

    # -- literal-name introspection resolution -------------------------
    #
    # The model is static: for a target whose type is a mirrored
    # dataclass, the named attribute either exists or it does not,
    # and getattr/hasattr resolve at generation time (user ruling,
    # sweep Grill 2 go-over). Returns (kind, result_type, payload):
    #   ("direct", field_type, None)  field exists: rewrite to a
    #       plain attribute access
    #   ("const", BOOL, True/False)   hasattr on a dataclass target
    #   ("default", default_type, None)  field absent on a dataclass
    #       target and a default is present: rewrite to the default
    # Component targets resolve only the present case: a component's
    # attribute surface is NOT closed (a parent may inject a
    # back-reference after construct), so absence proves nothing
    # there. Optional targets, dynamic names, interface objects and
    # unknown types stay unresolved (their diagnostics stand).

    def resolve_introspection(self, node, plan, locals_,
                              dc_name=None):
        if len(node.args) < 2:
            return None
        name_node = node.args[1]
        if not (isinstance(name_node, ast.Constant)
                and isinstance(name_node.value, str)):
            return None
        name = name_node.value
        target = node.args[0]
        is_get = node.func.id == "getattr"
        has_default = len(node.args) >= 3
        if plan is not None and dc_name is None:
            comp = self._component_target(target, plan)
            if comp is not None:
                attrs, ifc_hit = comp
                if ifc_hit:
                    return None  # wiring probe, not a field
                if name in attrs:
                    return ("direct", attrs[name], None)
                return None  # component surface is open: no verdict
        try:
            tt = self.expr_type(target, plan, locals_)
        except Exception:
            return None
        if tt[0] == "optional":
            return None  # the None arm is a separate ruling
        if tt[0] != "dataclass":
            return None
        dc = self.tr.dataclasses.get(tt[1])
        if dc is None:
            return None
        fields = {f for f, _, _ in dc.fields} | set(dc.methods)
        if name in fields:
            if not is_get:
                return ("const", BOOL, True)
            return ("direct",
                    self.dc_field_types.get((tt[1], name), UNKNOWN),
                    None)
        if not is_get:
            return ("const", BOOL, False)
        if has_default:
            try:
                dt = self.expr_type(node.args[2], plan, locals_)
            except Exception:
                dt = UNKNOWN
            return ("default", dt, None)
        return None

    def _resolve_chain_ifc(self, plan, hops):
        """Walk attribute hops from a plan, splicing alias chains,
        to the (plan, interface) a chain bottoms out at; None when
        the chain does not end at an interface."""
        cur = plan
        hops = list(hops)
        i = 0
        while i < len(hops):
            hop = hops[i]
            if hop in cur.aliases:
                hops = hops[:i] + cur.aliases[hop] + hops[i + 1:]
                continue
            if hop in cur.info.interfaces:
                return (cur, hop) if i == len(hops) - 1 else None
            sub = cur.sub_plans.get(hop)
            if sub is None:
                return None
            cur = sub
            i += 1
        return None

    def _component_target(self, target, plan):
        """(attr_types, hit_interface) if target is s or an
        s.<sub...> chain, else None. attr_types maps attribute
        names of the final component to their types (UNKNOWN when
        untyped)."""
        chain = []
        n = target
        while isinstance(n, ast.Attribute):
            chain.append(n.attr)
            n = n.value
        if not (isinstance(n, ast.Name) and n.id == "s"):
            return None
        chain.reverse()
        cur = plan
        i = 0
        while i < len(chain):
            attr = chain[i]
            if attr in cur.aliases:
                chain = chain[:i] + cur.aliases[attr] + chain[i + 1:]
                continue
            if attr in cur.info.caller_ports or attr in cur.info.interfaces:
                return ({}, True)
            sub = cur.sub_plans.get(attr)
            if sub is None:
                # A field of dataclass type etc.: not a component.
                return None
            cur = sub
            i += 1
        info = cur.info
        attrs = dict(cur.field_types)
        for a, tgt in cur.backref_fields.items():
            attrs[a] = ("component", tgt.key)
        for a, t in cur.backref_tuples.items():
            attrs[a] = t
        for a in info.interfaces:
            attrs.setdefault(a, UNKNOWN)
        for a in info.subcomponents:
            attrs.setdefault(a, UNKNOWN)
        for a, lst in cur.component_lists.items():
            attrs[a] = ("list", ("component", lst["child"].key))
        for a in info.constants:
            attrs.setdefault(a, UNKNOWN)
        for a in info.closures:
            attrs.setdefault(a, UNKNOWN)
        for a in info.blocks:
            attrs.setdefault(a, UNKNOWN)
        return (attrs, False)

    # -- body processing ---------------------------------------------------

    def process_body(self, plan, node, sig_table, sig_key, dc_name=None):
        # The receiver pairing rule (REM-2): a signature's arg
        # slots exclude a leading receiver (a first parameter
        # named s / self - see _sig), so a body's parameter
        # locals pair with the slots only after skipping it.
        # At baseline the offset was 1 only for dataclass
        # methods: a component closure's locals were each bound
        # to the NEXT parameter's slot type, and a value the
        # body passed on by bare name recorded that neighbour
        # type as call evidence (MMU's _resp_code body read
        # its req through is_i's bool slot and typed the
        # fault-code helpers' req param bool - mechanism I).
        # A module helper's signature carries every parameter
        # (collect_module_helpers pre-seeds it full-length),
        # so a helper body - plan and dc_name both None -
        # keeps offset 0 even when a parameter is named s
        # (per_thread_fetch's _fq_next_push(s, inst): there s
        # is a plain value).
        prev_dc = self._cur_dc
        self._cur_dc = dc_name
        offset = 1 if node.args.args \
            and node.args.args[0].arg in ("s", "self") \
            and (dc_name is not None or plan is not None) else 0
        sig = self._sig(sig_table, sig_key, node)
        locals_ = {}
        if dc_name is not None:
            locals_["self"] = ("dataclass", dc_name)
        elif offset and plan is not None:
            locals_[node.args.args[0].arg] = ("component", plan.key)
        argnames = [a.arg for a in node.args.args[offset:]] + \
                   [a.arg for a in node.args.kwonlyargs]
        for i, an in enumerate(argnames):
            locals_[an] = sig[0][i] if i < len(sig[0]) else UNKNOWN
        seed = {an: locals_[an] for an in argnames if an in locals_}
        returns = []
        prov = {}
        for it in range(3):
            if it:
                # REM-3 (mechanism K): re-seed the parameter
                # locals from the signature at every pass over
                # the body. The passes share one locals dict,
                # so a parameter REBOUND mid-body leaked its
                # post-rebind type into bindings the source
                # order places BEFORE the rebind: in
                # Scoreboard's _wb_set_req_method (flat =
                # phys_reg, then phys_reg = PhysRegId(...),
                # then idx = flat), the second pass re-read
                # flat from the rebound phys_reg and recorded
                # _wb_place's flat_index argument as PhysRegId
                # - the artifact that kept _wb_place's second
                # slot off int. A parameter's value at a
                # program point is its signature value or the
                # rebind the walk itself performs in order;
                # restoring the entry value at each pass makes
                # every pass re-derive the rest in source
                # order. Non-parameter locals keep their
                # carried values (loop-carried flow within the
                # body relies on them), and prov is re-derived
                # with them.
                for an, t in seed.items():
                    locals_[an] = t
                prov = {}
            for stmt in node.body:
                self._process_stmt(stmt, plan, locals_, returns,
                                   dc_name, prov)
        ret = NONE_T
        for t in returns:
            ret = t if ret == NONE_T else unify(ret, t)
        if ret == UNKNOWN:
            # R-3: every return expression was untyped (e.g.
            # all call an as-yet-untyped callee, whose return
            # now reports UNKNOWN rather than the NONE_T seed):
            # that is no evidence, not an int return.
            ret = NONE_T
        if sig_key is not None:
            args, old_ret = sig_table[sig_key]
            decl = self._declared_ret(node)
            if decl is not None:
                if old_ret != decl:
                    sig_table[sig_key] = (args, decl)
                    self.changed = True
            elif id(node) in self.fill_proofs:
                # BL-3 (M5): the return was reconciled by the
                # provable-fill proof; the body's own harvest
                # still sees the None seed and would unify the
                # Optional back in. The proof is a property of
                # the body, so the reconciled type stands.
                pass
            elif ret != NONE_T and old_ret == NONE_T:
                sig_table[sig_key] = (args, ret)
                self.changed = True
            elif ret != NONE_T:
                sig_table[sig_key] = (args,
                                      self._unify_into(old_ret, ret))
        self._cur_dc = prev_dc

    def _process_lambda(self, plan, lam, table, key):
        """R-1: type a lambda callee's single-expression body
        with its parameters bound to the signature's current
        arg types; the body's type is the return type. Then run
        the forwarding harvest: the lambda body is in practice
        a single forwarding call, and an argument that IS one
        of the lambda's parameters, passed to a callee whose
        signature types that position, types the parameter -
        the forwarded call's target signature is the signature
        source the Type=None declaration withholds."""
        args, _ = self._sig(table, key, lam)
        locals_ = {}
        names = [a.arg for a in lam.args.args] + \
            [a.arg for a in lam.args.kwonlyargs]
        for i, an in enumerate(names):
            locals_[an] = args[i] if i < len(args) else UNKNOWN
        ret = self.expr_type(lam.body, plan, locals_)
        if isinstance(lam.body, ast.Call):
            self._lambda_forward(plan, lam, table, key)
        args, old_ret = table[key]
        if ret not in (NONE_T, UNKNOWN) and old_ret == NONE_T:
            table[key] = (args, ret)
            self.changed = True
        elif ret not in (NONE_T, UNKNOWN) and old_ret != UNKNOWN:
            table[key] = (args, self._unify_into(old_ret, ret))

    def _lambda_forward(self, plan, lam, table, key):
        got = self._forward_callee_sig(plan, lam.body)
        if got is None:
            return
        cargs, cnames = got
        args, ret = table[key]
        names = [a.arg for a in lam.args.args] + \
            [a.arg for a in lam.args.kwonlyargs]
        pos = {}
        for j, an in enumerate(names):
            pos.setdefault(an, j)
        pairs = []
        for i, a in enumerate(lam.body.args):
            if i < len(cargs):
                pairs.append((a, cargs[i]))
        if cnames is not None and len(cnames) == len(cargs):
            for kw in lam.body.keywords:
                if kw.arg in cnames:
                    pairs.append((kw.value,
                                  cargs[cnames.index(kw.arg)]))
        changed = False
        for anode, ct in pairs:
            if isinstance(anode, ast.Name) and anode.id in pos:
                j = pos[anode.id]
                if j < len(args):
                    new = self._merge_arg(args[j], ct)
                    if new != args[j]:
                        args[j] = new
                        changed = True
        if changed:
            table[key] = (args, ret)
            self.changed = True

    def _forward_callee_sig(self, plan, call):
        """(arg types, param names or None) of the signature a
        forwarding call's target carries, for the shapes a
        lambda callee forwards to: s.<alias / connection /
        interface / helper / caller port>(...) and
        s.<sub>.<interface>(...). None when the target has no
        translator-known signature."""
        func = call.func
        if not isinstance(func, ast.Attribute):
            return None
        if is_s_attr(func):
            a = func.attr
            if a in plan.aliases:
                resolved = self._resolve_chain_ifc(
                    plan, plan.aliases[a])
                if resolved is None:
                    return None
                tplan, ifc = resolved
                node = _ref_node(tplan.info,
                                 tplan.info.interfaces[ifc][0])
                if node is None:
                    return None
                args, _ = self._sig(tplan.method_sigs, ifc, node)
                return args, self._arg_names(node, True)
            if a in plan.info.connections:
                sub_attr, callee = plan.info.connections[a]
                sub = plan.sub_plans.get(sub_attr)
                if sub is None or callee not in sub.info.interfaces:
                    return None
                node = _ref_node(sub.info,
                                 sub.info.interfaces[callee][0])
                if node is None:
                    return None
                args, _ = self._sig(sub.method_sigs, callee, node)
                return args, self._arg_names(node, True)
            if a in plan.info.interfaces:
                node = _ref_node(plan.info,
                                 plan.info.interfaces[a][0])
                if node is None:
                    return None
                args, _ = self._sig(plan.method_sigs, a, node)
                return args, self._arg_names(node, True)
            if a in plan.info.helper_aliases:
                hn = plan.info.helper_aliases[a]
                if hn not in plan.info.closures:
                    return None
                node = plan.info.closures[hn]
                args, _ = self._sig(plan.helper_sigs, hn, node)
                return args, self._arg_names(node, True)
            if a in plan.info.closures:
                node = plan.info.closures[a]
                args, _ = self._sig(plan.helper_sigs, a, node)
                return args, self._arg_names(node, True)
            if a in plan.info.caller_ports:
                ent = plan.caller_sigs.get(a)
                if ent is not None:
                    return list(ent[0]), None
            return None
        if isinstance(func.value, ast.Attribute) \
                and is_s_attr(func.value):
            sub = plan.sub_plans.get(func.value.attr)
            if sub is not None and func.attr in sub.info.interfaces:
                node = _ref_node(sub.info,
                                 sub.info.interfaces[func.attr][0])
                if node is None:
                    return None
                args, _ = self._sig(sub.method_sigs, func.attr,
                                    node)
                return args, self._arg_names(node, True)
        return None

    def _check_lambda_sigs(self):
        """R-1: a lambda-method (or lambda-rdy) callee whose
        parameters no evidence determined - not the lambda's
        own annotations or defaults, not any call site, and not
        the signature of the call it forwards to - cannot be
        emitted honestly: at baseline the mirror carried no
        parameters at all and a default-int return, and bodies
        referencing the parameters did not build. Name each
        indeterminate parameter (and an indeterminate return)
        as a problem; generation refuses. A variadic lambda is
        named the same way: the dialect has no variadic method
        shape. Runs once, after the last pass, so every
        evidence source has spoken."""
        for plan in self.tr.plans.values():
            info = plan.info
            for ifc, (mref, rref, stmt) in info.interfaces.items():
                for kind, ref, table in (
                        ("method", mref, plan.method_sigs),
                        ("rdy", rref, plan.rdy_sigs)):
                    if not ref or ref[0] != "lambda":
                        continue
                    lam = ref[1]
                    sig = table.get(ifc)
                    args = sig[0] if sig else []
                    names = [a.arg for a in lam.args.args]
                    off = 1 if names and names[0] in ("s", "self") \
                        else 0
                    names = names[off:] + \
                        [a.arg for a in lam.args.kwonlyargs]
                    bad = []
                    if lam.args.vararg is not None \
                            or lam.args.kwarg is not None:
                        bad.append("variadic parameters")
                    for i, an in enumerate(names):
                        t = args[i] if i < len(args) else UNKNOWN
                        if not type_complete(t):
                            bad.append(
                                f"parameter {an!r} (type "
                                f"{type_name(t)})")
                    if kind == "method" and sig is not None \
                            and sig[1] != NONE_T \
                            and not type_complete(sig[1]):
                        bad.append(f"the return (type "
                                   f"{type_name(sig[1])})")
                    for b in bad:
                        self.tr.diags.add(
                            ERROR, info, stmt, f"interface {ifc}",
                            f"the lambda {kind} of CalleeIfcCL "
                            f"{ifc} has {b} that no evidence "
                            f"determines: not the lambda's "
                            f"annotations, not any call site, and "
                            f"not the signature of the call the "
                            f"lambda forwards to. The emitted "
                            f"method cannot carry a guessed type; "
                            f"annotate the lambda, give the "
                            f"interface a Type the body matches, "
                            f"or bind a construct-local def "
                            f"instead.")

    def _check_duck_sigs(self):
        """R-3: a duck-typed parameter (two or more dataclass
        shapes evidenced at its call sites - see _merge_arg)
        is sound where every member shape covers every access
        the body makes on the parameter, with agreeing field
        types: the model's duck-typed helpers read the same
        flag fields off two record shapes precisely because
        those fields agree. Access coverage is a
        flow-insensitive over-approximation, though - a
        discriminated helper (MMU's _regime reads each
        shape's fields only under the branch that selects
        that shape) is legitimate and uncovered by
        construction, and a member can also be a structural
        pass smallest-covering guess rather than call-site
        evidence. An uncovered access is therefore a WARNING
        (the E'-class marker for build debt this root carries:
        the parameter is emitted unannotated, and whether
        Codon accepts each instantiation is answered per root
        at build), never a silent pick of one member. A duck
        in an interface method signature (whose shape the
        mirror and the export ABI must carry concretely), a
        duck inside a container type, or a duck in a stored
        field type remains a named ERROR: no emission shape
        can carry those. Runs once, after the last pass, like
        _check_lambda_sigs."""

        def duck_of(t):
            if t[0] == "duck":
                return t[1]
            if t[0] == "optional":
                return duck_of(t[1])
            return None

        def accesses(node, pname):
            aliases = {pname}
            for sub in ast.walk(node):
                if isinstance(sub, ast.Assign) \
                        and len(sub.targets) == 1 \
                        and isinstance(sub.targets[0], ast.Name) \
                        and isinstance(sub.value, ast.Name) \
                        and sub.value.id in aliases:
                    aliases.add(sub.targets[0].id)
            call_funcs = {id(sub.func) for sub in ast.walk(node)
                          if isinstance(sub, ast.Call)
                          and isinstance(sub.func, ast.Attribute)}
            fields, methods = set(), set()
            for sub in ast.walk(node):
                if isinstance(sub, ast.Attribute) \
                        and isinstance(sub.value, ast.Name) \
                        and sub.value.id in aliases:
                    if id(sub) in call_funcs:
                        methods.add(sub.attr)
                    else:
                        fields.add(sub.attr)
            return fields, methods

        def elem_accesses(node, pname, depth):
            """Attribute accesses on ELEMENTS of a container
            parameter (REM-3, mechanism K): attribute reads
            whose base is the parameter - or an alias bound
            straight from it - subscripted `depth` times. The
            coverage check below then asks the same question
            of the element shapes as accesses() asks of a
            scalar duck's shapes."""
            aliases = {pname}
            for sub in ast.walk(node):
                if isinstance(sub, ast.Assign) \
                        and len(sub.targets) == 1 \
                        and isinstance(sub.targets[0], ast.Name) \
                        and isinstance(sub.value, ast.Name) \
                        and sub.value.id in aliases:
                    aliases.add(sub.targets[0].id)
            call_funcs = {id(sub.func) for sub in ast.walk(node)
                          if isinstance(sub, ast.Call)
                          and isinstance(sub.func, ast.Attribute)}
            fields, methods = set(), set()
            for sub in ast.walk(node):
                if not isinstance(sub, ast.Attribute):
                    continue
                base = sub.value
                d = 0
                while isinstance(base, ast.Subscript):
                    d += 1
                    base = base.value
                if d != depth or not isinstance(base, ast.Name) \
                        or base.id not in aliases:
                    continue
                if id(sub) in call_funcs:
                    methods.add(sub.attr)
                else:
                    fields.add(sub.attr)
            return fields, methods

        for plan in self.tr.plans.values():
            for fname, ft in plan.field_types.items():
                if _has_duck(ft):
                    self.tr.diags.add(
                        ERROR, plan.info, None, plan.key,
                        f"field {fname} of {plan.key} is evidenced "
                        f"with several dataclass shapes "
                        f"({type_name(ft)}); a stored field must "
                        f"have one concrete shape")
        for dcname, tbl in self.dc_field_types.items():
            dc = self.tr.dataclasses[dcname]
            for fname, ft in tbl.items():
                if _has_duck(ft):
                    self.tr.diags.add(
                        ERROR, dc, None, dcname,
                        f"field {fname} of dataclass {dcname} is "
                        f"evidenced with several dataclass shapes "
                        f"({type_name(ft)}); a stored field must "
                        f"have one concrete shape")

        cands = []
        for plan, table, key, node in self._all_callables():
            if plan is not None:
                # dc_style True: plan signatures exclude a
                # leading receiver (REM-2). The dataclass
                # candidates below pair the same way; the
                # module-helper candidates keep False - their
                # signatures carry every parameter.
                cands.append((plan, table, key, node, plan.info,
                              table is plan.method_sigs
                              or table is plan.rdy_sigs, True))
        for dcname, dc in self.tr.dataclasses.items():
            for mname, node in dc.methods.items():
                cands.append((None, self.dc_sigs.setdefault(
                    dcname, {}), mname, node, dc, False, True))
        for key, rec in self.tr.module_helpers.items():
            if "extern" in rec or "python_only" in rec:
                continue  # S-C: no body for the duck-coverage
                # check to read.
            cands.append((None, self.tr.module_sigs, key,
                          rec["node"], rec["info"], False, False))
        for plan, table, key, node, info, is_ifc, dc_style in cands:
            sig = table.get(key)
            if sig is None:
                continue
            args, ret = sig
            names = self._arg_names(node, dc_style)
            for i, t in enumerate(args):
                nameset = duck_of(t)
                depth = 0
                if nameset is None and _has_duck(t):
                    # REM-3 (mechanism K): a duck under list
                    # wrappers only - a container parameter
                    # whose element evidence spans several
                    # shapes, MMU's _lru_victim entries - is
                    # the scalar duck one level down: a plain
                    # callable emits it unannotated and Codon
                    # instantiates it per call site, so it gets
                    # the scalar duck's coverage check over its
                    # ELEMENT accesses. Any other wrapper
                    # (tuple, dict, callable) still has no
                    # emission shape.
                    core = t
                    while core[0] in ("optional", "list"):
                        if core[0] == "list":
                            depth += 1
                        core = core[1]
                    if core[0] == "duck":
                        nameset = core[1]
                    else:
                        self.tr.diags.add(
                            ERROR, info, node, str(key),
                            f"parameter {i} of {key} carries a "
                            f"dataclass-shape union inside "
                            f"{type_name(t)}, which no emission "
                            f"shape can carry")
                        continue
                if nameset is None:
                    continue
                pname = names[i] if i < len(names) else f"#{i}"
                if is_ifc:
                    self.tr.diags.add(
                        ERROR, info, node, str(key),
                        f"interface parameter {pname!r} of {key} "
                        f"is evidenced with several dataclass "
                        f"shapes ({type_name(t)}); an interface "
                        f"method's signature must have one "
                        f"concrete shape")
                    continue
                if depth:
                    fields, methods = elem_accesses(node, pname,
                                                    depth)
                else:
                    fields, methods = accesses(node, pname)
                for member in nameset:
                    dc = self.tr.dataclasses.get(member)
                    declared = {}
                    if dc is not None:
                        declared = {n: ty for n, ty, _
                                    in dc.fields}
                    for f in sorted(fields):
                        if f not in declared:
                            self.tr.diags.add_warning(
                                info, node, str(key),
                                f"parameter {pname!r} of {key} is "
                                f"used with dataclass shapes "
                                f"{type_name(t)}, but shape "
                                f"{member} has no field {f!r} "
                                f"the body reads")
                    for m in sorted(methods):
                        if dc is None or m not in dc.methods:
                            self.tr.diags.add_warning(
                                info, node, str(key),
                                f"parameter {pname!r} of {key} is "
                                f"used with dataclass shapes "
                                f"{type_name(t)}, but shape "
                                f"{member} has no method {m!r} "
                                f"the body calls")
                for f in sorted(fields):
                    ts = []
                    for member in nameset:
                        dc = self.tr.dataclasses.get(member)
                        if dc is not None:
                            for n, ty, _ in dc.fields:
                                if n == f:
                                    ts.append(ty)
                    u = ts[0] if ts else UNKNOWN
                    for ty in ts[1:]:
                        u = unify(u, ty)
                    if ts and u == UNKNOWN:
                        self.tr.diags.add_warning(
                            info, node, str(key),
                            f"parameter {pname!r} of {key} reads "
                            f"field {f!r} whose types disagree "
                            f"across the duck shapes "
                            f"{type_name(t)}")
            if _has_duck(ret):
                if is_ifc:
                    self.tr.diags.add(
                        ERROR, info, node, str(key),
                        f"the return of interface {key} is "
                        f"evidenced with several dataclass shapes "
                        f"({type_name(ret)}); an interface "
                        f"method's signature must have one "
                        f"concrete shape")
                elif duck_of(ret) is None:
                    self.tr.diags.add(
                        ERROR, info, node, str(key),
                        f"the return of {key} carries a "
                        f"dataclass-shape union inside "
                        f"{type_name(ret)}, which no emission "
                        f"shape can carry")

    def _process_stmt(self, stmt, plan, locals_, returns, dc_name,
                      prov):
        for n in ast.walk(stmt):
            if isinstance(n, ast.Return) and n.value is not None:
                returns.append(self.expr_type(n.value, plan, locals_))
            elif isinstance(n, ast.Assign):
                t = self.expr_type(n.value, plan, locals_)
                for tgt in n.targets:
                    self._bind_target(tgt, t, plan, locals_, dc_name,
                                      n.value, prov)
                    if isinstance(tgt, ast.Name) \
                            and isinstance(n.value, ast.Subscript) \
                            and is_s_attr(n.value.value):
                        prov[tgt.id] = n.value.value.attr
            elif isinstance(n, ast.AugAssign):
                t = self.expr_type(n.value, plan, locals_)
                self._bind_target(n.target, t, plan, locals_, dc_name,
                                  n.value, prov)
            elif isinstance(n, ast.Call):
                self._harvest_container_call(n, plan, locals_,
                                             dc_name)
                self.expr_type(n, plan, locals_)

    def _harvest_container_call(self, n, plan, locals_, dc_name):
        """A list field's element type often appears ONLY at
        append / extend / insert sites (staging queues initialized
        [] in construct and filled in bodies). Harvest those into
        the field's element type; without this the field typer
        sees only the empty initializer."""
        f = n.func
        if not isinstance(f, ast.Attribute) or f.attr not in (
                "append", "extend", "insert"):
            return
        if f.attr == "append" and len(n.args) == 1:
            et = self.expr_type(n.args[0], plan, locals_)
        elif f.attr == "insert" and len(n.args) == 2:
            et = self.expr_type(n.args[1], plan, locals_)
        elif f.attr == "extend" and len(n.args) == 1:
            et = self._elem_of_type(
                self.expr_type(n.args[0], plan, locals_))
        else:
            return
        if not type_complete(et):
            return
        base = f.value
        # Appends to an ELEMENT of a list field (per-thread /
        # per-slot buffers: s.f[i].append(x)) type the field's
        # element as a list of et; deeper nesting wraps further.
        depth = 0
        inner = base
        while isinstance(inner, ast.Subscript):
            depth += 1
            inner = inner.value
        if depth and plan is not None and is_s_attr(inner):
            wrapped = et
            for _ in range(depth):
                wrapped = ("list", wrapped)
            self._field_write(plan, inner.attr, wrapped, elem=True)
            return
        if plan is not None and is_s_attr(base):
            self._field_write(plan, base.attr, et, elem=True)
        elif isinstance(base, ast.Name):
            cur = locals_.get(base.id, UNKNOWN)
            if cur[0] == "list":
                new = unify(cur[1], et)
                if new != UNKNOWN and new != cur[1]:
                    locals_[base.id] = ("list", new)
                    self.changed = True
            if plan is not None and base.id in plan.promoted:
                pt = plan.promoted[base.id]
                if pt[0] == "list":
                    new = unify(pt[1], et)
                    if new != UNKNOWN and new != pt[1]:
                        plan.promoted[base.id] = ("list", new)
                        self.changed = True
        elif isinstance(base, ast.Attribute) \
                and isinstance(base.value, ast.Name) \
                and base.value.id == "self" and dc_name is not None:
            self._refine_dc_field(dc_name, base.attr, ("list", et))

    def _bind_target(self, tgt, t, plan, locals_, dc_name, value_node,
                     prov, augment=False):
        if isinstance(tgt, ast.Name):
            cur = locals_.get(tgt.id, UNKNOWN)
            new = self._unify_into(cur, t)
            locals_[tgt.id] = new
            if plan is not None and tgt.id in plan.promoted \
                    and not _has_duck(t):
                plan.promoted[tgt.id] = self._unify_into(
                    plan.promoted[tgt.id], t)
        elif isinstance(tgt, ast.Attribute) and plan is not None \
                and is_s_attr(tgt):
            self._field_write(plan, tgt.attr, t, elem=False)
        elif isinstance(tgt, ast.Attribute):
            bt = self.expr_type(tgt.value, plan, locals_)
            if bt[0] == "optional":
                bt = bt[1]
            if bt[0] == "dataclass":
                self._refine_dc_field(bt[1], tgt.attr, t)
                self._note_bare_tuple_evidence(
                    bt[1], tgt.attr, value_node, plan, locals_)
            elif bt[0] == "duck":
                # A field write through a duck-typed value
                # (R-3) refines the field on every member
                # shape that carries it.
                for dcname in bt[1]:
                    dc = self.tr.dataclasses.get(dcname)
                    if dc is not None and tgt.attr in (
                            n for n, _, _ in dc.fields):
                        self._refine_dc_field(dcname, tgt.attr, t)
                        self._note_bare_tuple_evidence(
                            dcname, tgt.attr, value_node, plan,
                            locals_)
        elif isinstance(tgt, ast.Subscript):
            base = tgt.value
            if isinstance(base, ast.Attribute) and plan is not None \
                    and is_s_attr(base):
                self._field_write(plan, base.attr, t, elem=True)
                # Reverse flow: writing an unknown-typed buffer's
                # element into a typed sink types the buffer's
                # elements (pending-buffer chains in the SM resolve
                # this way, one hop per fixpoint round).
                sink = plan.field_types.get(base.attr, UNKNOWN)
                if sink[0] == "list" and sink[1] not in (UNKNOWN,
                                                         NONE_T):
                    src = None
                    if isinstance(value_node, ast.Subscript) \
                            and is_s_attr(value_node.value):
                        src = value_node.value.attr
                    elif isinstance(value_node, ast.Name) \
                            and value_node.id in prov:
                        src = prov[value_node.id]
                    if src and src in plan.field_types:
                        cur = plan.field_types[src]
                        if cur[0] == "list" and cur[1] in (
                                UNKNOWN, NONE_T, ("optional", UNKNOWN)):
                            elem = sink[1]
                            if cur[1] == NONE_T \
                                    and elem[0] != "optional":
                                elem = ("optional", elem)
                            plan.field_types[src] = ("list", elem)
                            self.changed = True
            elif isinstance(base, ast.Name):
                cur = locals_.get(base.id, UNKNOWN)
                if cur[0] == "list":
                    locals_[base.id] = ("list", self._unify_into(
                        cur[1], t))
                if plan is not None and base.id in plan.promoted \
                        and not _has_duck(t):
                    pt = plan.promoted[base.id]
                    if pt[0] == "list":
                        plan.promoted[base.id] = (
                            "list", self._unify_into(pt[1], t))
        elif isinstance(tgt, ast.Tuple):
            if t[0] == "tuple" and len(t[1]) == len(tgt.elts):
                for e, et in zip(tgt.elts, t[1]):
                    self._bind_target(e, et, plan, locals_, dc_name,
                                      value_node, prov)

    def _field_write(self, plan, name, t, elem):
        if _has_duck(t):
            # R-3: a duck type is per-call-site evidence, never
            # stored-shape evidence - a field keeps the concrete
            # type its own evidence gives it (a genuinely
            # two-shape write stays build-visible at the write,
            # in the root that owns it).
            return
        if name not in plan.field_types:
            return
        cur = plan.field_types[name]
        if elem:
            if name in plan.decl_locked:
                # B7 (T-b): a field seeded solely by a
                # construct-local factory helper takes the
                # helper's annotated return type over
                # conflicting append evidence (the REM-3
                # declared-wins discipline, extended from
                # dataclass fields to factory-seeded state).
                # The appends' Optional elements are the
                # (T-c) hoist's concern at emission, not a
                # reason to widen the stored shape.
                return
            if cur[0] == "list":
                new_elem = unify(cur[1], t)
                if new_elem != cur[1] and new_elem != UNKNOWN:
                    plan.field_types[name] = ("list", new_elem)
                    self.changed = True
            return
        if name in plan.locked:
            return
        new = unify(cur, t)
        if new != cur:
            plan.field_types[name] = new
            self.changed = True

    def _note_bare_tuple_evidence(self, dcname, fname, vnode, plan,
                                  locals_):
        """R-5 (f2): record the element type a write evidences
        for a dataclass field declared with a bare `tuple`
        annotation. Such a field is a variable-length sequence
        in the model (the annotation names no arity), and its
        writes are the only place the element type exists.
        Evidence shapes: a tuple literal (its elements), a
        concatenation with a tuple literal (the literal's
        elements), and tuple(<list>) (the list's element).
        Literal elements unwrap one Optional layer: an element
        stored from a literal is an element value, and where
        the model dequeues it from an Optional-typed slot the
        None case is discharged by the model's own guard
        before the store (MMU's coalescing head is the shape).
        Whole-value evidence (a name, a call result) keeps its
        Optional, and unify widens to it — the safe direction.
        Conflicting evidence poisons the entry (UNKNOWN), and
        a poisoned field never converts."""
        dc = self.tr.dataclasses.get(dcname)
        if dc is None:
            return
        declared = next((t for n, t, _ in dc.fields if n == fname),
                        None)
        if declared != ("tuple", (UNKNOWN,)):
            return
        ets = []

        def from_literal(tnode):
            for e in tnode.elts:
                et = self.expr_type(e, plan, locals_)
                if et[0] == "optional":
                    et = et[1]
                if et != UNKNOWN:
                    ets.append(et)

        if isinstance(vnode, ast.Tuple):
            from_literal(vnode)
        elif isinstance(vnode, ast.BinOp) \
                and isinstance(vnode.op, ast.Add):
            for side in (vnode.left, vnode.right):
                if isinstance(side, ast.Tuple):
                    from_literal(side)
        elif isinstance(vnode, ast.Call) \
                and isinstance(vnode.func, ast.Name) \
                and vnode.func.id == "tuple" \
                and len(vnode.args) == 1 and not vnode.keywords:
            at = self.expr_type(vnode.args[0], plan, locals_)
            if at[0] == "list" and at[1] != UNKNOWN:
                ets.append(at[1])
        for et in ets:
            key = (dcname, fname)
            prev = self.bare_tuple_elem.get(key)
            if prev is None:
                self.bare_tuple_elem[key] = et
            elif prev != UNKNOWN:
                # A conflict lands on UNKNOWN (poison); unify
                # would revive a poisoned entry (its UNKNOWN arm
                # returns the other side), so poison is kept
                # explicitly.
                self.bare_tuple_elem[key] = unify(prev, et)

    def _refine_dc_field(self, dcname, fname, t):
        """Widen a dataclass field's type from construction/write
        evidence. An annotation can lie: FTQHeadEntry.ft_bb_idx is
        annotated int, but the model stores FTQEntry.bb_idx (None
        for entries with no BB row) in it — the model's own
        roundtrip test proves the field is really Optional."""
        if dcname not in self.tr.dataclasses or t == UNKNOWN:
            return
        # S-B2 rider 2: write evidence naming a plain Enum lands
        # as its value type, same fold as the declaration.
        t = _fold_enum_field_type(
            t, self.tr.dataclasses[dcname].module)
        if _has_duck(t):
            return  # per-call-site evidence; see _field_write
        tbl = self.dc_field_types.setdefault(
            dcname, {n: ty for n, ty, _ in
                     self.tr.dataclasses[dcname].fields})
        if fname not in tbl:
            return
        new = unify(tbl[fname], t)
        if new != UNKNOWN:
            # REM-5 (mechanism C): this is the field-storage
            # site - the one place a declared dataclass field
            # type meets unify-merged evidence (construction
            # arguments, attribute writes, duck-member writes,
            # list appends into a dataclass field all funnel
            # here). The declared type wins over unify's
            # bool/int collapse; unify itself is untouched.
            declared = next(ty for n, ty, _ in
                            self.tr.dataclasses[dcname].fields
                            if n == fname)
            new = _declared_wins(declared, new)
        if new != UNKNOWN and new != tbl[fname]:
            tbl[fname] = new
            self.changed = True

    # -- driver --------------------------------------------------------------

    def run(self):
        self._fixpoint()
        # REM-3 (mechanism K): declared-field landing evidence
        # resolves before the structural pass spends its
        # smallest-covering guess on the same slots (see
        # _field_landing_pass for the precedence rule).
        for _ in range(3):
            if not self._field_landing_pass():
                break
            self._fixpoint()
        if self._structural_pass():
            self._fixpoint()
        if self._arg_use_pass():
            self._fixpoint()
        if self._fill_pass():
            self._fixpoint()
        if self._default_int_pass():
            self._fixpoint()
        # A return that only reaches its List[Optional[X]] shape
        # in the last fixpoint gets the same reconciliation;
        # no fixpoint follows (the proof is sticky in
        # process_body, and consumers read the signature at
        # emission).
        self._fill_pass()
        self._check_lambda_sigs()
        self._check_duck_sigs()
        self._check_no_evidence_bundle_stores()
        self._check_append_evidence()
        self._check_field_landings()
        self._tuple_return_pass()
        # R-5 (f2): a dataclass field declared with a bare
        # `tuple` annotation is a variable-length sequence in
        # the model, and Codon has no variable-length tuple
        # type: its Tuple[...] is fixed-arity, and the model's
        # () default matches no Tuple[...] parameter (probed:
        # 'Tuple' does not match expected type 'Tuple[int]',
        # for any element type). A field whose writes evidence
        # one concrete element type is therefore re-represented
        # as a List of that element type. The field table is
        # unaffected: inside a dataclass both kinds yield no
        # leaves. The mirror treats the field like a factory
        # field (BL-2 M1): an Optional sentinel parameter, the
        # empty list built per construction - the () default
        # cannot typecheck as a List default either, and a
        # shared [] signature default would alias.
        for (dcname, fname), et in self.bare_tuple_elem.items():
            if not type_complete(et):
                continue
            dc = self.tr.dataclasses[dcname]
            tbl = self.dc_field_types.setdefault(
                dcname, {n: ty for n, ty, _ in dc.fields})
            tbl[fname] = ("list", et)
            self.converted_dc_fields[(dcname, fname)] = et
            dc.factory_fields.add(fname)
            dc.fields = [(n, t, "[]" if n == fname else d)
                         for n, t, d in dc.fields]
        for dcname, tbl in self.dc_field_types.items():
            dc = self.tr.dataclasses[dcname]
            dc.fields = [(n, tbl.get(n, t), d)
                         for n, t, d in dc.fields]

    def _fixpoint(self):
        for _ in range(40):
            self.changed = False
            for plan in self.tr.plans.values():
                self._process_init_stmts(plan)
                for name, node in plan.helpers().items():
                    self.process_body(plan, node, plan.helper_sigs, name)
                for ifc, (mref, rref, _) in plan.info.interfaces.items():
                    if mref and mref[0] == "fn" \
                            and mref[1] in plan.info.closures:
                        self.process_body(
                            plan, plan.info.closures[mref[1]],
                            plan.method_sigs, ifc)
                    elif mref and mref[0] == "lambda":
                        self._process_lambda(
                            plan, mref[1], plan.method_sigs, ifc)
                    if rref and rref[0] == "fn" \
                            and rref[1] in plan.info.closures:
                        self.process_body(
                            plan, plan.info.closures[rref[1]],
                            plan.rdy_sigs, ifc)
                    elif rref and rref[0] == "lambda":
                        self._process_lambda(
                            plan, rref[1], plan.rdy_sigs, ifc)
                for name, (kind, node) in plan.info.blocks.items():
                    self.process_body(plan, node, {}, None)
            for key, rec in self.tr.module_helpers.items():
                if "extern" in rec or "python_only" in rec:
                    continue  # S-C: declared forms have no
                    # translatable body to process; their
                    # signatures stand as seeded at collection.
                self._cur_home = rec["info"]
                self.process_body(None, rec["node"],
                                  self.tr.module_sigs, key)
            self._cur_home = None
            for dcname, dc in self.tr.dataclasses.items():
                for mname, node in dc.methods.items():
                    self.process_body(None, node,
                                      self.dc_sigs.setdefault(dcname, {}),
                                      mname, dc_name=dcname)
            if not self.changed:
                break

    def _all_callables(self):
        """(plan_or_None, sig_table, key, node) for every callable."""
        out = []
        for plan in self.tr.plans.values():
            for name, node in plan.helpers().items():
                out.append((plan, plan.helper_sigs, name, node))
            for ifc, (mref, rref, _) in plan.info.interfaces.items():
                if mref and mref[0] == "fn" \
                        and mref[1] in plan.info.closures:
                    out.append((plan, plan.method_sigs, ifc,
                                plan.info.closures[mref[1]]))
                elif mref and mref[0] == "lambda":
                    # R-1: lambda callees join the callable
                    # universe (structural / arg-use evidence);
                    # _default_int_pass and _fill_pass exempt
                    # them explicitly.
                    out.append((plan, plan.method_sigs, ifc,
                                mref[1]))
                if rref and rref[0] == "fn" \
                        and rref[1] in plan.info.closures:
                    out.append((plan, plan.rdy_sigs, ifc,
                                plan.info.closures[rref[1]]))
                elif rref and rref[0] == "lambda":
                    out.append((plan, plan.rdy_sigs, ifc,
                                rref[1]))
        for dcname, dc in self.tr.dataclasses.items():
            for mname, node in dc.methods.items():
                out.append((None, self.dc_sigs.setdefault(dcname, {}),
                            mname, node))
        return out

    @staticmethod
    def _arg_names(node, dc_style):
        """The parameter names paired with a signature's arg
        slots, in slot order. dc_style states the pairing:
        True when the signature's slots exclude a leading
        receiver (a first parameter named s / self) - every
        signature _sig creates, for component closures and
        class methods as much as for dataclass methods - and
        False when the slots carry every parameter, which is
        only module_sigs (collect_module_helpers pre-seeds
        them full-length, and a helper's first parameter may
        be a plain value named s). REM-2: at baseline the
        component-side consumers passed False, pairing names
        INCLUDING the receiver with slots EXCLUDING it, so
        every pairing shifted by one - a keyword argument
        landed in the next parameter's slot (MMU's
        mem_fault=True recorded onto addr2 - mechanism J),
        and the structural pass attributed one parameter's
        attribute accesses to its neighbour (nxt's _WalkState
        recorded onto mem_fault)."""
        args = list(node.args.args)
        if dc_style and args and args[0].arg in ("s", "self"):
            args = args[1:]
        return [a.arg for a in args] + [a.arg for a in
                                        node.args.kwonlyargs]

    def _structural_pass(self):
        """Type an UNKNOWN argument from the attributes accessed on
        it: the registered dataclass whose fields cover every access
        (the codebase's prefixed payload fields make this exact)."""
        changed = False
        for plan, table, key, node in self._all_callables():
            # Both callable kinds here (component closures /
            # methods and dataclass methods) pair names with
            # receiver-excluding slots (REM-2).
            dc_style = True
            args, _ = self._sig(table, key, node)
            names = self._arg_names(node, dc_style)
            for i, an in enumerate(names):
                if i >= len(args) or args[i] not in (
                        UNKNOWN, NONE_T, ("optional", UNKNOWN)):
                    continue
                aliases = {an}
                for n in ast.walk(node):
                    if isinstance(n, ast.Assign) \
                            and isinstance(n.value, ast.Name) \
                            and n.value.id == an:
                        for t in n.targets:
                            if isinstance(t, ast.Name):
                                aliases.add(t.id)
                accesses = {n.attr for n in ast.walk(node)
                            if isinstance(n, ast.Attribute)
                            and isinstance(n.value, ast.Name)
                            and n.value.id in aliases}
                # A getattr WITHOUT a default asserts presence
                # exactly like a direct access, so its name is
                # coverage evidence too. A defaulted getattr name
                # and hasattr names are not: the field may
                # legitimately be absent there.
                for n in ast.walk(node):
                    if isinstance(n, ast.Call) \
                            and isinstance(n.func, ast.Name) \
                            and n.func.id == "getattr" \
                            and len(n.args) == 2 and not n.keywords \
                            and isinstance(n.args[0], ast.Name) \
                            and n.args[0].id in aliases \
                            and isinstance(n.args[1], ast.Constant) \
                            and isinstance(n.args[1].value, str):
                        accesses.add(n.args[1].value)
                if not accesses:
                    continue
                cands = [dc for dc in self.tr.dataclasses.values()
                         if accesses <= {f for f, _, _ in dc.fields}]
                if cands:
                    best = min(cands, key=lambda dc: len(dc.fields))
                    new = ("dataclass", best.name)
                    if args[i] == NONE_T or args[i][0] == "optional":
                        new = ("optional", new)
                    args[i] = new
                    changed = True
        # Fields: attribute accesses on s.<field> (or on a local
        # assigned straight from it) identify a dataclass payload
        # the value flow cannot reach — pending-request fields whose
        # only writer is an interface argument assigned verbatim
        # (s._pending_insert = ftq_req), so neither side types the
        # other. The access set is the evidence.
        for plan in self.tr.plans.values():
            bodies = list(plan.helpers().values())
            for ifc, (mref, rref, _) in plan.info.interfaces.items():
                for ref in (mref, rref):
                    if ref and ref[0] == "fn" \
                            and ref[1] in plan.info.closures:
                        bodies.append(plan.info.closures[ref[1]])
            for name, (kind, node) in plan.info.blocks.items():
                bodies.append(node)
            accesses = {}
            for node in bodies:
                # BL-3: the alias attribution is FLOW-SENSITIVE.
                # The old two-pass form built one alias map for
                # the whole body (last writer wins, in walk
                # order), so a local reused for two fields -
                # CacheCtrl's `a = s.pending_ack_l1d` ... `a =
                # s.pending_ack_pl2` - attributed EVERY access
                # to the last field, and the first field fell
                # to the default-int pass (Optional[int] where
                # bodies read a.tag). Walk each body in source
                # order, attributing each access to the binding
                # in force at that point; any other binding of
                # the name clears it.
                alias = {}

                def note(n):
                    base = n.value
                    fname = None
                    if isinstance(base, ast.Attribute) \
                            and is_s_attr(base):
                        fname = base.attr
                    elif isinstance(base, ast.Name) \
                            and base.id in alias:
                        fname = alias[base.id]
                    if fname:
                        accesses.setdefault(fname, set()).add(n.attr)

                def visit(n):
                    if isinstance(n, ast.Attribute):
                        note(n)
                    if isinstance(n, ast.Assign):
                        for ch in ast.iter_child_nodes(n):
                            visit(ch)
                        if len(n.targets) == 1 \
                                and isinstance(n.targets[0], ast.Name):
                            if isinstance(n.value, ast.Attribute) \
                                    and is_s_attr(n.value):
                                alias[n.targets[0].id] = n.value.attr
                            else:
                                alias.pop(n.targets[0].id, None)
                        return
                    if isinstance(n, (ast.AnnAssign, ast.AugAssign)) \
                            and isinstance(n.target, ast.Name):
                        for ch in ast.iter_child_nodes(n):
                            visit(ch)
                        alias.pop(n.target.id, None)
                        return
                    if isinstance(n, ast.For) \
                            and isinstance(n.target, ast.Name):
                        visit(n.iter)
                        alias.pop(n.target.id, None)
                        for st in n.body + n.orelse:
                            visit(st)
                        return
                    for ch in ast.iter_child_nodes(n):
                        visit(ch)

                visit(node)
            for fname, attrs in accesses.items():
                cur = plan.field_types.get(fname, UNKNOWN)
                if cur not in (UNKNOWN, NONE_T) and not (
                        cur[0] == "optional" and cur[1] in
                        (UNKNOWN, INT, BOOL, STR, FLOAT)):
                    continue
                if not attrs:
                    continue
                cands = [dc for dc in self.tr.dataclasses.values()
                         if attrs <= {f for f, _, _ in dc.fields}]
                if cands:
                    best = min(cands, key=lambda dc: len(dc.fields))
                    new = ("dataclass", best.name)
                    if cur == NONE_T or cur[0] == "optional":
                        new = ("optional", new)
                    if new != cur:
                        plan.field_types[fname] = new
                        changed = True
        return changed

    def _arg_use_pass(self):
        """Type an UNKNOWN argument from where its value lands: a
        direct assignment into a typed field (or return position),
        or an append / insert / extend into a typed list field
        (REM-2, mechanism B: MMU's mmu_pl2_resp / mmu_pl2_ad_resp
        params are evidenced only by the append of the param
        into _pending_pl2_resps / _pending_ad_resps, List fields
        whose element types are declared; the harvest read the
        append as field evidence in the other direction only,
        so the params fell to the default-int pass). Append
        evidence ranks below call evidence and the assignment
        landing: this pass runs after both and fills only slots
        still UNKNOWN; a slot the other evidence determined is
        never re-typed here, and _check_append_evidence -
        not this pass - judges a disagreement."""
        changed = False
        for plan, table, key, node in self._all_callables():
            if plan is None:
                continue
            dc_style = True
            args, ret = self._sig(table, key, node)
            names = self._arg_names(node, dc_style)
            landings = None
            for i, an in enumerate(names):
                if i >= len(args) or args[i] != UNKNOWN:
                    continue
                found = None
                for n in ast.walk(node):
                    if isinstance(n, (ast.Assign, ast.AugAssign)):
                        vals = [n.value]
                        tgts = n.targets if isinstance(n, ast.Assign) \
                            else [n.target]
                        if any(isinstance(v, ast.Name) and v.id == an
                               for v in vals):
                            for t in tgts:
                                if is_s_attr(t):
                                    found = plan.field_types.get(
                                        t.attr, UNKNOWN)
                                elif isinstance(t, ast.Subscript) \
                                        and is_s_attr(t.value):
                                    ft = plan.field_types.get(
                                        t.value.attr, UNKNOWN)
                                    if ft[0] == "list":
                                        found = ft[1]
                            if found and found != UNKNOWN:
                                break
                    elif isinstance(n, ast.Return) \
                            and isinstance(n.value, ast.Name) \
                            and n.value.id == an and ret != UNKNOWN \
                            and ret != NONE_T:
                        found = ret
                        break
                if found and found not in (UNKNOWN, NONE_T):
                    if found[0] == "optional":
                        found = found[1]
                    args[i] = found
                    changed = True
                    continue
                afound = None
                if landings is None:
                    landings = self._append_landings(plan, node)
                for _fname, lt in landings.get(an, []):
                    afound = lt if afound is None \
                        else self._merge_arg(afound, lt)
                if afound is not None \
                        and afound not in (UNKNOWN, NONE_T) \
                        and type_complete(afound):
                    # No Optional strip (the assignment arm's
                    # strip is its own): a List[Optional[X]]
                    # field's element IS Optional[X], and the
                    # appended value carries it.
                    args[i] = afound
                    changed = True
        return changed

    def _append_landings(self, plan, node):
        """{parameter name: [(field name, landing type)]} for
        every site where a bare parameter lands in a typed
        list field of the component: s.<field>.append(p),
        s.<field>.insert(i, p), s.<field>.extend(p), and the
        subscripted-base forms (s.<field>[i].append(p) lands
        one element level deeper per subscript). The landing
        type is the field's element type at that depth - for
        extend, the list of it, since the parameter itself is
        the sequence. Sites whose field type is not a list of
        the needed depth, or whose element type is
        unresolved, are not evidence and are skipped. One
        walk of the body serves every parameter (the
        consumers are _arg_use_pass and
        _check_append_evidence)."""
        out = {}
        for n in ast.walk(node):
            if not isinstance(n, ast.Call):
                continue
            f = n.func
            if not isinstance(f, ast.Attribute):
                continue
            val = None
            wrap = False
            if f.attr == "append" and len(n.args) == 1:
                val = n.args[0]
            elif f.attr == "insert" and len(n.args) == 2:
                val = n.args[1]
            elif f.attr == "extend" and len(n.args) == 1:
                val = n.args[0]
                wrap = True
            else:
                continue
            if not isinstance(val, ast.Name):
                continue
            base = f.value
            depth = 0
            while isinstance(base, ast.Subscript):
                depth += 1
                base = base.value
            if not is_s_attr(base):
                continue
            t = plan.field_types.get(base.attr, UNKNOWN)
            for _ in range(depth + 1):
                if t[0] != "list":
                    t = UNKNOWN
                    break
                t = t[1]
            if t == UNKNOWN:
                continue
            out.setdefault(val.id, []).append(
                (base.attr, ("list", t) if wrap else t))
        return out

    def _check_append_evidence(self):
        """REM-2 (mechanism B): the disagreement rule for
        append evidence, checked once after every pass has
        run, like _check_lambda_sigs. Append evidence fills a
        parameter no other evidence determined (see
        _arg_use_pass); when call evidence HAS determined the
        parameter and the declared element type of a field
        the body appends it into does not unify with that
        type, the two sources disagree and neither may be
        silently preferred: the emitted append would not
        typecheck under either pick alone. Name it as a
        problem - the callable, the parameter, both types,
        and the field. Duck-typed parameters are
        _check_duck_sigs' jurisdiction and are skipped here,
        as are incomplete types on either side."""
        for plan, table, key, node in self._all_callables():
            if plan is None:
                continue
            sig = table.get(key)
            if sig is None:
                continue
            args = sig[0]
            names = self._arg_names(node, True)
            landings = self._append_landings(plan, node)
            for i, an in enumerate(names):
                if i >= len(args):
                    break
                pt = args[i]
                if not type_complete(pt) or _has_duck(pt):
                    continue
                for fname, lt in landings.get(an, []):
                    if not type_complete(lt) or _has_duck(lt):
                        continue
                    if unify(pt, lt) == UNKNOWN:
                        self.tr.diags.add(
                            ERROR, plan.info, node, str(key),
                            f"parameter {an!r} of {key} is typed "
                            f"{type_name(pt)} by its call "
                            f"evidence, but the body appends it "
                            f"into field {fname!r}, whose "
                            f"declared element type is "
                            f"{type_name(lt)}: the two evidence "
                            f"sources disagree, and neither can "
                            f"be silently preferred - the "
                            f"emitted append would not "
                            f"typecheck. Align the field's "
                            f"element type, the parameter's "
                            f"uses, or its call sites.")

    # -- REM-3 (mechanism K): declared-field landing evidence ----

    def _landing_callee(self, plan, call):
        """(plan, sig table, key, node) of a call's
        translator-known target, or None: a construct-local
        helper by bare name or s.<name> (helper aliases
        included), one of the component's own interface
        methods, or a subcomponent's interface method - the
        shapes _call_type records call evidence into. The
        landing walk needs the target's IDENTITY (to inherit
        its landing evidence), where _forward_callee_sig
        returns only types and does not cover bare names."""
        f = call.func
        if isinstance(f, ast.Name):
            if f.id in plan.info.closures:
                return (plan, plan.helper_sigs, f.id,
                        plan.info.closures[f.id])
            return None
        if isinstance(f, ast.Attribute) and is_s_attr(f):
            a = f.attr
            hn = plan.info.helper_aliases.get(a, a)
            if hn in plan.info.closures:
                return (plan, plan.helper_sigs, hn,
                        plan.info.closures[hn])
            if a in plan.info.interfaces:
                mnode = _ref_node(plan.info,
                                  plan.info.interfaces[a][0])
                if mnode is not None:
                    return (plan, plan.method_sigs, a, mnode)
            return None
        if isinstance(f, ast.Attribute) \
                and isinstance(f.value, ast.Attribute) \
                and is_s_attr(f.value):
            sub = plan.sub_plans.get(f.value.attr)
            if sub is not None and f.attr in sub.info.interfaces:
                mnode = _ref_node(sub.info,
                                  sub.info.interfaces[f.attr][0])
                if mnode is not None:
                    return (sub, sub.method_sigs, f.attr, mnode)
        return None

    def _landing_declared(self, plan, locals_, tgt):
        """(label, declared type) a store target carries, or
        None: a component field (its plan type), an element of
        a component list field, a dataclass field reached
        through a local or subscripted base (the dataclass
        registry's DECLARED field type - the table
        _refine_dc_field unifies writes into is evidence, not
        declaration), or an element of a list-typed base (the
        parameter becomes the element)."""
        if is_s_attr(tgt):
            t = plan.field_types.get(tgt.attr, UNKNOWN)
            if t != UNKNOWN:
                return (f"s.{tgt.attr}", t)
            return None
        if isinstance(tgt, ast.Subscript) and is_s_attr(tgt.value):
            t = plan.field_types.get(tgt.value.attr, UNKNOWN)
            if t[0] == "list":
                return (f"s.{tgt.value.attr}[]", t[1])
            return None
        if isinstance(tgt, ast.Attribute):
            bt = self.expr_type(tgt.value, plan, locals_)
            if bt[0] == "optional":
                bt = bt[1]
            if bt[0] == "dataclass":
                dc = self.tr.dataclasses.get(bt[1])
                if dc is not None:
                    for fn_, ft, _ in dc.fields:
                        if fn_ == tgt.attr:
                            if ft != UNKNOWN:
                                return (f"{bt[1]}.{tgt.attr}", ft)
                            return None
            return None
        if isinstance(tgt, ast.Subscript):
            bt = self.expr_type(tgt.value, plan, locals_)
            if bt[0] == "optional":
                bt = bt[1]
            if bt[0] == "list":
                return ("element", bt[1])
        return None

    def _landing_assign(self, targets, value, plan, locals_,
                        alias, direct):
        """One assignment's bookkeeping for _landing_walk: a
        bare parameter (or an alias bound straight from it and
        not rebound since) stored into a declared field is
        landing evidence; Name targets rebind the walk's
        locals and alias map, mirroring process_body's source
        order so a rebound parameter stops aliasing itself."""
        vt = None
        for tgt in targets:
            if isinstance(tgt, ast.Name):
                if vt is None:
                    vt = self.expr_type(value, plan, locals_)
                cur = locals_.get(tgt.id, UNKNOWN)
                locals_[tgt.id] = self._unify_into(cur, vt)
                if isinstance(value, ast.Name) \
                        and value.id in alias:
                    alias[tgt.id] = alias[value.id]
                else:
                    alias.pop(tgt.id, None)
                continue
            if isinstance(tgt, ast.Tuple) \
                    and isinstance(value, ast.Tuple) \
                    and len(tgt.elts) == len(value.elts):
                for et, ev in zip(tgt.elts, value.elts):
                    self._landing_assign([et], ev, plan, locals_,
                                         alias, direct)
                continue
            if isinstance(value, ast.Name) and value.id in alias:
                got = self._landing_declared(plan, locals_, tgt)
                if got is not None:
                    label, ty = got
                    direct.setdefault(alias[value.id],
                                      {})[label] = ty

    def _landing_walk(self, plan, table, key, node):
        """(direct, edges) for one callable body. direct maps
        a parameter name to {label: declared type} for every
        site where the bare parameter - or an alias bound
        straight from it - is stored into a field with a
        declared type. edges maps a parameter name to the set
        of (id(table), key, slot) it is passed bare to, for
        the forwarding arm of _field_landing_pass. The walk is
        source-ordered (an alias survives only until its name
        is rebound) and does not descend into nested defs -
        each closure is its own callable in _all_callables.
        Lambda callables carry an expression body, not a
        statement list: they have no stores to land."""
        if not isinstance(node, ast.FunctionDef):
            return {}, {}
        args, _ = self._sig(table, key, node)
        names = self._arg_names(node, True)
        locals_ = {}
        if node.args.args and node.args.args[0].arg in ("s", "self"):
            locals_[node.args.args[0].arg] = ("component",
                                              plan.key)
        for i, an in enumerate(names):
            locals_[an] = args[i] if i < len(args) else UNKNOWN
        alias = {an: an for an in names}
        direct = {}
        edges = {}

        def note_call(call):
            callee = self._landing_callee(plan, call)
            if callee is None:
                return
            cplan, ctable, ckey, cnode = callee
            self._sig(ctable, ckey, cnode)
            cnames = self._arg_names(cnode, True)
            pairs = []
            for j, a in enumerate(call.args):
                if j < len(cnames):
                    pairs.append((a, j))
            for kw in call.keywords:
                if kw.arg in cnames:
                    pairs.append((kw.value, cnames.index(kw.arg)))
            for anode, j in pairs:
                if isinstance(anode, ast.Name) \
                        and anode.id in alias:
                    edges.setdefault(alias[anode.id], set()).add(
                        (id(ctable), ckey, j))

        def visit(n):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef,
                              ast.Lambda)):
                return
            if isinstance(n, ast.Call):
                note_call(n)
            if isinstance(n, ast.Assign):
                for ch in ast.iter_child_nodes(n):
                    visit(ch)
                self._landing_assign(n.targets, n.value, plan,
                                     locals_, alias, direct)
                return
            if isinstance(n, ast.AnnAssign) and n.value is not None:
                for ch in ast.iter_child_nodes(n):
                    visit(ch)
                self._landing_assign([n.target], n.value, plan,
                                     locals_, alias, direct)
                return
            for ch in ast.iter_child_nodes(n):
                visit(ch)

        for stmt in node.body:
            visit(stmt)
        return direct, edges

    @staticmethod
    def _landing_worthy(T):
        """A declared type counts as landing evidence only
        when it is a concrete, fully determined shape. A
        field whose only store seen so far is a None constant
        carries NONE_T at the pass's point in the sequence
        (MMU's _pending_dreq, construct-assigned None and
        refined to Optional[TranslateReq] only by later
        rounds): NONE_T declares nothing - the field's own
        type is still being inferred, and _arg_use_pass's
        assignment arm reads it once it has settled, exactly
        as at baseline. A duck-carrying or incomplete
        declared type is likewise still evidence, not a
        declaration."""
        Tv = T[1] if T[0] == "optional" else T
        return Tv not in (UNKNOWN, NONE_T) \
            and not _has_duck(Tv) and type_complete(Tv)

    @staticmethod
    def _landing_resolve(cur, Tv):
        """The slot type after a single declared landing type
        Tv is applied, or None when the landing leaves the
        slot standing: an undetermined slot takes Tv; a duck
        whose members include Tv's shape resolves to Tv (the
        declared type outranks the merge); a slot already
        carrying Tv, or any other concrete type, stands."""
        if cur in (UNKNOWN, NONE_T):
            return Tv
        if cur == ("optional", UNKNOWN):
            return ("optional", Tv)
        names = Inference._duck_names(cur)
        if names is not None:
            tn = Inference._duck_names(Tv)
            if tn is not None and tn <= names:
                if cur[0] == "optional":
                    return ("optional", Tv)
                return Tv
            return None
        return None

    @staticmethod
    def _landing_conflict(cur, Tv):
        """True when a slot's standing type is a concrete
        dataclass shape the landing type Tv disagrees with:
        call evidence and the declared field name different
        shapes for one value."""
        if cur[0] == "optional":
            cur = cur[1]
        if Tv[0] == "optional":
            Tv = Tv[1]
        return cur[0] == "dataclass" and Tv[0] == "dataclass" \
            and cur != Tv

    def _field_landing_pass(self):
        """REM-3 (mechanism K): resolve a parameter from the
        declared types of the fields its value is stored
        into.

        A parameter evidenced only by the attributes its body
        reads (Scoreboard's phys_reg closures read
        .flat_index and nothing else) otherwise falls to the
        structural pass's smallest-covering guess, and the
        guess - not the model - picks the shape every
        connected signature then carries: SBSetProducerReq
        was guessed where the value is in fact stored into
        SBSetSquashReq.phys_reg and SBSetReq.phys_reg, both
        declared PhysRegId, and the wrong guess poisoned the
        element method signatures, the _cal_ dispatchers and
        the eng_ wrapper constructions of Scoreboard's
        engine (its first build error was exactly the store:
        'SBSetProducerReq' does not match expected type
        'PhysRegId'). A declared field type is the model's
        own statement of what the stored value is, so it
        outranks access-only evidence and the duck merge
        alike. The precedence, stated once:

          declared stored-field type > duck merge >
          structural representative.

        A concrete call-evidenced type is NOT displaced: when
        it disagrees with the landing, neither side can be
        silently preferred (the emitted store would not
        typecheck under either pick), so the pair is recorded
        for _check_field_landings as a named problem - the
        _check_append_evidence rule, one evidence source
        over. The resolution flows one way only: the declared
        field type resolves the parameter; the parameter's
        evidence never re-types the field (stored shapes
        never absorb duck evidence - _field_write's standing
        rule, kept).

        Evidence flows along forwarding edges (a parameter
        passed bare to a translator-known callee inherits the
        callee's landing evidence - _setReg_method's phys_reg
        lands through _wb_place), so connected signatures
        resolve together. Two declared fields evidencing one
        parameter with different types are likewise a
        conflict, never a silent pick."""
        calls = [(plan, table, key, node)
                 for (plan, table, key, node)
                 in self._all_callables()
                 if plan is not None]
        direct = {}
        edges = {}
        for plan, table, key, node in calls:
            args, _ = self._sig(table, key, node)
            names = self._arg_names(node, True)
            d, e = self._landing_walk(plan, table, key, node)
            for i, an in enumerate(names):
                if i >= len(args):
                    break
                nid = (id(table), key, i)
                if an in d:
                    keep = {label: ty for label, ty
                            in d[an].items()
                            if self._landing_worthy(ty)}
                    if keep:
                        direct.setdefault(nid, {}).update(keep)
                if an in e:
                    edges.setdefault(nid, set()).update(e[an])
        ev = {nid: dict(labels) for nid, labels in direct.items()}
        moved = True
        while moved:
            moved = False
            for nid, targets in edges.items():
                cur = ev.setdefault(nid, {})
                for t in targets:
                    for label, ty in ev.get(t, {}).items():
                        if label not in cur:
                            cur[label] = ty
                            moved = True
        self._landing_conflicts = {}
        changed = False
        for plan, table, key, node in calls:
            args, _ = self._sig(table, key, node)
            names = self._arg_names(node, True)
            for i, an in enumerate(names):
                if i >= len(args):
                    break
                nid = (id(table), key, i)
                labels = ev.get(nid)
                if not labels:
                    continue
                # Distinctness is judged on the stored VALUE's
                # type: one Optional layer is a property of the
                # field, not of the value (PL2CacheCL's
                # _resolve_fill k lands in an int field and an
                # Optional[int] field - one shape, not a
                # disagreement).
                types = {ty[1] if ty[0] == "optional" else ty
                         for ty in labels.values()}
                if len(types) > 1:
                    self._landing_conflicts[nid] = (
                        plan, key, node, an, labels, None)
                    continue
                Tv = next(iter(types))
                cur = args[i]
                new = self._landing_resolve(cur, Tv)
                if new is not None:
                    if new != cur:
                        args[i] = new
                        changed = True
                        self.changed = True
                elif self._landing_conflict(cur, Tv):
                    self._landing_conflicts[nid] = (
                        plan, key, node, an, labels, cur)
        return changed

    def _check_field_landings(self):
        """REM-3 (mechanism K): the disagreement rules for
        declared-field landing evidence, checked once after
        every pass has run, like _check_append_evidence. Two
        declared fields evidencing one parameter with
        different types, or a concrete call-evidenced type
        the body's own store into a declared field
        contradicts, are named problems - never silent picks:
        the emitted store would not typecheck under either
        side alone."""
        for (plan, key, node, an, labels, cur) in \
                getattr(self, "_landing_conflicts",
                        {}).values():
            if cur is None:
                detail = "; ".join(
                    f"{label} is declared {type_name(ty)}"
                    for label, ty in sorted(labels.items()))
                self.tr.diags.add(
                    ERROR, plan.info, node, str(key),
                    f"parameter {an!r} of {key} is stored into "
                    f"fields whose declared types disagree: "
                    f"{detail} - a stored value must have one "
                    f"concrete shape. Align the fields' "
                    f"declared types or the parameter's uses.")
            else:
                label, T = next(iter(labels.items()))
                self.tr.diags.add(
                    ERROR, plan.info, node, str(key),
                    f"parameter {an!r} of {key} is typed "
                    f"{type_name(cur)} by its call evidence, "
                    f"but the body stores it into {label}, "
                    f"whose declared type is {type_name(T)}: "
                    f"the two evidence sources disagree, and "
                    f"neither can be silently preferred - the "
                    f"emitted store would not typecheck. Align "
                    f"the field's declared type, the "
                    f"parameter's uses, or its call sites.")

    # -- REM-6 (mechanism G): tuple-return Optional elements --

    def _rem6_candidates(self):
        """id(node) -> record for every callable the mechanism-G
        conversion may re-represent: construct-local helpers
        that are not bound to an interface (an interface
        method's return crosses the export ABI, which owns its
        shape), module helpers, and dataclass methods. The
        record carries the signature table the Emitter reads,
        so converting a member rewrites exactly the signature
        the engine is emitted from."""
        out = {}
        for plan in self.tr.plans.values():
            bound = set()
            for ifc, (mref, rref, _) in plan.info.interfaces.items():
                for ref in (mref, rref):
                    if ref and ref[0] == "fn":
                        bound.add(ref[1])
            for name, node in plan.info.closures.items():
                if name in bound:
                    continue
                out[id(node)] = {
                    "plan": plan, "table": plan.helper_sigs,
                    "key": name, "node": node, "info": plan.info,
                    "dc_name": None,
                    "label": f"helper {name} of {plan.key}"}
        for key, rec in self.tr.module_helpers.items():
            if "extern" in rec or "python_only" in rec:
                continue  # S-C: declared forms are not
                # conversion candidates (no body semantics).
            out[id(rec["node"])] = {
                "plan": None, "table": self.tr.module_sigs,
                "key": key, "node": rec["node"],
                "info": rec["info"], "dc_name": None,
                "label": f"module helper {key[0]}.{key[1]}"}
        for dcname, dc in self.tr.dataclasses.items():
            for mname, node in dc.methods.items():
                out[id(node)] = {
                    "plan": None,
                    "table": self.dc_sigs.setdefault(dcname, {}),
                    "key": mname, "node": node, "info": dc,
                    "dc_name": dcname,
                    "label": f"method {dcname}.{mname}"}
        return out

    def _rem6_bodies(self):
        """Every body the conversion's call-site scan reads,
        as (plan, dc_name, home_rec, stmts, owner_id,
        owner_node): plan closures and blocks and the
        construct statement list, module helpers' bodies, and
        dataclass methods. owner_id is the id() of the
        FunctionDef the statements belong to (None for blocks
        and the construct list, which are never conversion
        members)."""
        out = []
        for plan in self.tr.plans.values():
            for name, node in plan.info.closures.items():
                out.append((plan, None, None, node.body,
                            id(node), node))
            for name, (kind, node) in plan.info.blocks.items():
                out.append((plan, None, None, node.body,
                            None, node))
            out.append((plan, None, None,
                        plan.info.construct_stmts, None, None))
        for key, rec in self.tr.module_helpers.items():
            if "extern" in rec or "python_only" in rec:
                continue  # S-C: declared forms carry no
                # convertible body.
            out.append((None, None, rec, rec["node"].body,
                        id(rec["node"]), rec["node"]))
        for dcname, dc in self.tr.dataclasses.items():
            for mname, node in dc.methods.items():
                out.append((None, dcname, None, node.body,
                            id(node), node))
        return out

    @staticmethod
    def _rem6_shallow(stmts):
        """All nodes of a statement list without descending
        into a nested scope (FunctionDef / Lambda / ClassDef):
        a nested function's interior is its own body, scanned
        on its own row when it is a registered callable."""
        out = []
        stack = list(stmts)
        while stack:
            n = stack.pop()
            out.append(n)
            if isinstance(n, (ast.FunctionDef,
                              ast.AsyncFunctionDef, ast.Lambda,
                              ast.ClassDef)):
                continue
            stack.extend(ast.iter_child_nodes(n))
        return out

    @staticmethod
    def _rem6_parents(nodes):
        parents = {}
        for n in nodes:
            for ch in ast.iter_child_nodes(n):
                parents[id(ch)] = n
        return parents

    @staticmethod
    def _rem6_own_returns(node):
        """The Return statements of a function body, nested
        scopes excluded (their returns are their own)."""
        out = []
        stack = list(node.body)
        while stack:
            n = stack.pop()
            if isinstance(n, (ast.FunctionDef,
                              ast.AsyncFunctionDef, ast.Lambda,
                              ast.ClassDef)):
                continue
            if isinstance(n, ast.Return):
                out.append(n)
            stack.extend(ast.iter_child_nodes(n))
        return out

    def _rem6_resolve(self, plan, call):
        """id() of the registered callable a call resolves to
        (a construct-local helper by bare name or s.<name>, or
        a module helper of the body's home module), else None.
        The caller sets _cur_home / _cur_dc for the body being
        scanned, as the fixpoint does."""
        f = call.func
        if isinstance(f, ast.Name):
            if plan is not None and f.id in plan.info.closures:
                return id(plan.info.closures[f.id])
            key = self._module_helper_key(f.id, plan)
            if key is not None:
                return id(self.tr.module_helpers[key]["node"])
            return None
        if isinstance(f, ast.Attribute) and is_s_attr(f) \
                and plan is not None:
            hn = plan.info.helper_aliases.get(f.attr, f.attr)
            if hn in plan.info.closures:
                return id(plan.info.closures[hn])
        return None

    def _rem6_locals(self, plan, node, table, key, dc_name=None):
        """The body's final local types, derived exactly as
        process_body derives them (same seeding, same
        statement walk) with the returns discarded: the
        mechanism-G checks read expression types in the same
        environment the harvest used."""
        prev_dc = self._cur_dc
        self._cur_dc = dc_name
        try:
            offset = 1 if node.args.args \
                and node.args.args[0].arg in ("s", "self") \
                and (dc_name is not None or plan is not None) \
                else 0
            sig = self._sig(table, key, node)
            locals_ = {}
            if dc_name is not None:
                locals_["self"] = ("dataclass", dc_name)
            elif offset and plan is not None:
                locals_[node.args.args[0].arg] = \
                    ("component", plan.key)
            argnames = [a.arg for a in node.args.args[offset:]] \
                + [a.arg for a in node.args.kwonlyargs]
            for i, an in enumerate(argnames):
                locals_[an] = sig[0][i] if i < len(sig[0]) \
                    else UNKNOWN
            seed = {an: locals_[an] for an in argnames
                    if an in locals_}
            returns = []
            prov = {}
            for it in range(3):
                if it:
                    for an, t in seed.items():
                        locals_[an] = t
                    prov = {}
                for stmt in node.body:
                    self._process_stmt(stmt, plan, locals_,
                                       returns, dc_name, prov)
            return locals_
        finally:
            self._cur_dc = prev_dc

    @staticmethod
    def _rem6_sentinel_shape(t):
        """True when every Optional position of a tuple type
        can carry a sentinel: the position's de-Optional'd
        type is zero-safe (a scalar or a tuple of scalars)."""
        if t[0] == "optional":
            return _zero_safe(_deopt_type(t)) \
                and Inference._rem6_sentinel_shape(t[1])
        if t[0] == "tuple":
            return all(Inference._rem6_sentinel_shape(e)
                       for e in t[1])
        return True

    def _rem6_elem_ok(self, expr, t, plan, locals_):
        """One return element against its position type: at
        an Optional position the element is the literal None
        (rewritten to the sentinel at emission) or an
        expression whose type is already the de-Optional'd
        type with no Optional anywhere; at a tuple position
        whose interior carries Optionals the element is a
        tuple literal checked elementwise; anywhere else the
        element passes through untouched."""
        if t[0] == "optional":
            if isinstance(expr, ast.Constant) \
                    and expr.value is None:
                return True
            try:
                et = self.expr_type(expr, plan, locals_)
            except Exception:
                return False
            return et != UNKNOWN \
                and not _contains_optional(et) \
                and unify(et, _deopt_type(t)) == _deopt_type(t)
        if t[0] == "tuple" and _deopt_type(t) != t:
            if not isinstance(expr, ast.Tuple) \
                    or len(expr.elts) != len(t[1]):
                return False
            return all(self._rem6_elem_ok(e, st, plan, locals_)
                       for e, st in zip(expr.elts, t[1]))
        return True

    def _rem6_returns_ok(self, rec, ret, locals_, conv):
        """A candidate's own returns admit the conversion:
        every return is a tuple literal of the return type's
        arity whose Optional positions check out, or a
        forwarding call to an already-converted member with
        the same de-Optional'd return (the wrapper shape -
        its body needs no rewriting, the callee's new type
        flows through). At least one tuple-literal return
        makes it a producer; a member whose returns are all
        forwarding calls is a wrapper."""
        rets = self._rem6_own_returns(rec["node"])
        if not rets:
            return False
        for r in rets:
            v = r.value
            if v is None:
                return False
            if isinstance(v, ast.Tuple) \
                    and len(v.elts) == len(ret[1]):
                if not all(self._rem6_elem_ok(e, t, rec["plan"],
                                              locals_)
                           for e, t in zip(v.elts, ret[1])):
                    return False
            elif isinstance(v, ast.Call):
                tgt = self._rem6_resolve(rec["plan"], v)
                if tgt is None or tgt not in conv:
                    return False
                if conv[tgt][1] != _deopt_type(ret):
                    return False
            else:
                return False
        return True

    @staticmethod
    def _rem6_bind_pattern(pat, t, tracked):
        """Bind an unpack pattern's names to their position
        types, recording the names whose position type
        carries an Optional. False when the pattern cannot
        match the type (a starred target, an arity mismatch,
        a pattern against a non-tuple)."""
        if isinstance(pat, ast.Name):
            if _contains_optional(t):
                tracked[pat.id] = t
            return True
        if isinstance(pat, (ast.Tuple, ast.List)):
            if t[0] == "optional":
                # Unpacking an Optional[Tuple[...]] value
                # descends into the tuple: the pattern's
                # names bind at the tuple's own positions
                # (the model's discriminant branch is what
                # makes the value non-None there).
                t = t[1]
            if t[0] != "tuple" or len(pat.elts) != len(t[1]):
                return False
            return all(Inference._rem6_bind_pattern(e, st,
                                                    tracked)
                       for e, st in zip(pat.elts, t[1]))
        return False

    def _rem6_target_type(self, plan, locals_, tgt):
        """The type a store target carries, declared evidence
        first (the REM-3 landing resolver), the expression
        typer as fallback; UNKNOWN when neither knows."""
        if plan is not None:
            got = self._landing_declared(plan, locals_, tgt)
            if got is not None:
                return got[1]
        try:
            return self.expr_type(tgt, plan, locals_)
        except Exception:
            return UNKNOWN

    def _rem6_observe_tracked(self, plan, dc_name, stmts,
                              tracked, locals_, depth, visiting,
                              allowed):
        """The observability check: the tracked names (the
        names an unpack binds at Optional-carrying positions,
        the names derived from them by alias, repack and
        further unpacks, or one callee parameter at a call
        boundary - the question is the same in each seat: can
        any use tell None from the sentinel?) must never be
        USED in a way that can tell the two apart - no None
        comparison or identity test, no truthiness, no store
        into an Optional-typed slot, no call argument whose
        parameter observes it, no formatting, no return
        onward, no capture by a nested function. Plain value
        uses (arithmetic, attribute access, stores into
        slots typed with the de-Optional'd type) are the
        model's own discriminant-guarded flows: at baseline
        such a use on None raises, so the model's control
        flow already excludes it. `allowed` holds the id()s
        of binding occurrences that are plumbing, not uses
        (the seeding unpacks' own targets). Returns None
        when the body is clean, else a sentence naming the
        use."""
        nodes = self._rem6_shallow(stmts)
        parents = self._rem6_parents(nodes)
        # Propagation: aliases, repacks and further unpacks
        # of tracked names bind new tracked names; the source
        # and target occurrences of those assignments are
        # plumbing, not uses.
        changed = True
        while changed:
            changed = False
            for node in nodes:
                if not isinstance(node, ast.Assign) \
                        or len(node.targets) != 1:
                    continue
                tgt, val = node.targets[0], node.value
                newt = {}
                # The value-side occurrences this assignment
                # moves as plumbing (an alias source, a repack
                # element feeding a name or pattern, a constant
                # subscript's base). Occurrences feeding an
                # attribute or subscript TARGET are stores,
                # not plumbing, and stay classified. Plumbing
                # is plumbing even when every name it binds is
                # already tracked - a body with several parse
                # sites re-derives the same names at each site,
                # and the later derivations bind nothing new.
                src_ok = set()

                def note(nm, t):
                    if nm not in tracked and nm not in newt:
                        newt[nm] = t

                if isinstance(val, ast.Name) \
                        and val.id in tracked:
                    vt = tracked[val.id]
                    if isinstance(tgt, ast.Name):
                        note(tgt.id, vt)
                        src_ok.add(id(val))
                    elif isinstance(tgt, (ast.Tuple, ast.List)):
                        tmp = {}
                        if not self._rem6_bind_pattern(
                                tgt, vt, tmp):
                            return ("a value derived from the "
                                    "result is unpacked into a "
                                    "pattern that does not match "
                                    "its tuple shape")
                        for k2, v2 in tmp.items():
                            note(k2, v2)
                        src_ok.add(id(val))
                elif isinstance(val, (ast.Tuple, ast.List)) \
                        and isinstance(tgt, ast.Name):
                    elts = []
                    hit = False
                    for e in val.elts:
                        if isinstance(e, ast.Name) \
                                and e.id in tracked:
                            elts.append(tracked[e.id])
                            hit = True
                            src_ok.add(id(e))
                        else:
                            elts.append(UNKNOWN)
                    if hit:
                        note(tgt.id, ("tuple", tuple(elts)))
                    else:
                        src_ok = set()
                elif isinstance(val, (ast.Tuple, ast.List)) \
                        and isinstance(tgt, (ast.Tuple,
                                              ast.List)) \
                        and len(val.elts) == len(tgt.elts):
                    for ve, te in zip(val.elts, tgt.elts):
                        if isinstance(ve, ast.Name) \
                                and ve.id in tracked:
                            vt = tracked[ve.id]
                            if isinstance(te, ast.Name):
                                note(te.id, vt)
                                src_ok.add(id(ve))
                            elif isinstance(te, (ast.Tuple,
                                                 ast.List)):
                                tmp = {}
                                if not self._rem6_bind_pattern(
                                        te, vt, tmp):
                                    return ("a value derived "
                                            "from the result is "
                                            "unpacked into a "
                                            "pattern that does "
                                            "not match its "
                                            "tuple shape")
                                for k2, v2 in tmp.items():
                                    note(k2, v2)
                                src_ok.add(id(ve))
                elif isinstance(val, ast.Subscript) \
                        and isinstance(val.value, ast.Name) \
                        and val.value.id in tracked \
                        and isinstance(val.slice, ast.Constant) \
                        and isinstance(val.slice.value, int):
                    vt = tracked[val.value.id]
                    if vt[0] == "tuple" \
                            and 0 <= val.slice.value < len(vt[1]):
                        et = vt[1][val.slice.value]
                        if isinstance(tgt, ast.Name):
                            note(tgt.id, et)
                            src_ok.add(id(val.value))
                        elif isinstance(tgt, (ast.Tuple,
                                              ast.List)):
                            tmp = {}
                            if not self._rem6_bind_pattern(
                                    tgt, et, tmp):
                                return ("a value derived "
                                        "from the result is "
                                        "unpacked into a "
                                        "pattern that does "
                                        "not match its "
                                        "tuple shape")
                            for k2, v2 in tmp.items():
                                note(k2, v2)
                            src_ok.add(id(val.value))
                if src_ok:
                    allowed |= src_ok
                    for n2 in ast.walk(tgt):
                        if isinstance(n2, ast.Name):
                            allowed.add(id(n2))
                if newt:
                    tracked.update(newt)
                    changed = True
        # A tracked name captured by a nested function is
        # beyond the scan.
        for n in nodes:
            if isinstance(n, (ast.FunctionDef,
                              ast.AsyncFunctionDef, ast.Lambda)):
                for sub in ast.walk(n):
                    if isinstance(sub, ast.Name) \
                            and sub.id in tracked \
                            and isinstance(sub.ctx, ast.Load):
                        return (f"{sub.id!r}, derived from the "
                                f"result, is captured by a "
                                f"nested function")
        for n in nodes:
            if not isinstance(n, ast.Name) \
                    or n.id not in tracked or id(n) in allowed:
                continue
            t = tracked[n.id]
            if isinstance(n.ctx, ast.Store):
                return (f"{n.id!r}, derived from the result, "
                        f"is rebound in the body")
            if not isinstance(n.ctx, ast.Load):
                continue
            # Climb expression parents to the construct that
            # consumes the value.
            cur = n
            container = None
            verdict = None
            while verdict is None:
                p = parents.get(id(cur))
                if p is None:
                    verdict = "ok"
                elif isinstance(p, ast.Compare):
                    verdict = (f"{n.id!r} is compared (a "
                               f"comparison can tell None "
                               f"from the sentinel value)")
                elif isinstance(p, ast.BoolOp):
                    verdict = (f"{n.id!r} is used as a boolean "
                               f"operand (None is falsy, the "
                               f"sentinel need not be)")
                elif isinstance(p, ast.UnaryOp):
                    if isinstance(p.op, ast.Not):
                        verdict = (f"{n.id!r} is negated (None "
                                   f"is falsy, the sentinel "
                                   f"need not be)")
                    else:
                        cur = p
                elif isinstance(p, (ast.BinOp, ast.Attribute)):
                    cur = p
                elif isinstance(p, ast.Subscript):
                    if p.value is cur:
                        cur = p
                    else:
                        verdict = (f"{n.id!r} is used as a "
                                   f"subscript index (None "
                                   f"raises, the sentinel "
                                   f"indexes)")
                elif isinstance(p, (ast.Tuple, ast.List,
                                    ast.Set)):
                    if container is None:
                        container = p
                    cur = p
                elif isinstance(p, ast.IfExp):
                    if p.test is cur:
                        verdict = (f"{n.id!r} is used as a "
                                   f"condition (None is falsy, "
                                   f"the sentinel need not be)")
                    else:
                        cur = p
                elif isinstance(p, ast.Call):
                    verdict = self._rem6_call_use(
                        plan, p, cur, n, t, container, depth,
                        visiting)
                elif isinstance(p, ast.keyword):
                    call = parents.get(id(p))
                    if isinstance(call, ast.Call):
                        verdict = self._rem6_call_use(
                            plan, call, cur, n, t, container,
                            depth, visiting)
                    else:
                        verdict = (f"{n.id!r} flows into a "
                                   f"call in a shape the scan "
                                   f"cannot type")
                elif isinstance(p, (ast.Assign, ast.AnnAssign)):
                    verdict = self._rem6_store_use(
                        plan, locals_, p, n, t, container)
                elif isinstance(p, ast.AugAssign):
                    verdict = "ok"
                elif isinstance(p, ast.Return):
                    verdict = (f"{n.id!r} is returned onward "
                               f"(its None case would reach "
                               f"another function's callers)")
                elif isinstance(p, ast.Expr):
                    verdict = "ok"
                elif isinstance(p, (ast.If, ast.While)):
                    verdict = (f"{n.id!r} is used as a "
                               f"condition (None is falsy, "
                               f"the sentinel need not be)")
                elif isinstance(p, ast.Assert):
                    verdict = (f"{n.id!r} is used in an "
                               f"assertion test")
                elif isinstance(p, (ast.JoinedStr,
                                    ast.FormattedValue)):
                    verdict = (f"{n.id!r} is formatted into "
                               f"a string (None and the "
                               f"sentinel render differently)")
                elif isinstance(p, ast.For):
                    verdict = (f"{n.id!r} is iterated (None "
                               f"raises, the sentinel tuple "
                               f"iterates)")
                elif isinstance(p, ast.comprehension):
                    verdict = (f"{n.id!r} is used in a "
                               f"comprehension")
                elif isinstance(p, (ast.Dict,)):
                    verdict = (f"{n.id!r} is stored into a "
                               f"dict (its None case stays "
                               f"readable there)")
                else:
                    verdict = (f"{n.id!r} is used in a shape "
                               f"the scan cannot clear "
                               f"({type(p).__name__})")
            if verdict != "ok":
                return verdict
        return None

    def _rem6_callee_rec(self, plan, call):
        """The callee record (plan / table / key / node /
        info / dc_name / dc_style) for the call shapes the
        observability scan can follow into: a construct-local
        helper by bare name or s.<name>, an interface method,
        a subcomponent's method, or a module helper. None
        when the target is not a scannable body."""
        f = call.func
        if isinstance(f, ast.Name) and plan is not None \
                and f.id in plan.info.closures:
            return {"plan": plan, "table": plan.helper_sigs,
                    "key": f.id,
                    "node": plan.info.closures[f.id],
                    "info": plan.info, "dc_name": None,
                    "dc_style": True}
        if isinstance(f, ast.Name):
            key = self._module_helper_key(f.id, plan)
            if key is not None:
                rec = self.tr.module_helpers[key]
                return {"plan": None,
                        "table": self.tr.module_sigs,
                        "key": key, "node": rec["node"],
                        "info": rec["info"], "dc_name": None,
                        "dc_style": False}
        if plan is not None:
            got = self._landing_callee(plan, call)
            if got is not None:
                tplan, table, key, node = got
                return {"plan": tplan, "table": table,
                        "key": key, "node": node,
                        "info": tplan.info, "dc_name": None,
                        "dc_style": True}
        return None

    def _rem6_param_at(self, rec, call, cur):
        """(parameter name, parameter type) of the call
        argument expression `cur` in the callee record, or
        (None, UNKNOWN) when the position cannot be paired
        with a parameter."""
        node = rec["node"]
        names = self._arg_names(node, rec["dc_style"])
        args = rec["table"].get(rec["key"], ([], NONE_T))[0]
        for i, a in enumerate(call.args):
            if a is cur:
                if i < len(names):
                    return names[i], args[i] \
                        if i < len(args) else UNKNOWN
                return None, UNKNOWN
        for kw in call.keywords:
            if kw.value is cur and kw.arg is not None \
                    and kw.arg in names:
                j = names.index(kw.arg)
                return kw.arg, args[j] if j < len(args) \
                    else UNKNOWN
        return None, UNKNOWN

    def _rem6_call_use(self, plan, call, cur, name_node, t,
                       container, depth, visiting):
        """A tracked name reaching a call argument. Cleared
        when the flow cannot observe the None case:
        - a dataclass construction: the argument lands in a
          field whose DECLARED type carries no Optional and
          matches the de-Optional'd type (the store rule at
          the field);
        - a known parameter typed exactly the de-Optional'd
          type with no Optional;
        - otherwise, when the callee's body is scannable,
          the same observability scan over the callee's own
          uses of that parameter - a parameter typed
          Optional only because this very flow fed it (the
          parse caller feeding a factory's int parameter
          through an Optional-typed local) is cleared by
          what the callee actually does with it. A recursive
          or unscannable flow is refused."""
        if container is not None:
            return (f"{name_node.id!r} is passed to a call "
                    f"inside a container literal")
        f = call.func
        if isinstance(f, ast.Name) \
                and f.id in self.tr.dataclasses:
            dc = self.tr.dataclasses[f.id]
            fields = {n: ty for n, ty, _ in dc.fields}
            fname = None
            fnames = [n for n, _, _ in dc.fields]
            for i, a in enumerate(call.args):
                if a is cur and i < len(fnames):
                    fname = fnames[i]
            for kw in call.keywords:
                if kw.value is cur:
                    fname = kw.arg
            if fname is None or fname not in fields:
                return (f"{name_node.id!r} is passed to a "
                        f"dataclass construction in a "
                        f"position the scan cannot pair with "
                        f"a field")
            decl = fields[fname]
            if decl == UNKNOWN or _contains_optional(decl) \
                    or unify(_deopt_type(t), decl) != decl:
                return (f"{name_node.id!r} is stored into "
                        f"field {fname!r} of {f.id}, declared "
                        f"{type_name(decl)} (an Optional or "
                        f"mismatched field keeps the None "
                        f"case observable)")
            return "ok"
        rec = self._rem6_callee_rec(plan, call)
        if rec is None:
            return (f"{name_node.id!r} is passed to a call "
                    f"whose signature the translator does not "
                    f"know")
        pname, pt = self._rem6_param_at(rec, call, cur)
        if pname is None:
            return (f"{name_node.id!r} is passed to a call "
                    f"in a position the scan cannot pair "
                    f"with a parameter")
        if pt != UNKNOWN and not _contains_optional(pt) \
                and unify(_deopt_type(t), pt) == pt:
            return "ok"
        if depth >= 6 \
                or (id(rec["node"]), pname) in visiting:
            return (f"{name_node.id!r} is passed to "
                    f"parameter {pname!r}, typed "
                    f"{type_name(pt)}, through a flow the "
                    f"scan cannot follow to its uses")
        prev_home, prev_dc = self._cur_home, self._cur_dc
        self._cur_home = rec["info"] \
            if rec["plan"] is None \
            and rec["dc_name"] is None else None
        self._cur_dc = rec["dc_name"]
        try:
            locals_ = self._rem6_locals(
                rec["plan"], rec["node"], rec["table"],
                rec["key"], rec["dc_name"])
            reason = self._rem6_observe_tracked(
                rec["plan"], rec["dc_name"], rec["node"].body,
                {pname: t}, locals_, depth + 1,
                visiting | {(id(rec["node"]), pname)}, set())
        finally:
            self._cur_home, self._cur_dc = prev_home, prev_dc
        if reason is not None:
            return (f"{name_node.id!r} is passed to "
                    f"parameter {pname!r} of a callee where "
                    f"{reason}")
        return "ok"

    def _rem6_store_use(self, plan, locals_, stmt, name_node,
                        t, container):
        """A tracked name reaching a store: the target's type
        must be known and must not carry an Optional at the
        stored position (a sentinel stored into an Optional
        slot stays distinguishable from the None it stands
        for at every later read)."""
        tgt = stmt.targets[0] if isinstance(stmt, ast.Assign) \
            else stmt.target
        tt = self._rem6_target_type(plan, locals_, tgt)
        if container is not None:
            # The value is an element of a container literal:
            # the position type is the container's element at
            # the same index when the target is tuple-typed.
            idx = None
            for i, e in enumerate(container.elts):
                if e is name_node:
                    idx = i
                    break
            if tt[0] == "tuple" and idx is not None \
                    and idx < len(tt[1]):
                tt = tt[1][idx]
            elif tt[0] == "list":
                tt = tt[1]
            else:
                return (f"{name_node.id!r} is stored inside "
                        f"a container whose type the scan "
                        f"cannot determine")
        if tt == UNKNOWN or _contains_optional(tt):
            return (f"{name_node.id!r} is stored into a slot "
                    f"typed {type_name(tt)} (an Optional or "
                    f"undetermined slot keeps the None case "
                    f"observable)")
        if unify(_deopt_type(t), tt) != tt:
            return (f"{name_node.id!r} is stored into a slot "
                    f"typed {type_name(tt)}, which its "
                    f"de-Optional'd type "
                    f"{type_name(_deopt_type(t))} does not "
                    f"match")
        return "ok"

    def _tuple_return_pass(self):
        """REM-6 (mechanism G): a helper whose return is a
        tuple with Optional elements - the parse-result shape
        (a discriminant plus payload elements that are None
        off their discriminant branch) - cannot be realized
        in Codon when its callers destructure the elements
        into plain names and consume them under the
        discriminant: Codon realizes tuple types invariantly
        and back-propagates the caller's expected type into
        the helper, so the Optional elements collide with
        the bare consumption. The model's own walk evidence
        (remainder census) is that de-Optional'd annotation
        plus sentinel returns suffice with NO caller edits:
        callers branch on the discriminant, so a payload
        element's None case is never observed - the sentinel
        (the element type's zero) flows only where the model
        would have raised on None. This pass performs that
        re-representation at the producing function only:
        the signature's return type is de-Optional'd along
        tuple positions, and the Rewriter rewrites the
        body's None elements to the sentinel (see
        Inference.tuple_conv). The conversion engages only
        where a call site destructures the result (the
        discriminated-result consumption shape); a member
        whose None case some caller CAN observe - a None
        comparison, a truthiness use, a store into an
        Optional slot - is a named PROBLEM, not a conversion,
        and a member nobody destructures is left exactly as
        it is."""
        prev_home, prev_dc = self._cur_home, self._cur_dc
        try:
            cands = self._rem6_candidates()
            shape = {}
            for nid, rec in cands.items():
                sig = rec["table"].get(rec["key"])
                if sig is None:
                    continue
                ret = sig[1]
                if ret[0] != "tuple" or len(ret[1]) < 2:
                    continue
                new = _deopt_type(ret)
                if new == ret or not type_complete(ret):
                    continue
                if not self._rem6_sentinel_shape(ret):
                    continue
                shape[nid] = (ret, new)
            if not shape:
                return
            conv = {}
            progress = True
            while progress:
                progress = False
                for nid, (ret, new) in shape.items():
                    if nid in conv:
                        continue
                    rec = cands[nid]
                    self._cur_home = rec["info"] \
                        if rec["plan"] is None \
                        and rec["dc_name"] is None else None
                    locals_ = self._rem6_locals(
                        rec["plan"], rec["node"], rec["table"],
                        rec["key"], rec["dc_name"])
                    if self._rem6_returns_ok(rec, ret, locals_,
                                             conv):
                        conv[nid] = (ret, new)
                        progress = True
            self._cur_home = prev_home
            if not conv:
                return
            # Groups: members joined by forwarding calls
            # convert or refuse together - a wrapper's call
            # sites are the producer's sites at one remove.
            root_of = {nid: nid for nid in conv}

            def find(x):
                while root_of[x] != x:
                    root_of[x] = root_of[root_of[x]]
                    x = root_of[x]
                return x

            for nid in conv:
                rec = cands[nid]
                self._cur_home = rec["info"] \
                    if rec["plan"] is None \
                    and rec["dc_name"] is None else None
                for r in self._rem6_own_returns(rec["node"]):
                    if isinstance(r.value, ast.Call):
                        tgt = self._rem6_resolve(rec["plan"],
                                                 r.value)
                        if tgt in conv:
                            a, b = find(nid), find(tgt)
                            if a != b:
                                root_of[a] = b
            self._cur_home = prev_home
            groups = {}
            for nid in conv:
                groups.setdefault(find(nid), []).append(nid)
            # Call sites of every member.
            bodies = self._rem6_bodies()
            sites = {nid: [] for nid in conv}
            body_unpacks = {}
            for bi, (plan, dc_name, home_rec, stmts, owner,
                     owner_node) in enumerate(bodies):
                self._cur_home = home_rec["info"] \
                    if home_rec is not None else None
                self._cur_dc = dc_name
                nodes = self._rem6_shallow(stmts)
                parents = self._rem6_parents(nodes)
                for n in nodes:
                    if not isinstance(n, ast.Call):
                        continue
                    tgt = self._rem6_resolve(plan, n)
                    if tgt is None or tgt not in conv:
                        continue
                    cur = n
                    stmt = None
                    while cur is not None:
                        if isinstance(cur, ast.stmt):
                            stmt = cur
                            break
                        cur = parents.get(id(cur))
                    if stmt is None:
                        kind = "other"
                    elif isinstance(stmt, ast.Return) \
                            and stmt.value is n:
                        kind = "forward"
                    elif isinstance(stmt, ast.Assign) \
                            and stmt.value is n \
                            and len(stmt.targets) == 1 \
                            and isinstance(stmt.targets[0],
                                           (ast.Tuple, ast.List)):
                        kind = "unpack"
                    else:
                        kind = "other"
                    sites[tgt].append((kind, bi, stmt, n))
                    if kind == "unpack":
                        body_unpacks.setdefault(bi, []).append(
                            (stmt, conv[tgt][0]))
            self._cur_home = prev_home
            self._cur_dc = prev_dc
            # The observability scan runs once per BODY over
            # the union of its destructuring sites: a body
            # with several parse-shaped call sites rebinds
            # the same names from each result (MMU's walker
            # destructures kind / a / b at five sites), so the
            # names' uses can only be judged together - each
            # result is sentinel-shaped after conversion, and
            # a use cleared for the union is cleared for every
            # member sited there. A body that fails refuses
            # every group sited in it.
            body_reason = {}

            def scan_body(bi):
                if bi in body_reason:
                    return body_reason[bi]
                plan, dc_name, home_rec, stmts, owner, \
                    owner_node = bodies[bi]
                self._cur_home = home_rec["info"] \
                    if home_rec is not None else None
                self._cur_dc = dc_name
                if owner_node is not None and owner is not None:
                    orec = cands.get(owner)
                    if orec is not None:
                        locals_ = self._rem6_locals(
                            orec["plan"], orec["node"],
                            orec["table"], orec["key"],
                            orec["dc_name"])
                    else:
                        locals_ = self._rem6_locals(
                            plan, owner_node, {}, None,
                            dc_name)
                elif owner_node is not None:
                    locals_ = self._rem6_locals(
                        plan, owner_node, {}, None, dc_name)
                else:
                    locals_ = {}
                    if plan is not None:
                        for pname, _ in plan.info.params:
                            t = self.tr._param_type(plan,
                                                    pname)
                            locals_[pname] = t \
                                if t != NONE_T else UNKNOWN
                tracked = {}
                allowed = set()
                reason = None
                for stmt, ret in body_unpacks.get(bi, []):
                    tmp = {}
                    if not self._rem6_bind_pattern(
                            stmt.targets[0], ret, tmp):
                        reason = ("the unpack pattern does "
                                  "not match the returned "
                                  "tuple's shape")
                        break
                    for k2, v2 in tmp.items():
                        if k2 in tracked \
                                and tracked[k2] != v2:
                            u = unify(tracked[k2], v2)
                            if u != UNKNOWN:
                                tracked[k2] = u
                        else:
                            tracked.setdefault(k2, v2)
                    for n2 in ast.walk(stmt.targets[0]):
                        if isinstance(n2, ast.Name):
                            allowed.add(id(n2))
                if reason is None and tracked:
                    reason = self._rem6_observe_tracked(
                        plan, dc_name, stmts, tracked,
                        locals_, 0, frozenset(), allowed)
                self._cur_home = prev_home
                self._cur_dc = prev_dc
                body_reason[bi] = reason
                return reason

            for root, members in groups.items():
                gsites = [s for m in members for s in sites[m]]
                unpacks = [s for s in gsites if s[0] == "unpack"]
                if not unpacks:
                    continue
                problem = None
                for kind, bi, stmt, call in gsites:
                    if kind == "other":
                        problem = ("a call site neither "
                                   "destructures the result nor "
                                   "forwards it inside the "
                                   "conversion, so the tuple "
                                   "reaches a consumer the "
                                   "sentinel form cannot serve")
                        break
                    if kind == "forward" \
                            and (bodies[bi][4] is None
                                 or bodies[bi][4] not in conv
                                 or find(bodies[bi][4]) != root):
                        problem = ("a call site returns the "
                                   "result onward from a "
                                   "function outside the "
                                   "conversion, whose own "
                                   "callers the scan cannot "
                                   "clear")
                        break
                if problem is None:
                    for bi in {s[1] for s in unpacks}:
                        problem = scan_body(bi)
                        if problem is not None:
                            break
                if problem is not None:
                    for m in members:
                        rec = cands[m]
                        self.tr.diags.add(
                            ERROR, rec["info"], rec["node"],
                            rec["label"],
                            f"the tuple return of "
                            f"{rec['label']} carries Optional "
                            f"elements its callers destructure "
                            f"into plain names, but the "
                            f"sentinel re-representation "
                            f"(mechanism G) cannot be applied: "
                            f"{problem}. Give the helper's "
                            f"callers an explicit None guard "
                            f"the dialect can narrow, or "
                            f"return the payload in a shape "
                            f"without Optional elements.")
                else:
                    for m in members:
                        rec = cands[m]
                        ret, new = conv[m]
                        args = rec["table"][rec["key"]][0]
                        rec["table"][rec["key"]] = (args, new)
                        self.tuple_conv[id(rec["node"])] = \
                            (ret, new)
        finally:
            self._cur_home = prev_home
            self._cur_dc = prev_dc

    def _process_init_stmts(self, plan):
        """BL-3: construct init statements are call sites too. A
        helper called ONLY from an init statement (FUPool's
        _build_latency_list(cfg_fu_config_*), reached from the
        s.cfg_* = _build_...(cfg_*) assignments) otherwise
        receives no argument evidence at all, and its parameters
        fall to the default-int pass while the construct
        parameter they are fed from is fully typed by its
        elaborated value. Walk the statements in order, tracking
        plain-name locals - seeded from the construct
        parameters' types, updated by local rebinds (the
        None-guard rebind included) - and type every call
        expression found, which records argument types on the
        callee signatures exactly as body call sites do. Field
        typing is NOT redone here: _build_plan already typed
        the fields from the elaborated instance."""
        info = plan.info
        locals_ = {}
        for pname, _ in info.params:
            t = self.tr._param_type(plan, pname)
            locals_[pname] = t if t != NONE_T else UNKNOWN

        def visit_expr_calls(node):
            for n in ast.walk(node):
                if isinstance(n, ast.Call):
                    self.expr_type(n, plan, locals_)

        def guard_param(stmt):
            """The parameter name when stmt is `if <param> is
            None:` for a construct parameter, else None."""
            if not isinstance(stmt, ast.If):
                return None
            t = stmt.test
            if isinstance(t, ast.Compare) and len(t.ops) == 1 \
                    and isinstance(t.ops[0], ast.Is) \
                    and isinstance(t.left, ast.Name) \
                    and t.left.id in info.param_names \
                    and len(t.comparators) == 1 \
                    and isinstance(t.comparators[0], ast.Constant) \
                    and t.comparators[0].value is None:
                return t.left.id
            return None

        def rebind_dead(name):
            """True when the parameter's binding proves its
            value is not None, so a None-guard rebind of it in
            this construct never executes: a parent-supplied
            expression naming a real value, or a literal /
            runtime binding of a non-None value (BL-3)."""
            b = plan.bindings.get(name)
            if not b:
                return False
            if b[0] == "expr":
                return b[1].strip() != "None"
            if b[0] in ("literal", "runtime"):
                return b[1] is not None
            return False

        def visit_stmt(stmt):
            if isinstance(stmt, ast.FunctionDef):
                return
            if isinstance(stmt, (ast.If, ast.For, ast.While,
                                 ast.Try)):
                gp = guard_param(stmt)
                dead = gp is not None and rebind_dead(gp)
                for child in ast.iter_child_nodes(stmt):
                    if isinstance(child, ast.stmt):
                        if dead and isinstance(child, ast.Assign) \
                                and any(isinstance(tg, ast.Name)
                                        and tg.id == gp
                                        for tg in child.targets):
                            visit_expr_calls(child.value)
                            continue
                        visit_stmt(child)
                    elif isinstance(child, ast.expr):
                        visit_expr_calls(child)
                return
            visit_expr_calls(stmt)
            if isinstance(stmt, ast.Assign):
                t = self.expr_type(stmt.value, plan, locals_)
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        cur = locals_.get(tgt.id, UNKNOWN)
                        locals_[tgt.id] = self._unify_into(cur, t)

        for stmt in info.construct_stmts:
            visit_stmt(stmt)

    def _fill_pass(self):
        """BL-3 (M5): provable-fill reconciliation. A factory
        whose body has the _provable_fill shape returns a list
        whose every slot is overwritten before the value
        escapes; the harvest nonetheless types it
        List[Optional[X]] from the None seed, and the
        _init_state assignment into the List[X] field the
        elaborated value proves then fails the Codon build
        (CacheCtrl's _make_release_q, Scoreboard's
        _make_pending_*). Where the shape is proven AND the
        fill expression's own type is exactly the harvest's
        element payload X, reconcile the recorded return to
        List[X] and record the proof for the Emitter, which
        rewrites the seed+fill into a comprehension (the
        emitted body must carry the same reconciliation - a
        bare [None] seed would type the local
        List[Optional[X]] against the declared return). Where
        either side is unproven, the recorded type stands:
        the mismatch stays a build-visible problem, never a
        silent wrap."""
        changed = False
        cands = [(p, t, k, n) for p, t, k, n in self._all_callables()
                 if p is not None]
        for key, rec in self.tr.module_helpers.items():
            cands.append((None, self.tr.module_sigs, key,
                          rec["node"]))
        for plan, table, key, node in cands:
            args, ret = self._sig(table, key, node)
            if ret[0] != "list":
                continue
            if ret[1][0] == "optional":
                inner = ret[1][1]
            else:
                # V-1 (link 3, T): a DECLARED List[X] return
                # over a provable-fill body (FUPool's hoisted
                # _make_pipeline_row): the declaration already
                # carries the reconciled type, so the recorded
                # return stands - but the fill proof must still
                # be recorded, or the Emitter keeps the verbatim
                # [None] seed and Codon types the local
                # List[Optional[X]] against the declared
                # return. The fill-type check below is the
                # same gate as the Optional arm's: an unproven
                # or mismatched fill records nothing and the
                # mismatch stays build-visible.
                inner = ret[1]
            if inner in (UNKNOWN, NONE_T) \
                    or not type_complete(inner):
                continue
            if isinstance(node, ast.Lambda):
                continue  # no statement body for the seed/fill proof
            pf = _provable_fill(node.body)
            if pf is None:
                continue
            _sidx, _lidx, _local, _bound, fill, _var, store_pos = pf
            locals_ = {}
            names = [a.arg for a in node.args.args]
            if names and names[0] in ("s", "self"):
                names = names[1:]
            names += [a.arg for a in node.args.kwonlyargs]
            for i, an in enumerate(names):
                locals_[an] = args[i] if i < len(args) else UNKNOWN
            if store_pos is not None:
                # General shape (R-3): the fill expression is a
                # body local (the computed row), so its type
                # comes from processing the body's statements,
                # not from the parameter seed alone.
                for st in node.body:
                    self._process_stmt(st, plan, locals_, [], None, {})
            if self.expr_type(fill, plan, locals_) != inner:
                continue
            table[key] = (args, ("list", inner))
            self.fill_proofs.add(id(node))
            changed = True
        return changed

    def _note_no_evidence_default(self, plan, table, key, node,
                                  idx, pname):
        sig = (id(node), pname)
        if sig in self._no_evidence_seen:
            return
        self._no_evidence_seen.add(sig)
        self._no_evidence_defaults.append(
            (plan, table, key, node, idx, pname))

    def _check_no_evidence_bundle_stores(self):
        """S-B2 rider 3 (the (W) honesty guard): a callee parameter
        whose type came from the no-evidence int default
        (_default_int_pass) AND that is stored whole into a
        None-seeded, attribute-read field of its component is the
        fatal conjunction of the fromIQ fiction - generation
        accepts the int, and Codon's realization is the first
        check that rejects it ('int' object has no attribute
        'inst'). The census (sb2_pricing.md) found exactly five
        such sites tree-wide; this guard names any of them the
        model has not given a typing source, at generation time
        instead of at build time. Legitimate scalar defaults
        (tid/idx/seqnum) never satisfy the conjunction: they are
        not stored whole into None-seeded bundle fields. A
        parameter later evidence types is skipped: the check
        reads the final signature."""
        if not self._no_evidence_defaults:
            return
        bodies_by_plan = {}
        for plan, table, key, node in self._all_callables():
            if plan is not None:
                bodies_by_plan.setdefault(id(plan), []).append([node])
        # The pending->state commit lives in an @update_ff block,
        # which _all_callables does not enumerate; blocks are
        # bodies of the plan for the conjunction's purposes.
        for plan in self.tr.plans.values():
            lst = bodies_by_plan.setdefault(id(plan), [])
            for _bname, (_kind, bnode) in plan.info.blocks.items():
                lst.append([bnode])
        for plan, table, key, node, idx, pname in \
                self._no_evidence_defaults:
            if plan is None:
                continue
            args, _ = self._sig(table, key, node)
            if idx >= len(args) or args[idx] != INT:
                continue  # evidence typed it after all; no fiction
            fields = _whole_param_stores([node], pname)
            if not fields:
                continue
            bodies = bodies_by_plan.get(id(plan))
            if bodies is None:
                continue
            bodies = bodies + [list(plan.info.construct_stmts)]
            read = _bundle_slot_reads(bodies, fields, node, pname)
            if not read:
                continue
            self.tr.diags.add_warning(
                plan.info, node, str(key),
                f"parameter {pname!r} of {key} has no typing "
                f"source (int by the no-evidence default) and is "
                f"stored whole into None-seeded field(s) "
                f"{sorted(fields)} that are attribute-read "
                f"downstream ({sorted(read)}): the field type is "
                f"a fiction generation cannot see - give the slot "
                f"a declared type at its seed (the typed-slot "
                f"helper idiom) or type the parameter at the "
                f"interface")

    def _default_int_pass(self):
        """Type an argument from its declared default when one
        exists (valid=True means bool, not int); what no evidence
        types at all falls back to the CL convention of int."""
        changed = False
        for plan, table, key, node in self._all_callables():
            if isinstance(node, ast.Lambda):
                # R-1: a lambda callee's parameters are never
                # int-guessed; _check_lambda_sigs names the ones
                # no evidence types.
                continue
            args, _ = self._sig(table, key, node)
            full = list(node.args.args)
            offset = 1 if full and full[0].arg in ("s", "self") else 0
            defaults = list(node.args.defaults)
            dstart = len(full) - len(defaults)
            for i in range(len(args)):
                if args[i] != UNKNOWN:
                    continue
                fi = i + offset
                di = fi - dstart
                t = None
                if 0 <= di < len(defaults):
                    try:
                        t = value_type(ast.literal_eval(defaults[di]))
                    except Exception:
                        t = None
                if t in (INT, BOOL, STR, FLOAT):
                    args[i] = t
                else:
                    args[i] = INT
                    self._note_no_evidence_default(
                        plan, table, key, node, i, full[fi].arg)
                changed = True
        return changed


# ----------------------------------------------------------------------
# Scanner: dialect checks over every interpreted body
# ----------------------------------------------------------------------

class Scanner:
    def __init__(self, tr):
        self.tr = tr
        self.diags = tr.diags
        self.inf = tr.inf
        self._resolved = set()  # ids of resolvable introspection calls
        self._resolved_names = set()  # ids of their func Name nodes
        self._resolved_ready = False

    # -- introspection exemption --------------------------------------
    #
    # A getattr/hasattr call the Inference can resolve statically
    # (sweep Grill 2 ruling) is not a dialect violation: the
    # Rewriter turns it into a direct access, a constant, or the
    # default expression. A site is exempt only if it resolves
    # under EVERY signature its body is emitted with.

    def _compute_resolved(self):
        if self._resolved_ready or self.inf is None:
            return
        self._resolved_ready = True
        grouped = {}

        def add(plan, node, sig_args, dc_name):
            grouped.setdefault(id(node), []).append(
                (plan, node, sig_args, dc_name))

        for plan in self.tr.plans.values():
            for name, node in plan.helpers().items():
                add(plan, node,
                    plan.helper_sigs.get(name, ([], NONE_T))[0], None)
            for ifc, (mref, rref, _) in plan.info.interfaces.items():
                for ref, table in ((mref, plan.method_sigs),
                                   (rref, plan.rdy_sigs)):
                    if ref and ref[0] == "fn" \
                            and ref[1] in plan.info.closures:
                        add(plan, plan.info.closures[ref[1]],
                            table.get(ifc, ([], NONE_T))[0], None)
            for name, (kind, node) in plan.info.blocks.items():
                add(plan, node, [], None)
        for dcname, dc in self.tr.dataclasses.items():
            for mname, node in dc.methods.items():
                add(None, node,
                    self.inf.dc_sigs.get(dcname, {}).get(
                        mname, ([], NONE_T))[0], dcname)
        for key, rec in self.tr.module_helpers.items():
            if "extern" in rec or "python_only" in rec:
                continue  # S-C: no introspection to resolve
                # in a declared form's body.
            add(None, rec["node"],
                self.tr.module_sigs.get(key, ([], NONE_T))[0], None)
        for seedings in grouped.values():
            per = [self._resolved_in_body(*s) for s in seedings]
            if per:
                self._resolved |= set.intersection(*per)

    def _resolved_in_body(self, plan, node, sig_args, dc_name):
        offset = 1 if dc_name is not None else 0
        env = {}
        if dc_name is not None:
            env["self"] = ("dataclass", dc_name)
        argnames = [a.arg for a in node.args.args[offset:]] + \
            [a.arg for a in node.args.kwonlyargs]
        for i, an in enumerate(argnames):
            env[an] = sig_args[i] if i < len(sig_args) else UNKNOWN
        found = set()
        self._walk_stmts(node.body, plan, env, dc_name, found)
        return found

    def _walk_stmts(self, stmts, plan, env, dc_name, found):
        for stmt in stmts:
            self._walk_stmt(stmt, plan, env, dc_name, found)

    def _walk_stmt(self, stmt, plan, env, dc_name, found):
        if isinstance(stmt, (ast.If, ast.While)):
            self._scan_calls(stmt.test, plan, env, dc_name, found)
            self._walk_stmts(stmt.body, plan, env, dc_name, found)
            self._walk_stmts(stmt.orelse, plan, env, dc_name, found)
            return
        if isinstance(stmt, ast.For):
            self._scan_calls(stmt.iter, plan, env, dc_name, found)
            try:
                it_t = self.inf.expr_type(stmt.iter, plan, env)
            except Exception:
                it_t = UNKNOWN
            elem = it_t[1] if it_t[0] in ("list", "tuple") else UNKNOWN
            self._bind_env(stmt.target, elem, env)
            self._walk_stmts(stmt.body, plan, env, dc_name, found)
            self._walk_stmts(stmt.orelse, plan, env, dc_name, found)
            return
        if isinstance(stmt, ast.Try):
            self._walk_stmts(stmt.body, plan, env, dc_name, found)
            for h in stmt.handlers:
                self._walk_stmts(h.body, plan, env, dc_name, found)
            self._walk_stmts(stmt.orelse, plan, env, dc_name, found)
            self._walk_stmts(stmt.finalbody, plan, env, dc_name,
                             found)
            return
        self._scan_calls(stmt, plan, env, dc_name, found)
        if isinstance(stmt, ast.Assign):
            try:
                t = self.inf.expr_type(stmt.value, plan, env)
            except Exception:
                t = UNKNOWN
            for tgt in stmt.targets:
                self._bind_env(tgt, t, env)
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            try:
                t = self.inf.expr_type(stmt.value, plan, env)
            except Exception:
                t = UNKNOWN
            self._bind_env(stmt.target, t, env)

    @staticmethod
    def _bind_env(tgt, t, env):
        if isinstance(tgt, ast.Name):
            env[tgt.id] = t
        elif isinstance(tgt, (ast.Tuple, ast.List)):
            elems = t[1] if t[0] == "tuple" else ()
            for i, e in enumerate(tgt.elts):
                Scanner._bind_env(
                    e, elems[i] if i < len(elems) else UNKNOWN, env)

    def _scan_calls(self, root, plan, env, dc_name, found):
        # Scoped walk: nested defs/lambdas are scanned with their
        # parameters UNKNOWN (they shadow outer names).
        stack = [(root, env)]
        while stack:
            node, en = stack.pop()
            if isinstance(node, ast.Call) \
                    and isinstance(node.func, ast.Name) \
                    and node.func.id in ("getattr", "hasattr") \
                    and len(node.args) >= 2:
                if self.inf.resolve_introspection(
                        node, plan, en, dc_name) is not None:
                    found.add(id(node))
                    self._resolved_names.add(id(node.func))
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef,
                                      ast.AsyncFunctionDef)):
                    inner = dict(en)
                    a = child.args
                    for arg in list(a.args) + list(a.kwonlyargs):
                        inner[arg.arg] = UNKNOWN
                    if a.vararg:
                        inner[a.vararg.arg] = UNKNOWN
                    if a.kwarg:
                        inner[a.kwarg.arg] = UNKNOWN
                    self._walk_stmts(child.body, plan, inner,
                                     dc_name, found)
                elif isinstance(child, ast.Lambda):
                    inner = dict(en)
                    a = child.args
                    for arg in list(a.args) + list(a.kwonlyargs):
                        inner[arg.arg] = UNKNOWN
                    if a.vararg:
                        inner[a.vararg.arg] = UNKNOWN
                    if a.kwarg:
                        inner[a.kwarg.arg] = UNKNOWN
                    stack.append((child.body, inner))
                else:
                    stack.append((child, en))

    def scan_all(self):
        self._compute_resolved()
        for plan in self.tr.plans.values():
            self._check_interfaces(plan)
            self._check_fields(plan)
            self._check_ifc_uses(plan)
            self._check_callee_uses(plan)
            self._check_component_list_uses(plan)
            for ctx, node in plan.all_bodies():
                self.scan_body(plan, node, ctx)
        rp = getattr(self.tr, "root_plan", None)
        if rp is not None:
            self._check_export_types(rp)
            self._check_callable_params(rp)
        for dcname, dc in self.tr.dataclasses.items():
            for mname, node in dc.methods.items():
                self.scan_dc_body(dc, node, f"method {dcname}.{mname}")
        for key, rec in self.tr.module_helpers.items():
            if "extern" in rec or "python_only" in rec:
                continue  # S-C: a declared form's body is not
                # dialect code (a ctypes forwarder / a
                # Python-land bridge call) and is not scanned.
            self.scan_module_body(
                rec["info"], rec["node"],
                f"module helper {key[0]}.{key[1]}")

    def _check_interfaces(self, plan):
        info = plan.info
        for ifc, (mref, rref, node) in info.interfaces.items():
            for kind, ref in (("method", mref), ("rdy", rref)):
                if ref is None:
                    if kind == "method":
                        self.diags.add(ERROR, info, node,
                                       f"interface {ifc}",
                                       f"CalleeIfcCL {ifc} has no "
                                       f"method= binding")
                    continue
                if ref[0] == "bad":
                    self.diags.add(OUT_OF_DIALECT, info, node,
                                   f"interface {ifc}",
                                   f"{kind}= must be a construct-local "
                                   f"function or a lambda")
                elif ref[0] == "fn" and ref[1] not in info.closures:
                    self.diags.add(ERROR, info, node,
                                   f"interface {ifc}",
                                   f"{kind}= names {ref[1]!r}, which is "
                                   f"not a construct-local function")

    def _check_fields(self, plan):
        info = plan.info
        for name, stmt in info.fields:
            ctx = f"construct, field {name}"
            if name in plan.dropped_fields:
                continue
            if name in plan.aliases:
                continue
            if name in plan.ifc_arrays:
                continue
            if name in plan.callee_arrays:
                continue
            if name in plan.component_lists:
                continue
            if name in plan.backref_fields:
                continue
            if name in plan.backref_tuples:
                continue
            if name in plan.callback_fields:
                continue
            t = plan.field_types.get(name, UNKNOWN)
            if t == UNKNOWN or t == NONE_T:
                self.diags.add(
                    ERROR, info, stmt, ctx,
                    f"cannot determine the type of field {name} from "
                    f"its initializer or from assignments in the "
                    f"model's bodies")
            elif t[0] == "list" and t[1] in (UNKNOWN, NONE_T):
                self.diags.add(
                    ERROR, info, stmt, ctx,
                    f"cannot determine the element type of list "
                    f"field {name}")
            elif t[0] == "optional" and t[1] == UNKNOWN:
                self.diags.add(
                    ERROR, info, stmt, ctx,
                    f"cannot determine the payload type of Optional "
                    f"field {name}")
            elif not type_complete(t):
                self.diags.add(
                    ERROR, info, stmt, ctx,
                    f"cannot determine the complete type of field "
                    f"{name}: {type_name(t)} has an unknown part, "
                    f"which emission would silently default to int")

    def _check_ifc_uses(self, plan):
        """Interface arrays are wiring: bodies may reach an element
        only by calling it or reading its .rdy(). Any other use is
        outside the dialect. Records the used forms for emission."""
        info = plan.info
        if not plan.ifc_arrays:
            return
        for ctx, node in plan.all_bodies():
            allowed = set()
            for n in ast.walk(node):
                if not isinstance(n, ast.Call):
                    continue
                f = n.func
                if isinstance(f, ast.Subscript) and is_s_attr(f.value) \
                        and f.value.attr in plan.ifc_arrays:
                    allowed.add(id(f))
                    allowed.add(id(f.value))
                    plan.ifc_forms.setdefault(f.value.attr, set()).add(
                        "method")
                elif isinstance(f, ast.Attribute) and f.attr == "rdy" \
                        and isinstance(f.value, ast.Subscript) \
                        and is_s_attr(f.value.value) \
                        and f.value.value.attr in plan.ifc_arrays:
                    allowed.add(id(f.value))
                    allowed.add(id(f.value.value))
                    plan.ifc_forms.setdefault(
                        f.value.value.attr, set()).add("rdy")
            for n in ast.walk(node):
                if is_s_attr(n) and n.attr in plan.ifc_arrays \
                        and id(n) not in allowed:
                    self.diags.add(
                        OUT_OF_DIALECT, info, n, ctx,
                        f"interface array {n.attr} is used as data; "
                        f"the dialect reaches it only through an "
                        f"indexed call or .rdy()")

    def _check_component_list_uses(self, plan):
        """Component lists are wiring: the owner's bodies may
        reach an element only through a subscript immediately
        consumed by an attribute - a method call or a field read
        on the element. The list itself as data (len(), iteration,
        assignment, passing it on) and an element used as a value
        (returned, stored, compared) are outside the dialect: the
        list has no runtime existence in the engine, where the
        elements are separate fields.

        Three T2-b forms are the same reach, one step removed,
        and are exempt exactly when the shared qualification
        analyses accept them (the Rewriter rewrites precisely the
        accepted forms, so exemption and lowering agree): a local
        alias bound to an element reference and used only through
        attributes; direct iteration over the list whose variable
        is such an alias; and a getattr by the list's recorded
        dynamic registration name, consumed by an attribute."""
        info = plan.info
        if not plan.component_lists:
            return
        lists = set(plan.component_lists)
        dyn_map = {n: lst["dyn"] for n, lst in
                   plan.component_lists.items() if lst.get("dyn")}
        for ctx, node in plan.all_bodies():
            params = {a.arg for a in node.args.args} | \
                {a.arg for a in node.args.kwonlyargs}
            if node.args.vararg:
                params.add(node.args.vararg.arg)
            if node.args.kwarg:
                params.add(node.args.kwarg.arg)
            _drop, _subs, alias_ok = _clist_alias_analysis(
                node.body, params, lists)
            iter_ok = _clist_iter_loops(node.body, lists)
            list_attrs, subs_ok = set(), set()
            for n in ast.walk(node):
                if isinstance(n, ast.Subscript) \
                        and is_s_attr(n.value) \
                        and n.value.attr in plan.component_lists:
                    list_attrs.add(id(n.value))
                if isinstance(n, ast.Attribute) \
                        and isinstance(n.value, ast.Subscript):
                    subs_ok.add(id(n.value))
                if isinstance(n, ast.For) and id(n) in iter_ok:
                    # The iteration itself: the s.<F> in iter
                    # position of a qualifying loop is the reach,
                    # not a data use.
                    list_attrs.add(id(n.iter))
            if dyn_map:
                _nodes, parents, _in, _bd = _clist_body_index(
                    node.body)
                for n in ast.walk(node):
                    if _clist_dyn_getattr(n, dyn_map) is not None:
                        p = parents.get(id(n))
                        if isinstance(p, ast.Attribute) \
                                and p.value is n:
                            # Statically resolved, like the
                            # introspection calls: the call and
                            # its func name both stand down.
                            self._resolved.add(id(n))
                            self._resolved_names.add(id(n.func))
            for n in ast.walk(node):
                if is_s_attr(n) and n.attr in plan.component_lists \
                        and id(n) not in list_attrs:
                    self.diags.add(
                        OUT_OF_DIALECT, info, n, ctx,
                        f"component list {n.attr} is used as data; "
                        f"the dialect reaches its elements only "
                        f"through an indexed method call or field "
                        f"read (the list is wiring, not a value)")
                elif isinstance(n, ast.Subscript) \
                        and is_s_attr(n.value) \
                        and n.value.attr in plan.component_lists \
                        and id(n) not in subs_ok \
                        and id(n) not in alias_ok:
                    self.diags.add(
                        OUT_OF_DIALECT, info, n, ctx,
                        f"an element of component list "
                        f"{n.value.attr} is used as a value; the "
                        f"dialect reaches an element only through "
                        f"a method call or a field read on it")

    def _check_callee_uses(self, plan):
        """Callee arrays are interface surface: the owner's own
        bodies never reach them - callers reach the elements
        through wiring, and the root's elements through the
        export surface. Any reference to the array in a body of
        the owning component is a data use, outside the
        dialect."""
        info = plan.info
        if not plan.callee_arrays:
            return
        for ctx, node in plan.all_bodies():
            for n in ast.walk(node):
                if is_s_attr(n) and n.attr in plan.callee_arrays:
                    self.diags.add(
                        OUT_OF_DIALECT, info, n, ctx,
                        f"callee array {n.attr} is used as data in "
                        f"the owner's body; its elements are "
                        f"reached by callers through wiring or by "
                        f"the root export surface, never read by "
                        f"the owner")

    def _check_export_types(self, plan):
        """Exports are emitted only for the root's interfaces, in
        an int-only ABI (Emitter._flatten_arg / _return_exports).
        A signature type outside that grammar - a dict, a list
        whose capacity elaboration cannot prove, or
        anything with an unknown part, e.g. a payload whose type
        only a caller's factory knows - would be emitted as a bare
        int while the body keeps the real type, producing Codon
        that cannot build, with the cause invisible. Refuse here,
        at generation time, naming the type and the remedy."""
        info = plan.info
        dcs = self.tr.dataclasses
        remedy = ("give the value a concrete, fully determined "
                  "type at the instantiation site, or instantiate "
                  "this component under a parent instead of "
                  "exporting it standalone")
        # REM-4 (mechanism A): every str leaf of an exported
        # argument must be reconstructable by interning: a str
        # FIELD of a dataclass argument crosses as its intern
        # code and the wrapper rebuilds the string from the
        # table (Translator.str_intern). A str leaf with no
        # dataclass-field anchor - a bare str argument, or one
        # nested in a tuple/list - has no value set to intern
        # and is refused here; a field whose value set the
        # harvest could not close is refused naming the inflow
        # site. Root aliases export the same shapes (resolved
        # through _resolve_chain_ifc, as the Emitter does) and
        # are audited with the root's own interfaces.
        audit_sigs = []
        for ifc, (mref, rref, _) in info.interfaces.items():
            for kind, sigs, ref in (("method", plan.method_sigs,
                                     mref),
                                    ("rdy", plan.rdy_sigs, rref)):
                if ref is None:
                    continue
                sig = sigs.get(ifc)
                if sig is not None:
                    audit_sigs.append(
                        (f"interface {ifc}", sig[0],
                         _ref_node(info, ref)))
        for _an, chain in plan.aliases.items():
            resolved = self.tr.inf._resolve_chain_ifc(plan, chain)
            if resolved is None:
                continue
            rplan, rifc = resolved
            if rifc not in rplan.info.interfaces:
                continue
            if rifc in rplan.method_sigs:
                audit_sigs.append(
                    (f"alias {rifc}", rplan.method_sigs[rifc][0],
                     None))
            if rifc in rplan.rdy_sigs:
                audit_sigs.append(
                    (f"alias {rifc} (rdy)",
                     rplan.rdy_sigs[rifc][0], None))
        for where, arg_ts, anode in audit_sigs:
            for t in arg_ts:
                self._audit_str_leaves(t, where, info, anode,
                                       top=True)
        for ifc, (mref, rref, _) in info.interfaces.items():
            for kind, sigs, ref in (("method", plan.method_sigs, mref),
                                    ("rdy", plan.rdy_sigs, rref)):
                if ref is None:
                    continue
                sig = sigs.get(ifc)
                if sig is None:
                    continue
                arg_ts, ret_t = sig
                node = _ref_node(info, ref)
                argnames = [a.arg for a in node.args.args] \
                    if node is not None else []
                for i, t in enumerate(arg_ts):
                    if ref[0] == "lambda" and not type_complete(t):
                        # R-1: an indeterminate lambda-callee
                        # parameter is named by
                        # Inference._check_lambda_sigs, not here.
                        continue
                    if not exportable_arg(
                            t, dcs, self.tr._caps_for_param(
                                plan, node,
                                argnames[i] if i < len(argnames)
                                else None, t)):
                        an = argnames[i] if i < len(argnames) \
                            else f"arg{i}"
                        self.diags.add(
                            ERROR, info, node, f"interface {ifc}",
                            f"{kind} argument {an!r} has type "
                            f"{type_name(t)}, which the export ABI "
                            f"cannot represent - it would be emitted "
                            f"as int while the body uses the real "
                            f"type; {remedy}")
                if kind == "method" \
                        and not (ref[0] == "lambda"
                                 and not type_complete(ret_t)) \
                        and not exportable_ret(ret_t, dcs):
                    self.diags.add(
                        ERROR, info, node, f"interface {ifc}",
                        f"method return has type {type_name(ret_t)}, "
                        f"which the export ABI cannot represent - "
                        f"it would be emitted as int while the body "
                        f"uses the real type; {remedy}")

    def _audit_str_leaves(self, t, where, info, node, leaf=None,
                          top=False):
        """REM-4 (mechanism A): walk one exported argument type;
        every str leaf must sit at a dataclass-field anchor whose
        intern set is closed (see _check_export_types). `top`
        marks a method argument's own type (not a leaf nested in
        a tuple/list/optional): a bare str there crosses as a
        real str (V-1 link 10 - Codon's @export carries str,
        the getUnit op_class case), which the Emitter's
        _flatten_arg top arm emits verbatim."""
        k = t[0]
        if k == "dataclass":
            dc = self.tr.dataclasses.get(t[1])
            if dc is None:
                return
            for fname, ft, _d in dc.fields:
                self._audit_str_leaves(
                    ft, where, info, node, leaf=(t[1], fname))
        elif k == "optional":
            self._audit_str_leaves(t[1], where, info, node,
                                   leaf=leaf)
        elif k == "tuple":
            for et in t[1]:
                self._audit_str_leaves(et, where, info, node,
                                       leaf=None)
        elif k == "list":
            self._audit_str_leaves(t[1], where, info, node,
                                   leaf=None)
        elif k == "str":
            if leaf is None:
                if top:
                    # V-1 (link 10): a bare str argument of an
                    # exported method crosses as a real str;
                    # nested str leaves (tuple/list elements,
                    # optionals) keep the refusal below - no
                    # reconstruction exists for them.
                    return
                self.diags.add(
                    ERROR, info, node, where,
                    "a str argument crosses the export ABI, "
                    "which is int-only, and no dataclass-field "
                    "value set anchors it for interning (REM-4 "
                    "mechanism A) - carry the string in a "
                    "dataclass field whose values are "
                    "compile-time literals, or do not export "
                    "this interface standalone")
            else:
                ent = self.tr.str_intern(*leaf)
                if ent["open"] is not None:
                    self.diags.add(
                        ERROR, info, node, where,
                        f"str field {leaf[0]}.{leaf[1]} crosses "
                        f"the export ABI as an intern code, but "
                        f"its value set cannot be closed: "
                        f"{ent['open']} - the interning scheme "
                        f"requires every value the field can "
                        f"hold to be a compile-time literal in "
                        f"the translated tree")

    def _check_callable_params(self, plan):
        """E' (ruled 2026-12-01): a root construct parameter bound
        at runtime - eng_configure carries only scalars - that
        translated code CALLS (typically an entry factory wrapped
        in a construct-local closure, e.g. StorageManagerCL's
        _make_fresh_entry calling cfg_entry_factory) yields an
        engine that cannot build standalone: the parameter
        arrives as an int and the call fails in Codon. Warn, do
        not refuse: the generated artifact remains usable -
        a parent instantiation resolves the callable in the
        parent's tree (the gentime mechanism), and extractors
        consume the generated source. Name it in the report
        instead of letting it surface at build time."""
        info = plan.info
        targets = {name for name, b in plan.bindings.items()
                   if b[0] == "runtime"
                   and name not in info.closures}
        if not targets:
            return
        called = {}
        for ctx, node in plan.all_bodies():
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) \
                        and isinstance(sub.func, ast.Name) \
                        and sub.func.id in targets \
                        and sub.func.id not in called:
                    called[sub.func.id] = (ctx, sub)
        for name, (ctx, node) in called.items():
            t = self.tr._param_type(plan, name)
            if t[0] == "optional":
                t = t[1]
            if t[0] == "callable":
                # BL-3: the parameter's type is carried from
                # its elaborated value (or the construct's
                # None-guard rebind), so _init_state and
                # eng_configure declare the callable itself -
                # the premise of this warning (the parameter
                # arrives as an int and the call fails) no
                # longer holds for it.
                continue
            self.diags.add_warning(
                info, node, ctx,
                f"construct parameter {name!r} is called from "
                f"translated code but is bound at runtime: "
                f"eng_configure carries only scalars, so the "
                f"generated engine will not build standalone "
                f"(the parameter arrives as an int and the call "
                f"fails). Instantiate this component under a "
                f"parent - where the callable is visible in the "
                f"parent's tree - to build it, or remove the "
                f"call from the translated bodies")

    # -- per-body scan -----------------------------------------------------

    def _check_try(self, info, node, ctx):
        """Cluster (7) ruling 2026-12-01: a Try is in the dialect
        when it has no orelse and every handler names Codon
        builtin exception types - a single name, or a tuple of
        names (the Rewriter desugars tuples; Codon rejects them).
        Bare except and handlers naming non-builtin classes stay
        refused: a pyisa fault class (IllegalInstFault) has no
        Codon form, and its site is deferred with the seam."""
        if node.orelse:
            self.diags.add(
                OUT_OF_DIALECT, info, node, ctx,
                "Try in interpretation code is outside the "
                "dialect: try/else has no Codon-verified form")
            return
        for h in node.handlers:
            t = h.type
            names = []
            if t is None:
                names = None
            elif isinstance(t, ast.Name):
                names = [t.id]
            elif isinstance(t, ast.Tuple):
                names = [e.id if isinstance(e, ast.Name) else None
                         for e in t.elts]
            if names is None or any(nm is None for nm in names):
                self.diags.add(
                    OUT_OF_DIALECT, info, node, ctx,
                    "Try in interpretation code is outside the "
                    "dialect: bare except / non-name handler type")
                return
            for nm in names:
                if nm not in EXCEPTION_NAMES:
                    self.diags.add(
                        OUT_OF_DIALECT, info, node, ctx,
                        f"Try in interpretation code is outside "
                        f"the dialect: handler names {nm!r}, which "
                        f"is not a Codon builtin exception type")
                    return

    def _known_s_attrs(self, plan):
        info = plan.info
        return ({f for f, _ in info.fields}
                | set(info.interfaces) | set(info.caller_ports)
                | set(info.subcomponents) | set(info.constants)
                | set(info.helper_aliases) | set(info.block_regs)
                | set(info.closures) | set(info.blocks)
                | set(plan.backref_fields)
                | set(plan.backref_tuples)
                | set(plan.aliases)
                | {"reset"})

    def scan_body(self, plan, root, ctx):
        info = plan.info
        known = self._known_s_attrs(plan)
        body_locals = assigned_names(root) | \
            {a.arg for a in root.args.args} | \
            {a.arg for a in root.args.kwonlyargs}
        module_names = info.module_names()
        for n in ast.walk(root):
            if isinstance(n, ast.Attribute) and is_s_attr(n):
                if n.attr not in known:
                    self.diags.add(
                        ERROR, info, n, ctx,
                        f"s.{n.attr} is not a field, interface, port, "
                        f"subcomponent, or constant of "
                        f"{info.cls_name}")
            elif isinstance(n, ast.Attribute) \
                    and isinstance(n.value, ast.Attribute) \
                    and is_s_attr(n.value):
                self._check_chain(plan, n, ctx)
            elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
                fn = n.func.id
                if fn in DYNAMIC_CALLS:
                    if fn in ("getattr", "hasattr") \
                            and id(n) in self._resolved:
                        pass  # statically resolved: direct access
                    else:
                        self.diags.add(
                            OUT_OF_DIALECT, info, n, ctx,
                            f"call to {fn}(): dynamic Python - the "
                            f"dialect excludes it (DESIGN.md Grill 8: "
                            f"reachable code must be pure over dialect "
                            f"types)")
                elif fn in BUILTINS_OK or fn in info.closures \
                        or fn in self.tr.dataclasses \
                        or fn in plan.gentime or fn in plan.promoted \
                        or fn in EXCEPTION_NAMES:
                    pass
                elif fn in module_names:
                    obj = info.module_lookup(fn)
                    if not isinstance(obj, type):
                        key = self.tr.module_func_key(
                            obj, info.module)
                        if key is None \
                                or key not in self.tr.module_helpers:
                            self.diags.add(
                                NOT_IMPLEMENTED, info, n, ctx,
                                f"call to module-level function "
                                f"{fn}(): module-level helper "
                                f"extraction (DESIGN.md Grill 8) "
                                f"does not reach it - not a plain "
                                f"function in the model's own "
                                f"source tree, or its defaults are "
                                f"not carryable")
                elif fn not in body_locals:
                    self.diags.add(
                        ERROR, info, n, ctx,
                        f"call to unknown name {fn!r}")
            elif isinstance(n, ast.Call) \
                    and isinstance(n.func, ast.Attribute) \
                    and is_s_attr(n.func):
                a = n.func.attr
                if a not in known and a not in info.closures:
                    self.diags.add(
                        ERROR, info, n, ctx,
                        f"s.{a}() is not a port, helper, or method of "
                        f"{info.cls_name}")
            elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                nm = n.id
                if nm == "s" or nm in body_locals or nm in BUILTINS_OK \
                        or nm in module_names or nm in plan.promoted \
                        or nm in info.param_names \
                        or nm in info.closures \
                        or nm in self.tr.dataclasses \
                        or nm in plan.gentime \
                        or nm in EXCEPTION_NAMES \
                        or id(n) in self._resolved_names:
                    pass
                else:
                    self.diags.add(
                        ERROR, info, n, ctx,
                        f"unknown name {nm!r}: not a local, parameter, "
                        f"captured construct local, or module name")
            elif isinstance(n, ast.Lambda):
                self.diags.add(
                    OUT_OF_DIALECT, info, n, ctx,
                    "lambda in a block/method body: the dialect "
                    "excludes anonymous functions in interpretation "
                    "code")
            elif isinstance(n, ast.Try):
                self._check_try(info, n, ctx)
            elif isinstance(n, (ast.Global, ast.Nonlocal,
                                ast.Yield, ast.YieldFrom, ast.Await,
                                ast.Import, ast.ImportFrom)):
                self.diags.add(
                    OUT_OF_DIALECT, info, n, ctx,
                    f"{type(n).__name__} in interpretation code is "
                    f"outside the dialect")
            elif isinstance(n, (ast.Set, ast.SetComp)):
                self.diags.add(
                    NOT_IMPLEMENTED, info, n, ctx,
                    f"{type(n).__name__}: not yet implemented in "
                    f"this build (containers per DESIGN.md Grill 6 "
                    f"cover list/dict literals)")

    def _check_chain(self, plan, n, ctx):
        """Validate s.<a>.<b> where a is a subcomponent or typed field."""
        info = plan.info
        a, b = n.value.attr, n.attr
        if a in plan.sub_plans:
            sub = plan.sub_plans[a]
            sub_known = ({f for f, _ in sub.info.fields}
                         | set(sub.info.interfaces)
                         | set(sub.info.caller_ports)
                         | set(sub.info.constants)
                         | set(sub.info.helper_aliases)
                         | set(sub.info.closures)
                         | set(sub.backref_fields)
                         | set(sub.backref_tuples)
                         | set(sub.info.subcomponents)
                         | set(sub.aliases) | {"reset"})
            if b not in sub_known:
                self.diags.add(
                    ERROR, info, n, ctx,
                    f"s.{a}.{b} is not a member of "
                    f"{sub.info.cls_name}")
        elif a in plan.field_types:
            t = plan.field_types[a]
            if t[0] == "optional":
                t = t[1]
            if t[0] == "dataclass":
                dc = self.tr.dataclasses.get(t[1])
                if dc is not None:
                    dc_known = {f for f, _, _ in dc.fields} \
                        | set(dc.methods)
                    if b not in dc_known:
                        self.diags.add(
                            ERROR, info, n, ctx,
                            f"s.{a}.{b} is not a member of {t[1]}")
            elif t[0] in ("list", "dict"):
                if b not in CONTAINER_METHODS:
                    self.diags.add(
                        ERROR, info, n, ctx,
                        f"s.{a}.{b}: not a container operation the "
                        f"dialect maps (DESIGN.md Grill 6)")

    def scan_dc_body(self, dc, root, ctx):
        info = dc  # DataclassInfo has model_line/source_text/file
        fields = {f for f, _, _ in dc.fields} | set(dc.methods)
        body_locals = assigned_names(root) | \
            {a.arg for a in root.args.args}
        module_names = set(dc.module.__dict__)
        for n in ast.walk(root):
            if isinstance(n, ast.Attribute) \
                    and isinstance(n.value, ast.Name) \
                    and n.value.id == "self":
                if n.attr not in fields:
                    self.diags.add(
                        ERROR, info, n, ctx,
                        f"self.{n.attr} is not a field or method of "
                        f"{dc.name}")
            elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                nm = n.id
                if nm in ("self",) or nm in body_locals \
                        or nm in BUILTINS_OK or nm in module_names \
                        or id(n) in self._resolved_names:
                    pass
                else:
                    self.diags.add(
                        ERROR, info, n, ctx,
                        f"unknown name {nm!r} in dataclass method")
            elif isinstance(n, ast.Try):
                self._check_try(info, n, ctx)
            elif isinstance(n, (ast.Global, ast.Yield,
                                ast.Import, ast.ImportFrom)):
                self.diags.add(
                    OUT_OF_DIALECT, info, n, ctx,
                    f"{type(n).__name__} in a dataclass method is "
                    f"outside the dialect")

    def scan_module_body(self, info, root, ctx):
        """Dialect scan of an extracted module-level helper body
        (cluster 4): the Grill 8 purity rule is this scan - no s,
        no dynamic calls, and nested module calls must themselves
        resolve to extracted helpers."""
        body_locals = assigned_names(root) | \
            {a.arg for a in root.args.args} | \
            {a.arg for a in root.args.kwonlyargs} | \
            {n.name for n in ast.walk(root)
             if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        module_names = info.module_names()
        for n in ast.walk(root):
            if isinstance(n, ast.Call) \
                    and isinstance(n.func, ast.Name):
                fn = n.func.id
                if fn in DYNAMIC_CALLS:
                    if fn in ("getattr", "hasattr") \
                            and id(n) in self._resolved:
                        pass  # statically resolved: direct access
                    else:
                        self.diags.add(
                            OUT_OF_DIALECT, info, n, ctx,
                            f"call to {fn}(): dynamic Python - "
                            f"the dialect excludes it (DESIGN.md "
                            f"Grill 8: reachable code must be pure "
                            f"over dialect types)")
                elif fn in BUILTINS_OK or fn in EXCEPTION_NAMES \
                        or fn in self.tr.dataclasses:
                    pass
                elif fn in module_names:
                    obj = info.module_lookup(fn)
                    if not isinstance(obj, type):
                        key = self.tr.module_func_key(
                            obj, info.module)
                        if key is None \
                                or key not in self.tr.module_helpers:
                            self.diags.add(
                                NOT_IMPLEMENTED, info, n, ctx,
                                f"call to module-level function "
                                f"{fn}(): not extractable as a "
                                f"helper - outside the model's "
                                f"source tree, or not a plain "
                                f"function")
                elif fn not in body_locals:
                    self.diags.add(
                        ERROR, info, n, ctx,
                        f"call to unknown name {fn!r}")
            elif isinstance(n, ast.Name) \
                    and isinstance(n.ctx, ast.Load):
                nm = n.id
                if nm in body_locals or nm in BUILTINS_OK \
                        or nm in module_names \
                        or nm in self.tr.dataclasses \
                        or nm in EXCEPTION_NAMES \
                        or id(n) in self._resolved_names:
                    pass
                else:
                    self.diags.add(
                        ERROR, info, n, ctx,
                        f"unknown name {nm!r}: not a local, "
                        f"parameter, or module name")
            elif isinstance(n, ast.Lambda):
                self.diags.add(
                    OUT_OF_DIALECT, info, n, ctx,
                    "lambda in a helper body: the dialect "
                    "excludes anonymous functions in "
                    "interpretation code")
            elif isinstance(n, ast.Try):
                self._check_try(info, n, ctx)
            elif isinstance(n, (ast.Global, ast.Nonlocal,
                                ast.Yield, ast.YieldFrom, ast.Await,
                                ast.Import, ast.ImportFrom)):
                self.diags.add(
                    OUT_OF_DIALECT, info, n, ctx,
                    f"{type(n).__name__} in interpretation code "
                    f"is outside the dialect")
            elif isinstance(n, (ast.Set, ast.SetComp)):
                self.diags.add(
                    NOT_IMPLEMENTED, info, n, ctx,
                    f"{type(n).__name__}: not yet implemented in "
                    f"this build")


# ----------------------------------------------------------------------
# Rewriter: seams between the PyMTL3 surface and the Codon mirror
# ----------------------------------------------------------------------

class Rewriter(ast.NodeTransformer):
    def __init__(self, plan, init_mode=False, dc_info=None,
                 inf=None, dc_name=None, home=None):
        self.plan = plan
        self.info = plan.info if plan is not None else dc_info
        self.init_mode = init_mode
        self.inf = inf
        self.dc_name = dc_name
        self.home = home  # module the body was written in, for
                          # module-helper call resolution (cluster 4)
        self.env = None  # local types, seeded by begin_body
        self._r5uw = 0  # R-5 (f2) unwrap-temp counter
        self._r5_hoist = None  # R-5 (f2) hoisted unwrap bindings
        self._opt_guards = []  # REM-6 (mechanism F): the
                               # `is not None` guards enclosing
                               # the statement being visited,
                               # innermost last; each entry is
                               # {"dump": ast.dump of the guarded
                               # expression, "poisoned": bool} -
                               # poisoned once a statement writes
                               # the guarded chain, after which
                               # the guard proves nothing
        self._tup_conv = None  # REM-6 (mechanism G): the
                               # (original, de-Optional'd)
                               # return types when the body
                               # being rewritten belongs to a
                               # converted tuple-return helper
        # closure name -> interface name (for bare calls to methods)
        self.closure_ifc = {}
        if plan is not None:
            for ifc, (mref, rref, _) in self.info.interfaces.items():
                for ref in (mref, rref):
                    if ref and ref[0] == "fn":
                        self.closure_ifc[ref[1]] = ifc

    # -- constant folding ---------------------------------------------------

    def _try_fold(self, node):
        """Fold module-rooted constant expressions (enum members,
        class constants of other classes, params-module values)."""
        root = node
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in ("int", "bool", "str") \
                and len(node.args) == 1:
            root = node.args[0]
        while isinstance(root, (ast.Attribute,)):
            root = root.value
        if isinstance(node, ast.Call):
            root = node.func
            while isinstance(root, ast.Attribute):
                root = root.value
        if not isinstance(root, ast.Name):
            return None
        if root.id == "s" or root.id not in self.info.module_names():
            return None
        obj = self.info.module_lookup(root.id)
        if not (isinstance(obj, type)
                or isinstance(obj, type(sys))):
            return None
        for n in ast.walk(node):
            if not isinstance(n, (ast.Attribute, ast.Name, ast.Call,
                                  ast.Constant, ast.Load)):
                return None
            if isinstance(n, ast.Call) and not (
                    isinstance(n.func, ast.Name)
                    and n.func.id in ("int", "bool", "str")):
                return None
        try:
            v = eval(compile(ast.Expression(node), "<fold>", "eval"),
                     self.info.merged_namespace())
        except Exception:
            return None
        if isinstance(v, enum_mod.Enum):
            # REM-7 (mechanism L): a plain-Enum member (RAS's
            # RASOpType is the tree's lone component case). The
            # member's repr is not Codon syntax and the enum
            # class is not emitted, so fold to the member's
            # VALUE and let the scalar arms below judge it;
            # IntEnum members never reach here (they are ints
            # already). A member whose value is not a foldable
            # scalar falls through to the verbatim return.
            v = v.value
        if isinstance(v, bool):
            return ast.Constant(value=v)
        if isinstance(v, int):
            # int() strips IntEnum: a plain literal, not the member
            # (whose repr is not valid Codon syntax).
            return ast.Constant(value=int(v))
        if isinstance(v, str):
            return ast.Constant(value=v)
        return None

    # -- introspection rewriting --------------------------------------
    #
    # With an Inference and a seeded body environment, a resolvable
    # getattr/hasattr (see Inference.resolve_introspection) becomes
    # a direct attribute access, a constant, or the default
    # expression. The environment tracks local types in statement
    # order, mirroring the Scanner's exemption walk so a site is
    # rewritten exactly when it was exempted.

    def begin_body(self, node, arg_types):
        if self.inf is None:
            return
        self._tup_conv = self.inf.tuple_conv.get(id(node))
        self.env = {}
        # The receiver pairing rule (REM-2, as in
        # Inference.process_body): arg_types excludes a
        # leading receiver named s / self for component
        # bodies, so the env pairs parameters with their
        # types only after skipping it - at baseline a
        # component body's env bound every parameter to the
        # NEXT parameter's type, and emission-time decisions
        # (narrowing, Optional handling) read the neighbour's
        # type for each parameter. A module helper's types
        # carry every parameter (plan is None there), so its
        # env keeps offset 0.
        offset = 1 if node.args.args \
            and node.args.args[0].arg in ("s", "self") \
            and (self.dc_name is not None
                 or self.plan is not None) else 0
        if self.dc_name is not None:
            self.env["self"] = ("dataclass", self.dc_name)
        elif offset and self.plan is not None:
            self.env[node.args.args[0].arg] = \
                ("component", self.plan.key)
        argnames = [a.arg for a in node.args.args[offset:]] + \
            [a.arg for a in node.args.kwonlyargs]
        ats = arg_types or []
        for i, an in enumerate(argnames):
            self.env[an] = ats[i] if i < len(ats) else UNKNOWN

    def _bind_env(self, tgt, t):
        if isinstance(tgt, ast.Name):
            self.env[tgt.id] = t
        elif isinstance(tgt, (ast.Tuple, ast.List)):
            elems = t[1] if t[0] == "tuple" else ()
            for i, e in enumerate(tgt.elts):
                self._bind_env(
                    e, elems[i] if i < len(elems) else UNKNOWN)

    def _env_type(self, expr):
        try:
            return self.inf.expr_type(expr, self.plan, self.env)
        except Exception:
            return UNKNOWN

    def visit_FunctionDef(self, node):
        if self.env is None:
            return self.generic_visit(node)
        outer = self.env
        outer_conv = self._tup_conv
        # A nested function's returns are its own: the
        # mechanism-G conversion of the enclosing body does
        # not reach into it (nor it into the enclosing one).
        self._tup_conv = self.inf.tuple_conv.get(id(node)) \
            if self.inf is not None else None
        node.decorator_list = [self.visit(d)
                               for d in node.decorator_list]
        node.args = self.visit(node.args)
        inner = dict(outer)
        a = node.args
        for arg in list(a.args) + list(a.kwonlyargs):
            inner[arg.arg] = UNKNOWN
        if a.vararg:
            inner[a.vararg.arg] = UNKNOWN
        if a.kwarg:
            inner[a.kwarg.arg] = UNKNOWN
        self.env = inner
        node.body = [self.visit(b) for b in node.body]
        self.env = outer
        self._tup_conv = outer_conv
        return node

    def visit_Lambda(self, node):
        if self.env is None:
            return self.generic_visit(node)
        outer = self.env
        outer_conv = self._tup_conv
        outer_hoist = self._r5_hoist
        # B7 (T-c): a hoist registered inside a lambda body
        # would be drained ahead of the DEFINING statement,
        # capturing the value at definition time; the hoist
        # context does not cross the lambda boundary.
        self._r5_hoist = None
        self._tup_conv = None
        node.args = self.visit(node.args)
        inner = dict(outer)
        a = node.args
        for arg in list(a.args) + list(a.kwonlyargs):
            inner[arg.arg] = UNKNOWN
        if a.vararg:
            inner[a.vararg.arg] = UNKNOWN
        if a.kwarg:
            inner[a.kwarg.arg] = UNKNOWN
        self.env = inner
        node.body = self.visit(node.body)
        self.env = outer
        self._tup_conv = outer_conv
        self._r5_hoist = outer_hoist
        return node

    def visit_Try(self, node):
        # Cluster (7): Codon rejects tuple handlers, so
        # `except (A, B):` expands to one handler per type, each
        # with its own deep copy of the handler body.
        handlers = []
        for h in node.handlers:
            if isinstance(h.type, ast.Tuple) and h.type.elts:
                for i, e in enumerate(h.type.elts):
                    hh = h if i == 0 else copy.deepcopy(h)
                    hh.type = e if i == 0 else copy.deepcopy(e)
                    handlers.append(hh)
            else:
                handlers.append(h)
        node.handlers = handlers
        if self.env is None:
            return self.generic_visit(node)
        node.body = [self.visit(b) for b in node.body]
        for h in node.handlers:
            if h.name:
                self.env[h.name] = UNKNOWN
            h.body = [self.visit(b) for b in h.body]
        node.orelse = [self.visit(b) for b in node.orelse]
        node.finalbody = [self.visit(b) for b in node.finalbody]
        return node

    def visit_AugAssign(self, node):
        node = self.generic_visit(node)
        self._note_guard_writes([node.target])
        if isinstance(node.op, ast.MatMult):
            # PyMTL3's @= in update blocks is plain sequential
            # assignment to a signal; Codon has no such operator.
            out = ast.Assign(
                targets=[node.target],
                value=self._bits_wrap(node.target, node.value))
            return ast.copy_location(out, node)
        return node

    def visit_For(self, node):
        unrolled = self._try_unroll_list_iter(node)
        if unrolled is not None:
            return unrolled
        unrolled = self._try_unroll_list_loop(node)
        if unrolled is not None:
            return unrolled
        if self.env is None:
            return self.generic_visit(node)
        node.iter = self.visit(node.iter)
        it_t = self._env_type(node.iter)
        elem = it_t[1] if it_t[0] in ("list", "tuple") else UNKNOWN
        self._bind_env(node.target, elem)
        node.target = self.visit(node.target)
        node.body = [self.visit(b) for b in node.body]
        node.orelse = [self.visit(b) for b in node.orelse]
        return node

    def visit_ListComp(self, node):
        return self._visit_comp(node, ast.ListComp)

    def visit_GeneratorExp(self, node):
        # Materialize: every dialect consumer of a genexp (sum,
        # tuple, list, assignment, return) fully consumes it, and
        # Codon list comprehensions carry the same semantics.
        return self._visit_comp(node, ast.ListComp)

    def visit_DictComp(self, node):
        return self._visit_comp(node, ast.DictComp)

    def _visit_comp(self, node, kind):
        gens = []
        if self.env is None or self.inf is None:
            for g in node.generators:
                g.iter = self.visit(g.iter)
                g.target = self.visit(g.target)
                g.ifs = [self.visit(i) for i in g.ifs]
                gens.append(g)
            if kind is ast.DictComp:
                out = ast.DictComp(
                    key=self.visit(node.key),
                    value=self.visit(node.value), generators=gens)
            else:
                out = ast.ListComp(elt=self.visit(node.elt),
                                   generators=gens)
            return ast.copy_location(out, node)
        outer = self.env
        self.env = dict(outer)
        try:
            for g in node.generators:
                g.iter = self.visit(g.iter)
                elem = self.inf._iter_elem_type(
                    g.iter, self.plan, self.env)
                bind_type_env(g.target, elem, self.env)
                g.target = self.visit(g.target)
                g.ifs = [self.visit(i) for i in g.ifs]
                gens.append(g)
            if kind is ast.DictComp:
                out = ast.DictComp(key=self.visit(node.key),
                                   value=self.visit(node.value),
                                   generators=gens)
            else:
                out = ast.ListComp(elt=self.visit(node.elt),
                                   generators=gens)
        finally:
            self.env = outer
        return ast.copy_location(out, node)

    def visit_AnnAssign(self, node):
        node = self.generic_visit(node)
        self._note_guard_writes([node.target])
        if self.env is not None and node.value is not None:
            self._bind_env(node.target, self._env_type(node.value))
        return node

    # -- REM-6 (mechanism F): guarded unpack of Optional[Tuple]
    #
    # `victim, entry = s._next_fill` under an `is not None`
    # guard on the same expression does not narrow in Codon:
    # the tuple unpack of an Optional[Tuple[...]] value fails
    # realization ('expected iterable expression' over the
    # _unpack of the Optional). Indexed extraction under the
    # guard is the legal shape (BL-4's (c) finding): the
    # guarded expression is read per element, and Codon's
    # flow narrowing covers each read. The Rewriter tracks
    # the enclosing guards (visit_If) and rewrites a matching
    # unpack into per-element indexed assignments. The guard
    # is poisoned by any intervening write to the guarded
    # chain - after a write, the value the guard tested is
    # gone and the rewrite would extract from the new value
    # under a stale proof. Only read-only value expressions
    # (name / attribute / subscript chains) rewrite: anything
    # else would be evaluated once per element.

    def visit_If(self, node):
        node.test = self.visit(node.test)
        guard = None
        t = node.test
        if isinstance(t, ast.Compare) and len(t.ops) == 1 \
                and isinstance(t.ops[0], ast.IsNot) \
                and len(t.comparators) == 1 \
                and isinstance(t.comparators[0], ast.Constant) \
                and t.comparators[0].value is None:
            guard = {"dump": ast.dump(t.left), "poisoned": False}
            self._opt_guards.append(guard)
        try:
            body = []
            for b in node.body:
                r = self.visit(b)
                if isinstance(r, list):
                    body.extend(r)
                elif r is not None:
                    body.append(r)
            node.body = body
        finally:
            if guard is not None:
                self._opt_guards.pop()
        orelse = []
        for b in node.orelse:
            r = self.visit(b)
            if isinstance(r, list):
                orelse.extend(r)
            elif r is not None:
                orelse.append(r)
        node.orelse = orelse
        return node

    def _note_guard_writes(self, targets):
        """Poison every active guard whose expression a store
        target names: the guarded value may have changed, so
        the guard no longer proves the chain non-None."""
        if not self._opt_guards:
            return
        dumps = set()
        for tgt in targets:
            for n in ast.walk(tgt):
                if isinstance(n, (ast.Attribute, ast.Name,
                                  ast.Subscript)):
                    dumps.add(ast.dump(n))
        for g in self._opt_guards:
            if g["dump"] in dumps:
                g["poisoned"] = True

    def _try_guarded_unpack(self, node):
        """The indexed-extraction rewrite of one unpack
        assignment, or None when the statement is not the
        mechanism-F shape: a single tuple/list target, a
        read-only value whose type is Optional[Tuple[...]]
        of matching arity, and an unpoisoned `is not None`
        guard over the same expression enclosing it."""
        if self.inf is None or len(node.targets) != 1:
            return None
        tgt = node.targets[0]
        if not isinstance(tgt, (ast.Tuple, ast.List)) \
                or not tgt.elts:
            return None
        if not self._readonly_expr(node.value):
            return None
        vt = self._env_type(node.value)
        if vt[0] != "optional" or vt[1][0] != "tuple":
            return None
        elems = vt[1][1]
        if len(elems) != len(tgt.elts):
            return None
        dump = ast.dump(node.value)
        for g in reversed(self._opt_guards):
            if g["dump"] == dump and not g["poisoned"]:
                break
        else:
            return None
        out = []
        self._emit_unpack(tgt, node.value, vt[1], out, node)
        if self.env is not None:
            self._bind_env(tgt, vt[1])
        return out

    def _emit_unpack(self, tgt, base, tuple_type, out, srcline):
        for i, e in enumerate(tgt.elts):
            sub = ast.Subscript(
                value=copy.deepcopy(base),
                slice=ast.Constant(value=i), ctx=ast.Load())
            ast.copy_location(sub, srcline)
            if isinstance(e, (ast.Tuple, ast.List)) \
                    and i < len(tuple_type[1]) \
                    and tuple_type[1][i][0] == "tuple":
                self._emit_unpack(e, sub, tuple_type[1][i],
                                  out, srcline)
            else:
                a = ast.Assign(targets=[e], value=sub)
                ast.copy_location(a, srcline)
                out.append(a)

    # -- REM-6 (mechanism G): sentinel returns ---------------
    #
    # When Inference._tuple_return_pass converts a helper's
    # tuple return (Inference.tuple_conv, keyed by the
    # FunctionDef node begin_body was called with), the
    # signature carries the de-Optional'd type and the body's
    # None elements at Optional positions become the sentinel
    # zero of the element type - the value the discriminant
    # branches never read. Other returns (a wrapper's
    # forwarding call above all) pass through untouched.

    def visit_Return(self, node):
        node = self.generic_visit(node)
        spec = self._tup_conv
        if spec is not None and node.value is not None \
                and isinstance(node.value, ast.Tuple):
            orig, new = spec
            node.value = self._rewrite_tuple_return(
                node.value, orig, new)
        return node

    def _rewrite_tuple_return(self, tup, orig_t, new_t):
        elts = [self._rewrite_return_elem(e, ot, nt)
                for e, ot, nt in zip(tup.elts, orig_t[1],
                                     new_t[1])]
        out = ast.Tuple(elts=elts, ctx=ast.Load())
        return ast.copy_location(out, tup)

    def _rewrite_return_elem(self, expr, orig_t, new_t):
        if orig_t[0] == "optional":
            if isinstance(expr, ast.Constant) \
                    and expr.value is None:
                text = zero_value(new_t)
                if new_t[0] == "tuple" and len(new_t[1]) == 1:
                    # zero_value renders a 1-tuple as "(0)",
                    # which parses as the element itself.
                    text = text[:-1] + ",)"
                return ast.parse(text, mode="eval").body
            return expr
        if orig_t[0] == "tuple" \
                and isinstance(expr, ast.Tuple) \
                and len(expr.elts) == len(orig_t[1]):
            return self._rewrite_tuple_return(expr, orig_t,
                                              new_t)
        return expr

    # -- visitors -------------------------------------------------------------

    def visit_Assign(self, node):
        node = self.generic_visit(node)
        unpacked = self._try_guarded_unpack(node)
        if unpacked is not None:
            return unpacked
        self._note_guard_writes(node.targets)
        # Optional promotion: Python lets a List[X] value fill a
        # List[Optional[X]] field; Codon has no list covariance, so
        # wrap replicated/literal elements explicitly. Applies to
        # construct init and to body assignments alike (reset arms
        # rebuild storage lists the same way construct does).
        if self.plan is not None and len(node.targets) == 1 \
                and is_s_attr(node.targets[0]):
            ft = self.plan.field_types.get(node.targets[0].attr,
                                           UNKNOWN)
            if ft[0] == "list" and ft[1][0] == "optional":
                inner = ft[1][1]
                v = node.value
                if isinstance(v, ast.BinOp) \
                        and isinstance(v.op, ast.Mult) \
                        and isinstance(v.left, ast.List) \
                        and len(v.left.elts) == 1 \
                        and not (isinstance(v.left.elts[0], ast.Constant)
                                 and v.left.elts[0].value is None):
                    v.left.elts[0] = _optional_wrap(
                        inner, v.left.elts[0])
                elif isinstance(v, ast.List):
                    v.elts = [
                        e if (isinstance(e, ast.Constant)
                              and e.value is None)
                        else _optional_wrap(inner, e)
                        for e in v.elts]
                elif isinstance(v, ast.ListComp) \
                        and not (isinstance(v.elt, ast.Constant)
                                 and v.elt.value is None):
                    v.elt = _optional_wrap(inner, v.elt)
                else:
                    vt = UNKNOWN
                    if self.inf is not None:
                        try:
                            vt = self.inf.expr_type(
                                v, self.plan, self.env or {})
                        except Exception:
                            vt = UNKNOWN
                    elif isinstance(v, ast.Call) \
                            and isinstance(v.func, ast.Attribute) \
                            and is_s_attr(v.func):
                        # Init-path rewriting has no Inference;
                        # read the callee's recorded return type.
                        nm = v.func.attr
                        if nm in self.plan.helper_sigs:
                            vt = self.plan.helper_sigs[nm][1]
                        elif nm in self.plan.method_sigs:
                            vt = self.plan.method_sigs[nm][1]
                    if vt[0] == "list" and vt[1] == inner:
                        tmp = ast.Name(id="_promoted_elem",
                                       ctx=ast.Load())
                        node.value = ast.ListComp(
                            elt=_optional_wrap(inner, tmp),
                            generators=[ast.comprehension(
                                target=ast.Name(
                                    id="_promoted_elem",
                                    ctx=ast.Store()),
                                iter=v, ifs=[], is_async=0)])
        # L5: a Bits-typed field driven by an int/bool value
        # takes the UInt wrap at block writes (see _bits_wrap).
        if len(node.targets) == 1:
            node.value = self._bits_wrap(node.targets[0],
                                         node.value)
        # R-5 (f2): a tuple-shaped value assigned to a converted
        # (bare-tuple -> list) dataclass field becomes its list
        # shape. The target's base type comes from the body
        # environment; an undetermined base means no rewrite.
        hoisted = None
        if self.inf is not None:
            for tgt in node.targets:
                conv = self._converted_field(tgt)
                if conv is not None:
                    self._r5_hoist = []
                    node.value = self._rewrite_converted_value(
                        node.value,
                        self.inf.converted_dc_fields[conv],
                        hoist=True)
                    hoisted = self._r5_hoist
                    self._r5_hoist = None
                    break
        if self.env is not None:
            t = self._env_type(node.value)
            for tgt in node.targets:
                self._bind_env(tgt, t)
            # A subscript write into a local list refines the
            # local's element type in this walk too - the same
            # rule Inference._bind_target applies in its own
            # passes. Without it the walk keeps a None seed's
            # NONE_T element for the whole body, and emission-
            # time decisions that read the element type (the
            # R-5 unwrap at an append of the seeded list's
            # elements, guarded by an is-not-None check Codon
            # cannot narrow through a subscript) never engage:
            # Commit's _companion, seeded [None] * n and filled
            # from the divert sink, appended into the resolve
            # backlog (B7 (T-c)).
            for tgt in node.targets:
                if isinstance(tgt, ast.Subscript) \
                        and isinstance(tgt.value, ast.Name):
                    cur = self.env.get(tgt.value.id, UNKNOWN)
                    if cur[0] == "list":
                        u = unify(cur[1], t)
                        if u != UNKNOWN and u != cur[1]:
                            self.env[tgt.value.id] = ("list", u)
        if hoisted:
            return self._r5_prefix(hoisted) + [node]
        return node

    def _bits_wrap(self, target, value):
        """L5: a Bits-typed (UInt[k]) plan field driven by an
        int/bool value takes the field-table writer's own wrap
        ({path} = UInt[k]({val}), the collect_leaves write form)
        at block writes too. The Rewriter otherwise emits model
        assignments bare, so an int local driving a Bits1
        OutPort (L1DCacheCL's sbuf_empty) failed realization
        ('int' does not match expected type 'UInt[1]'). The
        model form is idiomatic PyMTL3 - no CL model in the
        tree constructs Bits values inside update blocks - so
        the conversion belongs to the emission, confined to
        UInt targets: the wrap fires only when the target's
        plan type is bits (or optional bits) and the value's
        inferred type is int/bool; a value already bits-typed,
        or of undetermined type, is left bare."""
        if self.plan is None or not is_s_attr(target):
            return value
        ft = self.plan.field_types.get(target.attr, UNKNOWN)
        if ft[0] == "optional":
            ft = ft[1]
        if ft[0] != "bits":
            return value
        if isinstance(value, ast.Constant) \
                and isinstance(value.value, (int, bool)):
            vt = BOOL if isinstance(value.value, bool) else INT
        elif self.inf is not None:
            vt = self._env_type(value)
        else:
            vt = UNKNOWN
        if vt[0] not in ("int", "bool"):
            return value
        out = ast.Call(
            func=ast.Subscript(
                value=ast.Name(id="UInt", ctx=ast.Load()),
                slice=ast.Constant(value=ft[1]), ctx=ast.Load()),
            args=[value], keywords=[])
        return ast.copy_location(out, value)

    def _r5_prefix(self, hoisted):
        """The typed-temporary bindings a drained hoist set
        emits ahead of its statement (R-5 f2's AnnAssign form:
        an annotated assignment from Optional[et] is Codon's
        implicit unwrap)."""
        pre = []
        for tmp, et, elt in hoisted:
            pre.append(ast.AnnAssign(
                target=ast.Name(id=tmp, ctx=ast.Store()),
                annotation=ast.parse(codon_type(et),
                                     mode="eval").body,
                value=elt, simple=1))
        return pre

    def _converted_field(self, node):
        """(dc name, field) when node is an attribute naming a
        dataclass field re-represented as a list (R-5, f2), else
        None. The base's type comes from the body environment;
        where it cannot be determined, no rewrite happens."""
        if self.inf is None or not isinstance(node, ast.Attribute):
            return None
        bt = self._env_type(node.value)
        if bt[0] == "optional":
            bt = bt[1]
        if bt[0] != "dataclass":
            return None
        key = (bt[1], node.attr)
        return key if key in self.inf.converted_dc_fields else None

    def _rewrite_converted_value(self, node, et=None, hoist=False):
        """Rewrite a tuple-shaped value bound for a converted
        (bare-tuple -> list) dataclass field: a tuple literal
        becomes a list literal with the same elements, a
        concatenation converts its tuple-literal operands, and
        tuple(<list>) drops the wrapper (the value already is
        the list). Any other shape passes through - reads,
        slices and self-assignments of the field need no
        conversion. A literal element whose own type is
        Optional[et] - the field's element type et - sits
        under the model's None guard in the source, but Codon
        does not narrow a local into a list literal's element
        type (probe-verified for every guard shape, and for
        conditional expressions, whose type is the join), so
        in an assignment the element is hoisted into a typed
        temporary just before the statement - an annotated
        assignment from Optional[et] is Codon's implicit
        unwrap, probe-verified with and without a guard."""
        if isinstance(node, ast.Tuple):
            return ast.List(
                elts=[self._hoist_converted_elt(e, et)
                      if hoist else e for e in node.elts],
                ctx=ast.Load())
        if isinstance(node, ast.BinOp) \
                and isinstance(node.op, ast.Add):
            if isinstance(node.left, ast.Tuple):
                node.left = self._rewrite_converted_value(
                    node.left, et, hoist)
            if isinstance(node.right, ast.Tuple):
                node.right = self._rewrite_converted_value(
                    node.right, et, hoist)
            return node
        if isinstance(node, ast.Call) \
                and isinstance(node.func, ast.Name) \
                and node.func.id == "tuple" \
                and len(node.args) == 1 and not node.keywords:
            return node.args[0]
        return node

    def _readonly_expr(self, node):
        if isinstance(node, (ast.Name, ast.Constant)):
            return True
        if isinstance(node, ast.Attribute):
            return self._readonly_expr(node.value)
        if isinstance(node, ast.Subscript):
            return (self._readonly_expr(node.value)
                    and self._readonly_expr(node.slice))
        return False

    def _hoist_converted_elt(self, elt, et):
        """Register a hoisted typed temporary for an
        Optional[et]-typed literal element and return the
        temporary's name node; the caller (visit_Assign)
        emits the bindings ahead of the statement. Elements
        of any other type, and non-read-only expressions
        (whose re-evaluation order a hoist could disturb -
        none in-tree), pass through unchanged."""
        if et is None or self._r5_hoist is None \
                or not self._readonly_expr(elt):
            return elt
        if self._env_type(elt) != ("optional", et):
            return elt
        self._r5uw += 1
        tmp = f"_r5uw{self._r5uw}"
        self._r5_hoist.append((tmp, et, elt))
        if self.env is not None:
            self.env[tmp] = et
        return ast.Name(id=tmp, ctx=ast.Load())

    def visit_Expr(self, node):
        # B7 (T-c): an .append(...) of a tuple literal into a
        # List[Tuple[...]] registers unwrap hoists while its
        # call is visited; drain them ahead of the statement -
        # the visit_Assign R-5 pattern at expression-statement
        # scope (all four in-tree append sites are bare
        # expression statements).
        if self._r5_hoist is not None:
            return self.generic_visit(node)
        self._r5_hoist = []
        node = self.generic_visit(node)
        hoisted = self._r5_hoist
        self._r5_hoist = None
        if hoisted:
            return self._r5_prefix(hoisted) + [node]
        return node

    def visit_Call(self, node):
        node = self.generic_visit(node)
        if isinstance(node.func, ast.Name) \
                and node.func.id == "VecValue" \
                and len(node.args) == 1 and not node.keywords \
                and _vec_call_fold_module(self.home):
            # V-2.5c: VecValue(x) -> Int[VLEN](x), the
            # compiled form of the widening conversion (the
            # annotation fold's call-form sibling, priced in
            # the V-2.5 program's R1).
            node.func = ast.Subscript(
                value=ast.Name(id="Int", ctx=ast.Load()),
                slice=ast.Constant(value=_vec_width()),
                ctx=ast.Load())
            return node
        if self.env is not None and self.plan is not None \
                and self.inf is not None:
            # B7 (T-c) completion: reverse flow for a plain local
            # list passed to a construct-local helper - the
            # callee's appends land in the caller's object, so
            # the parameter's known list type types the local in
            # this walk too (Inference._record_args applies the
            # same rule in its own passes). Without it a
            # divert-sink local keeps an UNKNOWN element here, a
            # None-seeded list written from the sink keeps a
            # NONE_T element, and the R-5 unwrap at a later
            # append of the seeded list's elements never
            # engages (Commit's _sink / _companion pair).
            hname = None
            if isinstance(node.func, ast.Attribute) \
                    and is_s_attr(node.func):
                hname = node.func.attr
            elif isinstance(node.func, ast.Name):
                hname = node.func.id
            if hname is not None \
                    and hname in self.plan.helper_sigs:
                hnode = self.plan.helpers().get(hname)
                if hnode is not None:
                    pnames = [a.arg for a in hnode.args.args]
                    if pnames and pnames[0] in ("s", "self"):
                        pnames = pnames[1:]
                    pnames += [a.arg for a in hnode.args.kwonlyargs]
                    pargs = self.plan.helper_sigs[hname][0]
                    pairs = list(zip(pnames, pargs,
                                     node.args + [None] * len(pnames)))
                    by_kw = {kw.arg: kw.value
                             for kw in node.keywords if kw.arg}
                    for pname, ptype, anode in pairs:
                        if anode is None:
                            anode = by_kw.get(pname)
                        if anode is None \
                                or not isinstance(anode, ast.Name):
                            continue
                        lt = ptype[1] if ptype[0] == "optional" \
                            else ptype
                        cur = self.env.get(anode.id, UNKNOWN)
                        if cur[0] == "list" and lt[0] == "list":
                            u = unify(cur, lt)
                            if u != UNKNOWN and u != cur:
                                self.env[anode.id] = u
        if self._r5_hoist is not None \
                and isinstance(node.func, ast.Attribute) \
                and node.func.attr == "append" \
                and len(node.args) == 1 and not node.keywords \
                and isinstance(node.args[0], ast.Tuple):
            # B7 (T-c): a tuple literal bound for a known
            # List[Tuple[...]] element type - an .append(...)
            # argument - hoists an Optional-typed element the
            # way a converted-field assignment does (the R-5
            # mechanism generalized from Assign targets to
            # append arguments): Codon does not narrow a
            # guarded local into a tuple literal's element
            # type either. _hoist_converted_elt passes every
            # element whose own type is not Optional[et]
            # through unchanged.
            rt = self._env_type(node.func.value)
            if rt[0] == "list" and rt[1][0] == "tuple":
                ets = rt[1][1]
                tup = node.args[0]
                if len(tup.elts) == len(ets):
                    tup.elts = [
                        self._hoist_converted_elt(e, et)
                        for e, et in zip(tup.elts, ets)]
        if self.inf is not None \
                and isinstance(node.func, ast.Name) \
                and node.func.id in self.inf.tr.dataclasses:
            # R-5 (f2): a tuple-shaped keyword value bound for a
            # converted dataclass field becomes its list shape.
            for kw in node.keywords:
                if kw.arg and (node.func.id, kw.arg) in \
                        self.inf.converted_dc_fields:
                    kw.value = self._rewrite_converted_value(
                        kw.value,
                        self.inf.converted_dc_fields[
                            (node.func.id, kw.arg)])
        if is_s_attr(node.func) \
                and node.func.attr in self.plan.callback_fields \
                and _callback_sig(self.plan, node.func.attr) is None:
            _holder, method = self.plan.callback_fields[node.func.attr]
            node.func = ast.Attribute(value=node.func, attr=method)
            return node
        if self.env is not None \
                and isinstance(node.func, ast.Name) \
                and node.func.id in ("getattr", "hasattr") \
                and len(node.args) >= 2:
            v = self.inf.resolve_introspection(
                node, self.plan, self.env, self.dc_name)
            if v is not None:
                if v[0] == "direct":
                    attr = ast.Attribute(
                        value=node.args[0], attr=node.args[1].value,
                        ctx=ast.Load())
                    return self.visit_Attribute(attr)
                if v[0] == "const":
                    return ast.Constant(value=v[2])
                if v[0] == "default":
                    return node.args[2]
        dyn = self._rewrite_dyn_getattr(node)
        if dyn is not None:
            return dyn
        folded = self._try_fold(node)
        if folded is not None:
            return folded
        if isinstance(node.func, ast.Name) \
                and node.func.id in ("tuple", "list") \
                and len(node.args) == 1 and not node.keywords \
                and isinstance(node.args[0], (ast.ListComp,
                                              ast.GeneratorExp)):
            # Codon rejects tuple(<comprehension over range>) and
            # tuple(<list comp>); the dialect materializes every
            # comprehension as a list (its consumers index, iterate
            # and take len only), so the wrapper drops out. The arg
            # was already visited by generic_visit above.
            return node.args[0]
        if isinstance(node.func, ast.Name) \
                and self.home is not None and self.inf is not None:
            obj = self.home.__dict__.get(node.func.id)
            if obj is None and self.info is not None:
                # COMPANION (link 8): a body inherited from a
                # base class resolves its bare names where it
                # was written - the base's module - not in the
                # emitting subclass's own module namespace (the
                # raw __dict__ above holds only the subclass's
                # own names, so an inherited call to a
                # base-module helper survived bare while its
                # def carries the mh_ prefix). info.
                # module_lookup walks the bases exactly so -
                # the same resolution Inference.
                # _module_helper_key already performs for
                # typing; emission now agrees with it.
                obj = self.info.module_lookup(node.func.id)
            key = self.inf.tr.module_func_key(obj, self.home)
            if key is not None \
                    and key in self.inf.tr.module_helpers:
                node.func = ast.Name(
                    id=self.inf.tr.module_helpers[key]["emit"],
                    ctx=ast.Load())
                return node
        func = node.func
        plan, info = self.plan, self.info
        if plan is None:
            return node
        if plan.ifc_arrays:
            rw_node = self._rewrite_ifc_call(node, plan)
            if rw_node is not None:
                # A pass lowering can land on a callee-array
                # element (the rewritten func is a subscripted
                # chain): lower that in turn.
                rw2 = self._rewrite_callee_call(rw_node, plan)
                if rw2 is not None:
                    return rw2
                # Or on a component-list element (a wired target
                # through a bank list): lower that in turn.
                rw3 = self._rewrite_component_list_call(rw_node, plan)
                return rw3 if rw3 is not None else rw_node
        rw_node = self._rewrite_callee_call(node, plan)
        if rw_node is not None:
            return rw_node
        rw_node = self._rewrite_component_list_call(node, plan)
        if rw_node is not None:
            return rw_node
        if isinstance(func, ast.Attribute) and is_s_attr(func):
            a = func.attr
            if a in info.connections:
                sub_attr, callee = info.connections[a]
                node.func = ast.Attribute(
                    value=ast.Attribute(
                        value=ast.Name(id="s", ctx=ast.Load()),
                        attr=sub_attr, ctx=ast.Load()),
                    attr=callee, ctx=ast.Load())
            elif a in plan.dropped_fields and plan.entry_type:
                node.func = ast.Name(id=plan.entry_type, ctx=ast.Load())
        elif isinstance(func, ast.Name):
            fn = func.id
            if fn in plan.gentime and plan.entry_type:
                node.func = ast.Name(id=plan.entry_type, ctx=ast.Load())
            elif fn in info.closures:
                target = self.closure_ifc.get(fn, fn)
                node.func = ast.Attribute(
                    value=ast.Name(id="s", ctx=ast.Load()),
                    attr=target, ctx=ast.Load())
        return node

    def _rewrite_ifc_call(self, node, plan):
        """Lower an interface-array call. A pass array rewrites to
        its wired target (the index passes through); a dispatch
        array rewrites to the generated _ifc_<name> helper, which
        selects the arm. A .rdy() call maps to the target's
        <callee>_rdy method."""
        func = node.func
        sub, rdy = None, False
        if isinstance(func, ast.Subscript):
            sub = func
        elif isinstance(func, ast.Attribute) and func.attr == "rdy" \
                and isinstance(func.value, ast.Subscript):
            sub, rdy = func.value, True
        if sub is None or not is_s_attr(sub.value) \
                or sub.value.attr not in plan.ifc_arrays:
            return None
        name = sub.value.attr
        arr = plan.ifc_arrays[name]
        if arr["kind"] == "pass":
            expr = _chain_ast(arr["template"], sub.slice)
            if rdy:
                if isinstance(expr, ast.Attribute):
                    expr.attr = expr.attr + "_rdy"
                else:
                    # The wired target is a callee-array element
                    # (the chain ends in a subscript): keep the
                    # .rdy form for the callee-array lowering,
                    # which maps it to <element>_rdy / the
                    # dispatcher's _rdy form.
                    expr = ast.Attribute(value=expr, attr="rdy",
                                         ctx=ast.Load())
                node.args, node.keywords = [], []
            node.func = expr
            return node
        helper = "_ifc_" + name + ("_rdy" if rdy else "")
        node.func = ast.Attribute(
            value=ast.Name(id="s", ctx=ast.Load()), attr=helper,
            ctx=ast.Load())
        node.args = [sub.slice] + (list(node.args) if not rdy else [])
        if rdy:
            node.keywords = []
        return node

    def _rewrite_callee_call(self, node, plan):
        """Lower a call reaching a callee-array element through a
        subscripted chain. A literal index rewrites to the
        element's own method (s.<sub>.<F>_<i>); a variable index
        rewrites to the owning component's generated dispatcher
        (_cal_<F>), with the indices flattened row-major into one
        linear index argument. A .rdy() call maps likewise to
        <element>_rdy / _cal_<F>_rdy."""
        got = _resolve_callee_chain(plan, node.func)
        if got is None:
            return None
        tplan, name, slices, rdy, arr = got
        parts = _callee_chain_parts(node.func)
        hops = parts[0]
        base = ast.Name(id="s", ctx=ast.Load())
        for hop in hops:
            base = ast.Attribute(value=base, attr=hop, ctx=ast.Load())
        if all(isinstance(sl, ast.Constant)
               and isinstance(sl.value, int) for sl in slices):
            idx = tuple(sl.value for sl in slices)
            ename = arr["elements"].get(idx)
            if ename is None:
                return None
            node.func = ast.Attribute(
                value=base, attr=ename + ("_rdy" if rdy else ""),
                ctx=ast.Load())
            if rdy:
                node.args, node.keywords = [], []
            return node
        counts = arr["counts"]
        lin = slices[0]
        for d in range(1, len(slices)):
            lin = ast.BinOp(
                left=ast.BinOp(left=lin, op=ast.Mult(),
                               right=ast.Constant(value=counts[d])),
                op=ast.Add(), right=slices[d])
        node.func = ast.Attribute(
            value=base, attr="_cal_" + name + ("_rdy" if rdy else ""),
            ctx=ast.Load())
        node.args = [lin] + (list(node.args) if not rdy else [])
        if rdy:
            node.keywords = []
        return node

    def _rewrite_dyn_getattr(self, node):
        """getattr(s, f"<pre>{<idx>}<suf>") naming a component-list
        element by its dynamic registration name (T2-b): the name
        is an alias of the element, so the call becomes the
        element reference s.<F>[<idx>] itself, and the ordinary
        subscript forms (literal lowering in visit_Attribute, the
        dispatcher in _rewrite_component_list_call) apply to
        whatever consumes it. Only the exact pattern recorded at
        classification matches - no other dynamic name resolves
        here, and the Scanner exempts precisely these calls."""
        if self.plan is None:
            return None
        dyn_map = {n: lst["dyn"] for n, lst in
                   self.plan.component_lists.items()
                   if lst.get("dyn")}
        if not dyn_map:
            return None
        got = _clist_dyn_getattr(node, dyn_map)
        if got is None:
            return None
        lname, idx = got
        return ast.Subscript(
            value=ast.Attribute(
                value=ast.Name(id="s", ctx=ast.Load()),
                attr=lname, ctx=ast.Load()),
            slice=idx, ctx=ast.Load())

    def _rewrite_component_list_call(self, node, plan):
        """Lower a call reaching a component-list element through
        a subscripted chain. A literal index rewrites to the
        element field's own method (s.<...>.<F>_<i>.<method>); a
        variable index rewrites to the owning component's
        generated dispatcher (_lst_<F>_<method>), which selects
        the element. A .rdy() call maps likewise to
        <method>_rdy / _lst_<F>_<method>_rdy (interface methods
        only - a helper has no rdy form)."""
        got = _resolve_component_chain(plan, node.func)
        if got is None:
            # visit_Attribute may already have lowered a literal
            # subscript to the element field (s.<F>_<i>.<method>):
            # that form is already correct for a plain call, but a
            # trailing .rdy() names no method on the element - the
            # element's rdy form is <method>_rdy.
            low = _resolve_lowered_component_chain(plan, node.func)
            if low is None:
                return None
            owner, name, _i, method, rdy, hops = low
            if not rdy:
                return None
            if method not in owner.component_lists[name] \
                    ["child"].info.interfaces:
                return None
            base = ast.Name(id="s", ctx=ast.Load())
            for hop in hops + [owner.component_lists[name]
                               ["elements"][_i]]:
                base = ast.Attribute(value=base, attr=hop,
                                     ctx=ast.Load())
            node.func = ast.Attribute(
                value=base, attr=method + "_rdy", ctx=ast.Load())
            node.args, node.keywords = [], []
            return node
        owner, name, slice_, method, rdy, hops = got
        lst = owner.component_lists[name]
        child = lst["child"]
        if rdy and method not in child.info.interfaces:
            return None
        base = ast.Name(id="s", ctx=ast.Load())
        for hop in hops[:-1]:
            base = ast.Attribute(value=base, attr=hop,
                                 ctx=ast.Load())
        if isinstance(slice_, ast.Constant) \
                and isinstance(slice_.value, int) \
                and not isinstance(slice_.value, bool):
            i = slice_.value
            if i < 0 or i >= lst["count"]:
                return None
            node.func = ast.Attribute(
                value=ast.Attribute(value=base,
                                    attr=lst["elements"][i],
                                    ctx=ast.Load()),
                attr=method + ("_rdy" if rdy else ""),
                ctx=ast.Load())
            if rdy:
                node.args, node.keywords = [], []
            return node
        node.func = ast.Attribute(
            value=base,
            attr=f"_lst_{name}_{method}" + ("_rdy" if rdy else ""),
            ctx=ast.Load())
        node.args = [slice_] + (list(node.args) if not rdy else [])
        if rdy:
            node.keywords = []
        return node

    def _lower_list_subscript(self, sub):
        """The element-field chain for a literal-index component-
        list subscript (s.<...>.<F>[<i>] -> s.<...>.<F>_<i>), or
        None for any other subscript."""
        if self.plan is None:
            return None
        got = _list_subscript_owner(self.plan, sub)
        if got is None:
            return None
        owner, name, hops = got
        sl = sub.slice
        if not (isinstance(sl, ast.Constant)
                and isinstance(sl.value, int)
                and not isinstance(sl.value, bool)):
            return None
        lst = owner.component_lists[name]
        if sl.value < 0 or sl.value >= lst["count"]:
            return None
        out = ast.Name(id="s", ctx=ast.Load())
        for hop in hops[:-1]:
            out = ast.Attribute(value=out, attr=hop, ctx=ast.Load())
        return ast.Attribute(value=out,
                             attr=lst["elements"][sl.value],
                             ctx=ast.Load())

    def _try_unroll_list_iter(self, node):
        """Unroll direct iteration over a component list (T2-b):
        for <x> in s.<F>: ... - Emitter.rewritten_body tagged the
        loops _clist_iter_loops qualifies (the variable is a pure
        element alias: every use an attribute base, no use outside
        the loop); each iteration is emitted with the alias
        replaced by the literal element reference, after which the
        ordinary literal-index forms apply."""
        if self.plan is None or self.init_mode:
            return None
        lname = getattr(node, "_clist_iter", None)
        if lname is None or lname not in self.plan.component_lists:
            return None
        lst = self.plan.component_lists[lname]
        var = node.target.id
        out = []
        for k in range(lst["count"]):
            sub = ast.Subscript(
                value=ast.Attribute(
                    value=ast.Name(id="s", ctx=ast.Load()),
                    attr=lname, ctx=ast.Load()),
                slice=ast.Constant(value=k), ctx=ast.Load())
            for stmt in node.body:
                st = _subst_iter_var(copy.deepcopy(stmt), var, sub)
                out.append(self.visit(st))
        return out

    def _try_unroll_list_loop(self, node):
        """Unroll a generation-time range loop whose body reaches
        a component-list element by the loop variable: the bound
        folds to a literal through the plan's bindings, and each
        iteration is emitted with the variable replaced by the
        literal index, after which the element forms are the
        ordinary literal-index forms. Returns the unrolled
        statement list, or None when the loop is not of this
        shape (the variable is rebound or captured inside the
        body, the bound does not fold, or no element access uses
        the variable)."""
        if self.plan is None or self.inf is None or self.init_mode:
            return None
        if node.orelse or not isinstance(node.target, ast.Name):
            return None
        it = node.iter
        if not (isinstance(it, ast.Call)
                and isinstance(it.func, ast.Name)
                and it.func.id == "range" and len(it.args) == 1):
            return None
        var = node.target.id
        bound = self.inf.tr._gentime_int(self.plan, it.args[0])
        if bound is None or bound <= 0 or bound > 64:
            return None

        def captured(n):
            if isinstance(n, ast.Name) and n.id == var \
                    and isinstance(n.ctx, ast.Store):
                return True
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef,
                              ast.Lambda, ast.ListComp, ast.SetComp,
                              ast.DictComp, ast.GeneratorExp)):
                return any(isinstance(x, ast.Name) and x.id == var
                           for x in ast.walk(n))
            return False

        uses = False
        for stmt in node.body:
            for n in ast.walk(stmt):
                if captured(n):
                    return None
                if isinstance(n, ast.Subscript) \
                        and isinstance(n.slice, ast.Name) \
                        and n.slice.id == var \
                        and _list_subscript_owner(self.plan, n) \
                        is not None:
                    uses = True
        if not uses:
            return None
        out = []
        for k in range(bound):
            for stmt in node.body:
                st = _substitute_index_var(copy.deepcopy(stmt),
                                           var, k)
                if st is None:
                    return None
                out.append(self.visit(st))
        return out

    def visit_Attribute(self, node):
        if isinstance(node.value, ast.Subscript):
            lowered = self._lower_list_subscript(node.value)
            if lowered is not None:
                node.value = lowered
        # REM-7 (mechanism L) guard: a constant chain whose
        # head is an attribute access ON a foldable member
        # (CboType.INVAL.value, the CacheCtrl shape) must
        # fold WHOLE, before the generic visit folds the
        # member itself and leaves the outer access
        # dangling on the folded constant (1 .value).
        # _try_fold accepts only pure Name/Attribute/cast
        # chains, where no child rewrite but the fold
        # itself applies, so folding before the descent
        # is the same fold the post-visit call performs
        # whenever it succeeds.
        folded = self._try_fold(node)
        if folded is not None:
            return folded
        node = self.generic_visit(node)
        if isinstance(node.value, ast.Subscript):
            # A rewrite below (the dynamic-name getattr, T2-b) may
            # have produced the element subscript during the
            # visit: lower a literal index the same way.
            lowered = self._lower_list_subscript(node.value)
            if lowered is not None:
                node.value = lowered
        folded = self._try_fold(node)
        if folded is not None:
            return folded
        plan, info = self.plan, self.info
        if plan is None:
            return node
        if is_s_attr(node) and node.attr in info.constants:
            return ast.Constant(value=info.constants[node.attr])
        if isinstance(node.value, ast.Attribute) \
                and is_s_attr(node.value):
            sub = plan.sub_plans.get(node.value.attr)
            if sub is not None and node.attr in sub.info.constants:
                return ast.Constant(
                    value=sub.info.constants[node.attr])
        if is_s_attr(node) and node.attr in info.helper_aliases:
            node.attr = info.helper_aliases[node.attr]
        if is_s_attr(node) and node.attr in plan.aliases:
            out = ast.Name(id="s", ctx=ast.Load())
            for hop in plan.aliases[node.attr]:
                out = ast.Attribute(value=out, attr=hop,
                                    ctx=ast.Load())
            return ast.copy_location(out, node)
        return node

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Load) \
                and node.id not in (self.env or {}):
            info = self.info
            if info is not None \
                    and node.id in info.module_names():
                obj = info.module_lookup(node.id)
                if literal_const(obj):
                    return ast.copy_location(literal_node(obj), node)
                if self.inf is not None:
                    # REM-4 (mechanism D): a materialized module
                    # dict/set constant (collect_module_consts)
                    # is referenced by its mc_ name - the bare
                    # name is defined nowhere in the engine.
                    ent = self.inf.tr.module_consts.get(
                        (info.module.__name__, node.id))
                    if ent is not None:
                        return ast.copy_location(
                            ast.Name(id=ent["emit"],
                                     ctx=ast.Load()), node)
                    # REM-4 (mechanism M): a module function in
                    # VALUE position (an entry factory passed by
                    # bare name) resolves to its mh_ helper name,
                    # exactly as the visit_Call arm resolves the
                    # same name in call position. A plan's
                    # promoted parameter of the same name keeps
                    # priority - in a body that name is the
                    # construct capture, not the module global.
                    if self.home is not None \
                            and (self.plan is None
                                 or node.id
                                 not in self.plan.promoted):
                        obj = self.home.__dict__.get(node.id)
                        if obj is None and self.info is not None:
                            # COMPANION (link 8): the value-
                            # position arm of the same
                            # resolution - an inherited body's
                            # bare helper name resolves through
                            # the bases (see visit_Call).
                            obj = self.info.module_lookup(
                                node.id)
                        if obj is not None:
                            key = self.inf.tr.module_func_key(
                                obj, self.home)
                            if key is not None and key in \
                                    self.inf.tr.module_helpers:
                                return ast.copy_location(
                                    ast.Name(
                                        id=self.inf.tr
                                        .module_helpers[key]
                                        ["emit"],
                                        ctx=ast.Load()), node)
        if self.plan is None:
            return node
        if isinstance(node.ctx, ast.Load) \
                and node.id in self.plan.promoted:
            return ast.Attribute(
                value=ast.Name(id="s", ctx=ast.Load()),
                attr=node.id, ctx=ast.Load())
        if self.init_mode and isinstance(node.ctx, ast.Store) \
                and node.id in self.plan.promoted:
            return ast.Attribute(
                value=ast.Name(id="s", ctx=ast.Load()),
                attr=node.id, ctx=ast.Store())
        return node


# ----------------------------------------------------------------------
# Schedules + reset coverage (Translator methods)
# ----------------------------------------------------------------------

def _tr_sched_owners(root_plan, dut):
    """Schedule pass 0 support: attribute every block function
    in the elaborated tree to its owning component instance,
    exactly.

    PyMTL3 assigns a construct-nested block onto its instance
    (s.up_commit = up_commit), so a walk of the tree recording
    callable attributes by identity attributes every such
    function with no heuristics. The walk also records each
    component's attribute path, recursing into lists/tuples/
    dicts of components: list-held children (the BTB banks) are
    components too - they simply have no plan, which is what
    makes them the warning residue in build_schedules.

    Returns (fn_owner, inst_path, plan_for): fn_owner maps
    id(fn) -> (instance, path); inst_path maps id(instance) ->
    path; plan_for(instance) -> Plan or None, resolved by the
    plan's own instance, then by attribute path through the plan
    tree, then by class (a config-absent child's plan is typed
    from an oracle instance of the same class - T1 - so instance
    identity alone cannot always find it)."""
    fn_owner = {}
    inst_path = {}

    def walk(inst, path):
        if id(inst) in inst_path:
            return
        inst_path[id(inst)] = path
        for nm, val in vars(inst).items():
            if callable(val) and not isinstance(val, Component):
                fn_owner.setdefault(id(val), (inst, path))
            if isinstance(val, Component):
                walk(val, f"{path}.{nm}")
            elif isinstance(val, (list, tuple)):
                for i, elt in enumerate(val):
                    if isinstance(elt, Component):
                        walk(elt, f"{path}.{nm}[{i}]")
            elif isinstance(val, dict):
                for k, elt in val.items():
                    if isinstance(elt, Component):
                        walk(elt, f"{path}.{nm}[{k!r}]")

    walk(dut, "")
    plans = list(root_plan.tr.plans.values())
    cache = {}

    def plan_for(inst):
        if id(inst) in cache:
            return cache[id(inst)]
        plan = None
        for p in plans:
            if p.instance is inst:
                plan = p
                break
        if plan is None:
            parts = [q for q in inst_path.get(id(inst), "").split(".")
                     if q]
            node = root_plan if parts else None
            for part in parts:
                if node is None or "[" in part:
                    node = None
                    break
                node = node.sub_plans.get(part)
            plan = node
        if plan is None:
            cands = [p for p in plans if p.info.cls is type(inst)]
            if len(cands) == 1:
                plan = cands[0]
        cache[id(inst)] = plan
        return plan

    return fn_owner, inst_path, plan_for


def _tr_sched_fn_owner(fn, fn_owner):
    """The component instance a schedule function belongs to:
    by attribute identity (construct-nested blocks), by __self__
    (bound methods - class-level @update models), or by the
    captured construct parameter s (a block closure's owner is
    the s it closes over). None when unattributable."""
    ent = fn_owner.get(id(fn))
    if ent is not None:
        return ent[0]
    self_obj = getattr(fn, "__self__", None)
    if isinstance(self_obj, Component):
        return self_obj
    closure = getattr(fn, "__closure__", None)
    if closure:
        for var, cell in zip(fn.__code__.co_freevars, closure):
            if var != "s":
                continue
            try:
                val = cell.cell_contents
            except ValueError:
                continue
            if isinstance(val, Component):
                return val
    return None


def _tr_owner_engine_path(root_plan, inst_path):
    """Translate an elaborated instance path ('' for the root,
    '.a.b[2].c') into the generated engine's access path
    ('.a.b_2.c'): a plain segment descends the plan tree's
    sub_plans; a name[i] segment resolves through the plan's
    component_lists to the element field the emitter declares.
    None when a segment cannot be translated (a dict-key
    segment, or a segment with no sub-plan): the caller then
    forms the legacy ownerless dispatch key."""
    if not inst_path:
        return ""
    node = root_plan
    out = []
    for part in inst_path.split("."):
        if not part:
            continue
        m = re.match(r"^([A-Za-z_]\w*)\[(\d+)\]$", part)
        if m is not None:
            lst = node.component_lists.get(m.group(1))
            if lst is None:
                return None
            i = int(m.group(2))
            if i >= len(lst["elements"]):
                return None
            seg = lst["elements"][i]
        elif "[" in part:
            return None
        else:
            seg = part
        node = node.sub_plans.get(seg)
        if node is None:
            return None
        out.append(seg)
    return "".join("." + s for s in out)


def _tr_build_schedules(self, root_plan, dut):
    sched = getattr(dut, "_sched", None)
    if sched is None or not hasattr(sched, "schedule_ff"):
        # Elaboration failed partway (already reported as an
        # elaboration diagnostic); there is no schedule to read.
        return False
    phases = [("ff", sched.schedule_ff),
              ("flip", sched.schedule_posedge_flip),
              ("update", sched.update_schedule)]
    self.block_ids = {}
    self.schedules = {}
    fn_owner, inst_path, plan_for = _tr_sched_owners(root_plan, dut)
    ok = True
    for phase, fns in phases:
        ids = []
        for idx, fn in enumerate(fns):
            nm = getattr(fn, "__name__", "?")
            key = None
            mod = getattr(fn, "__module__", None)
            owner = _tr_sched_fn_owner(fn, fn_owner)
            owner_plan = plan_for(owner) if owner is not None else None
            # Pass 0: ownership. The owner's own plan carries the
            # block - inherited blocks included, since extraction
            # merges base-construct statements into the subclass
            # plan - whatever module the block's text lives in.
            # Pass 1's module arm can never agree for an inherited
            # block (base module vs subclass module), which is
            # what pushed every inherited block onto the name-only
            # fallback and, in composed trees, onto foreign plans.
            if owner_plan is not None and nm in owner_plan.info.blocks:
                # D (sibling plan-sharing program, stage 2): the
                # key keeps the entry's owner, which pass 0 has
                # already attributed - two instances sharing one
                # plan get distinct ids, and run_blk dispatches
                # each entry to its own instance instead of the
                # plan's first instance. Id assignment stays
                # first-encounter, so a (plan, block) met with a
                # single owner keeps its historical id. When the
                # owner's engine path cannot be derived, the key
                # carries None and the arm renders the plan's
                # path, as before.
                epath = None
                if owner is not None and id(owner) in inst_path:
                    epath = _tr_owner_engine_path(
                        root_plan, inst_path[id(owner)])
                key = (owner_plan.key, nm, epath)
            if key is None:
                for plan in self.plans.values():
                    if nm in plan.info.blocks \
                            and mod == plan.info.module.__name__:
                        key = (plan.key, nm, None)
                        break
            if key is None and owner is not None:
                # Restricted fallback: a name-only bind is
                # legitimate only when the winning plan's class
                # is the owner's class or one of its base classes.
                # Anything else would run a foreign body on a
                # foreign instance while the entry's own block
                # never runs.
                for plan in self.plans.values():
                    if nm in plan.info.blocks \
                            and plan.info.cls in type(owner).__mro__:
                        key = (plan.key, nm, None)
                        break
            if key is None and ("buffer" in nm
                                or (mod or "").startswith("pymtl3")
                                or _is_clk_reset_net_writer(fn)):
                key = "__flip__"
            if key is None and owner is not None:
                # The owner is a real component but no plan can
                # carry its block - a list-held child (the BTB
                # banks) until component-list emission (T2)
                # lands. Warn (E' class: never refuses) and drop
                # the entry: a foreign body running in its slot,
                # the old fallback's outcome, is strictly worse
                # than the block not running.
                self.diags.add_warning(
                    root_plan.info, None, f"schedule {phase}[{idx}]",
                    f"schedule function {nm!r} belongs to "
                    f"{type(owner).__name__} at "
                    f"{inst_path.get(id(owner)) or '<root>'}, which "
                    f"has no plan in this tree (a list-held "
                    f"component); the block does not run in the "
                    f"generated engine")
                key = "__flip__"
            if key is None:
                self.diags.add(
                    ERROR, root_plan.info, None, f"schedule {phase}[{idx}]",
                    f"cannot identify schedule function {nm!r} "
                    f"(module {mod}): not a model block and not a "
                    f"known PyMTL3 kernel function")
                ok = False
                continue
            if key not in self.block_ids:
                self.block_ids[key] = len(self.block_ids)
            ids.append(self.block_ids[key])
        self.schedules[phase] = ids
    return ok


# GenDAGPass net-writer name grammar (pymtl3 GenDAGPass): the
# sanitized writer repr plus the fanout suffix __<all_fanout>_<fanout>,
# e.g. s_clk__1_0, s_stores_pending_ext__2_0.
_NET_WRITER_NAME_RE = re.compile(r"^s_.*__\d+_\d+$")


def _is_clk_reset_net_writer(fn):
    """PyMTL3 net-writer closures: generated code, __module__ None,
    synthetic 'Net (writer is ...' filename. Kernel no-ops for the
    engine (the tick IS the clock edge; reset goes through the
    generated reset path; a pass-through net's writer is a bare
    signal the engine represents structurally). Narrow on purpose:
    the name arm — the clk/reset prefixes, or the general
    GenDAGPass grammar s_...__<int>_<int> — must agree with BOTH
    the module arm and the filename arm. A model block always has
    a real module and a real .py filename, so it can never satisfy
    all three arms at once."""
    nm = getattr(fn, "__name__", "") or ""
    if not (nm.startswith("s_clk__") or nm.startswith("s_reset__")
            or _NET_WRITER_NAME_RE.match(nm)):
        return False
    if getattr(fn, "__module__", None) is not None:
        return False
    code = getattr(fn, "__code__", None)
    return code is not None and \
        code.co_filename.startswith("Net (writer is")


def _tr_reset_coverage(self, plan):
    info = plan.info
    ff_written = {}
    arms = []
    for name, (kind, node) in info.blocks.items():
        if kind != "update_ff":
            continue
        for f, lines in s_attr_write_lines(node).items():
            ff_written.setdefault(f, []).extend((name, ln) for ln in lines)
        arms.extend((name, ifn, cov) for ifn, cov in reset_arm_info(node))
    covered = set()
    for _, _, cov in arms:
        covered |= cov
    fieldset = set(plan.field_types)
    required = set(ff_written) & fieldset
    for f in sorted(required - covered):
        wheres = ", ".join(
            f"{b} (line {info.class_start + ln - 1})"
            for b, ln in ff_written[f])
        arm_desc = "; ".join(
            f"{b} line {info.model_line(ifn)} covers "
            f"{sorted(cov & fieldset)}" for b, ifn, cov in arms) \
            or "no reset arms found"
        node = info.field_nodes[f]
        self.diags.add(
            OUT_OF_DIALECT, info, node, f"reset coverage, field {f}",
            f"field {f} is written by @update_ff at {wheres} but is "
            f"not assigned in any reset arm - DESIGN.md Grill 14a' "
            f"requires every registered field to be initialized "
            f"under reset. Reset arms present: {arm_desc}. Fix: "
            f"assign {f} in a reset arm, or stop writing it from "
            f"@update_ff")
    plan.covered_fields = sorted(required & covered)
    return plan.covered_fields


Translator.build_schedules = _tr_build_schedules
Translator.reset_coverage = _tr_reset_coverage


# ----------------------------------------------------------------------
# Emitter
# ----------------------------------------------------------------------

class UnresolvedDataclass(Exception):
    """A field's type names a dataclass the translator never
    registered, so the field-table walk cannot collect its
    leaves. Raised out of Emitter.emit() and reported by main
    as a clean generation problem naming the class and the
    field - the dc_leaves guard (BL-1) that makes a bare
    KeyError out of the emitter impossible."""

    def __init__(self, dc_name, field):
        super().__init__(
            f"field {field}: type names dataclass '{dc_name}', "
            f"which the translator did not register - its "
            f"leaves cannot be collected")
        self.dc_name = dc_name
        self.field = field


class UnresolvableDefault(Exception):
    """A signature default names a value in the home module
    that the translator cannot fold and the engine does not
    define (BL-2 M6): not a foldable constant, not a mirrored
    class. Raised out of Emitter.emit() and reported by main
    as a clean generation problem naming the constant, rather
    than an undefined name left for the Codon build."""
    context = "signature default"

    def __init__(self, name, info):
        super().__init__(
            f"signature default '{name}' (from "
            f"{getattr(info, 'file', '<unknown module>')}) is "
            f"neither a foldable constant nor a class the "
            f"engine mirrors - the name cannot cross into the "
            f"engine, which does not define it")
        self.name = name


class PromotedFieldMismatch(Exception):
    """A promoted closure capture shares its name with a
    declared field but not its type (BL-2 M2): the dedup that
    keeps the class body from declaring the name twice is by
    (name, type) identity, so this is a generation problem,
    not a silent dedup. Raised out of Emitter.emit() and
    reported by main as a clean generation problem."""
    context = "promoted field"

    def __init__(self, plan_key, name, promoted_t, field_t):
        super().__init__(
            f"{plan_key}: promoted capture '{name}' has type "
            f"{codon_type(promoted_t)} but the declared field "
            f"of the same name has type {codon_type(field_t)} "
            f"- one declaration cannot carry both")
        self.name = name


_MISSING = object()

# BL-2 (M1): field types whose factory values are mutable
# (or carry mutable elements) and so must be constructed in
# the mirror __init__ body, not defaulted in its signature.
_FACTORY_BODY_KINDS = ("list", "dict", "dataclass", "tuple",
                       "optional")

# V-1 (link 9, T): scalar value kinds whose mirror materializes
# Optional when the model's default for the field is None - a
# bare `int = None` field is ill-typed on its face (Codon
# matches the default's NoneType against the declared type at
# construction), whatever the evidence that typed the field.
_NONE_DEFAULT_SCALARS = ("int", "bool", "float", "bits")


class Emitter:
    def __init__(self, tr, root_plan, inf=None, fields_mode="interface"):
        self.fields_mode = fields_mode
        self.tr = tr
        self.root = root_plan
        self.inf = inf if inf is not None else Inference(tr)
        self.L = []
        self.chunk_src = {}

    # -- helpers ---------------------------------------------------------

    def add_body(self, stmts, info, ctx, prefix):
        for st in stmts:
            if hasattr(st, "lineno"):
                self.chunk_src[len(self.L)] = (info, info.model_line(st),
                                               ctx)
            self.L.append(indent(_unparse_stmt(st), prefix))

    def rewritten_body(self, plan, node, rename_self, arg_types=None):
        body = [copy.deepcopy(b) for b in node.body]
        if plan is not None and plan.component_lists:
            # Component-list body forms (T2-b): substitute element
            # aliases (the Scanner exempted exactly the qualifying
            # ones, by the same analysis) and tag qualifying
            # direct-iteration loops for the Rewriter's unroll.
            lists = set(plan.component_lists)
            params = {a.arg for a in node.args.args} | \
                {a.arg for a in node.args.kwonlyargs}
            if node.args.vararg:
                params.add(node.args.vararg.arg)
            if node.args.kwarg:
                params.add(node.args.kwarg.arg)
            drop, load_subs, _ex = _clist_alias_analysis(
                body, params, lists)
            if drop or load_subs:
                body = _apply_clist_aliases(body, drop, load_subs)
            iters = _clist_iter_loops(body, lists)
            if iters:
                by_id = {}

                def index(n):
                    by_id[id(n)] = n
                    for ch in ast.iter_child_nodes(n):
                        index(ch)

                for st in body:
                    index(st)
                for fid, lname in iters.items():
                    if fid in by_id:
                        by_id[fid]._clist_iter = lname
        if self.inf is not None \
                and id(node) in self.inf.fill_proofs:
            # BL-3 (M5): the recorded return type was
            # reconciled by the provable-fill proof; the body
            # must carry the same reconciliation - the seed
            # statement is dropped and the fill loop becomes a
            # comprehension over the same bound, so the local's
            # type is the fill's type from its first binding.
            pf = _provable_fill(body)
            if pf is not None and pf[6] is None:
                sidx, lidx, local, bound, fill, var, _sp = pf
                comp = ast.ListComp(
                    elt=fill,
                    generators=[ast.comprehension(
                        target=ast.Name(id=var, ctx=ast.Store()),
                        iter=ast.Call(
                            func=ast.Name(id="range",
                                          ctx=ast.Load()),
                            args=[bound], keywords=[]),
                        ifs=[], is_async=0)])
                assign = ast.Assign(
                    targets=[ast.Name(id=local, ctx=ast.Store())],
                    value=comp)
                ast.copy_location(assign, body[lidx])
                body = [b for i, b in enumerate(body) if i != sidx]
                body[lidx - 1] = assign
            elif pf is not None:
                # R-3 general shape: the loop body computes
                # around the store, so no comprehension - the
                # seed becomes an empty list and the one store
                # becomes an append; every other statement is
                # carried verbatim. The proof guarantees the
                # indices are written exactly once, in order,
                # so the appended list is the seeded list.
                sidx, lidx, local, bound, fill, var, store_pos = pf
                loop = body[lidx]
                store = loop.body[store_pos]
                append = ast.Expr(value=ast.Call(
                    func=ast.Attribute(
                        value=ast.Name(id=local, ctx=ast.Load()),
                        attr="append", ctx=ast.Load()),
                    args=[fill], keywords=[]))
                ast.copy_location(append, store)
                loop.body[store_pos] = append
                seed_assign = ast.Assign(
                    targets=[ast.Name(id=local, ctx=ast.Store())],
                    value=ast.List(elts=[], ctx=ast.Load()))
                ast.copy_location(seed_assign, body[sidx])
                body[sidx] = seed_assign
        rw = Rewriter(plan, inf=self.inf,
                      home=plan.info.module if plan is not None
                      else None)
        rw.begin_body(node, arg_types)
        # A visit can expand one statement into several (the
        # component-list loop unrolling): flatten list results.
        flat = []
        for b in body:
            r = rw.visit(b)
            if isinstance(r, list):
                flat.extend(r)
            elif r is not None:
                flat.append(r)
        body = flat
        if rename_self:
            body = [RenameS("self").visit(b) for b in body]
        return body

    def closure_body(self, plan, ref, rename_self, arg_types=None):
        kind, refv = ref
        if kind == "lambda":
            ret = ast.Return(value=copy.deepcopy(refv.body))
            ret.lineno = refv.lineno
            ret.end_lineno = refv.end_lineno
            rw = Rewriter(plan, inf=self.inf,
                          home=plan.info.module if plan is not None
                          else None)
            if rw.inf is not None:
                rw.env = {}
                largs = [a.arg for a in refv.args.args] + \
                    [a.arg for a in refv.args.kwonlyargs]
                ats = arg_types or []
                for i, an in enumerate(largs):
                    rw.env[an] = ats[i] if i < len(ats) else UNKNOWN
            body = [rw.visit(ret)]
            if rename_self:
                body = [RenameS("self").visit(b) for b in body]
            return body, None
        node = plan.info.closures[refv]
        return self.rewritten_body(plan, node, rename_self,
                                    arg_types), node

    def topo_plans(self):
        out, seen = [], set()

        def visit(plan):
            if plan.key in seen:
                return
            seen.add(plan.key)
            for sub in plan.sub_plans.values():
                visit(sub)
            out.append(plan)

        visit(self.root)
        return out

    def topo_dataclasses(self):
        out, seen = [], set()

        def deps(dc):
            ds = set()
            for name, t, dtext in dc.fields:
                self._dc_deps(t, ds)
                # B2: a signature default that CONSTRUCTS another
                # dataclass is a definition-time reference, hence
                # an emission-order edge, even when the field's
                # refined type does not name the constructed
                # class. BL-2 body-constructed factory defaults
                # evaluate at call time and are order-free.
                if dtext and not (name in dc.factory_fields
                                  and t[0] in _FACTORY_BODY_KINDS):
                    for m in re.finditer(
                            r"\b([A-Za-z_]\w*)\s*\(", dtext):
                        if m.group(1) in self.tr.dataclasses:
                            ds.add(m.group(1))
            return ds

        def visit(name):
            if name in seen or name not in self.tr.dataclasses:
                return
            seen.add(name)
            for d in deps(self.tr.dataclasses[name]):
                visit(d)
            out.append(self.tr.dataclasses[name])

        for name in self.tr.dataclasses:
            visit(name)
        return out

    def _needs_vecbits_mirror(self):
        """V-0: the VecBits mirror is emitted when a
        reachable dataclass carries a VecBits field and no
        registered dataclass IS VecBits (pyisa's is a plain
        class, so none registers)."""
        if "VecBits" in self.tr.dataclasses:
            return False
        for dc in self.tr.dataclasses.values():
            ds = set()
            for _n, t, _d in dc.fields:
                self._dc_deps(t, ds)
            if "VecBits" in ds:
                return True
        for rec in self.tr.module_helpers.values():
            node = rec.get("node")
            if node is not None and any(
                    isinstance(n, ast.Name) and n.id == "VecBits"
                    for n in ast.walk(node)):
                return True
        return False

    def _dc_deps(self, t, acc):
        if t[0] == "dataclass":
            acc.add(t[1])
        elif t[0] in ("list", "optional"):
            self._dc_deps(t[1], acc)
        elif t[0] == "dict":
            self._dc_deps(t[1], acc)
            self._dc_deps(t[2], acc)
        elif t[0] == "tuple":
            for e in t[1]:
                self._dc_deps(e, acc)

    # -- dataclass classes ---------------------------------------------------

    def emit_dataclass(self, dc):
        L = self.L
        # S-A: python-only fields (the codon_cl_python_only
        # metadata marker) are dropped from the generated class
        # entirely - no declaration, no __init__ parameter, no
        # assignment. Analysis-side consumers of dc.fields keep
        # seeing the field (as UNKNOWN), so body treatment is
        # unchanged; only the emitted form excludes it.
        emit_fields = [(n, t, d) for n, t, d in dc.fields
                       if n not in dc.python_only_fields]
        L.append(f"class {dc.name}:")
        for name, t, dtext in emit_fields:
            ann = codon_type(t)
            if dtext == "None" and t[0] in _NONE_DEFAULT_SCALARS:
                # V-1 (link 9, T): a None default on a
                # value-typed field materializes Optional in
                # the mirror regardless of the evidence that
                # typed the field. Dataclass/list fields keep
                # their verbatim form (the WBInfo shape is
                # byte-identical in building engines).
                ann = f"Optional[{ann}]"
            L.append(f"    {name}: {ann}")
        params = []
        for name, t, dtext in emit_fields:
            d = dtext if dtext is not None else zero_value(t)
            if t[0] == "vecvalue" and d == "0":
                # V-0: a plain 0 default does not realize
                # against an Int[VLEN] parameter (Codon
                # matches the literal's int type exactly);
                # the zero value carries the width.
                d = zero_value(t)
            if name in dc.factory_fields \
                    and t[0] in _FACTORY_BODY_KINDS:
                # BL-2 (M1): a factory value cannot sit in the
                # signature - Codon evaluates signature defaults
                # once, so every default-constructed instance
                # would share the one list and its elements
                # (Python's default_factory builds fresh values
                # per construction; a factory-CALL default
                # aliases the same way - both probed). The
                # parameter becomes an Optional sentinel and
                # the body constructs the value per
                # construction, the shape component mirrors
                # already use for their state.
                ann = codon_type(t) if t[0] == "optional" \
                    else f"Optional[{codon_type(t)}]"
                params.append(f"{name}: {ann} = None")
            else:
                ann = codon_type(t)
                if dtext == "None" \
                        and t[0] in _NONE_DEFAULT_SCALARS:
                    ann = f"Optional[{ann}]"
                params.append(f"{name}: {ann} = {d}")
        L.append(f"    def __init__(self, {', '.join(params)}):")
        if not emit_fields:
            L.append("        pass")
        for name, t, dtext in emit_fields:
            if name in dc.factory_fields \
                    and t[0] in _FACTORY_BODY_KINDS:
                d = dtext if dtext is not None else zero_value(t)
                L.append(f"        self.{name} = {name} "
                         f"if {name} is not None else {d}")
            else:
                L.append(f"        self.{name} = {name}")
        inf = self.inf
        for mname, node in dc.methods.items():
            args, ret = inf.dc_sigs.get(dc.name, {}).get(
                mname, ([UNKNOWN] * (len(node.args.args) - 1), NONE_T))
            sig = ", ".join(
                ["self"] + [f"{a.arg}{_param_ann(args[i]) if i < len(args) else ': int'}"
                            for i, a in enumerate(node.args.args[1:])])
            ret_ann = _ret_ann(ret)
            L.append("")
            L.append(f"    def {mname}({sig}){ret_ann}:")
            body = [copy.deepcopy(b) for b in node.body]
            rw = Rewriter(None, dc_info=dc, inf=self.inf,
                          dc_name=dc.name, home=dc.module)
            rw.begin_body(node, args)
            body = [rw.visit(b) for b in body]
            self.add_body(body, dc, f"method {dc.name}.{mname}",
                          "        ")
        L.append("")

    # -- module-level helpers (cluster 4) --------------------------------

    def _helper_default(self, rec, d):
        return self._sig_default(rec["info"], d)

    def _sig_default(self, info, d):
        """Render one signature default in the dialect (BL-2
        M6). Signature defaults bypass the Rewriter, so the
        module-constant fold visit_Name performs in body
        positions happens here: a name the home module binds
        to a foldable constant folds to the constant's literal
        - an IMPORTED constant (ITLB's ITLB_FAULT_NONE,
        defined in the interface module and imported into the
        model's) sits in the module namespace exactly as a
        defined one does. A name the engine itself defines (a
        mirrored dataclass, a builtin) stays verbatim. Any
        other name raises UnresolvableDefault: emitting it
        verbatim would leave an undefined name for the Codon
        build to find."""
        if isinstance(d, ast.Name):
            obj = info.module_lookup(d.id, _MISSING) \
                if info is not None else _MISSING
            if obj is not _MISSING:
                if obj is None or literal_const(obj) \
                        or isinstance(obj, enum_mod.Enum):
                    return "None" if obj is None else \
                        ast.unparse(literal_node(obj))
                if isinstance(obj, type) \
                        and d.id in self.tr.dataclasses:
                    return ast.unparse(d)
                raise UnresolvableDefault(d.id, info)
            if d.id in self.tr.dataclasses or d.id in BUILTINS_OK:
                return ast.unparse(d)
            raise UnresolvableDefault(d.id, info)
        if isinstance(d, ast.Attribute) and info is not None:
            try:
                v = eval(compile(ast.Expression(d), "<sigdef>",
                                 "eval"),
                         dict(info.merged_namespace()))
            except Exception:
                v = _MISSING
            if v is not _MISSING and (v is None
                                      or literal_const(v)
                                      or isinstance(
                                          v, enum_mod.Enum)):
                return "None" if v is None else \
                    ast.unparse(literal_node(v))
        return ast.unparse(d)

    def _check_promoted_type(self, plan, name, promoted_t):
        """BL-2 (M2): the (name, type) identity the promoted
        dedup proves. A promoted capture whose name is already
        a declared field is the same state slot only if the
        two types agree; either side still UNKNOWN carries no
        contradiction. A genuine mismatch raises
        PromotedFieldMismatch - one declaration cannot carry
        two types."""
        ft = plan.field_types.get(name, UNKNOWN)
        if promoted_t != UNKNOWN and ft != UNKNOWN \
                and promoted_t != ft:
            raise PromotedFieldMismatch(plan.key, name,
                                        promoted_t, ft)

    def emit_module_helper(self, key):
        rec = self.tr.module_helpers[key]
        node = rec["node"]
        if "extern" in rec:
            # S-C: an extern declaration emits as a Codon @C
            # declaration under its C symbol, with the def's
            # own annotations as the signature; the body (a
            # Python-land ctypes forwarder) is dropped. The
            # symbol is provided by libstatic_isa.so at link
            # time (see the header's extern-link marker).
            parts = []
            for a in list(node.args.args) \
                    + list(node.args.kwonlyargs):
                if a.annotation is not None:
                    parts.append(
                        f"{a.arg}: {ast.unparse(a.annotation)}")
                else:
                    parts.append(a.arg)
            ret_ann = f" -> {ast.unparse(node.returns)}" \
                if node.returns is not None else ""
            self.L.append("@C")
            self.L.append(f"def {rec['extern']}("
                          f"{', '.join(parts)}){ret_ann}:")
            self.L.append("    pass")
            self.L.append("")
            return
        sig = self.tr.module_sigs.get(key)
        argnodes = list(node.args.args) + list(node.args.kwonlyargs)
        defaults = [None] * (len(node.args.args)
                             - len(node.args.defaults)) \
            + list(node.args.defaults)
        kw_defaults = list(node.args.kw_defaults)
        parts = []
        for i, a in enumerate(argnodes):
            t = sig[0][i] if sig and i < len(sig[0]) else UNKNOWN
            d = defaults[i] if i < len(defaults) else None
            if d is None and i >= len(node.args.args) \
                    and kw_defaults:
                d = kw_defaults[i - len(node.args.args)]
            piece = f"{a.arg}{_param_ann(t, d, node.body, a.arg)}"
            if d is not None:
                piece += f" = {self._helper_default(rec, d)}"
            parts.append(piece)
        ret = sig[1] if sig else NONE_T
        ret_ann = _ret_ann(ret)
        self.L.append(f"def {rec['emit']}({', '.join(parts)})"
                      f"{ret_ann}:")
        if "python_only" in rec:
            # S-C: a python-only def emits as a stub returning
            # the zero value of its declared return - its
            # compiled-land value by construction (the
            # pyisa-presence probe is False, the pyisa
            # fallback is unservable). Its Python body (a
            # bridge call) is dropped.
            # V-1 (link 8, R2): the raising form
            # (@codon_cl_python_only("message")) emits a stub
            # that raises AssertionError with the message -
            # the boundary is loud and named in the engine
            # text, never a silent zero.
            if "python_only_raise" in rec:
                self.L.append(
                    f"    raise AssertionError("
                    f"{rec['python_only_raise']!r})")
            else:
                self.L.append(f"    return {zero_value(ret)}")
            self.L.append("")
            return
        body = [copy.deepcopy(b) for b in node.body]
        rw = Rewriter(None, dc_info=rec["info"], inf=self.inf,
                      home=rec["info"].module)
        rw.begin_body(node, sig[0] if sig else None)
        body = [rw.visit(b) for b in body]
        if not body:
            self.L.append("    pass")
        else:
            self.add_body(body, rec["info"],
                          f"module helper {key[0]}.{key[1]}", "    ")
        self.L.append("")

    # -- component classes -----------------------------------------------------

    def plan_params_sig(self, plan, for_export=False):
        parts = []
        for name, dtext in plan.info.params:
            if name in plan.gentime:
                continue
            t = self.tr._param_type(plan, name)
            b = plan.bindings.get(name)
            default = None
            if b and b[0] in ("literal", "runtime"):
                default = repr(b[1])
            elif dtext is not None:
                v = self.tr._eval_default(plan.info, dtext)
                if v is not self.tr._FAIL:
                    default = repr(v)
            tname = codon_type(t)
            if default == "None" and t[0] != "optional" \
                    and t not in (UNKNOWN, NONE_T) \
                    and type_complete(t) \
                    and _none_checked(plan.info.construct_stmts,
                                      name):
                # A construct parameter defaulted to None and
                # None-guarded in construct is Optional at its
                # _init_state signature, as at any other
                # signature (see _param_ann).
                tname = f"Optional[{tname}]"
            parts.append((name, tname, default))
        return parts

    def _sub_attrs(self, plan):
        """The attribute names under which this plan's sub-plans
        are emitted as fields: the named subcomponents, then the
        component-list elements (T2) - elements are ordinary
        sub-plans registered under <F>_<i>."""
        attrs = list(plan.info.subcomponents)
        for lst in plan.component_lists.values():
            attrs += [a for a in lst["elements"] if a not in attrs]
        return attrs

    def _emit_caller_placeholder(self, plan, name, sig):
        """BL-3 (M7): the placeholder for one unwired caller
        port. A small callable object: calling it (or its
        rdy()) raises RuntimeError, matching PyMTL3's
        unconnected-call behaviour, and .method / .rdy.method
        read None, so the model's own wired-tests
        (port.rdy.method is None) read exactly as they do in
        Python. The signature is the one harvested from the
        plan's own call sites."""
        L = self.L
        arg_ts, ret_t = sig
        base = f"{plan.key}_{name}_Unwired"
        rdy = f"{base}Rdy"
        msg = f"{plan.cls_name}.{name}: caller port is not " \
              f"connected in this tree"
        mtype = (f"Callable[[{', '.join(codon_type(t) for t in arg_ts)}]"
                 f", {codon_type(ret_t) if ret_t != NONE_T else 'None'}]")
        L.append(f"class {rdy}:")
        L.append("    method: Optional[Callable[[], bool]]")
        L.append("    def __init__(self):")
        L.append("        self.method = None")
        L.append("    def __call__(self) -> bool:")
        L.append(f"        raise RuntimeError({msg + ' (rdy)'!r})")
        L.append("")
        L.append(f"class {base}:")
        L.append(f"    method: Optional[{mtype}]")
        L.append(f"    rdy: {rdy}")
        L.append("    def __init__(self):")
        L.append("        self.method = None")
        L.append(f"        self.rdy = {rdy}()")
        params = ", ".join(["self"] + [
            f"a{i}: {codon_type(t)}" for i, t in enumerate(arg_ts)])
        ret_ann = f" -> {codon_type(ret_t)}" if ret_t != NONE_T \
            else ""
        L.append(f"    def __call__({params}){ret_ann}:")
        L.append(f"        raise RuntimeError({msg!r})")
        L.append("")

    def _emit_caller_proxy(self, plan, name, sig):
        """B4 (T-b): the proxy for one ancestor-wired caller
        port. The BL-3 placeholder's shape - a callable object
        whose .method / .rdy.method the model's wired-tests
        read - plus a target slot: the fields start as None
        (the unwired value), the declaring parent's _init_state
        binds them to the ultimate callee's bound methods, and
        __call__ / rdy() delegate to the bound target instead
        of raising. Unbound, the object is the placeholder:
        calls raise and the wired-tests read None, exactly
        PyMTL3's unconnected-port behaviour."""
        L = self.L
        arg_ts, ret_t = sig
        base = f"{plan.key}_{name}_Proxy"
        rdy = f"{base}Rdy"
        msg = f"{plan.cls_name}.{name}: caller port is not " \
              f"connected in this tree"
        mtype = (f"Callable[[{', '.join(codon_type(t) for t in arg_ts)}]"
                 f", {codon_type(ret_t) if ret_t != NONE_T else 'None'}]")
        call_args = ", ".join(f"a{i}" for i in range(len(arg_ts)))
        L.append(f"class {rdy}:")
        L.append("    method: Optional[Callable[[], bool]]")
        L.append("    def __init__(self):")
        L.append("        self.method = None")
        L.append("    def __call__(self) -> bool:")
        L.append("        if self.method is not None:")
        L.append("            return self.method()")
        L.append(f"        raise RuntimeError({msg + ' (rdy)'!r})")
        L.append("")
        L.append(f"class {base}:")
        L.append(f"    method: Optional[{mtype}]")
        L.append(f"    rdy: {rdy}")
        L.append("    def __init__(self):")
        L.append("        self.method = None")
        L.append(f"        self.rdy = {rdy}()")
        params = ", ".join(["self"] + [
            f"a{i}: {codon_type(t)}" for i, t in enumerate(arg_ts)])
        ret_ann = f" -> {codon_type(ret_t)}" if ret_t != NONE_T \
            else ""
        L.append(f"    def __call__({params}){ret_ann}:")
        L.append("        if self.method is not None:")
        if ret_t != NONE_T:
            L.append(f"            return self.method({call_args})")
        else:
            L.append(f"            self.method({call_args})")
            L.append("            return")
        L.append(f"        raise RuntimeError({msg!r})")
        L.append("")

    def emit_component(self, plan):
        L, info = self.L, plan.info
        for pname, sig in plan.unwired_callers.items():
            self._emit_caller_placeholder(plan, pname, sig)
        for pname, sig in plan.wired_callers.items():
            self._emit_caller_proxy(plan, pname, sig)
        L.append(f"class {plan.key}:")
        all_fields = [(n, plan.field_types[n]) for n, _ in info.fields
                      if n not in plan.dropped_fields
                      and n not in plan.aliases
                      and n not in plan.ifc_arrays
                      and n not in plan.callee_arrays
                      and n not in plan.component_lists
                      and n not in plan.backref_fields
                      and n not in plan.backref_tuples
                      and n not in plan.callback_fields]
        # BL-2 (M2): the promoted block carries only genuinely
        # new fields - a promoted name already declared above
        # is the same slot (proven by _check_promoted_type),
        # not a second declaration: Codon rejects the duplicate
        # data attribute (Scoreboard, RAS).
        declared = {n for n, _ in all_fields}
        for n, t in plan.promoted.items():
            if n in declared:
                self._check_promoted_type(plan, n, t)
                continue
            all_fields.append((n, t))
        for name, t in all_fields:
            L.append(f"    {name}: {codon_type(t)}")
        for attr in self._sub_attrs(plan):
            L.append(f"    {attr}: {plan.sub_plans[attr].key}")
        for name, tgt in plan.backref_fields.items():
            sig = _callback_sig(plan, name)
            if sig is not None:
                L.append(f"    {name}: {codon_type(('optional', ('callable', sig)))}")
            else:
                L.append(f"    {name}: Optional[{tgt.key}]")
        for name, t in plan.backref_tuples.items():
            L.append(f"    {name}: {codon_type(t)}")
        for pname in plan.unwired_callers:
            L.append(f"    {pname}: {plan.key}_{pname}_Unwired")
        for pname in plan.wired_callers:
            L.append(f"    {pname}: {plan.key}_{pname}_Proxy")
        L.append("    reset: bool")
        L.append("")
        # __init__: zero state, then (root only) elaborated init.
        L.append("    def __init__(self):")
        for name, t in all_fields:
            L.append(f"        self.{name} = {zero_value(t)}")
        for attr in self._sub_attrs(plan):
            L.append(f"        self.{attr} = {plan.sub_plans[attr].key}()")
        for name in plan.backref_fields:
            L.append(f"        self.{name} = None")
        for name in plan.backref_tuples:
            L.append(f"        self.{name} = None")
        for pname in plan.unwired_callers:
            L.append(f"        self.{pname} = "
                     f"{plan.key}_{pname}_Unwired()")
        for pname in plan.wired_callers:
            L.append(f"        self.{pname} = "
                     f"{plan.key}_{pname}_Proxy()")
        L.append("        self.reset = False")
        if plan is self.root:
            args = ", ".join(
                f"{n}={repr(b[1])}" for n, b in plan.bindings.items()
                if b[0] in ("literal", "runtime"))
            L.append(f"        self._init_state({args})")
        L.append("")
        # _init_state: construct() init statements, in order.
        sig_parts = []
        for name, tname, default in self.plan_params_sig(plan):
            sig_parts.append(f"{name}: {tname}" +
                             (f" = {default}" if default is not None
                              else ""))
        L.append(f"    def _init_state(self, {', '.join(sig_parts)}):")
        # Promoted parameters are fields in the mirror (closures
        # capture them by reference in Python); seed them from the
        # _init_state arguments before any construct statement runs,
        # since init statements already read them as self.<param>.
        for name, _, _ in self.plan_params_sig(plan):
            if name in plan.promoted:
                L.append(f"        self.{name} = {name}")
        self.emit_init_stmts(plan)
        # Interface methods + helpers.
        emitted_closures = set()
        for ifc, (mref, rref, _) in info.interfaces.items():
            if mref is not None:
                self.emit_callable(plan, ifc, mref,
                                   plan.method_sigs.get(ifc))
                if mref[0] == "fn":
                    emitted_closures.add(mref[1])
            if rref is not None:
                self.emit_callable(plan, ifc + "_rdy", rref,
                                   plan.rdy_sigs.get(ifc), force_bool=True)
                if rref[0] == "fn":
                    emitted_closures.add(rref[1])
        consumed_factories = {lst["factory"]
                              for lst in plan.component_lists.values()
                              if lst["factory"]}
        for name, node in plan.helpers().items():
            if name in consumed_factories:
                # The factory's body built the component list; the
                # list is classified and its elements are emitted
                # as sub-plans, so the verbatim factory - which
                # constructs the children with kwargs in a body -
                # is not emitted in this plan.
                continue
            self.emit_callable(plan, name, ("fn", name),
                               plan.helper_sigs.get(name))
        self._emit_ifc_helpers(plan)
        self._emit_callee_dispatchers(plan)
        self._emit_component_list_dispatchers(plan)
        L.append("")

    def _callee_arm(self, plan, arm):
        """(target plan, element interface name) when an
        interface-array arm ends at a callee-array element
        (attribute + literal subscripts); else None."""
        cur = plan
        i = 0
        while i < len(arm):
            kind, val = arm[i]
            if kind != "attr":
                return None
            if val in cur.callee_arrays:
                arr = cur.callee_arrays[val]
                subs, j = [], i + 1
                while j < len(arm) and arm[j][0] == "sub" \
                        and arm[j][1][0] == "lit":
                    subs.append(arm[j][1][1])
                    j += 1
                if j != len(arm) or len(subs) != len(arr["counts"]):
                    return None
                ename = arr["elements"].get(tuple(subs))
                return (cur, ename) if ename is not None else None
            sub = cur.sub_plans.get(val)
            if sub is None:
                return None
            cur = sub
            i += 1
        return None

    def _render_arm_chain(self, plan, arm):
        """Render an interface-array arm as a self-rooted Codon
        expression; a terminal callee-array element renders as
        the element's own method name."""
        out, cur, i = "self", plan, 0
        while i < len(arm):
            kind, val = arm[i]
            if kind == "attr":
                if cur is not None and val in cur.component_lists \
                        and i + 1 < len(arm) \
                        and arm[i + 1][0] == "sub" \
                        and arm[i + 1][1][0] == "lit":
                    # A wired target through a component-list
                    # element: the arm addresses one element, which
                    # is an ordinary field of the owner.
                    out += f".{val}_{arm[i + 1][1][1]}"
                    cur = cur.component_lists[val]["child"]
                    i += 2
                    continue
                if cur is not None and val in cur.callee_arrays:
                    arr = cur.callee_arrays[val]
                    subs, j = [], i + 1
                    while j < len(arm) and arm[j][0] == "sub" \
                            and arm[j][1][0] == "lit":
                        subs.append(arm[j][1][1])
                        j += 1
                    ename = arr["elements"].get(tuple(subs)) \
                        if len(subs) == len(arr["counts"]) else None
                    if ename is not None:
                        out += f".{ename}"
                        i = j
                        continue
                out += f".{val}"
                if cur is not None:
                    cur = cur.sub_plans.get(val)
                i += 1
            else:
                out += f"[{val[1]}]" if val[0] == "lit" else "[_idx]"
                i += 1
        return out

    def _ifc_target_sig(self, plan, arm):
        """(target plan, callee name, (arg types, ret)) for one
        dispatch arm, walking sub-plans and component fields."""
        ca = self._callee_arm(plan, arm)
        if ca is not None:
            tplan, ename = ca
            return tplan, ename, tplan.method_sigs.get(ename)
        cur = plan
        segs = arm[:-1]
        i = 0
        while i < len(segs):
            kind, val = segs[i]
            if kind == "attr" and cur is not None:
                if val in cur.component_lists \
                        and i + 1 < len(segs) \
                        and segs[i + 1][0] == "sub":
                    cur = cur.component_lists[val]["child"]
                    i += 2
                    continue
                if val in cur.sub_plans:
                    cur = cur.sub_plans[val]
                else:
                    t = cur.field_types.get(val, (None,))
                    if t[0] == "component":
                        cur = self.inf.tr.plans.get(t[1])
                    elif t[0] == "list" and t[1][0] == "component":
                        cur = self.inf.tr.plans.get(t[1][1])
                        i += 1  # consume the element subscript
                    else:
                        cur = None
            i += 1
        if cur is None or not arm or arm[-1][0] != "attr":
            return None, None, None
        callee = arm[-1][1]
        return cur, callee, cur.method_sigs.get(callee)

    def _emit_ifc_helpers(self, plan):
        """Dispatch helpers for interface arrays whose index
        selects among distinct subcomponents: one method per used
        form, an if/elif over the index with one arm per wired
        target."""
        for name, arr in plan.ifc_arrays.items():
            if arr["kind"] != "dispatch":
                continue
            forms = plan.ifc_forms.get(name, {"method"})
            tgt, callee, sig = self._ifc_target_sig(plan, arr["arms"][0])
            for form in sorted(forms):
                if form == "rdy":
                    arg_parts, ret, suffix = [], BOOL, "_rdy"
                    fwd = ""
                else:
                    if sig is None:
                        continue
                    arg_parts, ret, suffix = [], sig[1], ""
                    names = None
                    if tgt is not None:
                        mref = tgt.info.interfaces.get(callee,
                                                       (None,))[0]
                        cnode = _ref_node(tgt.info, mref)
                        if cnode is not None:
                            names = [a.arg for a in
                                     cnode.args.args]
                    if names is None or len(names) != len(sig[0]):
                        names = [f"a{j}" for j in range(len(sig[0]))]
                    arg_parts = [f"{names[j]}{_param_ann(sig[0][j])}"
                                 for j in range(len(sig[0]))]
                    fwd = ", ".join(names)
                ret_ann = _ret_ann(ret)
                self.L.append(
                    f"    def _ifc_{name}{suffix}(self, _idx: int"
                    + (", " + ", ".join(arg_parts) if arg_parts else "")
                    + f"){ret_ann}:")
                arms = arr["arms"]
                for i, arm in enumerate(arms):
                    kw = "if" if i == 0 else "elif"
                    if i == len(arms) - 1 and len(arms) > 1:
                        kw = "else"
                    if kw != "else":
                        self.L.append(f"        {kw} _idx == {i}:")
                    else:
                        self.L.append("        else:")
                    chain = self._render_arm_chain(plan, arm)
                    if form == "rdy":
                        call = f"{chain}_rdy()"
                    else:
                        call = f"{chain}({fwd})"
                    self.L.append(
                        f"            {'return ' if ret != NONE_T else ''}"
                        f"{call}")
                self.L.append("")

    def _emit_callee_dispatchers(self, plan):
        """Variable-index access to a callee array - a caller's
        index passing through, the callee-side mirror of the
        _ifc_<name> helpers: one dispatcher per array, an if/elif
        over the flattened row-major index with one arm per
        element; likewise for .rdy(). Emitted only when the
        element signature is fully determined."""
        import itertools
        for name, arr in plan.callee_arrays.items():
            counts = arr["counts"]
            elems = arr["elements"]
            first = elems[tuple(0 for _ in counts)]
            sig = plan.method_sigs.get(first)
            if sig is None or f"_cal_{name}" in plan.info.interfaces \
                    or f"_cal_{name}" in plan.info.closures:
                continue
            names, defaults = None, []
            mref = plan.info.interfaces[first][0]
            cnode = _ref_node(plan.info, mref)
            if cnode is not None:
                names = [a.arg for a in cnode.args.args]
                da = cnode.args.defaults
                defaults = [None] * (len(names) - len(da)) \
                    + list(da)
            if names is None or len(names) != len(sig[0]):
                names = [f"a{j}" for j in range(len(sig[0]))]
                defaults = [None] * len(names)
            has_rdy = any(plan.info.interfaces[e][1] is not None
                          for e in elems.values())
            forms = ("method", "rdy") if has_rdy else ("method",)
            for form in forms:
                if form == "rdy":
                    arg_parts, ret, suffix = [], BOOL, "_rdy"
                    fwd = ""
                else:
                    arg_parts = []
                    for j, an in enumerate(names):
                        piece = f"{an}{_param_ann(sig[0][j])}"
                        if j < len(defaults) \
                                and defaults[j] is not None:
                            piece += f" = {self._sig_default(plan.info, defaults[j])}"
                        arg_parts.append(piece)
                    ret, suffix = sig[1], ""
                    fwd = ", ".join(names)
                ret_ann = _ret_ann(ret)
                self.L.append(
                    f"    def _cal_{name}{suffix}(self, _idx: int"
                    + (", " + ", ".join(arg_parts) if arg_parts
                       else "")
                    + f"){ret_ann}:")
                idxs = list(itertools.product(
                    *(range(c) for c in counts)))
                for pos, idx in enumerate(idxs):
                    lin = 0
                    for d, k in enumerate(idx):
                        lin = lin * counts[d] + k
                    kw = "if" if pos == 0 else "elif"
                    if pos == len(idxs) - 1 and len(idxs) > 1:
                        kw = "else"
                    if kw != "else":
                        self.L.append(f"        {kw} _idx == {lin}:")
                    else:
                        self.L.append("        else:")
                    ename = elems[idx]
                    if form == "rdy":
                        call = f"self.{ename}_rdy()"
                    else:
                        call = f"self.{ename}({fwd})"
                    self.L.append(
                        f"            {'return ' if ret != NONE_T else ''}"
                        f"{call}")
                self.L.append("")

    def _emit_component_list_dispatchers(self, plan):
        """Variable-index access to a component list - one
        dispatcher per (list, method) on the OWNING plan (the
        _cal_ precedent): an if/elif over the index with one arm
        per element, forwarding to the element field's own
        method; likewise for an interface's .rdy(). Emitted only
        when the element signature is fully determined. Targets
        are the child's interface methods and its construct-local
        helpers - the two callable kinds a body can invoke on an
        element."""
        for name, lst in plan.component_lists.items():
            child = lst["child"]
            elems = lst["elements"]
            cands = []
            for ifc, (mref, rref, _) in child.info.interfaces.items():
                if mref is not None and mref[0] in ("fn", "lambda"):
                    cands.append((ifc, child.method_sigs.get(ifc),
                                  _ref_node(child.info, mref),
                                  rref is not None))
            for hname, sig in child.helper_sigs.items():
                cands.append((hname, sig,
                              child.info.closures.get(hname), False))
            for method, sig, cnode, has_rdy in cands:
                if sig is None:
                    continue
                if f"_lst_{name}_{method}" in plan.info.interfaces \
                        or f"_lst_{name}_{method}" \
                        in plan.info.closures:
                    continue
                names, defaults = None, []
                if cnode is not None:
                    names = [a.arg for a in cnode.args.args]
                    da = cnode.args.defaults
                    defaults = [None] * (len(names) - len(da)) \
                        + list(da)
                if names is None or len(names) != len(sig[0]):
                    names = [f"a{j}" for j in range(len(sig[0]))]
                    defaults = [None] * len(names)
                forms = ("method", "rdy") if has_rdy else ("method",)
                for form in forms:
                    if form == "rdy":
                        arg_parts, ret, suffix = [], BOOL, "_rdy"
                        fwd = ""
                    else:
                        arg_parts = []
                        for j, an in enumerate(names):
                            piece = f"{an}{_param_ann(sig[0][j])}"
                            if j < len(defaults) \
                                    and defaults[j] is not None:
                                piece += f" = {self._sig_default(child.info, defaults[j])}"
                            arg_parts.append(piece)
                        ret, suffix = sig[1], ""
                        fwd = ", ".join(names)
                    ret_ann = _ret_ann(ret)
                    self.L.append(
                        f"    def _lst_{name}_{method}{suffix}"
                        f"(self, _idx: int"
                        + (", " + ", ".join(arg_parts) if arg_parts
                           else "")
                        + f"){ret_ann}:")
                    for pos, eattr in enumerate(elems):
                        kw = "if" if pos == 0 else "elif"
                        if pos == len(elems) - 1 and len(elems) > 1:
                            kw = "else"
                        if kw != "else":
                            self.L.append(
                                f"        {kw} _idx == {pos}:")
                        else:
                            self.L.append("        else:")
                        if form == "rdy":
                            call = f"self.{eattr}.{method}_rdy()"
                        else:
                            call = f"self.{eattr}.{method}({fwd})"
                        self.L.append(
                            f"            "
                            f"{'return ' if ret != NONE_T else ''}"
                            f"{call}")
                    self.L.append("")

    def emit_callable(self, plan, emit_name, ref, sig, force_bool=False):
        body, node = self.closure_body(
            plan, ref, rename_self=True,
            arg_types=sig[0] if sig else None)
        if node is None and ref[0] == "lambda":
            # R-1: a lambda callee's signature lives on the
            # lambda itself (Inference._process_lambda); its
            # parameter names and defaults come from the lambda
            # node exactly as a def's come from its def node.
            node = ref[1]
        if node is not None:
            argnodes = list(node.args.args) + list(node.args.kwonlyargs)
            defaults = [None] * (len(argnodes) - len(node.args.defaults)) \
                + list(node.args.defaults)
            if sig and argnodes and not node.args.kwonlyargs \
                    and argnodes[0].arg in ("s", "self") \
                    and len(argnodes) == len(sig[0]) + 1:
                # A promoted class method: its first parameter is
                # the component itself (the model's s), which _sig
                # already excluded from the signature; the emitted
                # method's self takes its place.
                argnodes = argnodes[1:]
                defaults = defaults[1:]
            kw_defaults = list(node.args.kw_defaults)
            parts = ["self"]
            for i, a in enumerate(argnodes):
                t = sig[0][i] if sig and i < len(sig[0]) else UNKNOWN
                d = defaults[i] if i < len(defaults) else None
                if d is None and i >= len(node.args.args) \
                        and kw_defaults:
                    d = kw_defaults[i - len(node.args.args)]
                piece = f"{a.arg}{_param_ann(t, d, node.body if isinstance(node.body, list) else [node.body], a.arg)}"
                if d is not None:
                    piece += f" = {self._sig_default(plan.info, d)}"
                parts.append(piece)
            ret = sig[1] if sig else NONE_T
        else:
            parts = ["self"]
            ret = INT
        if force_bool:
            ret = BOOL
        ret_ann = _ret_ann(ret)
        self.L.append("")
        self.L.append(f"    def {emit_name}({', '.join(parts)}){ret_ann}:")
        if not body:
            self.L.append("        pass")
        else:
            self.add_body(body, plan.info, f"method {emit_name}",
                          "        ")

    def _emit_backref_stmt(self, plan, stmt):
        """Emit the wiring assignment(s) for a pattern-A
        object.__setattr__ declaration statement (a direct call, or
        a loop over s-chains whose body is such calls)."""
        calls = []
        if isinstance(stmt, ast.Expr):
            calls.append((None, stmt.value))
        elif isinstance(stmt, ast.For):
            chains = [_s_chain(e) for e in stmt.iter.elts]
            for s2 in stmt.body:
                if isinstance(s2, ast.Expr):
                    calls.append((chains, s2.value))
        for chains, call in calls:
            if not _is_backref_call(call):
                continue
            target, name_node, value = call.args
            vchain = _s_chain(value)
            if vchain is None:
                continue
            rhs = "self" + "".join(f".{a}" for a in vchain)
            tchain = _s_chain(target)
            targets = [tchain] if tchain is not None else chains
            if not targets:
                continue
            for ch in targets:
                if ch is None:
                    continue
                lhs = "self." + ".".join(ch + (name_node.value,))
                self.L.append(f"        {lhs} = {rhs}")

    def emit_init_stmts(self, plan):
        info = plan.info
        classified_assigns = (
            set(info.interfaces) | set(info.caller_ports)
            | set(info.helper_aliases) | set(info.block_regs)
            | set(info.port_fields))
        self._init_env = {}
        for name, b in plan.bindings.items():
            if b[0] == "literal" and name not in plan.no_fold_params:
                self._init_env[name] = b[1]
        for name in plan.gentime:
            self._init_env[name] = _GENTIME
        # R-4: statements that only build a stripped
        # add_constraints call's argument are pruned from the
        # replay with the call (see _elab_dead_stmts).
        self._elab_dead = _elab_dead_stmts(info.construct_stmts)
        emitted_any = False
        for stmt in info.construct_stmts:
            if isinstance(stmt, ast.FunctionDef):
                continue
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                continue
            if isinstance(stmt, ast.For) and any(
                    stmt is lst.get("loop_stmt")
                    for lst in plan.component_lists.values()):
                # The component-list construction loop (T2-b):
                # construction, f-string setattr and append are
                # the declaration - the elements were constructed
                # at the list's init assignment above, and the
                # loop itself initializes nothing else (any other
                # statement in it would have refused the shape).
                continue
            if id(stmt) in self._elab_dead:
                continue
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 \
                    and is_s_attr(stmt.targets[0]):
                attr = stmt.targets[0].attr
                if attr in classified_assigns:
                    continue
                if attr in plan.aliases:
                    continue
                if attr in info.subcomponents:
                    sub = plan.sub_plans[attr]
                    self.L.append(
                        f"        self.{attr} = {sub.key}()")
                    cb_rhs = self._cb_param_rhs(plan, sub, attr)
                    kwargs = []
                    bind_src = sub.bindings
                    if attr in plan.sibling_live:
                        # S1: an acted-on sibling site is
                        # delivered its own recorded bindings,
                        # not the shared plan's.
                        bind_src = plan.site_bindings[attr][0]
                    for pname, b in bind_src.items():
                        if pname in cb_rhs:
                            kwargs.append(f"{pname}={cb_rhs[pname]}")
                            continue
                        if b[0] == "literal":
                            kwargs.append(f"{pname}={b[1]!r}")
                        elif b[0] == "expr":
                            expr_node = ast.parse(
                                b[1], mode="eval").body
                            expr_node = Rewriter(
                                plan, inf=self.inf,
                                home=plan.info.module).visit(
                                    expr_node)
                            expr_node = RenameS("self").visit(expr_node)
                            kwargs.append(
                                f"{pname}={ast.unparse(expr_node)}")
                    self.L.append(
                        f"        self.{attr}._init_state("
                        f"{', '.join(kwargs)})")
                    for cattr, fname, ochain in plan.callback_wiring:
                        if cattr == attr:
                            rhs = self._cb_wiring_rhs(
                                plan, sub, fname, ochain)
                            self.L.append(
                                f"        self.{attr}.{fname} = {rhs}")
                    emitted_any = True
                    continue
                if attr in plan.dropped_fields:
                    continue
                if attr in plan.ifc_arrays:
                    continue
                if attr in plan.callee_arrays:
                    continue
                if attr in plan.component_lists:
                    # The declaration built the list; the elements
                    # are constructed here, per element site, with
                    # this plan's own per-element bindings - the
                    # factory statement itself is not replayed.
                    lst = plan.component_lists[attr]
                    for i, eattr in enumerate(lst["elements"]):
                        self._emit_sub_construction(
                            plan, eattr, lst["bindings"][i][0])
                    emitted_any = True
                    continue
                self._emit_init_stmt(plan, stmt)
                emitted_any = True
                continue
            if isinstance(stmt, ast.AugAssign) \
                    and isinstance(stmt.op, ast.FloorDiv) \
                    and _s_chain(stmt.target) \
                    and _s_chain(stmt.value):
                # A connection (s.<...> //= s.<...>): in
                # construct, //= is PyMTL3's connect operator, so
                # this declares wiring, not an initializer. The
                # net's member fields are separate storage in the
                # mirror (all exposed in fields.json); emitting the
                # statement verbatim would be a floordiv.
                b4 = plan.port_binding_stmts.get(id(stmt))
                if b4 is not None:
                    # B4: a caller-port wiring this plan declares -
                    # bind the owner's proxy to the ultimate
                    # callee's bound methods, here, in construct
                    # order (the subcomponents it names were
                    # (re)created by the init statements above).
                    # The binding lands only where the owner
                    # carries the proxy; a port the tree left
                    # unwired keeps its placeholder untouched.
                    owner, lhs_chain, port, rhs_chain, callee, \
                        has_rdy = b4
                    if port in owner.wired_callers:
                        lhs = "self" + "".join(
                            f".{a}" for a in lhs_chain) \
                            + f".{port}"
                        rhs = "self" + "".join(
                            f".{a}" for a in rhs_chain) \
                            + f".{callee}"
                        self.L.append(
                            f"        {lhs}.method = {rhs}")
                        if has_rdy:
                            self.L.append(
                                f"        {lhs}.rdy.method = "
                                f"{rhs}_rdy")
                        emitted_any = True
                continue
            if isinstance(stmt, ast.AugAssign) \
                    and is_s_attr(stmt.target) \
                    and stmt.target.attr in info.connections:
                continue
            if isinstance(stmt, ast.Expr):
                if isinstance(stmt.value, ast.Call) \
                        and isinstance(stmt.value.func, ast.Attribute):
                    ach = _s_chain(stmt.value.func)
                    hit = None
                    if ach and len(ach) >= 2:
                        for oc, meth, fld, vchains in plan.attach_wiring:
                            if tuple(ach[:-1]) == oc and ach[-1] == meth:
                                hit = (fld, vchains)
                                break
                    if hit is not None:
                        fld, vchains = hit
                        lhs = "self" + "".join(f".{a}" for a in ach[:-1])
                        if len(vchains) == 1:
                            rhs = "self" + "".join(
                                f".{a}" for a in vchains[0])
                        else:
                            rhs = "(" + ", ".join(
                                "self" + "".join(f".{a}" for a in vc)
                                for vc in vchains) + ")"
                        self.L.append(f"        {lhs}.{fld} = {rhs}")
                        emitted_any = True
                        continue
                decl_name = _setattr_decl_name(plan, stmt)
                if decl_name is not None:
                    self._emit_sub_construction(plan, decl_name)
                    emitted_any = True
                    continue
                if _is_backref_call(stmt.value):
                    # A back-reference declaration (pattern A):
                    # emit the wiring here, in _init_state - the
                    # subcomponents are (re)created by the init
                    # statements above, so __init__-time wiring
                    # would be discarded.
                    self._emit_backref_stmt(plan, stmt)
                    emitted_any = True
                continue
            if isinstance(stmt, ast.For) and not stmt.orelse \
                    and stmt.body and all(
                        isinstance(s2, ast.Expr)
                        and _is_backref_call(s2.value)
                        for s2 in stmt.body):
                self._emit_backref_stmt(plan, stmt)
                emitted_any = True
                continue
            if isinstance(stmt, ast.If):
                selected = self._fold_selected_if(plan, stmt)
                if selected is not None:
                    for s2 in selected:
                        self._emit_sub_construction(
                            plan, s2.targets[0].attr)
                        emitted_any = True
                    continue
                folded = self._fold_init_if(plan, stmt)
                if folded is not None:
                    for s2 in folded:
                        if not self._g_emit_folded(plan, s2):
                            self._emit_init_stmt(plan, s2)
                        emitted_any = True
                    continue
            surgeried = self._g_surgeried(plan, stmt)
            if surgeried is not None:
                for s2 in surgeried:
                    self._emit_init_stmt(plan, s2)
            else:
                self._emit_init_stmt(plan, stmt)
            emitted_any = True
        if not emitted_any:
            self.L.append("        pass")

    def _fold_init_if(self, plan, stmt):
        """Decide an init-path If whose test folds from generation-time
        bindings (e.g. `if cfg_entry_factory is None` when a factory
        was supplied). Returns the taken branch's statements or None."""
        v = _fold_test(stmt.test, self._init_env)
        if v is None:
            return None
        return stmt.body if v else stmt.orelse

    def _fold_selected_if(self, plan, stmt):
        """An init-path If whose branches assign a config-selected
        subcomponent attribute (T1): the plan's selection, made in
        _build_plan from the elaborated instance, decides the
        branch at generation time — the unselected class has no
        plan in this tree and must not be named in _init_state.
        Returns the taken branch's Assign statements when every
        statement in both branches assigns a candidate attribute
        and exactly one branch assigns the selected class for
        every attribute it assigns; else None (generic emission,
        as before)."""
        info = plan.info
        if not info.subcomponent_candidates:
            return None
        taken = None
        for br in (stmt.body, stmt.orelse):
            if not br:
                continue
            for s2 in br:
                if not (isinstance(s2, ast.Assign)
                        and len(s2.targets) == 1
                        and is_s_attr(s2.targets[0])
                        and s2.targets[0].attr
                        in info.subcomponent_candidates):
                    return None
            match = True
            for s2 in br:
                attr = s2.targets[0].attr
                sub = plan.sub_plans.get(attr)
                cls = info._callable_class(s2.value.func) \
                    if isinstance(s2.value, ast.Call) else None
                if sub is None or cls is None \
                        or cls.__name__ != sub.cls_name:
                    match = False
                    break
            if match:
                if taken is not None:
                    return None  # both branches match: ambiguous
                taken = br
        return taken

    def _cb_wiring_rhs(self, plan, sub, fname, ochain):
        base = "self" + "".join(f".{a}" for a in ochain)
        if _callback_sig(sub, fname) is not None:
            return f"{base}.{sub.callback_fields[fname][1]}"
        return base

    def _cb_param_rhs(self, plan, sub, attr):
        out = {}
        fields = dict(sub.info.fields)
        for cattr, fname, ochain in plan.callback_wiring:
            if cattr != attr:
                continue
            stmt = fields.get(fname)
            if isinstance(stmt, ast.Assign) \
                    and isinstance(stmt.value, ast.Name):
                out[stmt.value.id] = self._cb_wiring_rhs(
                    plan, sub, fname, ochain)
        return out

    def _emit_sub_construction(self, plan, attr, bindings=None):
        sub = plan.sub_plans[attr]
        if bindings is None and attr in plan.sibling_live:
            # S1: an acted-on sibling site reached with no
            # explicit bindings (the setattr-declared form) is
            # delivered its own recorded bindings.
            bindings = plan.site_bindings[attr][0]
        self.L.append(f"        self.{attr} = {sub.key}()")
        cb_rhs = self._cb_param_rhs(plan, sub, attr)
        kwargs = []
        for pname, b in (sub.bindings if bindings is None
                         else bindings).items():
            if pname in cb_rhs:
                kwargs.append(f"{pname}={cb_rhs[pname]}")
                continue
            if b[0] == "literal":
                kwargs.append(f"{pname}={b[1]!r}")
            elif b[0] == "expr":
                expr_node = ast.parse(b[1], mode="eval").body
                expr_node = Rewriter(
                    plan, inf=self.inf,
                    home=plan.info.module).visit(expr_node)
                expr_node = RenameS("self").visit(expr_node)
                kwargs.append(f"{pname}={ast.unparse(expr_node)}")
        self.L.append(
            f"        self.{attr}._init_state({', '.join(kwargs)})")
        for cattr, fname, ochain in plan.callback_wiring:
            if cattr == attr:
                rhs = self._cb_wiring_rhs(
                    plan, plan.sub_plans[attr], fname, ochain)
                self.L.append(f"        self.{attr}.{fname} = {rhs}")

    # -- G: guarded-site delivery (sibling plan-sharing, stage 3) --
    # A subcomponent site under a construct-time guard replays
    # verbatim in _init_state today: the whole If is unparsed by
    # _emit_init_stmt, so the site appears as a kwargs
    # construction (self.l2 = BTBv2CL(cfg_num_sets=...)) that
    # Codon cannot accept - the mirror class's __init__ takes no
    # arguments - and, for a plan-sharing pair, delivers the
    # plan's bindings text rather than the site's own. G
    # replaces exactly the site's Assign, inside a copy of the
    # guard statement, with construction + _init_state built
    # from the site's recorded bindings; the guard and every
    # other statement replay through the unchanged pipeline, so
    # the emitted text differs from today's only at the sites.

    def _g_site_stmts(self, plan, attr):
        """The replacement statements for a guarded site, as AST
        in the site's own construct terms (s-rooted): the
        construction and the _init_state call carrying the
        site's recorded bindings, with kwargs built exactly as
        _emit_sub_construction builds its text (callback-
        parameter substitutions included, gentime bindings
        excluded - they never ride _init_state). The caller's
        replay pipeline rewrites the nodes with the rest of the
        guarded statement, so an expression binding renders
        identically to the verbatim kwargs it replaces."""
        sub = plan.sub_plans[attr]
        bindings = plan.site_bindings[attr][0]
        cb_rhs = self._cb_param_rhs(plan, sub, attr)
        keywords = []
        for pname, b in bindings.items():
            if pname in cb_rhs:
                v = ast.parse(cb_rhs[pname], mode="eval").body
            elif b[0] == "literal":
                v = ast.parse(repr(b[1]), mode="eval").body
            elif b[0] == "expr":
                v = ast.parse(b[1], mode="eval").body
            else:
                continue
            keywords.append(ast.keyword(arg=pname, value=v))

        def s_attr(name, ctx):
            return ast.Attribute(value=ast.Name(id="s",
                                                ctx=ast.Load()),
                                 attr=name, ctx=ctx)

        out = [ast.Assign(
            targets=[s_attr(attr, ast.Store())],
            value=ast.Call(func=ast.Name(id=sub.key,
                                         ctx=ast.Load()),
                           args=[], keywords=[])),
            ast.Expr(value=ast.Call(
                func=ast.Attribute(value=s_attr(attr, ast.Load()),
                                   attr="_init_state",
                                   ctx=ast.Load()),
                args=[], keywords=keywords))]
        for cattr, fname, ochain in plan.callback_wiring:
            if cattr == attr:
                rhs = self._cb_wiring_rhs(plan, sub, fname,
                                          ochain)
                out.append(ast.Assign(
                    targets=[ast.Attribute(
                        value=s_attr(attr, ast.Load()), attr=fname,
                        ctx=ast.Store())],
                    value=ast.parse(rhs, mode="eval").body))
        # The replay pipeline unparses the guarded statement, and
        # the unparser reads source locations: give every new
        # node the site's own location.
        src_node = plan.site_stmts.get(attr)
        if src_node is not None:
            for st in out:
                for n in ast.walk(st):
                    ast.copy_location(n, src_node)
        return out

    def _g_walk(self, plan, stmts, site_copies):
        """Process a statement list of the copied guard
        statement: a copied site Assign is replaced by its
        delivery statements; a nested selection If is folded to
        its taken branch (the _fold_selected_if precedent - the
        unselected class has no plan in this tree and must not
        be named in _init_state), composing the selection with
        the replayed guard around it; any other nested If is
        descended into. All other statements pass through
        untouched, to be replayed by the usual pipeline."""
        out = []
        for st in stmts:
            attr = site_copies.get(id(st))
            if attr is not None:
                out.extend(self._g_site_stmts(plan, attr))
                continue
            if isinstance(st, ast.If):
                selected = self._fold_selected_if(plan, st)
                if selected is not None:
                    for s2 in selected:
                        out.extend(self._g_walk(plan, [s2],
                                                site_copies))
                    continue
                st.body = self._g_walk(plan, st.body, site_copies)
                st.orelse = self._g_walk(plan, st.orelse,
                                         site_copies)
                out.append(st)
                continue
            out.append(st)
        return out

    def _g_surgeried(self, plan, stmt):
        """The replacement statement list for a top-level
        construct statement with every deliverable guarded site
        inside it replaced by its delivery (see _g_walk), or
        None when the statement contains no such site. Deliverable sites are the
        plan's acted-on guarded pairs (guarded_live) and its
        guard-off pair sites (guarded_off); a guarded pair that
        was not acted on (field-type gate failure, factory
        difference) is not deliverable - its emission stays
        bit-for-bit today's and its warning stands. Sites are
        located by node identity against plan.site_stmts,
        descending through If statements only - the same
        reachability _guard_chain certifies at build time."""
        deliverable = plan.guarded_live | plan.guarded_off
        if not deliverable or not isinstance(stmt, ast.If):
            return None
        wanted = {}
        for attr in deliverable:
            node = plan.site_stmts.get(attr)
            if node is not None:
                wanted[id(node)] = attr
        if not wanted:
            return None
        found = {}

        def rec(node):
            if id(node) in wanted:
                found[id(node)] = wanted[id(node)]
                return
            if isinstance(node, ast.If):
                for s2 in node.body:
                    rec(s2)
                for s2 in node.orelse:
                    rec(s2)

        rec(stmt)
        if not found:
            return None
        dup = copy.deepcopy(stmt)
        copies = {}

        def pair(a, b):
            copies[id(a)] = b
            for ca, cb in zip(ast.iter_child_nodes(a),
                              ast.iter_child_nodes(b)):
                pair(ca, cb)

        pair(stmt, dup)
        site_copies = {id(copies[oid]): attr
                       for oid, attr in found.items()}
        # The walk sees the statement itself first, so a
        # selection If at the head of the guard chain folds
        # exactly as a nested one does; the result is the
        # replacement statement list (one statement unless a
        # head selection folded to its branch).
        return self._g_walk(plan, [dup], site_copies)

    def _g_emit_folded(self, plan, stmt):
        """Guarded delivery for one statement of an init If
        whose test folded at generation time (the _fold_init_if
        path): the fold consumed the statement's own guard, so
        a guarded-live site sitting directly in the taken
        branch is delivered by the plain construction arm, and
        a nested If carrying deliverable sites goes through
        the guarded surgery. Returns True when the statement
        was emitted here. A guard-off site directly in the
        branch is not delivered here (its guard is the folded
        one, and the instance is absent from this tree either
        way) - it replays, as today."""
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 \
                and is_s_attr(stmt.targets[0]) \
                and stmt.targets[0].attr in plan.guarded_live \
                and plan.site_stmts.get(
                        stmt.targets[0].attr) is stmt:
            self._emit_sub_construction(plan, stmt.targets[0].attr)
            return True
        if isinstance(stmt, ast.If):
            g = self._g_surgeried(plan, stmt)
            if g is not None:
                for s2 in g:
                    self._emit_init_stmt(plan, s2)
                return True
        return False

    def _rem4_factory_rebind(self, plan, st):
        """REM-4 (mechanism N, emission half): the None-guard
        rebind of a callable construct parameter whose type
        Inference now takes from the embedding site's delivered
        factory (see _param_type's expr arm). The construct
        statement replays verbatim into _init_state, so for the
        embedded plan the rebind's lambda - the standalone
        fallback, whose product the standalone field was typed
        by - no longer type-checks against the
        Optional[Callable] the delivered factory pinned (Codon
        realizes the method once the class is used, and the
        lambda's product is not the field's entry type). The
        branch is dead for this plan: the only _init_state
        delivery passes the real factory, which is why
        _find_promoted already excludes the rebind when a parent
        bound one. Where the rebind's product provably differs
        from the delivered factory's entry type and that type is
        nullary-constructible (every field defaulted), the
        rebind is re-pointed at a fresh default entry of the
        delivered type - the value the fallback denotes for
        this entry type. Every other shape keeps the verbatim
        replay."""
        if not isinstance(st, ast.If) \
                or not all(isinstance(s2, ast.Pass)
                           for s2 in st.orelse) \
                or not isinstance(st.test, ast.Compare) \
                or len(st.test.ops) != 1 \
                or not isinstance(st.test.ops[0], ast.Is) \
                or not isinstance(st.test.left, ast.Name) \
                or len(st.test.comparators) != 1 \
                or not isinstance(st.test.comparators[0],
                                  ast.Constant) \
                or st.test.comparators[0].value is not None:
            return st
        pname = st.test.left.id
        if pname not in plan.info.param_names:
            return st
        t = self.tr._param_type(plan, pname)
        if t[0] == "optional":
            t = t[1]
        if t[0] != "callable":
            return st
        cargs, cret = t[1]
        if len(cargs) != 0 or cret[0] != "dataclass":
            return st
        dc = self.tr.dataclasses.get(cret[1])
        if dc is None or not all(
                dtext is not None for _n, _ft, dtext in dc.fields):
            return st
        entry = cret[1]
        for sub in st.body:
            if not isinstance(sub, ast.Assign) \
                    or len(sub.targets) != 1 \
                    or not isinstance(sub.targets[0], ast.Name) \
                    or sub.targets[0].id != pname \
                    or not isinstance(sub.value, ast.Lambda):
                continue
            prod = sub.value.body
            if isinstance(prod, ast.Call) \
                    and isinstance(prod.func, ast.Name) \
                    and prod.func.id == entry:
                continue
            if isinstance(prod, ast.Name) and prod.id == entry:
                continue
            if isinstance(prod, ast.Constant):
                pass  # a scalar fallback: provably not `entry`
            elif isinstance(prod, ast.Call) \
                    and isinstance(prod.func, ast.Name) \
                    and prod.func.id in self.tr.dataclasses:
                pass  # another dataclass: provably not `entry`
            else:
                continue
            sub.value = ast.Lambda(
                args=ast.arguments(
                    posonlyargs=[], args=[], vararg=None,
                    kwonlyargs=[], kw_defaults=[], kwarg=None,
                    defaults=[]),
                body=ast.Call(
                    func=ast.Name(id=entry, ctx=ast.Load()),
                    args=[], keywords=[]))
            return st
        return st

    def _emit_init_stmt(self, plan, stmt):
        if id(stmt) in getattr(self, "_elab_dead", ()):
            # R-4: dead-flow pruned with the add_constraints
            # call it only fed (see _elab_dead_stmts).
            return
        if _is_ifc_stmt(plan, stmt):
            return
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 \
                and isinstance(stmt.targets[0], ast.Attribute) \
                and isinstance(stmt.targets[0].value, ast.Attribute) \
                and isinstance(stmt.targets[0].value.value, ast.Name) \
                and stmt.targets[0].value.value.id == "s":
            key = (stmt.targets[0].value.attr, stmt.targets[0].attr)
            if key in plan.callback_stmts:
                rhs = self._cb_wiring_rhs(
                    plan, plan.sub_plans[key[0]], key[1],
                    plan.callback_stmts[key])
                self.L.append(
                    f"        self.{key[0]}.{key[1]} = {rhs}")
                return
        decl_name = _setattr_decl_name(plan, stmt)
        if decl_name is not None:
            self._emit_sub_construction(plan, decl_name)
            return
        st = _StripElab().visit(copy.deepcopy(stmt))
        if getattr(self, "_elab_dead", None):
            st = _strip_dead_subs(stmt, st, self._elab_dead)
        st = self._rem4_factory_rebind(plan, st)
        # Constant-fold the RHS of assignments against everything
        # known at generation time (bindings + locals folded so far).
        # This is what makes environment-gated construct locals (the
        # VAND pair tap's _pair_on) decidable: `bool(<environ>) and
        # bool(_pair_tag)` folds to False when the tag folds to "".
        #
        # REM-1 (mechanism O): the env is sound only for a name
        # whose value the fold has tracked exactly through every
        # replayed statement so far. Any name this statement binds
        # anywhere the replay emits it - an assignment inside a
        # For/While/If body, an AugAssign, a loop target - is
        # invalidated: the fold must never substitute a value the
        # emitted code no longer guarantees (the Bimodal/Gshare
        # halving loop mutated bank_bits inside the loop, and the
        # fold carried its pre-loop 0 into the post-loop store).
        # Only this statement's own tracked Assign fold (or
        # Name-copy propagation) re-establishes a name, and only
        # for its direct Name targets; every other bound name is
        # dropped from the env, never folded with a stale value.
        # The statement's own RHS still folds against the
        # pre-statement env, which is the value the RHS reads.
        bound = _init_bound_names(st)
        tracked = set()
        if isinstance(st, ast.Assign):
            ok, v = _fold_value(st.value, self._init_env)
            if ok:
                st.value = ast.Constant(value=v)
                for t in st.targets:
                    if isinstance(t, ast.Name):
                        self._init_env[t.id] = v
                        tracked.add(t.id)
            elif isinstance(st.value, ast.Name) \
                    and st.value.id in self._init_env:
                for t in st.targets:
                    if isinstance(t, ast.Name):
                        self._init_env[t.id] = \
                            self._init_env[st.value.id]
                        tracked.add(t.id)
        for name in bound - tracked:
            self._init_env.pop(name, None)
        # R-5 (f1): the init Rewriter carries inf/home like the
        # body Rewriter, so a bare call to a module helper in a
        # replayed construct statement resolves through the same
        # mh_ name rewriting body emission uses (MMU's
        # _state_dtlb = [_make_entry()] * N replayed the bare
        # name while the helper is emitted mh_mmu_cl__make_entry
        # and every body site uses that name). The env-gated
        # arms stay off: begin_body is never called here, so
        # self.env is None, exactly as before.
        st = Rewriter(plan, init_mode=True, inf=self.inf,
                      home=plan.info.module).visit(st)
        st = RenameS("self").visit(st)
        if hasattr(st, "lineno"):
            self.chunk_src[len(self.L)] = (
                plan.info, plan.info.model_line(st), "construct init")
        self.L.append(indent(_unparse_stmt(st), "        "))

    def emit(self):
        tr, root = self.tr, self.root
        L = self.L
        L.append("# GENERATED by gen_engine.py from the PyMTL3 model "
                 f"{root.cls_name} - do not edit.")
        L.append("# Interpretation part only (DESIGN.md Grill 1b): "
                 "state, blocks, methods, schedules, tick.")
        if any("extern" in r
               for r in tr.module_helpers.values()):
            # S-C: this engine carries sb_* extern declarations
            # (Codon @C) whose symbols libstatic_isa.so
            # provides; build harnesses key on this marker to
            # add the library to the link (run_builds does).
            L.append("# codon_cl: extern-link libstatic_isa.so")
        L.append("")
        # REM-4 (mechanism D): materialized module dict/set
        # constants are defined before every consumer (dataclass
        # defaults, helpers, component bodies all sit below).
        tr.collect_module_consts()
        for key in sorted(tr.module_consts,
                          key=lambda k: tr.module_consts[k]["emit"]):
            ent = tr.module_consts[key]
            L.append(f"{ent['emit']}: {ent['ann']} = {ent['text']}")
        if tr.module_consts:
            L.append("")
        if self._needs_vecbits_mirror():
            L.extend(_vecbits_mirror_lines(_vec_width()))
        for dc in self.topo_dataclasses():
            self.emit_dataclass(dc)
        for key in sorted(tr.module_helpers,
                          key=lambda k: tr.module_helpers[k]["emit"]):
            self.emit_module_helper(key)
        for plan in self.topo_plans():
            self.emit_component(plan)

        # ---- blocks as free functions over their own component ----
        emitted_blocks = set()
        for key, bid in sorted(tr.block_ids.items(),
                               key=lambda kv: kv[1]):
            if key == "__flip__":
                continue
            if (key[0], key[1]) in emitted_blocks:
                # D: one free function per (plan, block); the
                # per-owner ids all call it, each on its own
                # instance.
                continue
            emitted_blocks.add((key[0], key[1]))
            plan = tr.plans[key[0]]
            kind, node = plan.info.blocks[key[1]]
            L.append(f"def blk_{plan.key}_{key[1]}(s: {plan.key}):")
            body = self.rewritten_body(plan, node, rename_self=False,
                                       arg_types=[])
            self.add_body(body, plan.info, f"block {key[1]}", "    ")
            L.append("")
        L.append("def run_blk(h: int, blk_id: int):")
        first = True
        for key, bid in sorted(tr.block_ids.items(),
                               key=lambda kv: kv[1]):
            kw = "if" if first else "elif"
            first = False
            L.append(f"    {kw} blk_id == {bid}:")
            if key == "__flip__":
                L.append("        pass")
            else:
                plan = tr.plans[key[0]]
                # D: a pass-0 key carries its owner's engine
                # path - dispatch to that instance, not to the
                # shared plan's first instance. Ownerless keys
                # (pass 1 / restricted fallback) render the
                # plan's path, as before.
                path = key[2] if key[2] is not None else plan.path
                L.append(f"        blk_{plan.key}_{key[1]}"
                         f"(INSTS[h]{path})")
        if first:
            L.append("    pass")
        L.append("")

        # ---- schedules as data (List[int] block ids) ----
        for phase in ("ff", "flip", "update"):
            ids = ", ".join(str(i) for i in tr.schedules[phase])
            L.append(f"SCHED_{phase.upper()}: List[int] = [{ids}]")
        L.append("")
        L.append(f"INSTS: List[{root.key}] = []")
        L.append("")
        L.append("def tick_inst(h: int):")
        for phase in ("ff", "flip", "update"):
            L.append(f"    for blk_id in SCHED_{phase.upper()}:")
            L.append("        run_blk(h, blk_id)")
        L.append("")

        self.emit_field_table()
        self.emit_lifecycle()
        # REM-4 (mechanism A): the intern tables the export
        # wrappers index are emitted just before the exports
        # themselves - _flatten_arg has marked the used entries
        # by the time emit_method_exports runs, but the tables
        # must precede the wrappers in the file, so they are
        # rendered from the entries the Scanner's audit already
        # closed (any field audited at the root is emitted; an
        # unused table is inert).
        for key in sorted(tr.str_interns,
                          key=lambda k: tr.str_interns[k]["emit"]
                          or ""):
            ent = tr.str_interns[key]
            if ent["open"] is None:
                vals = ", ".join(repr(v) for v in ent["values"])
                L.append(f"{ent['emit']}: List[str] = [{vals}]")
        self.emit_method_exports()

        line_map = {}
        gen_line = 1
        for idx, chunk in enumerate(L):
            if idx in self.chunk_src:
                info, ml, ctx = self.chunk_src[idx]
                line_map[str(gen_line)] = {
                    "file": info.file, "line": ml, "context": ctx}
            gen_line += chunk.count("\n") + 1
        self.line_map = line_map
        return "\n".join(L) + "\n"

    def plan_paths(self):
        """All (plan, access_expr) pairs in the instance tree.
        The access path is accumulated through the traversal,
        NOT read from plan.path: a plan shared by sibling
        instances (the plan-sharing family) has ONE canonical
        path - its first instance's - so rendering plan.path at
        every occurrence pulses the first instance's reset for
        all of them and never pulses the others (eng_reset is
        this method's only consumer). Occurrence paths are the
        per-instance delivery D's dispatch keys also use."""
        out = []

        def visit(plan, path):
            out.append((plan, f"INSTS[h]{path}"))
            for attr in self._sub_attrs(plan):
                visit(plan.sub_plans[attr], f"{path}.{attr}")

        visit(self.root, "")
        return out

    def emit_lifecycle(self):
        tr, root, L = self.tr, self.root, self.L
        L.append("@export")
        L.append("def eng_create() -> int:")
        L.append(f"    INSTS.append({root.key}())")
        L.append("    return len(INSTS) - 1")
        L.append("")
        parts = self.plan_params_sig(root)
        cfg_sig = ", ".join(["h: int"] +
                            [f"{n}: {t}" for n, t, _ in parts])
        cfg_args = ", ".join(f"{n}={n}" for n, _, _ in parts)
        L.append("@export")
        L.append(f"def eng_configure({cfg_sig}):")
        L.append(f"    INSTS[h]._init_state({cfg_args})")
        L.append("")
        L.append("@export")
        L.append("def eng_reset(h: int):")
        for plan, path in self.plan_paths():
            L.append(f"    {path}.reset = True")
        L.append("    tick_inst(h)")
        for plan, path in self.plan_paths():
            L.append(f"    {path}.reset = False")
        L.append("")
        L.append("@export")
        L.append("def eng_tick(h: int):")
        L.append("    tick_inst(h)")

    # -- field table -----------------------------------------------------------

    def collect_leaves(self):
        """Leaf scalar accessors over the whole instance tree.

        Each leaf: {name, type ('int'|'bool'), read (expr), write
        ([stmt templates with {val}])}."""
        leaves = []

        def dc_leaves(dc_name, base_expr, prefix, guards=()):
            dc = self.tr.dataclasses.get(dc_name)
            if dc is None:
                # BL-1 guard: annotation_type's arms keep the
                # builtin names out of the dataclass kind, but a
                # field whose type names a class the translator
                # never registered (not a @dataclass in any
                # scanned module) must surface as a generation
                # problem naming the class and the field - never
                # as a KeyError crashing emit().
                raise UnresolvedDataclass(dc_name, prefix)
            for fname, ft, _ in dc.fields:
                if fname in dc.python_only_fields:
                    # S-A: python-only fields have no compiled
                    # slot, hence no field-table leaf.
                    continue
                emit_typed(ft, f"{base_expr}.{fname}",
                           f"{prefix}.{fname}", guards)

        def emit_typed(t, path, name, guards=()):
            # `path` is the assignable expression; `guards` are
            # enclosing Optional expressions that must be non-None
            # for the path to exist. Reads fold the guards into a
            # conditional; writes nest under them (a guarded read
            # expression is not an assignment target).
            def cond(extra=None):
                parts = [f"{g} is not None" for g in guards]
                if extra:
                    parts.append(extra)
                return " and ".join(parts)

            def wrap(write):
                lines = list(write)
                for g in reversed(guards):
                    lines = [f"if {g} is not None:"] + \
                        [f"    {l}" for l in lines]
                return lines

            k = t[0]
            if k in ("str", "float"):
                # The field-table ABI is int-only (Grill 11): string
                # and float leaves (config tags, tap labels) have no
                # representation and are not per-tick checkable state.
                return
            if k in ("int", "bool", "bits"):
                if k == "bits":
                    # The field-table ABI is int-only: convert at
                    # the leaf boundary.
                    read = f"int({path})" if not guards else \
                        f"(int({path}) if {cond()} else 0)"
                    write = wrap([f"{path} = UInt[{t[1]}]({{val}})"])
                else:
                    read = path if not guards else \
                        f"({path} if {cond()} else {zero_value(t)})"
                    write = wrap([f"{path} = {{val}}"])
                leaves.append({
                    "name": name, "type": "bool" if k == "bool" else "int",
                    "read": read, "write": write})
            elif k == "optional":
                inner = t[1]
                if inner[0] in ("str", "float"):
                    return
                if inner[0] in ("int", "bool", "bits"):
                    has = cond(f"{path} is not None")
                    if inner[0] == "bits":
                        rd = f"(int({path}) if {has} else 0)"
                        wr = wrap([f"{path} = UInt[{inner[1]}]({{val}})"])
                    else:
                        rd = f"({path} if {has} else 0)"
                        wr = wrap([f"{path} = {{val}}"])
                    leaves.append({
                        "name": name, "type":
                            "bool" if inner[0] == "bool" else "int",
                        "read": rd,
                        "write": wr})
                    leaves.append({
                        "name": name + "#present", "type": "int",
                        "read": f"(1 if {has} else 0)",
                        "write": wrap([f"if {{val}} == 0:",
                                       f"    {path} = None"])})
                elif inner[0] == "dataclass":
                    has = cond(f"{path} is not None")
                    leaves.append({
                        "name": name + "#present", "type": "int",
                        "read": f"(1 if {has} else 0)",
                        "write": wrap([f"if {{val}} == 0:",
                                       f"    {path} = None"])})
                    dc_leaves(inner[1], path, name,
                              guards + (path,))
            elif k == "dataclass":
                dc_leaves(t[1], path, name, guards)
            elif k == "list":
                pass  # handled by caller with instance lengths
            elif k == "tuple":
                for i, et in enumerate(t[1]):
                    emit_typed(et, f"{path}[{i}]", f"{name}[{i}]",
                               guards)

        def walk_plan(plan, base_expr, prefix, instance, top=False):
            declared = set()
            for fname, _ in plan.info.fields:
                if fname in plan.dropped_fields \
                        or fname in plan.aliases \
                        or fname in plan.ifc_arrays \
                        or fname in plan.callee_arrays \
                        or fname in plan.component_lists \
                        or fname in plan.backref_fields \
                        or fname in plan.backref_tuples \
                        or fname in plan.callback_fields:
                    continue
                if top and self.fields_mode == "interface" \
                        and fname not in plan.info.port_fields:
                    continue
                declared.add(fname)
                t = plan.field_types[fname]
                expr = f"{base_expr}.{fname}"
                nm = f"{prefix}{fname}" if prefix else fname
                if t[0] == "list":
                    inst_list = getattr(instance, fname, None) \
                        if instance is not None else None
                    n = len(inst_list) if inst_list is not None else 0
                    for i in range(n):
                        emit_typed(t[1], f"{expr}[{i}]", f"{nm}[{i}]")
                else:
                    emit_typed(t, expr, nm)
            for pname, t in plan.promoted.items():
                if top and self.fields_mode == "interface" \
                        and pname not in plan.info.port_fields:
                    continue
                if pname in declared:
                    # BL-2 (M2): the declared walk above already
                    # emitted this slot's leaves.
                    self._check_promoted_type(plan, pname, t)
                    continue
                emit_typed(t, f"{base_expr}.{pname}",
                           f"{prefix}{pname}" if prefix else pname)
            if top and self.fields_mode == "interface":
                return
            for attr, sub in plan.sub_plans.items():
                sub_inst = getattr(instance, attr, None) \
                    if instance is not None else None
                walk_plan(sub, f"{base_expr}.{attr}",
                          f"{prefix}{attr}." if prefix else f"{attr}.",
                          sub_inst)

        walk_plan(self.root, "INSTS[h]", "", self.root.instance, True)
        for i, leaf in enumerate(leaves):
            leaf["fid"] = i
        return leaves

    def emit_field_table(self):
        L = self.L
        self.field_table = self.collect_leaves()
        leaves = self.field_table
        indexed = list(enumerate(leaves))

        def read_chain(chunk):
            for j, (i, leaf) in enumerate(chunk):
                kw = "if" if j == 0 else "elif"
                L.append(f"    {kw} fid == {i}:")
                if leaf["type"] == "bool":
                    L.append(
                        f"        return 1 if {leaf['read']} else 0")
                else:
                    L.append(f"        return {leaf['read']}")

        def write_chain(chunk):
            for j, (i, leaf) in enumerate(chunk):
                kw = "if" if j == 0 else "elif"
                L.append(f"    {kw} fid == {i}:")
                for stmt in leaf["write"]:
                    v = "val != 0" if leaf["type"] == "bool" \
                        and "{val}" in stmt and "=" in stmt \
                        and "#present" not in leaf["name"] else "val"
                    L.append("        " + stmt.format(val=v))

        # R-0: above FIELD_CHAIN_MAX leaves the flat chain would
        # overflow Codon's parser stack (see the constant); split
        # the dispatch into per-range part functions of at most
        # FIELD_CHAIN_MAX branches each, behind a range dispatch.
        # The per-fid bodies are the flat chain's, unchanged;
        # only the dispatch topology differs.
        split = len(leaves) > FIELD_CHAIN_MAX
        chunks = [indexed[k:k + FIELD_CHAIN_MAX]
                  for k in range(0, len(leaves), FIELD_CHAIN_MAX)] \
            if split else []

        L.append("@export")
        L.append("def eng_num_fields() -> int:")
        L.append(f"    return {len(leaves)}")
        L.append("")
        if split:
            for p, chunk in enumerate(chunks):
                L.append(
                    f"def _eng_read_field_part{p}(h: int, fid: int)"
                    " -> int:")
                read_chain(chunk)
                L.append("    return 0")
                L.append("")
        L.append("@export")
        L.append("def eng_read_field(h: int, fid: int) -> int:")
        if not leaves:
            L.append("    return 0")
        elif split:
            for p, chunk in enumerate(chunks):
                kw = "if" if p == 0 else "elif"
                hi = chunk[-1][0] + 1
                L.append(f"    {kw} fid < {hi}:")
                L.append(
                    f"        return _eng_read_field_part{p}(h, fid)")
            L.append("    return 0")
        else:
            read_chain(indexed)
            L.append("    return 0")
        L.append("")
        if split:
            for p, chunk in enumerate(chunks):
                L.append(
                    f"def _eng_write_field_part{p}(h: int, fid: int,"
                    " val: int):")
                write_chain(chunk)
                L.append("")
        L.append("@export")
        L.append("def eng_write_field(h: int, fid: int, val: int):")
        if not leaves:
            # A leaf-less root (ViolationSink) has no write
            # arms: an empty body is not valid Codon (the read
            # side above has its `return 0` fallback; the write
            # side's is `pass`). Census of the emitter's other
            # def sites (BL-1): all are constant-bodied,
            # source-bodied behind an explicit empty guard, or
            # structurally non-empty - this was the only
            # data-dependent hole.
            L.append("    pass")
        elif split:
            for p, chunk in enumerate(chunks):
                kw = "if" if p == 0 else "elif"
                hi = chunk[-1][0] + 1
                L.append(f"    {kw} fid < {hi}:")
                L.append(
                    f"        _eng_write_field_part{p}(h, fid, val)")
        else:
            write_chain(indexed)
        L.append("")

    # -- method exports ---------------------------------------------------------

    def _flatten_arg(self, aname, t, params, builds, caps=None,
                     leaf=None, top=False):
        """Flatten one method argument into export params; returns the
        expression to pass to the method. A list flattens to a count
        parameter plus the per-index flattened element params, capped
        at the capacity proven by the cap tree (step A); the build
        line reconstructs the list truncated to the count. `leaf`
        carries the (dataclass, field) anchor of the value being
        flattened, for the str arm (REM-4 mechanism A)."""
        if t[0] in ("int", "bool", "float", "bits"):
            params.append((aname, "int"))
            if t[0] == "bool":
                # The ABI is int-only; convert back at reconstruction.
                return f"({aname} != 0)"
            return aname
        if t[0] == "str":
            # REM-4 (mechanism A): a str crosses the int-only ABI
            # as its intern code; the wrapper rebuilds the string
            # by indexing the table the engine carries (emitted
            # in emit()). The Scanner's _audit_str_leaves has
            # already refused any str leaf whose field set is not
            # closed, so a missing/open entry here is unreachable
            # on a checked-clean tree; fall back to the raw param
            # rather than crash if reached anyway.
            if leaf is None and top:
                # V-1 (link 10): a bare str argument of an
                # exported method crosses as a real str (see
                # _audit_str_leaves' top arm); the signature
                # renders the pair's "str" verbatim.
                params.append((aname, "str"))
                return aname
            params.append((aname, "int"))
            if leaf is not None:
                ent = self.tr.str_interns.get(leaf)
                if ent is not None and ent["open"] is None:
                    ent["used"] = True
                    return f"{ent['emit']}[{aname}]"
            return aname
        if t[0] == "dataclass":
            dc = self.tr.dataclasses[t[1]]
            sub = caps[1] if caps and caps[0] == "dc" else {}
            vals = []
            for fname, ft, _ in dc.fields:
                vals.append(self._flatten_arg(
                    f"{aname}_{fname}", ft, params, builds,
                    sub.get(fname), leaf=(t[1], fname)))
            builds.append(f"{aname} = {t[1]}({', '.join(vals)})")
            return aname
        if t[0] == "optional":
            inner_params = []
            sub = caps[1] if caps and caps[0] == "opt" else None
            expr = self._flatten_arg(aname, t[1], inner_params, builds,
                                     sub, leaf=leaf)
            params.extend(inner_params)
            params.append((f"{aname}_present", "int"))
            return f"({expr} if {aname}_present != 0 else None)"
        if t[0] == "tuple":
            subs = caps[1] if caps and caps[0] == "tuple" \
                else [None] * len(t[1])
            vals = [self._flatten_arg(f"{aname}_{i}", et, params,
                                      builds, s)
                    for i, (et, s) in enumerate(zip(t[1], subs))]
            return "(" + ", ".join(vals) + ")"
        if t[0] == "list":
            cap, sub = caps[1], caps[2]
            params.append((f"{aname}_count", "int"))
            vals = [self._flatten_arg(f"{aname}_{i}", t[1], params,
                                      builds, sub)
                    for i in range(cap)]
            builds.append(
                f"{aname} = [{', '.join(vals)}][:{aname}_count]")
            return aname
        params.append((aname, "int"))
        return aname

    def _return_exports(self, ifc, call, ret, args_sig):
        if not exportable_ret_v1(ret, self.tr.dataclasses):
            # A+B shape: the recursive projector.
            self._project_exports(ifc, call, ret, args_sig, [])
            return
        L = self.L
        sig = ", ".join(["h: int"] + [f"{n}: {ty}"
                                      for n, ty in args_sig])

        def one(suffix, body_lines, ret_int=True):
            L.append("@export")
            L.append(f"def eng_{ifc}{suffix}({sig})"
                     f"{' -> int' if ret_int else ''}:")
            for bl in body_lines:
                L.append(f"    {bl}")
            L.append("")

        if ret == NONE_T:
            one("", [call], ret_int=False)
        elif ret[0] == "tuple":
            for i in range(len(ret[1])):
                one(f"_{i}", [f"return {call}[{i}]"])
        elif ret[0] == "dataclass":
            dc = self.tr.dataclasses[ret[1]]
            for fname, ft, _ in dc.fields:
                if ft[0] == "bool":
                    one(f"_{fname}",
                        [f"return 1 if {call}.{fname} else 0"])
                elif ft[0] == "optional":
                    one(f"_{fname}",
                        [f"r = {call}",
                         f"return r.{fname} if r.{fname} is not None "
                         f"else 0"])
                    one(f"_{fname}_present",
                        [f"return 1 if {call}.{fname} is not None "
                         f"else 0"])
                else:
                    one(f"_{fname}", [f"return {call}.{fname}"])
        elif ret[0] == "optional" and ret[1][0] == "dataclass":
            dc = self.tr.dataclasses[ret[1][1]]
            one("_present",
                [f"return 1 if {call} is not None else 0"])
            for fname, ft, _ in dc.fields:
                if ft[0] == "bool":
                    one(f"_{fname}",
                        [f"r = {call}",
                         f"return 1 if r is not None and r.{fname} "
                         f"else 0"])
                elif ft[0] == "optional":
                    one(f"_{fname}",
                        [f"r = {call}",
                         f"return r.{fname} if r is not None and "
                         f"r.{fname} is not None else 0"])
                    one(f"_{fname}_present",
                        [f"r = {call}",
                         f"return 1 if r is not None and "
                         f"r.{fname} is not None else 0"])
                else:
                    one(f"_{fname}",
                        [f"r = {call}",
                         f"return r.{fname} if r is not None else "
                         f"{zero_value(ft)}"])
        elif ret[0] == "optional":
            one("", [f"r = {call}",
                     f"return r if r is not None else 0"])
            one("_present",
                [f"return 1 if {call} is not None else 0"])
        elif ret[0] == "bool":
            one("", [f"return 1 if {call} else 0"])
        else:
            one("", [f"return {call}"])

    def _project_exports(self, ifc, call, ret, args_sig, builds):
        """A+B projection for return shapes outside the v1 grammar
        (nested dataclasses, dataclass/str/list elements and fields,
        list-carrying dataclasses). One int export per scalar leaf,
        following the v1 naming where a v1 shape exists: dataclass
        fields and tuple elements extend the suffix, optionals gain
        a _present companion. Lists gain a _count export plus
        indexed element exports (the index rides as an extra
        trailing int parameter, so no capacity proof is needed on
        the return side); strs gain _len and indexed _chr exports.
        Every body binds r = call once; a leaf under a guard (an
        enclosing Optional or a list index bound) folds the guard
        into a conditional that returns 0 when it fails."""
        acc = []  # (suffix, extra_params, body_line)

        def leaf(suffix, params, core, guard):
            if guard:
                acc.append((suffix, params,
                            f"return {core} if {guard} else 0"))
            else:
                acc.append((suffix, params, f"return {core}"))

        def proj(suffix, expr, t, guard, params):
            if t == NONE_T:
                acc.append((suffix, params, "return 0"))
                return
            k = t[0]
            if k in ("int", "bits"):
                leaf(suffix, params,
                     f"int({expr})" if k == "bits" else expr, guard)
            elif k == "bool":
                leaf(suffix, params, f"(1 if {expr} else 0)", guard)
            elif k == "str":
                leaf(suffix + "_len", params, f"len({expr})", guard)
                ci = f"idx{len(params)}"
                cond = f"{ci} < len({expr})"
                if guard:
                    cond = f"{guard} and {cond}"
                acc.append((suffix + "_chr", params + [ci],
                            f"return ord({expr}[{ci}]) "
                            f"if {cond} else 0"))
            elif k == "tuple":
                for i, e in enumerate(t[1]):
                    proj(f"{suffix}_{i}", f"{expr}[{i}]", e,
                         guard, params)
            elif k == "dataclass":
                dc = self.tr.dataclasses[t[1]]
                for fname, ft, _ in dc.fields:
                    proj(f"{suffix}_{fname}", f"{expr}.{fname}", ft,
                         guard, params)
            elif k == "optional":
                cond = f"{expr} is not None"
                if guard:
                    cond = f"{guard} and {cond}"
                acc.append((suffix + "_present", params,
                            f"return 1 if {cond} else 0"))
                proj(suffix, expr, t[1], cond, params)
            elif k == "list":
                ip = f"idx{len(params)}"
                leaf(suffix + "_count", params, f"len({expr})", guard)
                eguard = f"{ip} < len({expr})"
                if guard:
                    eguard = f"{guard} and {eguard}"
                proj(suffix + "_elem", f"{expr}[{ip}]", t[1],
                     eguard, params + [ip])
            else:
                raise AssertionError(f"unprojectable type {t}")

        proj("", "r", ret, None, [])
        sig_head = ", ".join(["h: int"] + [f"{n}: {ty}"
                                           for n, ty in args_sig])
        L = self.L
        for suffix, params, body in acc:
            sig = sig_head + "".join(f", {p}: int" for p in params)
            L.append("@export")
            L.append(f"def eng_{ifc}{suffix}({sig}) -> int:")
            for b in builds:
                L.append(f"    {b}")
            L.append(f"    r = {call}")
            L.append(f"    {body}")
            L.append("")

    def _export_argnames(self, node):
        """The parameter names paired with an interface
        method's signature slots at an export. The slots
        exclude a leading receiver (the REM-2 pairing: _sig
        creates them receiver-free and the class-method
        emission emits the method with self), so the name
        list drops it too. At baseline the export harvest
        took the bound def's RAW parameter list - a
        class-body def's leading s / self (the component
        instance) became a phantom int argument in the
        wrapper and was passed into the method's self slot
        (V-1 link 4: FUPool's five eng_fu_operand_*
        wrappers)."""
        names = [a.arg for a in node.args.args] if node else []
        if names and names[0] in ("s", "self"):
            names = names[1:]
        return names

    def emit_method_exports(self):
        root = self.root
        for ifc, (mref, rref, _) in root.info.interfaces.items():
            sig = root.method_sigs.get(ifc)
            mnode = _ref_node(root.info, mref)
            argnames = self._export_argnames(mnode)
            params, builds = [], []
            call_args = []
            for i, an in enumerate(argnames):
                t = sig[0][i] if sig and i < len(sig[0]) else UNKNOWN
                call_args.append(self._flatten_arg(
                    an, t, params, builds,
                    self.tr._caps_for_param(root, mnode, an, t),
                    top=True))
            args_sig = list(params)
            call = f"INSTS[h].{ifc}({', '.join(call_args)})"
            if builds:
                # Rebuild the export with build lines before the call:
                # _return_exports emits plain bodies; wrap by emitting
                # manually here.
                self._return_exports_with_builds(
                    ifc, call, sig[1] if sig else NONE_T, args_sig,
                    builds)
            else:
                self._return_exports(ifc, call,
                                     sig[1] if sig else NONE_T, args_sig)
            if rref is not None:
                L = self.L
                rnode = _ref_node(root.info, rref)
                rargnames = self._export_argnames(rnode)
                rsig = root.rdy_sigs.get(ifc)
                rparams, rbuilds = [], []
                rcall_args = []
                for i, an in enumerate(rargnames):
                    t = rsig[0][i] if rsig and i < len(rsig[0]) \
                        else UNKNOWN
                    rcall_args.append(self._flatten_arg(
                        an, t, rparams, rbuilds,
                        self.tr._caps_for_param(root, rnode, an, t),
                        top=True))
                rsig_str = ", ".join(
                    ["h: int"] + [f"{n}: {ty}" for n, ty in rparams])
                L.append("@export")
                L.append(f"def eng_{ifc}_rdy({rsig_str}) -> int:")
                for b in rbuilds:
                    L.append(f"    {b}")
                L.append(f"    return 1 if INSTS[h].{ifc}_rdy"
                         f"({', '.join(rcall_args)}) else 0")
                L.append("")
        # Root port aliases (cluster 6): the alias is part of the
        # root's interface surface, so it gains forwarding exports
        # onto the owning subcomponent's interface methods.
        for name, chain in root.aliases.items():
            resolved = self.inf._resolve_chain_ifc(root, chain) \
                if self.inf is not None else None
            if resolved is None:
                continue
            tplan, ifc = resolved
            if ifc not in tplan.info.interfaces:
                continue
            mref, rref, _ = tplan.info.interfaces[ifc]
            sig = tplan.method_sigs.get(ifc)
            mnode = _ref_node(tplan.info, mref)
            argnames = self._export_argnames(mnode)
            params, builds = [], []
            call_args = []
            for i, an in enumerate(argnames):
                t = sig[0][i] if sig and i < len(sig[0]) else UNKNOWN
                call_args.append(self._flatten_arg(
                    an, t, params, builds,
                    self.tr._caps_for_param(tplan, mnode, an, t),
                    top=True))
            args_sig = list(params)
            call = (f"INSTS[h].{'.'.join(chain)}"
                    f"({', '.join(call_args)})")
            if builds:
                self._return_exports_with_builds(
                    name, call, sig[1] if sig else NONE_T, args_sig,
                    builds)
            else:
                self._return_exports(name, call,
                                     sig[1] if sig else NONE_T,
                                     args_sig)
            if rref is not None:
                L = self.L
                rnode = _ref_node(tplan.info, rref)
                rargnames = self._export_argnames(rnode)
                rsig = tplan.rdy_sigs.get(ifc)
                rparams, rbuilds = [], []
                rcall_args = []
                for i, an in enumerate(rargnames):
                    t = rsig[0][i] if rsig and i < len(rsig[0]) \
                        else UNKNOWN
                    rcall_args.append(self._flatten_arg(
                        an, t, rparams, rbuilds,
                        self.tr._caps_for_param(tplan, rnode, an, t),
                        top=True))
                rsig_str = ", ".join(
                    ["h: int"] + [f"{n}: {ty}" for n, ty in rparams])
                L.append("@export")
                L.append(f"def eng_{name}_rdy({rsig_str}) -> int:")
                for b in rbuilds:
                    L.append(f"    {b}")
                L.append(f"    return 1 if INSTS[h]."
                         f"{'.'.join(chain)}_rdy"
                         f"({', '.join(rcall_args)}) else 0")
                L.append("")

    def _return_exports_with_builds(self, ifc, call, ret, args_sig,
                                    builds):
        # Same shapes as _return_exports, with arg-construction lines
        # prepended. Only scalar/dataclass returns are supported here.
        L = self.L
        sig = ", ".join(["h: int"] + [f"{n}: {ty}"
                                      for n, ty in args_sig])
        if ret == NONE_T:
            L.append("@export")
            L.append(f"def eng_{ifc}({sig}):")
            for b in builds:
                L.append(f"    {b}")
            L.append(f"    {call}")
            L.append("")
        elif ret[0] == "bool":
            L.append("@export")
            L.append(f"def eng_{ifc}({sig}) -> int:")
            for b in builds:
                L.append(f"    {b}")
            L.append(f"    return 1 if {call} else 0")
            L.append("")
        elif ret[0] in ("tuple", "dataclass", "optional", "list"):
            # Composite return with arg builds: the old fall-through
            # emitted the raw call as an int (broken); the A+B
            # projector emits the real per-leaf exports.
            self._project_exports(ifc, call, ret, args_sig, builds)
        else:
            L.append("@export")
            L.append(f"def eng_{ifc}({sig}) -> int:")
            for b in builds:
                L.append(f"    {b}")
            L.append(f"    return {call}")
            L.append("")

class _Gentime:
    pass


_GENTIME = _Gentime()


def _init_bound_names(stmt):
    """Plain names a replayed init statement binds in the construct
    scope (REM-1, mechanism O): every Name stored to anywhere in
    the statement - Assign/AugAssign/AnnAssign targets including
    destructuring, For targets, walrus targets, `del` targets -
    plus except-handler names, import aliases, match-capture
    names, and the names of nested def/class statements. Nested
    def/class/lambda BODIES are separate scopes and are not
    descended into; their decorators, defaults and bases ARE
    evaluated in the enclosing scope, so those are walked.
    Comprehension targets do not leak in Python 3 and are
    excluded; a walrus inside a comprehension binds in the
    enclosing scope (PEP 572), so a comprehension's iter/ifs are
    walked (its element expressions are reached through the
    enclosing expression's own walk)."""
    bound = set()

    class V(ast.NodeVisitor):
        def visit_Name(self, node):
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                bound.add(node.id)

        def _visit_def(self, node):
            bound.add(node.name)
            for d in node.decorator_list:
                self.visit(d)
            for d in node.args.defaults:
                self.visit(d)
            for d in node.args.kw_defaults:
                if d is not None:
                    self.visit(d)
            if node.returns is not None:
                self.visit(node.returns)

        visit_FunctionDef = _visit_def
        visit_AsyncFunctionDef = _visit_def

        def visit_ClassDef(self, node):
            bound.add(node.name)
            for d in node.decorator_list:
                self.visit(d)
            for b in node.bases:
                self.visit(b)
            for kw in node.keywords:
                self.visit(kw)

        def visit_Lambda(self, node):
            for d in node.args.defaults:
                self.visit(d)
            for d in node.args.kw_defaults:
                if d is not None:
                    self.visit(d)

        def visit_comprehension(self, node):
            self.visit(node.iter)
            for cond in node.ifs:
                self.visit(cond)

        def visit_ExceptHandler(self, node):
            if node.name:
                bound.add(node.name)
            self.generic_visit(node)

        def visit_Import(self, node):
            for a in node.names:
                bound.add((a.asname or a.name).split(".")[0])

        def visit_ImportFrom(self, node):
            for a in node.names:
                if a.name != "*":
                    bound.add(a.asname or a.name)

        def visit_MatchAs(self, node):
            if node.name:
                bound.add(node.name)
            self.generic_visit(node)

        def visit_MatchStar(self, node):
            if node.name:
                bound.add(node.name)

        def visit_MatchMapping(self, node):
            if node.rest:
                bound.add(node.rest)
            self.generic_visit(node)

    V().visit(stmt)
    return bound


def _fold_test(node, env):
    """Three-valued fold of a construct-init test; None = undecidable."""
    if isinstance(node, ast.Constant):
        return bool(node.value)
    if isinstance(node, ast.Name):
        if node.id in env:
            v = env[node.id]
            return True if v is _GENTIME else bool(v)
        return None
    if isinstance(node, ast.BoolOp):
        vals = [_fold_test(v, env) for v in node.values]
        if isinstance(node.op, ast.And):
            if any(v is False for v in vals):
                return False
            if all(v is not None for v in vals):
                return all(vals)
            return None
        if any(v is True for v in vals):
            return True
        if all(v is not None for v in vals):
            return any(vals)
        return None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        v = _fold_test(node.operand, env)
        return None if v is None else not v
    if isinstance(node, ast.Compare) and len(node.ops) == 1 \
            and isinstance(node.ops[0], (ast.Is, ast.IsNot)):
        left = node.left
        right = node.comparators[0]
        lv = None
        if isinstance(left, ast.Name) and left.id in env:
            lv = env[left.id]
        if isinstance(right, ast.Constant) and right.value is None \
                and lv is not None:
            is_none = lv is None
            return is_none if isinstance(node.ops[0], ast.Is) \
                else not is_none
        return None
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
            and node.func.id == "bool" and len(node.args) == 1:
        return _fold_test(node.args[0], env)
    return None


def _fold_value(node, env):
    """Fold an init-path expression to a literal value at generation
    time. Returns (True, value) or (False, None). BoolOp folds use
    short-circuit semantics: `A and B` is False when any operand
    folds False (the remaining operands here are pure reads)."""
    if isinstance(node, ast.Constant):
        return True, node.value
    if isinstance(node, ast.Name):
        if node.id in env and env[node.id] is not _GENTIME:
            return True, env[node.id]
        return False, None
    if isinstance(node, ast.BoolOp):
        b = _fold_test(node, env)
        return (True, b) if b is not None else (False, None)
    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.Not):
            b = _fold_test(node.operand, env)
            return (True, not b) if b is not None else (False, None)
        ok, v = _fold_value(node.operand, env)
        if ok and isinstance(node.op, ast.USub):
            return True, -v
        if ok and isinstance(node.op, ast.UAdd):
            return True, +v
        return False, None
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
            and len(node.args) == 1:
        if node.func.id == "bool":
            b = _fold_test(node.args[0], env)
            return (True, b) if b is not None else (False, None)
        if node.func.id in ("int", "str"):
            ok, v = _fold_value(node.args[0], env)
            if ok:
                return True, int(v) if node.func.id == "int" else str(v)
        return False, None
    if isinstance(node, ast.BinOp):
        ok1, v1 = _fold_value(node.left, env)
        ok2, v2 = _fold_value(node.right, env)
        if ok1 and ok2:
            try:
                if isinstance(node.op, ast.Add):
                    return True, v1 + v2
                if isinstance(node.op, ast.Sub):
                    return True, v1 - v2
                if isinstance(node.op, ast.Mult):
                    return True, v1 * v2
                if isinstance(node.op, ast.FloorDiv):
                    return True, v1 // v2
                if isinstance(node.op, ast.Mod):
                    return True, v1 % v2
                if isinstance(node.op, ast.BitAnd):
                    return True, v1 & v2
                if isinstance(node.op, ast.BitOr):
                    return True, v1 | v2
                if isinstance(node.op, ast.LShift):
                    return True, v1 << v2
                if isinstance(node.op, ast.RShift):
                    return True, v1 >> v2
            except Exception:
                return False, None
        return False, None
    if isinstance(node, ast.Compare):
        b = _fold_test(node, env)
        return (True, b) if b is not None else (False, None)
    return False, None


    # -- blocks, dispatch, lifecycle ------------------------------------------

# ----------------------------------------------------------------------
# main
# ----------------------------------------------------------------------

def _block_id_name(k):
    """fields.json name for a block-id key. Owner-carrying keys
    (D: (plan, block, owner engine path)) serialize with their
    path - two ids of one (plan, block) under a single name
    would collide in the map. Ownerless keys keep the historical
    Class.block form. No in-repo parser consumes these names
    (verified by grep over the tree at the S1+D landing)."""
    if not isinstance(k, tuple):
        return k
    if len(k) > 2 and k[2] is not None:
        return f"{k[0]}.{k[1]}@{k[2]}"
    return f"{k[0]}.{k[1]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", required=True)
    ap.add_argument("--class", dest="cls", required=True)
    ap.add_argument("--param", action="append", default=[],
                    help="name=value elaboration parameter")
    ap.add_argument("--out", default="gen_engine.codon")
    ap.add_argument("--fields", default="fields.json")
    ap.add_argument("--fields-mode", default="interface",
                    choices=["interface", "all"])
    ap.add_argument("--report", default="gen_report.txt")
    ap.add_argument("--map", dest="map", default="gen_engine.map.json")
    a = ap.parse_args()

    params = {}
    for p in a.param:
        k, v = p.split("=", 1)
        params[k] = int(v)

    mod = importlib.import_module(a.module)
    cls = getattr(mod, a.cls)
    tr = Translator(cls, params)
    root_info = tr.get_info(cls)

    dut = None
    try:
        dut = cls(**params)
        dut.apply(DefaultPassGroup())
    except Exception as e:
        tr.diags.add(
            ERROR, root_info, None, "elaboration",
            "PyMTL3 elaboration failed - the model cannot be "
            "elaborated, so translation cannot proceed. PyMTL3's "
            f"own report:\n{type(e).__name__}: {str(e)[:1500]}")

    root_plan = None
    inf = None
    if dut is not None:
        try:
            root_plan = tr.build_root(dut)
            tr.collect_module_helpers()
            inf = Inference(tr)
            tr.inf = inf
            inf.run()
            tr.resolve_unwired_callers()
            tr.resolve_wired_callers()
            Scanner(tr).scan_all()
            tr.build_schedules(root_plan, dut)
            for plan in tr.plans.values():
                tr.reset_coverage(plan)
        except Exception as e:
            import traceback
            tr.diags.add(
                ERROR, root_info, None, "generator",
                "the generator itself failed while analyzing the "
                f"model:\n{traceback.format_exc()[-1500:]}")

    report = tr.diags.render(cls.__name__, root_info.file)
    print(report)
    with open(a.report, "w") as f:
        f.write(report + "\n")
    if len(tr.diags):
        print(f"GENERATION REFUSED: {len(tr.diags)} problem(s) - "
              f"see {a.report}")
        return 2

    em = Emitter(tr, root_plan, inf, fields_mode=a.fields_mode)
    try:
        src = em.emit()
    except UnresolvedDataclass as e:
        # BL-1: a field type naming an unregistered dataclass
        # is a generation problem, reported cleanly - not a
        # generator failure with a traceback.
        tr.diags.add(
            ERROR, root_info, None, "field table", str(e))
        report = tr.diags.render(cls.__name__, root_info.file)
        print(report)
        with open(a.report, "w") as f:
            f.write(report + "\n")
        print(f"GENERATION REFUSED: {len(tr.diags)} problem(s) - "
              f"see {a.report}")
        return 2
    except (UnresolvableDefault, PromotedFieldMismatch) as e:
        # BL-2: an unfoldable signature default (M6) or a
        # promoted/declared field type mismatch (M2) is a
        # generation problem, reported cleanly - not an
        # undefined name or a duplicate attribute left for
        # the Codon build.
        tr.diags.add(
            ERROR, root_info, None, e.context, str(e))
        report = tr.diags.render(cls.__name__, root_info.file)
        print(report)
        with open(a.report, "w") as f:
            f.write(report + "\n")
        print(f"GENERATION REFUSED: {len(tr.diags)} problem(s) - "
              f"see {a.report}")
        return 2
    except Exception:
        import traceback
        tr.diags.add(
            ERROR, root_info, None, "generator",
            "the generator itself failed while emitting the "
            f"engine:\n{traceback.format_exc()[-1500:]}")
        report = tr.diags.render(cls.__name__, root_info.file)
        print(report)
        with open(a.report, "w") as f:
            f.write(report + "\n")
        print(f"GENERATION REFUSED: {len(tr.diags)} problem(s) - "
              f"see {a.report}")
        return 2
    with open(a.out, "w") as f:
        f.write(src)
    with open(a.map, "w") as f:
        json.dump(em.line_map, f, indent=2)
    meta = {
        "class": cls.__name__,
        "fields_mode": a.fields_mode,
        "params": params,
        "fields": [{"fid": lf["fid"], "name": lf["name"],
                    "type": lf["type"], "words": 1}
                   for lf in em.field_table],
        "interfaces": {
            ifc: {"return": (codon_type(
                root_plan.method_sigs[ifc][1])
                if ifc in root_plan.method_sigs else "none")}
            for ifc in root_plan.info.interfaces},
        "schedules": tr.schedules,
        "block_ids": {_block_id_name(k): v
                      for k, v in tr.block_ids.items()},
        "reset_covered_fields": {
            p.key: p.covered_fields for p in tr.plans.values()},
    }
    with open(a.fields, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"generated {a.out} ({len(src.splitlines())} lines) + "
          f"{a.fields} + {a.map}")
    print(f"fields: {[lf['name'] for lf in em.field_table]}")
    print(f"blocks: {tr.block_ids}")
    print(f"schedules: {tr.schedules}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
