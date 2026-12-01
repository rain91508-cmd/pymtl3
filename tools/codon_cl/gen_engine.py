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
import importlib
import inspect
import json
import sys

from pymtl3 import Component, DefaultPassGroup

OUT_OF_DIALECT = "OUT_OF_DIALECT"
NOT_IMPLEMENTED = "NOT_IMPLEMENTED"
ERROR = "ERROR"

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


def codon_type(t):
    k = t[0]
    if k in ("int", "bool", "str", "float"):
        return k
    if k == "bits":
        return f"UInt[{t[1]}]"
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
    if {a, b} == {INT, BOOL}:
        return INT
    if a[0] == "list" and b[0] == "list":
        u = unify(a[1], b[1])
        return ("list", u) if u != UNKNOWN else UNKNOWN
    if a[0] == "tuple" and b[0] == "tuple" and len(a[1]) == len(b[1]):
        us = [unify(x, y) for x, y in zip(a[1], b[1])]
        return ("tuple", tuple(us)) if UNKNOWN not in us else UNKNOWN
    return UNKNOWN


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

    def add(self, category, info, node, context, message):
        if info is not None and node is not None:
            line = info.model_line(node)
            end = info.model_line(node, end=True)
            src = info.source_text(line, end, node)
            file = info.file_of(node)
        elif info is not None:
            line, end, src, file = None, None, "", info.file
        else:
            line, end, src, file = None, None, "", "<unknown>"
        self.items.append({
            "category": category, "file": file, "line": line,
            "end_line": end, "context": context,
            "message": message, "source": src})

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
            return head + "\nno problems - model is translatable\n"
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
        return "\n".join(out)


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
    return out


def s_field_of(target):
    """Field name if target is s.<f>, s.<f>[...], or s.<f>.<sub>."""
    n = target
    while isinstance(n, (ast.Subscript, ast.Attribute)):
        if isinstance(n, ast.Attribute) \
                and isinstance(n.value, ast.Name) and n.value.id == "s":
            return n.attr
        n = n.value
    return None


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
        self.field_nodes = {}
        self.blocks = {}        # name -> (kind, FunctionDef)
        self.closures = {}      # name -> FunctionDef
        self.interfaces = {}    # ifc -> (method_ref, rdy_ref, stmt)
        self.caller_ports = {}  # name -> stmt
        self.connections = {}   # caller -> (sub_attr, callee_name)
        self.subcomponents = {}  # attr -> (cls_name, Call node, stmt)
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
            self.subcomponents[attr] = (sub_cls.__name__, val, stmt)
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

def annotation_type(text):
    text = text.strip()
    simple = {"int": INT, "bool": BOOL, "str": STR, "float": FLOAT}
    if text in simple:
        return simple[text]
    if text.startswith("Optional[") and text.endswith("]"):
        inner = annotation_type(text[len("Optional["):-1])
        return ("optional", inner) if inner != UNKNOWN else UNKNOWN
    if text.startswith("List[") and text.endswith("]"):
        inner = annotation_type(text[len("List["):-1])
        return ("list", inner) if inner != UNKNOWN else UNKNOWN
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
                t = annotation_type(ast.unparse(stmt.annotation))
                dnode = stmt.value if stmt.value is not None \
                    else defaults.get(name)
                dtext = None
                if dnode is not None:
                    try:
                        dtext = repr(eval(
                            compile(ast.Expression(dnode), "<dc>", "eval"),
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
        self.locked = set()           # fields whose type came from a value
        self.dropped_fields = set()   # fields bound to gentime params
        self.promoted = {}            # captured local name -> Type
        self.sub_plans = {}           # attr -> Plan
        self.helper_sigs = {}         # name -> ([arg Types], ret Type)
        self.method_sigs = {}         # ifc -> ([arg Types], ret Type)
        self.rdy_sigs = {}            # ifc -> ([arg Types], ret Type)
        self.covered_fields = []
        self.backref_fields = {}      # name -> target Plan (pattern A)
        self.backref_wiring = []      # (chain, name, value_chain):
                                      # setattr declarations this
                                      # plan makes on its descendants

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
        self.dataclasses = {}         # name -> DataclassInfo
        self.dc_classes = {}          # name -> class obj
        self._plain_class_verdicts = {}  # name -> bool (mirrorable)
        self.inf = None               # Inference, set by the driver
        self.root_cls = root_cls
        self.root_params = root_params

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
                self._register_type_class(t)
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

    def _register_type_class(self, t):
        if t[0] == "dataclass":
            # Resolve the class object from any known module.
            if t[1] not in self.dc_classes:
                for info in self.infos.values():
                    obj = info.module_lookup(t[1])
                    if self._is_mirror_class(obj):
                        self.register_dataclass(obj)
                        break
        elif t[0] in ("list", "optional"):
            self._register_type_class(t[1])
        elif t[0] == "dict":
            self._register_type_class(t[1])
            self._register_type_class(t[2])
        elif t[0] == "tuple":
            for e in t[1]:
                self._register_type_class(e)

    def scan_module_dataclasses(self, info):
        for obj in info.module.__dict__.values():
            if isinstance(obj, type) and dc_mod.is_dataclass(obj):
                self.register_dataclass(obj)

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
        self._build_plan(plan)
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
                plan.field_types[name] = t
                if t not in (UNKNOWN, NONE_T):
                    plan.locked.add(name)
                self._register_type_class(t)
            else:
                plan.field_types[name] = UNKNOWN
        # Subcomponents (recursive).
        for attr, (sub_name, call_node, stmt) in info.subcomponents.items():
            sub_cls = info._callable_class(call_node.func)
            sub_inst = getattr(inst, attr, None) if inst is not None \
                else None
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
            if sub.key in self.plans:
                sub = self.plans[sub.key]
            else:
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
        return ("expr", ast.unparse(node))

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
        for name in sorted(promoted):
            if name in plan.gentime:
                continue  # references are rewritten to the binding
            t = UNKNOWN
            for anode in info.local_assigns.get(name, []):
                t = unify(t, self._construct_rhs_type(plan, anode.value))
            if name in info.param_names:
                t = unify(t, self._param_type(plan, name))
            plan.promoted[name] = t

    def _param_type(self, plan, name):
        b = plan.bindings.get(name)
        if b and b[0] in ("literal", "runtime"):
            return value_type(b[1])
        dtext = dict(plan.info.params).get(name)
        if dtext:
            v = self._eval_default(plan.info, dtext)
            if v is not self._FAIL:
                return value_type(v)
        return INT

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
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            lt = self._construct_rhs_type(plan, node.left)
            if lt[0] == "list":
                return lt
            return UNKNOWN
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in plan.info.closures:
            return UNKNOWN  # helper return; inference fills it later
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

    # -- signature bookkeeping -------------------------------------------

    def _sig(self, table, key, node):
        if key not in table:
            nargs = len(node.args.args) - 1 \
                if node.args.args and node.args.args[0].arg in ("s", "self") \
                else len(node.args.args)
            table[key] = ([UNKNOWN] * nargs, NONE_T)
            self.changed = True
        return table[key]

    def _unify_into(self, cur, new):
        u = unify(cur, new)
        if u == UNKNOWN and cur not in (UNKNOWN, NONE_T):
            return cur  # conflicting evidence: keep the concrete type
        if u != cur:
            self.changed = True
            return u
        return cur

    def _record_args(self, table, key, node, plan, locals_, arg_nodes,
                     kw_nodes=None):
        args, _ = self._sig(table, key, node)
        if kw_nodes:
            names = self._arg_names(node, plan is None)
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
                args[i] = self._unify_into(args[i], t)
                # Reverse flow: passing s.<field> to a callable whose
                # parameter type is (or becomes) known types the field.
                if plan is not None and is_s_attr(a) \
                        and args[i] != UNKNOWN:
                    self._field_write(plan, a.attr, args[i], elem=False)

    # -- expression typing -------------------------------------------------

    def expr_type(self, node, plan, locals_):
        if node is None:
            return NONE_T
        if isinstance(node, ast.Constant):
            return value_type(node.value)
        if isinstance(node, ast.Name):
            if node.id in locals_:
                return locals_[node.id]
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
            kt, vt = UNKNOWN, UNKNOWN
            for k in node.keys:
                if k is not None:
                    kt = unify(kt, self.expr_type(k, plan, locals_))
            for v in node.values:
                vt = unify(vt, self.expr_type(v, plan, locals_))
            return ("dict", kt, vt)
        return UNKNOWN

    def _attr_type(self, node, plan, locals_):
        if plan is not None and is_s_attr(node):
            a = node.attr
            if a in plan.field_types:
                return plan.field_types[a]
            if a in plan.info.constants:
                return value_type(plan.info.constants[a])
            if a in plan.sub_plans:
                return ("component", plan.sub_plans[a].key)
            if a in plan.backref_fields:
                return ("component", plan.backref_fields[a].key)
            return UNKNOWN
        if plan is not None and isinstance(node.value, ast.Attribute) \
                and is_s_attr(node.value):
            sub = plan.sub_plans.get(node.value.attr)
            if sub is not None:
                if node.attr in sub.field_types:
                    return sub.field_types[node.attr]
                if node.attr in sub.info.constants:
                    return value_type(sub.info.constants[node.attr])
                if node.attr in sub.backref_fields:
                    return ("component",
                            sub.backref_fields[node.attr].key)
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
                if node.attr in sub.sub_plans:
                    return ("component", sub.sub_plans[node.attr].key)
                if node.attr in sub.backref_fields:
                    return ("component",
                            sub.backref_fields[node.attr].key)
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
        return UNKNOWN

    def _call_type(self, node, plan, locals_):
        func = node.func
        args = list(node.args) + [k.value for k in node.keywords]
        if isinstance(func, ast.Name):
            fn = func.id
            if fn == "int":
                return INT
            if fn == "bool":
                return BOOL
            if fn == "str":
                return STR
            if fn == "len":
                return INT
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
                for kw in node.keywords:
                    if kw.arg:
                        self._refine_dc_field(
                            fn, kw.arg,
                            self.expr_type(kw.value, plan, locals_))
                return ("dataclass", fn)
            if plan is not None and fn in plan.info.closures:
                self._record_args(plan.helper_sigs, fn,
                                  plan.info.closures[fn], plan, locals_,
                                  list(node.args), _kw(node))
                return plan.helper_sigs[fn][1]
            if plan is not None and fn in plan.gentime:
                return ("dataclass", plan.entry_type) \
                    if plan.entry_type else UNKNOWN
            return UNKNOWN
        if isinstance(func, ast.Attribute):
            if plan is not None and is_s_attr(func):
                a = func.attr
                if a in plan.info.connections:
                    sub_attr, callee = plan.info.connections[a]
                    sub = plan.sub_plans.get(sub_attr)
                    if sub is not None \
                            and callee in sub.info.interfaces:
                        mref = sub.info.interfaces[callee][0]
                        if mref and mref[0] == "fn" \
                                and mref[1] in sub.info.closures:
                            self._record_args(
                                sub.method_sigs, callee,
                                sub.info.closures[mref[1]], plan,
                                locals_, list(node.args), _kw(node))
                            return sub.method_sigs[callee][1]
                    return UNKNOWN
                if a in plan.info.interfaces:
                    # Calling one's own callee method (a block
                    # driving an interface the component itself
                    # provides): record the argument types on the
                    # method's own signature.
                    mref = plan.info.interfaces[a][0]
                    if mref and mref[0] == "fn" \
                            and mref[1] in plan.info.closures:
                        self._record_args(
                            plan.method_sigs, a,
                            plan.info.closures[mref[1]], plan,
                            locals_, list(node.args), _kw(node))
                        return plan.method_sigs[a][1]
                    return UNKNOWN
                if a in plan.info.helper_aliases:
                    hn = plan.info.helper_aliases[a]
                    if hn in plan.info.closures:
                        self._record_args(plan.helper_sigs, hn,
                                          plan.info.closures[hn], plan,
                                          locals_, list(node.args),
                                          _kw(node))
                        return plan.helper_sigs[hn][1]
                    return UNKNOWN
                if a in plan.info.closures:
                    self._record_args(plan.helper_sigs, a,
                                      plan.info.closures[a], plan,
                                      locals_, list(node.args), _kw(node))
                    return plan.helper_sigs[a][1]
                if a in plan.dropped_fields and plan.entry_type:
                    return ("dataclass", plan.entry_type)
                return UNKNOWN
            if plan is not None and isinstance(func.value, ast.Attribute) \
                    and is_s_attr(func.value):
                sub = plan.sub_plans.get(func.value.attr)
                if sub is not None and func.attr in sub.info.interfaces:
                    mref = sub.info.interfaces[func.attr][0]
                    if mref and mref[0] == "fn" \
                            and mref[1] in sub.info.closures:
                        self._record_args(
                            sub.method_sigs, func.attr,
                            sub.info.closures[mref[1]], plan, locals_,
                            list(node.args), _kw(node))
                        return sub.method_sigs[func.attr][1]
                    return UNKNOWN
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
                    return table[func.attr][1]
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
        for attr in chain:
            if attr in cur.info.caller_ports or attr in cur.info.interfaces:
                return ({}, True)
            sub = cur.sub_plans.get(attr)
            if sub is None:
                # A field of dataclass type etc.: not a component.
                return None
            cur = sub
        info = cur.info
        attrs = dict(cur.field_types)
        for a, tgt in cur.backref_fields.items():
            attrs[a] = ("component", tgt.key)
        for a in info.interfaces:
            attrs.setdefault(a, UNKNOWN)
        for a in info.subcomponents:
            attrs.setdefault(a, UNKNOWN)
        for a in info.constants:
            attrs.setdefault(a, UNKNOWN)
        for a in info.closures:
            attrs.setdefault(a, UNKNOWN)
        for a in info.blocks:
            attrs.setdefault(a, UNKNOWN)
        return (attrs, False)

    # -- body processing ---------------------------------------------------

    def process_body(self, plan, node, sig_table, sig_key, dc_name=None):
        # Component closures capture `s`; only dataclass methods take
        # an explicit self. Arg offset follows that.
        offset = 1 if dc_name is not None else 0
        sig = self._sig(sig_table, sig_key, node)
        locals_ = {}
        if dc_name is not None:
            locals_["self"] = ("dataclass", dc_name)
        argnames = [a.arg for a in node.args.args[offset:]] + \
                   [a.arg for a in node.args.kwonlyargs]
        for i, an in enumerate(argnames):
            locals_[an] = sig[0][i] if i < len(sig[0]) else UNKNOWN
        returns = []
        prov = {}
        for _ in range(3):
            for stmt in node.body:
                self._process_stmt(stmt, plan, locals_, returns,
                                   dc_name, prov)
        ret = NONE_T
        for t in returns:
            ret = t if ret == NONE_T else unify(ret, t)
        if sig_key is not None:
            args, old_ret = sig_table[sig_key]
            if ret != NONE_T and old_ret == NONE_T:
                sig_table[sig_key] = (args, ret)
                self.changed = True
            elif ret != NONE_T:
                sig_table[sig_key] = (args,
                                      self._unify_into(old_ret, ret))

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
                self.expr_type(n, plan, locals_)

    def _bind_target(self, tgt, t, plan, locals_, dc_name, value_node,
                     prov, augment=False):
        if isinstance(tgt, ast.Name):
            cur = locals_.get(tgt.id, UNKNOWN)
            new = self._unify_into(cur, t)
            locals_[tgt.id] = new
            if plan is not None and tgt.id in plan.promoted:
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
                if plan is not None and base.id in plan.promoted:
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
        if name not in plan.field_types:
            return
        cur = plan.field_types[name]
        if elem:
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

    def _refine_dc_field(self, dcname, fname, t):
        """Widen a dataclass field's type from construction/write
        evidence. An annotation can lie: FTQHeadEntry.ft_bb_idx is
        annotated int, but the model stores FTQEntry.bb_idx (None
        for entries with no BB row) in it — the model's own
        roundtrip test proves the field is really Optional."""
        if dcname not in self.tr.dataclasses or t == UNKNOWN:
            return
        tbl = self.dc_field_types.setdefault(
            dcname, {n: ty for n, ty, _ in
                     self.tr.dataclasses[dcname].fields})
        if fname not in tbl:
            return
        new = unify(tbl[fname], t)
        if new != UNKNOWN and new != tbl[fname]:
            tbl[fname] = new
            self.changed = True

    # -- driver --------------------------------------------------------------

    def run(self):
        self._fixpoint()
        if self._structural_pass():
            self._fixpoint()
        if self._arg_use_pass():
            self._fixpoint()
        if self._default_int_pass():
            self._fixpoint()
        for dcname, tbl in self.dc_field_types.items():
            dc = self.tr.dataclasses[dcname]
            dc.fields = [(n, tbl.get(n, t), d)
                         for n, t, d in dc.fields]

    def _fixpoint(self):
        for _ in range(40):
            self.changed = False
            for plan in self.tr.plans.values():
                for name, node in plan.helpers().items():
                    self.process_body(plan, node, plan.helper_sigs, name)
                for ifc, (mref, rref, _) in plan.info.interfaces.items():
                    if mref and mref[0] == "fn" \
                            and mref[1] in plan.info.closures:
                        self.process_body(
                            plan, plan.info.closures[mref[1]],
                            plan.method_sigs, ifc)
                    if rref and rref[0] == "fn" \
                            and rref[1] in plan.info.closures:
                        self.process_body(
                            plan, plan.info.closures[rref[1]],
                            plan.rdy_sigs, ifc)
                for name, (kind, node) in plan.info.blocks.items():
                    self.process_body(plan, node, {}, None)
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
                if rref and rref[0] == "fn" \
                        and rref[1] in plan.info.closures:
                    out.append((plan, plan.rdy_sigs, ifc,
                                plan.info.closures[rref[1]]))
        for dcname, dc in self.tr.dataclasses.items():
            for mname, node in dc.methods.items():
                out.append((None, self.dc_sigs.setdefault(dcname, {}),
                            mname, node))
        return out

    @staticmethod
    def _arg_names(node, dc_style):
        args = list(node.args.args)
        if dc_style and args:
            args = args[1:]
        return [a.arg for a in args] + [a.arg for a in
                                        node.args.kwonlyargs]

    def _structural_pass(self):
        """Type an UNKNOWN argument from the attributes accessed on
        it: the registered dataclass whose fields cover every access
        (the codebase's prefixed payload fields make this exact)."""
        changed = False
        for plan, table, key, node in self._all_callables():
            dc_style = plan is None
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
                alias = {}
                for n in ast.walk(node):
                    if isinstance(n, ast.Assign) \
                            and isinstance(n.value, ast.Attribute) \
                            and is_s_attr(n.value):
                        for t in n.targets:
                            if isinstance(t, ast.Name):
                                alias[t.id] = n.value.attr
                for n in ast.walk(node):
                    if isinstance(n, ast.Attribute):
                        base = n.value
                        fname = None
                        if isinstance(base, ast.Attribute) \
                                and is_s_attr(base):
                            fname = base.attr
                        elif isinstance(base, ast.Name) \
                                and base.id in alias:
                            fname = alias[base.id]
                        if fname:
                            accesses.setdefault(fname, set()).add(
                                n.attr)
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
        direct assignment into a typed field (or return position)."""
        changed = False
        for plan, table, key, node in self._all_callables():
            if plan is None:
                continue
            dc_style = False
            args, ret = self._sig(table, key, node)
            names = self._arg_names(node, dc_style)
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
        return changed

    def _default_int_pass(self):
        """Type an argument from its declared default when one
        exists (valid=True means bool, not int); what no evidence
        types at all falls back to the CL convention of int."""
        changed = False
        for plan, table, key, node in self._all_callables():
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
            for ctx, node in plan.all_bodies():
                self.scan_body(plan, node, ctx)
        for dcname, dc in self.tr.dataclasses.items():
            for mname, node in dc.methods.items():
                self.scan_dc_body(dc, node, f"method {dcname}.{mname}")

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
            t = plan.field_types.get(name, UNKNOWN)
            if t == UNKNOWN or t == NONE_T:
                self.diags.add(
                    ERROR, info, stmt, ctx,
                    f"cannot determine the type of field {name} from "
                    f"its initializer or from assignments in the "
                    f"model's bodies")
            elif t[0] == "bits":
                self.diags.add(
                    NOT_IMPLEMENTED, info, stmt, ctx,
                    f"Bits{t[1]} field: per DESIGN.md Grill 3 it maps "
                    f"to Codon UInt[{t[1]}] - not yet implemented in "
                    f"this build of the generator")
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

    # -- per-body scan -----------------------------------------------------

    def _known_s_attrs(self, plan):
        info = plan.info
        return ({f for f, _ in info.fields}
                | set(info.interfaces) | set(info.caller_ports)
                | set(info.subcomponents) | set(info.constants)
                | set(info.helper_aliases) | set(info.block_regs)
                | set(info.closures) | set(info.blocks)
                | set(plan.backref_fields)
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
                        self.diags.add(
                            NOT_IMPLEMENTED, info, n, ctx,
                            f"call to module-level function {fn}(): "
                            f"module-level helper extraction "
                            f"(DESIGN.md Grill 8) is not yet "
                            f"implemented in this build")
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
            elif isinstance(n, (ast.Try, ast.Global, ast.Nonlocal,
                                ast.Yield, ast.YieldFrom, ast.Await,
                                ast.Import, ast.ImportFrom)):
                self.diags.add(
                    OUT_OF_DIALECT, info, n, ctx,
                    f"{type(n).__name__} in interpretation code is "
                    f"outside the dialect")
            elif isinstance(n, (ast.Set, ast.SetComp, ast.ListComp,
                                ast.GeneratorExp, ast.DictComp)):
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
                         | set(sub.info.constants)
                         | set(sub.info.helper_aliases)
                         | set(sub.info.closures)
                         | set(sub.backref_fields) | {"reset"})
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
            elif isinstance(n, (ast.Try, ast.Global, ast.Yield,
                                ast.Import, ast.ImportFrom)):
                self.diags.add(
                    OUT_OF_DIALECT, info, n, ctx,
                    f"{type(n).__name__} in a dataclass method is "
                    f"outside the dialect")


# ----------------------------------------------------------------------
# Rewriter: seams between the PyMTL3 surface and the Codon mirror
# ----------------------------------------------------------------------

class Rewriter(ast.NodeTransformer):
    def __init__(self, plan, init_mode=False, dc_info=None,
                 inf=None, dc_name=None):
        self.plan = plan
        self.info = plan.info if plan is not None else dc_info
        self.init_mode = init_mode
        self.inf = inf
        self.dc_name = dc_name
        self.env = None  # local types, seeded by begin_body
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
        self.env = {}
        offset = 1 if self.dc_name is not None else 0
        if self.dc_name is not None:
            self.env["self"] = ("dataclass", self.dc_name)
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
        return node

    def visit_Lambda(self, node):
        if self.env is None:
            return self.generic_visit(node)
        outer = self.env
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
        return node

    def visit_For(self, node):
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

    def visit_AnnAssign(self, node):
        node = self.generic_visit(node)
        if self.env is not None and node.value is not None:
            self._bind_env(node.target, self._env_type(node.value))
        return node

    # -- visitors -------------------------------------------------------------

    def visit_Assign(self, node):
        node = self.generic_visit(node)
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
        if self.env is not None:
            t = self._env_type(node.value)
            for tgt in node.targets:
                self._bind_env(tgt, t)
        return node

    def visit_Call(self, node):
        node = self.generic_visit(node)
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
        folded = self._try_fold(node)
        if folded is not None:
            return folded
        func = node.func
        plan, info = self.plan, self.info
        if plan is None:
            return node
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

    def visit_Attribute(self, node):
        node = self.generic_visit(node)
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
        return node

    def visit_Name(self, node):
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
    ok = True
    for phase, fns in phases:
        ids = []
        for idx, fn in enumerate(fns):
            nm = getattr(fn, "__name__", "?")
            key = None
            mod = getattr(fn, "__module__", None)
            for plan in self.plans.values():
                if nm in plan.info.blocks \
                        and mod == plan.info.module.__name__:
                    key = (plan.key, nm)
                    break
            if key is None:
                for plan in self.plans.values():
                    if nm in plan.info.blocks:
                        key = (plan.key, nm)
                        break
            if key is None and ("buffer" in nm
                                or (mod or "").startswith("pymtl3")
                                or _is_clk_reset_net_writer(fn)):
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


def _is_clk_reset_net_writer(fn):
    """PyMTL3 net-writer closures for the clk/reset nets: generated
    code, __module__ None, synthetic 'Net (writer is ...' filename.
    Kernel no-ops for the engine (the tick IS the clock edge; reset
    goes through the generated reset path). Narrow on purpose."""
    nm = getattr(fn, "__name__", "") or ""
    if not (nm.startswith("s_clk__") or nm.startswith("s_reset__")):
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

class Emitter:
    def __init__(self, tr, root_plan, inf=None):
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
            self.L.append(indent(ast.unparse(st), prefix))

    def rewritten_body(self, plan, node, rename_self, arg_types=None):
        body = [copy.deepcopy(b) for b in node.body]
        rw = Rewriter(plan, inf=self.inf)
        rw.begin_body(node, arg_types)
        body = [rw.visit(b) for b in body]
        if rename_self:
            body = [RenameS("self").visit(b) for b in body]
        return body

    def closure_body(self, plan, ref, rename_self, arg_types=None):
        kind, refv = ref
        if kind == "lambda":
            ret = ast.Return(value=copy.deepcopy(refv.body))
            ret.lineno = refv.lineno
            ret.end_lineno = refv.end_lineno
            rw = Rewriter(plan, inf=self.inf)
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
            for _, t, _ in dc.fields:
                self._dc_deps(t, ds)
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
        L.append(f"class {dc.name}:")
        for name, t, _ in dc.fields:
            L.append(f"    {name}: {codon_type(t)}")
        params = []
        for name, t, dtext in dc.fields:
            d = dtext if dtext is not None else zero_value(t)
            params.append(f"{name}: {codon_type(t)} = {d}")
        L.append(f"    def __init__(self, {', '.join(params)}):")
        if not dc.fields:
            L.append("        pass")
        for name, _, _ in dc.fields:
            L.append(f"        self.{name} = {name}")
        inf = self.inf
        for mname, node in dc.methods.items():
            args, ret = inf.dc_sigs.get(dc.name, {}).get(
                mname, ([UNKNOWN] * (len(node.args.args) - 1), NONE_T))
            sig = ", ".join(
                ["self"] + [f"{a.arg}: {codon_type(args[i]) if i < len(args) else 'int'}"
                            for i, a in enumerate(node.args.args[1:])])
            ret_ann = f" -> {codon_type(ret)}" if ret != NONE_T else ""
            L.append("")
            L.append(f"    def {mname}({sig}){ret_ann}:")
            body = [copy.deepcopy(b) for b in node.body]
            rw = Rewriter(None, dc_info=dc, inf=self.inf,
                          dc_name=dc.name)
            rw.begin_body(node, args)
            body = [rw.visit(b) for b in body]
            self.add_body(body, dc, f"method {dc.name}.{mname}",
                          "        ")
        L.append("")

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
            parts.append((name, codon_type(t), default))
        return parts

    def emit_component(self, plan):
        L, info = self.L, plan.info
        L.append(f"class {plan.key}:")
        all_fields = [(n, plan.field_types[n]) for n, _ in info.fields
                      if n not in plan.dropped_fields]
        all_fields += [(n, t) for n, t in plan.promoted.items()]
        for name, t in all_fields:
            L.append(f"    {name}: {codon_type(t)}")
        for attr in info.subcomponents:
            L.append(f"    {attr}: {plan.sub_plans[attr].key}")
        for name, tgt in plan.backref_fields.items():
            L.append(f"    {name}: Optional[{tgt.key}]")
        L.append("    reset: bool")
        L.append("")
        # __init__: zero state, then (root only) elaborated init.
        L.append("    def __init__(self):")
        for name, t in all_fields:
            L.append(f"        self.{name} = {zero_value(t)}")
        for attr in info.subcomponents:
            L.append(f"        self.{attr} = {plan.sub_plans[attr].key}()")
        for name in plan.backref_fields:
            L.append(f"        self.{name} = None")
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
        for name, node in plan.helpers().items():
            self.emit_callable(plan, name, ("fn", name),
                               plan.helper_sigs.get(name))
        L.append("")

    def emit_callable(self, plan, emit_name, ref, sig, force_bool=False):
        body, node = self.closure_body(
            plan, ref, rename_self=True,
            arg_types=sig[0] if sig else None)
        if node is not None:
            argnodes = list(node.args.args) + list(node.args.kwonlyargs)
            defaults = [None] * (len(argnodes) - len(node.args.defaults)) \
                + list(node.args.defaults)
            kw_defaults = list(node.args.kw_defaults)
            parts = ["self"]
            for i, a in enumerate(argnodes):
                t = sig[0][i] if sig and i < len(sig[0]) else UNKNOWN
                d = defaults[i] if i < len(defaults) else None
                if d is None and i >= len(node.args.args) \
                        and kw_defaults:
                    d = kw_defaults[i - len(node.args.args)]
                piece = f"{a.arg}: {codon_type(t)}"
                if d is not None:
                    piece += f" = {ast.unparse(d)}"
                parts.append(piece)
            ret = sig[1] if sig else NONE_T
        else:
            parts = ["self"]
            ret = INT
        if force_bool:
            ret = BOOL
        ret_ann = f" -> {codon_type(ret)}" if ret != NONE_T else ""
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
            | set(info.helper_aliases) | set(info.block_regs))
        self._init_env = {}
        for name, b in plan.bindings.items():
            if b[0] == "literal":
                self._init_env[name] = b[1]
        for name in plan.gentime:
            self._init_env[name] = _GENTIME
        emitted_any = False
        for stmt in info.construct_stmts:
            if isinstance(stmt, ast.FunctionDef):
                continue
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                continue
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 \
                    and is_s_attr(stmt.targets[0]):
                attr = stmt.targets[0].attr
                if attr in classified_assigns:
                    continue
                if attr in info.subcomponents:
                    sub = plan.sub_plans[attr]
                    self.L.append(
                        f"        self.{attr} = {sub.key}()")
                    kwargs = []
                    for pname, b in sub.bindings.items():
                        if b[0] == "literal":
                            kwargs.append(f"{pname}={b[1]!r}")
                        elif b[0] == "expr":
                            expr_node = ast.parse(
                                b[1], mode="eval").body
                            expr_node = Rewriter(plan).visit(expr_node)
                            expr_node = RenameS("self").visit(expr_node)
                            kwargs.append(
                                f"{pname}={ast.unparse(expr_node)}")
                    self.L.append(
                        f"        self.{attr}._init_state("
                        f"{', '.join(kwargs)})")
                    emitted_any = True
                    continue
                if attr in plan.dropped_fields:
                    continue
                self._emit_init_stmt(plan, stmt)
                emitted_any = True
                continue
            if isinstance(stmt, ast.AugAssign) \
                    and is_s_attr(stmt.target) \
                    and stmt.target.attr in info.connections:
                continue
            if isinstance(stmt, ast.Expr):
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
                folded = self._fold_init_if(plan, stmt)
                if folded is not None:
                    for s2 in folded:
                        self._emit_init_stmt(plan, s2)
                        emitted_any = True
                    continue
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

    def _emit_init_stmt(self, plan, stmt):
        st = _StripElab().visit(copy.deepcopy(stmt))
        # Constant-fold the RHS of assignments against everything
        # known at generation time (bindings + locals folded so far).
        # This is what makes environment-gated construct locals (the
        # VAND pair tap's _pair_on) decidable: `bool(<environ>) and
        # bool(_pair_tag)` folds to False when the tag folds to "".
        if isinstance(st, ast.Assign):
            ok, v = _fold_value(st.value, self._init_env)
            if ok:
                st.value = ast.Constant(value=v)
                for t in st.targets:
                    if isinstance(t, ast.Name):
                        self._init_env[t.id] = v
            elif isinstance(st.value, ast.Name) \
                    and st.value.id in self._init_env:
                for t in st.targets:
                    if isinstance(t, ast.Name):
                        self._init_env[t.id] = \
                            self._init_env[st.value.id]
        st = Rewriter(plan, init_mode=True).visit(st)
        st = RenameS("self").visit(st)
        if hasattr(st, "lineno"):
            self.chunk_src[len(self.L)] = (
                plan.info, plan.info.model_line(st), "construct init")
        self.L.append(indent(ast.unparse(st), "        "))

    def emit(self):
        tr, root = self.tr, self.root
        L = self.L
        L.append("# GENERATED by gen_engine.py from the PyMTL3 model "
                 f"{root.cls_name} - do not edit.")
        L.append("# Interpretation part only (DESIGN.md Grill 1b): "
                 "state, blocks, methods, schedules, tick.")
        L.append("")
        for dc in self.topo_dataclasses():
            self.emit_dataclass(dc)
        for plan in self.topo_plans():
            self.emit_component(plan)

        # ---- blocks as free functions over their own component ----
        for key, bid in sorted(tr.block_ids.items(),
                               key=lambda kv: kv[1]):
            if key == "__flip__":
                continue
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
                L.append(f"        blk_{plan.key}_{key[1]}"
                         f"(INSTS[h]{plan.path})")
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
        """All (plan, access_expr) pairs in the instance tree."""
        out = []

        def visit(plan):
            out.append((plan, f"INSTS[h]{plan.path}"))
            for attr in plan.info.subcomponents:
                visit(plan.sub_plans[attr])

        visit(self.root)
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
            dc = self.tr.dataclasses[dc_name]
            for fname, ft, _ in dc.fields:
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
                read = path if not guards else \
                    f"({path} if {cond()} else {zero_value(t)})"
                leaves.append({
                    "name": name, "type": "bool" if k == "bool" else "int",
                    "read": read, "write": wrap([f"{path} = {{val}}"])})
            elif k == "optional":
                inner = t[1]
                if inner[0] in ("str", "float"):
                    return
                if inner[0] in ("int", "bool", "bits"):
                    has = cond(f"{path} is not None")
                    leaves.append({
                        "name": name, "type":
                            "bool" if inner[0] == "bool" else "int",
                        "read": f"({path} if {has} else 0)",
                        "write": wrap([f"{path} = {{val}}"])})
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

        def walk_plan(plan, base_expr, prefix, instance):
            for fname, _ in plan.info.fields:
                if fname in plan.dropped_fields:
                    continue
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
                emit_typed(t, f"{base_expr}.{pname}",
                           f"{prefix}{pname}" if prefix else pname)
            for attr, sub in plan.sub_plans.items():
                sub_inst = getattr(instance, attr, None) \
                    if instance is not None else None
                walk_plan(sub, f"{base_expr}.{attr}",
                          f"{prefix}{attr}." if prefix else f"{attr}.",
                          sub_inst)

        walk_plan(self.root, "INSTS[h]", "", self.root.instance)
        for i, leaf in enumerate(leaves):
            leaf["fid"] = i
        return leaves

    def emit_field_table(self):
        L = self.L
        self.field_table = self.collect_leaves()
        L.append("@export")
        L.append("def eng_num_fields() -> int:")
        L.append(f"    return {len(self.field_table)}")
        L.append("")
        L.append("@export")
        L.append("def eng_read_field(h: int, fid: int) -> int:")
        if not self.field_table:
            L.append("    return 0")
        for i, leaf in enumerate(self.field_table):
            kw = "if" if i == 0 else "elif"
            L.append(f"    {kw} fid == {i}:")
            if leaf["type"] == "bool":
                L.append(f"        return 1 if {leaf['read']} else 0")
            else:
                L.append(f"        return {leaf['read']}")
        if self.field_table:
            L.append("    return 0")
        L.append("")
        L.append("@export")
        L.append("def eng_write_field(h: int, fid: int, val: int):")
        for i, leaf in enumerate(self.field_table):
            kw = "if" if i == 0 else "elif"
            L.append(f"    {kw} fid == {i}:")
            for stmt in leaf["write"]:
                v = "val != 0" if leaf["type"] == "bool" \
                    and "{val}" in stmt and "=" in stmt \
                    and "#present" not in leaf["name"] else "val"
                L.append("        " + stmt.format(val=v))
        L.append("")

    # -- method exports ---------------------------------------------------------

    def _flatten_arg(self, aname, t, params, builds):
        """Flatten one method argument into export params; returns the
        expression to pass to the method."""
        if t[0] in ("int", "bool", "str", "float", "bits"):
            params.append((aname, "int"))
            if t[0] == "bool":
                # The ABI is int-only; convert back at reconstruction.
                return f"({aname} != 0)"
            return aname
        if t[0] == "dataclass":
            dc = self.tr.dataclasses[t[1]]
            vals = []
            for fname, ft, _ in dc.fields:
                vals.append(self._flatten_arg(
                    f"{aname}_{fname}", ft, params, builds))
            builds.append(f"{aname} = {t[1]}({', '.join(vals)})")
            return aname
        if t[0] == "optional":
            inner_params = []
            expr = self._flatten_arg(aname, t[1], inner_params, builds)
            params.extend(inner_params)
            params.append((f"{aname}_present", "int"))
            return f"({expr} if {aname}_present != 0 else None)"
        if t[0] == "tuple":
            vals = [self._flatten_arg(f"{aname}_{i}", et, params, builds)
                    for i, et in enumerate(t[1])]
            return "(" + ", ".join(vals) + ")"
        params.append((aname, "int"))
        return aname

    def _return_exports(self, ifc, call, ret, args_sig):
        L = self.L
        sig = ", ".join(["h: int"] + [f"{n}: int" for n in args_sig])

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

    def emit_method_exports(self):
        root = self.root
        for ifc, (mref, rref, _) in root.info.interfaces.items():
            sig = root.method_sigs.get(ifc)
            mnode = root.info.closures[mref[1]] \
                if mref and mref[0] == "fn" \
                and mref[1] in root.info.closures else None
            argnames = [a.arg for a in mnode.args.args] \
                if mnode else []
            params, builds = [], []
            call_args = []
            for i, an in enumerate(argnames):
                t = sig[0][i] if sig and i < len(sig[0]) else UNKNOWN
                call_args.append(self._flatten_arg(an, t, params,
                                                   builds))
            args_sig = [n for n, _ in params]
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
                rnode = root.info.closures[rref[1]] \
                    if rref and rref[0] == "fn" \
                    and rref[1] in root.info.closures else None
                rargnames = [a.arg for a in rnode.args.args] \
                    if rnode else []
                rsig = root.rdy_sigs.get(ifc)
                rparams, rbuilds = [], []
                rcall_args = []
                for i, an in enumerate(rargnames):
                    t = rsig[0][i] if rsig and i < len(rsig[0]) \
                        else UNKNOWN
                    rcall_args.append(self._flatten_arg(
                        an, t, rparams, rbuilds))
                rsig_str = ", ".join(
                    ["h: int"] + [f"{n}: int" for n, _ in rparams])
                L.append("@export")
                L.append(f"def eng_{ifc}_rdy({rsig_str}) -> int:")
                for b in rbuilds:
                    L.append(f"    {b}")
                L.append(f"    return 1 if INSTS[h].{ifc}_rdy"
                         f"({', '.join(rcall_args)}) else 0")
                L.append("")

    def _return_exports_with_builds(self, ifc, call, ret, args_sig,
                                    builds):
        # Same shapes as _return_exports, with arg-construction lines
        # prepended. Only scalar/dataclass returns are supported here.
        L = self.L
        sig = ", ".join(["h: int"] + [f"{n}: int" for n in args_sig])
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

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", required=True)
    ap.add_argument("--class", dest="cls", required=True)
    ap.add_argument("--param", action="append", default=[],
                    help="name=value elaboration parameter")
    ap.add_argument("--out", default="gen_engine.codon")
    ap.add_argument("--fields", default="fields.json")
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
            inf = Inference(tr)
            tr.inf = inf
            inf.run()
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

    em = Emitter(tr, root_plan, inf)
    try:
        src = em.emit()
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
        "block_ids": {f"{k[0]}.{k[1]}" if isinstance(k, tuple) else k: v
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
