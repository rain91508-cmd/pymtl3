# sva.py - the property DSL core for the codon_cl equiv flow
# (EQUIV_PLAN SVA program, route a' per pymtl3_sva_design.md;
# Stages 0+1 landed 2026-12-07).
#
# Properties are authored in construct() next to the design:
#
#   from sva import fld, inp, S, I, Assert, Assume, Cover
#
#   Assert(I(inp("pop_accepted")).implies(I(fld(s, "_state_count", 0) > 0)),
#          disable=(inp("op") == 6), label="pop_needs_count")
#
# Assert/Assume/Cover register a PropertyRecord on the host
# component (found on PyMTL3's elaboration stack, the same trick
# the @update decorators use) at s._dsl.sva_props. No PyMTL3
# source is modified. sva_extract.py harvests the records after
# elaboration and resolves every leaf against the extracted TIR
# field census; sva_eval.py is the concrete evaluator (the
# semantics of record for Stage 1); sva_emit.py prints SVA.
#
# Grammar (bounded fragment only - every delay/repetition bound
# is a compile-time constant; single clock; see the design note
# section 3.3 for what does not map):
#
#   leaves      fld(host, "field", idx) / inp("name"); host is a
#               component object or a literal host path string
#   exprs       LeafExpr with &, |, ^, ~, ==, !=, <, <=, >, >=,
#               +, -, * building BoolExpr/ValExpr AST nodes
#   sequences   S(x) coerce; a >> b (##1); a.then(b, delay=d or
#               (m, n)); a.delay(d or (m, n)) prefix delay;
#               a.rep(n or (m, n)); a.goto_rep(n);
#               a.nonconsec_rep(n); a.and_(b); a.intersect(b);
#               expr.throughout(a); a.within(b)
#   properties  ant.implies(cons) (|->); ant.implies_next(cons)
#               (|=>); I(x) immediate operands; always(p);
#               eventually(p); p.until(q); p.until_with(q);
#               p.and_(q); p.or_(q); ~p
#   statements  Assert(p, disable=expr, label=".."), Assume,
#               Cover - in construct(), or attach(host, kind, ...)
#               from a harness.
#   contracts   with Contract("name"): scopes boundary terms on
#               one component - Require(...) inside is an Assume
#               (environment obligation), Ensure(...) an Assert
#               (component guarantee), each tagged with the
#               contract name. Outside a contract, Require
#               degrades to Assume and Ensure to Assert (Zaozi's
#               context rule). A contract is a grouping +
#               boundary-role discipline over the Assume/Assert
#               machinery ONLY: this flow has no assume/guarantee
#               COMPOSITION theorem - both terms are discharged
#               inside one pair proof, never by composing
#               component proofs (design note section 7).
#   probes      Probe("name", expr, layer="DV") registers a
#               named observable (an internal field exposed as a
#               model-only observation); prb("name") references
#               its value as a leaf inside expressions and
#               properties. Layers are harvest-time on/off flags:
#               stripping a layer removes its probes, and a
#               property still referencing a stripped probe fails
#               harvest with a named error (sva_extract.py).
#
# Repetition operands (rep/goto/nonconsec) must be boolean
# expressions (length-1 sequences) in v1, except rep which also
# accepts general sequences.

import itertools

from pymtl3.dsl.NamedObject import NamedObject


class SvaError(Exception):
    """Raised for DSL misuse and harvest/validation failures."""


# ------------------------------------------------------------------
# Leaves
# ------------------------------------------------------------------

class Leaf:
    """A named observable: a model field (host path + field +
    optional constant index) or a trace input."""

    def __init__(self, host, field, index=None):
        # host: a component object (path resolved at harvest) or
        # a literal host path string ("" = the top component).
        self.host = host
        self.field = field
        self.index = index

    def describe(self):
        h = self.host if isinstance(self.host, str) else "<component>"
        base = f"{h}.{self.field}" if h else self.field
        return base + (f"[{self.index}]" if self.index is not None else "")


class InputLeaf:
    def __init__(self, name):
        self.name = name

    def describe(self):
        return f"inp({self.name})"


class ResolvedLeaf:
    """A leaf after harvest resolution: just its trace key."""

    def __init__(self, key):
        self.key = key

    def describe(self):
        return self.key


# ------------------------------------------------------------------
# Value / boolean expressions
# ------------------------------------------------------------------

class Expr:
    """An AST node for a value or boolean expression over leaves.
    Operators build nodes; nothing is computed. __bool__ raises:
    Python and/or/not cannot be overloaded, and a silent truth
    value here would take a real branch in construct()."""

    __hash__ = object.__hash__

    def __bool__(self):
        raise SvaError(
            "an SVA expression has no Python truth value; use "
            "&, |, ~ (Python and/or/not cannot be overloaded)")

    def _bin(self, op, other):
        return BinOp(op, self, _coerce_expr(other))

    def _rbin(self, op, other):
        return BinOp(op, _coerce_expr(other), self)

    def __and__(self, o):
        return self._bin("&", o)

    def __rand__(self, o):
        return self._rbin("&", o)

    def __or__(self, o):
        return self._bin("|", o)

    def __ror__(self, o):
        return self._rbin("|", o)

    def __xor__(self, o):
        return self._bin("^", o)

    def __rxor__(self, o):
        return self._rbin("^", o)

    def __invert__(self):
        return UnOp("~", self)

    def __eq__(self, o):
        return self._bin("==", o)

    def __ne__(self, o):
        return self._bin("!=", o)

    def __lt__(self, o):
        return self._bin("<", o)

    def __le__(self, o):
        return self._bin("<=", o)

    def __gt__(self, o):
        return self._bin(">", o)

    def __ge__(self, o):
        return self._bin(">=", o)

    def __add__(self, o):
        return self._bin("+", o)

    def __radd__(self, o):
        return self._rbin("+", o)

    def __sub__(self, o):
        return self._bin("-", o)

    def __rsub__(self, o):
        return self._rbin("-", o)

    def __mul__(self, o):
        return self._bin("*", o)

    def __rmul__(self, o):
        return self._rbin("*", o)


class Const(Expr):
    def __init__(self, value):
        self.value = int(value)


class LeafExpr(Expr):
    def __init__(self, leaf):
        self.leaf = leaf


class BinOp(Expr):
    def __init__(self, op, lhs, rhs):
        self.op, self.lhs, self.rhs = op, lhs, rhs


class UnOp(Expr):
    def __init__(self, op, arg):
        self.op, self.arg = op, arg


def _coerce_expr(x):
    if isinstance(x, Expr):
        return x
    if isinstance(x, (Leaf, InputLeaf, ResolvedLeaf)):
        return LeafExpr(x)
    if isinstance(x, bool):
        return Const(1 if x else 0)
    if isinstance(x, int):
        return Const(x)
    raise SvaError(f"cannot use {type(x).__name__} in an SVA expression")


def fld(host, field, index=None):
    """A model-field leaf. index, if given, must be an int
    constant in v1 (the census check needs a bound to check)."""
    if index is not None and not isinstance(index, int):
        raise SvaError("v1: a field leaf index must be an int constant")
    return LeafExpr(Leaf(host, field, index))


def inp(name):
    """A trace-input leaf: a stimulus value the harness supplies
    per cycle (in the proof layers, the checkers' op/input
    variables). Declared per pair and validated at harvest."""
    return LeafExpr(InputLeaf(name))


# ------------------------------------------------------------------
# Sequences
# ------------------------------------------------------------------

class Seq:
    __hash__ = object.__hash__

    def __bool__(self):
        raise SvaError("an SVA sequence has no Python truth value")

    def then(self, other, delay=1):
        """self ##d other, or ##[m:n] other for delay=(m, n)."""
        dmin, dmax = _delay_range(delay)
        return Concat(self, S(other), dmin, dmax)

    def __rshift__(self, other):
        """a >> b is a ##1 b."""
        return self.then(other, delay=1)

    def delay(self, delay):
        """Prefix delay: this sequence, started d cycles later."""
        dmin, dmax = _delay_range(delay)
        return Delay(self, dmin, dmax)

    def rep(self, lo, hi=None):
        """Consecutive repetition [*n] or [*m:n]."""
        m, n = _rep_range(lo, hi)
        return Rep(self, m, n)

    def goto_rep(self, n):
        """Goto repetition [*->n] (boolean operand only, v1)."""
        _require_bseq(self, "goto_rep")
        if not isinstance(n, int) or n < 1:
            raise SvaError("goto_rep count must be a positive int")
        return GotoRep(self, n)

    def nonconsec_rep(self, n):
        """Non-consecutive repetition [*=n] (boolean operand, v1)."""
        _require_bseq(self, "nonconsec_rep")
        if not isinstance(n, int) or n < 1:
            raise SvaError("nonconsec_rep count must be a positive int")
        return NonConsecRep(self, n)

    def and_(self, other):
        return SeqAnd(self, S(other))

    def intersect(self, other):
        return Intersect(self, S(other))

    def within(self, other):
        return Within(self, S(other))

    def throughout(self, expr):
        """expr holds throughout this sequence's match."""
        return Throughout(_coerce_expr(expr), self)

    def implies(self, cons):
        """self |-> cons (overlapped implication)."""
        return Implies(self, P(cons), True)

    def implies_next(self, cons):
        """self |=> cons (non-overlapped implication)."""
        return Implies(self, P(cons), False)


class BSeq(Seq):
    """A boolean expression as a length-1 sequence."""

    def __init__(self, expr):
        self.expr = _coerce_expr(expr)


class Delay(Seq):
    def __init__(self, inner, dmin, dmax):
        self.inner, self.dmin, self.dmax = inner, dmin, dmax


class Concat(Seq):
    def __init__(self, lhs, rhs, dmin, dmax):
        self.lhs, self.rhs, self.dmin, self.dmax = lhs, rhs, dmin, dmax


class Rep(Seq):
    def __init__(self, inner, lo, hi):
        self.inner, self.lo, self.hi = inner, lo, hi


class GotoRep(Seq):
    def __init__(self, inner, n):
        self.inner, self.n = inner, n


class NonConsecRep(Seq):
    def __init__(self, inner, n):
        self.inner, self.n = inner, n


class SeqAnd(Seq):
    def __init__(self, lhs, rhs):
        self.lhs, self.rhs = lhs, rhs


class Intersect(Seq):
    def __init__(self, lhs, rhs):
        self.lhs, self.rhs = lhs, rhs


class Throughout(Seq):
    def __init__(self, expr, inner):
        self.expr, self.inner = expr, inner


class Within(Seq):
    def __init__(self, inner, outer):
        self.inner, self.outer = inner, outer


def _delay_range(delay):
    if isinstance(delay, tuple):
        if len(delay) != 2:
            raise SvaError("a delay range is (min, max)")
        lo, hi = delay
    else:
        lo = hi = delay
    if not (isinstance(lo, int) and isinstance(hi, int)) or lo < 0 or hi < lo:
        raise SvaError(f"bad delay range {delay!r}")
    return lo, hi


def _rep_range(lo, hi):
    if hi is None:
        hi = lo
    if not (isinstance(lo, int) and isinstance(hi, int)) or lo < 0 or hi < lo:
        raise SvaError(f"bad repetition range ({lo!r}, {hi!r})")
    return lo, hi


def _require_bseq(seq, who):
    if not isinstance(seq, BSeq):
        raise SvaError(f"v1: {who} needs a boolean-expression operand")


def S(x):
    """Coerce to a sequence (Zaozi's .S)."""
    if isinstance(x, Seq):
        return x
    return BSeq(_coerce_expr(x))


# ------------------------------------------------------------------
# Properties
# ------------------------------------------------------------------

class Prop:
    __hash__ = object.__hash__

    def __bool__(self):
        raise SvaError("an SVA property has no Python truth value")

    def implies(self, cons):
        return _as_seq(self, "implies").implies(cons)

    def implies_next(self, cons):
        return _as_seq(self, "implies_next").implies_next(cons)

    def until(self, other):
        return Until(self, P(other), False)

    def until_with(self, other):
        return Until(self, P(other), True)

    def and_(self, other):
        return PropAnd(self, P(other))

    def or_(self, other):
        return PropOr(self, P(other))

    def __invert__(self):
        return PropNot(self)


class BProp(Prop):
    """A boolean expression as an immediate property."""

    def __init__(self, expr):
        self.expr = _coerce_expr(expr)


class SeqProp(Prop):
    def __init__(self, seq):
        self.seq = seq


class Implies(Prop):
    def __init__(self, ant, cons, overlapped):
        self.ant, self.cons, self.overlapped = ant, cons, overlapped


class Always(Prop):
    def __init__(self, inner):
        self.inner = inner


class Eventually(Prop):
    def __init__(self, inner):
        self.inner = inner


class Until(Prop):
    def __init__(self, lhs, rhs, with_):
        self.lhs, self.rhs, self.with_ = lhs, rhs, with_


class PropAnd(Prop):
    def __init__(self, lhs, rhs):
        self.lhs, self.rhs = lhs, rhs


class PropOr(Prop):
    def __init__(self, lhs, rhs):
        self.lhs, self.rhs = lhs, rhs


class PropNot(Prop):
    def __init__(self, inner):
        self.inner = inner


def _as_seq(prop, who):
    if isinstance(prop, SeqProp):
        return prop.seq
    if isinstance(prop, BProp):
        return BSeq(prop.expr)
    raise SvaError(f"{who}: the antecedent must be a sequence or "
                   "a boolean expression")


def P(x):
    """Coerce to a property."""
    if isinstance(x, Prop):
        return x
    if isinstance(x, Seq):
        return SeqProp(x)
    return BProp(_coerce_expr(x))


def I(x):
    """An immediate (same-cycle) operand (Zaozi's .I): usable as
    an implication antecedent/consequent via .implies."""
    return BProp(_coerce_expr(x))


def always(p):
    return Always(P(p))


def eventually(p):
    return Eventually(P(p))


# ------------------------------------------------------------------
# Statements and registration
# ------------------------------------------------------------------

_label_counter = itertools.count(1)


class PropertyRecord:
    """One Assert/Assume/Cover as declared: kind, property AST,
    disable expression (or None), label, the contract it was
    declared under (None outside a Contract - Require/Ensure
    record their contract's name here), and the host component
    object it was declared on (None until attached)."""

    def __init__(self, kind, prop, disable=None, label=None, host=None,
                 contract=None):
        if kind not in ("assert", "assume", "cover"):
            raise SvaError(f"bad property kind {kind!r}")
        self.kind = kind
        self.prop = P(prop)
        self.disable = (_coerce_expr(disable) if disable is not None
                        else None)
        self.label = label or f"{kind}_{next(_label_counter)}"
        self.host = host
        self.contract = contract

    def __repr__(self):
        return f"<sva {self.kind} {self.label}>"


def _registry(host):
    props = getattr(host._dsl, "sva_props", None)
    if props is None:
        props = []
        host._dsl.sva_props = props
    return props


def attach(host, kind, prop, disable=None, label=None, contract=None):
    """Register a property on an explicit host component (the
    harness-side form; construct() code uses Assert/Assume/Cover,
    which find the host on the elaboration stack)."""
    rec = PropertyRecord(kind, prop, disable=disable, label=label,
                         host=host, contract=contract)
    _registry(host).append(rec)
    return rec


def _register(kind, prop, disable, label):
    if not getattr(NamedObject, "_elaborate_stack", None):
        raise SvaError(
            f"{kind}() called outside construct(): no host on the "
            "elaboration stack (use sva.attach(host, ...) instead)")
    host = NamedObject._elaborate_stack[-1]
    return attach(host, kind, prop, disable=disable, label=label)


def Assert(prop, disable=None, label=None):
    return _register("assert", prop, disable, label)


def Assume(prop, disable=None, label=None):
    return _register("assume", prop, disable, label)


def Cover(prop, disable=None, label=None):
    return _register("cover", prop, disable, label)


# ------------------------------------------------------------------
# Contracts (Stage 4): a grouping + boundary-role discipline
# over Assume/Assert - NOT assume/guarantee composition (the
# flow has no composition theorem; design note section 7).
# Inside a Contract block, Require registers as an Assume and
# Ensure as an Assert, each tagged with the contract's name so
# harvest and emission can group the terms by contract.
# Outside a contract, Require degrades to Assume and Ensure to
# Assert (Zaozi's context rule), untagged.
# ------------------------------------------------------------------

_contract_stack = []


class Contract:
    """Scope a set of boundary terms on one component:

        with Contract("sm_boundary"):
            Require(...environment obligation...)
            Ensure(...component guarantee...)

    The host is the explicit host argument when given, else the
    component on top of the elaboration stack at __enter__
    (the construct() form). Contracts nest only by stack
    discipline: Require/Ensure bind to the innermost open
    contract."""

    def __init__(self, name, host=None):
        if not isinstance(name, str) or not name:
            raise SvaError("a contract needs a non-empty name")
        self.name = name
        self.host = host

    def __enter__(self):
        if self.host is None:
            if not getattr(NamedObject, "_elaborate_stack", None):
                raise SvaError(
                    "Contract() without a host outside construct(): "
                    "no component on the elaboration stack (pass "
                    "host=... explicitly)")
            self.host = NamedObject._elaborate_stack[-1]
        _contract_stack.append(self)
        return self

    def __exit__(self, exc_type, exc, tb):
        _contract_stack.pop()
        return False


def _register_boundary(want_kind, prop, disable, label):
    c = _contract_stack[-1] if _contract_stack else None
    if c is not None:
        return attach(c.host, want_kind, prop, disable=disable,
                      label=label, contract=c.name)
    return _register(want_kind, prop, disable, label)


def Require(prop, disable=None, label=None):
    """An environment obligation: an Assume, tagged with the
    enclosing contract when there is one."""
    return _register_boundary("assume", prop, disable, label)


def Ensure(prop, disable=None, label=None):
    """A component guarantee: an Assert, tagged with the
    enclosing contract when there is one."""
    return _register_boundary("assert", prop, disable, label)


# ------------------------------------------------------------------
# Probes (Stage 4): named observables over internal state.
# A Probe exposes a value expression (usually an internal
# field) under a name; the checkers report it as a model-only
# observation tagged with its layer, and prb("name") makes the
# probed value a leaf inside expressions and properties.
# Resolution (sva_extract.py) substitutes the probe's resolved
# expression for every prb() reference - downstream, a probe
# reference is indistinguishable from the expression itself.
# ------------------------------------------------------------------

class ProbeLeaf:
    """A reference to a probe by name, resolved at harvest."""

    def __init__(self, name):
        self.name = name

    def describe(self):
        return f"prb({self.name})"


class ProbeRecord:
    """One Probe as declared: name, value expression, layer
    tag, and the host component object."""

    def __init__(self, name, expr, layer="DV", host=None):
        if not isinstance(name, str) or not name:
            raise SvaError("a probe needs a non-empty name")
        self.name = name
        self.expr = _coerce_expr(expr)
        self.layer = layer
        self.host = host

    def __repr__(self):
        return f"<sva probe {self.name} layer={self.layer}>"


def prb(name):
    """Reference a probe's value as a leaf in an expression."""
    return LeafExpr(ProbeLeaf(name))


def _probe_registry(host):
    probes = getattr(host._dsl, "sva_probes", None)
    if probes is None:
        probes = []
        host._dsl.sva_probes = probes
    return probes


def attach_probe(host, name, expr, layer="DV"):
    """Register a probe on an explicit host component (the
    harness-side form; construct() code uses Probe(...))."""
    rec = ProbeRecord(name, expr, layer=layer, host=host)
    _probe_registry(host).append(rec)
    return rec


def Probe(name, expr, layer="DV"):
    """Register a probe on the component being constructed."""
    if not getattr(NamedObject, "_elaborate_stack", None):
        raise SvaError(
            "Probe() called outside construct(): no host on the "
            "elaboration stack (use sva.attach_probe(host, ...) "
            "instead)")
    host = NamedObject._elaborate_stack[-1]
    return attach_probe(host, name, expr, layer=layer)


# ------------------------------------------------------------------
# AST walking and serialization
# ------------------------------------------------------------------

def iter_leaves(node):
    """Yield every Leaf/InputLeaf/ResolvedLeaf under an AST node
    (Expr, Seq, Prop, or PropertyRecord)."""
    if isinstance(node, PropertyRecord):
        yield from iter_leaves(node.prop)
        if node.disable is not None:
            yield from iter_leaves(node.disable)
    elif isinstance(node, LeafExpr):
        yield node.leaf
    elif isinstance(node, BinOp):
        yield from iter_leaves(node.lhs)
        yield from iter_leaves(node.rhs)
    elif isinstance(node, UnOp):
        yield from iter_leaves(node.arg)
    elif isinstance(node, Const):
        return
    elif isinstance(node, BSeq):
        yield from iter_leaves(node.expr)
    elif isinstance(node, (Delay, Rep, GotoRep, NonConsecRep)):
        yield from iter_leaves(node.inner)
    elif isinstance(node, (Concat, SeqAnd, Intersect)):
        yield from iter_leaves(node.lhs)
        yield from iter_leaves(node.rhs)
    elif isinstance(node, Within):
        yield from iter_leaves(node.inner)
        yield from iter_leaves(node.outer)
    elif isinstance(node, Throughout):
        yield from iter_leaves(node.expr)
        yield from iter_leaves(node.inner)
    elif isinstance(node, BProp):
        yield from iter_leaves(node.expr)
    elif isinstance(node, SeqProp):
        yield from iter_leaves(node.seq)
    elif isinstance(node, Implies):
        yield from iter_leaves(node.ant)
        yield from iter_leaves(node.cons)
    elif isinstance(node, (Always, Eventually, PropNot)):
        yield from iter_leaves(node.inner)
    elif isinstance(node, (Until, PropAnd, PropOr)):
        yield from iter_leaves(node.lhs)
        yield from iter_leaves(node.rhs)
    else:
        raise SvaError(f"iter_leaves: unknown node {type(node).__name__}")


def to_dict(node):
    """Serialize an AST node (or record) to plain dicts/lists -
    the sidecar form sva_extract writes and Stage 2 consumes."""
    if isinstance(node, PropertyRecord):
        return {"kind": node.kind, "label": node.label,
                "contract": node.contract,
                "prop": to_dict(node.prop),
                "disable": (to_dict(node.disable)
                            if node.disable is not None else None)}
    if isinstance(node, ProbeRecord):
        return {"probe_decl": node.name, "layer": node.layer,
                "expr": to_dict(node.expr)}
    if isinstance(node, Const):
        return {"const": node.value}
    if isinstance(node, LeafExpr):
        leaf = node.leaf
        if isinstance(leaf, ResolvedLeaf):
            return {"leaf": leaf.key}
        if isinstance(leaf, InputLeaf):
            return {"input": leaf.name}
        if isinstance(leaf, ProbeLeaf):
            return {"probe": leaf.name}
        return {"field": leaf.describe()}
    if isinstance(node, BinOp):
        return {"binop": node.op, "lhs": to_dict(node.lhs),
                "rhs": to_dict(node.rhs)}
    if isinstance(node, UnOp):
        return {"unop": node.op, "arg": to_dict(node.arg)}
    if isinstance(node, BSeq):
        return {"bseq": to_dict(node.expr)}
    if isinstance(node, Delay):
        return {"delay": [node.dmin, node.dmax],
                "inner": to_dict(node.inner)}
    if isinstance(node, Concat):
        return {"concat": [node.dmin, node.dmax],
                "lhs": to_dict(node.lhs), "rhs": to_dict(node.rhs)}
    if isinstance(node, Rep):
        return {"rep": [node.lo, node.hi], "inner": to_dict(node.inner)}
    if isinstance(node, GotoRep):
        return {"goto_rep": node.n, "inner": to_dict(node.inner)}
    if isinstance(node, NonConsecRep):
        return {"nonconsec_rep": node.n, "inner": to_dict(node.inner)}
    if isinstance(node, SeqAnd):
        return {"seq_and": [to_dict(node.lhs), to_dict(node.rhs)]}
    if isinstance(node, Intersect):
        return {"intersect": [to_dict(node.lhs), to_dict(node.rhs)]}
    if isinstance(node, Throughout):
        return {"throughout": to_dict(node.expr),
                "inner": to_dict(node.inner)}
    if isinstance(node, Within):
        return {"within": [to_dict(node.inner), to_dict(node.outer)]}
    if isinstance(node, BProp):
        return {"bprop": to_dict(node.expr)}
    if isinstance(node, SeqProp):
        return {"seqprop": to_dict(node.seq)}
    if isinstance(node, Implies):
        return {"implies": "|->" if node.overlapped else "|=>",
                "ant": to_dict(node.ant), "cons": to_dict(node.cons)}
    if isinstance(node, Always):
        return {"always": to_dict(node.inner)}
    if isinstance(node, Eventually):
        return {"eventually": to_dict(node.inner)}
    if isinstance(node, Until):
        return {"until_with" if node.with_ else "until":
                [to_dict(node.lhs), to_dict(node.rhs)]}
    if isinstance(node, PropAnd):
        return {"prop_and": [to_dict(node.lhs), to_dict(node.rhs)]}
    if isinstance(node, PropOr):
        return {"prop_or": [to_dict(node.lhs), to_dict(node.rhs)]}
    if isinstance(node, PropNot):
        return {"prop_not": to_dict(node.inner)}
    raise SvaError(f"to_dict: unknown node {type(node).__name__}")
