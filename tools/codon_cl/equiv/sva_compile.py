# sva_compile.py - the Stage 2 monitor compiler (route a',
# pymtl3_sva_design.md 5.2). Lowers a harvested, census-resolved
# property record (sva_extract's output form) to a MONITOR in
# TIR: new state fields on the ModelIR plus one step helper per
# property. The checker driver executes the step once per cycle,
# after the model's tick, passing the cycle's leaf row as
# arguments (field leaves sampled from the PRE-issue state,
# input leaves supplied by the driver - the trace convention of
# sva_sm_model.py). The step shifts the leaf history, evaluates
# every in-flight attempt of the property over the history
# window, and updates the property observations:
#
#   bad  (Assert/Assume) - a sticky level: 1 once some attempt
#        of the property has FAILED, 0 before. "bad == 0 at
#        every cycle" is the Assert's proof obligation; for an
#        Assume, bad != 0 marks a path outside the assumed
#        environment, and the Assert queries conjoin every
#        Assume's bad == 0 (sva_check / the checker hooks).
#   hit  (Cover) - a pulse: 1 in exactly the cycles where some
#        attempt of the covered sequence ENDS; plus a sticky
#        hit level for reachability queries.
#
# Construction: bounded history. Every sequence in the
# supported fragment has a finite DECISION WINDOW (_dw_seq):
# an attempt is fully decided - its sva_eval verdict can no
# longer change - that many cycles after it starts, so
# evaluating all attempts of age < W against a W-deep leaf
# history is exact. The compiled expressions mirror sva_eval's
# seq_ends / seq_live / eval_prop case by case over the prefix
# ending at the current cycle; sva_eval is the semantics of
# record, and the monitor is differentially gated against it
# (test_sva_monitor.py) before any proof is believed. The
# decision window is NOT max_span in general: sva_eval's
# seq_live is conservative, and for Concat/Rep/Within-shaped
# nesting an attempt can stay "live" past its last possible
# end offset - _dw_seq prices exactly that liveness (see
# Within below for where even that is not enough).
#
# Supported fragment: expressions (the BinOp/UnOp forms of
# sva_eval); sequences BSeq, Delay, Concat, Rep, SeqAnd,
# Intersect, Throughout; properties BProp, SeqProp, Implies,
# Always, PropAnd, PropOr; disable iff on any record.
# Rejected loudly (SvaError):
#   GotoRep / NonConsecRep - the deciding occurrence is
#     trace-bounded; no finite window exists.
#   Within - sva_eval's seq_live for Within ranges over inner
#     attempts starting anywhere in the trace, so a Within
#     attempt's failure is not decidable in any finite window
#     (a fresh inner attempt at the trace end is always live);
#     a monitor would have to disagree with the evaluator by
#     construction.
#   Eventually / Until - no finite fail decision in this
#     construction (liveness; design note 3.3).
#   PropNot - needs the decided-nonfail verdict as a
#     first-class value at every sub-property; deferred.
#   Covers of properties that are not a sequence or a boolean
#     expression.
# The evaluator (sva_eval) and the SVA emitter (sva_emit) are
# NOT restricted this way - this is the monitor compiler's
# fragment only.

import sva
import sva_eval
from sva import SvaError

TRUE = ('const', True)
FALSE = ('const', False)
ZERO = ('const', 0)
ONE = ('const', 1)


def _band(es):
    es = [e for e in es if e != TRUE]
    if any(e == FALSE for e in es):
        return FALSE
    if not es:
        return TRUE
    return es[0] if len(es) == 1 else ('boolop', 'and', es)


def _bor(es):
    es = [e for e in es if e != FALSE]
    if any(e == TRUE for e in es):
        return TRUE
    if not es:
        return FALSE
    return es[0] if len(es) == 1 else ('boolop', 'or', es)


def _bnot(e):
    if e == TRUE:
        return FALSE
    if e == FALSE:
        return TRUE
    return ('unop', 'not', e)


# ----------------------------------------------------------------------
# Spans and decision windows
# ----------------------------------------------------------------------

def _span(seq):
    """max_span via the semantics of record; None (goto /
    non-consecutive repetition) is outside the fragment."""
    w = sva_eval.max_span(seq)
    if w is None:
        raise SvaError(
            "monitor compiler: a sequence with a goto / "
            "non-consecutive repetition has no finite span and "
            "is outside the Stage 2 fragment")
    return w


def _dw_seq(seq):
    """Decision window of a sequence: seq_live(seq, o, now) is
    guaranteed False once now >= o + _dw_seq(seq) - 1, and every
    end is final by then. Mirrors the liveness recursion, not
    just the end offsets: a Concat's right side can stay live
    past the left's last end, a Rep's next repetition likewise,
    each priced by the inner decision window."""
    if isinstance(seq, sva.BSeq):
        return 1
    if isinstance(seq, sva.Delay):
        return seq.dmax + _dw_seq(seq.inner)
    if isinstance(seq, sva.Concat):
        return _span(seq.lhs) + seq.dmax + _dw_seq(seq.rhs) - 1
    if isinstance(seq, sva.Rep):
        if seq.hi == 0:
            return 1
        return (seq.hi - 1) * _span(seq.inner) + _dw_seq(seq.inner)
    if isinstance(seq, (sva.SeqAnd, sva.Intersect)):
        return max(_dw_seq(seq.lhs), _dw_seq(seq.rhs))
    if isinstance(seq, sva.Throughout):
        return _dw_seq(seq.inner)
    raise SvaError(
        f"monitor compiler: sequence {type(seq).__name__} is "
        "outside the Stage 2 fragment")


def _dw_prop(prop):
    """Decision window of a property: an attempt's fail verdict
    is final once its age reaches _dw_prop(prop) - 1."""
    if isinstance(prop, sva.BProp):
        return 1
    if isinstance(prop, sva.SeqProp):
        return _dw_seq(prop.seq)
    if isinstance(prop, sva.Implies):
        return (_span(prop.ant)
                + (0 if prop.overlapped else 1)
                + _dw_prop(prop.cons) - 1)
    if isinstance(prop, sva.Always):
        return _dw_prop(prop.inner)
    if isinstance(prop, (sva.PropAnd, sva.PropOr)):
        return max(_dw_prop(prop.lhs), _dw_prop(prop.rhs))
    raise SvaError(
        f"monitor compiler: property {type(prop).__name__} is "
        "outside the Stage 2 fragment")


# ----------------------------------------------------------------------
# The expression compiler. All offsets are attempt-relative: an
# attempt starts at offset 0 and is judged over the prefix
# [0, now]; a leaf read at offset o comes from history lag
# (now - o), so generated code is per attempt age (now).
# ----------------------------------------------------------------------

class _Compiler:
    def __init__(self, prefix, leaf_keys):
        self.prefix = prefix
        self.leaf_index = {k: i for i, k in enumerate(leaf_keys)}

    def hist(self, key, lag):
        return f"{self.prefix}_h{self.leaf_index[key]}_{lag}"

    def dis_field(self, lag):
        return f"{self.prefix}_d{lag}"

    def dis_at(self, o, now):
        """Boolean expr: the disable expression held at offset o."""
        return ('cmp', '!=', ('field', self.dis_field(now - o)), ZERO)

    def clean(self, o1, o2, now):
        """Boolean expr: no disabled cycle in [o1, o2]."""
        return _band([('cmp', '==', ('field', self.dis_field(now - x)),
                       ZERO)
                      for x in range(o1, o2 + 1)])

    # -- value expressions --
    def expr_at(self, e, o, now):
        if isinstance(e, sva.Const):
            return ('const', e.value)
        if isinstance(e, sva.LeafExpr):
            leaf = e.leaf
            key = (leaf.key if isinstance(leaf, sva.ResolvedLeaf)
                   else leaf.name)
            return ('field', self.hist(key, now - o))
        if isinstance(e, sva.BinOp):
            l = self.expr_at(e.lhs, o, now)
            r = self.expr_at(e.rhs, o, now)
            if e.op in ('==', '!=', '<', '<=', '>', '>='):
                return ('ite', ('cmp', e.op, l, r), ONE, ZERO)
            if e.op in ('&', '|', '^', '+', '-', '*'):
                return ('binop', e.op, l, r)
            raise SvaError(f"monitor compiler: bad binop {e.op!r}")
        if isinstance(e, sva.UnOp):
            if e.op == '~':
                a = self.expr_at(e.arg, o, now)
                return ('ite', ('cmp', '!=', a, ZERO), ZERO, ONE)
            raise SvaError(f"monitor compiler: bad unop {e.op!r}")
        raise SvaError(
            f"monitor compiler: expression {type(e).__name__} "
            "outside the Stage 2 fragment")

    def truth_at(self, e, o, now):
        return ('cmp', '!=', self.expr_at(e, o, now), ZERO)

    # -- sequences: match ends over the prefix --
    def ends(self, seq, o, now):
        """{end_offset: bool expr}: the matches of seq starting
        at offset o that end within the prefix [0, now] -
        sva_eval.seq_ends over the truncated trace."""
        if o > now:
            return {}
        if isinstance(seq, sva.BSeq):
            return {o: _band([('cmp', '==',
                               ('field', self.dis_field(now - o)),
                               ZERO),
                              self.truth_at(seq.expr, o, now)])}
        if isinstance(seq, sva.Delay):
            out = {}
            for d in range(seq.dmin, seq.dmax + 1):
                for a, x in self.ends(seq.inner, o + d, now).items():
                    out[a] = _bor([out.get(a, FALSE),
                                   _band([x, self.clean(o, a, now)])])
            return out
        if isinstance(seq, sva.Concat):
            out = {}
            for a, x1 in self.ends(seq.lhs, o, now).items():
                for d in range(seq.dmin, seq.dmax + 1):
                    for b, x2 in self.ends(seq.rhs, a + d,
                                           now).items():
                        out[b] = _bor(
                            [out.get(b, FALSE),
                             _band([x1, x2, self.clean(o, b, now)])])
            return out
        if isinstance(seq, sva.Rep):
            out = {}
            cur = {o - 1: TRUE}
            if seq.lo == 0:
                out[o - 1] = TRUE
            for k in range(1, seq.hi + 1):
                nxt = {}
                for e0, x0 in cur.items():
                    for a, x1 in self.ends(seq.inner, e0 + 1,
                                           now).items():
                        nxt[a] = _bor([nxt.get(a, FALSE),
                                       _band([x0, x1])])
                cur = nxt
                if not cur:
                    break
                if k >= seq.lo:
                    for a, x in cur.items():
                        out[a] = _bor(
                            [out.get(a, FALSE),
                             _band([x, self.clean(o, a, now)])])
            return out
        if isinstance(seq, sva.SeqAnd):
            out = {}
            ea = self.ends(seq.lhs, o, now)
            eb = self.ends(seq.rhs, o, now)
            for a, x1 in ea.items():
                for b, x2 in eb.items():
                    m = max(a, b)
                    out[m] = _bor(
                        [out.get(m, FALSE),
                         _band([x1, x2, self.clean(o, m, now)])])
            return out
        if isinstance(seq, sva.Intersect):
            out = {}
            ea = self.ends(seq.lhs, o, now)
            eb = self.ends(seq.rhs, o, now)
            for a in ea.keys() & eb.keys():
                out[a] = _band([ea[a], eb[a],
                                self.clean(o, a, now)])
            return out
        if isinstance(seq, sva.Throughout):
            out = {}
            for a, x in self.ends(seq.inner, o, now).items():
                hold = _band([self.truth_at(seq.expr, x2, now)
                              for x2 in range(o, a + 1)])
                out[a] = _band([x, hold])
            return out
        raise SvaError(
            f"monitor compiler: sequence {type(seq).__name__} "
            "is outside the Stage 2 fragment")

    # -- sequences: in-flight analysis over the prefix --
    def live(self, seq, o, now):
        """Bool expr: an attempt of seq starting at offset o
        might still complete given the cycles up to now -
        sva_eval.seq_live over the truncated trace."""
        if isinstance(seq, sva.BSeq):
            return TRUE if o > now else FALSE
        if isinstance(seq, sva.Delay):
            return _bor([TRUE if o + d > now
                         else self.live(seq.inner, o + d, now)
                         for d in range(seq.dmin, seq.dmax + 1)])
        if isinstance(seq, sva.Concat):
            terms = [self.live(seq.lhs, o, now)]
            for a, x1 in self.ends(seq.lhs, o, now).items():
                for d in range(seq.dmin, seq.dmax + 1):
                    t = (TRUE if a + d > now
                         else self.live(seq.rhs, a + d, now))
                    terms.append(_band([x1, t]))
            return _bor(terms)
        if isinstance(seq, sva.Rep):
            terms = []
            cur = {o - 1: TRUE}
            for _k in range(0, seq.hi):
                for e0, x0 in cur.items():
                    t = (TRUE if e0 + 1 > now
                         else self.live(seq.inner, e0 + 1, now))
                    terms.append(_band([x0, t]))
                nxt = {}
                for e0, x0 in cur.items():
                    for a, x1 in self.ends(seq.inner, e0 + 1,
                                           now).items():
                        nxt[a] = _bor([nxt.get(a, FALSE),
                                       _band([x0, x1])])
                cur = nxt
                if not cur:
                    break
            return _bor(terms)
        if isinstance(seq, (sva.SeqAnd, sva.Intersect)):
            la = self.live(seq.lhs, o, now)
            lb = self.live(seq.rhs, o, now)
            ea = _bor(list(self.ends(seq.lhs, o, now).values()))
            eb = _bor(list(self.ends(seq.rhs, o, now).values()))
            return _band([_bor([la, lb]), _bor([la, ea]),
                          _bor([lb, eb])])
        if isinstance(seq, sva.Throughout):
            return _band([self.live(seq.inner, o, now)] +
                         [self.truth_at(seq.expr, x, now)
                          for x in range(o, now + 1)])
        raise SvaError(
            f"monitor compiler: sequence {type(seq).__name__} "
            "is outside the Stage 2 fragment")

    # -- properties: (fail, pending) over the prefix --
    def prop_fp(self, prop, o, now):
        if isinstance(prop, sva.BProp):
            if o > now:
                return FALSE, TRUE
            dis = self.dis_at(o, now)
            t = self.truth_at(prop.expr, o, now)
            return _band([_bnot(dis), _bnot(t)]), FALSE
        if isinstance(prop, sva.SeqProp):
            ends_d = self.ends(prop.seq, o, now)
            any_end = _bor(list(ends_d.values()))
            lv = self.live(prop.seq, o, now)
            hi = min(now, o + _span(prop.seq) - 1)
            ab = _bor([self.dis_at(x, now)
                       for x in range(o, hi + 1)])
            fail = _band([_bnot(any_end), _bnot(lv), _bnot(ab)])
            pending = _band([_bnot(any_end), lv])
            return fail, pending
        if isinstance(prop, sva.Implies):
            ends_d = self.ends(prop.ant, o, now)
            any_end = _bor(list(ends_d.values()))
            fails, pends = [], []
            for a, x in ends_d.items():
                cs = a if prop.overlapped else a + 1
                f_c, p_c = self.prop_fp(prop.cons, cs, now)
                fails.append(_band([x, f_c]))
                pends.append(_band([x, p_c]))
            ant_pending = _band(
                [_bnot(any_end), self.live(prop.ant, o, now)])
            return _bor(fails), _bor([ant_pending] + pends)
        if isinstance(prop, sva.Always):
            fails, pends = [], []
            for u in range(o, now + 1):
                f_u, p_u = self.prop_fp(prop.inner, u, now)
                fails.append(f_u)
                pends.append(p_u)
            fail = _bor(fails)
            return fail, _band([_bnot(fail), _bor(pends)])
        if isinstance(prop, sva.PropAnd):
            f1, p1 = self.prop_fp(prop.lhs, o, now)
            f2, p2 = self.prop_fp(prop.rhs, o, now)
            fail = _bor([f1, f2])
            return fail, _band([_bnot(fail), _bor([p1, p2])])
        if isinstance(prop, sva.PropOr):
            f1, p1 = self.prop_fp(prop.lhs, o, now)
            f2, p2 = self.prop_fp(prop.rhs, o, now)
            fail = _band([f1, f2])
            ok1 = _band([_bnot(f1), _bnot(p1)])
            ok2 = _band([_bnot(f2), _bnot(p2)])
            pending = _band([_bnot(fail), _bnot(ok1), _bnot(ok2),
                             _bor([p1, p2])])
            return fail, pending
        raise SvaError(
            f"monitor compiler: property {type(prop).__name__} "
            "is outside the Stage 2 fragment")

    def cover_hit(self, prop, now):
        """Bool expr: an attempt of the covered property that
        started `now` cycles ago ENDS at the current cycle."""
        if isinstance(prop, sva.SeqProp):
            return self.ends(prop.seq, 0, now).get(now, FALSE)
        if isinstance(prop, sva.BProp):
            if now > 0:
                return FALSE
            return _band([_bnot(self.dis_at(0, 0)),
                          self.truth_at(prop.expr, 0, 0)])
        raise SvaError(
            "monitor compiler: a Cover's property must be a "
            "sequence or a boolean expression")


# ----------------------------------------------------------------------
# Records -> compiled monitors
# ----------------------------------------------------------------------

class CompiledProp:
    """One property's monitor: field initial values, the step
    helper (arg names, TIR statements), and the observation
    field names."""

    def __init__(self, rec, index, leaf_keys, window, fields,
                 step_name, step):
        self.record = rec
        self.kind = rec.kind
        self.label = rec.label
        self.index = index
        self.leaf_keys = leaf_keys
        self.window = window
        self.fields = fields
        self.step_name = step_name
        self.step = step
        p = step_name[:-len('_step')]
        self.age_field = f"{p}_age"
        self.bad_field = f"{p}_bad" if rec.kind != 'cover' else None
        self.hit_field = f"{p}_hit" if rec.kind == 'cover' else None
        self.hitsticky_field = (f"{p}_hitsticky"
                                if rec.kind == 'cover' else None)


def compile_record(rec, index):
    if rec.kind not in ('assert', 'assume', 'cover'):
        raise SvaError(f"monitor compiler: bad kind {rec.kind!r}")
    leaf_keys = []
    for leaf in sva.iter_leaves(rec):
        k = (leaf.key if isinstance(leaf, sva.ResolvedLeaf)
             else leaf.name)
        if k not in leaf_keys:
            leaf_keys.append(k)
    label = rec.label or f"{rec.kind}_{index}"
    san = ''.join(ch if (ch.isalnum() or ch == '_') else '_'
                  for ch in label)
    prefix = f"sva{index}_{san}"
    if rec.kind == 'cover':
        if not isinstance(rec.prop, (sva.SeqProp, sva.BProp)):
            raise SvaError(
                "monitor compiler: a Cover's property must be a "
                "sequence or a boolean expression")
        window = (_span(rec.prop.seq)
                  if isinstance(rec.prop, sva.SeqProp) else 1)
    else:
        window = _dw_prop(rec.prop)
    comp = _Compiler(prefix, leaf_keys)

    fields = {f"{prefix}_age": 0}
    for k_i in range(len(leaf_keys)):
        for lag in range(window):
            fields[f"{prefix}_h{k_i}_{lag}"] = 0
    for lag in range(window):
        fields[f"{prefix}_d{lag}"] = 0
    if rec.kind == 'cover':
        fields[f"{prefix}_hit"] = 0
        fields[f"{prefix}_hitsticky"] = 0
    else:
        fields[f"{prefix}_bad"] = 0

    stmts = []
    age_f = f"{prefix}_age"
    # age = min(age + 1, window): attempts of age < window are
    # the ones the history can still judge.
    stmts.append(('assign', ('field', age_f),
                  ('ite', ('cmp', '<', ('field', age_f),
                           ('const', window)),
                          ('binop', '+', ('field', age_f),
                           ('const', 1)),
                          ('const', window))))
    # Shift the leaf history; lag 0 becomes the current row.
    for k_i in range(len(leaf_keys)):
        for lag in range(window - 1, 0, -1):
            stmts.append(('assign',
                          ('field', f"{prefix}_h{k_i}_{lag}"),
                          ('field', f"{prefix}_h{k_i}_{lag - 1}")))
        stmts.append(('assign', ('field', f"{prefix}_h{k_i}_0"),
                      ('local', f"v{k_i}")))
    # The disable bit of the current row, then its history.
    if rec.disable is not None:
        dis_val = ('ite', comp.truth_at(rec.disable, 0, 0),
                   ONE, ZERO)
    else:
        dis_val = ZERO
    for lag in range(window - 1, 0, -1):
        stmts.append(('assign', ('field', f"{prefix}_d{lag}"),
                      ('field', f"{prefix}_d{lag - 1}")))
    stmts.append(('assign', ('field', f"{prefix}_d0"), dis_val))
    # Evaluate every in-flight attempt.
    if rec.kind == 'cover':
        hits = []
        for j in range(window):
            h_j = comp.cover_hit(rec.prop, j)
            hits.append(_band([('cmp', '<', ('const', j),
                                ('field', age_f)), h_j]))
        pulse = _bor(hits)
        stmts.append(('assign', ('field', f"{prefix}_hit"),
                      ('ite', pulse, ONE, ZERO)))
        stmts.append(
            ('assign', ('field', f"{prefix}_hitsticky"),
             ('ite', _bor([('cmp', '!=',
                            ('field', f"{prefix}_hitsticky"), ZERO),
                           pulse]), ONE, ZERO)))
    else:
        terms = []
        for j in range(window):
            f_j, _p = comp.prop_fp(rec.prop, 0, j)
            terms.append(_band([('cmp', '<', ('const', j),
                                 ('field', age_f)), f_j]))
        newbad = _bor([('cmp', '!=', ('field', f"{prefix}_bad"),
                        ZERO)] + terms)
        stmts.append(('assign', ('field', f"{prefix}_bad"),
                      ('ite', newbad, ONE, ZERO)))
    step = ([f"v{k_i}" for k_i in range(len(leaf_keys))], stmts)
    return CompiledProp(rec, index, leaf_keys, window, fields,
                        f"{prefix}_step", step)


class MonitorBundle:
    """All compiled properties of one pair, plus IR
    augmentation."""

    def __init__(self, records):
        self.props = [compile_record(r, i)
                      for i, r in enumerate(records)]
        self.by_label = {p.label: p for p in self.props}

    def augment(self, ir):
        """Add the monitor fields (initial values) and step
        helpers to a ModelIR. The model under proof becomes
        model + monitors; the pair's own fields, blocks and
        interfaces are untouched."""
        helpers = getattr(ir, 'helpers', None)
        if helpers is None:
            helpers = ir.helpers = {}
        for p in self.props:
            for name, v in p.fields.items():
                if name in ir.fields or name in ir.constants:
                    raise SvaError(
                        f"monitor field {name!r} collides with "
                        "a model field")
                ir.fields[name] = v
            helpers[p.step_name] = p.step

    def of_kind(self, kind):
        return [p for p in self.props if p.kind == kind]


def compile_records(records):
    return MonitorBundle(records)
