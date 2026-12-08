# sva_eval.py - the concrete evaluator for the SVA DSL: the
# semantics of record for Stage 0+1 (pymtl3_sva_design.md 5.2).
# Given a per-cycle trace of leaf values it decides, for every
# harvested property record:
#
#   Assert/Assume - VIOLATED at a specific start cycle (with the
#     antecedent end / consequent start that failed), or OK, with
#     counts of vacuous and pending (ran-off-the-trace-end)
#     attempts. A FAIL verdict is sound: pending is preferred
#     over fail whenever an attempt is still in flight at the
#     end of the trace, so a reported violation is real.
#   Cover - HIT at the first start cycle whose attempt matched
#     (a vacuous implication pass does not count), or MISS /
#     PENDING.
#
# A trace is a list of dicts, one per cycle: leaf key -> int.
# Keys are the resolved census names ("_state_count[0]",
# "sm._next_head[2]") for field leaves and the declared name
# for input leaves. Records must be resolved first (see
# sva_extract.resolve_records); an unresolved field leaf is a
# loud error, not a silent zero.
#
# Semantics notes (bounded fragment, single clock):
#   - a ##d b: b starts d cycles after a's match ENDS (d=0:
#     the same cycle; d=1: the next cycle). |-> starts the
#     consequent at the antecedent's end cycle; |=> one later.
#   - disable iff: an attempt whose [start, end] interval
#     contains a disabled cycle is aborted - it neither
#     violates nor covers; no attempt starts on a disabled
#     cycle.
#   - ~expr is LOGICAL negation (0 if expr else 1): Python's ~
#     is the only invert spelling, and boolean negation is
#     what property expressions mean by it.
#   - eventually / until with no witness inside the trace are
#     PENDING, never proved and never violated (bounded
#     honesty, design note 3.3).

import sva
from sva import SvaError


def _truthy(v):
    return v != 0


class _Ctx:
    def __init__(self, trace, disabled):
        self.trace = trace
        self.n = len(trace)
        self.dis = disabled          # set of disabled cycles
        self._ends_memo = {}
        self._live_memo = {}

    def clean(self, s, e):
        """No disabled cycle in [s, e] (empty interval is clean)."""
        return not any(c in self.dis for c in range(s, e + 1))


# ------------------------------------------------------------------
# Expressions
# ------------------------------------------------------------------

def eval_expr(expr, trace, c):
    if isinstance(expr, sva.Const):
        return expr.value
    if isinstance(expr, sva.LeafExpr):
        leaf = expr.leaf
        if isinstance(leaf, sva.ResolvedLeaf):
            key = leaf.key
        elif isinstance(leaf, sva.InputLeaf):
            key = leaf.name
        else:
            raise SvaError(
                f"unresolved field leaf {leaf.describe()}: resolve "
                "the record with sva_extract.resolve_records first")
        row = trace[c]
        if key not in row:
            raise SvaError(f"trace has no value for leaf {key!r} "
                           f"at cycle {c}")
        return row[key]
    if isinstance(expr, sva.UnOp):
        v = eval_expr(expr.arg, trace, c)
        if expr.op == "~":
            return 0 if v else 1
        raise SvaError(f"bad unary op {expr.op!r}")
    if isinstance(expr, sva.BinOp):
        l = eval_expr(expr.lhs, trace, c)
        r = eval_expr(expr.rhs, trace, c)
        op = expr.op
        if op == "&":
            return l & r
        if op == "|":
            return l | r
        if op == "^":
            return l ^ r
        if op == "==":
            return 1 if l == r else 0
        if op == "!=":
            return 1 if l != r else 0
        if op == "<":
            return 1 if l < r else 0
        if op == "<=":
            return 1 if l <= r else 0
        if op == ">":
            return 1 if l > r else 0
        if op == ">=":
            return 1 if l >= r else 0
        if op == "+":
            return l + r
        if op == "-":
            return l - r
        if op == "*":
            return l * r
        raise SvaError(f"bad binary op {op!r}")
    raise SvaError(f"eval_expr: unknown node {type(expr).__name__}")


# ------------------------------------------------------------------
# Sequences: match ends and in-flight analysis
# ------------------------------------------------------------------

def seq_ends(seq, ctx, s):
    """The set of cycles on which a match of seq starting at
    cycle s can END (end = s-1 for an empty match)."""
    key = (id(seq), s)
    if key in ctx._ends_memo:
        return ctx._ends_memo[key]
    ctx._ends_memo[key] = set()  # recursion guard (no recursive
    # sequences exist in v1, but never hang if one slips in)
    out = _seq_ends(seq, ctx, s)
    ctx._ends_memo[key] = out
    return out


def _seq_ends(seq, ctx, s):
    tr, n = ctx.trace, ctx.n
    if isinstance(seq, sva.BSeq):
        if s >= n or s in ctx.dis:
            return set()
        return {s} if _truthy(eval_expr(seq.expr, tr, s)) else set()
    if isinstance(seq, sva.Delay):
        out = set()
        for d in range(seq.dmin, seq.dmax + 1):
            for e in seq_ends(seq.inner, ctx, s + d):
                if ctx.clean(s, e):
                    out.add(e)
        return out
    if isinstance(seq, sva.Concat):
        out = set()
        for e1 in seq_ends(seq.lhs, ctx, s):
            for d in range(seq.dmin, seq.dmax + 1):
                for e in seq_ends(seq.rhs, ctx, e1 + d):
                    if ctx.clean(s, e):
                        out.add(e)
        return out
    if isinstance(seq, sva.Rep):
        out = set()
        cur = {s - 1}                      # 0 repetitions
        if seq.lo == 0:
            out.add(s - 1)
        for k in range(1, seq.hi + 1):
            nxt = set()
            for e in cur:
                nxt |= seq_ends(seq.inner, ctx, e + 1)
            cur = nxt
            if not cur:
                break
            if k >= seq.lo:
                out |= {e for e in cur if ctx.clean(s, e)}
        return out
    if isinstance(seq, (sva.GotoRep, sva.NonConsecRep)):
        t_n = _nth_occurrence(seq.inner, ctx, s, seq.n)
        if t_n is None:
            return set()
        if isinstance(seq, sva.GotoRep):
            return {t_n} if ctx.clean(s, t_n) else set()
        return {e for e in range(t_n, n) if ctx.clean(s, e)}
    if isinstance(seq, sva.SeqAnd):
        out = set()
        for e1 in seq_ends(seq.lhs, ctx, s):
            for e2 in seq_ends(seq.rhs, ctx, s):
                e = max(e1, e2)
                if ctx.clean(s, e):
                    out.add(e)
        return out
    if isinstance(seq, sva.Intersect):
        return {e for e in (seq_ends(seq.lhs, ctx, s)
                            & seq_ends(seq.rhs, ctx, s))
                if ctx.clean(s, e)}
    if isinstance(seq, sva.Throughout):
        return {e for e in seq_ends(seq.inner, ctx, s)
                if all(_truthy(eval_expr(seq.expr, tr, t))
                       for t in range(s, e + 1))}
    if isinstance(seq, sva.Within):
        out = set()
        for e in seq_ends(seq.outer, ctx, s):
            for s2 in range(s, e + 1):
                if any(e1 <= e for e1 in seq_ends(seq.inner, ctx, s2)):
                    out.add(e)
                    break
        return out
    raise SvaError(f"seq_ends: unknown node {type(seq).__name__}")


def _nth_occurrence(bseq, ctx, s, nth):
    """Cycle of the nth cycle >= s where bseq's expr holds."""
    count = 0
    for t in range(s, ctx.n):
        if _truthy(eval_expr(bseq.expr, ctx.trace, t)):
            count += 1
            if count == nth:
                return t
    return None


def min_span(seq):
    """Minimum cycles a match of seq can span (end - start + 1)."""
    if isinstance(seq, sva.BSeq):
        return 1
    if isinstance(seq, sva.Delay):
        return seq.dmin + min_span(seq.inner)
    if isinstance(seq, sva.Concat):
        return (min_span(seq.lhs) + seq.dmin
                + min_span(seq.rhs) - 1)
    if isinstance(seq, sva.Rep):
        return seq.lo * min_span(seq.inner)
    if isinstance(seq, (sva.GotoRep, sva.NonConsecRep)):
        return seq.n
    if isinstance(seq, (sva.SeqAnd, sva.Intersect)):
        return max(min_span(seq.lhs), min_span(seq.rhs))
    if isinstance(seq, sva.Throughout):
        return min_span(seq.inner)
    if isinstance(seq, sva.Within):
        return min_span(seq.outer)
    raise SvaError(f"min_span: unknown node {type(seq).__name__}")


def max_span(seq):
    """Maximum cycles a match of seq can span, or None when the
    span is trace-bounded (goto/non-consecutive repetitions:
    the deciding occurrence can be arbitrarily late)."""
    if isinstance(seq, sva.BSeq):
        return 1
    if isinstance(seq, sva.Delay):
        inner = max_span(seq.inner)
        return None if inner is None else seq.dmax + inner
    if isinstance(seq, sva.Concat):
        a, b = max_span(seq.lhs), max_span(seq.rhs)
        return None if a is None or b is None else a + seq.dmax + b - 1
    if isinstance(seq, sva.Rep):
        inner = max_span(seq.inner)
        return None if inner is None else seq.hi * inner
    if isinstance(seq, (sva.GotoRep, sva.NonConsecRep)):
        return None
    if isinstance(seq, (sva.SeqAnd, sva.Intersect)):
        a, b = max_span(seq.lhs), max_span(seq.rhs)
        return None if a is None or b is None else max(a, b)
    if isinstance(seq, sva.Throughout):
        return max_span(seq.inner)
    if isinstance(seq, sva.Within):
        return max_span(seq.outer)
    raise SvaError(f"max_span: unknown node {type(seq).__name__}")


def _aborted_window(seq, ctx, s):
    """True if a disabled cycle falls inside the window over
    which an attempt of seq starting at s could still be
    running - such an attempt was aborted by disable iff, so
    it can be neither violated nor vacuous."""
    span = max_span(seq)
    hi = ctx.n - 1 if span is None else min(ctx.n - 1, s + span - 1)
    return any(c in ctx.dis for c in range(s, hi + 1))


def seq_live(seq, ctx, s):
    """True if an attempt of seq starting at s might still
    complete given more cycles (a prefix matched and the rest
    is not yet excluded). Conservative: over-reporting live
    only defers a FAIL to PENDING, never invents one."""
    key = (id(seq), s)
    if key in ctx._live_memo:
        return ctx._live_memo[key]
    ctx._live_memo[key] = False
    out = _seq_live(seq, ctx, s)
    ctx._live_memo[key] = out
    return out


def _seq_live(seq, ctx, s):
    n = ctx.n
    if isinstance(seq, sva.BSeq):
        return s >= n
    if isinstance(seq, sva.Delay):
        return any(s + d >= n or seq_live(seq.inner, ctx, s + d)
                   for d in range(seq.dmin, seq.dmax + 1))
    if isinstance(seq, sva.Concat):
        if seq_live(seq.lhs, ctx, s):
            return True
        return any(e1 + d >= n or seq_live(seq.rhs, ctx, e1 + d)
                   for e1 in seq_ends(seq.lhs, ctx, s)
                   for d in range(seq.dmin, seq.dmax + 1))
    if isinstance(seq, sva.Rep):
        cur = {s - 1}
        for k in range(0, seq.hi):
            for e in cur:
                if e + 1 >= n or seq_live(seq.inner, ctx, e + 1):
                    return True
            nxt = set()
            for e in cur:
                nxt |= seq_ends(seq.inner, ctx, e + 1)
            cur = nxt
            if not cur:
                return False
        return False
    if isinstance(seq, (sva.GotoRep, sva.NonConsecRep)):
        return _nth_occurrence(seq.inner, ctx, s, seq.n) is None
    if isinstance(seq, (sva.SeqAnd, sva.Intersect)):
        # A side's end set can still grow only if that side is
        # itself live; two completed sides with no (common) end
        # are dead, however the trace continues.
        la, lb = seq_live(seq.lhs, ctx, s), seq_live(seq.rhs, ctx, s)
        ea, eb = seq_ends(seq.lhs, ctx, s), seq_ends(seq.rhs, ctx, s)
        return (la or lb) and (la or bool(ea)) and (lb or bool(eb))
    if isinstance(seq, sva.Throughout):
        return (seq_live(seq.inner, ctx, s)
                and all(_truthy(eval_expr(seq.expr, ctx.trace, t))
                        for t in range(s, n)))
    if isinstance(seq, sva.Within):
        if seq_live(seq.outer, ctx, s):
            return True
        return any(seq_live(seq.inner, ctx, s2)
                   for s2 in range(s, n))
    raise SvaError(f"seq_live: unknown node {type(seq).__name__}")


# ------------------------------------------------------------------
# Properties
# ------------------------------------------------------------------
# eval_prop returns (status, detail) with status in:
#   "pass"     satisfied, with a real match
#   "vacuous"  satisfied without a match (implication whose
#              antecedent never matched)
#   "fail"     violated - sound, see the header
#   "pending"  undecided within the trace
#   "aborted"  killed by disable iff

def eval_prop(prop, ctx, s):
    n = ctx.n
    if s >= n:
        return "pending", {}
    if isinstance(prop, sva.BProp):
        if s in ctx.dis:
            return "aborted", {}
        ok = _truthy(eval_expr(prop.expr, ctx.trace, s))
        return ("pass" if ok else "fail"), {}
    if isinstance(prop, sva.SeqProp):
        ends = seq_ends(prop.seq, ctx, s)
        if ends:
            return "pass", {"end": min(ends)}
        if seq_live(prop.seq, ctx, s):
            return "pending", {}
        if _aborted_window(prop.seq, ctx, s):
            return "aborted", {}
        return "fail", {}
    if isinstance(prop, sva.Implies):
        ends = seq_ends(prop.ant, ctx, s)
        if not ends:
            if seq_live(prop.ant, ctx, s):
                return "pending", {}
            if _aborted_window(prop.ant, ctx, s):
                return "aborted", {}
            return "vacuous", {}
        worst = "pass"
        for e in sorted(ends):
            cs = e if prop.overlapped else e + 1
            if cs >= n:
                worst = "pending"
                continue
            r, det = eval_prop(prop.cons, ctx, cs)
            if r == "fail":
                return "fail", {"ant_end": e, "cons_start": cs, **det}
            if r == "pending":
                worst = "pending"
            # pass / vacuous / aborted all discharge the obligation
        return worst, {"ant_end": min(ends)}
    if isinstance(prop, sva.Always):
        worst = "pass"
        for t in range(s, n):
            r, det = eval_prop(prop.inner, ctx, t)
            if r == "fail":
                return "fail", {"start": t, **det}
            if r == "pending":
                worst = "pending"
        return worst, {}
    if isinstance(prop, sva.Eventually):
        for t in range(s, n):
            r, det = eval_prop(prop.inner, ctx, t)
            if r == "pass":
                return "pass", {"start": t, **det}
        return "pending", {}
    if isinstance(prop, sva.Until):
        pending_seen = False
        for e in range(s, n):
            rb, _ = eval_prop(prop.rhs, ctx, e)
            if rb == "pass":
                last = e if prop.with_ else e - 1
                worst = "pass"
                for t in range(s, last + 1):
                    ra, _ = eval_prop(prop.lhs, ctx, t)
                    if ra == "fail":
                        return "fail", {"cycle": t, "release": e}
                    if ra == "pending":
                        worst = "pending"
                return worst, {"release": e}
            ra, _ = eval_prop(prop.lhs, ctx, e)
            if ra == "fail":
                # lhs dropped before any release: on any longer
                # trace the release would come after e, so lhs
                # was owed at e - a real failure.
                return "fail", {"cycle": e}
            if ra == "pending" or rb == "pending":
                pending_seen = True
        return "pending", {"pending_seen": pending_seen}
    if isinstance(prop, sva.PropAnd):
        ra, da = eval_prop(prop.lhs, ctx, s)
        rb, db = eval_prop(prop.rhs, ctx, s)
        if "fail" in (ra, rb):
            return "fail", da if ra == "fail" else db
        if "pending" in (ra, rb):
            return "pending", {}
        if ra == "pass" or rb == "pass":
            return "pass", {}
        if "aborted" in (ra, rb):
            return "aborted", {}
        return "vacuous", {}
    if isinstance(prop, sva.PropOr):
        ra, da = eval_prop(prop.lhs, ctx, s)
        rb, db = eval_prop(prop.rhs, ctx, s)
        if "pass" in (ra, rb):
            return "pass", da if ra == "pass" else db
        if "vacuous" in (ra, rb) or "aborted" in (ra, rb):
            return "vacuous", {}
        if "pending" in (ra, rb):
            return "pending", {}
        return "fail", {}
    if isinstance(prop, sva.PropNot):
        r, det = eval_prop(prop.inner, ctx, s)
        if r == "pass":
            return "fail", det
        if r in ("fail", "vacuous"):
            # "vacuous" is satisfaction (a truth), so its
            # negation fails; a real inner failure passes.
            return ("fail" if r == "vacuous" else "pass"), det
        return r, det
    raise SvaError(f"eval_prop: unknown node {type(prop).__name__}")


# ------------------------------------------------------------------
# Statements over a whole trace
# ------------------------------------------------------------------

def check_record(rec, trace):
    """Evaluate one resolved record over a trace. Returns a
    result dict; see the header for the verdict discipline."""
    disabled = set()
    if rec.disable is not None:
        for c in range(len(trace)):
            if _truthy(eval_expr(rec.disable, trace, c)):
                disabled.add(c)
    ctx = _Ctx(trace, disabled)
    counts = {"pass": 0, "vacuous": 0, "pending": 0, "aborted": 0}
    if rec.kind in ("assert", "assume"):
        for s in range(len(trace)):
            if s in disabled:
                counts["aborted"] += 1
                continue
            r, det = eval_prop(rec.prop, ctx, s)
            if r == "fail":
                return {"label": rec.label, "kind": rec.kind,
                        "status": "violated", "start": s,
                        "detail": det, "counts": counts}
            counts[r if r in counts else "pass"] += 1
        status = "ok"
        if counts["pending"] and not (counts["pass"] or counts["vacuous"]):
            status = "pending"
        return {"label": rec.label, "kind": rec.kind,
                "status": status, "start": None, "detail": {},
                "counts": counts}
    if rec.kind == "cover":
        pending = False
        for s in range(len(trace)):
            if s in disabled:
                continue
            r, det = eval_prop(rec.prop, ctx, s)
            if r == "pass":
                return {"label": rec.label, "kind": rec.kind,
                        "status": "hit", "start": s, "detail": det,
                        "counts": counts}
            if r == "pending":
                pending = True
        return {"label": rec.label, "kind": rec.kind,
                "status": "pending" if pending else "miss",
                "start": None, "detail": {}, "counts": counts}
    raise SvaError(f"check_record: bad kind {rec.kind!r}")


def evaluate(records, trace):
    """Evaluate every record over the trace; one result each."""
    return [check_record(rec, trace) for rec in records]
