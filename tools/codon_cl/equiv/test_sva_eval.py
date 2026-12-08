# test_sva_eval.py - gate 1 of the SVA program (Stages 0+1):
# the concrete evaluator against hand-computed traces, one or
# more cases per v1 operator, including the edge cases the
# design note calls out: ##0, range delays, repetition bounds,
# |-> vs |=> off-by-one, the until release cycle, disable iff
# masking a would-be violation, and cover first-hit. A false
# property must report VIOLATED at the right cycle; a true one
# must not.
#
# Exit 0 and a PASS line iff every case holds.

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import sva  # noqa: E402
import sva_eval  # noqa: E402
import sva_extract  # noqa: E402
from sva import Cover, I, S, always, eventually, fld, inp  # noqa: E402

INPUTS = {"a", "b", "c", "d", "x", "cnt", "dis"}
FAILED = []


def check(name, cond, extra=""):
    if cond:
        print(f"  ok {name}")
    else:
        print(f"  FAIL {name} {extra}")
        FAILED.append(name)


def trace(**cols):
    n = len(next(iter(cols.values())))
    assert all(len(v) == n for v in cols.values())
    return [{k: cols[k][i] for k in cols} for i in range(n)]


def run1(kind, prop, tr, disable=None, label="t"):
    rec = sva.PropertyRecord(kind, prop, disable=disable, label=label)
    (rec,) = sva_extract.resolve_records([(rec, "")], {}, INPUTS)
    return sva_eval.check_record(rec, tr)


def prop_at(prop, tr, s=0):
    """eval_prop at one fixed start cycle (operator-level test)."""
    (rec,) = sva_extract.resolve_records(
        [(sva.PropertyRecord("assert", prop, label="p"), "")], {},
        INPUTS)
    ctx = sva_eval._Ctx(tr, set())
    return sva_eval.eval_prop(rec.prop, ctx, s)


def ends(seq, tr, s=0):
    (rec,) = sva_extract.resolve_records(
        [(sva.PropertyRecord("cover", seq, label="e"), "")], {}, INPUTS)
    ctx = sva_eval._Ctx(tr, set())
    return sva_eval.seq_ends(rec.prop.seq, ctx, s)


A, B, C, D, X = (inp("a"), inp("b"), inp("c"), inp("d"), inp("x"))
CNT, DIS = inp("cnt"), inp("dis")


def main():
    # -- boolean expressions, immediate assert -------------------
    r = run1("assert", I(A == 1), trace(a=[1, 1, 0, 1]))
    check("immediate violated at 2",
          r["status"] == "violated" and r["start"] == 2, str(r))
    r = run1("assert", I(A == 1), trace(a=[1, 1]))
    check("immediate true property ok", r["status"] == "ok", str(r))
    r = run1("assert", I((A > 0) & (B < 3) | ~X),
             trace(a=[1, 0], b=[2, 9], x=[1, 0]))
    check("expr operators", r["status"] == "ok", str(r))

    # -- ##0 ------------------------------------------------------
    tr = trace(a=[0, 1, 0], b=[0, 1, 0])
    r = run1("cover", S(A).then(S(B), delay=0), tr)
    check("##0 hit at 1", r["status"] == "hit" and r["start"] == 1,
          str(r))
    r = run1("cover", S(A).then(S(B), delay=0),
             trace(a=[0, 1, 0], b=[0, 0, 1]))
    check("##0 miss when offset", r["status"] == "miss", str(r))
    # ##0 after a multi-cycle antecedent
    tr = trace(a=[1, 0, 0], b=[0, 1, 0], c=[0, 1, 0])
    r = run1("cover", S(A).then(S(C), delay=1).then(S(B), delay=0), tr)
    check("##0 after ##1 hit", r["status"] == "hit" and r["start"] == 0,
          str(r))

    # -- ##1 (>>) and ##2 ------------------------------------------
    r = run1("cover", S(A) >> S(B), trace(a=[0, 1, 0], b=[0, 0, 1]))
    check("##1 hit at 1", r["status"] == "hit" and r["start"] == 1,
          str(r))
    r = run1("cover", S(A) >> S(B), trace(a=[0, 1, 0], b=[0, 0, 0]))
    check("##1 miss", r["status"] == "miss", str(r))
    r = run1("cover", S(A).then(S(B), delay=2),
             trace(a=[1, 0, 0], b=[0, 0, 1]))
    check("##2 hit", r["status"] == "hit" and r["start"] == 0, str(r))
    r = run1("cover", S(A).then(S(B), delay=2),
             trace(a=[1, 0, 0], b=[0, 1, 0]))
    check("##2 miss at ##1", r["status"] == "miss", str(r))

    # -- ##[1:3] range delays --------------------------------------
    for bpos, want in ((1, "hit"), (2, "hit"), (3, "hit"), (4, "miss")):
        b = [0] * 6
        b[bpos] = 1
        r = run1("cover", S(A).then(S(B), delay=(1, 3)),
                 trace(a=[1, 0, 0, 0, 0, 0], b=b))
        check(f"##[1:3] b@{bpos} -> {want}", r["status"] == want, str(r))

    # -- repetitions ------------------------------------------------
    r = run1("cover", S(A).rep(3), trace(a=[1, 1, 1, 0]))
    check("[*3] hit", r["status"] == "hit" and r["start"] == 0, str(r))
    r = run1("cover", S(A).rep(3), trace(a=[1, 1, 0, 0]))
    check("[*3] miss on gap", r["status"] == "miss", str(r))
    r = run1("cover", S(A).rep(3), trace(a=[1, 1, 0, 1]))
    check("[*3] open attempt at trace end is pending, not miss",
          r["status"] == "pending", str(r))
    r = run1("cover", S(A).rep(2, 3), trace(a=[1, 1, 0]))
    check("[*2:3] hit at lower bound",
          r["status"] == "hit" and r["start"] == 0, str(r))
    r = run1("cover", S(A).rep(2, 3), trace(a=[1, 0, 0]))
    check("[*2:3] miss below lower bound", r["status"] == "miss",
          str(r))
    r = run1("cover", S(A).rep(0, 2), trace(a=[0, 0]))
    check("[*0:2] empty match hits", r["status"] == "hit", str(r))
    e = ends(S(A).rep(2, 3), trace(a=[1, 1, 1, 1]))
    check("[*2:3] ends are {1, 2}", e == {1, 2}, str(e))

    # -- goto / non-consecutive repetition --------------------------
    tr = trace(a=[0, 1, 0, 0, 1, 0])
    e = ends(S(A).goto_rep(2), tr)
    check("[*->2] ends at 2nd occurrence", e == {4}, str(e))
    r = run1("cover", S(A).goto_rep(2), tr)
    check("[*->2] hit", r["status"] == "hit" and r["start"] == 0,
          str(r))
    e = ends(S(A).nonconsec_rep(2), trace(a=[0, 1, 0, 0, 1, 0, 0]))
    check("[*=2] ends trail past 2nd occurrence", e == {4, 5, 6},
          str(e))

    # -- |-> vs |=> off-by-one ---------------------------------------
    tr_same = trace(a=[0, 1, 0, 0], b=[0, 1, 0, 0])
    tr_next = trace(a=[0, 1, 0, 0], b=[0, 0, 1, 0])
    r = run1("assert", S(A).implies(S(B)), tr_same)
    check("|-> same-cycle consequent ok", r["status"] == "ok", str(r))
    r = run1("assert", S(A).implies_next(S(B)), tr_same)
    check("|=> same-cycle consequent violated at 1",
          r["status"] == "violated" and r["start"] == 1, str(r))
    r = run1("assert", S(A).implies(S(B)), tr_next)
    check("|-> next-cycle consequent violated at 1",
          r["status"] == "violated" and r["start"] == 1, str(r))
    r = run1("assert", S(A).implies_next(S(B)), tr_next)
    check("|=> next-cycle consequent ok", r["status"] == "ok", str(r))
    # vacuity: antecedent never matches -> ok, all vacuous
    r = run1("assert", S(A).implies(S(B)), trace(a=[0, 0], b=[0, 0]))
    check("vacuous implication ok",
          r["status"] == "ok" and r["counts"]["vacuous"] == 2, str(r))

    # -- until / until_with release cycle (fixed start 0) -------------
    st, _ = prop_at(sva.P(A).until(sva.P(B)),
                    trace(a=[1, 1, 1, 0], b=[0, 0, 1, 0]))
    check("until pass (lhs owed strictly before release)",
          st == "pass", st)
    st, det = prop_at(sva.P(A).until_with(sva.P(B)),
                      trace(a=[1, 1, 0], b=[0, 0, 1]))
    check("until_with fail: lhs owed AT the release cycle",
          st == "fail", st)
    st, _ = prop_at(sva.P(A).until(sva.P(B)),
                    trace(a=[1, 1, 0], b=[0, 0, 1]))
    check("until pass on the same trace", st == "pass", st)
    st, det = prop_at(sva.P(A).until(sva.P(B)),
                      trace(a=[1, 0, 1], b=[0, 0, 1]))
    check("until fail: lhs dropped before release",
          st == "fail" and det.get("cycle") == 1, str(det))
    st, _ = prop_at(sva.P(A).until(sva.P(B)),
                    trace(a=[1, 1], b=[0, 0]))
    check("until with no release in trace is pending",
          st == "pending", st)

    # -- intersect / and / throughout / within -----------------------
    # both sides start at 0; LHS ends at 2 (a ##2 c), RHS walks
    # d ##1 b ##1 c and also ends at 2.
    rhs = S(D).then(S(B), delay=1).then(S(C), delay=1)
    tr = trace(a=[1, 0, 0], d=[1, 0, 0], b=[0, 1, 0], c=[0, 0, 1])
    r = run1("cover", S(A).then(S(C), delay=2).intersect(rhs), tr)
    check("intersect hit (common end)", r["status"] == "hit", str(r))
    # RHS now ends at 3 (##2 before c) while LHS still ends at 2.
    rhs = S(D).then(S(B), delay=1).then(S(C), delay=2)
    tr = trace(a=[1, 0, 0, 0], d=[1, 0, 0, 0], b=[0, 1, 0, 0],
               c=[0, 0, 1, 1])
    r = run1("cover", S(A).then(S(C), delay=2).intersect(rhs), tr)
    check("intersect miss (ends differ)", r["status"] == "miss",
          str(r))
    e = ends(S(A).then(S(C), delay=2).and_(S(B)),
             trace(a=[1, 0, 0], b=[1, 0, 0], c=[0, 0, 1]))
    check("sequence and: end is the later end", e == {2}, str(e))
    seq = S(A).then(S(B), delay=2)
    r = run1("cover", seq.throughout(X),
             trace(a=[1, 0, 0], b=[0, 0, 1], x=[1, 1, 1]))
    check("throughout hit", r["status"] == "hit", str(r))
    r = run1("cover", seq.throughout(X),
             trace(a=[1, 0, 0], b=[0, 0, 1], x=[1, 0, 1]))
    check("throughout miss (expr drops mid-window)",
          r["status"] == "miss", str(r))
    inner = S(B).then(S(C), delay=1)
    outer = S(A).then(S(D), delay=3)
    r = run1("cover", inner.within(outer),
             trace(a=[1, 0, 0, 0], b=[0, 1, 0, 0], c=[0, 0, 1, 0],
                   d=[0, 0, 0, 1]))
    check("within hit", r["status"] == "hit", str(r))
    r = run1("cover", inner.within(outer),
             trace(a=[1, 0, 0, 0, 0], b=[0, 0, 1, 0, 0],
                   c=[0, 0, 0, 0, 1], d=[0, 0, 0, 1, 0]))
    check("within miss (inner ends after outer)",
          r["status"] == "miss", str(r))

    # -- always / eventually -----------------------------------------
    r = run1("assert", I(CNT < 3), trace(cnt=[0, 1, 2, 3, 1]))
    check("false property violated at the right cycle",
          r["status"] == "violated" and r["start"] == 3, str(r))
    r = run1("assert", always(I(CNT < 3)), trace(cnt=[0, 1, 2, 3, 1]))
    check("always violated, inner cycle in detail",
          r["status"] == "violated" and r["detail"].get("start") == 3,
          str(r))
    r = run1("cover", eventually(S(A)), trace(a=[0, 0, 1]))
    check("eventually hit", r["status"] == "hit"
          and r["detail"].get("start") == 2, str(r))
    r = run1("cover", eventually(S(A)), trace(a=[0, 0]))
    check("eventually unwitnessed is pending, not miss",
          r["status"] == "pending", str(r))

    # -- disable iff --------------------------------------------------
    prop = S(A).implies(S(B))
    tr = trace(a=[0, 1, 0], b=[0, 0, 0], dis=[0, 1, 0])
    r = run1("assert", prop, tr, disable=DIS)
    check("disable iff masks the would-be violation",
          r["status"] == "ok", str(r))
    r = run1("assert", prop, tr)
    check("same trace without disable violates at 1",
          r["status"] == "violated" and r["start"] == 1, str(r))
    # disable fires mid-window of a ranged consequent
    prop = S(A).implies(S(B).then(S(C), delay=(1, 2)))
    tr = trace(a=[1, 0, 0, 0], b=[1, 0, 0, 0], c=[0, 0, 0, 0],
               dis=[0, 1, 0, 0])
    r = run1("assert", prop, tr, disable=DIS)
    check("disable iff aborts a mid-window attempt",
          r["status"] == "ok", str(r))
    r = run1("assert", prop, tr)
    check("mid-window attempt violates without disable",
          r["status"] == "violated" and r["start"] == 0, str(r))

    # -- cover first hit ----------------------------------------------
    tr = trace(a=[0, 0, 0, 1, 0, 1, 0], b=[0, 0, 0, 0, 1, 0, 1])
    r = run1("cover", S(A) >> S(B), tr)
    check("cover reports the FIRST hit",
          r["status"] == "hit" and r["start"] == 3, str(r))

    # -- assume ---------------------------------------------------------
    r = run1("assume", I(A == 1), trace(a=[1, 0, 1]))
    check("assume violation reported as its own kind",
          r["status"] == "violated" and r["kind"] == "assume"
          and r["start"] == 1, str(r))

    # -- pending discipline ---------------------------------------------
    # antecedent matches on the last cycle; the consequent window
    # runs off the trace: pending, never a violation.
    prop = S(A).implies(S(B).delay(3))
    r = run1("assert", prop, trace(a=[0, 0, 1], b=[0, 0, 0]))
    check("in-flight attempt at trace end is pending",
          r["status"] == "ok" and r["counts"]["pending"] == 1, str(r))

    # -- prefix delay -----------------------------------------------------
    r = run1("cover", S(B).delay(2), trace(b=[0, 0, 0, 1, 0]))
    check("prefix delay hits at start 1",
          r["status"] == "hit" and r["start"] == 1, str(r))

    # -- DSL guards -------------------------------------------------------
    try:
        bool(S(A))
        check("__bool__ guard raises", False)
    except sva.SvaError:
        check("__bool__ guard raises", True)
    try:
        {S(A).implies(S(B)): 1}
        check("AST nodes are hashable", True)
    except TypeError:
        check("AST nodes are hashable", False)
    try:
        fld("h", "f", index=object())
        check("non-constant index rejected", False)
    except sva.SvaError:
        check("non-constant index rejected", True)
    try:
        S(A).goto_rep(0)
        check("goto_rep(0) rejected", False)
    except sva.SvaError:
        check("goto_rep(0) rejected", True)

    print()
    if FAILED:
        print(f"SVA EVAL TESTS FAILED: {len(FAILED)} case(s): {FAILED}")
        return 1
    print("SVA EVAL TESTS PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
