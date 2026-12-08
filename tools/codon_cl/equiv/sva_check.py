# sva_check.py - Stage 2 checker integration glue for the SVA
# monitors (sva_compile.py): executing a monitor step over a
# checker state, building a cycle's leaf row, the Assume
# conjunction for Assert/Cover queries, and the StorageManager
# pair's derived input leaves.
#
# The monitor step runs once per cycle AFTER the model's tick.
# Its leaf row follows the trace convention of
# sva_sm_model.py: field leaves are sampled from the PRE-issue
# state (the state the cycle's op was issued against - the
# post-tick state of the previous cycle), the 'op' input leaf
# is the cycle's EFFECTIVE op (an alloc whose rdy was low is
# an idle), and derived input leaves are computed by the pair
# driver from the pre-issue and post-tick states.

import re

import z3

import extract
import sva
import tir
from sva import SvaError

POP = 2  # the SM harness's op code (test_sm_ref.POP)


def call_step(ex, ir, fields, cond, cprop, row):
    """Run one compiled monitor step over (fields, cond) and
    return (fields, cond). The step is straight-line TIR by
    construction (assignments and ite expressions only), so it
    must never fork."""
    extract._wire(ex, ir)
    arg_names, stmts = ir.helpers[cprop.step_name]
    p = tir.Path(cond, dict(fields), dict(zip(arg_names, row)))
    out = ex.exec_stmts(stmts, [p])
    if len(out) != 1:
        raise AssertionError(
            f"monitor step {cprop.step_name} forked into "
            f"{len(out)} paths")
    q = out[0]
    return q.fields, q.cond


def run_steps(ex, ir, bundle, fields, cond, pre_fields, inputs):
    """Run every property's monitor step for one cycle, in
    declaration order."""
    for cprop in bundle.props:
        row = build_row(cprop, pre_fields, inputs)
        fields, cond = call_step(ex, ir, fields, cond, cprop, row)
    return fields, cond


_KEY_RE = re.compile(r"^(.*)\[(\d+)\]$")


def field_leaf_value(fields, key):
    """The value of a census leaf key ('name' or 'name[i]') in
    a checker field dict."""
    m = _KEY_RE.match(key)
    if m:
        v = fields[m.group(1)][int(m.group(2))]
    else:
        v = fields[key]
    if isinstance(v, tir.OptVal):
        raise SvaError(
            f"monitor leaf {key!r}: Optional-valued field "
            "leaves are outside the Stage 2 fragment")
    if isinstance(v, tuple):
        raise SvaError(
            f"monitor leaf {key!r}: unindexed list/record field")
    return v


def build_row(cprop, pre_fields, inputs):
    """One property's leaf row for a cycle: declared input
    leaves from the driver's inputs dict, field leaves from
    the pre-issue state."""
    row = []
    for key in cprop.leaf_keys:
        if key in inputs:
            row.append(inputs[key])
        else:
            row.append(field_leaf_value(pre_fields, key))
    return row


def _bv(v):
    """Bools/Python bools into the BitVec 0/1 convention (the
    checkers' observation convention)."""
    if isinstance(v, bool):
        return z3.BitVecVal(1 if v else 0, 64)
    if isinstance(v, z3.BoolRef):
        return z3.If(v, z3.BitVecVal(1, 64), z3.BitVecVal(0, 64))
    return v


def eval_expr_terms(ex, expr, fields, inputs):
    """Evaluate a RESOLVED value expression in the checker's
    term domain: field leaves from the fields dict, input
    leaves from the cycle's inputs dict, constants via
    ex.const. Boolean results come back as BitVec 0/1, the
    observation convention; '~' is logical negation, matching
    sva_eval. This is how probe values are sampled - a probe
    is a model-only observation, evaluated over the same
    pre-issue state and cycle inputs the monitor steps use."""
    if isinstance(expr, sva.Const):
        return ex.const(expr.value)
    if isinstance(expr, sva.LeafExpr):
        leaf = expr.leaf
        if isinstance(leaf, sva.ResolvedLeaf):
            return field_leaf_value(fields, leaf.key)
        if isinstance(leaf, sva.InputLeaf):
            if leaf.name not in inputs:
                raise SvaError(
                    f"probe/input leaf {leaf.name!r} has no "
                    "value in this cycle's inputs")
            return inputs[leaf.name]
        raise SvaError(
            f"unresolved leaf {leaf.describe()}: probes and "
            "properties must be resolved by sva_extract first")
    if isinstance(expr, sva.UnOp):
        v = eval_expr_terms(ex, expr.arg, fields, inputs)
        if expr.op == "~":
            if isinstance(v, z3.ExprRef):
                return _bv(v == 0)
            return 0 if v else 1
        raise SvaError(f"bad unary op {expr.op!r}")
    if isinstance(expr, sva.BinOp):
        l = eval_expr_terms(ex, expr.lhs, fields, inputs)
        r = eval_expr_terms(ex, expr.rhs, fields, inputs)
        op = expr.op
        if op == "&":
            return _bv(l) & _bv(r)
        if op == "|":
            return _bv(l) | _bv(r)
        if op == "^":
            return _bv(l) ^ _bv(r)
        if op == "+":
            return l + r
        if op == "-":
            return l - r
        if op == "*":
            return l * r
        if op == "==":
            return _bv(l == r)
        if op == "!=":
            return _bv(l != r)
        if op == "<":
            return _bv(l < r)
        if op == "<=":
            return _bv(l <= r)
        if op == ">":
            return _bv(l > r)
        if op == ">=":
            return _bv(l >= r)
        raise SvaError(f"bad binary op {op!r}")
    raise SvaError(
        f"eval_expr_terms: unknown node {type(expr).__name__}")


def probe_row(ex, probes, pre_fields, inputs):
    """One cycle's probe values, in probe declaration order:
    each enabled probe's expression over the pre-issue state
    and the cycle's inputs."""
    return [eval_expr_terms(ex, p.expr, pre_fields, inputs)
            for p in probes]


def assume_terms(fields, bundle):
    """The Assume conjunction over a state: every Assume
    monitor's bad == 0. Assert and Cover queries conjoin this
    - a counterexample that only exists outside the assumed
    environment is not a counterexample."""
    return [fields[p.bad_field] == 0
            for p in bundle.props if p.kind == 'assume']


# ----------------------------------------------------------------------
# The StorageManager pair's input leaves
# ----------------------------------------------------------------------

def pop_accepted(pre_count, post_count, ref_op, ex):
    """The SM harness's derived input leaf: 1 iff the cycle's
    pop actually consumed an entry - the effective op is POP
    and the live count (_next_count) dropped by exactly one
    across the cycle. The test_sva_sm.py derivation, in the
    executor's value domain."""
    if ex.symbolic:
        return z3.If(z3.And(ref_op == POP,
                            post_count == pre_count - 1),
                     z3.BitVecVal(1, 64), z3.BitVecVal(0, 64))
    return 1 if (ref_op == POP and post_count == pre_count - 1) else 0


def sm_inputs(pre_fields, ref_op, post_fields, ex):
    """The declared input leaves of the SM pair for one cycle:
    the effective op, and pop_accepted derived from the
    pre-issue / post-tick live counts."""
    return {
        'op': ex.const(ref_op),
        'pop_accepted': pop_accepted(pre_fields['_next_count'][0],
                                     post_fields['_next_count'][0],
                                     ref_op, ex),
    }
