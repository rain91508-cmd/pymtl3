# sva_invariant.py - Stage 3 clause generation for SVA monitor
# state (pymtl3_sva_design.md, Stage 3): the monitor part of
# the coupling invariant, for the inductive layer
# (sva_ind.py). The monitors compiled by sva_compile.py are
# ordinary TIR state (history rows, an age counter, the sticky
# bad), so - exactly as the design note's Stage 3 entry points
# prescribe - the inductive layer needs no new machinery in
# the compiler: it needs CLAUSES over the monitor fields,
# generated from the compiled bundle, conjoined with the host
# model's coupling invariant.
#
# The generated clause groups (MonitorInvariant, named in the
# sm_invariant.py style; the same builders serve the
# reachable-state gate test_sva_inv.py, the base case, the
# step assumption and the post-state obligation):
#
#   mon_bad   every Assert/Assume monitor's bad == 0: no
#             attempt has failed so far. For an Assume this is
#             an environment hypothesis, not a reachable-state
#             truth - see sva_ind.py for how the step treats
#             it (a per-cycle legality filter).
#   mon_age   every monitor's age counter is within
#             [0, window]: age == min(cycles since reset,
#             window), the monitor's own bookkeeping.
#   mon_hist  PROVENANCE of the history rows. The monitor step
#             evaluates attempts over rows sampled from past
#             cycle boundaries; an attempt of age j reads
#             post-shift lags 0..j, i.e. PRE-step lags
#             0..W-2 - lag W-1 is shifted out before it is
#             ever read, so provenance is generated for lags
#             0..W-2 only. For each such lag L (guarded by
#             L < age: rows at lags >= age are reset padding,
#             never read):
#               - every FIELD leaf of the row equals the
#                 leaf's value in the ghost state G_{L+1} -
#                 the boundary state the row was sampled
#                 from;
#               - the row's disable bit equals the disable
#                 expression evaluated over the row itself.
#             The row's INPUT leaves (the cycle's effective
#             op, derived inputs like pop_accepted) are not
#             field facts: they are pinned by the ghost CHAIN
#             (ghost_chain below), which executes one model
#             cycle from G_{L+1} under the recorded op and
#             asserts it lands exactly on G_L (the current
#             state for L = 0). Together: each history row is
#             the cycle row of a genuine predecessor boundary
#             state that satisfies the model invariant - the
#             monitor analogue of sm_invariant's fold clause:
#             the history is the fold of the model's own step
#             relation over past invariant states.
#   mon_ghost_inv  every ghost state satisfies the model's
#             coupling invariant (with its own ghost reference
#             state).
#
# The ghosts are auxiliary witnesses of the step assumption,
# not model state: they exist only inside one step's queries.
# Post-state, the ghosts shift with the history (G'_1 is the
# pre-step state, G'_j = G_{j-1}), so preservation of every
# clause is either by construction (the new lag-0 row is the
# pre-step state's own row, built by the executed monitor
# step) or a shift of a pre-state clause.
#
# Covers carry NO inductive clauses: a cover is a bounded
# reachability claim (Stage 2 discharges it); the generator
# silently excludes cover monitors from the clause set and
# the inductive bundle, and says so in sva_ind's output.
#
# The generator is property-generic: windows, leaf sets and
# disable expressions all come from the compiled bundle. The
# host-specific parts are injected: the model invariant
# (default sm_invariant.inv_formula) and the pair's
# input-derivation glue (sva_check.sm_inputs).

import z3

import check_ind
import check_seq
import check_sym
import extract
import sm_invariant
import sva
import sva_check
import tir
from sva import SvaError

OPS = check_seq.OPS
DEPTH = check_seq.DEPTH
NSTATE = check_seq.NSTATE
_and = check_seq._and
_infeasible = check_sym._infeasible


def _num(v):
    if isinstance(v, bool):
        return z3.BitVecVal(1 if v else 0, 64)
    if isinstance(v, int):
        return z3.BitVecVal(v, 64)
    if isinstance(v, z3.BoolRef):
        return z3.If(v, z3.BitVecVal(1, 64), z3.BitVecVal(0, 64))
    return v


def _val_eq(a, b):
    """Term-level equality of two TIR-shaped values (OptVal /
    tuple / bool / int / z3), as a z3 Bool."""
    if isinstance(a, tir.OptVal) and isinstance(b, tir.OptVal):
        return _and(_val_eq(a.present, b.present),
                    _val_eq(a.value, b.value))
    if isinstance(a, tuple) and isinstance(b, tuple):
        if len(a) != len(b):
            return z3.BoolVal(False)
        return _and(*[_val_eq(x, y) for x, y in zip(a, b)])
    a, b = _num(a), _num(b)
    return a == b


def fields_eq(fa, fb, keys):
    return _and(*[_val_eq(fa[k], fb[k]) for k in keys])


# ----------------------------------------------------------------------
# Expression formulas over a leaf row
# ----------------------------------------------------------------------

def expr_value(expr, row):
    """The z3 value of an sva Expr over a leaf row (a dict of
    trace key -> value), mirroring sva_compile._Compiler's
    expr_at case by case (comparisons as ite(cmp, 1, 0), ~
    as logical not)."""
    if isinstance(expr, sva.Const):
        return z3.BitVecVal(expr.value, 64)
    if isinstance(expr, sva.LeafExpr):
        leaf = expr.leaf
        key = (leaf.key if isinstance(leaf, sva.ResolvedLeaf)
               else leaf.name)
        return _num(row[key])
    if isinstance(expr, sva.BinOp):
        l = expr_value(expr.lhs, row)
        r = expr_value(expr.rhs, row)
        if expr.op in ('==', '!=', '<', '<=', '>', '>='):
            c = {'==': l == r, '!=': l != r, '<': l < r,
                 '<=': l <= r, '>': l > r, '>=': l >= r}[expr.op]
            return z3.If(c, z3.BitVecVal(1, 64),
                         z3.BitVecVal(0, 64))
        if expr.op == '&':
            return l & r
        if expr.op == '|':
            return l | r
        if expr.op == '^':
            return l ^ r
        if expr.op == '+':
            return l + r
        if expr.op == '-':
            return l - r
        if expr.op == '*':
            return l * r
        raise SvaError(f"clause generation: bad binop {expr.op!r}")
    if isinstance(expr, sva.UnOp):
        if expr.op == '~':
            a = expr_value(expr.arg, row)
            return z3.If(a != 0, z3.BitVecVal(0, 64),
                         z3.BitVecVal(1, 64))
        raise SvaError(f"clause generation: bad unop {expr.op!r}")
    raise SvaError(
        f"clause generation: expression {type(expr).__name__} "
        "outside the Stage 3 fragment")


# ----------------------------------------------------------------------
# Monitor field naming (sva_compile's scheme)
# ----------------------------------------------------------------------

def prefix_of(cprop):
    return cprop.age_field[:-len('_age')]


def hist_name(cprop, key, lag):
    return (f"{prefix_of(cprop)}_h"
            f"{cprop.leaf_keys.index(key)}_{lag}")


def dis_name(cprop, lag):
    return f"{prefix_of(cprop)}_d{lag}"


# ----------------------------------------------------------------------
# The fragment gate: the clause generator refuses the same set
# the monitor compiler refuses, loudly, before any clause is
# built over a node it cannot price.
# ----------------------------------------------------------------------

_REJECTED = (sva.Within, sva.GotoRep, sva.NonConsecRep,
             sva.Eventually, sva.Until, sva.PropNot)


def _reject_outside_fragment(node, label):
    if isinstance(node, _REJECTED):
        raise SvaError(
            f"clause generation: property {label!r} uses "
            f"{type(node).__name__}, which is outside the "
            "Stage 3 fragment (the monitor compiler rejects "
            "the same set: no finite decision window)")
    for attr in ('prop', 'inner', 'lhs', 'rhs', 'ant', 'cons',
                 'seq', 'expr', 'arg', 'disable'):
        child = getattr(node, attr, None)
        if isinstance(child, (sva.Seq, sva.Prop, sva.Expr,
                              sva.PropertyRecord)):
            _reject_outside_fragment(child, label)


# ----------------------------------------------------------------------
# The clause generator
# ----------------------------------------------------------------------

class MonitorInvariant:
    """The generated monitor clauses for one compiled bundle.
    Clause builders take (fields, ref, ghosts, grefs): fields
    is the (augmented) model field dict, ghosts[j] is the
    field dict of the boundary state j+1 cycles ago and
    grefs[j] its reference state."""

    def __init__(self, bundle, inputs, model_inv=None):
        self.bundle = bundle
        self.inputs = set(inputs)
        self.model_inv = model_inv or sm_invariant.inv_formula
        self.props = [p for p in bundle.props
                      if p.kind in ('assert', 'assume')]
        if not self.props:
            raise SvaError(
                "clause generation: the bundle carries no "
                "Assert/Assume properties (covers are bounded "
                "only and have no inductive clauses)")
        for p in self.props:
            _reject_outside_fragment(p.record, p.label)
        self.max_window = max(p.window for p in self.props)
        self.n_ghosts = self.max_window - 1
        self.CLAUSES = {
            'mon_bad': self.clause_bad,
            'mon_age': self.clause_age,
            'mon_hist': self.clause_hist,
            'mon_ghost_inv': self.clause_ghost_inv,
        }

    # -- clause groups --
    def clause_bad(self, fields, ref, ghosts, grefs):
        return _and(*[_num(fields[p.bad_field]) == 0
                      for p in self.props])

    def clause_age(self, fields, ref, ghosts, grefs):
        out = []
        for p in self.props:
            age = _num(fields[p.age_field])
            out.append(_and(age >= 0, age <= p.window))
        return _and(*out)

    def clause_hist(self, fields, ref, ghosts, grefs):
        out = []
        for p in self.props:
            for lag in range(0, p.window - 1):
                if lag >= len(ghosts):
                    raise SvaError(
                        f"clause_hist: property {p.label!r} "
                        f"needs ghost {lag + 1} but only "
                        f"{len(ghosts)} ghost(s) were supplied")
                ghost = ghosts[lag]
                terms = []
                for k in p.leaf_keys:
                    if k in self.inputs:
                        continue
                    terms.append(_val_eq(
                        fields[hist_name(p, k, lag)],
                        sva_check.field_leaf_value(ghost, k)))
                row = {k: fields[hist_name(p, k, lag)]
                       for k in p.leaf_keys}
                if p.record.disable is None:
                    terms.append(
                        _num(fields[dis_name(p, lag)]) == 0)
                else:
                    dv = expr_value(p.record.disable, row)
                    terms.append(_val_eq(
                        fields[dis_name(p, lag)],
                        z3.If(dv != 0, z3.BitVecVal(1, 64),
                              z3.BitVecVal(0, 64))))
                out.append(z3.Implies(
                    _num(fields[p.age_field]) > lag,
                    _and(*terms)))
        return _and(*out) if out else z3.BoolVal(True)

    def clause_ghost_inv(self, fields, ref, ghosts, grefs):
        if not ghosts:
            return z3.BoolVal(True)
        return _and(*[self.model_inv(g, gr)
                      for g, gr in zip(ghosts, grefs)])

    def formula(self, fields, ref, ghosts, grefs, groups=None):
        groups = groups or list(self.CLAUSES)
        return _and(*[self.CLAUSES[g](fields, ref, ghosts, grefs)
                      for g in groups])


# ----------------------------------------------------------------------
# Ghost states and the provenance chain
# ----------------------------------------------------------------------

def ghost_fields(ex, initial, prefix):
    """Fresh symbolic values for a ghost boundary state:
    check_ind.sym_init_fields with a name prefix (so several
    ghosts - and the step's own state - coexist), and the same
    pinning discipline (construct-time constants and the
    fields the invariant fixes to one value keep their
    initial values)."""
    out = {}
    for k, v in initial.items():
        if k.startswith('cfg_') or k.startswith('_cfg_') \
                or k in check_ind._CONST_FIELDS \
                or (k.startswith('_pending_')
                    and k.endswith('_count')) \
                or k in ('_next_peek_head', '_next_peek_parked') \
                or isinstance(v, (tir.FactoryVal, str)):
            out[k] = check_seq.sym_fields(ex, {k: v})[k]
        elif isinstance(v, tir.OptVal):
            out[k] = tir.OptVal(z3.Bool(f'{prefix}_{k}_p'),
                                z3.BitVec(f'{prefix}_{k}_v', 64))
        elif isinstance(v, tuple):
            elems = []
            for i, e in enumerate(v):
                if isinstance(e, tir.OptVal):
                    elems.append(tir.OptVal(
                        z3.Bool(f'{prefix}_{k}_{i}_p'),
                        z3.BitVec(f'{prefix}_{k}_{i}_v', 64)))
                elif isinstance(e, bool):
                    elems.append(z3.Bool(f'{prefix}_{k}_{i}'))
                else:
                    elems.append(z3.BitVec(f'{prefix}_{k}_{i}',
                                            64))
            out[k] = tuple(elems)
        elif isinstance(v, bool):
            out[k] = z3.Bool(f'{prefix}_{k}')
        else:
            out[k] = z3.BitVec(f'{prefix}_{k}', 64)
    return out


def ghost_chain(ex, ir, minv, fields, rstate, inputs_fn,
                base_keys, tag='g'):
    """Build the provenance-chain assumption for minv's
    history rows. Returns (cond, audits, ghosts, grefs):
    ghosts[j] / grefs[j] are the symbolic boundary state and
    reference state j+1 cycles before (fields, rstate); cond
    is the conjunction over lags of the disjunction of that
    lag's path conditions (each path: the recorded op branch,
    one executed issue+tick from the lag's ghost source, the
    row's input leaves equal to that execution's derived
    inputs, and the execution's result equal to the lag's
    target state field for field); audits are
    (context, dropped-path cond, where) triples for the
    executor paths dropped along the way, in check_ind's
    audit discipline. If some lag has no feasible path, cond
    is False - the caller treats an infeasible seed as a
    vacuity alarm, never as a proof."""
    max_w = minv.max_window
    if max_w <= 1:
        return z3.BoolVal(True), [], [], []
    initial = ir.initial_fields()
    eq_keys = [k for k in base_keys
               if not isinstance(initial[k],
                                 (tir.FactoryVal, str))]
    ghosts = [ghost_fields(ex, initial, f'{tag}{j}')
              for j in range(1, max_w)]
    grefs = [[z3.BitVec(f'{tag}r{j}_{i}', 64)
              for i in range(NSTATE)]
             for j in range(1, max_w)]
    audits = []
    lag_conds = []
    for lag in range(max_w - 1):
        source = ghosts[lag]
        target = fields if lag == 0 else ghosts[lag - 1]
        data_c = z3.BitVec(f'data_{tag}{lag}', 64)
        idx_c = z3.BitVec(f'idx_{tag}{lag}', 64)
        path_conds = []
        for opname, opcode in OPS.items():
            bc = _and(*[fields[hist_name(p, 'op', lag)] == opcode
                        for p in minv.props
                        if p.window >= lag + 2
                        and 'op' in p.leaf_keys])
            drop_mark = len(ex.dropped)
            issued = []
            if opname == 'alloc':
                rdy_out = extract.call_method(
                    ex, ir, [(source, bc)], 'alloc', 'rdy', [])
                for f, cc, rdy in rdy_out:
                    tr = ex.truth(rdy)
                    tc = _and(cc, tr)
                    if not _infeasible(tc):
                        for f2, c2, _ret in extract.call_method(
                                ex, ir, [(f, tc)], 'alloc',
                                'method', [ex.const(0), data_c]):
                            issued.append((f2, c2, OPS['alloc']))
                    nc = _and(cc, z3.Not(tr)
                              if not isinstance(tr, bool)
                              else (not tr))
                    if not _infeasible(nc):
                        issued.append((f, nc, OPS['idle']))
            elif opname == 'idle':
                issued.append((source, bc, OPS['idle']))
            else:
                ifc, args = {
                    'pop': ('pop_front', [ex.const(0)]),
                    'release': ('release_head', [ex.const(0)]),
                    'write': ('write_entry', [idx_c, data_c]),
                    'clear': ('clear', [ex.const(0)]),
                    'reset': ('reset_storage', [ex.const(0)]),
                }[opname]
                for f, cc, _ret in extract.call_method(
                        ex, ir, [(source, bc)], ifc, 'method',
                        args):
                    issued.append((f, cc, OPS[opname]))
            for f, cc, eff_op in issued:
                tf, tc_list = extract.run_tick(
                    ex, ir, [f], reset=False, conds=[cc])
                for f2, c_tick in zip(tf, tc_list):
                    if _infeasible(c_tick):
                        continue
                    terms_in = inputs_fn(source, eff_op, f2, ex)
                    eqs = []
                    for p in minv.props:
                        if p.window < lag + 2:
                            continue
                        for k in p.leaf_keys:
                            if k not in minv.inputs:
                                continue
                            if k not in terms_in:
                                raise SvaError(
                                    f"ghost chain: the pair's "
                                    f"input glue does not derive "
                                    f"input leaf {k!r} (property "
                                    f"{p.label!r})")
                            eqs.append(_val_eq(
                                fields[hist_name(p, k, lag)],
                                terms_in[k]))
                    eqs.append(fields_eq(f2, target, eq_keys))
                    pc = _and(c_tick, *eqs)
                    if opname == 'write':
                        pc = _and(pc, idx_c >= 0, idx_c < DEPTH)
                    if not _infeasible(pc):
                        path_conds.append(pc)
            for d in ex.dropped[drop_mark:]:
                audits.append(
                    (_and(bc, minv.model_inv(source, grefs[lag])),
                     d, f'ghost lag {lag} {opname}'))
        if not path_conds:
            return z3.BoolVal(False), audits, ghosts, grefs
        lag_conds.append(z3.Or(*path_conds))
    return _and(*lag_conds), audits, ghosts, grefs
