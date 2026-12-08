# tir.py - the transition IR of EQUIV_PLAN.md (component C4) and its
# executor. Translated from the Python AST of generated Codon bodies
# (gen_extract.py) or CL model bodies (extract.py). Anything outside
# the subset raises DialectError with a location - never a silent
# approximation (EQUIV_PLAN section 4).
#
# Expression IR (tuples):
#   ('const', value)            int/bool/str constant, or None (an
#                               absent Optional)
#   ('field', name)             s.<name> read (state, config, or an
#                               externally supplied input like reset)
#   ('local', name)             local variable / method argument
#   ('binop', op, lhs, rhs)     op in + - * & | ^ << >> %
#   ('unop', op, e)             op in not ~ -
#   ('boolop', op, [e, ...])    op in and or
#   ('cmp', op, lhs, rhs)       op in == != < <= > >= is isnot
#   ('tuple', [e, ...])         a Python tuple value
#   ('list', [e, ...])          a list value (executor: a tuple)
#   ('subscript', base, idx)    base[idx]; base a list value
#   ('ite', test, a, b)
#   ('call', func, [args])      func is ('helper', name) for a
#                               self.<fn>() call, ('fieldcall', name)
#                               for calling a field's value (the
#                               entry factory), ('builtin', name)
#                               for len/bool/int, ('optwrap',) for
#                               Optional[T](x)
#   ('factory', body)           a lambda with a constant body (the
#                               entry factory in _init_state)
# Statement IR (tuples):
#   ('assign', target, expr)    target is ('field', n), ('local', n)
#                               or ('subscript', base_tgt, idx)
#   ('if', test, body, orelse)
#   ('for', var, [range args], body)   bounds must be concrete
#   ('break',) ('continue',) ('raise',)
#   ('return', expr)
#   ('expr', expr)
# Assert statements are dropped at translation: they state legality
# conditions the drivers enforce by construction (rdy discipline),
# and they never modify state.
#
# M3 additions (rulings M3-1/M3-3): list state is an unrolled tuple
# of scalars per field; a subscript read with a symbolic index is a
# mux over the elements (with Python negative-index wrap), a
# subscript write updates every element conditionally. Optional[T]
# values are OptVal(present, value) pairs. Helper calls execute
# inline and may fork the path, so eval returns a list of
# (path, value) pairs; for non-call expressions it is a singleton.
#
# The executor is path-splitting: executing a statement list over a
# list of Path objects returns a list of Paths, one per feasible
# branch, each carrying its path condition. It runs in two domains:
# concrete (plain Python values, 64-bit wrapping for ints) for
# differential testing, and symbolic (z3 BitVec(64) / Bool) for the
# miter. Integer width is uniformly 64; model-level masking (e.g.
# & _cfg_mask) is what enforces narrower widths, exactly as in the
# model itself.

import ast

INT_W = 64
MASK64 = (1 << INT_W) - 1


def _wrap64(v):
    """Wrap a Python int to signed 64-bit. The value domain is
    signed: models use -1 as a sentinel (INVALID) and test it with
    signed comparisons, matching the generated Codon's int."""
    v &= MASK64
    return v - (1 << INT_W) if v > MASK64 // 2 else v


class DialectError(Exception):
    pass


class _Break(Exception):
    pass


class _Continue(Exception):
    pass


class _DeadPath(Exception):
    """A symbolic path drove a concrete list write out of range:
    the model left its operating envelope on this path (a fixed
    capacity exceeded). The path dies; its condition is recorded
    in Executor.dropped so the driver can audit whether the
    path was feasible under its assumptions at all."""


class OptVal:
    """An Optional[T] value: a presence flag and a payload."""
    __slots__ = ('present', 'value')

    def __init__(self, present, value):
        self.present = present
        self.value = value

    def __repr__(self):
        return f"OptVal({self.present!r}, {self.value!r})"


class FactoryVal:
    """A constant-returning callable field value (entry factory)."""
    __slots__ = ('value',)

    def __init__(self, value):
        self.value = value

    def __repr__(self):
        return f"FactoryVal({self.value!r})"


def _loc(node):
    return f"line {getattr(node, 'lineno', '?')}"


_BINOPS = {
    ast.Add: '+', ast.Sub: '-', ast.Mult: '*', ast.BitAnd: '&',
    ast.BitOr: '|', ast.BitXor: '^', ast.LShift: '<<',
    ast.RShift: '>>', ast.Mod: '%',
}
_CMPOPS = {
    ast.Eq: '==', ast.NotEq: '!=', ast.Lt: '<', ast.LtE: '<=',
    ast.Gt: '>', ast.GtE: '>=',
}


# ----------------------------------------------------------------------
# Typed translation (the FTQ extension: records, subcomponents)
#
# translate_expr / translate_stmts take an optional TEnv. With
# tenv=None the translation is exactly the original single-class
# dialect. With a TEnv (built by gen_extract.py), the generated
# code of composed models becomes translatable:
#
#   - a record (dataclass) value is a TIR tuple of its leaves, in
#     declaration order; a leaf read x.<leaf> is ('leaf', base, k);
#     a construction Rec(...) is ('tuple', [leaf forms]) with
#     keyword arguments resolved against the registry and missing
#     leaves filled from the record's __init__ defaults;
#   - a record method call x.m(...) is ('call', ('recmethod',
#     RecName, m), [base] + args) - the executor binds the record
#     value as the helper's 'self' argument;
#   - field references are translated directly to GLOBAL names:
#     the root class's fields keep their names, a subcomponent's
#     fields are prefixed '<attr>.' (the translator's own
#     flattening, mirrored in fields.json). A subcomponent method
#     call s.<attr>.m(...) is ('call', ('method', '<attr>.m'),
#     ...) and the subcomponent's own methods are registered in
#     the helper table under those dotted keys, so one global
#     field dict serves every function.
#
# Types are descriptors: 'int' | 'bool' | 'str' | ('opt', d) |
# ('list', d) | ('record', name) | ('tuple', [d, ...]) |
# ('component', class). They only guide translation (leaf
# indices, call resolution); the executor's value domain is
# unchanged. A local's type is learned from its annotation or
# from the first assignment's value - an approximation that is
# sound for generated code, which assigns before use on every
# path with a consistent type.
# ----------------------------------------------------------------------

class TEnv:
    def __init__(self):
        self.records = {}          # name -> {'leaves','types','defaults'}
        self.record_methods = {}   # record name -> {method names}
        self.fields = {}           # global field name -> descriptor
        self.field_map = {}        # owner-local field name -> global name
        self.comp_fields = {}      # owner-local name -> component class
        self.own_methods = set()   # method names of the owning class
        self.own_prefix = ''       # helper key prefix for own methods
        self.method_types = {}     # helper key -> return descriptor
        self.method_args = {}      # helper key -> [parameter names]
        self.method_defaults = {}  # helper key -> [default forms]
        self.locals = {}           # local name -> descriptor
        self.self_record = None    # record name when translating its method
        self.component_classes = set()


def parse_ann_desc(node, records, component_classes):
    """Annotation AST -> type descriptor, or None when the type is
    outside the dialect (dicts, sets, callables with arguments,
    ...). A nullary Callable is the entry-factory shape: its
    descriptor is ('factory', return descriptor)."""
    if isinstance(node, ast.Name):
        if node.id in ('int', 'bool', 'str'):
            return node.id
        if node.id in records:
            return ('record', node.id)
        if node.id in component_classes:
            return ('component', node.id)
        return None
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
        if node.value.id == 'Optional':
            inner = parse_ann_desc(node.slice, records, component_classes)
            return ('opt', inner) if inner is not None else None
        if node.value.id == 'Callable':
            # Callable[[], T] -> ('factory', T): a constant-returning
            # callable field (the entry factory). The translator
            # presents cfg_entry_factory as such a field; its value
            # is captured at _init_state time as a FactoryVal. A
            # callable taking arguments cannot be a constant
            # factory and stays outside the dialect.
            sl = node.slice
            if not isinstance(sl, ast.Tuple) or len(sl.elts) != 2:
                return None
            arglist, ret = sl.elts
            if not isinstance(arglist, ast.List) or arglist.elts:
                return None
            inner = parse_ann_desc(ret, records, component_classes)
            return ('factory', inner) if inner is not None else None
        if node.value.id == 'List':
            inner = parse_ann_desc(node.slice, records, component_classes)
            return ('list', inner) if inner is not None else None
        if node.value.id == 'Tuple':
            elts = node.slice.elts if isinstance(node.slice, ast.Tuple) \
                else [node.slice]
            ds = [parse_ann_desc(e, records, component_classes)
                  for e in elts]
            return ('tuple', ds) if all(d is not None for d in ds) else None
    return None


def _unwrap_desc(d):
    while isinstance(d, tuple) and d and d[0] == 'opt':
        d = d[1]
    return d


def type_of(form, tenv):
    """The descriptor of a TIR expression form under tenv (None
    when unknown). Only used to resolve leaf reads and calls."""
    if tenv is None or not isinstance(form, tuple) or not form:
        return None
    k = form[0]
    if k == 'const':
        v = form[1]
        if v is None:
            return ('opt', None)
        if isinstance(v, bool):
            return 'bool'
        if isinstance(v, int):
            return 'int'
        if isinstance(v, str):
            return 'str'
        return None
    if k == 'field':
        return tenv.fields.get(form[1])
    if k == 'local':
        return tenv.locals.get(form[1])
    if k == 'leaf':
        d = _unwrap_desc(type_of(form[1], tenv))
        if isinstance(d, tuple) and d[0] == 'record':
            return tenv.records[d[1]]['types'][form[2]]
        if isinstance(d, tuple) and d[0] == 'tuple' \
                and form[2] < len(d[1]):
            return d[1][form[2]]
        return None
    if k == 'subscript':
        d = _unwrap_desc(type_of(form[1], tenv))
        if isinstance(d, tuple) and d[0] == 'list':
            return d[1]
        if isinstance(d, tuple) and d[0] == 'tuple':
            idx = form[2]
            if idx[0] == 'const' and isinstance(idx[1], int) \
                    and not isinstance(idx[1], bool) \
                    and 0 <= idx[1] < len(d[1]):
                return d[1][idx[1]]
        return None
    if k == 'tuple':
        return ('tuple', [type_of(e, tenv) for e in form[1]])
    if k == 'list':
        return ('list', type_of(form[1][0], tenv) if form[1] else None)
    if k == 'ite':
        a = type_of(form[2], tenv)
        return a if a is not None else type_of(form[3], tenv)
    if k == 'call':
        f = form[1]
        if f[0] == 'optwrap':
            return ('opt', type_of(form[2][0], tenv))
        if f[0] == 'method':
            return tenv.method_types.get(f[1])
        if f[0] == 'recmethod':
            return tenv.method_types.get(f"{f[1]}.{f[2]}")
        if f[0] == 'builtin':
            return {'len': 'int', 'bool': 'bool', 'int': 'int'}[f[1]]
        return None
    if k == 'binop':
        for t in (type_of(form[2], tenv), type_of(form[3], tenv)):
            if isinstance(t, tuple) and t[0] in ('list', 'tuple'):
                return t
        return 'int'
    if k in ('boolop', 'cmp'):
        return 'bool'
    if k == 'unop':
        return 'bool' if form[1] == 'not' else type_of(form[2], tenv)
    if k == 'factory':
        return ('factory', type_of(form[1], tenv))
    return None


def _xlate_value(node, tenv):
    """Translate a value-position node under tenv, returning
    (form, descriptor, kind) with kind 'value', 'sroot' (the bare
    s/self root) or ('comp', attr) for a subcomponent reference."""
    if isinstance(node, ast.Name):
        if node.id in ('s', 'self'):
            if tenv.self_record:
                return (('local', 'self'),
                        ('record', tenv.self_record), 'value')
            return (None, None, 'sroot')
        return (('local', node.id), tenv.locals.get(node.id), 'value')
    if isinstance(node, ast.Attribute):
        bf, bd, bk = _xlate_value(node.value, tenv)
        attr = node.attr
        if bk == 'sroot':
            if attr in tenv.comp_fields:
                return (None, ('component', tenv.comp_fields[attr]),
                        ('comp', attr))
            if attr in tenv.field_map:
                g = tenv.field_map[attr]
                return (('field', g), tenv.fields.get(g), 'value')
            raise DialectError(
                f"{_loc(node)}: {attr!r} is not a field of the "
                f"translated class")
        if isinstance(bk, tuple) and bk[0] == 'comp':
            g = f"{bk[1]}.{attr}"
            if g in tenv.fields:
                return (('field', g), tenv.fields[g], 'value')
            raise DialectError(
                f"{_loc(node)}: {g!r} is not a subcomponent field "
                f"(a method used as a value is outside the dialect)")
        d = _unwrap_desc(bd)
        if isinstance(d, tuple) and d[0] == 'record':
            leaves = tenv.records[d[1]]['leaves']
            if attr not in leaves:
                raise DialectError(
                    f"{_loc(node)}: record {d[1]} has no leaf {attr!r}")
            k = leaves.index(attr)
            return (('leaf', bf, k),
                    tenv.records[d[1]]['types'][k], 'value')
        raise DialectError(
            f"{_loc(node)}: attribute read {attr!r} on a non-record "
            f"value is outside the dialect")
    if isinstance(node, ast.Subscript):
        bf, bd, bk = _xlate_value(node.value, tenv)
        if bk != 'value':
            raise DialectError(
                f"{_loc(node)}: subscript of a non-value is outside "
                f"the dialect")
        if isinstance(node.slice, ast.Slice):
            return (('slice', bf), None, 'value')
        idx = translate_expr(node.slice, tenv)
        d = _unwrap_desc(bd)
        elem = None
        if isinstance(d, tuple) and d[0] == 'list':
            elem = d[1]
        elif isinstance(d, tuple) and d[0] == 'tuple':
            if idx[0] == 'const' and isinstance(idx[1], int) \
                    and not isinstance(idx[1], bool) \
                    and 0 <= idx[1] < len(d[1]):
                elem = d[1][idx[1]]
        return (('subscript', bf, idx), elem, 'value')
    form = translate_expr(node, tenv)
    return (form, type_of(form, tenv), 'value')


def translate_expr(node, tenv=None):
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, bool, str)) or node.value is None:
            return ('const', node.value)
        raise DialectError(f"{_loc(node)}: constant {node.value!r} outside dialect")
    if isinstance(node, ast.Name):
        return ('local', node.id)
    if isinstance(node, ast.Attribute):
        if tenv is None:
            if isinstance(node.value, ast.Name) and node.value.id in ('s', 'self'):
                return ('field', node.attr)
            raise DialectError(f"{_loc(node)}: only s.<field> attribute reads are in the dialect")
        form, _, bk = _xlate_value(node, tenv)
        if bk != 'value':
            raise DialectError(
                f"{_loc(node)}: a bare component reference is not a value")
        return form
    if isinstance(node, ast.Subscript) and tenv is not None:
        form, _, bk = _xlate_value(node, tenv)
        if bk != 'value':
            raise DialectError(
                f"{_loc(node)}: subscript of a non-value is outside "
                f"the dialect")
        return form
    if isinstance(node, ast.IfExp):
        return ('ite', translate_expr(node.test, tenv),
                translate_expr(node.body, tenv),
                translate_expr(node.orelse, tenv))
    if isinstance(node, ast.BinOp):
        op = _BINOPS.get(type(node.op))
        if op is None:
            raise DialectError(f"{_loc(node)}: operator {type(node.op).__name__} outside dialect")
        return ('binop', op, translate_expr(node.left, tenv),
                translate_expr(node.right, tenv))
    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.Not):
            return ('unop', 'not', translate_expr(node.operand, tenv))
        if isinstance(node.op, ast.Invert):
            return ('unop', '~', translate_expr(node.operand, tenv))
        if isinstance(node.op, ast.USub):
            return ('unop', '-', translate_expr(node.operand, tenv))
        raise DialectError(f"{_loc(node)}: unary operator outside dialect")
    if isinstance(node, ast.BoolOp):
        op = 'and' if isinstance(node.op, ast.And) else 'or'
        return ('boolop', op, [translate_expr(v, tenv) for v in node.values])
    if isinstance(node, ast.Compare):
        if len(node.ops) != 1:
            # A chained comparison a <= b < c is (a <= b) and
            # (b < c) with b evaluated once. The TIR has no
            # let-binding, so b's form is duplicated - sound only
            # when every shared operand is call-free (a pure read:
            # locals, fields, subscripts, leaf reads), which is
            # checked here. FTQ's bb_idx_covering_pc chains over a
            # local (_pc); FTQHeadEntry.in_range chains over
            # record-method calls and stays refused.
            shared = node.comparators[:-1]
            for term in shared:
                for n in ast.walk(term):
                    if isinstance(n, ast.Call):
                        raise DialectError(
                            f"{_loc(node)}: chained comparison over "
                            f"a call is outside the dialect")
            parts = []
            operands = [node.left] + list(node.comparators)
            for i, opn in enumerate(node.ops):
                if isinstance(opn, ast.Is):
                    op = 'is'
                elif isinstance(opn, ast.IsNot):
                    op = 'isnot'
                else:
                    op = _CMPOPS.get(type(opn))
                    if op is None:
                        raise DialectError(
                            f"{_loc(node)}: comparison outside dialect")
                parts.append(('cmp', op,
                              translate_expr(operands[i], tenv),
                              translate_expr(operands[i + 1], tenv)))
            return ('boolop', 'and', parts)
        if isinstance(node.ops[0], ast.Is):
            op = 'is'
        elif isinstance(node.ops[0], ast.IsNot):
            op = 'isnot'
        else:
            op = _CMPOPS.get(type(node.ops[0]))
            if op is None:
                raise DialectError(f"{_loc(node)}: comparison outside dialect")
        return ('cmp', op, translate_expr(node.left, tenv),
                translate_expr(node.comparators[0], tenv))
    if isinstance(node, ast.Tuple):
        return ('tuple', [translate_expr(e, tenv) for e in node.elts])
    if isinstance(node, ast.List):
        return ('list', [translate_expr(e, tenv) for e in node.elts])
    if isinstance(node, ast.Subscript):
        if isinstance(node.slice, ast.Slice):
            return ('slice', translate_expr(node.value, tenv))
        return ('subscript', translate_expr(node.value, tenv),
                translate_expr(node.slice, tenv))
    if isinstance(node, ast.Lambda):
        if node.args.args:
            raise DialectError(f"{_loc(node)}: lambda with arguments outside dialect")
        return ('factory', translate_expr(node.body, tenv))
    if isinstance(node, ast.Call):
        return _translate_call(node, tenv)
    raise DialectError(
        f"{_loc(node)}: expression {type(node).__name__} outside the dialect subset")


def _call_args(node, tenv, key, skip_first=False):
    """Positional argument forms for a method call, resolving any
    keyword arguments against the callee's parameter names (the
    generated code calls _init_state and some methods with
    keywords). Every parameter must be supplied: the TIR carries
    no default values. skip_first drops the callee's 'self'
    parameter (record methods), which the caller supplies as the
    base value."""
    params = tenv.method_args.get(key)
    if params is None:
        if node.keywords:
            raise DialectError(
                f"{_loc(node)}: keyword call to {key!r}, whose "
                f"signature is not in the translation environment")
        return [translate_expr(a, tenv) for a in node.args]
    defaults = tenv.method_defaults.get(key) or [None] * len(params)
    if skip_first:
        params = params[1:]
        defaults = defaults[1:]
    vals = [None] * len(params)
    for i, a in enumerate(node.args):
        if i >= len(params):
            raise DialectError(
                f"{_loc(node)}: too many arguments for {key!r}")
        vals[i] = translate_expr(a, tenv)
    for kw in node.keywords:
        if kw.arg is None or kw.arg not in params:
            raise DialectError(
                f"{_loc(node)}: bad keyword for {key!r}")
        vals[params.index(kw.arg)] = translate_expr(kw.value, tenv)
    for i, v in enumerate(vals):
        if v is None and defaults[i] is not None:
            vals[i] = defaults[i]
    if any(v is None for v in vals):
        missing = [p for p, v in zip(params, vals) if v is None]
        raise DialectError(
            f"{_loc(node)}: call to {key!r} leaves parameters "
            f"{missing} unsupplied and they have no constant default")
    return vals


def _translate_call(node, tenv=None):
    f = node.func
    if tenv is not None and isinstance(f, ast.Name) \
            and f.id in tenv.records:
        # Record construction: positional and keyword arguments
        # resolved against the registry; unset leaves take the
        # record's __init__ defaults.
        rec = tenv.records[f.id]
        leaves, defaults = rec['leaves'], rec['defaults']
        vals = [None] * len(leaves)
        for i, a in enumerate(node.args):
            if i >= len(leaves):
                raise DialectError(
                    f"{_loc(node)}: too many arguments for record {f.id}")
            vals[i] = translate_expr(a, tenv)
        for kw in node.keywords:
            if kw.arg is None or kw.arg not in leaves:
                raise DialectError(
                    f"{_loc(node)}: bad keyword for record {f.id}")
            vals[leaves.index(kw.arg)] = translate_expr(kw.value, tenv)
        for i, v in enumerate(vals):
            if v is None:
                if defaults[i] is not None:
                    vals[i] = defaults[i]
                else:
                    raise DialectError(
                        f"{_loc(node)}: record {f.id} construction "
                        f"leaves {leaves[i]!r} unset and it has no "
                        f"default")
        return ('tuple', vals)
    if isinstance(f, ast.Attribute) and tenv is not None:
        if isinstance(f.value, ast.Name) \
                and f.value.id in ('s', 'self'):
            if tenv.self_record \
                    and f.attr in tenv.record_methods.get(
                        tenv.self_record, ()):
                key = f"{tenv.self_record}.{f.attr}"
                return ('call', ('recmethod', tenv.self_record, f.attr),
                        [('local', 'self')]
                        + _call_args(node, tenv, key, skip_first=True))
            if f.attr in tenv.own_methods:
                key = tenv.own_prefix + f.attr
                return ('call', ('method', key),
                        _call_args(node, tenv, key))
            if f.attr in tenv.field_map:
                # a callable field (the entry factory)
                if node.keywords:
                    raise DialectError(
                        f"{_loc(node)}: keyword arguments outside dialect")
                return ('call', ('method', tenv.field_map[f.attr]),
                        [translate_expr(a, tenv) for a in node.args])
            raise DialectError(
                f"{_loc(node)}: call of unknown method {f.attr!r}")
        if isinstance(f.value, ast.Attribute) \
                and isinstance(f.value.value, ast.Name) \
                and f.value.value.id in ('s', 'self') \
                and f.value.attr in tenv.comp_fields:
            key = f"{f.value.attr}.{f.attr}"
            return ('call', ('method', key),
                    _call_args(node, tenv, key))
        bf, bd, _ = _xlate_value(f.value, tenv)
        d = _unwrap_desc(bd)
        if isinstance(d, tuple) and d[0] == 'record':
            key = f"{d[1]}.{f.attr}"
            return ('call', ('recmethod', d[1], f.attr),
                    [bf] + _call_args(node, tenv, key, skip_first=True))
        raise DialectError(f"{_loc(node)}: call outside the dialect subset")
    if node.keywords:
        raise DialectError(f"{_loc(node)}: keyword arguments outside dialect")
    args = [translate_expr(a, tenv) for a in node.args]
    if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) \
            and f.value.id in ('s', 'self'):
        # self.<fn>(...) is a helper call, unless the attribute is a
        # plain field being called (the entry factory) - decided at
        # execution time by the caller via the func tag: helpers are
        # tried first by name in the executor's helper table.
        return ('call', ('method', f.attr), args)
    if isinstance(f, ast.Name) and f.id in ('len', 'bool', 'int'):
        return ('call', ('builtin', f.id), args)
    if isinstance(f, ast.Subscript) and isinstance(f.value, ast.Name) \
            and f.value.id == 'Optional':
        if len(args) != 1:
            raise DialectError(f"{_loc(node)}: Optional[T](x) takes one argument")
        return ('call', ('optwrap',), args)
    raise DialectError(f"{_loc(node)}: call outside the dialect subset")


def _translate_target(node, tenv=None):
    if tenv is not None and isinstance(node, (ast.Attribute, ast.Subscript)):
        form, _, bk = _xlate_value(node, tenv)
        if bk != 'value':
            raise DialectError(
                f"{_loc(node)}: assignment target outside dialect")
        # Records are written whole: a target chain may pass
        # through subscripts and fields but never through a record
        # leaf (a leaf write would be a partial record update).
        t = form
        while t[0] == 'subscript':
            t = t[1]
        if t[0] not in ('field', 'local'):
            raise DialectError(
                f"{_loc(node)}: assignment through a record leaf is "
                f"outside the dialect (records are written whole)")
        return form
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) \
            and node.value.id in ('s', 'self'):
        return ('field', node.attr)
    if isinstance(node, ast.Name):
        return ('local', node.id)
    if isinstance(node, ast.Subscript):
        base = node.value
        if isinstance(base, ast.Attribute) and isinstance(base.value, ast.Name) \
                and base.value.id in ('s', 'self'):
            btgt = ('field', base.attr)
        elif isinstance(base, ast.Name):
            btgt = ('local', base.id)
        else:
            raise DialectError(f"{_loc(node)}: subscript target base outside dialect")
        if isinstance(node.slice, ast.Slice):
            raise DialectError(f"{_loc(node)}: slice assignment outside dialect")
        return ('subscript', btgt, translate_expr(node.slice, tenv))
    raise DialectError(f"{_loc(node)}: assignment target outside dialect")


def _is_dead_try(st, rest):
    """A try/except that may be dropped at translation: every
    handler is `except ...: pass`, there is no else/finally, the
    body is a flat sequence of assignments to locals (values free
    of calls except len/bool/int and Optional[T](x) - in
    particular no method call, so nothing can mutate state), and
    none of those locals is read by any later statement. The one
    instance in the tree is FTQ's pop_head, whose try wraps a
    defensive diagnostic snapshot (_hi/_pi/_pe/_ce) whose results
    are never used: in the simulator a failing read is caught and
    the snapshot discarded, so not performing the reads at all is
    observationally identical."""
    if st.orelse or st.finalbody or not st.handlers:
        return False
    for h in st.handlers:
        if h.type is not None and not (isinstance(h.type, ast.Name)
                                       and h.type.id == 'Exception'):
            return False
        if not all(isinstance(x, ast.Pass) for x in h.body):
            return False
    assigned = set()
    for x in st.body:
        if isinstance(x, ast.Assign) and len(x.targets) == 1 \
                and isinstance(x.targets[0], ast.Name):
            tgt, val = x.targets[0], x.value
        elif isinstance(x, ast.AnnAssign) \
                and isinstance(x.target, ast.Name) and x.value is not None:
            tgt, val = x.target, x.value
        else:
            return False
        for n in ast.walk(val):
            if isinstance(n, ast.Call):
                f = n.func
                if isinstance(f, ast.Name) and f.id in ('len', 'bool', 'int'):
                    continue
                if isinstance(f, ast.Subscript) \
                        and isinstance(f.value, ast.Name) \
                        and f.value.id == 'Optional':
                    continue
                return False
        assigned.add(tgt.id)
    if not assigned:
        return False
    for later in rest:
        for n in ast.walk(later):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) \
                    and n.id in assigned:
                return False
    return True


def translate_stmts(stmts, tenv=None):
    out = []
    for stmt_idx, st in enumerate(stmts):
        if isinstance(st, ast.Assign):
            if len(st.targets) != 1:
                raise DialectError(f"{_loc(st)}: multi-target assignment outside dialect")
            if tenv is not None and isinstance(st.value, ast.Call) \
                    and isinstance(st.value.func, ast.Name) \
                    and st.value.func.id in tenv.component_classes:
                # s.<comp> = Cls(): subcomponent construction - the
                # component's state is initialized by its own
                # _init_state; there is no value to assign.
                continue
            tgt = _translate_target(st.targets[0], tenv)
            val = translate_expr(st.value, tenv)
            out.append(('assign', tgt, val))
            if tenv is not None and isinstance(st.targets[0], ast.Name):
                tenv.locals[st.targets[0].id] = type_of(val, tenv)
        elif isinstance(st, ast.AnnAssign):
            if st.value is not None:
                tgt = _translate_target(st.target, tenv)
                val = translate_expr(st.value, tenv)
                out.append(('assign', tgt, val))
                if tenv is not None and isinstance(st.target, ast.Name):
                    d = parse_ann_desc(st.annotation, tenv.records,
                                       tenv.component_classes)
                    tenv.locals[st.target.id] = \
                        d if d is not None else type_of(val, tenv)
        elif isinstance(st, ast.AugAssign):
            tgt = _translate_target(st.target, tenv)
            op = _BINOPS.get(type(st.op))
            if op is None:
                raise DialectError(f"{_loc(st)}: augmented operator outside dialect")
            out.append(('assign', tgt,
                        ('binop', op, tgt, translate_expr(st.value, tenv))))
        elif isinstance(st, ast.If):
            out.append(('if', translate_expr(st.test, tenv),
                        translate_stmts(st.body, tenv),
                        translate_stmts(st.orelse, tenv)))
        elif isinstance(st, ast.For):
            if st.orelse and not all(isinstance(x, ast.Pass) for x in st.orelse):
                raise DialectError(f"{_loc(st)}: for/else outside dialect")
            if not (isinstance(st.iter, ast.Call)
                    and isinstance(st.iter.func, ast.Name)
                    and st.iter.func.id == 'range'
                    and not st.iter.keywords):
                raise DialectError(f"{_loc(st)}: for loop not over range() outside dialect")
            if not isinstance(st.target, ast.Name):
                raise DialectError(f"{_loc(st)}: for target outside dialect")
            if tenv is not None:
                tenv.locals[st.target.id] = 'int'
            out.append(('for', st.target.id,
                        [translate_expr(a, tenv) for a in st.iter.args],
                        translate_stmts(st.body, tenv)))
        elif isinstance(st, ast.Break):
            out.append(('break',))
        elif isinstance(st, ast.Continue):
            out.append(('continue',))
        elif isinstance(st, ast.Return):
            out.append(('return',
                        translate_expr(st.value, tenv)
                        if st.value is not None else ('const', None)))
        elif isinstance(st, ast.Expr):
            out.append(('expr', translate_expr(st.value, tenv)))
        elif isinstance(st, ast.Assert):
            continue
        elif isinstance(st, ast.Try):
            if _is_dead_try(st, stmts[stmt_idx + 1:]):
                continue
            raise DialectError(
                f"{_loc(st)}: try statement outside the dialect "
                f"subset (only a dead diagnostic try/except-pass "
                f"is dropped)")
        elif isinstance(st, ast.Raise):
            out.append(('raise',))
        elif isinstance(st, ast.Pass):
            continue
        else:
            raise DialectError(
                f"{_loc(st)}: statement {type(st).__name__} outside the dialect subset")
    return out



# ----------------------------------------------------------------------
# Executor
# ----------------------------------------------------------------------

class Path:
    __slots__ = ('cond', 'fields', 'locals', 'returned', 'has_returned',
                 'broke', 'continued')

    def __init__(self, cond, fields, locals_):
        self.cond = cond
        self.fields = fields
        self.locals = locals_
        self.returned = None
        self.has_returned = False
        self.broke = False
        self.continued = False

    def clone(self):
        p = Path(self.cond, dict(self.fields), dict(self.locals))
        p.returned = self.returned
        p.has_returned = self.has_returned
        return p


class Executor:
    """Executes TIR statement lists. symbolic=False: concrete Python
    values. symbolic=True: z3 values (needs the z3 module).

    helpers: name -> fn_ir for self.<fn>() calls (set by the driver).
    list_elem_opt: list field name -> True if its elements are
    Optional (set by the driver from the extractor's type map)."""

    def __init__(self, symbolic=False):
        self.symbolic = symbolic
        self.helpers = {}
        self.list_elem_opt = {}
        self._feas_cache = {}
        self.dropped = []
        if symbolic:
            import z3
            self.z3 = z3

    # -- value helpers -------------------------------------------------
    def const(self, v):
        if v is None:
            return OptVal(self.z3.BoolVal(False) if self.symbolic else False,
                          self.z3.BitVecVal(0, INT_W) if self.symbolic else 0)
        if isinstance(v, bool):
            return self.z3.BoolVal(v) if self.symbolic else v
        if isinstance(v, str):
            return v
        if self.symbolic:
            return self.z3.BitVecVal(v & MASK64, INT_W)
        return _wrap64(v)

    def _is_bool(self, v):
        if isinstance(v, OptVal):
            return False
        if self.symbolic:
            return self.z3.is_bool(v)
        return isinstance(v, bool)

    def truth(self, v):
        """Branch condition as a path-condition conjunct (symbolic)
        or a plain bool (concrete)."""
        if isinstance(v, OptVal):
            raise DialectError("Optional used as a branch condition")
        if self._is_bool(v):
            return v
        if self.symbolic:
            return v != 0
        return v != 0

    def _and(self, a, b):
        if self.symbolic:
            return self.z3.And(self.truth(a), self.truth(b))
        return a and b

    def _not(self, a):
        if self.symbolic:
            return self.z3.Not(self.truth(a))
        return not a

    def _feasible(self, cond):
        if not self.symbolic:
            return bool(cond)
        if isinstance(cond, bool):
            return cond
        return not self.z3.is_false(self.z3.simplify(cond))

    def _branch_feasible(self, path_cond, test):
        """Feasibility of path_cond AND test for an 'if' fork,
        memoized on the (path, test) AST ids: the same helper
        walks recur across forked paths and across the drivers'
        per-op ticks, and simplifying the whole conjunction at
        every fork was a profiled hotspot. A test that simplifies
        to false on its own decides the conjunction without
        touching the (large) path condition."""
        if isinstance(test, bool):
            return test
        key = None
        if hasattr(path_cond, 'get_id') and hasattr(test, 'get_id'):
            key = (path_cond.get_id(), test.get_id())
            hit = self._feas_cache.get(key)
            if hit is not None and hit[0] is path_cond \
                    and hit[1] is test:
                return hit[2]
        if self.z3.is_false(self.z3.simplify(test)):
            res = False
        else:
            res = self._feasible(self._and(path_cond, test))
        if key is not None:
            # the cache must HOLD both terms: a z3 AST id is only
            # unique among live ASTs, and a verdict keyed on the
            # ids of terms that have since been freed can collide
            # with a different live term and prune a real path
            # (this bit: both broken fixtures went UNSAT)
            self._feas_cache[key] = (path_cond, test, res)
        return res

    def _feasible_strong(self, cond):
        """Solver-grade feasibility: simplify is the fast path;
        when it cannot decide, ask the solver. Needed once states
        are merged If-chains (the symbolic-op checker): a branch
        condition implied by the path condition but not folded by
        simplify forks a semantically dead path, and only the
        solver can tell it apart from a live one."""
        if not self.symbolic:
            return bool(cond)
        if isinstance(cond, bool):
            return cond
        if self.z3.is_false(self.z3.simplify(cond)):
            return False
        s = self.z3.Solver()
        s.add(cond)
        return s.check() != self.z3.unsat

    def _concrete_int(self, v):
        """The Python int a value denotes if it is a compile-time
        constant in this domain, else None."""
        if isinstance(v, bool):
            return None
        if isinstance(v, int):
            return v
        if self.symbolic:
            # This z3 build does not fold constant arithmetic at
            # construction time, so simplify first.
            s = self.z3.simplify(v)
            if self.z3.is_bv_value(s):
                n = s.as_long()
                return n - (1 << INT_W) if n > MASK64 // 2 else n
        return None

    def _mux(self, idx, elems):
        """Mux over elems by index idx (with Python negative wrap)."""
        n = len(elems)
        if not self.symbolic:
            return elems[idx]
        ci = self._concrete_int(idx)
        if ci is not None:
            return elems[ci]
        if isinstance(elems[0], tuple):
            # record elements: mux each leaf position separately
            return tuple(self._mux(idx, [e[j] for e in elems])
                         for j in range(len(elems[0])))
        is_opt = isinstance(elems[0], OptVal)
        if is_opt:
            vals = [e.value for e in elems]
            tpl = next((x for x in vals if isinstance(x, tuple)),
                       None)
            if tpl is not None:
                vals = [x if isinstance(x, tuple)
                        else self._zero_like(tpl) for x in vals]
            pres = self._mux(idx, [e.present for e in elems])
            val = self._mux(idx, vals)
            return OptVal(pres, val)
        elems = [self._bv_coerce(e) for e in elems]
        res = elems[-1]
        for k in range(n - 2, -1, -1):
            res = self.z3.If(idx == k, elems[k], res)
        # negative indices wrap: idx == -1 selects elems[-1] (already
        # the default), idx == -2 selects elems[-2], etc.
        for k in range(n - 2, -1, -1):
            neg = (k - n) & MASK64
            res = self.z3.If(idx == neg, elems[k], res)
        return res

    def _wrap_opt(self, v):
        if isinstance(v, OptVal):
            return v
        return OptVal(self.z3.BoolVal(True) if self.symbolic else True, v)

    def _zero_like(self, v):
        """A zero value with v's shape, for the absent side of
        an Optional merge: a None payload is the int 0 of the
        const(None) convention, which cannot merge with a
        record tuple. The payload is unobservable - the merged
        present selects against it - so a structural zero of
        the present side's shape stands in."""
        if isinstance(v, OptVal):
            inner = self._zero_like(v.value) \
                if isinstance(v.value, (tuple, OptVal)) \
                else self.const(0)
            return OptVal(self.const(False), inner)
        if isinstance(v, tuple):
            return tuple(self._zero_like(x) for x in v)
        return self.const(0)

    def _dont_care(self):
        """A fresh unconstrained 64-bit value, for reads whose
        value the model's own guards make unobservable (see the
        symbolic leaf case in eval)."""
        self._dc_counter = getattr(self, '_dc_counter', 0) + 1
        return self.z3.BitVec(f'_dc_{self._dc_counter}', INT_W)

    def _unwrap(self, v):
        """Use an Optional as its payload. The source models are
        written against plain values; the translator's Optional
        typing only records may-be-None, and use sites sit under a
        dominating None check. Unwrapping a concretely absent
        Optional is a model bug and stays loud."""
        if isinstance(v, OptVal):
            if not self.symbolic and not v.present:
                raise DialectError("unwrap of an absent Optional")
            return v.value
        return v

    # -- expression evaluation -----------------------------------------
    # eval returns a list of (path, value): helper calls can fork.
    def eval(self, e, path, inputs):
        kind = e[0]
        if kind == 'const':
            return [(path, self.const(e[1]))]
        if kind == 'field':
            name = e[1]
            if name in path.fields:
                v = path.fields[name]
                # A raw None can leak in from parameter defaults; in
                # this value domain None only ever means an absent
                # Optional.
                return [(path, self.const(None) if v is None else v)]
            if inputs is not None and name in inputs:
                return [(path, inputs[name])]
            raise DialectError(f"read of unknown field {name!r}")
        if kind == 'local':
            if e[1] in path.locals:
                v = path.locals[e[1]]
                return [(path, self.const(None) if v is None else v)]
            raise DialectError(f"read of unbound local {e[1]!r}")
        if kind in ('tuple', 'list'):
            return [(p, tuple(vs)) for p, vs in self._seq(e[1], path, inputs)]
        if kind == 'subscript':
            out = []
            for p, (base, idx) in self._seq([e[1], e[2]], path, inputs):
                if isinstance(base, OptVal):
                    base = self._unwrap(base)
                if not isinstance(base, tuple):
                    raise DialectError("subscript of a non-list value")
                out.append((p, self._mux(self._unwrap(idx), list(base))))
            return out
        if kind == 'leaf':
            out = []
            for p, base in self.eval(e[1], path, inputs):
                if isinstance(base, OptVal):
                    base = self._unwrap(base)
                if not isinstance(base, tuple):
                    if self.symbolic:
                        # Guarded read of an absent Optional: the
                        # base is None on this path, so every use
                        # sits under the model's own None check
                        # (concrete mode short-circuits before the
                        # read and keeps the loud raise). The
                        # value is a don't-care.
                        out.append((p, self._dont_care()))
                        continue
                    raise DialectError("leaf read on a non-record value")
                out.append((p, base[e[2]]))
            return out
        if kind == 'slice':
            raise DialectError("slice evaluated (only dead code may contain one)")
        if kind == 'factory':
            out = []
            for p, v in self.eval(e[1], path, inputs):
                out.append((p, FactoryVal(v)))
            return out
        if kind == 'ite':
            out = []
            for p, t in self.eval(e[1], path, inputs):
                t = self.truth(t)
                if not self.symbolic:
                    # Concrete execution follows Python's semantics:
                    # only the taken branch is evaluated. Evaluating
                    # both would perform guarded reads the model
                    # never performs (a leaf read on an absent
                    # Optional under a dominating None check, e.g.
                    # FTQ's `_e.start_pc if _e is not None else
                    # ...`). Symbolic execution still evaluates
                    # both branches and merges.
                    out.extend(self.eval(e[2] if t else e[3], p, inputs))
                    continue
                for q, a in self.eval(e[2], p, inputs):
                    for r, b in self.eval(e[3], q, inputs):
                        out.append((r, self._ite(t, a, b)))
            return out
        if kind == 'unop':
            op = e[1]
            out = []
            for p, v in self.eval(e[2], path, inputs):
                if op in ('~', '-'):
                    v = self._unwrap(v)
                elif isinstance(v, OptVal):
                    raise DialectError("Optional used in a unary operation")
                if op == 'not':
                    out.append((p, self._not(self.truth(v))
                                if not self._is_bool(v) else self._not(v)))
                elif op == '~':
                    out.append((p, ~v if self.symbolic else _wrap64(~v)))
                elif op == '-':
                    out.append((p, -v if self.symbolic else _wrap64(-v)))
                else:
                    raise AssertionError(op)
            return out
        if kind == 'boolop':
            out = [(path, None)]
            for sub in e[2]:
                nxt = []
                for p, acc in out:
                    if not self.symbolic and acc is not None \
                            and ((e[1] == 'and' and not self.truth(acc))
                                 or (e[1] == 'or' and self.truth(acc))):
                        # Concrete short-circuit, as in Python: the
                        # remaining operands are not evaluated, so
                        # their guarded reads never happen.
                        nxt.append((p, acc))
                        continue
                    for q, v in self.eval(sub, p, inputs):
                        if isinstance(v, OptVal):
                            raise DialectError("Optional used in a boolean operation")
                        nxt.append((q, v if acc is None else
                                    (self._and(acc, v) if e[1] == 'and' else
                                     (self.z3.Or(self.truth(acc),
                                                 self.truth(v))
                                      if self.symbolic
                                      else (acc or v)))))
                out = nxt
            return out
        if kind == 'binop':
            op = e[1]
            out = []
            for p, (l, r) in self._seq([e[2], e[3]], path, inputs):
                out.append((p, self._binop(op, l, r)))
            return out
        if kind == 'cmp':
            op = e[1]
            out = []
            for p, (l, r) in self._seq([e[2], e[3]], path, inputs):
                out.append((p, self._cmp(op, l, r)))
            return out
        if kind == 'call':
            return self._eval_call(e[1], e[2], path, inputs)
        raise AssertionError(kind)

    def _seq(self, exprs, path, inputs):
        acc = [(path, [])]
        for e in exprs:
            nxt = []
            for p, vs in acc:
                for q, v in self.eval(e, p, inputs):
                    nxt.append((q, vs + [v]))
            acc = nxt
        return acc

    def _ite(self, t, a, b):
        if not self.symbolic:
            return a if t else b
        if isinstance(a, tuple) and isinstance(b, tuple):
            # record values merge leaf by leaf
            return tuple(self._ite(t, x, y) for x, y in zip(a, b))
        if isinstance(a, OptVal) and isinstance(b, OptVal):
            av, bv = a.value, b.value
            if isinstance(av, tuple) and not isinstance(bv, tuple):
                bv = self._zero_like(av)
            elif isinstance(bv, tuple) and not isinstance(av, tuple):
                av = self._zero_like(bv)
            return OptVal(self._ite(t, a.present, b.present),
                          self._ite(t, av, bv))
        if isinstance(a, OptVal) or isinstance(b, OptVal):
            raise DialectError("IfExp branches disagree on Optional-ness")
        if self._is_bool(a) and self._is_bool(b):
            return self.z3.Or(self.z3.And(t, a),
                              self.z3.And(self.z3.Not(t), b))
        return self.z3.If(t, self._bv_coerce(a),
                          self._bv_coerce(b))

    def _bv_coerce(self, v):
        """Bools into the BitVec 0/1 convention for a mixed
        merge: a record leaf can be a Python bool or a z3 Bool
        on one path and a BitVec on another (the symbolic
        domain carries bools as BitVec 0/1, and truth()
        accepts either)."""
        if isinstance(v, bool):
            return self.z3.BitVecVal(1 if v else 0, INT_W)
        if isinstance(v, self.z3.BoolRef):
            return self.z3.If(v, self.z3.BitVecVal(1, INT_W),
                              self.z3.BitVecVal(0, INT_W))
        return v

    def _binop(self, op, l, r):
        l = self._unwrap(l)
        r = self._unwrap(r)
        if isinstance(l, tuple) or isinstance(r, tuple):
            if op == '*' and isinstance(l, tuple) and not isinstance(r, tuple):
                n = self._concrete_int(r)
                if n is None:
                    raise DialectError("list repetition count is not constant")
                return l * n
            if op == '*' and isinstance(r, tuple) and not isinstance(l, tuple):
                n = self._concrete_int(l)
                if n is None:
                    raise DialectError("list repetition count is not constant")
                return r * n
            raise DialectError("list value in an arithmetic operation")
        if op == '+':
            res = l + r
        elif op == '-':
            res = l - r
        elif op == '*':
            res = l * r
        elif op == '&':
            res = l & r
        elif op == '|':
            res = l | r
        elif op == '^':
            res = l ^ r
        elif op == '<<':
            res = l << r
        elif op == '>>':
            # z3py's BitVec >> is the arithmetic shift, matching the
            # signed value domain; Python's >> on wrapped signed
            # ints is arithmetic too.
            res = l >> r
        elif op == '%':
            res = self.z3.SRem(l, r) if self.symbolic else l % r
        else:
            raise AssertionError(op)
        return res if self.symbolic else (res if self._is_bool(l)
                                          else _wrap64(res))

    def _is_none(self, v):
        if isinstance(v, OptVal):
            return self._not(v.present)
        if v is None:
            return self.z3.BoolVal(True) if self.symbolic else True
        return self.z3.BoolVal(False) if self.symbolic else False

    def _cmp(self, op, l, r):
        if op in ('is', 'isnot'):
            if isinstance(r, OptVal) and not self._opt_is_absent_const(r):
                raise DialectError("'is' against a non-None value outside dialect")
            if not isinstance(r, OptVal) and r is not None:
                raise DialectError("'is' against a non-None value outside dialect")
            res = self._is_none(l)
            return res if op == 'is' else self._not(res)
        if isinstance(l, OptVal) or isinstance(r, OptVal):
            if op not in ('==', '!='):
                l = self._unwrap(l)
                r = self._unwrap(r)
                return self._cmp(op, l, r)
            if isinstance(l, OptVal) and isinstance(r, OptVal):
                eq = self._and(l.present == r.present,
                               self.z3.Or(self._not(l.present),
                                          l.value == r.value)
                               if self.symbolic else
                               (not l.present or l.value == r.value))
            elif isinstance(l, OptVal):
                eq = self._and(l.present, l.value == r) if self.symbolic \
                    else (l.present and l.value == r)
            else:
                eq = self._and(r.present, r.value == l) if self.symbolic \
                    else (r.present and r.value == l)
            return eq if op == '==' else self._not(eq)
        if self.symbolic and not self._is_bool(l):
            return {'==': l == r, '!=': l != r,
                    '<': l < r, '<=': l <= r,
                    '>': l > r, '>=': l >= r}[op]
        return {'==': l == r, '!=': l != r, '<': l < r, '<=': l <= r,
                '>': l > r, '>=': l >= r}[op]

    def _opt_is_absent_const(self, v):
        # A ('const', None) evaluates to OptVal with a constant False
        # presence; other OptVals have symbolic/concrete-True presence
        # possibilities, so 'is None' must go through _is_none.
        return True

    def _eval_call(self, func, arg_exprs, path, inputs):
        tag = func[0]
        if tag == 'recmethod':
            key = f"{func[1]}.{func[2]}"
            if key not in self.helpers:
                raise DialectError(f"call of unknown record method {key!r}")
            return self._call_helper(key, arg_exprs, path, inputs)
        if tag == 'method':
            name = func[1]
            if name in self.helpers:
                return self._call_helper(name, arg_exprs, path, inputs)
            # Not a helper: a field holding a callable (entry factory).
            out = []
            for p, vs in self._seq(arg_exprs, path, inputs):
                if name not in p.fields:
                    raise DialectError(f"call of unknown method {name!r}")
                fv = p.fields[name]
                if not isinstance(fv, FactoryVal):
                    raise DialectError(
                        f"call of non-callable field {name!r} "
                        "(not a helper, not a constant factory)")
                if vs:
                    raise DialectError("entry factory called with arguments")
                v = fv.value
                if isinstance(v, (int, bool)):
                    # The factory constant was captured during the
                    # concrete _init_state execution; put it in the
                    # current domain (a raw Python int would poison
                    # z3.If chains with Int-sorted leaves).
                    v = self.const(v)
                out.append((p, v))
            return out
        if tag == 'builtin':
            name = func[1]
            out = []
            for p, vs in self._seq(arg_exprs, path, inputs):
                (v,) = vs
                if name == 'len':
                    if not isinstance(v, tuple):
                        raise DialectError("len() of a non-list value")
                    out.append((p, self.const(len(v))))
                elif name == 'bool':
                    out.append((p, self.truth(v) if not isinstance(v, str)
                                else self.const(len(v) > 0)))
                elif name == 'int':
                    if isinstance(v, bool):
                        out.append((p, self.const(1 if v else 0)
                                    if not self.symbolic else
                                    self.z3.If(v, self.const(1), self.const(0))))
                    else:
                        out.append((p, v))
                else:
                    raise AssertionError(name)
            return out
        if tag == 'optwrap':
            out = []
            for p, v in self.eval(arg_exprs[0], path, inputs):
                out.append((p, self._wrap_opt(v)))
            return out
        raise AssertionError(tag)

    def _call_helper(self, name, arg_exprs, path, inputs):
        arg_names, stmts = self.helpers[name]
        out = []
        for p, vs in self._seq(arg_exprs, path, inputs):
            saved_locals = p.locals
            saved_returned, saved_has = p.returned, p.has_returned
            p.locals = dict(zip(arg_names, vs))
            p.returned, p.has_returned = None, False
            for q in self.exec_stmts(stmts, [p], inputs):
                if q.broke or q.continued:
                    raise DialectError(
                        f"break/continue escapes helper {name}")
                val = q.returned
                # Each result path needs its OWN copy of the
                # caller's locals: sharing one dict lets a later
                # sibling path's assignment overwrite this path's
                # locals (a forking helper called in assign
                # position returned the last sibling's value on
                # every path - found via get_by_index/_find_in_next
                # _data_upd in the M3 write_slots sequence).
                q.locals = dict(saved_locals)
                q.returned, q.has_returned = saved_returned, saved_has
                out.append((q, val))
        return out

    # -- statement execution --------------------------------------------
    def exec_stmts(self, stmts, paths, inputs=None):
        for st in stmts:
            nxt = []
            for p in paths:
                if p.has_returned or p.broke or p.continued:
                    nxt.append(p)
                    continue
                try:
                    nxt.extend(self._exec_stmt(st, p, inputs))
                except _DeadPath:
                    self.dropped.append(p.cond)
                except _Break:
                    p.broke = True
                    nxt.append(p)
                except _Continue:
                    p.continued = True
                    nxt.append(p)
            paths = nxt
            if not paths:
                break
        return paths

    def _write_target(self, tgt, v, p):
        if tgt[0] == 'field':
            p.fields[tgt[1]] = v
        elif tgt[0] == 'local':
            p.locals[tgt[1]] = v
        else:
            raise AssertionError(tgt[0])

    def _read_base(self, btgt, p, inputs):
        if btgt[0] == 'field':
            if btgt[1] in p.fields:
                return p.fields[btgt[1]]
            raise DialectError(f"read of unknown field {btgt[1]!r}")
        if btgt[1] in p.locals:
            return p.locals[btgt[1]]
        raise DialectError(f"read of unbound local {btgt[1]!r}")

    def _subscript_write(self, base, idx, v, elem_opt):
        if not isinstance(base, tuple):
            raise DialectError("subscript assignment to a non-list value")
        idx = self._unwrap(idx)
        if elem_opt:
            v = self._wrap_opt(v)
        elif isinstance(v, OptVal):
            raise DialectError("Optional stored into a plain list field")
        elems = list(base)
        if not self.symbolic:
            elems[idx] = v
            return tuple(elems)
        ci = self._concrete_int(idx)
        if ci is not None:
            if not -len(elems) <= ci < len(elems):
                raise _DeadPath(
                    f"concrete subscript write at {ci} into a "
                    f"{len(elems)}-slot list")
            elems[ci] = v
            return tuple(elems)
        n = len(elems)
        out = []
        for k in range(n):
            cond = self.z3.Or(idx == k, idx == ((k - n) & MASK64))
            if isinstance(elems[k], OptVal):
                old = elems[k]
                if not isinstance(v, OptVal):
                    raise DialectError("Optional stored into a plain list field")
                out.append(OptVal(self._ite(cond, v.present, old.present),
                                  self._ite(cond, v.value, old.value)))
            else:
                out.append(self._ite(cond, v, elems[k]))
        return tuple(out)

    def _exec_stmt(self, st, p, inputs):
        kind = st[0]
        if kind == 'assign':
            tgt, expr = st[1], st[2]
            out = []
            if tgt[0] == 'subscript':
                btgt, idx_expr = tgt[1], tgt[2]
                for q, v in self.eval(expr, p, inputs):
                    for r, idx in self.eval(idx_expr, q, inputs):
                        base = self._read_base(btgt, r, inputs)
                        elem_opt = btgt[0] == 'field' and \
                            self.list_elem_opt.get(btgt[1], False)
                        if btgt[0] == 'local' and base and \
                                isinstance(base[0], OptVal):
                            elem_opt = True
                        new = self._subscript_write(base, idx, v, elem_opt)
                        self._write_target(btgt, new, r)
                        out.append(r)
                return out
            for q, v in self.eval(expr, p, inputs):
                self._write_target(tgt, v, q)
                out.append(q)
            return out
        if kind == 'expr':
            return [q for q, _ in self.eval(st[1], p, inputs)]
        if kind == 'return':
            out = []
            for q, v in self.eval(st[1], p, inputs):
                q.returned = v
                q.has_returned = True
                out.append(q)
            return out
        if kind == 'raise':
            if self.symbolic and not self._feasible_strong(p.cond):
                # A raise on a semantically dead path: with merged
                # If-chain states, simplify-level pruning forks
                # paths the path condition actually rules out, and
                # a helper's error exit (alloc's no-free raise on
                # an rdy-true continuation) can sit on one. Drop
                # the path; a raise on a FEASIBLE path still stops
                # the run below - it is a genuine illegal call.
                return []
            raise DialectError("model raised on this path "
                               "(an illegal call for this state)")
        if kind == 'break':
            raise _Break()
        if kind == 'continue':
            raise _Continue()
        if kind == 'if':
            out = []
            for q, tv in self.eval(st[1], p, inputs):
                test = self.truth(tv)
                for branch_stmts, bcond in ((st[2], test),
                                            (st[3], self._not(test))):
                    cond = self._and(q.cond, bcond) if self.symbolic else bcond
                    if self.symbolic:
                        if not self._branch_feasible(q.cond, bcond):
                            continue
                    elif not cond:
                        continue
                    r = q.clone()
                    r.cond = cond if self.symbolic else True
                    out.extend(self.exec_stmts(branch_stmts, [r], inputs))
            return out
        if kind == 'for':
            var, arg_exprs, body = st[1], st[2], st[3]
            out = []
            for q, vs in self._seq(arg_exprs, p, inputs):
                vals = [self._concrete_int(v) for v in vs]
                if any(v is None for v in vals):
                    raise DialectError(
                        f"for loop bound is not a constant: "
                        f"{[repr(v)[:80] for v in vs]}")
                if len(vals) == 1:
                    rng = range(vals[0])
                elif len(vals) == 2:
                    rng = range(vals[0], vals[1])
                elif len(vals) == 3:
                    rng = range(vals[0], vals[1], vals[2])
                else:
                    raise DialectError("range() with more than 3 arguments")
                active = [q]
                done = []
                for i in rng:
                    if not active:
                        break
                    nxt = []
                    for a in active:
                        a.locals[var] = self.const(i)
                        nxt.extend(self.exec_stmts(body, [a], inputs))
                    active = []
                    for a in nxt:
                        if a.has_returned or a.broke:
                            a.broke = False
                            done.append(a)
                        else:
                            a.continued = False
                            active.append(a)
                    # paths whose loop variable write forked are all
                    # in nxt; each was executed exactly once above.
                out.extend(done)
                out.extend(active)
            return out
        raise AssertionError(kind)

    def exec_function(self, fn_ir, fields, args, inputs=None):
        """fn_ir: (arg_names, stmt list). Returns a list of Paths with
        .returned set. fields is copied per path."""
        arg_names, stmts = fn_ir
        p = Path(self.z3.BoolVal(True) if self.symbolic else True,
                 dict(fields), dict(args))
        return self.exec_stmts(stmts, [p], inputs)
