"""coi.py - cone-of-influence slicing over a ModelIR.

Summary-based dataflow slicing on TIR forms. For every
function (tick blocks, interface methods and rdys,
helpers) compute, in atom space (('f', field) field sources
and ('p', param) parameter sources):

  ret_deps   atoms the returned value may depend on
  write_deps field -> atoms that field's new value may
             depend on (RHS data, target indices, enclosing
             branch conditions, and callees' summaries with
             parameter atoms substituted by the actual
             arguments' atom sets)
  cond_deps  atoms the function's execution PATH
             CONDITIONS may mention: every branch ('if')
             test the executor may fork on, with locals
             substituted, plus callees' cond_deps with
             parameter atoms substituted by the actual
             arguments' atom sets.

ret/write deps model VALUE dependence. cond_deps models
a different, term-level dependence the checkers create
by MERGING forked paths (check_seq.merge_entries,
check_seq._merge_ret): a merged value is an If-chain
over the full path conditions of every execution merged
into it, so its z3 term mentions every field read by
any branch condition along those executions - including
branches in driver functions (tick blocks) that neither
write the observed fields nor enclose their writes.
A cone used to account for a built term's atoms (the
bb_cover slice audit in ftq_check_ind.py) must therefore
close over the pipeline drivers' cond_deps as well as
their write_deps. field_closure below does NOT absorb
cond_deps: its question is value influence across a
cycle boundary, where a branch on an outside field
matters only if it guards a write to a closure field -
and that control dependence is already in write_deps.

The field closure for a checker starts from the fields the
observed values depend on (the called interfaces'
ret_deps, in field atoms) and closes over write_deps:
a field in the closure pulls in every field atom in the
write_deps of every function that writes it (tick blocks
and called interfaces are the drivers). A field outside
the closure cannot influence any observation or any
closure field in any future cycle, so its carried value
may be replaced by a constant at a cycle boundary - the
trimming soundness argument. (Control dependence is
included: a write under a branch depends on the branch
condition's atoms.)
"""


def _body(v):
    if isinstance(v, tuple) and len(v) == 2 \
            and isinstance(v[1], list):
        return v[1]
    return v


def _params(v):
    if isinstance(v, tuple) and len(v) == 2 \
            and isinstance(v[1], list):
        return list(v[0])
    return []


def function_table(ir):
    """name -> (params, body) for every executable function."""
    fns = {}
    for phase, bl in ir.blocks.items():
        for i, pair in enumerate(bl):
            fns[f'blk:{phase}:{i}'] = (_params(pair), _body(pair))
    for name, ifc in ir.interfaces.items():
        for kind in ('method', 'rdy'):
            if kind in ifc:
                fns[f'ifc:{name}:{kind}'] = (
                    _params(ifc[kind]), _body(ifc[kind]))
    for name, body in ir.helpers.items():
        fns[f'helper:{name}'] = (_params(body), _body(body))
    return fns


class _Summaries:
    def __init__(self, fns):
        self.fns = fns
        self.ret = {n: set() for n in fns}
        self.writes = {n: {} for n in fns}
        self.cond = {n: set() for n in fns}
        self.busy = set()
        # path-condition atom accumulator for the function
        # currently being analyzed (None outside analyze)
        self._cond_acc = None

    def callee(self, key):
        for cand in (f'helper:{key}', f'ifc:{key}:method'):
            if cand in self.fns:
                return cand
        return None

    def _note_call_cond(self, cname, arg_deps):
        """Accumulate a callee's cond_deps into the
        caller's cond summary, with parameter atoms
        substituted by the actual arguments' atom sets:
        a call's execution forks on the callee's branch
        conditions, evaluated over the actual arguments,
        so those atoms join the caller's path conditions
        wherever the call is evaluated."""
        if self._cond_acc is None:
            return
        self.analyze(cname)
        cparams = self.fns[cname][0]
        for atom in self.cond[cname]:
            if atom[0] == 'f':
                self._cond_acc.add(atom)
            elif atom[1] in cparams:
                i = cparams.index(atom[1])
                if i < len(arg_deps):
                    self._cond_acc |= arg_deps[i]

    def expr_deps(self, e, env, fn):
        """Atom set an expression's value may depend on.
        env: local name -> atom set."""
        out = set()
        if isinstance(e, tuple):
            if not e:
                return out
            tag = e[0]
            if tag == 'field':
                return {('f', e[1])}
            if tag == 'local':
                return set(env.get(e[1], {('p', e[1])}))
            if tag == 'call' and len(e) >= 3 \
                    and isinstance(e[1], tuple) and e[1] \
                    and e[1][0] == 'method':
                cname = self.callee(e[1][1])
                arg_deps = [self.expr_deps(a, env, fn)
                            for a in e[2]]
                if cname is not None:
                    self.analyze(cname)
                    self._note_call_cond(cname, arg_deps)
                    cparams = self.fns[cname][0]
                    for atom in self.ret[cname]:
                        if atom[0] == 'f':
                            out.add(atom)
                        elif atom[1] in cparams:
                            i = cparams.index(atom[1])
                            if i < len(arg_deps):
                                out |= arg_deps[i]
                    # a call's return may also be control-
                    # dependent on everything the callee read
                    # is NOT tracked; return summaries carry
                    # branch conditions already (see _stmts).
                return out
            for y in e:
                out |= self.expr_deps(y, env, fn)
            return out
        if isinstance(e, list):
            for y in e:
                out |= self.expr_deps(y, env, fn)
        return out

    def target_field(self, t):
        if isinstance(t, tuple) and t:
            if t[0] == 'field':
                return t[1]
            if t[0] == 'subscript':
                return self.target_field(t[1])
        return None

    def _stmts(self, stmts, env, cond, fn, ret, writes):
        for st in stmts:
            if not isinstance(st, tuple) or not st:
                continue
            tag = st[0]
            if tag == 'assign' and len(st) == 3:
                tgt, rhs = st[1], st[2]
                deps = self.expr_deps(rhs, env, fn) | cond
                deps |= self.expr_deps(tgt, env, fn) \
                    if self.target_field(tgt) else set()
                f = self.target_field(tgt)
                if f is not None:
                    writes.setdefault(f, set())
                    writes[f] |= deps
                    self._call_writes(rhs, env, cond, fn, writes)
                elif isinstance(tgt, tuple) and tgt \
                        and tgt[0] == 'local':
                    env[tgt[1]] = env.get(tgt[1], set()) | deps
                    self._call_writes(rhs, env, cond, fn, writes)
                else:
                    self._call_writes(rhs, env, cond, fn, writes)
            elif tag == 'if' and len(st) == 4:
                c = self.expr_deps(st[1], env, fn) | cond
                if self._cond_acc is not None:
                    # the executor forks on this test: its
                    # atoms (locals substituted, enclosing
                    # tests included) enter the path
                    # condition of every path through here,
                    # and path conditions are merged into
                    # built terms by the checkers.
                    self._cond_acc |= c
                self._stmts(st[2], env, c, fn, ret, writes)
                self._stmts(st[3], env, c, fn, ret, writes)
            elif tag == 'for' and len(st) == 4:
                c = self.expr_deps(st[2], env, fn) | cond
                env2 = dict(env)
                env2[st[1]] = set()
                self._stmts(st[3], env2, c, fn, ret, writes)
                # loop-carried locals: merge back (may-deps)
                for k, v in env2.items():
                    env[k] = env.get(k, set()) | v
            elif tag == 'return' and len(st) == 2:
                ret |= self.expr_deps(st[1], env, fn) | cond
                self._call_writes(st[1], env, cond, fn, writes)
            elif tag == 'expr' and len(st) == 2:
                self._call_writes(st[1], env, cond, fn, writes)
            else:
                for y in st[1:]:
                    if isinstance(y, list):
                        self._stmts(y, env, cond, fn, ret, writes)
                    else:
                        self._call_writes(y, env, cond, fn,
                                          writes)

    def _call_writes(self, e, env, cond, fn, writes):
        """Field writes performed by callees inside an
        expression, with parameter substitution."""
        if isinstance(e, tuple):
            if e and e[0] == 'call' and len(e) >= 3 \
                    and isinstance(e[1], tuple) and e[1] \
                    and e[1][0] == 'method':
                cname = self.callee(e[1][1])
                if cname is not None:
                    self.analyze(cname)
                    cparams = self.fns[cname][0]
                    arg_deps = [self.expr_deps(a, env, fn)
                                for a in e[2]]
                    self._note_call_cond(cname, arg_deps)
                    for f, atoms in self.writes[cname].items():
                        sub = set()
                        for atom in atoms:
                            if atom[0] == 'f':
                                sub.add(atom)
                            elif atom[1] in cparams:
                                i = cparams.index(atom[1])
                                if i < len(arg_deps):
                                    sub |= arg_deps[i]
                        writes.setdefault(f, set())
                        writes[f] |= sub | cond
            for y in e:
                self._call_writes(y, env, cond, fn, writes)
        elif isinstance(e, list):
            for y in e:
                self._call_writes(y, env, cond, fn, writes)

    def analyze(self, name):
        if name in self.busy:
            return
        self.busy.add(name)
        params, body = self.fns[name]
        env = {p: {('p', p)} for p in params}
        ret = set()
        writes = {}
        cond_acc = set()
        saved = self._cond_acc
        # iterate: loop-carried and recursive summaries grow
        for _ in range(3):
            self._cond_acc = set()
            self._stmts(body, dict(env), set(), name, ret,
                        writes)
            cond_acc = self._cond_acc
        self._cond_acc = saved
        self.ret[name] = ret
        self.writes[name] = writes
        self.cond[name] = cond_acc
        self.busy.discard(name)


def cond_fields(S, key):
    """Field atoms in a function's cond_deps: the fields
    whose symbols may appear in path conditions of the
    function's execution, hence in any term the checkers
    build by merging that execution's forked paths."""
    return {a[1] for a in S.cond.get(key, ()) if a[0] == 'f'}


def field_closure(ir, called_ifcs):
    """Returns (closure, outside, summaries)."""
    fns = function_table(ir)
    S = _Summaries(fns)
    for n in fns:
        S.analyze(n)
    seed = set()
    drivers = []
    for name in called_ifcs:
        for kind in ('method', 'rdy'):
            key = f'ifc:{name}:{kind}'
            if key in fns:
                seed |= {a[1] for a in S.ret[key] if a[0] == 'f'}
                drivers.append(key)
    for phase in ir.blocks:
        for i in range(len(ir.blocks[phase])):
            drivers.append(f'blk:{phase}:{i}')
    closure = set(seed)
    changed = True
    while changed:
        changed = False
        for key in drivers:
            for f, atoms in S.writes[key].items():
                if f in closure:
                    add = {a[1] for a in atoms if a[0] == 'f'}
                    if not add <= closure:
                        closure |= add
                        changed = True
    outside = [f for f in ir.fields if f not in closure]
    return closure, outside, S


if __name__ == '__main__':
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import gen_extract

    o3 = os.path.expanduser('~/gem5/src/cpu/pyo3/pymtl3')
    ir = gen_extract.extract(
        'o3.ftq_cl', 'FTQCL',
        {'cfg_ftq_entries': 4, 'cfg_max_threads': 1}, o3)
    called = ['insert', 'bac_to_ftq', 'pop_head', 'squash',
              'reset_state', 'invalidate_ifc',
              'ftq_peek_advance', 'ftq_peek_reset',
              'size', 'is_empty', 'is_full', 'is_ready',
              'is_head_ready', 'num_free_entries',
              'get_sq_flush', 'ftq_peek_peek', 'ftq_peek_valid',
              'bb_idx_covering_pc']
    closure, outside, S = field_closure(ir, called)
    print(f'fields {len(ir.fields)}: closure {len(closure)}, '
          f'outside {len(outside)}')
    for f in sorted(outside):
        print('  OUT', f)
