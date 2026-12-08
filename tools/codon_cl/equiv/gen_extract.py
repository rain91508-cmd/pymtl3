# gen_extract.py - extraction that REUSES the Codon translator
# (EQUIV_PLAN.md C3, revised 2026-12-01 at the user's direction).
#
# gen_engine.py already does the heavy lifting of converting a
# gem5 CL model into restricted Codon Python: elaboration, typing,
# scheduling, hierarchy flattening into an explicit state object.
# Its outputs are a stable interface - gen_tb.py consumes the same
# artifacts - so this extractor consumes them too, rather than
# importing gen_engine internals (which are under active
# development in another session):
#
#   gen_engine.codon   the translated model: typed field
#                      declarations, methods as plain functions on
#                      self, blocks as blk_<Class>_<name>(s)
#                      functions, schedules as SCHED_FF / SCHED_FLIP
#                      / SCHED_UPDATE id lists dispatched by run_blk
#   gen_report.txt     must say "0 problem(s)" - the dialect gate
#
# The generated Codon is parsed with the stdlib AST and translated
# into the same ModelIR the direct extractor (extract.py) produces,
# so the miter, the executor and the differential gates are shared.
# The direct extractor remains as an independent cross-check
# (test_differential.py gate A2): two extraction routes from the
# same model must agree field-by-field.

import ast
import os
import re
import subprocess
import sys
import tempfile

import tir
from extract import ModelIR

HERE = os.path.dirname(os.path.abspath(__file__))
GEN_ENGINE = os.path.join(HERE, '..', 'gen_engine.py')


def run_gen_engine(module_name, class_name, params, model_dir,
                   pymtl3_root=None, scratch=None):
    """Run the translator on the model; return the scratch dir.
    Raises DialectError unless the report says 0 problems."""
    scratch = scratch or tempfile.mkdtemp(prefix='equiv_gen_')
    pymtl3_root = pymtl3_root or os.path.expanduser(
        '~/gem5/pymtl3_submodule')
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join(
        [pymtl3_root, os.path.abspath(model_dir)])
    cmd = [sys.executable, GEN_ENGINE,
           '--module', module_name, '--class', class_name]
    for k, v in params.items():
        cmd += ['--param', f'{k}={v}']
    r = subprocess.run(cmd, cwd=scratch, env=env,
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise tir.DialectError(
            f"gen_engine failed for {module_name}.{class_name}:\n"
            f"{r.stdout}\n{r.stderr}")
    with open(os.path.join(scratch, 'gen_report.txt')) as f:
        report = f.read()
    m = re.search(r'^(\d+) problem\(s\)', report, re.M)
    if not m or int(m.group(1)) != 0:
        raise tir.DialectError(
            f"gen_engine reports problems for "
            f"{module_name}.{class_name}; a model outside the "
            f"translator dialect is outside the verifier dialect:\n"
            f"{report}")
    return scratch


def _fn_ir(fn, drop_first_arg=True, tenv=None):
    body = [st for st in fn.body
            if not (isinstance(st, ast.Expr)
                    and isinstance(st.value, ast.Constant)
                    and isinstance(st.value.value, str))]
    args = [a.arg for a in fn.args.args]
    if tenv is not None:
        for a in fn.args.args:
            tenv.locals[a.arg] = (
                tir.parse_ann_desc(a.annotation, tenv.records,
                                   tenv.component_classes)
                if a.annotation is not None else None)
    if drop_first_arg and args:
        args = args[1:]
    return (args, tir.translate_stmts(body, tenv))


def _desc_ok(d, records, top=True):
    """Whether a field of this descriptor belongs to the modeled
    state. Mirrors the original extractor's skip rule (un-modelable
    field types - the pair-logging buffers with their string
    tuples - are excluded entirely), extended to records: a
    string is modelable only as a whole field, never nested."""
    if d is None:
        return False
    if isinstance(d, str):
        return d in ('int', 'bool') or (top and d == 'str')
    if d[0] == 'opt':
        return _desc_ok(d[1], records, False)
    if d[0] == 'factory':
        # A constant-returning callable field (the entry factory):
        # modeled state - its FactoryVal is captured by the
        # concrete _init_state execution and read back by the
        # executor's factory-call fallback.
        return _desc_ok(d[1], records, False)
    if d[0] == 'list':
        return _desc_ok(d[1], records, False)
    if d[0] == 'tuple':
        return all(_desc_ok(x, records, False) for x in d[1])
    if d[0] == 'record':
        return d[1] in records and all(
            _desc_ok(t, records, False) for t in records[d[1]]['types'])
    return False


def _placeholder(d, records):
    if d == 'bool':
        return False
    if d == 'str':
        return ''
    if isinstance(d, tuple):
        if d[0] == 'list':
            return ()
        if d[0] == 'opt':
            return None
        if d[0] == 'factory':
            return None  # absent until _init_state assigns it
        if d[0] == 'record':
            return tuple(_leaf_placeholder(t, records)
                         for t in records[d[1]]['types'])
        if d[0] == 'tuple':
            return tuple(_placeholder(x, records) for x in d[1])
    return 0


def _leaf_placeholder(d, records):
    if isinstance(d, tuple) and d[0] == 'opt':
        return tir.OptVal(False, _placeholder(d[1], records))
    return _placeholder(d, records)


def _const_form(node):
    """A constant default expression -> ('const', value), or None.
    Handles negative literals (-1 is a UnaryOp in the AST)."""
    if isinstance(node, ast.Constant):
        return ('const', node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) \
            and isinstance(node.operand, ast.Constant) \
            and isinstance(node.operand.value, int):
        return ('const', -node.operand.value)
    return None


def _sig_defaults(fn):
    """Per-parameter default TIR forms for a def (None where the
    parameter has no constant default)."""
    args = fn.args
    names = [a.arg for a in args.args]
    out = [None] * len(names)
    for name, dnode in zip(names[len(names) - len(args.defaults):],
                           args.defaults):
        out[names.index(name)] = _const_form(dnode)
    return out


def _record_info(node, component_classes):
    """A record (dataclass) class -> registry entry, or None when
    the class is not a modelable record. Records may not nest in
    this slice (no FTQ record's leaf is another record)."""
    leaves, types, methods = [], [], {}
    init_fn = None
    for item in node.body:
        if isinstance(item, ast.AnnAssign) \
                and isinstance(item.target, ast.Name):
            d = tir.parse_ann_desc(item.annotation, {},
                                   component_classes)
            if d is None or (isinstance(d, tuple)
                             and d[0] in ('record', 'component')):
                return None
            leaves.append(item.target.id)
            types.append(d)
        elif isinstance(item, ast.FunctionDef):
            if item.name == '__init__':
                init_fn = item
            else:
                methods[item.name] = item
    if not leaves:
        return None
    defaults = [None] * len(leaves)
    if init_fn is not None:
        args = init_fn.args
        names = [a.arg for a in args.args][1:]
        for name, dnode in zip(
                names[len(names) - len(args.defaults):], args.defaults):
            if name in leaves:
                defaults[leaves.index(name)] = _const_form(dnode)
    return {'leaves': leaves, 'types': types, 'defaults': defaults,
            'methods': methods}




def _run_blk_map(tree):
    """blk_id -> block function name (or None for the flip marker)."""
    out = {}
    for node in tree.body:
        if not (isinstance(node, ast.FunctionDef) and node.name == 'run_blk'):
            continue
        stack = list(node.body)
        while stack:
            st = stack.pop()
            if isinstance(st, ast.If):
                t = st.test
                if isinstance(t, ast.Compare) and len(t.ops) == 1 \
                        and isinstance(t.ops[0], ast.Eq) \
                        and isinstance(t.comparators[0], ast.Constant):
                    bid = t.comparators[0].value
                    if len(st.body) == 1 and isinstance(st.body[0], ast.Pass):
                        out[bid] = None
                    elif len(st.body) == 1 and isinstance(st.body[0], ast.Expr) \
                            and isinstance(st.body[0].value, ast.Call) \
                            and isinstance(st.body[0].value.func, ast.Name):
                        out[bid] = st.body[0].value.func.id
                    else:
                        raise tir.DialectError("run_blk body outside subset")
                stack.extend(st.orelse)
    return out


def _sched(tree, name):
    for node in tree.body:
        tgt = val = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            tgt, val = node.targets[0], node.value
        elif isinstance(node, ast.AnnAssign):
            tgt, val = node.target, node.value
        if isinstance(tgt, ast.Name) and tgt.id == name \
                and isinstance(val, ast.List):
            return [e.value for e in val.elts]
    return []


def extract(module_name, class_name, params, model_dir,
            pymtl3_root=None, scratch=None):
    """ModelIR from the translator's generated Codon for the model.

    Multi-class (the FTQ extension): the generated module may
    hold several component classes (the root plus one level of
    subcomponents) and record classes. Fields are collected into
    one global namespace - root fields under their own names,
    subcomponent fields prefixed '<attr>.' - matching the
    translator's flattening in fields.json, and every function is
    translated with a TEnv for its owning class (see tir.py)."""
    scratch = run_gen_engine(module_name, class_name, params,
                             model_dir, pymtl3_root, scratch)
    codon_path = os.path.join(scratch, 'gen_engine.codon')
    with open(codon_path) as f:
        tree = ast.parse(f.read())

    class_nodes = {n.name: n for n in tree.body
                   if isinstance(n, ast.ClassDef)}
    if class_name not in class_nodes:
        raise tir.DialectError(
            f"generated Codon has no class {class_name}")
    blk_fns = {n.name: n for n in tree.body
               if isinstance(n, ast.FunctionDef)
               and n.name.startswith('blk_')}

    # Component classes: the root plus every class owning a block.
    component_classes = {class_name}
    blk_owner = {}
    for fname in blk_fns:
        for cls in class_nodes:
            if fname.startswith(f'blk_{cls}_'):
                blk_owner[fname] = cls
                component_classes.add(cls)
                break

    # Record classes: every remaining class that parses as one.
    records = {}
    for name, node in class_nodes.items():
        if name in component_classes:
            continue
        info = _record_info(node, component_classes)
        if info is not None:
            records[name] = info

    # Per-class field / method tables.
    comp = {}
    for cls in component_classes:
        fields, methods, init_fn, state_fn = {}, {}, None, None
        for item in class_nodes[cls].body:
            if isinstance(item, ast.AnnAssign) \
                    and isinstance(item.target, ast.Name):
                fields[item.target.id] = tir.parse_ann_desc(
                    item.annotation, records, component_classes)
            elif isinstance(item, ast.FunctionDef):
                if item.name == '__init__':
                    init_fn = item
                elif item.name == '_init_state':
                    state_fn = item
                else:
                    methods[item.name] = item
        comp[cls] = {'fields': fields, 'methods': methods,
                     'init': init_fn, 'state': state_fn}

    # Namespaces: root, then its subcomponents (one level).
    namespaces = {class_name: ''}
    for local, d in comp[class_name]['fields'].items():
        if isinstance(d, tuple) and d[0] == 'component':
            if d[1] not in comp:
                raise tir.DialectError(
                    f"subcomponent class {d[1]} was not generated")
            namespaces[d[1]] = local + '.'
    for cls, prefix in namespaces.items():
        if not prefix:
            continue
        for local, d in comp[cls]['fields'].items():
            if isinstance(d, tuple) and d[0] == 'component':
                raise tir.DialectError(
                    "subcomponents nested deeper than one level are "
                    "outside the slice")

    # Global field descriptors (all fields, for typing) and the
    # modeled state subset (for placeholders / initial values).
    gall = {}
    for cls, prefix in namespaces.items():
        for local, d in comp[cls]['fields'].items():
            if isinstance(d, tuple) and d[0] == 'component':
                continue
            if local == 'reset':
                continue  # the tick's input, not state (see make_tenv)
            gall[prefix + local] = d
    gdesc = {g: d for g, d in gall.items() if _desc_ok(d, records)}

    method_types = {}
    method_args = {}
    method_defaults = {}
    for cls, prefix in namespaces.items():
        for name, fn in comp[cls]['methods'].items():
            method_types[prefix + name] = (
                tir.parse_ann_desc(fn.returns, records,
                                   component_classes)
                if fn.returns is not None else None)
            method_args[prefix + name] = [a.arg for a in fn.args.args][1:]
            method_defaults[prefix + name] = _sig_defaults(fn)[1:]
        if comp[cls]['state'] is not None:
            method_args[prefix + '_init_state'] = [
                a.arg for a in comp[cls]['state'].args.args][1:]
            method_defaults[prefix + '_init_state'] = \
                _sig_defaults(comp[cls]['state'])[1:]
    for rn, info in records.items():
        for name, fn in info['methods'].items():
            method_types[f'{rn}.{name}'] = (
                tir.parse_ann_desc(fn.returns, records,
                                   component_classes)
                if fn.returns is not None else None)
            method_args[f'{rn}.{name}'] = [a.arg for a in fn.args.args]
            method_defaults[f'{rn}.{name}'] = _sig_defaults(fn)

    def make_tenv(cls, prefix, self_record=None):
        t = tir.TEnv()
        t.records = {rn: {'leaves': i['leaves'], 'types': i['types'],
                          'defaults': i['defaults']}
                     for rn, i in records.items()}
        t.record_methods = {rn: set(i['methods'])
                            for rn, i in records.items()}
        t.fields = gall
        if self_record is not None:
            t.field_map = {}
            t.comp_fields = {}
            t.own_methods = set(records[self_record]['methods'])
        else:
            # 'reset' maps to the tick's reset input under its bare
            # name in every class (run_tick supplies inputs['reset'];
            # a subcomponent's reset is driven by the root's).
            t.field_map = {
                local: ('reset' if local == 'reset'
                        else prefix + local)
                for local, d in comp[cls]['fields'].items()
                if not (isinstance(d, tuple) and d[0] == 'component')}
            t.comp_fields = {
                local: d[1]
                for local, d in comp[cls]['fields'].items()
                if isinstance(d, tuple) and d[0] == 'component'}
            t.own_methods = set(comp[cls]['methods'])
        t.own_prefix = prefix
        t.method_types = method_types
        t.method_args = method_args
        t.method_defaults = method_defaults
        t.component_classes = component_classes
        t.self_record = self_record
        return t

    ir = ModelIR()
    ir.helpers = {}

    # Helpers: subcomponent methods under dotted keys.
    for cls, prefix in namespaces.items():
        if not prefix:
            continue
        for name, fn in comp[cls]['methods'].items():
            ir.helpers[prefix + name] = _fn_ir(
                fn, tenv=make_tenv(cls, prefix))
        if comp[cls]['state'] is not None:
            ir.helpers[prefix + '_init_state'] = _fn_ir(
                comp[cls]['state'], tenv=make_tenv(cls, prefix))

    # Record methods: only those a component body references by
    # name (an unreferenced record method is never translated -
    # FTQHeadEntry.in_range's chained comparison stays outside
    # the dialect and is never reached).
    all_rec_method_names = set()
    for info in records.values():
        all_rec_method_names.update(info['methods'])

    def scan_refs(node, acc):
        for n in ast.walk(node):
            if isinstance(n, ast.Attribute) \
                    and n.attr in all_rec_method_names:
                acc.add(n.attr)

    referenced = set()
    for cls in namespaces:
        for fn in comp[cls]['methods'].values():
            scan_refs(fn, referenced)
        if comp[cls]['state'] is not None:
            scan_refs(comp[cls]['state'], referenced)
    for fn in blk_fns.values():
        scan_refs(fn, referenced)
    changed = True
    while changed:
        changed = False
        for rn, info in records.items():
            for name, fn in info['methods'].items():
                key = f'{rn}.{name}'
                if name in referenced and key not in ir.helpers:
                    ir.helpers[key] = _fn_ir(
                        fn, drop_first_arg=False,
                        tenv=make_tenv(None, '', self_record=rn))
                    before = set(referenced)
                    scan_refs(fn, referenced)
                    changed = changed or referenced != before

    # Blocks: schedule id lists -> run_blk dispatch -> blk fns.
    id2fn = _run_blk_map(tree)
    for phase, sched_name in (('ff', 'SCHED_FF'),
                              ('update', 'SCHED_UPDATE')):
        for bid in _sched(tree, sched_name):
            fn_name = id2fn.get(bid)
            if fn_name is None:
                continue
            if fn_name not in blk_fns:
                raise tir.DialectError(
                    f"scheduled block {fn_name} not found")
            owner = blk_owner[fn_name]
            ir.blocks[phase].append(_fn_ir(
                blk_fns[fn_name], drop_first_arg=False,
                tenv=make_tenv(owner, namespaces[owner])))

    # Interfaces: root methods X with a sibling X_rdy; anything
    # else on the root is a helper.
    root_methods = comp[class_name]['methods']
    for name, fn in root_methods.items():
        if name.endswith('_rdy'):
            continue
        rdy_name = name + '_rdy'
        if rdy_name in root_methods:
            ir.interfaces[name] = {
                'method': _fn_ir(fn, tenv=make_tenv(class_name, '')),
                'rdy': _fn_ir(root_methods[rdy_name],
                              tenv=make_tenv(class_name, '')),
            }
        else:
            ir.helpers[name] = _fn_ir(fn, tenv=make_tenv(class_name, ''))
    for name in root_methods:
        if name.endswith('_rdy') and name[:-4] not in ir.interfaces:
            raise tir.DialectError(f"rdy without method: {name}")

    ir.list_elem_opt = {
        g: (isinstance(d, tuple) and d[0] == 'list'
            and isinstance(d[1], tuple) and d[1][0] == 'opt')
        for g, d in gdesc.items()}
    ir.records = {rn: i['leaves'] for rn, i in records.items()}

    # Initial values: placeholders, then __init__ constants, then
    # the root _init_state executed concretely over them with the
    # elaboration parameters bound (subcomponent _init_state runs
    # as a helper call from the root's, over the global fields).
    initial = {g: _placeholder(d, records) for g, d in gdesc.items()}
    for cls, prefix in namespaces.items():
        init_fn = comp[cls]['init']
        if init_fn is None:
            continue
        for st in init_fn.body:
            if isinstance(st, ast.Assign) and len(st.targets) == 1 \
                    and isinstance(st.targets[0], ast.Attribute) \
                    and isinstance(st.value, ast.Constant):
                g = prefix + st.targets[0].attr
                if g in initial:
                    initial[g] = st.value.value
    state_fn = comp[class_name]['state']
    if state_fn is not None:
        init_kwargs = {}
        root_init = comp[class_name]['init']
        if root_init is not None:
            for st in root_init.body:
                if isinstance(st, ast.Expr) \
                        and isinstance(st.value, ast.Call) \
                        and isinstance(st.value.func, ast.Attribute) \
                        and st.value.func.attr == '_init_state' \
                        and isinstance(st.value.func.value, ast.Name):
                    init_kwargs = {
                        kw.arg: kw.value.value
                        for kw in st.value.keywords
                        if isinstance(kw.value, ast.Constant)}
        defaults = {}
        args = state_fn.args
        argnames = [a.arg for a in args.args][1:]
        for name, dflt in zip(argnames[len(argnames) - len(args.defaults):],
                              args.defaults):
            if isinstance(dflt, ast.Constant):
                defaults[name] = dflt.value
        locals_ = dict(defaults)
        locals_.update(params)
        locals_.update(init_kwargs)
        ex = tir.Executor(symbolic=False)
        ex.list_elem_opt = ir.list_elem_opt
        ex.helpers = ir.helpers
        p = tir.Path(True, dict(initial), locals_)
        results = ex.exec_stmts(
            _fn_ir(state_fn, tenv=make_tenv(class_name, ''))[1], [p])
        if len(results) != 1:
            raise tir.DialectError("_init_state forked under concrete "
                                   "execution; initial state is ambiguous")
        initial = {k: results[0].fields[k] for k in gdesc}

    for name, v in initial.items():
        if name.startswith('_cfg_'):
            ir.constants[name] = v
        else:
            ir.fields[name] = v

    ir.generated_from = codon_path
    return ir
