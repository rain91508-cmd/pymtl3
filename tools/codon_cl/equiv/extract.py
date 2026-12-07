# extract.py - the PyMTL3 extractor of EQUIV_PLAN.md (component C3),
# M1 slice. Elaborates a CL model with stock PyMTL3, reads the field
# set and the tick schedules from the elaborated model (the same
# _sched metadata the Codon translator consumes), and translates the
# block and method bodies from the model's own source into TIR
# (tir.py). Single component, no subcomponents in M1; anything
# outside that shape raises DialectError.
#
# Tick semantics (matching PyMTL3's CL schedule and the generated
# Codon engine): one tick executes the ff schedule, then the update
# schedule. The posedge-flip phase carries no value semantics for
# these models (no double-buffered wires) and is not represented.

import ast
import importlib
import inspect
import textwrap

from pymtl3 import DefaultPassGroup

import tir


class ModelIR:
    def __init__(self):
        self.fields = {}      # state field name -> initial value (int/bool)
        self.constants = {}   # _cfg_* field name -> elaborated value
        self.blocks = {'ff': [], 'update': []}   # phase -> [fn_ir]
        self.interfaces = {}  # name -> {'method': fn_ir|None, 'rdy': fn_ir|expr}

    def initial_fields(self):
        f = dict(self.constants)
        f.update(self.fields)
        return f


def _decorator_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Call):
        return _decorator_name(node.func)
    return None


def extract(module_name, class_name, params):
    mod = importlib.import_module(module_name)
    cls = getattr(mod, class_name)
    dut = cls(**params)
    dut.apply(DefaultPassGroup())

    ir = ModelIR()
    for name, value in vars(dut).items():
        if name in ('clk', 'reset'):
            continue
        if isinstance(value, bool) or isinstance(value, int):
            if name.startswith('_cfg_'):
                ir.constants[name] = value
            else:
                ir.fields[name] = value

    sched = dut._sched
    ff_names = [fn.__name__ for fn in sched.schedule_ff]
    update_names = [fn.__name__ for fn in sched.update_schedule]

    src = textwrap.dedent(inspect.getsource(cls))
    tree = ast.parse(src)
    class_def = tree.body[0]
    construct = None
    for item in class_def.body:
        if isinstance(item, ast.FunctionDef) and item.name == 'construct':
            construct = item
            break
    if construct is None:
        raise tir.DialectError(f"{class_name}: no construct() found")

    nested = {}   # nested function name -> FunctionDef
    blocks = {}   # block name -> 'ff' | 'update'
    for item in construct.body:
        if isinstance(item, ast.FunctionDef):
            nested[item.name] = item
            for dec in item.decorator_list:
                dn = _decorator_name(dec)
                if dn == 'update_ff':
                    blocks[item.name] = 'ff'
                elif dn in ('update_once', 'update'):
                    blocks[item.name] = 'update'

    def fn_ir(fn_def):
        args = [a.arg for a in fn_def.args.args]
        return (args, tir.translate_stmts(fn_def.body))

    for name in ff_names:
        if name not in blocks or blocks[name] != 'ff':
            raise tir.DialectError(f"scheduled ff block {name} not an @update_ff body")
        ir.blocks['ff'].append(fn_ir(nested[name]))
    for name in update_names:
        if name not in blocks:
            raise tir.DialectError(f"scheduled update block {name} has no recognized decorator")
        ir.blocks['update'].append(fn_ir(nested[name]))

    # Interfaces: s.<ifc> = CalleeIfcCL(method=<fn|lambda>, rdy=<fn|lambda>)
    for item in construct.body:
        if not isinstance(item, ast.Assign) or len(item.targets) != 1:
            continue
        tgt = item.targets[0]
        if not (isinstance(tgt, ast.Attribute)
                and isinstance(tgt.value, ast.Name) and tgt.value.id == 's'):
            continue
        call = item.value
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                and call.func.id in ('CalleeIfcCL', 'CallerIfcCL')):
            continue
        entry = {'method': None, 'rdy': None}
        for kw in call.keywords:
            if kw.arg not in ('method', 'rdy'):
                continue
            if isinstance(kw.value, ast.Name):
                entry[kw.arg] = fn_ir(nested[kw.value.id])
            elif isinstance(kw.value, ast.Lambda):
                args = [a.arg for a in kw.value.args.args]
                entry[kw.arg] = (args, [('return', tir.translate_expr(kw.value.body))])
            else:
                raise tir.DialectError(
                    f"interface {tgt.attr}: {kw.arg} is neither a nested function nor a lambda")
        ir.interfaces[tgt.attr] = entry

    return ir


def _wire(ex, ir):
    ex.helpers = getattr(ir, 'helpers', {})
    ex.list_elem_opt = getattr(ir, 'list_elem_opt', {})


def run_tick(ex, ir, fields, reset, conds=None):
    """One tick over a list of symbolic/concrete field-states: returns
    a list of field dicts (one per path). fields: list of dicts.
    conds, when given, seeds each path's condition (the returned
    conditions then include it) so the executor's fork pruning
    can use the caller's assumptions during the tick, exactly as
    call_method already does for the issue phase."""
    _wire(ex, ir)
    inputs = {'reset': ex.const(reset)}
    if conds is None:
        conds = [ex.z3.BoolVal(True) if ex.symbolic else True] * len(fields)
    paths = [tir.Path(c, dict(f), {})
             for f, c in zip(fields, conds)]
    # carry path conditions through: rebuild via exec_function-like flow
    out = []
    for p in paths:
        cur = [p]
        for phase in ('ff', 'update'):
            for fn in ir.blocks[phase]:
                nxt = []
                for q in cur:
                    r = ex.exec_stmts(fn[1], [q], inputs)
                    nxt.extend(r)
                cur = nxt
        out.extend(cur)
    return [p.fields for p in out], [p.cond for p in out]


def call_method(ex, ir, fields_conds, ifc, method_or_rdy, args):
    """Call an interface method (or rdy) on each (fields, cond) state.
    Returns a list of (fields, cond, returned)."""
    _wire(ex, ir)
    entry = ir.interfaces[ifc][method_or_rdy]
    if entry is None:
        # No rdy given means always ready; no method means nothing to do.
        return [(f, c, ex.const(True) if method_or_rdy == 'rdy' else None)
                for f, c in fields_conds]
    arg_names, stmts = entry
    out = []
    for f, c in fields_conds:
        p = tir.Path(c, dict(f), dict(zip(arg_names, args)))
        for q in ex.exec_stmts(stmts, [p]):
            out.append((q.fields, q.cond, q.returned))
    return out
