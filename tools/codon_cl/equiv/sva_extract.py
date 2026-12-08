# sva_extract.py - checker-side harvest of SVA properties
# (pymtl3_sva_design.md 2.3). gen_extract.py never instantiates
# the model - it parses gen_engine's output - so a construct()
# registry is invisible to it. The harvest therefore follows
# the counterexample-replay precedent (check_equiv.py:242ff):
# instantiate the model in THIS process, elaborate, walk
# _dsl.all_components, and read each component's
# _dsl.sva_props registry.
#
# Every field leaf is then resolved to its trace key and
# validated against the extracted TIR field census (the
# gen_extract ModelIR's initial fields): a leaf naming a field
# the census does not carry, an index into a scalar, an
# out-of-range index, or an undeclared input name is rejected
# with a located SvaError - the same fail-loud style as the
# dialect gate. Resolution rebuilds the record with
# ResolvedLeaf keys, which is the only form sva_eval accepts
# for field leaves.
#
# Probes (Stage 4) are harvested from the same registry walk
# (each component's _dsl.sva_probes). A probe is a named value
# expression with a layer tag; harvest resolves the probe's
# expression against the census and substitutes it for every
# prb("name") reference in a property, so downstream stages
# never see a probe reference. Layer stripping is a harvest
# option: with layers=<set of enabled layer names>, probes in
# other layers are dropped, and a property that still
# references a dropped probe fails harvest with a CensusError
# naming the probe and its layer - never a silent unbinding.

import copy
import importlib
import os
import sys

import sva
from sva import SvaError


class CensusError(SvaError):
    """A leaf failed census validation."""


def census_of(ir):
    """The field census of an extracted ModelIR: name ->
    initial value (tuples for list fields, ints for scalars)."""
    return ir.initial_fields()


def host_path_of(component, top):
    """The component's dotted path relative to the top, in
    census naming: '' for the top itself, 'sm' for s.sm, ..."""
    full = component._dsl.full_name
    top_full = top._dsl.full_name
    if full == top_full:
        return ""
    prefix = top_full + "."
    if not full.startswith(prefix):
        raise SvaError(f"component {full!r} is not under the top "
                       f"{top_full!r}")
    return full[len(prefix):]


def resolve_leaf(leaf, host_path, census, inputs):
    """Resolve one leaf to its trace key, validating as we go."""
    if isinstance(leaf, sva.ResolvedLeaf):
        return leaf.key
    if isinstance(leaf, sva.InputLeaf):
        if leaf.name not in inputs:
            raise CensusError(
                f"input leaf {leaf.name!r} is not declared in the "
                f"pair's input set {sorted(inputs)}")
        return leaf.name
    if isinstance(leaf, sva.Leaf):
        name = (f"{host_path}.{leaf.field}" if host_path
                else leaf.field)
        if name not in census:
            raise CensusError(
                f"field leaf {leaf.describe()} resolves to "
                f"{name!r}, which is not in the extracted field "
                f"census ({len(census)} fields)")
        value = census[name]
        is_list = isinstance(value, (tuple, list))
        if leaf.index is None:
            if is_list:
                raise CensusError(
                    f"field leaf {name!r} is a list field of "
                    f"length {len(value)}; an index is required")
            return name
        if not is_list:
            raise CensusError(
                f"field leaf {name!r} is a scalar field; the "
                f"index [{leaf.index}] does not apply")
        if not (0 <= leaf.index < len(value)):
            raise CensusError(
                f"field leaf {name!r} has length {len(value)}; "
                f"index [{leaf.index}] is out of range")
        return f"{name}[{leaf.index}]"
    raise SvaError(f"resolve_leaf: unknown leaf {type(leaf).__name__}")


class _Resolver:
    def __init__(self, census, inputs, path_of=None, probes=None,
                 stripped_probes=None, enabled_layers=None,
                 context=None):
        self.census = census
        self.inputs = set(inputs)
        self.path_of = path_of
        # probes: name -> resolved probe expression, or None in
        # probe-resolution mode (resolving a probe's own
        # expression, where a probe reference is a nested probe
        # and refused). stripped_probes: name -> layer for
        # probes removed by layer filtering.
        self.probes = probes
        self.stripped_probes = stripped_probes or {}
        self.enabled_layers = enabled_layers
        self.context = context or "a property"

    def _probe_substitute(self, leaf):
        name = leaf.name
        if self.probes is None:
            raise SvaError(
                f"{self.context} references probe {name!r}: "
                "nested probes (a probe over another probe) are "
                "outside the v1 fragment")
        if name in self.probes:
            return copy.deepcopy(self.probes[name])
        if name in self.stripped_probes:
            layer = self.stripped_probes[name]
            raise CensusError(
                f"{self.context} references probe {name!r} "
                f"(layer {layer!r}), which is stripped in this "
                f"harvest: layer {layer!r} is not enabled "
                f"(enabled layers: "
                f"{sorted(self.enabled_layers or ())})")
        raise CensusError(
            f"{self.context} references probe {name!r}, which "
            "is not declared on any component of this model")

    def node(self, node, host_path):
        if isinstance(node, sva.LeafExpr):
            leaf = node.leaf
            if isinstance(leaf, sva.ResolvedLeaf):
                return node
            if isinstance(leaf, sva.ProbeLeaf):
                return self._probe_substitute(leaf)
            hp = host_path
            if isinstance(leaf, sva.Leaf):
                if isinstance(leaf.host, str):
                    hp = leaf.host
                elif leaf.host is not None and self.path_of is not None:
                    hp = self.path_of(leaf.host)
            key = resolve_leaf(leaf, hp, self.census, self.inputs)
            return sva.LeafExpr(sva.ResolvedLeaf(key))
        if isinstance(node, sva.Const):
            return node
        r = lambda n: self.node(n, host_path)  # noqa: E731
        if isinstance(node, sva.BinOp):
            return sva.BinOp(node.op, r(node.lhs), r(node.rhs))
        if isinstance(node, sva.UnOp):
            return sva.UnOp(node.op, r(node.arg))
        if isinstance(node, sva.BSeq):
            return sva.BSeq(r(node.expr))
        if isinstance(node, sva.Delay):
            return sva.Delay(r(node.inner), node.dmin, node.dmax)
        if isinstance(node, sva.Concat):
            return sva.Concat(r(node.lhs), r(node.rhs),
                              node.dmin, node.dmax)
        if isinstance(node, sva.Rep):
            return sva.Rep(r(node.inner), node.lo, node.hi)
        if isinstance(node, sva.GotoRep):
            return sva.GotoRep(r(node.inner), node.n)
        if isinstance(node, sva.NonConsecRep):
            return sva.NonConsecRep(r(node.inner), node.n)
        if isinstance(node, sva.SeqAnd):
            return sva.SeqAnd(r(node.lhs), r(node.rhs))
        if isinstance(node, sva.Intersect):
            return sva.Intersect(r(node.lhs), r(node.rhs))
        if isinstance(node, sva.Throughout):
            return sva.Throughout(r(node.expr), r(node.inner))
        if isinstance(node, sva.Within):
            return sva.Within(r(node.inner), r(node.outer))
        if isinstance(node, sva.BProp):
            return sva.BProp(r(node.expr))
        if isinstance(node, sva.SeqProp):
            return sva.SeqProp(r(node.seq))
        if isinstance(node, sva.Implies):
            return sva.Implies(r(node.ant), r(node.cons),
                               node.overlapped)
        if isinstance(node, sva.Always):
            return sva.Always(r(node.inner))
        if isinstance(node, sva.Eventually):
            return sva.Eventually(r(node.inner))
        if isinstance(node, sva.Until):
            return sva.Until(r(node.lhs), r(node.rhs), node.with_)
        if isinstance(node, sva.PropAnd):
            return sva.PropAnd(r(node.lhs), r(node.rhs))
        if isinstance(node, sva.PropOr):
            return sva.PropOr(r(node.lhs), r(node.rhs))
        if isinstance(node, sva.PropNot):
            return sva.PropNot(r(node.inner))
        raise SvaError(f"resolve: unknown node {type(node).__name__}")


def resolve_record(rec, host_path, census, inputs, path_of=None,
                   probes=None, stripped_probes=None,
                   enabled_layers=None):
    """A copy of rec with all leaves resolved/validated.
    probes / stripped_probes: the harvest's probe tables (see
    probe_tables); a prb() reference is substituted from
    probes, and one naming a stripped probe is a CensusError.
    probes=None (the default) means an empty table, so a prb()
    reference without a harvest behind it fails loudly."""
    rz = _Resolver(census, inputs, path_of,
                   probes={} if probes is None else probes,
                   stripped_probes=stripped_probes,
                   enabled_layers=enabled_layers,
                   context=f"property {rec.label!r}")
    out = sva.PropertyRecord.__new__(sva.PropertyRecord)
    out.kind = rec.kind
    out.label = rec.label
    out.host = rec.host
    out.contract = rec.contract
    out.prop = rz.node(rec.prop, host_path)
    out.disable = (rz.node(rec.disable, host_path)
                   if rec.disable is not None else None)
    return out


def resolve_records(records_with_paths, census, inputs=(), top=None,
                    probes=None, stripped_probes=None,
                    enabled_layers=None):
    """records_with_paths: [(record, host_path)]. Returns the
    resolved records, in order. When top is given, field leaves
    built from component objects resolve against their own
    component's path relative to top."""
    path_of = None
    if top is not None:
        def path_of(comp):
            return host_path_of(comp, top)
    return [resolve_record(rec, hp, census, inputs, path_of,
                           probes=probes,
                           stripped_probes=stripped_probes,
                           enabled_layers=enabled_layers)
            for rec, hp in records_with_paths]


def collect_probes(top):
    """All (probe_record, host_path) pairs registered anywhere
    in an elaborated component tree, in the same deterministic
    order as collect()."""
    comps = {id(top): top}
    for c in getattr(top._dsl, "all_components", set()):
        comps[id(c)] = c
    out = []
    for comp in sorted(comps.values(),
                       key=lambda c: c._dsl.full_name):
        hp = host_path_of(comp, top)
        for rec in getattr(comp._dsl, "sva_probes", None) or []:
            out.append((rec, hp))
    return out


def probe_tables(probe_pairs, census, inputs, top=None,
                 layers=None):
    """Resolve the harvested probes and split them by layer.
    probe_pairs: collect_probes() output. layers: the set of
    enabled layer names, or None for all layers enabled.
    Returns (enabled, stripped): enabled maps probe name ->
    resolved ProbeRecord (its expr resolved against the
    census, in the probe's own host context); stripped maps
    probe name -> layer for probes removed by the layer
    filter. A duplicate probe name anywhere in the model is
    an SvaError - prb() references are by name, so names are
    model-global."""
    path_of = None
    if top is not None:
        def path_of(comp):
            return host_path_of(comp, top)
    enabled, stripped = {}, {}
    for rec, hp in probe_pairs:
        if rec.name in enabled or rec.name in stripped:
            raise SvaError(
                f"duplicate probe name {rec.name!r}: probe "
                "names are model-global (prb() resolves by "
                "name)")
        if layers is not None and rec.layer not in layers:
            stripped[rec.name] = rec.layer
            continue
        rz = _Resolver(census, inputs, path_of,
                       context=f"probe {rec.name!r}")
        out = sva.ProbeRecord.__new__(sva.ProbeRecord)
        out.name = rec.name
        out.layer = rec.layer
        out.host = rec.host
        out.expr = rz.node(rec.expr, hp)
        enabled[rec.name] = out
    return enabled, stripped


def collect(top):
    """All (record, host_path) pairs registered anywhere in an
    elaborated component tree, in a deterministic order (top
    first, then subcomponents by path)."""
    comps = {id(top): top}
    for c in getattr(top._dsl, "all_components", set()):
        comps[id(c)] = c
    out = []
    for comp in sorted(comps.values(),
                       key=lambda c: c._dsl.full_name):
        hp = host_path_of(comp, top)
        for rec in getattr(comp._dsl, "sva_props", None) or []:
            out.append((rec, hp))
    return out


def instantiate(module_name, class_name, params, model_dir=None):
    """Build and elaborate a model in-process (the replay
    precedent): returns the elaborated, reset top component."""
    from pymtl3 import DefaultPassGroup

    if model_dir is not None:
        model_dir = os.path.expanduser(model_dir)
        if model_dir not in sys.path:
            sys.path.insert(0, model_dir)
    mod = importlib.import_module(module_name)
    cls = getattr(mod, class_name)
    dut = cls(**params)
    dut.apply(DefaultPassGroup())
    dut.sim_reset()
    return dut


def harvest(module_name, class_name, params, model_dir=None,
            census=None, inputs=()):
    """Instantiate a model, collect its registered properties,
    and (when a census is given) resolve/validate every leaf.
    Returns (top, records): the elaborated model and the
    resolved PropertyRecords. All probe layers are enabled;
    use harvest_all to strip layers or to get the probes."""
    top, records, _probes = harvest_all(
        module_name, class_name, params, model_dir,
        census=census, inputs=inputs)
    return top, records


def harvest_all(module_name, class_name, params, model_dir=None,
                census=None, inputs=(), layers=None):
    """harvest() plus the model's probes. Returns (top,
    records, probes): the elaborated model, the resolved
    PropertyRecords, and the resolved ProbeRecords whose
    layers are enabled (layers=None enables every layer).
    Probes in stripped layers are dropped from the list, and
    a property referencing one fails resolution with a
    CensusError naming the probe and its layer."""
    top = instantiate(module_name, class_name, params, model_dir)
    pairs = collect(top)
    if census is None:
        return top, [rec for rec, _ in pairs], []
    enabled, stripped = probe_tables(
        collect_probes(top), census, inputs, top=top,
        layers=layers)
    records = resolve_records(
        pairs, census, inputs, top=top,
        probes={n: p.expr for n, p in enabled.items()},
        stripped_probes=stripped,
        enabled_layers=(None if layers is None
                        else set(layers)))
    return top, records, list(enabled.values())
