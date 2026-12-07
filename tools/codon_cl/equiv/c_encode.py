# c_encode.py - the restricted LLVM-IR subset encoder of
# EQUIV_PLAN.md (component C2), M1 slice. Parses the LLVM IR text of
# the C reference (as produced by clang/zig cc -O1 -emit-llvm -S) and
# symbolically executes one entry function over z3 values.
#
# Supported subset - anything else raises DialectError:
#   types: i64, i1, ptr (opaque)
#   instructions: add sub mul and or xor shl lshr ashr udiv sdiv urem
#     srem (wrapping machine semantics; division by a symbolic zero
#     follows LLVM/z3 bitvector convention and is the caller's
#     dialect problem - Q7 keeps divisors constant nonzero),
#     icmp (all predicates, unsigned/signed as written), select,
#     load, store, alloca, getelementptr (flat slot offsets), call
#     (direct, to a function defined in the same module), br
#     (conditional/unconditional), phi, ret, trunc/zext/sext between
#     i1/i64.
#   memory: a flat model - each pointer is (cell, slot); cells are
#     pointer arguments and allocas; slots are i64 words. This is
#     exactly the shape the restricted C dialect (EQUIV_PLAN s.4)
#     allows: single struct pointers, fixed offsets, no aliasing
#     arithmetic.
# Execution is path-splitting with a per-path block-visit bound
# (bounded unwinding, as ruled); exceeding it raises DialectError.

import re

import z3

import tir

MAX_BLOCK_VISITS = 128


class Ptr:
    """A pointer into the flat memory: a cell and a slot. The slot
    is a Python int for a constant offset, or a z3 BitVec(64) for a
    data-dependent offset (M3: the step-shaped reference indexes
    its state vector by computed indices). Loads through a symbolic
    slot mux over the cell's slots; stores update every slot
    conditionally. A symbolic-slot store is only sound on a cell
    whose full slot range is present in memory (a seeded state
    cell); the encoder raises otherwise."""
    __slots__ = ('cell', 'slot')

    def __init__(self, cell, slot=0):
        self.cell = cell
        self.slot = slot

    def __repr__(self):
        return f"Ptr({self.cell},{self.slot})"


class CPath:
    __slots__ = ('cond', 'parts', 'regs', 'mem', 'retval', 'visits')

    def __init__(self, cond, regs, mem, parts=()):
        self.cond = cond
        # the cond as a tuple of conjuncts (the seeded assumption,
        # then one branch test per fork): the incremental pruning
        # solver consumes this form
        self.parts = parts
        self.regs = regs
        self.mem = mem
        self.retval = None
        self.visits = 0

    def clone(self):
        p = CPath(self.cond, dict(self.regs),
                  {c: dict(slots) for c, slots in self.mem.items()},
                  self.parts)
        p.retval = self.retval
        p.visits = self.visits
        return p


class _PruneSolver:
    """Incremental feasibility for the encoder's branch pruning.

    Path conditions are conjunctions built one branch test at a
    time over a shared seeded assumption. Registering each
    distinct conjunct once behind an activation literal lets ONE
    solver answer every pruning check of an encode via
    check_assumptions, instead of a fresh solver re-asserting and
    re-preprocessing the whole conjunction per branch point (the
    profiled hotspot: ~12.7k fresh solves in a 3-cycle run)."""

    def __init__(self):
        self.solver = z3.Solver()
        self.vars = {}

    def _register(self, term):
        k = term.get_id()
        var = self.vars.get(k)
        if var is None:
            var = z3.Bool(f"prune_{len(self.vars)}")
            self.solver.add(z3.Implies(var, term))
            self.vars[k] = var
        return var

    def infeasible(self, parts):
        if parts and z3.is_false(z3.simplify(parts[-1])):
            return True
        assumps = [self._register(t) for t in parts]
        return self.solver.check(assumps) == z3.unsat


class Function:
    def __init__(self, name, args, blocks):
        self.name = name
        self.args = args          # list of (type, token)
        self.blocks = blocks      # label -> [instruction tuples]
        self.entry = blocks[0][0] if blocks else None


_META = re.compile(r',\s*![\w.]+\s+!\d+')
_DBG = re.compile(r'^\s*#dbg_')


def _strip_meta(line):
    prev = None
    while prev != line:
        prev = line
        line = _META.sub('', line)
    return line.strip()


def _split_operands(s):
    parts, depth, cur = [], 0, ''
    for ch in s:
        if ch in '([{':
            depth += 1
        elif ch in ')]}':
            depth -= 1
        if ch == ',' and depth == 0:
            parts.append(cur.strip())
            cur = ''
        else:
            cur += ch
    if cur.strip():
        parts.append(cur.strip())
    return parts


def _parse_value(tok):
    tok = tok.strip()
    # strip type prefixes like 'i64 ', 'ptr ', 'i1 ' and attributes
    m = re.match(r'^(i\d+|ptr)\s+(.*)$', tok)
    if m:
        tok = m.group(2).strip()
    attr = re.compile(
        r'^(noundef|nonnull|nocapture|writeonly|readonly|noalias'
        r'|inreg|zeroext|signext|immarg|returned|align\s+\d+'
        r'|dereferenceable(?:_or_null)?\(\d+\))\s+')
    while True:
        m = attr.match(tok)
        if not m:
            return tok
        tok = tok[m.end():].strip()
    return tok


def parse_module(text):
    funcs = {}
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r'\s*define\b.*?@([A-Za-z_.$][\w.$-]*)\s*\((.*)\)[^{]*\{', line)
        if not m:
            i += 1
            continue
        name, argstr = m.group(1), m.group(2)
        args = []
        if argstr.strip():
            for a in _split_operands(argstr):
                am = re.match(r'^(i\d+|ptr)\b.*?(%[\w.$-]+|\%\d+)\s*$', a.strip())
                if am:
                    args.append((am.group(1), am.group(2)))
                else:
                    raise tir.DialectError(f"function {name}: unparsable argument {a!r}")
        blocks = []
        cur_label, cur = 'entry', []
        blocks.append((cur_label, cur))
        i += 1
        while i < len(lines) and lines[i].strip() != '}':
            raw = lines[i]
            i += 1
            if _DBG.match(raw):
                continue
            s = _strip_meta(raw)
            if not s:
                continue
            lm = re.match(r'^([\w.$-]+):', s)
            if lm:
                cur_label, cur = lm.group(1), []
                blocks.append((cur_label, cur))
                continue
            if s.startswith('switch ') and not s.endswith(']'):
                # a switch terminator spans several lines; join
                # it into one instruction string
                while i < len(lines) and not s.endswith(']'):
                    s += ' ' + _strip_meta(lines[i])
                    i += 1
            cur.append(s)
        funcs[name] = Function(name, args, blocks)
        i += 1
    return funcs


_BINOP_IR = {'add', 'sub', 'mul', 'and', 'or', 'xor', 'shl', 'lshr',
             'ashr', 'udiv', 'sdiv', 'urem', 'srem'}


class Encoder:
    def __init__(self, funcs):
        self.funcs = funcs
        self._cell_counter = 0
        self.cell_extent = {}   # cell -> number of slots (seeded cells)

    def _new_cell(self):
        self._cell_counter += 1
        return f"cell{self._cell_counter}"

    @staticmethod
    def _concrete_slot(slot):
        """The Python int a slot denotes if constant, else None."""
        if isinstance(slot, int):
            return slot
        if z3.is_bv_value(slot):
            return slot.as_long()
        return None

    @staticmethod
    def _slot_add(slot, delta):
        cs, cd = Encoder._concrete_slot(slot), Encoder._concrete_slot(delta)
        if cs is not None and cd is not None:
            return cs + cd
        sbv = slot if not isinstance(slot, int) else z3.BitVecVal(slot, 64)
        dbv = delta if not isinstance(delta, int) else z3.BitVecVal(delta, 64)
        return sbv + dbv

    def _val(self, path, tok):
        tok = _parse_value(tok)
        if tok.startswith('%'):
            if tok not in path.regs:
                raise tir.DialectError(f"use of undefined register {tok}")
            return path.regs[tok]
        if tok in ('true',):
            return z3.BoolVal(True)
        if tok in ('false',):
            return z3.BoolVal(False)
        if tok in ('poison', 'undef', 'null'):
            raise tir.DialectError(f"value {tok} outside the encoder subset")
        try:
            return z3.BitVecVal(int(tok) & ((1 << 64) - 1), 64)
        except ValueError:
            raise tir.DialectError(f"unparsable operand {tok!r}")

    def encode_entry(self, name, args, init_mem=None, init_cond=None):
        """args: z3 values for scalar params; for pointer params pass
        Ptr objects (their cells are created in the initial memory).
        init_mem: {cell: {slot: value}} seeding for pointer cells -
        the stateful step-function shape (M3): the caller carries a
        state cell's contents from one encoded call to the next.
        init_cond: an assumption formula seeded as the path
        condition (M3: the schema's legality constraints, e.g. a
        write index in range - a symbolic-slot store pollutes the
        state slots it cannot touch with If-chains, and only the
        legality assumption lets later branch pruning see through
        them).
        Returns a list of CPath with .retval and .mem set."""
        fn = self.funcs[name]
        mem = {}
        regs = {}
        for (ty, tok), a in zip(fn.args, args):
            regs[tok] = a
            if isinstance(a, Ptr):
                mem.setdefault(a.cell, {})
        for cell, slots in (init_mem or {}).items():
            mem.setdefault(cell, {}).update(slots)
            if slots:
                self.cell_extent[cell] = max(slots) + 1
        cond0 = init_cond if isinstance(init_cond, z3.BoolRef) \
            else z3.BoolVal(True)
        self._prune = _PruneSolver()
        parts0 = (cond0,) if isinstance(init_cond, z3.BoolRef) else ()
        p = CPath(cond0, regs, mem, parts0)
        return self._exec_function(fn, p, name)

    def _exec_function(self, fn, path, fname):
        # worklist of (label, path, prev_label)
        work = [(fn.entry, path, None)]
        done = []
        while work:
            label, p, prev = work.pop()
            p.visits += 1
            if p.visits > MAX_BLOCK_VISITS:
                raise tir.DialectError(
                    f"{fname}: block-visit bound {MAX_BLOCK_VISITS} exceeded "
                    "(loop outside the bounded dialect?)")
            instrs = dict(fn.blocks)[label]
            # Phi nodes at the head of a block are evaluated in
            # parallel: every incoming value is read from the
            # predecessor's register state before any phi
            # destination is written. (Clang's canonical loop form
            # pairs a k phi with a k+1 phi whose incoming value is
            # the k phi itself; sequential evaluation reads the
            # already-updated register and skips an iteration.)
            updates = {}
            nphi = 0
            for ins in instrs:
                pm = re.match(r'^(%\S+)\s*=\s*phi\s', ins)
                if not pm:
                    break
                entries = re.findall(r'\[\s*([^,]+),\s*%([\w.$-]+)\s*\]',
                                     ins)
                for valtok, lab in entries:
                    if lab == prev:
                        updates[pm.group(1)] = self._val(p, valtok)
                        break
                else:
                    raise tir.DialectError(
                        f"phi with no entry from {prev}: {ins!r}")
                nphi += 1
            p.regs.update(updates)
            jumped = False
            for ins in instrs[nphi:]:
                if self._is_terminator(ins):
                    nxt = self._exec_terminator(fn, ins, p, label)
                    for nl, np_ in nxt:
                        if nl is None:
                            done.append(np_)
                        else:
                            work.append((nl, np_, label))
                    jumped = True
                    break
                self._exec_instr(fn, ins, p, prev)
            if not jumped:
                raise tir.DialectError(f"{fname}: block {label} falls through")
        return done

    @staticmethod
    def _is_terminator(ins):
        return ins.startswith('br ') or ins.startswith('ret ') \
            or ins == 'ret void' or ins.startswith('switch ')

    def _exec_terminator(self, fn, ins, p, label):
        if ins.startswith('ret'):
            parts = ins[3:].strip()
            if parts and parts != 'void':
                p.retval = self._val(p, parts)
            return [(None, p)]
        m = re.match(r'^br\s+i1\s+(\S+),\s*label\s+%([\w.$-]+),\s*label\s+%([\w.$-]+)$', ins)
        if m:
            cond = self._val(p, m.group(1))
            out = []
            for c, lab in ((cond, m.group(2)), (z3.Not(cond), m.group(3))):
                nc = z3.And(p.cond, c)
                if self._prune.infeasible(p.parts + (c,)):
                    continue
                q = p.clone()
                q.cond = nc
                q.parts = p.parts + (c,)
                out.append((lab, q))
            return out
        m = re.match(r'^br\s+label\s+%([\w.$-]+)$', ins)
        if m:
            return [(m.group(1), p)]
        m = re.match(r'^switch\s+i\d+\s+(\S+),\s*label\s+%([\w.$-]+)'
                     r'\s*\[(.*)\]$', ins)
        if m:
            val = self._val(p, m.group(1))
            cases = re.findall(r'i\d+\s+(-?\d+),\s*label\s+%([\w.$-]+)',
                               m.group(3))
            out = []
            seen = None
            for vtok, lab in cases:
                c = (val == z3.BitVecVal(int(vtok) & ((1 << 64) - 1), 64))
                seen = c if seen is None else z3.Or(seen, c)
                nc = z3.And(p.cond, c)
                if self._prune.infeasible(p.parts + (c,)):
                    continue
                q = p.clone()
                q.cond = nc
                q.parts = p.parts + (c,)
                out.append((lab, q))
            dc = z3.Not(seen) if seen is not None else z3.BoolVal(True)
            nc = z3.And(p.cond, dc)
            if not self._prune.infeasible(p.parts + (dc,)):
                q = p.clone()
                q.cond = nc
                q.parts = p.parts + (dc,)
                out.append((m.group(2), q))
            return out
        raise tir.DialectError(f"terminator outside subset: {ins!r}")

    def _exec_instr(self, fn, ins, p, prev_label):
        if ins.startswith('tail call '):
            ins = ins[len('tail '):]
        m = re.match(r'^(%\S+)\s*=\s*(.*)$', ins)
        if ins.startswith('store '):
            ops = [o for o in _split_operands(ins[len('store '):])
                   if not o.startswith('align')]
            if len(ops) != 2:
                raise tir.DialectError(f"store outside subset: {ins!r}")
            v = self._val(p, ops[0])
            ptr = self._val(p, ops[1])
            if not isinstance(ptr, Ptr):
                raise tir.DialectError(f"store through non-pointer: {ins!r}")
            slot = self._concrete_slot(ptr.slot)
            if slot is not None:
                p.mem.setdefault(ptr.cell, {})[slot] = v
                return
            extent = self.cell_extent.get(ptr.cell)
            slots = p.mem.get(ptr.cell, {})
            if extent is None or set(slots) != set(range(extent)):
                raise tir.DialectError(
                    f"store through a symbolic slot into cell "
                    f"{ptr.cell!r} whose full slot range is not in "
                    f"memory: {ins!r}")
            for k in range(extent):
                slots[k] = z3.If(ptr.slot == k, v, slots[k])
            return
        if not m:
            if ins.startswith('call '):
                self._exec_call(fn, ins, p, None)
                return
            raise tir.DialectError(f"instruction outside subset: {ins!r}")
        dst, rhs = m.group(1), m.group(2)
        if rhs.startswith('tail call '):
            rhs = rhs[len('tail '):]

        if rhs.startswith('alloca '):
            p.regs[dst] = Ptr(self._new_cell())
            return
        if rhs.startswith('load '):
            ops = [o for o in _split_operands(rhs[len('load '):])
                   if not o.startswith('align')]
            ptr = self._val(p, ops[1])
            if not isinstance(ptr, Ptr):
                raise tir.DialectError(f"load through non-pointer: {ins!r}")
            slots = p.mem.get(ptr.cell, {})
            slot = self._concrete_slot(ptr.slot)
            if slot is not None:
                if slot not in slots:
                    raise tir.DialectError(f"load of unwritten slot: {ins!r}")
                p.regs[dst] = slots[slot]
                return
            if not slots:
                raise tir.DialectError(f"load from empty cell: {ins!r}")
            keys = sorted(slots)
            res = slots[keys[-1]]
            for k in keys[-2::-1]:
                res = z3.If(ptr.slot == k, slots[k], res)
            p.regs[dst] = res
            return
        if rhs.startswith('getelementptr '):
            ops = _split_operands(rhs[len('getelementptr '):])
            # ops[0] is the pointee type (possibly preceded by
            # 'inbounds nuw' flags); ops[1] the base pointer; the
            # remaining are indices.
            base = self._val(p, ops[1])
            if not isinstance(base, Ptr):
                raise tir.DialectError(f"gep on non-pointer: {ins!r}")
            ptype = ops[0].split()[-1]
            idxs = [self._val(p, o) for o in ops[2:]]
            if ptype in ('i8', 'i64') and len(idxs) == 1:
                # Scalar-typed GEP: the index steps over elements
                # (i64) or bytes (i8; clang emits byte GEPs with
                # constant offsets, and symbolic element GEPs).
                delta = idxs[0]
                if ptype == 'i8':
                    cd = self._concrete_slot(delta)
                    if cd is not None:
                        if cd % 8 != 0:
                            raise tir.DialectError(
                                f"unaligned byte gep: {ins!r}")
                        delta = cd // 8
                    else:
                        delta = z3.UDiv(delta, 8)
                slot = self._slot_add(base.slot, delta)
            else:
                # Aggregate GEP (the M1/M2 shape): flat model - the
                # last index is the slot (struct field), a leading
                # zero index is ignored; indices must be constant.
                cs = [self._concrete_slot(v) for v in idxs]
                if any(c is None for c in cs):
                    raise tir.DialectError(
                        f"gep with symbolic index outside subset: {ins!r}")
                if not isinstance(base.slot, int):
                    raise tir.DialectError(
                        f"aggregate gep on a symbolic-slot pointer: {ins!r}")
                slot = base.slot + (cs[-1] if cs else 0)
            p.regs[dst] = Ptr(base.cell, slot)
            return
        if rhs.startswith('call '):
            self._exec_call(fn, rhs, p, dst)
            return
        if rhs.startswith('phi '):
            # Block-head phis are consumed by the parallel phi
            # evaluation in _exec_function; a phi reaching this
            # point is not at a block head.
            raise tir.DialectError(f"phi not at block head: {ins!r}")
        if rhs.startswith('select '):
            ops = _split_operands(rhs[len('select '):])
            c = self._val(p, ops[0])
            a = self._val(p, ops[1])
            b = self._val(p, ops[2])
            p.regs[dst] = z3.If(c, a, b)
            return
        if rhs.startswith('icmp '):
            # newer clang annotates some comparisons `icmp
            # samesign ugt ...`: a hint about the operands, the
            # comparison itself is unchanged
            mm = re.match(r'^icmp\s+(?:samesign\s+)?(\w+)\s+i\d+\s+(.+)$',
                          rhs)
            if not mm:
                raise tir.DialectError(f"icmp outside subset: {ins!r}")
            pred, ops = mm.group(1), _split_operands(mm.group(2))
            l, r = self._val(p, ops[0]), self._val(p, ops[1])
            p.regs[dst] = {
                'eq': l == r, 'ne': l != r,
                'ugt': z3.UGT(l, r), 'uge': z3.UGE(l, r),
                'ult': z3.ULT(l, r), 'ule': z3.ULE(l, r),
                'sgt': l > r, 'sge': l >= r, 'slt': l < r, 'sle': l <= r,
            }[pred]
            return
        mm = re.match(r'^(trunc|zext|sext)\s+i\d+\s+(\S+)\s+to\s+i(\d+)$', rhs)
        if mm:
            v = self._val(p, mm.group(2))
            if mm.group(1) == 'trunc':
                if mm.group(3) != '1':
                    raise tir.DialectError(
                        f"trunc to i{mm.group(3)} outside the encoder "
                        f"subset (only i64 -> i1 is modeled): {ins!r}")
                p.regs[dst] = z3.If(v == 0, z3.BoolVal(False), z3.BoolVal(True)) \
                    if z3.is_bv(v) else v
            else:
                if z3.is_bool(v):
                    if mm.group(3) != '64':
                        raise tir.DialectError(
                            f"i1 extension to i{mm.group(3)} outside "
                            f"the encoder subset: {ins!r}")
                    # zext i1: true -> 1. sext i1: true -> -1
                    # (all ones) - the two differ, and clang emits
                    # sext when a 0/1 int is subtracted (a gated
                    # decrement compiles to count + sext(live))
                    p.regs[dst] = z3.If(
                        v,
                        z3.BitVecVal((1 << 64) - 1, 64)
                        if mm.group(1) == 'sext'
                        else z3.BitVecVal(1, 64),
                        z3.BitVecVal(0, 64))
                else:
                    p.regs[dst] = v
            return
        mm = re.match(r'^(\w+)(?:\s+(?:nsw|nuw|exact))*\s+i\d+\s+(.+)$', rhs)
        if mm and mm.group(1) in _BINOP_IR:
            op, ops = mm.group(1), _split_operands(mm.group(2))
            l, r = self._val(p, ops[0]), self._val(p, ops[1])
            if z3.is_bool(l) and z3.is_bool(r):
                # i1 logic: clang narrows a conjunction of two
                # comparisons to `and i1` when the result only
                # feeds a condition. Only and/or/xor are defined
                # on i1 in this subset.
                if op == 'and':
                    p.regs[dst] = z3.And(l, r)
                elif op == 'or':
                    p.regs[dst] = z3.Or(l, r)
                elif op == 'xor':
                    p.regs[dst] = z3.Xor(l, r)
                else:
                    raise tir.DialectError(
                        f"i1 {op} outside the encoder subset: {ins!r}")
                return
            # lazy dispatch: computing every operation eagerly
            # (the old dict literal) crashes on operand kinds an
            # operation does not support
            p.regs[dst] = {
                'add': lambda: l + r, 'sub': lambda: l - r,
                'mul': lambda: l * r,
                'and': lambda: l & r, 'or': lambda: l | r,
                'xor': lambda: l ^ r,
                'shl': lambda: l << r, 'lshr': lambda: z3.LShR(l, r),
                'ashr': lambda: l >> r,
                'udiv': lambda: z3.UDiv(l, r), 'sdiv': lambda: l / r,
                'urem': lambda: z3.URem(l, r), 'srem': lambda: z3.SRem(l, r),
            }[op]()
            return
        raise tir.DialectError(f"instruction outside subset: {ins!r}")

    def _exec_call(self, fn, rhs, p, dst):
        m = re.match(r'^call\s+(?:\w+\s+)*?i\d+\s+@([\w.$-]+)\s*\((.*)\)$', rhs) or \
            re.match(r'^call\s+(?:\w+\s+)*?ptr\s+@([\w.$-]+)\s*\((.*)\)$', rhs) or \
            re.match(r'^call\s+.*?@([\w.$-]+)\s*\((.*)\)$', rhs)
        if not m:
            raise tir.DialectError(f"call outside subset: {rhs!r}")
        callee_name, argstr = m.group(1), m.group(2)
        if callee_name == 'llvm.assume':
            # A compiler hint, not a computation: dropping it only
            # weakens what the encoder may assume, never the result.
            return
        if callee_name.startswith('llvm.memmove'):
            self._exec_memmove(argstr, p, rhs)
            return
        if callee_name.startswith('llvm.memset'):
            self._exec_memset(argstr, p, rhs)
            return
        if callee_name.startswith('llvm.'):
            raise tir.DialectError(f"intrinsic call outside subset: {callee_name}")
        callee = self.funcs[callee_name]
        argvals = [self._val(p, a) for a in _split_operands(argstr)] if argstr.strip() else []
        sub = CPath(p.cond, {}, p.mem, p.parts)
        for (ty, tok), a in zip(callee.args, argvals):
            sub.regs[tok] = a
        results = self._exec_function(callee, sub, callee_name)
        if len(results) != 1:
            raise tir.DialectError(
                f"call to {callee_name} produced {len(results)} paths; "
                "multi-path callees are outside the M1 encoder subset")
        p.mem = results[0].mem
        if dst is not None:
            p.regs[dst] = results[0].retval


    def _exec_memset(self, argstr, p, rhs):
        """llvm.memset(dst, byte_val, byte_len, volatile): fill
        a slot-aligned range of one cell with the byte pattern
        repeated across each i64 slot. Subset: concrete base
        slot, concrete byte value, concrete byte length a
        multiple of 8 (the compiler's zeroing idiom for i64
        arrays, e.g. clearing an observation window)."""
        args = [self._val(p, a) for a in _split_operands(argstr)] \
            if argstr.strip() else []
        if len(args) < 3:
            raise tir.DialectError(f"memset outside subset: {rhs!r}")
        dst, val, length = args[0], args[1], args[2]
        if not isinstance(dst, Ptr):
            raise tir.DialectError(f"memset outside subset: {rhs!r}")
        dslot = self._concrete_slot(dst.slot)
        nbytes = self._concrete_slot(length)
        bval = self._concrete_slot(val)
        if dslot is None or nbytes is None or bval is None:
            raise tir.DialectError(
                f"memset with a symbolic base, value or length "
                f"outside subset: {rhs!r}")
        if nbytes % 8 != 0:
            raise tir.DialectError(f"unaligned memset: {rhs!r}")
        slot_val = (bval & 0xFF) * 0x0101010101010101
        cell = p.mem.setdefault(dst.cell, {})
        for k in range(nbytes // 8):
            cell[dslot + k] = z3.BitVecVal(slot_val, 64)

    def _exec_memmove(self, argstr, p, rhs):
        """llvm.memmove(dst, src, byte_len, volatile): copy as if
        through a temporary buffer (all reads see pre-copy values).
        Subset: dst/src in one cell at concrete base slots. A
        concrete byte length unrolls directly; a symbolic length
        (a state-derived element count in the step-shaped
        reference) becomes a per-slot conditional update over the
        cell's seeded extent."""
        args = [self._val(p, a) for a in _split_operands(argstr)] \
            if argstr.strip() else []
        if len(args) < 3:
            raise tir.DialectError(f"memmove outside subset: {rhs!r}")
        dst, src, length = args[0], args[1], args[2]
        if not isinstance(dst, Ptr) or not isinstance(src, Ptr) \
                or dst.cell != src.cell:
            raise tir.DialectError(f"memmove across cells: {rhs!r}")
        dslot = self._concrete_slot(dst.slot)
        sslot = self._concrete_slot(src.slot)
        if dslot is None or sslot is None:
            raise tir.DialectError(
                f"memmove with a symbolic base slot outside subset: {rhs!r}")
        cell = p.mem.setdefault(dst.cell, {})
        snap = dict(cell)
        nbytes = self._concrete_slot(length)
        if nbytes is not None:
            if nbytes % 8 != 0:
                raise tir.DialectError(f"unaligned memmove: {rhs!r}")
            for k in range(nbytes // 8):
                if sslot + k not in snap:
                    raise tir.DialectError(
                        f"memmove reads an unwritten slot: {rhs!r}")
                cell[dslot + k] = snap[sslot + k]
            return
        extent = self.cell_extent.get(dst.cell)
        if extent is None:
            raise tir.DialectError(
                f"memmove with symbolic length into an unseeded "
                f"cell: {rhs!r}")
        ebv = z3.UDiv(length, 8)
        for k in range(extent):
            if dslot + k >= extent or sslot + k >= extent:
                break
            if sslot + k not in snap or dslot + k not in snap:
                raise tir.DialectError(
                    f"memmove over an unwritten slot: {rhs!r}")
            cell[dslot + k] = z3.If(z3.ULT(z3.BitVecVal(k, 64), ebv),
                                    snap[sslot + k], snap[dslot + k])


def _infeasible(cond):
    """Branch pruning: simplify is the fast path; when it cannot
    decide, ask the solver. The stronger check matters once a path
    condition carries legality assumptions that see through
    If-chain state values (M3's symbolic-slot stores)."""
    if z3.is_false(z3.simplify(cond)):
        return True
    s = z3.Solver()
    s.add(cond)
    return s.check() == z3.unsat


def encode_file(ll_path, entry, args, init_mem=None, init_cond=None):
    with open(ll_path) as f:
        funcs = parse_module(f.read())
    enc = Encoder(funcs)
    return enc.encode_entry(entry, args, init_mem, init_cond)
