# fixture_duo_cl.py - the two-class fixture for the FTQ dialect
# extension (pricing Part 1: R1 records, R2 record fields, C1
# multi-class collection, C2 subcomponent paths).
#
# It exercises, in the smallest model that still elaborates and
# translates cleanly:
#   - a record-typed interface argument (submit(req: DuoReq))
#   - a record-typed field (root _pending_req: Optional[DuoReq])
#   - record construction from a request's leaves (_make_entry)
#   - a record method called on a local (DuoEntry.span)
#   - a subcomponent holding List[Optional[DuoEntry]] state
#   - subcomponent method calls from root bodies (store.get/put)
#   - a direct subcomponent field read (store._state_data[i].note)
#
# The differential gate is test_fixture_duo.py.

from dataclasses import dataclass
from typing import Optional

from pymtl3 import CalleeIfcCL, Component, update_ff, update_once


@dataclass
class DuoReq:
    lo: int = 0
    hi: int = 0


@dataclass
class DuoEntry:
    lo: int = 0
    hi: int = 0
    valid: bool = False
    note: Optional[int] = None

    def span(self):
        return self.hi - self.lo


class DuoStoreCL(Component):
    """A tiny slot store of DuoEntry records (the subcomponent)."""

    def construct(s, cfg_depth=4, cfg_entry_factory=None):
        if cfg_entry_factory is None:
            cfg_entry_factory = lambda: DuoEntry()
        s._cfg_depth = cfg_depth

        def _make_fresh_entry():
            return cfg_entry_factory()

        s._make_fresh_entry = _make_fresh_entry

        s._state_data = [_make_fresh_entry()] * cfg_depth
        s._pending_idx = 0
        s._pending_entry = None
        s._pending_valid = False

        def _put_method(idx, entry):
            s._pending_idx = idx
            s._pending_entry = entry
            s._pending_valid = True

        def _put_rdy():
            return not s._pending_valid

        s.put = CalleeIfcCL(method=_put_method, rdy=_put_rdy)

        def _get_method(idx):
            return s._state_data[idx]

        s.get = CalleeIfcCL(method=_get_method, rdy=lambda: True)

        def _count_method():
            n = 0
            for i in range(s._cfg_depth):
                if s._state_data[i].valid:
                    n += 1
            return n

        s.count = CalleeIfcCL(method=_count_method, rdy=lambda: True)

        @update_ff
        def up_store():
            if s.reset:
                s._state_data = [s._make_fresh_entry()] * s._cfg_depth
                s._pending_valid = False
            else:
                if s._pending_valid:
                    s._state_data[s._pending_idx] = s._pending_entry
                s._pending_valid = False


class DuoRootCL(Component):
    """Root: accepts DuoReq records, stores them as DuoEntry
    records in the subcomponent, one per cycle."""

    def construct(s, cfg_depth=4):
        s._cfg_depth = cfg_depth
        s.store = DuoStoreCL(cfg_depth=cfg_depth)

        s._pending_req = None
        s._state_accepted = 0
        s._next_accepted = 0

        def _submit_method(req):
            s._pending_req = req
            return True

        def _submit_rdy():
            return s._pending_req is None

        s.submit = CalleeIfcCL(method=_submit_method, rdy=_submit_rdy)

        def _head_span_method():
            e = s.store.get(0)
            if e is None:
                return -1
            return e.span()

        s.head_span = CalleeIfcCL(method=_head_span_method,
                                  rdy=lambda: True)

        def _head_note_method():
            e = s.store._state_data[0]
            if e is None:
                return None
            return e.note

        s.head_note = CalleeIfcCL(method=_head_note_method,
                                  rdy=lambda: True)

        def _count_method():
            return s.store.count()

        s.count = CalleeIfcCL(method=_count_method, rdy=lambda: True)

        def _make_entry(req):
            return DuoEntry(lo=req.lo, hi=req.hi, valid=True,
                            note=req.hi - req.lo)

        s._make_entry = _make_entry

        @update_once
        def up_process():
            if s._pending_req is not None:
                entry = s._make_entry(s._pending_req)
                s.store.put(s._state_accepted % s._cfg_depth, entry)
                s._next_accepted = s._state_accepted + 1
                s._pending_req = None

        @update_ff
        def up_root():
            if s.reset:
                s._state_accepted = 0
                s._next_accepted = 0
            else:
                s._state_accepted = s._next_accepted
