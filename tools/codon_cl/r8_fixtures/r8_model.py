"""R-8 fixture model: the smallest tree exercising the
R-8a mechanisms end to end.

- RootCL.ext_req: an unwired caller port (Req -> Resp)
  called from a callee method - the host-callback target.
- RootCL.go: a callee port whose method calls ext_req and
  returns a function of the response - the re-entrancy
  vehicle: the host callback fires DURING go, and the
  callback re-enters the engine through the backdoor
  exports before returning.
- LeafCL._state_table: List[Dict[int, int]] - the backdoor
  key-form target (manifest entry, indexed dict).
- LeafCL._state_hist: List[int] - the backdoor address
  form target (array of scalars).
- RootCL._state_ticks: int - the backdoor address form
  target (scalar).
"""
from dataclasses import dataclass
from typing import Dict, List

from pymtl3 import CalleeIfcCL, CallerIfcCL, Component, update_ff


@dataclass
class Req:
    addr: int = 0
    size: int = 0


@dataclass
class Resp:
    data: int = 0
    ok: bool = False


class LeafCL(Component):
    def construct(s):
        # The CSRFileCL idiom: an annotated const-func factory
        # so the translator can type the dict storage.
        def _make_table() -> List[Dict[int, int]]:
            return [dict(), dict()]

        s._state_table = _make_table()
        s._state_hist = [0, 0, 0, 0]

        def _put_method(idx, k, v):
            s._state_table[idx][k] = v
            s._state_hist[idx] = v

        s.put = CalleeIfcCL(method=_put_method, rdy=lambda: True)

        def _read_method(idx, k):
            return s._state_table[idx].get(k, -1)

        s.read = CalleeIfcCL(method=_read_method, rdy=lambda: True)


class RootCL(Component):
    def construct(s):
        s.leaf = LeafCL()
        # Type= declares the return type (the FetchCL
        # CallerIfcCL(Type=FetchToICacheReq) idiom).
        s.ext_req = CallerIfcCL(Type=Resp)
        s._state_ticks = 0

        def _go_method(v):
            r = s.ext_req(Req(addr=v, size=4))
            return r.data + (1000 if r.ok else 0)

        s.go = CalleeIfcCL(method=_go_method, rdy=lambda: True)

        def _put_fwd(idx, k, v):
            s.leaf.put(idx, k, v)

        s.put = CalleeIfcCL(method=_put_fwd, rdy=lambda: True)

        def _read_fwd(idx, k):
            return s.leaf.read(idx, k)

        s.read = CalleeIfcCL(method=_read_fwd, rdy=lambda: True)

        @update_ff
        def _tick():
            if s.reset:
                s._state_ticks = 0
            else:
                s._state_ticks += 1
