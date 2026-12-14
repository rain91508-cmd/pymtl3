"""CFB probe 4: the default discipline — list-valued cfg fields.

ListCfg is a non-frozen dataclass with a list field (the shape
today's list-valued cfg params would take if carried verbatim).
ListLeafIndexCL only indexes the list; ListLeafMutCL appends to it
during construct (the mutator shape the census must disposition).
"""
from dataclasses import dataclass, field

from pymtl3 import CalleeIfcCL, Component, update_ff


@dataclass
class ListCfg:
    depth: int = 8
    sizes: list = field(default_factory=lambda: [16, 32])


class ListLeafIndexCL(Component):
    def construct(s, cfg=ListCfg()):
        s.cfg = cfg
        s._state_buf = [0] * cfg.depth
        s._state_total = 0

        def _read_method():
            return s.cfg.sizes[0] + s.cfg.sizes[1]

        s.read = CalleeIfcCL(method=_read_method, rdy=lambda: True)

        @update_ff
        def _tick():
            if s.reset:
                s._state_total = 0


class ListLeafMutCL(Component):
    def construct(s, cfg=ListCfg()):
        s.cfg = cfg
        cfg.sizes.append(64)
        s._state_total = 0

        def _read_method():
            return len(s.cfg.sizes)

        s.read = CalleeIfcCL(method=_read_method, rdy=lambda: True)

        @update_ff
        def _tick():
            if s.reset:
                s._state_total = 0
