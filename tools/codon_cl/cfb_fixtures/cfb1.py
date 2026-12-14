"""CFB probe 1: a dataclass-typed construct parameter at a leaf.

LeafCfg is a frozen dataclass with int fields and one tuple field
(the phys-regs-list analog). Two leaf shapes:
- BundleLeafCL: store-and-read-through (s.cfg = cfg; bodies read
  s.cfg.<field>).
- BundleLeafUnpackCL: unpack-at-construct (bundle fields copied to
  the s._cfg_* stored fields bodies read in the current model).
"""
from dataclasses import dataclass
from typing import Tuple

from pymtl3 import CalleeIfcCL, Component, update_ff


@dataclass(frozen=True)
class LeafCfg:
    depth: int = 8
    width: int = 4
    per_class: Tuple[int, int] = (16, 32)


class BundleLeafCL(Component):
    """Store-and-read-through leaf."""

    def construct(s, cfg=LeafCfg()):
        s.cfg = cfg
        # gentime sizing from a bundle field
        s._state_buf = [0] * cfg.depth
        s._state_total = 0

        def _push_method(v):
            s._state_total = (s._state_total + v) & ((1 << s.cfg.width) - 1)
            s._state_buf[0] = s._state_total

        s.push = CalleeIfcCL(method=_push_method, rdy=lambda: True)

        def _read_method():
            return (s._state_total, s.cfg.per_class[0])

        s.read = CalleeIfcCL(method=_read_method, rdy=lambda: True)

        @update_ff
        def _tick():
            if s.reset:
                s._state_total = 0


class BundleLeafUnpackCL(Component):
    """Unpack-at-construct leaf: bodies read s._cfg_* as today."""

    def construct(s, cfg=LeafCfg()):
        s._cfg_depth = cfg.depth
        s._cfg_width = cfg.width
        s._cfg_per_class = cfg.per_class
        s._state_buf = [0] * s._cfg_depth
        s._state_total = 0

        def _push_method(v):
            s._state_total = (s._state_total + v) & ((1 << s._cfg_width) - 1)
            s._state_buf[0] = s._state_total

        s.push = CalleeIfcCL(method=_push_method, rdy=lambda: True)

        def _read_method():
            return (s._state_total, s._cfg_per_class[0])

        s.read = CalleeIfcCL(method=_read_method, rdy=lambda: True)

        @update_ff
        def _tick():
            if s.reset:
                s._state_total = 0
