"""CFB probe 9: a callable field inside a bundle.

StorageManagerCL's cfg_entry_factory is the shape: a construct-time
callable the component wraps in a closure and calls to make fresh
entries. SMCfg carries it as a dataclass field with a lambda
default; SMCL calls it during construct and from a method.
"""
from dataclasses import dataclass
from typing import Callable

from pymtl3 import CalleeIfcCL, Component, update_ff


@dataclass(frozen=True)
class Entry:
    v: int = 0


@dataclass(frozen=True)
class SMCfg:
    depth: int = 8
    entry_factory: Callable = lambda: Entry()


class SMCL(Component):
    def construct(s, cfg=SMCfg()):
        s.cfg = cfg
        s._state_entries = [cfg.entry_factory() for _ in range(cfg.depth)]
        s._state_n = cfg.depth

        def _make_fresh():
            return cfg.entry_factory()

        s._make_fresh_entry = _make_fresh

        def _count_method():
            return s._state_n

        s.count = CalleeIfcCL(method=_count_method, rdy=lambda: True)

        @update_ff
        def _tick():
            if s.reset:
                s._state_n = s.cfg.depth
