"""Post-init negative fixture model (PI arm): the
InitVar form.

Bad1Req.__post_init__ takes the InitVar `seed` as an
argument. The arm wires only the zero-argument call,
so generation must REFUSE with a post-init wiring
ERROR - never wire a guessed call, never skip the
wiring silently (the unwired form is a
half-constructed object in compiled land).
"""
from dataclasses import dataclass, InitVar

from pymtl3 import CalleeIfcCL, Component


@dataclass
class Bad1Req:
    seed: InitVar[int]
    y: int = 0
    total: int = 0

    def __post_init__(self, seed):
        self.total = self.y + seed


class Bad1CL(Component):
    def construct(s):
        def _make():
            r = Bad1Req(seed=1, y=2)
            return r.total

        s.make = CalleeIfcCL(method=_make, rdy=lambda: True)
