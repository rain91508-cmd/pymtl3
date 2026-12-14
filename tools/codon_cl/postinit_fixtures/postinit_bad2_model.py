"""Post-init negative fixture model (PI arm): a
model-written __init__ on a dataclass that defines
__post_init__.

The wiring belongs to the translator-synthesized
__init__ only. A class that writes its own __init__
and also defines __post_init__ is outside the arm,
so generation must REFUSE with a post-init wiring
ERROR - never wire the call into a __init__ the
mirror did not synthesize, never skip silently.
"""
from dataclasses import dataclass

from pymtl3 import CalleeIfcCL, Component


@dataclass
class Bad2Req:
    y: int = 0

    def __init__(self, y=0):
        self.y = y

    def __post_init__(self):
        self.y += 1


class Bad2CL(Component):
    def construct(s):
        def _make():
            r = Bad2Req(y=1)
            return r.y

        s.make = CalleeIfcCL(method=_make, rdy=lambda: True)
