"""uncompute — Python library for the reversible circuits of the uncompute tasks.

Build a circuit with :class:`Builder`, then call ``.emit()`` to write its op
stream for the evaluator. ``emit()`` writes to ``UNCOMPUTE_OPS_PATH`` when that
variable is set (the evaluator's FIFO), else to ``./ops.bin``.
The ``uncompute.ops`` docstring specifies the op-stream format.
"""

from .builder import Builder
from .eyes import (
    KmxCircuit,
    KmxOp,
    Occupancy,
    WriterCone,
    live_occupancy,
    parse_kmx,
    writer_cone,
)
from .ops import NO_OUT, NO_QUBIT, NO_REG, OpKind
from .sim import CleanlinessError, SimStats, Simulator

__all__ = [
    "NO_OUT",
    "NO_QUBIT",
    "NO_REG",
    "Builder",
    "CleanlinessError",
    "KmxCircuit",
    "KmxOp",
    "Occupancy",
    "OpKind",
    "SimStats",
    "Simulator",
    "WriterCone",
    "live_occupancy",
    "parse_kmx",
    "writer_cone",
]
