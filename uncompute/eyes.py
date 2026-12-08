"""Read a packaged kickmix text circuit and name one wire's writer cone.

The Builder tape and ``bennett.Tape.reverse`` replay circuits this package
recorded. A ``.kmx`` file is a different surface: one statement per line,
``CSWAP`` kept as one statement, and ``if bN`` / ``PUSH_CONDITION`` left as
classical conditions. Expanding ``CSWAP`` the way ``Builder.cswap`` does
would change the line numbers of the file.

``HMR`` measures in the X basis, stores a fresh random bit, and resets the
qubit. That bit is not the pre-measure computational value. A cone that
contains ``HMR``, or a gate under an outcome condition, is not reversible
by replaying basis gates.

The closed cone is the set of basis and measure ops that write a needed
wire, grown until it is closed under quantum controls and under every qubit
a multi-target op writes (``SWAP``, ``CSWAP``). Closing under write-partners
matters: a later write to the other swap wire destroys the value the swap
would move back. The control-only set, which grows controls but not swap
partners, is retained so a packaged circuit can be compared with that older
count. Neither set is a score. The official verifier is the score authority.
"""

from __future__ import annotations

from dataclasses import dataclass

# role, qubit arity, how the qubits write.
# "last" writes the final qubit and reads the others as controls.
# "all" writes every qubit. "targets" writes every qubit after the first.
# "none" reads qubits and writes none.
_KINDS = {
    "X": ("basis", 1, "last"),
    "CX": ("basis", 2, "last"),
    "CCX": ("basis", 3, "last"),
    "SWAP": ("basis", 2, "all"),
    "CSWAP": ("basis", 3, "targets"),
    "HMR": ("measure", 1, "last"),
    "Z": ("phase", 1, "none"),
    "CZ": ("phase", 2, "none"),
    "CCZ": ("phase", 3, "none"),
    "Z_POW": ("phase", 1, "none"),
    "NEG": ("phase", 0, "none"),
    "BIT_STORE0": ("classical", 0, "none"),
    "BIT_INVERT": ("classical", 0, "none"),
    "PUSH_CONDITION": ("meta", 0, "none"),
    "POP_CONDITION": ("meta", 0, "none"),
    "APPEND_TO_REGISTER": ("meta", 1, "none"),
    "REGISTER": ("meta", 0, "none"),
}
_BASIS_ROLES = frozenset({"basis", "measure"})


@dataclass(frozen=True)
class KmxOp:
    """One non-blank ``.kmx`` statement. ``line`` is the 1-based file line."""

    line: int
    kind: str
    text: str
    qubits: tuple[int, ...]
    writes: frozenset[int]
    controls: frozenset[int]
    outcome: str | None
    conditions: tuple[str, ...]
    condition_origins: tuple[str, ...]
    role: str


@dataclass(frozen=True)
class KmxCircuit:
    """A parsed ``.kmx`` file. ``n_lines`` counts blank lines too."""

    ops: tuple[KmxOp, ...]
    n_lines: int

    @property
    def inputs(self) -> tuple[int, ...]:
        """Qubits named by ``APPEND_TO_REGISTER``, in file order."""
        seen: list[int] = []
        for op in self.ops:
            if op.kind != "APPEND_TO_REGISTER":
                continue
            for qubit in op.qubits:
                if qubit not in seen:
                    seen.append(qubit)
        return tuple(seen)


@dataclass(frozen=True)
class Occupancy:
    """HMR-closed live intervals.

    A wire is live from its first qubit use until ``HMR`` resets it. Inputs
    are live from file index 0. This is wider than computational-basis
    occupancy: a phase gate keeps a wire live, and a wire can be |0> while
    this rule still calls it live.
    """

    n_lines: int
    inputs: tuple[int, ...]
    intervals: dict[int, tuple[tuple[int, int], ...]]
    covers: dict[int, tuple[int, ...]]
    occupancy: tuple[int, ...]
    peak: int
    peak_line: int
    rule: str = "hmr_closed"

    def summary(self) -> dict:
        return {
            "rule": self.rule,
            "n_lines": self.n_lines,
            "inputs": list(self.inputs),
            "peak": self.peak,
            "peak_line": self.peak_line,
            "qubits": {
                str(qubit): {
                    "intervals": [list(pair) for pair in spans],
                    "covers": list(self.covers.get(qubit, ())),
                }
                for qubit, spans in sorted(self.intervals.items())
            },
        }


@dataclass(frozen=True)
class WriterCone:
    """Ops to reverse so ``target`` returns to its value at the window start.

    ``ops`` is the closed cone in forward file order. ``control_only_ops``
    grows quantum controls and does not add the other wire of a swap.
    ``basis_reversible`` is true only when every closed-cone op is an
    unconditioned X, CX, CCX, SWAP, or CSWAP.
    """

    target: int
    until_line: int | None
    needed: tuple[int, ...]
    ops: tuple[KmxOp, ...]
    control_only_needed: tuple[int, ...]
    control_only_ops: tuple[KmxOp, ...]
    hmr_resets: tuple[KmxOp, ...]
    conditioned_ops: tuple[KmxOp, ...]
    reversible_tail: tuple[KmxOp, ...]
    basis_reversible: bool
    blockers: tuple[str, ...]

    def summary(self) -> dict:
        def span(ops: tuple[KmxOp, ...]) -> dict:
            return {
                "ops": len(ops),
                "first_line": ops[0].line if ops else None,
                "last_line": ops[-1].line if ops else None,
            }

        return {
            "target": self.target,
            "until_line": self.until_line,
            "needed": list(self.needed),
            "closed": span(self.ops),
            "control_only": {
                **span(self.control_only_ops),
                "needed": list(self.control_only_needed),
            },
            "hmr_resets": [op.line for op in self.hmr_resets],
            "conditioned_ops": len(self.conditioned_ops),
            "reversible_tail": span(self.reversible_tail),
            "basis_reversible": self.basis_reversible,
            "blockers": list(self.blockers),
        }


def parse_kmx(text: str) -> KmxCircuit:
    """Parse kickmix text. Raise ``ValueError`` on a statement this module
    does not know. Line numbers match the file, including blank lines.
    """
    facts: dict[str, tuple[str, str | None]] = {}
    stack: list[str] = []
    ops: list[KmxOp] = []
    lines = text.splitlines()
    for line_no, raw in enumerate(lines, 1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        op, facts, stack = _parse_line(line_no, stripped, facts, stack)
        ops.append(op)
    if stack:
        raise ValueError(f"unclosed PUSH_CONDITION at end of file: {stack[-1]}")
    return KmxCircuit(tuple(ops), len(lines))


def live_occupancy(circuit: KmxCircuit) -> Occupancy:
    """Return HMR-closed live intervals for every qubit the file names."""
    by_line = {op.line: op for op in circuit.ops}
    qubits = set(circuit.inputs)
    for op in circuit.ops:
        qubits.update(op.qubits)
    live_from: dict[int, int | None] = {q: 0 if q in circuit.inputs else None for q in qubits}
    open_spans: dict[int, list[tuple[int, int]]] = {q: [] for q in qubits}
    counts: list[int] = []
    for index in range(circuit.n_lines):
        op = by_line.get(index + 1)
        if op is not None and op.kind == "HMR":
            qubit = op.qubits[0]
            start = live_from.get(qubit)
            if start is not None:
                open_spans.setdefault(qubit, []).append((start, index))
            live_from[qubit] = None
        elif op is not None:
            for qubit in op.qubits:
                if live_from.get(qubit) is None:
                    live_from[qubit] = index
                    open_spans.setdefault(qubit, [])
        counts.append(sum(start is not None for start in live_from.values()))
    end = circuit.n_lines - 1
    for qubit, start in live_from.items():
        if start is not None:
            open_spans.setdefault(qubit, []).append((start, end))
    intervals = {q: tuple(spans) for q, spans in open_spans.items()}
    covers: dict[int, tuple[int, ...]] = {}
    inputs = set(circuit.inputs)
    for qubit, spans in intervals.items():
        if qubit in inputs or not spans:
            continue
        covers[qubit] = tuple(
            other
            for other, other_spans in sorted(intervals.items())
            if other != qubit and not _overlaps(spans, other_spans)
        )
    peak = max(counts) if counts else 0
    peak_line = counts.index(peak) + 1 if counts else 0
    return Occupancy(
        n_lines=circuit.n_lines,
        inputs=circuit.inputs,
        intervals=intervals,
        covers=covers,
        occupancy=tuple(counts),
        peak=peak,
        peak_line=peak_line,
    )


def writer_cone(
    circuit: KmxCircuit, target: int, *, until_line: int | None = None
) -> WriterCone:
    """Name the writer cone of ``target`` through ``until_line`` inclusive.

    ``until_line`` is a 1-based file line. ``None`` uses the whole file.
    """
    window = tuple(
        op for op in circuit.ops if until_line is None or op.line <= until_line
    )
    basis = tuple(op for op in window if op.role in _BASIS_ROLES)
    closed_needed = _grow(basis, target, partners=True)
    control_needed = _grow(basis, target, partners=False)
    ops = _select(basis, closed_needed)
    control_ops = _select(basis, control_needed)
    hmr = tuple(op for op in ops if op.kind == "HMR")
    conditioned = tuple(op for op in ops if op.conditions)
    tail: list[KmxOp] = []
    for op in reversed(ops):
        if op.kind == "HMR" or op.conditions:
            break
        tail.append(op)
    tail.reverse()
    blockers = _blockers(hmr, conditioned)
    return WriterCone(
        target=target,
        until_line=until_line,
        needed=tuple(sorted(closed_needed)),
        ops=ops,
        control_only_needed=tuple(sorted(control_needed)),
        control_only_ops=control_ops,
        hmr_resets=hmr,
        conditioned_ops=conditioned,
        reversible_tail=tuple(tail),
        basis_reversible=not blockers,
        blockers=blockers,
    )


def _grow(ops: tuple[KmxOp, ...], target: int, *, partners: bool) -> set[int]:
    """Grow the wires whose values are required to restore ``target``.

    One backward pass is not enough. A later op can overwrite a control, or
    the other wire of a swap, before that dependency is known.
    """
    needed = {target}
    growing = True
    while growing:
        growing = False
        for op in reversed(ops):
            if not (op.writes & needed):
                continue
            extra = set(op.controls)
            if partners:
                extra |= set(op.writes)
            extra -= needed
            if extra:
                needed |= extra
                growing = True
    return needed


def _select(ops: tuple[KmxOp, ...], needed: set[int]) -> tuple[KmxOp, ...]:
    return tuple(op for op in ops if op.writes & needed)


def _blockers(hmr: tuple[KmxOp, ...], conditioned: tuple[KmxOp, ...]) -> tuple[str, ...]:
    found: list[str] = []
    if hmr:
        found.append(
            f"{len(hmr)} HMR reset(s) on a needed wire; "
            "the X-basis outcome does not restore the pre-measure value"
        )
    if conditioned:
        traced = sum("HMR" in op.condition_origins for op in conditioned)
        found.append(
            f"{len(conditioned)} cone op(s) depend on a classical condition "
            f"({traced} trace to an X-basis outcome)"
        )
    return tuple(found)


def _overlaps(left: tuple[tuple[int, int], ...], right: tuple[tuple[int, int], ...]) -> bool:
    for start, end in left:
        for other_start, other_end in right:
            if start <= other_end and other_start <= end:
                return True
    return False


def _parse_line(
    line_no: int,
    text: str,
    facts: dict[str, tuple[str, str | None]],
    stack: list[str],
) -> tuple[KmxOp, dict[str, tuple[str, str | None]], list[str]]:
    parts = text.split()
    kind = parts[0]
    if kind not in _KINDS:
        raise ValueError(f"line {line_no}: unknown kind {kind}")
    body, inline = _split_if(line_no, parts[1:])
    role, arity, mode = _KINDS[kind]
    outcome: str | None = None
    if kind == "PUSH_CONDITION":
        if inline is None or body:
            raise ValueError(f"line {line_no}: PUSH_CONDITION expects 'if bN'")
        stack = [*stack, inline]
    elif kind == "POP_CONDITION":
        if inline is not None or body:
            raise ValueError(f"line {line_no}: POP_CONDITION takes no operands")
        if not stack:
            raise ValueError(f"line {line_no}: POP_CONDITION with an empty stack")
        stack = stack[:-1]
    elif kind == "Z_POW":
        if len(body) != 2 or not _is_number(body[1]):
            raise ValueError(f"line {line_no}: Z_POW expects one qubit and one angle")
        body = body[:1]
    elif kind == "REGISTER":
        if len(body) != 2 or not _is_register(body[0]) or not _is_quoted(body[1]):
            raise ValueError(f"line {line_no}: REGISTER expects a register and a name")
        body = []
    elif kind in ("BIT_STORE0", "BIT_INVERT"):
        if len(body) != 1 or not _is_bit(body[0]):
            raise ValueError(f"line {line_no}: {kind} expects one bit")
        _remember_bit(facts, kind, body[0], inline)
        body = []
    elif kind == "HMR":
        if len(body) != 2 or not _is_qubit(body[0]) or not _is_bit(body[1]):
            raise ValueError(f"line {line_no}: HMR expects one qubit and one bit")
        facts[body[1]] = ("HMR", None)
        outcome = body[1]
        body = body[:1]
    elif kind == "APPEND_TO_REGISTER":
        if len(body) != 2 or not _is_qubit(body[0]) or not _is_register(body[1]):
            raise ValueError(f"line {line_no}: APPEND_TO_REGISTER expects qN rN")
        body = body[:1]
    elif body and any(not _is_qubit(token) for token in body):
        raise ValueError(f"line {line_no}: {kind} has a non-qubit operand {body}")
    qubits = _qubits(line_no, kind, body, arity)
    writes, controls = _touch(qubits, mode)
    conditions = tuple(stack)
    if inline is not None and kind != "PUSH_CONDITION":
        conditions = (*conditions, inline)
    origins = tuple(_origin(bit, facts) for bit in conditions)
    op = KmxOp(
        line=line_no,
        kind=kind,
        text=text,
        qubits=qubits,
        writes=writes,
        controls=controls,
        outcome=outcome,
        conditions=conditions,
        condition_origins=origins,
        role=role,
    )
    return op, facts, stack


def _split_if(line_no: int, tokens: list[str]) -> tuple[list[str], str | None]:
    if "if" not in tokens:
        return tokens, None
    at = tokens.index("if")
    if tokens.count("if") != 1 or at != len(tokens) - 2 or not _is_bit(tokens[-1]):
        raise ValueError(f"line {line_no}: condition must be a final 'if bN'")
    return tokens[:at], tokens[-1]


def _qubits(line_no: int, kind: str, body: list[str], arity: int) -> tuple[int, ...]:
    if len(body) != arity:
        raise ValueError(f"line {line_no}: {kind} expects {arity} qubits, got {body}")
    qubits = tuple(int(token[1:]) for token in body)
    if len(set(qubits)) != len(qubits):
        raise ValueError(f"line {line_no}: {kind} repeats a qubit")
    return qubits


def _touch(qubits: tuple[int, ...], mode: str) -> tuple[frozenset[int], frozenset[int]]:
    if mode == "last":
        return frozenset(qubits[-1:]), frozenset(qubits[:-1])
    if mode == "all":
        return frozenset(qubits), frozenset()
    if mode == "targets":
        return frozenset(qubits[1:]), frozenset(qubits[:1])
    return frozenset(), frozenset()


def _remember_bit(
    facts: dict[str, tuple[str, str | None]], kind: str, bit: str, inline: str | None
) -> None:
    if kind == "BIT_STORE0":
        facts[bit] = ("constant0", None)
        return
    facts[bit] = ("BIT_INVERT", inline)


def _origin(bit: str, facts: dict[str, tuple[str, str | None]]) -> str:
    seen: set[str] = set()
    while bit not in seen:
        seen.add(bit)
        kind, parent = facts.get(bit, ("unknown", None))
        if kind in ("HMR", "constant0", "unknown"):
            return kind
        if parent:
            bit = parent
            continue
        return kind
    return "cycle"


def _is_qubit(token: str) -> bool:
    return len(token) > 1 and token[0] == "q" and token[1:].isdigit()


def _is_bit(token: str) -> bool:
    return len(token) > 1 and token[0] == "b" and token[1:].isdigit()


def _is_register(token: str) -> bool:
    return len(token) > 1 and token[0] == "r" and token[1:].isdigit()


def _is_quoted(token: str) -> bool:
    return len(token) >= 2 and token[0] == '"' and token[-1] == '"'


def _is_number(token: str) -> bool:
    try:
        float(token)
    except ValueError:
        return False
    return True
