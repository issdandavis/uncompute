"""Eyes on a packaged KMX circuit: liveness, and one wire's writer cone.

Run from anywhere:

    python tests/test_eyes.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uncompute.eyes import live_occupancy, parse_kmx, writer_cone


def _bits(ops, n, values):
    """Replay basis ops on one computational-basis assignment."""
    state = list(values) + [0] * (n - len(values))
    for op in ops:
        if op.kind == "X":
            state[op.qubits[0]] ^= 1
        elif op.kind == "CX":
            control, target = op.qubits
            state[target] ^= state[control]
        elif op.kind == "CCX":
            a, b, target = op.qubits
            state[target] ^= state[a] & state[b]
        elif op.kind == "SWAP":
            a, b = op.qubits
            state[a], state[b] = state[b], state[a]
        elif op.kind == "CSWAP":
            control, a, b = op.qubits
            if state[control]:
                state[a], state[b] = state[b], state[a]
        else:
            raise AssertionError(op.kind)
    return state


def _clears(text, target, inputs):
    circuit = parse_kmx(text)
    cone = writer_cone(circuit, target)
    ids = [qubit for op in circuit.ops for qubit in op.qubits]
    n = max(ids) + 1 if ids else 1
    for value in inputs:
        forward = _bits(circuit.ops, n, value)
        backward = _bits(reversed(cone.ops), n, forward)
        if backward[target] != value[target]:
            return False
    return True


def test_swap_partner_is_required():
    text = "\n".join(["X q1", "SWAP q0 q1", "X q0"])
    circuit = parse_kmx(text)
    cone = writer_cone(circuit, 1)
    assert [op.text for op in cone.control_only_ops] == ["X q1", "SWAP q0 q1"]
    assert [op.text for op in cone.ops] == ["X q1", "SWAP q0 q1", "X q0"]
    assert cone.basis_reversible
    assert _clears(text, 1, [(0, 0), (1, 0), (0, 1), (1, 1)])
    # The control-only cone leaves the partner's later X in place.
    missed = False
    for value in ((0, 0), (1, 0), (0, 1), (1, 1)):
        forward = _bits(circuit.ops, 2, value)
        backward = _bits(reversed(cone.control_only_ops), 2, forward)
        missed = missed or backward[1] != value[1]
    assert missed


def test_later_control_write_joins_the_cone():
    text = "\n".join(["X q1", "CX q0 q1", "X q0"])
    cone = writer_cone(parse_kmx(text), 1)
    assert [op.kind for op in cone.ops] == ["X", "CX", "X"]
    assert cone.needed == (0, 1)
    assert cone.basis_reversible
    assert _clears(text, 1, [(0, 0), (1, 0)])


def test_hmr_and_outcome_condition_block_reversal():
    text = "\n".join(
        [
            "APPEND_TO_REGISTER q0 r0",
            "APPEND_TO_REGISTER q1 r0",
            "X q2",
            "CX q0 q2",
            "CCX q0 q1 q3",
            "HMR q2 b0",
            "PUSH_CONDITION if b0",
            "CX q3 q4",
            "POP_CONDITION",
            "X q0",
        ]
    )
    circuit = parse_kmx(text)
    occ = live_occupancy(circuit)
    assert occ.inputs == (0, 1)
    assert occ.peak == 4
    assert occ.peak_line == 5
    assert 4 in occ.covers[2]
    assert 2 in occ.covers[4]
    q4 = writer_cone(circuit, 4)
    assert [op.text for op in q4.ops] == ["CCX q0 q1 q3", "CX q3 q4", "X q0"]
    assert q4.conditioned_ops[0].text == "CX q3 q4"
    assert q4.conditioned_ops[0].condition_origins == ("HMR",)
    assert q4.basis_reversible is False
    assert q4.hmr_resets == ()
    assert [op.text for op in q4.reversible_tail] == ["X q0"]
    assert "X-basis outcome" in q4.blockers[0]
    q2 = writer_cone(circuit, 2)
    assert any(op.kind == "HMR" for op in q2.ops)
    assert q2.basis_reversible is False
    assert q2.blockers[0].startswith("1 HMR")
    cswap = parse_kmx("CSWAP q19 q1 q3").ops[0]
    assert cswap.controls == frozenset({19})
    assert cswap.writes == frozenset({1, 3})


def test_parse_rejects_unknown_and_unbalanced():
    try:
        parse_kmx("FOO q0")
    except ValueError as exc:
        assert "unknown kind" in str(exc)
    else:
        raise AssertionError("unknown kind was accepted")
    try:
        parse_kmx("POP_CONDITION")
    except ValueError as exc:
        assert "empty stack" in str(exc)
    else:
        raise AssertionError("empty POP was accepted")
    try:
        parse_kmx("CX q0 q0")
    except ValueError as exc:
        assert "repeats" in str(exc)
    else:
        raise AssertionError("repeated qubit was accepted")


def main():
    test_swap_partner_is_required()
    test_later_control_write_joins_the_cone()
    test_hmr_and_outcome_condition_block_reversal()
    test_parse_rejects_unknown_and_unbalanced()
    print("eyes tests passed")


if __name__ == "__main__":
    main()
