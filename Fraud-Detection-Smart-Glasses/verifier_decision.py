"""
N-verifier open-set decision logic (no winner-takes-all).

Unknown is the default unless exactly one verifier strongly accepts.
If two or more accept strongly → ambiguous → Unknown (live may show RE-VERIFY).
"""

from __future__ import annotations

from typing import Literal, Tuple

Decision = Literal["Ahmed", "Suspect2", "Suspect3", "Unknown"]

IDENTITIES: Tuple[Decision, ...] = ("Ahmed", "Suspect2", "Suspect3")


def decide_verifier_identity(
    ahmed_yes: float,
    suspect2_yes: float,
    suspect3_yes: float,
    accept_threshold: float,
    *,
    ahmed_threshold: float | None = None,
    suspect2_threshold: float | None = None,
    suspect3_threshold: float | None = None,
) -> Tuple[Decision, bool]:
    """
    Returns (label, ambiguous_flag).

    Rules:
      - Identity I only if I_yes >= I_thr AND all other verifiers < their thresholds
      - If 2+ identities meet their thresholds → Unknown + ambiguous
      - Else → Unknown
    """
    scores = {
        "Ahmed": float(ahmed_yes),
        "Suspect2": float(suspect2_yes),
        "Suspect3": float(suspect3_yes),
    }
    thresholds = {
        "Ahmed": float(ahmed_threshold if ahmed_threshold is not None else accept_threshold),
        "Suspect2": float(
            suspect2_threshold if suspect2_threshold is not None else accept_threshold
        ),
        "Suspect3": float(
            suspect3_threshold if suspect3_threshold is not None else accept_threshold
        ),
    }
    # Conflict: two or more verifiers above threshold → Unknown (not winner-takes-all).
    accepting = [name for name in IDENTITIES if scores[name] >= thresholds[name]]
    if len(accepting) >= 2:
        return "Unknown", True
    if len(accepting) == 1:
        return accepting[0], False
    return "Unknown", False


def should_unlatch_on_reverify(
    latched: Decision,
    ahmed_yes: float,
    suspect2_yes: float,
    suspect3_yes: float,
    accept_threshold: float,
    *,
    ahmed_threshold: float | None = None,
    suspect2_threshold: float | None = None,
    suspect3_threshold: float | None = None,
) -> bool:
    """Clear sticky latch when verification is no longer trustworthy."""
    if latched not in IDENTITIES:
        return False
    label, ambiguous = decide_verifier_identity(
        ahmed_yes,
        suspect2_yes,
        suspect3_yes,
        accept_threshold,
        ahmed_threshold=ahmed_threshold,
        suspect2_threshold=suspect2_threshold,
        suspect3_threshold=suspect3_threshold,
    )
    if ambiguous:
        return True
    return label != latched
