"""
Multi-state confirmation for three-binary-verifier live matching.

States per face track:
  UNKNOWN, CANDIDATE_<ID>, CONFIRMED_<ID>, REVERIFY

Not winner-takes-all: Unknown is default unless one identity is clearly
accepted via fast (high score + frames) or slow (mid score + seconds) paths.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Literal, Optional, Tuple

Identity = Literal["Ahmed", "Suspect2", "Suspect3"]
IDENTITIES: Tuple[Identity, ...] = ("Ahmed", "Suspect2", "Suspect3")

State = Literal[
    "UNKNOWN",
    "CANDIDATE_AHMED",
    "CANDIDATE_SUSPECT2",
    "CANDIDATE_SUSPECT3",
    "CONFIRMED_AHMED",
    "CONFIRMED_SUSPECT2",
    "CONFIRMED_SUSPECT3",
    "REVERIFY",
]

_CANDIDATE_STATE: Dict[Identity, State] = {
    "Ahmed": "CANDIDATE_AHMED",
    "Suspect2": "CANDIDATE_SUSPECT2",
    "Suspect3": "CANDIDATE_SUSPECT3",
}
_CONFIRMED_STATE: Dict[Identity, State] = {
    "Ahmed": "CONFIRMED_AHMED",
    "Suspect2": "CONFIRMED_SUSPECT2",
    "Suspect3": "CONFIRMED_SUSPECT3",
}


@dataclass
class VerifierStateConfig:
    fast_high: float = 0.90
    fast_confirm_frames: int = 4
    clear_margin: float = 0.08
    weak_other_max: float = 0.87

    slow_low: float = 0.87
    slow_high: float = 0.90
    slow_confirm_seconds: float = 2.5

    keep_min: float = 0.86

    reverify_below: float = 0.85
    reverify_seconds: float = 6.0
    conflict_high: float = 0.90

    collapse_below: float = 0.75
    collapse_seconds: float = 2.0

    takeover_high: float = 0.90
    takeover_seconds: float = 6.0

    instability_delta: float = 0.14
    instability_frames: int = 4

    min_candidate: float = 0.87


def _scores_dict(ahmed_yes: float, suspect2_yes: float, suspect3_yes: float) -> Dict[Identity, float]:
    return {
        "Ahmed": float(ahmed_yes),
        "Suspect2": float(suspect2_yes),
        "Suspect3": float(suspect3_yes),
    }


def _max_other(identity: Identity, scores: Dict[Identity, float]) -> float:
    return max(scores[other] for other in IDENTITIES if other != identity)


def _clearly_lower(other_max: float, self_score: float, cfg: VerifierStateConfig) -> bool:
    return other_max < cfg.weak_other_max or (self_score - other_max) >= cfg.clear_margin


def _scores_conflicting(scores: Dict[Identity, float], cfg: VerifierStateConfig) -> bool:
    high = [name for name in IDENTITIES if scores[name] >= cfg.fast_high]
    if len(high) >= 2:
        return True
    candidates = [name for name in IDENTITIES if scores[name] >= cfg.min_candidate]
    if len(candidates) >= 2:
        vals = sorted((scores[name] for name in candidates), reverse=True)
        if vals[0] - vals[1] < cfg.clear_margin:
            return True
    return False


def _scores_weak(scores: Dict[Identity, float], cfg: VerifierStateConfig) -> bool:
    return max(scores.values()) < cfg.min_candidate


def _fast_confirm(
    identity: Identity, scores: Dict[Identity, float], cfg: VerifierStateConfig
) -> bool:
    own = scores[identity]
    return own >= cfg.fast_high and _clearly_lower(_max_other(identity, scores), own, cfg)


def _slow_confirm(
    identity: Identity, scores: Dict[Identity, float], cfg: VerifierStateConfig
) -> bool:
    own = scores[identity]
    return (
        cfg.slow_low <= own < cfg.slow_high
        and _clearly_lower(_max_other(identity, scores), own, cfg)
    )


def new_verifier_track_state() -> Dict[str, Any]:
    return {
        "state": "UNKNOWN",
        "confirmed_identity": None,
        "fast_streak_identity": None,
        "fast_streak": 0,
        "slow_since": None,
        "slow_identity": None,
        "reverify_since": None,
        "collapse_since": None,
        "takeover_since": None,
        "prev_scores": None,
        "unstable_streak": 0,
    }


def _reset_candidates(track: Dict[str, Any]) -> None:
    track["fast_streak_identity"] = None
    track["fast_streak"] = 0
    track["slow_since"] = None
    track["slow_identity"] = None


def _confirm(track: Dict[str, Any], identity: Identity, now: float) -> None:
    track["state"] = _CONFIRMED_STATE[identity]
    track["confirmed_identity"] = identity
    track["reverify_since"] = None
    track["collapse_since"] = None
    track["takeover_since"] = None
    _reset_candidates(track)


def _go_unknown(track: Dict[str, Any]) -> None:
    track["state"] = "UNKNOWN"
    track["confirmed_identity"] = None
    track["reverify_since"] = None
    track["collapse_since"] = None
    track["takeover_since"] = None
    _reset_candidates(track)


def _update_instability(
    track: Dict[str, Any],
    scores: Dict[Identity, float],
    cfg: VerifierStateConfig,
) -> bool:
    prev = track.get("prev_scores")
    track["prev_scores"] = dict(scores)
    if prev is None:
        return False
    delta = sum(abs(scores[name] - float(prev[name])) for name in IDENTITIES)
    if delta >= cfg.instability_delta:
        track["unstable_streak"] = int(track.get("unstable_streak", 0)) + 1
    else:
        track["unstable_streak"] = max(0, int(track.get("unstable_streak", 0)) - 1)
    return track["unstable_streak"] >= cfg.instability_frames


def _tick_slow_confirm(
    track: Dict[str, Any],
    identity: Identity,
    now: float,
    cfg: VerifierStateConfig,
) -> bool:
    if track.get("slow_identity") != identity:
        track["slow_identity"] = identity
        track["slow_since"] = now
        return False
    since = track.get("slow_since")
    if since is None:
        track["slow_since"] = now
        return False
    return (now - float(since)) >= cfg.slow_confirm_seconds


def _is_confirmed_state(state: State) -> bool:
    return state in _CONFIRMED_STATE.values()


def update_verifier_track_state(
    track: Dict[str, Any],
    ahmed_yes: float,
    suspect2_yes: float,
    suspect3_yes: float,
    now: float,
    cfg: VerifierStateConfig,
    *,
    prox_ok_for_new_confirm: bool,
) -> None:
    """Advance per-face verifier state machine (mutates track in place)."""
    scores = _scores_dict(ahmed_yes, suspect2_yes, suspect3_yes)
    unstable = _update_instability(track, scores, cfg)
    state: State = track.get("state", "UNKNOWN")

    if _is_confirmed_state(state):
        ident: Identity = track["confirmed_identity"]
        own = scores[ident]
        other_max = _max_other(ident, scores)

        if max(scores.values()) < cfg.collapse_below:
            if track.get("collapse_since") is None:
                track["collapse_since"] = now
            elif (now - float(track["collapse_since"])) >= cfg.collapse_seconds:
                _go_unknown(track)
                return
        else:
            track["collapse_since"] = None

        if other_max >= cfg.takeover_high and own < cfg.reverify_below:
            if track.get("takeover_since") is None:
                track["takeover_since"] = now
            elif (now - float(track["takeover_since"])) >= cfg.takeover_seconds:
                _go_unknown(track)
                return
        else:
            track["takeover_since"] = None

        if own >= cfg.keep_min:
            track["reverify_since"] = None
            return

        reverify_reason = own < cfg.reverify_below
        if not reverify_reason and other_max >= cfg.conflict_high:
            reverify_reason = True
        if _scores_conflicting(scores, cfg):
            reverify_reason = True

        if reverify_reason:
            if track.get("reverify_since") is None:
                track["reverify_since"] = now
            elif (now - float(track["reverify_since"])) >= cfg.reverify_seconds:
                track["state"] = "REVERIFY"
                track["reverify_since"] = now
        else:
            track["reverify_since"] = None
        return

    if state == "REVERIFY":
        ident = track.get("confirmed_identity")
        if ident is None:
            _go_unknown(track)
            return

        if max(scores.values()) < cfg.collapse_below:
            if track.get("collapse_since") is None:
                track["collapse_since"] = now
            elif (now - float(track["collapse_since"])) >= cfg.collapse_seconds:
                _go_unknown(track)
                return
        else:
            track["collapse_since"] = None

        own = scores[ident]
        other_max = _max_other(ident, scores)
        if own >= cfg.keep_min and not _scores_conflicting(scores, cfg):
            if other_max < cfg.conflict_high:
                _confirm(track, ident, now)
                return
        return

    if unstable or _scores_weak(scores, cfg) or _scores_conflicting(scores, cfg):
        _go_unknown(track)
        return

    if not prox_ok_for_new_confirm:
        _go_unknown(track)
        return

    for identity in IDENTITIES:
        if _fast_confirm(identity, scores, cfg):
            if track.get("fast_streak_identity") == identity:
                track["fast_streak"] = int(track.get("fast_streak", 0)) + 1
            else:
                track["fast_streak_identity"] = identity
                track["fast_streak"] = 1
            track["slow_since"] = None
            track["slow_identity"] = None
            if track["fast_streak"] >= cfg.fast_confirm_frames:
                _confirm(track, identity, now)
                return
            track["state"] = _CANDIDATE_STATE[identity]
            return

    track["fast_streak_identity"] = None
    track["fast_streak"] = 0

    for identity in IDENTITIES:
        if _slow_confirm(identity, scores, cfg):
            if _tick_slow_confirm(track, identity, now, cfg):
                _confirm(track, identity, now)
                return
            track["state"] = _CANDIDATE_STATE[identity]
            return

    track["slow_since"] = None
    track["slow_identity"] = None
    track["state"] = "UNKNOWN"


def hud_from_verifier_state(
    track: Dict[str, Any],
    ahmed_yes: float,
    suspect2_yes: float,
    suspect3_yes: float,
    cfg: VerifierStateConfig,
    now: Optional[float] = None,
) -> Dict[str, Any]:
    """Map internal state → HUD fields."""
    state: State = track.get("state", "UNKNOWN")
    ident = track.get("confirmed_identity")
    scores = _scores_dict(ahmed_yes, suspect2_yes, suspect3_yes)

    if _is_confirmed_state(state) and ident:
        sim = scores[ident]
        return {
            "identity": ident,
            "similarity": sim,
            "confirmed": True,
            "confirming": None,
            "show_reverify": False,
            "internal_state": state,
        }

    if state == "REVERIFY" and ident:
        sim = scores[ident]
        return {
            "identity": ident,
            "similarity": sim,
            "confirmed": True,
            "confirming": None,
            "show_reverify": True,
            "internal_state": state,
        }

    for identity in IDENTITIES:
        if state == _CANDIDATE_STATE[identity]:
            streak = int(track.get("fast_streak", 0))
            if streak > 0:
                total = cfg.fast_confirm_frames
                confirming: Optional[Tuple[int, int]] = (min(streak, total), total)
            elif track.get("slow_since") is not None and now is not None:
                elapsed = max(0.0, now - float(track["slow_since"]))
                ticks = int(round(elapsed * 10))
                need = int(round(cfg.slow_confirm_seconds * 10))
                confirming = (min(ticks, need), max(need, 1))
            else:
                confirming = None
            return {
                "identity": "Unknown",
                "similarity": scores[identity],
                "confirmed": False,
                "confirming": confirming,
                "show_reverify": False,
                "internal_state": state,
            }

    return {
        "identity": "Unknown",
        "similarity": max(scores.values()),
        "confirmed": False,
        "confirming": None,
        "show_reverify": False,
        "internal_state": "UNKNOWN",
    }
