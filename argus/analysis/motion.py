"""is it moving or parked, plus how long it's been stopped.

speed is box heights per second (|v| / h), so it's about the same at any distance.
hysteresis + a 0.5 s hold so it doesn't flicker. this is relative to the camera, so from a moving car parked cars "move" too.
"""

from __future__ import annotations

import math

MOVING, STATIONARY, UNKNOWN = "moving", "stationary", "unknown"


class MotionClassifier:
    def __init__(self, enter_moving: float = 0.30, exit_moving: float = 0.12,
                 hold_s: float = 0.5, min_age_s: float = 0.6) -> None:
        self.enter_moving, self.exit_moving = enter_moving, exit_moving
        self.hold_s, self.min_age_s = hold_s, min_age_s

    def update(self, track, now: float) -> None:
        a = track.attrs
        vx, vy = track.velocity_px_s()
        x1, y1, x2, y2 = track.box
        h = max(y2 - y1, 1.0)
        rel = math.hypot(vx, vy) / h
        a["rel_speed"] = rel
        a["heading_deg"] = math.degrees(math.atan2(vy, vx))  # 0 = right, 90 = down the frame
        if track.age(now) < self.min_age_s:
            a["motion"] = UNKNOWN      # velocity hasn't settled yet
            return
        state = a.get("motion", UNKNOWN)
        if state == UNKNOWN:
            # first call, nothing to debounce against yet
            state = MOVING if rel > (self.enter_moving + self.exit_moving) / 2 else STATIONARY
            a["motion"] = state
            if state == STATIONARY:
                a["stopped_since"] = track.first_seen
            return

        # hysteresis: threshold depends on the current state
        if state == MOVING:
            want = STATIONARY if rel < self.exit_moving else MOVING
        else:
            want = MOVING if rel > self.enter_moving else STATIONARY
        if want == state:
            a.pop("_pending", None)
            return

        # new state has to hold for hold_s before we switch
        pending = a.get("_pending")
        if pending is None or pending[0] != want:
            a["_pending"] = (want, now)
            return
        if now - pending[1] < self.hold_s:
            return
        a["motion"] = want
        a.pop("_pending")
        if want == STATIONARY:
            a["stopped_since"] = pending[1]   # it stopped when the change started, not when we confirmed it
        else:
            a.pop("stopped_since", None)


def stopped_for(track, now: float) -> float | None:
    since = track.attrs.get("stopped_since")
    return None if since is None else now - since


def direction_name(heading_deg: float) -> str:
    """screen direction. toward/away just means down/up the frame."""
    names = ["RIGHT", "RIGHT-TOWARD", "TOWARD", "LEFT-TOWARD", "LEFT", "LEFT-AWAY", "AWAY", "RIGHT-AWAY"]
    return names[int(((heading_deg % 360) + 22.5) // 45) % 8]
