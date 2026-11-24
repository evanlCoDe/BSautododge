from typing import Optional, Sequence, Set, Tuple

from control.keyboard_events import KeyboardEvents
from tracking.dodge_planner import DodgePlanner
from tracking.projectile_tracker import ProjectileTrack


DIRECTION_KEYS = {
    "left": "a",
    "right": "d",
    "forward": "w",
    "backward": "s",
}
RESTING_KEYS = ("w", "a", "s", "d")


class DodgeExecutor:
    """Run bounded holds and avoid repeating a dodge for the same bullet track."""

    def __init__(
        self,
        keyboard: KeyboardEvents,
        planner: Optional[DodgePlanner] = None,
    ) -> None:
        self.keyboard = keyboard
        self.planner = planner or DodgePlanner()
        self.active_dodge = None
        self._handled_threat_ids: Set[int] = set()

    def update(
        self,
        now: float,
        player_position: Optional[Tuple[float, float]],
        threats: Sequence[ProjectileTrack],
        frame_shape: Tuple[int, ...],
        player_box=None,
        planning_threats: Optional[Sequence[ProjectileTrack]] = None,
        active_track_ids: Optional[Sequence[int]] = None,
    ) -> str:
        if active_track_ids is not None:
            self._handled_threat_ids.intersection_update(active_track_ids)

        if player_position is None:
            self.active_dodge = None
            self.keyboard.set_held_keys(RESTING_KEYS)
            return "resting"

        threat_ids = {threat.track_id for threat in threats}
        planning_tracks = threats if planning_threats is None else planning_threats
        planning_ids = {threat.track_id for threat in planning_tracks}
        if self.active_dodge is not None and now < self.active_dodge["until"]:
            retained_threats = planning_ids & self.active_dodge["threat_ids"]
            unseen_threats = threat_ids - self.active_dodge["threat_ids"]
            if retained_threats and not unseen_threats:
                self.keyboard.set_held_keys(
                    (DIRECTION_KEYS[self.active_dodge["direction"]],)
                )
                remaining = self.active_dodge["until"] - now
                return f"dodging {self.active_dodge['direction']} ({remaining:.1f}s)"

        if not threats:
            self.active_dodge = None
            self.keyboard.set_held_keys(RESTING_KEYS)
            return "resting"

        fresh_threat_ids = threat_ids - self._handled_threat_ids
        if not fresh_threat_ids:
            self.active_dodge = None
            self.keyboard.set_held_keys(RESTING_KEYS)
            return "resting (threat already handled)"

        direction, duration = self.planner.plan_dodge(
            player_position,
            planning_tracks,
            frame_shape,
            player_box,
        )
        if (
            self.active_dodge is not None
            and now < self.active_dodge["until"]
            and self.active_dodge["direction"] == direction
        ):
            self.active_dodge["threat_ids"].update(threat_ids)
            self._handled_threat_ids.update(threat_ids)
            self.keyboard.set_held_keys((DIRECTION_KEYS[direction],))
            remaining = self.active_dodge["until"] - now
            return f"dodging {direction} ({remaining:.1f}s)"

        directional_key = DIRECTION_KEYS[direction]
        self.keyboard.set_held_keys(())
        self.keyboard.set_held_keys((directional_key,))
        self.active_dodge = {
            "direction": direction,
            "until": now + duration,
            "threat_ids": threat_ids,
        }
        self._handled_threat_ids.update(threat_ids)
        return f"dodging {direction} ({duration:.1f}s)"
