"""Area-aware temporal safety gate for real ZED component evidence."""

from __future__ import annotations

from collections import deque


class AreaAwareTemporalSafety:
    """Require stable evidence and reject sustained component-area loss.

    The reference is learned only from the initial clear evidence. A sustained
    area drop is safer to report as ``inspect_again`` than to preserve a stale
    ready/flip/rotate command while an object is partially occluded.
    """

    def __init__(
        self,
        confirmation_samples: int = 3,
        reference_samples: int = 10,
        low_area_ratio: float = 0.65,
    ) -> None:
        if confirmation_samples < 1 or reference_samples < 1:
            raise ValueError("sample counts must be positive")
        self.confirmation_samples = confirmation_samples
        self.reference_samples = reference_samples
        self.low_area_ratio = low_area_ratio
        self._reference_observations: list[float] = []
        self.reference_area: float | None = None
        self._recent_actions: deque[str] = deque(maxlen=confirmation_samples)
        self.confirmed_action: str | None = None
        self._low_count = 0
        self._safety_hold = False
        self._recovery_count = 0

    def update(self, raw_action: str, area_px: float | None) -> str:
        area = float(area_px or 0.0)
        if self.reference_area is None:
            if area > 0.0:
                self._reference_observations.append(area)
            self._update_action(raw_action)
            if len(self._reference_observations) >= self.reference_samples:
                ordered = sorted(self._reference_observations)
                self.reference_area = ordered[len(ordered) // 2]
            return "inspect_again"

        evidence_low = area < self.low_area_ratio * self.reference_area
        if evidence_low:
            self._low_count += 1
            self._recovery_count = 0
            if self._low_count >= self.confirmation_samples:
                self._safety_hold = True
            return "inspect_again" if self._safety_hold else (self.confirmed_action or "inspect_again")

        self._low_count = 0
        if self._safety_hold:
            self._recovery_count += 1
            if self._recovery_count < self.confirmation_samples:
                return "inspect_again"
            self._safety_hold = False
            self._recovery_count = 0

        self._update_action(raw_action)
        return self.confirmed_action or "inspect_again"

    def _update_action(self, raw_action: str) -> None:
        self._recent_actions.append(raw_action)
        if len(self._recent_actions) == self.confirmation_samples and len(set(self._recent_actions)) == 1:
            self.confirmed_action = raw_action
