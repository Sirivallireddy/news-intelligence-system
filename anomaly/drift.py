from __future__ import annotations

import math
from collections import deque
from typing import Deque


class ScoreDriftDetector:
    """
    Drift detector over anomaly scores using Population Stability Index (PSI).

    baseline_scores captures the reference distribution.
    recent_scores captures the latest operational behavior.
    """

    def __init__(
        self,
        bins: int = 10,
        baseline_size: int = 100,
        recent_size: int = 50,
        psi_threshold: float = 0.25,
    ) -> None:
        self.bins = int(bins)
        self.baseline_size = int(baseline_size)
        self.recent_size = int(recent_size)
        self.psi_threshold = float(psi_threshold)
        self._baseline_scores: list[float] = []
        self._recent_scores: Deque[float] = deque(maxlen=self.recent_size)

    def update(self, score: float) -> tuple[bool, float, str]:
        value = min(1.0, max(0.0, float(score)))

        if len(self._baseline_scores) < self.baseline_size:
            self._baseline_scores.append(value)
            remaining = self.baseline_size - len(self._baseline_scores)
            return False, 0.0, f"Collecting baseline scores ({remaining} remaining)."

        self._recent_scores.append(value)

        if len(self._recent_scores) < self.recent_size:
            remaining = self.recent_size - len(self._recent_scores)
            return False, 0.0, f"Collecting recent comparison window ({remaining} remaining)."

        psi_value = self._compute_psi(
            self._baseline_scores,
            list(self._recent_scores),
        )
        alert = psi_value >= self.psi_threshold

        if alert:
            message = (
                f"Score drift alert: PSI={psi_value:.3f} exceeds threshold {self.psi_threshold:.2f}."
            )
        else:
            message = (
                f"Score distribution stable: PSI={psi_value:.3f} below threshold {self.psi_threshold:.2f}."
            )

        return alert, float(psi_value), message

    def _compute_psi(self, baseline: list[float], recent: list[float]) -> float:
        eps = 1e-6
        base_hist = self._histogram(baseline)
        recent_hist = self._histogram(recent)

        base_total = max(1, len(baseline))
        recent_total = max(1, len(recent))

        psi = 0.0
        for base_count, recent_count in zip(base_hist, recent_hist):
            base_pct = base_count / base_total
            recent_pct = recent_count / recent_total
            psi += (recent_pct - base_pct) * math.log((recent_pct + eps) / (base_pct + eps))

        return float(psi)

    def _histogram(self, values: list[float]) -> list[int]:
        counts = [0] * self.bins
        for value in values:
            clipped = min(1.0, max(0.0, float(value)))
            index = min(int(clipped * self.bins), self.bins - 1)
            counts[index] += 1
        return counts
