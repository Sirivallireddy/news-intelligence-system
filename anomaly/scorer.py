from __future__ import annotations

import statistics
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


def _ramp(value: float, start: float, end: float) -> float:
    """
    Maps a value to [0, 1] across a simple linear risk band.
    Values below start produce 0. Values above end produce 1.
    """
    if end <= start:
        return 1.0 if value >= end else 0.0
    return _clamp((value - start) / (end - start))


@dataclass
class SessionState:
    """
    Per-session in-memory state.

    accepted_events stores only the recent 10-minute analysis window.
    We keep it sorted by event timestamp so bounded-late events can be inserted
    into a small buffer without reordering arbitrary full history.
    """

    accepted_events: List[Tuple[int, str, str]] = field(default_factory=list)
    total_seen: int = 0
    late_events: int = 0
    very_late_events: int = 0
    max_timestamp_ms: int | None = None
    latest_score: float = 0.0
    latest_reason: str = ""


class OnlineAnomalyScorer:
    """
    Online unsupervised anomaly scorer for reading sessions.

    Design notes:
    - Uses deterministic, explainable feature engineering.
    - Keeps only a recent 10-minute per-session event buffer in memory.
    - Accepts bounded-late events up to 120 seconds late into that buffer.
    - Does not fully reorder events older than 120 seconds late. Those events
      only update coarse late counters and contribute a penalty.
    """

    VALID_EVENTS = {"page_view", "scroll", "click"}

    def __init__(
        self,
        history_window_ms: int = 600_000,
        bounded_lateness_ms: int = 120_000,
    ) -> None:
        self.history_window_ms = int(history_window_ms)
        self.bounded_lateness_ms = int(bounded_lateness_ms)
        self._sessions: Dict[str, SessionState] = defaultdict(SessionState)

    def process_event(self, event: dict) -> tuple[float, str]:
        """
        Processes one event and returns the updated anomaly score and reason.

        Expected event keys:
        session_id, article_id, event_name, timestamp_ms
        """
        session_id = str(event["session_id"])
        article_id = str(event["article_id"])
        event_name = str(event["event_name"])
        timestamp_ms = int(event["timestamp_ms"])

        if event_name not in self.VALID_EVENTS:
            raise ValueError("event_name must be one of: page_view, scroll, click")

        state = self._sessions[session_id]
        state.total_seen += 1

        if state.max_timestamp_ms is None:
            state.max_timestamp_ms = timestamp_ms
        else:
            lateness_ms = state.max_timestamp_ms - timestamp_ms
            if lateness_ms > self.bounded_lateness_ms:
                # Older than the lateness bound: we do not reorder detailed history.
                state.late_events += 1
                state.very_late_events += 1
                score, reason = self._score_state(state)
                state.latest_score = score
                state.latest_reason = reason
                return score, reason

            if timestamp_ms < state.max_timestamp_ms:
                state.late_events += 1
            else:
                state.max_timestamp_ms = timestamp_ms

        self._insert_event(state, timestamp_ms, article_id, event_name)
        self._prune_old_events(state)

        score, reason = self._score_state(state)
        state.latest_score = score
        state.latest_reason = reason
        return score, reason

    def get_session_score(self, session_id: str) -> float:
        state = self._sessions.get(session_id)
        if state is None:
            return 0.0
        return float(state.latest_score)

    def _insert_event(
        self,
        state: SessionState,
        timestamp_ms: int,
        article_id: str,
        event_name: str,
    ) -> None:
        insert_row = (timestamp_ms, article_id, event_name)
        timestamps = [row[0] for row in state.accepted_events]
        index = bisect_left(timestamps, timestamp_ms)
        state.accepted_events.insert(index, insert_row)

    def _prune_old_events(self, state: SessionState) -> None:
        if state.max_timestamp_ms is None or not state.accepted_events:
            return

        cutoff_ms = state.max_timestamp_ms - self.history_window_ms
        first_kept = 0
        for row in state.accepted_events:
            if row[0] >= cutoff_ms:
                break
            first_kept += 1

        if first_kept:
            state.accepted_events = state.accepted_events[first_kept:]

    def _score_state(self, state: SessionState) -> tuple[float, str]:
        features = self._extract_features(state)

        rate_risk = _ramp(features["event_rate"], 12.0, 55.0)
        click_risk = _ramp(features["click_ratio"], 0.28, 0.70)
        low_scroll_click_risk = _ramp(1.8 - features["scroll_click_ratio"], 0.0, 1.5)
        low_gap_risk = _ramp(12.0 - features["mean_gap_seconds"], 0.0, 11.0)
        low_variability_risk = _ramp(0.35 - features["gap_cv"], 0.0, 0.30)
        burst_risk = _ramp(features["burstiness"], 0.20, 0.85)
        late_risk = _ramp(features["late_ratio"], 0.08, 0.45)

        diversity_gate = 1.0 if features["event_rate"] >= 12.0 else 0.4
        low_diversity_risk = diversity_gate * _ramp(
            0.35 - features["article_diversity"], 0.0, 0.25
        )

        # Additional penalty for events arriving too late to be fully reordered.
        coarse_late_penalty = min(0.12, 0.03 * state.very_late_events)

        weighted_score = (
            0.22 * rate_risk
            + 0.12 * click_risk
            + 0.15 * low_scroll_click_risk
            + 0.14 * low_gap_risk
            + 0.09 * low_variability_risk
            + 0.12 * burst_risk
            + 0.10 * late_risk
            + 0.06 * low_diversity_risk
            + coarse_late_penalty
        )
        score = _clamp(weighted_score)

        reason = (
            f"rate={features['event_rate']:.1f}/min, "
            f"click={features['click_ratio']:.2f}, "
            f"scroll/click={features['scroll_click_ratio']:.2f}, "
            f"gap={features['mean_gap_seconds']:.2f}s, "
            f"cv={features['gap_cv']:.2f}, "
            f"burst={features['burstiness']:.2f}, "
            f"late={features['late_ratio']:.2f}, "
            f"div={features['article_diversity']:.2f}"
        )

        if state.very_late_events:
            reason += f", very_late={state.very_late_events}"

        return score, reason

    def _extract_features(self, state: SessionState) -> dict:
        events = state.accepted_events
        total_events = len(events)

        if total_events == 0:
            return {
                "event_rate": 0.0,
                "click_ratio": 0.0,
                "scroll_ratio": 0.0,
                "scroll_click_ratio": 0.0,
                "article_diversity": 0.0,
                "mean_gap_seconds": 60.0,
                "gap_cv": 1.0,
                "burstiness": 0.0,
                "late_ratio": 0.0,
            }

        event_names = [row[2] for row in events]
        article_ids = [row[1] for row in events]
        timestamps = [row[0] for row in events]

        clicks = sum(1 for name in event_names if name == "click")
        scrolls = sum(1 for name in event_names if name == "scroll")

        window_minutes = max(self.history_window_ms / 60_000.0, 1e-9)
        event_rate = total_events / window_minutes

        if total_events >= 2:
            gaps = [
                (timestamps[index] - timestamps[index - 1]) / 1000.0
                for index in range(1, total_events)
            ]
            mean_gap_seconds = float(statistics.fmean(gaps))
            gap_std = float(statistics.pstdev(gaps)) if len(gaps) > 1 else 0.0
            gap_cv = gap_std / max(mean_gap_seconds, 1e-6)
            burstiness = sum(1 for gap in gaps if gap < 1.5) / max(1, len(gaps))
        else:
            mean_gap_seconds = 60.0
            gap_cv = 1.0
            burstiness = 0.0

        return {
            "event_rate": float(event_rate),
            "click_ratio": clicks / max(1, total_events),
            "scroll_ratio": scrolls / max(1, total_events),
            "scroll_click_ratio": scrolls / max(1, clicks),
            "article_diversity": len(set(article_ids)) / max(1, total_events),
            "mean_gap_seconds": float(mean_gap_seconds),
            "gap_cv": float(gap_cv),
            "burstiness": float(burstiness),
            "late_ratio": state.late_events / max(1, state.total_seen),
        }
