from __future__ import annotations

import statistics


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


class UnsupervisedValidator:
    """
    Lightweight label-free validator for anomaly score quality.

    The goal is not to prove correctness, because we have no labels.
    Instead, it checks whether the score distribution looks separated,
    reasonably compact, and stable over time.
    """

    def validate(self, scores: list[float]) -> dict:
        if not scores:
            return {
                "separation": 0.0,
                "compactness": 0.0,
                "stability": 0.0,
                "validation_score": 0.0,
                "explanation": "No scores available yet for unsupervised validation.",
            }

        values = [min(1.0, max(0.0, float(score))) for score in scores]
        n = len(values)

        if n < 4:
            mean_score = float(statistics.fmean(values))
            compactness = _clamp(1.0 - (max(values) - min(values)))
            stability = 1.0
            validation_score = _clamp(0.30 * compactness + 0.70 * stability)
            return {
                "separation": 0.0,
                "compactness": compactness,
                "stability": stability,
                "validation_score": validation_score,
                "explanation": (
                    f"Only {n} score(s) available, so separation is not reliable yet. "
                    f"Current mean score is {mean_score:.3f}."
                ),
            }

        sorted_values = sorted(values)
        quartile_size = max(1, n // 4)

        bottom_quartile = sorted_values[:quartile_size]
        top_quartile = sorted_values[-quartile_size:]
        separation = _clamp(
            float(statistics.fmean(top_quartile) - statistics.fmean(bottom_quartile))
        )

        q1 = self._percentile(sorted_values, 25)
        q3 = self._percentile(sorted_values, 75)
        iqr = float(q3 - q1)
        compactness = _clamp(1.0 - iqr)

        window = min(5, max(2, n // 4))
        moving_means = [
            float(statistics.fmean(values[i : i + window]))
            for i in range(0, n - window + 1)
        ]

        if len(moving_means) >= 2:
            volatility = statistics.fmean(
                abs(moving_means[index] - moving_means[index - 1])
                for index in range(1, len(moving_means))
            )
            stability = _clamp(1.0 - volatility)
        else:
            stability = 1.0

        validation_score = _clamp(
            0.45 * separation + 0.30 * compactness + 0.25 * stability
        )

        return {
            "separation": separation,
            "compactness": compactness,
            "stability": stability,
            "validation_score": validation_score,
            "explanation": (
                "Higher validation scores mean the anomaly scores show clearer spread "
                "between low and high sessions while remaining reasonably stable overall."
            ),
        }

    def _percentile(self, sorted_values: list[float], percentile: float) -> float:
        """
        Linear interpolation percentile for deterministic small-sample behavior.
        """
        if not sorted_values:
            return 0.0

        if len(sorted_values) == 1:
            return float(sorted_values[0])

        rank = (len(sorted_values) - 1) * (percentile / 100.0)
        lower = int(rank)
        upper = min(lower + 1, len(sorted_values) - 1)
        fraction = rank - lower
        return float(
            sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction
        )
