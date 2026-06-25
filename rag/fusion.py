from __future__ import annotations

from typing import Any


class WeightedEvidenceFusion:
    """
    Combines dense and sparse retrieval evidence using normalized scores.

    This is intentionally not Reciprocal Rank Fusion. It uses score evidence,
    a coverage bonus for cross-method agreement, and a small source-balance
    penalty so one article does not dominate the final list.
    """

    def fuse(
        self,
        dense_results: list[dict],
        sparse_results: list[dict],
        top_k: int = 5,
    ) -> list[dict]:
        combined: dict[str, dict[str, Any]] = {}

        dense_norms = self._normalize_scores(dense_results, "dense_score")
        sparse_norms = self._normalize_scores(sparse_results, "sparse_score")

        for item in dense_results:
            chunk_id = item["chunk_id"]
            combined.setdefault(chunk_id, self._base_item(item))
            combined[chunk_id]["dense_score"] = float(item.get("dense_score", 0.0))
            combined[chunk_id]["dense_norm"] = dense_norms.get(chunk_id, 0.0)

        for item in sparse_results:
            chunk_id = item["chunk_id"]
            combined.setdefault(chunk_id, self._base_item(item))
            combined[chunk_id]["sparse_score"] = float(item.get("sparse_score", 0.0))
            combined[chunk_id]["sparse_norm"] = sparse_norms.get(chunk_id, 0.0)

        prelim: list[dict] = []
        for chunk_id, item in combined.items():
            dense_norm = float(item.get("dense_norm", 0.0))
            sparse_norm = float(item.get("sparse_norm", 0.0))
            coverage_bonus = 0.05 if chunk_id in dense_norms and chunk_id in sparse_norms else 0.0
            base_score = 0.55 * dense_norm + 0.40 * sparse_norm + coverage_bonus
            item["coverage_bonus"] = coverage_bonus
            item["base_score"] = base_score
            prelim.append(item)

        prelim.sort(key=lambda row: row["base_score"], reverse=True)

        article_counts: dict[str, int] = {}
        fused: list[dict] = []
        for item in prelim:
            article_id = str(item.get("article_id", ""))
            prior_count = article_counts.get(article_id, 0)
            penalty = 0.03 * max(0, prior_count)
            final_score = max(0.0, item["base_score"] - penalty)

            fused_item = dict(item)
            fused_item["source_balance_penalty"] = penalty
            fused_item["final_score"] = final_score
            fused.append(fused_item)
            article_counts[article_id] = prior_count + 1

        fused.sort(key=lambda row: row["final_score"], reverse=True)
        return fused[: max(0, int(top_k))]

    def _normalize_scores(self, results: list[dict], score_key: str) -> dict[str, float]:
        if not results:
            return {}

        values = [float(item.get(score_key, 0.0)) for item in results]
        min_score = min(values)
        max_score = max(values)

        if max_score == min_score:
            return {item["chunk_id"]: 1.0 for item in results}

        return {
            item["chunk_id"]: (float(item.get(score_key, 0.0)) - min_score) / (max_score - min_score)
            for item in results
        }

    def _base_item(self, item: dict) -> dict[str, Any]:
        return {
            "chunk_id": item["chunk_id"],
            "chunk_text": item.get("chunk_text", ""),
            "title": item.get("title", ""),
            "source": item.get("source", ""),
            "article_id": item.get("article_id", ""),
            "published_at": item.get("published_at", ""),
            "dense_norm": 0.0,
            "sparse_norm": 0.0,
        }
