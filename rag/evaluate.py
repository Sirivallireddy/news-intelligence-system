from __future__ import annotations

import re

from rag.guardrails import ABSTENTION_ANSWER


ASCII_ABSTENTION_ANSWER = "I don't know based on the ingested articles."


class RAGEvaluator:
    """
    Label-free evaluator for retrieval-grounded answers.

    The metrics are lexical and deterministic so they are easy to explain in an
    interview without depending on another model as a judge.
    """

    def evaluate(self, query: str, answer: str, retrieved_chunks: list[dict]) -> dict:
        query_tokens = set(self._tokenize(query))
        context_texts = [chunk.get("chunk_text", "") for chunk in retrieved_chunks]
        context_tokens = set()
        for text in context_texts:
            context_tokens.update(self._tokenize(text))

        relevance = self._overlap_ratio(query_tokens, context_tokens)

        if answer.strip() in {ABSTENTION_ANSWER, ASCII_ABSTENTION_ANSWER}:
            faithfulness = 1.0
        else:
            answer_sentences = self._split_sentences(answer)
            if not answer_sentences:
                faithfulness = 0.0
            else:
                supports = []
                for sentence in answer_sentences:
                    sentence_tokens = set(self._tokenize(sentence))
                    best_support = 0.0
                    for chunk in retrieved_chunks:
                        chunk_tokens = set(self._tokenize(chunk.get("chunk_text", "")))
                        best_support = max(best_support, self._overlap_ratio(sentence_tokens, chunk_tokens))
                    supports.append(best_support)
                faithfulness = sum(supports) / max(1, len(supports))

        covered = 0
        for chunk in retrieved_chunks:
            chunk_tokens = set(self._tokenize(chunk.get("chunk_text", "")))
            if query_tokens & chunk_tokens:
                covered += 1
        context_coverage = covered / max(1, len(retrieved_chunks)) if retrieved_chunks else 0.0

        quality_score = max(0.0, min(1.0, 0.35 * relevance + 0.40 * faithfulness + 0.25 * context_coverage))
        explanation = (
            f"Relevance={relevance:.2f}, faithfulness={faithfulness:.2f}, "
            f"context_coverage={context_coverage:.2f}. Higher quality means the answer "
            f"is better supported by retrieved evidence."
        )

        return {
            "relevance": relevance,
            "faithfulness": faithfulness,
            "context_coverage": context_coverage,
            "quality_score": quality_score,
            "explanation": explanation,
        }

    def _split_sentences(self, text: str) -> list[str]:
        return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text or "") if part.strip()]

    def _tokenize(self, text: str) -> list[str]:
        return re.findall(r"[a-z0-9']+", (text or "").lower())

    def _overlap_ratio(self, left_tokens: set[str], right_tokens: set[str]) -> float:
        if not left_tokens or not right_tokens:
            return 0.0
        overlap = len(left_tokens & right_tokens)
        return overlap / max(1, len(left_tokens))
