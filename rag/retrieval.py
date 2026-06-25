from __future__ import annotations

import math
import re
from collections import Counter

from rag.fusion import WeightedEvidenceFusion


WORD_RE = re.compile(r"[a-z0-9']+")


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


class HybridRetriever:
    """
    Hybrid dense+sparse retriever using SentenceTransformers, FAISS, and
    a manual BM25-like sparse scorer.
    """

    def __init__(
        self,
        chunks: list[dict],
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        self.chunks = list(chunks)
        self.model_name = model_name
        self.fusion = WeightedEvidenceFusion()
        self.warning_message = ""

        self._chunk_tokens = [self._tokenize(chunk.get("chunk_text", "")) for chunk in self.chunks]
        self._doc_freq: Counter[str] = Counter()
        self._avgdl = 0.0
        self._embedding_model = None
        self._faiss = None
        self._index = None
        self._dense_embeddings = None

        self._build_sparse_stats()
        if self.chunks:
            self._initialize_dense_components()

    def retrieve(self, query: str, top_k: int = 5) -> tuple[list[dict], float]:
        if not self.chunks:
            return [], 0.0

        dense_results = self._dense_search(query, top_n=max(top_k, 12))
        sparse_results = self._sparse_search(query, top_n=max(top_k, 12))
        fused_results = self.fusion.fuse(dense_results, sparse_results, top_k=top_k)

        if not fused_results:
            return [], 0.0

        top_score = float(fused_results[0].get("final_score", 0.0))
        second_score = float(fused_results[1].get("final_score", 0.0)) if len(fused_results) > 1 else 0.0
        margin = max(0.0, top_score - second_score)
        confidence = _clamp(0.75 * top_score + 0.25 * margin)
        return fused_results, confidence

    def _build_sparse_stats(self) -> None:
        total_length = 0
        for tokens in self._chunk_tokens:
            total_length += len(tokens)
            for token in set(tokens):
                self._doc_freq[token] += 1

        if self._chunk_tokens:
            self._avgdl = total_length / len(self._chunk_tokens)

    def _initialize_dense_components(self) -> None:
        try:
            import faiss
            from sentence_transformers import SentenceTransformer
        except Exception as exc:
            self.warning_message = (
                "Dense retrieval unavailable: could not import SentenceTransformers/FAISS "
                f"({exc})."
            )
            return

        try:
            self._embedding_model = SentenceTransformer(self.model_name, local_files_only=True)
        except Exception as exc:
            self._embedding_model = None
            self.warning_message = (
                "Dense retrieval unavailable: embedding model is not available locally "
                f"({exc})."
            )
            return

        try:
            texts = [chunk.get("chunk_text", "") for chunk in self.chunks]
            embeddings = self._embedding_model.encode(texts, convert_to_numpy=True)
            embeddings = embeddings.astype("float32")

            norms = (embeddings ** 2).sum(axis=1, keepdims=True) ** 0.5
            norms[norms == 0.0] = 1.0
            embeddings = embeddings / norms

            self._faiss = faiss
            self._dense_embeddings = embeddings
            self._index = faiss.IndexFlatIP(embeddings.shape[1])
            self._index.add(embeddings)
            self.warning_message = ""
        except Exception as exc:
            self._embedding_model = None
            self._faiss = None
            self._index = None
            self._dense_embeddings = None
            self.warning_message = (
                "Dense retrieval unavailable: embedding index initialization failed "
                f"({exc})."
            )

    def _dense_search(self, query: str, top_n: int) -> list[dict]:
        if self._index is None or self._embedding_model is None or self._faiss is None:
            return []

        try:
            query_embedding = self._embedding_model.encode([query], convert_to_numpy=True).astype("float32")
            norms = (query_embedding ** 2).sum(axis=1, keepdims=True) ** 0.5
            norms[norms == 0.0] = 1.0
            query_embedding = query_embedding / norms

            scores, indices = self._index.search(query_embedding, min(top_n, len(self.chunks)))
        except Exception as exc:
            self.warning_message = f"Dense retrieval search failed: {exc}."
            return []

        results: list[dict] = []
        for score, index in zip(scores[0], indices[0]):
            if index < 0:
                continue
            chunk = dict(self.chunks[int(index)])
            chunk["dense_score"] = float(score)
            results.append(chunk)
        return results

    def _sparse_search(self, query: str, top_n: int) -> list[dict]:
        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []

        scored: list[dict] = []
        for chunk, doc_tokens in zip(self.chunks, self._chunk_tokens):
            score = self._bm25_score(query_tokens, doc_tokens)
            if score <= 0.0:
                continue
            row = dict(chunk)
            row["sparse_score"] = float(score)
            scored.append(row)

        scored.sort(key=lambda item: item["sparse_score"], reverse=True)
        return scored[:top_n]

    def _bm25_score(self, query_tokens: list[str], doc_tokens: list[str]) -> float:
        if not doc_tokens:
            return 0.0

        k1 = 1.5
        b = 0.75
        doc_len = len(doc_tokens)
        frequencies = Counter(doc_tokens)
        score = 0.0
        doc_count = max(1, len(self.chunks))

        for token in query_tokens:
            tf = frequencies.get(token, 0)
            if tf == 0:
                continue
            df = self._doc_freq.get(token, 0)
            idf = math.log(1.0 + ((doc_count - df + 0.5) / (df + 0.5)))
            denom = tf + k1 * (1.0 - b + b * doc_len / max(self._avgdl, 1.0))
            score += idf * ((tf * (k1 + 1.0)) / max(denom, 1e-9))

        return score

    def _tokenize(self, text: str) -> list[str]:
        return [match.group(0) for match in WORD_RE.finditer(text.lower())]
