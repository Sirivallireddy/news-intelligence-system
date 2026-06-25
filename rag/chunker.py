from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Iterable


WORD_RE = re.compile(r"[A-Za-z0-9']+")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass
class _Block:
    text: str
    is_heading: bool = False


class SemanticChunker:
    """
    Sentence-boundary chunker with lightweight semantic grouping.

    This intentionally avoids fixed-token chunking. It groups neighboring
    sentence blocks using lexical similarity so chunk boundaries stay explainable.
    """

    def __init__(
        self,
        min_sentences_per_chunk: int = 2,
        max_sentences_per_chunk: int = 8,
        similarity_threshold: float = 0.18,
    ) -> None:
        self.min_sentences_per_chunk = int(min_sentences_per_chunk)
        self.max_sentences_per_chunk = int(max_sentences_per_chunk)
        self.similarity_threshold = float(similarity_threshold)

    def chunk_article(self, article: dict) -> list[dict]:
        title = str(article.get("title", "")).strip()
        content = str(article.get("content", "") or "").strip()
        article_id = str(article.get("article_id", ""))

        if not content:
            return []

        blocks = self._build_blocks(content)
        chunks: list[list[str]] = []
        current_chunk: list[str] = []
        current_count = 0
        previous_block_text = ""

        for index, block in enumerate(blocks):
            block_sentences = self._split_sentences(block.text)
            if not block_sentences:
                continue

            block_text = " ".join(block_sentences)
            should_split = False
            if current_chunk and not block.is_heading:
                similarity = self._jaccard_similarity(previous_block_text, block_text)
                enough_content = current_count >= self.min_sentences_per_chunk
                too_many_sentences = current_count + len(block_sentences) > self.max_sentences_per_chunk
                should_split = (similarity < self.similarity_threshold and enough_content) or too_many_sentences

            if should_split:
                chunks.append(current_chunk)
                current_chunk = []
                current_count = 0

            current_chunk.extend(block_sentences)
            current_count += len(block_sentences)
            previous_block_text = block_text

            if current_count >= self.max_sentences_per_chunk and index < len(blocks) - 1:
                chunks.append(current_chunk)
                current_chunk = []
                current_count = 0
                previous_block_text = ""

        if current_chunk:
            chunks.append(current_chunk)

        return [
            {
                "chunk_id": self._make_chunk_id(article_id, chunk_index),
                "article_id": article_id,
                "chunk_text": " ".join(sentences).strip(),
                "chunk_index": chunk_index,
                "title": title,
                "source": str(article.get("source", "")),
                "published_at": str(article.get("published_at", "")),
            }
            for chunk_index, sentences in enumerate(chunks)
            if sentences
        ]

    def chunk_articles(self, articles: list[dict]) -> list[dict]:
        chunks: list[dict] = []
        for article in articles:
            chunks.extend(self.chunk_article(article))
        return chunks

    def _build_blocks(self, content: str) -> list[_Block]:
        paragraphs = [paragraph.strip() for paragraph in re.split(r"\n\s*\n", content) if paragraph.strip()]
        blocks: list[_Block] = []
        pending_heading: str | None = None

        for paragraph in paragraphs:
            if self._is_heading(paragraph):
                if pending_heading:
                    blocks.append(_Block(text=pending_heading, is_heading=True))
                pending_heading = paragraph.rstrip(":")
                continue

            text = f"{pending_heading}: {paragraph}" if pending_heading else paragraph
            blocks.append(_Block(text=text, is_heading=False))
            pending_heading = None

        if pending_heading:
            blocks.append(_Block(text=pending_heading, is_heading=True))

        return blocks

    def _split_sentences(self, text: str) -> list[str]:
        text = re.sub(r"\s+", " ", text.strip())
        if not text:
            return []
        sentences = [sentence.strip() for sentence in SENTENCE_RE.split(text) if sentence.strip()]
        return sentences if sentences else [text]

    def _is_heading(self, text: str) -> bool:
        line = text.strip()
        if not line:
            return False

        words = WORD_RE.findall(line)
        if not words:
            return False

        short_line = len(words) <= 10
        ends_with_colon = line.endswith(":")
        title_like = short_line and line == line.title()
        upper_like = short_line and line.upper() == line and any(char.isalpha() for char in line)
        return ends_with_colon or title_like or upper_like

    def _jaccard_similarity(self, left: str, right: str) -> float:
        left_tokens = set(self._tokenize(left))
        right_tokens = set(self._tokenize(right))
        if not left_tokens or not right_tokens:
            return 0.0
        union = left_tokens | right_tokens
        intersection = left_tokens & right_tokens
        return len(intersection) / max(1, len(union))

    def _tokenize(self, text: str) -> Iterable[str]:
        return [match.group(0).lower() for match in WORD_RE.finditer(text)]

    def _make_chunk_id(self, article_id: str, chunk_index: int) -> str:
        digest = hashlib.md5(f"{article_id}:{chunk_index}".encode("utf-8")).hexdigest()[:10]
        return f"{article_id}_chunk_{chunk_index}_{digest}"
