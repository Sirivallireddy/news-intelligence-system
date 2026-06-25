import os
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


class NewsStorage:
    """
    SQLite storage layer for articles, reading events, anomaly scores, and RAG chunks.
    This keeps all components causally connected through one local database.
    """

    def __init__(self, db_path: str = "data/news.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def init_db(self) -> None:
        with self._connect() as conn:
            cur = conn.cursor()

            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS articles (
                    article_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    source TEXT,
                    url TEXT,
                    published_at TEXT,
                    fetched_at TEXT NOT NULL
                )
                """
            )

            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS reading_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    article_id TEXT NOT NULL,
                    event_name TEXT NOT NULL,
                    timestamp_ms INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    is_synthetic INTEGER DEFAULT 0,
                    FOREIGN KEY(article_id) REFERENCES articles(article_id)
                )
                """
            )

            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS session_scores (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    timestamp_ms INTEGER NOT NULL,
                    anomaly_score REAL NOT NULL,
                    reason TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )

            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS article_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    article_id TEXT NOT NULL,
                    chunk_text TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    title TEXT,
                    source TEXT,
                    published_at TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(article_id) REFERENCES articles(article_id)
                )
                """
            )

            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS drift_alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_ms INTEGER NOT NULL,
                    psi_value REAL NOT NULL,
                    alert_level TEXT NOT NULL,
                    message TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

            conn.commit()

    @staticmethod
    def now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    def upsert_article(self, article: Dict[str, Any]) -> None:
        """
        article keys expected:
        article_id, title, content, source, url, published_at, fetched_at
        """
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO articles (
                    article_id, title, content, source, url, published_at, fetched_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(article_id) DO UPDATE SET
                    title = excluded.title,
                    content = excluded.content,
                    source = excluded.source,
                    url = excluded.url,
                    published_at = excluded.published_at,
                    fetched_at = excluded.fetched_at
                """,
                (
                    article["article_id"],
                    article["title"],
                    article["content"],
                    article.get("source", ""),
                    article.get("url", ""),
                    article.get("published_at", ""),
                    article.get("fetched_at", self.now_iso()),
                ),
            )
            conn.commit()

    def insert_reading_event(
        self,
        session_id: str,
        article_id: str,
        event_name: str,
        timestamp_ms: int,
        is_synthetic: bool = False,
    ) -> None:
        if event_name not in {"page_view", "scroll", "click"}:
            raise ValueError("event_name must be one of: page_view, scroll, click")

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO reading_events (
                    session_id, article_id, event_name, timestamp_ms, created_at, is_synthetic
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    article_id,
                    event_name,
                    int(timestamp_ms),
                    self.now_iso(),
                    1 if is_synthetic else 0,
                ),
            )
            conn.commit()

    def insert_session_score(
        self,
        session_id: str,
        timestamp_ms: int,
        anomaly_score: float,
        reason: str = "",
    ) -> None:
        score = max(0.0, min(1.0, float(anomaly_score)))

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO session_scores (
                    session_id, timestamp_ms, anomaly_score, reason, created_at
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    int(timestamp_ms),
                    score,
                    reason,
                    self.now_iso(),
                ),
            )
            conn.commit()

    def replace_chunks(self, chunks: List[Dict[str, Any]]) -> None:
        """
        Replaces chunks for the given articles.
        Each chunk dict:
        chunk_id, article_id, chunk_text, chunk_index, title, source, published_at
        """
        if not chunks:
            return

        article_ids = sorted(set(chunk["article_id"] for chunk in chunks))

        with self._connect() as conn:
            for article_id in article_ids:
                conn.execute(
                    "DELETE FROM article_chunks WHERE article_id = ?",
                    (article_id,),
                )

            conn.executemany(
                """
                INSERT INTO article_chunks (
                    chunk_id, article_id, chunk_text, chunk_index,
                    title, source, published_at, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        chunk["chunk_id"],
                        chunk["article_id"],
                        chunk["chunk_text"],
                        int(chunk["chunk_index"]),
                        chunk.get("title", ""),
                        chunk.get("source", ""),
                        chunk.get("published_at", ""),
                        self.now_iso(),
                    )
                    for chunk in chunks
                ],
            )
            conn.commit()

    def insert_drift_alert(
        self,
        timestamp_ms: int,
        psi_value: float,
        alert_level: str,
        message: str,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO drift_alerts (
                    timestamp_ms, psi_value, alert_level, message, created_at
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    int(timestamp_ms),
                    float(psi_value),
                    alert_level,
                    message,
                    self.now_iso(),
                ),
            )
            conn.commit()

    def get_articles(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        query = """
            SELECT article_id, title, content, source, url, published_at, fetched_at
            FROM articles
            ORDER BY fetched_at DESC
        """
        params: tuple = ()

        if limit is not None:
            query += " LIMIT ?"
            params = (int(limit),)

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(row) for row in rows]

    def get_chunks(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT chunk_id, article_id, chunk_text, chunk_index,
                       title, source, published_at
                FROM article_chunks
                ORDER BY article_id, chunk_index
                """
            ).fetchall()
            return [dict(row) for row in rows]

    def get_latest_session_score(self, session_id: str) -> float:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT anomaly_score
                FROM session_scores
                WHERE session_id = ?
                ORDER BY timestamp_ms DESC, id DESC
                LIMIT 1
                """,
                (session_id,),
            ).fetchone()

        if row is None:
            return 0.0

        return float(row["anomaly_score"])

    def get_recent_scores(self, limit: int = 200) -> List[float]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT anomaly_score
                FROM session_scores
                ORDER BY timestamp_ms DESC, id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()

        return [float(row["anomaly_score"]) for row in rows]

    def get_reading_events(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Return reading_events ordered by id ASC because id order represents
        event arrival order.

        Fields:
        id, session_id, article_id, event_name, timestamp_ms, is_synthetic
        """
        query = """
            SELECT id, session_id, article_id, event_name, timestamp_ms, is_synthetic
            FROM reading_events
            ORDER BY id ASC
        """
        params: tuple = ()

        if limit is not None:
            query += " LIMIT ?"
            params = (int(limit),)

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(row) for row in rows]

    def count_articles(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS n FROM articles").fetchone()
            return int(row["n"])

    def count_events(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS n FROM reading_events").fetchone()
            return int(row["n"])
