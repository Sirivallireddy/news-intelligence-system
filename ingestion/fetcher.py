import hashlib
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

from ingestion.storage import NewsStorage


def _safe_article_id(title: str, url: str, published_at: str) -> str:
    raw = f"{title}|{url}|{published_at}".encode("utf-8", errors="ignore")
    return hashlib.sha256(raw).hexdigest()[:24]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _now_ms() -> int:
    return int(time.time() * 1000)


def _clean_content(article: Dict[str, Any]) -> str:
    """
    NewsAPI often gives partial content in free tier.
    We combine title, description, and content so RAG still has useful text.
    """
    parts = [
        article.get("title") or "",
        article.get("description") or "",
        article.get("content") or "",
    ]
    text = "\n\n".join(part.strip() for part in parts if part and part.strip())
    return text.strip()


class NewsAPIFetcher:
    """
    Fetches live news from NewsAPI and stores articles in SQLite.
    Each stored article also creates a reading event so ingestion is connected
    to the anomaly pipeline.
    """

    def __init__(self, storage: NewsStorage):
        load_dotenv()
        self.storage = storage
        self.api_key = os.getenv("NEWSAPI_KEY", "").strip()
        self.country = os.getenv("NEWSAPI_COUNTRY", "in").strip()
        self.category = os.getenv("NEWSAPI_CATEGORY", "technology").strip()

    def fetch_top_headlines(self, page_size: int = 20) -> List[Dict[str, Any]]:
        if not self.api_key or self.api_key == "your_newsapi_key_here":
            print("[fetcher] NEWSAPI_KEY missing. Skipping live fetch.")
            return []

        try:
            import requests
        except ImportError:
            print("[fetcher] requests not installed. Run: pip install requests python-dotenv")
            return []

        url = "https://newsapi.org/v2/top-headlines"
        params = {
            "apiKey": self.api_key,
            "country": self.country,
            "category": self.category,
            "pageSize": page_size,
        }

        response = requests.get(url, params=params, timeout=15)
        response.raise_for_status()
        payload = response.json()

        if payload.get("status") != "ok":
            print(f"[fetcher] NewsAPI returned non-ok response: {payload}")
            return []

        return payload.get("articles", [])

    def fetch_and_store(self, page_size: int = 20) -> int:
        articles = self.fetch_top_headlines(page_size=page_size)
        stored = 0
        fetch_session_id = f"newsapi_fetch_{int(time.time() // 300)}"
        timestamp_ms = _now_ms()

        for item in articles:
            title = item.get("title") or "Untitled"
            url = item.get("url") or ""
            published_at = item.get("publishedAt") or ""
            content = _clean_content(item)

            if not content:
                continue

            article_id = _safe_article_id(title, url, published_at)
            source_obj = item.get("source") or {}
            source = source_obj.get("name") or "Unknown"

            article = {
                "article_id": article_id,
                "title": title,
                "content": content,
                "source": source,
                "url": url,
                "published_at": published_at,
                "fetched_at": _now_iso(),
            }

            self.storage.upsert_article(article)

            # PDF requirement: each article fetch is treated as a reading session event.
            self.storage.insert_reading_event(
                session_id=fetch_session_id,
                article_id=article_id,
                event_name="page_view",
                timestamp_ms=timestamp_ms,
                is_synthetic=False,
            )

            stored += 1

        print(f"[fetcher] Stored {stored} live articles.")
        return stored


def seed_demo_articles(storage: NewsStorage) -> int:
    """
    Fallback data so the project runs without NewsAPI during demo/interview.
    This keeps the system locally runnable from python main.py.
    """
    now = _now_iso()

    demo_articles = [
        {
            "article_id": "demo_ai_regulation_001",
            "title": "Governments discuss new AI regulation frameworks",
            "content": (
                "Governments are discussing new AI regulation frameworks focused on transparency, "
                "model risk management, privacy, and safety testing. Policy teams are debating how "
                "companies should document training data, evaluate high-risk models, and report major "
                "incidents. Experts say the biggest challenge is balancing innovation with public trust."
            ),
            "source": "Demo News",
            "url": "",
            "published_at": now,
            "fetched_at": now,
        },
        {
            "article_id": "demo_climate_001",
            "title": "Climate reports highlight extreme weather and renewable energy growth",
            "content": (
                "Climate coverage today is focused on extreme weather, renewable energy investment, "
                "and global emission targets. Several reports highlight heat waves, flooding risks, "
                "and the need for faster clean energy deployment. Analysts say climate adaptation is "
                "becoming a major policy priority."
            ),
            "source": "Demo Climate Desk",
            "url": "",
            "published_at": now,
            "fetched_at": now,
        },
        {
            "article_id": "demo_cybersecurity_001",
            "title": "Cybersecurity teams warn about automated bot traffic",
            "content": (
                "Cybersecurity researchers are warning about automated bot traffic that mimics normal "
                "user behavior. Bot sessions often show unusually high event rates, repeated clicks, "
                "low dwell time, and low article diversity. Detection systems are increasingly using "
                "behavioral anomaly scores to reduce abuse."
            ),
            "source": "Demo Security",
            "url": "",
            "published_at": now,
            "fetched_at": now,
        },
        {
            "article_id": "demo_markets_001",
            "title": "Technology stocks move after chip demand update",
            "content": (
                "Technology stocks moved after analysts reported strong demand for AI chips and cloud "
                "infrastructure. Investors are watching hardware supply chains, data center spending, "
                "and enterprise AI adoption. Market analysts say growth expectations remain sensitive "
                "to interest rates and earnings forecasts."
            ),
            "source": "Demo Markets",
            "url": "",
            "published_at": now,
            "fetched_at": now,
        },
    ]

    for article in demo_articles:
        storage.upsert_article(article)

    print(f"[fetcher] Seeded {len(demo_articles)} demo articles.")
    return len(demo_articles)