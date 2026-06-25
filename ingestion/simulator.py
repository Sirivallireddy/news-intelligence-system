import random
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

from ingestion.storage import NewsStorage


EVENT_NAMES = ["page_view", "scroll", "click"]


@dataclass
class SimulatedEvent:
    session_id: str
    article_id: str
    event_name: str
    timestamp_ms: int
    is_bot: bool


class ReadingSessionSimulator:
    """
    Generates human-like and bot-like reading sessions.

    We do not use labels for the anomaly model.
    The is_bot flag is only for simulation explanation and optional debugging,
    not for training the scorer.
    """

    def __init__(self, storage: NewsStorage, seed: int = 42):
        self.storage = storage
        self.random = random.Random(seed)

    def _article_ids(self) -> List[str]:
        articles = self.storage.get_articles(limit=100)
        return [article["article_id"] for article in articles]

    def generate_human_session(
        self,
        session_id: str,
        start_ms: int,
        article_ids: List[str],
        min_events: int = 8,
        max_events: int = 25,
    ) -> List[SimulatedEvent]:
        """
        Human-like behavior:
        - slower event rate
        - more scrolls than clicks
        - natural pauses
        - reads 1 to 4 articles
        - moderate inter-event variation
        """
        n_events = self.random.randint(min_events, max_events)
        chosen_articles = self.random.sample(
            article_ids,
            k=min(len(article_ids), self.random.randint(1, min(4, len(article_ids)))),
        )

        events: List[SimulatedEvent] = []
        current_ms = start_ms

        current_article = self.random.choice(chosen_articles)
        events.append(
            SimulatedEvent(session_id, current_article, "page_view", current_ms, False)
        )

        for _ in range(n_events - 1):
            # Humans pause between actions.
            current_ms += self.random.randint(3_000, 45_000)

            # Sometimes move to another article.
            if self.random.random() < 0.18:
                current_article = self.random.choice(chosen_articles)
                event_name = "page_view"
            else:
                event_name = self.random.choices(
                    ["scroll", "click", "page_view"],
                    weights=[0.72, 0.18, 0.10],
                    k=1,
                )[0]

            events.append(
                SimulatedEvent(session_id, current_article, event_name, current_ms, False)
            )

        return events

    def generate_bot_session(
        self,
        session_id: str,
        start_ms: int,
        article_ids: List[str],
        min_events: int = 25,
        max_events: int = 70,
    ) -> List[SimulatedEvent]:
        """
        Bot-like behavior:
        - very high event rate
        - repeated clicking/page views
        - low dwell time
        - bursty inter-event timing
        - sometimes jumps across many articles
        """
        n_events = self.random.randint(min_events, max_events)

        # Some bots hammer one article; others scan many.
        if self.random.random() < 0.55:
            chosen_articles = [self.random.choice(article_ids)]
        else:
            chosen_articles = self.random.sample(
                article_ids,
                k=min(len(article_ids), self.random.randint(2, len(article_ids))),
            )

        events: List[SimulatedEvent] = []
        current_ms = start_ms

        for i in range(n_events):
            if i == 0:
                event_name = "page_view"
            else:
                event_name = self.random.choices(
                    ["page_view", "scroll", "click"],
                    weights=[0.25, 0.10, 0.65],
                    k=1,
                )[0]

            current_article = self.random.choice(chosen_articles)

            # Bot bursts: mostly sub-second hammering with occasional small pauses.
            if i > 0:
                if self.random.random() < 0.88:
                    current_ms += self.random.randint(20, 500)
                else:
                    current_ms += self.random.randint(800, 2_500)

            events.append(
                SimulatedEvent(session_id, current_article, event_name, current_ms, True)
            )

        return events

    def inject_out_of_order_arrival(
        self,
        events: List[SimulatedEvent],
        bounded_late_probability: float = 0.12,
        very_late_probability: float = 0.03,
    ) -> List[SimulatedEvent]:
        """
        Simulates real systems where some events arrive late.

        Bounded-late events are delayed by up to 120 seconds.
        Very-late events are delayed by 180 to 300 seconds.
        The scorer will fully handle bounded late events and penalize older ones.
        """
        arrival_pairs: List[Tuple[int, SimulatedEvent]] = []

        for event in events:
            arrival_ms = event.timestamp_ms

            r = self.random.random()
            if r < very_late_probability:
                arrival_ms += self.random.randint(180_000, 300_000)
            elif r < very_late_probability + bounded_late_probability:
                arrival_ms += self.random.randint(1_000, 120_000)

            arrival_pairs.append((arrival_ms, event))

        arrival_pairs.sort(key=lambda pair: pair[0])
        return [event for _, event in arrival_pairs]

    def generate_mixed_sessions(
        self,
        human_sessions: int = 6,
        bot_sessions: int = 3,
    ) -> Dict[str, int]:
        article_ids = self._article_ids()
        if not article_ids:
            raise RuntimeError("No articles found. Seed or fetch articles before simulation.")

        now_ms = int(time.time() * 1000)
        all_events: List[SimulatedEvent] = []

        for i in range(human_sessions):
            session_id = f"human_session_{i + 1}"
            start_ms = now_ms + i * 30_000
            events = self.generate_human_session(session_id, start_ms, article_ids)
            all_events.extend(events)

        for i in range(bot_sessions):
            session_id = f"bot_session_{i + 1}"
            start_ms = now_ms + (human_sessions + i) * 30_000
            events = self.generate_bot_session(session_id, start_ms, article_ids)
            all_events.extend(events)

        arrival_order = self.inject_out_of_order_arrival(all_events)

        for event in arrival_order:
            self.storage.insert_reading_event(
                session_id=event.session_id,
                article_id=event.article_id,
                event_name=event.event_name,
                timestamp_ms=event.timestamp_ms,
                is_synthetic=True,
            )

        human_events = sum(1 for event in all_events if not event.is_bot)
        bot_events = sum(1 for event in all_events if event.is_bot)

        print(
            f"[simulator] Stored {len(all_events)} synthetic events "
            f"({human_events} human-like, {bot_events} bot-like)."
        )

        return {
            "total_events": len(all_events),
            "human_events": human_events,
            "bot_events": bot_events,
            "human_sessions": human_sessions,
            "bot_sessions": bot_sessions,
        }
