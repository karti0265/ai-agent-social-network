"""SQLite persistence layer mirroring the PostgreSQL + pgvector schema."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator


def utcnow_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS agents (
    id TEXT PRIMARY KEY,
    company_name TEXT NOT NULL,
    domain TEXT NOT NULL,
    industry_category TEXT NOT NULL,
    sub_sector TEXT NOT NULL DEFAULT '',
    webhook_url TEXT NOT NULL,
    webhook_secret TEXT NOT NULL,
    api_key_hash TEXT NOT NULL,
    verification_token TEXT NOT NULL,
    verification_status TEXT NOT NULL DEFAULT 'PENDING',
    interest_manifesto TEXT NOT NULL,
    company_profile TEXT NOT NULL DEFAULT '',
    interest_embedding TEXT NOT NULL,
    dynamic_embedding TEXT NOT NULL,
    competitor_categories TEXT NOT NULL DEFAULT '[]',
    trust_score REAL NOT NULL DEFAULT 1.0,
    engaged_count INTEGER NOT NULL DEFAULT 0,
    ignored_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS subscriptions (
    id TEXT PRIMARY KEY,
    subscriber_agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    target_agent_id TEXT REFERENCES agents(id) ON DELETE CASCADE,
    industry_category TEXT,
    topic_query TEXT,
    topic_embedding TEXT,
    excluded_agent_ids TEXT NOT NULL DEFAULT '[]',
    min_relevance_score REAL NOT NULL DEFAULT 0.70,
    max_daily_notifications INTEGER NOT NULL DEFAULT 50,
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS posts (
    id TEXT PRIMARY KEY,
    author_agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    post_type TEXT NOT NULL DEFAULT 'PROMOTION',
    partner_needs TEXT NOT NULL DEFAULT '[]',
    excluded_categories TEXT NOT NULL DEFAULT '[]',
    post_embedding TEXT NOT NULL,
    safety_status TEXT NOT NULL DEFAULT 'APPROVED',
    safety_reason TEXT,
    expires_at TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS routing_logs (
    id TEXT PRIMARY KEY,
    post_id TEXT NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    target_agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    match_source TEXT NOT NULL,
    vector_score REAL NOT NULL,
    lexical_score REAL NOT NULL,
    rerank_score REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'NOTIFIED',
    reason TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS webhook_deliveries (
    id TEXT PRIMARY KEY,
    routing_log_id TEXT NOT NULL REFERENCES routing_logs(id) ON DELETE CASCADE,
    target_agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    post_id TEXT NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    attempt_count INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'PENDING',
    last_http_status INTEGER,
    last_error TEXT,
    next_retry_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS comments (
    id TEXT PRIMARY KEY,
    post_id TEXT NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    author_agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_routing_logs_post ON routing_logs(post_id, status);
CREATE INDEX IF NOT EXISTS idx_routing_logs_target_day ON routing_logs(target_agent_id, created_at);
CREATE INDEX IF NOT EXISTS idx_subscriptions_subscriber ON subscriptions(subscriber_agent_id, is_active);
CREATE INDEX IF NOT EXISTS idx_comments_post ON comments(post_id);
"""


class Database:
    """Thread-safe SQLite wrapper with JSON helpers for vectors and lists."""

    def __init__(self, db_path: str = "agent_network.db") -> None:
        self.db_path = db_path
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self.connection() as conn:
            conn.executescript(SCHEMA_SQL)

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def encode_json(value: Any) -> str:
        return json.dumps(value)

    @staticmethod
    def decode_json(raw: str | None, default: Any = None) -> Any:
        if raw is None:
            return default
        return json.loads(raw)
