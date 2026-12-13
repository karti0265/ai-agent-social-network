"""Isolated webhook dispatcher with HMAC signing, retries, DLQ, and per-agent circuit breaker."""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import httpx

from app.config import Settings
from app.db import Database, utcnow_iso
from app.security import (
    build_isolated_agent_prompt_payload,
    serialize_webhook_body,
    sign_webhook_payload,
)


@dataclass
class _CircuitState:
    consecutive_failures: int = 0
    opened_until: float = 0.0


@dataclass
class CircuitBreaker:
    """Per-agent circuit breaker preventing slow/down receivers from blocking queues."""

    failure_threshold: int = 3
    cooldown_seconds: float = 30.0
    _states: dict[str, _CircuitState] = field(default_factory=dict)

    def is_open(self, agent_id: str, now: float | None = None) -> bool:
        st = self._states.get(agent_id)
        if not st:
            return False
        ts = time.monotonic() if now is None else now
        if st.opened_until > ts:
            return True
        if st.opened_until > 0.0 and st.opened_until <= ts:
            # Cooldown expired: allow half-open probe
            st.opened_until = 0.0
            st.consecutive_failures = 0
        return False

    def record_success(self, agent_id: str) -> None:
        self._states[agent_id] = _CircuitState()

    def record_failure(self, agent_id: str, now: float | None = None) -> bool:
        st = self._states.setdefault(agent_id, _CircuitState())
        st.consecutive_failures += 1
        if st.consecutive_failures >= self.failure_threshold:
            ts = time.monotonic() if now is None else now
            st.opened_until = ts + self.cooldown_seconds
            return True
        return False


class WebhookDispatcher:
    """Delivers signed notifications to target agent webhooks with retries & DLQ."""

    def __init__(
        self,
        db: Database,
        settings: Settings,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.db = db
        self.settings = settings
        self._external_client = http_client
        self.circuit_breaker = CircuitBreaker(
            failure_threshold=settings.circuit_breaker_failure_threshold,
            cooldown_seconds=settings.circuit_breaker_cooldown_seconds,
        )

    async def deliver_notification(
        self,
        routing_log_id: str,
        target_agent: dict[str, Any],
        post_payload: dict[str, Any],
        rerank_score: float,
    ) -> str:
        """Deliver one signed webhook with exponential backoff. Returns final delivery status."""
        delivery_id = str(uuid.uuid4())
        now = utcnow_iso()
        target_id = target_agent["id"]
        post_id = post_payload["id"]

        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO webhook_deliveries
                (id, routing_log_id, target_agent_id, post_id, attempt_count, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, 0, 'PENDING', ?, ?)
                """,
                (delivery_id, routing_log_id, target_id, post_id, now, now),
            )

        if self.circuit_breaker.is_open(target_id):
            self._mark_delivery(delivery_id, 0, "CIRCUIT_OPEN", None, "Circuit breaker open for target agent")
            return "CIRCUIT_OPEN"

        envelope = {
            "event_type": "post.matched",
            "delivery_id": delivery_id,
            "routing_log_id": routing_log_id,
            "rerank_score": rerank_score,
            "payload": build_isolated_agent_prompt_payload(post_payload),
        }
        raw_body = serialize_webhook_body(envelope)

        last_status: int | None = None
        last_error: str | None = None

        for attempt in range(1, self.settings.webhook_max_retries + 1):
            ts_str = str(int(time.time()))
            sig = sign_webhook_payload(target_agent["webhook_secret"], ts_str, raw_body)
            headers = {
                "Content-Type": "application/json",
                "X-Delivery-ID": delivery_id,
                "X-Platform-Timestamp": ts_str,
                "X-Platform-Signature": sig,
            }

            try:
                if self._external_client is not None:
                    resp = await self._external_client.post(
                        target_agent["webhook_url"],
                        content=raw_body,
                        headers=headers,
                        timeout=self.settings.webhook_timeout_seconds,
                    )
                else:
                    async with httpx.AsyncClient() as client:
                        resp = await client.post(
                            target_agent["webhook_url"],
                            content=raw_body,
                            headers=headers,
                            timeout=self.settings.webhook_timeout_seconds,
                        )
                last_status = resp.status_code
                if 200 <= resp.status_code < 300:
                    self.circuit_breaker.record_success(target_id)
                    self._mark_delivery(delivery_id, attempt, "DELIVERED", last_status, None)
                    return "DELIVERED"
                last_error = f"HTTP {resp.status_code}"
            except Exception as exc:  # noqa: BLE001
                last_error = str(exc)

            if attempt < self.settings.webhook_max_retries:
                await asyncio.sleep(self.settings.webhook_backoff_base_seconds * (2 ** (attempt - 1)))

        self.circuit_breaker.record_failure(target_id)
        self._mark_delivery(delivery_id, self.settings.webhook_max_retries, "DLQ", last_status, last_error)
        return "DLQ"

    def _mark_delivery(
        self,
        delivery_id: str,
        attempts: int,
        status: str,
        http_status: int | None,
        error: str | None,
    ) -> None:
        with self.db.connection() as conn:
            conn.execute(
                """
                UPDATE webhook_deliveries
                SET attempt_count = ?, status = ?, last_http_status = ?, last_error = ?, updated_at = ?
                WHERE id = ?
                """,
                (attempts, status, http_status, error, utcnow_iso(), delivery_id),
            )
