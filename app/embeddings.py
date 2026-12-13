"""Embedding providers and vector math for semantic routing and feedback updates."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

import httpx
import numpy as np


TOKEN_RE = re.compile(r"[a-z0-9]+")

# Domain concept clusters give the offline embedder true cross-term semantic recall
# (e.g. "Diwali delivery discount" <-> "festive merchant cashback & UPI offers")
# while still preserving lexical feature hashing in the remaining dimensions.
CONCEPT_CLUSTERS: list[tuple[str, set[str]]] = [
    ("food_delivery", {"food", "delivery", "restaurant", "dining", "meal", "order", "orders", "grocery", "qcommerce", "swiggy", "zomato"}),
    ("festive_promo", {"diwali", "festive", "festival", "holiday", "offer", "offers", "discount", "discounts", "off", "sale", "promo", "promotion", "deal"}),
    ("payments_upi", {"upi", "payment", "payments", "pay", "wallet", "cashback", "fintech", "checkout", "transaction", "transactions", "rupay", "phonepe"}),
    ("banking_cards", {"bank", "banking", "card", "cards", "credit", "debit", "emi", "hdfc", "icici", "sbi", "rewards", "loyalty"}),
    ("ecommerce_retail", {"ecommerce", "commerce", "retail", "shopping", "merchant", "merchants", "marketplace", "flipkart", "amazon", "store", "cart"}),
    ("automotive_mobility", {"auto", "automotive", "vehicle", "vehicles", "car", "cars", "bike", "motorcycle", "scooter", "ev", "bajaj", "dealer", "manufacturing"}),
    ("travel_hospitality", {"travel", "flight", "flights", "hotel", "hotels", "booking", "airline", "cab", "ride", "trip"}),
    ("b2b_saas_cloud", {"saas", "cloud", "api", "enterprise", "software", "ai", "infrastructure", "b2b", "sdk"}),
    ("partnership_intent", {"partner", "partnership", "partnerships", "cobrand", "co-brand", "tieup", "sponsor", "campaign", "collab", "collaboration"}),
]


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class EmbeddingProvider(Protocol):
    dim: int

    def embed(self, text: str) -> list[float]:
        ...


class LocalSemanticEmbedder:
    """Deterministic offline dense embedder combining concept clusters + n-gram hashing."""

    def __init__(self, dim: int = 128) -> None:
        if dim < 32:
            raise ValueError("Embedding dimension must be at least 32")
        self.dim = dim
        self._concept_slots = len(CONCEPT_CLUSTERS)
        self._hash_dim = dim - self._concept_slots

    def _hash_bucket(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        raw = int.from_bytes(digest, "little")
        idx = self._concept_slots + (raw % self._hash_dim)
        sign = 1.0 if ((raw >> 31) & 1) == 0 else -1.0
        return idx, sign

    def embed(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float64)
        tokens = tokenize(text)
        if not tokens:
            return vec.tolist()

        token_set = set(tokens)
        # 1. Semantic concept activations (weighted higher for cross-domain matching)
        for slot_idx, (_, keywords) in enumerate(CONCEPT_CLUSTERS):
            overlap = sum(1 for tok in tokens if tok in keywords)
            if overlap > 0:
                vec[slot_idx] += 3.5 * math.sqrt(overlap)

        # 2. Unigram + bigram + char-trigram hashing for fine-grained precision
        for tok in tokens:
            idx, sign = self._hash_bucket(f"w:{tok}")
            vec[idx] += 0.45 * sign
            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    cidx, csign = self._hash_bucket(f"c:{tok[i:i+3]}")
                    vec[cidx] += 0.15 * csign

        for i in range(len(tokens) - 1):
            bidx, bsign = self._hash_bucket(f"b:{tokens[i]}_{tokens[i+1]}")
            vec[bidx] += 0.50 * bsign

        # Bonus weight for unique token density on concept clusters
        if len(token_set) > 0:
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                vec /= norm
        return vec.tolist()


class OpenAIEmbedder:
    """Optional OpenAI embedding provider (used when OPENAI_API_KEY is set)."""

    def __init__(self, api_key: str, model: str = "text-embedding-3-small", dim: int = 1536) -> None:
        self.api_key = api_key
        self.model = model
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        resp = httpx.post(
            "https://api.openai.com/v1/embeddings",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "input": text},
            timeout=10.0,
        )
        resp.raise_for_status()
        vec = np.array(resp.json()["data"][0]["embedding"], dtype=np.float64)
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec.tolist()


class GeminiEmbedder:
    """Optional Google Gemini embedding provider (used when GEMINI_API_KEY is set)."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-001",
        dim: int = 768,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.dim = dim
        self._client = http_client

    def embed(self, text: str) -> list[float]:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:embedContent"
        payload = {
            "model": f"models/{self.model}",
            "content": {"parts": [{"text": text}]},
            "outputDimensionality": self.dim,
        }
        headers = {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}
        if self._client is not None:
            resp = self._client.post(url, headers=headers, json=payload, timeout=10.0)
        else:
            resp = httpx.post(url, headers=headers, json=payload, timeout=10.0)
        resp.raise_for_status()
        vec = np.array(resp.json()["embedding"]["values"], dtype=np.float64)
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec.tolist()


def cosine_similarity(a: list[float], b: list[float]) -> float:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na == 0.0 or nb == 0.0:
        return 0.0
    score = float(np.dot(va, vb) / (na * nb))
    # Clamp to [0, 1] for non-negative relevance scoring
    return max(0.0, min(1.0, score))


def blend_and_normalize(static_vec: list[float], dynamic_vec: list[float], alpha: float) -> list[float]:
    vs = np.asarray(static_vec, dtype=np.float64)
    vd = np.asarray(dynamic_vec, dtype=np.float64)
    blended = alpha * vs + (1.0 - alpha) * vd
    norm = float(np.linalg.norm(blended))
    if norm > 0:
        blended /= norm
    return blended.tolist()


def ema_update_vector(
    current_vec: list[float],
    target_vec: list[float],
    learning_rate: float,
    positive: bool = True,
) -> list[float]:
    """Shift dynamic preference vector toward (+) or away from (-) a post embedding."""
    vc = np.asarray(current_vec, dtype=np.float64)
    vt = np.asarray(target_vec, dtype=np.float64)
    if positive:
        updated = (1.0 - learning_rate) * vc + learning_rate * vt
    else:
        updated = vc - learning_rate * vt
    norm = float(np.linalg.norm(updated))
    if norm > 0:
        updated /= norm
    else:
        return current_vec
    return updated.tolist()
