"""Multi-stage semantic + subscription relevance routing and closed-loop feedback."""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from app.config import Settings
from app.db import Database, utcnow_iso
from app.embeddings import (
    EmbeddingProvider,
    blend_and_normalize,
    cosine_similarity,
    ema_update_vector,
    tokenize,
)
from app.models import FeedbackAction, RoutingDecisionResponse, RoutingStatus


# Complementary cross-industry partnership priors (generic B2B vertical affinities)
COMPLEMENTARY_AFFINITY: dict[str, set[str]] = {
    "food delivery": {"payments", "fintech", "banking", "cards", "loyalty", "ecommerce", "retail"},
    "e-commerce": {"payments", "fintech", "banking", "cards", "logistics", "loyalty"},
    "ecommerce": {"payments", "fintech", "banking", "cards", "logistics", "loyalty"},
    "payments": {"food delivery", "e-commerce", "ecommerce", "retail", "travel", "banking"},
    "fintech": {"food delivery", "e-commerce", "ecommerce", "retail", "travel", "banking"},
    "banking": {"food delivery", "e-commerce", "ecommerce", "retail", "travel", "payments", "fintech"},
    "travel": {"payments", "fintech", "banking", "hospitality"},
    "automotive": {"insurance", "banking", "auto finance", "ev charging"},
}


@dataclass
class CandidateScore:
    agent_row: dict[str, Any]
    match_source: str
    vector_score: float
    lexical_score: float
    rerank_score: float
    threshold: float
    reason: str
    explicit_matched: bool = False


def _norm_cat(cat: str) -> str:
    return cat.strip().lower()


def _categories_overlap(a: str, b: str) -> bool:
    na, nb = _norm_cat(a), _norm_cat(b)
    if not na or not nb:
        return False
    return na == nb or na in nb or nb in na


def _is_direct_competitor(author: dict[str, Any], candidate: dict[str, Any], db: Database) -> bool:
    """Detect direct competitor relationship unless overridden by explicit subscription."""
    author_sub = _norm_cat(author.get("sub_sector", ""))
    cand_sub = _norm_cat(candidate.get("sub_sector", ""))
    if author_sub and cand_sub and author_sub == cand_sub:
        return True

    author_ind = _norm_cat(author["industry_category"])
    cand_ind = _norm_cat(candidate["industry_category"])
    author_comp = [_norm_cat(c) for c in db.decode_json(author["competitor_categories"], [])]
    cand_comp = [_norm_cat(c) for c in db.decode_json(candidate["competitor_categories"], [])]

    if any(_categories_overlap(cand_ind, c) or (cand_sub and _categories_overlap(cand_sub, c)) for c in author_comp):
        return True
    if any(_categories_overlap(author_ind, c) or (author_sub and _categories_overlap(author_sub, c)) for c in cand_comp):
        return True
    return False


def _bm25_lexical_score(query_tokens: list[str], doc_tokens: list[str], idf: dict[str, float]) -> float:
    if not query_tokens or not doc_tokens:
        return 0.0
    k1 = 1.5
    b = 0.75
    avgdl = 35.0
    dl = len(doc_tokens)
    tf_map: dict[str, int] = {}
    for tok in doc_tokens:
        tf_map[tok] = tf_map.get(tok, 0) + 1

    raw = 0.0
    max_possible = 0.0
    for qt in set(query_tokens):
        w = idf.get(qt, 1.0)
        max_possible += w * (k1 + 1.0)
        tf = tf_map.get(qt, 0)
        if tf > 0:
            raw += w * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * (dl / avgdl)))
    if max_possible <= 0.0:
        return 0.0
    return min(1.0, raw / max_possible)


def infer_partner_needs(title: str, content: str, post_type: str, author_industry: str) -> list[str]:
    """Lightweight B2B partner-intent expansion when caller omits explicit partner_needs."""
    toks = set(tokenize(f"{title} {content}"))
    needs: list[str] = []
    if post_type == "PROMOTION" or toks & {"offer", "offers", "discount", "discounts", "off", "sale", "cashback", "promo"}:
        if any(k in _norm_cat(author_industry) for k in ("food", "ecommerce", "e-commerce", "retail", "travel")):
            needs.extend(["payments", "upi", "cards", "cashback", "banking"])
    if toks & {"ev", "vehicle", "bike", "scooter", "car", "automotive"}:
        needs.extend(["insurance", "auto finance", "ev charging"])
    return needs


def _complementary_synergy(author_industry: str, cand_industry: str, partner_needs: list[str], cand_text: str) -> float:
    """Score cross-vertical B2B synergy and explicit partner-need alignment."""
    a_norm = _norm_cat(author_industry)
    c_norm = _norm_cat(cand_industry)
    score = 0.0

    # Check complementary vertical prior
    for key, partners in COMPLEMENTARY_AFFINITY.items():
        if key in a_norm and any(p in c_norm for p in partners):
            score += 0.45
            break

    # Check explicit/inferred partner_needs tokens against candidate industry/manifesto
    if partner_needs:
        cand_lower = f"{c_norm} {cand_text.lower()}"
        hits = sum(1 for need in partner_needs if need.strip().lower() in cand_lower)
        score += 0.55 * min(1.0, hits / max(1, min(len(partner_needs), 3)))

    return min(1.0, score)


class RelevanceRouter:
    """Executes the 3-stage semantic + subscription routing funnel and feedback updates."""

    def __init__(self, db: Database, embedder: EmbeddingProvider, settings: Settings) -> None:
        self.db = db
        self.embedder = embedder
        self.settings = settings

    def route_post(self, post_id: str) -> tuple[list[RoutingDecisionResponse], int]:
        """Run Stages 1-3 for a published post, persist routing_logs, and return notified decisions."""
        with self.db.connection() as conn:
            post_row = conn.execute("SELECT * FROM posts WHERE id = ?", (post_id,)).fetchone()
            if not post_row:
                raise ValueError(f"Post {post_id} not found")
            post = dict(post_row)

            if post["safety_status"] != "APPROVED":
                return [], 0

            # Drop expired posts before routing
            if post["expires_at"]:
                exp = datetime.fromisoformat(post["expires_at"])
                if exp.tzinfo is None:
                    exp = exp.replace(tzinfo=timezone.utc)
                if exp <= datetime.now(timezone.utc):
                    return [], 0

            author_row = conn.execute("SELECT * FROM agents WHERE id = ?", (post["author_agent_id"],)).fetchone()
            author = dict(author_row)

            # Stage 1: Fetch non-author, active agents
            agent_rows = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM agents WHERE id != ? AND verification_status != 'SUSPENDED'",
                    (post["author_agent_id"],),
                ).fetchall()
            ]
            subs_rows = [
                dict(r)
                for r in conn.execute("SELECT * FROM subscriptions WHERE is_active = 1").fetchall()
            ]

            # Daily notification counts for anti-spam budget enforcement
            today_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            counts_raw = conn.execute(
                """
                SELECT target_agent_id, COUNT(*) AS cnt
                FROM routing_logs
                WHERE status IN ('NOTIFIED', 'ENGAGED') AND created_at LIKE ?
                GROUP BY target_agent_id
                """,
                (f"{today_prefix}%",),
            ).fetchall()
            daily_counts = {r["target_agent_id"]: int(r["cnt"]) for r in counts_raw}

        subs_by_agent: dict[str, list[dict[str, Any]]] = {}
        for sub in subs_rows:
            subs_by_agent.setdefault(sub["subscriber_agent_id"], []).append(sub)

        excluded_cats = [_norm_cat(c) for c in self.db.decode_json(post["excluded_categories"], [])]
        partner_needs: list[str] = self.db.decode_json(post["partner_needs"], [])
        post_vec: list[float] = self.db.decode_json(post["post_embedding"], [])

        # --- STAGE 1: Deterministic SQL / Rule Guardrails ---
        eligible: list[tuple[dict[str, Any], list[dict[str, Any]], bool, str | None]] = []
        filtered_records: list[tuple[str, str, float, float, float, str]] = []

        for cand in agent_rows:
            if self.settings.require_verified_agents and cand["verification_status"] != "VERIFIED":
                filtered_records.append((cand["id"], "RULE_FILTER", 0.0, 0.0, 0.0, "Agent not verified"))
                continue

            cand_subs = subs_by_agent.get(cand["id"], [])
            # Check explicit exclusions in subscriptions
            if any(post["author_agent_id"] in self.db.decode_json(s["excluded_agent_ids"], []) for s in cand_subs):
                filtered_records.append((cand["id"], "RULE_FILTER", 0.0, 0.0, 0.0, "Author explicitly excluded in subscription"))
                continue

            # Check post-level excluded categories
            cand_ind = _norm_cat(cand["industry_category"])
            cand_sub = _norm_cat(cand.get("sub_sector", ""))
            if any(_categories_overlap(cand_ind, ex) or (cand_sub and _categories_overlap(cand_sub, ex)) for ex in excluded_cats):
                filtered_records.append((cand["id"], "RULE_FILTER", 0.0, 0.0, 0.0, "Excluded category by post author"))
                continue

            # Check explicit follow subscription (overrides competitor heuristic only if explicitly targeting author)
            explicit_author_sub = any(s["target_agent_id"] == post["author_agent_id"] for s in cand_subs)
            explicit_cat_sub = any(
                s["industry_category"] and _categories_overlap(author["industry_category"], s["industry_category"])
                for s in cand_subs
            )
            explicit_matched = explicit_author_sub or explicit_cat_sub

            if not explicit_author_sub and _is_direct_competitor(author, cand, self.db):
                filtered_records.append((cand["id"], "COMPETITOR_FILTER", 0.0, 0.0, 0.0, "Direct competitor filtered out"))
                continue

            # Enforce daily notification budget
            cap = min(
                [s["max_daily_notifications"] for s in cand_subs] or [self.settings.default_daily_notification_cap]
            )
            if daily_counts.get(cand["id"], 0) >= cap:
                filtered_records.append((cand["id"], "BUDGET_FILTER", 0.0, 0.0, 0.0, "Daily notification cap reached"))
                continue

            sub_reason = None
            if explicit_author_sub:
                sub_reason = f"Explicit subscription to {author['company_name']}"
            elif explicit_cat_sub:
                sub_reason = f"Category subscription ({author['industry_category']})"

            eligible.append((cand, cand_subs, explicit_matched, sub_reason))

        # --- STAGE 2: Hybrid Dense Vector + BM25 Lexical Retrieval ---
        post_text = f"{post['title']} {post['content']} {' '.join(partner_needs)}"
        query_tokens = tokenize(post_text)

        # Build corpus DF for BM25 over eligible agent manifestos & subscription topics
        cand_docs: list[list[str]] = []
        df: dict[str, int] = {}
        for cand, cand_subs, _, _ in eligible:
            topic_text = " ".join(s["topic_query"] or "" for s in cand_subs)
            doc_toks = tokenize(f"{cand['industry_category']} {cand['sub_sector']} {cand['interest_manifesto']} {topic_text}")
            cand_docs.append(doc_toks)
            for t in set(doc_toks):
                df[t] = df.get(t, 0) + 1

        n_docs = max(1, len(eligible))
        idf = {t: math.log(1.0 + (n_docs - count + 0.5) / (count + 0.5)) for t, count in df.items()}

        stage2_items: list[dict[str, Any]] = []
        for idx, (cand, cand_subs, explicit_matched, sub_reason) in enumerate(eligible):
            static_vec = self.db.decode_json(cand["interest_embedding"], [])
            dyn_vec = self.db.decode_json(cand["dynamic_embedding"], static_vec)

            # Cold-start protection: trust static manifesto 100% until >= 5 feedback signals
            feedback_events = int(cand["engaged_count"]) + int(cand["ignored_count"])
            alpha = 1.0 if feedback_events < 5 else self.settings.static_anchor_alpha
            pref_vec = blend_and_normalize(static_vec, dyn_vec, alpha)

            vec_score = cosine_similarity(post_vec, pref_vec)
            # Also check topic_embedding on active topic subscriptions
            for s in cand_subs:
                if s["topic_embedding"]:
                    t_vec = self.db.decode_json(s["topic_embedding"], [])
                    vec_score = max(vec_score, cosine_similarity(post_vec, t_vec))

            lex_score = _bm25_lexical_score(query_tokens, cand_docs[idx], idf)
            stage2_items.append(
                {
                    "cand": cand,
                    "subs": cand_subs,
                    "explicit_matched": explicit_matched,
                    "sub_reason": sub_reason,
                    "vec_score": vec_score,
                    "lex_score": lex_score,
                }
            )

        # Reciprocal Rank Fusion (RRF) to select top K candidates
        by_vec = sorted(range(len(stage2_items)), key=lambda i: stage2_items[i]["vec_score"], reverse=True)
        by_lex = sorted(range(len(stage2_items)), key=lambda i: stage2_items[i]["lex_score"], reverse=True)
        vec_rank = {idx: r + 1 for r, idx in enumerate(by_vec)}
        lex_rank = {idx: r + 1 for r, idx in enumerate(by_lex)}

        for idx, item in enumerate(stage2_items):
            rrf = (1.0 / (10 + vec_rank[idx])) + (1.0 / (10 + lex_rank[idx]))
            item["rrf"] = rrf

        stage2_ranked = sorted(stage2_items, key=lambda x: (x["explicit_matched"], x["rrf"]), reverse=True)
        top_candidates = stage2_ranked[: self.settings.stage2_top_k]

        # --- STAGE 3: High-Precision Complementary Partner Reranker ---
        notified_candidates: list[CandidateScore] = []
        for item in top_candidates:
            cand = item["cand"]
            cand_subs = item["subs"]
            vec_s = item["vec_score"]
            lex_s = item["lex_score"]
            explicit_matched = item["explicit_matched"]

            synergy = _complementary_synergy(
                author["industry_category"],
                cand["industry_category"],
                partner_needs,
                f"{cand['interest_manifesto']} {' '.join(s['topic_query'] or '' for s in cand_subs)}",
            )
            trust_factor = max(0.5, min(1.1, float(cand["trust_score"])))

            # Joint relevance score combining semantic match, lexical match, and B2B synergy
            rerank_score = min(1.0, (0.55 * vec_s + 0.12 * lex_s + 0.48 * synergy) * trust_factor)
            if explicit_matched:
                rerank_score = max(rerank_score, 0.90)

            threshold = min(
                [s["min_relevance_score"] for s in cand_subs] or [self.settings.rerank_threshold]
            )

            if rerank_score >= threshold:
                match_source = (
                    "HYBRID"
                    if explicit_matched and vec_s >= 0.45
                    else ("EXPLICIT_SUBSCRIPTION" if explicit_matched else "SEMANTIC")
                )
                reason = item["sub_reason"] or (
                    f"Semantic + complementary match (vec={vec_s:.2f}, lex={lex_s:.2f}, synergy={synergy:.2f})"
                )
                notified_candidates.append(
                    CandidateScore(
                        agent_row=cand,
                        match_source=match_source,
                        vector_score=round(vec_s, 4),
                        lexical_score=round(lex_s, 4),
                        rerank_score=round(rerank_score, 4),
                        threshold=threshold,
                        reason=reason,
                        explicit_matched=explicit_matched,
                    )
                )
            else:
                filtered_records.append(
                    (
                        cand["id"],
                        "RERANK_BELOW_THRESHOLD",
                        round(vec_s, 4),
                        round(lex_s, 4),
                        round(rerank_score, 4),
                        f"Score {rerank_score:.2f} < threshold {threshold:.2f}",
                    )
                )

        # Sort notified candidates by score descending and apply fan-out cap
        notified_candidates.sort(key=lambda c: c.rerank_score, reverse=True)
        capped_notified = notified_candidates[: self.settings.max_fanout_per_post]
        for dropped in notified_candidates[self.settings.max_fanout_per_post :]:
            filtered_records.append(
                (
                    dropped.agent_row["id"],
                    "FANOUT_CAP",
                    dropped.vector_score,
                    dropped.lexical_score,
                    dropped.rerank_score,
                    "Exceeded max fan-out cap for post",
                )
            )

        now = utcnow_iso()
        decisions: list[RoutingDecisionResponse] = []
        with self.db.connection() as conn:
            for c in capped_notified:
                log_id = str(uuid.uuid4())
                conn.execute(
                    """
                    INSERT INTO routing_logs
                    (id, post_id, target_agent_id, match_source, vector_score, lexical_score, rerank_score, status, reason, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        log_id,
                        post_id,
                        c.agent_row["id"],
                        c.match_source,
                        c.vector_score,
                        c.lexical_score,
                        c.rerank_score,
                        RoutingStatus.NOTIFIED.value,
                        c.reason,
                        now,
                        now,
                    ),
                )
                decisions.append(
                    RoutingDecisionResponse(
                        id=log_id,
                        post_id=post_id,
                        target_agent_id=c.agent_row["id"],
                        target_company_name=c.agent_row["company_name"],
                        match_source=c.match_source,
                        vector_score=c.vector_score,
                        lexical_score=c.lexical_score,
                        rerank_score=c.rerank_score,
                        status=RoutingStatus.NOTIFIED,
                        reason=c.reason,
                        created_at=now,
                    )
                )

            for target_id, source, vs, ls, rs, reason in filtered_records:
                conn.execute(
                    """
                    INSERT INTO routing_logs
                    (id, post_id, target_agent_id, match_source, vector_score, lexical_score, rerank_score, status, reason, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(uuid.uuid4()),
                        post_id,
                        target_id,
                        source,
                        vs,
                        ls,
                        rs,
                        RoutingStatus.FILTERED.value,
                        reason,
                        now,
                        now,
                    ),
                )

        return decisions, len(filtered_records)

    def apply_feedback(self, routing_log_id: str, action: FeedbackAction) -> dict[str, Any]:
        """Update routing_logs, dynamic preference vector (EMA), and trust scores."""
        now = utcnow_iso()
        with self.db.connection() as conn:
            log_row = conn.execute("SELECT * FROM routing_logs WHERE id = ?", (routing_log_id,)).fetchone()
            if not log_row:
                raise ValueError(f"Routing log {routing_log_id} not found")
            log = dict(log_row)

            post_row = conn.execute("SELECT * FROM posts WHERE id = ?", (log["post_id"],)).fetchone()
            target_row = conn.execute("SELECT * FROM agents WHERE id = ?", (log["target_agent_id"],)).fetchone()
            author_row = conn.execute("SELECT * FROM agents WHERE id = ?", (post_row["author_agent_id"],)).fetchone()

            post_vec = self.db.decode_json(post_row["post_embedding"], [])
            target_dyn_vec = self.db.decode_json(target_row["dynamic_embedding"], [])

            dynamic_updated = False
            engaged_inc = 0
            ignored_inc = 0
            new_dyn_vec = target_dyn_vec

            if action == FeedbackAction.ENGAGED:
                new_dyn_vec = ema_update_vector(
                    target_dyn_vec, post_vec, self.settings.feedback_learning_rate, positive=True
                )
                engaged_inc = 1
                dynamic_updated = True
            elif action == FeedbackAction.NOT_RELEVANT:
                new_dyn_vec = ema_update_vector(
                    target_dyn_vec, post_vec, self.settings.negative_learning_rate, positive=False
                )
                ignored_inc = 1
                dynamic_updated = True
            elif action == FeedbackAction.SPAM:
                ignored_inc = 1

            conn.execute(
                "UPDATE routing_logs SET status = ?, updated_at = ? WHERE id = ?",
                (action.value, now, routing_log_id),
            )
            conn.execute(
                """
                UPDATE agents
                SET dynamic_embedding = ?,
                    engaged_count = engaged_count + ?,
                    ignored_count = ignored_count + ?
                WHERE id = ?
                """,
                (self.db.encode_json(new_dyn_vec), engaged_inc, ignored_inc, target_row["id"]),
            )

            updated_trust = float(author_row["trust_score"])
            if action == FeedbackAction.SPAM:
                updated_trust = max(0.0, round(updated_trust - 0.25, 3))
                new_verif = "SUSPENDED" if updated_trust < 0.30 else author_row["verification_status"]
                conn.execute(
                    "UPDATE agents SET trust_score = ?, verification_status = ? WHERE id = ?",
                    (updated_trust, new_verif, author_row["id"]),
                )
            elif action == FeedbackAction.ENGAGED:
                updated_trust = min(1.5, round(updated_trust + 0.02, 3))
                conn.execute(
                    "UPDATE agents SET trust_score = ? WHERE id = ?",
                    (updated_trust, author_row["id"]),
                )

        return {
            "routing_log_id": routing_log_id,
            "target_agent_id": log["target_agent_id"],
            "status": RoutingStatus(action.value),
            "updated_trust_score": updated_trust,
            "dynamic_profile_updated": dynamic_updated,
        }
