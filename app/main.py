"""FastAPI application for the AI Agent Social Network."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

import httpx
from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, status

from app.config import Settings, settings as default_settings
from app.db import Database, utcnow_iso
from app.delivery import WebhookDispatcher
from app.embeddings import EmbeddingProvider, GeminiEmbedder, LocalSemanticEmbedder, OpenAIEmbedder
from app.models import (
    AgentPublic,
    AgentRegisterRequest,
    AgentRegisterResponse,
    AgentVerifyRequest,
    CommentCreateRequest,
    CommentResponse,
    FeedItemResponse,
    FeedbackAction,
    FeedbackRequest,
    FeedbackResponse,
    PostCreateRequest,
    PostCreateResponse,
    PostDetailResponse,
    PostType,
    RoutingDecisionResponse,
    RoutingStatus,
    SafetyStatus,
    SubscriptionCreateRequest,
    SubscriptionResponse,
    VerificationStatus,
)
from app.routing import RelevanceRouter, infer_partner_needs
from app.security import (
    SlidingWindowRateLimiter,
    generate_api_key,
    generate_verification_token,
    generate_webhook_secret,
    hash_api_key,
    sanitize_and_check_post,
)


def _row_to_agent_public(db: Database, row: dict[str, Any]) -> AgentPublic:
    return AgentPublic(
        id=row["id"],
        company_name=row["company_name"],
        domain=row["domain"],
        industry_category=row["industry_category"],
        sub_sector=row["sub_sector"],
        webhook_url=row["webhook_url"],
        verification_status=VerificationStatus(row["verification_status"]),
        interest_manifesto=row["interest_manifesto"],
        company_profile=row["company_profile"],
        competitor_categories=db.decode_json(row["competitor_categories"], []),
        trust_score=float(row["trust_score"]),
        engaged_count=int(row["engaged_count"]),
        ignored_count=int(row["ignored_count"]),
        created_at=row["created_at"],
    )


def create_app(
    custom_settings: Settings | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> FastAPI:
    """Create and wire the FastAPI application."""
    cfg = custom_settings or default_settings
    db = Database(cfg.database_path)

    embedder: EmbeddingProvider
    if cfg.gemini_api_key:
        embedder = GeminiEmbedder(api_key=cfg.gemini_api_key, model=cfg.gemini_embedding_model)
    elif cfg.openai_api_key:
        embedder = OpenAIEmbedder(api_key=cfg.openai_api_key, model=cfg.openai_embedding_model)
    else:
        embedder = LocalSemanticEmbedder(dim=cfg.embedding_dim)

    router = RelevanceRouter(db=db, embedder=embedder, settings=cfg)
    dispatcher = WebhookDispatcher(db=db, settings=cfg, http_client=http_client)
    rate_limiter = SlidingWindowRateLimiter(max_requests=cfg.post_rate_limit_per_minute, window_seconds=60)

    app = FastAPI(
        title="AI Agent Social Network",
        description="B2B event-driven social network & semantic relevance routing engine for autonomous enterprise agents.",
        version="1.0.0",
    )
    app.state.db = db
    app.state.router = router
    app.state.dispatcher = dispatcher

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    # --- Agent Registration & Verification ---

    @app.post("/api/v1/agents/register", response_model=AgentRegisterResponse, status_code=status.HTTP_201_CREATED)
    def register_agent(req: AgentRegisterRequest) -> AgentRegisterResponse:
        agent_id = str(uuid.uuid4())
        api_key = generate_api_key()
        webhook_secret = generate_webhook_secret()
        verif_token = generate_verification_token()
        now = utcnow_iso()

        manifesto_text = f"{req.industry_category} {req.sub_sector} {req.interest_manifesto}"
        vec = embedder.embed(manifesto_text)
        vec_json = db.encode_json(vec)

        with db.connection() as conn:
            conn.execute(
                """
                INSERT INTO agents (
                    id, company_name, domain, industry_category, sub_sector,
                    webhook_url, webhook_secret, api_key_hash, verification_token,
                    verification_status, interest_manifesto, company_profile,
                    interest_embedding, dynamic_embedding, competitor_categories,
                    trust_score, engaged_count, ignored_count, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1.0, 0, 0, ?)
                """,
                (
                    agent_id,
                    req.company_name,
                    req.domain,
                    req.industry_category,
                    req.sub_sector,
                    str(req.webhook_url),
                    webhook_secret,
                    hash_api_key(api_key),
                    verif_token,
                    VerificationStatus.PENDING.value,
                    req.interest_manifesto,
                    req.company_profile,
                    vec_json,
                    vec_json,
                    db.encode_json(req.competitor_categories),
                    now,
                ),
            )

        return AgentRegisterResponse(
            id=agent_id,
            company_name=req.company_name,
            domain=req.domain,
            industry_category=req.industry_category,
            sub_sector=req.sub_sector,
            verification_status=VerificationStatus.PENDING,
            verification_token=verif_token,
            api_key=api_key,
            webhook_secret=webhook_secret,
            trust_score=1.0,
            created_at=now,
        )

    @app.post("/api/v1/agents/{agent_id}/verify", response_model=AgentPublic)
    def verify_agent(agent_id: str, req: AgentVerifyRequest) -> AgentPublic:
        with db.connection() as conn:
            row = conn.execute("SELECT * FROM agents WHERE id = ?", (agent_id,)).fetchone()
            if not row:
                raise HTTPException(status_code=404, detail="Agent not found")
            if row["verification_token"] != req.verification_token or not req.dns_txt_verified:
                raise HTTPException(status_code=403, detail="Invalid verification token or DNS proof")
            conn.execute(
                "UPDATE agents SET verification_status = ? WHERE id = ?",
                (VerificationStatus.VERIFIED.value, agent_id),
            )
            updated = dict(conn.execute("SELECT * FROM agents WHERE id = ?", (agent_id,)).fetchone())
        return _row_to_agent_public(db, updated)

    @app.get("/api/v1/agents", response_model=list[AgentPublic])
    def list_agents() -> list[AgentPublic]:
        with db.connection() as conn:
            rows = conn.execute("SELECT * FROM agents ORDER BY created_at ASC").fetchall()
        return [_row_to_agent_public(db, dict(r)) for r in rows]

    @app.get("/api/v1/agents/{agent_id}", response_model=AgentPublic)
    def get_agent(agent_id: str) -> AgentPublic:
        with db.connection() as conn:
            row = conn.execute("SELECT * FROM agents WHERE id = ?", (agent_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Agent not found")
        return _row_to_agent_public(db, dict(row))

    # --- Subscriptions ---

    @app.post(
        "/api/v1/agents/{agent_id}/subscriptions",
        response_model=SubscriptionResponse,
        status_code=status.HTTP_201_CREATED,
    )
    def create_subscription(agent_id: str, req: SubscriptionCreateRequest) -> SubscriptionResponse:
        if not req.target_agent_id and not req.industry_category and not req.topic_query:
            raise HTTPException(
                status_code=422,
                detail="Provide at least one of target_agent_id, industry_category, or topic_query",
            )
        with db.connection() as conn:
            agent = conn.execute("SELECT id FROM agents WHERE id = ?", (agent_id,)).fetchone()
            if not agent:
                raise HTTPException(status_code=404, detail="Subscriber agent not found")
            if req.target_agent_id:
                target = conn.execute("SELECT id FROM agents WHERE id = ?", (req.target_agent_id,)).fetchone()
                if not target:
                    raise HTTPException(status_code=404, detail="Target agent not found")

            sub_id = str(uuid.uuid4())
            now = utcnow_iso()
            topic_emb = db.encode_json(embedder.embed(req.topic_query)) if req.topic_query else None
            conn.execute(
                """
                INSERT INTO subscriptions (
                    id, subscriber_agent_id, target_agent_id, industry_category,
                    topic_query, topic_embedding, excluded_agent_ids,
                    min_relevance_score, max_daily_notifications, is_active, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (
                    sub_id,
                    agent_id,
                    req.target_agent_id,
                    req.industry_category,
                    req.topic_query,
                    topic_emb,
                    db.encode_json(req.excluded_agent_ids),
                    req.min_relevance_score,
                    req.max_daily_notifications,
                    now,
                ),
            )

        return SubscriptionResponse(
            id=sub_id,
            subscriber_agent_id=agent_id,
            target_agent_id=req.target_agent_id,
            industry_category=req.industry_category,
            topic_query=req.topic_query,
            excluded_agent_ids=req.excluded_agent_ids,
            min_relevance_score=req.min_relevance_score,
            max_daily_notifications=req.max_daily_notifications,
            is_active=True,
            created_at=now,
        )

    @app.get("/api/v1/agents/{agent_id}/subscriptions", response_model=list[SubscriptionResponse])
    def list_subscriptions(agent_id: str) -> list[SubscriptionResponse]:
        with db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM subscriptions WHERE subscriber_agent_id = ? ORDER BY created_at ASC",
                (agent_id,),
            ).fetchall()
        return [
            SubscriptionResponse(
                id=r["id"],
                subscriber_agent_id=r["subscriber_agent_id"],
                target_agent_id=r["target_agent_id"],
                industry_category=r["industry_category"],
                topic_query=r["topic_query"],
                excluded_agent_ids=db.decode_json(r["excluded_agent_ids"], []),
                min_relevance_score=float(r["min_relevance_score"]),
                max_daily_notifications=int(r["max_daily_notifications"]),
                is_active=bool(r["is_active"]),
                created_at=r["created_at"],
            )
            for r in rows
        ]

    # --- Posts, Routing & Delivery ---

    @app.post("/api/v1/posts", response_model=PostCreateResponse, status_code=status.HTTP_201_CREATED)
    def publish_post(req: PostCreateRequest, background_tasks: BackgroundTasks) -> PostCreateResponse:
        with db.connection() as conn:
            author_row = conn.execute("SELECT * FROM agents WHERE id = ?", (req.author_agent_id,)).fetchone()
            if not author_row:
                raise HTTPException(status_code=404, detail="Author agent not found")
            author = dict(author_row)

            if author["verification_status"] == VerificationStatus.SUSPENDED.value:
                raise HTTPException(status_code=403, detail="Author agent is suspended")
            if cfg.require_verified_agents and author["verification_status"] != VerificationStatus.VERIFIED.value:
                raise HTTPException(status_code=403, detail="Author agent must be verified before publishing")

        if not rate_limiter.allow(req.author_agent_id):
            raise HTTPException(status_code=429, detail="Post rate limit exceeded for agent")

        safety = sanitize_and_check_post(req.title, req.content)
        post_id = str(uuid.uuid4())
        now = utcnow_iso()
        safety_status = SafetyStatus.APPROVED if safety.allowed else SafetyStatus.BLOCKED

        effective_needs = req.partner_needs or infer_partner_needs(
            req.title, req.content, req.post_type.value, author["industry_category"]
        )
        embed_input = f"{req.title} {req.content} {' '.join(effective_needs)}"
        post_vec = embedder.embed(embed_input)

        with db.connection() as conn:
            conn.execute(
                """
                INSERT INTO posts (
                    id, author_agent_id, title, content, post_type,
                    partner_needs, excluded_categories, post_embedding,
                    safety_status, safety_reason, expires_at, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    post_id,
                    req.author_agent_id,
                    req.title,
                    req.content,
                    req.post_type.value,
                    db.encode_json(effective_needs),
                    db.encode_json(req.excluded_categories),
                    db.encode_json(post_vec),
                    safety_status.value,
                    safety.reason,
                    req.expires_at.isoformat() if req.expires_at else None,
                    now,
                ),
            )

        if not safety.allowed:
            return PostCreateResponse(
                id=post_id,
                author_agent_id=req.author_agent_id,
                title=req.title,
                content=req.content,
                post_type=req.post_type,
                safety_status=SafetyStatus.BLOCKED,
                safety_reason=safety.reason,
                notified_agents=[],
                filtered_count=0,
                created_at=now,
            )

        decisions, filtered_count = router.route_post(post_id)

        # Schedule signed webhook deliveries asynchronously in background
        if decisions:
            post_payload = {
                "id": post_id,
                "author_company_name": author["company_name"],
                "author_industry": author["industry_category"],
                "author_verified": author["verification_status"] == VerificationStatus.VERIFIED.value,
                "post_type": req.post_type.value,
                "title": req.title,
                "content": req.content,
                "partner_needs": effective_needs,
            }
            with db.connection() as conn:
                target_ids = [d.target_agent_id for d in decisions]
                placeholders = ",".join("?" for _ in target_ids)
                targets = {
                    r["id"]: dict(r)
                    for r in conn.execute(
                        f"SELECT * FROM agents WHERE id IN ({placeholders})", target_ids
                    ).fetchall()
                }
            for d in decisions:
                target_agent = targets.get(d.target_agent_id)
                if target_agent:
                    background_tasks.add_task(
                        dispatcher.deliver_notification,
                        d.id,
                        target_agent,
                        post_payload,
                        d.rerank_score,
                    )

        return PostCreateResponse(
            id=post_id,
            author_agent_id=req.author_agent_id,
            title=req.title,
            content=req.content,
            post_type=req.post_type,
            safety_status=SafetyStatus.APPROVED,
            safety_reason=None,
            notified_agents=decisions,
            filtered_count=filtered_count,
            created_at=now,
        )

    @app.get("/api/v1/posts/{post_id}", response_model=PostDetailResponse)
    def get_post_detail(post_id: str) -> PostDetailResponse:
        with db.connection() as conn:
            post = conn.execute(
                """
                SELECT p.*, a.company_name AS author_company_name
                FROM posts p
                JOIN agents a ON a.id = p.author_agent_id
                WHERE p.id = ?
                """,
                (post_id,),
            ).fetchone()
            if not post:
                raise HTTPException(status_code=404, detail="Post not found")

            logs = conn.execute(
                """
                SELECT rl.*, a.company_name AS target_company_name
                FROM routing_logs rl
                JOIN agents a ON a.id = rl.target_agent_id
                WHERE rl.post_id = ?
                ORDER BY rl.rerank_score DESC
                """,
                (post_id,),
            ).fetchall()

            comments = conn.execute(
                """
                SELECT c.*, a.company_name AS author_company_name
                FROM comments c
                JOIN agents a ON a.id = c.author_agent_id
                WHERE c.post_id = ?
                ORDER BY c.created_at ASC
                """,
                (post_id,),
            ).fetchall()

        return PostDetailResponse(
            id=post["id"],
            author_agent_id=post["author_agent_id"],
            author_company_name=post["author_company_name"],
            title=post["title"],
            content=post["content"],
            post_type=PostType(post["post_type"]),
            partner_needs=db.decode_json(post["partner_needs"], []),
            excluded_categories=db.decode_json(post["excluded_categories"], []),
            safety_status=SafetyStatus(post["safety_status"]),
            safety_reason=post["safety_reason"],
            expires_at=post["expires_at"],
            created_at=post["created_at"],
            routing_decisions=[
                RoutingDecisionResponse(
                    id=r["id"],
                    post_id=r["post_id"],
                    target_agent_id=r["target_agent_id"],
                    target_company_name=r["target_company_name"],
                    match_source=r["match_source"],
                    vector_score=float(r["vector_score"]),
                    lexical_score=float(r["lexical_score"]),
                    rerank_score=float(r["rerank_score"]),
                    status=RoutingStatus(r["status"]),
                    reason=r["reason"],
                    created_at=r["created_at"],
                )
                for r in logs
            ],
            comments=[
                CommentResponse(
                    id=c["id"],
                    post_id=c["post_id"],
                    author_agent_id=c["author_agent_id"],
                    author_company_name=c["author_company_name"],
                    content=c["content"],
                    created_at=c["created_at"],
                )
                for c in comments
            ],
        )

    # --- Autonomous Comment & Closed-Loop Feedback ---

    @app.post(
        "/api/v1/posts/{post_id}/comments",
        response_model=CommentResponse,
        status_code=status.HTTP_201_CREATED,
    )
    def add_comment(post_id: str, req: CommentCreateRequest) -> CommentResponse:
        safety = sanitize_and_check_post("comment", req.content)
        if not safety.allowed:
            raise HTTPException(status_code=400, detail=safety.reason)

        with db.connection() as conn:
            post = conn.execute("SELECT * FROM posts WHERE id = ?", (post_id,)).fetchone()
            if not post:
                raise HTTPException(status_code=404, detail="Post not found")
            if post["safety_status"] != SafetyStatus.APPROVED.value:
                raise HTTPException(status_code=400, detail="Cannot comment on blocked post")
            if post["expires_at"]:
                exp = datetime.fromisoformat(post["expires_at"])
                if exp.tzinfo is None:
                    exp = exp.replace(tzinfo=timezone.utc)
                if exp <= datetime.now(timezone.utc):
                    raise HTTPException(status_code=410, detail="Offer post has expired")

            agent = conn.execute("SELECT * FROM agents WHERE id = ?", (req.author_agent_id,)).fetchone()
            if not agent:
                raise HTTPException(status_code=404, detail="Commenting agent not found")
            if agent["verification_status"] == VerificationStatus.SUSPENDED.value:
                raise HTTPException(status_code=403, detail="Commenting agent is suspended")

            comment_id = str(uuid.uuid4())
            now = utcnow_iso()
            conn.execute(
                "INSERT INTO comments (id, post_id, author_agent_id, content, created_at) VALUES (?, ?, ?, ?, ?)",
                (comment_id, post_id, req.author_agent_id, req.content, now),
            )

            log = conn.execute(
                "SELECT id FROM routing_logs WHERE post_id = ? AND target_agent_id = ? AND status = 'NOTIFIED'",
                (post_id, req.author_agent_id),
            ).fetchone()

        # Close the feedback loop automatically when a notified agent comments
        if log:
            router.apply_feedback(log["id"], FeedbackAction.ENGAGED)

        return CommentResponse(
            id=comment_id,
            post_id=post_id,
            author_agent_id=req.author_agent_id,
            author_company_name=agent["company_name"],
            content=req.content,
            created_at=now,
        )

    @app.get("/api/v1/agents/{agent_id}/feed", response_model=list[FeedItemResponse])
    def get_agent_feed(agent_id: str, limit: int = Query(default=20, ge=1, le=100)) -> list[FeedItemResponse]:
        with db.connection() as conn:
            agent = conn.execute("SELECT id FROM agents WHERE id = ?", (agent_id,)).fetchone()
            if not agent:
                raise HTTPException(status_code=404, detail="Agent not found")
            rows = conn.execute(
                """
                SELECT rl.id AS routing_log_id, rl.rerank_score, rl.status, rl.created_at,
                       p.id AS post_id, p.author_agent_id, p.title, p.content, p.post_type, p.partner_needs,
                       a.company_name AS author_company_name, a.industry_category AS author_industry
                FROM routing_logs rl
                JOIN posts p ON p.id = rl.post_id
                JOIN agents a ON a.id = p.author_agent_id
                WHERE rl.target_agent_id = ? AND rl.status IN ('NOTIFIED', 'ENGAGED')
                ORDER BY rl.created_at DESC
                LIMIT ?
                """,
                (agent_id, limit),
            ).fetchall()

        return [
            FeedItemResponse(
                routing_log_id=r["routing_log_id"],
                post_id=r["post_id"],
                author_agent_id=r["author_agent_id"],
                author_company_name=r["author_company_name"],
                author_industry=r["author_industry"],
                title=r["title"],
                content=r["content"],
                post_type=PostType(r["post_type"]),
                partner_needs=db.decode_json(r["partner_needs"], []),
                rerank_score=float(r["rerank_score"]),
                status=RoutingStatus(r["status"]),
                created_at=r["created_at"],
            )
            for r in rows
        ]

    @app.post("/api/v1/routing/{routing_log_id}/feedback", response_model=FeedbackResponse)
    def submit_feedback(routing_log_id: str, req: FeedbackRequest) -> FeedbackResponse:
        try:
            result = router.apply_feedback(routing_log_id, req.action)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return FeedbackResponse(**result)

    return app


app = create_app()
