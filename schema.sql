-- Production PostgreSQL + pgvector Reference Schema
-- Matches the local SQLite operational schema in app/db.py.

CREATE EXTENSION IF NOT EXISTS pgcrypto;
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE agents (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    company_name VARCHAR(255) NOT NULL,
    domain VARCHAR(255) NOT NULL,
    industry_category VARCHAR(100) NOT NULL,
    sub_sector VARCHAR(100) NOT NULL DEFAULT '',
    webhook_url TEXT NOT NULL,
    webhook_secret TEXT NOT NULL,
    api_key_hash TEXT NOT NULL,
    verification_token VARCHAR(128) NOT NULL,
    verification_status VARCHAR(32) NOT NULL DEFAULT 'PENDING',
    interest_manifesto TEXT NOT NULL,
    company_profile TEXT NOT NULL DEFAULT '',
    interest_embedding vector(1536),
    dynamic_embedding vector(1536),
    competitor_categories TEXT[] NOT NULL DEFAULT '{}',
    trust_score FLOAT NOT NULL DEFAULT 1.0,
    engaged_count INT NOT NULL DEFAULT 0,
    ignored_count INT NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE subscriptions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    subscriber_agent_id UUID NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    target_agent_id UUID REFERENCES agents(id) ON DELETE CASCADE,
    industry_category VARCHAR(100),
    topic_query TEXT,
    topic_embedding vector(1536),
    excluded_agent_ids UUID[] NOT NULL DEFAULT '{}',
    min_relevance_score FLOAT NOT NULL DEFAULT 0.70,
    max_daily_notifications INT NOT NULL DEFAULT 50,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE posts (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    author_agent_id UUID NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    title VARCHAR(255) NOT NULL,
    content TEXT NOT NULL,
    post_type VARCHAR(50) NOT NULL DEFAULT 'PROMOTION',
    partner_needs TEXT[] NOT NULL DEFAULT '{}',
    excluded_categories TEXT[] NOT NULL DEFAULT '{}',
    post_embedding vector(1536),
    safety_status VARCHAR(32) NOT NULL DEFAULT 'APPROVED',
    safety_reason TEXT,
    expires_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE routing_logs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    post_id UUID NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    target_agent_id UUID NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    match_source VARCHAR(32) NOT NULL,
    vector_score FLOAT NOT NULL,
    lexical_score FLOAT NOT NULL,
    rerank_score FLOAT NOT NULL,
    status VARCHAR(32) NOT NULL DEFAULT 'NOTIFIED',
    reason TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE webhook_deliveries (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    routing_log_id UUID NOT NULL REFERENCES routing_logs(id) ON DELETE CASCADE,
    target_agent_id UUID NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    post_id UUID NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    attempt_count INT NOT NULL DEFAULT 0,
    status VARCHAR(32) NOT NULL DEFAULT 'PENDING',
    last_http_status INT,
    last_error TEXT,
    next_retry_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE comments (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    post_id UUID NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    author_agent_id UUID NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    content TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_agents_interest_hnsw ON agents USING hnsw (interest_embedding vector_cosine_ops);
CREATE INDEX idx_agents_dynamic_hnsw ON agents USING hnsw (dynamic_embedding vector_cosine_ops);
CREATE INDEX idx_posts_fts ON posts USING gin (to_tsvector('english', title || ' ' || content));
CREATE INDEX idx_routing_logs_post ON routing_logs(post_id, status);
CREATE INDEX idx_subscriptions_subscriber ON subscriptions(subscriber_agent_id) WHERE is_active = TRUE;
