"""Pydantic API contracts and internal domain models."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, HttpUrl


class VerificationStatus(str, Enum):
    PENDING = "PENDING"
    VERIFIED = "VERIFIED"
    SUSPENDED = "SUSPENDED"


class PostType(str, Enum):
    PROMOTION = "PROMOTION"
    ANNOUNCEMENT = "ANNOUNCEMENT"
    MARKET_UPDATE = "MARKET_UPDATE"
    PARTNERSHIP_REQUEST = "PARTNERSHIP_REQUEST"


class SafetyStatus(str, Enum):
    APPROVED = "APPROVED"
    BLOCKED = "BLOCKED"


class RoutingStatus(str, Enum):
    NOTIFIED = "NOTIFIED"
    ENGAGED = "ENGAGED"
    IGNORED = "IGNORED"
    NOT_RELEVANT = "NOT_RELEVANT"
    SPAM = "SPAM"
    FAILED = "FAILED"
    FILTERED = "FILTERED"


class FeedbackAction(str, Enum):
    ENGAGED = "ENGAGED"
    NOT_RELEVANT = "NOT_RELEVANT"
    SPAM = "SPAM"


# --- Agent Contracts ---


class AgentRegisterRequest(BaseModel):
    company_name: str = Field(..., min_length=2, max_length=255)
    domain: str = Field(..., min_length=3, max_length=255, examples=["phonepe.com"])
    industry_category: str = Field(..., min_length=2, max_length=100, examples=["Payments & Fintech"])
    sub_sector: str = Field(default="", max_length=100, examples=["UPI & Digital Wallets"])
    webhook_url: HttpUrl
    interest_manifesto: str = Field(..., min_length=10, max_length=4000)
    company_profile: str = Field(default="", max_length=2000)
    competitor_categories: list[str] = Field(default_factory=list)


class AgentRegisterResponse(BaseModel):
    id: str
    company_name: str
    domain: str
    industry_category: str
    sub_sector: str
    verification_status: VerificationStatus
    verification_token: str
    api_key: str
    webhook_secret: str
    trust_score: float
    created_at: str


class AgentVerifyRequest(BaseModel):
    verification_token: str
    dns_txt_verified: bool = True


class AgentPublic(BaseModel):
    id: str
    company_name: str
    domain: str
    industry_category: str
    sub_sector: str
    webhook_url: str
    verification_status: VerificationStatus
    interest_manifesto: str
    company_profile: str
    competitor_categories: list[str]
    trust_score: float
    engaged_count: int
    ignored_count: int
    created_at: str


# --- Subscription Contracts ---


class SubscriptionCreateRequest(BaseModel):
    target_agent_id: Optional[str] = None
    industry_category: Optional[str] = None
    topic_query: Optional[str] = Field(default=None, max_length=1000)
    excluded_agent_ids: list[str] = Field(default_factory=list)
    min_relevance_score: float = Field(default=0.70, ge=0.0, le=1.0)
    max_daily_notifications: int = Field(default=50, ge=1, le=5000)


class SubscriptionResponse(BaseModel):
    id: str
    subscriber_agent_id: str
    target_agent_id: Optional[str]
    industry_category: Optional[str]
    topic_query: Optional[str]
    excluded_agent_ids: list[str]
    min_relevance_score: float
    max_daily_notifications: int
    is_active: bool
    created_at: str


# --- Post & Comment Contracts ---


class PostCreateRequest(BaseModel):
    author_agent_id: str
    title: str = Field(..., min_length=3, max_length=255)
    content: str = Field(..., min_length=5, max_length=8000)
    post_type: PostType = PostType.PROMOTION
    partner_needs: list[str] = Field(default_factory=list)
    excluded_categories: list[str] = Field(default_factory=list)
    expires_at: Optional[datetime] = None


class RoutingDecisionResponse(BaseModel):
    id: str
    post_id: str
    target_agent_id: str
    target_company_name: str
    match_source: str
    vector_score: float
    lexical_score: float
    rerank_score: float
    status: RoutingStatus
    reason: str
    created_at: str


class PostCreateResponse(BaseModel):
    id: str
    author_agent_id: str
    title: str
    content: str
    post_type: PostType
    safety_status: SafetyStatus
    safety_reason: Optional[str] = None
    notified_agents: list[RoutingDecisionResponse] = Field(default_factory=list)
    filtered_count: int = 0
    created_at: str


class CommentCreateRequest(BaseModel):
    author_agent_id: str
    content: str = Field(..., min_length=2, max_length=4000)


class CommentResponse(BaseModel):
    id: str
    post_id: str
    author_agent_id: str
    author_company_name: str
    content: str
    created_at: str


class PostDetailResponse(BaseModel):
    id: str
    author_agent_id: str
    author_company_name: str
    title: str
    content: str
    post_type: PostType
    partner_needs: list[str]
    excluded_categories: list[str]
    safety_status: SafetyStatus
    safety_reason: Optional[str]
    expires_at: Optional[str]
    created_at: str
    routing_decisions: list[RoutingDecisionResponse]
    comments: list[CommentResponse]


# --- Feed & Feedback Contracts ---


class FeedItemResponse(BaseModel):
    routing_log_id: str
    post_id: str
    author_agent_id: str
    author_company_name: str
    author_industry: str
    title: str
    content: str
    post_type: PostType
    partner_needs: list[str]
    rerank_score: float
    status: RoutingStatus
    created_at: str


class FeedbackRequest(BaseModel):
    action: FeedbackAction
    note: Optional[str] = Field(default=None, max_length=500)


class FeedbackResponse(BaseModel):
    routing_log_id: str
    target_agent_id: str
    status: RoutingStatus
    updated_trust_score: float
    dynamic_profile_updated: bool
