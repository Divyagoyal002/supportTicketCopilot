"""Validated HTTP and model payload schemas."""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.language import normalize_language_code


class Category(StrEnum):
    BILLING = "billing"
    BUG = "bug"
    HOW_TO = "how_to"
    ACCOUNT = "account"
    FEATURE_REQUEST = "feature_request"
    OTHER = "other"


class Urgency(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class TicketRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=False)

    id: str = "unknown"
    subject: str = Field(default="", max_length=500)
    body: str = Field(default="", max_length=100_000)
    customer_tier: str = Field(default="standard", max_length=80)


class TriageResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: Category
    secondary_categories: list[Category] = Field(default_factory=list)
    urgency: Urgency
    sentiment: Literal["positive", "neutral", "negative"]
    language: str = Field(min_length=2, max_length=35)
    summary: str = Field(min_length=1, max_length=240)
    needs_human: bool = False
    flags: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def validate_language_tag(cls, value: object) -> object:
        if not isinstance(value, dict):
            return value
        language = value.get("language")
        if isinstance(language, str):
            language = normalize_language_code(language)
            value["language"] = language
            if (
                language != "unknown"
                and re.fullmatch(r"[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})*", language) is None
            ):
                raise ValueError("language must be a BCP 47 tag")
        return value

    @model_validator(mode="after")
    def normalize_summary_and_secondary_categories(self) -> TriageResponse:
        self.summary = " ".join(self.summary.split())
        self.secondary_categories = list(
            dict.fromkeys(
                category for category in self.secondary_categories if category != self.category
            )
        )
        self.flags = list(dict.fromkeys(flag for flag in self.flags if flag.strip()))
        return self


class TriageDraft(TriageResponse):
    """Internal model output with English retrieval queries; never returned by the API."""

    search_queries_en: list[str] = Field(default_factory=list, max_length=8)

    @model_validator(mode="after")
    def normalize_search_queries(self) -> TriageDraft:
        self.search_queries_en = list(
            dict.fromkeys(query.strip() for query in self.search_queries_en if query.strip())
        )
        if any(len(query) > 160 for query in self.search_queries_en):
            raise ValueError("English search queries must be short")
        return self

    def public_response(self) -> TriageResponse:
        return TriageResponse.model_validate(self.model_dump(exclude={"search_queries_en"}))


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=600)
    article_ids: list[str] = Field(min_length=1)


class ReplyDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answerable: bool
    claims: list[Claim] = Field(default_factory=list)
    follow_up_question: str = Field(default="", max_length=300)

    @model_validator(mode="after")
    def require_cited_claims_when_answerable(self) -> ReplyDraft:
        if self.answerable and not self.claims:
            raise ValueError("An answerable draft must contain at least one cited claim")
        return self


class EscalationDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    reply: str = Field(min_length=1, max_length=500)


class ReplyResponse(BaseModel):
    answerable: bool
    reply: str
    citations: list[str] = Field(default_factory=list)
    needs_human: bool = False
