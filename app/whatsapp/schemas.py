"""Pydantic models for Meta WhatsApp Cloud API webhooks and local simulator API."""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class WhatsAppText(BaseModel):
    body: str


class WhatsAppImage(BaseModel):
    id: str
    mime_type: str | None = None
    caption: str | None = None


class WhatsAppContext(BaseModel):
    from_number: str | None = Field(default=None, alias="from")
    id: str | None = None
    group_id: str | None = None


class WhatsAppMessage(BaseModel):
    id: str
    from_number: str = Field(alias="from")
    timestamp: str | None = None
    type: str
    text: WhatsAppText | None = None
    image: WhatsAppImage | None = None
    context: WhatsAppContext | None = None


class WhatsAppContactProfile(BaseModel):
    name: str


class WhatsAppContact(BaseModel):
    wa_id: str
    profile: WhatsAppContactProfile | None = None


class WhatsAppValue(BaseModel):
    messaging_product: str = "whatsapp"
    metadata: dict[str, Any] = Field(default_factory=dict)
    contacts: list[WhatsAppContact] = Field(default_factory=list)
    messages: list[WhatsAppMessage] = Field(default_factory=list)


class WhatsAppChange(BaseModel):
    field: str
    value: WhatsAppValue


class WhatsAppEntry(BaseModel):
    id: str
    changes: list[WhatsAppChange] = Field(default_factory=list)


class WhatsAppWebhookPayload(BaseModel):
    object: str
    entry: list[WhatsAppEntry] = Field(default_factory=list)


class SimulateMessageRequest(BaseModel):
    group_id: str | None = "grp_goa_trip"
    sender_number: str = "+919876543210"
    sender_name: str | None = None
    text: str


class SimulateReceiptTextRequest(BaseModel):
    group_id: str | None = "grp_goa_trip"
    sender_number: str = "+919876543210"
    raw_text: str


class TierUpdateRequest(BaseModel):
    tier: str
