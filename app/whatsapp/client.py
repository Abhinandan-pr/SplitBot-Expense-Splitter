"""Async Meta WhatsApp Cloud API client & HMAC-SHA256 webhook verification."""

from __future__ import annotations

import hashlib
import hmac
import logging

import httpx

from app.config import Settings

logger = logging.getLogger(__name__)


def verify_webhook_signature(
    raw_body: bytes, signature_header: str | None, app_secret: str
) -> bool:
    """Verify Meta's X-Hub-Signature-256 header when WHATSAPP_APP_SECRET is configured."""
    if not app_secret:
        return True
    if not signature_header or not signature_header.startswith("sha256="):
        return False
    expected = (
        "sha256="
        + hmac.new(
            app_secret.encode("utf-8"), raw_body, hashlib.sha256
        ).hexdigest()
    )
    return hmac.compare_digest(expected, signature_header)


class WhatsAppCloudClient:
    """Thin async client for Meta WhatsApp Graph API v20.0."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.base_url = f"https://graph.facebook.com/{settings.whatsapp_api_version}"

    @property
    def is_configured(self) -> bool:
        return bool(
            self.settings.whatsapp_access_token
            and self.settings.whatsapp_phone_number_id
        )

    async def send_text_message(self, to_number: str, body: str) -> dict | None:
        if not self.is_configured:
            logger.info("[WhatsApp Dry-Run] To %s: %s", to_number, body)
            return None

        url = f"{self.base_url}/{self.settings.whatsapp_phone_number_id}/messages"
        headers = {
            "Authorization": f"Bearer {self.settings.whatsapp_access_token}",
            "Content-Type": "application/json",
        }
        payload = {
            "messaging_product": "whatsapp",
            "recipient_type": "individual",
            "to": to_number,
            "type": "text",
            "text": {"preview_url": False, "body": body},
        }
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            return resp.json()

    async def download_media(self, media_id: str) -> bytes:
        if not self.is_configured:
            raise RuntimeError(
                "Cannot download Meta media without WHATSAPP_ACCESS_TOKEN configured."
            )
        headers = {"Authorization": f"Bearer {self.settings.whatsapp_access_token}"}
        async with httpx.AsyncClient(timeout=20.0) as client:
            meta_resp = await client.get(
                f"{self.base_url}/{media_id}", headers=headers
            )
            meta_resp.raise_for_status()
            media_url = meta_resp.json()["url"]
            bin_resp = await client.get(media_url, headers=headers)
            bin_resp.raise_for_status()
            return bin_resp.content
