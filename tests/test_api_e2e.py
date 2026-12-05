"""End-to-end FastAPI tests covering Meta webhook verification, signature checks, simulator, and tier gating."""

import hashlib
import hmac
import json

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def _make_client(tmp_path) -> TestClient:
    cfg = Settings(
        database_url="",
        database_path=str(tmp_path / "test_splitbot.db"),
        whatsapp_verify_token="verify_123",
        whatsapp_app_secret="secret_abc",
        simulator_mode=True,
    )
    return TestClient(create_app(cfg))


def test_webhook_verification_and_hmac_signature(tmp_path) -> None:
    client = _make_client(tmp_path)

    # Challenge verification
    r_ok = client.get(
        "/webhook",
        params={
            "hub.mode": "subscribe",
            "hub.verify_token": "verify_123",
            "hub.challenge": "998877",
        },
    )
    assert r_ok.status_code == 200
    assert r_ok.text == "998877"

    r_bad = client.get(
        "/webhook",
        params={
            "hub.mode": "subscribe",
            "hub.verify_token": "wrong",
            "hub.challenge": "998877",
        },
    )
    assert r_bad.status_code == 403

    payload = {
        "object": "whatsapp_business_account",
        "entry": [
            {
                "id": "entry_1",
                "changes": [
                    {
                        "field": "messages",
                        "value": {
                            "contacts": [{"wa_id": "+919876543210", "profile": {"name": "Abhinav"}}],
                            "messages": [
                                {
                                    "id": "wamid.1",
                                    "from": "+919876543210",
                                    "type": "text",
                                    "text": {"body": "Paid ₹800 for dinner, split with Swati"},
                                    "context": {"group_id": "grp_goa_trip"},
                                }
                            ],
                        },
                    }
                ],
            }
        ],
    }
    raw = json.dumps(payload).encode("utf-8")
    sig = "sha256=" + hmac.new(b"secret_abc", raw, hashlib.sha256).hexdigest()

    # Invalid signature rejected
    r_unauth = client.post("/webhook", content=raw, headers={"X-Hub-Signature-256": "sha256=bad"})
    assert r_unauth.status_code == 401

    # Valid signature processed
    r_post = client.post("/webhook", content=raw, headers={"X-Hub-Signature-256": sig})
    assert r_post.status_code == 200
    body = r_post.json()
    assert body["processed"] == 1
    assert body["replies"][0]["intent"] == "log_expense"


def test_simulator_receipt_flow_and_tier_gating(tmp_path) -> None:
    client = _make_client(tmp_path)

    # Free tier group ('grp_flatmates') blocks OCR and custom splits initially
    r_blocked = client.post(
        "/api/simulate/sample-receipt/swiggy/send",
        params={"group_id": "grp_flatmates", "sender_number": "+919876543211"},
    )
    assert r_blocked.status_code == 200
    assert r_blocked.json()["intent"] == "tier_limit"

    # Free user upgrades via chat command
    r_up = client.post(
        "/api/simulate/message",
        json={
            "group_id": "grp_flatmates",
            "sender_number": "+919876543211",
            "text": "@SplitBot upgrade",
        },
    )
    assert r_up.json()["intent"] == "upgrade_tier"

    # Now OCR receipt parsing succeeds
    r_ocr = client.post(
        "/api/simulate/sample-receipt/swiggy/send",
        params={"group_id": "grp_flatmates", "sender_number": "+919876543211"},
    )
    assert r_ocr.json()["intent"] == "receipt_parsed"

    # Claim items and finalize
    r_claim = client.post(
        "/api/simulate/message",
        json={
            "group_id": "grp_flatmates",
            "sender_number": "+919876543212",
            "text": "I had the Biryani",
        },
    )
    assert r_claim.json()["intent"] == "claim_item"

    r_fin = client.post(
        "/api/simulate/message",
        json={
            "group_id": "grp_flatmates",
            "sender_number": "+919876543211",
            "text": "finalize receipt",
        },
    )
    assert r_fin.json()["intent"] == "finalize_receipt"

    # PDF export succeeds for upgraded group
    r_pdf = client.get("/api/groups/grp_flatmates/export/pdf", params={"actor_phone": "+919876543211"})
    assert r_pdf.status_code == 200
    assert r_pdf.content.startswith(b"%PDF")


def test_meta_dm_mode_and_status_webhooks(tmp_path) -> None:
    client = _make_client(tmp_path)

    # 1. Meta status webhook (no messages) must return 200 OK cleanly
    status_payload = {
        "object": "whatsapp_business_account",
        "entry": [
            {
                "id": "entry_status",
                "changes": [
                    {
                        "field": "messages",
                        "value": {
                            "messaging_product": "whatsapp",
                            "statuses": [{"id": "wamid.1", "status": "delivered"}],
                        },
                    }
                ],
            }
        ],
    }
    raw_st = json.dumps(status_payload).encode("utf-8")
    sig_st = "sha256=" + hmac.new(b"secret_abc", raw_st, hashlib.sha256).hexdigest()
    r_st = client.post("/webhook", content=raw_st, headers={"X-Hub-Signature-256": sig_st})
    assert r_st.status_code == 200
    assert r_st.json()["processed"] == 0

    # 2. 1-on-1 DM chat without group_id (Meta Test Number -> User Phone)
    r_dm = client.post(
        "/api/simulate/message",
        json={
            "group_id": None,
            "sender_number": "+919900112233",
            "sender_name": "Abhinav",
            "text": "Paid ₹800 for dinner, split with Swati",
        },
    )
    assert r_dm.status_code == 200
    data_dm = r_dm.json()
    assert data_dm["intent"] == "log_expense"
    assert "Swati: ₹400.00" in data_dm["reply_text"]

    # 3. Check balances in 1-on-1 DM mode
    r_bal = client.post(
        "/api/simulate/message",
        json={
            "group_id": None,
            "sender_number": "+919900112233",
            "sender_name": "Abhinav",
            "text": "@SplitBot balances",
        },
    )
    assert r_bal.status_code == 200
    assert "Swati" in r_bal.json()["reply_text"]
    assert "400.00" in r_bal.json()["reply_text"]
