"""FastAPI entrypoint for Meta WhatsApp Cloud API webhooks and Interactive Simulator."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, Header, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from app.config import Settings, get_settings
from app.db import Database
from app.ledger.engine import LedgerEngine
from app.ledger.exporter import export_group_csv, export_group_pdf
from app.ocr.receipt_parser import generate_sample_receipt_png
from app.whatsapp.bot import SplitBotOrchestrator
from app.whatsapp.client import WhatsAppCloudClient, verify_webhook_signature
from app.whatsapp.schemas import (
    SimulateMessageRequest,
    SimulateReceiptTextRequest,
    TierUpdateRequest,
    WhatsAppWebhookPayload,
)

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).parent / "static"


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    defer_init = settings is None
    db = Database(cfg.database_path, database_url=cfg.database_url, auto_init=not defer_init)
    if not defer_init and cfg.simulator_mode:
        db.seed_demo_workspace()

    bot = SplitBotOrchestrator(db, cfg)
    wa_client = WhatsAppCloudClient(cfg)
    ledger_engine = LedgerEngine(db)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        db.init()
        if cfg.simulator_mode:
            db.seed_demo_workspace()
        logger.info(
            "WhatsApp AI Expense Splitter started (backend=%s)",
            "postgres" if db.is_postgres else cfg.database_path,
        )
        yield

    app = FastAPI(
        title="WhatsApp AI Expense Splitter",
        version="1.0.0",
        description="Payment-agnostic WhatsApp social ledger with spaCy NER, Receipt OCR & Polars.",
        lifespan=lifespan,
    )
    app.state.db = db
    app.state.bot = bot
    app.state.wa_client = wa_client
    app.state.ledger = ledger_engine
    app.state.settings = cfg

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    # ------------------------------------------------------------------
    # Health & Simulator UI
    # ------------------------------------------------------------------
    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "database": "postgres" if db.is_postgres else "sqlite",
            "simulator_mode": cfg.simulator_mode,
            "whatsapp_configured": wa_client.is_configured,
        }

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        html_file = STATIC_DIR / "index.html"
        if not html_file.exists():
            return HTMLResponse("<h1>WhatsApp AI Expense Splitter API Running</h1>")
        return HTMLResponse(html_file.read_text(encoding="utf-8"))

    # ------------------------------------------------------------------
    # Meta WhatsApp Cloud API Webhook Endpoints
    # ------------------------------------------------------------------
    @app.get("/webhook")
    async def verify_webhook(
        hub_mode: str | None = Query(default=None, alias="hub.mode"),
        hub_verify_token: str | None = Query(default=None, alias="hub.verify_token"),
        hub_challenge: str | None = Query(default=None, alias="hub.challenge"),
    ) -> PlainTextResponse:
        if hub_mode == "subscribe" and hub_verify_token == cfg.whatsapp_verify_token:
            return PlainTextResponse(content=hub_challenge or "", status_code=200)
        raise HTTPException(status_code=403, detail="Invalid webhook verify token")

    @app.post("/webhook")
    async def receive_webhook(
        request: Request,
        x_hub_signature_256: str | None = Header(default=None),
    ) -> dict[str, Any]:
        raw_body = await request.body()
        if not verify_webhook_signature(
            raw_body, x_hub_signature_256, cfg.whatsapp_app_secret
        ):
            raise HTTPException(status_code=401, detail="Invalid X-Hub-Signature-256")

        payload = WhatsAppWebhookPayload.model_validate_json(raw_body)
        processed_replies: list[dict[str, Any]] = []

        for entry in payload.entry:
            for change in entry.changes:
                value = change.value
                contact_names = {
                    c.wa_id: (c.profile.name if c.profile else c.wa_id)
                    for c in value.contacts
                }
                for msg in value.messages:
                    sender = msg.from_number
                    sender_name = contact_names.get(sender, sender)
                    group_id = msg.context.group_id if msg.context else None

                    if msg.type == "text" and msg.text:
                        resp = bot.handle_text_message(
                            text=msg.text.body,
                            sender_number=sender,
                            sender_name=sender_name,
                            group_id=group_id,
                        )
                    elif msg.type == "image" and msg.image:
                        if wa_client.is_configured:
                            img_bytes = await wa_client.download_media(msg.image.id)
                            resp = bot.handle_receipt_image(
                                img_bytes,
                                sender_number=sender,
                                sender_name=sender_name,
                                group_id=group_id,
                            )
                        else:
                            resp = bot.handle_receipt_text(
                                msg.image.caption or "",
                                sender_number=sender,
                                sender_name=sender_name,
                                group_id=group_id,
                            )
                    else:
                        continue

                    await wa_client.send_text_message(sender, resp.reply_text)
                    processed_replies.append(
                        {
                            "to": sender,
                            "group_id": group_id,
                            "intent": resp.intent,
                            "reply": resp.reply_text,
                        }
                    )

        return {"status": "received", "processed": len(processed_replies), "replies": processed_replies}

    # ------------------------------------------------------------------
    # Simulator & Dashboard REST API
    # ------------------------------------------------------------------
    @app.get("/api/groups")
    async def list_groups() -> list[dict[str, Any]]:
        groups = db.list_groups()
        for g in groups:
            g["members"] = db.get_group_members(g["group_id"])
            g["open_receipt"] = db.get_open_receipt_session(g["group_id"])
        return groups

    @app.post("/api/simulate/message")
    async def simulate_message(req: SimulateMessageRequest) -> dict[str, Any]:
        resp = bot.handle_text_message(
            text=req.text,
            sender_number=req.sender_number,
            sender_name=req.sender_name,
            group_id=req.group_id,
        )
        return {
            "intent": resp.intent,
            "confidence": round(resp.confidence, 3),
            "reply_text": resp.reply_text,
            "metadata": resp.metadata,
        }

    @app.post("/api/simulate/receipt")
    async def simulate_receipt_upload(
        group_id: str | None = Form(default="grp_goa_trip"),
        sender_number: str = Form(default="+919876543210"),
        file: UploadFile = File(...),
    ) -> dict[str, Any]:
        img_bytes = await file.read()
        resp = bot.handle_receipt_image(
            image_bytes=img_bytes,
            sender_number=sender_number,
            group_id=group_id,
        )
        return {
            "intent": resp.intent,
            "reply_text": resp.reply_text,
            "metadata": resp.metadata,
        }

    @app.post("/api/simulate/receipt-text")
    async def simulate_receipt_text(req: SimulateReceiptTextRequest) -> dict[str, Any]:
        resp = bot.handle_receipt_text(
            raw_text=req.raw_text,
            sender_number=req.sender_number,
            group_id=req.group_id,
        )
        return {
            "intent": resp.intent,
            "reply_text": resp.reply_text,
            "metadata": resp.metadata,
        }

    @app.get("/api/simulate/sample-receipt/{template}")
    async def download_sample_receipt(template: str) -> Response:
        png_bytes = generate_sample_receipt_png(template)
        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={"Content-Disposition": f'inline; filename="{template}_receipt.png"'},
        )

    @app.post("/api/simulate/sample-receipt/{template}/send")
    async def send_sample_receipt(
        template: str,
        group_id: str | None = Query(default="grp_goa_trip"),
        sender_number: str = Query(default="+919876543210"),
    ) -> dict[str, Any]:
        png_bytes = generate_sample_receipt_png(template)
        resp = bot.handle_receipt_image(
            image_bytes=png_bytes,
            sender_number=sender_number,
            group_id=group_id,
        )
        return {
            "intent": resp.intent,
            "reply_text": resp.reply_text,
            "metadata": resp.metadata,
        }

    @app.get("/api/groups/{group_id}/ledger")
    async def get_group_ledger(group_id: str) -> dict[str, Any]:
        summary = ledger_engine.compute_ledger(group_id=group_id)
        open_receipt = db.get_open_receipt_session(group_id)
        members = db.get_group_members(group_id)
        return {
            "group_id": group_id,
            "total_spend": summary.total_spend,
            "transaction_count": summary.transaction_count,
            "member_balances": summary.member_balances,
            "simplified_settlements": summary.simplified_settlements,
            "transactions": summary.transactions,
            "open_receipt": open_receipt,
            "members": members,
        }

    @app.post("/api/users/{phone_number}/tier")
    async def update_user_tier(phone_number: str, req: TierUpdateRequest) -> dict[str, Any]:
        try:
            updated = db.set_user_tier(phone_number, req.tier)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not updated:
            raise HTTPException(status_code=404, detail="User not found")
        return updated

    @app.get("/api/groups/{group_id}/export/pdf")
    async def download_pdf(
        group_id: str,
        actor_phone: str = Query(default="+919876543210"),
    ) -> Response:
        if not db.is_group_premium(group_id, actor_phone):
            raise HTTPException(
                status_code=403,
                detail="PDF export requires Premium tier (₹49-₹99/mo).",
            )
        groups = {g["group_id"]: g["group_name"] for g in db.list_groups()}
        summary = ledger_engine.compute_ledger(group_id=group_id)
        pdf_bytes = export_group_pdf(summary, groups.get(group_id, group_id))
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="{group_id}_ledger.pdf"'
            },
        )

    @app.get("/api/groups/{group_id}/export/csv")
    async def download_csv(
        group_id: str,
        actor_phone: str = Query(default="+919876543210"),
    ) -> Response:
        if not db.is_group_premium(group_id, actor_phone):
            raise HTTPException(
                status_code=403,
                detail="CSV/Sheets export requires Premium tier (₹49-₹99/mo).",
            )
        groups = {g["group_id"]: g["group_name"] for g in db.list_groups()}
        summary = ledger_engine.compute_ledger(group_id=group_id)
        csv_bytes = export_group_csv(summary, groups.get(group_id, group_id))
        return Response(
            content=csv_bytes,
            media_type="text/csv",
            headers={
                "Content-Disposition": f'attachment; filename="{group_id}_ledger.csv"'
            },
        )

    return app


app = create_app()
