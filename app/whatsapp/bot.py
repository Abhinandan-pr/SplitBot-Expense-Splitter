"""Core WhatsApp SplitBot orchestrator connecting NLP, OCR, Polars Ledger, and Tier Gating."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from app.config import Settings
from app.db import Database
from app.ledger.engine import LedgerEngine
from app.nlp.intent import get_intent_classifier
from app.nlp.parser import ExpenseParser
from app.ocr.allocator import allocate_receipt_splits, match_claimed_items
from app.ocr.receipt_parser import ParsedReceipt, parse_receipt_image, parse_receipt_text


@dataclass
class BotResponse:
    reply_text: str
    intent: str
    confidence: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)


class SplitBotOrchestrator:
    """Routes incoming WhatsApp text and receipt images through the AI + Ledger pipeline."""

    def __init__(self, db: Database, settings: Settings) -> None:
        self.db = db
        self.settings = settings
        self.classifier = get_intent_classifier()
        self.parser = ExpenseParser()
        self.ledger = LedgerEngine(db)

    def _resolve_group_id(
        self, sender_number: str, sender_name: str | None, group_id: str | None
    ) -> tuple[str, bool]:
        """Return (effective_group_id, is_dm_ledger). Routes 1-on-1 WhatsApp chats to user's active ledger."""
        if group_id:
            return group_id, False
        self.db.upsert_user(sender_number, sender_name or sender_number)
        active = self.db.get_active_group(sender_number)
        if active:
            return active, active.startswith("dm_")
        dm_gid = f"dm_{sender_number}"
        self.db.ensure_group(dm_gid, "Personal & Friends Ledger", created_by=sender_number)
        self.db.add_group_member(dm_gid, sender_number, sender_name or sender_number)
        self.db.set_active_group(sender_number, dm_gid)
        return dm_gid, True

    def _ensure_sender_and_group(
        self, sender_number: str, sender_name: str | None, group_id: str | None
    ) -> tuple[str, bool, list[dict[str, Any]]]:
        name = sender_name or sender_number
        self.db.upsert_user(sender_number, name)
        eff_gid, is_dm = self._resolve_group_id(sender_number, sender_name, group_id)
        self.db.ensure_group(eff_gid, f"WhatsApp Group {eff_gid}", created_by=sender_number)
        members = self.db.get_group_members(eff_gid)
        if not any(m["phone_number"] == sender_number for m in members):
            user = self.db.get_user(sender_number)
            if user and user["tier"] == "free":
                grp_count = self.db.get_user_group_count(sender_number)
                if grp_count >= self.settings.free_max_groups:
                    raise PermissionError(
                        f"Free tier allows up to {self.settings.free_max_groups} active groups. "
                        "Reply *@SplitBot upgrade* for unlimited groups (₹49/mo)."
                    )
            self.db.add_group_member(eff_gid, sender_number, name)
            members = self.db.get_group_members(eff_gid)
        return eff_gid, is_dm, members

    def _check_monthly_txn_limit(self, payer_number: str, group_id: str | None) -> str | None:
        if self.db.is_group_premium(group_id, payer_number):
            return None
        cnt = self.db.get_user_monthly_txn_count(payer_number)
        if cnt >= self.settings.free_max_monthly_txns:
            return (
                f"⚠️ *Monthly Free Limit Reached* ({cnt}/{self.settings.free_max_monthly_txns} transactions).\n"
                "Upgrade to *SplitBot Premium* (₹49–₹99/mo) for unlimited transactions, OCR receipt scanning & PDF exports!\n"
                "Reply *@SplitBot upgrade* to unlock."
            )
        return None

    # ------------------------------------------------------------------
    # Text Message Pipeline
    # ------------------------------------------------------------------
    def handle_text_message(
        self,
        text: str,
        sender_number: str,
        sender_name: str | None = None,
        group_id: str | None = None,
    ) -> BotResponse:
        try:
            eff_gid, is_dm, members = self._ensure_sender_and_group(
                sender_number, sender_name, group_id
            )
        except PermissionError as exc:
            return BotResponse(reply_text=f"🔒 {exc}", intent="tier_limit")

        open_receipt = self.db.get_open_receipt_session(eff_gid)
        intent_res = self.classifier.predict(text, has_open_receipt=open_receipt is not None)
        intent = intent_res.intent

        if intent == "help":
            return BotResponse(
                reply_text=self._help_text(),
                intent=intent,
                confidence=intent_res.confidence,
            )

        if intent == "manage_group":
            return self._handle_manage_group(
                text, sender_number, sender_name, eff_gid, intent_res.confidence
            )

        if intent == "upgrade_tier":
            self.db.set_user_tier(sender_number, "premium")
            return BotResponse(
                reply_text=(
                    "🌟 *Welcome to SplitBot Premium!* (₹49/mo plan activated)\n"
                    "Unlocked:\n"
                    "• Unlimited Groups & Monthly Transactions\n"
                    "• AI Receipt OCR & Itemized Splitting\n"
                    "• Custom Ratio/Percentage Splits\n"
                    "• One-click PDF & CSV/Sheets Exports"
                ),
                intent=intent,
                confidence=intent_res.confidence,
                metadata={"tier": "premium", "user": sender_number},
            )

        if intent == "check_balances":
            return self._handle_balances(eff_gid, intent_res.confidence)

        if intent == "settle_up":
            return self._handle_settle(text, sender_number, eff_gid, members, intent_res.confidence)

        if intent == "export_data":
            return self._handle_export_request(text, sender_number, eff_gid, intent_res.confidence)

        if intent == "claim_item":
            return self._handle_claim_item(
                text, sender_number, eff_gid, members, open_receipt, intent_res.confidence
            )

        if intent == "finalize_receipt":
            return self._handle_finalize_receipt(
                sender_number, eff_gid, members, open_receipt, intent_res.confidence
            )

        # Default: log_expense
        return self._handle_log_expense(
            text, sender_number, eff_gid, members, intent_res.confidence, is_dm=is_dm
        )

    def _handle_manage_group(
        self,
        text: str,
        sender_number: str,
        sender_name: str | None,
        current_group_id: str,
        confidence: float,
    ) -> BotResponse:
        cleaned = re.sub(r"@splitbot\b", "", text, flags=re.IGNORECASE).strip()
        low = cleaned.lower()

        # List groups
        if low in {"groups", "list groups"}:
            user_groups = self.db.get_user_groups(sender_number)
            lines = []
            for g in user_groups:
                mark = " ✅ _(active)_" if g["group_id"] == current_group_id else ""
                lines.append(f"• *{g['group_name']}*{mark}")
            return BotResponse(
                reply_text="📂 *Your Ledger Groups:*\n" + ("\n".join(lines) or "No groups yet."),
                intent="manage_group",
                confidence=confidence,
            )

        # Create group
        m_new = re.match(r"^(?:new|create)\s+group\s+(.+)$", cleaned, re.IGNORECASE)
        if m_new:
            gname = m_new.group(1).strip()
            user = self.db.get_user(sender_number)
            if user and user["tier"] == "free":
                if self.db.get_user_group_count(sender_number) >= self.settings.free_max_groups:
                    return BotResponse(
                        reply_text=(
                            f"🔒 Free tier allows up to {self.settings.free_max_groups} active groups. "
                            "Reply *@SplitBot upgrade* for unlimited groups."
                        ),
                        intent="tier_limit",
                        confidence=confidence,
                    )
            slug = re.sub(r"[^a-z0-9]+", "_", gname.lower()).strip("_") or "group"
            gid = f"grp_{slug}_{sender_number[-4:]}"
            self.db.ensure_group(gid, gname, created_by=sender_number)
            self.db.add_group_member(gid, sender_number, sender_name or sender_number)
            self.db.set_active_group(sender_number, gid)
            return BotResponse(
                reply_text=(
                    f"✅ Created & switched to group *{gname}*!\n"
                    "Add friends with `add Swati` or `add Rahul +919876543212`."
                ),
                intent="manage_group",
                confidence=confidence,
                metadata={"group_id": gid, "group_name": gname},
            )

        # Switch group
        m_sw = re.match(r"^(?:switch|use)\s+group\s+(.+)$", cleaned, re.IGNORECASE)
        if m_sw:
            target = m_sw.group(1).strip().lower()
            for g in self.db.get_user_groups(sender_number):
                if target in g["group_name"].lower() or target == g["group_id"].lower():
                    self.db.set_active_group(sender_number, g["group_id"])
                    return BotResponse(
                        reply_text=f"🔄 Switched active ledger to *{g['group_name']}*.",
                        intent="manage_group",
                        confidence=confidence,
                    )
            return BotResponse(
                reply_text="🤔 Group not found. Reply `groups` to list your groups or `new group <Name>`.",
                intent="manage_group",
                confidence=confidence,
            )

        # Add member: "add Swati" or "add Swati +919876543211"
        m_add = re.match(r"^add\s+([A-Za-z][A-Za-z0-9_ ]{0,25}?)(?:\s+(\+?\d{7,15}))?$", cleaned, re.IGNORECASE)
        if m_add:
            alias = m_add.group(1).strip().title()
            phone = m_add.group(2) or f"contact:{alias.lower().replace(' ', '_')}"
            self.db.add_group_member(current_group_id, phone, alias)
            return BotResponse(
                reply_text=f"👤 Added *{alias}* (`{phone}`) to the active ledger!",
                intent="manage_group",
                confidence=confidence,
                metadata={"added_member": alias, "phone": phone, "group_id": current_group_id},
            )

        return BotResponse(
            reply_text="Try `new group Goa Trip`, `add Swati`, `switch group Goa Trip`, or `groups`.",
            intent="manage_group",
            confidence=confidence,
        )

    def _handle_log_expense(
        self,
        text: str,
        sender_number: str,
        group_id: str | None,
        members: list[dict[str, Any]],
        confidence: float,
        is_dm: bool = False,
    ) -> BotResponse:
        try:
            parsed = self.parser.parse(text, sender_number, members)
        except ValueError as exc:
            return BotResponse(
                reply_text=(
                    f"🤔 {exc}\n"
                    "Tip: Send `@SplitBot help` to see supported commands."
                ),
                intent="parse_error",
                confidence=confidence,
            )

        # In 1-on-1 Meta Cloud API chats, auto-register newly mentioned friends (e.g. "split with Swati")
        if is_dm and parsed.unmatched_names and group_id:
            for person_name in parsed.unmatched_names:
                clean_name = person_name.strip().title()
                contact_id = f"contact:{clean_name.lower().replace(' ', '_')}"
                self.db.add_group_member(group_id, contact_id, clean_name)
            members = self.db.get_group_members(group_id)
            parsed = self.parser.parse(text, sender_number, members)

        limit_msg = self._check_monthly_txn_limit(parsed.payer_number, group_id)
        if limit_msg:
            return BotResponse(reply_text=limit_msg, intent="tier_limit", confidence=confidence)

        # Gate custom ratio/percentage splits to Premium
        is_premium = self.db.is_group_premium(group_id, sender_number)
        if parsed.split_rule != "equal" and not is_premium:
            return BotResponse(
                reply_text=(
                    "🔒 *Custom Ratios & Percentages are a Premium feature* (₹49–₹99/mo).\n"
                    "Free tier supports equal (1/N) splits. Reply *@SplitBot upgrade* to unlock custom split rules!"
                ),
                intent="tier_limit",
                confidence=confidence,
                metadata={"blocked_feature": "custom_split", "split_rule": parsed.split_rule},
            )

        txn = self.db.create_transaction(
            payer_number=parsed.payer_number,
            amount=parsed.amount,
            description=parsed.description,
            splits=parsed.splits,
            group_id=group_id,
            payment_method=parsed.payment_method,
            split_rule=parsed.split_rule,
        )

        name_lookup = {m["phone_number"]: m["alias"] for m in members}
        split_lines = []
        for phone, owed in parsed.splits:
            who = name_lookup.get(phone, phone)
            tag = " (payer)" if phone == parsed.payer_number else ""
            split_lines.append(f"  • {who}: ₹{owed:.2f}{tag}")

        method_badge = (
            f" via *{parsed.payment_method.upper()}*"
            if parsed.payment_method != "unspecified"
            else ""
        )
        warn = ""
        if parsed.unmatched_names:
            warn = (
                f"\n⚠️ _Note: {', '.join(parsed.unmatched_names)} not found in group profiles "
                "(only matched group members were included)._"
            )

        reply = (
            f"✅ *Logged Expense:* {parsed.description}\n"
            f"💰 *Total:* ₹{parsed.amount:.2f}{method_badge}\n"
            f"👤 *Paid by:* {parsed.payer_name}\n"
            f"📊 *Split ({parsed.split_rule}):*\n"
            + "\n".join(split_lines)
            + warn
        )
        return BotResponse(
            reply_text=reply,
            intent="log_expense",
            confidence=confidence,
            metadata={
                "txn": txn,
                "ner_persons": parsed.detected_ner_persons,
                "split_rule": parsed.split_rule,
            },
        )

    def _handle_balances(self, group_id: str | None, confidence: float) -> BotResponse:
        summary = self.ledger.compute_ledger(group_id=group_id)
        if summary.transaction_count == 0:
            return BotResponse(
                reply_text="📒 No expenses logged yet! Try: *Paid ₹800 for dinner, split with Swati*",
                intent="check_balances",
                confidence=confidence,
            )

        bal_lines = []
        for m in summary.member_balances:
            net = m["net_balance"]
            if net > 0.01:
                bal_lines.append(f"  🟢 {m['name']}: *+₹{net:,.2f}* (gets back)")
            elif net < -0.01:
                bal_lines.append(f"  🔴 {m['name']}: *-₹{abs(net):,.2f}* (owes)")
            else:
                bal_lines.append(f"  ⚪ {m['name']}: ₹0.00 (settled)")

        settle_lines = []
        for s in summary.simplified_settlements:
            settle_lines.append(
                f"  ➡️ *{s['from_name']}* pays *{s['to_name']}* ₹{s['amount']:,.2f}"
            )

        settle_block = (
            "\n".join(settle_lines)
            if settle_lines
            else "  🎉 Everyone is completely settled up!"
        )
        reply = (
            f"📊 *Group Ledger Summary* ({summary.transaction_count} txns | Total ₹{summary.total_spend:,.2f})\n\n"
            f"*Net Balances:*\n" + "\n".join(bal_lines) + "\n\n"
            f"*Simplified Settlements:*\n{settle_block}"
        )
        return BotResponse(
            reply_text=reply,
            intent="check_balances",
            confidence=confidence,
            metadata={
                "total_spend": summary.total_spend,
                "settlements": summary.simplified_settlements,
            },
        )

    def _handle_settle(
        self,
        text: str,
        sender_number: str,
        group_id: str | None,
        members: list[dict[str, Any]],
        confidence: float,
    ) -> BotResponse:
        lower = text.lower()
        target_phone: str | None = None
        target_name: str | None = None
        for m in members:
            if m["phone_number"] == sender_number:
                continue
            alias = m["alias"]
            first = alias.split()[0].lower()
            if re.search(rf"\b{re.escape(alias.lower())}\b|\b{re.escape(first)}\b", lower):
                target_phone = m["phone_number"]
                target_name = alias
                break

        updated = self.db.settle_between(group_id, sender_number, target_phone)
        if updated == 0:
            return BotResponse(
                reply_text="✨ No open unsettled balances found to clear!",
                intent="settle_up",
                confidence=confidence,
            )

        who_msg = f"with *{target_name}*" if target_name else "across the group"
        return BotResponse(
            reply_text=f"🤝 Marked *{updated}* split(s) {who_msg} as *Settled*! Reply `@SplitBot balances` to verify.",
            intent="settle_up",
            confidence=confidence,
            metadata={"settled_splits": updated, "target": target_phone},
        )

    def _handle_export_request(
        self,
        text: str,
        sender_number: str,
        group_id: str | None,
        confidence: float,
    ) -> BotResponse:
        if not self.db.is_group_premium(group_id, sender_number):
            return BotResponse(
                reply_text=(
                    "🔒 *PDF & Google Sheets Exports require Premium* (₹49–₹99/mo).\n"
                    "Reply *@SplitBot upgrade* to unlock one-click exports."
                ),
                intent="tier_limit",
                confidence=confidence,
            )
        gid = group_id or "default"
        fmt = "csv" if "csv" in text.lower() or "sheet" in text.lower() else "pdf"
        url = f"/api/groups/{gid}/export/{fmt}"
        return BotResponse(
            reply_text=f"📄 Your *{fmt.upper()}* ledger report is ready: `{url}`",
            intent="export_data",
            confidence=confidence,
            metadata={"export_url": url, "format": fmt},
        )

    # ------------------------------------------------------------------
    # Receipt OCR & Itemized Claiming Pipeline
    # ------------------------------------------------------------------
    def handle_receipt_image(
        self,
        image_bytes: bytes,
        sender_number: str,
        sender_name: str | None = None,
        group_id: str | None = None,
    ) -> BotResponse:
        try:
            eff_gid, _, members = self._ensure_sender_and_group(sender_number, sender_name, group_id)
        except PermissionError as exc:
            return BotResponse(reply_text=f"🔒 {exc}", intent="tier_limit")

        if not self.db.is_group_premium(eff_gid, sender_number):
            return BotResponse(
                reply_text=(
                    "🔒 *AI Receipt OCR Parsing is a Premium feature* (₹49–₹99/mo).\n"
                    "Reply *@SplitBot upgrade* to scan Swiggy, Zomato & restaurant bills!"
                ),
                intent="tier_limit",
                metadata={"blocked_feature": "ocr_receipt"},
            )

        try:
            parsed = parse_receipt_image(image_bytes)
        except RuntimeError as exc:
            return BotResponse(
                reply_text=f"⚠️ {exc}",
                intent="ocr_error",
            )
        return self._open_receipt_session(parsed, sender_number, eff_gid, members)

    def handle_receipt_text(
        self,
        raw_text: str,
        sender_number: str,
        sender_name: str | None = None,
        group_id: str | None = None,
    ) -> BotResponse:
        try:
            eff_gid, _, members = self._ensure_sender_and_group(sender_number, sender_name, group_id)
        except PermissionError as exc:
            return BotResponse(reply_text=f"🔒 {exc}", intent="tier_limit")

        if not self.db.is_group_premium(eff_gid, sender_number):
            return BotResponse(
                reply_text=(
                    "🔒 *AI Receipt OCR Parsing is a Premium feature* (₹49–₹99/mo).\n"
                    "Reply *@SplitBot upgrade* to scan Swiggy, Zomato & restaurant bills!"
                ),
                intent="tier_limit",
                metadata={"blocked_feature": "ocr_receipt"},
            )

        parsed = parse_receipt_text(raw_text, ocr_engine="text-receipt")
        return self._open_receipt_session(parsed, sender_number, eff_gid, members)

    def _open_receipt_session(
        self,
        parsed: ParsedReceipt,
        sender_number: str,
        group_id: str | None,
        members: list[dict[str, Any]],
    ) -> BotResponse:
        if not parsed.items:
            return BotResponse(
                reply_text="⚠️ Could not detect any line items on this receipt. Please try a clearer image.",
                intent="ocr_error",
            )

        session = self.db.create_receipt_session(
            group_id=group_id,
            payer_number=sender_number,
            merchant=parsed.merchant,
            subtotal=parsed.subtotal,
            tax_amount=parsed.tax_amount,
            delivery_fee=parsed.delivery_fee,
            discount_amount=parsed.discount_amount,
            grand_total=parsed.grand_total,
            raw_ocr_text=parsed.raw_text,
            items=[
                {"name": it.name, "quantity": it.quantity, "total_price": it.total_price}
                for it in parsed.items
            ],
        )

        payer_name = next(
            (m["alias"] for m in members if m["phone_number"] == sender_number),
            sender_number,
        )
        lines = [
            f"  {it['line_index']}. {it['name']} — ₹{it['total_price']:.2f}"
            for it in session["items"]
        ]
        reply = (
            f"🧾 *Receipt Parsed ({parsed.merchant})*\n"
            f"👤 *Paid by:* {payer_name} | *Engine:* `{parsed.ocr_engine}`\n\n"
            + "\n".join(lines)
            + f"\n\n📦 Subtotal: ₹{parsed.subtotal:.2f} | Tax: ₹{parsed.tax_amount:.2f} "
            f"| Delivery: ₹{parsed.delivery_fee:.2f} | Discount: -₹{parsed.discount_amount:.2f}\n"
            f"💰 *Grand Total: ₹{parsed.grand_total:.2f}*\n\n"
            "👉 Claim items naturally (e.g. *'I had the Biryani'*, *'Swati and I shared the Paneer Tikka'*), "
            "then reply *'finalize receipt'* to split taxes & delivery proportionally!"
        )
        return BotResponse(
            reply_text=reply,
            intent="receipt_parsed",
            metadata={"receipt_session": session},
        )

    def _handle_claim_item(
        self,
        text: str,
        sender_number: str,
        group_id: str | None,
        members: list[dict[str, Any]],
        open_receipt: dict[str, Any] | None,
        confidence: float,
    ) -> BotResponse:
        if not open_receipt:
            return BotResponse(
                reply_text="🧾 No active receipt right now. Upload a receipt screenshot first!",
                intent="claim_item",
                confidence=confidence,
            )

        matched_items, claimers = match_claimed_items(
            text, sender_number, open_receipt["items"], members
        )
        if not matched_items:
            item_list = ", ".join(
                f"{it['line_index']}. {it['name']}" for it in open_receipt["items"]
            )
            return BotResponse(
                reply_text=f"🤔 Couldn't match that item. Available items: {item_list}",
                intent="claim_item",
                confidence=confidence,
            )

        name_lookup = {m["phone_number"]: m["alias"] for m in members}
        updated_lines = []
        for it in matched_items:
            merged = list(dict.fromkeys(it["claimed_by"] + claimers))
            self.db.update_item_claims(it["item_id"], merged)
            claimer_names = ", ".join(name_lookup.get(p, p) for p in merged)
            updated_lines.append(
                f"  • #{it['line_index']} *{it['name']}* (₹{it['total_price']:.2f}) → {claimer_names}"
            )

        refreshed = self.db.get_receipt_session(open_receipt["session_id"])
        reply = (
            "✋ *Item Claimed!*\n"
            + "\n".join(updated_lines)
            + "\n\nKeep claiming or reply *'finalize receipt'* to calculate proportional tax & delivery!"
        )
        return BotResponse(
            reply_text=reply,
            intent="claim_item",
            confidence=confidence,
            metadata={"receipt_session": refreshed},
        )

    def _handle_finalize_receipt(
        self,
        sender_number: str,
        group_id: str | None,
        members: list[dict[str, Any]],
        open_receipt: dict[str, Any] | None,
        confidence: float,
    ) -> BotResponse:
        if not open_receipt:
            return BotResponse(
                reply_text="🧾 No open receipt session to finalize.",
                intent="finalize_receipt",
                confidence=confidence,
            )

        limit_msg = self._check_monthly_txn_limit(open_receipt["payer_number"], group_id)
        if limit_msg:
            return BotResponse(reply_text=limit_msg, intent="tier_limit", confidence=confidence)

        member_phones = [m["phone_number"] for m in members]
        final_splits, breakdown = allocate_receipt_splits(open_receipt, member_phones)
        txn = self.db.create_transaction(
            payer_number=open_receipt["payer_number"],
            amount=open_receipt["grand_total"],
            description=f"{open_receipt['merchant']} (Itemized Receipt)",
            splits=[(p, float(amt)) for p, amt in final_splits],
            group_id=group_id,
            payment_method="upi",
            split_rule="itemized_proportional",
        )
        self.db.finalize_receipt_session(open_receipt["session_id"], txn["txn_id"])

        name_lookup = {m["phone_number"]: m["alias"] for m in members}
        payer_name = name_lookup.get(open_receipt["payer_number"], open_receipt["payer_number"])

        lines = []
        for phone, amt in final_splits:
            bd = breakdown[phone]
            who = name_lookup.get(phone, phone)
            fee_sign = "+" if bd["proportional_fees_and_tax"] >= 0 else ""
            lines.append(
                f"  • *{who}*: ₹{amt:.2f} "
                f"(items ₹{bd['items_subtotal']:.2f}, fees/tax {fee_sign}₹{bd['proportional_fees_and_tax']:.2f})"
            )

        reply = (
            f"✅ *Receipt Split Finalized — {open_receipt['merchant']}*\n"
            f"💰 *Grand Total:* ₹{open_receipt['grand_total']:.2f} | *Paid by:* {payer_name}\n\n"
            "*Proportional Breakdown:*\n" + "\n".join(lines)
        )
        return BotResponse(
            reply_text=reply,
            intent="finalize_receipt",
            confidence=confidence,
            metadata={"txn": txn, "breakdown": breakdown},
        )

    @staticmethod
    def _help_text() -> str:
        return (
            "🤖 *SplitBot — WhatsApp AI Expense Splitter*\n\n"
            "*Log Expenses:*\n"
            "• `Paid ₹800 for dinner, split with Swati`\n"
            "• `Spent 1200rs cash on cab with Rahul and Neha`\n"
            "• `Paid 1000 for hotel split with Swati 60/40` _(Premium)_\n\n"
            "*Receipts (Premium):*\n"
            "• Upload a Swiggy/Zomato/dining receipt image\n"
            "• Claim items: `I had the Biryani` or `Swati and I shared Paneer Tikka`\n"
            "• Finish: `finalize receipt`\n\n"
            "*Ledger & Settlement:*\n"
            "• `@SplitBot balances` — View net balances & simplified settlements\n"
            "• `@SplitBot settle with Swati` — Mark dues settled\n"
            "• `@SplitBot export pdf` / `export csv` — Download report _(Premium)_\n"
            "• `@SplitBot upgrade` — Activate Premium tier"
        )
