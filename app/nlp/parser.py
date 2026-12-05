"""4-step NLP expense parsing engine using spaCy NER and multi-currency regex."""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from functools import lru_cache
from typing import Any

import spacy
from spacy.language import Language

CURRENCY_PATTERNS = [
    # Prefix symbols/codes: ₹800, ₹ 1,250.50, Rs. 800, INR 800, $45.50
    re.compile(
        r"(?P<curr>₹|rs\.?|inr|\$|usd|eur|€)\s*(?P<amt>\d[\d,]*(?:\.\d{1,2})?)",
        re.IGNORECASE,
    ),
    # Suffix codes: 800rs, 800 INR, 800/-
    re.compile(
        r"(?P<amt>\d[\d,]*(?:\.\d{1,2})?)\s*(?P<curr>rs\.?|inr|/-)",
        re.IGNORECASE,
    ),
    # Bare number after payment verbs: "paid 800 for dinner"
    re.compile(
        r"(?:\bpaid\b|\bspent\b|\bbill\b|\bcost\b|\btotal\b|\bof\b)\s+(?P<amt>\d[\d,]*(?:\.\d{1,2})?)\b",
        re.IGNORECASE,
    ),
]

RATIO_PATTERN = re.compile(r"\b(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?(?:\s*/\s*\d+(?:\.\d+)?)*)\b")
PERCENT_PATTERN = re.compile(r"(\d+(?:\.\d+)?)\s*%")

PAYMENT_METHOD_PATTERNS = {
    "upi": re.compile(r"\b(upi|gpay|phonepe|paytm|bhim)\b", re.IGNORECASE),
    "credit_card": re.compile(r"\b(credit\s*card|cc|card|visa|mastercard|amex)\b", re.IGNORECASE),
    "cash": re.compile(r"\b(cash)\b", re.IGNORECASE),
}


@dataclass
class ParsedExpense:
    payer_number: str
    payer_name: str
    amount: Decimal
    currency: str
    description: str
    participant_numbers: list[str]
    participant_names: list[str]
    split_rule: str
    splits: list[tuple[str, Decimal]]
    payment_method: str
    detected_ner_persons: list[str]
    unmatched_names: list[str]


@lru_cache(maxsize=1)
def get_spacy_nlp() -> Language:
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        return spacy.blank("en")


def _quantize(val: Decimal) -> Decimal:
    return val.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def reconcile_splits(total: Decimal, weights: list[Decimal], participants: list[str]) -> list[tuple[str, Decimal]]:
    """Allocate `total` across `participants` proportionally by `weights`, adjusting rounding drift on last share."""
    if not participants:
        return []
    total_q = _quantize(total)
    weight_sum = sum(weights)
    if weight_sum <= Decimal("0"):
        weights = [Decimal("1") for _ in participants]
        weight_sum = Decimal(len(participants))

    allocated: list[Decimal] = []
    running = Decimal("0.00")
    for idx, w in enumerate(weights):
        if idx == len(weights) - 1:
            share = _quantize(total_q - running)
        else:
            share = _quantize((total_q * w) / weight_sum)
            running += share
        allocated.append(share)
    return list(zip(participants, allocated))


class ExpenseParser:
    """Implements the 4-step NLP pipeline: Payer -> Amount -> Participants -> Split Rule."""

    def __init__(self) -> None:
        self.nlp = get_spacy_nlp()

    def extract_amount(self, text: str) -> tuple[Decimal | None, str]:
        for pattern in CURRENCY_PATTERNS:
            m = pattern.search(text)
            if m:
                raw_amt = m.group("amt").replace(",", "")
                curr = m.groupdict().get("curr") or "INR"
                curr_norm = (
                    "INR"
                    if curr.lower().rstrip(".") in ("₹", "rs", "inr", "/-")
                    else ("USD" if curr in ("$", "usd", "USD") else curr.upper())
                )
                return _quantize(Decimal(raw_amt)), curr_norm
        return None, "INR"

    def extract_payment_method(self, text: str) -> str:
        for method, pat in PAYMENT_METHOD_PATTERNS.items():
            if pat.search(text):
                return method
        return "unspecified"

    def extract_description(self, text: str, member_names: list[str]) -> str:
        # Try explicit "for <item>" clause first
        m = re.search(
            r"\bfor\s+([a-zA-Z0-9 &'_-]{2,40}?)(?=\s*(?:,|split|with|among|between|via|using|by|\bpaid\b|\d+%|\d+/\d+|$))",
            text,
            re.IGNORECASE,
        )
        if m:
            desc = m.group(1).strip(" .,-")
            if desc:
                return desc.title()

        # Fallback: strip currency, numbers, member names, and boilerplate verbs
        cleaned = re.sub(r"(?:₹|rs\.?|inr|\$)\s*\d[\d,]*(?:\.\d{1,2})?", "", text, flags=re.IGNORECASE)
        cleaned = re.sub(r"\d[\d,]*(?:\.\d{1,2})?\s*(?:rs\.?|inr|/-)", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\b\d+\s*/\s*\d+(?:\s*/\s*\d+)*\b", "", cleaned)
        for name in member_names:
            cleaned = re.sub(rf"\b{re.escape(name)}\b", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(
            r"\b(i|me|paid|spent|bought|split|equally|with|among|between|everyone|all|via|cash|upi|credit|card|for|the|a|an|and|by)\b",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(r"[^\w\s&-]", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned.title() if cleaned else "Group Expense"

    def parse(
        self,
        text: str,
        sender_number: str,
        group_members: list[dict[str, Any]],
    ) -> ParsedExpense:
        """
        Execute the 4-step parsing pipeline against active group member profiles.

        `group_members` items must include `phone_number` and `alias` (or `display_name`).
        """
        doc = self.nlp(text)
        ner_persons = [ent.text.strip() for ent in doc.ents if ent.label_ == "PERSON"]

        # Build lookup from lowercase name/alias -> member dict
        name_to_member: dict[str, dict[str, Any]] = {}
        member_by_phone: dict[str, dict[str, Any]] = {}
        for m in group_members:
            phone = m["phone_number"]
            alias = (m.get("alias") or m.get("display_name") or phone).strip()
            member_by_phone[phone] = {**m, "alias": alias}
            name_to_member[alias.lower()] = member_by_phone[phone]
            first_word = alias.split()[0].lower()
            if first_word not in name_to_member:
                name_to_member[first_word] = member_by_phone[phone]

        sender_member = member_by_phone.get(
            sender_number,
            {"phone_number": sender_number, "alias": sender_number},
        )

        # ------------------------------------------------------------------
        # Step 1: Identify Payer (default: sender unless "<Name> paid ..." appears)
        # ------------------------------------------------------------------
        payer_number = sender_number
        payer_name = sender_member["alias"]
        payer_match = re.search(r"\b([A-Za-z]+)\s+paid\b", text, re.IGNORECASE)
        if payer_match:
            candidate = payer_match.group(1).lower()
            if candidate not in ("i", "me", "we"):
                matched_payer = name_to_member.get(candidate)
                if matched_payer:
                    payer_number = matched_payer["phone_number"]
                    payer_name = matched_payer["alias"]

        # ------------------------------------------------------------------
        # Step 2: Extract Amount (multi-currency regex)
        # ------------------------------------------------------------------
        amount, currency = self.extract_amount(text)
        if amount is None or amount <= Decimal("0"):
            raise ValueError(
                "Could not find a valid expense amount. Example: 'Paid ₹800 for dinner, split with Swati'"
            )

        # ------------------------------------------------------------------
        # Step 3: Identify Participants (spaCy NER + group profile matching)
        # ------------------------------------------------------------------
        participants: list[str] = []
        unmatched_names: list[str] = []

        lower_text = text.lower()
        if re.search(r"\b(everyone|all|group|everybody)\b", lower_text):
            participants = [m["phone_number"] for m in group_members]
        else:
            # Always include payer unless explicitly excluded
            participants.append(payer_number)
            # Match known group member names in text
            for name_key, member in name_to_member.items():
                if re.search(rf"\b{re.escape(name_key)}\b", lower_text):
                    if member["phone_number"] not in participants:
                        participants.append(member["phone_number"])

            # Also check if "me" / "I" was mentioned when someone else paid
            if re.search(r"\b(me|i)\b", lower_text) and sender_number not in participants:
                participants.append(sender_number)

            # Flag spaCy PERSON entities + explicit "with/among/between <Names>" candidates not in group profiles
            clause_candidates: list[str] = []
            clause_match = re.search(
                r"\b(?:with|among|between)\s+([A-Za-z0-9 ,&]+?)(?=\s*(?:\d+%|\d+/\d+|via\b|using\b|for\b|$))",
                text,
                re.IGNORECASE,
            )
            if clause_match:
                ignore_words = {
                    "me", "i", "us", "everyone", "everybody", "all", "group",
                    "cash", "upi", "card", "credit", "split", "equally", "and",
                }
                raw_chunk = re.sub(r"\band\b|&", ",", clause_match.group(1), flags=re.IGNORECASE)
                for part in raw_chunk.split(","):
                    tok = part.strip()
                    if tok and tok.lower() not in ignore_words and re.fullmatch(r"[A-Za-z][A-Za-z .'-]{0,25}", tok):
                        clause_candidates.append(tok)

            for person in list(dict.fromkeys(ner_persons + clause_candidates)):
                p_low = person.lower()
                if p_low not in name_to_member and not any(
                    p_low in k for k in name_to_member
                ):
                    if person not in unmatched_names:
                        unmatched_names.append(person)

            # Fallback: if only payer found and group has members, check if "split" implies full group
            if len(participants) == 1 and re.search(r"\bsplit\b", lower_text) and len(group_members) > 1:
                participants = [m["phone_number"] for m in group_members]

        participant_names = [
            member_by_phone.get(p, {"alias": p})["alias"] for p in participants
        ]

        # ------------------------------------------------------------------
        # Step 4: Determine Split Rule (custom ratios / percentages / 1/N equal)
        # ------------------------------------------------------------------
        ratio_match = RATIO_PATTERN.search(text)
        pct_matches = PERCENT_PATTERN.findall(text)

        split_rule = "equal"
        weights: list[Decimal] = [Decimal("1") for _ in participants]

        if ratio_match:
            raw_parts = [Decimal(p.strip()) for p in ratio_match.group(0).split("/")]
            if len(raw_parts) == len(participants):
                weights = raw_parts
                split_rule = f"ratio:{ratio_match.group(0).replace(' ', '')}"
        elif pct_matches and len(pct_matches) == len(participants):
            raw_pcts = [Decimal(p) for p in pct_matches]
            if sum(raw_pcts) > Decimal("0"):
                weights = raw_pcts
                split_rule = "percentage:" + "/".join(pct_matches)

        splits = reconcile_splits(amount, weights, participants)
        payment_method = self.extract_payment_method(text)
        description = self.extract_description(
            text, [m.get("alias", "") for m in group_members]
        )

        return ParsedExpense(
            payer_number=payer_number,
            payer_name=payer_name,
            amount=amount,
            currency=currency,
            description=description,
            participant_numbers=participants,
            participant_names=participant_names,
            split_rule=split_rule,
            splits=splits,
            payment_method=payment_method,
            detected_ner_persons=ner_persons,
            unmatched_names=unmatched_names,
        )
