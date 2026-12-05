"""Interactive receipt item claiming and proportional tax/delivery/discount allocation."""

from __future__ import annotations

import re
from decimal import Decimal
from typing import Any

from app.nlp.parser import reconcile_splits


def match_claimed_items(
    text: str,
    sender_number: str,
    items: list[dict[str, Any]],
    group_members: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    """
    Match natural language claim messages (e.g. 'I had the Biryani',
    'Swati and I shared the Paneer Tikka', 'claim 1 and 2') to receipt items and claimers.

    Returns (matched_items, claimer_phone_numbers).
    """
    lower = text.lower()
    claimers: list[str] = [sender_number]
    for m in group_members:
        alias = (m.get("alias") or m.get("display_name") or "").strip()
        if not alias:
            continue
        first = alias.split()[0].lower()
        if re.search(rf"\b{re.escape(alias.lower())}\b|\b{re.escape(first)}\b", lower):
            if m["phone_number"] not in claimers:
                claimers.append(m["phone_number"])

    matched_items: list[dict[str, Any]] = []

    # 1. Check explicit index references: "item 1", "#2", "1, 2"
    index_nums = [int(n) for n in re.findall(r"(?:item\s*#?|#)\s*(\d+)", lower)]
    if not index_nums and re.search(r"\bclaim\b", lower):
        index_nums = [int(n) for n in re.findall(r"\b(\d+)\b", lower)]

    for item in items:
        if item["line_index"] in index_nums:
            matched_items.append(item)

    if matched_items:
        return matched_items, claimers

    # 2. Token overlap / substring fuzzy match against item names
    stopwords = {
        "i", "me", "my", "had", "ate", "ordered", "took", "shared", "with", "and",
        "the", "a", "an", "was", "mine", "claim", "item", "for", "split",
    }
    query_tokens = {
        tok for tok in re.findall(r"[a-z0-9]+", lower) if tok not in stopwords and len(tok) >= 3
    }

    best_score = 0
    scored: list[tuple[int, dict[str, Any]]] = []
    for item in items:
        item_name_low = item["name"].lower()
        item_tokens = set(re.findall(r"[a-z0-9]+", item_name_low))
        overlap = len(query_tokens & item_tokens)
        # Boost substring match
        if any(tok in item_name_low for tok in query_tokens):
            overlap += 1
        if overlap > 0:
            scored.append((overlap, item))
            if overlap > best_score:
                best_score = overlap

    if scored:
        # Return items tied at best_score (or all strong matches >= 2)
        for score, item in scored:
            if score == best_score or score >= 2:
                matched_items.append(item)

    return matched_items, claimers


def allocate_receipt_splits(
    session: dict[str, Any],
    fallback_participants: list[str],
) -> tuple[list[tuple[str, Decimal]], dict[str, dict[str, float]]]:
    """
    Compute exact per-participant amounts for a receipt session:
    - Each item is split equally among its claimers.
    - Any unclaimed items are split equally among active participants (or all group members).
    - Taxes, delivery fee, and discounts (net overhead = grand_total - item_sum)
      are allocated proportionally to each participant's item subtotal.
    """
    items = session["items"]
    grand_total = Decimal(str(session["grand_total"]))

    active_claimers: list[str] = []
    for it in items:
        for phone in it.get("claimed_by", []):
            if phone not in active_claimers:
                active_claimers.append(phone)

    participants = active_claimers if active_claimers else list(dict.fromkeys(fallback_participants))
    if not participants:
        participants = [session["payer_number"]]

    item_subtotals: dict[str, Decimal] = {p: Decimal("0.00") for p in participants}

    for it in items:
        price = Decimal(str(it["total_price"]))
        claimers = [p for p in it.get("claimed_by", []) if p in item_subtotals]
        target_group = claimers if claimers else participants
        weights = [Decimal("1") for _ in target_group]
        for phone, share in reconcile_splits(price, weights, target_group):
            item_subtotals[phone] += share

    ordered_phones = list(item_subtotals.keys())
    weights = [item_subtotals[p] for p in ordered_phones]
    final_splits = reconcile_splits(grand_total, weights, ordered_phones)

    breakdown: dict[str, dict[str, float]] = {}
    items_sum = sum(weights) or Decimal("1")
    net_overhead = grand_total - sum(Decimal(str(it["total_price"])) for it in items)

    for phone, final_amt in final_splits:
        base = item_subtotals[phone]
        prop_overhead = (net_overhead * base / items_sum) if items_sum > 0 else Decimal("0")
        breakdown[phone] = {
            "items_subtotal": float(round(base, 2)),
            "proportional_fees_and_tax": float(round(prop_overhead, 2)),
            "total_owed": float(final_amt),
        }

    return final_splits, breakdown
