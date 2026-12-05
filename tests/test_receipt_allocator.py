"""Tests for receipt parsing, PNG generation, interactive claiming, and proportional tax allocation."""

from decimal import Decimal

from app.ocr.allocator import allocate_receipt_splits, match_claimed_items
from app.ocr.receipt_parser import (
    SAMPLE_RECEIPTS,
    generate_sample_receipt_png,
    parse_receipt_image,
    parse_receipt_text,
)

MEMBERS = [
    {"phone_number": "+911", "alias": "Abhinav"},
    {"phone_number": "+912", "alias": "Swati"},
    {"phone_number": "+913", "alias": "Rahul"},
]


def test_parse_swiggy_receipt_text_and_png() -> None:
    parsed = parse_receipt_text(SAMPLE_RECEIPTS["swiggy"])
    assert len(parsed.items) == 4
    assert parsed.subtotal == 900.0
    assert parsed.delivery_fee == 45.0
    assert parsed.tax_amount == 55.0
    assert parsed.discount_amount == 50.0
    assert parsed.grand_total == 950.0

    png = generate_sample_receipt_png("swiggy")
    from_img = parse_receipt_image(png)
    assert len(from_img.items) == 4
    assert from_img.grand_total == 950.0


def test_item_claiming_and_proportional_tax_allocation() -> None:
    items = [
        {"item_id": 1, "line_index": 1, "name": "Hyderabadi Chicken Biryani", "total_price": 400.0, "claimed_by": []},
        {"item_id": 2, "line_index": 2, "name": "Paneer Tikka Starter", "total_price": 200.0, "claimed_by": []},
    ]
    matched_biryani, claimers_a = match_claimed_items("I had the Biryani", "+911", items, MEMBERS)
    assert [m["line_index"] for m in matched_biryani] == [1]
    assert claimers_a == ["+911"]
    items[0]["claimed_by"] = claimers_a

    matched_paneer, claimers_b = match_claimed_items("Swati and I shared the Paneer Tikka", "+911", items, MEMBERS)
    assert [m["line_index"] for m in matched_paneer] == [2]
    assert set(claimers_b) == {"+911", "+912"}
    items[1]["claimed_by"] = claimers_b

    # Item subtotals: Abhinav = 400 + 100 = 500; Swati = 100. Total items = 600.
    # Grand total = 660 (10% tax/delivery overhead = +60).
    # Proportional final: Abhinav = 550.00, Swati = 110.00.
    session = {
        "payer_number": "+911",
        "grand_total": 660.0,
        "items": items,
    }
    splits, breakdown = allocate_receipt_splits(session, ["+911", "+912", "+913"])
    splits_map = dict(splits)
    assert splits_map == {"+911": Decimal("550.00"), "+912": Decimal("110.00")}
    assert sum(splits_map.values()) == Decimal("660.00")
    assert breakdown["+911"]["proportional_fees_and_tax"] == 50.0
    assert breakdown["+912"]["proportional_fees_and_tax"] == 10.0
