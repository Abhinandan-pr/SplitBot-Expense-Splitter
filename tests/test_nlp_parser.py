"""Tests for scikit-learn intent classifier and 4-step spaCy/regex expense parser."""

from decimal import Decimal

from app.nlp.intent import IntentClassifier
from app.nlp.parser import ExpenseParser

SAMPLE_MEMBERS = [
    {"phone_number": "+919876543210", "alias": "Abhinav", "display_name": "Abhinav"},
    {"phone_number": "+919876543211", "alias": "Swati", "display_name": "Swati"},
    {"phone_number": "+919876543212", "alias": "Rahul", "display_name": "Rahul"},
    {"phone_number": "+919876543213", "alias": "Neha", "display_name": "Neha"},
]


def test_intent_classification() -> None:
    clf = IntentClassifier()
    assert clf.predict("Paid ₹800 for dinner, split with Swati").intent == "log_expense"
    assert clf.predict("@SplitBot balances").intent == "check_balances"
    assert clf.predict("@SplitBot settle with Swati").intent == "settle_up"
    assert clf.predict("I had the Biryani", has_open_receipt=True).intent == "claim_item"
    assert clf.predict("finalize receipt", has_open_receipt=True).intent == "finalize_receipt"
    assert clf.predict("@SplitBot export pdf").intent == "export_data"


def test_parse_equal_inr_expense() -> None:
    parser = ExpenseParser()
    parsed = parser.parse(
        "Paid ₹800 for dinner, split with Swati",
        sender_number="+919876543210",
        group_members=SAMPLE_MEMBERS,
    )
    assert parsed.payer_number == "+919876543210"
    assert parsed.amount == Decimal("800.00")
    assert parsed.description == "Dinner"
    assert parsed.split_rule == "equal"
    assert dict(parsed.splits) == {
        "+919876543210": Decimal("400.00"),
        "+919876543211": Decimal("400.00"),
    }


def test_parse_custom_ratio_and_payment_method() -> None:
    parser = ExpenseParser()
    parsed = parser.parse(
        "Swati paid 1000rs cash for Uber ride split with Rahul 60/40",
        sender_number="+919876543210",
        group_members=SAMPLE_MEMBERS,
    )
    assert parsed.payer_number == "+919876543211"
    assert parsed.amount == Decimal("1000.00")
    assert parsed.payment_method == "cash"
    assert parsed.split_rule == "ratio:60/40"
    assert dict(parsed.splits) == {
        "+919876543211": Decimal("600.00"),
        "+919876543212": Decimal("400.00"),
    }


def test_parse_three_way_penny_reconciliation() -> None:
    parser = ExpenseParser()
    parsed = parser.parse(
        "INR 100 for snacks with Swati and Rahul",
        sender_number="+919876543210",
        group_members=SAMPLE_MEMBERS,
    )
    splits_dict = dict(parsed.splits)
    assert len(splits_dict) == 3
    assert sum(splits_dict.values()) == Decimal("100.00")
