"""Lightweight intent classifier using scikit-learn TF-IDF + LogisticRegression."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

TRAINING_EXAMPLES: list[tuple[str, str]] = [
    # log_expense
    ("Paid ₹800 for dinner, split with Swati", "log_expense"),
    ("Paid 1200rs for Uber ride with Rahul and Neha", "log_expense"),
    ("I spent INR 450 on coffee cash with Swati", "log_expense"),
    ("Swati paid 2400 for hotel booking split equally", "log_expense"),
    ("Bought groceries for 650rs via credit card", "log_expense"),
    ("Spent 300 on snacks split 60/40 with Rahul", "log_expense"),
    ("Paid 1500 UPI for lunch with everyone", "log_expense"),
    ("Cab fare ₹320 split between me and Neha", "log_expense"),
    ("Dinner bill 1800rs paid by me", "log_expense"),
    ("Paid 500 cash for drinks with Swati", "log_expense"),
    # check_balances
    ("@SplitBot balances", "check_balances"),
    ("show balances", "check_balances"),
    ("who owes whom", "check_balances"),
    ("what is my balance", "check_balances"),
    ("check group summary", "check_balances"),
    ("how much do I owe Swati", "check_balances"),
    ("ledger summary please", "check_balances"),
    # settle_up
    ("@SplitBot settle with Swati", "settle_up"),
    ("settled up with Rahul", "settle_up"),
    ("mark Swati as settled", "settle_up"),
    ("settle all dues", "settle_up"),
    ("cleared my balance with Neha", "settle_up"),
    # claim_item
    ("I had the Biryani", "claim_item"),
    ("I ate the Butter Chicken", "claim_item"),
    ("Swati and I shared the Paneer Tikka", "claim_item"),
    ("claim item 1 and 2", "claim_item"),
    ("mine was the Masala Chai", "claim_item"),
    ("I ordered the Margherita Pizza", "claim_item"),
    # finalize_receipt
    ("finalize receipt", "finalize_receipt"),
    ("done claiming items", "finalize_receipt"),
    ("split the receipt now", "finalize_receipt"),
    ("confirm receipt split", "finalize_receipt"),
    # export_data
    ("@SplitBot export pdf", "export_data"),
    ("export csv report", "export_data"),
    ("download google sheets export", "export_data"),
    ("send monthly statement pdf", "export_data"),
    # upgrade_tier
    ("@SplitBot upgrade", "upgrade_tier"),
    ("upgrade to premium", "upgrade_tier"),
    ("switch to pro plan", "upgrade_tier"),
    # help
    ("help", "help"),
    ("what can you do", "help"),
    ("commands list", "help"),
    ("hi splitbot", "help"),
]


@dataclass(frozen=True)
class IntentResult:
    intent: str
    confidence: float


class IntentClassifier:
    """Hybrid rule + scikit-learn classifier for zero-API-cost intent detection."""

    def __init__(self) -> None:
        texts = [t for t, _ in TRAINING_EXAMPLES]
        labels = [lbl for _, lbl in TRAINING_EXAMPLES]
        self.pipeline: Pipeline = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
                ("clf", LogisticRegression(max_iter=500, C=3.0)),
            ]
        )
        self.pipeline.fit(texts, labels)

    def predict(self, text: str, has_open_receipt: bool = False) -> IntentResult:
        cleaned = re.sub(r"@splitbot\b", "", text, flags=re.IGNORECASE).strip()
        lower = cleaned.lower()

        # Deterministic command shortcuts first
        if re.search(r"\b(balances?|who owes|summary|ledger)\b", lower):
            return IntentResult("check_balances", 0.99)
        if re.search(r"\b(export|pdf|csv|sheets?)\b", lower) and not re.search(
            r"\bpaid\b|\bspent\b|\b₹|\brs\b|\binr\b", lower
        ):
            return IntentResult("export_data", 0.98)
        if re.search(r"\b(upgrade|premium|subscription)\b", lower) and not re.search(
            r"\bpaid\b|\bspent\b|\b₹|\brs\b", lower
        ):
            return IntentResult("upgrade_tier", 0.98)
        if re.search(r"\b(finalize|done claiming|split receipt|confirm receipt)\b", lower):
            return IntentResult("finalize_receipt", 0.98)
        if re.search(r"\b(settle|settled|clear dues)\b", lower):
            return IntentResult("settle_up", 0.97)
        if lower in {"help", "hi", "hello", "start", "commands"}:
            return IntentResult("help", 0.99)
        if re.match(
            r"^(new group|create group|switch group|use group|groups|list groups|add\s+[a-zA-Z]+)\b",
            lower,
        ):
            return IntentResult("manage_group", 0.98)

        # If an open receipt session exists and message looks like item claiming
        if has_open_receipt and re.search(
            r"\b(i had|i ate|i ordered|shared|claim|mine was|my item)\b", lower
        ):
            return IntentResult("claim_item", 0.96)

        # If an explicit currency/amount + payment verb is present, prioritize log_expense
        if re.search(r"(?:₹|rs\.?|inr|\$)\s*\d|\d+\s*(?:rs|inr)\b", lower) and re.search(
            r"\b(paid|spent|bought|bill|split|for)\b", lower
        ):
            return IntentResult("log_expense", 0.96)

        probs = self.pipeline.predict_proba([cleaned or text])[0]
        classes = self.pipeline.classes_
        best_idx = int(probs.argmax())
        return IntentResult(intent=str(classes[best_idx]), confidence=float(probs[best_idx]))


@lru_cache(maxsize=1)
def get_intent_classifier() -> IntentClassifier:
    return IntentClassifier()
