"""High-speed multi-threaded ledger engine powered by Polars."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import polars as pl

from app.db import Database


@dataclass
class LedgerSummary:
    group_id: str | None
    total_spend: float
    transaction_count: int
    member_balances: list[dict[str, Any]]
    simplified_settlements: list[dict[str, Any]]
    transactions: list[dict[str, Any]]


class LedgerEngine:
    """Computes net balances and simplified debt settlements using Polars DataFrames."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def compute_ledger(self, group_id: str | None = None) -> LedgerSummary:
        txns, splits = self.db.fetch_transactions_and_splits(group_id=group_id)
        members = self.db.get_group_members(group_id) if group_id else []

        name_map: dict[str, str] = {
            m["phone_number"]: (m.get("alias") or m.get("display_name") or m["phone_number"])
            for m in members
        }

        if not txns:
            return LedgerSummary(
                group_id=group_id,
                total_spend=0.0,
                transaction_count=0,
                member_balances=[
                    {
                        "phone_number": m["phone_number"],
                        "name": name_map[m["phone_number"]],
                        "total_paid": 0.0,
                        "net_balance": 0.0,
                    }
                    for m in members
                ],
                simplified_settlements=[],
                transactions=[],
            )

        txns_df = pl.DataFrame(
            {
                "txn_id": [t["txn_id"] for t in txns],
                "date": [t["date"] for t in txns],
                "payer_number": [t["payer_number"] for t in txns],
                "amount": [float(t["amount"]) for t in txns],
                "description": [t["description"] for t in txns],
                "payment_method": [t.get("payment_method", "unspecified") for t in txns],
                "split_rule": [t.get("split_rule", "equal") for t in txns],
            }
        )

        # Ensure every participant appears in name_map even in 1-on-1 chats
        for t in txns:
            if t["payer_number"] not in name_map:
                u = self.db.get_user(t["payer_number"])
                name_map[t["payer_number"]] = u["display_name"] if u else t["payer_number"]

        total_spend = round(float(txns_df["amount"].sum()), 2)

        # Total paid per user via Polars group_by
        paid_df = txns_df.group_by("payer_number").agg(
            pl.col("amount").sum().alias("total_paid")
        )
        paid_map: dict[str, float] = {
            row["payer_number"]: round(float(row["total_paid"]), 2)
            for row in paid_df.iter_rows(named=True)
        }

        net_map: dict[str, float] = {p: 0.0 for p in name_map}

        if splits:
            for s in splits:
                if s["ower_number"] not in name_map:
                    u = self.db.get_user(s["ower_number"])
                    name_map[s["ower_number"]] = u["display_name"] if u else s["ower_number"]
                    net_map[s["ower_number"]] = 0.0

            splits_df = pl.DataFrame(
                {
                    "txn_id": [s["txn_id"] for s in splits],
                    "ower_number": [s["ower_number"] for s in splits],
                    "amount_owed": [float(s["amount_owed"]) for s in splits],
                    "settled_flag": [int(s["settled_flag"]) for s in splits],
                }
            )

            unsettled = (
                splits_df.filter(pl.col("settled_flag") == 0)
                .join(
                    txns_df.select(["txn_id", "payer_number"]),
                    on="txn_id",
                    how="inner",
                )
                .filter(pl.col("ower_number") != pl.col("payer_number"))
            )

            if unsettled.height > 0:
                credits = unsettled.group_by("payer_number").agg(
                    pl.col("amount_owed").sum().alias("credit")
                )
                debits = unsettled.group_by("ower_number").agg(
                    pl.col("amount_owed").sum().alias("debit")
                )
                for row in credits.iter_rows(named=True):
                    net_map[row["payer_number"]] = net_map.get(row["payer_number"], 0.0) + float(row["credit"])
                for row in debits.iter_rows(named=True):
                    net_map[row["ower_number"]] = net_map.get(row["ower_number"], 0.0) - float(row["debit"])

        member_balances = [
            {
                "phone_number": phone,
                "name": name,
                "total_paid": round(paid_map.get(phone, 0.0), 2),
                "net_balance": round(net_map.get(phone, 0.0), 2),
            }
            for phone, name in name_map.items()
        ]
        member_balances.sort(key=lambda x: x["net_balance"], reverse=True)

        simplified = self._simplify_debts(net_map, name_map)

        # Attach readable payer names & split summaries to recent transactions
        splits_by_txn: dict[str, list[dict[str, Any]]] = {}
        for s in splits:
            splits_by_txn.setdefault(s["txn_id"], []).append(
                {
                    "ower_number": s["ower_number"],
                    "ower_name": name_map.get(s["ower_number"], s["ower_number"]),
                    "amount_owed": round(float(s["amount_owed"]), 2),
                    "settled_flag": bool(s["settled_flag"]),
                }
            )

        enriched_txns = []
        for t in reversed(txns):
            enriched_txns.append(
                {
                    "txn_id": t["txn_id"],
                    "date": t["date"],
                    "payer_number": t["payer_number"],
                    "payer_name": name_map.get(t["payer_number"], t["payer_number"]),
                    "amount": round(float(t["amount"]), 2),
                    "description": t["description"],
                    "payment_method": t.get("payment_method", "unspecified"),
                    "split_rule": t.get("split_rule", "equal"),
                    "splits": splits_by_txn.get(t["txn_id"], []),
                }
            )

        return LedgerSummary(
            group_id=group_id,
            total_spend=total_spend,
            transaction_count=len(txns),
            member_balances=member_balances,
            simplified_settlements=simplified,
            transactions=enriched_txns,
        )

    @staticmethod
    def _simplify_debts(
        net_map: dict[str, float], name_map: dict[str, str]
    ) -> list[dict[str, Any]]:
        """Greedy minimum-cash-flow debt simplification."""
        creditors: list[list[Any]] = []
        debtors: list[list[Any]] = []
        for phone, bal in net_map.items():
            rounded = round(bal, 2)
            if rounded > 0.01:
                creditors.append([phone, rounded])
            elif rounded < -0.01:
                debtors.append([phone, -rounded])

        creditors.sort(key=lambda x: x[1], reverse=True)
        debtors.sort(key=lambda x: x[1], reverse=True)

        settlements: list[dict[str, Any]] = []
        i = j = 0
        while i < len(debtors) and j < len(creditors):
            d_phone, d_amt = debtors[i]
            c_phone, c_amt = creditors[j]
            transfer = round(min(d_amt, c_amt), 2)
            if transfer > 0:
                settlements.append(
                    {
                        "from_phone": d_phone,
                        "from_name": name_map.get(d_phone, d_phone),
                        "to_phone": c_phone,
                        "to_name": name_map.get(c_phone, c_phone),
                        "amount": transfer,
                    }
                )
            debtors[i][1] = round(d_amt - transfer, 2)
            creditors[j][1] = round(c_amt - transfer, 2)
            if debtors[i][1] <= 0.01:
                i += 1
            if creditors[j][1] <= 0.01:
                j += 1
        return settlements
