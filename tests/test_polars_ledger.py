"""Tests for Polars ledger aggregation, debt simplification, and PDF/CSV export."""

from app.db import Database
from app.ledger.engine import LedgerEngine
from app.ledger.exporter import export_group_csv, export_group_pdf


def test_polars_ledger_and_debt_simplification() -> None:
    db = Database(":memory:")
    gid = db.seed_demo_workspace()
    engine = LedgerEngine(db)

    # Abhinav pays 600 split equally with Swati & Rahul (200 each -> Swati -200, Rahul -200, Abhinav +400)
    db.create_transaction(
        payer_number="+919876543210",
        amount=600.0,
        description="Dinner",
        splits=[
            ("+919876543210", 200.0),
            ("+919876543211", 200.0),
            ("+919876543212", 200.0),
        ],
        group_id=gid,
    )
    # Swati pays 400 split equally with Rahul (200 each -> Rahul owes Swati 200)
    # Net: Abhinav +400, Swati 0, Rahul -400 -> simplifies to 1 transfer: Rahul -> Abhinav 400!
    db.create_transaction(
        payer_number="+919876543211",
        amount=400.0,
        description="Cab",
        splits=[
            ("+919876543211", 200.0),
            ("+919876543212", 200.0),
        ],
        group_id=gid,
    )

    summary = engine.compute_ledger(gid)
    assert summary.total_spend == 1000.0
    assert summary.transaction_count == 2
    assert len(summary.simplified_settlements) == 1
    assert summary.simplified_settlements[0]["from_name"] == "Rahul"
    assert summary.simplified_settlements[0]["to_name"] == "Abhinav"
    assert summary.simplified_settlements[0]["amount"] == 400.0

    # Export PDF & CSV
    pdf = export_group_pdf(summary, "Goa Trip 2026")
    assert pdf.startswith(b"%PDF")
    csv_text = export_group_csv(summary, "Goa Trip 2026").decode("utf-8")
    assert "Dinner" in csv_text and "Cab" in csv_text

    # Settle and verify zero remaining settlements
    db.settle_between(gid, "+919876543212")
    settled_summary = engine.compute_ledger(gid)
    assert settled_summary.simplified_settlements == []
