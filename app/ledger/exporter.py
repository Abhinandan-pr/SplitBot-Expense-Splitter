"""PDF and CSV/Sheets report exporters for Premium users."""

from __future__ import annotations

import csv
import io

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app.ledger.engine import LedgerSummary


def export_group_csv(summary: LedgerSummary, group_name: str) -> bytes:
    """Export transactions and split allocations as UTF-8 CSV (Google Sheets ready)."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "Group",
            "Txn_ID",
            "Date_UTC",
            "Description",
            "Payer",
            "Total_Amount_INR",
            "Payment_Method",
            "Split_Rule",
            "Ower",
            "Amount_Owed_INR",
            "Settled",
        ]
    )
    for txn in summary.transactions:
        if not txn["splits"]:
            writer.writerow(
                [
                    group_name,
                    txn["txn_id"],
                    txn["date"],
                    txn["description"],
                    txn["payer_name"],
                    f"{txn['amount']:.2f}",
                    txn["payment_method"],
                    txn["split_rule"],
                    "",
                    "",
                    "",
                ]
            )
            continue
        for sp in txn["splits"]:
            writer.writerow(
                [
                    group_name,
                    txn["txn_id"],
                    txn["date"],
                    txn["description"],
                    txn["payer_name"],
                    f"{txn['amount']:.2f}",
                    txn["payment_method"],
                    txn["split_rule"],
                    sp["ower_name"],
                    f"{sp['amount_owed']:.2f}",
                    "Yes" if sp["settled_flag"] else "No",
                ]
            )
    return buf.getvalue().encode("utf-8")


def export_group_pdf(summary: LedgerSummary, group_name: str) -> bytes:
    """Generate a formatted PDF statement using ReportLab."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, title=f"SplitBot Report - {group_name}")
    styles = getSampleStyleSheet()
    elements = []

    elements.append(Paragraph(f"WhatsApp AI Expense Splitter — {group_name}", styles["Title"]))
    elements.append(
        Paragraph(
            f"Total Group Spend: INR {summary.total_spend:,.2f} | Transactions: {summary.transaction_count}",
            styles["Normal"],
        )
    )
    elements.append(Spacer(1, 14))

    # Simplified Settlements
    elements.append(Paragraph("Simplified Settlement Plan", styles["Heading2"]))
    if summary.simplified_settlements:
        settle_rows = [["From", "To", "Amount (INR)"]]
        for s in summary.simplified_settlements:
            settle_rows.append([s["from_name"], s["to_name"], f"{s['amount']:,.2f}"])
        t_settle = Table(settle_rows, colWidths=[170, 170, 120])
        t_settle.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#075E54")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.white]),
                ]
            )
        )
        elements.append(t_settle)
    else:
        elements.append(Paragraph("All balances are settled!", styles["Normal"]))
    elements.append(Spacer(1, 16))

    # Transactions Table
    elements.append(Paragraph("Expense Ledger", styles["Heading2"]))
    txn_rows = [["Date", "Description", "Payer", "Method", "Amount (INR)"]]
    for txn in summary.transactions:
        txn_rows.append(
            [
                txn["date"][:10],
                txn["description"][:32],
                txn["payer_name"],
                txn["payment_method"].upper(),
                f"{txn['amount']:,.2f}",
            ]
        )
    if len(txn_rows) == 1:
        txn_rows.append(["-", "No transactions recorded", "-", "-", "0.00"])

    t_txns = Table(txn_rows, colWidths=[80, 175, 90, 70, 85])
    t_txns.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#128C7E")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.white]),
            ]
        )
    )
    elements.append(t_txns)

    doc.build(elements)
    return buf.getvalue()
