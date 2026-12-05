# WhatsApp AI Expense Splitter (`SplitBot`)

A payment-agnostic WhatsApp social ledger and micro-SaaS bot built with **FastAPI**, **Polars**, **SQLite**, **spaCy + scikit-learn**, and **Tesseract OCR**.

## Quick Start (Local Simulator & API)

1. Ensure dependencies are installed (`pip install -r requirements.txt` and `python -m spacy download en_core_web_sm`).
2. Run the FastAPI server:
   ```bash
   uvicorn app.main:app --reload
   ```
3. Open `http://127.0.0.1:8000` for the **Interactive WhatsApp Group Chat Simulator & Live Polars Ledger Dashboard**.

## API Endpoints

- `GET /webhook` — Meta WhatsApp Cloud API verification challenge
- `POST /webhook` — Meta WhatsApp Cloud API message ingestion (with `X-Hub-Signature-256` verification)
- `POST /api/simulate/message` — Simulate a WhatsApp group/1-on-1 message
- `POST /api/simulate/receipt` — Upload a receipt image for OCR line-item extraction
- `GET /api/groups/{group_id}/ledger` — Polars-computed net balances & simplified settlements
- `GET /api/groups/{group_id}/export/pdf` & `/csv` — Premium ledger exports

## Running Tests

```bash
pytest -v
```
