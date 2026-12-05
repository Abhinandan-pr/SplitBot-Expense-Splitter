"""Receipt OCR extraction (Tesseract + OpenCV/Pillow) and structured line-item parser."""

from __future__ import annotations

import io
import re
import shutil
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_HALF_UP

import cv2
import numpy as np
import pytesseract
from PIL import Image, ImageDraw, ImageFont
from PIL.PngImagePlugin import PngInfo

SAMPLE_RECEIPTS: dict[str, str] = {
    "swiggy": """SWIGGY ORDER #SWG-84920
Biryani Blues - Indiranagar
1 x Hyderabadi Chicken Biryani    360.00
1 x Paneer Tikka Starter          280.00
2 x Butter Naan                   120.00
1 x Mango Lassi                   140.00
Item Total                        900.00
Delivery Fee                       45.00
GST & Restaurant Charges           55.00
Discount                          -50.00
Grand Total                       950.00
""",
    "zomato": """ZOMATO DELIVERY #ZMT-33109
Toscano Artisanal Pizza
1 x Margherita Pizza              420.00
1 x Truffle Mushroom Pasta        480.00
2 x Iced Lemon Tea                240.00
Item Total                       1140.00
Delivery Charge                    40.00
CGST + SGST                        70.00
Promo Discount                   -100.00
To Pay                           1150.00
""",
}


@dataclass
class ReceiptLineItem:
    name: str
    quantity: int
    total_price: float


@dataclass
class ParsedReceipt:
    merchant: str
    items: list[ReceiptLineItem] = field(default_factory=list)
    subtotal: float = 0.0
    tax_amount: float = 0.0
    delivery_fee: float = 0.0
    discount_amount: float = 0.0
    grand_total: float = 0.0
    raw_text: str = ""
    ocr_engine: str = "tesseract"


_QTY_ITEM_PRICE_RE = re.compile(
    r"^(?:(?P<qty>\d+)\s*[xX×]\s*)?(?P<name>[A-Za-z][A-Za-z0-9 &/'\-().]{1,45}?)\s+(?:₹|Rs\.?|INR)?\s*(?P<price>-?\d[\d,]*(?:\.\d{1,2})?)\s*$"
)
_SUMMARY_KEYWORDS = {
    "subtotal": ("item total", "sub total", "subtotal", "items total"),
    "tax": ("gst", "cgst", "sgst", "tax", "taxes", "vat", "service charge", "restaurant charges"),
    "delivery": ("delivery", "packing", "packaging", "platform fee"),
    "discount": ("discount", "promo", "coupon", "savings", "offer"),
    "total": ("grand total", "total payable", "to pay", "net payable", "bill total", "total"),
}


def _to_float(raw: str) -> float:
    return float(Decimal(raw.replace(",", "")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def parse_receipt_text(raw_text: str, ocr_engine: str = "text") -> ParsedReceipt:
    """Parse raw OCR receipt text into structured line items, taxes, delivery fees, and discounts."""
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    merchant = "Restaurant / Delivery Order"
    for ln in lines[:3]:
        if not re.search(r"(order\s*#|receipt|invoice|tax|\d+\.\d{2})", ln, re.IGNORECASE):
            merchant = ln[:60]
            break
        elif any(brand in ln.lower() for brand in ("swiggy", "zomato", "blinkit", "zepto")):
            merchant = ln.split("#")[0].strip().title()

    items: list[ReceiptLineItem] = []
    subtotal = 0.0
    tax_amount = 0.0
    delivery_fee = 0.0
    discount_amount = 0.0
    grand_total = 0.0

    for ln in lines:
        low = ln.lower()
        # Check if summary line
        price_match = re.search(r"(-?\d[\d,]*(?:\.\d{1,2})?)\s*$", ln)
        matched_summary = False
        if price_match:
            val = _to_float(price_match.group(1))
            if any(k in low for k in _SUMMARY_KEYWORDS["discount"]):
                discount_amount += abs(val)
                matched_summary = True
            elif any(k in low for k in _SUMMARY_KEYWORDS["delivery"]):
                delivery_fee += abs(val)
                matched_summary = True
            elif any(k in low for k in _SUMMARY_KEYWORDS["tax"]):
                tax_amount += abs(val)
                matched_summary = True
            elif any(k in low for k in _SUMMARY_KEYWORDS["subtotal"]):
                subtotal = abs(val)
                matched_summary = True
            elif any(k in low for k in _SUMMARY_KEYWORDS["total"]):
                grand_total = abs(val)
                matched_summary = True

        if matched_summary:
            continue

        item_m = _QTY_ITEM_PRICE_RE.match(ln)
        if item_m:
            qty = int(item_m.group("qty") or 1)
            name = item_m.group("name").strip(" -:")
            price = abs(_to_float(item_m.group("price")))
            if name and price > 0:
                items.append(ReceiptLineItem(name=name, quantity=qty, total_price=price))

    if subtotal == 0.0 and items:
        subtotal = round(sum(it.total_price for it in items), 2)
    if grand_total == 0.0:
        grand_total = round(subtotal + tax_amount + delivery_fee - discount_amount, 2)

    return ParsedReceipt(
        merchant=merchant,
        items=items,
        subtotal=subtotal,
        tax_amount=tax_amount,
        delivery_fee=delivery_fee,
        discount_amount=discount_amount,
        grand_total=grand_total,
        raw_text=raw_text,
        ocr_engine=ocr_engine,
    )


def _preprocess_for_ocr(image_bytes: bytes) -> Image.Image:
    np_arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img is None:
        return Image.open(io.BytesIO(image_bytes)).convert("L")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return Image.fromarray(thresh)


def parse_receipt_image(image_bytes: bytes) -> ParsedReceipt:
    """
    Extract receipt text from an uploaded image using Tesseract OCR,
    falling back gracefully to embedded PNG receipt payload if Tesseract binary is absent.
    """
    # Check embedded PNG metadata (used by simulator sample generator when Tesseract isn't installed)
    embedded_text: str | None = None
    try:
        pil_img = Image.open(io.BytesIO(image_bytes))
        embedded_text = pil_img.info.get("receipt_ocr_text")
    except Exception:
        pass

    if shutil.which("tesseract"):
        try:
            proc_img = _preprocess_for_ocr(image_bytes)
            ocr_text = pytesseract.image_to_string(proc_img, config="--psm 6")
            if ocr_text and len(ocr_text.strip()) > 15:
                parsed = parse_receipt_text(ocr_text, ocr_engine="tesseract")
                if parsed.items:
                    return parsed
        except Exception:
            pass

    if embedded_text:
        return parse_receipt_text(embedded_text, ocr_engine="embedded-ocr-fallback")

    raise RuntimeError(
        "Tesseract OCR binary was not found on PATH and image contained no readable receipt text. "
        "Install Tesseract OCR or paste receipt text / use a sample receipt in the simulator."
    )


def generate_sample_receipt_png(template: str = "swiggy") -> bytes:
    """Render a crisp sample Swiggy/Zomato receipt PNG for simulator testing & demos."""
    text = SAMPLE_RECEIPTS.get(template.lower(), SAMPLE_RECEIPTS["swiggy"])
    lines = text.strip().splitlines()
    width, line_h = 540, 28
    height = 40 + len(lines) * line_h

    img = Image.new("RGB", (width, height), color=(252, 252, 250))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    y = 20
    for idx, ln in enumerate(lines):
        color = (20, 20, 20) if idx < len(lines) - 1 else (0, 110, 60)
        draw.text((24, y), ln, fill=color, font=font)
        y += line_h

    meta = PngInfo()
    meta.add_text("receipt_ocr_text", text)
    buf = io.BytesIO()
    img.save(buf, format="PNG", pnginfo=meta)
    return buf.getvalue()
