"""Shared pieces of the small-model extractor: the OCR-text view the model sees, the prompt, and the answer parser.

The model never sees the image. It sees what the rules parser sees: rr.ocr lines in reading order, one per line.
"""
import json
import re
from pathlib import Path

from rr.eval import FIELDS
from rr.ocr import boxes, lines

SYSTEM = ("You read OCR text from a faxed specialty referral. Reply with one JSON object with exactly these keys: "
          + ", ".join(FIELDS) + ". Copy values as written on the page. Use null for any field that is blank or not "
          "on the page. Never guess. Dates MM/DD/YYYY, phone (XXX) XXX-XXXX, patient name First Last, urgency "
          "Routine, Urgent or STAT.")


def ocr_text(image) -> str:
    bx = boxes(Path(image))
    return "\n".join(" ".join(b["text"] for b in ln) for ln in lines(bx))


def user_msg(text: str) -> str:
    return "OCR text:\n" + text


def target_json(gt: dict) -> str:
    return json.dumps({f: (gt.get(f) or None) for f in FIELDS}, ensure_ascii=False)


def parse_answer(s: str):
    """Robust JSON parse. Returns (dict or None). Repairs trailing commas and stray text around the object."""
    m = re.search(r"\{.*\}", s, re.S)
    if not m:
        return None
    body = re.sub(r",\s*([}\]])", r"\1", m.group(0))
    try:
        d = json.loads(body)
    except Exception:
        return None
    return d if isinstance(d, dict) else None
