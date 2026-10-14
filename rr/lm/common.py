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


def gnorm(field, v) -> str:
    """Grounding normal form: digits for phone/dob/member_id, case-insensitive alphanumerics for everything else."""
    v = v or ""
    if field in ("phone", "dob", "member_id"):
        return re.sub(r"\D", "", v)
    return re.sub(r"[^a-z0-9]", "", v.lower())


NAME_FIELDS = ("patient_name", "referring_provider")


def _name_variants(v):
    """Name grounding forms. Documented deviation from the literal rule: faxes print 'Last, First', so a name whose
    tokens appear with the last token moved to the front is on the page. Only a leading 'Dr' is dropped; no token-subset
    or fuzzy matching, so this stays a gate."""
    toks = re.findall(r"[A-Za-z0-9]+", v or "")
    if toks and toks[0].lower() == "dr":
        toks = toks[1:]
    toks = [t.lower() for t in toks]
    if not toks:
        return []
    return ["".join(toks), "".join(toks[-1:] + toks[:-1])]


def grounded(field, value, text, literal=False) -> bool:
    """True if the value's normal form is a substring of the OCR text's normal form. `literal=True` is the spec as
    first written (no name-order exception, no 'Dr' strip), kept for the literal-gate diagnostic column."""
    t = gnorm(field, text)
    if field in NAME_FIELDS and not literal:
        return any(x in t for x in _name_variants(value))
    n = gnorm(field, value)
    return bool(n) and n in t


def target_json(gt: dict, text=None) -> str:
    """Ground truth as the training target. With `text` (the OCR text), a value the page does not show becomes null:
    the model learns to say 'I cannot see it' instead of guessing."""
    out = {}
    for f in FIELDS:
        v = gt.get(f) or None
        if v and text is not None and not grounded(f, v, text):
            v = None
        out[f] = v
    return json.dumps(out, ensure_ascii=False)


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
