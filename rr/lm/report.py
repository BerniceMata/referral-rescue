"""Assemble the kill-test tables from saved eval reports (data/reviews/raw/{rules,lm}_<set>.json).

    python -m rr.lm.report            # prints the markdown tables
    python -m rr.lm.report --worst data/test3 5
"""
import json
import sys
from pathlib import Path

from rr.eval import FIELDS, same
from rr.lm.common import ocr_text

RAW = Path("data/reviews/raw")
SETS = [("dev", "dev (L1-L3, rules-tuned)"), ("test", "test (L4-L6, rules-patched)"),
        ("test2", "test2 (L7-L9, rules-patched)"), ("val", "val (L1-L9, fresh seed, 63 faxes)"),
        ("test3", "test3 BLIND (L10-L12, first contact)")]


def load(ext, s):
    p = RAW / f"{ext}_{s}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def table():
    rows = ["| set | n | rules field acc | LM field acc | rules false fills | LM false fills | LM JSON parse fails | "
            "rules auto-accept share / precision | LM auto-accept share / precision |", "|" + "---|" * 9]
    for s, label in SETS:
        r, l = load("rules", s), load("lm", s)
        if not r and not l:
            continue
        g = lambda d, f: "n/a" if not d else f(d)
        rows.append("| " + " | ".join([
            label, str((r or l)["referrals"]),
            g(r, lambda d: f"{d['field_accuracy']:.3f}"), g(l, lambda d: f"{d['field_accuracy']:.3f}"),
            g(r, lambda d: f"{d['missing_flags']['false_fill']} of {d['missing_flags']['really_missing']}"),
            g(l, lambda d: f"{d['missing_flags']['false_fill']} of {d['missing_flags']['really_missing']}"),
            g(l, lambda d: str(d.get("lm_json_parse_failures", 0))),
            g(r, lambda d: f"{d['auto_accept']['share_of_fields']:.3f} / {d['auto_accept']['precision']:.3f}"),
            g(l, lambda d: f"{d['auto_accept']['share_of_fields']:.3f} / {d['auto_accept']['precision']:.3f}")]) + " |")
    return "\n".join(rows)


def per_layout(s):
    r, l = load("rules", s), load("lm", s)
    ks = sorted(set((r or {}).get("per_layout", {})) | set((l or {}).get("per_layout", {})))
    out = ["| layout | rules field acc | LM field acc |", "|---|---|---|"]
    for k in ks:
        out.append(f"| {k} | {(r or {}).get('per_layout', {}).get(k, 'n/a')} | {(l or {}).get('per_layout', {}).get(k, 'n/a')} |")
    return "\n".join(out)


def worst(folder, n=5, suffix=".lm.pred.json"):
    folder = Path(folder)
    items = []
    for gtp in sorted(folder.glob("rr*.json")):
        if gtp.name.endswith(".ocr.json") or ".pred" in gtp.name:
            continue
        gt = json.loads(gtp.read_text(encoding="utf-8"))
        pred = json.loads(gtp.with_suffix(suffix).read_text(encoding="utf-8"))
        bad = [(f, pred.get(f), gt[f]) for f in FIELDS if gt.get(f) and not same(f, pred.get(f), gt[f])]
        fills = [(f, pred.get(f)) for f in ("patient_name", "dob", "phone", "payer", "member_id", "reason", "icd10")
                 if not gt.get(f) and pred.get(f)]
        items.append((len(bad) + 2 * len(fills), gt["id"], gt["layout"], bad, fills, gtp))
    items.sort(key=lambda t: -t[0])
    out = []
    for score, i, lay, bad, fills, gtp in items[:n]:
        out.append(f"### {i} ({lay}): {len(bad)} wrong, {len(fills)} false fills")
        for f, got, want in bad:
            out.append(f"- {f}: got {got!r}, want {want!r}")
        for f, got in fills:
            out.append(f"- FALSE FILL {f}: got {got!r} (field is absent in the ground truth)")
        out.append("OCR text:\n```\n" + "\n".join(ocr_text(gtp.with_suffix(".png")).splitlines()[:18]) + "\n```")
    return "\n".join(out)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worst":
        print(worst(sys.argv[2], int(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else ".lm.pred.json"))
    else:
        print(table()); print(); print(per_layout("test3"))
