"""Build instruction/response JSONL from a synth folder (needs the OCR cache to exist).

    python -m rr.lm.build_pairs data/train data/lm/train.jsonl
"""
import json
import sys
from pathlib import Path

from rr.lm.common import SYSTEM, ocr_text, target_json, user_msg


def main(folder, out):
    folder, out = Path(folder), Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n, nulled, present = 0, {}, {}
    with out.open("w", encoding="utf-8") as fh:
        for gtp in sorted(folder.glob("rr*.json")):
            if gtp.name.endswith(".ocr.json") or ".pred" in gtp.name:
                continue
            gt = json.loads(gtp.read_text(encoding="utf-8"))
            text = ocr_text(gtp.with_suffix(".png"))
            resp = target_json(gt, text)               # grounded targets: null where the page does not show the value
            for f, v in json.loads(resp).items():
                if gt.get(f):
                    present[f] = present.get(f, 0) + 1
                    nulled[f] = nulled.get(f, 0) + (v is None)
            fh.write(json.dumps({"id": gt["id"], "layout": gt["layout"], "system": SYSTEM,
                                 "user": user_msg(text), "response": resp}, ensure_ascii=False) + "\n")
            n += 1
    print(f"{n} pairs -> {out}")
    print("targets nulled (in ground truth, not in OCR text):", {f: f"{nulled.get(f, 0)}/{present[f]}" for f in present})


if __name__ == "__main__":
    main(*sys.argv[1:3])
