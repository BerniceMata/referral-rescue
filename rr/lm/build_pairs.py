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
    n = 0
    with out.open("w", encoding="utf-8") as fh:
        for gtp in sorted(folder.glob("rr*.json")):
            if gtp.name.endswith(".ocr.json") or ".pred" in gtp.name:
                continue
            gt = json.loads(gtp.read_text(encoding="utf-8"))
            fh.write(json.dumps({"id": gt["id"], "layout": gt["layout"], "system": SYSTEM,
                                 "user": user_msg(ocr_text(gtp.with_suffix(".png"))),
                                 "response": target_json(gt)}, ensure_ascii=False) + "\n")
            n += 1
    print(f"{n} pairs -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
