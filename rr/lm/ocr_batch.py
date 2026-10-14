"""Run the cached OCR over a folder in parallel processes (the engine is single-image, CPU).

    python -m rr.lm.ocr_batch data/train --workers 4
"""
import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path


def _one(p):
    import rr.ocr as ro
    from rr.ocr import boxes
    if ro._engine is None:     # same model and settings as the baseline, only fewer threads per process so N workers scale
        from rapidocr_onnxruntime import RapidOCR
        ro._engine = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
    boxes(Path(p))
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    ps = [p for p in sorted(Path(a.folder).glob("rr*.png")) if not p.with_suffix(".ocr.json").exists()]
    t = time.time()
    with Pool(a.workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(_one, ps), 1):
            if i % 25 == 0:
                print(f"{i}/{len(ps)} {time.time() - t:.0f}s", flush=True)
    print(f"ocr {len(ps)} faxes in {time.time() - t:.0f}s ({(time.time() - t) / max(1, len(ps)):.2f}s/fax wall)")


if __name__ == "__main__":
    main()
