# Referral Rescue

This prototype takes faxed specialty referrals in and puts scheduled patients out. It reads a referral fax, pulls out what scheduling needs, flags what's missing, drafts the follow-ups for a person to review, and tracks every referral until the patient is seen.

**All data is synthetic.** Names come from generic lists, phone numbers use the reserved fictional 555-01xx range, and no NPI is ever printed. No real patient data is used anywhere.

## Why
A primary care office faxes a referral to an orthopedic or pulmonology practice. If it sits in a pile, insurance details are missing, or nobody calls, the patient never books. The practice loses a new-patient visit and whatever care follows. I worked as a medical assistant from 2021 to 2025 (internal medicine, pulmonology, orthopedics, sports medicine) before building software.

## Results after the teardown upgrades (2026-10-13)
After comparing against Tennr, Commure, Notable, ReferralMD, Assort Health and two open-source referral-intake repos, three upgrades went in: ICD-10 validation against the CMS FY2027 code file (repairs one OCR confusion only when exactly one valid code results; a code the office never wrote becomes `icd10_suggested`, never the value), a grounding check on names (form wording is never a name), and a per-field confidence score with an auto-accept measurement.

| | Faxes | Field accuracy | ICD-10 | False fills | Auto-accept (conf >= 0.85): share, precision |
|---|---|---|---|---|---|
| Dev (L1-L3) | 30 | 89.1% | 26/29 | 0 | 78%, 98.6% |
| Held-out set 1 (L4-L6), re-scored after fixes | 30 | 69.4% | 24/28 | 0 | 38%, 67.3% |
| Held-out set 2 (L7-L9), FIRST BLIND CONTACT | 30 | 63.4% | 24/29 | **4** | 48%, 46.0% |
| Held-out set 2 (L7-L9), after two fixes | 30 | 70.5% | 24/29 | 0 | 40%, 55.2% |

How to read this honestly:
- Each held-out set was written by a separate agent that never saw the parser, and the parser was committed before scoring. The "first blind contact" row is the real number for how this parser meets a new clinic's form: about two thirds of fields right, and 4 invented values out of 8 blank fields.
- Those 4 false fills were the fuzzy payer matcher turning an OCR'd word into "Anthem" (3) and a member-ID grab accepting "ONTHECARD" (1). Both fallbacks are now strict (short payer names must match exactly; an ID needs 4 digits). After that, zero false fills on all 90 faxes, but the set is no longer blind, so the next clean test needs a fourth layout set.
- Confidence does not transfer to new layouts yet: auto-accept precision is 99% on dev and about 55% on new forms. "Found under a label" is not a trustworthy signal when the label caught the wrong text. A staff review queue cannot skip fields on that basis today; that is the next thing to fix, and a vision model scored on the same sets is the likely answer.

## Results (rules baseline, local OCR, $0)

| | Faxes | Field accuracy | False fills | Missing fields caught |
|---|---|---|---|---|
| Dev layouts (L1-L3, parser tuned here) | 30 | 88.4% | 0 | 15/15 |
| Held-out layouts (L4-L6, never seen) | 30 | 60.4% | 0 | 12/12 |

- **False fill** means inventing a value for a field that was blank, such as a wrong member ID or phone number. That is the error that turns into a denied claim or a patient nobody reaches, so the design rule is that blank beats wrong.
- **How the held-out test stays honest:**
  - Layouts L4-L6 were written by a separate agent that was told not to open the parser.
  - The parser was frozen in git (commit `47bbb97`) before the held-out set was generated and scored once.
  - The 28-point gap is the real finding: rules break when a new clinic's form shows up.

The next step is `rr/claude_extract.py`, a vision model with structured output (pydantic) that returns the same schema. It is scored by the same `rr/eval.py` on the same held-out faxes. It is written but has not been run yet. A spend guard blocks it until `RR_ALLOW_SPEND=1`, and token usage is logged per call so cost is measured, not estimated.

## Run it
```
py -3.12 -m venv .venv && .venv\Scripts\pip install rapidocr-onnxruntime pymupdf pillow playwright pydantic anthropic pytest
python -m rr.synth --n 30 --seed 11 --layouts L1,L2,L3 --out data/dev
python -m rr.synth --n 30 --seed 99 --layouts L4,L5,L6 --out data/test
python -m rr.eval data/dev
python -m rr.eval data/test
python -m pytest -q
python -m rr.build_demo        # demo/demo.json + demo/faxes, open demo/index.html via any static server
```

## Layout
- `rr/synth.py`: synthetic referrals with ground truth. It renders 6 layouts in headless Chrome, then degrades them to a 1-bit fax at about 200 dpi (skew, speckle, a fax header line). About 30% of referrals are missing fields on purpose.
- `rr/ocr.py`: local OCR (RapidOCR, ONNX on CPU), cached per page. Nothing leaves the machine.
- `rr/parse.py`: the rules baseline. Label-anchored extraction, fuzzy payer and specialty matching, OCR-confusion repair for digits, and a checkbox reader.
- `rr/claude_extract.py`: the vision plus structured-output extractor. Same schema, behind a spend guard.
- `rr/eval.py`: the scorer. Field accuracy with normalized exact match, missing-flag precision, false fills, and per-layout results.
- `rr/tracker.py`: an append-only referral log (RECEIVED > NEEDS_INFO > CONTACTED > SCHEDULED > SEEN) with SLA-based overdue flags, plus drafts for staff review. It never sends anything.
- `demo/`: the static demo page with real outputs, mistakes included.

## Provider verification (NPI registry)
`python -m rr.npi "Dr. Firstname Lastname" TX` checks the referring provider against the public CMS NPI registry (no key) and returns the practice phone and fax for the missing-info request. It refuses to guess: a name that matches several providers in the state comes back as ambiguous unless the practice name narrows it to one.

## Small-model extractor (2026-10-14)
Kill test: can a small, locally fine-tuned model (Qwen2.5-0.5B-Instruct, LoRA r=16, trained on 600 synthetic faxes from layouts L1-L9 on a 4 GB GTX 1650, $0) beat the rules parser on fax layouts it has never seen? Code in `rr/lm/`, run with `python -m rr.eval <folder> --extractor lm`. Full write-up: `data/reviews/small_model_kill_test_2026-10-14.md`.

| set | n | rules field acc | LM field acc | rules false fills | LM false fills | LM JSON parse fails | rules auto-accept share / precision | LM auto-accept share / precision |
|---|---|---|---|---|---|---|---|---|
| dev (L1-L3) | 30 | 0.891 | 0.961 | 0 of 15 | 0 of 15 | 0 | 0.775 / 0.986 | 0.979 / 0.982 |
| test (L4-L6) | 30 | 0.694 | 0.972 | 0 of 12 | 3 of 12 | 0 | 0.382 / 0.673 | 0.990 / 0.982 |
| test2 (L7-L9) | 30 | 0.705 | 0.976 | 0 of 8 | 2 of 8 | 0 | 0.397 / 0.552 | 0.973 / 1.000 |
| val (L1-L9, fresh seed) | 63 | 0.755 | 0.959 | 1 of 17 | 6 of 17 | 0 | 0.517 / 0.823 | 0.977 / 0.977 |
| **test3 BLIND (L10-L12, first contact)** | 30 | 0.606 | **0.932** | 0 of 8 | **3 of 8** | 0 | 0.185 / 0.981 | 0.966 / 0.961 |

Honesty notes:
- Only the test3 row is unseen for the LM. dev, test, test2 and val use layouts it trained on (new random faxes, same templates); the rules parser was tuned on dev and patched against test and test2, so those rows are not blind for it either.
- test3 was scored once, for both extractors, after the code and adapter were committed. I listed the L10-L12 and test3 filenames and counts during the build but never opened or used their contents. 30 faxes, 292 field cells: about plus or minus 3 points of noise.
- The LM is not safe alone. It made 3 false fills on the 8 really-absent required fields (the rules parser made 0), and 11 of its 20 wrong cells carried confidence 0.85 or higher. In one fax it invented a whole patient name that is not in the OCR text.
- The synthetic generator has 2 specialties and 10 diagnoses, so the model partly memorised a closed vocabulary. This says nothing yet about real faxes.
- Targets were the raw ground truth, including values the OCR garbled, which teaches the model to guess. Next cheapest step: a grounding gate (accept an LM value only if it is in the OCR text or the rules parser agrees) plus one retrain with such targets nulled, rescored on a fresh blind set.
- Not run: Qwen2.5-1.5B (the 0.5B run alone took 74 min; bitsandbytes does work here). 2 epochs instead of 3 for speed.

### Grounding gate (2026-10-14, later)
Gate: an LM value is kept only if its normalized characters (digits for phone, dob, member_id; case-insensitive alphanumerics otherwise) appear in the normalized OCR text, or the rules parser returns the same value; otherwise the field is null and flagged `ungrounded`. The training targets were also rebuilt with null wherever the ground truth is not in that fax's OCR text, and the LoRA was retrained once (same settings, 2 epochs, 66 min). One deviation: for patient_name and referring_provider a "Last, First" ordering counts as on the page, because the literal rule would have nulled every visible name on layouts L4 and L8 (133 of 133 faxes). Run with `--extractor lm` (gated), `lm-ungated` or `lm-literal`.

| set | n | rules acc | LM ungated acc | LM gated acc | false fills rules / ungated / gated | ungrounded nulls |
|---|---|---|---|---|---|---|
| dev | 30 | 0.891 | 0.874 | 0.863 | 0 / 0 / 0 of 15 | 4 |
| test | 30 | 0.694 | 0.955 | 0.955 | 0 / 0 / 0 of 12 | 0 |
| test2 | 30 | 0.705 | 0.962 | 0.959 | 0 / 0 / 0 of 8 | 1 |
| val | 63 | 0.755 | 0.907 | 0.900 | 1 / 0 / 0 of 17 | 5 |
| test3 POST-FIX (not blind) | 30 | 0.606 | 0.890 | 0.870 | 0 / 0 / 0 of 8 | 10 |

Verdict: the retrain removed the false fills (the original adapter made 14 across these sets, the retrained one 0), and the gate on top removed no further false fills; used alone on the original adapter it took test3 from 3 false fills to 0 but cost 2.8 points. Accuracy cost versus the original adapter on test3: 0.932 to 0.870 (4.2 points from the retrain, 2.0 from the gate), and present fields reported missing rose from 2 to 20 of 292, so more goes to staff review. On dev the gated LM (0.863) is below the rules parser (0.891). test3 has now been seen, so its row is post-fix, not blind; there is no fresh blind set, and the next clean claim needs a fifth layout set (L13-L15) written by a separate agent.
