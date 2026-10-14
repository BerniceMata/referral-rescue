"""Small-model extractor: fax image -> OCR (rr.ocr, same engine as the rules parser) -> LoRA-tuned Qwen -> referral dict.

Same output shape as rr.parse.extract so rr.eval scores both on the same faxes. Greedy decoding. A reply that is
not parseable JSON becomes an all-null record with parse_failure=True (counted, never silently dropped).
Per-field confidence = mean softmax probability of the tokens that spell the field's value (0 for null).

    python -m rr.eval data/test --extractor lm
Environment: RR_LM_BASE (default Qwen/Qwen2.5-0.5B-Instruct), RR_LM_ADAPTER (default rr/lm/adapter-0.5b-grounded), RR_LM_TAG (cache folder, default grounded).
    python -m rr.eval data/test --extractor lm-ungated|lm-literal   # same inference (cached), other gate variant
"""
import json
import os
import re
from pathlib import Path

from rr.eval import FIELDS
from rr.lm.common import SYSTEM, gnorm, grounded, ocr_text, parse_answer, user_msg

ROOT = Path(__file__).resolve().parents[2]
BASE = os.environ.get("RR_LM_BASE", "Qwen/Qwen2.5-0.5B-Instruct")
ADAPTER = os.environ.get("RR_LM_ADAPTER", str(ROOT / "rr" / "lm" / "adapter-0.5b-grounded"))
MAX_LEN = 1024
_state = {}
TAG = os.environ.get("RR_LM_TAG", "grounded")
GEN_CACHE = ROOT / "data" / "lm" / "gen_cache"


def _load():
    if not _state:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(BASE)
        model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float16).to("cuda")
        model = PeftModel.from_pretrained(model, ADAPTER).eval()
        _state.update(tok=tok, model=model, torch=torch)
    return _state["tok"], _state["model"], _state["torch"]


def _prompt_ids(tok, text):
    user = user_msg(text)
    while True:
        ids = tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                                      tokenize=True, add_generation_prompt=True)
        ids = ids["input_ids"] if hasattr(ids, "keys") else ids
        if len(ids) <= MAX_LEN - 160 or "\n" not in user:       # leave room for the answer; cut OCR from the end
            return ids
        user = user.rsplit("\n", 1)[0]


def generate(text):
    """-> (reply string, [(token_text_start, token_text_end, prob)])"""
    tok, model, torch = _load()
    ids = _prompt_ids(tok, text)
    x = torch.tensor([ids], device="cuda")
    with torch.no_grad():
        out = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=320, do_sample=False,
                             output_scores=True, return_dict_in_generate=True, pad_token_id=tok.eos_token_id)
    new = out.sequences[0, len(ids):].tolist()
    probs = [torch.softmax(s[0].float(), -1)[t].item() for s, t in zip(out.scores, new)]
    spans, pos, reply = [], 0, ""
    for t, p in zip(new, probs):
        if t == tok.convert_tokens_to_ids("<|im_end|>") or t == tok.eos_token_id:
            break
        piece = tok.decode([t])
        spans.append((pos, pos + len(piece), p)); pos += len(piece); reply += piece
    return reply, spans


def _field_conf(reply, spans, field):
    m = re.search(r'"' + field + r'"\s*:\s*(null|"(?:[^"\\]|\\.)*")', reply)
    if not m or m.group(1) == "null":
        return 0.0
    a, b = m.span(1)
    ps = [p for s, e, p in spans if s < b and e > a]
    return round(sum(ps) / len(ps), 3) if ps else 0.0


def _cache_path(image):
    image = Path(image)
    return GEN_CACHE / TAG / f"{image.parent.name}_{image.stem}.json"


def _generate_cached(image, text):
    """One GPU pass per fax per adapter tag: the reply and per-field confidences are cached, so the ungated, gated
    and literal-gated variants (and any re-score) are scored from the same inference."""
    cp = _cache_path(image)
    if cp.exists():
        c = json.loads(cp.read_text(encoding="utf-8"))
        return c["reply"], c["conf"]
    reply, spans = generate(text)
    conf = {f: _field_conf(reply, spans, f) for f in FIELDS}
    cp.parent.mkdir(parents=True, exist_ok=True)
    cp.write_text(json.dumps({"reply": reply, "conf": conf}), encoding="utf-8")
    return reply, conf


def _missing(out):
    return [f for f in ("patient_name", "dob", "phone", "payer", "member_id", "reason", "icd10") if not out.get(f)]


def _apply_gate(raw, text, rules, literal):
    """Grounding gate. An LM value is kept only if its normalized characters appear in the normalized OCR text, OR the
    rules parser returns the same normalized value. Otherwise the field becomes empty and is flagged `ungrounded`."""
    vals, flags = {}, {}
    for f in FIELDS:
        v = raw.get(f, "")
        if v and not (grounded(f, v, text, literal=literal)
                      or (gnorm(f, rules.get(f)) and gnorm(f, rules.get(f)) == gnorm(f, v))):
            v, flags[f] = "", "ungrounded"
        vals[f] = v
    return vals, flags


def extract(image, variant="gated"):
    """variant: gated (the spec: name-order exception for patient_name / referring_provider), ungated (raw LM) or
    literal (the spec as first written, no name-order exception, no 'Dr' strip)."""
    from rr.parse import extract as rules_extract
    text = ocr_text(image)
    reply, lconf = _generate_cached(image, text)
    d = parse_answer(reply)
    raw = {f: ("" if d is None or d.get(f) is None else str(d[f]).strip()) for f in FIELDS}
    r = rules_extract(image) if variant != "ungated" else {}
    rules = {f: (r.get(f) or "") for f in FIELDS}
    if variant == "ungated":
        vals, flags = dict(raw), {}
    else:
        vals, flags = _apply_gate(raw, text, rules, literal=(variant == "literal"))
    out = dict(vals)
    out.update(parse_failure=d is None, raw=reply, flags=flags, ungated=raw)
    out["confidence"] = {f: (lconf.get(f, 0) if out[f] else 0) for f in FIELDS}
    out["missing"] = _missing(out)
    return out
