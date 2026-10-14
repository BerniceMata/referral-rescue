"""Small-model extractor: fax image -> OCR (rr.ocr, same engine as the rules parser) -> LoRA-tuned Qwen -> referral dict.

Same output shape as rr.parse.extract so rr.eval scores both on the same faxes. Greedy decoding. A reply that is
not parseable JSON becomes an all-null record with parse_failure=True (counted, never silently dropped).
Per-field confidence = mean softmax probability of the tokens that spell the field's value (0 for null).

    python -m rr.eval data/test --extractor lm
Environment: RR_LM_BASE (default Qwen/Qwen2.5-0.5B-Instruct), RR_LM_ADAPTER (default data/lm/adapter-0.5b).
"""
import json
import os
import re
from pathlib import Path

from rr.eval import FIELDS
from rr.lm.common import SYSTEM, ocr_text, parse_answer, user_msg

ROOT = Path(__file__).resolve().parents[2]
BASE = os.environ.get("RR_LM_BASE", "Qwen/Qwen2.5-0.5B-Instruct")
ADAPTER = os.environ.get("RR_LM_ADAPTER", str(ROOT / "rr" / "lm" / "adapter-0.5b"))
MAX_LEN = 1024
_state = {}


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


def extract(image):
    text = ocr_text(image)
    reply, spans = generate(text)
    d = parse_answer(reply)
    out = {f: "" for f in FIELDS}
    out.update(parse_failure=d is None, raw=reply)
    conf = {f: 0 for f in FIELDS}
    if d is not None:
        for f in FIELDS:
            v = d.get(f)
            out[f] = "" if v is None else str(v).strip()
            conf[f] = _field_conf(reply, spans, f) if out[f] else 0
    out["missing"] = [f for f in ("patient_name", "dob", "phone", "payer", "member_id", "reason", "icd10") if not out.get(f)]
    out["confidence"] = conf
    return out
