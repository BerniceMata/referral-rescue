"""LoRA fine-tune of a small instruct model on (OCR text -> referral JSON) pairs. fp16 autocast, GTX 1650 (4 GB).

    python -m rr.lm.train --base Qwen/Qwen2.5-0.5B-Instruct --train data/lm/train.jsonl --val data/lm/val.jsonl \
        --out data/lm/adapter-0.5b --epochs 3
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


def encode(tok, row, max_len):
    """prompt ids + response ids + labels (-100 on the prompt). OCR text is truncated from the END if too long."""
    resp = tok(row["response"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
    user, truncated = row["user"], False
    while True:
        prompt = tok.apply_chat_template([{"role": "system", "content": row["system"]},
                                          {"role": "user", "content": user}], tokenize=True,
                                         add_generation_prompt=True)
        prompt = prompt["input_ids"] if hasattr(prompt, "keys") else prompt
        if len(prompt) + len(resp) <= max_len or "\n" not in user:
            break
        user, truncated = user.rsplit("\n", 1)[0], True
    ids = (prompt + resp)[:max_len]
    labels = ([-100] * len(prompt) + resp)[:max_len]
    return ids, labels, truncated


def loss_of(model, ids, lab, dev):
    """Cross-entropy on the response tokens only. The 152k-word LM head runs on ~80 positions, not ~750, which is
    what makes this fit next to a desktop that already holds 2.3 GB of the 4 GB card."""
    causal = model.base_model.model
    x = torch.tensor([ids], device=dev)
    start = next(i for i, l in enumerate(lab) if l != -100)
    h = causal.model(input_ids=x).last_hidden_state[0, start - 1:len(ids) - 1]
    logits = causal.lm_head(h).float()
    return torch.nn.functional.cross_entropy(logits, torch.tensor(ids[start:], device=dev))


def load(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


@torch.no_grad()
def val_loss(model, tok, rows, max_len, dev):
    model.eval()
    tot, n = 0.0, 0
    for r in rows:
        ids, lab, _ = encode(tok, r, max_len)
        with torch.autocast("cuda", dtype=torch.float16):
            tot += loss_of(model, ids, lab, dev).item(); n += 1
    model.train()
    return tot / max(1, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--train", default="data/lm/train.jsonl")
    ap.add_argument("--val", default="data/lm/val.jsonl")
    ap.add_argument("--out", default="data/lm/adapter-0.5b")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--no-gc", action="store_true", help="disable gradient checkpointing (faster, more VRAM)")
    ap.add_argument("--max-steps", type=int, default=0, help="smoke test: stop after N samples")
    a = ap.parse_args()
    random.seed(0); torch.manual_seed(0)
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(a.base)
    model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.float16).to(dev)
    if not a.no_gc:
        model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj",
                                                             "up_proj", "down_proj"]))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()          # fp32 adapter weights, fp16 frozen base, fp16 autocast compute
    model.print_trainable_parameters()
    train, val = load(a.train), load(a.val)
    enc = [encode(tok, r, a.max_len) for r in train]
    ntr = sum(t for _, _, t in enc)
    lens = sorted(len(i) for i, _, _ in enc)
    print(f"train {len(train)} val {len(val)} | truncated {ntr}/{len(train)} at max_len {a.max_len} | "
          f"token len median {lens[len(lens) // 2]} p95 {lens[int(len(lens) * .95)]} max {lens[-1]}", flush=True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    total_updates = math.ceil(len(train) * a.epochs / a.accum)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total_updates))))
    scaler = torch.amp.GradScaler("cuda")
    model.train()
    t0, seen, upd, run = time.time(), 0, 0, []
    log = []
    for ep in range(a.epochs):
        order = list(range(len(train))); random.shuffle(order)
        for k, idx in enumerate(order):
            ids, lab, _ = enc[idx]
            with torch.autocast("cuda", dtype=torch.float16):
                loss = loss_of(model, ids, lab, dev)
            scaler.scale(loss / a.accum).backward()
            run.append(loss.item()); seen += 1
            if seen % a.accum == 0:
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step(); upd += 1
                if upd % 5 == 0:
                    rec = {"epoch": ep, "update": upd, "samples": seen, "loss": round(sum(run) / len(run), 4),
                           "elapsed_s": round(time.time() - t0), "vram_peak_mb": round(torch.cuda.max_memory_allocated() / 2**20)}
                    log.append(rec); print(json.dumps(rec), flush=True); run = []
            if a.max_steps and seen >= a.max_steps:
                print(f"{seen} samples in {time.time() - t0:.0f}s = {(time.time() - t0) / seen:.2f}s/sample, vram peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MB", flush=True)
                break
        vl = val_loss(model, tok, val, a.max_len, dev)
        rec = {"epoch": ep, "val_loss": round(vl, 4), "elapsed_s": round(time.time() - t0)}
        log.append(rec); print(json.dumps(rec), flush=True)
        model.save_pretrained(a.out)
        if a.max_steps and seen >= a.max_steps:
            break
    summary = {"wall_s": round(time.time() - t0), "vram_peak_mb": round(torch.cuda.max_memory_allocated() / 2**20),
               "truncated": ntr, "n_train": len(train), "base": a.base, "epochs": a.epochs, "log": log}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "train_log.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("done", summary["wall_s"], "s; vram peak", summary["vram_peak_mb"], "MB")


if __name__ == "__main__":
    main()
