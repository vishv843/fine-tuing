"""LoRA supervised fine-tuning of the small model on request -> tool-call pairs.

Loss is computed only on the assistant's JSON output (prompt tokens are masked).
Uses a plain PyTorch loop to avoid depending on fast-changing trainer APIs.

Example:
  python train_lora.py --data-dir data --out-dir runs/ft1 --epochs 2 --lr 2e-4
"""
import argparse
import json
import math
import os
import random
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import get_cosine_schedule_with_warmup

from model_utils import DEFAULT_MODEL, load_model, make_prompt


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def encode(tok, row, max_len):
    prompt_ids = tok(make_prompt(tok, row["text"]), add_special_tokens=False)["input_ids"]
    target_ids = tok(row["output"] + tok.eos_token, add_special_tokens=False)["input_ids"]
    ids = (prompt_ids + target_ids)[:max_len]
    labels = ([-100] * len(prompt_ids) + target_ids)[:max_len]
    return ids, labels


def collate(batch, pad_id):
    max_len = max(len(ids) for ids, _ in batch)
    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    attn = torch.zeros((len(batch), max_len), dtype=torch.long)
    for i, (ids, lab) in enumerate(batch):
        input_ids[i, : len(ids)] = torch.tensor(ids)
        labels[i, : len(lab)] = torch.tensor(lab)
        attn[i, : len(ids)] = 1
    return input_ids, attn, labels


@torch.inference_mode()
def eval_loss(model, encoded, pad_id, device, micro_bs):
    model.eval()
    total, count = 0.0, 0
    for i in range(0, len(encoded), micro_bs):
        input_ids, attn, labels = collate(encoded[i:i + micro_bs], pad_id)
        out = model(input_ids=input_ids.to(device), attention_mask=attn.to(device),
                    labels=labels.to(device))
        n = int((labels[:, 1:] != -100).sum())
        total += out.loss.item() * n
        count += n
    model.train()
    torch.cuda.empty_cache()
    return total / max(1, count)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default=DEFAULT_MODEL)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    # micro-bs * grad-accum = effective batch of 16; small micro-batch limits peak VRAM.
    ap.add_argument("--micro-bs", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    tok, model = load_model(args.model_id)  # base weights, bf16/fp16 on CUDA
    model.config.use_cache = False
    lora = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                      target_modules="all-linear", task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    device = next(model.parameters()).device
    pad_id = tok.pad_token_id

    train = [encode(tok, r, args.max_len) for r in read_jsonl(os.path.join(args.data_dir, "train.jsonl"))]
    val = [encode(tok, r, args.max_len) for r in read_jsonl(os.path.join(args.data_dir, "val.jsonl"))[:500]]

    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(train) / (args.micro_bs * args.grad_accum))
    total_steps = steps_per_epoch * args.epochs
    sched = get_cosine_schedule_with_warmup(optim, int(args.warmup_ratio * total_steps), total_steps)

    log = {"args": vars(args), "train_loss": [], "val_loss": []}
    os.makedirs(args.out_dir, exist_ok=True)
    model.train()
    step, t0 = 0, time.time()
    for epoch in range(args.epochs):
        random.shuffle(train)
        micro_batches = [train[i:i + args.micro_bs] for i in range(0, len(train), args.micro_bs)]
        running, n_running = 0.0, 0
        for mb_idx, mb in enumerate(micro_batches, start=1):
            input_ids, attn, labels = collate(mb, pad_id)
            loss = model(input_ids=input_ids.to(device), attention_mask=attn.to(device),
                         labels=labels.to(device)).loss
            (loss / args.grad_accum).backward()
            running += loss.item()
            n_running += 1
            if mb_idx % args.grad_accum == 0 or mb_idx == len(micro_batches):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optim.step()
                sched.step()
                optim.zero_grad(set_to_none=True)
                step += 1
                if step % 50 == 0 or step == total_steps:
                    avg = running / max(1, n_running)
                    log["train_loss"].append({"step": step, "loss": avg})
                    print(f"epoch {epoch} step {step}/{total_steps} loss {avg:.4f} "
                          f"lr {sched.get_last_lr()[0]:.2e} elapsed {time.time() - t0:.0f}s", flush=True)
                    running, n_running = 0.0, 0
        vl = eval_loss(model, val, pad_id, device, args.micro_bs)
        log["val_loss"].append({"epoch": epoch, "loss": vl})
        print(f"epoch {epoch} validation loss {vl:.4f}", flush=True)
        optim.zero_grad(set_to_none=True)  # release gradient buffers before the next epoch
        torch.cuda.empty_cache()

    adapter_dir = os.path.join(args.out_dir, "adapter")
    model.save_pretrained(adapter_dir)
    tok.save_pretrained(adapter_dir)
    log["train_seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(args.out_dir, "train_log.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)
    print(f"saved adapter to {adapter_dir}")


if __name__ == "__main__":
    main()
