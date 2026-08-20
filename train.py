"""
Terminator-Core Stage 1 training loop.

CPU/RAM-friendly by design:
  - Tokenizes the corpus once into a flat uint16 array on disk (memory-mapped),
    so training never loads the whole dataset into RAM.
  - Small batch size + gradient accumulation to hit a reasonable effective
    batch size without needing much memory.
  - Checkpoints regularly so a Render free/starter instance timing out or
    restarting doesn't lose progress -- just rerun and it resumes.

Usage:
    python train.py \
        --corpus data/corpus.txt \
        --tokenizer-dir tokenizer/terminator_tokenizer \
        --out-dir checkpoints \
        --max-steps 5000
"""
import argparse
import math
import os
import time

import numpy as np
import torch
from tokenizers import Tokenizer

from model.terminator_core import TerminatorConfig, TerminatorCore


def tokenize_corpus_to_bin(corpus_path: str, tokenizer: Tokenizer, bin_path: str) -> None:
    if os.path.exists(bin_path):
        print(f"Found existing tokenized data at {bin_path}, skipping re-tokenization.")
        return

    print(f"Tokenizing {corpus_path} -> {bin_path} ...")
    eos_id = tokenizer.token_to_id("<|eos|>")
    ids = []
    with open(corpus_path, "r", encoding="utf-8") as f:
        buffer = []
        for line in f:
            buffer.append(line)
            if len(buffer) >= 5000:
                text = "".join(buffer)
                ids.extend(tokenizer.encode(text).ids)
                buffer = []
        if buffer:
            text = "".join(buffer)
            ids.extend(tokenizer.encode(text).ids)

    arr = np.array(ids, dtype=np.uint16)
    arr.tofile(bin_path)
    print(f"Tokenized corpus: {len(arr):,} tokens -> {bin_path}")


def get_batch(data: np.memmap, block_size: int, batch_size: int, device: str):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i:i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + block_size].astype(np.int64)) for i in ix])
    return x.to(device), y.to(device)


def get_lr(step, warmup_steps, max_steps, max_lr, min_lr):
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step > max_steps:
        return min_lr
    decay_ratio = (step - warmup_steps) / max(1, (max_steps - warmup_steps))
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=str, default="data/corpus.txt")
    parser.add_argument("--tokenizer-dir", type=str, default="tokenizer/terminator_tokenizer")
    parser.add_argument("--out-dir", type=str, default="checkpoints")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--max-lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--ckpt-interval", type=int, default=500)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(1337)

    tok_json = os.path.join(args.tokenizer_dir, "tokenizer.json")
    if not os.path.exists(tok_json):
        raise FileNotFoundError(
            f"No tokenizer at {tok_json}. Run tokenizer/train_tokenizer.py first."
        )
    tokenizer = Tokenizer.from_file(tok_json)

    bin_path = os.path.join(os.path.dirname(args.corpus), "corpus_tokens.bin")
    tokenize_corpus_to_bin(args.corpus, tokenizer, bin_path)

    all_data = np.memmap(bin_path, dtype=np.uint16, mode="r")
    split = int(0.98 * len(all_data))
    train_data = all_data[:split]
    val_data = all_data[split:]
    print(f"Train tokens: {len(train_data):,} | Val tokens: {len(val_data):,}")

    cfg = TerminatorConfig(vocab_size=tokenizer.get_vocab_size())
    model = TerminatorCore(cfg).to(args.device)
    print(f"Model: {model.num_params():,} params ({model.num_params() / 1e6:.2f}M)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.max_lr,
                                   betas=(0.9, 0.95), weight_decay=0.1)

    ckpt_path = os.path.join(args.out_dir, "terminator_core_stage1.pt")
    start_step = 0
    if os.path.exists(ckpt_path):
        print(f"Resuming from {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=args.device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"]

    model.train()
    t0 = time.time()
    for step in range(start_step, args.max_steps):
        lr = get_lr(step, args.warmup_steps, args.max_steps, args.max_lr, args.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0
        for _ in range(args.grad_accum_steps):
            x, y = get_batch(train_data, cfg.block_size, args.batch_size, args.device)
            _, loss, _ = model(x, y)
            loss = loss / args.grad_accum_steps
            loss.backward()
            loss_accum += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % 20 == 0:
            dt = time.time() - t0
            print(f"step {step:5d} | loss {loss_accum:.4f} | lr {lr:.2e} | {dt:.1f}s elapsed")

        if step > 0 and step % args.eval_interval == 0:
            model.eval()
            with torch.no_grad():
                vx, vy = get_batch(val_data, cfg.block_size, args.batch_size, args.device)
                _, vloss, _ = model(vx, vy)
            print(f"  >> val loss at step {step}: {vloss.item():.4f}")
            model.train()

        if step > 0 and step % args.ckpt_interval == 0:
            torch.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "step": step,
                "config": cfg,
            }, ckpt_path)
            print(f"  >> checkpoint saved: {ckpt_path}")

    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": args.max_steps,
        "config": cfg,
    }, ckpt_path)
    print(f"Training complete. Final checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
