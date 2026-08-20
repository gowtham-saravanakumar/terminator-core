"""
Stage 1 real-time chat REPL -- streams tokens as they're generated, using
the model's KV cache, instead of waiting for the full reply to finish.

This is still a text-completion model, not an instruction-tuned chatbot
(that's Stage 3-4) -- but the *mechanism* here (KV cache + token streaming)
is the same one production real-time chat APIs use. Getting it right now
means Stage 2/3 scale-ups don't need an architecture change, just a bigger
version of the same model.

Usage:
    python chat.py --ckpt checkpoints/terminator_core_stage1.pt \
                    --tokenizer-dir tokenizer/terminator_tokenizer
"""
import argparse
import sys
import time

import torch
from tokenizers import Tokenizer

from model.terminator_core import TerminatorCore


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="checkpoints/terminator_core_stage1.pt")
    parser.add_argument("--tokenizer-dir", type=str, default="tokenizer/terminator_tokenizer")
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    tokenizer = Tokenizer.from_file(f"{args.tokenizer_dir}/tokenizer.json")

    ckpt = torch.load(args.ckpt, map_location=args.device)
    model = TerminatorCore(ckpt["config"]).to(args.device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    print(f"Loaded Terminator-Core Stage 1 (step {ckpt['step']}). "
          f"Type a sentence start, or 'quit'.\n")
    print("Streaming token-by-token via KV cache -- this is the real-time path.\n")

    while True:
        prompt = input("> ")
        if prompt.strip().lower() in ("quit", "exit"):
            break

        ids = tokenizer.encode(prompt).ids
        x = torch.tensor([ids], dtype=torch.long, device=args.device)

        t0 = time.time()
        n_tokens = 0
        # Decode incrementally: keep a running byte buffer since individual
        # BPE token ids don't always map to complete, printable text on their
        # own -- re-decoding the tail is cheap at this scale and avoids
        # printing garbled partial characters.
        produced_ids = []
        printed = ""
        for token_id, _is_first in model.generate_stream(
            x, max_new_tokens=args.max_new_tokens,
            temperature=args.temperature, top_k=args.top_k,
        ):
            produced_ids.append(token_id)
            n_tokens += 1
            full_text = tokenizer.decode(ids + produced_ids)
            new_piece = full_text[len(printed):]
            if new_piece:
                sys.stdout.write(new_piece)
                sys.stdout.flush()
                printed = full_text

        dt = time.time() - t0
        toks_per_sec = n_tokens / dt if dt > 0 else 0.0
        print(f"\n  [{n_tokens} tokens in {dt:.2f}s -- {toks_per_sec:.1f} tok/s on {args.device}]\n")


if __name__ == "__main__":
    main()
