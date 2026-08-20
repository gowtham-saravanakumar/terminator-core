"""
Terminator-Core tokenizer -- byte-level BPE, small vocab, CPU/RAM optimized.

Design decisions (and why):

1. Byte-level base alphabet (256 tokens) instead of a unicode-character base.
   -> Every possible input is representable. No "unknown token" crashes,
      no silent data loss on emoji/typos/other languages. This is the same
      trick GPT-2/GPT-3/GPT-4's tokenizers use.

2. Small vocab size (8,192 vs GPT-2's 50,257).
   -> At 10M total params, the embedding + output projection table can eat
      a huge share of your parameter budget. vocab=8192, dim=256 means the
      (tied) embedding table is ~2.1M params -- leaves ~5-8M params for the
      actual transformer to do reasoning, instead of spending most of the
      budget just memorizing a huge vocabulary. Small vocab = more tokens
      per sentence, but that's fine at Stage 1's short-sequence, CPU-only
      training regime -- it's a better trade than a bloated embedding table.

3. Trained on Stage 1's own corpus, not a generic pretrained tokenizer.
   -> Token efficiency is highest exactly on the data the model will see.

4. `tokenizers` (Rust-backed HuggingFace library) instead of sentencepiece
   or a pure-Python BPE.
   -> Training an 8k-vocab BPE on a few hundred MB of text takes seconds to
      low minutes on a single CPU core with this library -- fine for
      Render's CPU instances and low RAM.

Usage:
    python tokenizer/train_tokenizer.py --corpus data/corpus.txt --vocab-size 8192
"""
import argparse
import os

from tokenizers import ByteLevelBPETokenizer


SPECIAL_TOKENS = [
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|endofstory|>",
    "<|unk|>",
]


def train_tokenizer(corpus_path: str, vocab_size: int, out_dir: str) -> None:
    if not os.path.exists(corpus_path):
        raise FileNotFoundError(
            f"No corpus found at {corpus_path}. Run "
            f"tokenizer/prepare_corpus.py first."
        )

    os.makedirs(out_dir, exist_ok=True)

    tokenizer = ByteLevelBPETokenizer()
    tokenizer.train(
        files=[corpus_path],
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        show_progress=True,
    )

    tokenizer.save_model(out_dir)
    tokenizer.save(os.path.join(out_dir, "tokenizer.json"))

    print(f"Tokenizer trained. Vocab size: {tokenizer.get_vocab_size()}")
    print(f"Saved to: {out_dir}/ (vocab.json, merges.txt, tokenizer.json)")

    # quick sanity check
    sample = "The little robot learned to speak for the very first time."
    encoded = tokenizer.encode(sample)
    decoded = tokenizer.decode(encoded.ids)
    print("\n--- sanity check ---")
    print(f"input:   {sample}")
    print(f"tokens:  {encoded.tokens[:20]}{' ...' if len(encoded.tokens) > 20 else ''}")
    print(f"n_tokens: {len(encoded.ids)}")
    print(f"decoded: {decoded}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=str, default="data/corpus.txt")
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--out-dir", type=str, default="tokenizer/terminator_tokenizer")
    args = parser.parse_args()

    train_tokenizer(args.corpus, args.vocab_size, args.out_dir)
