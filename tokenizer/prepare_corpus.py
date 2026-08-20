"""
Stage 1 corpus builder for Terminator-Core.

Why TinyStories: it's a dataset built specifically to let very small models
(1M-10M params) learn to produce coherent English -- short stories written
with a limited vocabulary, generated to be learnable at small scale. That
matches Stage 1's actual goal ("form coherent sentences"), unlike raw web
text which no 10M model can meaningfully model.

Reference: Eldan & Li, "TinyStories: How Small Can Language Models Be and
Still Speak Coherent English?" (2023).

Usage:
    python tokenizer/prepare_corpus.py [--max-examples 200000] [--out data/corpus.txt]

If you have no internet access where you run this, pass --offline-fallback
to generate a small synthetic corpus instead, purely so you can smoke-test
the rest of the pipeline (tokenizer training, model training) before you
have real data wired up.
"""
import argparse
import os
import random
import sys


def build_from_tinystories(max_examples: int, out_path: str) -> None:
    try:
        from datasets import load_dataset
    except ImportError:
        print("ERROR: `datasets` not installed. Run: pip install -r requirements.txt")
        sys.exit(1)

    print("Downloading TinyStories (roneneldan/TinyStories) ...")
    ds = load_dataset("roneneldan/TinyStories", split="train")

    n = min(max_examples, len(ds))
    print(f"Writing {n} stories to {out_path} ...")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for i in range(n):
            text = ds[i]["text"].strip()
            if text:
                f.write(text + "\n<|endofstory|>\n")

    print(f"Done. Corpus size: {os.path.getsize(out_path) / 1e6:.1f} MB")


def build_offline_fallback(out_path: str, n_lines: int = 20000) -> None:
    """
    Tiny synthetic corpus ONLY for smoke-testing the pipeline offline.
    This will NOT produce a good model -- it exists so you can verify the
    tokenizer/model/training code runs correctly before pointing it at
    real data.
    """
    subjects = ["The cat", "A small dog", "The little girl", "An old man",
                "The brave boy", "A tiny bird", "The kind teacher", "My best friend"]
    verbs = ["walked to the park", "found a red ball", "learned to read",
             "helped a friend", "planted a flower", "sang a happy song",
             "built a small house", "fixed the broken toy"]
    endings = ["Everyone was happy.", "It was a wonderful day.",
               "They smiled and went home.", "The end was very sweet.",
               "Everyone learned something new.", "It made a good story."]

    print(f"No internet detected / offline mode -- writing {n_lines} synthetic "
          f"lines to {out_path} for pipeline smoke-testing only.")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    rng = random.Random(42)
    with open(out_path, "w", encoding="utf-8") as f:
        for _ in range(n_lines):
            story = f"{rng.choice(subjects)} {rng.choice(verbs)}. {rng.choice(endings)}"
            f.write(story + "\n<|endofstory|>\n")
    print(f"Done. Corpus size: {os.path.getsize(out_path) / 1e6:.1f} MB")
    print("Replace this with real TinyStories data before actually training "
          "a model you intend to use.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-examples", type=int, default=200_000,
                         help="How many TinyStories examples to use (full set is ~2.1M)")
    parser.add_argument("--out", type=str, default="data/corpus.txt")
    parser.add_argument("--offline-fallback", action="store_true",
                         help="Skip download, generate tiny synthetic corpus for smoke-testing")
    args = parser.parse_args()

    if args.offline_fallback:
        build_offline_fallback(args.out)
    else:
        try:
            build_from_tinystories(args.max_examples, args.out)
        except Exception as e:
            print(f"Download failed ({e}). Falling back to offline synthetic corpus "
                  f"so you can still smoke-test the pipeline.")
            build_offline_fallback(args.out)
