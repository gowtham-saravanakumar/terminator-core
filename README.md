# Terminator-Core — Stage 1

## What this stage actually is (read this first)

This is **not** a chatbot yet. It's the proof that the pipeline works end to end:
tokenizer → tiny transformer → training loop → text that looks like real sentences.

A ~10M parameter model trained from scratch, at this stage, can realistically learn to
produce **short, grammatical, coherent English** in a narrow domain (think: simple
children's-story sentences), not open-domain conversation. That's the honest bar for
Stage 1, and it's still a real milestone — most people never get even this far end to end.

## The staged roadmap (so scope doesn't sprawl)

| Stage | Params | Goal | What "success" looks like |
|---|---|---|---|
| 1 (this) | ~10M | Prove the pipeline | Coherent short sentences, stable loss curve |
| 2 | ~100M | Real short-form fluency | Multi-sentence coherence, basic Q&A |
| 3 | ~1B | Instruction following | Follows simple instructions after fine-tuning |
| 4 | 1B+ | Chat | Multi-turn dialogue, needs RLHF/DPO-style tuning, not just pretraining |

Every stage is gated on the previous one actually working — same as you planned.
The "combine Foundation / Generative / Predictive / Specialist models into one system"
idea becomes relevant around Stage 3–4, as a router sitting on top of this core. Building
it now would just be dead weight with nothing to route to yet.

## About "fully automated, learns from the internet continuously"

I've deliberately **not** built that in Stage 1, and want to flag why before you build it later:

- **Uncurated scraping** pulls in low-quality, biased, and sometimes illegal-to-use text.
  Every real foundation model uses filtered, deduplicated, license-checked data — not a raw firehose.
- **Training a model on its own outputs in a loop degrades it** — this is a documented
  failure mode called *model collapse*. Continual learning needs fresh, human-or-classifier-filtered
  data and versioned checkpoints you can roll back, not a blind self-feeding loop.
- The right version of "self-updating" is: a **scheduled pipeline** — scrape/curate → filter →
  dedupe → human-or-automated quality gate → append to training set → retrain a checkpoint →
  eval before promoting it. That's buildable later as its own component. Not Stage 1.

## Stage 1 contents

```
terminator-core/
├── tokenizer/
│   ├── prepare_corpus.py     # builds a Stage-1 training corpus (TinyStories-style)
│   └── train_tokenizer.py    # trains a byte-level BPE tokenizer, CPU/RAM friendly
├── model/
│   └── terminator_core.py    # ~10M param GPT-style transformer, pure PyTorch
├── train.py                  # end-to-end training loop, CPU-friendly, checkpointed
├── chat.py                   # simple text-generation REPL to test the trained model
├── requirements.txt
└── render.md                 # notes for running this on Render.com
```

## Why this tokenizer design

- **Byte-level BPE**, vocab size **8,192** (not 50k like GPT-2/3). A 10M param model spends
  a huge fraction of its parameters on the embedding table if vocab is large — small vocab
  keeps more capacity in the actual reasoning layers, which matters a lot at this scale.
- Byte-level fallback means **no unknown-token crashes**, ever — any input, any language,
  any typo, degrades gracefully to bytes instead of breaking.
- Trained on the *same domain* as Stage 1 training data (not a generic web tokenizer),
  so token efficiency is highest exactly where the model needs it.

## Why this architecture

- Pre-norm decoder-only transformer (GPT-style), 6 layers, 8 heads, 256 embedding dim,
  256-token context window.
- **Weight tying** between input embedding and output projection — halves the biggest
  parameter cost for free, standard practice at small scale.
- No fused/flash-attention dependencies — plain PyTorch `scaled_dot_product_attention`,
  which runs fine on CPU and works unmodified on Render's CPU instances.

## How to run Stage 1

```bash
pip install -r requirements.txt

# 1. Build the training corpus
python tokenizer/prepare_corpus.py

# 2. Train the tokenizer on it
python tokenizer/train_tokenizer.py

# 3. Train the model
python train.py

# 4. Talk to it (informally — this is a sentence-completion test, not chat)
python chat.py
```

See `render.md` for deploying steps 3–4 on Render.com within free/starter CPU limits.

## What "done" looks like for Stage 1

- Training loss curve goes down and stabilizes (not diverging, not stuck flat).
- `chat.py` produces grammatical English sentences that stay on-topic for a sentence or two.
- You have a saved checkpoint (`checkpoints/terminator_core_stage1.pt`) and a training log.

Once that's true — and only then — we scale to Stage 2 (~100M params) with a larger,
more diverse corpus, and start introducing very basic instruction-style examples.
