# Running Stage 1 on Render.com

Render's free/starter tiers are CPU-only with limited RAM and, importantly,
**no persistent disk on the free tier** and **request timeouts on web
services**. Training doesn't fit the "web service" model well — treat it
as a **Background Worker** or a one-off **Job**, not a web request handler.

## Recommended setup

1. **Use a Render "Background Worker"**, not a Web Service. Training runs
   for a long time; it isn't answering HTTP requests.
2. **Attach a paid persistent disk** if you want checkpoints to survive
   restarts — the free tier's ephemeral filesystem wipes on redeploy, which
   will silently lose your `checkpoints/` and `data/corpus_tokens.bin`.
   This is the single most common way people lose hours of training on
   free-tier Render, so don't skip it.
3. **Start command:**
   ```
   python tokenizer/prepare_corpus.py --max-examples 200000 && \
   python tokenizer/train_tokenizer.py && \
   python train.py --max-steps 5000 --batch-size 8 --grad-accum-steps 8
   ```
   Smaller `--batch-size` with larger `--grad-accum-steps` keeps peak RAM
   down while keeping the effective batch size (batch_size × grad_accum)
   reasonable — tune both to whatever instance RAM you're on.
4. **Set `--max-steps` conservatively at first** (e.g. 1000) to confirm the
   whole pipeline runs on Render before committing to a long paid run.
5. Training logs go to stdout — watch Render's log stream for the loss
   curve; that's your signal of whether it's working before you spend more
   compute budget.

## Realistic sizing

At ~10M params, batch_size=8, block_size=256, this comfortably fits in
under 1GB RAM. Stage 2 (~100M params) will need Render's larger CPU
instances or a GPU-backed provider — cross that bridge when Stage 1's
loss curve and `chat.py` output actually look right.
