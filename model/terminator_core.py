"""
Terminator-Core Stage 1 architecture.

A minimal decoder-only (GPT-style) transformer, ~10M parameters, designed
to train on CPU with modest RAM. No custom CUDA kernels, no flash-attention
dependency -- just `torch.nn.functional.scaled_dot_product_attention`,
which PyTorch runs efficiently on CPU too.

Default config (~10M params with weight tying):
    vocab_size = 8192
    n_embd     = 256
    n_layer    = 6
    n_head     = 8
    block_size = 256   (context window, in tokens)

Why weight tying: the input embedding table and the output (logits)
projection are mathematically doing related jobs (mapping between token
ids and a vector space). Sharing the same matrix for both saves ~2M
params here -- at 10M total, that's a meaningful chunk of budget you'd
rather spend on the actual transformer layers.
"""
from dataclasses import dataclass

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TerminatorConfig:
    vocab_size: int = 8192
    n_embd: int = 256
    n_layer: int = 6
    n_head: int = 8
    block_size: int = 256
    dropout: float = 0.1
    bias: bool = False  # no bias in Linear/LayerNorm, small speed+stability win


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: TerminatorConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.dropout = cfg.dropout

        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)

    def forward(self, x, past_kv=None, use_cache=False):
        B, T, C = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.split(C, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # B, nh, T, hd
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=2)  # grow along the sequence dim
            v = torch.cat([past_v, v], dim=2)

        present_kv = (k, v) if use_cache else None

        # Only the very first (prompt) pass needs the causal mask -- once we're
        # generating one new token at a time against a cache of past tokens,
        # that single new token is allowed to attend to everything already in
        # the cache (all of which is causally "before" it), so no mask is needed.
        is_causal = past_kv is None

        y = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.proj(y)), present_kv


class MLP(nn.Module):
    """Standard 4x expansion feed-forward block."""
    def __init__(self, cfg: TerminatorConfig):
        super().__init__()
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=cfg.bias)
        self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.dropout = nn.Dropout(cfg.dropout)
        self.act = nn.GELU()

    def forward(self, x):
        return self.dropout(self.proj(self.act(self.fc(x))))


class Block(nn.Module):
    """Pre-norm transformer block: LN -> Attn -> residual, LN -> MLP -> residual."""
    def __init__(self, cfg: TerminatorConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.mlp = MLP(cfg)

    def forward(self, x, past_kv=None, use_cache=False):
        attn_out, present_kv = self.attn(self.ln1(x), past_kv=past_kv, use_cache=use_cache)
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        return x, present_kv


class TerminatorCore(nn.Module):
    def __init__(self, cfg: TerminatorConfig):
        super().__init__()
        self.cfg = cfg

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        # weight tying: share the embedding matrix with the output projection
        self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)
        # scaled init for residual projections, GPT-2 style
        for name, p in self.named_parameters():
            if name.endswith("proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self, non_embedding=False) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.pos_emb.weight.numel()
        return n

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None,
                past_kvs=None, use_cache=False):
        B, T = idx.shape
        past_length = past_kvs[0][0].size(2) if past_kvs is not None else 0
        assert past_length + T <= self.cfg.block_size, (
            f"sequence length {past_length + T} exceeds block_size {self.cfg.block_size}"
        )

        pos = torch.arange(past_length, past_length + T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))

        new_kvs = [] if use_cache else None
        for i, block in enumerate(self.blocks):
            past_kv = past_kvs[i] if past_kvs is not None else None
            x, present_kv = block(x, past_kv=past_kv, use_cache=use_cache)
            if use_cache:
                new_kvs.append(present_kv)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,
            )
        return logits, loss, new_kvs

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=40):
        """Non-streaming generation (kept for backwards compatibility / batch use).
        Internally uses the KV cache, so it's just as fast as generate_stream --
        it just returns everything at once instead of yielding token by token."""
        self.eval()
        for _ in self.generate_stream(idx, max_new_tokens, temperature, top_k):
            pass
        return idx if not hasattr(self, "_last_idx") else self._last_idx

    @torch.no_grad()
    def generate_stream(self, idx, max_new_tokens, temperature=0.8, top_k=40):
        """
        Real-time token-by-token generation using a KV cache.

        This is the actual "real-time chat" primitive: instead of recomputing
        attention over the whole growing sequence at every step (O(n^2) total
        work, and no output until everything is done), each new token only
        needs a forward pass over ITSELF, reusing cached keys/values for
        everything before it. That's what lets an API layer stream tokens to
        the user as they're produced instead of waiting for the full reply.

        Yields: (token_id: int, is_first: bool) for each new token, so a
        caller can decode incrementally.
        """
        self.eval()
        idx_cond = idx if idx.size(1) <= self.cfg.block_size else idx[:, -self.cfg.block_size:]

        # Prime the cache with the full prompt in one forward pass.
        logits, _, past_kvs = self(idx_cond, use_cache=True)
        next_id = self._sample(logits[:, -1, :], temperature, top_k)
        idx = torch.cat((idx, next_id), dim=1)
        yield next_id.item(), True

        for _ in range(max_new_tokens - 1):
            if idx.size(1) >= self.cfg.block_size:
                break  # out of context room; stop rather than corrupt the cache
            logits, _, past_kvs = self(next_id, use_cache=True, past_kvs=past_kvs)
            next_id = self._sample(logits[:, -1, :], temperature, top_k)
            idx = torch.cat((idx, next_id), dim=1)
            yield next_id.item(), False

        self._last_idx = idx

    def _sample(self, logits, temperature, top_k):
        logits = logits / max(temperature, 1e-6)
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float("inf")
        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1)


if __name__ == "__main__":
    cfg = TerminatorConfig()
    model = TerminatorCore(cfg)
    total = model.num_params()
    print(f"Terminator-Core Stage 1 config: {cfg}")
    print(f"Total parameters: {total:,} ({total / 1e6:.2f}M)")

    # smoke test forward pass
    dummy = torch.randint(0, cfg.vocab_size, (2, 32))
    logits, loss, _ = model(dummy, targets=dummy)
    print(f"Forward pass OK. logits shape: {tuple(logits.shape)}, loss: {loss.item():.3f}")

    # smoke test streaming generation with KV cache
    prompt = torch.randint(0, cfg.vocab_size, (1, 5))
    tokens = []
    for token_id, is_first in model.generate_stream(prompt, max_new_tokens=10):
        tokens.append(token_id)
    print(f"Streaming generation OK. Produced {len(tokens)} tokens via KV cache.")
