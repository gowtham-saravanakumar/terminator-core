"""
Thin service layer around model/terminator_core.py + a trained checkpoint.

Loads the checkpoint once at process startup, exposes a thread-safe
streaming generator the API layer turns into a live HTTP stream. This is
what makes the chat feel real-time: tokens leave the process as soon as
the model produces them, not after the full reply is assembled.
"""
import os
import sys
import threading
import time
from typing import Iterator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402
from model.terminator_core import TerminatorCore  # noqa: E402

CKPT_PATH = os.environ.get(
    "TERMINATOR_CKPT",
    os.path.join(ROOT, "checkpoints", "terminator_core_stage1.pt"),
)
TOKENIZER_PATH = os.environ.get(
    "TERMINATOR_TOKENIZER",
    os.path.join(ROOT, "tokenizer", "terminator_tokenizer", "tokenizer.json"),
)


class ModelUnavailableError(RuntimeError):
    """Raised when the checkpoint/tokenizer can't be loaded."""


class ModelService:
    """Loads the model + tokenizer once; serializes generation calls.

    The model itself holds no mutable state across a single generate_stream()
    call (the KV cache lives in local variables threaded through the
    generator, not on `self`), but CPU inference is the bottleneck resource
    here -- a lock keeps concurrent requests from fighting over the same
    core and thrashing, rather than actually parallelizing.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._load_lock = threading.Lock()
        self.tokenizer = None
        self.model = None
        self.meta = {}

    def load(self):
        if self.model is not None:
            return
        with self._load_lock:
            if self.model is not None:
                return

            if not os.path.exists(CKPT_PATH):
                raise ModelUnavailableError(f"checkpoint not found at {CKPT_PATH}")
            if not os.path.exists(TOKENIZER_PATH):
                raise ModelUnavailableError(f"tokenizer not found at {TOKENIZER_PATH}")

            start = time.time()
            tokenizer = Tokenizer.from_file(TOKENIZER_PATH)

            ckpt = torch.load(CKPT_PATH, map_location="cpu")
            model = TerminatorCore(ckpt["config"])
            model.load_state_dict(ckpt["model"])
            model.eval()

            self.tokenizer = tokenizer
            self.model = model
            self.meta = {
                "step": ckpt.get("step", "?"),
                "config": vars(ckpt["config"]) if hasattr(ckpt["config"], "__dict__") else ckpt["config"],
                "total_params": sum(p.numel() for p in model.parameters()),
                "load_seconds": round(time.time() - start, 3),
            }

    def stream_chat(
        self,
        prompt: str,
        max_new_tokens: int = 120,
        temperature: float = 0.8,
        top_k: int = 40,
    ) -> Iterator[str]:
        """Yields text deltas (not full text) as the model generates them."""
        self.load()

        prompt = (prompt or "").strip()
        if not prompt:
            raise ValueError("prompt must not be empty")

        block_size = self.model.cfg.block_size
        prompt_ids = self.tokenizer.encode(prompt).ids[-block_size:]
        x = torch.tensor([prompt_ids], dtype=torch.long)

        with self._lock:
            produced_ids = []
            printed = ""
            for token_id, _is_first in self.model.generate_stream(
                x, max_new_tokens=max_new_tokens,
                temperature=temperature, top_k=top_k,
            ):
                produced_ids.append(token_id)
                full_text = self.tokenizer.decode(prompt_ids + produced_ids)
                delta = full_text[len(printed):]
                if delta:
                    printed = full_text
                    yield delta


# Singleton used by the API layer.
service = ModelService()
