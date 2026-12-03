"""Token-aligned multi-order Markov model with Stupid Backoff and confidence gating."""

from __future__ import annotations

import hashlib
import pickle
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Protocol, Sequence

import numpy as np
import numpy.typing as npt

from .config import MarkovConfig


class TokenizerProtocol(Protocol):
    """Minimal tokenizer interface matching llama_cpp.Llama."""

    def tokenize(self, text: bytes, add_bos: bool = False) -> list[int]: ...

    def n_vocab(self) -> int: ...


@dataclass(frozen=True)
class MarkovLookupResult:
    """Sparse next-token distribution returned by a Markov context lookup."""

    matched_order: int  # 0 if no match, else 1..max_order
    context_count: int  # Total transitions observed for the matched context
    token_ids: npt.NDArray[np.int32]  # Candidate next token IDs
    probs: npt.NDArray[np.float32]  # Probability mass over candidate token IDs


def compute_tokenizer_fingerprint(tokenizer: TokenizerProtocol) -> str:
    """Create a deterministic fingerprint to detect model/tokenizer mismatches on load."""
    probes = [
        b"hello world",
        b" lol wtf no way\n",
        b": test 12345",
        b"gg wp",
    ]
    h = hashlib.sha256()
    h.update(str(tokenizer.n_vocab()).encode("utf-8"))
    for probe in probes:
        ids = tokenizer.tokenize(probe, add_bos=False)
        h.update(b"|")
        h.update(",".join(map(str, ids)).encode("utf-8"))
    return h.hexdigest()[:16]


class MarkovModel:
    """Compact token-aligned n-gram model supporting Stupid Backoff lookup."""

    def __init__(
        self,
        table: dict[tuple[int, ...], tuple[int, npt.NDArray[np.int32], npt.NDArray[np.float32]]],
        config: MarkovConfig,
        vocab_size: int,
        tokenizer_fingerprint: str,
        start_tokens: tuple[int, ...],
        end_tokens: tuple[int, ...],
        message_count: int = 0,
        token_count: int = 0,
    ) -> None:
        self.table = table
        self.config = config
        self.vocab_size = vocab_size
        self.tokenizer_fingerprint = tokenizer_fingerprint
        self.start_tokens = start_tokens
        self.end_tokens = end_tokens
        self.message_count = message_count
        self.token_count = token_count

    @classmethod
    def build(
        cls,
        messages: Iterable[str],
        tokenizer: TokenizerProtocol,
        config: MarkovConfig | None = None,
    ) -> MarkovModel:
        """Tokenize messages with the LLM's tokenizer and build multi-order n-gram tables."""
        cfg = config or MarkovConfig()
        start_tokens = tuple(tokenizer.tokenize(cfg.start_marker_text.encode("utf-8"), add_bos=False))
        end_tokens = tuple(tokenizer.tokenize(cfg.end_marker_text.encode("utf-8"), add_bos=False))

        counts: dict[tuple[int, ...], Counter[int]] = defaultdict(Counter)
        message_count = 0
        token_count = 0

        for msg in messages:
            msg_tokens = tokenizer.tokenize(f" {msg}{cfg.end_marker_text}".encode("utf-8"), add_bos=False)
            if not msg_tokens:
                continue
            seq = list(start_tokens) + msg_tokens
            message_count += 1
            token_count += len(msg_tokens)

            # Index every transition from context length 1..max_order
            start_idx = len(start_tokens)
            for pos in range(start_idx, len(seq)):
                nxt = seq[pos]
                max_k = min(cfg.max_order, pos)
                for k in range(1, max_k + 1):
                    ctx = tuple(seq[pos - k : pos])
                    counts[ctx][nxt] += 1

        table: dict[tuple[int, ...], tuple[int, npt.NDArray[np.int32], npt.NDArray[np.float32]]] = {}
        for ctx, counter in counts.items():
            total = sum(counter.values())
            if total < cfg.min_context_count:
                continue
            items = counter.most_common()
            ids = np.fromiter((tok for tok, _ in items), dtype=np.int32, count=len(items))
            probs = np.fromiter((cnt / total for _, cnt in items), dtype=np.float32, count=len(items))
            table[ctx] = (total, ids, probs)

        return cls(
            table=table,
            config=cfg,
            vocab_size=tokenizer.n_vocab(),
            tokenizer_fingerprint=compute_tokenizer_fingerprint(tokenizer),
            start_tokens=start_tokens,
            end_tokens=end_tokens,
            message_count=message_count,
            token_count=token_count,
        )

    def lookup(self, generated_tokens: Sequence[int]) -> MarkovLookupResult:
        """Find the longest matching suffix (up to max_order) in the Markov table."""
        # Prepend start_tokens so the very first generated token can match start-of-message habits
        full_history = (*self.start_tokens, *generated_tokens)
        max_k = min(self.config.max_order, len(full_history))
        for k in range(max_k, 0, -1):
            ctx = tuple(full_history[-k:])
            entry = self.table.get(ctx)
            if entry is not None:
                total, ids, probs = entry
                return MarkovLookupResult(
                    matched_order=k,
                    context_count=total,
                    token_ids=ids,
                    probs=probs,
                )
        return MarkovLookupResult(
            matched_order=0,
            context_count=0,
            token_ids=np.empty(0, dtype=np.int32),
            probs=np.empty(0, dtype=np.float32),
        )

    def effective_alpha(self, alpha_base: float, result: MarkovLookupResult) -> float:
        """Compute Stupid-Backoff + confidence-gated interpolation weight."""
        if result.matched_order <= 0 or alpha_base <= 0.0:
            return 0.0
        order_decay = self.config.backoff_lambda ** (self.config.max_order - result.matched_order)
        confidence = min(1.0, result.context_count / max(1, self.config.confidence_saturation))
        return float(min(1.0, max(0.0, alpha_base * order_decay * confidence)))

    def verify_tokenizer(self, tokenizer: TokenizerProtocol) -> None:
        """Raise ValueError if the loaded LLM tokenizer does not match the Markov DB."""
        actual = compute_tokenizer_fingerprint(tokenizer)
        if actual != self.tokenizer_fingerprint:
            raise ValueError(
                f"Tokenizer mismatch: Markov DB was built with fingerprint "
                f"{self.tokenizer_fingerprint!r}, but the loaded model has {actual!r}. "
                f"Rebuild the Markov DB using the same GGUF model."
            )

    def save(self, path: str | Path) -> None:
        """Serialize the Markov table to disk."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: str | Path) -> MarkovModel:
        """Load a serialized MarkovModel from disk."""
        with Path(path).open("rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected MarkovModel in {path}, got {type(obj).__name__}")
        return obj
