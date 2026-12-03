"""Configuration dataclasses for parsing, Markov indexing, logit fusion, and the bot."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class CleaningConfig:
    """Rules for filtering and normalizing Discord Data Package messages."""

    include_dms: bool = False
    allowed_guild_ids: frozenset[str] = field(default_factory=frozenset)
    allowed_channel_ids: frozenset[str] = field(default_factory=frozenset)
    min_chars: int = 2
    max_chars: int = 500
    strip_code_blocks: bool = True
    strip_urls: bool = True
    replace_mentions: bool = True
    command_prefixes: tuple[str, ...] = ("!", "/", ".", "$", "?", "-")


@dataclass(frozen=True)
class MarkovConfig:
    """Parameters for token-aligned n-gram indexing and Stupid Backoff."""

    max_order: int = 3  # 3-token context = 4-gram model
    backoff_lambda: float = 0.4  # Brants et al. (2007) Stupid Backoff factor
    confidence_saturation: int = 5  # Context count at which confidence reaches 1.0
    min_context_count: int = 1  # Drop contexts seen fewer than this many times
    start_marker_text: str = ":"  # Synthetic prefix token matching "Name:" in prompts
    end_marker_text: str = "\n"  # Message boundary / stop token


@dataclass(frozen=True)
class FusionConfig:
    """Runtime hyperparameters for confidence-gated linear logit interpolation."""

    alpha_base: float = 0.35
    llm_temperature: float = 0.80
    sampler_temperature: float = 1.0  # Keep 1.0 when temperature is applied inside processor
    min_p: float = 0.05
    repeat_penalty: float = 1.10
    max_tokens: int = 48
    stop_sequences: tuple[str, ...] = ("\n",)
    eps: float = 1e-12


@dataclass
class BotConfig:
    """Discord bot and local llama.cpp runtime configuration."""

    discord_token: str
    model_path: str
    markov_path: str
    persona_name: str = "John"
    n_gpu_layers: int = -1
    n_ctx: int = 2048
    history_limit: int = 10
    alpha_base: float = 0.35
    temperature: float = 0.80
    min_p: float = 0.05
    repeat_penalty: float = 1.10
    max_tokens: int = 48
    auto_reply_channels: frozenset[int] = field(default_factory=frozenset)
    auto_reply_chance: float = 0.0

    @classmethod
    def from_env(cls) -> BotConfig:
        """Load bot configuration from environment variables."""
        raw_channels = os.getenv("AUTO_REPLY_CHANNELS", "").strip()
        channels = frozenset(
            int(ch.strip()) for ch in raw_channels.split(",") if ch.strip().isdigit()
        )
        return cls(
            discord_token=os.environ["DISCORD_TOKEN"],
            model_path=os.environ["MODEL_PATH"],
            markov_path=os.environ["MARKOV_PATH"],
            persona_name=os.getenv("BOT_PERSONA_NAME", "John"),
            n_gpu_layers=int(os.getenv("N_GPU_LAYERS", "-1")),
            n_ctx=int(os.getenv("N_CTX", "2048")),
            history_limit=int(os.getenv("HISTORY_LIMIT", "10")),
            alpha_base=float(os.getenv("ALPHA_BASE", "0.35")),
            temperature=float(os.getenv("TEMPERATURE", "0.80")),
            min_p=float(os.getenv("MIN_P", "0.05")),
            repeat_penalty=float(os.getenv("REPEAT_PENALTY", "1.10")),
            max_tokens=int(os.getenv("MAX_TOKENS", "48")),
            auto_reply_channels=channels,
            auto_reply_chance=float(os.getenv("AUTO_REPLY_CHANCE", "0.0")),
        )
