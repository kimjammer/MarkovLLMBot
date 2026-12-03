"""Discord bot combining a token-aligned Markov chain with local LLM logits."""

from .config import BotConfig, CleaningConfig, FusionConfig, MarkovConfig
from .fusion import LocalFusionEngine, MarkovLogitsProcessor, build_chat_prompt
from .markov import MarkovLookupResult, MarkovModel
from .parser import DiscordMessage, load_discord_messages

__all__ = [
    "BotConfig",
    "CleaningConfig",
    "DiscordMessage",
    "FusionConfig",
    "LocalFusionEngine",
    "MarkovConfig",
    "MarkovLogitsProcessor",
    "MarkovLookupResult",
    "MarkovModel",
    "build_chat_prompt",
    "load_discord_messages",
]
