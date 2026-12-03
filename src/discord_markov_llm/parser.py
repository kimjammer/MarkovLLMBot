"""Parser and cleaner for Discord Data Package exports (ZIP or extracted folder)."""

from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from .config import CleaningConfig

_CODE_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_USER_MENTION_RE = re.compile(r"<@!?\d+>")
_ROLE_MENTION_RE = re.compile(r"<@&\d+>")
_CHANNEL_MENTION_RE = re.compile(r"<#\d+>")
_CUSTOM_EMOJI_RE = re.compile(r"<a?:([A-Za-z0-9_]+):\d+>")
_WHITESPACE_RE = re.compile(r"[ \t]+")

# Discord channel types that represent private DMs (both string and numeric enum forms)
_DM_TYPES = {"DM", "GROUP_DM", "1", "3"}


@dataclass(frozen=True)
class DiscordMessage:
    """A single cleaned message extracted from a Discord Data Package."""

    channel_id: str
    guild_id: str | None
    timestamp: str
    content: str


def clean_message_text(text: str, config: CleaningConfig) -> str | None:
    """Clean a single message while preserving casing, punctuation, and slang."""
    if not text:
        return None

    cleaned = text.strip()
    if not cleaned:
        return None

    # Skip bot commands like !play, /roll, .rank
    if config.command_prefixes and cleaned.startswith(config.command_prefixes):
        # Allow ellipses like "..." or negative numbers like "-5"
        if not (cleaned.startswith("...") or (cleaned.startswith("-") and len(cleaned) > 1 and cleaned[1].isdigit())):
            return None

    if config.strip_code_blocks:
        cleaned = _CODE_BLOCK_RE.sub("", cleaned)

    if config.strip_urls:
        cleaned = _URL_RE.sub("", cleaned)

    if config.replace_mentions:
        cleaned = _USER_MENTION_RE.sub("@user", cleaned)
        cleaned = _ROLE_MENTION_RE.sub("@role", cleaned)
        cleaned = _CHANNEL_MENTION_RE.sub("#channel", cleaned)

    # Convert custom Discord emoji syntax <:kekw:12345> -> :kekw:
    cleaned = _CUSTOM_EMOJI_RE.sub(r":\1:", cleaned)

    # Collapse multi-line messages to a single line since "\n" is our turn stop token
    cleaned = cleaned.replace("\r\n", " ").replace("\n", " ")
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()

    if len(cleaned) < config.min_chars or len(cleaned) > config.max_chars:
        return None

    return cleaned


def _channel_allowed(channel_meta: dict, channel_id: str, config: CleaningConfig) -> tuple[bool, str | None]:
    """Check whether a channel passes DM, guild, and channel allowlist filters."""
    raw_type = str(channel_meta.get("type", "")).upper()
    guild = channel_meta.get("guild")
    guild_id = str(guild["id"]) if isinstance(guild, dict) and "id" in guild else None

    is_dm = raw_type in _DM_TYPES or (guild_id is None and raw_type not in {"GUILD_TEXT", "PUBLIC_THREAD", "PRIVATE_THREAD"})
    if is_dm and not config.include_dms:
        return False, guild_id

    if config.allowed_channel_ids and channel_id not in config.allowed_channel_ids:
        return False, guild_id

    if config.allowed_guild_ids and (guild_id is None or guild_id not in config.allowed_guild_ids):
        return False, guild_id

    return True, guild_id


def _iter_messages_from_json_bytes(raw: bytes) -> Iterator[tuple[str, str]]:
    """Yield (timestamp, contents) pairs from a Discord messages.json payload."""
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, list):
        return
    for row in data:
        if isinstance(row, dict):
            yield str(row.get("Timestamp", "")), str(row.get("Contents", ""))


def _iter_messages_from_csv_bytes(raw: bytes) -> Iterator[tuple[str, str]]:
    """Yield (timestamp, contents) pairs from a legacy Discord messages.csv payload."""
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8", errors="replace")))
    for row in reader:
        yield str(row.get("Timestamp", "")), str(row.get("Contents", ""))


def _iter_from_zip(zip_path: Path, config: CleaningConfig) -> Iterator[DiscordMessage]:
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        # Group files by their channel directory (e.g., messages/c123456789/)
        channel_files: dict[str, dict[str, str]] = {}
        for name in names:
            parts = Path(name).parts
            if len(parts) >= 2 and parts[-1] in {"channel.json", "messages.json", "messages.csv"}:
                parent = str(Path(*parts[:-1]))
                channel_files.setdefault(parent, {})[parts[-1]] = name

        for parent, files in sorted(channel_files.items()):
            channel_meta: dict = {}
            if "channel.json" in files:
                try:
                    channel_meta = json.loads(zf.read(files["channel.json"]).decode("utf-8"))
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue

            folder_name = Path(parent).name
            channel_id = str(channel_meta.get("id") or folder_name.lstrip("c"))
            allowed, guild_id = _channel_allowed(channel_meta, channel_id, config)
            if not allowed:
                continue

            if "messages.json" in files:
                raw_iter = _iter_messages_from_json_bytes(zf.read(files["messages.json"]))
            elif "messages.csv" in files:
                raw_iter = _iter_messages_from_csv_bytes(zf.read(files["messages.csv"]))
            else:
                continue

            for ts, text in raw_iter:
                cleaned = clean_message_text(text, config)
                if cleaned is not None:
                    yield DiscordMessage(
                        channel_id=channel_id,
                        guild_id=guild_id,
                        timestamp=ts,
                        content=cleaned,
                    )


def _iter_from_dir(root_dir: Path, config: CleaningConfig) -> Iterator[DiscordMessage]:
    messages_root = root_dir / "messages" if (root_dir / "messages").is_dir() else root_dir
    for channel_json in sorted(messages_root.rglob("channel.json")):
        folder = channel_json.parent
        try:
            channel_meta = json.loads(channel_json.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue

        channel_id = str(channel_meta.get("id") or folder.name.lstrip("c"))
        allowed, guild_id = _channel_allowed(channel_meta, channel_id, config)
        if not allowed:
            continue

        json_file = folder / "messages.json"
        csv_file = folder / "messages.csv"
        if json_file.is_file():
            raw_iter = _iter_messages_from_json_bytes(json_file.read_bytes())
        elif csv_file.is_file():
            raw_iter = _iter_messages_from_csv_bytes(csv_file.read_bytes())
        else:
            continue

        for ts, text in raw_iter:
            cleaned = clean_message_text(text, config)
            if cleaned is not None:
                yield DiscordMessage(
                    channel_id=channel_id,
                    guild_id=guild_id,
                    timestamp=ts,
                    content=cleaned,
                )


def load_discord_messages(
    source_path: str | Path,
    config: CleaningConfig | None = None,
) -> list[DiscordMessage]:
    """Load and clean messages from a Discord Data Package ZIP or extracted folder."""
    cfg = config or CleaningConfig()
    path = Path(source_path)
    if not path.exists():
        raise FileNotFoundError(f"Discord data package not found: {path}")

    if path.is_file() and zipfile.is_zipfile(path):
        return list(_iter_from_zip(path, cfg))
    if path.is_dir():
        return list(_iter_from_dir(path, cfg))
    raise ValueError(f"Expected a ZIP file or extracted package directory, got: {path}")
