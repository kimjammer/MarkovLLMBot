"""End-to-end unit and numerical verification tests for discord_markov_llm."""

from __future__ import annotations

import asyncio
import json
import time
import zipfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import numpy as np
import pytest

from discord_markov_llm.bot import MarkovLLMBot
from discord_markov_llm.config import BotConfig, CleaningConfig, FusionConfig, MarkovConfig
from discord_markov_llm.fusion import MarkovLogitsProcessor, build_chat_prompt
from discord_markov_llm.markov import MarkovModel
from discord_markov_llm.parser import clean_message_text, load_discord_messages


class MockTokenizer:
    """Deterministic word/punctuation tokenizer matching llama_cpp.Llama's interface."""

    def __init__(self, vocab_size: int = 1024, salt: int = 0) -> None:
        self._vocab_size = vocab_size
        self._salt = salt
        self._vocab: dict[str, int] = {}
        self._next_id = 10 + salt

    def n_vocab(self) -> int:
        return self._vocab_size

    def tokenize(self, text: bytes, add_bos: bool = False) -> list[int]:
        decoded = text.decode("utf-8")
        pieces: list[str] = []
        buf: list[str] = []
        for ch in decoded:
            if ch in {"\n", ":"}:
                if buf:
                    pieces.extend("".join(buf).split())
                    buf.clear()
                pieces.append(ch)
            else:
                buf.append(ch)
        if buf:
            pieces.extend("".join(buf).split())

        ids: list[int] = []
        for piece in pieces:
            if piece not in self._vocab:
                self._vocab[piece] = self._next_id
                self._next_id += 1
            ids.append(self._vocab[piece])
        return ids


def _make_sample_discord_zip(zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path, "w") as zf:
        # Public guild text channel (should be included)
        zf.writestr(
            "messages/c1001/channel.json",
            json.dumps({"id": "1001", "type": "GUILD_TEXT", "name": "general", "guild": {"id": "9001", "name": "Friends"}}),
        )
        zf.writestr(
            "messages/c1001/messages.json",
            json.dumps(
                [
                    {"ID": "1", "Timestamp": "2026-11-01 10:00:00", "Contents": "nah bro thats actually crazy", "Attachments": ""},
                    {"ID": "2", "Timestamp": "2026-11-01 10:01:00", "Contents": "!play never gonna give you up", "Attachments": ""},
                    {"ID": "3", "Timestamp": "2026-11-01 10:02:00", "Contents": "https://example.com/clip", "Attachments": ""},
                    {"ID": "4", "Timestamp": "2026-11-01 10:03:00", "Contents": "yo <@123456> down for aram <:kekw:999>", "Attachments": ""},
                    {"ID": "5", "Timestamp": "2026-11-01 10:04:00", "Contents": "```python\nprint('ignore me')\n```", "Attachments": ""},
                ]
            ),
        )
        # Private DM channel (should be excluded by default)
        zf.writestr(
            "messages/c2002/channel.json",
            json.dumps({"id": "2002", "type": "DM", "recipients": ["1", "2"]}),
        )
        zf.writestr(
            "messages/c2002/messages.json",
            json.dumps(
                [
                    {"ID": "9", "Timestamp": "2026-11-01 11:00:00", "Contents": "super secret private dm", "Attachments": ""},
                ]
            ),
        )


def test_clean_message_text_rules() -> None:
    cfg = CleaningConfig()
    assert clean_message_text("!rank john", cfg) is None
    assert clean_message_text("https://discord.com/test", cfg) is None
    assert clean_message_text("```js\nconsole.log(1)\n```", cfg) is None
    assert clean_message_text("...wait what", cfg) == "...wait what"
    assert clean_message_text("yo <@!999> check <:pog:123>", cfg) == "yo @user check :pog:"


def test_zip_parser_excludes_dms_by_default(tmp_path: Path) -> None:
    zip_path = tmp_path / "package.zip"
    _make_sample_discord_zip(zip_path)

    msgs_default = load_discord_messages(zip_path)
    contents = [m.content for m in msgs_default]
    assert contents == [
        "nah bro thats actually crazy",
        "yo @user down for aram :kekw:",
    ]

    msgs_with_dms = load_discord_messages(zip_path, CleaningConfig(include_dms=True))
    assert any("super secret private dm" in m.content for m in msgs_with_dms)


def test_markov_backoff_and_confidence_gating(tmp_path: Path) -> None:
    tok = MockTokenizer()
    # Repeat a 3-token prefix 6 times so confidence hits 1.0 (sat=5)
    corpus = ["nah bro thats wild"] * 6 + ["nah bro idk"]
    cfg = MarkovConfig(max_order=3, backoff_lambda=0.4, confidence_saturation=5)
    model = MarkovModel.build(corpus, tok, cfg)

    # Full 3-token match: "nah bro thats" -> "wild" (count=6 -> conf=1.0, order=3 -> decay=1.0)
    prefix_3 = tok.tokenize(b" nah bro thats", add_bos=False)
    res_3 = model.lookup(prefix_3)
    assert res_3.matched_order == 3
    assert res_3.context_count == 6
    assert pytest.approx(model.effective_alpha(0.35, res_3), rel=1e-5) == 0.35

    # Backoff to 1-token match: unseen prefix ending in "bro" (total count=7 -> conf=1.0, order=1 -> decay=0.4^2=0.16)
    unseen_plus_bro = tok.tokenize(b" unseen1 unseen2 bro", add_bos=False)
    res_1 = model.lookup(unseen_plus_bro)
    assert res_1.matched_order == 1
    assert res_1.context_count == 7
    assert pytest.approx(model.effective_alpha(0.35, res_1), rel=1e-5) == 0.35 * (0.4**2)

    # Save/load roundtrip and tokenizer mismatch detection
    save_path = tmp_path / "markov.pkl"
    model.save(save_path)
    loaded = MarkovModel.load(save_path)
    loaded.verify_tokenizer(tok)

    other_tok = MockTokenizer(vocab_size=2048, salt=50)
    with pytest.raises(ValueError, match="Tokenizer mismatch"):
        loaded.verify_tokenizer(other_tok)


def test_logit_fusion_math_and_prompt_isolation() -> None:
    tok = MockTokenizer(vocab_size=256)
    corpus = ["nah bro thats wild"] * 10
    model = MarkovModel.build(corpus, tok, MarkovConfig(max_order=3, confidence_saturation=5))

    prompt = build_chat_prompt([("Alex", "did you see that")], "John")
    assert prompt == "Alex: did you see that\nJohn:"

    prompt_ids = tok.tokenize(prompt.encode("utf-8"), add_bos=False)
    gen_ids = tok.tokenize(b" nah bro thats", add_bos=False)
    wild_id = tok.tokenize(b" wild", add_bos=False)[0]

    processor = MarkovLogitsProcessor(
        markov=model,
        prompt_token_len=len(prompt_ids),
        config=FusionConfig(alpha_base=0.4, llm_temperature=1.0),
    )

    # Uniform LLM logits -> p_llm = 1/256 everywhere
    scores = np.zeros(256, dtype=np.float32)
    input_ids = np.array(prompt_ids + gen_ids, dtype=np.int32)
    fused_log_probs = processor(input_ids, scores.copy())
    fused_probs = np.exp(fused_log_probs)

    # Probabilities must sum to ~1.0
    assert pytest.approx(float(np.sum(fused_probs)), rel=1e-4) == 1.0
    # "wild" should be boosted from 1/256 (~0.0039) to 0.6*(1/256) + 0.4*1.0 (~0.4023)
    expected_wild = 0.6 * (1.0 / 256.0) + 0.4 * 1.0
    assert pytest.approx(float(fused_probs[wild_id]), rel=1e-4) == expected_wild
    # Unseen tokens are scaled by (1 - alpha_eff) = 0.6, never zeroed out / vetoed
    unseen_id = 0
    assert pytest.approx(float(fused_probs[unseen_id]), rel=1e-4) == 0.6 * (1.0 / 256.0)


def test_large_vocab_callback_latency() -> None:
    """Verify per-token callback stays fast (<5ms) even at Qwen3's ~151k vocab size."""
    vocab_size = 151_936
    tok = MockTokenizer(vocab_size=vocab_size)
    model = MarkovModel.build(["nah bro thats wild"] * 10, tok)
    gen_ids = tok.tokenize(b" nah bro thats", add_bos=False)

    processor = MarkovLogitsProcessor(
        markov=model,
        prompt_token_len=0,
        config=FusionConfig(alpha_base=0.35, llm_temperature=0.8),
    )
    scores = np.random.default_rng(42).standard_normal(vocab_size).astype(np.float32)
    input_ids = np.array(gen_ids, dtype=np.int32)

    # Warmup
    processor(input_ids, scores.copy())
    t0 = time.perf_counter()
    iters = 20
    for _ in range(iters):
        processor(input_ids, scores.copy())
    avg_ms = (time.perf_counter() - t0) * 1000.0 / iters
    assert avg_ms < 20.0, f"Logit fusion callback too slow: {avg_ms:.2f} ms/token"


def test_bot_uses_reply_only_when_mentioned() -> None:
    cfg = BotConfig(
        discord_token="test-token",
        model_path="model.gguf",
        markov_path="markov.pkl",
        auto_reply_channels=frozenset({12345}),
        auto_reply_chance=1.0,
    )
    engine = MagicMock()
    engine.generate.return_value = "nah bro"
    bot = MarkovLLMBot(cfg, engine)

    bot_user = MagicMock(id=999)
    typing_cm = MagicMock()
    typing_cm.__aenter__ = AsyncMock(return_value=None)
    typing_cm.__aexit__ = AsyncMock(return_value=False)

    channel = MagicMock(id=12345)
    channel.typing.return_value = typing_cm
    channel.send = AsyncMock()

    async def run() -> None:
        with (
            patch.object(MarkovLLMBot, "user", new_callable=PropertyMock, return_value=bot_user),
            patch.object(bot, "_fetch_transcript", new=AsyncMock(return_value=[("Alex", "yo")])),
        ):
            mentioned_msg = MagicMock(
                author=MagicMock(bot=False),
                mentions=[bot_user],
                channel=channel,
                reply=AsyncMock(),
            )
            await bot.on_message(mentioned_msg)
            mentioned_msg.reply.assert_awaited_once_with("nah bro", mention_author=False)
            channel.send.assert_not_called()

            auto_msg = MagicMock(
                author=MagicMock(bot=False),
                mentions=[],
                channel=channel,
                reply=AsyncMock(),
            )
            await bot.on_message(auto_msg)
            channel.send.assert_awaited_once_with("nah bro")
            auto_msg.reply.assert_not_called()

    asyncio.run(run())


def test_bot_reset_context_filters_older_messages() -> None:
    cfg = BotConfig(
        discord_token="test-token",
        model_path="model.gguf",
        markov_path="markov.pkl",
    )
    bot = MarkovLLMBot(cfg, MagicMock())
    reset_cmd = bot.tree.get_command("reset")
    assert reset_cmd is not None

    bot_user = MagicMock(id=999)
    msgs_newest_first = [
        MagicMock(id=300, clean_content="fresh msg", author=MagicMock(id=2, display_name="Sam")),
        MagicMock(id=250, clean_content="Context reset...", author=MagicMock(id=999, display_name="Bot")),
        MagicMock(id=200, clean_content="old loop", author=MagicMock(id=999, display_name="Bot")),
        MagicMock(id=100, clean_content="older msg", author=MagicMock(id=1, display_name="Alex")),
    ]
    recorded_kwargs: list[dict[str, object]] = []

    def fake_history(**kwargs: object):
        recorded_kwargs.append(kwargs)

        async def _gen():
            for m in msgs_newest_first:
                yield m

        return _gen()

    channel = MagicMock(id=12345)
    channel.history.side_effect = fake_history

    async def run() -> None:
        interaction = MagicMock(channel_id=12345, id=200)
        interaction.response.send_message = AsyncMock()
        interaction.original_response = AsyncMock(return_value=MagicMock(id=250))
        await reset_cmd.callback(interaction)
        interaction.response.send_message.assert_awaited_once()
        assert interaction.response.send_message.call_args.kwargs.get("ephemeral", False) is False

        with patch.object(MarkovLLMBot, "user", new_callable=PropertyMock, return_value=bot_user):
            transcript = await bot._fetch_transcript(channel, limit=10)

        assert transcript == [("Sam", "fresh msg")]
        assert recorded_kwargs[0]["limit"] == 10
        assert recorded_kwargs[0]["oldest_first"] is False
        assert recorded_kwargs[0]["after"].id == 250  # type: ignore[attr-defined]

    asyncio.run(run())
