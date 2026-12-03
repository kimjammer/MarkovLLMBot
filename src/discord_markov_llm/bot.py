"""discord.py bot wiring for the Markov-fused local LLM."""

from __future__ import annotations

import asyncio
import random

import discord
from discord import app_commands
from dotenv import load_dotenv

from .config import BotConfig, FusionConfig
from .fusion import LocalFusionEngine


class MarkovLLMBot(discord.Client):
    """Discord client that replies using recent channel context and Markov-fused logits."""

    def __init__(self, config: BotConfig, engine: LocalFusionEngine) -> None:
        intents = discord.Intents.default()
        intents.message_content = True
        super().__init__(intents=intents)

        self.config = config
        self.engine = engine
        self.tree = app_commands.CommandTree(self)
        self._inference_lock = asyncio.Lock()
        self.alpha_base = config.alpha_base
        self.temperature = config.temperature
        self._context_cutoff_ids: dict[int, int] = {}

        self._register_commands()

    def _fusion_config(self) -> FusionConfig:
        return FusionConfig(
            alpha_base=self.alpha_base,
            llm_temperature=self.temperature,
            min_p=self.config.min_p,
            repeat_penalty=self.config.repeat_penalty,
            max_tokens=self.config.max_tokens,
        )

    async def _fetch_transcript(
        self,
        channel: discord.abc.Messageable,
        limit: int,
    ) -> list[tuple[str, str]]:
        """Fetch recent channel messages ordered oldest -> newest."""
        channel_id = getattr(channel, "id", None)
        cutoff_id = self._context_cutoff_ids.get(channel_id) if isinstance(channel_id, int) else None
        history_kwargs: dict[str, object] = {"limit": limit}
        if cutoff_id is not None:
            history_kwargs["after"] = discord.Object(id=cutoff_id)
            history_kwargs["oldest_first"] = False

        items: list[tuple[str, str]] = []
        async for msg in channel.history(**history_kwargs):  # type: ignore[arg-type]
            if cutoff_id is not None and msg.id <= cutoff_id:
                continue
            content = msg.clean_content.strip()
            if not content:
                continue
            author = self.config.persona_name if (self.user and msg.author.id == self.user.id) else msg.author.display_name
            items.append((author, content))
        items.reverse()
        return items

    async def _generate_reply(self, history: list[tuple[str, str]]) -> str:
        """Run llama.cpp off the event loop with mutual exclusion."""
        cfg = self._fusion_config()
        async with self._inference_lock:
            return await asyncio.to_thread(
                self.engine.generate,
                history,
                self.config.persona_name,
                cfg,
            )

    def _register_commands(self) -> None:
        @self.tree.command(name="say", description="Generate a reply using recent channel context.")
        @app_commands.describe(prompt="Optional extra message to reply directly to")
        async def say_cmd(interaction: discord.Interaction, prompt: str | None = None) -> None:
            await interaction.response.defer(thinking=True)
            history: list[tuple[str, str]] = []
            if interaction.channel is not None and hasattr(interaction.channel, "history"):
                history = await self._fetch_transcript(interaction.channel, self.config.history_limit)
            if prompt:
                history.append((interaction.user.display_name, prompt.strip()))
            reply = await self._generate_reply(history)
            await interaction.followup.send(reply or "...")

        @self.tree.command(name="tune", description="Adjust Markov fusion weight (alpha) and temperature live.")
        @app_commands.describe(
            alpha="Markov interpolation weight (0.0 = pure LLM, 0.35 = balanced, 0.7+ = chaotic)",
            temperature="LLM softmax temperature (0.2 to 1.5)",
        )
        async def tune_cmd(
            interaction: discord.Interaction,
            alpha: app_commands.Range[float, 0.0, 1.0] | None = None,
            temperature: app_commands.Range[float, 0.1, 2.0] | None = None,
        ) -> None:
            if alpha is not None:
                self.alpha_base = float(alpha)
            if temperature is not None:
                self.temperature = float(temperature)
            await interaction.response.send_message(
                f"Updated fusion settings: `alpha={self.alpha_base:.2f}`, `temperature={self.temperature:.2f}`",
                ephemeral=True,
            )

        @self.tree.command(name="reset", description="Ignore earlier channel messages and start fresh from now.")
        async def reset_cmd(interaction: discord.Interaction) -> None:
            if interaction.channel_id is None:
                await interaction.response.send_message(
                    "Could not determine channel ID to reset context.",
                    ephemeral=True,
                )
                return
            await interaction.response.send_message(
                "Context reset for this channel. Future replies will only use messages sent after this message.",
            )
            reset_msg = await interaction.original_response()
            self._context_cutoff_ids[interaction.channel_id] = reset_msg.id

    async def setup_hook(self) -> None:
        await self.tree.sync()

    async def on_ready(self) -> None:
        print(f"Logged in as {self.user} (alpha={self.alpha_base:.2f}, temp={self.temperature:.2f})")

    async def on_message(self, message: discord.Message) -> None:
        if message.author.bot or self.user is None:
            return

        mentioned = self.user in message.mentions
        spontaneous = (
            message.channel.id in self.config.auto_reply_channels
            and self.config.auto_reply_chance > 0.0
            and random.random() < self.config.auto_reply_chance
        )
        if not (mentioned or spontaneous):
            return

        async with message.channel.typing():
            history = await self._fetch_transcript(message.channel, self.config.history_limit)
            reply = await self._generate_reply(history)
        if reply:
            if mentioned:
                await message.reply(reply, mention_author=False)
            else:
                await message.channel.send(reply)


def main() -> None:
    load_dotenv()
    config = BotConfig.from_env()
    engine = LocalFusionEngine(
        model_path=config.model_path,
        markov_path=config.markov_path,
        n_gpu_layers=config.n_gpu_layers,
        n_ctx=config.n_ctx,
    )
    bot = MarkovLLMBot(config, engine)
    bot.run(config.discord_token)


if __name__ == "__main__":
    main()
