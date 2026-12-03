# discord-markov-llm

A local Discord bot that blends a **token-aligned 4-gram Markov chain** built from your Discord Data Package with next-token logits from a small local LLM (`llama-cpp-python`).

## How it works

1. **Parse & filter** your Discord Data Package ZIP (`messages/c<id>/messages.json` + `channel.json`), excluding DMs/group DMs by default.
2. **Tokenize** every cleaned message with the exact GGUF model tokenizer (`add_bos=False`), wrapping each message with a synthetic start marker and `\n` stop token.
3. **Index** 1-grams through 4-grams (context length $k \in \{1, 2, 3\}$) into a compact lookup table with Stupid Backoff ($\lambda = 0.4$).
4. **Fuse at decode time** inside a `llama-cpp-python` `LogitsProcessor` using confidence-gated linear probability interpolation:
   - $p_{\text{llm}} = \text{softmax}(z / T_{\text{llm}})$
   - $\alpha_{\text{eff}} = \alpha_{\text{base}} \cdot 0.4^{(3 - k)} \cdot \min(1.0,\ c(h) / 5)$
   - $p_{\text{mix}}(t) = (1 - \alpha_{\text{eff}})\,p_{\text{llm}}(t) + \alpha_{\text{eff}}\,p_{\text{markov}}(t)$

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

For CUDA acceleration with `llama-cpp-python`, follow the backend build instructions in the [llama-cpp-python README](https://github.com/abetlen/llama-cpp-python).

## Usage

### 1. Build the token-aligned Markov database

Request your data via Discord **User Settings → Data & Privacy → Request Data** (select **Messages**). Once you have `package.zip` and a GGUF model (e.g. `Qwen3-1.7B-Base-Q8_0.gguf`):

```bash
dml build \
  --zip ./package.zip \
  --model ./models/Qwen3-1.7B-Base-Q8_0.gguf \
  --out ./data/markov_db.pkl
```

Optional flags:
- `--include-dms` — include DM / group DM folders (excluded by default for privacy)
- `--guild-ids 12345,67890` — restrict indexing to specific server IDs
- `--channel-ids 11111,22222` — restrict indexing to specific channel IDs
- `--max-order 3` — maximum Markov context length (default `3` = 4-gram)

### 2. Test locally & sweep `alpha`

Interactive REPL:

```bash
dml chat --model ./models/Qwen3-1.7B-Base-Q8_0.gguf --markov ./data/markov_db.pkl --alpha 0.35
```

Side-by-side alpha sweep on a sample transcript:

```bash
dml sweep \
  --model ./models/Qwen3-1.7B-Base-Q8_0.gguf \
  --markov ./data/markov_db.pkl \
  --prompt "Alex: anyone down for aram" \
  --alphas 0.0,0.2,0.35,0.6
```

### 3. Run the Discord bot

1. Copy `.env.example` to `.env` and fill in `DISCORD_TOKEN`, `MODEL_PATH`, and `MARKOV_PATH`.
2. In the Discord Developer Portal, enable **Message Content Intent** under **Bot → Privileged Gateway Intents**.
3. Start the bot:

```bash
dml-bot
```

Bot controls:
- Mention `@YourBot` in any channel it can read to reply using the last 10 messages as context.
- `/say [prompt]` — generate a reply on demand.
- `/tune [alpha] [temperature]` — adjust Markov weight and sampling temperature live.
- `/reset` — ignore earlier messages in the current channel so future replies start with fresh context.

## Running tests

```bash
pytest -v
```
