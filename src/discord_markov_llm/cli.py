"""Command-line interface for building the Markov DB and testing fusion locally."""

from __future__ import annotations

import argparse
import sys

from .config import CleaningConfig, FusionConfig, MarkovConfig
from .fusion import LocalFusionEngine
from .markov import MarkovModel
from .parser import load_discord_messages


def _parse_id_set(raw: str | None) -> frozenset[str]:
    if not raw:
        return frozenset()
    return frozenset(part.strip() for part in raw.split(",") if part.strip())


def _cmd_build(args: argparse.Namespace) -> int:
    from llama_cpp import Llama

    clean_cfg = CleaningConfig(
        include_dms=args.include_dms,
        allowed_guild_ids=_parse_id_set(args.guild_ids),
        allowed_channel_ids=_parse_id_set(args.channel_ids),
    )
    print(f"Loading Discord messages from {args.zip} ...")
    messages = load_discord_messages(args.zip, clean_cfg)
    if not messages:
        print("No messages matched your filters. Check --include-dms or guild/channel IDs.", file=sys.stderr)
        return 1
    print(f"Loaded {len(messages):,} cleaned messages.")

    print(f"Loading tokenizer from {args.model} ...")
    llm = Llama(model_path=args.model, vocab_only=True, verbose=False)

    markov_cfg = MarkovConfig(
        max_order=args.max_order,
        backoff_lambda=args.backoff_lambda,
        confidence_saturation=args.confidence_sat,
        min_context_count=args.min_count,
    )
    model = MarkovModel.build((m.content for m in messages), llm, markov_cfg)
    model.save(args.out)
    print(
        f"Saved Markov DB to {args.out} "
        f"({model.message_count:,} messages, {model.token_count:,} tokens, {len(model.table):,} contexts)."
    )
    return 0


def _cmd_chat(args: argparse.Namespace) -> int:
    engine = LocalFusionEngine(
        model_path=args.model,
        markov_path=args.markov,
        n_gpu_layers=args.n_gpu_layers,
        n_ctx=args.n_ctx,
    )
    cfg = FusionConfig(alpha_base=args.alpha, llm_temperature=args.temperature, max_tokens=args.max_tokens)
    history: list[tuple[str, str]] = []
    print(f"Interactive test REPL (persona={args.persona}, alpha={cfg.alpha_base}, temp={cfg.llm_temperature})")
    print("Type a message as 'Friend', or ':q' to quit.\n")

    while True:
        try:
            user_msg = input("Friend: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_msg or user_msg == ":q":
            break
        history.append(("Friend", user_msg))
        reply = engine.generate(history[-10:], persona_name=args.persona, fusion_config=cfg)
        print(f"{args.persona}: {reply}")
        history.append((args.persona, reply))
    return 0


def _cmd_sweep(args: argparse.Namespace) -> int:
    engine = LocalFusionEngine(
        model_path=args.model,
        markov_path=args.markov,
        n_gpu_layers=args.n_gpu_layers,
        n_ctx=args.n_ctx,
    )
    alphas = [float(a.strip()) for a in args.alphas.split(",") if a.strip()]
    history = [("Friend", args.prompt)]
    for alpha in alphas:
        cfg = FusionConfig(alpha_base=alpha, llm_temperature=args.temperature, max_tokens=args.max_tokens)
        print(f"\n=== alpha={alpha:.2f} ===")
        for i in range(args.samples):
            reply = engine.generate(history, persona_name=args.persona, fusion_config=cfg)
            print(f"  [{i + 1}] {args.persona}: {reply}")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dml", description="Discord Markov-LLM build & test CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="Parse Discord Data Package and build token-aligned Markov DB")
    p_build.add_argument("--zip", required=True, help="Path to Discord Data Package ZIP or extracted folder")
    p_build.add_argument("--model", required=True, help="Path to GGUF model (used for exact tokenization)")
    p_build.add_argument("--out", default="./data/markov_db.pkl", help="Output .pkl path")
    p_build.add_argument("--include-dms", action="store_true", help="Include DMs and group DMs")
    p_build.add_argument("--guild-ids", default=None, help="Comma-separated allowlist of guild IDs")
    p_build.add_argument("--channel-ids", default=None, help="Comma-separated allowlist of channel IDs")
    p_build.add_argument("--max-order", type=int, default=3, help="Max Markov context length (default: 3)")
    p_build.add_argument("--backoff-lambda", type=float, default=0.4, help="Stupid Backoff lambda (default: 0.4)")
    p_build.add_argument("--confidence-sat", type=int, default=5, help="Context count saturation (default: 5)")
    p_build.add_argument("--min-count", type=int, default=1, help="Min context count to retain")
    p_build.set_defaults(func=_cmd_build)

    for name, fn, help_text in [
        ("chat", _cmd_chat, "Interactive local chat REPL"),
        ("sweep", _cmd_sweep, "Compare multiple alpha values side by side"),
    ]:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--model", required=True, help="Path to GGUF model")
        p.add_argument("--markov", required=True, help="Path to built markov_db.pkl")
        p.add_argument("--persona", default="John", help="Speaker name in transcript prompt")
        p.add_argument("--temperature", type=float, default=0.80, help="LLM softmax temperature")
        p.add_argument("--max-tokens", type=int, default=48, help="Max generated tokens")
        p.add_argument("--n-gpu-layers", type=int, default=-1, help="GPU offload layers (-1 = all)")
        p.add_argument("--n-ctx", type=int, default=2048, help="Context window size")
        if name == "chat":
            p.add_argument("--alpha", type=float, default=0.35, help="Base Markov interpolation weight")
        else:
            p.add_argument("--prompt", required=True, help="Sample incoming message to reply to")
            p.add_argument("--alphas", default="0.0,0.2,0.35,0.6", help="Comma-separated alpha values")
            p.add_argument("--samples", type=int, default=3, help="Samples per alpha value")
        p.set_defaults(func=fn)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
