"""Confidence-gated linear probability interpolation for llama-cpp-python."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import numpy.typing as npt

from .config import FusionConfig
from .markov import MarkovModel


def build_chat_prompt(
    history: Sequence[tuple[str, str]],
    persona_name: str,
) -> str:
    """Format recent Discord channel messages into a raw transcript prompt for a base LLM."""
    lines = [f"{author}: {content}" for author, content in history if content.strip()]
    lines.append(f"{persona_name}:")
    return "\n".join(lines)


class MarkovLogitsProcessor:
    """llama-cpp-python LogitsProcessor that blends LLM and Markov token distributions.

    Implements sparse linear probability interpolation:
        p_llm = softmax(scores / T_llm)
        p_mix = (1 - alpha_eff) * p_llm + alpha_eff * p_markov
        scores_out = log(p_mix + eps)
    """

    def __init__(
        self,
        markov: MarkovModel,
        prompt_token_len: int,
        config: FusionConfig | None = None,
    ) -> None:
        self.markov = markov
        self.prompt_token_len = prompt_token_len
        self.config = config or FusionConfig()

    def __call__(
        self,
        input_ids: npt.NDArray[np.intc],
        scores: npt.NDArray[np.single],
    ) -> npt.NDArray[np.single]:
        """Modify next-token logits in place using only tokens generated after the prompt."""
        if self.config.alpha_base <= 0.0:
            return scores

        # Extract only the tokens generated for the current bot turn
        generated = input_ids[self.prompt_token_len :].tolist() if len(input_ids) > self.prompt_token_len else []
        lookup = self.markov.lookup(generated)
        alpha_eff = self.markov.effective_alpha(self.config.alpha_base, lookup)
        if alpha_eff <= 0.0 or lookup.token_ids.size == 0:
            return scores

        # Numerically stable softmax over LLM logits with llm_temperature
        temp = max(1e-5, float(self.config.llm_temperature))
        scaled = scores.astype(np.float32, copy=False) / temp
        shifted = scaled - np.max(scaled)
        exp_scores = np.exp(shifted)
        probs = exp_scores / np.sum(exp_scores)

        # Sparse linear interpolation: scale full vector once, then add only Markov candidates
        probs *= np.float32(1.0 - alpha_eff)
        valid_mask = lookup.token_ids < probs.shape[0]
        cand_ids = lookup.token_ids[valid_mask]
        cand_probs = lookup.probs[valid_mask]
        probs[cand_ids] += np.float32(alpha_eff) * cand_probs

        # Return log-probabilities so llama.cpp's downstream sampler (min_p, top_p) works cleanly
        np.add(probs, np.float32(self.config.eps), out=probs)
        np.log(probs, out=probs)
        return probs


class LocalFusionEngine:
    """High-level wrapper pairing a local llama.cpp GGUF model with a MarkovModel."""

    def __init__(
        self,
        model_path: str,
        markov_path: str,
        n_gpu_layers: int = -1,
        n_ctx: int = 2048,
        verbose: bool = False,
    ) -> None:
        from llama_cpp import Llama

        self.llm = Llama(
            model_path=model_path,
            n_gpu_layers=n_gpu_layers,
            n_ctx=n_ctx,
            verbose=verbose,
        )
        self.markov = MarkovModel.load(markov_path)
        self.markov.verify_tokenizer(self.llm)

    def generate(
        self,
        history: Sequence[tuple[str, str]],
        persona_name: str,
        fusion_config: FusionConfig | None = None,
    ) -> str:
        """Generate a single Discord reply using Markov-fused LLM decoding."""
        from llama_cpp import LogitsProcessorList

        cfg = fusion_config or FusionConfig()
        prompt = build_chat_prompt(history, persona_name)
        prompt_tokens = self.llm.tokenize(prompt.encode("utf-8"), add_bos=True)

        processor = MarkovLogitsProcessor(
            markov=self.markov,
            prompt_token_len=len(prompt_tokens),
            config=cfg,
        )
        output = self.llm(
            prompt,
            max_tokens=cfg.max_tokens,
            temperature=cfg.sampler_temperature,
            min_p=cfg.min_p,
            repeat_penalty=cfg.repeat_penalty,
            stop=list(cfg.stop_sequences),
            logits_processor=LogitsProcessorList([processor]),
        )
        text = output["choices"][0]["text"]
        return text.strip()
