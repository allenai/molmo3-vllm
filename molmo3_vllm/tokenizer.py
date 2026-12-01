# SPDX-License-Identifier: Apache-2.0
"""Add Molmo3's extended grounding tokens to the tokenizer vLLM loads for a molmo3-hf checkpoint.

molmo3-hf checkpoints ship a tokenizer without them, since transformers never sees them as text.
vLLM needs them in the prompt (input points) and in the `grounding_tokens` output, right after
the model's `vocab_size` rows, which is where `Molmo3VllmConfig.extended_token_layout` puts them.
"""
import json
from functools import lru_cache


@lru_cache(maxsize=16)
def _molmo3_vocab_size(path) -> int | None:
    """The checkpoint's `vocab_size` if it is a molmo3 model, else None."""
    from transformers.utils import cached_file
    try:
        config_file = cached_file(str(path), "config.json", _raise_exceptions_for_missing_entries=False)
    except Exception:
        return None
    if config_file is None:
        return None
    with open(config_file) as f:
        config = json.load(f)
    if config.get("model_type") != "molmo3":
        return None
    from molmo3_vllm.config import Molmo3VllmConfig
    return Molmo3VllmConfig(**config).vocab_size


def prepare_tokenizer(tokenizer, path):
    """Add the extended tokens (and molmo3-hf's chat template if there is none) for a molmo3
    checkpoint; other tokenizers are returned untouched."""
    vocab_size = _molmo3_vocab_size(path)
    if vocab_size is None:
        return tokenizer
    from molmo3_vllm.hf.processing_molmo3 import CHAT_TEMPLATE, add_extended_tokens
    add_extended_tokens(tokenizer, vocab_size)
    if tokenizer.chat_template is None:
        tokenizer.chat_template = CHAT_TEMPLATE
    return tokenizer


class _AutoTokenizer:
    """Stands in for `AutoTokenizer` inside `vllm.tokenizers.hf`."""

    def __init__(self, auto):
        self._auto = auto

    def from_pretrained(self, path, *args, **kwargs):
        return prepare_tokenizer(self._auto.from_pretrained(path, *args, **kwargs), path)

    def __getattr__(self, name):
        return getattr(self._auto, name)


def install() -> None:
    """Route vLLM's HF tokenizer loading through `prepare_tokenizer`; idempotent."""
    import vllm.tokenizers.hf as hf
    if not isinstance(hf.AutoTokenizer, _AutoTokenizer):
        hf.AutoTokenizer = _AutoTokenizer(hf.AutoTokenizer)
