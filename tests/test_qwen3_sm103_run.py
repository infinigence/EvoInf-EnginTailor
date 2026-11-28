"""The standalone SM103 CLI accepts both registered tokenizer return shapes."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from enginetailor.models.qwen3.sm103_bf16_b1.run import _prompt_ids


def test_chat_prompt_accepts_flat_ids_and_batch_encoding_mapping() -> None:
    class Tokenizer:
        def __init__(self, result):
            self.result = result
            self.calls = []

        def apply_chat_template(self, messages, **kwargs):
            self.calls.append((messages, kwargs))
            return self.result

    for result in ([151644, 872, 198], {"input_ids": [151644, 872, 198]}):
        tokenizer = Tokenizer(result)
        assert _prompt_ids(tokenizer, "hello", plain=False) == [151644, 872, 198]
        assert tokenizer.calls == [
            ([{"role": "user", "content": "hello"}],
             {"add_generation_prompt": True, "tokenize": True})
        ]


def test_plain_prompt_keeps_encode_path() -> None:
    class Tokenizer:
        def encode(self, prompt):
            assert prompt == "hello"
            return [1, 2, 3]

    assert _prompt_ids(Tokenizer(), "hello", plain=True) == [1, 2, 3]


@pytest.mark.parametrize("result", ["1,2", {"attention_mask": [1]}, [[1, 2]], [True], [-1], []])
def test_malformed_prompt_ids_fail_before_model_execution(result) -> None:
    tokenizer = SimpleNamespace(
        apply_chat_template=lambda *_args, **_kwargs: result
    )
    with pytest.raises(TypeError, match="flat sequence of token IDs"):
        _prompt_ids(tokenizer, "hello", plain=False)
