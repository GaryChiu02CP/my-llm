import torch

from my_llm.inference.generate import generate
from my_llm.model.bigram import Bigram


def test_zero_new_tokens_keeps_only_the_start():
    assert generate(Bigram(3), 2, 0) == [2]


def test_generation_follows_previous_token_without_changing_weights():
    model = Bigram(3)
    # Only one next token is possible per row: 0 -> 1 -> 2 -> 0.
    with torch.no_grad():
        model.lookup.weight.fill_(-torch.inf)
        model.lookup.weight[[0, 1, 2], [1, 2, 0]] = 0
    before = model.lookup.weight.detach().clone()

    result = generate(model, 1, 4)

    assert all(type(token) is int for token in result)
    assert result == [1, 2, 0, 1, 2]
    torch.testing.assert_close(model.lookup.weight, before)
