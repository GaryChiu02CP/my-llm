import torch

from my_llm.model.bigram import Bigram


def test_bigram_returns_one_score_per_possible_next_token():
    model = Bigram(5)
    inputs = torch.tensor([0, 2, 4], dtype=torch.long)

    scores = model(inputs)

    assert scores.shape == (3, 5)
    torch.testing.assert_close(scores[1], model.lookup.weight[2])
