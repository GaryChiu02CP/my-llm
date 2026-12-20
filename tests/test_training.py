import torch

from my_llm.model.bigram import Bigram
from scripts import train_bigram


def test_training_updates_model_parameters(monkeypatch):
    model = Bigram(3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    before = model.lookup.weight.detach().clone()
    inputs = torch.tensor([0, 1], dtype=torch.long)
    targets = torch.tensor([1, 2], dtype=torch.long)
    monkeypatch.setattr(train_bigram, "get_batch", lambda is_training, size, length: (inputs, targets))

    train_bigram.train(model, optimizer, steps=1, B=2)

    assert not torch.equal(before, model.lookup.weight.detach())
