import torch
import torch.nn as nn
from ..data.dataset import char_to_id, id_to_char

class Bigram(torch.nn.Module):
    def __init__(self, V):
        super().__init__()
        self.lookup = nn.Embedding(V, V)

    def forward (self, batch):
        scores = self.lookup(batch)

        return scores