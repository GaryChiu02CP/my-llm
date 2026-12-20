import torch
import torch.nn.functional as F
from my_llm.model.bigram import Bigram
from my_llm.data.dataset import char_to_id, get_batch, validation_tokens

V = len(char_to_id)
bigram = Bigram(V)

optimizer = torch.optim.AdamW(bigram.parameters(), lr=.001)

def evaluate(model, tokens):
    model.eval()
    with torch.no_grad(): #skip tracking gradients to save memory
        x = tokens[:-1]
        y = tokens[1:]
        scores = model(x)
        loss = F.cross_entropy(scores, y)
        accuracy = (scores.argmax(dim=1) == y).float().mean()

    model.train()

    return loss.item(), accuracy.item()

def train (model, optimizer, B, steps):
    model.train()
    for i in range(steps+1):
        x, y = get_batch(True, B, 1)
        scores = model.forward(x)
        loss = F.cross_entropy(scores, y)

        optimizer.zero_grad() #clears gradients left from prev step
        loss.backward() #calculates gradients
        optimizer.step() #uses the gradients to update embedding table
        if i%(steps/10) == 0:
            predictions = scores.argmax(dim=1)
            print(f"Step: {i}, Loss: {loss}")
            val_loss, val_accuracy = evaluate(bigram, validation_tokens)
            print(f"Valid Loss: {val_loss}, Accuracy: {val_accuracy}")

train(bigram, optimizer, 64, 5000)