import torch

def generate(model, start_token, max_new_tokens):
    model.eval()
    current = torch.tensor([start_token], dtype=torch.long)
    out = [start_token]
    with torch.inference_mode():
        for i in range(max_new_tokens):
            scores = model(current)
            probabilities = torch.softmax(scores, dim=-1)
            choice = torch.multinomial(probabilities, num_samples=1)
            result = choice.squeeze(-1)
            current = result
            out.append(result.item())
    return out
