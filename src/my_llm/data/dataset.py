from pathlib import Path
import torch
from .tokenizer import ALLOWED_CHARACTERS, build_vocab, encode

corpus_path = Path("data/raw/corpus.txt")
text = corpus_path.read_text(encoding="utf-8")

char_to_id, id_to_char = build_vocab(ALLOWED_CHARACTERS)
token_ids = encode(text, char_to_id)

tokens = torch.tensor(token_ids, dtype=torch.long)
split_index = int(.9 * len(tokens))

train_tokens = tokens[:split_index]
validation_tokens = tokens[split_index:]

def get_batch (is_training, B, T): #type, batch size, sequence length
    if is_training: # true: training, false: validation
        tokens = train_tokens
    else:
        tokens = validation_tokens

    max = len(tokens)-T
    starts = torch.randint(0, max, (B,)) #selects B sequences from range 0-max
    #shape = extend(starts) would extend if not in a bigram model
    next_pos = starts + 1

    x = tokens[starts]
    y = tokens[next_pos]
    return x, y
