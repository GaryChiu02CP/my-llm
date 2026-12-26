ALLOWED_CHARACTERS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 !\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~\n\t—"

def build_vocab (allowed_chars):
    char_to_id = {}
    id_to_char = {}
    
    for pos, char in enumerate(allowed_chars):
        char_to_id[char] = pos
        id_to_char[pos] = char

    unknown_token = "<unk>"
    unknown_id = len(char_to_id)

    char_to_id[unknown_token] = unknown_id
    id_to_char[unknown_id] = unknown_token

    return char_to_id, id_to_char

def encode (string, char_to_id):
    out = []
    for c in string:
        if c in char_to_id:
            out.append(char_to_id[c])
        else:
            out.append(char_to_id["<unk>"])
    return out

def decode(token_ids, id_to_char):
    letters = [id_to_char[token] for token in token_ids]
    word = "".join(letters)
    return word