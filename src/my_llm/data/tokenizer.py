ALLOWED_CHARACTERS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 !\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~\n\t"

def vocab (allowed_chars):
    char_to_id = {}
    id_to_char = {}
    for pos, char in enumerate(allowed_chars):
        char_to_id[char] = pos
        id_to_char[pos] = char
    return char_to_id, id_to_char

def tokenize (str, char_to_id):
    id = 0
    out = []
    for c in str:
        out.append(char_to_id[c])
    return out