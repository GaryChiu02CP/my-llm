from my_llm.data.tokenizer import ALLOWED_CHARACTERS, build_vocab, decode, encode


def test_allowed_characters_are_unique():
    assert len(ALLOWED_CHARACTERS) == len(set(ALLOWED_CHARACTERS))


def test_vocab_contains_every_allowed_character():
    char_to_id, id_to_char = build_vocab(ALLOWED_CHARACTERS)

    assert len(char_to_id) == len(ALLOWED_CHARACTERS) + 1
    assert len(id_to_char) == len(ALLOWED_CHARACTERS) + 1

    for position, character in enumerate(ALLOWED_CHARACTERS):
        assert char_to_id[character] == position
        assert id_to_char[position] == character

    unknown_id = len(ALLOWED_CHARACTERS)
    assert char_to_id["<unk>"] == unknown_id
    assert id_to_char[unknown_id] == "<unk>"


def test_tokenizes_every_allowed_character_in_order():
    char_to_id, _ = build_vocab(ALLOWED_CHARACTERS)

    encoded = encode(ALLOWED_CHARACTERS, char_to_id)

    assert encoded == list(range(len(ALLOWED_CHARACTERS)))


def test_reverse_mapping_decodes_every_token_id():
    _, id_to_char = build_vocab(ALLOWED_CHARACTERS)

    decoded = "".join(id_to_char[position] for position in range(len(ALLOWED_CHARACTERS)))

    assert decoded == ALLOWED_CHARACTERS


def test_repeated_characters_keep_their_ids():
    char_to_id, _ = build_vocab(ALLOWED_CHARACTERS)
    sample = "aA0 !~aA0 !~"

    encoded = encode(sample, char_to_id)

    assert encoded[:6] == encoded[6:]


def test_tokenize_replaces_unsupported_character_with_unknown_token():
    char_to_id, _ = build_vocab(ALLOWED_CHARACTERS)

    encoded = encode("hello🙂", char_to_id)

    assert encoded[-1] == char_to_id["<unk>"]


def test_decode_round_trip_preserves_every_character_and_repeats():
    char_to_id, id_to_char = build_vocab(ALLOWED_CHARACTERS)
    text = "hello\n\t" + ALLOWED_CHARACTERS
    assert decode(encode(text, char_to_id), id_to_char) == text


def test_decode_empty_sequence():
    _, id_to_char = build_vocab(ALLOWED_CHARACTERS)
    assert decode([], id_to_char) == ""


def test_decode_preserves_unknown_token_in_context():
    char_to_id, id_to_char = build_vocab(ALLOWED_CHARACTERS)
    assert decode(encode("a🙂b", char_to_id), id_to_char) == "a<unk>b"
