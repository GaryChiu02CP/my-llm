import pytest

from my_llm.data.tokenizer import ALLOWED_CHARACTERS, tokenize, vocab


def test_allowed_characters_are_unique():
    assert len(ALLOWED_CHARACTERS) == len(set(ALLOWED_CHARACTERS))


def test_vocab_contains_every_allowed_character():
    char_to_id, id_to_char = vocab(ALLOWED_CHARACTERS)

    assert len(char_to_id) == len(ALLOWED_CHARACTERS)
    assert len(id_to_char) == len(ALLOWED_CHARACTERS)

    for position, character in enumerate(ALLOWED_CHARACTERS):
        assert char_to_id[character] == position
        assert id_to_char[position] == character


def test_tokenizes_every_allowed_character_in_order():
    char_to_id, _ = vocab(ALLOWED_CHARACTERS)

    encoded = tokenize(ALLOWED_CHARACTERS, char_to_id)

    assert encoded == list(range(len(ALLOWED_CHARACTERS)))


def test_reverse_mapping_decodes_every_token_id():
    _, id_to_char = vocab(ALLOWED_CHARACTERS)

    decoded = "".join(id_to_char[position] for position in range(len(ALLOWED_CHARACTERS)))

    assert decoded == ALLOWED_CHARACTERS


def test_repeated_characters_keep_their_ids():
    char_to_id, _ = vocab(ALLOWED_CHARACTERS)
    sample = "aA0 !~aA0 !~"

    encoded = tokenize(sample, char_to_id)

    assert encoded[:6] == encoded[6:]


def test_tokenize_rejects_unsupported_character():
    char_to_id, _ = vocab(ALLOWED_CHARACTERS)

    with pytest.raises(KeyError):
        tokenize("hello\n", char_to_id)
