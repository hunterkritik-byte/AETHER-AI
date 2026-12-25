from aether.tokenizer import BOS_TOKEN_ID, EOS_TOKEN_ID, ByteTokenizer


def test_round_trip_ascii_and_unicode() -> None:
    tokenizer = ByteTokenizer()
    text = "AETHER AI — नमस्ते"
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_special_tokens() -> None:
    tokenizer = ByteTokenizer()
    encoded = tokenizer.encode("hello", add_special_tokens=True)
    assert encoded[0] == BOS_TOKEN_ID
    assert encoded[-1] == EOS_TOKEN_ID
    assert tokenizer.decode(encoded) == "hello"
