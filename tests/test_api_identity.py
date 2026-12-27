from api.server import _is_creator_question


def test_creator_question_recognizes_common_wordings() -> None:
    prompts = [
        "Who made you?",
        "who created AETHER?",
        "Who is your creator?",
        "Who developed you",
    ]
    assert all(_is_creator_question(prompt) for prompt in prompts)


def test_creator_question_does_not_match_unrelated_prompts() -> None:
    prompts = [
        "Hello, who are you?",
        "Explain Python.",
        "Who made Python?",
    ]
    assert not any(_is_creator_question(prompt) for prompt in prompts)
