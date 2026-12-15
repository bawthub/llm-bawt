from llm_bawt.speech_vocabulary import MAX_MODEL_WORDS, MAX_TERMS, build_vocabulary


def test_setting_then_bots_then_model_words_deduplicated() -> None:
    words = build_vocabulary(
        "Widget Hub, gizmo;\n  Living  Room ,",
        ["Alpha", "Beta", "widget hub"],
        ["acme-opus-5-5@acme-oauth", "acme-fable@x", "gpt-6.2"],
    )
    assert words == [
        "Widget Hub", "gizmo", "Living Room", "Alpha", "Beta", "Acme", "Opus", "Fable",
    ]


def test_empty_inputs() -> None:
    assert build_vocabulary(None, [], []) == []
    assert build_vocabulary("", ["", "  "], ["x-1"]) == []


def test_bounded() -> None:
    models = [f"model{chr(97 + i % 26)}{chr(97 + i // 26)}-v" for i in range(200)]
    assert sum(1 for w in build_vocabulary(None, [], models) if w.startswith("Model")) == MAX_MODEL_WORDS
    many = ",".join(f"term{i}" for i in range(300))
    assert len(build_vocabulary(many, ["Bot"], [])) == MAX_TERMS
    assert build_vocabulary("x" * 41, [], []) == []
