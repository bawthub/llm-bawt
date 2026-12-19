"""TASK-3532: the proxy tells a model to stop repeating the same tool call."""
from claude_code_bridge.proxy.repeat_call_fuse import repeat_call_note
from claude_code_bridge.proxy.translate import anthropic_to_responses


def _call(i, args, name="mcp__bh__tasks_board"):
    return [
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": f"c{i}", "name": name, "input": args}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": f"c{i}", "content": "ok"},
            {"type": "text", "text": "<system-reminder>x</system-reminder>"}]},
    ]


def _turn(*calls):
    msgs = [{"role": "user", "content": "show the whole board"}]
    for i, args in enumerate(calls):
        msgs += _call(i, args)
    return msgs


def test_third_repeat_differing_only_in_numbers_gets_note():
    a = {"waiting": "RESTART", "limit": 1}
    b = {"waiting": "RESTART", "limit": 10}
    assert repeat_call_note(_turn(a, b)) is None
    note = repeat_call_note(_turn(a, b, {"waiting": "RESTART", "limit": 5}))
    assert note and "tasks_board 3 times" in note


def test_different_arguments_and_new_user_turn_do_not_count():
    assert repeat_call_note(_turn({"q": "a"}, {"q": "b"}, {"q": "c"})) is None
    msgs = _turn({"q": "a"}, {"q": "a"}) + [{"role": "user", "content": "again"}] + _call(9, {"q": "a"})
    assert repeat_call_note(msgs) is None


def test_note_reaches_the_responses_request():
    body = {"messages": _turn(*[{"waiting": "RESTART", "limit": n} for n in (1, 5, 10)])}
    payload = anthropic_to_responses(body, "gpt-test")
    last = payload["input"][-1]
    assert last["role"] == "user" and "times this turn" in last["content"][0]["text"]
