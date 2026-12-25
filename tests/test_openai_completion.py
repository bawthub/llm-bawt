"""One renderer turns a finished turn into the OpenAI ``chat.completion``."""

import asyncio
from types import SimpleNamespace

import pytest

from llm_bawt.service.openai_completion import openai_completion
from llm_bawt.service.schemas import ChatCompletionRequest, ChatMessage
from llm_bawt.service.turn_handle import TurnHandle
from llm_bawt.service.turn_stream_context import EMPTY_RESPONSE_ERROR
from llm_bawt.utils.provider_errors import FailedModelReply, ReplyReplaced

REQUEST = ChatCompletionRequest(messages=[ChatMessage(role="user", content="12345678")], stream=False)


def _turn(*items, text="", cancelled=False, agent=True, voice=False, **context):
    queue = asyncio.Queue()
    for item in (*items, None):
        queue.put_nowait(item)
    fields = dict(
        chunk_queue=queue, is_agent_backend=agent, full_response_holder=[text],
        cancelled_holder=[cancelled], timing_holder=[1.0, 0.0], execution=None, model_failure=None,
        terminal_error_text=None, empty_response=False, replaced=False, token_usage_holder=[None],
        llm_bawt=SimpleNamespace(bot=SimpleNamespace(voice_optimized=voice)),
    )
    return TurnHandle("alias", context=SimpleNamespace(**{**fields, **context}))


def _complete(turn):
    return asyncio.run(openai_completion(turn, REQUEST))


def test_the_saved_reply_is_returned_not_the_streamed_pieces():
    done = _complete(_turn("Hal", "f", text="Half a reply"))
    [choice] = done.choices
    assert (choice.message.content, choice.finish_reason, done.model) == ("Half a reply", "stop", "alias")
    assert (done.usage.prompt_tokens, done.usage.completion_tokens, done.usage.total_tokens) == (2, 3, 5)


def test_measured_usage_is_returned_instead_of_the_estimate():
    done = _complete(_turn(text="Half a reply", token_usage_holder=[{
        "input_tokens": 100, "cache_read_tokens": 900, "cache_creation_tokens": 0, "output_tokens": 40}]))
    assert (done.usage.prompt_tokens, done.usage.completion_tokens, done.usage.total_tokens) == (1000, 40, 1040)


@pytest.mark.parametrize("whole_turn", [
    {"turn_request_totals": {"input_tokens": 2200}},
    {"turn_input_tokens": 2200},
])
def test_a_turn_with_several_model_calls_counts_all_their_input(whole_turn):
    done = _complete(_turn(text="Done", token_usage_holder=[{
        "input_tokens": 200, "cache_read_tokens": 1000, "output_tokens": 40, **whole_turn}]))
    assert (done.usage.prompt_tokens, done.usage.total_tokens) == (2200, 2240)


def test_a_turn_that_never_started_gives_its_refusal_or_receipt():
    with pytest.raises(ValueError, match="busy"):
        _complete(TurnHandle("alias", refusal=ValueError("busy")))
    assert _complete(TurnHandle("alias", receipt={"queued": True})) == {"queued": True}


@pytest.mark.parametrize("agent, expected", [(False, "Hello"), (True, "*smiles* Hello")])
def test_only_a_chat_models_voice_reply_loses_its_emotes(agent, expected):
    done = _complete(_turn(text="*smiles* Hello", agent=agent, voice=True))
    assert done.choices[0].message.content == expected


def test_a_stopped_turn_returns_what_it_had_even_after_an_error():
    done = _complete(_turn(RuntimeError("closed"), text="partial", cancelled=True))
    assert (done.choices[0].message.content, done.choices[0].finish_reason) == ("partial", "length")


def test_a_reply_a_newer_message_stopped_keeps_its_text_or_is_an_error():
    """TASK-4140: a blank reply never looks like an answer. A plain Stop still ends blank."""
    done = _complete(_turn(text="Once upon", cancelled=True, replaced=True))
    assert (done.choices[0].message.content, done.choices[0].finish_reason) == ("Once upon", "length")
    with pytest.raises(ReplyReplaced):
        _complete(_turn(text=" ", cancelled=True, replaced=True))
    assert _complete(_turn(cancelled=True)).choices[0].message.content == ""


@pytest.mark.parametrize("items, context, message", [
    ((RuntimeError("upstream closed"),), {}, "upstream closed"),
    ((), {"terminal_error_text": "bridge lost"}, "bridge lost"),
    ((), {"empty_response": True}, EMPTY_RESPONSE_ERROR),
    ((), {"execution": SimpleNamespace(detached_exit=True)}, "restarting"),
])
def test_a_turn_without_a_reply_raises(items, context, message):
    with pytest.raises(FailedModelReply) as raised:
        _complete(_turn(*items, **context))
    assert message in str(raised.value)


def test_a_failure_before_the_model_was_asked_is_not_a_model_failure():
    failure = RuntimeError("history write failed: access_denied")
    with pytest.raises(RuntimeError) as raised:
        _complete(_turn(failure, timing_holder=[0.0, 0.0]))
    assert raised.value is failure  # the route answers with its generic error text


def test_waiting_reads_past_a_failure_to_the_recorded_end():
    failure = RuntimeError("closed")
    turn = _turn("text", failure, {"event": "tool_result"})
    assert asyncio.run(turn.wait()) is failure
    assert turn.context.chunk_queue.empty()
