"""How the ranked searches match a query (pure rendering, no DB)."""
from __future__ import annotations

import re

import pytest

from llm_bawt.retrieval.query import STOP_WORDS
from llm_bawt.retrieval.ranked import MAX_RANKED_WORDS, match_any


def words(query):
    matched = match_any(query)
    return matched[2].get("words") if matched else None


def test_words_are_any_stem_without_common_words():
    assert words("what did we decide about the stop button") == "decide | stop | button"


def test_common_words_are_searched_only_when_nothing_else_is_asked():
    assert "what" in STOP_WORDS
    assert words("what about that they said") == "what | about | that"
    assert words("what about TASK-1281") is None


def test_an_exact_token_is_not_taken_apart():
    condition, _rank, params = match_any("TASK-1281 messages_search_all")
    assert condition == "(m.content ~* :exact_0 OR m.content ILIKE :exact_1)"
    assert params == {"exact_0": r"TASK\-1281(?!\d)", "exact_1": r"%messages\_search\_all%"}


@pytest.mark.parametrize(("query", "expected"), [("PR #12", "12"), ("42", "42"), ("fix v2", "v2 | fix")])
def test_short_numbers_match_as_words(query, expected):
    assert words(query) == expected


@pytest.mark.parametrize("query", ["", "   ", "a I", "1 - ? ...", "a 7"])
def test_nothing_searchable_matches_nothing(query):
    assert match_any(query) is None


def test_long_queries_are_bounded_not_refused():
    many = " ".join(f"word{chr(97 + n // 26)}{chr(97 + n % 26)}x" for n in range(200))
    assert len(words(many).split(" | ")) == MAX_RANKED_WORDS


def test_exact_hits_outrank_word_relevance():
    _condition, rank, _params = match_any("TASK-1281 broke")
    assert rank == ("((m.content ~* :exact_0)::int"
                    " + ts_rank(m.content_tsv, to_tsquery('english', :words)))")


def test_user_text_reaches_sql_only_as_bound_parameters():
    condition, rank, params = match_any("x'); DROP TABLE messages; -- TASK-1 \"a'b\" 54386cc")
    literal = r"m\.content (?:~\*|ILIKE) :exact_\d"
    by_word = r"m\.content_tsv @@ to_tsquery\('english', :words\)"
    assert re.fullmatch(rf"\({literal}(?: OR {literal})* OR {by_word}\)", condition)
    assert "DROP" not in rank
    assert params["words"] == "drop | table | messages"
