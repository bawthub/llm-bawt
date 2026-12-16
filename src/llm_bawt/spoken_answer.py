"""The option a short spoken or typed reply names (TASK-3251, TASK-3268).

The one matcher for answering a bot's open question form by voice: chat (a
dictated or typed "2") and a live call both send the words to
``POST /v1/chat/questions/answer-spoken``, which uses this. Only a form with a
single, single-select question qualifies. A reply names an option by its label
("Yes, ship it"), its number ("two", "option 2", "the second one") or a first
word only that option starts with ("yes"). Anything else returns None and is
sent as an ordinary message.
"""
from __future__ import annotations

import json
import re
from typing import Any

_ORDINALS = {
    "one": 1, "first": 1, "two": 2, "second": 2, "three": 3, "third": 3,
    "four": 4, "fourth": 4, "five": 5, "fifth": 5, "six": 6, "sixth": 6,
    "seven": 7, "seventh": 7, "eight": 8, "eighth": 8, "nine": 9, "ninth": 9,
    "ten": 10, "tenth": 10,
}


def _normalize(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]|_", " ", text.lower()).split())


def parse_questions(arguments: Any) -> list[dict]:
    """``[{question, header, options: [label…], multi}]`` from the tool input."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            return []
    items = arguments.get("questions") if isinstance(arguments, dict) else None
    out = []
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict) or not isinstance(item.get("question"), str) or not item["question"]:
            continue
        labels = [o["label"] for o in item.get("options") or []
                  if isinstance(o, dict) and isinstance(o.get("label"), str) and o["label"]]
        out.append({"question": item["question"], "header": item.get("header") or "",
                    "options": labels, "multi": item.get("multiSelect") is True})
    return out


def answerable_by_voice(questions: list[dict]) -> bool:
    return len(questions) == 1 and not questions[0]["multi"] and bool(questions[0]["options"])


def match_spoken_option(text: str, questions: list[dict]) -> str | None:
    if not answerable_by_voice(questions):
        return None
    options = questions[0]["options"]
    said = _normalize(text)
    # "Coffee, please." / "I'll have coffee" name the option as plainly as "coffee".
    said = re.sub(r"^(?:i ll have |i d like |i ll take |i ll go with |let s go with )", "", said)
    said = re.sub(r" (?:please|thanks|thank you)$", "", said)
    if not said:
        return None
    labels = [_normalize(label) for label in options]
    if said in labels:
        return options[labels.index(said)]
    numbered = re.sub(r"^(?:go with |pick |choose )", "", said)
    numbered = re.sub(r"^(?:option |number |the )", "", numbered)
    numbered = re.sub(r" (?:one|option|please)$", "", numbered)
    n = int(numbered) if re.fullmatch(r"[0-9]+", numbered) else _ORDINALS.get(numbered)
    if n and 1 <= n <= len(options):
        return options[n - 1]
    starts = [i for i, label in enumerate(labels) if label.split(" ")[0] == said]
    return options[starts[0]] if len(starts) == 1 else None


def question_key(questions: list[dict]) -> str:
    return questions[0]["header"] or questions[0]["question"]


__all__ = ["answerable_by_voice", "match_spoken_option", "parse_questions", "question_key"]
