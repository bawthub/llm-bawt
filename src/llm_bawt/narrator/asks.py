"""What the user wants to know that the bot's own steps answer, so Narrator can say it
while the bot is in a step and hasn't taken their words yet (TASK-4747, TASK-4873)."""
from __future__ import annotations

import re

DOING, THERE, FAILED = "doing", "there", "failed"
MAX_SAID = 120  # longer is more than one of these

_END = r"(\s+(so far|yet|already|just now|now|there|up to now))*\s*[?.!]*$"
_FAILED = re.compile(
    r"\b(did|has|have|is|are|was|were)\b[^.?!]*\b(any(thing|\s+of\s+(it|them|that)|\s+steps?)?|something)\s+"
    rf"(else\s+)?(been\s+)?(fail(ed|ing|ures?)?|go(ne|ing)?\s+wrong|errors?){_END}"
    rf"|\bwhat('s|’s| has)?\s+(failed|went\s+wrong|gone\s+wrong){_END}"
    rf"|^\W*(any|were\s+there\s+any)\s+(errors|failures){_END}", re.IGNORECASE)
_THERE = re.compile(
    r"\b(you|anyone|anybody|somebody|someone)\s+(still\s+)?(there|here|with me)\b|\bstill\s+(there|here|with me)\b"
    r"|\bcan\s+(you|anyone|anybody)\s+(still\s+)?hear\s+me\b"
    r"|^\W*((wow|um+|uh+|hey|oh|ok|okay|so|well|hello|hallo)\W+)*hello\W*$", re.IGNORECASE)
_DOING = re.compile(
    r"\bwhat('s|’s| is| are|'re|’re)?\s+(you|it|that|happening|going on|taking)\b"
    r"|\bhow('s|’s| is| are|'re|’re)?\s+(it|that|things|you|we|far|long|much\s+longer)\b"
    r"|\bwhere\s+(are|were)\s+(you|we)\b|\b(are\s+)?you\s+(still|done|finished|stuck)\b"
    r"|\bstill\s+(working|going|on it)\b|\b(any\s+)?(progress|update|status)\b", re.IGNORECASE)


def asks(said: str) -> str:
    """One of the above, or nothing."""
    said = said.strip()
    if not 0 < len(said) <= MAX_SAID:
        return ""
    return next((what for what, words in ((FAILED, _FAILED), (THERE, _THERE), (DOING, _DOING)) if words.search(said)), "")
