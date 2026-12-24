"""Hide secrets in text: the one set of patterns for logs and recorded tool calls.

STANDARD LIBRARY ONLY: every bridge container imports this through ``logfmt``.
Best-effort hygiene, not an authorization or secret guarantee.
"""
from __future__ import annotations

import re

MASK = "[redacted]"
#: Names ending in "key" that hold a secret. Plain ``*_key`` would also hide
#: ``session_key``, ``cache_key`` and ``idempotency_key``, which are not.
_KEY_NAME = r"(?:api|private|encryption|signing|master|access|secret|auth|bawt)[_-]?key"
_NAME = rf"(?:token|secret|password|passwd|{_KEY_NAME}|credential)"
SECRET_KEY = re.compile(rf"{_NAME}|authorization|cookie", re.I)
_TOKENS = re.compile(
    r"(?i)\bBearer\s+[^\s'\";,]+"
    r"|\b(?:sk-[a-z0-9_-]{8,}|gh[opsur]_[a-z0-9_]+|github_pat_[a-z0-9_]+|xox[baprs]-[a-z0-9_-]+)"
    # xAI, Hugging Face, Google (key, access token, client secret), AWS key id.
    r"|\b(?:xai-[a-z0-9_-]{20,}|hf_[a-z0-9]{20,}|AIza[a-z0-9_-]{30,}|ya29\.[a-z0-9_-]{20,}"
    r"|GOCSPX-[a-z0-9_-]{20,}|A(?:KI|SI)A[a-z0-9]{16}\b)"
    r"|\beyJ[a-zA-Z0-9_-]+\.[a-zA-Z0-9_-]+\.[a-zA-Z0-9_-]+"
)
_AUTH_HEADER = re.compile(
    r"(?i)(\bauthorization[ \t]*[:=][ \t]*)"
    r"(?:[a-z][\w-]*[ \t]+)?[^\s'\";,]+"
)
# A quoted value whose own quotes are escaped, as inside another quoted command.
_ESCAPED_QUOTED = r"""\\{1,3}"[^"]*"|\\{1,3}'[^']*'"""
# One whole shell word: quoted parts keep their spaces, and a quote that never
# closes takes the rest of the text.
_WORD = rf"""(?:{_ESCAPED_QUOTED}|"(?:\\.|[^"\\])*"|'[^']*'|["'].*|\\.|[^\s"'\\;|&])+"""
_SECRET_FLAG = re.compile(
    rf"""(?isx)
    (?<![\w-])(--[\w-]{{0,80}}{_NAME}[\w-]{{0,80}})
    ([ \t]+)({_WORD})
    """
)
_URL_USERINFO = re.compile(
    r"""(?i)(\b[a-z][a-z0-9+.-]{1,30}://)[^\s/@'"<>]+@"""
)
# "curl -u name:password" / "--user name:password", and sshpass's "-p password".
_USER_FLAG = re.compile(
    rf"""(?sx)
    (?P<flag>(?<![\w-])(?:-[a-zA-Z]{{0,8}}u[ \t]*|--(?:proxy-)?user(?:[ \t]+|=)))(?P<login>{_WORD})
    |(?P<sshpass>\bsshpass[ \t]+-p[ \t]*){_WORD}
    """
)
_LOGIN_NAME = re.compile(r"""\\{0,3}["']?[^:'"/\\\n]+["']?:""")
_PRIVATE_KEY = re.compile(
    r"-----BEGIN [A-Z ]{0,40}PRIVATE KEY-----.*?(?:-----END [A-Z ]{0,40}PRIVATE KEY-----|\Z)", re.S
)
_ASSIGNMENT = re.compile(
    rf"""(?ix)
    (?<![\w.-])(?P<key>["']?[\w.-]{{0,128}}(?:{_NAME}|authorization|cookie)[\w.-]{{0,128}}\\{{0,3}}["']?)
    (?P<sep>\s*(?:=|:)\s*)
    (?P<value>\[redacted\]|{_ESCAPED_QUOTED}|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|(?:\\[ ]|[^\s,;&}}\]])+)
    """
)


def _mask_login(match: re.Match) -> str:
    if match["sshpass"]:
        return match["sshpass"] + MASK
    name = _LOGIN_NAME.match(match["login"])
    return match["flag"] + name[0] + MASK if name else match[0]


#: Logs name a secret at the END of the key and carry real values, so counters
#: and states (``prompt_tokens=812``, ``token_source=broker``) stay readable.
_LOG_ASSIGNMENT = re.compile(
    rf"""(?ix)
    (?<![\w.-])(?P<key>["']?(?:[\w.-]{{0,64}}(?:token|secret|password|passwd|{_KEY_NAME})|key|authorization)\\{{0,3}}["']?)
    (?P<sep>\s*=\s*|\s*:\s*(?=\\{{0,3}}["']))
    (?P<value>{_ESCAPED_QUOTED}|"(?:\\.|[^"\\]){{6,}}"|'(?:\\.|[^'\\]){{6,}}'|[^\s&"',;]{{6,}})
    """
)


def _scrub_shapes(value: str) -> str:
    """Secrets recognisable from their form or the command around them."""
    value = _PRIVATE_KEY.sub(MASK, value)
    value = _USER_FLAG.sub(_mask_login, value)
    value = _AUTH_HEADER.sub(lambda m: m[1] + MASK, value)
    value = _SECRET_FLAG.sub(lambda m: m[1] + m[2] + MASK, value)
    return _URL_USERINFO.sub(lambda m: m[1] + MASK + "@", value)


def scrub_text(value: str) -> str:
    """For recorded commands and results: any secret-sounding name is masked."""
    value = _ASSIGNMENT.sub(lambda m: m["key"] + m["sep"] + MASK, _scrub_shapes(value))
    return _TOKENS.sub(MASK, value)


def scrub_log(value: str) -> str:
    """For log lines: the same secrets, without hiding diagnostics."""
    value = _LOG_ASSIGNMENT.sub(lambda m: m["key"] + m["sep"] + MASK, _scrub_shapes(value))
    return _TOKENS.sub(MASK, value)
