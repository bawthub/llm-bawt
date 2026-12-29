"""The browsers behind the ``web_browse`` tool (TASK-4657).

Two of them, with the same steps and the same answer:

- :class:`HiddenBrowser`: a private page in the Playwright service, one per bot
  and user. It keeps its page between steps and closes when it is idle.
- :class:`SignedInBrowser`: the user's own browser on this computer, when someone
  set one up. It is whatever answers on ``browsers/<user>.sock`` in the config
  folder: one JSON request line in, one JSON answer line out, per step. The
  request is the :func:`step's <HiddenBrowser.step>` ``ask`` plus ``bot`` and
  ``task``; the program behind the socket decides who may use the screen and when.

An answer has ``title``, ``url`` (when known), ``text`` (when the step read the
page), ``fields``, ``picture`` (bytes), ``note``. :class:`BrowseError` carries a
message for the bot.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

DEFAULT_PLAYWRIGHT_MCP_URL = "http://playwright-mcp:8931/mcp"
SOCKETS = Path.home() / ".config" / "llm-bawt" / "browsers"
IDLE_SECONDS = 300.0
#: One step. The signed-in browser may first wait for its screen, or for the user.
HIDDEN_STEP_SECONDS = 60.0
SIGNED_IN_STEP_SECONDS = 110.0
MAX_ANSWER_BYTES = 32 * 1024 * 1024

_HUMAN_CHECK_TITLE = re.compile(
    r"^just a moment|attention required|robot check|are you (a )?(human|robot)|security (check|verification)|captcha", re.I)
_HUMAN_CHECK_TEXT = re.compile(
    r"verify(ing)? (that )?you('| a)re (a )?human|not a robot|unusual traffic from your|press (and|&) hold|"
    r"complete the (captcha|security check)|enter the characters you see", re.I)

# The step, run inside the Playwright service. It always uses the newest tab, so a
# link that opens one is simply followed.
_STEP = r"""async (first) => {
  const ask = %s;
  const newest = () => first.context().pages().at(-1) || first;
  let page = newest();
  const settle = async () => {
    await page.waitForTimeout(300);
    page = newest();
    await page.waitForLoadState('domcontentloaded', { timeout: 15000 }).catch(() => {});
    await page.waitForLoadState('networkidle', { timeout: 2500 }).catch(() => {});
  };
  const seen = async (found) => {
    const many = Math.min(await found.count(), 15);
    for (let i = 0; i < many; i++) if (await found.nth(i).isVisible()) return found.nth(i);
  };
  const find = async (words, typing) => {
    const roles = typing ? ['textbox', 'searchbox', 'combobox'] : ['button', 'link', 'menuitem', 'tab', 'checkbox', 'radio', 'option'];
    for (const exact of [true, false]) {
      for (const role of roles) {
        const hit = await seen(page.getByRole(role, { name: words, exact }));
        if (hit) return hit;
      }
      for (const by of typing ? ['getByLabel', 'getByPlaceholder'] : ['getByText', 'getByLabel', 'getByTitle']) {
        const hit = await seen(page[by](words, { exact }));
        if (hit) return hit;
      }
    }
    return null;
  };
  const wait = { timeout: 6000 };
  let missing = false;
  if (ask.action === 'open') {
    await page.setViewportSize({ width: 1280, height: 720 });
    const go = () => page.goto(ask.url, { waitUntil: 'domcontentloaded', timeout: 30000 });
    // An address that failed is still showing its error page when the next one is asked for.
    const answer = await go().catch(async (error) => {
      if (!/interrupted by another navigation/.test(error.message)) throw error;
      await page.waitForTimeout(500);
      return go();
    });
    ask.status = answer ? answer.status() : null;
  } else if (ask.action === 'click') {
    if (ask.target) {
      const hit = await find(ask.target, false);
      if (hit) await hit.click(wait); else missing = true;
    } else await page.mouse.click(ask.x, ask.y);
  } else if (ask.action === 'type') {
    if (ask.target) {
      const hit = await find(ask.target, true);
      if (hit) await hit.fill(ask.text, wait); else missing = true;
    } else {
      if (ask.x != null) await page.mouse.click(ask.x, ask.y);
      await page.keyboard.type(ask.text);
    }
    if (ask.enter && !missing) await page.keyboard.press('Enter');
  } else if (ask.action === 'key') await page.keyboard.press(ask.text);
  else if (ask.action === 'scroll') {
    await page.mouse.move(640, 360);
    await page.mouse.wheel(0, Math.round(ask.amount * 620));
  } else if (ask.action === 'back') await page.goBack({ waitUntil: 'domcontentloaded', timeout: 15000 });
  if (!['read', 'look'].includes(ask.action)) await settle();
  const facts = await page.evaluate(() => {
    const main = document.querySelector('main, [role=main]');
    const body = document.body ? document.body.innerText : '';
    const text = main && main.innerText.length > 500 ? main.innerText : body;
    const fields = [...document.querySelectorAll('input, textarea, select, [role=textbox], [contenteditable=true]')]
      .filter((el) => el.checkVisibility && el.checkVisibility() && !['hidden', 'submit', 'button', 'checkbox', 'radio'].includes(el.type))
      .map((el) => (el.getAttribute('aria-label') || (el.labels && el.labels[0] && el.labels[0].innerText) || el.placeholder || el.title || '').trim().slice(0, 60))
      .filter(Boolean);
    return { text: text.slice(0, 400000), fields: [...new Set(fields)].slice(0, 10) };
  });
  const shot = await page.screenshot({ type: 'jpeg', quality: 70, timeout: 10000 });
  return { url: page.url(), title: await page.title(), ...facts, missing, status: ask.status, picture: shot.toString('base64') };
}"""


# One look at a page the user has in hand, after doing what they did on it since the last
# one, in their order. x and y are shares of the page's width and height.
# It throws what it saw: the service answers at once when the code throws, but waits half a
# second and for the page's own requests when it returns, and a drag can't wait for that.
_LIVE = r"""async (first) => {
  const ask = %s;
  const page = first.context().pages().at(-1) || first;
  const now = page.viewportSize();
  if (!now || now.width !== ask.width || now.height !== ask.height) await page.setViewportSize({ width: ask.width, height: ask.height });
  // A drag goes on at the pace of the user's hand: what arrives late is done later, never faster.
  let played = ask.played;
  const inTime = async (did) => {
    const due = did.type === 'down' || !played ? 0 : played.due + Math.max(0, did.t - played.t);
    const wait = Math.min(20000, due - Date.now()); // only a wrong clock asks for more
    // An event nobody waits for: the service has no setTimeout, and waitForTimeout is 30 ms late.
    if (wait > 0) await page.waitForEvent('close', { timeout: wait }).catch(() => {});
    // The page hears of moves once a frame, so being a frame late changes nothing for it.
    const late = Date.now() - due;
    played = { t: did.t, due: late >= 0 && late <= 17 ? due : Date.now() };
  };
  const moves = [];
  const play = async () => {
    for (const did of ask.events) {
      const at = [did.x * ask.width, did.y * ask.height];
      if (did.t !== undefined) await inTime(did);
      if (did.type === 'move') {
        // The browser says a move is done only at its next frame, too late for the one after it.
        moves.push(page.mouse.move(...at).catch(() => {}));
        continue;
      }
      await Promise.all(moves.splice(0));
      if (did.type === 'text') await page.keyboard.type(did.text);
      else if (did.type === 'key') await page.keyboard.press(did.key);
      else {
        await page.mouse.move(...at);
        if (did.type === 'down') await page.mouse.down();
        else if (did.type === 'up') await page.mouse.up();
        else if (did.type === 'wheel') await page.mouse.wheel(0, Math.round(did.dy * ask.height));
      }
    }
  };
  const look = async () => {
    // Where its check is: a known service's frame, or a box or slider of the page's own.
    const frames = [];
    for (const frame of page.mainFrame().childFrames()) {
      if (!/captcha|challenges\.cloudflare|arkoselabs|geetest|datadome|\/challenge/i.test(frame.url())) continue;
      const holder = await frame.frameElement().catch(() => null);
      if (!holder) continue;
      const box = await holder.isVisible().catch(() => false) && await holder.boundingBox().catch(() => null);
      if (box) frames.push(box);
      await holder.dispose().catch(() => {}); // a page is looked at thousands of times
    }
    const { text, own } = await page.evaluate(() => {
      const text = (document.body ? document.body.innerText : '').slice(0, 2000);
      const own = [];
      for (const el of document.querySelectorAll('#px-captcha, input[type=checkbox], [role=checkbox], input[type=range], [role=slider]')) {
        const labels = [...(el.labels || [])];
        const words = [el.getAttribute('aria-label'), ...labels.map((label) => label.innerText), (el.parentElement?.innerText || '').slice(0, 200)].join(' ');
        const slider = el.matches('input[type=range], [role=slider]');
        if (!el.checkVisibility?.() || !(el.id === 'px-captcha' || (slider ? text.length < 1500 : /human|robot/i.test(words)))) continue;
        for (const part of [el, ...labels]) {
          const { x, y, width, height } = part.getBoundingClientRect();
          own.push({ x, y, width, height });
        }
      }
      return { text, own };
    });
    const shot = await page.screenshot({ type: 'jpeg', quality: 70, timeout: 10000 });
    return { url: page.url(), title: await page.title(), text, picture: shot.toString('base64'), boxes: frames.length ? frames : own };
  };
  let seen;
  // In the middle of a drag, looking first would hold up the user's hand; the next look shows the rest.
  if (ask.events.length && ask.events.every((did) => did.type === 'move')) [seen] = await Promise.all([look(), play()]);
  else {
    await play();
    seen = await look();
  }
  throw new Error('SEEN ' + JSON.stringify({ ...seen, played }));
}"""
PAGE_SIZE = {"width": 1280, "height": 720}
#: While the user has the page: readable on a phone without zooming.
HANDED_SIZE = {"width": 480, "height": 800}
#: The part of it that is shown in the chat, around the check: about a phone's width.
CHECK_SIZE = {"width": 340, "height": 180}


class BrowseError(Exception):
    """A step that was not done. The message is for the bot."""


def tidy(text: str) -> str:
    """Page text without the blank lines and padding that cost tokens."""
    return "\n".join(line for line in (" ".join(raw.split()) for raw in text.splitlines()) if line)


def human_check(title: str, text: str | None) -> bool:
    """Whether the page is a check for a human. A long page that mentions one isn't."""
    return bool(_HUMAN_CHECK_TITLE.search(title or "")
                or text is not None and len(text) < 1500 and _HUMAN_CHECK_TEXT.search(text))


def check_spot(boxes: list[dict[str, float]]) -> dict[str, float] | None:
    """The part of the handed page to show for a check in ``boxes``, in shares of the page, with its ``shape``
    (width over height). None when no check was found, or it needs more room than that."""
    across, down = HANDED_SIZE["width"], HANDED_SIZE["height"]
    seen = []
    for box in boxes:
        left, top = max(box["x"], 0), max(box["y"], 0)
        right, bottom = min(box["x"] + box["width"], across), min(box["y"] + box["height"], down)
        if right > left and bottom > top and (right - left) * (bottom - top) * 2 > box["width"] * box["height"]:
            seen.append((left, top, right, bottom))
    if not seen:
        return None
    left, top = min(box[0] for box in seen), min(box[1] for box in seen)
    right, bottom = max(box[2] for box in seen), max(box[3] for box in seen)
    width, height = CHECK_SIZE["width"], CHECK_SIZE["height"]
    if right - left > width or bottom - top > height:
        return None
    x = min(max((left + right - width) / 2, 0), across - width)
    y = min(max((top + bottom - height) / 2, 0), down - height)
    return {"x": round(x / across, 4), "y": round(y / down, 4), "width": round(width / across, 4),
            "height": round(height / down, 4), "shape": round(width / height, 4)}


def _result(raw: str) -> dict[str, Any]:
    """The value a ``browser_run_code_unsafe`` answer holds, before the code it echoes."""
    start = raw.find("{", raw.find("### Result"))
    if start < 0:
        raise ValueError("no result")
    return json.JSONDecoder().raw_decode(raw[start:])[0]


def _problem(raw: str) -> str:
    """The first line of a Playwright error, without its call log."""
    line = next((line for line in raw.splitlines() if line.strip() and not line.startswith("#")), "")
    return re.sub(r"^(Error: )?(page|locator|mouse|keyboard)\.\w+: ", "", line.strip())[:200] or "unknown error"


class HiddenBrowser:
    """One private page. All of its connection lives in one task, as MCP sessions need."""

    def __init__(self, url: str | None = None):
        self._url = url or os.getenv("CLAUDE_CODE_PLAYWRIGHT_MCP_URL") or DEFAULT_PLAYWRIGHT_MCP_URL
        self._steps: asyncio.Queue = asyncio.Queue()
        self._task = asyncio.create_task(self._serve())
        self._last: tuple[str, str] | None = None
        self._played: dict[str, float] | None = None  # when the user last moved, and when that reached the page

    @property
    def closed(self) -> bool:
        return self._task.done()

    async def _serve(self) -> None:
        from mcp import ClientSession
        from mcp.client.streamable_http import streamable_http_client

        async with streamable_http_client(self._url) as streams, ClientSession(streams[0], streams[1]) as session:
            await session.initialize()
            while True:
                try:
                    code, answer = await asyncio.wait_for(self._steps.get(), IDLE_SECONDS)
                except TimeoutError:
                    return
                if code is None:
                    return
                try:
                    result = await session.call_tool("browser_run_code_unsafe", {"code": code},
                                                     read_timeout_seconds=HIDDEN_STEP_SECONDS)
                except Exception as error:
                    if not answer.done():
                        answer.set_exception(error)
                    return  # the page may be gone, so the next step starts a new one
                if not answer.done():
                    answer.set_result(result)

    async def _answer(self, code: str) -> tuple[str, bool]:
        """What the service says to ``code``, and whether the code threw."""
        answer = asyncio.get_running_loop().create_future()
        self._steps.put_nowait((code, answer))
        await asyncio.wait({answer, self._task}, timeout=HIDDEN_STEP_SECONDS + 10, return_when=asyncio.FIRST_COMPLETED)
        if not answer.done() or answer.exception():
            error = answer.exception() if answer.done() else (
                self._task.exception() if self._task.done() and not self._task.cancelled() else None)
            log.warning("browse: the Playwright service failed: %r", error)
            self._task.cancel()
            raise BrowseError("The browser didn't answer, and its page is closed. Open the page again; "
                              "if that fails too, tell the user the browser service isn't running.")
        return "\n".join(getattr(block, "text", "") for block in answer.result().content), bool(answer.result().is_error)

    async def _run(self, code: str) -> str:
        raw, threw = await self._answer(code)
        if threw:
            raise BrowseError(f"That didn't work: {_problem(raw)}")
        return raw

    async def value(self, code: str) -> dict[str, Any]:
        """The object ``code``, a Playwright function of the page, returns. ValueError without one."""
        return _result(await self._run(code))

    async def step(self, ask: dict[str, Any]) -> dict[str, Any]:
        try:
            found = await self.value(_STEP % json.dumps(ask))
        except ValueError:
            raise BrowseError("The browser's answer made no sense. Try again.") from None
        if found.pop("missing", False):
            boxes = f" Its boxes: {', '.join(found['fields'])}." if ask["action"] == "type" and found["fields"] else ""
            raise BrowseError(f"The page doesn't show {ask['target']!r}.{boxes} Use look, then x and y.")
        text, last = tidy(found["text"]), self._last
        self._last = (found["url"], text)
        out = {"title": found["title"], "url": found["url"], "picture": base64.b64decode(found["picture"])}
        if (found.get("status") or 200) >= 400:
            out["note"] = f"The site answered HTTP {found['status']}."
        if ask["action"] in ("open", "read") or last is None or last[0] != found["url"]:
            return out | {"text": text, "fields": found["fields"]}
        if ask["action"] in ("look", "scroll"):
            return out
        had = set(last[1].splitlines())
        new = "\n".join(line for line in text.splitlines() if line not in had)
        return out | ({"new_text": new} if new else {"note": "The page's text didn't change."})

    async def hand_over(self) -> dict[str, Any]:
        """The page, sized for the user, who answers its check through :meth:`live`."""
        return await self.live([])

    async def live(self, events: list[dict[str, Any]]) -> dict[str, Any]:
        """Do what the user did, then look. An error never says what they typed."""
        raw, _threw = await self._answer(_LIVE % json.dumps(HANDED_SIZE | {"events": events, "played": self._played}))
        try:
            found = json.JSONDecoder().raw_decode(raw.partition("SEEN ")[2])[0]
        except ValueError:
            raise BrowseError("The page couldn't be shown.") from None
        self._played = found["played"]
        return {"title": found["title"], "url": found["url"], "text": tidy(found["text"]),
                "picture": base64.b64decode(found["picture"]), "check": check_spot(found["boxes"])}

    async def take_back(self, keep: bool) -> None:
        if not keep:
            return await self.close()
        self._last = None  # the bot knows nothing of the page it gets back
        await self._run("async (first) => { for (const page of first.context().pages()) "
                        f"await page.setViewportSize({json.dumps(PAGE_SIZE)}); }}")

    async def close(self) -> None:
        if not self._task.done():
            self._steps.put_nowait((None, None))
            await asyncio.wait({self._task}, timeout=5)
            self._task.cancel()
        if self._task.done() and not self._task.cancelled():
            self._task.exception()  # seen, so it isn't logged as lost


class SignedInBrowser:
    """The user's own browser, through the socket named after them."""

    closed = False

    def __init__(self, bot_id: str, user_id: str, task: str | None = None):
        self._who = {"bot": bot_id, "task": task or "chat"}
        name = user_id if re.fullmatch(r"[\w@.+-]{1,80}", user_id) and not user_id.startswith(".") else None
        self._socket = SOCKETS / f"{name}.sock" if name else None
        self._url: str | None = None  # the last page the bot opened
        self._line: tuple[asyncio.StreamReader, asyncio.StreamWriter] | None = None  # while the user has the page

    async def step(self, ask: dict[str, Any]) -> dict[str, Any]:
        reader, writer = await self._connect()
        try:
            answer = await self._ask(reader, writer, ask)
        finally:
            writer.close()
        if ask["action"] == "open":
            self._url = ask["url"]
        return answer

    async def _connect(self) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        if self._socket is None or not self._socket.is_socket():
            raise BrowseError("The user's own browser isn't connected here. Leave out signed_in for public pages, "
                              "or tell them this needs their signed-in browser.")
        try:
            return await asyncio.open_unix_connection(str(self._socket), limit=MAX_ANSWER_BYTES)
        except OSError as error:
            log.warning("browse: the signed-in browser failed: %r", error)
            raise BrowseError("The user's browser didn't answer.") from None

    async def _ask(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, ask: dict[str, Any]) -> dict[str, Any]:
        try:
            async with asyncio.timeout(SIGNED_IN_STEP_SECONDS):
                writer.write(json.dumps(self._who | ask).encode() + b"\n")
                await writer.drain()
                answer = json.loads(await reader.readline())
        except (OSError, TimeoutError, ValueError) as error:
            log.warning("browse: the signed-in browser failed: %s", type(error).__name__)
            writer.close()  # a late answer must not pass for the next one
            raise BrowseError("The user's browser didn't answer. Look before you repeat the step.") from None
        if answer.get("error"):
            raise BrowseError(answer["error"])
        out = {k: answer[k] for k in ("title", "url", "note", "touched") if answer.get(k) is not None}
        if answer.get("text") is not None:
            out["text"] = tidy(answer["text"])
        if answer.get("picture"):
            out["picture"] = base64.b64decode(answer["picture"])
        return out

    async def hand_over(self) -> dict[str, Any]:
        """Leave the page to the user. The connection stays open until :meth:`take_back`; losing it closes the page."""
        self._line = await self._connect()
        try:
            page = await self._ask(*self._line, {"action": "handoff"})
        except BrowseError:
            self._hang_up()
            raise
        return page | self._address()

    def _address(self) -> dict[str, Any]:
        """The same on every look, since the desktop can't tell where the page went."""
        return {"url": self._url}

    async def live(self, events: list[dict[str, Any]]) -> dict[str, Any]:
        if self._line is None:
            raise BrowseError("The page is gone.")
        return await self._ask(*self._line, {"events": events}) | self._address()

    async def take_back(self, keep: bool) -> None:
        if self._line is None:
            return
        try:
            await self._ask(*self._line, {"end": "keep" if keep else "close"})
        finally:
            self._hang_up()

    def _hang_up(self) -> None:
        self._line[1].close()
        self._line = None

    async def close(self) -> None:
        try:
            await self.step({"action": "done"})
        except BrowseError:
            pass  # its own idle limit frees the screen
