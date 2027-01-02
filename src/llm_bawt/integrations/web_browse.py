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
import time
import uuid
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

DEFAULT_PLAYWRIGHT_MCP_URL = "http://playwright-mcp:8931/mcp"
SOCKETS = Path.home() / ".config" / "llm-bawt" / "browsers"
IDLE_SECONDS = 300.0
#: One step. The signed-in browser may first wait for its screen, or for the user.
HIDDEN_STEP_SECONDS = 60.0
SIGNED_IN_STEP_SECONDS = 110.0
SWITCH_SECONDS = 4.0  # BawtHub's server waits 5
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
  // A pop-up message stops the page until it is answered, which takes a bot longer than the time limits here.
  const held = first.context()[Symbol.for('web-browse')], { run } = held;
  const answered = () => page.evaluate(() => 0).catch(() => {});
  const settle = async () => {
    if (run.asked) await answered();
    page = newest();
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
  const act = async () => {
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
  };
  let cut = false;
  await act().catch((error) => {
    if (!run.asked) throw error;
    cut = true;
  });
  if (!['read', 'look'].includes(ask.action)) await settle();
  const see = async () => {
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
    return { url: page.url(), title: await page.title(), ...facts, missing, cut, status: ask.status, cancelled: held.cancelled.splice(0), picture: shot.toString('base64') };
  };
  return see().catch(async (error) => {
    if (!run.asked) throw error;
    await answered();
    return see();
  });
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
  // The browser pushes its frames here as it draws them: a screenshot takes longer than a frame of a drag lasts.
  const key = Symbol.for('handed-feed');
  const feed = page[key] ||= { count: 0, frame: null, played: null, playing: Promise.resolve(), moved: Promise.resolve(), failed: null, line: page.context().newCDPSession(page) };
  if (!feed.on) {
    feed.on = true;
    feed.line.then(async (line) => {
      line.on('Page.screencastFrame', ({ data, sessionId }) => {
        feed.count += 1;
        feed.frame = data;
        feed.at = Date.now();
        line.send('Page.screencastFrameAck', { sessionId }).catch(() => {});
      });
      line.on('Input.dragIntercepted', ({ data }) => {
        feed.drag = data;
        feed.moved = Promise.all([feed.moved, line.send('Input.dispatchDragEvent', { type: 'dragEnter', ...feed.spot, data }).catch(failed)]);
      });
      await line.send('Page.startScreencast', { format: 'jpeg', quality: 70 });
    }).catch(() => { feed.off = true; });
  }
  // A drag goes on at the pace of the user's hand: what arrives late is done later, never faster.
  const inTime = async (did) => {
    const { played } = feed; // when they last moved, and when that reached the page
    const due = did.type === 'down' || !played ? 0 : played.due + Math.max(0, did.t - played.t);
    const wait = Math.min(20000, due - Date.now()); // only a wrong clock asks for more
    // An event nobody waits for: the service has no setTimeout, and waitForTimeout is 30 ms late.
    if (wait > 0) await page.waitForEvent('close', { timeout: wait }).catch(() => {});
    // The page hears of moves once a frame, so being a frame late changes nothing for it.
    const late = Date.now() - due;
    feed.played = { t: did.t, due: late >= 0 && late <= 17 ? due : Date.now() };
  };
  const failed = (error) => { feed.failed ||= error; };
  // Said to the browser itself: page.mouse asks about a drag around every move, which goes wrong when moves overlap.
  const mouse = async (type, [x, y]) => {
    const line = await feed.line;
    feed.spot = { x, y };
    const { drag } = feed; // a piece the page lets be picked up: the browser hands it over, and it is dropped here
    if (drag && type !== 'mousePressed') {
      await line.send('Input.dispatchDragEvent', { type: type === 'mouseMoved' ? 'dragOver' : 'drop', x, y, data: drag });
      return;
    }
    await line.send('Input.dispatchMouseEvent', { type, x, y, button: feed.held || type !== 'mouseMoved' ? 'left' : 'none',
      buttons: type === 'mousePressed' || feed.held && type === 'mouseMoved' ? 1 : 0, clickCount: type === 'mouseMoved' ? 0 : 1 });
  };
  const act = async (did) => {
    const at = [did.x * ask.width, did.y * ask.height];
    if (did.t !== undefined) await inTime(did);
    if (did.type === 'move') {
      // The browser says a move is done only at its next frame, too late for the one after it.
      feed.moved = Promise.all([feed.moved, mouse('mouseMoved', at).catch(failed)]);
      return;
    }
    await feed.moved;
    if (did.type === 'up') {
      await mouse('mouseMoved', at).catch(failed);
      try { await mouse('mouseReleased', at); } finally {
        feed.held = false;
        feed.drag = null;
        await (await feed.line).send('Input.setInterceptDrags', { enabled: false }).catch(() => {});
        await feed.moved; // a piece may have been picked up only now
      }
    } else if (feed.failed) return;
    else if (did.type === 'text') await page.keyboard.type(did.text);
    else if (did.type === 'key') await page.keyboard.press(did.key);
    else if (did.type === 'down') {
      await mouse('mouseMoved', at);
      await (await feed.line).send('Input.setInterceptDrags', { enabled: true });
      feed.held = true;
      await mouse('mousePressed', at);
    } else if (did.type === 'wheel') {
      await page.mouse.move(...at);
      await page.mouse.wheel(0, Math.round(did.dy * ask.height));
    }
  };
  const play = async () => {
    // After a failure only a release is still done, until the failure is told: typing could land elsewhere.
    for (const did of ask.events) if (!feed.failed || did.type === 'up') await act(did).catch(failed);
  };
  const read = async () => {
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
    return { url: page.url(), title: await page.title(), text, boxes: frames.length ? frames : own };
  };
  feed.playing = feed.playing.then(play);
  // Moves are done in their own time, and the next looks show them: waiting would hold up the user's hand.
  if (!ask.events.every((did) => did.type === 'move')) await feed.playing;
  if (feed.failed) {
    const error = feed.failed;
    feed.failed = null;
    throw error;
  }
  let facts = null;
  if (ask.read && !ask.in_hand) facts = await read();
  else if (ask.read) feed.reading ||= read().then((found) => { feed.facts = found; }).catch(() => {}).finally(() => { feed.reading = null; });
  if (!facts && feed.facts) facts = feed.facts; // read since the last look
  feed.facts = null;
  let picture = null; // the last one still stands
  if (ask.in_hand && feed.frame && !feed.off) {
    // Its frames stop when nothing changes, and once in a while when something does: a screenshot, on the side, tells.
    if (Date.now() - feed.at > 250) {
      const { count } = feed;
      feed.still ||= page.screenshot({ type: 'jpeg', quality: 70, timeout: 10000 }).then((shot) => {
        if (feed.count === count) Object.assign(feed, { count: count + 1, frame: shot.toString('base64') });
        feed.at = Date.now();
      }).catch(() => {}).finally(() => { feed.still = null; });
    }
    if (feed.count !== ask.frame) picture = feed.frame;
  } else picture = (await page.screenshot({ type: 'jpeg', quality: 70, timeout: 10000 })).toString('base64');
  throw new Error('SEEN ' + JSON.stringify({ facts, picture, frame: feed.count }));
}"""

# The service is shared, and it fails a call for any error nobody caught in the whole process, even
# another bot's, while the code it was given goes on. So the code's own errors come back as an answer,
# and after any other error _DONE waits for the same run instead of doing it again.
#
# A pop-up message ends the call with a "Modal state" while the run goes on. That only works in the service's
# own tab: one in another tab can stop the service too, so it is cancelled here and the bot is told. The
# newest tab is made the service's own as soon as there is one: "tab" asks for that before anything is answered.
_HELD = r"""const context = page.context();
  const held = context[Symbol.for('web-browse')] ||= (() => {
    const held = { cancelled: [], stale: 0 };
    context.on('dialog', (dialog) => {
      if (held.run) held.run.asked = true;
      if (dialog.page() === held.page) return;
      held.cancelled.push(dialog.message());
      held.stale += 1; // the service still thinks it is open
      dialog.dismiss().catch(() => {});
    });
    return held;
  })();
  held.page = page;
  // The service asks every tab its title before it says anything, and a tab can't tell while a window it opened has a pop-up.
  for (const tab of context.pages()) if (tab === page) delete tab.title; else tab.title = async () => '';
  const other = () => {
    const tabs = context.pages();
    if (tabs.at(-1) === page) return null;
    const { stale } = held;
    held.stale = 0;
    return { tab: tabs.length - 1, stale };
  };"""
_DO = r"""async (page) => {
  """ + _HELD + r"""
  const elsewhere = other();
  if (elsewhere) return elsewhere;
  const run = held.run = { id: %s, asked: false };
  run.done = (%s)(page).then((value) => ({ value }), (error) => ({ error: String(error && error.message || error) }));
  const done = await run.done;
  return other() || done;
}"""
_DONE = r"""async (page) => {
  """ + _HELD + r"""
  const { run } = held;
  const done = run && run.id === %s ? await run.done : { unknown: true };
  return other() || done;
}"""
#: How often to ask for a run's answer when others' errors keep getting in the way.
ASK_AGAIN = 5
UNSURE = "The browser lost track of that step, so it may have been done. Look before you repeat it."

# How the service names what a page has open. A message may have lines of its own.
_POPUP = re.compile(r'^### Modal state\n- \[(?:"(\w+)" dialog with message "(.*)"|(File chooser))\]: can be handled', re.M | re.S)
_REFUSED = "does not handle the modal state"
#: Pop-ups one step may go through without the bot, and tabs it may change to.
MAX_POPUPS = 20
POPUP_CHARS = 1000
HOW_TO_ANSWER = {
    "confirm": "The page is asking this and waits. Answer with click, target OK or Cancel.",
    "prompt": "The page is asking this and waits. Answer with type and your text, or click, target Cancel.",
    "beforeunload": "The page asks before it is left. Answer with click, target OK to leave it or Cancel to stay.",
}
JUST_CLOSE = "The page shows this message and waits. Close it with click, target OK."

PAGE_SIZE = {"width": 1280, "height": 720}
#: While the user has the page: readable on a phone without zooming.
HANDED_SIZE = {"width": 480, "height": 800}
#: The page is in the user's hand this long after they last did something: its pictures are the browser's own frames ...
IN_HAND = 1.0
#: ... and what it says is read only this often, on the side.
READ_EVERY = 0.25
#: The part of it that is shown in the chat, around the check: about a phone's width.
CHECK_SIZE = {"width": 340, "height": 180}


class BrowseError(Exception):
    """A step that was not done. The message is for the bot."""


class PopUp(BrowseError):
    """The page opened a pop-up message, which the bot has to answer. ``started``: the step was already under way."""

    def __init__(self, kind: str, said: str, started: bool):
        super().__init__(f"The page opened a pop-up message: {said[:POPUP_CHARS]}")
        self.kind, self.said, self.started = kind, said, started

    def shown(self) -> dict[str, Any]:
        note = HOW_TO_ANSWER.get(self.kind, JUST_CLOSE)
        return {"popup": self.said[:POPUP_CHARS] or "Leave this page?",
                "note": note if self.started else f"It was open before your step, which was not done. {note}"}

    def answer(self, ask: dict[str, Any]) -> dict[str, Any] | None:
        """What the step ``ask`` answers it with, or None when it is no answer."""
        button = (ask.get("target") or "").strip().lower() if ask["action"] == "click" else None
        if button == "cancel" or button == "ok" and self.kind != "prompt":
            return {"accept": button == "ok"}
        if ask["action"] == "type" and self.kind == "prompt":
            return {"accept": True, "promptText": ask["text"]}
        return None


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

    _popup: PopUp | None = None  # the bot was told of it; only then does its next step answer it
    _under_way: tuple[str, dict[str, Any]] | None = None  # the last step's run, and what it was asked
    _no_file = False  # the page asked for a file during this step

    def __init__(self, url: str | None = None):
        self._url = url or os.getenv("CLAUDE_CODE_PLAYWRIGHT_MCP_URL") or DEFAULT_PLAYWRIGHT_MCP_URL
        self._steps: asyncio.Queue = asyncio.Queue()
        self._task = asyncio.create_task(self._serve())
        self._last: tuple[str, str] | None = None
        self._seen: dict[str, Any] = {}  # the last look at a page the user has in hand
        self._frame = 0  # the browser's own count of the frames it has pushed
        self._read_at = self._used_at = float("-inf")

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
                    tool, arguments, answer = await asyncio.wait_for(self._steps.get(), IDLE_SECONDS)
                except TimeoutError:
                    return
                if tool is None:
                    return
                try:
                    result = await session.call_tool(tool, arguments, read_timeout_seconds=HIDDEN_STEP_SECONDS)
                except Exception as error:
                    if not answer.done():
                        answer.set_exception(error)
                    return  # the page may be gone, so the next step starts a new one
                if not answer.done():
                    answer.set_result(result)

    async def _answer(self, code: str) -> tuple[str, bool]:
        """What the service says to ``code``, and whether the code threw."""
        return await self._tool("browser_run_code_unsafe", {"code": code})

    async def _tool(self, tool: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        answer = asyncio.get_running_loop().create_future()
        self._steps.put_nowait((tool, arguments, answer))
        await asyncio.wait({answer, self._task}, timeout=HIDDEN_STEP_SECONDS + 10, return_when=asyncio.FIRST_COMPLETED)
        if not answer.done() or answer.exception():
            error = answer.exception() if answer.done() else (
                self._task.exception() if self._task.done() and not self._task.cancelled() else None)
            log.warning("browse: the Playwright service failed: %r", error)
            self._task.cancel()
            raise BrowseError("The browser didn't answer, and its page is closed. Open the page again; "
                              "if that fails too, tell the user the browser service isn't running.")
        return "\n".join(getattr(block, "text", "") for block in answer.result().content), bool(answer.result().is_error)

    async def value(self, code: str) -> Any:
        """What ``code``, a Playwright function of the page, returns. It runs once. ValueError without an answer.
        Pop-up messages are closed on the way, never with a yes."""
        run = json.dumps(uuid.uuid4().hex)
        return await self._outcome(run, code, await self._answer(_DO % (run, code)))

    async def _cleared(self, run: str, tool: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        """What the service says to ``run`` after ``tool`` took away what was in its way, or what is in its way now."""
        said = await self._tool(tool, arguments)
        return said if _POPUP.search(said[0]) else await self._answer(_DONE % run)

    async def _outcome(self, run: str, code: str, said: tuple[str, bool], *, tell: bool = False,
                       answered: bool = False) -> Any:
        """What ``run`` comes to, after the service ``said`` something. With ``tell``, a pop-up message is raised
        for the bot. ``code`` is started if the run turns out never to have been, once the way is clear:
        ``answered`` when a pop-up has just been closed."""
        (raw, threw), first = said, said[0]
        started, cleared = answered or _REFUSED not in raw, answered
        others = popups = stale = 0
        while True:
            popup = _POPUP.search(raw)
            if popup:
                popups += 1
                if popups > MAX_POPUPS:
                    raise BrowseError("The page keeps opening pop-up messages. Use another page.")
                cleared = True
                if popup[3]:
                    self._no_file = True
                    raw, threw = await self._cleared(run, "browser_file_upload", {})
                elif tell and not stale:
                    raise PopUp(popup[1], popup[2], started)
                else:
                    stale = max(stale - 1, 0)
                    raw, threw = await self._cleared(run, "browser_handle_dialog", {"accept": False})
                continue
            if threw:
                others += 1
                if others > ASK_AGAIN:
                    raise BrowseError(f"{UNSURE} ({_problem(first)})")
                raw, threw = await self._answer(_DONE % run)
                continue
            done = _result(raw)
            if "tab" in done:
                cleared, stale = True, done["stale"]
                raw, threw = await self._cleared(run, "browser_tabs", {"action": "select", "index": done["tab"]})
            elif not done.get("unknown"):
                break
            elif cleared:
                cleared = False
                raw, threw = await self._answer(_DO % (run, code))
                first, started = raw, _REFUSED not in raw
            else:  # it never started
                raise BrowseError(f"That didn't work: {_problem(first)}")
        if "error" in done:
            raise BrowseError(f"That didn't work: {_problem(done['error'])}")
        return done.get("value")

    async def step(self, ask: dict[str, Any]) -> dict[str, Any]:
        popup, self._popup, answered = self._popup, None, False
        if popup:
            answer = popup.answer(ask)
            if answer is None:
                self._popup = PopUp(popup.kind, popup.said, False)
                return self._popup.shown()
            run, ask = self._under_way
            said, answered = await self._cleared(run, "browser_handle_dialog", answer), True
            # A step the pop-up came before was not done, and what it was for may be gone: only look.
            code = _STEP % json.dumps({"action": "settle"})
        else:
            run, code, self._no_file = json.dumps(uuid.uuid4().hex), _STEP % json.dumps(ask), False
            self._under_way = run, ask
            said = await self._answer(_DO % (run, code))
        try:
            found = await self._outcome(run, code, said, tell=True, answered=answered)
        except PopUp as opened:
            self._popup = opened
            return opened.shown()
        except ValueError:
            raise BrowseError(UNSURE) from None
        out = self._told(ask, found)
        others = " ".join(json.dumps(message[:200], ensure_ascii=False) for message in found.get("cancelled") or ())
        notes = [out.get("note"), others and f"Another window showed a pop-up message, which was cancelled: {others}.",
                 found.get("cut") and "The pop-up interrupted your step: look whether all of it was done.",
                 self._no_file and "The page asked for a file. You can't give it one here, so that was cancelled."]
        return out | ({"note": " ".join(filter(None, notes))} if any(notes) else {})

    def _told(self, ask: dict[str, Any], found: dict[str, Any]) -> dict[str, Any]:
        """What the bot is told of the page a step ``found``."""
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
        if self._popup:
            raise BrowseError("Answer the page's pop-up message first.")
        return await self.live([])

    async def live(self, events: list[dict[str, Any]]) -> dict[str, Any]:
        """Do what the user did, then look. An error never says what they typed."""
        now = time.monotonic()
        if events:
            self._used_at = now
        in_hand = now - self._used_at < IN_HAND and bool(self._seen)
        read = not in_hand or now - self._read_at >= READ_EVERY
        raw, _threw = await self._answer(_LIVE % json.dumps(HANDED_SIZE | {
            "events": events, "in_hand": in_hand, "read": read, "frame": self._frame}))
        if _POPUP.search(raw):  # the user has no way to answer it, so it is closed, and never with a yes
            await self.value("async () => ({})")
            return await self.live([])
        try:
            found = json.JSONDecoder().raw_decode(raw.partition("SEEN ")[2])[0]
        except ValueError:
            raise BrowseError("The page couldn't be shown.") from None
        self._frame = found["frame"]
        if facts := found["facts"]:
            self._read_at = now
            self._seen |= {"title": facts["title"], "url": facts["url"], "text": tidy(facts["text"]),
                           "check": check_spot(facts["boxes"])}
        if found["picture"]:
            self._seen["picture"] = base64.b64decode(found["picture"])
        return dict(self._seen)

    async def take_back(self, keep: bool) -> None:
        if not keep:
            return await self.close()
        self._last, self._seen = None, {}  # the bot knows nothing of the page it gets back
        # What failed since the last look is told once the page is tidied, without quoting what was typed.
        await self.value("async (first) => { let failed = false; for (const page of first.context().pages()) { "
                         "const key = Symbol.for('handed-feed'), feed = page[key]; delete page[key]; "
                         "if (feed) { await feed.playing; await feed.moved; failed ||= !!feed.failed; await feed.line.then((line) => line.detach()).catch(() => {}); } "
                         f"await page.setViewportSize({json.dumps(PAGE_SIZE)}); }} "
                         "if (failed) throw new Error('The last thing the user did never reached the page.'); }")

    async def close(self) -> None:
        if not self._task.done():
            self._steps.put_nowait((None, None, None))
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

    @property
    def connected(self) -> bool:
        return self._socket is not None and self._socket.is_socket()

    async def switch(self, on: bool | None = None) -> bool:
        """Whether bots may use it, after turning that ``on`` or off. Only for the user's own request."""
        reader, writer = await self._connect()
        try:
            answer = await self._ask(reader, writer, {"action": "switch"} | ({} if on is None else {"on": on}), SWITCH_SECONDS)
        finally:
            writer.close()
        if not isinstance(answer.get("on"), bool):
            raise BrowseError("The user's browser didn't say whether bots may use it.")
        return answer["on"]

    async def _connect(self) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        if not self.connected:
            raise BrowseError("The user's own browser isn't connected here. Leave out signed_in for public pages, "
                              "or tell them this needs their signed-in browser.")
        try:
            return await asyncio.open_unix_connection(str(self._socket), limit=MAX_ANSWER_BYTES)
        except OSError as error:
            log.warning("browse: the signed-in browser failed: %r", error)
            raise BrowseError("The user's browser didn't answer.") from None

    async def _ask(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, ask: dict[str, Any],
                   seconds: float = SIGNED_IN_STEP_SECONDS) -> dict[str, Any]:
        try:
            async with asyncio.timeout(seconds):
                writer.write(json.dumps(self._who | ask).encode() + b"\n")
                await writer.drain()
                answer = json.loads(await reader.readline())
        except (OSError, TimeoutError, ValueError) as error:
            log.warning("browse: the signed-in browser failed: %s", type(error).__name__)
            writer.close()  # a late answer must not pass for the next one
            raise BrowseError("The user's browser didn't answer. Look before you repeat the step.") from None
        if answer.get("error"):
            raise BrowseError(answer["error"])
        out = {k: answer[k] for k in ("title", "url", "note", "touched", "on") if answer.get(k) is not None}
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
