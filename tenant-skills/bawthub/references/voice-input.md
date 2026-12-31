# Voice input into the composer

If this installation names a voice input owner, route changes to dictation, call speech or the review countdown through that bot.

## The draft

Each bot's composer text is `useChatUiStore.byBot[bot].draft` (`useChatDraft`). The textarea is controlled, so anything that writes to the field with `setRangeText` must dispatch a bubbling `input` event to reach the store. Sending clears the draft and fires `COMPOSER_SUBMIT_EVENT` on the field before `handleSend`.

## Who writes it

| Route | Code | How it writes | How used words are marked |
|---|---|---|---|
| Typing, paste, slash menu, `/msg` | `Composer.tsx`, `useComposerSlash`, `useDirectMessage` | `setInputValue` | n/a |
| Web dictation (STT socket `/v1/stt/dictate`) | `dictation/useDictation.ts` | Through `DictatedText`: heard words once each, plus the CPU engine's live guess after them | See [Dictated words](#dictated-words) |
| Phone app dictation (`dictateStart`, same socket) | `dictation/useNativeDictation.ts`, `NativeDictation.kt` | Through `DictatedText`. The app sends the running text of every word; the page writes only what was added to it | Same |
| Share into app | `nativeShell/shellShare.ts` | Appends | n/a |
| Gate notice | `chat/stream/gateNotice.ts` | Sets the draft, clears it only if unchanged | Exact-match compare |
| Call speech | `useVoiceCallEngine.ts` → `voiceCallControls.liveUserText`, `callComposer.ts` | Not the draft until Edit. Live words and the review card show on the call bar on every page, and the call server sends each utterance (after `pending_submit` review when review seconds > 0). | Server-owned until Edit. Cancel drops it. Edit (`PendingReview` → `callComposerEdit`) cancels the pending send, appends the text to the call bot's draft once and opens that chat. Until the draft is sent or cleared or the call ends, later utterances append to the same draft (the server copy is cancelled) and the bar shows "Adding what you say to your draft" with Open, Clear and Send. |

## Dictated words

`dictation/dictatedText.ts` is the only writer for both dictation routes. A heard word is written once and is the user's from then on.

- Words heard while the user is typing or deleting wait until 1 s after their last edit; a stop or send writes them at once. Writing under a phone keyboard's held backspace undoes the deletion. `beforeinput` counts as an edit because Gboard keeps sending it in an empty field.
- The next word goes where the dictation had got to, moved along by the user's edits. Their caret and selection stay put.
- After any user edit, the reworded `review` or `final` text is ignored.
- A live guess they delete is matched by letters to the words heard next, so it doesn't come back; a word that isn't a near match is kept.

## Send on a keyword

Off by default, saved per browser (`callSendOnKeyword`, `callSendKeyword`). On, a pause never sends: `UtteranceReview._hold` keeps the words in `review` with no countdown until they end in the keyword or the caller presses Send now.

- **Matching** has two versions; in both the keyword counts only as the last words ("send it to John" and "and send it" don't send). The call's `take_send_keyword` (`bawthub/send_keyword.py`) forgives small mishearings and needs no sentence break before the keyword, except after words like "and" or "to". `takeEndKeyword` (`spokenKeyword.ts`, for queued-message edits and drafts after Edit) is stricter: exact words, as their own sentence.
- **Unsent words** (`callUnsentWords.ts`): hang-up, a dropped call or a reload puts them in the bot's message box once. A private conversation is never saved across a reload.
- **Paused:** only Send now sends. If the keyword was said while paused, turning auto-reply back on sends the message.

## Known hazards

- **Two owners of one utterance.** Never let the call server and the composer both hold the same words. If the call text is mirrored into the draft, the server will still send its copy, and any mismatch in clean-up leaves a second copy in the draft. That was the TASK-2990 regression (reverted): the clean-up compared the whole draft to what it last wrote, so any other change skipped it, and the next utterance appended to stale words.
- **Word counting against a running text.** Never cut a reworded text by a count of live words: rewording changes the count, so words are doubled, lost or brought back (TASK-5034).
- **Whole-draft equality as an ownership test.** Any unrelated writer (dictation, typing, share) breaks it. Track your own span (offset + exact text), not the whole draft.

## How established systems do it

- **Android IME:** `InputConnection.setComposingText` replaces one composing region in place on every interim result, and `finishComposingText`/`commitText` commits it once. Committed text is never re-sent, and the editor, not the recognizer, owns everything outside the region.
- **Web Speech API:** `SpeechRecognitionEvent.results` has `isFinal` per result, and `resultIndex` marks the first changed result. Apps append finals once by index and show only the non-final tail as interim, replacing it on each event.

The rule: **one composing region per source, replaced in place for interim text, committed exactly once by result identity (index/phrase), never by comparing text or counting words.** After commit the draft owns the words. Sending, clearing or editing just ends the region.

## Design for the TASK-2990 redo

- A single composer helper `composingRegion(bot)` with `update(text)`, `commit()` and `abandon()`. It tracks `{start, text}` and re-locates by exact text at `start`. If that span changed, it ends the region (the user's edit wins) and never touches anything else.
- Call speech: exactly one owner per utterance. Shipped (TASK-2990, after the operator couldn't see their words off the chat screen): the server owns each utterance and sends it on the review countdown; the words show on the call bar, not in the composer. Edit hands ownership to the composer for that and every later utterance until the draft is sent, cleared or the call ends. The composer-owned design (the server only transcribes, the client's region holds live words and its countdown sends the draft) was built and withdrawn; don't rebuild it.
