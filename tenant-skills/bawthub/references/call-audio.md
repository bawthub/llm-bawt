# Call and voice audio: who owns the speaker

Input into the composer is in [voice-input.md](voice-input.md). This page covers sound out and the phone's audio route.

## Rule

Each reply has exactly one speaker, and the route changes only when Android's call endpoint changes or the user taps it. A second path that speaks the same words, or reopens the mic, is the bug.

## Who plays audio

| Player | Code | Speaks | Must not speak |
|---|---|---|---|
| Live call | `useVoiceCallEngine.ts`, server `bawthub/llm/llm_utils.py` (StatelessLLMStream), `bawthub/handler.py` (`speak_delivered`) | Replies to the call's own utterances, including one steered into a turn that was already running; each finished bubble of a turn it didn't start, once it is free | Anything chat voice already owns; a reply finished before the call opened, once the chat has moved on |
| Chat voice (read replies aloud) | server `bawthub/tts/chat_tts_driver.py`, client `useStreamingVoice.ts` | Turns the call didn't start and wasn't handed: other bots' deliveries, continuations, typed turns; replies an ended call left unspoken | A turn whose `trigger_message_id` is a call turn (`call_turns.is_call_turn`), and the rest of a turn once a call utterance steers into it (`steer_lifecycle` started, its `message_id` a call turn) |
| Response replay | `ResponseRecorder` + replay button | Only on tap | Automatically during a call |

`mark_call_turn(user_message_id)` registers a call turn in the backend process. The backend is one uvicorn process, so chat voice sees the same registry. A new worker or process split breaks this and needs a shared store.

## Chat voice: whose bubble is next

- The unit in line is one bubble: the text a bot writes between tool calls. Never a whole reply, a sentence or an audio segment.
- Bubbles play in the order they arrived, across bots. When one has been read to its end the next starts at once, even if its bot is still working. There is no wait for silence (the operator rejected one).
- The server marks a bubble's end with `bubble_end`. Text followed only by thinking has no end mark until the next tool or the end of the reply; `ARRIVAL_GAP_MS` is the safety net for that.
- Inside a page `outputArbiter.ts` keeps the order. Between windows on one computer `bawthub/speech_turns.py` does, ranking by when the bubble was ready, not by when the window asked. A waiting avatar window goes first.
- While a user is on a call, chat voice is silent for that user in every window. Checks share the `browser-check` account, so another bot's test call silences yours and looks like lost audio: look for `/v1/realtime` in the voice backend log before blaming the queue.

## Order and hang-up

- A call never speaks a reply older than one the caller has already heard, even partly (`handler._heard_up_to`). Once free it speaks the waiting ones oldest first (`_next_delivered`). A reply that was talked over or landed mid-speech is therefore still spoken when nothing newer was heard first. Compare turn start times, not when a reply finished or arrived. A turn's bubbles reach the call one by one, each when the bot's next tool starts (`HeldTurn.hand_to_call`), under its own ref `turn#n` and a hair later than the last (`BUBBLE_STEP`); they count as one waiting reply, and what the call never said comes back to the chat or the next call. Chat voice, outside a call, goes by `is_out_of_order` in `call_turns.py`: the newest turn the user started or reply the call spoke.
- At most `MAX_WAITING_REPLIES` are read. Every reply left out stays in the chat, with an on-screen notice and the log line "Leaving N older waiting replies as text".
- Talking over an agent before any of its answer was heard, or in the quiet while it works, releases the unheard part back to the same call (`_keep_unheard`, log line "Talked over before it was heard"). Unheard text written before the caller's words joined the turn leads into that answer (`Reply.lead_in`). A reply cut off mid-speech stays cut, Stop talking drops it, and a chat bot's own answer gives way to the caller's next words.
- A reply the call hasn't started speaking when it ends is released (`release_from_call`), and `held_turns.py` lets chat voice read it once from its start. A call ended in the quiet while a bot works releases only what is written after that quiet began. If a new call opens first, that call speaks it. A reply cut off while it is speaking stays stopped.

## Which mic and speaker

- `audioDevices.ts` holds one pick for calls, dictation and spoken replies, saved per browser; the desktop app keeps its own. The phone app has no picker: Android owns the route.
- With no pick, desktop Chromium must be asked for `deviceId: { exact: "communications" }`, then `"default"`. A plain `ideal` or no device lets Chromium's own mic ranking win over the system's choice.
- Open call mics through `openCallMic` and others through `openMicStream`, so the pick, unplug fallback and mid-call switch apply. `[callaudio]` log lines name the devices used.

## Route (Android)

- Calls use getUserMedia with echo cancellation, which puts the app or Chrome in communication mode 3 and routes to the communication device (BT SCO headset, else earpiece/speaker).
- Closing the last capture stream drops mode to 0 and output falls back to media (A2DP or speaker). Reopening flips it back. Every close-reopen is an audible headset → speaker → headset bounce.
- So never open and close a probe stream before the real recorder: `useMicrophoneAccess` keeps its permission probe open until `setupAudio()` has the recorder, and the call start releases it in `finally`.
- In the phone app the web mic opens before the native call starts, so native code must not reset the mode under it: `CallAudioCheck.resetLeftovers` clears a leftover mode only while the app has no active recording. Forcing `MODE_NORMAL` there was a 3 → 0 → 3 drop at every call start.
- `dumpsys audio` keeps a `setMode` history and `dumpsys telecom` a per-call route log (`USER_SWITCH_*` = a tap; anything else is Android or the app). Both outlast logcat, so read them first for a past call.
- Read routes with `dumpsys audio` (mode per uid, comm device, players by usage) and logcat `AudioService`/`RouteClient` lines on the device. Chrome and the app are separate uids; check which one the user was in before blaming either.

## Known gap

A chat-voice delivery reply still draining can overlap the call's next reply. TASK-2964's `wait_drained` only orders chat-side turns, not the call's.
