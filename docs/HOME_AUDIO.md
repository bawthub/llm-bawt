# Bot speech → Google Home / Nest speakers and displays

## Observed reference

A read-only reference inspection found a Home Assistant garage-door alert using
`media_player.play_media`, a `media-source://tts/google_translate?...` URL and
type `provider`. It also switches a device and sends a phone notification.
This feature reuses only the media-player transport; it does not alter or trigger
the reference automation. Entity IDs and device names are deployment configuration.

## Architecture

1. MCP `speech_generate` renders without playback, or `home_audio_enqueue` queues
   text for synthesis. An explicit voice or bot-profile `default_voice` is required.
2. BawtHub `POST /v1/tts/render` uses existing `stream_utterance(strict=True)` to
   return 16-bit PCM WAV. No silent voice/provider fallback. Existing preview
   behavior is unchanged.
3. `MediaStore.upload(..., replace_key="announcements/current.wav")` stores
   playback in one Garage object (`blobs/named/announcements/current.wav`) and
   reuses one `media_assets` row. The worker replaces it only while owning the
   global queue lane, after the preceding playback completes (or its uncertainty
   hold expires). Saved `speech_generate` clips remain immutable, separate assets.
4. App-owned `HomeAudioWorker` claims PostgreSQL FIFO jobs. A global leased lane
   serializes announcements across bots and overlapping Cast groups.
5. HA `media_player.play_media` receives
   `/v1/uploads/<stable-id>?v=<job-id>&exp=<unix>&sig=<hmac>`. Speakers can't
   send an API key, so with `api_auth_mode=enforce` the middleware admits a
   GET/HEAD of exactly that asset while the signature is valid (playback length
   plus 10 minutes, at most 1 hour). Every other `/v1/uploads` request still
   needs credentials. A request carrying a `sig` is refused if the signature is
   wrong or expired, in every auth mode.
   Mutable responses use `Cache-Control: no-store`, never immutable caching/304.
6. The worker observes the exact media URL playing, then idle/off. Status is not
   completed just because HA accepted the service call.

MCP tools: `home_audio_devices`, `speech_generate`, `home_audio_enqueue`,
`home_audio_status`, `home_audio_cancel`. See the installed bawthub-mcp ops/media
reference for calling examples and hazards.

## Configuration

The owner chooses speakers in BawtHub: Settings → Integrations → Home Assistant →
Announcement speakers. No speaker is allowed by default, and clearing the last one
turns announcements off. The page reads and writes
`GET|PUT /v1/integrations/home-assistant/speakers`, which list every player in the
connected Home Assistant that supports `play_media`.

The choice is saved in the global DB runtime setting `home_audio`:

```json
{
  "targets": ["media_player.example_display", "media_player.example_speaker"],
  "home": "https://homeassistant.example"
}
```

`home` is the Home Assistant address the speakers were chosen for. The list does not
apply to any other address, so connecting a different home starts with none allowed.

Addresses need no entry. An install that needs different ones can add them to the
setting, and saving speakers keeps them:

| Field | Default | Used for |
|---|---|---|
| `tts_url` | `LLM_BAWT_VOICE_URL` | rendering speech; its origin must also be in `LLM_BAWT_VOICE_BACKEND_ORIGINS` if it needs the voice credential |
| `media_base_url` | `LLM_BAWT_PUBLIC_ORIGIN` | the URL speakers fetch audio from; BawtHub's web server forwards signed `/v1/uploads/<id>` requests to this app |

A `localhost` media address can't work, because the speaker would look on itself; the
page and `home_audio_enqueue` both say so.

Home Assistant's address and token come only from its saved integration record. No
credentials in the runtime setting. Entity IDs need not match display names.

The reference TTS base was verified via `/api/v1/tts/providers`. The media base must
be accessible directly by Cast clients with no OAuth/cookies and valid LAN routing.
The original immutable-asset flow passed live tests on two displays with Azure
and Moshi. Named replacement needs a fresh live verification after app activation.
If a bot has no default voice, supply a voice or configure the bot profile.

## Queue semantics

- PostgreSQL tables `home_audio_jobs` and `home_audio_lane` are bootstrapped through
  the existing schema guard. No binary media in the queue.
- Idempotency is scoped by bot ID; duplicate input returns the original job;
  changed input with the same key errors. FIFO uses DB sequence, not random IDs.
- A queued job expires five minutes after acceptance. Busy/buffering/paused targets
  are not interrupted. Unavailable targets fail. Expiration is rechecked after TTS.
- Lease: 60 seconds, heartbeat every 10. No automatic replay after any ambiguous
  dispatch, failed playback, or worker crash. Active jobs become interrupted.
- After uncertain playback, hold the global lane 330 seconds (maximum clip length
  plus startup buffer) to avoid overlapping a still-playing Cast group.
- Cancellation only changes queued jobs; it never stops an active speaker.
- No volume changes, device power automations, saved-media resume, or priority
  bypass. Existing HA automations remain independent and may interrupt playback.
- Clips that start/end between polling intervals may report failed rather than
  falsely completed. A failed job may have been audible; never blindly retry.
- Playback storage is one replaceable object/asset row; old job `asset_id` values
  identify that slot, NOT an archive of the old audio. Do not enqueue that mutable
  ID as a saved clip. Use text or an immutable `speech_generate` result.
- Named slots are excluded from orphan GC (bounded reusable infrastructure).
  Earlier immutable test clips retain normal seven-day orphan cleanup. Saved
  speech follows the existing media rules. Job history pruning is unchanged.

## Named upload implementation

The existing upload API gains an internal `replace_key` keyword for file assets.
Normal uploads and the public multipart route do not opt in. `storage_key` is a
nullable column; immutable SHA uniqueness becomes a partial unique index so a
saved clip and the mutable slot can contain identical bytes without aliasing.
Named upserts lock per key and preserve ID; failed blob writes roll back metadata.
Reads checksum mutable bytes and fail closed on an incomplete cross-store update.
FS uses atomic rename; S3 uses object replacement through the same configured client.
No delete/recreate gap or extra serving system. This source change needs app reload
for the idempotent schema migration and worker activation.

## Activation / verification

Source edits are not proof of active tools. Follow ops-first authorization for
service activation, never restart the bridge/Redis for this feature. Required
services: BawtHub voice backend (render route), llm-bawt app/MCP (tools + worker).
There are no added Python dependencies or frontend changes.

1. Run the isolated home-audio, MCP-catalog and speech-render tests.
2. After authorized activation, verify `/v1/tts/render` and fresh MCP discovery.
3. Generate a short WAV silently using a selected available voice; inspect asset
   MIME, byte length and duration. Under enforcement the plain upload URL
   answers 401; only the worker's signed URL plays.
4. With the operator's selected target/test timing, enqueue one audible test. Verify the
   actual device, exact URL playback state, and terminal job status.
5. Queue two distinct short messages and check ordering; replay the same key and
   confirm no second announcement. Test cancellation while another job owns lane.

Do not use the garage-door automation itself as a smoke test: it has unrelated
physical and phone-notification side effects.
