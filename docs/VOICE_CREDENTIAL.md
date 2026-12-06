# Direct voice credential

The shared `VoiceBackendAuth` authenticates HomeAudioClient rendering, GPU
preflight and handoff sessions/park/unpark, and the local-model bridge's video
lease check. Its credential is only sent to origins explicitly declared in
`LLM_BAWT_VOICE_BACKEND_ORIGINS`; changing a destination setting never expands
that allowlist.

The outgoing `x-bawthub-voice-proxy-token` header is always the derived v1
credential: lowercase hex HMAC-SHA256 of the trimmed UTF-8 service seed with
UTF-8 message `bawthub/voice-proxy/v1`. The raw seed is never sent. BawtHub's
Hono proxy and voice backend use the same derivation, and a Home Assistant
direct client's `proxy_token` must hold the derived value.

Seed rotation is seen per request. Async clients move the blocking seed read
off their event loop. Service API Bearer authentication is unchanged.

The nonsecret shared test vector is seed `"v" * 40`, credential
`dd8e93cebe290185616abf0205545265abc5fdbdc317e35b628c799b518aa242`.
It is also pinned by BawtHub's TypeScript and Python proxy tests.
