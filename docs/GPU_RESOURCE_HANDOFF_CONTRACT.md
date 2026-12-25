# Sharing one GPU between voice and local video

Speech (the Moshi STT and TTS containers) and the local Wan video model don't fit in
one consumer GPU together, so one of them owns it at a time. Switching is always a
person's choice in Studio, and it stays switched until someone switches back.

Code: `media/gpu_handoff.py` (the switch), `gpu_handoff_store.py` (saved state),
`gpu_handoff_adapter.py` (talks to the services), `routes/media_handoff.py` (API).
`GET /v1/media/local-video/gpu` reports the current state.

## GPU access from containers

The local-model service asks for `nvidia.com/gpu=all` through Docker's CDI support.
The older GPU reservation loses its device access whenever systemd reloads, so don't
go back to it. The host needs Docker with CDI enabled, NVIDIA Container Toolkit and a
current CDI spec (`nvidia-ctk cdi list`).

If the container can no longer open the GPU, recreate `local-model-bridge`; a restart
keeps the old device setup. "Healthy" in Docker, or an installed model, doesn't prove
the GPU works: `/gpu/telemetry` on that service does.

## State

| Owner | Meaning |
|---|---|
| `voice` | Speech runs; video submissions are refused |
| `video` | Video renders; both speech containers are stopped |
| `video_calibration` | One measuring render is allowed, nothing else |
| `asleep` | The TTS container was stopped after sitting idle; the next use wakes it |
| `unknown` | Not established, so nothing new is admitted |

Alongside the owner is a phase: `idle`, `offered` (waiting for the user's answer),
`draining` (finishing accepted renders), `transitioning`, `recovery_required`, and
`tts_restarting`, `tts_sleeping` or `tts_waking` for a TTS operation. Each change
raises `generation`, and a request naming an old generation is refused.

## Switching to video

1. `POST /v1/media/local-video/handoff/offer` checks the live state and returns the
   exact steps with a one-use token. Nothing changes yet.
2. `/confirm` with that token and `approved: true` pauses new voice calls, stops STT and
   TTS through their ops operations, and checks each has really stopped and the memory
   is free.

An active call, speech being generated, stale GPU readings, or a container or GPU that
changed since the offer stops the switch.

The first switch on a GPU ends in `video_calibration`. One 480p, 5-second render measures
peak memory, and ordinary rendering opens only if that leaves a margin of 2 GiB or 10% of
the peak, whichever is larger. Only the measured profile is accepted
(`media/gpu_profile.py`): 480p, 5 seconds, one output, in 16:9, 9:16 or 1:1.

## Switching back to voice

`/restore/offer` and `/restore/confirm` work the same way. Accepted renders finish
first, then the video model is unloaded (its files stay on disk), both speech services
start, and voice takes over once they are healthy. This takes minutes, so confirm returns
at once and the status route shows progress.

## When something goes wrong

A failed or unclear step, or an app restart in the middle, sets `recovery_required` and
says why. Nothing is retried automatically. Either restore voice, or `POST
/resume-video`, which only checks that everything is still in the video state and then
clears the flag.

A video worker that dies can leave a claim (`video_claims` in the status) for a render
whose result is unclear. Don't delete the rows or resubmit. Restore voice, check the
render's media record and output, then for each claim:

```
POST /v1/media/local-video/handoff/claims/resolve
{"user": "<owner>", "job_id": "<claim>", "expected_generation": 12,
 "outcome": "completed|failed|unknown", "evidence": "<what you checked>", "approved": true}
```

`completed` needs a finished record with a saved file, and `failed` a failed record.
Otherwise use `unknown`. The decision is kept and can be read at
`/claims/resolved/{job_id}`. A new switch to video is possible once no claims are left.

## TTS restart and sleep

BawtHub's TTS restart (`/tts-restart`) and idle sleep and wake (`/tts-power`) use the
same state, so none of them can overlap a switch. Only BawtHub's own service credential
is accepted. Repeating a `request_id` reads the same job, and reading its status is what
releases the state once the container proves the result.
