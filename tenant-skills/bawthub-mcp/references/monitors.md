# Monitors

"Watch my NAS and tell me if it goes down" is a monitor. BawtHub checks it, shows a
failure in the bell, and can wake a bot. People do the same in **Ops › System ›
Edit monitors › Add check** (admins only).

| Tool | Does |
|---|---|
| `<mcp>monitors_list` | every monitor with its config, status and reason |
| `<mcp>monitors_upsert(definition, monitor=None)` | creates; with `monitor` (id or slug), changes that one |
| `<mcp>monitors_test(monitor)` | checks it now, returns the fresh verdict |
| `<mcp>monitors_mute(monitor, minutes)` | mutes; 0 unmutes |

## Set one up

1. `<mcp>monitors_list`: is it already watched? Which `group` names exist?
2. Pick the kind, create it, read the reply for an `error`.
3. `<mcp>monitors_test` it. Expect `status: "ok"`; otherwise `reason` says what to fix.
4. Tell the user what is watched, how fast a failure is noticed, and where they will be
   told. A `phone_note` from step 1 or 2 means no phone is connected: follow it.

With computer access off, step 2 is refused. If you tell the user how to add the check
themselves or offer to ask for access, follow the `phone_note` there too: access alone
doesn't bring phone alerts.

Only a `critical` monitor sends a phone notification by itself, once it has been down
for 3 minutes. For any other, if they want to be told away from the app, set `wake` and
write that in the runbook.

## Kinds

| `kind` | `target` | Up when |
|---|---|---|
| `http` | `http(s)://…`; `{llm}` stands for llm-bawt's address | it answers 2xx, or exactly `expectStatus`, and passes any body rule |
| `heartbeat` | words saying what sends the ping | a ping came within `periodSeconds` plus grace |
| `service` | `<compose project>.<service>` on BawtHub's own Docker host | every container runs and none is unhealthy |
| `provider` | a provider id | its account works. Configured providers get a row by themselves; don't add them |
| `alert` | a Grafana alert name | that alert isn't firing. Needs `config.alert: {user}` and Grafana already delivering alerts to that user's bell |

`docker` (one exact container name) is legacy; use `service`. There is no ping or
port check: for a device, use the address of its web page.

## Fields

`slug` (permanent id: lowercase letters, digits, `.`, `_`, `-`), `name`, `kind` and
`target` are required. Also `group` (default `General`), `enabled`, `config`, and
`critical`, which **defaults to true**: a critical failure also shows on Home under
Needs you and turns the whole system Down. Send `critical: false` unless BawtHub
itself, or the user, depends on it.

`config`, all optional:

| Key | Meaning |
|---|---|
| `intervalSeconds` | 60 to 86400; default every run, about once a minute |
| `failAfter`, `recoverAfter` | failures in a row before an outage (3), successes before it ends (2); 1 to 20 |
| `timeoutMs` | 500 to 30000; default 5000 |
| `expectStatus` | http: this exact status, e.g. 401 for a page that asks for a login |
| `assert` | http: `{path: "data.state", equals: "running"}`, a value in the JSON reply |
| `freshness` | http: `{path, maxAgeSeconds}`, a timestamp in the JSON reply that must be recent; add `value: "age"` if it is an age in seconds |
| `heartbeat` | `{periodSeconds, graceSeconds}`; period 60 to 604800, grace defaults to 10%, at least 60 |
| `wake`, `mutedUntil`, `maintenance` | below |

**A change replaces `config` whole.** Read the current one from
`<mcp>monitors_list`, edit it and send all of it. Other fields can be sent alone.

## Example: http

```json
{"definition": {
  "slug": "home.nas", "name": "NAS", "group": "Home", "kind": "http",
  "target": "http://<the NAS's address>:5000", "critical": false,
  "config": {
    "intervalSeconds": 60, "failAfter": 3,
    "wake": {"bot": "helper", "user": "alex",
             "runbook": "Alex's NAS. Check its address again. If it is still down, tell Alex with notify_user."}
  }}}
```

- The check runs from the BawtHub server's container, so use an address that works
  from there; `localhost` is the container itself.
- An `https` address with a self-signed certificate reads as unreachable.
- Without `assert` or `freshness`, a JSON reply with a top-level `false` value counts
  as down, and `{"checks": [{"name", "status", "reason"}]}` becomes sub-rows.
- Never put a password or key in the address or config: every bot and admin can read
  them. `config.bearerSecret` only names a stored secret; no tool or page creates one.

## Example: heartbeat

For a job that reports in, such as a nightly backup. Silence means failure.

```json
{"definition": {
  "slug": "backups.nightly", "name": "Nightly backup", "group": "Backups",
  "kind": "heartbeat", "target": "backup script on the NAS",
  "critical": false, "enabled": false,
  "config": {"heartbeat": {"periodSeconds": 86400, "graceSeconds": 7200}}}}
```

It needs a ping token, which **only an admin can make in the app**. So create it
disabled, or it reads as down at once. Then:

1. Ask an admin to open **Edit monitors**, press the key icon on that row ("New ping
   token") and copy the address. It is shown once, and a new one replaces the old.
   It holds the token, so it goes straight into the job, not into chat.
2. The job sends a POST there **only after it really succeeded**. Where the sender can
   set headers, use the address without `?token=…` and send
   `Authorization: Bearer <token>`: addresses end up in access logs.
3. Enable it: `<mcp>monitors_upsert(monitor="backups.nightly", definition={"enabled": true})`.
   Pings to a disabled monitor get 404.
4. Have the job run once, then `<mcp>monitors_test` and look for `lastActivityAt`. Until the
   first ping, a new token counts as a fresh start, so `ok` alone proves nothing.

## Wake a bot

`wake: {bot | capability, user, runbook}`: exactly one of `bot` (its id) or
`capability` (any holder, idle first, e.g. `coordinate`). `user` is the user id whose
conversation the notice lands in. The bot must be an agent bot.

It is woken when the outage opens, every 12 hours while it lasts, and once it is over.
The notice carries the last error and the `runbook` (up to 2000 characters): what this
is, what to check first, whom to tell. It grants no permission; fixes still go through
the usual approvals.

## Quiet times

- **Mute:** `<mcp>monitors_mute(monitor, minutes)`.
- **Maintenance hours:** `maintenance: {days: [0], start: "02:00", end: "04:00",
  timeZone: "America/New_York"}`, every week, 0 = Sunday. An overnight window belongs
  to the day it starts. Give the zone; without it the server's applies.

During either, a failure opens no outage and wakes nobody; recovery news still goes
out. A failing check stays out of the bell and off Home too; it shows only on
**Ops › System**, marked **Muted**, until the quiet time ends.

## Remove one

Bots can't delete a monitor. Disable it with `definition={"enabled": false}` and ask
an admin to use the trash icon in **Edit monitors**. Built-in and provider monitors
stay as disabled rows even then.
