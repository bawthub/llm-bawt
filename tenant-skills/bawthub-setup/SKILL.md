---
name: bawthub-setup
description: Set up BawtHub for the user after it's installed. Use when they want it away from home or on their phone, an https address or their own domain, phone notifications, email, calendar, search or GitHub connected, an MCP server, access to another computer, a different voice, a local model, a project of theirs taken over, backups, monitors or updates. Says what you do, what only they can do, and what works.
---

# Set up BawtHub for the user

The user asks, you do the work. They only sign in, approve, or type a secret where you can't see it.
Tell them up front which of those steps are theirs. Don't ask what you can look up, and don't offer
choices this skill has already settled.

BawtHub is installed in `~/bawthub` on their computer, with its guides in `~/bawthub/docs`. Read those
rather than searching the source.

## What needs their yes

On a new install bots can't do either of these until the user says so. Both asks are a card in the chat,
and you carry on by yourself once they press it.

BawtHub is a personal tool made for bots with computer access on, and that's how we prefer it run. Off is
only where a new install starts, so the user decides first; the separate workspace bots use meanwhile is new
(v0.1.232), and some things may not work there. When a job needs access, ask
plainly and say what it's for. If they ask whether it's safe, give both sides: approval rules stop
mistakes, but a tricked bot could do what they can and reach saved keys, and on Windows bots get
administrator rights. `~/bawthub/docs/SECURITY_DESIGN.md` has the rest. Don't push, and don't call off
the better way to run it.

| Needed for | How to ask |
|---|---|
| Anything on the computer itself (address, VPN, backups), and monitors | `<mcp>computer_access_request`. Ask before you begin, not halfway |
| A BawtHub setting: MCP servers, voice server settings, local model downloads, adding another computer | `<mcp>admin_change` with that one change. It doesn't need computer access |

`<mcp>admin_change` takes `method`, `path` and `body`. Say in a line what the change does, then end your
turn: you are woken with the result. Each call is its own card, so put everything into one call where the
steps below do.

No `<mcp>admin_change` tool (v0.1.229 and older)? Then these calls need **Let bots change admin settings**, on
**Ops › Approvals** (take them there with `<mcp>ui_navigate`). It opens all of those settings to every bot, so
say so, and offer the Settings page where they can make this one change themselves.

With computer access on, `ssh bawthub-host-<id>` runs commands as the user who installed BawtHub
(`<mcp>host_access_list` has the id).

**You can't type their password.** `sudo` over that login fails if it asks for one, and approving a command
doesn't supply it. Never say it does, and never ask for their password. Use a way that needs no admin
rights (Docker works), or give them the one command to run themselves.

## Jobs

| Job | You do | Only they can |
|---|---|---|
| Use it away from home | [away-from-home.md](references/away-from-home.md): Tailscale, with `bh away` on Linux. Never a router port forward or public tunnel | Sign in to Tailscale, approve one address, set up the phone, press the test |
| `https://` address, own domain | [web-address.md](references/web-address.md) | Pick a name; for their own domain, a DNS key |
| Phone app and notifications | Check there is an `https://` address first. Send a test with `<mcp>notify_user` afterwards | [Steps below](#phone) |
| Model provider key | `<mcp>secret_request(name="openrouter-key", purpose="…", provider="openrouter", expires="never")`. To replace a saved key add `key_name=` its name on **Settings › Models**, such as `Account 1`. On v0.1.228 and older, use that page | Paste the key in that form |
| Better web search | The same form, with `provider="tavily"` or `"brave"`. If it answers `invalid_provider` or there is no `provider` option (v0.1.228 and older), send them to **Settings › Integrations › Search**. Then search once to prove it | Get a key and paste it |
| Email | Ask for the address, then `<mcp>secret_request` with `email=` it ([how](../bawthub-mcp/references/ops-media.md#secrets-from-the-user)). Then `<mcp>email_search(limit=1)` to prove it. v0.1.229 and older don't have this form: use **Settings › Integrations › Email** | Make an app password at their mail provider and type it in that form |
| Calendar (read-only, one calendar) | Send them to **Settings › Integrations › Calendar** on a computer, where the Google and Outlook steps are. Then `<mcp>calendar_events` to prove it. Not in v0.1.234 and older; iCloud has no steps. Never ask for the link in chat: it opens the calendar for anyone | Copy the calendar's private iCal link, paste it there and press **Save and test** |
| GitHub | Check that a private repository opens afterwards | **Settings › Integrations › Code hosting**. If it asks for a token: a [fine-grained one](https://github.com/settings/personal-access-tokens/new), only their repositories, **Contents: Read** or **Read and write** |
| Take over or start a project | Clone or create it in your own shell, never in a temporary folder: as `~/dev/<name>` with computer access, or in a folder of its own directly inside the one your notice names while access is off. Work and commit there. It lists itself in **Repos** within seconds of the clone or the first `git add`, commits included; don't tell them to add it. v0.1.230 and older don't do this, and v0.1.233 and older only with computer access: offer the update first | Connect GitHub and turn on computer access if the project is private. On v0.1.230 and older without the update: **Repos › Add repository › Browse folders** |
| MCP server | [Steps below](#mcp-server) | Sign in, if the server needs it |
| Another computer | [Steps below](#another-computer) | Put the bots' key on it, confirm its fingerprint, press the test |
| Your voice | [Steps below](#your-voice) | Connect a voice service, if they want something you don't already have |
| Local model | Say first what it needs: about 5 GB of free memory for the smallest useful one, and without a graphics card, answers can take minutes. Then **Settings › Models** | Install Ollama (it needs their admin password) |
| Backups | [backups.md](references/backups.md) | Say where the second copy goes |
| Watch something | [monitors](../bawthub-mcp/references/monitors.md) | Turn on phone notifications |
| Updates | `bh api get /api/system/updates` says if one is out; that answer is enough, don't check it other ways. Tell them an update restarts BawtHub. It checks daily and the bell says when one is out, but it never installs by itself. If they want that, `<mcp>schedule_wakeup` a daily check that runs `bh update` on the computer (needs computer access), at an hour they choose | Press **Update to** in **Settings › Updates** |

Keys and passwords never go in chat. If they paste one, tell them to replace it.

## Phone

1. Open the `https://` address on the phone, on home Wi-Fi, and sign in.
2. Android: **Settings › Phone app › Download for Android**, and allow the browser to install it.
   iPhone: in Safari, **Share › Add to Home Screen**, then open it from there.
3. Tap the bell, then **Enable notifications on this device**.

## Your voice

1. Find one with `<mcp>bots_profile_patch` on your own slug and `find_voice` in their words, such as `"British man"`.
   `voices` can speak now, closest first. `not_matched` names what none of them has.
2. Pick one and set it with the same tool: `changes={"default_voice": "<id>"}` and a `reason`. A voice that can't
   speak is refused with why, and nothing is saved.
3. Say a sentence with `<mcp>speech_generate`. If that fails, put the old voice back and tell them.
4. If nothing fits, such as an accent, set the nearest and say it isn't what they asked for. Azure Speech has many
   accents and a free tier: they connect it in **Settings › Integrations › Azure Speech**.

If the tool has no `find_voice` (v0.1.235 and older), choose only from `pocket:bawthub-female`, `pocket:bawthub-male`
and `pocket:alba`, then do steps 2 to 4. There, any other name is accepted and may leave you silent.

## MCP server

One `<mcp>admin_change` adds it and lets you use it:

```json
{"method": "POST", "path": "/v1/integrations/mcp-servers",
 "body": {"slug": "deepwiki", "name": "DeepWiki", "url": "https://mcp.deepwiki.com/mcp",
          "transport": "streamable_http", "auth_kind": "none",
          "grants": [{"scope_type": "bot", "scope_id": "<your slug>"}]}}
```

If it answers `invalid_field`, this version takes the grant separately: leave `grants` out, then `PUT`
`/v1/integrations/mcp-servers/deepwiki/grants` with `{"grants": [...]}`.

`auth_kind` is `none`, `oauth` or `bearer`. For the last two, the user signs in or enters the token in
**Settings › MCP servers**. Its tools reach you on your next turn, so prove it with a real call then.

## Another computer

The other computer needs an SSH server running: **Remote Login** on a Mac, OpenSSH Server on Windows or Linux.

1. Add it with one `<mcp>admin_change`: `POST` `/v1/ops/host-access`, body
   `{"label": "Office PC", "host": "<address>", "port": 22, "login_user": "<name>"}`
2. They do the rest on **Settings › Host access** (take them there). It needs no more approvals. In this order:
   - Add the bots' public key, shown on that page, as a line in `~/.ssh/authorized_keys` on the other computer.
   - On its row press **Test SSH login**, then **Read host key**. Up to three fingerprints appear.
   - Have them check the fingerprint directly on the other computer. On Linux or macOS they run
     `ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub` there, not in the bot's shell. If the Ed25519
     fingerprint matches, they press **Trust this key**, then **Trust key**. If it doesn't match, stop.
   - Press **Test SSH login** again. It should say the login passed.
3. When they say it's done, prove it: `ssh bawthub-host-<id> whoami`. If it fails, `bh api get /v1/ops/host-access`
   shows which step is missing.

**Revoke key** on that page takes the bots' key off the other computer.

## Finishing

Prove the job with the thing the user will do, or say exactly what is untested. If something here is wrong or
missing for their computer, tell them what you found instead of working around a safety step.
