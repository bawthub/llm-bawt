---
name: bawthub-setup
description: Set up BawtHub for the user after it's installed. Use when they want it away from home or on their phone, an https address or their own domain, phone notifications, email, search or GitHub connected, an MCP server, access to another computer, a different voice, a local model, a project of theirs taken over, backups, monitors or updates. Says what you do, what only they can do, and what works.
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
| Model provider key | `<mcp>secret_request` with `provider`; on v0.1.228 and older, **Settings › Models** | Paste the key in that form |
| Better web search | The same form, with `provider="tavily"` or `"brave"`. If it answers `invalid_provider` or there is no `provider` option (v0.1.228 and older), send them to **Settings › Integrations › Search**. Then search once to prove it | Get a key and paste it |
| Email | Ask for the address, then `<mcp>secret_request` with `email=` it ([how](../bawthub-mcp/references/ops-media.md#secrets-from-the-user)). Then `<mcp>email_search(limit=1)` to prove it. v0.1.229 and older don't have this form: use **Settings › Integrations › Email** | Make an app password at their mail provider and type it in that form |
| GitHub | Check that a private repository opens afterwards | **Settings › Integrations › Code hosting**. If it asks for a token: a [fine-grained one](https://github.com/settings/personal-access-tokens/new), only their repositories, **Contents: Read** or **Read and write** |
| Take over or start a project | Clone or create it in your own shell, never in a temporary folder: as `~/dev/<name>` with computer access, or in a folder of its own directly inside the one your notice names while access is off. Work and commit there. It lists itself in **Repos** within seconds of the clone or the first `git add`, commits included; don't tell them to add it. v0.1.230 and older don't do this, and v0.1.233 and older only with computer access: offer the update first | Connect GitHub and turn on computer access if the project is private. On v0.1.230 and older without the update: **Repos › Add repository › Browse folders** |
| MCP server | [Steps below](#mcp-server) | Sign in, if the server needs it |
| Another computer | [Steps below](#another-computer) | Put the bots' key on it, confirm its fingerprint |
| Your voice | `<mcp>bots_profile_patch` with `default_voice`, on your own profile | Pick from **Settings › Voices** if they want to listen first |
| Local model | Say first what it needs: about 5 GB of free memory for the smallest useful one, and without a graphics card, answers can take minutes. Then **Settings › Models** | Install Ollama (it needs their admin password) |
| Backups | [backups.md](references/backups.md) | Say where the second copy goes |
| Watch something | [monitors](../bawthub-mcp/references/monitors.md) | Turn on phone notifications |
| Updates | `bh api get /api/system/updates` says if one is out. Tell them it restarts BawtHub | Press **Update to** in **Settings › Updates** |

Keys and passwords never go in chat. If they paste one, tell them to replace it.

## Phone

1. Open the `https://` address on the phone, on home Wi-Fi, and sign in.
2. Android: **Settings › Phone app › Download for Android**, and allow the browser to install it.
   iPhone: in Safari, **Share › Add to Home Screen**, then open it from there.
3. Tap the bell, then **Enable notifications on this device**.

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

1. Add it with `<mcp>admin_change`: `POST` `/v1/ops/host-access`, body
   `{"label": "Office PC", "host": "<address>", "login_user": "<name>"}`
2. `<mcp>ops_run` with `llm-bawt.host-key-scan` and its `host_id` reads its fingerprint. The user approves
   each of these runs.
3. They compare the fingerprint and confirm it in **Settings › Host access**. The same page shows the bots'
   public key, which they add to `~/.ssh/authorized_keys` on the other computer.
4. `llm-bawt.host-key-verify` tests the login. When it passes, `ssh bawthub-host-<id>` works.

## Finishing

Prove the job with the thing the user will do, or say exactly what is untested. If something here is wrong or
missing for their computer, tell them what you found instead of working around a safety step.
