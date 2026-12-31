# Use BawtHub away from home

Ask first whether they already have a VPN into their home that works from the phone. If so, that is
enough; go to [Check it](#check-it). If not, use Tailscale, a private network between the user's own
devices, free for personal use. Never offer a router port forward or a public tunnel (Cloudflare
Tunnel, ngrok): both put the sign-in page on the public internet.

You start it on the computer. The user does the rest on one page, **Settings › Phone app › Away from
home**, which follows each step by itself. Open it for them with
`<mcp>ui_navigate(path="/settings/phone-app#away-from-home")`.

**Use the manual steps instead** (**Away from home** in `~/bawthub/docs/USER_GUIDE.md`) when:

- BawtHub runs on Windows (in WSL) or a Mac. You can do the computer part only on Linux.
- `bh away` isn't a command there, so this release is older than it. Offer to update first. Don't
  build your own Tailscale container: the page can't see it.
- Tailscale already runs on the computer, or they won't allow computer access.

## Start it

1. BawtHub needs an `https://` address that already opens on the phone at home. If it has none,
   [set that up first](web-address.md).
2. You need [computer access](../SKILL.md#what-needs-their-yes). If it's on, don't ask again. If it's off, say
   that it covers every bot until they turn it off.
3. On the computer, start it. It needs no admin password, shares only BawtHub's own home address, and
   refuses if something isn't right; pass on what it says.

   ```sh
   ssh bawthub-host-<id> '~/.local/bin/bh away start'
   ```

4. Open the page for them and say what is theirs to do there: press **Sign in to Tailscale**, approve the
   one address, and set up Tailscale on the phone. Use a personal network that only they belong to.

**Never handle the sign-in link.** Don't look for it, read it out or paste it in chat: whoever opens it
adds this computer to their own network. The button on the page is the only way to it.

The user keeps their usual `https://` address. Never give them a Tailscale name or a `100.x`
address: BawtHub refuses to sign in there.

## Check it

Only the phone can prove it, with Wi-Fi off and the VPN on. Signed in, approved or opening on the
computer isn't proof.

- **Set up with `bh away`:** they open their usual BawtHub address and press the test button on that
  page. Say it works only when that test passes.
- **Manual steps, or a VPN they already had:** they open their usual BawtHub address. If the page
  opens, it works. If it doesn't, try again after a minute, since an approval can take that long.

## If it stops working

`bh away status` says what is running and shared. `bh away start` is safe to repeat and keeps the sign-in.
If it was set up by hand, use the guide's **Good to know** list instead of this table.

| What happened | What to do |
|---|---|
| Worked before, now only at home | The router may have given the computer a new address. Run `bh away start`, and they approve the new one on the page. To prevent it, reserve the address in the router |
| Tailscale is stopped, or signed out | Run `bh away start`. They sign in again on the page if it asks |
| Everything looks right but the phone can't connect | Is the computer on and awake? Is Tailscale on at the phone? |

To take it away: `bh away stop`, and the user removes **bawthub** on Tailscale's **Machines** page if it is
still listed.

Tailscale sees which devices are on the network, their addresses and when they connect. It doesn't
see chats or calls; those are encrypted between the devices.
