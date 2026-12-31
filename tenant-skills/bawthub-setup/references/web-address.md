# Give BawtHub an https:// address

Phones need one for the microphone, passkeys and notifications. Without one, BawtHub only signs in at
`http://localhost:3000` on its own computer. Pick with the user:

- **The free BawtHub name**, such as `https://hub.bawthub.net`. Nothing to buy or sign up for. The
  usual choice.
- **Their own domain**, if they ask for it and its DNS is at a company with an API (Cloudflare
  or Route 53, for example).

Neither opens anything to the internet: the name points at the computer's home address, so it works
on the home network only. For away from home, see [away-from-home.md](away-from-home.md).

Ask only what you can't find out. "Which address does your phone use today?" isn't needed.

**Warn them first:** this restarts BawtHub for a minute or two. Your turn may be cut off; the work
carries on by itself. Passkeys added at the old address stop working; passwords still do. Everyone
signs in again at the new one.

You need [computer access](../SKILL.md#what-needs-their-yes). Everything below runs on the computer
(`ssh bawthub-host-<id>`), detached, so that losing your connection doesn't stop it.

## The free name

Ask whether they want to choose the name. It is short, lowercase, and goes before `.bawthub.net`.

```sh
nohup bash ~/bawthub/deploy/install.sh configure --managed-https --name hub \
  > ~/bawthub-address.log 2>&1 < /dev/null &
```

Leave out `--name` for a random one. If the name is taken, the log says so; ask for another.
On a Mac this asks for the password once, which you can't type, so give the user the command to run
in Terminal, without `nohup` and the log.

**To change a free name later:** have the owner do it in **Settings › Updates**, under **Address**. The
old address keeps redirecting.

## Their own domain

1. Get a DNS key with `<mcp>secret_request(name="cloudflare-dns", purpose=...)`, without `provider`. End
   your turn and go on only when their message says it was saved. For Cloudflare: **My Profile › API
   Tokens › Create Token › Edit zone DNS**, limited to that domain.
2. The name's DNS record must point at this computer's home address. Add it with the same key, or
   have them add it.
3. Hand the key over in a new file only you can read, then run the change. Run this as one script. It
   stops before touching BawtHub if the key can't be read, and deletes the file when the change ends:

   ```sh
   #!/usr/bin/env bash
   set -euo pipefail
   host=bawthub-host-1 name=hub.example.com
   key="$(bawt-secret cloudflare-dns)"
   [[ -n "$key" ]] || { echo "no DNS key saved" >&2; exit 1; }
   file="$(ssh "$host" 'umask 077; mktemp')"
   [[ -n "$file" ]] || exit 1
   printf 'CF_Token=%s\n' "$key" | ssh "$host" "cat > '$file'"
   ssh "$host" "nohup sh -c 'bash ~/bawthub/deploy/install.sh configure --https-domain $name \
     --https-dns cloudflare --https-credentials $file; rm -f $file' \
     > ~/bawthub-address.log 2>&1 < /dev/null &"
   ```

   Other DNS companies use other setting names; see **Built-in HTTPS** in `deploy/README.md`.

## Check it

1. The log ends without an error. If the certificate didn't arrive, it says how to try again.
2. `curl -sS https://<name>/api/health` on the computer answers.
3. The user opens the new address on their phone, on home Wi-Fi, and signs in. If the computer can open
   it and the phone can't, their router may be blocking names that point at home addresses ("DNS
   rebinding protection"); they allow the name there.

The free name was tested on Linux on Dec 29, 2026 (about a minute, no admin password). The own-domain
steps come from the deployment guide and weren't run.
