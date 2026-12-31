# Back up BawtHub

BawtHub has no backup button. The copies it makes before each update hold only the databases, stay on
the same computer, and are deleted as newer ones arrive. If the user asks for backups, you set up a
nightly job on the computer. That needs [computer access](../SKILL.md#what-needs-their-yes) and no admin password.

**Ask one thing first:** where should the copy go? A backup on the same disk doesn't survive a dead disk
or a stolen computer. Another computer you can reach over SSH, a NAS folder or a plugged-in drive all
work. Start with a local copy if they don't know yet, and say plainly what it doesn't protect.

## What goes in it

The exact commands, volume names and restore steps are in `~/bawthub/docs/INSTALL.md` on the computer, under
**Update, change settings or remove**. Use those, not your own. A complete backup has:

1. Both databases (`llm_bawt` and `bawthub_frontend`), with `pg_dump -Fc`.
2. `~/bawthub/deploy/.llm-bawt-secret-key`. Without it, the saved logins in the databases can't be read.
3. The volumes listed there: uploads, media, avatars, skills and bots' folders.
4. `~/bawthub/deploy/tenant.env`, for the settings.

The set can open every saved login. Keep it readable only by the user (`umask 077`), and never put it in a
shared or synced folder without telling them.

## Set it up

1. Put one script on the computer, such as `~/bawthub-backup/backup.sh`. It stops at the first error,
   writes to a new dated folder, renames it into place only when complete, copies it to the second
   place, and keeps the last 14.
2. Run it once and look at the sizes. A dump of 0 bytes is a failure.
3. **Prove it can be read back.** Restore each dump into a new, empty database and count its tables. Run
   this as one script on the computer, once per dump file. It makes its own database, stops at the
   first error, and removes only the one it made:

   ```sh
   #!/usr/bin/env bash
   set -euo pipefail
   dump="$1"
   probe="restore_check_$(date +%s)_$$"
   docker exec bawthub-postgres createdb -U llm_bawt "$probe"
   cleanup() { docker exec bawthub-postgres dropdb -U llm_bawt "$probe"; }
   trap cleanup EXIT
   docker exec -i bawthub-postgres pg_restore --exit-on-error -U llm_bawt -d "$probe" < "$dump"
   docker exec bawthub-postgres psql -U llm_bawt -d "$probe" -Atc \
     "select count(*) from information_schema.tables where table_schema='public'"
   ```

   Never restore into `llm_bawt` or `bawthub_frontend` to test.

4. Schedule it: the login user's crontab on Linux or in WSL, a LaunchAgent on a Mac. The computer
   has to be on at that time.
5. Watch it with a `heartbeat` [monitor](../../bawthub-mcp/references/monitors.md), so a silent
   failure is noticed. An admin makes its address with the key button in **Ops › System › Edit monitors**.
6. Tell the user where the copies are, how many nights are kept, what isn't covered, and that
   `docs/INSTALL.md` has the restore steps.

Don't say "you're backed up" before steps 2 and 3 have passed.
