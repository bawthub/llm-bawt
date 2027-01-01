# Back up BawtHub

`bh backup` on the computer makes a complete backup every night, keeps a second copy somewhere else, and
puts one back. Don't write your own script. You turn it on; that needs
[computer access](../SKILL.md#what-needs-their-yes) and no admin password. If `bh backup` is an unknown command
(v0.1.229 and older), run `bh update` first, and ask before you do: it restarts BawtHub.

**Ask one thing first:** where should the second copy go? A backup on the same disk doesn't survive a dead
disk or a stolen computer. Another computer reachable over SSH, a NAS folder or a plugged-in drive all
work. If they don't know yet, turn it on without one and say plainly what that doesn't protect.

A folder can look like a drive and not be one. If the owner is unsure, have them run `findmnt -T <folder>`
on the Linux computer that hosts BawtHub, not in the bot's shell. If the backup folder is on the same disk
as `~/bawthub`, tell them before you go on.

## First, the recovery file

Backups are encrypted only once the user has saved their recovery file, and nobody can open an encrypted
backup on a new computer without it. Before you turn backups on, take them to **Settings › Updates ›
Recovery file**: they download it, keep it in a password manager or on a USB stick, and confirm. It opens
every backup and saved login, so never have it sent in chat. If they can't use that page,
`bh backup key <new file>` on the computer saves and confirms it; they must then move it off that computer.

Versions v0.1.230 to v0.1.234 have no recovery file: suggest the update first.

They can skip this and do it later. Until then the backups aren't encrypted, and the folder can open every
saved login: say so, and don't point it at a shared or synced folder.

## Turn it on

```sh
bh backup on --to alex@nas.local:bawthub-backups   # or a folder: --to /mnt/nas/bawthub
```

- It makes the first backup right away and proves it can be read back, which can take ten minutes, so run
  it in the background. Don't say "you're backed up" before it prints `This backup can be read back.`
- Over SSH, this computer must reach the other one without a password. Test it with
  `ssh -o BatchMode=yes alex@nas.local true`; if that fails, set up a key with the user first.
- `--at 02:00` changes the time (03:30), `--keep 14` how many are kept (7). Run `on` again to change
  anything; what you don't name stays as it was.
- On a Mac the user has to be logged in to the desktop, and macOS may ask them to allow access to the drive.

Then tell the user where both copies are, when it runs, and where their recovery file should be.

## Afterwards

- `bh backup status` says when the last good one was and why one failed. **Ops › System** has a **Nightly
  backup** row while it's on, and the bell tells the user about a failed or missed night. Don't add a monitor.
- `bh backup run` makes one now, `bh backup check` proves the newest can be read back, `bh backup off`
  stops it and keeps the backups.
- If BawtHub uses the user's own PostgreSQL server, `bh backup` refuses: they back that up there.

## Restore

**Only when the user asks for it, after telling them that everything newer than the backup is lost** and that
BawtHub, you included, stops for several minutes.

```sh
bh backup list
bh backup restore FOLDER --yes
```

It carries on by itself after your connection drops. If it was cut off halfway, BawtHub stays stopped, so
tell the user beforehand that `bh backup status` on the computer shows the command that finishes it.

**This chat goes back too.** Afterwards you won't remember the restore, and an old request can look
unfinished. Read `bh backup status` and `~/bawthub/deploy/.backup/restore.log` before you say it worked or
pick up older work.

Moving to a new computer needs the recovery file: `~/bawthub/docs/INSTALL.md`, **Restore a backup**.
