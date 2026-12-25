# REA (reverse-engineering tools)

[REA](https://github.com/morluto/rea) is an optional MCP server that analyzes
JavaScript applications and other binaries. BawtHub ships a pinned installer for
it (`scripts/rea/`), and nothing installs or registers it by default.

The Claude bridge image already has the Node version it needs. The package
(`rea-agents` 6.4.0) and all its dependencies are pinned with integrity hashes in
`scripts/rea/package-lock.json`.

## Install

Run inside the Claude bridge, with `CHECKOUT` set to the llm-bawt checkout:

```sh
"${CHECKOUT:?}/scripts/rea/install.sh"
"${CHECKOUT:?}/scripts/rea/rea" --help
```

It installs into `~/.claude/tools/rea` (`REA_INSTALL_ROOT` or `--root` changes
that), with npm lifecycle scripts disabled. Each version gets its own directory
under `releases/`, and `current` points at the selected one. A failed install or
smoke test leaves `current` alone.

## Register

Merge only this entry into the bridge's `~/.claude/settings.json`, keeping
everything else in the file:

```json
{
  "mcpServers": {
    "rea": {
      "type": "stdio",
      "command": "/home/bridge/dev/llm-bawt/scripts/rea/rea",
      "args": ["mcp"]
    }
  }
}
```

Keep `ENABLE_TOOL_SEARCH=true`, or REA's 170 tool descriptions go into every
turn. The bridge reads the list at startup, so this takes effect after a bridge
restart, and then for every bot on that bridge. Check it by having a bot call an
REA tool in a normal chat.

`scripts/rea/smoke.py` runs the command line and the MCP server against a small
fixture without touching your settings:

```sh
/app/.venv/bin/python "${CHECKOUT:?}/scripts/rea/smoke.py"
```

## Update, roll back, remove

- **Update:** review the new package, change `package.json`, the lock file and the
  version constants in the installer together, run `tests/test_rea_install.py`,
  then install and run the smoke test. Leave older release directories in place
  while a bot may still be using them.
- **Roll back:** make a temporary symlink to the older `releases/<id>` and rename it
  over `current`. Running clients keep the version they started with.
- **Remove:** delete only the `rea` entry from the settings and restart the bridge.

## Limits

- Static JavaScript analysis needs no key. Decompiling native code needs Ghidra,
  Hopper or IDA, which this doesn't install.
- It is not a sandbox: REA runs with the bridge's own file and network access,
  and its results go into the conversation and so to the model provider. Don't
  point it at files that hold credentials.
