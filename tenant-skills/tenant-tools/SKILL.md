---
name: tenant-tools
description: Query the configured tenant PostgreSQL database with the bundled credential-safe pgq helper.
---

# Tenant tools

Bundled helpers live in this skill's `scripts/` directory. Resolve their paths
relative to this SKILL.md, not the current working directory or a global mount.
They use the configured `LLM_BAWT_POSTGRES_*` variables, then standard `PGHOST`,
`PGPORT`, `PGUSER`, `PGDATABASE` and pgpass/`PGPASSWORD` configuration. Do not put credentials in argv.

- `scripts/pgq -c 'SELECT ...'`: authorized SQL on this tenant's database.
  Check `bh api endpoints <word>` first: an API endpoint beats SQL, and
  pgq is for reads no endpoint covers.

Environment variables avoid command-line disclosure but are not an OS security
boundary. Restrict the process/container and database role. These helpers do not
bypass tool approvals or confer permission to inspect unrelated data.
