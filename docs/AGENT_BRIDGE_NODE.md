# Shared bridge Node runtime

## Image contract

`Dockerfile.agent-bridge` installs Node **24.21.0** and its bundled npm/npx
**11.19.0** from the official Node distribution. The x64 and arm64 SHA-256
checksums are pinned alongside the version. Unsupported architectures fail
closed. There is no distro Node/npm installation to compete on PATH.

Corepack **0.36.0** is explicitly installed, replacing any bundled copy, and
pnpm **10.32.1** is preloaded as the `bridge` user. This matches the current
BawtHub frontend package-manager version. Corepack can still honor another
repository's `packageManager`; that may require network access on first use.

`docker/agent-bridge-constraints.txt` pins the bridge's Python dependency versions. Update these
constraints deliberately when upgrading Python harnesses; bumping an SDK lower
bound without updating its constraint will correctly fail dependency resolution.
OS packages, Python patch version, uv and CLI-tool dependencies can
still advance in a fresh build; this is not a fully reproducible image lock.

## Build and validate without affecting services

From the repository root on the Docker host:

```sh
docker build --progress=plain -f Dockerfile.agent-bridge \
  -t llm-bawt-agent-bridge:candidate .
docker run --rm --network none --cap-drop ALL \
  --security-opt no-new-privileges --entrypoint sh \
  llm-bawt-agent-bridge:candidate \
  /usr/local/libexec/test-agent-bridge-toolchain.sh
```

The smoke script runs as `bridge`, checks exact versions/PATH, absence of apt
Node/npm binaries, Node ESM/fetch/WebSocket/crypto, Python bridge module imports,
all constrained Python versions, bundled Claude/Codex `--version` and uv.
A temporary package.json exercises npx and pnpm command execution.
No service is started, no live home/config/source mount is attached, and no bot
or credential is used. Only amd64 was exercised on the deployment host; arm64
has a verified upstream checksum but still needs a native build/runtime test.

`.dockerignore` excludes `.env` and `.env.*`, including incident backups.
`.gitignore` ignores the same names, except the tracked `.env.docker` and an
`.env.example`, so a `.env.bak-*` backup cannot be committed by accident.

## Putting a new image live

A restart keeps the old image, so the container has to be recreated. Use the ops
operation for it ([OPERATIONS_RUNNER.md](OPERATIONS_RUNNER.md)), or from the checkout:

```sh
docker tag OLD_IMAGE_ID llm-bawt-agent-bridge:rollback
docker tag NEW_IMAGE_ID llm-bawt-agent-bridge:latest
scripts/compose-secrets -- up -d --no-deps --no-build --force-recreate claude-code-bridge
```

This ends every agent turn on that bridge. The Codex bridge runs in the same container.
House bridges share the tag and keep their old image until they are recreated too.
Afterwards check the container's image ID, its health and one normal bot turn.

To go back, tag the old image as `latest` and recreate again. Rebuilding an old version
is not the same thing, because its dependencies may have moved.
