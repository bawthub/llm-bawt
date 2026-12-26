# Integration connections

Accounts for services bots can use, other than model providers. Each integration has one
account per installation, managed on BawtHub's Integrations page. The routes are in
`src/llm_bawt/service/routes/integrations.py`.

| Integration | How it connects |
|---|---|
| Google Keep (Workspace) | A service account with domain-wide delegation, or a Google sign-in |
| YouTube, Gmail | Google sign-in with your own OAuth client |
| Nextcloud Talk | Nextcloud login |
| Unraid, object storage, Azure speech, Moshi, email, Home Assistant | A form with the service's address and credentials |
| Reddit | A form for a key you already have. Reddit gives out no new ones and closes access in March 2027 |

`integrations/connections.py` holds the Google entries, their scopes, setup steps and
limits. `integrations/credential_integrations.py` holds the form entries. The page draws
both from `GET /v1/integrations`, so add or correct an entry there, not here.

## Google sign-in

1. In your Google Cloud project, enable the APIs the card names.
2. Create an OAuth client of type **Web application**. Register the callback URL the card
   shows: `https://<your address>/api/chat/proxy/v1/integrations/<id>/callback`. Each
   address you use needs its own entry.
3. Save the client ID and secret on the card, then choose Continue with Google from that
   same address.

The connection is saved only after Google grants the scope and offline access and a real
read works. A failed reconnect keeps the old connection. If the sign-in worked but the
read failed, the credentials are kept as unverified, never shown as connected, and a retry
can reuse them.

With an External consent screen still in Testing, Google ends the sign-in after 7 days.
Publish the screen, or use an Internal one.

Keep accepts `prompt=select_account` only. Adding `consent` makes Google answer
`invalid_scope`, so don't use it to recover a lost refresh token.

## Google Keep with a service account

Keep's API works for Workspace accounts only.

1. Enable the Google Keep API in your Cloud project and create a service account. It needs
   no Cloud role.
2. Create a JSON key for it. If your organization's policy blocks keys, stop there.
3. Paste the JSON into the Keep card, with the Workspace user's email. Another
   integration's stored key can be reused instead.
4. In the Workspace admin console, open Security → Access and data control → API controls
   → Manage domain-wide delegation. Add the numeric client ID the card shows, with only
   the scope `https://www.googleapis.com/auth/keep`. It can take up to 24 hours to apply.
5. Choose Verify.

Delegation lets the key act as any user in the domain within that scope. BawtHub limits
itself to the user you entered, but the key itself isn't limited.

Bots and the task board can list, read, create, delete and share notes and download
attachments. The API has no edit: `replace` creates a new note, shares it again and then
deletes the old one, so the note's ID changes. It reports a partial result if a step fails.

## Routes

Under `/v1/integrations`. Every change needs BawtHub's service token.

| Route | Use |
|---|---|
| `GET /` | Every integration and its state, without secrets |
| `PUT /{id}/client`, `POST /{id}/connect`, `GET /{id}/callback` | Google sign-in |
| `PUT /{id}/workspace`, `POST /{id}/workspace/verify` | Service account (`service_account_json` or `copy_from`) |
| `PUT /{id}/credentials`, `POST /email/test` | Form integrations |
| `GET` and `PUT /home-assistant/speakers` | Which speakers bots may use |
| `DELETE /{id}` | Disconnect: deletes the stored secrets and cancels a sign-in in progress |
| `/{id}/keep/notes…` | Notes, permissions and attachments |

## Storage and tokens

Connections are rows in `runtime_settings`, with secrets encrypted by the credential store:

- `integration_connection:<id>`: the live connection.
- `integration_connection:client:<id>` and `:workspace:<id>`: the saved OAuth client or
  service account.
- `integration_connection:pending:<id>`: a sign-in in progress. It is single use, tied to
  the browser and expires.
- `integration_connection:unverified:<id>`: a sign-in that failed its check.

Code that needs a Google token calls `IntegrationConnections.access_token(id)`, which
refreshes it when it is about to expire. Keep calls ask for a fresh delegated token. Don't
refresh a stored credential anywhere else, keep a token for later or accept a user to
impersonate from a request.

"Connected" means the last check worked, not that the account is watched continuously.
Callback URLs carry codes, so keep their query strings out of access logs.
