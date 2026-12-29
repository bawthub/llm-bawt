# X public-post search

## Connect

In BawtHub provider accounts (also the setup wizard's Providers step), connect
**X (Twitter)** with an app-only Bearer Token from <https://console.x.com/>.
This is optional and separate from xAI/Grok; it cannot back the first bot.
Fund API credits and set a spending limit in X's console.

The existing `POST /v1/providers/x/connect/api-key` flow validates the token
against `GET https://api.x.com/2/usage/tweets`. A successful check proves usage
endpoint access, not search entitlement or sufficient credits. Failed validation
never replaces an existing credential.

Storage is the existing `CredentialStore`: global runtime-setting row
`provider_connection:x`, with Fernet-encrypted `secret_enc` containing `api_key`.
There is no environment-variable fallback. Public descriptors never contain the token. The app's
existing encryption-key persistence requirements apply.

Use Reconnect to rotate; Disconnect deletes the row. Search resolves the token
fresh on every request. Provider health polling reads local credential state
only, without calling X or spending credits.

## Search

Agents use `web_search(source="x")`, which is listed only while X is connected,
switched on and its token hasn't been refused. A search that names no source asks
X only as the admin's X setting allows (Settings, web search).

- One request/page, last seven days. Ranked by X unless `sort=newest`.
- `max_results`: X returns, and bills, at least 10 posts.
- A query with operators (`from:BlizzardCS`, `"retrieving character list"`), or
  of a few words, goes as written; a sentence is cut to its topic words.
  `-is:retweet` is added when the query doesn't mention retweets.
- `within` is one account, `min_popularity` is likes, `recency=day` starts 24
  hours ago.
- `output=counts` returns how many posts match, by hour for a day and by day
  otherwise, without returning (or billing) posts.
- Authors and their follower counts come with every explicit search. X bills
  those user objects separately.
- No retries or paging. Search results aren't stored as datasets. Existing
  chat/tool-result retention still applies; this is not a bulk archive or
  training pipeline.

Missing connection, rejected token (401), credits (402), access denial (403),
rate limit (429), invalid query (400), transport failure and malformed response
have explicit error codes. Successful zero results are distinct from failure.
Upstream error bodies and transport exception text are not exposed, preventing
accidental token disclosure. A search of X is never answered by another source.
