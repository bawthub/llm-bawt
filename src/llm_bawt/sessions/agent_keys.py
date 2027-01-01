"""Where a session's metadata keeps the ids of the bridge transcripts it had before.

A replaced id still has a transcript, so "Delete my account" has to know it.
"""
KEYS_BEFORE = "agent_session_keys_before"
