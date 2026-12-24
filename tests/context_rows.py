"""Every row a context assembly carries, in the order a model would read it."""


def context_rows(history, **options) -> list:
    payload = history.build_context_payload(**options)
    return payload.system_messages + payload.summary_messages + payload.conversation_messages
