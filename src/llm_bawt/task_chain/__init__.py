"""Chain check: every open task card always has a next event (TASK-2700).

When a turn ends, the app checks each open card (IN_PROGRESS or WAITING) of
the bot whose turn ended, plus the card that turn worked on, for something
that will move it next. A card with none is a broken chain: its owner is
woken at once, and if the owner's next turn ends with the card still
chainless, one bot holding the coordinate capability is told. Succeeded
release and restart operations wake the cards WAITING on them. A finished card
that a bot handed over for a person is reported back to that bot.

* :mod:`.schema` - durable tables and the turn-end staging hook.
* :mod:`.handoff_result` - the finished answer, sent back to the assigner.
* :mod:`.rules` - the pure decision: which cards lack a next event.
* :mod:`.evidence` - the database reads behind those rules.
* :mod:`.checker` - the app-side pass that sends notices and records activity.
"""
