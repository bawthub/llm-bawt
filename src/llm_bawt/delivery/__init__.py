"""The message queue: every durable bot message, from send to settled.

What belongs here: anything that decides or records the state of a queued
message or of the bot it is for. That is the store and its schema, the claim,
sending, steering, holds and gates, turn reservations, retries, recovery and
notices about a message.

``service`` uses this package; this package does not use ``service``. The loop
that drives it (``service/inter_bot_dispatcher.py``) and the HTTP routes stay
there. ``tests/test_delivery_imports.py`` lists the imports that still point
the other way; that list only shrinks.
"""
