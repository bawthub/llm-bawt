"""Topic reports (TASK-4073, TASK-4786): a regular report on one topic, written by the bot in its own turn.

This package finds the stories: every source of Settings > Search (``gather``, ``feeds``), which of them
are on the topic and about one event (``match``, ``packet``, ``titles``). It also keeps the watches and
their reports (``store``), reads what a report told from the bot's own words (``reply``) and what it
cost (``history``). ``service.jobs.topic_reports`` asks the bot for one.
"""
