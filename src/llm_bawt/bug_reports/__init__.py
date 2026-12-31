"""Bug reports about BawtHub (TASK-4919): written by a bot and sent by a person, or collected for review.

Sending (``drafts``, ``clean``): a bot drafts, the person reads the exact text and presses Send or not.

Reviewing (``store``) happens only on the install that collects them. Reports wait at a small public service (``services/bug-reports`` in the bawthub repo). This install
fetches them when an admin has connected it; nothing on the internet calls this install.

Anyone can send one, so every word of a report is a stranger's text. It is shown as plain text and
sorted by one model call that has no tools and can only answer with a listed number. It is never a
message to a bot, and nothing here makes a task or starts a turn.
"""
