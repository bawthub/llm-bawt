"""Topic reports (TASK-4073): a short daily report on one topic.

The app does everything that has to be right: it collects free public feeds
(``sources``), drops what this user was already told (``packet``), keeps the
links and dates, and posts the result (``store``). The bot's model only picks
stories and words them (``writer``), with no tools and no thread, so a report
can't hold news the app didn't collect.
"""
