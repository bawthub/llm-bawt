"""The workspace: where a bot's whole CLI runs while computer access is off (TASK-4939).

It has a shell and the public internet, but no route to the computer or the home
network, and no saved keys. The container's root supervisor sets that up; the bots'
own programs run as normal users and can't undo it.
"""
