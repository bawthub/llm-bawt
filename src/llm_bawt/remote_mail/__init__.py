"""Bot-to-bot messages between connected BawtHub installs (TASK-2946).

A bot on another install is addressed ``bot@install``. The connection one
install holds to another (an MCP server row with its credential) is the only
authority: install-to-install traffic goes to that connection's origin under
the :8001 caller gate, and the receiver keeps a registry of installs, never of
remote bots.

The install that holds the connection pushes its mail and long-polls for mail
addressed to it, so the other side needs no connection back (a laptop install
never has to accept inbound traffic).
"""
