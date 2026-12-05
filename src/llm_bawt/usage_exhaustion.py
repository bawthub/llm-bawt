"""Re-export of :mod:`agent_bridge.usage_exhaustion`.

The classifier lives in ``agent_bridge`` so the bridge images, which do not
carry the application package, can import it.
"""

from agent_bridge.usage_exhaustion import *  # noqa: F401,F403
from agent_bridge.usage_exhaustion import (  # noqa: F401
    PROXY_MARKER,
    USAGE_EXHAUSTED,
    classify,
    classify_payload,
)
