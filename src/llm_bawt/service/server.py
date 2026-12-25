"""Entry point of the ``llm-bawt-service`` command and of uvicorn."""

from .api import app, main

__all__ = ["app", "main"]
