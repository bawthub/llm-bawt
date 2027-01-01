"""Deleting a person's account: what is theirs (``rules``) and deleting it (``erase``)."""
from .erase import ErasureIncomplete, ErasureRefused, erase_person

__all__ = ["ErasureIncomplete", "ErasureRefused", "erase_person"]
