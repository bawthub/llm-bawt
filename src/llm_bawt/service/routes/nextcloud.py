"""Nextcloud Talk webhook. Rooms are connected in ``nextcloud_setup``."""

from fastapi import APIRouter, Request

router = APIRouter()


@router.post("/webhook/nextcloud", tags=["Webhooks"])
async def nextcloud_talk_webhook(request: Request):
    """Handle incoming Nextcloud Talk webhooks."""
    from llm_bawt.integrations.nextcloud.webhook import handle_nextcloud_webhook
    return await handle_nextcloud_webhook(request)
