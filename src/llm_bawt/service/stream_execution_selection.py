"""Select request-local bound execution before ordinary cached-instance fallback."""
from __future__ import annotations

from ..default_user import default_user_id
from ..delivery.prompt_capabilities import (
    CHAT_EXECUTION, prompt_target_is_chat, resolve_prompt_target,
)
from .scheduled_prompts.execution import (
    create_prompt_instance, is_unpinned_card_wakeup, prompt_delivery_record,
)
from .request_model_execution import create_bound_instance, routed_delivery_record


def select_stream_execution(service, request, bot_id: str, local_mode: bool):
    prompt_record = prompt_delivery_record(service, request)
    route_record = routed_delivery_record(service, request)
    if prompt_record and route_record:
        raise ValueError("Delivery cannot be both scheduled and routed")
    if prompt_record:
        if prompt_record.metadata["prompt_schedule"].get("execution") == CHAT_EXECUTION:
            # A chat bot runs the scheduled prompt as its ordinary turn. Recheck
            # the bound model so it can never fall back to another (TASK-2817).
            resolve_prompt_target(service, request.bot_id, request.model, request.user)
            if not prompt_target_is_chat(service, request.bot_id):
                raise ValueError("Scheduled target bot changed kind since it was prepared")
            model, warnings = service._resolve_request_model(request.model, bot_id, local_mode)
            if warnings:
                raise ValueError("Scheduled chat delivery could not use its bound model")
            # The ordinary cached chat instance (shared conversation history),
            # pinned so the user's model switch/override neither replaces the
            # bound endpoint nor gets consumed by this turn.
            instance = service._get_llm_bawt(
                model, bot_id, request.user or default_user_id(service.config), local_mode, pinned=True)
            return model, [], instance, None
        if is_unpinned_card_wakeup(prompt_record):
            # TASK-3261: an ordinary agent turn in the session dispatch picks
            # (the card's warm one, else the current one), not an automation
            # thread. Its validated bound ref runs pinned, so neither the
            # user's pending model switch nor a fallback model is consumed.
            model = resolve_prompt_target(service, request.bot_id, request.model, request.user)
            instance = service._get_llm_bawt(
                model, bot_id, request.user or default_user_id(service.config), local_mode, pinned=True)
            return model, [], instance, None
        model, instance = create_prompt_instance(service, request)
        return model, [], instance, prompt_record
    if route_record:
        model, instance = create_bound_instance(service, request)
        return model, [], instance, None
    from .quota_fallback_execution import create_quota_fallback_instance, quota_fallback_record
    fallback_record = quota_fallback_record(service, request)
    if fallback_record:
        model, instance = create_quota_fallback_instance(service, request, fallback_record)
        return model, [], instance, None
    model, warnings = service._resolve_request_model(request.model, bot_id, local_mode)
    return model, warnings, None, None
