"""Route router collection for app registration."""

from .admin_gates import router as admin_gates_router
from .auth_observations import router as auth_observations_router
from .backup_key import router as backup_key_router
from .bawthub_auth_secrets import list_router as bot_secrets_list_router
from .bawthub_auth_secrets import read_router as bot_secrets_read_router
from .bawthub_auth_secrets import router as bawthub_auth_secrets_router
from .internal_connections import router as internal_connections_router
from .live_voice import options_router as live_voice_options_router
from .live_voice import router as live_voice_router
from .bot_grants import router as bot_grants_router
from .bot_admin_access import router as bot_admin_access_router
from .away_network import router as away_network_router
from .browser_access import router as browser_access_router
from .computer_access import bot_router as computer_access_bot_router
from .computer_access import router as computer_access_router
from .bawthub_relay import router as bawthub_relay_router
from .houses import router as houses_router
from .bot_tags import router as bot_tags_router
from .botchat import router as botchat_router
from .bug_report_drafts import router as bug_report_drafts_router
from .bug_reports import router as bug_reports_router
from .chat import router as chat_router
from .config import router as config_router
from .event_stream import router as event_stream_router
from .system_events import router as system_events_router
from .health import router as health_router
from .history import router as history_router
from .jobs import router as jobs_router
from .voice_state import router as voice_state_router
from .release_state import router as release_state_router
from .prompt_schedules import router as prompt_schedules_router
from .message_routing import router as message_routing_router
from .llm import router as llm_router
from .memory import router as memory_router
from .companion_memory import router as companion_memory_router
from .models import router as models_router
from .model_catalog import router as model_catalog_router
from .nextcloud import router as nextcloud_router
from .nextcloud_setup import router as nextcloud_setup_router
from .prompts import router as prompts_router
from .profiles import router as profiles_router
from .provider_keys import router as provider_keys_router
from .providers import router as providers_router
from .integrations import router as integrations_router
from .mcp_servers import router as mcp_servers_router
from .search_settings import router as search_settings_router
from .settings import router as settings_router
from .bot_job_model import router as bot_job_model_router
from .outside_ai import router as outside_ai_router
from .person_erasure import router as person_erasure_router
from .bot_purge_preview import router as bot_purge_preview_router
from .ready_tools import router as ready_tools_router
from .turn_tasks import router as turn_tasks_router
from .task_retros import router as task_retros_router
from .setup import router as setup_router
from .setup_connection import router as setup_connection_router
from .setup_presets import router as setup_presets_router
from .sessions import router as sessions_router
from .skills import router as skills_router
from .session_continuity import router as session_continuity_router
from .session_presence import router as session_presence_router
from .approval_policies import router as approval_policies_router
from .content_provenance import router as content_provenance_router
from .ops import router as ops_router
from .ops_approvals import router as ops_approvals_router
from .tasks import router as tasks_router
from .task_events import router as task_events_router
from .task_chain import router as task_chain_router
from .dreams import router as dreams_router
from .topic_reports import router as topic_reports_router
from .turn_logs import router as turn_logs_router
from .recall_evidence import router as recall_evidence_router
from .workspace_provenance import router as workspace_provenance_router
from .inter_bot_deliveries import router as inter_bot_deliveries_router
from .queue_hold import router as queue_hold_router
from .side_chat import router as side_chat_router
from .bot_availability import router as bot_availability_router
from .agent_context import router as agent_context_router
from .usage import router as usage_router
# TASK-214: avatar_animations CRUD moved to bawthub Prisma.
# /v1/avatar/animations routes were deleted; admin lives at
# bawthub's /api/avatar/animation-triggers now.
from .media import router as media_router
from .uploads import router as uploads_router
from .response_audio import router as response_audio_router
from .working_memory import router as working_memory_router
from .workspace import router as workspace_router
from .campus import router as campus_router
from .playground import router as playground_router
from .ui_navigation import router as ui_navigation_router
from .computer_control import router as computer_control_router
from .page_handoffs import router as page_handoffs_router
from .guidance import router as guidance_router

all_routers = [
    health_router,
    nextcloud_router,
    models_router,
    model_catalog_router,
    event_stream_router,
    system_events_router,
    botchat_router,
    chat_router,
    tasks_router,
    task_events_router,
    task_chain_router,
    turn_logs_router,
    recall_evidence_router,
    workspace_provenance_router,
    inter_bot_deliveries_router,
    queue_hold_router,
    side_chat_router,
    bot_availability_router,
    agent_context_router,
    usage_router,
    jobs_router,
    voice_state_router,
    release_state_router,
    prompt_schedules_router,
    message_routing_router,
    history_router,
    companion_memory_router,
    memory_router,
    prompts_router,
    provider_keys_router,
    providers_router,
    nextcloud_setup_router,  # Specific setup routes precede generic integration paths.
    mcp_servers_router,
    integrations_router,
    search_settings_router,
    settings_router,
    bot_job_model_router,
    outside_ai_router,
    person_erasure_router,
    bot_purge_preview_router,
    ready_tools_router,
    turn_tasks_router,
    task_retros_router,
    bot_tags_router,
    bot_grants_router,
    bot_admin_access_router,
    away_network_router,
    browser_access_router,
    computer_access_router,
    computer_access_bot_router,
    topic_reports_router,
    dreams_router,
    bawthub_relay_router,
    houses_router,
    skills_router,
    setup_router,
    setup_connection_router,
    setup_presets_router,
    sessions_router,
    session_continuity_router,
    session_presence_router,
    config_router,
    approval_policies_router,
    content_provenance_router,
    ops_router,
    ops_approvals_router,
    profiles_router,
    llm_router,
    media_router,
    uploads_router,
    response_audio_router,
    working_memory_router,
    workspace_router,
    campus_router,
    playground_router,
    ui_navigation_router,
    computer_control_router,
    page_handoffs_router,
    guidance_router,
    backup_key_router,
    bawthub_auth_secrets_router,
    bot_secrets_list_router,
    bot_secrets_read_router,
    internal_connections_router,
    live_voice_options_router,
    live_voice_router,
    admin_gates_router,
    bug_report_drafts_router,
    bug_reports_router,
    auth_observations_router,
]

__all__ = ["all_routers"]
