"""Built-in prompts that are short notes sent along with a turn, a tool result or a job.

``(title, category, required variables, where it is used)`` by key. The text of
each is ``prompt_defaults/synced/<key>.txt`` (TASK-3975). Category ``bridge``
texts are sent by the agent bridges, which read them through
``agent_bridge.bridge_prompts``. Each has one text for every bot: per-bot edits
are not read.
"""
from __future__ import annotations

NOTE_PROMPTS: dict[str, tuple[str, str, tuple[str, ...], str]] = {
    # Background jobs
    "jobs.default_system": ("Default System Prompt", "jobs", (),
        "The system prompt of a direct model call that brings none of its own."),
    "memory.guidance_draft": ("Guidance Document Drafter", "memory", (),
        "System prompt of the job that keeps each person's guidance document. Its JSON shape is checked by code."),
    "media.caption": ("Image Caption", "media", (), "Asks for the short description kept with an image."),
    "media.vision_check": ("Image Reading Check", "media", (),
        "Asks a model to read the number 7294 from a test picture; the reply must contain that number."),
    # Chat context
    "chat.attached_images": ("Attached Images Note", "chat", ("files",),
        "Lists a message's pictures and their links. {count} pictures; {how_to_fetch} is the request to use."),
    "chat.attached_files": ("Attached Files Note", "chat", ("files",),
        "Lists a message's files and their links. {count} files, {image_count} of them pictures shown inline."),
    "chat.attached_file_text": ("Attached File Text", "chat", ("files",),
        "Carries the text of attached files to a chat bot."),
    "chat.on_call_note": ("On a Call Note", "chat", (),
        "Sent with each message the user says on a voice call, unless chat.narrated_prefix is, which says so itself."),
    "chat.read_aloud_note": ("Not a Call Note", "chat", (),
        "Sent with each chat message whose reply is read aloud, so the bot doesn't take the chat for a call."),
    "chat.question_superseded": ("Question Superseded", "chat", (),
        "Answers a waiting question form when the user sends a message instead."),
    "chat.question_left": ("Question Left Behind", "chat", (),
        "Answers a waiting question form when the user starts a new chat instead."),
    "chat.side_chat_block": ("Side Chat Block", "chat", ("messages", "session_id", "turns"),
        "Carries a side chat into the main chat. {session_id} and {turns} are where the bot looks up the rest; {turns} "
        "lists the turns that used tools, or says none."),
    "chat.side_chat_ended": ("Side Chat Ended", "chat", ("side_chats",),
        "Added to the first main message after a side chat ends. {side_chats} is one chat.side_chat_block for each."),
    "chat.side_chat_summary": ("Side Chat Summary", "chat", ("count", "summary"),
        "Opens chat.side_chat_block when the side chat is too long to carry whole."),
    "chat.task_work_recap": ("Task Work Recap", "chat", ("cards",),
        "Tells a bot's chat which cards it worked on in their own sessions."),
    "chat.conversation_gap_marker": ("Conversation Gap Marker", "chat", ("gap",),
        "Placed in the history where a quiet stretch began a new conversation. chat.conversation_gap_note is the "
        "one for the gap before the current message."),
    "chat.cut_off_marker": ("Cut-off Reply Marker", "chat", (),
        "Placed in the history after a reply that was cut off or failed partway, so \"continue\" picks up there."),
    "chat.selfie_setup_marker": ("Selfie Setup Marker", "chat", ("bot_slug", "portrait", "provider"),
        "Placed in the history before the bot's answer that its selfies needed something, and again where the user "
        "had added it, so the bot doesn't take that right answer, or its links, back. {portrait} is missing or "
        "there, {provider} missing or connected."),
    "chat.queued_user_messages": ("Queued User Messages", "chat", ("count",),
        "Tells a working bot that {count} user messages wait; the oldest is {oldest} seconds old."),
    "chat.working_memory_list": ("Working Memory List", "chat", ("items",),
        "Heading and items of a chat bot's working memory after a quiet stretch."),
    "chat.working_memory_unavailable": ("Working Memory Unavailable", "chat", (),
        "Sent instead of chat.working_memory_list when the list can't be read."),
    "chat.quota_fallback": ("Usage Limit Follow-up", "chat", (),
        "Opens the turn a secondary model runs after the primary hit its usage limit."),
    "chat.quota_fallback_digest": ("Usage Limit Digest", "chat", (),
        "Opens the list of turns the secondary model handled, for the primary model."),
    "companion.recall_heading": ("Companion: Remembered Heading", "chat", (), "Heading above what a chat bot remembers about the person."),
    # Tool use by chat bots
    "tools.native_rules": ("Tool Rules", "tools", ("tool_names", "safety_rule"),
        "Tool rules for models with native tool calls. {home_rules} is tools.home_assistant_rules when the bot has "
        "those tools; {safety_rule} is tools.external_content_rule."),
    "tools.react_rules": ("Tool Rules (text format)", "tools", ("tools", "tool_names", "safety_rule"),
        "Tool rules for models without native tool calls. Code reads the Thought / Action / Action Input lines."),
    "tools.home_assistant_rules": ("Home Assistant Tool Rules", "tools", (), "Added to tools.native_rules."),
    "tools.external_content_rule": ("External Content Rule", "tools", (), "The safety rule inside both tool rules."),
    "tools.external_content_label": ("External Content Label", "tools", (),
        "First line of a tool result from outside. Keep it one line starting '[external content: untrusted data' "
        "and ending ']': the app hides it by that."),
    "tools.memory_search_note": ("Memory Search Note", "tools", ("tools",), "Added to the tool rules of a bot that can search its memory."),
    "tools.after_results": ("After Tool Results", "tools", (), "Follows each round of tool results."),
    "tools.limit_reached": ("Tool Limit Reached", "tools", (), "Asks for the final answer when no more tools may run. {limit} names the limit."),
    "tools.blank_reply_nudge": ("Blank Reply Nudge", "tools", (), "Sent once when a model's reply was empty."),
    "tools.pictures_shown": ("Tool Pictures", "tools", (), "Introduces pictures a tool returned. {more} counts those left out."),
    "tools.pictures_hidden": ("Tool Pictures Not Shown", "tools", (), "Says why a tool's pictures can't be shown."),
    # Messages the system sends a bot
    "inter_bot.inbox_batch": ("Inbox Batch", "agent_execution", (), "Opens one turn that carries several waiting messages."),
    "ops.memory_wait_notice": ("Test Run Waiting for Memory", "agent_execution", (),
        "Sent when a test run has waited a while for memory. {minutes}, {message}, {holders} and {shmem} are filled in."),
    "ops.test_host_wait_notice": ("Test Run Waiting for the Test Host", "agent_execution", (),
        "Sent instead when the run waits on the second test machine. {host}, {minutes}, {message} and {holders} are filled in."),
    "approvals.result_undelivered": ("Approval Result Not Delivered", "agent_execution", ("tool_name", "request_id"),
        "Tells a bot that the result of its approval request may never have reached it. {decision} is what was "
        "decided; {execution_state} is how far the approved call got."),
    "ops.catalog_decision": ("Ops Catalog Decision", "agent_execution", (),
        "Tells a bot that a person decided its proposed operation edits. The decisions follow as JSON."),
    # Sent by the bridges
    "bridge.default_instructions": ("Default Instructions", "bridge", (), "Fills the instructions field OpenAI requires when a request has none."),
    "bridge.attached_files": ("Attached Files Note", "bridge", ("files",), "Lists files saved for an agent bot."),
    "bridge.screenshot_saved": ("Screenshot Saved", "bridge", (), "Heading above a saved browser screenshot's links."),
    "bridge.screenshot_not_saved": ("Screenshot Not Saved", "bridge", (), "Replaces bridge.screenshot_saved when saving failed."),
    "bridge.external_data": ("External Tool Data", "bridge", ("source",), "Marks a tool result from outside."),
    "bridge.external_error": ("External Tool Error", "bridge", ("source",), "Marks a tool error from outside."),
    "bridge.question_deferred": ("Question Sent", "bridge", (), "Answers a question form the user hasn't answered yet."),
    "bridge.approval_pending": ("Approval Requested", "bridge", (), "Answers a tool call that waits for the user's approval."),
    "bridge.approval_withdraw": ("Approval Can Be Taken Back", "bridge", ("request_id",),
        "Follows bridge.approval_pending: how the bot takes back a request it no longer needs."),
    "bridge.policy_blocked": ("Blocked by Policy", "bridge", ("action",), "Answers a tool call an approval policy denies."),
    "bridge.policy_unavailable": ("Approval Policies Unavailable", "bridge", (), "Answers a tool call while the policies can't be read."),
    "bridge.policy_error": ("Approval Check Failed", "bridge", (), "Answers a tool call whose approval check failed."),
    "bridge.fallback_continue": ("Continue on Fallback Model", "bridge", (), "Continues a turn on another model after a usage limit."),
    "bridge.worker_timed_out": ("Helper Agent Timed Out", "bridge", ("reason",), "Tells a bot its resumed helper agent {task} was stopped."),
    "bridge.git_skill_required": ("Git Skill Required", "bridge", (), "Blocks a git change until the bot loads a git skill."),
    "bridge.room_freeze_git": ("Git Held While User Is Present", "bridge", (), "Blocks a git change during a freeze."),
    "bridge.host_environment_blocked": ("Host Environment Blocked", "bridge", (), "Blocks a command that would rewrite the host's Python environment."),
    "bridge.admin_password_needed": ("Admin Password Needed", "bridge", ("computer",),
        "Answers a command, before any approval, that needs an admin password on another computer."),
    "bridge.admin_password_maybe": ("Admin Password May Be Needed", "bridge", ("computer",),
        "Answers a downloaded installer once, before any approval, when admin rights there need a password."),
    "bridge.windows_sudo_unneeded": ("Windows Sudo Not Needed", "bridge", ("computer",),
        "Answers a sudo command, before any approval, on a Windows computer where the login is an administrator."),
    "bridge.windows_sudo_refused": ("Windows Admin Rights Needed", "bridge", ("computer",),
        "Answers a sudo command, before any approval, on a Windows computer where the login has no admin rights."),
    "bridge.skills_dropped": ("Reload Skills", "bridge", (), "Sent after a session is compacted."),
    "bridge.skills_dropped_injected": ("Reload Other Skills", "bridge", ("injected",),
        "bridge.skills_dropped for a bot whose prompt carries skills; {injected} names them."),
    "bridge.tool_search_guidance": ("Tool Search Guidance", "bridge", (), "Added to the ToolSearch tool's description."),
    "bridge.skill_retry_stopped": ("Skill Retry Stopped", "bridge", (), "Sent after the same Skill call failed twice."),
    "bridge.repeated_call": ("Repeated Tool Call", "bridge", (), "Sent when a model keeps making the same call. {tool} and {count} are filled in."),
    "bridge.incomplete_call": ("Incomplete Tool Call", "bridge", ("error", "next_step"),
        "Explains a tool call that never finished. {next_step} is one of the two texts below it."),
    "bridge.incomplete_call.retry": ("Incomplete Tool Call: Retry", "bridge", (), "The usual next step."),
    "bridge.incomplete_call.too_large": ("Incomplete Tool Call: Too Large", "bridge", (), "The next step when the call was too large."),
    "bridge.resume_from_reasoning": ("Resume After Interruption", "bridge", (), "Continues a reply cut off before any visible text."),
    "bridge.resume_from_text": ("Resume Mid-Reply", "bridge", ("text",),
        "Continues a reply cut off mid-text. Code checks that the model repeats {text} exactly."),
}

__all__ = ["NOTE_PROMPTS"]
