"""The voices a live speech model can speak with on calls (TASK-4655).

OpenAI has no endpoint that lists them, so this follows its guide:
https://developers.openai.com/api/docs/guides/live-conversations. A voice added
here also needs its sample in BawtHub (``frontend/public/voice-samples/openai-live``).
"""
from __future__ import annotations

from dataclasses import dataclass

#: The model a bot switched to a live voice gets.
MODEL = "gpt-live-1.2"
DEFAULT_VOICE = "marin"


@dataclass(frozen=True)
class Voice:
    id: str
    name: str
    language: str = ""
    region: str = ""
    presentation: str = ""


VOICES: tuple[Voice, ...] = (
    # The guide doesn't describe Marin; her sample's pitch is clearly a woman's.
    Voice(DEFAULT_VOICE, "Marin", presentation="feminine"),
    Voice("pearl", "Pearl", "English", "Australian", "feminine"),
    Voice("quartz", "Quartz", "English", "Australian", "feminine"),
    Voice("ripple", "Ripple", "English", "Australian", "masculine"),
    Voice("halo", "Halo", "English", "British", "feminine"),
    Voice("vesper", "Vesper", "English", "British", "masculine"),
    Voice("beacon", "Beacon", "English", "Filipino", "masculine"),
    Voice("aabha", "Aabha", "English", "Indian", "feminine"),
    Voice("willow", "Willow", "English", "Irish", "feminine"),
    Voice("stone", "Stone", "English", "Irish", "masculine"),
    Voice("gleam", "Gleam", "English", "North American", "feminine"),
    Voice("meridian", "Meridian", "English", "North American", "masculine"),
    Voice("delta", "Delta", "English", "Southern U.S.", "feminine"),
    Voice("cinder", "Cinder", "English", "Southern U.S.", "masculine"),
    Voice("yomna", "Yomna", "Arabic", "Egyptian", "feminine"),
    Voice("nader", "Nader", "Arabic", "Egyptian", "masculine"),
    Voice("bailin", "Bailin", "Chinese (Mandarin)", "", "feminine"),
    Voice("tanyang", "Tanyang", "Chinese (Mandarin)", "", "masculine"),
    Voice("brise", "Brise", "French", "", "feminine"),
    Voice("sillage", "Sillage", "French", "", "masculine"),
    Voice("nuri", "Nuri", "German", "", "feminine"),
    Voice("juni", "Juni", "German", "", "feminine"),
    Voice("flitz", "Flitz", "German", "", "masculine"),
    Voice("nira", "Nira", "Hindi", "", "feminine"),
    Voice("harema", "Harema", "Japanese", "", "feminine"),
    Voice("shida", "Shida", "Japanese", "", "masculine"),
    Voice("noeul", "Noeul", "Korean", "", "feminine"),
    Voice("sandeul", "Sandeul", "Korean", "", "masculine"),
    Voice("bossa", "Bossa", "Portuguese", "Brazilian", "feminine"),
    Voice("tempo", "Tempo", "Portuguese", "Brazilian", "masculine"),
    Voice("calandria", "Calandria", "Spanish", "Argentine", "feminine"),
    Voice("compas", "Compás", "Spanish", "Argentine", "masculine"),
    Voice("hornero", "Hornero", "Spanish", "Argentine", "masculine"),
    Voice("luciernaga", "Luciérnaga", "Spanish", "Mexican", "feminine"),
    Voice("destello", "Destello", "Spanish", "Mexican", "masculine"),
    Voice("senda", "Senda", "Spanish", "Spain", "feminine"),
    Voice("lino", "Lino", "Spanish", "Spain", "masculine"),
    Voice("yaz", "Yaz", "Turkish", "", "feminine"),
    Voice("orkun", "Orkun", "Turkish", "", "masculine"),
)
VOICE_IDS: tuple[str, ...] = tuple(voice.id for voice in VOICES)
