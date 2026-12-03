# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""5-Agent House Council: turn-by-turn local Gemma group chat with plain-code actuation.

Five role-based agents (`Host`, `Security`, `Energy`, `Weather`, `Lights`) take
turns on a single loaded Gemma 4 E4B runner. Each agent sees only its own
private sensor slice plus the group chat transcript so far, replies in plain
English (or emits `PASS` when its domain is irrelevant), and never touches
hardware directly — plain code parses `Lights`'s intent, calls the local
Philips Hue bridge, and reads bulb state back to verify.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
import time
from typing import Any, AsyncIterator, Callable, Dict, List, Mapping, Optional, Sequence
import unicodedata

from gembassy.engine.hardware import detect_system_info
from gembassy.engine.llm_runner import (
    BaseLLMRunner,
    LLMConfig,
    LLMResponse,
)
from gembassy.integrations.hue import (
    HUE_CT_DAYLIGHT_MIREDS,
    HUE_CT_WARM_MIREDS,
    PhilipsHueBridge,
    actuate_lights,
)
from gembassy.orchestrator.scenarios import (
    AGENT_BY_NAME,
    AGENT_SPECS,
    DEFAULT_SCENARIO_ID,
    HouseState,
    fill_resident,
    get_scenario,
    resident_chat_label,
    resident_ref,
)

logger = logging.getLogger("gembassy.orchestrator.council")

PASS_TOKEN = "PASS"

# Greedy decoding avoids low-probability token corruption while keeping turns
# fast and deterministic; repetition penalty is disabled (1.0) so agents are
# not penalized for repeating household nouns.
LIVE_TEMPERATURE = 0.0
LIVE_TOP_P = 0.9
LIVE_TOP_K = 0
LIVE_MAX_TOKENS = 60
LIVE_REPETITION_PENALTY = 1.0

RETRY_TIERS = (
    {"temperature": 0.3, "top_k": 30},
    {"temperature": 0.5, "top_k": 40},
)

STYLE_RULES = """
HOW YOU MUST WRITE:
- You are texting in a household group chat. Write like a real person.
- Plain, casual English. Contractions are welcome. No corporate or assistant tone.
- NEVER output JSON, key-value pairs, bullet points, markdown, or code fences.
- NEVER prefix your message with your own name or role label.
- NEVER use stage directions, asterisks, or quotation marks around your message.
- Say your piece once and stop. Keep it to one short paragraph.
""".strip()


def _specialist_instruction(area_description: str, is_lights: bool = False) -> str:
    """Build the relevance-gated instruction for a specialist agent turn."""
    action_note = (
        " If a lighting change helps, say clearly whether you are setting the "
        "lights to full daylight, brightening them, or turning lights off."
        if is_lights
        else ""
    )
    who = resident_ref()
    return (
        f"Look at {who}'s message and the chat so far. Decide whether anything in "
        f"{area_description} has an active conflict, risk, or helpful action to "
        f"take for what {who} just said.{action_note}\n"
        f"- If there is a real issue to flag or action to take (or {who} directly "
        f"asked about your area), reply with one short, natural message.\n"
        f"- If everything in your area is already calm, idle, or routine and needs "
        f"no change for THIS message, reply with exactly: {PASS_TOKEN}\n"
        f"Do not invent facts beyond your private data, and do not give status "
        f"updates when nothing needs attention. Answering '{PASS_TOKEN}' is "
        f"better than saying something unnecessary."
    )


@dataclass
class AgentTurn:
    """Prompt composition and sensor isolation for a single agent turn."""

    agent: str
    role: str
    persona: str
    instruction: str
    private_data: Dict[str, str] = field(default_factory=dict)
    word_limit: int = 25
    skippable: bool = True

    def build_system_prompt(self) -> str:
        """Compose persona, isolated private data feed, and shared style rules."""
        blocks = [self.persona.strip()]
        if self.private_data:
            feed_lines = [f"- {k}: {v}" for k, v in self.private_data.items()]
            blocks.append(
                "PRIVATE DATA ONLY YOU CAN SEE (your own sensors and feeds):\n"
                + "\n".join(feed_lines)
                + "\n\nTreat this as something you can see directly. Mention only "
                "what matters naturally, and never quote raw field keys."
            )
        blocks.append(STYLE_RULES)
        return "\n\n".join(blocks)

    def build_prompt(
        self,
        user_message: str,
        transcript: List[Dict[str, str]],
    ) -> str:
        """Compose the visible group chat transcript plus this agent's turn instruction."""
        lines = [f"{resident_chat_label()}: {user_message}"]
        for entry in transcript:
            lines.append(f"{entry['agent']}: {entry['content']}")
        chat_log = "\n".join(lines)
        return (
            f"This is the household group chat so far:\n\n{chat_log}\n\n"
            f"You are {self.agent}. {self.instruction.strip()}\n"
            f"Reply with a single message of under {self.word_limit} words."
        )


def build_council_turns(
    state: HouseState,
    user_message: str = "",
) -> List[AgentTurn]:
    """Build the 5 isolated agent turns (`Host`, `Security`, `Energy`, `Weather`, `Lights`)."""
    del user_message  # Every agent reads the resident message directly from the chat transcript.
    turns: List[AgentTurn] = []
    for spec in AGENT_SPECS:
        private_slice = state.private_data_for(spec.name)
        if spec.name == "Host":
            who = resident_ref()
            instruction = (
                f"Respond briefly to what {who} just said, mention calendar timing "
                f"only if it directly relates to {who}'s message, and ask if any "
                "house agent sees an issue in the way."
            )
            skippable = False
        else:
            instruction = _specialist_instruction(
                spec.area_description,
                is_lights=(spec.name == "Lights"),
            )
            skippable = True

        turns.append(
            AgentTurn(
                agent=spec.name,
                role=spec.role,
                persona=fill_resident(spec.persona),
                instruction=instruction,
                private_data=private_slice,
                word_limit=spec.word_limit,
                skippable=skippable,
            )
        )
    return turns


# ---------------------------------------------------------------------------
# PASS gating & OS-independent Unicode-safe output scrubber
# ---------------------------------------------------------------------------


def _is_pass(text: str) -> bool:
    """Return True when an agent declined to contribute (`PASS`)."""
    if not text:
        return False
    stripped = text.strip().strip(".!,:;\"'()[]{}").upper()
    if stripped == PASS_TOKEN:
        return True
    words = stripped.split()
    return PASS_TOKEN in words and len(words) <= 4


_THOUGHT_CHANNEL_RE = re.compile(
    r"<\|channel>thought.*?<channel\|>",
    re.DOTALL | re.IGNORECASE,
)
_SPECIAL_TOKEN_RE = re.compile(
    r"<\s*(?:unused\d*|pad|eos|bos|start_of_turn|end_of_turn|\|[^<>]{1,32}\||0x[0-9A-Fa-f]+)\s*>",
    re.IGNORECASE,
)
_ANGLE_TOKEN_RE = re.compile(r"<[^<>\s]{1,28}>")

# Known valid mixed-case tech suffixes (e.g. OpenAI, LiteRT, FastAPI, macOS).
_TECH_CAMEL_SUFFIXES = frozenset(
    {
        "AI", "API", "CLI", "CPU", "DNS", "GB", "GHz", "GPU", "GUI", "HTML",
        "HTTP", "HTTPS", "ID", "IO", "IP", "JSON", "KB", "LAN", "LED", "LM",
        "MB", "MHz", "MLX", "NPU", "NVMe", "OS", "PC", "PDF", "PNG", "QAT",
        "RAM", "REST", "RGB", "ROM", "RPC", "RT", "SDK", "SIMD", "SQL", "SSE",
        "SSH", "SSL", "TB", "TCP", "TLS", "TPU", "TV", "UDP", "UI", "URI",
        "URL", "USB", "UTF", "VLM", "VRAM", "WAN", "XML", "YAML",
    }
)
_MIDWORD_CAPS_RE = re.compile(r"\b[a-z]{2,}([A-Z]{2,})\b")

# Structural BPE/quantization token-fusion detectors:
# - _FUSED_CONSONANT_TAIL_RE catches malformed subword suffixes like "yourandr"
# - _REPEATED_CHAR_RE catches degenerate 4+ identical letter runs ("llll") without flagging "10000" or spaces
# - _CONSONANT_RUN_RE catches 7+ consecutive ASCII consonants without vowels/y
_FUSED_CONSONANT_TAIL_RE = re.compile(r"\b[a-z]{3,}[bcdfghjklmnpqrstvwxz]{2}r\b")
_REPEATED_CHAR_RE = re.compile(r"([^\W\d_])\1{3,}", re.IGNORECASE)
_CONSONANT_RUN_RE = re.compile(r"[bcdfghjklmnpqrstvwxz]{7,}", re.IGNORECASE)

_LEADING_LABEL_RE = re.compile(
    r"^\s*(?:\*\*)?(?:host|security|energy|weather|lights)"
    r"(?:\s*[·\-]\s*[^:\n]{1,30}|\s*\([^)]*\))?(?:\*\*)?\s*[:\-\u2013]\s*",
    re.IGNORECASE,
)


def _strip_disallowed_chars(text: str) -> str:
    """Keep all printable Unicode letters, digits, punctuation, symbols, and spaces."""
    out: List[str] = []
    for ch in text:
        if ch in (" ", "\t", "\n"):
            out.append(" ")
            continue
        if ch == "\ufffd":
            continue
        cat = unicodedata.category(ch)
        if cat[0] in ("L", "M", "N", "P", "S") or cat == "Zs":
            out.append(ch)
    return "".join(out)


_SCRIPT_NAMES = ("CJK", "HIRAGANA", "KATAKANA", "HANGUL", "CYRILLIC", "ARABIC", "DEVANAGARI", "THAI")
_INTRAWORD_ASCII_RE = re.compile(r"[A-Za-z]{3,}([^\x00-\x7F]+)")


def _is_foreign_script_letter(ch: str) -> bool:
    if not ch.isalpha():
        return False
    name = unicodedata.name(ch, "")
    return any(script in name for script in _SCRIPT_NAMES)


def _has_unexpected_script_leak(text: str) -> bool:
    """Detect stray non-Latin BPE tokens fused directly onto ASCII words in Latin prose."""
    latin_letters = 0
    foreign_letters = 0
    for ch in text:
        if not ch.isalpha():
            continue
        if "LATIN" in unicodedata.name(ch, ""):
            latin_letters += 1
        elif _is_foreign_script_letter(ch):
            foreign_letters += 1
    if latin_letters < 15 or not (1 <= foreign_letters <= 3):
        return False
    for match in _INTRAWORD_ASCII_RE.finditer(text):
        if any(_is_foreign_script_letter(ch) for ch in match.group(1)):
            return True
    return False


def looks_corrupted(raw: str) -> bool:
    """Detect degenerate model output (sentinel leaks, control noise, fused subwords)."""
    if not raw or not raw.strip():
        return True
    without_thought = _THOUGHT_CHANNEL_RE.sub("", raw).strip()
    if not without_thought:
        return True
    if "\ufffd" in without_thought:
        return True
    if any(
        unicodedata.category(ch) in ("Cc", "Cs", "Co") and ch not in "\n\r\t"
        for ch in without_thought
    ):
        return True
    if _SPECIAL_TOKEN_RE.search(without_thought):
        return True
    for match in _MIDWORD_CAPS_RE.finditer(without_thought):
        if match.group(1) not in _TECH_CAMEL_SUFFIXES:
            return True
    if _FUSED_CONSONANT_TAIL_RE.search(without_thought):
        return True
    if _REPEATED_CHAR_RE.search(without_thought):
        return True
    if _CONSONANT_RUN_RE.search(without_thought):
        return True
    if _has_unexpected_script_leak(without_thought):
        return True
    return False


def clean_agent_text(raw: str, word_limit: int = 25) -> str:
    """Normalize a raw completion into a clean single-paragraph group-chat message."""
    text = (raw or "").strip()
    text = _THOUGHT_CHANNEL_RE.sub(" ", text)
    text = _SPECIAL_TOKEN_RE.sub(" ", text)
    text = _ANGLE_TOKEN_RE.sub(" ", text)

    # Strip fenced blocks (` ```lang\n ... ``` ` or inline ` ``` ... ``` `) cleanly.
    text = re.sub(r"```[a-zA-Z0-9_-]*\s*\n", " ", text)
    text = text.replace("```", " ").replace("**", "").replace("*", "").replace("`", "")

    text = _LEADING_LABEL_RE.sub("", text.strip())
    text = _strip_disallowed_chars(text)
    text = " ".join(text.split())

    if len(text) >= 2 and text[0] in "\"'\u201c\u201d" and text[-1] in "\"'\u201c\u201d":
        text = text[1:-1].strip()
    text = _LEADING_LABEL_RE.sub("", text).strip()

    words = text.split()
    hard_cap = word_limit + 12
    if len(words) > hard_cap:
        truncated = " ".join(words[:hard_cap])
        boundary = max(truncated.rfind("."), truncated.rfind("!"), truncated.rfind("?"))
        text = truncated[: boundary + 1] if boundary > 20 else truncated.rstrip(",;:") + "."

    return text.strip()


# ---------------------------------------------------------------------------
# Plain-code light actuation & simulated house-state updates
# ---------------------------------------------------------------------------

_CLAUSE_SPLIT_RE = re.compile(
    r"(?:[!?;,.\u2014\u2013]"
    r"|\s+-\s+"
    r"|\s+(?:but|while|though|although|whereas)\s+"
    r"|\s+and\s+(?=(?:keep|keeping|leave|leaving|stay|staying|remain|remaining|"
    r"turn|turning|switch|switching|set|setting|shut|shutting|dim|dimming|"
    r"brighten|brightening|hallway|porch|patio|exterior|not\b|no\b|never\b|"
    r"i\b|we\b|don't|won't|can't|isn't|aren't)))",
    re.IGNORECASE,
)

_CONVERSATIONAL_NO_RE = re.compile(
    r"\bno\s+(?:problem|worries|trouble|issue|issues|sweat|doubt)\b",
    re.IGNORECASE,
)

_NEGATED_OR_UNCHANGED_CLAUSE_RE = re.compile(
    r"\b(?:not|no|never|neither|without|"
    r"won't|don't|didn't|doesn't|isn't|aren't|wasn't|weren't|can't|cannot|shouldn't|wouldn't|"
    r"keep|keeping|leave|leaving|stay|staying|remain|remaining)\b",
    re.IGNORECASE,
)

_PRIMARY_LIGHT_ZONE_RE = re.compile(
    r"\b(?:office|desk|desks|workspace|bed|all|every|everything|indoor|house|main)\b",
    re.IGNORECASE,
)
_PERIPHERAL_LIGHT_ZONE_RE = re.compile(
    r"\b(?:hallway|porch|patio|exterior|outside|garden)\b",
    re.IGNORECASE,
)

_LIGHTS_OFF_PHRASES = (
    "lights off",
    "lamps off",
    "desks off",
    "lights are off",
    "turning off",
    "turn off",
    "switching off",
    "switch off",
    "shutting the lights",
    "shutting off",
    "shut off",
    "shut the lights",
    "kill the lights",
    "killing the lights",
    "going dark",
    "lights out",
)

_LIGHTS_OFF_PATTERN = re.compile(
    r"\b(?:turn|turning|switch|switching|shut|shutting)\b[^.!?]*\boff\b"
)

_LIGHTS_DAYLIGHT_PHRASES = (
    "full daylight",
    "daylight",
    "cool white",
    "6500k",
)

_LIGHTS_BRIGHT_PHRASES = (
    "100%",
    "full brightness",
    "brighten",
    "brightening",
    "lights on",
    "turning on",
    "turn on",
    "switching on",
)

_LIGHTS_WARM_DIM_PHRASES = (
    "dimming",
    "dimmed",
    "dim the",
    "warm glow",
    "warm white",
    "2700k",
)

_LIGHT_INTENT_PAYLOADS: Dict[str, Dict[str, Any]] = {
    "off": {
        "intent": "off",
        "on": False,
        "brightness": None,
        "color_temp": None,
        "state_summary": "Office Desks: OFF; Office Bed: OFF; Hallway: OFF",
    },
    "daylight": {
        "intent": "daylight",
        "on": True,
        "brightness": 254,
        "color_temp": HUE_CT_DAYLIGHT_MIREDS,
        "state_summary": (
            "Office Desks: ON at 100% daylight (6500K); "
            "Office Bed: ON at 100% daylight (6500K); Hallway: OFF"
        ),
    },
    "bright": {
        "intent": "bright",
        "on": True,
        "brightness": 254,
        "color_temp": None,
        "state_summary": (
            "Office Desks: ON at 100% brightness; "
            "Office Bed: ON at 100% brightness; Hallway: OFF"
        ),
    },
    "warm_dim": {
        "intent": "warm_dim",
        "on": True,
        "brightness": 64,
        "color_temp": HUE_CT_WARM_MIREDS,
        "state_summary": (
            "Office Desks: ON at 25% warm (2700K); "
            "Office Bed: ON at 25% warm (2700K); Hallway: OFF"
        ),
    },
}


def _classify_light_clause(clause: str) -> Optional[str]:
    lowered = _CONVERSATIONAL_NO_RE.sub("", clause.lower()).strip()
    if not lowered or _NEGATED_OR_UNCHANGED_CLAUSE_RE.search(lowered):
        return None
    if any(p in lowered for p in _LIGHTS_DAYLIGHT_PHRASES):
        return "daylight"
    if any(p in lowered for p in _LIGHTS_OFF_PHRASES) or _LIGHTS_OFF_PATTERN.search(lowered):
        return "off"
    if any(p in lowered for p in _LIGHTS_WARM_DIM_PHRASES):
        return "warm_dim"
    if any(p in lowered for p in _LIGHTS_BRIGHT_PHRASES):
        return "bright"
    return None


def parse_lights_intent(text: str) -> Optional[Dict[str, Any]]:
    """Parse `Lights`'s plain-English reply clause-by-clause for hardware actuation intent."""
    if not text or _is_pass(text):
        return None

    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(text) if c and c.strip()]
    best_intent: Optional[str] = None
    best_score = -10

    for idx, clause in enumerate(clauses):
        intent_key = _classify_light_clause(clause)
        if intent_key is None:
            continue
        score = 10 - idx
        if _PRIMARY_LIGHT_ZONE_RE.search(clause):
            score += 20
        elif _PERIPHERAL_LIGHT_ZONE_RE.search(clause):
            score -= 15
        if score > best_score:
            best_score = score
            best_intent = intent_key

    if best_intent is None:
        return None
    return dict(_LIGHT_INTENT_PAYLOADS[best_intent])


_CAMERA_REPORT_TERMS = (
    "camera",
    "frame",
    "footage",
    "clip",
    "walked",
    "walking",
    "carrying",
    "carried",
    "spotted",
    "ball",
    "exercise",
)
_SKILL_STOPWORDS = frozenset(
    {
        "across", "along", "around", "before", "behind", "between", "camera",
        "comes", "from", "into", "just", "near", "nobody", "nothing", "other",
        "outside", "person", "seen", "side", "someone", "their", "them",
        "there", "these", "they", "through", "view", "with",
    }
)


def _security_turn_reports_camera(text: str, state: HouseState) -> bool:
    """Return True only when Security's turn actually reports a camera skill sighting."""
    skills_sec = state.sections.get("skills")
    if not skills_sec or not text:
        return False
    lowered = text.lower()
    if any(term in lowered for term in _CAMERA_REPORT_TERMS):
        return True
    obs_text = " ".join(str(v) for v in skills_sec.values()) if isinstance(skills_sec, dict) else str(skills_sec)
    obs_words = {
        w
        for w in re.findall(r"[a-z]{4,}", obs_text.lower())
        if w not in _SKILL_STOPWORDS
    }
    turn_words = set(re.findall(r"[a-z]{4,}", lowered))
    return len(obs_words & turn_words) >= 2


_ACTIVE_LOCK_VERB_RE = re.compile(r"\b(?:lock|locking|arm|arming)\b")
_PAST_LOCK_VERB_RE = re.compile(r"\b(?:locked|armed)\b")
_FIRST_PERSON_SUBJECT_RE = re.compile(r"\b(?:i|i've|i'd|we|we've|just)\b")
_CLAUSE_INITIAL_PAST_LOCK_RE = re.compile(
    r"^\s*(?:(?:and|then|also)\s+)?(?:locked|armed)\s+(?:the|all|both|every|it|up|everything)\b"
)
_PASSIVE_STATE_AUX = frozenset(
    {
        "is", "are", "was", "were", "be", "been", "stay", "stays", "stayed",
        "remain", "remains", "remained", "already", "still",
    }
)
_LOCK_NEGATION_WORDS = frozenset(
    {
        "not", "no", "never", "unable", "without", "isn't", "aren't", "wasn't",
        "weren't", "don't", "didn't", "doesn't", "won't", "can't", "cannot",
        "couldn't", "shouldn't", "wouldn't", "haven't", "hasn't",
    }
)
_LOCK_NEGATION_WINDOW = 3
_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]*")


def _security_affirms_lock_or_arm(text: str) -> bool:
    """Return True only if Security states it is locking or arming something.

    Questions ("Want me to lock it?"), negated mentions ("the door isn't
    locked", "I can't lock it remotely"), and passive status descriptions
    ("Doors are locked, pausing the download") do not count.
    """
    normalized = text.lower().replace("\u2019", "'")
    for sentence in _SENTENCE_RE.findall(normalized):
        if sentence.strip().endswith("?"):
            continue
        for clause in _CLAUSE_SPLIT_RE.split(sentence):
            clause_stripped = clause.strip()
            if not clause_stripped:
                continue
            for match in _ACTIVE_LOCK_VERB_RE.finditer(clause_stripped):
                preceding = clause_stripped[: match.start()].split()[-_LOCK_NEGATION_WINDOW:]
                if not _LOCK_NEGATION_WORDS.intersection(preceding):
                    return True
            for match in _PAST_LOCK_VERB_RE.finditer(clause_stripped):
                before_text = clause_stripped[: match.start()]
                preceding = before_text.split()[-_LOCK_NEGATION_WINDOW:]
                if _LOCK_NEGATION_WORDS.intersection(preceding):
                    continue
                if _PASSIVE_STATE_AUX.intersection(preceding[-2:]):
                    continue
                if _FIRST_PERSON_SUBJECT_RE.search(before_text):
                    return True
                if _CLAUSE_INITIAL_PAST_LOCK_RE.search(clause_stripped):
                    return True
    return False


def _apply_specialist_state_updates(
    agent: str,
    content: str,
    state: HouseState,
) -> List[Dict[str, str]]:
    """Update simulated sensor fields when `Security` or `Energy` states an action."""
    changes: List[Dict[str, str]] = []
    lowered = content.lower()

    if agent == "Security":
        if any(w in lowered for w in ("pause", "pausing", "paused", "throttl")) and any(
            w in lowered for w in ("download", "update", "console", "96 gb", "bandwidth")
        ):
            new_val = "Living-room console 96 GB update PAUSED until 4:00 pm"
            state.set_section_value("network", new_val)
            changes.append({"section": "network", "value": new_val})

        if _security_affirms_lock_or_arm(content):
            doors_val = str(state.sections.get("doors_and_alarm", "")).lower()
            has_lock_word = bool(re.search(r"\block(?:s|ed|ing)?\b", lowered))
            has_arm_word = bool(re.search(r"\barm(?:s|ed|ing)?\b", lowered))
            can_lock_door = has_lock_word or has_arm_word
            locks_unlocked_door = "unlocked" in doors_val and can_lock_door
            arms_disarmed_alarm = "disarmed" in doors_val and has_arm_word
            if locks_unlocked_door or arms_disarmed_alarm:
                should_arm_alarm = has_arm_word or "disarmed" not in doors_val
                alarm_status = "ARMED" if should_arm_alarm else "DISARMED"
                new_val = f"Front door LOCKED; side gate closed; night alarm {alarm_status}"
                state.set_section_value("doors_and_alarm", new_val)
                changes.append({"section": "doors_and_alarm", "value": new_val})

    elif agent == "Energy":
        if any(w in lowered for w in ("moved", "moving", "delay", "reschedul", "pushed")) and any(
            w in lowered for w in ("washer", "spin", "7")
        ):
            new_val = "Washer in utility room: spin moved from 3:12 pm to 7:00 pm (off-peak)"
            state.set_section_value("appliances", new_val)
            changes.append({"section": "appliances", "value": new_val})
        elif any(w in lowered for w in ("charge", "charging")) and "battery" in lowered:
            new_val = "Home battery scheduled to charge at 1:00 pm (-1.8p/kWh negative tariff)"
            state.set_section_value("appliances", new_val)
            changes.append({"section": "appliances", "value": new_val})

    return changes


# ---------------------------------------------------------------------------
# Council Turn Execution & Streaming
# ---------------------------------------------------------------------------


def _live_council_config(base: LLMConfig, **extra: Any) -> LLMConfig:
    """Build an isolated per-call `LLMConfig` without mutating shared `runner.config`."""
    overrides: Dict[str, Any] = {
        "temperature": LIVE_TEMPERATURE,
        "max_tokens": LIVE_MAX_TOKENS,
        "top_p": LIVE_TOP_P,
        "top_k": LIVE_TOP_K,
        "repetition_penalty": LIVE_REPETITION_PENALTY,
    }
    overrides.update(extra)
    return replace(base, **overrides)


async def _generate_validated_turn(
    runner: BaseLLMRunner,
    turn: AgentTurn,
    user_message: str,
    transcript: List[Dict[str, str]],
) -> tuple[LLMResponse, float]:
    """Run one forward pass, retrying with slight temperature perturbation if corrupted."""
    system_prompt = turn.build_system_prompt()
    prompt = turn.build_prompt(user_message, transcript)

    started = time.perf_counter()
    greedy_cfg = _live_council_config(runner.config)
    resp = await runner.generate_async(
        prompt=prompt,
        system_prompt=system_prompt,
        config_override=greedy_cfg,
    )
    if not looks_corrupted(resp.content):
        return resp, time.perf_counter() - started

    for tier in RETRY_TIERS:
        retry_cfg = _live_council_config(
            runner.config,
            temperature=tier["temperature"],
            top_k=tier["top_k"],
        )
        resp = await runner.generate_async(
            prompt=prompt,
            system_prompt=system_prompt,
            config_override=retry_cfg,
        )
        if not looks_corrupted(resp.content):
            break

    return resp, time.perf_counter() - started


def _make_turn_event(
    turn: AgentTurn,
    resp: LLMResponse,
    elapsed: float,
    content: str,
    *,
    passed: bool,
    actuation: Optional[Dict[str, Any]] = None,
    state_changes: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """Build the standardized event dictionary yielded for a single council turn."""
    return {
        "agent": turn.agent,
        "role": turn.role,
        "content": content,
        "passed": passed,
        "latency_sec": round(elapsed, 3),
        "ttft_ms": round(resp.time_to_first_token_sec * 1000, 1),
        "tok_sec": round(resp.tokens_per_second, 1),
        "prompt_tokens": resp.prompt_tokens,
        "completion_tokens": resp.completion_tokens,
        "model_name": resp.model_name,
        "backend_name": resp.backend_name,
        "is_simulated": resp.is_simulated,
        "private_data": dict(turn.private_data),
        "actuation": actuation,
        "state_changes": list(state_changes) if state_changes else [],
    }


async def stream_council(
    user_message: str,
    runner: BaseLLMRunner,
    state: Optional[HouseState] = None,
    actuate: bool = True,
    include_passes: bool = True,
    on_turn_start: Optional[Callable[[AgentTurn], None]] = None,
    hue_bridge: Optional[PhilipsHueBridge] = None,
    camera_event: Optional[bool] = None,
) -> AsyncIterator[Dict[str, Any]]:
    """Stream the 5-agent House Council turn-by-turn on a single local Gemma runner.

    Yields a dict for each turn containing `agent`, `role`, `content`, `passed`,
    `latency_sec`, `tok_sec`, `ttft_ms`, `is_simulated`, `actuation`, and
    `state_changes`. Mutates `state` in place when specialists pause downloads,
    reschedule appliances, or actuate lights.
    """
    active_state = state if state is not None else get_scenario(DEFAULT_SCENARIO_ID)
    turns = build_council_turns(active_state, user_message=user_message)
    transcript: List[Dict[str, str]] = []
    security_reported_camera = False

    for turn in turns:
        if on_turn_start is not None:
            on_turn_start(turn)

        resp, elapsed = await _generate_validated_turn(
            runner=runner,
            turn=turn,
            user_message=user_message,
            transcript=transcript,
        )
        cleaned = clean_agent_text(resp.content, word_limit=turn.word_limit)
        passed = bool(turn.skippable and (_is_pass(cleaned) or not cleaned))

        if passed:
            if include_passes:
                yield _make_turn_event(
                    turn=turn,
                    resp=resp,
                    elapsed=elapsed,
                    content=PASS_TOKEN,
                    passed=True,
                )
            continue

        if not cleaned:
            cleaned = "On it."

        actuation: Optional[Dict[str, Any]] = None
        state_changes: List[Dict[str, str]] = []

        if turn.agent == "Lights":
            intent = parse_lights_intent(cleaned)
            if intent is not None:
                if actuate:
                    actuation = await asyncio.to_thread(
                        actuate_lights,
                        on=intent["on"],
                        brightness=intent["brightness"],
                        color_temp=intent["color_temp"],
                        bridge=hue_bridge,
                    )
                if not actuate or (actuation and actuation.get("ok")):
                    summary = intent["state_summary"]
                    if actuation and actuation.get("ct_fallback"):
                        summary = (
                            "Office Desks: ON at 100% brightness; "
                            "Office Bed: ON at 100% brightness; Hallway: OFF"
                        )
                    active_state.set_section_value("lights", summary)
                    state_changes.append({"section": "lights", "value": summary})
        else:
            state_changes.extend(
                _apply_specialist_state_updates(turn.agent, cleaned, active_state)
            )
            if turn.agent == "Security" and camera_event is not False:
                if camera_event is True or _security_turn_reports_camera(cleaned, active_state):
                    security_reported_camera = True

        transcript.append({"agent": turn.agent, "content": cleaned})

        yield _make_turn_event(
            turn=turn,
            resp=resp,
            elapsed=elapsed,
            content=cleaned,
            passed=False,
            actuation=actuation,
            state_changes=state_changes,
        )

    # When Security reports a local camera skill observation, give Host one
    # concise reaction turn so Host can connect what Security saw to the
    # household calendar while keeping strict private-data isolation.
    if security_reported_camera:
        host_spec = AGENT_BY_NAME["Host"]
        followup_turn = AgentTurn(
            agent=host_spec.name,
            role=host_spec.role,
            persona=fill_resident(host_spec.persona),
            instruction=(
                "Security just reported what the camera saw in the group chat. "
                "If an event on the household calendar explains what Security saw "
                "(such as an upcoming class or activity matching what the person is "
                f"carrying), connect the dots for {resident_ref()} in one short sentence and "
                "mention the calendar event and time; otherwise reply with PASS."
            ),
            private_data=active_state.private_data_for("Host"),
            word_limit=22,
            skippable=True,
        )
        if on_turn_start is not None:
            on_turn_start(followup_turn)
        resp, elapsed = await _generate_validated_turn(
            runner=runner,
            turn=followup_turn,
            user_message=user_message,
            transcript=transcript,
        )
        cleaned = clean_agent_text(resp.content, word_limit=followup_turn.word_limit)
        if cleaned and not _is_pass(cleaned):
            transcript.append({"agent": followup_turn.agent, "content": cleaned})
            yield _make_turn_event(
                turn=followup_turn,
                resp=resp,
                elapsed=elapsed,
                content=cleaned,
                passed=False,
            )


async def run_council(
    user_message: str,
    runner: BaseLLMRunner,
    state: Optional[HouseState] = None,
    actuate: bool = True,
    include_passes: bool = True,
    on_turn_start: Optional[Callable[[AgentTurn], None]] = None,
    hue_bridge: Optional[PhilipsHueBridge] = None,
    camera_event: Optional[bool] = None,
) -> List[Dict[str, Any]]:
    """Run a full council exchange and collect all turn dicts into a list."""
    return [
        turn_event
        async for turn_event in stream_council(
            user_message=user_message,
            runner=runner,
            state=state,
            actuate=actuate,
            include_passes=include_passes,
            on_turn_start=on_turn_start,
            hue_bridge=hue_bridge,
            camera_event=camera_event,
        )
    ]


def export_run_log(
    output_path: str | Path,
    turns: Sequence[Mapping[str, Any]],
    user_message: str = "",
    state: Optional[HouseState] = None,
    runner: Optional[BaseLLMRunner] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Export a structured JSON run log with verbatim turns, latencies, and hardware info."""
    dest = Path(output_path)
    resolved_turns = [dict(t) for t in turns]

    is_simulated = bool(
        (runner and runner.is_simulated)
        or any(bool(t.get("is_simulated")) for t in resolved_turns)
    )
    model_name = (
        runner.model_name
        if runner is not None
        else next((str(t.get("model_name")) for t in resolved_turns if t.get("model_name")), "")
    )
    backend_name = (
        runner.backend_name
        if runner is not None
        else next((str(t.get("backend_name")) for t in resolved_turns if t.get("backend_name")), "")
    )

    total_latency = round(
        sum(float(t.get("latency_sec") or 0.0) for t in resolved_turns),
        3,
    )
    sys_info = detect_system_info(probe_ollama=False)

    payload: Dict[str, Any] = {
        "schema_version": "1.0",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "is_simulated": is_simulated,
        "simulation_notice": (
            "SIMULATED DRY-RUN (--backend mock): outputs were not generated by Gemma weights."
            if is_simulated
            else None
        ),
        "model_name": model_name,
        "backend_name": backend_name,
        "user_message": user_message,
        "scenario_id": state.scenario_id if state is not None else None,
        "total_latency_sec": total_latency,
        "system": sys_info.to_dict(),
        "turns": resolved_turns,
        "final_state": state.to_dict() if state is not None else None,
    }
    if extra:
        payload.update(extra)

    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return dest
