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

"""Explicitly badged dry-run simulator (`MockLLMRunner`) for zero-weight previews."""

from __future__ import annotations

import asyncio
import re
import time
from typing import Dict, List, Optional

from gembassy.engine.base import (
    MOCK_MODEL_NAME,
    BaseLLMRunner,
    LLMBackendType,
    LLMConfig,
    LLMResponse,
)

_AGENT_RE = re.compile(r"You are (Host|Security|Energy|Weather|Lights)\.", re.IGNORECASE)
# Matches the resident's chat line: "Resident: ..." or "<name> (the resident): ...".
_RESIDENT_MSG_RE = re.compile(
    r"^(?:Resident|[^:\n]+ \(the resident\)):[ \t]*(.+)$", re.MULTILINE
)
_STANDARD_PRIV_KEYS = frozenset(
    {
        "calendar",
        "household",
        "doors_and_alarm",
        "network",
        "appliances",
        "tariff",
        "weather",
        "lights",
        "side_gate_camera",
    }
)


def _extract_private_lines(system_prompt: str) -> Dict[str, str]:
    """Parse `- key: value` lines from the agent's `PRIVATE DATA` block."""
    data: Dict[str, str] = {}
    if "PRIVATE DATA" not in system_prompt:
        return data
    after = system_prompt.split("PRIVATE DATA", 1)[1]
    for line in after.splitlines():
        stripped = line.strip()
        if stripped.startswith("HOW YOU MUST WRITE") or stripped.startswith("Treat this as"):
            break
        if stripped.startswith("- ") and ":" in stripped[2:]:
            k, v = stripped[2:].split(":", 1)
            data[k.strip().lower()] = v.strip()
    return data


def _custom_skill_observation(priv: Dict[str, str]) -> Optional[str]:
    """Return the first custom skill observation in `priv`, if any."""
    for key, val in priv.items():
        if key not in _STANDARD_PRIV_KEYS and val:
            return val
    return None


def _synthesize_mock_reply(
    prompt: str,
    system_prompt: str,
    images: Optional[List[bytes]],
) -> str:
    """Produce a realistic <25-word plain-English group-chat reply (or `PASS`)."""
    if images:
        return (
            "A person walks out through the side gate carrying a large blue "
            "exercise ball. Nobody else in view."
        )

    agent_match = _AGENT_RE.search(prompt)
    agent = agent_match.group(1).capitalize() if agent_match else ""
    res_match = _RESIDENT_MSG_RE.search(prompt)
    user_msg = res_match.group(1).strip() if res_match else prompt.strip()
    msg_lower = user_msg.lower()
    priv = _extract_private_lines(system_prompt)
    priv_blob = " ".join(priv.values()).lower()
    prompt_lower = prompt.lower()

    if agent == "Host" and "exercise ball" in prompt_lower and "yoga" in priv_blob:
        return "That'll be the yoga class. It's on the calendar for 6:30."

    if re.search(r"\b(?:call|calls|presentation|meeting|meetings)\b", msg_lower):
        if agent == "Host":
            return "Your call's 3:00 to 4:00. Anything in the way?"
        if agent == "Security":
            if "96 gb" in priv_blob or "downloading" in priv_blob or "console" in priv_blob:
                return "Living-room console is downloading a 96 GB update. Pausing it till 4."
            return "PASS"
        if agent == "Energy":
            if "3:12" in priv_blob or "spin" in priv_blob:
                return "Washer spin at 3:12, right behind your office wall. Moved it to 7."
            return "PASS"
        if agent == "Weather":
            if "sun" in priv_blob or "window" in priv_blob:
                return "Low sun on your office window from 3. Close the blind or you'll be a silhouette."
            return "PASS"
        if agent == "Lights":
            if "30%" in priv_blob or "warm" in priv_blob or re.search(r"\bon\b", priv_blob):
                return "Desk lights to full daylight to balance the window."
            return "PASS"

    has_bed_phrase = any(
        p in msg_lower
        for p in ("going to bed", "bedtime", "shut everything down", "goodnight", "good night")
    )
    has_sleep_word = bool(re.search(r"\b(?:sleep|sleeping)\b", msg_lower))
    has_bed_not_lamp = bool(re.search(r"\bbed\b", msg_lower)) and not bool(
        re.search(r"\bbed\s+(?:light|lights|lamp|lamps)\b", msg_lower)
    )
    if has_bed_phrase or has_sleep_word or has_bed_not_lamp:
        if agent == "Host":
            if "9:30" in priv_blob:
                return "Night. First meeting's at 9:30 tomorrow. Shutting things down."
            return "Night. Getting the house shut down for you."
        if agent == "Security":
            if "unlocked" in priv_blob or "disarmed" in priv_blob or "open" in priv_blob:
                return "Locking the front door and arming the night alarm now."
            return "Doors are locked and the night alarm is armed."
        if agent == "Energy":
            if "scheduled" in priv_blob and "nothing scheduled" not in priv_blob:
                return "Delaying active appliances until morning."
            return "PASS"
        if agent == "Weather":
            if "heavy rain" in priv_blob or "storm" in priv_blob:
                return "Heavy rain expected overnight, double-check windows."
            return "PASS"
        if agent == "Lights":
            if re.search(r"\bon\b", priv_blob):
                return "Turning off the office desk and bed lights. Goodnight."
            return "PASS"

    is_leaving = any(
        p in msg_lower for p in ("heading out", "going out", "secure the house")
    ) or bool(re.search(r"\b(?:lunch|leaving)\b", msg_lower))
    if is_leaving:
        if agent == "Host":
            return "Got it, two minutes. Team, quick check before you head out."
        if agent == "Security":
            if "window open" in priv_blob and "charger" in priv_blob:
                return "Back office window's still open, and your phone's sitting on the desk charger."
            if "open" in priv_blob or "unlocked" in priv_blob:
                return "Front door is unlocked and the back office window is open."
            return "Doors and windows are all secure."
        if agent == "Energy":
            if "negative" in priv_blob or "-1.8p" in priv_blob:
                return "Tariff goes negative at 1:00 pm, so I'll charge the battery while you're out."
            return "PASS"
        if agent == "Weather":
            if "rain" in priv_blob:
                return "Heavy rain arriving in 35 minutes, right over that open office window."
            return "PASS"
        if agent == "Lights":
            if re.search(r"\bon\b", priv_blob):
                return "Switching the office lights off while you're out."
            return "PASS"

    is_camera_or_gate = (
        "side gate" in msg_lower
        or "side-gate" in msg_lower
        or bool(re.search(r"\b(?:camera|cameras|cam|cams|gate)\b", msg_lower))
    )
    if is_camera_or_gate:
        custom_obs = _custom_skill_observation(priv)
        if custom_obs and agent != "Host":
            return f"Camera check: {custom_obs.rstrip('.')}."
        if agent == "Host":
            if "side gate" in msg_lower or "side-gate" in msg_lower:
                return "Checking the side gate now. Security, what do you see?"
            return "Checking the camera feed now. Team, what do you see?"
        if agent == "Security":
            if "side_gate_camera" in priv or "exercise ball" in priv_blob:
                return "Side gate: someone just left carrying a large blue exercise ball."
            return "Side gate is latched and the front door's locked."
        if agent in ("Energy", "Weather", "Lights"):
            return "PASS"

    if agent == "Host":
        if re.search(r"\b(?:calendar|schedule|agenda|tomorrow)\b", msg_lower) and priv.get("calendar"):
            return f"On your calendar: {priv['calendar'].rstrip('.')}."
        if re.search(r"\b(?:household|who's home|who is home)\b", msg_lower) and priv.get("household"):
            return f"Right now: {priv['household'].rstrip('.')}."
        return "On it. Checking with the house agents that have relevant updates."

    if agent == "Security":
        has_net = bool(
            re.search(
                r"\b(?:wifi|wi-fi|network|networks|download|downloading|downloads|"
                r"bandwidth|internet|console|router|traffic|mbps|phone|charger)\b",
                msg_lower,
            )
        )
        has_phys = bool(
            re.search(
                r"\b(?:door|doors|lock|locks|locked|unlocked|alarm|alarms|"
                r"window|windows|security|secure|intruder)\b",
                msg_lower,
            )
        )
        if has_net and has_phys:
            doors = priv.get("doors_and_alarm")
            net = priv.get("network")
            if doors and net:
                return f"{doors.rstrip('.')}. {net.rstrip('.')}."
        if has_net:
            summary = priv.get("network") or next(iter(priv.values()), "Network traffic looks normal.")
            return f"On the network: {summary.rstrip('.')}."
        if has_phys:
            summary = priv.get("doors_and_alarm") or next(iter(priv.values()), "Everything looks secure.")
            return f"Checked doors and alarm: {summary.rstrip('.')}."
        return "PASS"

    if agent == "Energy":
        has_tariff = bool(
            re.search(
                r"\b(?:tariff|tariffs|rate|rates|price|prices|pricing|cost|costs|"
                r"cheap|expensive|off-peak|offpeak|peak|kwh|solar|carbon|grid|"
                r"electric|electricity)\b",
                msg_lower,
            )
        )
        has_appliance = bool(
            re.search(
                r"\b(?:washer|washing|laundry|dishwasher|dryer|"
                r"appliance|appliances|spin|spinning)\b",
                msg_lower,
            )
        )
        has_general = bool(
            re.search(
                r"\b(?:energy|power|battery|batteries|charge|charging|charged)\b",
                msg_lower,
            )
        )
        if has_tariff and not has_appliance:
            summary = priv.get("tariff") or next(iter(priv.values()), "Standard tariff active.")
            return f"Tariff right now: {summary.rstrip('.')}."
        if has_appliance and not has_tariff:
            summary = priv.get("appliances") or next(iter(priv.values()), "Appliances are idle.")
            return f"Appliances right now: {summary.rstrip('.')}."
        if has_tariff or has_appliance or has_general:
            app_s = priv.get("appliances", "").rstrip(".")
            tar_s = priv.get("tariff", "").rstrip(".")
            if app_s and tar_s:
                if len(f"{app_s} {tar_s}".split()) <= 28:
                    return f"{app_s}. {tar_s}."
            if "battery" in msg_lower or "charg" in msg_lower:
                if "battery" in app_s.lower() or "charg" in app_s.lower():
                    return f"Battery status: {app_s}."
                if "battery" in tar_s.lower() or "charg" in tar_s.lower():
                    return f"Battery and tariff: {tar_s}."
            summary = tar_s or app_s or next(iter(priv.values()), "Appliances are idle on standard tariff.")
            return f"Right now: {summary.rstrip('.')}."
        return "PASS"

    if agent == "Weather":
        if re.search(
            r"\b(?:weather|rain|raining|rainy|sun|sunny|sunlight|forecast|cold|warm|"
            r"chilly|outside|outdoors|wind|windy|blind|blinds|glare|temperature|sky|storm|storms)\b",
            msg_lower,
        ):
            summary = priv.get("weather") or next(iter(priv.values()), "Clear and calm outside.")
            return f"Outside right now: {summary.rstrip('.')}."
        return "PASS"

    if agent == "Lights":
        if re.search(
            r"\b(?:light|lights|lighting|lamp|lamps|bulb|bulbs|dark|bright|brighten|dim|daylight)\b",
            msg_lower,
        ):
            if re.search(r"\b(?:off|shut|kill)\b", msg_lower):
                return "Turning the office lights off now."
            is_query = bool(re.search(r"\b(?:what|how|status|check|are)\b", msg_lower))
            if re.search(r"\b(?:daylight|bright|brighten|dark|on)\b", msg_lower) and not is_query:
                return "Setting the office desk lights to full daylight."
            summary = priv.get("lights") or next(iter(priv.values()), "Office lights are warm at 30%.")
            return f"Current lighting: {summary.rstrip('.')}."
        return "PASS"

    return "Ready."


class MockLLMRunner(BaseLLMRunner):
    """Explicitly badged dry-run simulator (`is_simulated=True`) for zero-weight previews."""

    backend_name = "mock"
    is_simulated = True

    def __init__(self, config: Optional[LLMConfig] = None) -> None:
        cfg = config or LLMConfig(backend=LLMBackendType.MOCK, model_name=MOCK_MODEL_NAME)
        cfg.backend = LLMBackendType.MOCK
        cfg.model_name = MOCK_MODEL_NAME
        super().__init__(cfg)

    async def generate_async(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        images: Optional[List[bytes]] = None,
        config_override: Optional[LLMConfig] = None,
    ) -> LLMResponse:
        del config_override
        started = time.perf_counter()
        await asyncio.sleep(0.01)
        content = _synthesize_mock_reply(prompt, system_prompt or "", images)
        elapsed = time.perf_counter() - started
        prompt_tokens = len(prompt.split()) + len((system_prompt or "").split())
        completion_tokens = max(len(content.split()), 1)
        tok_sec = completion_tokens / max(elapsed, 1e-4)

        return LLMResponse(
            content=content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            time_to_first_token_sec=min(elapsed * 0.4, 0.01),
            total_generation_time_sec=elapsed,
            tokens_per_second=tok_sec,
            model_name=MOCK_MODEL_NAME,
            backend_name=self.backend_name,
            is_simulated=True,
        )


__all__ = ["MOCK_MODEL_NAME", "MockLLMRunner"]
