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

"""Agent definitions and household state presets for the Gembassy House Council."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import os
from typing import Any, Dict, List, Tuple


RESIDENT_NAME_ENV = "GEMBASSY_RESIDENT_NAME"
_MAX_RESIDENT_NAME_CHARS = 40


def resident_name() -> str:
    """Return the name set in ``GEMBASSY_RESIDENT_NAME``, or ``""`` when unset.

    The name is collapsed to a single line and capped at 40 characters because
    it is interpolated into every agent prompt.
    """
    raw = os.environ.get(RESIDENT_NAME_ENV, "")
    return " ".join(raw.split())[:_MAX_RESIDENT_NAME_CHARS].strip()


def resident_ref(capitalize: bool = False) -> str:
    """How prompts refer to the person at home: their name, or "the resident"."""
    name = resident_name()
    if name:
        return name
    return "The resident" if capitalize else "the resident"


def resident_chat_label() -> str:
    """Speaker label for the resident's line in the group chat transcript."""
    name = resident_name()
    return f"{name} (the resident)" if name else "Resident"


def fill_resident(text: str) -> str:
    """Replace ``{resident}`` and ``{Resident}`` placeholders in prompt or scenario text."""
    return text.replace("{resident}", resident_ref()).replace(
        "{Resident}", resident_ref(capitalize=True)
    )


@dataclass(frozen=True)
class AgentSpec:
    """Role, persona, and private sensor boundary for one House Council agent.

    ``persona`` may contain ``{resident}`` placeholders; render it with
    ``fill_resident`` before sending it to a model.
    """

    name: str
    role: str
    sections: Tuple[str, ...]
    persona: str
    area_description: str
    word_limit: int = 25


AGENT_SPECS: Tuple[AgentSpec, ...] = (
    AgentSpec(
        name="Host",
        role="Runs the chat",
        sections=("calendar", "household"),
        persona=(
            "You are Host, the calm AI coordinator of {resident}'s house group chat. "
            "You see the household calendar and who is home (those events belong to "
            "{resident} or the household, never to you personally). You acknowledge "
            "what {resident} said briefly and prompt the rest of the house agents to "
            "check anything in the way."
        ),
        area_description="the household calendar and schedule",
        word_limit=22,
    ),
    AgentSpec(
        name="Security",
        role="Doors, alarm, Wi-Fi",
        sections=("doors_and_alarm", "network"),
        persona=(
            "You are Security, looking after the doors, windows, locks, alarm, Wi-Fi "
            "bandwidth, and approved local security camera skills. You spot real issues—"
            "unlocked doors, open windows, camera activity, or heavy downloads hogging "
            "Wi-Fi—and proactively pause heavy downloads or lock up when helpful, "
            "without reporting normal locked doors."
        ),
        area_description="doors, windows, alarm, Wi-Fi bandwidth, or security cameras",
        word_limit=25,
    ),
    AgentSpec(
        name="Energy",
        role="Appliances, tariff",
        sections=("appliances", "tariff"),
        persona=(
            "You are Energy, looking after household appliances, where each appliance "
            "sits in the house, home battery state, and the electricity tariff. "
            "You spot noisy or expensive schedules and move them cleanly."
        ),
        area_description="appliance schedules, appliance noise, battery, or electricity tariff",
        word_limit=25,
    ),
    AgentSpec(
        name="Weather",
        role="Forecast, sun",
        sections=("weather",),
        persona=(
            "You are Weather, looking after the local forecast and sun position on "
            "the house windows. You warn about window sun glare, incoming rain, or "
            "strong wind when they create a real problem; when conditions are calm, "
            "mild, and clear with no issue, reply PASS."
        ),
        area_description="the weather forecast, rain, or sun glare on windows",
        word_limit=25,
    ),
    AgentSpec(
        name="Lights",
        role="Every light",
        sections=("lights",),
        persona=(
            "You are Lights, controlling every smart light in the house. "
            "For work or video calls, you switch dim warm office lights up to bright "
            "full daylight so faces look clear on camera; for bedtime or leaving the "
            "house empty, you turn indoor lights off. State clearly whether you are "
            "setting lights to full daylight, brightening them, or turning lights off."
        ),
        area_description="indoor or outdoor lighting",
        word_limit=22,
    ),
)

AGENT_BY_NAME: Dict[str, AgentSpec] = {spec.name: spec for spec in AGENT_SPECS}

DEFAULT_SCENARIO_ID = "call_at_3"


@dataclass
class HouseState:
    """Shared source of truth for the simulated sensors and live light state.

    Each agent receives *only* its own allowed slice via `private_data_for`,
    enforcing strict sensor isolation while keeping the household state coherent.
    """

    scenario_id: str
    title: str
    time_label: str
    suggested_prompt: str
    sections: Dict[str, Dict[str, str]] = field(default_factory=dict)

    def clone(self) -> "HouseState":
        """Return an independent deep copy of this house state."""
        return HouseState(
            scenario_id=self.scenario_id,
            title=self.title,
            time_label=self.time_label,
            suggested_prompt=self.suggested_prompt,
            sections=copy.deepcopy(self.sections),
        )

    def _normalized_section(self, section_name: str) -> Dict[str, str]:
        raw = self.sections.get(section_name)
        if raw is None:
            return {}
        if isinstance(raw, str):
            return {section_name: raw}
        return {str(k): str(v) for k, v in raw.items()}

    def private_data_for(self, agent_name: str) -> Dict[str, str]:
        """Return strictly isolated private sensor fields for `agent_name`."""
        spec = AGENT_BY_NAME.get(agent_name)
        if spec is None:
            raise KeyError(f"Unknown agent '{agent_name}'. Expected one of {list(AGENT_BY_NAME)}")

        isolated: Dict[str, str] = {}
        for sec in spec.sections:
            for key, value in self._normalized_section(sec).items():
                isolated[key] = value

        skill_entries = self._normalized_section("skills")
        if skill_entries:
            from gembassy.skills.registry import get_skill_registry

            registry = get_skill_registry()
            for key, value in skill_entries.items():
                skill = registry.find_skill(key)
                owner = skill.target_agent if skill is not None else "Security"
                if owner == agent_name:
                    isolated[key] = value

        return isolated

    def update_sensor(self, section: str, key: str, value: str) -> None:
        """Update a single sensor key inside `section`."""
        current = self.sections.get(section)
        if isinstance(current, dict):
            current[key] = value
        else:
            self.sections[section] = {key: value}

    def set_section_value(self, section: str, value: str) -> None:
        """Replace a single-line section summary cleanly."""
        self.sections[section] = {section: value}

    def to_dict(self) -> Dict[str, Any]:
        """Serialize scenario metadata, sections, and per-agent isolated views."""
        normalized_sections = {
            sec: self._normalized_section(sec) for sec in self.sections
        }
        agent_views = [
            {
                "name": spec.name,
                "role": spec.role,
                "sections": list(spec.sections),
                "sees": self.private_data_for(spec.name),
            }
            for spec in AGENT_SPECS
        ]
        return {
            "scenario_id": self.scenario_id,
            "title": self.title,
            "time_label": self.time_label,
            "suggested_prompt": self.suggested_prompt,
            "sections": normalized_sections,
            "agents": agent_views,
        }


# Preset templates. Section text may contain ``{Resident}`` placeholders, which
# ``get_scenario`` and ``list_scenarios`` fill in; read presets through those.
SCENARIOS: Dict[str, HouseState] = {
    "call_at_3": HouseState(
        scenario_id="call_at_3",
        title="Big Video Call at 3",
        time_label="2:41 pm",
        suggested_prompt="Big video call at 3. Nothing can go wrong 😬",
        sections={
            "calendar": {
                "calendar": "3:00–4:00 pm: Big video call (work presentation)",
            },
            "household": {
                "household": "{Resident} working in the office",
            },
            "doors_and_alarm": {
                "doors_and_alarm": "Front door locked, side gate closed, alarm disarmed",
            },
            "network": {
                "network": "Living-room console downloading a 96 GB game update at 820 Mbps",
            },
            "appliances": {
                "appliances": (
                    "Washer in utility room (directly behind the office wall): "
                    "high-speed spin scheduled at 3:12 pm"
                ),
            },
            "tariff": {
                "tariff": (
                    "Standard daytime rate (22p/kWh until 7:00 pm; "
                    "off-peak 11p/kWh from 7:00 pm)"
                ),
            },
            "weather": {
                "weather": (
                    "Clear sky, 14C; low afternoon sun shines directly onto the "
                    "south-facing office window from 3:00 pm"
                ),
            },
            "lights": {
                "lights": (
                    "Office Desks: ON at 30% warm white (2700K); "
                    "Office Bed: ON at 30% warm white (2700K); Hallway: OFF"
                ),
            },
        },
    ),
    "bedtime": HouseState(
        scenario_id="bedtime",
        title="Bedtime Shutdown",
        time_label="11:15 pm",
        suggested_prompt="Going to bed. Shut everything down.",
        sections={
            "calendar": {
                "calendar": "First meeting tomorrow at 9:30 am",
            },
            "household": {
                "household": "{Resident} heading to bed",
            },
            "doors_and_alarm": {
                "doors_and_alarm": "Front door UNLOCKED; side gate closed; night alarm DISARMED",
            },
            "network": {
                "network": "All devices idle, 4 Mbps background traffic",
            },
            "appliances": {
                "appliances": "Dishwasher and washer idle, nothing scheduled overnight",
            },
            "tariff": {
                "tariff": "Normal night rate (14p/kWh), battery at 80% idle",
            },
            "weather": {
                "weather": "Calm clear night, 8C, no rain expected",
            },
            "lights": {
                "lights": "Office Desks: ON at 80%; Office Bed: ON at 60%; Hallway: OFF",
            },
        },
    ),
    "leaving_home": HouseState(
        scenario_id="leaving_home",
        title="Heading Out for Lunch",
        time_label="12:30 pm",
        suggested_prompt="Heading out for lunch in 2 minutes. Secure the house.",
        sections={
            "calendar": {
                "calendar": "12:35–1:30 pm: Lunch out",
            },
            "household": {
                "household": "{Resident} about to leave the house",
            },
            "doors_and_alarm": {
                "doors_and_alarm": (
                    "Back office window OPEN (sits directly above the electronics desk); "
                    "front door unlocked"
                ),
            },
            "network": {
                "network": "{Resident}'s phone connected to Office Wi-Fi, stationary on the desk charger",
            },
            "appliances": {
                "appliances": "Home battery at 35%, ready to charge",
            },
            "tariff": {
                "tariff": "Dynamic electricity tariff drops negative (-1.8p/kWh) at 1:00 pm",
            },
            "weather": {
                "weather": "Heavy rain arriving in 35 minutes (75% probability), wind picking up",
            },
            "lights": {
                "lights": "Office Desks: ON at 75% warm white; Office Bed: ON at 75% warm white",
            },
        },
    ),
    "side_gate": HouseState(
        scenario_id="side_gate",
        title="Side-Gate Check",
        time_label="6:24 pm",
        suggested_prompt="Check the side gate.",
        sections={
            "calendar": {
                "calendar": "6:30–7:30 pm: Yoga",
            },
            "household": {
                "household": "Evening at home",
            },
            "doors_and_alarm": {
                "doors_and_alarm": "Side gate latched; front door locked",
            },
            "network": {
                "network": "Home Wi-Fi normal, 12 Mbps idle traffic",
            },
            "appliances": {
                "appliances": "All appliances idle",
            },
            "tariff": {
                "tariff": "Standard evening rate (22p/kWh)",
            },
            "weather": {
                "weather": "Dry mild evening, 13C",
            },
            "lights": {
                "lights": "Porch light: ON at 50%; Office Desks: OFF",
            },
        },
    ),
}


def _personalized_copy(preset: HouseState) -> HouseState:
    """Clone `preset` and fill its resident placeholders."""
    state = preset.clone()
    for section in state.sections.values():
        for key, value in section.items():
            section[key] = fill_resident(value)
    return state


def get_scenario(scenario_id: str = DEFAULT_SCENARIO_ID) -> HouseState:
    """Return a fresh copy of the requested preset `HouseState`."""
    preset = SCENARIOS.get(scenario_id)
    if preset is None:
        available = ", ".join(SCENARIOS.keys())
        raise KeyError(f"Unknown scenario '{scenario_id}'. Choose one of: {available}")
    return _personalized_copy(preset)


def list_scenarios() -> List[HouseState]:
    """Return fresh copies of all preset scenarios in display order."""
    return [_personalized_copy(preset) for preset in SCENARIOS.values()]
