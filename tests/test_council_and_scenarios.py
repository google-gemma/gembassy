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

"""Unit tests for the 5-agent House Council, scenarios, isolation, PASS gating, and sanitizer."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from gembassy.engine.llm_runner import MockLLMRunner
from gembassy.integrations.hue import PhilipsHueBridge
from gembassy.orchestrator.council import (
    _apply_specialist_state_updates,
    _security_affirms_lock_or_arm,
    build_council_turns,
    clean_agent_text,
    export_run_log,
    looks_corrupted,
    parse_lights_intent,
    run_council,
)
from gembassy.orchestrator.scenarios import (
    AGENT_SPECS,
    RESIDENT_NAME_ENV,
    SCENARIOS,
    get_scenario,
    list_scenarios,
)


class CouncilAndScenariosTests(unittest.IsolatedAsyncioTestCase):
    """Tests for presets, private sensor isolation, PASS gating, sanitizer, and run logs."""

    def setUp(self) -> None:
        # Prompts depend on GEMBASSY_RESIDENT_NAME; start every test with it unset.
        env_patch = patch.dict(os.environ)
        env_patch.start()
        self.addCleanup(env_patch.stop)
        os.environ.pop(RESIDENT_NAME_ENV, None)

    def test_presets_and_five_video_agents_match_spec(self) -> None:
        self.assertEqual(
            set(SCENARIOS.keys()),
            {"call_at_3", "bedtime", "leaving_home", "side_gate"},
        )
        self.assertEqual(
            [spec.name for spec in AGENT_SPECS],
            ["Host", "Security", "Energy", "Weather", "Lights"],
        )

        all_scenarios = list_scenarios()
        self.assertEqual(len(all_scenarios), 4)

        cloned = get_scenario("call_at_3")
        cloned.set_section_value("network", "mutated")
        fresh = get_scenario("call_at_3")
        self.assertIn("96 GB", fresh.sections["network"]["network"])

    def test_strict_private_data_isolation_across_agents(self) -> None:
        state = get_scenario("call_at_3")
        turns = {turn.agent: turn for turn in build_council_turns(state)}

        host_sys = turns["Host"].build_system_prompt()
        self.assertIn("3:00–4:00 pm: Big video call", host_sys)
        self.assertIn("The resident working in the office", host_sys)
        self.assertNotIn("Washer", host_sys)
        self.assertNotIn("3:12", host_sys)
        self.assertNotIn("96 GB", host_sys)
        self.assertNotIn("820 Mbps", host_sys)
        self.assertNotIn("south-facing", host_sys)
        self.assertNotIn("2700K", host_sys)

        security_sys = turns["Security"].build_system_prompt()
        self.assertIn("96 GB", security_sys)
        self.assertIn("Front door locked", security_sys)
        self.assertNotIn("Washer", security_sys)
        self.assertNotIn("22p/kWh", security_sys)
        self.assertNotIn("south-facing", security_sys)

        energy_sys = turns["Energy"].build_system_prompt()
        self.assertIn("Washer in utility room", energy_sys)
        self.assertIn("22p/kWh", energy_sys)
        self.assertNotIn("96 GB", energy_sys)
        self.assertNotIn("Big video call", energy_sys)

        weather_sys = turns["Weather"].build_system_prompt()
        self.assertIn("south-facing office window", weather_sys)
        self.assertNotIn("Washer", weather_sys)
        self.assertNotIn("96 GB", weather_sys)

        lights_sys = turns["Lights"].build_system_prompt()
        self.assertIn("Office Desks: ON at 30%", lights_sys)
        self.assertNotIn("Washer", lights_sys)
        self.assertNotIn("96 GB", lights_sys)

        shared_transcript = [
            {"agent": "Host", "content": "Your call is 3:00 to 4:00."},
            {"agent": "Security", "content": "Pausing the 96 GB download until 4."},
        ]
        energy_user_prompt = turns["Energy"].build_prompt(
            "Big video call at 3. Nothing can go wrong",
            shared_transcript,
        )
        self.assertIn("Resident: Big video call at 3. Nothing can go wrong", energy_user_prompt)
        self.assertIn("Security: Pausing the 96 GB download until 4.", energy_user_prompt)
        self.assertNotIn("Front door locked", energy_user_prompt)

    def test_default_prompts_do_not_name_the_resident(self) -> None:
        for state in list_scenarios():
            for turn in build_council_turns(state):
                text = turn.build_system_prompt() + turn.build_prompt(state.suggested_prompt, [])
                self.assertNotRegex(text, r"\{[Rr]esident\}", msg=(state.scenario_id, turn.agent))
                self.assertNotIn("Ben", text, msg=(state.scenario_id, turn.agent))

        host = build_council_turns(get_scenario("call_at_3"))[0]
        self.assertIn("coordinator of the resident's house group chat", host.build_system_prompt())
        host_prompt = host.build_prompt("Hi", [])
        self.assertIn("\n\nResident: Hi\n\n", host_prompt)
        self.assertIn("what the resident just said", host_prompt)

    def test_resident_name_env_personalizes_prompts_and_scenarios(self) -> None:
        os.environ[RESIDENT_NAME_ENV] = "  Priya\n"
        state = get_scenario("leaving_home")
        turns = {turn.agent: turn for turn in build_council_turns(state)}

        host_sys = turns["Host"].build_system_prompt()
        self.assertIn("coordinator of Priya's house group chat", host_sys)
        self.assertIn("Priya about to leave the house", host_sys)
        self.assertIn(
            "Priya's phone connected to Office Wi-Fi",
            turns["Security"].build_system_prompt(),
        )

        energy_prompt = turns["Energy"].build_prompt("Heading out.", [])
        self.assertIn("Priya (the resident): Heading out.", energy_prompt)
        self.assertIn("Look at Priya's message", energy_prompt)

        # The shared presets keep their placeholders; only the returned copies are filled in.
        self.assertEqual(
            SCENARIOS["leaving_home"].sections["household"]["household"],
            "{Resident} about to leave the house",
        )

    async def test_bedtime_pass_gating_energy_and_weather_pass(self) -> None:
        state = get_scenario("bedtime")
        runner = MockLLMRunner()
        bridge = PhilipsHueBridge(bridge_ip=None, api_key=None, load_saved=False)

        turns = await run_council(
            user_message="Going to bed. Shut everything down.",
            runner=runner,
            state=state,
            actuate=True,
            include_passes=True,
            hue_bridge=bridge,
        )

        by_agent = {t["agent"]: t for t in turns}
        self.assertEqual(list(by_agent.keys()), ["Host", "Security", "Energy", "Weather", "Lights"])

        self.assertFalse(by_agent["Host"]["passed"])
        self.assertFalse(by_agent["Security"]["passed"])
        self.assertFalse(by_agent["Lights"]["passed"])

        self.assertTrue(by_agent["Energy"]["passed"])
        self.assertEqual(by_agent["Energy"]["content"], "PASS")
        self.assertTrue(by_agent["Weather"]["passed"])
        self.assertEqual(by_agent["Weather"]["content"], "PASS")

        lights_actuation = by_agent["Lights"]["actuation"]
        self.assertIsNotNone(lights_actuation)
        self.assertTrue(lights_actuation["ok"])
        self.assertTrue(lights_actuation["verified"])
        self.assertFalse(lights_actuation["on"])

    async def test_natural_bedtime_phrasings_and_open_ended_subsection_lookup(self) -> None:
        runner = MockLLMRunner()
        bridge = PhilipsHueBridge(bridge_ip=None, api_key=None, load_saved=False)

        # 1. Natural phrasing "Heading up to bed." triggers bedtime shutdown.
        bed_state = get_scenario("bedtime")
        bed_turns = await run_council(
            user_message="Heading up to bed.",
            runner=runner,
            state=bed_state,
            actuate=True,
            include_passes=True,
            hue_bridge=bridge,
        )
        bed_by_agent = {t["agent"]: t for t in bed_turns}
        self.assertFalse(bed_by_agent["Host"]["passed"])
        self.assertFalse(bed_by_agent["Security"]["passed"])
        self.assertFalse(bed_by_agent["Lights"]["passed"])
        self.assertTrue(bed_by_agent["Energy"]["passed"])
        self.assertTrue(bed_by_agent["Weather"]["passed"])

        # 2. Editing tariff and asking an open-ended tariff question reads priv["tariff"].
        call_state = get_scenario("call_at_3")
        call_state.set_section_value("tariff", "Plunge pricing: -4.2p/kWh until 4:30 pm")
        tariff_turns = await run_council(
            user_message="How does the electricity tariff look right now?",
            runner=runner,
            state=call_state,
            actuate=False,
            include_passes=True,
            hue_bridge=bridge,
        )
        tariff_by_agent = {t["agent"]: t for t in tariff_turns}
        self.assertFalse(tariff_by_agent["Energy"]["passed"])
        self.assertIn("-4.2p/kWh", tariff_by_agent["Energy"]["content"])
        self.assertNotIn("washer", tariff_by_agent["Energy"]["content"].lower())
        self.assertTrue(tariff_by_agent["Security"]["passed"])
        self.assertTrue(tariff_by_agent["Weather"]["passed"])
        self.assertTrue(tariff_by_agent["Lights"]["passed"])

        # 3. Asking about Wi-Fi/network reads Security's priv["network"] slice.
        net_state = get_scenario("call_at_3")
        net_turns = await run_council(
            user_message="How is the Wi-Fi network bandwidth looking?",
            runner=runner,
            state=net_state,
            actuate=False,
            include_passes=True,
            hue_bridge=bridge,
        )
        net_by_agent = {t["agent"]: t for t in net_turns}
        self.assertFalse(net_by_agent["Security"]["passed"])
        self.assertIn("96 gb", net_by_agent["Security"]["content"].lower())
        self.assertTrue(net_by_agent["Energy"]["passed"])
        self.assertTrue(net_by_agent["Weather"]["passed"])
        self.assertTrue(net_by_agent["Lights"]["passed"])

    def test_output_sanitizer_corrupted_detection_and_cleaning(self) -> None:
        self.assertTrue(looks_corrupted("<unused99> Desk lights set to full brightness."))
        self.assertTrue(looks_corrupted("Check theRUBBER seal on the back window."))
        self.assertTrue(looks_corrupted(""))
        self.assertTrue(looks_corrupted("Grab yourandr coat before heading out."))

        valid_domain_sentence = (
            "Sam paused the 96 GB download hogging bandwidth so it doesn't lag, "
            "washer spin at 3:12 moved to 7, desk lights at full daylight, and yoga is at 6:30."
        )
        self.assertFalse(looks_corrupted(valid_domain_sentence))

        raw_messy = (
            "<|channel>thought\nchecking schedule\n<channel|>"
            "<unused99> ```text\n**Host · Runs the chat**: \"Your call's 3:00 to 4:00.\"\n```"
        )
        cleaned = clean_agent_text(raw_messy, word_limit=25)
        self.assertEqual(cleaned, "Your call's 3:00 to 4:00.")
        self.assertNotIn("unused99", cleaned)
        self.assertNotIn("Host:", cleaned)
        self.assertNotIn("```", cleaned)

    async def test_state_updates_and_export_run_log_structure(self) -> None:
        state = get_scenario("call_at_3")
        runner = MockLLMRunner()
        bridge = PhilipsHueBridge(bridge_ip=None, api_key=None, load_saved=False)

        turns = await run_council(
            user_message="Big video call at 3. Nothing can go wrong",
            runner=runner,
            state=state,
            actuate=True,
            include_passes=True,
            hue_bridge=bridge,
        )

        self.assertIn("PAUSED", state.sections["network"]["network"])
        self.assertIn("7:00 pm", state.sections["appliances"]["appliances"])
        self.assertIn("100% daylight", state.sections["lights"]["lights"])

        with tempfile.TemporaryDirectory() as tmp_dir:
            log_path = Path(tmp_dir) / "call_at_3_log.json"
            written_path = export_run_log(
                output_path=log_path,
                turns=turns,
                user_message="Big video call at 3. Nothing can go wrong",
                state=state,
                runner=runner,
            )
            self.assertEqual(written_path, log_path)
            payload = json.loads(log_path.read_text(encoding="utf-8"))

        self.assertEqual(payload["schema_version"], "1.0")
        self.assertTrue(payload["is_simulated"])
        self.assertIn("--backend mock", payload["simulation_notice"])
        self.assertEqual(payload["backend_name"], "mock")
        self.assertEqual(payload["scenario_id"], "call_at_3")
        self.assertEqual(len(payload["turns"]), 5)
        self.assertIn("system", payload)
        self.assertIn("final_state", payload)
        self.assertIn("100% daylight", payload["final_state"]["sections"]["lights"]["lights"])

    def test_lights_intent_and_security_word_boundary_state_updates(self) -> None:
        daylight_intent = parse_lights_intent(
            "I'm switching the office lights to full daylight for your call."
        )
        self.assertIsNotNone(daylight_intent)
        assert daylight_intent is not None
        self.assertEqual(daylight_intent["intent"], "daylight")
        self.assertTrue(daylight_intent["on"])
        self.assertEqual(daylight_intent["brightness"], 254)
        self.assertEqual(daylight_intent["color_temp"], 153)

        off_intent = parse_lights_intent("Switching the office desk and bed lamps off.")
        self.assertIsNotNone(off_intent)
        assert off_intent is not None
        self.assertEqual(off_intent["intent"], "off")
        self.assertFalse(off_intent["on"])

        bed_state = get_scenario("bedtime")
        no_change = _apply_specialist_state_updates(
            "Security",
            "Hey, the front door is still unlocked and the alarm is disarmed.",
            bed_state,
        )
        self.assertEqual(no_change, [])
        self.assertIn("UNLOCKED", bed_state.sections["doors_and_alarm"]["doors_and_alarm"])

        lock_change = _apply_specialist_state_updates(
            "Security",
            "Locking the front door and arming the night alarm now.",
            bed_state,
        )
        self.assertEqual(len(lock_change), 1)
        self.assertIn("LOCKED", bed_state.sections["doors_and_alarm"]["doors_and_alarm"])

    def test_security_lock_state_ignores_negated_and_question_phrasing(self) -> None:
        not_actions = [
            # Verbatim Security turn from the real M5 Pro `bedtime` run.
            "Hey, the front door is still unlocked.",
            "The front door isn't locked and the alarm isn't armed.",
            "The front door isn’t locked yet.",
            "I can't lock the front door remotely.",
            "Front door is unlocked. Want me to lock it?",
            "Heads up, the alarm is not armed.",
            "The alarm is disarmed.",
            "I'm not going to lock it.",
            "There's no need to lock it tonight.",
            "Doors are locked.",
            "Front door locked.",
            "All doors are locked and windows shut.",
        ]
        for text in not_actions:
            self.assertFalse(_security_affirms_lock_or_arm(text), msg=text)
            state = get_scenario("bedtime")
            self.assertEqual(_apply_specialist_state_updates("Security", text, state), [], msg=text)
            self.assertIn("UNLOCKED", state.sections["doors_and_alarm"]["doors_and_alarm"])

        mixed_status_and_pause = "Doors are locked, pausing the download."
        self.assertFalse(_security_affirms_lock_or_arm(mixed_status_and_pause))
        mixed_state = get_scenario("bedtime")
        mixed_changes = _apply_specialist_state_updates("Security", mixed_status_and_pause, mixed_state)
        self.assertEqual([c["section"] for c in mixed_changes], ["network"])
        self.assertIn("UNLOCKED", mixed_state.sections["doors_and_alarm"]["doors_and_alarm"])

        actions = [
            "Front door was unlocked, so I'm locking it now.",
            "Front door is unlocked — locking it now.",
            "No worries, I've locked the front door and armed the night alarm.",
            "Arming the night alarm.",
            "The front door is still unlocked so I'm locking it now.",
            "I've locked the front door so you don't have to get up.",
        ]
        for text in actions:
            self.assertTrue(_security_affirms_lock_or_arm(text), msg=text)

    async def test_recorded_run_replies_produce_the_documented_actions(self) -> None:
        """Replays the verbatim M5 Pro replies in docs/recorded-runs.md through the council code."""
        from gembassy.engine.llm_runner import LLMResponse

        class _ScriptedRunner(MockLLMRunner):
            def __init__(self, replies: list[str]) -> None:
                super().__init__()
                self._replies = list(replies)

            async def generate_async(self, prompt, system_prompt=None, images=None, config_override=None):
                del prompt, system_prompt, images, config_override
                return LLMResponse(content=self._replies.pop(0), backend_name="scripted")

        call_replies = [
            "Got it, Ben. Just a heads up, you've got that big call from 3-4. "
            "Anyone else see anything blocking that?",
            "Hey, the living room console is hogging all the bandwidth right now. "
            "I'm pausing that download so your call won't lag.",
            "I've moved the washer spin to after 7pm so it doesn't run during your call "
            "or on the expensive daytime rate.",
            "Heads up, the afternoon sun is gonna shine right into the south office window around 3pm.",
            "I'm switching the office lights to full daylight for your call.",
        ]
        call_state = get_scenario("call_at_3")
        call_turns = await run_council(
            user_message="Big video call at 3. Nothing can go wrong 😬",
            runner=_ScriptedRunner(call_replies),
            state=call_state,
            hue_bridge=PhilipsHueBridge(bridge_ip=None, api_key=None, load_saved=False),
        )
        self.assertEqual([t["content"] for t in call_turns], call_replies)
        by_agent = {t["agent"]: t for t in call_turns}
        self.assertEqual(
            by_agent["Security"]["state_changes"],
            [{"section": "network", "value": "Living-room console 96 GB update PAUSED until 4:00 pm"}],
        )
        self.assertEqual(
            by_agent["Energy"]["state_changes"],
            [
                {
                    "section": "appliances",
                    "value": "Washer in utility room: spin moved from 3:12 pm to 7:00 pm (off-peak)",
                }
            ],
        )
        self.assertEqual(by_agent["Weather"]["state_changes"], [])
        lights = by_agent["Lights"]["actuation"]
        self.assertTrue(lights["simulated"])
        self.assertTrue(lights["verified"])
        self.assertEqual(
            {name: (s["on"], s["bri"], s["ct"]) for name, s in lights["readback"].items()},
            {"Office Desks": (True, 254, 153), "Office Bed": (True, 254, 153)},
        )

        bed_replies = [
            "Got it, Ben. Just checking, is there anything blocking the 9:30 am meeting tomorrow?",
            "Hey, the front door is still unlocked.",
            "PASS",
            "PASS",
            "Turning all indoor lights off for bedtime.",
        ]
        bed_state = get_scenario("bedtime")
        doors_before = dict(bed_state.sections["doors_and_alarm"])
        bed_turns = await run_council(
            user_message="Going to bed. Shut everything down.",
            runner=_ScriptedRunner(bed_replies),
            state=bed_state,
            hue_bridge=PhilipsHueBridge(bridge_ip=None, api_key=None, load_saved=False),
        )
        bed_by_agent = {t["agent"]: t for t in bed_turns}
        self.assertEqual(bed_by_agent["Security"]["state_changes"], [])
        self.assertEqual(bed_state.sections["doors_and_alarm"], doors_before)
        self.assertTrue(bed_by_agent["Energy"]["passed"])
        self.assertTrue(bed_by_agent["Weather"]["passed"])
        bed_lights = bed_by_agent["Lights"]["actuation"]
        self.assertEqual(bed_lights["action"], "off")
        self.assertTrue(bed_lights["verified"])

        gate_replies = [
            "Got it, Ben. Anyone see anything blocking the side gate?",
            "Hey, someone's walking through the side gate with a blue ball.",
            "PASS",
            "PASS",
            "PASS",
            "Looks like it's just someone heading out for Yoga at 6:30 pm.",
        ]
        gate_state = get_scenario("side_gate")
        gate_state.sections.setdefault("skills", {})["side_gate_camera"] = (
            "A person is walking through the open gate, carrying a blue ball. "
            "No other people are visible in the frame."
        )
        gate_turns = await run_council(
            user_message="Check the side gate.",
            runner=_ScriptedRunner(gate_replies),
            state=gate_state,
            hue_bridge=PhilipsHueBridge(bridge_ip=None, api_key=None, load_saved=False),
        )
        self.assertEqual([t["content"] for t in gate_turns], gate_replies)
        self.assertEqual(
            [t["agent"] for t in gate_turns],
            ["Host", "Security", "Energy", "Weather", "Lights", "Host"],
        )
        self.assertIn("Yoga at 6:30 pm", gate_turns[-1]["content"])

    def test_custom_skill_routes_only_to_configured_target_agent(self) -> None:
        from gembassy.skills.registry import SkillDraft, SkillRegistry

        with tempfile.TemporaryDirectory() as tmp_dir:
            skills_file = Path(tmp_dir) / "skills.json"
            reg = SkillRegistry(storage_path=skills_file)
            reg.register_draft(
                SkillDraft(
                    skill_id="smart_meter_clamp",
                    device_name="Utility Clamp Meter",
                    description="Reads live circuit wattage locally.",
                    target_agent="Energy",
                    gemma_prompt="Summarize current circuit load.",
                    python_code="def read_watts(): return 4800\n",
                    status="approved",
                    created_at="2026-04-01T12:00:00Z",
                    approved_at="2026-04-01T12:01:00Z",
                )
            )
            with patch.dict(os.environ, {"GEMBASSY_SKILLS_PATH": str(skills_file)}, clear=False):
                state = get_scenario("call_at_3")
                state.sections.setdefault("skills", {})["smart_meter_clamp"] = (
                    "Utility circuit drawing 4.8 kW continuous load."
                )
                energy_priv = json.dumps(state.private_data_for("Energy"))
                security_priv = json.dumps(state.private_data_for("Security"))
                host_priv = json.dumps(state.private_data_for("Host"))

            self.assertIn("4.8 kW", energy_priv)
            self.assertNotIn("4.8 kW", security_priv)
            self.assertNotIn("4.8 kW", host_priv)

    def test_unicode_camel_case_and_real_qat_turns_pass_corrupted_check(self) -> None:
        valid_samples = [
            "Indoor temperature is 21°C; café terrace blind lowered and naïve forecast is dry.",
            "LiteRT and OpenAI local endpoints on macOS arm64 are healthy at 42.5 tok/s.",
            "リビングの照明を消して、玄関を施錠しました。",
            "Delaying the washer's 3:12 pm loud spin to 7:00 pm off-peak (9p/kWh).",
            "Someone just walked out the side gate carrying a blue exercise ball.",
            "Desk lamps set to 10000 lumens    ok.",
            "Grid export limit is 111111 Wh overnight.",
        ]
        for sample in valid_samples:
            self.assertFalse(looks_corrupted(sample), msg=f"False positive on: {sample}")

        corrupted_samples = [
            "Desk lamps set to llllll brightness.",
            "Pausing <unused42> the download.",
            "Check theRUBBER seal.",
            "Grab yourandr keys.",
        ]
        for bad in corrupted_samples:
            self.assertTrue(looks_corrupted(bad), msg=f"Missed corruption on: {bad}")

    def test_parse_lights_intent_handles_negation_and_compound_clauses(self) -> None:
        compound = parse_lights_intent(
            "Setting office desks to 100% daylight and keeping hallway lights off."
        )
        self.assertIsNotNone(compound)
        assert compound is not None
        self.assertEqual(compound["intent"], "daylight")
        self.assertTrue(compound["on"])
        self.assertEqual(compound["brightness"], 254)
        self.assertEqual(compound["color_temp"], 153)

        exclaim = parse_lights_intent("Don't turn off the lights! Brighten the desk.")
        self.assertIsNotNone(exclaim)
        assert exclaim is not None
        self.assertEqual(exclaim["intent"], "bright")
        self.assertTrue(exclaim["on"])

        left_off = parse_lights_intent(
            "I left the hallway lights off and set office desks to daylight."
        )
        self.assertIsNotNone(left_off)
        assert left_off is not None
        self.assertEqual(left_off["intent"], "daylight")
        self.assertTrue(left_off["on"])

        self.assertIsNone(
            parse_lights_intent("I won't turn off the office lights while you're still working.")
        )
        self.assertIsNone(
            parse_lights_intent("Do not switch on the bedroom lamps.")
        )

        warm = parse_lights_intent("Dimming the bedroom lamps to 20% warm glow.")
        self.assertIsNotNone(warm)
        assert warm is not None
        self.assertEqual(warm["intent"], "warm_dim")
        self.assertTrue(warm["on"])

    async def test_failed_hue_actuation_does_not_mutate_lights_state_section(self) -> None:
        state = get_scenario("call_at_3")
        initial_lights = state.sections["lights"]["lights"]
        unreachable_bridge = PhilipsHueBridge(
            bridge_ip="127.0.0.1:9",
            api_key="test-hue-key",
            load_saved=False,
        )
        with patch.object(unreachable_bridge, "_request", return_value=(None, 0)):
            turns = await run_council(
                user_message="Big video call at 3. Nothing can go wrong",
                runner=MockLLMRunner(),
                state=state,
                actuate=True,
                include_passes=True,
                hue_bridge=unreachable_bridge,
            )

        lights_turn = {t["agent"]: t for t in turns}["Lights"]
        self.assertIsNotNone(lights_turn["actuation"])
        self.assertFalse(lights_turn["actuation"]["ok"])
        self.assertEqual(lights_turn["state_changes"], [])
        self.assertEqual(state.sections["lights"]["lights"], initial_lights)

    async def test_unrelated_chat_after_camera_watch_does_not_trigger_sixth_host_turn(self) -> None:
        runner = MockLLMRunner()
        bridge = PhilipsHueBridge(bridge_ip=None, api_key=None, load_saved=False)
        state = get_scenario("side_gate")
        state.sections.setdefault("skills", {})["side_gate_camera"] = (
            "A person carrying a large blue exercise ball walked out through the side gate."
        )

        wifi_turns = await run_council(
            user_message="How is the Wi-Fi network bandwidth looking?",
            runner=runner,
            state=state,
            actuate=False,
            include_passes=True,
            hue_bridge=bridge,
        )
        self.assertEqual(
            [t["agent"] for t in wifi_turns],
            ["Host", "Security", "Energy", "Weather", "Lights"],
        )
        self.assertNotIn("yoga", wifi_turns[-1]["content"].lower())

    def test_multilingual_ascii_units_and_daytime_lock_and_hyphenated_light_clauses(self) -> None:
        # 1. CJK / non-Latin replies containing ASCII units or identifiers must not be flagged corrupted.
        self.assertFalse(looks_corrupted("室温は21°C、Wi-Fiは正常です。"))
        self.assertFalse(looks_corrupted("거실 온도는 22°C이고 Wi-Fi는 정상입니다."))
        # Genuine intra-token script fusion (Latin + Devanagari glued in one token) is still caught.
        self.assertTrue(looks_corrupted("Pausing theलाइट download until 4pm."))

        # 2. Daytime `call_at_3` lock phrasing must never arm the night alarm unless arming is stated.
        call_state = get_scenario("call_at_3")
        no_alarm_changes = _apply_specialist_state_updates(
            "Security",
            "I'm locking the side gate for your call.",
            call_state,
        )
        self.assertEqual(no_alarm_changes, [])
        self.assertIn("disarmed", call_state.sections["doors_and_alarm"]["doors_and_alarm"].lower())

        unlocked_daytime = get_scenario("call_at_3")
        unlocked_daytime.set_section_value(
            "doors_and_alarm", "Front door unlocked, side gate closed, alarm disarmed"
        )
        lock_only_changes = _apply_specialist_state_updates(
            "Security",
            "Locking the front door for your call.",
            unlocked_daytime,
        )
        self.assertEqual(len(lock_only_changes), 1)
        self.assertIn("DISARMED", lock_only_changes[0]["value"])
        self.assertNotIn(" night alarm ARMED", lock_only_changes[0]["value"])

        arm_changes = _apply_specialist_state_updates(
            "Security",
            "Arming the night alarm now.",
            get_scenario("call_at_3"),
        )
        self.assertEqual(len(arm_changes), 1)
        self.assertIn("ARMED", arm_changes[0]["value"])

        # 3. Conversational "No worries - ..." / "No problem ..." must not suppress light actuation.
        hyphen_off = parse_lights_intent("No worries - turning all indoor lights off.")
        self.assertIsNotNone(hyphen_off)
        assert hyphen_off is not None
        self.assertEqual(hyphen_off["intent"], "off")
        self.assertFalse(hyphen_off["on"])

        no_prob_daylight = parse_lights_intent(
            "No problem turning the office lights to full daylight."
        )
        self.assertIsNotNone(no_prob_daylight)
        assert no_prob_daylight is not None
        self.assertEqual(no_prob_daylight["intent"], "daylight")


if __name__ == "__main__":
    unittest.main()
