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

"""End-to-end CLI subprocess and offline Material 3 web dashboard tests for Gembassy."""

from __future__ import annotations

import http.client
import importlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import socket
import struct
import subprocess
import sys
import tempfile
import threading
from typing import Any, Dict, List, Optional, Tuple
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request
import zlib

from gembassy.cli.dashboard import create_dashboard_server
from gembassy.cli.main import main as cli_main
from gembassy.engine.hardware import SystemInfo
from gembassy.integrations.hue import PhilipsHueBridge
from gembassy.skills.registry import SkillDraft, SkillRegistry

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"

_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _make_tiny_png(rgb: tuple[int, int, int] = (80, 140, 200)) -> bytes:
    """Create a valid 1x1 RGB PNG image using stdlib `struct` + `zlib`."""

    def _chunk(chunk_type: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(chunk_type + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + chunk_type + payload + struct.pack(">I", crc)

    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
        + _chunk(b"IDAT", zlib.compress(b"\x00" + bytes(rgb)))
        + _chunk(b"IEND", b"")
    )


def _parse_sse_stream(raw_text: str) -> List[Tuple[str, Dict[str, Any]]]:
    """Parse an SSE stream (`event: ...\\ndata: ...\\n\\n`) into `(event_name, payload)` pairs."""
    events: List[Tuple[str, Dict[str, Any]]] = []
    for block in raw_text.split("\n\n"):
        cleaned = block.strip()
        if not cleaned:
            continue
        event_name = "message"
        data_lines: List[str] = []
        for line in cleaned.splitlines():
            if line.startswith("event:"):
                event_name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:") :].strip())
        if data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


class CLISubprocessAndRunnerTests(unittest.TestCase):
    """Tests `gembassy` CLI subcommands (`doctor`, `chat`, `skill`, `watch`, `benchmark`)."""

    def _run_cli_subprocess(
        self,
        args: List[str],
        tmp_home: Path,
        extra_env: Optional[Dict[str, str]] = None,
        cwd: Optional[Path] = None,
    ) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        existing_py = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{existing_py}" if existing_py else str(SRC_DIR)
        env["HOME"] = str(tmp_home)
        env["GEMBASSY_SKILLS_PATH"] = str(tmp_home / "skills.json")
        env["HUE_BRIDGE_IP"] = ""
        env["HUE_API_KEY"] = ""
        env["NO_COLOR"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        if extra_env:
            env.update(extra_env)

        return subprocess.run(
            [sys.executable, "-m", "gembassy", *args],
            cwd=str(cwd or tmp_home),
            env=env,
            capture_output=True,
            text=True,
            timeout=30.0,
            check=False,
        )

    def test_cli_watch_default_sample_frames_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            proc = self._run_cli_subprocess(
                [
                    "watch",
                    "--backend",
                    "mock",
                    "--scenario",
                    "side_gate",
                ],
                Path(tmp_dir),
                cwd=REPO_ROOT,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
            self.assertIn("Security", proc.stdout)
            self.assertIn("Host", proc.stdout)
            self.assertIn("exercise ball", proc.stdout.lower())

            missing_proc = self._run_cli_subprocess(
                [
                    "watch",
                    "data/sample_frames",
                    "--backend",
                    "mock",
                ],
                Path(tmp_dir),
                cwd=REPO_ROOT,
            )
            self.assertEqual(missing_proc.returncode, 1)
            self.assertIn("not found", missing_proc.stdout.lower())

    def test_cli_skill_approve_missing_skill_exits_cleanly_without_traceback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            proc = self._run_cli_subprocess(
                ["skill", "approve", "no_such_skill"],
                Path(tmp_dir),
            )
            self.assertEqual(proc.returncode, 1)
            self.assertNotIn("Traceback", proc.stderr)
            self.assertNotIn("Traceback", proc.stdout)
            self.assertIn("no_such_skill", proc.stdout)

    def test_cmd_hue_setup_redacts_paired_api_key_from_stdout(self) -> None:
        stdout_buf = io.StringIO()
        with (
            patch("builtins.input", return_value=""),
            patch.object(PhilipsHueBridge, "discover_bridge", return_value="192.168.1.20"),
            patch.object(
                PhilipsHueBridge,
                "pair_button",
                return_value=(True, "super-secret-hue-token"),
            ),
            patch("sys.stdout", stdout_buf),
        ):
            rc = cli_main(["hue-setup", "--ip", "192.168.1.20"])

        rendered = stdout_buf.getvalue()
        self.assertEqual(rc, 0)
        self.assertNotIn("super-secret-hue-token", rendered)
        self.assertIn("hue_config.json", rendered)

    def test_cli_doctor_reports_hardware_and_setup_commands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            proc = self._run_cli_subprocess(
                ["doctor"],
                Path(tmp_dir),
                extra_env={"OLLAMA_HOST": "http://127.0.0.1:9"},
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
            out = proc.stdout
            self.assertIn("Gembassy", out)
            self.assertIn("Operating System", out)
            self.assertIn("Accelerator", out)
            self.assertIn("Philips Hue", out)
            self.assertTrue("ollama" in out.lower() or "litert" in out.lower())

    def test_cli_chat_mock_scenario_call_at_3_exports_valid_run_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            export_path = root / "call_at_3_log.json"
            user_prompt = "Big video call at 3. Nothing can go wrong"

            proc = self._run_cli_subprocess(
                [
                    "chat",
                    "--backend",
                    "mock",
                    "--scenario",
                    "call_at_3",
                    "--message",
                    user_prompt,
                    "--export-log",
                    str(export_path),
                ],
                root,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
            out = proc.stdout
            self.assertIn("SIMULATED LLM", out)
            for agent_name in ("Host", "Security", "Energy", "Weather", "Lights"):
                self.assertIn(agent_name, out)
            self.assertIn("verified", out.lower())

            self.assertTrue(export_path.exists())
            log_data = json.loads(export_path.read_text(encoding="utf-8"))
            self.assertTrue(log_data["is_simulated"])
            self.assertEqual(log_data["scenario_id"], "call_at_3")
            self.assertEqual(log_data["user_message"], user_prompt)
            self.assertEqual(len(log_data["turns"]), 5)
            agents = [t["agent"] for t in log_data["turns"]]
            self.assertEqual(agents, ["Host", "Security", "Energy", "Weather", "Lights"])

    def test_cli_chat_auto_fails_cleanly_without_silent_mock_fallback(self) -> None:
        offline_info = SystemInfo(
            os_name="Linux",
            os_display="Linux",
            arch="x86_64",
            cpu_brand="Test x86_64 CPU",
            total_ram_gb=32.0,
            accelerator="CPU",
            ollama_reachable=False,
            ollama_models=[],
            litert_bin=None,
            litert_available=False,
            extras={},
        )
        stdout_buf = io.StringIO()
        with (
            patch.dict(os.environ, {"GEMBASSY_API_BASE": "", "OLLAMA_HOST": ""}, clear=False),
            patch("gembassy.engine.llm_runner.detect_system_info", return_value=offline_info),
            patch("sys.stdout", stdout_buf),
        ):
            rc = cli_main(["chat", "--backend", "auto", "--message", "Test"])
        rendered = stdout_buf.getvalue()
        self.assertEqual(rc, 2)
        self.assertIn("--backend mock", rendered)
        self.assertIn("ollama", rendered.lower())

    def test_cli_skill_list_watch_and_benchmark_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)

            # 1. skill list
            skill_proc = self._run_cli_subprocess(["skill", "list"], root)
            self.assertEqual(skill_proc.returncode, 0, msg=skill_proc.stderr or skill_proc.stdout)
            self.assertIn("side_gate_camera", skill_proc.stdout)

            # 2. watch <frames_dir> --backend mock
            frames_dir = root / "frames"
            frames_dir.mkdir()
            (frames_dir / "frame_01.png").write_bytes(_make_tiny_png((20, 80, 160)))
            (frames_dir / "frame_02.png").write_bytes(_make_tiny_png((40, 100, 180)))
            watch_log = root / "watch_log.json"
            watch_proc = self._run_cli_subprocess(
                [
                    "watch",
                    str(frames_dir),
                    "--backend",
                    "mock",
                    "--export-log",
                    str(watch_log),
                ],
                root,
            )
            self.assertEqual(watch_proc.returncode, 0, msg=watch_proc.stderr or watch_proc.stdout)
            self.assertIn("Security", watch_proc.stdout)
            self.assertIn("Host", watch_proc.stdout)
            self.assertTrue(watch_log.exists())

            # 3. benchmark --backend mock --iterations 1
            bench_log = root / "bench.json"
            bench_proc = self._run_cli_subprocess(
                [
                    "benchmark",
                    "--backend",
                    "mock",
                    "--iterations",
                    "1",
                    "--export-log",
                    str(bench_log),
                ],
                root,
            )
            self.assertEqual(bench_proc.returncode, 0, msg=bench_proc.stderr or bench_proc.stdout)
            self.assertTrue(bench_log.exists())
            bench_data = json.loads(bench_log.read_text(encoding="utf-8"))
            self.assertTrue(bench_data["is_simulated"])
            self.assertGreaterEqual(len(bench_data["results"]), 1)


class TerminalMarkupEscapingTests(unittest.TestCase):
    """Bracketed text (pip extras, actuation tags, model output) must print verbatim."""

    _MODEL_TEXT = "Use [bold]caution[/bold] and run pip install -e \".[litert]\" [off]"

    def _render(self, use_rich: bool) -> str:
        cli = importlib.import_module("gembassy.cli.main")

        buf = io.StringIO()
        if use_rich:
            from rich.console import Console

            console = Console(file=buf, no_color=True, width=400, highlight=False)
            ctx = (patch.object(cli, "_HAS_RICH", True), patch.object(cli, "_CONSOLE", console))
        else:
            ctx = (patch.object(cli, "_HAS_RICH", False), patch("sys.stdout", buf))
        with ctx[0], ctx[1]:
            cli._print_banner("Quickstart", cli._os_setup_instructions("Linux"))
            cli._print_turn(
                {
                    "agent": "Lights",
                    "role": "Every light",
                    "content": self._MODEL_TEXT,
                    "passed": False,
                    "latency_sec": 0.74,
                    "tok_sec": 60.1,
                    "actuation": {
                        "ok": True,
                        "verified": True,
                        "simulated": True,
                        "action": "off",
                        "lights": [{"name": "Office Desks"}, {"name": "Office Bed"}],
                    },
                }
            )
        return buf.getvalue()

    def _assert_verbatim(self, out: str) -> None:
        self.assertIn('pip install -e ".[litert]"', out)
        self.assertIn(self._MODEL_TEXT, out)
        self.assertIn("lights: Office Desks, Office Bed [off] -> verified (simulated)", out)
        self.assertIn("[0.7s · 60.1 tok/s]", out)
        self.assertNotIn("[/dim]", out)
        self.assertNotIn("[bold cyan]", out)

    def test_plain_text_output_keeps_brackets(self) -> None:
        self._assert_verbatim(self._render(use_rich=False))

    @unittest.skipUnless(importlib.util.find_spec("rich"), "rich is not installed")
    def test_rich_output_keeps_brackets(self) -> None:
        self._assert_verbatim(self._render(use_rich=True))

    def _render_doctor(self, use_rich: bool) -> str:
        cli = importlib.import_module("gembassy.cli.main")
        no_litert = SystemInfo(
            os_name="Linux",
            os_display="Linux",
            arch="x86_64",
            cpu_brand="Test x86_64 CPU",
            total_ram_gb=32.0,
            accelerator="CPU",
            litert_available=False,
            extras={},
        )
        buf = io.StringIO()
        if use_rich:
            from rich.console import Console

            console = Console(file=buf, no_color=True, width=400, highlight=False)
            ctx = (patch.object(cli, "_HAS_RICH", True), patch.object(cli, "_CONSOLE", console))
        else:
            ctx = (patch.object(cli, "_HAS_RICH", False), patch("sys.stdout", buf))
        with ctx[0], ctx[1], patch.object(cli, "detect_system_info", return_value=no_litert):
            self.assertEqual(cli.cmd_doctor(None), 0)
        return buf.getvalue()

    def test_plain_doctor_table_keeps_litert_extra(self) -> None:
        self.assertIn('Not installed (`pip install -e ".[litert]"`)', self._render_doctor(False))

    @unittest.skipUnless(importlib.util.find_spec("rich"), "rich is not installed")
    def test_rich_doctor_table_keeps_litert_extra(self) -> None:
        self.assertIn('Not installed (`pip install -e ".[litert]"`)', self._render_doctor(True))

    def test_plain_table_wraps_long_cells_to_terminal_width(self) -> None:
        cli = importlib.import_module("gembassy.cli.main")
        long_summary = " ".join(["summarizes people and objects at the side gate"] * 6)
        buf = io.StringIO()
        with (
            patch.object(cli, "_HAS_RICH", False),
            patch("sys.stdout", buf),
            patch.object(cli.shutil, "get_terminal_size", return_value=os.terminal_size((80, 24))),
        ):
            cli._print_table(
                "Skills",
                ["Skill ID", "Status", "Summary"],
                [["side_gate_camera", "approved", long_summary]],
            )
        lines = buf.getvalue().splitlines()
        self.assertLessEqual(max(len(line) for line in lines), 80)
        self.assertEqual(
            " ".join(line.split(" | ")[-1].strip() for line in lines if " | " in line[:20]),
            f"Summary {long_summary}",
        )

    def test_escape_and_plain_render_round_trip(self) -> None:
        cli = importlib.import_module("gembassy.cli.main")

        samples = ("[off]", "a [b] c", "[/x]", "C:\\frames\\", "\\[bold]", "x [#fff] y", "[0.9s]")
        for rich_escape in (cli._rich_escape, None):
            with patch.object(cli, "_rich_escape", rich_escape):
                for raw in samples:
                    rendered = cli._strip_markup(f"[bold]{cli._esc(raw)}[/bold]")
                    self.assertEqual(rendered, raw, msg=(raw, rich_escape))

    def test_trailing_odd_backslashes_never_swallow_closing_markup_tags(self) -> None:
        cli = importlib.import_module("gembassy.cli.main")
        tricky = "trail\\\\\\"
        plain_rendered = cli._strip_markup(f"[bold]{cli._esc(tricky)}[/bold]")
        self.assertNotIn("[/bold]", plain_rendered)
        if importlib.util.find_spec("rich"):
            from rich.console import Console

            buf = io.StringIO()
            console = Console(file=buf, no_color=True, width=200, highlight=False)
            console.print(f"[bold]{cli._esc(tricky)}[/bold]")
            self.assertNotIn("[/bold]", buf.getvalue())


class DashboardWebServerTests(unittest.TestCase):
    """End-to-end tests against `dashboard.py` on an ephemeral localhost port (`port=0`)."""

    def setUp(self) -> None:
        from gembassy.integrations.hue import reset_hue_bridge

        self._tmp = tempfile.TemporaryDirectory()
        self._env_patch = patch.dict(
            os.environ,
            {
                "HUE_BRIDGE_IP": "",
                "HUE_API_KEY": "",
                "GEMBASSY_HUE_CONFIG": str(Path(self._tmp.name) / "hue_config.json"),
                "GEMBASSY_SKILLS_PATH": str(Path(self._tmp.name) / "skills.json"),
            },
            clear=False,
        )
        self._env_patch.start()
        reset_hue_bridge()
        self.server = create_dashboard_server(
            host="127.0.0.1",
            port=0,
            backend="mock",
            initial_scenario="call_at_3",
        )
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        from gembassy.integrations.hue import reset_hue_bridge

        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2.0)
        self._env_patch.stop()
        reset_hue_bridge()
        self._tmp.cleanup()

    def _http_get(self, path: str) -> Tuple[int, Dict[str, str], bytes]:
        req = urllib.request.Request(f"{self.base_url}{path}", method="GET")
        with _DIRECT_OPENER.open(req, timeout=10.0) as resp:
            return resp.status, dict(resp.headers.items()), resp.read()

    def _http_post_json(
        self, path: str, payload: Dict[str, Any]
    ) -> Tuple[int, Dict[str, str], bytes]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=body,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        try:
            with _DIRECT_OPENER.open(req, timeout=15.0) as resp:
                return resp.status, dict(resp.headers.items()), resp.read()
        except urllib.error.HTTPError as exc:
            return exc.code, dict(exc.headers.items()), exc.read()

    def test_get_root_html_is_100_percent_offline_and_free_of_retired_strings(self) -> None:
        status, headers, raw_body = self._http_get("/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", headers.get("Content-Type", ""))
        html = raw_body.decode("utf-8")

        # 1. Zero external CDN script or stylesheet dependencies.
        for external_cdn in ("cdn.tailwindcss.com", "fonts.googleapis.com", "fonts.gstatic.com"):
            self.assertNotIn(external_cdn, html.lower())

        external_scripts = re.findall(
            r"<script\b[^>]*\bsrc\s*=\s*['\"]https?://",
            html,
            flags=re.IGNORECASE,
        )
        external_links = re.findall(
            r"<link\b[^>]*\bhref\s*=\s*['\"]https?://",
            html,
            flags=re.IGNORECASE,
        )
        self.assertEqual(external_scripts, [])
        self.assertEqual(external_links, [])

        # 2. Core Material 3 household landmarks are present.
        self.assertIn("Gembassy", html)
        for agent_name in ("Host", "Security", "Energy", "Weather", "Lights"):
            self.assertIn(agent_name, html)

    def test_head_requests_and_public_state_redacts_hue_bridge_ip(self) -> None:
        head_root_status, head_root_headers, head_root_body = self._http_raw_request("HEAD", "/")
        self.assertEqual(head_root_status, 200)
        self.assertEqual(head_root_body, b"")
        self.assertGreater(int(head_root_headers.get("Content-Length", "0")), 0)

        head_state_status, head_state_headers, head_state_body = self._http_raw_request(
            "HEAD", "/api/state"
        )
        self.assertEqual(head_state_status, 200)
        self.assertEqual(head_state_body, b"")
        self.assertGreater(int(head_state_headers.get("Content-Length", "0")), 0)

        status, _, raw_state = self._http_get("/api/state")
        self.assertEqual(status, 200)
        state = json.loads(raw_state.decode("utf-8"))
        self.assertNotIn("hue_bridge_ip", state["system"])

    def test_state_and_scenario_endpoints_reflect_private_slices_and_updates(self) -> None:
        status, _, raw_state = self._http_get("/api/state")
        self.assertEqual(status, 200)
        state = json.loads(raw_state.decode("utf-8"))

        self.assertEqual(state["scenario_id"], "call_at_3")
        self.assertTrue(state["is_simulated"])
        self.assertTrue(state["backend"]["is_simulated"])
        self.assertEqual(
            [a["name"] for a in state["agents"]],
            ["Host", "Security", "Energy", "Weather", "Lights"],
        )
        scenario_ids = [s["scenario_id"] for s in state["scenarios"]]
        self.assertEqual(
            scenario_ids,
            ["call_at_3", "bedtime", "leaving_home", "side_gate"],
        )

        # Switch scenario via POST /api/scenario.
        sc_status, _, raw_sc = self._http_post_json(
            "/api/scenario", {"scenario_id": "bedtime"}
        )
        self.assertEqual(sc_status, 200)
        sc_data = json.loads(raw_sc.decode("utf-8"))
        self.assertTrue(sc_data["ok"])
        self.assertEqual(sc_data["scenario_id"], "bedtime")

        # Reject unknown scenario cleanly with HTTP 400.
        bad_status, _, raw_bad = self._http_post_json(
            "/api/scenario", {"scenario_id": "invalid_preset"}
        )
        self.assertEqual(bad_status, 400)
        self.assertFalse(json.loads(raw_bad.decode("utf-8"))["ok"])

        # Live sensor mutation via POST /api/state.
        upd_status, _, raw_upd = self._http_post_json(
            "/api/state",
            {
                "section": "weather",
                "key": "conditions",
                "value": "Clear night, 9 C",
            },
        )
        self.assertEqual(upd_status, 200)
        upd_data = json.loads(raw_upd.decode("utf-8"))
        self.assertEqual(upd_data["sections"]["weather"]["conditions"], "Clear night, 9 C")

    def test_post_chat_executes_council_with_pass_gating_and_actuation(self) -> None:
        status, _, raw_chat = self._http_post_json(
            "/api/chat",
            {
                "scenario_id": "bedtime",
                "message": "Going to bed. Shut everything down.",
            },
        )
        self.assertEqual(status, 200)
        data = json.loads(raw_chat.decode("utf-8"))
        self.assertTrue(data["ok"])
        self.assertTrue(data["is_simulated"])
        self.assertEqual(data["scenario_id"], "bedtime")
        self.assertEqual(len(data["turns"]), 5)

        by_agent = {t["agent"]: t for t in data["turns"]}
        self.assertTrue(by_agent["Energy"]["passed"])
        self.assertTrue(by_agent["Weather"]["passed"])
        self.assertFalse(by_agent["Host"]["passed"])
        self.assertFalse(by_agent["Security"]["passed"])
        self.assertFalse(by_agent["Lights"]["passed"])
        self.assertIsNotNone(by_agent["Lights"].get("actuation"))
        self.assertTrue(by_agent["Lights"]["actuation"]["verified"])

        # Verify GET /api/export-log includes the recorded run.
        exp_status, _, raw_exp = self._http_get("/api/export-log")
        self.assertEqual(exp_status, 200)
        exported = json.loads(raw_exp.decode("utf-8"))
        self.assertTrue(exported["is_simulated"])
        self.assertGreaterEqual(len(exported["runs"]), 1)

    def test_post_chat_stream_emits_sse_events_end_to_end(self) -> None:
        status, headers, raw_sse = self._http_post_json(
            "/api/chat/stream",
            {
                "scenario_id": "call_at_3",
                "message": "Big video call at 3. Nothing can go wrong",
            },
        )
        self.assertEqual(status, 200)
        self.assertIn("text/event-stream", headers.get("Content-Type", ""))

        events = _parse_sse_stream(raw_sse.decode("utf-8"))
        event_names = [name for name, _ in events]

        self.assertEqual(event_names[0], "meta")
        self.assertEqual(event_names[-1], "done")
        self.assertEqual(event_names.count("turn_start"), 5)
        self.assertEqual(event_names.count("turn"), 5)
        self.assertGreaterEqual(event_names.count("actuation"), 1)
        self.assertGreaterEqual(event_names.count("state_update"), 5)

        meta_payload = events[0][1]
        self.assertTrue(meta_payload["is_simulated"])
        self.assertEqual(meta_payload["scenario_id"], "call_at_3")

        done_payload = events[-1][1]
        self.assertEqual(len(done_payload["turns"]), 5)
        turn_agents = [t["agent"] for t in done_payload["turns"]]
        self.assertEqual(
            turn_agents,
            ["Host", "Security", "Energy", "Weather", "Lights"],
        )

    def test_post_watch_endpoint_analyzes_local_frames_and_correlates_calendar(self) -> None:
        frames_dir = Path(self._tmp.name) / "watch_frames"
        frames_dir.mkdir()
        (frames_dir / "frame_01.png").write_bytes(_make_tiny_png((50, 100, 150)))
        (frames_dir / "frame_02.png").write_bytes(_make_tiny_png((70, 120, 170)))

        status, _, raw_watch = self._http_post_json(
            "/api/watch",
            {
                "path": str(frames_dir),
                "scenario_id": "side_gate",
                "message": "Check the side gate.",
            },
        )
        self.assertEqual(status, 200)
        data = json.loads(raw_watch.decode("utf-8"))
        self.assertTrue(data["ok"])
        self.assertEqual(data["frame_count"], 2)
        self.assertIn("exercise ball", data["observation"].lower())

        by_agent = {t["agent"]: t for t in data["turns"]}
        self.assertFalse(by_agent["Security"]["passed"])
        self.assertFalse(by_agent["Host"]["passed"])
        self.assertIn("yoga", by_agent["Host"]["content"].lower())

    def test_post_watch_default_path_uses_bundled_sample_frames(self) -> None:
        status, _, raw_watch = self._http_post_json("/api/watch", {})
        self.assertEqual(status, 200)
        data = json.loads(raw_watch.decode("utf-8"))
        self.assertTrue(data["ok"])
        self.assertGreaterEqual(data["frame_count"], 1)
        self.assertIn("exercise ball", data["observation"].lower())

        by_agent = {t["agent"]: t for t in data["turns"]}
        self.assertFalse(by_agent["Security"]["passed"])
        self.assertFalse(by_agent["Host"]["passed"])
        self.assertIn("yoga", by_agent["Host"]["content"].lower())

    def test_post_watch_preserves_live_sensor_edits_and_routes_custom_skill_edits(self) -> None:
        # 1. Switch to `side_gate`, edit `calendar`, and run `/api/watch` without `scenario_id`.
        sc_status, _, _ = self._http_post_json("/api/scenario", {"scenario_id": "side_gate"})
        self.assertEqual(sc_status, 200)
        upd_status, _, _ = self._http_post_json(
            "/api/state",
            {
                "section": "calendar",
                "value": "6:30 pm: Yoga in the park · 8:15 pm: Late grocery delivery",
            },
        )
        self.assertEqual(upd_status, 200)

        watch_status, _, raw_watch = self._http_post_json("/api/watch", {})
        self.assertEqual(watch_status, 200)
        watch_data = json.loads(raw_watch.decode("utf-8"))
        self.assertIn(
            "Late grocery delivery",
            watch_data["state"]["sections"]["calendar"]["calendar"],
        )

        # 2. Register an approved custom skill and verify `/api/state` writes to `sections["skills"]`.
        skills_path = Path(os.environ["GEMBASSY_SKILLS_PATH"])
        reg = SkillRegistry(storage_path=skills_path)
        reg.register_draft(
            SkillDraft(
                skill_id="garden_cam",
                device_name="Garden Cam",
                description="Monitors garden latch.",
                target_agent="Security",
                gemma_prompt="Check latch.",
                python_code="def check(): return True\n",
                status="approved",
                approved_at="2026-04-01T12:00:00Z",
            )
        )
        skill_upd_status, _, raw_skill_upd = self._http_post_json(
            "/api/state",
            {"section": "garden_cam", "value": "Garden gate latched tight"},
        )
        self.assertEqual(skill_upd_status, 200)
        skill_upd_data = json.loads(raw_skill_upd.decode("utf-8"))
        self.assertEqual(
            skill_upd_data["sections"]["skills"]["garden_cam"],
            "Garden gate latched tight",
        )
        self.assertNotIn("garden_cam", {k for k in skill_upd_data["sections"] if k != "skills"})

    def test_post_watch_runs_requested_skill_id(self) -> None:
        status, _, raw_watch = self._http_post_json("/api/watch", {"skill_id": "no_such_skill"})
        self.assertEqual(status, 400)
        self.assertIn("Unknown skill 'no_such_skill'", json.loads(raw_watch.decode("utf-8"))["error"])

        status, _, raw_watch = self._http_post_json("/api/watch", {"skill_id": "side_gate_camera"})
        self.assertEqual(status, 200)
        data = json.loads(raw_watch.decode("utf-8"))
        self.assertEqual(data["observation_detail"]["skill_id"], "side_gate_camera")

    def test_post_state_tariff_edit_and_natural_bedtime_phrasing_in_mock_mode(self) -> None:
        upd_status, _, _ = self._http_post_json(
            "/api/state",
            {
                "section": "tariff",
                "value": "Plunge pricing: -4.2p/kWh until 4:30 pm",
            },
        )
        self.assertEqual(upd_status, 200)

        chat_status, _, raw_chat = self._http_post_json(
            "/api/chat",
            {"message": "How does the electricity tariff look right now?"},
        )
        self.assertEqual(chat_status, 200)
        chat_data = json.loads(raw_chat.decode("utf-8"))
        self.assertTrue(chat_data["ok"])
        tariff_turns = {t["agent"]: t for t in chat_data["turns"]}
        self.assertFalse(tariff_turns["Energy"]["passed"])
        self.assertIn("-4.2p/kWh", tariff_turns["Energy"]["content"])
        self.assertNotIn("washer", tariff_turns["Energy"]["content"].lower())
        self.assertTrue(tariff_turns["Security"]["passed"])
        self.assertTrue(tariff_turns["Weather"]["passed"])
        self.assertTrue(tariff_turns["Lights"]["passed"])

        bed_status, _, raw_bed = self._http_post_json(
            "/api/chat",
            {
                "scenario_id": "bedtime",
                "message": "Heading up to bed.",
            },
        )
        self.assertEqual(bed_status, 200)
        bed_data = json.loads(raw_bed.decode("utf-8"))
        self.assertTrue(bed_data["ok"])
        bed_turns = {t["agent"]: t for t in bed_data["turns"]}
        self.assertFalse(bed_turns["Host"]["passed"])
        self.assertFalse(bed_turns["Security"]["passed"])
        self.assertFalse(bed_turns["Lights"]["passed"])
        self.assertTrue(bed_turns["Energy"]["passed"])
        self.assertTrue(bed_turns["Weather"]["passed"])

    def _http_raw_request(
        self,
        method: str,
        path: str,
        body: bytes | None = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> Tuple[int, Dict[str, str], bytes]:
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=body,
            method=method,
            headers=headers or {},
        )
        try:
            with _DIRECT_OPENER.open(req, timeout=10.0) as resp:
                return resp.status, dict(resp.headers.items()), resp.read()
        except urllib.error.HTTPError as exc:
            return exc.code, dict(exc.headers.items()), exc.read()

    def test_security_headers_static_assets_and_dom_safety(self) -> None:
        status, headers, _ = self._http_get("/")
        self.assertEqual(status, 200)
        csp = headers.get("Content-Security-Policy", "")
        self.assertIn("default-src 'self'", csp)
        self.assertIn("script-src 'self'", csp)
        self.assertIn("frame-ancestors 'none'", csp)
        self.assertNotIn("unsafe-inline", csp)
        self.assertEqual(headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(headers.get("X-Frame-Options"), "DENY")
        self.assertEqual(headers.get("Referrer-Policy"), "no-referrer")
        self.assertEqual(headers.get("Cache-Control"), "no-store")

        css_status, css_headers, raw_css = self._http_get("/static/styles.css")
        self.assertEqual(css_status, 200)
        self.assertIn("text/css", css_headers.get("Content-Type", ""))
        self.assertIn("--primary:", raw_css.decode("utf-8"))

        js_status, js_headers, raw_js = self._http_get("/static/app.js")
        self.assertEqual(js_status, 200)
        self.assertIn("javascript", js_headers.get("Content-Type", ""))
        js_code = raw_js.decode("utf-8")
        for forbidden_sink in (
            "innerHTML",
            "outerHTML",
            "insertAdjacentHTML",
            "document.write",
            "eval(",
            "localStorage",
            "sessionStorage",
        ):
            self.assertNotIn(forbidden_sink, js_code)
        self.assertIn("/api/watch", js_code)

    def test_csrf_dns_rebinding_method_content_type_and_size_guards(self) -> None:
        # 1. GET /api/scenario must NOT mutate state (405 Method Not Allowed).
        get_sc_status, _, _ = self._http_raw_request("GET", "/api/scenario?scenario_id=bedtime")
        self.assertEqual(get_sc_status, 405)

        # 2. Unsupported HTTP verbs return 405.
        put_status, _, _ = self._http_raw_request("PUT", "/api/state", body=b"{}")
        del_status, _, _ = self._http_raw_request("DELETE", "/api/state")
        self.assertEqual(put_status, 405)
        self.assertEqual(del_status, 405)

        # 3. DNS rebinding Host header check returns 403.
        rebind_status, _, _ = self._http_raw_request(
            "GET",
            "/api/state",
            headers={"Host": "evil-rebind.example:8080"},
        )
        self.assertEqual(rebind_status, 403)

        # 4. Cross-origin POST via Origin or Sec-Fetch-Site returns 403.
        csrf_origin_status, _, _ = self._http_raw_request(
            "POST",
            "/api/chat",
            body=b'{"message":"hi"}',
            headers={
                "Content-Type": "application/json",
                "Origin": "https://evil.example",
            },
        )
        self.assertEqual(csrf_origin_status, 403)

        csrf_fetch_status, _, _ = self._http_raw_request(
            "POST",
            "/api/chat",
            body=b'{"message":"hi"}',
            headers={
                "Content-Type": "application/json",
                "Sec-Fetch-Site": "cross-site",
            },
        )
        self.assertEqual(csrf_fetch_status, 403)

        # 5. Wrong Content-Type returns 415.
        wrong_ct_status, _, _ = self._http_raw_request(
            "POST",
            "/api/chat",
            body=b"message=hi",
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        self.assertEqual(wrong_ct_status, 415)

        # 6. Oversized request body (> 256 KiB) returns 413.
        oversized = b'{"message":"' + (b"A" * 270_000) + b'"}'
        big_status, _, _ = self._http_raw_request(
            "POST",
            "/api/chat",
            body=oversized,
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(big_status, 413)

    def test_wildcard_bind_allows_lan_ip_host_header_and_blocks_dns_rebinding(self) -> None:
        # Simulate `--host 0.0.0.0` LAN access while keeping DNS rebinding protection active.
        with patch.object(self.server, "bind_host", "0.0.0.0"):
            lan_status, _, _ = self._http_raw_request(
                "GET",
                "/api/state",
                headers={"Host": f"192.168.1.50:{self.port}"},
            )
            self.assertEqual(lan_status, 200)

            lan_post_status, _, _ = self._http_raw_request(
                "POST",
                "/api/scenario",
                body=b'{"scenario_id":"bedtime"}',
                headers={
                    "Host": f"192.168.1.50:{self.port}",
                    "Origin": f"http://192.168.1.50:{self.port}",
                    "Content-Type": "application/json",
                },
            )
            self.assertEqual(lan_post_status, 200)

            rebind_status, _, _ = self._http_raw_request(
                "GET",
                "/api/state",
                headers={"Host": f"evil-rebind.example:{self.port}"},
            )
            self.assertEqual(rebind_status, 403)

    def test_watch_endpoint_blocks_traversal_dotfiles_and_outside_paths(self) -> None:
        for blocked_path in ("../outside_dir", "~/.ssh", "/etc/passwd"):
            status, _, raw_resp = self._http_post_json("/api/watch", {"path": blocked_path})
            self.assertIn(status, (400, 403), msg=f"Expected 400/403 for {blocked_path}, got {status}")
            payload = json.loads(raw_resp.decode("utf-8"))
            self.assertFalse(payload["ok"])

    def test_rejected_large_bodies_are_drained_so_client_reads_status(self) -> None:
        big_json = b'{"message":"' + (b"A" * (4 * 1024 * 1024)) + b'"}'
        cases = (
            ({"Content-Type": "application/json"}, 413),
            ({"Content-Type": "text/plain"}, 415),
            ({"Content-Type": "application/json", "Origin": "https://evil.example"}, 403),
        )
        for headers, expected_status in cases:
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15.0)
            try:
                conn.request("POST", "/api/chat", body=big_json, headers=headers)
                resp = conn.getresponse()
                body = json.loads(resp.read().decode("utf-8"))
            finally:
                conn.close()
            self.assertEqual(resp.status, expected_status, msg=headers)
            self.assertEqual(resp.getheader("Connection"), "close", msg=headers)
            self.assertFalse(body["ok"])

    def test_unread_body_is_never_parsed_as_a_second_keep_alive_request(self) -> None:
        smuggled = f"GET /api/state HTTP/1.1\r\nHost: 127.0.0.1:{self.port}\r\n\r\n".encode()
        request = (
            f"POST /api/chat HTTP/1.1\r\nHost: 127.0.0.1:{self.port}\r\n"
            f"Content-Type: text/plain\r\nContent-Length: {len(smuggled)}\r\n"
            "Connection: keep-alive\r\n\r\n"
        ).encode() + smuggled
        received = b""
        with socket.create_connection(("127.0.0.1", self.port), timeout=5.0) as sock:
            sock.sendall(request)
            try:
                while True:
                    chunk = sock.recv(65536)
                    if not chunk:
                        break
                    received += chunk
            except socket.timeout:
                pass
        self.assertEqual(received.count(b"HTTP/1.1 "), 1, msg=received[:400])
        self.assertTrue(received.startswith(b"HTTP/1.1 415"), msg=received[:200])

    def test_watch_preserves_non_side_gate_live_edits_and_custom_skill_and_sensor_focus_attr(
        self,
    ) -> None:
        # 1. Edit `calendar` while on `call_at_3`, then run `/api/watch` with no `scenario_id`.
        upd_status, _, _ = self._http_post_json(
            "/api/state",
            {
                "section": "calendar",
                "value": "3:00 pm: Executive architecture review (custom edit)",
            },
        )
        self.assertEqual(upd_status, 200)

        watch_status, _, raw_watch = self._http_post_json("/api/watch", {})
        self.assertEqual(watch_status, 200)
        watch_data = json.loads(raw_watch.decode("utf-8"))
        self.assertEqual(watch_data["state"]["scenario_id"], "call_at_3")
        self.assertIn(
            "Executive architecture review",
            watch_data["state"]["sections"]["calendar"]["calendar"],
        )

        # 2. Reset to fresh `call_at_3` (no live edits), register a custom draft, verify
        #    unapproved execution is blocked, approve via `/api/skills/approve`, and verify
        #    `/api/watch` stays on `call_at_3` rather than silently switching to `side_gate`.
        sc_status, _, _ = self._http_post_json("/api/scenario", {"scenario_id": "call_at_3"})
        self.assertEqual(sc_status, 200)
        skills_path = Path(os.environ["GEMBASSY_SKILLS_PATH"])
        reg = SkillRegistry(storage_path=skills_path)
        reg.register_draft(
            SkillDraft(
                skill_id="driveway_cam",
                device_name="Driveway Cam",
                description="Checks driveway gate.",
                target_agent="Security",
                gemma_prompt="Inspect driveway frames.",
                python_code="def check(): return True\n",
            )
        )
        unapproved_status, _, _ = self._http_post_json(
            "/api/watch",
            {"skill_id": "driveway_cam", "message": "Check Driveway Cam."},
        )
        self.assertEqual(unapproved_status, 400)

        app_status, _, _ = self._http_post_json(
            "/api/skills/approve",
            {"skill_id": "driveway_cam"},
        )
        self.assertEqual(app_status, 200)

        custom_status, _, raw_custom = self._http_post_json(
            "/api/watch",
            {"skill_id": "driveway_cam", "message": "Check Driveway Cam."},
        )
        self.assertEqual(custom_status, 200)
        custom_data = json.loads(raw_custom.decode("utf-8"))
        self.assertEqual(custom_data["state"]["scenario_id"], "call_at_3")
        self.assertEqual(custom_data["observation_detail"]["skill_id"], "driveway_cam")

        # 3. Verify static `app.js` includes `data-sensor-key` focus-preservation hook.
        js_status, _, raw_js = self._http_get("/static/app.js")
        self.assertEqual(js_status, 200)
        js_text = raw_js.decode("utf-8")
        self.assertIn("data-sensor-key", js_text)


if __name__ == "__main__":
    unittest.main()
