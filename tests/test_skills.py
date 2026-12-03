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

"""Unit and loopback integration tests for Gembassy hybrid skill writer and local camera skill."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import ssl
import stat
import struct
import sys
import tempfile
import threading
import types
from typing import Any, Dict, List
import unittest
from unittest.mock import patch
import zlib

from gembassy.assets import load_bundled_sample_frames
from gembassy.config import create_verified_ssl_context
from gembassy.engine.llm_runner import MockLLMRunner
from gembassy.orchestrator.scenarios import get_scenario
from gembassy.skills.camera_skill import (
    analyze_camera_frames,
    extract_frames,
    run_side_gate_watch,
)
from gembassy.skills.registry import (
    SAFETY_NOTICE,
    SkillApprovalRequiredError,
    SkillDraft,
    SkillError,
    SkillRegistry,
    SkillWriterConfigError,
    approve_skill,
    execute_skill_prompt,
)
from gembassy.skills.skill_writer import (
    _call_gemini_sdk,
    draft_skill_from_docs,
)


def _make_tiny_png(rgb: tuple[int, int, int] = (64, 128, 192)) -> bytes:
    """Build a valid 1x1 RGB PNG image using only the Python standard library."""

    def _chunk(chunk_type: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(chunk_type + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + chunk_type + payload + struct.pack(">I", crc)

    signature = b"\x89PNG\r\n\x1a\n"
    ihdr = _chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
    scanline = b"\x00" + bytes(rgb)
    idat = _chunk(b"IDAT", zlib.compress(scanline))
    iend = _chunk(b"IEND", b"")
    return signature + ihdr + idat + iend


class _MockGeminiServer:
    """Local loopback HTTP stub emulating Gemini `generateContent`."""

    def __init__(self, target_agent: str = "Security") -> None:
        self.requests: List[Dict[str, Any]] = []
        self.target_agent = target_agent
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                raw_bytes = self.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(raw_bytes.decode("utf-8"))
                parent.requests.append(
                    {
                        "path": self.path,
                        "api_key": self.headers.get("x-goog-api-key", ""),
                        "content_type": self.headers.get("Content-Type", ""),
                        "raw_bytes": raw_bytes,
                        "json": payload,
                    }
                )
                generated_skill = {
                    "description": "Samples 1 fps driveway gate frames locally on Gemma 4 E4B.",
                    "target_agent": parent.target_agent,
                    "gemma_prompt": (
                        "Inspect these 1-fps gate frames locally and summarize activity "
                        "in one concise sentence without guessing personal names."
                    ),
                    "python_code": (
                        "from pathlib import Path\n\n"
                        "def read_latest_frames(folder: str) -> list[bytes]:\n"
                        "    return [p.read_bytes() for p in sorted(Path(folder).glob('*.png'))[:8]]\n"
                    ),
                }
                response_body = {
                    "candidates": [
                        {
                            "content": {
                                "role": "model",
                                "parts": [
                                    {
                                        "text": "```json\n"
                                        + json.dumps(generated_skill, indent=2)
                                        + "\n```"
                                    }
                                ],
                            }
                        }
                    ]
                }
                encoded = json.dumps(response_body).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self) -> "_MockGeminiServer":
        self.thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=2.0)


class HybridSkillWriterTests(unittest.TestCase):
    """Tests for `draft_skill_from_docs`, privacy guards, 0600 storage, and human review gating."""

    def test_verified_ssl_context_requires_certificates(self) -> None:
        ctx = create_verified_ssl_context()
        self.assertEqual(ctx.verify_mode, ssl.CERT_REQUIRED)
        self.assertTrue(ctx.check_hostname)

    def test_missing_gemini_api_key_raises_config_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            registry = SkillRegistry(storage_path=Path(tmp_dir) / "skills.json")
            with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
                with self.assertRaises(SkillWriterConfigError) as ctx:
                    draft_skill_from_docs(
                        device_name="Driveway Gate Sensor",
                        docs_text="Plain-text HTTP API manual for local gate snapshots.",
                        api_key="",
                        registry=registry,
                        prefer_rest=True,
                    )
            self.assertIn("GEMINI_API_KEY", str(ctx.exception))

    def test_privacy_guard_blocks_binary_frames_and_data_uris(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            registry = SkillRegistry(storage_path=Path(tmp_dir) / "skills.json")
            png_bytes = _make_tiny_png()

            with self.assertRaises(ValueError) as bin_ctx:
                draft_skill_from_docs(
                    device_name="Gate Camera",
                    docs_text=png_bytes,  # type: ignore[arg-type]
                    api_key="test-key",
                    registry=registry,
                    prefer_rest=True,
                )
            self.assertIn("Privacy guard", str(bin_ctx.exception))

            embedded_media_doc = (
                "Camera snapshot example: data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAUA"
            )
            with self.assertRaises(ValueError) as uri_ctx:
                draft_skill_from_docs(
                    device_name="Gate Camera",
                    docs_text=embedded_media_doc,
                    api_key="test-key",
                    registry=registry,
                    prefer_rest=True,
                )
            self.assertIn("Privacy guard", str(uri_ctx.exception))

    def test_draft_skill_sends_only_docs_text_and_gates_execution_on_approval(self) -> None:
        docs_manual = (
            "# Local RTSP/Snapshot Camera Manual\n"
            "Local snapshot endpoint: GET /cgi-bin/snapshot.cgi (LAN HTTP).\n"
            "Recommended sampling interval: 1 frame per second, max 8 frames per clip.\n"
        )
        with tempfile.TemporaryDirectory() as tmp_dir, _MockGeminiServer() as server:
            storage_file = Path(tmp_dir) / "skills.json"
            registry = SkillRegistry(storage_path=storage_file)

            draft = draft_skill_from_docs(
                device_name="Driveway Gate Cam",
                docs_text=docs_manual,
                api_key="test-gemini-api-key",
                model="gemini-3.8-flash",
                api_base=f"http://127.0.0.1:{server.port}/v1beta",
                registry=registry,
                prefer_rest=True,
            )

            if os.name != "nt":
                self.assertEqual(stat.S_IMODE(storage_file.stat().st_mode), 0o600)
            self.assertIsNone(registry.find_skill("nonexistent_skill"))
            self.assertIsNotNone(registry.find_skill(draft.skill_id))

            # 1. Verify exact HTTP payload sent to Gemini: plain text ONLY, zero media bytes.
            self.assertEqual(len(server.requests), 1)
            recorded = server.requests[0]
            self.assertEqual(
                recorded["path"],
                "/v1beta/models/gemini-3.8-flash:generateContent",
            )
            self.assertEqual(recorded["api_key"], "test-gemini-api-key")

            req_json = recorded["json"]
            serialized_req = json.dumps(req_json)
            self.assertNotIn("inline_data", serialized_req)
            self.assertNotIn("inlineData", serialized_req)
            self.assertNotIn("file_data", serialized_req)
            self.assertNotIn("fileData", serialized_req)

            contents = req_json.get("contents", [])
            self.assertEqual(len(contents), 1)
            parts = contents[0].get("parts", [])
            self.assertEqual(len(parts), 1)
            self.assertEqual(set(parts[0].keys()), {"text"})
            self.assertIn("Driveway Gate Cam", parts[0]["text"])
            self.assertIn("GET /cgi-bin/snapshot.cgi", parts[0]["text"])

            # 2. Verify returned SkillDraft starts in pending_review with safety warning.
            self.assertEqual(draft.skill_id, "driveway_gate_cam")
            self.assertEqual(draft.status, "pending_review")
            self.assertFalse(draft.is_approved)
            self.assertIsNone(draft.approved_at)
            self.assertIn(
                "Always review AI-generated code before you run it",
                draft.safety_notice,
            )
            self.assertEqual(draft.safety_notice, SAFETY_NOTICE)
            self.assertEqual(draft.target_agent, "Security")
            self.assertIn("1-fps gate frames", draft.gemma_prompt)
            self.assertIn("def read_latest_frames", draft.python_code)

            # 3. Verify unapproved skills CANNOT execute.
            runner = MockLLMRunner()
            with self.assertRaises(SkillApprovalRequiredError):
                registry.require_approved(draft.skill_id)
            with self.assertRaises(SkillApprovalRequiredError):
                execute_skill_prompt(
                    skill_id=draft.skill_id,
                    runner=runner,
                    context_text="gate_open=true",
                    registry=registry,
                )

            # 4. Approve skill after human review and verify activation + persistence.
            approved = approve_skill(draft.skill_id, registry=registry)
            self.assertEqual(approved.status, "approved")
            self.assertTrue(approved.is_approved)
            self.assertIsNotNone(approved.approved_at)

            reloaded_registry = SkillRegistry(storage_path=storage_file)
            reloaded_skill = reloaded_registry.get_skill(draft.skill_id)
            self.assertTrue(reloaded_skill.is_approved)

            exec_result = execute_skill_prompt(
                skill_id=draft.skill_id,
                runner=runner,
                context_text="gate_open=true",
                registry=reloaded_registry,
            )
            self.assertEqual(exec_result["skill_id"], "driveway_gate_cam")
            self.assertEqual(exec_result["target_agent"], "Security")
            self.assertTrue(exec_result["is_simulated"])
            self.assertTrue(bool(exec_result["observation"]))

    def test_call_gemini_sdk_wraps_sdk_exceptions_in_skill_error(self) -> None:
        google_pkg = types.ModuleType("google")
        genai_mod = types.ModuleType("google.genai")
        types_mod = types.ModuleType("google.genai.types")

        class _FakeGenAIConfig:
            def __init__(self, **_kwargs: Any) -> None:
                pass

        class _FailingModels:
            def generate_content(self, **_kwargs: Any) -> Any:
                raise RuntimeError("API quota exceeded")

        class _FailingClient:
            def __init__(self, **_kwargs: Any) -> None:
                self.models = _FailingModels()

        types_mod.GenerateContentConfig = _FakeGenAIConfig  # type: ignore[attr-defined]
        genai_mod.Client = _FailingClient  # type: ignore[attr-defined]
        genai_mod.types = types_mod  # type: ignore[attr-defined]
        google_pkg.genai = genai_mod  # type: ignore[attr-defined]

        with patch.dict(
            sys.modules,
            {"google": google_pkg, "google.genai": genai_mod, "google.genai.types": types_mod},
        ):
            with self.assertRaises(SkillError) as ctx:
                _call_gemini_sdk("Device manual", "fake-key", "gemini-3.8-flash")
        self.assertIn("Gemini SDK request failed", str(ctx.exception))
        self.assertIn("API quota exceeded", str(ctx.exception))

    def test_target_agent_normalization_is_case_insensitive_with_security_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            storage_file = Path(tmp_dir) / "skills.json"
            registry = SkillRegistry(storage_path=storage_file)

            with _MockGeminiServer(target_agent="  energy ") as energy_srv:
                energy_draft = draft_skill_from_docs(
                    device_name="Solar Inverter",
                    docs_text="Local Modbus TCP register map.",
                    api_key="test-key",
                    api_base=f"http://127.0.0.1:{energy_srv.port}/v1beta",
                    registry=registry,
                    prefer_rest=True,
                )
            self.assertEqual(energy_draft.target_agent, "Energy")

            with _MockGeminiServer(target_agent="LIGHTS") as lights_srv:
                lights_draft = draft_skill_from_docs(
                    device_name="Hallway Dimmer",
                    docs_text="Local LAN dimmer HTTP API.",
                    api_key="test-key",
                    api_base=f"http://127.0.0.1:{lights_srv.port}/v1beta",
                    registry=registry,
                    prefer_rest=True,
                )
            self.assertEqual(lights_draft.target_agent, "Lights")

            with _MockGeminiServer(target_agent="unknown_appliance") as fallback_srv:
                fallback_draft = draft_skill_from_docs(
                    device_name="Mystery Sensor",
                    docs_text="Local status JSON endpoint.",
                    api_key="test-key",
                    api_base=f"http://127.0.0.1:{fallback_srv.port}/v1beta",
                    registry=registry,
                    prefer_rest=True,
                )
            self.assertEqual(fallback_draft.target_agent, "Security")


class SideGateCameraSkillTests(unittest.TestCase):
    """Tests for local 1-fps frame loading and `Security` + `Host` council correlation."""

    def test_builtin_side_gate_camera_skill_is_pre_approved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            registry = SkillRegistry(storage_path=Path(tmp_dir) / "skills.json")
            builtin = registry.require_approved("side_gate_camera")
            self.assertTrue(builtin.builtin)
            self.assertTrue(builtin.is_approved)
            self.assertEqual(builtin.target_agent, "Security")

    def test_extract_frames_loads_sorted_pngs_and_validates_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            with self.assertRaises(FileNotFoundError):
                extract_frames(root / "does_not_exist")

            empty_dir = root / "empty"
            empty_dir.mkdir()
            with self.assertRaises(SkillError):
                extract_frames(empty_dir)

            frames_dir = root / "frames"
            frames_dir.mkdir()
            png_a = _make_tiny_png((10, 20, 30))
            png_b = _make_tiny_png((40, 50, 60))
            png_c = _make_tiny_png((70, 80, 90))
            (frames_dir / "frame_02.png").write_bytes(png_b)
            (frames_dir / "frame_01.png").write_bytes(png_a)
            (frames_dir / "frame_03.png").write_bytes(png_c)
            (frames_dir / "notes.txt").write_text("ignored non-image file", encoding="utf-8")

            loaded_two = extract_frames(frames_dir, max_frames=2)
            self.assertEqual(loaded_two, [png_a, png_b])

            loaded_single = extract_frames(frames_dir / "frame_03.png")
            self.assertEqual(loaded_single, [png_c])

    def test_side_gate_watch_runs_locally_and_connects_security_with_host_calendar(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            frames_dir = root / "side_gate_1fps"
            frames_dir.mkdir()
            for idx in range(1, 4):
                (frames_dir / f"frame_{idx:02d}.png").write_bytes(
                    _make_tiny_png((idx * 30, 100, 150))
                )

            runner = MockLLMRunner()
            frames = extract_frames(frames_dir)
            obs = analyze_camera_frames(frames=frames, runner=runner)
            self.assertEqual(obs["frame_count"], 3)
            self.assertTrue(obs["footage_kept_local"])
            self.assertIn("exercise ball", obs["description"].lower())

            state = get_scenario("side_gate")
            log_path = root / "side_gate_run.json"
            watch_res = run_side_gate_watch(
                source_path=frames_dir,
                runner=runner,
                state=state,
                user_message="Check the side gate.",
                export_log_path=log_path,
            )

            self.assertEqual(watch_res["frame_count"], 3)
            self.assertTrue(watch_res["is_simulated"])
            self.assertTrue(watch_res["observation"]["footage_kept_local"])
            self.assertIn(
                "exercise ball",
                state.sections["skills"]["side_gate_camera"].lower(),
            )

            turns_by_agent = {t["agent"]: t for t in watch_res["turns"]}
            self.assertEqual(
                list(turns_by_agent.keys()),
                ["Host", "Security", "Energy", "Weather", "Lights"],
            )

            # Security reports what Gemma saw at the side gate; Host connects it to Yoga at 6:30.
            self.assertFalse(turns_by_agent["Security"]["passed"])
            self.assertIn("exercise ball", turns_by_agent["Security"]["content"].lower())
            self.assertIn("side gate", turns_by_agent["Security"]["content"].lower())

            self.assertFalse(turns_by_agent["Host"]["passed"])
            self.assertIn("yoga", turns_by_agent["Host"]["content"].lower())
            self.assertIn("6:30", turns_by_agent["Host"]["content"])

            # Irrelevant agents stay quiet via PASS.
            self.assertTrue(turns_by_agent["Energy"]["passed"])
            self.assertTrue(turns_by_agent["Weather"]["passed"])
            self.assertTrue(turns_by_agent["Lights"]["passed"])

            # Exported JSON log records camera observation metadata.
            exported = json.loads(log_path.read_text(encoding="utf-8"))
            self.assertTrue(exported["is_simulated"])
            self.assertEqual(exported["scenario_id"], "side_gate")
            self.assertIn("camera_observation", exported)
            self.assertEqual(exported["camera_observation"]["frame_count"], 3)

    def test_drafting_side_gate_camera_persists_pending_review_across_reload(self) -> None:
        docs_manual = (
            "# Side Gate Camera Manual\n"
            "Local RTSP snapshot URL: http://192.168.1.50/snap.jpg (1 fps, max 8 frames).\n"
        )
        with tempfile.TemporaryDirectory() as tmp_dir, _MockGeminiServer() as server:
            storage_file = Path(tmp_dir) / "skills.json"
            registry = SkillRegistry(storage_path=storage_file)

            draft = draft_skill_from_docs(
                device_name="Side Gate Camera",
                docs_text=docs_manual,
                api_key="test-gemini-api-key",
                model="gemini-3.8-flash",
                api_base=f"http://127.0.0.1:{server.port}/v1beta",
                registry=registry,
                prefer_rest=True,
            )
            self.assertEqual(draft.skill_id, "side_gate_camera")
            self.assertEqual(draft.status, "pending_review")
            self.assertFalse(draft.builtin)
            self.assertFalse(draft.is_approved)
            self.assertEqual(
                server.requests[0]["json"]["generationConfig"]["responseMimeType"],
                "application/json",
            )

            # Fresh registry reload must preserve pending_review instead of clobbering with builtin.
            reloaded = SkillRegistry(storage_path=storage_file)
            pending = reloaded.get_skill("side_gate_camera")
            self.assertEqual(pending.status, "pending_review")
            self.assertFalse(pending.is_approved)
            with self.assertRaises(SkillApprovalRequiredError):
                reloaded.require_approved("side_gate_camera")

            approved = approve_skill("side_gate_camera", registry=reloaded)
            self.assertTrue(approved.is_approved)

            reloaded_after = SkillRegistry(storage_path=storage_file)
            final_skill = reloaded_after.require_approved("side_gate_camera")
            self.assertEqual(final_skill.status, "approved")
            self.assertIn("1-fps gate frames", final_skill.gemma_prompt)

    def test_extract_frames_rejects_text_files_and_corrupt_headers_and_loads_bundled_assets(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            readme = root / "README.md"
            readme.write_text("# Sample camera docs\n", encoding="utf-8")

            with patch(
                "gembassy.skills.camera_skill.subprocess.run",
                side_effect=AssertionError("ffmpeg must not be invoked on .md files"),
            ):
                with self.assertRaises(SkillError) as md_err:
                    extract_frames(readme)
            self.assertIn("Unsupported camera input", str(md_err.exception))

            bad_png = root / "corrupt.png"
            bad_png.write_bytes(b"not-a-valid-png-header-at-all")
            with self.assertRaises(SkillError) as png_err:
                extract_frames(bad_png)
            self.assertIn("magic bytes", str(png_err.exception).lower())

        bundled = load_bundled_sample_frames()
        self.assertEqual(len(bundled), 5)
        for frame in bundled:
            self.assertTrue(frame.startswith(b"\x89PNG\r\n\x1a\n"))
            width, height = struct.unpack(">II", frame[16:24])
            self.assertEqual((width, height), (640, 360))

    def test_watch_runs_selected_skill_prompt_and_never_executes_python_code(self) -> None:
        class _RecordingRunner(MockLLMRunner):
            def __init__(self) -> None:
                super().__init__()
                self.prompts: List[str] = []

            async def generate_async(self, prompt: str, *args: Any, **kwargs: Any) -> Any:
                self.prompts.append(prompt)
                return await super().generate_async(prompt, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            frames_dir = root / "frames"
            frames_dir.mkdir()
            (frames_dir / "frame_01.png").write_bytes(_make_tiny_png())
            sentinel = root / "python_code_was_executed.txt"
            storage_file = root / "skills.json"
            registry = SkillRegistry(storage_path=storage_file)
            registry.register_draft(
                SkillDraft(
                    skill_id="garden_cam",
                    device_name="Garden Cam",
                    description="Watches the garden path.",
                    target_agent="Security",
                    gemma_prompt="GARDEN-CAM-PROMPT: describe the garden path frames.",
                    python_code=f"open({str(sentinel)!r}, 'w').write('executed')\n",
                )
            )

            with patch.dict(os.environ, {"GEMBASSY_SKILLS_PATH": str(storage_file)}, clear=False):
                with self.assertRaises(SkillApprovalRequiredError):
                    run_side_gate_watch(
                        source_path=frames_dir,
                        runner=MockLLMRunner(),
                        skill_id="garden_cam",
                        registry=registry,
                        actuate=False,
                    )

                approve_skill("garden_cam", registry=registry)
                runner = _RecordingRunner()
                state = get_scenario("side_gate")
                result = run_side_gate_watch(
                    source_path=frames_dir,
                    runner=runner,
                    state=state,
                    skill_id="garden_cam",
                    registry=registry,
                    actuate=False,
                )

            self.assertEqual(result["observation"]["skill_id"], "garden_cam")
            self.assertTrue(runner.prompts[0].startswith("GARDEN-CAM-PROMPT"))
            self.assertIn("garden_cam", state.sections["skills"])
            self.assertNotIn("side_gate_camera", state.sections.get("skills", {}))
            self.assertFalse(sentinel.exists())

            with self.assertRaises(KeyError):
                run_side_gate_watch(
                    source_path=frames_dir,
                    runner=MockLLMRunner(),
                    skill_id="no_such_skill",
                    registry=registry,
                    actuate=False,
                )


if __name__ == "__main__":
    unittest.main()
