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

"""Unit and loopback integration tests for Gembassy hardware detection and LLM runners."""

from __future__ import annotations

import asyncio
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import types
from typing import Any, Dict, List
import unittest
from unittest.mock import patch

from gembassy.engine.hardware import LLAMA_SERVER_COMMAND, SystemInfo, detect_system_info
from gembassy.engine.llm_runner import (
    BackendUnavailableError,
    BaseLLMRunner,
    LLMBackendType,
    LLMConfig,
    LLMResponse,
    LiteRTRunner,
    MockLLMRunner,
    OllamaRunner,
    OpenAICompatRunner,
    _build_litert_subprocess_env,
    _litert_message_text,
    _pick_ollama_gemma_model,
    resolve_runner,
)
from gembassy.integrations.hue import PhilipsHueBridge

TINY_PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


class HardwareDetectionTests(unittest.TestCase):
    """Tests for cross-OS hardware, accelerator, and privacy-redacted serialization."""

    def test_detect_system_info_darwin_arm64(self) -> None:
        def fake_run(cmd: List[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
            if "machdep.cpu.brand_string" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout="Apple M4 Max\n", stderr="")
            if "hw.memsize" in cmd:
                return subprocess.CompletedProcess(
                    cmd, 0, stdout=f"{32 * (1024 ** 3)}\n", stderr=""
                )
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")

        clean_env = {"GEMINI_API_KEY": "", "GEMBASSY_API_BASE": "", "LITERT_LM_BIN": ""}
        with (
            patch("gembassy.engine.hardware.platform.system", return_value="Darwin"),
            patch("gembassy.engine.hardware.platform.machine", return_value="arm64"),
            patch("gembassy.engine.hardware.subprocess.run", side_effect=fake_run),
            patch("gembassy.engine.hardware.shutil.which", return_value=None),
            patch(
                "gembassy.engine.hardware.get_hue_bridge",
                return_value=PhilipsHueBridge(bridge_ip=None, api_key=None, load_saved=False),
            ),
            patch.dict(os.environ, clean_env, clear=False),
        ):
            info = detect_system_info(probe_ollama=False)

        self.assertEqual(info.os_name, "Darwin")
        self.assertEqual(info.os_display, "macOS")
        self.assertEqual(info.arch, "arm64")
        self.assertEqual(info.cpu_brand, "Apple M4 Max")
        self.assertEqual(info.total_ram_gb, 32.0)
        self.assertEqual(info.accelerator, "Apple Silicon Metal")
        self.assertFalse(info.hue_configured)
        self.assertFalse(info.gemini_api_key_set)
        self.assertIn("google_genai", info.extras)
        self.assertNotIn("llama_cpp", info.extras)
        setup_cmds = "\n".join(info.recommended_setup_commands())
        self.assertIn("brew install ollama", setup_cmds)
        self.assertIn("mlx", setup_cmds)

    def test_detect_system_info_linux_x86_64_with_nvidia_smi(self) -> None:
        def fake_run(cmd: List[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
            if cmd and cmd[0] == "nvidia-smi":
                return subprocess.CompletedProcess(
                    cmd, 0, stdout="NVIDIA GeForce RTX 4090\n", stderr=""
                )
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")

        with (
            patch("gembassy.engine.hardware.platform.system", return_value="Linux"),
            patch("gembassy.engine.hardware.platform.machine", return_value="x86_64"),
            patch("gembassy.engine.hardware._detect_cpu_brand", return_value="AMD Ryzen 9"),
            patch("gembassy.engine.hardware._detect_total_ram_gb", return_value=64.0),
            patch("gembassy.engine.hardware.subprocess.run", side_effect=fake_run),
            patch(
                "gembassy.engine.hardware.get_hue_bridge",
                return_value=PhilipsHueBridge(bridge_ip=None, api_key=None, load_saved=False),
            ),
        ):
            info = detect_system_info(probe_ollama=False)

        self.assertEqual(info.os_name, "Linux")
        self.assertEqual(info.os_display, "Linux")
        self.assertEqual(info.arch, "x86_64")
        self.assertEqual(info.accelerator, "NVIDIA CUDA")
        self.assertEqual(info.gpu_name, "NVIDIA GeForce RTX 4090")
        setup_cmds = "\n".join(info.recommended_setup_commands())
        self.assertIn("--backend=gpu", setup_cmds)

    def test_detect_system_info_linux_x86_64_without_nvidia_smi(self) -> None:
        with (
            patch("gembassy.engine.hardware.platform.system", return_value="Linux"),
            patch("gembassy.engine.hardware.platform.machine", return_value="x86_64"),
            patch("gembassy.engine.hardware._detect_cpu_brand", return_value="Intel Core Ultra"),
            patch("gembassy.engine.hardware._detect_total_ram_gb", return_value=16.0),
            patch(
                "gembassy.engine.hardware.subprocess.run",
                side_effect=FileNotFoundError("nvidia-smi not found"),
            ),
            patch("gembassy.engine.hardware.has_python_module", return_value=False),
            patch(
                "gembassy.engine.hardware.get_hue_bridge",
                return_value=PhilipsHueBridge(bridge_ip=None, api_key=None, load_saved=False),
            ),
        ):
            info = detect_system_info(probe_ollama=False)

        self.assertEqual(info.os_name, "Linux")
        self.assertEqual(info.accelerator, "CPU")
        self.assertIsNone(info.gpu_name)
        setup_cmds = "\n".join(info.recommended_setup_commands())
        self.assertIn("--backend=cpu", setup_cmds)

    def test_detect_system_info_windows_amd64(self) -> None:
        win_env = {"PROCESSOR_IDENTIFIER": "AMD64 Family 25 Model 97"}
        with (
            patch("gembassy.engine.hardware.platform.system", return_value="Windows"),
            patch("gembassy.engine.hardware.platform.machine", return_value="AMD64"),
            patch("gembassy.engine.hardware._detect_total_ram_gb", return_value=32.0),
            patch(
                "gembassy.engine.hardware.subprocess.run",
                side_effect=FileNotFoundError("nvidia-smi not found"),
            ),
            patch("gembassy.engine.hardware.has_python_module", return_value=False),
            patch(
                "gembassy.engine.hardware.get_hue_bridge",
                return_value=PhilipsHueBridge(bridge_ip=None, api_key=None, load_saved=False),
            ),
            patch.dict(os.environ, win_env, clear=False),
        ):
            info = detect_system_info(probe_ollama=False)

        self.assertEqual(info.os_name, "Windows")
        self.assertEqual(info.os_display, "Windows")
        self.assertEqual(info.arch, "AMD64")
        self.assertEqual(info.cpu_brand, "AMD64 Family 25 Model 97")
        self.assertEqual(info.accelerator, "CPU")
        setup_cmds = "\n".join(info.recommended_setup_commands())
        self.assertIn("winget install Ollama.Ollama", setup_cmds)

    def test_system_info_to_dict_redacts_lan_ip_home_path_and_custom_endpoints(self) -> None:
        fake_home = Path("/Users/alice")
        with patch("gembassy.engine.hardware.Path.home", return_value=fake_home):
            info = SystemInfo(
                os_name="Darwin",
                os_display="macOS",
                arch="arm64",
                cpu_brand="Apple M5 Pro",
                total_ram_gb=48.0,
                accelerator="Apple Silicon Metal",
                ollama_host="http://192.168.1.44:11434",
                litert_bin="/Users/alice/.local/bin/litert-lm",
                hue_configured=True,
                hue_bridge_ip="192.168.1.20",
                openai_api_base="http://gpu-box.lan:8080/v1",
            )
            serialized = info.to_dict()

            sibling_info = SystemInfo(
                os_name="Darwin",
                os_display="macOS",
                arch="arm64",
                cpu_brand="Apple M5 Pro",
                total_ram_gb=48.0,
                accelerator="Apple Silicon Metal",
                ollama_host="http://127.0.0.1:11434",
                litert_bin="/Users/alice2/.local/bin/litert-lm",
            )
            sibling_serialized = sibling_info.to_dict()

        self.assertEqual(serialized["hue_bridge_ip"], "<lan-redacted>")
        self.assertEqual(serialized["ollama_host"], "<custom-endpoint-redacted>")
        self.assertEqual(serialized["openai_api_base"], "<custom-endpoint-redacted>")
        self.assertEqual(serialized["litert_bin"], "~/.local/bin/litert-lm")
        self.assertEqual(sibling_serialized["ollama_host"], "http://127.0.0.1:11434")
        self.assertEqual(sibling_serialized["litert_bin"], "/Users/alice2/.local/bin/litert-lm")


class MockAndAutoResolutionTests(unittest.IsolatedAsyncioTestCase):
    """Tests for MockLLMRunner simulation semantics and strict auto resolution."""

    async def test_mock_llm_runner_contextual_replies_and_pass(self) -> None:
        runner = MockLLMRunner()
        self.assertTrue(runner.is_simulated)
        self.assertEqual(runner.backend_name, "mock")
        self.assertIn("simulated", runner.model_name.lower())

        sec_sys = (
            "You are Security.\n\n"
            "PRIVATE DATA ONLY YOU CAN SEE:\n"
            "- network: Living-room console downloading a 96 GB game update at 820 Mbps\n"
        )
        sec_prompt = (
            "This is the household group chat so far:\n\n"
            "Resident: Big video call at 3. Nothing can go wrong\n\n"
            "You are Security. Reply with one short message."
        )
        sec_resp = await runner.generate_async(prompt=sec_prompt, system_prompt=sec_sys)
        self.assertTrue(sec_resp.is_simulated)
        self.assertIn("96 GB", sec_resp.content)
        self.assertGreater(sec_resp.tokens_per_second, 0.0)

        energy_sys = (
            "You are Energy.\n\n"
            "PRIVATE DATA ONLY YOU CAN SEE:\n"
            "- appliances: Dishwasher and washer idle, nothing scheduled overnight\n"
        )
        bedtime_prompt = (
            "This is the household group chat so far:\n\n"
            "Priya (the resident): Going to bed. Shut everything down.\n\n"
            "You are Energy. Reply with PASS if irrelevant."
        )
        pass_resp = await runner.generate_async(prompt=bedtime_prompt, system_prompt=energy_sys)
        self.assertTrue(pass_resp.is_simulated)
        self.assertEqual(pass_resp.content, "PASS")

        vision_resp = await runner.generate_async(
            prompt="Describe these 1 fps frames.",
            system_prompt="Local camera skill.",
            images=[TINY_PNG_BYTES],
        )
        self.assertIn("exercise ball", vision_resp.content.lower())

    def test_resolve_runner_auto_raises_backend_unavailable_when_none_ready(self) -> None:
        fake_info = SystemInfo(
            os_name="Linux",
            os_display="Linux",
            arch="x86_64",
            cpu_brand="Generic x86_64",
            total_ram_gb=16.0,
            accelerator="CPU",
            extras={"litert_lm": False, "mlx_lm": False, "transformers": False, "torch": False},
        )
        clean_env = {"GEMBASSY_API_BASE": "", "LITERT_LM_BIN": ""}
        with (
            patch("gembassy.engine.llm_runner.detect_ollama_status", return_value=(False, [])),
            patch("gembassy.engine.llm_runner.shutil.which", return_value=None),
            patch("gembassy.engine.llm_runner.detect_system_info", return_value=fake_info),
            patch.dict(os.environ, clean_env, clear=False),
        ):
            with self.assertRaises(BackendUnavailableError) as ctx:
                resolve_runner("auto")

        err_text = str(ctx.exception)
        self.assertIn("ollama pull", err_text)
        self.assertIn("--backend mock", err_text)


class LoopbackAndSubprocessRunnerTests(unittest.IsolatedAsyncioTestCase):
    """Loopback HTTP server tests for OllamaRunner, OpenAICompatRunner, and LiteRTRunner."""

    async def test_ollama_runner_against_loopback_http_server_with_images_and_tok_sec(self) -> None:
        captured: List[Dict[str, Any]] = []

        class StubOllamaHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                if self.path != "/api/chat":
                    self.send_response(404)
                    self.end_headers()
                    return
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                captured.append(body)
                reply = {
                    "model": "gemma4:e4b-it-qat",
                    "message": {"role": "assistant", "content": "Side gate looks clear."},
                    "prompt_eval_count": 28,
                    "prompt_eval_duration": 100_000_000,  # 0.1s
                    "eval_count": 20,
                    "eval_duration": 500_000_000,  # 0.5s -> 40.0 tok/s
                }
                encoded = json.dumps(reply).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                del format, args

        server = ThreadingHTTPServer(("127.0.0.1", 0), StubOllamaHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        port = server.server_address[1]
        runner = OllamaRunner(
            LLMConfig(
                backend=LLMBackendType.OLLAMA,
                model_name="gemma4:e4b-it-qat",
                ollama_host=f"http://127.0.0.1:{port}",
                temperature=0.0,
                max_tokens=60,
            )
        )

        resp = await runner.generate_async(
            prompt="Check the side gate frame.",
            system_prompt="You are Security.",
            images=[TINY_PNG_BYTES],
        )

        self.assertEqual(len(captured), 1)
        sent = captured[0]
        self.assertEqual(sent["model"], "gemma4:e4b-it-qat")
        self.assertFalse(sent["stream"])
        self.assertEqual(sent["messages"][0], {"role": "system", "content": "You are Security."})
        expected_b64 = base64.b64encode(TINY_PNG_BYTES).decode("ascii")
        self.assertEqual(sent["messages"][1]["images"], [expected_b64])

        self.assertEqual(resp.content, "Side gate looks clear.")
        self.assertFalse(resp.is_simulated)
        self.assertEqual(resp.prompt_tokens, 28)
        self.assertEqual(resp.completion_tokens, 20)
        self.assertAlmostEqual(resp.tokens_per_second, 40.0, places=2)
        self.assertAlmostEqual(resp.time_to_first_token_sec, 0.1, places=3)

    async def test_openai_compat_runner_against_loopback_http_server_with_images_and_tok_sec(self) -> None:
        captured: List[Dict[str, Any]] = []

        class StubOpenAIHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                if self.path != "/v1/chat/completions":
                    self.send_response(404)
                    self.end_headers()
                    return
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                captured.append(body)
                reply = {
                    "model": "gemma-4-e4b-it",
                    "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": "Porch is quiet."}}
                    ],
                    "usage": {"prompt_tokens": 34, "completion_tokens": 15},
                    "timings": {"predicted_per_second": 52.5, "prompt_ms": 120.0},
                }
                encoded = json.dumps(reply).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                del format, args

        server = ThreadingHTTPServer(("127.0.0.1", 0), StubOpenAIHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        port = server.server_address[1]
        runner = OpenAICompatRunner(
            LLMConfig(
                backend=LLMBackendType.OPENAI,
                model_name="gemma-4-e4b-it",
                api_base=f"http://127.0.0.1:{port}/v1",
                temperature=0.0,
                max_tokens=60,
            )
        )

        resp = await runner.generate_async(
            prompt="Inspect camera frame.",
            system_prompt="Local vision check.",
            images=[TINY_PNG_BYTES],
        )

        self.assertEqual(len(captured), 1)
        sent = captured[0]
        self.assertEqual(sent["messages"][0], {"role": "system", "content": "Local vision check."})
        user_parts = sent["messages"][1]["content"]
        self.assertEqual(user_parts[0], {"type": "text", "text": "Inspect camera frame."})
        expected_uri = f"data:image/png;base64,{base64.b64encode(TINY_PNG_BYTES).decode('ascii')}"
        self.assertEqual(
            user_parts[1],
            {"type": "image_url", "image_url": {"url": expected_uri}},
        )

        self.assertEqual(resp.content, "Porch is quiet.")
        self.assertFalse(resp.is_simulated)
        self.assertEqual(resp.prompt_tokens, 34)
        self.assertEqual(resp.completion_tokens, 15)
        self.assertAlmostEqual(resp.tokens_per_second, 52.5, places=2)
        self.assertAlmostEqual(resp.time_to_first_token_sec, 0.12, places=3)

    def test_build_litert_subprocess_env_populates_ssl_cert_file(self) -> None:
        with patch.dict(os.environ, {"SSL_CERT_FILE": ""}, clear=False):
            env = _build_litert_subprocess_env()
            try:
                import certifi  # type: ignore

                self.assertEqual(env.get("SSL_CERT_FILE"), certifi.where())
            except ImportError:
                self.assertIn("SSL_CERT_FILE", env)

    async def test_litert_runner_raises_clear_error_when_sdk_missing(self) -> None:
        runner = LiteRTRunner(
            LLMConfig(
                backend=LLMBackendType.LITERT,
                model_name="gemma-4-E4B-it.litertlm",
                litert_backend="gpu",
            )
        )
        with patch("gembassy.engine.llm_runner.has_python_module", return_value=False):
            with self.assertRaises(BackendUnavailableError) as ctx:
                await runner.generate_async("Check front door.")

        self.assertIn('pip install -e ".[litert]"', str(ctx.exception))

    async def test_config_override_is_thread_safe_and_never_mutates_shared_config(self) -> None:
        class RecordingRunner(BaseLLMRunner):
            backend_name = "recording"
            is_simulated = False

            def __init__(self, config: LLMConfig) -> None:
                super().__init__(config)
                self.observed: List[tuple[float, int]] = []

            async def generate_async(
                self,
                prompt: str,
                system_prompt: str | None = None,
                images: List[bytes] | None = None,
                config_override: LLMConfig | None = None,
            ) -> LLMResponse:
                del prompt, system_prompt, images
                eff = self._effective_config(config_override)
                await asyncio.sleep(0.01)
                self.observed.append((eff.temperature, eff.max_tokens))
                return LLMResponse(
                    content="ok",
                    prompt_tokens=1,
                    completion_tokens=1,
                    time_to_first_token_sec=0.01,
                    total_generation_time_sec=0.01,
                    tokens_per_second=100.0,
                    model_name=eff.model_name,
                    backend_name=self.backend_name,
                    is_simulated=False,
                )

        base_cfg = LLMConfig(backend=LLMBackendType.MOCK, model_name="gemma4", temperature=0.0, max_tokens=60)
        runner = RecordingRunner(base_cfg)
        ov_a = LLMConfig(backend=LLMBackendType.MOCK, model_name="gemma4", temperature=0.25, max_tokens=90)
        ov_b = LLMConfig(backend=LLMBackendType.MOCK, model_name="gemma4", temperature=0.45, max_tokens=140)

        await asyncio.gather(
            runner.generate_async("turn a", config_override=ov_a),
            runner.generate_async("turn b", config_override=ov_b),
            runner.generate_async("turn base"),
        )
        self.assertEqual(runner.config.temperature, 0.0)
        self.assertEqual(runner.config.max_tokens, 60)
        self.assertEqual(
            sorted(runner.observed),
            [(0.0, 60), (0.25, 90), (0.45, 140)],
        )

    async def test_openai_compat_runner_never_leaks_openai_api_key_to_localhost(self) -> None:
        auth_headers: List[str | None] = []

        class AuthCaptureHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                auth_headers.append(self.headers.get("Authorization"))
                length = int(self.headers.get("Content-Length") or 0)
                _ = self.rfile.read(length)
                encoded = json.dumps(
                    {
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "PASS"}}],
                        "usage": {"prompt_tokens": 5, "completion_tokens": 1},
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                del format, args

        server = ThreadingHTTPServer(("127.0.0.1", 0), AuthCaptureHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        port = server.server_address[1]
        runner = OpenAICompatRunner(
            LLMConfig(
                backend=LLMBackendType.OPENAI,
                model_name="gemma-4-e4b-it",
                api_base=f"http://127.0.0.1:{port}/v1",
            )
        )
        with patch.dict(
            os.environ,
            {"OPENAI_API_KEY": "sk-secret-cloud-key", "GEMBASSY_API_KEY": ""},
            clear=False,
        ):
            await runner.generate_async(prompt="Ping")

        with patch.dict(
            os.environ,
            {"OPENAI_API_KEY": "sk-secret-cloud-key", "GEMBASSY_API_KEY": "local-lan-token"},
            clear=False,
        ):
            await runner.generate_async(prompt="Ping with explicit local key")

        self.assertEqual(auth_headers[0], None)
        self.assertEqual(auth_headers[1], "Bearer local-lan-token")

    async def test_openai_compat_runner_never_falls_back_to_ambient_openai_api_key_even_on_remote_url(
        self,
    ) -> None:
        captured_headers: List[Dict[str, str]] = []

        class _FakeHTTPResponse:
            def __enter__(self) -> "_FakeHTTPResponse":
                return self

            def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
                del exc_type, exc, tb

            def read(self) -> bytes:
                return json.dumps(
                    {
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "PASS"}}],
                        "usage": {"prompt_tokens": 4, "completion_tokens": 1},
                    }
                ).encode("utf-8")

        def _fake_open_request(req: Any, **_kwargs: Any) -> _FakeHTTPResponse:
            captured_headers.append(dict(req.header_items()))
            return _FakeHTTPResponse()

        runner = OpenAICompatRunner(
            LLMConfig(
                backend=LLMBackendType.OPENAI,
                model_name="gemma-4-e4b-it",
                api_base="https://api.openai.com/v1",
            )
        )
        with (
            patch("gembassy.engine.local_runners._open_request", side_effect=_fake_open_request),
            patch.dict(
                os.environ,
                {"OPENAI_API_KEY": "sk-ambient-openai-secret", "GEMBASSY_API_KEY": ""},
                clear=False,
            ),
        ):
            await runner.generate_async(prompt="Test no ambient key leak")

        header_keys_lower = {k.lower() for k in captured_headers[0]}
        self.assertNotIn("authorization", header_keys_lower)

    def test_pick_ollama_gemma_model_skips_embedding_and_shield_models(self) -> None:
        self.assertIsNone(
            _pick_ollama_gemma_model(["embeddinggemma:300m", "shieldgemma:2b", "codegemma:7b"])
        )
        self.assertEqual(
            _pick_ollama_gemma_model(["embeddinggemma:300m", "gemma4:e4b"]),
            "gemma4:e4b",
        )

    def test_pick_ollama_gemma_model_never_falls_back_to_older_gemma_generations(self) -> None:
        self.assertIsNone(_pick_ollama_gemma_model(["gemma3:4b", "gemma2:9b", "llama3:8b"]))
        self.assertEqual(
            _pick_ollama_gemma_model(
                ["gemma3:4b", "hf.co/google/gemma-4-E4B-it-qat-q4_0-gguf:Q4_0"]
            ),
            "hf.co/google/gemma-4-E4B-it-qat-q4_0-gguf:Q4_0",
        )
        self.assertEqual(
            _pick_ollama_gemma_model(["gemma3:4b", "gemma4:e4b-it-qat"]),
            "gemma4:e4b-it-qat",
        )

    def test_litert_message_text_handles_documented_reply_shapes(self) -> None:
        class _Text:
            def __init__(self, text: str) -> None:
                self.text = text

        class _Image:
            bytes = b"\x89PNG"

        class _MessageLike(dict):  # Mirrors litert_lm.Message: dict + `.contents`.
            def __init__(self, contents: List[Any], raw: Any) -> None:
                super().__init__(role="assistant", content=raw)
                self.contents = contents

        self.assertEqual(
            _litert_message_text(_MessageLike([_Text("Turning "), _Image(), _Text("lights off.")], None)),
            "Turning lights off.",
        )
        self.assertEqual(_litert_message_text(_MessageLike([], "  PASS  ")), "PASS")
        self.assertEqual(
            _litert_message_text(
                {"role": "assistant", "content": [{"type": "image"}, {"type": "text", "text": "Hi"}]}
            ),
            "Hi",
        )
        self.assertEqual(_litert_message_text("plain text"), "plain text")

        class _ContentsWrapper:  # A `Contents` that wraps its parts instead of subclassing list.
            def __init__(self, parts: List[Any]) -> None:
                self.contents = parts

        class _WrappedMessage:
            def __init__(self, parts: List[Any]) -> None:
                self.contents = _ContentsWrapper(parts)

        self.assertEqual(_litert_message_text(_WrappedMessage([_Text("Lights off.")])), "Lights off.")
        self.assertEqual(_litert_message_text(None), "")
        self.assertEqual(_litert_message_text(object()), "")

    def test_llama_server_setup_command_uses_official_qat_gguf_repo(self) -> None:
        from gembassy.cli.main import _os_setup_instructions

        self.assertEqual(
            LLAMA_SERVER_COMMAND,
            "llama-server -hf google/gemma-4-E4B-it-qat-q4_0-gguf:Q4_0 --port 8080",
        )
        windows = SystemInfo(
            os_name="Windows",
            os_display="Windows",
            arch="AMD64",
            cpu_brand="Test CPU",
            total_ram_gb=16.0,
            accelerator="CPU",
        )
        rendered = "\n".join(
            windows.recommended_setup_commands()
            + _os_setup_instructions("Windows")
            + _os_setup_instructions("Linux")
            + _os_setup_instructions("macOS")
        )
        self.assertIn("google/gemma-4-E4B-it-qat-q4_0-gguf", rendered)
        self.assertNotIn("unsloth", rendered)
        self.assertNotIn("HUGGING_FACE_HUB_TOKEN", rendered)

    async def test_litert_runner_native_engine_uses_public_content_api_and_single_engine(
        self,
    ) -> None:
        engine_inits: List[Dict[str, Any]] = []
        sent_payloads: List[Any] = []
        closed_count = 0

        fake_mod = types.ModuleType("litert_lm")

        class FakeBackend:
            @staticmethod
            def GPU() -> str:  # noqa: N802
                return "GPU"

            @staticmethod
            def CPU() -> str:  # noqa: N802
                return "CPU"

        class FakeContent:
            @staticmethod
            def ImageBytes(raw: bytes) -> Dict[str, Any]:  # noqa: N802
                return {"kind": "image_bytes", "size": len(raw)}

            @staticmethod
            def Text(text: str) -> Dict[str, Any]:  # noqa: N802
                return {"kind": "text", "text": text}

        class FakeContents(list):  # type: ignore[type-arg]
            pass

        class FakeSamplerConfig:
            def __init__(self, **kwargs: Any) -> None:
                self.kwargs = kwargs

        class FakeThinkingConfig:
            def __init__(self, **kwargs: Any) -> None:
                self.kwargs = kwargs

        class FakeLogSeverity:
            ERROR = 3

        class _FakeItem:
            def __init__(self, text: str) -> None:
                self.text = text

        class _FakeMsg:
            def __init__(self, text: str) -> None:
                self.contents = [_FakeItem(text)]

        class _FakeBench:
            last_prefill_token_count = 24
            last_decode_token_count = 9
            time_to_first_token_in_second = 0.08
            last_decode_tokens_per_second = 64.0

        class _FakeConv:
            def __enter__(self) -> "_FakeConv":
                return self

            def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
                del exc_type, exc, tb

            def send_message(self, payload: Any) -> _FakeMsg:
                sent_payloads.append(payload)
                if isinstance(payload, FakeContents):
                    return _FakeMsg("Person walking out side gate with a blue exercise ball.")
                return _FakeMsg("Front door locked and alarm armed.")

            def get_benchmark_info(self) -> _FakeBench:
                return _FakeBench()

        class FakeEngine:
            def __init__(self, model_path: str, **kwargs: Any) -> None:
                engine_inits.append({"model_path": model_path, **kwargs})

            def create_conversation(self, **_kwargs: Any) -> _FakeConv:
                return _FakeConv()

            def close(self) -> None:
                nonlocal closed_count
                closed_count += 1

        fake_mod.Backend = FakeBackend  # type: ignore[attr-defined]
        fake_mod.Content = FakeContent  # type: ignore[attr-defined]
        fake_mod.Contents = FakeContents  # type: ignore[attr-defined]
        fake_mod.SamplerConfig = FakeSamplerConfig  # type: ignore[attr-defined]
        fake_mod.ThinkingConfig = FakeThinkingConfig  # type: ignore[attr-defined]
        fake_mod.LogSeverity = FakeLogSeverity  # type: ignore[attr-defined]
        fake_mod.Engine = FakeEngine  # type: ignore[attr-defined]
        fake_mod.set_min_log_severity = lambda _lvl: None  # type: ignore[attr-defined]

        with tempfile.TemporaryDirectory() as tmp_dir:
            bundle = Path(tmp_dir) / "gemma-4-E4B-it.litertlm"
            bundle.write_bytes(b"fake-litertlm-bundle")

            runner = LiteRTRunner(
                LLMConfig(
                    backend=LLMBackendType.LITERT,
                    model_path=str(bundle),
                    litert_backend="gpu",
                )
            )
            with (
                patch.dict(sys.modules, {"litert_lm": fake_mod}),
                patch(
                    "gembassy.engine.llm_runner.has_python_module",
                    side_effect=lambda name: name == "litert_lm",
                ),
            ):
                text_resp = await runner.generate_async("Check locks.", system_prompt="Security")
                vision_resp = await runner.generate_async(
                    "Inspect gate.",
                    system_prompt="Camera skill",
                    images=[TINY_PNG_BYTES],
                )
                runner.close()

        # Engine must be loaded ONCE with max_num_images >= 8 and reused across text + vision turns!
        self.assertEqual(len(engine_inits), 1)
        self.assertEqual(engine_inits[0]["max_num_images"], 8)
        self.assertEqual(text_resp.content, "Front door locked and alarm armed.")
        self.assertIn("exercise ball", vision_resp.content)
        self.assertEqual(closed_count, 1)
        vision_contents = sent_payloads[-1]
        self.assertIsInstance(vision_contents, FakeContents)
        self.assertEqual(vision_contents[0]["kind"], "image_bytes")
        self.assertEqual(vision_contents[1]["kind"], "text")

    async def test_all_runner_classes_are_top_level_and_mock_handles_plural_cameras(self) -> None:
        from gembassy.engine.llm_runner import MLXRunner, TransformersRunner

        runner_classes = (
            OllamaRunner,
            OpenAICompatRunner,
            MLXRunner,
            TransformersRunner,
            LiteRTRunner,
            MockLLMRunner,
        )
        for cls in runner_classes:
            self.assertEqual(cls.__qualname__, cls.__name__)
            self.assertNotIn(".<locals>.", cls.__qualname__)
            self.assertTrue(issubclass(cls, BaseLLMRunner))

        from gembassy.orchestrator.council import build_council_turns
        from gembassy.orchestrator.scenarios import get_scenario

        state = get_scenario("call_at_3")
        state.sections.setdefault("skills", {})["garden_cam"] = "Garden gate latched tight."
        sec_turn = {t.agent: t for t in build_council_turns(state)}["Security"]

        mock = MockLLMRunner()
        reply = await mock.generate_async(
            sec_turn.build_prompt("How are the cameras looking?", []),
            system_prompt=sec_turn.build_system_prompt(),
        )
        self.assertNotEqual(reply.content, "PASS")
        self.assertIn("Garden gate latched tight", reply.content)


if __name__ == "__main__":
    unittest.main()
