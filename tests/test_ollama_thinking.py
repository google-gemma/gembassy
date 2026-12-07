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

"""Unit tests for OllamaRunner's default `think: False` handling and fallback."""

from __future__ import annotations

from dataclasses import replace
import io
import json
from typing import Any, Dict, List
import unittest
from unittest import mock
import urllib.error

from gembassy.engine.base import BackendUnavailableError, LLMBackendType, LLMConfig
from gembassy.engine.local_runners import OllamaRunner


class _FakeHTTPResponse:
    def __init__(self, payload: Dict[str, Any]) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None


def _http_error(url: str, code: int, body: str) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        url,
        code,
        "Error",
        {},
        io.BytesIO(body.encode("utf-8")),
    )


class OllamaThinkingTests(unittest.TestCase):
    def _make_runner(self, model_name: str = "gemma4:e4b-it-qat") -> OllamaRunner:
        return OllamaRunner(
            LLMConfig(
                backend=LLMBackendType.OLLAMA,
                model_name=model_name,
                ollama_host="http://127.0.0.1:11434",
            )
        )

    def test_default_payload_sends_think_false(self) -> None:
        seen: List[Dict[str, Any]] = []

        def fake_open(req: Any, **kwargs: Any) -> _FakeHTTPResponse:
            del kwargs
            seen.append(json.loads(req.data.decode("utf-8")))
            return _FakeHTTPResponse({"message": {"content": "PASS"}, "eval_count": 1})

        runner = self._make_runner()
        with mock.patch("gembassy.engine.local_runners._open_request", side_effect=fake_open):
            resp = runner._generate_sync("Check the lights.")

        self.assertEqual(resp.content, "PASS")
        self.assertEqual(len(seen), 1)
        self.assertIs(seen[0].get("think"), False)

    def test_http_400_retries_without_think_and_caches_host_model(self) -> None:
        seen: List[Dict[str, Any]] = []

        def fake_open(req: Any, **kwargs: Any) -> _FakeHTTPResponse:
            del kwargs
            body = json.loads(req.data.decode("utf-8"))
            seen.append(body)
            if "think" in body:
                raise _http_error(req.full_url, 400, '{"error":"model does not support think"}')
            return _FakeHTTPResponse({"message": {"content": "PASS"}, "eval_count": 1})

        runner = self._make_runner("legacy-model:latest")
        with mock.patch("gembassy.engine.local_runners._open_request", side_effect=fake_open):
            r1 = runner._generate_sync("first")
            r2 = runner._generate_sync("second")

        self.assertEqual(r1.content, "PASS")
        self.assertEqual(r2.content, "PASS")
        # Call 1 sent think=False -> 400 -> retried without think; Call 2 omitted think directly.
        self.assertEqual(len(seen), 3)
        self.assertIs(seen[0].get("think"), False)
        self.assertNotIn("think", seen[1])
        self.assertNotIn("think", seen[2])

    def test_think_unsupported_cache_is_scoped_per_host_and_model(self) -> None:
        seen: List[Dict[str, Any]] = []

        def fake_open(req: Any, **kwargs: Any) -> _FakeHTTPResponse:
            del kwargs
            body = json.loads(req.data.decode("utf-8"))
            seen.append(body)
            if body["model"] == "model_a" and "think" in body:
                raise _http_error(req.full_url, 400, '{"error":"unknown field think"}')
            return _FakeHTTPResponse({"message": {"content": "OK"}, "eval_count": 1})

        runner = self._make_runner("model_a")
        override_b = replace(runner.config, model_name="model_b")
        with mock.patch("gembassy.engine.local_runners._open_request", side_effect=fake_open):
            runner._generate_sync("turn on a")
            runner._generate_sync("turn on b", config_override=override_b)

        # model_a fell back (2 requests); model_b still sent think=False (1 request).
        self.assertEqual(len(seen), 3)
        self.assertEqual(seen[0]["model"], "model_a")
        self.assertIs(seen[0].get("think"), False)
        self.assertNotIn("think", seen[1])
        self.assertEqual(seen[2]["model"], "model_b")
        self.assertIs(seen[2].get("think"), False)

    def test_http_400_failed_retry_raises_and_does_not_poison_cache(self) -> None:
        seen: List[Dict[str, Any]] = []
        fail_requests = True

        def fake_open(req: Any, **kwargs: Any) -> _FakeHTTPResponse:
            del kwargs
            body = json.loads(req.data.decode("utf-8"))
            seen.append(body)
            if fail_requests:
                raise _http_error(req.full_url, 400, '{"error":"invalid image payload"}')
            return _FakeHTTPResponse({"message": {"content": "OK"}, "eval_count": 1})

        runner = self._make_runner()
        with mock.patch("gembassy.engine.local_runners._open_request", side_effect=fake_open):
            with self.assertRaises(BackendUnavailableError) as ctx:
                runner._generate_sync("bad request")
            self.assertIn("invalid image payload", str(ctx.exception))

            fail_requests = False
            resp = runner._generate_sync("valid request")

        self.assertEqual(resp.content, "OK")
        # Both attempts on the bad request failed, so the subsequent valid request still sent think=False.
        self.assertEqual(len(seen), 3)
        self.assertIs(seen[0].get("think"), False)
        self.assertNotIn("think", seen[1])
        self.assertIs(seen[2].get("think"), False)

    def test_non_400_errors_do_not_retry(self) -> None:
        cases = [
            ("404", _http_error("http://127.0.0.1:11434/api/chat", 404, "model not found"), "ollama pull"),
            ("500", _http_error("http://127.0.0.1:11434/api/chat", 500, "internal error"), "HTTP 500"),
            ("url", urllib.error.URLError("connection refused"), "Could not connect to Ollama"),
        ]
        for label, exc, expected_msg in cases:
            with self.subTest(case=label):
                calls = 0

                def fake_open(req: Any, **kwargs: Any) -> _FakeHTTPResponse:
                    nonlocal calls
                    del req, kwargs
                    calls += 1
                    raise exc

                runner = self._make_runner()
                with mock.patch("gembassy.engine.local_runners._open_request", side_effect=fake_open):
                    with self.assertRaises(BackendUnavailableError) as ctx:
                        runner._generate_sync("hello")
                self.assertEqual(calls, 1)
                self.assertIn(expected_msg, str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
