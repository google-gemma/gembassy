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

"""Unit and loopback tests for Philips Hue LAN actuation, TLS verification, and secret hygiene."""

from __future__ import annotations

import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
import ssl
import stat
import tempfile
import threading
from typing import Any, Dict, List
import unittest
from unittest.mock import patch
import urllib.error

from gembassy.config import create_verified_ssl_context, load_dotenv
from gembassy.integrations.hue import (
    DEFAULT_OFFICE_LIGHTS,
    HUE_CT_DAYLIGHT_MIREDS,
    PhilipsHueBridge,
    _response_has_ct_error,
    _response_has_hue_error,
    get_hue_bridge,
    reset_hue_bridge,
    resolve_target_light_names,
)


class PhilipsHueBridgeTests(unittest.TestCase):
    """Tests for default Hue configuration, simulated bulbs, LAN read-back, and ct fallback."""

    def test_default_bridge_ip_is_none_and_unconfigured_mode_simulates_cleanly(self) -> None:
        clean_env = {"HUE_BRIDGE_IP": "", "HUE_API_KEY": "", "GEMBASSY_HUE_CONFIG": ""}
        with patch.dict(os.environ, clean_env, clear=False):
            bridge = PhilipsHueBridge(load_saved=False)

        self.assertIsNone(bridge.bridge_ip)
        self.assertFalse(bridge.is_configured)

        result = bridge.actuate_lights(on=False)
        self.assertTrue(result["ok"])
        self.assertTrue(result["simulated"])
        self.assertTrue(result["verified"])
        self.assertFalse(result["readback"]["Office Desks"]["on"])
        self.assertFalse(result["readback"]["Office Bed"]["on"])

    def test_configured_hue_bridge_loopback_put_and_get_readback_with_ct_retry(self) -> None:
        lights_db: Dict[str, Dict[str, Any]] = {
            "1": {
                "name": "Office Desks",
                "supports_ct": False,  # Dimmable-only bulb that rejects colour temperature!
                "state": {"on": False, "bri": 60, "reachable": True},
            },
            "2": {
                "name": "Office Bed",
                "supports_ct": True,
                "state": {"on": False, "bri": 60, "ct": 370, "reachable": True},
            },
        }
        put_log: List[Dict[str, Any]] = []

        class StubHueHandler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/api/test-hue-key/lights":
                    public_view = {
                        lid: {"name": info["name"], "state": copy.deepcopy(info["state"])}
                        for lid, info in lights_db.items()
                    }
                    encoded = json.dumps(public_view).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(encoded)))
                    self.end_headers()
                    self.wfile.write(encoded)
                    return
                self.send_response(404)
                self.end_headers()

            def do_PUT(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                put_log.append({"path": self.path, "body": copy.deepcopy(body)})

                for lid in ("1", "2"):
                    if self.path == f"/api/test-hue-key/lights/{lid}/state":
                        bulb = lights_db[lid]
                        if "ct" in body and not bulb["supports_ct"]:
                            err = [
                                {
                                    "error": {
                                        "type": 6,
                                        "address": f"/lights/{lid}/state/ct",
                                        "description": "parameter, ct, not available",
                                    }
                                }
                            ]
                            encoded = json.dumps(err).encode("utf-8")
                            self.send_response(200)
                            self.send_header("Content-Type", "application/json")
                            self.send_header("Content-Length", str(len(encoded)))
                            self.end_headers()
                            self.wfile.write(encoded)
                            return

                        bulb["state"]["on"] = bool(body.get("on", bulb["state"]["on"]))
                        if "bri" in body:
                            bulb["state"]["bri"] = int(body["bri"])
                        if "ct" in body:
                            bulb["state"]["ct"] = int(body["ct"])
                        ok_resp = [{"success": {f"/lights/{lid}/state/on": bulb["state"]["on"]}}]
                        encoded = json.dumps(ok_resp).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(encoded)))
                        self.end_headers()
                        self.wfile.write(encoded)
                        return

                self.send_response(404)
                self.end_headers()

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                del format, args

        server = ThreadingHTTPServer(("127.0.0.1", 0), StubHueHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        port = server.server_address[1]
        bridge = PhilipsHueBridge(
            bridge_ip=f"127.0.0.1:{port}",
            api_key="test-hue-key",
            load_saved=False,
        )
        self.assertTrue(bridge.is_configured)

        outcome = bridge.actuate_lights(
            on=True,
            brightness=254,
            color_temp=HUE_CT_DAYLIGHT_MIREDS,
        )

        self.assertTrue(outcome["ok"])
        self.assertFalse(outcome["simulated"])
        self.assertTrue(outcome["verified"])
        self.assertTrue(outcome["ct_fallback"])
        self.assertTrue(outcome["readback"]["Office Desks"]["on"])
        self.assertEqual(outcome["readback"]["Office Desks"]["bri"], 254)
        self.assertTrue(outcome["readback"]["Office Bed"]["on"])
        self.assertEqual(outcome["readback"]["Office Bed"]["ct"], HUE_CT_DAYLIGHT_MIREDS)

        light_1_puts = [p["body"] for p in put_log if p["path"].endswith("/lights/1/state")]
        self.assertEqual(len(light_1_puts), 2)
        self.assertIn("ct", light_1_puts[0])
        self.assertNotIn("ct", light_1_puts[1])
        self.assertEqual(light_1_puts[1], {"on": True, "bri": 254})

    def test_unreachable_configured_hue_bridge_fails_fast_without_redundant_polls(self) -> None:
        bridge = PhilipsHueBridge(
            bridge_ip="127.0.0.1:9",
            api_key="test-hue-key",
            load_saved=False,
        )
        with patch.object(bridge, "_request", return_value=(None, 0)) as mock_req:
            outcome = bridge.actuate_lights(on=False)

        self.assertEqual(mock_req.call_count, 1)
        self.assertFalse(outcome["ok"])
        self.assertFalse(outcome["simulated"])
        self.assertFalse(outcome["verified"])


def _fake_hue_request(lights_db: Dict[str, Dict[str, Any]], apply_bri: bool = True):
    """Build a `PhilipsHueBridge._request` stand-in backed by `lights_db`."""

    def _request(endpoint: str, method: str = "GET", data: Any = None):
        if method == "GET" and endpoint == "/api/k/lights":
            return copy.deepcopy(lights_db), 200
        if method == "PUT":
            lid = endpoint.split("/")[4]
            state = lights_db[lid]["state"]
            state["on"] = bool(data.get("on"))
            if apply_bri and "bri" in data:
                state["bri"] = int(data["bri"])
            if "ct" in data:
                state["ct"] = int(data["ct"])
            return [{"success": {f"/lights/{lid}/state/on": state["on"]}}], 200
        return None, 404

    return _request


class HueReadbackVerificationTests(unittest.TestCase):
    """Read-back must confirm reachability, on/off, brightness, and colour temperature."""

    def _lights_db(self) -> Dict[str, Dict[str, Any]]:
        return {
            "1": {"name": "Office Desks", "state": {"on": False, "bri": 100, "ct": 370, "reachable": True}},
            "2": {"name": "Office Bed", "state": {"on": False, "bri": 100, "ct": 370, "reachable": True}},
            "3": {"name": "Desk Lamp", "state": {"on": False, "bri": 100, "ct": 370, "reachable": True}},
        }

    def test_brightness_not_applied_is_reported_unverified(self) -> None:
        bridge = PhilipsHueBridge(bridge_ip="127.0.0.1:9", api_key="k", load_saved=False)
        lights_db = self._lights_db()
        with patch.object(bridge, "_request", side_effect=_fake_hue_request(lights_db, apply_bri=False)):
            outcome = bridge.actuate_lights(
                names=("Office Desks",), on=True, brightness=254, color_temp=HUE_CT_DAYLIGHT_MIREDS
            )
        self.assertTrue(outcome["ok"])
        self.assertFalse(outcome["verified"])
        self.assertEqual(outcome["mismatched"], ["Office Desks"])
        self.assertEqual(outcome["mismatch_reasons"], {"Office Desks": "bri=100"})
        self.assertIn("bri=100", outcome["detail"])

    def test_full_state_match_is_verified_and_off_ignores_brightness(self) -> None:
        bridge = PhilipsHueBridge(bridge_ip="127.0.0.1:9", api_key="k", load_saved=False)
        lights_db = self._lights_db()
        with patch.object(bridge, "_request", side_effect=_fake_hue_request(lights_db)):
            on_outcome = bridge.actuate_lights(
                names=("Office Desks",), on=True, brightness=254, color_temp=HUE_CT_DAYLIGHT_MIREDS
            )
            off_outcome = bridge.actuate_lights(names=("Office Desks",), on=False)
        self.assertTrue(on_outcome["verified"], msg=on_outcome["detail"])
        self.assertEqual(on_outcome["readback"]["Office Desks"]["ct"], HUE_CT_DAYLIGHT_MIREDS)
        self.assertTrue(off_outcome["verified"], msg=off_outcome["detail"])

    def test_wrong_colour_temperature_is_reported_unverified(self) -> None:
        bridge = PhilipsHueBridge(bridge_ip="127.0.0.1:9", api_key="k", load_saved=False)
        lights_db = self._lights_db()
        fake = _fake_hue_request(lights_db)

        def _drop_ct(endpoint: str, method: str = "GET", data: Any = None):
            if method == "PUT" and data:
                data = {k: v for k, v in data.items() if k != "ct"}
            return fake(endpoint, method, data)

        with patch.object(bridge, "_request", side_effect=_drop_ct):
            outcome = bridge.actuate_lights(
                names=("Office Bed",), on=True, brightness=254, color_temp=HUE_CT_DAYLIGHT_MIREDS
            )
        self.assertFalse(outcome["verified"])
        self.assertEqual(outcome["mismatch_reasons"], {"Office Bed": "ct=370"})

    def test_unreachable_bulb_is_reported_unverified(self) -> None:
        bridge = PhilipsHueBridge(bridge_ip="127.0.0.1:9", api_key="k", load_saved=False)
        lights_db = self._lights_db()
        lights_db["1"]["state"]["reachable"] = False
        with patch.object(bridge, "_request", side_effect=_fake_hue_request(lights_db)):
            outcome = bridge.actuate_lights(names=("Office Desks",), on=True, brightness=254)
        self.assertTrue(outcome["ok"])
        self.assertFalse(outcome["verified"])
        self.assertEqual(outcome["mismatch_reasons"], {"Office Desks": "unreachable"})

    def test_hue_light_names_env_selects_target_bulbs_on_real_bridge(self) -> None:
        with patch.dict(os.environ, {"HUE_LIGHT_NAMES": " Desk Lamp ,, "}, clear=False):
            self.assertEqual(resolve_target_light_names(), ("Desk Lamp",))
            bridge = PhilipsHueBridge(bridge_ip="127.0.0.1:9", api_key="k", load_saved=False)
            lights_db = self._lights_db()
            with patch.object(bridge, "_request", side_effect=_fake_hue_request(lights_db)):
                outcome = bridge.actuate_lights(on=True, brightness=200)
            # Simulated bridges keep the demo's office bulbs regardless of the env var.
            simulated = PhilipsHueBridge(bridge_ip="", api_key="", load_saved=False)
            sim_outcome = simulated.actuate_lights(on=False)

        self.assertTrue(outcome["verified"], msg=outcome["detail"])
        self.assertEqual([item["name"] for item in outcome["lights"]], ["Desk Lamp"])
        self.assertTrue(lights_db["3"]["state"]["on"])
        self.assertFalse(lights_db["1"]["state"]["on"])
        self.assertEqual(tuple(sim_outcome["readback"]), DEFAULT_OFFICE_LIGHTS)

        with patch.dict(os.environ, {"HUE_LIGHT_NAMES": ""}, clear=False):
            self.assertEqual(resolve_target_light_names(), DEFAULT_OFFICE_LIGHTS)


class ConfigAndHueSecurityTests(unittest.TestCase):
    """Tests for verified TLS contexts, 0600 credential files, Hue error envelopes, and log redaction."""

    def test_verified_ssl_context_enforces_cert_required_and_hostname_check(self) -> None:
        ctx = create_verified_ssl_context()
        self.assertEqual(ctx.verify_mode, ssl.CERT_REQUIRED)
        self.assertTrue(ctx.check_hostname)

    def test_dotenv_loader_and_private_0600_file_permissions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            dotenv_file = root / ".env"
            dotenv_file.write_text(
                "# Comment line\n"
                "export GEMBASSY_TEST_DOTENV_A='alpha_val'\n"
                'GEMBASSY_TEST_DOTENV_B="beta # inside quotes"\n'
                "GEMBASSY_TEST_EXISTING=from_dotenv\n",
                encoding="utf-8",
            )
            with patch.dict(
                os.environ,
                {
                    "GEMBASSY_TEST_DOTENV_A": "",
                    "GEMBASSY_TEST_DOTENV_B": "",
                    "GEMBASSY_TEST_EXISTING": "already_set",
                },
                clear=False,
            ):
                loaded = load_dotenv(dotenv_file)
                self.assertEqual(loaded["GEMBASSY_TEST_DOTENV_A"], "alpha_val")
                self.assertEqual(os.environ["GEMBASSY_TEST_DOTENV_A"], "alpha_val")
                self.assertEqual(os.environ["GEMBASSY_TEST_DOTENV_B"], "beta # inside quotes")
                self.assertEqual(os.environ["GEMBASSY_TEST_EXISTING"], "already_set")

            hue_cfg_path = root / "hue_config.json"
            with patch.dict(
                os.environ,
                {"GEMBASSY_HUE_CONFIG": str(hue_cfg_path), "HUE_BRIDGE_IP": "", "HUE_API_KEY": ""},
                clear=False,
            ):
                bridge = PhilipsHueBridge(
                    bridge_ip="192.168.1.20",
                    api_key="secret-hue-key",
                    load_saved=False,
                )
                bridge.save_config()
                self.assertTrue(hue_cfg_path.exists())
                if os.name != "nt":
                    self.assertEqual(stat.S_IMODE(hue_cfg_path.stat().st_mode), 0o600)

    def test_hue_http_200_application_error_envelope_sets_ok_false(self) -> None:
        lights_db = {
            "1": {"name": "Office Desks", "state": {"on": False, "bri": 100, "reachable": True}},
        }
        bridge = PhilipsHueBridge(bridge_ip="127.0.0.1:9", api_key="bad-key", load_saved=False)

        def _err_put(endpoint: str, method: str = "GET", data: Any = None):
            del data
            if method == "GET":
                return copy.deepcopy(lights_db), 200
            return [{"error": {"type": 1, "address": endpoint, "description": "unauthorized user"}}], 200

        with patch.object(bridge, "_request", side_effect=_err_put):
            outcome = bridge.actuate_lights(names=("Office Desks",), on=True, brightness=200)

        self.assertTrue(_response_has_hue_error([{"error": {"type": 1, "description": "unauthorized user"}}]))
        self.assertFalse(outcome["ok"])
        self.assertFalse(outcome["verified"])

    def test_hue_ct_error_word_boundary_does_not_match_unrelated_descriptions(self) -> None:
        unrelated = [
            {
                "error": {
                    "type": 901,
                    "address": "/lights/1/state/on",
                    "description": "connection reset while acting on /lights/1/state/on",
                }
            }
        ]
        self.assertFalse(_response_has_ct_error(unrelated))

        ct_err = [
            {
                "error": {
                    "type": 6,
                    "address": "/lights/1/state/ct",
                    "description": "parameter, ct, not available",
                }
            }
        ]
        self.assertTrue(_response_has_ct_error(ct_err))

    def test_hue_pair_button_resets_cached_singleton_and_redacts_api_key_in_logs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            cfg_path = Path(tmp_dir) / "hue_config.json"
            with patch.dict(
                os.environ,
                {"GEMBASSY_HUE_CONFIG": str(cfg_path), "HUE_BRIDGE_IP": "", "HUE_API_KEY": ""},
                clear=False,
            ):
                reset_hue_bridge()
                self.addCleanup(reset_hue_bridge)
                initial = get_hue_bridge()
                self.assertFalse(initial.is_configured)

                pairing = PhilipsHueBridge(bridge_ip="192.168.1.20", load_saved=False)
                with (
                    patch.object(pairing, "discover_bridge", return_value="192.168.1.20"),
                    patch.object(
                        pairing,
                        "_request",
                        return_value=([{"success": {"username": "paired-secret-hue-key"}}], 200),
                    ),
                ):
                    ok, key = pairing.pair_button()

                self.assertTrue(ok)
                self.assertEqual(key, "paired-secret-hue-key")
                refreshed = get_hue_bridge()
                self.assertTrue(refreshed.is_configured)
                self.assertEqual(refreshed.api_key, "paired-secret-hue-key")

                # Verify debug log on failed _request redacts `/api/<key>/lights`.
                with (
                    patch(
                        "urllib.request.OpenerDirector.open",
                        side_effect=urllib.error.URLError("connection refused"),
                    ),
                    self.assertLogs("gembassy.integrations.hue", level=logging.DEBUG) as cm,
                ):
                    refreshed._request(f"/api/{refreshed.api_key}/lights")

                joined_logs = "\n".join(cm.output)
                self.assertNotIn("paired-secret-hue-key", joined_logs)
                self.assertIn("/api/<redacted>/lights", joined_logs)

    def test_lan_hue_bridge_never_downgrades_https_to_cleartext_http_by_default(self) -> None:
        lan_bridge = PhilipsHueBridge(
            bridge_ip="192.168.1.50",
            api_key="secret-hue-key",
            load_saved=False,
        )
        self.assertEqual(
            lan_bridge._candidate_urls("/api/secret-hue-key/lights"),
            [("https://192.168.1.50/api/secret-hue-key/lights", True)],
        )

        explicit_http_bridge = PhilipsHueBridge(
            bridge_ip="http://192.168.1.50",
            api_key="secret-hue-key",
            load_saved=False,
        )
        self.assertEqual(
            explicit_http_bridge._candidate_urls("/api/secret-hue-key/lights"),
            [("http://192.168.1.50/api/secret-hue-key/lights", False)],
        )

        loopback_bridge = PhilipsHueBridge(
            bridge_ip="127.0.0.1:18080",
            api_key="test-key",
            load_saved=False,
        )
        self.assertEqual(
            loopback_bridge._candidate_urls("/api/test-key/lights")[0],
            ("http://127.0.0.1:18080/api/test-key/lights", False),
        )


if __name__ == "__main__":
    unittest.main()
