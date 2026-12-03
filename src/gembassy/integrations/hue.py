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

"""Philips Hue Local LAN Integration for Gembassy.

Controls smart lights over the local network HTTP/HTTPS REST API with state
read-back verification. When no bridge IP or API key is configured, operates
against an in-memory simulated bulb table with zero network calls or timeouts.
"""

from __future__ import annotations

import copy
import json
import logging
import os
from pathlib import Path
import re
import ssl
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple
import urllib.error
import urllib.request

from gembassy.config import get_gembassy_home, load_dotenv, write_private_json

logger = logging.getLogger("gembassy.integrations.hue")

DEFAULT_OFFICE_LIGHTS: Tuple[str, ...] = ("Office Desks", "Office Bed")

# Mired values on the Hue color-temperature scale (153 = 6500K daylight, 370 = 2700K warm white).
HUE_CT_DAYLIGHT_MIREDS = 153
HUE_CT_WARM_MIREDS = 370

# Read-back tolerances: bridges can report values a step or two away from the
# requested ones (for example after rounding or gamut clamping).
_BRI_READBACK_TOLERANCE = 3
_CT_READBACK_TOLERANCE = 10
_CT_WORD_RE = re.compile(r"\bct\b", re.IGNORECASE)


def resolve_target_light_names() -> Tuple[str, ...]:
    """Return the Hue light names that `Lights` actuates.

    Reads the comma-separated `HUE_LIGHT_NAMES` environment variable (for
    example `HUE_LIGHT_NAMES="Desk Lamp, Ceiling"`), falling back to
    `DEFAULT_OFFICE_LIGHTS`. Names match bridge lights exactly or by substring.
    """
    raw = os.environ.get("HUE_LIGHT_NAMES", "")
    names = tuple(part.strip() for part in raw.split(",") if part.strip())
    return names or DEFAULT_OFFICE_LIGHTS


def _readback_mismatch(
    state_obj: Dict[str, Any],
    on: bool,
    brightness: Optional[int],
    color_temp: Optional[int],
) -> Optional[str]:
    """Return a reason if a read-back bulb state differs from the requested one."""
    if state_obj.get("reachable") is False:
        return "unreachable"
    if bool(state_obj.get("on")) != bool(on):
        return f"on={state_obj.get('on')}"
    if not on:
        return None
    reported_bri = state_obj.get("bri")
    if brightness is not None and isinstance(reported_bri, (int, float)):
        if abs(int(reported_bri) - brightness) > _BRI_READBACK_TOLERANCE:
            return f"bri={reported_bri}"
    reported_ct = state_obj.get("ct")
    if color_temp is not None and isinstance(reported_ct, (int, float)):
        if abs(int(reported_ct) - color_temp) > _CT_READBACK_TOLERANCE:
            return f"ct={reported_ct}"
    return None


def _default_config_path() -> Path:
    override = os.environ.get("GEMBASSY_HUE_CONFIG", "").strip()
    if override:
        return Path(override)
    return get_gembassy_home() / "hue_config.json"


def _initial_simulated_lights() -> Dict[str, Dict[str, Any]]:
    return {
        "1": {
            "name": "Office Desks",
            "state": {
                "on": True,
                "bri": 77,
                "ct": HUE_CT_WARM_MIREDS,
                "reachable": True,
            },
        },
        "2": {
            "name": "Office Bed",
            "state": {
                "on": True,
                "bri": 77,
                "ct": HUE_CT_WARM_MIREDS,
                "reachable": True,
            },
        },
        "3": {
            "name": "Hallway",
            "state": {
                "on": False,
                "bri": 127,
                "ct": HUE_CT_WARM_MIREDS,
                "reachable": True,
            },
        },
    }


def _response_has_hue_error(response_obj: Any) -> bool:
    """Return True if a Hue v1 response contains an error object."""
    if isinstance(response_obj, list):
        return any(isinstance(entry, dict) and "error" in entry for entry in response_obj)
    return isinstance(response_obj, dict) and "error" in response_obj


def _entry_is_ct_error(err: Any) -> bool:
    if isinstance(err, dict):
        address = str(err.get("address", ""))
        if address.endswith("/ct"):
            return True
        description = str(err.get("description", ""))
        return bool(_CT_WORD_RE.search(description))
    if isinstance(err, str):
        return bool(_CT_WORD_RE.search(err))
    return False


def _response_has_ct_error(response_obj: Any) -> bool:
    """Return True if a Hue v1 PUT response reports that `ct` is unsupported."""
    if isinstance(response_obj, list):
        return any(
            isinstance(entry, dict) and _entry_is_ct_error(entry.get("error"))
            for entry in response_obj
        )
    if isinstance(response_obj, dict):
        return _entry_is_ct_error(response_obj.get("error"))
    return False


class PhilipsHueBridge:
    """Local LAN controller for a Philips Hue Bridge with simulated fallback."""

    def __init__(
        self,
        bridge_ip: Optional[str] = None,
        api_key: Optional[str] = None,
        config_path: Optional[Path] = None,
        timeout_sec: float = 3.0,
        load_saved: bool = False,
    ) -> None:
        if load_saved:
            load_dotenv()
        self._config_path = config_path or _default_config_path()
        self.timeout_sec = timeout_sec

        saved_ip: Optional[str] = None
        saved_key: Optional[str] = None
        if load_saved:
            saved_ip, saved_key = self._read_saved_config()

        env_ip = os.environ.get("HUE_BRIDGE_IP", "").strip() or None
        env_key = os.environ.get("HUE_API_KEY", "").strip() or None

        resolved_ip = bridge_ip if bridge_ip is not None else (env_ip or saved_ip)
        resolved_key = api_key if api_key is not None else (env_key or saved_key)

        self.bridge_ip: Optional[str] = resolved_ip.strip() if resolved_ip else None
        self.api_key: Optional[str] = resolved_key.strip() if resolved_key else None

        # Local Philips Hue bridges serve a self-signed certificate on private LAN IPs.
        self._lan_ssl_ctx = ssl._create_unverified_context()
        self._simulated_lights: Dict[str, Dict[str, Any]] = _initial_simulated_lights()

    @property
    def is_configured(self) -> bool:
        """True when both a local bridge address and API key are configured."""
        return bool(self.bridge_ip and self.api_key)

    def _read_saved_config(self) -> Tuple[Optional[str], Optional[str]]:
        """Read saved bridge credentials from disk if present."""
        try:
            if self._config_path.exists():
                data = json.loads(self._config_path.read_text(encoding="utf-8"))
                ip = (data.get("bridge_ip") or "").strip() or None
                key = (data.get("api_key") or "").strip() or None
                if ip and key:
                    return ip, key
        except (OSError, ValueError, TypeError) as exc:
            logger.debug("Could not read Hue config at %s: %s", self._config_path, exc)
        return None, None

    def save_config(self) -> None:
        """Persist `bridge_ip` and `api_key` atomically with `0o600` permissions."""
        payload = {"bridge_ip": self.bridge_ip, "api_key": self.api_key}
        write_private_json(self._config_path, payload)

    def _candidate_urls(self, endpoint: str) -> List[Tuple[str, bool]]:
        """Build `(url, use_tls)` pairs to try for `endpoint`.

        Non-loopback LAN bridges use HTTPS exclusively unless the user explicitly
        configured an `http://` base URL, preventing silent cleartext transmission
        of `self.api_key` on transient TLS timeouts.
        """
        if not self.bridge_ip:
            return []
        target = self.bridge_ip.rstrip("/")
        if target.startswith("https://"):
            return [(f"{target}{endpoint}", True)]
        if target.startswith("http://"):
            return [(f"{target}{endpoint}", False)]

        parsed_host = (urllib.parse.urlsplit(f"//{target}").hostname or "").lower()
        if parsed_host in ("127.0.0.1", "localhost", "::1"):
            schemes = [("http", False), ("https", True)]
        else:
            schemes = [("https", True)]
        return [(f"{scheme}://{target}{endpoint}", use_tls) for scheme, use_tls in schemes]

    def _request(
        self,
        endpoint: str,
        method: str = "GET",
        data: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Optional[Any], int]:
        """Perform a local HTTP/HTTPS request to the Hue Bridge.

        Returns `(parsed_json, http_status)`. Returns `(None, 0)` if unreachable.
        """
        if not self.bridge_ip:
            return None, 0

        payload = json.dumps(data).encode("utf-8") if data is not None else None
        headers = {"Content-Type": "application/json"} if payload is not None else {}

        last_status = 0
        for url, use_tls in self._candidate_urls(endpoint):
            req = urllib.request.Request(
                url,
                data=payload,
                method=method,
                headers=headers,
            )
            try:
                handlers: List[urllib.request.BaseHandler] = [urllib.request.ProxyHandler({})]
                if use_tls:
                    handlers.append(urllib.request.HTTPSHandler(context=self._lan_ssl_ctx))
                opener = urllib.request.build_opener(*handlers)
                with opener.open(req, timeout=self.timeout_sec) as resp:
                    raw = resp.read().decode("utf-8")
                    parsed = json.loads(raw) if raw.strip() else {}
                    return parsed, resp.status
            except urllib.error.HTTPError as exc:
                last_status = exc.code
                try:
                    err_body = exc.read().decode("utf-8")
                    parsed_err = json.loads(err_body) if err_body.strip() else {"error": err_body}
                except Exception:
                    parsed_err = {"error": str(exc)}
                return parsed_err, exc.code
            except Exception as exc:
                safe_url = url.replace(self.api_key, "<redacted>") if self.api_key else url
                safe_err = str(exc).replace(self.api_key, "<redacted>") if self.api_key else str(exc)
                logger.debug("Hue %s %s failed: %s", method, safe_url, safe_err)
                continue

        return None, last_status

    def discover_bridge(self, candidate_ip: Optional[str] = None) -> Optional[str]:
        """Verify a local Philips Hue Bridge IP if provided or configured."""
        ip = (candidate_ip or self.bridge_ip or os.environ.get("HUE_BRIDGE_IP", "")).strip()
        if not ip:
            return None
        previous = self.bridge_ip
        self.bridge_ip = ip
        res, status = self._request("/api/config")
        if status == 200 and isinstance(res, dict) and ("name" in res or "bridgeid" in res):
            return ip
        self.bridge_ip = previous
        return None

    def pair_button(self) -> Tuple[bool, str]:
        """Register an application key with the Hue Bridge (requires link button press)."""
        ip = self.discover_bridge()
        if not ip:
            return False, "No Philips Hue Bridge found. Specify --ip <bridge-lan-ip>."

        res, _ = self._request("/api", method="POST", data={"devicetype": "gembassy#council"})
        if isinstance(res, list) and res:
            first = res[0]
            if isinstance(first, dict) and "success" in first:
                key = str(first["success"].get("username", "")).strip()
                if key:
                    self.api_key = key
                    self.save_config()
                    reset_hue_bridge()
                    return True, key
            if isinstance(first, dict) and "error" in first:
                desc = first["error"].get("description", "Link button not pressed")
                return False, str(desc)

        return False, "Failed to pair with Hue Bridge. Press the physical link button and retry."

    def get_lights(self) -> Dict[str, Any]:
        """Return light state dictionary (from real LAN bridge or simulated table)."""
        if not self.is_configured:
            return copy.deepcopy(self._simulated_lights)

        res, status = self._request(f"/api/{self.api_key}/lights")
        if status == 200 and isinstance(res, dict) and not _response_has_hue_error(res):
            return res
        return {}

    def find_light_by_name(
        self,
        name_query: str,
        lights: Optional[Dict[str, Any]] = None,
    ) -> Optional[Tuple[str, Dict[str, Any]]]:
        """Find a light `(id, info)` by exact or substring name match."""
        catalog = lights if lights is not None else self.get_lights()
        query_lower = name_query.lower().strip()

        for lid, info in catalog.items():
            if info.get("name", "").lower().strip() == query_lower:
                return str(lid), info

        for lid, info in catalog.items():
            if query_lower in info.get("name", "").lower().strip():
                return str(lid), info

        for lid, info in catalog.items():
            lname = info.get("name", "").lower().strip()
            if lname and lname in query_lower:
                return str(lid), info

        return None

    def set_light_state(
        self,
        light_id: str | int,
        on: bool = True,
        brightness: Optional[int] = None,
        color_temp: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Set a single bulb's state. Retries without `ct` on dimmable-only bulbs."""
        lid = str(light_id)
        clamped_bri = max(1, min(int(brightness), 254)) if brightness is not None else None
        clamped_ct = max(153, min(int(color_temp), 500)) if color_temp is not None else None

        if not self.is_configured:
            bulb = self._simulated_lights.setdefault(
                lid,
                {"name": f"Light {lid}", "state": {"on": False, "bri": 254, "reachable": True}},
            )
            bulb["state"]["on"] = bool(on)
            if on and clamped_bri is not None:
                bulb["state"]["bri"] = clamped_bri
            if on and clamped_ct is not None:
                bulb["state"]["ct"] = clamped_ct
            return {
                "ok": True,
                "simulated": True,
                "light_id": lid,
                "on": bool(on),
                "bri": bulb["state"].get("bri"),
                "ct": bulb["state"].get("ct"),
                "ct_fallback": False,
            }

        body: Dict[str, Any] = {"on": bool(on)}
        if on and clamped_bri is not None:
            body["bri"] = clamped_bri
        if on and clamped_ct is not None:
            body["ct"] = clamped_ct

        endpoint = f"/api/{self.api_key}/lights/{lid}/state"
        res, status = self._request(endpoint, method="PUT", data=body)

        ct_fallback = False
        if "ct" in body and (status >= 400 or res is None or _response_has_ct_error(res)):
            retry_body = {k: v for k, v in body.items() if k != "ct"}
            res, status = self._request(endpoint, method="PUT", data=retry_body)
            ct_fallback = True

        ok = status == 200 and res is not None and not _response_has_hue_error(res)
        return {
            "ok": ok,
            "simulated": False,
            "status_code": status,
            "light_id": lid,
            "on": bool(on),
            "bri": clamped_bri,
            "ct": None if ct_fallback else clamped_ct,
            "ct_fallback": ct_fallback,
            "raw": res,
        }

    def set_light_by_name(
        self,
        name_query: str,
        on: bool = True,
        brightness: Optional[int] = None,
        color_temp: Optional[int] = None,
        lights_cache: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """Set a bulb by human-readable name and return `(ok, message, detail_dict)`."""
        match = self.find_light_by_name(name_query, lights=lights_cache)
        if not match:
            return False, f"No light found matching '{name_query}'", {"ok": False, "name": name_query}

        lid, info = match
        outcome = self.set_light_state(
            lid,
            on=on,
            brightness=brightness,
            color_temp=color_temp,
        )
        ok = bool(outcome.get("ok"))
        state_word = "ON" if on else "OFF"
        label = info.get("name", name_query)
        return ok, f"'{label}' (ID {lid}) -> {state_word}", {**outcome, "name": label}

    def actuate_lights(
        self,
        names: Optional[Iterable[str]] = None,
        on: bool = False,
        brightness: Optional[int] = None,
        color_temp: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Set target lights and read their state back to verify the change.

        `names` defaults to `resolve_target_light_names()` on a real bridge and to
        the simulated table's `DEFAULT_OFFICE_LIGHTS` otherwise. Verification
        compares `on`, `reachable`, and when turning lights on also `bri` and `ct`
        (within small tolerances, skipping `ct` for bulbs that rejected colour
        temperature).
        """
        simulated = not self.is_configured
        if names is not None:
            target_names = tuple(names)
        elif simulated:
            target_names = DEFAULT_OFFICE_LIGHTS
        else:
            target_names = resolve_target_light_names()
        started = time.perf_counter()
        per_light: List[Dict[str, Any]] = []
        ct_fallback_any = False
        expected_bri = max(1, min(int(brightness), 254)) if brightness is not None else None
        expected_ct = max(153, min(int(color_temp), 500)) if color_temp is not None else None

        initial_catalog = self.get_lights()
        for name in target_names:
            ok, msg, detail = self.set_light_by_name(
                name,
                on=on,
                brightness=brightness,
                color_temp=color_temp,
                lights_cache=initial_catalog,
            )
            ct_fallback_any = ct_fallback_any or bool(detail.get("ct_fallback"))
            per_light.append({"name": name, "ok": ok, "message": msg, **detail})

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        any_ok = any(item["ok"] for item in per_light)

        # Read back bulb states to verify the change took effect.
        readback_catalog = self.get_lights() if any_ok else initial_catalog
        mismatched: List[str] = []
        mismatch_reasons: Dict[str, str] = {}
        readback_states: Dict[str, Dict[str, Any]] = {}
        for name, light_result in zip(target_names, per_light):
            matched = self.find_light_by_name(name, lights=readback_catalog)
            if not matched:
                mismatched.append(name)
                mismatch_reasons[name] = "not found"
                continue
            _, info = matched
            label = info.get("name", name)
            state_obj = info.get("state", {})
            readback_states[label] = dict(state_obj)
            if not light_result.get("ok"):
                mismatched.append(label)
                mismatch_reasons[label] = "put error"
                continue
            reason = _readback_mismatch(
                state_obj,
                on=on,
                brightness=expected_bri,
                color_temp=None if light_result.get("ct_fallback") else expected_ct,
            )
            if reason is not None:
                mismatched.append(label)
                mismatch_reasons[label] = reason

        verified = bool(any_ok and not mismatched)
        mode_tag = "simulated" if simulated else "LAN"
        if not on:
            action_desc = "off"
        elif color_temp == HUE_CT_DAYLIGHT_MIREDS and not ct_fallback_any:
            pct = round(((brightness or 254) / 254) * 100)
            action_desc = f"{pct}% daylight"
        elif brightness is not None:
            pct = round((brightness / 254) * 100)
            action_desc = f"{pct}% brightness"
        else:
            action_desc = "on"

        joined_names = ", ".join(target_names)
        reasons_text = ", ".join(f"{k}: {v}" for k, v in mismatch_reasons.items())
        verify_label = "verified" if verified else f"unverified ({reasons_text or 'bridge error'})"
        detail_str = f"lights ({mode_tag}): {joined_names} -> {action_desc} · {verify_label}"

        return {
            "ok": any_ok,
            "simulated": simulated,
            "verified": verified,
            "on": bool(on),
            "brightness": brightness,
            "color_temp": None if ct_fallback_any else color_temp,
            "ct_fallback": ct_fallback_any,
            "lights": per_light,
            "readback": readback_states,
            "mismatched": mismatched,
            "mismatch_reasons": mismatch_reasons,
            "elapsed_ms": elapsed_ms,
            "action": action_desc,
            "detail": detail_str,
        }


_GLOBAL_HUE_BRIDGE: Optional[PhilipsHueBridge] = None


def get_hue_bridge(load_saved: bool = True) -> PhilipsHueBridge:
    """Return the shared `PhilipsHueBridge` singleton."""
    global _GLOBAL_HUE_BRIDGE
    if _GLOBAL_HUE_BRIDGE is None:
        _GLOBAL_HUE_BRIDGE = PhilipsHueBridge(load_saved=load_saved)
    return _GLOBAL_HUE_BRIDGE


def reset_hue_bridge() -> None:
    """Reset the shared `PhilipsHueBridge` singleton (useful in tests)."""
    global _GLOBAL_HUE_BRIDGE
    _GLOBAL_HUE_BRIDGE = None


def actuate_lights(
    on: bool = False,
    brightness: Optional[int] = None,
    color_temp: Optional[int] = None,
    names: Optional[Iterable[str]] = None,
    bridge: Optional[PhilipsHueBridge] = None,
) -> Dict[str, Any]:
    """Actuate the configured target lights and verify read-back state."""
    active_bridge = bridge or get_hue_bridge()
    return active_bridge.actuate_lights(
        names=names,
        on=on,
        brightness=brightness,
        color_temp=color_temp,
    )
