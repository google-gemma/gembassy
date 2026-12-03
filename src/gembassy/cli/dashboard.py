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

"""100% Offline Material 3 Web UI & Local JSON/SSE HTTP Server for Gembassy.

Serves a self-contained single-page Material 3 application from bundled package
assets (`gembassy.cli.static`) with zero external URLs, CDNs, or web fonts so
the entire interface renders identically when the internet cable is unplugged,
plus company-agnostic local JSON (`POST /api/chat`) and SSE
(`POST /api/chat/stream`) endpoints for custom scripts and automations.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import logging
import os
from pathlib import Path
import tempfile
import threading
from typing import Any, Dict, List, Optional, Tuple
import urllib.parse
import webbrowser

from gembassy import __version__
from gembassy.assets import bundled_sample_frames_dir, read_sample_camera_docs
from gembassy.cli.main import SCENARIO_CHOICES, _load_scenario_state, _runner_metadata
from gembassy.cli.static import read_static_asset
from gembassy.config import load_dotenv
from gembassy.engine.hardware import detect_system_info
from gembassy.engine.llm_runner import resolve_runner
from gembassy.integrations.hue import get_hue_bridge
from gembassy.orchestrator.scenarios import AGENT_SPECS
from gembassy.skills.registry import approve_skill, get_skill_registry, list_skills
from gembassy.skills.skill_writer import draft_skill_from_docs

logger = logging.getLogger("gembassy.cli.dashboard")

# Threat model: a single-resident server bound to 127.0.0.1 by default. It has
# no user accounts or TLS, so it relies on the Host-header (DNS rebinding) and
# Origin/Sec-Fetch-Site (CSRF) checks below. Do not expose it beyond loopback
# without adding authentication and TLS in front of it.

MAX_JSON_BODY_BYTES = 262_144  # 256 KiB cap on all JSON POST payloads
MAX_DISCARD_BODY_BYTES = 8 * 1024 * 1024
MAX_CHAT_MESSAGE_CHARS = 4_000
MAX_SENSOR_VALUE_CHARS = 2_000
MAX_DOCS_TEXT_CHARS = 120_000

CONTENT_SECURITY_POLICY = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "img-src 'self' data:; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'none'; "
    "frame-ancestors 'none'; "
    "form-action 'self'"
)

_SENSITIVE_PATH_PARTS = frozenset(
    {
        ".ssh",
        ".aws",
        ".gnupg",
        ".kube",
        ".config",
        ".gembassy",
        ".git",
        ".env",
        ".netrc",
        ".docker",
    }
)
_SYSTEM_PREFIXES = (
    "/etc",
    "/proc",
    "/sys",
    "/root",
    "/var/log",
    "/private/etc",
)


def _extract_host_only(raw_host: str) -> str:
    """Extract lowercase hostname/IP from an HTTP `Host` header value."""
    value = (raw_host or "").strip().lower()
    if not value:
        return ""
    if value.startswith("["):
        end = value.find("]")
        return value[1:end] if end != -1 else value
    if value.count(":") == 1:
        return value.split(":", 1)[0]
    return value


def _is_private_or_loopback_ip(host_only: str) -> bool:
    """Return True if `host_only` is a literal loopback, private LAN, or link-local IP."""
    try:
        addr = ipaddress.ip_address(host_only)
        return bool(addr.is_loopback or addr.is_private or addr.is_link_local)
    except ValueError:
        return False


def _allowed_watch_roots() -> List[Path]:
    """Return resolved directory roots from which `/api/watch` may read local media."""
    roots: List[Path] = []
    candidates = [
        Path.cwd(),
        Path(tempfile.gettempdir()),
        Path("/tmp"),
    ]
    extra_watch = os.environ.get("GEMBASSY_WATCH_DIR", "").strip()
    if extra_watch:
        candidates.append(Path(extra_watch).expanduser())

    for candidate in candidates:
        try:
            if candidate.exists():
                roots.append(candidate.resolve())
        except OSError:
            continue
    return roots


def _validate_explicit_watch_path(raw_path: str) -> Tuple[Optional[Path], int, str]:
    """Validate an explicit `/api/watch` path against traversal and sensitive directories."""
    cleaned = raw_path.strip()
    if not cleaned or "\x00" in cleaned:
        return None, 400, "Invalid watch path."

    raw_parts = Path(cleaned).parts
    if ".." in raw_parts:
        return None, 400, "Parent directory traversal ('..') is not allowed."

    try:
        resolved = Path(cleaned).expanduser().resolve()
    except OSError as exc:
        return None, 400, f"Invalid watch path: {exc}"

    lower_parts = {p.lower() for p in resolved.parts}
    if lower_parts & _SENSITIVE_PATH_PARTS:
        return None, 403, "Access to hidden configuration or credential directories is forbidden."

    posix_str = resolved.as_posix()
    if any(posix_str == p or posix_str.startswith(f"{p}/") for p in _SYSTEM_PREFIXES):
        return None, 403, "Access to operating-system directories is forbidden."
    if os.name == "nt" and resolved.drive:
        win_lower = str(resolved).lower()
        if "\\windows\\" in win_lower or win_lower.endswith("\\windows"):
            return None, 403, "Access to operating-system directories is forbidden."

    allowed_roots = _allowed_watch_roots()
    if not any(resolved == root or resolved.is_relative_to(root) for root in allowed_roots):
        return (
            None,
            403,
            "Watch path must be inside the current working directory, "
            "system temp directory, or GEMBASSY_WATCH_DIR.",
        )

    if not resolved.exists():
        return None, 400, f"Path not found: {resolved}"

    return resolved, 200, ""


def _agent_slices_from_state(state: Any) -> List[Dict[str, Any]]:
    cards: List[Dict[str, Any]] = []
    for spec in AGENT_SPECS:
        private_fields = state.private_data_for(spec.name)
        sec_list = list(private_fields.keys()) or list(spec.sections)
        cards.append({
            "agent": spec.name,
            "name": spec.name,
            "role": spec.role,
            "sections": sec_list,
            "private_data": private_fields,
        })
    return cards


def _flat_state_map(state: Any) -> Dict[str, str]:
    flat: Dict[str, str] = {}
    for spec in AGENT_SPECS:
        flat.update(state.private_data_for(spec.name))
    return flat


def _list_scenario_summaries() -> List[Dict[str, str]]:
    summaries: List[Dict[str, str]] = []
    for sc_id in SCENARIO_CHOICES:
        st = _load_scenario_state(sc_id)
        summaries.append({
            "scenario_id": sc_id,
            "title": st.title,
            "time_label": st.time_label,
            "suggested_prompt": st.suggested_prompt,
        })
    return summaries


def _list_skills_serialized() -> List[Dict[str, Any]]:
    return [dataclasses.asdict(item) for item in list_skills()]


class DashboardAppState:
    """Thread-safe container holding the loaded runner, `HouseState`, and run logs."""

    def __init__(
        self,
        *,
        backend: str = "auto",
        model_name: Optional[str] = None,
        api_base: Optional[str] = None,
        initial_scenario: str = "call_at_3",
    ) -> None:
        self.lock = threading.Lock()
        self.turn_lock = threading.Lock()
        self.backend_requested = backend
        kwargs: Dict[str, Any] = {"backend": backend}
        if model_name:
            kwargs["model_name"] = model_name
        if api_base:
            kwargs["api_base"] = api_base

        self.runner = resolve_runner(**kwargs)
        self.runner_meta = _runner_metadata(self.runner, backend)
        self.sys_info = detect_system_info()
        self.state = _load_scenario_state(initial_scenario)
        self.baseline_state = self.state.clone()
        self.has_live_edits = False
        self.run_history: List[Dict[str, Any]] = []
        self.sample_camera_docs = read_sample_camera_docs()

    def refresh_hue_configured(self) -> bool:
        try:
            return get_hue_bridge().is_configured
        except Exception:
            return self.sys_info.hue_configured

    def serialize_state(self) -> Dict[str, Any]:
        with self.lock:
            hue_ok = self.refresh_hue_configured()
            state_dict = self.state.to_dict()
            baseline_flat = _flat_state_map(self.baseline_state)
            return {
                "gembassy_version": __version__,
                "scenario_id": state_dict["scenario_id"],
                "title": state_dict["title"],
                "time_label": state_dict["time_label"],
                "suggested_prompt": state_dict["suggested_prompt"],
                "is_simulated": self.runner_meta["is_simulated"],
                "model_name": self.runner_meta["model_name"],
                "backend_name": self.runner_meta["backend_name"],
                "sections": state_dict["sections"],
                "flat_sections": _flat_state_map(self.state),
                "baseline_sections": baseline_flat,
                "agents": _agent_slices_from_state(self.state),
                "scenarios": _list_scenario_summaries(),
                "backend": {
                    "backend_name": self.runner_meta["backend_name"],
                    "model_name": self.runner_meta["model_name"],
                    "is_simulated": self.runner_meta["is_simulated"],
                },
                "system": {
                    "os": self.sys_info.os_display,
                    "arch": self.sys_info.arch,
                    "cpu": self.sys_info.cpu_brand,
                    "ram_gb": self.sys_info.total_ram_gb,
                    "accelerator": self.sys_info.accelerator,
                    "hue_configured": hue_ok,
                    "gemini_key_set": self.sys_info.gemini_api_key_set,
                },
                "skills": _list_skills_serialized(),
                "sample_camera_docs": self.sample_camera_docs,
                "run_count": len(self.run_history),
            }

    def switch_scenario(self, scenario_id: str) -> Dict[str, Any]:
        if scenario_id not in SCENARIO_CHOICES:
            raise ValueError(
                f"Unknown scenario '{scenario_id}'. Valid scenarios: {', '.join(SCENARIO_CHOICES)}"
            )
        with self.lock:
            self.state = _load_scenario_state(scenario_id)
            self.baseline_state = self.state.clone()
            self.has_live_edits = False
        return self.serialize_state()

    def update_sections(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        def _clamp(val: Any) -> str:
            return str(val)[:MAX_SENSOR_VALUE_CHARS]

        registry = get_skill_registry()
        with self.lock:
            if "sections" in payload and isinstance(payload["sections"], dict):
                for k, v in payload["sections"].items():
                    sec_key = str(k)[:64]
                    if isinstance(v, dict):
                        self.state.sections[sec_key] = {
                            str(ik)[:64]: _clamp(iv) for ik, iv in v.items()
                        }
                    else:
                        self.state.set_section_value(sec_key, _clamp(v))
                self.has_live_edits = True
            elif "section" in payload:
                sec_name = str(payload["section"])[:64]
                val = payload.get("value", "")
                if "key" in payload and payload["key"] is not None:
                    self.state.update_sensor(sec_name, str(payload["key"])[:64], _clamp(val))
                elif registry.find_skill(sec_name) is not None:
                    self.state.update_sensor("skills", sec_name, _clamp(val))
                elif isinstance(val, dict):
                    self.state.sections[sec_name] = {
                        str(ik)[:64]: _clamp(iv) for ik, iv in val.items()
                    }
                else:
                    self.state.set_section_value(sec_name, _clamp(val))
                self.has_live_edits = True
            else:
                for k, v in payload.items():
                    if k in self.state.sections or k == "skills":
                        sec_key = str(k)[:64]
                        if isinstance(v, dict):
                            self.state.sections[sec_key] = {
                                str(ik)[:64]: _clamp(iv) for ik, iv in v.items()
                            }
                        else:
                            self.state.set_section_value(sec_key, _clamp(v))
                        self.has_live_edits = True
        return self.serialize_state()

    def record_run(
        self,
        user_message: str,
        turns: List[Dict[str, Any]],
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        with self.lock:
            entry: Dict[str, Any] = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "scenario_id": self.state.scenario_id,
                "time_label": self.state.time_label,
                "user_message": user_message,
                "is_simulated": self.runner_meta["is_simulated"],
                "backend": self.runner_meta["backend_name"],
                "model": self.runner_meta["model_name"],
                "turns": copy.deepcopy(turns),
                "post_turn_sections": copy.deepcopy(self.state.sections),
            }
            if extra:
                entry.update(extra)
            self.run_history.append(entry)

    def build_export_log(self) -> Dict[str, Any]:
        with self.lock:
            return {
                "exported_at_utc": datetime.now(timezone.utc).isoformat(),
                "gembassy_version": __version__,
                "is_simulated": self.runner_meta["is_simulated"],
                "backend": self.runner_meta["backend_name"],
                "model": self.runner_meta["model_name"],
                "hardware": {
                    "os": self.sys_info.os_display,
                    "arch": self.sys_info.arch,
                    "cpu": self.sys_info.cpu_brand,
                    "ram_gb": self.sys_info.total_ram_gb,
                    "accelerator": self.sys_info.accelerator,
                },
                "runs": copy.deepcopy(self.run_history),
                "current_state": copy.deepcopy(self.state.sections),
            }


class GembassyThreadingHTTPServer(ThreadingHTTPServer):
    """Multi-threaded local HTTP server carrying isolated `DashboardAppState`."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: Tuple[str, int],
        handler_class: type[BaseHTTPRequestHandler],
        app_state: DashboardAppState,
    ) -> None:
        self.app_state = app_state
        self.bind_host = (server_address[0] or "127.0.0.1").strip().lower()
        super().__init__(server_address, handler_class)

    def server_close(self) -> None:
        try:
            self.app_state.runner.close()
        except Exception:
            pass
        super().server_close()


class _PayloadError(ValueError):
    """Raised when an HTTP request body violates size or content-type constraints."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


class DashboardHTTPRequestHandler(BaseHTTPRequestHandler):
    """Multi-threaded HTTP + SSE request handler for the offline Material 3 UI."""

    protocol_version = "HTTP/1.1"
    _request_body_read = False

    @property
    def app_state(self) -> DashboardAppState:
        return self.server.app_state  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        logger.debug(format, *args)

    def parse_request(self) -> bool:
        self._request_body_read = False
        return super().parse_request()

    def _discard_request_body(self) -> None:
        """Drain an unread request body and close the connection after responding."""
        self.close_connection = True
        if self._request_body_read or self.headers.get("Transfer-Encoding"):
            return
        self._request_body_read = True
        try:
            remaining = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return
        remaining = min(remaining, MAX_DISCARD_BODY_BYTES)
        if remaining <= 0:
            return
        previous_timeout = self.connection.gettimeout()
        self.connection.settimeout(5.0)
        try:
            while remaining > 0:
                chunk = self.rfile.read(min(remaining, 65_536))
                if not chunk:
                    break
                remaining -= len(chunk)
        except OSError as exc:
            logger.debug("Stopped draining rejected request body: %s", exc)
        finally:
            self.connection.settimeout(previous_timeout)

    def _host_is_allowed(self, host_only: str) -> bool:
        """Validate `host_only` against loopback, explicit bind address, or LAN IP on wildcard bind."""
        if not host_only:
            return False
        hosts = {"127.0.0.1", "localhost", "::1"}
        bind_host = getattr(self.server, "bind_host", "127.0.0.1")
        if bind_host and bind_host not in ("0.0.0.0", "::", ""):
            hosts.add(bind_host)
        bound_addr = str(self.server.server_address[0]).strip().lower()
        if bound_addr and bound_addr not in ("0.0.0.0", "::", ""):
            hosts.add(bound_addr)
        if host_only in hosts:
            return True
        if bind_host in ("0.0.0.0", "::") and _is_private_or_loopback_ip(host_only):
            return True
        return False

    def _check_host_header(self) -> bool:
        """Guard against DNS-rebinding attacks targeting local HTTP servers."""
        raw_host = self.headers.get("Host")
        if raw_host is None:
            return True
        host_only = _extract_host_only(raw_host)
        if self._host_is_allowed(host_only):
            return True
        self._send_json(
            {"ok": False, "error": "Forbidden Host header (DNS rebinding protection)."},
            status=403,
        )
        return False

    def _check_post_origin(self) -> bool:
        """Guard mutating POST endpoints against cross-origin browser CSRF requests."""
        sec_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
        if sec_site and sec_site not in ("same-origin", "none"):
            self._send_json(
                {"ok": False, "error": "Cross-site POST requests are forbidden."},
                status=403,
            )
            return False

        origin = self.headers.get("Origin")
        if origin is not None:
            parsed = urllib.parse.urlparse(origin.strip())
            origin_host = (parsed.hostname or "").strip().lower()
            bound_port = int(self.server.server_address[1])
            origin_port = parsed.port or (443 if parsed.scheme == "https" else 80)
            if (
                parsed.scheme not in ("http", "https")
                or not self._host_is_allowed(origin_host)
                or origin_port != bound_port
            ):
                self._send_json(
                    {"ok": False, "error": "Cross-origin POST requests are forbidden."},
                    status=403,
                )
                return False

        return True

    def _send_security_headers(self) -> None:
        self.send_header("Content-Security-Policy", CONTENT_SECURITY_POLICY)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Permissions-Policy",
            "camera=(), microphone=(), geolocation=(), payment=(), usb=()",
        )
        self.send_header("Cache-Control", "no-store")

    def _request_has_body(self) -> bool:
        if self.headers.get("Transfer-Encoding"):
            return True
        try:
            return int(self.headers.get("Content-Length") or 0) > 0
        except ValueError:
            return True

    def _send_bytes(
        self,
        body: bytes,
        content_type: str,
        status: int = 200,
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        if not self._request_body_read and self._request_has_body():
            self._discard_request_body()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self._send_security_headers()
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_json(
        self,
        payload: Any,
        status: int = 200,
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        encoded = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        self._send_bytes(
            encoded,
            content_type="application/json; charset=utf-8",
            status=status,
            extra_headers=extra_headers,
        )

    def _send_method_not_allowed(self, allowed: str) -> None:
        self._send_json(
            {"ok": False, "error": f"Method {self.command} not allowed. Use {allowed}."},
            status=405,
            extra_headers={"Allow": allowed},
        )

    def _read_json_body(self) -> Dict[str, Any]:
        if self.headers.get("Transfer-Encoding"):
            raise _PayloadError(
                411, "Chunked Transfer-Encoding is not supported; send Content-Length."
            )

        ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if ctype != "application/json":
            raise _PayloadError(415, "Content-Type must be 'application/json'.")

        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            return {}
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise _PayloadError(400, "Invalid Content-Length header.") from exc

        if length < 0:
            raise _PayloadError(400, "Negative Content-Length header.")
        if length > MAX_JSON_BODY_BYTES:
            raise _PayloadError(
                413,
                f"Request body exceeds maximum size of {MAX_JSON_BODY_BYTES} bytes.",
            )
        if length == 0:
            return {}

        raw_bytes = self.rfile.read(length)
        self._request_body_read = True
        raw = raw_bytes.decode("utf-8")
        if not raw.strip():
            return {}
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise _PayloadError(400, "JSON body must be an object.")
        return parsed

    def _write_sse(self, event_name: str, data: Dict[str, Any]) -> None:
        chunk = f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
        self.wfile.write(chunk.encode("utf-8"))
        self.wfile.flush()

    def do_HEAD(self) -> None:  # noqa: N802
        self.do_GET()

    def do_PUT(self) -> None:  # noqa: N802
        if not self._check_host_header():
            return
        self._send_method_not_allowed("GET, HEAD, POST")

    def do_DELETE(self) -> None:  # noqa: N802
        if not self._check_host_header():
            return
        self._send_method_not_allowed("GET, HEAD, POST")

    def do_PATCH(self) -> None:  # noqa: N802
        if not self._check_host_header():
            return
        self._send_method_not_allowed("GET, HEAD, POST")

    def do_OPTIONS(self) -> None:  # noqa: N802
        if not self._check_host_header():
            return
        self._send_method_not_allowed("GET, HEAD, POST")

    def do_GET(self) -> None:  # noqa: N802
        if not self._check_host_header():
            return

        path = urllib.parse.urlparse(self.path).path

        if path in ("/", "/index.html"):
            body, ctype = read_static_asset("index.html")
            self._send_bytes(body, content_type=ctype)
            return

        if path in ("/static/styles.css", "/static/app.js"):
            asset_name = path.rsplit("/", 1)[-1]
            body, ctype = read_static_asset(asset_name)
            self._send_bytes(body, content_type=ctype)
            return

        if path == "/api/state":
            self._send_json(self.app_state.serialize_state())
            return

        if path == "/api/scenario":
            self._send_method_not_allowed("POST")
            return

        if path == "/api/skills":
            self._send_json({"ok": True, "skills": _list_skills_serialized()})
            return

        if path == "/api/export-log":
            log_payload = self.app_state.build_export_log()
            self._send_json(
                log_payload,
                extra_headers={
                    "Content-Disposition": 'attachment; filename="gembassy_run_log.json"'
                },
            )
            return

        self._send_json({"ok": False, "error": f"Not found: {path}"}, status=404)

    def do_POST(self) -> None:  # noqa: N802
        if not self._check_host_header():
            return
        if not self._check_post_origin():
            return

        path = urllib.parse.urlparse(self.path).path

        try:
            body = self._read_json_body()
        except _PayloadError as exc:
            self._send_json({"ok": False, "error": exc.message}, status=exc.status)
            return
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._send_json({"ok": False, "error": f"Invalid JSON body: {exc}"}, status=400)
            return

        if path == "/api/scenario":
            sc_id = str(body.get("scenario_id") or "call_at_3")
            try:
                with self.app_state.turn_lock:
                    updated = self.app_state.switch_scenario(sc_id)
                self._send_json({"ok": True, **updated})
            except ValueError as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=400)
            return

        if path == "/api/state":
            with self.app_state.turn_lock:
                updated = self.app_state.update_sections(body)
            self._send_json({"ok": True, **updated})
            return

        if path == "/api/chat":
            self._handle_chat_sync(body)
            return

        if path == "/api/chat/stream":
            self._handle_chat_stream(body)
            return

        if path == "/api/skills/draft":
            self._handle_skill_draft(body)
            return

        if path == "/api/skills/approve":
            self._handle_skill_approve(body)
            return

        if path == "/api/watch":
            self._handle_watch(body)
            return

        self._send_json({"ok": False, "error": f"Not found: {path}"}, status=404)

    def _prepare_chat_turn(self, body: Dict[str, Any]) -> Optional[Tuple[str, bool, str]]:
        """Validate chat request payload and return `(msg, actuate, requested_scenario)`."""
        user_msg = str(body.get("message") or "").strip()
        if not user_msg:
            self._send_json({"ok": False, "error": "Field 'message' is required."}, status=400)
            return None
        if len(user_msg) > MAX_CHAT_MESSAGE_CHARS:
            self._send_json(
                {"ok": False, "error": f"Message exceeds {MAX_CHAT_MESSAGE_CHARS} characters."},
                status=400,
            )
            return None

        requested_scenario = str(body.get("scenario_id") or "").strip()
        if requested_scenario and requested_scenario not in SCENARIO_CHOICES:
            self._send_json(
                {
                    "ok": False,
                    "error": (
                        f"Unknown scenario '{requested_scenario}'. "
                        f"Valid scenarios: {', '.join(SCENARIO_CHOICES)}"
                    ),
                },
                status=400,
            )
            return None

        return user_msg, bool(body.get("actuate", True)), requested_scenario

    def _handle_chat_sync(self, body: Dict[str, Any]) -> None:
        from gembassy.orchestrator.council import stream_council

        prepared = self._prepare_chat_turn(body)
        if prepared is None:
            return
        user_msg, actuate, requested_scenario = prepared

        async def _collect() -> List[Dict[str, Any]]:
            items: List[Dict[str, Any]] = []
            async for ev in stream_council(
                user_message=user_msg,
                runner=self.app_state.runner,
                state=self.app_state.state,
                actuate=actuate,
                include_passes=True,
            ):
                ev_copy = dict(ev)
                ev_copy.setdefault("is_simulated", self.app_state.runner_meta["is_simulated"])
                items.append(ev_copy)
            return items

        with self.app_state.turn_lock:
            if requested_scenario:
                self.app_state.switch_scenario(requested_scenario)
            turns = asyncio.run(_collect())
            self.app_state.record_run(user_msg, turns)
            state_snapshot = self.app_state.serialize_state()
            scenario_id = self.app_state.state.scenario_id

        spoken = [t for t in turns if not t.get("passed")]
        self._send_json({
            "ok": True,
            "is_simulated": self.app_state.runner_meta["is_simulated"],
            "backend": self.app_state.runner_meta["backend_name"],
            "model": self.app_state.runner_meta["model_name"],
            "scenario_id": scenario_id,
            "user_message": user_msg,
            "turns": turns,
            "responses": spoken,
            "state": state_snapshot,
        })

    def _handle_chat_stream(self, body: Dict[str, Any]) -> None:
        from gembassy.orchestrator.council import stream_council

        prepared = self._prepare_chat_turn(body)
        if prepared is None:
            return
        user_msg, actuate, requested_scenario = prepared

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self._send_security_headers()
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        turns: List[Dict[str, Any]] = []
        stream_failed = False

        async def _drive_sse() -> None:
            nonlocal stream_failed
            queue: asyncio.Queue[Optional[Tuple[str, Dict[str, Any]]]] = asyncio.Queue()

            def _on_turn_start(turn_obj: Any) -> None:
                queue.put_nowait((
                    "turn_start",
                    {
                        "type": "turn_start",
                        "agent": str(turn_obj.agent),
                        "role": str(turn_obj.role),
                    },
                ))

            async def _producer() -> None:
                nonlocal stream_failed
                try:
                    async for ev in stream_council(
                        user_message=user_msg,
                        runner=self.app_state.runner,
                        state=self.app_state.state,
                        actuate=actuate,
                        include_passes=True,
                        on_turn_start=_on_turn_start,
                    ):
                        ev_copy = dict(ev)
                        ev_copy.setdefault(
                            "is_simulated", self.app_state.runner_meta["is_simulated"]
                        )
                        passed = bool(ev_copy.get("passed"))
                        ev_copy["type"] = "turn_pass" if passed else "turn_reply"
                        turns.append(ev_copy)
                        await queue.put(("turn", ev_copy))
                        if ev_copy.get("actuation"):
                            await queue.put((
                                "actuation",
                                {"type": "actuation", **dict(ev_copy["actuation"])},
                            ))
                        await queue.put((
                            "state_update",
                            {"type": "state_update", "state": self.app_state.serialize_state()},
                        ))
                except Exception as exc:
                    stream_failed = True
                    await queue.put(("error", {"type": "error", "error": str(exc)}))
                finally:
                    await queue.put(None)

            task = asyncio.create_task(_producer())
            while True:
                item = await queue.get()
                if item is None:
                    break
                ev_name, ev_data = item
                self._write_sse(ev_name, ev_data)
            await task

        try:
            with self.app_state.turn_lock:
                if requested_scenario:
                    self.app_state.switch_scenario(requested_scenario)
                self._write_sse(
                    "meta",
                    {
                        "type": "meta",
                        "user_message": user_msg,
                        "is_simulated": self.app_state.runner_meta["is_simulated"],
                        "backend": self.app_state.runner_meta["backend_name"],
                        "model": self.app_state.runner_meta["model_name"],
                        "scenario_id": self.app_state.state.scenario_id,
                    },
                )
                asyncio.run(_drive_sse())
                if not stream_failed:
                    self.app_state.record_run(user_msg, turns)
                    self._write_sse(
                        "done",
                        {
                            "type": "done",
                            "turns": turns,
                            "is_simulated": self.app_state.runner_meta["is_simulated"],
                            "state": self.app_state.serialize_state(),
                        },
                    )
        except (BrokenPipeError, ConnectionResetError):
            logger.debug("SSE client disconnected early.")

    def _handle_skill_draft(self, body: Dict[str, Any]) -> None:
        device_name = str(body.get("device_name") or "Garden Cam").strip()[:120]
        docs_text = str(body.get("docs_text") or "").strip()
        if not docs_text:
            self._send_json({"ok": False, "error": "docs_text is required."}, status=400)
            return
        if len(docs_text) > MAX_DOCS_TEXT_CHARS:
            self._send_json(
                {"ok": False, "error": f"docs_text exceeds {MAX_DOCS_TEXT_CHARS} characters."},
                status=400,
            )
            return

        explicit_model = str(body.get("model") or "").strip() or None
        try:
            draft = draft_skill_from_docs(
                device_name=device_name,
                docs_text=docs_text,
                api_key=body.get("api_key"),
                model=explicit_model,
            )
            self._send_json({"ok": True, "draft": dataclasses.asdict(draft)})
        except Exception as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=400)

    def _handle_skill_approve(self, body: Dict[str, Any]) -> None:
        skill_id = str(body.get("skill_id") or "").strip()[:120]
        if not skill_id:
            self._send_json({"ok": False, "error": "skill_id is required."}, status=400)
            return

        try:
            approved = approve_skill(skill_id)
            self._send_json({
                "ok": True,
                "skill": dataclasses.asdict(approved),
                "skills": _list_skills_serialized(),
            })
        except Exception as exc:
            reason = exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
            self._send_json({"ok": False, "error": str(reason)}, status=400)

    def _handle_watch(self, body: Dict[str, Any]) -> None:
        from gembassy.skills.camera_skill import run_side_gate_watch

        requested_scenario = str(body.get("scenario_id") or "").strip()
        if requested_scenario and requested_scenario not in SCENARIO_CHOICES:
            self._send_json(
                {
                    "ok": False,
                    "error": (
                        f"Unknown scenario '{requested_scenario}'. "
                        f"Valid scenarios: {', '.join(SCENARIO_CHOICES)}"
                    ),
                },
                status=400,
            )
            return

        user_msg = str(body.get("message") or "Check the side gate.").strip()[:MAX_CHAT_MESSAGE_CHARS]
        skill_id = str(body.get("skill_id") or "side_gate_camera").strip()[:120]
        raw_path = body.get("path")

        def _execute_on(target: Path, source_label: str) -> None:
            with self.app_state.turn_lock:
                if requested_scenario:
                    if requested_scenario != self.app_state.state.scenario_id:
                        self.app_state.switch_scenario(requested_scenario)
                else:
                    is_default_gate_skill = skill_id == "side_gate_camera"
                    should_auto_switch = is_default_gate_skill and not self.app_state.has_live_edits
                    if should_auto_switch and self.app_state.state.scenario_id != "side_gate":
                        self.app_state.switch_scenario("side_gate")
                res = run_side_gate_watch(
                    source_path=target,
                    runner=self.app_state.runner,
                    state=self.app_state.state,
                    user_message=user_msg,
                    actuate=True,
                    include_passes=True,
                    skill_id=skill_id,
                )
                obs_raw = res.get("observation")
                observation = (
                    str(obs_raw.get("description") or "")
                    if isinstance(obs_raw, dict)
                    else str(obs_raw or "")
                )
                turns = list(res.get("turns") or [])
                self.app_state.record_run(
                    user_msg,
                    turns,
                    extra={
                        "camera_source": source_label,
                        "camera_observation": obs_raw,
                    },
                )
                state_snapshot = self.app_state.serialize_state()

            self._send_json({
                "ok": True,
                "is_simulated": self.app_state.runner_meta["is_simulated"],
                "observation": observation,
                "observation_detail": obs_raw,
                "frame_count": int(res.get("frame_count") or 0),
                "turns": turns,
                "state": state_snapshot,
            })

        try:
            if raw_path is None or not str(raw_path).strip():
                with bundled_sample_frames_dir() as sample_dir:
                    _execute_on(sample_dir, "bundled:sample_frames")
                return

            validated_path, err_status, err_msg = _validate_explicit_watch_path(str(raw_path))
            if validated_path is None:
                self._send_json({"ok": False, "error": err_msg}, status=err_status)
                return

            _execute_on(validated_path, str(validated_path))
        except Exception as exc:
            reason = exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
            self._send_json({"ok": False, "error": str(reason)}, status=400)


def create_dashboard_server(
    host: str = "127.0.0.1",
    port: int = 8484,
    backend: str = "auto",
    model_name: Optional[str] = None,
    api_base: Optional[str] = None,
    initial_scenario: str = "call_at_3",
) -> GembassyThreadingHTTPServer:
    """Create and bind a multi-threaded Material 3 dashboard HTTP server.

    Pass ``port=0`` in automated tests to bind an ephemeral localhost port
    (inspect ``server.server_address[1]``).
    """
    load_dotenv()
    app_state = DashboardAppState(
        backend=backend,
        model_name=model_name,
        api_base=api_base,
        initial_scenario=initial_scenario,
    )
    return GembassyThreadingHTTPServer((host, port), DashboardHTTPRequestHandler, app_state)


def start_dashboard(
    port: int = 8484,
    open_browser: bool = True,
    backend: str = "auto",
    model_name: Optional[str] = None,
    api_base: Optional[str] = None,
    host: str = "127.0.0.1",
) -> None:
    """Launch the local offline Material 3 web app and block until interrupted."""
    server = create_dashboard_server(
        host=host,
        port=port,
        backend=backend,
        model_name=model_name,
        api_base=api_base,
    )
    actual_host, actual_port = server.server_address[:2]
    url = f"http://{actual_host}:{actual_port}"
    meta = server.app_state.runner_meta
    sys_info = server.app_state.sys_info

    print(f"\nGembassy Offline Web App running at: {url}", flush=True)
    print(
        f"Runtime: {meta['model_name']} via {meta['backend_name']} "
        f"on {sys_info.os_display} ({sys_info.accelerator})",
        flush=True,
    )
    if meta["is_simulated"]:
        print("[SIMULATED LLM — --backend mock] Dry-run simulator active.", flush=True)
    print("Press Ctrl+C to stop the server.\n", flush=True)

    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Gembassy web server...")
    finally:
        server.server_close()
