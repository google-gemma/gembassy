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

"""Environment configuration, verified TLS helper, and private file utilities."""

from __future__ import annotations

import json
import os
from pathlib import Path
import ssl
import tempfile
from typing import Any, Dict, Mapping


def get_gembassy_home() -> Path:
    """Return the per-user Gembassy state directory (default ``~/.gembassy``)."""
    override = os.environ.get("GEMBASSY_HOME", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".gembassy"


def create_verified_ssl_context() -> ssl.SSLContext:
    """Build a strict TLS context with certificate and hostname verification."""
    try:
        import certifi  # type: ignore

        ctx = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        ctx = ssl.create_default_context()
    ctx.check_hostname = True
    ctx.verify_mode = ssl.CERT_REQUIRED
    return ctx


def load_dotenv(
    dotenv_path: Path | str | None = None,
    *,
    override: bool = False,
) -> Dict[str, str]:
    """Load ``KEY=VALUE`` pairs from a local ``.env`` file into ``os.environ``.

    Existing environment variables always take precedence unless ``override``
    is explicitly ``True``. Zero external dependencies required.
    """
    candidates = (
        [Path(dotenv_path).expanduser()]
        if dotenv_path is not None
        else [Path.cwd() / ".env"]
    )
    loaded: Dict[str, str] = {}
    for candidate in candidates:
        try:
            if not candidate.is_file():
                continue
            raw_text = candidate.read_text(encoding="utf-8")
        except OSError:
            continue

        for raw_line in raw_text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            if "=" not in line:
                continue
            key, _, raw_val = line.partition("=")
            key = key.strip()
            if not key or not key.replace("_", "").isalnum():
                continue
            val = raw_val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                val = val[1:-1]
            elif " #" in val:
                val = val.split(" #", 1)[0].rstrip()

            loaded[key] = val
            if override or not os.environ.get(key):
                os.environ[key] = val
        break
    return loaded


def write_private_text(path: Path, content: str) -> None:
    """Atomically write ``content`` to ``path`` with ``0o600`` owner-only mode."""
    target = Path(path).expanduser()
    parent = target.parent
    parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        os.chmod(parent, 0o700)
    except OSError:
        pass

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=str(parent),
    )
    tmp_path = Path(tmp_name)
    try:
        try:
            os.chmod(tmp_path, 0o600)
        except OSError:
            pass
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
        try:
            os.chmod(target, 0o600)
        except OSError:
            pass
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def write_private_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically write ``payload`` as UTF-8 JSON with ``0o600`` permissions."""
    serialized = json.dumps(dict(payload), indent=2, ensure_ascii=False) + "\n"
    write_private_text(path, serialized)
