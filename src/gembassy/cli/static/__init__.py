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

"""Bundled offline static assets (`index.html`, `styles.css`, `app.js`) for `gembassy ui`."""

from __future__ import annotations

from importlib import resources

_ASSET_TYPES = {
    "index.html": "text/html; charset=utf-8",
    "styles.css": "text/css; charset=utf-8",
    "app.js": "application/javascript; charset=utf-8",
}


def read_static_asset(name: str) -> tuple[bytes, str]:
    """Return `(raw_bytes, content_type)` for a bundled dashboard static file."""
    content_type = _ASSET_TYPES.get(name)
    if content_type is None:
        raise FileNotFoundError(f"Unknown static asset: {name}")
    data = resources.files("gembassy.cli.static").joinpath(name).read_bytes()
    return data, content_type
