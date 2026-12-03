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

"""Bundled sample assets accessible from both checkouts and installed wheels."""

from __future__ import annotations

from contextlib import contextmanager
from importlib import resources
from pathlib import Path
from typing import Iterator, List


def read_sample_camera_docs() -> str:
    """Return the bundled sample local camera manual markdown."""
    return (
        resources.files("gembassy.assets")
        .joinpath("sample_camera_docs.md")
        .read_text(encoding="utf-8")
    )


def load_bundled_sample_frames(max_frames: int = 8) -> List[bytes]:
    """Read bundled 1-fps side-gate PNG frames via ``importlib.resources``."""
    frames_dir = resources.files("gembassy.assets").joinpath("sample_frames")
    names = sorted(
        entry.name
        for entry in frames_dir.iterdir()
        if entry.name.lower().endswith(".png")
    )
    if max_frames > 0:
        names = names[:max_frames]
    return [frames_dir.joinpath(name).read_bytes() for name in names]


@contextmanager
def bundled_sample_frames_dir() -> Iterator[Path]:
    """Yield a filesystem ``Path`` to the bundled ``sample_frames`` directory."""
    ref = resources.files("gembassy.assets").joinpath("sample_frames")
    with resources.as_file(ref) as path:
        yield Path(path)
