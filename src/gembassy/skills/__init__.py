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

"""Hybrid device skills (`Gemini builds, Gemma runs`) for Gembassy."""

from __future__ import annotations

from gembassy.skills.camera_skill import (
    CAMERA_SYSTEM_PROMPT,
    analyze_camera_frames,
    analyze_camera_frames_async,
    extract_frames,
    run_side_gate_watch,
    run_side_gate_watch_async,
)
from gembassy.skills.registry import (
    SAFETY_NOTICE,
    SIDE_GATE_CAMERA_SKILL,
    SkillApprovalRequiredError,
    SkillDraft,
    SkillError,
    SkillRegistry,
    SkillWriterConfigError,
    approve_skill,
    execute_skill_prompt,
    get_skill_registry,
    list_skills,
    reset_skill_registry,
)
from gembassy.skills.skill_writer import (
    DEFAULT_GEMINI_MODEL,
    create_verified_ssl_context,
    draft_skill_from_docs,
)

__all__ = [
    "CAMERA_SYSTEM_PROMPT",
    "DEFAULT_GEMINI_MODEL",
    "SAFETY_NOTICE",
    "SIDE_GATE_CAMERA_SKILL",
    "SkillApprovalRequiredError",
    "SkillDraft",
    "SkillError",
    "SkillRegistry",
    "SkillWriterConfigError",
    "analyze_camera_frames",
    "analyze_camera_frames_async",
    "approve_skill",
    "create_verified_ssl_context",
    "draft_skill_from_docs",
    "execute_skill_prompt",
    "extract_frames",
    "get_skill_registry",
    "list_skills",
    "reset_skill_registry",
    "run_side_gate_watch",
    "run_side_gate_watch_async",
]
