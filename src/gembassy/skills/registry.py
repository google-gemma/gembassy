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

"""Skill registry and human-approval gate for Gembassy device skills.

Skills drafted from device documentation start in `status="pending_review"` and
cannot run until explicitly approved by the resident via `approve_skill`.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import copy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from gembassy.config import get_gembassy_home, write_private_json
from gembassy.engine.llm_runner import BaseLLMRunner

logger = logging.getLogger("gembassy.skills.registry")

SAFETY_NOTICE = "Always review AI-generated code before you run it."


class SkillError(RuntimeError):
    """Base error for Gembassy skill operations."""


class SkillWriterConfigError(SkillError):
    """Raised when `GEMINI_API_KEY` is missing during skill drafting."""


class SkillApprovalRequiredError(SkillError):
    """Raised when attempting to execute a skill that has not been human-approved."""


@dataclass
class SkillDraft:
    """A device skill definition with its human-review state.

    Only `gemma_prompt` ever runs (on the local Gemma runner, once approved).
    `python_code` is the drafted adapter shown to the reviewer as a reference;
    Gembassy stores and displays it but never imports or executes it.
    """

    skill_id: str
    device_name: str
    description: str
    target_agent: str = "Security"
    gemma_prompt: str = ""
    python_code: str = ""
    model_used: str = "gemini-3.8-flash"
    status: str = "pending_review"
    safety_notice: str = SAFETY_NOTICE
    created_at: str = ""
    approved_at: Optional[str] = None
    builtin: bool = False

    def __post_init__(self) -> None:
        if not self.created_at:
            self.created_at = datetime.now(timezone.utc).isoformat()
        if not self.safety_notice:
            self.safety_notice = SAFETY_NOTICE

    @property
    def is_approved(self) -> bool:
        """True only after explicit human review and approval."""
        return self.status == "approved"

    def to_dict(self) -> Dict[str, Any]:
        """Serialize skill draft for CLI, Web UI, and JSON storage."""
        data = asdict(self)
        data["is_approved"] = self.is_approved
        return data


SIDE_GATE_CAMERA_SKILL = SkillDraft(
    skill_id="side_gate_camera",
    device_name="Side-Gate Camera",
    description=(
        "Samples up to 8 frames at 1 fps from a local clip or frame folder and "
        "runs Gemma 4 E4B locally to summarize people, objects, and activity at "
        "the side gate without sending footage to the cloud."
    ),
    target_agent="Security",
    gemma_prompt=(
        "These frames come from the household side-gate camera at 1 frame per second. "
        "Describe plainly in one or two short sentences whether anyone walks through "
        "the gate, what they are carrying, and whether anyone else is in view. "
        "Do not guess names."
    ),
    python_code=(
        "def sample_side_gate_frames(path, max_frames=8, fps=1.0):\n"
        "    \"\"\"Extract 1 fps frames locally and pass image bytes to local Gemma 4 E4B.\"\"\"\n"
        "    from gembassy.skills.camera_skill import extract_frames\n"
        "    return extract_frames(path, max_frames=max_frames, fps=fps)\n"
    ),
    model_used="built-in (human-reviewed)",
    status="approved",
    safety_notice=SAFETY_NOTICE,
    created_at="2026-10-01T00:00:00+00:00",
    approved_at="2026-10-01T00:00:00+00:00",
    builtin=True,
)


def _default_skills_path() -> Path:
    override = os.environ.get("GEMBASSY_SKILLS_PATH", "").strip()
    if override:
        return Path(override).expanduser()
    return get_gembassy_home() / "skills.json"


class SkillRegistry:
    """Stores built-in and drafted skills, enforcing human review before activation."""

    def __init__(self, storage_path: Optional[Path] = None) -> None:
        self._storage_path = storage_path or _default_skills_path()
        self._last_mtime_ns: Optional[int] = None
        self._skills: Dict[str, SkillDraft] = {}
        self._load()

    @property
    def storage_path(self) -> Path:
        return self._storage_path

    def _stat_mtime_ns(self) -> Optional[int]:
        try:
            return self._storage_path.stat().st_mtime_ns
        except OSError:
            return None

    def refresh_if_changed(self) -> None:
        """Reload skills from disk when `storage_path` was modified externally."""
        current_mtime = self._stat_mtime_ns()
        if current_mtime != self._last_mtime_ns:
            self._load()

    def _load(self) -> None:
        self._skills = {
            SIDE_GATE_CAMERA_SKILL.skill_id: copy.deepcopy(SIDE_GATE_CAMERA_SKILL)
        }
        try:
            if not self._storage_path.exists():
                self._last_mtime_ns = None
                return
            raw = json.loads(self._storage_path.read_text(encoding="utf-8"))
            items = raw.get("skills", []) if isinstance(raw, dict) else []
            allowed_keys = set(SkillDraft.__dataclass_fields__)
            for item in items:
                if not isinstance(item, dict) or not item.get("skill_id"):
                    continue
                filtered = {k: v for k, v in item.items() if k in allowed_keys}
                filtered["builtin"] = False
                draft = SkillDraft(**filtered)
                self._skills[draft.skill_id] = draft
            self._last_mtime_ns = self._stat_mtime_ns()
        except (OSError, ValueError, TypeError) as exc:
            logger.debug("Skipping skill disk load from %s: %s", self._storage_path, exc)

    def _save(self) -> None:
        custom = [
            skill.to_dict()
            for skill in self._skills.values()
            if not skill.builtin
        ]
        try:
            write_private_json(self._storage_path, {"skills": custom})
            self._last_mtime_ns = self._stat_mtime_ns()
        except OSError as exc:
            logger.debug(
                "Skill registry running in-memory (could not write %s): %s",
                self._storage_path,
                exc,
            )

    def list_skills(self) -> List[SkillDraft]:
        """Return copies of all registered skills."""
        return [copy.deepcopy(s) for s in self._skills.values()]

    def find_skill(self, skill_id: str) -> Optional[SkillDraft]:
        """Return a copy of `skill_id` if registered, else `None`."""
        skill = self._skills.get(skill_id)
        return copy.deepcopy(skill) if skill is not None else None

    def get_skill(self, skill_id: str) -> SkillDraft:
        """Look up a skill by `skill_id` or raise `KeyError`."""
        skill = self.find_skill(skill_id)
        if skill is None:
            raise KeyError(f"Unknown skill '{skill_id}'. Available: {list(self._skills)}")
        return skill

    def register_draft(self, draft: SkillDraft) -> SkillDraft:
        """Register a newly drafted skill in `pending_review` state."""
        stored = copy.deepcopy(draft)
        if not stored.builtin:
            stored.status = "pending_review"
            stored.approved_at = None
        stored.safety_notice = SAFETY_NOTICE
        self._skills[stored.skill_id] = stored
        self._save()
        return copy.deepcopy(stored)

    def approve_skill(self, skill_id: str) -> SkillDraft:
        """Mark a reviewed skill `approved` so local agents may run its Gemma prompt."""
        skill = self._skills.get(skill_id)
        if skill is None:
            raise KeyError(f"Unknown skill '{skill_id}'. Available: {list(self._skills)}")
        skill.status = "approved"
        skill.approved_at = datetime.now(timezone.utc).isoformat()
        self._save()
        return copy.deepcopy(skill)

    def require_approved(self, skill_id: str) -> SkillDraft:
        """Return `skill_id` if approved, otherwise raise `SkillApprovalRequiredError`."""
        skill = self.get_skill(skill_id)
        if not skill.is_approved:
            raise SkillApprovalRequiredError(
                f"Skill '{skill_id}' is in status '{skill.status}' and cannot run until "
                f"reviewed and approved (`gembassy skill approve {skill_id}`). "
                f"{SAFETY_NOTICE}"
            )
        return skill

    async def execute_skill_prompt_async(
        self,
        skill_id: str,
        runner: BaseLLMRunner,
        context_text: str = "",
        images: Optional[List[bytes]] = None,
        system_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Execute an approved skill's local Gemma prompt (never executes untrusted Python)."""
        skill = self.require_approved(skill_id)
        prompt = skill.gemma_prompt
        if context_text:
            prompt = f"{prompt}\n\nDevice telemetry:\n{context_text}"
        resp = await runner.generate_async(
            prompt=prompt,
            system_prompt=system_prompt
            or (
                "You are running a local device skill on this machine. "
                "Summarize what the sensor or frames show in one or two factual sentences."
            ),
            images=images,
        )
        return {
            "skill_id": skill.skill_id,
            "device_name": skill.device_name,
            "target_agent": skill.target_agent,
            "observation": resp.content.strip(),
            "latency_sec": round(resp.total_generation_time_sec, 3),
            "tok_sec": round(resp.tokens_per_second, 1),
            "model_name": resp.model_name,
            "backend_name": resp.backend_name,
            "is_simulated": resp.is_simulated,
        }


_GLOBAL_REGISTRY: Optional[SkillRegistry] = None


def get_skill_registry() -> SkillRegistry:
    """Return the default process-wide `SkillRegistry`, refreshing if path or file changed."""
    global _GLOBAL_REGISTRY
    expected_path = _default_skills_path()
    if _GLOBAL_REGISTRY is None or _GLOBAL_REGISTRY.storage_path != expected_path:
        _GLOBAL_REGISTRY = SkillRegistry(storage_path=expected_path)
    else:
        _GLOBAL_REGISTRY.refresh_if_changed()
    return _GLOBAL_REGISTRY


def reset_skill_registry(storage_path: Optional[Path] = None) -> SkillRegistry:
    """Reset the shared `SkillRegistry` (useful in isolated tests)."""
    global _GLOBAL_REGISTRY
    _GLOBAL_REGISTRY = SkillRegistry(storage_path=storage_path)
    return _GLOBAL_REGISTRY


def list_skills(registry: Optional[SkillRegistry] = None) -> List[SkillDraft]:
    """List all built-in and drafted skills."""
    return (registry or get_skill_registry()).list_skills()


def approve_skill(skill_id: str, registry: Optional[SkillRegistry] = None) -> SkillDraft:
    """Mark `skill_id` as human-reviewed and approved."""
    return (registry or get_skill_registry()).approve_skill(skill_id)


def execute_skill_prompt(
    skill_id: str,
    runner: BaseLLMRunner,
    context_text: str = "",
    images: Optional[List[bytes]] = None,
    registry: Optional[SkillRegistry] = None,
) -> Dict[str, Any]:
    """Synchronously execute an approved skill's local Gemma prompt."""
    coro = (registry or get_skill_registry()).execute_skill_prompt_async(
        skill_id=skill_id,
        runner=runner,
        context_text=context_text,
        images=images,
    )
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop and loop.is_running():
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result()
    return asyncio.run(coro)
