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

"""Local Gemma 4 E4B Side-Gate Camera Skill (`camera_skill.py`).

Extracts up to 8 frames at 1 fps from a local video clip (via `ffmpeg`) or loads
`.jpg`/`.png` frames from a directory/file, analyzes them locally on Gemma 4 E4B
so footage never leaves the machine, injects `"side_gate_camera"` into
`Security`'s private sensor slice, and runs the House Council so `Security`
reports what it saw and `Host` connects it to the household calendar.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional

from gembassy.engine.llm_runner import BaseLLMRunner
from gembassy.orchestrator.council import (
    AgentTurn,
    clean_agent_text,
    export_run_log,
    run_council,
)
from gembassy.orchestrator.scenarios import HouseState, get_scenario
from gembassy.skills.registry import (
    SkillError,
    SkillRegistry,
    get_skill_registry,
)

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp"})
VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"})
MAX_FRAME_FILE_BYTES = 25 * 1024 * 1024

CAMERA_SYSTEM_PROMPT = (
    "You are running a local smart-home camera skill on this laptop. "
    "Describe factually in one or two short sentences what happens in these "
    "1-fps frames. Mention people, direction of movement, and notable objects, "
    "without guessing personal names."
)


def _read_verified_image_bytes(image_path: Path) -> bytes:
    """Read an image file after verifying size limits and image magic bytes."""
    size = image_path.stat().st_size
    if size <= 0:
        raise SkillError(f"Camera frame file is empty: {image_path.name}")
    if size > MAX_FRAME_FILE_BYTES:
        raise SkillError(
            f"Camera frame '{image_path.name}' exceeds {MAX_FRAME_FILE_BYTES // (1024 * 1024)} MB limit."
        )
    data = image_path.read_bytes()
    is_png = data.startswith(b"\x89PNG\r\n\x1a\n")
    is_jpeg = data.startswith(b"\xff\xd8\xff")
    is_webp = len(data) >= 12 and data.startswith(b"RIFF") and data[8:12] == b"WEBP"
    if not (is_png or is_jpeg or is_webp):
        raise SkillError(
            f"File '{image_path.name}' does not have valid PNG, JPEG, or WebP magic bytes."
        )
    return data


def extract_frames(
    source_path: str | Path,
    max_frames: int = 8,
    fps: float = 1.0,
) -> List[bytes]:
    """Load up to `max_frames` image bytes at `fps` from a video, image, or folder."""
    path = Path(source_path)
    if not path.exists():
        raise FileNotFoundError(f"Camera input path does not exist: {path}")

    limit = max(1, int(max_frames))

    if path.is_dir():
        frame_files = sorted(
            p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not frame_files:
            raise SkillError(
                f"No .jpg/.png/.webp frame images found in directory: {path}"
            )
        return [_read_verified_image_bytes(p) for p in frame_files[:limit]]

    suffix = path.suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        return [_read_verified_image_bytes(path)]

    if suffix in VIDEO_EXTENSIONS:
        from gembassy.engine.hardware import find_executable

        ffmpeg_bin = shutil.which("ffmpeg") or find_executable("ffmpeg")
        if not ffmpeg_bin:
            raise SkillError(
                f"Cannot decode video '{path.name}' because `ffmpeg` is not on PATH. "
                "Install `ffmpeg` or pass a directory of 1-fps `.jpg`/`.png` frames."
            )
        fps_clamped = max(0.1, min(float(fps), 30.0))
        with tempfile.TemporaryDirectory(prefix="gembassy_frames_") as tmp_dir:
            out_pattern = str(Path(tmp_dir) / "frame_%02d.jpg")
            cmd = [
                ffmpeg_bin,
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(path),
                "-vf",
                f"fps={fps_clamped}",
                "-frames:v",
                str(limit),
                out_pattern,
            ]
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=60.0,
                check=False,
            )
            if proc.returncode != 0:
                raise SkillError(
                    f"ffmpeg failed to extract frames from '{path.name}': {proc.stderr.strip()}"
                )
            extracted = sorted(Path(tmp_dir).glob("frame_*.jpg"))
            if not extracted:
                raise SkillError(f"No frames could be extracted from '{path.name}'.")
            return [_read_verified_image_bytes(f) for f in extracted[:limit]]

    raise SkillError(
        f"Unsupported camera input '{path.name}'. Pass a directory of frames, "
        f"an image ({', '.join(sorted(IMAGE_EXTENSIONS))}), or a video clip "
        f"({', '.join(sorted(VIDEO_EXTENSIONS))})."
    )


async def analyze_camera_frames_async(
    frames: List[bytes],
    runner: BaseLLMRunner,
    skill_id: str = "side_gate_camera",
    registry: Optional[SkillRegistry] = None,
) -> Dict[str, Any]:
    """Run local Gemma 4 E4B multimodal inference on `frames` (footage stays local)."""
    if not frames:
        raise ValueError("`frames` must contain at least one image.")

    active_registry = registry or get_skill_registry()
    started = time.perf_counter()
    exec_result = await active_registry.execute_skill_prompt_async(
        skill_id=skill_id,
        runner=runner,
        images=frames,
        system_prompt=CAMERA_SYSTEM_PROMPT,
    )
    elapsed = time.perf_counter() - started
    raw_obs = str(exec_result.get("observation", ""))
    description = clean_agent_text(raw_obs, word_limit=35) or raw_obs.strip()

    return {
        "skill_id": exec_result["skill_id"],
        "device_name": exec_result["device_name"],
        "target_agent": exec_result["target_agent"],
        "frame_count": len(frames),
        "description": description,
        "latency_sec": round(elapsed, 3),
        "tok_sec": exec_result["tok_sec"],
        "model_name": exec_result["model_name"],
        "backend_name": exec_result["backend_name"],
        "is_simulated": exec_result["is_simulated"],
        "footage_kept_local": True,
    }


def analyze_camera_frames(
    frames: List[bytes],
    runner: BaseLLMRunner,
    skill_id: str = "side_gate_camera",
    registry: Optional[SkillRegistry] = None,
) -> Dict[str, Any]:
    """Synchronous wrapper around `analyze_camera_frames_async`."""
    coro = analyze_camera_frames_async(
        frames=frames,
        runner=runner,
        skill_id=skill_id,
        registry=registry,
    )
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop and loop.is_running():
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result()
    return asyncio.run(coro)


async def run_side_gate_watch_async(
    source_path: str | Path,
    runner: BaseLLMRunner,
    state: Optional[HouseState] = None,
    user_message: str = "Check the side gate.",
    max_frames: int = 8,
    fps: float = 1.0,
    actuate: bool = True,
    include_passes: bool = True,
    on_turn_start: Optional[Callable[[AgentTurn], None]] = None,
    registry: Optional[SkillRegistry] = None,
    export_log_path: Optional[str | Path] = None,
    skill_id: str = "side_gate_camera",
) -> Dict[str, Any]:
    """Extract 1-fps frames, run approved skill `skill_id` on local Gemma, then the council.

    Only the skill's reviewed Gemma prompt runs; a drafted skill's `python_code`
    is kept for human review and is never executed.
    """
    active_registry = registry or get_skill_registry()
    active_registry.require_approved(skill_id)
    frames = await asyncio.to_thread(
        extract_frames,
        source_path,
        max_frames=max_frames,
        fps=fps,
    )
    observation = await analyze_camera_frames_async(
        frames=frames,
        runner=runner,
        skill_id=skill_id,
        registry=active_registry,
    )

    active_state = state if state is not None else get_scenario("side_gate")
    active_state.update_sensor("skills", observation["skill_id"], observation["description"])

    turns = await run_council(
        user_message=user_message,
        runner=runner,
        state=active_state,
        actuate=actuate,
        include_passes=include_passes,
        on_turn_start=on_turn_start,
        camera_event=observation["target_agent"] == "Security",
    )

    if export_log_path is not None:
        export_run_log(
            output_path=export_log_path,
            turns=turns,
            user_message=user_message,
            state=active_state,
            runner=runner,
            extra={"camera_observation": observation},
        )

    return {
        "observation": observation,
        "frame_count": len(frames),
        "turns": turns,
        "state": active_state.to_dict(),
        "is_simulated": runner.is_simulated,
    }


def run_side_gate_watch(
    source_path: str | Path,
    runner: BaseLLMRunner,
    state: Optional[HouseState] = None,
    user_message: str = "Check the side gate.",
    max_frames: int = 8,
    fps: float = 1.0,
    actuate: bool = True,
    include_passes: bool = True,
    on_turn_start: Optional[Callable[[AgentTurn], None]] = None,
    registry: Optional[SkillRegistry] = None,
    export_log_path: Optional[str | Path] = None,
    skill_id: str = "side_gate_camera",
) -> Dict[str, Any]:
    """Synchronous wrapper around `run_side_gate_watch_async`."""
    coro = run_side_gate_watch_async(
        source_path=source_path,
        runner=runner,
        state=state,
        user_message=user_message,
        max_frames=max_frames,
        fps=fps,
        actuate=actuate,
        include_passes=include_passes,
        on_turn_start=on_turn_start,
        registry=registry,
        export_log_path=export_log_path,
        skill_id=skill_id,
    )
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop and loop.is_running():
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result()
    return asyncio.run(coro)
