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

"""Hybrid Skill Writer (`Gemini builds, Gemma runs`).

Reads plain-text device documentation (never camera frames or household media)
and asks Gemini (`gemini-3.8-flash` by default) to draft a local Gemma prompt
and a Python adapter snippet. Both are shown for human review; once approved,
only the Gemma prompt runs. The adapter snippet is never executed by Gembassy.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Dict, Optional
import urllib.error
import urllib.parse
import urllib.request

from gembassy.config import create_verified_ssl_context, load_dotenv
from gembassy.engine.hardware import has_python_module
from gembassy.skills.registry import (
    SAFETY_NOTICE,
    SkillDraft,
    SkillError,
    SkillRegistry,
    SkillWriterConfigError,
    get_skill_registry,
)

logger = logging.getLogger("gembassy.skills.skill_writer")

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"

_CANONICAL_AGENTS = {
    "host": "Host",
    "security": "Security",
    "energy": "Energy",
    "weather": "Weather",
    "lights": "Lights",
}

_SKILL_WRITER_SYSTEM_INSTRUCTION = """
You write local smart-home device skills for Gembassy.
Given a device name and its plain-text documentation, return ONLY a valid JSON
object with these string keys:
- "description": 1-sentence summary of what the local skill observes
- "target_agent": which local agent receives the observation ("Security", "Energy", "Weather", or "Lights")
- "gemma_prompt": the concise prompt that local Gemma 4 E4B will run on each frame or reading on the user's laptop
- "python_code": clean, readable Python helper using only the Python standard library to read/sample the local device feed
""".strip()

_DATA_MEDIA_RE = re.compile(r"data:(?:image|video|audio)/[a-zA-Z0-9.+-]+;base64,", re.IGNORECASE)


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return slug or "custom_device_skill"


def _validate_docs_only(device_name: Any, docs_text: Any) -> tuple[str, str]:
    """Ensure only plain-text device documentation is transmitted to Gemini."""
    if isinstance(device_name, (bytes, bytearray)) or isinstance(docs_text, (bytes, bytearray)):
        raise ValueError(
            "Privacy guard: raw binary bytes or camera frames must never be sent to Gemini. "
            "Pass plain-text device documentation only."
        )
    if not isinstance(device_name, str) or not isinstance(docs_text, str):
        raise ValueError("`device_name` and `docs_text` must be plain strings.")

    clean_name = device_name.strip()
    clean_docs = docs_text.strip()
    if not clean_name or not clean_docs:
        raise ValueError("Both `device_name` and `docs_text` must be non-empty.")

    if _DATA_MEDIA_RE.search(clean_docs):
        raise ValueError(
            "Privacy guard: embedded base64 image/video/audio URIs detected in `docs_text`. "
            "Footage and media must stay on the local machine."
        )
    return clean_name, clean_docs


def _call_gemini_rest(
    prompt_text: str,
    api_key: str,
    model: str,
    api_base: str,
    timeout_sec: float = 45.0,
) -> str:
    """Call the Gemini `generateContent` REST endpoint using stdlib `urllib.request`."""
    base = api_base.rstrip("/")
    url = f"{base}/models/{model}:generateContent"
    payload = {
        "system_instruction": {
            "parts": [{"text": _SKILL_WRITER_SYSTEM_INSTRUCTION}],
        },
        "contents": [
            {
                "role": "user",
                "parts": [{"text": prompt_text}],
            }
        ],
        "generationConfig": {
            "temperature": 0.2,
            "responseMimeType": "application/json",
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
    )
    ssl_ctx = create_verified_ssl_context() if url.startswith("https://") else None
    hostname = (urllib.parse.urlparse(url).hostname or "").strip().lower()
    is_loopback = hostname in ("127.0.0.1", "localhost", "::1")
    try:
        if is_loopback:
            handlers = [urllib.request.ProxyHandler({})]
            if ssl_ctx is not None:
                handlers.append(urllib.request.HTTPSHandler(context=ssl_ctx))
            opener = urllib.request.build_opener(*handlers)
            resp_cm = opener.open(req, timeout=timeout_sec)
        else:
            resp_cm = urllib.request.urlopen(req, context=ssl_ctx, timeout=timeout_sec)
        with resp_cm as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="ignore")
        except Exception:
            pass
        raise SkillError(
            f"Gemini API returned HTTP {exc.code} for model '{model}': {detail or exc.reason}"
        ) from exc
    except urllib.error.URLError as exc:
        raise SkillError(
            f"Could not reach Gemini API at {base} ({exc.reason})."
        ) from exc

    candidates = data.get("candidates") or []
    if candidates and isinstance(candidates[0], dict):
        parts = (candidates[0].get("content") or {}).get("parts") or []
        texts = [
            str(part.get("text", ""))
            for part in parts
            if isinstance(part, dict) and not part.get("thought")
        ]
        joined = "".join(texts).strip()
        if joined:
            return joined

    if isinstance(data.get("text"), str):
        return data["text"].strip()
    return json.dumps(data)


def _call_gemini_sdk(
    prompt_text: str,
    api_key: str,
    model: str,
) -> str:
    """Call Gemini via the optional `google-genai` SDK."""
    try:
        from google import genai  # type: ignore
        from google.genai import types  # type: ignore

        client = genai.Client(api_key=api_key)
        resp = client.models.generate_content(
            model=model,
            contents=prompt_text,
            config=types.GenerateContentConfig(
                system_instruction=_SKILL_WRITER_SYSTEM_INSTRUCTION,
                temperature=0.2,
                response_mime_type="application/json",
            ),
        )
        return str(resp.text or "").strip()
    except SkillError:
        raise
    except Exception as exc:
        raise SkillError(f"Gemini SDK request failed for model '{model}': {exc}") from exc


def _parse_skill_payload(raw_text: str, device_name: str) -> Dict[str, str]:
    """Extract structured skill fields from Gemini's JSON or markdown-fenced response."""
    cleaned = raw_text.strip()
    if "```json" in cleaned:
        cleaned = cleaned.split("```json", 1)[1].split("```", 1)[0].strip()
    elif "```" in cleaned:
        cleaned = cleaned.split("```", 1)[1].split("```", 1)[0].strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return {
                "description": str(
                    parsed.get("description")
                    or f"Local Gemma observation skill for {device_name}."
                ),
                "target_agent": str(parsed.get("target_agent") or "Security"),
                "gemma_prompt": str(
                    parsed.get("gemma_prompt")
                    or f"Inspect this {device_name} reading locally and summarize anything notable in one short sentence."
                ),
                "python_code": str(
                    parsed.get("python_code")
                    or f"# Adapter drafted for {device_name}\ndef read_device():\n    return {{}}\n"
                ),
            }
    except json.JSONDecodeError:
        pass

    return {
        "description": f"Drafted local Gemma skill for {device_name}.",
        "target_agent": "Security",
        "gemma_prompt": (
            f"Analyze the local {device_name} input and describe anything notable "
            "for the household in one concise sentence."
        ),
        "python_code": raw_text.strip() or f"# Drafted skill for {device_name}\n",
    }


def draft_skill_from_docs(
    device_name: str,
    docs_text: str,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    api_base: str = DEFAULT_GEMINI_API_BASE,
    registry: Optional[SkillRegistry] = None,
    prefer_rest: bool = False,
) -> SkillDraft:
    """Draft a new local Gemma skill from plain-text device documentation using Gemini.

    Sends ONLY `device_name` and `docs_text` (never images or camera footage).
    Returns a `SkillDraft` in `status="pending_review"` requiring explicit human
    review (`approve_skill`) before activation.
    """
    clean_name, clean_docs = _validate_docs_only(device_name, docs_text)

    if api_key is None and "GEMINI_API_KEY" not in os.environ:
        load_dotenv()

    resolved_key = (
        api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "")
    ).strip()
    if not resolved_key:
        raise SkillWriterConfigError(
            "GEMINI_API_KEY is not set. Set `export GEMINI_API_KEY='<your-key>'` "
            "to draft new device skills from documentation with Gemini, or use "
            "the pre-reviewed built-in `side_gate_camera` skill offline."
        )

    resolved_model = (
        model or os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
    ).strip()

    user_prompt = (
        f"Device name: {clean_name}\n\n"
        f"Device documentation (plain text only):\n{clean_docs}\n\n"
        "Draft a local Gembassy skill (JSON with description, target_agent, "
        "gemma_prompt, and python_code)."
    )

    use_custom_endpoint = api_base.rstrip("/") != DEFAULT_GEMINI_API_BASE.rstrip("/")
    if not prefer_rest and not use_custom_endpoint and has_python_module("google.genai"):
        raw_reply = _call_gemini_sdk(
            prompt_text=user_prompt,
            api_key=resolved_key,
            model=resolved_model,
        )
    else:
        raw_reply = _call_gemini_rest(
            prompt_text=user_prompt,
            api_key=resolved_key,
            model=resolved_model,
            api_base=api_base,
        )

    fields = _parse_skill_payload(raw_reply, clean_name)
    target_agent = _CANONICAL_AGENTS.get(fields["target_agent"].strip().lower(), "Security")

    draft = SkillDraft(
        skill_id=_slugify(clean_name),
        device_name=clean_name,
        description=fields["description"],
        target_agent=target_agent,
        gemma_prompt=fields["gemma_prompt"],
        python_code=fields["python_code"],
        model_used=resolved_model,
        status="pending_review",
        safety_notice=SAFETY_NOTICE,
        builtin=False,
    )
    active_registry = registry or get_skill_registry()
    return active_registry.register_draft(draft)
