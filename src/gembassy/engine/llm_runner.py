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

"""Cross-OS Local LLM Runner & Inference Abstraction for Gembassy.

Supports local Gemma 4 E4B execution across:
- Ollama (`OllamaRunner` via stdlib `urllib.request`)
- OpenAI-compatible local servers (`OpenAICompatRunner` for `llama-server`, LM Studio, vLLM)
- Google LiteRT-LM (`LiteRTRunner` via in-process `litert_lm.Engine`)
- Apple Silicon MLX (`MLXRunner` via `mlx-lm`)
- Hugging Face Transformers (`TransformersRunner` across CUDA, MPS, and CPU)
- Explicit dry-run simulation (`MockLLMRunner`, badged `is_simulated=True`)
"""

from __future__ import annotations

import os
import re
import shutil
from typing import Any, List, Optional

from gembassy.engine.base import (
    DEFAULT_LITERT_FILE,
    DEFAULT_LITERT_REPO,
    DEFAULT_MLX_MODEL,
    DEFAULT_OLLAMA_FALLBACK_MODEL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OPENAI_API_BASE,
    DEFAULT_OPENAI_MODEL,
    DEFAULT_TRANSFORMERS_MODEL,
    MOCK_MODEL_NAME,
    BackendUnavailableError,
    BaseLLMRunner,
    LLMBackendType,
    LLMConfig,
    LLMResponse,
)
from gembassy.engine.hardware import (
    detect_ollama_status,
    detect_system_info,
    has_python_module,
)
from gembassy.engine.litert_runner import (
    LiteRTRunner,
    _build_litert_subprocess_env,
    _litert_message_text,
)
from gembassy.engine.local_runners import (
    MLXRunner,
    OllamaRunner,
    OpenAICompatRunner,
    TransformersRunner,
)
from gembassy.engine.mock_runner import MockLLMRunner

_NON_CHAT_GEMMA_PREFIXES = (
    "embeddinggemma",
    "shieldgemma",
    "codegemma",
    "recurrentgemma",
    "paligemma",
    "txgemma",
    "translategemma",
    "datagemma",
)

# Matches Gemma 4 model tags such as `gemma4:e4b-it-qat` or `gemma-4-E4B-it-qat-q4_0-gguf`.
_GEMMA4_TAG_RE = re.compile(r"gemma-?4")


def _is_chat_gemma_model(model_tag: str) -> bool:
    """Return True for conversational Gemma models, excluding embedding/classifier variants."""
    base = model_tag.strip().lower().rsplit("/", 1)[-1]
    if base.startswith(_NON_CHAT_GEMMA_PREFIXES):
        return False
    if "embed" in base or "shield" in base:
        return False
    return "gemma" in base


def _pick_ollama_gemma_model(installed_models: List[str]) -> Optional[str]:
    """Select the best pulled conversational Gemma 4 model from Ollama `/api/tags`, if any."""
    if not installed_models:
        return None
    chat_models = [m for m in installed_models if _is_chat_gemma_model(m)]
    if not chat_models:
        return None
    lower_to_orig = {m.lower(): m for m in chat_models}
    for preferred in (
        DEFAULT_OLLAMA_MODEL,
        f"{DEFAULT_OLLAMA_MODEL}:latest",
        DEFAULT_OLLAMA_FALLBACK_MODEL,
        "gemma4:latest",
        "gemma4",
        "gemma4:e2b",
    ):
        if preferred in lower_to_orig:
            return lower_to_orig[preferred]
    for model in chat_models:
        if _GEMMA4_TAG_RE.search(model.lower().rsplit("/", 1)[-1]):
            return model
    return None


def _format_auto_unavailable_message(
    ollama_reachable: bool,
    ollama_models: List[str],
) -> str:
    info = detect_system_info(probe_ollama=False)
    lines = [
        f"No ready local Gemma 4 backend was detected on {info.os_display} ({info.arch}, {info.accelerator}).",
    ]
    if ollama_reachable:
        pulled = ", ".join(ollama_models) if ollama_models else "none"
        lines.append(
            f"Ollama is running at {info.ollama_host} (models: {pulled}), "
            f"but no conversational Gemma 4 model is pulled yet. Run:\n  ollama pull {DEFAULT_OLLAMA_MODEL}"
        )
    else:
        lines.append("Quickest ways to run Gemma 4 E4B locally:")
        for cmd in info.recommended_setup_commands()[:-1]:
            lines.append(f"  • {cmd}")

    lines.append(
        "\nTo preview Gembassy immediately in simulated dry-run mode (no model download), "
        "pass `--backend mock`."
    )
    return "\n".join(lines)


def _instantiate_backend(cfg: LLMConfig) -> BaseLLMRunner:
    """Instantiate a concrete non-auto `BaseLLMRunner` from `cfg`."""
    if cfg.backend == LLMBackendType.OLLAMA:
        return OllamaRunner(cfg)
    if cfg.backend == LLMBackendType.OPENAI:
        return OpenAICompatRunner(cfg)
    if cfg.backend == LLMBackendType.LITERT:
        return LiteRTRunner(cfg)
    if cfg.backend == LLMBackendType.MLX:
        return MLXRunner(cfg)
    if cfg.backend == LLMBackendType.TRANSFORMERS:
        return TransformersRunner(cfg)
    if cfg.backend == LLMBackendType.MOCK:
        return MockLLMRunner(cfg)
    raise BackendUnavailableError(f"Unsupported backend: {cfg.backend}")


def resolve_runner(
    backend: str = "auto",
    model_name: Optional[str] = None,
    api_base: Optional[str] = None,
    **kwargs: Any,
) -> BaseLLMRunner:
    """Resolve and instantiate the requested local LLM backend.

    When `backend == "auto"`, probes real local runtimes in priority order:
    1. Local Ollama daemon with a pulled conversational Gemma 4 model
    2. `GEMBASSY_API_BASE` (or explicit `api_base`) OpenAI-compatible server
    3. `litert-lm` in-process Python SDK (`litert_lm.Engine`)
    4. `mlx_lm` on macOS Apple Silicon (`arm64`)
    5. Hugging Face `transformers` + `torch`

    Raises `BackendUnavailableError` if no real backend is ready — never
    silently falls back to `MockLLMRunner` when `auto` is requested.
    """
    raw_backend = (backend or "auto").strip().lower()
    try:
        backend_enum = LLMBackendType(raw_backend)
    except ValueError as exc:
        valid = ", ".join(b.value for b in LLMBackendType)
        raise BackendUnavailableError(
            f"Unknown backend '{backend}'. Choose one of: {valid}"
        ) from exc

    ollama_host = str(
        kwargs.pop("ollama_host", None)
        or os.environ.get("OLLAMA_HOST")
        or "http://127.0.0.1:11434"
    )

    if backend_enum == LLMBackendType.MOCK:
        return MockLLMRunner(
            LLMConfig(
                backend=LLMBackendType.MOCK,
                model_name=MOCK_MODEL_NAME,
                **kwargs,
            )
        )

    if backend_enum == LLMBackendType.AUTO:
        ollama_ok, ollama_models = detect_ollama_status(ollama_host)
        if ollama_ok:
            if model_name and model_name in ollama_models:
                chosen: Optional[str] = model_name
            else:
                chosen = _pick_ollama_gemma_model(ollama_models)
            if chosen:
                return OllamaRunner(
                    LLMConfig(
                        backend=LLMBackendType.OLLAMA,
                        model_name=chosen,
                        ollama_host=ollama_host,
                        **kwargs,
                    )
                )

        env_api_base = api_base or os.environ.get("GEMBASSY_API_BASE", "").strip() or None
        if env_api_base:
            return OpenAICompatRunner(
                LLMConfig(
                    backend=LLMBackendType.OPENAI,
                    model_name=model_name or DEFAULT_OPENAI_MODEL,
                    api_base=env_api_base,
                    **kwargs,
                )
            )

        sys_info = detect_system_info(ollama_host=ollama_host, probe_ollama=False)

        if sys_info.litert_available or sys_info.extras.get("litert_lm"):
            return LiteRTRunner(
                LLMConfig(
                    backend=LLMBackendType.LITERT,
                    model_name=model_name or DEFAULT_LITERT_FILE,
                    **kwargs,
                )
            )

        is_apple_silicon = sys_info.os_name == "Darwin" and sys_info.arch.lower() in (
            "arm64",
            "aarch64",
        )
        if is_apple_silicon and sys_info.extras.get("mlx_lm"):
            return MLXRunner(
                LLMConfig(
                    backend=LLMBackendType.MLX,
                    model_name=model_name or DEFAULT_MLX_MODEL,
                    **kwargs,
                )
            )

        if sys_info.extras.get("transformers") and sys_info.extras.get("torch"):
            return TransformersRunner(
                LLMConfig(
                    backend=LLMBackendType.TRANSFORMERS,
                    model_name=model_name or DEFAULT_TRANSFORMERS_MODEL,
                    **kwargs,
                )
            )

        raise BackendUnavailableError(
            _format_auto_unavailable_message(ollama_ok, ollama_models)
        )

    default_models = {
        LLMBackendType.OLLAMA: DEFAULT_OLLAMA_MODEL,
        LLMBackendType.OPENAI: DEFAULT_OPENAI_MODEL,
        LLMBackendType.LITERT: DEFAULT_LITERT_FILE,
        LLMBackendType.MLX: DEFAULT_MLX_MODEL,
        LLMBackendType.TRANSFORMERS: DEFAULT_TRANSFORMERS_MODEL,
    }
    resolved_model = model_name
    if not resolved_model and backend_enum == LLMBackendType.OLLAMA:
        ollama_ok, ollama_models = detect_ollama_status(ollama_host)
        if ollama_ok:
            resolved_model = _pick_ollama_gemma_model(ollama_models)
    resolved_model = resolved_model or default_models.get(backend_enum, DEFAULT_TRANSFORMERS_MODEL)

    cfg = LLMConfig(
        backend=backend_enum,
        model_name=resolved_model,
        api_base=api_base,
        ollama_host=ollama_host,
        **kwargs,
    )
    return _instantiate_backend(cfg)


__all__ = [
    "BackendUnavailableError",
    "BaseLLMRunner",
    "DEFAULT_LITERT_FILE",
    "DEFAULT_LITERT_REPO",
    "DEFAULT_MLX_MODEL",
    "DEFAULT_OLLAMA_FALLBACK_MODEL",
    "DEFAULT_OLLAMA_MODEL",
    "DEFAULT_OPENAI_API_BASE",
    "DEFAULT_OPENAI_MODEL",
    "DEFAULT_TRANSFORMERS_MODEL",
    "LLMBackendType",
    "LLMConfig",
    "LLMResponse",
    "LiteRTRunner",
    "MLXRunner",
    "MOCK_MODEL_NAME",
    "MockLLMRunner",
    "OllamaRunner",
    "OpenAICompatRunner",
    "TransformersRunner",
    "_build_litert_subprocess_env",
    "_litert_message_text",
    "_pick_ollama_gemma_model",
    "has_python_module",
    "resolve_runner",
    "shutil",
]
