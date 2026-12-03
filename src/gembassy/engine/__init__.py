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

"""Local LLM inference engine and cross-OS hardware discovery for Gembassy."""

from __future__ import annotations

from gembassy.engine.hardware import (
    SystemInfo,
    detect_ollama_status,
    detect_system_info,
    has_python_module,
)
from gembassy.engine.llm_runner import (
    DEFAULT_LITERT_FILE,
    DEFAULT_LITERT_REPO,
    DEFAULT_MLX_MODEL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OPENAI_MODEL,
    DEFAULT_TRANSFORMERS_MODEL,
    MOCK_MODEL_NAME,
    BackendUnavailableError,
    BaseLLMRunner,
    LLMBackendType,
    LLMConfig,
    LLMResponse,
    LiteRTRunner,
    MLXRunner,
    MockLLMRunner,
    OllamaRunner,
    OpenAICompatRunner,
    TransformersRunner,
    resolve_runner,
)

__all__ = [
    "BackendUnavailableError",
    "BaseLLMRunner",
    "DEFAULT_LITERT_FILE",
    "DEFAULT_LITERT_REPO",
    "DEFAULT_MLX_MODEL",
    "DEFAULT_OLLAMA_MODEL",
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
    "SystemInfo",
    "TransformersRunner",
    "detect_ollama_status",
    "detect_system_info",
    "has_python_module",
    "resolve_runner",
]
