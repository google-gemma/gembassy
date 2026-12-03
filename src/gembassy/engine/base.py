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

"""Foundational types, configuration dataclasses, and abstract runner interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from enum import Enum
import os
from typing import Any, Dict, List, Optional

DEFAULT_OLLAMA_MODEL = "gemma4:e4b-it-qat"
DEFAULT_OLLAMA_FALLBACK_MODEL = "gemma4:e4b"
DEFAULT_TRANSFORMERS_MODEL = "google/gemma-4-E4B-it"
DEFAULT_MLX_MODEL = "mlx-community/gemma-4-E4B-it-qat-4bit"
DEFAULT_OPENAI_MODEL = "gemma-4-e4b-it"
DEFAULT_OPENAI_API_BASE = "http://127.0.0.1:8080/v1"
DEFAULT_LITERT_REPO = "litert-community/gemma-4-E4B-it-litert-lm"
DEFAULT_LITERT_FILE = "gemma-4-E4B-it.litertlm"
MOCK_MODEL_NAME = "mock-gemma-4-e4b (simulated)"


class BackendUnavailableError(RuntimeError):
    """Raised when a requested local LLM backend is not installed or running."""


class LLMBackendType(str, Enum):
    """Supported local LLM inference backends."""

    AUTO = "auto"
    OLLAMA = "ollama"
    LITERT = "litert"
    OPENAI = "openai"
    MLX = "mlx"
    TRANSFORMERS = "transformers"
    MOCK = "mock"


@dataclass
class LLMConfig:
    """Configuration parameters for a local Gemma model runner."""

    backend: LLMBackendType = LLMBackendType.AUTO
    model_name: str = DEFAULT_TRANSFORMERS_MODEL
    model_path: Optional[str] = None
    api_base: Optional[str] = None
    api_key: Optional[str] = None
    ollama_host: str = field(
        default_factory=lambda: os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
    )
    litert_repo: str = DEFAULT_LITERT_REPO
    litert_backend: Optional[str] = None
    quantization: Optional[str] = None
    context_size: int = 8192
    n_gpu_layers: int = -1
    temperature: float = 0.0
    max_tokens: int = 60
    top_p: float = 0.9
    top_k: int = 0
    repetition_penalty: float = 1.0
    timeout_sec: float = 120.0

    def __post_init__(self) -> None:
        if isinstance(self.backend, str) and not isinstance(self.backend, LLMBackendType):
            self.backend = LLMBackendType(self.backend.strip().lower())


@dataclass
class LLMResponse:
    """Standardized response container with token throughput and simulation metadata."""

    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    time_to_first_token_sec: float = 0.0
    total_generation_time_sec: float = 0.0
    tokens_per_second: float = 0.0
    model_name: str = ""
    backend_name: str = ""
    is_simulated: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """Return dictionary representation of this LLM response."""
        return asdict(self)


class BaseLLMRunner(ABC):
    """Abstract interface for local Gemma model runners."""

    backend_name: str = "unknown"
    is_simulated: bool = False

    def __init__(self, config: LLMConfig) -> None:
        self.config = config

    @property
    def model_name(self) -> str:
        return self.config.model_name

    def _effective_config(self, config_override: Optional[LLMConfig] = None) -> LLMConfig:
        """Return `config_override` if provided, otherwise `self.config`."""
        return config_override if config_override is not None else self.config

    @abstractmethod
    async def generate_async(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        images: Optional[List[bytes]] = None,
        config_override: Optional[LLMConfig] = None,
    ) -> LLMResponse:
        """Asynchronously generate a completion (optionally with multimodal image bytes)."""

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        images: Optional[List[bytes]] = None,
        config_override: Optional[LLMConfig] = None,
    ) -> LLMResponse:
        """Synchronous wrapper around `generate_async`."""
        cfg = self._effective_config(config_override)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(
                    asyncio.run,
                    self.generate_async(
                        prompt,
                        system_prompt=system_prompt,
                        images=images,
                        config_override=cfg,
                    ),
                )
                return future.result()
        return asyncio.run(
            self.generate_async(
                prompt,
                system_prompt=system_prompt,
                images=images,
                config_override=cfg,
            )
        )

    def warmup(self) -> float:
        """Pre-compile kernels or warm model caches; returns elapsed seconds."""
        return 0.0

    def close(self) -> None:
        """Release any held native engines or background resources."""

    def __enter__(self) -> BaseLLMRunner:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
