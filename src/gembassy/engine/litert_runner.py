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

"""Google LiteRT-LM in-process runner (`litert_lm.Engine`) for Gemma `.litertlm` bundles."""

from __future__ import annotations

import asyncio
import atexit
from collections.abc import Mapping, Sequence
import logging
import os
from pathlib import Path
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import weakref

from gembassy.engine.base import (
    DEFAULT_LITERT_FILE,
    DEFAULT_LITERT_REPO,
    BackendUnavailableError,
    BaseLLMRunner,
    LLMConfig,
    LLMResponse,
)
from gembassy.engine.hardware import detect_system_info, find_executable

logger = logging.getLogger("gembassy.engine.litert_runner")


def _build_litert_subprocess_env() -> Dict[str, str]:
    """Prepare environment variables for `litert-lm import`, populating TLS certs on macOS."""
    env = os.environ.copy()
    if not env.get("SSL_CERT_FILE"):
        try:
            import certifi  # type: ignore

            env["SSL_CERT_FILE"] = certifi.where()
        except ImportError:
            pass
    return env


def _litert_text_from_item(item: Any) -> str:
    """Return the text of one `litert_lm` content part (empty for non-text parts)."""
    if isinstance(item, str):
        return item
    if isinstance(item, Mapping):
        if item.get("type", "text") != "text":
            return ""
        return str(item.get("text") or "")
    return str(getattr(item, "text", "") or "")


def _litert_message_text(message: Any) -> str:
    """Extract the reply text from a `litert_lm` `Conversation.send_message` result."""
    if message is None:
        return ""
    if isinstance(message, str):
        return message.strip()

    contents = getattr(message, "contents", None)
    if contents is not None and not isinstance(contents, Sequence):
        contents = getattr(contents, "contents", None)
    if isinstance(contents, Sequence) and not isinstance(contents, (str, bytes)):
        joined = "".join(_litert_text_from_item(item) for item in contents).strip()
        if joined:
            return joined

    if isinstance(message, Mapping):
        raw = message.get("content")
        if isinstance(raw, str):
            return raw.strip()
        if isinstance(raw, Sequence) and not isinstance(raw, bytes):
            return "".join(_litert_text_from_item(item) for item in raw).strip()
    return ""


def _has_litert_sdk() -> bool:
    """Check whether the `litert_lm` Python SDK is importable."""
    from gembassy.engine import llm_runner

    return bool(llm_runner.has_python_module("litert_lm"))


class LiteRTRunner(BaseLLMRunner):
    """Runs Google's `.litertlm` Gemma bundles via in-process `litert_lm.Engine`."""

    backend_name = "litert"
    is_simulated = False

    def __init__(self, config: LLMConfig) -> None:
        super().__init__(config)
        self._bin = (
            os.environ.get("LITERT_LM_BIN", "").strip()
            or find_executable("litert-lm")
            or "litert-lm"
        )
        self._lock = threading.Lock()
        self._engine: Any = None
        self._engine_max_images: int = 0
        self._resolved_bundle_path: Optional[str] = None

        self_ref = weakref.ref(self)

        def _cleanup_on_exit() -> None:
            inst = self_ref()
            if inst is not None:
                inst.close()

        atexit.register(_cleanup_on_exit)

    @property
    def model_name(self) -> str:
        _, display_model = self._resolve_model_args()
        return display_model

    def close(self) -> None:
        """Close the in-process `litert_lm.Engine` instance."""
        with self._lock:
            engine = self._engine
            self._engine = None
            self._engine_max_images = 0
            if engine is not None:
                try:
                    if hasattr(engine, "close"):
                        engine.close()
                    elif hasattr(engine, "__exit__"):
                        engine.__exit__(None, None, None)
                except Exception:
                    pass

    def _resolve_hw_backend(self, cfg: Optional[LLMConfig] = None) -> str:
        effective = cfg or self.config
        if effective.litert_backend in ("gpu", "cpu"):
            return effective.litert_backend
        info = detect_system_info(probe_ollama=False)
        return "gpu" if info.accelerator != "CPU" else "cpu"

    def _resolve_model_args(self) -> Tuple[List[str], str]:
        """Return `(cli_model_args, display_model_name)`."""
        if self.config.model_path:
            return [self.config.model_path], Path(self.config.model_path).name

        name = (self.config.model_name or "").strip()
        has_sep = "/" in name or "\\" in name
        if name.endswith(".litertlm") and (has_sep or Path(name).exists()):
            return [name], Path(name).name

        if "/" in name and not name.startswith("google/"):
            repo = name
            bundle = "gemma-4-E2B-it.litertlm" if "e2b" in name.lower() else DEFAULT_LITERT_FILE
            return [f"--from-huggingface-repo={repo}", bundle], f"{repo}/{bundle}"

        bundle = name if name.endswith(".litertlm") else DEFAULT_LITERT_FILE
        repo = self.config.litert_repo or DEFAULT_LITERT_REPO
        return [f"--from-huggingface-repo={repo}", bundle], f"{repo}/{bundle}"

    def _resolve_or_import_local_bundle(self) -> str:
        """Locate the `.litertlm` bundle on disk, importing once from Hugging Face if needed."""
        if self._resolved_bundle_path and Path(self._resolved_bundle_path).exists():
            return self._resolved_bundle_path

        if self.config.model_path and Path(self.config.model_path).exists():
            self._resolved_bundle_path = str(Path(self.config.model_path).resolve())
            return self._resolved_bundle_path

        name = (self.config.model_name or "").strip()
        if name and Path(name).is_file():
            self._resolved_bundle_path = str(Path(name).resolve())
            return self._resolved_bundle_path

        is_e2b = "e2b" in name.lower()
        litert_home = Path.home() / ".litert-lm"
        models_dir = litert_home / "models"
        candidate_aliases = (
            ("gemma4-e2b", "gemma-4-e2b-it", "gemma-4-E2B-it")
            if is_e2b
            else ("gemma4-e4b", "gemma-4-e4b-it", "gemma-4-E4B-it")
        )
        if name and not name.endswith(".litertlm") and "/" not in name:
            candidate_aliases = (name, *candidate_aliases)

        for alias in candidate_aliases:
            candidate_file = models_dir / alias / "model.litertlm"
            if candidate_file.exists():
                self._resolved_bundle_path = str(candidate_file.resolve())
                return self._resolved_bundle_path

        bundle_name = "gemma-4-E2B-it.litertlm" if is_e2b else DEFAULT_LITERT_FILE
        hf_hub = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))) / "hub"
        for cache_root in (litert_home / "cache", hf_hub):
            if cache_root.exists():
                for cached in cache_root.rglob(bundle_name):
                    if cached.is_file():
                        self._resolved_bundle_path = str(cached.resolve())
                        return self._resolved_bundle_path

        model_args, _ = self._resolve_model_args()
        target_alias = "gemma4-e2b" if is_e2b else "gemma4-e4b"
        import_cmd = [self._bin, "import", *model_args, target_alias]
        logger.info("Importing LiteRT-LM bundle via: %s", " ".join(import_cmd))
        try:
            proc = subprocess.run(
                import_cmd,
                capture_output=True,
                text=True,
                env=_build_litert_subprocess_env(),
                timeout=max(self.config.timeout_sec, 600.0),
                check=False,
            )
        except FileNotFoundError as exc:
            raise BackendUnavailableError(
                'litert-lm CLI was not found on PATH. Install via: pip install -e ".[litert]"'
            ) from exc

        imported_file = models_dir / target_alias / "model.litertlm"
        if proc.returncode != 0 or not imported_file.exists():
            stderr = (proc.stderr or proc.stdout or "").strip()
            raise BackendUnavailableError(
                f"Failed to import LiteRT-LM bundle ({proc.returncode}): {stderr}"
            )
        self._resolved_bundle_path = str(imported_file.resolve())
        return self._resolved_bundle_path

    def _warm_engine_instance(self, engine: Any) -> None:
        """Warm `prefill_128` and `prefill_1024` accelerator pipelines once on engine load."""
        from litert_lm import SamplerConfig, ThinkingConfig  # type: ignore

        thinking = ThinkingConfig(enable_thinking=False, thinking_token_budget=0)
        sampler = SamplerConfig(temperature=0.0, top_k=1)
        for warm_prompt in ("ok", " ".join(["ok"] * 180)):
            try:
                with engine.create_conversation(
                    system_message="Reply PASS.",
                    thinking_config=thinking,
                    sampler_config=sampler,
                    max_output_tokens=2,
                ) as conv:
                    conv.send_message(warm_prompt)
            except Exception as exc:
                logger.debug("LiteRT-LM pipeline warmup skipped: %s", exc)
                break

    def _get_engine(self, require_vision: bool = False, max_images: int = 8) -> Any:
        """Return a single unified warm `litert_lm.Engine` handling both text and vision turns."""
        from litert_lm import Backend, Engine, LogSeverity, set_min_log_severity  # type: ignore

        target_images = max(8, int(max_images))
        if self._engine is not None:
            if not require_vision or self._engine_max_images >= int(max_images):
                return self._engine
            try:
                if hasattr(self._engine, "close"):
                    self._engine.close()
                elif hasattr(self._engine, "__exit__"):
                    self._engine.__exit__(None, None, None)
            except Exception:
                pass
            self._engine = None
            self._engine_max_images = 0

        set_min_log_severity(LogSeverity.ERROR)
        hw_backend = self._resolve_hw_backend()
        backend_obj = Backend.GPU() if hw_backend == "gpu" else Backend.CPU()
        bundle_path = self._resolve_or_import_local_bundle()
        cache_dir = Path.home() / ".litert-lm" / "cache"
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_dir_str: Optional[str] = str(cache_dir)
        except OSError:
            cache_dir_str = None

        try:
            self._engine = Engine(
                bundle_path,
                backend=backend_obj,
                vision_backend=backend_obj,
                max_num_images=target_images,
                cache_dir=cache_dir_str,
                enable_benchmark=True,
            )
            self._engine_max_images = target_images
        except Exception:
            try:
                self._engine = Engine(
                    bundle_path,
                    backend=backend_obj,
                    vision_backend=Backend.CPU(),
                    max_num_images=target_images,
                    cache_dir=cache_dir_str,
                    enable_benchmark=True,
                )
                self._engine_max_images = target_images
            except Exception:
                if require_vision:
                    raise
                self._engine = Engine(
                    bundle_path,
                    backend=backend_obj,
                    cache_dir=cache_dir_str,
                    enable_benchmark=True,
                )
                self._engine_max_images = 0

        self._warm_engine_instance(self._engine)
        return self._engine

    def warmup(self) -> float:
        """Pre-load the `.litertlm` bundle and compile accelerator shaders ahead of turns."""
        if not _has_litert_sdk():
            return 0.0
        started = time.perf_counter()
        try:
            with self._lock:
                self._get_engine(require_vision=False)
        except Exception as exc:
            logger.debug("LiteRT-LM warmup skipped: %s", exc)
        return time.perf_counter() - started

    async def generate_async(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        images: Optional[List[bytes]] = None,
        config_override: Optional[LLMConfig] = None,
    ) -> LLMResponse:
        cfg = self._effective_config(config_override)
        return await asyncio.to_thread(self._generate_sync, prompt, system_prompt, images, cfg)

    def _generate_sync(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        images: Optional[List[bytes]] = None,
        config_override: Optional[LLMConfig] = None,
    ) -> LLMResponse:
        if not _has_litert_sdk():
            raise BackendUnavailableError(
                'litert-lm Python SDK is not installed in this environment. '
                'Install via: pip install -e ".[litert]"'
            )
        cfg = self._effective_config(config_override)
        return self._generate_engine_sync(prompt, system_prompt, images, cfg)

    def _generate_engine_sync(
        self,
        prompt: str,
        system_prompt: Optional[str],
        images: Optional[List[bytes]],
        cfg: LLMConfig,
    ) -> LLMResponse:
        from litert_lm import Content, Contents, SamplerConfig, ThinkingConfig  # type: ignore

        _, display_model = self._resolve_model_args()
        temp = max(0.0, float(cfg.temperature))
        if temp <= 0.0:
            sampler = SamplerConfig(temperature=0.0, top_k=1)
        else:
            sampler = SamplerConfig(
                temperature=temp,
                top_k=max(int(cfg.top_k or 40), 1),
                top_p=float(cfg.top_p),
            )
        thinking = ThinkingConfig(enable_thinking=False, thinking_token_budget=0)

        with self._lock:
            engine = self._get_engine(
                require_vision=bool(images),
                max_images=len(images) if images else 8,
            )
            payload: Any
            if images:
                payload = Contents(
                    [*(Content.ImageBytes(raw) for raw in images), Content.Text(prompt)]
                )
            else:
                payload = prompt

            started = time.perf_counter()
            with engine.create_conversation(
                system_message=system_prompt or None,
                thinking_config=thinking,
                sampler_config=sampler,
                max_output_tokens=int(cfg.max_tokens),
            ) as conv:
                msg = conv.send_message(payload)
                wall_time = time.perf_counter() - started
                bench = conv.get_benchmark_info() if hasattr(conv, "get_benchmark_info") else None

        content = _litert_message_text(msg)
        if not content:
            logger.warning(
                "litert_lm returned a reply with no text content (type=%s).",
                type(msg).__name__,
            )

        if bench is not None:
            prompt_tokens = int(
                getattr(bench, "last_prefill_token_count", 0) or len(prompt.split())
            )
            completion_tokens = int(
                getattr(bench, "last_decode_token_count", 0)
                or (max(len(content.split()), 1) if content else 0)
            )
            ttft_sec = float(getattr(bench, "time_to_first_token_in_second", 0.0) or 0.0)
            tok_sec = float(getattr(bench, "last_decode_tokens_per_second", 0.0) or 0.0)
            if tok_sec <= 0.0 and completion_tokens > 0:
                tok_sec = completion_tokens / max(wall_time, 1e-6)
            if ttft_sec <= 0.0:
                ttft_sec = min(wall_time * 0.25, 0.2)
        else:
            prompt_tokens = len(prompt.split()) + len((system_prompt or "").split())
            completion_tokens = max(len(content.split()), 1) if content else 0
            ttft_sec = min(wall_time * 0.25, 0.2)
            tok_sec = completion_tokens / max(wall_time, 1e-6) if completion_tokens > 0 else 0.0

        return LLMResponse(
            content=content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            time_to_first_token_sec=ttft_sec,
            total_generation_time_sec=wall_time,
            tokens_per_second=tok_sec,
            model_name=display_model,
            backend_name=self.backend_name,
            is_simulated=False,
        )


__all__ = [
    "DEFAULT_LITERT_FILE",
    "DEFAULT_LITERT_REPO",
    "LiteRTRunner",
    "_build_litert_subprocess_env",
    "_litert_message_text",
]
