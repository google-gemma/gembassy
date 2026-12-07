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

"""Local LLM runners for Ollama, OpenAI-compatible servers, MLX, and Transformers."""

from __future__ import annotations

import asyncio
import base64
from dataclasses import replace
import inspect
import io
import ipaddress
import json
import logging
import os
import ssl
import sys
import threading
import time
from typing import Any, Dict, List, Optional
import urllib.error
import urllib.parse
import urllib.request

from gembassy.config import create_verified_ssl_context
from gembassy.engine.base import (
    DEFAULT_MLX_MODEL,
    DEFAULT_OLLAMA_FALLBACK_MODEL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OPENAI_API_BASE,
    DEFAULT_OPENAI_MODEL,
    DEFAULT_TRANSFORMERS_MODEL,
    BackendUnavailableError,
    BaseLLMRunner,
    LLMConfig,
    LLMResponse,
)
from gembassy.engine.hardware import LLAMA_SERVER_COMMAND

logger = logging.getLogger("gembassy.engine.local_runners")


def _guess_image_mime(raw: bytes) -> str:
    """Detect image MIME type from header bytes for data URI formatting."""
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw.startswith(b"RIFF") and b"WEBP" in raw[:16]:
        return "image/webp"
    if raw.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    return "image/jpeg"


def _is_local_or_lan_url(url: str) -> bool:
    """Return True for loopback, RFC1918 private LAN, link-local, or `.local` hosts."""
    hostname = (urllib.parse.urlparse(url).hostname or "").strip().lower()
    if not hostname:
        return False
    if hostname in ("127.0.0.1", "localhost", "::1") or hostname.endswith(".local"):
        return True
    try:
        addr = ipaddress.ip_address(hostname)
        return bool(addr.is_loopback or addr.is_private or addr.is_link_local)
    except ValueError:
        return False


def _open_request(
    req: urllib.request.Request,
    ssl_ctx: Optional[ssl.SSLContext],
    timeout: float,
    force_direct: bool = False,
):
    """Open `req`, bypassing ambient `HTTP_PROXY`/`HTTPS_PROXY` for local/LAN hosts."""
    if force_direct or _is_local_or_lan_url(req.full_url):
        handlers: List[urllib.request.BaseHandler] = [urllib.request.ProxyHandler({})]
        if ssl_ctx is not None:
            handlers.append(urllib.request.HTTPSHandler(context=ssl_ctx))
        return urllib.request.build_opener(*handlers).open(req, timeout=timeout)
    return urllib.request.urlopen(req, context=ssl_ctx, timeout=timeout)


def _build_openai_completions_url(api_base: str) -> str:
    base = api_base.strip().rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    parsed = urllib.parse.urlparse(base)
    if parsed.path in ("", "/"):
        return f"{base}/v1/chat/completions"
    return f"{base}/chat/completions"


def _build_openai_messages(
    prompt: str,
    system_prompt: Optional[str],
    images: Optional[List[bytes]],
) -> List[Dict[str, Any]]:
    messages: List[Dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    if images:
        parts: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
        for raw_img in images:
            mime = _guess_image_mime(raw_img)
            b64 = base64.b64encode(raw_img).decode("ascii")
            parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
        messages.append({"role": "user", "content": parts})
    else:
        messages.append({"role": "user", "content": prompt})
    return messages


def _read_http_error_detail(exc: urllib.error.HTTPError) -> str:
    try:
        return exc.read().decode("utf-8", errors="ignore")
    except Exception:
        return ""


class OllamaRunner(BaseLLMRunner):
    """Connects to a local Ollama daemon (`/api/chat`) using Python stdlib."""

    backend_name = "ollama"
    is_simulated = False

    def __init__(self, config: LLMConfig) -> None:
        super().__init__(config)
        self._think_lock = threading.Lock()
        self._think_unsupported: set[tuple[str, str]] = set()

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
        cfg = self._effective_config(config_override)
        host = (cfg.ollama_host or "http://127.0.0.1:11434").rstrip("/")
        url = f"{host}/api/chat"

        messages: List[Dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        user_msg: Dict[str, Any] = {"role": "user", "content": prompt}
        if images:
            user_msg["images"] = [base64.b64encode(img).decode("ascii") for img in images]
        messages.append(user_msg)

        options: Dict[str, Any] = {"temperature": cfg.temperature, "num_predict": cfg.max_tokens}
        if cfg.top_k and cfg.top_k > 0:
            options["top_k"] = cfg.top_k
        if cfg.repetition_penalty and cfg.repetition_penalty != 1.0:
            options["repeat_penalty"] = cfg.repetition_penalty

        think_key = (host, cfg.model_name)
        with self._think_lock:
            send_think = think_key not in self._think_unsupported

        payload: Dict[str, Any] = {
            "model": cfg.model_name,
            "messages": messages,
            "stream": False,
            "options": options,
        }
        if send_think:
            # Match LiteRTRunner (ThinkingConfig enable_thinking=False) so thinking tokens do
            # not exhaust the short 60-token council budget on Gemma 4.
            payload["think"] = False

        ssl_ctx = create_verified_ssl_context() if url.startswith("https://") else None

        def _send(body: Dict[str, Any]) -> tuple[Dict[str, Any], float]:
            req = urllib.request.Request(
                url,
                data=json.dumps(body).encode("utf-8"),
                method="POST",
                headers={"Content-Type": "application/json"},
            )
            t0 = time.perf_counter()
            with _open_request(
                req, ssl_ctx=ssl_ctx, timeout=cfg.timeout_sec, force_direct=True
            ) as resp:
                return json.loads(resp.read().decode("utf-8")), time.perf_counter() - t0

        try:
            data, wall_time = _send(payload)
        except urllib.error.HTTPError as exc:
            detail = _read_http_error_detail(exc)
            if exc.code == 400 and "think" in payload:
                retry_payload = dict(payload)
                retry_payload.pop("think", None)
                try:
                    data, wall_time = _send(retry_payload)
                except urllib.error.HTTPError as retry_exc:
                    retry_detail = _read_http_error_detail(retry_exc)
                    raise BackendUnavailableError(
                        f"Ollama HTTP {retry_exc.code} at {url}: "
                        f"{retry_detail or retry_exc.reason}"
                    ) from retry_exc
                except urllib.error.URLError as retry_url_exc:
                    raise BackendUnavailableError(
                        f"Could not connect to Ollama at {host} ({retry_url_exc.reason}). "
                        f"Start Ollama (`ollama serve`) and run `ollama pull {DEFAULT_OLLAMA_MODEL}`."
                    ) from retry_url_exc
                with self._think_lock:
                    self._think_unsupported.add(think_key)
            else:
                if exc.code == 404:
                    raise BackendUnavailableError(
                        f"Ollama model '{cfg.model_name}' is not pulled yet ({detail}). "
                        f"Run: ollama pull {cfg.model_name}"
                    ) from exc
                raise BackendUnavailableError(
                    f"Ollama HTTP {exc.code} at {url}: {detail or exc.reason}"
                ) from exc
        except urllib.error.URLError as exc:
            raise BackendUnavailableError(
                f"Could not connect to Ollama at {host} ({exc.reason}). "
                f"Start Ollama (`ollama serve`) and run `ollama pull {DEFAULT_OLLAMA_MODEL}`."
            ) from exc
        content = str(data.get("message", {}).get("content", ""))
        prompt_tokens = int(data.get("prompt_eval_count") or len(prompt.split()))
        completion_tokens = int(data.get("eval_count") or len(content.split()))

        eval_duration_ns = int(data.get("eval_duration") or 0)
        prompt_eval_duration_ns = int(data.get("prompt_eval_duration") or 0)
        decode_sec = (eval_duration_ns / 1e9) if eval_duration_ns > 0 else max(wall_time, 1e-6)
        tok_sec = completion_tokens / max(decode_sec, 1e-6) if completion_tokens > 0 else 0.0
        ttft_sec = (
            (prompt_eval_duration_ns / 1e9)
            if prompt_eval_duration_ns > 0
            else min(wall_time * 0.25, 0.05)
        )

        return LLMResponse(
            content=content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            time_to_first_token_sec=ttft_sec,
            total_generation_time_sec=wall_time,
            tokens_per_second=tok_sec,
            model_name=str(data.get("model") or cfg.model_name),
            backend_name=self.backend_name,
            is_simulated=False,
        )


class OpenAICompatRunner(BaseLLMRunner):
    """Connects to any OpenAI-compatible `/v1/chat/completions` local endpoint."""

    backend_name = "openai"
    is_simulated = False

    def __init__(self, config: LLMConfig) -> None:
        super().__init__(config)
        self.api_base = (
            config.api_base
            or os.environ.get("GEMBASSY_API_BASE")
            or DEFAULT_OPENAI_API_BASE
        )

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
        cfg = self._effective_config(config_override)
        url = _build_openai_completions_url(self.api_base)
        payload: Dict[str, Any] = {
            "model": cfg.model_name,
            "messages": _build_openai_messages(prompt, system_prompt, images),
            "temperature": cfg.temperature,
            "max_tokens": cfg.max_tokens,
            "stream": False,
        }

        headers = {"Content-Type": "application/json"}
        api_key = cfg.api_key or os.environ.get("GEMBASSY_API_KEY")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers=headers,
        )
        ssl_ctx = create_verified_ssl_context() if url.startswith("https://") else None

        started = time.perf_counter()
        try:
            with _open_request(req, ssl_ctx=ssl_ctx, timeout=cfg.timeout_sec, force_direct=False) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = _read_http_error_detail(exc)
            raise BackendUnavailableError(
                f"OpenAI-compatible server returned HTTP {exc.code} at {url}: {detail or exc.reason}"
            ) from exc
        except urllib.error.URLError as exc:
            raise BackendUnavailableError(
                f"Could not connect to OpenAI-compatible server at {url} ({exc.reason}). "
                f"Start llama-server (`{LLAMA_SERVER_COMMAND}`) or set GEMBASSY_API_BASE."
            ) from exc

        wall_time = time.perf_counter() - started
        choices = data.get("choices") or []
        content = ""
        if choices and isinstance(choices[0], dict):
            content = str((choices[0].get("message") or {}).get("content") or "")

        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or len(prompt.split()))
        completion_tokens = int(usage.get("completion_tokens") or len(content.split()))

        timings = data.get("timings") or {}
        if timings.get("predicted_per_second"):
            tok_sec = float(timings["predicted_per_second"])
        else:
            tok_sec = completion_tokens / max(wall_time, 1e-6) if completion_tokens > 0 else 0.0
        ttft_sec = (
            float(timings["prompt_ms"]) / 1000.0
            if timings.get("prompt_ms")
            else min(wall_time * 0.25, 0.05)
        )

        return LLMResponse(
            content=content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            time_to_first_token_sec=ttft_sec,
            total_generation_time_sec=wall_time,
            tokens_per_second=tok_sec,
            model_name=str(data.get("model") or cfg.model_name),
            backend_name=self.backend_name,
            is_simulated=False,
        )


class MLXRunner(BaseLLMRunner):
    """Native Apple Silicon MLX runner using `mlx-lm`."""

    backend_name = "mlx"
    is_simulated = False

    def __init__(self, config: LLMConfig) -> None:
        super().__init__(config)
        if sys.platform != "darwin":
            raise BackendUnavailableError(
                "The MLX backend requires macOS on Apple Silicon (sys.platform == 'darwin'). "
                "On Linux or Windows, use `--backend ollama`, `--backend litert`, or `--backend openai`."
            )
        self._lock = threading.Lock()
        self._model: Any = None
        self._tokenizer: Any = None
        self._model_id = config.model_path or config.model_name or DEFAULT_MLX_MODEL
        self._load_model()

    def _load_model(self) -> None:
        try:
            from mlx_lm import load  # type: ignore
        except ImportError as exc:
            raise BackendUnavailableError(
                "mlx-lm is not installed. Install via: pip install -e '.[mlx]'"
            ) from exc
        logger.info("Loading MLX model on Apple Silicon: %s", self._model_id)
        self._model, self._tokenizer = load(self._model_id)

    async def generate_async(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        images: Optional[List[bytes]] = None,
        config_override: Optional[LLMConfig] = None,
    ) -> LLMResponse:
        if images:
            raise BackendUnavailableError(
                "mlx-lm supports text generation only. For local multimodal camera frames on macOS, "
                "use `--backend ollama` (`gemma4:e4b-it-qat`), `--backend litert`, `--backend transformers`, "
                "or run `mlx_vlm.server` with `--backend openai`."
            )
        cfg = self._effective_config(config_override)
        return await asyncio.to_thread(self._generate_sync, prompt, system_prompt, cfg)

    def _generate_sync(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        config_override: Optional[LLMConfig] = None,
    ) -> LLMResponse:
        from mlx_lm import generate  # type: ignore

        cfg = self._effective_config(config_override)
        if self._model is None or self._tokenizer is None:
            raise BackendUnavailableError("MLX model is not loaded.")

        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        with self._lock:
            if hasattr(self._tokenizer, "apply_chat_template") and getattr(self._tokenizer, "chat_template", None):
                formatted_prompt = self._tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            else:
                formatted_prompt = f"{system_prompt or ''}\n\n{prompt}".strip()

            gen_kwargs: Dict[str, Any] = {
                "prompt": formatted_prompt,
                "max_tokens": cfg.max_tokens,
                "verbose": False,
            }
            sig = inspect.signature(generate)
            if "sampler" in sig.parameters:
                try:
                    from mlx_lm.sample_utils import make_sampler  # type: ignore

                    gen_kwargs["sampler"] = make_sampler(temp=cfg.temperature)
                except ImportError:
                    pass
            elif "temp" in sig.parameters:
                gen_kwargs["temp"] = cfg.temperature

            started = time.perf_counter()
            raw_output = str(generate(self._model, self._tokenizer, **gen_kwargs))
            wall_time = time.perf_counter() - started

            has_encode = hasattr(self._tokenizer, "encode")
            prompt_tokens = (
                len(self._tokenizer.encode(formatted_prompt))
                if has_encode
                else len(formatted_prompt.split())
            )
            completion_tokens = (
                len(self._tokenizer.encode(raw_output)) if has_encode else len(raw_output.split())
            )

        tok_sec = completion_tokens / max(wall_time, 1e-6) if completion_tokens > 0 else 0.0
        return LLMResponse(
            content=raw_output,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            time_to_first_token_sec=min(wall_time * 0.2, 0.08),
            total_generation_time_sec=wall_time,
            tokens_per_second=tok_sec,
            model_name=self._model_id,
            backend_name=self.backend_name,
            is_simulated=False,
        )


class TransformersRunner(BaseLLMRunner):
    """Cross-OS Hugging Face `transformers` runner for `google/gemma-4-E4B-it`."""

    backend_name = "transformers"
    is_simulated = False

    def __init__(self, config: LLMConfig) -> None:
        super().__init__(config)
        self._lock = threading.Lock()
        self._model: Any = None
        self._processor: Any = None
        self._device = "cpu"
        self._model_id = config.model_path or config.model_name or DEFAULT_TRANSFORMERS_MODEL
        self._load_model()

    def _load_model(self) -> None:
        try:
            import torch  # type: ignore
            import transformers  # type: ignore
            from transformers import AutoProcessor  # type: ignore
        except ImportError as exc:
            raise BackendUnavailableError(
                "PyTorch and Hugging Face transformers>=5.0.0 are not installed. "
                "Install via: pip install -e '.[transformers]'"
            ) from exc

        if torch.cuda.is_available():
            self._device = "cuda"
            is_bf16 = hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported()
            dtype = torch.bfloat16 if is_bf16 else torch.float16
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self._device = "mps"
            dtype = torch.bfloat16
        else:
            self._device = "cpu"
            dtype = torch.float32

        load_kwargs: Dict[str, Any] = {"dtype": dtype}
        if self.config.quantization == "4bit" and self._device == "cuda":
            try:
                from transformers import BitsAndBytesConfig  # type: ignore

                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=dtype,
                )
            except ImportError as exc:
                raise BackendUnavailableError(
                    "4-bit CUDA quantization requires `bitsandbytes`: pip install bitsandbytes"
                ) from exc

        loader_cls = None
        for cls_name in (
            "AutoModelForMultimodalLM",
            "AutoModelForImageTextToText",
            "AutoModelForPreTraining",
            "AutoModelForCausalLM",
        ):
            loader_cls = getattr(transformers, cls_name, None)
            if loader_cls is not None:
                break
        if loader_cls is None:
            raise BackendUnavailableError(
                "Unsupported `transformers` version; upgrade to `transformers>=5.0.0` for Gemma 4."
            )

        logger.info("Loading %s on %s (%s)", self._model_id, self._device, dtype)
        try:
            self._processor = AutoProcessor.from_pretrained(self._model_id)
            model = loader_cls.from_pretrained(self._model_id, **load_kwargs)
            if "quantization_config" not in load_kwargs:
                model = model.to(self._device)
            model.eval()
            self._model = model
        except Exception as exc:
            err_lower = str(exc).lower()
            if any(tok in err_lower for tok in ("401", "403", "gated", "restricted", "cannot access")):
                raise BackendUnavailableError(
                    f"Access to gated Hugging Face repository '{self.config.model_name}' was denied. "
                    "Accept the Gemma 4 Apache 2.0 license on Hugging Face "
                    "(https://huggingface.co/google/gemma-4-E4B-it) and authenticate with: `hf auth login`."
                ) from exc
            raise

    def warmup(self) -> float:
        """Compile accelerator kernels once ahead of live demo turns."""
        started = time.perf_counter()
        try:
            warm_cfg = replace(self.config, max_tokens=8, temperature=0.0)
            self._generate_sync(
                prompt="Say ok.",
                system_prompt="Reply with one word.",
                config_override=warm_cfg,
            )
        except Exception as exc:
            logger.debug("Transformers warmup skipped: %s", exc)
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
        import torch  # type: ignore

        cfg = self._effective_config(config_override)
        if self._model is None or self._processor is None:
            raise BackendUnavailableError("Transformers model is not loaded.")

        pil_images = None
        if images:
            try:
                from PIL import Image  # type: ignore
            except ImportError as exc:
                raise BackendUnavailableError(
                    "Pillow is required for multimodal image inputs: pip install pillow>=10.0.0"
                ) from exc
            pil_images = [Image.open(io.BytesIO(raw)).convert("RGB") for raw in images]

        messages: List[Dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": [{"type": "text", "text": system_prompt}]})
        user_content: List[Dict[str, Any]] = []
        if pil_images:
            user_content.extend({"type": "image"} for _ in pil_images)
        user_content.append({"type": "text", "text": prompt})
        messages.append({"role": "user", "content": user_content})

        do_sample = cfg.temperature > 0.0
        gen_kwargs: Dict[str, Any] = {"max_new_tokens": cfg.max_tokens, "do_sample": do_sample}
        if do_sample:
            gen_kwargs["temperature"] = cfg.temperature
            gen_kwargs["top_p"] = cfg.top_p
            if cfg.top_k > 0:
                gen_kwargs["top_k"] = cfg.top_k
        if cfg.repetition_penalty and cfg.repetition_penalty > 1.0:
            gen_kwargs["repetition_penalty"] = cfg.repetition_penalty

        with self._lock:
            prompt_text = self._processor.apply_chat_template(messages, add_generation_prompt=True)
            proc_kwargs: Dict[str, Any] = {"text": prompt_text, "return_tensors": "pt"}
            if pil_images:
                proc_kwargs["images"] = pil_images

            inputs = self._processor(**proc_kwargs).to(self._model.device)
            prompt_len = int(inputs.input_ids.shape[1])

            started = time.perf_counter()
            with torch.no_grad():
                outputs = self._model.generate(**inputs, **gen_kwargs)
            wall_time = time.perf_counter() - started

            new_tokens = outputs[0][prompt_len:]
            completion_tokens = int(len(new_tokens))
            raw_output = str(self._processor.decode(new_tokens, skip_special_tokens=True))

        tok_sec = completion_tokens / max(wall_time, 1e-6) if completion_tokens > 0 else 0.0
        return LLMResponse(
            content=raw_output,
            prompt_tokens=prompt_len,
            completion_tokens=completion_tokens,
            time_to_first_token_sec=min(wall_time * 0.2, 0.06),
            total_generation_time_sec=wall_time,
            tokens_per_second=tok_sec,
            model_name=self._model_id,
            backend_name=self.backend_name,
            is_simulated=False,
        )


__all__ = [
    "DEFAULT_MLX_MODEL",
    "DEFAULT_OLLAMA_FALLBACK_MODEL",
    "DEFAULT_OLLAMA_MODEL",
    "DEFAULT_OPENAI_API_BASE",
    "DEFAULT_OPENAI_MODEL",
    "DEFAULT_TRANSFORMERS_MODEL",
    "MLXRunner",
    "OllamaRunner",
    "OpenAICompatRunner",
    "TransformersRunner",
    "_open_request",
]
