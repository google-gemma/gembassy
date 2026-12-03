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

"""Cross-OS hardware, accelerator, and local runtime inspection for Gembassy."""

from __future__ import annotations

import ctypes
from dataclasses import asdict, dataclass, field
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple
import urllib.parse
import urllib.request

from gembassy.integrations.hue import get_hue_bridge

# Google's official Gemma 4 E4B QAT Q4_0 GGUF (`gemma-4-E4B_q4_0-it.gguf` plus
# the `gemma-4-E4B-it-mmproj.gguf` vision projector) on Hugging Face.
LLAMA_SERVER_COMMAND = "llama-server -hf google/gemma-4-E4B-it-qat-q4_0-gguf:Q4_0 --port 8080"


def has_python_module(module_name: str) -> bool:
    """Return True if `module_name` is importable in the active Python environment."""
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, AttributeError, ValueError):
        return False


def find_executable(binary_name: str) -> Optional[str]:
    """Locate an executable on `PATH`, the active virtualenv, or common install directories."""
    direct = shutil.which(binary_name)
    if direct:
        return direct
    venv_dir = Path(sys.executable).resolve().parent
    extra_dirs = [str(venv_dir)]
    if os.name == "nt":
        extra_dirs.append(str(venv_dir / "Scripts"))
    else:
        extra_dirs.extend(
            [
                str(Path.home() / ".local" / "bin"),
                "/opt/homebrew/bin",
                "/usr/local/bin",
            ]
        )
    existing_path = os.environ.get("PATH", "")
    merged = (
        os.pathsep.join([*extra_dirs, existing_path])
        if existing_path
        else os.pathsep.join(extra_dirs)
    )
    return shutil.which(binary_name, path=merged)


def detect_ollama_status(
    ollama_host: Optional[str] = None,
    timeout_sec: float = 0.8,
) -> Tuple[bool, List[str]]:
    """Probe local Ollama `/api/tags` and return `(reachable, model_names)`."""
    host = (ollama_host or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")
    url = f"{host}/api/tags"
    req = urllib.request.Request(url, method="GET")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout_sec) as resp:
            if resp.status != 200:
                return False, []
            payload = json.loads(resp.read().decode("utf-8"))
            models = [
                str(entry.get("name", "")).strip()
                for entry in payload.get("models", [])
                if isinstance(entry, dict) and entry.get("name")
            ]
            return True, models
    except Exception:
        return False, []


def _detect_cpu_brand(os_name: str, arch: str) -> str:
    """Inspect CPU or board brand across macOS, Linux, and Windows."""
    if os_name == "Darwin":
        try:
            proc = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=1.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
        if arch.lower() in ("arm64", "aarch64"):
            return "Apple Silicon"

    if os_name == "Linux":
        dt_model = Path("/proc/device-tree/model")
        try:
            if dt_model.exists():
                raw_model = (
                    dt_model.read_bytes()
                    .replace(b"\x00", b"")
                    .decode("utf-8", errors="ignore")
                    .strip()
                )
                if raw_model:
                    return raw_model
        except OSError:
            pass

        cpuinfo = Path("/proc/cpuinfo")
        try:
            if cpuinfo.exists():
                for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if ":" in line:
                        key, val = line.split(":", 1)
                        if key.strip() in ("model name", "Model", "Hardware", "Processor") and val.strip():
                            return val.strip()
        except OSError:
            pass

    if os_name == "Windows":
        env_ident = os.environ.get("PROCESSOR_IDENTIFIER", "").strip()
        if env_ident:
            return env_ident

    fallback = platform.processor().strip()
    return fallback or arch or "Unknown CPU"


def _detect_total_ram_gb(os_name: str) -> float:
    """Detect total physical memory in GiB across macOS, Linux, and Windows."""
    if os_name == "Darwin":
        try:
            proc = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                timeout=1.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip().isdigit():
                return round(int(proc.stdout.strip()) / (1024**3), 1)
        except (OSError, subprocess.SubprocessError, ValueError):
            pass

    if os_name == "Linux":
        meminfo = Path("/proc/meminfo")
        try:
            if meminfo.exists():
                for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.startswith("MemTotal:"):
                        parts = line.split()
                        if len(parts) >= 2 and parts[1].isdigit():
                            return round(int(parts[1]) / (1024**2), 1)
        except OSError:
            pass

    if os_name == "Windows" and hasattr(ctypes, "windll"):
        try:

            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / (1024**3), 1)
        except Exception:
            pass

    if hasattr(os, "sysconf"):
        try:
            page_size = os.sysconf("SC_PAGE_SIZE")
            phys_pages = os.sysconf("SC_PHYS_PAGES")
            if isinstance(page_size, int) and isinstance(phys_pages, int) and page_size > 0 and phys_pages > 0:
                return round((page_size * phys_pages) / (1024**3), 1)
        except (OSError, ValueError):
            pass

    return 0.0


def _detect_accelerator(os_name: str, arch: str) -> Tuple[str, Optional[str]]:
    """Return `(accelerator, gpu_name)` without misreporting non-existent GPUs."""
    if os_name == "Darwin" and arch.lower() in ("arm64", "aarch64"):
        return "Apple Silicon Metal", "Apple Metal GPU"

    if os_name in ("Linux", "Windows"):
        try:
            proc = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=1.2,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                first_gpu = proc.stdout.strip().splitlines()[0].strip()
                return "NVIDIA CUDA", first_gpu
        except (OSError, subprocess.SubprocessError):
            pass

        if has_python_module("torch"):
            try:
                import torch  # type: ignore

                if torch.cuda.is_available():
                    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.device_count() > 0 else None
                    return "NVIDIA CUDA", gpu_name
            except Exception:
                pass

    return "CPU", None


@dataclass
class SystemInfo:
    """Snapshot of the local machine's hardware and Gembassy runtime readiness."""

    os_name: str
    os_display: str
    arch: str
    cpu_brand: str
    total_ram_gb: float
    accelerator: str
    gpu_name: Optional[str] = None
    python_version: str = ""
    ollama_host: str = "http://127.0.0.1:11434"
    ollama_reachable: bool = False
    ollama_models: List[str] = field(default_factory=list)
    litert_bin: Optional[str] = None
    litert_available: bool = False
    extras: Dict[str, bool] = field(default_factory=dict)
    hue_configured: bool = False
    hue_bridge_ip: Optional[str] = None
    gemini_api_key_set: bool = False
    openai_api_base: Optional[str] = None

    def summary_label(self) -> str:
        """Concise single-line hardware summary suitable for headers and logs."""
        ram_part = f" · {self.total_ram_gb:.1f} GB RAM" if self.total_ram_gb > 0 else ""
        accel_part = (
            f"{self.accelerator} ({self.gpu_name})"
            if self.gpu_name and self.gpu_name not in self.accelerator
            else self.accelerator
        )
        return f"{self.os_display} ({self.arch}) · {accel_part}{ram_part}"

    def recommended_setup_commands(self) -> List[str]:
        """Return copy-paste local Gemma 4 E4B setup commands tailored to this OS."""
        cmds: List[str] = []
        if self.os_name == "Darwin":
            cmds.append("brew install ollama && ollama serve &")
            cmds.append("ollama pull gemma4:e4b-it-qat")
            cmds.append(
                "pip install -e '.[litert]' && litert-lm import "
                "--from-huggingface-repo=litert-community/gemma-4-E4B-it-litert-lm "
                "gemma-4-E4B-it.litertlm gemma4-e4b  # In-process Metal (--backend=gpu)"
            )
            if self.arch.lower() in ("arm64", "aarch64"):
                cmds.append("pip install -e '.[mlx]'  # Native Apple Silicon MLX 4-bit")
        elif self.os_name == "Windows":
            cmds.append("winget install Ollama.Ollama")
            cmds.append("ollama pull gemma4:e4b-it-qat")
            cmds.append(f'pip install -e ".[litert]"  # Or run {LLAMA_SERVER_COMMAND}')
        else:
            cmds.append("curl -fsSL https://ollama.com/install.sh | sh")
            cmds.append("ollama pull gemma4:e4b-it-qat")
            backend_flag = "gpu" if self.accelerator != "CPU" else "cpu"
            cmds.append(
                "pip install -e '.[litert]' && litert-lm import "
                "--from-huggingface-repo=litert-community/gemma-4-E4B-it-litert-lm "
                f"gemma-4-E4B-it.litertlm gemma4-e4b  # In-process (--backend={backend_flag})"
            )
        cmds.append("gembassy chat --backend mock  # Instant dry-run preview without model weights")
        return cmds

    def to_dict(self) -> Dict[str, Any]:
        """Serialize hardware info for JSON APIs and run logs with LAN/path privacy redaction."""
        data = asdict(self)
        litert_bin = data.get("litert_bin")
        if isinstance(litert_bin, str) and litert_bin:
            try:
                home = Path.home()
                bin_path = Path(litert_bin)
                if bin_path.is_relative_to(home):
                    rel = bin_path.relative_to(home)
                    data["litert_bin"] = "~" if str(rel) == "." else f"~/{rel.as_posix()}"
            except (OSError, ValueError):
                pass
        if data.get("hue_bridge_ip"):
            data["hue_bridge_ip"] = "<lan-redacted>"
        for endpoint_key in ("ollama_host", "openai_api_base"):
            raw_url = data.get(endpoint_key)
            if isinstance(raw_url, str) and raw_url:
                host = (urllib.parse.urlparse(raw_url).hostname or "").strip().lower()
                if host and host not in ("127.0.0.1", "localhost", "::1"):
                    data[endpoint_key] = "<custom-endpoint-redacted>"
        data["summary"] = self.summary_label()
        data["recommended_setup_commands"] = self.recommended_setup_commands()
        return data


def detect_system_info(
    ollama_host: Optional[str] = None,
    probe_ollama: bool = True,
) -> SystemInfo:
    """Inspect real host OS, CPU, RAM, accelerator, and local LLM backends."""
    os_name = platform.system() or "Unknown"
    os_display_map = {
        "Darwin": "macOS",
        "Linux": "Linux",
        "Windows": "Windows",
    }
    os_display = os_display_map.get(os_name, os_name)
    arch = platform.machine() or "unknown"

    cpu_brand = _detect_cpu_brand(os_name, arch)
    total_ram_gb = _detect_total_ram_gb(os_name)
    accelerator, gpu_name = _detect_accelerator(os_name, arch)

    resolved_ollama_host = (
        ollama_host or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434"
    ).rstrip("/")
    if probe_ollama:
        ollama_reachable, ollama_models = detect_ollama_status(resolved_ollama_host)
    else:
        ollama_reachable, ollama_models = False, []

    litert_env = os.environ.get("LITERT_LM_BIN", "").strip()
    litert_bin = litert_env if litert_env else find_executable("litert-lm")

    extras = {
        "litert_lm": has_python_module("litert_lm"),
        "mlx_lm": has_python_module("mlx_lm"),
        "transformers": has_python_module("transformers"),
        "torch": has_python_module("torch"),
        "google_genai": has_python_module("google.genai"),
        "rich": has_python_module("rich"),
        "PIL": has_python_module("PIL"),
    }

    bridge = get_hue_bridge()
    gemini_key_set = bool(os.environ.get("GEMINI_API_KEY", "").strip())
    openai_api_base = os.environ.get("GEMBASSY_API_BASE", "").strip() or None

    return SystemInfo(
        os_name=os_name,
        os_display=os_display,
        arch=arch,
        cpu_brand=cpu_brand,
        total_ram_gb=total_ram_gb,
        accelerator=accelerator,
        gpu_name=gpu_name,
        python_version=platform.python_version(),
        ollama_host=resolved_ollama_host,
        ollama_reachable=ollama_reachable,
        ollama_models=ollama_models,
        litert_bin=litert_bin,
        litert_available=bool(extras["litert_lm"]),
        extras=extras,
        hue_configured=bridge.is_configured,
        hue_bridge_ip=bridge.bridge_ip if bridge.is_configured else None,
        gemini_api_key_set=gemini_key_set,
        openai_api_base=openai_api_base,
    )
