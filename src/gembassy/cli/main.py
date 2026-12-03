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

"""Zero-dependency cross-OS command-line interface for Gembassy.

Uses Python's standard-library ``argparse`` so every subcommand works out of
the box without third-party CLI packages, and upgrades terminal tables and
panels automatically when ``rich`` is installed.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import textwrap
from typing import Any, Dict, Iterator, List, Optional, Sequence

from gembassy import __version__
from gembassy.assets import bundled_sample_frames_dir, read_sample_camera_docs
from gembassy.config import load_dotenv
from gembassy.engine.hardware import LLAMA_SERVER_COMMAND, SystemInfo, detect_system_info
from gembassy.engine.llm_runner import (
    BackendUnavailableError,
    BaseLLMRunner,
    LLMBackendType,
    resolve_runner,
)
from gembassy.integrations.hue import resolve_target_light_names
from gembassy.orchestrator.scenarios import (
    AGENT_SPECS,
    HouseState,
    SCENARIOS,
    get_scenario,
)

try:
    from rich import box
    from rich.console import Console
    from rich.markup import escape as _rich_escape
    from rich.panel import Panel
    from rich.table import Table

    _HAS_RICH = True
    _CONSOLE: Optional[Console] = Console()
except ImportError:  # pragma: no cover - exercised when rich is absent
    _HAS_RICH = False
    _CONSOLE = None
    _rich_escape = None

BACKEND_CHOICES = tuple(b.value for b in LLMBackendType)
SCENARIO_CHOICES = tuple(SCENARIOS.keys())

# Same tag grammar Rich uses (`rich.markup.RE_TAGS`): optional backslashes, then
# `[` + lowercase letter, `#`, `/` or `@`, up to the next `]`.
_RICH_TAG_RE = re.compile(r"(\\*)(\[[a-z#/@][^[]*?])")

_MIN_WRAPPED_COLUMN_WIDTH = 24


def _esc(value: Any) -> str:
    """Escape `value` so Rich prints it literally instead of parsing it as markup.

    Use for every piece of model output, user input, path, or command that is
    interpolated into a markup string passed to `_print_line`/`_print_banner`.
    """
    text = str(value)
    if _rich_escape is not None:
        escaped = _rich_escape(text)
    else:

        def _escape_tag(match: re.Match[str]) -> str:
            backslashes, tag = match.groups()
            return f"{backslashes}{backslashes}\\{tag}"

        escaped = _RICH_TAG_RE.sub(_escape_tag, text)

    trailing_bs = len(escaped) - len(escaped.rstrip("\\"))
    if trailing_bs % 2 == 1:
        escaped += "\\"
    return escaped


def _strip_markup(text: str) -> str:
    """Render a markup string as plain text: drop style tags, keep escaped text.

    Follows Rich's rules: an odd number of backslashes before a tag escapes it,
    and each pair of backslashes renders as one literal backslash.
    """

    def _render(match: re.Match[str]) -> str:
        backslashes, tag = match.groups()
        kept = backslashes[: len(backslashes) // 2]
        return f"{kept}{tag}" if len(backslashes) % 2 else kept

    return _RICH_TAG_RE.sub(_render, text)


def _print_banner(title: str, lines: Sequence[str], style: str = "cyan") -> None:
    if _HAS_RICH and _CONSOLE is not None:
        _CONSOLE.print(
            Panel(
                "\n".join(lines),
                title=f"[bold]{title}[/bold]",
                border_style=style,
                expand=False,
            )
        )
        return
    bar = "=" * max(len(title) + 4, 56)
    print(bar)
    print(f"  {title}")
    print(bar)
    for line in lines:
        print(f"  {_strip_markup(line)}")
    print(bar)


def _print_simulated_banner() -> None:
    msg = (
        "[SIMULATED LLM — --backend mock] Replies below come from the deterministic "
        "dry-run simulator, not a loaded Gemma 4 model."
    )
    if _HAS_RICH and _CONSOLE is not None:
        _CONSOLE.print(f"[bold yellow]{msg}[/bold yellow]")
    else:
        print(msg)


def _print_line(text: str = "") -> None:
    if _HAS_RICH and _CONSOLE is not None:
        _CONSOLE.print(text)
    else:
        print(_strip_markup(text))


def _print_table(title: str, headers: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
    if _HAS_RICH and _CONSOLE is not None:
        table = Table(title=title, box=box.ROUNDED, show_lines=False)
        for idx, header in enumerate(headers):
            table.add_column(header, style="bold cyan" if idx == 0 else None)
        for row in rows:
            table.add_row(*[str(cell) for cell in row])
        _CONSOLE.print(table)
        return

    clean_rows = [[_strip_markup(str(c)) for c in row] for row in rows]
    widths = [len(h) for h in headers]
    for row in clean_rows:
        for idx, cell in enumerate(row):
            if idx < len(widths):
                widths[idx] = max(widths[idx], len(cell))

    # Without Rich, wrap the widest column so the table fits the terminal.
    separators = 3 * (len(widths) - 1)
    overflow = sum(widths) + separators - shutil.get_terminal_size((100, 24)).columns
    if overflow > 0:
        widest = max(range(len(widths)), key=widths.__getitem__)
        widths[widest] = max(widths[widest] - overflow, _MIN_WRAPPED_COLUMN_WIDTH)

    def _print_row(cells: Sequence[str]) -> None:
        wrapped = [textwrap.wrap(cells[i], widths[i]) or [""] for i in range(len(headers))]
        for line_no in range(max(len(lines) for lines in wrapped)):
            parts = [
                (lines[line_no] if line_no < len(lines) else "").ljust(widths[i])
                for i, lines in enumerate(wrapped)
            ]
            print(" | ".join(parts).rstrip())

    print(f"\n{title}")
    print("-" * (sum(widths) + separators))
    _print_row(list(headers))
    print("-+-".join("-" * w for w in widths))
    for row in clean_rows:
        _print_row(row)
    print()


def _load_scenario_state(scenario_id: str) -> HouseState:
    """Return an isolated mutable copy of the requested `HouseState` preset."""
    try:
        return get_scenario(scenario_id)
    except KeyError as exc:
        raise ValueError(str(exc)) from exc


def _resolve_runner_or_print_error(
    backend: str,
    model_name: Optional[str] = None,
    api_base: Optional[str] = None,
) -> Optional[BaseLLMRunner]:
    try:
        kwargs: Dict[str, Any] = {"backend": backend}
        if model_name:
            kwargs["model_name"] = model_name
        if api_base:
            kwargs["api_base"] = api_base
        return resolve_runner(**kwargs)
    except BackendUnavailableError as exc:
        _print_banner(
            "No Local Gemma Backend Ready",
            [
                f"[bold yellow]{_esc(exc)}[/bold yellow]",
                "",
                "Run [bold]gembassy doctor[/bold] for copy-paste setup commands on your OS,",
                "or pass [bold]--backend mock[/bold] to preview the simulated dry-run mode.",
            ],
            style="yellow",
        )
        return None


def _runner_metadata(runner: BaseLLMRunner, fallback_backend: str = "auto") -> Dict[str, Any]:
    return {
        "is_simulated": bool(runner.is_simulated or fallback_backend == "mock"),
        "model_name": str(runner.model_name or "gemma-4-e4b"),
        "backend_name": str(runner.backend_name or fallback_backend),
    }


def _format_actuation_line(actuation: Dict[str, Any]) -> str:
    """Format physical or simulated Hue verification into a plain-text status line."""
    lights_raw = actuation.get("lights") or []
    names = [
        str(item["name"]) if isinstance(item, dict) and item.get("name") else str(item)
        for item in lights_raw
        if (isinstance(item, dict) and item.get("name")) or isinstance(item, str)
    ] or list(resolve_target_light_names())

    sim_tag = " (simulated)" if actuation.get("simulated") else ""
    if actuation.get("verified"):
        status = f"verified{sim_tag}"
    elif actuation.get("ok"):
        status = f"updated{sim_tag}"
    else:
        detail = actuation.get("detail") or "bridge unreachable"
        status = f"unverified ({detail})"
    action_desc = actuation.get("action") or ""
    action_part = f" [{action_desc}]" if action_desc else ""
    return f"lights: {', '.join(names)}{action_part} -> {status}"


def _setup_command(command: str) -> str:
    """Indent a copy-paste shell command and escape it so Rich prints it verbatim."""
    return f"     {_esc(command)}"


def _os_setup_instructions(os_display: str) -> List[str]:
    lines: List[str] = []
    if os_display == "macOS":
        lines.extend([
            "[bold]Recommended Setup Commands for macOS:[/bold]",
            "",
            "  1. Option A — Ollama (easiest, Metal GPU accelerated):",
            _setup_command("brew install ollama"),
            _setup_command("ollama serve &"),
            _setup_command("ollama pull gemma4:e4b-it-qat"),
            _setup_command("gembassy ui --backend ollama --model gemma4:e4b-it-qat"),
            "",
            "  2. Option B — LiteRT-LM (Google's on-device runtime, .litertlm bundle):",
            _setup_command('pip install -e ".[litert]"'),
            _setup_command("gembassy chat --backend litert --scenario call_at_3"),
            "",
            "  3. Option D — Native Apple Silicon MLX (4-bit QAT):",
            _setup_command('pip install -e ".[mlx]"'),
            _setup_command("gembassy chat --backend mlx --model mlx-community/gemma-4-E4B-it-qat-4bit"),
        ])
    elif os_display == "Windows":
        lines.extend([
            "[bold]Recommended Setup Commands for Windows (PowerShell):[/bold]",
            "",
            "  1. Option A — Ollama (easiest across CUDA & CPU):",
            _setup_command("winget install Ollama.Ollama"),
            _setup_command("ollama pull gemma4:e4b-it-qat"),
            _setup_command("gembassy ui --backend ollama --model gemma4:e4b-it-qat"),
            "",
            "  2. Option B — LiteRT-LM (Google's on-device runtime, .litertlm bundle):",
            _setup_command('pip install -e ".[litert]"'),
            _setup_command("gembassy chat --backend litert --scenario call_at_3"),
            "",
            "  3. Option C — Local OpenAI-Compatible Server (llama.cpp / LM Studio):",
            _setup_command(LLAMA_SERVER_COMMAND),
            _setup_command("gembassy ui --backend openai --api-base http://127.0.0.1:8080/v1"),
        ])
    else:
        lines.extend([
            "[bold]Recommended Setup Commands for Linux / SBCs:[/bold]",
            "",
            "  1. Option A — Ollama (easiest across CUDA, ROCm & CPU):",
            _setup_command("curl -fsSL https://ollama.com/install.sh | sh"),
            _setup_command("ollama pull gemma4:e4b-it-qat"),
            _setup_command("gembassy ui --backend ollama --model gemma4:e4b-it-qat"),
            "",
            "  2. Option B — LiteRT-LM (Google's on-device runtime, .litertlm bundle):",
            _setup_command('pip install -e ".[litert]"'),
            _setup_command("gembassy chat --backend litert --scenario call_at_3"),
            "",
            "  3. Option C — Local OpenAI-Compatible Server (llama.cpp prebuilt binary):",
            _setup_command(LLAMA_SERVER_COMMAND),
            _setup_command("gembassy ui --backend openai --api-base http://127.0.0.1:8080/v1"),
        ])

    lines.extend([
        "",
        "  Instant Dry-Run Preview (zero model download, explicitly badged as simulated):",
        _setup_command("gembassy ui --backend mock"),
        _setup_command("gembassy chat --backend mock --scenario call_at_3"),
    ])
    return lines


def cmd_doctor(_args: argparse.Namespace) -> int:
    info: SystemInfo = detect_system_info()

    if info.ollama_reachable:
        models_str = (
            ", ".join(info.ollama_models)
            if info.ollama_models
            else "no models pulled yet (run `ollama pull gemma4:e4b-it-qat`)"
        )
        ollama_status = f"[green]Reachable[/green] ({_esc(models_str)})"
    else:
        ollama_status = f"[yellow]Not running on {_esc(info.ollama_host)}[/yellow]"

    if info.litert_available or info.extras.get("litert_lm"):
        litert_status = "[green]Installed[/green] (litert_lm Python SDK)"
    else:
        install_cmd = _esc('pip install -e ".[litert]"')
        litert_status = f"[dim]Not installed (`{install_cmd}`)[/dim]"

    extras_summary = ", ".join([
        f"litert-lm: {'yes' if info.extras.get('litert_lm') else 'no'}",
        f"mlx: {'yes' if info.extras.get('mlx_lm') else 'no'}",
        f"transformers: {'yes' if info.extras.get('transformers') else 'no'}",
        f"google-genai: {'yes' if info.extras.get('google_genai') else 'no'}",
    ])

    light_names = _esc(", ".join(resolve_target_light_names()))
    hue_status = (
        f"[green]Real LAN[/green] (configured; lights: {light_names})"
        if info.hue_configured
        else "Simulated (set HUE_BRIDGE_IP & HUE_API_KEY or run `gembassy hue-setup`)"
    )
    gemini_status = (
        "[green]Set[/green] (hybrid skill drafting enabled)"
        if info.gemini_api_key_set
        else "Not set (optional; the local Gemma 4 council does not need it)"
    )
    ram_str = f"{info.total_ram_gb:.1f} GB" if info.total_ram_gb > 0 else "Unknown"

    rows = [
        ("Operating System", _esc(f"{info.os_display} ({info.arch})")),
        ("CPU & Memory", _esc(f"{info.cpu_brand} · {ram_str} RAM")),
        ("Accelerator", _esc(info.accelerator)),
        ("Ollama Status", ollama_status),
        ("LiteRT-LM Runtime", litert_status),
        (
            "OpenAI API Base",
            _esc(info.openai_api_base or "Not set (defaults to http://127.0.0.1:8080/v1)"),
        ),
        ("Python Extras", extras_summary),
        ("Philips Hue Lights", hue_status),
        ("GEMINI_API_KEY", gemini_status),
    ]

    _print_table(f"Gembassy v{__version__} · System & Runtime Doctor", ("Check", "Status"), rows)
    _print_banner(
        f"Quickstart for {info.os_display}",
        _os_setup_instructions(info.os_display),
        style="green",
    )
    return 0


def _render_state_summary(state: HouseState) -> None:
    rows: List[Sequence[str]] = []
    for spec in AGENT_SPECS:
        private_slice = state.private_data_for(spec.name)
        slice_parts = [f"{k}: {v}" for k, v in private_slice.items()]
        rows.append((_esc(f"{spec.name} ({spec.role})"), _esc("\n".join(slice_parts) or "(none)")))
    title = f"House State · {state.title} ({state.time_label})"
    _print_table(title, ("Agent (Private Isolation)", "Sees Only"), rows)


def _print_turn(event: Dict[str, Any]) -> None:
    """Print one council turn (and any light actuation) with model text escaped."""
    agent = _esc(event.get("agent", "Agent"))
    if event.get("passed"):
        _print_line(f"  [dim]· {agent}: PASS[/dim]")
        return

    role = event.get("role", "")
    role_part = _esc(f" · {role}") if role else ""
    latency = float(event.get("latency_sec", 0.0))
    tok_sec = float(event.get("tok_sec", 0.0))
    metrics = _esc(f"[{latency:.1f}s · {tok_sec:.1f} tok/s]")
    content = _esc(event.get("content", ""))
    _print_line(
        f"[bold cyan]{agent}[/bold cyan][dim]{role_part}:[/dim] {content} [dim]{metrics}[/dim]"
    )

    actuation = event.get("actuation")
    if isinstance(actuation, dict) and actuation:
        _print_line(f"  [green]{_esc(_format_actuation_line(actuation))}[/green]")


async def _execute_chat_turn(
    *,
    user_message: str,
    runner: BaseLLMRunner,
    state: HouseState,
    actuate: bool,
) -> List[Dict[str, Any]]:
    from gembassy.orchestrator.council import stream_council

    turns: List[Dict[str, Any]] = []
    async for event in stream_council(
        user_message=user_message,
        runner=runner,
        state=state,
        actuate=actuate,
        include_passes=True,
    ):
        turns.append(event)
        _print_turn(event)
    return turns


def cmd_chat(args: argparse.Namespace) -> int:
    from gembassy.orchestrator.council import export_run_log

    runner = _resolve_runner_or_print_error(
        backend=args.backend,
        model_name=args.model,
        api_base=args.api_base,
    )
    if runner is None:
        return 2

    with runner:
        info = detect_system_info(probe_ollama=False)
        runner_meta = _runner_metadata(runner, args.backend)
        state = _load_scenario_state(args.scenario)
        actuate = not args.no_actuate

        header_lines = [
            f"Group: [bold]Home · 1 human + 5 AI agents[/bold] ({_esc(state.time_label)})",
            f"Scenario: [bold]{_esc(state.scenario_id)}[/bold] — {_esc(state.title)}",
            f"Model: [bold]{_esc(runner_meta['model_name'])}[/bold] via "
            f"[bold]{_esc(runner_meta['backend_name'])}[/bold] "
            f"on {_esc(info.os_display)} ({_esc(info.accelerator)})",
        ]
        _print_banner("gembassy · local chat", header_lines, style="cyan")
        if runner_meta["is_simulated"]:
            _print_simulated_banner()
        else:
            runner.warmup()

        session_runs: List[Dict[str, Any]] = []

        if args.message is not None:
            user_msg = args.message.strip()
            _print_line(f"\n[bold]You:[/bold] {_esc(user_msg)}\n")
            turns = asyncio.run(
                _execute_chat_turn(
                    user_message=user_msg,
                    runner=runner,
                    state=state,
                    actuate=actuate,
                )
            )
            if args.export_log:
                saved = export_run_log(
                    output_path=Path(args.export_log),
                    turns=turns,
                    user_message=user_msg,
                    state=state,
                    runner=runner,
                )
                _print_line(f"\n[dim]Exported run log -> {_esc(saved)}[/dim]")
            return 0

        suggested = state.suggested_prompt
        _print_line(
            "[dim]Commands: /scenario <call_at_3|bedtime|leaving_home|side_gate>, "
            "/state, /export <file.json>, /quit[/dim]"
        )
        if suggested:
            _print_line(f'[dim]Suggested prompt: "{_esc(suggested)}" (press Enter to send it)[/dim]\n')

        while True:
            try:
                raw = input("You > ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break

            if not raw and suggested:
                raw = suggested
                suggested = ""
                _print_line(f"[dim]Sending suggested prompt:[/dim] {_esc(raw)}")
            elif not raw:
                continue

            if raw in ("/quit", "/exit"):
                break
            if raw == "/help":
                _print_line(
                    "Slash commands:\n"
                    "  /scenario <id>   Switch preset (call_at_3, bedtime, leaving_home, side_gate)\n"
                    "  /state           Inspect isolated private sensor slices\n"
                    "  /export <path>   Save run log JSON\n"
                    "  /quit            Exit local chat"
                )
                continue
            if raw == "/state":
                _render_state_summary(state)
                continue
            if raw.startswith("/scenario"):
                parts = raw.split(maxsplit=1)
                if len(parts) < 2 or parts[1].strip() not in SCENARIO_CHOICES:
                    _print_line(f"[yellow]Usage: /scenario <{'|'.join(SCENARIO_CHOICES)}>[/yellow]")
                    continue
                state = _load_scenario_state(parts[1].strip())
                suggested = state.suggested_prompt
                _print_line(
                    f"[green]Switched scenario to {state.scenario_id} ({state.time_label}).[/green]"
                )
                if suggested:
                    _print_line(f'[dim]Suggested prompt: "{_esc(suggested)}"[/dim]')
                continue
            if raw.startswith("/export"):
                parts = raw.split(maxsplit=1)
                if len(parts) < 2:
                    _print_line("[yellow]Usage: /export <file.json>[/yellow]")
                    continue
                last_turns = session_runs[-1]["turns"] if session_runs else []
                last_msg = session_runs[-1]["user_message"] if session_runs else ""
                saved = export_run_log(
                    output_path=Path(parts[1].strip()),
                    turns=last_turns,
                    user_message=last_msg,
                    state=state,
                    runner=runner,
                    extra={"session_runs": session_runs},
                )
                _print_line(f"[green]Saved run log to {_esc(saved)}[/green]")
                continue

            print()
            if runner_meta["is_simulated"]:
                _print_simulated_banner()
            turns = asyncio.run(
                _execute_chat_turn(
                    user_message=raw,
                    runner=runner,
                    state=state,
                    actuate=actuate,
                )
            )
            print()
            session_runs.append({
                "scenario_id": state.scenario_id,
                "user_message": raw,
                "turns": turns,
            })

        if args.export_log and session_runs:
            last = session_runs[-1]
            saved = export_run_log(
                output_path=Path(args.export_log),
                turns=last["turns"],
                user_message=last["user_message"],
                state=state,
                runner=runner,
                extra={"session_runs": session_runs},
            )
            _print_line(f"\n[dim]Exported run log -> {_esc(saved)}[/dim]")
        return 0


def cmd_ui(args: argparse.Namespace) -> int:
    from gembassy.cli.dashboard import start_dashboard

    try:
        start_dashboard(
            host=args.host,
            port=args.port,
            open_browser=not args.no_browser,
            backend=args.backend,
            model_name=args.model,
            api_base=args.api_base,
        )
    except Exception as exc:
        _print_banner(
            "Could Not Start Gembassy Web UI",
            [
                f"[bold yellow]{_esc(exc)}[/bold yellow]",
                "",
                "Run [bold]gembassy doctor[/bold] for local Gemma setup commands,",
                "or pass [bold]gembassy ui --backend mock[/bold] for simulated dry-run mode.",
            ],
            style="yellow",
        )
        return 2
    return 0


def cmd_skill(args: argparse.Namespace) -> int:
    from gembassy.skills.registry import (
        SkillError,
        SkillWriterConfigError,
        approve_skill,
        list_skills,
    )
    from gembassy.skills.skill_writer import draft_skill_from_docs

    sub = args.skill_action
    if sub == "list":
        rows = [
            tuple(
                _esc(field)
                for field in (
                    skill.skill_id,
                    skill.device_name,
                    skill.status,
                    skill.target_agent,
                    skill.description,
                )
            )
            for skill in list_skills()
        ]
        _print_table(
            "Registered Gembassy Device Skills",
            ("Skill ID", "Device", "Status", "Agent", "Summary"),
            rows,
        )
        return 0

    if sub == "draft":
        if args.docs is None:
            docs_text = read_sample_camera_docs()
        else:
            docs_path = Path(args.docs)
            if not docs_path.exists():
                _print_line(f"[bold red]Documentation file not found:[/bold red] {_esc(docs_path)}")
                return 1
            docs_text = docs_path.read_text(encoding="utf-8")

        try:
            draft = draft_skill_from_docs(
                device_name=args.name,
                docs_text=docs_text,
                api_key=args.api_key,
                model=args.model,
            )
        except SkillWriterConfigError as exc:
            _print_banner(
                "Hybrid Skill Writer Not Configured",
                [
                    f"[bold yellow]{_esc(exc)}[/bold yellow]",
                    "",
                    "Set GEMINI_API_KEY to draft new skills from text device manuals,",
                    "or run the pre-reviewed local skill directly via `gembassy watch`.",
                ],
                style="yellow",
            )
            return 2
        except (SkillError, ValueError) as exc:
            _print_line(f"[bold red]Skill drafting failed:[/bold red] {_esc(exc)}")
            return 1

        _print_banner(
            f"Skill Draft Ready for Human Review · {draft.skill_id}",
            [
                f"[bold yellow]WARNING: {_esc(draft.safety_notice)}[/bold yellow]",
                f"Device: {_esc(args.name)} | Status: {_esc(draft.status)}",
                "Privacy check: Only text documentation was sent; zero camera frames leave this machine.",
            ],
            style="yellow",
        )
        _print_line("\n[bold]Generated Gemma Prompt:[/bold]")
        print(draft.gemma_prompt)
        _print_line(
            "\n[bold]Generated Python Adapter (reference for review only; "
            "Gembassy never executes it):[/bold]"
        )
        print(draft.python_code)
        _print_line(
            "\nOnly the Gemma prompt runs once approved. After reviewing it, approve with:\n"
            f"  gembassy skill approve {_esc(draft.skill_id)}\n"
            f"Then run it locally with:\n  gembassy watch --skill {_esc(draft.skill_id)}"
        )
        return 0

    if sub == "approve":
        _print_line(
            "[yellow]Reminder: Always review AI-generated code before you run it.[/yellow]"
        )
        try:
            approved = approve_skill(args.skill_id)
        except (SkillError, KeyError) as exc:
            reason = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
            _print_line(
                f"[bold red]Could not approve '{_esc(args.skill_id)}':[/bold red] {_esc(reason)}"
            )
            return 1
        _print_line(
            f"[bold green]Approved skill '{_esc(approved.skill_id)}' "
            f"(status: {_esc(approved.status)}).[/bold green]"
        )
        return 0

    return 1


@contextlib.contextmanager
def _resolve_watch_source(raw_path: Optional[str]) -> Iterator[Path]:
    """Yield an existing source path, defaulting to bundled sample frames when omitted."""
    if raw_path is None:
        with bundled_sample_frames_dir() as bundled_dir:
            yield bundled_dir
        return

    candidate = Path(raw_path)
    if candidate.exists():
        yield candidate
        return

    raise FileNotFoundError(f"Path not found: {candidate}")


def cmd_watch(args: argparse.Namespace) -> int:
    from gembassy.skills.camera_skill import run_side_gate_watch
    from gembassy.skills.registry import SkillError

    runner = _resolve_runner_or_print_error(
        backend=args.backend,
        model_name=args.model,
        api_base=args.api_base,
    )
    if runner is None:
        return 2

    with runner:
        try:
            with _resolve_watch_source(args.path) as target_path:
                runner_meta = _runner_metadata(runner, args.backend)
                state = _load_scenario_state(args.scenario)

                _print_banner(
                    "gembassy · local camera skill (1 fps)",
                    [
                        f"Source: [bold]{_esc(target_path)}[/bold] (footage stays on this machine)",
                        f"Skill: [bold]{_esc(args.skill)}[/bold]",
                        f"Model: [bold]{_esc(runner_meta['model_name'])}[/bold] via "
                        f"[bold]{_esc(runner_meta['backend_name'])}[/bold]",
                        f"Scenario: [bold]{_esc(state.scenario_id)}[/bold] ({_esc(state.time_label)})",
                    ],
                    style="cyan",
                )
                if runner_meta["is_simulated"]:
                    _print_simulated_banner()

                res = run_side_gate_watch(
                    source_path=target_path,
                    runner=runner,
                    state=state,
                    user_message=args.message,
                    actuate=not args.no_actuate,
                    include_passes=True,
                    export_log_path=args.export_log,
                    skill_id=args.skill,
                )
        except FileNotFoundError as exc:
            _print_line(f"[bold red]{_esc(exc)}[/bold red]")
            return 1
        except (SkillError, KeyError, ValueError) as exc:
            reason = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
            _print_line(f"[bold red]Camera watch failed:[/bold red] {_esc(reason)}")
            return 1

        obs_raw = res.get("observation")
        observation_text = (
            str(obs_raw.get("description") or "")
            if isinstance(obs_raw, dict)
            else str(obs_raw or "")
        )
        frame_count = int(res.get("frame_count") or 0)
        turns = list(res.get("turns") or [])

        if observation_text:
            _print_line(
                f"\n[bold magenta]Gemma · what it sees ({frame_count or 1} frame(s), 1 fps, "
                f"local):[/bold magenta] {_esc(observation_text)}\n"
            )

        for event in turns:
            _print_turn(event)

        if args.export_log:
            _print_line(f"\n[dim]Exported camera run log -> {_esc(args.export_log)}[/dim]")
        return 0


def cmd_hue_setup(args: argparse.Namespace) -> int:
    from gembassy.integrations.hue import PhilipsHueBridge

    bridge = PhilipsHueBridge(bridge_ip=args.ip, load_saved=True)
    discovered_ip = bridge.discover_bridge()
    if not discovered_ip:
        _print_line(
            "[yellow]No Philips Hue Bridge auto-discovered. "
            "Pass your bridge's local IP explicitly: `gembassy hue-setup --ip <bridge-lan-ip>`[/yellow]"
        )
        return 1

    _print_line(f"[green]Found Philips Hue Bridge at {_esc(discovered_ip)}.[/green]")
    _print_line("Press the physical link button on top of your Hue Bridge, then press Enter...")
    if sys.stdin.isatty():
        try:
            input()
        except (EOFError, KeyboardInterrupt):
            return 1

    ok, detail = bridge.pair_button()
    if ok:
        _print_line("[bold green]Successfully paired with local Philips Hue Bridge![/bold green]")
        _print_line(
            "Credentials saved privately (0600) to ~/.gembassy/hue_config.json\n"
            f"  Bridge IP: {_esc(discovered_ip)} (API key redacted from terminal output)"
        )
        return 0

    _print_line(f"[yellow]Could not pair with bridge:[/yellow] {_esc(detail)}")
    return 1


def cmd_benchmark(args: argparse.Namespace) -> int:
    from gembassy.engine.benchmark import run_benchmark

    runner = _resolve_runner_or_print_error(
        backend=args.backend,
        model_name=args.model,
        api_base=args.api_base,
    )
    if runner is None:
        return 2

    with runner:
        meta = _runner_metadata(runner, args.backend)
        _print_banner(
            "Gembassy Local Inference Benchmark",
            [
                f"Backend: [bold]{_esc(meta['backend_name'])}[/bold] | "
                f"Model: [bold]{_esc(meta['model_name'])}[/bold]",
                f"Iterations per prompt: {args.iterations}",
            ],
            style="cyan",
        )
        if meta["is_simulated"]:
            _print_simulated_banner()

        bench_payload = run_benchmark(runner=runner, iterations=args.iterations)
        cases = list(bench_payload.get("results", []))
        rows = [
            (
                _esc(item.get("test_case") or "Prompt"),
                f"{float(item.get('avg_ttft_ms', 0.0)):.1f} ms",
                f"{float(item.get('avg_tok_sec', 0.0)):.1f} tok/s",
                f"{float(item.get('avg_total_time_sec', 0.0)):.3f} s",
                f"{float(item.get('avg_tokens', 0.0)):.1f}",
            )
            for item in cases
        ]
        _print_table(
            "Benchmark Summary",
            ("Scenario", "Avg TTFT", "Throughput", "Total Latency", "Avg Tokens"),
            rows,
        )

        if args.export_log:
            out_path = Path(args.export_log)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(bench_payload, indent=2), encoding="utf-8")
            _print_line(f"[dim]Saved benchmark JSON -> {_esc(out_path)}[/dim]")
        return 0


def _add_runtime_flags(parser: argparse.ArgumentParser, default_backend: str = "auto") -> None:
    parser.add_argument(
        "--backend",
        "-b",
        choices=BACKEND_CHOICES,
        default=default_backend,
        help="Local inference backend (default: %(default)s; use 'mock' for simulated dry-run).",
    )
    parser.add_argument(
        "--model",
        "-m",
        default=None,
        help="Model tag, Hugging Face repo ID, or local weights path.",
    )
    parser.add_argument(
        "--api-base",
        default=None,
        help="Base URL for OpenAI-compatible local server (e.g. http://127.0.0.1:8080/v1).",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gembassy",
        description=(
            "Gembassy: Five role-based smart-home agents sharing one local Gemma 4 E4B model."
        ),
    )
    parser.add_argument(
        "--version",
        "-V",
        action="version",
        version=f"gembassy {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", metavar="<subcommand>")

    # doctor
    p_doctor = subparsers.add_parser(
        "doctor",
        help="Inspect OS, CPU/GPU/RAM, local Gemma runtimes, Hue status, and setup commands.",
    )
    p_doctor.set_defaults(handler=cmd_doctor)

    # chat
    p_chat = subparsers.add_parser(
        "chat",
        help="Run the local terminal household group chat (interactive or one-shot).",
    )
    _add_runtime_flags(p_chat)
    p_chat.add_argument(
        "--scenario",
        "-s",
        choices=SCENARIO_CHOICES,
        default="call_at_3",
        help="Initial household scenario preset (default: call_at_3).",
    )
    p_chat.add_argument(
        "--message",
        default=None,
        help="Send a single resident message non-interactively and exit.",
    )
    p_chat.add_argument(
        "--no-actuate",
        action="store_true",
        help="Disable physical LAN light actuation during turns.",
    )
    p_chat.add_argument(
        "--export-log",
        default=None,
        metavar="FILE",
        help="Export verbatim turn text, latencies, tok/s, and state to JSON.",
    )
    p_chat.set_defaults(handler=cmd_chat)

    # ui
    p_ui = subparsers.add_parser(
        "ui",
        help="Launch the 100%% offline Material 3 web app (default http://127.0.0.1:8484).",
    )
    p_ui.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind address for local HTTP server (default: 127.0.0.1).",
    )
    p_ui.add_argument(
        "--port",
        "-p",
        type=int,
        default=8484,
        help="Port for local HTTP server (default: 8484).",
    )
    _add_runtime_flags(p_ui)
    p_ui.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the default web browser.",
    )
    p_ui.set_defaults(handler=cmd_ui)

    # skill
    p_skill = subparsers.add_parser(
        "skill",
        help="List, draft (from text device docs), and approve device skills.",
    )
    skill_sub = p_skill.add_subparsers(dest="skill_action", required=True)

    p_skill_list = skill_sub.add_parser("list", help="List built-in and drafted device skills.")
    p_skill_list.set_defaults(handler=cmd_skill)

    p_skill_draft = skill_sub.add_parser(
        "draft",
        help="Draft a new local Gemma skill from text device docs (built with Gemini models).",
    )
    p_skill_draft.add_argument(
        "--name",
        required=True,
        help="Human-readable device name (e.g. 'Garden Cam').",
    )
    p_skill_draft.add_argument(
        "--docs",
        default=None,
        help="Path to text/markdown device documentation file (defaults to sample_camera_docs.md).",
    )
    p_skill_draft.add_argument(
        "--model",
        default=os.environ.get("GEMINI_MODEL", "gemini-3.8-flash"),
        help="Gemini model ID for one-time skill drafting (default: gemini-3.8-flash).",
    )
    p_skill_draft.add_argument(
        "--api-key",
        default=None,
        help="Optional Gemini API key (defaults to GEMINI_API_KEY env var).",
    )
    p_skill_draft.set_defaults(handler=cmd_skill)

    p_skill_approve = skill_sub.add_parser(
        "approve",
        help="Mark a human-reviewed skill draft as approved so local Gemma can run it.",
    )
    p_skill_approve.add_argument("skill_id", help="Skill ID to approve after code review.")
    p_skill_approve.set_defaults(handler=cmd_skill)

    # watch
    p_watch = subparsers.add_parser(
        "watch",
        help="Run the local Gemma 4 E4B 1 fps camera skill on frames or a video clip.",
    )
    p_watch.add_argument(
        "path",
        nargs="?",
        default=None,
        help="Path to a local video file (.mp4) or directory of 1 fps frames (defaults to sample frames).",
    )
    _add_runtime_flags(p_watch)
    p_watch.add_argument(
        "--skill",
        default="side_gate_camera",
        help="Approved camera skill whose Gemma prompt runs on the frames (default: side_gate_camera).",
    )
    p_watch.add_argument(
        "--scenario",
        "-s",
        choices=SCENARIO_CHOICES,
        default="side_gate",
        help="Household scenario context (default: side_gate).",
    )
    p_watch.add_argument(
        "--message",
        default="Check the side gate.",
        help="Resident message accompanying the camera check.",
    )
    p_watch.add_argument(
        "--no-actuate",
        action="store_true",
        help="Disable physical LAN light actuation.",
    )
    p_watch.add_argument(
        "--export-log",
        default=None,
        metavar="FILE",
        help="Export camera observation and council turn timings to JSON.",
    )
    p_watch.set_defaults(handler=cmd_watch)

    # hue-setup
    p_hue = subparsers.add_parser(
        "hue-setup",
        help="Pair with a local Philips Hue Bridge on your LAN.",
    )
    p_hue.add_argument(
        "--ip",
        default=None,
        help="Local LAN IP address of your Philips Hue Bridge.",
    )
    p_hue.set_defaults(handler=cmd_hue_setup)

    # benchmark
    p_bench = subparsers.add_parser(
        "benchmark",
        help="Benchmark local Gemma 4 E4B TTFT, tokens/sec, and per-turn latency.",
    )
    _add_runtime_flags(p_bench)
    p_bench.add_argument(
        "--iterations",
        "-n",
        type=int,
        default=3,
        help="Iterations per benchmark prompt (default: 3).",
    )
    p_bench.add_argument(
        "--export-log",
        default=None,
        metavar="FILE",
        help="Export benchmark metrics to JSON.",
    )
    p_bench.set_defaults(handler=cmd_benchmark)

    # version
    p_ver = subparsers.add_parser("version", help="Print Gembassy version.")
    p_ver.set_defaults(handler=lambda _a: (print(f"gembassy {__version__}"), 0)[1])

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 0
    rc = handler(args)
    if argv is None and rc:
        sys.exit(rc)
    return int(rc or 0)


if __name__ == "__main__":
    raise SystemExit(main())
