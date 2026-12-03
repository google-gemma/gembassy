# AGENTS.md

Notes for coding agents (and people) changing this repository. The user-facing overview is in [README.md](README.md) and the setup reference is in [docs/guide.md](docs/guide.md).

## What this is

Gembassy is a smart-home prototype. Five role-prompted agents (Host, Security, Energy, Weather, Lights) share one local Gemma 4 E4B model and take turns in a group chat. Each agent sees only its own slice of the house state and either adds one short line or replies `PASS`.

## Repository map

```text
gembassy/
├── assets/                     # README architecture diagram
├── docs/                       # User guide, recorded runs and measurements
├── src/gembassy/
│   ├── assets/                 # Sample camera manual + five 640x360 sample frames (shipped in the wheel)
│   ├── config.py               # .env loader, TLS helper, and 0600 credential helpers
│   ├── orchestrator/
│   │   ├── council.py          # Five-agent turn loop, PASS gating, light and lock intent parsing
│   │   └── scenarios.py        # HouseState, per-agent data slices, preset scenarios
│   ├── engine/
│   │   ├── base.py             # BaseLLMRunner, LLMConfig, LLMResponse, and model defaults
│   │   ├── llm_runner.py       # Public runner facade and auto-backend resolution
│   │   ├── litert_runner.py    # Shared multimodal litert_lm.Engine runner
│   │   ├── local_runners.py    # Ollama, OpenAI-compatible, MLX, and Transformers runners
│   │   ├── mock_runner.py      # Deterministic simulated backend for dry runs and tests
│   │   ├── hardware.py         # OS, RAM and accelerator detection; setup commands
│   │   └── benchmark.py        # Time-to-first-token and decode-speed benchmark
│   ├── integrations/hue.py     # Philips Hue LAN control with state read-back
│   ├── skills/                 # Skill registry (review gate), Gemini skill writer, local camera skill
│   └── cli/                    # argparse CLI, local HTTP + SSE server, offline web UI (static/)
└── tests/                      # unittest suite (standard library only)
```

## Run the tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

The suite uses only the standard library and the `mock` backend, so it needs no model download. CI runs it on Ubuntu (Python 3.11, 3.12 and 3.13), macOS and Windows (Python 3.13), and also builds the wheel and runs the installed CLI outside the repo tree.

## Rules to keep

- **The core package has no required dependencies.** `dependencies = []` in `pyproject.toml`. Anything third-party (`rich`, `litert-lm`, `mlx-lm`, `transformers`, `google-genai`) is an optional extra. Importing `gembassy`, the CLI and the `mock` backend must work with none of them installed.
- **Each agent sees only its own data.** Prompts are built from `HouseState.private_data_for(agent)`. Do not pass one agent's sensor fields to another.
- **Plain code touches hardware, not the model.** Lights' reply is parsed by `parse_lights_intent()` and sent by `PhilipsHueBridge`, which reads the bulbs back before reporting a change as verified.
- **`mock` is never a silent fallback.** `--backend auto` raises `BackendUnavailableError` when no real backend is ready, and all simulated output is labelled as simulated.
- **Drafted skills need human approval, and drafted Python is never run.** Only the Gemma prompt of an approved skill is used.
- **Camera frames stay local.** `gembassy watch` sends frames only to the model backend the user chose, never to the Gemini API.
- **Terminal output must work without `rich`.** Print through `_print_line`, `_print_banner` and `_print_table` in `cli/main.py`, and wrap any text that can contain square brackets in `_esc()`.
- **New source files need the Apache 2.0 header** used in the existing files.

## Changing prompts

The agent prompts live in `orchestrator/scenarios.py` (personas, preset house state) and `orchestrator/council.py` (turn instructions). Text that refers to the person at home uses `resident_ref()` or a `{resident}` placeholder so it follows `GEMBASSY_RESIDENT_NAME`.

[docs/recorded-runs.md](docs/recorded-runs.md) quotes real model replies, and `test_recorded_run_replies_produce_the_documented_actions` replays them through the parsing code. If you change prompt wording, the unit tests cannot tell you how a real model responds: re-run the scenarios on a real backend and update the recorded runs if the replies change.
