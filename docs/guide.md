# Gembassy guide

Setup options and reference for running Gembassy. For the short version, see the [README](../README.md).

- [Local Gemma 4 runtimes](#local-gemma-4-runtimes)
- [Your name in the chat](#your-name-in-the-chat)
- [Real Philips Hue lights](#real-philips-hue-lights)
- [Local HTTP API](#local-http-api)
- [Device skills: Gemini drafts, Gemma runs](#device-skills-gemini-drafts-gemma-runs)
- [Commands](#commands)
- [Measure on your own hardware](#measure-on-your-own-hardware)

## Local Gemma 4 runtimes

| Backend (`--backend`) | macOS (Apple silicon) | Linux | Windows | Default model | Camera frames (`watch`) |
| :--- | :---: | :---: | :---: | :--- | :---: |
| **`ollama`** | Metal | CUDA / ROCm / CPU | CUDA / CPU | `gemma4:e4b-it-qat` | Yes |
| **`litert`** (Google LiteRT-LM) | GPU / CPU | GPU / CPU | GPU / CPU | `gemma-4-E4B-it.litertlm` | Yes |
| **`openai`** (llama.cpp `llama-server`, LM Studio, vLLM) | Yes | Yes | Yes | whatever the server loads | If the server supports images |
| **`mlx`** | Yes | – | – | `mlx-community/gemma-4-E4B-it-qat-4bit` | No |
| **`transformers`** | MPS | CUDA / CPU | CUDA / CPU | `google/gemma-4-E4B-it` (bf16) | Yes |
| **`mock`** (simulated) | Yes | Yes | Yes | none (canned replies, clearly labelled) | Simulated |

`--backend auto` (the default) picks the first local backend that is ready. It never falls back to `mock`: if nothing is ready, it tells you how to set one up.

### Option A: Ollama

```bash
ollama pull gemma4:e4b-it-qat
gembassy ui --backend ollama --model gemma4:e4b-it-qat
gembassy chat --backend ollama --model gemma4:e4b-it-qat --scenario call_at_3
```

### Option B: LiteRT-LM (the setup used for the recorded runs)

The default `.litertlm` bundle downloads from Hugging Face on first use. The repo is not gated, so you don't need a token.

```bash
pip install -e ".[litert]"
gembassy ui --backend litert
gembassy chat --backend litert --scenario call_at_3
```

### Option C: a local OpenAI-compatible server (llama.cpp, LM Studio, vLLM)

```bash
# Google's QAT Q4_0 GGUF, plus its vision projector:
llama-server -hf google/gemma-4-E4B-it-qat-q4_0-gguf:Q4_0 --port 8080
gembassy ui --backend openai --api-base http://127.0.0.1:8080/v1
```

### Option D: native Python (MLX on Apple silicon, or Hugging Face Transformers)

```bash
pip install -e ".[mlx]"
gembassy chat --backend mlx --model mlx-community/gemma-4-E4B-it-qat-4bit

pip install -e ".[transformers]"
gembassy chat --backend transformers --model google/gemma-4-E4B-it
```

### Option E: simulated dry run (no model download)

The `mock` backend returns canned replies and labels every screen, log and API response as **simulated**. Use it to explore the UI or run the tests.

```bash
gembassy ui --backend mock
gembassy chat --backend mock --scenario call_at_3 --message "Big video call at 3. Nothing can go wrong."
```

## Your name in the chat

By default the agents refer to you as "the resident". To have them use your name, set `GEMBASSY_RESIDENT_NAME` in your shell or in a local `.env` file:

```bash
export GEMBASSY_RESIDENT_NAME="Priya"
```

## Real Philips Hue lights

```bash
gembassy hue-setup --ip <bridge-lan-ip>     # press the bridge's link button when asked
export HUE_LIGHT_NAMES="Desk Lamp, Ceiling"  # which bulbs Lights controls (default: "Office Desks, Office Bed")
```

The credentials are saved to `~/.gembassy/hue_config.json` with `0600` permissions. Without a paired bridge, Gembassy uses simulated bulbs and says so in its output.

## Local HTTP API

`gembassy ui` exposes a local HTTP JSON (`POST /api/chat`) and Server-Sent Events (`POST /api/chat/stream`) API on `127.0.0.1:8484` so you can wire in Home Assistant, Apple Shortcuts, shell scripts, or any chat bridge of your choice with no vendor SDKs:

```bash
curl -sS http://127.0.0.1:8484/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Big video call at 3. Nothing can go wrong.", "scenario_id": "call_at_3"}'
```

## Device skills: Gemini drafts, Gemma runs

The council always runs on local Gemma. To add a new device, you can optionally ask a **Gemini model** to draft a *skill* from the device's plain-text manual. The flow has a privacy boundary and a human review step:

1. **Only the manual is sent.** [`draft_skill_from_docs()`](../src/gembassy/skills/skill_writer.py) sends just the device name and the documentation text to the Gemini API. It rejects binary data and embedded base64 images in code.
2. **A person approves it first.** Each draft is saved as `pending_review` with the notice *"Always review AI-generated code before you run it."* Gembassy refuses to run a skill until it has been approved.
3. **Only the prompt runs, locally.** A draft contains a Gemma prompt and a Python adapter snippet. Once approved, `gembassy watch --skill <id>` samples frames at 1 fps and runs **only the Gemma prompt** on your local model. The Python snippet is there for you to read; Gembassy never imports or runs it.

The built-in `side_gate_camera` skill comes pre-approved. In the `side_gate` scenario, Security reports what the camera saw, and Host links it to the 6:30–7:30 pm Yoga entry on the calendar.

```bash
# Optional: draft a skill from a text manual (needs GEMINI_API_KEY; without --docs it uses the bundled sample manual)
export GEMINI_API_KEY="<your-gemini-api-key>"
gembassy skill draft --name "Garden Cam" --docs path/to/garden_cam_manual.md

# Read the drafted prompt and code, then approve the skill
gembassy skill list
gembassy skill approve garden_cam

# Run a skill locally on a folder of frames, an image, or a video clip (needs ffmpeg for video).
# With no path, the bundled sample frames are used.
gembassy watch --backend litert --skill side_gate_camera
gembassy watch path/to/frames --backend litert --skill garden_cam
```

> [!NOTE]
> If you draft a skill named "Side-Gate Camera", its ID is `side_gate_camera`. The draft replaces the built-in skill and stays pending until you approve it.

## Commands

| Command | What it does |
| :--- | :--- |
| `gembassy doctor` | Shows your OS, CPU, GPU and RAM, any local runtimes, Python extras and Hue status, plus setup commands for your OS |
| `gembassy ui` | Starts the offline web UI and local JSON / SSE API (`POST /api/chat`, `POST /api/chat/stream`) at `http://127.0.0.1:8484` |
| `gembassy chat` | Terminal chat, interactive or one message (`--message`), with `--scenario`, `--no-actuate` and `--export-log` |
| `gembassy watch [path]` | Runs an approved camera skill (`--skill`, default `side_gate_camera`) on frames or a clip, then runs the council |
| `gembassy skill` | `list`, `draft --name ... [--docs ...]` and `approve <skill_id>` |
| `gembassy hue-setup` | Pairs with a Philips Hue bridge on your LAN |
| `gembassy benchmark` | Measures time to first token, decode speed and latency per turn |

## Measure on your own hardware

```bash
gembassy chat --backend litert --scenario call_at_3 \
  --message "Big video call at 3. Nothing can go wrong" --export-log call_at_3.json
gembassy benchmark --backend litert --iterations 3 --export-log benchmark.json
```

The figures from the recorded demo runs are in [recorded-runs.md](recorded-runs.md).
