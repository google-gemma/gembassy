<div align="center">
  <h1>Gembassy</h1>
  <p><strong>A local-first smart-home group chat: five agents, one Gemma 4 E4B model</strong></p>

  <p>
    <a href="https://ai.google.dev/gemma/docs/core/model_card_4"><img src="https://img.shields.io/badge/Model-Gemma%204%20E4B-1A73E8?style=flat-square&logo=google&logoColor=white" alt="Gemma 4 E4B" /></a>
    <a href="https://ai.google.dev/edge/litert-lm/overview"><img src="https://img.shields.io/badge/Runtimes-LiteRT--LM%20%7C%20Ollama%20%7C%20llama.cpp%20%7C%20MLX%20%7C%20Transformers-4285F4?style=flat-square" alt="Runtimes" /></a>
    <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B%20(no%20required%20deps)-34A853?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+" /></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-5F6368?style=flat-square" alt="Apache 2.0 License" /></a>
  </p>

  <p>
    <a href="#quickstart">Quickstart</a> &#183;
    <a href="#how-it-works">How it works</a> &#183;
    <a href="#what-is-real-and-what-is-simulated">Real vs. simulated</a> &#183;
    <a href="docs/guide.md">Guide</a> &#183;
    <a href="docs/recorded-runs.md">Recorded runs</a>
  </p>
</div>

https://github.com/user-attachments/assets/aa50c305-04c0-45f5-8f0d-0389c5815430

---

**Gembassy** is a smart-home prototype in which five specialist agents (**Host**, **Security**, **Energy**, **Weather** and **Lights**) run a household through a shared group chat. All five run on **one local [Gemma 4 E4B](https://ai.google.dev/gemma/docs/core/model_card_4) model**, loaded once in memory.

Rule-based smart homes break when an afternoon combines several conditions nobody wrote a rule for. Here, each agent gets its own system prompt and only its own slice of the house's sensor data. When you send a message, the agents take turns on the same model: each one either adds a short line or stays quiet.

> **You:** Big video call at 3. Nothing can go wrong 😬
>
> **Host:** Got it, Ben. Just a heads up, you've got that big call from 3-4. Anyone else see anything blocking that?
>
> **Security:** Hey, the living room console is hogging all the bandwidth right now. I'm pausing that download so your call won't lag.
>
> **Energy:** I've moved the washer spin to after 7pm so it doesn't run during your call or on the expensive daytime rate.
>
> **Weather:** Heads up, the afternoon sun is gonna shine right into the south office window around 3pm.
>
> **Lights:** I'm switching the office lights to full daylight for your call.

These are verbatim replies from a run on an Apple M5 Pro laptop with LiteRT-LM: about one second per reply, using 3.5–3.9 GB of memory. The name "Ben" was set for that recording, and its light changes went to simulated bulbs. The full logs and timings are in [docs/recorded-runs.md](docs/recorded-runs.md).

## Quickstart

Gembassy needs Python 3.11 or newer and has no required pip dependencies.

```bash
git clone https://github.com/google-gemma/gembassy.git
cd gembassy
pip install -e .
gembassy ui --backend mock
```

That opens the web UI with **simulated** replies and no model download, so you can click through the scenarios first. To run it on a real model, pick one:

```bash
# Ollama
ollama pull gemma4:e4b-it-qat
gembassy ui --backend ollama --model gemma4:e4b-it-qat

# or LiteRT-LM (downloads the model from Hugging Face on first use)
pip install -e ".[litert]"
gembassy ui --backend litert
```

For the terminal instead of the browser, use `gembassy chat` in place of `gembassy ui` (`pip install -e ".[ui]"` adds `rich` for nicer tables, but it is optional). `gembassy doctor` shows what your machine can run and the setup commands for your OS.

The [guide](docs/guide.md) covers the other runtimes (llama.cpp, LM Studio, vLLM, MLX, Transformers), pairing real Philips Hue lights, setting your name, the local HTTP API, and adding camera skills.

## How it works

<p align="center">
  <img src="assets/architecture.svg" alt="Gembassy system architecture diagram" width="100%" />
</p>

1. **One model in memory, five role prompts.** Each agent's turn is a call to the same local model with a different system prompt. The weights are loaded once.
2. **Each agent sees only its own data.** Host sees the calendar, Security sees doors and Wi-Fi, Energy sees appliances and the tariff, and so on. They share only the chat.
3. **Agents can stay quiet.** An agent with nothing useful to add replies `PASS` instead of posting a message.
4. **Plain code touches the hardware.** The model never holds LAN credentials. Python code parses what Lights said, sends the change to the Hue bridge, and reads the bulbs back to check it.

## What is real and what is simulated

Gembassy is a prototype built for a developer walkthrough video. This is what runs for real and what is simulated:

| Capability | Status | Details |
| :--- | :--- | :--- |
| **Five-agent Gemma 4 E4B conversation** | **Real** | With any backend except `mock`, every turn is a forward pass of one local Gemma 4 model (`temperature=0`, at most 60 tokens). |
| **`PASS` gating and per-agent data** | **Real** | Each prompt contains only that agent's sensor data and the shared chat. |
| **Philips Hue light control and read-back** | **Real when paired** | Sends LAN `PUT` requests and checks the read-back `on`, `bri` and `ct`. Without a reachable bridge it uses simulated bulbs, and the output says "simulated". The [recorded runs](docs/recorded-runs.md) used simulated bulbs. |
| **Local camera frame analysis** | **Real** | `gembassy watch` sends 1 fps frames only to the model backend you chose, never to Gemini. With `--backend openai`, keep `--api-base` pointed at a server on your machine or LAN so frames stay local. |
| **Skill drafting with human review** | **Real (optional)** | Gemini (`gemini-3.8-flash` by default) drafts a skill from a text manual. Only its Gemma prompt runs after approval; the drafted Python is never run. |
| **Calendar, locks and alarm, Wi-Fi, appliances, tariff, weather** | **Simulated** | Held in an in-memory [`HouseState`](src/gembassy/orchestrator/scenarios.py) (scenarios `call_at_3`, `bedtime`, `leaving_home`, `side_gate`). You can edit them live in the web UI. Agent actions such as "pausing the download" change only this simulated state. |
| **Window blinds** | **Not connected** | Weather can warn about low sun on a window, but no blind hardware is controlled. |
| **Native function calling** | **Not yet** | Lights' intent is parsed from its reply text. Moving to [Gemma 4 function calling](https://ai.google.dev/gemma/docs/capabilities/text/function-calling-gemma4) is the obvious next step. |

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). [AGENTS.md](AGENTS.md) has the repository map, the test command and the design rules to keep when changing the code.

## Credits

Built by [Ben Miles](https://github.com/bmlzz).

## License and disclaimer

Licensed under the [Apache License, Version 2.0](LICENSE). See [CONTRIBUTING.md](CONTRIBUTING.md) for how to contribute and [SECURITY.md](SECURITY.md) for how to report vulnerabilities.

This is not an officially supported Google product. This project is not eligible for the [Google Open Source Software Vulnerability Rewards Program](https://bughunters.google.com/open-source-security).
