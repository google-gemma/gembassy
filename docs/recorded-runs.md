# Recorded runs and measurements

The turns below are copied **verbatim** from three JSON run logs (`gembassy chat --export-log` / `gembassy watch --export-log`). They were recorded on 30 Oct 2026 (17:23–17:24 UTC) with:

- an **Apple M5 Pro** with 48 GB of unified memory (macOS, arm64, Python 3.11.9),
- **`litert-lm` 0.18.1** using one shared multimodal `litert_lm.Engine` (`backend=Backend.GPU()`, `vision_backend=Backend.GPU()`) on the Metal GPU,
- the `gemma-4-E4B-it.litertlm` bundle from [`litert-community/gemma-4-E4B-it-litert-lm`](https://huggingface.co/litert-community/gemma-4-E4B-it-litert-lm),
- greedy decoding (`temperature=0`, at most 60 output tokens per turn).

> [!NOTE]
> The laptop was away from its home Wi-Fi during this capture, so the paired Hue bridge timed out cleanly and the `Lights` changes went to Gembassy's in-memory simulated bulbs. The bundled `sample_frames/` PNGs were refreshed to higher-detail artwork of the same scene after this capture. Latency is model generation time per turn; your numbers will differ.

The resident's name was set to Ben for these runs, which is why Host replies "Got it, Ben". Setting `GEMBASSY_RESIDENT_NAME=Ben` produces the same prompts; with the variable unset, the prompts say "the resident" instead.

### Scene 1: cross-domain coordination (`call_at_3`)

It is 2:41 pm. You send one message:

> **You:** Big video call at 3. Nothing can go wrong 😬

No single agent has the whole picture, so each adds what its own data shows (5.31 s for all five turns). The logs record the replies; the last column is what Gembassy's code does with each verbatim reply (a replay test in [`tests/test_council_and_scenarios.py`](../tests/test_council_and_scenarios.py) checks this):

| Turn | Agent | Sees only | Verbatim Gemma 4 E4B reply | Latency | What the code does with the reply |
| :---: | :--- | :--- | :--- | :---: | :--- |
| 1 | **Host** | Calendar, who is home | *"Got it, Ben. Just a heads up, you've got that big call from 3-4. Anyone else see anything blocking that?"* | 0.94 s | – |
| 2 | **Security** | Doors, alarm, Wi-Fi | *"Hey, the living room console is hogging all the bandwidth right now. I'm pausing that download so your call won't lag."* | 1.04 s | Sets the simulated `network` field to "Living-room console 96 GB update PAUSED until 4:00 pm" |
| 3 | **Energy** | Appliances, tariff | *"I've moved the washer spin to after 7pm so it doesn't run during your call or on the expensive daytime rate."* | 0.99 s | Sets the simulated `appliances` field to "Washer in utility room: spin moved from 3:12 pm to 7:00 pm (off-peak)" |
| 4 | **Weather** | Forecast, sun angle | *"Heads up, the afternoon sun is gonna shine right into the south office window around 3pm."* | 1.23 s | – (the blinds aren't motorised) |
| 5 | **Lights** | Bulb states | *"I'm switching the office lights to full daylight for your call."* | 1.11 s | Parses "full daylight" and sets Office Desks and Office Bed to 100% at 6500 K (simulated bulbs in this run) |

### Scene 2: relevance gating (`bedtime`)

Later that night:

> **You:** Going to bed. Shut everything down.

Only agents with something to add speak (3.24 s for all five turns):

| Turn | Agent | Decision | Verbatim Gemma 4 E4B reply | Latency |
| :---: | :--- | :---: | :--- | :---: |
| 1 | **Host** | Speaks | *"Got it, Ben. Just checking, is there anything blocking the 9:30 am meeting tomorrow?"* | 0.75 s |
| 2 | **Security** | Speaks | *"Hey, the front door is still unlocked."* | 0.70 s |
| 3 | **Energy** | `PASS` | `PASS` | 0.57 s |
| 4 | **Weather** | `PASS` | `PASS` | 0.56 s |
| 5 | **Lights** | Speaks | *"Turning all indoor lights off for bedtime."* | 0.67 s |

Security flagged the unlocked door but did not say it was locking it, so Gembassy's code leaves the simulated lock state unchanged. It parses Lights' reply as "off". (Both checked by the same replay test.)

### Scene 3: local camera skill (`side_gate`)

`gembassy watch` ran the built-in `side_gate_camera` skill on the **five bundled 640x360 sample frames** ([`src/gembassy/assets/sample_frames/`](../src/gembassy/assets/sample_frames/)). Gemma described the frames locally in 4.22 s (64.2 tok/s):

> *"A person is walking through the open gate, carrying a blue ball. No other people are visible in the frame."*

The council then ran with that description in Security's private data (3.75 s across all six turns):

| Agent | Verbatim Gemma 4 E4B reply | Latency |
| :--- | :--- | :---: |
| **Host** | *"Got it, Ben. Anyone see anything blocking the side gate?"* | 0.61 s |
| **Security** | *"Hey, someone's walking through the side gate with a blue ball."* | 0.77 s |
| **Energy**, **Weather**, **Lights** | `PASS` | 0.56 s each |
| **Host** (follow-up) | *"Looks like it's just someone heading out for Yoga at 6:30 pm."* | 0.70 s |

The household calendar in this scenario has "6:30–7:30 pm: Yoga". Only Host can see it.

To record your own runs, add `--export-log run.json` to any `chat` or `watch` command.

---

## Measurements

Every figure below comes from the three run logs above (Apple M5 Pro, `litert-lm` 0.18.1, Metal GPU), except where the Source column notes an OS-level measurement from the same session. These are not formal benchmarks: there were 16 council turns on one machine.

| Metric | Value | Source |
| :--- | :--- | :--- |
| `.litertlm` bundle on disk | **3.66 GB** (3.41 GiB; 3,659,530,240 bytes) | File size of `gemma-4-E4B-it.litertlm` in the [Hugging Face repo](https://huggingface.co/litert-community/gemma-4-E4B-it-litert-lm/tree/main) |
| Spoken turn latency | **0.86 s** mean, 0.77 s median (0.61–1.23 s) | 11 spoken turns |
| `PASS` turn latency | **0.56 s** mean (0.56–0.57 s) | 5 `PASS` turns |
| Decode speed | **64.4 tok/s** mean (61.6–66.5 tok/s) | Per-turn `tok_sec`, all 16 turns |
| Time to first token | **562 ms** mean (409–916 ms) | Per-turn `ttft_ms`, all 16 turns; prompts were 317–594 tokens |
| Camera description | **4.22 s** for 5 frames at 640x360 (64.2 tok/s) | `side_gate` log on the five bundled `sample_frames/` PNGs |
| Unified memory in use | **3.5–3.9 GB** (3.28–3.62 GiB) | `ioreg -r -c IOAccelerator` `"In use system memory"` delta plus process RSS on the shared multimodal `Engine` (3.89 GB after text warmup; 3.52 GB after 5-frame vision) |

To measure on your own hardware:

```bash
gembassy chat --backend litert --scenario call_at_3 \
  --message "Big video call at 3. Nothing can go wrong" --export-log call_at_3.json
gembassy benchmark --backend litert --iterations 3 --export-log benchmark.json
```
