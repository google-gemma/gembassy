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

"""Local LLM Latency & Throughput Benchmark Suite for Gembassy."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from gembassy.engine.hardware import detect_system_info
from gembassy.engine.llm_runner import BaseLLMRunner, LLMResponse, resolve_runner

BENCHMARK_PROMPTS: List[Dict[str, str]] = [
    {
        "name": "Host Turn (3 pm Call Opening)",
        "system_prompt": (
            "You are Host, who runs the household group chat. "
            "PRIVATE DATA ONLY YOU CAN SEE:\n- calendar: 3:00–4:00 pm: Big video call\n"
            "Write in plain casual English under 20 words."
        ),
        "prompt": (
            "This is the household group chat so far:\n\n"
            "Resident: Big video call at 3. Nothing can go wrong\n\n"
            "You are Host. Acknowledge the call window and ask the house agents to check their areas."
        ),
    },
    {
        "name": "Energy Turn (Appliance & Tariff Check)",
        "system_prompt": (
            "You are Energy, looking after appliances and electricity tariffs. "
            "PRIVATE DATA ONLY YOU CAN SEE:\n"
            "- appliances: Washer in utility room (behind office wall): high-speed spin at 3:12 pm\n"
            "- tariff: Standard daytime 22p/kWh until 7:00 pm; off-peak 11p/kWh from 7:00 pm\n"
            "Write in plain casual English under 25 words."
        ),
        "prompt": (
            "This is the household group chat so far:\n\n"
            "Resident: Big video call at 3. Nothing can go wrong\n"
            "Host: Your call's 3:00 to 4:00. Anything in the way?\n\n"
            "You are Energy. Flag any scheduled noise or tariff move in one concise message."
        ),
    },
    {
        "name": "Relevance Gate (`PASS` Decision)",
        "system_prompt": (
            "You are Weather, looking after the forecast and sun position. "
            "PRIVATE DATA ONLY YOU CAN SEE:\n- weather: Calm clear night, 8C, no rain expected\n"
            "Reply with exactly PASS if nothing in your area is relevant."
        ),
        "prompt": (
            "This is the household group chat so far:\n\n"
            "Resident: Going to bed. Shut everything down.\n\n"
            "You are Weather. Reply with one short message if relevant, or reply with exactly: PASS"
        ),
    },
]


def run_benchmark(
    runner: Optional[BaseLLMRunner] = None,
    backend: str = "auto",
    model_name: Optional[str] = None,
    api_base: Optional[str] = None,
    iterations: int = 3,
) -> Dict[str, Any]:
    """Run the standard 3-turn benchmark suite and return structured timing metrics."""
    owns_runner = runner is None
    active_runner = runner or resolve_runner(
        backend=backend,
        model_name=model_name,
        api_base=api_base,
    )
    try:
        warmup_sec = active_runner.warmup()
        sys_info = detect_system_info(probe_ollama=False)

        cases: List[Dict[str, Any]] = []
        for item in BENCHMARK_PROMPTS:
            ttfts: List[float] = []
            tok_secs: List[float] = []
            totals: List[float] = []
            tokens_out: List[int] = []
            last_reply = ""

            for _ in range(max(iterations, 1)):
                resp: LLMResponse = active_runner.generate(
                    prompt=item["prompt"],
                    system_prompt=item["system_prompt"],
                )
                ttfts.append(resp.time_to_first_token_sec)
                tok_secs.append(resp.tokens_per_second)
                totals.append(resp.total_generation_time_sec)
                tokens_out.append(resp.completion_tokens)
                last_reply = resp.content.strip()

            count = len(totals)
            cases.append(
                {
                    "test_case": item["name"],
                    "avg_ttft_ms": round((sum(ttfts) / count) * 1000, 1),
                    "avg_tok_sec": round(sum(tok_secs) / count, 1),
                    "avg_total_time_sec": round(sum(totals) / count, 3),
                    "avg_tokens": round(sum(tokens_out) / count, 1),
                    "sample_reply": last_reply,
                    "model_name": active_runner.model_name,
                    "backend": active_runner.backend_name,
                    "is_simulated": active_runner.is_simulated,
                }
            )

        return {
            "system": sys_info.to_dict(),
            "backend": active_runner.backend_name,
            "model_name": active_runner.model_name,
            "is_simulated": active_runner.is_simulated,
            "warmup_sec": round(warmup_sec, 3),
            "iterations": max(iterations, 1),
            "results": cases,
        }
    finally:
        if owns_runner:
            active_runner.close()
