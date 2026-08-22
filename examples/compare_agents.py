"""Four agent configurations, six scenarios, four network profiles.

Every configuration here is a plausible real design decision, and each one is
fine on the easy scenario and fails somewhere else. That is the point of the
harness: a single clean measurement in a quiet room tells you almost nothing.

Run me:  python examples/compare_agents.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dialtone import (  # noqa: E402
    PROFILES,
    NoBargeInAgent,
    SimulatedAgent,
    all_scenarios,
    run_call,
    run_suite,
)

DIM = "\x1b[2m"
BOLD = "\x1b[1m"
RESET = "\x1b[0m"
GREEN = "\x1b[32m"
RED = "\x1b[31m"
YELLOW = "\x1b[33m"


def dim(s: str) -> str:
    return f"{DIM}{s}{RESET}"


CONTENDERS = [
    (
        "snappy",
        SimulatedAgent(endpoint_delay_ms=400, think_ms=180, response_duration_s=4.0,
                       barge_in_stop_ms=90),
        "Fast endpointer, fast barge-in. Feels great until someone pauses.",
    ),
    (
        "balanced",
        SimulatedAgent(endpoint_delay_ms=800, think_ms=300, response_duration_s=4.0,
                       barge_in_stop_ms=150),
        "The usual defaults.",
    ),
    (
        "patient",
        SimulatedAgent(endpoint_delay_ms=1300, think_ms=300, response_duration_s=4.0,
                       barge_in_stop_ms=150),
        "Waits long enough for a chunked phone number. Feels slow on 'yes'.",
    ),
    (
        "phone-tree",
        NoBargeInAgent(endpoint_delay_ms=800, think_ms=300, response_duration_s=4.0),
        "Cannot be interrupted.",
    ),
]

PROFILE_SET = [PROFILES["perfect"], PROFILES["lte"], PROFILES["poor-mobile"],
               PROFILES["bluetooth-car"]]

print()
print(f"  {BOLD}dialtone{RESET}{dim('  4 agents · 6 scenarios · 4 network profiles · 5 runs each')}")
print(dim("  ─────────────────────────────────────────────────────────────────────"))
print()
print(dim("  agent          p50      p95    barge-in p50   barge-in success   cut off"))
print()

scenarios = all_scenarios()

for name, agent, note in CONTENDERS:
    summary = run_suite(agent, scenarios, PROFILE_SET, repeats=5, label=name)

    p50 = f"{summary.p50:.0f}ms" if summary.p50 else "—"
    p95 = f"{summary.p95:.0f}ms" if summary.p95 else "—"
    bi = f"{summary.barge_in_p50:.0f}ms" if summary.barge_in_p50 else "—"

    rate = summary.barge_in_success_rate
    if rate is None:
        rate_text = "—"
    elif rate >= 0.9:
        rate_text = f"{GREEN}{rate * 100:.0f}%{RESET}"
    elif rate >= 0.5:
        rate_text = f"{YELLOW}{rate * 100:.0f}%{RESET}"
    else:
        rate_text = f"{RED}{rate * 100:.0f}%{RESET}"

    # Calls where the agent spoke before the caller had finished.
    cut_off = sum(1 for r in summary.results if r.warning and "cut the caller off" in r.warning)
    cut_text = f"{RED}{cut_off}{RESET}" if cut_off else f"{GREEN}0{RESET}"

    print(
        f"  {name:<12} {p50:>7}  {p95:>7}    {bi:>10}   {rate_text:>22}   {cut_text:>14}"
    )

print()
print(dim("  'cut off' counts calls where the agent started talking before the"))
print(dim("  caller had finished — the failure that makes people hang up."))
print()

# ── Per-scenario detail for the two most interesting contenders.
print(dim("  ─────────────────────────────────────────────────────────────────────"))
print()
print(f"  {BOLD}Where each one breaks{RESET}   " + dim("(perfect network, so this is the agent, not the line)"))
print()

for name, agent, note in CONTENDERS:
    print(f"  {BOLD}{name}{RESET}  {dim(note)}")
    for scenario in scenarios:
        result = run_call(agent, scenario, PROFILES["perfect"])
        if result.warning:
            verdict = f"{RED}{result.warning}{RESET}"
        elif result.barge_in_attempted and not result.barge_in_honoured:
            verdict = f"{RED}talked over the caller{RESET}"
        elif result.response_latency_ms is not None:
            latency = result.response_latency_ms
            colour = GREEN if latency < 1200 else YELLOW if latency < 2000 else RED
            verdict = f"{colour}{latency:.0f}ms{RESET}"
        else:
            verdict = f"{RED}silent{RESET}"
        print(f"      {scenario.name:<26} {verdict}")
    print()
