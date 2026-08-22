"""dialtone — a latency harness for voice agents that measures the audio.

Every vendor publishes a latency number. Every one is measured differently and
none include the phone network. dialtone records what it sent and what came
back and recovers the timing from the audio itself, which is a measurement
rather than a report — and the only kind that survives being compared across
vendors.
"""

from .audio import SAMPLE_RATE, Utterance, chirp, mix, noise, place, syllable, utterance
from .agent import AgentTurn, NoBargeInAgent, SimulatedAgent, VoiceAgent
from .harness import CallResult, Summary, run_call, run_suite
from .impair import ImpairmentReport, NetworkProfile, PROFILES, apply_network
from .scenarios import (
    Scenario,
    all_scenarios,
    answering_machine,
    hello_hello,
    interrupts_agent,
    noisy_jobsite,
    phone_number_in_chunks,
    plain_request,
)
from .timing import (
    Alignment,
    align,
    energy_db,
    find_speech_bounds,
    normalised_cross_correlation,
)

__version__ = "0.1.0"

__all__ = [
    "SAMPLE_RATE", "Utterance", "chirp", "mix", "noise", "place", "syllable", "utterance",
    "AgentTurn", "NoBargeInAgent", "SimulatedAgent", "VoiceAgent",
    "CallResult", "Summary", "run_call", "run_suite",
    "ImpairmentReport", "NetworkProfile", "PROFILES", "apply_network",
    "Scenario", "all_scenarios", "answering_machine", "hello_hello", "interrupts_agent",
    "noisy_jobsite", "phone_number_in_chunks", "plain_request",
    "Alignment", "align", "energy_db", "find_speech_bounds", "normalised_cross_correlation",
]
