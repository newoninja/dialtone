"""Running a call and measuring what the caller experienced.

Three numbers come out of this, and each is defined against the audio rather
than against anything the agent reports about itself:

- **Response latency** — from the last sample of the caller's speech to the
  first sample of the agent's. Measured from the true end of speech, which the
  scenario knows by construction, not from when the caller simulator stopped
  writing to the buffer.

- **Barge-in latency** — from the caller starting to talk over the agent to the
  agent's audio actually stopping. Not to when it decided to stop. The caller
  hears playback, not decisions.

- **Interruption handling** — whether the agent stopped at all, and whether it
  came back afterwards. An agent that stops and then goes silent forever has
  technically supported barge-in and has still lost the call.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .agent import VoiceAgent
from .audio import SAMPLE_RATE
from .impair import ImpairmentReport, NetworkProfile, PROFILES, apply_network
from .scenarios import Scenario
from .timing import align, energy_db


@dataclass
class CallResult:
    """What happened on one call."""

    scenario: str
    profile: str
    sample_rate: int

    #: End of caller speech to first agent audio, in ms. None if silent.
    response_latency_ms: Optional[float]
    #: Caller starting to talk over to agent audio stopping, in ms.
    barge_in_latency_ms: Optional[float]
    #: True when the scenario contained a barge-in.
    barge_in_attempted: bool
    #: True when the agent stopped within the allowed window.
    barge_in_honoured: bool
    #: True when the agent spoke again after being interrupted.
    recovered_after_interruption: bool

    agent_speech_seconds: float
    network: ImpairmentReport
    #: Set when a measurement could not be trusted, with the reason.
    warning: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.warning is None


def _first_active_sample(
    audio: np.ndarray, sample_rate: int, threshold_db: float = 16.0
) -> Optional[int]:
    """First sample where audio rises above its own noise floor."""
    frame = max(1, int(sample_rate * 0.005))
    usable = (len(audio) // frame) * frame
    if usable < frame * 3:
        return None

    frames = audio[:usable].reshape(-1, frame)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    with np.errstate(divide="ignore"):
        levels = 20 * np.log10(np.maximum(rms, 1e-9))

    floor = float(np.percentile(levels, 10))
    active = np.where(levels > floor + threshold_db)[0]
    return int(active[0]) * frame if len(active) else None


def _last_active_sample(
    audio: np.ndarray, sample_rate: int, from_sample: int, threshold_db: float = 16.0
) -> Optional[int]:
    """Last sample of continuous activity starting at or after `from_sample`."""
    frame = max(1, int(sample_rate * 0.005))
    usable = (len(audio) // frame) * frame
    if usable < frame * 3:
        return None

    frames = audio[:usable].reshape(-1, frame)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    with np.errstate(divide="ignore"):
        levels = 20 * np.log10(np.maximum(rms, 1e-9))

    floor = float(np.percentile(levels, 10))
    active = levels > floor + threshold_db

    start_frame = from_sample // frame
    if start_frame >= len(active):
        return None

    # A turn is not over at the first quiet frame. Synthesised and real speech
    # both have gaps between syllables — 50ms here — and treating one of those
    # as the end of the turn reports the agent stopping at its first pause,
    # which made every barge-in measurement land before the interruption even
    # happened. The tolerance has to exceed an intra-turn gap and stay well
    # under the silence between turns.
    gap_tolerance = max(1, int(0.150 * sample_rate) // frame)

    last = None
    for f in range(start_frame, len(active)):
        if active[f]:
            last = f
        elif last is not None and f - last > gap_tolerance:
            break
    return (last + 1) * frame if last is not None else None


def run_call(
    agent: VoiceAgent,
    scenario: Scenario,
    profile: NetworkProfile = PROFILES["perfect"],
    seed: int = 0,
) -> CallResult:
    """Place one call and measure it."""
    sample_rate = scenario.sample_rate
    caller_audio = scenario.caller_audio

    # Caller audio crosses the network on the way in.
    impaired, network = apply_network(caller_audio, sample_rate, profile, seed=seed)

    agent.reset()
    agent_audio = agent.process(impaired)

    # And the agent's audio crosses it on the way back. Both legs count: the
    # caller waits for the round trip, not for half of it.
    agent_heard, return_report = apply_network(agent_audio, sample_rate, profile, seed=seed + 1)
    network.delays_ms.extend(return_report.delays_ms)

    warning: Optional[str] = None

    # ── Response latency, from the scenario's known end of speech.
    first_agent = _first_active_sample(agent_heard, sample_rate)
    response_latency_ms: Optional[float] = None
    if first_agent is None:
        warning = "agent produced no audio"
    else:
        delta = first_agent - scenario.end_of_speech
        if delta < 0:
            warning = "cut the caller off mid-turn"
        response_latency_ms = delta / sample_rate * 1000.0

    # ── Barge-in.
    barge_in_latency_ms: Optional[float] = None
    barge_in_honoured = False
    recovered = False

    if scenario.barge_in_at is not None and first_agent is not None:
        stop = _last_active_sample(agent_heard, sample_rate, from_sample=first_agent)
        if stop is not None and stop > scenario.barge_in_at:
            barge_in_latency_ms = (stop - scenario.barge_in_at) / sample_rate * 1000.0
            # An agent that "stops" a second and a half later has not stopped;
            # it has finished. Only a prompt stop counts as honouring barge-in.
            barge_in_honoured = barge_in_latency_ms <= 800.0
        elif stop is not None:
            # Playback ended before the caller even interrupted: the scenario
            # did not overlap, so there is nothing to measure.
            warning = warning or "barge-in did not overlap agent speech"

        if stop is not None:
            later = _first_active_sample(agent_heard[stop + int(0.2 * sample_rate) :], sample_rate)
            recovered = later is not None

    agent_speech_seconds = float(np.sum(np.abs(agent_heard) > 1e-4)) / sample_rate

    return CallResult(
        scenario=scenario.name,
        profile=profile.name,
        sample_rate=sample_rate,
        response_latency_ms=response_latency_ms,
        barge_in_latency_ms=barge_in_latency_ms,
        barge_in_attempted=scenario.barge_in_at is not None,
        barge_in_honoured=barge_in_honoured,
        recovered_after_interruption=recovered,
        agent_speech_seconds=agent_speech_seconds,
        network=network,
        warning=warning,
    )


@dataclass
class Summary:
    """Aggregated results across many calls."""

    label: str
    results: List[CallResult]

    def _latencies(self) -> np.ndarray:
        values = [
            r.response_latency_ms
            for r in self.results
            if r.response_latency_ms is not None and r.ok
        ]
        return np.array(values, dtype=np.float64)

    def _barge_ins(self) -> np.ndarray:
        values = [
            r.barge_in_latency_ms
            for r in self.results
            if r.barge_in_latency_ms is not None
        ]
        return np.array(values, dtype=np.float64)

    @property
    def calls(self) -> int:
        return len(self.results)

    def percentile(self, p: float) -> Optional[float]:
        values = self._latencies()
        return float(np.percentile(values, p)) if len(values) else None

    @property
    def p50(self) -> Optional[float]:
        return self.percentile(50)

    @property
    def p95(self) -> Optional[float]:
        return self.percentile(95)

    @property
    def barge_in_p50(self) -> Optional[float]:
        values = self._barge_ins()
        return float(np.percentile(values, 50)) if len(values) else None

    @property
    def barge_in_p95(self) -> Optional[float]:
        values = self._barge_ins()
        return float(np.percentile(values, 95)) if len(values) else None

    @property
    def barge_in_success_rate(self) -> Optional[float]:
        attempted = [r for r in self.results if r.barge_in_attempted]
        if not attempted:
            return None
        return sum(1 for r in attempted if r.barge_in_honoured) / len(attempted)

    @property
    def silent_calls(self) -> int:
        return sum(1 for r in self.results if r.response_latency_ms is None)


def run_suite(
    agent: VoiceAgent,
    scenarios: List[Scenario],
    profiles: Optional[List[NetworkProfile]] = None,
    repeats: int = 5,
    label: str = "agent",
) -> Summary:
    """Run every scenario against every profile, `repeats` times each.

    Repeats use different seeds, so each one is a different draw of jitter and
    loss. A single call tells you almost nothing about a system whose behaviour
    depends on packet timing.
    """
    profiles = profiles or [PROFILES["perfect"]]
    results: List[CallResult] = []

    for scenario in scenarios:
        for profile in profiles:
            for repeat in range(repeats):
                results.append(
                    run_call(agent, scenario, profile, seed=hash((scenario.name, profile.name, repeat)) % 2**31)
                )

    return Summary(label=label, results=results)
