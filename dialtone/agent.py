"""The boundary between the harness and the thing being measured.

An agent under test is anything that consumes caller audio and produces agent
audio. That is the only assumption dialtone makes, and it is deliberately the
weakest one available — a Pipecat pipeline, a LiveKit worker, a Twilio media
stream, a vendor's hosted endpoint and a local prototype all fit behind it.

`SimulatedAgent` is a reference implementation with knobs for the behaviours
that actually differentiate voice stacks: how long the endpointer waits, how
long the model takes to think, whether barge-in is supported at all, and how
long it takes to stop talking once it notices.

It exists for two reasons. It makes the test suite run without a network or an
API key, and — more usefully — it is a control. If the harness cannot recover a
latency that was injected on purpose, to the millisecond, then no number it
reports about a real vendor means anything. Several of the tests are exactly
that check.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Protocol

import numpy as np

from .audio import SAMPLE_RATE, syllable
from .timing import energy_db


@dataclass
class AgentTurn:
    """One thing the agent said."""

    #: Sample index, on the harness clock, at which audio began.
    start_sample: int
    samples: np.ndarray
    #: Set when the turn was cut short by the caller talking over it.
    interrupted_at: Optional[int] = None


class VoiceAgent(Protocol):
    """What dialtone needs from an agent under test."""

    sample_rate: int

    def reset(self) -> None:
        """Prepare for a new call."""
        ...

    def process(self, caller_audio: np.ndarray) -> np.ndarray:
        """Consume a whole call's caller audio, return the agent's audio.

        Returned audio is on the same timeline as the input: sample `i` of the
        output is what the caller heard at the moment they were producing
        sample `i` of the input.
        """
        ...


@dataclass
class SimulatedAgent:
    """A configurable stand-in for a real voice stack."""

    #: Silence the endpointer waits for before deciding the turn is over.
    endpoint_delay_ms: float = 700.0
    #: Time from that decision to the first sample of audio: LLM plus TTS.
    think_ms: float = 350.0
    #: How long the agent's reply runs.
    response_duration_s: float = 2.5
    #: Whether the agent can be interrupted at all. False is a phone tree.
    supports_barge_in: bool = True
    #: Time from the caller starting to talk over to playback actually
    #: stopping. The number that decides whether barge-in feels real.
    barge_in_stop_ms: float = 120.0
    #: How far above the noise floor caller audio must sit to register.
    vad_threshold_db: float = 16.0
    sample_rate: int = SAMPLE_RATE

    turns: List[AgentTurn] = field(default_factory=list)

    def reset(self) -> None:
        self.turns = []

    def process(self, caller_audio: np.ndarray) -> np.ndarray:
        caller_audio = np.asarray(caller_audio, dtype=np.float64)
        out = np.zeros(len(caller_audio))
        self.turns = []

        frame = max(1, int(self.sample_rate * 0.01))  # 10 ms
        speaking = self._frame_activity(caller_audio, frame)
        if speaking is None:
            return out

        endpoint_frames = max(1, int(self.endpoint_delay_ms / 10.0))
        think_samples = int(self.think_ms * self.sample_rate / 1000.0)
        response = self._make_response()
        stop_samples = int(self.barge_in_stop_ms * self.sample_rate / 1000.0)

        silence_run = 0
        heard_speech = False
        index = 0

        while index < len(speaking):
            if speaking[index]:
                heard_speech = True
                silence_run = 0
                index += 1
                continue

            silence_run += 1
            if not heard_speech or silence_run < endpoint_frames:
                index += 1
                continue

            # ── Endpoint fired. Speak.
            start = (index + 1) * frame + think_samples
            if start >= len(out):
                break

            end = min(len(out), start + len(response))
            spoken = response[: end - start]

            # Look for the caller talking over this turn.
            interrupted_at: Optional[int] = None
            if self.supports_barge_in:
                first_frame = start // frame
                last_frame = min(len(speaking), end // frame)
                for f in range(first_frame, last_frame):
                    if speaking[f]:
                        interrupted_at = f * frame + stop_samples
                        break

            if interrupted_at is not None and interrupted_at < end:
                spoken = response[: max(0, interrupted_at - start)]
                end = start + len(spoken)

            out[start : start + len(spoken)] += spoken
            self.turns.append(
                AgentTurn(start_sample=start, samples=spoken, interrupted_at=interrupted_at)
            )

            # Resume listening after this turn.
            heard_speech = False
            silence_run = 0
            index = max(index + 1, end // frame)

        return out

    def _frame_activity(self, audio: np.ndarray, frame: int) -> Optional[np.ndarray]:
        """Per-frame speech decision, against an estimated noise floor."""
        usable = (len(audio) // frame) * frame
        if usable < frame * 3:
            return None

        frames = audio[:usable].reshape(-1, frame)
        rms = np.sqrt(np.mean(frames ** 2, axis=1))
        with np.errstate(divide="ignore"):
            levels = 20 * np.log10(np.maximum(rms, 1e-9))

        floor = float(np.percentile(levels, 20))
        return levels > (floor + self.vad_threshold_db)

    def _make_response(self) -> np.ndarray:
        """The agent's reply: a few syllables at a distinct pitch.

        Deliberately a different fundamental from the caller, so that when both
        are present in the same recording the harness can tell them apart.
        """
        parts = []
        remaining = self.response_duration_s
        index = 0
        while remaining > 0:
            length = min(0.18, remaining)
            parts.append(syllable(length, f0=205.0 + (index % 3) * 12, sample_rate=self.sample_rate))
            parts.append(np.zeros(int(0.05 * self.sample_rate)))
            remaining -= length + 0.05
            index += 1
        return np.concatenate(parts) if parts else np.zeros(0)


@dataclass
class NoBargeInAgent(SimulatedAgent):
    """An agent that talks over the caller. A phone tree with a nicer voice."""

    supports_barge_in: bool = False
