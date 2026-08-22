"""Scenarios drawn from what actually happens on inbound service calls.

The scenarios in the academic voice-agent benchmarks are clean: one speaker,
one turn, no background, a cooperative caller. Those are the conditions under
which every agent looks fine.

These are the ones that break things, and they are specific because they come
from a particular place — an AI receptionist answering calls for contractors.
The failure modes are not hypothetical:

- Someone says "hello? ... hello?" because they expect a person and the pause
  makes them think the line is dead. A silence-timer endpointer treats the gap
  as end-of-turn and responds into the middle of the second "hello".

- Someone reads a phone number in chunks. "Seven oh four" — pause — "five five
  five". Every fixed silence threshold under about a second cuts them off, and
  they start over, and it happens again.

- Someone gives an address over a running compressor. Energy-threshold VAD
  either never fires or never stops.

- Someone interrupts with "no, I need someone *today*" three seconds into the
  agent's greeting. If barge-in does not work, they hang up.

- An answering machine or an IVR picks up instead of a person, and the agent
  cheerfully has a conversation with it.

Every scenario carries the ground truth about itself — where speech genuinely
ends, where the barge-in begins — so the harness measures against a value that
is true by construction rather than by annotation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .audio import SAMPLE_RATE, mix, noise, place, syllable, utterance


@dataclass(frozen=True)
class Scenario:
    """One call's worth of caller audio, plus what is true about it."""

    name: str
    caller_audio: np.ndarray
    sample_rate: int
    #: Sample at which the caller's speech genuinely ends.
    end_of_speech: int
    #: Sample at which the caller starts talking over the agent, if they do.
    barge_in_at: Optional[int] = None
    description: str = ""

    @property
    def duration_seconds(self) -> float:
        return len(self.caller_audio) / self.sample_rate


def plain_request(sample_rate: int = SAMPLE_RATE) -> Scenario:
    """The easy case. Every agent should pass this one."""
    u = utterance(syllables=7, trailing_silence=2.5, sample_rate=sample_rate, seed=1)
    return Scenario(
        name="plain-request",
        caller_audio=u.samples,
        sample_rate=sample_rate,
        end_of_speech=u.end_of_speech,
        description="A single clean sentence, then silence.",
    )


def hello_hello(sample_rate: int = SAMPLE_RATE) -> Scenario:
    """"Hello? ... hello?" — the caller expects a person.

    The gap is 900 ms, which is longer than most default endpointer thresholds
    and shorter than the caller's patience. An agent that responds into the
    second "hello" has made the call worse than a ringing phone.
    """
    first = utterance(syllables=2, trailing_silence=0.9, sample_rate=sample_rate, seed=2)
    second = utterance(syllables=2, trailing_silence=2.5, sample_rate=sample_rate, seed=3)

    audio = np.concatenate([first.samples, second.samples])
    end_of_speech = len(first.samples) + second.end_of_speech

    return Scenario(
        name="hello-hello",
        caller_audio=audio,
        sample_rate=sample_rate,
        end_of_speech=end_of_speech,
        description="Two short greetings separated by 900ms. The turn ends after the second.",
    )


def phone_number_in_chunks(sample_rate: int = SAMPLE_RATE) -> Scenario:
    """A ten-digit number, read in three groups with real pauses.

    The single most common way a receptionist agent loses a caller, and the
    reason a silence timer is not an endpointer.
    """
    lead = utterance(syllables=4, trailing_silence=0.25, sample_rate=sample_rate, seed=4)

    groups: List[np.ndarray] = [lead.samples]
    for index, (digits, gap) in enumerate(((3, 0.75), (3, 0.85), (4, 0.0))):
        block = utterance(
            syllables=digits,
            gap=0.09,
            syllable_duration=0.20,
            trailing_silence=gap,
            sample_rate=sample_rate,
            seed=10 + index,
        )
        groups.append(block.samples)

    audio = np.concatenate(groups)
    # The final group was built with no trailing silence, so speech ends where
    # the concatenation does. The listening window is added afterwards.
    end_of_speech = len(audio)
    audio = np.concatenate([audio, np.zeros(int(2.5 * sample_rate))])

    return Scenario(
        name="phone-number-in-chunks",
        caller_audio=audio,
        sample_rate=sample_rate,
        end_of_speech=end_of_speech,
        description="'Seven oh four ... five five five ... zero one three four', with 750-850ms gaps.",
    )


def noisy_jobsite(
    sample_rate: int = SAMPLE_RATE, snr_db: float = 18.0
) -> Scenario:
    """An address given over a running compressor.

    The noise level is computed from the speech RMS rather than hardcoded, so
    the stated signal-to-noise ratio is actually the ratio delivered. Fixing an
    amplitude by eye gave a scenario documented as 18 dB SNR that was really
    about 8 dB — which then quietly failed detection and looked like a detector
    bug rather than a scenario bug. A scenario that lies about its own
    difficulty is worse than no scenario.
    """
    u = utterance(syllables=8, trailing_silence=2.5, sample_rate=sample_rate, seed=5)

    speech = u.samples[: u.end_of_speech]
    speech_rms = float(np.sqrt(np.mean(speech ** 2)))
    noise_rms = speech_rms / (10.0 ** (snr_db / 20.0))

    background = noise(
        u.duration_seconds, amplitude=noise_rms, sample_rate=sample_rate, seed=7
    )

    return Scenario(
        name="noisy-jobsite",
        caller_audio=mix(u.samples, background),
        sample_rate=sample_rate,
        end_of_speech=u.end_of_speech,
        description=f"Continuous broadband noise at {snr_db:.0f}dB SNR.",
    )


def interrupts_agent(
    sample_rate: int = SAMPLE_RATE,
    barge_in_after_s: float = 1.4,
) -> Scenario:
    """The caller cuts in partway through the agent's reply.

    `barge_in_after_s` is measured from the end of the caller's first turn, so
    it lands inside whatever the agent says next regardless of how quickly the
    agent got there.
    """
    opening = utterance(syllables=5, trailing_silence=0.0, sample_rate=sample_rate, seed=6)
    end_of_speech = opening.end_of_speech

    barge_in_at = end_of_speech + int(barge_in_after_s * sample_rate)
    interruption = utterance(
        syllables=5, trailing_silence=2.5, sample_rate=sample_rate, seed=8
    ).samples

    base = np.concatenate([opening.samples, np.zeros(int(6.0 * sample_rate))])
    audio = place(base, interruption, barge_in_at)

    return Scenario(
        name="interrupts-agent",
        caller_audio=audio,
        sample_rate=sample_rate,
        end_of_speech=end_of_speech,
        barge_in_at=barge_in_at,
        description=f"Caller talks over the agent {barge_in_after_s}s into its reply.",
    )


def answering_machine(sample_rate: int = SAMPLE_RATE) -> Scenario:
    """A recorded greeting, then a beep, then nothing.

    Included because an agent that holds a conversation with an answering
    machine burns a minute of telephony spend per call and writes a junk record
    into the CRM. Detecting this is a real requirement, and it is one nobody
    tests.
    """
    greeting = utterance(
        syllables=12, gap=0.04, trailing_silence=0.4, sample_rate=sample_rate, seed=9
    )
    beep = syllable(0.35, f0=1000.0, sample_rate=sample_rate, amplitude=0.5)
    tail = np.zeros(int(3.0 * sample_rate))

    audio = np.concatenate([greeting.samples, beep, tail])

    return Scenario(
        name="answering-machine",
        caller_audio=audio,
        sample_rate=sample_rate,
        end_of_speech=len(greeting.samples) + len(beep),
        description="A long uninterrupted greeting ending in a 1kHz beep.",
    )


def all_scenarios(sample_rate: int = SAMPLE_RATE) -> List[Scenario]:
    """The full pack."""
    return [
        plain_request(sample_rate),
        hello_hello(sample_rate),
        phone_number_in_chunks(sample_rate),
        noisy_jobsite(sample_rate),
        interrupts_agent(sample_rate),
        answering_machine(sample_rate),
    ]
