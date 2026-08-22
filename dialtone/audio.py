"""Speech-like test signals.

Real recordings would be better and are not usable here: they cannot be checked
into a repository at any reasonable size, they carry licensing and consent
problems, and — the point that actually decides it — a synthesised utterance
has a known ground truth. The exact sample at which the last word ends is a
number this module chose, so the harness can be validated against a value that
is true by construction rather than by someone's annotation.

The signals are not speech and are not trying to be. They need three properties
and have them: energy concentrated in harmonics so a voice-activity detector
treats them as voiced, an amplitude envelope with syllable structure so an
endpointer sees something to endpoint, and a broadband sweep available for
alignment, because a periodic signal correlates with itself at every multiple
of its period and would make the timing measurement ambiguous.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

SAMPLE_RATE = 8000  # narrowband, because that is what a phone call is


@dataclass(frozen=True)
class Utterance:
    """Audio plus the ground truth about it."""

    samples: np.ndarray
    sample_rate: int
    #: Sample index at which the last word ends. The instant an ideal
    #: endpointer would fire, and what response latency is measured from.
    end_of_speech: int
    text: str = ""

    @property
    def duration_seconds(self) -> float:
        return len(self.samples) / self.sample_rate

    @property
    def end_of_speech_seconds(self) -> float:
        return self.end_of_speech / self.sample_rate


def syllable(
    duration: float,
    f0: float = 120.0,
    sample_rate: int = SAMPLE_RATE,
    amplitude: float = 0.35,
) -> np.ndarray:
    """One voiced syllable: a harmonic stack under a smooth envelope."""
    n = max(1, int(duration * sample_rate))
    t = np.arange(n) / sample_rate

    wave = np.zeros(n)
    for harmonic, gain in ((1, 1.0), (2, 0.55), (3, 0.35), (4, 0.2), (5, 0.1)):
        wave += gain * np.sin(2 * np.pi * f0 * harmonic * t)
    wave /= 2.2

    # Raised-cosine envelope: no clicks at the edges, which would otherwise
    # show up as broadband transients and confuse both VAD and alignment.
    envelope = np.ones(n)
    ramp = max(1, int(0.012 * sample_rate))
    if n > 2 * ramp:
        rise = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, ramp))
        envelope[:ramp] = rise
        envelope[-ramp:] = rise[::-1]
    else:
        envelope = np.hanning(n)

    return wave * envelope * amplitude


def utterance(
    syllables: int = 6,
    gap: float = 0.06,
    syllable_duration: float = 0.16,
    f0: float = 120.0,
    trailing_silence: float = 1.2,
    sample_rate: int = SAMPLE_RATE,
    text: str = "",
    seed: int = 0,
) -> Utterance:
    """A sentence-shaped utterance followed by silence.

    The trailing silence is not padding. It is the window in which the agent is
    expected to decide the turn has ended and start responding, so it has to be
    long enough that a slow endpointer has room to be slow rather than being
    cut off by the end of the buffer and looking artificially fast.
    """
    rng = np.random.default_rng(seed)
    parts: List[np.ndarray] = []

    for index in range(syllables):
        # Vary pitch and length a little, so the signal is not perfectly
        # periodic across syllables and alignment stays unambiguous.
        pitch = f0 * float(rng.uniform(0.88, 1.15))
        length = syllable_duration * float(rng.uniform(0.8, 1.25))
        parts.append(syllable(length, pitch, sample_rate))
        if index < syllables - 1:
            parts.append(np.zeros(int(gap * sample_rate)))

    speech = np.concatenate(parts)
    end_of_speech = len(speech)
    tail = np.zeros(int(trailing_silence * sample_rate))

    return Utterance(
        samples=np.concatenate([speech, tail]),
        sample_rate=sample_rate,
        end_of_speech=end_of_speech,
        text=text,
    )


def chirp(
    duration: float = 0.08,
    sample_rate: int = SAMPLE_RATE,
    start_hz: float = 300.0,
    end_hz: float = 3200.0,
    amplitude: float = 0.4,
) -> np.ndarray:
    """A linear sweep — the marker used for alignment.

    Broadband, so it survives a narrowband codec, and with a single sharp
    autocorrelation peak, so the offset it recovers is unambiguous. A tone
    would correlate at every multiple of its period and the measurement would
    be wrong by a whole number of cycles without ever looking wrong.
    """
    n = max(1, int(duration * sample_rate))
    t = np.arange(n) / sample_rate
    k = (end_hz - start_hz) / duration
    phase = 2 * np.pi * (start_hz * t + 0.5 * k * t * t)

    ramp = max(1, int(0.008 * sample_rate))
    envelope = np.ones(n)
    if n > 2 * ramp:
        rise = np.linspace(0, 1, ramp)
        envelope[:ramp] = rise
        envelope[-ramp:] = rise[::-1]

    return np.sin(phase) * envelope * amplitude


def noise(
    duration: float,
    amplitude: float = 0.02,
    sample_rate: int = SAMPLE_RATE,
    seed: int = 0,
) -> np.ndarray:
    """Background noise — a jobsite, a road, a restaurant."""
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, amplitude, int(duration * sample_rate))


def mix(*signals: np.ndarray) -> np.ndarray:
    """Sum signals of differing lengths, padding to the longest."""
    if not signals:
        return np.zeros(0)
    length = max(len(s) for s in signals)
    out = np.zeros(length)
    for signal in signals:
        out[: len(signal)] += signal
    return out


def place(base: np.ndarray, insert: np.ndarray, at_sample: int) -> np.ndarray:
    """Add `insert` into a copy of `base` starting at `at_sample`."""
    out = base.copy()
    if at_sample >= len(out):
        out = np.pad(out, (0, at_sample - len(out) + len(insert)))
    elif at_sample + len(insert) > len(out):
        out = np.pad(out, (0, at_sample + len(insert) - len(out)))
    out[at_sample : at_sample + len(insert)] += insert
    return out
