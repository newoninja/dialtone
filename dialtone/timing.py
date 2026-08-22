"""Recovering true latency from audio, rather than believing the API.

Every voice-AI vendor publishes a latency number. Every one is measured
differently, and none of them include the phone network.

The reason is that instrumentation is easy and wrong. A vendor SDK will happily
tell you it emitted its first audio chunk 340 ms after it decided the user had
stopped speaking. That number is real and it is not what the caller
experienced, because it excludes:

- the jitter buffer on the way in, which held the caller's audio before the
  agent ever saw it,
- the endpointer's own decision delay, which is often the largest single term
  and is precisely what a vendor has an incentive to exclude,
- packet loss and retransmission on the media leg,
- the codec and buffering delay of the carrier, which on a Bluetooth car kit
  can exceed everything else combined,
- and the playout buffer on the way back.

So dialtone does not ask. It records what it sent and what came back, and
recovers the alignment from the audio itself by cross-correlation. That is a
measurement rather than a report, and it is the only kind that survives being
compared across vendors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class Alignment:
    """Where one signal sits inside another."""

    #: Offset in samples from the start of the haystack.
    offset_samples: int
    #: Same, in seconds.
    offset_seconds: float
    #: Peak normalised correlation, 0..1. Below ~0.3 the alignment is a guess.
    correlation: float
    #: How much better the peak was than the next-best unrelated lag. A sharp,
    #: unambiguous peak scores high; a periodic signal that matches at many
    #: lags scores near 1 and should not be trusted.
    peak_ratio: float

    @property
    def is_confident(self) -> bool:
        return self.correlation >= 0.3 and self.peak_ratio >= 1.8


def normalised_cross_correlation(
    needle: np.ndarray,
    haystack: np.ndarray,
    max_lag: Optional[int] = None,
) -> np.ndarray:
    """Correlation of `needle` against every offset in `haystack`, in 0..1.

    Normalised at each lag by the energy of the window it is compared against,
    not by the energy of the whole signal. That distinction matters: without it
    a loud unrelated burst outscores a quiet true match, and the alignment
    lands on whatever was loudest instead of on what actually matches.

    Uses FFT convolution for the numerator, which turns an O(n*m) scan into
    O(n log n). At telephony rates a ten-second window is 80,000 samples and
    the direct form is measured in seconds; this is measured in milliseconds.
    """
    needle = np.asarray(needle, dtype=np.float64)
    haystack = np.asarray(haystack, dtype=np.float64)

    n = len(needle)
    m = len(haystack)
    if n == 0 or m < n:
        return np.zeros(0)

    lag_count = m - n + 1
    if max_lag is not None:
        lag_count = min(lag_count, max_lag + 1)
    if lag_count <= 0:
        return np.zeros(0)

    needle_energy = float(np.sqrt(np.sum(needle ** 2)))
    if needle_energy < 1e-12:
        return np.zeros(lag_count)

    # Numerator: sliding dot product, via FFT.
    size = 1 << int(np.ceil(np.log2(m + n)))
    fft_h = np.fft.rfft(haystack, size)
    fft_n = np.fft.rfft(needle[::-1], size)
    full = np.fft.irfft(fft_h * fft_n, size)
    dots = full[n - 1 : n - 1 + lag_count]

    # Denominator: energy of each haystack window, from a prefix sum so it is
    # O(1) per lag rather than O(n).
    squares = np.concatenate(([0.0], np.cumsum(haystack ** 2)))
    window_energy = np.sqrt(np.maximum(squares[n : n + lag_count] - squares[0:lag_count], 0.0))

    denom = needle_energy * window_energy
    with np.errstate(divide="ignore", invalid="ignore"):
        scores = np.where(denom > 1e-12, np.abs(dots) / denom, 0.0)

    return np.clip(scores, 0.0, 1.0)


def align(
    needle: np.ndarray,
    haystack: np.ndarray,
    sample_rate: int,
    max_lag_seconds: Optional[float] = None,
) -> Alignment:
    """Find where `needle` occurs inside `haystack`."""
    max_lag = int(max_lag_seconds * sample_rate) if max_lag_seconds else None
    scores = normalised_cross_correlation(needle, haystack, max_lag)

    if len(scores) == 0:
        return Alignment(0, 0.0, 0.0, 0.0)

    best = int(np.argmax(scores))
    peak = float(scores[best])

    # Peak sharpness: compare against the best score outside a guard band, so a
    # signal that correlates with itself at many lags — a steady tone, a
    # repeating hold-music loop — is reported as ambiguous rather than
    # confidently wrong.
    guard = max(1, int(0.02 * sample_rate))
    masked = scores.copy()
    lo = max(0, best - guard)
    hi = min(len(scores), best + guard + 1)
    masked[lo:hi] = 0.0
    runner_up = float(np.max(masked)) if len(masked) > 0 else 0.0
    peak_ratio = peak / runner_up if runner_up > 1e-9 else float("inf")

    return Alignment(
        offset_samples=best,
        offset_seconds=best / sample_rate,
        correlation=peak,
        peak_ratio=min(peak_ratio, 1e6),
    )


def energy_db(samples: np.ndarray) -> float:
    """RMS level in dBFS."""
    samples = np.asarray(samples, dtype=np.float64)
    if samples.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(samples ** 2)))
    return -120.0 if rms < 1e-9 else float(20 * np.log10(rms))


def find_speech_bounds(
    samples: np.ndarray,
    sample_rate: int,
    frame_ms: float = 10.0,
    threshold_db: float = 12.0,
    hangover_ms: float = 120.0,
) -> Optional[Tuple[int, int]]:
    """First and last sample of speech, relative to the noise floor.

    Used to find the true end of the caller's utterance — the instant the
    latency clock should start. Getting this from the audio rather than from
    "when we stopped sending" matters, because a caller simulator finishes
    playing a file some tens of milliseconds after the last word.

    The floor is taken as a low percentile of frame energies rather than a
    fixed constant, so this works on a line with hum, a mobile with road noise,
    and a clean studio recording without retuning.

    The 12 dB default is set against the hardest scenario in the pack: an
    address given over a running compressor, where the speech sits only about
    18 dB above the noise. A threshold of 18 dB sat exactly on that boundary
    and detected nothing at all, which is the wrong way to fail — a harness
    that silently finds no speech reports the agent as broken.
    """
    samples = np.asarray(samples, dtype=np.float64)
    frame = max(1, int(sample_rate * frame_ms / 1000.0))
    if len(samples) < frame * 3:
        return None

    usable = (len(samples) // frame) * frame
    frames = samples[:usable].reshape(-1, frame)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    with np.errstate(divide="ignore"):
        levels = 20 * np.log10(np.maximum(rms, 1e-9))

    floor = float(np.percentile(levels, 20))
    active = levels > (floor + threshold_db)
    if not active.any():
        return None

    hangover_frames = max(1, int(hangover_ms / frame_ms))

    first = int(np.argmax(active))
    last = int(len(active) - 1 - np.argmax(active[::-1]))

    # Extend the tail by the hangover so a trailing fricative or a quiet final
    # syllable is not clipped off the end of the utterance.
    last = min(len(active) - 1, last + hangover_frames)

    return first * frame, min(len(samples), (last + 1) * frame)
