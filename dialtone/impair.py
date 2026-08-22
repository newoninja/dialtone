"""Making the network as bad as it really is.

A voice agent tested over a clean websocket on a datacentre LAN is a voice
agent tested in conditions no caller will ever experience. Real media legs drop
packets, reorder them, deliver them in bursts, and stall — and the failure
modes that matter only appear under those conditions:

- A jitter buffer that adapts too slowly adds a hundred milliseconds of latency
  after a single burst of late packets, and never gives it back.
- An endpointer keyed to silence treats a 200 ms gap of lost packets as the end
  of the caller's turn, so the agent interrupts on a dropout.
- A barge-in detector that fires on any energy will fire on the click of a
  concealed packet loss.

Every impairment here is driven by a seeded generator, so a run that exposes a
bug is a run you can hand to someone else. That is the same reason a rank scan
or a simulation is worth seeding: an intermittent failure you cannot reproduce
is a failure you cannot fix.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np


@dataclass
class NetworkProfile:
    """A named set of impairments."""

    name: str
    #: Mean one-way delay in milliseconds.
    latency_ms: float = 20.0
    #: Standard deviation of per-packet delay — the jitter.
    jitter_ms: float = 5.0
    #: Independent packet loss probability, 0..1.
    loss: float = 0.0
    #: Probability that a loss becomes a burst, and how long bursts run.
    burst_loss: float = 0.0
    burst_length: int = 4
    #: Probability a packet is delivered out of order.
    reorder: float = 0.0

    @property
    def packet_ms(self) -> float:
        return 20.0


#: Profiles matched to what the media leg actually looks like in each case.
PROFILES = {
    "perfect": NetworkProfile("perfect", latency_ms=0, jitter_ms=0),
    "datacentre": NetworkProfile("datacentre", latency_ms=8, jitter_ms=2),
    # A good mobile connection: low loss, but real jitter.
    "lte": NetworkProfile("lte", latency_ms=45, jitter_ms=18, loss=0.005),
    # A contractor on a jobsite at the edge of coverage.
    "poor-mobile": NetworkProfile(
        "poor-mobile", latency_ms=90, jitter_ms=45, loss=0.02, burst_loss=0.3, burst_length=5
    ),
    # A Bluetooth car kit: the delay is codec and buffering, and it is large.
    "bluetooth-car": NetworkProfile("bluetooth-car", latency_ms=180, jitter_ms=25, loss=0.01),
    # Congested wifi, which reorders more than it drops.
    "congested-wifi": NetworkProfile(
        "congested-wifi", latency_ms=60, jitter_ms=55, loss=0.01, reorder=0.05
    ),
}


@dataclass
class ImpairmentReport:
    """What the network actually did to a stream."""

    packets_sent: int = 0
    packets_delivered: int = 0
    packets_lost: int = 0
    packets_reordered: int = 0
    delays_ms: List[float] = field(default_factory=list)

    @property
    def loss_rate(self) -> float:
        return self.packets_lost / self.packets_sent if self.packets_sent else 0.0

    @property
    def mean_delay_ms(self) -> float:
        return float(np.mean(self.delays_ms)) if self.delays_ms else 0.0

    @property
    def p95_delay_ms(self) -> float:
        return float(np.percentile(self.delays_ms, 95)) if self.delays_ms else 0.0


def apply_network(
    audio: np.ndarray,
    sample_rate: int,
    profile: NetworkProfile,
    seed: int = 0,
    conceal: bool = True,
):
    """Push audio through a simulated media leg, packet by packet.

    Returns the impaired audio and a report of what happened to it.

    Lost packets are concealed by repeating the previous packet at reduced
    gain, which is roughly what a real codec does. That choice matters for what
    the harness measures: silence-filling would make every dropout look like
    end-of-turn to the agent's endpointer, and the harness would be measuring
    its own naivety rather than the agent's behaviour.
    """
    audio = np.asarray(audio, dtype=np.float64)
    rng = np.random.default_rng(seed)

    packet_samples = max(1, int(sample_rate * profile.packet_ms / 1000.0))
    packet_count = int(np.ceil(len(audio) / packet_samples))
    report = ImpairmentReport(packets_sent=packet_count)

    # Total output length has to allow for the delay applied to the last packet.
    max_delay_samples = int(
        (profile.latency_ms + 4 * profile.jitter_ms) * sample_rate / 1000.0
    )
    out = np.zeros(len(audio) + max_delay_samples + packet_samples)

    burst_remaining = 0
    pending_reorder: Optional[tuple] = None
    last_delivered: Optional[np.ndarray] = None

    for index in range(packet_count):
        start = index * packet_samples
        packet = audio[start : start + packet_samples]
        if len(packet) < packet_samples:
            packet = np.pad(packet, (0, packet_samples - len(packet)))

        # ── Loss, including bursts. Bursts matter because independent loss at
        #    the same rate is far more forgiving: codecs conceal an isolated
        #    packet well and five in a row not at all.
        if burst_remaining > 0:
            burst_remaining -= 1
            report.packets_lost += 1
            if conceal and last_delivered is not None:
                packet = last_delivered * 0.5
            else:
                packet = np.zeros(packet_samples)
        elif rng.random() < profile.loss:
            report.packets_lost += 1
            if rng.random() < profile.burst_loss:
                burst_remaining = profile.burst_length - 1
            if conceal and last_delivered is not None:
                packet = last_delivered * 0.5
            else:
                packet = np.zeros(packet_samples)
        else:
            report.packets_delivered += 1
            last_delivered = packet.copy()

        # ── Delay, drawn per packet. Clamped at zero because a packet cannot
        #    arrive before it was sent, and the clamp is what turns symmetric
        #    jitter into the asymmetric arrival distribution real buffers see.
        delay_ms = max(0.0, rng.normal(profile.latency_ms, profile.jitter_ms))
        report.delays_ms.append(delay_ms)
        delay_samples = int(delay_ms * sample_rate / 1000.0)

        # ── Reordering: hold this packet back and swap it with the next one.
        if pending_reorder is not None:
            held_packet, held_offset = pending_reorder
            pending_reorder = None
            _place(out, held_packet, held_offset)
            report.packets_reordered += 1

        offset = start + delay_samples
        if rng.random() < profile.reorder and index + 1 < packet_count:
            pending_reorder = (packet, offset + packet_samples)
            continue

        _place(out, packet, offset)

    if pending_reorder is not None:
        _place(out, pending_reorder[0], pending_reorder[1])
        report.packets_reordered += 1

    return out, report


def _place(buffer: np.ndarray, packet: np.ndarray, offset: int) -> None:
    """Add a packet into the output at `offset`, clipped to the buffer."""
    if offset >= len(buffer):
        return
    end = min(len(buffer), offset + len(packet))
    buffer[offset:end] += packet[: end - offset]
