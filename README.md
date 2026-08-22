# dialtone

**A latency harness for voice agents that measures the audio, not the API.**

Every voice-AI vendor publishes a latency number. Every one is measured
differently, and none of them include the phone network.

dialtone doesn't ask the agent how fast it was. It records what it sent and what
came back and recovers the timing from the audio by cross-correlation — which is
a measurement rather than a report, and the only kind that survives being
compared across vendors.

```
  dialtone  4 agents · 6 scenarios · 4 network profiles · 5 runs each
  ─────────────────────────────────────────────────────────────────────

  agent          p50      p95    barge-in p50   barge-in success   cut off

  snappy         680ms    976ms         228ms            100%           41
  balanced      1209ms   1504ms         270ms            100%           23
  patient       1708ms   1986ms         513ms            100%            0
  phone-tree    1207ms   1504ms        3843ms              0%           23

  'cut off' counts calls where the agent started talking before the
  caller had finished — the failure that makes people hang up.
```

`python examples/compare_agents.py`. That table is the whole argument: the
fastest agent is also the one that talks over its callers forty-one times, and
you cannot see that from a p50.

---

## What it measures

**Response latency** — from the last sample of the caller's speech to the first
sample of the agent's. Not from when the agent decided the turn was over.

**Barge-in latency** — from the caller starting to talk over the agent to the
agent's audio *actually stopping*. Not to when it decided to stop. The caller
hears playback, not decisions.

**Whether the caller got cut off** — the agent starting to speak before the
caller had finished. It doesn't show up in a latency number at all; it shows up
as a fast agent.

---

## Why not just read the SDK's timestamps

Because a vendor SDK will tell you it emitted its first audio chunk 340 ms after
it decided the caller had stopped talking, and that number is real and it is not
what the caller experienced. It leaves out:

- the jitter buffer on the way in, which held the caller's audio before the
  agent ever saw it
- **the endpointer's own decision delay**, which is usually the largest single
  term and precisely the one a vendor has an incentive to exclude
- packet loss and concealment on the media leg
- carrier codec and buffering delay — on a Bluetooth car kit this alone can
  exceed everything else combined
- the playout buffer on the way back

There's a test for exactly this. The same agent on a `perfect` profile and a
`bluetooth-car` profile differs by ~360 ms of measured latency, and none of it
would appear in the agent's own instrumentation.

---

## The scenarios

The academic voice benchmarks use clean audio: one speaker, one turn, no
background, a cooperative caller. Those are the conditions under which every
agent looks fine.

These come from somewhere more specific — an AI receptionist answering calls for
contractors — and each one is a real way to lose a call:

| Scenario | What breaks |
|---|---|
| `plain-request` | Nothing. The control. |
| `hello-hello` | "Hello? … hello?" — the caller expects a person. A 900 ms gap; most default endpointers fire inside it. |
| `phone-number-in-chunks` | "Seven oh four … five five five … zero one three four." 750–850 ms gaps. Any threshold under a second cuts them off, so they start over, and it happens again. |
| `noisy-jobsite` | An address over a running compressor, at a measured 18 dB SNR. |
| `interrupts-agent` | "No, I need someone *today*", 1.4 s into the agent's reply. |
| `answering-machine` | A recorded greeting and a beep. An agent that holds a conversation with voicemail burns telephony spend and writes junk into the CRM. |

Every scenario carries ground truth about itself — where speech genuinely ends,
where the interruption begins — so measurements are checked against a value
that's true by construction rather than by annotation.

---

## The network is part of the test

A voice agent tested over a clean websocket on a datacentre LAN is tested in
conditions no caller will ever experience.

```python
from dialtone import PROFILES, run_suite, all_scenarios

summary = run_suite(agent, all_scenarios(), [PROFILES["poor-mobile"]], repeats=20)
print(summary.p50, summary.p95, summary.barge_in_success_rate)
```

| Profile | | 
|---|---|
| `perfect` | The control |
| `datacentre` | 8 ms, 2 ms jitter |
| `lte` | 45 ms, 18 ms jitter, 0.5% loss |
| `poor-mobile` | 90 ms, 45 ms jitter, 2% loss in bursts |
| `bluetooth-car` | 180 ms — codec and buffering, not distance |
| `congested-wifi` | Reorders more than it drops |

Every impairment is seeded, so a run that exposes a bug is a run you can hand to
someone else.

Two details that turned out to matter more than expected:

- **Loss comes in bursts, not independently.** A codec conceals an isolated lost
  packet well and five in a row not at all, so independent loss at the same rate
  is far more forgiving than reality.
- **Lost packets are concealed by repetition, not silence.** Filling a dropout
  with silence would make every one look like end-of-turn to the agent's
  endpointer, and the harness would be measuring its own naivety.

---

## Testing your own agent

One method:

```python
class MyAgent:
    sample_rate = 8000

    def reset(self): ...

    def process(self, caller_audio):
        """Caller audio in, agent audio out, on the same timeline."""
        return agent_audio
```

That's deliberately the weakest assumption available — a Pipecat pipeline, a
LiveKit worker, a Twilio media stream, a hosted vendor endpoint and a local
prototype all fit behind it.

---

## Is the harness itself right?

That's the first thing to be suspicious of, so it's the thing most of the tests
check. `SimulatedAgent` has knobs for exactly the delays being measured, and the
control tests inject a known latency and assert the harness recovers it:

```
injected 700 + 350 ms   →   measured 1050.4 ms      (0.4 ms error)
injected  300 + 200 ms  →   measured  500.3 ms
injected 1200 + 600 ms  →   measured 1800.5 ms
injected barge-in stop of 80 / 150 / 400 ms → recovered within 80 ms
```

Alignment recovers a planted offset to within one sample, survives being buried
15 dB under noise, and reports low confidence rather than a confident wrong
answer when the marker isn't there — including for periodic signals, which
correlate with themselves at every multiple of their period and would otherwise
be wrong by whole cycles without ever looking wrong.

Two bugs the tests caught while this was being written, both worth recording
because they're the shape of thing that makes a harness quietly lie:

- The "turn ended" gap tolerance was 40 ms, shorter than the 50 ms gaps between
  syllables — so the harness reported the agent stopping at its first pause, and
  every barge-in measurement landed before the interruption happened.
- The `noisy-jobsite` scenario was documented as 18 dB SNR and delivered about
  8, because the noise amplitude was set by eye against a peak rather than
  computed from the speech RMS. It then failed detection and looked like a
  detector bug. The level is now derived from the signal, and a test asserts the
  scenario delivers the SNR it claims.

---

## Install

```bash
pip install -e ".[dev]"
pytest          # 33 tests
python examples/compare_agents.py
```

Needs numpy. Python 3.9+.

## What it doesn't do yet

- **No real telephony leg.** Everything here is a simulated media path. The
  timing recovery is designed for real recordings — it's cross-correlation on
  audio, not on instrumentation — but placing actual PSTN calls costs money per
  minute and isn't wired up. That's the obvious next piece.
- **No ASR scoring.** It measures timing and turn-taking, not whether the agent
  understood anything.
- **The scenarios are synthesised, not recorded.** Deliberately: a synthesised
  utterance has ground truth by construction, and real recordings carry size,
  licensing and consent problems. Real audio would be better for realism and
  worse for correctness, and the harness needs correctness first.

## License

MIT © Owen Spain
