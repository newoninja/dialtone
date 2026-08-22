"""Tests for dialtone.

The load-bearing ones are the control tests: build an agent with a latency
chosen on purpose, run it through the harness, and check the harness recovers
the number that was injected. If it cannot do that, nothing it reports about a
real vendor means anything, and every other test here is decoration.
"""

from __future__ import annotations

import numpy as np
import pytest

from dialtone import (
    PROFILES,
    energy_db,
    NetworkProfile,
    NoBargeInAgent,
    SimulatedAgent,
    align,
    all_scenarios,
    apply_network,
    chirp,
    find_speech_bounds,
    hello_hello,
    interrupts_agent,
    normalised_cross_correlation,
    noise,
    phone_number_in_chunks,
    place,
    plain_request,
    run_call,
    run_suite,
    utterance,
)
from dialtone.audio import SAMPLE_RATE


# ── Alignment ────────────────────────────────────────────────────────────────

class TestAlignment:
    def test_recovers_a_planted_offset_exactly(self):
        marker = chirp()
        for offset_ms in (0, 25, 120, 400, 1500):
            offset = int(offset_ms * SAMPLE_RATE / 1000)
            haystack = place(np.zeros(offset + len(marker) + SAMPLE_RATE), marker, offset)

            result = align(marker, haystack, SAMPLE_RATE)

            assert abs(result.offset_samples - offset) <= 1, (
                f"planted {offset}, recovered {result.offset_samples}"
            )
            assert result.correlation > 0.99

    def test_survives_noise_and_attenuation(self):
        marker = chirp()
        offset = int(0.35 * SAMPLE_RATE)
        buried = place(
            noise(2.0, amplitude=0.05, seed=3), marker * 0.15, offset
        )

        result = align(marker, buried, SAMPLE_RATE)

        assert abs(result.offset_samples - offset) <= 8
        assert result.is_confident

    def test_reports_low_confidence_when_the_marker_is_absent(self):
        result = align(chirp(), noise(2.0, amplitude=0.1, seed=5), SAMPLE_RATE)
        assert not result.is_confident

    def test_a_periodic_signal_is_flagged_as_ambiguous(self):
        # A pure tone correlates with itself at every multiple of its period.
        # The offset it reports may be wrong by whole cycles, so the peak-ratio
        # check has to catch it rather than reporting a confident wrong answer.
        t = np.arange(int(0.1 * SAMPLE_RATE)) / SAMPLE_RATE
        tone = np.sin(2 * np.pi * 400 * t)
        haystack = np.tile(tone, 20)

        result = align(tone, haystack, SAMPLE_RATE)
        assert result.peak_ratio < 1.8, "a periodic match should not read as confident"

    def test_normalisation_prefers_the_true_match_over_a_loud_one(self):
        # Without per-window normalisation, a loud unrelated burst outscores a
        # quiet true match and the alignment lands on whatever was loudest.
        marker = chirp()
        true_offset = int(1.0 * SAMPLE_RATE)

        haystack = np.zeros(int(3.0 * SAMPLE_RATE))
        haystack = place(haystack, marker * 0.1, true_offset)
        haystack = place(haystack, noise(0.1, amplitude=2.0, seed=11), int(0.3 * SAMPLE_RATE))

        result = align(marker, haystack, SAMPLE_RATE)
        assert abs(result.offset_samples - true_offset) <= 16

    def test_scores_stay_in_range(self):
        scores = normalised_cross_correlation(chirp(), noise(1.0, seed=2))
        assert np.all(scores >= 0.0) and np.all(scores <= 1.0)


# ── Speech bounds ────────────────────────────────────────────────────────────

class TestSpeechBounds:
    def test_finds_the_end_of_an_utterance(self):
        u = utterance(syllables=5, trailing_silence=1.5, seed=1)
        bounds = find_speech_bounds(u.samples, SAMPLE_RATE)

        assert bounds is not None
        start, end = bounds
        assert start < u.end_of_speech
        # Within 200ms of the true end, which is inside the hangover window.
        assert abs(end - u.end_of_speech) < 0.2 * SAMPLE_RATE

    def test_returns_none_for_silence(self):
        assert find_speech_bounds(np.zeros(SAMPLE_RATE), SAMPLE_RATE) is None

    def test_works_against_a_raised_noise_floor(self):
        u = utterance(syllables=5, trailing_silence=1.5, seed=1)
        noisy = u.samples + noise(u.duration_seconds, amplitude=0.02, seed=4)

        bounds = find_speech_bounds(noisy, SAMPLE_RATE)
        assert bounds is not None
        assert abs(bounds[1] - u.end_of_speech) < 0.3 * SAMPLE_RATE


# ── Network impairment ───────────────────────────────────────────────────────

class TestImpairment:
    def test_a_perfect_network_changes_nothing(self):
        audio = utterance(syllables=4, seed=1).samples
        out, report = apply_network(audio, SAMPLE_RATE, PROFILES["perfect"], seed=0)

        assert report.packets_lost == 0
        assert np.allclose(out[: len(audio)], audio, atol=1e-9)

    def test_loss_rate_is_close_to_the_profile(self):
        audio = utterance(syllables=40, gap=0.02, seed=1).samples
        profile = NetworkProfile("test", latency_ms=0, jitter_ms=0, loss=0.1)

        _, report = apply_network(audio, SAMPLE_RATE, profile, seed=1)
        assert 0.05 < report.loss_rate < 0.18, f"loss rate {report.loss_rate}"

    def test_impairment_is_reproducible_from_the_seed(self):
        audio = utterance(syllables=10, seed=1).samples
        a, ra = apply_network(audio, SAMPLE_RATE, PROFILES["poor-mobile"], seed=42)
        b, rb = apply_network(audio, SAMPLE_RATE, PROFILES["poor-mobile"], seed=42)

        assert np.array_equal(a, b)
        assert ra.packets_lost == rb.packets_lost

    def test_different_seeds_give_different_impairments(self):
        audio = utterance(syllables=10, seed=1).samples
        a, _ = apply_network(audio, SAMPLE_RATE, PROFILES["poor-mobile"], seed=1)
        b, _ = apply_network(audio, SAMPLE_RATE, PROFILES["poor-mobile"], seed=2)
        assert not np.array_equal(a, b)

    def test_delay_tracks_the_profile(self):
        audio = utterance(syllables=20, seed=1).samples
        _, report = apply_network(audio, SAMPLE_RATE, PROFILES["bluetooth-car"], seed=3)

        assert 150 < report.mean_delay_ms < 215, f"mean delay {report.mean_delay_ms}"

    def test_concealment_repeats_rather_than_silencing(self):
        # Filling a lost packet with silence would make every dropout look like
        # end-of-turn to the agent's endpointer, and the harness would be
        # measuring its own naivety rather than the agent.
        audio = utterance(syllables=30, gap=0.01, seed=1).samples
        profile = NetworkProfile("lossy", latency_ms=0, jitter_ms=0, loss=0.3)

        concealed, _ = apply_network(audio, SAMPLE_RATE, profile, seed=7, conceal=True)
        silent, _ = apply_network(audio, SAMPLE_RATE, profile, seed=7, conceal=False)

        assert np.sum(np.abs(concealed)) > np.sum(np.abs(silent))


# ── The control tests ────────────────────────────────────────────────────────

class TestHarnessAccuracy:
    """Inject a known latency; check the harness recovers it."""

    @pytest.mark.parametrize(
        "endpoint_ms,think_ms",
        [(700, 350), (300, 200), (1200, 600), (500, 100)],
    )
    def test_recovers_injected_response_latency(self, endpoint_ms, think_ms):
        agent = SimulatedAgent(endpoint_delay_ms=endpoint_ms, think_ms=think_ms)
        result = run_call(agent, plain_request(), PROFILES["perfect"])

        assert result.ok, result.warning
        assert result.response_latency_ms is not None

        expected = endpoint_ms + think_ms
        error = abs(result.response_latency_ms - expected)
        assert error < 25, (
            f"injected {expected}ms, measured {result.response_latency_ms:.1f}ms "
            f"(off by {error:.1f}ms)"
        )

    def test_network_delay_shows_up_in_the_measurement(self):
        """The caller waits for the round trip, and the number must say so."""
        agent = SimulatedAgent(endpoint_delay_ms=500, think_ms=200)

        clean = run_call(agent, plain_request(), PROFILES["perfect"], seed=1)
        slow = run_call(agent, plain_request(), PROFILES["bluetooth-car"], seed=1)

        assert clean.response_latency_ms is not None
        assert slow.response_latency_ms is not None

        added = slow.response_latency_ms - clean.response_latency_ms
        # Two legs of ~180ms each. This is exactly the term a vendor-reported
        # number leaves out.
        assert 250 < added < 500, f"network added {added:.0f}ms, expected ~360ms"

    @pytest.mark.parametrize("stop_ms", [80, 150, 400])
    def test_recovers_injected_barge_in_latency(self, stop_ms):
        agent = SimulatedAgent(
            endpoint_delay_ms=400,
            think_ms=150,
            response_duration_s=5.0,
            barge_in_stop_ms=stop_ms,
        )
        result = run_call(agent, interrupts_agent(), PROFILES["perfect"])

        assert result.barge_in_attempted
        assert result.barge_in_latency_ms is not None, result.warning

        error = abs(result.barge_in_latency_ms - stop_ms)
        assert error < 80, (
            f"injected {stop_ms}ms stop, measured {result.barge_in_latency_ms:.1f}ms"
        )
        assert result.barge_in_honoured


class TestAgentBehaviour:
    def test_an_agent_that_cannot_be_interrupted_fails_the_barge_in_scenario(self):
        agent = NoBargeInAgent(
            endpoint_delay_ms=400, think_ms=150, response_duration_s=5.0
        )
        result = run_call(agent, interrupts_agent(), PROFILES["perfect"])

        assert result.barge_in_attempted
        assert not result.barge_in_honoured, "a phone tree should not pass barge-in"

    def test_a_slow_endpointer_cuts_off_a_chunked_phone_number(self):
        """The scenario that loses real callers.

        An endpointer waiting 700ms fires inside the 850ms gap between digit
        groups, so it responds before the number is finished. One waiting 1.2s
        does not.
        """
        eager = SimulatedAgent(endpoint_delay_ms=700, think_ms=200)
        patient = SimulatedAgent(endpoint_delay_ms=1200, think_ms=200)
        scenario = phone_number_in_chunks()

        eager_result = run_call(eager, scenario, PROFILES["perfect"])
        patient_result = run_call(patient, scenario, PROFILES["perfect"])

        # The eager agent speaks before the caller has finished, so the harness
        # sees agent audio ahead of the true end of speech.
        assert (
            eager_result.warning is not None
            or (eager_result.response_latency_ms or 0) < 0
        ), "a 700ms endpointer should interrupt a chunked phone number"

        assert patient_result.ok, patient_result.warning
        assert (patient_result.response_latency_ms or 0) > 0

    def test_a_short_gap_greeting_trips_an_eager_endpointer(self):
        eager = SimulatedAgent(endpoint_delay_ms=400, think_ms=100)
        patient = SimulatedAgent(endpoint_delay_ms=1100, think_ms=100)
        scenario = hello_hello()

        eager_result = run_call(eager, scenario, PROFILES["perfect"])
        patient_result = run_call(patient, scenario, PROFILES["perfect"])

        assert (
            eager_result.warning is not None
            or (eager_result.response_latency_ms or 0) < 0
        )
        assert patient_result.ok, patient_result.warning

    def test_a_silent_agent_is_reported_rather_than_crashing(self):
        agent = SimulatedAgent(endpoint_delay_ms=60_000, think_ms=0)
        result = run_call(agent, plain_request(), PROFILES["perfect"])

        assert result.response_latency_ms is None
        assert result.warning == "agent produced no audio"


# ── Scenarios and aggregation ────────────────────────────────────────────────

class TestScenarios:
    def test_every_scenario_has_sane_ground_truth(self):
        for scenario in all_scenarios():
            assert scenario.duration_seconds > 0.5, scenario.name
            assert 0 < scenario.end_of_speech <= len(scenario.caller_audio), scenario.name
            if scenario.barge_in_at is not None:
                assert scenario.barge_in_at > scenario.end_of_speech, scenario.name

    def test_the_noisy_scenario_delivers_the_snr_it_claims(self):
        from dialtone import energy_db
        from dialtone.scenarios import noisy_jobsite

        for target in (12.0, 18.0, 25.0):
            scenario = noisy_jobsite(snr_db=target)
            speech = scenario.caller_audio[: scenario.end_of_speech]
            background = scenario.caller_audio[scenario.end_of_speech :]
            measured = energy_db(speech) - energy_db(background)
            assert abs(measured - target) < 1.5, (
                f"claimed {target}dB SNR, delivered {measured:.1f}dB"
            )

    def test_the_stated_end_of_speech_matches_the_audio(self):
        """For single-turn scenarios, the declared end of speech should agree
        with what a detector finds.

        Barge-in scenarios are excluded on purpose: their audio contains a
        second burst of caller speech after the agent starts talking, so the
        last speech in the file is the interruption, not the end of the first
        turn. That is the scenario working correctly, and it is checked
        separately below.
        """
        for scenario in all_scenarios():
            if scenario.barge_in_at is not None:
                continue
            bounds = find_speech_bounds(scenario.caller_audio, scenario.sample_rate)
            assert bounds is not None, scenario.name
            drift = abs(bounds[1] - scenario.end_of_speech) / scenario.sample_rate
            assert drift < 0.35, f"{scenario.name}: detector and truth differ by {drift:.2f}s"

    def test_a_barge_in_scenario_has_speech_after_the_first_turn(self):
        for scenario in all_scenarios():
            if scenario.barge_in_at is None:
                continue
            bounds = find_speech_bounds(scenario.caller_audio, scenario.sample_rate)
            assert bounds is not None, scenario.name
            assert bounds[1] > scenario.barge_in_at, (
                f"{scenario.name}: no caller speech found at the interruption"
            )
            # And the interruption really does land after the first turn ends.
            assert scenario.barge_in_at > scenario.end_of_speech, scenario.name


class TestSummary:
    def test_percentiles_and_success_rates(self):
        agent = SimulatedAgent(endpoint_delay_ms=600, think_ms=250, response_duration_s=5.0)
        summary = run_suite(
            agent,
            [plain_request(), interrupts_agent()],
            profiles=[PROFILES["perfect"], PROFILES["lte"]],
            repeats=3,
            label="test",
        )

        assert summary.calls == 2 * 2 * 3
        assert summary.p50 is not None and summary.p95 is not None
        assert summary.p95 >= summary.p50
        assert summary.barge_in_success_rate == 1.0

    def test_a_phone_tree_scores_zero_on_barge_in(self):
        summary = run_suite(
            NoBargeInAgent(endpoint_delay_ms=400, think_ms=150, response_duration_s=5.0),
            [interrupts_agent()],
            repeats=2,
        )
        assert summary.barge_in_success_rate == 0.0
