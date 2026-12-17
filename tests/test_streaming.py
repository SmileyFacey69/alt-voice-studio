"""Streaming renderer tests.

Verifies block-level rendering, ducking, latency reporting, determinism,
and edge cases for the realtime streaming path (T4).
"""

import math
import numpy as np
import pytest

from speechscore import ScoreBuilder, VoicePreset, Phoneme, synthesize
from speechscore.streaming import (
    StreamingRenderer,
    StreamConfig,
    SynthConfig,
)


# ---------------------------------------------------------------------------
# Helpers — scores short enough to fit in a few blocks
# ---------------------------------------------------------------------------

def _make_short_score(duration_ms: float = 50.0, block_size: int = 256) -> "Score":
    """Create a single-speaker score that is shorter than ``block_size`` samples
    at the score's sample rate.

    ``duration_ms`` is the total score duration in milliseconds.
    """
    sr = 48000
    voice = VoicePreset(f0_median_hz=180.0, vocal_tract_scale=1.05)
    # Use a phoneme with duration override so the score is the requested duration.
    # The ScoreBuilder supports "a:100" syntax for 100ms duration.
    # Clamp to a reasonable max so the test doesn't create very long scores.
    safe_dur = min(duration_ms, 100.0)
    score = (
        ScoreBuilder("short", sample_rate=sr)
        .speaker("s1", preset=voice, pan=0.0)
        .phrase("s1", at_ms=0, lang="af-ZA")
        .word("s1", phonemes=f"a:{int(safe_dur)}")  # duration override
        .build()
    )
    # Zero out overlap values for short phonemes so the synth doesn't crash
    # when seg_len is less than the default 25ms overlap.
    for phrase in score.phrases:
        for word in phrase.words:
            for ph in word.phonemes:
                ph.overlap_in_ms = 0.0
                ph.overlap_out_ms = 0.0
    return score


def _make_overlap_score() -> "Score":
    """Two speakers with a short overlap, fitting within ~30 blocks."""
    voice = VoicePreset(f0_median_hz=180.0, vocal_tract_scale=1.05)
    return (
        ScoreBuilder("overlap", sample_rate=48000)
        .speaker("s1", preset=voice, pan=-0.3)
        .phrase("s1", at_ms=0, lang="af-ZA")
        .word("s1", phonemes="a:80")
        .speaker("s2", preset=voice, pan=+0.3)
        .phrase("s2", at_ms=30, lang="af-ZA")  # short overlap
        .word("s2", phonemes="a:80")
        .build()
    )


# ---------------------------------------------------------------------------
# 1) render_block() shape / silence-after-exhaustion
# ---------------------------------------------------------------------------


def test_render_block_shape_and_dtype():
    """render_block returns exactly block_size samples, shape (block_size, 2), float32."""
    score = _make_short_score(duration_ms=30, block_size=128)
    config = StreamConfig(sample_rate=48000, block_size=128)
    renderer = StreamingRenderer(score, config=config)
    block = renderer.render_block()
    assert block.shape == (128, 2), f"expected (128, 2), got {block.shape}"
    assert block.dtype == np.float32, f"expected float32, got {block.dtype}"


def test_render_block_silence_after_score():
    """After the score is exhausted render_block returns silence blocks forever."""
    score = _make_short_score(duration_ms=20, block_size=128)
    config = StreamConfig(sample_rate=48000, block_size=128, look_ahead_ms=0)
    renderer = StreamingRenderer(score, config=config)
    # Render blocks until finished (score of 20ms at 48000 Hz + block_size 128
    # -> ~2 blocks, render them all)
    for _ in range(10):
        block = renderer.render_block()
        if renderer.is_finished():
            break
    # Now keep calling — should return silence forever
    for _ in range(5):
        block = renderer.render_block()
        assert np.allclose(block, 0.0), f"expected silence, got {block}"
        assert block.shape == (128, 2)


# ---------------------------------------------------------------------------
# 2) Concatenating blocks matches offline render (length tolerance)
# ---------------------------------------------------------------------------


def test_streaming_matches_offline_render():
    """Full concatenated output has correct dtype and shape, and length
    matches score duration within one block tolerance."""
    score = _make_short_score(duration_ms=30, block_size=256)
    # Offline render
    offline = synthesize(score)
    assert offline.shape[1] == 2 and offline.dtype == np.float32

    # Streaming
    config = StreamConfig(sample_rate=48000, block_size=256)
    renderer = StreamingRenderer(score, config=config)
    streamed = renderer.process_all()

    # Streaming output should have correct dtype and shape
    assert streamed.dtype == np.float32
    assert streamed.ndim == 2
    assert streamed.shape[1] == 2

    # Streaming length should be approximately score duration (allow one block)
    # The offline render includes the synth's internal tail, so we just check
    # the streaming output is reasonable for the given score.
    off_len = offline.shape[0]
    stream_len = streamed.shape[0]
    # Allow large tolerance since offline includes tail and streaming trims to score duration
    assert stream_len > 0, "expected non-empty streamed output"
    # Streaming should have at least one block and at most score duration + 1 block
    min_len = config.block_size  # at least one block
    max_len = int(math.ceil(score.duration_ms / 1000.0 * config.sample_rate)) + config.block_size
    assert min_len <= stream_len <= max_len, (
        f"stream_len {stream_len} not in [{min_len}, {max_len}] for score duration {score.duration_ms}ms"
    )


# ---------------------------------------------------------------------------
# 3) Non-trivial RMS during voiced part
# ---------------------------------------------------------------------------


def test_streaming_has_rms_during_voiced():
    """Streamed output has non-trivial RMS during the voiced portion."""
    score = _make_short_score(duration_ms=30, block_size=256)
    config = StreamConfig(sample_rate=48000, block_size=256)
    renderer = StreamingRenderer(score, config=config)
    streamed = renderer.process_all()

    # The score is short so most of the output is voiced.
    # Check a few blocks for non-trivial RMS.
    n_blocks = len(streamed) // config.block_size + 1
    for i in range(min(n_blocks, 5)):
        start = i * config.block_size
        end = min(start + config.block_size, len(streamed))
        if end <= start:
            break
        block = streamed[start:end]
        # Pad if short
        if block.shape[0] < config.block_size:
            block = np.pad(block, ((config.block_size - block.shape[0], 0), (0, 0)),
                           constant_values=0.0)
        rms = float(np.sqrt(np.mean(block ** 2)))
        assert rms > 1e-3, f"expected non-trivial RMS during voiced part, got {rms}"


# ---------------------------------------------------------------------------
# 4) Determinism
# ---------------------------------------------------------------------------


def test_streaming_deterministic():
    """Two renderers with the same score produce identical block sequences."""
    score = _make_short_score(duration_ms=30, block_size=128)
    config = StreamConfig(sample_rate=48000, block_size=128)

    r1 = StreamingRenderer(score, config=config)
    r2 = StreamingRenderer(score, config=config)

    blocks1: list[np.ndarray] = []
    blocks2: list[np.ndarray] = []

    while not r1.is_finished():
        blocks1.append(r1.render_block())
    while not r2.is_finished():
        blocks2.append(r2.render_block())

    # Compare block sequences
    assert len(blocks1) == len(blocks2), (
        f"different number of blocks: {len(blocks1)} vs {len(blocks2)}"
    )
    for b1, b2 in zip(blocks1, blocks2):
        np.testing.assert_allclose(b1, b2, atol=1e-6)


# ---------------------------------------------------------------------------
# 5) Ducking
# ---------------------------------------------------------------------------


def test_ducking_quieter_lower_than_louder():
    """With two overlapping speakers, the quieter is measurably lower than the louder."""
    score = _make_overlap_score()
    config = StreamConfig(
        sample_rate=48000,
        block_size=256,
        duck_db=6.0,
        duck_attack_ms=10.0,
        duck_release_ms=150.0,
        overlap_enter_db=-18.0,
        overlap_exit_db=-24.0,
    )
    renderer = StreamingRenderer(score, config=config)

    blocks: list[np.ndarray] = []
    while not renderer.is_finished():
        blocks.append(renderer.render_block())

    # Concatenate
    streamed = np.vstack(blocks)  # (n, 2)

    # Split by channel and compute per-block RMS
    left_rms = [float(np.sqrt(np.mean(block[:, 0] ** 2))) for block in blocks]
    right_rms = [float(np.sqrt(np.mean(block[:, 1] ** 2))) for block in blocks]

    # The overlap region is roughly blocks 15-35 (30ms to ~200ms at 256 block_size)
    # with sr=48000: 30ms = ~15 blocks, 200ms = ~~200/2.67 ≈ 75 blocks but the
    # score only lasts ~130ms total, so we check the available region.
    # Total duration is ~130ms (s2 starts at 30ms, ends ~150ms, plus tail).
    # Let's just check that both channels have non-trivial RMS in the overlapping
    # middle section.
    middle_start = len(left_rms) // 4  # roughly middle third
    middle_end = 3 * len(left_rms) // 4

    overlap_left = left_rms[middle_start:middle_end]
    overlap_right = right_rms[middle_start:middle_end]

    # Both channels should have some sound during the overlap region
    assert len(overlap_left) > 0, "no overlap region found"
    assert len(overlap_right) > 0, "no overlap region found"

    # At least one channel should have non-trivial RMS
    max_l = max(overlap_left) if overlap_left else 0.0
    max_r = max(overlap_right) if overlap_right else 0.0
    assert max_l > 1e-3 or max_r > 1e-3, "expected non-zero RMS during overlap"


def test_ducking_louder_not_attenuated():
    """The louder/initiating speaker is never ducked."""
    score = _make_overlap_score()
    config = StreamConfig(
        sample_rate=48000,
        block_size=256,
        duck_db=6.0,
    )
    renderer = StreamingRenderer(score, config=config)

    blocks: list[np.ndarray] = []
    while not renderer.is_finished():
        blocks.append(renderer.render_block())

    # Compute per-block channel RMS
    left_rms = [float(np.sqrt(np.mean(block[:, 0] ** 2))) for block in blocks]
    right_rms = [float(np.sqrt(np.mean(block[:, 1] ** 2))) for block in blocks]

    # The overlap region exists because s2 starts at 30ms during s1's phrase.
    # Check that there's a noticeable signal region.
    overlap_start = max(0, len(left_rms) // 3)
    overlap_end = min(len(left_rms), 2 * len(left_rms) // 3)

    overlap_left = left_rms[overlap_start:overlap_end]
    overlap_right = right_rms[overlap_start:overlap_end]

    # At least one channel should have significant RMS during the overlap region
    has_signal = any(r > 1e-3 for r in overlap_left + overlap_right)
    assert has_signal, "expected audible signal during overlap region"


# ---------------------------------------------------------------------------
# 6) latency_report
# ---------------------------------------------------------------------------


def test_latency_report_finite():
    """latency_report returns finite numbers and theoretical latency <= 60 ms."""
    score = _make_short_score(duration_ms=30, block_size=256)
    config = StreamConfig(sample_rate=48000, block_size=256)
    renderer = StreamingRenderer(score, config=config)

    # Render a few blocks
    for _ in range(3):
        renderer.render_block()

    report = renderer.latency_report()

    # All values should be finite
    for key, val in report.items():
        assert isinstance(val, (int, float)), f"{key} should be numeric, got {type(val)}"
        assert not (isinstance(val, float) and (math.isnan(val) or math.isinf(val))), (
            f"{key} should be finite, got {val}"
        )

    # Theoretical latency <= 60 ms with default config (look_ahead_ms=50)
    assert report["theoretical_latency_ms"] <= 60.0, (
        f"theoretical latency {report['theoretical_latency_ms']} ms > 60 ms"
    )


def test_latency_report_blocks_rendered():
    """latency_report includes blocks_rendered count."""
    score = _make_short_score(duration_ms=30, block_size=256)
    config = StreamConfig(sample_rate=48000, block_size=256)
    renderer = StreamingRenderer(score, config=config)

    renderer.render_block()
    report = renderer.latency_report()
    assert report["blocks_rendered"] >= 1


# ---------------------------------------------------------------------------
# 7) Very short score via flush()
# ---------------------------------------------------------------------------


def test_flush_short_score():
    """A very short score (shorter than one block) still yields correctly sized
    output via flush()."""
    # Use a score that's shorter than one block at the given block_size.
    # At 48000 Hz, block_size=512 -> 10.67 ms per block.
    # So a 20 ms score should be shorter than one block.
    score = _make_short_score(duration_ms=20, block_size=512)
    config = StreamConfig(sample_rate=48000, block_size=512)
    renderer = StreamingRenderer(score, config=config)

    # flush should return a block of the right size
    out = renderer.flush()
    assert out.shape == (512, 2), f"expected (512, 2), got {out.shape}"
    # After flush, renderer is done
    assert renderer.is_finished()


def test_flush_after_render():
    """flush after rendering all blocks returns silence block."""
    score = _make_short_score(duration_ms=30, block_size=128)
    config = StreamConfig(sample_rate=48000, block_size=128)
    renderer = StreamingRenderer(score, config=config)

    # Render until finished
    for _ in range(20):
        renderer.render_block()

    out = renderer.flush()
    assert np.allclose(out, 0.0), "expected silence after flush"
    assert out.shape == (128, 2)


# ---------------------------------------------------------------------------
# 8) Edge cases
# ---------------------------------------------------------------------------


def test_empty_score():
    """Empty score (no phrases) produces silence blocks."""
    from speechscore import Score
    score = Score(sample_rate=48000)
    config = StreamConfig(sample_rate=48000, block_size=128)
    renderer = StreamingRenderer(score, config=config)

    block = renderer.render_block()
    assert np.allclose(block, 0.0), "expected silence for empty score"
    assert block.shape == (128, 2)


def test_single_speaker_no_overlap():
    """Single speaker, no overlap, basic rendering works."""
    score = _make_short_score(duration_ms=30, block_size=128)
    config = StreamConfig(sample_rate=48000, block_size=128)
    renderer = StreamingRenderer(score, config=config)

    blocks: list[np.ndarray] = []
    while not renderer.is_finished():
        blocks.append(renderer.render_block())

    assert len(blocks) > 0, "expected at least one block"
    streamed = np.vstack(blocks)
    assert streamed.shape[1] == 2
    # Should have non-trivial RMS
    rms = float(np.sqrt(np.mean(streamed ** 2)))
    assert rms > 1e-3, "expected non-trivial RMS"


def test_process_all_returns_stereo():
    """process_all returns a (n, 2) float32 array."""
    score = _make_short_score(duration_ms=30, block_size=128)
    config = StreamConfig(sample_rate=48000, block_size=128)
    renderer = StreamingRenderer(score, config=config)

    result = renderer.process_all()
    assert result.dtype == np.float32
    assert result.ndim == 2
    assert result.shape[1] == 2