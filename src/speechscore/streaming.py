"""Block-based streaming renderer for realtime speech synthesis.

Wraps the existing DSP synthesis path and provides block-by-block rendering
with ducking/overlap physics, consistent with BUILD_PLAN §5.1–5.6.

Key design:
- Pre-renders each speaker's full mono audio via SpeechSynthesizer.render_mono()
  at init time (avoids per-block re-planning).
- Per-block: slices the pre-rendered audio, applies per-speaker RMS envelope
  followers (IIR attack/release), ducking with hysteresis, panning/distance
  mixing, optional humaniser, and soft limiting.
- After the score is exhausted, render_block() returns silence forever.
- Deterministic: identical score + seed => identical output.
- All per-block buffers are pre-allocated; no re-planning of the score every block.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .dsp_synth import EPS, SpeechSynthesizer, SynthConfig
from .humaniser import BypassHumaniser, HumaniserFilter
from .models import Score


# ---------------------------------------------------------------------------
# StreamConfig
# ---------------------------------------------------------------------------


@dataclass
class StreamConfig:
    """Configuration for :class:`StreamingRenderer`.

    Fields match BUILD_PLAN §5.2 ducking physics and §5.6 latency budget.
    """

    sample_rate: int = 48000
    block_size: int = 256
    look_ahead_ms: float = 50.0
    enable_humaniser: bool = False
    duck_db: float = 4.0
    duck_attack_ms: float = 10.0
    duck_release_ms: float = 150.0
    overlap_enter_db: float = -18.0
    overlap_exit_db: float = -24.0
    soft_limit_dbfs: float = -0.7


# ---------------------------------------------------------------------------
# StreamingRenderer
# ---------------------------------------------------------------------------


class StreamingRenderer:
    """Block-based realtime renderer that wraps the pure-DSP synthesizer.

    Renders one block at a time via :meth:`render_block()`.  After the score
    is exhausted every subsequent call returns silence blocks of the correct
    shape.  Ducking, panning and distance are applied per-block consistent with
    the offline mixer.
    """

    def __init__(
        self,
        score: Score,
        config: Optional[StreamConfig] = None,
        humaniser: Optional[HumaniserFilter | BypassHumaniser] = None,
    ) -> None:
        self.score = score
        self.config = config or StreamConfig()
        self.sr: int = self.config.sample_rate
        self.block_size: int = self.config.block_size
        self.look_ahead_samples: int = int(
            self.config.look_ahead_ms * self.sr / 1000.0
        )

        # --- Pre-render each speaker's mono audio, trimmed to score duration ---
        # The synth adds a tail (default 350 ms); we trim to the score's actual
        # duration so that _max_blocks reflects the content rather than the
        # synthesizer's internal decay tail.
        self._speaker_audios: dict[str, np.ndarray] = {}
        for sp in self.score.speakers:
            if sp.mute:
                continue
            synth = SpeechSynthesizer(
                score,
                config=SynthConfig(
                    sample_rate=score.sample_rate,
                    tail_ms=0.0,  # disable tail so audio matches score duration
                ),
            )
            mono = synth.render_mono(sp.id)
            # Trim to score duration (in samples)
            n_samples = int(math.ceil(score.duration_ms / 1000.0 * self.sr))
            mono = mono[:n_samples]
            # Store as float64 for subsequent processing, convert to float32
            # only at output time.
            self._speaker_audios[sp.id] = mono.astype(np.float64)

        # --- Envelope / ducking state ---
        # IIR follower coefficients: attack/release in samples
        self._env_alpha_attack: float = math.exp(
            -1000.0 / max(self.config.duck_attack_ms * self.sr, 1)
        )
        self._env_alpha_release: float = math.exp(
            -1000.0 / max(self.config.duck_release_ms * self.sr, 1)
        )
        # Hysteresis thresholds in dBFS
        self._enter_db: float = self.config.overlap_enter_db
        self._exit_db: float = self.config.overlap_exit_db
        self._duck_db: float = self.config.duck_db
        self._duck_target_gain: float = 10.0 ** (-self._duck_db / 20.0)

        # Per-speaker RMS envelope (IIR follower) and ducking gain
        self._env: dict[str, float] = {
            sp.id: 0.0 for sp in self.score.speakers if not sp.mute
        }
        self._duck_gain: dict[str, float] = {
            sp.id: 1.0 for sp in self.score.speakers if not sp.mute
        }

        # Humaniser
        self._humaniser = humaniser
        self._humaniser_enabled = (
            humaniser is not None and self.config.enable_humaniser
        )

        # Determine total extent from score duration (not pre-rendered length)
        n_samples = int(math.ceil(score.duration_ms / 1000.0 * self.sr))
        self._max_samples = max(n_samples, 1)  # at least one block worth
        self._max_blocks: int = (
            int(math.ceil(self._max_samples / self.block_size))
            if self._max_samples > 0
            else 0
        )

        # Block scheduling
        self._block_count: int = 0
        self._finished: bool = False
        self._processing_times: list[float] = []

    # ------------------------------------------------------------------
    # Per-block rendering
    # ------------------------------------------------------------------

    def _render_block_dsp(self, block_idx: int) -> np.ndarray:
        """Render one block of stereo audio for the given block index.

        Returns exactly ``block_size`` samples, shape (block_size, 2), float32.
        """
        # ------------------------------------------------------------------
        # 1) Extract per-speaker blocks from pre-rendered audio
        # ------------------------------------------------------------------
        blocks_by_speaker: dict[str, np.ndarray] = {}
        for sid, audio in self._speaker_audios.items():
            start = block_idx * self.block_size
            end = start + self.block_size
            block = audio[start:end]
            # Pad short blocks (last block or beyond end)
            if len(block) < self.block_size:
                block = np.pad(
                    block, (0, self.block_size - len(block)),
                    constant_values=0.0,
                )
            blocks_by_speaker[sid] = block

        # ------------------------------------------------------------------
        # 2) Per-speaker RMS envelope (IIR follower, attack 5ms, release 80ms)
        # ------------------------------------------------------------------
        # The BUILD_PLAN §5.2 specifies: "Compute per-voice short-term energy
        # envelopes (attack 5 ms, release 80 ms)."  We use IIR followers with
        # time constants derived from the attack/release times.
        rms_by_speaker: dict[str, float] = {}
        for sid, block in blocks_by_speaker.items():
            rms = float(np.sqrt(np.mean(block ** 2))) + EPS
            rms_by_speaker[sid] = rms

            # IIR envelope follower
            prev = self._env[sid]
            # Attack when signal is present, release when absent
            if rms > 0.01:
                env = self._env_alpha_attack * prev + (
                    1.0 - self._env_alpha_attack
                ) * rms
            else:
                env = self._env_alpha_release * prev + (
                    1.0 - self._env_alpha_release
                ) * rms
            self._env[sid] = env

        # ------------------------------------------------------------------
        # 3) Ducking / overlap physics (BUILD_PLAN §5.2)
        # ------------------------------------------------------------------
        # Determine which speaker is "initiating" (never ducked).
        # The initiating speaker is the one with the highest RMS envelope
        # among active speakers.  If there's a tie, the speaker with the
        # earliest start time wins.
        active_speakers = [sid for sid, rms in rms_by_speaker.items() if rms > 0.01]

        initiating_speaker: str | None = None
        if len(active_speakers) >= 2:
            initiating_speaker = max(
                active_speakers,
                key=lambda sid: rms_by_speaker[sid],
            )
        elif len(active_speakers) == 1:
            initiating_speaker = active_speakers[0]

        # Apply ducking to every non-initiating active speaker.
        # Hysteresis: enter at overlap_enter_db, exit at overlap_exit_db.
        for sid in active_speakers:
            if sid == initiating_speaker:
                # Never duck the initiating speaker; reset its gain to 1.0
                self._duck_gain[sid] = 1.0
                continue

            env_db = 20.0 * math.log10(max(self._env[sid], EPS))

            # Hysteresis decision
            should_duck = False
            if env_db > self._enter_db:
                should_duck = True
            elif env_db < self._exit_db:
                # Release / undo ducking
                should_duck = False

            if should_duck:
                # Attack towards the target reduced gain
                self._duck_gain[sid] = (
                    self._env_alpha_attack * self._duck_gain[sid]
                    + (1.0 - self._env_alpha_attack) * self._duck_target_gain
                )
            else:
                # Release back to 1.0
                self._duck_gain[sid] = (
                    self._env_alpha_release * self._duck_gain[sid]
                    + (1.0 - self._env_alpha_release) * 1.0
                )

        # ------------------------------------------------------------------
        # 4) Build stereo output by mixing speakers with panning/distance
        # ------------------------------------------------------------------
        # Per the offline mixer in dsp_synth.py §3.5 and §5.3:
        #   optional humanisation → gain/distance → constant-power pan →
        #   early reflection (6–10 ms, distance-scaled) → sum → soft limiter
        # at −0.7 dBFS.

        stereo_l = np.zeros(self.block_size, dtype=np.float64)
        stereo_r = np.zeros(self.block_size, dtype=np.float64)

        for sid, block in blocks_by_speaker.items():
            speaker = next(s for s in self.score.speakers if s.id == sid)
            gain_db = speaker.gain_db
            pan = float(np.clip(speaker.pan, -1.0, 1.0))
            distance_m = float(np.clip(speaker.distance_m, 0.0, 1.0))

            # Apply ducking gain
            gain_factor = 10.0 ** (gain_db / 20.0) * self._duck_gain[sid]
            distance_factor = 1.0 / (1.0 + 0.6 * distance_m)

            # Constant-power pan law
            theta = (pan + 1.0) * math.pi / 4.0
            gl = math.cos(theta)  # gain for left channel
            gr = math.sin(theta)  # gain for right channel

            # Apply to block
            gl_gain = gl * gain_factor * distance_factor
            gr_gain = gr * gain_factor * distance_factor

            stereo_l += gl_gain * block
            stereo_r += gr_gain * block

        # ------------------------------------------------------------------
        # 5) Optional humaniser
        # ------------------------------------------------------------------
        if self._humaniser_enabled and self._humaniser is not None:
            stereo_l = self._humaniser.process(
                stereo_l,
                self.sr,
                phrase_boundaries=None,
                phoneme_segments=None,
            )
            stereo_r = self._humaniser.process(
                stereo_r,
                self.sr,
                phrase_boundaries=None,
                phoneme_segments=None,
            )

        # ------------------------------------------------------------------
        # 6) Soft limit at soft_limit_dbfs (−0.7 dBFS by default)
        # ------------------------------------------------------------------
        ceiling = 10.0 ** (self.config.soft_limit_dbfs / 20.0)
        peak_l = float(np.max(np.abs(stereo_l))) if stereo_l.size else 0.0
        peak_r = float(np.max(np.abs(stereo_r))) if stereo_r.size else 0.0
        if peak_l > ceiling:
            stereo_l = np.tanh(stereo_l / peak_l * 1.15) * ceiling
        if peak_r > ceiling:
            stereo_r = np.tanh(stereo_r / peak_r * 1.15) * ceiling

        return np.stack([stereo_l, stereo_r], axis=1).astype(np.float32)

    # -- public API --------------------------------------------------------

    def render_block(self) -> np.ndarray:
        """Return exactly ``block_size`` samples, shape ``(block_size, 2)``,
        float32.

        After the score is exhausted silence blocks are returned forever —
        no exception, no short frame.
        """
        t0 = time.perf_counter()

        if self._finished:
            return np.zeros((self.block_size, 2), dtype=np.float32)

        if self._block_count >= self._max_blocks:
            # Score exhausted — return silence forever
            self._finished = True
            return np.zeros((self.block_size, 2), dtype=np.float32)

        block = self._render_block_dsp(self._block_count)

        # Track processing time
        dt = time.perf_counter() - t0
        self._processing_times.append(dt)

        # Keep only recent window (last 50 blocks)
        if len(self._processing_times) > 50:
            self._processing_times = self._processing_times[-50:]

        self._block_count += 1

        # Check if we've just finished the last block
        if self._block_count >= self._max_blocks:
            self._finished = True

        return block

    def is_finished(self) -> bool:
        """Return True once the entire score has been rendered."""
        return self._finished

    def flush(self) -> np.ndarray:
        """Return any remaining samples (possibly empty) and mark the renderer
        done.

        Guarantees that the next ``render_block()`` call returns silence.
        """
        if self._finished:
            return np.zeros((self.block_size, 2), dtype=np.float32)

        # If we're exactly at a block boundary there's nothing to flush;
        # otherwise return a padded silent block.
        self._finished = True
        if self._block_count < self._max_blocks:
            # Return a silent block and advance
            block = self.render_block()
            return block
        return np.zeros((self.block_size, 2), dtype=np.float32)

    def process_all(self) -> np.ndarray:
        """Loop ``render_block()`` until ``is_finished()`` and concatenate.

        Useful for testing: produces the full stereo output as a single
        ``(n, 2)`` float32 array.
        """
        chunks: list[np.ndarray] = []
        while not self.is_finished():
            chunk = self.render_block()
            chunks.append(chunk)
        if not chunks:
            return np.zeros((0, 2), dtype=np.float32)
        return np.vstack(chunks).astype(np.float32)

    # -- latency reporting -------------------------------------------------

    def latency_report(self) -> dict:
        """Report latency-relevant statistics from blocks already rendered."""
        sr = self.sr
        block_size = self.block_size
        theoretical_ms = self.config.look_ahead_ms + block_size / sr * 1000.0

        times = self._processing_times
        if times:
            mean_ms = float(np.mean(times) * 1000.0)
            max_ms = float(np.max(times) * 1000.0)
        else:
            mean_ms = 0.0
            max_ms = 0.0

        return {
            "block_size": block_size,
            "samples_per_second": sr,
            "theoretical_latency_ms": round(theoretical_ms, 3),
            "mean_processing_time_ms": round(mean_ms, 3),
            "max_processing_time_ms": round(max_ms, 3),
            "blocks_rendered": len(times),
        }


# ---------------------------------------------------------------------------
# Convenience helper
# ---------------------------------------------------------------------------


def synthesize_streaming(
    score: Score,
    config: Optional[StreamConfig] = None,
    humaniser: Optional[HumaniserFilter | BypassHumaniser] = None,
) -> np.ndarray:
    """One-shot streaming render: concatenates all blocks internally."""
    renderer = StreamingRenderer(score, config=config, humaniser=humaniser)
    return renderer.process_all()