"""Unified speech & music score models for SpeechScore.

A :class:`Score` is a sample-accurate, multi-speaker description of a spoken or
sung performance.  It deliberately separates *what* is performed (phonemes,
words, languages, dialects) from *how* it sounds (speaker presets and
continuous automation lanes).  Everything is serialisable to JSON or YAML.

The module also ships :class:`ScoreBuilder`, a fluent Python builder::

    score = (
        ScoreBuilder("hello")
        .speaker("s1", preset=preset)
        .phrase("s1", lang="af-ZA", dialect="kaaps")
        .word("Hallo", phonemes="ɦ a l o")
        .word("Kaap", phonemes="k ɑː p")
        .automate("pitch_semitones_rel", [(0, 0), (800, 3), (1600, -2)])
        .build()
    )
"""

from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class ArticulationMode(str, Enum):
    """Phonation/articulation modes (extIPA/VoQS inspired)."""

    modal = "modal"
    breathy = "breathy"
    creaky = "creaky"
    whisper = "whisper"
    pressed = "pressed"
    click = "click"
    ejective = "ejective"
    plosive = "plosive"


class LaneName(str, Enum):
    """Continuous automation lanes (extIPA / VoQS / ToBI inspired)."""

    pitch_semitones_rel = "pitch_semitones_rel"
    pitch_midi = "pitch_midi"
    loudness_db = "loudness_db"
    tension = "tension"
    breathiness = "breathiness"
    nasality = "nasality"
    vibrato_rate_hz = "vibrato_rate_hz"
    vibrato_depth_cents = "vibrato_depth_cents"


LANE_DEFAULTS: dict[str, float] = {
    LaneName.pitch_semitones_rel.value: 0.0,
    LaneName.pitch_midi.value: float("nan"),
    LaneName.loudness_db.value: 0.0,
    LaneName.tension.value: 0.5,
    LaneName.breathiness.value: 0.15,
    LaneName.nasality.value: 0.1,
    LaneName.vibrato_rate_hz.value: 5.5,
    LaneName.vibrato_depth_cents.value: 0.0,
}


class Interpolation(str, Enum):
    linear = "linear"
    spline = "spline"
    step = "step"


# ---------------------------------------------------------------------------
# Speaker preset
# ---------------------------------------------------------------------------

class VoicePreset(BaseModel):
    """Purely-DSP speaker description extracted from a reference recording.

    No neural embeddings: every field is a measurable acoustic quantity that the
    synthesizer can consume directly.
    """

    model_config = ConfigDict(extra="allow")

    id: str = "voice"
    name: str = "Voice"
    lang: str = "und"
    dialect: str | None = None
    source_url: str | None = None
    license: str | None = None

    f0_median_hz: float = 120.0
    f0_min_hz: float = 80.0
    f0_max_hz: float = 220.0
    vocal_tract_scale: float = 1.0
    open_quotient: float = 0.55
    spectral_tilt_db: float = -8.0
    jitter_pct: float = 0.5
    shimmer_pct: float = 2.5
    hnr_db: float = 15.0
    breathiness: float = 0.15
    nasality: float = 0.12
    ltas_bands_db: list[float] = Field(default_factory=lambda: [0.0] * 8)
    speaking_rate_sps: float = 4.2
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def f0_range_st(self) -> float:
        import math

        if self.f0_min_hz <= 0 or self.f0_max_hz <= 0:
            return 0.0
        return 12.0 * math.log2(self.f0_max_hz / self.f0_min_hz)


# ---------------------------------------------------------------------------
# Automation
# ---------------------------------------------------------------------------

class AutomationPoint(BaseModel):
    t_ms: float
    value: float


class AutomationLane(BaseModel):
    """A continuous control curve.

    ``pitch_midi`` is special: it is used for singing and its default is NaN
    ("no musical pitch specified"), which lets the synthesizer fall back to
    speech intonation.
    """

    name: LaneName
    points: list[AutomationPoint] = Field(min_length=1)
    interpolation: Interpolation = Interpolation.spline
    speaker: str | None = None

    @field_validator("points")
    @classmethod
    def _sorted_points(cls, v: list[AutomationPoint]) -> list[AutomationPoint]:
        return sorted(v, key=lambda p: p.t_ms)

    def value_at(self, t_ms: float) -> float:
        """Linearly interpolate (or step) the lane at ``t_ms``."""
        pts = self.points
        if t_ms <= pts[0].t_ms:
            return pts[0].value
        if t_ms >= pts[-1].t_ms:
            return pts[-1].value
        for a, b in zip(pts, pts[1:]):
            if a.t_ms <= t_ms <= b.t_ms:
                if self.interpolation == Interpolation.step:
                    return a.value
                span = b.t_ms - a.t_ms
                if span <= 0:
                    return b.value
                w = (t_ms - a.t_ms) / span
                if self.interpolation == Interpolation.spline:
                    # smoothstep keeps value_at dependency-free; the synth uses PCHIP
                    w = w * w * (3 - 2 * w)
                return a.value + (b.value - a.value) * w
        return pts[-1].value


# ---------------------------------------------------------------------------
# Phonemes / words / phrases
# ---------------------------------------------------------------------------

class Phoneme(BaseModel):
    """A single speech sound with timing and articulation metadata."""

    model_config = ConfigDict(extra="allow")

    ipa: str
    duration_ms: float = Field(default=90.0, gt=0)
    articulation: ArticulationMode = ArticulationMode.modal
    overlap_in_ms: float = Field(default=25.0, ge=0)
    overlap_out_ms: float = Field(default=25.0, ge=0)
    lang: str | None = None
    dialect: str | None = None
    formants_hz: list[float] | None = None
    bandwidths_hz: list[float] | None = None
    amplitude: float = 1.0
    stress: float = 0.0
    tone: str | None = None  # "H" / "L" for tone languages
    tags: dict[str, Union[str, float, int, bool]] = Field(default_factory=dict)

    @property
    def is_click(self) -> bool:
        return self.ipa.strip("ʰʷʼ") in {"ǀ", "ǁ", "ǃ", "ǂ", "ʘ"} or self.articulation == ArticulationMode.click


class Word(BaseModel):
    text: str
    lang: str = "und"
    dialect: str | None = None
    phonemes: list[Phoneme] = Field(default_factory=list)
    stress: list[int] = Field(default_factory=list)
    tags: dict[str, Union[str, float, int, bool]] = Field(default_factory=dict)

    @property
    def duration_ms(self) -> float:
        """Duration accounting for coarticulation overlap between phonemes."""
        if not self.phonemes:
            return 0.0
        total = sum(p.duration_ms for p in self.phonemes)
        for a, b in zip(self.phonemes, self.phonemes[1:]):
            total -= min(a.overlap_out_ms, b.overlap_in_ms)
        return max(total, 1.0)


class Phrase(BaseModel):
    speaker: str
    words: list[Word] = Field(default_factory=list)
    start_ms: float = 0.0
    lanes: list[AutomationLane] = Field(default_factory=list)
    articulation: ArticulationMode = ArticulationMode.modal
    tags: dict[str, Union[str, float, int, bool]] = Field(default_factory=dict)

    @property
    def duration_ms(self) -> float:
        return sum(w.duration_ms for w in self.words)

    @property
    def end_ms(self) -> float:
        return self.start_ms + self.duration_ms


class Speaker(BaseModel):
    id: str
    name: str | None = None
    preset: VoicePreset | None = None
    pan: float = Field(default=0.0, ge=-1.0, le=1.0)
    distance_m: float = Field(default=1.0, ge=0.0)
    gain_db: float = 0.0
    mute: bool = False


# ---------------------------------------------------------------------------
# Score
# ---------------------------------------------------------------------------

class Score(BaseModel):
    """A complete, serialisable performance score."""

    model_config = ConfigDict(extra="allow")

    version: str = "1.0"
    title: str = "Untitled"
    sample_rate: int = Field(default=48000, ge=8000)
    speakers: list[Speaker] = Field(default_factory=list)
    phrases: list[Phrase] = Field(default_factory=list)
    lanes: list[AutomationLane] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_speakers(self) -> "Score":
        ids = {s.id for s in self.speakers}
        if len(ids) != len(self.speakers):
            raise ValueError("speaker ids must be unique")
        for ph in self.phrases:
            if ids and ph.speaker not in ids:
                raise ValueError(f"phrase references unknown speaker {ph.speaker!r}")
        return self

    # -- convenience -----------------------------------------------------
    def speaker(self, speaker_id: str) -> Speaker:
        for s in self.speakers:
            if s.id == speaker_id:
                return s
        raise KeyError(speaker_id)

    @property
    def duration_ms(self) -> float:
        return max((p.end_ms for p in self.phrases), default=0.0)

    def phrase_spans(self) -> list[tuple[float, float, str]]:
        return [(p.start_ms, p.end_ms, p.speaker) for p in self.phrases]

    def iter_phonemes(self) -> Iterator[tuple[str, Phoneme, float, float]]:
        """Yield ``(speaker_id, phoneme, start_ms, end_ms)`` in absolute time."""
        for phrase in self.phrases:
            t = phrase.start_ms
            for word in phrase.words:
                wt = t
                prev: Phoneme | None = None
                for ph in word.phonemes:
                    overlap = 0.0
                    if prev is not None:
                        overlap = min(prev.overlap_out_ms, ph.overlap_in_ms)
                    start = wt if prev is None else wt - overlap
                    end = start + ph.duration_ms
                    yield phrase.speaker, ph, start, end
                    wt = end
                    prev = ph
                t += word.duration_ms

    def lane(self, name: Union[str, LaneName], speaker: str | None = None) -> AutomationLane | None:
        name = LaneName(name).value if isinstance(name, str) else name.value
        found = None
        for lane in self.lanes:
            if lane.name.value == name and (speaker is None or lane.speaker == speaker):
                found = lane
        return found

    # -- serialisation ---------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude_none=True)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True)

    def save(self, path: Union[str, Path]) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix.lower() in {".yaml", ".yml"}:
            path.write_text(self.to_yaml(), encoding="utf-8")
        else:
            path.write_text(self.to_json(), encoding="utf-8")
        return path

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Score":
        return cls.model_validate(data)

    @classmethod
    def from_json(cls, text: str) -> "Score":
        return cls.model_validate_json(text)

    @classmethod
    def from_yaml(cls, text: str) -> "Score":
        return cls.model_validate(yaml.safe_load(text))

    @classmethod
    def load(cls, path: Union[str, Path]) -> "Score":
        path = Path(path)
        text = path.read_text(encoding="utf-8")
        if path.suffix.lower() in {".yaml", ".yml"}:
            return cls.from_yaml(text)
        return cls.from_json(text)


# ---------------------------------------------------------------------------
# Fluent builder
# ---------------------------------------------------------------------------

class ScoreBuilder:
    """Fluent builder for :class:`Score`.

    Example::

        score = (ScoreBuilder("demo")
                 .speaker("a", preset=voice)
                 .phrase("a", at_ms=0)
                 .word("Kaap", phonemes="k ɑː p")
                 .automate("pitch_semitones_rel", [(0, 0), (500, 2)])
                 .build())
    """

    def __init__(self, title: str = "Untitled", sample_rate: int = 48000) -> None:
        self._title = title
        self._sample_rate = sample_rate
        self._speakers: list[Speaker] = []
        self._phrases: list[Phrase] = []
        self._lanes: list[AutomationLane] = []
        self._current: Phrase | None = None
        self._cursor_ms: float = 0.0
        self._metadata: dict[str, Any] = {}

    # -- speakers --------------------------------------------------------
    def speaker(
        self,
        speaker_id: str,
        preset: VoicePreset | None = None,
        *,
        name: str | None = None,
        pan: float = 0.0,
        distance_m: float = 1.0,
        gain_db: float = 0.0,
    ) -> "ScoreBuilder":
        if any(s.id == speaker_id for s in self._speakers):
            raise ValueError(f"duplicate speaker {speaker_id!r}")
        self._speakers.append(
            Speaker(id=speaker_id, name=name, preset=preset, pan=pan, distance_m=distance_m, gain_db=gain_db)
        )
        return self

    # -- phrases ---------------------------------------------------------
    def phrase(
        self,
        speaker: str,
        *,
        at_ms: float | None = None,
        lang: str = "und",
        dialect: str | None = None,
        articulation: ArticulationMode | None = None,
        tags: dict[str, Any] | None = None,
    ) -> "ScoreBuilder":
        if at_ms is None:
            at_ms = self._cursor_ms
        self._current = Phrase(
            speaker=speaker,
            start_ms=float(at_ms),
            articulation=articulation or ArticulationMode.modal,
            tags={**(tags or {}), "lang": lang, **({"dialect": dialect} if dialect else {})},
        )
        self._phrases.append(self._current)
        self._cursor_ms = at_ms
        return self

    def pause(self, ms: float) -> "ScoreBuilder":
        self._cursor_ms += ms
        return self

    # -- words -----------------------------------------------------------
    def word(
        self,
        text: str,
        phonemes: str | Iterable[Phoneme] | None = None,
        *,
        lang: str | None = None,
        dialect: str | None = None,
        duration_ms: float | None = None,
        tags: dict[str, Any] | None = None,
    ) -> "ScoreBuilder":
        if self._current is None:
            raise ValueError("call .phrase(...) before .word(...)")
        if phonemes is None:
            raise ValueError("phonemes are required (use a language pack for G2P)")
        if isinstance(phonemes, str):
            phs = self._parse_phonemes(phonemes, duration_ms)
        else:
            phs = list(phonemes)
        phrase_tags = self._current.tags
        word = Word(
            text=text,
            lang=lang or str(phrase_tags.get("lang", "und")),
            dialect=dialect or (str(phrase_tags["dialect"]) if "dialect" in phrase_tags else None),
            phonemes=phs,
            tags=tags or {},
        )
        self._current.words.append(word)
        self._cursor_ms += word.duration_ms
        return self

    @staticmethod
    def _parse_phonemes(seq: str, default_duration_ms: float | None) -> list[Phoneme]:
        """Parse ``"a:120 k ɑː"``; ``:dur`` overrides a phoneme's duration."""
        out: list[Phoneme] = []
        for tok in seq.split():
            dur = default_duration_ms
            ipa = tok
            if ":" in tok:
                ipa, _, d = tok.rpartition(":")
                try:
                    dur = float(d)
                except ValueError:
                    ipa = tok
            out.append(Phoneme(ipa=ipa, duration_ms=dur if dur is not None else 90.0))
        return out

    # -- automation ------------------------------------------------------
    def automate(
        self,
        name: str | LaneName,
        points: Iterable[tuple[float, float]],
        *,
        interpolation: str | Interpolation = Interpolation.spline,
        speaker: str | None = None,
    ) -> "ScoreBuilder":
        lane = AutomationLane(
            name=LaneName(name) if not isinstance(name, LaneName) else name,
            points=[AutomationPoint(t_ms=float(t), value=float(v)) for t, v in points],
            interpolation=Interpolation(interpolation) if not isinstance(interpolation, Interpolation) else interpolation,
            speaker=speaker,
        )
        if self._current is not None and speaker is None:
            self._current.lanes.append(lane)
        else:
            self._lanes.append(lane)
        return self

    def meta(self, **kwargs: Any) -> "ScoreBuilder":
        self._metadata.update(kwargs)
        return self

    @property
    def cursor_ms(self) -> float:
        """Absolute time cursor of the builder (end of the last word)."""
        return self._cursor_ms

    # -- finalise --------------------------------------------------------
    def build(self) -> Score:
        return Score(
            title=self._title,
            sample_rate=self._sample_rate,
            speakers=list(self._speakers),
            phrases=list(self._phrases),
            lanes=list(self._lanes),
            metadata=dict(self._metadata),
        )
