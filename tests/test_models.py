import numpy as np
import pytest
from pydantic import ValidationError

from speechscore import (
    ArticulationMode,
    AutomationLane,
    AutomationPoint,
    Phoneme,
    Score,
    ScoreBuilder,
    VoicePreset,
)


def test_builder_and_durations(voice):
    b = (ScoreBuilder("demo", sample_rate=16000)
         .speaker("a", preset=voice, pan=-0.5)
         .phrase("a", at_ms=0)
         .word("een", [Phoneme(ipa="eː", duration_ms=100), Phoneme(ipa="n", duration_ms=60,
                                                                   overlap_in_ms=20, overlap_out_ms=20)])
         .pause(250)
         .phrase("a", at_ms=None)
         .word("twee", [Phoneme(ipa="t", duration_ms=50), Phoneme(ipa="v", duration_ms=50),
                        Phoneme(ipa="i", duration_ms=80)]))
    score = b.build()
    assert isinstance(score, Score)
    assert len(score.speakers) == 1
    assert len(score.phrases) == 2
    # 100 + 60 - 20 = 140 ms for the first word
    assert score.phrases[0].words[0].duration_ms == pytest.approx(140.0)
    assert score.phrases[1].start_ms == pytest.approx(390.0)
    assert score.duration_ms > 500


def test_phoneme_validation():
    with pytest.raises(ValidationError):
        Phoneme(ipa="a", duration_ms=-5)


def test_speaker_reference_validation(voice):
    with pytest.raises(ValidationError):
        Score.model_validate(
            {"speakers": [{"id": "a"}],
             "phrases": [{"speaker": "missing", "words": []}]}
        )


def test_duplicate_speaker_rejected(voice):
    b = ScoreBuilder().speaker("a", preset=voice)
    with pytest.raises(ValueError):
        b.speaker("a", preset=voice)


def test_lane_interpolation():
    lane = AutomationLane(name="loudness_db", points=[AutomationPoint(t_ms=0, value=0),
                                                     AutomationPoint(t_ms=1000, value=10)],
                          interpolation="linear")
    assert lane.value_at(-100) == 0
    assert lane.value_at(500) == pytest.approx(5.0)
    assert lane.value_at(2000) == 10


def test_score_json_yaml_roundtrip(tiny_score):
    as_json = tiny_score.to_json()
    assert Score.from_json(as_json) == tiny_score
    as_yaml = tiny_score.to_yaml()
    assert Score.from_yaml(as_yaml) == tiny_score


def test_builder_phoneme_string_parsing(voice):
    score = (ScoreBuilder(sample_rate=16000).speaker("a", preset=voice).phrase("a")
             .word("x", "a:120 k:60").build())
    phs = score.phrases[0].words[0].phonemes
    assert [p.ipa for p in phs] == ["a", "k"]
    assert phs[0].duration_ms == 120
    assert phs[1].duration_ms == 60


def test_iter_phonemes_timing(tiny_score):
    items = list(tiny_score.iter_phonemes())
    assert items
    for _, _, start, end in items:
        assert end > start


def test_articulation_modes_roundtrip(voice):
    score = (ScoreBuilder(sample_rate=16000).speaker("a", preset=voice).phrase("a")
             .word("x", [Phoneme(ipa="s", articulation=ArticulationMode.whisper)]).build())
    assert score.phrases[0].words[0].phonemes[0].articulation == ArticulationMode.whisper
