"""SpeechScore: pure-DSP speech & singing synthesis workbench.

Unified score model, pluggable language/dialect packs, DSP voice analysis,
a formant synthesizer and the 26-parameter Humaniser.

Quick start::

    from speechscore import ScoreBuilder, get_language, synthesize

    lang = get_language("af-ZA")
    words = lang.g2p("Hallo wêreld")
    score = (ScoreBuilder("demo")
             .speaker("s1")
             .phrase("s1", lang="af-ZA")
             .word(words[0].text, words[0].phonemes)
             .word(words[1].text, words[1].phonemes)
             .build())
    audio = synthesize(score)
"""

from .models import (
    ArticulationMode,
    AutomationLane,
    AutomationPoint,
    Interpolation,
    LaneName,
    Phoneme,
    Phrase,
    Score,
    ScoreBuilder,
    Speaker,
    VoicePreset,
    Word,
)
from .languages import LanguagePack, LanguageRegistry, default_registry, get_language
from .voice_analyzer import AnalysisTrack, CleanSegment, VoiceAnalyzer
from .dsp_synth import SpeechSynthesizer, SynthConfig, synthesize
from .humaniser import (
    BypassHumaniser,
    HumaniserFilter,
    HumaniserParams,
    PRESETS,
)
from . import metrics
from .streaming import StreamingRenderer, StreamConfig

__version__ = "0.1.0"

__all__ = [
    "ArticulationMode", "AutomationLane", "AutomationPoint", "Interpolation", "LaneName",
    "Phoneme", "Phrase", "Score", "ScoreBuilder", "Speaker", "VoicePreset", "Word",
    "LanguagePack", "LanguageRegistry", "default_registry", "get_language",
    "AnalysisTrack", "CleanSegment", "VoiceAnalyzer",
    "SpeechSynthesizer", "SynthConfig", "synthesize",
    "BypassHumaniser", "HumaniserFilter", "HumaniserParams", "PRESETS",
    "StreamingRenderer", "StreamConfig",
    "metrics",
]
