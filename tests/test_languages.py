import pytest

from speechscore.languages import LanguageRegistry, get_language


def test_all_packs_load(registry):
    codes = registry.codes()
    assert {"af-ZA", "af-ZA-kaaps", "en-ZA", "xh-ZA"} <= set(codes)


def test_kaaps_inherits_standard(registry):
    kaaps = registry.get("af-ZA-kaaps")
    std = registry.get("af-ZA")
    assert kaaps.parent_code == "af-ZA"
    assert len(kaaps.chain) == 2
    # inherited phoneme inventory
    assert kaaps.phoneme_spec("a")["formants"] == std.phoneme_spec("a")["formants"]
    # overridden prosody
    assert kaaps.prosody["pitch_range_st"] > std.prosody["pitch_range_st"]


def test_kaaps_rules_change_vowels(registry):
    kaaps = registry.get("af-ZA-kaaps")
    assert kaaps.warp_vowel("y") == "i"
    assert kaaps.warp_vowel("œ") == "ɛ"
    std = registry.get("af-ZA")
    std_tokens = std.raw_phonemes("hulle")
    kaaps_tokens = kaaps.raw_phonemes("hulle")
    assert "œ" in std_tokens
    assert "œ" not in kaaps_tokens


def test_g2p_word_structure(registry):
    pack = registry.get("af-ZA")
    words = pack.g2p("Die Afrikaanse taal is ryk.")
    assert [w.text for w in words] == ["die", "afrikaanse", "taal", "is", "ryk"]
    assert all(w.phonemes for w in words)
    assert all(p.duration_ms > 0 for w in words for p in w.phonemes)


def test_xhosa_clicks_and_tone(registry):
    pack = registry.get("xh-ZA")
    words = pack.g2p("Iqanda, ixesha, incwadi.")
    tokens = [p.ipa for w in words for p in w.phonemes]
    assert any(t in {"ǃ", "ǁ", "ǀ", "ŋǃ", "ŋǁ", "ŋǀ"} for t in tokens)
    tones = {p.tone for w in words for p in w.phonemes}
    assert tones <= {"H", "L", None}
    assert "H" in tones


def test_english_g2p(registry):
    words = registry.get("en-ZA").g2p("The weather is lovely.")
    tokens = [p.ipa for w in words for p in w.phonemes]
    assert "ð" in tokens or "θ" in tokens
    assert tokens


def test_unknown_pack(registry):
    with pytest.raises(KeyError):
        registry.get("zz-ZZ")


def test_default_registry_singleton():
    assert get_language("af-ZA") is get_language("af-ZA")
