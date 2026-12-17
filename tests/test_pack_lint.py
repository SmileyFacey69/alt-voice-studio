"""Tests for the language-pack linter (`scripts/lint_packs.py`) and the
golden G2P fixtures in `packs/golden/`.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from speechscore.languages.registry import LanguagePack, LanguageRegistry  # noqa: E402

from scripts.lint_packs import LintIssue, lint_pack, lint_packs, main  # noqa: E402

GOLDEN_DIR = ROOT / "packs" / "golden"
PACK_DIR = ROOT / "src" / "speechscore" / "languages"


@pytest.fixture(scope="session")
def registry() -> LanguageRegistry:
    return LanguageRegistry()


@pytest.fixture(scope="session")
def all_shipped_packs(registry: LanguageRegistry) -> list[LanguagePack]:
    return registry.all()


def _pack_from_data(data: dict) -> LanguagePack:
    return LanguagePack(data=data, chain=[LanguagePack(data=data)])


def _broken_pack() -> LanguagePack:
    data = {
        "code": "xx-YY",
        "name": "Broken Test Pack",
        "kind": "language",
        "parent": "non-existent-parent",
        "fallback_phoneme": "ə",
        "stress_system": "initial",
        "tonal": False,
        "prosody": {
            "pitch_range_st": 3.0,  # out of the 4..24 range
            "declination_st": 0.0,
            "rate_syllables_per_s": 4.0,
            "stress_duration_factor": 1.3,
        },
        "classes": {"vowel": ["a"], "consonant": ["p"]},
        "phonemes": {
            "a": {
                "type": "vowel",
                "formants": [700, 1200, 2000],
                "bandwidths": [100, 150],
                "duration_ms": 100,
            },
            "p": {
                "type": "plosive",
                "formants": [500, 1500, 2500],
                "bandwidths": [120, 160, 220],
                "duration_ms": 75,
                "closure_ms": 45,
            },
        },
        "graphemes": [["aa", "a"]],
        "graphemes_extra": [["x", "nonexistent_ipa"]],  # IPA outside the inventory
        "rewrite_rules": [
            {"match": "x", "replace": "a"},
            {"match": "p", "prev_class": "missing_class", "replace": "a"},
        ],
    }
    return _pack_from_data(data)


# ---------------------------------------------------------------------------
# Shipped packs must be clean
# ---------------------------------------------------------------------------


def test_shipped_packs_have_no_errors(all_shipped_packs):
    for pack in all_shipped_packs:
        issues = lint_pack(pack)
        errors = [i for i in issues if i.severity == "error"]
        assert not errors, (
            f"Shipped pack {pack.code} failed lint: {[i.message for i in errors]}"
        )


def test_lint_packs_reports_no_errors(all_shipped_packs):
    report = lint_packs(all_shipped_packs)
    assert report.errors == []
    assert set(report.packs) == {"af-ZA", "af-ZA-kaaps", "en-ZA", "xh-ZA"}


def test_lint_issue_serialises():
    issue = LintIssue("xx-YY", "error", "boom", "schema")
    assert issue.to_dict() == {
        "pack_code": "xx-YY",
        "severity": "error",
        "message": "boom",
        "category": "schema",
    }


# ---------------------------------------------------------------------------
# Injected-error detection: one assertion per defect class
# ---------------------------------------------------------------------------


def _messages(issues, severity=None):
    return [i.message for i in issues if severity is None or i.severity == severity]


def test_detects_missing_phoneme():
    issues = lint_pack(_broken_pack())
    assert any("not in inventory" in m for m in _messages(issues, "error"))


def test_detects_missing_class_reference():
    issues = lint_pack(_broken_pack())
    assert any("undefined classes" in m for m in _messages(issues, "error"))


def test_detects_out_of_range_prosody():
    issues = lint_pack(_broken_pack())
    assert any(
        "pitch_range_st" in m and "outside human range" in m
        for m in _messages(issues, "warning")
    )


def test_detects_dangling_parent():
    issues = lint_pack(_broken_pack())
    assert any("parent" in m.lower() for m in _messages(issues))


def test_detects_missing_required_key():
    data = {
        "code": "xx-YY",
        "name": "No phonemes",
        "kind": "language",
        "parent": None,
        "classes": {},
        "prosody": {},
        "graphemes": [],
    }
    issues = lint_pack(_pack_from_data(data))
    assert any("missing required top-level key 'phonemes'" in m for m in _messages(issues))


def test_detects_non_bcp47_code():
    data = {
        "code": "NOT_A_CODE",
        "name": "Bad code",
        "kind": "language",
        "parent": None,
        "classes": {},
        "prosody": {},
        "graphemes": [],
        "phonemes": {},
    }
    issues = lint_pack(_pack_from_data(data))
    assert any("BCP-47" in m for m in _messages(issues))


def test_detects_conflicting_graphemes():
    data = {
        "code": "xx-YY",
        "name": "Conflict",
        "kind": "language",
        "parent": None,
        "classes": {},
        "prosody": {},
        "phonemes": {"a": {"type": "vowel", "formants": [700, 1200], "bandwidths": [100, 150]}},
        "graphemes": [["a", "a"], ["a", "b"]],
    }
    issues = lint_pack(_pack_from_data(data))
    assert any("conflicting grapheme" in m for m in _messages(issues))


def test_detects_parent_cycle():
    data = {
        "code": "xx-YY",
        "name": "Cycle",
        "kind": "dialect",
        "parent": "xx-YY",
        "classes": {},
        "prosody": {},
        "phonemes": {},
        "graphemes": [],
    }
    issues = lint_pack(_pack_from_data(data))
    assert any("cycle" in m.lower() for m in _messages(issues))


def test_detects_acoustic_target_mismatch():
    data = {
        "code": "xx-YY",
        "name": "Bad acoustics",
        "kind": "language",
        "parent": None,
        "classes": {},
        "prosody": {},
        "graphemes": [["a", "a"]],
        "phonemes": {
            "a": {"type": "vowel", "formants": [700, 1200, 2000], "bandwidths": [100, 150]}
        },
    }
    issues = lint_pack(_pack_from_data(data))
    assert any("length mismatch" in m for m in _messages(issues))


# ---------------------------------------------------------------------------
# Golden G2P fixtures
# ---------------------------------------------------------------------------


def _read_fixture(code: str) -> list[tuple[str, str]]:
    path = GOLDEN_DIR / f"{code}.txt"
    assert path.exists(), f"missing golden fixture {path}"
    cases: list[tuple[str, str]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        assert "\t" in line, f"fixture line in {path} is not tab-separated: {raw!r}"
        phrase, expected = line.split("\t", 1)
        cases.append((phrase.strip(), expected.strip()))
    return cases


@pytest.mark.parametrize("code", ["af-ZA", "af-ZA-kaaps", "en-ZA", "xh-ZA"])
def test_golden_g2p_matches(registry: LanguageRegistry, code: str):
    pack = registry.get(code)
    cases = _read_fixture(code)
    assert len(cases) >= 15, f"{code} fixture should have at least 15 cases, got {len(cases)}"
    for phrase, expected in cases:
        actual = " ".join(
            p.ipa for word in pack.g2p(phrase) for p in word.phonemes
        )
        assert actual == expected, (
            f"G2P mismatch for {code}: {phrase!r}\n  expected: {expected!r}\n  actual:   {actual!r}"
        )


def test_golden_fixtures_exist():
    for code in ("af-ZA", "af-ZA-kaaps", "en-ZA", "xh-ZA"):
        assert (GOLDEN_DIR / f"{code}.txt").exists()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "lint_packs.py"), *args],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )


def test_cli_exits_zero_on_shipped_packs():
    result = _cli()
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Pack lint report" in result.stdout


def test_cli_json_output():
    result = _cli("--json")
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    assert payload["errors"] == 0
    assert set(payload["packs"]) == {"af-ZA", "af-ZA-kaaps", "en-ZA", "xh-ZA"}


def test_cli_exits_nonzero_on_broken_pack(tmp_path: Path):
    path = tmp_path / "broken.yaml"
    path.write_text(yaml.safe_dump(_broken_pack().data), encoding="utf-8")
    result = _cli(str(path))
    assert result.returncode == 1, result.stdout + result.stderr


def test_cli_exits_two_on_bad_path():
    result = _cli("does/not/exist.yaml")
    assert result.returncode == 2, result.stdout + result.stderr


def test_cli_main_returns_zero():
    assert main([]) == 0
