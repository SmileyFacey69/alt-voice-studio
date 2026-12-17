#!/usr/bin/env python3
"""Lint SpeechScore language packs.

Implements the ``speechscore pack lint`` validation pipeline described in
BUILD_PLAN.md §2.5: schema checks, phoneme/class reference resolution,
prosody sanity ranges, inheritance integrity and unreachable-rule detection.

Usage::

    python scripts/lint_packs.py                 # lint every shipped pack
    python scripts/lint_packs.py --strict        # warnings become errors
    python scripts/lint_packs.py --json          # machine-readable report
    python scripts/lint_packs.py path/to/pack.yaml
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from speechscore.languages.registry import LanguagePack, LanguageRegistry  # noqa: E402

PACK_DIR = ROOT / "src" / "speechscore" / "languages"

REQUIRED_KEYS = (
    "code",
    "name",
    "kind",
    "parent",
    "phonemes",
    "graphemes",
    "classes",
    "prosody",
)

PROSODY_RANGES: dict[str, tuple[float, float]] = {
    "pitch_range_st": (4.0, 24.0),
    "rate_syllables_per_s": (1.0, 10.0),
    "declination_st": (-12.0, 2.0),
    "stress_duration_factor": (1.0, 2.5),
}

# Phoneme types that must carry an explicit acoustic target.
ACOUSTIC_TYPES = frozenset(
    {
        "vowel",
        "diphthong",
        "plosive",
        "fricative",
        "affricate",
        "nasal",
        "approximant",
        "liquid",
        "trill",
        "tap",
        "click",
    }
)

CODE_RE = re.compile(r"^[a-z]{2,3}-[A-Z]{2}(-[a-z0-9]{2,8})?$")


@dataclass
class LintIssue:
    """A single lint finding."""

    pack_code: str
    severity: str  # "error" | "warning"
    message: str
    category: str = "general"

    def to_dict(self) -> dict[str, str]:
        return {
            "pack_code": self.pack_code,
            "severity": self.severity,
            "message": self.message,
            "category": self.category,
        }


@dataclass
class LintReport:
    """Aggregated lint findings for a set of packs."""

    issues: list[LintIssue] = field(default_factory=list)
    packs: list[str] = field(default_factory=list)

    @property
    def errors(self) -> list[LintIssue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[LintIssue]:
        return [i for i in self.issues if i.severity == "warning"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "packs": self.packs,
            "errors": len(self.errors),
            "warnings": len(self.warnings),
            "issues": [i.to_dict() for i in self.issues],
        }


def _inventory(pack: LanguagePack) -> set[str]:
    """All IPA symbols defined anywhere in the pack's inheritance chain."""
    symbols: set[str] = set()
    for link in pack.chain or [pack]:
        symbols.update((link.data.get("phonemes") or {}).keys())
    return symbols


def _graphemes(pack: LanguagePack) -> list[tuple[str, str]]:
    """All grapheme rules for the pack, parent rules first."""
    rules: list[tuple[str, str]] = []
    for link in pack.chain or [pack]:
        for entry in link.data.get("graphemes") or []:
            rules.append((str(entry[0]), str(entry[1])))
        for entry in link.data.get("graphemes_extra") or []:
            rules.append((str(entry[0]), str(entry[1])))
    return rules


def _rules(pack: LanguagePack) -> list[dict[str, Any]]:
    """All rewrite / allophone rules for the pack, root first."""
    out: list[dict[str, Any]] = []
    for link in pack.chain or [pack]:
        for key in ("allophone_rules", "rewrite_rules"):
            for rule in link.data.get(key) or []:
                if isinstance(rule, dict):
                    out.append(rule)
    return out


def _has_star_fallback(pack: LanguagePack) -> bool:
    for link in pack.chain or [pack]:
        if "*" in (link.data.get("phonemes") or {}):
            return True
    return False


def _parent_exists(pack: LanguagePack, parent_code: str) -> bool:
    """True when ``parent_code`` is reachable in the pack's own chain."""
    return any(link.code == parent_code for link in (pack.chain or []))


def lint_pack(
    pack: LanguagePack,
    known_codes: Iterable[str] | None = None,
) -> list[LintIssue]:
    """Lint a single pack and return its issues (never raises).

    ``known_codes`` is the set of pack codes that exist in the registry; when
    supplied, a ``parent`` that is not in it is reported as dangling.
    """
    issues: list[LintIssue] = []
    data = pack.data
    code = pack.code
    known = set(known_codes) if known_codes is not None else None

    def add(severity: str, message: str, category: str = "general") -> None:
        issues.append(LintIssue(code, severity, message, category))

    # --- 1. Schema -----------------------------------------------------
    for key in REQUIRED_KEYS:
        if key not in data:
            add("error", f"missing required top-level key '{key}'", "schema")

    if not CODE_RE.match(code):
        add("error", f"code '{code}' is not BCP-47-like", "schema")

    if data.get("kind") not in ("language", "dialect"):
        add("error", f"kind must be 'language' or 'dialect', got {data.get('kind')!r}", "schema")

    # --- 2. Phoneme references ----------------------------------------
    inventory = _inventory(pack)
    fallback = data.get("fallback_phoneme")
    produced: set[str] = set()
    for _grapheme, ipa_seq in _graphemes(pack):
        produced.update(ipa_seq.split())

    if produced - inventory:
        if fallback and fallback in inventory:
            missing = sorted(produced - inventory - {fallback})
            if missing:
                add(
                    "error",
                    f"graphemes produce IPA not in inventory: {', '.join(missing)}",
                    "phonemes",
                )
        else:
            missing = sorted(produced - inventory)
            add(
                "error",
                f"graphemes produce IPA not in inventory: {', '.join(missing)}",
                "phonemes",
            )
    if not _has_star_fallback(pack) and not inventory.issuperset(produced):
        add("warning", "no '*' fallback phoneme defined for partial inventories", "phonemes")

    # --- 3. Class references ------------------------------------------
    defined_classes = set(data.get("classes") or {})
    for link in pack.chain or [pack]:
        defined_classes.update((link.data.get("classes") or {}).keys())

    referenced: set[str] = set()
    for rule in _rules(pack):
        for key in ("prev_class", "next_class"):
            name = rule.get(key)
            if name and name not in defined_classes:
                referenced.add(str(name))
    if referenced:
        add(
            "error",
            f"rules reference undefined classes: {', '.join(sorted(referenced))}",
            "classes",
        )

    # --- 4. Duplicate / conflicting graphemes --------------------------
    seen: dict[str, str] = {}
    for grapheme, ipa_seq in _graphemes(pack):
        if grapheme in seen and seen[grapheme] != ipa_seq:
            add(
                "error",
                f"conflicting grapheme mappings for '{grapheme}': "
                f"{seen[grapheme]!r} vs {ipa_seq!r}",
                "graphemes",
            )
        seen.setdefault(grapheme, ipa_seq)

    # --- 5. Prosody sanity --------------------------------------------
    prosody = pack.prosody or {}
    for key, (lo, hi) in PROSODY_RANGES.items():
        if key in prosody:
            value = prosody[key]
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                add("error", f"prosody '{key}' is not numeric: {value!r}", "prosody")
                continue
            if not (lo <= numeric <= hi):
                add(
                    "warning",
                    f"prosody '{key}' ({numeric}) outside human range [{lo}, {hi}]",
                    "prosody",
                )

    # --- 6. Phoneme acoustic targets ----------------------------------
    for ipa, spec in (data.get("phonemes") or {}).items():
        if ipa == "*" or not isinstance(spec, dict):
            continue
        if "type" not in spec:
            add("error", f"phoneme '{ipa}' has no 'type'", "phonemes")
            continue
        ptype = spec.get("type")
        if ptype in ACOUSTIC_TYPES:
            formants = spec.get("formants")
            bandwidths = spec.get("bandwidths")
            if not formants or not bandwidths:
                add(
                    "error",
                    f"phoneme '{ipa}' ({ptype}) needs both 'formants' and 'bandwidths'",
                    "phonemes",
                )
            elif len(formants) != len(bandwidths):
                add(
                    "error",
                    f"phoneme '{ipa}' ({ptype}): formants ({len(formants)}) and "
                    f"bandwidths ({len(bandwidths)}) length mismatch",
                    "phonemes",
                )
            elif len(formants) < 2:
                add("error", f"phoneme '{ipa}' needs at least 2 formants", "phonemes")

    # --- 7. Inheritance ------------------------------------------------
    parent = data.get("parent")
    if data.get("kind") == "dialect" and not parent:
        add("error", "dialect packs must declare a 'parent'", "inheritance")
    if parent:
        codes = [link.code for link in (pack.chain or [pack])]
        if parent in codes[1:]:
            add("error", f"inheritance cycle detected involving '{parent}'", "inheritance")
        if len(codes) != len(set(codes)):
            add("error", "inheritance chain contains a repeated pack (cycle)", "inheritance")
        if parent == code:
            add(
                "error",
                f"inheritance cycle detected: pack '{code}' declares itself as its own parent",
                "inheritance",
            )
        elif not _parent_exists(pack, parent):
            if known is not None and parent not in known:
                add(
                    "error",
                    f"pack inherits from '{parent}', which is not a known language pack",
                    "inheritance",
                )
            else:
                add(
                    "error",
                    f"pack inherits from '{parent}', which is not in its resolved chain",
                    "inheritance",
                )

    # --- 8. Unreachable rules -----------------------------------------
    reachable = set(produced)
    for rule in _rules(pack):
        match = rule.get("match")
        if not match:
            continue
        if str(match) not in reachable:
            add(
                "warning",
                f"rule matching '{match}' can never fire (not produced by any grapheme)",
                "rules",
            )

    return issues


def lint_packs(packs: Iterable[LanguagePack]) -> LintReport:
    """Lint a collection of packs, including global uniqueness checks."""
    packs = list(packs)
    report = LintReport(packs=[p.code for p in packs])

    seen_codes: set[str] = set()
    for pack in packs:
        if pack.code in seen_codes:
            report.issues.append(
                LintIssue(pack.code, "error", f"duplicate pack code '{pack.code}'", "schema")
            )
        seen_codes.add(pack.code)

    for pack in packs:
        report.issues.extend(lint_pack(pack, known_codes=seen_codes))

    return report


def _load_pack_file(path: Path, registry: LanguageRegistry) -> LanguagePack:
    """Load a single pack file, registering it with the registry if needed.

    Raises ``ValueError`` when the pack cannot be resolved (for example a
    dangling parent); the caller turns that into a lint error.
    """
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} does not contain a YAML mapping")
    code = data.get("code")
    if not code:
        raise ValueError(f"{path} has no 'code' field")
    if code in registry.codes():
        return registry.get(code)
    # Register on-the-fly so ad-hoc packs can be linted.
    registry._raw[code] = data
    try:
        return registry._resolve(code)
    except Exception as exc:
        # The pack is broken (dangling parent / inheritance cycle). Lint the
        # raw data so the problem is reported rather than swallowed.
        registry._raw.pop(code, None)
        raise ValueError(str(exc)) from exc


def _format_report(report: LintReport) -> str:
    lines = ["--- Pack lint report ---"]
    if not report.issues:
        lines.append(f"OK: {len(report.packs)} pack(s) clean: {', '.join(report.packs)}")
        return "\n".join(lines)
    for issue in report.issues:
        lines.append(
            f"[{issue.pack_code}] {issue.severity.upper():<7} ({issue.category}): {issue.message}"
        )
    lines.append(
        f"--- {len(report.errors)} error(s), {len(report.warnings)} warning(s) "
        f"across {len(report.packs)} pack(s) ---"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strict", action="store_true", help="treat warnings as errors and exit non-zero"
    )
    parser.add_argument("--json", action="store_true", help="emit a machine-readable JSON report")
    parser.add_argument("packs", nargs="*", help="specific pack YAML files to lint")
    args = parser.parse_args(argv)

    try:
        registry = LanguageRegistry()
    except Exception as exc:  # pragma: no cover - defensive
        print(f"error: could not load language registry: {exc}", file=sys.stderr)
        return 2

    if args.packs:
        selected: list[LanguagePack] = []
        load_errors: list[LintIssue] = []
        for raw in args.packs:
            path = Path(raw)
            if not path.is_file() or path.suffix not in (".yaml", ".yml"):
                print(f"error: {raw} is not a YAML file", file=sys.stderr)
                return 2
            try:
                selected.append(_load_pack_file(path, registry))
            except ValueError as exc:
                # A pack that cannot even be resolved is a lint error.
                load_errors.append(
                    LintIssue(path.stem, "error", f"pack could not be resolved: {exc}", "inheritance")
                )
            except Exception as exc:
                print(f"error: could not load {raw}: {exc}", file=sys.stderr)
                return 2
        known = set(registry.codes())
        report = LintReport(packs=[p.code for p in selected])
        report.issues.extend(load_errors)
        seen: set[str] = set()
        for pack in selected:
            if pack.code in seen:
                report.issues.append(
                    LintIssue(pack.code, "error", f"duplicate pack code '{pack.code}'", "schema")
                )
            seen.add(pack.code)
        for pack in selected:
            report.issues.extend(lint_pack(pack, known_codes=known))
    else:
        report = lint_packs(registry.all())

    if args.json:
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(_format_report(report))

    if report.errors:
        return 1
    if report.warnings and args.strict:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
